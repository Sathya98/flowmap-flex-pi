"""Activation checkpointing for reverse differentiation through a forward JVP."""
from contextlib import nullcontext

import torch
from torch.autograd import forward_ad as fw
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.utils._pytree import tree_flatten, tree_unflatten


def _preserve_rng_state():
    """Checkpoint saves/restores the CUDA RNG around the recompute, which cannot run inside
    CUDA-graph capture. Captured regions must therefore be RNG-free (attention and the
    DiT blocks are); eager behaviour is unchanged."""
    return not (torch.cuda.is_available() and torch.cuda.is_initialized()
                and torch.cuda.is_current_stream_capturing())


def checkpoint(function, *args, use_reentrant=False, **kwargs):
    """Checkpoint ordinary tensors, explicitly carrying both halves of duals.

    PyTorch's checkpoint autograd Function has no JVP rule. Unpack dual inputs
    before entering it, and reconstruct the local JVP inside the recomputed
    region. Reverse autograd then differentiates BOTH outputs, preserving the
    mixed parameter/time derivatives required by LMD. No derivative is detached.

    All tensors with forward tangents must be explicit arguments, including
    tensors inside dict/list arguments; never capture a dual in a closure.
    Uses the forward-grad switch from the pinned PyTorch 2.7 runtime.
    """
    if use_reentrant:
        raise ValueError('Forward-AD checkpointing requires use_reentrant=False')
    if not torch.is_grad_enabled():
        return function(*args, **kwargs)
    if fw._current_level < 0:
        return torch_checkpoint(function, *args, use_reentrant=False,
                                preserve_rng_state=_preserve_rng_state(), **kwargs)

    leaves, input_spec = tree_flatten((args, kwargs))
    positions = [i for i, value in enumerate(leaves) if isinstance(value, torch.Tensor)]
    parts = []
    for i in positions:
        parts.extend(fw.unpack_dual(leaves[i]))
        leaves[i] = None
    output_spec = None

    def explicit_jvp(*values):
        nonlocal output_spec
        # The original forward runs inside the caller's dual level. Backward
        # recomputation happens after it has exited and needs a fresh level.
        level = fw.dual_level() if fw._current_level < 0 else nullcontext()
        with level, fw._set_fwd_grad_enabled(True):
            inputs = list(leaves)
            for j, i in enumerate(positions):
                primal, tangent = values[2*j:2*j+2]
                inputs[i] = fw.make_dual(primal, tangent) if tangent is not None else primal
            call_args, call_kwargs = tree_unflatten(inputs, input_spec)
            outputs, output_spec = tree_flatten(function(*call_args, **call_kwargs))
            return tuple(fw.unpack_dual(value) if isinstance(value, torch.Tensor)
                         else (value, None) for value in outputs)

    # Do not ask the checkpoint autograd Function itself to propagate duals.
    with fw._set_fwd_grad_enabled(False):
        outputs = torch_checkpoint(explicit_jvp, *parts, use_reentrant=False,
                                   preserve_rng_state=_preserve_rng_state())
    return tree_unflatten([
        fw.make_dual(primal, tangent) if tangent is not None else primal
        for primal, tangent in outputs
    ], output_spec)


class _ReentrantDual(torch.autograd.Function):
    """Forward: the wrapped function's primal and tangent outputs under ``no_grad`` (no graph is built, so no saved
    tensor keeps a tangent alive until the dual level exits). Backward: recompute in a fresh dual level with grad
    enabled, backpropagate into both outputs (parameter grads accumulate there), return the input grads. Slots of
    absent tangents hold None, in and out, so tangent-free inputs stay plain tensors in the recompute."""

    @staticmethod
    def forward(ctx, run, *flat):
        ctx.run = run
        ctx.save_for_backward(*flat)
        with torch.no_grad(), fw._set_fwd_grad_enabled(True):
            return run(*flat)

    @staticmethod
    def backward(ctx, *grads):
        inputs = [None if x is None else x.detach().requires_grad_(x.requires_grad) for x in ctx.saved_tensors]
        with torch.enable_grad(), fw.dual_level(), fw._set_fwd_grad_enabled(True):
            outputs = ctx.run(*inputs)
        pairs = [(o, g) for o, g in zip(outputs, grads)
                 if g is not None and isinstance(o, torch.Tensor) and o.requires_grad]
        if pairs:
            torch.autograd.backward([o for o, _ in pairs], [g for _, g in pairs])
        return (None, *[x.grad if (x is not None and x.requires_grad) else None for x in inputs])


def reentrant_dual_checkpoint(function, *args, **kwargs):
    """``checkpoint`` with reentrant memory behaviour under forward AD (same contract: every tensor carrying a
    tangent is an explicit argument, possibly inside lists/dicts/tuples; never a dual in a closure).

    Why: inside a dual level, the non-reentrant checkpoint above drops the saved primals but not their tangents
    (autograd keeps a saved variable's forward grad outside the saved-tensor hooks), so on torch 2.10 a FLUX
    single-stream block at 2,893 tokens still held ~2 GiB of tangents after its forward, released only when the
    dual level exits (faster-wams notes/flux-flowmap-lsd.md §3). Here the forward builds no graph at all, and the
    recompute in backward costs one extra dual forward per block, as any checkpoint does.

    Outside a dual level, or with grad disabled, this is ``checkpoint``. Inputs without a tangent stay plain tensors
    and outputs without one come back plain (as with ``checkpoint``: no zero tangents are invented, so kernels see
    the same duals either way); integer and bool tensors (ids, masks) are constants. The wrapped function must be
    deterministic (no RNG): the recompute does not restore RNG state.
    """
    if not torch.is_grad_enabled() or fw._current_level < 0:
        return checkpoint(function, *args, **kwargs)
    leaves, input_spec = tree_flatten((args, kwargs))
    # floating tensors travel as (primal, tangent-or-None) slots; integer/bool tensors (ids, masks) stay constants
    positions = [i for i, value in enumerate(leaves) if isinstance(value, torch.Tensor) and value.is_floating_point()]
    flat = []
    for i in positions:
        primal, tangent = fw.unpack_dual(leaves[i])
        flat += [primal, tangent]
    output_spec = None
    kinds = []   # per output leaf: True for a floating tensor (two slots), False for anything else (passed through)
    others = []

    def run(*values):
        nonlocal output_spec
        inputs = list(leaves)
        for j, i in enumerate(positions):
            primal, tangent = values[2 * j], values[2 * j + 1]
            inputs[i] = primal if tangent is None else fw.make_dual(primal, tangent)
        call_args, call_kwargs = tree_unflatten(inputs, input_spec)
        outputs, output_spec = tree_flatten(function(*call_args, **call_kwargs))
        kinds[:] = [isinstance(o, torch.Tensor) and o.is_floating_point() for o in outputs]
        result = []
        for o, kind in zip(outputs, kinds):
            if kind:
                primal, tangent = fw.unpack_dual(o)
                result += [primal, tangent]
        others[:] = [o for o, kind in zip(outputs, kinds) if not kind]
        return tuple(result)

    with fw._set_fwd_grad_enabled(False):
        result = _ReentrantDual.apply(run, *flat)
    tensors = iter(result[2 * j] if result[2 * j + 1] is None else fw.make_dual(result[2 * j], result[2 * j + 1])
                   for j in range(len(result) // 2))
    rest = iter(others)
    return tree_unflatten([next(tensors) if kind else next(rest) for kind in kinds], output_spec)
