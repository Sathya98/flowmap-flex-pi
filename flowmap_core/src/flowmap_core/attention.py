"""SDPA for ordinary and forward-AD (dual-number) forwards.

Ordinary forwards use fused SDPA. Under forward AD the backend is chosen by
``flow_map.jvp_attention`` (``set_jvp_attention_backend``):

- ``explicit`` (default): out-of-place FP32 attention that materialises L×L
  (PyTorch 2.7's math SDPA JVP can fail on backward through its tangent).
- ``tvm``: fused Triton attention JVP with backward through the tangent
  (``flowmap_core.jvp_attention``); calls it cannot handle (CPU, fp32, head dim > 128,
  additive masks) fall back to ``explicit``. A mask is split into mask-free calls per
  row group; a batch of different masks loops over its samples.
- ``tvm_masked``: the same kernels reading the boolean mask themselves: one call per
  attention for any mask (shared, per sample, per head).
- ``tvm_auto`` is a config value, not a backend: the model resolves it to ``tvm_masked`` or ``tvm``
  (``resolve_jvp_attention_backend``) before calling ``set_jvp_attention_backend``.
"""
import math

import torch
import torch.nn.functional as F

JVP_BACKENDS = ("explicit", "tvm", "tvm_masked")
_jvp_backend = "explicit"
_explicit_head_chunk = 0   # > 0: explicit JVP attention in head groups, each reentrant-dual checkpointed


def resolve_jvp_attention_backend(name, masks_vary_per_sample):
    """``tvm_auto`` -> ``tvm_masked`` when the attention masks vary per sample (one kernel call instead of a
    loop over samples and row groups: 1.45-1.5x per call under FlexPi's flex-joint regimes), else ``tvm`` (one shared
    mask: a few mask-free calls, faster than reading the mask in-kernel). Other names pass through."""
    if name == "tvm_auto":
        return "tvm_masked" if masks_vary_per_sample else "tvm"
    return name


def set_jvp_attention_backend(name):
    """Process-wide attention backend for forward-AD forwards (student and teacher alike)."""
    global _jvp_backend
    if name not in JVP_BACKENDS:
        raise ValueError(f"jvp_attention must be one of {JVP_BACKENDS}, got {name!r}")
    _jvp_backend = name


def get_jvp_attention_backend():
    return _jvp_backend


def set_explicit_head_chunk(heads):
    """Explicit forward-AD attention in groups of ``heads`` heads (0 = all at once, the default). Each group runs in
    its own ``checkpoint.reentrant_dual_checkpoint`` while grad is enabled, so only one group's FP32 L x L buffers
    and their tangents exist at a time (forward and recompute alike). Exact: heads are independent."""
    global _explicit_head_chunk
    if int(heads) != heads or heads < 0:
        raise ValueError("heads must be a nonnegative integer")
    _explicit_head_chunk = int(heads)


def get_explicit_head_chunk():
    return _explicit_head_chunk


def scaled_dot_product_attention(q, k, v, attn_mask=None):
    if torch.autograd.forward_ad._current_level < 0:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    if _jvp_backend in ("tvm", "tvm_masked"):
        from . import jvp_attention
        if jvp_attention.supported(q, attn_mask, k):
            return jvp_attention.dual_attention(q, k, v, attn_mask=attn_mask,
                                                in_kernel_mask=_jvp_backend == "tvm_masked")
    if _explicit_head_chunk and q.shape[-3] > _explicit_head_chunk:
        return _explicit_attention_chunked(q, k, v, attn_mask, _explicit_head_chunk)
    return _explicit_attention(q, k, v, attn_mask)


def _explicit_attention_chunked(q, k, v, attn_mask, step):
    from .checkpoint import reentrant_dual_checkpoint

    def head_slice(mask, h):
        if mask is None or mask.ndim < 4 or mask.shape[-3] == 1:
            return mask
        return mask[..., h:h + step, :, :]

    return torch.cat([reentrant_dual_checkpoint(_explicit_attention, q[..., h:h + step, :, :], k[..., h:h + step, :, :],
                                                v[..., h:h + step, :, :], head_slice(attn_mask, h))
                      for h in range(0, q.shape[-3], step)], dim=-3)


def _explicit_attention(q, k, v, attn_mask=None):
    dtype = q.dtype
    compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    q, k, v = (x.to(compute_dtype) for x in (q, k, v))
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if attn_mask is not None:
        scores = (scores.masked_fill(~attn_mask, float('-inf'))
                  if attn_mask.dtype == torch.bool else scores + attn_mask)
    # Match SDPA's zero output for entirely masked rows, without NaN gradients.
    empty = torch.isneginf(scores).all(dim=-1, keepdim=True)
    scores = torch.where(empty, torch.zeros_like(scores), scores)
    # torch.softmax's forward-AD rule itself uses an in-place operation in
    # PyTorch 2.7. Keep its normalization explicit as well.
    weights = torch.exp(scores - scores.detach().amax(dim=-1, keepdim=True))
    weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = torch.where(empty, torch.zeros_like(weights), weights)
    return (weights @ v).to(dtype)
