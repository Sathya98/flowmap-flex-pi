"""FSDP2 under forward-mode AD.

``fully_shard`` wraps every grad-requiring input of a sharded module in ``RegisterPostBackwardFunction`` (an identity
whose backward fires the module's post-backward reduce-scatter). It defines no ``jvp``, so a dual-number forward
through a sharded module fails ("You must implement the jvp function for custom autograd.Function to use it with
forward mode AD"). Its JVP is the identity on the tangents; because the forward returns its inputs as-is, autograd
requires the returned tangents to be views. With the patch, two-rank FSDP2 LSD grads equal the single-process grads
(probe T5, torch 2.10: 6.8e-7 fp32; faster-wams notes/flux-flowmap-lsd.md §3).
"""


def patch_fsdp2_forward_ad() -> bool:
    """Idempotent. Returns True if the patch is (now) installed, False when this torch has no FSDP2."""
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_param_group import RegisterPostBackwardFunction as fn
    except ImportError:
        return False
    if getattr(fn, "_flowmap_jvp", False):
        return True

    def jvp(ctx, _param_group_tangent, *tangents):
        return tuple(None if t is None else t.view_as(t) for t in tangents)

    fn.jvp = staticmethod(jvp)
    fn._flowmap_jvp = True
    return True
