"""Fused attention-JVP backend (flowmap_core.jvp_attention): grouping exactness and routing.

The Triton kernels need a GPU; here the fused call is replaced by an explicit
FP64 attention JVP, so these tests check the mask row-grouping, gather/scatter,
backward through the tangent, the in-kernel mask's wrapper (``tvm_masked``: the mask
handed to the kernels, rows without keys) and the flowmap_core.attention backend switch.
The forward kernel's masked online softmax is checked on a line-by-line transcription.
GPU validation of the kernels themselves: jvp_kernel_analysis/validate_tvm.py and
validate_tvm_mask.py in flowmap-flex-pi.
"""
import math
from unittest.mock import patch

import pytest
import torch
from torch.autograd import forward_ad as fw

from flowmap_core import attention as attn
from flowmap_core import jvp_attention as ja
from flowmap_core.flowmap import FlowMapObjectiveConfig as FlowMapConfig


def explicit_jvp(q, k, v, tq, tk, tv, mask=None):
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    ds = (tq @ k.transpose(-2, -1) + q @ tk.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    empty = torch.isneginf(s).all(-1, keepdim=True)
    p = torch.softmax(torch.where(empty, torch.zeros_like(s), s), -1)
    p = torch.where(empty, torch.zeros_like(p), p)
    dp = p * (ds - (p * ds).sum(-1, keepdim=True))
    return p @ v, dp @ v + p @ tv


class Explicit(torch.autograd.Function):
    """Stand-in for FusedAttentionJVP: same signature, explicit math, full backward."""

    masks_seen = []

    @staticmethod
    def forward(ctx, *args):
        args, mask = args[:6], (args[6] if len(args) == 7 else None)
        if mask is not None:
            # What the kernels require of an in-kernel mask (tvm/ryu_triton.py wrapper).
            q, k = args[0], args[1]
            assert mask.dtype == torch.uint8 and mask.shape == (*q.shape[:3], k.shape[2])
            assert mask.stride(-1) == 1 or k.shape[2] == 1
            assert bool(mask.any(-1).all()), "every row handed to the kernels must keep a key"
            Explicit.masks_seen.append(mask)
        with torch.enable_grad():
            leaves = [a.detach().requires_grad_() for a in args]
            o, to = explicit_jvp(*leaves, mask=None if mask is None else mask.bool())
        ctx.leaves, ctx.outs, ctx.masked = leaves, (o, to), mask is not None
        return o.detach(), to.detach()

    @staticmethod
    def backward(ctx, do, dto):
        grads = torch.autograd.grad(ctx.outs, ctx.leaves, (do, dto))
        return grads + (None,) if ctx.masked else grads


def block_mask(sizes, allowed):
    edges = [0]
    for n in sizes:
        edges.append(edges[-1] + n)
    mask = torch.zeros(edges[-1], edges[-1], dtype=torch.bool)
    for i in range(len(sizes)):
        for j in range(len(sizes)):
            if allowed[i][j]:
                mask[edges[i]:edges[i + 1], edges[j]:edges[j + 1]] = True
    return mask


# 7 token groups: ff_v, rem_v, ff_d, rem_d, ff_p, rem_p, action
SIZES = [5, 9, 3, 6, 5, 9, 4]
FULL_JOINT = [[1, 0, 1, 0, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0], [1, 0, 1, 0, 1, 0, 0],
              [1, 1, 1, 1, 1, 1, 0], [1, 0, 1, 0, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0],
              [1, 1, 1, 1, 1, 1, 1]]


def check(mask, batch=1, heads=2, dim=8, in_kernel=False):
    torch.manual_seed(0)
    S = mask.shape[-1]
    args = [torch.randn(batch, heads, S, dim, dtype=torch.float64, requires_grad=True) for _ in range(6)]
    wo, wt = (torch.randn(batch, heads, S, dim, dtype=torch.float64) for _ in range(2))
    ref = explicit_jvp(*args, mask=mask if mask.dim() in (2, 4) else mask.reshape(batch, 1, S, S))
    ref_g = torch.autograd.grad((ref[0] * wo).sum() + (ref[1] * wt).sum(), args)
    with patch.object(ja.FusedAttentionJVP, "apply", side_effect=Explicit.apply) as fused:
        o, t = ja.attention_jvp(*args, attn_mask=mask, in_kernel_mask=in_kernel)
        g = torch.autograd.grad((o * wo).sum() + (t * wt).sum(), args)
    torch.testing.assert_close(o, ref[0])
    torch.testing.assert_close(t, ref[1])
    for a, b in zip(g, ref_g):
        torch.testing.assert_close(a, b)
    return fused.call_count


def test_full_joint_mask_is_three_groups_and_exact():
    mask = block_mask(SIZES, FULL_JOINT)
    assert len(ja._row_groups(mask)[0]) == 3
    check(mask)


def test_flex_regime_with_absent_stream_is_exact():
    allowed = [row[:] for row in FULL_JOINT]
    allowed[1][3] = allowed[3][1] = 0          # XOR drop: rem_v <-> rem_d
    allowed[6][3] = 0                          # action does not see rem_d
    for j in range(7):                         # pointmap absent: rows and columns killed
        allowed[4][j] = allowed[5][j] = allowed[j][4] = allowed[j][5] = 0
    check(block_mask(SIZES, allowed))


def test_per_sample_masks_in_a_batch():
    allowed = [row[:] for row in FULL_JOINT]
    allowed[6] = [1, 0, 1, 0, 1, 0, 1]         # action sees anchors only (base mask)
    check(torch.stack([block_mask(SIZES, FULL_JOINT), block_mask(SIZES, allowed)])[:, None], batch=2)


def test_broadcast_cross_attention_mask():
    torch.manual_seed(0)
    q, tq = (torch.randn(1, 2, 7, 8, dtype=torch.float64) for _ in range(2))
    k, v, tk, tv = (torch.randn(1, 2, 5, 8, dtype=torch.float64) for _ in range(4))
    mask = torch.tensor([True, True, False, True, True])[None, None, None]
    ref = explicit_jvp(q, k, v, tq, tk, tv, mask=mask)
    with patch.object(ja.FusedAttentionJVP, "apply", Explicit.apply):
        out = ja.attention_jvp(q, k, v, tq, tk, tv, attn_mask=mask)
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b)


def flex_regime():
    allowed = [row[:] for row in FULL_JOINT]
    allowed[1][3] = allowed[3][1] = 0          # XOR drop: rem_v <-> rem_d
    allowed[6][3] = 0                          # action does not see rem_d
    for j in range(7):                         # pointmap absent: rows and columns killed
        allowed[4][j] = allowed[5][j] = allowed[j][4] = allowed[j][5] = 0
    return block_mask(SIZES, allowed)


def test_in_kernel_mask_is_one_call_for_any_mask():
    """tvm_masked: full joint, a flex regime with rows that keep no key, per-sample and per-head masks."""
    full, flex = block_mask(SIZES, FULL_JOINT), flex_regime()
    assert not bool(flex.any(-1).all())                     # the absent stream's rows have no keys
    assert check(full, in_kernel=True) == 1
    assert check(flex, in_kernel=True) == 1
    assert check(torch.stack([full, flex, full])[:, None], batch=3, in_kernel=True) == 1     # per sample
    assert check(torch.stack([full, flex]), batch=2, in_kernel=True) == 1                      # [B, Sq, Skv]
    per_head = torch.stack([torch.stack([full, flex]), torch.stack([flex, full])])             # [B, H, Sq, Skv]
    assert check(per_head, batch=2, heads=2, in_kernel=True) == 1
    torch.manual_seed(3)
    assert check(torch.rand(2, 1, 41, 41) < .3, batch=2, in_kernel=True) == 1                  # unstructured


def test_in_kernel_mask_matches_the_row_groups():
    for mask, batch in ((block_mask(SIZES, FULL_JOINT), 1), (flex_regime(), 1),
                        (torch.stack([block_mask(SIZES, FULL_JOINT), flex_regime()])[:, None], 2)):
        torch.manual_seed(4)
        S = mask.shape[-1]
        args = [torch.randn(batch, 2, S, 8, dtype=torch.float64, requires_grad=True) for _ in range(6)]
        outs = []
        with patch.object(ja.FusedAttentionJVP, "apply", Explicit.apply):
            for in_kernel in (False, True):
                o, t = ja.attention_jvp(*args, attn_mask=mask, in_kernel_mask=in_kernel)
                outs.append((o, t) + torch.autograd.grad(o.square().sum() + t.square().sum(), args))
        for a, b in zip(*outs):
            torch.testing.assert_close(a, b)


def test_in_kernel_mask_rows_without_keys_are_zero_with_zero_gradients():
    torch.manual_seed(5)
    mask = torch.rand(2, 1, 9, 9) < .5
    mask[0, 0, 2] = False
    mask[1, 0, 7] = False
    args = [torch.randn(2, 2, 9, 8, dtype=torch.float64, requires_grad=True) for _ in range(6)]
    Explicit.masks_seen.clear()
    with patch.object(ja.FusedAttentionJVP, "apply", Explicit.apply):
        o, t = ja.attention_jvp(*args, attn_mask=mask, in_kernel_mask=True)
        g = torch.autograd.grad(o.sum() + t.sum(), args)
    assert float(o[0, :, 2].abs().max()) == 0 and float(t[1, :, 7].abs().max()) == 0
    assert float(g[0][0, :, 2].abs().max()) == 0 and float(g[3][1, :, 7].abs().max()) == 0    # dq, dtq of those rows
    seen = Explicit.masks_seen[-1]
    assert seen.shape == (2, 2, 9, 9) and seen.stride(1) == 0                # heads broadcast, not copied
    assert bool(seen[0, 0, 2, 0]) and int(seen[0, 0, 2].sum()) == 1          # the opened row sees key 0 only


def test_in_kernel_mask_broadcast_cross_attention_mask():
    torch.manual_seed(0)
    q, tq = (torch.randn(2, 2, 7, 8, dtype=torch.float64) for _ in range(2))
    k, v, tk, tv = (torch.randn(2, 2, 5, 8, dtype=torch.float64) for _ in range(4))
    mask = torch.tensor([[True, True, False, True, True], [False, True, True, False, False]])[:, None, None]
    ref = explicit_jvp(q, k, v, tq, tk, tv, mask=mask)
    with patch.object(ja.FusedAttentionJVP, "apply", side_effect=Explicit.apply) as fused:
        out = ja.attention_jvp(q, k, v, tq, tk, tv, attn_mask=mask, in_kernel_mask=True)
    assert fused.call_count == 1
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b)


def test_in_kernel_mask_is_cached_per_mask_tensor_and_follows_edits():
    mask = block_mask(SIZES, FULL_JOINT)[None, None]
    first = ja._kernel_mask(mask, mask.shape[-2], mask.shape[-1])
    assert ja._kernel_mask(mask[:, :, :, :], mask.shape[-2], mask.shape[-1])[0] is first[0]   # a view of it
    mask[0, 0, 0] = False                                                                     # in-place edit
    assert ja._kernel_mask(mask, mask.shape[-2], mask.shape[-1])[0] is not first[0]


def tiled_forward(q, k, v, tq, tk, tv, mask, block_m=4, block_n=3, safe_max=True):
    """tvm/ryu_triton.py's _flash_attention_jvp_multihead_kernel with HAS_MASK, one (batch, head), line by line:
    the online softmax over key tiles with the mask read per tile. Returns (y, t_y, lse)."""
    L, L_kv, D = q.shape[0], k.shape[0], q.shape[1]
    scale = 1 / math.sqrt(D)
    ys, tys, lses = [], [], []
    for row in range(0, L, block_m):
        qb, tqb = q[row:row + block_m], tq[row:row + block_m]
        n = qb.shape[0]
        m_i = torch.full((n,), float("-inf"), dtype=q.dtype)
        l_i = torch.ones(n, dtype=q.dtype)
        acc, g_acc, p_tv_acc = (torch.zeros(n, D, dtype=q.dtype) for _ in range(3))
        mu_i = torch.zeros(n, dtype=q.dtype)
        for col in range(0, L_kv, block_n):
            kb, vb, tkb, tvb = (x[col:col + block_n] for x in (k, v, tk, tv))
            qk = qb @ kb.T
            tqk = tqb @ kb.T + qb @ tkb.T
            keep = mask[row:row + block_m, col:col + block_n]
            qk = torch.where(keep != 0, qk, torch.full_like(qk, float("-inf")))
            tqk = torch.where(keep != 0, tqk, torch.zeros_like(tqk))
            m_ij = torch.maximum(m_i, (qk * scale).max(1).values)
            m_sub = torch.where(m_ij > -3.0e38, m_ij, torch.zeros_like(m_ij)) if safe_max else m_ij
            qk = qk * scale - m_sub[:, None]
            p = qk.exp()
            alpha = (m_i - m_sub).exp()
            l_i = l_i * alpha + p.sum(1)
            acc = acc * alpha[:, None] + p @ vb
            p_tqk = p * (tqk * scale)
            mu_i = mu_i * alpha + p_tqk.sum(1)
            g_acc = g_acc * alpha[:, None] + p_tqk @ vb
            p_tv_acc = p_tv_acc * alpha[:, None] + p @ tvb
            m_i = m_ij
        m_i = m_i + l_i.log()
        y = acc / l_i[:, None]
        ys.append(y)
        tys.append((g_acc - mu_i[:, None] * y + p_tv_acc) / l_i[:, None])
        lses.append(m_i)
    return torch.cat(ys), torch.cat(tys), torch.cat(lses)


def test_masked_online_softmax_of_the_forward_kernel():
    """Rows whose first key tiles are fully masked: the kernel's m_sub keeps them finite and exact; the
    unmodified recursion (subtract m_ij = -inf) gives NaN there, which is why the kernel changed."""
    torch.manual_seed(6)
    L, L_kv, D = 11, 13, 16
    q, tq = (torch.randn(L, D, dtype=torch.float64) for _ in range(2))
    k, v, tk, tv = (torch.randn(L_kv, D, dtype=torch.float64) for _ in range(4))
    mask = torch.rand(L, L_kv) < .5
    mask[:, 0] = True                      # every row keeps a key (the wrapper's guarantee)
    mask[3:8, :7] = False                  # ... but these rows see nothing in their first two key tiles
    mask[3:8, 9] = True
    mask[9, 1:] = False                    # a row whose only key is the first one
    ref_y, ref_ty = explicit_jvp(q, k, v, tq, tk, tv, mask=mask)
    scores = (q @ k.T / math.sqrt(D)).masked_fill(~mask, float("-inf"))
    y, ty, lse = tiled_forward(q, k, v, tq, tk, tv, mask.to(torch.uint8))
    torch.testing.assert_close(y, ref_y)
    torch.testing.assert_close(ty, ref_ty)
    torch.testing.assert_close(lse, torch.logsumexp(scores, -1))      # what the backward kernels read as LSE
    naive = tiled_forward(q, k, v, tq, tk, tv, mask.to(torch.uint8), safe_max=False)[0]
    assert bool(torch.isnan(naive[3:8]).all()) and not bool(torch.isnan(naive[:3]).any())
    # Without a mask the change is inert: the same numbers as the original recursion.
    full = torch.ones(L, L_kv, dtype=torch.uint8)
    for a, b in zip(tiled_forward(q, k, v, tq, tk, tv, full), tiled_forward(q, k, v, tq, tk, tv, full, safe_max=False)):
        assert torch.equal(a, b)


def _dual_run(q, k, v, tangents, mask):
    """Helper-level reverse-over-forward: loss on (primal, tangent) of the attention output."""
    leaves = [x.clone().requires_grad_() for x in (q, k, v, *tangents)]
    with fw.dual_level():
        out = attn.scaled_dot_product_attention(
            *(fw.make_dual(p, t) for p, t in zip(leaves[:3], leaves[3:])), attn_mask=mask)
        o, to = fw.unpack_dual(out)
        loss = o.square().sum() + to.square().sum()
    return o.detach(), to.detach(), torch.autograd.grad(loss, leaves)


@pytest.fixture
def restore_backend():
    yield
    attn.set_jvp_attention_backend("explicit")


def test_backend_switch_routes_forward_ad_and_matches_explicit(restore_backend):
    torch.manual_seed(1)
    mask = block_mask(SIZES, FULL_JOINT)[None, None]
    q, k, v, tq, tk, tv = (torch.randn(1, 2, mask.shape[-1], 8, dtype=torch.float64) for _ in range(6))
    ref = _dual_run(q, k, v, (tq, tk, tv), mask)                 # explicit backend
    attn.set_jvp_attention_backend("tvm")
    with patch.object(ja, "supported", return_value=True), \
         patch.object(ja.FusedAttentionJVP, "apply", side_effect=Explicit.apply) as fused:
        out = _dual_run(q, k, v, (tq, tk, tv), mask)
    assert fused.call_count == 3                                 # one mask-free call per row group
    for a, b in zip(out[:2] + tuple(out[2]), ref[:2] + tuple(ref[2])):
        torch.testing.assert_close(a, b)


def test_masked_backend_routes_one_call_per_attention(restore_backend):
    torch.manual_seed(1)
    mask = torch.stack([block_mask(SIZES, FULL_JOINT), flex_regime()])[:, None]     # two regimes in a batch
    q, k, v, tq, tk, tv = (torch.randn(2, 2, mask.shape[-1], 8, dtype=torch.float64) for _ in range(6))
    ref = _dual_run(q, k, v, (tq, tk, tv), mask)                 # explicit backend
    counts = {}
    for backend in ("tvm", "tvm_masked"):
        attn.set_jvp_attention_backend(backend)
        with patch.object(ja, "supported", return_value=True), \
             patch.object(ja.FusedAttentionJVP, "apply", side_effect=Explicit.apply) as fused:
            out = _dual_run(q, k, v, (tq, tk, tv), mask)
        counts[backend] = fused.call_count
        for a, b in zip(out[:2] + tuple(out[2]), ref[:2] + tuple(ref[2])):
            torch.testing.assert_close(a, b)
    assert counts["tvm_masked"] == 1 and counts["tvm"] > 3       # row groups: a loop over samples and groups


def test_unsupported_calls_fall_back_to_explicit(restore_backend):
    attn.set_jvp_attention_backend("tvm")
    q, k, v, tq, tk, tv = (torch.randn(1, 2, 6, 8, dtype=torch.float32) for _ in range(6))
    with patch.object(ja.FusedAttentionJVP, "apply", side_effect=AssertionError("CPU fp32 must not use the kernel")):
        _dual_run(q, k, v, (tq, tk, tv), None)
    assert not ja.supported(q) and not ja.supported(q.bfloat16())   # CPU tensors


def test_config_validates_backend():
    assert FlowMapConfig(jvp_attention="tvm").jvp_attention == "tvm"
    assert FlowMapConfig(jvp_attention="tvm_masked").jvp_attention == "tvm_masked"
    with pytest.raises(ValueError, match="jvp_attention"):
        FlowMapConfig(jvp_attention="flash")
    with pytest.raises(ValueError):
        attn.set_jvp_attention_backend("flash")


def test_tvm_auto_resolves_by_mask_variation():
    """jvp_attention tvm_auto is a config value: tvm_masked when masks vary per sample (flex-joint), tvm otherwise."""
    from flowmap_core.attention import JVP_BACKENDS, resolve_jvp_attention_backend
    from flowmap_core.flowmap import FlowMapObjectiveConfig
    assert resolve_jvp_attention_backend("tvm_auto", True) == "tvm_masked"
    assert resolve_jvp_attention_backend("tvm_auto", False) == "tvm"
    for name in JVP_BACKENDS:
        assert resolve_jvp_attention_backend(name, True) == name
    assert "tvm_auto" not in JVP_BACKENDS   # never set as a backend itself
    FlowMapObjectiveConfig(jvp_attention="tvm_auto")
