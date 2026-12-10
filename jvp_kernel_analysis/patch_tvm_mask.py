"""Add an optional in-kernel attention mask to the vendored TVM kernels.

Applied once, on 2026-12-10, to the files as vendored (flowmap-flex-pi 49e3662); kept as the record of what
changed (tvm/SOURCE.md). Every replacement asserts how many times its anchor occurs, so it refuses any other text.

    python jvp_kernel_analysis/patch_tvm_mask.py flowmap_core/src/flowmap_core/jvp_attention/tvm
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def sub(text, old, new, count):
    found = text.count(old)
    assert found == count, f"expected {count} of {old!r:.80}, found {found}"
    return text.replace(old, new)


def keep(rows, cols, indent, tqk):
    pad = " " * indent
    lines = [
        f"{pad}if HAS_MASK:  # in-kernel attention mask (True/1 = attend); rows past seqlen_q stay open",
        f"{pad}    keep = tl.load(",
        f"{pad}        Mask + ({rows}[:, None] * stride_maskm + {cols}[None, :]),",
        f"{pad}        mask=({rows}[:, None] < seqlen_q) & ({cols}[None, :] < seqlen_k),",
        f"{pad}        other=1,",
        f"{pad}    )",
        f"{pad}    qk = tl.where(keep != 0, qk, float(\"-inf\"))",
    ]
    if tqk:
        lines.append(f"{pad}    tqk = tl.where(keep != 0, tqk, 0.0)")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- forward (ryu_triton.py)
p = root / "ryu_triton.py"
s = p.read_text()
s = sub(s, "    M,\n    MU,\n    LI,\n    # Tensor strides\n", "    M,\n    MU,\n    LI,\n    Mask,\n    # Tensor strides\n", 1)
s = sub(s, "    stride_tyd,\n    # Problem dimensions\n",
        "    stride_tyd,\n    stride_maskb,\n    stride_maskh,\n    stride_maskl,\n    # Problem dimensions\n", 1)
s = sub(s, "    scale: tl.constexpr,\n", "    scale: tl.constexpr,\n    HAS_MASK: tl.constexpr,\n", 1)
s = sub(s, "    ty_base = T_Y + pid_b * stride_tyb + pid_h * stride_tyh\n",
        "    ty_base = T_Y + pid_b * stride_tyb + pid_h * stride_tyh\n"
        "    if HAS_MASK:\n"
        "        mask_base = Mask + pid_b * stride_maskb + pid_h * stride_maskh\n", 1)
s = sub(s,
        "        qk = tl.where(mask_n[None, :], qk, float(\"-inf\"))\n"
        "        tqk = tl.where(mask_n[None, :], tqk, 0.0)\n",
        "        qk = tl.where(mask_n[None, :], qk, float(\"-inf\"))\n"
        "        tqk = tl.where(mask_n[None, :], tqk, 0.0)\n"
        "        if HAS_MASK:  # in-kernel attention mask (True/1 = attend); rows past L stay open\n"
        "            keep = tl.load(\n"
        "                mask_base + offs_m[:, None] * stride_maskl + offs_n_curr[None, :],\n"
        "                mask=mask_m[:, None] & mask_n[None, :],\n"
        "                other=1,\n"
        "            )\n"
        "            qk = tl.where(keep != 0, qk, float(\"-inf\"))\n"
        "            tqk = tl.where(keep != 0, tqk, 0.0)\n", 1)
s = sub(s,
        "        m_ij = tl.maximum(m_i, tl.max(qk * scale, 1))  # this is how ryu does it.\n"
        "        qk = qk * scale - m_ij[:, None]  # Scale and subtract max\n",
        "        m_ij = tl.maximum(m_i, tl.max(qk * scale, 1))  # this is how ryu does it.\n"
        "        if HAS_MASK:\n"
        "            # A row whose keys so far are all masked has m_ij = -inf: subtract 0 there, so that\n"
        "            # p = exp(-inf) = 0 and alpha = exp(-inf) = 0 instead of exp(-inf + inf) = NaN.\n"
        "            m_sub = tl.where(m_ij > -3.0e38, m_ij, 0.0)\n"
        "        else:\n"
        "            m_sub = m_ij\n"
        "        qk = qk * scale - m_sub[:, None]  # Scale and subtract max\n", 1)
s = sub(s, "        alpha = tl.math.exp(m_i - m_ij)\n", "        alpha = tl.math.exp(m_i - m_sub)\n", 1)
s = sub(s, "    LI: torch.Tensor | None = None,\n    return_M: bool = False,\n",
        "    LI: torch.Tensor | None = None,\n    return_M: bool = False,\n    mask: torch.Tensor | None = None,\n", 1)
s = sub(s, "    D_head_pow2 = 2 ** math.ceil(math.log2(D_head))\n",
        "    D_head_pow2 = 2 ** math.ceil(math.log2(D_head))\n"
        "    # Optional attention mask, uint8 [B, H, L, L_kv] (1 = attend; expanded dims may have stride 0). Every\n"
        "    # row must keep at least one key: a row without keys would divide by l_i = 0.\n"
        "    if mask is not None:\n"
        "        assert mask.dtype == torch.uint8 and mask.is_cuda, \"mask must be a CUDA uint8 tensor\"\n"
        "        assert mask.shape == (B, H, L, L_kv), f\"mask shape mismatch: {mask.shape}\"\n"
        "        assert L_kv == 1 or mask.stride(-1) == 1, \"mask rows must be contiguous\"\n"
        "        mask_strides = tuple(mask.stride()[:3])\n"
        "    else:\n"
        "        mask_strides = (0, 0, 0)\n", 1)
s = sub(s, "        M,\n        MU,\n        LI,\n        stride_qb,\n", "        M,\n        MU,\n        LI,\n        mask,\n        stride_qb,\n", 1)
s = sub(s, "        stride_tyd,\n        B,\n", "        stride_tyd,\n        *mask_strides,\n        B,\n", 1)
s = sub(s, "        D_head_pow2,\n        scale,\n    )\n", "        D_head_pow2,\n        scale,\n        mask is not None,\n    )\n", 1)
p.write_text(s)

# ---------------------------------------------------------------- primal backward (flash_attn_triton.py)
p = root / "flash_attn_triton.py"
s = p.read_text()
start = s.index("@triton.jit\ndef _bwd_kernel_one_col_block(")
head, tail = s[:start], s[start:]
# inner + outer signatures, and the two inner calls
tail = sub(tail, "    V,\n    Bias,\n    DO,\n", "    V,\n    Bias,\n    Mask,\n    DO,\n", 2)
tail = sub(tail, "    stride_bm,\n    stride_dom,\n    stride_dqm,\n    stride_dkn,\n    stride_dvn,\n",
           "    stride_bm,\n    stride_maskm,\n    stride_dom,\n    stride_dqm,\n    stride_dkn,\n    stride_dvn,\n", 1)
tail = sub(tail, "    stride_bb,\n    stride_bh,\n    stride_bm,\n",
           "    stride_bb,\n    stride_bh,\n    stride_bm,\n    stride_maskb,\n    stride_maskh,\n    stride_maskm,\n", 1)
tail = sub(tail, "    BIAS_TYPE: tl.constexpr,\n    IS_CAUSAL: tl.constexpr,\n",
           "    BIAS_TYPE: tl.constexpr,\n    IS_CAUSAL: tl.constexpr,\n    HAS_MASK: tl.constexpr,\n", 2)
tail = sub(tail, "        if IS_CAUSAL:\n            qk = tl.where(offs_m_curr[:, None] >= (offs_n[None, :]), qk, float(\"-inf\"))\n",
           "        if IS_CAUSAL:\n            qk = tl.where(offs_m_curr[:, None] >= (offs_n[None, :]), qk, float(\"-inf\"))\n"
           + keep("offs_m_curr", "offs_n", 8, False), 1)
tail = sub(tail, "    if BIAS_TYPE != \"none\":\n        Bias += off_b * stride_bb + off_h * stride_bh\n",
           "    if BIAS_TYPE != \"none\":\n        Bias += off_b * stride_bb + off_h * stride_bh\n"
           "    if HAS_MASK:\n        Mask += off_b * stride_maskb + off_h * stride_maskh\n", 1)
for pad in ("                ", "            "):
    tail = sub(tail, f"\n{pad}V,\n{pad}Bias,\n{pad}DO,\n", f"\n{pad}V,\n{pad}Bias,\n{pad}Mask,\n{pad}DO,\n", 1)
    tail = sub(tail, f"\n{pad}stride_bm,\n{pad}stride_dom,\n", f"\n{pad}stride_bm,\n{pad}stride_maskm,\n{pad}stride_dom,\n", 1)
    tail = sub(tail, f"\n{pad}IS_CAUSAL=IS_CAUSAL,\n", f"\n{pad}IS_CAUSAL=IS_CAUSAL,\n{pad}HAS_MASK=HAS_MASK,\n", 1)
# python wrapper
tail = sub(tail, "    do, q, k, v, o, lse, dq, dk, dv, bias=None, causal=False, softmax_scale=None\n):\n",
           "    do, q, k, v, o, lse, dq, dk, dv, bias=None, causal=False, softmax_scale=None, mask=None\n):\n", 1)
tail = sub(tail, "    # BLOCK_M = 128\n    # BLOCK_N = 64\n    # num_warps = 4\n    grid = lambda META: (\n        triton.cdiv(seqlen_k, META[\"BLOCK_N\"]) if META[\"SEQUENCE_PARALLEL\"] else 1,\n",
           "    # Optional attention mask, uint8 [batch, nheads, seqlen_q, seqlen_k] (1 = attend; expanded dims may\n"
           "    # have stride 0), the one the forward used.\n"
           "    if mask is not None:\n"
           "        assert mask.dtype == torch.uint8 and mask.is_cuda\n"
           "        assert mask.shape == (batch, nheads, seqlen_q, seqlen_k)\n"
           "        assert seqlen_k == 1 or mask.stride(-1) == 1\n"
           "        mask_strides = tuple(mask.stride()[:3])\n"
           "    else:\n"
           "        mask_strides = (0, 0, 0)\n\n"
           "    # BLOCK_M = 128\n    # BLOCK_N = 64\n    # num_warps = 4\n    grid = lambda META: (\n        triton.cdiv(seqlen_k, META[\"BLOCK_N\"]) if META[\"SEQUENCE_PARALLEL\"] else 1,\n", 1)
tail = sub(tail, "        v,\n        bias,\n        do,\n        dq_accum,\n", "        v,\n        bias,\n        mask,\n        do,\n        dq_accum,\n", 1)
tail = sub(tail, "        *bias_strides,\n        do.stride(0),\n", "        *bias_strides,\n        *mask_strides,\n        do.stride(0),\n", 1)
# (the unused _flash_attn_forward wrapper above passes the same three lines: patch the backward's only)
cut = tail.index("def _flash_attn_backward(")
tail = tail[:cut] + sub(tail[cut:], "        bias_type,\n        causal,\n        BLOCK_HEADDIM,\n", "        bias_type,\n        causal,\n        mask is not None,\n        BLOCK_HEADDIM,\n", 1)
p.write_text(head + tail)

# ---------------------------------------------------------------- tangent backward (flash_jvp_backward.py)
p = root / "flash_jvp_backward.py"
s = p.read_text()
s = sub(s, "\n    nheads,\n", "\n    Mask,\n    stride_maskb,\n    stride_maskh,\n    stride_maskm,\n    nheads,\n", 6)
s = sub(s, "\n        nheads,\n", "\n        mask,\n        *mask_strides,\n        nheads,\n", 6)
s = sub(s, "\n    BLOCK_HEADDIM: tl.constexpr,\n", "\n    BLOCK_HEADDIM: tl.constexpr,\n    HAS_MASK: tl.constexpr,\n", 11)
s = sub(s, "\n        BLOCK_HEADDIM,\n    )", "\n        BLOCK_HEADDIM,\n        mask is not None,\n    )", 6)
s = sub(s, "\n    off_h = off_hb % nheads\n",
        "\n    off_h = off_hb % nheads\n    if HAS_MASK:\n        Mask += off_b * stride_maskb + off_h * stride_maskh\n", 6)
# the five inner kernels: signature and call
s = sub(s, "\n    seqlen_q,\n    seqlen_k,\n    headdim,\n    BLOCK_HEADDIM: tl.constexpr,\n",
        "\n    Mask,\n    stride_maskm,\n    seqlen_q,\n    seqlen_k,\n    headdim,\n    BLOCK_HEADDIM: tl.constexpr,\n", 5)
s = sub(s, "\n        seqlen_q,\n        seqlen_k,\n        headdim,\n        BLOCK_HEADDIM=BLOCK_HEADDIM,\n",
        "\n        Mask,\n        stride_maskm,\n        seqlen_q,\n        seqlen_k,\n        headdim,\n        BLOCK_HEADDIM=BLOCK_HEADDIM,\n        HAS_MASK=HAS_MASK,\n", 5)
# score sites
# A: dtk and partial dk (column kernel: rows offs_m_curr, cols offs_n)
s = sub(s,
        "            qk = tl.where(offs_n[None, :] < seqlen_k, qk, float(\"-inf\"))\n\n"
        "        lse_i = tl.load(LSE + offs_m_curr)\n",
        "            qk = tl.where(offs_n[None, :] < seqlen_k, qk, float(\"-inf\"))\n"
        + keep("offs_m_curr", "offs_n", 8, False) +
        "\n        lse_i = tl.load(LSE + offs_m_curr)\n", 1)
# B: dtq and partial dq (row kernel: rows offs_m, cols offs_n_curr)
s = sub(s,
        "                qk,\n                float(\"-inf\"),\n            )\n\n"
        "        p = tl.exp(qk * softmax_scale - lse_i[:, None])\n",
        "                qk,\n                float(\"-inf\"),\n            )\n"
        + keep("offs_m", "offs_n_curr", 8, False) +
        "\n        p = tl.exp(qk * softmax_scale - lse_i[:, None])\n", 1)
# C, D: dv/dtv and partial dk (column kernels)
s = sub(s,
        "            qk = tl.where(offs_n[None, :] < seqlen_k, qk, float(\"-inf\"))\n"
        "            tqk = tl.where(offs_n[None, :] < seqlen_k, tqk, 0.0)\n",
        "            qk = tl.where(offs_n[None, :] < seqlen_k, qk, float(\"-inf\"))\n"
        "            tqk = tl.where(offs_n[None, :] < seqlen_k, tqk, 0.0)\n"
        + keep("offs_m_curr", "offs_n", 8, True), 2)
# E: row partial dq (row kernel)
s = sub(s,
        "                tqk,\n                0.0,\n            )\n\n"
        "        p = tl.exp(qk * softmax_scale - lse_i[:, None])\n",
        "                tqk,\n                0.0,\n            )\n"
        + keep("offs_m", "offs_n_curr", 8, True) +
        "\n        p = tl.exp(qk * softmax_scale - lse_i[:, None])\n", 1)
# F: preprocess (rows offs_m, cols start_n + offs_n); its tqk only ever multiplies p
s = sub(s,
        "            qk = tl.where((start_n + offs_n)[None, :] < seqlen_k, qk, float(\"-inf\"))\n",
        "            qk = tl.where((start_n + offs_n)[None, :] < seqlen_k, qk, float(\"-inf\"))\n"
        + keep("offs_m", "(start_n + offs_n)", 8, False), 1)
# python wrapper
s = sub(s, "    dtv: torch.Tensor,\n    softmax_scale=None,\n):\n", "    dtv: torch.Tensor,\n    softmax_scale=None,\n    mask=None,\n):\n", 1)
s = sub(s, "    BLOCK_HEADDIM = max(triton.next_power_of_2(d), 16)\n\n    sum_4 = torch.empty_like(lse)\n",
        "    BLOCK_HEADDIM = max(triton.next_power_of_2(d), 16)\n\n"
        "    # Optional attention mask, uint8 [batch, nheads, seqlen_q, seqlen_k] (1 = attend; expanded dims may\n"
        "    # have stride 0), the one the forward used.\n"
        "    if mask is not None:\n"
        "        assert mask.dtype == torch.uint8 and mask.is_cuda\n"
        "        assert mask.shape == (batch, nheads, seqlen_q, seqlen_k)\n"
        "        assert seqlen_k == 1 or mask.stride(-1) == 1\n"
        "        mask_strides = tuple(mask.stride()[:3])\n"
        "    else:\n"
        "        mask_strides = (0, 0, 0)\n\n"
        "    sum_4 = torch.empty_like(lse)\n", 1)
p.write_text(s)
print("patched")
