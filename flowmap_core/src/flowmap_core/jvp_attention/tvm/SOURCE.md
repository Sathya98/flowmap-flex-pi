# Vendored TVM attention-JVP kernels

- Source: https://github.com/lumalabs/tvm (commit 331c01d, 2026-02-13), `jvp_utils/`
  (Zhou, Parger, Haque, Song — *Terminal Velocity Matching*, arXiv 2511.19797).
- Files: `ryu_triton.py` (fused forward + JVP), `flash_attn_triton.py` (FA2 Triton primal
  backward), `flash_jvp_backward.py` (backward through the JVP). Unmodified until
  2026-12-10 (flowmap-flex-pi 49e3662 holds the vendored text).
- **Modified 2026-12-10: optional in-kernel attention mask** (`HAS_MASK`, compiled out when no
  mask is passed, so mask-free calls run the vendored code):
  - every kernel that recomputes the scores takes `Mask` (uint8 `[B, H, Sq, Skv]`, 1 = attend;
    batch and head may be broadcast with stride 0) and sets the masked scores to -inf (and
    the masked tangent scores to 0) before the softmax weights are formed: the forward
    (`_flash_attention_jvp_multihead_kernel`), the primal backward (`_bwd_kernel`) and the
    six tangent-backward kernels (preprocess sums, dtk, dtq, dv/dtv, partial dk, partial dq);
  - the forward's online softmax subtracts 0 instead of the running maximum while a row has
    seen only masked keys (the maximum is -inf there, and -inf - -inf is NaN);
  - rows past the sequence length (tile padding) read the mask as open, as without a mask;
  - every real row must keep at least one key. `../__init__.py` (`_kernel_mask`) gives a row
    without keys key 0 and zeroes its outputs afterwards.
  The script that made the edits from the vendored text: `jvp_kernel_analysis/patch_tvm_mask.py`
  (design and validation: faster-wams notes/tvm-kernel-mask.md).
- License: **CC BY-NC-SA 4.0** (`LICENSE-TVM`) — non-commercial, share-alike; derivatives
  of these files inherit it. Accepted for this project for now (2026-09-26); alternatives
  may be revisited later (see `jvp_kernel_analysis/README.md`).
- Wiring (ours): `../__init__.py`. Evaluation: `jvp_kernel_analysis/`.
