#!/usr/bin/env python
"""GPU validation of the in-kernel attention mask of the TVM fused attention-JVP kernels (``tvm_masked``).

Needs only flowmap_core and one CUDA GPU (no model, no data). Stages (``--skip`` any):

  unmasked  The modified kernels without a mask against the kernels as vendored (read from git at
            ``--reference-rev``): o, tangent, the saved statistics and all six gradients must be
            bit-identical, so every run that uses ``tvm`` today is unaffected.
  masked    The in-kernel mask against an FP64 reference, next to the row-group path (the same kernels,
            mask-free calls on gathered rows; the validated baseline) and the explicit FP32 path: relative
            error of o, tangent and the six gradients of a random loss through both outputs. Masks:
            RoboTwin-sized full joint, flex-joint regimes (with rows that keep no key), a batch of
            different regimes, unstructured masks, rows whose leading key tiles are masked, rows with one
            key, per-head masks, cross-attention with per-sample key masks, short and odd lengths.
            Pass: finite everywhere, and each error <= 3x the row-group path's + 2e-3.
  timing    Forward + backward of one attention call (RoboTwin joint attention: 1,193 tokens, 24 heads,
            head dim 128): explicit, row groups, in-kernel mask; full joint (one shared mask) and
            flex-joint (a different mask per sample) at batch 2 and 4. Median ms and peak memory.
  poison    Row-group and in-kernel paths again on free memory filled with 0x7f bytes: a buffer entry that a
            kernel reads without writing it, or an output entry it leaves unwritten, is invisible on fresh
            (zero) memory and shows here. Pass: finite and equal to the clean run to rounding.

    python jvp_kernel_analysis/validate_tvm_mask.py --out runs/diagnostics/tvm_mask_validation_x
"""
import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.autograd import forward_ad as fw

from flowmap_core import jvp_attention as ja
from flowmap_core.attention import _explicit_attention

REPO = Path(__file__).resolve().parent.parent
TVM = "flowmap_core/src/flowmap_core/jvp_attention/tvm"
GiB = 2 ** 30
# RoboTwin joint attention token groups: ff_v, rem_v, ff_d, rem_d, ff_p, rem_p, action (1,193 tokens).
SIZES = [120, 240, 147, 294, 120, 240, 32]
FULL_JOINT = [[1, 0, 1, 0, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0], [1, 0, 1, 0, 1, 0, 0],
              [1, 1, 1, 1, 1, 1, 0], [1, 0, 1, 0, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0],
              [1, 1, 1, 1, 1, 1, 1]]
NAMES = ("q", "k", "v", "tq", "tk", "tv")


def log(message):
    print(message, flush=True)


def block_mask(sizes, allowed, device):
    edges = [0]
    for n in sizes:
        edges.append(edges[-1] + n)
    mask = torch.zeros(edges[-1], edges[-1], dtype=torch.bool, device=device)
    for i in range(len(sizes)):
        for j in range(len(sizes)):
            if allowed[i][j]:
                mask[edges[i]:edges[i + 1], edges[j]:edges[j + 1]] = True
    return mask


def flex_allowed(present, joint, absent_rows_dead):
    """A flex-joint-like regime over the 7 token groups. ``present``/``joint``: (video, dino, pointmap).
    An absent stream's anchor is hidden from everyone; its future is still denoised (cross-modal) unless
    ``absent_rows_dead``, which removes its rows and columns altogether (rows without keys)."""
    allowed = [[0] * 7 for _ in range(7)]
    anchors, futures = (0, 2, 4), (1, 3, 5)
    for s in range(3):
        for t in range(3):
            if present[t]:
                allowed[anchors[s]][anchors[t]] = 1          # anchors read the present anchors
                allowed[futures[s]][anchors[t]] = 1
                allowed[6][anchors[t]] = 1
            if s == t or (joint[s] and joint[t]):
                allowed[futures[s]][futures[t]] = 1          # futures see each other when both are joint
        if joint[s]:
            allowed[6][futures[s]] = 1                       # the action reads a joint future
    allowed[6][6] = 1
    for s in range(3):
        if not present[s]:
            for j in range(7):
                allowed[anchors[s]][j] = allowed[j][anchors[s]] = 0
                if absent_rows_dead:
                    allowed[futures[s]][j] = allowed[j][futures[s]] = 0
    return allowed


def regimes(device):
    specs = [((1, 1, 1), (1, 1, 1), False), ((1, 0, 1), (1, 0, 1), False), ((0, 1, 1), (0, 0, 1), True),
             ((1, 1, 0), (1, 1, 0), True), ((1, 0, 0), (0, 0, 0), False), ((0, 1, 1), (1, 1, 0), False)]
    return [block_mask(SIZES, flex_allowed(*spec), device) for spec in specs]


def reference_jvp(q, k, v, tq, tk, tv, mask):
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    ds = (tq @ k.transpose(-2, -1) + q @ tk.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    s = s.masked_fill(~mask, float("-inf")) if mask is not None else s
    empty = torch.isneginf(s).all(-1, keepdim=True)
    p = torch.softmax(torch.where(empty, torch.zeros_like(s), s), -1)
    p = torch.where(empty, torch.zeros_like(p), p)
    dp = p * (ds - (p * ds).sum(-1, keepdim=True))
    return p @ v, dp @ v + p @ tv


def explicit_jvp(q, k, v, tq, tk, tv, mask):
    with fw.dual_level():
        out = _explicit_attention(*(fw.make_dual(p, t) for p, t in zip((q, k, v), (tq, tk, tv))), attn_mask=mask)
        o, to = fw.unpack_dual(out)
    return o, to


def groups_jvp(q, k, v, tq, tk, tv, mask):
    return ja.attention_jvp(q, k, v, tq, tk, tv, attn_mask=mask)


def kernel_jvp(q, k, v, tq, tk, tv, mask):
    return ja.attention_jvp(q, k, v, tq, tk, tv, attn_mask=mask, in_kernel_mask=True)


def rel(a, b):
    """Relative error; where the reference is exactly zero (one key per row: the query and key gradients vanish),
    the RMS of the absolute error, which is what the tolerance can be compared with."""
    difference, norm = (a.double() - b.double()).norm(), b.double().norm()
    return float(difference / norm) if norm > 0 else float(difference / math.sqrt(b.numel()))


def inputs(batch, heads, seq_q, seq_kv, dim, device, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    make = lambda s: torch.randn(batch, heads, s, dim, generator=gen, device=device, dtype=torch.bfloat16)
    q, k, v, tq, tk, tv = make(seq_q), make(seq_kv), make(seq_kv), make(seq_q), make(seq_kv), make(seq_kv)
    wo, wt = (torch.randn(batch, heads, seq_q, dim, generator=gen, device=device, dtype=torch.float64) for _ in range(2))
    return (q, k, v, tq, tk, tv), (wo, wt)


def run(fn, tensors, weights, mask, dtype):
    leaves = [x.detach().to(dtype).requires_grad_() for x in tensors]
    o, to = fn(*leaves, mask)
    grads = torch.autograd.grad((o.double() * weights[0]).sum() + (to.double() * weights[1]).sum(), leaves)
    return (o.detach(), to.detach(), *grads)


def errors(out, ref):
    return {name: rel(a, b) for name, a, b in zip(("o", "tangent") + tuple("d" + n for n in NAMES), out, ref)}


# ------------------------------------------------------------------------------------------- unmasked
def load_reference(out, rev):
    """The three kernel files as committed at ``rev`` (before the mask), imported as a private package."""
    target = out / "reference_tvm"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("ryu_triton.py", "flash_attn_triton.py", "flash_jvp_backward.py"):
        text = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{TVM}/{name}"], check=True,
                              capture_output=True, text=True).stdout
        (target / name).write_text(text)
    modules = {}
    for name in ("ryu_triton", "flash_attn_triton", "flash_jvp_backward"):
        spec = importlib.util.spec_from_file_location("reference_tvm_" + name, target / f"{name}.py")
        modules[name] = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = modules[name]
        spec.loader.exec_module(modules[name])
    return (modules["ryu_triton"].flash_attention_jvp_multihead_triton_kernel_wrapper,
            modules["flash_attn_triton"]._flash_attn_backward, modules["flash_jvp_backward"]._flash_attn_backward)


def stage_unmasked(device, out, rev):
    """Reference and current kernels twice each, alternating, on the same inputs. ``bit_identical`` compares the
    first run of each. The repeats measure what the kernels reproduce of themselves: where the vendored kernels do
    not repeat bit for bit, bit identity cannot be the gate, and the shape passes when the two kernel sets differ by
    no more than twice what the vendored kernels differ from themselves, output by output."""
    reference = load_reference(out, rev)
    current = ja._kernels()
    names = ("o", "tangent") + tuple("d" + n for n in NAMES)

    def once(kernels, tensors, weights):
        saved = ja._kernels
        ja._kernels = lambda: kernels
        try:
            leaves = [x.detach().requires_grad_() for x in tensors]
            o, to = ja.FusedAttentionJVP.apply(*leaves)
            grads = torch.autograd.grad((o.double() * weights[0]).sum() + (to.double() * weights[1]).sum(), leaves)
        finally:
            ja._kernels = saved
        return (o.detach(), to.detach(), *grads)

    def compare(a, b):
        table = {}
        for name, x, y in zip(names, a, b):
            d = (x.float() - y.float()).abs()
            if bool((d > 0).any()):
                table[name] = dict(elements=int((d > 0).sum()), of=d.numel(), max_abs=float(d.max()),
                                   max_value=float(y.float().abs().max()))
        return table

    worst = lambda table: max((entry["max_abs"] for entry in table.values()), default=0.0)
    results = {}
    for batch, heads, seq_q, seq_kv, dim in ((1, 24, 1193, 1193, 128), (2, 24, 1193, 129, 128), (2, 4, 129, 257, 64),
                                             (3, 2, 64, 64, 128), (1, 8, 33, 500, 128), (4, 24, 1193, 1193, 128)):
        tensors, weights = inputs(batch, heads, seq_q, seq_kv, dim, device, seed=seq_q + seq_kv)
        ref1, cur1, ref2, cur2 = (once(kernels, tensors, weights) for kernels in (reference, current, reference, current))
        between, ref_repeat, cur_repeat = compare(cur1, ref1), compare(ref2, ref1), compare(cur2, cur1)
        within = all(entry["max_abs"] <= 2 * ref_repeat.get(name, {}).get("max_abs", 0.0)
                     for name, entry in between.items())
        key = f"B{batch}_H{heads}_Sq{seq_q}_Skv{seq_kv}_D{dim}"
        results[key] = dict(bit_identical=not between, max_abs_difference=worst(between),
                            reference_repeats=not ref_repeat, current_repeats=not cur_repeat,
                            within_reference_repeat=within, finite=all(bool(torch.isfinite(x).all()) for x in cur1),
                            current_vs_reference=between, reference_vs_itself=ref_repeat, current_vs_itself=cur_repeat)
        log(f"  unmasked {key}: {json.dumps(results[key])}")
    results["bit_identical"] = all(r["bit_identical"] for r in results.values())
    results["pass"] = all((r["bit_identical"] or r["within_reference_repeat"]) and r["finite"]
                          for r in results.values() if isinstance(r, dict))
    return results


# --------------------------------------------------------------------------------------------- poison
def poison(device, gib=24):
    """Fill the allocator's free blocks with the byte 0x7f and release them: the next ``torch.empty`` returns that
    memory (3.4e38 read as bf16 or float32). A kernel that reads a buffer entry it never wrote, or leaves an output
    entry unwritten, then shows up as an inf, a NaN or a huge value; on fresh memory (zeros, as a test in a new
    process usually sees) the same defect is invisible."""
    blocks = []
    try:
        blocks.append(torch.full((gib * GiB,), 0x7f, dtype=torch.uint8, device=device))
    except torch.OutOfMemoryError:
        blocks.append(torch.full((gib * GiB // 4,), 0x7f, dtype=torch.uint8, device=device))
    for size in (256, 4096, 65536, 600_000):       # the small pool (blocks below 1 MiB)
        blocks.extend(torch.full((size,), 0x7f, dtype=torch.uint8, device=device) for _ in range(256))
    del blocks


def stage_poison(device):
    """Every path twice on the same inputs, the second time on poisoned free memory. Pass: the second run is finite
    and equals the first to rounding (1e-2 of the output's largest value)."""
    full = block_mask(SIZES, FULL_JOINT, device)
    S = full.shape[0]
    jobs = [(name, mask, b, h, sq, sk, d) for name, mask, b, h, sq, sk, d in cases(device)]
    jobs += [("no_mask_1193", None, 2, 24, S, S, 128), ("no_mask_129_257", None, 2, 4, 129, 257, 64)]
    names = ("o", "tangent") + tuple("d" + n for n in NAMES)
    results, ok = {}, True
    for index, (name, mask, batch, heads, seq_q, seq_kv, dim) in enumerate(jobs):
        tensors, weights = inputs(batch, heads, seq_q, seq_kv, dim, device, seed=500 + index)
        entry = {}
        for label, fn in (("row_groups", groups_jvp), ("in_kernel", kernel_jvp)):
            if mask is None and label == "in_kernel":
                continue                           # without a mask both labels are the same mask-free call
            if label == "row_groups" and mask is not None and mask.dim() == 4 and mask.shape[1] > 1:
                continue
            try:
                torch.cuda.empty_cache()
                clean = run(fn, tensors, weights, mask, torch.bfloat16)
                worst, bad = 0.0, []
                for repeat in range(2):
                    poison(device)
                    dirty = run(fn, tensors, weights, mask, torch.bfloat16)
                    for n, a, b in zip(names, dirty, clean):
                        scale = float(b.float().abs().max())
                        diff = float((a.float() - b.float()).abs().max()) if bool(torch.isfinite(a).all()) else float("inf")
                        worst = max(worst, diff / max(scale, 1e-12))
                        if not diff <= 1e-2 * max(scale, 1e-12) and n not in bad:
                            bad.append(n)
                    del dirty
                entry[label] = dict(worst_relative_difference=worst, outputs_changed=bad)
                ok &= not bad
            except Exception as error:             # noqa: BLE001
                entry[label] = {"error": f"{type(error).__name__}: {error}"[:300]}
                ok = False
        results[name] = entry
        log(f"  poison {name}: {json.dumps(entry)}")
    results["pass"] = ok
    return results


# --------------------------------------------------------------------------------------------- masked
def cases(device):
    reg = regimes(device)
    full = block_mask(SIZES, FULL_JOINT, device)
    gen = torch.Generator(device=device).manual_seed(7)
    rand = lambda *shape, p: torch.rand(*shape, generator=gen, device=device) < p
    S = full.shape[0]
    out = []                                       # (name, mask, batch, heads, seq_q, seq_kv, head dim)
    out.append(("full_joint", full, 1, 24, S, S, 128))
    out.append(("flex_regime_cross_modal", reg[1], 1, 24, S, S, 128))
    out.append(("flex_regime_rows_without_keys", reg[2], 1, 24, S, S, 128))
    out.append(("batch_of_4_regimes", torch.stack([reg[0], reg[1], reg[2], reg[5]])[:, None], 4, 24, S, S, 128))
    out.append(("batch_of_2_regimes_3d_mask", torch.stack([reg[3], reg[4]]), 2, 24, S, S, 128))
    out.append(("random_density_0.5", rand(2, 1, S, S, p=.5), 2, 24, S, S, 128))
    out.append(("random_density_0.05", rand(2, 1, 257, 257, p=.05), 2, 24, 257, 257, 128))
    lead = torch.zeros(S, S, dtype=torch.bool, device=device)
    lead[:, -40:] = True                           # every row: only the last 40 keys (leading tiles masked)
    lead[: S // 2, :64] = True                     # the first half also sees the first two tiles
    out.append(("leading_key_tiles_masked", lead, 1, 24, S, S, 128))
    one = torch.zeros(300, 300, dtype=torch.bool, device=device)
    one[torch.arange(300), torch.randint(300, (300,), generator=gen, device=device)] = True
    out.append(("one_key_per_row", one, 2, 8, 300, 300, 128))
    out.append(("per_head_masks", rand(2, 6, 129, 129, p=.4), 2, 6, 129, 129, 128))
    keys = rand(3, 1, 1, 129, p=.7)
    keys[..., 0] = True
    out.append(("cross_attention_key_masks", keys, 3, 24, S, 129, 128))
    out.append(("action_expert_32_tokens", rand(2, 1, 32, 32, p=.6), 2, 24, 32, 32, 128))
    for seq in (33, 64, 127, 128, 129):
        out.append((f"random_len_{seq}_dim64", rand(1, 1, seq, seq, p=.5), 1, 4, seq, seq, 64))
    dead = rand(2, 1, 200, 200, p=.5)
    dead[0, 0, 5:70] = False                       # 65 rows without keys in sample 0 (more than one tile)
    dead[1, 0, 199] = False
    out.append(("rows_without_keys_random", dead, 2, 8, 200, 200, 128))
    return out


def stage_masked(device):
    results, ok = {}, True
    for index, (name, mask, batch, heads, seq_q, seq_kv, dim) in enumerate(cases(device)):
        tensors, weights = inputs(batch, heads, seq_q, seq_kv, dim, device, seed=100 + index)
        m4 = ja._mask4(mask, seq_q, seq_kv)
        ref = run(reference_jvp, tensors, weights, m4, torch.float64)
        entry = {"density": float(m4.float().mean()), "rows_without_keys": int((~m4.any(-1)).sum())}
        outs = {}
        for label, fn in (("explicit_fp32", explicit_jvp), ("row_groups", groups_jvp), ("in_kernel", kernel_jvp)):
            if label == "row_groups" and mask.dim() == 4 and mask.shape[1] > 1:
                continue                           # the row-group path has no per-head masks
            try:
                outs[label] = run(fn, tensors, weights, m4 if label == "explicit_fp32" else mask, torch.bfloat16)
                entry[label] = errors(outs[label], ref)
            except Exception as error:             # noqa: BLE001 (report and continue with the other cases)
                entry[label] = {"error": f"{type(error).__name__}: {error}"[:300]}
        kernel = entry.get("in_kernel", {})
        finite = "in_kernel" in outs and all(bool(torch.isfinite(x).all()) for x in outs["in_kernel"])
        baseline = entry.get("row_groups") if isinstance(entry.get("row_groups"), dict) and "o" in entry.get("row_groups", {}) \
            else entry.get("explicit_fp32", {})
        passed = finite and "o" in kernel and all(kernel[key] <= 3 * baseline.get(key, 0) + 2e-3 for key in kernel)
        if "in_kernel" in outs and "row_groups" in outs:
            entry["in_kernel_vs_row_groups"] = errors(outs["in_kernel"], outs["row_groups"])
        entry.update(finite=finite, passed=passed)
        ok &= passed
        results[name] = entry
        log(f"  masked {name}: pass={passed} density={entry['density']:.3f} in_kernel={json.dumps(kernel)}")
        if not passed:
            log(f"    baseline={json.dumps(baseline)}")
    results["pass"] = ok
    return results


# --------------------------------------------------------------------------------------------- timing
def bench(fn, warmup=3, repeats=12):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    times.sort()
    return dict(median_ms=round(times[len(times) // 2], 2), min_ms=round(times[0], 2),
                peak_extra_gib=round((torch.cuda.max_memory_allocated() - base) / GiB, 3))


def stage_timing(device):
    reg = regimes(device)
    full = block_mask(SIZES, FULL_JOINT, device)
    S = full.shape[0]
    results = {}
    for batch in (2, 4):
        masks = {"full_joint_shared": full[None, None],
                 "flex_per_sample": torch.stack([reg[i % len(reg)] for i in range(1, batch + 1)])[:, None]}
        for mask_name, mask in masks.items():
            tensors, weights = inputs(batch, 24, S, S, 128, device, seed=batch)
            m4 = ja._mask4(mask, S, S)
            entry = {"density": float(m4.float().mean())}
            for label, fn in (("explicit_fp32", explicit_jvp), ("row_groups", groups_jvp), ("in_kernel", kernel_jvp)):
                def call(fn=fn, label=label):
                    # A fresh mask tensor per call, as the model builds one per forward (no plan reuse across calls).
                    fresh = (m4 if label == "explicit_fp32" else mask).clone()
                    run(fn, tensors, weights, fresh, torch.bfloat16)
                try:
                    entry[label] = bench(call)
                except torch.OutOfMemoryError:
                    entry[label] = {"error": "out of memory"}
                    torch.cuda.empty_cache()
            if "median_ms" in entry.get("row_groups", {}) and "median_ms" in entry.get("in_kernel", {}):
                entry["in_kernel_speedup_vs_row_groups"] = round(entry["row_groups"]["median_ms"] / entry["in_kernel"]["median_ms"], 2)
            results[f"B{batch}_{mask_name}"] = entry
            log(f"  timing B{batch} {mask_name}: {json.dumps(entry)}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip", nargs="*", default=[], choices=["unmasked", "masked", "timing", "poison"])
    parser.add_argument("--reference-rev", default="49e3662",
                        help="git revision holding the kernels as vendored (before the mask)")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "the Triton kernels need a CUDA GPU"
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    import triton
    report = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, triton=triton.__version__,
                  revision=subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                          text=True).stdout.strip())
    log(json.dumps(report))
    for name, stage in (("unmasked", lambda: stage_unmasked(device, args.out, args.reference_rev)),
                        ("masked", lambda: stage_masked(device)), ("timing", lambda: stage_timing(device)),
                        ("poison", lambda: stage_poison(device))):
        if name in args.skip:
            continue
        log(f"== {name}")
        try:
            report[name] = stage()
        except Exception as error:                 # noqa: BLE001 (keep the other stages' results)
            import traceback
            traceback.print_exc()
            report[name] = {"pass": False, "error": f"{type(error).__name__}: {error}"[:2000]}
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    verdict = {name: report[name].get("pass") for name in ("unmasked", "masked", "poison") if name in report}
    log(f"VERDICT {json.dumps(verdict)}")
    sys.exit(0 if all(v for v in verdict.values()) else 1)


if __name__ == "__main__":
    main()
