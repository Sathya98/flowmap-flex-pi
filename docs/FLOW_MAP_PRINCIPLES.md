# Flow maps across our models: the principles, in one place

This is the porting contract for every model we turn from flow matching (FM) into a two-time flow map. It collects
what the FlexPi implementation established (`docs/FLOW_MAPS.md` and `.claude/context/*` hold the details) and what
the two later ports added:
- the diffsynth Wan2.2-TI2V-5B world model (`fm-diffsynth-studio`, branch `flowmap`;
  `faster-wams/notes/diffsynth-flowmap-wm.md`, `notes/diffsynth-lsd-instability-analysis.md`);
- FLUX 3 Action (`faster-flux-action`, branch `flow-map-dev`; `notes/flux-flowmap-lsd.md`).

Shared code is `flowmap_core/` (its README lists the modules). Each section ends with where the rule lives.

## 1. What a flow map is, and what changes

- **Noise coordinates.** σ = 1 is noise and σ = 0 is data. The map is `X(s, t, x) = x + (t − s) · v(x, s, t)` for
  `t ≤ s`.
- **On the diagonal** (`t = s`), `v` is the FM velocity, and the identity boundary `X(s, s, x) = x` holds exactly.
- **One network call can jump any interval.** The same weights sample at NFE 1, 2, 4… with no retraining per NFE.
- **Only the denoiser's conditioning and its sampling loop change.** Encoders, data and streams stay as they are.
- **Shared trajectory.** Every generated stream (video, action, depth, DINO…) moves along **one** shared σ
  trajectory. Conditioning tokens stay at σ = 0. One joint network evaluation is 1 NFE, however many streams it
  denoises.

## 2. Objectives (`flowmap_core.flowmap.map_residuals`)

| objective | family | off-diagonal condition | derivative |
|---|---|---|---|
| `lmd` | distillation (frozen FM teacher) | Lagrangian `∂_t X = v_teacher(X, t)` | forward-AD `∂_t` |
| `emd` | distillation | Eulerian (source time + spatial JVP) | `∂_s` + spatial JVP |
| `pfmm` | distillation | regress K teacher Euler steps into one jump | none |
| `lsd` | self-distillation | Lagrangian against the current model's diagonal | `∂_t` |
| `esd` | self-distillation | Eulerian | `∂_s` + no-grad spatial |
| `psd_m` / `psd_u` | self-distillation | two-jump composition | none |

- **LSD residual:** `v + (t − s) ∂_t v − sg(v(X(s,t,x), t, t))`.
- **Gradient placement** follows Boffi 2025 Eq. 94:
  - Teacher predictions and spatial JVPs are detached.
  - Temporal derivatives stay differentiable.
  - `detach_derivatives` (semigradient) is an ablation only; residuals rose in small tests.
  - `lmd_teacher_gradient=full` also backpropagates through the teacher's input. It is the primary LMD choice.
- **Self-distillation mixture:**
  - 75% diagonal FM examples, 25% off-diagonal.
  - The split is **per microstep**: every rank and every example of a microstep take one branch.
  - Why: ZeRO and FSDP run ranks in lockstep, so a per-example split made ~68% of FlexPi's microsteps pay for a
    JVP. Use `update_diagonal_mask`, or FLUX's `objective.branch_schedule` (whole microsteps, with an optional
    warmup or ramp).
- **The diagonal is the FM loss of the baseline, unchanged.** Same weighting and same time law. The diffsynth F3
  fix aligned these; without it, a "diagonal gap" mixes sharing the backbone with a weighting difference.
- **Off-diagonal weighting.** The learned two-time weight (`TimeLossWeight`, `exp(−w) L + w`) is the reference
  recipe, but it was **inert at fine-tune learning rates** in the WM study: `exp(−w)` stayed at 0.7–0.8 against an
  optimum of ~9. The parameter-free binned normaliser was **withdrawn**: it amplified the small-jump, JVP-noise
  regime. Default for new ports: no off-diagonal weighting.
- **Always log raw residuals.** A weighted objective can be negative and is no evidence by itself.

## 3. Times

- **Diagonal law.** Self-distillation needs the diagonal trained at **every** t, because targets query it at the
  jump's end (t = 0 for a one-step map).
  - A law that almost never visits low σ starves those targets. FLUX's logit-logistic + shift 42 has
    P(t < 0.5) ≈ 0.3%.
  - Mix in uniform draws. FLUX: `train_timestep_uniform_fraction = 0.5`, used for **both** the map and its FM
    baseline.
- **Off-diagonal pairs** (`training_time_pairs_mixed`):
  - `uniform_triangle`: uniform area over `0 ≤ t ≤ s ≤ 1`.
  - `uniform_jump`: jump size uniform, then source uniform.
  - `inference_grid`: exactly the K-step jumps.
  - `grid_fraction`: a Bernoulli share drawn on the grid.
  - `curriculum` (strip width growing 0.25 → 1) was worse for LMD on RoboTwin.
- **Inference grid:** `inference_nodes(K, shift)`, the same rational shift as the model's FM sampler. FLUX: shift
  5, K = 2 → 1, 0.833, 0. A narrow `strip_width` must cover every inference jump; with shift 6, K = 2 has a jump
  of 6/7.
- **Time stays float32**, even when latents are bf16. Under bf16, t near 1 collapses.

## 4. Network surgery (the second time)

- **Δ embedding.**
  - Embed **Δ = t − s** next to s with the same MLP shape as the time embedder.
  - Its **last layer is zero-initialised**, and it is centred: `vec = time(s) + d(emb(Δ)) − d(emb(0))`.
  - At init the map is the FM model **bit for bit** (gate §8).
  - After training, Δ = 0 is still exactly the single-time path. Skip the Δ path entirely on the diagonal, for
    conditioning tokens and for the text.
- **Δ is a low-frequency input.** `delta_scale = 10`, not the 1000 the s embedding uses.
  - With 1000, the sinusoid's derivative gain (~241) made the Δ MLP the amplifier of every blow-up in the WM study
    (F1).
  - With 10 the gain is 2.4, and the Δ path still resolves |Δ| ≤ 1 (~7 sinusoid pairs wrap).
  - Initialise its first layer freshly, not by copying the 1000-scale s embedder.
- **Per-token (s, Δ).** Every token carries its own pair. FLUX already had per-token time vectors; diffsynth needed
  the batched branch and per-sample σ.
- **Where it enters:** wherever the s embedding goes (AdaLN modulation of every block and the head). FLUX:
  `time_in_delta`, its own fp32 FSDP group like `time_in`.
- **Checkpoints:**
  - A checkpoint without Δ keys loads with Δ at its init, which is the FM model (missing-key gate).
  - Key-shape hashes (diffsynth's detection) need a registered hash per new key set.
  - Exports carry `flow_map` and `delta_scale`.
- **Fresh modules get their own parameter group.** The Δ MLP is the one from-scratch module in a fine-tuned model:
  FLUX's `delta` group, on the heads' schedule with `delta_lr_mult`.

## 5. Forward-mode AD through a DiT (the machinery)

The Lagrangian objectives need `∂_t v`, which is reverse-over-forward. What it took:

- **Attention:**
  - Fused SDPA and flash kernels have no forward-AD rule, so attention under a dual level goes through
    `flowmap_core.attention.scaled_dot_product_attention`.
  - `explicit`: FP32, L×L, exact, any GPU. `set_explicit_head_chunk(n)` runs it in head groups, each in its own
    dual checkpoint, so the transient is one group's L×L.
  - `tvm`: the Terminal Velocity Matching fused Triton kernels (CC BY-NC-SA 4.0, recorded in run manifests).
    3.8× faster per call and ~10× less memory than explicit on FlexPi; grads match explicit at cosine 0.99997.
    Masks are split into mask-free row groups.
  - **TVM needs 192 KB of shared memory at head dim 128 and does not compile on A100 (163 KB): H100 only.** Its
    smaller tile configs are disabled upstream as wrong for L % 128 ≠ 0.
  - **TVM is wrong for single-token sequences** (one query or one key): dq/dk ≈ 1e25 against an fp64 reference,
    whose exact value is 0. Every length from 2 to 2,893 matched explicit's bf16 error. FLUX's one-token state
    stream exposed it (first gate: gradient cosine 0.38). `jvp_attention.supported` now sends lengths below 2 to
    explicit.
  - **Gate every new model** with the full-gradient cosine against explicit (§8.7). Kernel tests at one shape do
    not cover a model's other attention calls.
- **LayerNorm → `ForwardADLayerNorm`.** The native LayerNorm JVP returned an FP32 tangent with a BF16 primal, which
  crashed FlexPi's job 26868647.
- **RMSNorm and RoPE** are plain elementwise math: fine as they are. FLUX's upcast to float32 even for float64
  inputs; patch them only in the fp64 finite-difference gate.
- **In-place ops on duals** (FLUX's `LastLayer` `mul_`/`add_`) work.
- **Activation checkpointing must carry duals** (`flowmap_core.checkpoint`). Torch's checkpoint has no JVP rule.
  Without it FlexPi OOMed at 93.2/93.3 GiB (job 26883597).
  - On torch ≥ 2.10 use `reentrant_dual_checkpoint`. Under a dual level the non-reentrant checkpoint drops saved
    primals but **not their tangents**: ~2 GiB per FLUX block at 2,893 tokens, held until the dual level exits.
  - The reentrant form keeps 0.32 GiB instead of 12.3 after 6 blocks. It builds no graph in the forward and
    recomputes in a fresh dual level in backward.
  - Grads are identical to plain reverse-over-forward (fp64).
- **Distributed:**
  - **DeepSpeed ZeRO-2** (FlexPi, diffsynth) works. Versions 0.18.0–0.18.6 need the hook-count patch
    (`deepspeed_compat`).
  - **FSDP2** (FLUX) needs `fsdp_compat.patch_fsdp2_forward_ad()`: its `RegisterPostBackwardFunction` has no
    `jvp`, and the identity `jvp` must return views. With it, 2-rank FSDP2 LSD grads equal the single-process
    ones (8e-7).
  - Every rank must run the same forwards in the same order: same branch, same number of chunks, diagnostics on
    every rank.
- **Validated torches:**
  - FlexPi: 2.7.1 / Triton 3.3.1.
  - diffsynth: 2.11 / Triton 3.6.
  - FLUX: 2.10 / Triton 3.6.
  - The 51 `flowmap_core` tests pass on 2.10 and 2.11. Re-validate the workarounds on any new torch.

## 6. Cost and efficiency

- **Encode once.** Latent caches on `flowmap_core.latent_store.ArrayStore`: FlexPi, diffsynth (stride 4) and FLUX
  (stride 8, 671,567 windows).
  - Encoders dominated FlexPi's "13 s/example floor".
  - A cache must be bitwise to the online encode on the same GPU type. Check it with a parity gate.
- **Per-branch microbatches.** JVP microsteps are much more expensive than diagonal ones: give the off-diagonal
  branch smaller chunks (FLUX `off_microbatch`; diffsynth `D18 D18 O6 O6`).
  - Draw the chunked microstep's (s, t) and noise **once**, so the chunk size changes memory, not the update.
- **Measured costs:**

  | Model | Off-diagonal window | FM window | Ratio | Per update (75/25) |
  |---|---|---|---|---|
  | FLUX, explicit head-chunked JVP, A100 | 9.3 s | 0.72 s | ~13× | ~4× FM |
  | FlexPi, 4×H100, batch 192, TVM + cache | — | — | — | LSD ~30 s, LMD ~72 s |
- **Whole-microstep CUDA graphs** (`graphs.CapturedStep`, 2.2× at mb 1 on FlexPi) and the background EMA fold are
  later levers.

## 7. Stability (what blew up, and the defaults that followed)

- **The WM study:** cold-start LSD on a fine-tuned 5B trunk blew up repeatedly.
  - At Δ scale 1000 it blew up at update ~110 in every arm.
  - Even at scale 10 it blew up at the constant peak lr, then recovered.
  - Every spike began right after warmup reached the peak.
- **Defaults:**
  - Δ scale 10.
  - Warmup ≥ 500 updates.
  - A fine-tune lr (2e-5 at batch 192 in the WM).
  - Global clip 1.0, logging the clip coefficient.
  - Grad norm **per group** (trunk / heads / Δ) every update: spikes show up first in the group with the largest
    fan-in into the conditioning.
- **Cold starts** (fresh heads, as FLUX from its base trunk):
  - Diagonal-only while the trunk is frozen (`lsd_warmup_updates`).
  - Then ramp the off-diagonal share (`off_share_ramp_updates`).
- **Don't hide failures behind safety nets** (spike guards, β2 changes) until the defaults are shown to be needed.

## 8. Gates (before any GPU run, then on the real model)

1. Untrained Δ path = FM model, **bitwise** (fp32 and fp64).
2. Forward-AD `dX/dt` = central finite difference in fp64: FLUX 8e-11 at Δ scale 10.
3. Packed or batched micro-batch = per-example loop (losses and grads to ~1e-10 in fp64).
4. Checkpointed = un-checkpointed grads (fp64).
5. Sharded (ZeRO-2 or FSDP2) = single process.
6. K-step map with an untrained Δ = K Euler steps of FM at the same nodes (bitwise).
7. TVM vs explicit on one real microstep, **against a reference with the attention math in FP64**.
   - Explicit vs explicit is bitwise identical in one process, so it calibrates nothing.
   - FLUX's full bf16 gradient moves by cosine 0.12 from attention rounding alone with an untrained Δ path, and by
     0.71 with a random Δ path.
   - Pass when TVM is no worse than explicit FP32 against FP64 (FLUX: 0.916 vs 0.883).
   - Back it with a kernel sweep over the model's attention lengths and a well-conditioned reduced-depth model
     (FLUX: cosine 0.99999).
8. Cached = online encode on the cache's GPU type; the FM baseline reproduces its own recipe.
9. Exact resume: same losses as the uninterrupted run.

## 9. Evaluation protocol

- **What to sweep and fix:**
  - Rows: the FM baseline and each objective, at NFE 1/2/4(/8/16) with no retraining per NFE.
  - Inference: CFG 1 (guided maps need their own training), eager bf16 for every row; no TensorRT, compile,
    step-skip or DPM++ for maps.
  - Hold fixed for every row: episodes, seeds, inputs, action horizon and replanning.
- **RoboTwin 2.0 in simulation:**
  - The policy-server eval of `experiments/robotwin`: `run_robotwin_manager.py` with `MULTIRUN.policy_server`.
  - The expert-check cache is shared, so every model sees the same seeds.
  - Unseen instructions, 32-step replanning.
  - 50 tasks × {clean, randomized}; FlexPi's t50 runs used 50 + 50 episodes, FLUX uses 20 + 20, the first 20 of
    the same seeds.
  - A WAM is scored by task success. A pure world model needs rollout video metrics or a policy on top.
- **Video metrics:**
  - Paired PSNR / SSIM / LPIPS of the model's predicted future frames against the frames its actions actually
    produced.
  - FID (pytorch-fid Inception pool3) and FVD (StyleGAN-V I3D, 16-frame clips) with **pinned detector weights**,
    sha256-checked (`faster-wams/tools/metric_weights`).
  - Fréchet square root by `eigh` on the GPU, float64.
  - References and samples on the same GPU type.
- **Report:**
  - Success with Wilson intervals and episode counts.
  - Denoise-only and end-to-end latency, peak memory, trainable parameters.
  - GPU-hours, with inherited teacher cost kept separate from distillation cost.
  - Checkpoint selection by a predeclared rule, never on the test benchmark. Lower training loss is not evidence.

## 10. Where each port stands (2026-10-28)

| | FlexPi (6B WAM) | diffsynth WM (Wan2.2-5B) | FLUX 3 Action (7B WAM) |
|---|---|---|---|
| Objectives | LMD, LSD, EMD, ESD, PFMM, PSD | LSD (+ FM baseline) | LSD (+ FM baseline) |
| Distributed | DeepSpeed ZeRO-2 | DeepSpeed ZeRO-2 | FSDP2 (+ `fsdp_compat`) |
| JVP attention | TVM (H100) | TVM / explicit | explicit (A100 tests), TVM (H100 runs) |
| Checkpointing | `checkpoint` (torch 2.7) | `checkpoint` | `reentrant_dual_checkpoint` |
| Δ scale | 1000 (F1 pending) | 10 | 10 |
| Init | released RoboTwin FM (task checkpoint) | Wan2.2 base + fresh action MLPs | base trunk + fresh RoboTwin heads |
| Results | RoboTwin NFE 1: LMD grid 0.94 vs FM 0.72 (10×10 pilot) | maps ≈ own Euler; spikes at peak lr | pilots pending |
