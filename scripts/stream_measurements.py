#!/usr/bin/env python
"""Per-stream measurements for disentangling FlexPi's flow-map streams (faster-wams notes/flexpi-flowmap-streams.md §9).

One model load, three measurements on a fixed set of cached windows. Every stream is reduced exactly as training
reduces it (``reduce_stream``: future frames, the image/action pad masks, the real action channels).

M1  Per-stream FM loss vs noise level on two diagonal laws:
      shared    every stream at sigma = u (today's flow-map diagonal)
      fm_path   sigma_i = phi_{k_i}(u) with each stream's FM training shift (the shared-clock path of the design)
M2  Per-stream x0 recoverability vs sigma:
      isolated      stream i at sigma, every other stream at sigma = 1 (pure noise): what stream i gets from its own
                    noisy state, the clean anchors, text and proprio
      others_clean  stream i at sigma, every other stream clean: what the others' clean futures add
    R^2 = 1 - E|x0_hat - x0|^2 / E|mean_windows(x0) - x0|^2. Noise is fixed per window (common random numbers).
    For actions also per horizon step (the early steps of a chunk are ~+-0.07 in normalized units).
M3  Per-stream gradients, one backward pass per stream (the other streams' loss_lambda = 0, the learned time weight
    held at 0, the same random draws for every stream) for three branches: the FM loss (_base_training_loss:
    independent per-stream sigma from the FM laws, bell weight), the LSD diagonal and the LSD off-diagonal branch
    (times from the config's recipe). Gradient norms per parameter group (visual trunk outer/joint/io/delta, action
    expert outer/joint/io/delta, DINO and pointmap in/out, proprio) and cross-stream cosines on the self-attention
    weights of a few trunk and action-expert blocks.

    python scripts/stream_measurements.py --config-name flowmap_robotwin_preview_lsd --out DIR [--windows 192]

Writes DIR/{meta.json, m1m2.json, m3.jsonl, summary.md}.
"""
import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

STREAMS = ('video', 'dino', 'pointmap', 'action')
GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)


def phi(u, k):
    return k * u / (1 + (k - 1) * u)


def stream_shifts(model):
    return {n: float(getattr(model, f'train_{n}_scheduler').shift) for n in STREAMS}


def present_streams(model, clean):
    return [n for n in STREAMS if clean[n] is not None]


def prepare(model, inputs, generator):
    """Clean states (video frame 0 = the clean first-frame latent, as training) and fixed noise per window."""
    pointmap = inputs.get('pointmap_raw')
    clean = dict(video=torch.cat((inputs['first_frame_latents'], inputs['input_latents'][:, :, 1:]), 2).float(),
                 dino=inputs['dino_features'].float(),
                 pointmap=None if pointmap is None or model._pointmap_globally_off else pointmap.float(),
                 action=inputs['action'].float())
    valid = None
    pad = inputs.get('action_dim_is_pad')
    if pad is not None:
        valid = (~pad.to(clean['action'].device, torch.bool)).float()
        valid = valid[:, None, :] if valid.ndim == 2 else valid
        clean['action'] = clean['action'] * valid
    eps = {n: None if x is None else torch.randn(x.shape, generator=generator, device=x.device)
           for n, x in clean.items()}
    if valid is not None:
        eps['action'] = eps['action'] * valid
    return clean, eps, valid


def _view(sig, like):
    return sig.view(-1, *([1] * (like.ndim - 1)))


def noised(clean, eps, sig, valid):
    state = {}
    for n, x0 in clean.items():
        if x0 is None:
            state[n] = None
            continue
        s = _view(sig[n], x0)
        x = (1 - s) * x0 + s * eps[n]
        if n != 'action':
            x = torch.cat((x0[:, :, :1], x[:, :, 1:]), 2)   # clean anchors, as in training
        elif valid is not None:
            x = x * valid
        state[n] = x
    return state


def predict(model, inputs, state, sig):
    """Diagonal velocities (Delta = 0) with a separate noise level per stream."""
    kw = {}
    for n in STREAMS:
        scale = getattr(model, f'train_{n}_scheduler').num_train_timesteps
        kw['latents_' + n] = None if state[n] is None else state[n].to(model.torch_dtype)
        kw['timestep_' + n] = sig[n] * scale
        kw['timestep_delta_' + n] = torch.zeros_like(sig[n])
    out = model._predict_joint_noise_unified_impl(
        **kw, context=inputs['context'], context_mask=inputs['context_mask'],
        fuse_vae_embedding_in_latents=inputs['fuse_vae_embedding_in_latents'])
    return {n: None if o is None else o.float() for n, o in zip(STREAMS, out)}


def x0_estimate(model, name, x_t, v, sig):
    from flexpi.models.helpers.dino import _DINO_X0_SIGMA_MIN
    s = _view(sig, x_t)
    if name == 'dino' and model.dino_pred_x0:
        s = s.clamp(min=_DINO_X0_SIGMA_MIN)   # the head's x0 exactly (the model divides by the same floor)
    return x_t - s * v


def per_example(model, name, residual, inputs):
    from flexpi.models.helpers.flowmap_training import reduce_stream
    return reduce_stream(model, name, residual, inputs, keep_batch=True)


def action_steps(residual, inputs, valid):
    """[T] sums and counts of the per-step action error over the real channels and non-padded steps."""
    e = residual.float().square()
    per = (e * valid).sum(-1) / valid.sum(-1).clamp_min(1) if valid is not None else e.mean(-1)
    pad = inputs.get('action_is_pad')
    w = torch.ones_like(per) if pad is None else (~pad.to(per.device, torch.bool)).float()
    return (per * w).sum(0), w.sum(0)


def _acc(slot, key, value):
    slot[key] = slot.get(key, 0.) + value


@torch.no_grad()
def measure_recoverability(model, samples, grid=GRID, seed=0, log=print):
    """M1 + M2. ``samples``: collated batches (dicts the model's build_inputs accepts)."""
    shifts = stream_shifts(model)
    device = model.device
    # Pass 1: per-element mean of each clean stream over all windows (the mean predictor for R^2).
    sums, count = {}, 0
    for sample in samples:
        inputs = model.build_inputs(sample)
        clean, _, _ = prepare(model, inputs, torch.Generator(device=device).manual_seed(seed))
        for n, x in clean.items():
            if x is not None:
                sums[n] = sums.get(n, 0) + x.double().sum(0)
        count += clean['action'].shape[0]
    mean = {n: (v / count).float() for n, v in sums.items()}
    res = {}
    t0 = time.perf_counter()
    for bi, sample in enumerate(samples):
        inputs = model.build_inputs(sample)
        clean, eps, valid = prepare(model, inputs, torch.Generator(device=device).manual_seed(seed + 1 + bi))
        streams = present_streams(model, clean)
        b = clean['action'].shape[0]
        base = res.setdefault('baseline', {})
        for n in streams:
            resid = mean[n].expand_as(clean[n]) - clean[n]
            if n == 'action' and valid is not None:
                resid = resid * valid
            _acc(base.setdefault(n, {}), 'err', float(per_example(model, n, resid, inputs).sum()))
            _acc(base[n], 'n', b)
            if n == 'action':
                s_sum, s_cnt = action_steps(resid, inputs, valid)
                _acc(base[n], 'step_err', s_sum.cpu().double().numpy())
                _acc(base[n], 'step_n', s_cnt.cpu().double().numpy())
        ones, zeros = (torch.ones(b, device=device), torch.zeros(b, device=device))
        for ui, u in enumerate(grid):
            U = torch.full((b,), float(u), device=device)
            runs = [('shared', {n: U for n in STREAMS}, streams),
                    ('fm_path', {n: phi(U, shifts[n]) for n in STREAMS}, streams)]
            for n in streams:
                runs.append(('isolated', {m: U if m == n else ones for m in STREAMS}, (n,)))
                runs.append(('others_clean', {m: U if m == n else zeros for m in STREAMS}, (n,)))
            for cond, sig, measured in runs:
                state = noised(clean, eps, sig, valid)
                vel = predict(model, inputs, state, sig)
                for n in measured:
                    v = vel[n] * valid if n == 'action' and valid is not None else vel[n]
                    target = eps[n] - clean[n]
                    x0 = x0_estimate(model, n, state[n], v, sig[n])
                    slot = res.setdefault(cond, {}).setdefault(n, {}).setdefault(ui, {})
                    _acc(slot, 'v_err', float(per_example(model, n, v - target, inputs).sum()))
                    _acc(slot, 'x0_err', float(per_example(model, n, x0 - clean[n], inputs).sum()))
                    _acc(slot, 'n', b)
                    slot['sigma'] = float(sig[n][0])
                    if n == 'action':
                        s_sum, s_cnt = action_steps(x0 - clean[n], inputs, valid)
                        _acc(slot, 'step_err', s_sum.cpu().double().numpy())
                        _acc(slot, 'step_n', s_cnt.cpu().double().numpy())
        log(f'[m1m2] batch {bi + 1}/{len(samples)} done, {time.perf_counter() - t0:.0f}s')
    return finalize_recoverability(res, grid, shifts)


def finalize_recoverability(res, grid, shifts):
    base = {n: d['err'] / d['n'] for n, d in res['baseline'].items()}
    out = dict(grid=list(grid), shifts=shifts, baseline_mse=base, conditions={})
    step_base = res['baseline'].get('action', {})
    step_base = (step_base['step_err'] / np.maximum(step_base['step_n'], 1)) if 'step_err' in step_base else None
    for cond, per_stream in res.items():
        if cond == 'baseline':
            continue
        table = out['conditions'].setdefault(cond, {})
        for n, rows in per_stream.items():
            entries = []
            for ui in sorted(rows):
                d = rows[ui]
                e = dict(u=grid[ui], sigma=d['sigma'], v_mse=d['v_err'] / d['n'], x0_mse=d['x0_err'] / d['n'],
                         r2=1 - (d['x0_err'] / d['n']) / base[n] if base[n] > 0 else float('nan'))
                if 'step_err' in d and step_base is not None:
                    step = d['step_err'] / np.maximum(d['step_n'], 1)
                    e['action_step_r2'] = (1 - step / np.maximum(step_base, 1e-12)).tolist()
                entries.append(e)
            table[n] = entries
    return out


def midpoint(entries, level=0.5):
    """Smallest-noise crossing of R^2 = level, interpolated in the stream's own sigma (None if it never drops)."""
    pts = sorted((e['sigma'], e['r2']) for e in entries)
    for (s0, r0), (s1, r1) in zip(pts, pts[1:]):
        if r0 >= level > r1:
            return s0 + (s1 - s0) * (r0 - level) / (r0 - r1)
    return None


class ZeroWeight(nn.Module):
    """Stands in for the learned time weight: exp(-0) * L + 0 = L, so per-stream gradients are raw."""
    def forward(self, *times):   # (s, t), or (stream, s, t) under stream_weighting per_stream
        return torch.zeros_like(times[-1], dtype=torch.float32)


def param_groups(model):
    groups = {}
    mot = model.mot
    for prefix, expert in (('trunk', model.video_expert), ('action', model.action_expert)):
        n_layers = len(expert.blocks)
        nb = int(n_layers * mot.hbridge_bottom_ratio) if mot.hbridge_enabled else 0
        nt = int(n_layers * mot.hbridge_top_ratio) if mot.hbridge_enabled else 0
        for local, p in expert.named_parameters():
            if not p.requires_grad or id(p) in groups:
                continue
            m = re.match(r'blocks\.(\d+)\.', local)
            if 'time_embedding_delta' in local:
                groups[id(p)] = f'{prefix}_delta'
            elif m is None:
                groups[id(p)] = f'{prefix}_io'
            else:
                i = int(m.group(1))
                groups[id(p)] = f'{prefix}_{"outer" if i < nb or i >= n_layers - nt else "joint"}'
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in groups:
            continue
        groups[id(p)] = ('dino_io' if name.startswith('dino_') else 'pointmap_io' if name.startswith('pt_')
                         else 'proprio' if name.startswith('proprio') else 'loss_weight'
                         if name.startswith('flow_map_loss_weight') else 'other')
    return groups


def cosine_params(model):
    """Self-attention q/k/v/o weights of the first outer block, the first, middle and last joint block."""
    mot, chosen = model.mot, {}
    for prefix, expert in (('trunk', model.video_expert), ('action', model.action_expert)):
        n_layers = len(expert.blocks)
        nb = int(n_layers * mot.hbridge_bottom_ratio) if mot.hbridge_enabled else 0
        nt = int(n_layers * mot.hbridge_top_ratio) if mot.hbridge_enabled else 0
        blocks = sorted({0, nb, (nb + n_layers - nt - 1) // 2, n_layers - nt - 1})
        pat = re.compile(r'blocks\.(%s)\.self_attn\.[qkvo]\.weight$' % '|'.join(map(str, blocks)))
        chosen[prefix] = [(n, p) for n, p in expert.named_parameters() if p.requires_grad and pat.match(n)]
    return chosen


def measure_gradients(model, samples, seed=0, branches=('fm', 'lsd_diag', 'lsd_off'), log=print):
    """M3. Returns (rows, cosine rows). Restores the lambdas and the learned weight afterwards."""
    from flexpi.models.helpers.flowmap import training_time_pairs
    from flexpi.models.helpers.flowmap_training import training_loss
    groups, chosen = param_groups(model), cosine_params(model)
    lambdas = {n: getattr(model, 'loss_lambda_' + n) for n in STREAMS}
    saved_weight = getattr(model, 'flow_map_loss_weight', None)
    if saved_weight is not None:
        model.flow_map_loss_weight = ZeroWeight()
    rows, cos_rows = [], []
    t0 = time.perf_counter()
    try:
        for mi, sample in enumerate(samples):
            inputs = model.build_inputs(sample)
            b = inputs['action'].shape[0]
            torch.manual_seed(seed + 10_000 + mi)
            s, t = training_time_pairs(model.flow_map, b, inputs['action'].device)
            streams = [n for n in STREAMS if not (n == 'pointmap' and model._pointmap_globally_off)]
            for branch in branches:
                flat = {}
                for n in streams:
                    for m in STREAMS:
                        setattr(model, 'loss_lambda_' + m, lambdas[m] if m == n else 0.)
                    torch.manual_seed(seed + mi)
                    torch.cuda.manual_seed_all(seed + mi)
                    if branch == 'fm':
                        loss, _ = model._base_training_loss(sample)
                    elif branch == 'lsd_diag':
                        loss, _ = training_loss(model, sample, prepared_inputs=inputs, _self_term='diagonal')
                    else:
                        loss, _ = training_loss(model, sample, prepared_inputs=inputs, _self_term='offdiagonal',
                                                times=(s, t))
                    loss = loss.float().mean()
                    loss.backward()
                    sq = {}
                    for p in model.parameters():
                        if p.grad is not None and id(p) in groups:
                            g = groups[id(p)]
                            sq[g] = sq.get(g, 0.) + float(p.grad.float().square().sum())
                    flat[n] = {k: torch.cat([p.grad.float().flatten() if p.grad is not None else
                                             torch.zeros(p.numel(), device=p.device) for _, p in ps])
                               for k, ps in chosen.items() if ps}
                    rows.append(dict(branch=branch, stream=n, microbatch=mi, loss=float(loss),
                                     s=s.tolist(), t=t.tolist(),
                                     norm={g: math.sqrt(v) for g, v in sq.items()},
                                     total_norm=math.sqrt(sum(sq.values()))))
                    model.zero_grad(set_to_none=True)
                for k in chosen:
                    if not chosen[k]:
                        continue
                    mat = {}
                    for i, a in enumerate(streams):
                        for c in streams[i + 1:]:
                            x, y = flat[a][k], flat[c][k]
                            den = float(x.norm() * y.norm())
                            # None: a stream sends no gradient there (visual losses never reach the action expert)
                            mat[f'{a}|{c}'] = float(x @ y) / den if den > 0 else None
                    cos_rows.append(dict(branch=branch, microbatch=mi, params=k, cos=mat))
                del flat
            log(f'[m3] microbatch {mi + 1}/{len(samples)} done, {time.perf_counter() - t0:.0f}s')
    finally:
        for m in STREAMS:
            setattr(model, 'loss_lambda_' + m, lambdas[m])
        if saved_weight is not None:
            model.flow_map_loss_weight = saved_weight
    return rows, cos_rows


def summarize(m12, rows, cos_rows, meta):
    L = [f"# Stream measurements ({meta.get('job', 'manual')})", '',
         f"checkpoint `{meta.get('checkpoint')}`, config `{meta.get('config_name')}`, {meta.get('windows')} windows "
         f"(M1/M2 batch {meta.get('batch')}), {meta.get('grad_microbatches')} M3 microbatches of "
         f"{meta.get('grad_batch')}; FM shifts {m12['shifts']}.", '']
    streams = [n for n in STREAMS if n in m12['baseline_mse']]
    L += ['## M1: FM loss (v-MSE, training reduction) and x0 R^2 vs noise', '']
    for cond in ('shared', 'fm_path'):
        tab = m12['conditions'].get(cond, {})
        L += [f'### {cond}', '', '| u | ' + ' | '.join(f'{n} σ / v-MSE / R²' for n in streams) + ' |',
              '|---|' + '---|' * len(streams)]
        for ui, u in enumerate(m12['grid']):
            cells = [f"{tab[n][ui]['sigma']:.3f} / {tab[n][ui]['v_mse']:.4f} / {tab[n][ui]['r2']:.3f}" for n in streams]
            L.append(f'| {u} | ' + ' | '.join(cells) + ' |')
        L.append('')
    L += ['## M2: x0 recoverability (R^2) vs the stream\'s own σ', '']
    for cond in ('isolated', 'others_clean'):
        tab = m12['conditions'].get(cond, {})
        L += [f'### {cond}', '', '| σ | ' + ' | '.join(streams) + ' |', '|---|' + '---|' * len(streams)]
        for ui, u in enumerate(m12['grid']):
            L.append(f'| {u} | ' + ' | '.join(f"{tab[n][ui]['r2']:.3f}" for n in streams) + ' |')
        mids = {n: midpoint(tab[n]) for n in streams}
        L += ['', 'R² = 0.5 crossing σ*: ' + ', '.join(f'{n} {"none" if v is None else f"{v:.3f}"}'
                                                     for n, v in mids.items())]
        a = mids.get('action')
        if a is not None and 0 < a < 1:
            odds = lambda x: x / (1 - x)
            L.append('shift aligning each stream with action (odds(σ*_i)/odds(σ*_action)): ' + ', '.join(
                f'{n} {odds(v) / odds(a):.2f}' for n, v in mids.items() if v is not None and 0 < v < 1))
        L.append('')
    tab = m12['conditions'].get('shared', {}).get('action')
    if tab and 'action_step_r2' in tab[0]:
        steps = [0, 3, 7, 15, 31]
        L += ['## Action x0 R² per horizon step (shared)', '', '| σ | ' + ' | '.join(f'k={k}' for k in steps) + ' |',
              '|---|' + '---|' * len(steps)]
        for e in tab:
            if e['u'] in (0.1, 0.3, 0.5, 0.7, 0.9):
                r = e['action_step_r2']
                L.append(f"| {e['u']} | " + ' | '.join(f'{r[k]:.3f}' for k in steps if k < len(r)) + ' |')
        L.append('')
    if rows:
        L += ['## M3: per-stream gradients (medians over microbatches; raw losses, time weight held at 0)', '']
        all_groups = sorted({g for r in rows for g in r['norm']})
        for branch in dict.fromkeys(r['branch'] for r in rows):
            br = [r for r in rows if r['branch'] == branch]
            L += [f'### {branch}', '', '| stream | loss | total grad norm | ' + ' | '.join(all_groups) + ' |',
                  '|---|---|---|' + '---|' * len(all_groups)]
            for n in dict.fromkeys(r['stream'] for r in br):
                rs = [r for r in br if r['stream'] == n]
                med = lambda xs: float(np.median(xs))
                L.append(f'| {n} | {med([r["loss"] for r in rs]):.4g} | {med([r["total_norm"] for r in rs]):.4g} | '
                         + ' | '.join(f'{med([r["norm"].get(g, 0.) for r in rs]):.3g}' for g in all_groups) + ' |')
            shares = []
            for g in all_groups:
                per = {n: np.median([r['norm'].get(g, 0.) ** 2 for r in br if r['stream'] == n])
                       for n in dict.fromkeys(r['stream'] for r in br)}
                tot = sum(per.values())
                if tot > 0:
                    shares.append(f'{g}: ' + ', '.join(f'{n} {100 * v / tot:.0f}%' for n, v in per.items()))
            L += ['', 'share of the squared gradient norm by stream, per group:', ''] + [f'- {x}' for x in shares]
            cr = [c for c in cos_rows if c['branch'] == branch]
            for k in dict.fromkeys(c['params'] for c in cr):
                pairs = cr[0]['cos'].keys() if cr else []
                vals = {p: [c['cos'][p] for c in cr if c['params'] == k and c['cos'][p] is not None] for p in pairs}
                L.append(f'- cosine ({k} self-attn weights): ' + ', '.join(
                    f'{p} {float(np.median(v)):+.3f}' if v else f'{p} n/a (no gradient)' for p, v in vals.items()))
            L.append('')
    return '\n'.join(L) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config-name', required=True)
    parser.add_argument('--checkpoint', default=None, help='default: the config\'s pretrained_ckpt')
    parser.add_argument('--out', required=True)
    parser.add_argument('--windows', type=int, default=192)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--grad-microbatches', type=int, default=16)
    parser.add_argument('--grad-batch', type=int, default=2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--skip', default='', help='comma list of m12,m3 to skip')
    parser.add_argument('overrides', nargs='*', help='Hydra overrides, as passed to training')
    args = parser.parse_args()
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.utils.data import default_collate
    from flexpi.runtime import build_datasets, wrap_latent_cache
    from flexpi.trainer import Wan22Trainer
    from flexpi.utils.config_resolvers import register_default_resolvers

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / 'log.txt', 'a')

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + '\n')
        log_file.flush()

    register_default_resolvers()
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root / 'configs'), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)
    ckpt = Path(args.checkpoint or str(cfg.pretrained_ckpt))
    git = lambda *a: subprocess.run(['git', '-C', str(root), *a], capture_output=True, text=True).stdout.strip()
    meta = dict(job=os.environ.get('SLURM_JOB_ID', 'manual'), host=os.uname().nodename,
                config_name=args.config_name, overrides=args.overrides, checkpoint=str(ckpt),
                checkpoint_bytes=ckpt.stat().st_size, checkpoint_mtime=ckpt.stat().st_mtime,
                git_commit=git('rev-parse', 'HEAD'), git_status=git('status', '--short', '--', 'src', 'flowmap_core',
                                                                    'scripts/stream_measurements.py'),
                windows=args.windows, batch=args.batch, grad_microbatches=args.grad_microbatches,
                grad_batch=args.grad_batch, seed=args.seed, grid=list(GRID),
                gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    (out / 'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=False))
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda',
                        skip_dit_load_from_pretrain=True, load_text_encoder=False)
    model.load_checkpoint(str(ckpt), optimizer=None, strict_shape=bool(cfg.get('pretrained_ckpt_strict_shape', True)))
    Wan22Trainer._apply_dit_only_train_mode(model)
    model.bfloat16()   # what DeepSpeed's bf16 engine does to the module (scripts/bf16_loss_smoke.py)
    meta['shifts'] = stream_shifts(model)
    meta['flow_map'] = {k: getattr(model.flow_map, k) for k in (
        'objective', 'time_sampling', 'grid_fraction', 'grid_steps', 'schedule_shift', 'delta_scale', 'jvp_attention')}
    log(f'model ready in {time.perf_counter() - t0:.0f}s from {ckpt}; shifts {meta["shifts"]}')
    train_ds, val_ds = build_datasets(cfg.data)
    ds, _ = wrap_latent_cache(cfg, train_ds, val_ds)
    rng = np.random.default_rng(args.seed)
    n_grad = args.grad_microbatches * args.grad_batch
    index = rng.choice(len(ds), args.windows + n_grad, replace=False).tolist()
    items = {i: ds[int(i)] for i in index}
    meta['window_index'] = index
    meta['prompts'] = [str(items[i].get('prompt', ''))[:200] for i in index]
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
    m_idx, g_idx = index[:args.windows], index[args.windows:]
    skip = set(filter(None, args.skip.split(',')))
    if 'm12' not in skip:
        samples = [default_collate([items[i] for i in m_idx[k:k + args.batch]])
                   for k in range(0, len(m_idx), args.batch)]
        m12 = measure_recoverability(model, samples, seed=args.seed, log=log)
        (out / 'm1m2.json').write_text(json.dumps(m12, indent=1))
        (out / 'summary.md').write_text(summarize(m12, [], [], meta))   # kept if M3 fails (e.g. OOM on 40 GB)
        log(f'M1/M2 done at {time.perf_counter() - t0:.0f}s')
    else:
        m12 = json.loads((out / 'm1m2.json').read_text())
    rows, cos_rows = [], []
    if 'm3' not in skip:
        samples = [default_collate([items[i] for i in g_idx[k:k + args.grad_batch]])
                   for k in range(0, len(g_idx), args.grad_batch)]
        torch.cuda.reset_peak_memory_stats()
        rows, cos_rows = measure_gradients(model, samples, seed=args.seed, log=log)
        with open(out / 'm3.jsonl', 'w') as f:
            for r in rows + cos_rows:
                f.write(json.dumps(r) + '\n')
        log(f'M3 done at {time.perf_counter() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
    (out / 'summary.md').write_text(summarize(m12, rows, cos_rows, meta))
    log(f'done in {time.perf_counter() - t0:.0f}s: {out / "summary.md"}')


if __name__ == '__main__':
    main()
