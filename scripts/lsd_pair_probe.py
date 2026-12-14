#!/usr/bin/env python
"""Which LSD off-diagonal pairs carry the huge gradients? (faster-wams notes/flexpi-flowmap-streams.md §11, option (v);
notes/fm-one-step-nfe1.md: the FM init's loss weight is 0 at sigma = 1 and 0.)

For fixed clock pairs (s, t), every example of a pass at the same pair, and one stream at a time (the other streams'
loss_lambda = 0, the learned weight held at 0), the LSD off-diagonal loss of each window and the norm of its gradient
per parameter group (visual trunk outer/joint/io/Δ, action expert outer/joint/io/Δ, DINO/pointmap io, proprio).
Per-stream sigma follow the config's stream_shifts (FM shifts: visual 6, action 1, on the shared clock). Flex-joint
regimes are drawn as in training (seeded per window) and recorded. Batch 1: one window per backward pass, so a heavy
example is not averaged away. Also the FM diagonal (F2 law) per stream at sigma near 1, 0.5 and near 0 as a reference.

    python scripts/lsd_pair_probe.py --config-name flowmap_robotwin_preview_lsd_bimodal_v2_streams \\
        --checkpoint CKPT --out DIR [--windows 6] [--pairs 0::2]
    python scripts/lsd_pair_probe.py --report DIR [DIR ...]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_measurements import STREAMS, ZeroWeight, param_groups  # noqa: E402

PAIRS = ((1.0, 0.95), (1.0, 0.75), (1.0, 0.5), (1.0, 0.25), (1.0, 0.1), (1.0, 0.02),
         (0.75, 0.5), (0.5, 0.45), (0.5, 0.25), (0.5, 0.1), (0.5, 0.02), (0.25, 0.1), (0.25, 0.02), (0.1, 0.02))
DIAG_SIGMAS = (0.999, 0.98, 0.9, 0.5, 0.1, 0.02)


def _flex_record(model):
    f = getattr(model, '_batch_flex', None)
    if f is None:
        return None
    out = {}
    for k in ('present_v', 'present_d', 'present_p', 'joint_v', 'joint_d', 'joint_p'):
        v = getattr(f, k, None)
        if isinstance(v, torch.Tensor):
            out[k] = v.flatten().tolist()
    return out or None


def _norms(model, groups):
    sq = {}
    for p in model.parameters():
        if p.grad is not None and id(p) in groups:
            g = groups[id(p)]
            sq[g] = sq.get(g, 0.) + float(p.grad.float().square().sum())
    return {g: math.sqrt(v) for g, v in sq.items()}, math.sqrt(sum(sq.values()))


def probe(model, samples, pairs=PAIRS, diag_sigmas=DIAG_SIGMAS, seed=0, log=print):
    """Rows: one per (kind, pair or sigma, stream, window)."""
    from flexpi.models.helpers.flowmap_training import _fm_diagonal_loss, training_loss
    groups = param_groups(model)
    lambdas = {n: getattr(model, 'loss_lambda_' + n) for n in STREAMS}
    saved = getattr(model, 'flow_map_loss_weight', None)
    if saved is not None:
        model.flow_map_loss_weight = ZeroWeight()
    streams = [n for n in STREAMS if not (n == 'pointmap' and model._pointmap_globally_off)]
    rows, t0 = [], time.perf_counter()
    try:
        for wi, sample in enumerate(samples):
            # build_inputs runs the learned proprio encoder, so its outputs carry a graph: one backward per build.
            # Rebuilt below before every loss (2026-12-14: reusing one build failed at the second backward).
            with torch.no_grad():
                probe_inputs = model.build_inputs(sample)
            b = probe_inputs['action'].shape[0]
            dev = probe_inputs['action'].device
            del probe_inputs
            for s_val, t_val in pairs:
                s = torch.full((b,), float(s_val), device=dev)
                t = torch.full((b,), float(t_val), device=dev)
                for n in streams:
                    for m in STREAMS:
                        setattr(model, 'loss_lambda_' + m, lambdas[m] if m == n else 0.)
                    torch.manual_seed(seed + wi)
                    torch.cuda.manual_seed_all(seed + wi)
                    inputs = model.build_inputs(sample)
                    loss, metrics = training_loss(model, sample, prepared_inputs=inputs, _self_term='offdiagonal',
                                                  times=(s, t))
                    loss = loss.float().mean()
                    finite = bool(torch.isfinite(loss))
                    if finite:
                        loss.backward()
                    norms, total = _norms(model, groups) if finite else ({}, float('nan'))
                    rows.append(dict(kind='offdiag', s=s_val, t=t_val, stream=n, window=wi, loss=float(loss),
                                     total_norm=total, norm=norms, flex=_flex_record(model)))
                    model.zero_grad(set_to_none=True)
            for sig in diag_sigmas:   # the FM diagonal (F2 law) with every stream at this sigma
                for n in streams:
                    for m in STREAMS:
                        setattr(model, 'loss_lambda_' + m, lambdas[m] if m == n else 0.)
                    torch.manual_seed(seed + wi)
                    torch.cuda.manual_seed_all(seed + wi)
                    inputs = model.build_inputs(sample)
                    scheds = {m: getattr(model, f'train_{m}_scheduler') for m in STREAMS}
                    saved_sample = {m: sc.sample_training_t for m, sc in scheds.items()}
                    try:
                        for m, sc in scheds.items():
                            steps = float(sc.num_train_timesteps)
                            sc.sample_training_t = (lambda bb, device, dtype, v=sig * steps:
                                                    torch.full((bb,), v, device=device, dtype=dtype))
                        clean = dict(video=inputs['input_latents'], dino=inputs['dino_features'],
                                     pointmap=None if model._pointmap_globally_off else inputs['pointmap_raw'],
                                     action=inputs['action'])
                        clean['video'] = torch.cat((inputs['first_frame_latents'], clean['video'][:, :, 1:]), dim=2)
                        active = tuple(m for m in STREAMS if m in model.flow_map.streams)
                        loss, _ = _fm_diagonal_loss(model, inputs, clean, active, None)
                    finally:
                        for m, sc in scheds.items():
                            sc.sample_training_t = saved_sample[m]
                    # unweight the bell: the raw velocity error at this sigma
                    bell = float(getattr(model, f'train_{n}_scheduler').training_weight(
                        torch.tensor(sig * 1000.)))
                    loss = loss.float().mean()
                    finite = bool(torch.isfinite(loss))
                    if finite:
                        loss.backward()
                    norms, total = _norms(model, groups) if finite else ({}, float('nan'))
                    rows.append(dict(kind='fm_diag', sigma=sig, stream=n, window=wi, loss=float(loss), bell=bell,
                                     total_norm=total, norm=norms))
                    model.zero_grad(set_to_none=True)
            log(f'[probe] window {wi + 1}/{len(samples)} done, {time.perf_counter() - t0:.0f}s')
    finally:
        for m in STREAMS:
            setattr(model, 'loss_lambda_' + m, lambdas[m])
        if saved is not None:
            model.flow_map_loss_weight = saved
    return rows


def report(dirs):
    lines = []
    for d in dirs:
        d = Path(d)
        rows = [json.loads(l) for p in sorted(d.glob('rows*.jsonl')) for l in open(p)]
        meta = json.loads((d / 'meta.json').read_text()) if (d / 'meta.json').exists() else {}
        lines += [f'## {d.name}: {meta.get("checkpoint", "?")}', '',
                  'LSD off-diagonal, per window: loss median (max) / gradient norm median (max); Δ-path share of the '
                  'squared norm (median)', '',
                  '| s → t | ' + ' | '.join(STREAMS) + ' |', '|---|' + '---|' * len(STREAMS)]
        for s_val, t_val in sorted({(r['s'], r['t']) for r in rows if r['kind'] == 'offdiag'}, reverse=True):
            cells = []
            for n in STREAMS:
                rs = [r for r in rows if r['kind'] == 'offdiag' and r['s'] == s_val and r['t'] == t_val
                      and r['stream'] == n]
                if not rs:
                    cells.append('-')
                    continue
                L = np.array([r['loss'] for r in rs])
                G = np.array([r['total_norm'] for r in rs])
                dshare = [sum(v ** 2 for k, v in r['norm'].items() if k.endswith('_delta')) / max(r['total_norm'] ** 2,
                          1e-30) for r in rs if r['norm']]
                cells.append(f'{np.nanmedian(L):.3g} ({np.nanmax(L):.3g}) / {np.nanmedian(G):.3g} ({np.nanmax(G):.3g})'
                             f'; Δ {np.median(dshare) if dshare else float("nan"):.2f}')
            lines.append(f'| {s_val} → {t_val} | ' + ' | '.join(cells) + ' |')
        lines += ['', 'FM diagonal (F2 law, every stream at sigma; loss includes the bell weight, shown after /): loss '
                  'median / gradient norm median (max)', '', '| sigma | ' + ' | '.join(STREAMS) + ' |',
                  '|---|' + '---|' * len(STREAMS)]
        for sig in sorted({r['sigma'] for r in rows if r['kind'] == 'fm_diag'}, reverse=True):
            cells = []
            for n in STREAMS:
                rs = [r for r in rows if r['kind'] == 'fm_diag' and r['sigma'] == sig and r['stream'] == n]
                if not rs:
                    cells.append('-')
                    continue
                cells.append(f'{np.nanmedian([r["loss"] for r in rs]):.3g} (bell {rs[0]["bell"]:.2f}) / '
                             f'{np.nanmedian([r["total_norm"] for r in rs]):.3g} '
                             f'({np.nanmax([r["total_norm"] for r in rs]):.3g})')
            lines.append(f'| {sig} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config-name')
    ap.add_argument('--checkpoint')
    ap.add_argument('--out')
    ap.add_argument('--windows', type=int, default=6)
    ap.add_argument('--pairs', default='0::1', help='python slice of PAIRS, e.g. 0::2')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--report', nargs='*')
    ap.add_argument('overrides', nargs='*')
    args = ap.parse_args()
    if args.report:
        text = report(args.report)
        Path(args.report[0]).parent.joinpath('probe_report.md').write_text(text + '\n')
        return
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from torch.utils.data import default_collate
    from flexpi.runtime import build_datasets, wrap_latent_cache
    from flexpi.trainer import Wan22Trainer
    from flexpi.utils.config_resolvers import register_default_resolvers

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    register_default_resolvers()
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root / 'configs'), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)
    start, stop, step = (int(x) if x else None for x in (args.pairs.split(':') + ['', ''])[:3])
    pairs = PAIRS[slice(start, stop, step)]
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda', skip_dit_load_from_pretrain=True,
                        load_text_encoder=False)
    model.load_checkpoint(str(args.checkpoint), optimizer=None,
                          strict_shape=bool(cfg.get('pretrained_ckpt_strict_shape', True)))
    Wan22Trainer._apply_dit_only_train_mode(model)
    model.bfloat16()
    print(f'model ready in {time.perf_counter() - t0:.0f}s from {args.checkpoint}', flush=True)
    train_ds, val_ds = build_datasets(cfg.data)
    ds, _ = wrap_latent_cache(cfg, train_ds, val_ds)
    rng = np.random.default_rng(args.seed)   # the same windows for every checkpoint and pair slice
    index = rng.choice(len(ds), args.windows, replace=False).tolist()
    samples = [default_collate([ds[int(i)]]) for i in index]
    (out / 'meta.json').write_text(json.dumps(dict(config_name=args.config_name, checkpoint=str(args.checkpoint),
                                                   windows=index, pairs=pairs, seed=args.seed,
                                                   prompts=[str(ds[int(i)].get('prompt', ''))[:120] for i in index],
                                                   gpu=torch.cuda.get_device_name(0)), indent=1))
    rows = probe(model, samples, pairs=pairs, seed=args.seed)
    tag = args.pairs.replace(':', '_')
    with open(out / f'rows_{tag}.jsonl', 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    print(f'done in {time.perf_counter() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB',
          flush=True)


if __name__ == '__main__':
    main()
