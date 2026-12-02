#!/usr/bin/env python
"""Mirror a FlexPi run directory's metric files into an online W&B run, then (``--adopt``) hand the run
to the trainer so later segments log to it live.

The segment launcher used to log offline only. ``wandb sync`` cannot be used to catch up: it cannot move a
run to another project, the classic command reported success without uploading (wandb 0.23.1), and
``wandb beta sync`` of a second segment with the same run id replaced the first one's history (checked
2026-11-05 on throwaway runs). The trainer writes every update to ``train_update_metrics.jsonl`` and
every preview to ``preview_metrics.jsonl`` (with the preview videos on disk) whatever the W&B mode, so
this script rebuilds the same payloads the trainer logs live (same keys, ``optimizer_step`` as the x
axis) and pushes only the steps the W&B run does not have yet (``optimizer_step`` in its summary). The
W&B run id is the run directory's own (``wandb_run.json``), so a live segment that resumes it continues
the mirrored history.

Credentials come only from ``FLOWMAP_WANDB_API_KEY_FILE`` (``flexpi.utils.isolated_tracking``: owned by
you, mode 600, no shared login, no ~/.netrc).

    python scripts/wandb_mirror_flexpi.py RUN_DIR --entity sathyafrml --project faster-wams-wm [--dry-run]
    python scripts/wandb_mirror_flexpi.py RUN_DIR --entity E --project P --adopt   # launcher, before training
    python scripts/wandb_mirror_flexpi.py RUN_DIR --offline-overrides              # launcher fallback
"""
import argparse
import json
import os
import sys
from pathlib import Path

IDENTITY = 'wandb_run.json'
STATE = 'wandb_mirror.json'


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def train_payload(row: dict) -> dict:
    """The trainer's per-update W&B payload (trainer.py, the ``wandb_payload`` of each logged update),
    minus the throughput keys it does not write to the metrics file."""
    metrics = row['metrics']
    payload = {'train/loss': metrics['loss']['mean'], 'train/grad_norm': row['grad_norm'],
               'train/lr': row['learning_rate']}
    if row.get('lr_weight') is not None:
        payload['train/lr_weight'] = row['lr_weight']
    for key, values in metrics.items():
        if key != 'loss':
            payload[f'train/{key}'] = values['mean']
    for key, values in metrics.items():
        payload[f'train/{key}_microbatch_min'] = values['microbatch_min']
        payload[f'train/{key}_microbatch_max'] = values['microbatch_max']
    payload['train/update_examples'] = row['examples']
    for key in ('peak_allocated_gib', 'peak_reserved_gib'):
        if key in row:
            payload['performance/' + key] = row[key]
    return payload


PREVIEW_SCALARS = ('val_loss', 'psnr_rg', 'ssim_rg', 'psnr_rd', 'ssim_rd', 'psnr_dg', 'ssim_dg',
                   'action_l2', 'action_l1', 'dino_mse')


def preview_payload(row: dict, ranks: int, video=None) -> dict:
    """The trainer's preview payload (``_log_eval_preview``; FlexPi has no video-key suffix)."""
    prefix = f"{row.get('namespace', 'eval')}/nfe_{row['nfe']}/"
    payload = {prefix + key: float(row[key]) for key in PREVIEW_SCALARS if key in row}
    payload[prefix + 'weights'] = row.get('weights', 'raw')
    payload[prefix + 'sample_index'] = row.get('sample_index', -1)
    path = row.get('video_path')
    if video is not None and path:
        for rank in range(ranks):
            candidate = path.replace('rank_000', f'rank_{rank:03d}')
            if os.path.isfile(candidate):
                payload[prefix + f'video_rank_{rank}'] = video(
                    candidate, caption=f"step {row['step']} | raw weights | NFE={row['nfe']} | case rank={rank}")
    return payload


def pending(run: Path, after: int) -> list[tuple[int, str, dict]]:
    """(step, kind, row) to push, in the trainer's order: each update, then that step's previews. A step
    re-done after a crash keeps its last row."""
    train = {row['step']: row for row in read_jsonl(run / 'train_update_metrics.jsonl')}
    previews = {(row['step'], row['nfe']): row for row in read_jsonl(run / 'preview_metrics.jsonl')}
    items = [(step, 'train', row) for step, row in train.items() if step > after]
    items += [(step, 'preview', row) for (step, _), row in previews.items() if step > after]
    return sorted(items, key=lambda item: (item[0], item[1] != 'train', item[2].get('nfe', 0)))


def offline_overrides(run: Path) -> list[str]:
    """Hydra overrides for an offline segment that the trainer's identity check accepts."""
    identity = json.loads((run / IDENTITY).read_text()) if (run / IDENTITY).exists() else {}
    overrides = ['wandb.mode=offline', 'wandb.isolated=true']
    overrides.append(f"wandb.workspace={identity['entity']}" if identity.get('entity') else 'wandb.workspace=null')
    if identity.get('project'):
        overrides.append(f"wandb.project={identity['project']}")
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--entity')
    parser.add_argument('--project')
    parser.add_argument('--adopt', action='store_true',
                        help='rewrite wandb_run.json to the online run, for a segment launched with matching overrides')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--offline-overrides', action='store_true', help='print the offline overrides and exit')
    args = parser.parse_args()
    run = args.run.resolve()
    if args.offline_overrides:
        print(' '.join(offline_overrides(run)))
        return
    if not (args.entity and args.project):
        parser.error('--entity and --project are required')
    identity = json.loads((run / IDENTITY).read_text()) if (run / IDENTITY).exists() else {}
    state = json.loads((run / STATE).read_text()) if (run / STATE).exists() else {}
    run_id = state.get('id') or identity.get('id')
    if state and (state.get('entity'), state.get('project')) != (args.entity, args.project):
        raise SystemExit(f"{run} is already mirrored to {state['entity']}/{state['project']}")
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(run / 'prepared_config.yaml')
    manifest = json.loads((run / 'manifest.json').read_text())
    ranks = int(manifest['effective_batch']) // (int(cfg.batch_size) * int(cfg.gradient_accumulation_steps))
    sys.path.insert(0, str(run / 'code' / 'src'))
    from flexpi.utils.isolated_tracking import isolate_wandb
    isolate_wandb(run / 'tracking_mirror', 'offline' if args.dry_run else 'online', args.entity)
    import wandb
    if run_id is None:
        run_id = wandb.util.generate_id()
    path = f'{args.entity}/{args.project}/{run_id}'
    after = 0
    if not args.dry_run:
        try:
            remote = wandb.Api(api_key=os.environ['WANDB_API_KEY']).run(path)
            after = int(remote.summary.get('optimizer_step') or 0)
        except (wandb.errors.CommError, ValueError):
            after = 0  # not created yet
    items = pending(run, after)
    print(f'{run.name}: W&B {path} has steps <= {after}; pushing {sum(k == "train" for _, k, _ in items)} updates '
          f'and {sum(k == "preview" for _, k, _ in items)} previews', flush=True)
    if args.dry_run:
        for step, kind, row in items[:3] + items[-2:]:
            payload = train_payload(row) if kind == 'train' else preview_payload(row, ranks)
            print(step, kind, sorted(payload)[:6], '...')
        return
    from flexpi.utils.tracking_config import tracking_config
    wb = wandb.init(id=run_id, resume='allow', entity=args.entity, project=args.project,
                    name=cfg.wandb.name, group=None if cfg.wandb.group in (None, 'null', '') else str(cfg.wandb.group),
                    config=tracking_config(cfg), allow_val_change=True, tags=['flexpi'],
                    dir=str(run / 'tracking_mirror'),
                    settings=wandb.Settings(disable_code=True, disable_git=True,
                                            x_disable_meta=True, x_disable_machine_info=True))
    wb.define_metric('optimizer_step')
    for prefix in ('train/*', 'performance/*', 'eval/*', 'train_preview/*'):
        wb.define_metric(prefix, step_metric='optimizer_step')
    for step, kind, row in items:
        payload = train_payload(row) if kind == 'train' else preview_payload(row, ranks, wandb.Video)
        wb.log(dict(payload, optimizer_step=step))
    url = wb.url
    wb.finish()
    state = dict(id=run_id, entity=args.entity, project=args.project, url=url,
                 last_step=max([after] + [step for step, _, _ in items]))
    (run / STATE).write_text(json.dumps(state, indent=2) + '\n')
    if args.adopt:
        (run / IDENTITY).write_text(json.dumps(dict(id=run_id, project=args.project, entity=args.entity,
                                                    mode='online', url=url), indent=2) + '\n')
    print(f'mirrored to {url} (last step {state["last_step"]}){"; adopted" if args.adopt else ""}', flush=True)


if __name__ == '__main__':
    main()
