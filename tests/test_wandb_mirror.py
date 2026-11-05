"""The W&B mirror of a run directory's metric files (scripts/wandb_mirror_flexpi.py)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('wandb_mirror_flexpi', ROOT / 'scripts/wandb_mirror_flexpi.py')
mirror = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mirror)


def update(step, loss=0.5):
    stat = lambda v: dict(mean=v, microbatch_min=v - .1, microbatch_max=v + .1)
    return dict(step=step, epoch=0, grad_norm=1.5, learning_rate=5e-5, lr_weight=5e-3, examples=192,
                microbatches=24, peak_allocated_gib=60., peak_reserved_gib=65.,
                metrics=dict(loss=stat(loss), loss_flowmap_video=stat(.05), loss_unweighted=stat(.4)))


def write(run, name, rows):
    (run / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))


def test_train_payload_matches_the_trainer_keys():
    payload = mirror.train_payload(update(7, loss=-.2))
    assert payload['train/loss'] == -.2 and payload['train/grad_norm'] == 1.5 and payload['train/lr'] == 5e-5
    assert payload['train/lr_weight'] == 5e-3 and payload['train/update_examples'] == 192
    assert payload['train/loss_flowmap_video'] == .05 and 'train/loss_loss' not in payload
    assert payload['train/loss_microbatch_min'] == -.2 - .1 and payload['train/loss_unweighted_microbatch_max'] == .4 + .1
    assert payload['performance/peak_reserved_gib'] == 65.


def test_preview_payload_keys_and_videos(tmp_path):
    video = tmp_path / 'step_000500_nfe_2_rank_000.mp4'
    video.write_bytes(b'x')
    (tmp_path / 'step_000500_nfe_2_rank_002.mp4').write_bytes(b'x')
    row = dict(step=500, nfe=2, namespace='train_preview', weights='raw', sample_index=0, val_loss=.9,
               psnr_rg=29., action_l2=.1, video_path=str(video))
    payload = mirror.preview_payload(row, 4, video=lambda path, caption: path)
    assert payload['train_preview/nfe_2/val_loss'] == .9 and payload['train_preview/nfe_2/action_l2'] == .1
    assert payload['train_preview/nfe_2/weights'] == 'raw'
    assert sorted(k for k in payload if 'video' in k) == ['train_preview/nfe_2/video_rank_0', 'train_preview/nfe_2/video_rank_2']


def test_pending_skips_pushed_steps_keeps_redone_rows_and_orders_previews(tmp_path):
    write(tmp_path, 'train_update_metrics.jsonl', [update(1), update(2), update(3, loss=9.), update(3, loss=.3), update(4)])
    write(tmp_path, 'preview_metrics.jsonl', [dict(step=2, nfe=4), dict(step=2, nfe=1), dict(step=4, nfe=1)])
    items = mirror.pending(tmp_path, after=2)
    assert [(s, k) for s, k, _ in items] == [(3, 'train'), (4, 'train'), (4, 'preview')]
    assert items[0][2]['metrics']['loss']['mean'] == .3  # a re-done step keeps its last row
    order = mirror.pending(tmp_path, after=0)
    assert [(s, k, r.get('nfe')) for s, k, r in order][:4] == [(1, 'train', None), (2, 'train', None), (2, 'preview', 1), (2, 'preview', 4)]


def test_offline_overrides_follow_the_run_identity(tmp_path):
    assert mirror.offline_overrides(tmp_path) == ['wandb.mode=offline', 'wandb.isolated=true', 'wandb.workspace=null']
    (tmp_path / 'wandb_run.json').write_text(json.dumps(dict(id='a', project='flowmap-flex-pi', entity=None, mode='offline')))
    assert mirror.offline_overrides(tmp_path)[-2:] == ['wandb.workspace=null', 'wandb.project=flowmap-flex-pi']
    (tmp_path / 'wandb_run.json').write_text(json.dumps(dict(id='a', project='faster-wams-wm', entity='sathyafrml', mode='online')))
    assert mirror.offline_overrides(tmp_path)[-2:] == ['wandb.workspace=sathyafrml', 'wandb.project=faster-wams-wm']
