#!/usr/bin/env python
"""One-GPU check that a config's training loss runs the way DeepSpeed bf16 runs it.

Under DeepSpeed, accelerate turns native AMP off, so ``accelerator.autocast()`` does
nothing, and DeepSpeed's bf16 engine casts every weight to bf16. The CPU tests and
``profile_flowmap_step.py`` run under ``torch.autocast`` and cannot see a dtype mismatch
that only appears there (the preview FM arm, job 28812863: float32 DINO into the bf16
DINO LayerNorm). This builds the model and the latent-cache dataset as
``runtime.run_training`` does, loads ``pretrained_ckpt``, sets the trainer's train mode,
casts the whole module to bf16, then runs forward and backward of a few real microbatches
with no autocast and no optimizer (ZeRO sharding and communication are not exercised).

    python scripts/bf16_loss_smoke.py --config-name flowmap_robotwin_preview_fm --batches 3
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import default_collate

from flexpi.runtime import build_datasets, wrap_latent_cache
from flexpi.trainer import Wan22Trainer
from flexpi.utils.config_resolvers import register_default_resolvers

GiB = 2 ** 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-name', required=True)
    parser.add_argument('--batches', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('overrides', nargs='*', help='Hydra overrides, as passed to training')
    args = parser.parse_args()
    register_default_resolvers()
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root / 'configs'), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda',
                        skip_dit_load_from_pretrain=True, load_text_encoder=False)
    model.load_checkpoint(str(cfg.pretrained_ckpt), optimizer=None,
                          strict_shape=bool(cfg.get('pretrained_ckpt_strict_shape', True)))
    Wan22Trainer._apply_dit_only_train_mode(model)
    model.bfloat16()  # what DeepSpeed's bf16 engine does to the module
    kinds = {p.dtype for p in model.parameters() if p.requires_grad}
    print(f'model ready in {time.perf_counter() - t0:.0f}s; trainable dtypes {kinds}; '
          f'flow_map.enabled={model.flow_map.enabled}; {torch.cuda.memory_allocated() / GiB:.1f} GiB', flush=True)
    train_ds, val_ds = build_datasets(cfg.data)
    train_ds, _ = wrap_latent_cache(cfg, train_ds, val_ds)
    rng = np.random.default_rng(args.seed)
    for i in range(args.batches):
        index = rng.choice(len(train_ds), int(cfg.batch_size), replace=False)
        sample = default_collate([train_ds[int(j)] for j in index])
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        loss, metrics = model.training_loss(sample)
        loss.backward()
        torch.cuda.synchronize()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(g).all()) for g in grads)
        terms = ' '.join(f'{k}={float(v):.4f}' for k, v in sorted(metrics.items()) if k.startswith('loss'))
        print(f'batch {i} windows {index.tolist()}: loss={float(loss):.4f} ({loss.dtype}) finite={finite} '
              f'grads={len(grads)} {terms} {time.perf_counter() - t:.1f}s '
              f'peak {torch.cuda.max_memory_allocated() / GiB:.1f} GiB', flush=True)
        if not finite:
            raise SystemExit('non-finite loss or gradient')
        model.zero_grad(set_to_none=True)
    print('bf16 loss smoke passed', flush=True)


if __name__ == '__main__':
    main()
