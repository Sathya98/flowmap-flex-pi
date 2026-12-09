"""CPU checks for flow-map runs (LIBERO or RoboTwin) initialized from the task-finetuned release."""
import ast
import argparse
import hashlib
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-name', default='flowmap_libero_pfmm_smoke')
    parser.add_argument('overrides', nargs='*', help='The same Hydra overrides passed to training')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root / 'configs'), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)
    resolve = lambda p: root / str(p)
    weights = resolve(cfg.pretrained_ckpt)
    required = [weights, resolve(cfg.data.train.pretrained_norm_stats),
                resolve(cfg.model.action_dit_pretrained_path)]
    saved_path = weights.parents[2] / 'config.yaml'
    required.append(saved_path)
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'Missing pilot prerequisite: {path}')
    if weights.stat().st_size < 1_000_000_000:
        raise ValueError('Teacher file is unexpectedly small; check for an LFS pointer/incomplete download')
    saved = OmegaConf.load(saved_path)
    current = OmegaConf.to_container(cfg.model, resolve=True)
    old = OmegaConf.to_container(saved.model, resolve=True)
    # Activation checkpointing is a runtime memory setting, not architecture.
    for model_cfg in (current, old):
        for key in ('video_dit_config', 'action_dit_config'):
            model_cfg[key].pop('use_gradient_checkpointing', None)
    # Layout names compare through the alias table (the preview's config says
    # `robotwin_uniform14`, an alias of `tshape_robotwin_384x320_uniform`). Loaded by
    # path: composite_layouts.py is stdlib-only, flexpi/__init__ is not.
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location('_preflight_composite_layouts', root / 'src/flexpi/composite_layouts.py')
    layouts = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = layouts   # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(layouts)
    for model_cfg in (current, old):
        if model_cfg.get('composite_layout') is not None:
            model_cfg['composite_layout'] = layouts.canonical_layout_name(model_cfg['composite_layout'])
    # Compare the actual release architecture, not just the task-config name.
    for key in ('video_dit_config', 'action_dit_config', 'proprio_dim', 'hbridge',
                'composite_layout', 'composite_layout_slot_key_map', 'dino_dim',
                'dino_pixel_unshuffle', 'dino_temporal_stride', 'dino_pred_x0',
                'pointmap_norm_bounds'):
        if key not in old:
            # The RoboTwin release config omits its legacy geometry keys; the run config
            # pins them explicitly (flowmap_robotwin_base.yaml header).
            print(f'Release config omits {key}; run pins {current.get(key)!r}')
            continue
        if current[key] != old[key]:
            raise ValueError(f'Teacher/student configuration mismatch: {key}')
    count = 0
    # Read the exact dataset prompt without importing its ML/video dependencies.
    source = ast.parse((root / 'src/flexpi/datasets/lerobot/robot_video_dataset.py').read_text())
    template = next(ast.literal_eval(node.value) for node in source.body
                    if isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == 'DEFAULT_PROMPT'
                        for target in node.targets))
    for directory in cfg.data.train.dataset_dirs:
        dataset = resolve(directory)
        for name in ('info.json', 'tasks.jsonl', 'episodes.jsonl', 'camera_intrinsics.json'):
            if not (dataset / 'meta' / name).is_file():
                raise FileNotFoundError(dataset / 'meta' / name)
        if not (dataset / 'data').is_dir() or not (dataset / 'videos').is_dir():
            raise FileNotFoundError(f'Missing data/videos directory: {dataset}')
        text_dir = resolve(cfg.data.train.text_embedding_cache_dir)
        # Sharded release (RoboTwin: ~1M prompts): keys in manifest.txt (text_embed_shards.py).
        sharded = (text_dir / 'manifest.txt').is_file() and (text_dir / 'shards').is_dir()
        keys = set((text_dir / 'manifest.txt').read_text().split()) if sharded else None
        for line in (dataset / 'meta/tasks.jsonl').read_text().splitlines():
            prompt = template.format(task=json.loads(line)['task'])
            digest = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
            cache = text_dir / f'{digest}.t5_len{cfg.data.train.context_len}.wan22ti2v5b.pt'
            if not (digest in keys if sharded else cache.is_file()):
                raise FileNotFoundError(f'Missing text cache for {prompt!r}: {text_dir if sharded else cache}')
            count += 1
    # A plain FM fine-tune (the flow-map study's baseline arm) runs through the same
    # launcher with flow_map.enabled false; the flow-map checks apply to maps only.
    # Flex-joint is the config's choice: the full-joint study configs turn it off, the FM
    # baselines (flowmap_robotwin_preview_fm_3ep) and the flex flow-map runs
    # (flowmap_libero_{lmd,lsd}_flex, flowmap_robotwin_preview_lsd_bimodal_v2_streams) keep the
    # paper's stream dropout. Flow-map training supports it (tests/test_flowmap_flex.py).
    print(f'flex_joint.enabled={bool(cfg.model.flex_joint.enabled)}')
    if cfg.model.flow_map.enabled:
        assert cfg.model.flow_map.objective in ('pfmm', 'lmd', 'emd', 'lsd', 'esd', 'psd_m', 'psd_u')
        if cfg.model.flow_map.objective in ('lsd', 'esd', 'psd_m', 'psd_u'):
            assert cfg.model.flow_map.teacher_checkpoint is None, 'Self-distillation must not load a teacher'
        if cfg.model.flow_map.objective == 'lmd':
            assert cfg.model.flow_map.teacher_checkpoint == cfg.pretrained_ckpt
            assert cfg.model.flow_map.dt_method == 'ad'
            assert not cfg.model.flow_map.detach_derivatives
        assert set(cfg.model.flow_map.streams) == {'action', 'video', 'dino', 'pointmap'}
        assert cfg.model.flow_map.mode == 'full'
    print(f'Preflight passed: released initialization, matching architecture, {count} task text caches, '
          f'{len(cfg.data.train.dataset_dirs)} dataset dir(s).')
    if cfg.model.flow_map.enabled:
        print(f'Objective={cfg.model.flow_map.objective}, time_sampling={cfg.model.flow_map.time_sampling}, strip_width={cfg.model.flow_map.strip_width}')
    else:
        print('Objective=FM (flow_map disabled: the model\'s own flow-matching loss)')
    print('This does not validate every video, checkpoint tensor, CUDA/DeepSpeed execution, or GPU memory fit.')


if __name__ == '__main__':
    main()
