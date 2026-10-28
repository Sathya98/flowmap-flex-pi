"""
RobotWin single-task evaluation entrypoint (Hydra).

Features:
- Read `configs/sim_robotwin.yaml`.
- Check or create the symlink:
  `RoboTwin/policy/flexpi -> experiments/robotwin/flexpi`.
- Forward config overrides to the official RoboTwin entrypoint
  `script/eval_policy.py` and save logs.

Common arguments:
- `ckpt`: path to the FlexPi checkpoint (required).
- `EVALUATION.task_name`: task name to evaluate (required).
- `gpu_id`: sets `CUDA_VISIBLE_DEVICES`.

Examples:
1) Minimal run
   python experiments/robotwin/eval_robotwin_single.py \
     ckpt=/path/to/ckpt.pt \
     EVALUATION.task_name=click_alarmclock

2) Run with more evaluation overrides
   python experiments/robotwin/eval_robotwin_single.py \
     ckpt=/path/to/ckpt.pt \
     EVALUATION.task_name=click_alarmclock \
     EVALUATION.task_config=demo_randomized \
     EVALUATION.replan_steps=4 \
     EVALUATION.num_inference_steps=4 \
     gpu_id=0
"""

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_NAME = "flexpi_policy"


def _resolve_path(path_str: str, *, base: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_str))))
    if not path.is_absolute():
        path = (base / path).resolve()
    return path.resolve()


def _resolve_optional_path(path_value: Any, *, base: Path) -> Path | None:
    if path_value is None:
        return None
    text = str(path_value).strip()
    if text == "" or text.lower() in {"none", "null"}:
        return None
    return _resolve_path(text, base=base)


def _resolve_dataset_stats_path(cfg: DictConfig, ckpt_path: Path) -> Path:
    explicit = _resolve_optional_path(cfg.EVALUATION.dataset_stats_path, base=PROJECT_ROOT)
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)

    for parent in list(ckpt_path.parents)[:4]:
        candidates.append((parent / "dataset_stats.json").resolve())

    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved

    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Tried explicit "
        "EVALUATION.dataset_stats_path and checkpoint parent directories. "
        "Please pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def _resolve_ckpt_tag(ckpt_path: Path) -> str:
    parts = ckpt_path.resolve().parts
    if "runs" in parts:
        runs_idx = parts.index("runs")
        if runs_idx + 2 >= len(parts):
            raise ValueError(
                f"`ckpt` under runs must follow .../runs/<task>/<date_dir>/..., got: {ckpt_path}"
            )
        task_name = parts[runs_idx + 1]
        date_dir = parts[runs_idx + 2]
        if task_name == "" or date_dir == "":
            raise ValueError(
                f"`ckpt` under runs must follow .../runs/<task>/<date_dir>/..., got: {ckpt_path}"
            )
        return f"{task_name}_{date_dir}"
    return ckpt_path.stem


def _ensure_policy_symlink(robotwin_root: Path, policy_source_dir: Path) -> Path:
    policy_root = robotwin_root / "policy"
    if not policy_root.is_dir():
        raise FileNotFoundError(f"RoboTwin policy directory not found: {policy_root}")

    policy_target = policy_root / POLICY_NAME
    source_resolved = policy_source_dir.resolve()

    if not policy_target.exists() and not policy_target.is_symlink():
        policy_target.symlink_to(source_resolved, target_is_directory=True)
        return policy_target

    if policy_target.is_symlink():
        target_resolved = policy_target.resolve()
        if target_resolved != source_resolved:
            raise RuntimeError(
                f"Policy symlink conflict: {policy_target} -> {target_resolved}, "
                f"expected -> {source_resolved}"
            )
        return policy_target

    raise RuntimeError(
        f"Path already exists and is not a symlink: {policy_target}. "
        "Please handle it manually to avoid overriding existing policy files."
    )


UNIT_BEGIN, UNIT_END = "@@EVAL_UNIT_BEGIN", "@@EVAL_UNIT_END"   # printed by script/eval_policy.py


def _format_override_value(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "None"
    if isinstance(value, (int, float)):
        return str(value)
    # Lists / OmegaConf ListConfig / dicts → Python literal so the subprocess
    # can ast.literal_eval back to a real list (needed for step_skip_thresholds
    # and step_skip_sim_sources). repr(["dino", "pointmap"]) = "['dino', 'pointmap']".
    try:
        from omegaconf import ListConfig, DictConfig
        if isinstance(value, (ListConfig, DictConfig)):
            from omegaconf import OmegaConf
            return repr(OmegaConf.to_container(value, resolve=True))
    except ImportError:
        pass
    if isinstance(value, (list, tuple, dict)):
        return repr(value)
    return repr(str(value))


def _append_override(overrides: list[str], key: str, value: Any, *, skip_none: bool = True) -> None:
    if skip_none and value is None:
        return
    overrides.extend([f"--{key}", _format_override_value(value)])


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_robotwin.yaml")
def main(cfg: DictConfig):
    if cfg.ckpt is None:
        raise ValueError("`ckpt` must not be None.")
    # Worker mode (run_robotwin_manager.py, persistent workers): the units file lists the
    # (task, task_config[, episode]) units; this process loads the model once (or connects to a
    # policy server, EVALUATION.policy_server) and claims them in turn. Serve mode
    # (EVALUATION.serve_address_file): run the policy server for the workers instead.
    worker_units_file = cfg.EVALUATION.get("worker_units_file")
    serve_address_file = cfg.EVALUATION.get("serve_address_file")
    if cfg.EVALUATION.task_name is None and not worker_units_file and not serve_address_file:
        raise ValueError("`EVALUATION.task_name` must not be None.")

    ckpt_path = _resolve_path(str(cfg.ckpt), base=PROJECT_ROOT)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt_tag = _resolve_ckpt_tag(ckpt_path)

    robotwin_root = _resolve_path(str(cfg.EVALUATION.robotwin_root), base=PROJECT_ROOT)
    if not robotwin_root.exists():
        raise FileNotFoundError(f"RoboTwin root not found: {robotwin_root}")

    policy_source_dir = (PROJECT_ROOT / "experiments" / "robotwin" / POLICY_NAME).resolve()
    if not policy_source_dir.is_dir():
        raise FileNotFoundError(f"Policy source directory not found: {policy_source_dir}")

    _ensure_policy_symlink(robotwin_root=robotwin_root, policy_source_dir=policy_source_dir)

    output_dir = _resolve_path(str(cfg.EVALUATION.output_dir), base=PROJECT_ROOT)
    run_ts = output_dir.name
    if run_ts == "":
        raise ValueError(f"Invalid EVALUATION.output_dir (missing run_ts): {output_dir}")
    run_output_dir = (
        PROJECT_ROOT
        / "evaluate_results"
        / "robotwin"
        / ckpt_tag
        / run_ts
    )
    run_output_dir.mkdir(parents=True, exist_ok=True)
    if serve_address_file:
        log_name = f"server_gpu{cfg.gpu_id}"
    elif worker_units_file:
        log_name = f"worker_gpu{cfg.gpu_id}_{os.getpid()}"
    else:
        log_name = str(cfg.EVALUATION.task_name)
    log_file = run_output_dir / f"eval_{log_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    robotwin_eval_base = (
        PROJECT_ROOT
        / "evaluate_results"
        / "robotwin"
        / ckpt_tag
        / run_ts
        / str(cfg.EVALUATION.task_name)
    )

    sim_cfg_path = (PROJECT_ROOT / "configs" / "sim_robotwin.yaml").resolve()
    sim_task = HydraConfig.get().runtime.choices.get("task")

    dataset_stats_path = _resolve_dataset_stats_path(cfg, ckpt_path)

    overrides: list[str] = []
    if worker_units_file:
        _append_override(overrides, "worker_units_file", str(worker_units_file))
    else:
        _append_override(overrides, "task_name", cfg.EVALUATION.task_name)
        _append_override(overrides, "task_config", cfg.EVALUATION.task_config)
    _append_override(overrides, "ckpt_setting", str(ckpt_path))
    _append_override(overrides, "seed", cfg.seed)
    _append_override(overrides, "policy_name", cfg.EVALUATION.policy_name)
    _append_override(overrides, "instruction_type", cfg.EVALUATION.instruction_type)
    _append_override(overrides, "eval_num_episodes", cfg.EVALUATION.eval_num_episodes)

    _append_override(overrides, "sim_cfg_path", str(sim_cfg_path))
    _append_override(overrides, "sim_task", sim_task)
    if not worker_units_file:
        _append_override(overrides, "eval_output_dir", str(robotwin_eval_base))
    _append_override(overrides, "policy_server", _resolve_optional_path(cfg.EVALUATION.get("policy_server"),
                                                                       base=PROJECT_ROOT))
    for key in ("expert_cache_dir", "prompt_cache_dir"):
        _append_override(overrides, key, _resolve_optional_path(cfg.EVALUATION.get(key), base=PROJECT_ROOT))
    _append_override(overrides, "mixed_precision", cfg.mixed_precision)
    _append_override(overrides, "device", cfg.EVALUATION.device)
    _append_override(overrides, "dataset_stats_path", str(dataset_stats_path))
    _append_override(overrides, "action_horizon", cfg.EVALUATION.action_horizon)
    _append_override(overrides, "replan_steps", cfg.EVALUATION.replan_steps)
    _append_override(overrides, "num_inference_steps", cfg.EVALUATION.num_inference_steps)
    _append_override(overrides, "sigma_shift", cfg.EVALUATION.sigma_shift)
    _append_override(overrides, "text_cfg_scale", cfg.EVALUATION.text_cfg_scale)
    _append_override(overrides, "negative_prompt", cfg.EVALUATION.negative_prompt)
    _append_override(overrides, "rand_device", cfg.EVALUATION.rand_device)
    _append_override(overrides, "tiled", cfg.EVALUATION.tiled)
    _append_override(overrides, "timing_enabled", cfg.EVALUATION.timing_enabled)
    _append_override(
        overrides,
        "skip_get_obs_within_replan",
        cfg.EVALUATION.skip_get_obs_within_replan,
    )
    _append_override(overrides, "offload_text_encoder", cfg.EVALUATION.get("offload_text_encoder", False))
    _append_override(overrides, "torch_compile", cfg.EVALUATION.get("torch_compile", False))
    _append_override(overrides, "torch_compile_mode", cfg.EVALUATION.get("torch_compile_mode", "reduce-overhead"))
    _append_override(overrides, "torch_compile_scope", cfg.EVALUATION.get("torch_compile_scope", "step"))
    _append_override(overrides, "attn_backend", cfg.EVALUATION.get("attn_backend", "sdpa"))
    _append_override(overrides, "compile_encoders", cfg.EVALUATION.get("compile_encoders", False))
    _append_override(overrides, "torch_compile_backend", cfg.EVALUATION.get("torch_compile_backend", "inductor"))
    _append_override(overrides, "quantization", cfg.EVALUATION.get("quantization"))
    _append_override(overrides, "trt_joint_engine_path", cfg.EVALUATION.get("trt_joint_engine_path"))
    _append_override(overrides, "trt_joint_free_video_blocks", cfg.EVALUATION.get("trt_joint_free_video_blocks"))
    _append_override(overrides, "trt_joint_prefill_split_engine_path", cfg.EVALUATION.get("trt_joint_prefill_split_engine_path"))
    _append_override(overrides, "trt_joint_decode_split_engine_path", cfg.EVALUATION.get("trt_joint_decode_split_engine_path"))
    _append_override(overrides, "solver", cfg.EVALUATION.get("solver"))
    _append_override(overrides, "glue_cache", cfg.EVALUATION.get("glue_cache"))
    _append_override(overrides, "encoder_cuda_graph", cfg.EVALUATION.get("encoder_cuda_graph"))
    _append_override(overrides, "joint_loop_cuda_graph", cfg.EVALUATION.get("joint_loop_cuda_graph"))
    _append_override(overrides, "dynamic_step_skip", cfg.EVALUATION.get("dynamic_step_skip", False))
    _append_override(overrides, "step_skip_thresholds", cfg.EVALUATION.get("step_skip_thresholds"))
    _append_override(overrides, "step_skip_sim_sources", cfg.EVALUATION.get("step_skip_sim_sources"))
    _append_override(overrides, "step_skip_sim_aggregation", cfg.EVALUATION.get("step_skip_sim_aggregation", "mean"))
    _append_override(overrides, "infer_joint_video", cfg.EVALUATION.get("infer_joint_video"))
    _append_override(overrides, "infer_joint_dino", cfg.EVALUATION.get("infer_joint_dino"))
    _append_override(overrides, "infer_joint_pointmap", cfg.EVALUATION.get("infer_joint_pointmap"))
    _append_override(overrides, "infer_present_video", cfg.EVALUATION.get("infer_present_video"))
    _append_override(overrides, "infer_present_dino", cfg.EVALUATION.get("infer_present_dino"))
    _append_override(overrides, "infer_present_pointmap", cfg.EVALUATION.get("infer_present_pointmap"))
    # Forwarded like the flags above, so the launchers' pin actually reaches
    # deploy_policy. Absent -> None -> skipped, leaving the auto-detect from
    # the trained `data.train._target_` in charge.
    _append_override(overrides, "use_per_cam", cfg.EVALUATION.get("use_per_cam"))

    server_command = cfg.EVALUATION.get("server_command")
    if serve_address_file:
        entry = [str(PROJECT_ROOT / "experiments" / "robotwin" / "serve_robotwin_policy.py"),
                 "--address-file", str(_resolve_path(str(serve_address_file), base=PROJECT_ROOT))]
    else:
        entry = ["script/eval_policy.py"]
    cmd = [
        sys.executable,
        "-u",
        *entry,
        "--config",
        f"policy/{POLICY_NAME}/deploy_policy.yml",
        "--overrides",
        *overrides,
    ]
    if serve_address_file and server_command:   # another model's server (EVALUATION.server_command)
        command = str(server_command)
        for key, value in (("address_file", _resolve_path(str(serve_address_file), base=PROJECT_ROOT)),
                           ("gpu_id", cfg.gpu_id), ("nfe", cfg.EVALUATION.num_inference_steps), ("seed", cfg.seed),
                           ("output_dir", run_output_dir)):
            command = command.replace(f"@{key}@", str(value))
        cmd = ["bash", "-c", command]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)
    env["PYTHONUNBUFFERED"] = "1"

    with open(log_file, "w", encoding="utf-8") as log_f:
        process = subprocess.Popen(
            cmd,
            cwd=str(robotwin_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        unit_log = None   # worker mode: each unit's lines also go to its own eval_<task>_<ts>.log
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            # The worker log carries wall-clock stamps (per-unit logs stay as RoboTwin prints them).
            log_f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {line}" if worker_units_file else line)
            log_f.flush()
            if line.startswith(UNIT_BEGIN):
                fields = line.split()   # marker, task, task_config[, episode]
                if len(fields) > 3:     # episode unit: one log per episode, appended over retries
                    setting = fields[2].removeprefix("demo_")   # clean | randomized
                    unit_log = (run_output_dir / f"eval_{fields[1]}_{setting}_ep{int(fields[3]):03d}.log").open(
                        "a", encoding="utf-8")
                else:
                    unit_log = (run_output_dir / f"eval_{fields[1]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log").open(
                        "w", encoding="utf-8")
            if unit_log is not None:
                unit_log.write(line)
                unit_log.flush()
            if line.startswith(UNIT_END):
                unit_log.close()
                unit_log = None
                task_name, task_config = line.split()[1:3]
                _save_eval_config(cfg, run_output_dir, task_name, task_config)
        if unit_log is not None:
            unit_log.close()
        return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(f"RoboTwin evaluation failed with return code {return_code}. Log: {log_file}")

    print(f"Evaluation finished successfully. Log saved to: {log_file}")
    if not worker_units_file and not serve_address_file:
        OmegaConf.save(
            config=cfg,
            f=str(run_output_dir / f"eval_config_{str(cfg.EVALUATION.task_name)}.yaml"),
        )


def _save_eval_config(cfg: DictConfig, run_output_dir: Path, task_name: str, task_config: str) -> None:
    unit_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    unit_cfg.EVALUATION.task_name = task_name
    unit_cfg.EVALUATION.task_config = task_config
    OmegaConf.save(config=unit_cfg, f=str(run_output_dir / f"eval_config_{task_name}.yaml"))


if __name__ == "__main__":
    main()
