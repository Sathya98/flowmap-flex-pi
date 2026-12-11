"""FlexPi's flow-map config on top of the model-agnostic objective in ``flowmap_core.flowmap``.

The objective math (``map_residuals``, time sampling, JVP helpers) and the shared
config fields live in the core and are re-exported here; FlexPi adds its streams
and its adaptation knobs (mode, initialization, LoRA rank/alpha).
"""
from dataclasses import dataclass
import math
from typing import Optional, Union

from flowmap_core.flowmap import (  # noqa: F401  (re-exported for FlexPi callers)
    FlowMapObjectiveConfig, MapFn, ShiftSchedule, affine_flow_map, delta_timestep, dX_dt_finite_difference,
    dX_dt_forward_ad, lmd_residual, map_residuals, sample_inference_grid_pairs, sample_level_pair_strip,
    training_time_pairs, tuple_jvp,
)

STREAMS = ("video", "dino", "pointmap", "action")


@dataclass
class FlowMapConfig(FlowMapObjectiveConfig):
    mode: str = "full"  # full | lora | adapter | heads
    streams: tuple = ("action",)
    initialization: str = "pretrained"  # random resets denoisers, not frozen encoders
    rank: int = 16
    lora_alpha: float = 16.0
    # The Δ embedding's sinusoid input per unit sigma of Δ = t − s. 1000 is FlexPi's
    # timestep scale (every stream's num_train_timesteps) and what every run before
    # 2026-10-30 trained; 10 cuts d emb/dΔ, which the map objectives differentiate
    # through, 100× (notes/diffsynth-lsd-instability-analysis.md, F1). Saved with the
    # checkpoint: a trained Δ path cannot be read at another scale.
    delta_scale: float = 1000.0
    # The learned time loss weight's lr as a multiple of learning_rate, in its own
    # optimizer group without weight decay; 1 keeps it in the model's single group
    # (the earlier runs). Self-distillation, or distillation with
    # distill_learned_time_weighting.
    weight_lr_mult: float = 1.0
    # Stream disentangling (faster-wams notes/flexpi-flowmap-streams.md §8-§9). Every default is the
    # earlier runs' behaviour.
    # F1. Per-stream noise schedules on a shared clock u: stream i sits at sigma_i(u) = k_i u / (1 + (k_i - 1) u).
    # None: every stream at the clock itself (one shared sigma). "fm": each stream's FM training shift (the
    # model's train_<stream>_scheduler: video/dino/pointmap 6, action 1), the path the FM joint sampler follows.
    # Or {stream: shift} for every flow-map stream. Training pairs, the residual and both samplers follow it;
    # needs schedule_shift 1 (the clock itself is unshifted) and a Lagrangian objective (lsd, lmd).
    stream_shifts: Optional[Union[str, dict]] = None
    # F2. The self-distillation diagonal. path: s = t on the off-diagonal's clock, no bell weight, inside the
    # learned weight (the earlier runs). fm: FlexPi's FM loss on the model's own diagonal (Δ = 0): independent
    # per-stream sigma from each FM training scheduler, the bell weight, the FM reductions, outside the learned
    # weight.
    diagonal_law: str = "path"
    # F3. shared: one learned weight w(s, t) on the summed loss. per_stream: one learned log-variance per stream,
    # sum_i exp(-w_i) L_i + w_i, on every term the shared weight covered (the off-diagonal, and the diagonal
    # unless diagonal_law is fm). stream_weight_input: time = a TimeLossWeight of the stream's own (sigma_s,
    # sigma_t); none = a scalar.
    stream_weighting: str = "shared"
    # time: TimeLossWeight (EDM2/Boffi et al.: positional features of (s, t) and a unit-norm random linear map, so it
    # starts at a random O(1) log-variance); none: ScalarLossWeight (one learned log-variance, starting at exactly 0).
    # Applies to the shared weight and to each per-stream weight.
    stream_weight_input: str = "time"
    # diagonal_law fm only: put the FM diagonal inside the learned weight, exp(-w) L_diag + w, as Boffi et al. weight
    # both branches with one w (eq. 19): with stream_weighting shared one weight over everything; with per_stream each
    # stream's weight covers that stream's diagonal and off-diagonal terms. The weights then normalize each stream's
    # two branches together instead of the off-diagonal against a diagonal held at its raw scale. False: the diagonal
    # is outside (the December runs).
    diagonal_in_weight: bool = False
    # per_stream only: a constant c on the weighted terms, c * (exp(-w_i) L_i + w_i). The weights still settle at
    # exp(-w_i) = 1 / L_i, so each stream's weighted term settles at c instead of 1. With diagonal_law fm the
    # diagonal is outside the learned weights at its raw scale, and c sets the off-diagonal branch against it
    # (map_weight cannot: it sits inside the learned weight, which cancels it).
    stream_weight_scale: float = 1.0
    # F4. {stream: tau}: that stream's off-diagonal residual x min(1, sigma_i(t) / tau): unchanged above tau,
    # clean-sample units (the 1/t teacher gain capped at 1/tau) below. None: velocity units everywhere.
    terminal_sigma: Optional[dict] = None

    def __post_init__(self):
        super().__post_init__()
        self.streams = tuple(self.streams)
        if not self.streams or len(set(self.streams)) != len(self.streams) or not set(self.streams) <= set(STREAMS):
            raise ValueError("streams must contain unique action/video/dino/pointmap names")
        if "action" not in self.streams:
            raise ValueError("FlexPi experiments require the action stream")
        if self.mode not in ("adapter", "lora", "full", "heads"):
            raise ValueError(f"Unknown flow_map.mode: {self.mode}")
        if self.initialization not in ("pretrained", "random"):
            raise ValueError("initialization must be pretrained or random")
        if self.initialization == "random" and self.mode != "full":
            raise ValueError("Random initialization requires full training")
        if int(self.rank) != self.rank or self.rank < 1:
            raise ValueError(f"Invalid rank: {self.rank}")
        if not math.isfinite(float(self.lora_alpha)) or self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be finite and positive")
        for name in ("delta_scale", "weight_lr_mult"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, value)
        if self.weight_lr_mult != 1.0 and not self.uses_time_weighting:
            raise ValueError("weight_lr_mult needs the learned time loss weight (learned_time_weighting for "
                             "self-distillation, distill_learned_time_weighting otherwise)")
        self._check_stream_options()

    def _check_stream_options(self):
        if self.stream_shifts is not None:
            if isinstance(self.stream_shifts, str):
                if self.stream_shifts != "fm":
                    raise ValueError('stream_shifts must be None, "fm" or a {stream: shift} map')
            else:
                shifts = {str(k): float(v) for k, v in dict(self.stream_shifts).items()}
                if not set(shifts) <= set(STREAMS) or not set(self.streams) <= set(shifts):
                    raise ValueError(f"stream_shifts must give a shift for every flow-map stream {self.streams} "
                                     f"and name only {STREAMS}")
                for name, value in shifts.items():
                    ShiftSchedule(value)   # finite and positive
                self.stream_shifts = shifts
            if self.schedule_shift != 1.0:
                raise ValueError("stream_shifts replace schedule_shift: the shared clock must be unshifted (1)")
            if self.objective not in ("lsd", "lmd"):
                raise ValueError("stream_shifts support the Lagrangian objectives (lsd, lmd)")
            if self.detach_derivatives:
                raise ValueError("stream_shifts do not support detach_derivatives")
        if self.diagonal_law not in ("path", "fm"):
            raise ValueError("diagonal_law must be path or fm")
        if self.diagonal_law == "fm" and not self.self_distillation:
            raise ValueError("diagonal_law fm is the self-distillation diagonal branch (lsd, esd, psd_m, psd_u)")
        if self.stream_weighting not in ("shared", "per_stream"):
            raise ValueError("stream_weighting must be shared or per_stream")
        if self.stream_weight_input not in ("time", "none"):
            raise ValueError("stream_weight_input must be time or none")
        if self.stream_weighting == "per_stream" and not self.uses_time_weighting:
            raise ValueError("stream_weighting per_stream needs the learned time loss weight")
        if not self.stream_weight_scale > 0:
            raise ValueError("stream_weight_scale must be positive")
        if self.stream_weight_scale != 1 and self.stream_weighting != "per_stream":
            raise ValueError("stream_weight_scale needs stream_weighting per_stream")
        if self.diagonal_in_weight and not (self.diagonal_law == "fm" and self.uses_time_weighting):
            raise ValueError("diagonal_in_weight needs diagonal_law fm and a learned weight (shared or per_stream)")
        if self.terminal_sigma is not None:
            taus = {str(k): float(v) for k, v in dict(self.terminal_sigma).items()}
            if not set(taus) <= set(self.streams):
                raise ValueError(f"terminal_sigma names streams outside flow_map.streams {self.streams}")
            if any(not math.isfinite(v) or not 0 < v <= 1 for v in taus.values()):
                raise ValueError("terminal_sigma values must be in (0, 1]")
            self.terminal_sigma = taus or None
