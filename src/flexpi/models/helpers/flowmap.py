"""FlexPi's flow-map config on top of the model-agnostic objective in ``flowmap_core.flowmap``.

The objective math (``map_residuals``, time sampling, JVP helpers) and the shared
config fields live in the core and are re-exported here; FlexPi adds its streams
and its adaptation knobs (mode, initialization, LoRA rank/alpha).
"""
from dataclasses import dataclass
import math

from flowmap_core.flowmap import (  # noqa: F401  (re-exported for FlexPi callers)
    FlowMapObjectiveConfig, MapFn, affine_flow_map, delta_timestep, dX_dt_finite_difference,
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
