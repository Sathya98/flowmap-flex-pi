"""Joint-space relative actions for embodiments without EEF poses (RoboTwin's 14-D aloha arms).

The joint half of ``Yam32DRelativeAction``: chosen action channels become deltas to an anchor
state (``anchor="first"``: the window's first observed state, the YAM / yam_openpi convention the
preview checkpoints trained with), every other channel (the grippers) passes through absolute,
and the state stays absolute. Action and state share one channel layout.

Deploy inverts it with the current observed state as the anchor (a one-frame state window), so
``backward`` needs ``state`` in the batch, as ``forward`` does.
"""
from __future__ import annotations

from typing import Dict, List, Literal

import torch


class RelativeJointAction:
    def __init__(self, joint_ids: List[int], anchor: Literal["first", "last"] = "first",
                 key: str = "default") -> None:
        if anchor not in ("first", "last"):
            raise ValueError(f"anchor must be 'first' or 'last', got {anchor!r}")
        self.joint_ids = [int(i) for i in joint_ids]
        if not self.joint_ids or len(set(self.joint_ids)) != len(self.joint_ids) or min(self.joint_ids) < 0:
            raise ValueError(f"joint_ids must be unique non-negative channel ids, got {joint_ids}")
        self.anchor = anchor
        self.key = key

    def set_shape_meta(self, shape_meta) -> None:
        for name in ("action", "state"):
            dim = sum(m["shape"] for m in shape_meta[name])
            if max(self.joint_ids) >= dim:
                raise ValueError(f"joint id {max(self.joint_ids)} is outside the {dim}-wide {name}")

    def forward(self, batch: Dict) -> Dict:
        return self._apply(batch, sign=-1.0)

    def backward(self, batch: Dict) -> Dict:
        return self._apply(batch, sign=1.0)

    def _apply(self, batch: Dict, sign: float) -> Dict:
        if "action" not in batch:
            return batch            # a state-only batch (deploy's proprio path): the state stays absolute
        if "state" not in batch:
            raise ValueError("RelativeJointAction needs 'state' in the batch (the anchor)")
        state = batch["state"][self.key]            # [..., T_obs, D]
        action = batch["action"][self.key]          # [..., T_act, D]
        base = state[..., 0 if self.anchor == "first" else state.shape[-2] - 1, :]
        ids = torch.as_tensor(self.joint_ids, device=action.device)
        out = action.clone()
        out[..., ids] = action[..., ids] + sign * base[..., None, :][..., ids].to(action.dtype)
        batch["action"][self.key] = out
        return batch
