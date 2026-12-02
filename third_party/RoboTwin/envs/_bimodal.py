"""Branching scripted experts for the bimodal RoboTwin variants (faster-wams/notes/robotwin-bimodal-tasks.md).

Each variant is a copy of a base task whose one free decision (arm, order, grasp side, strategy, goal) is drawn
from a coin instead of a deterministic rule of the scene. The coin is drawn from ``np.random`` at the top of
``play_once``, right after ``load_actors``; the base task seeds ``np.random`` from the episode seed in
``_init_task_env_``, so the branch is a deterministic function of the seed and replays identically in collection
phase 2 and in the eval harness's expert check. ``force_branch`` (a ``setup_demo`` kwarg) overrides the coin for the
collector's both-branch gate; the coin is still consumed, so the RNG stream, and hence the drawn branch, is the same
with and without forcing. The record goes to ``info["bimodal"]``, a sibling of ``info["info"]``: the instruction
generator reads ``info["info"]`` as the template placeholders and rejects templates whose placeholders do not match
its keys, so nothing but placeholders may go there.
"""
import sys

import numpy as np


def sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-float(x))))


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v if isinstance(v, (str, type(None))) else str(v)


class BimodalMixin:
    """Mix in before ``Base_Task``. Subclasses set ``BRANCHES`` and call ``draw_branch`` once in ``play_once``."""

    BRANCHES = ()  # labels of the modes, in a fixed order
    GATE_BRANCHES = None  # modes the collector must plan for every seed; None = all of BRANCHES

    def _init_bimodal(self, force_branch=None):
        if force_branch is not None and force_branch not in self.BRANCHES:
            raise ValueError(f"force_branch {force_branch!r} is not one of {self.BRANCHES}")
        self.force_branch = force_branch
        self.branch = None
        self.branch_record = None
        self.fail_stage = None

    def draw_branch(self, probs, scene=None):
        """Draw one of ``BRANCHES`` with probabilities ``probs[label]`` (normalised), honour ``force_branch``,
        record everything in ``info["bimodal"]`` and return the chosen label."""
        labels = list(self.BRANCHES)
        p = np.array([float(probs[b]) for b in labels], dtype=np.float64)
        if (p < 0).any() or not np.isfinite(p).all() or p.sum() <= 0:
            raise ValueError(f"bad branch probabilities {probs}")
        p = p / p.sum()
        u = float(np.random.rand())  # always consumed: same RNG stream with and without forcing
        drawn = labels[min(int(np.searchsorted(np.cumsum(p), u, side="right")), len(labels) - 1)]
        forced = getattr(self, "force_branch", None)
        chosen = forced if forced is not None else drawn
        self.branch = chosen
        self.branch_record = {
            "branch": chosen,
            "drawn": drawn,
            "forced": forced is not None,
            "u": u,  # the raw coin, so realised rates can be audited against p
            "p": {b: float(x) for b, x in zip(labels, p)},
            "scene": _jsonable(scene or {}),
        }
        if hasattr(self, "info") and isinstance(self.info, dict):
            self.info["bimodal"] = self.branch_record
        return chosen

    def move(self, *args, **kwargs):
        """``Base_Task.move`` that also records where planning first failed: ``fail_stage`` = "function:line" of the
        caller (normally a line of ``play_once``), so the gate record says whether the grasp, carry or place broke.
        ``Base_Task.move`` returns early once ``plan_success`` is False, so the first failing call is the one."""
        before = getattr(self, "plan_success", True)
        out = super().move(*args, **kwargs)
        if before is not False and self.plan_success is False and getattr(self, "fail_stage", None) is None:
            caller = sys._getframe(1)
            self.fail_stage = f"{caller.f_code.co_name}:{caller.f_lineno}"
        return out

    def success_detail(self):
        """Per-variant diagnostics of the end state (distances, flags) for the gate record; JSON-safe dict."""
        return {}

    def first_plannable_contact(self, actor, arm_tag, group, pre_dis=0.1):
        """``[i]`` for the first contact point ``i`` of ``group`` whose pre-grasp and grasp poses the planner reaches
        from the current state, else the whole group (the expert then fails as before). ``choose_grasp_pose``
        scores contact points by orientation only, so on an awkward side it can pick a pose the arm cannot reach
        while the other point of the same side would plan. Only queries the planner (no motion). Without planning
        (replay phase) the group is returned unchanged, which is safe because the replay ignores the grasp target."""
        if not getattr(self, "need_plan", True) or len(group) < 2:
            return list(group)
        plan = self.robot.left_plan_path if str(arm_tag) == "left" else self.robot.right_plan_path
        for i in group:
            try:
                pre_pose, pose = self.choose_grasp_pose(actor, arm_tag, pre_dis=pre_dis, contact_point_id=[i])
                if (pre_pose is not None and plan(pre_pose)["status"] == "Success"
                        and plan(pose)["status"] == "Success"):
                    return [i]
            except Exception:
                pass
        return list(group)
