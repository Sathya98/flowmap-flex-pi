"""stack_bowls_three with the stacking order drawn uniformly from the six permutations.

Bimodal variant (faster-wams/notes/robotwin-bimodal-tasks.md): uniform p = 1/6, path-dependent cost (which bowl
travels farthest, and over what). The three bowls are the same model, so every order builds the same stack. The
base task sorts the bowls by y and stacks them nearest first (bottom) to farthest last (top). Branch labels list
the bowls in placement order, n = nearest the robot (smallest y), m = middle, f = farthest: "nmf" is the base
order. Decision points at the first grasp (which of three) and again after the first bowl is placed (which of the
remaining two): the modes reappear mid-episode. The coin is drawn once, at the top of play_once.

Changes vs base:
- the order comes from the coin; each bowl goes 0.05 m above the previously placed bowl's actual pose, as in the
  base;
- spawn: every bowl at least 0.16 m (base 0.13) from the stack target (0, -0.1). The bowl rim radius is 0.068 m,
  so at 0.13 a standing bowl can touch the stack rim against rim at the gripped side. The base order clears the
  bowls front to back, so the bowls still standing while it places are the farther ones; other orders leave the
  nearer ones, which sit closer to the target (Monte Carlo, rim gap < 2 cm while some bowl is placed: 20% of
  base-zone scenes for "nmf"/"nfm", 29% for "mnf"/"mfn", 42% for "fnm"/"fmn"; 0% for all at 0.16);
- spawn: every bowl at y <= 0.10 (base 0.15). The 0.1 m lift right after the grasp is out of reach beyond that
  (probe r1: all 93 failed lifts had the bowl at y 0.106-0.149, none of 664 lifts at y <= 0.104 failed; the grasp
  itself failed at y 0.104-0.106 in 2 scenes). At most SPAWN_TRIES draws per bowl (Monte Carlo: the last bowl's
  acceptance is >= 1.8%, so the bound is not reached in practice); past it the scene is rejected like an unstable one;
- arm rule (side of the bowl), grasp contact per arm, lift 0.1, place offsets and back_to_origin when the arm
  switches: as in the base;
- success: the base check sorts the bowls by height, so it is order-free and kept unchanged;
- info["info"] = {"{A}": bowl model}, as in the base.
"""
import itertools
import os
from copy import deepcopy
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin
import sapien
import math
import numpy as np


class stack_bowls_three_anyorder(BimodalMixin, Base_Task):

    BRANCHES = tuple("".join(p) for p in itertools.permutations("nmf"))  # nmf nfm mnf mfn fnm fmn
    TARGET_XY = (0.0, -0.1)
    TARGET_CLEARANCE = 0.16  # base 0.13; 2 x rim radius 0.068 + 0.024
    BOWL_Y_MAX = 0.10  # base 0.15; the lift after the grasp fails beyond ~0.105 (reach)
    SPAWN_TRIES = 1000  # draws per bowl before the scene is rejected
    # Probe r5 A/B experiment (removed once it decides): BOWLS_EXPERIMENT selects one candidate fix for the stack being
    # knocked apart at a release (r2-r4). "" = current code; "depen" = cap the bowls' depenetration velocity (PhysX
    # default unlimited, 1e32: overlapping convex pieces of two nested bowls are pushed apart at any speed); "depen_iters"
    # = depen + 30 solver position iterations for the bowls (default 10); "iters" = the 30 iterations alone; "low_release" = stack target 0.035 above the
    # bowl below instead of 0.05 (release ~0.5 cm instead of ~2 cm above the resting spot, straight down).
    EXPERIMENT = os.environ.get("BOWLS_EXPERIMENT", "")

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        bowl_pose_lst = []
        for i in range(3):
            bowl_pose = rand_pose(
                xlim=[-0.3, 0.3],
                ylim=[-0.15, self.BOWL_Y_MAX],
                qpos=[0.5, 0.5, 0.5, 0.5],
                ylim_prop=True,
                rotate_rand=False,
            )

            def check_bowl_pose(bowl_pose):
                for j in range(len(bowl_pose_lst)):
                    if (np.sum(pow(bowl_pose.p[:2] - bowl_pose_lst[j].p[:2], 2)) < 0.0169):
                        return False
                return True

            tries = 1
            while (abs(bowl_pose.p[0]) < 0.09
                   or np.sum(pow(bowl_pose.p[:2] - np.array(self.TARGET_XY), 2)) < self.TARGET_CLEARANCE**2
                   or not check_bowl_pose(bowl_pose)):
                if tries >= self.SPAWN_TRIES:
                    raise UnStableError(f"bowl {i + 1}: no free spawn pose in {tries} draws")
                tries += 1
                bowl_pose = rand_pose(
                    xlim=[-0.3, 0.3],
                    ylim=[-0.15, self.BOWL_Y_MAX],
                    qpos=[0.5, 0.5, 0.5, 0.5],
                    ylim_prop=True,
                    rotate_rand=False,
                )
            bowl_pose_lst.append(deepcopy(bowl_pose))

        bowl_pose_lst = sorted(bowl_pose_lst, key=lambda x: x.p[1])

        def create_bowl(bowl_pose):
            return create_actor(self, pose=bowl_pose, modelname="002_bowl", model_id=3, convex=True)

        self.bowl1 = create_bowl(bowl_pose_lst[0])  # nearest (smallest y)
        self.bowl2 = create_bowl(bowl_pose_lst[1])
        self.bowl3 = create_bowl(bowl_pose_lst[2])  # farthest
        if self.EXPERIMENT in ("depen", "depen_iters", "iters"):
            for bowl in (self.bowl1, self.bowl2, self.bowl3):
                for component in bowl.actor.get_components():
                    if isinstance(component, sapien.physx.PhysxRigidDynamicComponent):
                        if self.EXPERIMENT in ("depen", "depen_iters"):
                            component.set_max_depenetration_velocity(0.3)
                        if self.EXPERIMENT in ("depen_iters", "iters"):
                            component.set_solver_position_iterations(30)

        self.add_prohibit_area(self.bowl1, padding=0.07)
        self.add_prohibit_area(self.bowl2, padding=0.07)
        self.add_prohibit_area(self.bowl3, padding=0.07)
        self.hold_trace = []  # diagnostics only: every bowl's position after each move (success_detail)
        target_pose = [-0.1, -0.15, 0.1, -0.05]
        self.prohibited_area.append(target_pose)
        self.bowl1_target_pose = np.array([0, -0.1, 0.76])
        self.quat_of_target_pose = [0, 0.707, 0.707, 0]

    def move_bowl(self, actor, target_pose):
        actor_pose = actor.get_pose().p
        arm_tag = ArmTag("left" if actor_pose[0] < 0 else "right")

        if self.las_arm is None or arm_tag == self.las_arm:
            self.move(
                self.grasp_actor(
                    actor,
                    arm_tag=arm_tag,
                    contact_point_id=[0, 2][int(arm_tag == "left")],
                    pre_grasp_dis=0.1,
                ))
        else:
            self.move(
                self.grasp_actor(
                    actor,
                    arm_tag=arm_tag,
                    contact_point_id=[0, 2][int(arm_tag == "left")],
                    pre_grasp_dis=0.1,
                ),
                self.back_to_origin(arm_tag=arm_tag.opposite),
            )
        self._trace("grasp", arm_tag)
        self.move(self.move_by_displacement(arm_tag, z=0.1))
        self._trace("lift", arm_tag)
        place_arm, place_actions = self.place_actor(
            actor,
            target_pose=target_pose.tolist() + self.quat_of_target_pose,
            arm_tag=arm_tag,
            functional_point_id=0,
            pre_dis=0.09,
            dis=0,
            constrain="align",
        )
        # executed one action per move call (for one arm, move() plans and runs its actions one by one, so motion
        # and saved paths are unchanged) to trace the stack after each step: above the stack, descent, release
        for step, action in enumerate(place_actions):
            self.move((place_arm, [action]))
            self._trace(f"place{step}_{action.action}", arm_tag)
        self._trace("place", arm_tag)
        self.move(self.move_by_displacement(arm_tag, z=0.09))
        self._trace("retreat", arm_tag)
        self.las_arm = arm_tag
        return arm_tag

    def play_once(self):
        bowls = {"n": self.bowl1, "m": self.bowl2, "f": self.bowl3}
        order = self.draw_branch(
            {b: 1.0 / len(self.BRANCHES) for b in self.BRANCHES},
            scene={c: bowl.get_pose().p[:2] for c, bowl in bowls.items()},
        )
        self.las_arm = None
        target = self.bowl1_target_pose
        for c in order:
            self.move_bowl(bowls[c], target)
            # the next bowl goes 0.05 m above the one just placed (base rule, read from its actual pose)
            target = bowls[c].get_pose().p + [0, 0, 0.035 if self.EXPERIMENT == "low_release" else 0.05]
        self.info["info"] = {"{A}": "002_bowl/base3"}
        return self.info

    def _trace(self, stage, arm_tag):
        """Diagnostics only (reads state, draws no random numbers): every bowl's position and both gripper values
        after a move, so a stack knocked apart can be placed at a move (r1: 29 runs, inferred at right-arm places)."""
        self.hold_trace.append({
            "stage": stage,
            "arm": str(arm_tag),
            "bowls": {c: [round(float(v), 4) for v in b.get_pose().p]
                      for c, b in (("n", self.bowl1), ("m", self.bowl2), ("f", self.bowl3))},
            "gripper": [round(float(self.robot.get_left_gripper_val()), 3),
                        round(float(self.robot.get_right_gripper_val()), 3)],
        })

    def success_detail(self):
        p = {"n": self.bowl1.get_pose().p, "m": self.bowl2.get_pose().p, "f": self.bowl3.get_pose().p}
        lo, mid, hi = sorted(p, key=lambda c: p[c][2])
        target_height = [0.74 + self.table_z_bias, 0.77 + self.table_z_bias, 0.81 + self.table_z_bias]
        return {
            "stack_bottom_to_top": lo + mid + hi,
            "matches_branch": bool(self.branch is not None and lo + mid + hi == self.branch),
            "dxy_mid_bottom": [float(v) for v in (p[mid][:2] - p[lo][:2])],
            "dxy_top_mid": [float(v) for v in (p[hi][:2] - p[mid][:2])],
            "bottom_xy_minus_target": [float(p[lo][0] - self.TARGET_XY[0]), float(p[lo][1] - self.TARGET_XY[1])],
            "z_minus_target": [float(p[c][2] - h) for c, h in zip((lo, mid, hi), target_height)],
            "left_open": bool(self.is_left_gripper_open()),
            "right_open": bool(self.is_right_gripper_open()),
            "trace": self.hold_trace,
            "experiment": self.EXPERIMENT,
        }

    def check_success(self):
        bowl1_pose = self.bowl1.get_pose().p
        bowl2_pose = self.bowl2.get_pose().p
        bowl3_pose = self.bowl3.get_pose().p
        bowl1_pose, bowl2_pose, bowl3_pose = sorted([bowl1_pose, bowl2_pose, bowl3_pose], key=lambda x: x[2])
        target_height = [
            0.74 + self.table_z_bias,
            0.77 + self.table_z_bias,
            0.81 + self.table_z_bias,
        ]
        eps = 0.02
        eps2 = 0.04
        return (np.all(abs(bowl1_pose[:2] - bowl2_pose[:2]) < eps2)
                and np.all(abs(bowl2_pose[:2] - bowl3_pose[:2]) < eps2)
                and np.all(np.array([bowl1_pose[2], bowl2_pose[2], bowl3_pose[2]]) - target_height < eps)
                and self.is_left_gripper_open() and self.is_right_gripper_open())
