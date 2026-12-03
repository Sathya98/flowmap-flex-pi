"""place_a2b_left and place_a2b_right as one task: after the shared grasp and lift, A goes to either side of B.

Bimodal variant #7 (faster-wams/notes/robotwin-bimodal-tasks.md, design axes of §1.1): scene-dependent p, small
scene-dependent cost gap, branch mid-episode. The two base tasks differ only in the goal (B.x - 0.13 or B.x + 0.13),
B's spawn zone and the x-order term of the check; both grasp A with the arm on A's side, lift 0.1 m and place.

Changes vs the base tasks, and why:
- Spawn. The arm stays the base rule (side of A), fixed at spawn: |A.x| in [0.02, 0.22] (base [0, 0.22]; the 2 cm
  dead band keeps the side, hence the arm, from flipping while the scene settles). B spawns on A's side at
  0.10 <= |B.x| <= 0.14 (base: [-0.1, 0.1] or the far side, which put one of the two goals out of the grasping
  arm's reach), so both goals lie in that arm's reach: the inner goal at most 3 cm past the midline (the left arm
  pressed the bell at x = +0.08 in click_bell_either), the outer one at |x| <= 0.27, 3 cm past the base's 0.23 and
  in front of the arm's shoulder (|x| = 0.30). A and B are drawn as a pair until |dy| >= 0.1 (base rule, which also
  gives distance >= 0.1); A.y in [-0.2, 0] as in the base, B.y in [-0.2, -0.06] (base [-0.2, 0]; round 1: the
  inner goal, which sits at B.y and near the midline, failed to plan in 6/8 scenes with B.y > -0.05 and 0/19 below;
  x, hence p, is untouched; A now starts in front of B in 14% of scenes instead of 50%). Clutter is kept off a
  rectangle covering A, B, both goals and the carry corridor between them.
- A is never 086_woodenblock: its assets have no contact points, so the base expert cannot grasp it (B still can be).
- p(right of B) = sigmoid((A.x - B.x) / 0.085): the side nearer A's start is likelier. Over the spawn zone p spans
  0.20-0.80 (10-90%: 0.28-0.72, mean 0.50), so both modes stay common.
- Shared prefix: the base grasp, then a 0.15 m lift along the gripper axis (base 0.1): the far-side carry passes
  B (up to 0.15 m tall) diagonally at a different y, so it is carried higher. The branch shows at the carry.
- Place: pre-place 0.15 m back along the grasp axis (base 0.1, approach from above for the near-vertical grasps),
  release 0.02 m above the goal as in the base, constrain="free" (A keeps its grasped yaw; base "auto" turns the
  wrist to a canonical yaw, which the check never tests; handover_block_or_direct's direct place only planned with
  "free").
- Cost gap: the far side is the longer carry (mean 0.23 vs 0.16 m from A's start to the goal).
- Success: the base's tolerances on either side of B: 0.08 < |AB|_xy < 0.2, |A.y - B.y| < 0.05, both grippers open
  (the x-order term of each base check selects the side, so accepting both drops it).
"""
import glob
import os

import numpy as np

from ._base_task import Base_Task
from .utils import *
from ._GLOBAL_CONFIGS import *
from ._bimodal import BimodalMixin, sigmoid


class place_a2b_either(BimodalMixin, Base_Task):

    BRANCHES = ("left", "right")  # side of B where A is placed
    OFFSET = 0.13  # base task's goal offset from B in x
    A_ABS_X = (0.02, 0.22)  # |A.x|; the sign is A's side, hence the grasping arm
    B_ABS_X = (0.10, 0.14)  # |B.x| on A's side: B.x -+ OFFSET both inside that arm's reach
    A_Y = (-0.2, 0.0)  # base
    B_Y = (-0.2, -0.06)  # base [-0.2, 0]: the inner goal (at B.y) behind -0.05 was unplannable (round 1)
    TAU = 0.085  # metres; logistic scale of p(right) in A.x - B.x
    LIFT = 0.15  # base 0.1
    PLACE_PRE_DIS = 0.15  # base 0.1 (place_actor default)
    OBJECTS = [
        "047_mouse",
        "048_stapler",
        "050_bell",
        "057_toycar",
        "073_rubikscube",
        "075_bread",
        "077_phone",
        "081_playingcards",
        "086_woodenblock",
        "112_tea-box",
        "113_coffee-box",
        "107_soap",
    ]
    NO_GRASP = ("086_woodenblock",)  # no contact points in any model: never A

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):

        def get_available_model_ids(modelname):
            asset_path = os.path.join("assets/objects", modelname)
            json_files = sorted(glob.glob(os.path.join(asset_path, "model_data*.json")))  # sorted: same draw on any filesystem
            available_ids = []
            for file in json_files:
                base = os.path.basename(file)
                try:
                    available_ids.append(int(base.replace("model_data", "").replace(".json", "")))
                except ValueError:
                    continue
            return available_ids

        def sample_pose(abs_x, ylim, side):
            lo, hi = abs_x
            return rand_pose(
                xlim=[lo, hi] if side > 0 else [-hi, -lo],
                ylim=list(ylim),
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
            )

        side = 1 if np.random.rand() < 0.5 else -1  # A's side (base: uniform x, so a fair side)
        for _ in range(1000):
            rand_pos = sample_pose(self.A_ABS_X, self.A_Y, side)
            target_rand_pose = sample_pose(self.B_ABS_X, self.B_Y, side)
            if abs(target_rand_pose.p[1] - rand_pos.p[1]) >= 0.1:  # base rule; implies |AB| >= 0.1
                break
        else:
            raise RuntimeError("no A/B placement met the spacing rule in 1000 draws")
        self.arm_tag = ArmTag("right" if side > 0 else "left")

        a_names = [m for m in self.OBJECTS if m not in self.NO_GRASP]
        self.selected_modelname_A = np.random.choice(a_names)
        available_model_ids = get_available_model_ids(self.selected_modelname_A)
        if not available_model_ids:
            raise ValueError(f"No available model_data.json files found for {self.selected_modelname_A}")
        self.selected_model_id_A = np.random.choice(available_model_ids)
        self.object = create_actor(
            scene=self,
            pose=rand_pos,
            modelname=self.selected_modelname_A,
            convex=True,
            model_id=self.selected_model_id_A,
        )

        self.selected_modelname_B = np.random.choice(self.OBJECTS)
        while self.selected_modelname_B == self.selected_modelname_A:
            self.selected_modelname_B = np.random.choice(self.OBJECTS)
        available_model_ids = get_available_model_ids(self.selected_modelname_B)
        if not available_model_ids:
            raise ValueError(f"No available model_data.json files found for {self.selected_modelname_B}")
        self.selected_model_id_B = np.random.choice(available_model_ids)
        self.target_object = create_actor(
            scene=self,
            pose=target_rand_pose,
            modelname=self.selected_modelname_B,
            convex=True,
            model_id=self.selected_model_id_B,
        )
        self.object.set_mass(0.05)
        self.target_object.set_mass(0.05)
        self.add_prohibit_area(self.object, padding=0.05)
        self.add_prohibit_area(self.target_object, padding=0.1)
        # clutter off both goals and the carry corridor (A's start to either goal), whichever branch is drawn
        ax, ay = rand_pos.p[0], rand_pos.p[1]
        bx, by = target_rand_pose.p[0], target_rand_pose.p[1]
        pad = 0.07
        self.prohibited_area.append([
            min(ax, bx - self.OFFSET) - pad,
            min(ay, by) - pad,
            max(ax, bx + self.OFFSET) + pad,
            max(ay, by) + pad,
        ])

    def play_once(self):
        a_xy = np.array(self.object.get_pose().p[:2], dtype=float)
        b_xy = np.array(self.target_object.get_pose().p[:2], dtype=float)
        dx = float(a_xy[0] - b_xy[0])
        p_right = sigmoid(dx / self.TAU)
        goals_xy = {side: b_xy + np.array([sign * self.OFFSET, 0.0]) for side, sign in (("left", -1), ("right", 1))}
        branch = self.draw_branch(
            {"left": 1.0 - p_right, "right": p_right},
            scene={
                "a_xy": a_xy,
                "b_xy": b_xy,
                "dx": dx,
                "arm": str(self.arm_tag),
                # carry length from A's start to each goal: the per-scene cost of each branch
                "d_left": float(np.linalg.norm(goals_xy["left"] - a_xy)),
                "d_right": float(np.linalg.norm(goals_xy["right"] - a_xy)),
                "model_A": f"{self.selected_modelname_A}/base{self.selected_model_id_A}",
                "model_B": f"{self.selected_modelname_B}/base{self.selected_model_id_B}",
            },
        )
        arm_tag = self.arm_tag

        # shared prefix: the base grasp, a higher lift
        self.move(self.grasp_actor(self.object, arm_tag=arm_tag, pre_grasp_dis=0.1))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=self.LIFT, move_axis="arm"))

        # branch: the drawn side of B (B's pose read now, as in the base)
        target_pose = self.target_object.get_pose().p.tolist()
        target_pose[0] += -self.OFFSET if branch == "left" else self.OFFSET
        self.move(
            self.place_actor(
                self.object,
                arm_tag=arm_tag,
                target_pose=target_pose,
                pre_dis=self.PLACE_PRE_DIS,
                dis=0.02,
                constrain="free",
            ))

        # no arm placeholder and no side: the instruction names neither
        self.info["info"] = {
            "{A}": f"{self.selected_modelname_A}/base{self.selected_model_id_A}",
            "{B}": f"{self.selected_modelname_B}/base{self.selected_model_id_B}",
        }
        return self.info

    def _placement(self):
        object_pose = self.object.get_pose().p
        target_pos = self.target_object.get_pose().p
        distance = float(np.sqrt(np.sum((object_pose[:2] - target_pos[:2])**2)))
        dy = float(object_pose[1] - target_pos[1])
        band = 0.08 < distance < 0.2 and abs(dy) < 0.05  # base tolerances
        side = None
        if band:
            side = "left" if object_pose[0] < target_pos[0] else "right" if object_pose[0] > target_pos[0] else None
        return {"distance": distance, "dx": float(object_pose[0] - target_pos[0]), "dy": dy, "side": side}

    def success_detail(self):
        d = self._placement()
        d.update({
            "a_z": float(self.object.get_pose().p[2]),
            "left_open": bool(self.robot.is_left_gripper_open()),
            "right_open": bool(self.robot.is_right_gripper_open()),
        })
        return d

    def check_success(self):
        return bool(self._placement()["side"] is not None and self.robot.is_left_gripper_open()
                    and self.robot.is_right_gripper_open())
