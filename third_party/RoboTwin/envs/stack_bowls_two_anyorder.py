"""stack_bowls_two with the bottom bowl drawn by a fair coin.

Bimodal variant (faster-wams/notes/robotwin-bimodal-tasks.md): flat p = 0.5 over two modes, no cost gap by design
(the two bowls are the same model, so either order builds the same stack). The base task sorts the bowls by y and
always moves the nearer one (smaller y, closer to the robot) to the target first, then the farther one onto it.
Branch labels list the bowls in placement order, n = nearer, f = farther: "nf" is the base order, "fn" puts the
farther bowl at the bottom. One decision point, at the first grasp (chunk 1).

Changes vs base:
- the order comes from the coin; the second bowl goes 0.05 m above the first bowl's actual pose, as in the base;
- spawn: every bowl at least 0.16 m (base 0.13) from the stack target (0, -0.1). The bowl rim radius is 0.068 m,
  so at 0.13 a standing bowl can touch the bowl being placed, rim against rim, at the gripped side. In the
  base order that standing bowl is the farther one; in "fn" it is the nearer one, which is close to the target
  about 3x as often (Monte Carlo: rim gap < 2 cm in 7.5% of base-zone scenes for "nf", 22.5% for "fn"; 0% for
  both at 0.16);
- spawn: every bowl at y <= 0.10 (base 0.15). The 0.1 m lift right after the grasp is out of reach beyond that, in
  both orders (probe r1: all 5 failing scenes had the far bowl at y 0.13-0.15, 0/20 passing above 0.128; pooled
  with stack_bowls_three_anyorder, every failed lift had the bowl at y > 0.105, none failed at y <= 0.104);
- arm rule (side of the bowl), grasp contact per arm, lift 0.1, place offsets and back_to_origin when the arm
  switches: as in the base;
- success: the base check sorts the bowls by height, so it is order-free and kept unchanged;
- info["info"] names both bowls ({A}, {B}, the same model) and no arm.
"""
from copy import deepcopy
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin
import sapien
import math
import numpy as np


class stack_bowls_two_anyorder(BimodalMixin, Base_Task):

    BRANCHES = ("nf", "fn")  # bowls in placement order (first = bottom); n = nearer the robot, f = farther
    TARGET_XY = (0.0, -0.1)
    TARGET_CLEARANCE = 0.16  # base 0.13; 2 x rim radius 0.068 + 0.024
    BOWL_Y_MAX = 0.10  # base 0.15; the lift after the grasp fails beyond ~0.105 (reach)

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        bowl_pose_lst = []
        for i in range(2):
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

            while (abs(bowl_pose.p[0]) < 0.09
                   or np.sum(pow(bowl_pose.p[:2] - np.array(self.TARGET_XY), 2)) < self.TARGET_CLEARANCE**2
                   or not check_bowl_pose(bowl_pose)):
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

        self.bowl1 = create_bowl(bowl_pose_lst[0])  # nearer (smaller y)
        self.bowl2 = create_bowl(bowl_pose_lst[1])  # farther

        self.add_prohibit_area(self.bowl1, padding=0.07)
        self.add_prohibit_area(self.bowl2, padding=0.07)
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
        self.move(self.move_by_displacement(arm_tag, z=0.1))
        self.move(
            self.place_actor(
                actor,
                target_pose=target_pose.tolist() + self.quat_of_target_pose,
                arm_tag=arm_tag,
                functional_point_id=0,
                pre_dis=0.09,
                dis=0,
                constrain="align",
            ))
        self.move(self.move_by_displacement(arm_tag, z=0.09))
        self.las_arm = arm_tag
        return arm_tag

    def play_once(self):
        bowls = {"n": self.bowl1, "f": self.bowl2}
        order = self.draw_branch(
            {b: 1.0 / len(self.BRANCHES) for b in self.BRANCHES},
            scene={c: bowl.get_pose().p[:2] for c, bowl in bowls.items()},
        )
        self.las_arm = None
        bottom, top = bowls[order[0]], bowls[order[1]]
        self.move_bowl(bottom, self.bowl1_target_pose)
        self.move_bowl(top, bottom.get_pose().p + [0, 0, 0.05])
        # both bowls are the same model; no arm placeholders and no order
        self.info["info"] = {"{A}": "002_bowl/base3", "{B}": "002_bowl/base3"}
        return self.info

    def success_detail(self):
        p = {"n": self.bowl1.get_pose().p, "f": self.bowl2.get_pose().p}
        lo, hi = sorted(p, key=lambda c: p[c][2])
        target_height = [0.74 + self.table_z_bias, 0.77 + self.table_z_bias]
        return {
            "stack_bottom_to_top": lo + hi,
            "matches_branch": bool(self.branch is not None and lo + hi == self.branch),
            "dxy": [float(v) for v in (p[hi][:2] - p[lo][:2])],
            "bottom_xy_minus_target": [float(p[lo][0] - self.TARGET_XY[0]), float(p[lo][1] - self.TARGET_XY[1])],
            "z_minus_target": [float(p[lo][2] - target_height[0]), float(p[hi][2] - target_height[1])],
            "left_open": bool(self.is_left_gripper_open()),
            "right_open": bool(self.is_right_gripper_open()),
        }

    def check_success(self):
        bowl1_pose = self.bowl1.get_pose().p
        bowl2_pose = self.bowl2.get_pose().p
        bowl1_pose, bowl2_pose = sorted([bowl1_pose, bowl2_pose], key=lambda x: x[2])
        target_height = [
            0.74 + self.table_z_bias,
            0.77 + self.table_z_bias,
        ]
        eps = 0.02
        eps2 = 0.04
        return (np.all(abs(bowl1_pose[:2] - bowl2_pose[:2]) < eps2)
                and np.all(np.array([bowl1_pose[2], bowl2_pose[2]]) - target_height < eps)
                and self.is_left_gripper_open() and self.is_right_gripper_open())
