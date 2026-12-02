"""blocks_ranking_size with the placement order drawn uniformly from the six permutations.

Bimodal variant (faster-wams/notes/robotwin-bimodal-tasks.md), the size twin of blocks_ranking_rgb_anyorder:
uniform p = 1/6, path-dependent cost. The goal (large block on the -x end, medium in the middle, small on the +x
end, in one row) is unchanged and order-free in time, so the base success check applies. Branch labels list the
blocks in placement order, l = large, m = medium, s = small: "sml" is the base order. Decision points at the first
block and again at the second: the modes reappear mid-episode. The coin is drawn once, at the top of play_once.

Changes vs base:
- the order comes from the coin;
- lift after the grasp 0.10 m (base 0.07). The base places the large block (0.060-0.066 m tall) last, so nothing
  is ever carried past it; in the other orders a block carried from the -x side to the middle or +x target can
  pass over it, and at a 0.07 lift its bottom clears the large block's top by 4-10 mm. Applied to every pick;
- target row: the row (y and the three x) is redrawn, base ranges, until every target is at least 0.08 m per axis
  from every block's spawn position. A spawned block can sit on or next to a target (Monte Carlo: some block within
  0.06 m per axis of the -x target in 4.6% of scenes, of the +x target in 3.9%, of the middle one never). The
  base places the small block first and the large one last, so only the +x target can still be occupied when its
  block arrives; the other orders can meet an occupied target at either end. The redraw shifts the row toward the
  robot (median y -0.163 instead of -0.15; 1.36 draws on average);
- arm rule (side of the block), place offsets and back_to_origin when the arm switches: as in the base;
- info["info"] names the three blocks and no arm.
"""
import itertools
from copy import deepcopy
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin
import sapien
import math
import numpy as np


class blocks_ranking_size_anyorder(BimodalMixin, Base_Task):

    BRANCHES = tuple("".join(p) for p in itertools.permutations("lms"))  # lms lsm mls msl slm sml
    LIFT = 0.10  # base 0.07
    TARGET_CLEARANCE = 0.08  # min per-axis distance between a spawn position and a target

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        color_lst = [(np.random.random(), np.random.random(), np.random.random()) for i in range(3)]
        halfsize_lst = [
            np.random.uniform(0.03, 0.033),
            np.random.uniform(0.024, 0.027),
            np.random.uniform(0.018, 0.021),
        ]
        while True:
            block_pose_lst = []
            for i in range(3):
                block_pose = rand_pose(
                    xlim=[-0.28, 0.28],
                    ylim=[-0.08, 0.05],
                    zlim=[0.741 + halfsize_lst[i]],
                    qpos=[1, 0, 0, 0],
                    ylim_prop=True,
                    rotate_rand=True,
                    rotate_lim=[0, 0, 0.75],
                )

                def check_block_pose(block_pose):
                    for j in range(len(block_pose_lst)):
                        if (np.sum(pow(block_pose.p[:2] - block_pose_lst[j].p[:2], 2)) < 0.01):
                            return False
                    return True

                while (abs(block_pose.p[0]) < 0.05 or np.sum(pow(block_pose.p[:2] - np.array([0, -0.1]), 2)) < 0.01
                       or not check_block_pose(block_pose)):
                    block_pose = rand_pose(
                        xlim=[-0.28, 0.28],
                        ylim=[-0.08, 0.05],
                        zlim=[0.741 + halfsize_lst[i]],
                        qpos=[1, 0, 0, 0],
                        ylim_prop=True,
                        rotate_rand=True,
                        rotate_lim=[0, 0, 0.75],
                    )
                block_pose_lst.append(deepcopy(block_pose))
            eps = [0.12, 0.03]
            block1_pose = block_pose_lst[0].p
            block2_pose = block_pose_lst[1].p
            block3_pose = block_pose_lst[2].p
            if (np.all(abs(block1_pose[:2] - block2_pose[:2]) < eps)
                    and np.all(abs(block2_pose[:2] - block3_pose[:2]) < eps) and block1_pose[0] < block2_pose[0]
                    and block2_pose[0] < block3_pose[0]):
                continue
            else:
                break

        def create_block(block_pose, size, color):
            half_size = (size, size, size)
            return create_box(
                scene=self,
                pose=block_pose,
                half_size=half_size,
                color=color,
                name="box",
            )

        self.block1 = create_block(block_pose_lst[0], halfsize_lst[0], color_lst[0])  # large
        self.block2 = create_block(block_pose_lst[1], halfsize_lst[1], color_lst[1])  # medium
        self.block3 = create_block(block_pose_lst[2], halfsize_lst[2], color_lst[2])  # small

        self.add_prohibit_area(self.block1, padding=0.1)
        self.add_prohibit_area(self.block2, padding=0.1)
        self.add_prohibit_area(self.block3, padding=0.1)
        self.prohibited_area.append([-0.27, -0.22, 0.27, -0.12])

        # Target row as in the base, redrawn until no block spawned on or next to a target (see the docstring).
        # y = -0.2 is always clear (spawn y >= -0.08), so this ends after a few draws.
        spawn_xy = np.array([p.p[:2] for p in block_pose_lst])
        for _ in range(100):
            y_pose = np.random.uniform(-0.2, -0.1)
            self.block1_target_pose = [np.random.uniform(-0.1, -0.09), y_pose, 0.74 + self.table_z_bias] + [0, 1, 0, 0]
            self.block2_target_pose = [np.random.uniform(0.01, 0.02), y_pose, 0.74 + self.table_z_bias] + [0, 1, 0, 0]
            self.block3_target_pose = [np.random.uniform(0.08, 0.09), y_pose, 0.74 + self.table_z_bias] + [0, 1, 0, 0]
            target_xy = np.array([t[:2] for t in (self.block1_target_pose, self.block2_target_pose,
                                                  self.block3_target_pose)])
            if not (np.max(np.abs(spawn_xy[:, None, :] - target_xy[None, :, :]), axis=-1)
                    < self.TARGET_CLEARANCE).any():
                break
        self.target_y = y_pose

    def play_once(self):
        blocks = {
            "l": (self.block1, self.block1_target_pose),
            "m": (self.block2, self.block2_target_pose),
            "s": (self.block3, self.block3_target_pose),
        }
        scene = {c: blk.get_pose().p[:2] for c, (blk, _) in blocks.items()}
        scene["target_y"] = self.target_y
        order = self.draw_branch({b: 1.0 / len(self.BRANCHES) for b in self.BRANCHES}, scene=scene)
        self.last_gripper = None
        for c in order:
            self.pick_and_place_block(*blocks[c])
        # no arm placeholders and no order: the instruction names the goal row only
        self.info["info"] = {"{A}": "large block", "{B}": "medium block", "{C}": "small block"}
        return self.info

    def pick_and_place_block(self, block, target_pose=None):
        block_pose = block.get_pose().p
        arm_tag = ArmTag("left" if block_pose[0] < 0 else "right")

        if self.last_gripper is not None and (self.last_gripper != arm_tag):
            self.move(
                self.grasp_actor(block, arm_tag=arm_tag, pre_grasp_dis=0.09),
                self.back_to_origin(arm_tag=arm_tag.opposite),
            )
        else:
            self.move(self.grasp_actor(block, arm_tag=arm_tag, pre_grasp_dis=0.09))

        self.move(self.move_by_displacement(arm_tag=arm_tag, z=self.LIFT))

        self.move(
            self.place_actor(
                block,
                target_pose=target_pose,
                arm_tag=arm_tag,
                functional_point_id=0,
                pre_dis=0.09,
                dis=0.02,
                constrain="align",
            ))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07, move_axis="arm"))

        self.last_gripper = arm_tag
        return str(arm_tag)

    def success_detail(self):
        p1, p2, p3 = (b.get_pose().p for b in (self.block1, self.block2, self.block3))
        return {
            "xy": {"l": [float(v) for v in p1[:2]], "m": [float(v) for v in p2[:2]], "s": [float(v) for v in p3[:2]]},
            "z_minus_table": [float(p[2] - (0.741 + self.table_z_bias)) for p in (p1, p2, p3)],
            "dxy_m_minus_l": [float(v) for v in (p2[:2] - p1[:2])],
            "dxy_s_minus_m": [float(v) for v in (p3[:2] - p2[:2])],
            "x_ordered": bool(p1[0] < p2[0] < p3[0]),
            "left_open": bool(self.is_left_gripper_open()),
            "right_open": bool(self.is_right_gripper_open()),
        }

    def check_success(self):
        block1_pose = self.block1.get_pose().p
        block2_pose = self.block2.get_pose().p
        block3_pose = self.block3.get_pose().p

        eps = [0.13, 0.03]

        return (np.all(abs(block1_pose[:2] - block2_pose[:2]) < eps)
                and np.all(abs(block2_pose[:2] - block3_pose[:2]) < eps) and block1_pose[0] < block2_pose[0]
                and block2_pose[0] < block3_pose[0] and self.is_left_gripper_open() and self.is_right_gripper_open())
