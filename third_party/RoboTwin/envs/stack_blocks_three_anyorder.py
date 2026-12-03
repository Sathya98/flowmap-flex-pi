"""stack_blocks_three with the stacking order drawn uniformly from the six permutations, and any order accepted.

Bimodal variant (faster-wams/notes/robotwin-bimodal-tasks.md): uniform p = 1/6, path-dependent cost. The base
task stacks red, green, blue in that fixed order (red at the bottom) and its instructions name that order. Here the
goal is "one stack of the three blocks, any order": the expert stacks them in the order the coin draws (bottom
first), the success check accepts every permutation, and the instructions name no order. Branch labels list the
colours bottom to top: "rgb" is the base order. Decision points at the first block (which of three goes at the
bottom) and again after it is placed (which of two goes in the middle): the modes reappear mid-episode. The coin
is drawn once, at the top of play_once.

Changes vs base:
- the order comes from the coin; the first block goes to the base's stack target (0, -0.13), each next one onto
  the top face of the block placed before it (base rule);
- success: the base check with its tolerances (xy 0.025, z 0.05 +- 0.012 per level, both grippers open) applied to
  the blocks sorted by height, i.e. to whichever block is bottom, middle and top. Equivalent to "some permutation
  passes the base check": the z tolerance forces any passing permutation to be the height order;
- spawn: the base's rule per block, and the three are redrawn together until every block stands at least
  MIN_CARRY_CLEARANCE (0.07 m) off the straight path from each other block to the stack target (load_actors). The
  base always carries red first, so a block sitting on another's path only matters in some orders; with all six
  orders gated, every ordered pair does. The rule is symmetric in colour, so every order still sees the same
  spatial distribution of first, second and third block. ~38 % of base draws pass (Monte Carlo); a block's marginal
  x and y barely move (mean |x| 0.208 -> 0.211), but the inner block of the same-side pair now almost always stands
  behind (larger y than) the outer one, and three blocks on one side (0.4 % of base draws) no longer occur;
- arm rule, lift 0.07, place offsets and back_to_origin as in the base;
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


class stack_blocks_three_anyorder(BimodalMixin, Base_Task):

    BRANCHES = tuple("".join(p) for p in itertools.permutations("rgb"))  # bottom to top: rgb rbg grb gbr brg bgr
    STACK_XY = (0.0, -0.13)
    MIN_CARRY_CLEARANCE = 0.07  # metres; every block off every other block's straight path to STACK_XY (load_actors)

    @classmethod
    def carry_clearance(cls, spawn_xy):
        """Smallest xy distance between a block and the segment from another block to the stack target. Every
        ordered pair counts: three of the six orders carry the first block of a pair while the second stands."""
        xy = [np.asarray(p, dtype=float) for p in spawn_xy]
        stack = np.asarray(cls.STACK_XY, dtype=float)
        clearance = np.inf
        for i, carried in enumerate(xy):
            path = stack - carried
            for j, standing in enumerate(xy):
                if i != j:
                    t = float(np.clip(np.dot(standing - carried, path) / np.dot(path, path), 0.0, 1.0))
                    clearance = min(clearance, float(np.linalg.norm(standing - (carried + t * path))))
        return clearance

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def _draw_block_poses(self, block_half_size):
        """The base task's spawn rule for the three blocks, unchanged."""
        block_pose_lst = []
        for i in range(3):
            block_pose = rand_pose(
                xlim=[-0.28, 0.28],
                ylim=[-0.08, 0.05],
                zlim=[0.741 + block_half_size],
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

            while (abs(block_pose.p[0]) < 0.05 or np.sum(pow(block_pose.p[:2] - np.array([0, -0.1]), 2)) < 0.0225
                   or not check_block_pose(block_pose)):
                block_pose = rand_pose(
                    xlim=[-0.28, 0.28],
                    ylim=[-0.08, 0.05],
                    zlim=[0.741 + block_half_size],
                    qpos=[1, 0, 0, 0],
                    ylim_prop=True,
                    rotate_rand=True,
                    rotate_lim=[0, 0, 0.75],
                )
            block_pose_lst.append(deepcopy(block_pose))
        return block_pose_lst

    def load_actors(self):
        block_half_size = 0.025
        # Redraw all three until no block stands on another's carry path. Probe round 1 (29 stable scenes): 8 of the
        # 16 scenes with a clearance < 0.06 m failed some order, and each of their 9 failing runs carried the outer
        # block of a same-side pair past the standing inner one (cuRobo avoids only the table): the inner block ended
        # pushed 5-13 cm, raised 7 cm, or in a leaning stack. 1 of the 13 scenes above failed (a far-edge grasp).
        # 0.07 m ~ the distance at which two 5 cm cubes cannot touch at any yaw (2 x 0.035); largest failing: 0.057.
        for _ in range(1000):  # ~2.6 draws on average (Monte Carlo)
            block_pose_lst = self._draw_block_poses(block_half_size)
            if self.carry_clearance([p.p[:2] for p in block_pose_lst]) >= self.MIN_CARRY_CLEARANCE:
                break
        else:
            raise RuntimeError("no block placement met the carry clearance in 1000 draws")

        def create_block(block_pose, color):
            return create_box(
                scene=self,
                pose=block_pose,
                half_size=(block_half_size, block_half_size, block_half_size),
                color=color,
                name="box",
            )

        self.block1 = create_block(block_pose_lst[0], (1, 0, 0))  # red
        self.block2 = create_block(block_pose_lst[1], (0, 1, 0))  # green
        self.block3 = create_block(block_pose_lst[2], (0, 0, 1))  # blue
        self.add_prohibit_area(self.block1, padding=0.05)
        self.add_prohibit_area(self.block2, padding=0.05)
        self.add_prohibit_area(self.block3, padding=0.05)
        target_pose = [-0.04, -0.13, 0.04, -0.05]
        self.prohibited_area.append(target_pose)
        self.block1_target_pose = [0, -0.13, 0.75 + self.table_z_bias, 0, 1, 0, 0]

    def play_once(self):
        blocks = {"r": self.block1, "g": self.block2, "b": self.block3}
        order = self.draw_branch(
            {b: 1.0 / len(self.BRANCHES) for b in self.BRANCHES},
            scene={c: blk.get_pose().p[:2] for c, blk in blocks.items()},
        )
        self.last_gripper = None
        self.last_actor = None
        self.hold_trace = []  # diagnostics only: every block's position after each move (success_detail)
        for c in order:
            self.pick_and_place_block(blocks[c])
        # no arm placeholders and no order: the instruction names the three blocks and the stack only
        self.info["info"] = {"{A}": "red block", "{B}": "green block", "{C}": "blue block"}
        return self.info

    def pick_and_place_block(self, block: Actor):
        block_pose = block.get_pose().p
        arm_tag = ArmTag("left" if block_pose[0] < 0 else "right")

        if self.last_gripper is not None and (self.last_gripper != arm_tag):
            self.move(
                self.grasp_actor(block, arm_tag=arm_tag, pre_grasp_dis=0.09),
                self.back_to_origin(arm_tag=arm_tag.opposite),
            )
        else:
            self.move(self.grasp_actor(block, arm_tag=arm_tag, pre_grasp_dis=0.09))
        self._trace("grasp", arm_tag)

        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))
        self._trace("lift", arm_tag)

        if self.last_actor is None:
            target_pose = [0, -0.13, 0.75 + self.table_z_bias, 0, 1, 0, 0]
        else:
            target_pose = self.last_actor.get_functional_point(1)

        self.move(
            self.place_actor(
                block,
                target_pose=target_pose,
                arm_tag=arm_tag,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.,
                pre_dis_axis="fp",
            ))
        self._trace("place", arm_tag)
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))
        self._trace("retreat", arm_tag)

        self.last_gripper = arm_tag
        self.last_actor = block
        return str(arm_tag)

    def _trace(self, stage, arm_tag):
        """Diagnostics only (reads state, draws no random numbers): every block's position, the plan status and both
        gripper values after a move, to place the r2 place failures (pick_and_place_block:162) at a move."""
        self.hold_trace.append({
            "stage": stage,
            "arm": str(arm_tag),
            "plan_ok": bool(self.plan_success),
            "blocks": {c: [round(float(v), 4) for v in b.get_pose().p]
                       for c, b in (("r", self.block1), ("g", self.block2), ("b", self.block3))},
            "gripper": [round(float(self.robot.get_left_gripper_val()), 3),
                        round(float(self.robot.get_right_gripper_val()), 3)],
        })

    def _by_height(self):
        p = {"r": self.block1.get_pose().p, "g": self.block2.get_pose().p, "b": self.block3.get_pose().p}
        return p, sorted(p, key=lambda c: p[c][2])

    def success_detail(self):
        p, (lo, mid, hi) = self._by_height()

        def offset(upper, lower):  # base check residual: upper - (lower.xy, lower.z + 0.05)
            return [float(p[upper][0] - p[lower][0]), float(p[upper][1] - p[lower][1]),
                    float(p[upper][2] - p[lower][2] - 0.05)]

        return {
            "stack_bottom_to_top": lo + mid + hi,
            "matches_branch": bool(self.branch is not None and lo + mid + hi == self.branch),
            "mid_minus_bottom": offset(mid, lo),
            "top_minus_mid": offset(hi, mid),
            "bottom_xy_minus_target": [float(p[lo][0] - self.STACK_XY[0]), float(p[lo][1] - self.STACK_XY[1])],
            "left_open": bool(self.is_left_gripper_open()),
            "right_open": bool(self.is_right_gripper_open()),
            "trace": getattr(self, "hold_trace", []),
        }

    def check_success(self):
        # the base check on the blocks sorted by height: any colour order passes
        p, (lo, mid, hi) = self._by_height()
        bottom, middle, top = p[lo], p[mid], p[hi]
        eps = [0.025, 0.025, 0.012]
        return (np.all(abs(middle - np.array(bottom[:2].tolist() + [bottom[2] + 0.05])) < eps)
                and np.all(abs(top - np.array(middle[:2].tolist() + [middle[2] + 0.05])) < eps)
                and self.is_left_gripper_open() and self.is_right_gripper_open())
