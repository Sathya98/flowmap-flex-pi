"""place_cans_plasticbox where the arm that places first is drawn by a fair coin.

Bimodal variant (faster-wams/notes/robotwin-bimodal-tasks.md, "which arm places first"): flat p = 0.5, no cost gap
by design (the two orders are mirror sequences with the same motions). Both arms grasp their can and lift 0.2 m
together, exactly as the base task; the branch is after the lift. "left_first" is the base sequence: the left arm
puts its can in the box slot nearer the robot (functional point 1) and lifts, then the right arm puts its can in the
far slot (functional point 0) while the left returns to its origin, then the right lifts and returns. "right_first"
is its mirror: the right arm fills the far slot first while the left keeps holding at the lift pose, then the left
fills the near slot while the right returns, then the left lifts and returns. Slots, spawn zones and place motions
are the base task's (top-down grasps, so both places come from above). The two slots are only ~0.065 m apart in y,
so in either order the second can goes down next to the first, as in the base. The base success check is a pure
end-state check (each can within 0.04 m of either slot, both grippers open), so it accepts both orders unchanged.
The slot pose is read right before each place, as in the base, because the box is not static and the first can may
nudge it.
"""
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin
import sapien
import math
from ._GLOBAL_CONFIGS import *
from copy import deepcopy


class place_cans_plasticbox_anyorder(BimodalMixin, Base_Task):

    BRANCHES = ("left_first", "right_first")

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos_1 = rand_pose(
            xlim=[-0.0, 0.0],
            ylim=[-0.15, -0.1],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
        )

        self.plasticbox_id = np.random.choice([3, 5], 1)[0]

        self.plasticbox = create_actor(
            scene=self,
            pose=rand_pos_1,
            modelname="062_plasticbox",
            convex=True,
            model_id=self.plasticbox_id,
        )
        self.plasticbox.set_mass(0.05)

        rand_pos_2 = rand_pose(
            xlim=[-0.25, -0.15],
            ylim=[-0.15, -0.07],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
        )

        self.object1_id = np.random.choice([0, 1, 2, 3, 5, 6], 1)[0]

        self.object1 = create_actor(
            scene=self,
            pose=rand_pos_2,
            modelname="071_can",
            convex=True,
            model_id=self.object1_id,
        )
        self.object1.set_mass(0.05)

        rand_pos_3 = rand_pose(
            xlim=[0.15, 0.25],
            ylim=[-0.15, -0.07],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
        )

        self.object2_id = np.random.choice([0, 1, 2, 3, 5, 6], 1)[0]

        self.object2 = create_actor(
            scene=self,
            pose=rand_pos_3,
            modelname="071_can",
            convex=True,
            model_id=self.object2_id,
        )
        self.object2.set_mass(0.05)

        self.add_prohibit_area(self.plasticbox, padding=0.1)
        self.add_prohibit_area(self.object1, padding=0.05)
        self.add_prohibit_area(self.object2, padding=0.05)

    def play_once(self):
        branch = self.draw_branch(
            {"left_first": 0.5, "right_first": 0.5},
            scene={
                "can_left_xy": self.object1.get_pose().p[:2],
                "can_right_xy": self.object2.get_pose().p[:2],
                "box_xy": self.plasticbox.get_pose().p[:2],
                "box_id": int(self.plasticbox_id),
                "can_left_id": int(self.object1_id),
                "can_right_id": int(self.object2_id),
            },
        )
        arm_tag_left = ArmTag("left")
        arm_tag_right = ArmTag("right")

        # Shared prefix, the base task's: grasp both cans with dual arms, then lift both 0.2 m
        self.move(
            self.grasp_actor(self.object1, arm_tag=arm_tag_left, pre_grasp_dis=0.1),
            self.grasp_actor(self.object2, arm_tag=arm_tag_right, pre_grasp_dis=0.1),
        )
        self.move(
            self.move_by_displacement(arm_tag=arm_tag_left, z=0.2),
            self.move_by_displacement(arm_tag=arm_tag_right, z=0.2),
        )

        # Branch point. Can and slot per arm as in the base task: left can -> box point 1 (near slot),
        # right can -> box point 0 (far slot); only the order of the two places is drawn.
        obj = {"left": self.object1, "right": self.object2}
        slot_id = {"left": 1, "right": 0}
        first = arm_tag_left if branch == "left_first" else arm_tag_right
        second = first.opposite

        def place(arm_tag):
            return self.place_actor(
                obj[str(arm_tag)],
                arm_tag=arm_tag,
                target_pose=self.plasticbox.get_functional_point(slot_id[str(arm_tag)]),
                constrain="free",
                pre_dis=0.1,
            )

        # First arm places and lifts; the other keeps holding its can at the lift pose
        self.move(place(first))
        self.move(self.move_by_displacement(arm_tag=first, z=0.08))
        # First arm returns to its origin while the second places (the base task's overlap)
        self.move(self.back_to_origin(arm_tag=first), place(second))
        self.move(self.move_by_displacement(arm_tag=second, z=0.08))
        self.move(self.back_to_origin(arm_tag=second))

        # no arm placeholder and no order: the instruction names the two cans and the box only
        self.info["info"] = {
            "{A}": f"071_can/base{self.object1_id}",
            "{B}": f"062_plasticbox/base{self.plasticbox_id}",
            "{C}": f"071_can/base{self.object2_id}",
        }
        return self.info

    def success_detail(self):
        fp0 = np.array(self.plasticbox.get_functional_point(0)[0:2])
        fp1 = np.array(self.plasticbox.get_functional_point(1)[0:2])
        out = {"threshold": 0.04}
        for name, can in (("can_left", self.object1), ("can_right", self.object2)):
            p = can.get_pose().p
            d = [float(np.linalg.norm(p[0:2] - fp0)), float(np.linalg.norm(p[0:2] - fp1))]
            out[name + "_dist_slots"] = d  # [far slot (point 0), near slot (point 1)]
            out[name + "_dist"] = min(d)
            out[name + "_z"] = float(p[2])
        out["left_open"] = bool(self.is_left_gripper_open())
        out["right_open"] = bool(self.is_right_gripper_open())
        return out

    def check_success(self):
        plasticbox_functional_points_0 = self.plasticbox.get_functional_point(0)[0:2]
        plasticbox_functional_points_1 = self.plasticbox.get_functional_point(1)[0:2]
        dis1 = min(np.linalg.norm(self.object1.get_pose().p[0:2] - plasticbox_functional_points_0),
                   np.linalg.norm(self.object1.get_pose().p[0:2] - plasticbox_functional_points_1))
        dis2 = min(np.linalg.norm(self.object2.get_pose().p[0:2] - plasticbox_functional_points_0),
                   np.linalg.norm(self.object2.get_pose().p[0:2] - plasticbox_functional_points_1))
        threshold = 0.04
        return dis1 < threshold and dis2 < threshold and self.is_left_gripper_open() and self.is_right_gripper_open()
