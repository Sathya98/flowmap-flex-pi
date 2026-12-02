"""place_burger_fries where the arm that places first is drawn by a fair coin.

Bimodal variant (faster-wams/notes/robotwin-bimodal-tasks.md, "which arm places first"): flat p = 0.5, no cost gap
by design (the two orders are mirror sequences with the same motions). Both arms grasp their object and lift
together, exactly as the base task; the branch is after the lift. "left_first" is the base sequence: the left arm
puts the hamburger on the tray's left slot (functional point 0) and lifts, then the right arm puts the fries on the
right slot (functional point 1) while the left arm returns to its origin, then the right arm lifts. "right_first" is
its mirror: the right arm places and lifts while the left keeps holding, then the left places while the right
returns to its origin, then the left lifts. The slots, objects, spawn zones and place motions are the base task's;
only the order differs. The slots are 0.15 m apart in x and both places come from above (pre_dis_axis "fp"), so
neither order passes over the placed object. The base success check is a pure end-state check (each object within
0.08 m of its slot, both grippers open), so it accepts both orders unchanged.
"""
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin
import sapien
import math
from ._GLOBAL_CONFIGS import *
from copy import deepcopy


class place_burger_fries_anyorder(BimodalMixin, Base_Task):

    BRANCHES = ("left_first", "right_first")

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos_1 = rand_pose(
            xlim=[-0.0, 0.0],
            ylim=[-0.15, -0.1],
            qpos=[0.706527, 0.706483, -0.0291356, -0.0291767],
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
        )
        self.tray_id = np.random.choice([0, 1, 2, 3], 1)[0]
        self.tray = create_actor(
            scene=self,
            pose=rand_pos_1,
            modelname="008_tray",
            convex=True,
            model_id=self.tray_id,
            scale=(2.0, 2.0, 2.0),
            is_static=True,
        )
        self.tray.set_mass(0.05)

        rand_pos_2 = rand_pose(
            xlim=[-0.3, -0.25],
            ylim=[-0.15, -0.07],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
        )
        self.object1_id = np.random.choice([0, 1, 2, 3, 4, 5], 1)[0]
        self.hamburg = create_actor(
            scene=self,
            pose=rand_pos_2,
            modelname="006_hamburg",
            convex=True,
            model_id=self.object1_id,
        )
        self.hamburg.set_mass(0.05)

        rand_pos_3 = rand_pose(
            xlim=[0.2, 0.3],
            ylim=[-0.15, -0.07],
            qpos=[1.0, 0.0, 0.0, 0.0],
            rotate_rand=True,
            rotate_lim=[0, 0, 0],
        )
        self.object2_id = np.random.choice([0, 1], 1)[0]
        self.frenchfries = create_actor(
            scene=self,
            pose=rand_pos_3,
            modelname="005_french-fries",
            convex=True,
            model_id=self.object2_id,
        )
        self.frenchfries.set_mass(0.05)

        self.add_prohibit_area(self.tray, padding=0.1)
        self.add_prohibit_area(self.hamburg, padding=0.05)
        self.add_prohibit_area(self.frenchfries, padding=0.05)

    def play_once(self):
        branch = self.draw_branch(
            {"left_first": 0.5, "right_first": 0.5},
            scene={
                "hamburg_xy": self.hamburg.get_pose().p[:2],
                "fries_xy": self.frenchfries.get_pose().p[:2],
                "tray_xy": self.tray.get_pose().p[:2],
                "tray_id": int(self.tray_id),
                "hamburg_id": int(self.object1_id),
                "fries_id": int(self.object2_id),
            },
        )
        arm_tag_left = ArmTag("left")
        arm_tag_right = ArmTag("right")

        # Shared prefix, the base task's: dual grasp of hamburg and french fries, then lift both
        self.move(
            self.grasp_actor(self.hamburg, arm_tag=arm_tag_left, pre_grasp_dis=0.1),
            self.grasp_actor(self.frenchfries, arm_tag=arm_tag_right, pre_grasp_dis=0.1),
        )
        self.move(
            self.move_by_displacement(arm_tag=arm_tag_left, z=0.1),
            self.move_by_displacement(arm_tag=arm_tag_right, z=0.1),
        )

        # Branch point. Object and slot per arm as in the base task: left = hamburg -> tray point 0,
        # right = fries -> tray point 1; only the order of the two places is drawn.
        obj = {"left": self.hamburg, "right": self.frenchfries}
        slot = {"left": self.tray.get_functional_point(0), "right": self.tray.get_functional_point(1)}
        first = arm_tag_left if branch == "left_first" else arm_tag_right
        second = first.opposite

        def place(arm_tag):
            return self.place_actor(obj[str(arm_tag)],
                                    arm_tag=arm_tag,
                                    target_pose=slot[str(arm_tag)],
                                    functional_point_id=0,
                                    constrain="free",
                                    pre_dis=0.1,
                                    pre_dis_axis="fp")

        # First arm places and lifts; the other keeps holding its object at the lift pose
        self.move(place(first))
        self.move(self.move_by_displacement(arm_tag=first, z=0.08))
        # Second arm places while the first returns to its origin (the base task's overlap), then lifts
        self.move(place(second), self.back_to_origin(arm_tag=first))
        self.move(self.move_by_displacement(arm_tag=second, z=0.08))

        # no arm placeholder and no order: the instruction names the objects and the tray only
        self.info["info"] = {
            "{A}": f"006_hamburg/base{self.object1_id}",
            "{B}": f"008_tray/base{self.tray_id}",
            "{C}": f"005_french-fries/base{self.object2_id}",
        }
        return self.info

    def success_detail(self):
        tray0 = self.tray.get_functional_point(0, "pose").p
        tray1 = self.tray.get_functional_point(1, "pose").p
        ham = self.hamburg.get_functional_point(0, "pose").p
        fries = self.frenchfries.get_functional_point(0, "pose").p
        return {"hamburg_dist_xy": float(np.linalg.norm(tray0[:2] - ham[:2])),
                "fries_dist_xy": float(np.linalg.norm(tray1[:2] - fries[:2])),
                "hamburg_dz": float(ham[2] - tray0[2]), "fries_dz": float(fries[2] - tray1[2]),
                "threshold": 0.08,
                "left_open": bool(self.is_left_gripper_open()), "right_open": bool(self.is_right_gripper_open())}

    def check_success(self):
        dis1 = np.linalg.norm(
            self.tray.get_functional_point(0, "pose").p[0:2] - self.hamburg.get_functional_point(0, "pose").p[0:2])
        dis2 = np.linalg.norm(
            self.tray.get_functional_point(1, "pose").p[0:2] - self.frenchfries.get_functional_point(0, "pose").p[0:2])
        threshold = 0.08
        return dis1 < threshold and dis2 < threshold and self.is_left_gripper_open() and self.is_right_gripper_open()
