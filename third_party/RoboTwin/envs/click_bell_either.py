"""click_bell with the bell within 8 cm of the midline and the pressing arm drawn by a fair coin.

Bimodal variant #1 (faster-wams/notes/robotwin-bimodal-tasks.md §1.1): flat p, no cost gap. The base task puts
the bell at |x| >= 0.05 and presses with the arm on the bell's side, so the arm is a function of the image; here
either arm may press and success accepts either gripper.
"""
from copy import deepcopy
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin
import sapien
import math


class click_bell_either(BimodalMixin, Base_Task):

    BRANCHES = ("left", "right")
    X_HALF_RANGE = 0.08

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-self.X_HALF_RANGE, self.X_HALF_RANGE],
            ylim=[-0.2, 0.0],
            qpos=[0.5, 0.5, 0.5, 0.5],
        )
        self.bell_id = np.random.choice([0, 1], 1)[0]
        self.bell = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="050_bell",
            convex=True,
            model_id=self.bell_id,
            is_static=True,
        )
        self.add_prohibit_area(self.bell, padding=0.07)
        # success is branch-agnostic: either gripper may press the bell
        self.check_arm_function = lambda: self.is_left_gripper_close() or self.is_right_gripper_close()

    def play_once(self):
        bell_xy = self.bell.get_pose().p[:2]
        arm_tag = ArmTag(
            self.draw_branch(
                {"left": 0.5, "right": 0.5},
                scene={"bell_x": bell_xy[0], "bell_y": bell_xy[1], "bell_id": int(self.bell_id)},
            ))
        self.move(self.grasp_actor(
            self.bell,
            arm_tag=arm_tag,
            pre_grasp_dis=0.1,
            grasp_dis=0.1,
            contact_point_id=0,  # the bell's top center
        ))
        self.move(self.move_by_displacement(arm_tag, z=-0.045))
        self.check_success()
        self.move(self.move_by_displacement(arm_tag, z=0.045))
        self.check_success()
        # no arm placeholder on purpose: the instruction must not name the arm
        self.info["info"] = {"{A}": f"050_bell/base{self.bell_id}"}
        return self.info

    def check_success(self):
        if self.stage_success_tag:
            return True
        if not self.check_arm_function():
            return False
        bell_pose = self.bell.get_contact_point(0)[:3]
        positions = self.get_gripper_actor_contact_position("050_bell")
        eps = [0.025, 0.025]
        for position in positions:
            if (np.all(np.abs(position[:2] - bell_pose[:2]) < eps) and abs(position[2] - bell_pose[2]) < 0.03):
                self.stage_success_tag = True
                return True
        return False
