"""handover_block where the left arm either hands the block over or places it directly; drawn per scene.

Bimodal variant #4 (faster-wams/notes/robotwin-bimodal-tasks.md §1.1): scene-dependent p, large cost gap.
p(direct) = sigmoid((0.07 - x_target) / 0.03): direct when the target pad is near the midline, handover when it is
far to the right. Both branches share the grasp and the lift; they split after the lift, so given the same history
the future is bimodal. Success accepts both branches (block on the pad, both grippers open).
"""
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin, sigmoid
import sapien
import math
from ._GLOBAL_CONFIGS import *


class handover_block_or_direct(BimodalMixin, Base_Task):

    BRANCHES = ("direct", "handover")
    X_TARGET_MID = 0.07  # target x at which p(direct) = 0.5
    TAU = 0.03

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        # Box y capped at 0.22 (base task: 0.25). P0 probe 28820423: the shared left-arm grasp, before the branch
        # point, failed for both branches in 3/3 stable scenes with the box at y > 0.22 and in none below.
        rand_pos = rand_pose(
            xlim=[-0.20, -0.05],
            ylim=[0, 0.22],
            zlim=[0.842],
            qpos=[0.981, 0, 0, 0.195],
            rotate_rand=True,
            rotate_lim=[0, 0, 0.2],
        )
        self.box = create_box(
            scene=self,
            pose=rand_pos,
            half_size=(0.03, 0.03, 0.1),
            color=(1, 0, 0),
            name="box",
            boxtype="long",
        )
        rand_pos = rand_pose(
            xlim=[0.0, 0.12],
            ylim=[0.15, 0.2],
        )
        self.target_box = create_box(
            scene=self,
            pose=rand_pos,
            half_size=(0.05, 0.05, 0.005),
            color=(0, 0, 1),
            name="target_box",
            is_static=True,
        )
        self.add_prohibit_area(self.box, padding=0.1)
        self.add_prohibit_area(self.target_box, padding=0.1)
        self.block_middle_pose = [0, 0.0, 0.9, 0, 1, 0, 0]

    def play_once(self):
        box_xy = self.box.get_pose().p[:2]
        target_xy = self.target_box.get_pose().p[:2]
        p_direct = sigmoid((self.X_TARGET_MID - target_xy[0]) / self.TAU)
        branch = self.draw_branch(
            {"direct": p_direct, "handover": 1.0 - p_direct},
            scene={"box_xy": box_xy, "target_xy": target_xy, "x_target": target_xy[0]},
        )
        grasp_arm_tag = ArmTag("left")
        place_arm_tag = grasp_arm_tag.opposite
        target_pose = self.target_box.get_functional_point(1, "pose")
        # shared prefix: grasp with the left arm and lift
        self.move(
            self.grasp_actor(
                self.box,
                arm_tag=grasp_arm_tag,
                pre_grasp_dis=0.07,
                grasp_dis=0.0,
                contact_point_id=[0, 1, 2, 3],
            ))
        self.move(self.move_by_displacement(grasp_arm_tag, z=0.1))
        if branch == "direct":
            # "free" keeps the block's yaw as grasped (z axis to the pad's): P0 probe 28816147 showed "align"
            # (yaw to the pad's x axis, as the right arm does after the handover) unplannable for the left arm in
            # 87% of scenes; the success check is positional, so the constraint was never needed.
            self.move(
                self.place_actor(
                    self.box,
                    target_pose=target_pose,
                    arm_tag=grasp_arm_tag,
                    functional_point_id=0,
                    pre_dis=0.05,
                    dis=0.,
                    constrain="free",
                    pre_dis_axis="fp",
                ))
            self.move(self.move_by_displacement(grasp_arm_tag, z=0.1, move_axis="arm"))
            self.move(self.back_to_origin(grasp_arm_tag))
        else:
            self.move(
                self.place_actor(
                    self.box,
                    target_pose=self.block_middle_pose,
                    arm_tag=grasp_arm_tag,
                    functional_point_id=0,
                    pre_dis=0,
                    dis=0,
                    is_open=False,
                    constrain="free",
                ))
            self.move(
                self.grasp_actor(
                    self.box,
                    arm_tag=place_arm_tag,
                    pre_grasp_dis=0.07,
                    grasp_dis=0.0,
                    contact_point_id=[4, 5, 6, 7],
                ))
            self.move(self.open_gripper(grasp_arm_tag))
            self.move(self.move_by_displacement(grasp_arm_tag, z=0.1, move_axis="arm"))
            self.move(
                self.back_to_origin(grasp_arm_tag),
                self.place_actor(
                    self.box,
                    target_pose=target_pose,
                    arm_tag=place_arm_tag,
                    functional_point_id=0,
                    pre_dis=0.05,
                    dis=0.,
                    constrain="align",
                    pre_dis_axis="fp",
                ),
            )
        self.info["info"] = {}
        return self.info

    def success_detail(self):
        box_pos = self.box.get_functional_point(0, "pose").p
        target = self.target_box.get_functional_point(1, "pose").p
        return {"err_xy": (box_pos[:2] - target[:2]).tolist(), "err_z": float(box_pos[2] - target[2]),
                "left_open": bool(self.is_left_gripper_open()), "right_open": bool(self.is_right_gripper_open())}

    def check_success(self):
        box_pos = self.box.get_functional_point(0, "pose").p
        target_pose = self.target_box.get_functional_point(1, "pose").p
        eps = [0.03, 0.03]
        return (np.all(np.abs(box_pos[:2] - target_pose[:2]) < eps) and abs(box_pos[2] - target_pose[2]) < 0.01
                and self.is_left_gripper_open() and self.is_right_gripper_open())
