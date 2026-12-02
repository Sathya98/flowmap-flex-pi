"""move_can_pot where the can goes either beside the pot or in front of it; drawn by a fair coin.

Bimodal variant #5 (faster-wams/notes/robotwin-bimodal-tasks.md §1.1): flat p, scene-dependent cost gap (path
length to each goal). The can starts on the left and the left arm carries it; the two goals are (pot.x - 0.18,
pot.y) and (pot.x, pot.y - 0.18), both inside the proven left-arm reach. Success accepts either goal.
"""
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin
import sapien
import math
from copy import deepcopy


class move_can_pot_sides(BimodalMixin, Base_Task):

    BRANCHES = ("beside", "front")
    OFFSET = 0.18

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.pot_id = np.random.randint(0, 7)
        self.pot = rand_create_sapien_urdf_obj(
            scene=self,
            modelname="060_kitchenpot",
            modelid=self.pot_id,
            xlim=[0.0, 0.0],
            ylim=[0.0, 0.0],
            rotate_rand=True,
            rotate_lim=[0, 0, np.pi / 8],
            qpos=[0, 0, 0, 1],
        )
        pot_pose = self.pot.get_pose()

        def sample_can_pose():
            return rand_pose(
                xlim=[-0.3, -0.2],
                ylim=[0.05, 0.15],
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, np.pi / 4, 0],
            )

        rand_pos = sample_can_pose()
        while ((pot_pose.p[0] - rand_pos.p[0])**2 + (pot_pose.p[1] - rand_pos.p[1])**2) < 0.09:
            rand_pos = sample_can_pose()
        id_list = [0, 2, 4, 5, 6]
        self.can_id = np.random.choice(id_list)
        self.can = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="105_sauce-can",
            convex=True,
            model_id=self.can_id,
        )
        self.arm_tag = ArmTag("left")
        self.add_prohibit_area(self.pot, padding=0.03)
        self.add_prohibit_area(self.can, padding=0.1)
        pot_x, pot_y = pot_pose.p[0], pot_pose.p[1]
        # keep clutter away from both goals
        self.prohibited_area.append([pot_x - 0.15 - self.OFFSET, pot_y - 0.1, pot_x, pot_y + 0.1])
        self.prohibited_area.append([pot_x - 0.1, pot_y - 0.1 - self.OFFSET, pot_x + 0.1, pot_y])
        self.orig_z = pot_pose.p[2]
        z = 0.741 + self.table_z_bias
        self.goal_poses = {
            "beside": sapien.Pose([pot_x - self.OFFSET, pot_y, z], pot_pose.q),
            "front": sapien.Pose([pot_x, pot_y - self.OFFSET, z], pot_pose.q),
        }

    def play_once(self):
        branch = self.draw_branch(
            {"beside": 0.5, "front": 0.5},
            scene={
                "can_xy": self.can.get_pose().p[:2],
                "pot_xy": self.pot.get_pose().p[:2],
                "pot_id": int(self.pot_id),
                "can_id": int(self.can_id),
            },
        )
        arm_tag = self.arm_tag
        # The base task's grasp, lift and place (P0 probe 28816147: "beside" 32/32 with exactly these motions).
        # Probe 28820423 tried a 0.2 m lift and a top-down approach (pre_dis_axis="fp") for both goals: the can tipped
        # over on release in both branches (beside 0.46, front 0.01), so that was reverted.
        self.move(self.grasp_actor(self.can, arm_tag=arm_tag, pre_grasp_dis=0.05))
        self.move(self.move_by_displacement(arm_tag, y=-0.1, z=0.1))
        goal = self.goal_poses[branch]
        if branch == "front":
            # Probe 28816147: "front" failed the success check in 38% of scenes (6/8 with pot model 5). The direct path
            # from the can's start (left of the pot, level with it) to the front goal cuts the pot's front-left
            # quadrant near the left handle. Come toward the robot to the goal's y first, then go sideways to the goal.
            dy = float(goal.p[1] - self.can.get_pose().p[1])
            self.move(self.move_by_displacement(arm_tag, y=dy))
        self.move(self.place_actor(
            self.can,
            target_pose=goal,
            arm_tag=arm_tag,
            pre_dis=0.05,
            dis=0.0,
        ))
        self.info["info"] = {
            "{A}": f"060_kitchenpot/base{self.pot_id}",
            "{B}": f"105_sauce-can/base{self.can_id}",
        }
        return self.info

    def success_detail(self):
        pot_pose = self.pot.get_pose().p
        can_pose = self.can.get_pose().p
        rpy = t3d.euler.quat2euler(self.can.get_pose().q)
        return {"dx": float(pot_pose[0] - can_pose[0]), "dy": float(pot_pose[1] - can_pose[1]),
                "rot_x_deg": float(rpy[0] * 180 / np.pi), "rot_y_deg": float(rpy[1] * 180 / np.pi),
                "can_z_minus_pot_z": float(can_pose[2] - self.orig_z),
                "left_open": bool(self.robot.is_left_gripper_open()),
                "right_open": bool(self.robot.is_right_gripper_open())}

    def check_success(self):
        pot_pose = self.pot.get_pose().p
        can_pose = self.can.get_pose().p
        can_pose_rpy = t3d.euler.quat2euler(self.can.get_pose().q)
        x_rotate = can_pose_rpy[0] * 180 / np.pi
        y_rotate = can_pose_rpy[1] * 180 / np.pi
        upright = abs(x_rotate - 90) < 15 and abs(y_rotate) < 15
        dx = pot_pose[0] - can_pose[0]  # > 0: can is to the left of the pot
        dy = pot_pose[1] - can_pose[1]  # > 0: can is in front of the pot (towards the robot)
        beside_ok = 0 < dx < 0.2 and abs(dy) < 0.035
        front_ok = 0 < dy < 0.2 and abs(dx) < 0.035
        return (bool(beside_ok or front_ok) and upright and can_pose[2] <= self.orig_z + 0.001
                and self.robot.is_left_gripper_open() and self.robot.is_right_gripper_open())
