"""place_empty_cup with the grasp side of the cup drawn by a fair coin.

Bimodal variant #3 (faster-wams/notes/robotwin-bimodal-tasks.md §1.1): flat p, no cost gap. The cup asset has two
contact groups on opposite sides (points [0, 1] and [2, 3]); the base task takes one side per arm. Here the arm
follows the base rule (the cup's side of the table) and the grasp side is the coin; the cup is rotationally
symmetric, so the two modes are mirror images.
"""
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin
import sapien


class place_empty_cup_sides(BimodalMixin, Base_Task):

    BRANCHES = ("side_a", "side_b")
    CONTACT_GROUPS = {"side_a": [0, 1], "side_b": [2, 3]}

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        tag = np.random.randint(0, 2)
        cup_xlim = [[0.15, 0.3], [-0.3, -0.15]]
        # Coaster x on the working arm's side of the midline (round 10; base task: up to 5 cm across it, [-0.05, 0.1]
        # for the right arm, [-0.1, 0.05] for the left). Probe r9 (26 stable scenes): all six failures are the
        # far-side grasp with the coaster across the midline, 6 of 15 such scenes against 0 of 11 with the coaster on
        # the arm's side: three places unplannable in every re-run (reach), three cups knocked ~9 cm off in some
        # re-runs. A "free" place (no yaw alignment) changed neither (scratch A/B, 8 scenes x 2 runs each).
        coaster_lim = [[0.0, 0.1], [-0.1, 0.0]]
        self.cup = rand_create_actor(
            self,
            xlim=cup_xlim[tag],
            ylim=[-0.2, 0.05],
            modelname="021_cup",
            rotate_rand=False,
            qpos=[0.5, 0.5, 0.5, 0.5],
            convex=True,
            model_id=0,
        )
        cup_pose = self.cup.get_pose().p
        # Coaster y capped at -0.08 (base task: up to 0.05). P0 probe 28820423: with the far-side grasp (side_a for
        # the left arm, side_b for the right) the place onto the coaster failed in every scene with the coaster at
        # y > -0.08 (the gripper sits beyond the cup, out of reach); 0 of 15 stable scenes with y <= -0.08 failed
        # on either side.
        coaster_ylim = [-0.2, -0.08]
        coaster_pose = rand_pose(
            xlim=coaster_lim[tag],
            ylim=coaster_ylim,
            rotate_rand=False,
            qpos=[0.5, 0.5, 0.5, 0.5],
        )
        while np.sum(pow(cup_pose[:2] - coaster_pose.p[:2], 2)) < 0.01:
            coaster_pose = rand_pose(
                xlim=coaster_lim[tag],
                ylim=coaster_ylim,
                rotate_rand=False,
                qpos=[0.5, 0.5, 0.5, 0.5],
            )
        self.coaster = create_actor(
            self,
            pose=coaster_pose,
            modelname="019_coaster",
            convex=True,
            model_id=0,
            is_static=True,
        )
        self.add_prohibit_area(self.cup, padding=0.05)
        self.add_prohibit_area(self.coaster, padding=0.05)
        self.delay(2)

    def play_once(self):
        cup_pose = self.cup.get_pose().p
        arm_tag = ArmTag("right" if cup_pose[0] > 0 else "left")
        branch = self.draw_branch(
            {"side_a": 0.5, "side_b": 0.5},
            scene={
                "cup_xy": cup_pose[:2],
                "coaster_xy": self.coaster.get_pose().p[:2],
                "arm": str(arm_tag),
            },
        )
        self.move(self.close_gripper(arm_tag, pos=0.6))
        # Each side has two contact points (same spot, frames 180 degrees apart about the cup's vertical axis); the
        # expert's scorer picks one by orientation alone; use the first point of the drawn side that plans. Probe
        # 28820423 showed this was not the failing step (the grasp succeeded; the place failed, see load_actors):
        # it changed no outcome there and is kept only as a guard.
        contact = self.first_plannable_contact(self.cup, arm_tag, self.CONTACT_GROUPS[branch], pre_dis=0.1)
        self.move(
            self.grasp_actor(
                self.cup,
                arm_tag,
                pre_grasp_dis=0.1,
                contact_point_id=contact,
            ))
        self.move(self.move_by_displacement(arm_tag, z=0.08, move_axis="arm"))
        target_pose = self.coaster.get_functional_point(0)
        self.move(self.place_actor(
            self.cup,
            arm_tag,
            target_pose=target_pose,
            functional_point_id=0,
            pre_dis=0.05,
        ))
        self.move(self.move_by_displacement(arm_tag, z=0.05, move_axis="arm"))
        self.info["info"] = {"{A}": "021_cup/base0", "{B}": "019_coaster/base0"}
        return self.info

    def success_detail(self):
        cup = self.cup.get_functional_point(0, "pose").p
        coaster = self.coaster.get_functional_point(0, "pose").p
        return {"err_xy": (cup[:2] - coaster[:2]).tolist(), "err_z": float(cup[2] - coaster[2]),
                "left_open": bool(self.is_left_gripper_open()), "right_open": bool(self.is_right_gripper_open())}

    def check_success(self):
        eps = 0.035
        cup_pose = self.cup.get_functional_point(0, "pose").p
        coaster_pose = self.coaster.get_functional_point(0, "pose").p
        return (np.sum(pow(cup_pose[:2] - coaster_pose[:2], 2)) < eps**2 and abs(cup_pose[2] - coaster_pose[2]) < 0.015
                and self.is_left_gripper_open() and self.is_right_gripper_open())
