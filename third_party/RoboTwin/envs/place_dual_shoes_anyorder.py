"""place_dual_shoes where the arm that places first is drawn by a fair coin.

Bimodal variant (faster-wams/notes/robotwin-bimodal-tasks.md, "which arm places first"): flat p = 0.5, no cost gap
by design (the two orders are mirror sequences with the same motions). Both arms grasp their shoe and lift 0.15 m
together, exactly as the base task; the branch is after the lift. The goal is the base task's: left shoe in the box
slot nearer the robot (functional point 0, y = -0.17), right shoe in the far slot (point 1, y = -0.09), both tips
to -x; the slots are side by side in y, ~0.084 m apart, for shoes ~0.08 m wide. "left_first" is the base sequence:
the left arm places while the right arm moves out of the way to a waiting pose (0.1 m outward, gripper top-down),
then the right arm places while the left returns to its origin. "right_first" is its mirror: the right arm places
while the left waits (0.1 m outward, top-down), then the left places while the right returns.

One change vs the base, applied to both orders: the waiting pose is level in y with the waiting arm's own slot
(base: 0.05 m toward the robot from the lift pose). Reason: in the mirrored order the second shoe goes to the near
slot. From the base waiting pose (y in [-0.15, 0]) the left arm would then travel diagonally toward the robot,
past the far-slot shoe already in the box, at about the height of its top (the pre-place pose is 0.09 m above the
slot point, the shoes are ~0.1 m tall), with the held shoe (0.22 m long) still rotating from the top-down yaw to
the slot's. The planner sees only the table, so nothing steers that path around the placed shoe. Waiting level with the own slot makes the second approach a lateral
move along that slot's row in both orders. For the base order this moves the right arm's waiting y from
y0 - 0.05 (y0 = the shoe's start y) to -0.088, a 0-9 cm shift in y; nothing else in the base order changes.
The base success check is a pure end-state check (each shoe at its slot, orientation, height, both grippers open),
so it accepts both orders unchanged.
"""
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin
import math
import sapien
import transforms3d as t3d
from ._GLOBAL_CONFIGS import *


class place_dual_shoes_anyorder(BimodalMixin, Base_Task):

    BRANCHES = ("left_first", "right_first")
    WAIT_DX = 0.1  # outward x step of the waiting arm (base task: right arm x += 0.1)

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(table_height_bias=-0.1, **kwags)

    def load_actors(self):
        self.shoe_box = create_actor(
            self,
            pose=sapien.Pose([0, -0.13, 0.74], [0.5, 0.5, -0.5, -0.5]),
            modelname="007_shoe-box",
            convex=True,
            is_static=True,
        )

        shoe_id = np.random.choice([i for i in range(10)])
        self.shoe_id = shoe_id

        # left shoe
        shoes_pose = rand_pose(
            xlim=[-0.3, -0.2],
            ylim=[-0.1, 0.05],
            zlim=[0.741],
            ylim_prop=True,
            rotate_rand=True,
            rotate_lim=[0, 3.14, 0],
            qpos=[0.707, 0.707, 0, 0],
        )

        while np.sum(pow(shoes_pose.get_p()[:2] - np.zeros(2), 2)) < 0.0225:
            shoes_pose = rand_pose(
                xlim=[-0.3, -0.2],
                ylim=[-0.1, 0.05],
                zlim=[0.741],
                ylim_prop=True,
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
                qpos=[0.707, 0.707, 0, 0],
            )

        self.left_shoe = create_actor(
            self,
            pose=shoes_pose,
            modelname="041_shoe",
            convex=True,
            model_id=shoe_id,
        )

        # right shoe
        shoes_pose = rand_pose(
            xlim=[0.2, 0.3],
            ylim=[-0.1, 0.05],
            zlim=[0.741],
            ylim_prop=True,
            rotate_rand=True,
            rotate_lim=[0, 3.14, 0],
            qpos=[0.707, 0.707, 0, 0],
        )

        while (np.sum(pow(shoes_pose.get_p()[:2] - np.zeros(2), 2)) < 0.0225
               or self._long_right_turn(shoes_pose)):
            shoes_pose = rand_pose(
                xlim=[0.2, 0.3],
                ylim=[-0.1, 0.05],
                zlim=[0.741],
                ylim_prop=True,
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
                qpos=[0.707, 0.707, 0, 0],
            )

        self.right_shoe = create_actor(
            self,
            pose=shoes_pose,
            modelname="041_shoe",
            convex=True,
            model_id=shoe_id,
        )

        self.add_prohibit_area(self.left_shoe, padding=0.02)
        self.add_prohibit_area(self.right_shoe, padding=0.02)
        self.prohibited_area.append([-0.15, -0.25, 0.15, 0.01])
        self.right_shoe_middle_pose = [0.35, -0.05, 0.79, 0, 1, 0, 0]

    # Probe r1 (38 scenes): right_first failed in 10/14 scenes whose right shoe needs a 120-158 deg yaw turn to the
    # slot's -90 deg when the right arm places straight from the lift (5 x back_to_origin unplannable at line 175,
    # 3 x the open gripper spinning the placed shoe on its way back), in 2/24 elsewhere. That turn is
    # 180 - |heading - 90|, so the band is |heading - 90| in [22, 60] deg (21 % of right-shoe headings).
    RIGHT_TURN_BAND = (22.0, 60.0)

    @classmethod
    def _long_right_turn(cls, pose):
        rotation = t3d.quaternions.quat2mat(pose.q)
        heading = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))  # shoe x axis = functional x axis
        low, high = cls.RIGHT_TURN_BAND
        return low <= abs((heading - 90 + 180) % 360 - 180) <= high

    # left_first, second shoe (probes r1+r2, 69 runs): it ended on or against the far wall in 13 runs; 8 of the 9 runs
    # where the left shoe had landed >= 5 mm toward the far slot failed, 5 of the other 60. The box (007_shoe-box
    # collision mesh) has 16.0 cm between its inner wall faces for two shoes of 7.3-8.1 cm (041_shoe collision
    # meshes), and the far wall is thicker (inner face 7.7-7.9 cm from the box centre in y, the near one's 8.2 cm), so
    # a shoe centred on the far slot point (4.23 cm from the centre) overlaps the far wall by 0.8-4.7 mm. The second
    # shoe is aimed at the middle of the room actually left between the placed left shoe and the far wall instead.
    # The success check keeps its own fixed reference (box centre y +- 0.04) and tolerances.
    FAR_WALL_FACE_DY = 0.078  # far wall inner face, y from the box centre
    SHOE_HALF_WIDTH = {0: 0.0384, 1: 0.0386, 2: 0.0379, 3: 0.0370, 4: 0.0368,
                       5: 0.0365, 6: 0.0365, 7: 0.0388, 8: 0.0366, 9: 0.0404}  # per model, collision mesh
    FAR_SLOT_MAX_SHIFT = 0.008  # bound in case the left shoe was knocked away

    def _far_slot_target(self, slot):
        half_width = self.SHOE_HALF_WIDTH[int(self.shoe_id)]
        far_face = float(self.shoe_box.get_pose().p[1]) + self.FAR_WALL_FACE_DY
        # centre of the interval the right shoe's centre can take: [left y + 2 half widths, far face - half width]
        middle = (float(self.left_shoe.get_pose().p[1]) + half_width + far_face) / 2
        target = list(slot)
        target[1] = slot[1] + float(np.clip(middle - slot[1], -self.FAR_SLOT_MAX_SHIFT, self.FAR_SLOT_MAX_SHIFT))
        self.far_slot_shift = target[1] - slot[1]
        return target

    def _move_traced(self, place, paired, label):
        """Run a place (approach, descent, release) and a one-action move of the other arm as move(place, paired)
        does, one place action per move call, tracing both shoes after each. move() pairs the two arms' actions by
        index (the paired move with the approach, then descent and release alone), so this is the same motion with
        the same saved paths. Diagnostic only."""
        arm, actions = place
        if not actions:  # planning already failed: as the original call
            self.move(place, paired)
            return
        for step, action in enumerate(actions):
            if step == 0:
                self.move((arm, [action]), paired)
            else:
                self.move((arm, [action]))
            self._trace(f"{label}{step}_{action.action}")

    def _trace(self, stage):
        """Diagnostics only (reads state, draws no random numbers): both shoes' positions and headings."""
        if not hasattr(self, "hold_trace"):
            self.hold_trace = []
        self.hold_trace.append({
            "stage": stage,
            "left_shoe": [round(float(v), 4) for v in self.left_shoe.get_pose().p],
            "right_shoe": [round(float(v), 4) for v in self.right_shoe.get_pose().p],
            "heading": [round(self._heading(self.left_shoe), 1), round(self._heading(self.right_shoe), 1)],
        })

    @staticmethod
    def _heading(shoe):
        # heading of the shoe's functional x axis in the table plane; in the box it must match the slot's x axis,
        # which is world -y, i.e. -90 deg
        m = shoe.get_functional_point(0, "matrix")
        return float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))

    def play_once(self):
        branch = self.draw_branch(
            {"left_first": 0.5, "right_first": 0.5},
            scene={
                "left_shoe_xy": self.left_shoe.get_pose().p[:2],
                "right_shoe_xy": self.right_shoe.get_pose().p[:2],
                "left_shoe_heading_deg": self._heading(self.left_shoe),
                "right_shoe_heading_deg": self._heading(self.right_shoe),
                "shoe_id": int(self.shoe_id),
            },
        )
        self.far_slot_shift = None  # set by _far_slot_target (left_first), reported in success_detail
        self.hold_trace = []  # diagnostics only (success_detail)
        left_arm_tag = ArmTag("left")
        right_arm_tag = ArmTag("right")
        # Shared prefix, the base task's: grasp both shoes simultaneously, then lift both
        self.move(
            self.grasp_actor(self.left_shoe, arm_tag=left_arm_tag, pre_grasp_dis=0.1),
            self.grasp_actor(self.right_shoe, arm_tag=right_arm_tag, pre_grasp_dis=0.1),
        )
        self.move(
            self.move_by_displacement(left_arm_tag, z=0.15),
            self.move_by_displacement(right_arm_tag, z=0.15),
        )
        # Branch point. Shoe and slot per arm as in the base task (left -> point 0, right -> point 1); both place
        # motions are computed here, after the lift, as the base does (left_first's second place is redone below).
        shoe = {"left": self.left_shoe, "right": self.right_shoe}
        target = {"left": self.shoe_box.get_functional_point(0), "right": self.shoe_box.get_functional_point(1)}

        def place_shoe(arm, target_pose):
            return self.place_actor(
                shoe[arm],
                target_pose=target_pose,
                arm_tag=ArmTag(arm),
                functional_point_id=0,
                pre_dis=0.07,
                dis=0.02,
                constrain="align",
            )

        place = {arm: place_shoe(arm, target[arm]) for arm in ("left", "right")}
        first = left_arm_tag if branch == "left_first" else right_arm_tag
        second = first.opposite
        # First arm places while the second moves to its waiting pose: outward by WAIT_DX, level in y with its own
        # slot, gripper top-down (see the module docstring for why y is the slot's).
        wait_dy = float(target[str(second)][1] - self.get_arm_pose(second)[1])
        self._move_traced(
            place[str(first)],
            self.move_by_displacement(second,
                                      x=self.WAIT_DX if second == "right" else -self.WAIT_DX,
                                      y=wait_dy,
                                      quat=GRASP_DIRECTION_DIC["top_down"]),
            label="first",
        )
        if second == "right":
            # the left shoe has landed (the gripper opening takes 300 steps): aim the far-slot shoe at the room left
            place["right"] = place_shoe("right", self._far_slot_target(target["right"]))
        # First arm returns to its origin while the second places (the base task's overlap)
        self._move_traced(place[str(second)], self.back_to_origin(first), label="second")

        self.delay(3)
        self._trace("end")

        # no arm placeholder and no order: the instruction names the shoes and the box only
        self.info["info"] = {
            "{A}": f"041_shoe/base{self.shoe_id}",
            "{B}": f"007_shoe-box/base0",
        }
        return self.info

    def success_detail(self):
        target_p = np.array([0, -0.13])
        target_q = np.array([0.5, 0.5, -0.5, -0.5])
        box_z = float(self.shoe_box.get_pose().p[2])
        out = {"eps_xy": 0.05, "eps_q": 0.07, "eps_z": 0.03}
        for name, actor, dy in (("left_shoe", self.left_shoe, -0.04), ("right_shoe", self.right_shoe, 0.04)):
            p = np.array(actor.get_pose().p)
            q = np.array(actor.get_pose().q)
            if q[0] < 0:
                q = -q
            out[name + "_err_xy"] = (p[:2] - (target_p + np.array([0, dy]))).tolist()
            out[name + "_err_q_max"] = float(np.max(np.abs(q - target_q)))
            out[name + "_dz"] = float(p[2] - (box_z + 0.01))
            out[name + "_heading_deg"] = self._heading(actor)
        out["far_slot_shift"] = getattr(self, "far_slot_shift", None)
        out["trace"] = getattr(self, "hold_trace", [])
        out["left_open"] = bool(self.is_left_gripper_open())
        out["right_open"] = bool(self.is_right_gripper_open())
        return out

    def check_success(self):
        left_shoe_pose_p = np.array(self.left_shoe.get_pose().p)
        left_shoe_pose_q = np.array(self.left_shoe.get_pose().q)
        right_shoe_pose_p = np.array(self.right_shoe.get_pose().p)
        right_shoe_pose_q = np.array(self.right_shoe.get_pose().q)
        if left_shoe_pose_q[0] < 0:
            left_shoe_pose_q *= -1
        if right_shoe_pose_q[0] < 0:
            right_shoe_pose_q *= -1
        target_pose_p = np.array([0, -0.13])
        target_pose_q = np.array([0.5, 0.5, -0.5, -0.5])
        eps = np.array([0.05, 0.05, 0.07, 0.07, 0.07, 0.07])
        return (np.all(abs(left_shoe_pose_p[:2] - (target_pose_p - [0, 0.04])) < eps[:2])
                and np.all(abs(left_shoe_pose_q - target_pose_q) < eps[-4:])
                and np.all(abs(right_shoe_pose_p[:2] - (target_pose_p + [0, 0.04])) < eps[:2])
                and np.all(abs(right_shoe_pose_q - target_pose_q) < eps[-4:])
                and abs(left_shoe_pose_p[2] - (self.shoe_box.get_pose().p[2] + 0.01)) < 0.03
                and abs(right_shoe_pose_p[2] - (self.shoe_box.get_pose().p[2] + 0.01)) < 0.03
                and self.is_left_gripper_open() and self.is_right_gripper_open())
