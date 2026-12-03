"""handover_mic with the microphone within 8 cm of the midline and the grasping arm drawn by a fair coin.

Bimodal variant #8 (faster-wams/notes/robotwin-bimodal-tasks.md, design axes of §1.1): flat p, no cost gap (the two
modes are mirror images about x = 0). The base task spawns the microphone at 0.15 <= |x| <= 0.2 and grasps with the
arm on its side, so the arm is a function of the image. Here x is in [-0.08, 0.08] (click_bell_either's zone, where
both arms reached the bell in every probe scene; y as the base, [-0.05, 0]), the grasping arm is a fair coin and the
other arm receives. The branch is the first motion (chunk 1) and decides every later one.

Changes vs the base, and why:
- Spawn zone narrowed to the midline so either arm can grasp; no rotation randomization, as in the base.
- Arm by coin instead of the sign of x. Every arm-specific pose of the base is already keyed by the arm and is kept:
  the wrist turn of the lift (front_right for the left arm, front_left for the right), the contact groups (grasp
  near the head [1, 9-15], receive at the handle [0, 2-8]) and the receiver's final 5 cm move outward; the handover
  pose (0, -0.05, 0.98) lies on the midline. The motions are the base's (the base expert is the strongest of the
  set: pi0 98%, DP3 100% on the easy split), so no lift or approach change.
- Success: the base check, mirrored and made branch-agnostic. The base names the receiving arm from the spawn side;
  here the receiver is the opposite of the first arm seen lifting the microphone (``_observe_lift``: microphone
  >= 3 cm above its spawn height with a gripper contact, attributed to the one closed gripper, or, both closed, to
  the one whose centre is nearest a contact). The eval harness calls check_success every simulator step, which
  records it for a policy; play_once records it for the expert. Then, as in the base: receiver closed, grasping
  arm open, a gripper touching the microphone, its functional point 0 above z = 0.92 and on the receiver's side
  of x = 0. A stateless mirror (either arm closed, mic on its side) would pass a one-arm lift that stops at the
  handover pose with the mic just past x = 0; the history requires the handover.
"""
import numpy as np

from ._base_task import Base_Task
from .utils import *
from ._GLOBAL_CONFIGS import *
from ._bimodal import BimodalMixin


class handover_mic_either(BimodalMixin, Base_Task):

    BRANCHES = ("left", "right")  # the grasping arm; the other arm receives
    X_HALF_RANGE = 0.08
    LIFT_DZ = 0.03  # metres above the spawn height at which the microphone counts as lifted
    GRASP_CONTACTS = [1, 9, 10, 11, 12, 13, 14, 15]  # base: near the head
    RECEIVE_CONTACTS = [0, 2, 3, 4, 5, 6, 7, 8]  # base: the handle

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-self.X_HALF_RANGE, self.X_HALF_RANGE],
            ylim=[-0.05, 0.0],
            qpos=[0.707, 0.707, 0, 0],
            rotate_rand=False,
        )
        self.microphone_id = np.random.choice([0, 4, 5], 1)[0]
        self.microphone = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="018_microphone",
            convex=True,
            model_id=self.microphone_id,
        )
        self.add_prohibit_area(self.microphone, padding=0.07)
        self.handover_middle_pose = [0, -0.05, 0.98, 0, 1, 0, 0]
        # handover history, reset per episode (load_actors runs in every setup_demo)
        self.mic_rest_z = float(self.microphone.get_pose().p[2])
        self.first_lifter = None
        self.hold_trace = []  # diagnostics only: the microphone's state after each move (success_detail)

    def play_once(self):
        mic_xy = self.microphone.get_pose().p[:2]
        grasp_arm_tag = ArmTag(
            self.draw_branch(
                {"left": 0.5, "right": 0.5},
                scene={"mic_x": mic_xy[0], "mic_y": mic_xy[1], "mic_id": int(self.microphone_id)},
            ))
        handover_arm_tag = grasp_arm_tag.opposite

        # from here on the base task's motions, keyed by the drawn arm
        self.move(
            self.grasp_actor(
                self.microphone,
                arm_tag=grasp_arm_tag,
                contact_point_id=self.GRASP_CONTACTS,
                pre_grasp_dis=0.1,
            ))
        self._trace("grasp")
        self.move(
            self.move_by_displacement(
                grasp_arm_tag,
                z=0.12,
                quat=(GRASP_DIRECTION_DIC["front_right"]
                      if grasp_arm_tag == "left" else GRASP_DIRECTION_DIC["front_left"]),
                move_axis="arm",
            ))
        self._trace("lift")
        self._observe_lift()
        self.move(
            self.place_actor(
                self.microphone,
                arm_tag=grasp_arm_tag,
                target_pose=self.handover_middle_pose,
                functional_point_id=0,
                pre_dis=0.0,
                dis=0.0,
                is_open=False,
                constrain="free",
            ))
        self._trace("carry")
        self._observe_lift()  # before the receiver closes; a no-op once recorded
        self.move(
            self.grasp_actor(
                self.microphone,
                arm_tag=handover_arm_tag,
                contact_point_id=self.RECEIVE_CONTACTS,
                pre_grasp_dis=0.1,
            ))
        self._trace("receive")
        self.move(self.open_gripper(grasp_arm_tag))
        self._trace("release")
        self.move(
            self.move_by_displacement(grasp_arm_tag, z=0.07, move_axis="arm"),
            self.move_by_displacement(handover_arm_tag, x=0.05 if handover_arm_tag == "right" else -0.05),
        )
        self._trace("retreat")

        # no arm placeholders ({a}, {b} in the base): the instruction must not name the arm
        self.info["info"] = {"{A}": f"018_microphone/base{self.microphone_id}"}
        return self.info

    def _gripper_closed(self, arm):
        return self.is_left_gripper_close() if arm == "left" else self.is_right_gripper_close()

    def _tcp(self, arm):
        pose = self.robot.get_left_tcp_pose() if arm == "left" else self.robot.get_right_tcp_pose()
        return np.array(pose[:3], dtype=float)

    def _contact_dist(self, arm, contacts):
        """Distance from the arm's gripper centre to the nearest microphone-gripper contact (None without one)."""
        if len(contacts) == 0:
            return None
        tcp = self._tcp(arm)
        return min(float(np.linalg.norm(np.asarray(c, dtype=float)[:3] - tcp)) for c in contacts)

    def _trace(self, stage):
        """Append the microphone's state after a move: height, functional point 0, gripper values and every body but
        the table touching it (grippers, arm links, clutter), so a drop can be placed between two moves. Reads only."""
        touching = set()
        for contact in self.scene.get_contacts():
            names = (contact.bodies[0].entity.name, contact.bodies[1].entity.name)
            if "018_microphone" in names:
                other = names[1] if names[0] == "018_microphone" else names[0]
                if other != "table":
                    touching.add(other)
        self.hold_trace.append({
            "stage": stage,
            "mic_z": round(float(self.microphone.get_pose().p[2]), 4),
            "fp0": [round(float(v), 4) for v in self.microphone.get_functional_point(0)[:3]],
            "gripper": [round(float(self.robot.get_left_gripper_val()), 3),
                        round(float(self.robot.get_right_gripper_val()), 3)],
            "touching": sorted(touching),
        })

    def _observe_lift(self):
        """Record the first arm that lifts the microphone (see the module docstring); once set it never changes."""
        if self.first_lifter is not None:
            return
        if self.microphone.get_pose().p[2] < self.mic_rest_z + self.LIFT_DZ:
            return
        closed = [arm for arm in ("left", "right") if self._gripper_closed(arm)]
        if not closed:
            return
        contacts = self.get_gripper_actor_contact_position("018_microphone")
        if len(contacts) == 0:
            return
        if len(closed) == 1:
            self.first_lifter = closed[0]
        else:
            dist = {arm: self._contact_dist(arm, contacts) for arm in closed}
            self.first_lifter = min(dist, key=dist.get)

    def success_detail(self):
        fp = self.microphone.get_functional_point(0)
        contacts = self.get_gripper_actor_contact_position("018_microphone")
        return {
            "mic_fp0_xyz": [float(v) for v in fp[:3]],
            "mic_z": float(self.microphone.get_pose().p[2]),
            "mic_rest_z": float(self.mic_rest_z),
            "first_lifter": self.first_lifter,
            "receiver": (None if self.first_lifter is None else "right" if self.first_lifter == "left" else "left"),
            "n_contacts": int(len(contacts)),
            "contact_to_tcp": {arm: self._contact_dist(arm, contacts) for arm in ("left", "right")},
            "left_open": bool(self.is_left_gripper_open()),
            "right_open": bool(self.is_right_gripper_open()),
            "left_close": bool(self.is_left_gripper_close()),
            "right_close": bool(self.is_right_gripper_close()),
            "trace": self.hold_trace,
        }

    def check_success(self):
        self._observe_lift()
        if self.first_lifter is None:
            return False
        microphone_pose = self.microphone.get_functional_point(0)
        if self.first_lifter == "right":  # receiver: left
            held, released, side_ok = (self.is_left_gripper_close(), self.is_right_gripper_open(),
                                       microphone_pose[0] < 0)
        else:  # receiver: right
            held, released, side_ok = (self.is_right_gripper_close(), self.is_left_gripper_open(),
                                       microphone_pose[0] > 0)
        if not (held and released and side_ok and microphone_pose[2] > 0.92):
            return False
        return len(self.get_gripper_actor_contact_position("018_microphone")) > 0
