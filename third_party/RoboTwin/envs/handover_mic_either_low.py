"""handover_mic_either with the handover 12 cm lower, so the exchange is in the head camera's view.

Requested by the user (2026-12-03), as a separate version next to handover_mic_either (which is collected unchanged).
In handover_mic_either (the base task's pose) the microphone's functional point 0 is carried to z = 0.98; the
microphone then hangs ~0.14 m above it, at the top edge of the head image (point 0 at image row ~54 of 240, the upper
end above the frame), and the receiving grasp happens at that edge, partly cut off. With point 0 at z = 0.86 (12 cm
above the table at its highest randomized height, ~0.77) the whole microphone and both grippers are in the upper
middle of the head image (rows ~105 down to ~45), from the camera's own calibration (head camera at y -0.45, z 1.35).
The front camera (z 0.85) still sees the lower part only.

Everything else is handover_mic_either's: spawn, coin, grasp, lift with the wrist turn, carry, the receiving contact
choice, release, retreat, the history-based check. The only other change: the check's "held in the air" height
follows the handover (0.92 = 0.98 - 0.06 in the base; here HANDOVER_Z - 0.04 = 0.82, still >= 4.5 cm above a
microphone lying on the highest table; 4 cm rather than 6 so a few mm of slip in the receiver cannot fail it).

Round 8: the giving arm's retreat after release is straight up (world z, RETREAT_UP = 0.07) instead of 7 cm back along
its approach. Probe r7 (24 stable scenes): 0.833, all four failures the left branch's back-out unplannable (the
handover itself done, check passing); at this height the planner finds the 7 cm back-out only sometimes (re-queries of
the same state differ, also in scenes that passed), 3-5 cm mixed, while 5-7 cm straight up planned in every query
(4 scenes, scratch diagnostic). Both arms, so the two branches stay mirror images. The open fingers leave over the
microphone's upper end, which the receiver holds at the handle.
"""
from .handover_mic_either import handover_mic_either
from .utils import *
from ._GLOBAL_CONFIGS import *


class handover_mic_either_low(handover_mic_either):

    HANDOVER_Z = 0.86  # functional point 0 at the handover (handover_mic_either: 0.98)
    HELD_MIN_Z = HANDOVER_Z - 0.04  # functional point 0 above this = held in the air (handover_mic_either: 0.92)
    RETREAT_UP = 0.07  # giving arm after release, world z (handover_mic_either: 0.07 back along its approach)

    def load_actors(self):
        super().load_actors()
        self.handover_middle_pose = [0, -0.05, self.HANDOVER_Z, 0, 1, 0, 0]

    def play_once(self):  # handover_mic_either.play_once but for the giving arm's retreat (round 8)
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
                contact_point_id=self._receive_contacts(grasp_arm_tag, handover_arm_tag),
                pre_grasp_dis=0.1,
            ))
        self.receive_record["rel_deg_reached"] = round(
            self._angle_deg(self._ee_approach(grasp_arm_tag), self._ee_approach(handover_arm_tag)), 1)
        self._trace("receive")
        self.move(self.open_gripper(grasp_arm_tag))
        self._trace("release")
        self.move(
            self.move_by_displacement(grasp_arm_tag, z=self.RETREAT_UP),  # world up (parent: 0.07 back along the approach)
            self.move_by_displacement(handover_arm_tag, x=0.05 if handover_arm_tag == "right" else -0.05),
        )
        self._trace("retreat")

        # no arm placeholders ({a}, {b} in the base): the instruction must not name the arm
        self.info["info"] = {"{A}": f"018_microphone/base{self.microphone_id}"}
        return self.info

    def check_success(self):  # handover_mic_either.check_success with HELD_MIN_Z for its fixed 0.92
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
        if not (held and released and side_ok and microphone_pose[2] > self.HELD_MIN_Z):
            return False
        return len(self.get_gripper_actor_contact_position("018_microphone")) > 0
