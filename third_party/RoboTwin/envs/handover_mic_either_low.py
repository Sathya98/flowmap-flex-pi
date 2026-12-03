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
"""
from .handover_mic_either import handover_mic_either


class handover_mic_either_low(handover_mic_either):

    HANDOVER_Z = 0.86  # functional point 0 at the handover (handover_mic_either: 0.98)
    HELD_MIN_Z = HANDOVER_Z - 0.04  # functional point 0 above this = held in the air (handover_mic_either: 0.92)

    def load_actors(self):
        super().load_actors()
        self.handover_middle_pose = [0, -0.05, self.HANDOVER_Z, 0, 1, 0, 0]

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
