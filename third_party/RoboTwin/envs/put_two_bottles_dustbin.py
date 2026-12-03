"""Two bottles on the left of the table into the dustbin, left arm only; which bottle first is drawn.

Bimodal variant #2 (faster-wams/notes/robotwin-bimodal-tasks.md §1.1): scene-dependent p, small cost gap.
p(nearer bottle first) = sigmoid(delta_d / 0.05), delta_d = d_far - d_near, distances to the dustbin at (-0.45, 0).
Each bottle follows the base task's left-arm branch (grasp, lift, carry above the dustbin, release); after the
first bottle the second is determined, so the bimodality lives in the first chunk.
"""
from ._base_task import Base_Task
from .utils import *
from ._bimodal import BimodalMixin, sigmoid
import sapien
from copy import deepcopy


class put_two_bottles_dustbin(BimodalMixin, Base_Task):

    BRANCHES = ("near_first", "far_first")
    DUSTBIN_XY = np.array([-0.45, 0.0])
    TAU = 0.05  # metres; the logistic scale of the lazy-demonstrator prior
    MIN_CLEARANCE = 0.13  # metres; nearer bottle off the farther bottle's path to the dustbin (see load_actors)
    Y_MAX = 0.20
    PLAN_ATTEMPTS = 5  # planner queries per motion before the motion counts as unplannable (rounds 10-11, setup_demo)
    CARRY_DZ = 0.15  # metres above its rest height a bottle must be after its lift, else the demo fails (round 11)

    @classmethod
    def far_path_clearance(cls, a, b):
        """Distance from the bottle nearer the dustbin to the segment from the farther bottle to the dustbin (xy)."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        near, far = (a, b) if np.linalg.norm(a - cls.DUSTBIN_XY) <= np.linalg.norm(b - cls.DUSTBIN_XY) else (b, a)
        seg = cls.DUSTBIN_XY - far
        t = float(np.clip(np.dot(near - far, seg) / np.dot(seg, seg), 0.0, 1.0))
        return float(np.linalg.norm(near - (far + t * seg)))

    def setup_demo(self, force_branch=None, **kwags):
        self._init_bimodal(force_branch)
        super()._init_task_env_(table_xy_bias=[0.3, 0], **kwags)
        self.retry_plans(self.robot, self.PLAN_ATTEMPTS)

    @staticmethod
    def retry_plans(robot, attempts):
        """Make each per-arm planner query repeat up to ``attempts`` times until it succeeds (round 10).

        Probe r9 (seeds 82500+, 26 stable scenes): 0.769, all six failures a grasp unplannable (play_once:91), always
        with a bottle in the left-back corner (x <= -0.17, y >= 0.18), where the far-path clearance rule puts many
        bottles (most of which pass). Re-running the six failing (scene, branch) pairs three times each: five
        succeeded in 2 or 3 of 3 runs, one (82509 near_first) in none: cuRobo's search is random, and at the edge of
        the left arm's reach it often misses a path that exists. Only the successful result is returned, and that is
        what the collector records and the replay reads, so the saved path and the replay stay aligned. The robot
        object persists across episodes, so the wrappers are installed once (an earlier wrapper is replaced, not
        nested). Without planning (replay) the planners are not called."""
        if getattr(robot, "plan_attempts", None) == attempts:
            return
        for side in ("left", "right"):
            plan = getattr(robot, f"{side}_plan_path")
            original = getattr(plan, "original", plan)

            def retrying(*args, _plan=original, **kwargs):
                for _ in range(attempts):
                    result = _plan(*args, **kwargs)
                    if result.get("status") == "Success":
                        break
                return result

            retrying.original = original
            setattr(robot, f"{side}_plan_path", retrying)
        robot.plan_attempts = attempts

    def load_actors(self):
        def sample_pose():
            return rand_pose(
                xlim=[-0.25, -0.08],
                ylim=[0.03, self.Y_MAX],
                rotate_rand=False,
                rotate_lim=[0, 1, 0],
                qpos=[0.707, 0.707, 0, 0],
            )

        # Both bottles are drawn together until they are >= 0.13 m apart (base task's rule) and the nearer bottle
        # stands >= MIN_CLEARANCE off the farther bottle's straight path to the dustbin. P0 probe 28820423:
        # far-first succeeded in 0/25 stable scenes with that clearance < 0.055 m and 12/12 with >= 0.135 m (the
        # planner works in joint space, so the carried bottle sweeps the standing one); a higher carry did not help.
        # Y_MAX 0.20 (base task 0.23): grasps of a bottle at y > 0.22 failed in that probe.
        for _ in range(20000):
            poses = [sample_pose(), sample_pose()]
            a, b = (np.array(q.p[:2]) for q in poses)
            if np.sum((a - b)**2) >= 0.0169 and self.far_path_clearance(a, b) >= self.MIN_CLEARANCE:
                break
        else:
            raise RuntimeError("no bottle placement met the spacing rules in 20000 draws")

        self.bottle_id = [1, 2]  # fixed ids: {A}/{B} name the bottle, never the order
        self.bottle_num = 2
        self.bottles = [
            create_actor(self, pose, modelname="114_bottle", convex=True, model_id=model_id)
            for pose, model_id in zip(poses, self.bottle_id)
        ]
        for bottle in self.bottles:
            self.add_prohibit_area(bottle, padding=0.1)
        self.dustbin = create_actor(
            self.scene,
            pose=sapien.Pose([-0.45, 0, 0], [0.5, 0.5, 0.5, 0.5]),
            modelname="011_dustbin",
            convex=True,
            is_static=True,
        )
        self.delay(2)

    def play_once(self):
        xy = [np.array(b.get_pose().p[:2]) for b in self.bottles]
        d = [float(np.linalg.norm(p - self.DUSTBIN_XY)) for p in xy]
        near, far = (0, 1) if d[0] <= d[1] else (1, 0)
        delta_d = d[far] - d[near]
        p_near = sigmoid(delta_d / self.TAU)
        branch = self.draw_branch(
            {"near_first": p_near, "far_first": 1.0 - p_near},
            scene={"bottle_xy": xy, "d_to_dustbin": d, "delta_d": delta_d, "near_index": near},
        )
        order = [near, far] if branch == "near_first" else [far, near]
        arm_tag = ArmTag("left")
        end_q = [0.65, -0.25, 0.25, 0.65]
        rest_z = [float(b.get_pose().p[2]) for b in self.bottles]
        self.carried = []
        for idx in order:
            bottle = self.bottles[idx]
            self.move(self.grasp_actor(bottle, arm_tag=arm_tag, pre_grasp_dis=0.1))
            # Carry high: the bottles are 0.22-0.23 m tall and the base task's 0.1 m lift drags the carried bottle
            # through a standing one whenever that one lies on the way to the dustbin (P0 probe 28816147: far-first
            # failed in 68% of scenes, growing with delta_d). Lift 0.25 m, cross at that height, then descend to the
            # base task's release pose.
            self.move(self.move_by_displacement(arm_tag, z=0.25))
            self.carried.append(bool(self.plan_success) and float(bottle.get_pose().p[2]) > rest_z[idx] + self.CARRY_DZ)
            carry_z = float(self.robot.get_left_ee_pose()[2])
            self.move((arm_tag, [Action("left", "move", [-0.35, -0.1, max(carry_z, 0.93)] + end_q)]))
            self.move((arm_tag, [Action("left", "move", [-0.35, -0.1, 0.93] + end_q)]))
            self.move(self.open_gripper("left"))
        if self.plan_success and not all(self.carried):
            # The demo must carry each bottle (round 11): the check (the base task's, also used in evaluation) only
            # asks that both bottles end in the dustbin, so a bottle knocked or flung in passed it (r10 diagnostic:
            # 1 of 8 re-runs, a first grasp that hit the bottle into the dustbin). Such runs fail the expert here.
            self.plan_success = False
            self.fail_stage = "carry_check"
        self.info["info"] = {
            "{A}": f"114_bottle/base{self.bottle_id[0]}",
            "{B}": f"114_bottle/base{self.bottle_id[1]}",
            "{C}": "011_dustbin/base0",
        }
        return self.info

    def _bottle_in_dustbin(self, bottle):
        taget_pose = [-0.45, 0]
        eps = np.array([0.221, 0.325])
        bottle_pose = bottle.get_pose().p
        return bool(np.all(np.abs(bottle_pose[:2] - taget_pose) < eps) and 0.2 < bottle_pose[2] < 0.7)

    def success_detail(self):
        return {"bottle_xyz": [b.get_pose().p.tolist() for b in self.bottles],
                "in_dustbin": [self._bottle_in_dustbin(b) for b in self.bottles],
                "carried": list(getattr(self, "carried", []))}

    def stage_reward(self):
        return sum(self._bottle_in_dustbin(b) for b in self.bottles) / self.bottle_num

    def check_success(self):
        return all(self._bottle_in_dustbin(b) for b in self.bottles)
