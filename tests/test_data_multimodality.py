"""CPU tests for scripts/robotwin_data_multimodality.py (synthetic data, no cache)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import robotwin_data_multimodality as dm  # noqa: E402


class DataMultimodalityTests(unittest.TestCase):
    def test_bf16_roundtrip_and_resample(self):
        x = np.array([1.5, -2.0, 0.25], np.float32)
        bits = (x.view(np.uint32) >> 16).astype(np.uint16).view(np.int16)
        self.assertTrue(np.array_equal(dm.bf16_bits_to_float(bits), x))
        traj = np.stack([np.linspace(0, 1, 11), np.linspace(2, 0, 11)], 1)
        r = dm.resample(traj, 5)
        self.assertEqual(r.shape, (5, 2))
        self.assertTrue(np.allclose(r[:, 0], np.linspace(0, 1, 5)) and np.allclose(r[:, 1], np.linspace(2, 0, 5)))
        self.assertEqual(dm.resample(traj[:1], 4).shape, (4, 2))

    def test_program_labels(self):
        t = 10
        proprio = np.zeros((t, 14))
        proprio[3:, 7] = 1.0                   # right arm moves at step 3
        proprio[6:, 0] = 1.0                   # left arm at step 6
        actions = np.zeros((t, 14))
        actions[:, 6] = actions[:, 13] = 1.0   # grippers open (high value)
        actions[4:, 6] = -1.0                  # left gripper closes at step 4
        actions[8:, 13] = -1.0                 # right at step 8
        lab = dm.program_labels(proprio, actions)
        self.assertEqual(lab, dict(first_arm="right", first_grip="left"))
        self.assertEqual(dm.program_labels(np.zeros((t, 14)), np.zeros((t, 14))), dict(first_arm="none", first_grip="none"))

    def test_ratio_separates_deterministic_from_random_data(self):
        rng = np.random.default_rng(0)
        n, d = 120, 3          # low-dimensional scene: with 120 points, nearest neighbours are then genuinely close
        scene = rng.standard_normal((n, d))
        # Deterministic world: the trajectory is a smooth function of the scene -> look-alikes have close trajectories.
        w = rng.standard_normal((d, 14))
        smooth_chunks = [np.tile(np.tanh(s @ w) * np.linspace(0, 1, 32)[:, None], 1) for s in scene]
        smooth_trajs = [dm.resample(c, 64) for c in smooth_chunks]
        labels = [dict(first_arm="left" if (s @ w)[0] > 0 else "right", first_grip="left") for s in scene]
        rep = dm.task_report({"f": scene}, smooth_chunks, smooth_trajs, labels, n_random=500)
        self.assertLess(rep["nn"]["f"]["traj_ratio"], 0.7)
        self.assertLess(rep["nn"]["f"]["first_arm_disagree"], rep["random"]["first_arm_disagree"])
        # Random world: trajectories unrelated to the scene -> ratio ~ 1.
        rand_chunks = [rng.standard_normal((32, 14)) for _ in range(n)]
        rand_trajs = [dm.resample(c, 64) for c in rand_chunks]
        rep2 = dm.task_report({"f": scene}, rand_chunks, rand_trajs, labels, n_random=500)
        self.assertGreater(rep2["nn"]["f"]["traj_ratio"], 0.85)
        self.assertLess(rep2["nn"]["f"]["traj_ratio"], 1.15)

    def test_pca_and_nn(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((50, 300))
        z = dm.pca_reduce(x, 8)
        self.assertEqual(z.shape, (50, 8))
        nn, dist = dm.nearest_neighbours(x)
        self.assertTrue(np.all(nn != np.arange(50)))
        d_full = np.linalg.norm(x[:, None] - x[None], axis=-1)
        np.fill_diagonal(d_full, np.inf)
        self.assertTrue(np.array_equal(nn, d_full.argmin(1)))
        self.assertTrue(np.allclose(dist, d_full.min(1)))


if __name__ == "__main__":
    unittest.main()
