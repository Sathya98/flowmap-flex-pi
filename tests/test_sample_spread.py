"""CPU gates for scripts/flowmap_sample_spread.py on the tiny FlexPi of tests/test_flowmap.py.

- euler (t = s query) on a checkpoint with a zero jump input is bit-identical to map
- N seeds in one batched forward equal N single-seed forwards
- metric and clip-selection helpers behave on synthetic data
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import flowmap_sample_spread as fss  # noqa: E402
from test_flowmap import batch, tiny_model  # noqa: E402

STREAMS = ("action", "video", "dino", "pointmap")


def inputs_for(model, data):
    return dict(data, pointmap_raw=None if model._pointmap_globally_off else data["pointmap_raw"])


class SampleSpreadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = tiny_model(STREAMS, objective="lmd").eval()
        self.model.flow_map.strip_width = 1.0
        self.active = tuple(n for n in fss.STREAMS if n in self.model.flow_map.streams)

    def test_zero_jump_input_makes_euler_equal_map(self):
        fss.zero_jump_input(self.model)
        self.assertTrue(fss.jump_input_is_zero(self.model))
        data = inputs_for(self.model, batch(b=1))
        clean = fss.clean_state(data)
        noise = fss.make_noise(clean, self.active, [7], torch.device("cpu"))
        for steps in (1, 3):
            a = fss.sample_paths(self.model, data, noise, steps, diagonal=False, active=self.active)
            b = fss.sample_paths(self.model, data, noise, steps, diagonal=True, active=self.active)
            for name in self.active:
                self.assertTrue(torch.equal(a[name], b[name]), f"{name} differs at K={steps}")

    def test_trained_jump_input_separates_euler_from_map(self):
        # A non-zero jump input must make the two samplers differ (otherwise the flag is a no-op).
        for expert in (self.model.video_expert, self.model.action_expert):
            torch.nn.init.normal_(expert.time_embedding_delta[-1].weight, std=0.5)
        data = inputs_for(self.model, batch(b=1))
        noise = fss.make_noise(fss.clean_state(data), self.active, [7], torch.device("cpu"))
        a = fss.sample_paths(self.model, data, noise, 1, diagonal=False, active=self.active)
        b = fss.sample_paths(self.model, data, noise, 1, diagonal=True, active=self.active)
        self.assertFalse(torch.allclose(a["action"], b["action"]))

    def test_inputs_built_before_a_load_are_refused(self):
        # Job 28805308: inputs built before load_checkpoint carry the untrained encoder's proprio token.
        self.model.proprio_encoder = torch.nn.Linear(3, 16)
        data = fss.build_inputs(self.model, inputs_for(self.model, batch(b=1)))
        noise = fss.make_noise(fss.clean_state(data), self.active, [7], torch.device("cpu"))
        fss.sample_paths(self.model, data, noise, 1, diagonal=False, active=self.active)    # same encoder: runs
        with torch.no_grad():
            self.model.proprio_encoder.weight.add_(1.0)                                      # "load" another one
        with self.assertRaisesRegex(RuntimeError, "build_inputs after load_checkpoint"):
            fss.sample_paths(self.model, data, noise, 1, diagonal=False, active=self.active)

    def test_batched_seeds_equal_single_seed_loop(self):
        data = inputs_for(self.model, batch(b=2))
        n = 3
        seeds = [1000 * k + c for c in range(2) for k in range(n)]
        big = fss.expand_inputs(data, n)
        noise = fss.make_noise(fss.clean_state(big), self.active, seeds, torch.device("cpu"))
        out = fss.sample_paths(self.model, big, noise, 2, diagonal=False, active=self.active)
        for c in range(2):
            one = {k: (v[c:c + 1] if torch.is_tensor(v) and v.ndim >= 1 else v) for k, v in data.items()}
            for k in range(n):
                row = c * n + k
                single_noise = fss.make_noise(fss.clean_state(one), self.active, [seeds[row]], torch.device("cpu"))
                for name in self.active:
                    torch.testing.assert_close(single_noise[name][0], noise[name][row])   # same epsilon
                single = fss.sample_paths(self.model, one, single_noise, 2, diagonal=False, active=self.active)
                for name in self.active:
                    torch.testing.assert_close(single[name][0], out[name][row], rtol=1e-4, atol=1e-5)

    def test_anchor_frames_stay_clean(self):
        data = inputs_for(self.model, batch(b=1))
        clean = fss.clean_state(data)
        noise = fss.make_noise(clean, self.active, [3], torch.device("cpu"))
        out = fss.sample_paths(self.model, data, noise, 2, diagonal=False, active=self.active)
        for name in self.active:
            if name != "action":
                torch.testing.assert_close(out[name][:, :, :1], clean[name][:, :, :1].float())

    def test_metrics_on_synthetic_samples(self):
        rng = np.random.default_rng(0)
        truth = rng.normal(size=(32, 14))
        same = np.repeat(truth[None], 8, axis=0)
        m = fss.action_metrics(same, truth)
        self.assertEqual(m["spread"], 0.0)
        self.assertAlmostEqual(m["rmse"], 0.0)
        self.assertAlmostEqual(m["energy"], 0.0)
        # rank-1 perturbations along one direction: first PC carries everything
        direction = rng.normal(size=(32, 14))
        one_dir = truth[None] + rng.normal(size=(8, 1, 1)) * direction[None]
        m1 = fss.effective_rank(one_dir)
        self.assertGreater(m1["top1"], 0.999)
        self.assertLess(m1["pr"], 1.01)
        iso = truth[None] + rng.normal(size=(8, 32, 14))
        self.assertGreater(fss.effective_rank(iso)["pr"], 4.0)
        # jitter raises jerk relative to a smooth truth
        smooth = np.sin(np.linspace(0, 3, 32))[:, None] * np.ones((1, 14))
        self.assertGreater(fss.jerk(smooth + 0.1 * rng.normal(size=smooth.shape)), 5 * fss.jerk(smooth))
        # energy score prefers calibrated samples over the mean when the truth is a draw
        draws = rng.normal(size=(8, 32, 14))
        y = rng.normal(size=(32, 14))
        self.assertLess(fss.energy_score(draws, y), fss.energy_score(np.repeat(draws.mean(0, keepdims=True), 8, 0), y) + 1e-9)
        # validity mask drops padded steps
        valid = np.ones(32, dtype=bool); valid[-4:] = False
        mv = fss.action_metrics(iso, truth, valid)
        self.assertEqual(len(mv["spread_per_step"]), 28)

    def test_bf16_bits_roundtrip(self):
        x = torch.randn(3, 4).to(torch.bfloat16)
        self.assertTrue(torch.equal(fss.from_bf16_bits(fss.bf16_bits(x)), x))

    def test_stratified_pick(self):
        rng = np.random.default_rng(1)
        frac = np.concatenate([np.full(50, 0.1), np.full(50, 0.3), np.full(50, 0.6), np.full(5, 0.9)])
        pick = fss.stratified_pick(frac, 24, rng)
        self.assertEqual(len(pick), 24)
        self.assertEqual(len(set(pick)), 24)
        bins = np.minimum((frac[pick] * 4).astype(int), 3)
        self.assertEqual(int((bins == 3).sum()), 5)        # the short bin gives all it has
        self.assertTrue(all(int((bins == q).sum()) >= 6 for q in range(3)))

    def test_parse_sampler_and_shards(self):
        self.assertEqual(fss.parse_sampler("lmd-euler:1,32"), ("lmd", "euler", [1, 32]))
        self.assertEqual(fss.parse_sampler("fm-map:4"), ("fm", "map", [4]))
        with self.assertRaises(ValueError):
            fss.parse_sampler("fm-heun:1")
        tasks = list("abcdefg")
        shards = [fss.shard_tasks(tasks, f"{i}/3") for i in range(3)]
        self.assertEqual(sorted(sum(shards, [])), tasks)


if __name__ == "__main__":
    unittest.main()
