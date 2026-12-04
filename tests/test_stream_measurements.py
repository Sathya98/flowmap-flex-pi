"""scripts/stream_measurements.py on the tiny CPU FlexPi (faster-wams notes/flexpi-flowmap-streams.md §9)."""
import math
import unittest

import torch

from scripts.stream_measurements import (STREAMS, measure_gradients, measure_recoverability, midpoint, param_groups,
                                         phi)
from test_flowmap import batch, tiny_model

ALL = ('action', 'video', 'dino', 'pointmap')


class StreamMeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(3)
        self.model = tiny_model(ALL, objective='lsd', time_sampling='uniform_jump', grid_steps=(1,), grid_fraction=.5)
        self.samples = [batch(b=2), batch(b=2)]

    def test_recoverability_tables(self):
        res = measure_recoverability(self.model, self.samples, grid=(.1, .5, .9), log=lambda *_: None)
        conds = res['conditions']
        self.assertEqual(set(conds), {'shared', 'fm_path', 'isolated', 'others_clean'})
        for cond, tab in conds.items():
            self.assertEqual(set(tab), set(STREAMS), cond)
            for n, entries in tab.items():
                self.assertEqual(len(entries), 3)
                for e in entries:
                    self.assertTrue(math.isfinite(e['v_mse']) and math.isfinite(e['r2']), (cond, n, e))
        self.assertEqual(len(conds['shared']['action'][0]['action_step_r2']), 4)
        # fm_path puts each stream at its FM shift; isolated / others_clean at the clock itself
        k = res['shifts']['video']
        self.assertAlmostEqual(conds['fm_path']['video'][1]['sigma'], phi(.5, k), places=5)
        self.assertAlmostEqual(conds['isolated']['video'][1]['sigma'], .5, places=6)

    def test_equal_shifts_make_fm_path_the_shared_law(self):
        for n in STREAMS:
            getattr(self.model, f'train_{n}_scheduler').shift = 1.0
        res = measure_recoverability(self.model, self.samples[:1], grid=(.3, .7), log=lambda *_: None)
        for n in STREAMS:
            for a, b in zip(res['conditions']['shared'][n], res['conditions']['fm_path'][n]):
                self.assertAlmostEqual(a['v_mse'], b['v_mse'], places=6)

    def test_per_stream_gradients_add_up_to_the_joint_gradient(self):
        # One backward per stream with the other lambdas at 0 and the same random draws: their sum must be the
        # gradient of the full loss (time weight held at 0 in both).
        from scripts.stream_measurements import ZeroWeight
        from flexpi.models.helpers.flowmap_training import training_loss
        model, sample = self.model, self.samples[0]
        groups = param_groups(model)
        rows, cos_rows = measure_gradients(model, [sample], branches=('lsd_diag',), log=lambda *_: None)
        self.assertEqual({r['stream'] for r in rows}, set(STREAMS))
        self.assertTrue(cos_rows and all(v is None or math.isfinite(v) for c in cos_rows for v in c['cos'].values()))
        # one-way attention: the visual losses send no gradient into the action expert
        # (only the action loss reaches the action expert, so every pair there has a zero side), while the action
        # loss does reach the trunk (through the visual keys/values in the joint layers)
        action_cos = [c['cos'] for c in cos_rows if c['params'] == 'action'][0]
        self.assertTrue(all(v is None for v in action_cos.values()), action_cos)
        trunk_cos = [c['cos'] for c in cos_rows if c['params'] == 'trunk'][0]
        self.assertIsNotNone(trunk_cos['video|action'])
        self.assertIsNotNone(trunk_cos['video|pointmap'])   # (the tiny model's DINO x0 head is zero-init: no
                                                             # DINO gradient reaches the trunk at init)
        # joint gradient, recomputed with the same seed
        per_stream = {}
        for n in STREAMS:
            for m in STREAMS:
                setattr(model, 'loss_lambda_' + m, 1. if m == n else 0.)
            saved, model.flow_map_loss_weight = model.flow_map_loss_weight, ZeroWeight()
            torch.manual_seed(0)
            loss, _ = training_loss(model, sample, prepared_inputs=model.build_inputs(sample), _self_term='diagonal')
            loss.mean().backward()
            per_stream[n] = {id(p): p.grad.clone() for p in model.parameters() if p.grad is not None}
            model.zero_grad(set_to_none=True)
            model.flow_map_loss_weight = saved
        for m in STREAMS:
            setattr(model, 'loss_lambda_' + m, 1.)
        saved, model.flow_map_loss_weight = model.flow_map_loss_weight, ZeroWeight()
        torch.manual_seed(0)
        loss, _ = training_loss(model, sample, prepared_inputs=model.build_inputs(sample), _self_term='diagonal')
        loss.mean().backward()
        model.flow_map_loss_weight = saved
        for p in model.parameters():
            if p.grad is None:
                continue
            total = sum(per_stream[n].get(id(p), torch.zeros_like(p.grad)) for n in STREAMS)
            torch.testing.assert_close(total, p.grad, atol=1e-5, rtol=1e-4)
        # the norms measure_gradients reported match the separate passes
        for r in rows:
            sq = {}
            for pid, g in per_stream[r['stream']].items():
                if pid in groups:
                    sq[groups[pid]] = sq.get(groups[pid], 0.) + float(g.square().sum())
            self.assertAlmostEqual(r['total_norm'], math.sqrt(sum(sq.values())), places=4)
        # lambdas and the learned weight are restored
        self.assertTrue(all(getattr(model, 'loss_lambda_' + n) == 1. for n in STREAMS))
        self.assertNotIsInstance(model.flow_map_loss_weight, ZeroWeight)

    def test_all_branches_run(self):
        rows, _ = measure_gradients(self.model, self.samples[:1], log=lambda *_: None)
        self.assertEqual({(r['branch'], r['stream']) for r in rows},
                         {(b, n) for b in ('fm', 'lsd_diag', 'lsd_off') for n in STREAMS})
        self.assertTrue(all(math.isfinite(r['total_norm']) and r['total_norm'] > 0 for r in rows))
        groups = {g for r in rows for g in r['norm']}
        self.assertTrue({'trunk_joint', 'action_joint', 'dino_io'} <= groups, groups)

    def test_midpoint(self):
        entries = [dict(sigma=s, r2=r) for s, r in ((.1, .9), (.3, .7), (.5, .3), (.9, 0.))]
        self.assertAlmostEqual(midpoint(entries), .4, places=6)
        self.assertIsNone(midpoint([dict(sigma=.1, r2=.9), dict(sigma=.9, r2=.8)]))


if __name__ == '__main__':
    unittest.main()
