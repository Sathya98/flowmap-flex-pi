"""LSD with one learned weight over both branches (Boffi et al. 2025, eq. 19), starting at 0, and the FM diagonal's
bell kept at the ends: flow_map.diagonal_in_weight, shared stream_weight_input none, scheduler loss_weight bell."""
import math
import unittest

import torch

from flexpi.models.helpers.flowmap import FlowMapConfig
from flexpi.models.helpers.flowmap_self import ScalarLossWeight
from flexpi.models.helpers.flowmap_training import training_loss
from test_flowmap import batch, tiny_model
from test_flowmap_streams import ALL, run, set_fm_shifts

RECIPE = dict(stream_shifts='fm', diagonal_law='fm', stream_weighting='shared', stream_weight_input='none',
              diagonal_in_weight=True)


class SharedWeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model(self, **options):
        torch.manual_seed(5)
        options.setdefault('time_sampling', 'uniform_jump')
        return set_fm_shifts(tiny_model(ALL, **options))

    def test_validation(self):
        base = dict(enabled=True, streams=ALL, objective='lsd')
        FlowMapConfig(**base, diagonal_law='fm', diagonal_in_weight=True)
        for bad in (dict(diagonal_law='path', diagonal_in_weight=True),
                    dict(diagonal_law='fm', stream_weighting='per_stream', diagonal_in_weight=True)):
            with self.assertRaises(ValueError):
                FlowMapConfig(**base, **bad)

    def test_shared_scalar_weight_starts_at_zero(self):
        model = self.model(**RECIPE)
        self.assertIsInstance(model.flow_map_loss_weight, ScalarLossWeight)
        self.assertEqual(float(model.flow_map_loss_weight.logvar), 0.)

    def test_diagonal_inside_the_weight(self):
        """exp(-w) L_diag + w with the same w as the off-diagonal; w = 0 leaves the FM diagonal unchanged."""
        data = batch()
        model = self.model(**RECIPE)
        outside = self.model(**dict(RECIPE, diagonal_in_weight=False))
        at_zero, metrics, grads = run(model, data, 'diagonal', seed=11)
        raw, _, raw_grads = run(outside, data, 'diagonal', seed=11)
        torch.testing.assert_close(at_zero, raw)
        self.assertIn('flow_map_loss_weight.logvar', grads)
        self.assertNotIn('flow_map_loss_weight.logvar', raw_grads)
        with torch.no_grad():
            model.flow_map_loss_weight.logvar.fill_(.6)
        weighted, metrics, _ = run(model, data, 'diagonal', seed=11)
        torch.testing.assert_close(weighted, math.exp(-.6) * raw + .6)
        self.assertAlmostEqual(metrics['time_logvar'], .6, places=6)
        _, _, off_grads = run(model, data, 'offdiagonal')
        self.assertIn('flow_map_loss_weight.logvar', off_grads)

    def test_bell_ends_reach_the_fm_diagonal(self):
        """The F2 diagonal reads the schedulers' training_weight: loss_weight bell changes it, ends included."""
        data = batch()
        model = self.model(**RECIPE)
        shifted, _, _ = run(model, data, 'diagonal', seed=3)
        for name in ALL:
            getattr(model, f'train_{name}_scheduler').set_loss_weight('bell')
        bell, _, _ = run(model, data, 'diagonal', seed=3)
        self.assertFalse(torch.allclose(shifted, bell))
        s = model.train_action_scheduler
        self.assertAlmostEqual(float(s.training_weight(torch.tensor(1000.))) / float(s.training_weight(torch.tensor(500.))),
                               math.exp(-.5), places=5)

    def test_recipe_optimizes_under_flex(self):
        torch.manual_seed(7)
        model = self.model(**RECIPE, grid_steps=(1, 2), grid_fraction=.9)
        for name in ALL:
            getattr(model, f'train_{name}_scheduler').set_loss_weight('bell')
        fj = model.flex_joint
        fj.enabled = True
        for name in ('video', 'dino', 'pointmap'):
            setattr(fj, 'p_present_' + name, .5)
            setattr(fj, 'cross_modal_predict_' + name, True)
        fj.p_jv = fj.p_jd = fj.p_jp = .5
        data = batch()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
        for step in range(8):
            optimizer.zero_grad()
            mixed = dict(data, _flowmap_diagonal_mask=torch.tensor([step % 2 == 0, False]))
            loss, metrics = model.training_loss(mixed)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            self.assertTrue(math.isfinite(float(loss)))
            self.assertIn('time_logvar', metrics)
        self.assertNotEqual(float(model.flow_map_loss_weight.logvar), 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
