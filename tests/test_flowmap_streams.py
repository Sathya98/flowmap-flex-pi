"""Stream disentangling switches (faster-wams notes/flexpi-flowmap-streams.md F1-F4) on the tiny CPU FlexPi.

F1 stream_shifts (per-stream schedules on a shared clock), F2 diagonal_law fm (the FM loss on the model's
diagonal), F3 stream_weighting per_stream (one learned log-variance per stream), F4 terminal_sigma (clean-sample
units below tau). Gates: unit shifts are bit-identical to the joint clock (G1); with the FM shifts and an untrained
Δ path the flow-map sampler is the FM joint sampler (G2); AD and FD per-stream derivatives agree (G3); the FM
diagonal is _base_training_loss (F2 gate).
"""
import copy
import math
import tempfile
import unittest
from pathlib import Path

import torch

from flexpi.models.helpers.flowmap import FlowMapConfig
from flexpi.models.helpers.flowmap_training import predict_streams, training_loss
from test_flowmap import batch, tiny_model

ALL = ('action', 'video', 'dino', 'pointmap')
FM_SHIFTS = dict(video=6., dino=6., pointmap=6., action=1.)


def set_fm_shifts(model, shifts=FM_SHIFTS):
    """Train and infer schedulers at the given shifts (the preview's FM shifts by default)."""
    for name, k in shifts.items():
        for kind in ('train', 'infer'):
            scheduler = getattr(model, f'{kind}_{name}_scheduler')
            scheduler.shift = float(k)
            scheduler._y_min, scheduler._weight_norm_const = scheduler._precompute_training_weight_stats()
    return model


def run(model, data, term, seed=0, **kwargs):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    loss, metrics = training_loss(model, data, prepared_inputs=data, _self_term=term, **kwargs)
    loss.mean().backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), metrics, grads


def sample(model, data, k, seed=123):
    model._encode_input_image_latents_tensor = lambda **kw: data['first_frame_latents']
    model.dino_encoder.encode_video = lambda *a, **kw: data['dino_features'][:, :, :1]
    model._encode_first_frame_pointmap_raw = lambda **kw: data['pointmap_raw'][:, :, :1]
    return model.infer_action(input_image=torch.zeros(1, 3, 64, 64), action_horizon=4, num_video_frames=5,
                              context=data['context'], context_mask=data['context_mask'], per_cam_depth={},
                              num_inference_steps=k, seed=seed, return_stream_latents=True)


class StreamSwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model(self, streams=ALL, **options):
        torch.manual_seed(5)
        options.setdefault('time_sampling', 'uniform_jump')
        return tiny_model(streams, **options)

    def test_config_validation(self):
        good = dict(enabled=True, streams=ALL, objective='lsd')
        FlowMapConfig(**good, stream_shifts='fm', diagonal_law='fm', stream_weighting='per_stream',
                      terminal_sigma={'action': .05})
        for bad in (dict(stream_shifts={'action': 1.}),                       # misses visual streams
                    dict(stream_shifts='other'),
                    dict(stream_shifts=dict(FM_SHIFTS, video=0.)),
                    dict(stream_shifts='fm', schedule_shift=2.),
                    dict(diagonal_law='sometimes'),
                    dict(stream_weighting='per_stream', learned_time_weighting=False),
                    dict(terminal_sigma={'action': 0.}),
                    dict(terminal_sigma={'video': .1}, streams=('action',))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                FlowMapConfig(**{**good, **bad})
        with self.assertRaises(ValueError):
            FlowMapConfig(enabled=True, streams=ALL, objective='pfmm', stream_shifts='fm')
        with self.assertRaises(ValueError):
            FlowMapConfig(enabled=True, streams=ALL, objective='lmd', diagonal_law='fm')

    def test_unit_shifts_are_bit_identical(self):
        """G1: every stream at shift 1 on the clock is today's joint path, losses, gradients and samples."""
        data = batch()
        model = self.model()
        for term in ('diagonal', 'offdiagonal'):
            model.flow_map.stream_shifts = None
            base = run(model, data, term)
            model.flow_map.stream_shifts = {name: 1. for name in ALL}
            unit = run(model, data, term)
            with self.subTest(term=term):
                self.assertTrue(torch.equal(base[0], unit[0]))
                self.assertEqual(base[1], unit[1])
                self.assertEqual(set(base[2]), set(unit[2]))
                for name in base[2]:
                    self.assertTrue(torch.equal(base[2][name], unit[2][name]), name)
        one = batch(b=1)
        model.eval()
        for k in (1, 2):
            model.flow_map.stream_shifts = None
            a = sample(model, one, k)
            model.flow_map.stream_shifts = {name: 1. for name in ALL}
            b = sample(model, one, k)
            for key in a:
                self.assertTrue(torch.equal(a[key], b[key]), (k, key))

    def test_fm_shift_sampler_is_the_fm_joint_sampler(self):
        """G2: FM shifts on the clock + an untrained Δ path = the FM joint sampler at the same K."""
        one = batch(b=1)
        for streams in (ALL, ('action',)):          # joint denoising, and the action-only KV-cache path
            model = set_fm_shifts(self.model(streams, stream_shifts='fm')).eval()
            for k in (1, 2, 4):
                with self.subTest(streams=streams, k=k):
                    flow = sample(model, one, k)
                    model.flow_map.enabled = False
                    try:
                        fm = sample(model, one, k)
                    finally:
                        model.flow_map.enabled = True
                    for key in flow:
                        torch.testing.assert_close(flow[key], fm[key], rtol=0, atol=0)
            # And with shift 1 everywhere the flow-map sampler is NOT the FM sampler (the check above is real).
        model = set_fm_shifts(self.model(ALL)).eval()
        flow = sample(model, one, 2)
        model.flow_map.enabled = False
        fm = sample(model, one, 2)
        self.assertFalse(torch.equal(flow['video_latents'], fm['video_latents']))

    def test_ad_matches_fd_along_shifted_schedules(self):
        """G3: the per-stream temporal derivative through the schedules, forward AD vs central differences."""
        data = batch()
        model = set_fm_shifts(self.model(stream_shifts='fm', learned_time_weighting=False))
        times = (torch.tensor([1., .6]), torch.tensor([.3, .25]))
        noise = {'video': torch.randn(2, 4, 2, 4, 4), 'dino': torch.randn(2, 8, 2, 4, 1),
                 'pointmap': torch.randn(2, 4, 2, 4, 4), 'action': torch.randn(2, 4, 8)}
        out = {}
        for method in ('ad', 'central_fd'):
            model.flow_map.dt_method = method
            torch.manual_seed(0)
            _, out[method] = training_loss(model, data, prepared_inputs=data, times=times, noise=noise,
                                           _self_term='offdiagonal')
        for name in ALL:
            a, f = out['ad']['loss_flowmap_' + name], out['central_fd']['loss_flowmap_' + name]
            self.assertLess(abs(a - f), 2e-3 * max(abs(a), 1e-6), name)

    def test_fm_diagonal_is_the_fm_loss(self):
        """F2 gate: diagonal_law fm = _base_training_loss with the same seed (flex off, Δ untrained)."""
        data = batch()
        model = set_fm_shifts(self.model(diagonal_law='fm'))
        model._batch_flex = None
        model.zero_grad(set_to_none=True)
        torch.manual_seed(11)
        base, parts = model._base_training_loss(data)
        base.backward()
        base_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        loss, metrics, grads = run(model, data, 'diagonal', seed=11)
        torch.testing.assert_close(loss.mean(), base.detach(), rtol=1e-5, atol=1e-7)
        for name in ALL:
            torch.testing.assert_close(torch.tensor(metrics['loss_diagonal_' + name]),
                                       torch.tensor(parts['loss_' + name]), rtol=1e-5, atol=1e-7)
        self.assertEqual(set(grads), set(base_grads))
        for name in grads:
            torch.testing.assert_close(grads[name], base_grads[name], rtol=1e-4, atol=1e-6)

    def test_fm_diagonal_branch_keys_and_weights(self):
        """The FM diagonal reports the off-diagonal's metric keys and never touches the learned weights."""
        data = batch()
        model = set_fm_shifts(self.model(stream_shifts='fm', diagonal_law='fm', stream_weighting='per_stream'))
        _, diag_metrics, grads = run(model, data, 'diagonal')
        self.assertFalse(any(n.startswith('flow_map_loss_weight') for n in grads))
        self.assertEqual(diag_metrics['self_diagonal_fraction'], 1.)
        _, off_metrics, grads = run(model, data, 'offdiagonal')
        self.assertEqual(set(diag_metrics), set(off_metrics))
        for name in ALL:
            self.assertIn(f'flow_map_loss_weight.weights.{name}.weight', grads)
        # the mixed (trainer-style) call works and is finite
        mixed = dict(data, _flowmap_diagonal_mask=torch.tensor([True, False]))
        loss, metrics = training_loss(model, mixed, prepared_inputs=data)
        self.assertTrue(math.isfinite(float(loss)))

    def test_per_stream_weights_normalise_each_stream(self):
        """F3: sum_i exp(-w_i) L_i + w_i, each stream at its own weight."""
        data = batch()
        model = self.model(stream_weighting='per_stream', stream_weight_input='none')
        logvars = dict(video=.3, dino=-.7, pointmap=1.1, action=-.2)
        with torch.no_grad():
            for name, value in logvars.items():
                model.flow_map_loss_weight.weights[name].logvar.fill_(value)
        weighted, _, grads = run(model, data, 'offdiagonal')
        for name in ALL:
            self.assertIn(f'flow_map_loss_weight.weights.{name}.logvar', grads)
        with torch.no_grad():
            for name in ALL:
                model.flow_map_loss_weight.weights[name].logvar.zero_()
        raw, metrics, _ = run(model, data, 'offdiagonal')
        expected = sum(math.exp(-v) * metrics['loss_flowmap_' + n] + v for n, v in logvars.items())
        self.assertAlmostEqual(float(weighted.mean()), expected, places=5)
        self.assertAlmostEqual(float(raw.mean()), sum(metrics['loss_flowmap_' + n] for n in ALL), places=5)

    def test_stream_weight_scale_sets_the_weighted_terms(self):
        """c * (exp(-w_i) L_i + w_i): the same weights, each weighted term at c times its value."""
        data = batch()
        logvars = dict(video=.3, dino=-.7, pointmap=1.1, action=-.2)
        results = {}
        for scale in (1., .05):
            torch.manual_seed(0)
            model = self.model(stream_weighting='per_stream', stream_weight_input='none', stream_weight_scale=scale)
            with torch.no_grad():
                for name, value in logvars.items():
                    model.flow_map_loss_weight.weights[name].logvar.fill_(value)
            torch.manual_seed(1)
            results[scale] = run(model, data, 'offdiagonal')
        (plain, plain_metrics, plain_grads), (scaled, metrics, grads) = results[1.], results[.05]
        torch.testing.assert_close(scaled, .05 * plain, rtol=1e-5, atol=1e-8)
        for name in ALL:
            self.assertAlmostEqual(metrics['loss_flowmap_' + name], plain_metrics['loss_flowmap_' + name], places=6)
            key = f'flow_map_loss_weight.weights.{name}.logvar'
            torch.testing.assert_close(grads[key], .05 * plain_grads[key], rtol=1e-4, atol=1e-9)
        with self.assertRaises(ValueError):
            self.model(stream_weight_scale=.05)
        with self.assertRaises(ValueError):
            self.model(stream_weighting='per_stream', stream_weight_scale=0.)

    def test_terminal_sigma_scales_the_end_of_the_jump(self):
        """F4: residual x min(1, sigma(t)/tau), on the stream's own schedule."""
        data = batch(b=3)
        times = (torch.tensor([1., .9, .5]), torch.tensor([.02, .3, .1]))
        noise = {'action': torch.randn(3, 4, 8)}
        for shifts in (None, {'action': 3.}):
            model = self.model(('action',), learned_time_weighting=False, stream_shifts=shifts)
            torch.manual_seed(0)
            plain, _ = training_loss(model, data, prepared_inputs=data, times=times, noise=noise,
                                     _self_term='offdiagonal')
            model.flow_map.terminal_sigma = {'action': .2}
            torch.manual_seed(0)
            capped, _ = training_loss(model, data, prepared_inputs=data, times=times, noise=noise,
                                      _self_term='offdiagonal')
            end = times[1] if shifts is None else 3 * times[1] / (1 + 2 * times[1])
            torch.testing.assert_close(capped, plain * (end / .2).clamp(max=1) ** 2, rtol=1e-5, atol=1e-8)

    def test_guards(self):
        data = batch(b=1)
        model = set_fm_shifts(self.model(stream_shifts='fm')).eval()
        s = torch.ones(1)
        with self.assertRaises(ValueError):       # a caller cannot step every stream on the clock by accident
            predict_streams(model, {n: None for n in ALL}, s, s * 0, data['context'], data['context_mask'],
                            True, ALL)
        with self.assertRaises(ValueError):       # sigma_shift cannot override per-stream schedules
            model._flowmap_nodes(2, 3.)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'ckpt.pt'
            model.save_checkpoint(path)
            self.assertEqual(torch.load(path)['flow_map_stream_shifts'], FM_SHIFTS)
            other = self.model()
            with self.assertRaises(ValueError):   # trained on per-stream shifts, configured on the clock
                other.load_checkpoint(path)
            same = set_fm_shifts(self.model(stream_shifts='fm'))
            same.load_checkpoint(path)

    def test_all_switches_optimize(self):
        torch.manual_seed(7)
        model = set_fm_shifts(self.model(stream_shifts='fm', diagonal_law='fm', stream_weighting='per_stream',
                                         terminal_sigma={'action': .05, 'video': .07}, grid_steps=(1, 2),
                                         grid_fraction=.75))
        data = batch()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
        raw = []
        for step in range(12):
            torch.manual_seed(321)
            optimizer.zero_grad()
            mixed = dict(data, _flowmap_diagonal_mask=torch.tensor([step % 2 == 0, False]))
            loss, metrics = model.training_loss(mixed)
            raw.append(metrics['loss_unweighted'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            self.assertTrue(math.isfinite(float(loss)))
        self.assertLess(raw[-2], raw[0])

    def flex_flags(self, model):
        """Two samples in different regimes, cross-modal prediction on (the released recipe)."""
        from flexpi.models.helpers.flex_joint import FlexBatchFlags
        t = lambda *v: torch.tensor(v, dtype=torch.bool, device=model.device)
        return FlexBatchFlags(present_v=t(True, False), present_d=t(False, True), present_p=t(True, True),
                              j_v=t(True, False), j_d=t(False, True), j_p=t(True, False),
                              cm_v=True, cm_d=True, cm_p=True)

    def test_fm_diagonal_is_the_fm_loss_under_flex(self):
        """F2 under flex-joint (stream dropout, cross-modal prediction on): still _base_training_loss."""
        data = batch()
        model = set_fm_shifts(self.model(diagonal_law='fm'))
        model._batch_flex = self.flex_flags(model)
        try:
            model.zero_grad(set_to_none=True)
            torch.manual_seed(11)
            base, parts = model._base_training_loss(data)
            base.backward()
            base_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            loss, metrics, grads = run(model, data, 'diagonal', seed=11)
        finally:
            model._batch_flex = None
        torch.testing.assert_close(loss.mean(), base.detach(), rtol=1e-5, atol=1e-7)
        for name in ALL:
            torch.testing.assert_close(torch.tensor(metrics['loss_diagonal_' + name]),
                                       torch.tensor(parts['loss_' + name]), rtol=1e-5, atol=1e-7)
        self.assertEqual(set(grads), set(base_grads))
        for name in grads:
            torch.testing.assert_close(grads[name], base_grads[name], rtol=1e-4, atol=1e-6)
        # The regime reached the network: full joint gives another loss on the same draws.
        full, _, _ = run(model, data, 'diagonal', seed=11)
        self.assertGreater(float((full.mean() - loss.mean()).abs()), 1e-6)

    def test_bimodal_streams_recipe_optimizes_under_flex(self):
        """configs/flowmap_robotwin_preview_lsd_bimodal_v2_streams: per-stream shifts, FM diagonal, per-stream
        weights, 90% grid (1, 2), flex-joint regimes drawn per sample."""
        torch.manual_seed(7)
        model = set_fm_shifts(self.model(stream_shifts='fm', diagonal_law='fm', stream_weighting='per_stream',
                                         grid_steps=(1, 2), grid_fraction=.9))
        fj = model.flex_joint
        fj.enabled = True
        for name in ('video', 'dino', 'pointmap'):
            setattr(fj, 'p_present_' + name, .5)
            setattr(fj, 'cross_modal_predict_' + name, True)
        fj.p_jv = fj.p_jd = fj.p_jp = .5
        data = batch()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
        seen = set()
        for step in range(8):
            optimizer.zero_grad()
            mixed = dict(data, _flowmap_diagonal_mask=torch.tensor([step % 2 == 0, False]))
            loss, metrics = model.training_loss(mixed)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            self.assertTrue(math.isfinite(float(loss)))
            seen |= set(metrics)
        self.assertIsNone(model._batch_flex)
        for name in ALL:
            self.assertIn('time_logvar_' + name, seen)
            self.assertIn('loss_flowmap_' + name, seen)
            self.assertIn('loss_diagonal_' + name, seen)


if __name__ == '__main__':
    unittest.main(verbosity=2)
