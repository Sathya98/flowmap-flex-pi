"""FM loss weight over noise level: the default is FlexPi's shifted bell, byte for byte; 'bell' keeps the ends."""
import math
import types

import pytest
import torch

from flexpi.models.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler as S


def _old_weight(sched, t):   # the pre-change training_weight, verbatim
    steps = float(sched.num_train_timesteps)
    y = torch.exp(-2.0 * ((t.to(torch.float32) - (steps / 2.0)) / steps) ** 2)
    return (y - sched._y_min) / (sched._weight_norm_const + sched.eps)


@pytest.mark.parametrize("shift", [1.0, 6.0])
def test_default_is_unchanged(shift):
    s = S(1000, shift=shift)
    assert s.loss_weight == "bell_shifted"
    t = torch.cat([torch.tensor([0.0, 1.0, 500.0, 999.0, 1000.0]), torch.rand(1000) * 1000])
    assert torch.equal(s.training_weight(t), _old_weight(s, t))
    assert float(s.training_weight(torch.tensor(1000.0))) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("shift", [1.0, 6.0])
def test_bell_keeps_the_ends_and_mean_one(shift):
    s = S(1000, shift=shift)
    s.set_loss_weight("bell")
    w_end, w_mid = float(s.training_weight(torch.tensor(1000.0))), float(s.training_weight(torch.tensor(500.0)))
    assert w_end / w_mid == pytest.approx(math.exp(-0.5), rel=1e-5)
    assert float(s.training_weight(torch.tensor(0.0))) == pytest.approx(w_end, rel=1e-5)
    u = (torch.arange(200000, dtype=torch.float64) + 0.5) / 200000   # the sampling distribution of t
    t = (shift * u / (1 + (shift - 1) * u) * 1000).float()
    assert float(s.training_weight(t).double().mean()) == pytest.approx(1.0, rel=2e-3)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        S(1000, shift=1.0).set_loss_weight("uniform")


def test_factory_hook_sets_named_streams_only():
    from flexpi.runtime import apply_scheduler_loss_weights

    model = types.SimpleNamespace(**{f"train_{n}_scheduler": S(1000, shift=1.0) for n in ("video", "action", "dino")})
    apply_scheduler_loss_weights(model, dict(video={"loss_weight": "bell"}, action={"train_shift": 1.0},
                                             dino=None, pointmap={"loss_weight": "bell"}))   # no pointmap scheduler
    assert model.train_video_scheduler.loss_weight == "bell"
    assert model.train_action_scheduler.loss_weight == "bell_shifted"
    assert model.train_dino_scheduler.loss_weight == "bell_shifted"
