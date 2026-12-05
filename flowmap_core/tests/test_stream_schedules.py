"""Per-stream schedules on a shared clock (map_residuals(..., schedules=...)), torch only."""
import math
from types import SimpleNamespace

import pytest
import torch

from flowmap_core.flowmap import ShiftSchedule, map_residuals


def cfg(objective="lsd", dt_method="ad"):
    return SimpleNamespace(objective=objective, detach_derivatives=False, dt_method=dt_method, fd_eps=1e-4,
                           lmd_teacher_gradient="detached")


def test_shift_schedule_is_the_fm_shift_law():
    u = torch.linspace(0, 1, 11)
    assert ShiftSchedule(1.0)(u) is u                      # identity, bit for bit
    k = 6.0
    torch.testing.assert_close(ShiftSchedule(k)(u), k * u / (1 + (k - 1) * u), rtol=0, atol=0)
    du = 1e-4
    fd = (ShiftSchedule(k)(u[1:-1] + du) - ShiftSchedule(k)(u[1:-1] - du)) / (2 * du)
    torch.testing.assert_close(ShiftSchedule(k).derivative(u[1:-1]), fd, rtol=1e-3, atol=1e-3)
    with pytest.raises(ValueError):
        ShiftSchedule(0.)


def _linear_flow(rates, schedules):
    """Streams with dx/dsigma = a_i x in their own sigma: the exact map is X = x exp(a_i Delta_i)."""
    def predict(x, s, t):
        out = []
        for xi, a, sch in zip(x, rates, schedules):
            delta = (sch(t) - sch(s)).view(-1, 1)
            out.append(xi * torch.expm1(a * delta) / delta)
        return tuple(out)

    def teacher(x, t):
        return tuple(a * xi for xi, a in zip(x, rates))
    return predict, teacher


@pytest.mark.parametrize("dt_method", ["ad", "central_fd"])
def test_exact_per_stream_map_has_zero_residual(dt_method):
    torch.manual_seed(0)
    x = (torch.randn(5, 3, dtype=torch.float64), torch.randn(5, 2, dtype=torch.float64))
    s = torch.tensor([1., .9, .7, .5, .3], dtype=torch.float64)
    t = torch.tensor([0., .2, .1, .45, .05], dtype=torch.float64)
    schedules = (ShiftSchedule(6.), ShiftSchedule(1.))
    predict, teacher = _linear_flow((-.7, 1.3), schedules)
    residuals = map_residuals(predict, teacher, x, s, t, cfg(dt_method=dt_method), schedules=schedules)
    tol = 1e-10 if dt_method == "ad" else 1e-6
    for r in residuals:
        assert float(r.abs().max()) < tol
    # Reading the same map as if every stream moved on the clock is wrong for the shifted stream.
    wrong = map_residuals(predict, teacher, x, s, t, cfg(dt_method=dt_method))
    assert float(wrong[0].abs().max()) > 1e-2
    assert float(wrong[1].abs().max()) < tol                  # the shift-1 stream is on the clock


def test_identity_schedules_reproduce_the_joint_residual_exactly():
    torch.manual_seed(1)
    w = torch.randn(3, 3)

    def predict(x, s, t):
        return tuple(torch.tanh(xi @ w) * (1 + s.view(-1, 1)) * (2 - t.view(-1, 1)) ** 2 for xi in x)

    def teacher(x, t):
        return predict(x, t, t)
    x = (torch.randn(4, 3), torch.randn(4, 3))
    s = torch.tensor([1., .8, .6, .4])
    t = torch.tensor([0., .5, .1, .39])
    for objective in ("lsd", "lmd"):
        joint = map_residuals(predict, teacher, x, s, t, cfg(objective))
        scheduled = map_residuals(predict, teacher, x, s, t, cfg(objective),
                                  schedules=(ShiftSchedule(1.), ShiftSchedule(1.)))
        for a, b in zip(joint, scheduled):
            assert torch.equal(a, b)


def test_schedules_reject_other_objectives():
    x = (torch.zeros(2, 1),)
    s, t = torch.ones(2), torch.zeros(2)
    with pytest.raises(ValueError):
        map_residuals(lambda *a: x, lambda *a: x, x, s, t, cfg("esd"), schedules=(ShiftSchedule(2.),))
    with pytest.raises(ValueError):
        map_residuals(lambda *a: x, lambda *a: x, x, s, t, cfg(), schedules=(ShiftSchedule(2.),) * 2)
