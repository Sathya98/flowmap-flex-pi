"""flow_map.delta_scale (the Δ embedding's sinusoid input per unit sigma) and flow_map.weight_lr_mult
(the learned time loss weight's own AdamW group), the two LSD stability fixes carried over from the
diffsynth WM and FLUX ports (notes/diffsynth-lsd-instability-analysis.md, F1 and the learned weight at
its own lr)."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flexpi.models.helpers.flowmap import FlowMapConfig
from flexpi.trainer import Wan22Trainer
from test_flowmap import batch, tiny_model


def _experts(model):
    return model.action_expert, model.video_expert


def _randomize_delta(model, seed=3):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for expert in _experts(model):
            for p in expert.time_embedding_delta.parameters():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * .1)


def test_config_validation():
    assert FlowMapConfig().delta_scale == 1000.0 and FlowMapConfig().weight_lr_mult == 1.0
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError, match="delta_scale"):
            FlowMapConfig(enabled=True, objective="lsd", delta_scale=bad)
        with pytest.raises(ValueError, match="weight_lr_mult"):
            FlowMapConfig(enabled=True, objective="lsd", weight_lr_mult=bad)
    # The multiplier needs the learned weight: LSD has it by default, LMD only with the distill flag.
    with pytest.raises(ValueError, match="weight_lr_mult"):
        FlowMapConfig(enabled=True, objective="lsd", learned_time_weighting=False, weight_lr_mult=100.0)
    with pytest.raises(ValueError, match="weight_lr_mult"):
        FlowMapConfig(enabled=True, objective="lmd", weight_lr_mult=100.0)
    FlowMapConfig(enabled=True, objective="lmd", distill_learned_time_weighting=True, weight_lr_mult=100.0)


def test_delta_scale_reads_delta_at_its_scale_and_cuts_the_derivative():
    """f_10(Δ) = f_1000(Δ/100) for the same weights, so d f_10/dΔ is 1/100 of f_1000's slope there;
    Δ = 0 (the diagonal) is the same at every scale."""
    m10 = tiny_model(delta_scale=10.0)
    m1000 = tiny_model()
    m10.load_state_dict(m1000.state_dict())
    for expert in _experts(m10) + _experts(m1000):
        expert.double()
    _randomize_delta(m10)
    _randomize_delta(m1000)
    s = torch.tensor([800., 300., 975.], dtype=torch.float64)          # timestep units (sigma·1000)
    delta = torch.tensor([-400., -50., -975.], dtype=torch.float64)
    for e10, e1000 in zip(_experts(m10), _experts(m1000)):
        assert e10.time_delta_gain == .01 and e1000.time_delta_gain == 1.0
        torch.testing.assert_close(e10.embed_time(s, delta), e1000.embed_time(s, delta / 100), rtol=1e-12, atol=1e-12)
        assert torch.equal(e10.embed_time(s, torch.zeros_like(s)), e1000.embed_time(s, torch.zeros_like(s)))
        assert torch.equal(e10.embed_time(s, None), e1000.embed_time(s))
        _, d10 = torch.func.jvp(lambda z: e10.embed_time(s, z), (delta,), (torch.ones_like(delta),))
        _, d1000 = torch.func.jvp(lambda z: e1000.embed_time(s, z), (delta / 100,), (torch.ones_like(delta),))
        torch.testing.assert_close(d10, d1000 / 100, rtol=1e-10, atol=1e-14)


def test_untrained_delta_path_is_the_single_time_model_at_any_scale():
    m10 = tiny_model(delta_scale=10.0)
    m1000 = tiny_model()
    m10.load_state_dict(m1000.state_dict())
    s = torch.tensor([800., 300.])
    delta = torch.tensor([-400., -50.])
    for e10, e1000 in zip(_experts(m10), _experts(m1000)):
        assert torch.equal(e10.embed_time(s, delta), e1000.embed_time(s, delta))
        assert torch.equal(e10.embed_time(s, delta), e10.embed_time(s))


def test_lsd_trains_at_delta_scale_10():
    torch.manual_seed(7)
    model = tiny_model(("action", "video"), delta_scale=10.0)
    loss, _ = model.training_loss(batch())
    loss.backward()
    for expert in _experts(model):
        grad = expert.time_embedding_delta[0].weight.grad
        assert grad is not None and bool(torch.isfinite(grad).all())


def test_checkpoint_refuses_a_delta_scale_mismatch():
    model = tiny_model(delta_scale=10.0)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.pt"
        model.save_checkpoint(path)
        assert torch.load(path, weights_only=True)["flow_map"]["delta_scale"] == 10.0
        tiny_model(delta_scale=10.0).load_checkpoint(path)
        with pytest.raises(ValueError, match="delta_scale"):
            tiny_model().load_checkpoint(path)
        # A checkpoint from before the knob existed trained at 1000.
        payload = torch.load(path, weights_only=True)
        del payload["flow_map"]["delta_scale"]
        torch.save(payload, path)
        tiny_model().load_checkpoint(path)
        with pytest.raises(ValueError, match="delta_scale"):
            tiny_model(delta_scale=10.0).load_checkpoint(path)


def _groups(model, lr=1e-5):
    return Wan22Trainer._optimizer_param_groups(SimpleNamespace(learning_rate=lr), model)


def test_weight_lr_group_lsd_and_lmd():
    for options in (dict(objective="lsd"), dict(objective="lmd", distill_learned_time_weighting=True)):
        plain = tiny_model(**options)
        trainable = [p for p in plain.parameters() if p.requires_grad]
        assert _groups(plain) == trainable         # multiplier 1: one group, as before
        model = tiny_model(weight_lr_mult=500.0, **options)
        rest, weight = _groups(model)
        weight_params = list(model.flow_map_loss_weight.parameters())
        assert [id(p) for p in weight["params"]] == [id(p) for p in weight_params]
        assert weight["lr"] == pytest.approx(5e-3) and weight["weight_decay"] == 0.0
        assert "lr" not in rest and "weight_decay" not in rest
        assert {id(p) for p in rest["params"]} | {id(p) for p in weight_params} == \
            {id(p) for p in model.parameters() if p.requires_grad}


def test_weight_group_follows_warmup_and_cosine():
    model = tiny_model(weight_lr_mult=500.0)
    lr = 1e-5
    optimizer = torch.optim.AdamW(_groups(model, lr), lr=lr, weight_decay=1e-2)
    trainer = SimpleNamespace(optimizer=optimizer, learning_rate=lr)
    scheduler = Wan22Trainer._build_scheduler(trainer, total_train_steps=100, warmup_steps=10)
    ratios = []
    for _ in range(60):
        optimizer.step()
        scheduler.step()
        ratios.append(optimizer.param_groups[1]["lr"] / optimizer.param_groups[0]["lr"])
    assert optimizer.param_groups[1]["weight_decay"] == 0.0 and optimizer.param_groups[0]["weight_decay"] == 1e-2
    # Proportional through warmup and the cosine, until the shared eta_min floor pulls the ratio down at the end.
    assert all(r == pytest.approx(500.0, rel=1e-2) for r in ratios[:50])
