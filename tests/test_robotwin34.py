"""RoboTwin in the 34-D layout of the FlexPi pretrain previews (configs/data/robotwin34.yaml): the
joint-delta transform, the scatter/pad chain and its deploy inverse, and padded action channels held
at 0 through flow-map training and sampling."""
import json
import os
from types import SimpleNamespace

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from experiments.robotwin.flexpi_policy.deploy_policy import WorldActionRobotWinPolicy
from flexpi.datasets.lerobot.transforms.relative_joint_action import RelativeJointAction
from flexpi.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from test_flowmap import batch, tiny_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOINTS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
SLOTS = [20, 21, 22, 23, 24, 25, 18, 27, 28, 29, 30, 31, 32, 19]


def _window(seed=0, t_obs=33, t_act=32):
    gen = torch.Generator().manual_seed(seed)
    state = torch.randn(t_obs, 14, generator=gen)
    action = torch.randn(t_act, 14, generator=gen)
    return state, action


def test_relative_joint_action_roundtrip():
    state, action = _window()
    tr = RelativeJointAction(JOINTS)
    out = tr.forward({"state": {"default": state.clone()}, "action": {"default": action.clone()}})
    rel = out["action"]["default"]
    torch.testing.assert_close(rel[:, JOINTS], action[:, JOINTS] - state[0, JOINTS])
    assert torch.equal(rel[:, [6, 13]], action[:, [6, 13]])               # grippers absolute
    assert torch.equal(out["state"]["default"], state)                       # state stays absolute
    # Deploy inverts with the observed state alone (a one-frame window).
    back = tr.backward({"state": {"default": state[:1].clone()}, "action": {"default": rel.clone()}})
    torch.testing.assert_close(back["action"]["default"], action)
    only_state = {"state": {"default": state.clone()}}
    assert tr.forward(only_state) is only_state
    with pytest.raises(ValueError, match="state"):
        tr.backward({"action": {"default": rel}})


def _processor(tmp_path):
    cfg = OmegaConf.create({"data": OmegaConf.load(os.path.join(ROOT, "configs", "data", "robotwin34.yaml"))})
    proc = instantiate(cfg.data.train.processor)
    state, action = _window(1)
    rel = RelativeJointAction(JOINTS).forward(
        {"state": {"default": state}, "action": {"default": action.clone()}})["action"]["default"]

    def block(x, steps):
        q01, q99 = x.quantile(.01, 0), x.quantile(.99, 0)
        stats = dict(min=x.min(0).values, max=x.max(0).values, q01=q01, q99=q99, mean=x.mean(0), std=x.std(0))
        out = {f"global_{k}": v.tolist() for k, v in stats.items()}
        out.update({f"stepwise_{k}": [v.tolist()] * steps for k, v in stats.items()})
        return out
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({"state": {"default": block(state, 1)}, "action": {"default": block(rel, 32)}}))
    proc.set_normalizer_from_stats(load_dataset_stats_from_json(str(path)))
    return proc, state, action


def test_robotwin34_chain_and_deploy_inverse(tmp_path):
    proc, state, action = _processor(tmp_path)
    assert proc.action_norm_clamp == float("inf")
    b = proc.action_state_transform({"state": {"default": state.clone()}, "action": {"default": action.clone()}})
    b = proc.normalizer.forward(b)
    b = proc.action_state_merger.forward(b)
    a34, pad = b["action"], b["action_dim_is_pad"]
    assert a34.shape == (32, 34) and b["state"].shape == (33, 34)
    expected_pad = torch.ones(34, dtype=torch.bool)
    expected_pad[SLOTS] = False
    assert torch.equal(pad, expected_pad) and torch.equal(b["state_dim_is_pad"], expected_pad)
    assert not bool(a34[:, pad].any())
    # The served inverse: gather 34 -> 14, denormalize, add the observed state back to the joints.
    fake = SimpleNamespace(processor=proc)
    raw = WorldActionRobotWinPolicy._denormalize_action(fake, a34, state[0].numpy())
    torch.testing.assert_close(torch.from_numpy(raw[0]), action, rtol=1e-5, atol=1e-5)


def _pad_batch(pad_ids=(0, 1)):
    data = batch()
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, list(pad_ids)] = True
    data["action_dim_is_pad"] = mask
    data["action"][:, :, list(pad_ids)] = 0.0       # the scatter writes exact zeros there
    return data, mask


def test_flowmap_loss_ignores_padded_channels():
    for objective in ("lsd", "lmd"):
        model = tiny_model(("action", "video"), objective=objective)
        if objective == "lmd":
            from flexpi.models.helpers.adaptation import clone_teacher
            object.__setattr__(model, "flow_map_teacher", clone_teacher(model).eval().requires_grad_(False))
        data, mask = _pad_batch()
        torch.manual_seed(5)
        loss, _ = model.training_loss(data)
        # Noise on the padded channels must not reach the state, the target or the loss.
        other = dict(data)
        other["action"] = data["action"].clone()
        other["action"][:, :, :2] = 7.0                  # not a valid scatter output, but masked anyway
        torch.manual_seed(5)
        loss_other, _ = model.training_loss(other)
        assert torch.equal(loss, loss_other), objective
        assert model._action_dim_mask_trained is True


@pytest.mark.parametrize("streams", [("action",), ("action", "video")])   # KV-cache path, joint path
def test_flowmap_sampler_holds_padded_channels_at_zero(streams):
    data = batch(b=1)
    model = tiny_model(streams).eval()
    with torch.no_grad():                               # a trained-looking Δ path, so jumps differ from Euler
        for expert in (model.action_expert, model.video_expert):
            expert.time_embedding_delta[-1].weight.normal_(std=.05)
    model._encode_input_image_latents_tensor = lambda **kw: data["first_frame_latents"]
    model.dino_encoder.encode_video = lambda *a, **kw: data["dino_features"][:, :, :1]
    model._encode_first_frame_pointmap_raw = lambda **kw: data["pointmap_raw"][:, :, :1]
    pad = torch.zeros(8, dtype=torch.bool)
    pad[[0, 1]] = True
    model.set_action_dim_mask(pad)
    for k in (1, 2):
        out = model.infer_action(input_image=torch.zeros(1, 3, 64, 64), action_horizon=4, num_video_frames=5,
                                 context=data["context"], context_mask=data["context_mask"], per_cam_depth={},
                                 num_inference_steps=k, seed=123)
        assert out["action"].shape == (4, 8)
        assert not bool(out["action"][:, :2].any()) and bool(out["action"][:, 2:].abs().sum() > 0)
