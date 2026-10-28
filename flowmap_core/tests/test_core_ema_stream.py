"""EvaluationEMA's side-stream snapshot (``copy_stream=True``): the same shadows as the default snapshot."""
import pytest
import torch
from torch import nn

from flowmap_core.ema import EvaluationEMA


def _model(device):
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).to(device)


def _run(device, updates=6):
    """Two EMAs of one model trained by SGD: default snapshot vs side stream fenced before each step."""
    model = _model(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    plain, side = EvaluationEMA(model, (0.9, 0.99)), EvaluationEMA(model, (0.9, 0.99), copy_stream=True)
    x = torch.randn(64, 256, device=device)
    for _ in range(updates):
        plain.update(model)
        side.update(model)
        for _ in range(4):  # queue work after the snapshot, as the next microsteps do
            model(x).square().mean().backward()
        side.fence()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return plain, side


def test_copy_stream_on_cpu_is_the_default_path():
    plain, side = _run("cpu")
    for decay in (0.9, 0.99):
        for name, value in plain.shadow[decay].items():
            assert torch.equal(value, side.shadow[decay][name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_copy_stream_shadows_bit_identical_on_cuda():
    plain, side = _run("cuda")
    assert side._stream is not None
    for decay in (0.9, 0.99):
        for name, value in plain.shadow[decay].items():
            assert torch.equal(value, side.shadow[decay][name]), name
