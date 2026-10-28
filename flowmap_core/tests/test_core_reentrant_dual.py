"""reentrant_dual_checkpoint, the head-chunked explicit attention JVP and the FSDP2 forward-AD patch."""
import math
import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.autograd import forward_ad as fw

from flowmap_core import attention
from flowmap_core.checkpoint import checkpoint, reentrant_dual_checkpoint
from flowmap_core.fsdp_compat import patch_fsdp2_forward_ad


class Block(nn.Module):
    """Attention + MLP with per-token modulation, the shape of a DiT block; returns (None, x) like FLUX's."""

    def __init__(self, dim=16, heads=4):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x, mod, pe, scale=1.0):
        shift, gain = mod
        h = (1 + gain) * self.norm(x) + shift
        b, n, d = h.shape
        q, k, v = (t.reshape(b, n, self.heads, d // self.heads).transpose(1, 2) for t in self.qkv(h).chunk(3, -1))
        q = q * pe
        a = attention.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        return None, x + scale * (self.out(a) + self.mlp(h))


class Net(nn.Module):
    def __init__(self, wrap, depth=3, dim=16):
        super().__init__()
        self.time = nn.Linear(1, 2 * dim)
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.wrap = wrap

    def forward(self, x, t, pe):
        mod = tuple(m[:, None, :].expand(-1, x.shape[1], -1) for m in self.time(t[:, None]).chunk(2, -1))
        for blk in self.blocks:
            if self.wrap is None:
                _, x = blk(x, mod, pe, scale=0.5)
            else:
                _, x = self.wrap(blk, x, mod, pe, scale=0.5)
        return x


def lsd_like_loss(net, x, t, pe):
    with fw.dual_level():
        out = net(x, fw.make_dual(t, torch.ones_like(t)), pe)
        primal, tangent = fw.unpack_dual(out)
    return primal.square().mean() + (primal * tangent).mean() + tangent.square().mean()


def run_case(wrap, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    net = Net(wrap).to(dtype)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 7, 16, generator=g, dtype=dtype)
    t = torch.rand(2, generator=g, dtype=dtype)
    pe = 1 + 0.1 * torch.randn(1, 1, 7, 4, generator=g, dtype=dtype)
    loss = lsd_like_loss(net, x, t, pe)
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in net.named_parameters()}


@pytest.mark.parametrize("wrap", [checkpoint, reentrant_dual_checkpoint])
def test_checkpoints_match_plain_reverse_over_forward(wrap):
    loss_ref, grads_ref = run_case(None)
    loss, grads = run_case(wrap)
    assert torch.equal(loss, loss_ref)
    for name in grads_ref:
        assert torch.allclose(grads[name], grads_ref[name], rtol=1e-12, atol=1e-14), name


def test_reentrant_dual_falls_back_outside_forward_ad():
    torch.manual_seed(0)
    blk = Block().double()
    x = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
    mod = (torch.zeros(2, 5, 16, dtype=torch.float64), torch.zeros(2, 5, 16, dtype=torch.float64))
    pe = torch.ones(1, 1, 5, 4, dtype=torch.float64)
    _, a = reentrant_dual_checkpoint(blk, x, mod, pe)
    _, b = blk(x, mod, pe)
    assert torch.equal(a, b)
    with torch.no_grad():
        assert torch.equal(reentrant_dual_checkpoint(blk, x, mod, pe)[1], b)


@pytest.mark.parametrize("mask_kind", [None, "per_head", "broadcast"])
def test_head_chunked_explicit_attention_is_exact(mask_kind):
    g = torch.Generator().manual_seed(0)
    q, k, v, tq, tk, tv, w1, w2 = (torch.randn(2, 6, 9, 8, generator=g, dtype=torch.float64) for _ in range(8))
    mask = None
    if mask_kind == "per_head":
        mask = torch.rand(2, 6, 9, 9, generator=g) > 0.3
    elif mask_kind == "broadcast":
        mask = torch.rand(2, 1, 9, 9, generator=g) > 0.3

    def run(chunk):
        attention.set_explicit_head_chunk(chunk)
        leaves = [x.clone().requires_grad_(True) for x in (q, k, v)]
        with fw.dual_level():
            o = attention.scaled_dot_product_attention(*[fw.make_dual(a, b) for a, b in zip(leaves, (tq, tk, tv))],
                                                       attn_mask=mask)
            op, ot = fw.unpack_dual(o)
        loss = (op * w1).sum() + (ot * w2).sum()
        return [op.detach(), ot.detach(), *torch.autograd.grad(loss, leaves)]

    try:
        ref, chunked = run(0), run(4)
    finally:
        attention.set_explicit_head_chunk(0)
    for a, b in zip(chunked, ref):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-13)


def test_head_chunk_validates():
    with pytest.raises(ValueError):
        attention.set_explicit_head_chunk(-1)
    assert attention.get_explicit_head_chunk() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory accounting")
def test_reentrant_dual_keeps_no_tangents_after_forward():
    torch.manual_seed(0)
    dim, n = 512, 1024
    blocks = nn.ModuleList(Block(dim, heads=8) for _ in range(4)).cuda()
    x = torch.randn(1, n, dim, device="cuda")
    pe = torch.ones(1, 1, n, dim // 8, device="cuda")
    kept = {}
    for name, wrap in (("nonreentrant", checkpoint), ("reentrant", reentrant_dual_checkpoint)):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        with fw.dual_level():
            t = fw.make_dual(torch.full((1, 1, 1), 0.5, device="cuda"), torch.ones(1, 1, 1, device="cuda"))
            mod = (t.expand(1, n, dim) * 0.1, t.expand(1, n, dim) * 0.2)
            h = x
            for blk in blocks:
                _, h = wrap(blk, h, mod, pe)
            torch.cuda.synchronize()
            kept[name] = torch.cuda.memory_allocated() - base
        del h, mod, t
    assert kept["reentrant"] < 0.25 * kept["nonreentrant"], kept


def _fsdp_worker(rank, world, init_file, out_file):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    torch.set_num_threads(1)
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    assert patch_fsdp2_forward_ad() and patch_fsdp2_forward_ad()   # idempotent

    class Wrapped(nn.Module):
        def __init__(self, blk):
            super().__init__()
            self.blk = blk

        def forward(self, *a, **k):
            return reentrant_dual_checkpoint(self.blk, *a, **k)

    def build():
        torch.manual_seed(0)
        net = Net(lambda blk, *a, **k: blk(*a, **k), dim=16).float()
        net.blocks = nn.ModuleList(Wrapped(b) for b in net.blocks)
        return net

    g = torch.Generator().manual_seed(1)
    x = torch.randn(4, 7, 16, generator=g)
    t = torch.rand(4, generator=g)
    pe = 1 + 0.1 * torch.randn(1, 1, 7, 4, generator=g)
    ref = build()
    lsd_like_loss(ref, x, t, pe).backward()
    net = build()
    mesh = init_device_mesh("cpu", (world,))
    for blk in net.blocks:
        fully_shard(blk, mesh=mesh)
    fully_shard(net, mesh=mesh)
    part = slice(2 * rank, 2 * rank + 2)
    lsd_like_loss(net, x[part], t[part], pe).backward()   # FSDP averages the two ranks' grads
    worst = 0.0
    for (name, p), (_, p_ref) in zip(net.named_parameters(), ref.named_parameters()):
        grad = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
        worst = max(worst, float((grad - p_ref.grad).norm() / p_ref.grad.norm().clamp_min(1e-30)))
    if rank == 0:
        with open(out_file, "w") as f:
            f.write(repr(worst))
    dist.destroy_process_group()


def test_fsdp2_forward_ad_grads_match_single_process():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "worst")
        mp.spawn(_fsdp_worker, args=(2, os.path.join(tmp, "init"), out), nprocs=2, join=True)
        worst = float(open(out).read())
    assert math.isfinite(worst) and worst < 1e-5, worst


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TVM kernels need CUDA")
def test_tvm_routes_single_token_sequences_to_explicit():
    from flowmap_core import jvp_attention

    q = torch.randn(1, 2, 1, 64, device="cuda", dtype=torch.bfloat16)
    assert not jvp_attention.supported(q) and jvp_attention.supported(q.expand(1, 2, 2, 64).contiguous())
    attention.set_jvp_attention_backend("tvm")
    try:
        leaves = [torch.randn(1, 2, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
        with fw.dual_level():
            o = attention.scaled_dot_product_attention(*[fw.make_dual(x, torch.randn_like(x)) for x in leaves])
            op, ot = fw.unpack_dual(o)
        dq, dk, _ = torch.autograd.grad(op.float().sum() + ot.float().sum(), leaves)
    finally:
        attention.set_jvp_attention_backend("explicit")
    assert float(dq.abs().max()) == 0.0 and float(dk.abs().max()) == 0.0  # one key: q and k get no gradient


def test_reentrant_dual_keeps_tangent_free_inputs_plain():
    """No zero tangents are invented: a block whose inputs carry no tangent sees plain tensors (FLUX's text stream;
    fused kernels must not be handed exact-zero tangents they were never validated on)."""
    seen = []

    def block(x, y):
        seen.append((fw.unpack_dual(x).tangent is None, fw.unpack_dual(y).tangent is None))
        return x * 2, y + 1

    x = torch.randn(3, requires_grad=True)
    y = torch.randn(3, requires_grad=True)
    with fw.dual_level():
        a, b = reentrant_dual_checkpoint(block, fw.make_dual(x, torch.ones(3)), y)
        assert fw.unpack_dual(a).tangent is not None and fw.unpack_dual(b).tangent is None
        loss = fw.unpack_dual(a).primal.sum() + fw.unpack_dual(a).tangent.sum() + b.sum()
    loss.backward()
    assert seen == [(False, True), (False, True)]   # forward and recompute alike
    assert torch.equal(x.grad, torch.full((3,), 2.0)) and torch.equal(y.grad, torch.ones(3))
