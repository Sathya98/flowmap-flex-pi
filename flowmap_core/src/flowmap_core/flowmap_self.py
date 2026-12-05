"""Reference self-distillation sampling and two-time loss weighting (learned, or the parameter-free normalizer)."""
from dataclasses import fields, replace, is_dataclass
import math
import torch
from torch import distributed as dist
from torch import nn


def update_diagonal_mask(batch_size, accumulation, world_size, rank, microstep,
                         step, seed, fraction=.75):
    """An exact split of the effective batch, stratified by microstep.

    ZeRO ranks run every microstep in lockstep, so a microstep costs as much as
    its slowest rank; with a per-slot shuffle ~1 - fraction**world_size of
    microsteps paid for an off-diagonal JVP (~68% at 75/25, 4 GPUs) although only
    25% of examples need one. Off-diagonal examples are therefore packed into
    whole microsteps: every rank and every example of a microstep takes the same
    branch, except one mixed microstep when the off-diagonal count is not a
    multiple of batch_size * world_size. Which microsteps (hence which data) take
    which branch is reshuffled every step, so the update's mixture is unchanged.

    All ranks reconstruct the same CPU permutation without a collective. For
    non-integral counts we floor, as in the reference batch split. At least one
    diagonal sample is retained; off-diagonal training requires total size > 1.
    """
    per_microstep = batch_size * world_size
    total = per_microstep * accumulation
    off = total - max(1, int(total * fraction))
    full, partial = divmod(off, per_microstep)
    generator = torch.Generator().manual_seed(seed + step)
    rows = torch.randperm(accumulation, generator=generator)
    mask = torch.ones(accumulation, per_microstep, dtype=torch.bool)
    mask[rows[:full]] = False
    if partial:
        mask[rows[full], torch.randperm(per_microstep, generator=generator)[:partial]] = False
    return mask.reshape(accumulation, world_size, batch_size)[microstep, rank]


def slice_batch(value, index, batch_size):
    """Select examples along the batch dim: ``index`` is an int or a 1-D index tensor."""
    if isinstance(value, torch.Tensor):
        if not value.ndim or value.shape[0] != batch_size:
            return value
        return value[index:index+1] if isinstance(index, int) else value[index.to(value.device)]
    if isinstance(value, dict):
        return {k: slice_batch(v, index, batch_size) for k, v in value.items()}
    if is_dataclass(value):
        return replace(value, **{f.name: slice_batch(getattr(value, f.name), index, batch_size)
                                 for f in fields(value)})
    return value


class TimeLossWeight(nn.Module):
    """EDM2 reference calc_weight: positional features + normalized linear map.

    Sigma runs backwards here, so embed reference times (1-sigma). Computation
    is FP32 even under autocast; the scalar weights the joint masked-mean loss.
    """
    def __init__(self, channels=128):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1, channels))
        self.register_buffer('frequencies', torch.exp(
            -math.log(10000) * torch.arange(channels // 2).float() / (channels // 2)))

    def forward(self, s, t):
        with torch.autocast(device_type=s.device.type, enabled=False):
            def embedding(sigma):
                phase = (1 - sigma.float())[:, None] * self.frequencies.float()[None]
                return torch.cat((phase.cos(), phase.sin()), -1) * math.sqrt(2)
            features = (embedding(s) + embedding(t)) / math.sqrt(2)
            w = self.weight.float()
            w = w / (w.square().mean(-1, keepdim=True).sqrt() + 1e-4)
            return (features @ (w / math.sqrt(w.shape[-1])).T).squeeze(-1)


class ScalarLossWeight(nn.Module):
    """A learned log-variance with no time input: one scalar, starting at 0 (weight 1)."""
    def __init__(self):
        super().__init__()
        self.logvar = nn.Parameter(torch.zeros(()))

    def forward(self, s, t):
        return self.logvar.float().expand(s.shape[0])


class StreamLossWeights(nn.Module):
    """One learned log-variance per stream: loss = sum_i exp(-w_i) L_i + w_i.

    ``TimeLossWeight`` of that stream's own (s_i, t_i), or a ``ScalarLossWeight``
    (``time_input=False``). Each stream is normalised by its own expected loss instead of
    all streams sharing one weight on their sum (faster-wams notes/flexpi-flowmap-streams.md
    F3; §8.3 there: TimeLossWeight is nearly flat in (s, t), so in practice these are
    per-stream scales).
    """
    def __init__(self, streams, time_input=True):
        super().__init__()
        streams = tuple(streams)
        if not streams or len(set(streams)) != len(streams):
            raise ValueError("StreamLossWeights needs unique stream names")
        self.time_input = bool(time_input)
        self.weights = nn.ModuleDict({name: TimeLossWeight() if self.time_input else ScalarLossWeight()
                                      for name in streams})

    def forward(self, name, s, t):
        return self.weights[name](s, t)


class BinnedLossNormalizer(nn.Module):
    """Parameter-free stand-in for ``TimeLossWeight``: each example's loss is multiplied by
    ``sg(mean loss over all examples / mean loss of its (s, jump) bin)``.

    That is the weight the learned log-variance converges to (``exp(-w*) = 1 / E[L]`` per region), computed directly
    instead of learned, so it needs no learning rate and resolves (s, t) from the first updates. The overall level is
    kept at 1: the mean weighted loss equals the mean raw loss, only the share of each region changes. The learned
    weight at a fine-tuning lr (1e-5 to 3e-5) moves about 10 lr per update and its positional features of
    (1 - sigma) span < 1 rad, so it neither reaches its optimum within an epoch nor distinguishes jump sizes whose
    losses differ 1000x (faster-wams notes/diffsynth-lsd-instability-analysis.md).

    Statistics are decayed sums per bin (``decay`` per ``observe`` call; buffers, so a resumed run keeps them), fed
    by ``observe`` from the training branch only and summed across ranks when torch.distributed is initialised
    (every rank must call it in lockstep). ``weights`` is a lookup with no update, safe under ``no_grad``, in
    validation and in per-example diagnostics. A bin with fewer than ``min_count`` (decayed) examples weights 1.
    Weights are clamped to ``[1 / max_ratio, max_ratio]``. Bins: ``s_edges`` on s, ``jump_edges`` on |s - t|
    (``torch.bucketize``: right-open intervals).
    """
    def __init__(self, s_edges=(0.25, 0.5, 0.75), jump_edges=(0.1, 0.3, 0.5, 0.7), decay=0.99, min_count=8.0,
                 max_ratio=100.0):
        super().__init__()
        if not 0 < decay < 1 or min_count < 1 or max_ratio < 1:
            raise ValueError("decay in (0, 1), min_count >= 1, max_ratio >= 1")
        self.register_buffer('s_edges', torch.tensor(tuple(s_edges), dtype=torch.float64))
        self.register_buffer('jump_edges', torch.tensor(tuple(jump_edges), dtype=torch.float64))
        shape = (len(s_edges) + 1, len(jump_edges) + 1)
        self.register_buffer('sums', torch.zeros(shape, dtype=torch.float64))
        self.register_buffer('counts', torch.zeros(shape, dtype=torch.float64))
        self.decay, self.min_count, self.max_ratio = float(decay), float(min_count), float(max_ratio)

    def _check(self):
        if self.sums.dtype != torch.float64:  # a module-wide cast would silently degrade the statistics
            raise RuntimeError(f"BinnedLossNormalizer statistics are {self.sums.dtype}; keep them float64")

    def bins(self, s, t):
        """Bin indices ``(s bin, jump bin)`` of each example."""
        s64, j64 = s.detach().double(), (s - t).detach().abs().double()
        return torch.bucketize(s64, self.s_edges), torch.bucketize(j64, self.jump_edges)

    def table(self):
        """Per-bin ``(mean loss, weight)`` as the lookup uses them (nan mean where nothing was observed)."""
        self._check()
        total = self.sums.sum() / self.counts.sum().clamp_min(1e-300)
        mean = self.sums / self.counts.clamp_min(1e-300)
        ratio = (total / mean.clamp_min(1e-300)).clamp(1 / self.max_ratio, self.max_ratio)
        weight = torch.where(self.counts >= self.min_count, ratio, torch.ones_like(ratio))
        return torch.where(self.counts > 0, mean, torch.full_like(mean, float('nan'))), weight

    def weights(self, s, t):
        """``sg`` weight per example, float32 (float64 for float64 inputs); no statistics update."""
        si, ji = self.bins(s, t)
        _, weight = self.table()
        return weight[si, ji].to(torch.float64 if s.dtype == torch.float64 else torch.float32)

    def forward(self, s, t):
        return self.weights(s, t)

    @torch.no_grad()
    def observe(self, raw, s, t):
        """Fold one microbatch of raw per-example losses into the statistics (all ranks, in lockstep)."""
        self._check()
        si, ji = self.bins(s, t)
        stats = torch.zeros(2, *self.sums.shape, dtype=torch.float64, device=self.sums.device)
        flat = (si * self.sums.shape[1] + ji).to(self.sums.device)
        stats[0].view(-1).index_add_(0, flat, raw.detach().double().to(self.sums.device))
        stats[1].view(-1).index_add_(0, flat, torch.ones(flat.shape[0], dtype=torch.float64, device=self.sums.device))
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats)
        self.sums.mul_(self.decay).add_(stats[0])
        self.counts.mul_(self.decay).add_(stats[1])

    def summary(self) -> dict:
        """JSON-ready: edges, per-bin mean and weight (rows = s bins, columns = jump bins), decayed counts."""
        mean, weight = self.table()
        return {"s_edges": self.s_edges.tolist(), "jump_edges": self.jump_edges.tolist(),
                "mean": mean.tolist(), "weight": weight.tolist(), "count": self.counts.tolist()}
