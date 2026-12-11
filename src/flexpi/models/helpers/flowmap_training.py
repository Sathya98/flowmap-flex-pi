"""FlexPi's joint flow-map objective; encoders and padding conventions are reused."""
from contextlib import contextmanager, nullcontext
import torch

from .flowmap_self import slice_batch
from .flowmap import STREAMS, ShiftSchedule, affine_flow_map, map_residuals, training_time_pairs


_DEFER_METRICS = False


@contextmanager
def deferred_metrics():
    """Loss metrics stay 0-d GPU tensors instead of Python floats: no host sync
    (needed inside CUDA-graph capture; read them after the step)."""
    global _DEFER_METRICS
    previous, _DEFER_METRICS = _DEFER_METRICS, True
    try:
        yield
    finally:
        _DEFER_METRICS = previous


def _metric(value):
    value = value.detach().mean()
    return value if _DEFER_METRICS else float(value)


def stream_schedules(model):
    """{stream: ShiftSchedule} from ``flow_map.stream_shifts`` ("fm": each stream's FM training shift), or
    None when every stream sits at the clock itself (one shared sigma)."""
    shifts = model.flow_map.stream_shifts
    if shifts is None:
        return None
    if shifts == 'fm':
        shifts = {name: getattr(model, 'train_' + name + '_scheduler').shift for name in STREAMS}
    return {name: ShiftSchedule(value) for name, value in shifts.items()}


def stream_sigmas(model, s, t, names=STREAMS):
    """Each stream's (sigma_s, sigma_t) for clock times s, t."""
    schedules = stream_schedules(model)
    if schedules is None:
        return {name: (s, t) for name in names}
    return {name: (schedules[name](s), schedules[name](t)) for name in names}


def predict_streams(model, state, s, t, context, context_mask, fuse, active, sigmas=None):
    """Velocities of the active streams for the jump s -> t, in each head's own timestep units.

    Every stream uses the sigma endpoints s, t, unless ``sigmas`` gives each active stream its own
    (sigma_s, sigma_t). A model with ``flow_map.stream_shifts`` requires them (``stream_sigmas`` maps clock
    times), so no caller can silently run every stream on the clock.
    """
    if sigmas is None and model.flow_map.stream_shifts is not None:
        raise ValueError("flow_map.stream_shifts gives each stream its own schedule: pass "
                         "sigmas=stream_sigmas(model, s, t) (or step with flowmap_step)")
    kwargs = {}
    for name in STREAMS:
        n = getattr(model, 'train_' + name + '_scheduler').num_train_timesteps
        if name in active:
            lo, hi = (s, t) if sigmas is None else sigmas[name]
            kwargs['timestep_' + name] = lo * n
            kwargs['timestep_delta_' + name] = (hi - lo) * n
        else:
            kwargs['timestep_' + name] = torch.zeros_like(s)
            kwargs['timestep_delta_' + name] = torch.zeros_like(s)
    return _run_streams(model, state, kwargs, context, context_mask, fuse)


def flowmap_step(model, state, lo, hi, context, context_mask, fuse, active):
    """One flow-map jump of the active streams from clock time lo to hi, each along its own schedule."""
    sigmas = stream_sigmas(model, lo, hi, active) if model.flow_map.stream_shifts is not None else None
    velocity = predict_streams(model, state, lo, hi, context, context_mask, fuse, active, sigmas=sigmas)
    return {name: (affine_flow_map(value, velocity[name], *((lo, hi) if sigmas is None else sigmas[name]))
                   if name in active else value)
            for name, value in state.items()}


def _run_streams(model, state, kwargs, context, context_mask, fuse):
    for name in STREAMS:
        kwargs['latents_' + name] = state[name].to(model.torch_dtype) if state[name] is not None else None
    out = model._predict_joint_noise_unified_impl(
        **kwargs, context=context, context_mask=context_mask, fuse_vae_embedding_in_latents=fuse)
    result = {}
    for name, value in zip(STREAMS, out):
        if value is None:
            result[name] = None
        elif name != 'action':
            # Anchors are fixed coordinates of the joint ODE, not model predictions.
            result[name] = torch.cat((torch.zeros_like(value[:, :, :1]), value[:, :, 1:]), dim=2).float()
        else:
            result[name] = value.float()
    return result


def reduce_stream(model, name, residual, inputs, keep_batch=False):
    """Batch-mean stream loss; ``keep_batch`` returns the ``[B]`` per-example losses.

    Per example, an absent stream without cross-modal prediction contributes zero,
    which is the batch-1 case of the flex-aware present-sample mean.
    """
    b = residual.shape[0]
    if name == 'action':
        error = residual.float().square()
        dims_pad = inputs.get('action_dim_is_pad')
        if dims_pad is not None:
            valid = (~dims_pad).to(error)
            if valid.ndim == 2:
                valid = valid[:, None, :]
            per_step = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        else:
            per_step = error.mean(-1)
        per_example = model._masked_loss_reduction(per_step, inputs['action_is_pad'])
        return per_example if keep_batch else per_example.mean()
    residual = residual[:, :, 1:]
    if residual.shape[2] == 0:
        raise ValueError(f"Generated {name} stream has no future frames")
    if name in ('video', 'pointmap'):
        per_sample = model._compute_video_loss_per_sample(
            residual, torch.zeros_like(residual), inputs['image_is_pad'], False)
    else:
        per_frame = residual.square().mean(dim=(1, 3, 4))
        pad = inputs['image_is_pad']
        if pad is not None:
            pad = model._aux_per_frame_is_pad(pad, model.dino_temporal_stride, keep_far=model.dino_stride_keep_far)[:, 1:]
        per_sample = model._masked_loss_reduction(per_frame, pad)
    flag = {'video': 'v', 'dino': 'd', 'pointmap': 'p'}[name]
    bf = model._batch_flex
    if keep_batch:
        if bf is not None and not getattr(bf, 'cm_' + flag):
            per_sample = per_sample * getattr(bf, 'present_' + flag).to(per_sample)
        return per_sample
    return model._flex_reduce_per_sample_loss(
        per_sample, torch.ones(b, device=per_sample.device),
        present_mask=None if bf is None else getattr(bf, 'present_' + flag),
        cross_modal_active=False if bf is None else getattr(bf, 'cm_' + flag))


# _base_training_loss draws noise, then time, per stream in this order; the FM diagonal follows it so the
# same seed gives the same draws.
_FM_DRAW_ORDER = ('video', 'action', 'dino', 'pointmap')


def _fm_diagonal_loss(model, inputs, clean, active, action_valid, noise=None):
    """F2: FlexPi's FM loss on the flow-map model's own diagonal (Δ = 0), per example.

    Each active stream draws its own sigma from its FM training scheduler (video/dino/pointmap shift 6,
    action 1), is noised as in ``_base_training_loss`` (clean anchors), and its velocity MSE (the flow-map
    reductions: per-element means, real action channels) is multiplied by the scheduler's bell weight. The
    branch stays outside the learned weight. Returns the λ- and diagonal_weight-weighted sum over streams
    [B] and the metrics the off-diagonal branch reports (map residuals and log-variances are 0 here).
    """
    from ..flexpi import _mask_padded_action_dims
    cfg = model.flow_map
    b = clean['action'].shape[0]
    device = clean['action'].device
    state, targets, timesteps = {}, {}, {}
    for name in _FM_DRAW_ORDER:
        if name not in active:
            continue
        data = clean[name]
        scheduler = getattr(model, 'train_' + name + '_scheduler')
        eps = torch.randn_like(data) if noise is None else noise[name].to(data)
        timestep = scheduler.sample_training_t(b, device, data.dtype)
        noisy = scheduler.add_noise(data, eps, timestep)
        target = scheduler.training_target(data, eps, timestep)
        if name == 'action':
            noisy, target = _mask_padded_action_dims(noisy, target, inputs.get('action_dim_is_pad'))
        else:
            noisy[:, :, 0:1] = data[:, :, 0:1]   # the clean frame-0 anchor
        state[name], targets[name], timesteps[name] = noisy, target, timestep
    kwargs = {}
    for name in STREAMS:
        step = timesteps.get(name)
        kwargs['timestep_' + name] = step if step is not None else torch.zeros(b, device=device)
        kwargs['timestep_delta_' + name] = torch.zeros_like(kwargs['timestep_' + name])
    full = dict(clean)
    full.update(state)
    pred = _run_streams(model, full, kwargs, inputs['context'], inputs['context_mask'],
                        inputs['fuse_vae_embedding_in_latents'])
    if action_valid is not None:
        pred['action'] = pred['action'] * action_valid
    total = clean['action'].new_zeros(b, dtype=torch.float32)
    zero = total.new_zeros(())
    metrics = {}
    terms = {}
    for name in active:
        loss = reduce_stream(model, name, pred[name] - targets[name].float(), inputs, keep_batch=True)
        bell = getattr(model, 'train_' + name + '_scheduler').training_weight(timesteps[name]).to(loss)
        weighted = loss * bell
        terms[name] = getattr(model, 'loss_lambda_' + name) * cfg.diagonal_weight * weighted
        total = total + terms[name]
        metrics['loss_flowmap_' + name] = _metric(zero)
        metrics['loss_diagonal_' + name] = _metric(weighted)
    if cfg.has_time_schedule:
        metrics['time_max_jump'] = cfg.strip_width_at(getattr(model, '_flowmap_update', 0))
    metrics['loss_unweighted'] = _metric(total)
    metrics['self_diagonal_fraction'] = 1.
    if cfg.diagonal_in_weight and cfg.stream_weighting == 'per_stream':
        # Each stream's learned weight covers its diagonal term too (Boffi et al. 2025, eq. 19, per stream): the
        # same w_i as that stream's off-diagonal term, read at the stream's own (sigma_i, sigma_i). A stream with no
        # loss in this example (absent under flex) does not drive its weight, as on the off-diagonal.
        weighted_total, logvars = total.new_zeros(b), []
        for name in active:
            sig = (timesteps[name] / float(getattr(model, 'train_' + name + '_scheduler').num_train_timesteps)).float()
            logvar = model.flow_map_loss_weight(name, sig, sig)
            present = terms[name] != 0
            weighted_total = weighted_total + torch.where(
                present, cfg.stream_weight_scale * (logvar.neg().exp() * terms[name] + logvar), torch.zeros_like(logvar))
            metrics['time_logvar_' + name] = _metric(logvar)
            logvars.append(logvar)
        metrics['time_logvar'] = _metric(torch.stack(logvars).mean(0))
        return weighted_total, metrics
    if cfg.diagonal_in_weight:
        # One learned weight over both branches (Boffi et al. 2025, eq. 19). The streams' sigma are independent
        # here; the weight reads the action stream's (sigma, sigma) (a scalar weight reads nothing).
        u = (timesteps['action'] / float(model.train_action_scheduler.num_train_timesteps)).float()
        logvar = model.flow_map_loss_weight(u, u)
        metrics['time_logvar'] = _metric(logvar)
        return logvar.neg().exp() * total + logvar, metrics
    if cfg.uses_time_weighting:
        if cfg.stream_weighting == 'per_stream':
            for name in active:
                metrics['time_logvar_' + name] = _metric(zero)
        metrics['time_logvar'] = _metric(zero)
    return total, metrics


def training_loss(model, sample, tiled=False, *, times=None, noise=None,
                  prepared_inputs=None, diagnostics=None, _self_term=None):
    """Training objective, with opt-in deterministic inputs for diagnostic probes.

    Self-distillation uses disjoint diagonal/off-diagonal examples; the trainer
    supplies the effective-batch mixture mask. Prepared inputs must be rebuilt
    after loading different student conditioning weights.
    """
    cfg = model.flow_map
    teacher = model.flow_map_teacher
    if cfg.needs_teacher and teacher is None:
        raise RuntimeError("Distillation requires flow_map.teacher_checkpoint; construct the teacher before training")
    if 'pointmap' in cfg.streams and model._pointmap_globally_off:
        raise ValueError("Cannot train pointmap flow maps with enable_pointmap=false")
    if cfg.dt_method.endswith('_fd') and (model.torch_dtype != torch.float32 or cfg.objective in ('emd', 'esd')):
        raise ValueError("FD requires a float32 model and a Lagrangian objective; use ad for bf16/Eulerian")
    inputs = model.build_inputs(sample, tiled=tiled) if prepared_inputs is None else prepared_inputs
    if (cfg.self_distillation or cfg.uses_time_weighting) and _self_term is None:
        # The learned time weight acts on each example's loss, so the batch is
        # reduced per example (the mean of batch-1 losses); diagonal examples
        # skip the expensive JVP. Stratified microsteps take a single branch,
        # so this is normally one batched call; a mixed batch makes two.
        b = inputs['action'].shape[0]
        diagonal_mask = sample.get('_flowmap_diagonal_mask') if cfg.self_distillation else torch.zeros(b, dtype=torch.bool)
        if diagonal_mask is None:
            # Standalone probes may provide deterministic off-diagonal times.
            diagonal_mask = (torch.zeros(b, dtype=torch.bool) if times is not None
                             else torch.rand(b) < cfg.self_diagonal_fraction)
        if diagonal_mask.shape != (b,):
            raise ValueError('Self-distillation mixture mask must match batch size')
        diagonal_mask = diagonal_mask.cpu()
        old_flags = model._batch_flex
        losses, averaged = [], {}
        try:
            for term, chosen in (('diagonal', diagonal_mask), ('offdiagonal', ~diagonal_mask)):
                index = chosen.nonzero().flatten()
                if not len(index):
                    continue
                pick = ((lambda value: value) if len(index) == b
                        else (lambda value, index=index: slice_batch(value, index, b)))
                model._batch_flex = pick(old_flags)
                loss, metrics = training_loss(
                    model, pick(sample), tiled=tiled,
                    times=None if times is None else tuple(pick(v) for v in times),
                    noise=None if noise is None else pick(noise),
                    prepared_inputs=pick(inputs), diagnostics=diagnostics, _self_term=term)
                losses.append(loss)
                for key, value in metrics.items():
                    averaged[key] = averaged.get(key, 0.) + value * len(index) / b
            return torch.cat(losses).mean(), averaged
        finally:
            model._batch_flex = old_flags
    if inputs['first_frame_latents'] is None:
        raise ValueError("Flow-map training requires clean first-frame visual anchors")
    active = tuple(name for name in STREAMS if name in cfg.streams)
    clean = dict(video=inputs['input_latents'], dino=inputs['dino_features'],
                 pointmap=None if model._pointmap_globally_off else inputs['pointmap_raw'], action=inputs['action'])
    clean['video'] = torch.cat((inputs['first_frame_latents'], clean['video'][:, :, 1:]), dim=2)
    for name in STREAMS:
        if name not in active and clean[name] is not None:
            clean[name] = clean[name][:, :, :1]
    b = clean['action'].shape[0]
    # Scatter-padded action channels (a 34-D head on a narrower embodiment) stay exactly 0 in
    # every state, target and velocity, as in FM training and in the samplers (_zero_padded_action);
    # the action loss already averages over the real channels only.
    dims_pad = inputs.get('action_dim_is_pad')
    action_valid = None
    if dims_pad is not None:
        action_valid = (~dims_pad.to(clean['action'].device, torch.bool)).float()
        action_valid = action_valid[:, None, :] if action_valid.ndim == 2 else action_valid
    if model._action_dim_mask_trained is not True:
        if dims_pad is not None and bool(dims_pad.any()):
            model._action_dim_mask_trained = True
        elif model._action_dim_mask_trained is None:
            model._action_dim_mask_trained = False
    if _self_term == 'diagonal' and cfg.diagonal_law == 'fm':
        return _fm_diagonal_loss(model, inputs, clean, active, action_valid, noise)
    # Per-stream schedules on the shared clock (flow_map.stream_shifts); None = every stream at the clock.
    schedules = stream_schedules(model)
    sigma = (lambda name, u: u) if schedules is None else (lambda name, u: schedules[name](u))
    if _self_term == 'diagonal':
        # Independent uniform FM times, never the triangle's biased source.
        s = torch.rand(b, device=clean['action'].device, dtype=torch.float32)
        t = s
    elif times is None:
        # The trainer sets model._flowmap_update (optimizer step) for scheduled sampling.
        s, t = training_time_pairs(cfg, b, clean['action'].device, getattr(model, '_flowmap_update', None))
    else:
        s, t = (a.to(device=clean['action'].device, dtype=torch.float32) for a in times)
        if s.shape != (b,) or t.shape != (b,) or not (s.is_cuda and torch.cuda.is_current_stream_capturing()) and not bool(
                (torch.isfinite(s) & torch.isfinite(t) & (s > 0) & (s <= 1) &
                 (t >= 0) & (t <= s) & (s-t <= cfg.strip_width + 1e-6)).all()):
            raise ValueError('Diagnostic times require batch-shaped 0 <= t <= s <= 1 within the strip')
    if cfg.dt_method.endswith('_fd') and _self_term != 'diagonal':
        # Keep both target-time stencil points within the denoising domain.
        s = s.clamp_min(3 * cfg.fd_eps)
        t = t.clamp_min(cfg.fd_eps)
        t = torch.minimum(t, s - cfg.fd_eps)
    if noise is None:
        noise = {name: torch.randn_like(clean[name]) for name in active}
    elif any(name not in noise or noise[name].shape != clean[name].shape for name in active):
        raise ValueError('Diagnostic noise must match every active stream shape')
    x = []
    targets = []
    for name in active:
        data = clean[name].float()
        target = noise[name].float() - data
        if name != 'action':
            target = torch.cat((torch.zeros_like(target[:, :, :1]), target[:, :, 1:]), dim=2)
        elif action_valid is not None:
            data, target = data * action_valid, target * action_valid
        targets.append(target)
        x.append(affine_flow_map(data, target, torch.zeros_like(s), sigma(name, s)))
    x = tuple(x)
    context, mask = inputs['context'], inputs['context_mask']
    teacher_context, teacher_mask = context.detach(), mask
    if teacher is not None and teacher.proprio_encoder is not None:
        with torch.no_grad():
            teacher_context, teacher_mask = teacher._append_proprio_to_context(
                context[:, :-1].detach(), mask[:, :-1], sample['proprio'][:, 0].to(context.device))
    def predict(state, lo, hi, owner=model):
        full = dict(clean)
        full.update(zip(active, state))
        ctx, cmask = (context, mask) if owner is model else (teacher_context, teacher_mask)
        sigmas = None if schedules is None else {name: (sigma(name, lo), sigma(name, hi)) for name in active}
        result = predict_streams(owner, full, lo, hi, ctx, cmask,
                                 inputs['fuse_vae_embedding_in_latents'], active, sigmas=sigmas)
        if action_valid is not None:
            result['action'] = result['action'] * action_valid
        return tuple(result[name] for name in active)
    def velocity(state, time):
        value = predict(state, time, time, model if cfg.self_distillation else teacher)
        if diagnostics is not None:
            diagnostics.setdefault('teacher_queries', []).append(dict(
                sigma=time.detach().cpu().tolist(),
                velocity_mse={name: float(reduce_stream(model, name, v.detach(), inputs))
                              for name, v in zip(active, value)}))
        return value
    previous_flags = teacher._batch_flex if teacher is not None else None
    if teacher is not None:
        teacher.eval()
        teacher._batch_flex = model._batch_flex
    try:
        # FD must not silently become bf16 under the trainer's autocast context.
        guard = torch.autocast(device_type=x[0].device.type, enabled=False) if cfg.dt_method.endswith('_fd') else nullcontext()
        with guard:
            path = {} if schedules is None else {'schedules': tuple(schedules[name] for name in active)}
            residuals = (tuple(torch.zeros_like(v) for v in x) if _self_term == 'diagonal'
                         else map_residuals(predict, velocity, x, s, t, cfg, diagnostics=diagnostics, **path))
            if diagnostics is not None:
                diagnostics.update(inputs=inputs, active=active, state=x, s=s, t=t,
                                   residuals=tuple(r.detach() for r in residuals))
            diagonal_weight = (cfg.diagonal_weight if _self_term == 'diagonal' else 0.) if cfg.self_distillation else cfg.distill_diagonal_weight
            diagonal = predict(x, s, s) if diagonal_weight else None
            # Split terms return per-example losses for the caller to average.
            per_example = _self_term is not None
            total = x[0].new_zeros(b if per_example else ())
            metrics = {}
            terms = {}
            terminal = cfg.terminal_sigma or {}
            for i, name in enumerate(active):
                residual = residuals[i]
                if cfg.objective == 'pfmm' and cfg.pfmm_loss_space == 'endpoint':
                    residual = residual * (s-t).view(b, *([1] * (residual.ndim-1)))
                if name in terminal and _self_term != 'diagonal':
                    # F4: clean-sample units below the stream's crossover tau (the 1/t teacher gain capped at 1/tau)
                    scale = (sigma(name, t) / terminal[name]).clamp(max=1.)
                    residual = residual * scale.view(b, *([1] * (residual.ndim-1))).to(residual.dtype)
                off = reduce_stream(model, name, residual, inputs, per_example)
                diag = (reduce_stream(model, name, diagonal[i] - targets[i], inputs, per_example)
                        if diagonal is not None else off.new_zeros(()))
                weight = getattr(model, 'loss_lambda_' + name)
                term = weight * (cfg.map_weight * off + diagonal_weight * diag)
                total = total + term
                terms[name] = term
                metrics['loss_flowmap_' + name] = _metric(off)
                metrics['loss_diagonal_' + name] = _metric(diag)
            if cfg.has_time_schedule:
                metrics['time_max_jump'] = cfg.strip_width_at(getattr(model, '_flowmap_update', 0))
            if cfg.self_distillation or cfg.uses_time_weighting:
                metrics['loss_unweighted'] = _metric(total)
                if cfg.self_distillation:
                    metrics['self_diagonal_fraction'] = float(_self_term == 'diagonal')
                if cfg.uses_time_weighting and cfg.stream_weighting == 'per_stream':
                    total, logvars = x[0].new_zeros(b), []
                    for name in active:
                        logvar = model.flow_map_loss_weight(name, sigma(name, s), sigma(name, t))
                        # An example where the stream adds nothing (absent under flex) must not drive its weight.
                        present = terms[name] != 0
                        total = total + torch.where(
                            present, cfg.stream_weight_scale * (logvar.neg().exp() * terms[name] + logvar),
                            torch.zeros_like(logvar))
                        metrics['time_logvar_' + name] = _metric(logvar)
                        logvars.append(logvar)
                    metrics['time_logvar'] = _metric(torch.stack(logvars).mean(0))
                elif cfg.uses_time_weighting:
                    logvar = model.flow_map_loss_weight(s, t)
                    total = logvar.neg().exp() * total + logvar
                    metrics['time_logvar'] = _metric(logvar)
            return total, metrics
    finally:
        if teacher is not None:
            teacher._batch_flex = previous_flags
