"""Shared-feature Gaussian proposals, verified against the actual DDPM kernels."""

import hashlib
import torch
from torch import nn
from .continuous import Distribution


class GaussianHead(nn.Module):
    def __init__(self, width=1280, channels=16):
        super().__init__()
        self.mean = nn.Linear(width, channels, dtype=torch.float32)
        self.log_variance = nn.Linear(width, channels, dtype=torch.float32)
        self.register_buffer("center", torch.zeros(2, width))
        self.register_buffer("scale", torch.ones(2, width))
        self.register_buffer("base_variance", torch.ones(channels))

    def forward(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.float()
            # Preserve the fitted sampler's separate bias addition.
            mean = (
                nn.functional.linear((features - self.center[0]) / self.scale[0], self.mean.weight)
                + self.mean.bias
            )
            delta = self.log_variance((features - self.center[1]) / self.scale[1])
            return mean, self.base_variance * delta.clamp(-6, 6).exp()


def coefficients(beta, bars, previous, time, mean, variance):
    current = bars[time][..., None] * variance + 1 - bars[time][..., None]
    before = previous[time][..., None] * variance + 1 - previous[time][..., None]
    slope = (1 - beta[time][..., None]).sqrt() * before / current
    intercept = (previous[time][..., None].sqrt() - slope * bars[time][..., None].sqrt()) * mean
    return slope, intercept, (beta[time][..., None] * before / current).sqrt()


def affine_scan(slope, intercept, initial):
    stride = 1
    while stride < slope.shape[1]:
        slope, intercept = (
            torch.cat((slope[:, :stride], slope[:, stride:] * slope[:, :-stride]), 1),
            torch.cat(
                (
                    intercept[:, :stride],
                    slope[:, stride:] * intercept[:, :-stride] + intercept[:, stride:],
                ),
                1,
            ),
        )
        stride *= 2
    return slope * initial[:, None] + intercept


@torch.inference_mode()
def sample_gaussian(
    diffusion, target, mean, variance, initial, *, lookahead=8, seed=42, coupling=None
):
    if coupling is None:
        from .gaussian_cuda import cuda_couple

        coupling = cuda_couple
    device = initial.device
    count, channels = initial.shape
    steps = diffusion.num_timesteps
    beta, bars, previous = [
        torch.as_tensor(values, device=device, dtype=torch.float32)
        for values in (diffusion.betas, diffusion.alphas_cumprod, diffusion.alphas_cumprod_prev)
    ]
    mean = mean.float().clone()
    variance = variance.float().expand_as(mean).clone()
    scale = torch.ones_like(mean)
    x = initial.float().clone()
    time = torch.full((count,), steps - 1, device=device, dtype=torch.long)
    logs, last_std = torch.zeros_like(x), torch.zeros_like(x)
    generator = lambda offset: torch.Generator(device=device).manual_seed(
        (seed + offset) & 0xFFFFFFFFFFFFFFFF
    )
    proposal_rng, accept_rng, residual_rng = (
        generator(4000000),
        generator(2000000),
        generator(3000000),
    )
    stats = dict(
        target_denoiser_calls=0,
        accepted_steps=0,
        corrected_steps=0,
        bonus_steps=0,
        verified_transitions=0,
        active_position_batches=0,
        lookahead=lookahead,
        coupling="adaptive_diagonal_gaussian",
        cuda_graphs=False,
    )
    while bool((time >= 0).any()):
        active = (time >= 0).nonzero(as_tuple=True)[0]
        t, m, v = time[active], mean[active], variance[active]
        proposed_count = t.clamp_max(lookahead)
        batch = len(active)
        levels = torch.arange(lookahead, device=device)[None]
        proposal_times = (t[:, None] - levels).clamp_min(1)
        slope, intercept, std = coefficients(
            beta, bars, previous, proposal_times, m[:, None], v[:, None]
        )
        std = std * scale[active, None]
        valid = levels < proposed_count[:, None]
        slope = torch.where(valid[..., None], slope, torch.ones_like(slope))
        noise = torch.randn(
            intercept.shape, device=device, dtype=intercept.dtype, generator=proposal_rng
        )
        affine_intercept = torch.where(
            valid[..., None], intercept + std * noise, torch.zeros_like(intercept)
        )
        proposals = affine_scan(slope, affine_intercept, x[active])
        vertices = torch.cat((x[active, None], proposals), 1)
        vertex_levels = torch.arange(lookahead + 1, device=device)[None]
        times = t[:, None] - vertex_levels
        valid_vertex = vertex_levels <= proposed_count[:, None]
        positions = active[:, None].expand(-1, lookahead + 1)[valid_vertex]
        pmean, pstd = target(vertices[valid_vertex], times[valid_vertex], positions)
        means, stds = torch.zeros_like(vertices), torch.ones_like(vertices)
        means[valid_vertex], stds[valid_vertex] = pmean, pstd
        proposal_means = slope * vertices[:, :-1] + intercept
        corrected = proposals.clone()
        accepted = torch.zeros_like(valid)
        if bool(valid.any()):
            corrected[valid], accepted[valid] = coupling(
                proposals[valid],
                proposal_means[valid],
                std[valid],
                means[:, :-1][valid],
                stds[:, :-1][valid],
                accept_rng,
                residual_rng,
            )
        length = accepted.long().cumprod(-1).sum(-1)
        all_accepted = length == proposed_count
        row = torch.arange(batch, device=device)
        last_mean, last_scale = means[row, length], stds[row, length]
        end_time = t - length
        innovation = torch.randn(
            last_mean.shape, device=device, dtype=last_mean.dtype, generator=proposal_rng
        )
        bonus = last_mean + last_scale * innovation * (end_time > 0)[:, None]
        first_corrected = corrected[row, length.clamp_max(lookahead - 1)]
        x[active] = torch.where(all_accepted[:, None], bonus, first_corrected)
        time[active] = t - length - 1
        committed = vertex_levels <= length[:, None]
        logs[active] += (stds.log() * committed[..., None] * (times > 0)[..., None]).sum(1)
        finished = time[active] < 0
        last_std[active[finished]] = last_scale[finished]
        # Only the last committed kernel calibrates the NEXT proposal round.
        last_time = end_time.clamp_min(1)
        slope_at, _, std_at = coefficients(beta, bars, previous, last_time, m, v)
        rho = previous[last_time, None].sqrt() - slope_at * bars[last_time, None].sqrt()
        new_mean = (last_mean - slope_at * vertices[row, length]) / rho.clamp_min(1e-10)
        update = (end_time > 0)[:, None]
        mean[active] = torch.where(update, new_mean, mean[active])
        scale[active] = torch.where(update, last_scale / std_at, scale[active])
        stats["target_denoiser_calls"] += 1
        stats["active_position_batches"] += batch
        stats["accepted_steps"] += int(length.sum())
        stats["corrected_steps"] += int((~all_accepted).sum())
        stats["bonus_steps"] += int(all_accepted.sum())
        stats["verified_transitions"] += int(valid_vertex.sum())
    if not bool(torch.isfinite(x).all()):
        raise RuntimeError("Non-finite Gaussian speculative sample")
    assert (
        stats["accepted_steps"] + stats["corrected_steps"] + stats["bonus_steps"] == count * steps
    )
    stats.update(
        positions=count,
        native_denoiser_calls=steps,
        mean_committed_steps_per_position_batch=count * steps / stats["active_position_batches"],
        committed_per_scored_transition=count * steps / stats["verified_transitions"],
    )
    return x, last_std, logs, stats


class GaussianSampler:
    """Request-owned strategy; no class monkeypatches or state shared by requests."""

    def __init__(self, draft, seed, lookahead=8):
        if draft is None or not hasattr(draft, "gaussian"):
            raise ValueError("Gaussian sampling requires a checkpoint with its trained head")
        self.draft, self.seed, self.lookahead = draft, seed, lookahead
        self.latest = None

    def on_views(self, adapter, states, features):
        if len(states) != 1:
            raise ValueError("Gaussian sampling requires one native/block-native view")
        self.state, self.memory, self.latest = states[0], self.latest, features[0]

    def distributions(self, adapter, features, groups, bank):
        if len(features) != 1:
            raise ValueError("Gaussian sampling requires one diffusion group")
        if self.memory is None:
            adapter.stats["inner_target_denoiser_calls"] = (
                adapter.stats.get("inner_target_denoiser_calls", 0)
                + adapter.target.mar.diffloss.gen_diffusion.num_timesteps
            )
            return None
        selected = groups[0]
        n = int(selected.sum())
        state = self.state
        z = self.draft.image(
            self.memory,
            adapter.expand(state.tokens),
            adapter.expand(state.mask),
            adapter.expand(selected),
            state.round_id,
            adapter.rounds,
            adapter.shape,
        ).flatten(0, 1)
        feature = adapter.cfg * z[:n] + (1 - adapter.cfg) * z[n:] if adapter.factor == 2 else z
        mean, variance = self.draft.gaussian(feature)
        target_feature = features[0]
        c = (
            torch.cat(
                (
                    target_feature[: adapter.batch][selected],
                    target_feature[adapter.batch :][selected],
                )
            )
            if adapter.factor == 2
            else target_feature[selected]
        )
        initial, _ = bank.select(selected, adapter.cfg)
        head = adapter.target.mar.diffloss
        diffusion = head.gen_diffusion

        def target(x, t, positions):
            paired = adapter.factor == 2
            condition = torch.cat((c[:n][positions], c[n:][positions])) if paired else c[positions]
            values, times = (torch.cat((x, x)), torch.cat((t, t))) if paired else (x, t)
            model = head.net.forward_with_cfg if paired else head.net.forward
            kwargs = dict(c=condition, cfg_scale=adapter.cfg) if paired else dict(c=condition)
            p = diffusion.p_mean_variance(
                model, values, times, clip_denoised=False, model_kwargs=kwargs
            )
            return p["mean"][: len(x)], p["variance"][: len(x)].sqrt()

        namespace = f"UniDraft/GaussianKernel/v2/image={self.seed}/round={state.round_id}".encode()
        seed = int.from_bytes(hashlib.blake2b(namespace, digest_size=8).digest(), "little")
        sample, std, logs, stats = sample_gaussian(
            diffusion, target, mean, variance, initial[:n], lookahead=self.lookahead, seed=seed
        )
        adapter.stats["diffusion_calls"] += 1
        adapter.stats["inner_target_denoiser_calls"] = (
            adapter.stats.get("inner_target_denoiser_calls", 0) + stats["target_denoiser_calls"]
        )
        adapter.stats["inner_shared_core_calls"] = (
            adapter.stats.get("inner_shared_core_calls", 0) + 1
        )
        for key in ["accepted_steps", "corrected_steps", "bonus_steps", "verified_transitions"]:
            adapter.stats["inner_" + key] = adapter.stats.get("inner_" + key, 0) + stats[key]
        adapter.stats["inner_sampler"] = "calibrated_affine_gaussian_shared_v3"
        adapter.stats["inner_variance_head"] = "shared"
        return [Distribution(sample, sample, std, logs)]
