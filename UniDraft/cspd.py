"""Isolated CSpD block verifier with parallel shared-feature proposals.

Ported mechanisms: one block-start target view, per-position judge_accept and
Gaussian residual correction from pinned SpecDecodeRunner/DistributionProcessor.
Harmon has bidirectional visual attention: this context is approximate, exactly
as the upstream block-start-mask implementation, not a causal multi-view proof.
The new parallel proposal/shared head are UniMRG adaptations, not upstream MAR.
"""

from dataclasses import replace
import math

import torch

from .continuous import Distribution, NoiseBank, proxy_log_ratio, sample_distribution
from .mar import NativeMAR, advance, next_group


def subset(distribution, selected):
    return Distribution(
        **{key: getattr(distribution, key)[selected] for key in distribution.__dataclass_fields__}
    )


def log_ratio_at(proposal, target, sample, temperature):
    return proxy_log_ratio(replace(proposal, sample=sample), target, temperature)


@torch.no_grad()
def correct_positions(
    proposal, target, *, generator=None, residual_generator=None, temperature=42.0, max_trials=100
):
    """Numerically stable algebra of original judge/residual rejection sampler.

    Upstream judge is tempered, its residual PDF is untempered; preserve that
    distinction rather than silently inventing a new acceptance rule. Exact-density
    Gaussian controls can set temperature=1. Production trajectory proxy is biased.
    """
    ratio = proxy_log_ratio(proposal, target, temperature)
    accepted = torch.rand(
        ratio.shape, device=ratio.device, generator=generator
    ).log() < ratio.clamp(max=0)
    output = proposal.sample.clone()
    pending = (~accepted).nonzero(as_tuple=True)[0]
    trials = draws = 0
    while pending.numel() and trials < max_trials:
        trials += 1
        q, p = subset(proposal, pending), subset(target, pending)
        noise = torch.randn(
            p.mean.shape, device=p.mean.device, dtype=p.mean.dtype, generator=residual_generator
        )
        candidate = p.mean + p.std * noise
        # Original max(0, p-q/fixed_term)/p, in log space. Clamping the
        # log-ratio before expm1 avoids both underflowed PDFs and overflow.
        log_r = log_ratio_at(q, p, candidate, 1.0)
        probability = -torch.expm1(-log_r.clamp(min=0))
        take = (
            torch.rand(probability.shape, device=probability.device, generator=residual_generator)
            < probability
        )
        draws += pending.numel()
        output[pending[take]] = candidate[take]
        pending = pending[~take]
    if pending.numel():
        raise RuntimeError(
            f"CSpD Gaussian residual unresolved after {max_trials} trials: "
            f"{pending.numel()} positions; refusing silent zero/fresh-target fallback"
        )
    if not torch.isfinite(output).all():
        raise RuntimeError("Non-finite CSpD correction")
    return (
        output,
        accepted,
        dict(
            residual_trials=trials,
            residual_draws=draws,
            min_position_log_score=float(ratio.min()),
            max_position_log_score=float(ratio.max()),
        ),
    )


@torch.inference_mode()
def sample_cspd(
    target,
    draft,
    conditions,
    *,
    shape=(32, 32),
    rounds=64,
    cfg=3.0,
    future_rounds=4,
    seed=42,
    mode="cspd",
    warmup_rounds=1,
    inner_temperature=42.0,
    observer=None,
    return_latents=False,
    kernel=None,
):
    blocked_native = mode == "block-native"
    if (
        mode not in ("cspd", "block-native")
        or future_rounds < 1
        or not 1 <= warmup_rounds <= rounds
    ):
        raise ValueError("Invalid CSpD mode/schedule")
    if not blocked_native and draft is None:
        raise ValueError("CSpD requires a bound draft")
    adapter = NativeMAR(target, conditions, shape, rounds, cfg, kernel=kernel)
    state = adapter.initial()
    head = target.mar.diffloss
    bank = NoiseBank(
        adapter.batch,
        math.prod(shape),
        head.gen_diffusion.num_timesteps,
        head.in_channels,
        target.device,
        target.dtype,
        seed,
    )
    acceptance_rng = torch.Generator(device=target.device).manual_seed(seed + 2000000)
    residual_rng = torch.Generator(device=target.device).manual_seed(seed + 3000000)
    trace = dict(
        mode=mode,
        context="approximate_block_start",
        proposal="parallel_target_feature_residual",
        correction="per_position_gaussian_residual",
        acceptance="upstream_tempered_position_proxy_untempered_residual",
        future_rounds=future_rounds,
        warmup_rounds=warmup_rounds,
        batch=adapter.batch,
        proposed_rounds=0,
        proposed_positions=0,
        accepted_positions=0,
        corrected_positions=0,
        verified_blocks=0,
        draft_diffusion_calls=0,
        residual_trials=0,
        residual_draws=0,
        rounds=[],
    )
    if kernel is not None:
        trace.update(
            proposal="shared_affine_gaussian_ddpm",
            correction="exact_diagonal_gaussian_kernel_coupling",
            acceptance="per_transition_adaptive_gaussian_coupling",
            image_backend="gaussian",
            acceptance_scope="DDPM transitions; see inner_* counts",
        )
    memory = None
    while state.round_id < rounds:
        if state.round_id < warmup_rounds:
            following, selected = next_group(state, rounds)
            feature = adapter.views([state])[0]
            dist = adapter.distributions([feature], [selected], bank)[0]
            if observer:
                observer(state, memory, selected, dist, "native", feature)
            trace["rounds"].append(
                dict(round_id=state.round_id, action="native", positions=int(selected.sum()))
            )
            state, memory = advance(state, following, selected, dist.sample), feature
            continue
        # The mask schedule can be planned without reading any future values.
        schedule, candidate = [], state.clone()
        for _ in range(min(future_rounds, rounds - state.round_id)):
            following, selected = next_group(candidate, rounds)
            schedule.append((following, selected))
            candidate.mask, candidate.round_id = following, candidate.round_id + 1
        union = state.mask & ~candidate.mask
        proposed = None
        if not blocked_native:
            expand = adapter.expand
            initial, transitions = bank.select(union, cfg)
            conditioning = draft.image(
                memory,
                expand(state.tokens),
                expand(state.mask),
                expand(union),
                state.round_id,
                rounds,
                shape,
            ).flatten(0, 1)
            proposed = sample_distribution(
                draft.image_head, conditioning, initial, transitions, cfg
            )
            trace["draft_diffusion_calls"] += 1
            trace["proposed_rounds"] += len(schedule)
            trace["proposed_positions"] += int(union.sum())
        # One complete encoder/Qwen/decoder and ONE target DDPM for the block.
        feature = adapter.views([state])[0]
        verified = adapter.distributions([feature], [union], bank)[0]
        trace["verified_blocks"] += 1
        if blocked_native:
            samples, accepted, correction = (
                verified.sample,
                torch.zeros(int(union.sum()), device=target.device, dtype=torch.bool),
                {},
            )
        else:
            samples, accepted, correction = correct_positions(
                proposed,
                verified,
                generator=acceptance_rng,
                residual_generator=residual_rng,
                temperature=inner_temperature,
            )
        if observer:
            # Preserve the exact student input state/union, not a fabricated
            # intra-block prefix that this parallel proposal never observed.
            observer(
                state,
                memory,
                union,
                replace(verified, sample=samples),
                "block_native" if blocked_native else "cspd_block",
                feature,
            )
        if not blocked_native:
            trace["accepted_positions"] += int(accepted.sum())
            trace["corrected_positions"] += int((~accepted).sum())
        trace["residual_trials"] += correction.get("residual_trials", 0)
        trace["residual_draws"] += correction.get("residual_draws", 0)
        trace["rounds"].append(
            dict(
                round_id=state.round_id,
                action=mode,
                completed_rounds=len(schedule),
                positions=int(union.sum()),
                accepted_positions=int(accepted.sum()),
                proposal_rms=(
                    float(proposed.sample.float().square().mean().sqrt())
                    if proposed is not None
                    else None
                ),
                target_rms=float(verified.sample.float().square().mean().sqrt()),
                **correction,
            )
        )
        tokens = state.tokens.clone()
        tokens[union] = samples.to(tokens.dtype)
        state = replace(state, tokens=tokens, mask=candidate.mask, round_id=candidate.round_id)
        memory = feature
    trace.update(adapter.stats)
    trace["completed_rounds"] = state.round_id
    out = (
        state.tokens.reshape(adapter.batch, *shape, -1).clone()
        if return_latents
        else adapter.decode(state)
    )
    return out, trace
