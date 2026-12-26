"""Native MAR state, mask schedule and target feature adapter."""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from transformers import DynamicCache


# Position-indexed noise keeps the native teacher and quality baseline reproducible.
def p_sample_with_noise(
    self,
    model,
    x,
    t,
    inter_noise,
    clip_denoised=True,
    denoised_fn=None,
    cond_fn=None,
    model_kwargs=None,
    temperature=1.0,
):
    """CSpD DDPM step with explicit indexed noise."""
    out = self.p_mean_variance(
        model, x, t, clip_denoised=clip_denoised, denoised_fn=denoised_fn, model_kwargs=model_kwargs
    )
    noise = inter_noise
    nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))  # no noise when t == 0
    if cond_fn is not None:
        out["mean"] = self.condition_mean(cond_fn, out, x, t, model_kwargs=model_kwargs)
    # scale the noise by temperature
    var = torch.exp(0.5 * out["log_variance"]) * temperature
    sample = out["mean"] + nonzero_mask * var * noise

    return {
        "sample": sample,
        "pred_xstart": out["pred_xstart"],
        "means": out["mean"],
        "vars": var,
        "log_variance": 0.5 * out["log_variance"],
    }


@dataclass
class Distribution:
    sample: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    trajectory_log_std: torch.Tensor


class NoiseBank:
    def __init__(self, batch, positions, steps, channels, device, dtype, seed):
        generator = torch.Generator(device=device).manual_seed(seed)
        self.initial = torch.randn(
            batch, positions, channels, generator=generator, device=device, dtype=dtype
        )
        # Native p_sample uses randn_like(x): the initial state has model dtype,
        # then FP32 diffusion coefficients promote subsequent states to FP32.
        # Store promoted values, retaining the first step's native quantization.
        promoted = torch.promote_types(dtype, torch.float32)
        self.transitions = torch.empty(steps, batch, positions, channels, device=device, dtype=promoted)
        self.transitions[-1] = torch.randn(
            batch, positions, channels, generator=generator, device=device, dtype=dtype
        )
        if steps > 1:
            self.transitions[:-1] = torch.randn(
                steps - 1, batch, positions, channels, generator=generator, device=device, dtype=promoted
            )

    def select(self, selected, cfg):
        # selected is real-image batch only. CFG copies use identical indexed noise.
        initial = self.initial[selected]
        transitions = self.transitions[:, selected]
        if cfg != 1:
            initial = torch.cat((initial, initial))
            transitions = torch.cat((transitions, transitions), 1)
        return initial, transitions


@torch.no_grad()
def sample_distribution(head, conditioning, initial, transitions, cfg=3.0, temperature=1.0):
    if getattr(head, "use_ddim", False):
        raise ValueError("CSpD adapter requires DDPM; DDIM eta=0 has no Gaussian ratio contract")
    if temperature != 1.0:
        raise ValueError("Initial CSpD trajectory-score contract fixes temperature=1")
    sampler = head.gen_diffusion
    if transitions.shape != (sampler.num_timesteps, *initial.shape):
        raise ValueError("Diffusion noise shape/time grid mismatch")
    model = head.net.forward_with_cfg if cfg != 1 else head.net.forward
    kwargs = dict(c=conditioning, **({"cfg_scale": cfg} if cfg != 1 else {}))
    image, log_std, last = initial, 0.0, None
    # The official progressive loop hardcodes .cuda(). Only device placement and
    # manager storage are adapted; each actual step calls the original function.
    for step in reversed(range(sampler.num_timesteps)):
        time = torch.full((image.shape[0],), step, device=image.device, dtype=torch.long)
        last = p_sample_with_noise(
            sampler,
            model,
            image,
            time,
            transitions[step].to(image.dtype),
            clip_denoised=False,
            model_kwargs=kwargs,
            temperature=temperature,
        )
        if step:
            log_std = log_std + last["log_variance"].float()
        image = last["sample"]
    real = image.shape[0] // 2 if cfg != 1 else image.shape[0]
    return Distribution(
        image[:real],
        last["means"][:real],
        last["vars"][:real],
        torch.as_tensor(log_std, device=image.device).expand_as(image)[:real],
    )


@dataclass
class MARState:
    tokens: torch.Tensor
    mask: torch.Tensor
    order: torch.Tensor
    round_id: int

    def clone(self):
        return replace(self, tokens=self.tokens.clone(), mask=self.mask.clone())


def next_group(state, rounds):
    """Exactly the existing Harmon cosine/floor/minimum-progress schedule."""
    if not 0 <= state.round_id < rounds:
        raise ValueError("Round outside native schedule")
    mask = state.mask
    ratio = np.cos(math.pi / 2.0 * (state.round_id + 1) / rounds)
    length = torch.tensor([np.floor(mask.shape[1] * ratio)], device=mask.device)
    length = torch.maximum(torch.ones_like(length), torch.minimum(mask.sum(-1, keepdim=True) - 1, length))
    from src.models.harmon import mask_by_order

    following = mask_by_order(length[0], state.order, mask.shape[0], mask.shape[1])
    selected = mask.bool() if state.round_id == rounds - 1 else mask.bool() ^ following
    if state.round_id == rounds - 1:
        following = torch.zeros_like(mask)
    if (selected & ~mask).any() or not selected.any():
        raise RuntimeError("Native schedule did not advance monotonically")
    return following.bool(), selected


def advance(state, following, selected, samples):
    tokens = state.tokens.clone()
    tokens[selected] = samples.to(tokens.dtype)
    return MARState(tokens, following, state.order, state.round_id + 1)


class NativeMAR:
    def __init__(self, target, conditions, shape, rounds=64, cfg=3.0, kernel=None):
        if getattr(target.mar.diffloss, "use_ddim", False):
            raise ValueError("V8 continuous verification uses DDPM only")
        if rounds < 1:
            raise ValueError("rounds must be positive")
        self.target, self.conditions, self.shape = target, conditions, tuple(shape)
        self.rounds, self.cfg = rounds, cfg
        self.factor = 2 if cfg != 1 else 1
        self.batch = conditions["input_ids"].shape[0] // self.factor
        if conditions["input_ids"].shape[0] != self.factor * self.batch:
            raise ValueError("Invalid CFG batch")
        self.stats = dict(
            encoder_calls=0,
            decoder_batches=0,
            diffusion_calls=0,
            target_prefills=0,
            correction_backbone_calls=0,
        )
        self.prefix = None
        self.kernel = kernel

    def expand(self, value):
        return torch.cat((value, value)) if self.factor == 2 else value

    def initial(self):
        count = math.prod(self.shape)
        tokens = torch.zeros(
            self.batch, count, self.target.token_embed_dim, device=self.target.device, dtype=self.target.dtype
        )
        order = self.target.mar.sample_orders(self.batch, seq_len=count)
        return MARState(
            tokens, torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool), order, 0
        )

    @torch.no_grad()
    def prefill(self):
        embedding = self.target.llm.get_input_embeddings()(self.conditions["input_ids"])
        # Match native sample(): the prefill passes no mask; later visual calls
        # use prepare_forward_input's existing attention/position convention.
        out = self.target.llm_model(
            inputs_embeds=embedding, past_key_values=DynamicCache(), return_dict=True, use_cache=True
        )
        self.prefix = out.past_key_values.to_legacy_cache()
        self.stats["target_prefills"] += 1

    @torch.no_grad()
    def encode(self, state):
        if self.prefix is None:
            self.prefill()
        # Request-local independent caches. No rejected view may mutate prefix KV.
        cache = DynamicCache.from_legacy_cache(tuple((k.clone(), v.clone()) for k, v in self.prefix))
        self.stats["encoder_calls"] += 1
        return self.target.forward_mae_encoder(
            self.expand(state.tokens).reshape(self.factor * self.batch, *self.shape, -1),
            self.expand(state.mask).to(self.target.dtype),
            past_key_values=cache,
            attention_mask=self.conditions["attention_mask"],
        )

    def _decoder_input(self, encoded, mask):
        """Minimal ragged-to-grid glue from native forward_mae_decoder.

        Existing mae_decoder_prepare hardcodes the training resolution; this
        adapter retains native interpolated 2D positions without editing MAR.
        """
        mar = self.target.mar
        values = mar.decoder_embed(encoded)
        mask_buffer = torch.cat((mask.new_zeros(mask.shape[0], mar.buffer_size), mask), 1)
        grid = mar.mask_token.repeat(mask.shape[0], mask_buffer.shape[1], 1).to(values.dtype)
        grid[(~mask_buffer).nonzero(as_tuple=True)] = values.reshape(-1, values.shape[-1])
        return grid + mar.get_decoder_pos_embed(h=self.shape[0], w=self.shape[1])

    @torch.no_grad()
    def views(self, states):
        encodings = [self.encode(state) for state in states]
        mar = self.target.mar
        grid = torch.cat([self._decoder_input(x, self.expand(s.mask)) for x, s in zip(encodings, states)])
        for block in mar.decoder_blocks:
            grid = block(grid)
        grid = mar.decoder_norm(grid)[:, mar.buffer_size :]
        grid = grid + mar.get_diffusion_pos_embed(h=self.shape[0], w=self.shape[1])
        self.stats["decoder_batches"] += 1
        features = list(grid.split(self.factor * self.batch))
        if self.kernel is not None:
            self.kernel.on_views(self, states, features)
        return features

    @torch.no_grad()
    def distributions(self, features, groups, bank):
        if self.kernel is not None:
            output = self.kernel.distributions(self, features, groups, bank)
            if output is not None:
                return output
        positives, negatives, noises, transitions, counts = [], [], [], [], []
        for feature, selected in zip(features, groups):
            positives.append(feature[: self.batch][selected])
            if self.factor == 2:
                negatives.append(feature[self.batch :][selected])
            initial, steps = bank.select(selected, self.cfg)
            n = int(selected.sum())
            noises.append(initial[:n])
            transitions.append(steps[:, :n])
            counts.append(n)
        cond = torch.cat(positives + negatives)
        initial, steps = torch.cat(noises), torch.cat(transitions, 1)
        if self.factor == 2:
            initial, steps = torch.cat((initial, initial)), torch.cat((steps, steps), 1)
        distribution = sample_distribution(self.target.mar.diffloss, cond, initial, steps, cfg=self.cfg)
        self.stats["diffusion_calls"] += 1
        output, offset = [], 0
        for count in counts:
            output.append(
                Distribution(
                    **{
                        key: getattr(distribution, key)[offset : offset + count]
                        for key in distribution.__dataclass_fields__
                    }
                )
            )
            offset += count
        return output

    def decode(self, state):
        # Native decode divides its argument in-place. Preserve committed state.
        return self.target.decode(state.tokens.reshape(self.batch, *self.shape, -1).clone())


# The CSpD baseline verifies positions at block start. Gaussian sampling reuses
# this outer schedule and performs its own verification inside the DDPM chain.
@torch.inference_mode()
def sample_blocks(
    target,
    conditions,
    *,
    shape=(32, 32),
    rounds=64,
    cfg=3.0,
    future_rounds=4,
    seed=42,
    mode="block-native",
    warmup_rounds=1,
    observer=None,
    return_latents=False,
    kernel=None,
):
    if mode != "block-native" or future_rounds < 1 or not 1 <= warmup_rounds <= rounds:
        raise ValueError("Invalid MAR block schedule")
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
    trace = dict(
        mode=mode,
        context="approximate_block_start",
        proposal="none",
        correction="none",
        acceptance="none",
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
        # One complete encoder/Qwen/decoder and ONE target DDPM for the block.
        feature = adapter.views([state])[0]
        verified = adapter.distributions([feature], [union], bank)[0]
        trace["verified_blocks"] += 1
        samples = verified.sample
        if observer:
            # Preserve the exact student input state/union, not a fabricated
            # intra-block prefix that this parallel proposal never observed.
            observer(
                state,
                memory,
                union,
                replace(verified, sample=samples),
                "block_native",
                feature,
            )
        trace["rounds"].append(
            dict(
                round_id=state.round_id,
                action=mode,
                completed_rounds=len(schedule),
                positions=int(union.sum()),
                accepted_positions=0,
                proposal_rms=None,
                target_rms=float(verified.sample.float().square().mean().sqrt()),
            )
        )
        tokens = state.tokens.clone()
        tokens[union] = samples.to(tokens.dtype)
        state = replace(state, tokens=tokens, mask=candidate.mask, round_id=candidate.round_id)
        memory = feature
    trace.update(adapter.stats)
    trace["completed_rounds"] = state.round_id
    out = state.tokens.reshape(adapter.batch, *shape, -1).clone() if return_latents else adapter.decode(state)
    return out, trace


@torch.inference_mode()
def sample_images(target, draft, conditions, *, mode="block-native", rounds=64, **kwargs):
    if mode == "native":
        kwargs["warmup_rounds"] = rounds
        output, trace = sample_blocks(target, conditions, mode="block-native", rounds=rounds, **kwargs)
        trace.update(
            mode="native", context="exact_per_round", proposal="none", correction="none", acceptance="none"
        )
        return output, trace
    return sample_blocks(target, conditions, mode=mode, rounds=rounds, **kwargs)
