"""Native MAR state, mask schedule and target feature adapter."""

from dataclasses import dataclass, replace
import math
import numpy as np
import torch
from transformers import DynamicCache

from src.models.harmon import mask_by_order
from .continuous import Distribution, sample_distribution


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
    length = torch.maximum(
        torch.ones_like(length), torch.minimum(mask.sum(-1, keepdim=True) - 1, length)
    )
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
            self.batch,
            count,
            self.target.token_embed_dim,
            device=self.target.device,
            dtype=self.target.dtype,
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
            inputs_embeds=embedding,
            past_key_values=DynamicCache(),
            return_dict=True,
            use_cache=True,
        )
        self.prefix = out.past_key_values.to_legacy_cache()
        self.stats["target_prefills"] += 1

    @torch.no_grad()
    def encode(self, state):
        if self.prefix is None:
            self.prefill()
        # Request-local independent caches. No rejected view may mutate prefix KV.
        cache = DynamicCache.from_legacy_cache(
            tuple((k.clone(), v.clone()) for k, v in self.prefix)
        )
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
        grid = torch.cat(
            [self._decoder_input(x, self.expand(s.mask)) for x, s in zip(encodings, states)]
        )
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
        distribution = sample_distribution(
            self.target.mar.diffloss, cond, initial, steps, cfg=self.cfg
        )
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


@torch.inference_mode()
def sample_images(target, draft, conditions, *, mode="cspd", rounds=64, **kwargs):
    from .cspd import sample_cspd

    if mode == "native":
        kwargs["warmup_rounds"] = rounds
        output, trace = sample_cspd(
            target, None, conditions, mode="block-native", rounds=rounds, **kwargs
        )
        trace.update(
            mode="native",
            context="exact_per_round",
            proposal="none",
            correction="none",
            acceptance="none",
        )
        return output, trace
    return sample_cspd(target, draft, conditions, mode=mode, rounds=rounds, **kwargs)
