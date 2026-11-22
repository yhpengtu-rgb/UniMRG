"""One DFlash core, two modality adapters and the shared frozen target DiffLoss."""

from dataclasses import asdict, dataclass, fields

import torch
from torch import nn
from transformers import Qwen2Config

from .upstream import DFlashDraftModel


@dataclass
class DraftConfig:
    width: int = 1536
    layers: int = 3
    heads: int = 12
    kv_heads: int = 2
    text_layers: tuple = (1, 7, 13, 19, 25)
    block_size: int = 8
    text_target_basis: bool = True
    image_head_mode: str = "shared_target"
    gaussian_head: bool = False


class SharedDraft(nn.Module):
    def __init__(self, target, config=None):
        super().__init__()
        values = asdict(config) if isinstance(config, DraftConfig) else dict(config or {})
        if any(
            values.get(key)
            for key in ("local_conv", "selector_rank", "selector_ready", "image_noise_queries")
        ):
            raise ValueError("UniDraft supports the U architecture only")
        # Older U checkpoints contain inactive head/convolution/selector fields.
        names = {f.name for f in fields(DraftConfig)}
        self.settings = DraftConfig(**{k: v for k, v in values.items() if k in names})
        c = self.settings
        if (
            not c.text_layers
            or min(c.text_layers) < 0
            or max(c.text_layers) >= len(target.llm_model.layers)
            or len(set(c.text_layers)) != len(c.text_layers)
        ):
            raise ValueError("Target feature layer outside Qwen")
        if c.width % c.heads or c.heads % c.kv_heads:
            raise ValueError("Invalid draft attention dimensions")
        q = Qwen2Config(
            hidden_size=c.width,
            intermediate_size=c.width * 4,
            num_hidden_layers=c.layers,
            num_attention_heads=c.heads,
            num_key_value_heads=c.kv_heads,
            vocab_size=target.llm.config.vocab_size,
            max_position_embeddings=target.llm.config.max_position_embeddings,
            rope_theta=target.llm.config.rope_theta,
            attention_dropout=0.0,
            attention_bias=False,
            num_target_layers=len(target.llm_model.layers),
            dflash_config=dict(target_layer_ids=list(c.text_layers), block_size=c.block_size),
        )
        self.core = DFlashDraftModel(q)
        if not c.text_target_basis or c.image_head_mode != "shared_target":
            raise ValueError("U reuses target embeddings, LM head and DiffLoss")
        # Official fc assumes equal target/draft widths. Modality adapters own
        # that mapping here, so the shared core consumes already adapted memory.
        self.core.fc = nn.Identity()
        hidden = target.llm.config.hidden_size
        latent = target.mar.diffloss.in_channels
        if c.width != hidden:
            raise ValueError("Direct shared text embedding/head requires target hidden width")
        self.text_memory = nn.Linear(hidden * len(c.text_layers), c.width, bias=False)
        self.mask_embedding = nn.Parameter(torch.empty(c.width))
        nn.init.normal_(self.mask_embedding, std=0.02)
        self.image_memory = nn.Linear(target.mar.decoder_embed_dim, c.width, bias=False)
        self.latent_input = nn.Linear(latent, c.width, bias=False)
        self.state_input = nn.Linear(4, c.width, bias=False)  # x, y, unknown, round
        self.task_embedding = nn.Embedding(2, c.width)
        if c.text_target_basis:
            # Match DFlash's frozen target embedding/LM-head representation.
            # The target has no trained diffusion mask token; use its existing
            # pad/EOS embedding as a fixed query initializer and train the core.
            mask_id = getattr(target.tokenizer, "pad_token_id", None)
            if mask_id is None:
                mask_id = target.tokenizer.eos_token_id
            with torch.no_grad():
                self.mask_embedding.copy_(target.llm.get_input_embeddings().weight[mask_id])
                self.task_embedding.weight[0].zero_()
            self.mask_embedding.requires_grad_(False)
        # The frozen head is owned by target: never cast, save or optimize it twice.
        object.__setattr__(self, "image_head", target.mar.diffloss)
        self.image_output = nn.Linear(c.width, target.mar.decoder_embed_dim, bias=False)
        nn.init.zeros_(self.image_output.weight)
        if c.gaussian_head:
            from .gaussian import GaussianHead

            self.gaussian = GaussianHead(target.mar.decoder_embed_dim, latent)

    def specification(self):
        return asdict(self.settings)

    def text(self, features, anchor_embedding, position_ids, *, cache=None):
        memory = self.text_memory(features)
        count = position_ids.shape[1] - memory.shape[1]
        queries = self.mask_embedding[None, None].expand(memory.shape[0], count, -1).clone()
        queries[:, 0] = anchor_embedding[:, 0]
        queries = queries + self.task_embedding.weight[0]
        return self.core(
            target_hidden=memory,
            noise_embedding=queries,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=cache is not None,
        )[:, 1:]

    def text_blocks(
        self, features, answer, prefix_length, anchors, embedding, *, full_output=False
    ):
        """DFlash training mask: each query block sees only its legal prefix.

        Project teacher memory once. Queries see their own block bidirectionally,
        never other blocks or teacher states at/after their anchor. This uses the
        pinned upstream forward/attention with an explicit SDPA boolean mask.
        """
        if features.shape[0] != 1 or answer.shape[0] != 1:
            raise ValueError("Packed anchors require one source trajectory")
        memory = self.text_memory(features)
        anchors = torch.as_tensor(anchors, device=features.device, dtype=torch.long)
        count, width = anchors.numel(), self.settings.block_size
        if count < 1 or bool(((anchors < 0) | (anchors >= answer.shape[1] - 1)).any()):
            raise ValueError("Training anchor has no legal continuation")
        if int((prefix_length + anchors).max()) > memory.shape[1]:
            raise ValueError("Missing teacher prefix features")
        # Keep the full inference query block near EOS; mask only its labels.
        query = self.mask_embedding[None, None].expand(count, width + 1, -1).clone()
        query[:, 0] = embedding(answer[:, anchors])[0]
        query = (query + self.task_embedding.weight[0]).reshape(1, count * (width + 1), -1)
        blocks = torch.arange(count, device=features.device).repeat_interleave(width + 1)
        end = (prefix_length + anchors).repeat_interleave(width + 1)
        context_mask = torch.arange(memory.shape[1], device=features.device)[None, :] < end[:, None]
        query_mask = blocks[:, None] == blocks[None, :]
        mask = torch.cat((context_mask, query_mask), -1)[None, None]
        positions = (
            prefix_length + anchors[:, None] + torch.arange(width + 1, device=features.device)[None]
        ).flatten()
        pos = torch.cat((torch.arange(memory.shape[1], device=features.device), positions))[None]
        hidden = self.core(
            target_hidden=memory, noise_embedding=query, position_ids=pos, attention_mask=mask
        )
        hidden = hidden.reshape(count, width + 1, -1)[:, 1:]
        offsets = torch.arange(width, device=features.device).expand(count, -1)
        label_positions = anchors[:, None] + 1 + offsets
        valid = label_positions < answer.shape[1]
        labels = answer[0, label_positions.clamp_max(answer.shape[1] - 1)].masked_fill(~valid, 0)
        if full_output:
            return (
                hidden.reshape(1, count * width, -1),
                labels.reshape(1, -1),
                offsets.flatten(),
                valid,
            )
        return hidden[valid][None], labels[valid][None], offsets[valid]

    def image(self, features, tokens, mask, selected, round_id, rounds, shape):
        if not (selected.sum(1) == selected.sum(1)[0]).all():
            raise ValueError("Draft batches require equal query counts; group requests first")
        batch, count = mask.shape
        h, w = shape
        if h * w != count:
            raise ValueError("Grid and mask disagree")
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=tokens.device),
            torch.linspace(-1, 1, w, device=tokens.device),
            indexing="ij",
        )
        state = torch.stack(
            (
                xx.flatten().expand(batch, -1),
                yy.flatten().expand(batch, -1),
                mask.float(),
                torch.full_like(mask.float(), round_id / rounds),
            ),
            -1,
        )
        state = self.state_input(state.to(tokens.dtype))
        # Mask before reading latent values; future candidate values must not leak.
        latent = self.latent_input(tokens.masked_fill(mask[..., None], 0))
        memory = self.image_memory(features) + state + latent
        query = (state + latent + self.task_embedding.weight[1])[selected].reshape(
            batch, -1, state.shape[-1]
        )
        indices = torch.arange(count, device=tokens.device).expand(batch, -1)
        positions = torch.cat((indices, indices[selected].reshape(batch, -1)), 1)
        hidden = self.core(target_hidden=memory, noise_embedding=query, position_ids=positions)
        base = features[selected].reshape(batch, -1, features.shape[-1])
        return base + self.image_output(hidden)


class TargetFeatures:
    """Request-scoped selected-layer taps; handles are always removed."""

    def __init__(self, target, layers):
        self.target, self.layers = target, tuple(layers)
        self.values, self.handles = {}, []

    def __enter__(self):
        for index in self.layers:

            def capture(module, inputs, output, key=index):
                self.values[key] = (output[0] if isinstance(output, tuple) else output).detach()

            # HF hidden_states[-1] is final-norm output, while a last-block
            # hook would expose pre-norm values and disagree with DFlash.
            module = (
                self.target.llm_model.norm
                if index == len(self.target.llm_model.layers) - 1
                else self.target.llm_model.layers[index]
            )
            self.handles.append(module.register_forward_hook(capture))
        return self

    def get(self):
        if set(self.values) != set(self.layers):
            raise RuntimeError("Target features not captured")
        return torch.cat([self.values[i] for i in self.layers], -1)

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
