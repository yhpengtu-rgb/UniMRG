"""One DFlash core, two modality adapters and the shared frozen target DiffLoss."""

from dataclasses import asdict, dataclass, fields
from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2Config
from transformers.cache_utils import Cache
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2MLP,
    Qwen2PreTrainedModel,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    repeat_kv,
    rotate_half,
)


# DFlash for Transformers 4.45. Source hashes and licenses are in upstream.lock.json and licenses/.
def _sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    # Official DFlash expects the newer Transformers attention registry. Qwen2
    # uses the same GQA expansion and torch SDPA tensor conventions.
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    output = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout, is_causal=False, scale=scaling
    )
    return output.transpose(1, 2).contiguous(), None


def _attention_mask(query, key, *, is_causal, sliding_window):
    query_position = (
        key.shape[-2] - query.shape[-2] + torch.arange(query.shape[-2], device=query.device)[:, None]
    )
    key_position = torch.arange(key.shape[-2], device=query.device)[None, :]
    visible = torch.ones((query.shape[-2], key.shape[-2]), dtype=torch.bool, device=query.device)
    if is_causal:
        visible &= key_position <= query_position
    if sliding_window is not None:
        visible &= query_position - key_position < sliding_window
        if not is_causal:
            visible &= key_position - query_position < sliding_window
    return visible[None, None]


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3DFlashAttention(nn.Module):
    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        layer_types = getattr(config, "layer_types", None)
        layer_type = layer_types[layer_idx] if layer_types else "full_attention"
        is_causal = getattr(config, "is_causal", None)
        self.is_causal = layer_type == "sliding_attention" if is_causal is None else bool(is_causal)
        self.sliding_window = config.sliding_window if layer_type == "sliding_attention" else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden.shape[1]
        q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, -1, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k_ctx = self.k_proj(target_hidden)
        k_noise = self.k_proj(hidden_states)
        v_ctx = self.v_proj(target_hidden)
        v_noise = self.v_proj(hidden_states)
        k = torch.cat([k_ctx, k_noise], dim=1).view(bsz, ctx_len + q_len, -1, self.head_dim)
        v = torch.cat([v_ctx, v_noise], dim=1).view(bsz, ctx_len + q_len, -1, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)
        if attention_mask is None and (self.is_causal or self.sliding_window is not None):
            attention_mask = _attention_mask(
                q, k, is_causal=self.is_causal, sliding_window=self.sliding_window
            )
        attn_output, attn_weights = _sdpa(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Qwen3DFlashDecoderLayer(nn.Module):
    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.self_attn = Qwen3DFlashAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        target_hidden: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class DFlashDraftModel(Qwen2PreTrainedModel):
    config_class = Qwen2Config
    _no_split_modules: ClassVar[list[str]] = ["Qwen3DFlashDecoderLayer"]

    def __init__(self, config) -> None:
        super().__init__(config)
        self.config = config
        self.layers = nn.ModuleList(
            [Qwen3DFlashDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.target_layer_ids = config.dflash_config["target_layer_ids"]
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)
        # Keep the original DFlash initialization order for seeded training.
        # SharedDraft replaces this projection with its two modality adapters.
        self.fc = nn.Linear(len(self.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.block_size = config.dflash_config["block_size"]
        self.post_init()

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        noise_embedding: torch.Tensor | None = None,
        target_hidden: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool = False,
        memory_norm=None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = noise_embedding
        target_hidden = (self.hidden_norm if memory_norm is None else memory_norm)(self.fc(target_hidden))
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=target_hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return self.norm(hidden_states)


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
    intermediate_size: int | None = None
    lightweight_text: bool = False
    task_embeddings: bool = True
    separate_image_norm: bool = False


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
            intermediate_size=c.intermediate_size or c.width * 4,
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
        if c.lightweight_text or c.separate_image_norm or not c.task_embeddings:
            raise ValueError("Expected a V2 shared core with task embeddings")
        self.core = DFlashDraftModel(q)
        self.core.fc = nn.Identity()
        if not c.text_target_basis or c.image_head_mode != "shared_target":
            raise ValueError("U reuses target embeddings, LM head and DiffLoss")
        # Official fc assumes equal target/draft widths. Modality adapters own
        # that mapping here, so the shared core consumes already adapted memory.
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
        count = position_ids.shape[1] - features.shape[1]
        memory = self.text_memory(features)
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

    def text_blocks(self, features, answer, prefix_length, anchors, embedding, *, full_output=False):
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
        hidden = self.transformer_blocks(memory, answer, prefix_length, anchors, embedding)
        offsets = torch.arange(width, device=features.device).expand(count, -1)
        label_positions = anchors[:, None] + 1 + offsets
        valid = label_positions < answer.shape[1]
        labels = answer[0, label_positions.clamp_max(answer.shape[1] - 1)].masked_fill(~valid, 0)
        if full_output:
            return (hidden.reshape(1, count * width, -1), labels.reshape(1, -1), offsets.flatten(), valid)
        return hidden[valid][None], labels[valid][None], offsets[valid]

    def transformer_blocks(self, memory, answer, prefix_length, anchors, embedding):
        count, width = anchors.numel(), self.settings.block_size
        device = memory.device
        # Keep the full inference query block near EOS; mask only its labels.
        query = self.mask_embedding[None, None].expand(count, width + 1, -1).clone()
        query[:, 0] = embedding(answer[:, anchors])[0]
        query = query + self.task_embedding.weight[0]
        query = query.reshape(1, count * (width + 1), -1)
        blocks = torch.arange(count, device=device).repeat_interleave(width + 1)
        end = (prefix_length + anchors).repeat_interleave(width + 1)
        context_mask = torch.arange(memory.shape[1], device=device)[None, :] < end[:, None]
        query_mask = blocks[:, None] == blocks[None, :]
        mask = torch.cat((context_mask, query_mask), -1)[None, None]
        positions = (
            prefix_length + anchors[:, None] + torch.arange(width + 1, device=device)[None]
        ).flatten()
        pos = torch.cat((torch.arange(memory.shape[1], device=device), positions))[None]
        hidden = self.core(target_hidden=memory, noise_embedding=query, position_ids=pos, attention_mask=mask)
        return hidden.reshape(count, width + 1, -1)[:, 1:]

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
        query = state + latent
        query = query + self.task_embedding.weight[1]
        query = query[selected].reshape(batch, -1, state.shape[-1])
        indices = torch.arange(count, device=tokens.device).expand(batch, -1)
        positions = torch.cat((indices, indices[selected].reshape(batch, -1)), 1)
        hidden = self.core(
            target_hidden=memory,
            noise_embedding=query,
            position_ids=positions,
            memory_norm=getattr(self, "image_hidden_norm", None),
        )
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
