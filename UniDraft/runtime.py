"""Target identity, compatible checkpoints and portable repository paths."""

import hashlib
import json
from pathlib import Path
import torch
from .model import SharedDraft
from .upstream import provenance
from .protocol import DRAFT_FORMAT, json_digest, validate_target, validate_protocol

EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parent
HARMON = REPO / "Harmon"


def write(path, value):
    from .native import write as existing_write

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_write(path, value)


def normalize_model_config(value):
    if isinstance(value, dict):
        return {
            k: normalize_model_config(v)
            for k, v in value.items()
            if k not in ("pretrained_model_name_or_path", "ckpt_path", "pretrained_pth")
        }
    if isinstance(value, (tuple, list)):
        return [normalize_model_config(v) for v in value]
    if callable(value):
        return value.__module__ + "." + value.__qualname__
    if type(value).__module__ == "torch":
        return str(value)
    return value


def validate_model_config(model):
    expected = json.loads((EXPERIMENT / "configs/target_contract.json").read_text())["model"]
    if normalize_model_config(model) != expected:
        raise ValueError("Target architecture/settings differ from the native U target")


def require_experiment_output(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f"Use a fresh output directory: {path}")
    path.mkdir(parents=True)
    return path


def load_target(args):
    from .native import load_variant

    model, metadata = load_variant("u_target", args.target_config, args.target_checkpoint, args)
    if model.dllm or any(p.requires_grad for p in model.parameters()):
        raise ValueError("U requires a frozen native AR target")
    contract = json.loads((EXPERIMENT / "configs/target_contract.json").read_text())
    # Raw config paths changed in migration. This lineage alias is accepted only
    # after the complete resolved model config was checked in load_variant.
    metadata["compatible_source_config_sha256"] = contract["source_config_sha256"]
    return model, bind_target(model, metadata, args)


def state_digest(module):
    digest = hashlib.sha256()
    for name, value in sorted(full_target_state(module).items()):
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(
            memoryview(value.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
        )
    return digest.hexdigest()


def bind_target(model, metadata, args):
    tokenizer = model.tokenizer
    tokenizer_state = dict(
        vocab=tokenizer.get_vocab(),
        specials=tokenizer.special_tokens_map,
        backend=tokenizer.backend_tokenizer.to_str(),
        padding_side=tokenizer.padding_side,
        truncation_side=tokenizer.truncation_side,
    )
    return dict(
        metadata,
        full_state_sha256=state_digest(model),
        tokenizer_sha256=json_digest(tokenizer_state),
        prompt_template_sha256=json_digest(model.prompt_template),
        inference_protocol=args.inference_protocol,
        protocol_overrides=args.protocol_overrides,
        allow_protocol_override=args.allow_protocol_override,
    )


def draft_settings(args):
    return dict(block_size=args.block_size)


def load_draft(target, path=None, settings=None, target_metadata=None, *, training=False):
    state = torch.load(path, map_location="cpu", weights_only=False) if path else None
    if state and state.get("format") != DRAFT_FORMAT:
        raise ValueError("Legacy/unsupported V8 checkpoint; use v2 training data/weights")
    if state and state.get("upstream") != provenance():
        raise ValueError("Draft source identity differs from the supported V8 lineage")
    if state:
        if target_metadata is None:
            raise ValueError(
                "Draft loading requires a complete target identity and inference protocol"
            )
        validate_target(state["target"], target_metadata)
        differences = validate_protocol(
            state["inference_protocol"], target_metadata["inference_protocol"], True
        )
        if differences and not target_metadata.get("allow_protocol_override", False):
            validate_protocol(state["inference_protocol"], target_metadata["inference_protocol"])
        if (
            int(target_metadata["inference_protocol"]["diffusion_steps"])
            != target.mar.diffloss.gen_diffusion.num_timesteps
        ):
            raise ValueError("Runtime target sampler disagrees with the declared protocol")
    draft = SharedDraft(target, state["draft_config"] if state else settings)
    if (
        target_metadata
        and target_metadata["inference_protocol"]["image_mode"] == "gaussian"
        and not draft.settings.gaussian_head
    ):
        raise ValueError("Gaussian sampling requires a trained Gaussian head")
    if (
        target_metadata
        and target_metadata["inference_protocol"]["image_mode"] == "cspd"
        and draft.settings.image_head_mode != "shared_target"
    ):
        raise ValueError("CSpD repaired contract requires the shared pretrained target image head")
    dtype = torch.float32 if training else target.dtype
    draft.to(device=target.device, dtype=dtype)
    if hasattr(draft, "gaussian"):
        draft.gaussian.float()
    if state:
        draft.load_state_dict(state["draft"], strict=True)
    return draft.eval()


def save_draft(path, draft, target_metadata, **extra):
    validate_target(target_metadata, target_metadata)
    protocol = target_metadata["inference_protocol"]
    validate_protocol(protocol, protocol)
    if int(protocol["diffusion_steps"]) != draft.image_head.gen_diffusion.num_timesteps:
        raise ValueError("Saved protocol and draft diffusion grid disagree")
    torch.save(
        dict(
            format=DRAFT_FORMAT,
            draft_config=draft.specification(),
            draft={k: v.detach().cpu() for k, v in draft.state_dict().items()},
            target=target_metadata,
            inference_protocol=protocol,
            upstream=provenance(),
            implementation="UniDraft/U-subset",
            **extra,
        ),
        path,
    )


def parameter_report(target, draft):
    base = sum(p.numel() for p in target.parameters())
    added = sum(p.numel() for p in draft.parameters())
    return dict(
        target_unique_parameters=base,
        added_unique_parameters=added,
        added_fraction=added / base,
        within_five_percent=added / base <= 0.05,
    )


def full_target_state(target):
    # HarmonDev.state_dict intentionally removes VAE for training checkpoints.
    # Target identity includes the VAE as well.
    return torch.nn.Module.state_dict(target)
