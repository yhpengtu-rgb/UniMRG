"""Versioned target and inference contracts shared by data, training and export."""

import hashlib
import json
from pathlib import Path

NOISE_VERSION = "indexed-ddpm-native-dtype-v2"
PROTOCOL_SCHEMA = "unimrg-v8-protocol-v2"
DATA_SCHEMA = "unimrg-v8-trajectories-v2"
DRAFT_FORMAT = "unimrg-v8-draft-v2"
TARGET_FIELDS = (
    "checkpoint_sha256",
    "config_sha256",
    "vae_checkpoint_sha256",
    "full_state_sha256",
    "tokenizer_sha256",
    "prompt_template_sha256",
)
DEFAULTS = dict(
    image_size=512,
    rounds=64,
    diffusion_steps="100",
    cfg=3.0,
    future_rounds=4,
    image_mode="cspd",
    block_size=8,
    fixed_tokens=128,
    seed=42,
    cuda_graphs=False,
    warmup_rounds=1,
)


def json_digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
        ).encode()
    ).hexdigest()


def validate_target(saved, current):
    missing = [key for key in TARGET_FIELDS if not saved.get(key) or not current.get(key)]
    different = [
        key
        for key in TARGET_FIELDS
        if saved.get(key) != current.get(key)
        and not (
            key == "config_sha256"
            and (
                saved.get(key) == current.get("compatible_source_config_sha256")
                or current.get(key) == saved.get("compatible_source_config_sha256")
            )
        )
    ]
    if missing or different:
        raise ValueError(
            f"Target identity mismatch or incomplete: {sorted(set(missing+different))}"
        )


def constants(image_mode="cspd"):
    if image_mode == "gaussian":
        contract = Path(__file__).with_name("gaussian_kernel_contract.json")
        return dict(
            schema="unimrg-v8-gaussian-kernel-v3",
            noise_version=NOISE_VERSION + "+gaussian-block-v2",
            score_contract_sha256=hashlib.sha256(contract.read_bytes()).hexdigest(),
            sampler="DDPM/cosine",
            temperature=1.0,
            inner_temperature=1.0,
            text_decode="plain_greedy",
            dtype="torch.bfloat16",
            attention="sdpa",
            correction="verified_adaptive_diagonal_gaussian_kernel",
            proposal_head_dtype="torch.float32",
            seed_namespaces=dict(initial=0, proposal=4000000, coupling=2000000),
        )
    if image_mode not in ("cspd", "block-native"):
        raise ValueError("Unsupported image sampling protocol")
    contract = Path(__file__).with_name("cspd_score_contract.json")
    return dict(
        schema=PROTOCOL_SCHEMA,
        noise_version=NOISE_VERSION,
        score_contract_sha256=hashlib.sha256(contract.read_bytes()).hexdigest(),
        sampler="DDPM/cosine",
        temperature=1.0,
        inner_temperature=42.0,
        text_decode="plain_greedy",
        dtype="torch.bfloat16",
        attention="sdpa",
        correction="cspd_per_position_gaussian_residual",
        seed_namespaces=dict(proposal=0, correction=1000000, acceptance=2000000, residual=3000000),
    )


def validate_protocol(saved, current, allow_override=False):
    # Changed algorithms/noise contracts require new data, not a CLI override.
    for value in (saved, current):
        if not isinstance(value, dict) or any(key not in value for key in DEFAULTS):
            raise ValueError("Incomplete inference protocol")
        for key, expected in constants(value.get("image_mode")).items():
            if value.get(key) != expected:
                raise ValueError(
                    f"Incompatible V8 protocol {key}; recollect data with the current implementation"
                )
    for key in constants(saved.get("image_mode")):
        if saved[key] != current[key]:
            raise ValueError(
                f"Incompatible V8 protocol {key}; use a separately initialized method/data contract"
            )
    differences = {
        key: dict(saved=saved.get(key), requested=current.get(key))
        for key in DEFAULTS
        if saved.get(key) != current.get(key)
    }
    if differences and not allow_override:
        raise ValueError(
            f"Inference protocol mismatch: {differences}; use --allow-protocol-override for an explicit experiment"
        )
    return differences


def validate_text_teacher(saved, current):
    """Text teacher length/image-generation settings are not neural identities.

    Validate each artifact, then require the settings affecting its actual text
    inputs/backend/block objective. Keep every ignored difference explicit.
    """
    validate_protocol(saved, saved)
    validate_protocol(current, current)
    required = ("image_size", "dtype", "attention", "text_decode", "block_size")
    different = [key for key in required if saved.get(key) != current.get(key)]
    if different:
        raise ValueError("Text teacher protocol differs: " + str(different))
    return {
        key: dict(saved=saved.get(key), requested=current.get(key))
        for key in set(saved) | set(current)
        if saved.get(key) != current.get(key)
    }


def resolve_protocol(args, state=None):
    if getattr(args, "text_backend", None) is None:
        gaussian = state.get("draft_config", {}).get("gaussian_head", False) if state else False
        args.text_backend = "tree" if gaussian else "parallel"
    saved = state.get("inference_protocol") if state else None
    if state and (state.get("format") != DRAFT_FORMAT or saved is None):
        raise ValueError(
            "Legacy V8 checkpoint lacks the repaired protocol; use fresh v2 training data/weights"
        )
    for key, default in DEFAULTS.items():
        if getattr(args, key, None) is None:
            setattr(args, key, saved[key] if saved else default)
    if not str(args.diffusion_steps).isdigit() or int(args.diffusion_steps) < 2:
        raise ValueError("V8 trajectory contract requires numeric DDPM steps >=2")
    current = dict(constants(args.image_mode), **{key: getattr(args, key) for key in DEFAULTS})
    differences = validate_protocol(saved, current, True) if saved else {}
    if differences and not args.allow_protocol_override:
        raise ValueError(
            f"Inference protocol mismatch: {differences}; use --allow-protocol-override"
        )
    args.protocol_overrides = differences
    args.inference_protocol = current
    return current
