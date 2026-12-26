"""Shared native loading, image preparation and paired timing helpers."""

import hashlib
import json
import os
import random
import subprocess
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import torch
from eval_pixel import seed_all as seed_all
from PIL import Image
from pixel_eval_utils import load_checkpoint_state, load_pixel_weights

from .runtime import validate_model_config
from .runtime import write as write


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def snapshot():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    device = (
        visible.split(",")[int(os.environ.get("LOCAL_RANK", 0))]
        if visible
        else str(torch.cuda.current_device())
    )
    common = ["nvidia-smi", "-i", device, "--format=csv,noheader,nounits"]
    gpu = subprocess.check_output(
        common + ["--query-gpu=uuid,name,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw"],
        text=True,
    ).strip()
    processes = subprocess.check_output(
        common + ["--query-compute-apps=pid,process_name,used_memory"], text=True
    ).strip()
    others = [
        int(line.split(",")[0])
        for line in processes.splitlines()
        if line.split(",")[0].strip().isdigit() and int(line.split(",")[0]) != os.getpid()
    ]
    return dict(at=now(), gpu=gpu, processes=processes, other_pids=others)


def check_gpu(args):
    result = snapshot()
    if result["other_pids"] and not args.allow_shared_gpu:
        raise RuntimeError(
            f"GPU has other compute processes: {result['other_pids']}. "
            "Use an exclusive GPU, or explicitly --allow-shared-gpu "
            "for measurements marked as shared-GPU diagnostics."
        )
    return result


def load_variant(name, config_path, checkpoint, args):
    from mmengine.config import Config
    from src.builder import BUILDER
    from src.models import harmon_dev

    config = Config.fromfile(str(config_path))

    validate_model_config(config.model)
    config.model.gradient_checkpointing = False
    config.model.llm.attn_implementation = "sdpa"
    config.model.mar.num_sampling_steps = args.diffusion_steps
    # The existing loader reads complete ZeRO-2 model weights directly, avoiding
    # loading/reconstructing tens of GB of optimizer shards in the constructor.
    with patch.object(harmon_dev, "guess_load_checkpoint", lambda path: load_checkpoint_state(path, torch)):
        model = BUILDER.build(config.model).eval()
    state = load_checkpoint_state(checkpoint, torch)
    info = load_pixel_weights(model, state, pretrained_loaded=bool(config.model.get("pretrained_pth")))
    del state
    merge = dict(present=False, merged=False, adapter_keys=0, arithmetic_dtype="torch.float32")
    model = model.to(device=f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}", dtype=torch.bfloat16).eval()
    model.requires_grad_(False)
    model.gradient_checkpointing_disable()
    model.tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    checkpoint_file = checkpoint / "mp_rank_00_model_states.pt" if checkpoint.is_dir() else checkpoint
    metadata = dict(
        name=name,
        config=str(config_path),
        checkpoint=str(checkpoint),
        config_sha256=digest(config_path),
        checkpoint_sha256=digest(checkpoint_file),
        pretrained_load_report=getattr(model, "pretrained_load_report", None),
        missing_key_groups=dict(Counter(key.split(".")[0] for key in info.missing_keys)),
        unexpected_keys=list(info.unexpected_keys),
        lora=merge,
        dllm=bool(model.dllm),
        pixel_dllm=bool(getattr(model, "pixel_dllm", False)),
        image_token_id=model.tokenizer.convert_tokens_to_ids("<image>"),
        mask_token_id=int(getattr(model, "harmon_mask_token_id", 151671)),
        dtype=str(model.dtype),
        llm_class=type(model.llm).__name__,
        attention=model.llm.config._attn_implementation,
        vae_checkpoint=str(config.model.vae.ckpt_path),
        vae_checkpoint_sha256=digest(config.model.vae.ckpt_path),
        parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}),
    )
    print(now(), "loaded", name, json.dumps(metadata["lora"]), flush=True)
    return model, metadata


def prepare_image(image, size):
    # Same pad/resize/normalization as Harmon.process_image. Disk/PIL/resize are
    # excluded; model latency starts at an already prepared GPU image tensor.
    width, height = image.size
    edge = max(width, height)
    square = Image.new("RGB", (edge, edge), (127, 127, 127))
    square.paste(image, ((edge - width) // 2, (edge - height) // 2))
    array = np.asarray(square.resize((size, size))).copy()
    return (
        2
        * (
            torch.from_numpy(array)
            .to(device=f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}", dtype=torch.bfloat16)
            .permute(2, 0, 1)[None]
            / 255
        )
        - 1
    )


def prepare_embeddings(model, image, prompt, image_size):
    # Mirrors generate_inner: VAE -> MAR encoder -> proj_in -> text/image embeds.
    formatted = model.prompt_template["INSTRUCTION"].format(input="<image>\n" + prompt)
    image_length = (image_size // 16) ** 2 + model.mar.buffer_size
    formatted = formatted.replace("<image>", "<image>" * image_length)
    ids = model.tokenizer.encode(formatted, add_special_tokens=True, return_tensors="pt").to(model.device)
    _, visual = model.extract_visual_feature(model.encode(image))
    embeddings = visual.new_zeros(*ids.shape, model.llm.config.hidden_size)
    image_mask = ids == model.tokenizer.convert_tokens_to_ids("<image>")
    embeddings[image_mask] = visual.flatten(0, 1)
    embeddings[~image_mask] = model.llm.get_input_embeddings()(ids[~image_mask])
    return embeddings


@contextmanager
def request_seed(seed, device):
    """Isolate Python/NumPy (MAR orders)/Torch RNG for one request."""
    device = torch.device(device)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def timed_generation(call, synchronize):
    import time

    synchronize()
    started = time.perf_counter()
    output = call()
    synchronize()
    return output, time.perf_counter() - started
