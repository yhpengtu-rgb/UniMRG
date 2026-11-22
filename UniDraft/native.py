"""Shared native loading, image preparation and paired timing helpers."""

from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image
import torch
from pixel_eval_utils import load_checkpoint_state, load_pixel_weights
from eval_pixel import seed_all


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def snapshot():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    device = (
        visible.split(",")[int(os.environ.get("LOCAL_RANK", 0))]
        if visible
        else str(torch.cuda.current_device())
    )
    common = ["nvidia-smi", "-i", device, "--format=csv,noheader,nounits"]
    gpu = subprocess.check_output(
        common
        + [
            "--query-gpu=uuid,name,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw"
        ],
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
    from .runtime import validate_model_config

    validate_model_config(config.model)
    config.model.gradient_checkpointing = False
    config.model.llm.attn_implementation = "sdpa"
    config.model.mar.num_sampling_steps = args.diffusion_steps
    # The existing loader reads complete ZeRO-2 model weights directly, avoiding
    # loading/reconstructing tens of GB of optimizer shards in the constructor.
    with patch.object(
        harmon_dev, "guess_load_checkpoint", lambda path: load_checkpoint_state(path, torch)
    ):
        model = BUILDER.build(config.model).eval()
    state = load_checkpoint_state(checkpoint, torch)
    info = load_pixel_weights(
        model, state, pretrained_loaded=bool(config.model.get("pretrained_pth"))
    )
    del state
    merge = dict(present=False, merged=False, adapter_keys=0, arithmetic_dtype="torch.float32")
    model = model.to(
        device=f'cuda:{int(os.environ.get("LOCAL_RANK", 0))}', dtype=torch.bfloat16
    ).eval()
    model.requires_grad_(False)
    model.gradient_checkpointing_disable()
    model.tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    checkpoint_file = (
        checkpoint / "mp_rank_00_model_states.pt" if checkpoint.is_dir() else checkpoint
    )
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
            .to(device=f'cuda:{int(os.environ.get("LOCAL_RANK", 0))}', dtype=torch.bfloat16)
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
    ids = model.tokenizer.encode(formatted, add_special_tokens=True, return_tensors="pt").to(
        model.device
    )
    _, visual = model.extract_visual_feature(model.encode(image))
    embeddings = visual.new_zeros(*ids.shape, model.llm.config.hidden_size)
    image_mask = ids == model.tokenizer.convert_tokens_to_ids("<image>")
    embeddings[image_mask] = visual.flatten(0, 1)
    embeddings[~image_mask] = model.llm.get_input_embeddings()(ids[~image_mask])
    return embeddings


def statistics(rows, unit):
    seconds = np.array([row["seconds"] for row in rows])
    count = sum(row["units"] for row in rows)
    return dict(
        n=len(rows),
        mean_latency_s=float(seconds.mean()),
        p50_latency_s=float(np.quantile(seconds, 0.5)),
        p95_latency_s=float(np.quantile(seconds, 0.95)),
        total_seconds=float(seconds.sum()),
        total_units=count,
        throughput=count / float(seconds.sum()),
        throughput_unit=unit,
        mean_units=count / len(rows),
        min_units=min(row["units"] for row in rows),
        max_units=max(row["units"] for row in rows),
    )


def paired_summary(rows):
    result = {}
    workloads = sorted({row["workload"] for row in rows})
    for workload in workloads:
        groups = {
            name: [row for row in rows if row["workload"] == workload and row["variant"] == name]
            for name in ("original", "dllm")
        }
        if not all(groups.values()):
            continue
        unit = groups["original"][0]["unit"]
        values = {name: statistics(group, unit) for name, group in groups.items()}
        values["dllm_latency_speedup"] = (
            values["original"]["mean_latency_s"] / values["dllm"]["mean_latency_s"]
        )
        values["dllm_throughput_ratio"] = (
            values["dllm"]["throughput"] / values["original"]["throughput"]
        )
        if unit == "text_tokens/s":
            values["raw_latency_ratio"] = values["dllm_latency_speedup"]
            values["raw_throughput_ratio"] = values["dllm_throughput_ratio"]
            values["outputs_match"] = all(
                row.get("tokens_match", False) for group in groups.values() for row in group
            )
            if not values["outputs_match"]:
                values["dllm_latency_speedup"] = values["dllm_throughput_ratio"] = None
        if unit == "latent_tokens/s":
            for name in groups:
                values[name]["images_per_second"] = (
                    sum(row["batch"] for row in groups[name]) / values[name]["total_seconds"]
                )
        result[workload] = values
    return result


def aggregate_summary(rows):
    # Pool matched samples within a workload, weighting TPS by elapsed time.
    pooled = [dict(row, workload=row["workload"].rsplit("/", 1)[0]) for row in rows]
    return paired_summary(pooled)


def measure_pair(
    calls, analyze, workload, args, report, path, extra=None, *, warmups=None, check_tokens=False
):
    for name in ("original", "dllm"):
        for _ in range(args.warmups if warmups is None else warmups):
            seed_all(args.seed, torch)
            with torch.inference_mode():
                output, _ = timed_generation(calls[name], torch.cuda.synchronize)
            del output
    for repeat in range(args.repetitions):
        order = ("original", "dllm") if repeat % 2 == 0 else ("dllm", "original")
        pair = []
        for name in order:
            before = check_gpu(args)
            seed_all(args.seed, torch)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                output, seconds = timed_generation(calls[name], torch.cuda.synchronize)
            peak = torch.cuda.max_memory_allocated()
            after = check_gpu(args)
            details = analyze(name, output)
            row = dict(
                workload=workload,
                variant=name,
                repeat=repeat,
                order=list(order),
                seconds=seconds,
                hardware_before=before,
                hardware_after=after,
                process_peak_allocated_bytes=peak,
                **details,
                **(extra or {}),
            )
            report["measurements"].append(row)
            pair.append(row)
            if check_tokens and len(pair) == 2:
                match = pair[0]["token_ids"] == pair[1]["token_ids"]
                for item in pair:
                    item["tokens_match"] = match
                report["text_outputs_match"] = report.get("text_outputs_match", True) and match
                report["text_pairs_checked"] = report.get("text_pairs_checked", 0) + 1
                report["text_pairs_matched"] = report.get("text_pairs_matched", 0) + int(match)
                if not match:
                    ids = {item["variant"]: item["token_ids"] for item in pair}
                    first = next(
                        (i for i, (a, b) in enumerate(zip(ids["original"], ids["dllm"])) if a != b),
                        min(map(len, ids.values())),
                    )
                    report.setdefault("text_mismatches", []).append(
                        dict(
                            **(extra or {}),
                            repeat=repeat,
                            first_difference=first,
                            original_tokens=len(ids["original"]),
                            u_tokens=len(ids["dllm"]),
                        )
                    )
            report["summary"] = paired_summary(report["measurements"])
            report["aggregate_summary"] = aggregate_summary(report["measurements"])
            if check_tokens:
                report["matched_text_summary"] = paired_summary(
                    [item for item in report["measurements"] if item.get("tokens_match") is True]
                )
            write(path, report)
            print(
                now(),
                workload,
                name,
                repeat + 1,
                f"{seconds:.4f}s",
                f"{details['units'] / seconds:.3f} {details['unit']}",
                flush=True,
            )
            del output


def timed_generation(call, synchronize):
    import time

    synchronize()
    started = time.perf_counter()
    output = call()
    synchronize()
    return output, time.perf_counter() - started
