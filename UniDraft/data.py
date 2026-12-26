"""Versioned paired teacher states; no benchmark data is selected implicitly."""

import json
import os
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .model import DraftConfig, TargetFeatures
from .protocol import (
    DATA_SCHEMA,
    validate_protocol,
    validate_target,
    validate_text_teacher,
)


@lru_cache(maxsize=8)
def _read(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class Trajectories(Dataset):
    text_anchors_per_step = 64

    def __init__(self, manifest, text_manifest, pool_shuffle_seed, schedule_steps):
        self.anchor_seed = pool_shuffle_seed
        task_pattern = ("text",) * 4 + ("image",)
        self.metadata, images = self._load(manifest, "train", "native_teacher")
        extra_meta, texts = self._load(text_manifest, "train", "native_teacher")
        validate_target(self.metadata["target"], extra_meta["target"])
        self.text_teacher_protocol_differences = validate_text_teacher(
            extra_meta["inference_protocol"], self.metadata["inference_protocol"]
        )
        if any(self.metadata[key] != extra_meta[key] for key in ("text_layers", "upstream")):
            raise ValueError("Text and image teachers differ")
        pools = {
            "text": [r for r in texts if r["task"] == "text"],
            "image": [r for r in images if r["task"] == "image"],
        }
        for task, rows in pools.items():
            if not rows:
                raise ValueError(f"Empty {task} teacher pool")
            random.Random(f"{pool_shuffle_seed}/{task}").shuffle(rows)
        world = int(os.environ.get("WORLD_SIZE", 1))
        cycles = schedule_steps // len(task_pattern)
        self.expected_trajectory_files = {
            f"{key}/native_teacher": {r["_path"] for r in rows} for key, rows in pools.items()
        }
        self.rows = []
        used = Counter()
        # Rank-striding preserves task order while dividing each teacher pool.
        for _ in range(cycles):
            for key in task_pattern:
                pool = pools[key]
                for rank in range(world):
                    task_step = used[key] * world + rank
                    self.rows.append(dict(pool[task_step % len(pool)], _task_step=task_step))
                used[key] += 1
        self.schedule = dict(
            tasks=list(pools),
            on_policy_ratio=0.0,
            task_pattern=list(task_pattern),
            text_per_image=4,
            pool_shuffle_seed=pool_shuffle_seed,
            pool_records={f"teacher/{key}": len(rows) for key, rows in pools.items()},
            pool_unique_files={key: len(files) for key, files in self.expected_trajectory_files.items()},
            cycle_length_per_rank=len(self.rows) // world,
            counts_per_rank=dict(Counter(f"{r['task']}/{r['source']}" for r in self.rows[::world])),
        )

    @staticmethod
    def _load(path, split, expected_source):
        meta = json.loads((path.parent / "dataset.json").read_text())
        if meta.get("schema") != DATA_SCHEMA:
            raise ValueError("Legacy/incompatible trajectories; recollect with the repaired v2 sampler")
        if meta["split"] != split or not meta.get("completed"):
            raise ValueError("Trajectory split mismatch or collection incomplete")
        validate_target(meta["target"], meta["target"])
        validate_protocol(meta["inference_protocol"], meta["inference_protocol"])
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        if not rows or any(r["split"] != split or r.get("source") != expected_source for r in rows):
            raise ValueError("Missing or mixed split/trajectory sources")
        for row in rows:
            row["_path"] = str((path.parent / row["file"]).resolve())
        return meta, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        item = _read(row["_path"])
        if row["task"] == "text":
            generator = torch.Generator().manual_seed(self.anchor_seed + row["_task_step"])
            available = item["answer"].shape[1] - 1
            anchors = torch.randperm(available, generator=generator)[: self.text_anchors_per_step]
            return dict(
                task="text",
                source=row["source"],
                features=item["features"],
                answer=item["answer"],
                prefix_length=item["prefix_length"],
                anchors=anchors,
                trajectory_file=row["_path"],
            )
        return dict(item, task="image", source=row["source"], trajectory_file=row["_path"])


def collate_one(rows):
    if len(rows) != 1:
        raise ValueError("Variable-shape trajectory microbatch is 1; use gradient accumulation/DDP")
    return dict(data=rows[0])


@torch.inference_mode()
def teacher_trajectory(target, embeddings, answer, layers):
    """Capture teacher features and labels for draft training."""
    if answer.shape[1] < 2:
        raise ValueError("Teacher response has no draft continuation")
    full = torch.cat((embeddings, target.llm.get_input_embeddings()(answer[:, :-1])), 1)
    with TargetFeatures(target, layers) as capture:
        target.llm_model(inputs_embeds=full, use_cache=False, return_dict=True)
        features = capture.get().cpu()
    return dict(features=features, answer=answer.cpu(), prefix_length=embeddings.shape[1])


def collect(args):
    """Collect the frozen teacher once per training request."""
    import numpy as np
    from PIL import Image

    from . import native as bench
    from .inference import baseline_text, conditions, seeded_image
    from .protocol import provenance
    from .runtime import load_target, write

    if any(word in str(args.inputs).lower() for word in ("geneval", "dpgbench", "lmu", "mmbench", "mmvp")):
        raise ValueError("Use training-source prompts, not official evaluation inputs")
    rows = [json.loads(x) for x in args.inputs.read_text().splitlines() if x.strip()]
    if not rows or any(row.get("split") != "train" for row in rows):
        raise ValueError("Empty input or missing/mixed explicit split tags")
    target, metadata = load_target(args)
    source = "native_teacher"
    data_meta = dict(
        schema=DATA_SCHEMA,
        split="train",
        target=metadata,
        upstream=provenance(),
        inputs_sha256=bench.digest(args.inputs),
        image_size=args.image_size,
        rounds=args.rounds,
        cfg=args.cfg,
        completed=False,
        text_layers=list(DraftConfig.text_layers),
        diffusion_steps=args.diffusion_steps,
        inference_protocol=args.inference_protocol,
        short_text_requests_without_draft_labels=0,
        collect_branch=args.collect_branch,
        draft_sha256=None,
        trajectory_source=dict(text=source, image="block_native_target_teacher"),
        source_images=[],
    )
    data_meta["image_teacher_view"] = "block"
    # Every image in the paper uses the same noise seed.
    data_meta["image_seed_rule"] = "base_seed + source_index * 0"
    if args.collect_branch == "text":
        data_meta["trajectory_source"]["image"] = "not_collected"
    if args.collect_branch == "image":
        data_meta["trajectory_source"]["text"] = "not_collected"
    seen_images = set()
    with (args.output_dir / "manifest.jsonl").open("x") as manifest:
        for index, row in enumerate(rows):
            image_path = Path(row["image"])
            if not image_path.is_absolute():
                image_path = args.image_root / image_path
            image_digest = bench.digest(image_path)
            if image_digest in seen_images:
                raise ValueError("Duplicate source image in collection split")
            seen_images.add(image_digest)
            data_meta["source_images"].append(image_digest)
            if args.collect_branch == "text":
                with Image.open(image_path) as image:
                    pixels = bench.prepare_image(image.convert("RGB"), args.image_size)
                question = row.get("question", "Describe this image in detail.")
                embedding = bench.prepare_embeddings(target, pixels, question, args.image_size)
                answer = baseline_text(target, embedding, args.fixed_tokens, target.tokenizer.eos_token_id)
                if answer.shape[1] < 2:
                    data_meta["short_text_requests_without_draft_labels"] += 1
                else:
                    trajectory = teacher_trajectory(target, embedding, answer, data_meta["text_layers"])
                    text_file = f"text_{index:06d}.pt"
                    torch.save(trajectory, args.output_dir / text_file)
                    # Keep one row per trajectory. Training samples the anchors dynamically.
                    record = dict(
                        task="text",
                        file=text_file,
                        split="train",
                        source=source,
                        anchor=0,
                        count=min(args.block_size, answer.shape[1] - 1),
                    )
                    manifest.write(json.dumps(record) + "\n")
                manifest.flush()
                # Avoid rewriting the full growing list for every text request.
                if (index + 1) % 128 == 0 or index + 1 == len(rows):
                    write(args.output_dir / "dataset.json", data_meta)
                    print("collected", index + 1, "/", len(rows), "text only", flush=True)
                continue
            # Align the eight training states to the start of their MAR block.
            wanted = {
                args.warmup_rounds + ((r - args.warmup_rounds) // args.future_rounds) * args.future_rounds
                for r in np.linspace(1, args.rounds - 1, 8, dtype=int)
            }

            def save_image_state(state, memory, selected, dist, action, current):
                if state.round_id not in wanted or memory is None:
                    return
                expanded = torch.cat((selected, selected)) if args.cfg != 1 else selected
                name = f"image_{index:06d}_{state.round_id:03d}.pt"
                item = dict(
                    features=memory.cpu(),
                    tokens=state.tokens.cpu(),
                    mask=state.mask.cpu(),
                    selected=selected.cpu(),
                    labels=dist.sample.cpu(),
                    target_conditioning=current[expanded].cpu(),
                    round_id=state.round_id,
                    memory_version="previous_effective_target_view",
                    rounds=args.rounds,
                    cfg=args.cfg,
                    shape=(args.image_size // 16,) * 2,
                    action=action,
                    order=state.order.cpu(),
                    noise_seed=args.seed,
                    source=source,
                )
                item["conditioning_target"] = "block"
                torch.save(item, args.output_dir / name)
                manifest.write(json.dumps(dict(task="image", file=name, split="train", source=source)) + "\n")
                manifest.flush()

            context = conditions(target, row["prompt"], args.cfg)
            _, image_trace = seeded_image(
                target, None, context, args, mode="block-native", observer=save_image_state
            )
            write(args.output_dir / f"image_trace_{index:06d}.json", image_trace)
            manifest.flush()
            write(args.output_dir / "dataset.json", data_meta)
            print("collected", index + 1, "/", len(rows), flush=True)
    data_meta["completed"] = True
    write(args.output_dir / "dataset.json", data_meta)


def prepare_inputs(output, image_root, limit):
    """Restore the exact ordered V2 training requests, without any teacher tensors."""
    import gzip
    import hashlib

    sources = {
        "image": (64, "61a69ebaf387d4a4cb6a73637160285d9d46f05e9da0fc84f829b96e92412952"),
        "text": (18944, "4252f6ce52ca418086acc0c68bc502511165fa3a1e220d22264f903189247f91"),
    }
    if limit < 0 or limit == 1:
        raise ValueError("Use 0 for all inputs or at least 2 sources for head validation")
    for branch, (count, checksum) in sources.items():
        source = Path(__file__).with_name("inputs") / f"{branch}.jsonl.gz"
        raw = gzip.decompress(source.read_bytes())
        lines = raw.splitlines(keepends=True)
        if len(lines) != count or hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"Training input mismatch: {source}")
        selected = lines[: limit or None]
        for line in selected:
            row = json.loads(line)
            image = image_root / row["image"]
            if row["split"] != "train" or not image.is_file():
                raise ValueError(f"Expected a training image at {image}")
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"{branch}.jsonl"
        content = b"".join(selected)
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Input selection changed. Use a new run directory: {path}")
        if not path.exists():
            path.write_bytes(content)
        print(f"{branch}: {len(selected)} requests -> {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=prepare_inputs.__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    prepare_inputs(args.output_dir, args.image_root, args.limit)
