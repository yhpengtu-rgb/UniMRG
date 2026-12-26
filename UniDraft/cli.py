"""Fixed V2 training recipe, teacher collection and final checkpoint validation."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from . import native as bench
from .protocol import DRAFT_FORMAT, provenance, resolve_protocol
from .runtime import EXPERIMENT, require_experiment_output, write


def parser(command):
    p = argparse.ArgumentParser(description=f"UniDraft V2 {command}")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--target-checkpoint", type=Path, required=True)
    p.set_defaults(
        target_config=EXPERIMENT / "configs/target.py",
        draft_checkpoint=None,
        allow_protocol_override=False,
    )
    if command in ("head", "check"):
        p.add_argument("--draft-checkpoint", type=Path, required=True)
    if command in ("train", "head"):
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--iterations", type=int, default=47370 if command == "train" else 1200)
    if command == "collect":
        p.add_argument("--collect-branch", choices=("image", "text"), required=True)
        p.add_argument("--inputs", type=Path, required=True)
        p.add_argument("--image-root", type=Path, required=True)
    if command == "train":
        p.add_argument("--text-manifest", type=Path, required=True)
        p.set_defaults(
            accumulation=2,
            learning_rate=3e-4,
            warmup_ratio=0.04,
            text_loss_decay=4.0,
            conditioning_kd_weight=10.0,
            image_endpoint_fraction=0.25,
        )
    return p


def main(command):
    options = parser(command)
    args = options.parse_args()
    state = None
    if command == "train":
        if args.iterations <= 0 or args.iterations % 10:
            options.error("V2 requires a positive multiple of 10 microsteps")
        meta = json.loads((args.manifest.parent / "dataset.json").read_text())
        state = dict(format=DRAFT_FORMAT, inference_protocol=meta["inference_protocol"])
    elif command == "check":
        state = torch.load(args.draft_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    resolve_protocol(args, state)
    del state
    rank = int(os.environ.get("RANK", 0))
    if rank == 0:
        require_experiment_output(args.output_dir)
        write(
            args.output_dir / "launch.json",
            dict(
                command=sys.argv,
                inference_protocol=args.inference_protocol,
                upstream=provenance(),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            ),
        )
    torch.set_num_threads(1)
    bench.seed_all(args.seed, torch)

    def status(value, **extra):
        if rank == 0:
            write(args.output_dir / "status.json", dict(status=value, command=command, **extra))

    status("running")
    try:
        if command == "train":
            from .training import train

            train(args)
        elif command == "collect":
            from .data import collect

            with torch.no_grad():
                collect(args)
        else:
            from .inference import check

            check(args)
        status("completed")
    except BaseException as error:
        status("failed", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    command = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    if command not in ("collect", "train", "check"):
        raise SystemExit("Usage: python -m UniDraft.cli collect|train|check [options]")
    main(command)
