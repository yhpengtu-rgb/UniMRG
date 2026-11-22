"""Shared CLI; thin entry scripts reuse loading, protocol and output handling."""

import argparse
import json
import os
from pathlib import Path
import sys
import torch
from . import native as bench
from .protocol import DRAFT_FORMAT, resolve_protocol
from .runtime import EXPERIMENT, HARMON, require_experiment_output, write
from .upstream import provenance


def parser(command):
    p = argparse.ArgumentParser(description=f"UniDraft V8 U: {command}")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--target-config", type=Path, default=EXPERIMENT / "configs/target.py")
    p.add_argument(
        "--target-checkpoint", type=Path, default=HARMON / "work_dirs/UniMRG/iter_4000.pth"
    )
    p.add_argument("--draft-checkpoint", type=Path)
    p.add_argument("--diffusion-steps")
    p.add_argument("--image-size", type=int)
    p.add_argument("--rounds", type=int)
    p.add_argument("--cfg", type=float)
    p.add_argument("--image-mode", choices=["cspd", "block-native", "gaussian"])
    p.add_argument("--future-rounds", type=int)
    p.add_argument("--warmup-rounds", type=int)
    p.add_argument("--block-size", type=int)
    p.add_argument("--fixed-tokens", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--allow-protocol-override", action="store_true")
    p.add_argument("--prompt", default="a red ceramic cup on a wooden table")
    p.add_argument("--image", type=Path)
    p.add_argument("--question", default="Describe this image in detail.")
    p.add_argument("--disable-acceleration", action="store_true")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--collect-branch", choices=["both", "text", "image"], default="both")
    p.add_argument("--split", choices=["train", "calibration"])
    p.add_argument("--image-root", type=Path, default=Path("data"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--anchors", type=int, default=4)
    p.add_argument("--manifest", type=Path)
    p.add_argument(
        "--text-manifest",
        type=Path,
        help="Optional independent text teacher pool with the same target/protocol",
    )
    p.add_argument("--train-task", choices=["text", "image", "joint"], default="joint")
    p.add_argument("--iterations", type=int, default=20000)
    p.add_argument("--accumulation", type=int, default=2)
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--text-anchors-per-step", type=int, default=1)
    p.add_argument(
        "--text-per-image",
        type=int,
        default=1,
        help="Joint-training text microbatches per image microbatch",
    )
    p.add_argument("--warmup-ratio", type=float, default=0.04)
    p.add_argument("--branch", choices=["text", "image", "both"], default="both")
    p.add_argument("--text-length-mode", choices=["fixed", "natural", "both"], default="fixed")
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--allow-shared-gpu", action="store_true")
    p.add_argument(
        "--baseline",
        choices=["native", "u", "block-native"],
        default="native",
        help="Speed reference: native target, legacy U, or image block-native",
    )
    p.add_argument(
        "--text-native-prefix",
        type=int,
        help="Tokens emitted before drafting. The tree defaults to 1; the parallel test path defaults to 4.",
    )
    p.add_argument(
        "--text-backend",
        choices=["parallel", "tree"],
        help="tree: current method; parallel: original U chain baseline",
    )
    p.add_argument("--benchmark", choices=["geneval", "dpgbench"])
    p.add_argument("--prompts", type=Path)
    p.add_argument("--samples-per-prompt", type=int)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--judge")
    p.add_argument("--judge-workers", type=int, default=4)
    p.set_defaults(
        command=command,
        image_mode=None,
        cuda_graphs=False,
        image_batch_size=1,
        dynamic_text_anchors=True,
        cosine_lr=True,
        kd_weight=1.0,
        text_loss_decay=4.0,
        conditioning_kd_weight=10.0,
        image_endpoint_fraction=0.25,
        native_image_loss_weight=0.0,
    )
    if command == "train":
        p.set_defaults(
            cuda_graphs=None,
            iterations=5120,
            save_interval=5120,
            text_anchors_per_step=64,
            text_per_image=4,
        )
    elif command in ("test", "speed"):
        p.set_defaults(
            fixed_tokens=1024,
            future_rounds=8,
            warmup_rounds=16,
            text_length_mode="natural",
            allow_protocol_override=True,
        )
    else:
        p.set_defaults(future_rounds=4, warmup_rounds=1)
    return p


def main(command):
    args = parser(command).parse_args()
    if command == "train" and not args.manifest:
        raise ValueError("train requires --manifest")
    if command == "collect" and args.draft_checkpoint:
        raise ValueError("U uses native teacher collection; omit --draft-checkpoint")
    state = None
    if command == "train":
        meta = json.loads((args.manifest.parent / "dataset.json").read_text())
        state = dict(format=DRAFT_FORMAT, inference_protocol=meta["inference_protocol"])
        if args.train_task != "joint":
            args.text_per_image = 1
    elif args.draft_checkpoint:
        state = torch.load(args.draft_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    # Training labels retain their collection protocol; deployment uses U's
    # declared 16/8, Graph-off profile. All changes are recorded below.
    resolve_protocol(args, state)
    if args.text_native_prefix is None:
        args.text_native_prefix = 0
        if command in ("test", "speed"):
            args.text_native_prefix = 1 if args.text_backend == "tree" else 4
    del state
    if (
        min(
            args.image_size,
            args.rounds,
            args.fixed_tokens,
            args.block_size,
            args.future_rounds,
            args.anchors,
        )
        < 1
        or args.image_size % 16
    ):
        raise ValueError("Positive counts and image size divisible by 16 required")
    if not 1 <= args.warmup_rounds <= args.rounds or args.repetitions < 1 or args.warmups < 0:
        raise ValueError("Invalid warmup/repetition counts")
    if args.output_dir is None:
        raise ValueError("--output-dir is required")
    rank = int(os.environ.get("RANK", 0))
    if rank == 0:
        require_experiment_output(args.output_dir)
        write(
            args.output_dir / "launch.json",
            dict(
                command=sys.argv,
                inference_protocol=args.inference_protocol,
                protocol_overrides=args.protocol_overrides,
                text_runtime_policy=dict(
                    branches=1,
                    native_prefix_tokens=args.text_native_prefix,
                    backend=args.text_backend,
                ),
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
        else:
            with torch.no_grad():
                if command == "collect":
                    from .collection import collect

                    collect(args)
                else:
                    from .runners import speed, test

                    (speed if command == "speed" else test)(args)
        status("completed")
    except BaseException as error:
        status("failed", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    command = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    if command not in ("collect", "train", "test", "speed"):
        raise SystemExit("Usage: python -m UniDraft.cli collect|train|test|speed [options]")
    main(command)
