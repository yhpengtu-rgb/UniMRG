"""V2 single requests, benchmark evaluation and paired native/V2 timing."""

import argparse
import json
import random
from copy import copy
from pathlib import Path
from statistics import mean, median

import torch
from PIL import Image

from . import native
from .inference import (
    baseline_text,
    conditions,
    native_image,
    seeded_image,
    test,
    text_call,
)
from .protocol import resolve_protocol
from .runtime import (
    EXPERIMENT,
    load_draft,
    load_target,
    require_experiment_output,
    write,
)
from .text import TREE_NODES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(
        target_config=EXPERIMENT / "configs/target.py",
        tree_nodes=TREE_NODES,
        text_backend="tree",
        text_native_prefix=1,
        record_token_ids=True,
        image_size=512,
        rounds=64,
        diffusion_steps="100",
        cfg=3.0,
        block_size=8,
        cuda_graphs=False,
        image_mode="gaussian",
        image_batch_size=1,
        warmup_rounds=16,
        future_rounds=8,
        allow_protocol_override=True,
        disable_acceleration=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    test = commands.add_parser("test", help="Single request or benchmark")
    speed = commands.add_parser("speed", help="Paired timing against the native target")
    for command in (test, speed):
        command.add_argument("--target-checkpoint", type=Path, required=True)
        command.add_argument("--draft-checkpoint", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--fixed-tokens", type=int, default=1024, help="Stop at EOS or this cap")
        command.add_argument("--limit", type=int, default=0)
        command.add_argument("--shard-index", type=int, default=0)
        command.add_argument("--shard-count", type=int, default=1)
        command.add_argument("--seed", type=int, default=42)

    test.add_argument("--branch", choices=("text", "image", "both"), default="both")
    test.add_argument("--image", type=Path)
    test.add_argument("--question", default="Describe this image in detail.")
    test.add_argument("--prompt", default="a red ceramic cup on a wooden table")
    test.add_argument("--disable-acceleration", action="store_true", help="Run the native target")
    benchmarks = test.add_mutually_exclusive_group()
    benchmarks.add_argument("--datasets", nargs="+")
    benchmarks.add_argument("--benchmark", choices=("geneval", "dpgbench"))
    test.add_argument("--samples-per-prompt", type=int)
    test.add_argument("--prompts", type=Path)
    test.add_argument("--judge")
    test.add_argument("--judge-workers", type=int, default=4)

    speed.add_argument("--branch", choices=("text", "image"), required=True)
    speed.add_argument("--inputs", type=Path, required=True)
    speed.add_argument("--repetitions", type=int)
    speed.add_argument("--warmups", type=int, default=2)
    speed.add_argument("--allow-shared-gpu", action="store_true")

    args = parser.parse_args()
    if min(args.tree_nodes, args.fixed_tokens) < 1 or args.limit < 0:
        parser.error("Use positive node and token budgets and a nonnegative limit")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("Invalid shard index or count")
    if args.command == "test" and args.shard_count > 1 and not args.benchmark:
        parser.error("Sharding is available for image benchmarks and paired timing")
    if args.command == "speed":
        if args.repetitions is None:
            args.repetitions = 3 if args.branch == "text" else 5
        if args.repetitions < 1 or args.warmups < 0:
            parser.error("Invalid repetitions or warmups")
        if not args.inputs.is_file():
            parser.error(f"Missing input file {args.inputs}")
    state = None
    if args.disable_acceleration:
        args.draft_checkpoint = None
    else:
        if not args.draft_checkpoint.is_file():
            parser.error(f"Missing V2 checkpoint {args.draft_checkpoint}")
        state = torch.load(args.draft_checkpoint, map_location="cpu", mmap=True, weights_only=False)
    resolve_protocol(args, state)
    return args


def time_requests(args, target, draft, variants):
    """Time natural stopping only. Keep image IO outside the synchronized calls."""
    rows = [json.loads(line) for line in args.inputs.read_text().splitlines() if line.strip()]
    is_text = args.branch == "text"
    field = "question" if is_text else "prompt"
    inputs = [(i, row) for i, row in enumerate(rows) if field in row]
    shard = inputs[: args.limit or None][args.shard_index :: args.shard_count]
    if not shard:
        raise ValueError("No matching requests in this shard")
    eos = target.tokenizer.eos_token_id
    results = []
    for index, row in shard:
        local = copy(args)
        if is_text:
            with Image.open(row["image"]) as image:
                pixels = native.prepare_image(image.convert("RGB"), args.image_size)

        def generate(arm):
            if not is_text:
                context = conditions(target, row["prompt"], local.cfg)
                if arm == "A":
                    with native.request_seed(local.seed, target.device):
                        return native_image(target, context, local)
                return seeded_image(target, draft, context, local)
            embeddings = native.prepare_embeddings(target, pixels, row["question"], args.image_size)
            if arm == "A":
                return baseline_text(target, embeddings, args.fixed_tokens, eos), {}
            return text_call(target, draft, embeddings, args, eos)

        rng = random.Random(args.seed + index)
        warmups = args.warmups if not is_text or not results else 0
        for repeat in range(-warmups, args.repetitions):
            order = variants.copy()
            if not is_text:
                local.seed = int(row.get("seed", args.seed + index * 100000)) + max(repeat, 0)
                if (index + max(repeat, 0) + repeat) % 2:
                    order.reverse()
            elif repeat >= 0:
                rng.shuffle(order)
            for arm in order:
                before = native.check_gpu(args)
                torch.cuda.reset_peak_memory_stats()
                (ids, trace), seconds = native.timed_generation(lambda: generate(arm), torch.cuda.synchronize)
                after = native.check_gpu(args)
                if repeat < 0:
                    continue
                item = dict(
                    arm=arm,
                    branch=args.branch,
                    mode="natural" if is_text else "image",
                    seed=local.seed,
                    case_id=row.get("case_id"),
                    input=index,
                    repetition=repeat,
                    order=order,
                    ids=ids[0].tolist() if is_text else None,
                    seconds=seconds,
                    trace=trace,
                    before=before,
                    after=after,
                    process_peak_bytes=torch.cuda.max_memory_allocated(),
                )
                results.append(item)
                with (args.output_dir / "measurements.jsonl").open("a") as stream:
                    print(json.dumps(item), file=stream)
    return results


def paired_speed_interval(matches):
    totals = {}
    for first, second in matches:
        times = totals.setdefault(first["input"], [0.0, 0.0])
        times[0] += first["seconds"]
        times[1] += second["seconds"]
    if len(totals) < 2:
        return None
    clusters = list(totals.values())
    rng = random.Random(42)
    ratios = []
    for _ in range(2000):
        sample = rng.choices(clusters, k=len(clusters))
        ratios.append(sum(x for x, _ in sample) / sum(y for _, y in sample))
    ratios.sort()
    return [ratios[49], ratios[1949]]


def summarize_speed(result, variants):
    branch, mode = result[0]["branch"], result[0]["mode"]
    summary = []
    for arm in variants:
        subset = [row for row in result if row["arm"] == arm]
        elapsed = sorted(r["seconds"] for r in subset)
        traces = [r["trace"] for r in subset]
        verify = sum(t.get("verification_calls", 0) for t in traces)
        active = sum(t.get("inner_active_position_batches", 0) for t in traces)
        summary.append(
            dict(
                arm=arm,
                branch=branch,
                mode=mode,
                requests=len(subset),
                mean_seconds=mean(elapsed),
                p50_seconds=median(elapsed),
                p95_seconds=elapsed[(95 * len(elapsed) - 1) // 100],
                tokens_per_second=sum(len(r["ids"]) for r in subset) / sum(elapsed)
                if branch == "text"
                else None,
                accepted_per_verification=sum(t.get("accepted", 0) for t in traces) / verify
                if verify
                else None,
                copies_per_active_position=sum(t.get("inner_accepted_steps", 0) for t in traces) / active
                if active
                else None,
                process_peak_bytes=max(r["process_peak_bytes"] for r in subset),
                averaged_counts={
                    key: mean(t[key] for t in traces if key in t)
                    for key in (
                        "verification_calls",
                        "decoder_batches",
                        "diffusion_calls",
                        "inner_target_denoiser_calls",
                        "inner_verified_transitions",
                    )
                    if any(key in t for t in traces)
                },
            )
        )
    grouped = {}
    for row in result:
        grouped.setdefault((row["input"], row["repetition"]), {})[row["arm"]] = row
    first, second = variants
    matches = [(pair[first], pair[second]) for pair in grouped.values()]
    pair = dict(
        first=first,
        second=second,
        branch=branch,
        mode=mode,
        pairs=len(matches),
        speedup_second=sum(a["seconds"] for a, _ in matches) / sum(b["seconds"] for _, b in matches),
        speedup_ci95=paired_speed_interval(matches),
        identical_tokens=sum(a["ids"] == b["ids"] for a, b in matches) if branch == "text" else None,
    )
    return dict(arms=summary, paired=[pair])


@torch.inference_mode()
def speed(args):
    gpu = native.check_gpu(args)
    target, metadata = load_target(args)
    draft = load_draft(target, args.draft_checkpoint, target_metadata=metadata)
    variants = ["A", "D64" if args.branch == "text" else "D100"]
    write(
        args.output_dir / "plan.json",
        dict(
            target=metadata,
            gpu=gpu,
            shared_gpu_allowed=args.allow_shared_gpu,
            inputs_sha256=native.digest(args.inputs),
            draft_sha256=native.digest(args.draft_checkpoint),
            arms=variants,
            inference_protocol=args.inference_protocol,
        ),
    )
    rows = time_requests(args, target, draft, variants)
    summary = summarize_speed(rows, variants)
    write(args.output_dir / "summary.json", summary)
    print(summary["paired"])


def main():
    args = parse_args()
    require_experiment_output(args.output_dir)
    write(
        args.output_dir / "launch.json",
        {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    )
    torch.set_num_threads(1)
    native.seed_all(args.seed, torch)
    with torch.no_grad():
        if args.command == "speed":
            speed(args)
        else:
            test(args)


if __name__ == "__main__":
    main()
