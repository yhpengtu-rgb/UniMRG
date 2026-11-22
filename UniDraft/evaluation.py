"""Thin adapters around existing VLMEvalKit and pixel evaluation formats."""

import json
import sys
from copy import copy
from pathlib import Path

from PIL import Image

from . import native as bench
from eval_pixel import DEFAULT_SAMPLES, load_prompts, output_paths
from .inference import baseline_text, conditions, quality_image, repeat_conditions, seeded_image, text_call
from .runtime import REPO, load_draft, load_target, write


def evaluate_images(args):
    target, metadata = load_target(args)
    if not args.disable_acceleration and not args.draft_checkpoint:
        raise ValueError("Image evaluation requires a trained draft or --disable-acceleration")
    draft = (
        load_draft(target, args.draft_checkpoint, target_metadata=metadata)
        if args.draft_checkpoint and not args.disable_acceleration
        else None
    )
    draft_hash = bench.digest(args.draft_checkpoint) if args.draft_checkpoint else None
    prompt_path = args.prompts or REPO / (
        "Benchmark/geneval/evaluation_metadata.jsonl"
        if args.benchmark == "geneval"
        else "Benchmark/dpg_bench/prompts.json"
    )
    rows = load_prompts(args.benchmark, prompt_path)
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid image evaluation shard")
    if args.limit:
        rows = rows[: args.limit]
    count = (
        DEFAULT_SAMPLES[args.benchmark]
        if args.samples_per_prompt is None
        else args.samples_per_prompt
    )
    if count < 1 or args.image_batch_size < 1:
        raise ValueError("samples_per_prompt must be positive")
    images = args.output_dir / "images"
    images.mkdir()
    # The existing score_pixel.py requires its standard manifest beside images.
    # Image layout alone was insufficient to run the scorer in the old V8 path.
    write(
        images.with_name(images.name + ".pixel_run.json"),
        dict(
            benchmark=args.benchmark,
            checkpoint=str(args.target_checkpoint.resolve()),
            prompts=str(prompt_path.resolve()),
            prompts_sha256=bench.digest(prompt_path),
            limit=args.limit or None,
            samples_per_prompt=count,
            image_size=args.image_size,
            num_iter=args.rounds,
            cfg=args.cfg,
            seed=args.seed,
            world_size=1,
            batch_size=min(count, args.image_batch_size),
            noise_layout="indexed batch dimension; seed per prompt/sample group; batch1 unchanged",
            sampler="indexed_native" if args.disable_acceleration else "v8_" + args.image_mode,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            inference_protocol=args.inference_protocol,
            draft_checkpoint=str(args.draft_checkpoint),
            draft_sha256=draft_hash,
        ),
    )
    with (args.output_dir / "trace.jsonl").open("x") as stream:
        for index, row in enumerate(rows):
            if index % args.shard_count != args.shard_index:
                continue
            paths = output_paths(args.benchmark, images, index, row, count)
            prompt = row["prompt"] if args.benchmark == "geneval" else row[1]
            context = conditions(target, prompt, args.cfg)
            if args.benchmark == "geneval":
                paths[0].parent.parent.mkdir(parents=True, exist_ok=True)
                (paths[0].parent.parent / "metadata.jsonl").write_text(json.dumps(row) + "\n")
            for start in range(0, count, args.image_batch_size):
                group = paths[start : start + args.image_batch_size]
                seed = args.seed + index * 100000 + start
                local = copy(args)
                local.seed = seed
                group_context = repeat_conditions(context, len(group), args.cfg)
                if args.disable_acceleration:
                    output, trace = quality_image(target, group_context, local)
                else:
                    output, trace = seeded_image(target, draft, group_context, local)
                for offset, path in enumerate(group):
                    array = (
                        ((output[offset].float().clamp(-1, 1) + 1) * 127.5)
                        .round()
                        .byte()
                        .permute(1, 2, 0)
                        .cpu()
                        .numpy()
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(array).save(path)
                    stream.write(
                        json.dumps(
                            dict(
                                index=index,
                                sample=start + offset,
                                seed=seed,
                                group_offset=offset,
                                generation_batch=len(group),
                                path=str(path),
                                trace=trace,
                            )
                        )
                        + "\n"
                    )
                stream.flush()
    write(
        args.output_dir / "evaluation.json",
        dict(
            completed=True,
            benchmark=args.benchmark,
            prompts=len(rows),
            samples_per_prompt=count,
            target=metadata,
            draft_sha256=draft_hash,
            generation_batch=min(count, args.image_batch_size),
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            image_mode="indexed_native" if args.disable_acceleration else args.image_mode,
            prompt_sha256=bench.digest(prompt_path),
            rounds=args.rounds,
            diffusion_steps=args.diffusion_steps,
            scoring="UniDraft/score.py reuses Harmon/scripts/score_pixel.py without changing experiment tables",
        ),
    )


def evaluate_understanding(args):
    if args.judge and "MMVP" in args.datasets and args.limit and args.limit % 2:
        raise ValueError(
            "MMVP scoring requires complete question pairs; use an even --limit (for example 2)"
        )
    sys.path.insert(0, str(REPO / "Benchmark/VLMEvalKit"))
    from vlmeval.vlm.harmon import Harmon as NativeAdapter
    from vlmeval.inference import infer_data_job
    from vlmeval.smp import get_pred_file_path

    target, metadata = load_target(args)
    if not args.disable_acceleration and not args.draft_checkpoint:
        raise ValueError(
            "Understanding evaluation requires a trained draft or --disable-acceleration"
        )
    draft = (
        load_draft(target, args.draft_checkpoint, target_metadata=metadata)
        if args.draft_checkpoint and not args.disable_acceleration
        else None
    )

    class Adapter(NativeAdapter):
        def __init__(self):
            # Reuse prompt/image and generic generation protocol without calling
            # the old constructor, which would load another full target model.
            self.model = target
            self.image_size = args.image_size
            self.use_dllm = False
            self.kwargs = dict(max_new_tokens=args.fixed_tokens, do_sample=False)

        def generate_inner(self, message, dataset=None):
            if not any(m["type"] == "image" for m in message):
                prompt = "\n".join(m["value"] for m in message if m["type"] == "text")
                ids = target.tokenizer.encode(
                    target.prompt_template["INSTRUCTION"].format(input=prompt), return_tensors="pt"
                ).to(target.device)
                embeddings = target.llm.get_input_embeddings()(ids)
            else:
                prompt, image_path = self.message_to_promptimg(message)
                pixels = self.process_image(image_path)
                embeddings = bench.prepare_embeddings(target, pixels, prompt, args.image_size)
            if args.disable_acceleration:
                ids = baseline_text(
                    target, embeddings, args.fixed_tokens, target.tokenizer.eos_token_id
                )
            else:
                ids, _ = text_call(target, draft, embeddings, args, target.tokenizer.eos_token_id)
            # Preserve the repository AR adapter's response processing.
            return (
                target.tokenizer.decode(ids[0], skip_special_tokens=False)
                .replace("<|im_end|>", "")
                .replace("<|endoftext|>", "")
                .strip()
            )

    model = Adapter()
    report = dict(
        completed=False,
        target=metadata,
        draft_sha256=bench.digest(args.draft_checkpoint) if draft else None,
        judge=args.judge,
        historical_judge_aligned=args.judge == "gpt-4o",
        datasets={},
        text_runtime_policy=dict(
            backend=args.text_backend,
            native_prefix_tokens=args.text_native_prefix,
            disabled=args.disable_acceleration,
        ),
    )
    for name in args.datasets:
        dataset = evaluation_dataset(name)
        if name == "HallusionBench":
            native_prompt = dataset.build_prompt

            def prompt_with_controls(row):
                if not row["image"]:
                    return [dict(type="text", value=row["question"])]
                return native_prompt(row)

            dataset.build_prompt = prompt_with_controls
        if args.limit:
            dataset.data = dataset.data.iloc[: args.limit].copy()
        directory = args.output_dir / name
        directory.mkdir()
        # VLMEvalKit drops the image column in place when exporting predictions.
        dataset_rows = dataset.data.copy(deep=False)
        model = infer_data_job(model, str(directory), "V8", dataset, api_nproc=1)
        dataset.data = dataset_rows
        prediction = get_pred_file_path(str(directory), "V8", name, use_env_format=True)
        report["datasets"][name] = dict(prediction=str(prediction), samples=len(dataset.data))
        if args.judge:
            report["datasets"][name].update(score_understanding(dataset, prediction, args))
        write(args.output_dir / "evaluation.json", report)
    primary = ("MMBench_DEV_EN", "RealWorldQA", "MMVP", "HallusionBench", "VSR-zeroshot")
    if all("primary_score_percent" in report["datasets"].get(name, {}) for name in primary):
        report["single_test_average_percent"] = (
            sum(report["datasets"][name]["primary_score_percent"] for name in primary) / 5
        )
        counts = {
            name: report["datasets"][name].get("image_only", report["datasets"][name])["samples"]
            for name in primary
        }
        report["full_single_test"] = counts == dict(zip(primary, (4329, 765, 300, 951, 1222)))
    report["completed"] = True
    write(args.output_dir / "evaluation.json", report)


def evaluation_dataset(name):
    from vlmeval.dataset.image_mcq import ImageMCQDataset
    from vlmeval.dataset.image_yorn import ImageYORNDataset

    if name == "HallusionBench":

        class FullHallusion(ImageYORNDataset):
            def load_data(self, dataset):
                data = super().load_data(dataset)
                # Native ImageBase expects strings in this optional column,
                # including the controls whose image and path are both absent.
                if "image_path" in data:
                    data = data.copy()
                    data["image_path"] = data["image_path"].fillna("")
                return data

        return FullHallusion(dataset=name, skip_noimg=False)
    cls = ImageYORNDataset if name in ("HallusionBench", "VSR-zeroshot") else ImageMCQDataset
    # Hallusion includes 178 language-only controls. Keep them instead of the
    # adapter's default skip_noimg filtering; report the image subset separately.
    return cls(dataset=name, skip_noimg=True)


def score_understanding(dataset, prediction, args):
    """Keep the historical Single-Test metrics and Hallusion image-only scope."""
    from contextlib import ExitStack
    import os
    from unittest.mock import patch
    import pandas as pd
    from vlmeval.smp import load, dump, get_intermediate_file_path
    from vlmeval.dataset import image_mcq, image_yorn
    from vlmeval.dataset.utils.judge_util import build_judge

    def strict_judge(**kwargs):
        model = build_judge(**kwargs)
        working = model.working

        def checked_working():
            if not working():
                raise RuntimeError("Configured judge unavailable; refusing exact_matching fallback")
            return True

        model.working = checked_working
        return model

    prediction = str(prediction)
    name = dataset.dataset_name
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, PRINT_VANILLA="1"))
        if args.judge != "exact_matching":
            for module in (image_mcq, image_yorn):
                stack.enter_context(patch.object(module, "build_judge", strict_judge))
        metrics = dataset.evaluate(prediction, model=args.judge, nproc=args.judge_workers)
        result = dict(metrics=metrics.to_dict(orient="records"), primary_scope="all")
        if name == "HallusionBench":
            frame = load(prediction)
            cache = load(get_intermediate_file_path(prediction, "_auxmatch"))
            image_ids = set(dataset.data.loc[dataset.data["image"].map(bool), "index"])
            for scope, mask in (
                ("image_only", frame["index"].isin(image_ids)),
                ("text_controls", ~frame["index"].isin(image_ids)),
            ):
                subset = frame.loc[mask]
                if subset.empty:
                    continue
                path = str(
                    Path(prediction).with_name(Path(prediction).stem + "_" + scope + ".xlsx")
                )
                dump(subset, path)
                # Reuse the full run's extracted answers, including judged Unknowns.
                dump(
                    cache.loc[cache["index"].isin(subset["index"])],
                    get_intermediate_file_path(path, "_auxmatch"),
                )
                scoped = dataset.evaluate(path, model=args.judge, nproc=args.judge_workers)
                result[scope] = dict(samples=len(subset), metrics=scoped.to_dict(orient="records"))
                if scope == "image_only":
                    result.update(
                        primary_score_percent=float(
                            scoped.loc[scoped["split"] == "Overall", "aAcc"].iloc[0]
                        ),
                        primary_scope=scope,
                    )
        elif name == "MMBench_DEV_EN":
            if args.judge == "exact_matching":
                from vlmeval.utils import can_infer

                frame = load(prediction)
                hits = [
                    can_infer(
                        row["prediction"],
                        {k: row[k] for k in "ABCD" if k in frame and pd.notna(row[k])},
                    )
                    == row["answer"]
                    for _, row in frame.iterrows()
                ]
                score = sum(hits) / len(hits) * 100.0
            else:
                scores = pd.read_csv(get_intermediate_file_path(prediction, "_acc_all", "csv"))
                single = scores.loc[scores["split"].str.startswith("vanilla_all")]
                if len(single) != 1:
                    raise ValueError("Expected one MMBench vanilla_all result")
                score = float(single["Overall"].iloc[0]) * 100.0
            result.update(primary_score_percent=score, primary_scope="single_test")
        elif name in ("RealWorldQA", "MMVP", "VSR-zeroshot"):
            field, scale = {
                "RealWorldQA": ("Overall", 100.0),
                "MMVP": ("Average", 100.0),
                "VSR-zeroshot": ("acc", 1.0),
            }[name]
            result["primary_score_percent"] = float(metrics[field].iloc[0]) * scale
        return result
