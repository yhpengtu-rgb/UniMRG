"""Model inference and paired native/U speed measurements."""

from copy import copy
import json
from pathlib import Path
import torch
from PIL import Image
from . import native as bench
from .inference import conditions, baseline_text, native_image, seeded_image, text_call, text_embeddings
from .text_verifier import request_seed
from .runtime import load_target, load_draft, parameter_report, write


def save_image(path, output):
    array = (
        ((output[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    )
    Image.fromarray(array).save(path)


def test(args):
    if args.datasets or args.benchmark:
        from .evaluation import evaluate_images, evaluate_understanding

        if args.datasets and args.benchmark:
            raise ValueError(
                "Run understanding and image benchmarks in separate output directories"
            )
        return (evaluate_images if args.benchmark else evaluate_understanding)(args)
    target, metadata = load_target(args)
    if not args.disable_acceleration and not args.draft_checkpoint:
        raise ValueError("U inference requires --draft-checkpoint")
    draft = (
        load_draft(target, args.draft_checkpoint, target_metadata=metadata)
        if not args.disable_acceleration
        else None
    )
    report = dict(target=metadata, parameters=parameter_report(target, draft) if draft else None)
    if args.branch in ("text", "both"):
        embeddings = text_embeddings(target, args)
        ids, trace = (
            text_call(target, draft, embeddings, args, target.tokenizer.eos_token_id)
            if draft
            else (
                baseline_text(target, embeddings, args.fixed_tokens, target.tokenizer.eos_token_id),
                {},
            )
        )
        report["text"] = dict(
            ids=ids.cpu().tolist(),
            answer=target.tokenizer.decode(ids[0], skip_special_tokens=True),
            trace=trace,
        )
    if args.branch in ("image", "both"):
        context = conditions(target, args.prompt, args.cfg)
        if draft:
            output, trace = seeded_image(target, draft, context, args)
        else:
            with request_seed(args.seed, target.device):
                output, trace = native_image(target, context, args)
        if not torch.isfinite(output).all():
            raise RuntimeError("Non-finite generated image")
        save_image(args.output_dir / "image.png", output)
        report["image"] = dict(shape=list(output.shape), finite=True, trace=trace)
    report["completed"] = True
    write(args.output_dir / "test.json", report)


def speed(args):
    if not args.draft_checkpoint:
        raise ValueError("speed requires --draft-checkpoint")
    bench.check_gpu(args)
    rows = (
        [json.loads(line) for line in args.inputs.read_text().splitlines() if line.strip()]
        if args.inputs
        else [{}]
    )
    rows = rows[: args.limit] if args.limit else rows
    if not rows:
        raise ValueError("Speed inputs must not be empty")
    inputs = []
    for row in rows:
        local = copy(args)
        local.image = Path(row["image"]) if row.get("image") else args.image
        local.question = row.get("question", args.question)
        local.prompt = row.get("prompt", args.prompt)
        if local.image and not local.image.is_file():
            raise FileNotFoundError(local.image)
        local.seed = args.seed + len(inputs) * 100000
        inputs.append(local)
    target, metadata = load_target(args)
    draft = load_draft(target, args.draft_checkpoint, target_metadata=metadata)
    report = dict(
        completed=False,
        target=metadata,
        draft_sha256=bench.digest(args.draft_checkpoint),
        measurements=[],
        parameters=parameter_report(target, draft),
        cuda_graphs=dict(text=False, image=False),
        text_backend=args.text_backend,
        text_acceleration_attribution="draft-and-verify method",
        variant_labels=dict(original=args.baseline, dllm="UniDraft_verified_kernels"),
        reference_image_context="per_round" if args.baseline == "native" else "block_start",
        timing="synchronized model E2E: conditions/visual encoding/prefill/decode/VAE included; IO/loading/warmup excluded",
        image_noise_pairing=(
            "native global RNG vs indexed initial noise; same seed, unpaired draws"
            if args.baseline == "native"
            else "same indexed initial noise; internal proposal/correction streams differ"
        ),
        warmup_scope=dict(text="each input and variant", image="first input and variant"),
        warmups=args.warmups,
        repetitions_per_input=args.repetitions,
        inputs_sha256=bench.digest(args.inputs) if args.inputs else None,
        inputs=[
            dict(
                index=i,
                image=str(a.image) if a.image else None,
                question=a.question,
                prompt=a.prompt,
                seed=a.seed,
            )
            for i, a in enumerate(inputs)
        ],
        text_token_count="actual emitted token IDs, including EOS when present; excludes input and rejected proposals",
    )
    path = args.output_dir / "results.json"
    for branch in ("text", "image"):
        if args.branch not in (branch, "both"):
            continue
        for index, local in enumerate(inputs):
            extra = dict(batch=1, input_index=index)
            warmups = args.warmups if branch == "text" or index == 0 else 0
            if branch == "text":
                # Loading, padding and resize stay outside the timer; VAE stays inside.
                pixels = None
                if local.image:
                    with Image.open(local.image) as image:
                        pixels = bench.prepare_image(image.convert("RGB"), local.image_size)

                def prepare():
                    return (
                        bench.prepare_embeddings(target, pixels, local.question, local.image_size)
                        if pixels is not None
                        else text_embeddings(target, local)
                    )

                def analyze_text(name, out):
                    ids = out[0][0].tolist()
                    return dict(
                        units=len(ids),
                        output_tokens=len(ids),
                        unit="text_tokens/s",
                        token_ids=ids,
                        stop_reason=(
                            "eos" if eos is not None and ids and ids[-1] == eos else "length"
                        ),
                        trace=out[1],
                    )

                modes = (
                    ("fixed", "natural")
                    if args.text_length_mode == "both"
                    else (args.text_length_mode,)
                )
                for mode in modes:
                    eos = None if mode == "fixed" else target.tokenizer.eos_token_id
                    legacy = copy(local)
                    legacy.text_backend = "parallel"
                    legacy.text_native_prefix = 4
                    calls = dict(
                        original=(
                            (lambda: text_call(target, draft, prepare(), legacy, eos))
                            if args.baseline == "u"
                            else (
                                lambda: (
                                    baseline_text(target, prepare(), local.fixed_tokens, eos),
                                    {},
                                )
                            )
                        ),
                        dllm=lambda: text_call(target, draft, prepare(), local, eos),
                    )
                    bench.measure_pair(
                        calls,
                        analyze_text,
                        "understanding/" + mode,
                        local,
                        report,
                        path,
                        extra,
                        warmups=warmups,
                        check_tokens=True,
                    )
            else:

                def image_reference():
                    context = conditions(target, local.prompt, local.cfg)
                    if args.baseline == "native":
                        return native_image(target, context, local)
                    return seeded_image(
                        target,
                        draft if args.baseline == "u" else None,
                        context,
                        local,
                        mode="cspd" if args.baseline == "u" else "block-native",
                    )

                calls = dict(
                    original=image_reference,
                    dllm=lambda: seeded_image(
                        target, draft, conditions(target, local.prompt, local.cfg), local
                    ),
                )
                bench.measure_pair(
                    calls,
                    lambda name, out: dict(
                        units=(local.image_size // 16) ** 2, unit="latent_tokens/s", trace=out[1]
                    ),
                    "generation",
                    local,
                    report,
                    path,
                    extra,
                    warmups=warmups,
                )
            report["per_input_summary"] = {
                str(i): bench.paired_summary(
                    [row for row in report["measurements"] if row["input_index"] == i]
                )
                for i in range(len(inputs))
            }
            write(path, report)
            print(f"Completed {branch} input {index+1}/{len(inputs)}", flush=True)
    report["completed"] = True
    write(path, report)
    print(report["summary"])
