"""V2 generation, native reference calls and checkpoint checks."""

import torch
from PIL import Image

from . import native as bench
from .mar import sample_images
from .native import request_seed
from .runtime import load_draft, load_target, parameter_report, write
from .text import _native_greedy, generate_tree


def conditions(target, prompt, cfg):
    result = target.prepare_text_conditions("Generate an image: " + prompt, "Generate an image.")
    return result if cfg != 1 else {k: v[:1] for k, v in result.items()}


def repeat_conditions(context, batch, cfg):
    factor = 2 if cfg != 1 else 1
    if batch < 1 or any(v.shape[0] != factor for v in context.values()):
        raise ValueError("Repeat one prompt with a positive image batch")
    return {
        k: torch.cat([v[i : i + 1].expand(batch, *v.shape[1:]) for i in range(factor)], 0)
        for k, v in context.items()
    }


def baseline_text(target, embeddings, count, eos=None):
    return _native_greedy(target, embeddings, count, eos)


def text_call(target, draft, embeddings, args, eos):
    return generate_tree(
        target,
        draft,
        embeddings,
        max_new_tokens=args.fixed_tokens,
        block_size=args.block_size,
        eos_token_id=eos,
        native_prefix_tokens=args.text_native_prefix,
        tree_nodes=args.tree_nodes,
    )


def seeded_image(target, draft, context, args, **overrides):
    kwargs = dict(
        shape=(args.image_size // 16,) * 2,
        rounds=args.rounds,
        cfg=args.cfg,
        future_rounds=args.future_rounds,
        seed=args.seed,
        mode=args.image_mode,
        warmup_rounds=args.warmup_rounds,
    )
    kwargs.update(overrides)
    if args.image_mode == "gaussian" and "mode" not in overrides:
        from .gaussian import GaussianSampler

        kwargs.update(mode="block-native", kernel=GaussianSampler(draft, args.seed))
    with request_seed(args.seed, target.device):
        return sample_images(target, draft, context, **kwargs)


def quality_image(target, context, args):
    """Paired quality baseline: native MAR with U's position-indexed noise."""
    return seeded_image(target, None, context, args, mode="native")


def native_image(target, context, args):
    return target.sample(
        **context,
        num_iter=args.rounds,
        cfg=args.cfg,
        cfg_schedule="constant",
        image_shape=(args.image_size // 16,) * 2,
        progress=False,
    ), dict(mode="original_native")


def text_embeddings(target, args):
    if args.image:
        with Image.open(args.image) as image:
            pixels = bench.prepare_image(image.convert("RGB"), args.image_size)
        return bench.prepare_embeddings(target, pixels, args.question, args.image_size)
    ids = target.tokenizer.encode(
        target.prompt_template["INSTRUCTION"].format(input=args.question), return_tensors="pt"
    ).to(target.device)
    return target.llm.get_input_embeddings()(ids)


def save_image(path, output):
    array = ((output[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(array).save(path)


def test(args):
    if args.datasets or args.benchmark:
        from .evaluation import evaluate_images, evaluate_understanding

        if args.datasets and args.benchmark:
            raise ValueError("Run understanding and image benchmarks in separate output directories")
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
            else (baseline_text(target, embeddings, args.fixed_tokens, target.tokenizer.eos_token_id), {})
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
            with bench.request_seed(args.seed, target.device):
                output, trace = native_image(target, context, args)
        if not torch.isfinite(output).all():
            raise RuntimeError("Non-finite generated image")
        save_image(args.output_dir / "image.png", output)
        report["image"] = dict(shape=list(output.shape), finite=True, trace=trace)
    report["completed"] = True
    write(args.output_dir / "test.json", report)


@torch.inference_mode()
def check(args):
    """Check parameter sharing, causal masks and Gaussian head precision."""
    target, metadata = load_target(args)
    draft = load_draft(target, args.draft_checkpoint, target_metadata=metadata)
    report = parameter_report(target, draft)
    assert report["within_five_percent"]
    assert not any(p.requires_grad for p in target.parameters())
    assert draft.image_head is target.mar.diffloss
    assert not any(k.startswith("image_head.") for k in draft.state_dict())
    assert not hasattr(draft, "text_head")
    assert all(p.dtype == torch.float32 for p in draft.gaussian.parameters())
    assert next(draft.core.parameters()).dtype == target.dtype
    device, dtype = target.device, target.dtype
    feature = torch.randn(
        1, 14, draft.settings.width * len(draft.settings.text_layers), device=device, dtype=dtype
    )
    answer = torch.randint(target.llm.config.vocab_size, (1, 10), device=device)
    anchors = torch.tensor([3, 8], device=device)
    embedding = target.llm.get_input_embeddings()
    calls = []
    hook = draft.core.register_forward_hook(lambda *unused: calls.append(1))
    try:
        hidden, labels, offsets, valid = draft.text_blocks(
            feature, answer, 4, anchors, embedding, full_output=True
        )
        assert hidden.shape[1] == 2 * draft.settings.block_size
        assert valid.sum(1).tolist() == [6, 1] and labels[0, -1] == 0
        before = draft.text_blocks(feature, answer, 4, anchors[:1], embedding)[0]
        changed = feature.clone()
        changed[:, 7:] += 9
        after = draft.text_blocks(changed, answer, 4, anchors[:1], embedding)[0]
        assert torch.equal(before, after), "Text queries read future teacher states"
        text_calls = len(calls)
        memory = torch.randn(2, 16, target.mar.decoder_embed_dim, device=device, dtype=dtype)
        tokens = torch.randn(2, 16, target.mar.diffloss.in_channels, device=device, dtype=dtype)
        mask = torch.zeros(2, 16, device=device, dtype=torch.bool)
        mask[:, 8:] = True
        selected = mask.clone()
        selected[:, 10:] = False
        before = draft.image(memory, tokens, mask, selected, 1, 64, (4, 4))
        changed = tokens.clone()
        changed[mask] += 9
        after = draft.image(memory, changed, mask, selected, 1, 64, (4, 4))
        assert torch.equal(before, after), "Image queries read unknown latent values"
        mean, variance = draft.gaussian(3 * before[:1] - 2 * before[1:])
        assert torch.isfinite(mean).all() and torch.isfinite(variance).all() and (variance > 0).all()
        assert text_calls > 0 and len(calls) > text_calls
    finally:
        hook.remove()
    report.update(
        completed=True,
        draft_sha256=bench.digest(args.draft_checkpoint),
        shared_core_both_branches=True,
        target_frozen=True,
        text_future_mask=True,
        image_unknown_mask=True,
        full_query_block_near_eos=True,
        core_dtype=str(next(draft.core.parameters()).dtype),
        head_dtype="torch.float32",
    )
    write(args.output_dir / "check.json", report)
    print(report)
