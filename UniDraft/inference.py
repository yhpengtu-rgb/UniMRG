"""One set of native and U calls for all entry points."""

import torch
from . import native as bench
from .text_verifier import request_seed, _native_greedy
from .mar import sample_images
from .text import generate_text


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
    return generate_text(
        target,
        draft,
        embeddings,
        max_new_tokens=args.fixed_tokens,
        block_size=args.block_size,
        eos_token_id=eos,
        native_prefix_tokens=args.text_native_prefix,
        backend=args.text_backend,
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
        progress=False
    ), dict(mode="original_native")


def text_embeddings(target, args):
    if args.image:
        from PIL import Image

        with Image.open(args.image) as image:
            pixels = bench.prepare_image(image.convert("RGB"), args.image_size)
        return bench.prepare_embeddings(target, pixels, args.question, args.image_size)
    ids = target.tokenizer.encode(
        target.prompt_template["INSTRUCTION"].format(input=args.question), return_tensors="pt"
    ).to(target.device)
    return target.llm.get_input_embeddings()(ids)
