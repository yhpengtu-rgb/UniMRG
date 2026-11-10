"""Model inference and paired native/U speed measurements."""
import torch
from PIL import Image
from . import native as bench
from .inference import conditions, baseline_text, native_image, seeded_image, text_embeddings
from .text_verifier import request_seed
from .runtime import load_target, load_draft, parameter_report, write
from .text import generate_text


def text_call(target, draft, embeddings, args, eos):
    return generate_text(target, draft, embeddings, max_new_tokens=args.fixed_tokens,
        block_size=args.block_size, eos_token_id=eos,
        native_prefix_tokens=args.text_native_prefix, branches=args.text_branches)


def save_image(path, output):
    array = ((output[0].float().clamp(-1, 1)+1)*127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(array).save(path)


def test(args):
    if args.datasets or args.benchmark:
        from .evaluation import evaluate_images, evaluate_understanding
        if args.datasets and args.benchmark:
            raise ValueError('Run understanding and image benchmarks in separate output directories')
        return (evaluate_images if args.benchmark else evaluate_understanding)(args)
    target, metadata = load_target(args)
    if not args.disable_acceleration and not args.draft_checkpoint:
        raise ValueError('U inference requires --draft-checkpoint')
    draft = load_draft(target, args.draft_checkpoint, target_metadata=metadata) if not args.disable_acceleration else None
    report = dict(target=metadata, parameters=parameter_report(target, draft) if draft else None)
    if args.branch in ('text', 'both'):
        embeddings = text_embeddings(target, args)
        ids, trace = text_call(target, draft, embeddings, args, target.tokenizer.eos_token_id) if draft else (
            baseline_text(target, embeddings, args.fixed_tokens, target.tokenizer.eos_token_id), {})
        report['text'] = dict(ids=ids.cpu().tolist(), answer=target.tokenizer.decode(ids[0], skip_special_tokens=True), trace=trace)
    if args.branch in ('image', 'both'):
        context = conditions(target, args.prompt, args.cfg)
        with request_seed(args.seed, target.device):
            output, trace = seeded_image(target, draft, context, args) if draft else native_image(target, context, args)
        if not torch.isfinite(output).all():
            raise RuntimeError('Non-finite generated image')
        save_image(args.output_dir/'image.png', output)
        report['image'] = dict(shape=list(output.shape), finite=True, trace=trace)
    report['completed'] = True
    write(args.output_dir/'test.json', report)


def speed(args):
    if not args.draft_checkpoint:
        raise ValueError('speed requires --draft-checkpoint')
    bench.check_gpu(args)
    target, metadata = load_target(args)
    draft = load_draft(target, args.draft_checkpoint, target_metadata=metadata)
    report = dict(completed=False, target=metadata, measurements=[],
        parameters=parameter_report(target, draft), cuda_graphs=False,
        variant_labels=dict(original='native_AR_MAR', dllm='V8_U'),
        timing='synchronized model E2E: conditions/visual encoding/prefill/decode/VAE included; IO/loading/warmup excluded',
        image_noise_pairing='native global RNG vs U indexed noise; same seed, unpaired draws')
    path = args.output_dir/'results.json'
    if args.branch in ('text', 'both'):
        # Loading, padding and resize stay outside the timer; VAE stays inside.
        pixels = None
        if args.image:
            with Image.open(args.image) as image:
                pixels = bench.prepare_image(image.convert('RGB'), args.image_size)
        def prepare():
            return bench.prepare_embeddings(target, pixels, args.question, args.image_size) if pixels is not None else text_embeddings(target, args)
        modes = ('fixed', 'natural') if args.text_length_mode == 'both' else (args.text_length_mode,)
        for mode in modes:
            eos = None if mode == 'fixed' else target.tokenizer.eos_token_id
            calls = dict(original=lambda: (baseline_text(target, prepare(), args.fixed_tokens, eos), {}),
                         dllm=lambda: text_call(target, draft, prepare(), args, eos))
            bench.measure_pair(None, calls,
                lambda name, out: dict(units=out[0].shape[1], unit='text_tokens/s', trace=out[1]),
                'understanding/'+mode, args, report, path, dict(batch=1))
    if args.branch in ('image', 'both'):
        calls = dict(original=lambda: native_image(target, conditions(target, args.prompt, args.cfg), args),
                     dllm=lambda: seeded_image(target, draft, conditions(target, args.prompt, args.cfg), args))
        bench.measure_pair(None, calls,
            lambda name, out: dict(units=(args.image_size//16)**2, unit='latent_tokens/s', trace=out[1]),
            'generation', args, report, path, dict(batch=1))
    report['completed'] = True
    write(path, report)
    print(report['summary'])
