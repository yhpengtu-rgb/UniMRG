"""Collect native text trajectories and block-start image teacher states."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from . import native as bench
from .runtime import load_target, write
from .model import DraftConfig
from .inference import baseline_text, conditions, seeded_image
from .protocol import DATA_SCHEMA
from .upstream import provenance
def collect(args):
    if args.inputs is None or args.split is None:
        raise ValueError('collect requires --inputs and explicit --split')
    if any(word in str(args.inputs).lower() for word in ('geneval', 'dpgbench', 'lmu', 'mmbench', 'mmvp')):
        raise ValueError('Use training-source prompts, not official evaluation inputs')
    rows = [json.loads(x) for x in args.inputs.read_text().splitlines() if x.strip()]
    rows = rows[:args.limit] if args.limit else rows
    if not rows or any(row.get('split') != args.split for row in rows):
        raise ValueError('Empty input or missing/mixed explicit split tags')
    target, metadata = load_target(args)
    source = 'native_teacher'
    data_meta = dict(schema=DATA_SCHEMA, split=args.split, target=metadata,
        upstream=provenance(), inputs_sha256=bench.digest(args.inputs),
        image_size=args.image_size, rounds=args.rounds, cfg=args.cfg, completed=False,
        text_layers=list(DraftConfig.text_layers),
        diffusion_steps=args.diffusion_steps,
        inference_protocol=args.inference_protocol,
        short_text_requests_without_draft_labels=0,collect_branch=args.collect_branch,
        draft_sha256=None,
        trajectory_source=dict(text=source, image='block_native_target_teacher'),
        source_images=[])
    data_meta['image_teacher_view']='block'
    data_meta['image_seed_rule']='base_seed + source_index * 100000'
    if args.collect_branch == 'text':
        data_meta['trajectory_source']['image'] = 'not_collected'
    if args.collect_branch=='image':
        data_meta['trajectory_source']['text']='not_collected'
    manifest = (args.output_dir / 'manifest.jsonl').open('x')
    for index, row in enumerate(rows):
        image_seed=args.seed+index*100000
        image_path = Path(row['image'])
        if not image_path.is_absolute():
            image_path = args.image_root / image_path
        image_digest = bench.digest(image_path)
        if image_digest in data_meta['source_images']:
            raise ValueError('Duplicate source image in collection split')
        data_meta['source_images'].append(image_digest)
        if args.collect_branch != 'image':
            with Image.open(image_path) as image:
                pixels = bench.prepare_image(image.convert('RGB'), args.image_size)
            question = row.get('question', 'Describe this image in detail.')
            embedding = bench.prepare_embeddings(target, pixels, question, args.image_size)
            answer = baseline_text(target, embedding, args.fixed_tokens, target.tokenizer.eos_token_id)
            if answer.shape[1] < 2:
                data_meta['short_text_requests_without_draft_labels'] += 1
            else:
                from .text import teacher_trajectory
                trajectory=teacher_trajectory(target,embedding,answer,data_meta['text_layers'])
                text_file = f'text_{index:06d}.pt'
                torch.save(trajectory, args.output_dir/text_file)
                anchors = np.unique(np.linspace(0, answer.shape[1]-2, args.anchors, dtype=int))
                for anchor in anchors:
                    record = dict(task='text', file=text_file, split=args.split, source=source, anchor=int(anchor),
                                  count=min(args.block_size, answer.shape[1]-int(anchor)-1))
                    manifest.write(json.dumps(record)+'\n')
        if args.collect_branch == 'text':
            manifest.flush()
            write(args.output_dir/'dataset.json',data_meta)
            print('collected',index+1,'/',len(rows),'text only',flush=True)
            continue
        wanted = set(np.linspace(1, args.rounds-1, args.anchors, dtype=int))
        if args.image_mode == 'cspd':
            wanted = {args.warmup_rounds+((r-args.warmup_rounds)//args.future_rounds)*args.future_rounds
                      for r in wanted if r>=args.warmup_rounds}
        def save_image_state(state, memory, selected, dist, action, current):
            if state.round_id not in wanted or memory is None:
                return
            expanded = torch.cat((selected, selected)) if args.cfg != 1 else selected
            name = f'image_{index:06d}_{state.round_id:03d}.pt'
            item = dict(features=memory.cpu(), tokens=state.tokens.cpu(), mask=state.mask.cpu(),
                selected=selected.cpu(), labels=dist.sample.cpu(),
                target_conditioning=current[expanded].cpu(), round_id=state.round_id,
                memory_version='previous_effective_target_view', rounds=args.rounds,
                cfg=args.cfg, shape=(args.image_size//16,)*2, action=action,
                order=state.order.cpu(), noise_seed=image_seed, source=source)
            item['conditioning_target']='block'
            torch.save(item, args.output_dir/name)
            manifest.write(json.dumps(dict(task='image',file=name,split=args.split,source=source))+'\n')
            manifest.flush()
        context = conditions(target, row['prompt'], args.cfg)
        image_args=__import__('copy').copy(args);image_args.seed=image_seed
        _, image_trace = seeded_image(target, None, context, image_args, mode='block-native', observer=save_image_state)
        write(args.output_dir/f'image_trace_{index:06d}.json', image_trace)
        manifest.flush()
        write(args.output_dir/'dataset.json', data_meta)
        print('collected', index+1, '/', len(rows), flush=True)
    manifest.close()
    data_meta['completed'] = True
    write(args.output_dir/'dataset.json', data_meta)
