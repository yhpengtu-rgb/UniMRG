"""Native MMEngine runner/optimizers with a single jointly trained DFlash core."""
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from mmengine.model import BaseModel
from mmengine.hooks import Hook
from mmengine.runner import Runner

from .data import Trajectories, collate_one
from .runtime import draft_settings, load_draft, load_target, save_draft, write
from .protocol import validate_target, validate_protocol
from .upstream import provenance


class JointModel(BaseModel):
    def __init__(self, target, draft, kd_weight=1., text_loss_decay=0., conditioning_kd_weight=0.,
                 image_endpoint_fraction=0., native_image_loss_weight=1.):
        super().__init__()
        self.target, self.draft = target, draft
        self.kd_weight = kd_weight
        self.text_loss_decay = text_loss_decay
        self.conditioning_kd_weight = conditioning_kd_weight
        self.image_endpoint_fraction = image_endpoint_fraction
        self.native_image_loss_weight=native_image_loss_weight
        if text_loss_decay < 0 or conditioning_kd_weight < 0 or not 0 <= image_endpoint_fraction <= 1:
            raise ValueError('Invalid training loss weights/time sampling')
        if native_image_loss_weight<0:
            raise ValueError('Native image loss weight must be nonnegative')
        self.last_metrics = {}

    def train(self, mode=True):
        super().train(mode)
        self.target.eval()  # frozen target never switches on dropout
        return self

    def init_weights(self):
        # Target is already restored and draft is initialized/restored. Do not
        # recursively call HuggingFace init_weights on the frozen target.
        self._is_init = True

    def forward(self, data, mode='loss'):
        if mode != 'loss':
            raise ValueError('Use isolated inference entry points')
        target, draft = self.target, self.draft
        device, dtype = target.device, target.dtype
        item = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
                if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        source = item.get('source', 'unspecified')
        if item['task'] == 'text':
            features = item['features']
            if 'anchors' in item:
                hidden, labels, weight_positions = draft.text_blocks(features, item['answer'],
                    item['prefix_length'], item['anchors'], target.llm.get_input_embeddings())
            else:
                labels = item['labels']
                positions = torch.arange(features.shape[1] + labels.shape[1] + 1, device=device)[None]
                hidden = draft.text(features, target.llm.get_input_embeddings()(item['anchor_id']), positions)
                weight_positions = torch.arange(labels.shape[-1],device=device)
            logits = target.llm.get_output_embeddings()(hidden)
            per_token = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction='none').reshape_as(labels)
            weights = torch.ones(per_token.shape[-1],device=device)
            if self.text_loss_decay:
                weights = torch.exp(-weight_positions/self.text_loss_decay)
            loss = (per_token * weights).sum(-1).div(weights.sum()).mean()
            self.last_metrics = dict(task='text', source=source, ce=float(loss.detach()),
                ce_by_position=per_token.detach().mean(0).cpu().tolist(),
                anchor_position=item.get('anchor_position'), text_loss_decay=self.text_loss_decay,
                supervised_tokens=labels.numel(),anchors=int(item['anchors'].numel()) if 'anchors' in item else 1)
            return dict(loss_text=loss)
        cfg = item['cfg']
        expand = (lambda x: torch.cat((x, x))) if cfg != 1 else (lambda x: x)
        conditioning = draft.image(item['features'], expand(item['tokens']), expand(item['mask']),
            expand(item['selected']), item['round_id'], item['rounds'], item['shape']).flatten(0, 1)
        latent = expand(item['labels'])
        # Native diffusion objective/variance loss, plus same-state teacher
        # denoiser KD. The teacher uses its CURRENT correct conditioning, while
        # the draft receives only the legally available stale memory and delta.
        native_loss = draft.image_head(latent, conditioning) if self.native_image_loss_weight else conditioning.new_zeros(())
        diffusion = target.mar.diffloss.train_diffusion
        time = torch.randint(diffusion.num_timesteps, (latent.shape[0],), device=device)
        endpoint_count = int(time.numel()*self.image_endpoint_fraction)
        if self.image_endpoint_fraction and not endpoint_count:
            endpoint_count = 1
        time[:endpoint_count] = diffusion.num_timesteps-1
        noisy = diffusion.q_sample(latent, time)
        with torch.no_grad():
            desired = target.mar.diffloss.net(noisy, time, item['target_conditioning'])
        actual = draft.image_head.net(noisy, time, conditioning)
        channels = latent.shape[-1]
        kd = F.mse_loss(actual[:, :channels].float(), desired[:, :channels].float())
        variance_kd = F.mse_loss(actual[:, channels:].float(), desired[:, channels:].float())
        conditioning_kd = conditioning.new_zeros(())
        if self.conditioning_kd_weight:
            if conditioning.shape != item['target_conditioning'].shape:
                raise ValueError('Conditioning KD requires matching target/draft output space')
            conditioning_kd = F.mse_loss(conditioning.float(),item['target_conditioning'].float())
        self.last_metrics = dict(task='image', source=source, diffusion=float(native_loss.detach()),
            kd=float(kd.detach()), variance_kd=float(variance_kd.detach()),
            conditioning_kd=float(conditioning_kd.detach()), endpoint_count=endpoint_count,
            image_head_mode=draft.settings.image_head_mode)
        return dict(loss_image=self.native_image_loss_weight*native_loss + self.kd_weight * (kd + .1 * variance_kd)
                    + self.conditioning_kd_weight*conditioning_kd)


class DraftCheckpointHook(Hook):
    priority = 'VERY_LOW'
    def __init__(self, directory, metadata, interval=1000):
        self.directory, self.metadata, self.interval = Path(directory), metadata, interval

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if (runner.iter + 1) % self.interval == 0 or runner.iter + 1 == runner.max_iters:
            if runner.rank == 0:
                model = runner.model.module if hasattr(runner.model, 'module') else runner.model
                save_draft(self.directory / f'draft_iter_{runner.iter+1}.pth', model.draft,
                           self.metadata, iteration=runner.iter+1)


def train(args):
    local = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    launcher = 'pytorch' if world > 1 else 'none'
    if world > 1:
        from mmengine.dist import init_dist
        init_dist('pytorch', backend='nccl')
    torch.cuda.set_device(local)
    target, metadata = load_target(args)
    dataset = Trajectories(args.manifest, split='train', task=args.train_task,
        dynamic_text_anchors=args.dynamic_text_anchors,text_anchors_per_step=args.text_anchors_per_step,
        text_manifest=args.text_manifest,pool_shuffle_seed=args.seed,text_per_image=args.text_per_image)
    validate_target(dataset.metadata['target'], metadata)
    # Cached labels and noise grids cannot be silently retargeted by an override.
    validate_protocol(dataset.metadata['inference_protocol'], args.inference_protocol)
    if dataset.metadata['upstream'] != provenance():
        raise ValueError('Training trajectories use a different upstream snapshot')
    draft = load_draft(target, args.draft_checkpoint, draft_settings(args), metadata, training=True)
    if list(draft.settings.text_layers) != dataset.metadata.get('text_layers', [13,27]):
        raise ValueError('Dataset target-feature layers do not match draft')
    model = JointModel(target, draft, args.kd_weight, args.text_loss_decay,
                       args.conditioning_kd_weight, args.image_endpoint_fraction, args.native_image_loss_weight)
    # BaseModel.train_step expects the standard data preprocessor call signature.
    from mmengine.model import BaseDataPreprocessor
    model.data_preprocessor = BaseDataPreprocessor()
    updates = args.iterations // args.accumulation
    if updates < 1 or args.iterations % args.accumulation:
        raise ValueError('iterations must be a positive multiple of accumulation')
    schedulers=None
    if args.cosine_lr:
        warmup=max(1,int(args.iterations*args.warmup_ratio))
        if not 0 < args.warmup_ratio < 1 or warmup>=args.iterations:
            raise ValueError('Cosine schedule requires a warmup ratio in (0,1)')
        schedulers=[dict(type='LinearLR',start_factor=.01,begin=0,end=warmup,by_epoch=False),
                    dict(type='CosineAnnealingLR',T_max=args.iterations-warmup,
                         eta_min=args.learning_rate*.1,begin=warmup,end=args.iterations,by_epoch=False)]
    runner = Runner(model=model, work_dir=str(args.output_dir), launcher=launcher,
        train_dataloader=dict(dataset=dataset, batch_size=1, num_workers=0,
            sampler=dict(type='DefaultSampler', shuffle=False), collate_fn=collate_one),
        train_cfg=dict(type='IterBasedTrainLoop', max_iters=args.iterations),
        optim_wrapper=dict(type='AmpOptimWrapper', dtype='bfloat16', loss_scale=1., accumulative_counts=args.accumulation,
            optimizer=dict(type='AdamW', lr=args.learning_rate, weight_decay=.01),
            clip_grad=dict(max_norm=1.)),
        cfg=dict(find_unused_parameters=True),
        param_scheduler=schedulers,
        default_hooks=dict(checkpoint=None, logger=dict(type='LoggerHook', interval=1)),
        custom_hooks=[DraftCheckpointHook(args.output_dir, metadata, args.save_interval)],
        log_processor=dict(type='LogProcessor',by_epoch=False),
        randomness=dict(seed=args.seed,diff_rank_seed=bool(args.dynamic_text_anchors or args.text_anchors_per_step>1)),
        env_cfg=dict(dist_cfg=dict(backend='nccl')),
        log_level='INFO')
    if runner.rank == 0:
        write(args.output_dir / 'train_manifest.json', dict(iterations=args.iterations,
            accumulation=args.accumulation, optimizer_updates=updates,
            world_size=world, trajectory_manifest=str(args.manifest),
            text_trajectory_manifest=str(args.text_manifest) if args.text_manifest else None,
            text_teacher_protocol_differences=dataset.text_teacher_protocol_differences,
            schedule=dataset.schedule, inference_protocol=args.inference_protocol,
            dynamic_text_anchors=args.dynamic_text_anchors,text_loss_decay=args.text_loss_decay,
            conditioning_kd_weight=args.conditioning_kd_weight,image_endpoint_fraction=args.image_endpoint_fraction,
            text_anchors_per_step=args.text_anchors_per_step,
            learning_rate=args.learning_rate,cosine_lr=args.cosine_lr,warmup_ratio=args.warmup_ratio,
            native_image_loss_weight=args.native_image_loss_weight,
            rank_seed_distinct=bool(args.dynamic_text_anchors or args.text_anchors_per_step>1),
            target=metadata, draft_config=draft.specification(), completed=False))
    runner.train()
    if runner.rank == 0:
        write(args.output_dir / 'train_complete.json', dict(completed=True,
            iterations=args.iterations, last_metrics=model.last_metrics))
