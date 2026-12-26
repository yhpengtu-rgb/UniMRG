"""Native MMEngine runner/optimizers with a single jointly trained DFlash core."""

import os
import time
from pathlib import Path

import torch
from mmengine.hooks import Hook
from mmengine.model import BaseModel
from mmengine.runner import Runner
from torch.nn import functional as F

from .data import Trajectories, collate_one
from .protocol import provenance, validate_protocol, validate_target
from .runtime import load_draft, load_target, save_draft, write


class JointModel(BaseModel):
    def __init__(self, target, draft, args):
        super().__init__()
        self.target, self.draft = target, draft
        self.text_loss_decay = args.text_loss_decay
        self.conditioning_kd_weight = args.conditioning_kd_weight
        self.image_endpoint_fraction = args.image_endpoint_fraction
        self.last_metrics = {}

    def train(self, mode=True):
        super().train(mode)
        self.target.eval()  # frozen target never switches on dropout
        return self

    def init_weights(self):
        # Target is already restored and draft is initialized/restored. Do not
        # recursively call HuggingFace init_weights on the frozen target.
        self._is_init = True

    def forward(self, data, mode="loss"):
        if mode != "loss":
            raise ValueError("Use isolated inference entry points")
        target, draft = self.target, self.draft
        device, dtype = target.device, target.dtype
        item = {
            k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
            if isinstance(v, torch.Tensor)
            else v
            for k, v in data.items()
        }
        source = item.get("source", "unspecified")
        if item["task"] == "text":
            hidden, labels, weight_positions = draft.text_blocks(
                item["features"],
                item["answer"],
                item["prefix_length"],
                item["anchors"],
                target.llm.get_input_embeddings(),
            )
            logits = target.llm.get_output_embeddings()(hidden)
            per_token = F.cross_entropy(
                logits.float().flatten(0, 1), labels.flatten(), reduction="none"
            ).reshape_as(labels)
            weights = torch.exp(-weight_positions / self.text_loss_decay)
            loss = (per_token * weights).sum(-1).div(weights.sum()).mean()
            self.last_metrics = dict(
                task="text",
                source=source,
                ce=float(loss.detach()),
                ce_by_position=per_token.detach().mean(0).cpu().tolist(),
                text_loss_decay=self.text_loss_decay,
                supervised_tokens=labels.numel(),
                anchors=int(item["anchors"].numel()),
            )
            return dict(loss_text=loss)
        cfg = item["cfg"]
        expand = (lambda x: torch.cat((x, x))) if cfg != 1 else (lambda x: x)
        conditioning = draft.image(
            item["features"],
            expand(item["tokens"]),
            expand(item["mask"]),
            expand(item["selected"]),
            item["round_id"],
            item["rounds"],
            item["shape"],
        ).flatten(0, 1)
        latent = expand(item["labels"])
        # 同一噪声状态下，主干用上一轮特征预测当前教师的去噪输出。
        diffusion = target.mar.diffloss.train_diffusion
        time = torch.randint(diffusion.num_timesteps, (latent.shape[0],), device=device)
        endpoint_count = int(time.numel() * self.image_endpoint_fraction)
        if self.image_endpoint_fraction and not endpoint_count:
            endpoint_count = 1
        time[:endpoint_count] = diffusion.num_timesteps - 1
        noisy = diffusion.q_sample(latent, time)
        with torch.no_grad():
            desired = target.mar.diffloss.net(noisy, time, item["target_conditioning"])
        actual = draft.image_head.net(noisy, time, conditioning)
        channels = latent.shape[-1]
        kd = F.mse_loss(actual[:, :channels].float(), desired[:, :channels].float())
        variance_kd = F.mse_loss(actual[:, channels:].float(), desired[:, channels:].float())
        conditioning_kd = F.mse_loss(conditioning.float(), item["target_conditioning"].float())
        self.last_metrics = dict(
            task="image",
            source=source,
            kd=float(kd.detach()),
            variance_kd=float(variance_kd.detach()),
            conditioning_kd=float(conditioning_kd.detach()),
            endpoint_count=endpoint_count,
            image_head_mode=draft.settings.image_head_mode,
        )
        loss = kd + 0.1 * variance_kd + self.conditioning_kd_weight * conditioning_kd
        return dict(loss_image=loss)


class DraftCheckpointHook(Hook):
    priority = "VERY_LOW"

    def __init__(self, directory, metadata, interval=1000):
        self.directory, self.metadata, self.interval = Path(directory), metadata, interval

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if (runner.iter + 1) % self.interval == 0 or runner.iter + 1 == runner.max_iters:
            if runner.rank == 0:
                model = runner.model.module if hasattr(runner.model, "module") else runner.model
                save_draft(
                    self.directory / f"draft_iter_{runner.iter + 1}.pth",
                    model.draft,
                    self.metadata,
                    iteration=runner.iter + 1,
                )


def train(args):
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    launcher = "pytorch" if world > 1 else "none"
    if world > 1:
        from mmengine.dist import init_dist

        init_dist("pytorch", backend="nccl")
    torch.cuda.set_device(local)
    target, metadata = load_target(args)
    dataset = Trajectories(args.manifest, args.text_manifest, args.seed, args.iterations)
    validate_target(dataset.metadata["target"], metadata)
    # Cached labels and noise grids cannot be silently retargeted by an override.
    validate_protocol(dataset.metadata["inference_protocol"], args.inference_protocol)
    if dataset.metadata["upstream"] != provenance():
        raise ValueError("Training trajectories use a different upstream snapshot")
    draft = load_draft(
        target, settings=dict(block_size=args.block_size), target_metadata=metadata, training=True
    )
    if list(draft.settings.text_layers) != dataset.metadata["text_layers"]:
        raise ValueError("V2 requires all five teacher layers")
    model = JointModel(target, draft, args)
    # BaseModel.train_step expects the standard data preprocessor call signature.
    from mmengine.model import BaseDataPreprocessor

    model.data_preprocessor = BaseDataPreprocessor()
    updates = args.iterations // args.accumulation
    warmup = max(1, int(args.iterations * args.warmup_ratio))
    if not 0 < args.warmup_ratio < 1 or warmup >= args.iterations:
        raise ValueError("Cosine schedule requires a warmup ratio in (0,1)")
    schedulers = [
        dict(type="LinearLR", start_factor=0.01, begin=0, end=warmup, by_epoch=False),
        dict(
            type="CosineAnnealingLR",
            T_max=args.iterations - warmup,
            eta_min=args.learning_rate * 0.1,
            begin=warmup,
            end=args.iterations,
            by_epoch=False,
        ),
    ]
    runner = Runner(
        model=model,
        work_dir=str(args.output_dir),
        launcher=launcher,
        train_dataloader=dict(
            dataset=dataset,
            batch_size=1,
            num_workers=0,
            sampler=dict(type="DefaultSampler", shuffle=False),
            collate_fn=collate_one,
        ),
        train_cfg=dict(type="IterBasedTrainLoop", max_iters=args.iterations),
        optim_wrapper=dict(
            type="AmpOptimWrapper",
            dtype="bfloat16",
            loss_scale=1.0,
            accumulative_counts=args.accumulation,
            optimizer=dict(type="AdamW", lr=args.learning_rate, weight_decay=0.01),
            clip_grad=dict(max_norm=1.0),
        ),
        cfg=dict(find_unused_parameters=True),
        param_scheduler=schedulers,
        default_hooks=dict(checkpoint=None, logger=dict(type="LoggerHook", interval=1)),
        custom_hooks=[DraftCheckpointHook(args.output_dir, metadata, args.iterations)],
        log_processor=dict(type="LogProcessor", by_epoch=False),
        randomness=dict(
            seed=args.seed,
            diff_rank_seed=True,
        ),
        env_cfg=dict(dist_cfg=dict(backend="nccl")),
        log_level="INFO",
    )
    if runner.rank == 0:
        write(
            args.output_dir / "train_manifest.json",
            dict(
                iterations=args.iterations,
                accumulation=args.accumulation,
                optimizer_updates=updates,
                world_size=world,
                trajectory_manifest=str(args.manifest),
                text_trajectory_manifest=str(args.text_manifest),
                text_teacher_protocol_differences=dataset.text_teacher_protocol_differences,
                schedule=dataset.schedule,
                inference_protocol=args.inference_protocol,
                dynamic_text_anchors=True,
                text_loss_decay=args.text_loss_decay,
                conditioning_kd_weight=args.conditioning_kd_weight,
                image_endpoint_fraction=args.image_endpoint_fraction,
                text_anchors_per_step=dataset.text_anchors_per_step,
                learning_rate=args.learning_rate,
                cosine_lr=True,
                warmup_ratio=args.warmup_ratio,
                rank_seed_distinct=True,
                target=metadata,
                draft_config=draft.specification(),
                completed=False,
            ),
        )
    started = time.monotonic()
    runner.train()
    if runner.rank == 0:
        write(
            args.output_dir / "train_complete.json",
            dict(
                completed=True,
                iterations=args.iterations,
                seconds=time.monotonic() - started,
                world_size=world,
                last_metrics=model.last_metrics,
            ),
        )
