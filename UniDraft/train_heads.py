"""Fit the Gaussian head on native teachers while the shared core stays frozen."""

from collections import defaultdict
import os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .cli import parser
from .data import Trajectories
from .gaussian import GaussianHead, coefficients
from .native import digest, seed_all
from .protocol import constants, DEFAULTS, DRAFT_FORMAT, resolve_protocol, validate_target
from .runtime import load_target, load_draft, require_experiment_output, write
from .upstream import provenance


def pool(path, metadata, draft, limit):
    meta, rows = Trajectories._load(path, "train", "native_teacher")
    validate_target(meta["target"], metadata)
    if meta["upstream"] != provenance() or list(draft.settings.text_layers) != meta["text_layers"]:
        raise ValueError("Teacher source or feature layers differ")
    unique = {row["_path"]: row for row in rows if row["task"] == "image"}
    groups = defaultdict(list)
    for row in unique.values():
        file = Path(row["file"])
        source = str(file.parent / file.stem.split("_")[1])
        groups[source].append(row)
    sources = list(groups)[: limit or None]
    if len(sources) < 2:
        raise ValueError("Gaussian head needs at least two independent source groups")
    validation = set(sources[-max(1, len(sources) // 4) :])
    return [
        (row, "validation" if source in validation else "train", source)
        for source in sources
        for row in groups[source]
    ]


@torch.inference_mode()
def collect(target, draft, args, metadata):
    directory = args.output_dir / "cache"
    directory.mkdir()
    records = []
    rows = pool(args.manifest, metadata, draft, args.limit)
    for index, (row, split, source) in enumerate(rows):
        raw = torch.load(row["_path"], map_location="cpu", weights_only=False, mmap=True)
        data = {
            k: (
                v.to(target.device, dtype=target.dtype if v.is_floating_point() else v.dtype)
                if isinstance(v, torch.Tensor)
                else v
            )
            for k, v in raw.items()
        }
        if int(data["rounds"]) != args.rounds or float(data["cfg"]) != args.cfg:
            raise ValueError("Image teacher grid/CFG differs")
        expand = lambda x: torch.cat((x, x)) if data["cfg"] != 1 else x
        z = draft.image(
            data["features"],
            expand(data["tokens"]),
            expand(data["mask"]),
            expand(data["selected"]),
            data["round_id"],
            data["rounds"],
            data["shape"],
        ).flatten(0, 1)
        n = len(data["labels"])
        feature = data["cfg"] * z[:n] + (1 - data["cfg"]) * z[n:] if data["cfg"] != 1 else z
        head, c = target.mar.diffloss, data["target_conditioning"]
        diffusion = head.gen_diffusion
        generator = torch.Generator(device=target.device).manual_seed(args.seed + index * 100003)
        x = torch.randn(
            n, head.in_channels, device=target.device, dtype=target.dtype, generator=generator
        ).float()
        states, means, stds = [], [], []
        for step in reversed(range(diffusion.num_timesteps)):
            t = torch.full((n,), step, device=target.device, dtype=torch.long)
            paired = data["cfg"] != 1
            model = head.net.forward_with_cfg if paired else head.net.forward
            p = diffusion.p_mean_variance(
                model,
                torch.cat((x, x)) if paired else x,
                torch.cat((t, t)) if paired else t,
                clip_denoised=False,
                model_kwargs=dict(c=c, cfg_scale=data["cfg"]) if paired else dict(c=c),
            )
            m, s = p["mean"][:n], p["variance"][:n].sqrt()
            states.append(x)
            means.append(m)
            stds.append(s)
            x = m + s * torch.randn(x.shape, device=target.device, generator=generator) * (step > 0)
        cached = {
            k: torch.stack(v, 1).flip(1).cpu()
            for k, v in [("x", states), ("mean", means), ("std", stds)]
        }
        cached.update(feature=feature.float().cpu(), labels=data["labels"].float().cpu())
        path = directory / f"image_{index:06d}.pt"
        torch.save(cached, path)
        records.append(dict(task="image", path=str(path), split=split, source=source))
        if (index + 1) % 32 == 0:
            print("cached image", index + 1, len(rows), flush=True)
    write(
        directory / "manifest.json",
        dict(
            records=records,
            target=metadata,
            source_checkpoint_sha256=digest(args.draft_checkpoint),
            image_manifest_sha256=digest(args.manifest),
            scope="Fixed native-kernel buffers; source-group holdout; shared core frozen.",
        ),
    )
    return records


def copy_bound(pm, ps, qm, qs):
    total = ps.square() + qs.square()
    log_bc2 = ps.log() + qs.log() - total.log() + 0.6931471805599453
    overlap = lambda value: (
        1 - (-torch.expm1(value.clamp_max(0))).clamp_min(1e-12).sqrt()
    ).clamp_min(0)
    product = overlap(log_bc2 - (pm - qm).square() / (2 * total)).prod(-1)
    variance = overlap(log_bc2).prod(-1)
    distance = (((pm - qm) / qs).square().sum(-1).clamp_min(1e-12)).sqrt()
    mean = torch.erfc(distance / 2.8284271247461903)
    return torch.maximum(product, (mean + variance - 1).clamp_min(0))


def fit_image(target, records, args):
    data = {}
    for split in ["train", "validation"]:
        rows = [
            torch.load(r["path"], map_location="cpu", weights_only=False)
            for r in records
            if r["task"] == "image" and r["split"] == split
        ]
        if not rows:
            raise ValueError("Image head needs both training and validation sources")
        data[split] = {k: torch.cat([r[k] for r in rows]).to(target.device) for k in rows[0]}
    x, y = data["train"]["feature"], data["train"]["labels"]
    center, scale, bias = x.mean(0), x.std(0).clamp_min(0.05), y.mean(0)
    xx = (x - center) / scale
    covariance = xx.T.double() @ xx.double() / len(x)
    cross = (y - bias).T.double() @ xx.double() / len(x)
    ridge = 0.1 * covariance.trace() / len(covariance)
    chol = torch.linalg.cholesky(
        covariance + ridge * torch.eye(len(covariance), device=x.device, dtype=torch.float64)
    )
    weight = torch.cholesky_solve(cross.T, chol).T.float()
    base = (y - (F.linear(xx, weight) + bias)).square().mean(0).clamp_min(0.001)
    for part in data.values():
        part["feature"] = (part["feature"] - center) / scale
    diffusion = target.mar.diffloss.gen_diffusion
    beta, bars, previous = [
        torch.as_tensor(v, device=x.device, dtype=torch.float32)
        for v in [diffusion.betas, diffusion.alphas_cumprod, diffusion.alphas_cumprod_prev]
    ]
    if len(beta) < 10:
        raise ValueError("Head training requires at least 10 DDPM steps")

    def loss_values(model, part, indices, anchor, future):
        v = (
            base
            * (
                model[None].expand(len(indices), -1)
                if isinstance(model, nn.Parameter)
                else model(part["feature"][indices])
            )
            .clamp(-6, 6)
            .exp()
        )
        x0, m0, s0 = [part[k][indices, anchor] for k in ["x", "mean", "std"]]
        a0, _, q0 = coefficients(beta, bars, previous, anchor, torch.zeros_like(v), v)
        rho = previous[anchor, None].sqrt() - a0 * bars[anchor, None].sqrt()
        mean = (m0 - a0 * x0) / rho
        a, b, std = coefficients(beta, bars, previous, future, mean, v)
        return 1 - copy_bound(
            part["mean"][indices, future],
            part["std"][indices, future],
            a * part["x"][indices, future] + b,
            std * s0 / q0,
        )

    generator = torch.Generator(device=x.device).manual_seed(args.seed + 19)
    vi = torch.arange(len(data["validation"]["x"]), device=x.device).repeat_interleave(8)
    vs = torch.randint(9, len(beta), vi.shape, device=x.device, generator=generator)
    vt = vs - torch.randint(1, 9, vi.shape, device=x.device, generator=generator)

    @torch.no_grad()
    def evaluate(model):
        return sum(
            float(
                loss_values(
                    model, data["validation"], vi[i : i + 4096], vs[i : i + 4096], vt[i : i + 4096]
                ).sum()
            )
            for i in range(0, len(vi), 4096)
        ) / len(vi)

    global_delta, best_shared, history = None, None, []
    for shared in [False, True]:
        model = (
            nn.Linear(x.shape[1], y.shape[1], device=x.device)
            if shared
            else nn.Parameter(torch.zeros(y.shape[1], device=x.device))
        )
        if shared:
            nn.init.zeros_(model.weight)
            model.bias.data.copy_(global_delta.clamp(-5.99, 5.99))
        parameters = list(model.parameters()) if shared else [model]
        optimizer = torch.optim.AdamW(parameters, lr=0.0008 if shared else 0.02, weight_decay=0.0)
        best, best_state = float("inf"), None
        rng = torch.Generator(device=x.device).manual_seed(args.seed + 11)
        for step in range(args.iterations + 1):
            if step % 100 == 0 or step == args.iterations:
                value = evaluate(model)
                if value < best:
                    best = value
                    best_state = (
                        {k: v.detach().clone() for k, v in model.state_dict().items()}
                        if shared
                        else model.detach().clone()
                    )
                history.append(
                    dict(task="image", shared=shared, step=step, validation_copy_loss=value)
                )
            if step == args.iterations:
                break
            ii = torch.randint(len(x), (2048,), device=x.device, generator=rng)
            ss = torch.randint(9, len(beta), ii.shape, device=x.device, generator=rng)
            tt = ss - torch.randint(1, 9, ii.shape, device=x.device, generator=rng)
            loss = loss_values(model, data["train"], ii, ss, tt).mean()
            if shared:
                loss = loss + 0.0001 * model.weight.square().sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if shared:
            best_shared = best_state
        else:
            global_delta = best_state
    head = GaussianHead(x.shape[1], y.shape[1]).to(x.device)
    head.load_state_dict(
        dict(
            **{
                "mean.weight": weight,
                "mean.bias": bias,
                "log_variance.weight": best_shared["weight"],
                "log_variance.bias": best_shared["bias"],
            },
            center=torch.stack((center, center)),
            scale=torch.stack((scale, scale)),
            base_variance=base,
        )
    )
    return head, history


def main():
    args = parser("train").parse_args()
    if not args.draft_checkpoint or not args.manifest or not args.output_dir or args.iterations < 1:
        raise ValueError(
            "Head fitting requires a base draft, teacher manifest, fresh output directory and positive iterations"
        )
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Frozen-core head fitting uses one GPU; launch without torchrun")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    seed_all(args.seed if args.seed is not None else 42, torch)
    source = torch.load(args.draft_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    resolve_protocol(args, source)
    require_experiment_output(args.output_dir)
    target, metadata = load_target(args)
    draft = load_draft(target, args.draft_checkpoint, target_metadata=metadata)
    draft.requires_grad_(False)
    records = collect(target, draft, args, metadata)
    draft.gaussian, image_history = fit_image(target, records, args)
    draft.settings.gaussian_head = True
    profile = dict(constants("gaussian"), **{k: args.inference_protocol[k] for k in DEFAULTS})
    profile.update(
        image_mode="gaussian",
        future_rounds=8,
        warmup_rounds=16,
        fixed_tokens=1024,
        cuda_graphs=False,
        seed=42,
    )
    metadata = dict(metadata, inference_protocol=profile)
    # Preserve the frozen source core's full stored precision; fit heads only.
    state = {
        k: v for k, v in source["draft"].items() if not k.startswith(("gaussian.", "text_head."))
    }
    state.update(
        {"gaussian." + k: v.detach().cpu() for k, v in draft.gaussian.state_dict().items()}
    )
    torch.save(
        dict(
            format=DRAFT_FORMAT,
            draft_config=draft.specification(),
            draft=state,
            target=metadata,
            inference_protocol=profile,
            upstream=provenance(),
            implementation="UniDraft/shared-verified-kernels-v3",
            source_checkpoint_sha256=digest(args.draft_checkpoint),
        ),
        args.output_dir / "draft.pth",
    )
    write(
        args.output_dir / "training.json",
        dict(
            completed=True,
            frozen_core=True,
            image_history=image_history,
            scope="Source-group heldout training diagnostics; task accuracy and latency require separate evaluation.",
        ),
    )


if __name__ == "__main__":
    main()
