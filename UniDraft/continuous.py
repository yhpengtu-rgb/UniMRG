"""CSpD explicit-noise sampler and log-space adapter for its biased ratio."""
from dataclasses import dataclass
import torch

from .upstream import p_sample_with_noise

@dataclass
class Distribution:
    sample: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    trajectory_log_std: torch.Tensor


class NoiseBank:
    def __init__(self, batch, positions, steps, channels, device, dtype, seed):
        generator = torch.Generator(device=device).manual_seed(seed)
        self.initial = torch.randn(batch, positions, channels, generator=generator, device=device, dtype=dtype)
        # Native p_sample uses randn_like(x): the initial state has model dtype,
        # then FP32 diffusion coefficients promote subsequent states to FP32.
        # Store promoted values, retaining the first step's native quantization.
        promoted = torch.promote_types(dtype, torch.float32)
        self.transitions = torch.empty(steps, batch, positions, channels, device=device, dtype=promoted)
        self.transitions[-1] = torch.randn(batch, positions, channels, generator=generator, device=device, dtype=dtype)
        if steps > 1:
            self.transitions[:-1] = torch.randn(steps-1, batch, positions, channels,
                                               generator=generator, device=device, dtype=promoted)

    def select(self, selected, cfg):
        # selected is real-image batch only. CFG copies use identical indexed noise.
        initial = self.initial[selected]
        transitions = self.transitions[:, selected]
        if cfg != 1:
            initial = torch.cat((initial, initial))
            transitions = torch.cat((transitions, transitions), 1)
        return initial, transitions


@torch.no_grad()
def sample_distribution(head, conditioning, initial, transitions, cfg=3., temperature=1.):
    if getattr(head, 'use_ddim', False):
        raise ValueError('CSpD adapter requires DDPM; DDIM eta=0 has no Gaussian ratio contract')
    if temperature != 1.:
        raise ValueError('Initial CSpD trajectory-score contract fixes temperature=1')
    sampler = head.gen_diffusion
    if transitions.shape != (sampler.num_timesteps, *initial.shape):
        raise ValueError('Diffusion noise shape/time grid mismatch')
    model = head.net.forward_with_cfg if cfg != 1 else head.net.forward
    kwargs = dict(c=conditioning, **({'cfg_scale': cfg} if cfg != 1 else {}))
    image, log_std, last = initial, 0., None
    # The official progressive loop hardcodes .cuda(). Only device placement and
    # manager storage are adapted; each actual step calls the original function.
    for step in reversed(range(sampler.num_timesteps)):
        time = torch.full((image.shape[0],), step, device=image.device, dtype=torch.long)
        last = p_sample_with_noise(sampler, model, image, time, transitions[step].to(image.dtype),
            clip_denoised=False, model_kwargs=kwargs, temperature=temperature)
        if step:
            log_std = log_std + last['log_variance'].float()
        image = last['sample']
    real = image.shape[0] // 2 if cfg != 1 else image.shape[0]
    return Distribution(image[:real], last['means'][:real], last['vars'][:real],
                        torch.as_tensor(log_std, device=image.device).expand_as(image)[:real])


def proxy_log_ratio(proposal, target, inner_temperature=42.):
    """Algebraically identical to official judge_accept; not final latent p/q.

    CSpD's field named ``variance`` actually contains a standard deviation,
    and ``log_var`` accumulates log-standard-deviations for steps > 0.
    """
    if inner_temperature <= 0:
        raise ValueError('inner_temperature must be positive')
    x, qm, pm = proposal.sample.float(), proposal.mean.float(), target.mean.float()
    qs, ps = proposal.std.float(), target.std.float()
    if not (torch.isfinite(qs).all() and torch.isfinite(ps).all() and (qs > 0).all() and (ps > 0).all()):
        raise ValueError('Non-positive or non-finite CSpD scale')
    result = (target.trajectory_log_std.float() - proposal.trajectory_log_std.float()).sum(-1)
    result = result + qs.log().sum(-1) - ps.log().sum(-1)
    result = result + .5 * (((x-qm)/qs/inner_temperature)**2).sum(-1)
    result = result - .5 * (((x-pm)/ps/inner_temperature)**2).sum(-1)
    if not torch.isfinite(result).all():
        raise ValueError('Non-finite CSpD proxy score')
    return result
