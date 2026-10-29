"""Training-only channel augmentation preserving physical noise and scale."""
import math

import torch


def augment_observations(dmrs, srs, target, generator, *, max_noise_db=0., phase=False):
    """Return fresh FP32 V3 tensors; Doppler and trajectory are never relabeled.

    Add independent circular complex Gaussian noise to measured DMRS/SRS.
    Draw a per-sample degradation uniformly in [0,max_noise_db] dB, increasing
    total complex variance by (10**(delta/10)-1)*stored_variance. Existing
    noise cannot be removed. Recompute shared input-only RMS and power, then
    rescale target by that same RMS. Phase rotation uses one angle/sample
    shared by all observations and truth. No target enters input features.
    """
    if not math.isfinite(max_noise_db) or max_noise_db < 0:
        raise ValueError("Noise degradation bound must be finite and nonnegative.")
    d, s, y = dmrs.clone(), srs.clone(), target.clone()
    b = d.shape[0]
    if max_noise_db:
        factor = 10 ** (torch.rand((b, 1, 1), device=d.device, generator=generator) * max_noise_db / 10) - 1
        extra_d = d[:, :, 2] * factor[..., None]
        extra_s = s[:, :, 3] * factor
        d[:, :, :2] += torch.randn(d[:, :, :2].shape, device=d.device, generator=generator) * (extra_d[:, :, None] / 2).sqrt()
        s[:, :, :2] += torch.randn(s[:, :, :2].shape, device=d.device, generator=generator) * (extra_s[:, :, None] / 2).sqrt() * s[:, :, 2:3]
        d[:, :, 2] += extra_d
        s[:, :, 3] += extra_s
        rms = d[:, :, :2].square().sum(2).mean((2, 3)).clamp_min(1e-8).sqrt()
        d[:, :, :2] /= rms[:, :, None, None, None]
        d[:, :, 2] /= rms[:, :, None, None].square()
        d[:, :, 3] = (d[:, :, :2].square().sum(2).mean(-1) - d[:, :, 2].mean(-1)).clamp_min(0)[..., None]
        s[:, :, :2] /= rms[:, :, None, None]
        s[:, :, 3] /= rms[:, :, None].square()
        mask = s[:, :, 2]
        power = ((s[:, :, :2].square().sum(2) - s[:, :, 3]) * mask).sum(-1) / mask.sum(-1).clamp_min(1)
        s[:, :, 4] = power.clamp_min(0)[..., None] * mask
        y /= rms[:, :, None, None, None]
    if phase:
        angle = torch.rand((b, 1), device=d.device, generator=generator) * (2 * math.pi)
        for value in (d[:, :, :2], s[:, :, :2], y):
            shape = (b, 1) + (1,) * (value.ndim - 3)
            cosine, sine = angle.cos().reshape(shape), angle.sin().reshape(shape)
            real, imag = value[:, :, 0].clone(), value[:, :, 1].clone()
            value[:, :, 0], value[:, :, 1] = real * cosine - imag * sine, real * sine + imag * cosine
    return d, s, y
