"""batched per-image degradation: gaussian blur, saturation, contrast.

one scalar level p per image. p = 0 is the most degraded ("newborn"),
p = 1 is clean ("adult"). all three factors move together with p. this is
a simple abstraction, not the fitted acuity/contrast/colour curves of lu et al.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DegradeCfg:
    sigma_max: float = 2.0  # blur sigma in pixels at p = 0 (images are 32 px)
    contrast_min: float = 0.2  # contrast scale at p = 0
    saturation_min: float = 0.0  # saturation at p = 0 (0 = grayscale)


def params_from_level(p: torch.Tensor, cfg: DegradeCfg = DegradeCfg()):
    p = p.clamp(0.0, 1.0)
    sigma = cfg.sigma_max * (1.0 - p)
    contrast = 1.0 - (1.0 - cfg.contrast_min) * (1.0 - p)
    saturation = 1.0 - (1.0 - cfg.saturation_min) * (1.0 - p)
    return sigma, contrast, saturation


def _gauss_kernels(sigma: torch.Tensor, radius: int) -> torch.Tensor:
    x = torch.arange(-radius, radius + 1, device=sigma.device, dtype=torch.float32)
    s = sigma.clamp_min(1e-3)[:, None]
    k = torch.exp(-0.5 * (x[None, :] / s) ** 2)
    k = k / k.sum(dim=1, keepdim=True)
    # sigma ~ 0 gives a delta, which the clamp above already approximates
    return k


def blur(x: torch.Tensor, sigma: torch.Tensor, radius: int | None = None) -> torch.Tensor:
    """separable gaussian blur with a different sigma per image. x: (b, c, h, w)."""
    b, c, h, w = x.shape
    if radius is None:
        radius = max(1, int(torch.ceil(sigma.max() * 3).item()))
    radius = min(radius, h // 2 - 1, w // 2 - 1)
    k = _gauss_kernels(sigma, radius)  # (b, 2r+1)
    k = k.repeat_interleave(c, dim=0)  # (b*c, 2r+1)
    y = x.reshape(1, b * c, h, w)
    y = F.pad(y, (radius, radius, 0, 0), mode="reflect")
    y = F.conv2d(y, k[:, None, None, :], groups=b * c)
    y = F.pad(y, (0, 0, radius, radius), mode="reflect")
    y = F.conv2d(y, k[:, None, :, None], groups=b * c)
    return y.reshape(b, c, h, w)


def gray(x: torch.Tensor) -> torch.Tensor:
    w = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype)
    return (x * w[None, :, None, None]).sum(dim=1, keepdim=True)


def saturate(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    g = gray(x)
    s = s[:, None, None, None]
    return g + s * (x - g)


def contrast(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    m = gray(x).mean(dim=(1, 2, 3), keepdim=True)
    c = c[:, None, None, None]
    return (m + c * (x - m)).clamp(0.0, 1.0)


def degrade(x: torch.Tensor, p: torch.Tensor, cfg: DegradeCfg = DegradeCfg()) -> torch.Tensor:
    """x in [0, 1], shape (b, 3, h, w); p shape (b,). images with p >= 1 are untouched."""
    sigma, c, s = params_from_level(p, cfg)
    y = x
    if bool((sigma > 0.05).any()):
        y = blur(y, sigma)
        # keep exactly clean images exactly clean
        keep = (sigma <= 0.05)[:, None, None, None]
        y = torch.where(keep, x, y)
    y = saturate(y, s)
    y = contrast(y, c)
    return y
