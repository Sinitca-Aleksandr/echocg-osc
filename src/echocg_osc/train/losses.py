"""VAE losses, all computed in float32 even under bf16 autocast.

* ``masked_l1``      -- mean absolute error over the sector pixels.
* ``masked_ssim``    -- 1 - mean of the SSIM map (11x11 Gaussian window, sigma 1.5, constants for
                        [0, 1]) over the sector eroded by the window radius, so that no SSIM
                        pixel averages pixels outside the sector.
* ``kl_gaussian``    -- KL(q || N(0, I)), summed over the latent dimensions, averaged over
                        the batch.
* ``vae_loss``       -- ``l1 + eta * ssim + beta_t * kl`` with ``beta_t`` warmed up linearly.
"""

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

SSIM_C1 = 0.01**2
SSIM_C2 = 0.03**2
SSIM_SIGMA = 1.5
ACTIVE_DIM_NATS = 0.01


def no_autocast(device_type: str):
    """Context disabling autocast on *device_type* (losses are computed in fp32)."""
    return torch.autocast(device_type=device_type, enabled=False)


def gaussian_kernel(window: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window, dtype=torch.float64, device=device) - window // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).to(torch.float32)[None, None]


def _as_4d(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 3:
        return t[:, None]
    if t.dim() == 4:
        return t
    raise ValueError(f"expected [N, H, W] or [N, 1, H, W], got {tuple(t.shape)}")


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum()
    if denom == 0:
        return values.sum() * 0.0
    return (values * mask).sum() / denom


def masked_l1(x: torch.Tensor, xhat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``sum(mask * |x - xhat|) / sum(mask)``; 0 when the mask is empty."""
    x, xhat = _as_4d(x).float(), _as_4d(xhat).float()
    return _masked_mean((x - xhat).abs(), _as_4d(mask).float())


def ssim_map(
    x: torch.Tensor, xhat: torch.Tensor, window: int = 11, sigma: float = SSIM_SIGMA
) -> torch.Tensor:
    """Per-pixel SSIM between ``[N,1,H,W]`` (or ``[N,H,W]``) images in [0, 1]; same shape."""
    x, xhat = _as_4d(x).float(), _as_4d(xhat).float()
    kernel = gaussian_kernel(window, sigma, x.device)
    pad = window // 2

    def blur(t: torch.Tensor) -> torch.Tensor:
        return F.conv2d(t, kernel, padding=pad)

    mu_x, mu_y = blur(x), blur(xhat)
    var_x = blur(x * x) - mu_x * mu_x
    var_y = blur(xhat * xhat) - mu_y * mu_y
    cov = blur(x * xhat) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * cov + SSIM_C2)
    den = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) * (var_x + var_y + SSIM_C2)
    return num / den.clamp_min(1e-8)


def masked_ssim(
    x: torch.Tensor,
    xhat: torch.Tensor,
    mask_eroded: torch.Tensor,
    window: int = 11,
    sigma: float = SSIM_SIGMA,
) -> torch.Tensor:
    """``1 - mean SSIM`` over the eroded mask; 0 when the mask is empty."""
    with no_autocast(x.device.type):
        smap = ssim_map(x, xhat, window, sigma)
    return 1.0 - _masked_mean(smap, _as_4d(mask_eroded).float())


def kl_per_dimension(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q || N(0, I)) per latent dimension, averaged over the batch: ``[D]``."""
    mu, logvar = mu.float(), logvar.float()
    return 0.5 * (mu * mu + torch.exp(logvar) - 1.0 - logvar).mean(dim=0)


def kl_gaussian(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL summed over the latent dimensions and averaged over the batch (nats per sample)."""
    return kl_per_dimension(mu, logvar).sum()


def active_dimensions(
    mu: torch.Tensor, logvar: torch.Tensor, threshold: float = ACTIVE_DIM_NATS
) -> int:
    """Number of latent dimensions carrying more than *threshold* nats (collapse diagnostic)."""
    return int((kl_per_dimension(mu, logvar) > threshold).sum())


def beta_at(epoch_frac: float, beta: float, warmup_epochs: float) -> float:
    """Linear warm-up: 0 at the start, ``beta`` once ``epoch_frac >= warmup_epochs``."""
    if warmup_epochs <= 0:
        return float(beta)
    return float(beta) * min(1.0, max(0.0, epoch_frac / warmup_epochs))


@dataclass
class LossBreakdown:
    l1: float
    ssim: float
    kl: float
    rec: float
    total: float
    beta: float
    mask_empty: bool = False

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "l1": self.l1,
            "ssim": self.ssim,
            "kl": self.kl,
            "rec": self.rec,
            "total": self.total,
            "beta": self.beta,
            "mask_empty": self.mask_empty,
        }


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mask_eroded: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    beta: float,
    eta: float = 1.0,
    ssim_window: int = 11,
    sigma: float = SSIM_SIGMA,
) -> tuple[LossBreakdown, torch.Tensor]:
    """Return the breakdown and the differentiable total ``l1 + eta * ssim + beta * kl`` (fp32)."""
    if not math.isfinite(beta):
        raise ValueError(f"beta must be finite, got {beta}")
    with no_autocast(recon.device.type):
        mask4 = _as_4d(mask)
        empty = bool((mask4.sum() == 0).all())
        l1 = masked_l1(target, recon, mask4)
        ssim = masked_ssim(target, recon, mask_eroded, ssim_window, sigma)
        if empty:
            l1, ssim = l1.detach() * 0.0, ssim * 0.0
            logger.warning("empty sector mask in batch: reconstruction terms set to 0")
        kl = kl_gaussian(mu, logvar)
        rec = l1 + eta * ssim
        total = rec + beta * kl
    breakdown = LossBreakdown(
        float(l1.detach()),
        float(ssim.detach()),
        float(kl.detach()),
        float(rec.detach()),
        float(total.detach()),
        float(beta),
        empty,
    )
    return breakdown, total
