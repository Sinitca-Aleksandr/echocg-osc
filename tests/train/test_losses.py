import math

import numpy as np
import pytest
import torch
from scipy.ndimage import binary_erosion

from echocg_osc.train import losses as L
from echocg_osc.train.batch import erode_mask


def _reference_ssim(a: np.ndarray, b: np.ndarray, win: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Independent implementation: reflect-padded Gaussian blur on float64 arrays."""
    import torch.nn.functional as F

    r = win // 2
    coords = np.arange(win) - r
    g = np.exp(-(coords**2) / (2 * sigma**2))
    g /= g.sum()
    kernel = torch.from_numpy(np.outer(g, g).astype(np.float32))[None, None]

    def blur(t):
        p = np.pad(t, r, mode="reflect").astype(np.float32)
        return F.conv2d(torch.from_numpy(p[None, None]), kernel)[0, 0].numpy().astype(np.float64)

    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = 0.01**2, 0.03**2
    mx, my = blur(a), blur(b)
    vx, vy, cov = blur(a * a) - mx * mx, blur(b * b) - my * my, blur(a * b) - mx * my
    return ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def test_ssim_is_one_for_identical_images_and_matches_a_reference():
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(3, 1, 40, 48, generator=generator)
    assert (L.ssim_map(x, x) - 1).abs().max() < 1e-5
    y = (x + 0.05 * torch.randn(x.shape, generator=generator)).clamp(0, 1)
    mine = L.ssim_map(x, y)[0, 0].numpy().astype(np.float64)
    ref = _reference_ssim(x[0, 0].numpy(), y[0, 0].numpy())
    interior = (slice(8, 32), slice(8, 40))
    assert np.abs(mine[interior] - ref[interior]).max() < 1e-5
    assert L.masked_ssim(x, x, torch.ones(3, 40, 48, dtype=torch.bool)).item() == pytest.approx(
        0.0, abs=1e-5
    )


def test_masked_ssim_ignores_distortion_outside_the_mask():
    generator = torch.Generator().manual_seed(1)
    x = torch.rand(3, 1, 40, 48, generator=generator)
    y = (x + 0.05 * torch.randn(x.shape, generator=generator)).clamp(0, 1)
    mask = torch.zeros(3, 40, 48, dtype=torch.bool)
    mask[:, 6:-6, 6:-6] = True
    eroded = torch.from_numpy(np.stack([binary_erosion(m, iterations=5) for m in mask.numpy()]))
    y2 = y.clone()
    y2[:, :, :6, :] = 1.0  # outside the (un-eroded) mask
    a = L.masked_ssim(x, y, eroded)
    b = L.masked_ssim(x, y2, eroded)
    assert torch.allclose(a, b, atol=1e-6)
    assert a.item() > 0.0  # the distortion inside the mask is still measured


def test_kl_matches_a_monte_carlo_estimate():
    generator = torch.Generator().manual_seed(2)
    mu = torch.randn(16, 8, generator=generator)
    logvar = 0.5 * torch.randn(16, 8, generator=generator)
    closed = L.kl_gaussian(mu, logvar).item()
    samples = 40000
    z = mu[:, None] + torch.exp(0.5 * logvar)[:, None] * torch.randn(
        16, samples, 8, generator=generator
    )
    diff = z - mu[:, None]
    log_q = -0.5 * (diff**2 / torch.exp(logvar)[:, None]).sum(-1) - 0.5 * (
        logvar.sum(-1)[:, None] + 8 * math.log(2 * math.pi)
    )
    log_p = -0.5 * (z**2).sum(-1) - 0.5 * 8 * math.log(2 * math.pi)
    estimate = (log_q - log_p).mean().item()
    assert closed == pytest.approx(estimate, abs=1e-2)
    assert L.kl_gaussian(mu, logvar).item() == pytest.approx(
        L.kl_per_dimension(mu, logvar).sum().item()
    )
    assert L.kl_per_dimension(mu, logvar).shape == (8,)
    assert L.kl_gaussian(torch.zeros(4, 3), torch.zeros(4, 3)).item() == 0.0


def test_masked_l1_ignores_errors_outside_the_mask_and_handles_empty_masks():
    generator = torch.Generator().manual_seed(3)
    x = torch.rand(3, 1, 8, 8, generator=generator)
    recon = (x + 0.1 * torch.rand(x.shape, generator=generator)).clamp(0, 1)
    mask = torch.zeros(3, 1, 8, 8, dtype=torch.bool)
    mask[:, :, 4:, 4:] = True
    corrupted = recon.clone()
    corrupted[:, :, :2, :] = 1.0
    inside = (x - recon).abs()[mask]
    assert L.masked_l1(x, recon, mask).item() == pytest.approx(inside.mean().item())
    assert torch.allclose(L.masked_l1(x, corrupted, mask), L.masked_l1(x, recon, mask))
    empty = torch.zeros_like(mask)
    assert L.masked_l1(x, recon, empty).item() == 0.0


def _model_output(n_frames: int = 6, size: int = 24, latent: int = 4):
    generator = torch.Generator().manual_seed(4)
    target = torch.rand(n_frames, 1, size, size, generator=generator)
    recon = (target + 0.05 * torch.randn(target.shape, generator=generator)).clamp(0, 1)
    mask = torch.rand(n_frames, size, size, generator=generator) > 0.3
    mu = torch.randn(n_frames, latent, generator=generator)
    logvar = 0.3 * torch.randn(n_frames, latent, generator=generator)
    return target, recon, mask, mu, logvar


def test_vae_loss_is_the_weighted_sum_of_its_terms():
    target, recon, mask, mu, logvar = _model_output()
    mask_eroded = erode_mask(mask, 11)
    breakdown, total = L.vae_loss(
        recon, target, mask, mask_eroded, mu, logvar, beta=1e-2, eta=0.5, ssim_window=11
    )
    assert total.item() == pytest.approx(breakdown.l1 + 0.5 * breakdown.ssim + 1e-2 * breakdown.kl)
    assert breakdown.rec == pytest.approx(breakdown.l1 + 0.5 * breakdown.ssim)
    assert breakdown.total == pytest.approx(total.item()) and not breakdown.mask_empty
    assert set(breakdown.as_dict()) == {"l1", "ssim", "kl", "rec", "total", "beta", "mask_empty"}


def test_vae_loss_is_identical_under_autocast_and_handles_empty_masks():
    target, recon, mask, mu, logvar = _model_output()
    mask_eroded = erode_mask(mask, 11)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_autocast, _ = L.vae_loss(recon, target, mask, mask_eroded, mu, logvar, beta=1e-3)
    plain, _ = L.vae_loss(recon, target, mask, mask_eroded, mu, logvar, beta=1e-3)
    assert under_autocast == plain
    empty = torch.zeros_like(mask)
    empty_breakdown, total = L.vae_loss(recon, target, empty, empty, mu, logvar, beta=1e-3)
    assert empty_breakdown.mask_empty and empty_breakdown.l1 == empty_breakdown.ssim == 0.0
    assert total.item() == pytest.approx(1e-3 * empty_breakdown.kl)
    with pytest.raises(ValueError, match="finite"):
        L.vae_loss(recon, target, mask, mask_eroded, mu, logvar, beta=math.nan)


def test_beta_schedule_and_active_dimensions():
    assert L.beta_at(0.0, 1e-3, 5) == 0.0
    assert L.beta_at(2.5, 1e-3, 5) == pytest.approx(5e-4)
    assert L.beta_at(9.0, 1e-3, 5) == 1e-3
    assert L.beta_at(0.0, 1e-3, 0) == 1e-3  # no warm-up
    generator = torch.Generator().manual_seed(5)
    assert L.active_dimensions(torch.randn(64, 8, generator=generator), torch.zeros(64, 8)) == 8
    assert L.active_dimensions(torch.zeros(64, 8), torch.zeros(64, 8)) == 0  # collapsed posterior


def test_gradient_flows_through_the_total():
    target, recon, mask, mu, logvar = _model_output()
    recon.requires_grad_(True)
    mu.requires_grad_(True)
    mask_eroded = erode_mask(mask, 11)
    _, total = L.vae_loss(recon, target, mask, mask_eroded, mu, logvar, beta=1e-3)
    total.backward()
    assert recon.grad is not None and mu.grad is not None and torch.isfinite(recon.grad).all()
