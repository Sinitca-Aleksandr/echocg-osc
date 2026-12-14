"""The progressive GAN around the frame encoder: generator, discriminator, losses, schedule.

Architecture (RDCGAN coupling, Progressive Growing of GANs growth). ``resolutions`` runs from
the coarsest (level 0) to the frame size; ``widths[i]`` is the channel count at resolution
``i``.

- **Generator** ``G(z, level, alpha) -> [N, 1, r, r] in [0, 1]``: stem ``Linear(D ->
  r0*r0*w0) -> BN -> ReLU``; one block per level (``Upsample x2, Conv3x3, BN, ReLU,
  Conv3x3, BN, ReLU``); one ``to_rgb`` head per level (``Conv3x3 -> 1`` + sigmoid). In a
  fade-in (``alpha < 1``) the output is ``(1 - alpha) * upsampled previous head +
  alpha * new head`` (nearest by default, bilinear with ``upsample_previous``) -- both
  branches are computed from the first step, so the BatchNorm of the new block warms up.
- **Discriminator** ``D(x, level, alpha) -> logits [N]``: one ``from_rgb`` stem per level
  (``Conv3x3``); blocks ``Conv3x3 stride 2 -> BN -> LeakyReLU(0.2)`` down to ``r0``; a linear
  head. The fade-in skips the new block through ``avg_pool2d(x, 2)`` into the previous stem.
- ``set_level(level)`` freezes everything above *level*, so the optimizers never touch a block
  that the forward pass does not use.

One optimizer step counts one discriminator step (real frames against ``G(z)``) and
``enc_gen_rounds`` encoder / generator rounds; ``z`` comes one per frame from a generator of
its own. The adversarial loss is BCE with logits or the hinge loss (:func:`generator_term`,
:func:`discriminator_loss`).

The cardiac-cycle loss (:func:`cycle_loss`) is written against nine embeddings ``h_j``: the
centre ``c`` is the mean of the first eight, ``u_j = h_j - c``, and ``V`` is the orthonormal
basis of the best plane through the *detached* ``u_j`` (their two right singular vectors).
With ``p_j = V^T u_j`` and ``q_j = u_j - V V^T u_j``, all terms relative to the mean radius
``r_hat = max(mean_j ||p_j||, 1e-8)`` (a constant):

- ``L_plane = sum_j ||q_j||^2 / r_hat^2``
- ``L_radius = sum_j (||p_j|| / r_hat - 1)^2``
- ``L_close = ||h_8 - h_0||^2 / r_hat^2``
- ``L_angle = min over sigma in {+1, -1} of sum_j (sigma * delta_j - delta*_j)^2`` with the
  phase gaps ``delta_j = wrap(theta_{j+1} - theta_j)`` and the targets ``delta*_j``

Sums run over frames, the mean over the clips of the batch. The minimum over ``sigma`` is
taken by ``sigma = sign(sum_j delta_j delta*_j)``, so a cycle is free to run either way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from echocg_osc.cine import CYCLE_FRAMES, CYCLE_INTERVALS

#: Frames whose mean is the centre of a cycle: the closing frame repeats the first phase.
CYCLE_CENTROID_FRAMES = 8

#: Floor of the mean radius: keeps the relative terms finite for a collapsed cycle.
RADIUS_EPS = 1e-8

INIT_STD = 0.02
LEAKY_SLOPE = 0.2

#: The adversarial loss: ``bce`` with logits, or the ``hinge`` loss.
LossMode = Literal["bce", "hinge"]

_use_eigh = False  # set once torch.linalg.svd refused a batch: the eigen path stays on


# ----- networks --------------------------------------------------------------------------------
def _generator_block(width_in: int, width_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(width_in, width_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(width_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(width_out, width_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(width_out),
        nn.ReLU(inplace=True),
    )


def _discriminator_block(width_in: int, width_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(width_in, width_out, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(width_out),
        nn.LeakyReLU(LEAKY_SLOPE, inplace=True),
    )


def _check_levels(resolutions, widths) -> None:
    if len(resolutions) != len(widths) or len(resolutions) < 2:
        raise ValueError("resolutions and widths must share one length of at least 2")


def _level_in_range(module: nn.Module, level: int) -> int:
    level = int(level)
    if not 0 <= level < module.n_levels:
        raise ValueError(f"level must be in 0..{module.n_levels - 1}, got {level}")
    return level


def _set_trainable(module: nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(trainable)


class Generator(nn.Module):
    """``z [N, D] -> frame [N, 1, r, r] in [0, 1]`` at ``resolutions[level]``."""

    def __init__(
        self, resolutions, widths, latent_dim: int, upsample_previous: str = "nearest"
    ) -> None:
        super().__init__()
        _check_levels(resolutions, widths)
        if upsample_previous not in ("nearest", "bilinear"):
            raise ValueError(
                f"unknown upsampling {upsample_previous!r}; known: ['nearest', 'bilinear']"
            )
        self.resolutions = tuple(int(r) for r in resolutions)
        self.widths = tuple(int(w) for w in widths)
        self.upsample_previous = upsample_previous
        r0, w0 = self.resolutions[0], self.widths[0]
        self.stem = nn.Sequential(
            nn.Linear(int(latent_dim), r0 * r0 * w0),
            nn.Unflatten(1, (w0, r0, r0)),
            nn.BatchNorm2d(w0),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            _generator_block(previous, current)
            for previous, current in zip(self.widths[:-1], self.widths[1:], strict=True)
        )
        self.to_rgb = nn.ModuleList(nn.Conv2d(w, 1, kernel_size=3, padding=1) for w in self.widths)

    @property
    def n_levels(self) -> int:
        return len(self.resolutions)

    def set_level(self, level: int) -> None:
        """Train every block up to *level* and freeze the ones above it (also the heads)."""
        level = _level_in_range(self, level)
        _set_trainable(self.stem, True)
        for index, block in enumerate(self.blocks):
            _set_trainable(block, index < level)
        for index, head in enumerate(self.to_rgb):
            _set_trainable(head, index <= level)

    def previous_level_parameters(self, level: int) -> list[nn.Parameter]:
        """The parameters of the levels below *level*: the stem, the blocks up to ``level - 2``
        and the heads up to ``level - 1`` -- what a fade-in blends back in at ``level`` and
        what the reconstruction keeps running through while the new block is still young."""
        level = _level_in_range(self, level)
        modules = [self.stem, *self.blocks[: max(level - 1, 0)], *self.to_rgb[:level]]
        return [parameter for module in modules for parameter in module.parameters()]

    def forward(self, h: torch.Tensor, level: int, alpha: float = 1.0) -> torch.Tensor:
        level = _level_in_range(self, level)
        feature = self.stem(h)  # level 0
        for block in self.blocks[: max(level - 1, 0)]:  # up to level - 1
            feature = block(feature)
        previous = None
        if level > 0:
            grown = self.blocks[level - 1](feature)
            if alpha < 1.0:
                # nearest doubles every pixel into a 2x2 block; bilinear gives a smooth blur
                previous = F.interpolate(
                    torch.sigmoid(self.to_rgb[level - 1](feature)),
                    scale_factor=2,
                    mode=self.upsample_previous,
                    **({"align_corners": False} if self.upsample_previous == "bilinear" else {}),
                )
            feature = grown
        new = torch.sigmoid(self.to_rgb[level](feature))
        return new if previous is None else (1.0 - alpha) * previous + alpha * new


class Discriminator(nn.Module):
    """``x [N, 1, r, r] -> logits [N]`` at ``resolutions[level]``."""

    def __init__(self, resolutions, widths) -> None:
        super().__init__()
        _check_levels(resolutions, widths)
        self.resolutions = tuple(int(r) for r in resolutions)
        self.widths = tuple(int(w) for w in widths)
        self.from_rgb = nn.ModuleList(
            nn.Conv2d(1, w, kernel_size=3, padding=1) for w in self.widths
        )
        self.blocks = nn.ModuleList(
            _discriminator_block(current, previous)
            for previous, current in zip(self.widths[:-1], self.widths[1:], strict=True)
        )
        r0, w0 = self.resolutions[0], self.widths[0]
        self.head = nn.Linear(r0 * r0 * w0, 1)

    @property
    def n_levels(self) -> int:
        return len(self.resolutions)

    def set_level(self, level: int) -> None:
        """Train every block up to *level* and freeze the ones above it (also the stems)."""
        level = _level_in_range(self, level)
        _set_trainable(self.head, True)
        for index, block in enumerate(self.blocks):
            _set_trainable(block, index < level)
        for index, stem in enumerate(self.from_rgb):
            _set_trainable(stem, index <= level)

    def forward(self, x: torch.Tensor, level: int, alpha: float = 1.0) -> torch.Tensor:
        level = _level_in_range(self, level)
        if level == 0:
            feature = self.from_rgb[0](x)
        else:
            new = self.blocks[level - 1](self.from_rgb[level](x))
            if alpha < 1.0:
                previous = self.from_rgb[level - 1](F.avg_pool2d(x, 2))
                feature = (1.0 - alpha) * previous + alpha * new
            else:
                feature = new
        for index in range(level - 2, -1, -1):
            feature = self.blocks[index](feature)
        return self.head(feature.flatten(1)).flatten()  # [N]


@torch.no_grad()
def init_gan(module: nn.Module) -> nn.Module:
    """ProGAN / DCGAN initialisation, in place: ``Conv2d`` / ``Linear`` weights ``N(0, 0.02^2)``
    with zero biases, ``BatchNorm2d`` weights ``N(1, 0.02^2)`` with zero biases."""
    for layer in module.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.normal_(layer.weight, 0.0, INIT_STD)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.normal_(layer.weight, 1.0, INIT_STD)
            nn.init.zeros_(layer.bias)
    return module


def downsample_frames(frames: torch.Tensor, size: int) -> torch.Tensor:
    """``[N, 1, H, W] in [0, 1] -> [N, 1, size, size]`` by area interpolation."""
    return F.adaptive_avg_pool2d(frames, int(size))


def downsample_mask(mask: torch.Tensor, size: int) -> torch.Tensor:
    """``[N, 1, H, W] bool -> [N, 1, size, size] bool`` by nearest neighbour."""
    resized = F.interpolate(mask.to(torch.float32), size=(int(size), int(size)), mode="nearest")
    return resized > 0.5


# ----- losses ----------------------------------------------------------------------------------
def masked_mse(
    recon: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``sum(mask * (recon - target)^2) / sum(mask)`` over the whole batch.

    ``mask_empty`` flags a batch whose masks are all empty; the loss is then ``0`` with a
    finite gradient.
    """
    weights = mask.to(torch.float32)
    total = weights.sum()
    empty = total == 0
    denom = torch.where(empty, torch.ones_like(total), total)
    loss = (((recon.float() - target.float()) ** 2) * weights).sum() / denom
    return loss, empty.detach()


def _check_loss_mode(mode: str) -> str:
    if mode not in ("bce", "hinge"):
        raise ValueError(f"unknown adversarial loss {mode!r}; known: ['bce', 'hinge']")
    return mode


def adversarial_term(logits: torch.Tensor, real: bool) -> torch.Tensor:
    """Mean over frames of the BCE-with-logits against all-ones (``real``) or all-zeros."""
    target = torch.ones_like(logits) if real else torch.zeros_like(logits)
    return F.binary_cross_entropy_with_logits(logits.float(), target)


def generator_term(logits: torch.Tensor, mode: LossMode = "bce") -> torch.Tensor:
    """What a side pays to have its frames taken for real: the generator for ``D(G(z))``, the
    encoder for ``D(G(h))``.

    Under ``bce`` the non-saturating ``BCE(D(fake), 1)``. Under ``hinge`` ``-mean(D(fake))``.
    Both hand the logit a gradient of at most one per frame, so the difference is in what the
    discriminator behind it has become: with the hinge of :func:`discriminator_loss` it has
    nothing to gain beyond one unit of margin, while under BCE it can drive its logits (and
    with them the gradient it hands back through its weights) as far as it likes -- at a
    resolution change, within a few hundred steps.
    """
    if _check_loss_mode(mode) == "bce":
        return adversarial_term(logits, True)
    return -logits.float().mean()


def discriminator_loss(
    d_real: torch.Tensor, d_fake_z: torch.Tensor, mode: LossMode = "bce"
) -> torch.Tensor:
    """``L_D = BCE(D(x), 1) + BCE(D(G(z)), 0)`` or, under ``hinge``,
    ``relu(1 - D(x)) + relu(1 + D(G(z)))``: flat once every frame is one unit on its side."""
    if _check_loss_mode(mode) == "bce":
        return adversarial_term(d_real, True) + adversarial_term(d_fake_z, False)
    return F.relu(1.0 - d_real.float()).mean() + F.relu(1.0 + d_fake_z.float()).mean()


def l1_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``mean |recon - target|`` over every pixel of the batch.

    The auxiliary reconstruction term between the encoder input (the real frame at the
    generator's resolution) and the generator output. Unlike the masked squared error, every
    pixel contributes a gradient of one size whatever its error, and nothing fades when the
    errors get small.
    """
    return (recon.float() - target.float()).abs().mean()


def clip_term(term: torch.Tensor, cap: float | None) -> torch.Tensor:
    """Cap a non-reconstruction term at *cap* without switching its gradient off.

    Above the cap the term counts as ``cap`` and its gradient is scaled by ``cap / term``
    (detached): it still pulls downwards until it comes under the cap. A plain ``clamp`` would
    freeze it above the cap for good - fatal for the cycle loss, which nothing else brings
    down. ``None`` (or 0) leaves the term alone.
    """
    if cap is None or float(cap) <= 0.0:
        return term
    scale = (float(cap) / term.detach().clamp_min(1e-12)).clamp(max=1.0)
    return term * scale


def encoder_loss(
    rec: torch.Tensor,
    d_fake_h: torch.Tensor,
    cycle: torch.Tensor | None,
    lambda_cycle: float,
    l1: torch.Tensor | None = None,
    lambda_l1: float = 0.0,
    clip: float | None = None,
    mode: LossMode = "bce",
) -> torch.Tensor:
    """``L_E = rec + BCE(D(G(h)), 1) + lambda_cycle * cycle`` (+ ``lambda_l1 * l1`` if weighted).

    With *clip* the two non-reconstruction terms (adversarial, cycle) go through
    :func:`clip_term`: the reconstruction terms dominate until they are under the cap.
    *cycle* is ``None`` when a step takes fewer than the nine frames of a clip: the cycle
    loss cannot be read then, and the configuration allows it only with a weight of zero.
    """
    total = rec + clip_term(generator_term(d_fake_h, mode), clip)
    if cycle is not None:
        total = total + clip_term(float(lambda_cycle) * cycle, clip)
    if l1 is not None and float(lambda_l1) > 0.0:
        total = total + float(lambda_l1) * l1
    return total


def generator_loss(
    d_fake_z: torch.Tensor,
    rec: torch.Tensor,
    d_fake_h: torch.Tensor,
    l1: torch.Tensor | None = None,
    lambda_l1: float = 0.0,
    clip: float | None = None,
    mode: LossMode = "bce",
) -> torch.Tensor:
    """``L_G = BCE(D(G(z)), 1) + rec + BCE(D(G(h)), 1) (+ ``lambda_l1 * l1`` when weighted).

    With *clip* the two adversarial terms go through :func:`clip_term`.
    """
    total = (
        clip_term(generator_term(d_fake_z, mode), clip)
        + rec
        + clip_term(generator_term(d_fake_h, mode), clip)
    )
    if l1 is not None and float(lambda_l1) > 0.0:
        total = total + float(lambda_l1) * l1
    return total


def balance_scale(
    grad_term: torch.Tensor, grad_reference: torch.Tensor, kappa: float
) -> torch.Tensor:
    """Factor that keeps *grad_term* at most ``kappa`` times ``grad_reference`` in norm.

    ``min(1, kappa * ||grad_reference|| / ||grad_term||)``, detached: 1 when the term is already
    the smaller one, has no gradient, or has no reference to measure against (a reference
    gradient of norm below 1e-12 would otherwise switch every term - and with them the encoder -
    off).
    """
    norm_term = torch.linalg.vector_norm(grad_term.detach())
    norm_reference = torch.linalg.vector_norm(grad_reference.detach())
    scale = (float(kappa) * norm_reference / norm_term.clamp_min(1e-12)).clamp(max=1.0)
    return torch.where(norm_reference > 1e-12, scale, torch.ones_like(scale))


def balanced_encoder_loss(
    rec: torch.Tensor,
    d_fake_h: torch.Tensor,
    cycle: torch.Tensor | None,
    lambda_cycle: float,
    h: torch.Tensor,
    kappa: float,
    l1: torch.Tensor | None = None,
    lambda_l1: float = 0.0,
    mode: LossMode = "bce",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``L_E`` with the non-reconstruction terms bounded at the embedding.

    The same terms as :func:`encoder_loss`, but the adversarial and the cycle term are each
    scaled so that their gradient towards the embeddings ``h [B, 9, D]`` is at most ``kappa``
    times the gradient of the reconstruction terms (masked MSE, auxiliary L1) towards ``h``.
    A cap on the loss *value* cannot do this: a term can be small in value and dominate the
    gradient by orders of magnitude - what drives the encoder into a collapsed cycle.
    Returns ``(loss, scale_adversarial, scale_cycle)``, the scales detached; the scale of a
    cycle term that is ``None`` (a step with fewer than nine frames per clip) reads 1.
    """
    reconstruction = rec
    if l1 is not None and float(lambda_l1) > 0.0:
        reconstruction = reconstruction + float(lambda_l1) * l1
    grad_reference = torch.autograd.grad(reconstruction, h, retain_graph=True)[0]
    scaled, scales = [None, None], [None, None]
    terms = [generator_term(d_fake_h, mode), None if cycle is None else float(lambda_cycle) * cycle]
    for index, term in enumerate(terms):
        if term is None:
            scaled[index], scales[index] = (
                torch.zeros((), device=h.device),
                torch.ones((), device=h.device),
            )
            continue
        grad_term = torch.autograd.grad(term, h, retain_graph=True)[0]
        scale = balance_scale(grad_term, grad_reference, kappa)
        scaled[index], scales[index] = term * scale, scale
    return reconstruction + scaled[0] + scaled[1], scales[0], scales[1]


# ----- the cardiac-cycle loss ------------------------------------------------------------------
def top_plane_basis(u: torch.Tensor, *, method: Literal["svd", "eigh"] = "svd") -> torch.Tensor:
    """Orthonormal basis ``[B, D, 2]`` of the best plane through the rows of *u* (no gradient).

    The two right singular vectors of ``U`` with the largest singular values. ``method="eigh"``
    reads them off ``U^T U`` -- the same plane, no cuSOLVER call; it is the fallback once
    ``torch.linalg.svd`` refuses a batch, and it is then used for the rest of the process.
    """
    global _use_eigh
    u = u.detach()
    if method == "svd" and not _use_eigh:
        try:
            _, _, vh = torch.linalg.svd(u, full_matrices=False)
            return vh.transpose(1, 2)[:, :, :2].contiguous()
        except RuntimeError:
            _use_eigh = True
    values, vectors = torch.linalg.eigh(u.transpose(1, 2) @ u)
    top = torch.argsort(values, dim=-1, descending=True)[:, :2]
    picked = torch.gather(vectors, 2, top[:, None, :].expand(-1, u.shape[-1], -1))
    return picked.contiguous()


def _angles(p: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    """``atan2`` of plane coordinates; a point of norm below :data:`RADIUS_EPS` gets angle 0.

    The degenerate points are replaced by ``(1, 0)`` *in the arguments* of ``atan2``: the
    angle is exactly 0 and no NaN gradient can arise as it would from ``where`` on the output.
    """
    degenerate = norms < RADIUS_EPS  # [B, 9]: broadcasts with the coordinates p[..., 0]
    unit = p / norms.clamp_min(RADIUS_EPS).unsqueeze(-1)
    x = torch.where(degenerate, torch.ones_like(unit[..., 0]), unit[..., 0])
    y = torch.where(degenerate, torch.zeros_like(unit[..., 1]), unit[..., 1])
    return torch.atan2(y, x)


def _wrap(angles: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angles), torch.cos(angles))


def angle_penalty(p: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Angle term per clip: plane coordinates ``p [B, 9, 2]``, phase targets ``[B, 8]``."""
    norms = torch.linalg.vector_norm(p, dim=-1)
    theta = _angles(p, norms)
    gaps = _wrap(theta[:, 1:] - theta[:, :-1])
    sign = torch.where((gaps.detach() * targets).sum(dim=1) >= 0, 1.0, -1.0)
    return ((sign[:, None] * gaps - targets) ** 2).sum(dim=1)


@dataclass(frozen=True)
class CycleBreakdown:
    """The four cycle terms (means over the batch, detached), their total and the radius."""

    plane: torch.Tensor
    radius: torch.Tensor
    angle: torch.Tensor
    close: torch.Tensor
    total: torch.Tensor
    radius_hat: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {
            "plane": self.plane,
            "radius": self.radius,
            "angle": self.angle,
            "close": self.close,
            "total": self.total,
            "radius_hat": self.radius_hat,
        }


def cycle_terms(
    h: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-clip ``(plane, radius, angle, close, radius_hat)`` of cycle embeddings and targets."""
    if h.ndim != 3 or h.shape[1] != CYCLE_FRAMES or h.shape[2] < 2:
        raise ValueError(f"expected h of shape [B, {CYCLE_FRAMES}, D >= 2], got {tuple(h.shape)}")
    if tuple(targets.shape) != (h.shape[0], CYCLE_INTERVALS):
        raise ValueError(
            f"expected targets of shape [B, {CYCLE_INTERVALS}], got {tuple(targets.shape)}"
        )
    centre = h[:, :CYCLE_CENTROID_FRAMES].mean(dim=1, keepdim=True)
    u = h - centre
    basis = top_plane_basis(u)
    p = u @ basis  # [B, 9, 2]
    q = u - p @ basis.transpose(1, 2)  # [B, 9, D]
    norms = torch.linalg.vector_norm(p, dim=-1)  # [B, 9]
    radius_hat = norms.mean(dim=1).detach().clamp_min(RADIUS_EPS)  # a constant
    plane = (q * q).sum(dim=(1, 2)) / radius_hat**2
    radius = ((norms / radius_hat[:, None] - 1.0) ** 2).sum(dim=1)
    close = ((h[:, -1] - h[:, 0]) ** 2).sum(dim=1) / radius_hat**2
    return plane, radius, angle_penalty(p, targets), close, radius_hat


def cycle_loss(h: torch.Tensor, targets: torch.Tensor) -> tuple[CycleBreakdown, torch.Tensor]:
    """The cardiac-cycle loss of ``h [B, 9, D]`` with phase targets ``[B, 8]``.

    Returns the detached :class:`CycleBreakdown` and the differentiable total
    ``L_plane + L_radius + L_angle + L_close`` (means over the clips of the batch). The
    gradient flows through ``u_j`` only: ``V`` and ``r_hat`` are constants.
    """
    plane, radius, angle, close, radius_hat = cycle_terms(h, targets)
    total = plane.mean() + radius.mean() + angle.mean() + close.mean()
    breakdown = CycleBreakdown(
        plane=plane.mean().detach(),
        radius=radius.mean().detach(),
        angle=angle.mean().detach(),
        close=close.mean().detach(),
        total=total.detach(),
        radius_hat=radius_hat,
    )
    return breakdown, total


# ----- schedule --------------------------------------------------------------------------------
@dataclass(frozen=True)
class Segment:
    """One stretch of the schedule: every step runs at ``resolution`` with one ``level``."""

    index: int
    level: int
    phase: str  # "stab" or "fade"
    resolution: int
    start: int  # global step the segment begins with (0-based)
    length: int

    @property
    def end(self) -> int:
        """Global step after the last one of the segment."""
        return self.start + self.length


def build_segments(resolutions, steps_fade: int, steps_stab: int) -> list[Segment]:
    """``2n - 1`` segments for ``n`` resolutions: a stabilisation at level 0, then per level a
    fade-in (``steps_fade``) and a stabilisation (``steps_stab``). Nine segments and 51 000
    steps for the default schedule."""
    if int(steps_fade) < 1 or int(steps_stab) < 1:
        raise ValueError("steps_fade and steps_stab must be >= 1")
    steps_fade, steps_stab = int(steps_fade), int(steps_stab)
    segments = [Segment(0, 0, "stab", int(resolutions[0]), 0, steps_stab)]
    for level in range(1, len(resolutions)):
        for phase, length in (("fade", steps_fade), ("stab", steps_stab)):
            start = segments[-1].end
            segments.append(
                Segment(len(segments), level, phase, int(resolutions[level]), start, length)
            )
    return segments


def alpha_at(segment: Segment, t: int) -> float:
    """Blend of the new branch at step ``t`` of *segment*: ``t / length`` in ``[0, 1)`` during a
    fade-in, ``1`` in a stabilisation."""
    if segment.phase == "stab":
        return 1.0
    t = min(max(int(t), 0), segment.length - 1)
    return t / segment.length


def generator_lr(segment: Segment, t: int, cfg) -> float:
    """Learning rate of the generator at step ``t`` of *segment*: the schedule of one level.

    A level settles to ``gan.lr_generator``: the peak ``gan.lr_generator_peak`` is held through
    the fade-in -- a fresh block has to learn fast while it is blended in, and its reach to the
    output is scaled by alpha -- and decayed (``gan.lr_decay``, cosine or linear) over the
    stabilisation that follows. The first level has no fade-in and decays over its whole
    segment.

    With ``gan.lr_warmup`` the level does not start at the peak: over its first that many
    steps the rate rises linearly from ``gan.lr_generator`` to the peak (a fresh block is not
    driven at the full rate from its first step, and a level that ended at ``lr_generator``
    meets the next one without a jump); the decay covers what is left of the stabilisation. A
    rise longer than the fade-in runs on into the stabilisation; one as long as the level
    leaves no decay. Without a peak, or with ``none``, the rate is constant once the rise is
    over. The discriminator and the encoder keep their rates.
    """
    settled = float(cfg.gan.lr_generator)
    peak = settled if cfg.gan.lr_generator_peak is None else float(cfg.gan.lr_generator_peak)
    t = min(max(int(t), 0), segment.length - 1)
    # the step's position in its level: the stabilisation of a level above 0 follows a fade-in
    before = int(cfg.gan.steps_fade) if segment.phase == "stab" and segment.level > 0 else 0
    warmup = 0 if cfg.gan.lr_generator_peak is None else int(cfg.gan.lr_warmup)
    if t + before < warmup:
        return settled + (peak - settled) * (t + before) / warmup
    head = min(max(warmup - before, 0), segment.length - 1)  # the rise's steps in this segment
    if segment.phase != "stab" or cfg.gan.lr_decay == "none":
        return peak
    span = segment.length - 1 - head
    if span < 1:
        return peak
    shape = (
        1.0 - (t - head) / span
        if cfg.gan.lr_decay == "linear"
        else 0.5 * (1.0 + math.cos(math.pi * (t - head) / span))
    )
    return settled + (peak - settled) * shape


# ----- diagnostics (NumPy) ---------------------------------------------------------------------
def cycle_diagnostics(h, targets) -> dict[str, float]:
    """Geometry of cycle embeddings ``h [N, 9, D]`` with targets ``[N, 8]``, means over clips.

    Same centre and plane as :func:`cycle_loss` (NumPy, no gradient). ``flatness`` is the
    share of the variance in the best plane (1 at zero variance); ``radius_spread`` the
    standard deviation of the radii over the mean radius; ``angle_error_deg`` the mean
    absolute gap error in degrees; ``closure`` the distance of the ninth frame to the first
    over the mean radius; ``relative_radius`` the mean within-clip radius over the spread of
    the clip centres (``spread_between``, ddof 0) -- infinite when every clip shares a centre.
    The four loss terms and their total are reported alongside.
    """
    h = np.asarray(h, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    centre = h[:, :CYCLE_CENTROID_FRAMES].mean(axis=1, keepdims=True)
    u = h - centre
    _, values, vt = np.linalg.svd(u, full_matrices=False)
    energy = values**2
    total = energy.sum(axis=1)
    flatness = np.divide(
        values[:, 0] ** 2 + values[:, 1] ** 2, total, out=np.ones(len(h)), where=total > 0
    )
    basis = vt[:, :2, :].transpose(0, 2, 1)  # [N, D, 2]
    p = u @ basis
    q = u - p @ basis.transpose(0, 2, 1)
    norms = np.linalg.norm(p, axis=-1)
    radius_hat = np.maximum(norms.mean(axis=1), RADIUS_EPS)
    theta = np.arctan2(p[..., 1], p[..., 0])
    theta[norms < RADIUS_EPS] = 0.0
    gaps = np.arctan2(np.sin(np.diff(theta, axis=1)), np.cos(np.diff(theta, axis=1)))
    sign = np.where((gaps * targets).sum(axis=1) >= 0, 1.0, -1.0)
    error = sign[:, None] * gaps - targets
    plane = (q * q).sum(axis=(1, 2)) / radius_hat**2
    spread = ((norms / radius_hat[:, None] - 1.0) ** 2).sum(axis=1)
    angle = (error**2).sum(axis=1)
    close = ((h[:, -1] - h[:, 0]) ** 2).sum(axis=1) / radius_hat**2
    spread_between = float(np.sqrt(np.var(centre[:, 0, :], axis=0).mean()))
    return {
        "flatness": float(flatness.mean()),
        "radius_spread": float((norms.std(axis=1) / radius_hat).mean()),
        "angle_error_deg": float(np.abs(error).mean() * 180.0 / math.pi),
        "closure": float((np.linalg.norm(h[:, -1] - h[:, 0], axis=-1) / radius_hat).mean()),
        "relative_radius": (
            float(norms.mean() / spread_between) if spread_between > 0 else math.inf
        ),
        "plane": float(plane.mean()),
        "radius": float(spread.mean()),
        "angle": float(angle.mean()),
        "close": float(close.mean()),
        "total": float((plane + spread + angle + close).mean()),
    }


__all__ = [
    "CYCLE_CENTROID_FRAMES",
    "RADIUS_EPS",
    "CycleBreakdown",
    "Discriminator",
    "Generator",
    "Segment",
    "alpha_at",
    "adversarial_term",
    "balance_scale",
    "balanced_encoder_loss",
    "angle_penalty",
    "build_segments",
    "clip_term",
    "cycle_diagnostics",
    "cycle_loss",
    "cycle_terms",
    "discriminator_loss",
    "downsample_frames",
    "downsample_mask",
    "encoder_loss",
    "generator_loss",
    "generator_term",
    "init_gan",
    "l1_loss",
    "masked_mse",
    "top_plane_basis",
]
