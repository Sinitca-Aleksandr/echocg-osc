"""Model-side batch preparation on the target device.

Dataset items are ``(image (m*k, S, S) float32 in [0, 1], mask (S, S) bool, label)``; a batch
stacks them along the clip axis. The encoder input (3-channel ImageNet-normalised replica of the
frames), the reconstruction target and the eroded sector mask are built here, on the GPU, so
that no worker has to do it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


def erode_mask(mask: torch.Tensor, window: int) -> torch.Tensor:
    """Erode a bool ``[N, H, W]`` mask by the radius of an odd *window* (max-pool of complement)."""
    if window % 2 == 0 or window < 3:
        raise ValueError("window must be odd and at least 3")
    outside = (~mask).float().unsqueeze(1)
    pooled = F.max_pool2d(outside, kernel_size=window, stride=1, padding=window // 2).squeeze(1)
    return pooled < 0.5


@dataclass
class PreparedBatch:
    """One batch on the target device, ready for the model."""

    x: torch.Tensor  # float32 [N*K, 3, S, S], normalised encoder input
    target: torch.Tensor  # float32 [N*K, 1, S, S] in [0, 1]
    mask: torch.Tensor  # bool [N, S, S], one per window
    mask_eroded: torch.Tensor  # bool [N, S, S]
    k: int = 1  # frames per window
    labels: list[int | None] = field(default_factory=list)  # one per window
    n_clips: int = 0

    @property
    def n_windows(self) -> int:
        return int(self.mask.shape[0])

    @property
    def mask_frames(self) -> torch.Tensor:
        """``[N*K, S, S]``: every window's mask repeated for its K frames (matches ``target``)."""
        return self.mask.repeat_interleave(self.k, dim=0)

    @property
    def mask_eroded_frames(self) -> torch.Tensor:
        return self.mask_eroded.repeat_interleave(self.k, dim=0)


def prepare_batch_on_device(
    batch: dict,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    ssim_window: int,
    k: int,
) -> PreparedBatch:
    """Dataset batch -> encoder input, target, sector mask and its erosion.

    ``batch["image"]`` is ``[B, m*k, S, S]`` (*m* windows of *k* consecutive frames per clip);
    it becomes ``[B*m*k, 3, S, S]`` input (frames replicated to three channels and normalised
    with the backbone's ImageNet mean and standard deviation) and the ``[B*m*k, 1, S, S]``
    target. The per-clip mask is shared by the clip's windows.
    """
    frames = batch["image"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True).bool()
    b, t, size, _ = frames.shape
    if t % k:
        raise ValueError(f"expected a multiple of k={k} frames per clip, got {t}")
    m = t // k
    windows = frames.reshape(b * m, k, size, size)
    target = windows.reshape(b * m * k, 1, size, size)
    mean = mean.to(device).view(1, 1, 3, 1, 1)
    std = std.to(device).view(1, 1, 3, 1, 1)
    x = ((windows.unsqueeze(2) - mean) / std).reshape(b * m * k, 3, size, size)
    mask = mask.repeat_interleave(m, dim=0)
    labels = batch.get("label", [])
    labels = labels.tolist() if torch.is_tensor(labels) else list(labels)
    labels = [label for label in labels for _ in range(m)]
    return PreparedBatch(x, target, mask, erode_mask(mask, ssim_window), k, labels, b)
