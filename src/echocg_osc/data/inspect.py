"""Visual QA of the sector masks: overlays of the DICOM geometry and of the threshold fallback."""

import logging
from pathlib import Path

import numpy as np
from monai.transforms import LoadImaged

from echocg_osc.config import SectorConfig
from echocg_osc.data import sector as sector_lib
from echocg_osc.data.transforms import DicomCineReader, ToGrayscaled

logger = logging.getLogger(__name__)


def inspect_masks(
    entries: list[dict],
    out_dir: Path | str,
    n: int = 50,
    seed: int = 0,
    sector: SectorConfig | None = None,
) -> list[Path]:
    """Save PNG overlays for up to *n* clips sampled from *entries* (``{"image": path, ...}``).

    Green: the mask resolved from the DICOM region calibration module; orange: the
    threshold-based fallback; the title names the source the chain would use.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sector = sector or SectorConfig()
    order = np.random.default_rng(seed).permutation(len(entries))[:n]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    load = LoadImaged(
        keys="image", reader=DicomCineReader(with_mask=True, sector=sector), image_only=False
    )
    gray = ToGrayscaled(keys="image")
    written: list[Path] = []
    for i, index in enumerate(order.tolist()):
        entry = entries[index]
        try:
            d = gray(load(dict(entry)))
        except Exception as e:  # noqa: BLE001 - one unreadable clip must not stop the inspection
            logger.warning("inspect-masks skipped %s: %s", entry.get("image"), e)
            continue
        meta = d["image_meta_dict"]
        frame = d["image"][d["image"].shape[0] // 2].numpy() / 255.0
        geometry = np.asarray(meta["sector_mask"])
        threshold = sector_lib.image_mask(
            np.rint(frame[None] * 255.0).astype(np.uint8), sector.threshold, sector.closing_radius
        )
        source = meta["mask_source"]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(frame, cmap="gray", vmin=0.0, vmax=1.0)
        ax.contour(geometry.astype(float), levels=[0.5], colors="lime", linewidths=1.2)
        ax.contour(threshold.astype(float), levels=[0.5], colors="orange", linewidths=1.0)
        ax.set_title(
            f"{Path(str(entry['image'])).name} | {entry.get('view', '')} | source={source}",
            fontsize=8,
        )
        ax.axis("off")
        out = out_dir / f"{i:03d}_{Path(str(entry['image'])).stem}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=110)
        plt.close(fig)
        written.append(out)
    return written
