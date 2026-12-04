"""CAMEO data access for view classification.

Two layers, coherent with MONAI's dictionary-based pipelines:

- :class:`CAMEODataset` -- raw, split-filtered access by index; each item is a
  ``{"image": <dicom path>, "label": int}`` dict.
- :func:`build_dataset` -- composes one split's dataset: a MONAI cache dataset
  consumes the :class:`CAMEODataset` with the FULL preprocessing chain as its
  transform. It natively caches the outcomes before the first ``Randomizable``
  transform and runs the rest per access, so items come out as ``(clip (K, H,
  W) float32 tensor, label int)`` tuples.

Labels are the acquisition-protocol views carried by the dataset folder
structure and the manifest; the class order is the one shared with
MIMIC-IV-ECHO (:data:`echocg_osc.taxonomy.views.VIEW9`).
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from monai.transforms import Lambda
from torch.utils.data import Dataset

from echocg_osc.config import SectorConfig
from echocg_osc.data.transforms import (
    build_transform_chain,
    clip_and_label,
    clip_mask_label,
    make_cached_dataset,
)
from echocg_osc.taxonomy.views import VIEW9_NAMES

VIEWS: tuple[str, ...] = VIEW9_NAMES


def load_split_csv(path: str | Path) -> dict[str, list[str]]:
    """Subject-level SSOT (``subject_id,split``): ``{split: sorted subject ids}``."""
    splits: dict[str, list[str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            subject_id = row["subject_id"].strip()
            split = row["split"].strip()
            splits.setdefault(split, []).append(subject_id)
    return {split: sorted(ids) for split, ids in splits.items()}


def build_datalist(
    data_root: str | Path,
    split_csv: str | Path,
    split: str,
    views: Sequence[str] = VIEWS,
) -> tuple[list[dict], int]:
    """Build the MONAI datalist for one split from the committed CSV artifacts.

    Splits come from ``split_csv`` (the subject-level SSOT) and clip entries
    from the committed ``manifest.csv`` that lives next to it (header
    ``subject,view,dicom_path,frame_count,split``). Locally missing DICOMs
    (partial downloads) are skipped and counted; one warning is printed to
    stderr when any were skipped. The list is deterministically sorted by
    ``(subject_id, view index)``.
    """
    views = tuple(views)
    view_index = {view: i for i, view in enumerate(views)}
    split_of: dict[str, str] = {}
    with open(split_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split_of[row["subject_id"].strip()] = row["split"].strip()

    manifest_path = Path(split_csv).parent / "manifest.csv"
    entries: list[dict] = []
    skipped = 0
    root = Path(data_root)
    with open(manifest_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            subject = row["subject"].strip()
            view = row["view"].strip()
            if split_of.get(subject) != split or view not in view_index:
                continue
            full_path = root / row["dicom_path"].strip()
            if not full_path.is_file():
                skipped += 1
                continue
            entries.append(
                {
                    "image": str(full_path),
                    "label": view_index[view],
                    "subject_id": subject,
                }
            )
    if skipped:
        print(
            f"warning: {skipped} '{split}' manifest entries skipped (DICOM not found under {root})",
            file=sys.stderr,
        )
    entries.sort(key=lambda e: (e["subject_id"], e["label"]))
    return entries, skipped


class CAMEODataset(Dataset):
    """Raw cine view-classification dataset with dictionary items.

    Splits come from ``split_csv`` (subject-level SSOT) and the committed
    ``manifest.csv`` next to it; DICOMs missing from a partial local download
    are skipped and counted (:attr:`skipped_missing`). Items are indexed in a
    deterministic ``(subject_id, view index)`` order and returned as
    ``{"image": <dicom path str>, "label": <view index int>}`` -- the format
    MONAI dictionary transforms consume. No transforms live here.
    """

    def __init__(
        self,
        data_root: str | Path,
        split_csv: str | Path,
        split: str = "train",
        views: Sequence[str] = VIEWS,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.views: tuple[str, ...] = tuple(views)
        self.datalist, self.skipped_missing = build_datalist(
            data_root=self.data_root,
            split_csv=split_csv,
            split=self.split,
            views=self.views,
        )

    @property
    def classes(self) -> tuple[str, ...]:
        return self.views

    @property
    def num_classes(self) -> int:
        return len(self.views)

    def __len__(self) -> int:
        return len(self.datalist)

    def __getitem__(self, index: int) -> dict:
        return dict(self.datalist[index])


def build_dataset(
    data_root: str | Path,
    split_csv: str | Path,
    split: str = "train",
    views: Sequence[str] = VIEWS,
    frames_per_clip: int = 1,
    image_size: int = 224,
    seed: int = 42,
    frame_stride: int = 1,
    cache_rate: float = 1.0,
    cache_dtype: str = "uint8",
    with_mask: bool = False,
    augment: bool | None = None,
    windows_per_clip: int = 1,
    cache_num: int | None = None,
    replace_rate: float = 0.0,
    num_workers: int = 0,
    num_replace_workers: int = 1,
    repeats: int = 1,
    sector: SectorConfig | None = None,
    raw: CAMEODataset | None = None,
) -> Dataset:
    """Build one split's CAMEO dataset (train/val/test subset).

    A MONAI cache dataset consumes the raw :class:`CAMEODataset` with the full
    preprocessing chain as its transform. It caches the outcomes before the
    first Randomizable transform and runs the rest per access: for train the
    cache holds the whole preprocessed clip ``(N, image_size, image_size)``
    uint8 with frame selection + augmentation live per ``__getitem__`` (fresh
    random start); for val/test nothing is random, so the entire chain is
    cached and items come straight from the cache as ``(clip (K, H, W)
    float32, label)``. ``with_mask=True`` keeps the sector mask and yields
    ``{"image", "mask", "label"}`` dictionaries; ``windows_per_clip`` (val/test)
    stacks that many evenly spaced windows of one clip. ``replace_rate > 0``
    selects a ``SmartCacheDataset`` of ``cache_num`` whole clips instead of a
    ``CacheDataset``; ``repeats`` draws several windows per clip per epoch.
    Pass ``raw`` to reuse an already built :class:`CAMEODataset`.
    """
    if raw is None:
        raw = CAMEODataset(data_root, split_csv, split=split, views=views)
    chain = build_transform_chain(
        split=split,
        image_size=int(image_size),
        k=int(frames_per_clip),
        stride=max(1, int(frame_stride)),
        store_dtype=np.dtype(cache_dtype),
        with_mask=with_mask,
        augment=augment,
        windows_per_clip=windows_per_clip,
        sector=sector,
    )
    chain.append(Lambda(clip_mask_label if with_mask else clip_and_label))
    return make_cached_dataset(
        raw,
        chain,
        cache_rate=cache_rate,
        cache_num=cache_num,
        replace_rate=replace_rate,
        num_workers=num_workers,
        num_replace_workers=num_replace_workers,
        repeats=repeats,
        seed=seed,
    )


__all__ = ["VIEWS", "CAMEODataset", "build_datalist", "build_dataset", "load_split_csv"]
