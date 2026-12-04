"""MIMIC-IV-ECHO (ECHOVIEW) data access for view classification and label-free training.

Two layers, coherent with MONAI's dictionary-based pipelines:

- :class:`MimicEchoDataset` -- raw, split-filtered access by index; each item is a
  ``{"image": <dicom path>, "label": int | None, ...}`` dict.
- :func:`build_dataset` -- composes one split's dataset: a MONAI cache dataset
  consumes the :class:`MimicEchoDataset` with the FULL preprocessing chain as
  its transform. It natively caches the outcomes before the first
  ``Randomizable`` transform and runs the rest per access, so items come out
  as ``(clip (K, H, W) float32 tensor, label)`` tuples.

Splits come from the patient-level manifests written by ``echocg split``
(``split_dir``): the subject lists are the SSOT and ``clips.parquet`` next to
them carries every clip's role, split and designated view. The label is the
ECHOVIEW hard label mapped onto the nine designated views; it is ``None`` when
that label is not trusted (class probability not above ``prob_threshold``),
in which case the clip is still usable for label-free training. Locally
missing DICOMs (partial downloads) are skipped and counted.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from monai.transforms import Lambda
from torch.utils.data import Dataset

from echocg_osc.config import SectorConfig
from echocg_osc.data.splits import SPLITS, load_split_manifests
from echocg_osc.data.transforms import (
    build_transform_chain,
    clip_and_label,
    clip_mask_label,
    make_cached_dataset,
)
from echocg_osc.taxonomy.views import VIEW9, view_index

#: Class order shared with CAMEO (the views of :data:`echocg_osc.taxonomy.views.VIEW9`).
VIEWS: tuple[str, ...] = VIEW9
DEFAULT_PROB_THRESHOLD = 0.9


def resolve_dicom_path(root: str | Path, relpath: str) -> Path:
    """Absolute DICOM path below *root* (``files/pNN/p<subject>/s<study>/<image>``).

    The ``files/pNN/`` level groups patients by the leading digits of the subject id; when the
    computed directory does not exist it is re-resolved with a glob over ``files/p*/``.
    """
    root = Path(root)
    path = root / relpath
    if path.is_file():
        return path
    parts = Path(relpath).parts
    if len(parts) >= 4 and parts[0] == "files":
        for subject_dir in sorted((root / "files").glob(f"p*/{parts[2]}")):
            candidate = subject_dir.joinpath(*parts[3:])
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"DICOM file not found under {root}: {relpath}")


def load_subject_splits(split_dir: str | Path) -> dict[str, list[int]]:
    """Subject-level SSOT from ``subjects.{train,val}.csv``: ``{split: sorted subject ids}``."""
    splits: dict[str, list[int]] = {}
    for split in SPLITS:
        path = Path(split_dir) / f"subjects.{split}.csv"
        if path.is_file():
            splits[split] = sorted(pd.read_csv(path)["subject_id"].astype(int).tolist())
    return splits


def build_mimic_datalist(
    data_root: str | Path,
    split_dir: str | Path,
    split: str,
    views: Sequence[str] = VIEWS,
    prob_threshold: float | None = DEFAULT_PROB_THRESHOLD,
) -> tuple[list[dict], int]:
    """Build the MONAI datalist for one split from the split manifests.

    Entries are the nine-view clips of *split* whose view is in *views*.
    ``label`` is the view index when the ECHOVIEW confidence exceeds
    *prob_threshold*, else ``None`` (no trusted label); ``prob_threshold=None``
    trusts every hard label. Locally missing DICOMs (partial downloads) are
    skipped and counted; one warning is printed to stderr when any were
    skipped. The list is deterministically sorted by ``(subject_id, view
    index, image)``.
    """
    views = tuple(views)
    root = Path(data_root)
    clips = load_split_manifests(split_dir).nine_view_clips(split)
    entries: list[dict] = []
    skipped = 0
    for row in clips.itertuples(index=False):
        if row.view9 not in views:
            continue
        try:
            full_path = resolve_dicom_path(root, str(row.dicom_relpath))
        except FileNotFoundError:
            skipped += 1
            continue
        trusted = prob_threshold is None or float(row.confidence) > float(prob_threshold)
        entries.append(
            {
                "image": str(full_path),
                "label": view_index(str(row.view9)) if trusted else None,
                "subject_id": int(row.subject_id),
                "view": str(row.view9),
                "confidence": float(row.confidence),
            }
        )
    if skipped:
        print(
            f"warning: {skipped} '{split}' clips skipped (DICOM not found under {root})",
            file=sys.stderr,
        )
    entries.sort(key=lambda e: (e["subject_id"], view_index(e["view"]), e["image"]))
    return entries, skipped


class MimicEchoDataset(Dataset):
    """Raw ECHOVIEW clip dataset with dictionary items.

    Splits come from the patient-level manifests in ``split_dir`` (written by
    ``echocg split``); DICOMs missing from a partial local download are
    skipped and counted (:attr:`skipped_missing`). Items are indexed in a
    deterministic ``(subject_id, view index, image)`` order and returned as
    ``{"image": <dicom path str>, "label": <view index or None>, ...}`` -- the
    format MONAI dictionary transforms consume; ``label`` is ``None`` for
    clips without a trusted view label (:attr:`n_unlabelled`). No transforms
    live here.
    """

    def __init__(
        self,
        data_root: str | Path,
        split_dir: str | Path,
        split: str = "train",
        views: Sequence[str] = VIEWS,
        prob_threshold: float | None = DEFAULT_PROB_THRESHOLD,
    ) -> None:
        self.data_root = Path(data_root)
        self.split_dir = Path(split_dir)
        self.split = split
        self.views: tuple[str, ...] = tuple(views)
        self.prob_threshold = prob_threshold
        self.datalist, self.skipped_missing = build_mimic_datalist(
            data_root=self.data_root,
            split_dir=self.split_dir,
            split=self.split,
            views=self.views,
            prob_threshold=self.prob_threshold,
        )

    @property
    def classes(self) -> tuple[str, ...]:
        return self.views

    @property
    def num_classes(self) -> int:
        return len(self.views)

    @property
    def n_unlabelled(self) -> int:
        """Number of clips without a trusted view label (``label is None``)."""
        return sum(entry["label"] is None for entry in self.datalist)

    def __len__(self) -> int:
        return len(self.datalist)

    def __getitem__(self, index: int) -> dict:
        return dict(self.datalist[index])


def build_dataset(
    data_root: str | Path,
    split_dir: str | Path,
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
    prob_threshold: float | None = DEFAULT_PROB_THRESHOLD,
    sector: SectorConfig | None = None,
    raw: MimicEchoDataset | None = None,
) -> Dataset:
    """Build one split's MIMIC-IV-ECHO dataset (train/val/test subset).

    A MONAI cache dataset consumes the raw :class:`MimicEchoDataset` with the
    full preprocessing chain as its transform. It caches the outcomes before
    the first Randomizable transform and runs the rest per access: for train
    the cache holds the whole preprocessed clip ``(N, image_size, image_size)``
    uint8 with frame selection + augmentation live per ``__getitem__`` (fresh
    random start); for val/test nothing is random, so the entire chain is
    cached and items come straight from the cache as ``(clip (K, H, W)
    float32, label)``. The label is ``None`` for clips without a trusted view
    label. ``with_mask=True`` keeps the sector mask and yields
    ``{"image", "mask", "label"}`` dictionaries instead; ``windows_per_clip``
    (val/test) stacks that many evenly spaced windows of one clip.

    ``replace_rate > 0`` selects a ``SmartCacheDataset`` of ``cache_num`` whole
    clips (swapped per epoch) instead of a ``CacheDataset``; ``repeats`` draws
    several windows per clip per epoch. Memory: the whole train split is
    about 45 GB as uint8 clips at 224x224 (about 72 frames per clip), so use
    the smart cache or a lower ``cache_rate`` on smaller machines.
    ``num_workers`` is the number of threads MONAI uses to fill the cache.
    Pass ``raw`` to reuse an already built :class:`MimicEchoDataset`.
    """
    if raw is None:
        raw = MimicEchoDataset(
            data_root, split_dir, split=split, views=views, prob_threshold=prob_threshold
        )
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


__all__ = [
    "DEFAULT_PROB_THRESHOLD",
    "VIEWS",
    "MimicEchoDataset",
    "build_dataset",
    "build_mimic_datalist",
    "load_subject_splits",
    "resolve_dicom_path",
]
