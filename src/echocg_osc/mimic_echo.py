"""MIMIC-IV-ECHO (ECHOVIEW) data access for view classification and label-free training.

Two layers, coherent with MONAI's dictionary-based pipelines:

- :class:`MimicEchoDataset` -- raw, split-filtered access by index; each item is a
  ``{"image": <dicom path>, "label": int | None, ...}`` dict.
- :func:`build_dataset` -- composes one split's dataset: a MONAI cache dataset
  consumes the :class:`MimicEchoDataset` with the FULL preprocessing chain as
  its transform. It natively caches the outcomes before the first
  ``Randomizable`` transform and runs the rest per access, so items come out
  as ``(clip (K, H, W) float32 tensor, label)`` tuples.

The base of both is the LOCAL DATASET, not the annotations: :func:`scan_dicom_index`
walks ``files/**/*.dcm`` under ``data_root`` (the download may be partial) and caches
the result as a parquet index. Only the file NAME is parsed (``<study>_<seq>.dcm``);
``subject_id`` comes from ``echo-study-list.csv`` at the corpus root, so the directory
layout is never interpreted. The ECHOVIEW annotations (``clips.parquet`` of the split
manifests written by ``echocg split``) are joined by ``(study_id, instance_seq)``
where available: annotated clips carry the hard label and its confidence, unannotated
ones carry ``label=None`` and stay usable for label-free training. Every clip follows
its subject's split (``subjects.{train,val}.csv``); subjects outside the manifests own
unannotated clips only and are always trained on, never validated on.

The supervised label space is selectable (:data:`LabelSpace`): the nine designated
views (``view9``, classification) or the 23 raw ECHOVIEW keys (``echoview``, the VAE's
supervised clustering, where the reserved unknowns ``a5c`` / ``rvinf`` /
``suprasternal`` / ``other`` never receive a supervised label -- a reserved unknown is
not required to be compact). ``views`` filters the supervised classes only; unlabelled
clips are always kept.
"""

from __future__ import annotations

import hashlib
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
from torch.utils.data import Dataset

from echocg_osc.config import SectorConfig
from echocg_osc.splits import SPLITS, load_split_manifests, write_parquet
from echocg_osc.taxonomy import (
    ECHOVIEW_KEYS,
    RESERVED_UNKNOWN,
    VIEW9,
    echoview_index,
    view9_of,
    view_index,
)
from echocg_osc.transforms import compose_cached_dataset

DEFAULT_PROB_THRESHOLD = 0.9

#: Selectable supervised label spaces: the designated views or the raw ECHOVIEW keys.
LabelSpace = Literal["view9", "echoview"]
LABEL_SPACE_CLASSES: dict[str, tuple[str, ...]] = {"view9": VIEW9, "echoview": tuple(ECHOVIEW_KEYS)}

_IMAGE_NAME = re.compile(r"^(\d+)_(\d+)\.dcm$", re.IGNORECASE)
_INDEX_SCHEMA = pa.schema(
    [
        ("dicom_relpath", pa.string()),
        ("study_id", pa.int64()),
        ("instance_seq", pa.int64()),
        ("subject_id", pa.int64()),
    ]
)


def parse_image_name(name: str) -> tuple[int, int] | None:
    """``(study_id, instance_seq)`` of a ``<study>_<seq>.dcm`` name; ``None`` if unparsable."""
    match = _IMAGE_NAME.match(name)
    return (int(match.group(1)), int(match.group(2))) if match else None


def load_subject_splits(split_dir: str | Path) -> dict[str, list[int]]:
    """Subject-level SSOT from ``subjects.{train,val}.csv``: ``{split: sorted subject ids}``."""
    splits: dict[str, list[int]] = {}
    for split in SPLITS:
        path = Path(split_dir) / f"subjects.{split}.csv"
        if path.is_file():
            splits[split] = sorted(pd.read_csv(path)["subject_id"].astype(int).tolist())
    return splits


def default_index_path(split_dir: str | Path, data_root: str | Path) -> Path:
    """Parquet cache of the local DICOM index, keyed by the corpus root (next to the manifests)."""
    digest = hashlib.md5(str(Path(data_root).resolve()).encode()).hexdigest()[:12]
    return Path(split_dir).parent / "index" / f"dicom-index-{digest}.parquet"


def scan_dicom_index(
    data_root: str | Path,
    cache_path: str | Path | None = None,
    refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Index of the locally available MIMIC-IV-ECHO DICOMs under ``data_root/files``.

    The index is the base of every dataset (the download may be partial): one row per
    ``*.dcm`` file with ``dicom_relpath``, ``study_id``, ``instance_seq`` (parsed from
    the file name only -- the directory layout is never interpreted) and ``subject_id``
    (from ``echo-study-list.csv`` at the corpus root). Files with an unparsable name
    (``skipped_no_parse``), a study missing from the study list (``skipped_no_subject``)
    or a duplicated ``(study_id, instance_seq)`` pair (``skipped_duplicate``) are dropped
    and counted. The frame is sorted by ``(study_id, instance_seq)``. When *cache_path*
    exists and *refresh* is false, the cached parquet is returned (empty counters);
    otherwise the scan runs and the cache is rewritten.
    """
    root = Path(data_root)
    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and cache.is_file() and not refresh:
        return pd.read_parquet(cache), {}
    files_dir = root / "files"
    if not files_dir.is_dir():
        raise FileNotFoundError(f"no files/ directory under {root}")
    study_list = pd.read_csv(root / "echo-study-list.csv", usecols=["study_id", "subject_id"])
    subject_of = dict(
        zip(
            study_list["study_id"].astype("int64"),
            study_list["subject_id"].astype("int64"),
            strict=True,
        )
    )
    rows: list[dict] = []
    counters = {"skipped_no_parse": 0, "skipped_no_subject": 0, "skipped_duplicate": 0}
    seen: set[tuple[int, int]] = set()
    for rel in sorted(p.relative_to(root).as_posix() for p in files_dir.rglob("*.dcm")):
        parsed = parse_image_name(Path(rel).name)
        if parsed is None:
            counters["skipped_no_parse"] += 1
            continue
        subject = subject_of.get(parsed[0])
        if subject is None:
            counters["skipped_no_subject"] += 1
            continue
        if parsed in seen:
            counters["skipped_duplicate"] += 1
            continue
        seen.add(parsed)
        rows.append(
            {
                "dicom_relpath": rel,
                "study_id": parsed[0],
                "instance_seq": parsed[1],
                "subject_id": subject,
            }
        )
    index = pd.DataFrame(rows, columns=list(_INDEX_SCHEMA.names))
    index = index.sort_values(["study_id", "instance_seq"], kind="stable").reset_index(drop=True)
    if cache is not None:
        table = pa.Table.from_pandas(index, schema=_INDEX_SCHEMA, preserve_index=False)
        write_parquet(table, cache)
    return index, counters


def build_mimic_datalist(
    data_root: str | Path,
    split_dir: str | Path,
    split: str,
    views: Sequence[str] | None = None,
    prob_threshold: float | None = DEFAULT_PROB_THRESHOLD,
    label_space: LabelSpace = "view9",
    refresh_index: bool = False,
    index_path: str | Path | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Build the MONAI datalist for one split from the local DICOM index.

    The base is :func:`scan_dicom_index`; the ECHOVIEW annotations (``clips.parquet``
    of the split manifests) are joined by ``(study_id, instance_seq)``. Every clip
    follows its subject's split (``subjects.{train,val}.csv``); subjects outside the
    manifests own unannotated clips only and are trained on, never validated on.
    ``label`` is the class index in *label_space* when the ECHOVIEW confidence exceeds
    *prob_threshold* and the label is not a reserved unknown, else ``None``;
    ``prob_threshold=None`` trusts every hard label. ``views`` (default: every class of
    the space) filters the supervised classes only -- unlabelled clips are always kept.
    Counters (*split*'s annotated DICOMs missing locally, unparsable names, unknown subjects,
    duplicates) come back as a dict, and one warning is printed to stderr when anything
    was skipped. The list is deterministically sorted by ``(subject_id, class index,
    image)``.
    """
    if label_space not in LABEL_SPACE_CLASSES:
        raise ValueError(f"label_space must be one of {sorted(LABEL_SPACE_CLASSES)}")
    if split not in ("train", "val"):
        raise ValueError(f"unknown split {split!r}")
    classes = LABEL_SPACE_CLASSES[label_space]
    views = classes if views is None else tuple(views)
    unknown = [v for v in views if v not in classes]
    if unknown:
        raise ValueError(f"views not in the {label_space!r} label space: {unknown}")

    root = Path(data_root)
    cache = Path(index_path) if index_path is not None else default_index_path(split_dir, root)
    index, counters = scan_dicom_index(root, cache, refresh=refresh_index)
    counters = {  # zero-filled on a cache hit: the keys must always be present
        "skipped_no_parse": 0,
        "skipped_no_subject": 0,
        "skipped_duplicate": 0,
        **counters,
    }
    manifest = load_split_manifests(split_dir)
    annotations = {
        (int(r.study_id), int(r.instance_seq)): r for r in manifest.clips.itertuples(index=False)
    }
    val_subjects = set(manifest.subjects["val"].tolist())

    entries: list[dict] = []
    for row in index.itertuples(index=False):
        subject = int(row.subject_id)
        if ("val" if subject in val_subjects else "train") != split:
            continue
        clip = annotations.get((int(row.study_id), int(row.instance_seq)))
        echoview_key = str(clip.label) if clip is not None else None
        confidence = float(clip.confidence) if clip is not None else None
        view9 = view9_of(echoview_key) if echoview_key is not None else None
        class_name = view9 if label_space == "view9" else echoview_key
        if class_name is not None and class_name not in views:
            continue
        trusted = (
            class_name is not None
            and class_name not in RESERVED_UNKNOWN
            and (prob_threshold is None or confidence > float(prob_threshold))
        )
        entries.append(
            {
                "image": str(root / row.dicom_relpath),
                "label": (
                    (
                        view_index(class_name)
                        if label_space == "view9"
                        else echoview_index(class_name)
                    )
                    if trusted
                    else None
                ),
                "subject_id": subject,
                "view": class_name,
                "confidence": confidence,
                "echoview": echoview_key,
                "view9": view9,
                "annotated": echoview_key is not None,
            }
        )

    index_keys = set(
        zip(index["study_id"].astype(int), index["instance_seq"].astype(int), strict=True)
    )
    own_clips = manifest.clips[manifest.clips["split"] == split]
    counters["skipped_missing"] = sum(
        (int(r.study_id), int(r.instance_seq)) not in index_keys
        for r in own_clips.itertuples(index=False)
    )
    skipped = sum(counters.values())
    if skipped:
        detail = ", ".join(f"{v} {k.removeprefix('skipped_')}" for k, v in counters.items() if v)
        print(f"warning: {skipped} '{split}' entries skipped ({detail})", file=sys.stderr)

    def order(entry: dict) -> tuple:
        name = entry["view"]
        position = (
            -1
            if name is None
            else view_index(name)
            if label_space == "view9"
            else echoview_index(name)
        )
        return (entry["subject_id"], position, entry["image"])

    entries.sort(key=order)
    return entries, counters


class MimicEchoDataset(Dataset):
    """Raw MIMIC-IV-ECHO clip dataset with dictionary items.

    The base is the local DICOM index (:func:`scan_dicom_index`), so a partial download
    is used as far as it goes and the ECHOVIEW annotations are joined where available;
    DICOMs referenced by the manifests but missing locally are counted
    (:attr:`skipped_missing`). Items are indexed in a deterministic ``(subject_id,
    class index, image)`` order and returned as ``{"image": <dicom path str>, "label":
    <class index or None>, ...}`` -- the format MONAI dictionary transforms consume;
    ``label`` is ``None`` for clips without a trusted label in *label_space*
    (:attr:`n_unlabelled`), which are still usable for label-free training. No
    transforms live here.

    ``limit`` (fast / EDA runs) keeps a seeded random subset of ``limit`` entries of the
    deterministic datalist, drawn with ``numpy.default_rng(limit_seed).permutation``: the
    subset is reproducible, keeps the class mix and stays a subset of a disjoint split, so
    the leakage guards and the ``raw datalist <-> cache dataset`` alignment are unaffected.
    ``None`` (default) keeps the full datalist.
    """

    def __init__(
        self,
        data_root: str | Path,
        split_dir: str | Path,
        split: str = "train",
        views: Sequence[str] | None = None,
        prob_threshold: float | None = DEFAULT_PROB_THRESHOLD,
        label_space: LabelSpace = "view9",
        refresh_index: bool = False,
        index_path: str | Path | None = None,
        limit: int | None = None,
        limit_seed: int = 0,
    ) -> None:
        self.data_root = Path(data_root)
        self.split_dir = Path(split_dir)
        self.split = split
        self.label_space: LabelSpace = label_space
        self.prob_threshold = prob_threshold
        self.classes: tuple[str, ...] = (
            LABEL_SPACE_CLASSES[label_space] if views is None else tuple(views)
        )
        self.datalist, self.skipped = build_mimic_datalist(
            data_root=self.data_root,
            split_dir=self.split_dir,
            split=self.split,
            views=self.classes,
            prob_threshold=self.prob_threshold,
            label_space=self.label_space,
            refresh_index=refresh_index,
            index_path=index_path,
        )
        self.limit = limit
        self.limit_seed = limit_seed
        if limit is not None and int(limit) < len(self.datalist):
            rng = np.random.default_rng(int(limit_seed))
            order = rng.permutation(len(self.datalist))[: int(limit)]
            self.datalist = [self.datalist[i] for i in order]

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def n_unlabelled(self) -> int:
        """Number of clips without a trusted label (``label is None``)."""
        return sum(entry["label"] is None for entry in self.datalist)

    @property
    def skipped_missing(self) -> int:
        """Annotated clips whose DICOM is missing locally (partial download)."""
        return int(self.skipped.get("skipped_missing", 0))

    def __len__(self) -> int:
        return len(self.datalist)

    def __getitem__(self, index: int) -> dict:
        return dict(self.datalist[index])


def build_dataset(
    data_root: str | Path,
    split_dir: str | Path,
    split: str = "train",
    views: Sequence[str] | None = None,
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
    prob_threshold: float | None = DEFAULT_PROB_THRESHOLD,
    label_space: LabelSpace = "view9",
    refresh_index: bool = False,
    sector: SectorConfig | None = None,
    raw: MimicEchoDataset | None = None,
    runtime_cache: bool = False,
) -> Dataset:
    """Build one split's MIMIC-IV-ECHO dataset (train/val subset).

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
    clips (swapped per epoch) instead of a ``CacheDataset``. Memory: the whole
    train split is about 45 GB as uint8 clips at 224x224 (about 72 frames per
    clip), so use the smart cache or a lower ``cache_rate`` on smaller machines.
    ``num_workers`` is the number of threads MONAI uses to fill the cache.
    ``runtime_cache`` fills the cache in background threads instead of blocking in the
    constructor (no long preflight; early batches run while the cache is still filling).
    Pass ``raw`` to reuse an already built :class:`MimicEchoDataset` (``views``,
    ``label_space``, ``prob_threshold`` and ``refresh_index`` are then ignored).
    """
    if raw is None:
        raw = MimicEchoDataset(
            data_root,
            split_dir,
            split=split,
            views=views,
            prob_threshold=prob_threshold,
            label_space=label_space,
            refresh_index=refresh_index,
        )
    return compose_cached_dataset(
        raw,
        split=split,
        image_size=image_size,
        frames_per_clip=frames_per_clip,
        frame_stride=frame_stride,
        cache_dtype=cache_dtype,
        with_mask=with_mask,
        augment=augment,
        windows_per_clip=windows_per_clip,
        sector=sector,
        cache_rate=cache_rate,
        cache_num=cache_num,
        replace_rate=replace_rate,
        num_workers=num_workers,
        num_replace_workers=num_replace_workers,
        seed=seed,
        runtime_cache=runtime_cache,
    )


__all__ = [
    "DEFAULT_PROB_THRESHOLD",
    "LABEL_SPACE_CLASSES",
    "LabelSpace",
    "MimicEchoDataset",
    "build_dataset",
    "build_mimic_datalist",
    "default_index_path",
    "load_subject_splits",
    "parse_image_name",
    "scan_dicom_index",
]
