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
MIMIC-IV-ECHO (:data:`echocg_osc.taxonomy.VIEW9`).

Both layers read two committed CSV artifacts that :func:`write_cameo_artifacts`
produces: ``split.csv`` is converted from the official
``CAMEO_Train_Test_Split.txt`` (:func:`load_official_split`,
:func:`convert_split_txt`) and ``manifest.csv`` is scanned from the dataset
tree.
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pydicom
from torch.utils.data import Dataset

from echocg_osc.config import SectorConfig
from echocg_osc.taxonomy import VIEW9_NAMES
from echocg_osc.transforms import compose_cached_dataset

VIEWS: tuple[str, ...] = VIEW9_NAMES

#: Section headers of the official split file (lower-case) -> repository split names.
OFFICIAL_SECTIONS: dict[str, str] = {"training set": "train", "testing set": "test"}

#: Column layout of the committed manifest.
MANIFEST_COLUMNS: tuple[str, ...] = ("subject", "view", "dicom_path", "frame_count", "split")

_DICOM_SUFFIXES = (".dcm", ".dicom")


def load_split_csv(path: str | Path) -> dict[str, list[str]]:
    """Subject-level SSOT (``subject_id,split``): ``{split: sorted subject ids}``."""
    splits: dict[str, list[str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            subject_id = row["subject_id"].strip()
            split = row["split"].strip()
            splits.setdefault(split, []).append(subject_id)
    return {split: sorted(ids) for split, ids in splits.items()}


def load_official_split(path: str | Path) -> dict[str, list[str]]:
    """``CAMEO_Train_Test_Split.txt`` -> ``{split: sorted subject ids}`` (the shape of
    :func:`load_split_csv`).

    The sections ``Training set`` / ``Testing set`` (case-insensitive) map onto
    ``train`` / ``test``; lines before the first section (the file title) and
    blank lines are ignored, a BOM and CRLF line ends are tolerated. The keys
    come in the order train, test. Raises ``ValueError`` when a section is
    missing or a subject id is listed twice (in two sections or within one).
    """
    split_of: dict[str, str] = {}
    seen: set[str] = set()
    section: str | None = None
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            if text.lower() in OFFICIAL_SECTIONS:
                section = OFFICIAL_SECTIONS[text.lower()]
                seen.add(text.lower())
                continue
            if section is None:
                continue
            if text in split_of:
                raise ValueError(
                    f"{path}: subject {text!r} is listed more than once "
                    f"({split_of[text]} and {section})"
                )
            split_of[text] = section
    missing = [header for header in OFFICIAL_SECTIONS if header not in seen]
    if missing:
        raise ValueError(f"{path}: section(s) not found: {', '.join(missing)}")
    return {
        split: sorted(subject for subject, s in split_of.items() if s == split)
        for split in OFFICIAL_SECTIONS.values()
    }


def convert_split_txt(txt_path: str | Path, csv_path: str | Path) -> Path:
    """Write ``split.csv`` (``subject_id,split``) from the official split file.

    Training subjects first, then testing subjects, ids ascending; UTF-8 with
    ``\\n`` line ends, so converting twice gives byte-identical files. Returns
    the path.
    """
    split = load_official_split(txt_path)
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [(subject, name) for name, subjects in split.items() for subject in subjects],
        columns=["subject_id", "split"],
    )
    frame.to_csv(csv_path, index=False, lineterminator="\n")
    return csv_path


def _preview(items: Sequence[str], limit: int = 5) -> str:
    """First *limit* items, with the total count when there are more."""
    shown = ", ".join(items[:limit])
    return f"{shown}, ... ({len(items)} in all)" if len(items) > limit else shown


def write_cameo_artifacts(
    data_root: str | Path,
    split_txt: str | Path,
    out_dir: str | Path,
    views: Sequence[str] = VIEWS,
) -> dict[str, Path]:
    """Write both committable CAMEO artifacts into ``out_dir``.

    ``split.csv`` comes from the official file (:func:`convert_split_txt`);
    ``manifest.csv`` (:data:`MANIFEST_COLUMNS`) is scanned from the tree
    ``<subject>/<View>/*.dcm``: one row per DICOM of a designated view, a
    relative ``dicom_path`` with ``/``, ``frame_count`` = ``NumberOfFrames`` of
    the header (``pydicom.dcmread(stop_before_pixels=True)``) and ``split`` from
    ``split.csv``. Rows are sorted by (subject, view index, path); both files
    are byte-identical when generated again. Non-DICOM files and view folders
    outside *views* are ignored.

    Raises ``ValueError`` naming up to five ids / paths when a split subject has
    no folder (partial download) or a DICOM header is unreadable; nothing is
    written then. One warning on stderr per case: a subject folder that is not
    in the split (it enters the manifest with ``split=""`` and
    :func:`build_datalist` drops it); a listed (subject, view) without a DICOM;
    several DICOMs at one (subject, view) (all are included).

    Returns ``{"split_csv": Path, "manifest_csv": Path}``.
    """
    split_of = {
        subject: split
        for split, subjects in load_official_split(split_txt).items()
        for subject in subjects
    }
    views = tuple(views)
    view_index = {view: i for i, view in enumerate(views)}
    root = Path(data_root)
    rows: list[dict] = []
    without_dicom: list[str] = []
    several: list[str] = []
    unreadable: list[str] = []
    subject_dirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    for subject_dir in subject_dirs:
        subject = subject_dir.name
        split = split_of.get(subject)
        for view in views:
            dicoms = sorted(
                p
                for p in (subject_dir / view).glob("*")
                if p.is_file() and p.suffix.lower() in _DICOM_SUFFIXES
            )
            if not dicoms:
                if split is not None:
                    without_dicom.append(f"{subject}/{view}")
                continue
            if len(dicoms) > 1:
                several.append(f"{subject}/{view}")
            for path in dicoms:
                try:
                    with pydicom.dcmread(path, stop_before_pixels=True) as ds:
                        frame_count = int(ds.get("NumberOfFrames", 1))
                except Exception as error:
                    unreadable.append(f"{path} ({type(error).__name__})")
                    continue
                rows.append(
                    {
                        "subject": subject,
                        "view": view,
                        "dicom_path": path.relative_to(root).as_posix(),
                        "frame_count": frame_count,
                        "split": split or "",
                    }
                )
    missing = sorted(subject for subject in split_of if not (root / subject).is_dir())
    unlisted = sorted({row["subject"] for row in rows if not row["split"]})
    for case, items in (
        ("not in the split file (kept with an empty split)", unlisted),
        ("listed in the split but without a DICOM", without_dicom),
        ("holding several DICOMs (all are included)", several),
    ):
        if items:
            print(
                f"warning: {len(items)} subject(s) / view folder(s) {case}: {_preview(items)}",
                file=sys.stderr,
            )
    if missing or unreadable:
        raise ValueError(
            f"cannot write the CAMEO artifacts under {root}: "
            f"{len(missing)} split subject(s) without a folder (partial download?): "
            f"{_preview(missing)}; {len(unreadable)} unreadable DICOM header(s): "
            f"{_preview(unreadable)}"
        )
    rows.sort(key=lambda row: (row["subject"], view_index[row["view"]], row["dicom_path"]))
    out_dir = Path(out_dir)
    split_csv = convert_split_txt(split_txt, out_dir / "split.csv")
    manifest_csv = out_dir / "manifest.csv"
    pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS)).to_csv(
        manifest_csv, index=False, lineterminator="\n"
    )
    return {"split_csv": split_csv, "manifest_csv": manifest_csv}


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
    ``CacheDataset``. Pass ``raw`` to reuse an already built :class:`CAMEODataset`.
    """
    if raw is None:
        raw = CAMEODataset(data_root, split_csv, split=split, views=views)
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
    )


__all__ = [
    "MANIFEST_COLUMNS",
    "OFFICIAL_SECTIONS",
    "VIEWS",
    "CAMEODataset",
    "build_datalist",
    "build_dataset",
    "convert_split_txt",
    "load_official_split",
    "load_split_csv",
    "write_cameo_artifacts",
]
