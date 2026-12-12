"""Cine timing of MIMIC-IV-ECHO clips: heart rate, frame rate and the frames of one cardiac cycle.

Two inputs drive the cycle sampling of ``echocg train-gan``:

- :func:`resolve_cine_timing` reads the frame rate and the heart rate of one clip from its
  header (``FrameTime``, else ``CineRate``, else a default frame rate; ``HeartRate`` when it lies
  in the plausible range, else a default heart rate) and names the source of each value;
- :func:`audit_cine_timing` reads the four timing tags of every indexed DICOM without their
  pixels and stores them next to the DICOM index as ``cine-timing-<digest>.parquet`` (the digest
  of the index's file list: a changed index means a new table).

:func:`with_cine_timing` joins the table to a raw dataset and keeps the clips that hold one
cardiac cycle: for a clip of ``N`` frames the cycle of a heart beating at ``HR`` bpm lasts
``tau = 60 fps / HR`` frames, and the clip takes part when ``round(tau) <= N - 1``. A clip
contributes nine frames: eight at the phase steps ``i_0 + round(j tau / 8)`` and a closing frame
``i_0 + round(tau)``. Every position is rounded on its own -- with a rounded step the eight
intervals fall short of the cycle.

The module also freezes the training pool of the GAN step (``gan-pool.{train,val}.txt``) so that
every run of the step trains on one documented clip list.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pydicom

from echocg_osc.splits import write_bytes_atomic, write_parquet, write_text_atomic

#: Frames of one cycle sample: eight phase steps and the closing frame.
CYCLE_FRAMES = 9

#: Phase steps of one cycle sample (the closing frame repeats the first phase).
CYCLE_INTERVALS = 8

#: A header heart rate is used only inside this range (bpm); outside it the default applies.
HEART_RATE_RANGE = (20.0, 250.0)

#: Source of a timing value: read from the header (``dicom``) or the default.
TimingSource = Literal["dicom", "default"]

TIMING_TAGS = [
    (0x0028, 0x0008),  # NumberOfFrames
    (0x0018, 0x1088),  # HeartRate
    (0x0018, 0x1063),  # FrameTime
    (0x0018, 0x0040),  # CineRate
]
TIMING_SCHEMA = pa.schema(
    [
        ("dicom_relpath", pa.string()),
        ("n_frames", pa.int64()),
        ("heart_rate", pa.float64()),
        ("frame_time", pa.float64()),
        ("cine_rate", pa.float64()),
    ]
)
TIMING_COLUMNS = tuple(TIMING_SCHEMA.names)
AUDIT_PROGRESS = 5000

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CineTiming:
    """Frame rate and heart rate of one clip with the source of each value."""

    fps: float
    heart_rate: float
    heart_rate_source: TimingSource
    frame_time_source: TimingSource


def _number(value: Any) -> float | None:
    """First element of a (possibly multi-valued) tag as a finite float; ``None`` when unusable."""
    if isinstance(value, (list, tuple)):
        value = value[0] if len(value) else None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def resolve_cine_timing(
    *,
    heart_rate: Any,
    frame_time: Any,
    cine_rate: Any,
    default_heart_rate: float,
    default_fps: float,
) -> CineTiming:
    """Frame rate and heart rate of one clip from its header tags.

    ``fps = 1000 / FrameTime``; a ``FrameTime`` that is absent, not finite or not positive falls
    back to ``CineRate``, and an unusable ``CineRate`` to *default_fps*. The heart rate is taken
    from ``HeartRate`` when it is finite and lies in :data:`HEART_RATE_RANGE` (bounds included),
    else *default_heart_rate*. Multi-valued tags contribute their first element.
    """
    frame_time, cine_rate = _number(frame_time), _number(cine_rate)
    if frame_time is not None and frame_time > 0:
        fps, fps_source = 1000.0 / frame_time, "dicom"
    elif cine_rate is not None and cine_rate > 0:
        fps, fps_source = cine_rate, "dicom"
    else:
        fps, fps_source = float(default_fps), "default"
    rate = _number(heart_rate)
    if rate is not None and HEART_RATE_RANGE[0] <= rate <= HEART_RATE_RANGE[1]:
        bpm, bpm_source = rate, "dicom"
    else:
        bpm, bpm_source = float(default_heart_rate), "default"
    return CineTiming(fps, bpm, bpm_source, fps_source)


def cycle_length_frames(fps: float, heart_rate: float) -> float:
    """Length of one cardiac cycle in frames: ``60 fps / HR``."""
    return 60.0 * float(fps) / float(heart_rate)


def cycle_frames(tau: float) -> int:
    """The cycle length rounded to whole frames (``np.rint``: half to even)."""
    return int(np.rint(tau))


def cycle_positions(n_frames: int, tau: float, start: int = 0) -> list[int]:
    """Nine frame positions of one cycle starting at frame *start*.

    ``i_j = start + rint(j tau / 8)`` for ``j = 0..7`` and ``i_8 = start + rint(tau)``. Every
    position is rounded on its own. ``ValueError`` when ``rint(tau) > n_frames - 1`` (the clip is
    shorter than one cycle) or when the cycle would not fit at *start*.
    """
    span = cycle_frames(tau)
    if span > n_frames - 1:
        raise ValueError(f"a clip of {n_frames} frames cannot hold a cycle of {span} frames")
    if start < 0 or start + span > n_frames - 1:
        raise ValueError(
            f"start {start} is outside 0..{n_frames - 1 - span} for a cycle of {span} frames"
        )
    positions = [int(start + np.rint(j * tau / CYCLE_INTERVALS)) for j in range(CYCLE_FRAMES - 1)]
    positions.append(int(start + span))
    return positions


def cycle_last_start(n_frames: int, tau: float) -> int:
    """Latest admissible first frame of a cycle (negative: the clip is shorter than a cycle)."""
    return n_frames - 1 - cycle_frames(tau)


def cycle_angle_targets(indices, tau: float, *, fixed45: bool) -> np.ndarray:
    """Phase advance of the eight intervals in radians, ``float32[8]``.

    The actual phase interval of each pair of consecutive positions, ``2 pi (i_{j+1} - i_j) / tau``;
    the constant ``pi / 4`` when *fixed45* is set (the heart rate is a default, so the phases of
    the positions carry no information).
    """
    if fixed45:
        return np.full(CYCLE_INTERVALS, math.pi / 4.0, dtype=np.float32)
    steps = np.diff(np.asarray(indices, dtype=np.float64))
    return (2.0 * math.pi * steps / float(tau)).astype(np.float32)


def read_cine_timing(root: str | Path, relpath: str) -> dict[str, Any]:
    """The four timing tags of one DICOM, read without its pixel data.

    ``n_frames`` is 1 when ``NumberOfFrames`` is absent (a single-frame file); a missing tag is
    ``None``.
    """
    ds = pydicom.dcmread(Path(root) / relpath, stop_before_pixels=True, specific_tags=TIMING_TAGS)
    return {
        "n_frames": int(ds.get("NumberOfFrames") or 1),
        "heart_rate": _number(ds.get("HeartRate")),
        "frame_time": _number(ds.get("FrameTime")),
        "cine_rate": _number(ds.get("CineRate")),
    }


def _read_one(root: Path, item: tuple[int, str]) -> tuple[int, dict[str, Any] | None]:
    index, relpath = item
    try:
        return index, read_cine_timing(root, relpath)
    except Exception:  # noqa: BLE001 -- any unreadable header is counted, never fatal
        return index, None


_UNREADABLE_ROW: dict[str, Any] = {
    "n_frames": 0,
    "heart_rate": None,
    "frame_time": None,
    "cine_rate": None,
}


def audit_cine_timing(
    root: str | Path, relpaths, *, workers: int = 16
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Timing tags of every DICOM in *relpaths* (paths relative to *root*), headers only.

    Reads with ``ThreadPoolExecutor(*workers*)`` and logs its progress every
    :data:`AUDIT_PROGRESS` files. The frame has the columns ``dicom_relpath, n_frames,
    heart_rate, frame_time, cine_rate`` sorted by path; an unreadable file gets ``n_frames = 0``
    and missing tags are NaN. ``counters`` holds ``n_files`` and ``n_unreadable``.
    """
    root = Path(root)
    rels = sorted(str(rel) for rel in relpaths)
    rows: list[dict[str, Any]] = []
    unreadable = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        results = pool.map(partial(_read_one, root), enumerate(rels))
        for done, (index, timing) in enumerate(results, start=1):
            if timing is None:
                unreadable += 1
                timing = _UNREADABLE_ROW
            rows.append({"dicom_relpath": rels[index], **timing})
            if done % AUDIT_PROGRESS == 0:
                logger.info("cine timing audit: %d / %d headers", done, len(rels))
    logger.info("cine timing audit: %d headers read, %d unreadable", len(rels), unreadable)
    frame = pd.DataFrame(rows, columns=list(TIMING_COLUMNS))
    frame["n_frames"] = frame["n_frames"].astype("int64")
    return frame, {"n_files": len(rels), "n_unreadable": unreadable}


def cine_timing_path(split_dir: str | Path, relpaths) -> Path:
    """Parquet cache of the timing table, keyed by the sha-256 of the index's sorted file list."""
    digest = hashlib.sha256("\n".join(sorted(str(rel) for rel in relpaths)).encode()).hexdigest()[
        :12
    ]
    return Path(split_dir).parent / "index" / f"cine-timing-{digest}.parquet"


def load_cine_timing(
    data_root: str | Path,
    split_dir: str | Path,
    *,
    refresh: bool = False,
    build: bool = False,
    workers: int = 16,
) -> pd.DataFrame:
    """Timing table of the locally indexed DICOMs: the cached table, or a fresh header audit.

    The table is keyed by the DICOM index (:func:`cine_timing_path`), so an index that gained or
    lost files gets a new audit; pass ``refresh=True`` to rescan the DICOM index first. Without
    a cached index the call is an error unless ``build=True`` (a scan of the corpus is never
    started on one's own, see :func:`echocg_osc.mimic_echo.scan_dicom_index`).
    """
    from echocg_osc.mimic_echo import default_checksums_path, default_index_path, scan_dicom_index

    root = Path(data_root)
    index, _ = scan_dicom_index(
        root,
        default_index_path(split_dir, root),
        refresh=refresh,
        checksum_cache_path=default_checksums_path(split_dir, root),
        build=build,
    )
    rels = index["dicom_relpath"].tolist()
    path = cine_timing_path(split_dir, rels)
    if path.is_file() and not refresh:
        return pd.read_parquet(path)
    timing, counters = audit_cine_timing(root, rels, workers=workers)
    write_parquet(pa.Table.from_pandas(timing, schema=TIMING_SCHEMA, preserve_index=False), path)
    logger.info(
        "cine timing table: %d rows (%d unreadable) -> %s",
        len(timing),
        counters["n_unreadable"],
        path,
    )
    return timing


def _relpath(image: str | Path, root: Path) -> str:
    """POSIX path of a DICOM relative to the data root."""
    path = Path(str(image))
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return os.path.relpath(path, root).replace(os.sep, "/")


def with_cine_timing(
    raw,
    data_root: str | Path,
    timing: pd.DataFrame,
    *,
    default_heart_rate: float,
    default_fps: float,
) -> tuple[Any, dict[str, int]]:
    """Shallow copy of a raw dataset that holds only the clips which fit one cardiac cycle.

    Every kept entry gains ``n_frames, heart_rate, fps, tau, heart_rate_source,
    frame_time_source`` and ``dicom_relpath``; the copy carries the counters as ``cycle_stats``
    (the marker the cycle datasets require). Dropped and counted: single-frame clips, clips
    shorter than one cycle and clips without a usable audit row.
    """
    root = Path(data_root)
    rows = {str(row.dicom_relpath): row for row in timing.itertuples(index=False)}
    keys = (
        "n_total",
        "n_unaudited",
        "n_single_frame",
        "n_too_short",
        "n_kept",
        "n_hr_default",
        "n_fps_default",
        "n_targets_fixed45",
        "n_annotated",
        "n_patients",
    )
    stats: dict[str, int] = dict.fromkeys(keys, 0)
    stats["n_total"] = len(raw.datalist)
    kept: list[dict] = []
    for entry in raw.datalist:
        rel = _relpath(entry["image"], root)
        row = rows.get(rel)
        if row is None or not row.n_frames >= 1:  # also NaN: an unreadable header
            stats["n_unaudited"] += 1
            continue
        n_frames = int(row.n_frames)
        if n_frames <= 1:
            stats["n_single_frame"] += 1
            continue
        resolved = resolve_cine_timing(
            heart_rate=row.heart_rate,
            frame_time=row.frame_time,
            cine_rate=row.cine_rate,
            default_heart_rate=default_heart_rate,
            default_fps=default_fps,
        )
        tau = cycle_length_frames(resolved.fps, resolved.heart_rate)
        if cycle_last_start(n_frames, tau) < 0:
            stats["n_too_short"] += 1
            continue
        stats["n_kept"] += 1
        stats["n_hr_default"] += resolved.heart_rate_source == "default"
        stats["n_fps_default"] += resolved.frame_time_source == "default"
        stats["n_targets_fixed45"] += resolved.heart_rate_source == "default"
        stats["n_annotated"] += bool(entry.get("annotated"))
        kept.append(
            {
                **entry,
                "dicom_relpath": rel,
                "n_frames": n_frames,
                "heart_rate": resolved.heart_rate,
                "fps": resolved.fps,
                "tau": tau,
                "heart_rate_source": resolved.heart_rate_source,
                "frame_time_source": resolved.frame_time_source,
            }
        )
    stats["n_patients"] = len({entry["subject_id"] for entry in kept})
    dataset = copy.copy(raw)
    dataset.datalist = kept
    dataset.cycle_stats = stats
    return dataset, stats


def pool_relpaths(dataset) -> list[str]:
    """Root-relative DICOM paths of a dataset's clips, in datalist order."""
    return [entry["dicom_relpath"] for entry in dataset.datalist]


def pool_bytes(relpaths) -> bytes:
    """Bytes of a pool list: sorted paths, one per line, UTF-8 without BOM."""
    if not len(relpaths):
        return b""
    return ("\n".join(sorted(str(rel) for rel in relpaths)) + "\n").encode("utf-8")


def write_pool(path: str | Path, relpaths) -> tuple[int, str]:
    """Write a pool list atomically; returns its size and the sha-256 of the file's bytes."""
    payload = pool_bytes(relpaths)
    write_bytes_atomic(Path(path), payload)
    return len(relpaths), hashlib.sha256(payload).hexdigest()


def _archive_frozen(path: Path) -> None:
    """Move a frozen file under ``gan-pool-history/`` with the sha-256 of its bytes in its name."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    history = path.parent / "gan-pool-history"
    history.mkdir(parents=True, exist_ok=True)
    os.replace(path, history / f"{path.stem}.{digest}{path.suffix}")


def check_pool(path: str | Path, relpaths) -> bool | None:
    """Compare a frozen pool list with a built one.

    ``None`` when no list is frozen at *path*, ``True`` when they name the same clips, else
    ``RuntimeError`` with the numbers of missing and extra clips.
    """
    path = Path(path)
    if not path.is_file():
        return None
    frozen = {line for line in path.read_text(encoding="utf-8").splitlines() if line}
    built = {str(rel) for rel in relpaths}
    missing, extra = sorted(frozen - built), sorted(built - frozen)
    if missing or extra:
        raise RuntimeError(
            f"the frozen pool {path} does not match the clips built now: "
            f"{len(missing)} frozen clips missing, e.g. {missing[:3]}; "
            f"{len(extra)} built clips not frozen, e.g. {extra[:3]}"
        )
    return True


def _share(mask, total: int) -> float | None:
    """Share of ``True`` in *mask* out of *total*; ``None`` when there is nothing to share."""
    if not total:
        return None
    return round(float(np.asarray(mask, dtype=bool).sum() / total), 4)


def _quantiles(name: str, values, levels) -> dict[str, Any]:
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    out: dict[str, Any] = {}
    for level in levels:
        out[f"{name}_q{int(round(level * 100)):02d}"] = (
            round(float(values.quantile(level)), 3) if len(values) else None
        )
    return out


def timing_summary(timing: pd.DataFrame, stats: dict[str, int] | None = None) -> dict[str, Any]:
    """Shares and quantiles of a timing table, for the note (no identifiers)."""
    frames = pd.to_numeric(timing["n_frames"], errors="coerce")
    multi = frames > 1
    heart_rate = pd.to_numeric(timing["heart_rate"], errors="coerce")
    frame_time = pd.to_numeric(timing["frame_time"], errors="coerce")
    cine_rate = pd.to_numeric(timing["cine_rate"], errors="coerce")
    n, n_multi = len(timing), int(multi.sum())
    fps = (1000.0 / frame_time).where(frame_time > 0).fillna(cine_rate.where(cine_rate > 0))
    usable_hr = heart_rate.where(heart_rate.between(*HEART_RATE_RANGE))
    tau = 60.0 * fps / usable_hr
    fits = tau.notna() & (np.rint(tau) <= frames - 1)
    summary: dict[str, Any] = {
        "n_files": int(n),
        "n_unreadable": int((frames == 0).sum()),
        "single_frame_share": _share(frames <= 1, n),
        "heart_rate_present_share": _share(heart_rate.notna(), n),
        "frame_time_present_share": _share(frame_time.notna() & multi, n_multi),
        "cine_rate_present_share": _share(cine_rate.notna() & multi, n_multi),
        "fits_cycle_share": _share(fits & multi, n_multi),
    }
    summary.update(_quantiles("heart_rate_bpm", usable_hr, (0.01, 0.5, 0.99)))
    summary.update(_quantiles("fps", fps[multi], (0.01, 0.5, 0.99)))
    summary.update(_quantiles("frames_per_clip", frames[multi], (0.25, 0.5, 0.75, 0.95)))
    summary.update(
        _quantiles("phase_step_frames", (tau / CYCLE_INTERVALS)[multi], (0.01, 0.5, 0.99))
    )
    if stats is not None:
        summary["cycle"] = dict(stats)
    return summary


# ----- stage 0: freeze the pool ---------------------------------------------------------------
def describe_split(name: str, raw) -> str:
    """The composition line of the VAE trainer: ``train: N clips (A annotated, B label-free;
    S skipped: DICOM missing)``."""
    return (
        f"{name}: {len(raw)} clips ({len(raw) - raw.n_unlabelled} annotated, "
        f"{raw.n_unlabelled} label-free; {raw.skipped_missing} skipped: DICOM missing)"
    )


def describe_cycle(name: str, stats: dict[str, int]) -> str:
    """The line of the cycle filter with its counters."""
    return (
        f"{name} cycle filter: {stats['n_kept']} of {stats['n_total']} clips hold one cycle "
        f"({stats['n_single_frame']} single-frame, {stats['n_too_short']} too short, "
        f"{stats['n_unaudited']} without an audit row); heart rate default "
        f"{stats['n_hr_default']}, fps default {stats['n_fps_default']}, fixed 45-degree "
        f"targets {stats['n_targets_fixed45']}; {stats['n_annotated']} annotated, "
        f"{stats['n_patients']} patients"
    )


def freeze_pool(
    data_root: str | Path,
    split_dir: str | Path,
    *,
    prob_threshold: float | None = None,
    label_space: str = "view9",
    default_heart_rate: float = 65.0,
    default_fps: float = 30.0,
    refresh_index: bool = False,
    timing_workers: int = 16,
    max_val_clips: int | None = None,
    limit_seed: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    """Stage 0 of the GAN cycle task: freeze the training pool of ``echocg train-gan``.

    Scans the DICOM index (``refresh_index`` rebuilds it: a full SHA-256 pass; a missing index
    is built here, as the command exists to set a machine up), audits the cine timing unless
    the table is cached, keeps the clips that hold one cardiac cycle for train and val without
    limits and writes ``gan-pool.{train,val}.txt`` and ``gan-pool.json`` next to the split
    manifests. Returns the summary, also written to ``gan-pool.json``: the
    resolved ``data_root``, the index file and its rows, the ``scan_dicom_index`` counters, the
    per-split composition and cycle counters, the pool sizes and digests, the monitoring
    subset of the trainer and the timing summary. The names of corrupt files are printed by
    :func:`echocg_osc.mimic_echo.scan_dicom_index`.

    A frozen pool is never replaced on one's own: when the lists exist the call raises
    ``FileExistsError`` before anything is scanned. With ``force=True`` the previous lists and
    summary are kept under ``gan-pool-history/``, their sha-256 in their names, so the pool a
    finished run trained on stays on record.
    """
    from echocg_osc.mimic_echo import (
        MimicEchoDataset,
        default_checksums_path,
        default_index_path,
        scan_dicom_index,
    )

    root, split_dir = Path(data_root), Path(split_dir)
    pools = {split: split_dir / f"gan-pool.{split}.txt" for split in ("train", "val")}
    frozen = [path for path in pools.values() if path.is_file()]
    if frozen and not force:
        raise FileExistsError(
            "a pool is already frozen at "
            + ", ".join(str(path) for path in frozen)
            + ": every run checks its clips against it. Pass force=True to freeze again; the "
            "previous lists are then kept under gan-pool-history/"
        )
    index_path = default_index_path(split_dir, root)
    index, scan_counters = scan_dicom_index(
        root,
        index_path,
        refresh=refresh_index,
        checksum_cache_path=default_checksums_path(split_dir, root),
        build=True,
    )
    timing = load_cine_timing(root, split_dir, workers=timing_workers)
    summary: dict[str, Any] = {
        "data_root": str(root.resolve()),
        "index_file": index_path.name,
        "index_rows": int(len(index)),
        "index_patients": int(index["subject_id"].nunique()),
        "scan": scan_counters,
        "timing_file": cine_timing_path(split_dir, index["dicom_relpath"]).name,
        "timing_unreadable": int((timing["n_frames"] == 0).sum()),
    }
    if frozen:
        for path in [*frozen, split_dir / "gan-pool.json"]:
            if path.is_file():
                _archive_frozen(path)
        logger.info("previous pool kept under %s", split_dir / "gan-pool-history")
    for split in ("train", "val"):
        raw = MimicEchoDataset(
            root, split_dir, split=split, prob_threshold=prob_threshold, label_space=label_space
        )
        dataset, stats = with_cine_timing(
            raw, root, timing, default_heart_rate=default_heart_rate, default_fps=default_fps
        )
        path = split_dir / f"gan-pool.{split}.txt"
        n, digest = write_pool(path, pool_relpaths(dataset))
        logger.info("%s", describe_split(split, raw))
        logger.info("%s", describe_cycle(split, stats))
        logger.info("%s pool frozen: %d clips -> %s (sha256 %s)", split, n, path.name, digest)
        summary[split] = {
            "clips": len(raw),
            "annotated": len(raw) - raw.n_unlabelled,
            "skipped_missing": raw.skipped_missing,
            "pool_clips": n,
            "pool_sha256": digest,
            "cycle": stats,
        }
    monitor = MimicEchoDataset(
        root,
        split_dir,
        split="val",
        prob_threshold=prob_threshold,
        label_space=label_space,
        limit=max_val_clips,
        limit_seed=limit_seed,
    )
    logger.info("monitoring subset: %s", describe_split("val", monitor))
    summary["monitoring"] = {
        "clips": len(monitor),
        "annotated": len(monitor) - monitor.n_unlabelled,
        "label_free": monitor.n_unlabelled,
        "skipped_missing": monitor.skipped_missing,
    }
    summary["timing"] = timing_summary(timing)
    write_text_atomic(
        split_dir / "gan-pool.json", json.dumps(summary, indent=2, default=str) + "\n"
    )
    return summary


__all__ = [
    "CYCLE_FRAMES",
    "CYCLE_INTERVALS",
    "HEART_RATE_RANGE",
    "CineTiming",
    "TIMING_SCHEMA",
    "audit_cine_timing",
    "check_pool",
    "cycle_angle_targets",
    "cycle_frames",
    "cycle_last_start",
    "cycle_length_frames",
    "cycle_positions",
    "cine_timing_path",
    "describe_cycle",
    "describe_split",
    "freeze_pool",
    "load_cine_timing",
    "pool_bytes",
    "pool_relpaths",
    "read_cine_timing",
    "resolve_cine_timing",
    "timing_summary",
    "with_cine_timing",
    "write_pool",
]
