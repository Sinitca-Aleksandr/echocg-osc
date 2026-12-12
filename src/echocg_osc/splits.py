"""The ECHOVIEW table, the patient-level 80/20 split of the annotated clips and leakage guards.

The manifest pipeline: load the ECHOVIEW view-classification table joined with the
MIMIC-IV-ECHO study list, assign roles and the patient-level split, write the manifests and
verify that no subject leaks between the splits.

No official partition exists for ECHOVIEW / MIMIC-IV-ECHO. The split universe is every
subject that owns at least one annotated clip -- any of the 23 ECHOVIEW keys, the reserved
unknowns included. Subjects are split once, at the patient level and with a fixed seed,
into a training set (``1 - val_fraction``) and a validation set (``val_fraction``). The
validation set drives hyper-parameter and checkpoint selection only; all test data come
from external corpora. Clips beyond the ECHOVIEW table (locally present but unannotated
files, see ``echocg_osc.mimic_echo``) follow their subject's split; subjects outside the
manifests own unannotated clips only and are always trained on, never validated on.

Manifests (under the gitignored ``data/splits/mimic-echoview/`` because they contain
subject identifiers):

* ``subjects.{train,val}.csv`` -- ``subject_id, n_clips`` of each split,
* ``clips.parquet`` -- every ECHOVIEW row with ``view9``, ``role`` and ``split``,
* ``split.json`` -- seeds and counts.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from echocg_osc import taxonomy as zhang_mapping
from echocg_osc.taxonomy import ClipRole

SPLIT_NAME = "mimic-echoview"
SPLITS: tuple[str, ...] = ("train", "val")

CLIPS_SCHEMA = pa.schema(
    [
        ("row_id", pa.int64()),
        ("image", pa.string()),
        ("study_id", pa.int64()),
        ("instance_seq", pa.int64()),
        ("subject_id", pa.int64()),
        ("label", pa.string()),
        ("confidence", pa.float64()),
        ("view9", pa.string()),
        ("role", pa.string()),
        ("split", pa.string()),
        ("dicom_relpath", pa.string()),
    ]
)


@dataclass(frozen=True)
class SplitManifest:
    """Subject lists and the full clip table of one split."""

    directory: Path
    split_seed: int
    val_fraction: float
    subjects: dict[str, np.ndarray]
    clips: pd.DataFrame

    def annotated_clips(self, split: str) -> pd.DataFrame:
        """Annotated clips of *split* (train or val): the ECHOVIEW rows of that split."""
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        clips = self.clips
        mask = (clips["role"] == split) & (clips["split"] == split)
        return clips[mask].reset_index(drop=True)


def assign_roles_and_splits(
    clips: pd.DataFrame, split_seed: int, val_fraction: float
) -> pd.DataFrame:
    """Return a copy of *clips* with ``view9``, ``role``, ``split`` and ``dicom_relpath``.

    The split universe is every subject owning at least one annotated clip (any of the 23
    ECHOVIEW keys, reserved unknowns included): subjects are split once, at the patient
    level and with a fixed seed, into ``train`` and ``val``. Every clip with a subject id
    follows its subject's split (``role`` mirrors ``split``); clips without a subject id
    cannot be leakage-checked and are ``excluded_no_subject`` whatever their label.
    """
    clips = clips.copy()
    clips["view9"] = (
        clips["label"].astype(str).map(lambda k: zhang_mapping.ECHOVIEW_TO_VIEW9.get(k))
    )

    has_subject = clips["subject_id"].notna().to_numpy()

    subjects = np.sort(clips.loc[has_subject, "subject_id"].astype("int64").unique())
    if len(subjects) < 2:
        raise ValueError("need at least two subjects to build a patient-level split")
    order = np.random.default_rng(split_seed).permutation(len(subjects))
    n_val = int(np.floor(val_fraction * len(subjects)))
    if n_val == 0 or n_val == len(subjects):
        raise ValueError(
            f"val_fraction={val_fraction} leaves an empty split for {len(subjects)} subjects"
        )
    val_subjects = set(subjects[order[:n_val]].tolist())

    in_val = clips["subject_id"].isin(val_subjects).to_numpy()
    split = pd.Series(pd.NA, index=clips.index, dtype="string")
    split[has_subject & in_val] = "val"
    split[has_subject & ~in_val] = "train"
    clips["split"] = split

    role = pd.Series(ClipRole.EXCLUDED_NO_SUBJECT.value, index=clips.index, dtype="string")
    role[has_subject] = ClipRole.TRAIN.value
    role[has_subject & in_val] = ClipRole.VAL.value
    clips["role"] = role

    rel: list[str | None] = []
    for sid, study, image in zip(
        clips["subject_id"], clips["study_id"], clips["image"], strict=True
    ):
        rel.append(mimic_dicom_relpath(int(sid), int(study), str(image)) if pd.notna(sid) else None)
    clips["dicom_relpath"] = pd.array(rel, dtype="string")
    return clips


def _clip_table(clips: pd.DataFrame) -> pa.Table:
    arrays = []
    for name, typ in zip(CLIPS_SCHEMA.names, CLIPS_SCHEMA.types, strict=True):
        col = clips[name]
        if pa.types.is_integer(typ):
            col = col.astype("Int64")
        elif pa.types.is_floating(typ):
            col = col.astype("float64")
        else:
            col = col.astype("string")
        arrays.append(pa.array(col, type=typ, from_pandas=True))
    return pa.Table.from_arrays(arrays, schema=CLIPS_SCHEMA)


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    """Write *payload* to *path* through ``<name>.tmp`` and ``os.replace``.

    A reader finds the old file or the new one, never a truncated one: a kill or a power loss
    during the write leaves the previous version in place.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    """:func:`write_bytes_atomic` for UTF-8 text."""
    write_bytes_atomic(Path(path), text.encode("utf-8"))


def write_parquet(table: pa.Table, path: Path) -> None:
    """Write a parquet file atomically, without pandas metadata.

    Identical content gives identical bytes.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table.replace_schema_metadata(None), tmp, compression="zstd")
    os.replace(tmp, path)


def build_split_manifests(
    clips: pd.DataFrame, split_dir: Path, split_seed: int, val_fraction: float
) -> SplitManifest:
    """Assign roles/splits and write the manifests; a rerun rewrites byte-identical files."""
    clips = assign_roles_and_splits(clips, split_seed, val_fraction)
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    subjects: dict[str, np.ndarray] = {}
    for split in SPLITS:
        part = clips[clips["role"] == split]
        counts = part.groupby(part["subject_id"].astype("int64")).size().sort_index()
        subjects[split] = counts.index.to_numpy()
        pd.DataFrame({"subject_id": counts.index, "n_clips": counts.to_numpy()}).to_csv(
            split_dir / f"subjects.{split}.csv", index=False, lineterminator="\n"
        )
    write_parquet(_clip_table(clips), split_dir / "clips.parquet")
    meta = {
        "split_seed": split_seed,
        "val_fraction": val_fraction,
        "n_train_subjects": int(len(subjects["train"])),
        "n_val_subjects": int(len(subjects["val"])),
        "n_clips": int(len(clips)),
        "roles": {k: int(v) for k, v in clips["role"].value_counts().sort_index().items()},
    }
    (split_dir / "split.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return SplitManifest(split_dir, split_seed, val_fraction, subjects, clips)


def load_split_manifests(split_dir: Path) -> SplitManifest:
    """Load manifests written by :func:`build_split_manifests`."""
    split_dir = Path(split_dir)
    meta = json.loads((split_dir / "split.json").read_text(encoding="utf-8"))
    subjects = {
        s: pd.read_csv(split_dir / f"subjects.{s}.csv")["subject_id"].to_numpy(dtype="int64")
        for s in SPLITS
    }
    clips = pq.read_table(split_dir / "clips.parquet").to_pandas()
    clips["subject_id"] = clips["subject_id"].astype("Int64")
    return SplitManifest(
        split_dir, int(meta["split_seed"]), float(meta["val_fraction"]), subjects, clips
    )


def role_counts(clips: pd.DataFrame) -> dict[str, int]:
    """Number of clips per role (all roles, zero-filled)."""
    counts = clips["role"].value_counts()
    return {role.value: int(counts.get(role.value, 0)) for role in ClipRole}


# ----- ECHOVIEW view-classification table loading ----------------------------------------------
PROB_PREFIX = "prob_"


def mimic_dicom_relpath(subject_id: int, study_id: int, image: str) -> str:
    """Relative DICOM path inside MIMIC-IV-ECHO (``files/p10/p10000001/s10000001/<image>``).

    The ``files/pNN/`` level groups patients by the leading digits of the subject id; the
    reader re-resolves that level with a glob when the computed directory does not exist.
    """
    return f"files/p{int(subject_id) // 1_000_000}/p{int(subject_id)}/s{int(study_id)}/{image}"


def prob_columns(df: pd.DataFrame) -> list[str]:
    """``prob_*`` columns in file order; raises when any of the 23 expected keys is missing."""
    cols = [c for c in df.columns if c.startswith(PROB_PREFIX)]
    missing = sorted(set(zhang_mapping.ECHOVIEW_KEYS) - {c.removeprefix(PROB_PREFIX) for c in cols})
    if missing:
        raise ValueError(f"ECHOVIEW table lacks probability columns: {missing}")
    extra = sorted({c.removeprefix(PROB_PREFIX) for c in cols} - set(zhang_mapping.ECHOVIEW_KEYS))
    if extra:
        raise ValueError(f"ECHOVIEW table has unexpected probability columns: {extra}")
    return cols


def load_echoview(csv_path: Path | str, study_list_path: Path | str | None = None) -> pd.DataFrame:
    """Return one row per ECHOVIEW video with identifiers, hard label and subject id.

    Columns: ``row_id`` (CSV index), ``image``, ``study_id``, ``instance_seq``, ``label``
    (hard label = argmax), ``confidence`` (its probability), ``subject_id`` (``Int64`` with
    ``<NA>`` when the study list is missing or does not list the study), the 23 ``prob_*``
    columns. No role or split is assigned here (see the split functions above).
    """
    df = pd.read_csv(csv_path, index_col=0)
    if "image" not in df.columns:
        raise ValueError("ECHOVIEW table has no 'image' column")
    probs = prob_columns(df)
    parts = df["image"].str.removesuffix(".dcm").str.split("_", expand=True)
    if parts.shape[1] != 2:
        raise ValueError("unexpected 'image' format; expected '<study_id>_<instance_seq>.dcm'")
    out = pd.DataFrame(index=df.index)
    out.index.name = "row_id"
    out["image"] = df["image"].astype(str)
    out["study_id"] = pd.to_numeric(parts[0]).astype("int64")
    out["instance_seq"] = pd.to_numeric(parts[1]).astype("int64")
    label = df[probs].idxmax(axis=1).str.removeprefix(PROB_PREFIX)
    out["label"] = label.astype(str).to_numpy()
    out["confidence"] = df[probs].max(axis=1).astype(float).to_numpy()
    for c in probs:
        out[c] = df[c].astype(float).to_numpy()
    if study_list_path is not None:
        study_list = pd.read_csv(study_list_path, usecols=["study_id", "subject_id"])
        subject = out[["study_id"]].merge(
            study_list, on="study_id", how="left", validate="many_to_one"
        )
        out["subject_id"] = subject["subject_id"].astype("Int64").to_numpy()
    else:
        out["subject_id"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    if out["image"].duplicated().any():
        dup = int(out["image"].duplicated().sum())
        raise ValueError(f"{dup} duplicated image names in the ECHOVIEW table")
    return out.reset_index()


# ----- leakage guards --------------------------------------------------------------------------
class LeakageError(RuntimeError):
    """Training and validation data share a subject, or a dataset disagrees with its split."""


def assert_patient_disjoint(train_subjects, val_subjects) -> None:
    """Raise :class:`LeakageError` when the two subject sets intersect."""
    train = {str(s) for s in np.asarray(list(train_subjects)).tolist()}
    val = {str(s) for s in np.asarray(list(val_subjects)).tolist()}
    overlap = sorted(train & val)
    if overlap:
        raise LeakageError(f"{len(overlap)} subject(s) appear in both splits, e.g. {overlap[:5]}")


def assert_manifest_disjoint(manifest: SplitManifest) -> None:
    """Check the subject lists and the clip table of a manifest for leakage."""
    assert_patient_disjoint(manifest.subjects["train"], manifest.subjects["val"])
    clips = manifest.clips
    if clips.empty:
        raise LeakageError("split manifest has no clips")
    split_rows = clips[clips["role"].isin(SPLITS)]
    per_subject = split_rows.groupby("subject_id")["split"].nunique()
    mixed = per_subject[per_subject > 1]
    if not mixed.empty:
        raise LeakageError(f"{len(mixed)} subject(s) have clips in both splits")
    inconsistent = split_rows[split_rows["split"] != split_rows["role"]]
    if not inconsistent.empty:
        raise LeakageError(f"{len(inconsistent)} clip(s) have a role different from their split")


def assert_datasets_disjoint(train_entries, val_entries) -> None:
    """Raise :class:`LeakageError` when two datalists share a subject (or one is empty).

    Every entry carries its ``subject_id`` (MIMIC-IV-ECHO and CAMEO datalists alike).
    """
    train, val = list(train_entries), list(val_entries)
    if not train or not val:
        raise LeakageError("training and validation datasets must both be non-empty")
    assert_patient_disjoint(
        [entry["subject_id"] for entry in train], [entry["subject_id"] for entry in val]
    )
