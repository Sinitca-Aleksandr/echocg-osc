"""Patient-level 80/20 split of the nine-view ECHOVIEW clips and its manifests.

No official partition exists for ECHOVIEW / MIMIC-IV-ECHO. Subjects that own at least one
nine-view clip are split once, at the patient level and with a fixed seed, into a training
set (``1 - val_fraction``) and a validation set (``val_fraction``). The validation set drives
hyper-parameter and checkpoint selection only; all test data come from external corpora.

Manifests (under the gitignored ``data/splits/mimic-nine-view/`` because they contain
subject identifiers):

* ``subjects.{train,val}.csv`` -- ``subject_id, n_clips`` of each split,
* ``clips.parquet`` -- every ECHOVIEW row with ``view9``, ``role`` and ``split``,
* ``split.json`` -- seeds and counts.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from echocg_osc.data.echoview_csv import mimic_dicom_relpath
from echocg_osc.taxonomy import zhang_mapping
from echocg_osc.taxonomy.views import RESERVED_UNKNOWN, ClipRole

SPLIT_NAME = "mimic-nine-view"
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

    def nine_view_clips(self, split: str) -> pd.DataFrame:
        """Clips with role *split* (train or val), i.e. the nine-view clips of that split."""
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        clips = self.clips
        mask = (clips["role"] == split) & (clips["split"] == split)
        return clips[mask].reset_index(drop=True)


def assign_roles_and_splits(
    clips: pd.DataFrame, split_seed: int, val_fraction: float
) -> pd.DataFrame:
    """Return a copy of *clips* with ``view9``, ``role``, ``split`` and ``dicom_relpath``.

    Roles: nine-view clips with a subject id are ``train`` or ``val`` by the split of their
    subject; clips without a subject id are ``excluded_no_subject`` whatever their label;
    ``a5c`` / ``rvinf`` / ``suprasternal`` / ``other`` are ``reserved_unknown`` (their
    subject's split is still recorded so later blocks can select leakage-free diagnostics);
    any other label is ``excluded_not_nine_view``.
    """
    clips = clips.copy()
    clips["view9"] = (
        clips["label"].astype(str).map(lambda k: zhang_mapping.ECHOVIEW_TO_VIEW9.get(k))
    )

    has_subject = clips["subject_id"].notna().to_numpy()
    is_nine = clips["view9"].notna().to_numpy()

    subjects = np.sort(clips.loc[is_nine & has_subject, "subject_id"].astype("int64").unique())
    if len(subjects) < 2:
        raise ValueError("need at least two subjects to build a patient-level split")
    order = np.random.default_rng(split_seed).permutation(len(subjects))
    n_val = int(np.floor(val_fraction * len(subjects)))
    if n_val == 0 or n_val == len(subjects):
        raise ValueError(
            f"val_fraction={val_fraction} leaves an empty split for {len(subjects)} subjects"
        )
    val_subjects = set(subjects[order[:n_val]].tolist())

    subject_all = clips["subject_id"]
    known_subject = subject_all.isin(subjects).to_numpy()
    in_val = subject_all.isin(val_subjects).to_numpy()
    split = pd.Series(pd.NA, index=clips.index, dtype="string")
    split[known_subject & in_val] = "val"
    split[known_subject & ~in_val] = "train"
    clips["split"] = split

    role = pd.Series(ClipRole.EXCLUDED_NOT_NINE_VIEW.value, index=clips.index, dtype="string")
    role[is_nine] = ClipRole.TRAIN.value
    role[is_nine & in_val] = ClipRole.VAL.value
    reserved = clips["label"].astype(str).isin(RESERVED_UNKNOWN).to_numpy()
    role[~is_nine & reserved] = ClipRole.RESERVED_UNKNOWN.value
    role[~has_subject] = ClipRole.EXCLUDED_NO_SUBJECT.value
    clips["role"] = role

    rel = pd.Series(pd.NA, index=clips.index, dtype="string")
    for i, (sid, study, image) in enumerate(
        zip(clips["subject_id"], clips["study_id"], clips["image"], strict=True)
    ):
        if pd.notna(sid):
            rel.iloc[i] = mimic_dicom_relpath(int(sid), int(study), str(image))
    clips["dicom_relpath"] = rel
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


def write_parquet(table: pa.Table, path: Path) -> None:
    """Write a parquet file without pandas metadata, so identical content gives identical bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(None), path, compression="zstd")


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
    """Number of clips per role (all five roles, zero-filled)."""
    counts = clips["role"].value_counts()
    return {role.value: int(counts.get(role.value, 0)) for role in ClipRole}
