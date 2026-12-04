"""Leakage guards: no subject may appear in both splits, and datasets must match their split."""

import numpy as np

from echocg_osc.data.splits import SPLITS, SplitManifest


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
    per_subject = clips[clips["role"].isin(SPLITS)].groupby("subject_id")["split"].nunique()
    mixed = per_subject[per_subject > 1]
    if not mixed.empty:
        raise LeakageError(f"{len(mixed)} subject(s) have clips in both splits")
    nine = clips[clips["role"].isin(SPLITS)]
    inconsistent = nine[nine["split"] != nine["role"]]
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
