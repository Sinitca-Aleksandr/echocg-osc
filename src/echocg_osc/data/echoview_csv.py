"""Loading of the ECHOVIEW view-classification table joined with the MIMIC-IV-ECHO study list."""

from pathlib import Path

import pandas as pd

from echocg_osc.taxonomy import zhang_mapping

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
    columns. No role or split is assigned here (see :mod:`echocg_osc.data.splits`).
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
