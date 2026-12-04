import pandas as pd
import pytest

from echocg_osc.mimic_echo import MimicEchoDataset
from echocg_osc.splits import (
    SPLIT_NAME,
    LeakageError,
    assert_datasets_disjoint,
    assert_manifest_disjoint,
    assert_patient_disjoint,
    assign_roles_and_splits,
    build_split_manifests,
    load_echoview,
    load_split_manifests,
    mimic_dicom_relpath,
    prob_columns,
    role_counts,
)
from echocg_osc.taxonomy import ClipRole


def _clips(corpus) -> pd.DataFrame:
    return load_echoview(corpus["csv"], corpus["study_list"])


def test_load_echoview_joins_subjects_and_labels(corpus):
    clips = _clips(corpus)
    assert len(clips) == 15
    assert {
        "row_id",
        "image",
        "study_id",
        "instance_seq",
        "subject_id",
        "label",
        "confidence",
    } <= set(clips.columns)
    assert len(prob_columns(clips)) == 23
    assert clips["subject_id"].isna().sum() == 2
    row = clips[clips["image"] == "10000002_0002.dcm"].iloc[0]
    assert row["study_id"] == 10000002 and row["instance_seq"] == 2 and row["label"] == "psax_az"
    assert 0.5 <= row["confidence"] <= 1.0 and row["confidence"] == pytest.approx(
        row[f"prob_{row['label']}"]
    )
    assert clips["confidence"].between(0, 1).all()


def test_load_echoview_without_study_list_marks_every_subject_missing(corpus):
    clips = load_echoview(corpus["csv"], None)
    assert clips["subject_id"].isna().all()


def test_mimic_relpath_layout():
    assert mimic_dicom_relpath(10000001, 10000001, "10000001_0001.dcm") == (
        "files/p10/p10000001/s10000001/10000001_0001.dcm"
    )
    assert mimic_dicom_relpath(19999999, 19999999, "x.dcm").startswith("files/p19/p19999999/")


def test_roles_follow_labels_and_subjects(corpus):
    clips = assign_roles_and_splits(_clips(corpus), split_seed=0, val_fraction=0.2)
    counts = role_counts(clips)
    assert counts == {
        "train": 10,
        "val": 3,
        "excluded_no_subject": 2,
    }
    by_image = clips.set_index("image")
    assert by_image.loc["10000001_0001.dcm", "view9"] == "a4c"
    assert by_image.loc["10000001_0002.dcm", "view9"] == "plax"
    assert by_image.loc["10000002_0001.dcm", "view9"] == "a2c"
    assert by_image.loc["10000003_0001.dcm", "view9"] == "s4c"
    # no subject id -> excluded whatever the label (a2c is a nine-view label)
    assert by_image.loc["10000008_0001.dcm", "role"] == ClipRole.EXCLUDED_NO_SUBJECT
    assert by_image.loc["10000008_0002.dcm", "role"] == ClipRole.EXCLUDED_NO_SUBJECT
    assert pd.isna(by_image.loc["10000008_0001.dcm", "dicom_relpath"])
    # reserved unknowns are annotated clips like any other: they follow their subject's split
    assert by_image.loc["10000003_0003.dcm", "role"] == by_image.loc["10000003_0001.dcm", "role"]
    assert by_image.loc["10000003_0003.dcm", "split"] == by_image.loc["10000003_0001.dcm", "split"]
    assert by_image.loc["10000003_0001.dcm", "role"] == "val"  # seed 0 puts subject 10000003 in val
    assert by_image.loc["10000006_0001.dcm", "role"] in {"train", "val"}
    assert by_image.loc["10000001_0001.dcm", "dicom_relpath"].endswith("10000001_0001.dcm")


def test_split_is_patient_level_and_covers_all_annotated_clips(corpus):
    manifest = build_split_manifests(_clips(corpus), corpus["mimic_root"].parent / "s1", 0, 0.2)
    assert set(manifest.subjects["train"]) | set(manifest.subjects["val"]) == {
        10000001,
        10000002,
        10000003,
        10000004,
        10000005,
        10000006,
        10000007,
    }
    assert not set(manifest.subjects["train"]) & set(manifest.subjects["val"])
    assert len(manifest.subjects["val"]) == 1
    split_rows = manifest.clips[manifest.clips["role"].isin(["train", "val"])]
    assert (split_rows["split"] == split_rows["role"]).all()
    assert len(split_rows) == 13  # every annotated clip with a subject, reserved ones included
    train = manifest.annotated_clips("train")
    val = manifest.annotated_clips("val")
    assert len(train) == 10 and len(val) == 3
    assert not set(train["subject_id"]) & set(val["subject_id"])


def test_manifests_are_byte_identical_on_rerun(corpus, tmp_path):
    clips = _clips(corpus)
    a = build_split_manifests(clips, tmp_path / "a", 0, 0.2)
    b = build_split_manifests(clips, tmp_path / "b", 0, 0.2)
    for name in ("clips.parquet", "subjects.train.csv", "subjects.val.csv", "split.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    for split in ("train", "val"):
        assert (a.subjects[split] == b.subjects[split]).all()


def test_split_changes_with_seed(corpus):
    clips = _clips(corpus)
    val_sets = {
        tuple(
            sorted(assign_roles_and_splits(clips, seed, 0.2).query("role == 'val'")["subject_id"])
        )
        for seed in range(6)
    }
    assert len(val_sets) > 1


def test_round_trip_through_disk(corpus, tmp_path):
    manifest = build_split_manifests(_clips(corpus), tmp_path / SPLIT_NAME, 3, 0.4)
    loaded = load_split_manifests(tmp_path / SPLIT_NAME)
    assert loaded.split_seed == 3 and loaded.val_fraction == 0.4
    assert (loaded.subjects["train"] == manifest.subjects["train"]).all()
    assert len(loaded.clips) == len(manifest.clips)
    assert loaded.clips["role"].tolist() == manifest.clips["role"].tolist()


def test_degenerate_split_is_rejected(corpus):
    with pytest.raises(ValueError, match="empty split"):
        assign_roles_and_splits(_clips(corpus), 0, 0.01)


# ----- leakage guards --------------------------------------------------------------------------
@pytest.fixture
def raw_pair(corpus, split_dir):
    root = corpus["mimic_root"]
    return (
        MimicEchoDataset(root, split_dir, split="train"),
        MimicEchoDataset(root, split_dir, split="val"),
    )


def test_disjoint_subject_sets_pass():
    assert_patient_disjoint([1, 2, 3], [4, 5])
    assert_patient_disjoint([], [])
    assert_patient_disjoint(["a"], ["b"])


def test_intersection_raises():
    with pytest.raises(LeakageError, match="both splits"):
        assert_patient_disjoint([1, 2, 3], [3, 4])
    with pytest.raises(LeakageError, match="both splits"):
        assert_patient_disjoint(["s1"], ["s1"])


def test_manifest_disjoint(split_dir):
    assert_manifest_disjoint(load_split_manifests(split_dir))  # raises on leakage


def test_tampered_manifest_raises(split_dir):
    manifest = load_split_manifests(split_dir)
    clips = manifest.clips.copy()
    clips.loc[clips["role"] == "val", "split"] = "train"
    tampered = type(manifest)(
        manifest.directory, manifest.split_seed, manifest.val_fraction, manifest.subjects, clips
    )
    with pytest.raises(LeakageError, match="role different"):
        assert_manifest_disjoint(tampered)
    clips = manifest.clips.copy()
    dual = clips["subject_id"].iloc[0]
    clips.loc[clips["subject_id"] == dual, "split"] = "val"
    clips.loc[clips.index[0], "split"] = "train"
    mixed = type(manifest)(
        manifest.directory, manifest.split_seed, manifest.val_fraction, manifest.subjects, clips
    )
    with pytest.raises(LeakageError, match="both splits"):
        assert_manifest_disjoint(mixed)


def test_datasets_of_one_split_pass(raw_pair):
    train, val = raw_pair
    assert assert_datasets_disjoint(train.datalist, val.datalist) is None


def test_datasets_sharing_a_subject_are_rejected(raw_pair):
    train, val = raw_pair
    contaminated = list(val.datalist) + [dict(train.datalist[0])]
    with pytest.raises(LeakageError, match="both splits"):
        assert_datasets_disjoint(train.datalist, contaminated)
    with pytest.raises(LeakageError, match="non-empty"):
        assert_datasets_disjoint([], val.datalist)
    with pytest.raises(LeakageError, match="non-empty"):
        assert_datasets_disjoint(train.datalist, [])
