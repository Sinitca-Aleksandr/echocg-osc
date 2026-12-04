import pytest

from echocg_osc.data.leakage import (
    LeakageError,
    assert_datasets_disjoint,
    assert_manifest_disjoint,
    assert_patient_disjoint,
)
from echocg_osc.data.mimic_echo import MimicEchoDataset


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
    from echocg_osc.data.splits import load_split_manifests

    assert_manifest_disjoint(load_split_manifests(split_dir))  # raises on leakage


def test_tampered_manifest_raises(split_dir):
    from echocg_osc.data.splits import load_split_manifests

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
