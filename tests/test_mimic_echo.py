import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from monai.data import Dataset as MonaiDataset
from monai.data import PersistentDataset
from monai.transforms import RandCoarseDropoutd

from echocg_osc import mimic_echo
from echocg_osc import transforms as T
from echocg_osc.mimic_echo import (
    LABEL_SPACE_CLASSES,
    MimicEchoDataset,
    build_dataset,
    build_mimic_datalist,
    default_index_path,
    labelled_entries,
    load_checksums,
    load_subject_splits,
    parse_image_name,
    parse_sha256sums,
    scan_dicom_index,
    seeded_subset,
    subset_of,
)
from echocg_osc.taxonomy import ECHOVIEW_KEYS, RESERVED_UNKNOWN, VIEW9, echoview_index, view_index
from echocg_osc.train import prepare_batch_on_device
from tests.helpers import dicom_relpath, write_checksums


def _index(ds, image: str) -> int:
    return next(i for i, e in enumerate(ds.datalist) if e["image"].endswith(image))


# ----- local DICOM index -----------------------------------------------------------------------
def test_parse_image_name():
    assert parse_image_name("10000001_0001.dcm") == (10000001, 1)
    assert parse_image_name("10000099_0012.DCM") == (10000099, 12)
    assert parse_image_name("thumbnail.dcm") is None
    assert parse_image_name("10000001_0001.png") is None


def test_scan_dicom_index_parses_names_and_counts_skips(corpus, tmp_path):
    cache = tmp_path / "index" / "dicom-index.parquet"
    # a missing cache is never scanned on one's own: the first build is asked for
    with pytest.raises(FileNotFoundError, match="no cached DICOM index"):
        scan_dicom_index(corpus["mimic_root"], cache)
    assert not cache.exists()
    index, counters = scan_dicom_index(corpus["mimic_root"], cache, build=True)
    assert counters == {"skipped_no_parse": 0, "skipped_no_subject": 3, "skipped_duplicate": 0}
    assert len(index) == 22  # 25 files on disk; subjects 10000008/10000010 miss the study list
    assert list(index.columns) == ["dicom_relpath", "study_id", "instance_seq", "subject_id"]
    row = index[index["dicom_relpath"].str.endswith("10000009_0001.dcm")].iloc[0]
    assert row["subject_id"] == 10000009  # from echo-study-list.csv, not from the directory
    assert row["study_id"] == 10000009 and row["instance_seq"] == 1
    assert cache.is_file()
    again, empty = scan_dicom_index(corpus["mimic_root"], cache)
    assert empty == {} and again.equals(index)


def test_scan_dicom_index_counts_unparsable_names(corpus, tmp_path):
    root = tmp_path / "mimic"
    shutil.copytree(corpus["mimic_root"], root)
    (root / "files" / "p10" / "p10000009" / "s10000009" / "thumbnail.dcm").write_bytes(b"")
    index, counters = scan_dicom_index(root, tmp_path / "i.parquet", refresh=True)
    assert counters["skipped_no_parse"] == 1 and len(index) == 22


def test_index_cache_is_used_until_refreshed(corpus, tmp_path):
    root = tmp_path / "mimic"
    shutil.copytree(corpus["mimic_root"], root)
    cache = tmp_path / "i.parquet"
    scan_dicom_index(root, cache, build=True)
    new = root / "files" / "p10" / "p10000009" / "s10000009" / "10000009_0003.dcm"
    new.write_bytes(b"")
    stale, _ = scan_dicom_index(root, cache)
    assert len(stale) == 22  # cache hit: the new file is invisible
    fresh, _ = scan_dicom_index(root, cache, refresh=True)
    assert len(fresh) == 23 and fresh["dicom_relpath"].str.endswith("10000009_0003.dcm").any()


def test_datasets_share_the_per_root_index_cache(corpus, split_dir):
    MimicEchoDataset(corpus["mimic_root"], split_dir, split="train")
    assert default_index_path(split_dir, corpus["mimic_root"]).is_file()


# ----- SHA256SUMS verification -----------------------------------------------------------------
def test_load_checksums_parses_sha256sum_format(tmp_path):
    text = (
        "\ufeff"
        f"{'a' * 64}  files/p10/p10000001/s10000001/10000001_0001.dcm\r\n"
        f"{'b' * 64}\tfiles/x.dcm\n"
        f"{'c' * 64} *files/y.dcm\n"
        "garbage\n"
        "\n"
        f"{'D' * 64}  odd\\rel\\NAME.dcm\n"
    )
    assert parse_sha256sums(text) == {
        "files/p10/p10000001/s10000001/10000001_0001.dcm": "a" * 64,
        "files/x.dcm": "b" * 64,
        "files/y.dcm": "c" * 64,
        "odd/rel/NAME.dcm": "d" * 64,
    }
    (tmp_path / "SHA256SUMS.txt").write_text(f"{'e' * 64}  one two.dcm\n", encoding="utf-8")
    assert load_checksums(tmp_path) == {"one two.dcm": "e" * 64}
    assert load_checksums(tmp_path / "missing") == {}


def test_scan_skips_corrupt_files_with_warning(corpus, split_dir, tmp_path, capsys):
    root = tmp_path / "mimic"
    shutil.copytree(corpus["mimic_root"], root)
    write_checksums(root)
    victim = root / "files" / "p10" / "p10000001" / "s10000001" / "10000001_0001.dcm"
    victim.write_bytes(b"corrupt")  # the annotated a4c clip of train subject 10000001
    index, counters = scan_dicom_index(root, tmp_path / "i.parquet", refresh=True)
    assert counters["skipped_corrupt"] == 1 and counters["unverified"] == 0 and len(index) == 21
    err = capsys.readouterr().err
    assert err.count("warning") == 1
    assert "SHA256SUMS.txt mismatch" in err and "10000001_0001.dcm" in err
    entries, datalist_counters = build_mimic_datalist(
        root, split_dir, split="train", refresh_index=True
    )
    assert len(entries) == 17
    assert datalist_counters["skipped_corrupt"] == 1 and datalist_counters["skipped_missing"] == 1
    err = capsys.readouterr().err
    assert "1 corrupt" in err


def test_unlisted_files_are_kept_and_counted(corpus, tmp_path, capsys):
    root = tmp_path / "mimic"
    shutil.copytree(corpus["mimic_root"], root)
    unlisted = dicom_relpath({"subject": 10000009, "study": 10000009, "seq": 1})
    write_checksums(root, skip=(unlisted,))
    index, counters = scan_dicom_index(root, tmp_path / "i.parquet", refresh=True)
    assert counters["unverified"] == 1 and counters["skipped_corrupt"] == 0
    assert len(index) == 22 and index["dicom_relpath"].eq(unlisted).any()
    assert capsys.readouterr().err == ""  # kept files are not warned about by the scan


def test_unreadable_file_is_skipped_as_corrupt_and_retried(corpus, tmp_path, monkeypatch):
    root = tmp_path / "mimic"
    shutil.copytree(corpus["mimic_root"], root)
    write_checksums(root)
    cache, sums_cache = tmp_path / "i.parquet", tmp_path / "verdicts.parquet"
    victim = "files/p10/p10000001/s10000001/10000001_0001.dcm"
    real_sha = mimic_echo._sha256_file

    def flaky_sha(path):  # simulates a network share hiccup on one file
        if Path(path).relative_to(root).as_posix() == victim:
            raise OSError(22, "Invalid argument")
        return real_sha(path)

    monkeypatch.setattr(mimic_echo, "_sha256_file", flaky_sha)
    index, counters = scan_dicom_index(root, cache, checksum_cache_path=sums_cache, build=True)
    assert counters["skipped_corrupt"] == 1 and len(index) == 21
    verdicts = pd.read_parquet(sums_cache)
    assert len(verdicts) == 21 and not verdicts["relpath"].eq(victim).any()  # verdict not cached

    def healed_sha(path):
        return real_sha(path)

    monkeypatch.setattr(mimic_echo, "_sha256_file", healed_sha)
    index, counters = scan_dicom_index(root, cache, refresh=True, checksum_cache_path=sums_cache)
    assert counters == {
        "skipped_no_parse": 0,
        "skipped_no_subject": 3,
        "skipped_duplicate": 0,
        "skipped_corrupt": 0,
        "unverified": 0,
    }
    assert len(index) == 22  # the retried file healed into the index on the next scan


def test_verification_cache_reuses_verdicts_and_catches_changes(corpus, tmp_path, monkeypatch):
    root = tmp_path / "mimic"
    shutil.copytree(corpus["mimic_root"], root)
    write_checksums(root)
    cache, sums_cache = tmp_path / "i.parquet", tmp_path / "verdicts.parquet"
    calls: list[str] = []
    real_sha = mimic_echo._sha256_file

    def spy(path):
        calls.append(Path(path).name)
        return real_sha(path)

    monkeypatch.setattr(mimic_echo, "_sha256_file", spy)
    scan_dicom_index(root, cache, checksum_cache_path=sums_cache, build=True)
    assert len(calls) == 22  # first scan hashes every indexed file once
    scan_dicom_index(root, cache, refresh=True, checksum_cache_path=sums_cache)
    assert len(calls) == 22  # unchanged files reuse the cached verdicts: zero hash calls
    victim = root / "files" / "p10" / "p10000001" / "s10000001" / "10000001_0001.dcm"
    victim.write_bytes(b"corrupt")  # new size -> exactly this file is re-hashed and dropped
    index, counters = scan_dicom_index(root, cache, refresh=True, checksum_cache_path=sums_cache)
    assert len(calls) == 23 and calls.count("10000001_0001.dcm") == 2
    assert counters["skipped_corrupt"] == 1 and len(index) == 21
    assert sums_cache.is_file()


# ----- raw dataset -----------------------------------------------------------------------------
def test_raw_dataset_is_split_by_subject_and_deterministic(corpus, split_dir):
    train = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train")
    val = MimicEchoDataset(corpus["mimic_root"], split_dir, split="val")
    assert len(train) == 18 and len(val) == 4
    assert train.classes == VIEW9 and train.num_classes == 9
    assert not {e["subject_id"] for e in train.datalist} & {e["subject_id"] for e in val.datalist}
    item = train[0]
    assert isinstance(item, dict) and Path(item["image"]).is_file()
    assert set(item) >= {
        "image",
        "label",
        "subject_id",
        "view",
        "confidence",
        "echoview",
        "view9",
        "annotated",
    }
    again = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train")
    assert again.datalist == train.datalist
    keys = [
        (e["subject_id"], view_index(e["view"]) if e["view"] is not None else -1, e["image"])
        for e in train.datalist
    ]
    assert keys == sorted(keys)


def test_limit_samples_a_reproducible_subset_of_the_datalist(corpus, split_dir):
    full = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train")
    limited = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", limit=6)
    again = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", limit=6)
    other_seed = MimicEchoDataset(
        corpus["mimic_root"], split_dir, split="train", limit=6, limit_seed=7
    )
    assert len(limited) == 6
    assert limited.datalist == again.datalist
    full_images = {e["image"] for e in full.datalist}
    assert {e["image"] for e in limited.datalist} <= full_images
    assert {e["image"] for e in other_seed.datalist} <= full_images


def test_limit_none_or_too_large_keeps_the_full_datalist(corpus, split_dir):
    full = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train")
    unbounded = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", limit=None)
    too_large = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", limit=10_000)
    assert unbounded.datalist == full.datalist
    assert too_large.datalist == full.datalist


def test_seeded_subset_is_what_the_raw_limit_draws(corpus, split_dir):
    full = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train")
    subset = seeded_subset(full.datalist, 6, 3)
    assert (
        subset
        == MimicEchoDataset(
            corpus["mimic_root"], split_dir, split="train", limit=6, limit_seed=3
        ).datalist
    )
    assert seeded_subset(full.datalist, None, 0) is full.datalist
    assert seeded_subset(full.datalist, 10_000, 0) is full.datalist  # not binding
    assert len(full) == 18  # the original is untouched


def test_subject_splits_come_from_the_manifests(corpus, split_dir):
    splits = load_subject_splits(split_dir)
    assert set(splits) == {"train", "val"} and len(splits["train"]) == 6 and len(splits["val"]) == 1
    assert splits["val"] == [10000003]  # seed 0
    assert splits["train"] == sorted(splits["train"])


def test_unannotated_clips_follow_their_subjects_split(corpus, split_dir):
    train = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train")
    val = MimicEchoDataset(corpus["mimic_root"], split_dir, split="val")
    train_unann = {Path(e["image"]).name for e in train.datalist if not e["annotated"]}
    val_unann = {Path(e["image"]).name for e in val.datalist if not e["annotated"]}
    assert train_unann == {
        "10000001_0090.dcm",
        "10000002_0090.dcm",
        "10000004_0090.dcm",
        "10000005_0090.dcm",
        "10000006_0090.dcm",
        "10000007_0090.dcm",
        "10000009_0001.dcm",  # a subject outside ECHOVIEW: trained on, never validated on
        "10000009_0002.dcm",
    }
    assert val_unann == {"10000003_0090.dcm"}  # the unannotated clip of a val subject -> val
    entry = next(e for e in train.datalist if Path(e["image"]).name == "10000009_0001.dcm")
    assert entry["label"] is None and entry["confidence"] is None
    assert entry["echoview"] is None and entry["view9"] is None
    assert entry["subject_id"] == 10000009


def test_label_is_none_without_a_trusted_confidence(corpus, split_dir):
    entries, counters = build_mimic_datalist(
        corpus["mimic_root"], split_dir, split="train", refresh_index=True
    )
    assert counters["skipped_missing"] == 0 and counters["skipped_no_subject"] == 3
    named = [e for e in entries if e["annotated"] and e["view9"] is not None]
    assert all((e["label"] is None) == (e["confidence"] <= 0.9) for e in named)  # threshold 0.9
    median = float(np.median([e["confidence"] for e in named]))
    half = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", prob_threshold=median)
    assert 0 < half.n_unlabelled < len(half)
    trusting = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", prob_threshold=None)
    labelled = [e for e in trusting.datalist if e["label"] is not None]
    assert len(labelled) == 8 and trusting.n_unlabelled == 10  # 2 reserved + 8 label-free clips
    assert all(e["label"] == view_index(e["view9"]) for e in labelled)


def test_views_filter_limits_supervised_classes_and_keeps_unlabelled(corpus, split_dir):
    only_two = MimicEchoDataset(
        corpus["mimic_root"], split_dir, split="train", views=("a4c", "plax"), prob_threshold=None
    )
    named = {e["view"] for e in only_two.datalist if e["view"] is not None}
    assert named == {"a4c", "plax"}
    assert any(e["view"] is None for e in only_two.datalist)  # label-free clips are always kept
    ev = MimicEchoDataset(
        corpus["mimic_root"],
        split_dir,
        split="train",
        views=("a2c_laocc",),
        label_space="echoview",
        prob_threshold=None,
    )
    assert ev.classes == ("a2c_laocc",) and ev.num_classes == 1
    assert {e["view"] for e in ev.datalist if e["view"] is not None} == {"a2c_laocc"}
    with pytest.raises(ValueError, match="label space"):
        MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", views=("a5c",))


def test_echoview_space_labels_every_known_class_except_reserved(corpus, split_dir):
    ds = MimicEchoDataset(
        corpus["mimic_root"], split_dir, split="train", label_space="echoview", prob_threshold=None
    )
    assert ds.classes == tuple(ECHOVIEW_KEYS) and ds.num_classes == 23
    for entry in ds.datalist:
        if not entry["annotated"] or entry["echoview"] in RESERVED_UNKNOWN:
            assert entry["label"] is None  # reserved unknowns are never supervised
        else:
            assert entry["label"] == echoview_index(entry["echoview"])
    reserved = [e for e in ds.datalist if e["echoview"] in RESERVED_UNKNOWN]
    assert {e["echoview"] for e in reserved} == {"a5c", "rvinf"}  # the train split's reserved keys
    assert {e["view9"] for e in reserved} == {None}


def test_label_spaces():
    assert LABEL_SPACE_CLASSES["view9"] == VIEW9
    assert LABEL_SPACE_CLASSES["echoview"] == tuple(ECHOVIEW_KEYS)
    assert len(VIEW9) == 9 and len(ECHOVIEW_KEYS) == 23


def test_missing_dicoms_are_skipped_with_one_warning(corpus, split_dir, tmp_path, capsys):
    root = tmp_path / "mimic"
    shutil.copytree(corpus["mimic_root"], root)
    (root / "files" / "p10" / "p10000001" / "s10000001" / "10000001_0001.dcm").unlink()
    ds = MimicEchoDataset(root, split_dir, split="train", refresh_index=True)
    assert ds.skipped_missing == 1 and len(ds) == 17
    err = capsys.readouterr().err
    assert err.count("warning") == 1
    assert "4 'train' entries skipped (3 no_subject, 1 missing)" in err


def test_invalid_split_is_rejected(corpus, split_dir):
    with pytest.raises(ValueError, match="split"):
        build_dataset(corpus["mimic_root"], split_dir, split="training")


# ----- datasets ---------------------------------------------------------------------------------
def test_build_dataset_persistent_train_chain(corpus, split_dir, tmp_path):
    ds = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="train",
        frames_per_clip=3,
        seed=0,
        prob_threshold=None,
        cache_dir=tmp_path / "cache",
    )
    assert isinstance(ds, T.PersistentClipDataset) and len(ds) == 18
    idx = _index(ds.data, "10000001_0001.dcm")  # the a4c clip of subject 10000001
    clip, label = ds[idx]
    assert clip.shape == (3, 224, 224) and clip.dtype == torch.float32
    assert 0.0 <= float(clip.min()) and float(clip.max()) <= 1.0
    assert label == view_index(ds.data.datalist[idx]["view"]) == view_index("a4c")
    files = list((tmp_path / "cache").rglob("*.pt"))
    assert 0 < len(files) < 18  # only the accessed clips are computed (filled on first use)


def test_build_dataset_persistent_cache_serves_without_the_dicom(corpus, split_dir, tmp_path):
    """A val item accessed once is served by the cache file even after the DICOM is gone."""
    root = tmp_path / "mimic"
    shutil.copytree(corpus["mimic_root"], root)
    ds = build_dataset(
        root,
        split_dir,
        split="val",
        frames_per_clip=3,
        with_mask=True,
        windows_per_clip=2,
        prob_threshold=None,
        cache_dir=tmp_path / "cache",
        refresh_index=True,  # the copied root has no index cache of its own
    )
    first = ds[0]
    for entry in ds.data.datalist:
        Path(entry["image"]).unlink()
    again = ds[0]  # a cache hit, the DICOM is gone
    assert torch.equal(again["image"], first["image"])
    assert torch.equal(again["mask"], first["mask"]) and again["label"] == first["label"]


def test_train_window_is_random_and_reproducible(corpus, split_dir):
    def windows(ds):
        idx = _index(ds.data, "10000005_0001.dcm")  # 25 frames
        return [ds[idx][0] for _ in range(20)]

    def make(seed):
        return build_dataset(
            corpus["mimic_root"],
            split_dir,
            split="train",
            frames_per_clip=3,
            seed=seed,
            augment=False,
        )

    seq_a = windows(make(7))
    assert all(torch.equal(x, y) for x, y in zip(seq_a, windows(make(7)), strict=True))
    assert any(not torch.equal(x, y) for x, y in zip(seq_a, windows(make(8)), strict=True))
    assert len({tuple(x.flatten().tolist()) for x in seq_a}) > 1


def test_scale_on_device_hands_out_what_the_chain_computes(corpus, split_dir):
    """The train chain with ``scale_on_device``: uint8 windows that the batch preparation
    scales to the floats the chain computes on the training thread."""
    kwargs = dict(
        split="train",
        frames_per_clip=3,
        image_size=32,
        with_mask=True,
        augment=False,
        seed=0,
        prob_threshold=None,
    )
    chain = build_dataset(corpus["mimic_root"], split_dir, **kwargs)
    fast = build_dataset(corpus["mimic_root"], split_dir, scale_on_device=True, **kwargs)
    args = (torch.zeros(3), torch.ones(3), torch.device("cpu"), 3)
    for index in range(len(chain)):
        want_item, item = chain[index], fast[index]  # one seed: the same frames
        assert item["image"].dtype == torch.uint8 and want_item["image"].dtype == torch.float32
        want = prepare_batch_on_device(T.collate_cine_batches([want_item]), *args, k=3)
        got = prepare_batch_on_device(T.collate_cine_batches([item]), *args, k=3)
        assert torch.equal(got.target, want.target) and torch.equal(got.x, want.x)
        assert torch.equal(got.mask, want.mask) and got.labels == want.labels
    with pytest.raises(ValueError, match="scale_on_device"):
        build_dataset(
            corpus["mimic_root"], split_dir, split="val", with_mask=True, scale_on_device=True
        )
    with pytest.raises(ValueError, match="scale_on_device"):
        build_dataset(
            corpus["mimic_root"], split_dir, split="train", with_mask=False, scale_on_device=True
        )


def test_coarse_dropout_hands_the_encoder_input_copy(corpus, split_dir, monkeypatch):
    """``coarse_dropout=True``: the scale-on-device train items carry a raw uint8 input copy
    whose dropped regions are filled with 0; the image stays the exact target."""
    # one hole = the whole frame: the geometry is read from the constants at build time (the
    # d-wrapper does not forward later attribute changes to its inner dropper)
    monkeypatch.setattr(T, "TRAIN_DROPOUT_HOLES", (1, None))
    monkeypatch.setattr(T, "TRAIN_DROPOUT_SPATIAL_SIZE", (32, None))
    ds = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="train",
        frames_per_clip=3,
        image_size=32,
        with_mask=True,
        augment=False,
        coarse_dropout=True,
        scale_on_device=True,
        seed=0,
        prob_threshold=None,
    )
    dropout = next(t for t in ds.transform.transforms if isinstance(t, RandCoarseDropoutd))
    dropout.prob = 1  # force the dropout (the gate is random at the default 0.5)
    item = ds[0]
    assert item["image"].dtype == torch.uint8 and item[T.AUG_INPUT_KEY].dtype == torch.uint8
    assert item[T.AUG_INPUT_KEY].shape == item["image"].shape == (3, 32, 32)
    assert (item[T.AUG_INPUT_KEY] == 0).all() and item["image"].max() > 0
    with pytest.raises(ValueError, match="coarse_dropout needs the mask chain"):
        build_dataset(
            corpus["mimic_root"],
            split_dir,
            split="train",
            with_mask=False,
            coarse_dropout=True,
            prob_threshold=None,
        )


def test_no_cache_chain_matches_the_persistent_chain(corpus, split_dir, tmp_path):
    val_cached = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="val",
        frames_per_clip=3,
        with_mask=True,
        windows_per_clip=2,
        cache_dir=tmp_path / "cache",
    )
    val_nocache = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="val",
        frames_per_clip=3,
        with_mask=True,
        windows_per_clip=2,
        cache_dir=None,
    )
    assert len(val_cached) == len(val_nocache) == 4
    for i in range(len(val_cached)):
        a, b = val_cached[i], val_nocache[i]
        assert torch.equal(a["image"], b["image"])
        assert torch.equal(a["mask"], b["mask"])
        assert a["label"] == b["label"]

    train_cached = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="train",
        frames_per_clip=3,
        with_mask=True,
        augment=False,
        seed=0,
        cache_dir=tmp_path / "cache",
    )
    train_nocache = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="train",
        frames_per_clip=3,
        with_mask=True,
        augment=False,
        seed=0,
        cache_dir=None,
    )
    for i in range(0, len(train_cached), 5):
        a, b = train_cached[i], train_nocache[i]  # both chains' first draws share the seed
        assert torch.equal(a["image"], b["image"])
        assert torch.equal(a["mask"], b["mask"])


def test_cache_dir_none_selects_a_plain_dataset(corpus, split_dir):
    ds = build_dataset(
        corpus["mimic_root"], split_dir, split="val", frames_per_clip=3, cache_dir=None
    )
    assert isinstance(ds, MonaiDataset) and not isinstance(ds, PersistentDataset)
    assert len(ds) == 4
    clip_a, label_a = ds[0]
    clip_b, label_b = ds[0]
    assert clip_a.shape == (3, 224, 224) and clip_a.dtype == torch.float32
    assert torch.equal(clip_a, clip_b) and label_a == label_b  # the val chain is deterministic


def test_val_is_fully_cached_and_keeps_none_labels(corpus, split_dir, tmp_path):
    ds = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="val",
        frames_per_clip=3,
        cache_dir=tmp_path / "cache",
    )
    clip_a, label_a = ds[0]  # nothing random: the whole chain, adapter included, is cached
    clip_b, label_b = ds[0]
    assert clip_a.shape == (3, 224, 224) and clip_a.dtype == torch.float32
    assert torch.equal(clip_a, clip_b) and label_a == label_b
    assert label_a is None  # the first val clip (a3c) has a synthetic confidence below 0.9


def test_windows_per_clip_stacks_evenly_spaced_windows(corpus, split_dir):
    ds = build_dataset(
        corpus["mimic_root"], split_dir, split="val", frames_per_clip=3, windows_per_clip=4
    )
    idx = _index(ds.data, "10000003_0090.dcm")  # the unannotated val clip has 30 frames
    clip, _ = ds[idx]
    assert clip.shape == (12, 224, 224)
    starts = T.SelectKFramesd("image", k=3, windows_per_clip=4).select(30)
    assert starts == [0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29]
    with pytest.raises(ValueError, match="only defined for val/test"):
        build_dataset(
            corpus["mimic_root"], split_dir, split="train", frames_per_clip=3, windows_per_clip=4
        )


def test_subset_of_and_labelled_entries(corpus, split_dir):
    raw = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", prob_threshold=None)
    labelled = labelled_entries(raw)
    assert len(labelled) == 8  # 2 reserved + 8 label-free clips stay out
    assert all(entry["label"] is not None for entry in labelled)
    without_a4c = labelled_entries(raw, exclude=("a4c",))
    assert len(without_a4c) == len(labelled) - 1
    assert all(entry["view"] != "a4c" for entry in without_a4c)
    subset = subset_of(raw, labelled)
    assert isinstance(subset, MimicEchoDataset) and len(subset) == len(labelled)
    assert subset.datalist == labelled
    assert subset.classes == raw.classes  # the classes and bookkeeping stay
    assert len(raw) == 18  # the original is untouched


def test_short_clips_are_tiled_to_k_frames(corpus, split_dir):
    ds = build_dataset(corpus["mimic_root"], split_dir, split="val", frames_per_clip=3)
    idx = _index(ds.data, "10000003_0002.dcm")  # two frames only
    clip, _ = ds[idx]
    assert clip.shape == (3, 224, 224) and torch.equal(clip[0], clip[2])  # tiled [a, b, a]


def test_with_mask_yields_aligned_dict_items(corpus, split_dir):
    ds = build_dataset(
        corpus["mimic_root"], split_dir, split="train", frames_per_clip=3, with_mask=True
    )
    idx = _index(ds.data, "10000001_0001.dcm")
    item = ds[idx]
    assert set(item) == {"image", "mask", "label"}
    assert item["image"].shape == (3, 224, 224) and item["mask"].dtype == torch.bool
    assert (
        item["image"][:, item["mask"]].mean() > 0.5
        and item["image"][:, ~item["mask"]].mean() < 0.05
    )


def test_raw_dataset_can_be_reused(corpus, split_dir):
    raw = MimicEchoDataset(corpus["mimic_root"], split_dir, split="val")
    ds = build_dataset(corpus["mimic_root"], split_dir, split="val", raw=raw, frames_per_clip=3)
    assert ds.data is raw and len(ds) == 4
