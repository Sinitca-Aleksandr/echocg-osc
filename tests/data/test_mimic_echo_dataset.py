import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from monai.data import CacheDataset, SmartCacheDataset

from echocg_osc.data import transforms as T
from echocg_osc.data.mimic_echo import (
    MimicEchoDataset,
    build_dataset,
    build_mimic_datalist,
    load_subject_splits,
    resolve_dicom_path,
)
from echocg_osc.taxonomy.views import VIEW9, view_index


def _index(ds, image: str) -> int:
    return next(i for i, e in enumerate(ds.datalist) if e["image"].endswith(image))


def test_raw_dataset_is_split_filtered_and_deterministic(corpus, split_dir):
    train = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train")
    val = MimicEchoDataset(corpus["mimic_root"], split_dir, split="val")
    assert len(train) == 9 and len(val) == 1
    assert train.skipped_missing == 0 and train.num_classes == 9 and train.classes == VIEW9
    item = train[0]
    assert isinstance(item, dict) and Path(item["image"]).is_file()
    assert set(item) >= {"image", "label", "subject_id", "view", "confidence"}
    keys = [(e["subject_id"], view_index(e["view"]), e["image"]) for e in train.datalist]
    assert keys == sorted(keys)
    assert not {e["subject_id"] for e in train.datalist} & {e["subject_id"] for e in val.datalist}


def test_label_is_none_without_a_trusted_confidence(corpus, split_dir):
    entries, _ = build_mimic_datalist(corpus["mimic_root"], split_dir, split="train")
    confidences = [e["confidence"] for e in entries]
    assert 0.5 <= min(confidences) and max(confidences) < 1.0
    for entry in entries:  # default threshold 0.9
        assert (entry["label"] is None) == (entry["confidence"] <= 0.9)
    median = float(np.median(confidences))
    half = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", prob_threshold=median)
    assert 0 < half.n_unlabelled < len(half)
    trusting = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", prob_threshold=None)
    assert trusting.n_unlabelled == 0
    assert [e["label"] for e in trusting.datalist] == [
        view_index(e["view"]) for e in trusting.datalist
    ]


def test_views_filter_and_subject_splits(corpus, split_dir):
    only_two = MimicEchoDataset(
        corpus["mimic_root"], split_dir, split="train", views=("a4c", "plax"), prob_threshold=None
    )
    assert {e["view"] for e in only_two.datalist} == {"a4c", "plax"}
    assert only_two.classes == ("a4c", "plax") and only_two.num_classes == 2
    splits = load_subject_splits(split_dir)
    assert set(splits) == {"train", "val"} and len(splits["train"]) == 5 and len(splits["val"]) == 1
    assert splits["train"] == sorted(splits["train"])


def test_missing_dicoms_are_skipped_with_one_warning(corpus, split_dir, tmp_path, capsys):
    root = tmp_path / "mimic"
    shutil.copytree(corpus["mimic_root"], root)
    (root / "files" / "p10" / "p10000001" / "s10000001" / "10000001_0001.dcm").unlink()
    ds = MimicEchoDataset(root, split_dir, split="train")
    assert ds.skipped_missing == 1 and len(ds) == 8
    err = capsys.readouterr().err
    assert err.count("warning") == 1 and "1 'train' clips skipped" in err


def test_resolve_dicom_path_reresolves_the_patient_level(corpus):
    root = corpus["mimic_root"]
    rel = "files/p10/p10000001/s10000001/10000001_0001.dcm"
    assert resolve_dicom_path(root, rel) == root / rel
    assert resolve_dicom_path(root, "files/p99/p10000001/s10000001/10000001_0001.dcm").is_file()
    with pytest.raises(FileNotFoundError):
        resolve_dicom_path(root, "files/p10/p10000001/s10000001/nope.dcm")


def test_build_dataset_train_caches_whole_clip_and_samples_windows(corpus, split_dir):
    ds = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="train",
        frames_per_clip=3,
        seed=0,
        num_workers=2,
        prob_threshold=None,
    )
    assert isinstance(ds, CacheDataset) and len(ds) == 9
    cached = ds._cache[0]  # everything before the first random transform
    assert cached["image"].dtype == torch.uint8 and cached["image"].shape[1:] == (224, 224)
    assert cached["image"].shape[0] >= 3
    clip, label = ds[0]
    assert clip.shape == (3, 224, 224) and clip.dtype == torch.float32
    assert 0.0 <= float(clip.min()) and float(clip.max()) <= 1.0
    assert label == view_index(ds.data.datalist[0]["view"])
    assert ds.data.n_unlabelled == 0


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


def test_val_is_fully_cached_and_keeps_none_labels(corpus, split_dir):
    ds = build_dataset(corpus["mimic_root"], split_dir, split="val", frames_per_clip=3)
    assert isinstance(ds._cache[0], tuple)  # nothing random: the whole chain is cached
    clip_a, label_a = ds[0]
    clip_b, label_b = ds[0]
    assert clip_a.shape == (3, 224, 224) and clip_a.dtype == torch.float32
    assert torch.equal(clip_a, clip_b) and label_a == label_b
    assert label_a is None  # the synthetic confidence is below 0.9


def test_windows_per_clip_stacks_evenly_spaced_windows(corpus, split_dir):
    ds = build_dataset(
        corpus["mimic_root"], split_dir, split="val", frames_per_clip=3, windows_per_clip=4
    )
    clip, _ = ds[0]  # the validation clip has 30 frames: window starts 0, 9, 18, 27
    assert clip.shape == (12, 224, 224)
    starts = T.SelectKFramesd("image", k=3, windows_per_clip=4).select(30)
    assert starts == [0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29]
    with pytest.raises(ValueError, match="only defined for val/test"):
        build_dataset(
            corpus["mimic_root"], split_dir, split="train", frames_per_clip=3, windows_per_clip=4
        )


def test_repeats_draw_several_windows_per_clip(corpus, split_dir):
    ds = build_dataset(
        corpus["mimic_root"], split_dir, split="train", frames_per_clip=3, repeats=3, augment=False
    )
    assert len(ds) == 27 and ds.repeats == 3
    idx = _index(ds.base.data, "10000005_0001.dcm")
    assert ds[idx][1] == ds[idx + 9][1] == ds[idx + 18][1]  # the same clip three times


def test_smart_cache_swaps_clips_between_epochs(corpus, split_dir):
    ds = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="train",
        frames_per_clip=3,
        cache_num=6,
        replace_rate=0.34,
        num_workers=2,
        num_replace_workers=2,
        augment=False,
    )
    assert isinstance(ds, SmartCacheDataset) and len(ds) == 6
    ds.start()
    first = {it["image_meta_dict"]["filename_or_obj"] for it in ds._cache}
    ds.update_cache()
    second = {it["image_meta_dict"]["filename_or_obj"] for it in ds._cache}
    ds.shutdown()
    assert len(first) == 6 and first != second


def test_short_clips_are_tiled_to_k_frames(corpus, split_dir):
    ds = build_dataset(
        corpus["mimic_root"], split_dir, split="train", frames_per_clip=3, augment=False
    )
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
    raw = MimicEchoDataset(corpus["mimic_root"], split_dir, split="val", prob_threshold=None)
    ds = build_dataset(corpus["mimic_root"], split_dir, split="val", raw=raw, frames_per_clip=3)
    assert ds.data is raw and len(ds) == 1 and ds.data.n_unlabelled == 0


def test_invalid_split_is_rejected(corpus, split_dir):
    with pytest.raises(ValueError, match="split"):
        build_dataset(corpus["mimic_root"], split_dir, split="training")
