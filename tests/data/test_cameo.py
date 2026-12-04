import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from monai.data import CacheDataset

from echocg_osc.data.cameo import VIEWS, CAMEODataset, build_datalist, build_dataset, load_split_csv
from echocg_osc.taxonomy.views import VIEW9_NAMES
from tests.helpers import draw_sector, frames_to_bytes, region_item, sector_geometry, write_dicom

SUBJECTS = {"sub_01": "train", "sub_02": "train", "sub_03": "test"}


def _write_cine(path: Path, n_frames: int) -> None:
    h, w = 32, 40
    geom = sector_geometry(h, w)
    base = draw_sector(h, w, geom["apex"], geom["radius"], geom["half"])
    frames = np.stack(
        [np.clip(base.astype(np.int16) + i % 3, 0, 255).astype(np.uint8) for i in range(n_frames)]
    )
    write_dicom(
        path,
        frames_to_bytes(frames, "YBR_FULL_422"),
        rows=h,
        cols=w,
        n_frames=n_frames,
        samples_per_pixel=3,
        photometric="YBR_FULL_422",
        regions=[region_item(geom["box"], apex=geom["apex"])],
    )


@pytest.fixture
def cameo(tmp_path) -> dict:
    """CAMEO-like tree (``<subject>/<view>/*.dcm``) with the committed split and manifest CSVs."""
    root = tmp_path / "cameo"
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    rows = []
    for subject in SUBJECTS:
        for view in VIEWS:
            rel = f"{subject}/{view}/{subject}_{view}.dcm"
            n = 6 + len(view) % 5
            _write_cine(root / rel, n)
            rows.append(
                {
                    "subject": subject,
                    "view": view,
                    "dicom_path": rel,
                    "frame_count": n,
                    "split": SUBJECTS[subject],
                }
            )
    rows.append(
        {
            "subject": "sub_01",
            "view": "A5C",
            "dicom_path": "sub_01/A5C/x.dcm",
            "frame_count": 9,
            "split": "train",
        }
    )
    rows.append(
        {
            "subject": "sub_03",
            "view": "A4C",
            "dicom_path": "sub_03/A4C/missing.dcm",
            "frame_count": 9,
            "split": "test",
        }
    )
    with open(artifacts / "split.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "split"])
        writer.writerows(sorted(SUBJECTS.items()))
    with open(artifacts / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"root": root, "split_csv": artifacts / "split.csv", "artifacts": artifacts}


def test_views_follow_the_shared_class_order():
    assert VIEWS == VIEW9_NAMES and len(VIEWS) == 9
    assert VIEWS[:4] == ("A2C", "A3C", "A4C", "PLAX") and VIEWS[-1] == "S4C"


def test_load_split_csv(cameo):
    assert load_split_csv(cameo["split_csv"]) == {"test": ["sub_03"], "train": ["sub_01", "sub_02"]}


def test_build_datalist_filters_split_views_and_missing_files(cameo, capsys):
    entries, skipped = build_datalist(cameo["root"], cameo["split_csv"], "train")
    assert len(entries) == 18 and skipped == 0  # A5C is not a designated view
    keys = [(e["subject_id"], e["label"]) for e in entries]
    assert keys == sorted(keys) and len(set(keys)) == 18
    assert {label for _, label in keys} == set(range(9))
    assert all(e["subject_id"] in {"sub_01", "sub_02"} for e in entries)
    assert all(Path(e["image"]).is_file() for e in entries)
    assert capsys.readouterr().err == ""
    entries, skipped = build_datalist(cameo["root"], cameo["split_csv"], "test")
    assert len(entries) == 9 and skipped == 1
    err = capsys.readouterr().err
    assert err.count("warning") == 1 and "1 'test' manifest entries skipped" in err
    assert sorted(e["label"] for e in entries) == list(range(9))
    two = build_datalist(cameo["root"], cameo["split_csv"], "train", views=("A2C", "S4C"))
    assert len(two[0]) == 4 and {e["label"] for e in two[0]} == {0, 1}


def test_raw_dataset(cameo):
    ds = CAMEODataset(cameo["root"], cameo["split_csv"], split="train")
    assert len(ds) == 18 and ds.skipped_missing == 0
    assert ds.classes == VIEWS and ds.num_classes == 9
    item = ds[0]
    assert set(item) == {"image", "label", "subject_id"} and Path(item["image"]).is_file()
    assert isinstance(item["label"], int) and 0 <= item["label"] < 9
    test = CAMEODataset(cameo["root"], cameo["split_csv"], split="test")
    assert len(test) == 9 and test.skipped_missing == 1


def test_build_dataset_val_is_fully_cached(cameo):
    ds = build_dataset(
        cameo["root"], cameo["split_csv"], split="test", frames_per_clip=3, image_size=224
    )
    assert isinstance(ds, CacheDataset) and len(ds) == 9
    assert isinstance(ds._cache[0], tuple)
    clip, label = ds[0]
    assert clip.shape == (3, 224, 224) and clip.dtype == torch.float32
    assert 0.0 <= float(clip.min()) and float(clip.max()) <= 1.0
    labels = {int(ds[i][1]) for i in range(len(ds))}
    assert labels == set(range(9))  # the extra manifest row with the missing DICOM is skipped
    a, b = ds[2], ds[2]
    assert torch.equal(a[0], b[0]) and a[1] == b[1]


def test_build_dataset_train_caches_whole_clip_and_samples_windows(cameo):
    ds = build_dataset(
        cameo["root"],
        cameo["split_csv"],
        split="train",
        frames_per_clip=3,
        seed=3,
        num_workers=2,
    )
    cached = ds._cache[0]
    assert (
        cached["image"].dtype == torch.uint8
        and cached["image"].ndim == 3
        and cached["image"].shape[1:] == (224, 224)
    )
    clip, label = ds[0]
    assert clip.shape == (3, 224, 224) and label == ds.data.datalist[0]["label"]
    assert 0.0 <= float(clip.min()) and float(clip.max()) <= 1.0


def test_ybr_cine_becomes_grayscale_sector(cameo):
    ds = build_dataset(cameo["root"], cameo["split_csv"], split="test", with_mask=True)
    item = ds[0]
    assert set(item) == {"image", "mask", "label"}
    inside = item["image"][:, item["mask"]].mean()
    outside = item["image"][:, ~item["mask"]].mean()
    assert inside > 0.5 and outside < 0.05


def test_default_single_frame_items(cameo):
    ds = build_dataset(
        cameo["root"], cameo["split_csv"], split="test"
    )  # frames_per_clip=1, stride 1
    clip, label = ds[0]
    assert clip.shape == (1, 224, 224) and isinstance(label, int)


def test_raw_dataset_reuse_and_several_windows(cameo):
    raw = CAMEODataset(cameo["root"], cameo["split_csv"], split="test")
    ds = build_dataset(
        cameo["root"],
        cameo["split_csv"],
        split="test",
        frames_per_clip=3,
        windows_per_clip=4,
        raw=raw,
    )
    assert ds.data is raw and ds.data.skipped_missing == 1
    clip, label = ds[0]
    assert clip.shape == (12, 224, 224) and label == raw.datalist[0]["label"]
