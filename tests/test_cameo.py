import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from echocg_osc import transforms as T
from echocg_osc.cameo import (
    VIEWS,
    CAMEODataset,
    build_datalist,
    build_dataset,
    convert_split_txt,
    load_official_split,
    load_split_csv,
    write_cameo_artifacts,
)
from echocg_osc.taxonomy import VIEW9_NAMES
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


def test_build_dataset_val_is_fully_cached(cameo, tmp_path):
    ds = build_dataset(
        cameo["root"],
        cameo["split_csv"],
        split="test",
        frames_per_clip=3,
        image_size=224,
        cache_dir=tmp_path / "cache",
    )
    assert isinstance(ds, T.PersistentClipDataset) and len(ds) == 9
    clip, label = ds[0]
    assert clip.shape == (3, 224, 224) and clip.dtype == torch.float32
    assert 0.0 <= float(clip.min()) and float(clip.max()) <= 1.0
    labels = {int(ds[i][1]) for i in range(len(ds))}
    assert labels == set(range(9))  # the extra manifest row with the missing DICOM is skipped
    a, b = ds[2], ds[2]  # the second access is served by the cache file
    assert torch.equal(a[0], b[0]) and a[1] == b[1]


def test_build_dataset_train_chain_random_windows(cameo, tmp_path):
    ds = build_dataset(
        cameo["root"],
        cameo["split_csv"],
        split="train",
        frames_per_clip=3,
        seed=3,
    )
    clip, label = ds[0]
    assert clip.shape == (3, 224, 224) and label == ds.data.datalist[0]["label"]
    assert 0.0 <= float(clip.min()) and float(clip.max()) <= 1.0
    other = build_dataset(
        cameo["root"], cameo["split_csv"], split="train", frames_per_clip=3, seed=3
    )
    assert torch.equal(other[0][0], clip)  # the same seed: the same first window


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


# ----- official split file and the committed artifacts ------------------------------------------
OFFICIAL_TEXT = "CAMEO Dataset\n\ntraining set\n  sub_02 \nsub_01\n\n\nTesting set\nsub_03\n\n"


def _write_official_split(path: Path, text: str) -> Path:
    """A split file as distributed: UTF-8 BOM, CRLF line ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8-sig"))
    return path


@pytest.fixture
def cameo_official(cameo, tmp_path) -> dict:
    """The ``cameo`` tree plus the noise of the distribution and the official split file."""
    root = cameo["root"]
    for relative in (  # non-DICOM files next to the cines
        "sub_01/A2C/sub_01_A2C_ED.png",
        "sub_01/A2C/sub_01_A2C_ES.png",
        "sub_01/A2C/Thumbs.db",
        "diagnosis_abbreviation_list.xlsx",
        "sub_04/A2C/sub_04_A2C_ED.png",  # a subject folder outside the split, without DICOMs
        "sub_04/A2C/Thumbs.db",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a dicom")
    _write_cine(root / "sub_01" / "A5C" / "sub_01_A5C.dcm", 9)  # not a designated view
    split_txt = _write_official_split(tmp_path / "CAMEO_Train_Test_Split.txt", OFFICIAL_TEXT)
    return {**cameo, "split_txt": split_txt, "out": tmp_path / "configs" / "cameo"}


def test_load_official_split(cameo_official):
    split = load_official_split(cameo_official["split_txt"])
    assert split == {"train": ["sub_01", "sub_02"], "test": ["sub_03"]}
    assert list(split) == ["train", "test"]


def test_load_official_split_rejects_bad_files(tmp_path):
    twice = _write_official_split(
        tmp_path / "twice.txt", "Training set\nsub_01\nsub_02\nTesting set\nsub_02\n"
    )
    with pytest.raises(ValueError, match="sub_02.*more than once"):
        load_official_split(twice)
    none = _write_official_split(tmp_path / "none.txt", "CAMEO Dataset\nsub_01\nsub_02\n")
    with pytest.raises(ValueError, match="training set, testing set"):
        load_official_split(none)
    partial = _write_official_split(tmp_path / "partial.txt", "Training set\nsub_01\n")
    with pytest.raises(ValueError, match="testing set"):
        load_official_split(partial)


def test_convert_split_txt_round_trips(cameo_official, tmp_path):
    csv_path = convert_split_txt(cameo_official["split_txt"], tmp_path / "new" / "split.csv")
    assert load_split_csv(csv_path) == load_official_split(cameo_official["split_txt"])
    assert csv_path.read_bytes() == b"subject_id,split\nsub_01,train\nsub_02,train\nsub_03,test\n"


def test_write_cameo_artifacts(cameo_official, capsys):
    paths = write_cameo_artifacts(
        cameo_official["root"], cameo_official["split_txt"], cameo_official["out"]
    )
    assert capsys.readouterr().err == ""
    assert paths == {
        "split_csv": cameo_official["out"] / "split.csv",
        "manifest_csv": cameo_official["out"] / "manifest.csv",
    }
    text = paths["split_csv"].read_bytes()
    assert text == b"subject_id,split\nsub_01,train\nsub_02,train\nsub_03,test\n"
    manifest = pd.read_csv(paths["manifest_csv"], dtype=str)
    assert list(manifest.columns) == ["subject", "view", "dicom_path", "frame_count", "split"]
    assert manifest.to_dict("records") == [
        {  # 3 subjects x 9 designated views: no A5C, no sub_04, no noise
            "subject": subject,
            "view": view,
            "dicom_path": f"{subject}/{view}/{subject}_{view}.dcm",
            "frame_count": str(6 + len(view) % 5),
            "split": SUBJECTS[subject],
        }
        for subject in sorted(SUBJECTS)
        for view in VIEWS
    ]
    assert all((cameo_official["root"] / rel).is_file() for rel in manifest["dicom_path"])
    datalists = {}
    for split, n in (("train", 18), ("test", 9)):
        entries, skipped = build_datalist(cameo_official["root"], paths["split_csv"], split)
        assert len(entries) == n and skipped == 0
        datalists[split] = entries
    assert capsys.readouterr().err == ""
    handwritten = cameo_official["artifacts"] / "split.csv"
    assert datalists["train"] == build_datalist(cameo_official["root"], handwritten, "train")[0]
    assert datalists["test"] == build_datalist(cameo_official["root"], handwritten, "test")[0]


def test_write_cameo_artifacts_is_deterministic(cameo_official, tmp_path):
    args = (cameo_official["root"], cameo_official["split_txt"])
    first = write_cameo_artifacts(*args, tmp_path / "first")
    second = write_cameo_artifacts(*args, tmp_path / "second")
    assert all(first[key].read_bytes() == second[key].read_bytes() for key in first)


def test_write_cameo_artifacts_rejects_partial_download(cameo_official, tmp_path):
    root, out = cameo_official["root"], cameo_official["out"]
    extra = _write_official_split(
        tmp_path / "extra.txt", "Training set\nsub_01\nsub_02\nsub_09\nTesting set\nsub_03\n"
    )
    with pytest.raises(ValueError, match="without a folder.*sub_09"):
        write_cameo_artifacts(root, extra, out)
    assert not out.exists()  # nothing is written when the tree does not match the split
    official = _write_official_split(tmp_path / "official.txt", OFFICIAL_TEXT)
    cine = root / "sub_02" / "A2C" / "sub_02_A2C.dcm"
    cine.write_bytes(b"not a dicom")
    with pytest.raises(ValueError, match="unreadable DICOM header.*sub_02_A2C"):
        write_cameo_artifacts(root, official, out)
    assert not out.exists()


def test_write_cameo_artifacts_warns_about_local_deviations(cameo_official, capsys):
    root = cameo_official["root"]
    for view in VIEWS:  # a subject folder outside the split, with DICOMs of designated views
        _write_cine(root / "sub_09" / view / f"sub_09_{view}.dcm", 7)
    (root / "sub_02" / "S4C" / "sub_02_S4C.dcm").unlink()  # a listed (subject, view) sans DICOM
    _write_cine(root / "sub_03" / "A4C" / "extra.dcm", 5)  # several DICOMs: all are included
    paths = write_cameo_artifacts(root, cameo_official["split_txt"], cameo_official["out"])
    err = capsys.readouterr().err
    assert err.count("warning") == 3
    assert "1 subject(s) / view folder(s) not in the split file (kept with an empty split)" in err
    assert (
        "1 subject(s) / view folder(s) listed in the split but without a DICOM: sub_02/S4C" in err
    )
    assert "1 subject(s) / view folder(s) holding several DICOMs (all are included)" in err
    assert "empty split): sub_09" in err and "(all are included): sub_03/A4C" in err
    manifest = pd.read_csv(paths["manifest_csv"], dtype=str, keep_default_na=False)
    assert manifest["split"].value_counts().to_dict() == {"train": 17, "test": 10, "": 9}
    assert manifest.loc[manifest["split"] == "", "subject"].unique().tolist() == ["sub_09"]
    assert set(manifest.loc[manifest["subject"] == "sub_03", "dicom_path"]) == {
        *[f"sub_03/{v}/sub_03_{v}.dcm" for v in VIEWS],
        "sub_03/A4C/extra.dcm",
    }
    assert len(build_datalist(root, paths["split_csv"], "train")[0]) == 17
    entries, skipped = build_datalist(root, paths["split_csv"], "test")
    assert len(entries) == 10 and skipped == 0
    assert sorted(e["label"] for e in entries) == [0, 1, 2, 2, 3, 4, 5, 6, 7, 8]  # A4C twice
