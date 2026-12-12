import shutil
from pathlib import Path

import numpy as np
import pydicom
import pytest

from echocg_osc import cine
from echocg_osc.cine import (
    CYCLE_FRAMES,
    CYCLE_INTERVALS,
    HEART_RATE_RANGE,
    TIMING_COLUMNS,
    TIMING_TAGS,
    audit_cine_timing,
    check_pool,
    cine_timing_path,
    cycle_angle_targets,
    cycle_last_start,
    cycle_length_frames,
    cycle_positions,
    load_cine_timing,
    pool_bytes,
    pool_relpaths,
    read_cine_timing,
    resolve_cine_timing,
    timing_summary,
    with_cine_timing,
    write_pool,
)
from echocg_osc.mimic_echo import MimicEchoDataset
from tests.helpers import CYCLE_CLIP_SPECS, dicom_relpath

FPS_333 = 1000.0 / 33.3
DEFAULTS = {"default_heart_rate": 65.0, "default_fps": 30.0}


def _resolve(heart_rate=None, frame_time=None, cine_rate=None, **overrides):
    return resolve_cine_timing(
        heart_rate=heart_rate,
        frame_time=frame_time,
        cine_rate=cine_rate,
        **{**DEFAULTS, **overrides},
    )


def _relpaths(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in (root / "files").rglob("*.dcm"))


def _raw(cycle_corpus, cycle_split_dir, split):
    return MimicEchoDataset(
        cycle_corpus["mimic_root"], cycle_split_dir, split=split, label_space="echoview"
    )


# ----- timing resolution -----------------------------------------------------------------------
def test_fps_comes_from_frame_time_then_cine_rate_then_the_default():
    fast = _resolve(frame_time=20.0, cine_rate=25)
    assert fast.fps == pytest.approx(50.0) and fast.frame_time_source == "dicom"
    tagged = _resolve(frame_time=None, cine_rate=25)
    assert tagged.fps == 25.0 and tagged.frame_time_source == "dicom"
    for frame_time, cine_rate in (
        (None, None),
        (0.0, None),
        (None, -5.0),
        (float("nan"), None),
        (None, float("inf")),
    ):
        default = _resolve(frame_time=frame_time, cine_rate=cine_rate, default_fps=24.0)
        assert default.fps == 24.0 and default.frame_time_source == "default"
    falling_back = _resolve(frame_time=-1.0, cine_rate=25.0)
    assert falling_back.fps == 25.0  # an unusable FrameTime falls back to CineRate


def test_heart_rate_range_is_inclusive_and_names_its_source():
    assert HEART_RATE_RANGE == (20.0, 250.0)
    for rate in (20, 250):
        inside = _resolve(heart_rate=rate)
        assert inside.heart_rate == rate and inside.heart_rate_source == "dicom"
    for rate in (19.9, 250.1, None, float("nan"), float("inf")):
        default = _resolve(heart_rate=rate, default_heart_rate=70.0)
        assert default.heart_rate == 70.0 and default.heart_rate_source == "default"


def test_multi_valued_tags_contribute_their_first_element():
    multi = _resolve(heart_rate=[72, 90], frame_time=[33.3, 40.0], cine_rate=[25, 30])
    assert multi.heart_rate == 72 and multi.fps == pytest.approx(FPS_333)
    empty = _resolve(heart_rate=[], frame_time=[], cine_rate=[])
    assert empty.heart_rate_source == "default" and empty.frame_time_source == "default"


# ----- frame positions -------------------------------------------------------------------------
def test_positions_follow_the_formula_and_close_one_cycle_away():
    tau = 24.0
    assert cycle_positions(60, tau) == [0, 3, 6, 9, 12, 15, 18, 21, 24]
    assert cycle_positions(60, tau, start=17) == [17, 20, 23, 26, 29, 32, 35, 38, 41]
    assert len(cycle_positions(60, tau)) == CYCLE_FRAMES == CYCLE_INTERVALS + 1


def test_every_position_is_rounded_not_the_step():
    tau = 29.6  # step 3.7: eight rounded steps end at 32, the cycle ends at 30
    positions = cycle_positions(60, tau)
    assert positions == [0, 4, 7, 11, 15, 18, 22, 26, 30]
    assert positions == [int(np.rint(j * tau / 8)) for j in range(8)] + [30]
    assert 8 * round(tau / 8) == 32  # what a rounded step would give


def test_last_start_and_rejections():
    tau = 30.03
    assert cycle_last_start(60, tau) == 29
    assert cycle_last_start(30, tau) == -1  # one frame short of a cycle
    assert cycle_positions(31, tau)[-1] == 30  # the clip holds exactly one cycle
    with pytest.raises(ValueError, match="cannot hold a cycle"):
        cycle_positions(30, tau)
    with pytest.raises(ValueError, match="outside"):
        cycle_positions(60, tau, start=30)
    with pytest.raises(ValueError, match="outside"):
        cycle_positions(60, tau, start=-1)
    assert cycle_length_frames(FPS_333, 60.0) == pytest.approx(FPS_333)
    assert cycle_length_frames(25.0, 75.0) == 20.0  # a 75 bpm cycle at 25 fps lasts 20 frames


@pytest.mark.parametrize("tau", [7.2, 13.0, 20.5, 22.5, 25.7, 27.7, 30.03, 60.06])
def test_positions_stay_inside_the_admissible_range(tau):
    last = cycle_last_start(70, tau)
    for start in (0, last // 2, last):
        positions = cycle_positions(70, tau, start)
        assert positions == sorted(positions) and positions[-1] <= 69
        assert positions[-1] - positions[0] == int(np.rint(tau))


def test_angle_targets_are_the_phase_intervals_or_45_degrees():
    equal = cycle_angle_targets(cycle_positions(60, 24.0), 24.0, fixed45=False)
    assert equal.dtype == np.float32 and equal.shape == (8,)
    np.testing.assert_allclose(equal, np.full(8, np.pi / 4), rtol=1e-6)
    positions = [0, 4, 7, 11, 15, 18, 22, 26, 30]
    uneven = cycle_angle_targets(positions, 29.6, fixed45=False)
    np.testing.assert_allclose(uneven, 2 * np.pi * np.diff(positions) / 29.6, rtol=1e-6)
    fixed = cycle_angle_targets(positions, 29.6, fixed45=True)
    np.testing.assert_array_equal(fixed, np.float32(np.pi / 4))


# ----- header audit ----------------------------------------------------------------------------
def test_read_cine_timing_reads_the_four_tags(cycle_corpus):
    root = cycle_corpus["mimic_root"]
    normal = read_cine_timing(root, dicom_relpath(CYCLE_CLIP_SPECS[0]))
    assert normal == {"n_frames": 60, "heart_rate": 60.0, "frame_time": 33.3, "cine_rate": None}
    tagged = read_cine_timing(root, dicom_relpath(CYCLE_CLIP_SPECS[2]))
    assert tagged["frame_time"] is None and tagged["cine_rate"] == 25.0
    bare = read_cine_timing(root, dicom_relpath(CYCLE_CLIP_SPECS[3]))
    assert bare == {"n_frames": 35, "heart_rate": 70.0, "frame_time": None, "cine_rate": None}
    assert read_cine_timing(root, dicom_relpath(CYCLE_CLIP_SPECS[-1]))["n_frames"] == 1


def test_audit_reads_headers_without_pixels(cycle_corpus, monkeypatch):
    root = cycle_corpus["mimic_root"]
    calls: list[dict] = []
    real = pydicom.dcmread

    def spy(path, **kwargs):
        calls.append(kwargs)
        return real(path, **kwargs)

    monkeypatch.setattr(pydicom, "dcmread", spy)
    timing, counters = audit_cine_timing(root, _relpaths(root), workers=2)
    assert len(calls) == 12
    assert all(call["stop_before_pixels"] for call in calls)
    assert all(call["specific_tags"] == TIMING_TAGS for call in calls)
    assert counters == {"n_files": 12, "n_unreadable": 0}
    assert list(timing.columns) == list(TIMING_COLUMNS) and len(timing) == 12
    assert timing["dicom_relpath"].tolist() == sorted(timing["dicom_relpath"].tolist())
    jpeg = timing[timing["dicom_relpath"].str.endswith("10000015_0001.dcm")].iloc[0]
    assert jpeg["n_frames"] == 48 and jpeg["heart_rate"] == 80.0 and jpeg["frame_time"] == 33.3


def test_audit_counts_an_unreadable_header(cycle_corpus, tmp_path):
    root = tmp_path / "mimic"
    shutil.copytree(cycle_corpus["mimic_root"], root)
    (root / dicom_relpath(CYCLE_CLIP_SPECS[0])).write_bytes(b"not a dicom")
    timing, counters = audit_cine_timing(root, _relpaths(root), workers=2)
    assert counters == {"n_files": 12, "n_unreadable": 1}
    row = timing[timing["dicom_relpath"] == dicom_relpath(CYCLE_CLIP_SPECS[0])].iloc[0]
    assert row["n_frames"] == 0
    assert (
        np.isnan(row["heart_rate"]) and np.isnan(row["frame_time"]) and np.isnan(row["cine_rate"])
    )


def test_timing_table_is_reused_until_the_index_changes(
    cycle_corpus, cycle_split_dir, monkeypatch, tmp_path
):
    root = tmp_path / "mimic"  # a copy: the test deletes one of its DICOMs
    shutil.copytree(cycle_corpus["mimic_root"], root)
    split_dir = tmp_path / "splits" / cycle_split_dir.name
    shutil.copytree(cycle_split_dir, split_dir)
    calls: list[str] = []
    real = cine.read_cine_timing

    def spy(root_, relpath):
        calls.append(relpath)
        return real(root_, relpath)

    monkeypatch.setattr(cine, "read_cine_timing", spy)
    with pytest.raises(FileNotFoundError, match="no cached DICOM index"):
        load_cine_timing(root, split_dir, workers=2)
    first = load_cine_timing(root, split_dir, workers=2, build=True)
    assert len(calls) == 12
    path = cine_timing_path(split_dir, first["dicom_relpath"])
    assert path.is_file() and path.parent.name == "index"
    again = load_cine_timing(root, split_dir, workers=2)
    assert len(calls) == 12 and again.equals(first)  # the second call opens no file
    (root / dicom_relpath(CYCLE_CLIP_SPECS[0])).unlink()
    grown = load_cine_timing(root, split_dir, refresh=True, workers=2)
    assert len(calls) == 23 and len(grown) == 11  # another index: another digest, a new audit
    assert cine_timing_path(split_dir, grown["dicom_relpath"]) != path


def test_timing_summary_reports_shares_and_quantiles(cycle_corpus, cycle_split_dir):
    timing = load_cine_timing(cycle_corpus["mimic_root"], cycle_split_dir, workers=2)
    summary = timing_summary(timing, {"n_kept": 3})
    assert summary["n_files"] == 12 and summary["n_unreadable"] == 0
    assert summary["single_frame_share"] == pytest.approx(1 / 12, abs=1e-4)
    assert summary["heart_rate_present_share"] == pytest.approx(11 / 12, abs=1e-4)
    assert summary["heart_rate_bpm_q50"] == 70.0  # the out-of-range 300 does not count
    assert summary["frames_per_clip_q50"] == 40.0  # eleven multi-frame clips
    assert summary["fps_q50"] == pytest.approx(FPS_333, abs=1e-3)
    assert summary["fits_cycle_share"] == pytest.approx(7 / 11, abs=1e-4)  # two lack usable tags
    assert summary["frame_time_present_share"] == pytest.approx(9 / 11, abs=1e-4)
    assert summary["cycle"] == {"n_kept": 3}
    assert all("dicom_relpath" not in key for key in summary)  # no identifiers


# ----- dataset filter --------------------------------------------------------------------------
def test_with_cine_timing_keeps_the_clips_that_hold_a_cycle(cycle_corpus, cycle_split_dir):
    root = cycle_corpus["mimic_root"]
    timing = load_cine_timing(root, cycle_split_dir, workers=2)
    raw = _raw(cycle_corpus, cycle_split_dir, "train")
    dataset, stats = with_cine_timing(raw, root, timing, **DEFAULTS)
    assert len(raw) == 8 and len(dataset) == 7
    assert stats == {
        "n_total": 8,
        "n_unaudited": 0,
        "n_single_frame": 0,
        "n_too_short": 1,
        "n_kept": 7,
        "n_hr_default": 1,
        "n_fps_default": 1,
        "n_targets_fixed45": 1,
        "n_annotated": 6,
        "n_patients": 4,
    }
    assert dataset.cycle_stats is stats  # the marker the cycle datasets require
    by_name = {Path(e["image"]).name: e for e in dataset.datalist}
    assert "10000014_0002.dcm" not in by_name  # 40 frames for a 60-frame cycle
    assert "10000015_0090.dcm" in by_name  # the unannotated 16-bit clip stays
    out_of_range = by_name["10000011_0002.dcm"]  # HeartRate 300: the default heart rate
    assert out_of_range["heart_rate"] == 65.0 and out_of_range["heart_rate_source"] == "default"
    assert out_of_range["tau"] == pytest.approx(cycle_length_frames(FPS_333, 65.0))
    tagged = by_name["10000012_0001.dcm"]
    assert tagged["fps"] == 25.0 and tagged["frame_time_source"] == "dicom"
    bare = by_name["10000012_0002.dcm"]
    assert bare["fps"] == 30.0 and bare["frame_time_source"] == "default"
    boundary = by_name["10000014_0001.dcm"]
    assert boundary["heart_rate"] == 250.0
    assert boundary["tau"] == pytest.approx(cycle_length_frames(FPS_333, 250.0))
    for entry in dataset.datalist:
        assert cycle_last_start(entry["n_frames"], entry["tau"]) >= 0
        assert entry["dicom_relpath"].startswith("files/p10/")
    assert pool_relpaths(dataset) == [entry["dicom_relpath"] for entry in dataset.datalist]


def test_with_cine_timing_drops_single_frame_clips_and_copies_the_entries(
    cycle_corpus, cycle_split_dir
):
    root = cycle_corpus["mimic_root"]
    timing = load_cine_timing(root, cycle_split_dir, workers=2)
    raw = _raw(cycle_corpus, cycle_split_dir, "val")
    dataset, stats = with_cine_timing(raw, root, timing, **DEFAULTS)
    assert len(raw) == 4 and len(dataset) == 3
    assert stats["n_single_frame"] == 1 and stats["n_kept"] == 3 and stats["n_patients"] == 1
    assert stats["n_hr_default"] == 1 and stats["n_fps_default"] == 0 and stats["n_annotated"] == 3
    assert all(Path(e["image"]).name != "10000013_0090.dcm" for e in dataset.datalist)
    assert dataset is not raw and dataset.cycle_stats is stats
    assert all("tau" not in entry for entry in raw.datalist)  # the raw entries stay untouched
    assert [e["image"] for e in dataset.datalist] == [raw.datalist[i]["image"] for i in (1, 2, 3)]
    assert all(
        set(entry) >= set(raw_entry) | {"dicom_relpath", "n_frames", "tau", "fps"}
        for entry, raw_entry in zip(dataset.datalist, raw.datalist[1:], strict=True)
    )


def test_with_cine_timing_counts_clips_without_a_usable_audit_row(cycle_corpus, cycle_split_dir):
    root = cycle_corpus["mimic_root"]
    timing = load_cine_timing(root, cycle_split_dir, workers=2)
    raw = _raw(cycle_corpus, cycle_split_dir, "train")
    truncated, stats = with_cine_timing(raw, root, timing.iloc[1:], **DEFAULTS)
    assert stats["n_unaudited"] == 1 and stats["n_kept"] == 6 and len(truncated) == 6
    unreadable = timing.copy()
    unreadable.loc[unreadable.index[-1], "n_frames"] = 0  # an unreadable header
    _, stats = with_cine_timing(raw, root, unreadable, **DEFAULTS)
    assert stats["n_unaudited"] == 1 and stats["n_too_short"] == 1 and stats["n_kept"] == 6


# ----- pool list -------------------------------------------------------------------------------
def test_pool_file_is_deterministic_and_check_pool_catches_a_mismatch(tmp_path):
    rels = [
        "files/p10/p10000013/s10000013/10000013_0001.dcm",
        "files/p10/p10000011/s10000011/10000011_0001.dcm",
    ]
    first, second = tmp_path / "a" / "pool.txt", tmp_path / "b" / "pool.txt"
    assert write_pool(first, rels) == write_pool(second, list(reversed(rels)))  # input order: no
    assert first.read_bytes() == second.read_bytes() == pool_bytes(rels)
    assert first.read_bytes() == ("\n".join(sorted(rels)) + "\n").encode("utf-8")
    assert not first.read_bytes().startswith(b"\xef\xbb\xbf") and pool_bytes([]) == b""
    assert check_pool(first, rels) is True
    assert check_pool(first, list(reversed(rels))) is True
    assert check_pool(tmp_path / "none.txt", rels) is None
    with pytest.raises(RuntimeError, match="1 frozen clips missing"):
        check_pool(first, rels[:1])
    with pytest.raises(RuntimeError, match="1 built clips not frozen"):
        check_pool(first, [*rels, "files/p10/p10000099/s10000099/10000099_0001.dcm"])
