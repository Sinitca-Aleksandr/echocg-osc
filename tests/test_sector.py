import math

import numpy as np
import pydicom
import pytest
import torch

from echocg_osc import sector as S
from echocg_osc import transforms as T
from echocg_osc.config import SectorConfig
from tests.helpers import clip_frames, draw_sector, frames_to_bytes, region_item, write_dicom
from tests.helpers import sector_geometry as g


def _write(tmp_path, frames, regions, name="t.dcm", photometric="MONOCHROME2", **extra):
    path = write_dicom(
        tmp_path / name,
        frames_to_bytes(frames, photometric),
        rows=frames.shape[1],
        cols=frames.shape[2],
        n_frames=frames.shape[0],
        photometric=photometric,
        regions=regions,
        **extra,
    )
    return pydicom.dcmread(path, stop_before_pixels=True)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


# ----- geometry -----------------------------------------------------------------------------
def test_sector_geometry_matches_the_drawn_fan(tmp_path):
    h, w = 64, 80
    geom = g(h, w)
    frames = draw_sector(h, w, geom["apex"], geom["radius"], geom["half"])[None]
    ds = _write(tmp_path, frames, [region_item(geom["box"], apex=geom["apex"])])
    spec = S.region_geometry(ds, (h, w))
    assert spec is not None and spec.is_sector
    assert spec.apex == pytest.approx(geom["apex"]) and spec.radius == pytest.approx(geom["radius"])
    assert spec.half_angle_deg == pytest.approx(geom["half"], abs=1.0)
    assert spec.angle_source == "box"
    true = draw_sector(h, w, geom["apex"], geom["radius"], geom["half"]) > 0
    assert _iou(S.region_mask(spec, (h, w)), true) > 0.95


def test_sector_with_apex_outside_the_frame(tmp_path):
    h, w = 64, 80
    apex, radius, half = (40.0, -20.0), h - 1 + 20.0, 30.0
    true = draw_sector(h, w, apex, radius, half) > 0
    ds = _write(
        tmp_path, true[None].astype(np.uint8) * 160, [region_item((0, 0, w - 1, h - 1), apex=apex)]
    )
    spec = S.region_geometry(ds, (h, w))
    assert spec is not None and spec.is_sector and spec.axis == (0.0, 1.0)
    assert _iou(S.region_mask(spec, (h, w)), true) > 0.9


def test_region_without_an_apex_tag_is_the_box_sector(tmp_path):
    h, w = 48, 64
    box = (4, 6, w - 4, h - 3)
    ds = _write(tmp_path, draw_sector(h, w, (32, 8), 30, 30)[None], [region_item(box)])
    spec = S.region_geometry(ds, (h, w))
    # the writer boxes the fan with the apex at the top-edge centre, even without the tag
    assert spec is not None and spec.kind == "sector"
    assert spec.apex == ((box[0] + box[2]) / 2.0, box[1])
    assert spec.half_angle_deg == pytest.approx(
        math.degrees(2.0 * math.asin((box[2] - box[0]) / (2.0 * (box[3] - box[1])))) / 2.0,
        abs=1.0,
    )
    mask = S.region_mask(spec, (h, w))
    assert mask[6 : h - 2].any() and not mask[:6].any()


def test_theta_from_transducer_data_and_linear_transducer(tmp_path):
    h, w = 64, 80
    geom = g(h, w)
    item = region_item(geom["box"], apex=geom["apex"], transducer_data=[4, 60])
    ds = _write(tmp_path, np.zeros((1, h, w), np.uint8), [item], name="a.dcm")
    assert S.region_geometry(ds, (h, w)).half_angle_deg == pytest.approx(30.0)
    assert S.theta_from_transducer_data(item) == 60.0
    linear = region_item(geom["box"], apex=geom["apex"], transducer_type="LINEAR")
    ds = _write(tmp_path, np.zeros((1, h, w), np.uint8), [linear], name="b.dcm")
    assert S.region_geometry(ds, (h, w)).kind == "rect"


@pytest.mark.parametrize(
    "item",
    [
        region_item((0, 8, 79, 63), apex=(40, 8), physical_delta=(0.3, 0.6)),  # anisotropic
        region_item((0, 8, 79, 63), apex=(40, 8), physical_delta=(0.0, 0.3)),  # non-positive
        region_item((0, 8, 79, 63), apex=(40, 8), data_type=3),  # PW spectrum, not tissue/colour
        region_item((0, 8, 79, 63), apex=(40, 8), spatial_format=2),  # M-mode
        region_item((200, 300, 260, 340), apex=(230, 300)),  # box outside the frame
        region_item((0, 20, 79, 63), apex=(40, 20)),  # box wider than the radius: angle > 120 deg
    ],
)
def test_failed_sanity_checks_reject_the_region(tmp_path, item):
    ds = _write(tmp_path, np.zeros((1, 64, 80), np.uint8), [item])
    assert S.region_geometry(ds, (64, 80)) is None


def test_colour_flow_region_yields_the_fan_box_sector(tmp_path):
    # the Philips export of an unlabelled MIMIC clip: SpatialFormat 1, Data Type 2 (colour flow),
    # a box bounding the fan and an off-apex ReferencePixel -- still the fan's sector
    h, w = 708, 1016
    box = (210, 70, 806, 658)
    item = region_item(
        box,
        apex=(678, 71),  # the raw file's box-relative tag (468, 1): NOT the apex
        data_type=2,
        physical_delta=(0.02895606, 0.02895606),
        units=(3, 3),
    )
    ds = _write(tmp_path, np.zeros((1, h, w), np.uint8), [item])
    spec = S.region_geometry(ds, (h, w))
    assert spec is not None and spec.kind == "sector"
    assert spec.apex == ((box[0] + box[2]) / 2.0, box[1])
    assert spec.angle_source == "box"


def test_angular_units_skip_the_isotropy_check(tmp_path):
    item = region_item((0, 8, 79, 63), apex=(40, 8), physical_delta=(0.5, 0.3), units=(3, 1))
    ds = _write(tmp_path, np.zeros((1, 64, 80), np.uint8), [item])
    assert S.region_geometry(ds, (64, 80)) is not None


def test_largest_tissue_region_wins_and_missing_tags_fall_back(tmp_path):
    big = region_item((0, 8, 79, 63), apex=(40, 8))
    small = region_item((0, 0, 9, 9))
    ds = _write(tmp_path, np.zeros((1, 64, 80), np.uint8), [small, big])
    assert S.region_geometry(ds, (64, 80)).apex == (40.0, 8.0)
    ds = _write(tmp_path, np.zeros((1, 64, 80), np.uint8), None, name="n.dcm")
    assert S.region_geometry(ds, (64, 80)) is None
    assert S.find_region_sequence(ds) is None


def test_region_sequence_in_functional_groups(tmp_path):
    geom = g(64, 80)
    ds = pydicom.Dataset()
    group = pydicom.Dataset()
    group.SequenceOfUltrasoundRegions = pydicom.Sequence(
        [region_item(geom["box"], apex=geom["apex"])]
    )
    ds.SharedFunctionalGroupsSequence = pydicom.Sequence([group])
    spec = S.region_geometry(ds, (64, 80))
    assert spec is not None and spec.is_sector


# ----- resolution --------------------------------------------------------------------------
def test_resolve_mask_order_and_forced_sources(tmp_path):
    h, w = 64, 80
    geom = g(h, w)
    frames = draw_sector(h, w, geom["apex"], geom["radius"], geom["half"])[None]
    with_region = _write(
        tmp_path, frames, [region_item(geom["box"], apex=geom["apex"])], name="r.dcm"
    )
    without = _write(tmp_path, frames, None, name="n.dcm")
    black = _write(tmp_path, np.zeros_like(frames), None, name="b.dcm")
    assert S.resolve_mask(with_region, frames, (h, w))[1] == "dicom"
    mask, source = S.resolve_mask(without, frames, (h, w))
    assert source == "image" and _iou(mask, frames[0] > 0) > 0.8
    black_mask, black_source = S.resolve_mask(black, np.zeros_like(frames), (h, w))
    assert black_source == "full" and black_mask.all()
    assert S.resolve_mask(with_region, frames, (h, w), forced="full")[1] == "full"
    assert S.resolve_mask(without, frames, (h, w), forced="dicom")[1] == "image"
    assert S.resolve_mask(black, np.zeros_like(frames), (h, w), forced="dicom")[1] == "full"
    with pytest.raises(ValueError):
        S.resolve_mask(with_region, frames, (h, w), forced="magic")


def test_image_mask_keeps_largest_component_and_fills_holes(tmp_path):
    h, w = 64, 80
    geom = g(h, w)
    frame = draw_sector(h, w, geom["apex"], geom["radius"], geom["half"])
    frame[30:36, 36:44] = 0  # hole inside the sector
    frame[2:6, 2:8] = 200  # annotation blob outside the sector
    true = draw_sector(h, w, geom["apex"], geom["radius"], geom["half"]) > 0
    mask = S.image_mask(frame[None])
    assert not mask[2:6, 2:8].any()
    assert mask[30:36, 36:44].all()
    # a closing disk of radius 5 rounds the fan edges of this small fixture (~1 % at native scale)
    assert _iou(mask, true) > 0.85
    fine = S.image_mask(frame[None], closing_radius=1)
    assert _iou(fine, true) > 0.95 and fine[30:36, 36:44].all() and not fine[2:6, 2:8].any()
    assert S.image_mask(np.zeros((3, h, w), np.uint8)).sum() == 0
    assert S.image_mask(np.full((3, h, w), 200, np.uint8)).all()
    assert S.image_mask(frame[None], closing_radius=0).shape == (h, w)


def test_image_mask_of_corpus_frames():
    h, w = 64, 80
    geom = g(h, w)
    true = draw_sector(h, w, geom["apex"], geom["radius"], geom["half"]) > 0
    frames = clip_frames({"hw": (h, w), "shape": "sector"}, 10)
    assert _iou(S.image_mask(frames), true) > 0.85


# ----- transforms --------------------------------------------------------------------------
def test_to_grayscale_variants():
    assert T.to_grayscale(np.array([[0, 255]], np.uint8), "MONOCHROME2", 8).tolist() == [[0.0, 1.0]]
    assert T.to_grayscale(np.array([[0, 255]], np.uint8), "MONOCHROME1", 8).tolist() == [[1.0, 0.0]]
    assert T.to_grayscale(np.array([[[0], [255]]], np.uint8), "MONOCHROME2", 8).tolist() == [
        [0.0, 1.0]
    ]  # trailing single-sample axis
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], np.uint8)
    assert np.allclose(T.to_grayscale(rgb, "RGB", 8), [[0.299, 0.587, 0.114]], atol=1e-3)
    sixteen = np.array([[0, 51000, 25500]], np.uint16)
    out = T.to_grayscale(sixteen, "MONOCHROME2", 16, 0, 51000)
    assert out.round(3).tolist() == [[0.0, 1.0, 0.5]]
    assert T.to_grayscale(np.array([[0, 65535]], np.uint16), "MONOCHROME2", 16).tolist() == [
        [0.0, 1.0]
    ]


def test_pad_to_square_spec():
    assert T.pad_to_square_spec(80, 64) == (8, 8, 0, 0)  # (top, bottom, left, right)
    assert T.pad_to_square_spec(64, 80) == (0, 0, 8, 8)
    assert T.pad_to_square_spec(64, 64) == (0, 0, 0, 0)
    # pixels twice as wide as tall: 80x64 is physically 160x64 -> pad rows to 160
    assert T.pad_to_square_spec(80, 64, aspect=2.0) == (48, 48, 0, 0)
    # pixels twice as tall as wide: 80x64 is physically 40x64 -> pad columns to 128
    assert T.pad_to_square_spec(80, 64, aspect=0.5) == (0, 0, 24, 24)
    with pytest.raises(ValueError):
        T.pad_to_square_spec(0, 3)


def test_pad_to_squared_transform_pads_frames_and_mask():
    d = {
        "image": torch.ones(3, 64, 80),
        "mask": torch.ones(1, 64, 80),
        "image_meta_dict": {"pixel_aspect": 1.0},
    }
    out = T.PadToSquared(keys=("image", "mask"))(d)
    assert tuple(out["image"].shape) == (3, 80, 80) and tuple(out["mask"].shape) == (1, 80, 80)
    assert out["image"][0, 0].count_nonzero() == 0  # the padded top row is black
    assert out["image"][:, 8:72].bool().all()
    d["image_meta_dict"] = {"pixel_aspect": 2.0}
    assert tuple(T.PadToSquared(keys="image")(d)["image"].shape) == (3, 160, 80)


def test_physical_aspect_rule(tmp_path):
    assert (
        T.physical_aspect(_write(tmp_path, np.zeros((1, 8, 8), np.uint8), None, name="a.dcm"))
        == 1.0
    )
    ds = _write(
        tmp_path,
        np.zeros((1, 8, 8), np.uint8),
        [region_item((0, 0, 7, 7), physical_delta=(0.3, 0.3))],
        name="b.dcm",
    )
    assert T.physical_aspect(ds) == 1.0  # within 2 %
    ds = _write(
        tmp_path,
        np.zeros((1, 8, 8), np.uint8),
        [region_item((0, 0, 7, 7), physical_delta=(0.6, 0.3))],
        name="c.dcm",
    )
    assert T.physical_aspect(ds) == pytest.approx(2.0)
    ds = _write(
        tmp_path,
        np.zeros((1, 8, 8), np.uint8),
        [region_item((0, 0, 7, 7), physical_delta=(-1.0, 0.3))],
        name="d.dcm",
    )
    assert T.physical_aspect(ds) == 1.0


def test_physical_aspect_follows_the_region_the_mask_is_built_from(tmp_path):
    # About 1 % of the real headers (Doppler clips): a colour region with anisotropic,
    # mixed-unit deltas next to a B-mode region with square pixels.
    ds = _write(
        tmp_path,
        np.zeros((1, 8, 8), np.uint8),
        [
            region_item(
                (0, 2, 7, 7), spatial_format=2, physical_delta=(0.01852, 0.0612), units=(4, 3)
            ),
            region_item((2, 0, 5, 1), physical_delta=(0.138, 0.138)),
        ],
        name="e.dcm",
    )
    assert S.largest_region(ds)[0].RegionLocationMaxX1 == 5  # the B-mode region, not the larger one
    assert T.physical_aspect(ds) == 1.0  # was 0.3 from the colour region
    # a B-mode region whose axes carry different units has no pixel aspect
    spectral = _write(
        tmp_path,
        np.zeros((1, 8, 8), np.uint8),
        [region_item((0, 0, 7, 7), physical_delta=(0.0035, 1.7), units=(4, 7))],
        name="f.dcm",
    )
    assert T.physical_aspect(spectral) == 1.0  # was 0.002: the frame padded to a strip
    # two B-mode regions: the larger one decides
    two = _write(
        tmp_path,
        np.zeros((1, 8, 8), np.uint8),
        [
            region_item((0, 0, 3, 3), physical_delta=(0.6, 0.3)),
            region_item((0, 0, 7, 7), physical_delta=(0.3, 0.3)),
        ],
        name="g.dcm",
    )
    assert T.physical_aspect(two) == 1.0
    # without any B-mode region the first holder of the deltas is used, as before
    other = _write(
        tmp_path,
        np.zeros((1, 8, 8), np.uint8),
        [region_item((0, 0, 7, 7), spatial_format=3, physical_delta=(0.6, 0.3))],
        name="h.dcm",
    )
    assert T.physical_aspect(other) == pytest.approx(2.0)


def test_evenly_spaced_positions():
    assert T.evenly_spaced(10, 1) == [0]
    assert T.evenly_spaced(10, 3) == [0, 4, 9]
    assert T.evenly_spaced(98, 16) == sorted(set(T.evenly_spaced(98, 16)))
    assert T.evenly_spaced(98, 16)[0] == 0 and T.evenly_spaced(98, 16)[-1] == 97
    assert T.evenly_spaced(3, 16) == [0, 1, 2]  # fewer positions than requested
    with pytest.raises(ValueError):
        T.evenly_spaced(10, 0)


def test_disk_structure_is_a_disk():
    disk = S.disk_structure(2)
    assert disk.shape == (5, 5) and disk[2, 2] and disk[0, 2] and not disk[0, 0]


def test_config_defaults():
    cfg = SectorConfig()
    assert cfg.threshold == 0.02 and cfg.closing_radius == 5
    assert math.isclose(S.MIN_SHARE, 0.05)
