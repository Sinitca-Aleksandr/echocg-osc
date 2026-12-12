import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from monai.data import CacheDataset, SmartCacheDataset
from monai.transforms import Compose, Lambda, LoadImaged, RandomizableTrait, Transform
from torch.utils.data import default_collate

from echocg_osc import cine
from echocg_osc import transforms as T
from echocg_osc.mimic_echo import MimicEchoDataset, build_cycle_dataset
from tests.helpers import build_corpus


@pytest.fixture(scope="module")
def paths(tmp_path_factory) -> list[str]:
    root = tmp_path_factory.mktemp("chain")
    corpus = build_corpus(root)
    return [str(p) for p in sorted((corpus["mimic_root"]).rglob("*.dcm"))]


def _path(paths, name: str = "10000001_0001.dcm") -> str:
    return next(p for p in paths if p.endswith(name))


def _item(paths, name="10000001_0001.dcm", label=0):
    return {"image": _path(paths, name), "label": label}


def _cine(n: int) -> np.ndarray:
    img = np.zeros((n, 3, 1), dtype=np.uint8)
    img[:, 0, 0] = np.arange(n)  # the first pixel tells the frame index
    return img


# ----- reader -----------------------------------------------------------------------------------
def test_reader_returns_native_layout_and_meta(paths):
    reader = T.DicomCineReader(with_mask=True)
    data, meta = reader.get_data(reader.read(_path(paths)))
    assert data.shape == (12, 64, 80) and data.ndim == 3
    assert meta["spatial_shape"] == [64, 80] and meta["original_channel_dim"] == "no_channel"
    assert meta["photometric"] == "MONOCHROME2" and meta["bits_allocated"] == 8
    assert meta["pixel_aspect"] == 1.0 and meta["mask_source"] == "dicom"
    assert meta["sector_mask"].shape == (64, 80) and meta["sector_mask"].dtype == bool
    assert reader.verify_suffix("a.dcm") and not reader.verify_suffix("a.png")
    plain = T.DicomCineReader().get_data(T.DicomCineReader().read(_path(paths)))
    assert "sector_mask" not in plain[1]


def test_reader_handles_colour_and_single_frame(paths, tmp_path):
    from tests.helpers import draw_sector, frames_to_bytes, sector_geometry, write_dicom

    arr, meta = T.DicomCineReader().get_data(
        T.DicomCineReader().read(_path(paths, "10000003_0001.dcm"))
    )
    assert arr.shape == (10, 32, 40, 3) and meta["original_channel_dim"] == 3  # YBR -> RGB
    geom = sector_geometry(32, 40)
    frame = draw_sector(32, 40, geom["apex"], geom["radius"], geom["half"])
    single = write_dicom(
        tmp_path / "single.dcm",
        frames_to_bytes(frame[None], "MONOCHROME2"),
        rows=32,
        cols=40,
        n_frames=1,
    )
    arr, meta = T.DicomCineReader().get_data(T.DicomCineReader().read(str(single)))
    assert arr.shape == (1, 32, 40)


def test_single_frame_colour_clip_runs_through_both_chains(paths, tmp_path):
    from monai.data import Dataset

    from tests.helpers import write_dicom

    frame = np.stack([np.linspace(0, 255, 40, dtype=np.uint8)] * 32)
    colour = np.stack([frame] * 3, axis=-1)  # (H, W, 3): a thumbnail-like single colour frame
    single = write_dicom(
        tmp_path / "single_colour.dcm",
        colour.tobytes(),
        rows=32,
        cols=40,
        n_frames=1,
        samples_per_pixel=3,
        photometric="YBR_FULL",
    )
    arr, meta = T.DicomCineReader().get_data(T.DicomCineReader().read(str(single)))
    assert arr.shape == (1, 32, 40, 3) and meta["original_channel_dim"] == 3

    items = {}
    for select_early in (False, True):
        chain = Compose(
            T.build_transform_chain(
                "val", 40, 3, with_mask=False, select_early=select_early, seed=0
            )
            + [Lambda(T.clip_and_label)]
        )
        clip, label = Dataset(data=[{"image": str(single), "label": 7}], transform=chain)[0]
        assert clip.shape == (3, 40, 40) and label == 7  # the single frame is tiled to k
        items[select_early] = clip
    assert torch.equal(items[False], items[True])


def test_jpeg_baseline_cine_decodes_luma_and_matches_fallback(tmp_path, monkeypatch):
    from tests.helpers import draw_sector, region_item, sector_geometry, write_jpeg_cine

    geom = sector_geometry(32, 40)
    base = draw_sector(32, 40, geom["apex"], geom["radius"], geom["half"])
    frames = np.stack(
        [np.clip(base.astype(np.int16) + 10 * i, 0, 255).astype(np.uint8) for i in range(4)]
    )
    p = write_jpeg_cine(
        tmp_path / "cine_gray.dcm", frames, regions=[region_item(geom["box"], apex=geom["apex"])]
    )

    reader = T.DicomCineReader(with_mask=True)
    arr, meta = reader.get_data(reader.read(str(p)))
    assert arr.shape == (4, 32, 40) and arr.dtype == np.uint8  # fast path: luma, not RGB
    assert meta["bits_allocated"] == 8 and meta["original_channel_dim"] == "no_channel"
    assert meta["mask_source"] == "dicom"
    assert np.abs(arr.astype(np.int16) - frames.astype(np.int16)).max() <= 16  # lossy JPEG rings

    monkeypatch.setattr(
        T.DicomCineReader, "_decode_jpeg_luma", staticmethod(lambda img, indices=None: None)
    )
    arr_fb, meta_fb = reader.get_data(reader.read(str(p)))
    assert arr_fb.shape == arr.shape
    assert np.abs(arr.astype(np.int16) - arr_fb.astype(np.int16)).max() <= 4
    assert meta_fb["mask_source"] == "dicom"


def test_jpeg_cine_chain_matches_the_pydicom_fallback(tmp_path, monkeypatch):
    from monai.data import Dataset

    from tests.helpers import draw_sector, region_item, sector_geometry, write_jpeg_cine

    geom = sector_geometry(32, 40)
    base = draw_sector(32, 40, geom["apex"], geom["radius"], geom["half"])
    colour = np.stack([base, np.roll(base, 3, axis=1), np.full_like(base, 12)], axis=-1)
    frames = np.stack([colour, colour[:, ::-1, :]], axis=0)
    p = write_jpeg_cine(
        tmp_path / "cine_ybr.dcm",
        frames,
        photometric="YBR_FULL_422",
        regions=[region_item(geom["box"], apex=geom["apex"])],
    )

    def run():
        chain = Compose(T.build_transform_chain("val", 32, 3, with_mask=True, seed=0))
        return Dataset(data=[{"image": str(p), "label": 3}], transform=chain)[0]

    fast = run()
    monkeypatch.setattr(
        T.DicomCineReader, "_decode_jpeg_luma", staticmethod(lambda img, indices=None: None)
    )
    fallback = run()
    assert fast["image"].shape == fallback["image"].shape == (3, 32, 32)
    assert fast["frame_indices"] == fallback["frame_indices"]
    assert fast["mask_source"] == fallback["mask_source"] == "dicom"
    assert torch.equal(fast["mask"], fallback["mask"])  # both from the region geometry
    assert torch.allclose(fast["image"], fallback["image"], atol=0.03)  # within JPEG noise


def test_jpeg_lazy_reader_decodes_only_selected_frames(tmp_path, monkeypatch):
    from tests.helpers import write_jpeg_cine

    frames = np.stack([np.full((16, 24), 10 * i, dtype=np.uint8) for i in range(6)])
    p = write_jpeg_cine(tmp_path / "cine_lazy.dcm", frames)
    reader = T.DicomCineReader(lazy_frames=True, frame_selector=lambda n: [1, n - 1])
    arr, meta = reader.get_data(reader.read(str(p)))
    assert meta["frame_indices"] == [1, 5] and arr.shape == (2, 16, 24)
    assert arr.mean() == pytest.approx(30.0, abs=6.0)  # frames 10 and 50, JPEG rounding

    monkeypatch.setattr(
        T.DicomCineReader, "_decode_jpeg_luma", staticmethod(lambda img, indices=None: None)
    )
    arr_fb, meta_fb = reader.get_data(reader.read(str(p)))
    assert meta_fb["frame_indices"] == [1, 5]
    assert np.abs(arr.astype(np.int16) - arr_fb.astype(np.int16)).max() <= 4


def test_lazy_reader_selects_from_the_frames_the_pixels_hold(tmp_path, paths):
    """A header declaring more frames than were written: the lazy path picks like the cached one."""
    import pydicom

    from tests.helpers import write_jpeg_cine

    frames = np.stack([np.full((16, 24), 10 * i, dtype=np.uint8) for i in range(6)])
    ds = pydicom.dcmread(write_jpeg_cine(tmp_path / "cine.dcm", frames))
    lying = tmp_path / "cine-lying.dcm"
    ds.NumberOfFrames = 10
    ds.save_as(lying, enforce_file_format=True)
    select = T.SelectKFramesd("image", k=3, stride=2).select
    reader = T.DicomCineReader(lazy_frames=True, frame_selector=select)
    img = reader.read(str(lying))
    assert T.DicomCineReader.stored_frame_count(img) == 6  # the offsets, not the header
    arr, meta = reader.get_data(img)
    assert arr.shape == (3, 16, 24) and meta["frame_indices"] == select(6)
    # native pixel data is counted from its byte length, layout included
    native = pydicom.dcmread(paths[0])
    assert T.DicomCineReader.stored_frame_count(native) == int(native.NumberOfFrames)
    root = Path(paths[0]).parents[3]
    subsampled = pydicom.dcmread(next(root.rglob("10000003_0001.dcm")))  # YBR_FULL_422
    assert subsampled.PhotometricInterpretation == "YBR_FULL_422"
    assert T.DicomCineReader.stored_frame_count(subsampled) == int(subsampled.NumberOfFrames)


def test_to_grayscale_stack_is_the_frame_by_frame_conversion():
    rng = np.random.default_rng(0)
    colour = rng.integers(0, 256, size=(7, 12, 15, 3), dtype=np.uint8)
    stack = T.to_grayscale_stack(colour, "RGB", 8)
    for i in range(colour.shape[0]):
        assert np.array_equal(stack[i], T.to_grayscale(colour[i], "RGB", 8))
        reference = colour[i].astype(np.float32) @ np.asarray(T.LUMA, dtype=np.float32) / 255.0
        assert np.array_equal(stack[i], np.clip(reference, 0.0, 1.0))
    deep = rng.integers(0, 2**16, size=(5, 10, 10), dtype=np.uint16)
    stack = T.to_grayscale_stack(deep, "MONOCHROME1", 16, 100, 60000)
    reference = np.clip((deep.astype(np.float32) - 100.0) / 59900.0, 0.0, 1.0)
    assert np.array_equal(stack, np.clip(1.0 - reference, 0.0, 1.0))
    shallow = rng.integers(0, 256, size=(5, 10, 10), dtype=np.uint8)
    stack = T.to_grayscale_stack(shallow, "MONOCHROME2", 8)
    assert np.array_equal(stack, shallow.astype(np.float32) / 255.0) and stack.dtype == np.float32


def test_load_image_keeps_the_meta_dict(paths):
    d = LoadImaged(keys="image", reader=T.DicomCineReader(with_mask=True), image_only=False)(
        _item(paths)
    )
    assert set(d) >= {"image", "image_meta_dict", "label"}
    assert d["image"].shape == (12, 64, 80)
    assert "sector_mask" in d["image_meta_dict"] and "photometric" in d["image_meta_dict"]


# ----- transforms ------------------------------------------------------------------------------
def test_to_grayscaled_uses_the_meta_dict(paths):
    d = LoadImaged(keys="image", reader=T.DicomCineReader(), image_only=False)(_item(paths))
    out = T.ToGrayscaled(keys="image")(d)
    assert out["image"].shape == (12, 64, 80) and out["image"].dtype == torch.float32
    assert 0.0 <= float(out["image"].min()) and float(out["image"].max()) <= 255.0
    assert float(out["image"].max()) == pytest.approx(161.0)  # the bright sector keeps its value


def test_sector_mask_and_pad_to_squared(paths):
    d = LoadImaged(keys="image", reader=T.DicomCineReader(with_mask=True), image_only=False)(
        _item(paths)
    )
    d = T.SectorMaskd(keys="image")(T.ToGrayscaled(keys="image")(d))
    d = T.PadToSquared(keys=("image", "mask"))(d)
    assert d["image"].shape == (12, 80, 80) and d["mask"].shape == (1, 80, 80)
    assert "sector_mask" not in d["image_meta_dict"] and d["mask_source"] == "dicom"
    assert d["image"][:, :8].count_nonzero() == 0  # the padded band is black
    assert d["mask"][:, :8].count_nonzero() == 0  # and the mask is padded with zeros


def test_select_k_frames_fixed_start_and_stride():
    out = T.SelectKFramesd("image", k=3, stride=2)({"image": _cine(10)})
    assert out["frame_indices"] == [0, 2, 4] and out["image"][:, 0, 0].tolist() == [0, 2, 4]


def test_select_k_frames_clamps_start_and_stride():
    out = T.SelectKFramesd("image", k=3, stride=3, start=100)({"image": _cine(10)})
    assert out["frame_indices"] == [3, 6, 9]  # start clamped so the selection fits
    out = T.SelectKFramesd("image", k=5, stride=3)({"image": _cine(10)})
    assert out["frame_indices"] == [0, 2, 4, 6, 8]  # stride clamped to (n - 1) // (k - 1)
    out = T.SelectKFramesd("image", k=3, stride=1)({"image": _cine(2)})
    assert out["frame_indices"] == [0, 1, 0]  # cyclic tiling of a short clip
    with pytest.raises(ValueError, match="frames-leading"):
        T.SelectKFramesd("image", k=1)({"image": np.zeros((3, 1), np.uint8)})


def test_select_k_frames_evenly_spaced_windows():
    sel = T.SelectKFramesd("image", k=3, stride=1, windows_per_clip=4)
    picked = sel.select(12)  # last valid start = 9 -> starts 0, 3, 6, 9
    assert picked == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert sel.select(4)[:3] == [0, 1, 2] and len(sel.select(4)) == 12  # one start, repeated
    assert len(sel.select(2)) == 12 and len(sel.select(1)) == 12
    assert T.SelectKFramesd("image", k=2, stride=1, windows_per_clip=3).select(5) == [
        0,
        1,
        2,
        3,
        3,
        4,
    ]
    with pytest.raises(ValueError, match="windows_per_clip"):
        T.SelectKFramesd("image", k=1, windows_per_clip=0)


def test_rand_select_k_frames_draws_fresh_starts():
    sel = T.RandSelectKFramesd("image", k=3, stride=1)
    sel.set_random_state(seed=0)
    starts = [sel({"image": _cine(10)})["frame_indices"][0] for _ in range(60)]
    assert set(starts) <= set(range(8)) and len(set(starts)) > 1
    assert isinstance(sel, RandomizableTrait)
    assert not isinstance(T.SelectKFramesd("image", k=3), RandomizableTrait)


def test_adapters_keep_none_labels_and_masks():
    clip = torch.rand(3, 8, 8)
    assert T.clip_and_label({"image": clip, "label": 4})[1] == 4
    assert T.clip_and_label({"image": clip, "label": None})[1] is None
    assert T.clip_and_label({"image": clip.numpy(), "label": 4})[0].dtype == torch.float32
    out = T.clip_mask_label({"image": clip, "mask": torch.ones(1, 8, 8), "label": None})
    assert set(out) == {"image", "mask", "label"} and out["mask"].dtype == torch.bool
    assert out["mask"].shape == (8, 8) and out["label"] is None


def test_chain_layout_per_split():
    train = T.build_transform_chain("train", image_size=224, k=3, stride=1)
    assert isinstance(train[0], LoadImaged)
    assert isinstance(train[1], T.ToGrayscaled)
    assert isinstance(train[-1], T.ToTensord)
    assert sum(isinstance(t, RandomizableTrait) for t in train) == 4  # selection, 2 flips, affine
    plain = T.build_transform_chain("train", 224, 3, 1, augment=False)
    assert sum(isinstance(t, RandomizableTrait) for t in plain) == 1
    masked = T.build_transform_chain("train", 224, 3, 1, with_mask=True)
    assert sum(isinstance(t, RandomizableTrait) for t in masked) == 1  # no augmentation with a mask
    val = T.build_transform_chain("val", 224, 3, 1)
    assert isinstance(val[1], T.ToGrayscaled) and not any(
        isinstance(t, RandomizableTrait) for t in val
    )
    with pytest.raises(ValueError, match="split must be"):
        T.build_transform_chain("training", 224, 3, 1)
    with pytest.raises(ValueError, match="only defined for val/test"):
        T.build_transform_chain("train", 224, 3, 1, windows_per_clip=4)


def test_train_chain_picks_windows_and_scales_to_unit_range(paths):
    chain = Compose(T.build_transform_chain("train", 64, 3, 1, augment=False))
    chain.set_random_state(seed=0)
    out = chain(_item(paths, label=1))
    clip = out["image"].as_tensor()
    assert clip.shape == (3, 64, 64) and clip.dtype == torch.float32
    assert 0.0 <= float(clip.min()) and float(clip.max()) <= 1.0
    assert float(clip.max()) == pytest.approx(161 / 255, abs=1e-2)
    assert out["frame_indices"][1] == out["frame_indices"][0] + 1  # consecutive frames


# ----- cache datasets --------------------------------------------------------------------------
def test_make_cached_dataset_variants(paths):
    names = ("10000001_0001.dcm", "10000001_0002.dcm", "10000004_0001.dcm", "10000007_0001.dcm")
    raw = [_item(paths, name, label=i) for i, name in enumerate(names)]
    chain = T.build_transform_chain("train", 32, 3, 1, augment=False) + [Lambda(T.clip_and_label)]
    ds = T.make_cached_dataset(raw, chain, num_workers=2, seed=0)
    assert isinstance(ds, CacheDataset) and len(ds) == 4
    clip, label = ds[0]
    assert clip.shape == (3, 32, 32) and label == 0

    smart = T.make_cached_dataset(
        raw, chain, cache_num=3, replace_rate=0.34, num_workers=2, num_replace_workers=2, seed=0
    )
    assert isinstance(smart, SmartCacheDataset) and len(smart) == 3
    smart.start()
    first = [it["image_meta_dict"]["filename_or_obj"] for it in smart._cache]
    smart.update_cache()
    second = [it["image_meta_dict"]["filename_or_obj"] for it in smart._cache]
    smart.shutdown()
    assert set(first) != set(second)


def test_make_cached_dataset_accepts_a_compose_but_rejects_a_nested_one(paths):
    names = ("10000001_0001.dcm", "10000001_0002.dcm")
    raw = [_item(paths, name, label=i) for i, name in enumerate(names)]
    flat = T.build_transform_chain("train", 32, 3, 1, augment=False) + [Lambda(T.clip_and_label)]
    composed = T.make_cached_dataset(raw, Compose(flat), num_workers=2)
    assert torch.is_tensor(composed._cache[0]["image"])  # the clip, not the path, is cached

    nested = Compose([Compose(flat)])  # the inner Compose counts as Randomizable: boundary at 0

    def is_random_or_no_transform(t) -> bool:
        return isinstance(t, RandomizableTrait) or not isinstance(t, Transform)

    assert nested.get_index_of_first(is_random_or_no_transform) == 0
    assert Compose(flat).get_index_of_first(is_random_or_no_transform) > 0
    with pytest.raises(RuntimeError, match="raw datalist entries"):
        T.make_cached_dataset(raw, nested, num_workers=2)


def test_evenly_spaced():
    assert T.evenly_spaced(10, 1) == [0] and T.evenly_spaced(10, 3) == [0, 4, 9]
    assert T.evenly_spaced(3, 8) == [0, 1, 2]


def test_collate_keeps_none_labels():
    clip = torch.rand(3, 8, 8)
    labelled = T.collate_cine_batches([(clip, 4), (clip, 1)])
    assert labelled[0].shape == (2, 3, 8, 8) and torch.equal(labelled[1], torch.tensor([4, 1]))
    mixed = T.collate_cine_batches([(clip, 4), (clip, None)])
    assert mixed[0].shape == (2, 3, 8, 8) and mixed[1] == [4, None]
    dicts = T.collate_cine_batches(
        [
            {"image": clip, "mask": torch.ones(8, 8, dtype=torch.bool), "label": None},
            {"image": clip, "mask": torch.ones(8, 8, dtype=torch.bool), "label": 2},
        ]
    )
    assert dicts["image"].shape == (2, 3, 8, 8) and dicts["mask"].shape == (2, 8, 8)
    assert dicts["label"] == [None, 2]
    with pytest.raises((TypeError, RuntimeError)):  # torch's default collate rejects None labels
        default_collate([(clip, 4), (clip, None)])


# ----- the cardiac-cycle chain of the GAN --------------------------------------------------------
CYCLE_KEYS = {
    "image",
    "mask",
    "label",
    "frame_indices",
    "angle_targets",
    "angle_target_source",
    "heart_rate",
    "fps",
    "heart_rate_source",
    "frame_time_source",
}


def _cine(n: int) -> torch.Tensor:
    """An ``(n, 2, 2)`` clip whose first pixel tells the frame index."""
    clip = torch.zeros(n, 2, 2, dtype=torch.uint8)
    clip[:, 0, 0] = torch.arange(n)
    return clip


def _timed(cycle_corpus, cycle_split_dir, split="train"):
    """The cycle corpus as a raw dataset with cine timing attached."""
    root = cycle_corpus["mimic_root"]
    timing = cine.load_cine_timing(root, cycle_split_dir, workers=2)
    raw = MimicEchoDataset(root, cycle_split_dir, split=split, label_space="echoview")
    return root, cine.with_cine_timing(
        raw, root, timing, default_heart_rate=65.0, default_fps=30.0
    )[0]


def test_select_cycle_frames_takes_the_cycle_at_frame_zero():
    d = {
        "image": _cine(40),
        "mask": torch.ones(1, 2, 2),
        "n_frames": 40,
        "tau": 24.0,
        "heart_rate": 70.0,
        "fps": 28.0,
        "heart_rate_source": "dicom",
    }
    out = T.SelectCycleFramesd()(d)
    assert out["frame_indices"] == [0, 3, 6, 9, 12, 15, 18, 21, 24]
    assert out["image"].shape == (9, 2, 2)
    assert out["image"][0, 0, 0] == 0 and out["image"][-1, 0, 0] == 24
    assert out["angle_target_source"] == "phase"
    np.testing.assert_allclose(
        out["angle_targets"],
        2 * np.pi * np.diff([0, 3, 6, 9, 12, 15, 18, 21, 24]) / 24.0,
        rtol=1e-6,
    )
    assert out["angle_targets"].dtype == np.float32 and out["mask"].shape == (1, 2, 2)


def test_select_cycle_frames_uses_the_default_heart_rate_without_a_tag():
    out = T.SelectCycleFramesd(default_heart_rate=65.0, default_fps=30.0)(
        {"image": _cine(40), "n_frames": 40, "fps": 30.0}
    )
    assert out["heart_rate"] == 65.0 and out["heart_rate_source"] == "default"
    assert out["angle_target_source"] == "fixed45"
    np.testing.assert_array_equal(out["angle_targets"], np.float32(np.pi / 4))
    bare = T.SelectCycleFramesd()({"image": _cine(40)})  # no timing keys at all
    assert bare["fps"] == 30.0 and bare["heart_rate"] == 65.0
    assert bare["frame_indices"] == cine.cycle_positions(40, cine.cycle_length_frames(30.0, 65.0))


def test_rand_select_cycle_frames_draws_fresh_starts():
    def draws(seed, n=10):
        transform = T.RandSelectCycleFramesd()
        transform.set_random_state(seed=seed)
        return [transform(short)["frame_indices"] for _ in range(n)]

    short = {"image": _cine(40), "n_frames": 40, "heart_rate": 120.0, "fps": 30.0}  # tau = 15
    seeded, repeated, other = draws(1), draws(1), draws(2)
    assert seeded == repeated and seeded != other  # reproducible by the seed
    assert len({indices[0] for indices in seeded}) > 1  # a fresh first frame per access
    assert all(0 <= indices[0] <= 24 for indices in seeded)  # 0 .. 39 - 15
    assert all(indices[-1] - indices[0] == 15 for indices in seeded)
    too_short = {"image": _cine(10), "n_frames": 10, "heart_rate": 120.0, "fps": 30.0}
    with pytest.raises(ValueError, match="cannot hold a cycle"):
        T.RandSelectCycleFramesd()(too_short)


def test_select_cycle_frames_clamps_a_clip_shorter_than_its_header(monkeypatch):
    monkeypatch.setattr(T.SelectCycleFramesd, "_short_clip_warned", False)
    d = {  # the header says 40 frames, the pixels hold 10
        "image": _cine(10),
        "n_frames": 40,
        "tau": 24.0,
        "heart_rate": 70.0,
        "fps": 28.0,
        "heart_rate_source": "dicom",
    }
    with pytest.warns(UserWarning, match="shorter in pixels"):
        out = T.SelectCycleFramesd()(d)
    assert out["frame_indices"] == [0, 3, 6, 9, 9, 9, 9, 9, 9]  # clamped to the last frame
    assert out["image"].shape == (9, 2, 2)
    with warnings.catch_warnings(record=True) as caught:  # the warning is shown once
        warnings.simplefilter("always")
        T.SelectCycleFramesd()(d)
    assert not caught


def test_cycle_chain_val_caches_nine_scaled_frames(cycle_corpus, cycle_split_dir):
    root, raw = _timed(cycle_corpus, cycle_split_dir, "val")
    ds = build_cycle_dataset(
        root,
        cycle_split_dir,
        "val",
        raw=raw,
        image_size=32,
        default_heart_rate=65.0,
        default_fps=30.0,
        num_workers=2,
    )
    assert isinstance(ds, CacheDataset) and len(ds) == 3
    assert ds.data is raw and len(ds.data.datalist) == 3
    for index in range(3):
        item = ds[index]
        assert set(item) == CYCLE_KEYS
        assert item["image"].shape == (9, 32, 32) and item["image"].dtype == torch.float32
        assert 0.0 <= float(item["image"].min()) and float(item["image"].max()) <= 1.0
        assert item["mask"].shape == (9, 32, 32) and item["mask"].dtype == torch.bool
        assert item["frame_indices"][0] == 0 and item["angle_targets"].shape == (8,)
        entry = raw.datalist[index]
        if entry["heart_rate_source"] == "default":
            assert item["angle_target_source"] == "fixed45" and item["heart_rate"] == 65.0
        else:
            assert item["angle_target_source"] == "phase"
            expected = 2 * np.pi * np.diff(item["frame_indices"]) / entry["tau"]
            np.testing.assert_allclose(item["angle_targets"], expected, rtol=1e-5)
        for key in ("image", "mask"):  # deterministic chain: the same frames at every access
            assert torch.equal(item[key], ds[index][key])
        assert item["frame_indices"] == ds[index]["frame_indices"]
    colour = ds[1]  # the colour clip: the mask marks the sector on every frame
    assert colour["mask"].float().mean(dim=(1, 2)).std() < 1e-6
    assert (
        colour["image"][colour["mask"]].mean() > 0.5
        and colour["image"][~colour["mask"]].mean() < 0.05
    )


def test_cycle_chain_train_caches_the_whole_clip_and_draws_cycles(cycle_corpus, cycle_split_dir):
    root, raw = _timed(cycle_corpus, cycle_split_dir, "train")
    kwargs = dict(default_heart_rate=65.0, default_fps=30.0, num_workers=2, num_replace_workers=2)
    ds = build_cycle_dataset(
        root,
        cycle_split_dir,
        "train",
        raw=raw,
        image_size=32,
        cache_num=6,
        replace_rate=0.25,
        seed=0,
        **kwargs,
    )
    assert isinstance(ds, SmartCacheDataset) and len(ds) == 6
    cached = ds._cache[0]
    assert cached["image"].dtype == torch.uint8 and cached["image"].shape[1:] == (32, 32)
    assert cached["image"].shape[0] > 9 and cached["mask"].shape == (1, 32, 32)  # whole clip
    assert "tau" in cached and "dicom_relpath" in cached  # every key of the datalist entry

    def build(seed):  # same seed: the same cycles, access by access
        return build_cycle_dataset(
            root,
            cycle_split_dir,
            "train",
            raw=raw,
            image_size=32,
            cache_num=6,
            replace_rate=0.25,
            seed=seed,
            **kwargs,
        )

    again, other = build(0), build(1)  # three fresh datasets, as many accesses each
    starts = []
    for _ in range(10):
        mine, twin, stranger = (
            ds[0]["frame_indices"],
            again[0]["frame_indices"],
            other[0]["frame_indices"],
        )
        assert mine == twin  # reproducible by seed
        starts.append(mine[0])
        assert mine != stranger
    assert len(set(starts)) > 1  # a fresh first frame per access
    item = ds[0]
    assert set(item) == CYCLE_KEYS and item["image"].shape == (9, 32, 32)


def _labels(batch) -> list:
    label = batch["label"]
    return label.tolist() if torch.is_tensor(label) else list(label)


def test_buffer_path_gives_the_chain_items(cycle_corpus, cycle_split_dir):
    root, raw = _timed(cycle_corpus, cycle_split_dir, "train")
    plain = dict(image_size=32, default_heart_rate=65.0, default_fps=30.0, cache_rate=0.0, seed=0)
    # no-cache variants: every access runs the whole chain, both chains share one RNG state
    chain = build_cycle_dataset(root, cycle_split_dir, "train", raw=raw, **plain)
    buffer = build_cycle_dataset(root, cycle_split_dir, "train", raw=raw, buffer=True, **plain)
    items = []
    for index in range(len(raw)):
        expected, item = chain[index], buffer[index]
        assert item["image"].dtype == torch.uint8 and item["image"].shape[0] > 9  # whole clip
        assert set(item) == CYCLE_KEYS and item["mask"].shape == (32, 32)
        items.append(item)
        batch = T.collate_cycle_clips([item])
        assert batch["image"].shape == (1, 9, 32, 32) and batch["frame_indices"].shape == (1, 9)
        assert batch["frame_indices"][0].tolist() == expected["frame_indices"]
        assert torch.equal(batch["image"][0].float() / 255.0, expected["image"])  # bit for bit
        assert (expected["mask"] == expected["mask"][0]).all()  # one sector, nine frames
        assert torch.equal(batch["mask"][0], expected["mask"][0])
        assert np.array_equal(batch["angle_targets"][0].numpy(), expected["angle_targets"].numpy())
        assert _labels(batch) == [expected["label"]]
    batch = T.collate_cycle_clips(items[:3])
    assert batch["image"].shape == (3, 9, 32, 32) and batch["mask"].shape == (3, 32, 32)
    assert batch["frame_indices"].shape == (3, 9) and batch["angle_targets"].shape == (3, 8)
    assert batch["angle_target_source"] == [item["angle_target_source"] for item in items[:3]]
    unlabelled = next(i for i, entry in enumerate(raw.datalist) if entry["label"] is None)
    mixed = T.collate_cycle_clips([items[0], items[unlabelled]])
    assert mixed["image"].shape == (2, 9, 32, 32)
    assert mixed["label"] == [items[0]["label"], None]  # a list keeps the ``None``


def test_buffer_smart_cache_hands_out_its_cached_clips(cycle_corpus, cycle_split_dir):
    root, raw = _timed(cycle_corpus, cycle_split_dir, "train")
    ds = build_cycle_dataset(
        root,
        cycle_split_dir,
        "train",
        raw=raw,
        image_size=32,
        buffer=True,
        cache_num=6,
        replace_rate=0.25,
        num_workers=2,
        num_replace_workers=2,
        seed=0,
    )
    assert isinstance(ds, SmartCacheDataset) and len(ds) == 6
    for index in range(6):
        cached, item = ds._cache[index]["image"], ds[index]["image"]
        assert item.data_ptr() == cached.as_tensor().data_ptr()  # a view, not a copy
    ds.start()
    first = {it["dicom_relpath"] for it in ds._cache}
    ds.update_cache()
    second = {it["dicom_relpath"] for it in ds._cache}
    ds.shutdown()
    assert len(first - second) == 1  # ceil(6 * 0.25) = 2, capped by the one clip outside


def test_cycle_chain_rejects_a_buffer_val_chain_and_an_untimed_dataset(
    cycle_corpus, cycle_split_dir
):
    root = cycle_corpus["mimic_root"]
    with pytest.raises(ValueError, match="train path"):
        T.build_cycle_chain("val", 32, buffer=True)
    with pytest.raises(ValueError, match="split must be train or val"):
        T.build_cycle_chain("test", 32)
    raw = MimicEchoDataset(root, cycle_split_dir, split="train", label_space="echoview")
    with pytest.raises(ValueError, match="with_cine_timing"):
        build_cycle_dataset(root, cycle_split_dir, "train", raw=raw, image_size=32)
