from pathlib import Path

import numpy as np
import pytest
import torch
from monai.data import Dataset as MonaiDataset
from monai.data import PersistentDataset
from monai.transforms import Compose, Lambda, LoadImaged, RandomizableTrait
from torch.utils.data import default_collate

from echocg_osc import transforms as T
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


def test_adapters_carry_the_dropout_copy():
    """``clip_mask_label`` keeps the chain's input copy as a float32 clip; the uint8 adapter
    keeps it raw uint8 like the image it copies; without the copy nothing is added."""
    clip = torch.rand(3, 8, 8)
    raw = (clip * 255).to(torch.uint8)
    base = {"image": raw, "mask": torch.ones(1, 8, 8), "label": None, T.AUG_INPUT_KEY: raw}
    out = T.clip_mask_label_uint8(base)
    assert set(out) == {"image", T.AUG_INPUT_KEY, "mask", "label"}
    assert out["image"].dtype == out[T.AUG_INPUT_KEY].dtype == torch.uint8
    floats = T.clip_mask_label({**base, "image": clip})
    assert floats[T.AUG_INPUT_KEY].dtype == torch.float32
    assert T.AUG_INPUT_KEY not in T.clip_mask_label(
        {"image": clip, "mask": torch.ones(1, 8, 8), "label": 3}
    )


def test_dropout_transform_cuts_holes_into_the_copy_only():
    """The chain's last step: ``CopyItemsd`` duplicates the image, ``RandCoarseDropoutd``
    zeroes regions of the COPY only -- the reconstruction target stays exact, and the uint8
    scale-on-device copy keeps its dtype."""
    from monai.transforms import CopyItemsd, RandCoarseDropoutd

    def dropout_chain():
        chain = Compose(
            [
                CopyItemsd(keys="image", times=1, names=T.AUG_INPUT_KEY),
                RandCoarseDropoutd(
                    keys=T.AUG_INPUT_KEY, holes=1, spatial_size=16, fill_value=0.0, prob=1.0
                ),
            ]
        )
        chain.set_random_state(seed=0)
        return chain

    image = torch.ones(3, 16, 16) * 0.5
    out = dropout_chain()({"image": image})
    assert torch.equal(out["image"], image)  # the target is untouched
    assert out[T.AUG_INPUT_KEY].shape == image.shape
    assert (out[T.AUG_INPUT_KEY] == 0).all()  # the hole spans the whole frame here
    raw = torch.full((3, 16, 16), 200, dtype=torch.uint8)
    out8 = dropout_chain()({"image": raw})
    assert out8[T.AUG_INPUT_KEY].dtype == torch.uint8 and (out8[T.AUG_INPUT_KEY] == 0).all()


def test_chain_layout_per_split():
    from monai.transforms import RandGaussianNoised

    train = T.build_transform_chain("train", image_size=224, k=3, stride=1)
    assert isinstance(train[0], LoadImaged)
    assert isinstance(train[1], T.ToGrayscaled)
    assert isinstance(train[-1], T.ToTensord)
    assert sum(isinstance(t, RandomizableTrait) for t in train) == 2  # selection + noise
    noise = [t for t in train if isinstance(t, RandGaussianNoised)]
    assert len(noise) == 1
    # the dict wrapper gates the probability; the inner array transform holds mean/std
    assert noise[0].prob == 0.5
    assert noise[0].rand_gaussian_noise.mean == 0.0
    assert noise[0].rand_gaussian_noise.std == pytest.approx(T.TRAIN_NOISE_STD)
    plain = T.build_transform_chain("train", 224, 3, 1, augment=False)
    assert sum(isinstance(t, RandomizableTrait) for t in plain) == 1  # only the selection
    masked = T.build_transform_chain("train", 224, 3, 1, with_mask=True)
    assert sum(isinstance(t, RandomizableTrait) for t in masked) == 2  # the noise ignores the mask
    val = T.build_transform_chain("val", 224, 3, 1)
    assert isinstance(val[1], T.ToGrayscaled) and not any(
        isinstance(t, RandomizableTrait) for t in val
    )
    test_chain = T.build_transform_chain("test", 224, 3, 1)
    assert not any(isinstance(t, RandomizableTrait) for t in test_chain)
    with pytest.raises(ValueError, match="split must be"):
        T.build_transform_chain("training", 224, 3, 1)
    with pytest.raises(ValueError, match="only defined for val/test"):
        T.build_transform_chain("train", 224, 3, 1, windows_per_clip=4)


def test_coarse_dropout_is_the_last_step_of_the_train_chain():
    """``coarse_dropout=True`` ends the train chain with the input copy and the dropout on
    the copy; the default chains (and val) never carry it."""
    from monai.transforms import CopyItemsd, RandCoarseDropoutd

    chain = T.build_transform_chain("train", 224, 3, 1, coarse_dropout=True)
    assert isinstance(chain[-3], T.ToTensord)
    assert isinstance(chain[-2], CopyItemsd)
    assert isinstance(chain[-1], RandCoarseDropoutd)
    assert chain[-1].keys == (T.AUG_INPUT_KEY,)
    assert chain[-1].prob == T.TRAIN_DROPOUT_PROB
    assert sum(isinstance(t, RandomizableTrait) for t in chain) == 3  # selection + noise + dropout
    default = T.build_transform_chain("train", 224, 3, 1)
    assert not any(isinstance(t, (CopyItemsd, RandCoarseDropoutd)) for t in default)
    val = T.build_transform_chain("val", 224, 3, 1, coarse_dropout=True)
    assert not any(isinstance(t, (CopyItemsd, RandCoarseDropoutd)) for t in val)


def test_coarse_dropout_chain_keeps_the_target_exact(paths, monkeypatch):
    """End to end over a real clip: the items carry the dropped copy as the encoder input and
    the untouched image as the reconstruction target."""
    # one hole = the whole frame: the geometry is read from the constants at build time (the
    # d-wrapper does not forward later attribute changes to its inner dropper)
    monkeypatch.setattr(T, "TRAIN_DROPOUT_HOLES", (1, None))
    monkeypatch.setattr(T, "TRAIN_DROPOUT_SPATIAL_SIZE", (32, None))
    chain = T.build_transform_chain("train", 32, 3, 1, with_mask=True, coarse_dropout=True, seed=0)
    chain[-1].prob = 1.0  # force the dropout (the gate is random at the default 0.5)
    out = Compose(chain + [Lambda(T.clip_mask_label)])(_item(paths, label=1))
    assert set(out) == {"image", T.AUG_INPUT_KEY, "mask", "label"}
    image, dropped = out["image"], out[T.AUG_INPUT_KEY]
    assert image.shape == dropped.shape == (3, 32, 32) and image.dtype == torch.float32
    assert (dropped == 0).all() and image.max() > 0  # the input copy is dropped, the target not


def test_train_chain_picks_windows_and_scales_to_unit_range(paths):
    chain = Compose(T.build_transform_chain("train", 64, 3, 1, augment=False))
    chain.set_random_state(seed=0)
    out = chain(_item(paths, label=1))
    clip = out["image"].as_tensor()
    assert clip.shape == (3, 64, 64) and clip.dtype == torch.float32
    assert 0.0 <= float(clip.min()) and float(clip.max()) <= 1.0
    assert float(clip.max()) == pytest.approx(161 / 255, abs=1e-2)
    assert out["frame_indices"][1] == out["frame_indices"][0] + 1  # consecutive frames


# ----- persistent clip cache ---------------------------------------------------------------------
def _train_chain(paths, labels=None):
    names = ("10000001_0001.dcm", "10000001_0002.dcm", "10000004_0001.dcm", "10000007_0001.dcm")
    labels = labels or list(range(len(names)))
    raw = [_item(paths, name, label=label) for name, label in zip(names, labels, strict=False)]
    chain = T.build_transform_chain("train", 32, 3, 1, augment=False) + [Lambda(T.clip_and_label)]
    return raw, chain


def test_chain_fingerprint_changes_only_with_cached_content():
    base = dict(
        corpus="mimic-echo",
        split="train",
        image_size=224,
        k=3,
        stride=1,
        store_dtype=np.uint8,
        with_mask=True,
        windows_per_clip=1,
        select_early=False,
        scale_on_device=True,
        sector=None,
    )
    reference = T.chain_fingerprint(**base)
    assert len(reference) == 16 and reference == T.chain_fingerprint(**base)
    for key, value in (
        ("image_size", 128),
        ("k", 4),
        ("stride", 2),
        ("store_dtype", np.float32),
        ("with_mask", False),
        ("windows_per_clip", 4),
        ("select_early", True),
        ("scale_on_device", False),
        ("sector", {"threshold": 0.05, "closing_radius": 3}),
    ):
        assert T.chain_fingerprint(**{**base, key: value}) != reference, key
    assert T.chain_fingerprint(**{**base, "corpus": "cameo"}) != reference
    assert T.chain_fingerprint(**{**base, "split": "val"}) != reference


def test_make_persistent_dataset_caches_files_and_serves_without_the_dicom(tmp_path, paths):
    """A second access reads the cache FILE: the DICOM can even be gone, and the file loads
    with ``torch.load(weights_only=True)``. Runs on its own copies of the DICOMs (they get
    deleted); the shared corpus fixture must stay intact for the other tests."""
    import shutil

    names = ("10000001_0001.dcm", "10000001_0002.dcm", "10000004_0001.dcm", "10000007_0001.dcm")
    raw = []
    for label, name in enumerate(names):
        source = Path(_path(paths, name))
        local = tmp_path / name
        shutil.copy(source, local)
        raw.append({"image": str(local), "label": label})
    chain = T.build_transform_chain("train", 32, 3, 1, augment=False) + [Lambda(T.clip_and_label)]
    cache_dir = tmp_path / "cache"
    ds = T.make_persistent_dataset(raw, chain, cache_dir=cache_dir, seed=0)
    assert isinstance(ds, T.PersistentClipDataset)
    clip, label = ds[0]
    assert clip.shape == (3, 32, 32) and label == 0 and clip.dtype == torch.float32
    items = [ds[i] for i in range(len(ds))]  # every access past the first hits its file
    files = sorted(cache_dir.glob("*.pt"))
    assert len(files) == len(raw)  # one file per clip, written on first use
    payload = torch.load(files[0], weights_only=True)  # numpy scalars would break here
    assert torch.is_tensor(payload["image"])
    # a fresh dataset over the RAW ENTRIES with the DICOMs removed: the cache serves it
    ds2 = T.make_persistent_dataset(raw, chain, cache_dir=cache_dir, seed=0)
    for entry in raw:
        Path(entry["image"]).unlink()
    served = [ds2[i] for i in range(len(ds2))]
    assert [s[1] for s in served] == [b[1] for b in items]
    assert torch.equal(served[0][0], clip)  # the same first draw, served from the file


def test_persistent_cache_overlays_the_current_metadata(tmp_path, paths):
    """Cache files are keyed by the DICOM path: a hit must carry the CURRENT label."""
    raw, chain = _train_chain(paths, labels=[0, 1, 2, 3])
    cache_dir = tmp_path / "cache"
    first = T.make_persistent_dataset(raw, chain, cache_dir=cache_dir, seed=0)
    clip, label = first[1]
    assert label == 1
    changed = [
        _item(paths, name, label=7)
        for name in (
            "10000001_0001.dcm",
            "10000001_0002.dcm",
            "10000004_0001.dcm",
            "10000007_0001.dcm",
        )
    ]
    second = T.make_persistent_dataset(changed, chain, cache_dir=cache_dir, seed=0)
    clip2, label2 = second[1]
    assert label2 == 7  # the new label, not the cached one
    assert torch.equal(clip2, clip)  # the same pixels


def test_persistent_train_chain_counts_mask_sources(tmp_path, paths):
    from monai.transforms import ScaleIntensityRanged, ToTensord

    raw = [
        _item(paths, name, label=label)
        for label, name in enumerate(("10000001_0001.dcm", "10000001_0002.dcm"))
    ]
    chain = T.build_transform_chain("train", 32, 3, 1, augment=False, with_mask=True)
    # the scale-on-device train chain: scaling and the to-tensor step move to the device
    chain = [t for t in chain if not isinstance(t, (ScaleIntensityRanged, ToTensord))]
    chain.append(Lambda(T.clip_mask_label_uint8))
    ds = T.make_persistent_dataset(raw, chain, cache_dir=tmp_path / "cache", seed=0)
    for i in range(len(ds)):
        ds[i]
    # sector masks come from the DICOM region or, for the rect fixtures, the threshold fallback
    assert set(ds.mask_sources) <= {"dicom", "image"}
    assert sum(ds.mask_sources.values()) == len(raw)


def test_make_persistent_dataset_rejects_a_nested_compose(tmp_path, paths):
    raw, chain = _train_chain(paths)
    nested = Compose([Compose(chain)])
    with pytest.raises(RuntimeError, match="raw datalist entries"):
        T.make_persistent_dataset(raw, nested, cache_dir=tmp_path / "cache")


def test_no_cache_selects_a_plain_dataset_and_the_lazy_reader(tmp_path, paths):
    raw, chain = _train_chain(paths)
    ds = T.make_persistent_dataset(raw, chain, cache_dir=None)
    assert isinstance(ds, MonaiDataset) and not isinstance(ds, PersistentDataset)
    clip, label = ds[0]
    assert clip.shape == (3, 32, 32) and label == 0


def test_compose_dataset_shares_a_cache_across_augment_and_seed(tmp_path, paths):
    """The per-chain directory ignores ``augment``/``seed`` (post-boundary) but splits on
    everything that changes the cached content."""
    raw, _ = _train_chain(paths)
    kwargs = dict(
        corpus="mimic-echo",
        split="train",
        image_size=32,
        frames_per_clip=3,
        with_mask=True,
        cache_dir=tmp_path / "cache",
        scale_on_device=True,
    )
    a = T.compose_dataset(raw, seed=1, augment=False, **kwargs)
    b = T.compose_dataset(raw, seed=2, augment=False, **kwargs)
    assert a.cache_dir == b.cache_dir
    c = T.compose_dataset(raw, seed=1, augment=False, **{**kwargs, "image_size": 64})
    assert c.cache_dir != a.cache_dir
    d = T.compose_dataset(
        raw,
        seed=1,
        augment=False,
        cache_dir=None,
        **{k: v for k, v in kwargs.items() if k != "cache_dir"},
    )
    assert not isinstance(d, T.PersistentClipDataset)


def test_cache_disk_estimate():
    assert T.cache_disk_estimate(0, 0) == 0
    assert T.cache_disk_estimate(1000, 100) == 1000 * 4 * 1024**2 + 100 * 600_000


def test_scale_on_device_strips_the_noise(tmp_path, paths):
    """uint8 clips cannot carry the Gaussian noise (MONAI converts to float): the
    scale-on-device chain strips it, the trainer adds it on the GPU instead; the standard
    chain keeps the MONAI transform in the scaled [0, 1] domain."""
    from monai.transforms import RandGaussianNoised, ScaleIntensityRanged, ToTensord

    raw = [
        _item(paths, name, label=label)
        for label, name in enumerate(("10000001_0001.dcm", "10000001_0002.dcm"))
    ]
    kwargs = dict(
        corpus="mimic-echo",
        split="train",
        image_size=32,
        frames_per_clip=3,
        with_mask=True,
        augment=True,
        cache_dir=tmp_path / "cache",
        scale_on_device=True,
        seed=0,
    )
    scaled = T.compose_dataset(raw, **kwargs)
    chain = scaled.transform.transforms
    assert not any(isinstance(t, RandGaussianNoised) for t in chain)
    assert not any(isinstance(t, (ScaleIntensityRanged, ToTensord)) for t in chain)
    clip = scaled[0]["image"]
    assert clip.dtype == torch.uint8
    # the standard path keeps the transform in the scaled [0, 1] domain
    float_chain = T.compose_dataset(raw, **{**kwargs, "scale_on_device": False, "cache_dir": None})
    float_noise = [t for t in float_chain.transform.transforms if isinstance(t, RandGaussianNoised)]
    assert len(float_noise) == 1
    assert float_noise[0].rand_gaussian_noise.std == pytest.approx(T.TRAIN_NOISE_STD)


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


# ----- smart cache RAM pool (SmartPersistentClipDataset) ------------------------------------------
def test_smart_cache_pool_serves_the_same_items_as_the_persistent_dataset(tmp_path, paths):
    """Every pool slot holds the boundary item (the whole pre-selection clip) of its original
    clip, and the full chain on the pool equals the chain on the persistent dataset for the
    same random draw."""
    raw, chain = _train_chain(paths)
    persistent = T.make_persistent_dataset(raw, chain, cache_dir=tmp_path / "cache", seed=0)
    pool = T.make_smart_clip_dataset(persistent, cache_num=3, seed=11, progress=False)
    assert isinstance(pool, T.SmartPersistentClipDataset)
    assert len(pool) == 3 and len(pool._order) == len(raw)
    for pos, original in enumerate(pool._order[: len(pool)]):
        cached = pool._cache[pos]
        boundary = persistent._boundary_item(original)
        assert torch.equal(cached["image"], boundary["image"])
    persistent.transform.set_random_state(3)
    a = persistent[pool._order[0]][0]
    persistent.transform.set_random_state(3)
    b = pool[0][0]
    assert torch.equal(a, b)


def test_smart_cache_pool_keeps_the_random_suffix_per_access(tmp_path, paths):
    """The pool caches the pre-selection clip only: two accesses of one slot draw different
    frame windows (the augmentation stays alive)."""
    raw, _ = _train_chain(paths)
    chain = T.build_transform_chain(
        "train", 32, 3, 1, augment=False
    )  # no adapter: keeps the audit key
    persistent = T.make_persistent_dataset(raw, chain, cache_dir=tmp_path / "cache", seed=0)
    pool = T.make_smart_clip_dataset(persistent, cache_num=3, seed=11, progress=False)
    windows = {tuple(int(i) for i in pool[0]["frame_indices"]) for _ in range(6)}
    assert len(windows) > 1


def test_smart_cache_pool_delegates_the_mask_sources(tmp_path, paths):
    from monai.transforms import ScaleIntensityRanged, ToTensord

    names = ("10000001_0001.dcm", "10000001_0002.dcm", "10000004_0001.dcm", "10000007_0001.dcm")
    raw = [_item(paths, name, label=i) for i, name in enumerate(names)]
    chain = T.build_transform_chain("train", 32, 3, 1, augment=False, with_mask=True)
    chain = [t for t in chain if not isinstance(t, (ScaleIntensityRanged, ToTensord))]
    chain.append(Lambda(T.clip_mask_label_uint8))
    persistent = T.make_persistent_dataset(raw, chain, cache_dir=tmp_path / "cache", seed=0)
    pool = T.make_smart_clip_dataset(persistent, cache_num=3, progress=False)
    assert (
        pool.mask_sources is persistent.mask_sources
    )  # _write_mask_sources reads it through getattr
    for pos in range(len(pool)):
        pool[pos]
    assert sum(pool.mask_sources.values()) == 3  # one count per filled slot, no more


def test_make_smart_clip_dataset_passes_through_when_disabled(tmp_path, paths):
    raw, chain = _train_chain(paths)
    persistent = T.make_persistent_dataset(raw, chain, cache_dir=tmp_path / "cache", seed=0)
    assert T.make_smart_clip_dataset(persistent, cache_num=0) is persistent
    plain = MonaiDataset(data=raw)  # no disk-cache layer: nothing to wrap
    assert T.make_smart_clip_dataset(plain, cache_num=2) is plain
    with pytest.warns(UserWarning, match="CacheDataset"):
        assert T.make_smart_clip_dataset(persistent, cache_num=len(persistent)) is persistent


def test_smart_cache_order_is_a_seeded_shuffle(tmp_path, paths):
    raw, chain = _train_chain(paths)
    persistent = T.make_persistent_dataset(raw, chain, cache_dir=tmp_path / "cache", seed=0)
    a = T.make_smart_clip_dataset(persistent, cache_num=3, seed=11, progress=False)
    b = T.make_smart_clip_dataset(persistent, cache_num=3, seed=11, progress=False)
    c = T.make_smart_clip_dataset(persistent, cache_num=3, seed=12, progress=False)
    expected = np.random.RandomState(11).permutation(len(raw)).tolist()
    assert a._order == expected and b._order == expected
    assert c._order != expected
    assert sorted(a._order) == list(range(len(raw)))


def test_smart_cache_pool_lifecycle_smoke(tmp_path, paths):
    raw, chain = _train_chain(paths)
    persistent = T.make_persistent_dataset(raw, chain, cache_dir=tmp_path / "cache", seed=0)
    pool = T.make_smart_clip_dataset(persistent, cache_num=3, replace_rate=0.5, progress=False)
    pool.start()
    assert pool.is_started()
    pool.update_cache()  # replaces one slot (ceil(3*0.5)=2, capped by len-cache_num=1)
    assert pool.is_started()
    clip, label = pool[0]
    assert clip.shape == (3, 32, 32) and label is not None
    pool.shutdown()
    assert not pool.is_started()
