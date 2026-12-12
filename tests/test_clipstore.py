"""The clip store: a clip stored by one run is the clip the next run would have decoded."""

import copy

import numpy as np
import pytest
import torch
from monai.data import MetaTensor
from monai.transforms import Compose

from echocg_osc import cine, clipstore
from echocg_osc import transforms as T
from echocg_osc.clipstore import ClipStore, ClipStores, chain_fingerprint, clip_key, fill
from echocg_osc.mimic_echo import MimicEchoDataset, build_cycle_dataset


def _timed(cycle_corpus, cycle_split_dir, split):
    raw = MimicEchoDataset(
        cycle_corpus["mimic_root"], cycle_split_dir, split=split, label_space="echoview"
    )
    timing = cine.load_cine_timing(cycle_corpus["mimic_root"], cycle_split_dir, workers=2)
    timed, _ = cine.with_cine_timing(
        raw, cycle_corpus["mimic_root"], timing, default_heart_rate=65.0, default_fps=30.0
    )
    return cycle_corpus["mimic_root"], timed


def _same(a, b) -> bool:
    """Equality of two cached items: arrays bit for bit, MetaTensors with their metadata."""
    if isinstance(a, MetaTensor) or isinstance(b, MetaTensor):
        return (
            isinstance(b, MetaTensor)
            and torch.equal(a.as_tensor(), b.as_tensor())
            and _same(dict(a.meta), dict(b.meta))
        )
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_same(x, y) for x, y in zip(a, b, strict=True))
        )
    return type(a) is type(b) and a == b


def _served(dataset) -> ClipStore:
    """The store behind the first transform of a cycle dataset."""
    transform = dataset.transform.transforms[0]
    assert isinstance(transform, clipstore.FromClipStore)
    return transform.store


def _counts(store: ClipStore) -> dict[str, int]:
    return {name: getattr(store, name) for name in ("hits", "misses", "writes")}


def _delta(before: dict[str, int], store: ClipStore) -> dict[str, int]:
    """What building a dataset added to the counters (one store serves every build of a chain)."""
    return {name: getattr(store, name) - count for name, count in before.items()}


def test_a_stored_clip_is_the_clip_the_chain_computes(cycle_corpus, cycle_split_dir, tmp_path):
    root, raw = _timed(cycle_corpus, cycle_split_dir, "train")
    kwargs = dict(
        image_size=32,
        cache_num=6,
        replace_rate=0.25,
        num_workers=2,
        num_replace_workers=2,
        seed=0,
    )
    plain = build_cycle_dataset(root, cycle_split_dir, "train", raw=raw, **kwargs)
    reference = list(plain._cache)
    plain.shutdown()

    stores = ClipStores(tmp_path / "store")
    first = build_cycle_dataset(root, cycle_split_dir, "train", raw=raw, stores=stores, **kwargs)
    assert _delta({"hits": 0, "misses": 0, "writes": 0}, _served(first)) == {
        "hits": 0,
        "misses": 6,
        "writes": 6,
    }
    assert all(_same(want, got) for want, got in zip(reference, first._cache, strict=True))
    first.shutdown()

    before = _counts(_served(first))
    second = build_cycle_dataset(root, cycle_split_dir, "train", raw=raw, stores=stores, **kwargs)
    added = _delta(before, _served(second))
    assert added["misses"] == 0 and added["writes"] == 0 and added["hits"] >= 6
    assert all(_same(want, got) for want, got in zip(reference, second._cache, strict=True))
    assert second[0]["image"].shape[-2:] == (32, 32)  # and the chain still runs on what was served
    second.shutdown()


def test_the_store_never_decides_a_label(cycle_corpus, cycle_split_dir, tmp_path):
    root, raw = _timed(cycle_corpus, cycle_split_dir, "val")
    stores = ClipStores(tmp_path / "store")
    kwargs = dict(image_size=32, num_workers=2)
    first = build_cycle_dataset(root, cycle_split_dir, "val", raw=raw, stores=stores, **kwargs)
    before = _counts(_served(first))
    retyped = copy.copy(raw)
    retyped.datalist = [dict(entry, label=99) for entry in raw.datalist]
    again = build_cycle_dataset(root, cycle_split_dir, "val", raw=retyped, stores=stores, **kwargs)
    assert [item["label"] for item in again._cache] == [99] * len(raw)
    added = _delta(before, _served(again))
    assert added["misses"] == 0 and added["hits"] >= len(raw)


def test_fingerprints_follow_the_chain(monkeypatch, tmp_path):
    chain = [T.ToGrayscaled(keys="image"), T.SectorMaskd(keys="image")]
    fingerprint = chain_fingerprint("cycle", chain, image_size=32)
    same = [T.ToGrayscaled(keys="image"), T.SectorMaskd(keys="image")]
    assert fingerprint == chain_fingerprint("cycle", same, image_size=32)
    assert fingerprint != chain_fingerprint("cycle", chain, image_size=224)
    assert fingerprint != chain_fingerprint("window", chain, image_size=32)
    assert fingerprint != chain_fingerprint("cycle", chain[:1], image_size=32)
    monkeypatch.setattr(clipstore, "PREPROCESS_VERSION", clipstore.PREPROCESS_VERSION + 1)
    assert fingerprint != chain_fingerprint("cycle", chain, image_size=32)
    path = ClipStore(tmp_path / "root", fingerprint).path("files/p1/s2/x.dcm")
    assert path.parent.parent == tmp_path / "root" / fingerprint
    assert (
        clip_key({"dicom_relpath": "a.dcm"}) == "a.dcm" and clip_key({"image": "b.dcm"}) == "b.dcm"
    )


def test_round_trip_and_broken_file(tmp_path):
    store = ClipStore(tmp_path, "abc")
    meta_tensor = MetaTensor(torch.zeros(2, 2), meta={"affine": torch.eye(2), "name": "mask"})
    store.put(
        "files/a.dcm",
        {
            "image": np.arange(4, dtype=np.uint8).reshape(2, 2),
            "meta": {"a": np.float32(1.5), "b": None, "c": [1, 2], "d": (3, 4)},
            "m": meta_tensor,
            "source": "dicom",
        },
    )
    got = store.get("files/a.dcm")
    assert isinstance(got["image"], np.ndarray) and got["image"].dtype == np.uint8
    assert np.array_equal(got["image"], np.arange(4).reshape(2, 2))
    assert got["meta"] == {"a": 1.5, "b": None, "c": [1, 2], "d": (3, 4)}
    assert _same(got["m"], meta_tensor) and got["source"] == "dicom"
    assert store.hits == 1 and store.misses == 0 and store.writes == 1
    store.put("files/a.dcm", {"image": np.ones(2, np.uint8)})  # there already: left alone
    assert np.array_equal(store.get("files/a.dcm")["image"], np.arange(4).reshape(2, 2))
    assert store.get("files/never.dcm") is None and store.misses == 1
    store.path("files/a.dcm").write_bytes(b"truncated")
    assert store.get("files/a.dcm") is None and store.misses == 2
    with pytest.raises(TypeError, match="cannot be stored"):
        clipstore._pack({"x": object()})
    capped = ClipStore(tmp_path, "cap", max_bytes=10)
    capped.put("a", {"image": np.zeros(100, np.uint8)})
    capped.put("b", {"image": np.zeros(100, np.uint8)})
    assert capped.path("a").is_file() and not capped.path("b").is_file()  # past the cap


def test_fill_writes_in_path_order(tmp_path):
    store = ClipStore(tmp_path, "f")
    calls = []

    class Recorder:
        def __call__(self, item):
            calls.append(item["dicom_relpath"])
            return {"image": np.zeros((2, 2), np.uint8)}

    entries = [
        {"dicom_relpath": p, "image": p} for p in ("files/c.dcm", "files/a.dcm", "files/b.dcm")
    ]
    counters = fill(store, Recorder(), entries)
    assert calls == sorted(calls) and counters == {"clips": 3, "hits": 0, "writes": 3}
    assert (store.hits, store.misses, store.writes) == (0, 3, 3)
    assert fill(store, Recorder(), entries) == {"clips": 3, "hits": 3, "writes": 0}  # all there


def test_fill_with_processes_stores_what_one_process_would(cycle_corpus, cycle_split_dir, tmp_path):
    root, raw = _timed(cycle_corpus, cycle_split_dir, "train")
    chain = T.build_cycle_chain("train", 32)[: T.CYCLE_CACHED_TRANSFORMS]
    entries = [
        {"image": root / entry["dicom_relpath"], "dicom_relpath": entry["dicom_relpath"]}
        for entry in raw.datalist
    ]
    reference, parallel = ClipStore(tmp_path / "one", "f"), ClipStore(tmp_path / "many", "f")
    assert fill(reference, Compose(chain), entries) == {
        "clips": len(entries),
        "hits": 0,
        "writes": len(entries),
    }
    assert fill(parallel, Compose(chain), entries, processes=2, chunksize=1) == {
        "clips": len(entries),
        "hits": 0,
        "writes": len(entries),
    }
    for entry in entries:
        key = clip_key(entry)
        assert (
            parallel.path(key).stat().st_size == reference.path(key).stat().st_size
        )  # the same bytes
        assert _same(reference.get(key), parallel.get(key))
