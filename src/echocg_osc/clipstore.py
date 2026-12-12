"""A clip store: decoded clips of one preprocessing chain, kept on disk for the next run.

Every training run decoded its clips again from the dataset disk -- 51 minutes for the train
cache of a full GAN run, 29 for its few-shot cache, about 230 s for every cache swap -- and a
rotational disk reads a seeded random order at 0.3 s per clip. A clip store keeps what the
chain computes before its first random transform (the whole uint8 clip, its mask and the
metadata the chain leaves) one file per clip under ``clip_store_dir``, keyed by the clip and
by a fingerprint of everything the stored content depends on. The first run that meets a clip
stores it, every later run (and every resume) reads it from the store; ``echocg clip-store``
fills it ahead of a run, in path order.

Stored values are arrays and plain Python only (``torch.save`` /
``torch.load(weights_only=True)``); nothing is unpickled. Only what the preprocessing adds is
stored, never the dataset entry's own keys (its label, its view): those always come from the
dataset that asks.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import Compose, Transform

from echocg_osc.config import anchor

logger = logging.getLogger(__name__)

#: Bumped whenever decoding or preprocessing changes what a stored clip holds.
PREPROCESS_VERSION = 1

_PLAIN = (str, bytes, bool, int, float, type(None))


def chain_fingerprint(name: str, chain, **parameters: Any) -> str:
    """Key of everything a stored clip depends on.

    The chain's *name*, the classes of its transforms, *parameters* (image size, sector
    configuration, frame counts) and :data:`PREPROCESS_VERSION`. A changed chain gets another
    fingerprint, hence another directory: nothing stored can be served to a chain it was not
    computed for.
    """
    description = {
        "chain": name,
        "version": PREPROCESS_VERSION,
        "transforms": [type(transform).__name__ for transform in chain],
        "parameters": parameters,
    }
    digest = hashlib.sha256(
        json.dumps(description, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return digest[:16]


_METATENSOR = "__metatensor__"  # markers of what a packed value was: the classes themselves
_NDARRAY = "__ndarray__"  # (MetaTensor, numpy array) are not loadable with weights_only


def _pack(value: Any) -> Any:
    """What ``weights_only`` loads back: arrays as tensors, numpy scalars as Python, a
    ``MetaTensor`` (what MONAI's cache holds) as its tensor and its meta dictionary."""
    if isinstance(value, MetaTensor):
        return {_METATENSOR: value.as_tensor(), "meta": _pack(dict(value.meta))}
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("an array of Python objects cannot be stored")
        return {_NDARRAY: torch.from_numpy(value)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _pack(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_pack(item) for item in value)
    if isinstance(value, torch.Tensor) or isinstance(value, _PLAIN):
        return value
    raise TypeError(f"{type(value).__name__} cannot be stored")


def _unpack(value: Any) -> Any:
    """Back to what the chain computed: the same types, bit for bit."""
    if isinstance(value, dict):
        if _METATENSOR in value:
            return MetaTensor(value[_METATENSOR], meta=_unpack(value["meta"]))
        if _NDARRAY in value:
            return value[_NDARRAY].numpy()
        return {key: _unpack(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_unpack(item) for item in value]
    return value


def clip_key(item: dict) -> str:
    """Identity of a clip in a dataset entry: its path relative to the dataset root."""
    relpath = item.get("dicom_relpath")
    if relpath:
        return str(relpath)
    image = item.get("image")
    return str(image[0] if isinstance(image, (list, tuple)) else image)


class ClipStore:
    """Clips of one chain under ``<root>/<fingerprint>/<two hex digits>/<sha-256 of the key>.pt``.

    Thread-safe: the cache datasets fill and swap from a dozen threads at once. Every file is
    written whole to a temporary name and renamed, so an interrupted write leaves no partial
    clip behind. ``max_bytes`` (optional) stops the writing once the store has grown past it;
    what exists is still served. ``hits``, ``misses`` and ``bytes_written`` are counted.
    """

    def __init__(self, root: Path | str, fingerprint: str, max_bytes: int | None = None) -> None:
        self.root = Path(root).resolve() / fingerprint
        self.max_bytes = max_bytes
        self.hits = self.misses = self.writes = self.bytes_written = 0
        self._lock = threading.Lock()
        self._warned = False

    def path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / digest[:2] / f"{digest}.pt"

    def get(self, key: str) -> dict | None:
        """The stored part of a clip, or ``None``. A file that cannot be read counts as missing."""
        path = self.path(key)
        if not path.is_file():
            with self._lock:
                self.misses += 1
            return None
        try:
            stored = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001 - a truncated file: decode again, overwrite later
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            self.hits += 1
        return _unpack(stored)

    def put(self, key: str, stored: dict) -> None:
        """Write what the preprocessing added to a clip; a clip already there is left alone."""
        path = self.path(key)
        if path.is_file():
            return
        with self._lock:
            if self.max_bytes is not None and self.bytes_written >= self.max_bytes:
                return
        try:
            packed = _pack(stored)
        except TypeError as error:
            if not self._warned:
                self._warned = True
                warnings.warn(f"clip store: a clip is not stored, {error}", stacklevel=2)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
        torch.save(packed, tmp)
        os.replace(tmp, path)
        with self._lock:
            self.writes += 1
            self.bytes_written += path.stat().st_size

    def __repr__(self) -> str:
        return (
            f"ClipStore({self.root.name}, hits {self.hits}, misses {self.misses}, "
            f"written {self.writes} clips, {self.bytes_written / 1e9:.2f} GB)"
        )


class ClipStores:
    """The clip stores of one run under one directory: one per chain.

    ``for_chain`` opens (once) the store of a chain's cached part; its fingerprint covers the
    parameters given with it. ``max_bytes`` caps the growth of every store.
    """

    def __init__(self, root: Path | str, max_bytes: int | None = None) -> None:
        self.root = Path(root).resolve()
        self.max_bytes = max_bytes
        self.opened: dict[str, ClipStore] = {}

    @classmethod
    def from_config(cls, cfg) -> ClipStores | None:
        """From ``cfg.clip_store_dir`` (``None``: no store), capped by ``cfg.clip_store_max_gb``."""
        if cfg.clip_store_dir is None:
            return None
        limit = cfg.clip_store_max_gb
        return cls(anchor(cfg.clip_store_dir), int(float(limit) * 1e9) if limit else None)

    def for_chain(self, name: str, chain, **parameters: Any) -> ClipStore:
        if name not in self.opened:
            fingerprint = chain_fingerprint(name, chain, **parameters)
            self.opened[name] = ClipStore(self.root, fingerprint, self.max_bytes)
        return self.opened[name]

    def __repr__(self) -> str:
        return f"ClipStores({self.root}): " + "; ".join(repr(s) for s in self.opened.values())


class FromClipStore(Transform):
    """The cached part of a chain, served from a clip store.

    The first transform of the chain handed to a cache dataset: on a hit the decoding and the
    preprocessing are skipped, on a miss *chain* runs and its outcome is stored. Either way
    the item is the one ``chain`` computes, so a run with a store trains on what a run without
    one trains on. Not a ``Randomizable``: the cache boundary stays behind it.
    """

    def __init__(self, chain, store: ClipStore) -> None:
        self.chain = chain if isinstance(chain, Compose) else Compose(chain)
        self.store = store

    def __call__(self, item: dict) -> dict:
        key = clip_key(item)
        stored = self.store.get(key)
        if stored is not None:
            return {**item, **stored}
        outcome = self.chain(item)
        added = {
            name: value
            for name, value in outcome.items()
            if name not in item or value is not item[name]
        }
        self.store.put(key, added)
        return outcome


def serve_from_store(chain: list, store: ClipStore | None, cached: int) -> list:
    """The chain with its first *cached* transforms behind a :class:`FromClipStore`.

    Without a store the chain is returned as it is.
    """
    if store is None:
        return chain
    return [FromClipStore(chain[:cached], store), *chain[cached:]]


_WORKER: FromClipStore | None = None


def _start_worker(
    chain, root: Path, fingerprint: str, max_bytes: int | None, disk_lock=None
) -> None:
    """Initializer of a fill process: one compute thread each, its own chain and store handle.

    *disk_lock* serialises the DICOM reads of all processes: one rotational disk is then read
    one file at a time, in order, instead of sought by sixteen readers at once.
    """
    global _WORKER
    from echocg_osc import transforms

    torch.set_num_threads(1)
    transforms.DISK_LOCK = disk_lock
    _WORKER = FromClipStore(chain, ClipStore(root, fingerprint, max_bytes))


def _serve_here(store: ClipStore, chain) -> None:
    """Serve a fill in this process; its thread count and disk lock are left alone."""
    global _WORKER
    _WORKER = FromClipStore(chain, store)


def _counts(store: ClipStore) -> tuple[int, int, int, int]:
    return (store.hits, store.misses, store.writes, store.bytes_written)


def _serve(entry: dict) -> tuple[int, int, int, int]:
    """Fill one clip in a worker; returns what it added to the store's counters."""
    assert _WORKER is not None
    store = _WORKER.store
    before = _counts(store)
    _WORKER(entry)
    return tuple(after - was for after, was in zip(_counts(store), before, strict=True))


def fill(
    store: ClipStore, chain, entries: list[dict], processes: int = 1, chunksize: int = 1
) -> dict[str, int]:
    """Store every clip of *entries*, in path order: one direction over the dataset disk.

    ``chain`` is the cached part. Decoding and preprocessing cost about 0.4 s of Python per
    clip, which threads do not share: ``processes`` > 1 fills with that many processes (each
    with its own chain) whose file reads are serialised in list order. The counters of *store*
    grow by what the fill added; ``{"clips", "hits", "writes"}`` is returned.
    """
    ordered = sorted(entries, key=clip_key)
    added = [0, 0, 0, 0]  # hits, misses, writes, bytes
    if processes > 1:
        context = get_context("spawn")  # the chain travels pickled: no fork of a threaded parent
        pool = ProcessPoolExecutor(
            max_workers=int(processes),
            mp_context=context,
            initializer=_start_worker,
            initargs=(chain, store.root.parent, store.root.name, store.max_bytes, context.Lock()),
        )
    else:
        # a private handle counts this fill, as the workers count theirs
        own = ClipStore(store.root.parent, store.root.name, store.max_bytes)
        own.bytes_written = store.bytes_written
        pool = nullcontext(None)
        _serve_here(own, chain)
    done = 0
    with pool as executor:
        results = (
            executor.map(_serve, ordered, chunksize=max(1, int(chunksize)))
            if executor
            else (_serve(entry) for entry in ordered)
        )
        for deltas in results:
            added = [total + value for total, value in zip(added, deltas, strict=True)]
            done += 1
            if done % 500 == 0 or done == len(ordered):
                logger.info(
                    "clip store: %d of %d clips, %d stored, %.2f GB",
                    done,
                    len(ordered),
                    added[2],
                    added[3] / 1e9,
                )
    for name, value in zip(("hits", "misses", "writes", "bytes_written"), added, strict=True):
        setattr(store, name, getattr(store, name) + value)
    return {"clips": len(ordered), "hits": added[0], "writes": added[2]}
