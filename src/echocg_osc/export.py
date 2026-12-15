"""Inference utilities: load a trained encoder and export frame embeddings of a dataset.

Export keeps every frame's embedding (the posterior mean ``mu`` of a VAE, its L2-normalised
head projection for the embedding stages) and the posterior ``logvar`` so that window and
clip aggregations can be chosen later: ``{split}_mu.npy`` is ``[N, K, d]`` float32 for *N*
windows of *K* frames (*m* evenly spaced windows per clip), ``{split}_logvar.npy`` the
matching log-variances, and ``{split}_index.parquet`` maps windows to clips, subjects, views
and labels. Inference runs in float32 with cuDNN autotuning disabled, so two exports of one
run are identical.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from monai.transforms import Compose, ScaleIntensityRanged
from torch.utils.data import DataLoader

from echocg_osc.config import Config, config_from_stored
from echocg_osc.models import EmbedHead, Encoder, backbone_stats, create_backbone, to_encoder_input
from echocg_osc.splits import write_parquet, write_text_atomic
from echocg_osc.train import load_checkpoint
from echocg_osc.transforms import build_transform_chain, collate_cine_batches

INDEX_SCHEMA = pa.schema(
    [
        ("window_id", pa.string()),
        ("clip_id", pa.string()),
        ("subject_id", pa.string()),
        ("view", pa.string()),
        ("confidence", pa.float64()),
        ("label", pa.int64()),
        ("window", pa.int64()),
    ]
)


@dataclass(frozen=True)
class ExportResult:
    mu_path: Path
    logvar_path: Path
    index_path: Path
    n_windows: int
    windows_per_clip: int
    k: int
    latent_dim: int
    embedding: str = "mu"


def load_encoder(
    run_dir: Path | str, checkpoint: str = "best.pt", device: str | torch.device = "cpu"
) -> tuple[Encoder, dict]:
    """Rebuild the encoder (backbone + latent head, plus the embedding head of stages 2-3)
    of a run from one of its checkpoints."""
    run_dir = Path(run_dir)
    payload = load_checkpoint(run_dir / "checkpoints" / checkpoint)
    backbone = create_backbone(payload["backbone"], pretrained=False)
    size = int(payload["config"]["spatial_size"][0])
    embed_head = None
    if payload.get("embed_head"):
        embed_head = EmbedHead(
            int(payload["latent_dim"]), int(payload["embed_dim"]), payload["embed_head"]
        )
    encoder = Encoder(backbone, int(payload["latent_dim"]), size, embed_head)
    encoder.load_state_dict(payload["encoder"])
    encoder.to(device).eval()
    return encoder, payload


def load_run_config(run_dir: Path | str, checkpoint: str = "best.pt") -> Config:
    """The configuration a stored run was trained with, retired fields of old runs dropped."""
    payload = load_checkpoint(Path(run_dir) / "checkpoints" / checkpoint)
    return config_from_stored(payload["config"])


def export_embeddings(
    dataset,
    encoder: Encoder,
    out_dir: Path | str,
    split: str,
    *,
    k: int,
    windows_per_clip: int,
    batch_size: int = 32,
    num_workers: int = 0,
    device: str | torch.device = "cpu",
    checkpoint: str | None = None,
    entries: Iterable[dict] | None = None,
    windows: Iterator[np.ndarray] | None = None,
) -> ExportResult:
    """Export ``[N, K, d]`` embeddings for *windows_per_clip* evenly spaced windows per clip.

    Each window's frames go through ``encoder.embed``: the posterior mean for a VAE run
    (``embedding == "mu"``), its L2-normalised head projection for the embedding stages
    (``"l2"``). ``{split}_mu.npy`` holds the embeddings, ``{split}_logvar.npy`` the matching
    log-variances of the raw forward pass (so the VAE posteriors stay exportable).

    *dataset* is a val/test-style dataset (one cached item per clip, ``(m*k, S, S)`` frames)
    whose ``data`` attribute is the raw dataset with the ``datalist``; the output order is the
    datalist order, each clip contributing its *m* windows in a row. ``export.json`` next to
    the files records, per split, the *checkpoint* the export came from, its shapes and the
    embedding kind.

    *windows* (from :func:`decode_windows`) replaces the loader: uint8 clips decoded apart
    from this process, scaled on the device to the chain's floats; *dataset* may then be
    ``None`` when *entries* is given.
    """
    device = torch.device(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = list(entries) if entries is not None else list(dataset.data.datalist)
    latent_dim = encoder.embed_dim if encoder.l2 else encoder.latent_dim
    mean, std = backbone_stats(encoder.backbone)
    if windows is None:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_cine_batches,
        )
        batches = (clips for clips, _labels in loader)
    else:
        batches = _batched(windows, batch_size)

    embedding_kind = "l2" if encoder.l2 else "mu"
    mu_all = np.full((len(entries), windows_per_clip, k, latent_dim), np.nan, dtype=np.float32)
    logvar_all = np.full_like(mu_all, np.nan)
    cudnn_flags = (
        torch.backends.cudnn.flags(benchmark=False, deterministic=True)
        if device.type == "cuda"
        else nullcontext()
    )
    was_training = encoder.training
    encoder.eval()
    position = 0
    with torch.inference_mode(), cudnn_flags:
        for clips in batches:
            if not torch.is_tensor(clips):
                clips = torch.from_numpy(clips)
            clips = clips.to(device, non_blocking=True)
            if clips.dtype == torch.uint8:
                clips = clips.to(torch.float32) / 255.0  # the chain's ScaleIntensityRanged
            b, t, size, _ = clips.shape
            m = t // k
            x = to_encoder_input(clips.reshape(b * t, 1, size, size), mean, std)
            mu, logvar = encoder(x)
            emb = encoder.project(mu)
            mu_all[position : position + b, :m] = (
                emb.float().view(b, m, k, latent_dim).cpu().numpy()
            )
            logvar_all[position : position + b, :m] = (
                logvar.float().view(b, m, k, latent_dim).cpu().numpy()
            )
            position += b
    encoder.train(was_training)

    index = pd.DataFrame(
        {
            "window_id": [
                f"{Path(str(e['image'])).stem}@w{j:02d}"
                for e in entries
                for j in range(windows_per_clip)
            ],
            "clip_id": [
                Path(str(e["image"])).stem for e in entries for _ in range(windows_per_clip)
            ],
            "subject_id": [str(e["subject_id"]) for e in entries for _ in range(windows_per_clip)],
            "view": [str(e.get("view") or "") for e in entries for _ in range(windows_per_clip)],
            "confidence": [
                np.nan if e.get("confidence") is None else float(e["confidence"])
                for e in entries
                for _ in range(windows_per_clip)
            ],
            "label": [
                -1 if e.get("label") is None else int(e["label"])
                for e in entries
                for _ in range(windows_per_clip)
            ],
            "window": [j for _ in entries for j in range(windows_per_clip)],
        }
    )
    mu_path = out_dir / f"{split}_mu.npy"
    logvar_path = out_dir / f"{split}_logvar.npy"
    index_path = out_dir / f"{split}_index.parquet"
    flat_mu = mu_all.reshape(len(entries) * windows_per_clip, k, latent_dim)
    flat_logvar = logvar_all.reshape(flat_mu.shape)
    table = pa.Table.from_pandas(index, schema=INDEX_SCHEMA, preserve_index=False)
    # the three files are written whole next to the target, then swapped in within milliseconds:
    # an interrupted export never leaves a half-written file behind
    staging = out_dir / ".staging"
    staging.mkdir(exist_ok=True)
    try:
        np.save(staging / mu_path.name, flat_mu)
        np.save(staging / logvar_path.name, flat_logvar)
        write_parquet(table, staging / index_path.name)
        for name in (mu_path.name, logvar_path.name, index_path.name):
            os.replace(staging / name, out_dir / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    manifest_path = out_dir / "export.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    manifest[split] = {
        "checkpoint": checkpoint,
        "n_windows": int(flat_mu.shape[0]),
        "k": int(k),
        "latent_dim": int(latent_dim),
        "windows_per_clip": int(windows_per_clip),
        "embedding": embedding_kind,
    }
    write_text_atomic(manifest_path, json.dumps(manifest, indent=2) + "\n")
    return ExportResult(
        mu_path,
        logvar_path,
        index_path,
        len(entries) * windows_per_clip,
        windows_per_clip,
        k,
        latent_dim,
        embedding_kind,
    )


def window_mean(mu: np.ndarray) -> np.ndarray:
    """Mean over the K frames of every window: ``[N, K, d] -> [N, d]``."""
    if mu.ndim != 3:
        raise ValueError(f"expected [N, K, d], got {mu.shape}")
    return mu.mean(axis=1)


def _batched(items: Iterable[np.ndarray], size: int) -> Iterator[np.ndarray]:
    """Stack *items* (``[m*k, S, S]`` uint8) into batches of *size* clips: ``[B, m*k, S, S]``."""
    for group in itertools.batched(items, size):
        yield np.stack(group)


_DECODER: Compose | None = None


def _start_decoder(
    frames_per_clip: int,
    image_size: int,
    windows_per_clip: int,
    threads: int,
    disk_lock=None,
) -> None:
    """Initializer of a decoding process: the evaluation chain up to its scaling.

    With *threads* set (a worker process) torch runs on one thread: the processes share the
    cores. In the calling process (``threads=0``) nothing is changed. *disk_lock* serialises
    the DICOM opens of all processes: one rotational disk is read one file at a time, in
    order, instead of sought by eight readers at once.
    """
    global _DECODER
    if threads:
        torch.set_num_threads(1)
    from echocg_osc import transforms

    transforms.DISK_LOCK = disk_lock
    chain = build_transform_chain(
        "val",
        int(image_size),
        int(frames_per_clip),
        windows_per_clip=int(windows_per_clip),
        select_early=True,  # the lazy reader: only the m*k selected frames are decoded
    )
    cut = next(i for i, t in enumerate(chain) if isinstance(t, ScaleIntensityRanged))
    _DECODER = Compose(chain[:cut])


def _decode(entry: dict) -> np.ndarray:
    clip = _DECODER(dict(entry))["image"]
    return (clip.as_tensor() if hasattr(clip, "as_tensor") else torch.as_tensor(clip)).numpy()


def decode_windows(
    entries: Iterable[dict],
    *,
    frames_per_clip: int,
    image_size: int,
    windows_per_clip: int,
    processes: int = 1,
) -> Iterator[np.ndarray]:
    """Evaluation windows of *entries* as uint8 ``[m*k, S, S]``, one array per clip, in order.

    The frames of the val chain of ``build_dataset`` (either corpus: the entries carry the
    DICOM paths) up to its scaling: ``frames.float() / 255`` is the float32 clip that chain
    returns. Decoding is Python-bound (about 0.4 s per clip, which threads do not share):
    ``processes`` > 1 decodes with that many processes whose file reads are serialised in list
    order. The export pass of the few-shot notebooks -- 10 805 clips in 107 min on the calling
    thread -- is a matter of minutes then.
    """
    params = (int(frames_per_clip), int(image_size), int(windows_per_clip))
    if processes <= 1:
        _start_decoder(*params, threads=0)
        for entry in entries:
            yield _decode(entry)
        return
    context = get_context(
        "spawn"
    )  # built from parameters in every process: no fork of a threaded parent
    with ProcessPoolExecutor(
        max_workers=int(processes),
        mp_context=context,
        initializer=_start_decoder,
        initargs=(*params, 1, context.Lock()),
    ) as pool:
        yield from pool.map(_decode, list(entries), chunksize=2)


def load_embeddings(out_dir: Path | str, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """The export of one split; three files that do not belong together are an error."""
    out_dir = Path(out_dir)
    mu = np.load(out_dir / f"{split}_mu.npy")
    logvar = np.load(out_dir / f"{split}_logvar.npy")
    index = pd.read_parquet(out_dir / f"{split}_index.parquet")
    if mu.ndim != 3 or logvar.shape != mu.shape or len(index) != mu.shape[0]:
        raise ValueError(
            f"the export of {split} in {out_dir} is mixed: mu {mu.shape}, logvar "
            f"{logvar.shape}, {len(index)} index rows; export the split again"
        )
    return mu, logvar, index
