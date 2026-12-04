"""Inference utilities: load a trained encoder and export frame embeddings of a dataset.

Export keeps every frame's posterior (``mu`` = embedding, ``logvar``) so that window and clip
aggregations can be chosen later: ``{split}_mu.npy`` is ``[N, K, d]`` float32 for *N* windows
of *K* frames (*m* evenly spaced windows per clip), ``{split}_logvar.npy`` the matching
log-variances, and ``{split}_index.parquet`` maps windows to clips, subjects, views and labels.
Inference runs in float32 with cuDNN autotuning disabled, so two exports of one run are
identical.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch.utils.data import DataLoader

from echocg_osc.config import Config
from echocg_osc.models import Encoder, backbone_stats, create_backbone
from echocg_osc.splits import write_parquet
from echocg_osc.train import load_checkpoint
from echocg_osc.transforms import collate_cine_batches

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


def load_encoder(
    run_dir: Path | str, checkpoint: str = "best.pt", device: str | torch.device = "cpu"
) -> tuple[Encoder, dict]:
    """Rebuild the encoder (backbone + latent head) of a run from one of its checkpoints."""
    run_dir = Path(run_dir)
    payload = load_checkpoint(run_dir / "checkpoints" / checkpoint)
    backbone = create_backbone(payload["backbone"], pretrained=False)
    size = int(payload["config"]["spatial_size"][0])
    encoder = Encoder(backbone, int(payload["latent_dim"]), size)
    encoder.load_state_dict(payload["encoder"])
    encoder.to(device).eval()
    return encoder, payload


def load_run_config(run_dir: Path | str, checkpoint: str = "best.pt") -> Config:
    payload = load_checkpoint(Path(run_dir) / "checkpoints" / checkpoint)
    return Config.model_validate(payload["config"])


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
) -> ExportResult:
    """Export ``[N, K, d]`` posteriors for *windows_per_clip* evenly spaced windows per clip.

    *dataset* is a val/test-style dataset (one cached item per clip, ``(m*k, S, S)`` frames)
    whose ``data`` attribute is the raw dataset with the ``datalist``; the output order is the
    datalist order, each clip contributing its *m* windows in a row.
    """
    device = torch.device(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = list(dataset.data.datalist)
    latent_dim = encoder.latent_dim
    mean, std = backbone_stats(encoder.backbone)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_cine_batches,
    )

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
        for clips, _labels in loader:
            clips = clips.to(device, non_blocking=True)
            b, t, size, _ = clips.shape
            m = t // k
            x = (clips.reshape(b * t, 1, size, size) - mean.to(device).view(1, 3, 1, 1)) / std.to(
                device
            ).view(1, 3, 1, 1)
            mu, logvar = encoder(x)
            mu_all[position : position + b, :m] = mu.float().view(b, m, k, latent_dim).cpu().numpy()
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
    np.save(mu_path, mu_all.reshape(len(entries) * windows_per_clip, k, latent_dim))
    np.save(logvar_path, logvar_all.reshape(len(entries) * windows_per_clip, k, latent_dim))
    write_parquet(
        pa.Table.from_pandas(index, schema=INDEX_SCHEMA, preserve_index=False), index_path
    )
    return ExportResult(
        mu_path,
        logvar_path,
        index_path,
        len(entries) * windows_per_clip,
        windows_per_clip,
        k,
        latent_dim,
    )


def window_mean(mu: np.ndarray) -> np.ndarray:
    """Mean over the K frames of every window: ``[N, K, d] -> [N, d]``."""
    if mu.ndim != 3:
        raise ValueError(f"expected [N, K, d], got {mu.shape}")
    return mu.mean(axis=1)


def load_embeddings(out_dir: Path | str, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    return (
        np.load(Path(out_dir) / f"{split}_mu.npy"),
        np.load(Path(out_dir) / f"{split}_logvar.npy"),
        pd.read_parquet(Path(out_dir) / f"{split}_index.parquet"),
    )
