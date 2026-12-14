"""Trainer of the progressive GAN with the cardiac-cycle constraint (``echocg train-gan``).

The frame encoder of the VAE (:class:`echocg_osc.models.Encoder`) is trained as the encoder of
an RDCGAN-style GAN whose generator and discriminator grow from the coarsest resolution to
the frame size, with a cycle loss on nine frames of one cardiac cycle. Nothing of the VAE
objective survives: no KL, no reparameterisation (the posterior mean is used), no scheduler,
no ``best.pt``.

One optimizer step
------------------
The real frames for the discriminator and the reconstruction target are cycle frames of every
clip of the batch -- nine per clip, or ``gan.frames_per_clip`` of them drawn at random when
the cycle loss is off, so that a step of ``gan.batch_clips`` clips holds more scenes for the
same number of frames (nine frames of one clip share the view, the patient and the probe) --
downsampled to the current resolution by area interpolation (the sector mask by nearest
neighbour). ``z`` is one vector per frame from a generator of its own, one set per step.

1. **D**: ``L_D = BCE(D(x), 1) + BCE(D(G(z)), 0)`` -- or the hinge loss with
   ``gan.gan_loss = hinge`` -- Adam, ``gan.lr_discriminator``.
2. ``gan.enc_gen_rounds`` times **E** (AdamW, ``lr``, ``weight_decay``, gradient clipped at
   ``grad_clip``): ``h = E(x)`` posterior means (of unit length with ``gan.l2_embed``, the
   default of ``configs/gan.yaml``: nothing else bounds the scale of an embedding) and
   ``L_E = rec + BCE(D(G(h)), 1) + lambda_cycle * cycle`` with the masked reconstruction of
   the cycle frames.
3. each round **G** (Adam, ``gan.lr_generator``, gradient clipped at ``gan.grad_clip_g`` when
   set) with ``h`` detached: ``L_G = BCE(D(G(z)), 1) + rec + BCE(D(G(h)), 1)``.

A fade-in starts from an output the discriminator separates at once -- the image of the
previous level, doubled -- and the saturated adversarial term then drives every block of the
generator, the old ones included, which cannot remove what the new block has to learn: in
four full runs the reconstruction path broke there. Three switches tame it: the previous head
doubled smoothly (``gan.upsample_previous = bilinear``), the generator's blocks of the
previous levels frozen for the first ``gan.freeze_old_steps`` steps of the level, and its
gradient clipped (``gan.grad_clip_g``); the hinge loss keeps the discriminator's logits from
going beyond the margin on the frames it is trained on. All off by default.

The encoder runs under autocast (``amp``, ``amp_dtype``); G, D and every loss in fp32.

Data
----
:meth:`GanTrainer.setup` builds the raw datasets of the MIMIC corpus, attaches the cine timing
(:mod:`echocg_osc.cine`) so that every clip holds one cycle, checks the frozen pool and the
split disjointness, and composes the cycle datasets of :mod:`echocg_osc.transforms`. Train is a
``SmartCacheDataset`` of ``cache_num`` whole uint8 clips whose window advances once per cache
epoch (one pass of the loader, written to ``cache_hash.jsonl``); nine frames are gathered per
access (``chain``) or in the collate from the cached clip (``buffer``). Monitoring is the
whole validation chain, cached. The few-shot evaluation (rule A, nearest centre, the 22
ECHOVIEW keys without ``other``, confidence above ``prob_threshold``) embeds the standard
evaluation windows of the labelled clips at the end of every segment.

Records
-------
``metrics.jsonl``: every ``gan.val_every`` steps and at the end of every segment, with the
train means since the previous record, the validation terms at the current resolution and --
at a segment end -- the few-shot accuracy. ``val_rec`` and ``val_l1`` are the reconstruction
error of the monitoring clips with the generator's BatchNorm statistics estimated on the
reconstruction path (:func:`batchnorm_statistics_from`); ``val_rec_mixed`` and
``val_l1_mixed`` repeat them with the statistics of training, one set for prior samples and
reconstructions alike. ``checkpoints/last.pt`` at every record,
``checkpoints/seg<NN>-<r>-<phase>.pt`` at every segment end, ``checkpoints/final.pt`` and
``COMPLETE`` after the last one; ``samples/`` holds a grid of generated and reconstructed
frames per segment, its two paths read with their own BatchNorm statistics
(:func:`render_gan_sheet`). ``--resume`` continues an interrupted run from ``last.pt`` (weights,
three optimizers, the step and every random generator; the cache is refilled from its initial
composition).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import math
import random
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from monai.data import CacheDataset, SmartCacheDataset
from monai.transforms import Compose, Randomizable, ScaleIntensityRanged
from torch import nn
from torch.utils.data import DataLoader, Dataset

from echocg_osc import cine
from echocg_osc import gan as G
from echocg_osc import train as T
from echocg_osc import transforms as X
from echocg_osc.config import Config
from echocg_osc.mimic_echo import MimicEchoDataset, build_cycle_dataset, limit_dataset
from echocg_osc.models import Encoder, backbone_stats, create_backbone, to_encoder_input
from echocg_osc.seeds import derive_seed, loader_generator, seed_everything, worker_init_fn
from echocg_osc.splits import (
    assert_datasets_disjoint,
    assert_manifest_disjoint,
    load_split_manifests,
    write_text_atomic,
)
from echocg_osc.taxonomy import ECHOVIEW_KEYS

#: Classes of the few-shot protocol: the 22 ECHOVIEW keys without ``other`` (section 2.4.2).
FEWSHOT_CLASSES = tuple(key for key in ECHOVIEW_KEYS if key != "other")

#: Short tag of a backbone in the default run name.
RUN_TAGS = {
    "mobilenetv4_conv_s": "mnv4",
    "mobilevit_s": "mvit",
    "resnet18": "r18",
    "efficientnet_b0": "efb0",
}

D_SATURATED = 0.9  # D is saturated when both accuracies are above this ...
D_BROKEN = 0.1  # ... or broken when both are below this
D_WINDOW_STEPS = 2000  # such steps are counted over a window of this many steps ...
D_WINDOW_SHARE = 0.9  # ... and this share of a full window is a warning
STREAK_CHECK_EVERY = 50
FEWSHOT_BATCH = 16

#: Per-step terms whose mean since the previous record goes into ``metrics.jsonl``.
TRAIN_MEANS = (
    "l_d",
    "l_g",
    "l_e",
    "l_rec",
    "l1",
    "cycle",
    "cycle_plane",
    "cycle_radius",
    "cycle_angle",
    "cycle_close",
    "adv_e",
    "adv_g",
    "scale_adv_e",
    "scale_cycle",
    "grad_e",
    "grad_g",
    "grad_d",
    "d_acc_real",
    "d_acc_fake",
    "d_acc_fake_h",
    "mask_empty",
)

#: Per-round terms of a step (means over the encoder / generator rounds).
ROUND_MEANS = (
    "l_g",
    "l_e",
    "l_rec",
    "l1",
    "cycle",
    "cycle_plane",
    "cycle_radius",
    "cycle_angle",
    "cycle_close",
    "adv_e",
    "adv_g",
    "scale_adv_e",
    "scale_cycle",
)

#: Columns of ``metrics.jsonl`` that :func:`summarize_metrics` averages per segment.
SUMMARY_COLUMNS = (
    "train_step_s",
    "train_data_wait_frac",
    "train_l_d",
    "train_l_g",
    "train_l_e",
    "train_l_rec",
    "train_l1",
    "train_adv_e",
    "train_adv_g",
    "train_cycle",
    "train_grad_e",
    "train_grad_g",
    "train_grad_d",
    "train_d_acc_real",
    "train_d_acc_fake",
    "train_d_acc_fake_h",
    "lr_g",
    "lr_d",
    "lr_e",
    "val_rec",
    "val_l1",
    "val_rec_mixed",
    "val_l1_mixed",
)

VAL_CYCLE_KEYS = (
    "relative_radius",
    "flatness",
    "radius_spread",
    "angle_error_deg",
    "closure",
    "plane",
    "radius",
    "angle",
    "close",
    "total",
)


# ----- batch -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class CycleBatch:
    """One collated cycle batch, prepared for a resolution: ``N = B * F`` frames, ``F`` of
    them taken from each clip."""

    x: torch.Tensor  # [N, 3, S, S]: encoder input
    target: torch.Tensor  # [N, 1, r, r] in [0, 1]: real frames for D and the reconstruction
    mask: torch.Tensor  # [N, 1, r, r] bool: sector mask
    targets: torch.Tensor  # [B, 8]: phase targets in radians
    n_clips: int
    frames_per_clip: int


def prepare_cycle_batch(
    batch: dict,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    resolution: int,
    frames_per_clip: int = 9,
    generator: torch.Generator | None = None,
) -> CycleBatch:
    """Move a collated cycle batch to *device* and build the tensors of one resolution.

    ``x`` is ``[B*F, 3, S, S]`` normalised for the encoder; the uint8 frames of the ``buffer``
    path are scaled here (``/ 255``: bit for bit what ``ScaleIntensityRanged`` does). With
    *frames_per_clip* below nine, that many of a clip's cycle frames are drawn at random from
    *generator*, per clip, before the move: a step then holds more clips for the same number
    of frames.
    """
    frames = batch["image"]
    n_clips, n_frames, size, _ = frames.shape
    mask = batch["mask"]
    if frames_per_clip < n_frames:
        chosen = torch.argsort(torch.rand(n_clips, n_frames, generator=generator), dim=1)[
            :, :frames_per_clip
        ]
        rows = torch.arange(n_clips)[:, None]
        frames = frames[rows, chosen]
        if mask.dim() == 4:  # the chain path: one sector per frame
            mask = mask[rows, chosen]
    frames = frames.to(device, non_blocking=True)
    if frames.dtype == torch.uint8:
        frames = frames.float() / 255.0
    n_frames = frames.shape[1]
    mask = mask.to(device, non_blocking=True)
    if mask.dim() == 3:  # the buffer path: one (H, W) sector per clip
        mask = mask[:, None].expand(-1, n_frames, -1, -1)
    flat = frames.reshape(n_clips * n_frames, 1, size, size)
    flat_mask = mask.reshape(n_clips * n_frames, 1, size, size).bool()
    return CycleBatch(
        x=to_encoder_input(flat, mean, std),
        target=G.downsample_frames(flat, resolution),
        mask=G.downsample_mask(flat_mask, resolution),
        targets=batch["angle_targets"].to(device, non_blocking=True).float(),
        n_clips=n_clips,
        frames_per_clip=n_frames,
    )


def _grad_norm(module: nn.Module) -> torch.Tensor:
    """Total gradient norm of *module*'s parameters, before any clipping (no step is taken)."""
    return nn.utils.clip_grad_norm_(module.parameters(), float("inf"))


def _batchnorm_layers(module: nn.Module) -> list[nn.Module]:
    return [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


@contextlib.contextmanager
def batchnorm_statistics_from(generator, batches, level: int, alpha: float = 1.0):
    """Inside the block the generator is in eval mode, with BatchNorm running statistics
    estimated on *batches* of its input.

    The generator's BatchNorm layers collect one set of running statistics for both of its
    uses, prior samples and reconstructions (one call on noise and two on embeddings per
    step). After a stabilisation the two paths have different activation statistics and that
    one set fits neither: in eval mode the reconstructions of unseen clips came out as grey
    sectors, while the same weights with statistics estimated on reconstruction batches
    reconstruct them (error 0.0157 against 0.0034 at step 30 000 of `gan-full-mnv4-lam1`). So
    the sheets and the validation error of a run are read per path. The statistics are a
    cumulative average over the forward passes in train mode; the statistics of training, the
    training flag and nothing else (no parameter, no optimizer state, no random generator) are
    restored on exit.
    """
    saved = [
        (m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone(), m.momentum)
        for m in _batchnorm_layers(generator)
    ]
    try:
        for module in _batchnorm_layers(generator):
            module.reset_running_stats()
            module.momentum = None  # a cumulative average
        was_training = generator.training
        with torch.no_grad():
            generator.train()
            for x in batches:
                generator(x, level, alpha)
            generator.eval()
        yield
    finally:
        for module, (mean, var, count, momentum) in zip(
            _batchnorm_layers(generator), saved, strict=True
        ):
            module.running_mean.copy_(mean)
            module.running_var.copy_(var)
            module.num_batches_tracked.copy_(count)
            module.momentum = momentum
        generator.train(was_training)


@torch.no_grad()
def render_gan_sheet(
    generator,
    z,
    clips,
    level: int,
    alpha: float,
    out_path: Path,
    prior_batches,
    reconstruction_batches,
) -> None:
    """*out_path*: a row of nine prior samples, then per clip a row of target frames and a row
    of reconstructions.

    The generator is in eval mode with BatchNorm running statistics estimated per path
    (:func:`batchnorm_statistics_from`): the prior samples with those of *prior_batches*, the
    reconstructions with those of *reconstruction_batches*. *clips* is a list of
    ``{"target": [9, 1, r, r], "h": [9, D]}``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def frames_of(tensor):
        return tensor.float().cpu()[:, 0].numpy()

    with batchnorm_statistics_from(generator, prior_batches, level, alpha):
        rows = [frames_of(generator(z, level))]
    with batchnorm_statistics_from(generator, reconstruction_batches, level, alpha):
        for clip in clips:
            rows.append(frames_of(clip["target"]))
            rows.append(frames_of(generator(clip["h"], level, alpha)))
    grid = np.concatenate(rows, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        len(rows),
        cine.CYCLE_FRAMES,
        figsize=(1.1 * cine.CYCLE_FRAMES, 1.1 * len(rows)),
        squeeze=False,
    )
    for r in range(len(rows)):
        for j in range(cine.CYCLE_FRAMES):
            axes[r][j].imshow(
                grid[r * cine.CYCLE_FRAMES + j],
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            axes[r][j].set_axis_off()
    fig.tight_layout(pad=0.1)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ----- few-shot protocol -----------------------------------------------------------------------
def fewshot_entries(entries, prob_threshold: float) -> list[dict]:
    """Labelled clips of the few-shot protocol: a view among :data:`FEWSHOT_CLASSES` and a
    confidence above *prob_threshold* (the reserved unknowns count as classes here)."""
    threshold = float(prob_threshold)
    return [
        entry
        for entry in entries
        if entry.get("view") in FEWSHOT_CLASSES
        and entry.get("confidence") is not None
        and float(entry["confidence"]) > threshold
    ]


def fewshot_accuracy(
    x_support: np.ndarray, y_support: np.ndarray, x_query: np.ndarray, y_query: np.ndarray
) -> tuple[float, int, int]:
    """Few-shot accuracy, rule A: the class centre is the mean of its support clips, a query is
    assigned to the nearest centre, every support clip is used (``k = all``).

    Only the classes with at least one support and one query clip take part; the accuracy is
    ``nan`` when there is none. Returns ``(accuracy, n_classes, n_queries)``.
    """
    x_support, x_query = np.asarray(x_support), np.asarray(x_query)
    y_support, y_query = np.asarray(y_support), np.asarray(y_query)
    classes = sorted(set(y_support.tolist()) & set(y_query.tolist()))
    if not classes:
        return float("nan"), 0, 0
    centres = np.stack([x_support[y_support == c].mean(axis=0) for c in classes])
    mask = np.isin(y_query, classes)
    distances = ((x_query[mask][:, None, :] - centres[None]) ** 2).sum(axis=-1)
    predicted = np.asarray(classes)[distances.argmin(axis=1)]
    return float((predicted == y_query[mask]).mean()), len(classes), int(mask.sum())


def _subset_of(raw, entries) -> Any:
    """Shallow copy of a raw dataset over *entries* (``MimicEchoDataset.__getitem__`` reads
    ``datalist``, so the copy runs through the standard chains)."""
    part = copy.copy(raw)
    part.datalist = list(entries)
    return part


def _plain(image) -> torch.Tensor:
    return image.as_tensor() if hasattr(image, "as_tensor") else torch.as_tensor(image)


def _collate_windows(batch: list) -> torch.Tensor:
    """Stack the uint8 windows of the evaluation chain: ``[B, m*k, S, S]``."""
    return torch.stack([_plain(item["image"]) for item in batch])


def build_window_cache(
    raw_subset,
    image_size: int,
    k: int,
    windows_per_clip: int,
    seed: int = 0,
    num_workers: int = 0,
    stores: X.ClipStores | None = None,
) -> Dataset:
    """Evaluation windows of a raw dataset as uint8: ``m`` evenly spaced windows of ``k``
    consecutive frames per clip (the val chain up to its frame selection), cached whole.

    ``m = windows_per_clip``; the fixed ``0..255 -> [0, 1]`` scaling moves to the batch
    preparation, so the cache costs one byte per pixel (about 15 GB for both sets at 224).
    *stores* keeps the windows on disk for the next run.
    """
    chain = X.build_transform_chain(
        "val", int(image_size), int(k), windows_per_clip=int(windows_per_clip)
    )
    cut = next(i for i, t in enumerate(chain) if isinstance(t, ScaleIntensityRanged))
    cached = chain[:cut]
    if stores is not None:
        cached = X.serve_from_store(
            cached,
            stores.for_chain(
                "window",
                cached,
                image_size=int(image_size),
                k=int(k),
                windows_per_clip=int(windows_per_clip),
            ),
            len(cached),
        )
    dataset = CacheDataset(
        data=raw_subset,
        transform=Compose(cached),
        cache_rate=1.0,
        num_workers=int(num_workers),
        progress=False,
        copy_cache=False,
    )
    dataset.transform.set_random_state(seed=int(seed))
    return dataset


# ----- checkpoints and random state ------------------------------------------------------------
def save_gan_checkpoint(
    path: Path | str,
    encoder: nn.Module,
    generator: nn.Module,
    discriminator: nn.Module,
    cfg: Config,
    *,
    step: int,
    level: int,
    alpha: float,
    val_metrics: dict[str, Any] | None = None,
    segment: G.Segment | None = None,
    training: dict[str, Any] | None = None,
    git_commit: str | None = None,
) -> None:
    """Write a GAN checkpoint atomically.

    Keys: ``backbone, latent_dim, encoder, config`` (what :func:`echocg_osc.export.load_encoder`
    and :func:`echocg_osc.export.load_run_config` read), ``generator, discriminator, step,
    resolution, level, alpha, segment`` (1-based), ``phase, val_metrics, git_commit, seed``.
    *training* (the three optimizers and the random generators) goes into ``last.pt`` only.
    *git_commit* is the hash the trainer captured when the run started; without it the hash
    of the moment is written, which misnames a run that outlived a commit.
    """
    payload: dict[str, Any] = {
        "backbone": cfg.backbone,
        "latent_dim": cfg.latent_dim,
        "encoder": encoder.state_dict(),
        "config": cfg.model_dump(mode="json"),
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "step": int(step),
        "resolution": int(cfg.gan.resolutions[level]),
        "level": int(level),
        "alpha": float(alpha),
        "segment": None if segment is None else segment.index + 1,
        "phase": None if segment is None else segment.phase,
        "val_metrics": val_metrics or {},
        "git_commit": git_commit if git_commit is not None else T.git_commit(),
        "seed": cfg.seed,
    }
    if training is not None:
        payload["training"] = training
    T.save_payload(path, payload)


def _random_state_tensors(state) -> dict[str, Any]:
    """``np.random.RandomState.get_state()`` as tensors and numbers (``weights_only=True`` safe)."""
    name, keys, pos, has_gauss, cached = state
    return {
        "bit_generator": str(name),
        "keys": torch.as_tensor(np.asarray(keys, dtype=np.int64)),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def _random_state_from(saved: dict[str, Any]) -> tuple:
    return (
        str(saved["bit_generator"]),
        saved["keys"].numpy().astype(np.uint32),
        int(saved["pos"]),
        int(saved["has_gauss"]),
        float(saved["cached_gaussian"]),
    )


def _randomizables(transform) -> list:
    """Every ``Randomizable`` of a MONAI transform chain, its ``Compose`` included."""
    holders = [transform, *getattr(transform, "transforms", [])]
    return [t for t in holders if isinstance(t, Randomizable)]


def _finite(value: Any) -> Any:
    """A record with ``NaN`` / infinite floats replaced by ``None`` (strict JSON)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def _fixed(value, digits: int = 4) -> str:
    """A float at *digits*; ``-`` for a term the step did not read (a null in the record)."""
    return "-" if value is None else f"{value:.{digits}f}"


def default_run_name(cfg: Config) -> str:
    """``gan-full-{mnv4|mvit|r18|efb0}-lam{lambda:g}`` of a configuration."""
    tag = RUN_TAGS.get(cfg.backbone, cfg.backbone)
    return f"gan-full-{tag}-lam{cfg.gan.lambda_cycle:g}"


def _record_step(record: Any) -> float:
    """Step of a log record; one without a step lies beyond every resumed step."""
    if not isinstance(record, dict) or "step" not in record:
        return math.inf
    return float(record["step"])


# ----- trainer ---------------------------------------------------------------------------------
class GanTrainer:
    """Train the encoder inside the progressive GAN; ``setup`` then ``fit``."""

    def __init__(
        self,
        cfg: Config,
        run_name: str,
        *,
        data_root: Path | str,
        split_dir: Path | str | None = None,
        device: torch.device | str | None = None,
        resume: bool = False,
        force: bool = False,
        train_dataset=None,
        val_dataset=None,
        fewshot_support=None,
        fewshot_queries=None,
    ) -> None:
        if cfg.gan.sampling == "buffer" and cfg.num_workers > 0:
            raise ValueError(
                "num_workers must be 0 with gan.sampling='buffer': workers would copy the cache"
            )
        if cfg.num_workers > 0 and sys.platform == "win32":
            raise ValueError(
                "num_workers must be 0 on Windows: spawned workers would copy the cache"
            )
        self.cfg = cfg
        self.run_name = run_name
        self.resume = bool(resume)
        self.device = T.resolve_device() if device is None else torch.device(device)
        self.paths = T.RunPaths.create(
            cfg, run_name, dirs=("checkpoints", "samples"), resume=self.resume, force=force
        )
        self._lock = self.paths.lock()
        self._resume_payload: dict[str, Any] | None = None
        self._resume_optimiser_changes: list[str] = []
        self.stores = X.ClipStores.from_config(cfg)  # None: every clip is decoded again
        self.logger = logging.getLogger(f"echocg_osc.train_gan.{run_name}")
        self.data_root = Path(data_root)
        self.split_dir = Path(split_dir) if split_dir is not None else cfg.split_dir
        self.manifest = load_split_manifests(self.split_dir)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.fewshot_support = fewshot_support
        self.fewshot_queries = fewshot_queries
        self.raw_train_full: MimicEchoDataset | None = None
        self.raw_train = None  # the training pool: timing attached, limited
        self.raw_val: MimicEchoDataset | None = None
        self.raw_val_full: MimicEchoDataset | None = None
        self.train_set = None
        self.val_set = None
        self.val_full_set = None
        self.encoder: Encoder | None = None
        self.generator: G.Generator | None = None
        self.discriminator: G.Discriminator | None = None
        self.opt_e = self.opt_g = self.opt_d = None
        self.train_loader: DataLoader | None = None
        self.val_loader: DataLoader | None = None
        self.loader_generator = self.z_generator = self.samples_generator = None
        # the cycle frames a step takes from each clip (gan.frames_per_clip below nine)
        self.frame_generator = loader_generator(derive_seed(cfg.seed, "gan-frames"))
        self.mean = self.std = None
        self.sample_z: torch.Tensor | None = None
        self.sample_items: list[dict] = []
        self.step = 0
        self.total_steps = 0
        self.step_log: list[dict[str, float]] = []  # per-step terms when ``trace_steps`` is set
        self.trace_steps = False
        self._fewshot_sources: tuple[list[dict], list[dict]] = ([], [])
        self._encoder_params: list[nn.Parameter] = []
        self._generator_params: list[nn.Parameter] = []
        self._backbone_frozen = False  # G's blocks of the previous levels frozen (a fade-in)
        self._handlers: list[logging.Handler] = []
        self._setup_done = False
        self._sums: dict[str, torch.Tensor] = {}
        self._n_steps = 0
        self._reset_monitor()
        self._last_cache_record: dict[str, Any] = {}
        self._final_fewshot_acc: float | None = None
        self._last_metrics: dict[str, Any] = {}
        self.git_commit: str | None = None

    def _reset_monitor(self) -> None:
        """Empty windows for the discriminator monitor of :func:`_check_discriminator_streak`."""
        zeros = {"dtype": torch.float32, "device": self.device}
        self._saturated_window = torch.zeros(D_WINDOW_STEPS, **zeros)
        self._broken_window = torch.zeros(D_WINDOW_STEPS, **zeros)
        self._window_position = 0
        self._window_warned = False
        self._last_accuracies: tuple = (0.0, 0.0, 0.0)

    def _monitor_state(self) -> dict[str, Any]:
        """The monitor's windows for ``last.pt``, on the CPU."""
        return {
            "saturated": self._saturated_window.detach().cpu().clone(),
            "broken": self._broken_window.detach().cpu().clone(),
            "position": int(self._window_position),
            "warned": bool(self._window_warned),
        }

    def _restore_monitor(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        self._saturated_window = state["saturated"].to(self.device)
        self._broken_window = state["broken"].to(self.device)
        self._window_position = int(state["position"])
        self._window_warned = bool(state["warned"])

    @property
    def cache_base(self):
        """The MONAI cache dataset holding the train cache."""
        return self.train_dataset

    @property
    def segments(self) -> list[G.Segment]:
        return G.build_segments(
            self.cfg.gan.resolutions, self.cfg.gan.steps_fade, self.cfg.gan.steps_stab
        )

    # ----- setup ---------------------------------------------------------------------------
    def _configure_logging(self) -> None:
        self._handlers = T.configure_logging(self.logger, self.paths.log)

    def close(self) -> None:
        T.release_handlers(self.logger, self._handlers)
        self._handlers = []
        self._lock.release()

    def setup(self) -> None:
        """Seed everything, open the run directory, build datasets, models and loaders."""
        cfg = self.cfg
        seed_everything(cfg.seed)
        self._configure_logging()
        self.git_commit = T.git_commit()  # the code that runs: fixed here, not at the end
        if not self.resume:
            # a resumed run keeps the ``config.yaml`` of its first start
            self.paths.config.write_text(cfg.to_yaml(), encoding="utf-8")
        env = T.environment_info(self.device)
        env["git_commit"] = self.git_commit
        self.logger.info("run %s -> %s", self.run_name, self.paths.root)
        self.logger.info("environment %s", env)
        assert_manifest_disjoint(self.manifest)

        root = self.data_root
        t0 = time.perf_counter()
        timing = cine.load_cine_timing(root, self.split_dir, workers=cfg.gan.timing_workers)
        raw_kwargs = dict(prob_threshold=cfg.prob_threshold, label_space=cfg.label_space)
        self.raw_train_full = MimicEchoDataset(root, self.split_dir, split="train", **raw_kwargs)
        # the limit is drawn on the unfiltered val list with the seed of regime (a)
        self.raw_val = MimicEchoDataset(
            root,
            self.split_dir,
            split="val",
            limit=cfg.max_val_clips,
            limit_seed=derive_seed(cfg.seed, "limit-val"),
            **raw_kwargs,
        )
        self.raw_val_full = MimicEchoDataset(root, self.split_dir, split="val", **raw_kwargs)
        self._log_split("train", self.raw_train_full)
        self._log_split("val", self.raw_val)
        timing_kwargs = dict(
            default_heart_rate=cfg.gan.default_heart_rate, default_fps=cfg.gan.default_fps
        )
        self.train_set, train_stats = cine.with_cine_timing(
            self.raw_train_full, root, timing, **timing_kwargs
        )
        self.val_set, val_stats = cine.with_cine_timing(self.raw_val, root, timing, **timing_kwargs)
        self.val_full_set, val_full_stats = cine.with_cine_timing(
            self.raw_val_full, root, timing, **timing_kwargs
        )
        self._log_cycle("train", train_stats)
        self._log_cycle("val", val_stats)
        assert_datasets_disjoint(self.train_set.datalist, self.val_set.datalist)
        pool = self._check_pool()
        self.raw_train = limit_dataset(
            self.train_set, cfg.max_train_clips, derive_seed(cfg.seed, "limit-train")
        )
        if cfg.max_train_clips is not None:
            self.logger.info(
                "train pool limited to %d of %d cycle clips (seed 'limit-train')",
                len(self.raw_train),
                len(self.train_set),
            )
        if len(self.raw_train) == 0 or len(self.val_set) == 0:
            raise ValueError("train and val must each hold at least one clip that fits a cycle")

        # the models, in a fixed creation order (the initialisation draws from one seeded RNG)
        self.encoder = Encoder(
            create_backbone(cfg.backbone, cfg.pretrained),
            cfg.latent_dim,
            cfg.size,
            embed_l2=cfg.gan.l2_embed,
        ).to(self.device)
        self.generator = G.init_gan(
            G.Generator(
                cfg.gan.resolutions,
                cfg.gan.widths,
                cfg.latent_dim,
                upsample_previous=cfg.gan.upsample_previous,
            )
        ).to(self.device)
        self.discriminator = G.init_gan(G.Discriminator(cfg.gan.resolutions, cfg.gan.widths)).to(
            self.device
        )
        self.mean, self.std = (t.to(self.device) for t in backbone_stats(self.encoder.backbone))
        self._encoder_params = [p for p in self.encoder.parameters() if p.requires_grad]
        self._generator_params = [p for p in self.generator.parameters() if p.requires_grad]
        self.opt_e = torch.optim.AdamW(
            self.encoder.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        betas = tuple(float(b) for b in cfg.gan.adam_betas)
        self.opt_g = torch.optim.Adam(
            self.generator.parameters(), lr=cfg.gan.lr_generator, betas=betas
        )
        self.opt_d = torch.optim.Adam(
            self.discriminator.parameters(), lr=cfg.gan.lr_discriminator, betas=betas
        )

        buffer = cfg.gan.sampling == "buffer"
        cache_kwargs = dict(
            cache_rate=cfg.cache_rate,
            num_workers=cfg.num_init_workers,
            sector=cfg.sector,
            runtime_cache=bool(cfg.runtime_cache) and cfg.cache_rate > 0,
            stores=self.stores,
        )
        if self.train_dataset is None:
            self.train_dataset = build_cycle_dataset(
                root,
                self.split_dir,
                "train",
                raw=self.raw_train,
                image_size=cfg.size,
                buffer=buffer,
                cache_num=cfg.cache_num,
                replace_rate=cfg.replace_rate,
                num_replace_workers=cfg.num_replace_workers,
                seed=derive_seed(cfg.seed, "train-chain"),
                **timing_kwargs,
                **cache_kwargs,
            )
        if self.val_dataset is None:
            self.val_dataset = build_cycle_dataset(
                root,
                self.split_dir,
                "val",
                raw=self.val_set,
                image_size=cfg.size,
                **timing_kwargs,
                **cache_kwargs,
            )
        self.loader_generator = loader_generator(derive_seed(cfg.seed, "loader"))
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=cfg.gan.batch_clips,
            shuffle=True,
            drop_last=True,
            num_workers=cfg.num_workers,
            collate_fn=X.collate_cycle_clips if buffer else X.collate_cine_batches,
            worker_init_fn=worker_init_fn,
            generator=self.loader_generator,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=cfg.gan.val_batch_clips,
            shuffle=False,
            num_workers=0,
            collate_fn=X.collate_cine_batches,
        )
        if len(self.train_loader) == 0:
            raise ValueError(
                f"the training cache holds {len(self.train_dataset)} clips, fewer than "
                f"gan.batch_clips = {cfg.gan.batch_clips}: nothing to train on"
            )
        smart = isinstance(self.train_dataset, SmartCacheDataset)
        self.logger.info(
            "data ready in %.0f s: train cache %d clips (%s), val %d clips",
            time.perf_counter() - t0,
            len(self.train_dataset),
            f"smart cache, replace_rate {cfg.replace_rate:g}" if smart else "whole",
            len(self.val_dataset),
        )

        self.z_generator = torch.Generator(device=self.device).manual_seed(
            derive_seed(cfg.seed, "gan-z")
        )
        self.samples_generator = loader_generator(derive_seed(cfg.seed, "gan-samples"))
        self.sample_z = torch.randn(
            cine.CYCLE_FRAMES, cfg.latent_dim, generator=self.samples_generator
        )
        self.sample_items = [self.val_dataset[i] for i in range(min(4, len(self.val_dataset)))]
        self._fewshot_sources = (
            fewshot_entries(self.raw_train.datalist, cfg.prob_threshold),
            fewshot_entries(self.raw_val_full.datalist, cfg.prob_threshold),
        )
        segments = self.segments
        self.logger.info(
            "models: encoder %s (%d params), generator %d, discriminator %d; "
            "%d steps in %d segments",
            cfg.backbone,
            sum(p.numel() for p in self.encoder.parameters()),
            sum(p.numel() for p in self.generator.parameters()),
            sum(p.numel() for p in self.discriminator.parameters()),
            sum(s.length for s in segments),
            len(segments),
        )
        self.logger.info(
            "few-shot protocol: %d support clips (labelled clips of the train pool), "
            "%d query clips (labelled val clips)",
            len(self._fewshot_sources[0]),
            len(self._fewshot_sources[1]),
        )
        env.update(
            mask_source_train=self._mask_source(self.train_dataset),
            **pool,
            cycle={"train": train_stats, "val": val_stats, "val_full": val_full_stats},
            fewshot_clips={
                "support": len(self._fewshot_sources[0]),
                "queries": len(self._fewshot_sources[1]),
            },
        )
        if self.stores is not None:
            env["clip_store"] = str(self.stores)
            self.logger.info("clip store: %s", self.stores)
        if not self.resume:
            write_text_atomic(
                self.paths.env, json.dumps(env, indent=2, default=T._json_default) + "\n"
            )
        self._setup_done = True

    @staticmethod
    def _mask_source(dataset) -> str | None:
        """``dicom`` or ``fallback``: where the sector mask of the first cached clip came from."""
        first = (getattr(dataset, "_cache", None) or [None])[0]
        return first.get("mask_source") if isinstance(first, dict) else None

    def _log_split(self, name: str, raw: MimicEchoDataset) -> None:
        """The composition line of the VAE trainer (``runs/full-d3-*/train.log``)."""
        self.logger.info("%s", cine.describe_split(name, raw))

    def _log_cycle(self, name: str, stats: dict[str, int]) -> None:
        self.logger.info("%s", cine.describe_cycle(name, stats))

    def _check_pool(self) -> dict[str, Any]:
        """Compare the frozen pool lists of the split directory with the clips built now.

        A frozen list that differs stops the run (:func:`echocg_osc.cine.check_pool`); a
        missing one is a warning. The size and the sha-256 of every pool go to ``env.txt``.
        """
        pool: dict[str, Any] = {"pool_frozen": True}
        for split, dataset in (("train", self.train_set), ("val", self.val_full_set)):
            path = self.split_dir / f"gan-pool.{split}.txt"
            rels = cine.pool_relpaths(dataset)
            verdict = cine.check_pool(path, rels)
            if verdict is None:
                pool["pool_frozen"] = False
                payload = cine.pool_bytes(rels)
                self.logger.warning(
                    "no frozen %s pool at %s: training on the %d clips built now "
                    "(run `echocg gan-pool` to freeze them)",
                    split,
                    path,
                    len(rels),
                )
            else:
                payload = path.read_bytes()
                self.logger.info(
                    "%s pool matches %s: %d clips, sha256 %s",
                    split,
                    path.name,
                    len(rels),
                    hashlib.sha256(payload).hexdigest()[:12],
                )
            pool[f"pool_{split}_clips"] = len(rels)
            pool[f"pool_{split}_sha256"] = hashlib.sha256(payload).hexdigest()
        return pool

    # ----- random state --------------------------------------------------------------------
    def _rng_snapshot(self) -> dict[str, Any]:
        """Every random generator the step draws from, as tensors and numbers."""
        python = random.getstate()
        return {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "numpy": _random_state_tensors(np.random.get_state()),
            "python": {
                "version": int(python[0]),
                "keys": torch.as_tensor(list(python[1])),
                "gauss_next": python[2],
            },
            "loader": self.loader_generator.get_state(),
            "frames": self.frame_generator.get_state(),  # the frames a step draws per clip
            "z": self.z_generator.get_state(),
            "samples": self.samples_generator.get_state(),
            "chain": [
                _random_state_tensors(t.R.get_state())
                for t in _randomizables(self.train_dataset.transform)
            ],
        }

    def _rng_restore(self, saved: dict[str, Any]) -> None:
        torch.set_rng_state(saved["torch"].cpu())
        if saved["cuda"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda"].cpu(), self.device)
        np.random.set_state(_random_state_from(saved["numpy"]))
        py = saved["python"]
        random.setstate(
            (int(py["version"]), tuple(int(k) for k in py["keys"].tolist()), py["gauss_next"])
        )
        self.loader_generator.set_state(saved["loader"].cpu())
        if "frames" in saved:  # runs saved before frames_per_clip drew from a generator of its own
            self.frame_generator.set_state(saved["frames"].cpu())
        self.z_generator.set_state(saved["z"].cpu())
        self.samples_generator.set_state(saved["samples"].cpu())
        for transform, state in zip(
            _randomizables(self.train_dataset.transform), saved["chain"], strict=True
        ):
            transform.R.set_state(_random_state_from(state))

    # ----- training ------------------------------------------------------------------------
    def _reset_sums(self) -> None:
        self._sums = {key: torch.zeros((), device=self.device) for key in TRAIN_MEANS}
        self._sums["step_s"] = torch.zeros((), device=self.device)
        self._sums["data_s"] = torch.zeros((), device=self.device)
        self._n_steps = 0

    def _accumulate(self, out: dict[str, torch.Tensor]) -> None:
        for key, value in out.items():
            self._sums[key] += value
        self._n_steps += 1

    def _train_means(self) -> dict[str, float]:
        n = max(1, self._n_steps)
        # the balance scales can be tiny (1e-7): ten digits keep them from reading as zero
        means = {
            f"train_{key}": round(float(self._sums[key] / n), 10 if key.startswith("scale_") else 6)
            for key in TRAIN_MEANS
        }
        step_s = float(self._sums["step_s"])
        means["train_step_s"] = round(step_s / n, 4)
        means["train_data_wait_frac"] = round(float(self._sums["data_s"]) / max(step_s, 1e-9), 4)
        return means

    def train_step(
        self, batch: dict, level: int, alpha: float, fetch_s: float = 0.0
    ) -> dict[str, torch.Tensor]:
        """One optimizer step on *batch*; returns the detached terms, the gradient norms, the D
        accuracies and the timings as tensors on the device (no synchronisation)."""
        cfg, generator, discriminator = self.cfg, self.generator, self.discriminator
        t0 = time.perf_counter()
        prepared = prepare_cycle_batch(
            batch,
            self.mean,
            self.std,
            self.device,
            cfg.gan.resolutions[level],
            cfg.gan.frames_per_clip,
            self.frame_generator,
        )
        data_s = fetch_s + time.perf_counter() - t0
        self.encoder.train()
        generator.train()
        discriminator.train()
        n_frames = prepared.target.shape[0]
        mode = cfg.gan.gan_loss
        z = torch.randn(n_frames, cfg.latent_dim, generator=self.z_generator, device=self.device)
        # 1. the discriminator on real frames and on generated ones
        with torch.no_grad():
            fake_z = generator(z, level, alpha)
        d_real = discriminator(prepared.target, level, alpha)
        d_fake_z = discriminator(fake_z, level, alpha)
        l_d = G.discriminator_loss(d_real, d_fake_z, mode)
        self.opt_d.zero_grad(set_to_none=True)
        l_d.backward()
        grad_d = _grad_norm(discriminator)
        self.opt_d.step()
        acc_real = (d_real > 0).float().mean().detach()
        acc_fake = (d_fake_z < 0).float().mean().detach()
        # 2./3. encoder and generator rounds
        totals = {key: torch.zeros((), device=self.device) for key in ROUND_MEANS}
        one = torch.ones((), device=self.device)
        acc_fake_h = torch.zeros((), device=self.device)
        grad_e = grad_g = mask_empty = None
        for _ in range(cfg.gan.enc_gen_rounds):
            with T.autocast_context(self.device, cfg):
                mu, _ = self.encoder(prepared.x)
            h = mu.float().view(prepared.n_clips, prepared.frames_per_clip, -1)
            fake_h = generator(h.flatten(0, 1), level, alpha)
            rec, empty = G.masked_mse(fake_h, prepared.target, prepared.mask)
            l1 = G.l1_loss(fake_h, prepared.target)
            # the cycle loss reads the nine frames of a clip; a step that takes fewer of them
            # has no cycle term (the configuration allows it only with a weight of zero)
            breakdown, cycle = (
                G.cycle_loss(h, prepared.targets)
                if prepared.frames_per_clip == cine.CYCLE_FRAMES
                else (None, None)
            )
            d_fake_h = discriminator(fake_h, level, alpha)
            acc_fake_h += (d_fake_h > 0).float().mean().detach()
            if cfg.gan.balance_grads is None:
                l_e = G.encoder_loss(
                    rec,
                    d_fake_h,
                    cycle,
                    cfg.gan.lambda_cycle,
                    l1,
                    cfg.gan.lambda_l1,
                    cfg.gan.clip_non_mse,
                    mode,
                )
                scale_adv_e = scale_cycle = one
            else:
                l_e, scale_adv_e, scale_cycle = G.balanced_encoder_loss(
                    rec,
                    d_fake_h,
                    cycle,
                    cfg.gan.lambda_cycle,
                    h,
                    cfg.gan.balance_grads,
                    l1,
                    cfg.gan.lambda_l1,
                    mode,
                )
            adv_e = G.generator_term(d_fake_h.detach(), mode)
            self.opt_e.zero_grad(set_to_none=True)
            l_e.backward()
            grad_e = nn.utils.clip_grad_norm_(self._encoder_params, cfg.grad_clip)
            self.opt_e.step()
            # G: the embeddings are a constant here
            h_const = h.detach().flatten(0, 1)
            fake_const = generator(h_const, level, alpha)
            rec_g, _ = G.masked_mse(fake_const, prepared.target, prepared.mask)
            l1_g = G.l1_loss(fake_const, prepared.target)
            d_fake_z = discriminator(generator(z, level, alpha), level, alpha)
            d_fake_const = discriminator(fake_const, level, alpha)
            l_g = G.generator_loss(
                d_fake_z,
                rec_g,
                d_fake_const,
                l1_g,
                cfg.gan.lambda_l1,
                cfg.gan.clip_non_mse,
                mode,
            )
            adv_g = G.generator_term(d_fake_z.detach(), mode) + G.generator_term(
                d_fake_const.detach(), mode
            )
            self.opt_g.zero_grad(set_to_none=True)
            l_g.backward()
            grad_g = _grad_norm(generator)  # before the clip
            if cfg.gan.grad_clip_g is not None:
                nn.utils.clip_grad_norm_(self._generator_params, cfg.gan.grad_clip_g)
            self.opt_g.step()
            mask_empty = empty.float() if mask_empty is None else mask_empty + empty.float()
            # a term that was not read (the cycle of a step with fewer than nine frames per
            # clip) sums to NaN and reaches the record as null
            missing = torch.full((), float("nan"), device=self.device)
            for key, value in (
                ("l_g", l_g),
                ("l_e", l_e),
                ("l_rec", rec),
                ("l1", l1),
                ("cycle", cycle),
                ("adv_e", adv_e),
                ("adv_g", adv_g),
                ("scale_adv_e", scale_adv_e),
                ("scale_cycle", scale_cycle),
            ):
                if value is None:  # the cycle of a step with fewer than nine frames per clip
                    totals[key] += missing
                else:
                    totals[key] += (
                        value.detach()
                        if torch.is_tensor(value)
                        else torch.tensor(value, device=self.device)
                    )
            for key in ("plane", "radius", "angle", "close"):
                totals[f"cycle_{key}"] += (
                    getattr(breakdown, key) if breakdown is not None else missing
                )

        rounds = cfg.gan.enc_gen_rounds
        step_s = time.perf_counter() - t0
        return {
            "l_d": l_d.detach(),
            "grad_e": grad_e.detach(),
            "grad_g": grad_g.detach(),
            "grad_d": grad_d,
            "d_acc_real": acc_real,
            "d_acc_fake": acc_fake,
            "d_acc_fake_h": acc_fake_h / rounds,
            "mask_empty": mask_empty,
            "step_s": torch.tensor(step_s, device=self.device),
            "data_s": torch.tensor(data_s, device=self.device),
            **{key: value / rounds for key, value in totals.items()},
        }

    def _freeze_generator_backbone(self, segment: G.Segment, t: int) -> None:
        """At the start of a level, keep the generator's blocks of the previous levels frozen
        for ``gan.freeze_old_steps`` steps counted from where the level began: its fade-in and,
        when the count runs beyond the fade-in, into its stabilisation.

        The saturated adversarial term of a resolution change reaches every block of the
        generator; the old ones carry the reconstruction path and cannot remove what only the
        new block can learn (the detail the doubled image lacks), so left trainable they drift
        and take the reconstruction with them. Frozen, only the new block and its head learn
        until they are released. The release is the second half of the matter: released while
        the discriminator is still saturated, the old blocks are wrecked within a few hundred
        steps (the transition lab of 2026-12-13: frozen to alpha 0.25, then released with the
        hinge loss, a smooth doubling and a clipped gradient -- the reconstruction error went
        from 0.012 to 0.035 in the next 500 steps, where it had stayed at 0.006-0.008 for
        3 000 steps frozen). The first level has nothing below it. The optimizers keep their
        state; a frozen parameter has no gradient and Adam leaves it alone.
        """
        if segment.phase == "fade":
            since = t
        elif segment.level > 0:
            since = self.cfg.gan.steps_fade + t
        else:
            return
        frozen = since < self.cfg.gan.freeze_old_steps
        if frozen == self._backbone_frozen:
            return
        for parameter in self.generator.previous_level_parameters(segment.level):
            parameter.requires_grad_(not frozen)
        self._backbone_frozen = frozen
        if frozen:
            self.logger.info(
                "generator blocks of the levels below %d frozen for the first %d steps of "
                "the level",
                segment.level,
                self.cfg.gan.freeze_old_steps,
            )

    def _watch_discriminator(self, out: dict[str, torch.Tensor]) -> None:
        """Note whether this step found D saturated (both accuracies high) or broken (both low).

        The flags go into two ring buffers of the last ``D_WINDOW_STEPS`` steps; a step counter
        in between is what a strict streak could not survive.
        """
        real, fake = out["d_acc_real"], out["d_acc_fake"]
        position = self._window_position % D_WINDOW_STEPS
        self._saturated_window[position] = ((real > D_SATURATED) & (fake > D_SATURATED)).float()
        self._broken_window[position] = ((real < D_BROKEN) & (fake < D_BROKEN)).float()
        self._window_position += 1
        self._last_accuracies = (real, fake, out["d_acc_fake_h"])

    def _check_discriminator_streak(self) -> None:
        """Warn once an episode: D saturated or broken in ``D_WINDOW_SHARE`` of a full window.

        A discriminator that is right 95 % of the time dips below the threshold every few
        hundred steps, so no run of consecutive steps ever reaches 2,000; the share of a
        window does. A fade-in transient (up to about a thousand steps) cannot fill the
        window. The warning re-arms when the share falls below half the threshold.
        """
        if self._window_position < D_WINDOW_STEPS:
            return
        saturated = float(self._saturated_window.mean())
        broken = float(self._broken_window.mean())
        worst = max(saturated, broken)
        on_real, on_fake, on_recon = (float(value) for value in self._last_accuracies)
        if worst >= D_WINDOW_SHARE:
            if not self._window_warned:
                self._window_warned = True
                state = f"saturated (both accuracies above {D_SATURATED:.1f})"
                if broken > saturated:
                    state = f"broken (both accuracies below {D_BROKEN:.1f})"
                self.logger.warning(
                    "discriminator %s in %.0f%% of the last %d steps, up to step %d "
                    "(accuracy on real %.2f, on generated %.2f, on reconstructions %.2f); "
                    "no intervention: watch train_l_rec and val_fewshot_acc",
                    state,
                    100 * worst,
                    D_WINDOW_STEPS,
                    self.step,
                    on_real,
                    on_fake,
                    on_recon,
                )
            return
        if worst < 0.5 * D_WINDOW_SHARE and self._window_warned:
            self._window_warned = False
            self.logger.info(
                "discriminator back in balance up to step %d (accuracy on real %.2f, on "
                "generated %.2f)",
                self.step,
                on_real,
                on_fake,
            )

    def _batches(self) -> Iterator[dict]:
        """Training batches without end: one loader pass over the cache is one cache epoch."""
        smart = isinstance(self.cache_base, SmartCacheDataset)
        epoch, previous, wait_s = 0, None, 0.0
        while True:
            epoch += 1
            if smart:
                previous = self._cache_record(epoch, previous, wait_s)
            yield from self.train_loader
            wait_s = 0.0
            if smart:
                t0 = time.perf_counter()
                self.cache_base.update_cache()
                wait_s = time.perf_counter() - t0

    def _cache_ids(self) -> list[str]:
        """DICOM paths of the clips currently held by the train cache."""
        return [
            str(it.get("dicom_relpath", ""))
            for it in getattr(self.cache_base, "_cache", [])
            if isinstance(it, dict)
        ]

    def _cache_record(self, epoch: int, previous: set[str] | None, wait_s: float) -> set[str]:
        ids = self._cache_ids()
        current = set(ids)
        self._last_cache_record = {
            "epoch": epoch,
            "step": self.step,
            "n_items": len(ids),
            "hash": T.cache_hash(ids),
            "n_new": None if previous is None else len(current - previous),
            "update_wait_s": round(wait_s, 3),
        }
        T.append_jsonl(self.paths.cache_hash, self._last_cache_record)
        return current

    # ----- evaluation ----------------------------------------------------------------------
    @torch.no_grad()
    def _validation_batches(self, level: int) -> list[tuple]:
        """The monitoring clips at one resolution: per batch the flat embeddings, the target
        frames, the sector masks and the cycle angles, on the device."""
        cfg = self.cfg
        resolution = cfg.gan.resolutions[level]
        self.encoder.eval()
        out = []
        for batch in self.val_loader:
            prepared = prepare_cycle_batch(batch, self.mean, self.std, self.device, resolution)
            with T.autocast_context(self.device, cfg):
                mu, _ = self.encoder(prepared.x)
            out.append(
                (
                    mu.float().reshape(-1, cfg.latent_dim),
                    prepared.target,
                    prepared.mask,
                    prepared.targets,
                )
            )
        return out

    @torch.no_grad()
    def validate(self, level: int, alpha: float) -> dict[str, Any]:
        """Monitoring terms at one resolution: masked reconstruction, cycle diagnostics and the
        prototype accuracy of the trusted labels.

        ``val_rec`` and ``val_l1`` are measured with BatchNorm running statistics estimated on
        the reconstruction path (:func:`batchnorm_statistics_from`): the error of unseen clips
        as the generator reconstructs when its statistics fit. The same two with the statistics
        of training -- one set for prior samples and reconstructions alike -- are recorded as
        ``val_rec_mixed`` and ``val_l1_mixed``; after a fade-in they are the larger.
        """
        cfg = self.cfg
        resolution = cfg.gan.resolutions[level]
        batches = self._validation_batches(level)
        self.generator.eval()

        def errors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            err_sum = torch.zeros((), device=self.device)
            mask_sum = torch.zeros((), device=self.device)
            abs_sum = torch.zeros((), device=self.device)
            for h, target, mask, _ in batches:
                recon = self.generator(h, level, alpha)
                weights = mask.float()
                err_sum += ((recon.float() - target) ** 2 * weights).sum()
                mask_sum += weights.sum()
                abs_sum += (recon.float() - target).abs().sum()
            return err_sum, mask_sum, abs_sum

        mixed = errors()  # the statistics of training
        with batchnorm_statistics_from(self.generator, [h for h, *_ in batches], level, alpha):
            err_sum, mask_sum, abs_sum = errors()
        if not bool(mask_sum > 0):
            self.logger.warning("empty sector masks in the validation subset: val_rec is 0")
        h_all = torch.cat(
            [h.view(-1, cine.CYCLE_FRAMES, cfg.latent_dim).cpu() for h, *_ in batches]
        ).numpy()
        angles = torch.cat([cycle.cpu() for _, _, _, cycle in batches]).numpy()
        diagnostics = G.cycle_diagnostics(h_all, angles)
        frames = max(h_all.shape[0] * cine.CYCLE_FRAMES, 1)
        out: dict[str, Any] = {
            "val_rec": float(err_sum / mask_sum.clamp_min(1.0)),
            "val_l1": float(abs_sum / (frames * resolution**2)),
            "val_rec_mixed": float(mixed[0] / mixed[1].clamp_min(1.0)),
            "val_l1_mixed": float(mixed[2] / (frames * resolution**2)),
        }
        out.update({f"val_cycle_{key}": diagnostics[key] for key in VAL_CYCLE_KEYS})
        out.update(self._prototype_accuracy(h_all))
        return out

    @torch.no_grad()
    def fewshot(self) -> dict[str, Any]:
        """Few-shot accuracy of the encoder on the evaluation windows of the labelled clips."""
        if self.fewshot_support is None or self.fewshot_queries is None:
            self._build_fewshot_caches()
        if len(self.fewshot_support) == 0 or len(self.fewshot_queries) == 0:
            self.logger.warning("few-shot: no labelled support or query clips, skipped")
            return {}
        t0 = time.perf_counter()
        self.encoder.eval()
        x_support = self._embed_windows(self.fewshot_support)
        x_query = self._embed_windows(self.fewshot_queries)
        acc, n_classes, n_queries = fewshot_accuracy(
            x_support,
            self._fewshot_labels(self.fewshot_support),
            x_query,
            self._fewshot_labels(self.fewshot_queries),
        )
        self.logger.info(
            "few-shot: accuracy %.4f over %d classes, %d queries (%.0f s)",
            acc,
            n_classes,
            n_queries,
            time.perf_counter() - t0,
        )
        return {
            "val_fewshot_acc": acc,
            "val_fewshot_n_classes": n_classes,
            "val_fewshot_n_queries": n_queries,
        }

    def _build_fewshot_caches(self) -> None:
        cfg = self.cfg
        support, queries = self._fewshot_sources
        t0 = time.perf_counter()
        cache_kwargs = dict(
            image_size=cfg.size,
            k=cfg.k,
            windows_per_clip=cfg.eval_windows_per_clip,
            num_workers=cfg.num_init_workers,
            stores=self.stores,
        )
        self.fewshot_support = build_window_cache(
            _subset_of(self.raw_train, support),
            seed=derive_seed(cfg.seed, "fewshot-support"),
            **cache_kwargs,
        )
        self.fewshot_queries = build_window_cache(
            _subset_of(self.raw_val_full, queries),
            seed=derive_seed(cfg.seed, "fewshot-query"),
            **cache_kwargs,
        )
        self.logger.info("few-shot windows cached in %.0f s", time.perf_counter() - t0)

    @staticmethod
    def _fewshot_labels(dataset) -> np.ndarray:
        raw = getattr(dataset, "data", dataset)
        return np.asarray([FEWSHOT_CLASSES.index(entry["view"]) for entry in raw.datalist])

    def _embed_windows(self, dataset) -> np.ndarray:
        """Clip embeddings of a uint8 window cache: the mean of the ``m*k`` posterior means."""
        cfg = self.cfg
        loader = DataLoader(
            dataset,
            batch_size=FEWSHOT_BATCH,
            shuffle=False,
            num_workers=0,
            collate_fn=_collate_windows,
        )
        out = []
        for clips in loader:
            clips = clips.to(self.device, non_blocking=True)
            n_clips, n_windows, size, _ = clips.shape
            frames = clips.reshape(n_clips * n_windows, 1, size, size).float() / 255.0
            with T.autocast_context(self.device, cfg):
                mu = self.encoder.embed(to_encoder_input(frames, self.mean, self.std))
            out.append(
                mu.float()
                .view(n_clips, n_windows // cfg.k, cfg.k, -1)
                .mean(dim=(1, 2))
                .cpu()
                .numpy()
            )
        return np.concatenate(out) if out else np.zeros((0, cfg.latent_dim), dtype=np.float32)

    def _prototype_accuracy(self, h_all: np.ndarray) -> dict[str, Any]:
        """Nearest-centre accuracy over the trusted view labels of the monitoring subset."""
        views = [
            entry.get("view") if entry.get("label") is not None else None
            for entry in self.val_set.datalist
        ]
        named = [(i, v) for i, v in enumerate(views) if v is not None]
        if len({v for _, v in named}) < 2:
            return {}
        emb = np.stack([h_all[i, : G.CYCLE_CENTROID_FRAMES].mean(axis=0) for i, _ in named])
        # the labels go in as an array: `prototype_accuracy` masks with `labels == c`
        acc, counts = T.prototype_accuracy(emb, np.asarray([v for _, v in named]))
        return {"val_proto_acc": acc, "val_proto_counts": counts}

    # ----- records and checkpoints ---------------------------------------------------------
    def _segment_tag(self, segment: G.Segment) -> str:
        return f"seg{segment.index + 1:02d}-{segment.resolution}-{segment.phase}"

    def _segment_checkpoint(self, segment: G.Segment) -> Path:
        return self.paths.checkpoints / f"{self._segment_tag(segment)}.pt"

    def _save_last(self, segment: G.Segment, t: int) -> None:
        save_gan_checkpoint(
            self.paths.last,
            self.encoder,
            self.generator,
            self.discriminator,
            self.cfg,
            step=self.step,
            level=segment.level,
            alpha=G.alpha_at(segment, t),
            val_metrics=self._last_metrics,
            segment=segment,
            git_commit=self.git_commit,
            training={
                "opt_e": self.opt_e.state_dict(),
                "opt_g": self.opt_g.state_dict(),
                "opt_d": self.opt_d.state_dict(),
                "rng": self._rng_snapshot(),
                "monitor": self._monitor_state(),
            },
        )

    def _monitor(self, segment: G.Segment, t: int, end: bool) -> dict[str, Any]:
        """Validate, append a record to ``metrics.jsonl`` and rewrite ``last.pt``."""
        alpha = G.alpha_at(segment, t)
        val = self.validate(segment.level, alpha)
        fewshot = self.fewshot() if end and self.cfg.gan.val_fewshot else {}
        record = _finite(
            {
                "step": self.step,
                "resolution": segment.resolution,
                "level": segment.level,
                "segment": segment.phase,
                "segment_index": segment.index + 1,
                "alpha": round(alpha, 5),
                "segment_end": end,
                "cache": self._last_cache_record,
                "lr_g": self.opt_g.param_groups[0]["lr"],
                "lr_d": self.opt_d.param_groups[0]["lr"],
                "lr_e": self.opt_e.param_groups[0]["lr"],
                **self._train_means(),
                **val,
                **fewshot,
            }
        )
        T.append_jsonl(self.paths.metrics, record)
        self._reset_sums()
        self._last_metrics = record
        self._log_monitor(segment, alpha, record, fewshot)
        self._check_discriminator_streak()
        self._save_last(segment, t)
        return record

    def _log_monitor(self, segment: G.Segment, alpha: float, record: dict, fewshot: dict) -> None:
        tail = (
            f" | few-shot {_fmt(fewshot.get('val_fewshot_acc'))} over "
            f"{fewshot.get('val_fewshot_n_classes', 0)} classes, "
            f"{fewshot.get('val_fewshot_n_queries', 0)} queries"
            if fewshot
            else ""
        )
        self.logger.info(
            "step %6d/%d r=%3d %s %d/%d alpha %.3f | L_D %.4f L_G %.4f L_E %.4f rec %.4f "
            "l1 %.4f cycle %s | D acc real %.3f fake %.3f | grad E %.3f G %.3f D %.3f | "
            "wait %.0f%% %.3f s/step | val rec %.4f l1 %.4f proto %s | cycle flat %.3f rad %.3f "
            "ang %.1f clo %.3f rel %s%s",
            self.step,
            self.total_steps,
            segment.resolution,
            segment.phase,
            segment.index + 1,
            len(self.segments),
            alpha,
            record["train_l_d"],
            record["train_l_g"],
            record["train_l_e"],
            record["train_l_rec"],
            record["train_l1"],
            _fixed(record["train_cycle"]),
            record["train_d_acc_real"],
            record["train_d_acc_fake"],
            record["train_grad_e"],
            record["train_grad_g"],
            record["train_grad_d"],
            100.0 * record["train_data_wait_frac"],
            record["train_step_s"],
            record["val_rec"],
            record["val_l1"],
            _fmt(record.get("val_proto_acc")),
            record["val_cycle_flatness"],
            record["val_cycle_radius_spread"],
            record["val_cycle_angle_error_deg"],
            record["val_cycle_closure"],
            _fmt(record.get("val_cycle_relative_radius")),
            tail,
        )

    # ----- samples -------------------------------------------------------------------------
    @torch.no_grad()
    def render_samples(self, tag: str, level: int) -> None:
        """``samples/<tag>.png``: a row of nine prior samples, then for each of four fixed
        monitoring clips a row of target frames and a row of reconstructions
        (:func:`render_gan_sheet`: BatchNorm statistics per path)."""
        cfg = self.cfg
        batches = self._validation_batches(level)
        width = cfg.gan.batch_clips * cfg.gan.frames_per_clip  # the frames of a training step
        prior = [
            torch.randn(width, cfg.latent_dim, generator=self.samples_generator).to(self.device)
            for _ in range(4)
        ]
        h, target, _, _ = batches[0]
        clips = [
            {
                "target": target[i * cine.CYCLE_FRAMES : (i + 1) * cine.CYCLE_FRAMES],
                "h": h[i * cine.CYCLE_FRAMES : (i + 1) * cine.CYCLE_FRAMES],
            }
            for i in range(min(4, target.shape[0] // cine.CYCLE_FRAMES))
        ]
        render_gan_sheet(
            self.generator,
            self.sample_z.to(self.device),
            clips,
            level,
            1.0,
            self.paths.samples / f"{tag}.png",
            prior,
            [flat for flat, *_ in batches],
        )

    # ----- the schedule --------------------------------------------------------------------
    def _resume_preflight(self) -> dict[str, Any] | None:
        """Check ``--resume`` before anything is built; returns the payload of ``last.pt``.

        The checkpoint must exist, carry a training state and come from this configuration:
        the saved step is mapped on the schedule and the objective of the current config, so
        a difference in either would continue the run in the wrong place. Execution fields and
        optimiser settings may differ; the latter are a warm restart and are logged.
        """
        if not self.resume:
            return None
        if not self.paths.last.is_file():
            raise ValueError(f"--resume needs {self.paths.last}: nothing to resume from")
        payload = T.load_checkpoint(self.paths.last, map_location="cpu")
        if payload.get("training") is None:
            raise ValueError(f"{self.paths.last} carries no training state: start a new run")
        stored = payload.get("config")
        if not isinstance(stored, dict):
            raise ValueError(f"{self.paths.last} records no configuration: start a new run")
        differences = T.config_differences(
            stored, self.cfg.model_dump(mode="json"), T.EXECUTION_FIELDS
        )
        changed = [line.split(":", 1)[0] for line in differences]
        blocking = [
            line
            for line, key in zip(differences, changed, strict=True)
            if key not in T.OPTIMISER_FIELDS
        ]
        if blocking:
            shown = "; ".join(blocking[:6])
            raise ValueError(
                f"--resume would continue {self.paths.root} with another configuration "
                f"({shown}): step {payload['step']} was reached with the stored one. Repeat "
                "the original overrides, or start a new run under another name"
            )
        self._resume_optimiser_changes = [
            line
            for line, key in zip(differences, changed, strict=True)
            if key in T.OPTIMISER_FIELDS
        ]
        self._resume_payload = payload
        return payload

    def _restore(self, segments: list[G.Segment]) -> int:
        """Load the checked ``last.pt``; returns the segment to continue with."""
        payload = self._resume_payload or self._resume_preflight()
        assert payload is not None
        training = payload["training"]
        self.encoder.load_state_dict(payload["encoder"])
        self.generator.load_state_dict(payload["generator"])
        self.discriminator.load_state_dict(payload["discriminator"])
        self.opt_e.load_state_dict(training["opt_e"])
        self.opt_g.load_state_dict(training["opt_g"])
        self.opt_d.load_state_dict(training["opt_d"])
        self._rng_restore(training["rng"])
        self._restore_monitor(training.get("monitor"))
        self.step = int(payload["step"])
        self._keep_metrics_up_to(self.step)
        # what the next segment checkpoint and the summary would record had the run not stopped
        last = dict(payload.get("val_metrics") or {})
        self._last_metrics = last
        if last.get("segment_end") and "val_fewshot_acc" in last:
            self._final_fewshot_acc = last["val_fewshot_acc"]
        self.logger.info(
            "resumed after step %d (segment %s, %s)",
            self.step,
            payload.get("segment"),
            payload.get("phase"),
        )
        for change in self._resume_optimiser_changes:
            self.logger.warning("resumed with another optimiser setting: %s", change)
        return next((s.index for s in segments if s.end > self.step), len(segments))

    def _keep_metrics_up_to(self, step: int) -> None:
        """Drop the records of the interrupted attempt that lie beyond the resumed step.

        ``metrics.jsonl`` and ``cache_hash.jsonl`` alike: the cache epochs of a resumed run
        start at 1 again, so the epochs of the abandoned attempt would describe another
        history. A record without a step, or a torn last line, is dropped as well.
        """
        for path in (self.paths.metrics, self.paths.cache_hash):
            if not path.is_file():
                continue
            kept = []
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    beyond = not line.strip() or _record_step(json.loads(line)) > step
                except (ValueError, KeyError, TypeError):
                    beyond = True
                kept.extend([] if beyond else [line])
            write_text_atomic(path, "".join(line + "\n" for line in kept))

    def fit(self) -> dict[str, Any]:
        """Run the whole schedule; returns the run summary (run, root, steps, few-shot accuracy)."""
        self._resume_preflight()  # before anything is built: a missing checkpoint fails at once
        if not self._setup_done:
            self.setup()
        cfg = self.cfg
        segments = self.segments
        self.total_steps = sum(s.length for s in segments)
        smart = isinstance(self.cache_base, SmartCacheDataset)
        self._reset_sums()
        self._reset_monitor()
        t0 = time.perf_counter()
        try:
            start = self._restore(segments) if self.resume else 0
            for done in segments[:start]:
                if done.end == self.step and not self._segment_checkpoint(done).is_file():
                    self._finish_segment(done)  # interrupted between last.pt and the segment files
            if smart:
                self.cache_base.start()
            batches = self._batches()
            for segment in segments[start:]:
                self.generator.set_level(segment.level)
                self.discriminator.set_level(segment.level)
                self._backbone_frozen = None  # set_level made every block trainable again
                first_t = max(0, self.step - segment.start)
                if first_t == 0:
                    self.logger.info(
                        "segment %d/%d: %s at %d px, %d steps (steps %d-%d)",
                        segment.index + 1,
                        len(segments),
                        segment.phase,
                        segment.resolution,
                        segment.length,
                        segment.start + 1,
                        segment.end,
                    )
                for t in range(first_t, segment.length):
                    t_fetch = time.perf_counter()
                    batch = next(batches)
                    fetch_s = time.perf_counter() - t_fetch
                    self.opt_g.param_groups[0]["lr"] = G.generator_lr(segment, t, cfg)
                    self._freeze_generator_backbone(segment, t)
                    out = self.train_step(batch, segment.level, G.alpha_at(segment, t), fetch_s)
                    self.step += 1
                    self._accumulate(out)
                    self._watch_discriminator(out)
                    if self.trace_steps:
                        self.step_log.append({key: float(value) for key, value in out.items()})
                    end = t == segment.length - 1
                    if self.step % cfg.gan.val_every == 0 or end:
                        self._monitor(segment, t, end)
                    elif self.step % STREAK_CHECK_EVERY == 0:
                        self._check_discriminator_streak()
                self._finish_segment(segment)
            save_gan_checkpoint(
                self.paths.final,
                self.encoder,
                self.generator,
                self.discriminator,
                cfg,
                step=self.step,
                level=segments[-1].level,
                alpha=1.0,
                val_metrics=self._last_metrics,
                segment=segments[-1],
                git_commit=self.git_commit,
            )
            complete = {
                "run": self.run_name,
                "backbone": cfg.backbone,
                "lambda_cycle": cfg.gan.lambda_cycle,
                "sampling": cfg.gan.sampling,
                "steps": self.step,
                "resolution": segments[-1].resolution,
                "git_commit": self.git_commit,
                "final_val_fewshot_acc": self._final_fewshot_acc,
            }
            write_text_atomic(self.paths.complete, json.dumps(complete, indent=2) + "\n")
            self.logger.info(
                "run complete: %d steps in %.0f s -> %s",
                self.step,
                time.perf_counter() - t0,
                self.paths.complete,
            )
            return {
                "run": self.run_name,
                "root": str(self.paths.root),
                "steps": self.step,
                "resolution": segments[-1].resolution,
                "final_val_fewshot_acc": self._final_fewshot_acc,
            }
        finally:
            if smart:
                self.cache_base.shutdown()
            self.close()

    def _finish_segment(self, segment: G.Segment) -> None:
        """Close a segment: keep its few-shot accuracy, write its checkpoint and its samples."""
        last = self._last_metrics
        closed = last.get("segment_index") == segment.index + 1 and bool(last.get("segment_end"))
        if closed and "val_fewshot_acc" in last:
            self._final_fewshot_acc = last["val_fewshot_acc"]
        save_gan_checkpoint(
            self._segment_checkpoint(segment),
            self.encoder,
            self.generator,
            self.discriminator,
            self.cfg,
            step=segment.end,
            level=segment.level,
            alpha=1.0 if segment.phase == "stab" else G.alpha_at(segment, segment.length - 1),
            val_metrics=last if closed else {},
            segment=segment,
            git_commit=self.git_commit,
        )
        self.render_samples(self._segment_tag(segment), segment.level)
        self.logger.info(
            "segment %d/%d closed: %s",
            segment.index + 1,
            len(self.segments),
            self._segment_checkpoint(segment).name,
        )


def summarize_metrics(run_dir: Path | str) -> pd.DataFrame:
    """Per-segment means of one run's ``metrics.jsonl``: step time, data wait, D accuracies,
    losses, validation terms and the segment-end few-shot accuracy."""
    path = Path(run_dir) / "metrics.jsonl"
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    rows, previous_end = [], 0
    for index, part in pd.DataFrame(records).groupby("segment_index", sort=True):
        end = int(part["step"].max())
        row: dict[str, Any] = {
            "segment_index": int(index),
            "resolution": int(part["resolution"].iloc[0]),
            "segment": str(part["segment"].iloc[0]),
            "start_step": previous_end + 1,
            "end_step": end,
            "steps": end - previous_end,
            "records": len(part),
        }
        for column in SUMMARY_COLUMNS:
            values = (
                pd.to_numeric(part[column], errors="coerce").dropna()
                if column in part
                else pd.Series(dtype=float)
            )
            row[column] = float(values.mean()) if len(values) else float("nan")
        fewshot = (
            part["val_fewshot_acc"].dropna()
            if "val_fewshot_acc" in part
            else pd.Series(dtype=float)
        )
        row["val_fewshot_acc"] = float(fewshot.iloc[-1]) if len(fewshot) else float("nan")
        rows.append(row)
        previous_end = end
    return pd.DataFrame(rows)
