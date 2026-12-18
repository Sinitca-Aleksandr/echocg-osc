"""Stages 2-3: the L2 embedding of the autoencoder (triplet loss, two schedules).

Stage 2 (``latent``): the backbone of a stage-1 autoencoder run is frozen; the encoder's
latent projection (``head``) is trained with a batch-hard triplet loss on the labelled MIMIC
train clips (P classes x K clips per batch, one random window per clip) under the same LR
chain of convergence steps as stage 1, driven by the 5-shot few-shot accuracy on the labelled
val clips. Classes with fewer than two labelled clips (and the classes named in
``embed.exclude_classes``) are not trained.

Stage 3 (``joint``): the whole encoder is trained with the same loss under a ``OneCycleLR``
(``anneal_strategy="cos"``, peak ``embed.max_lr`` or ``lr * lr_decay``) of a fixed
``embed.joint_epochs``, starting from the stage-2 run's best checkpoint.

Two loss/model extensions, both off by default: ``embed.arcface_margin > 0`` adds an
ArcFace term over learnable class prototypes (``models.ArcFaceHead``, weighted by
``embed.arcface_weight``; its weights are training machinery and never enter a
checkpoint), and ``embed.normalize_features`` L2-normalises the pooled backbone features
before the head (stage 2 may enable it over a parent that trained without it -- the
parent's head then only serves as the initialisation; stage 3 refuses a parent of
another setting).

Both stages consume the SAME persistent clip caches as stage 1 (train chain with masks and
scale-on-device, val chain with ``val_windows_per_clip``), so nothing is re-decoded: the
first stage to touch a clip pays its decode, every later epoch reads the file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from echocg_osc import mimic_echo
from echocg_osc import models as B
from echocg_osc.config import Config, anchor
from echocg_osc.fewshot import assign, draw_support, prototypes
from echocg_osc.models import ArcFaceHead, Encoder
from echocg_osc.seeds import derive_seed, loader_generator, seed_everything
from echocg_osc.splits import assert_manifest_disjoint, load_split_manifests, write_text_atomic
from echocg_osc.train import (
    CHECKPOINT_RECIPE,
    LrChain,
    RunPaths,
    _json_default,
    append_jsonl,
    autocast_context,
    configure_logging,
    environment_info,
    git_commit,
    load_checkpoint,
    log_tensorboard,
    open_tensorboard,
    prepare_batch_on_device,
    release_handlers,
    reserve_cache_dir,
    restore_tempdir,
    save_checkpoint,
)
from echocg_osc.transforms import collate_cine_batches

STAGES: tuple[str, ...] = ("latent", "joint")
PARENT_CHECKPOINT = "best.pt"
FEWSHOT_SHOTS = 5  # k of the monitoring few-shot accuracy (val_fewshot_acc)
FEWSHOT_REPEATS = 20  # seeded support draws averaged into val_fewshot_acc

logger = logging.getLogger(__name__)


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine distance along the last axis: ``1 - cos(a, b)`` (``[N, D] -> [N]``)."""
    return 1.0 - F.cosine_similarity(a, b, dim=-1)


def batch_hard_triplets(
    embeddings: torch.Tensor, clip_ids: Sequence[int], labels: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(anchor, positive, negative)`` index tensors of the batch-hard triplets.

    The embeddings are unit-norm, so ``1 - E E^T`` is the cosine-distance matrix. For every
    anchor (one embedding per clip: the window's frames are the encoder channels) the hardest
    positive is the same-label embedding of ANOTHER clip with the largest distance, the
    hardest negative the other-label embedding with the smallest distance; anchors
    without a candidate (their label's only clip is their own, or no other label in the
    batch) are dropped. The selection runs under ``no_grad``: the caller indexes the graphed
    embeddings with the returned indices, so the gradient flows through the selected values.
    """
    with torch.no_grad():
        e = embeddings.detach().float()
        d = 1.0 - e @ e.T
        clips = torch.as_tensor(list(clip_ids), device=e.device)
        labs = torch.as_tensor(list(labels), device=e.device)
        same_clip = clips[:, None] == clips[None, :]
        same_label = labs[:, None] == labs[None, :]
        pos_mask = same_label & ~same_clip
        neg_mask = ~same_label
        pos_idx = d.masked_fill(~pos_mask, float("-inf")).argmax(dim=1)
        neg_idx = d.masked_fill(~neg_mask, float("inf")).argmin(dim=1)
        valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        anchors = valid.nonzero(as_tuple=False).squeeze(1)
    return anchors, pos_idx[anchors], neg_idx[anchors]


class PKSampler:
    """Batch sampler of P classes x K labelled clips ("P-K") for the triplet loss.

    Per epoch, every eligible class (at least ``min_class_clips`` clips -- classes with fewer
    are not trained and reported in :attr:`excluded`) has its clips shuffled and cut into
    chunks of ``samples_per_class``; a trailing short chunk is padded by resampling the class
    with replacement, so every chunk holds exactly K indices. A padded duplicate is never a
    positive of its original: the triplet mining matches on clip identity. The chunk queues
    are consumed one chunk per class per batch, ``classes_per_batch`` classes per batch,
    until every chunk has been emitted: each clip is sampled exactly once per epoch, and the
    tail batches may carry fewer than P classes once the small classes have run out.
    """

    def __init__(
        self,
        labels: Sequence[int],
        classes_per_batch: int,
        samples_per_class: int,
        generator: torch.Generator,
        min_class_clips: int = 2,
    ) -> None:
        self.P = int(classes_per_batch)
        self.K = int(samples_per_class)
        self.generator = generator
        self.min_class_clips = int(min_class_clips)
        by_class: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(labels):
            by_class[int(label)].append(index)
        self.excluded: list[int] = sorted(
            c for c, indices in by_class.items() if len(indices) < self.min_class_clips
        )
        self.by_class: dict[int, list[int]] = {
            c: indices for c, indices in by_class.items() if len(indices) >= self.min_class_clips
        }
        if not self.by_class:
            raise ValueError(
                "no class has at least "
                f"{self.min_class_clips} labelled clips: the triplet sampler has nothing to draw"
            )

    def _chunks(self, indices: list[int]) -> list[list[int]]:
        perm = torch.randperm(len(indices), generator=self.generator).tolist()
        shuffled = [indices[i] for i in perm]
        chunks = [shuffled[i : i + self.K] for i in range(0, len(shuffled), self.K)]
        if len(chunks[-1]) < self.K:
            # pad the trailing short chunk so it still holds at least two DISTINCT clips when
            # the class has them: a chunk whose members are all the same clip would leave the
            # triplet mining without a positive (the loss would be undefined)
            last = chunks[-1]
            candidates = [i for i in shuffled if i not in set(last)]
            padding = [
                candidates[j % len(candidates)] if candidates else last[j % len(last)]
                for j in range(self.K - len(last))
            ]
            chunks[-1] = last + padding
        return chunks

    def __iter__(self) -> Iterator[list[int]]:
        queues: list[list[list[int]]] = []
        for c in sorted(self.by_class):
            chunks = self._chunks(self.by_class[c])
            order = torch.randperm(len(chunks), generator=self.generator).tolist()
            queues.append([chunks[i] for i in order])
        while queues:
            batch: list[int] = []
            for queue in queues:
                if len(batch) >= self.P * self.K:
                    break
                batch.extend(queue.pop(0))
            if batch:
                yield batch
            queues = [queue for queue in queues if queue]

    def _epoch_passes(self) -> tuple[int, int]:
        """``(passes, minable)`` of one epoch, simulated with the exact :meth:`__iter__`
        logic: a pass pops one chunk from each non-empty class queue in sorted class order
        until ``P`` chunks (the ``P * K``-sample batch cap), and the epoch ends when every
        queue is dry. A pass mines a triplet only while its batch carries >= 2 classes (a
        single-class batch has no negative), so ``minable`` counts exactly the passes the
        trainer steps the optimizer -- and the OneCycleLR -- on.

        Neither number has a safe closed form: ``ceil(total_chunks / P)`` undercounts the
        epoch badly on uneven corpora (77 vs 254 batches on MIMIC), and the second-longest
        queue is not the minable count once ``P`` is below the number of classes (the tail
        queues starve behind the batch cap), so both are simulated.
        """
        classes = sorted(self.by_class)
        remaining = {c: math.ceil(len(self.by_class[c]) / self.K) for c in classes}
        passes = minable = 0
        while any(count > 0 for count in remaining.values()):
            popped = 0
            for c in classes:
                if popped == self.P:
                    break
                if remaining[c] > 0:
                    remaining[c] -= 1
                    popped += 1
            passes += 1
            if popped >= 2:
                minable += 1
        return passes, minable

    def __len__(self) -> int:
        """The exact number of batches of one epoch: the round-robin ends with the class
        queues running dry, not with the flat ``total_chunks / P`` division."""
        return self._epoch_passes()[0]

    def minable_batches(self) -> int:
        """The batches of one epoch that yield a triplet: the steps the optimizer and the
        OneCycleLR actually take on them (single-class tail passes are skipped)."""
        return self._epoch_passes()[1]


class IndexedClips(Dataset):
    """Clip items tagged with their dataset index (a ``"clip"`` key): the clip identity the
    batch-hard mining needs to keep a padded duplicate from becoming its original's positive."""

    def __init__(self, inner: Dataset) -> None:
        self.inner = inner

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, index: int) -> dict:
        item = dict(self.inner[index])
        item["clip"] = int(index)
        return item


def clip_embeddings(
    encoder: Encoder, frames: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, k: int
) -> torch.Tensor:
    """Unit-norm mean over the window embeddings of every clip: ``[B, m*k, S, S] -> [B, D]``.

    ``frames`` may be uint8 (the train chain's scale-on-device output, divided by 255 here --
    the chain's own values) or already-scaled float32 (the val chain). Every window of *k*
    consecutive frames is one encoder input (its frames are the three channels), so a clip's
    embedding pools the embeddings of its *m* windows.
    """
    if frames.dtype == torch.uint8:
        frames = frames.float() / 255.0
    b, t, _size, _ = frames.shape
    m = t // k
    x = B.to_encoder_input(B.window_batches(frames, k), mean, std)
    emb = encoder.embed(x)
    return F.normalize(emb.float().view(b, m, -1).mean(dim=1), dim=-1)


def _closed_accuracy(X: np.ndarray, labels: np.ndarray, support: dict[int, np.ndarray]) -> float:
    """Nearest-prototype accuracy over the points whose class holds a support prototype.

    ``pred`` indexes the prototype rows, which follow the ``support`` insertion order: they are
    mapped back to class values before the comparison, so a filtered support (the eligible
    classes of a few-shot draw) is scored against the right truths instead of being offset
    against the full class list. Points whose class has no prototype are dropped -- the
    closed-set protocol of :func:`echocg_osc.fewshot.evaluate` scores eligible classes only.
    """
    protos = prototypes(X, support)
    pred, _accepted, _d = assign(X, protos)
    support_classes = list(support.keys())
    pred_classes = np.asarray(
        [support_classes[p] if p >= 0 else -1 for p in pred.tolist()], dtype=np.int64
    )
    scored = np.isin(labels, support_classes)
    if not scored.any():
        return float("nan")
    return float((pred_classes[scored] == labels[scored]).mean())


# ----- trainer ------------------------------------------------------------------------------
class EmbedTrainer:
    """Trainer of the embedding stages (2: ``latent`` on a frozen backbone, 3: ``joint``).

    Shares the run-directory, locking, logging, checkpoint and persistent-cache machinery of
    :class:`echocg_osc.train.Trainer`; the model is the parent run's ENCODER (its ``latent_dim``
    must equal ``cfg.latent_dim``). Stage 2 trains the latent projection with the backbone
    frozen; stage 3 unfreezes the whole encoder. ``from_run`` names the parent run under
    ``output_root``.
    """

    def __init__(
        self,
        cfg: Config,
        run_name: str,
        *,
        stage: str,
        from_run: str,
        data_root: Path | str,
        split_dir: Path | str | None = None,
        device: torch.device | str | None = None,
        model: Encoder | None = None,
        train_dataset=None,
        val_dataset=None,
        force: bool = False,
    ) -> None:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
        if not from_run:
            raise ValueError(
                "from_run is required: the run whose checkpoint this stage starts from"
            )
        if cfg.num_workers > 0 and sys.platform == "win32":
            raise ValueError(
                "num_workers must be 0 on Windows: spawned workers would copy the cache"
            )
        self.cfg = cfg
        self.run_name = run_name
        self.stage = stage
        self.from_run = from_run
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        self.paths = RunPaths.create(cfg, run_name, dirs=("checkpoints",), force=force)
        self._lock = self.paths.lock()
        self.git_commit: str | None = None
        self.logger = logging.getLogger(f"echocg_osc.train_embed.{run_name}")
        self.data_root = Path(data_root)
        self.split_dir = Path(split_dir) if split_dir is not None else cfg.split_dir
        self.manifest = load_split_manifests(self.split_dir)
        self.cache_root = anchor(cfg.cache_dir) if cfg.cache_dir is not None else None
        self.encoder = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.raw_train = None
        self.raw_val = None
        self.train_loader = None
        self.val_loader = None
        self.loss_fn = nn.TripletMarginWithDistanceLoss(
            distance_function=cosine_distance, margin=cfg.embed.margin
        )
        self.arcface: ArcFaceHead | None = None
        self.optimizer = None
        self.scaler = None
        self.scheduler = None
        self.chain = LrChain(
            steps=cfg.lr_steps,
            decay=cfg.lr_decay,
            patience=cfg.patience,
            min_delta=cfg.min_delta,
            max_step_epochs=cfg.max_step_epochs,
            base_lr=cfg.lr,
            warmup_epochs=cfg.warmup_epochs,
            lower_is_better=False,  # val_fewshot_acc: higher is better
        )
        self.mean = self.std = None
        self.parent: dict[str, Any] | None = None
        #: The backbone ACTUALLY carried by the encoder: the parent checkpoint's field when
        # the encoder was loaded from it (the base config's default names the wrong
        # architecture whenever the parent is not the config's backbone). Recorded into the
        # checkpoints so the next stage and the export rebuild the stored weights.
        self.parent_backbone: str | None = None
        self.best_fewshot = -math.inf
        self.best_epoch = 0
        self.val_embeddings: np.ndarray | None = None
        self.val_labels: np.ndarray | None = None
        self._handlers: list[logging.Handler] = []
        self._setup_done = False
        self._env: dict[str, Any] = {}
        self._saved_tempdir: str | None = None
        self._tempdir_changed = False
        self._grad_asserted = False
        self._tb: Any = None

    # ----- setup ---------------------------------------------------------------------------
    def _configure_logging(self) -> None:
        self._handlers = configure_logging(self.logger, self.paths.log)

    def _write_env(self) -> None:
        self.paths.env.write_text(
            "\n".join(f"{k}: {v}" for k, v in self._env.items()) + "\n", encoding="utf-8"
        )

    def close(self) -> None:
        release_handlers(self.logger, self._handlers)
        self._handlers = []
        if self._tb is not None:
            self._tb.close()
            self._tb = None
        if self._tempdir_changed:
            restore_tempdir(self._saved_tempdir)
            self._saved_tempdir = None
            self._tempdir_changed = False
        self._lock.release()

    def _load_parent_encoder(self) -> None:
        """Build the encoder from the parent run's checkpoint (or take the injected model).

        The parent's ``normalize_features`` flag travels with its checkpoint. Stage 2 may
        enable the normalisation over a parent that trained without it (the parent's head
        weights only serve as the initialisation of a rescaled problem); stage 3 continues
        the parent's embedding and refuses a parent of another setting. The guard is the
        embedding-stages' analogue of the latent-dim guard below. The parent's backbone
        name is kept in :attr:`parent_backbone`: this run's own checkpoints must record the
        architecture they actually store, not ``cfg.backbone`` (which defaults to the base
        config's backbone and names the wrong model for any other parent).
        """
        cfg = self.cfg
        if self.encoder is not None:
            self.parent = {"run": self.from_run, "checkpoint": PARENT_CHECKPOINT}
            return
        parent_path = cfg.runs_root / self.from_run / "checkpoints" / PARENT_CHECKPOINT
        if not parent_path.is_file():
            raise ValueError(
                f"no checkpoint at {parent_path}: the parent run {self.from_run!r} must be "
                "trained before this stage"
            )
        payload = load_checkpoint(parent_path)
        if payload.get("recipe") != CHECKPOINT_RECIPE:
            raise ValueError(
                f"the parent run {self.from_run!r} was saved with the checkpoint recipe "
                f"{payload.get('recipe')!r} but this code expects {CHECKPOINT_RECIPE!r}: "
                "stages 2-3 refuse a parent of another input recipe"
            )
        self.parent_backbone = str(payload["backbone"])
        if int(payload["latent_dim"]) != int(cfg.latent_dim):
            raise ValueError(
                f"the parent run {self.from_run!r} was trained with latent_dim "
                f"{int(payload['latent_dim'])} but this run configures latent_dim "
                f"{int(cfg.latent_dim)}: stages 2-3 refuse a parent of another latent size"
            )
        stored_features = bool(payload.get("normalize_features", False))
        if self.stage == "joint" and stored_features != cfg.embed.normalize_features:
            raise ValueError(
                f"the parent run {self.from_run!r} was trained with normalize_features="
                f"{stored_features} but this run configures normalize_features="
                f"{cfg.embed.normalize_features}: stage 3 continues the parent's embedding "
                "and must keep its feature normalisation"
            )
        backbone = B.create_backbone(payload["backbone"], pretrained=False)
        size = int(payload["config"]["spatial_size"][0])
        encoder = Encoder(
            backbone, cfg.latent_dim, size, normalize_features=cfg.embed.normalize_features
        )
        encoder.load_state_dict(payload["encoder"])
        self.encoder = encoder
        self.parent = {
            "run": self.from_run,
            "checkpoint": PARENT_CHECKPOINT,
            "sha256": hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        }

    def _build_train_data(self):
        cfg = self.cfg
        labelled = mimic_echo.labelled_entries(self.raw_train, exclude=cfg.embed.exclude_classes)
        dropped = len(self.raw_train.datalist) - len(labelled)
        self.logger.info(
            "embedding training clips: %d labelled of %d (%d dropped: unlabelled or excluded)",
            len(labelled),
            len(self.raw_train),
            dropped,
        )
        subset = mimic_echo.subset_of(self.raw_train, labelled)
        sampler = PKSampler(
            [entry["label"] for entry in subset.datalist],
            cfg.embed.classes_per_batch,
            cfg.embed.samples_per_class,
            generator=loader_generator(derive_seed(cfg.seed, "pk")),
        )
        if sampler.excluded:
            names = [subset.classes[c] for c in sampler.excluded]
            self.logger.info(
                "%d classes with fewer than %d labelled clips are not trained: %s",
                len(names),
                sampler.min_class_clips,
                names,
            )
        return IndexedClips(
            mimic_echo.build_dataset(
                self.data_root,
                self.split_dir,
                split="train",
                frames_per_clip=cfg.k,
                image_size=cfg.size,
                seed=derive_seed(cfg.seed, "train-chain"),
                cache_dir=self.cache_root,
                with_mask=True,
                augment=True,  # the same noise augmentation the encoder saw in stage 1
                prob_threshold=cfg.prob_threshold,
                sector=cfg.sector,
                raw=subset,
                scale_on_device=True,
            )
        ), sampler

    def _build_val_data(self):
        cfg = self.cfg
        labelled = mimic_echo.labelled_entries(self.raw_val)
        if not labelled:
            raise ValueError(
                "no labelled validation clips under the current prob_threshold: the embedding "
                "stages monitor val_fewshot_acc and cannot run without them"
            )
        subset = mimic_echo.subset_of(self.raw_val, labelled)
        return mimic_echo.build_dataset(
            self.data_root,
            self.split_dir,
            split="val",
            frames_per_clip=cfg.k,
            image_size=cfg.size,
            seed=derive_seed(cfg.seed, "val-chain"),
            with_mask=True,
            windows_per_clip=cfg.val_windows_per_clip,
            cache_dir=self.cache_root,
            prob_threshold=cfg.prob_threshold,
            sector=cfg.sector,
            raw=subset,
        )

    def setup(self) -> None:
        seed_everything(self.cfg.seed)
        self._configure_logging()
        cfg = self.cfg
        self.paths.config.write_text(cfg.to_yaml(), encoding="utf-8")
        self.git_commit = git_commit()
        env = environment_info(self.device)
        env["git_commit"] = self.git_commit
        env["cache_dir"] = str(self.cache_root) if self.cache_root is not None else None
        env["stage"] = self.stage
        env["parent_run"] = self.from_run
        self._env = env
        self._write_env()
        self.logger.info(
            "run %s -> %s (stage %s, parent %s)",
            self.run_name,
            self.paths.root,
            self.stage,
            self.from_run,
        )
        self.logger.info("environment %s", env)
        if cfg.tensorboard:
            self._tb = open_tensorboard(self.paths.root, self.logger)

        assert_manifest_disjoint(self.manifest)
        self.raw_train = mimic_echo.MimicEchoDataset(
            self.data_root,
            self.split_dir,
            split="train",
            prob_threshold=cfg.prob_threshold,
            label_space=cfg.label_space,
            refresh_index=cfg.refresh_index,
            limit=cfg.max_train_clips,
            limit_seed=derive_seed(cfg.seed, "limit-train"),
        )
        self.raw_val = mimic_echo.MimicEchoDataset(
            self.data_root,
            self.split_dir,
            split="val",
            prob_threshold=cfg.prob_threshold,
            label_space=cfg.label_space,
            refresh_index=cfg.refresh_index,
            limit=cfg.max_val_clips,
            limit_seed=derive_seed(cfg.seed, "limit-val"),
        )
        self._saved_tempdir = reserve_cache_dir(
            self.cache_root, len(self.raw_train), len(self.raw_val)
        )
        self._tempdir_changed = self.cache_root is not None

        self._load_parent_encoder()
        self.encoder.to(self.device)
        self.mean, self.std = B.backbone_stats(self.encoder.backbone)
        if self.stage == "latent":
            for name, parameter in self.encoder.named_parameters():
                parameter.requires_grad_(name.startswith("head"))
        else:
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(True)
        trainable = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        self.logger.info(
            "encoder backbone=%s latent=%d params=%.3fM trainable=%.3fM (%s)",
            self.parent_backbone or cfg.backbone,
            cfg.latent_dim,
            sum(p.numel() for p in self.encoder.parameters()) / 1e6,
            trainable / 1e6,
            "projection head only, backbone frozen" if self.stage == "latent" else "whole encoder",
        )
        if cfg.embed.arcface_margin > 0.0:
            self.arcface = ArcFaceHead(
                cfg.latent_dim,
                self.raw_train.num_classes,
                margin=cfg.embed.arcface_margin,
                scale=cfg.embed.arcface_scale,
            ).to(self.device)
            self.logger.info(
                "arcface: %d class prototypes, margin %g, scale %g, weight %g",
                self.raw_train.num_classes,
                cfg.embed.arcface_margin,
                cfg.embed.arcface_scale,
                cfg.embed.arcface_weight,
            )
        parameters = [p for p in self.encoder.parameters() if p.requires_grad]
        if self.arcface is not None:
            parameters += list(self.arcface.parameters())
        if not parameters:
            raise ValueError("no trainable parameters: refusing to run an empty optimisation")
        self.optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)

        if self.train_dataset is None:
            self.train_dataset, self.sampler = self._build_train_data()
        else:
            self.train_dataset = IndexedClips(self.train_dataset)
            self.sampler = PKSampler(
                [entry["label"] for entry in self.raw_train.datalist],
                cfg.embed.classes_per_batch,
                cfg.embed.samples_per_class,
                generator=loader_generator(derive_seed(cfg.seed, "pk")),
            )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_sampler=self.sampler,
            num_workers=0,
            collate_fn=collate_cine_batches,
        )
        if self.val_dataset is None:
            self.val_dataset = self._build_val_data()
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_cine_batches,
        )
        self.logger.info(
            "train %d labelled clips; %d triplet batches per epoch; val %d labelled clips "
            "(%d windows per clip)",
            len(self.train_dataset),
            len(self.train_loader),
            len(self.val_dataset),
            cfg.val_windows_per_clip,
        )
        self._setup_done = True

    # ----- epochs ---------------------------------------------------------------------------
    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _train_epoch(self, epoch: int, first_step: int, steps_per_epoch: int) -> dict[str, Any]:
        cfg = self.cfg
        was_training = self.encoder.training
        self.encoder.train()
        amp = autocast_context(self.device, cfg)
        loss_sum = torch.zeros((), device=self.device)
        arcface_sum = torch.zeros((), device=self.device)
        dist_pos_sum = torch.zeros((), device=self.device)
        dist_neg_sum = torch.zeros((), device=self.device)
        n_triplets = 0
        n_windows = 0
        n_losses = 0
        lr = self.chain.base_lr
        for step, batch in enumerate(self.train_loader):
            clip_ids = batch.pop("clip").to(self.device)
            prepared = prepare_batch_on_device(
                batch, self.mean, self.std, self.device, cfg.ssim_window, cfg.k, noise=True
            )
            lr = (
                self.chain.lr_for(first_step + step, steps_per_epoch)
                if self.stage == "latent"
                else self.optimizer.param_groups[0]["lr"]
            )
            if self.stage == "latent":
                self._set_lr(lr)
            labels_t = torch.as_tensor(prepared.labels, device=self.device)
            # the train chain hands out one window per clip: one embedding per clip
            with amp:
                embeddings = self.encoder.embed(prepared.x)
            embeddings = embeddings.float()
            anchors, positives, negatives = batch_hard_triplets(
                embeddings, clip_ids.tolist(), labels_t.tolist()
            )
            if anchors.numel() == 0:
                # nothing minable in this batch (a tail batch whose chunks carry a single
                # distinct clip each, or a single class): no gradient, no loss term
                continue
            loss = self.loss_fn(embeddings[anchors], embeddings[positives], embeddings[negatives])
            arcface_loss = None
            if self.arcface is not None:
                # the embeddings are unit-norm float32 here, so the angular arithmetic of the
                # ArcFace head runs in full precision under AMP as well
                arcface_loss = self.arcface(embeddings, labels_t)
                loss = loss + self.cfg.embed.arcface_weight * arcface_loss
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.isfinite(loss), "a non-finite triplet loss"
            if self.stage == "latent" and not self._grad_asserted:
                head_grad = [
                    p.grad
                    for n, p in self.encoder.named_parameters()
                    if n.startswith("head") and p.requires_grad
                ]
                frozen_grad = [
                    p.grad for n, p in self.encoder.named_parameters() if not n.startswith("head")
                ]
                assert not any(g is not None for g in frozen_grad), "a frozen encoder grad leaked"
                assert any(g is not None for g in head_grad), "the projection took no gradient"
                self._grad_asserted = True
            clipped = [p for p in self.encoder.parameters() if p.requires_grad]
            if self.arcface is not None:
                clipped += list(self.arcface.parameters())
            nn.utils.clip_grad_norm_(clipped, cfg.grad_clip)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
                lr = self.optimizer.param_groups[0]["lr"]
            with torch.no_grad():
                loss_sum += loss.detach()
                if arcface_loss is not None:
                    arcface_sum += arcface_loss.detach()
                dist_pos_sum += cosine_distance(embeddings[anchors], embeddings[positives]).sum()
                dist_neg_sum += cosine_distance(embeddings[anchors], embeddings[negatives]).sum()
            n_triplets += int(anchors.numel())
            n_windows += int(embeddings.shape[0])
            n_losses += 1
        self.encoder.train(was_training)
        return {
            "train_triplet": float(loss_sum) / max(1, n_losses),
            "train_arcface": float(arcface_sum) / max(1, n_losses),
            "train_dist_pos": float(dist_pos_sum) / max(1, n_triplets),
            "train_dist_neg": float(dist_neg_sum) / max(1, n_triplets),
            "train_frac_active": n_triplets / max(1, n_windows),
            "lr": lr,
            "train_clips": n_windows,
        }

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict[str, Any]:
        cfg = self.cfg
        was_training = self.encoder.training
        self.encoder.eval()
        embeddings, labels = [], []
        for batch in self.val_loader:
            frames = batch["image"].to(self.device, non_blocking=True)
            emb = clip_embeddings(self.encoder, frames, self.mean, self.std, cfg.k)
            embeddings.append(emb.cpu().numpy())
            labels.extend(int(v) for v in batch["label"])
        X = np.concatenate(embeddings, axis=0).astype(np.float32)
        y = np.asarray(labels, dtype=np.int64)
        self.val_embeddings, self.val_labels = X, y
        classes = np.unique(y)
        idx_by_class = {c: np.flatnonzero(y == c) for c in classes}
        # 5-shot few-shot accuracy over seeded support draws; a corpus too small for 5 clips
        # per class (tests, smoke runs) falls back to the largest feasible k
        shots = min(FEWSHOT_SHOTS, max((len(idx_by_class[c]) for c in classes), default=1))
        eligible = [c for c in classes if len(idx_by_class[c]) >= shots]
        accs = []
        for repeat in range(FEWSHOT_REPEATS):
            if len(eligible) < 2:
                break
            rng = np.random.default_rng(derive_seed(cfg.seed, "val-fewshot", epoch, repeat))
            support = draw_support(idx_by_class, eligible, shots, rng)
            accs.append(_closed_accuracy(X, y, support))
        metrics: dict[str, Any] = {
            "val_fewshot_acc": float(np.mean(accs)) if accs else float("nan"),
            "val_fewshot_k": int(shots),
            "val_fewshot_classes": len(eligible),
            "val_fewshot_repeats": len(accs),
            "val_clips": int(len(y)),
        }
        # all-clip prototypes (the classic monitoring accuracy)
        support_all = {c: idx_by_class[c] for c in classes}
        metrics["val_proto_acc"] = _closed_accuracy(X, y, support_all)
        # batch-hard triplet loss over deterministic P-K batches of the clip embeddings
        losses = []
        try:
            sampler = PKSampler(
                y.tolist(),
                cfg.embed.classes_per_batch,
                cfg.embed.samples_per_class,
                generator=torch.Generator().manual_seed(0),
            )
        except ValueError:  # too few clips per class to mine anything
            sampler = None
        if sampler is not None:
            for indices in sampler:
                emb = torch.from_numpy(X[indices]).to(self.device)
                anchors, positives, negatives = batch_hard_triplets(
                    emb, indices, y[indices].tolist()
                )
                if anchors.numel() == 0:  # a tail batch without a minable triplet
                    continue
                losses.append(float(self.loss_fn(emb[anchors], emb[positives], emb[negatives])))
        metrics["val_triplet"] = float(np.mean(losses)) if losses else float("nan")
        # the ArcFace loss of the unit-norm CLIP embeddings under the configured margin: a
        # diagnostic of how well the learnable prototypes track the classes, not a selection
        # signal (the best checkpoint follows val_fewshot_acc alone)
        if self.arcface is not None:
            metrics["val_arcface"] = float(
                self.arcface(
                    torch.from_numpy(X).to(self.device),
                    torch.as_tensor(y.tolist(), device=self.device),
                )
            )
        else:
            metrics["val_arcface"] = 0.0
        self.encoder.train(was_training)
        return metrics

    # ----- public API -----------------------------------------------------------------------
    def fit(self) -> dict[str, Any]:
        if not self._setup_done:
            self.setup()
        cfg = self.cfg
        steps_per_epoch = len(self.train_loader)
        epochs = cfg.embed.joint_epochs if self.stage == "joint" else cfg.max_epochs
        if self.stage == "joint":
            max_lr = cfg.embed.max_lr if cfg.embed.max_lr is not None else cfg.lr * cfg.lr_decay
            scheduler_steps = self.sampler.minable_batches()
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=max_lr,
                total_steps=max(1, epochs * scheduler_steps),
                pct_start=cfg.embed.onecycle_pct_start,
                anneal_strategy="cos",
                div_factor=cfg.embed.onecycle_div_factor,
                final_div_factor=cfg.embed.onecycle_final_div_factor,
            )
            self.logger.info(
                "stage 3 (joint): %d epochs x %d minable batches of %d per epoch, "
                "OneCycleLR peak %.2e (start %.2e)",
                epochs,
                scheduler_steps,
                steps_per_epoch,
                max_lr,
                max_lr / cfg.embed.onecycle_div_factor,
            )
        global_step = 0
        epoch = 0
        try:
            while epoch < epochs and not (self.stage == "latent" and self.chain.done):
                epoch += 1
                t_epoch = time.perf_counter()
                train_m = self._train_epoch(epoch, global_step, steps_per_epoch)
                global_step += steps_per_epoch
                val_m = self._validate(epoch)
                epoch_s = time.perf_counter() - t_epoch
                accuracy = val_m["val_fewshot_acc"]
                signal = self.chain.update(accuracy, epoch) if self.stage == "latent" else None
                # a nan accuracy (pathological monitoring) never becomes the best checkpoint
                is_best = math.isfinite(accuracy) and (
                    not math.isfinite(self.best_fewshot) or accuracy > self.best_fewshot
                )
                if is_best:
                    self.best_fewshot = float(val_m["val_fewshot_acc"])
                    self.best_epoch = epoch
                metrics = {
                    "epoch": epoch,
                    "epoch_s": round(epoch_s, 1),
                    **train_m,
                    **val_m,
                }
                if self.stage == "latent":
                    metrics["step"] = self.chain.step
                    metrics["step_epoch"] = self.chain.step_epoch
                    metrics["bad_epochs"] = self.chain.bad
                append_jsonl(self.paths.metrics, metrics)
                log_tensorboard(self._tb, metrics, epoch)
                self.logger.info(
                    "epoch %3d  triplet %.4f arc %.4f pos %.3f neg %.3f active %.2f | "
                    "val fewshot %.3f proto %.3f triplet %.4f arc %.4f | lr %.2e | %.0fs",
                    epoch,
                    train_m["train_triplet"],
                    train_m["train_arcface"],
                    train_m["train_dist_pos"],
                    train_m["train_dist_neg"],
                    train_m["train_frac_active"],
                    val_m["val_fewshot_acc"],
                    val_m["val_proto_acc"],
                    val_m["val_triplet"],
                    val_m["val_arcface"],
                    train_m["lr"],
                    epoch_s,
                )
                if is_best:
                    save_checkpoint(
                        self.paths.best,
                        self.encoder,
                        cfg,
                        epoch,
                        val_m,
                        stage=self.stage,
                        parent=self.parent,
                        git_commit=self.git_commit,
                        backbone=self.parent_backbone,
                    )
                if signal is not None and not self.chain.done:
                    self.logger.info(
                        "LR step %d ended (%s) after %d epochs (best %.4f at epoch %d): "
                        "next LR %.2e",
                        self.chain.history[-1]["step"] + 1,
                        signal,
                        self.chain.history[-1]["epochs"],
                        self.chain.history[-1]["best_val"],
                        self.chain.history[-1]["best_epoch"],
                        self.chain.lr,
                    )
        finally:
            self.close()
        summary_record: dict[str, Any] = {
            "run": self.run_name,
            "stage": self.stage,
            "parent": self.parent,
            "epochs": epoch,
            "best_epoch": self.best_epoch,
            "best_val_fewshot_acc": float(self.best_fewshot),
            "steps": self.chain.record() if self.stage == "latent" else None,
            "final_lr": self.optimizer.param_groups[0]["lr"],
            "git_commit": self.git_commit,
        }
        write_text_atomic(
            self.paths.complete,
            json.dumps(summary_record, default=_json_default, indent=2) + "\n",
        )
        self.logger.info("done: %s", summary_record)
        return summary_record
