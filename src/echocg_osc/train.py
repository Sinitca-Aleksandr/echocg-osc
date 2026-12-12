"""Training loop of regime (a): a VAE over MIMIC-IV-ECHO clips, its losses and batch preparation.

Data comes from the MONAI cache datasets of :mod:`echocg_osc.mimic_echo` (``with_mask=True``).
For train the cache holds whole preprocessed clips and every access draws a fresh random
K-frame window, so one epoch presents one random window per clip. With ``replace_rate > 0``
the train set is a ``SmartCacheDataset`` that swaps part of the cached clips between epochs.
Validation draws ``val_windows_per_clip`` evenly spaced windows per validation clip; nothing
is random there, so it is cached end to end and identical every epoch, with a fixed posterior
sample (``torch.Generator`` seed 0). Validation reports the ELBO at the final beta so that
epochs stay comparable across the KL warm-up; ``best.pt`` holds the epoch with the lowest
validation ELBO.

The losses (masked L1, masked SSIM, KL) are computed in float32 even under bf16 autocast, and
the encoder input, reconstruction target and eroded sector mask are built on the target device
so that no DataLoader worker has to do it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from monai.data import SmartCacheDataset
from torch import nn
from torch.utils.data import DataLoader

from echocg_osc import mimic_echo
from echocg_osc import models as B
from echocg_osc.config import AmpDtype, Config, Scheduler, read_yaml_config
from echocg_osc.models import VAE, count_parameters
from echocg_osc.seeds import derive_seed, loader_generator, seed_everything, worker_init_fn
from echocg_osc.splits import (
    assert_datasets_disjoint,
    assert_manifest_disjoint,
    load_split_manifests,
    write_text_atomic,
)
from echocg_osc.taxonomy import VIEW9
from echocg_osc.transforms import collate_cine_batches

AMP_DTYPES: dict[AmpDtype, torch.dtype | None] = {
    AmpDtype.BFLOAT16: torch.bfloat16,
    AmpDtype.FLOAT16: torch.float16,
    AmpDtype.FLOAT32: None,
}
RECON_EVERY = 10
VAL_GENERATOR_SEED = 0


# ----- run directory -----------------------------------------------------------------------
#: Files and directories of an attempt that a fresh start removes.
RUN_RECORDS: tuple[str, ...] = ("metrics.jsonl", "cache_hash.jsonl", "final_eval.json")


def _run_root(cfg: Config, name: str) -> Path:
    """``output_root / name``; the name must be a plain directory name."""
    candidate = Path(name)
    if not name or candidate.name != name or candidate.drive or candidate.is_absolute():
        raise ValueError(
            f"run name {name!r} must be a plain directory name: no path separators, no drive"
        )
    root = (cfg.runs_root / candidate).resolve()
    if not root.is_relative_to(cfg.runs_root.resolve()):
        raise ValueError(f"run name {name!r} points outside {cfg.runs_root}")
    return root


def _leftovers(root: Path, dirs: Sequence[str]) -> list[Path]:
    """What an earlier attempt left in *root*: its records, its log and its output directories."""
    found = [root / name for name in (*RUN_RECORDS, "train.log") if (root / name).is_file()]
    found += [root / name for name in (*dirs, "embeddings") if (root / name).is_dir()]
    return found


def _holds_run(leftovers: list[Path]) -> bool:
    """Whether the leftovers hold more than a failed setup: records, or a non-empty directory."""
    return any(path.name in RUN_RECORDS for path in leftovers) or any(
        path.is_dir() and any(path.iterdir()) for path in leftovers
    )


class RunLock:
    """Advisory lock on a run directory: one process at a time, never a wipe under a live run.

    Held through an open handle on ``.lock``; the operating system releases it when the
    process ends, so a crashed run leaves no stale lock behind. Two trainers of one process
    may share their run (tests do); a second process is refused.
    """

    _held: dict[str, tuple[Any, int]] = {}  # lock file -> (open handle, trainers of this process)

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.handle: Any = None

    def _key(self) -> str:
        return os.path.normcase(os.path.abspath(self.path))

    def acquire(self) -> None:
        key = self._key()
        handle, count = RunLock._held.get(key, (None, 0))
        if handle is None or handle.closed:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(self.path, "a+b")
            try:
                if sys.platform == "win32":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                handle.close()
                raise RuntimeError(
                    f"{self.path.parent} is in use by another process: two trainers never share "
                    "a run"
                ) from error
            count = 0
        self.handle = handle
        RunLock._held[key] = (handle, count + 1)

    def release(self) -> None:
        if self.handle is None:
            return
        key = self._key()
        handle, count = RunLock._held.get(key, (None, 0))
        if handle is self.handle:
            if count <= 1:
                RunLock._held.pop(key, None)
                handle.close()
            else:
                RunLock._held[key] = (handle, count - 1)
        self.handle = None


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @classmethod
    def create(
        cls,
        cfg: Config,
        name: str,
        *,
        dirs: Sequence[str] = ("checkpoints", "recon"),
        resume: bool = False,
        force: bool = False,
    ) -> Self:
        """Create the run directory; refuse completed runs; never wipe a run on one's own.

        Starting fresh into a directory that holds a *completed* run (a ``COMPLETE`` marker)
        is refused: pick a new name or delete the directory. A directory that holds an
        *interrupted* run (records, checkpoints, samples) is refused as well unless
        ``force=True``: continue it with ``resume=True``, or pass ``force`` to discard it.
        With ``resume=True`` nothing is deleted: the run continues from ``checkpoints/last.pt``.
        A directory that holds no run (a failed setup) is cleaned without a question.
        """
        root = _run_root(cfg, name)
        if (root / "COMPLETE").is_file():
            raise ValueError(
                f"{root} already holds a completed run; pick a new name or delete the directory"
            )
        leftovers = _leftovers(root, dirs) if root.exists() else []
        if leftovers and not resume:
            if _holds_run(leftovers) and not force:
                raise ValueError(
                    f"{root} holds an interrupted run: continue it with --resume, or pass "
                    "--force to discard it"
                )
            for path in leftovers:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
        for directory in dirs:
            (root / directory).mkdir(parents=True, exist_ok=True)
        return cls(root)

    def lock(self) -> RunLock:
        """Take the run's lock; hold it while working in the directory."""
        lock = RunLock(self.root / ".lock")
        lock.acquire()
        return lock

    @property
    def config(self) -> Path:
        return self.root / "config.yaml"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics.jsonl"

    @property
    def final_eval(self) -> Path:
        return self.root / "final_eval.json"

    @property
    def cache_hash(self) -> Path:
        return self.root / "cache_hash.jsonl"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def best(self) -> Path:
        return self.checkpoints / "best.pt"

    @property
    def last(self) -> Path:
        return self.checkpoints / "last.pt"

    @property
    def complete(self) -> Path:
        """Written after the final epoch: marks the run as complete (see :meth:`create`)."""
        return self.root / "COMPLETE"

    @property
    def recon(self) -> Path:
        return self.root / "recon"

    @property
    def samples(self) -> Path:
        """Sample grids of the GAN runs (``samples/``)."""
        return self.root / "samples"

    @property
    def final(self) -> Path:
        return self.checkpoints / "final.pt"

    @property
    def env(self) -> Path:
        return self.root / "env.txt"

    @property
    def log(self) -> Path:
        return self.root / "train.log"


#: Configuration leaves that decide how a run is executed, not what it computes: a finished
#: run stays the same run when they differ.
EXECUTION_FIELDS: frozenset[str] = frozenset(
    {
        "num_workers",
        "num_init_workers",
        "num_replace_workers",
        "runtime_cache",
        "output_root",
        "gan.timing_workers",
    }
)

#: Optimiser settings: ``--resume`` may change them on purpose (a warm restart), with a warning.
OPTIMISER_FIELDS: frozenset[str] = frozenset(
    {
        "lr",
        "weight_decay",
        "grad_clip",
        "gan.lr_generator",
        "gan.lr_discriminator",
        "gan.adam_betas",
    }
)


def _flatten(mapping: dict, prefix: str = "") -> dict:
    flat: dict = {}
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{path}."))
        else:
            flat[path] = value
    return flat


def _same_leaf(was: object, now: object) -> bool:
    if isinstance(was, float) and isinstance(now, float):
        return math.isclose(was, now, rel_tol=1e-9, abs_tol=1e-12)
    return was == now


def config_differences(
    stored: dict, current: dict, ignore: frozenset[str] = frozenset()
) -> list[str]:
    """``key: stored -> current`` for every leaf that differs between two dumped configurations.

    Nested sections give dotted leaves (``gan.steps_fade``). *ignore* names leaves that are
    left out of the comparison.
    """
    was, now = _flatten(stored), _flatten(current)
    differences: list[str] = []
    for key in sorted(was.keys() | now.keys()):
        if key in ignore:
            continue
        if key not in was or key not in now or not _same_leaf(was[key], now[key]):
            differences.append(
                f"{key}: {was.get(key, '<absent>')!r} -> {now.get(key, '<absent>')!r}"
            )
    return differences


def completed_run(cfg: Config, name: str) -> dict[str, Any] | None:
    """The summary of a finished run called *name* when it was trained with *cfg*.

    ``None`` when no completed run exists. A completed run of another configuration is an
    error, never a skip: the leaf-by-leaf comparison (execution fields apart) catches a
    request that differs in sampling, schedule, objective or data.
    """
    root = _run_root(cfg, name)
    if not (root / "COMPLETE").is_file():
        return None
    stored_path = root / "config.yaml"
    stored = read_yaml_config(stored_path) if stored_path.is_file() else {}
    differences = config_differences(stored, cfg.model_dump(mode="json"), EXECUTION_FIELDS)
    if differences:
        shown = "; ".join(differences[:6])
        more = "" if len(differences) <= 6 else f"; ... and {len(differences) - 6} more"
        raise ValueError(
            f"{root} is already trained with another configuration ({shown}{more}). Rename "
            "the directory to train again, or repeat the original overrides"
        )
    return json.loads((root / "COMPLETE").read_text(encoding="utf-8"))


def configure_logging(logger: logging.Logger, log_path: Path | str) -> list[logging.Handler]:
    """Log *logger* to *log_path* and to stdout; returns the handlers to release afterwards."""
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    console = logging.StreamHandler(sys.stdout)
    for handler in (file_handler, console):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return [file_handler, console]


def release_handlers(logger: logging.Logger, handlers: list[logging.Handler]) -> None:
    """Detach and close handlers obtained from :func:`configure_logging` (frees the log file)."""
    for handler in handlers:
        logger.removeHandler(handler)
        handler.close()


def resolve_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def git_commit() -> str | None:
    """``HEAD`` of the repository, with ``+dirty`` when tracked files differ from it.

    A run started from a modified tree must not claim the commit it is not.
    """
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{head}+dirty" if status.returncode == 0 and status.stdout.strip() else head


def environment_info(device: torch.device) -> dict[str, Any]:
    import monai
    import pydicom
    import timm

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "monai": monai.__version__,
        "timm": timm.__version__,
        "pydicom": pydicom.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["capability"] = ".".join(str(c) for c in torch.cuda.get_device_capability(device))
        info["bf16_supported"] = torch.cuda.is_bf16_supported()
    return info


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)}")


# ----- optimisation ------------------------------------------------------------------------
def lr_scale(
    step: int, warmup_steps: int, total_steps: int, shape: Scheduler = Scheduler.COSINE
) -> float:
    """Linear warm-up to 1 over ``warmup_steps``, then *shape* from 1 to 0 at ``total_steps``:
    cosine, linear, or constant 1 (``total_steps`` is then unused)."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    if shape == Scheduler.CONSTANT:
        return 1.0
    if shape == Scheduler.LINEAR:
        return 1.0 - progress
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def make_optimizer(model: VAE, cfg: Config) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def make_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Config, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = int(round(cfg.warmup_epochs * total_steps / cfg.max_epochs))
    shape = Scheduler(cfg.scheduler)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: lr_scale(step, warmup_steps, total_steps, shape)
    )


def autocast_context(device: torch.device, cfg: Config):
    dtype = AMP_DTYPES[cfg.amp_dtype]
    enabled = cfg.amp and dtype is not None and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=dtype or torch.float32, enabled=enabled)


# ----- helpers -----------------------------------------------------------------------------
def select_recon_clips(entries: Sequence[dict], classes: Sequence[str] = VIEW9) -> list[int]:
    """Indices in *entries* of one clip per class: the highest-confidence clip of each class."""
    chosen: dict[str, tuple[float, int]] = {}
    for i, entry in enumerate(entries):
        view = entry.get("view")
        if view is None or view not in classes:
            continue
        confidence = float(entry.get("confidence", 0.0))
        if view not in chosen or confidence > chosen[view][0]:
            chosen[view] = (confidence, i)
    return [chosen[view][1] for view in classes if view in chosen]


def prototype_accuracy(embeddings: np.ndarray, labels: list[str]) -> tuple[float, dict[str, int]]:
    """Nearest-centre assignment accuracy (centres = class means of the same set; diagnostic)."""
    classes = np.unique(labels)
    if len(classes) < 2:
        return float("nan"), {str(c): int(np.sum(labels == c)) for c in classes}
    centres = np.stack([embeddings[labels == c].mean(axis=0) for c in classes])
    dists = ((embeddings[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
    pred = classes[dists.argmin(axis=1)]
    return float((pred == labels).mean()), {str(c): int(np.sum(labels == c)) for c in classes}


def cache_hash(ids: Sequence[str]) -> str:
    return hashlib.sha1("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def plot_reconstructions(
    path: Path,
    target: torch.Tensor,
    recon: torch.Tensor,
    mask: torch.Tensor,
    titles: list[str],
) -> None:
    """Grid: input | reconstruction | masked |error| | input with mask contour.

    One column per window. The error row is zeroed outside the sector mask: only the masked
    region enters the loss, so the rendered error is exactly what the training objective scores.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_windows = len(titles)
    k = target.shape[0] // n_windows
    mid = k // 2
    inp = target.view(n_windows, k, *target.shape[-2:])[:, mid].detach().float().cpu().numpy()
    rec = recon.view(n_windows, k, *recon.shape[-2:])[:, mid].detach().float().cpu().numpy()
    msk = mask.detach().float().cpu().numpy()
    err = np.abs(inp - rec) * msk
    fig, axes = plt.subplots(4, n_windows, figsize=(2.0 * n_windows, 8.4), squeeze=False)
    for j in range(n_windows):
        for i, img in enumerate((inp[j], rec[j])):
            axes[i, j].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        axes[2, j].imshow(err[j], cmap="inferno", vmin=0.0, vmax=max(0.05, float(err.max())))
        axes[3, j].imshow(inp[j], cmap="gray", vmin=0.0, vmax=1.0)
        axes[3, j].contour(msk[j], levels=[0.5], colors="lime", linewidths=0.8)
        axes[0, j].set_title(titles[j], fontsize=8)
        for i in range(4):
            axes[i, j].axis("off")
    for i, label in enumerate(("input", "reconstruction", "|error| in mask", "sector mask")):
        axes[i, 0].set_ylabel(label, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_payload(path: Path | str, payload: dict[str, Any]) -> None:
    """Write a checkpoint atomically: ``<name>.tmp`` next to *path*, then ``os.replace``.

    A reader never sees a half-written file, and an interrupted write leaves the previous
    checkpoint in place (only the ``.tmp`` file is stale).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    path: Path,
    model: VAE,
    cfg: Config,
    epoch: int,
    val_metrics: dict[str, Any],
    *,
    git_commit: str | None = None,
) -> None:
    """Write a checkpoint atomically.

    *git_commit* is the hash the trainer captured when the run started; without it the hash
    of the moment is written, which misnames a run that outlived a commit.
    """
    payload = {
        "backbone": cfg.backbone,
        "latent_dim": cfg.latent_dim,
        "decoder": cfg.decoder,
        "feature_dim": model.encoder.in_features,
        "encoder": model.encoder.state_dict(),
        "decoder_state": model.decoder.state_dict(),
        "epoch": int(epoch),
        "seed": cfg.seed,
        "val_metrics": val_metrics,
        "git_commit": git_commit if git_commit is not None else current_git_commit(),
        "config": cfg.model_dump(mode="json"),
    }
    save_payload(path, payload)


def current_git_commit() -> str | None:
    """:func:`git_commit` under a second name.

    Inside :func:`save_checkpoint` the argument ``git_commit`` shadows the function.
    """
    return git_commit()


def load_checkpoint(path: Path | str, map_location="cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=True)


# ----- trainer -----------------------------------------------------------------------------
class Trainer:
    def __init__(
        self,
        cfg: Config,
        run_name: str,
        *,
        data_root: Path | str,
        split_dir: Path | str | None = None,
        device: torch.device | str | None = None,
        model: VAE | None = None,
        train_dataset=None,
        val_dataset=None,
        force: bool = False,
    ) -> None:
        if cfg.num_workers > 0 and sys.platform == "win32":
            raise ValueError(
                "num_workers must be 0 on Windows: spawned workers would copy the cache"
            )
        self.cfg = cfg
        self.run_name = run_name
        self.device = resolve_device() if device is None else torch.device(device)
        self.paths = RunPaths.create(cfg, run_name, force=force)
        self._lock = self.paths.lock()
        self.git_commit: str | None = None
        self.logger = logging.getLogger(f"echocg_osc.train.{run_name}")
        self.data_root = Path(data_root)
        self.split_dir = Path(split_dir) if split_dir is not None else cfg.split_dir
        self.manifest = load_split_manifests(self.split_dir)
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.raw_train = None
        self.raw_val = None
        self.train_loader = None
        self.val_loader = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.mean = self.std = None
        self.recon_indices: list[int] = []
        self.val_embeddings: np.ndarray | None = None
        self.val_labels: list[str | None] | None = None
        self.best_elbo = math.inf
        self.best_epoch = 0
        self._handlers: list[logging.Handler] = []
        self._setup_done = False
        self._last_cache_record: dict[str, Any] = {}

    @property
    def cache_base(self):
        """The MONAI cache dataset holding the train cache."""
        return self.train_dataset

    # ----- setup ---------------------------------------------------------------------------
    def _configure_logging(self) -> None:
        self._handlers = configure_logging(self.logger, self.paths.log)

    def close(self) -> None:
        release_handlers(self.logger, self._handlers)
        self._handlers = []
        self._lock.release()

    def _build_train_dataset(self):
        cfg = self.cfg
        self.logger.info("train: %d clips per epoch", len(self.raw_train))
        return mimic_echo.build_dataset(
            self.data_root,
            self.split_dir,
            split="train",
            frames_per_clip=cfg.k,
            image_size=cfg.size,
            seed=derive_seed(cfg.seed, "train-chain"),
            cache_rate=cfg.cache_rate,
            with_mask=True,
            augment=False,
            cache_num=cfg.cache_num,
            replace_rate=cfg.replace_rate,
            num_workers=cfg.num_init_workers,
            num_replace_workers=cfg.num_replace_workers,
            prob_threshold=cfg.prob_threshold,
            sector=cfg.sector,
            raw=self.raw_train,
            runtime_cache=bool(cfg.runtime_cache) and cfg.cache_rate > 0,
            scale_on_device=True,  # uint8 windows, scaled in prepare_batch_on_device
        )

    def _build_val_dataset(self):
        cfg = self.cfg
        return mimic_echo.build_dataset(
            self.data_root,
            self.split_dir,
            split="val",
            frames_per_clip=cfg.k,
            image_size=cfg.size,
            seed=derive_seed(cfg.seed, "val-chain"),
            with_mask=True,
            windows_per_clip=cfg.val_windows_per_clip,
            cache_rate=cfg.cache_rate,
            num_workers=cfg.num_init_workers,
            prob_threshold=cfg.prob_threshold,
            sector=cfg.sector,
            raw=self.raw_val,
            runtime_cache=bool(cfg.runtime_cache) and cfg.cache_rate > 0,
        )

    def setup(self) -> None:
        seed_everything(self.cfg.seed)
        self._configure_logging()
        cfg = self.cfg
        self.paths.config.write_text(cfg.to_yaml(), encoding="utf-8")
        self.git_commit = git_commit()  # the code that runs: fixed here, not at the end
        env = environment_info(self.device)
        env["git_commit"] = self.git_commit
        self.paths.env.write_text(
            "\n".join(f"{k}: {v}" for k, v in env.items()) + "\n", encoding="utf-8"
        )
        self.logger.info("run %s -> %s", self.run_name, self.paths.root)
        self.logger.info("environment %s", env)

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
        assert_datasets_disjoint(self.raw_train.datalist, self.raw_val.datalist)
        for name, raw in (("train", self.raw_train), ("val", self.raw_val)):
            self.logger.info(
                "%s: %d clips (%d annotated, %d label-free; %d skipped: DICOM missing)",
                name,
                len(raw),
                len(raw) - raw.n_unlabelled,
                raw.n_unlabelled,
                raw.skipped_missing,
            )

        if self.model is None:
            self.model = VAE(cfg.backbone, cfg.latent_dim, cfg.decoder, cfg.pretrained, cfg.size)
        self.model.to(self.device)
        self.mean, self.std = B.backbone_stats(self.model.encoder.backbone)
        self.logger.info(
            "model backbone=%s F=%d latent=%d decoder=%s encoder params=%.2fM decoder params=%.3fM",
            cfg.backbone,
            self.model.encoder.in_features,
            cfg.latent_dim,
            cfg.decoder,
            count_parameters(self.model.encoder) / 1e6,
            count_parameters(self.model.decoder) / 1e6,
        )
        self.optimizer = make_optimizer(self.model, cfg)
        if cfg.amp and cfg.amp_dtype == AmpDtype.FLOAT16 and self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda")

        if self.train_dataset is None:
            self.train_dataset = self._build_train_dataset()
        if self.val_dataset is None:
            self.val_dataset = self._build_val_dataset()
        pin = self.device.type == "cuda"
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=cfg.num_workers,
            collate_fn=collate_cine_batches,
            worker_init_fn=worker_init_fn,
            generator=loader_generator(derive_seed(cfg.seed, "loader")),
            pin_memory=pin,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_cine_batches,
            pin_memory=pin,
        )
        self.scheduler = make_scheduler(
            self.optimizer, cfg, total_steps=cfg.max_epochs * len(self.train_loader)
        )
        self.recon_indices = select_recon_clips(self.raw_val.datalist, self.raw_val.classes)
        sources = Counter(
            str(it.get("mask_source"))
            for it in getattr(self.cache_base, "_cache", [])
            if isinstance(it, dict)
        )
        env["mask_source_train"] = dict(sources)
        self.paths.env.write_text(
            "\n".join(f"{k}: {v}" for k, v in env.items()) + "\n", encoding="utf-8"
        )
        self.logger.info(
            "%s: %d clips; mask_source %s; steps per epoch %d; validation windows %d; "
            "recon clips %d",
            "cached train clips" if getattr(self.cache_base, "_cache", None) else "train clips",
            len(self.cache_base),
            dict(sources),
            len(self.train_loader),
            len(self.raw_val) * cfg.val_windows_per_clip,
            len(self.recon_indices),
        )
        self._setup_done = True

    # ----- epochs ---------------------------------------------------------------------------
    def _run_model(
        self, prepared: PreparedBatch, generator: torch.Generator
    ) -> dict[str, torch.Tensor]:
        with autocast_context(self.device, self.cfg):
            return self.model(prepared.x, generator=generator)

    def _train_epoch(self, epoch: int) -> dict[str, Any]:
        cfg, model = self.cfg, self.model
        model.train()
        steps = len(self.train_loader)
        # loss terms accumulate on the device: float() per step would sync the GPU every step
        sums: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros((), device=self.device))
        beta_sum = 0.0
        mask_empty_any: torch.Tensor | None = None
        n_frames = n_windows = 0
        data_s = gpu_s = 0.0
        amp = autocast_context(self.device, cfg)
        it = iter(self.train_loader)
        for step in range(steps):
            t0 = time.perf_counter()
            batch = next(it)
            prepared = prepare_batch_on_device(
                batch, self.mean, self.std, self.device, cfg.ssim_window, cfg.k
            )
            t1 = time.perf_counter()
            data_s += t1 - t0
            beta_t = beta_at((epoch - 1) + step / steps, cfg.beta, cfg.kl_warmup_epochs)
            with amp:
                out = model(prepared.x)
            breakdown, total = vae_loss(
                out["recon"],
                prepared.target,
                prepared.mask_frames,
                prepared.mask_eroded_frames,
                out["mu"],
                out["logvar"],
                beta=beta_t,
                eta=cfg.eta,
                ssim_window=cfg.ssim_window,
            )
            self.optimizer.zero_grad(set_to_none=True)
            params = [p for p in model.parameters() if p.requires_grad]
            if self.scaler is not None:
                self.scaler.scale(total).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                total.backward()
                nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                self.optimizer.step()
            self.scheduler.step()
            gpu_s += time.perf_counter() - t1
            nf = int(prepared.target.shape[0])
            n_frames += nf
            n_windows += prepared.n_windows
            for key in ("l1", "ssim", "kl", "rec", "total"):
                sums[key] += getattr(breakdown, key) * nf
            beta_sum += beta_t
            flag = breakdown.mask_empty
            mask_empty_any = flag if mask_empty_any is None else mask_empty_any | flag
        epoch_s = data_s + gpu_s
        metrics = {
            f"train_{k}": float(sums[k]) / max(1, n_frames)
            for k in ("l1", "ssim", "kl", "rec", "total")
        }
        metrics["train_beta_mean"] = beta_sum / max(1, steps)
        if mask_empty_any is not None and bool(mask_empty_any):
            logger.warning("empty sector mask in some train batches: reconstruction terms set to 0")
        metrics["train_windows"] = n_windows
        metrics["train_data_s"] = round(data_s, 2)
        metrics["train_gpu_s"] = round(gpu_s, 2)
        metrics["train_data_wait_frac"] = round(data_s / epoch_s, 4) if epoch_s > 0 else 0.0
        metrics["lr"] = self.optimizer.param_groups[0]["lr"]
        return metrics

    @torch.no_grad()
    def _validate(self) -> dict[str, Any]:
        cfg, model = self.cfg, self.model
        model.eval()
        generator = torch.Generator(device=self.device).manual_seed(VAL_GENERATOR_SEED)
        sums: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros((), device=self.device))
        mask_empty_any: torch.Tensor | None = None
        n_frames = 0
        mus, logvars, labels = [], [], []
        views = [
            entry["view"] if entry["label"] is not None else None for entry in self.raw_val.datalist
        ]
        offset = 0
        for batch in self.val_loader:
            prepared = prepare_batch_on_device(
                batch, self.mean, self.std, self.device, cfg.ssim_window, cfg.k
            )
            out = self._run_model(prepared, generator)
            breakdown, _ = vae_loss(
                out["recon"],
                prepared.target,
                prepared.mask_frames,
                prepared.mask_eroded_frames,
                out["mu"],
                out["logvar"],
                beta=cfg.beta,
                eta=cfg.eta,
                ssim_window=cfg.ssim_window,
            )
            nf = int(prepared.target.shape[0])
            n_frames += nf
            for key in ("l1", "ssim", "kl", "rec", "total"):
                sums[key] += getattr(breakdown, key) * nf
            flag = breakdown.mask_empty
            mask_empty_any = flag if mask_empty_any is None else mask_empty_any | flag
            mus.append(out["mu"].detach().float().cpu())
            logvars.append(out["logvar"].detach().float().cpu())
            per_clip = prepared.n_windows // max(1, prepared.n_clips)
            labels.extend(
                views[i] for i in range(offset, offset + prepared.n_clips) for _ in range(per_clip)
            )
            offset += prepared.n_clips
        mu = torch.cat(mus)
        logvar = torch.cat(logvars)
        metrics = {
            f"val_{k}": float(sums[k]) / max(1, n_frames)
            for k in ("l1", "ssim", "kl", "rec", "total")
        }
        if mask_empty_any is not None and bool(mask_empty_any):
            logger.warning(
                "empty sector mask in some validation batches: reconstruction terms set to 0"
            )
        # Comparable across the KL warm-up: reconstruction plus KL at the final beta.
        metrics["val_elbo"] = metrics["val_rec"] + cfg.beta * metrics["val_kl"]
        metrics["val_frames"] = n_frames
        metrics["val_active_dims"] = active_dimensions(mu, logvar)
        emb = mu.view(-1, cfg.k, cfg.latent_dim).mean(dim=1).numpy()
        if len(labels) == len(emb):
            named = [(e, lbl) for e, lbl in zip(emb, labels, strict=True) if lbl is not None]
            if len(named) > 1 and len({lbl for _, lbl in named}) > 1:
                acc, counts = prototype_accuracy(
                    np.stack([e for e, _ in named]),
                    np.asarray([lbl for _, lbl in named]),
                )
                metrics["val_proto_acc"] = acc
                metrics["val_proto_counts"] = counts
        self.val_embeddings = emb.astype(np.float32)
        self.val_labels = labels if len(labels) == len(emb) else None
        return metrics

    def _cache_ids(self) -> list[str]:
        """DICOM paths of the clips currently held by the train cache."""
        return [
            str(it.get("image_meta_dict", {}).get("filename_or_obj", ""))
            for it in getattr(self.cache_base, "_cache", [])
            if isinstance(it, dict)
        ]

    def _full_val_eval(self) -> dict[str, Any]:
        """Evaluate once over the FULL validation split, ignoring ``max_val_clips``.

        Training-time validation can be capped for speed (``max_val_clips``); this pass
        recomputes the same metrics on every validation clip (one decode per clip, no cache).
        The training-time datasets are restored afterwards, so callers keep their state.
        """
        cfg = self.cfg
        full_raw = mimic_echo.MimicEchoDataset(
            self.data_root,
            self.split_dir,
            split="val",
            prob_threshold=cfg.prob_threshold,
            label_space=cfg.label_space,
            refresh_index=cfg.refresh_index,
        )
        full_dataset = mimic_echo.build_dataset(
            self.data_root,
            self.split_dir,
            split="val",
            frames_per_clip=cfg.k,
            image_size=cfg.size,
            seed=derive_seed(cfg.seed, "val-chain"),
            with_mask=True,
            windows_per_clip=cfg.val_windows_per_clip,
            cache_rate=0.0,
            prob_threshold=cfg.prob_threshold,
            sector=cfg.sector,
            raw=full_raw,
        )
        full_loader = DataLoader(
            full_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_cine_batches,
            pin_memory=self.device.type == "cuda",
        )
        keep = (
            self.raw_val,
            self.val_dataset,
            self.val_loader,
            self.val_labels,
            self.val_embeddings,
        )
        self.raw_val, self.val_dataset, self.val_loader = full_raw, full_dataset, full_loader
        self.val_labels, self.val_embeddings = None, None
        try:
            self.logger.info(
                "final evaluation over the full validation split: %d clips, %d windows",
                len(full_raw),
                len(full_raw) * cfg.val_windows_per_clip,
            )
            metrics = self._validate()
        finally:
            (
                self.raw_val,
                self.val_dataset,
                self.val_loader,
                self.val_labels,
                self.val_embeddings,
            ) = keep
        floats = {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)}
        self.logger.info("final full evaluation: %s", floats)
        return metrics

    def _cache_record(self, epoch: int, previous: set[str] | None, wait_s: float) -> set[str]:
        ids = self._cache_ids()
        current = set(ids)
        record = {
            "epoch": epoch,
            "n_items": len(ids),
            "hash": cache_hash(ids),
            "n_new": None if previous is None else len(current - previous),
            "update_wait_s": round(wait_s, 3),
        }
        append_jsonl(self.paths.cache_hash, record)
        self._last_cache_record = record
        return current

    # ----- public API -----------------------------------------------------------------------
    def fit(self) -> dict[str, Any]:
        if not self._setup_done:
            self.setup()
        cfg = self.cfg
        smart = isinstance(self.cache_base, SmartCacheDataset)
        if smart:
            self.cache_base.start()
        previous: set[str] | None = None
        wait_s = 0.0
        final_metrics = None
        try:
            for epoch in range(1, cfg.max_epochs + 1):
                t_epoch = time.perf_counter()
                previous = self._cache_record(epoch, previous, wait_s)
                train_m = self._train_epoch(epoch)
                val_m = self._validate()
                epoch_s = time.perf_counter() - t_epoch
                is_best = val_m["val_elbo"] < self.best_elbo
                if is_best:
                    self.best_elbo = float(val_m["val_elbo"])
                    self.best_epoch = epoch
                metrics = {
                    "epoch": epoch,
                    "epoch_s": round(epoch_s, 1),
                    "cache": self._last_cache_record,
                    **train_m,
                    **val_m,
                }
                append_jsonl(self.paths.metrics, metrics)
                self.logger.info(
                    "epoch %3d/%d  train l1 %.4f ssim %.4f kl %.3f total %.4f | "
                    "val l1 %.4f ssim %.4f kl %.3f elbo %.4f active %d | "
                    "lr %.2e | data wait %.0f%% | %.0fs",
                    epoch,
                    cfg.max_epochs,
                    train_m["train_l1"],
                    train_m["train_ssim"],
                    train_m["train_kl"],
                    train_m["train_total"],
                    val_m["val_l1"],
                    val_m["val_ssim"],
                    val_m["val_kl"],
                    val_m["val_elbo"],
                    val_m["val_active_dims"],
                    train_m["lr"],
                    100 * train_m["train_data_wait_frac"],
                    epoch_s,
                )
                if is_best:
                    save_checkpoint(
                        self.paths.best, self.model, cfg, epoch, val_m, git_commit=self.git_commit
                    )
                    self._render_reconstructions(f"best_epoch{epoch:03d}")
                if epoch % RECON_EVERY == 0:
                    self._render_reconstructions(f"epoch{epoch:03d}")
                if smart and epoch < cfg.max_epochs:
                    t0 = time.perf_counter()
                    self.cache_base.update_cache()
                    wait_s = time.perf_counter() - t0
                    if wait_s > 1.0:
                        self.logger.info("cache update waited %.1fs for replacements", wait_s)
            if cfg.final_full_eval:
                final_metrics = self._full_val_eval()
                write_text_atomic(
                    self.paths.final_eval,
                    json.dumps(final_metrics, default=_json_default, indent=2) + "\n",
                )
        finally:
            if smart:
                self.cache_base.shutdown()
            self.close()
        write_text_atomic(
            self.paths.complete,
            json.dumps(
                {
                    "run": self.run_name,
                    "epochs": cfg.max_epochs,
                    "best_epoch": self.best_epoch,
                    "best_val_elbo": float(self.best_elbo),
                    "final_full_val_elbo": (
                        float(final_metrics["val_elbo"]) if final_metrics is not None else None
                    ),
                    "git_commit": self.git_commit,
                },
                indent=2,
            )
            + "\n",
        )
        summary = {
            "run": self.run_name,
            "root": str(self.paths.root),
            "best_epoch": self.best_epoch,
            "best_val_elbo": float(self.best_elbo),
            "last_epoch": cfg.max_epochs,
            "final_full_val_elbo": (
                float(final_metrics["val_elbo"]) if final_metrics is not None else None
            ),
        }
        self.logger.info("done: %s", summary)
        return summary

    @torch.no_grad()
    def _render_reconstructions(self, tag: str) -> None:
        if not self.recon_indices:
            return
        model, cfg = self.model, self.cfg
        was_training = model.training
        model.eval()
        items = [self.val_dataset[i] for i in self.recon_indices]
        batch = {
            "image": torch.stack([it["image"][: cfg.k] for it in items]),
            "mask": torch.stack([it["mask"] for it in items]),
        }
        prepared = prepare_batch_on_device(
            batch, self.mean, self.std, self.device, cfg.ssim_window, cfg.k
        )
        out = self._run_model(prepared, torch.Generator(device=self.device).manual_seed(0))
        recon_entries = [self.raw_val.datalist[i] for i in self.recon_indices]
        titles = [f"{e.get('view') or ''}\n{Path(e['image']).stem}" for e in recon_entries]
        plot_reconstructions(
            self.paths.recon / f"{tag}.png",
            prepared.target.float(),
            out["recon"].float(),
            prepared.mask,
            titles,
        )
        model.train(was_training)


# ----- VAE losses (all computed in float32, even under autocast) -------------------------------
logger = logging.getLogger(__name__)

SSIM_C1 = 0.01**2
SSIM_C2 = 0.03**2
SSIM_SIGMA = 1.5
ACTIVE_DIM_NATS = 0.01


def no_autocast(device_type: str):
    """Context disabling autocast on *device_type* (losses are computed in fp32)."""
    return torch.autocast(device_type=device_type, enabled=False)


def gaussian_kernel(window: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window, dtype=torch.float64, device=device) - window // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).to(torch.float32)[None, None]


def _as_4d(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 3:
        return t[:, None]
    if t.dim() == 4:
        return t
    raise ValueError(f"expected [N, H, W] or [N, 1, H, W], got {tuple(t.shape)}")


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum()
    if denom == 0:
        return values.sum() * 0.0
    return (values * mask).sum() / denom


def masked_l1(x: torch.Tensor, xhat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``sum(mask * |x - xhat|) / sum(mask)``; 0 when the mask is empty."""
    x, xhat = _as_4d(x).float(), _as_4d(xhat).float()
    return _masked_mean((x - xhat).abs(), _as_4d(mask).float())


def ssim_map(
    x: torch.Tensor, xhat: torch.Tensor, window: int = 11, sigma: float = SSIM_SIGMA
) -> torch.Tensor:
    """Per-pixel SSIM between ``[N,1,H,W]`` (or ``[N,H,W]``) images in [0, 1]; same shape."""
    x, xhat = _as_4d(x).float(), _as_4d(xhat).float()
    kernel = gaussian_kernel(window, sigma, x.device)
    pad = window // 2

    def blur(t: torch.Tensor) -> torch.Tensor:
        return F.conv2d(t, kernel, padding=pad)

    mu_x, mu_y = blur(x), blur(xhat)
    var_x = blur(x * x) - mu_x * mu_x
    var_y = blur(xhat * xhat) - mu_y * mu_y
    cov = blur(x * xhat) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * cov + SSIM_C2)
    den = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) * (var_x + var_y + SSIM_C2)
    return num / den.clamp_min(1e-8)


def masked_ssim(
    x: torch.Tensor,
    xhat: torch.Tensor,
    mask_eroded: torch.Tensor,
    window: int = 11,
    sigma: float = SSIM_SIGMA,
) -> torch.Tensor:
    """``1 - mean SSIM`` over the eroded mask; 0 when the mask is empty."""
    with no_autocast(x.device.type):
        smap = ssim_map(x, xhat, window, sigma)
    return 1.0 - _masked_mean(smap, _as_4d(mask_eroded).float())


def kl_per_dimension(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q || N(0, I)) per latent dimension, averaged over the batch: ``[D]``."""
    mu, logvar = mu.float(), logvar.float()
    return 0.5 * (mu * mu + torch.exp(logvar) - 1.0 - logvar).mean(dim=0)


def kl_gaussian(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL summed over the latent dimensions and averaged over the batch (nats per sample)."""
    return kl_per_dimension(mu, logvar).sum()


def active_dimensions(
    mu: torch.Tensor, logvar: torch.Tensor, threshold: float = ACTIVE_DIM_NATS
) -> int:
    """Number of latent dimensions carrying more than *threshold* nats (collapse diagnostic)."""
    return int((kl_per_dimension(mu, logvar) > threshold).sum())


def beta_at(epoch_frac: float, beta: float, warmup_epochs: float) -> float:
    """Linear warm-up: 0 at the start, ``beta`` once ``epoch_frac >= warmup_epochs``."""
    if warmup_epochs <= 0:
        return float(beta)
    return float(beta) * min(1.0, max(0.0, epoch_frac / warmup_epochs))


@dataclass
class LossBreakdown:
    """Per-term losses of one batch as detached fp32 0-dim tensors (``total`` stays graphed).

    The terms stay on their device: converting them to Python floats would synchronise the
    GPU on every training step, so the epoch loops accumulate the tensors and convert once
    per epoch (:meth:`Trainer._train_epoch`, :meth:`Trainer._validate`).
    """

    l1: torch.Tensor
    ssim: torch.Tensor
    kl: torch.Tensor
    rec: torch.Tensor
    total: torch.Tensor
    beta: float
    mask_empty: torch.Tensor

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "l1": float(self.l1),
            "ssim": float(self.ssim),
            "kl": float(self.kl),
            "rec": float(self.rec),
            "total": float(self.total),
            "beta": self.beta,
            "mask_empty": bool(self.mask_empty),
        }


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mask_eroded: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    beta: float,
    eta: float = 1.0,
    ssim_window: int = 11,
    sigma: float = SSIM_SIGMA,
) -> tuple[LossBreakdown, torch.Tensor]:
    """Return the breakdown and the differentiable total ``l1 + eta * ssim + beta * kl`` (fp32)."""
    if not math.isfinite(beta):
        raise ValueError(f"beta must be finite, got {beta}")
    with no_autocast(recon.device.type):
        mask4 = _as_4d(mask)
        mask_empty = (mask4.sum() == 0).all()
        l1 = masked_l1(target, recon, mask4)
        ssim = masked_ssim(target, recon, mask_eroded, ssim_window, sigma)
        # zero the reconstruction terms on-device for an empty mask (``_masked_mean`` already
        # returns 0); the warning is raised once per epoch by the training/validation loops
        l1 = torch.where(mask_empty, l1.detach() * 0.0, l1)
        ssim = torch.where(mask_empty, ssim * 0.0, ssim)
        kl = kl_gaussian(mu, logvar)
        rec = l1 + eta * ssim
        total = rec + beta * kl
    breakdown = LossBreakdown(
        l1.detach(),
        ssim.detach(),
        kl.detach(),
        rec.detach(),
        total.detach(),
        float(beta),
        mask_empty,
    )
    return breakdown, total


# ----- model-side batch preparation on the target device ---------------------------------------
def erode_mask(mask: torch.Tensor, window: int) -> torch.Tensor:
    """Erode a bool ``[N, H, W]`` mask by the radius of an odd *window* (max-pool of complement)."""
    if window % 2 == 0 or window < 3:
        raise ValueError("window must be odd and at least 3")
    outside = (~mask).float().unsqueeze(1)
    pooled = F.max_pool2d(outside, kernel_size=window, stride=1, padding=window // 2).squeeze(1)
    return pooled < 0.5


@dataclass
class PreparedBatch:
    """One batch on the target device, ready for the model."""

    x: torch.Tensor  # float32 [N*K, 3, S, S], normalised encoder input
    target: torch.Tensor  # float32 [N*K, 1, S, S] in [0, 1]
    mask: torch.Tensor  # bool [N, S, S], one per window
    mask_eroded: torch.Tensor  # bool [N, S, S]
    k: int = 1  # frames per window
    labels: list[int | None] = field(default_factory=list)  # one per window
    n_clips: int = 0

    @property
    def n_windows(self) -> int:
        return int(self.mask.shape[0])

    @property
    def mask_frames(self) -> torch.Tensor:
        """``[N*K, S, S]``: every window's mask repeated for its K frames (matches ``target``)."""
        return self.mask.repeat_interleave(self.k, dim=0)

    @property
    def mask_eroded_frames(self) -> torch.Tensor:
        return self.mask_eroded.repeat_interleave(self.k, dim=0)


def prepare_batch_on_device(
    batch: dict,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    ssim_window: int,
    k: int,
) -> PreparedBatch:
    """Dataset batch -> encoder input, target, sector mask and its erosion.

    ``batch["image"]`` is ``[B, m*k, S, S]`` (*m* windows of *k* consecutive frames per clip);
    it becomes ``[B*m*k, 3, S, S]`` input (frames replicated to three channels and normalised
    with the backbone's ImageNet mean and standard deviation) and the ``[B*m*k, 1, S, S]``
    target. The per-clip mask is shared by the clip's windows.

    A uint8 batch (the train chain built with ``scale_on_device``) is scaled here:
    ``(x - 0) / 255 * 1 + 0``, the float32 value of ``ScaleIntensityRanged``.
    """
    frames = batch["image"].to(device, non_blocking=True)
    if frames.dtype == torch.uint8:
        frames = frames.to(torch.float32) / 255.0
    mask = batch["mask"].to(device, non_blocking=True).bool()
    b, t, size, _ = frames.shape
    if t % k:
        raise ValueError(f"expected a multiple of k={k} frames per clip, got {t}")
    m = t // k
    windows = frames.reshape(b * m, k, size, size)
    target = windows.reshape(b * m * k, 1, size, size)
    x = B.to_encoder_input(windows.unsqueeze(2), mean, std).reshape(b * m * k, 3, size, size)
    mask = mask.repeat_interleave(m, dim=0)
    labels = batch.get("label", [])
    labels = labels.tolist() if torch.is_tensor(labels) else list(labels)
    labels = [label for label in labels for _ in range(m)]
    return PreparedBatch(x, target, mask, erode_mask(mask, ssim_window), k, labels, b)
