"""Training loop of stage 1 (the autoencoder): its losses, batch preparation and the LR chain.

Data comes from the persistent clip datasets of :mod:`echocg_osc.mimic_echo`
(``with_mask=True``): the train cache files hold whole preprocessed clips and every access
draws a fresh random K-frame window, so one epoch presents one random window per clip over
the ENTIRE datalist (the cache is filled on first use, epoch 1 pays the decodes). Validation
draws ``val_windows_per_clip`` evenly spaced windows per validation clip; nothing is random
there, so the whole chain is cached and identical every epoch. The objective is the masked
reconstruction ``l1 + eta * ssim`` (``val_rec``); ``best.pt`` holds the epoch with the lowest
validation ``val_rec`` over all steps.

The LR is a chain of ``lr_steps`` convergence steps at ``lr * lr_decay**i`` (constant inside
a step; :class:`LrChain`): a step ends when ``val_rec`` has not improved by ``min_delta``
(relative) for ``patience`` epochs, or after ``max_step_epochs``; the run ends after the
last step or at ``max_epochs``. The LR warm-up runs once, at the start of step 1.

The losses (masked L1, masked SSIM) are computed in float32 even under bf16 autocast, and
the encoder input, reconstruction target and eroded sector mask are built on the target device
so that no DataLoader worker has to do it. The encoder input is the train chain's
coarse-dropout copy of the image (``AUG_INPUT_KEY``) when the batch carries one; the
reconstruction target stays the exact image.
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from echocg_osc import mimic_echo
from echocg_osc import models as B
from echocg_osc.config import AmpDtype, Config, anchor, config_from_stored, read_yaml_config
from echocg_osc.models import Autoencoder, count_parameters
from echocg_osc.seeds import derive_seed, loader_generator, seed_everything, worker_init_fn
from echocg_osc.splits import (
    assert_datasets_disjoint,
    assert_manifest_disjoint,
    load_split_manifests,
    write_text_atomic,
)
from echocg_osc.taxonomy import VIEW9
from echocg_osc.transforms import (
    AUG_INPUT_KEY,
    TRAIN_DROPOUT_HOLES,
    TRAIN_DROPOUT_PROB,
    TRAIN_DROPOUT_SPATIAL_SIZE,
    TRAIN_NOISE_PROB,
    TRAIN_NOISE_STD,
    SmartPersistentClipDataset,
    cache_disk_estimate,
    collate_cine_batches,
    make_smart_clip_dataset,
)

AMP_DTYPES: dict[AmpDtype, torch.dtype | None] = {
    AmpDtype.BFLOAT16: torch.bfloat16,
    AmpDtype.FLOAT16: torch.float16,
    AmpDtype.FLOAT32: None,
}
RECON_EVERY = 10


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
        "cache_dir",
        "output_root",
        "cache_num",
        "replace_rate",
        "num_init_workers",
        "num_replace_workers",
        "tensorboard",
    }
)

#: Optimiser settings: ``--resume`` may change them on purpose (a warm restart), with a warning.
OPTIMISER_FIELDS: frozenset[str] = frozenset(
    {
        "lr",
        "weight_decay",
        "grad_clip",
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

    Nested sections give dotted leaves (``sector.threshold``). *ignore* names leaves that are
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
    request that differs in sampling, schedule, objective or data. The stored configuration
    goes through :func:`echocg_osc.config.config_from_stored` first, so the retired fields of
    the old SmartCacheDataset runs are dropped and such a run is reported by its real
    differences only (the absent ``lr_steps`` and friends).
    """
    root = _run_root(cfg, name)
    if not (root / "COMPLETE").is_file():
        return None
    stored_path = root / "config.yaml"
    stored_raw = read_yaml_config(stored_path) if stored_path.is_file() else {}
    stored = config_from_stored(stored_raw) if stored_raw else None
    dumped_stored = stored.model_dump(mode="json") if stored is not None else {}
    differences = config_differences(dumped_stored, cfg.model_dump(mode="json"), EXECUTION_FIELDS)
    if differences:
        shown = "; ".join(differences[:6])
        more = "" if len(differences) <= 6 else f"; ... and {len(differences) - 6} more"
        raise ValueError(
            f"{root} is already trained with another configuration ({shown}{more}). Rename "
            "the directory to train again, or repeat the original overrides"
        )
    return json.loads((root / "COMPLETE").read_text(encoding="utf-8"))


def open_tensorboard(run_root: Path, logger: logging.Logger) -> Any:
    """The run's TensorBoard ``SummaryWriter`` under ``<run_root>/tensorboard`` (the writer
    creates the directory). The tensorboard package is imported lazily: a run without the flag
    never pays for it, and a missing install only breaks runs that asked for it."""
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=str(run_root / "tensorboard"))
    logger.info("tensorboard: %s", writer.get_logdir())
    return writer


def log_tensorboard(writer: Any, metrics: dict[str, Any], epoch: int) -> None:
    """Write one epoch's metrics as TensorBoard scalars: ``train_*`` under ``train/``, ``val_*``
    under ``val/``, the rest (``lr``, ``epoch_s``, ...) at the top level, against the epoch axis.
    ``None`` (the flag is off) does nothing; non-scalar and non-finite values are skipped, so a
    nan monitoring metric never poisons a curve."""
    if writer is None:
        return
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        value = float(value)
        if not math.isfinite(value):
            continue
        if key.startswith("train_"):
            tag = f"train/{key[len('train_') :]}"
        elif key.startswith("val_"):
            tag = f"val/{key[len('val_') :]}"
        else:
            tag = key
        writer.add_scalar(tag, value, epoch)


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
def warmup_factor(optimizer_step: int, warmup_steps: int) -> float:
    """Linear LR warm-up from ``1/warmup_steps`` to 1 over ``warmup_steps`` optimizer steps."""
    if warmup_steps > 0 and optimizer_step < warmup_steps:
        return (optimizer_step + 1) / warmup_steps
    return 1.0


@dataclass
class LrChain:
    """The chain of ``steps`` convergence steps at ``base_lr * decay**i`` (constant inside a step).

    Stage 1 (the autoencoder) drives it with ``val_rec`` (``lower_is_better=True``), stage 2
    with ``val_fewshot_acc`` (``lower_is_better=False``); stage 3 runs a fixed-length
    ``OneCycleLR`` instead. A step ends when the validation metric has not improved by
    ``min_delta`` (relative to ``|best|``) for ``patience`` validations, or after
    ``max_step_epochs`` epochs; the LR drops by ``decay`` and the per-step counters reset.
    :meth:`update` returns ``None`` while the current step continues, ``"converged"`` /
    ``"capped"`` when a step ended (by patience / by the epoch cap) and ``"done"`` after the
    last step: the caller stops the run then. Completed steps are recorded in
    :attr:`history` as ``{step, lr, epochs, best_epoch, best_val}``.
    """

    steps: int
    decay: float
    patience: int
    min_delta: float
    max_step_epochs: int
    base_lr: float
    warmup_epochs: int = 0
    lower_is_better: bool = True

    step: int = 0  # index of the current convergence step (0-based); == steps when done
    step_epoch: int = 0  # validations (== epochs) spent in the current step
    bad: int = 0  # validations without enough improvement in the current step
    best: float | None = None  # best metric of the current step
    best_epoch: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def lr(self) -> float:
        """Constant LR of the current step."""
        return self.base_lr * self.decay**self.step

    @property
    def done(self) -> bool:
        return self.step >= self.steps

    def lr_for(self, optimizer_step: int, steps_per_epoch: int) -> float:
        """LR of one optimizer step: the step's constant LR; the linear warm-up applies in
        step 1 only (per optimizer step over the first ``warmup_epochs`` epochs)."""
        if self.step == 0:
            warmup_steps = int(self.warmup_epochs * steps_per_epoch)
            return self.lr * warmup_factor(optimizer_step, warmup_steps)
        return self.lr

    def update(self, metric: float, epoch: int) -> str | None:
        """Feed one validation metric; see the class docstring for the return values."""
        if self.done:
            return "done"
        self.step_epoch += 1
        if self.best is None:
            improved = True
        else:
            gain = (self.best - metric) if self.lower_is_better else (metric - self.best)
            improved = gain >= self.min_delta * abs(self.best)
        if improved:
            self.best = float(metric)
            self.best_epoch = int(epoch)
            self.bad = 0
        else:
            self.bad += 1
        if self.bad >= self.patience:
            reason = "converged"
        elif self.step_epoch >= self.max_step_epochs:
            reason = "capped"
        else:
            return None
        self.history.append(
            {
                "step": self.step,
                "lr": self.lr,
                "epochs": self.step_epoch,
                "best_epoch": self.best_epoch,
                "best_val": self.best,
            }
        )
        self.step += 1
        self.step_epoch = 0
        self.bad = 0
        self.best = None
        self.best_epoch = 0
        return "done" if self.done else reason

    def record(self) -> list[dict[str, Any]]:
        """Completed steps plus the running one (for ``COMPLETE`` at an ``max_epochs`` stop)."""
        out = list(self.history)
        if not self.done and self.step_epoch:
            out.append(
                {
                    "step": self.step,
                    "lr": self.lr,
                    "epochs": self.step_epoch,
                    "best_epoch": self.best_epoch,
                    "best_val": self.best,
                }
            )
        return out


def make_optimizer(model: Autoencoder, cfg: Config) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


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
    """Nearest-centre assignment accuracy by cosine distance (diagnostic).

    Centres are the class means of the same set; both embeddings and centres are unit-normalised
    so the distance is ``1 - cos`` , matching the few-shot protocol of :mod:`echocg_osc.fewshot`.
    """
    classes = np.unique(labels)
    if len(classes) < 2:
        return float("nan"), {str(c): int(np.sum(labels == c)) for c in classes}
    X = np.asarray(embeddings, dtype=np.float64)
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    centres = np.stack([X[labels == c].mean(axis=0) for c in classes])
    centres = centres / np.clip(np.linalg.norm(centres, axis=1, keepdims=True), 1e-12, None)
    dists = 1.0 - np.clip(X @ centres.T, -1.0, 1.0)
    pred = classes[dists.argmin(axis=1)]
    return float((pred == labels).mean()), {str(c): int(np.sum(labels == c)) for c in classes}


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


#: input-recipe stamp of the checkpoints this code writes; a checkpoint without it (or with
#: another value) was trained before the window's frames became the encoder's three channels
CHECKPOINT_RECIPE = "window-channels-v1"


def save_checkpoint(
    path: Path,
    encoder: nn.Module,
    cfg: Config,
    epoch: int,
    val_metrics: dict[str, Any],
    *,
    decoder_state: dict[str, torch.Tensor] | None = None,
    stage: str = "ae",
    parent: dict[str, Any] | None = None,
    git_commit: str | None = None,
    backbone: str | None = None,
) -> None:
    """Write a checkpoint atomically.

    The payload of every stage keeps the same keys (``backbone, latent_dim, decoder,
    feature_dim, normalize_features, encoder, epoch, seed, val_metrics, git_commit,
    config``); ``decoder_state`` is written only for stage-1 autoencoder runs, ``parent``
    ({run, checkpoint, sha256}) for stages 2-3. ``normalize_features`` mirrors the
    encoder's flag (``embed.normalize_features`` of stages 2-3, always false for stage 1)
    so export and the next stage can rebuild the exact forward pass. *git_commit* is the
    hash the trainer captured when the run started; without it the hash of the moment is
    written, which misnames a run that outlived a commit. *backbone* overrides the
    recorded ``cfg.backbone``: the embedding stages build their encoder from the PARENT
    checkpoint (whose architecture may differ from the base config), and the next stage
    and the export rebuild the model from this field -- it must name the encoder that is
    actually stored, never the config default.
    """
    payload: dict[str, Any] = {
        "backbone": backbone if backbone is not None else cfg.backbone,
        "latent_dim": cfg.latent_dim,
        "decoder": cfg.decoder,
        "recipe": CHECKPOINT_RECIPE,
        "feature_dim": encoder.in_features,
        "normalize_features": bool(getattr(encoder, "normalize_features", False)),
        "encoder": encoder.state_dict(),
        "epoch": int(epoch),
        "seed": cfg.seed,
        "val_metrics": val_metrics,
        "git_commit": git_commit if git_commit is not None else current_git_commit(),
        "config": cfg.model_dump(mode="json"),
        "stage": stage,
    }
    if decoder_state is not None:
        payload["decoder_state"] = decoder_state
    if parent is not None:
        payload["parent"] = parent
    save_payload(path, payload)


def current_git_commit() -> str | None:
    """:func:`git_commit` under a second name.

    Inside :func:`save_checkpoint` the argument ``git_commit`` shadows the function.
    """
    return git_commit()


def load_checkpoint(path: Path | str, map_location="cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=True)


def reserve_cache_dir(cache_root: Path | None, n_train: int, n_val: int) -> str | None:
    """Disk-space check for the persistent cache and the run's ``tempfile.tempdir`` switch.

    Refuses a cache directory whose drive holds less free space than the estimate
    (:func:`echocg_osc.transforms.cache_disk_estimate`) MINUS what the directory already
    holds (a restart or a stage 2/3 keeps its cache and must not double-count it); otherwise
    creates the directory and points ``tempfile.tempdir`` at ``<cache_dir>/.tmp``, so MONAI's
    temporary cache file lands on the drive of the final file instead of being copied across
    drives. Returns the previous ``tempfile.tempdir`` for :func:`restore_tempdir`.
    """
    if cache_root is None:
        return None
    estimate = cache_disk_estimate(n_train, n_val)
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    existing = 0
    if any(cache_root.iterdir()):
        existing = sum(path.stat().st_size for path in cache_root.rglob("*.pt") if path.is_file())
    needed = max(0, estimate - existing)
    free = shutil.disk_usage(cache_root).free
    if free < needed:
        raise ValueError(
            f"{cache_root} has {free / 2**30:.1f} GiB free but the persistent cache needs "
            f"about {needed / 2**30:.1f} GiB more for {n_train} train and {n_val} val clips "
            f"(estimate {estimate / 2**30:.1f} GiB, {existing / 2**30:.1f} GiB already cached): "
            "point --set cache_dir= at a drive with room, or set cache_dir=null to run "
            "without the persistent cache"
        )
    tmp = cache_root / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    previous = tempfile.tempdir
    tempfile.tempdir = str(tmp)
    return previous


def restore_tempdir(previous: str | None) -> None:
    """Restore what :func:`reserve_cache_dir` changed (``None`` = the system default)."""
    if previous is not None or tempfile.tempdir is not None:
        tempfile.tempdir = previous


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
        model: Autoencoder | None = None,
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
        self.cache_root = anchor(cfg.cache_dir) if cfg.cache_dir is not None else None
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.raw_train = None
        self.raw_val = None
        self.train_loader = None
        self.val_loader = None
        self.optimizer = None
        self.scaler = None
        self.chain = LrChain(
            steps=cfg.lr_steps,
            decay=cfg.lr_decay,
            patience=cfg.patience,
            min_delta=cfg.min_delta,
            max_step_epochs=cfg.max_step_epochs,
            base_lr=cfg.lr,
            warmup_epochs=cfg.warmup_epochs,
            lower_is_better=True,
        )
        self.mean = self.std = None
        self.recon_indices: list[int] = []
        self.val_embeddings: np.ndarray | None = None
        self.val_labels: list[str | None] | None = None
        self.best_rec = math.inf
        self.best_epoch = 0
        self._handlers: list[logging.Handler] = []
        self._setup_done = False
        self._env: dict[str, Any] = {}
        self._saved_tempdir: str | None = None
        self._tb: Any = None

    # ----- setup ---------------------------------------------------------------------------
    def _configure_logging(self) -> None:
        self._handlers = configure_logging(self.logger, self.paths.log)

    def close(self) -> None:
        release_handlers(self.logger, self._handlers)
        self._handlers = []
        if self._tb is not None:
            self._tb.close()
            self._tb = None
        if self._saved_tempdir is not None or tempfile.tempdir is not None:
            restore_tempdir(self._saved_tempdir)
            self._saved_tempdir = None
        self._lock.release()

    def _check_cache_disk(self) -> None:
        """Refuse a cache_dir on a drive that cannot hold the persistent cache."""
        self._saved_tempdir = reserve_cache_dir(
            self.cache_root, len(self.raw_train), len(self.raw_val)
        )

    def _write_env(self) -> None:
        self.paths.env.write_text(
            "\n".join(f"{k}: {v}" for k, v in self._env.items()) + "\n", encoding="utf-8"
        )

    def _build_train_dataset(self):
        cfg = self.cfg
        self.logger.info("train: %d clips per epoch", len(self.raw_train))
        self.logger.info(
            "train augmentation: RandGaussianNoised p=%g std=%g + RandCoarseDropoutd p=%g "
            "(%d-%d holes of %d-%d px) on the %s input copy; the reconstruction target stays exact",
            TRAIN_NOISE_PROB,
            TRAIN_NOISE_STD,
            TRAIN_DROPOUT_PROB,
            TRAIN_DROPOUT_HOLES[0],
            TRAIN_DROPOUT_HOLES[1],
            TRAIN_DROPOUT_SPATIAL_SIZE[0],
            TRAIN_DROPOUT_SPATIAL_SIZE[1],
            AUG_INPUT_KEY,
        )
        dataset = mimic_echo.build_dataset(
            self.data_root,
            self.split_dir,
            split="train",
            frames_per_clip=cfg.k,
            image_size=cfg.size,
            seed=derive_seed(cfg.seed, "train-chain"),
            cache_dir=self.cache_root,
            with_mask=True,
            augment=True,  # the train augmentation: moderate Gaussian noise on the image
            coarse_dropout=True,  # the encoder input also carries coarse-dropout holes
            # (AUG_INPUT_KEY); the reconstruction target stays the exact image
            prob_threshold=cfg.prob_threshold,
            sector=cfg.sector,
            raw=self.raw_train,
            scale_on_device=True,  # uint8 windows, scaled in prepare_batch_on_device
        )
        if self.cache_root is not None and cfg.cache_num > 0:
            dataset = make_smart_clip_dataset(
                dataset,
                cache_num=cfg.cache_num,
                replace_rate=cfg.replace_rate,
                num_init_workers=cfg.num_init_workers,
                num_replace_workers=cfg.num_replace_workers,
                seed=derive_seed(cfg.seed, "smart-cache"),
            )
        return dataset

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
            cache_dir=self.cache_root,
            prob_threshold=cfg.prob_threshold,
            sector=cfg.sector,
            raw=self.raw_val,
        )

    def setup(self) -> None:
        seed_everything(self.cfg.seed)
        self._configure_logging()
        cfg = self.cfg
        self.paths.config.write_text(cfg.to_yaml(), encoding="utf-8")
        self.git_commit = git_commit()  # the code that runs: fixed here, not at the end
        env = environment_info(self.device)
        env["git_commit"] = self.git_commit
        env["cache_dir"] = str(self.cache_root) if self.cache_root is not None else None
        self._env = env
        self._write_env()
        self.logger.info("run %s -> %s", self.run_name, self.paths.root)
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
        self._check_cache_disk()

        if self.model is None:
            self.model = Autoencoder(
                cfg.backbone,
                cfg.latent_dim,
                cfg.decoder,
                cfg.pretrained,
                cfg.size,
                frames_per_window=cfg.k,
            )
        else:
            # a caller-built model must reconstruct what the batch preparation targets
            channels = getattr(getattr(self.model, "decoder", None), "out_channels", None)
            if channels is not None and int(channels) != int(cfg.k):
                raise ValueError(
                    f"the given model's decoder reconstructs {channels} channel(s) per window "
                    f"but the run configures k={cfg.k}: rebuild it with frames_per_window=cfg.k"
                )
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
        if isinstance(self.train_dataset, SmartPersistentClipDataset):
            self.train_dataset.start()
            pool = self.train_dataset
            total = len(pool._persistent)
            per_epoch = min(math.ceil(pool.cache_num * cfg.replace_rate), total - pool.cache_num)
            self.logger.info(
                "smart cache: pool %d of %d train clips, %d replaced per epoch (replace_rate %g)"
                " -> an epoch is %d samples, a full pass of the split takes about %d pool-epochs",
                pool.cache_num,
                total,
                per_epoch,
                cfg.replace_rate,
                pool.cache_num,
                math.ceil(total / per_epoch),
            )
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
        self.recon_indices = select_recon_clips(self.raw_val.datalist, self.raw_val.classes)
        self.logger.info(
            "%s: %d clips; steps per epoch %d; validation windows %d; recon clips %d; "
            "LR chain %d steps from %.2e (decay %g)",
            "persistent train cache" if self.cache_root is not None else "train (no cache)",
            len(self.train_dataset),
            len(self.train_loader),
            len(self.raw_val) * cfg.val_windows_per_clip,
            len(self.recon_indices),
            self.chain.steps,
            self.chain.base_lr,
            self.chain.decay,
        )
        self._setup_done = True

    # ----- epochs ---------------------------------------------------------------------------
    def _run_model(self, prepared: PreparedBatch) -> dict[str, torch.Tensor]:
        with autocast_context(self.device, self.cfg):
            return self.model(prepared.x)

    def _train_epoch(self, epoch: int, first_step: int, steps_per_epoch: int) -> dict[str, Any]:
        cfg, model = self.cfg, self.model
        model.train()
        steps = len(self.train_loader)
        # loss terms accumulate on the device: float() per step would sync the GPU every step
        sums: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros((), device=self.device))
        mask_empty_any: torch.Tensor | None = None
        n_frames = n_windows = 0
        data_s = gpu_s = 0.0
        amp = autocast_context(self.device, cfg)
        lr = self.chain.base_lr
        it = iter(self.train_loader)
        for step in range(steps):
            t0 = time.perf_counter()
            batch = next(it)
            prepared = prepare_batch_on_device(
                batch, self.mean, self.std, self.device, cfg.ssim_window, cfg.k, noise=True
            )
            t1 = time.perf_counter()
            data_s += t1 - t0
            lr = self.chain.lr_for(first_step + step, steps_per_epoch)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            with amp:
                out = model(prepared.x)
            breakdown, total = ae_loss(
                out["recon"],
                prepared.target,
                prepared.mask_frames,
                prepared.mask_eroded_frames,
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
            gpu_s += time.perf_counter() - t1
            nf = int(prepared.target.shape[0])
            n_frames += nf
            n_windows += prepared.n_windows
            for key in ("l1", "ssim", "rec", "total"):
                sums[key] += getattr(breakdown, key) * nf
            flag = breakdown.mask_empty
            mask_empty_any = flag if mask_empty_any is None else mask_empty_any | flag
        epoch_s = data_s + gpu_s
        metrics = {
            f"train_{k}": float(sums[k]) / max(1, n_frames) for k in ("l1", "ssim", "rec", "total")
        }
        if mask_empty_any is not None and bool(mask_empty_any):
            logger.warning("empty sector mask in some train batches: reconstruction terms set to 0")
        metrics["train_windows"] = n_windows
        metrics["train_data_s"] = round(data_s, 2)
        metrics["train_gpu_s"] = round(gpu_s, 2)
        metrics["train_data_wait_frac"] = round(data_s / epoch_s, 4) if epoch_s > 0 else 0.0
        metrics["lr"] = lr
        return metrics

    @torch.no_grad()
    def _validate(self) -> dict[str, Any]:
        cfg, model = self.cfg, self.model
        model.eval()
        sums: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros((), device=self.device))
        mask_empty_any: torch.Tensor | None = None
        n_frames = 0
        zs, labels = [], []
        views = [
            entry["view"] if entry["label"] is not None else None for entry in self.raw_val.datalist
        ]
        offset = 0
        for batch in self.val_loader:
            prepared = prepare_batch_on_device(
                batch, self.mean, self.std, self.device, cfg.ssim_window, cfg.k
            )
            out = self._run_model(prepared)
            breakdown, _ = ae_loss(
                out["recon"],
                prepared.target,
                prepared.mask_frames,
                prepared.mask_eroded_frames,
                eta=cfg.eta,
                ssim_window=cfg.ssim_window,
            )
            nf = int(prepared.target.shape[0])
            n_frames += nf
            for key in ("l1", "ssim", "rec", "total"):
                sums[key] += getattr(breakdown, key) * nf
            flag = breakdown.mask_empty
            mask_empty_any = flag if mask_empty_any is None else mask_empty_any | flag
            zs.append(out["z"].detach().float().cpu())
            per_clip = prepared.n_windows // max(1, prepared.n_clips)
            labels.extend(
                views[i] for i in range(offset, offset + prepared.n_clips) for _ in range(per_clip)
            )
            offset += prepared.n_clips
        z = torch.cat(zs)
        metrics = {
            f"val_{k}": float(sums[k]) / max(1, n_frames) for k in ("l1", "ssim", "rec", "total")
        }
        if mask_empty_any is not None and bool(mask_empty_any):
            logger.warning(
                "empty sector mask in some validation batches: reconstruction terms set to 0"
            )
        metrics["val_frames"] = n_frames
        emb = z.numpy()  # one unit-sphere embedding per window: the frames share the channels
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

    def _write_mask_sources(self) -> None:
        """Record the mask sources of everything the train dataset has loaded so far."""
        sources = getattr(self.train_dataset, "mask_sources", None)
        if sources is None:
            return
        self._env["mask_source_train"] = dict(sources)
        self._write_env()

    # ----- public API -----------------------------------------------------------------------
    def fit(self) -> dict[str, Any]:
        if not self._setup_done:
            self.setup()
        cfg = self.cfg
        final_metrics = None
        steps_per_epoch = len(self.train_loader)
        global_step = 0
        epoch = 0
        try:
            while epoch < cfg.max_epochs and not self.chain.done:
                epoch += 1
                if epoch > 1 and isinstance(self.train_dataset, SmartPersistentClipDataset):
                    self.train_dataset.update_cache()
                t_epoch = time.perf_counter()
                train_m = self._train_epoch(epoch, global_step, steps_per_epoch)
                global_step += steps_per_epoch
                val_m = self._validate()
                epoch_s = time.perf_counter() - t_epoch
                signal = self.chain.update(val_m["val_rec"], epoch)
                is_best = val_m["val_rec"] < self.best_rec
                if is_best:
                    self.best_rec = float(val_m["val_rec"])
                    self.best_epoch = epoch
                metrics = {
                    "epoch": epoch,
                    "epoch_s": round(epoch_s, 1),
                    "step": self.chain.step,
                    "step_epoch": self.chain.step_epoch,
                    "bad_epochs": self.chain.bad,
                    **train_m,
                    **val_m,
                }
                append_jsonl(self.paths.metrics, metrics)
                log_tensorboard(self._tb, metrics, epoch)
                self.logger.info(
                    "epoch %3d  step %d/%d  train l1 %.4f ssim %.4f total %.4f | "
                    "val l1 %.4f ssim %.4f rec %.4f | "
                    "lr %.2e | data wait %.0f%% | bad %d | %.0fs",
                    epoch,
                    self.chain.step + 1,
                    self.chain.steps,
                    train_m["train_l1"],
                    train_m["train_ssim"],
                    train_m["train_total"],
                    val_m["val_l1"],
                    val_m["val_ssim"],
                    val_m["val_rec"],
                    train_m["lr"],
                    100 * train_m["train_data_wait_frac"],
                    self.chain.bad,
                    epoch_s,
                )
                if is_best:
                    save_checkpoint(
                        self.paths.best,
                        self.model.encoder,
                        cfg,
                        epoch,
                        val_m,
                        decoder_state=self.model.decoder.state_dict(),
                        git_commit=self.git_commit,
                    )
                    self._render_reconstructions(f"best_epoch{epoch:03d}")
                if epoch % RECON_EVERY == 0:
                    self._render_reconstructions(f"epoch{epoch:03d}")
                if epoch == 1:
                    self._write_mask_sources()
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
            if cfg.final_full_eval:
                final_metrics = self._full_val_eval()
                write_text_atomic(
                    self.paths.final_eval,
                    json.dumps(final_metrics, default=_json_default, indent=2) + "\n",
                )
        finally:
            if isinstance(self.train_dataset, SmartPersistentClipDataset):
                self.train_dataset.shutdown()
            self.close()
        write_text_atomic(
            self.paths.complete,
            json.dumps(
                {
                    "run": self.run_name,
                    "epochs": epoch,
                    "steps": self.chain.record(),
                    "final_lr": self.chain.lr,
                    "best_epoch": self.best_epoch,
                    "best_val_rec": float(self.best_rec),
                    "final_full_val_rec": (
                        float(final_metrics["val_rec"]) if final_metrics is not None else None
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
            "epochs": epoch,
            "steps": self.chain.record(),
            "final_lr": self.chain.lr,
            "best_epoch": self.best_epoch,
            "best_val_rec": float(self.best_rec),
            "last_epoch": epoch,
            "final_full_val_rec": (
                float(final_metrics["val_rec"]) if final_metrics is not None else None
            ),
        }
        self.logger.info("done: %s", summary)
        return summary

    def _full_val_eval(self) -> dict[str, Any]:
        """Evaluate once over the FULL validation split, ignoring ``max_val_clips``.

        Training-time validation can be capped for speed (``max_val_clips``); this pass
        recomputes the same metrics on every validation clip (the persistent val dataset
        serves the clips the per-epoch validation already cached and decodes the rest once).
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
            cache_dir=self.cache_root,  # the persistent val dataset: per-epoch hits stay hits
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
        out = self._run_model(prepared)
        recon_entries = [self.raw_val.datalist[i] for i in self.recon_indices]
        titles = [f"{e.get('view') or ''}\n{Path(e['image']).stem}" for e in recon_entries]
        plot_reconstructions(
            self.paths.recon / f"{tag}.png",
            prepared.target.float(),
            out["recon"].float().reshape(prepared.target.shape),
            prepared.mask,
            titles,
        )
        model.train(was_training)


# ----- autoencoder losses (all computed in float32, even under autocast) ------------------------
logger = logging.getLogger(__name__)

SSIM_C1 = 0.01**2
SSIM_C2 = 0.03**2
SSIM_SIGMA = 1.5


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


@dataclass
class LossBreakdown:
    """Per-term losses of one batch as detached fp32 0-dim tensors (``total`` stays graphed).

    The terms stay on their device: converting them to Python floats would synchronise the
    GPU on every training step, so the epoch loops accumulate the tensors and convert once
    per epoch (:meth:`Trainer._train_epoch`, :meth:`Trainer._validate`).
    """

    l1: torch.Tensor
    ssim: torch.Tensor
    rec: torch.Tensor
    total: torch.Tensor
    mask_empty: torch.Tensor

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "l1": float(self.l1),
            "ssim": float(self.ssim),
            "rec": float(self.rec),
            "total": float(self.total),
            "mask_empty": bool(self.mask_empty),
        }


def ae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mask_eroded: torch.Tensor,
    *,
    eta: float = 1.0,
    ssim_window: int = 11,
    sigma: float = SSIM_SIGMA,
) -> tuple[LossBreakdown, torch.Tensor]:
    """Return the breakdown and the differentiable total ``l1 + eta * ssim`` (fp32).

    ``recon`` may be the decoder's window output ``[N, k, S, S]``; it is reshaped to the
    frame-per-row ``target`` shape before the terms are computed (window-major order, matching
    the frame-level masks).
    """
    with no_autocast(recon.device.type):
        if recon.shape != target.shape:
            recon = recon.reshape(target.shape)
        mask4 = _as_4d(mask)
        mask_empty = (mask4.sum() == 0).all()
        l1 = masked_l1(target, recon, mask4)
        ssim = masked_ssim(target, recon, mask_eroded, ssim_window, sigma)
        # zero the reconstruction terms on-device for an empty mask (``_masked_mean`` already
        # returns 0); the warning is raised once per epoch by the training/validation loops
        l1 = torch.where(mask_empty, l1.detach() * 0.0, l1)
        ssim = torch.where(mask_empty, ssim * 0.0, ssim)
        rec = l1 + eta * ssim
        total = rec
    breakdown = LossBreakdown(
        l1.detach(),
        ssim.detach(),
        rec.detach(),
        total.detach(),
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

    x: torch.Tensor  # float32 [N, 3, S, S], normalised; the K frames of a window are its channels
    target: torch.Tensor  # float32 [N*K, 1, S, S] in [0, 1], one row per frame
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
    *,
    noise: bool = False,
) -> PreparedBatch:
    """Dataset batch -> encoder input, target, sector mask and its erosion.

    ``batch["image"]`` is ``[B, m*k, S, S]`` (*m* windows of *k* consecutive frames per clip);
    it becomes the ``[B*m, 3, S, S]`` input -- the k consecutive frames of every window ARE its
    three channels, normalised with the backbone's ImageNet mean and standard deviation (a
    single-frame window k == 1 replicates the frame) -- and the ``[B*m*k, 1, S, S]`` target,
    one frame per row (the decoder reconstructs all k channels of its window; reshape a
    ``[B*m, k, S, S]`` reconstruction with ``.reshape(target.shape)`` to match). The per-clip
    mask is shared by the clip's windows.

    A uint8 batch (the train chain built with ``scale_on_device``) is scaled here:
    ``(x - 0) / 255 * 1 + 0``, the float32 value of ``ScaleIntensityRanged``.

    ``batch[AUG_INPUT_KEY]`` -- the train chain's coarse-dropout copy of the image (stage 1
    only) -- becomes the ENCODER INPUT: the same scaling and the same noise draw apply to it,
    while ``batch["image"]`` stays the reconstruction target the holes never touch. A batch
    without the copy (validation, stages 2-3) uses the image for both, exactly as before.

    ``noise=True`` adds the train augmentation's moderate Gaussian noise to the scaled frames
    BEFORE the normalisation (the same domain and constants as the chain's
    ``RandGaussianNoised`` -- which the scale-on-device path strips, since uint8 clips cannot
    carry it): with probability ``TRAIN_NOISE_PROB`` per batch, Gaussian noise with a spread
    sampled from ``[0, TRAIN_NOISE_STD]``. Training batches only; validation stays
    deterministic.
    """
    frames = batch["image"].to(device, non_blocking=True)
    if frames.dtype == torch.uint8:
        frames = frames.to(torch.float32) / 255.0
    noise_draw: torch.Tensor | None = None
    if noise:
        if torch.rand((), device=frames.device) < TRAIN_NOISE_PROB:
            spread = float(torch.empty((), device=frames.device).uniform_(0.0, TRAIN_NOISE_STD))
            noise_draw = torch.randn(frames.shape, device=frames.device) * spread
            frames = (frames + noise_draw).clamp(
                0.0, 1.0
            )  # the chain clamps after its noise as well
    # the encoder input: the chain's coarse-dropout copy of the image when the batch carries
    # one, else the same frames the target comes from (unchanged behaviour)
    input_frames = frames
    dropped = batch.get(AUG_INPUT_KEY)
    if dropped is not None:
        dropped = dropped.to(device, non_blocking=True)
        if dropped.dtype == torch.uint8:
            dropped = dropped.to(torch.float32) / 255.0
        if noise_draw is not None:  # the GPU noise lands on the input as well
            dropped = (dropped + noise_draw).clamp(0.0, 1.0)
        input_frames = dropped
    mask = batch["mask"].to(device, non_blocking=True).bool()
    b, t, size, _ = input_frames.shape
    m = t // k
    windows = B.window_batches(input_frames, k)
    target = frames.reshape(b * m * k, 1, size, size)
    x = B.to_encoder_input(windows, mean, std)  # the window's k frames are its 3 channels
    mask = mask.repeat_interleave(m, dim=0)
    labels = batch.get("label", [])
    labels = labels.tolist() if torch.is_tensor(labels) else list(labels)
    labels = [label for label in labels for _ in range(m)]
    return PreparedBatch(x, target, mask, erode_mask(mask, ssim_window), k, labels, b)
