"""Training configuration and machine settings.

Two layers, merged here because both are plain pydantic models over the environment:

- the machine side: locations of the external corpora and the Overleaf repository, read from
  the process environment or from a ``.env`` file (the process environment wins); the
  repository ships ``.env.template`` with empty values, and empty strings are treated as
  unset so that the template can serve as a fallback without pointing at the working
  directory;
- the run side: every hyperparameter of one training run, loaded from a YAML base file with
  CLI overrides on top.
"""

import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Decoders = Literal["D1", "D2", "D3"]

# ----- machine settings: dataset paths and the Overleaf repo from the environment / .env -----
ENV_FILE_NAMES: tuple[str, ...] = (".env", ".env.template")


class DatasetPaths(BaseModel):
    """Paths of the external resources; every field is optional and may be left unset."""

    dataset_mimic_iv_echo_path: Path | None = None
    dataset_echo_view_path: Path | None = None
    dataset_cameo_path: Path | None = None
    dataset_camus_path: Path | None = None
    dataset_echoxflow_path: Path | None = None
    overleaf_repo_path: Path | None = None

    @field_validator("*", mode="before")
    @classmethod
    def _empty_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def require(self, field: str) -> Path:
        """Return an explicitly set path or raise a message naming the environment variable."""
        value: Path | None = getattr(self, field)
        if value is None:
            raise RuntimeError(
                f"{field.upper()} is not set: define it in the environment or in .env "
                f"(see .env.template)"
            )
        return value


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from *start* (default: this file) until a directory with ``pyproject.toml``."""
    current = (start or Path(__file__).resolve()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def find_env_file(start: Path | None = None) -> Path | None:
    """Locate ``.env`` (or the template) in the working directory, then in the repository."""
    roots = [Path.cwd().resolve(), find_repo_root()]
    for root in roots:
        for name in ENV_FILE_NAMES:
            candidate = root / name
            if candidate.is_file():
                return candidate
    return None


@lru_cache(maxsize=1)
def _repo_root() -> Path:
    return find_repo_root()


def anchor(path: Path | str) -> Path:
    """Resolve a relative *path* against the repository root, never the working directory.

    ``.gitignore`` excludes ``data/`` and ``runs/`` at the repository root only; a command
    started elsewhere must not write next to itself.
    """
    path = Path(path)
    return path if path.is_absolute() else _repo_root() / path


class Settings(DatasetPaths, BaseSettings):
    """Runtime settings bound to ``DATASET_*`` / ``OVERLEAF_REPO_PATH`` variables."""

    model_config = SettingsConfigDict(
        env_file=None,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


def load_settings(env_file: Path | None = None) -> Settings:
    """Load settings from the environment and the first ``.env`` found.

    Relative paths are resolved against the directory of the ``.env`` file (normally the
    repository root) so that ``OVERLEAF_REPO_PATH=../overleaf/echocg-osc`` works from any CWD.
    """
    env_file = env_file or find_env_file()
    kwargs: dict[str, object] = {}
    if env_file is not None:
        kwargs["_env_file"] = env_file
    settings = Settings(**kwargs)
    base = env_file.resolve().parent if env_file is not None else Path.cwd()
    for field in DatasetPaths.model_fields:
        value: Path | None = getattr(settings, field)
        if value is not None:
            value = value.expanduser()
            setattr(settings, field, value if value.is_absolute() else (base / value).resolve())
    return settings


def describe_environment(settings: Settings) -> dict[str, str | None]:
    """Return the settings as strings, with ``~`` kept readable (for logs)."""
    out: dict[str, str | None] = {}
    for field in DatasetPaths.model_fields:
        value: Path | None = getattr(settings, field)
        out[field.upper()] = str(value).replace(os.path.expanduser("~"), "~") if value else None
    return out


# ----- one training run: every hyperparameter (regime a) --------------------------------------


class AmpDtype(StrEnum):
    BFLOAT16 = "bfloat16"
    FLOAT16 = "float16"
    FLOAT32 = "float32"


class SectorConfig(BaseModel):
    """Parameters of the threshold-based sector mask (fallback when DICOM geometry is unusable)."""

    model_config = {"extra": "forbid"}

    threshold: float = Field(0.02, ge=0.0, lt=1.0)
    closing_radius: int = Field(5, ge=0)


class PathsConfig(BaseModel):
    """Where derived, non-committed artefacts live (default under the ignored ``data/``)."""

    model_config = {"extra": "forbid"}

    splits: Path = Path("data/splits")


class EmbedConfig(BaseModel):
    """The embedding stages' training knobs (stages 2-3, ``train_embed``).

    Stage ``latent`` trains the encoder's latent projection on the frozen backbone;
    stage ``joint`` unfreezes the whole encoder. The triplet batches draw
    ``classes_per_batch`` classes with ``samples_per_class`` clips each; ``margin``
    is the cosine margin of ``TripletMarginWithDistanceLoss``. ``joint_epochs`` is
    the fixed length of stage 3 under its ``OneCycleLR`` (``onecycle_*`` parameters,
    ``max_lr=None`` derives the peak from ``lr * lr_decay``). ``exclude_classes``
    drops ECHOVIEW keys from the training classes (a strict open-set variant; no
    run in the current plan).

    ``normalize_features`` L2-normalises the pooled backbone features before the head
    (stages 2-3 only; the stage-1 autoencoder never sees it). Stage 2 may enable it over
    a parent that trained without it -- the parent's head then only serves as the
    initialisation -- while stage 3 continues a converged embedding and refuses a parent
    of another setting. When ``arcface_margin > 0`` (with ``arcface_weight > 0``), the
    trainer adds an ArcFace term over learnable class prototypes
    (``models.ArcFaceHead``, logits scaled by ``arcface_scale``), weighted by
    ``arcface_weight``, to the batch-hard triplet loss.
    """

    model_config = {"extra": "forbid"}

    margin: float = Field(0.2, gt=0.0)
    classes_per_batch: int = Field(16, ge=1)
    samples_per_class: int = Field(4, ge=1)
    exclude_classes: list[str] = Field(default_factory=list)
    joint_epochs: int = Field(30, ge=1)
    onecycle_pct_start: float = Field(0.3, gt=0.0, lt=1.0)
    onecycle_div_factor: float = Field(25.0, ge=1.0)
    onecycle_final_div_factor: float = Field(1.0e4, gt=0.0)
    max_lr: float | None = Field(None, gt=0.0)
    normalize_features: bool = False
    arcface_margin: float = Field(0.0, ge=0.0)
    arcface_scale: float = Field(64.0, gt=0.0)
    arcface_weight: float = Field(1.0, ge=0.0)

    @model_validator(mode="after")
    def _arcface_needs_a_weight(self) -> Self:
        if self.arcface_margin > 0.0 and self.arcface_weight <= 0.0:
            raise ValueError("arcface_weight must be > 0 when arcface_margin > 0")
        return self


class Config(DatasetPaths, BaseSettings):
    """All hyperparameters of one training run (the deterministic autoencoder)."""

    model_config = SettingsConfigDict(
        env_file=None,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="forbid",
        validate_default=True,
    )

    # data
    backbone: str = "resnet18"  # resnet18 | mobilenetv4_conv_s | efficientnet_b0 | mobilevit_s
    pretrained: bool = True
    spatial_size: tuple[int, int] = (224, 224)
    k: int = Field(3, ge=1)  # consecutive frames per window
    label_space: Literal["view9", "echoview"] = "echoview"  # supervised-clustering classes
    prob_threshold: float = Field(0.9, ge=0.0, le=1.0)  # ECHOVIEW confidence of a trusted label
    refresh_index: bool = False  # rescan files/** for the local DICOM index instead of the cache
    seed: int = Field(0, ge=0)
    split_seed: int = Field(0, ge=0)
    val_fraction: float = Field(0.2, gt=0.0, lt=1.0)
    val_windows_per_clip: int = Field(4, ge=1)  # per-epoch validation control
    eval_windows_per_clip: int = Field(16, ge=1)  # export / offline evaluation
    # fast/EDA caps: seeded random subsets of the split datalists (None = full split)
    max_train_clips: int | None = Field(None, ge=1)
    max_val_clips: int | None = Field(None, ge=1)
    final_full_eval: bool = Field(False)  # once after training: evaluate over the FULL val split

    # model
    decoder: Decoders = "D2"
    latent_dim: int = Field(256, ge=1)

    # loss
    eta: float = Field(1.0, ge=0.0)
    ssim_window: int = Field(11, ge=3)

    # optimisation: the LR chain of convergence steps (constant inside a step)
    batch_size: int = Field(64, ge=1)
    lr: float = Field(1.0e-4, gt=0.0)
    weight_decay: float = Field(1.0e-4, ge=0.0)
    lr_steps: int = Field(4, ge=1)  # convergence steps at lr * lr_decay**i, i = 0..lr_steps-1
    lr_decay: float = Field(0.1, gt=0.0, le=1.0)  # LR multiplier from one step to the next
    patience: int = Field(5, ge=1)  # validations without improvement that end a step
    min_delta: float = Field(1.0e-3, ge=0.0)  # relative improvement that counts as progress
    max_step_epochs: int = Field(100, ge=1)  # cap on the length of one convergence step
    max_epochs: int = Field(400, ge=1)  # overall cap over all steps
    amp: bool = True
    amp_dtype: AmpDtype = AmpDtype.BFLOAT16
    warmup_epochs: int = Field(5, ge=0)  # LR warm-up at the start of step 1 (runs once)
    grad_clip: float = Field(1.0, gt=0.0)

    # persistent cache (one file per clip on disk); None = no cache (lazy reader, no decoding
    # twice, every access re-decodes)
    cache_dir: Path | None = Path("data/persistent-cache")

    # RAM L2 pool (MONAI SmartCacheDataset) over the persistent disk cache, stage-1 train only;
    # cache_num=0 disables the layer (the persistent dataset serves directly)
    cache_num: int = Field(8192, ge=0)  # clips held in RAM; an epoch is cache_num samples
    replace_rate: float = Field(0.25, gt=0.0, le=1.0)  # pool fraction replaced per epoch
    num_init_workers: int = Field(8, ge=1)  # threads filling the pool at startup
    num_replace_workers: int = Field(4, ge=1)  # threads preparing replacements per epoch

    # embedding stages (stages 2-3, trained by echocg train-embed)
    embed: EmbedConfig = EmbedConfig()

    # DataLoader
    num_workers: int = Field(0, ge=0)  # DataLoader processes: must be 0 on Windows (spawn)

    # sector / artefacts
    sector: SectorConfig = SectorConfig()
    paths: PathsConfig = PathsConfig()
    output_root: Path = Path("runs")

    # TensorBoard: when true, every epoch's scalars (train/*, val/*, lr) are written to
    # <run>/tensorboard/ next to metrics.jsonl; an execution field -- a finished run stays the
    # same run with the flag on or off
    tensorboard: bool = False

    @field_validator("ssim_window")
    @classmethod
    def _odd_window(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("ssim_window must be odd")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.spatial_size[0] != self.spatial_size[1]:
            raise ValueError("spatial_size must be square (frames are padded to a square)")
        if self.k not in (1, 3):
            raise ValueError(
                f"k must be 1 or 3 (a window's frames ARE the three encoder channels, "
                f"k == 1 replicates the frame), got {self.k}"
            )
        if self.warmup_epochs >= self.max_epochs and self.max_epochs > 1:
            raise ValueError("warmup_epochs must be smaller than max_epochs")
        return self

    # ----- paths derived from the configuration -------------------------------------------
    @property
    def size(self) -> int:
        return self.spatial_size[0]

    @property
    def split_dir(self) -> Path:
        return anchor(self.paths.splits) / "mimic-echoview"

    @property
    def runs_root(self) -> Path:
        """``output_root``; a relative value is anchored at the repository root, not at the
        working directory, so runs always land under the ignored ``runs/``."""
        return anchor(self.output_root)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)


def read_yaml_config(path: Path | str) -> dict:
    """Read a YAML config file into a plain dictionary."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"config file {path} must contain a mapping at top level")
    return data


def merge_overrides(base: dict, overrides: dict | None) -> dict:
    """Merge *overrides* into *base*, recursing into nested mappings so that a single nested
    key (``--set sector.threshold=0.03``) keeps its siblings from the base file."""
    out = dict(base)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_overrides(out[key], value)
        else:
            out[key] = value
    return out


def load_config(
    path: Path | str | None = None,
    overrides: dict | None = None,
    env_file: Path | None = None,
) -> Config:
    """Build a :class:`Config` from a YAML base file, CLI overrides and the environment.

    Precedence (pydantic-settings): CLI overrides > YAML > ``DATASET_*`` variables / ``.env``
    > defaults. The YAML file is not expected to carry dataset paths, which stay machine-specific.
    """
    base = read_yaml_config(path) if path is not None else {}
    env_file = env_file or find_env_file()
    return Config.model_validate(
        {**merge_overrides(base, overrides), **({"_env_file": env_file} if env_file else {})}
    )


#: Fields of the retired configurations (the removed LR shapes and the old SmartCacheDataset
#: knobs that never came back) that :func:`config_from_stored` drops before validating. The two
#: executed few-shot notebooks read the checkpoints of those runs through ``load_run_config``,
#: and ``completed_run`` compares a stored configuration against the current one -- both must
#: tolerate the extra keys. The pool knobs ``cache_num``, ``replace_rate``,
#: ``num_init_workers`` and ``num_replace_workers`` are validated again as live fields.
RETIRED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "cache_rate",
        "runtime_cache",
        "scheduler",
    }
)


def config_from_stored(mapping: dict) -> Config:
    """Validate a configuration stored in a checkpoint of an older run.

    The keys of the retired fields are dropped first (they describe behaviour this
    repository no longer has); anything else must still be valid, so a stored
    configuration of a genuinely different run is rejected as it should be.
    """
    return Config.model_validate({k: v for k, v in mapping.items() if k not in RETIRED_CONFIG_KEYS})
