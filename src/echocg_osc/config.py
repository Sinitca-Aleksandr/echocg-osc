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


class Scheduler(StrEnum):
    """Shape of the learning rate of regime (a) after the warm-up (``make_scheduler``)."""

    COSINE = "cosine"
    LINEAR = "linear"
    CONSTANT = "constant"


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


class GanConfig(BaseModel):
    """Hyperparameters of the progressive GAN with the cardiac-cycle constraint (``train-gan``).

    The number of cycle frames (nine: eight phase steps and the closing frame) is a constant of
    :mod:`echocg_osc.cine`, not a field: the losses are written against it. A training step
    may take fewer of them from each clip (``frames_per_clip``, with the cycle loss off) and
    so hold more clips: the nine frames of one clip share the view, the patient and the probe,
    and a batch of sixteen clips is sixteen scenes to every BatchNorm of the run.
    """

    model_config = {"extra": "forbid"}

    resolutions: tuple[int, ...] = (14, 28, 56, 112, 224)  # generator / discriminator levels
    widths: tuple[int, ...] = (256, 128, 64, 32, 16)  # channels per resolution, low to high
    batch_clips: int = Field(16, ge=1)  # clips per training step
    frames_per_clip: int = Field(9, ge=1, le=9)  # of a clip's cycle frames, drawn at random
    val_batch_clips: int = Field(16, ge=1)  # clips per validation batch, nine frames each
    steps_fade: int = Field(4000, ge=1)  # optimizer steps of a fade-in segment
    steps_stab: int = Field(7000, ge=1)  # optimizer steps of a stabilisation segment
    lambda_cycle: float = Field(1.0, ge=0.0)  # weight of the cycle loss in the encoder loss
    l2_embed: bool = Field(False)  # the frame embedding on the unit sphere (Encoder(embed_l2=True))
    lambda_l1: float = Field(
        0.0, ge=0.0
    )  # auxiliary L1 (encoder input against generator output); 0 = off
    clip_non_mse: float | None = Field(
        None, ge=0.0
    )  # cap on the adversarial and cycle terms; None = off
    balance_grads: float | None = Field(
        None, gt=0.0
    )  # their gradient towards the embedding at most kappa x the reconstruction's; None = off
    enc_gen_rounds: int = Field(2, ge=1)  # encoder + generator rounds per discriminator step
    gan_loss: Literal["bce", "hinge"] = "bce"  # the adversarial loss: BCE with logits or hinge
    upsample_previous: Literal["nearest", "bilinear"] = (
        "nearest"  # fade-in: how the previous head's image is doubled
    )
    freeze_old_steps: int = Field(
        0, ge=0
    )  # steps from the start of a level with G's blocks of the previous levels frozen
    grad_clip_g: float | None = Field(None, gt=0.0)  # norm G's gradient is clipped at; None = off
    lr_generator: float = Field(2.0e-4, gt=0.0)  # generator: the rate a level settles to
    lr_discriminator: float = Field(2.0e-4, gt=0.0)
    lr_generator_peak: float | None = Field(
        None, gt=0.0
    )  # generator: the rate every level starts with; None = one constant rate
    lr_decay: Literal["none", "cosine", "linear"] = (
        "none"  # from the peak to lr_generator over a stabilisation
    )
    lr_warmup: int = Field(
        0, ge=0
    )  # steps at the start of a level over which G rises to the peak; 0 = starts there
    adam_betas: tuple[float, float] = (0.5, 0.999)  # Adam betas of G and D
    val_every: int = Field(500, ge=1)  # steps between two monitoring records
    default_heart_rate: float = Field(65.0, ge=20.0, le=250.0)  # bpm, when the header is unusable
    default_fps: float = Field(30.0, gt=0.0)  # when neither FrameTime nor CineRate is usable
    timing_workers: int = Field(16, ge=1)  # threads of the header audit
    # how nine frames are gathered per clip. buffer: the cycle is gathered from the cached clip
    # in the collate and scaled on the device (1 ms per batch against 79 ms for chain, which does
    # it per clip on the training thread: a full run waited 36-66 % of its steps with chain)
    sampling: Literal["chain", "buffer"] = "buffer"
    val_fewshot: bool = True  # few-shot accuracy at the end of every segment

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if len(self.resolutions) != len(self.widths) or len(self.resolutions) < 2:
            raise ValueError("resolutions and widths must share one length of at least 2")
        if any(
            b != 2 * a for a, b in zip(self.resolutions[:-1], self.resolutions[1:], strict=True)
        ):
            raise ValueError("each resolution must be twice the previous one")
        if self.lambda_cycle > 0.0 and self.frames_per_clip < 9:
            raise ValueError(
                "the cycle loss needs the nine frames of a clip: frames_per_clip = 9, or "
                "lambda_cycle = 0"
            )
        return self


class Config(DatasetPaths, BaseSettings):
    """All hyperparameters of one training run (regime a: plain VAE)."""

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
    latent_dim: int = Field(128, ge=1)

    # loss
    beta: float = Field(1.0e-3, ge=0.0)
    kl_warmup_epochs: int = Field(5, ge=0)
    eta: float = Field(1.0, ge=0.0)
    ssim_window: int = Field(11, ge=3)

    # optimisation
    batch_size: int = Field(64, ge=1)
    lr: float = Field(1.0e-4, gt=0.0)
    weight_decay: float = Field(1.0e-4, ge=0.0)
    max_epochs: int = Field(50, ge=1)
    amp: bool = True
    amp_dtype: AmpDtype = AmpDtype.BFLOAT16
    scheduler: Scheduler = Scheduler.COSINE
    warmup_epochs: int = Field(5, ge=0)
    grad_clip: float = Field(1.0, gt=0.0)

    # MONAI cache dataset / DataLoader (the cache holds whole preprocessed clips)
    num_workers: int = Field(0, ge=0)  # DataLoader processes: must be 0 on Windows (spawn)
    cache_rate: float = Field(1.0, ge=0.0, le=1.0)  # CacheDataset fraction; 0 = no cache at all
    runtime_cache: bool = Field(False)  # fill the cache in background threads (no preflight block)
    cache_num: int = Field(50000, ge=1)  # SmartCacheDataset: clips kept in memory
    replace_rate: float = Field(0.0, ge=0.0, le=1.0)  # > 0 selects SmartCacheDataset
    num_init_workers: int = Field(16, ge=1)  # threads filling the cache
    num_replace_workers: int = Field(16, ge=1)

    # clip store (echocg_osc.clipstore): decoded clips kept on disk for the next run
    clip_store_dir: Path | None = None  # directory of the stores; None = decode again every run
    clip_store_max_gb: float | None = Field(None, gt=0.0)  # stop writing past this size

    # sector / artefacts
    sector: SectorConfig = SectorConfig()
    paths: PathsConfig = PathsConfig()
    output_root: Path = Path("runs")
    gan: GanConfig = GanConfig()  # read by train-gan only; absent in VAE checkpoints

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
        if self.gan.resolutions[-1] != self.spatial_size[0]:
            raise ValueError("the last gan resolution must equal spatial_size")
        if self.k < 1:
            raise ValueError("k must be positive")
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
