"""Training configuration: YAML base file, env variables for dataset paths and CLI overrides."""

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from echocg_osc.settings import DatasetPaths, find_env_file

Decoders = Literal["D1", "D2", "D3"]


class Scheduler(StrEnum):
    COSINE = "cosine"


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
    prob_threshold: float = Field(0.9, ge=0.0, le=1.0)  # ECHOVIEW confidence of a trusted label
    seed: int = Field(0, ge=0)
    split_seed: int = Field(0, ge=0)
    val_fraction: float = Field(0.2, gt=0.0, lt=1.0)
    val_windows_per_clip: int = Field(4, ge=1)  # per-epoch validation control
    eval_windows_per_clip: int = Field(16, ge=1)  # export / offline evaluation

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
    cache_rate: float = Field(1.0, gt=0.0, le=1.0)  # CacheDataset: fraction of clips cached
    cache_num: int = Field(50000, ge=1)  # SmartCacheDataset: clips kept in memory
    replace_rate: float = Field(0.0, ge=0.0, le=1.0)  # > 0 selects SmartCacheDataset
    num_init_workers: int = Field(16, ge=1)  # threads filling the cache
    num_replace_workers: int = Field(16, ge=1)
    windows_per_epoch: int = Field(50000, ge=1)  # random windows drawn per epoch (train)

    # sector / artefacts
    sector: SectorConfig = SectorConfig()
    paths: PathsConfig = PathsConfig()
    output_root: Path = Path("runs")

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
        return self.paths.splits / "mimic-nine-view"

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
