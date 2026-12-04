"""Shared fixtures: a synthetic corpus, its split manifests, a tiny CNN backbone, a test config."""

from pathlib import Path

import pytest
import torch
from torch import nn

from echocg_osc.config import Config
from echocg_osc.data.echoview_csv import load_echoview
from echocg_osc.data.splits import SPLIT_NAME, build_split_manifests
from echocg_osc.models.backbones import register_backbones
from echocg_osc.settings import load_settings
from tests.helpers import build_corpus


class TinyCNN(nn.Module):
    """Two strided convolutions and global average pooling: [N, 3, S, S] -> [N, out_features]."""

    def __init__(self, width: int = 8, out_features: int = 16) -> None:
        super().__init__()
        self.num_features = out_features
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(width, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x).flatten(1))


@pytest.fixture(scope="session")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """DICOM tree + ECHOVIEW CSV + study list for every clip of ``tests.helpers.CLIP_SPECS``."""
    return build_corpus(tmp_path_factory.mktemp("corpus"))


@pytest.fixture(scope="session")
def split_dir(corpus, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Patient-level split manifests of the synthetic corpus (``data/splits/mimic-nine-view``)."""
    directory = tmp_path_factory.mktemp("splits") / "splits" / SPLIT_NAME
    clips = load_echoview(corpus["csv"], corpus["study_list"])
    build_split_manifests(clips, directory, split_seed=0, val_fraction=0.2)
    return directory


@pytest.fixture
def tiny_backbone():
    """Register a tiny CNN under the name ``tiny`` for the duration of a test."""
    with register_backbones(tiny=lambda pretrained: TinyCNN()):
        yield


@pytest.fixture
def settings_env(corpus, monkeypatch) -> dict:
    """Point the ``DATASET_*`` environment variables at the synthetic corpus."""
    monkeypatch.setenv("DATASET_MIMIC_IV_ECHO_PATH", str(corpus["mimic_root"]))
    monkeypatch.setenv("DATASET_ECHO_VIEW_PATH", str(corpus["csv"].parent))
    return load_settings(env_file=corpus["csv"].parent / "absent.env")


def make_config(tmp_path: Path, splits: Path, **overrides) -> Config:
    """A small, CPU-only configuration suitable for smoke tests."""
    base = {
        "backbone": "tiny",
        "pretrained": False,
        "amp": False,
        "amp_dtype": "float32",
        "paths": {"splits": splits},
        "output_root": tmp_path / "runs",
        "cache_rate": 1.0,
        "cache_num": 6,
        "replace_rate": 0.0,
        "num_init_workers": 2,
        "num_replace_workers": 2,
        "windows_per_epoch": 12,
        "batch_size": 4,
        "num_workers": 0,
        "max_epochs": 2,
        "warmup_epochs": 1,
        "kl_warmup_epochs": 1,
        "decoder": "D1",
        "latent_dim": 8,
        "val_windows_per_clip": 2,
        "_env_file": None,
    }
    base.update(overrides)
    return Config.model_validate(base)


@pytest.fixture
def make_cfg(tmp_path, split_dir):
    def _make(**overrides) -> Config:
        return make_config(tmp_path, split_dir.parents[1], **overrides)

    return _make
