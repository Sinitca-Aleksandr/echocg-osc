"""Shared fixtures: a synthetic corpus, its split manifests, a tiny CNN backbone, a test config."""

from pathlib import Path

import pytest
import torch
from torch import nn

from echocg_osc.config import Config
from echocg_osc.mimic_echo import default_checksums_path, default_index_path, scan_dicom_index
from echocg_osc.models import register_backbones
from echocg_osc.splits import SPLIT_NAME, build_split_manifests, load_echoview
from tests.helpers import build_corpus, build_cycle_corpus


def build_index(root: Path, split_dir: Path) -> Path:
    """The DICOM index of a test corpus: the explicit build a fresh machine needs as well.

    Nothing scans the corpus on one's own any more (``scan_dicom_index`` refuses a missing
    cache), so a corpus that did not get its index here needs ``build=True`` in the test.
    """
    path = default_index_path(split_dir, root)
    scan_dicom_index(
        root, path, build=True, checksum_cache_path=default_checksums_path(split_dir, root)
    )
    return path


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
    """Patient-level split manifests of the synthetic corpus (``data/splits/mimic-echoview``)."""
    directory = tmp_path_factory.mktemp("splits") / "splits" / SPLIT_NAME
    clips = load_echoview(corpus["csv"], corpus["study_list"])
    build_split_manifests(clips, directory, split_seed=0, val_fraction=0.2)
    build_index(corpus["mimic_root"], directory)
    return directory


@pytest.fixture(scope="session")
def cycle_corpus(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """DICOM tree + ECHOVIEW CSV + study list of every clip of ``CYCLE_CLIP_SPECS``."""
    return build_cycle_corpus(tmp_path_factory.mktemp("cycle-corpus"))


@pytest.fixture(scope="session")
def cycle_split_dir(cycle_corpus, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Split manifests of the cycle corpus: subject ``10000013`` is the only validation subject."""
    directory = tmp_path_factory.mktemp("cycle-splits") / "splits" / SPLIT_NAME
    clips = load_echoview(cycle_corpus["csv"], cycle_corpus["study_list"])
    build_split_manifests(clips, directory, split_seed=0, val_fraction=0.2)
    build_index(cycle_corpus["mimic_root"], directory)
    return directory


@pytest.fixture
def tiny_backbone():
    """Register a tiny CNN under the name ``tiny`` for the duration of a test."""
    with register_backbones(tiny=lambda pretrained: TinyCNN()):
        yield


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


def make_gan_config(tmp_path: Path, splits: Path, **overrides) -> Config:
    """A small, CPU-only ``train-gan`` configuration over the cycle corpus.

    Keys with a dot (``gan.steps_fade``) override one field of the ``gan`` section.
    """
    base = {
        "backbone": "tiny",
        "pretrained": False,
        "amp": False,
        "amp_dtype": "float32",
        "spatial_size": (32, 32),
        "latent_dim": 8,
        "label_space": "echoview",
        "prob_threshold": 0.9,
        "paths": {"splits": splits},
        "output_root": tmp_path / "runs",
        "cache_rate": 1.0,
        "cache_num": 6,
        "replace_rate": 0.25,
        "num_init_workers": 2,
        "num_replace_workers": 2,
        "num_workers": 0,
        "eval_windows_per_clip": 1,
        "gan": {
            "resolutions": [8, 16, 32],
            "widths": [8, 4, 2],
            "batch_clips": 2,
            "steps_fade": 2,
            "steps_stab": 3,
            "val_every": 4,
            "timing_workers": 2,
            "val_fewshot": False,
        },
        "_env_file": None,
    }
    for key, value in overrides.items():
        if key.startswith("gan."):
            base["gan"][key.removeprefix("gan.")] = value
        else:
            base[key] = value
    return Config.model_validate(base)


@pytest.fixture
def make_gan_cfg(tmp_path, cycle_split_dir):
    def _make(**overrides) -> Config:
        return make_gan_config(tmp_path, cycle_split_dir.parent, **overrides)

    return _make
