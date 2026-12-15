"""Shared fixtures: a synthetic corpus, its split manifests, a tiny CNN backbone, a test config."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn

from echocg_osc.config import Config
from echocg_osc.mimic_echo import default_checksums_path, default_index_path, scan_dicom_index
from echocg_osc.models import register_backbones
from echocg_osc.splits import SPLIT_NAME, build_split_manifests, load_echoview
from tests.helpers import build_corpus, write_clip, write_echoview_csv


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
        "cache_dir": tmp_path / "cache",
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


# ----- corpus for the embedding stages (several labelled clips per class) -----------------------
EMBED_CLASSES: tuple[str, ...] = ("a2c", "a4c", "plax_plax", "psax_mv")


def build_embed_corpus(root: Path) -> dict:
    """A six-subject corpus with one clip per class per subject: every class has several
    labelled clips in the train split (the triplet sampler needs >= 2 per class)."""
    specs = [
        dict(
            subject=subject,
            study=subject,
            seq=j + 1,
            n_frames=10 + 2 * j,
            hw=(32, 40),
            label=cls,
            photometric="MONOCHROME2",
            bits=8,
            shape="sector",
            regions=True,
        )
        for subject in range(200001, 200007)
        for j, cls in enumerate(EMBED_CLASSES)
    ]
    for spec in specs:
        write_clip(spec, root)
    clips = pd.DataFrame(
        [
            {
                "subject": s["subject"],
                "study": s["study"],
                "seq": s["seq"],
                "image": f"{s['study']}_{s['seq']:04d}.dcm",
                "label": s["label"],
            }
            for s in specs
        ]
    )
    csv = write_echoview_csv(
        clips, root.parent / "echoview" / "MIMIC_ECHO_View_Classifications.csv", seed=1
    )
    study_list = root / "echo-study-list.csv"
    pd.DataFrame(
        sorted({(s["study"], s["subject"]) for s in specs}),
        columns=["study_id", "subject_id"],
    ).to_csv(study_list, index=False)
    return {"mimic_root": root, "csv": csv, "study_list": study_list, "clips": clips}


@pytest.fixture(scope="session")
def tiny_registered():
    """The tiny backbone for session-scoped fixtures (tests that need it per-function use
    the ``tiny_backbone`` fixture from test_train.py's module)."""
    with register_backbones(tiny=lambda pretrained: TinyCNN()):
        yield


@pytest.fixture(scope="session")
def embed_corpus(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return build_embed_corpus(tmp_path_factory.mktemp("embed-corpus") / "mimic")


@pytest.fixture(scope="session")
def embed_split_dir(embed_corpus, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Split manifests of the embedding corpus (one val subject, five train subjects)."""
    directory = tmp_path_factory.mktemp("embed-splits") / "splits" / SPLIT_NAME
    clips = load_echoview(embed_corpus["csv"], embed_corpus["study_list"])
    build_split_manifests(clips, directory, split_seed=0, val_fraction=1.0 / 6)
    build_index(embed_corpus["mimic_root"], directory)
    return directory


@pytest.fixture(scope="session")
def embed_env(embed_corpus, embed_split_dir, tmp_path_factory: pytest.TempPathFactory):
    """Config factory and stage-1 trainer for the embedding-stage tests (session-scoped so
    the parent runs are trained once)."""
    out_root = tmp_path_factory.mktemp("embed-runs")

    def make_cfg(**overrides) -> Config:
        base = {
            "backbone": "tiny",
            "pretrained": False,
            "amp": False,
            "amp_dtype": "float32",
            "paths": {"splits": embed_split_dir.parents[1]},
            "output_root": out_root,
            "cache_dir": tmp_path_factory.mktemp("embed-cache"),
            "batch_size": 8,
            "num_workers": 0,
            "max_epochs": 2,
            "warmup_epochs": 0,
            "kl_warmup_epochs": 0,
            "decoder": "D1",
            "latent_dim": 8,
            "val_windows_per_clip": 2,
            "prob_threshold": 0.1,  # every synthetic label is trusted
            "patience": 1,
            "max_step_epochs": 1,
            "embed": {
                "head": "linear",
                "embed_dim": 8,
                "margin": 0.2,
                "classes_per_batch": 2,
                "samples_per_class": 2,
                "joint_epochs": 1,
            },
            "_env_file": None,
        }
        base.update(overrides)
        return Config.model_validate(base)

    def train_vae(name: str, **overrides):
        from echocg_osc.train import Trainer

        trainer = Trainer(
            make_cfg(**overrides),
            name,
            data_root=embed_corpus["mimic_root"],
            split_dir=embed_split_dir,
            device="cpu",
        )
        trainer.fit()
        return trainer

    return {
        "make_cfg": make_cfg,
        "train_vae": train_vae,
        "out_root": out_root,
        "root": embed_corpus["mimic_root"],
        "split_dir": embed_split_dir,
    }
