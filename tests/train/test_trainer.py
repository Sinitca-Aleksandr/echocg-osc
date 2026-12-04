import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from monai.data import SmartCacheDataset

from echocg_osc.data.mimic_echo import build_dataset
from echocg_osc.models.vae import VAE
from echocg_osc.train.runtime import load_encoder, load_run_config
from echocg_osc.train.trainer import (
    Trainer,
    load_checkpoint,
    lr_scale,
    plot_reconstructions,
    prototype_accuracy,
    save_checkpoint,
    select_recon_clips,
)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def trainer_factory(corpus, split_dir, make_cfg, tiny_backbone):
    def _make(name: str, *, model=None, train_dataset=None, val_dataset=None, **overrides):
        cfg = make_cfg(**overrides)
        return Trainer(
            cfg,
            name,
            data_root=corpus["mimic_root"],
            split_dir=split_dir,
            device="cpu",
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
        )

    return _make


# ----- pure helpers -----------------------------------------------------------------------------
def test_lr_scale_warms_up_then_decays():
    assert lr_scale(0, 10, 100) == pytest.approx(0.1)
    assert lr_scale(10, 10, 100) == pytest.approx(1.0)
    assert lr_scale(100, 10, 100) == pytest.approx(0.0)
    values = [lr_scale(step, 10, 100) for step in range(10, 101)]
    assert all(a >= b for a, b in zip(values, values[1:], strict=False))


def test_select_recon_clips_picks_the_most_confident_clip_per_view():
    entries = [
        {"view": "a4c", "confidence": 0.5, "image": "a.dcm"},
        {"view": "a4c", "confidence": 0.9, "image": "b.dcm"},
        {"view": "plax", "confidence": 0.7, "image": "c.dcm"},
        {"view": "", "confidence": 0.99, "image": "d.dcm"},
    ]
    assert select_recon_clips(entries) == [1, 2]  # canonical class order: a4c before plax
    assert select_recon_clips([]) == []


def test_prototype_accuracy_on_separated_and_mixed_clusters():
    embeddings = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    accuracy, counts = prototype_accuracy(embeddings, np.array(["a", "a", "b", "b"]))
    assert accuracy == 1.0 and counts == {"a": 2, "b": 2}
    mixed, _ = prototype_accuracy(np.zeros((4, 2)), np.array(["a", "b", "a", "b"]))
    assert mixed == 0.5
    single, counts = prototype_accuracy(embeddings, np.array(["a", "a", "a", "a"]))
    assert np.isnan(single) and counts == {"a": 4}


def test_plot_reconstructions_writes_a_grid(tmp_path):
    target = torch.rand(9, 1, 32, 32)
    mask = torch.ones(9, 32, 32, dtype=torch.bool)
    plot_reconstructions(tmp_path / "grid.png", target, target * 0.9, mask, ["v"] * 9)
    assert (tmp_path / "grid.png").stat().st_size > 0


def test_checkpoint_round_trip(tmp_path, make_cfg, tiny_backbone):
    cfg = make_cfg()
    model = VAE(cfg.backbone, cfg.latent_dim, cfg.decoder, cfg.pretrained, cfg.size)
    (tmp_path / "checkpoints").mkdir()
    path = tmp_path / "checkpoints" / "best.pt"
    save_checkpoint(path, model, cfg, epoch=3, val_metrics={"val_elbo": 0.5})
    payload = load_checkpoint(path)
    assert payload["epoch"] == 3 and payload["val_metrics"] == {"val_elbo": 0.5}
    assert payload["backbone"] == cfg.backbone and payload["latent_dim"] == cfg.latent_dim
    assert any(key.startswith("backbone.") for key in payload["encoder"])
    assert any(key.startswith("head.") for key in payload["encoder"])
    assert "decoder_state" in payload and load_run_config(tmp_path) == cfg


# ----- training ---------------------------------------------------------------------------------
def test_fit_runs_two_epochs_and_writes_the_run_directory(trainer_factory):
    trainer = trainer_factory("smoke")
    summary = trainer.fit()
    root = trainer.paths.root
    assert summary["best_epoch"] in (1, 2) and np.isfinite(summary["best_val_elbo"])
    for name in (
        "config.yaml",
        "metrics.jsonl",
        "cache_hash.jsonl",
        "checkpoints/best.pt",
        "checkpoints/last.pt",
        "env.txt",
        "train.log",
    ):
        assert (root / name).is_file(), name
    assert (root / "recon").is_dir() and any((root / "recon").glob("*.png"))
    metrics = _lines(root / "metrics.jsonl")
    assert [m["epoch"] for m in metrics] == [1, 2]
    assert all(np.isfinite(m["val_elbo"]) for m in metrics)
    # windows_per_epoch=12 -> 9 clips x 2 repeats = 18 windows, 4 batches of 4 with drop_last
    assert metrics[0]["train_windows"] == 16
    assert metrics[0]["val_frames"] == 1 * 2 * 3  # one validation clip x 2 windows x 3 frames
    assert "val_active_dims" in metrics[0] and "val_proto_acc" not in metrics[0]  # one view only
    assert metrics[1]["lr"] < metrics[0]["lr"]  # cosine decay after the one-epoch warm-up
    cache = _lines(root / "cache_hash.jsonl")
    assert [c["n_items"] for c in cache] == [9, 9]
    assert cache[0]["n_new"] is None and cache[1]["n_new"] == 0
    env = (root / "env.txt").read_text(encoding="utf-8")
    assert "mask_source_train" in env and "dicom" in env


def test_best_checkpoint_loads_as_an_encoder(trainer_factory):
    trainer = trainer_factory("smoke")
    trainer.fit()
    encoder, payload = load_encoder(trainer.paths.root, device="cpu")
    assert not encoder.training and encoder.latent_dim == 8 and encoder.in_features == 16
    with torch.no_grad():
        mu, logvar = encoder(torch.rand(2, 3, 224, 224))
    assert mu.shape == logvar.shape == (2, 8)
    assert payload["config"]["backbone"] == "tiny"


def test_smart_cache_dataset_is_driven_by_the_trainer(trainer_factory):
    trainer = trainer_factory("smart", replace_rate=0.34, cache_num=6)
    trainer.fit()
    assert isinstance(trainer.cache_base, SmartCacheDataset)
    assert not trainer.cache_base.is_started()  # shut down at the end
    cache = _lines(trainer.paths.cache_hash)
    assert [c["n_items"] for c in cache] == [6, 6]
    assert cache[1]["n_new"] == 3  # ceil(6 * 0.34) clips swapped after the first epoch
    metrics = _lines(trainer.paths.metrics)
    assert metrics[0]["train_windows"] == 12  # 6 cached clips x 2 repeats, 3 batches of 4


def test_validation_is_identical_across_accesses(trainer_factory):
    trainer = trainer_factory("val")
    trainer.setup()
    first, again = trainer.val_dataset[0], trainer.val_dataset[0]
    assert torch.equal(first["image"], again["image"]) and torch.equal(first["mask"], again["mask"])
    trainer.close()


def test_given_model_and_datasets_are_used(trainer_factory, corpus, split_dir, tiny_backbone):
    model = VAE("tiny", 8, "D1", False, 224)
    train_dataset = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="train",
        frames_per_clip=3,
        with_mask=True,
        augment=False,
        repeats=2,
        seed=0,
        num_workers=2,
    )
    val_dataset = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="val",
        frames_per_clip=3,
        with_mask=True,
        windows_per_clip=2,
        seed=0,
        num_workers=2,
    )
    trainer = trainer_factory(
        "given", model=model, train_dataset=train_dataset, val_dataset=val_dataset
    )
    summary = trainer.fit()
    assert trainer.model is model and trainer.train_dataset is train_dataset
    assert trainer.val_dataset is val_dataset and summary["last_epoch"] == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific guard")
def test_loader_workers_are_rejected_on_windows(make_cfg):
    cfg = make_cfg(num_workers=1)
    with pytest.raises(ValueError, match="num_workers must be 0"):
        Trainer(cfg, "workers", data_root=".", device="cpu")
