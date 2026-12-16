import json
import logging
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from monai.data import Dataset as MonaiDataset
from monai.transforms import ScaleIntensityRanged
from scipy.ndimage import binary_erosion

from echocg_osc import train as L
from echocg_osc.export import load_encoder, load_run_config
from echocg_osc.mimic_echo import build_dataset
from echocg_osc.models import VAE
from echocg_osc.train import (
    LrChain,
    Trainer,
    erode_mask,
    load_checkpoint,
    plot_reconstructions,
    prepare_batch_on_device,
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
def test_lr_chain_constant_inside_a_step_and_warms_up_in_step_1():
    chain = LrChain(
        steps=4,
        decay=0.1,
        patience=10,
        min_delta=1e-3,
        max_step_epochs=100,
        base_lr=1e-4,
        warmup_epochs=2,
    )
    assert chain.lr == pytest.approx(1e-4)
    steps_per_epoch = 10
    assert chain.lr_for(0, steps_per_epoch) == pytest.approx(5e-6)  # warm-up (0+1)/20
    assert chain.lr_for(19, steps_per_epoch) == pytest.approx(1e-4)  # last warm-up step
    assert chain.lr_for(20, steps_per_epoch) == pytest.approx(1e-4)  # warm-up done
    assert chain.lr_for(200, steps_per_epoch) == pytest.approx(1e-4)  # still step 0
    chain.step = 2
    assert chain.lr == pytest.approx(1e-6)
    assert chain.lr_for(0, steps_per_epoch) == pytest.approx(1e-6)  # warm-up only in step 1


def test_lr_chain_converges_by_patience_and_cap():
    chain = LrChain(
        steps=4, decay=0.1, patience=2, min_delta=0.01, max_step_epochs=100, base_lr=1e-4
    )
    assert chain.update(1.0, 1) is None  # first metric: always improvement
    assert chain.update(1.0, 2) is None  # no improvement yet (bad 1)
    assert chain.update(1.0, 3) == "converged"  # bad 2 == patience: the step ends
    assert chain.step == 1 and chain.history[0]["epochs"] == 3 and chain.history[0]["lr"] == 1e-4
    capped = LrChain(
        steps=4, decay=0.1, patience=10, min_delta=0.01, max_step_epochs=3, base_lr=1e-4
    )
    assert capped.update(1.0, 1) is None
    assert capped.update(1.0, 2) is None
    assert capped.update(1.0, 3) == "capped"
    assert capped.step == 1 and capped.history[0]["epochs"] == 3


def test_lr_chain_improvement_threshold_and_mirror():
    chain = LrChain(
        steps=4, decay=0.1, patience=3, min_delta=0.1, max_step_epochs=100, base_lr=1e-4
    )
    assert chain.update(1.0, 1) is None
    assert chain.update(0.995, 2) is None  # 0.5 % < 10 % min_delta: not an improvement
    assert chain.update(0.99, 3) is None  # still not, and patience not yet reached
    assert chain.update(0.89, 4) is None  # an 11 % improvement: the bad counter resets
    assert chain.update(0.89, 5) is None
    assert chain.update(0.89, 6) is None
    assert chain.update(0.89, 7) == "converged"  # patience without progress ends the step
    higher = LrChain(
        steps=1,
        decay=0.1,
        patience=1,
        min_delta=0.1,
        max_step_epochs=4,
        base_lr=1e-4,
        lower_is_better=False,
    )
    assert higher.update(0.5, 1) is None
    assert higher.update(0.9, 2) is None  # an 80 % gain: improvement, the step continues
    assert higher.update(0.9, 3) == "done"  # patience ends the last step without progress


def test_lr_chain_done_after_the_last_step_and_records_the_running_step():
    chain = LrChain(
        steps=2, decay=0.1, patience=1, min_delta=0.01, max_step_epochs=100, base_lr=1e-4
    )
    assert chain.update(1.0, 1) is None
    assert chain.update(1.5, 2) == "converged"
    assert chain.update(0.5, 3) is None  # step 1's first validation
    assert chain.update(0.4, 4) is None  # an improvement inside step 1
    assert chain.update(0.5, 5) == "done"  # patience reached after the LAST step
    assert chain.done and len(chain.history) == 2
    assert chain.record() == chain.history
    running = LrChain(
        steps=1, decay=0.1, patience=100, min_delta=0.01, max_step_epochs=3, base_lr=1e-4
    )
    running.update(1.0, 1)
    running.update(1.0, 2)
    assert running.record()[-1]["step"] == 0 and running.record()[-1]["epochs"] == 2
    assert running.update(1.0, 3) == "done"  # capped by max_step_epochs on the last step
    assert running.done and running.record() == running.history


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
    save_checkpoint(
        path,
        model.encoder,
        cfg,
        epoch=3,
        val_metrics={"val_elbo": 0.5},
        decoder_state=model.decoder.state_dict(),
    )
    payload = load_checkpoint(path)
    assert payload["epoch"] == 3 and payload["val_metrics"] == {"val_elbo": 0.5}
    assert payload["backbone"] == cfg.backbone and payload["latent_dim"] == cfg.latent_dim
    assert payload["stage"] == "vae" and "decoder_state" in payload
    assert "embed_head" not in payload and "parent" not in payload
    assert any(key.startswith("backbone.") for key in payload["encoder"])
    assert any(key.startswith("head.") for key in payload["encoder"])
    assert load_run_config(tmp_path) == cfg


def test_save_payload_is_atomic_and_loads(tmp_path):
    path = tmp_path / "checkpoints" / "last.pt"
    payload = {"step": 3, "weights": torch.arange(5), "nested": {"flags": [True, None]}}
    L.save_payload(path, payload)
    assert [p.name for p in path.parent.iterdir()] == ["last.pt"]  # no ``.tmp`` left behind
    loaded = load_checkpoint(path)  # weights_only=True accepts the payload
    assert loaded["step"] == 3 and loaded["nested"] == {"flags": [True, None]}
    assert torch.equal(loaded["weights"], torch.arange(5))
    L.save_payload(path, {"step": 4})  # overwrites in place
    assert load_checkpoint(path) == {"step": 4}
    assert not list(path.parent.glob("*.tmp"))


def test_run_paths_refuse_an_interrupted_run_unless_forced(make_cfg):
    cfg = make_cfg()
    root = cfg.output_root / "run-x"
    for name in (
        "checkpoints/last.pt",
        "recon/a.png",
        "metrics.jsonl",
        "final_eval.json",
        "train.log",
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("stale", encoding="utf-8")
    # an interrupted run is never discarded on one's own
    with pytest.raises(ValueError, match="interrupted run"):
        L.RunPaths.create(cfg, "run-x", dirs=("checkpoints", "recon"))
    assert (root / "metrics.jsonl").read_text(encoding="utf-8") == "stale"
    paths = L.RunPaths.create(cfg, "run-x", dirs=("checkpoints", "recon"), force=True)
    assert paths.checkpoints.is_dir() and paths.recon.is_dir()
    assert not paths.last.exists() and not (paths.recon / "a.png").exists()
    assert not paths.metrics.exists() and not paths.final_eval.exists()
    assert not paths.log.exists()  # the log of the discarded attempt goes with the rest
    paths.last.write_text("resume me", encoding="utf-8")
    paths.metrics.write_text("{}\n", encoding="utf-8")
    again = L.RunPaths.create(cfg, "run-x", dirs=("checkpoints", "recon"), resume=True)
    assert again.last.read_text(encoding="utf-8") == "resume me" and again.metrics.exists()
    paths.complete.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="completed run"):
        L.RunPaths.create(cfg, "run-x", dirs=("checkpoints", "recon"), resume=True)


def test_run_paths_clean_a_failed_setup_without_a_question(make_cfg):
    cfg = make_cfg()
    root = cfg.output_root / "failed-setup"
    root.mkdir(parents=True)
    (root / "config.yaml").write_text("seed: 0\n", encoding="utf-8")
    (root / "train.log").write_text("the pool check stopped the run\n", encoding="utf-8")
    paths = L.RunPaths.create(cfg, "failed-setup", dirs=("checkpoints", "recon"))
    assert not paths.log.exists()  # no record, nothing to keep


def test_run_names_stay_inside_the_run_root(make_cfg):
    cfg = make_cfg()
    for name in ("../escape", "nested/run", "C:\\elsewhere", "/elsewhere", "..", ""):
        with pytest.raises(ValueError, match="plain directory name|points outside"):
            L.RunPaths.create(cfg, name)
    assert not (cfg.runs_root.parent / "escape").exists()


def test_a_run_is_locked_while_a_trainer_holds_it(make_cfg):
    lock = L.RunPaths.create(make_cfg(), "locked").lock()
    other = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from echocg_osc.train import RunLock; RunLock(sys.argv[1]).acquire()",
            str(lock.path),
        ],
        capture_output=True,
        text=True,
    )
    assert other.returncode != 0 and "in use by another process" in other.stderr
    lock.release()
    L.RunPaths.create(make_cfg(), "locked").lock().release()  # free again in this process


def test_config_differences_and_completed_run(make_cfg):
    cfg = make_cfg()
    dumped = cfg.model_dump(mode="json")
    assert L.config_differences(dumped, dumped) == []
    changed = {
        **dumped,
        "lr": cfg.lr * 2,
        "sector": {**dumped["sector"], "threshold": 99.0},
    }
    assert L.config_differences(dumped, changed) == [
        f"lr: {cfg.lr} -> {cfg.lr * 2}",
        f"sector.threshold: {dumped['sector']['threshold']} -> 99.0",
    ]
    assert L.config_differences(dumped, {**dumped, "num_workers": 3}, L.EXECUTION_FIELDS) == []
    assert (
        L.config_differences(dumped, {**dumped, "cache_dir": "x"}, L.EXECUTION_FIELDS) == []
    )  # cache_dir is an execution field
    assert (
        L.config_differences(dumped, {**dumped, "tensorboard": True}, L.EXECUTION_FIELDS) == []
    )  # tensorboard is an execution field
    assert L.completed_run(cfg, "never-trained") is None
    paths = L.RunPaths.create(cfg, "finished")
    paths.config.write_text(cfg.to_yaml(), encoding="utf-8")  # what setup() writes
    paths.complete.write_text('{"run": "finished"}', encoding="utf-8")
    assert L.completed_run(cfg, "finished") == {"run": "finished"}
    assert L.completed_run(make_cfg(num_workers=3), "finished") == {"run": "finished"}
    with pytest.raises(ValueError, match="another configuration.*lr"):
        L.completed_run(make_cfg(lr=cfg.lr * 2), "finished")


def test_completed_run_tolerates_a_legacy_config_dump(make_cfg):
    """A completed run of the retired SmartCacheDataset era stays comparable: its stored
    config carries the truly retired fields (dropped before the leaf comparison) and the
    pool knobs of the old run, which are execution fields again and leave the comparison."""
    import yaml

    cfg = make_cfg()
    paths = L.RunPaths.create(cfg, "legacy")
    stored = {
        **cfg.model_dump(mode="json"),
        "cache_rate": 1.0,
        "scheduler": "cosine",
        "runtime_cache": False,
        "cache_num": 50000,
        "replace_rate": 0.1,
        "num_init_workers": 16,
        "num_replace_workers": 16,
    }
    paths.config.write_text(yaml.safe_dump(stored), encoding="utf-8")
    paths.complete.write_text('{"run": "legacy"}', encoding="utf-8")
    assert L.completed_run(cfg, "legacy") == {"run": "legacy"}
    with pytest.raises(ValueError, match="another configuration"):
        L.completed_run(make_cfg(lr=cfg.lr * 2), "legacy")


def test_logging_handlers_release_the_log_file(tmp_path):
    logger = logging.getLogger("echocg_osc.test_logging_release")
    handlers = L.configure_logging(logger, tmp_path / "train.log")
    logger.info("hello")
    assert len(logger.handlers) == 2 and not logger.propagate
    L.release_handlers(logger, handlers)
    assert "hello" in (tmp_path / "train.log").read_text(encoding="utf-8")
    assert logger.handlers == []
    (tmp_path / "train.log").unlink()  # the handle is closed: Windows lets the file go


# ----- training ---------------------------------------------------------------------------------
def test_fit_runs_two_epochs_and_writes_the_run_directory(trainer_factory, make_cfg):
    trainer = trainer_factory("smoke")
    summary = trainer.fit()
    root = trainer.paths.root
    assert summary["best_epoch"] in (1, 2) and np.isfinite(summary["best_val_elbo"])
    for name in (
        "config.yaml",
        "metrics.jsonl",
        "checkpoints/best.pt",
        "env.txt",
        "train.log",
    ):
        assert (root / name).is_file(), name
    assert not (root / "cache_hash.jsonl").exists()  # no smart-cache bookkeeping any more
    assert not (root / "tensorboard").exists()  # the code default is off (base.yaml turns it on)
    # best.pt is the VAE run's checkpoint; nothing reads a per-epoch last.pt, so none is written
    assert not (root / "checkpoints/last.pt").exists()
    complete = json.loads((root / "COMPLETE").read_text(encoding="utf-8"))
    assert complete["git_commit"] == L.git_commit()
    assert complete["final_lr"] == pytest.approx(make_cfg().lr)
    assert len(complete["steps"]) == 1  # the running step at a max_epochs stop
    assert complete["steps"][0]["lr"] == pytest.approx(make_cfg().lr)
    assert (root / "recon").is_dir() and any((root / "recon").glob("*.png"))
    metrics = _lines(root / "metrics.jsonl")
    assert [m["epoch"] for m in metrics] == [1, 2]
    assert all(np.isfinite(m["val_elbo"]) for m in metrics)
    assert all(m["step"] == 0 and m["step_epoch"] == e for e, m in enumerate(metrics, start=1))
    # 18 clips -> 18 windows per epoch, 4 batches of 4 with drop_last
    assert metrics[0]["train_windows"] == 16
    assert metrics[0]["val_frames"] == 4 * 2 * 3  # four val clips x 2 windows x 3 frames
    assert "val_active_dims" in metrics[0] and "val_proto_acc" not in metrics[0]  # no trusted val
    assert metrics[0]["lr"] == metrics[1]["lr"]  # constant inside a step (warm-up done)
    assert metrics[1]["bad_epochs"] == metrics[0]["bad_epochs"] + 1  # ELBO got worse
    env = (root / "env.txt").read_text(encoding="utf-8")
    assert "mask_source_train" in env and "dicom" in env and "cache_dir" in env


def test_persistent_cache_is_written_on_first_use_and_reused(trainer_factory, make_cfg):
    cfg = make_cfg()
    cache_root = cfg.cache_dir / "mimic-echo"
    trainer = trainer_factory("cached")
    trainer.fit()
    files = list(cache_root.rglob("*.pt"))
    assert files, "the first epoch must write the cache files"
    train_dir = next(p for p in cache_root.iterdir() if p.name.startswith("train-"))
    val_dir = next(p for p in cache_root.iterdir() if p.name.startswith("val-"))
    n_train = len(list(train_dir.glob("*.pt")))
    assert 0 < n_train <= 18 and len(list(val_dir.glob("*.pt"))) > 0
    # a second trainer over the same cache directories: the items are served from the files
    trainer2 = trainer_factory("cached-again")
    trainer2.setup()
    assert len(trainer2.train_dataset) == 18
    item = trainer2.train_dataset[0]
    assert item["image"].dtype == torch.uint8
    trainer2.close()


def test_fit_with_a_smart_cache_pool_reaches_complete(trainer_factory):
    """cache_num below the train split: the RAM pool wraps the persistent dataset, an epoch is
    pool-sized, the replacement thread runs (start / update_cache / shutdown)."""
    from echocg_osc.transforms import SmartPersistentClipDataset

    trainer = trainer_factory("smart-pool", cache_num=8)
    summary = trainer.fit()
    assert isinstance(trainer.train_dataset, SmartPersistentClipDataset)
    assert len(trainer.train_dataset) == 8  # an epoch is pool-sized, not split-sized
    assert len(trainer.train_loader) == 2  # batch_size 4 with drop_last
    assert not trainer.train_dataset.is_started()  # shutdown() stopped the replacement thread
    root = trainer.paths.root
    complete = json.loads((root / "COMPLETE").read_text(encoding="utf-8"))
    assert complete["epochs"] == 2 and summary["best_epoch"] in (1, 2)
    metrics = _lines(root / "metrics.jsonl")
    assert [m["epoch"] for m in metrics] == [1, 2]
    assert metrics[0]["train_windows"] == 8  # the pool-sized epoch: 8 windows, not the split's
    env = (root / "env.txt").read_text(encoding="utf-8")
    assert "mask_source_train" in env  # the wrapper delegates the counts


def test_tensorboard_flag_writes_the_epoch_scalars(trainer_factory):
    """tensorboard=true: every epoch's scalars land in <run>/tensorboard/, grouped train/ val/."""
    from tensorboard.backend.event_processing import event_accumulator

    trainer = trainer_factory("tb-run", tensorboard=True)
    trainer.fit()
    root = trainer.paths.root
    events = list((root / "tensorboard").glob("events.out.tfevents.*"))
    assert events and all(p.stat().st_size > 0 for p in events)
    acc = event_accumulator.EventAccumulator(str(root / "tensorboard"))
    acc.Reload()
    tags = set(acc.Tags()["scalars"])
    assert {"train/total", "train/data_wait_frac", "val/elbo", "val/active_dims", "lr"} <= tags
    elbo = acc.Scalars("val/elbo")
    assert [e.step for e in elbo] == [1, 2]  # against the epoch axis, one point per epoch
    assert all(math.isfinite(e.value) for e in elbo)


def test_limited_fast_run_trains_and_captures_validation_embeddings(trainer_factory):
    trainer = trainer_factory("limited", max_train_clips=6, max_val_clips=4)
    trainer.fit()
    assert len(trainer.raw_train) == 6 and len(trainer.raw_val) == 4
    metrics = _lines(trainer.paths.metrics)
    assert metrics[0]["train_windows"] == 4  # 6 clips -> 6 windows, one batch of 4 with drop_last
    assert metrics[0]["val_frames"] == 4 * 2 * 3
    assert trainer.val_embeddings is not None and trainer.val_labels is not None
    assert trainer.val_embeddings.shape == (8, trainer.cfg.latent_dim)  # 4 clips x 2 windows
    assert len(trainer.val_labels) == len(trainer.val_embeddings)
    assert {lbl for lbl in trainer.val_labels if lbl is not None} <= set(trainer.raw_val.classes)
    assert [trainer.val_dataset[i]["label"] for i in range(len(trainer.val_dataset))] == [
        e["label"] for e in trainer.raw_val.datalist
    ]


def test_no_cache_run_fits_end_to_end(trainer_factory):
    trainer = trainer_factory("nocache", cache_dir=None)
    trainer.fit()
    assert isinstance(trainer.train_dataset, MonaiDataset)
    assert not hasattr(trainer.train_dataset, "mask_sources")
    metrics = _lines(trainer.paths.metrics)
    # 18 clips -> 18 windows, 4 batches of 4 with drop_last
    assert metrics[0]["train_windows"] == 16
    assert metrics[0]["val_frames"] == 4 * 2 * 3
    assert trainer.val_embeddings is not None and trainer.val_labels is not None
    assert trainer.val_embeddings.shape == (8, trainer.cfg.latent_dim)


def test_val_limit_reduces_validation_and_keeps_alignment(trainer_factory):
    trainer = trainer_factory("val-limited", max_val_clips=2)
    trainer.fit()
    assert len(trainer.raw_val) == 2
    metrics = _lines(trainer.paths.metrics)
    assert metrics[0]["val_frames"] == 2 * 2 * 3
    assert trainer.val_embeddings is not None and trainer.val_labels is not None
    assert trainer.val_embeddings.shape == (4, trainer.cfg.latent_dim)
    assert len(trainer.val_labels) == len(trainer.val_embeddings)
    assert [trainer.val_dataset[i]["label"] for i in range(len(trainer.val_dataset))] == [
        e["label"] for e in trainer.raw_val.datalist
    ]


def test_final_full_eval_covers_the_whole_val_split(trainer_factory):
    trainer = trainer_factory("finale", max_val_clips=1, final_full_eval=True, max_epochs=2)
    summary = trainer.fit()
    assert len(trainer.raw_val) == 1  # training-time validation stays capped
    assert trainer.val_embeddings is not None  # the training-time state is restored
    final = json.loads(trainer.paths.final_eval.read_text(encoding="utf-8"))
    assert final["val_frames"] == 4 * 2 * 3  # the corpus's full val split (4 clips), k=3
    assert np.isfinite(final["val_elbo"]) and "val_active_dims" in final
    complete = json.loads((trainer.paths.root / "COMPLETE").read_text(encoding="utf-8"))
    assert complete["final_full_val_elbo"] == pytest.approx(final["val_elbo"])
    assert summary["final_full_val_elbo"] == pytest.approx(final["val_elbo"])
    assert "final full evaluation" in (trainer.paths.root / "train.log").read_text(encoding="utf-8")


def test_best_checkpoint_loads_as_an_encoder(trainer_factory):
    trainer = trainer_factory("smoke")
    trainer.fit()
    encoder, payload = load_encoder(trainer.paths.root, device="cpu")
    assert not encoder.training and encoder.latent_dim == 8 and encoder.in_features == 16
    with torch.no_grad():
        mu, logvar = encoder(torch.rand(2, 3, 224, 224))
    assert mu.shape == logvar.shape == (2, 8)
    assert payload["config"]["backbone"] == "tiny"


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
        seed=0,
    )
    val_dataset = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="val",
        frames_per_clip=3,
        with_mask=True,
        windows_per_clip=2,
        seed=0,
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


# ----- losses -----------------------------------------------------------------------------------
def _reference_ssim(a: np.ndarray, b: np.ndarray, win: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Independent implementation: reflect-padded Gaussian blur on float64 arrays."""
    import torch.nn.functional as F

    r = win // 2
    coords = np.arange(win) - r
    g = np.exp(-(coords**2) / (2 * sigma**2))
    g /= g.sum()
    kernel = torch.from_numpy(np.outer(g, g).astype(np.float32))[None, None]

    def blur(t):
        p = np.pad(t, r, mode="reflect").astype(np.float32)
        return F.conv2d(torch.from_numpy(p[None, None]), kernel)[0, 0].numpy().astype(np.float64)

    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = 0.01**2, 0.03**2
    mx, my = blur(a), blur(b)
    vx, vy, cov = blur(a * a) - mx * mx, blur(b * b) - my * my, blur(a * b) - mx * my
    return ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def test_ssim_is_one_for_identical_images_and_matches_a_reference():
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(3, 1, 40, 48, generator=generator)
    assert (L.ssim_map(x, x) - 1).abs().max() < 1e-5
    y = (x + 0.05 * torch.randn(x.shape, generator=generator)).clamp(0, 1)
    mine = L.ssim_map(x, y)[0, 0].numpy().astype(np.float64)
    ref = _reference_ssim(x[0, 0].numpy(), y[0, 0].numpy())
    interior = (slice(8, 32), slice(8, 40))
    assert np.abs(mine[interior] - ref[interior]).max() < 1e-5
    assert L.masked_ssim(x, x, torch.ones(3, 40, 48, dtype=torch.bool)).item() == pytest.approx(
        0.0, abs=1e-5
    )


def test_masked_ssim_ignores_distortion_outside_the_mask():
    generator = torch.Generator().manual_seed(1)
    x = torch.rand(3, 1, 40, 48, generator=generator)
    y = (x + 0.05 * torch.randn(x.shape, generator=generator)).clamp(0, 1)
    mask = torch.zeros(3, 40, 48, dtype=torch.bool)
    mask[:, 6:-6, 6:-6] = True
    eroded = torch.from_numpy(np.stack([binary_erosion(m, iterations=5) for m in mask.numpy()]))
    y2 = y.clone()
    y2[:, :, :6, :] = 1.0  # outside the (un-eroded) mask
    a = L.masked_ssim(x, y, eroded)
    b = L.masked_ssim(x, y2, eroded)
    assert torch.allclose(a, b, atol=1e-6)
    assert a.item() > 0.0  # the distortion inside the mask is still measured


def test_kl_matches_a_monte_carlo_estimate():
    generator = torch.Generator().manual_seed(2)
    mu = torch.randn(16, 8, generator=generator)
    logvar = 0.5 * torch.randn(16, 8, generator=generator)
    closed = L.kl_gaussian(mu, logvar).item()
    samples = 40000
    z = mu[:, None] + torch.exp(0.5 * logvar)[:, None] * torch.randn(
        16, samples, 8, generator=generator
    )
    diff = z - mu[:, None]
    log_q = -0.5 * (diff**2 / torch.exp(logvar)[:, None]).sum(-1) - 0.5 * (
        logvar.sum(-1)[:, None] + 8 * math.log(2 * math.pi)
    )
    log_p = -0.5 * (z**2).sum(-1) - 0.5 * 8 * math.log(2 * math.pi)
    estimate = (log_q - log_p).mean().item()
    assert closed == pytest.approx(estimate, abs=1e-2)
    assert L.kl_gaussian(mu, logvar).item() == pytest.approx(
        L.kl_per_dimension(mu, logvar).sum().item()
    )
    assert L.kl_per_dimension(mu, logvar).shape == (8,)
    assert L.kl_gaussian(torch.zeros(4, 3), torch.zeros(4, 3)).item() == 0.0


def test_masked_l1_ignores_errors_outside_the_mask_and_handles_empty_masks():
    generator = torch.Generator().manual_seed(3)
    x = torch.rand(3, 1, 8, 8, generator=generator)
    recon = (x + 0.1 * torch.rand(x.shape, generator=generator)).clamp(0, 1)
    mask = torch.zeros(3, 1, 8, 8, dtype=torch.bool)
    mask[:, :, 4:, 4:] = True
    corrupted = recon.clone()
    corrupted[:, :, :2, :] = 1.0
    inside = (x - recon).abs()[mask]
    assert L.masked_l1(x, recon, mask).item() == pytest.approx(inside.mean().item())
    assert torch.allclose(L.masked_l1(x, corrupted, mask), L.masked_l1(x, recon, mask))
    empty = torch.zeros_like(mask)
    assert L.masked_l1(x, recon, empty).item() == 0.0


def _model_output(n_frames: int = 6, size: int = 24, latent: int = 4):
    generator = torch.Generator().manual_seed(4)
    target = torch.rand(n_frames, 1, size, size, generator=generator)
    recon = (target + 0.05 * torch.randn(target.shape, generator=generator)).clamp(0, 1)
    mask = torch.rand(n_frames, size, size, generator=generator) > 0.3
    mu = torch.randn(n_frames, latent, generator=generator)
    logvar = 0.3 * torch.randn(n_frames, latent, generator=generator)
    return target, recon, mask, mu, logvar


def test_vae_loss_is_the_weighted_sum_of_its_terms():
    target, recon, mask, mu, logvar = _model_output()
    mask_eroded = erode_mask(mask, 11)
    breakdown, total = L.vae_loss(
        recon, target, mask, mask_eroded, mu, logvar, beta=1e-2, eta=0.5, ssim_window=11
    )
    l1, ssim, kl = float(breakdown.l1), float(breakdown.ssim), float(breakdown.kl)
    assert total.item() == pytest.approx(l1 + 0.5 * ssim + 1e-2 * kl)
    assert float(breakdown.rec) == pytest.approx(l1 + 0.5 * ssim)
    assert float(breakdown.total) == pytest.approx(total.item()) and not bool(breakdown.mask_empty)
    assert set(breakdown.as_dict()) == {"l1", "ssim", "kl", "rec", "total", "beta", "mask_empty"}


def test_vae_loss_is_identical_under_autocast_and_handles_empty_masks():
    target, recon, mask, mu, logvar = _model_output()
    mask_eroded = erode_mask(mask, 11)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_autocast, _ = L.vae_loss(recon, target, mask, mask_eroded, mu, logvar, beta=1e-3)
    plain, _ = L.vae_loss(recon, target, mask, mask_eroded, mu, logvar, beta=1e-3)
    assert under_autocast == plain
    empty = torch.zeros_like(mask)
    empty_breakdown, total = L.vae_loss(recon, target, empty, empty, mu, logvar, beta=1e-3)
    assert bool(empty_breakdown.mask_empty)
    assert float(empty_breakdown.l1) == float(empty_breakdown.ssim) == 0.0
    assert total.item() == pytest.approx(1e-3 * float(empty_breakdown.kl))
    with pytest.raises(ValueError, match="finite"):
        L.vae_loss(recon, target, mask, mask_eroded, mu, logvar, beta=math.nan)


def test_beta_schedule_and_active_dimensions():
    assert L.beta_at(0.0, 1e-3, 5) == 0.0
    assert L.beta_at(2.5, 1e-3, 5) == pytest.approx(5e-4)
    assert L.beta_at(9.0, 1e-3, 5) == 1e-3
    assert L.beta_at(0.0, 1e-3, 0) == 1e-3  # no warm-up
    generator = torch.Generator().manual_seed(5)
    assert L.active_dimensions(torch.randn(64, 8, generator=generator), torch.zeros(64, 8)) == 8
    assert L.active_dimensions(torch.zeros(64, 8), torch.zeros(64, 8)) == 0  # collapsed posterior


def test_gradient_flows_through_the_total():
    target, recon, mask, mu, logvar = _model_output()
    recon.requires_grad_(True)
    mu.requires_grad_(True)
    mask_eroded = erode_mask(mask, 11)
    _, total = L.vae_loss(recon, target, mask, mask_eroded, mu, logvar, beta=1e-3)
    total.backward()
    assert recon.grad is not None and mu.grad is not None and torch.isfinite(recon.grad).all()


# ----- batch preparation -------------------------------------------------------------------------
def test_erode_mask_keeps_pixels_far_from_the_boundary():
    block = torch.zeros(2, 20, 20, dtype=torch.bool)
    block[:, 5:16, 5:16] = True  # 11 x 11: exactly one 11x11 window fits
    eroded = erode_mask(block, 11)  # radius 5: only the centre survives
    assert eroded.dtype == torch.bool and eroded.shape == block.shape
    assert eroded.sum() == 2 and eroded[:, 10, 10].all()
    full = torch.ones(2, 20, 20, dtype=torch.bool)
    assert erode_mask(full, 11).all()  # nothing lies outside: the frame border is not a boundary
    with pytest.raises(ValueError):
        erode_mask(block, 10)


def _batch():
    generator = torch.Generator().manual_seed(0)
    image = torch.rand(2, 6, 8, 8, generator=generator)  # 2 clips x 2 windows x 3 frames
    mask = torch.zeros(2, 8, 8, dtype=torch.bool)
    mask[:, 1:7, 1:7] = True
    return {"image": image, "mask": mask, "label": torch.tensor([1, 2])}


def test_prepare_batch_on_device_shapes_and_normalisation():
    batch = _batch()
    mean, std = torch.tensor([0.5, 0.4, 0.3]), torch.tensor([0.25, 0.2, 0.15])
    prepared = prepare_batch_on_device(batch, mean, std, torch.device("cpu"), 3, k=3)
    assert prepared.x.shape == (12, 3, 8, 8) and prepared.target.shape == (12, 1, 8, 8)
    assert prepared.mask.shape == prepared.mask_eroded.shape == (4, 8, 8)
    assert prepared.labels == [1, 1, 2, 2] and prepared.n_clips == 2 and prepared.n_windows == 4
    assert torch.equal(prepared.target, batch["image"].reshape(12, 1, 8, 8))
    expected = (batch["image"][0, 0] - mean[0]) / std[0]
    assert torch.allclose(prepared.x[0, 0], expected)
    assert torch.allclose(prepared.x[0, 1], (batch["image"][0, 0] - mean[1]) / std[1])
    assert torch.equal(prepared.mask[0], prepared.mask[1])  # both windows share the clip mask
    assert not prepared.mask_eroded[:, 1:2].any()  # the border pixel is eroded away
    # frame-level masks line up with the target: one window's mask repeated for its K frames
    assert prepared.mask_frames.shape == (12, 8, 8)
    assert torch.equal(prepared.mask_frames[0], prepared.mask[0])
    assert torch.equal(prepared.mask_frames[3], prepared.mask[1])
    assert prepared.mask_eroded_frames.shape == (12, 8, 8) and prepared.k == 3


def test_prepare_batch_keeps_none_labels():
    batch = _batch()
    batch["label"] = [None, 2]
    prepared = prepare_batch_on_device(
        batch, torch.zeros(3), torch.ones(3), torch.device("cpu"), 3, k=3
    )
    assert prepared.labels == [None, None, 2, 2]
    with pytest.raises(ValueError, match="multiple of k"):
        prepare_batch_on_device(
            _batch(), torch.zeros(3), torch.ones(3), torch.device("cpu"), 3, k=4
        )


def test_prepare_batch_scales_a_uint8_batch_like_the_chain():
    """A train batch of uint8 windows is scaled on the device: the value ScaleIntensityRanged
    computes, for every byte."""
    scale = ScaleIntensityRanged(
        keys="image", a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True
    )
    bytes_ = torch.arange(256, dtype=torch.uint8).reshape(1, 256, 1, 1)
    assert torch.equal(scale({"image": bytes_})["image"].as_tensor(), bytes_.float() / 255.0)
    batch = _batch()
    batch["image"] = (batch["image"] * 255).to(torch.uint8)
    scaled = {**batch, "image": batch["image"].float() / 255.0}
    args = (torch.zeros(3), torch.ones(3), torch.device("cpu"), 3)
    want = prepare_batch_on_device(scaled, *args, k=3)
    got = prepare_batch_on_device(batch, *args, k=3)
    assert torch.equal(got.target, want.target) and torch.equal(got.x, want.x)
    assert torch.equal(got.mask, want.mask) and got.labels == want.labels


def test_prepare_batch_noise_is_train_only_and_seeded():
    """``noise=True`` adds the moderate Gaussian noise to the scaled frames before the
    normalisation; the default keeps batches bit-identical (validation)."""
    batch = _batch()
    args = (torch.zeros(3), torch.ones(3), torch.device("cpu"), 3)
    clean = prepare_batch_on_device(batch, *args, k=3, noise=True)  # prob gate: seeds differ
    assert torch.isfinite(clean.x).all()

    torch.manual_seed(0)
    noisy_a = prepare_batch_on_device(batch, *args, k=3, noise=True)
    torch.manual_seed(0)
    noisy_b = prepare_batch_on_device(batch, *args, k=3, noise=True)
    deterministic = prepare_batch_on_device(batch, *args, k=3)
    assert torch.isfinite(noisy_a.x).all()
    diff_a = (noisy_a.x - deterministic.x).abs().max().item()
    diff_b = (noisy_b.x - deterministic.x).abs().max().item()
    if diff_a > 0:  # the 0.5 probability gate fired for this seed
        assert diff_a == diff_b  # the same seed draws the same noise
        assert diff_a < 0.05 * 3  # moderate: well below the normalisation scale
    assert noisy_a.labels == deterministic.labels and torch.equal(noisy_a.mask, deterministic.mask)
