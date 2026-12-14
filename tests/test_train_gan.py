import copy
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from monai.data import SmartCacheDataset

from echocg_osc import cine
from echocg_osc import gan as G
from echocg_osc import train as T
from echocg_osc import train_gan as Q
from echocg_osc import transforms as X
from echocg_osc.export import load_encoder, load_run_config
from echocg_osc.mimic_echo import MimicEchoDataset, build_cycle_dataset
from tests.conftest import make_gan_config

SEGMENT_FILES = [
    "seg01-8-stab.pt",
    "seg02-16-fade.pt",
    "seg03-16-stab.pt",
    "seg04-32-fade.pt",
    "seg05-32-stab.pt",
]
TERMS = (
    "l_d",
    "l_g",
    "l_e",
    "l_rec",
    "l1",
    "cycle",
    "cycle_plane",
    "cycle_radius",
    "cycle_angle",
    "cycle_close",
    "adv_e",
    "adv_g",
    "scale_adv_e",
    "scale_cycle",
    "grad_e",
    "grad_g",
    "grad_d",
    "d_acc_real",
    "d_acc_fake",
)


class Stopped(Exception):
    """Raised by the tests to interrupt a run from inside ``train_step``."""


TRAINER_ONLY = (
    "resume",
    "force",
    "train_dataset",
    "val_dataset",
    "fewshot_support",
    "fewshot_queries",
)


@pytest.fixture
def gan_factory(cycle_corpus, cycle_split_dir, tiny_backbone):
    """CPU trainers over the cycle corpus with the tiny backbone.

    Overrides name config fields, except the trainer arguments ``resume``, ``train_dataset``,
    ``val_dataset``, ``fewshot_support`` and ``fewshot_queries``.
    """

    def _make(tmp_path, name="gan-test", **overrides):
        cfg = make_gan_config(
            tmp_path,
            cycle_split_dir.parent,
            **{k: v for k, v in overrides.items() if k not in TRAINER_ONLY},
        )
        return Q.GanTrainer(
            cfg,
            name,
            data_root=cycle_corpus["mimic_root"],
            device="cpu",
            **{k: v for k, v in overrides.items() if k in TRAINER_ONLY},
        )

    return _make


def _lines(path):
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _log(trainer) -> str:
    return trainer.paths.log.read_text(encoding="utf-8")


# ----- a whole run -----------------------------------------------------------------------------
def test_fit_runs_the_schedule_and_writes_the_run_directory(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-smoke")
    summary = trainer.fit()
    root = trainer.paths.root
    assert summary["run"] == "gan-smoke" and summary["steps"] == 13 and summary["resolution"] == 32
    assert summary["final_val_fewshot_acc"] is None  # gan.val_fewshot is off
    for name in (
        "config.yaml",
        "env.txt",
        "train.log",
        "metrics.jsonl",
        "cache_hash.jsonl",
        "checkpoints/last.pt",
        "checkpoints/final.pt",
        "COMPLETE",
    ):
        assert (root / name).is_file(), name
    assert sorted(p.name for p in (root / "checkpoints").glob("seg*.pt")) == SEGMENT_FILES
    assert sorted(p.name for p in (root / "samples").glob("*.png")) == [
        f[:-3] + ".png" for f in SEGMENT_FILES
    ]
    assert not (root / "checkpoints/best.pt").exists() and not (root / "recon").exists()
    assert not list((root / "checkpoints").glob("*.tmp"))
    complete = json.loads((root / "COMPLETE").read_text(encoding="utf-8"))
    assert complete == {
        "run": "gan-smoke",
        "backbone": "tiny",
        "lambda_cycle": 1.0,
        "sampling": "buffer",
        "steps": 13,
        "resolution": 32,
        "git_commit": T.git_commit(),
        "final_val_fewshot_acc": None,
    }


def test_metrics_follow_val_every_and_segment_ends(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-records")
    trainer.fit()
    records = _lines(trainer.paths.metrics)
    # monitoring at every 4th step and at every segment end: 3, 4, 5, 8, 10, 12, 13
    assert [r["step"] for r in records] == [3, 4, 5, 8, 10, 12, 13]
    assert [r["segment_end"] for r in records] == [True, False, True, True, True, False, True]
    assert [r["segment_index"] for r in records] == [1, 2, 2, 3, 4, 5, 5]
    assert [r["resolution"] for r in records] == [8, 16, 16, 16, 32, 32, 32]
    assert [r["level"] for r in records] == [0, 1, 1, 1, 2, 2, 2]
    assert [r["segment"] for r in records] == [
        "stab",
        "fade",
        "fade",
        "stab",
        "fade",
        "stab",
        "stab",
    ]
    assert [r["alpha"] for r in records] == [1.0, 0.0, 0.5, 1.0, 0.5, 1.0, 1.0]
    first = records[0]
    for key in (
        "train_l_d",
        "train_l_g",
        "train_l_e",
        "train_l_rec",
        "train_l1",
        "train_adv_e",
        "train_adv_g",
        "train_cycle",
        "train_cycle_plane",
        "train_cycle_radius",
        "train_cycle_angle",
        "train_cycle_close",
        "train_grad_e",
        "train_grad_g",
        "train_grad_d",
        "train_d_acc_real",
        "train_d_acc_fake",
        "train_d_acc_fake_h",
        "train_data_wait_frac",
        "train_step_s",
        "val_rec",
        "val_l1",
        "val_rec_mixed",
        "val_l1_mixed",
        "val_cycle_relative_radius",
        "val_cycle_flatness",
        "val_cycle_radius_spread",
        "val_cycle_angle_error_deg",
        "val_cycle_closure",
    ):
        assert isinstance(first[key], float), key
    assert 0.0 <= first["train_d_acc_real"] <= 1.0 and first["val_rec"] >= 0.0
    # three trusted monitoring clips in three classes, each one its own class centre (two toy
    # clips can embed alike early in the run: their tie goes to the first class)
    assert first["val_proto_acc"] >= 2 / 3
    assert first["val_proto_counts"] == {"a4c": 1, "a3c": 1, "psax_az": 1}
    assert 0.0 <= first["train_data_wait_frac"] <= 1.0 and first["train_step_s"] > 0.0
    assert first["cache"]["n_items"] == 6 and "val_fewshot_acc" not in first  # few-shot is off
    # the train means cover the steps since the previous record
    between = records[1]
    assert between["step"] == 4 and records[2]["step"] == 5
    cache = _lines(trainer.paths.cache_hash)
    assert len(cache) >= 5 and cache[0]["n_items"] == 6 and cache[0]["n_new"] is None
    assert all(record["hash"] for record in cache)


def test_checkpoints_load_as_encoder_and_config(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-ckpt")
    trainer.fit()
    encoder, payload = load_encoder(trainer.paths.root, "final.pt")
    assert payload["step"] == 13 and payload["resolution"] == 32 and payload["level"] == 2
    assert payload["segment"] == 5 and payload["phase"] == "stab" and payload["alpha"] == 1.0
    assert payload["backbone"] == "tiny" and payload["seed"] == 0
    assert "generator" in payload and "discriminator" in payload and "training" not in payload
    assert load_run_config(trainer.paths.root, "final.pt") == trainer.cfg
    assert encoder.latent_dim == trainer.cfg.latent_dim and encoder.in_features > 0
    last = T.load_checkpoint(trainer.paths.last)
    assert last["step"] == 13
    assert set(last["training"]) == {"opt_e", "opt_g", "opt_d", "rng", "monitor"}
    segment = T.load_checkpoint(trainer.paths.checkpoints / "seg02-16-fade.pt")
    assert segment["step"] == 5 and segment["segment"] == 2 and segment["phase"] == "fade"
    assert segment["resolution"] == 16 and segment["level"] == 1 and "training" not in segment
    assert encoder.embed_l2 is False  # the runs without gan.l2_embed are read as they were


def test_a_run_with_l2_embeddings_feeds_unit_vectors(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-l2", **{"gan.l2_embed": True, "gan.val_fewshot": True})
    trainer.setup()
    assert trainer.encoder.embed_l2 is True
    norms = []
    handle = trainer.generator.register_forward_pre_hook(
        lambda module, args: norms.append(args[0].detach().float().norm(dim=-1).mean().item())
    )
    trainer.train_step(next(iter(trainer.train_loader)), level=0, alpha=1.0)
    handle.remove()
    rounds = trainer.cfg.gan.enc_gen_rounds
    # per step the generator reads one batch of z (prior samples) and two of embeddings per
    # encoder / generator round: the embeddings are of unit length, z keeps its own scale
    assert sum(abs(norm - 1.0) < 1e-4 for norm in norms) == 2 * rounds
    assert sum(abs(norm - 1.0) >= 1e-4 for norm in norms) == rounds + 1
    # the monitoring clips and the few-shot windows embed on the unit sphere as well
    with torch.no_grad():
        for h, *_ in trainer._validation_batches(0):
            assert h.norm(dim=-1).tolist() == pytest.approx([1.0] * h.shape[0])
        if trainer.fewshot_support is None:
            trainer._build_fewshot_caches()
        windows = trainer._embed_windows(trainer.fewshot_support)
    assert (np.linalg.norm(windows, axis=1) <= 1.0 + 1e-5).all()  # the mean of unit vectors
    trainer.fit()
    encoder, _ = load_encoder(trainer.paths.root, "final.pt")
    assert encoder.embed_l2 is True
    assert load_run_config(trainer.paths.root, "final.pt").gan.l2_embed is True


def test_the_hinge_loss_runs_and_keeps_the_readings_finite(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-hinge", **{"gan.gan_loss": "hinge"})
    trainer.fit()
    records = _lines(trainer.paths.metrics)
    assert all(
        np.isfinite(r[key]) for r in records for key in ("train_l_d", "train_l_g", "train_l_e")
    )
    assert all(r["train_l_d"] >= 0.0 for r in records)
    assert all(0.0 <= r["train_d_acc_real"] <= 1.0 for r in records)  # read off the logit's sign
    assert all(0.0 <= r["train_d_acc_fake"] <= 1.0 for r in records)
    assert load_run_config(trainer.paths.root, "final.pt").gan.gan_loss == "hinge"


def test_the_generator_backbone_freezes_at_the_start_of_a_fade_in(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-freeze", **{"gan.freeze_old_steps": 1})
    seen = {}  # step -> (an old parameter trainable?, its value before the step)
    step = trainer.train_step

    def traced(batch, level, alpha, fetch_s=0.0):
        parameter = next(iter(trainer.generator.previous_level_parameters(level)))
        seen[trainer.step] = (parameter.requires_grad, parameter.detach().clone())
        return step(batch, level, alpha, fetch_s)

    trainer.train_step = traced
    trainer.fit()  # stab 3 steps at level 0, fade 2 at level 1, stab 3, fade 2 at level 2, stab 3
    assert [seen[s][0] for s in range(13)] == [
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    assert torch.equal(seen[3][1], seen[4][1])  # untouched while frozen (the fade-in's first step)
    assert not torch.equal(seen[4][1], seen[5][1])  # trained again on the next step
    assert torch.equal(seen[8][1], seen[9][1])  # the same at the second fade-in
    assert not torch.equal(seen[9][1], seen[10][1])
    assert all(p.requires_grad for p in trainer.generator.stem.parameters())  # and in the end
    assert "frozen for the first 1 steps" in _log(trainer)


def test_the_frozen_backbone_can_stay_frozen_into_the_stabilisation(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-freeze-level", **{"gan.freeze_old_steps": 3})
    seen = []  # per step: an old parameter trainable?
    step = trainer.train_step

    def traced(batch, level, alpha, fetch_s=0.0):
        seen.append(next(iter(trainer.generator.previous_level_parameters(level))).requires_grad)
        return step(batch, level, alpha, fetch_s)

    trainer.train_step = traced
    trainer.fit()  # with 3: a fade-in (2 steps) and the first step of its stabilisation
    assert seen == [
        True,
        True,
        True,  # level 0 has nothing below it
        False,
        False,
        False,
        True,
        True,  # level 1: fade-in, one stabilisation step, then released
        False,
        False,
        False,
        True,
        True,  # level 2: the same
    ]


def test_the_generator_gradient_is_clipped_when_asked(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-clip", **{"gan.grad_clip_g": 1.0e-3})
    trainer.setup()
    norms, real_step = [], trainer.opt_g.step

    def step(*args, **kwargs):
        norms.append(float(torch.nn.utils.clip_grad_norm_(trainer._generator_params, float("inf"))))
        return real_step(*args, **kwargs)

    trainer.opt_g.step = step
    batch = next(iter(trainer.train_loader))
    try:
        for level in (0, 1):
            trainer.generator.set_level(level)
            trainer.train_step(batch, level, 0.5)
    finally:
        trainer.close()
    assert len(norms) == 2 * trainer.cfg.gan.enc_gen_rounds
    assert max(norms) <= 1.0e-3 * (1.0 + 1e-4)  # what reaches Adam is the clipped gradient


def test_a_step_can_take_fewer_frames_from_each_clip():
    from echocg_osc.train_gan import prepare_cycle_batch

    generator = torch.Generator().manual_seed(0)
    image = torch.arange(2 * 9 * 4 * 4, dtype=torch.float32).reshape(2, 9, 4, 4)
    batch = {
        "image": image,
        "mask": torch.arange(1, 10).reshape(1, 9, 1, 1).expand(2, 9, 4, 4).contiguous(),
        "angle_targets": torch.zeros(2, 8),
    }
    zero, unit, cpu = torch.zeros(3), torch.ones(3), torch.device("cpu")
    whole = prepare_cycle_batch(batch, zero, unit, cpu, 4)
    assert whole.x.shape == (18, 3, 4, 4) and whole.frames_per_clip == 9
    assert whole.targets.shape == (2, 8) and whole.mask.shape == (18, 1, 4, 4)
    state = generator.get_state().clone()
    assert torch.equal(
        prepare_cycle_batch(batch, zero, unit, cpu, 4, generator=generator).x, whole.x
    )
    assert torch.equal(generator.get_state(), state)  # the nine frames draw nothing
    clips = whole.x.reshape(2, 9, 3, 4, 4)
    masks = whole.mask.reshape(2, 9, 4, 4)
    drawn = set()
    for _ in range(12):
        part = prepare_cycle_batch(batch, zero, unit, cpu, 4, 2, generator)
        assert part.x.shape == (4, 3, 4, 4) and part.n_clips == 2 and part.frames_per_clip == 2
        assert part.mask.shape == (4, 1, 4, 4) and part.targets.shape == (2, 8)
        for clip in range(2):
            for frame in range(2):
                row = part.x.reshape(2, 2, 3, 4, 4)[clip, frame]
                index = int(row[0, 0, 0]) // 16 - 9 * clip  # the first pixel names the frame
                assert torch.equal(row, clips[clip, index])
                assert torch.equal(part.mask.reshape(2, 2, 4, 4)[clip, frame], masks[clip, index])
                drawn.add(index)
    assert len(drawn) > 4  # the choice varies from draw to draw


def test_a_run_with_two_frames_per_clip_has_no_cycle_term(gan_factory, tmp_path):
    trainer = gan_factory(
        tmp_path,
        "gan-two-frames",
        **{
            "gan.frames_per_clip": 2,
            "gan.batch_clips": 3,
            "gan.lambda_cycle": 0.0,
            "gan.balance_grads": 1.0,
        },
    )
    active, widths = [False], []  # the frames of every encoder pass inside a training step
    trainer.setup()
    handle = trainer.encoder.register_forward_pre_hook(
        lambda module, args: widths.append(args[0].shape[0]) if active[0] else None
    )
    step = trainer.train_step

    def traced(batch, level, alpha, fetch_s=0.0):
        active[0] = True
        try:
            return step(batch, level, alpha, fetch_s)
        finally:
            active[0] = False

    trainer.train_step = traced
    trainer.fit()
    handle.remove()
    assert widths and set(widths) == {6}  # three clips, two frames each, at every encoder pass
    records = _lines(trainer.paths.metrics)
    assert all(r["train_cycle"] is None and r["train_cycle_plane"] is None for r in records)
    assert all(r["train_l_rec"] is not None and r["train_l_e"] is not None for r in records)
    assert all(r["train_scale_cycle"] == 1.0 for r in records)
    config = load_run_config(trainer.paths.root, "final.pt").gan
    assert config.frames_per_clip == 2 and config.batch_clips == 3 and config.val_batch_clips == 16
    # the monitoring line is written for a step without a cycle term (it names it "-")
    lines = [line for line in _log(trainer).splitlines() if " INFO step " in line]
    assert lines and all(" cycle - | D acc real " in line for line in lines)


def test_env_and_log_report_the_data(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-env")
    trainer.fit()
    env = json.loads(trainer.paths.env.read_text(encoding="utf-8"))
    assert env["git_commit"] == T.git_commit() and env["device"] == "cpu"
    assert (
        env["pool_frozen"] is False and env["pool_train_clips"] == 7 and env["pool_val_clips"] == 3
    )
    assert len(env["pool_train_sha256"]) == 64 and len(env["pool_val_sha256"]) == 64
    assert env["cycle"]["train"]["n_kept"] == 7 and env["cycle"]["val"]["n_single_frame"] == 1
    assert env["fewshot_clips"] == {"support": 6, "queries": 3}
    assert isinstance(env["mask_source_train"], str)
    log = _log(trainer)
    # the composition lines of the VAE trainer, then the cycle filter
    assert "train: 8 clips (6 annotated, 2 label-free; 0 skipped: DICOM missing)" in log
    assert "val: 4 clips (3 annotated, 1 label-free; 0 skipped: DICOM missing)" in log
    assert "train cycle filter: 7 of 8 clips hold one cycle" in log
    assert "no frozen train pool" in log and "segment 5/5 closed: seg05-32-stab.pt" in log
    assert "run complete: 13 steps" in log


def test_a_run_with_a_clip_store_trains_on_the_same_clips(gan_factory, tmp_path):
    def losses(trainer):
        """The numbers that depend on the clips and the seed; the timings are left out."""
        return [
            {
                k: v
                for k, v in record.items()
                if isinstance(v, float) and not k.endswith(("_s", "_frac"))
            }
            for record in _lines(trainer.paths.metrics)
        ]

    plain = gan_factory(tmp_path, "gan-store-plain")
    assert plain.stores is None  # no clip store unless one is asked for
    plain.fit()
    want = losses(plain)
    store = tmp_path / "store"
    first = gan_factory(tmp_path, "gan-store", clip_store_dir=store)
    first.fit()
    assert losses(first) == want  # the same clips, the same seed: the same numbers
    second = gan_factory(tmp_path, "gan-store-again", clip_store_dir=store)
    second.fit()
    assert losses(second) == want  # served from the store: still the same clips
    served = json.loads(second.paths.env.read_text(encoding="utf-8"))["clip_store"]
    assert "misses 0" in served  # train, val and few-shot windows: every clip came from the store


def test_generator_lr_schedule():
    from types import SimpleNamespace

    def config(peak, decay, warmup=0):
        return SimpleNamespace(
            gan=SimpleNamespace(
                lr_generator=2.0e-4,
                lr_generator_peak=peak,
                lr_decay=decay,
                lr_warmup=warmup,
                steps_fade=10,
            )
        )

    segments = G.build_segments((14, 28, 56), steps_fade=10, steps_stab=21)
    first, fade, stab, *_ = segments
    constant = config(None, "none")
    assert all(G.generator_lr(s, t, constant) == 2.0e-4 for s in segments for t in range(s.length))
    flat = config(1.0e-3, "none")
    assert all(G.generator_lr(s, t, flat) == 1.0e-3 for s in segments for t in range(s.length))
    cosine = config(1.0e-3, "cosine")
    # every level starts at the peak: the first level over its whole segment
    assert G.generator_lr(first, 0, cosine) == pytest.approx(1.0e-3)
    assert G.generator_lr(first, 10, cosine) == pytest.approx(6.0e-4)
    assert G.generator_lr(first, first.length - 1, cosine) == pytest.approx(2.0e-4)
    # held through the fade-in, then settled again over the stabilisation
    assert (
        G.generator_lr(fade, 0, cosine) == G.generator_lr(fade, 9, cosine) == pytest.approx(1.0e-3)
    )
    assert G.generator_lr(stab, 10, cosine) == pytest.approx(6.0e-4)
    assert G.generator_lr(stab, stab.length - 1, cosine) == pytest.approx(2.0e-4)
    assert G.generator_lr(stab, 10, config(1.0e-3, "linear")) == pytest.approx(6.0e-4)
    assert G.generator_lr(stab, 5, config(1.0e-3, "linear")) == pytest.approx(8.0e-4)


def test_generator_lr_warmup():
    from types import SimpleNamespace

    def config(warmup, decay="linear", peak=1.0e-3):
        return SimpleNamespace(
            gan=SimpleNamespace(
                lr_generator=2.0e-4,
                lr_generator_peak=peak,
                lr_decay=decay,
                lr_warmup=warmup,
                steps_fade=10,
            )
        )

    first, fade, stab, *_ = G.build_segments((14, 28, 56), steps_fade=10, steps_stab=21)
    # a rise as long as the fade-in: every level starts where the previous one settled
    warmed = config(10)
    assert G.generator_lr(first, 0, warmed) == pytest.approx(2.0e-4)
    assert G.generator_lr(first, 5, warmed) == pytest.approx(6.0e-4)
    assert G.generator_lr(first, 9, warmed) == pytest.approx(9.2e-4)
    assert G.generator_lr(first, 10, warmed) == pytest.approx(1.0e-3)
    assert G.generator_lr(first, first.length - 1, warmed) == pytest.approx(2.0e-4)
    assert G.generator_lr(fade, 0, warmed) == pytest.approx(2.0e-4)
    assert G.generator_lr(fade, 5, warmed) == pytest.approx(6.0e-4)
    assert G.generator_lr(stab, 0, warmed) == pytest.approx(1.0e-3)
    assert G.generator_lr(stab, 10, warmed) == pytest.approx(6.0e-4)
    assert G.generator_lr(stab, stab.length - 1, warmed) == pytest.approx(2.0e-4)
    # a rise longer than the fade-in runs on into the stabilisation; its decay covers the rest
    assert G.generator_lr(stab, 4, config(15)) == pytest.approx(2.0e-4 + 8.0e-4 * 14 / 15)
    assert G.generator_lr(stab, 5, config(15)) == pytest.approx(1.0e-3)
    assert G.generator_lr(stab, stab.length - 1, config(15)) == pytest.approx(2.0e-4)
    # as long as the whole level: no step of decay, and no division by a zero span
    assert G.generator_lr(stab, stab.length - 1, config(30)) == pytest.approx(1.0e-3)
    assert G.generator_lr(stab, stab.length - 1, config(31)) == pytest.approx(
        2.0e-4 + 8.0e-4 * 30 / 31
    )
    # the peak is held when nothing decays; a warm-up without a peak changes nothing
    held = config(10, "none")
    assert G.generator_lr(fade, 9, held) == pytest.approx(9.2e-4)
    assert G.generator_lr(stab, 20, held) == pytest.approx(1.0e-3)
    void = config(10, peak=None)
    assert all(
        G.generator_lr(s, t, void) == 2.0e-4 for s in (first, fade, stab) for t in range(s.length)
    )


def test_the_generator_lr_follows_the_schedule_in_a_run(gan_factory, tmp_path):
    trainer = gan_factory(
        tmp_path,
        "gan-lr",
        **{
            "gan.steps_fade": 2,
            "gan.steps_stab": 3,
            "gan.val_every": 1,
            "gan.lr_generator_peak": 1.0e-3,
            "gan.lr_decay": "cosine",
        },
    )
    trainer.fit()
    records = _lines(trainer.paths.metrics)
    settled, middle, peak = 2.0e-4, 6.0e-4, 1.0e-3
    assert [r["lr_g"] for r in records] == pytest.approx(
        [peak, middle, settled] + [peak, peak, peak, middle, settled] * 2
    )
    assert all(r["lr_d"] == trainer.cfg.gan.lr_discriminator for r in records)
    assert all(r["lr_e"] == trainer.cfg.lr for r in records)


def test_the_generator_lr_rises_at_every_level_in_a_run(gan_factory, tmp_path):
    trainer = gan_factory(
        tmp_path,
        "gan-lr-warmup",
        **{
            "gan.steps_fade": 2,
            "gan.steps_stab": 3,
            "gan.val_every": 1,
            "gan.lr_generator": 6.0e-4,
            "gan.lr_generator_peak": 1.0e-3,
            "gan.lr_decay": "linear",
            "gan.lr_warmup": 2,
        },
    )
    trainer.fit()
    records = _lines(trainer.paths.metrics)
    # the first level rises over its two warm-up steps and is at the peak at its last one; every
    # other level rises over its fade-in and falls linearly over its stabilisation
    assert [r["lr_g"] for r in records] == pytest.approx(
        [6.0e-4, 8.0e-4, 1.0e-3] + [6.0e-4, 8.0e-4, 1.0e-3, 8.0e-4, 6.0e-4] * 2
    )
    assert all(r["lr_d"] == trainer.cfg.gan.lr_discriminator for r in records)


def test_summarize_metrics_averages_per_segment(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-summary")
    trainer.fit()
    table = Q.summarize_metrics(trainer.paths.root).set_index("segment_index")
    assert table.index.tolist() == [1, 2, 3, 4, 5]
    assert table["steps"].tolist() == [3, 2, 3, 2, 3] and table["end_step"].tolist() == [
        3,
        5,
        8,
        10,
        13,
    ]
    assert table["resolution"].tolist() == [8, 16, 16, 32, 32]
    # the adversarial terms and D's accuracy on the reconstructions are part of the summary:
    # the diagnostics notebook selects them per segment
    for column in ("train_adv_e", "train_adv_g", "train_d_acc_fake_h"):
        assert table[column].notna().all(), column
    assert table["segment"].tolist() == ["stab", "fade", "stab", "fade", "stab"]
    assert table["records"].tolist() == [1, 2, 1, 1, 2]
    assert (table["train_step_s"] > 0).all() and table["train_data_wait_frac"].between(
        0.0, 1.0
    ).all()
    assert (table["val_rec"] > 0).all() and np.isnan(table["val_fewshot_acc"]).all()
    records = _lines(trainer.paths.metrics)
    second = [r for r in records if r["segment_index"] == 2]
    assert table.loc[2, "train_l_rec"] == pytest.approx(np.mean([r["train_l_rec"] for r in second]))


def test_buffer_path_runs_the_same_schedule(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-buffer", **{"gan.sampling": "buffer"})
    assert trainer.train_dataset is None  # nothing is built before setup
    summary = trainer.fit()
    assert summary["steps"] == 13
    assert isinstance(trainer.train_dataset, SmartCacheDataset)
    assert trainer.train_loader.collate_fn is X.collate_cycle_clips
    assert json.loads((trainer.paths.complete).read_text(encoding="utf-8"))["sampling"] == "buffer"
    assert load_run_config(trainer.paths.root, "final.pt").gan.sampling == "buffer"
    assert sorted(p.name for p in (trainer.paths.checkpoints).glob("seg*.pt")) == SEGMENT_FILES


def test_fewshot_runs_at_segment_ends(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-fewshot", **{"gan.val_fewshot": True})
    summary = trainer.fit()
    records = _lines(trainer.paths.metrics)
    with_fewshot = [r for r in records if "val_fewshot_acc" in r]
    assert [r["step"] for r in with_fewshot] == [3, 5, 8, 10, 13]  # one evaluation per segment end
    for record in with_fewshot:
        assert 0.0 <= record["val_fewshot_acc"] <= 1.0
        assert record["val_fewshot_n_classes"] == 3 and record["val_fewshot_n_queries"] == 3
    assert all("val_fewshot_acc" not in r for r in records if not r["segment_end"])
    assert summary["final_val_fewshot_acc"] == with_fewshot[-1]["val_fewshot_acc"]
    complete = json.loads((trainer.paths.complete).read_text(encoding="utf-8"))
    assert complete["final_val_fewshot_acc"] == summary["final_val_fewshot_acc"]
    assert "few-shot: accuracy" in _log(trainer)


# ----- reproducibility and invariants ----------------------------------------------------------
def _trace(gan_factory, tmp_path, seed):
    """Per-step losses of the first 50 steps of a longer schedule."""
    trainer = gan_factory(
        tmp_path,
        f"trace-{seed}",
        seed=seed,
        force=True,  # the same name is run twice under one seed
        **{"gan.steps_fade": 10, "gan.steps_stab": 20},
    )
    trainer.trace_steps = True
    step = trainer.train_step

    def stop(batch, level, alpha, fetch_s=0.0):
        if trainer.step == 50:
            raise Stopped
        return step(batch, level, alpha, fetch_s)

    trainer.train_step = stop
    with pytest.raises(Stopped):
        trainer.fit()
    return trainer.step_log


def test_same_seed_gives_the_same_losses(gan_factory, tmp_path):
    first, again, other = (
        _trace(gan_factory, tmp_path, 0),
        _trace(gan_factory, tmp_path, 0),
        _trace(gan_factory, tmp_path, 1),
    )
    assert len(first) == len(again) == len(other) == 50
    for a, b in zip(first, again, strict=True):
        assert {k: a[k] for k in TERMS} == {k: b[k] for k in TERMS}
    assert any(a[k] != c[k] for a, c in zip(first, other, strict=True) for k in TERMS)


def test_losses_do_not_depend_on_labels(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-labels")
    trainer.setup()
    batch = next(iter(trainer.train_loader))
    models = (trainer.encoder, trainer.generator, trainer.discriminator)
    opts = (trainer.opt_e, trainer.opt_g, trainer.opt_d)
    state = copy.deepcopy([m.state_dict() for m in models] + [o.state_dict() for o in opts])
    rng = copy.deepcopy(trainer._rng_snapshot())

    def run(labels):
        for module, saved in zip((*models, *opts), state, strict=True):
            module.load_state_dict(saved)
        trainer._rng_restore(rng)
        out = trainer.train_step({**batch, "label": labels}, 0, 1.0)
        return {k: float(v) for k, v in out.items() if k not in ("step_s", "data_s")}

    assert run(torch.tensor([0, 1])) == run([None, None])  # the same step from the same state


def test_inactive_parameters_are_untouched_and_logvar_stays_put(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-params")
    trainer.setup()
    generator, discriminator, encoder = trainer.generator, trainer.discriminator, trainer.encoder
    generator.set_level(0)
    discriminator.set_level(0)
    above = [
        *generator.blocks,
        *generator.to_rgb[1:],
        *discriminator.blocks,
        *discriminator.from_rgb[1:],
    ]
    frozen = [p for module in above for p in module.parameters()]
    before = [p.detach().clone() for p in frozen]
    logvar_before = {k: v.detach().clone() for k, v in encoder.head.logvar.state_dict().items()}
    batch = next(iter(trainer.train_loader))
    for _ in range(3):
        trainer.train_step(batch, 0, 1.0)
    assert all(p.grad is None for p in frozen)
    assert all(torch.equal(p, saved) for p, saved in zip(frozen, before, strict=True))
    assert all(p.grad is None for p in encoder.head.logvar.parameters())  # never used
    assert all(
        torch.equal(value, logvar_before[key])
        for key, value in encoder.head.logvar.state_dict().items()
    )
    # AdamW would decay a zero gradient: set_to_none keeps an unused parameter untouched
    parameter = torch.nn.Parameter(torch.ones(3))
    optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.1)
    optimizer.zero_grad(set_to_none=True)
    optimizer.step()
    assert torch.equal(parameter.detach(), torch.ones(3))
    parameter.grad = torch.zeros(3)
    optimizer.zero_grad(set_to_none=True)
    optimizer.step()
    assert torch.equal(parameter.detach(), torch.ones(3))
    parameter.grad = torch.zeros(3)
    optimizer.step()
    assert not torch.equal(parameter.detach(), torch.ones(3))  # a zero gradient is decayed


def test_the_auxiliary_l1_weight_enters_the_step(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-l1")
    trainer.setup()
    batches = [batch for _, batch in zip(range(3), trainer.train_loader, strict=True)]
    state = copy.deepcopy(
        [m.state_dict() for m in (trainer.encoder, trainer.generator, trainer.discriminator)]
        + [o.state_dict() for o in (trainer.opt_e, trainer.opt_g, trainer.opt_d)]
    )
    rng = copy.deepcopy(trainer._rng_snapshot())

    def run(weight):
        for module, saved in zip(
            (
                trainer.encoder,
                trainer.generator,
                trainer.discriminator,
                trainer.opt_e,
                trainer.opt_g,
                trainer.opt_d,
            ),
            state,
            strict=True,
        ):
            module.load_state_dict(saved)
        trainer._rng_restore(rng)
        trainer.cfg = trainer.cfg.model_copy(
            update={"gan": trainer.cfg.gan.model_copy(update={"lambda_l1": weight})}
        )
        for batch in batches:
            trainer.train_step(batch, 0, 1.0)
        return copy.deepcopy(trainer.generator.state_dict())

    plain, weighted = run(0.0), run(2.0)
    assert any(not torch.equal(plain[key], weighted[key]) for key in plain)  # another generator
    assert all(torch.isfinite(value).all() for value in weighted.values())


def test_the_clip_of_the_non_mse_terms_enters_the_step(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-clip")
    trainer.setup()
    batches = [batch for _, batch in zip(range(3), trainer.train_loader, strict=True)]
    state = copy.deepcopy(
        [m.state_dict() for m in (trainer.encoder, trainer.generator, trainer.discriminator)]
        + [o.state_dict() for o in (trainer.opt_e, trainer.opt_g, trainer.opt_d)]
    )
    rng = copy.deepcopy(trainer._rng_snapshot())

    def run(cap):
        for module, saved in zip(
            (
                trainer.encoder,
                trainer.generator,
                trainer.discriminator,
                trainer.opt_e,
                trainer.opt_g,
                trainer.opt_d,
            ),
            state,
            strict=True,
        ):
            module.load_state_dict(saved)
        trainer._rng_restore(rng)
        trainer.cfg = trainer.cfg.model_copy(
            update={"gan": trainer.cfg.gan.model_copy(update={"clip_non_mse": cap})}
        )
        for batch in batches:
            trainer.train_step(batch, 0, 1.0)
        return copy.deepcopy(trainer.generator.state_dict())

    plain, capped = run(None), run(0.3)
    assert any(not torch.equal(plain[key], capped[key]) for key in plain)
    assert all(torch.isfinite(value).all() for value in capped.values())


def test_the_run_records_the_commit_it_started_with(gan_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "git_commit", lambda: "0" * 40)  # HEAD when the run starts
    trainer = gan_factory(tmp_path, "gan-commit")
    trainer.fit()
    monkeypatch.setattr(T, "git_commit", lambda: "f" * 40)  # a commit the run outlived
    assert json.loads(trainer.paths.complete.read_text(encoding="utf-8"))["git_commit"] == "0" * 40
    for path in (
        trainer.paths.final,
        trainer.paths.checkpoints / "seg01-8-stab.pt",
        trainer.paths.last,
    ):
        assert T.load_checkpoint(path)["git_commit"] == "0" * 40
    env = json.loads(trainer.paths.env.read_text(encoding="utf-8"))
    assert env["git_commit"] == "0" * 40


def test_checkpoint_hash_comes_from_the_trainer_unless_given(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-commit-default")
    trainer.setup()
    path = tmp_path / "hand-made.pt"
    encoder, generator, discriminator = trainer.encoder, trainer.generator, trainer.discriminator

    def save(**kwargs):
        Q.save_gan_checkpoint(
            path,
            encoder,
            generator,
            discriminator,
            trainer.cfg,
            step=1,
            level=0,
            alpha=1.0,
            **kwargs,
        )

    save(git_commit="captured")
    assert T.load_checkpoint(path)["git_commit"] == "captured"
    save()
    assert T.load_checkpoint(path)["git_commit"] == T.git_commit()  # the hash of the moment


def test_the_gradient_balance_bounds_the_encoder_terms(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-balance", **{"gan.balance_grads": 1.0})
    trainer.fit()
    records = _lines(trainer.paths.metrics)
    for record in records:  # the scales are means over steps: 1 = the term was the smaller one
        assert 0.0 <= record["train_scale_adv_e"] <= 1.0
        assert 0.0 <= record["train_scale_cycle"] <= 1.0
    assert any(
        record["train_scale_cycle"] < 1.0 for record in records
    )  # the cycle term was bounded
    assert load_run_config(trainer.paths.root, "final.pt").gan.balance_grads == 1.0


def test_given_datasets_are_used(gan_factory, tmp_path):
    first = gan_factory(tmp_path, "gan-one")
    first.setup()
    second = gan_factory(
        tmp_path, "gan-two", train_dataset=first.train_dataset, val_dataset=first.val_dataset
    )
    second.setup()
    assert second.train_dataset is first.train_dataset and second.val_dataset is first.val_dataset


# ----- resume ----------------------------------------------------------------------------------
def test_resume_continues_from_the_last_record(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-resume")
    step = trainer.train_step

    def crash(batch, level, alpha, fetch_s=0.0):
        if trainer.step == 6:  # inside segment 3, after the record of step 5
            raise KeyboardInterrupt
        return step(batch, level, alpha, fetch_s)

    trainer.train_step = crash
    with pytest.raises(KeyboardInterrupt):
        trainer.fit()
    root = trainer.paths.root
    assert not (root / "COMPLETE").exists()
    assert T.load_checkpoint(root / "checkpoints/last.pt")["step"] == 5
    assert [r["step"] for r in _lines(root / "metrics.jsonl")] == [3, 4, 5]
    assert (root / "checkpoints/seg02-16-fade.pt").is_file() and not (
        root / "checkpoints/seg03-16-stab.pt"
    ).exists()
    again = gan_factory(tmp_path, "gan-resume", resume=True)
    summary = again.fit()
    assert summary["steps"] == 13 and (root / "COMPLETE").is_file()
    assert [r["step"] for r in _lines(root / "metrics.jsonl")] == [3, 4, 5, 8, 10, 12, 13]
    assert sorted(p.name for p in (root / "checkpoints").glob("seg*.pt")) == SEGMENT_FILES
    assert "resumed after step 5 (segment 2, fade)" in _log(again)
    # the cache epochs of the abandoned attempt are not kept next to those of the resumed run
    cache = _lines(root / "cache_hash.jsonl")
    steps = [record["step"] for record in cache]
    assert steps == sorted(steps) and steps[0] == 0 and all("step" in r for r in cache)
    with pytest.raises(ValueError, match="completed run"):
        gan_factory(tmp_path, "gan-resume", resume=True)


def test_resume_refuses_another_configuration_but_allows_a_warm_restart(
    gan_factory, tmp_path, caplog
):
    trainer = gan_factory(tmp_path, "gan-resume-config", **{"gan.steps_stab": 4})
    step = trainer.train_step

    def crash(batch, level, alpha, fetch_s=0.0):
        if trainer.step == 6:
            raise KeyboardInterrupt
        return step(batch, level, alpha, fetch_s)

    trainer.train_step = crash
    with pytest.raises(KeyboardInterrupt):
        trainer.fit()
    trainer.close()
    # the saved step lies on the schedule of the stored configuration: another one would
    # continue in the wrong place, and is refused before anything is built
    other = gan_factory(tmp_path, "gan-resume-config", resume=True, **{"gan.steps_stab": 9})
    with pytest.raises(ValueError, match="another configuration.*gan.steps_stab"):
        other.fit()
    assert not other._setup_done
    # an optimiser setting may change on purpose: a warm restart, logged
    again = gan_factory(
        tmp_path,
        "gan-resume-config",
        resume=True,
        lr=trainer.cfg.lr * 2,
        **{"gan.steps_stab": 4},
    )
    with caplog.at_level(logging.WARNING, logger=again.logger.name):
        summary = again.fit()
    assert summary["steps"] == sum(s.length for s in trainer.segments)
    assert "resumed with another optimiser setting: lr:" in _log(again)
    assert (again.paths.root / "COMPLETE").is_file()


def test_resume_keeps_the_records_of_the_first_start(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-resume-records")
    step = trainer.train_step

    def crash(batch, level, alpha, fetch_s=0.0):
        if trainer.step == 6:
            raise KeyboardInterrupt
        return step(batch, level, alpha, fetch_s)

    trainer.train_step = crash
    with pytest.raises(KeyboardInterrupt):
        trainer.fit()
    trainer.close()
    before = (trainer.paths.config.read_bytes(), trainer.paths.env.read_bytes())
    again = gan_factory(tmp_path, "gan-resume-records", resume=True)
    again.fit()
    assert (again.paths.config.read_bytes(), again.paths.env.read_bytes()) == before


def test_resume_restores_the_last_metrics_for_the_pending_segment_checkpoint(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-resume-metrics", **{"gan.val_fewshot": True})
    crash = trainer._finish_segment
    calls = []

    def stop(segment):
        calls.append(segment.index)
        if segment.index == 4:  # interrupted between last.pt of step 13 and the last files
            raise KeyboardInterrupt
        crash(segment)

    trainer._finish_segment = stop
    with pytest.raises(KeyboardInterrupt):
        trainer.fit()
    trainer.close()
    assert calls == [0, 1, 2, 3, 4]
    again = gan_factory(tmp_path, "gan-resume-metrics", resume=True, **{"gan.val_fewshot": True})
    summary = again.fit()
    final = T.load_checkpoint(again.paths.final)
    fewshot = _lines(again.paths.metrics)[-1]["val_fewshot_acc"]
    assert final["val_metrics"]["val_fewshot_acc"] == fewshot
    assert summary["final_val_fewshot_acc"] == fewshot  # not lost with the interrupted attempt


def test_saturation_warning_counts_a_window_not_a_streak(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-monitor")
    trainer.setup()
    log = trainer.paths.log

    def said() -> str:
        """The log lines written since the previous call."""
        text, said.seen = (
            log.read_text(encoding="utf-8")[said.seen :],
            len(log.read_text(encoding="utf-8")),
        )
        return text

    said.seen = 0

    def out(real, fake):
        return {
            "d_acc_real": torch.tensor(real),
            "d_acc_fake": torch.tensor(fake),
            "d_acc_fake_h": torch.tensor(0.9),
        }

    # saturated on 19 of 20 steps: a strict streak never passes 19, the share of a window does
    for step in range(Q.D_WINDOW_STEPS):
        trainer._watch_discriminator(out(0.5, 0.5) if step % 20 == 0 else out(0.99, 0.99))
    trainer._check_discriminator_streak()
    warning = said()
    assert "discriminator saturated (both accuracies above 0.9) in 95%" in warning
    assert "up to step" in warning  # the phrase the diagnostics notebook looks for
    trainer._check_discriminator_streak()
    assert "saturated" not in said()  # once per episode
    for _ in range(Q.D_WINDOW_STEPS):  # balanced again: the warning re-arms
        trainer._watch_discriminator(out(0.5, 0.5))
    trainer._check_discriminator_streak()
    assert "back in balance" in said()
    for _ in range(Q.D_WINDOW_STEPS):
        trainer._watch_discriminator(out(0.01, 0.01))
    trainer._check_discriminator_streak()
    assert "discriminator broken (both accuracies below 0.1) in 100%" in said()
    trainer.close()
    fresh = gan_factory(tmp_path, "gan-monitor-transient")
    fresh.setup()
    for _ in range(600):  # a fade-in transient cannot fill the window
        fresh._watch_discriminator(out(0.99, 0.99))
    fresh._check_discriminator_streak()
    assert "saturated" not in _log(fresh)
    assert fresh._monitor_state()["position"] == 600


def test_batchnorm_statistics_from_estimates_and_restores():
    generator = G.init_gan(G.Generator((14, 28), (256, 128), 8)).eval()
    layers = Q._batchnorm_layers(generator)
    saved = [(m.running_mean.clone(), m.running_var.clone()) for m in layers]
    z = torch.randn(36, 8)
    with torch.no_grad():
        before = generator(z, 1)
    with Q.batchnorm_statistics_from(generator, [torch.randn(36, 8) * 3 for _ in range(4)], 1):
        assert not generator.training  # read in eval mode
        assert any(
            not torch.equal(m.running_mean, mean)
            for m, (mean, _) in zip(layers, saved, strict=True)
        )
        with torch.no_grad():
            assert not torch.equal(generator(z, 1), before)  # other statistics, other output
    for module, (mean, var) in zip(layers, saved, strict=True):  # the statistics of training return
        assert torch.equal(module.running_mean, mean) and torch.equal(module.running_var, var)
        assert module.momentum == 0.1
    assert not generator.training
    # with the statistics of its own batches, eval mode is what train mode computes on them
    x = torch.randn(36, 8)
    with torch.no_grad():
        generator.train()
        in_training = generator(x, 1).clone()
    with Q.batchnorm_statistics_from(generator, [x] * 4, 1), torch.no_grad():
        # equal up to the biased/unbiased variance of a batch (n / (n - 1))
        assert torch.allclose(generator(x, 1), in_training, atol=1e-3)
    generator.train()
    with Q.batchnorm_statistics_from(generator, [x], 1):
        assert not generator.training
    assert generator.training  # the flag the caller had


def test_validate_measures_the_reconstruction_path(gan_factory, tmp_path):
    """``val_rec`` is the error with BatchNorm statistics of the reconstruction batches: with
    a single validation batch exactly the error train mode computes on it."""
    trainer = gan_factory(tmp_path, "gan-val-rec")
    trainer.setup()
    out = trainer.validate(0, 1.0)
    for key in ("val_rec", "val_l1", "val_rec_mixed", "val_l1_mixed"):
        assert math.isfinite(out[key]) and out[key] >= 0.0, key
    prepared = Q.prepare_cycle_batch(
        next(iter(trainer.val_loader)),
        trainer.mean,
        trainer.std,
        trainer.device,
        trainer.cfg.gan.resolutions[0],
    )
    with torch.no_grad(), T.autocast_context(trainer.device, trainer.cfg):
        mu, _ = trainer.encoder(prepared.x)
    trainer.generator.train()  # the statistics of the batch itself
    with torch.no_grad():
        recon = trainer.generator(mu.float().reshape(-1, trainer.cfg.latent_dim), 0, 1.0)
    weights = prepared.mask.float()
    expected = float(((recon.float() - prepared.target) ** 2 * weights).sum() / weights.sum())
    assert out["val_rec"] == pytest.approx(expected, rel=1e-3)
    assert len(list((trainer.paths.root / "samples").glob("*.png"))) == 0  # validate draws nothing


def test_resume_closes_a_segment_interrupted_before_its_checkpoint(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-resume-segment")
    calls = []

    def crash(segment):
        calls.append(segment.index)
        raise Stopped

    trainer._finish_segment = crash  # last.pt of step 3 is written, the segment files are not
    with pytest.raises(Stopped):
        trainer.fit()
    root = trainer.paths.root
    assert calls == [0] and T.load_checkpoint(root / "checkpoints/last.pt")["step"] == 3
    assert not list((root / "checkpoints").glob("seg*.pt")) and not list(
        (root / "samples").glob("*.png")
    )
    again = gan_factory(tmp_path, "gan-resume-segment", resume=True)
    assert again.fit()["steps"] == 13
    assert sorted(p.name for p in (root / "checkpoints").glob("seg*.pt")) == SEGMENT_FILES
    assert [r["step"] for r in _lines(root / "metrics.jsonl")] == [3, 4, 5, 8, 10, 12, 13]


def test_resume_needs_a_checkpoint_with_training_state(gan_factory, tmp_path):
    with pytest.raises(ValueError, match="nothing to resume from"):
        gan_factory(tmp_path, "gan-empty", resume=True).fit()
    trainer = gan_factory(tmp_path, "gan-no-training")
    trainer.setup()
    # a checkpoint without the training state cannot be resumed
    trainer.paths.last.write_bytes(b"")
    trainer.paths.last.unlink()
    save = Q.save_gan_checkpoint
    save(
        trainer.paths.last,
        trainer.encoder,
        trainer.generator,
        trainer.discriminator,
        trainer.cfg,
        step=1,
        level=0,
        alpha=1.0,
    )
    with pytest.raises(ValueError, match="training state"):
        gan_factory(tmp_path, "gan-no-training", resume=True).fit()


# ----- pool, guards, small pieces --------------------------------------------------------------
def test_frozen_pool_is_checked(gan_factory, tmp_path):
    first = gan_factory(tmp_path, "gan-pool")
    first.setup()
    env = json.loads(first.paths.env.read_text(encoding="utf-8"))
    assert env["pool_frozen"] is False and "no frozen train pool" in _log(first)
    split_dir = first.split_dir
    train_pool, val_pool = split_dir / "gan-pool.train.txt", split_dir / "gan-pool.val.txt"
    first.close()  # releases the run: the next trainer of the name takes it
    try:  # the split directory is shared by the session: leave no pool list behind
        cine.write_pool(train_pool, cine.pool_relpaths(first.train_set))
        cine.write_pool(val_pool, cine.pool_relpaths(first.val_full_set))
        second = gan_factory(tmp_path, "gan-pool")
        second.setup()
        env = json.loads(second.paths.env.read_text(encoding="utf-8"))
        assert env["pool_frozen"] is True and "train pool matches" in _log(second)
        assert env["pool_train_clips"] == 7 and env["pool_val_clips"] == 3
        train_pool.write_text("files/p10/another.dcm\n", encoding="utf-8")
        second.close()
        third = gan_factory(tmp_path, "gan-pool")
        with pytest.raises(RuntimeError, match="frozen pool"):
            third.setup()
    finally:
        train_pool.unlink(missing_ok=True)
        val_pool.unlink(missing_ok=True)


def test_loader_workers_are_rejected_on_windows(make_gan_cfg):
    if sys.platform != "win32":
        pytest.skip("Windows-specific guard")
    cfg = make_gan_cfg(
        num_workers=1, **{"gan.sampling": "chain"}
    )  # the chain path: the buffer path has its own guard
    with pytest.raises(ValueError, match="Windows"):
        Q.GanTrainer(cfg, "gan-workers", data_root=Path("unused"), device="cpu")


def test_buffer_path_rejects_loader_workers(make_gan_cfg):
    cfg = make_gan_cfg(num_workers=1, **{"gan.sampling": "buffer"})
    with pytest.raises(ValueError, match="num_workers must be 0 with gan.sampling"):
        Q.GanTrainer(cfg, "gan-workers", data_root=Path("unused"), device="cpu")


def test_fewshot_accuracy_matches_a_brute_force():
    rng = np.random.default_rng(0)
    x_support, y_support = rng.normal(size=(5, 3)), np.array([0, 0, 1, 2, 2])
    x_query, y_query = rng.normal(size=(5, 3)), np.array([0, 1, 1, 2, 3])
    acc, n_classes, n_queries = Q.fewshot_accuracy(x_support, y_support, x_query, y_query)
    assert n_classes == 3 and n_queries == 4  # class 3 has no support clip
    centres = np.stack([x_support[y_support == c].mean(axis=0) for c in (0, 1, 2)])
    brute = [
        np.argmin(((x_query[i] - centres) ** 2).sum(axis=1)) == y_query[i] for i in (0, 1, 2, 3)
    ]
    assert acc == pytest.approx(np.mean(brute))
    support = np.array([[0.0, 0.0], [0.0, 0.1], [10.0, 10.0], [10.0, 10.1]])
    query = np.array([[0.05, 0.0], [9.0, 9.0], [2.0, 2.0]])
    assert Q.fewshot_accuracy(support, np.array([0, 0, 1, 1]), query, np.array([0, 1, 1])) == (
        2 / 3,
        2,
        3,
    )
    assert (
        Q.fewshot_accuracy(support, np.array([0, 0]), query, np.array([1, 1]))[0]
        != Q.fewshot_accuracy(support, np.array([0, 0]), query, np.array([1, 1]))[0]
    )  # nan
    assert Q.fewshot_accuracy(support, np.array([0, 0]), query, np.array([1, 1]))[1:] == (0, 0)
    assert (
        Q.FEWSHOT_CLASSES != ()
        and "other" not in Q.FEWSHOT_CLASSES
        and len(Q.FEWSHOT_CLASSES) == 22
    )


def test_prototype_accuracy_of_the_monitoring_subset_matches_a_brute_force(gan_factory, tmp_path):
    # the shape of the real monitoring subset: 51 trusted clips in 15 classes, latent 128
    trainer = gan_factory(tmp_path, "gan-proto")
    trainer.setup()
    rng = np.random.default_rng(0)
    class_centres = rng.normal(size=(15, 128)) * 5.0
    h_all = class_centres[np.arange(51) % 15][:, None, :] + rng.normal(scale=0.1, size=(51, 9, 128))
    h_all[:, 8] = 100.0 * rng.normal(size=(51, 128))  # the closing frame stays out of the centre
    entries = [
        {"view": f"view{i % 15}", "label": i % 15} if i % 7 else {"view": "view0", "label": None}
        for i in range(51)
    ]
    trainer.val_set.datalist = entries
    named = [(i, entry["view"]) for i, entry in enumerate(entries) if entry["label"] is not None]
    embeddings = np.stack([h_all[i, :8].mean(axis=0) for i, _ in named])
    labels = np.asarray([view for _, view in named])
    classes = np.unique(labels)
    centres = np.stack([embeddings[labels == c].mean(axis=0) for c in classes])
    predicted = classes[((embeddings[:, None] - centres[None]) ** 2).sum(axis=-1).argmin(axis=1)]
    assert (predicted == labels).all()  # well separated classes: every clip is assigned rightly
    assert trainer._prototype_accuracy(h_all) == {
        "val_proto_acc": 1.0,
        "val_proto_counts": {str(c): int((labels == c).sum()) for c in classes},
    }
    assert len(named) == 43  # the eight untrusted clips (label None) take no part
    trainer.val_set.datalist = [{"view": "view1", "label": 1}] + [
        {"view": "other", "label": None}
    ] * 25
    assert trainer._prototype_accuracy(h_all[:26]) == {}  # fewer than two named classes
    assert trainer._prototype_accuracy(h_all[:26]) == {}  # fewer than two named classes


def test_fewshot_entries_follow_the_protocol(cycle_corpus, cycle_split_dir):
    raw = MimicEchoDataset(
        cycle_corpus["mimic_root"], cycle_split_dir, split="train", label_space="echoview"
    )
    entries = Q.fewshot_entries(raw.datalist, 0.9)
    assert {e["view"] for e in entries} == {
        "psax_az",
        "a3c",
        "a4c_laocc",
        "subcostal",
        "rvinf",
        "plax_laz",
        "a4c",
    }
    assert len(entries) == 7  # every labelled train clip, the too-short one included
    assert Q.fewshot_entries(raw.datalist, 0.999) == []  # every confidence lies below 0.999
    assert all(e["label"] is not None or e["view"] == "rvinf" for e in entries)  # rvinf is reserved


def test_prepare_cycle_batch_matches_between_the_two_paths(cycle_corpus, cycle_split_dir):
    timing = cine.load_cine_timing(cycle_corpus["mimic_root"], cycle_split_dir, workers=2)
    raw = MimicEchoDataset(
        cycle_corpus["mimic_root"], cycle_split_dir, split="val", label_space="echoview"
    )
    timed, _ = cine.with_cine_timing(
        raw, cycle_corpus["mimic_root"], timing, default_heart_rate=65.0, default_fps=30.0
    )
    mean, std = torch.zeros(3), torch.ones(3)
    device = torch.device("cpu")
    chain = build_cycle_dataset(
        cycle_corpus["mimic_root"], cycle_split_dir, "val", raw=timed, image_size=32, cache_rate=0.0
    )
    batch = X.collate_cine_batches([chain[0], chain[1]])
    flat_frames = batch["image"].flatten(0, 1)[:, None]
    flat_mask = batch["mask"].flatten(0, 1)[:, None]
    for resolution in (8, 16, 32):
        prepared = Q.prepare_cycle_batch(batch, mean, std, device, resolution)
        assert prepared.x.shape == (18, 3, 32, 32) and prepared.n_clips == 2
        assert prepared.target.shape == (18, 1, resolution, resolution)
        assert (
            prepared.mask.shape == (18, 1, resolution, resolution)
            and prepared.mask.dtype == torch.bool
        )
        assert prepared.targets.shape == (2, 8)
        assert torch.equal(prepared.target, G.downsample_frames(flat_frames, resolution))
        assert torch.equal(prepared.mask, G.downsample_mask(flat_mask, resolution))
    full = Q.prepare_cycle_batch(batch, mean, std, device, 32)
    assert torch.equal(full.target[:, 0], batch["image"].flatten(0, 1))  # r = S: identity
    assert torch.equal(full.mask[:, 0], batch["mask"].flatten(0, 1))
    # the buffer path hands uint8 frames and a (B, H, W) mask: the same tensors once prepared
    raw_items = [chain[i] for i in (0, 1)]
    buffer_batch = {
        "image": torch.stack(
            [item["image"].mul(255).round().to(torch.uint8) for item in raw_items]
        ),
        "mask": batch["mask"][:, 0],
        "angle_targets": batch["angle_targets"],
    }
    buffered = Q.prepare_cycle_batch(buffer_batch, mean, std, device, 32)
    assert torch.equal(buffered.x, full.x)  # uint8 / 255 is the chain's scale, bit for bit
    assert torch.equal(buffered.target, full.target) and torch.equal(buffered.mask, full.mask)
    assert torch.equal(buffered.targets, full.targets)


def test_build_window_cache_caches_uint8_windows(cycle_corpus, cycle_split_dir):
    raw = MimicEchoDataset(
        cycle_corpus["mimic_root"], cycle_split_dir, split="val", label_space="echoview"
    )
    cache = Q.build_window_cache(raw, 32, 3, windows_per_clip=2, num_workers=2, seed=0)
    assert len(cache) == 4 and cache.data is raw  # every val clip, the single-frame one too
    item = cache[0]
    assert item["image"].shape == (6, 32, 32) and item["image"].dtype == torch.uint8
    assert Q._collate_windows([cache[0], cache[1]]).shape == (2, 6, 32, 32)
    assert set(item) >= {"image", "label", "frame_indices"}


def test_default_run_name(make_gan_cfg):
    cfg = make_gan_cfg(backbone="resnet18", **{"gan.lambda_cycle": 0.0})
    assert Q.default_run_name(cfg) == "gan-full-r18-lam0"
    cfg = make_gan_cfg(backbone="mobilenetv4_conv_s", **{"gan.lambda_cycle": 0.1})
    assert Q.default_run_name(cfg) == "gan-full-mnv4-lam0.1"


def test_smart_cache_is_driven_by_the_trainer(gan_factory, tmp_path):
    trainer = gan_factory(tmp_path, "gan-cache")
    trainer.fit()
    cache = _lines(trainer.paths.cache_hash)
    assert len(cache) >= 5 and all(record["n_items"] == 6 for record in cache)
    assert any(record["n_new"] for record in cache[1:])  # the window advanced between epochs
