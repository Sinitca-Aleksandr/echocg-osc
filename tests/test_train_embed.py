"""Tests of the embedding stages: the P-K sampler, batch-hard mining, the schedules, the
two trainer stages and their checkpoints."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from echocg_osc.export import load_encoder
from echocg_osc.models import register_backbones
from echocg_osc.train import load_checkpoint
from echocg_osc.train_embed import (
    EmbedTrainer,
    PKSampler,
    _closed_accuracy,
    batch_hard_triplets,
    clip_embeddings,
    cosine_distance,
)
from tests.conftest import TinyCNN


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ----- P-K sampler ------------------------------------------------------------------------------
def test_pk_sampler_covers_every_clip_once_per_epoch():
    labels = [0, 0, 1, 1, 1, 1, 1, 1, 2, 2]  # multiples of K: no padded duplicate
    sampler = PKSampler(
        labels, classes_per_batch=2, samples_per_class=2, generator=torch.Generator().manual_seed(0)
    )
    assert sampler.excluded == []
    seen = [index for batch in sampler for index in batch]
    assert sorted(seen) == list(range(10))  # every clip exactly once per epoch
    total_chunks = sum(math.ceil(sum(1 for lab in labels if lab == c) / 2) for c in (0, 1, 2))
    assert len(sampler) == math.ceil(total_chunks / 2)
    for batch in sampler:
        assert len(batch) <= 4  # P classes x K clips
        assert len({labels[i] for i in batch}) <= 2


def test_pk_sampler_pads_a_short_chunk_and_reports_small_classes():
    labels = [0, 0, 1, 1, 1]  # every clip covered once; class 1's tail chunk is padded
    sampler = PKSampler(
        labels, classes_per_batch=2, samples_per_class=2, generator=torch.Generator().manual_seed(0)
    )
    assert sampler.excluded == []
    batches = list(sampler)
    seen = [index for batch in batches for index in batch]
    assert sorted(set(seen)) == list(range(5)) and len(seen) == 6  # exactly one padded duplicate
    counts = {i: seen.count(i) for i in set(seen)}
    duplicated = [i for i, n in counts.items() if n > 1]
    assert len(duplicated) == 1 and labels[duplicated[0]] == 1  # the short class's own clip


def test_pk_sampler_refuses_classes_without_enough_clips():
    generator = torch.Generator().manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="at least"):
        PKSampler([0], classes_per_batch=2, samples_per_class=2, generator=generator)
    sampler = PKSampler([0, 0, 1], classes_per_batch=2, samples_per_class=2, generator=generator)
    assert sampler.excluded == [1]  # the label with a single clip is not trained
    assert list(sampler) == [[0, 1]]  # the DATASET indices of the eligible label's clips


def test_pk_sampler_len_counts_the_round_robin_tail():
    """The epoch ends with the LONGEST class queue running dry, not with the flat
    ``ceil(total_chunks / P)``: here 4 + 1 chunks need 4 passes while the division claims 3,
    and only the passes with >= 2 live class queues yield a minable triplet -- the steps the
    optimizer and the OneCycleLR take on them (the stage-3 total_steps counts those)."""
    labels = [0] * 8 + [1] * 2
    sampler = PKSampler(
        labels, classes_per_batch=2, samples_per_class=2, generator=torch.Generator().manual_seed(0)
    )
    assert len(sampler) == 4
    assert sampler.minable_batches() == 1
    batches = list(sampler)
    assert len(batches) == 4 and sum(len(batch) for batch in batches) == 10


def test_pk_sampler_minable_batches_is_the_second_longest_queue():
    labels = [0] * 80 + [1] * 16
    sampler = PKSampler(
        labels, classes_per_batch=2, samples_per_class=4, generator=torch.Generator().manual_seed(0)
    )
    # chunks: 20 and 4 -> 20 passes, of which only the first 4 carry two classes
    assert len(sampler) == 20
    assert sampler.minable_batches() == 4
    assert sum(len(batch) for batch in sampler) == 96  # every clip exactly once


# ----- triplet mining ---------------------------------------------------------------------------
def test_cosine_distance_matches_one_minus_similarity():
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    b = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    assert torch.allclose(cosine_distance(a, b), torch.tensor([0.0, 1.0]))
    same = cosine_distance(a, a)
    assert torch.allclose(same, torch.zeros(2), atol=1e-6)


def test_batch_hard_triplets_match_a_naive_triple_loop():
    torch.manual_seed(0)
    clips = 6
    k = 2  # frames per clip
    labels = [0, 1, 2, 0, 3, 1]  # per clip; clip 3 is a lone label-0 positive partner
    clip_ids = [c for c in range(clips) for _ in range(k)]
    frame_labels = [labels[c] for c in clip_ids]
    embeddings = torch.nn.functional.normalize(torch.randn(clips * k, 8), dim=-1)
    anchors, positives, negatives = batch_hard_triplets(embeddings, clip_ids, frame_labels)

    d = (1.0 - embeddings @ embeddings.T).detach()
    expected = []
    for i in range(len(embeddings)):
        pos = [
            j
            for j in range(len(embeddings))
            if frame_labels[j] == frame_labels[i] and clip_ids[j] != clip_ids[i]
        ]
        neg = [j for j in range(len(embeddings)) if frame_labels[j] != frame_labels[i]]
        if pos and neg:
            expected.append(
                (i, max(pos, key=lambda j: d[i, j].item()), min(neg, key=lambda j: d[i, j].item()))
            )
    got = {(int(a), int(p), int(n)) for a, p, n in zip(anchors, positives, negatives, strict=True)}
    assert got == set(expected)


def test_batch_hard_triplets_drop_anchors_without_candidates():
    embeddings = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    anchors, _, _ = batch_hard_triplets(embeddings, [0, 1, 2], [5, 5, 5])
    assert anchors.numel() == 0  # one label, one clip: nothing to mine


# ----- few-shot monitoring ------------------------------------------------------------------------
def test_closed_accuracy_maps_a_filtered_support_back_to_class_values():
    """The prototype rows follow the support order, not the class order: a 5-shot support over
    the eligible classes only (here 7 and 9 of {5, 7, 9}) must be scored against class VALUES,
    and the points of classes without a prototype are dropped from the scoring."""
    X = np.asarray(
        [
            [1.0, 0.0],  # class 7
            [0.0, 1.0],  # class 9
            [0.0, 1.0],  # class 9, a second window
            [1.0, 0.0],  # class 5: no prototype in the support -> not scored
        ]
    )
    labels = np.asarray([7, 9, 9, 5])
    support = {7: np.asarray([0]), 9: np.asarray([1, 2])}
    assert _closed_accuracy(X, labels, support) == 1.0


def test_closed_accuracy_full_support_scores_every_class():
    X = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.1, 0.995]])
    labels = np.asarray([5, 9, 5])  # the third point sits in class 9's territory: misclassified
    support = {5: np.asarray([0]), 9: np.asarray([1])}
    assert _closed_accuracy(X, labels, support) == pytest.approx(2.0 / 3.0)


# ----- schedules --------------------------------------------------------------------------------
def test_onecycle_values_at_start_peak_and_end():
    """max_lr = lr * lr_decay = 1e-5 at the defaults; start 4e-7, end min_lr = start / 1e4."""
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1e-4)
    max_lr = 1e-4 * 0.1
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=30,
        pct_start=0.3,
        anneal_strategy="cos",
        div_factor=25.0,
        final_div_factor=1.0e4,
    )
    assert optimizer.param_groups[0]["lr"] == pytest.approx(max_lr / 25.0)
    for _ in range(9):  # pct_start 0.3 of 30 steps: the peak
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(max_lr, rel=1e-2)
    for _ in range(20):
        optimizer.step()
        scheduler.step()
    # the schedule ends exactly at min_lr = initial / final_div_factor (step 29 of 30)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(max_lr / 25.0 / 1.0e4)


def test_clip_embeddings_are_unit_norm_and_uint8_scaled():
    torch.manual_seed(1)
    frames = (torch.rand(2, 6, 8, 8) * 255).to(torch.uint8)  # 2 clips x 2 windows x 3 frames
    mean, std = torch.tensor([0.5, 0.4, 0.3]), torch.tensor([0.25, 0.2, 0.15])

    class Tiny(torch.nn.Module):
        def embed(self, x):
            return x[:, 0]  # a trivial "projection": the normalised first channel

    tiny = Tiny().eval()
    result = clip_embeddings(tiny, frames, mean, std, k=3)
    # to_encoder_input stacks each window's three frames onto the channel axis,
    # normalised per channel; a clip pools the embeddings of its windows
    frames_f = frames.float() / 255.0
    normalised = (frames_f.reshape(4, 3, 8, 8) - mean.reshape(3, 1, 1)) / std.reshape(3, 1, 1)
    expected = torch.nn.functional.normalize(
        tiny.embed(normalised).view(2, 2, -1).mean(dim=1), dim=-1
    )
    assert result.shape == (2, 64) and torch.allclose(result, expected)
    assert result.norm(dim=-1).tolist() == pytest.approx([1.0, 1.0], abs=1e-6)
    with pytest.raises(ValueError, match="multiple of k=3"):
        clip_embeddings(tiny, frames[:, :4], mean, std, k=3)


# ----- the two stages ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ae_run(embed_env, tiny_registered):
    embed_env["train_ae"]("ae")
    return "ae"


@pytest.fixture(scope="module")
def latent_run(embed_env, ae_run):
    trainer = EmbedTrainer(
        embed_env["make_cfg"](),
        "ae-latent",
        stage="latent",
        from_run="ae",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    trainer.fit()
    return trainer


def test_stage_latent_trains_only_the_projection(latent_run):
    payload = load_checkpoint(latent_run.paths.best)
    assert payload["stage"] == "latent" and "embed_head" not in payload
    assert "decoder_state" not in payload
    assert payload["parent"]["run"] == "ae" and payload["parent"]["sha256"]
    parent = load_checkpoint(latent_run.paths.root.parent / "ae" / "checkpoints" / "best.pt")
    # the frozen backbone kept the parent's weights (only head.* was trained)
    for key in payload["encoder"]:
        if key.startswith("head."):
            continue
        assert torch.equal(payload["encoder"][key], parent["encoder"][key]), key
    metrics = _lines(latent_run.paths.metrics)
    assert {
        "train_triplet",
        "train_dist_pos",
        "train_dist_neg",
        "train_frac_active",
        "train_arcface",
    } <= set(metrics[0])
    assert {"val_fewshot_acc", "val_proto_acc", "val_triplet", "val_arcface"} <= set(metrics[0])
    # arcface is off at the default margin: the metric columns exist and stay at zero
    assert metrics[0]["train_arcface"] == 0.0 and metrics[0]["val_arcface"] == 0.0
    # max_step_epochs=1 caps every step at one epoch: the counters reset when the cap hits
    assert metrics[0]["step_epoch"] == 0 and metrics[0]["bad_epochs"] == 0
    assert metrics[0]["step"] == 1 and metrics[0]["lr"] == pytest.approx(1e-4)
    env = latent_run.paths.env.read_text(encoding="utf-8")
    assert "stage: latent" in env and "parent_run: ae" in env
    complete = json.loads(latent_run.paths.complete.read_text(encoding="utf-8"))
    assert complete["steps"] and complete["final_lr"] > 0


def test_embed_checkpoint_records_the_parents_backbone(embed_env):
    """The embedding stages build their encoder from the PARENT checkpoint's backbone, and
    their own checkpoints must record that architecture, never ``cfg.backbone``: the next
    stage and the export rebuild the model from this field, and a parent of another
    backbone would otherwise be reloaded as the config's default (the failure that hit
    every non-resnet joint stage of the overnight sweep)."""
    with register_backbones(tiny2=lambda pretrained: TinyCNN()):
        parent = embed_env["train_ae"]("ae-parent-bb", backbone="tiny2")
        assert load_checkpoint(parent.paths.best)["backbone"] == "tiny2"
        trainer = EmbedTrainer(
            embed_env["make_cfg"](),  # cfg.backbone stays the config default ("tiny")
            "ae-latent-bb",
            stage="latent",
            from_run="ae-parent-bb",
            data_root=embed_env["root"],
            split_dir=embed_env["split_dir"],
            device="cpu",
        )
        trainer.fit()
        payload = load_checkpoint(trainer.paths.best)
        assert payload["backbone"] == "tiny2"  # the stored architecture, not cfg.backbone
        # the next stage / export rebuild the encoder from this field and load the weights
        encoder, _ = load_encoder(trainer.paths.root, device="cpu")
        assert isinstance(encoder.backbone, TinyCNN)


def test_stage_latent_writes_tensorboard_scalars(embed_env, ae_run):
    """Stages 2-3 share the logger: tensorboard=true writes the epoch scalars of the latent
    stage next to metrics.jsonl."""
    from tensorboard.backend.event_processing import event_accumulator

    trainer = EmbedTrainer(
        embed_env["make_cfg"](tensorboard=True),
        "ae-latent-tb",
        stage="latent",
        from_run="ae",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    trainer.fit()
    root = trainer.paths.root
    assert list((root / "tensorboard").glob("events.out.tfevents.*"))
    acc = event_accumulator.EventAccumulator(str(root / "tensorboard"))
    acc.Reload()
    tags = set(acc.Tags()["scalars"])
    assert {"train/triplet", "train/frac_active", "val/fewshot_acc", "lr"} <= tags


@pytest.fixture(scope="module")
def joint_run(embed_env, latent_run):
    trainer = EmbedTrainer(
        embed_env["make_cfg"](),
        "ae-joint",
        stage="joint",
        from_run="ae-latent",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    trainer.fit()
    return trainer


def test_stage_joint_loads_the_projection_and_runs_onecycle(joint_run):
    summary = joint_run.fit()
    assert summary["stage"] == "joint" and summary["parent"]["run"] == "ae-latent"
    assert summary["epochs"] == 1
    payload = load_checkpoint(joint_run.paths.best)
    assert payload["stage"] == "joint" and "embed_head" not in payload
    metrics = _lines(joint_run.paths.metrics)
    assert metrics[0]["lr"] > 0  # the OneCycleLR stepped
    complete = json.loads(joint_run.paths.complete.read_text(encoding="utf-8"))
    assert complete["steps"] is None and complete["epochs"] == 1


def test_encoder_of_an_embed_run_loads_with_a_unit_norm_latent(joint_run):
    encoder, payload = load_encoder(joint_run.paths.root, device="cpu")
    assert not encoder.training
    with torch.no_grad():
        emb = encoder.embed(torch.rand(3, 3, 32, 32))
    assert emb.shape == (3, 8)
    assert emb.norm(dim=-1).tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    assert payload["config"]["backbone"] == "tiny"


def test_a_stage_refuses_a_parent_of_another_latent_dim(embed_env, ae_run):
    trainer = EmbedTrainer(
        embed_env["make_cfg"](latent_dim=16),
        "wrong-latent",
        stage="latent",
        from_run="ae",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    with pytest.raises(ValueError, match="latent_dim"):
        trainer.fit()


def test_a_stage_refuses_a_parent_of_another_recipe(embed_env):
    """A parent trained before the window-channels input recipe has no marker in its
    checkpoint: stages 2-3 refuse it instead of training on a foreign recipe."""
    from echocg_osc.train import save_payload

    parent = embed_env["out_root"] / "recipe-less-parent" / "checkpoints"
    parent.mkdir(parents=True)
    save_payload(parent / "best.pt", {"latent_dim": 8})
    trainer = EmbedTrainer(
        embed_env["make_cfg"](),
        "old-recipe",
        stage="latent",
        from_run="recipe-less-parent",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    with pytest.raises(ValueError, match="input recipe"):
        trainer.fit()


def test_stage_joint_refuses_a_parent_of_another_feature_normalisation(embed_env, latent_run):
    """Stage 3 continues the parent's embedding: a latent run trained with
    ``normalize_features`` cannot be continued without it (the latent stage itself may
    enable it over a plain stage-1 parent -- its head then only serves as the init)."""
    trainer = EmbedTrainer(
        embed_env["make_cfg"](
            embed={
                "margin": 0.2,
                "classes_per_batch": 2,
                "samples_per_class": 2,
                "joint_epochs": 1,
                "normalize_features": True,
            }
        ),
        "joint-nf-mismatch",
        stage="joint",
        from_run="ae-latent",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    with pytest.raises(ValueError, match="normalize_features"):
        trainer.fit()


def test_latent_feature_normalisation_roundtrips_through_the_checkpoint(embed_env, ae_run):
    """Stage 2 over a plain stage-1 parent may enable ``normalize_features``; the flag is
    stored in the checkpoint and ``load_encoder`` rebuilds the same forward pass, whose
    output is still the unit-sphere latent."""
    trainer = EmbedTrainer(
        embed_env["make_cfg"](
            embed={
                "margin": 0.2,
                "classes_per_batch": 2,
                "samples_per_class": 2,
                "joint_epochs": 1,
                "normalize_features": True,
            }
        ),
        "ae-latent-nf",
        stage="latent",
        from_run="ae",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    trainer.fit()
    payload = load_checkpoint(trainer.paths.best)
    assert payload["normalize_features"] is True
    encoder, _payload = load_encoder(trainer.paths.root, device="cpu")
    assert encoder.normalize_features is True
    with torch.no_grad():
        emb = encoder.embed(torch.rand(2, 3, 32, 32))
    assert emb.shape == (2, 8)
    assert emb.norm(dim=-1).tolist() == pytest.approx([1.0, 1.0], abs=1e-6)


# ----- the arcface term --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def latent_run_af(embed_env, ae_run):
    trainer = EmbedTrainer(
        embed_env["make_cfg"](
            embed={
                "margin": 0.2,
                "classes_per_batch": 2,
                "samples_per_class": 2,
                "joint_epochs": 1,
                "arcface_margin": 0.5,
            }
        ),
        "ae-latent-af",
        stage="latent",
        from_run="ae",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    trainer.fit()
    return trainer


def test_arcface_trains_with_the_triplet_and_is_logged(latent_run_af):
    """The arcface loss rides on the same batches as the triplet, is logged per epoch on
    both sides, and its weights stay out of the checkpoint (training machinery only)."""
    assert latent_run_af.arcface is not None
    metrics = _lines(latent_run_af.paths.metrics)
    assert metrics[0]["train_arcface"] > 0.0
    assert metrics[0]["val_arcface"] > 0.0
    payload = load_checkpoint(latent_run_af.paths.best)
    assert not any(key.startswith("arcface") for key in payload["encoder"])


def test_a_stage_refuses_a_missing_parent(embed_env):
    trainer = EmbedTrainer(
        embed_env["make_cfg"](),
        "no-parent",
        stage="latent",
        from_run="never-trained",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    with pytest.raises(ValueError, match="must be trained"):
        trainer.fit()


def test_a_stage_validates_the_stage_argument(embed_env):
    with pytest.raises(ValueError, match="stage"):
        EmbedTrainer(
            embed_env["make_cfg"](),
            "bad-stage",
            stage="both",
            from_run="ae",
            data_root=embed_env["root"],
            split_dir=embed_env["split_dir"],
            device="cpu",
        )
