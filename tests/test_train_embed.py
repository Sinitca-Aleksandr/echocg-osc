"""Tests of the embedding stages: the P-K sampler, batch-hard mining, the schedules, the
two trainer stages and their checkpoints."""

import json
import math
from pathlib import Path

import pytest
import torch

from echocg_osc.export import load_encoder
from echocg_osc.train import load_checkpoint
from echocg_osc.train_embed import (
    EmbedTrainer,
    PKSampler,
    batch_hard_triplets,
    clip_embeddings,
    cosine_distance,
)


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
                (i, max(pos, key=lambda j: d[i, j].item()), max(neg, key=lambda j: d[i, j].item()))
            )
    got = {(int(a), int(p), int(n)) for a, p, n in zip(anchors, positives, negatives, strict=True)}
    assert got == set(expected)


def test_batch_hard_triplets_drop_anchors_without_candidates():
    embeddings = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    anchors, _, _ = batch_hard_triplets(embeddings, [0, 1, 2], [5, 5, 5])
    assert anchors.numel() == 0  # one label, one clip: nothing to mine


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
    frames = (torch.rand(2, 6, 8, 8) * 255).to(torch.uint8)
    mean, std = torch.tensor([0.5, 0.4, 0.3]), torch.tensor([0.25, 0.2, 0.15])

    class Tiny(torch.nn.Module):
        def embed(self, x):
            return x[:, 0]  # a trivial "projection": the normalised first channel

    tiny = Tiny().eval()
    result = clip_embeddings(tiny, frames, mean, std)
    # to_encoder_input broadcasts the single channel to three and normalises per channel
    frames_f = frames.float() / 255.0
    normalised = (frames_f.reshape(-1, 1, 8, 8) - mean.reshape(3, 1, 1)) / std.reshape(3, 1, 1)
    expected = torch.nn.functional.normalize(
        tiny.embed(normalised).view(2, 6, -1).mean(dim=1), dim=-1
    )
    assert result.shape == (2, 64) and torch.allclose(result, expected)
    assert result.norm(dim=-1).tolist() == pytest.approx([1.0, 1.0], abs=1e-6)


# ----- the two stages ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def vae_run(embed_env, tiny_registered):
    embed_env["train_vae"]("vae")
    return "vae"


@pytest.fixture(scope="module")
def head_run(embed_env, vae_run):
    trainer = EmbedTrainer(
        embed_env["make_cfg"](),
        "vae-head",
        stage="head",
        from_run="vae",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    trainer.fit()
    return trainer


def test_stage_head_trains_only_the_head(vae_run, head_run):
    payload = load_checkpoint(head_run.paths.best)
    assert payload["stage"] == "head" and payload["embed_head"] == "linear"
    assert payload["embed_dim"] == 8 and "decoder_state" not in payload
    assert payload["parent"]["run"] == "vae" and payload["parent"]["sha256"]
    parent = load_checkpoint(head_run.paths.root.parent / "vae" / "checkpoints" / "best.pt")
    # the frozen encoder kept the parent's weights (only embed_head.* was trained)
    for key in payload["encoder"]:
        if key.startswith("embed_head"):
            continue
        assert torch.equal(payload["encoder"][key], parent["encoder"][key]), key
    metrics = _lines(head_run.paths.metrics)
    assert {"train_triplet", "train_dist_pos", "train_dist_neg", "train_frac_active"} <= set(
        metrics[0]
    )
    assert {"val_fewshot_acc", "val_proto_acc", "val_triplet"} <= set(metrics[0])
    # max_step_epochs=1 caps every step at one epoch: the counters reset when the cap hits
    assert metrics[0]["step_epoch"] == 0 and metrics[0]["bad_epochs"] == 0
    assert metrics[0]["step"] == 1 and metrics[0]["lr"] == pytest.approx(1e-4)
    env = head_run.paths.env.read_text(encoding="utf-8")
    assert "stage: head" in env and "parent_run: vae" in env
    complete = json.loads(head_run.paths.complete.read_text(encoding="utf-8"))
    assert complete["steps"] and complete["final_lr"] > 0


def test_stage_head_writes_tensorboard_scalars(embed_env, vae_run):
    """Stages 2-3 share the logger: tensorboard=true writes the epoch scalars of the head
    stage next to metrics.jsonl."""
    from tensorboard.backend.event_processing import event_accumulator

    trainer = EmbedTrainer(
        embed_env["make_cfg"](tensorboard=True),
        "vae-head-tb",
        stage="head",
        from_run="vae",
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
def joint_run(embed_env, head_run):
    trainer = EmbedTrainer(
        embed_env["make_cfg"](),
        "vae-joint",
        stage="joint",
        from_run="vae-head",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    trainer.fit()
    return trainer


def test_stage_joint_loads_the_head_and_runs_onecycle(joint_run):
    summary = joint_run.fit()
    assert summary["stage"] == "joint" and summary["parent"]["run"] == "vae-head"
    assert summary["epochs"] == 1
    payload = load_checkpoint(joint_run.paths.best)
    assert payload["stage"] == "joint" and payload["embed_head"] == "linear"
    metrics = _lines(joint_run.paths.metrics)
    assert metrics[0]["lr"] > 0  # the OneCycleLR stepped
    complete = json.loads(joint_run.paths.complete.read_text(encoding="utf-8"))
    assert complete["steps"] is None and complete["epochs"] == 1


def test_encoder_of_an_embed_run_loads_with_a_unit_norm_head(joint_run):
    encoder, payload = load_encoder(joint_run.paths.root, device="cpu")
    assert encoder.l2 and encoder.embed_dim == 8 and not encoder.training
    with torch.no_grad():
        emb = encoder.embed(torch.rand(3, 3, 32, 32))
    assert emb.shape == (3, 8)
    assert emb.norm(dim=-1).tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    assert payload["config"]["backbone"] == "tiny"


def test_a_stage_refuses_a_parent_of_another_latent_dim(embed_env, vae_run):
    trainer = EmbedTrainer(
        embed_env["make_cfg"](latent_dim=16),
        "wrong-latent",
        stage="head",
        from_run="vae",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    with pytest.raises(ValueError, match="latent_dim"):
        trainer.fit()


def test_a_stage_refuses_a_missing_parent(embed_env):
    trainer = EmbedTrainer(
        embed_env["make_cfg"](),
        "no-parent",
        stage="head",
        from_run="never-trained",
        data_root=embed_env["root"],
        split_dir=embed_env["split_dir"],
        device="cpu",
    )
    with pytest.raises(ValueError, match="must be trained"):
        trainer.fit()


def test_stage_head_validates_the_stage_argument(embed_env):
    with pytest.raises(ValueError, match="stage"):
        EmbedTrainer(
            embed_env["make_cfg"](),
            "bad-stage",
            stage="both",
            from_run="vae",
            data_root=embed_env["root"],
            split_dir=embed_env["split_dir"],
            device="cpu",
        )
