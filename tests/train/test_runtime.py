import numpy as np
import pytest
import torch

from echocg_osc.data.mimic_echo import MimicEchoDataset, build_dataset
from echocg_osc.models.backbones import create_backbone
from echocg_osc.models.vae import Encoder
from echocg_osc.taxonomy.views import view_index
from echocg_osc.train.runtime import export_embeddings, load_embeddings, window_mean


@pytest.fixture
def export_setup(corpus, split_dir, tiny_backbone):
    raw = MimicEchoDataset(corpus["mimic_root"], split_dir, split="val", prob_threshold=None)
    dataset = build_dataset(
        corpus["mimic_root"],
        split_dir,
        split="val",
        frames_per_clip=3,
        windows_per_clip=4,
        seed=0,
        num_workers=2,
        raw=raw,
    )
    encoder = Encoder(create_backbone("tiny"), latent_dim=8).eval()
    return dataset, encoder


def test_export_embeddings_shapes_and_index(export_setup, tmp_path):
    dataset, encoder = export_setup
    result = export_embeddings(
        dataset, encoder, tmp_path / "emb", "val", k=3, windows_per_clip=4, batch_size=2
    )
    assert result.n_windows == 4 and (result.k, result.latent_dim) == (3, 8)
    mu, logvar, index = load_embeddings(tmp_path / "emb", "val")
    assert mu.shape == logvar.shape == (4, 3, 8) and mu.dtype == np.float32
    assert np.isfinite(mu).all() and np.isfinite(logvar).all()
    assert len(index) == 4 and index["window"].tolist() == [0, 1, 2, 3]
    assert index["clip_id"].nunique() == 1
    view = dataset.data.datalist[0]["view"]
    assert (
        index["view"].tolist() == [view] * 4 and index["label"].tolist() == [view_index(view)] * 4
    )
    assert set(index.columns) == {
        "window_id",
        "clip_id",
        "subject_id",
        "view",
        "confidence",
        "label",
        "window",
    }
    assert window_mean(mu).shape == (4, 8)
    with pytest.raises(ValueError):
        window_mean(mu[0])


def test_export_is_deterministic(export_setup, tmp_path):
    dataset, encoder = export_setup
    first = export_embeddings(dataset, encoder, tmp_path / "a", "val", k=3, windows_per_clip=4)
    second = export_embeddings(dataset, encoder, tmp_path / "b", "val", k=3, windows_per_clip=4)
    a, b = np.load(first.mu_path), np.load(second.mu_path)
    assert np.array_equal(a, b) and not np.array_equal(a[:, 0], a[:, 1])  # distinct windows


def test_export_matches_a_direct_forward(export_setup, tmp_path):
    from echocg_osc.models.backbones import backbone_stats

    dataset, encoder = export_setup
    result = export_embeddings(dataset, encoder, tmp_path / "emb", "val", k=3, windows_per_clip=4)
    clip, _ = dataset[0]
    mean, std = backbone_stats(encoder.backbone)
    with torch.inference_mode():
        mu, _ = encoder(
            (clip.reshape(-1, 1, 224, 224) - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
        )
    assert np.allclose(np.load(result.mu_path).reshape(-1, 8), mu.numpy(), atol=1e-5)
