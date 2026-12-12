import numpy as np
import pandas as pd
import pytest
import torch

from echocg_osc.export import decode_windows, export_embeddings, load_embeddings, window_mean
from echocg_osc.mimic_echo import MimicEchoDataset, build_dataset
from echocg_osc.models import Encoder, create_backbone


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
    n_clips = len(dataset.data.datalist)  # 4 val clips: 3 annotated + 1 label-free
    assert result.n_windows == n_clips * 4 and (result.k, result.latent_dim) == (3, 8)
    mu, logvar, index = load_embeddings(tmp_path / "emb", "val")
    assert mu.shape == logvar.shape == (n_clips * 4, 3, 8) and mu.dtype == np.float32
    assert np.isfinite(mu).all() and np.isfinite(logvar).all()
    assert len(index) == n_clips * 4 and index["window"].tolist() == list(range(4)) * n_clips
    assert index["clip_id"].nunique() == n_clips
    first = dataset.data.datalist[0]  # the label-free clips sort first within their subject
    assert (
        index["view"].tolist()[:4] == [first["view"] or ""] * 4
        and index["label"].tolist()[:4] == [-1 if first["label"] is None else first["label"]] * 4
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
    assert window_mean(mu).shape == (n_clips * 4, 8)
    with pytest.raises(ValueError):
        window_mean(mu[0])


def test_export_is_deterministic(export_setup, tmp_path):
    dataset, encoder = export_setup
    first = export_embeddings(dataset, encoder, tmp_path / "a", "val", k=3, windows_per_clip=4)
    second = export_embeddings(dataset, encoder, tmp_path / "b", "val", k=3, windows_per_clip=4)
    a, b = np.load(first.mu_path), np.load(second.mu_path)
    assert np.array_equal(a, b) and not np.array_equal(a[:, 0], a[:, 1])  # distinct windows


def test_export_matches_a_direct_forward(export_setup, tmp_path):
    from echocg_osc.models import backbone_stats

    dataset, encoder = export_setup
    result = export_embeddings(dataset, encoder, tmp_path / "emb", "val", k=3, windows_per_clip=4)
    clip, _ = dataset[0]
    mean, std = backbone_stats(encoder.backbone)
    with torch.inference_mode():
        mu, _ = encoder(
            (clip.reshape(-1, 1, 224, 224) - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
        )
    # the first datalist clip occupies the first windows_per_clip blocks of the export
    exported = np.load(result.mu_path).reshape(-1, 4, 3, 8)[0].reshape(-1, 8)
    assert np.allclose(exported, mu.numpy(), atol=1e-5)


def test_decoded_windows_are_the_chain_s_clips(export_setup):
    """``decode_windows`` hands out the val chain's frames as uint8, in datalist order, from
    one process or from several."""
    dataset, _ = export_setup
    entries = dataset.data.datalist
    kwargs = dict(frames_per_clip=3, image_size=224, windows_per_clip=4)
    want = [dataset[i][0] for i in range(len(dataset))]  # float32 clips of the cached chain
    for processes in (1, 2):
        got = list(decode_windows(entries, processes=processes, **kwargs))
        assert len(got) == len(want)
        for clip, expected in zip(got, want, strict=True):
            assert clip.dtype == np.uint8 and clip.shape == expected.shape
            assert np.array_equal(clip.astype(np.float32) / 255.0, expected.numpy())


def test_export_from_decoded_windows_matches_the_loader(export_setup, tmp_path):
    """The export over decoded uint8 windows is the export over the dataset, file for file."""
    dataset, encoder = export_setup
    entries = dataset.data.datalist
    via_loader = export_embeddings(
        dataset, encoder, tmp_path / "loader", "val", k=3, windows_per_clip=4, batch_size=3
    )
    windows = decode_windows(
        entries, frames_per_clip=3, image_size=224, windows_per_clip=4, processes=2
    )
    via_windows = export_embeddings(
        None,
        encoder,
        tmp_path / "windows",
        "val",
        k=3,
        windows_per_clip=4,
        batch_size=3,
        entries=entries,
        windows=windows,
    )
    for loader_path, windows_path in (
        (via_loader.mu_path, via_windows.mu_path),
        (via_loader.logvar_path, via_windows.logvar_path),
    ):
        assert np.array_equal(np.load(loader_path), np.load(windows_path))
    pd.testing.assert_frame_equal(
        pd.read_parquet(via_loader.index_path), pd.read_parquet(via_windows.index_path)
    )
