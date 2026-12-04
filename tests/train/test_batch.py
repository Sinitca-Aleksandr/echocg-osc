import pytest
import torch

from echocg_osc.train.batch import erode_mask, prepare_batch_on_device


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
