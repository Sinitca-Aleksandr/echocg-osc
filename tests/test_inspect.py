import numpy as np
import torch
from PIL import Image

from echocg_osc import sector as S
from echocg_osc.config import SectorConfig
from echocg_osc.inspect import inspect_masks, threshold_fallback
from echocg_osc.mimic_echo import MimicEchoDataset


def test_overlay_fallback_is_the_mask_the_chain_would_use():
    """The orange contour is thresholded on the chain's samples, not on the one frame shown."""
    sector = SectorConfig()
    images = np.zeros((12, 32, 40), dtype=np.float32)
    images[6, 8:24, 10:30] = 200.0  # bright only in the middle frame
    fallback = threshold_fallback(torch.from_numpy(images), sector)
    assert fallback.sum() == 0  # the median of the first, middle and last frame is black
    single = S.image_mask(
        np.rint(images[6:7]).astype(np.uint8), sector.threshold, sector.closing_radius
    )
    assert single.sum() > 0  # the old recipe saw a sector where the chain sees none
    images[0] = images[11] = 200.0
    assert threshold_fallback(images, sector).sum() > 0


def test_inspect_masks_writes_overlays(corpus, split_dir, tmp_path):
    raw = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", prob_threshold=None)
    written = inspect_masks(raw.datalist, tmp_path / "overlays", n=3, seed=0)
    assert len(written) == 3 and len({p.name for p in written}) == 3
    for path in written:
        assert path.is_file() and Image.open(path).size[0] > 0
    again = inspect_masks(raw.datalist, tmp_path / "again", n=3, seed=0)
    assert [p.name for p in again] == [p.name for p in written]  # seeded sample
