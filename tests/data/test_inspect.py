from PIL import Image

from echocg_osc.data.inspect import inspect_masks
from echocg_osc.data.mimic_echo import MimicEchoDataset


def test_inspect_masks_writes_overlays(corpus, split_dir, tmp_path):
    raw = MimicEchoDataset(corpus["mimic_root"], split_dir, split="train", prob_threshold=None)
    written = inspect_masks(raw.datalist, tmp_path / "overlays", n=3, seed=0)
    assert len(written) == 3 and len({p.name for p in written}) == 3
    for path in written:
        assert path.is_file() and Image.open(path).size[0] > 0
    again = inspect_masks(raw.datalist, tmp_path / "again", n=3, seed=0)
    assert [p.name for p in again] == [p.name for p in written]  # seeded sample
