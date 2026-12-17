"""MONAI transform pipelines for cine DICOM data (MIMIC-IV-ECHO, CAMEO), MONAI 1.6.

Same skeleton as the EchoView reference chain: pydicom read of the full cine ->
grayscale -> resize -> uint8 cast -> K-frame selection -> intensity scaling ->
(train) moderate Gaussian noise -> (train, coarse dropout) an input copy ->
tensor. Kept from this repository's design:

- :class:`DicomCineReader` (the reference's pydicom-backed ``ImageReader``) also resolves the
  clip's sector mask from the DICOM Ultrasound Region Calibration module (threshold on the
  pixels as fallback, full frame last) and reports its source;
- frames are padded to a physical square before the resize, so 708x1016 cines are not squashed;
- grayscale conversion handles MONOCHROME1 and more than 8 bits besides the RGB luma;
- intensity scaling is the fixed 0..255 -> [0, 1] map (not a per-clip min/max), as the
  reconstruction target of the study is defined in [0, 1].

Verified MONAI 1.6 behaviour this module relies on (checked against the pinned install):

- the built-in ``PydicomReader`` mangles multiframe ultrasound DICOMs, hence the custom reader;
  the cine is kept as ``(N, H, W)`` frames-leading throughout, and ``Resized`` treats such an
  array as a batch of frames (``img.ndim - 1`` spatial dims), while the per-frame Gaussian
  noise is element-wise and so frame-count independent;
- :class:`~monai.data.PersistentDataset` (``PersistentClipDataset``) caches outcomes BEFORE the
  first ``RandomizableTrait`` (or non-``Transform``) in one file per clip on disk, written on
  first use by the calling process and read back with ``torch.load`` on later uses: for train
  the first random is the random-start frame selection, so the cache file holds the whole
  preprocessed clip and the selection + augmentation run fresh per access; for val/test nothing
  is random and the entire chain -- through its output adapter -- is cached.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import pydicom.encaps
import torch
from monai.config.type_definitions import PathLike
from monai.data import Dataset as MonaiDataset
from monai.data import ImageReader, MetaTensor, PersistentDataset, SmartCacheDataset
from monai.transforms import (
    CastToTyped,
    Compose,
    CopyItemsd,
    Lambda,
    Lambdad,
    LoadImaged,
    MapTransform,
    RandCoarseDropoutd,
    RandGaussianNoised,
    Randomizable,
    RandomizableTrait,
    Resized,
    ScaleIntensityRanged,
    ToTensord,
    Transform,
    convert_to_contiguous,
)
from monai.utils import MAX_SEED, ensure_tuple
from PIL import Image
from pydicom.pixels import pixel_array as _decode_pixel_frame
from torch.utils.data import Dataset, default_collate

from echocg_osc import sector as sector_lib
from echocg_osc.config import SectorConfig

_DCM_SUFFIXES = (".dcm", ".dicom")
_JPEG_BASELINE = "1.2.840.10008.1.2.4.50"

#: Optional lock held while a DICOM is opened. A multi-process export sets one shared by its
#: decoding processes, so that a rotational disk is read one file at a time, in order,
#: instead of being sought by every reader at once.
DISK_LOCK: AbstractContextManager | None = None


#: BT.601 luma weights for RGB -> grayscale.
LUMA = (0.299, 0.587, 0.114)


# ----- pure helpers ------------------------------------------------------------------------------
def to_grayscale(
    frame: np.ndarray,
    photometric: str,
    bits_allocated: int,
    smallest: int | None = None,
    largest: int | None = None,
) -> np.ndarray:
    """Convert one decoded frame (uint8/uint16, ``[H,W]`` or ``[H,W,3]``) to float32 in [0, 1].

    Colour frames (pydicom already turned ``YBR_*`` into RGB) become BT.601 luma. More than
    8 bits are rescaled by ``Smallest/LargestImagePixelValue`` when valid, else by the type
    maximum. ``MONOCHROME1`` is inverted so that bright means high echo amplitude.
    """
    return to_grayscale_stack(
        np.asarray(frame)[None], photometric, bits_allocated, smallest, largest
    )[0]


def to_grayscale_stack(
    frames: np.ndarray,
    photometric: str,
    bits_allocated: int,
    smallest: int | None = None,
    largest: int | None = None,
) -> np.ndarray:
    """:func:`to_grayscale` for a whole ``(N, H, W[, C])`` clip: ``(N, H, W)`` float32 in [0, 1].

    The same values as the frame-by-frame conversion, in one float32 array per clip that the
    steps modify in place: a cine is hundreds of megabytes of float32 on the way to a uint8
    cache, and every extra copy of it was paid for each decode.
    """
    if frames.ndim == 4 and frames.shape[-1] == 1:
        frames = frames[..., 0]  # single sample per pixel with a trailing axis
    if frames.ndim == 4:
        luma = np.asarray(LUMA, dtype=np.float32)
        img = frames.astype(np.float32) @ luma / 255.0
        return np.clip(img, 0.0, 1.0, out=img)  # the weights may round above 1 on white
    img = frames.astype(np.float32)
    if bits_allocated > 8:
        if smallest is not None and largest is not None and largest > smallest:
            img -= float(smallest)
            img /= float(largest - smallest)
        else:
            img /= float(np.iinfo(frames.dtype).max)
        np.clip(img, 0.0, 1.0, out=img)  # pixels outside the stated range
    else:
        img /= 255.0
    if str(photometric).upper() == "MONOCHROME1":
        img = 1.0 - img
    return img  # an 8-bit grayscale frame cannot leave [0, 1]


def _spacing_holder(ds: pydicom.Dataset) -> pydicom.Dataset | None:
    """Dataset or region item carrying ``PhysicalDeltaX/Y`` (they normally sit in region items)."""
    if ds.get("PhysicalDeltaX") is not None:
        return ds
    candidates: list[Any] = [ds.get("SequenceOfUltrasoundRegions")]
    for key in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        groups = ds.get(key)
        if groups is not None and len(groups) > 0:
            candidates.append(groups[0].get("SequenceOfUltrasoundRegions"))
    for seq in candidates:
        if seq is None:
            continue
        for item in seq:
            if item.get("PhysicalDeltaX") is not None:
                return item
    return None


def physical_aspect(ds: pydicom.Dataset, tolerance: float = 0.02) -> float:
    """Pixel aspect (physical width / height of a pixel) used for padding.

    Returns ``PhysicalDeltaX / PhysicalDeltaY`` when both are positive and differ by more than
    *tolerance* (anisotropic pixels), else ``1.0`` (square pixels, pad by pixel counts). The
    deltas are those of the region the sector mask is built from
    (:func:`echocg_osc.sector.largest_region`), so padding and mask describe the same region of
    a clip that carries several; without such a region they come from the dataset or its first
    region item carrying them. Deltas whose axes carry different units (an angular x axis next
    to a linear y axis) are not a pixel aspect: ``1.0``.
    """
    found = sector_lib.largest_region(ds)
    holder = found[0] if found is not None else _spacing_holder(ds)
    if holder is None:
        return 1.0
    dx, dy = holder.get("PhysicalDeltaX"), holder.get("PhysicalDeltaY")
    if dx is None or dy is None:
        return 1.0
    units = (holder.get("PhysicalUnitsXDirection"), holder.get("PhysicalUnitsYDirection"))
    if units[0] is not None and units[1] is not None and int(units[0]) != int(units[1]):
        return 1.0
    dx, dy = float(dx), float(dy)
    if dx <= 0 or dy <= 0:
        return 1.0
    aspect = dx / dy
    return aspect if abs(aspect - 1.0) > tolerance else 1.0


def pad_to_square_spec(width: int, height: int, aspect: float = 1.0) -> tuple[int, int, int, int]:
    """``(top, bottom, left, right)`` padding that makes an ``height x width`` frame square.

    A pixel is *aspect* times wider than tall; padding is split evenly, the larger half at the
    end so that no padding is needed for a frame that is already square.
    """
    if width < 1 or height < 1:
        raise ValueError(f"degenerate frame shape {(height, width)}")
    side = max(width * aspect, float(height))
    out_w = max(width, int(round(side / aspect)))
    out_h = max(height, int(round(side)))
    pad_x, pad_y = out_w - width, out_h - height
    return pad_y // 2, pad_y - pad_y // 2, pad_x // 2, pad_x - pad_x // 2


def evenly_spaced(n_positions: int, m: int) -> list[int]:
    """*m* sorted, unique positions evenly spaced over ``range(n_positions)``.

    With fewer positions than *m*, every position is returned (the count is then below *m*).
    """
    if m < 1:
        raise ValueError("m must be >= 1")
    if m > n_positions:
        return list(range(n_positions))
    return sorted({int(round(x)) for x in np.linspace(0, n_positions - 1, m)})


def _native_frame_bytes(img) -> int:
    """Bytes of one frame of uncompressed pixel data; ``0`` when it cannot be told.

    Samples per pixel come from the header, except for the chroma-subsampled photometric
    interpretations, whose native layout is fixed: ``YBR_FULL_422`` stores 2 bytes and
    ``YBR_FULL_420`` 3 bytes for every two pixels.
    """
    rows, cols = int(img.get("Rows", 0)), int(img.get("Columns", 0))
    bits = int(img.get("BitsAllocated", 8))
    if rows <= 0 or cols <= 0 or bits <= 0 or bits % 8:
        return 0
    photometric = str(img.get("PhotometricInterpretation", "")).upper()
    if photometric == "YBR_FULL_422":
        per_pixel = 2.0
    elif photometric == "YBR_FULL_420":
        per_pixel = 1.5
    else:
        per_pixel = float(int(img.get("SamplesPerPixel", 1)))
    frame = rows * cols * per_pixel * (bits // 8)
    return int(frame) if frame.is_integer() else 0


# ----- reader ------------------------------------------------------------------------------------
class DicomCineReader(ImageReader):
    """pydicom-backed MONAI ``ImageReader`` for multiframe cine DICOMs.

    Reads the FULL file (never ``stop_before_pixels``) and returns the pixel
    array in its native pydicom layout: ``(N, H, W)`` for MONOCHROME clips,
    ``(N, H, W, 3|4)`` for color clips (pydicom 3 auto-converts YBR
    photometric interpretations to RGB via BT.601).

    ``meta`` carries what the later transforms need: photometric interpretation
    and bit depth for the grayscale step, the physical pixel aspect for
    pad-to-square and -- with ``with_mask`` -- the clip's sector mask (from the
    DICOM region calibration module, else a threshold on the pixels, else the
    full frame) together with its source (``dicom`` / ``image`` / ``full``).

    JPEG Baseline 8-bit multiframes (the MIMIC-IV-ECHO format) decode through Pillow as
    BT.601 luma directly -- ``(N, H, W)`` uint8 instead of the pydicom ``(N, H, W, 3)``
    RGB layout, within +-3/255 of it and over an order of magnitude faster; every other
    format keeps the exact pydicom layout and values.

    With ``lazy_frames=True`` the pixel data is NOT decoded frame by frame up front: the
    reader uses ``frame_selector`` (typically ``SelectKFramesd.select``) to get the indices of
    the frames the chain will keep and decodes only those, so a no-cache chain costs K frame
    decodes per access instead of the whole cine. The selection math, the audit key
    ``meta["frame_indices"]`` and the outputs stay identical to the standard order.
    """

    def __init__(
        self,
        with_mask: bool = False,
        sector: SectorConfig | None = None,
        lazy_frames: bool = False,
        frame_selector: Callable[[int], Sequence[int]] | None = None,
    ) -> None:
        self.with_mask = bool(with_mask)
        self.sector = sector or SectorConfig()
        self.lazy_frames = bool(lazy_frames)
        self.frame_selector = frame_selector

    def verify_suffix(self, filename: Any) -> bool:
        return all(str(name).lower().endswith(_DCM_SUFFIXES) for name in ensure_tuple(filename))

    def read(self, data: PathLike | list[PathLike]):
        names = ensure_tuple(data)
        if DISK_LOCK is None:
            imgs = [pydicom.dcmread(str(name)) for name in names]
        else:
            # one rotational disk, read by many processes: the lock is held for the bytes alone
            # (a few milliseconds), never for parsing them (a tenth of a second per clip)
            with DISK_LOCK:
                blobs = [Path(name).read_bytes() for name in names]
            imgs = [pydicom.dcmread(BytesIO(blob)) for blob in blobs]
        return imgs if len(imgs) > 1 else imgs[0]

    @staticmethod
    def _decode_jpeg_luma(img, indices: Sequence[int] | None = None) -> np.ndarray | None:
        """Frames of a JPEG Baseline multiframe cine as BT.601 luma, ``(len(indices), H, W)``.

        Pillow (libjpeg-turbo) decodes the encapsulated JPEG frames and takes the luma channel
        in a single pass -- over an order of magnitude faster than the per-frame pydicom decode
        with its YBR->RGB conversion and buffer copies, and the chain turns every clip into
        grayscale anyway (measured within +-3/255 of the pydicom RGB path on MIMIC-IV-ECHO).
        Returns ``None`` when the clip is not an 8-bit JPEG Baseline multiframe or any frame
        fails to decode, so the caller falls back to the exact pydicom path.
        """
        if str(getattr(img.file_meta, "TransferSyntaxUID", "")) != _JPEG_BASELINE:
            return None
        n_frames = int(img.get("NumberOfFrames", 1))
        if n_frames <= 1 or int(img.get("BitsAllocated", 8)) != 8:
            return None
        try:
            frames = list(
                pydicom.encaps.generate_frames(img["PixelData"].value, number_of_frames=n_frames)
            )
            picked = frames if indices is None else [frames[int(i)] for i in indices]
            decoded = [Image.open(BytesIO(frame)).convert("L") for frame in picked]
            return np.stack([np.asarray(frame, dtype=np.uint8) for frame in decoded])
        except Exception:
            return None

    def get_data(self, img) -> tuple[np.ndarray, dict]:
        if self.lazy_frames:
            return self._get_data_lazy(img)
        gray = self._decode_jpeg_luma(img)
        if gray is not None:
            arr = gray[None] if gray.ndim == 2 else gray
            meta: dict = {
                "spatial_shape": [int(arr.shape[1]), int(arr.shape[2])],
                "original_channel_dim": "no_channel",
                "space": "RAS",
                "photometric": str(img.get("PhotometricInterpretation", "")),
                "bits_allocated": 8,
                "smallest": None,
                "largest": None,
                "pixel_aspect": physical_aspect(img),
            }
            if self.with_mask:
                gray_samples = self._grayscale_samples(arr, meta)
                mask, source = sector_lib.resolve_mask(
                    img, gray_samples, tuple(meta["spatial_shape"]), self.sector
                )
                meta["sector_mask"] = mask
                meta["mask_source"] = source
            return arr, meta
        arr = np.asarray(img.pixel_array)
        n_declared = int(img.get("NumberOfFrames", 1))
        if arr.ndim == 2:  # single-frame monochrome file -> N=1
            arr = arr[None]
        elif arr.ndim == 3 and n_declared <= 1 and int(img.get("SamplesPerPixel", 1)) in (3, 4):
            arr = arr[None]  # single-frame COLOR file: (H, W, 3|4), not frames-leading
        if arr.ndim == 4 and arr.shape[-1] in (3, 4):
            original_channel_dim: Any = int(arr.shape[-1])
        elif arr.ndim == 3:
            original_channel_dim = "no_channel"
        else:
            raise ValueError(
                f"cine DICOM must have shape (N, H, W) or (N, H, W, 3|4); got {arr.shape}"
            )
        smallest = img.get("SmallestImagePixelValue")
        largest = img.get("LargestImagePixelValue")
        meta: dict = {
            "spatial_shape": [int(arr.shape[1]), int(arr.shape[2])],
            "original_channel_dim": original_channel_dim,
            "space": "RAS",
            "photometric": str(img.get("PhotometricInterpretation", "")),
            "bits_allocated": int(img.get("BitsAllocated", 8)),
            "smallest": int(smallest) if smallest is not None else None,
            "largest": int(largest) if largest is not None else None,
            "pixel_aspect": physical_aspect(img),
        }
        if self.with_mask:
            gray = self._grayscale_samples(arr, meta)
            mask, source = sector_lib.resolve_mask(
                img, gray, tuple(meta["spatial_shape"]), self.sector
            )
            meta["sector_mask"] = mask
            meta["mask_source"] = source
        return arr, meta

    @staticmethod
    def stored_frame_count(img) -> int | None:
        """The frames the pixel data holds, read from its layout and never decoded.

        Encapsulated pixel data: the entries of the basic offset table (one per frame) or,
        when the table is empty, its fragments (one per frame in the MIMIC-IV-ECHO writer).
        Native pixel data: its byte length over the size of one frame. ``None`` when there is
        no pixel data or no frame size.
        """
        pixel = img.get("PixelData")
        if pixel is None:
            return None
        data = pixel.value if hasattr(pixel, "value") else pixel  # element or raw bytes
        syntax = getattr(img.file_meta, "TransferSyntaxUID", None)
        if syntax is not None and syntax.is_encapsulated:
            offsets = pydicom.encaps.parse_basic_offsets(data)
            if offsets:
                return len(offsets)
            return sum(1 for _ in pydicom.encaps.generate_fragments(data))
        frame_bytes = _native_frame_bytes(img)
        return len(data) // frame_bytes if frame_bytes else None

    def _get_data_lazy(self, img) -> tuple[np.ndarray, dict]:
        declared = int(img.get("NumberOfFrames", 1))
        stored = self.stored_frame_count(img)
        # The chain selects from the frames the pixels hold, as the cached chain does: a cine
        # whose header declares more frames than were written must not ask for frames that are
        # not there, nor pick other windows than the no-cache paths' cached counterpart.
        n_frames = declared if stored is None else min(declared, stored)
        if n_frames <= 1:  # single frame: nothing to skip, decode straight away
            arr, meta = self._get_data_lazy_eager(img)
            if self.frame_selector is not None:
                indices = [int(i) % arr.shape[0] for i in self.frame_selector(arr.shape[0])]
                arr = np.ascontiguousarray(arr[indices])
                meta["frame_indices"] = indices
            return arr, meta
        rows, cols = int(img.Rows), int(img.Columns)
        samples_per_pixel = int(img.get("SamplesPerPixel", 1))
        smallest = img.get("SmallestImagePixelValue")
        largest = img.get("LargestImagePixelValue")
        meta: dict = {
            "spatial_shape": [rows, cols],
            "original_channel_dim": (
                samples_per_pixel if samples_per_pixel in (3, 4) else "no_channel"
            ),
            "space": "RAS",
            "photometric": str(img.get("PhotometricInterpretation", "")),
            "bits_allocated": int(img.get("BitsAllocated", 8)),
            "smallest": int(smallest) if smallest is not None else None,
            "largest": int(largest) if largest is not None else None,
            "pixel_aspect": physical_aspect(img),
        }
        if self.with_mask:
            gray = self._grayscale_samples_lazy(img, meta, n_frames)
            mask, source = sector_lib.resolve_mask(img, gray, (rows, cols), self.sector)
            meta["sector_mask"] = mask
            meta["mask_source"] = source
        indices = (
            [int(i) % n_frames for i in self.frame_selector(n_frames)]
            if self.frame_selector is not None
            else list(range(n_frames))
        )
        try:
            arr = self._decode_jpeg_luma(img, indices)
            if arr is None:
                frames = [_decode_pixel_frame(img, index=i) for i in indices]
                arr = np.stack(frames, axis=0)
        except Exception:  # noqa: BLE001 - the layout lied after all: decode everything instead
            return self._get_data_lazy_eager(img)
        if arr.ndim == 2:  # single channel-less frame -> N=1
            arr = arr[None]
        meta["frame_indices"] = indices
        return arr, meta

    def _get_data_lazy_eager(self, img):
        saved, self.lazy_frames = self.lazy_frames, False
        try:
            return self.get_data(img)
        finally:
            self.lazy_frames = saved

    @staticmethod
    def _grayscale_samples_lazy(img, meta: dict, n_frames: int) -> np.ndarray:
        """Up to three decoded frames as uint8 grayscale, input of the threshold mask fallback."""
        idx = sorted({0, n_frames // 2, n_frames - 1})
        gray = DicomCineReader._decode_jpeg_luma(img, idx)
        if gray is not None:
            return gray
        frames = [_decode_pixel_frame(img, index=i) for i in idx]
        return DicomCineReader._samples_to_uint8(np.stack(frames), meta)

    @staticmethod
    def _grayscale_samples(arr: np.ndarray, meta: dict) -> np.ndarray:
        """Up to three frames as uint8 grayscale, the input of the threshold-based mask fallback."""
        idx = sorted({0, arr.shape[0] // 2, arr.shape[0] - 1})
        return DicomCineReader._samples_to_uint8(arr[idx], meta)

    @staticmethod
    def _samples_to_uint8(frames: np.ndarray, meta: dict) -> np.ndarray:
        """Grayscale of a few frames on the 0..255 scale, rounded to uint8."""
        gray = to_grayscale_stack(
            frames, meta["photometric"], meta["bits_allocated"], meta["smallest"], meta["largest"]
        )
        gray *= 255.0
        return np.rint(gray).astype(np.uint8)


# ----- transforms --------------------------------------------------------------------------------
class ToGrayscaled(MapTransform):
    """``(N, H, W, 3|4) -> (N, H, W)`` float32 on the 0..255 scale with the fixed
    0.299/0.587/0.114 luma weights; ``(N, H, W)`` input is only rescaled (16-bit) or
    inverted (MONOCHROME1). Kept on the 0..255 scale so the uint8 cast keeps the full range.

    The photometric interpretation and bit depth are read from ``"<key>_meta_dict"``, which
    :class:`DicomCineReader` fills and ``LoadImaged(image_only=False)`` stores.
    """

    def __init__(self, keys, allow_missing_keys: bool = False) -> None:
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            meta = d[f"{key}_meta_dict"]
            gray = to_grayscale_stack(
                np.asarray(d[key]),
                meta["photometric"],
                meta["bits_allocated"],
                meta["smallest"],
                meta["largest"],
            )
            gray *= 255.0  # in [0, 255]: the scale that keeps the full range through the cast
            d[key] = torch.as_tensor(gray, dtype=torch.float32)
        return d


class SectorMaskd(MapTransform):
    """Move the clip's sector mask from ``"<key>_meta_dict"`` to ``"mask"`` as float ``(1, H, W)``.

    The mask is native resolution; later transforms pad and resize it with the frames.
    """

    def __init__(self, keys="image", allow_missing_keys: bool = False) -> None:
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            meta = d[f"{key}_meta_dict"]
            mask = meta.pop("sector_mask")
            d["mask"] = torch.as_tensor(np.asarray(mask, dtype=np.float32))[None]
            d["mask_source"] = meta.pop("mask_source")
        return d


class PadToSquared(MapTransform):
    """Pad the last two axes of ``(N, H, W)`` frames (and the mask) to a physical square.

    A pixel is ``pixel_aspect`` (from ``"<key>_meta_dict"``) times wider than tall; black
    padding is split evenly so the sector keeps its true proportions through the resize.
    """

    def __init__(self, keys, allow_missing_keys: bool = False) -> None:
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        aspect = float(d[f"{self.keys[0]}_meta_dict"].get("pixel_aspect", 1.0))
        for key in self.key_iterator(d):
            img = d[key]
            height, width = img.shape[-2:]
            top, bottom, left, right = pad_to_square_spec(int(width), int(height), aspect)
            pad = (left, right, top, bottom)
            if isinstance(img, torch.Tensor):
                d[key] = torch.nn.functional.pad(img, pad)
            else:
                pad_width = [(0, 0)] * (img.ndim - 2) + [(top, bottom), (left, right)]
                d[key] = np.pad(img, pad_width)
        return d


class SelectKFramesd(MapTransform):
    """Select K frames from a ``(N, H, W)`` clip: sequential indices with a stride (fixed start).

    Index rule (frame count ``n`` comes from the LOADED PIXELS):

    - ``eff_stride = stride``, clamped to ``max(1, (n-1)//(k-1))`` when ``k > 1`` and
      ``n < (k-1)*stride + 1``;
    - ``last = max(0, n - (k-1)*eff_stride - 1)`` is the latest admissible start;
    - ``windows_per_clip = 1``: the fixed ``start`` clamped to ``last``;
      ``windows_per_clip = m > 1``: ``m`` windows whose starts are evenly spaced over
      ``[0, last]`` (validation / export), stacked frame-leading as ``(m*k, H, W)``; a clip
      too short for ``m`` distinct windows repeats its first ones, so the count is always ``m``;
    - ``indices = (start + eff_stride * arange(k)) % n`` -- for ``n < k`` this is a
      deterministic cyclic tiling.

    Also writes the audit key ``"frame_indices"`` (list of ints) into the result dict.
    """

    def __init__(
        self,
        keys,
        k: int,
        stride: int = 1,
        start: int = 0,
        windows_per_clip: int = 1,
    ) -> None:
        super().__init__(keys)
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if int(windows_per_clip) < 1:
            raise ValueError(f"windows_per_clip must be >= 1, got {windows_per_clip}")
        self.k = int(k)
        self.stride = max(1, int(stride))
        self.start = int(start)
        self.windows_per_clip = int(windows_per_clip)

    def select(self, n: int) -> list[int]:
        stride = self.stride
        if self.k > 1 and n < (self.k - 1) * stride + 1:
            stride = max(1, (n - 1) // (self.k - 1))
        last = max(0, n - (self.k - 1) * stride - 1)
        if self.windows_per_clip > 1:
            starts = evenly_spaced(last + 1, self.windows_per_clip)
            # always exactly m windows, so clips of one batch share one shape
            starts = [starts[i % len(starts)] for i in range(self.windows_per_clip)]
        else:
            starts = [self._draw_start(last)]
        offsets = stride * np.arange(self.k)
        return [int(i) for start in starts for i in (start + offsets) % n]

    def _draw_start(self, last: int) -> int:
        return int(min(max(self.start, 0), last))

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            img = d[key]
            if img.ndim < 3:
                raise ValueError(
                    f"expected a frames-leading (N, H, W) clip, got {tuple(img.shape)}"
                )
            picked = self.select(int(img.shape[0]))
            d[key] = img[picked]
            d["frame_indices"] = picked
        return d


class RandSelectKFramesd(Randomizable, SelectKFramesd):
    """``SelectKFramesd`` with a fresh random start per access (train).

    It is the first ``Randomizable`` of the train chain, so a cache dataset caches everything
    before it (the whole clip) and runs the selection and the augmentation per ``__getitem__``.
    """

    def __init__(self, keys: str = "image", k: int = 1, stride: int = 1) -> None:
        Randomizable.__init__(self)
        SelectKFramesd.__init__(self, keys, k=k, stride=stride)
        self._start = 0
        self.set_random_state()

    def randomize(self, last: int) -> None:
        self._start = int(self.R.randint(0, int(last) + 1))

    def _draw_start(self, last: int) -> int:
        self.randomize(last)
        return self._start


def _clip_tensor(d: dict, key: str = "image") -> torch.Tensor:
    """The raw clip tensor under *key*: MetaTensor unwrapped, numpy converted."""
    clip = d[key]
    if isinstance(clip, MetaTensor):
        clip = clip.as_tensor()
    return torch.as_tensor(clip)


def clip_and_label(d: dict) -> tuple[torch.Tensor, int | None]:
    """``{"image": clip, "label": int | None}`` -> ``(clip (m*k, H, W) float32, label)``.

    The label stays ``None`` when the clip has no trusted view label.
    """
    label = d["label"]
    return _clip_tensor(d).to(torch.float32), None if label is None else int(label)


def _collate_labels(labels: list) -> torch.Tensor | list:
    """An int tensor when every clip is labelled, else a list keeping ``None``."""
    if all(label is not None for label in labels):
        return torch.tensor(labels, dtype=torch.int64)
    return list(labels)


def collate_cine_batches(batch: list) -> Any:
    """``default_collate`` for clip items whose ``label`` may be ``None``.

    Works for ``(clip, label)`` tuples and for ``{"image", "mask", "label"}`` dictionaries;
    everything but the label is collated by torch, the label becomes an int tensor when every
    item is labelled and a list (with ``None`` kept) otherwise -- torch's default collate
    rejects ``None``. Pass as ``collate_fn`` to the ``DataLoader``.
    """
    if isinstance(batch[0], dict):
        items = [{k: v for k, v in item.items() if k != "label"} for item in batch]
        collated = default_collate(items)
        collated["label"] = _collate_labels([item.get("label") for item in batch])
        return collated
    clips = default_collate([item[0] for item in batch])
    return clips, _collate_labels([item[1] for item in batch])


def clip_mask_label(d: dict) -> dict:
    """Same, keeping the sector mask: ``{"image": clip, "mask": mask, "label": int | None}``.

    The mask is one ``(H, W)`` boolean array per clip, shared by all its windows. When the
    chain copied the image for the coarse-dropout input (:data:`AUG_INPUT_KEY`), the copy
    rides along as a float32 clip of its own.
    """
    clip, label = clip_and_label(d)
    mask = d["mask"]
    if isinstance(mask, MetaTensor):
        mask = mask.as_tensor()
    item = {
        "image": clip,
        "mask": torch.as_tensor(mask)[0].to(torch.float32) > 0.5,
        "label": label,
    }
    if AUG_INPUT_KEY in d:
        item[AUG_INPUT_KEY] = _clip_tensor(d, AUG_INPUT_KEY).to(torch.float32)
    return item


def clip_mask_label_uint8(d: dict) -> dict:
    """:func:`clip_mask_label` for a train item whose scaling moves to the device.

    The clip stays uint8; ``prepare_batch_on_device`` divides it by 255 on the GPU, which is
    the value ``ScaleIntensityRanged`` computes (``(x - 0) / 255 * 1 + 0``). On the training
    thread that transform cost 2 ms per clip through ``MetaTensor`` -- 34 s of every epoch of
    the full runs, against 20 s of GPU work.
    """
    clip = _clip_tensor(d)
    if clip.dtype != torch.uint8:
        raise TypeError(f"a train item scaled on the device is uint8, got {clip.dtype}")
    item = clip_mask_label(d)
    item["image"] = clip
    if AUG_INPUT_KEY in d:  # the dropout copy stays raw uint8, like the image it copies
        dropped = _clip_tensor(d, AUG_INPUT_KEY)
        if dropped.dtype != torch.uint8:
            raise TypeError(f"the coarse-dropout input copy is uint8, got {dropped.dtype}")
        item[AUG_INPUT_KEY] = dropped
    return item


def build_transform_chain(
    split: str,
    image_size: int,
    k: int,
    stride: int = 1,
    store_dtype: Any = np.uint8,
    with_mask: bool = False,
    augment: bool | None = None,
    coarse_dropout: bool = False,
    windows_per_clip: int = 1,
    sector: SectorConfig | None = None,
    select_early: bool = False,
    seed: int = 0,
) -> list:
    """The ONE ordered preprocessing chain for a split (dicts in, dicts out).

    Passed whole to a cache dataset, which natively caches outcomes before the first
    ``RandomizableTrait`` transform and runs the rest per access:

    - train: ``RandSelectKFramesd`` is the first random, so the cache holds the
      whole preprocessed clip ``(N, image_size, image_size)`` and frame selection
      + augmentation run fresh per ``__getitem__``;
    - val/test: nothing is random, so the entire chain -- through fixed-start
      frame selection, the fixed 0..255 -> [0, 1] scaling, the to-float32-tensor
      step and the output adapter -- is cached as ``(m*k, image_size, image_size)``
      clips.

    With ``select_early`` (no-cache runs, ``cache_dir=None``) the frame selection
    moves INTO the reader: the reader uses the selector of a ``SelectKFramesd`` /
    ``RandSelectKFramesd`` to obtain the indices it keeps and decodes only those
    frames of the (usually JPEG-compressed) cine, so an access costs K decodes
    instead of all ``NumberOfFrames``. Every step around it is per-frame, so the
    outputs are identical to the standard order; the RNG of the random train
    selector is seeded with *seed* here (the instance is not a Compose child, so
    ``Compose.set_random_state`` does not reach it). A no-cache train chain has
    NO ``RandomizableTrait`` left in the chain (the random selection lives in the
    reader), so it must stay uncached: every cached access would repeat the
    first access's window.

    MONAI transform order: pydicom read (full cine ``(N, H, W[, C])``) ->
    grayscale -> (sector mask) -> pad to a square -> per-frame ``Resize`` ->
    uint8 cast -> K-frame selection -> intensity scale -> (train) moderate
    Gaussian noise -> tensor -> (train, ``coarse_dropout``) a copy of the image
    under :data:`AUG_INPUT_KEY` with ``RandCoarseDropoutd`` holes cut into the
    COPY only, so the encoder input is the dropped clip and the reconstruction
    target ``image`` stays exact; with ``select_early`` the selection happens
    inside the read, so grayscale / padding / resize see the selected frames
    only.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be train, val or test, got {split!r}")
    if split == "train" and windows_per_clip != 1:
        raise ValueError("windows_per_clip > 1 is only defined for val/test chains")
    augment = (split == "train") if augment is None else bool(augment)
    keys = ("image", "mask") if with_mask else "image"
    image_size = int(image_size)
    select = (
        RandSelectKFramesd(keys="image", k=int(k), stride=int(stride))
        if split == "train"
        else SelectKFramesd(
            keys="image",
            k=int(k),
            stride=int(stride),
            start=0,
            windows_per_clip=int(windows_per_clip),
        )
    )
    if select_early:
        if isinstance(select, Randomizable):
            # the fixed val selector needs no RNG; the random train selector is not a Compose
            # child, so it must derive its seed the way Compose.set_random_state would
            derived = int(np.random.RandomState(int(seed)).randint(MAX_SEED, dtype="uint32"))
            select.set_random_state(seed=derived)
        chain: list = [
            LoadImaged(
                keys="image",
                reader=DicomCineReader(
                    with_mask=with_mask,
                    sector=sector,
                    lazy_frames=True,
                    frame_selector=select.select,
                ),
                image_only=False,
            )
        ]
        if with_mask:
            chain.append(SectorMaskd(keys="image"))
        chain += [
            ToGrayscaled(keys="image"),
            PadToSquared(keys=keys),
            Resized(keys="image", spatial_size=(image_size, image_size)),
        ]
        if with_mask:
            chain.append(
                Resized(keys="mask", spatial_size=(image_size, image_size), mode="nearest")
            )
        chain.append(CastToTyped(keys="image", dtype=np.dtype(store_dtype)))
    else:
        chain = [
            LoadImaged(
                keys="image",
                reader=DicomCineReader(with_mask=with_mask, sector=sector),
                image_only=False,
            ),
            ToGrayscaled(keys="image"),
        ]
        if with_mask:
            chain += [
                SectorMaskd(keys="image"),
                PadToSquared(keys=keys),
                Resized(keys="mask", spatial_size=(image_size, image_size), mode="nearest"),
            ]
        else:
            chain.append(PadToSquared(keys="image"))
        chain += [
            Resized(keys="image", spatial_size=(image_size, image_size)),
            CastToTyped(keys="image", dtype=np.dtype(store_dtype)),
            select,
        ]
    store_dtype = np.dtype(store_dtype)
    scale_max = float(np.iinfo(store_dtype).max) if store_dtype.kind in "ui" else 255.0
    chain.append(
        ScaleIntensityRanged(
            keys="image", a_min=0.0, a_max=scale_max, b_min=0.0, b_max=1.0, clip=True
        )
    )
    if split == "train" and augment:
        # moderate Gaussian noise on the image only (the mask stays exact); it acts after the
        # cache boundary in the scaled [0, 1] domain, clamped back into it. NOT used on the
        # scale-on-device path (uint8 clips cannot carry it): there the trainer's batch
        # preparation adds the same noise on the GPU (see the constants above).
        chain.append(
            RandGaussianNoised(keys="image", prob=TRAIN_NOISE_PROB, mean=0.0, std=TRAIN_NOISE_STD)
        )
        chain.append(Lambdad(keys="image", func=_clamp_01))
    chain.append(ToTensord(keys=keys))
    if split == "train" and coarse_dropout:
        # the autoencoder's input augmentation, as the LAST step of the chain: copy the
        # (noised) image and cut rectangular holes into the COPY under AUG_INPUT_KEY -- the
        # reconstruction target "image" stays exact. One region per draw spans ALL frames of
        # the clip (MONAI slices the frames' axis whole). Acts after the cache boundary like
        # the rest of the train augmentation; on the scale-on-device path the uint8 copy
        # keeps its dtype (fill value 0) and the trainer's GPU noise lands on top of it.
        chain.append(CopyItemsd(keys="image", times=1, names=AUG_INPUT_KEY))
        chain.append(
            RandCoarseDropoutd(
                keys=AUG_INPUT_KEY,
                holes=TRAIN_DROPOUT_HOLES[0],
                max_holes=TRAIN_DROPOUT_HOLES[1],
                spatial_size=TRAIN_DROPOUT_SPATIAL_SIZE[0],
                max_spatial_size=TRAIN_DROPOUT_SPATIAL_SIZE[1],
                fill_value=0.0,
                prob=TRAIN_DROPOUT_PROB,
            )
        )
    return chain


# ----- persistent clip cache ---------------------------------------------------------------------
#: Version of the preprocessing code that produced a cached clip. Bump whenever a change to the
#: chain code alters what a cached clip holds (values, shapes, dtypes, metadata) -- the version
#: is part of every chain fingerprint, so a bump moves every corpus to a fresh cache directory
#: instead of serving stale pixels.
PREPROCESSING_VERSION = "1"

#: Order-of-magnitude constants of :func:`cache_disk_estimate`: one whole uint8 train clip at
#: 224x224 (72 frames of the median MIMIC cine) and one val chain item (4 windows x 3 frames).
TRAIN_CLIP_CACHE_BYTES = 4 * 1024 * 1024
VAL_CLIP_CACHE_BYTES = 600_000


#: Moderate Gaussian noise of the train augmentation, in the scaled [0, 1] domain. The standard
#: chain applies it as ``RandGaussianNoised``; the scale-on-device path (uint8 clips) cannot
#: carry it (MONAI converts the clip to float), so there
#: :func:`echocg_osc.train.prepare_batch_on_device` applies the same noise on the GPU.
TRAIN_NOISE_PROB = 0.5
TRAIN_NOISE_STD = 0.01

#: Key of the autoencoder's encoder-input copy in the dataset items: with ``coarse_dropout``
#: the chain copies "image" under this name as its last step and cuts the coarse-dropout holes
#: into the COPY only, so the reconstruction target "image" stays exact.
#: :func:`echocg_osc.train.prepare_batch_on_device` reads it as the encoder input when present.
AUG_INPUT_KEY = "image_in"

#: Moderate coarse dropout of the autoencoder's encoder input (``RandCoarseDropoutd``): with
#: ``TRAIN_DROPOUT_PROB`` per access, ``TRAIN_DROPOUT_HOLES`` rectangular regions of
#: ``TRAIN_DROPOUT_SPATIAL_SIZE`` pixels are cut out of ALL frames of the copy at once and
#: filled with 0 (the black echo background).
TRAIN_DROPOUT_PROB = 0.5
TRAIN_DROPOUT_HOLES = (1, 4)
TRAIN_DROPOUT_SPATIAL_SIZE = (16, 48)


def _clamp_01(image: torch.Tensor) -> torch.Tensor:
    """Clamp an image back into the scaled [0, 1] domain (after the train noise)."""
    return torch.clamp(image, 0.0, 1.0)


def _is_clamp_01(transform: Any) -> bool:
    """Whether *transform* is the :func:`_clamp_01` ``Lambdad`` (its func is a 1-tuple)."""
    func = getattr(transform, "func", None)
    if isinstance(func, tuple):
        func = func[0] if len(func) == 1 else None
    return func is _clamp_01


def cache_disk_estimate(n_train_clips: int, n_val_clips: int) -> int:
    """Estimated size in bytes of the persistent cache of one split pair.

    An order-of-magnitude lower bound used to refuse a ``cache_dir`` on a drive that cannot
    hold the cache: ``TRAIN_CLIP_CACHE_BYTES`` per train clip (the whole preprocessed clip)
    plus ``VAL_CLIP_CACHE_BYTES`` per val item (the fixed windows of the val chain).
    """
    return int(n_train_clips) * TRAIN_CLIP_CACHE_BYTES + int(n_val_clips) * VAL_CLIP_CACHE_BYTES


def path_hash(item: dict) -> bytes:
    """Cache key of a clip: the SHA-256 of its DICOM path.

    The file name depends on the DICOM path only, so a changed label space, trust threshold or
    metadata never re-decodes a clip; :meth:`PersistentClipDataset._transform` overlays the
    current raw entry on a hit instead. A changed chain (sizes, windows, masks) changes the
    *directory* through :func:`chain_fingerprint`, never the file names.
    """
    return hashlib.sha256(str(item["image"]).encode("utf-8")).hexdigest().encode("ascii")


def chain_fingerprint(
    corpus: str,
    split: str,
    *,
    image_size: int,
    k: int,
    stride: int,
    store_dtype: Any,
    with_mask: bool,
    windows_per_clip: int,
    select_early: bool,
    scale_on_device: bool,
    sector: SectorConfig | None,
) -> str:
    """First 16 hex digits of the SHA-256 over the cached-content parameters.

    Exactly the parameters that change what a cached clip holds (plus
    :data:`PREPROCESSING_VERSION`): sizes, frame selection, storage dtype, masks, windows,
    the lazy-reader mode and the sector-mask fallback. ``augment``, ``coarse_dropout`` and
    ``seed`` act after the cache boundary and are left out on purpose.
    """
    payload = {
        "version": PREPROCESSING_VERSION,
        "corpus": str(corpus),
        "split": str(split),
        "image_size": int(image_size),
        "k": int(k),
        "stride": int(stride),
        "store_dtype": np.dtype(store_dtype).str,
        "with_mask": bool(with_mask),
        "windows_per_clip": int(windows_per_clip),
        "select_early": bool(select_early),
        "scale_on_device": bool(scale_on_device),
        "sector": (sector.model_dump(mode="json") if hasattr(sector, "model_dump") else sector),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class PersistentClipDataset(PersistentDataset):
    """:class:`~monai.data.PersistentDataset` over a raw clip dataset, one file per clip.

    Files are keyed by :func:`path_hash` (the DICOM path) inside a per-chain directory chosen
    by :func:`compose_dataset`, so the directory fingerprint -- not the file name -- carries
    the chain parameters. Consequences the code relies on:

    - a cache hit returns the metadata of the run that cached the clip; :meth:`_transform`
      refreshes every key the cached item carries with the current raw entry after the cache
      check and before the post-transform, so the output adapter always reads the current
      label, view and confidence;
    - the cached dict carries ``mask_source`` (before the adapter drops it);
      :attr:`mask_sources` counts it for every item loaded or computed, and the trainer
      reports the counts after the first epoch;
    - never call ``set_data``: it wipes the cache directory.
    """

    def __init__(self, raw, transform, cache_dir, *, seed: int = 42) -> None:
        super().__init__(data=raw, transform=transform, cache_dir=cache_dir, hash_func=path_hash)
        self.seed = int(seed)
        self.mask_sources: Counter[str] = Counter()

    def _boundary_item(self, index: int):
        """The pre-boundary item of *index*: the persistent-cache check plus the metadata
        overlay and the mask-source counting.

        This is the exact entry point the RAM layer (:class:`SmartPersistentClipDataset`)
        fetches through, so both cache layers serve the same pre-selection whole clip and
        neither re-decodes a DICOM the disk layer already holds.
        """
        item = self._cachecheck(self.data[index])
        if isinstance(item, dict):
            # Cache files are keyed by the DICOM path only, so a hit carries the metadata of
            # the run that cached the clip. Refresh every key the cached item already holds
            # (the chain passes the raw entry through) with the CURRENT raw value -- the
            # output adapter then reads the current label, view and confidence. Keys absent
            # from the cached item are NOT added: an adapter output (a val chain caches
            # through its adapter) must not grow raw metadata keys that break the collate.
            current = self.data[index]
            item.update({k: v for k, v in current.items() if k != "image" and k in item})
            source = item.get("mask_source")
            if source is not None:
                self.mask_sources[str(source)] += 1
        return item

    def _transform(self, index: int):
        return self._post_transform(self._boundary_item(index))


def make_persistent_dataset(
    raw,
    chain,
    *,
    cache_dir: Path | str | None,
    seed: int = 42,
) -> Dataset:
    """Wrap the raw dataset and its chain in :class:`PersistentClipDataset`.

    ``cache_dir`` is the already resolved per-chain directory (or ``None``): ``None`` selects
    a plain MONAI ``Dataset`` that runs the whole chain per access (the lazy-reader chain --
    instant start, no disk, at the cost of re-decoding every clip on every access).

    ``chain`` may be a list of transforms or an already composed ``Compose``; it is never
    wrapped in a second ``Compose`` -- a nested one counts as ``Randomizable`` itself, which
    would move the cache boundary in front of everything and cache the raw datalist entries.
    The guard refuses that statically.
    """
    transform = chain if isinstance(chain, Compose) else Compose(chain)
    boundary = transform.get_index_of_first(
        lambda t: isinstance(t, RandomizableTrait) or not isinstance(t, Transform)
    )
    if boundary == 0:
        raise RuntimeError(
            "the cache would hold raw datalist entries: every access would re-run the whole "
            "chain (pass a flat chain whose first transform loads the image)"
        )
    if cache_dir is None:
        dataset: Dataset = MonaiDataset(data=raw, transform=transform)
    else:
        dataset = PersistentClipDataset(raw, transform, cache_dir)
    # Compose.__init__ re-randomizes its children, so seed the chain once after construction
    dataset.transform.set_random_state(seed=int(seed))
    return dataset


class SmartPersistentClipDataset(SmartCacheDataset):
    """MONAI :class:`~monai.data.SmartCacheDataset` RAM pool (L2) over a
    :class:`PersistentClipDataset` disk cache (L1), stage-1 training only.

    The pool holds whole PRE-SELECTION clips (the boundary items of :meth:`PersistentClipDataset.
    _boundary_item`, ~4 MB each); the random frame selection and the output adapter run per
    access off the RAM copy, so the augmentation stays fresh. A literal wrap of the persistent
    dataset with an identity transform would instead cache the FINAL output and freeze the
    random window per slot -- hence the ``_load_cache_item`` override below.

    Lifecycle (MONAI contract): construct (fills the pool), ``start()`` after construction,
    ``update_cache()`` before every epoch after the first, ``shutdown()`` at the end.
    ``len(self) == cache_num``: an epoch is ``cache_num`` samples and the window slides
    ``ceil(cache_num * replace_rate)`` positions per epoch.

    The datalist is shuffled ONCE with ``RandomState(seed)`` (the initial pool would otherwise
    be the first ``cache_num`` path-sorted entries -- patient-correlated); ``self._order``
    maps pool position to the original index and ``_load_cache_item`` translates through it.
    The shuffled list passed to the parent and ``_order`` come from the same permutation.

    The inherited miss path (``super()._transform`` running the full chain from a raw entry)
    is effectively unreachable: every slot is filled at construction or by the replacement
    thread, and ``cache_num < len(data)`` is enforced by :func:`make_smart_clip_dataset`.
    """

    def __init__(
        self,
        persistent: PersistentClipDataset,
        *,
        cache_num: int,
        replace_rate: float = 0.25,
        num_init_workers: int = 8,
        num_replace_workers: int = 4,
        progress: bool = True,
        seed: int = 0,
        copy_cache: bool = True,
    ) -> None:
        self._persistent = persistent
        order = np.random.RandomState(int(seed)).permutation(len(persistent)).tolist()
        self._order: list[int] = [int(i) for i in order]
        shuffled = [persistent.data[i] for i in self._order]
        super().__init__(
            data=shuffled,
            transform=persistent.transform,
            replace_rate=replace_rate,
            cache_num=cache_num,
            num_init_workers=num_init_workers,
            num_replace_workers=num_replace_workers,
            progress=progress,
            shuffle=False,  # the datalist is already shuffled above (and _order must match)
            copy_cache=copy_cache,
        )

    def _load_cache_item(self, pos: int):
        """Fill pool slot *pos* from the disk layer: the pre-boundary whole clip, contiguous."""
        item = self._persistent._boundary_item(self._order[pos])
        return convert_to_contiguous(item, memory_format=torch.contiguous_format)

    @property
    def mask_sources(self) -> Counter[str]:
        """The mask-source counts of the underlying persistent dataset (``_write_mask_sources``
        reads this through ``getattr``)."""
        return self._persistent.mask_sources


def make_smart_clip_dataset(
    persistent,
    *,
    cache_num: int,
    replace_rate: float = 0.25,
    num_init_workers: int = 8,
    num_replace_workers: int = 4,
    progress: bool = True,
    seed: int = 0,
) -> Dataset:
    """Wrap a :class:`PersistentClipDataset` in the :class:`SmartPersistentClipDataset` RAM pool.

    ``cache_num <= 0`` (or a dataset without a disk-cache layer, e.g. the lazy reader) returns
    the input unchanged -- today's behaviour. ``cache_num >= len(persistent)`` would make MONAI
    fall back to a plain ``CacheDataset`` (and hold everything), so the persistent dataset is
    returned unchanged with a warning instead.
    """
    if cache_num <= 0 or not isinstance(persistent, PersistentClipDataset):
        return persistent
    if cache_num >= len(persistent):
        warnings.warn(
            f"cache_num={cache_num} >= {len(persistent)} clips: the SmartCache pool would hold "
            "the whole dataset (MONAI falls back to CacheDataset); the persistent dataset is "
            "returned unchanged",
            stacklevel=2,
        )
        return persistent
    return SmartPersistentClipDataset(
        persistent,
        cache_num=cache_num,
        replace_rate=replace_rate,
        num_init_workers=num_init_workers,
        num_replace_workers=num_replace_workers,
        progress=progress,
        seed=seed,
    )


def compose_dataset(
    raw,
    *,
    corpus: str,
    split: str,
    image_size: int,
    frames_per_clip: int,
    frame_stride: int = 1,
    cache_dtype: Any = np.uint8,
    with_mask: bool = False,
    augment: bool | None = None,
    coarse_dropout: bool = False,
    windows_per_clip: int = 1,
    sector: SectorConfig | None = None,
    cache_dir: Path | str | None = None,
    seed: int = 42,
    scale_on_device: bool = False,
) -> Dataset:
    """Compose one split's dataset: the full chain, the output adapter and the cache.

    The ONE composition shared by the corpus loaders' ``build_dataset`` (MIMIC-IV-ECHO and
    CAMEO), so their preprocessing cannot drift apart: :func:`build_transform_chain` for the
    split, the ``clip_and_label`` / ``clip_mask_label`` output adapter and
    :func:`make_persistent_dataset`.

    ``cache_dir`` is the corpus cache root; the per-chain directory
    ``<cache_dir>/<corpus>/<split>-<fingerprint>/`` is derived from
    :func:`chain_fingerprint` over exactly the cached-content parameters, so two builds that
    differ only after the boundary (``augment``, ``coarse_dropout``, ``seed``) share their
    cache files and a changed chain starts a fresh directory. ``cache_dir=None`` (no cache)
    also switches the chain to ``select_early`` with the lazy-frames reader: every access
    decodes only the selected K frames instead of the whole cine. The outputs are identical
    to the cached chain (verified per-frame); only the decode cost differs.

    ``scale_on_device`` (the train chain with masks) ends the chain at the frame selection and
    hands the uint8 window to :func:`echocg_osc.train.prepare_batch_on_device`, which scales it
    on the GPU: the same float32 values, without the per-item ``MetaTensor`` arithmetic on the
    training thread.

    ``coarse_dropout`` (train, masks required) adds the autoencoder's encoder-input
    augmentation: the chain ends with a copy of the image under :data:`AUG_INPUT_KEY` whose
    regions ``RandCoarseDropoutd`` fills with 0; the reconstruction target stays exact. The
    items carry both clips, and the batch preparation above feeds the copy to the encoder.
    """
    select_early = cache_dir is None
    if coarse_dropout and not with_mask:
        raise ValueError("coarse_dropout needs the mask chain: its items carry image_in")
    chain = build_transform_chain(
        split=split,
        image_size=int(image_size),
        k=int(frames_per_clip),
        stride=max(1, int(frame_stride)),
        store_dtype=np.dtype(cache_dtype),
        with_mask=with_mask,
        augment=augment,
        coarse_dropout=coarse_dropout,
        windows_per_clip=windows_per_clip,
        sector=sector,
        select_early=select_early,
        seed=int(seed),
    )
    if scale_on_device:
        if split != "train" or not with_mask:
            raise ValueError("scale_on_device is the train chain with masks")
        # the selection stays where it is (a Compose child, or inside the lazy reader); the
        # Gaussian noise and its clamp are stripped as well -- uint8 clips cannot carry them,
        # MONAI would convert the clip to float -- and the trainer's batch preparation applies
        # the same noise on the GPU instead (train.py, same constants)
        chain = [
            t
            for t in chain
            if not isinstance(t, (ScaleIntensityRanged, ToTensord, RandGaussianNoised))
            and not _is_clamp_01(t)
        ]
        chain.append(Lambda(clip_mask_label_uint8))
    else:
        chain.append(Lambda(clip_mask_label if with_mask else clip_and_label))
    if cache_dir is None:
        chain_dir = None
    else:
        fingerprint = chain_fingerprint(
            corpus,
            split,
            image_size=int(image_size),
            k=int(frames_per_clip),
            stride=max(1, int(frame_stride)),
            store_dtype=np.dtype(cache_dtype),
            with_mask=with_mask,
            windows_per_clip=int(windows_per_clip),
            select_early=select_early,
            scale_on_device=bool(scale_on_device),
            sector=sector,
        )
        chain_dir = Path(cache_dir) / corpus / f"{split}-{fingerprint}"
    return make_persistent_dataset(raw, chain, cache_dir=chain_dir, seed=int(seed))
