"""MONAI transform pipelines for cine DICOM data (MIMIC-IV-ECHO, CAMEO), MONAI 1.6.

Same skeleton as the EchoView reference chain: pydicom read of the full cine ->
grayscale -> resize -> uint8 cast -> K-frame selection -> intensity scaling ->
(train) flips + small affine -> tensor. Kept from this repository's design:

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
  array as a batch of frames (``img.ndim - 1`` spatial dims), as ``RandFlipd``/``RandAffined``
  treat the K selected frames as channels of one 2-D image (one random transform per access);
- ``CacheDataset`` caches outcomes BEFORE the first ``Randomizable`` transform and runs the
  rest per access: for train the first random is the random-start frame selection (the cache
  holds the whole preprocessed clip), for val/test nothing is random and the entire chain is
  cached.

The cardiac-cycle chain of the GAN (``echocg train-gan``) shares the reader and the common
part: :func:`build_cycle_chain` selects nine frames of one cardiac cycle per clip
(:class:`SelectCycleFramesd` / :class:`RandSelectCycleFramesd`, positions from
:mod:`echocg_osc.cine`) instead of K consecutive frames, and the cache still holds the whole
uint8 clip. Its two train paths differ only in where the nine frames are gathered: per access
before the collate (``chain``) or in :func:`collate_cycle_clips` from the cached clip
(``buffer``).
"""

from __future__ import annotations

import warnings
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
from monai.data import CacheDataset, ImageReader, MetaTensor, SmartCacheDataset
from monai.data import Dataset as MonaiDataset
from monai.transforms import (
    CastToTyped,
    Compose,
    Lambda,
    LoadImaged,
    MapTransform,
    RandAffined,
    RandFlipd,
    Randomizable,
    Resized,
    ScaleIntensityRanged,
    ToTensord,
)
from monai.utils import MAX_SEED, ensure_tuple
from PIL import Image
from pydicom.pixels import pixel_array as _decode_pixel_frame
from torch.utils.data import Dataset, default_collate

from echocg_osc import sector as sector_lib
from echocg_osc.cine import (
    CYCLE_FRAMES,
    CYCLE_INTERVALS,
    cycle_angle_targets,
    cycle_frames,
    cycle_last_start,
    cycle_length_frames,
    cycle_positions,
)
from echocg_osc.clipstore import ClipStore, ClipStores, serve_from_store
from echocg_osc.config import SectorConfig

_DCM_SUFFIXES = (".dcm", ".dicom")
_JPEG_BASELINE = "1.2.840.10008.1.2.4.50"

#: Optional lock held while a DICOM is opened. A clip-store fill sets one shared by its
#: processes, so that a rotational disk is read one file at a time, in order, instead of
#: being sought by sixteen readers at once (35 MB/s against 250).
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

    It is the first ``Randomizable`` of the train chain, so ``CacheDataset`` caches everything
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


SHORT_CYCLE_CLIP_MESSAGE = (
    "a cine is shorter in pixels than its header declared and no longer holds one cardiac "
    "cycle: the cycle starts at frame 0 and its last positions are clamped"
)


class SelectCycleFramesd(MapTransform):
    """Nine frames of one cardiac cycle of a ``(N, H, W)`` clip (validation: the cycle at frame 0).

    Reads ``n_frames, tau, heart_rate, fps, heart_rate_source`` from the item -- the keys
    :func:`echocg_osc.cine.with_cine_timing` attaches -- and falls back to the transform's
    default heart rate and frame rate for a clip without them. Writes ``frame_indices``,
    ``angle_targets`` (``float32[8]``), ``angle_target_source`` (``phase`` or ``fixed45``: a
    default heart rate carries no phase information) and the resolved ``heart_rate, fps,
    heart_rate_source``. With ``select_frames`` the image is reduced to the nine frames; the
    ``(1, H, W)`` sector mask is shared by every frame and shaped by the output adapter.

    Positions follow the loaded pixels, not the header. A clip whose pixels are shorter than
    the header promised and no longer hold a cycle starts at frame 0 and clamps its positions
    (one warning per process); a clip that cannot hold a cycle at all raises ``ValueError``.
    """

    _short_clip_warned = False

    def __init__(
        self,
        keys: str = "image",
        *,
        default_heart_rate: float = 65.0,
        default_fps: float = 30.0,
        select_frames: bool = True,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.default_heart_rate = float(default_heart_rate)
        self.default_fps = float(default_fps)
        self.select_frames = bool(select_frames)

    @classmethod
    def _warn_short_clip(cls) -> None:
        if not SelectCycleFramesd._short_clip_warned:
            warnings.warn(SHORT_CYCLE_CLIP_MESSAGE, stacklevel=3)
            SelectCycleFramesd._short_clip_warned = True

    def plan(self, d: dict) -> dict[str, Any]:
        """Positions, angle targets and timing of one clip (no pixel is touched)."""
        n_actual = int(d[self.first_key(d)].shape[0])
        heart_rate, source = d.get("heart_rate"), d.get("heart_rate_source")
        if heart_rate is None:
            heart_rate, source = self.default_heart_rate, "default"
        fps = self.default_fps if d.get("fps") is None else float(d["fps"])
        tau = float(
            d.get("tau") if d.get("tau") is not None else cycle_length_frames(fps, heart_rate)
        )
        if cycle_last_start(n_actual, tau) >= 0:
            start = self._draw_start(cycle_last_start(n_actual, tau))
            positions = cycle_positions(n_actual, tau, start)
        elif cycle_last_start(int(d.get("n_frames") or n_actual), tau) >= 0:
            self._warn_short_clip()  # the header promised a cycle that the pixels do not hold
            positions = [
                min(int(np.rint(j * tau / CYCLE_INTERVALS)), n_actual - 1)
                for j in range(CYCLE_FRAMES - 1)
            ]
            positions.append(min(cycle_frames(tau), n_actual - 1))
        else:
            raise ValueError(
                f"a clip of {n_actual} frames cannot hold a cycle of {cycle_frames(tau)} frames"
            )
        return {
            "frame_indices": positions,
            "angle_targets": cycle_angle_targets(positions, tau, fixed45=source == "default"),
            "angle_target_source": "fixed45" if source == "default" else "phase",
            "heart_rate": float(heart_rate),
            "fps": fps,
            "heart_rate_source": source,
        }

    def _draw_start(self, last: int) -> int:
        return 0

    def __call__(self, data):
        d = dict(data)
        plan = self.plan(d)
        d.update(plan)
        if self.select_frames:
            for key in self.key_iterator(d):
                d[key] = d[key][plan["frame_indices"]]
        return d


class RandSelectCycleFramesd(Randomizable, SelectCycleFramesd):
    """``SelectCycleFramesd`` with a fresh random first frame per access (train).

    The first ``Randomizable`` of the train chain: the cache holds the whole clip and this
    transform picks the cycle per ``__getitem__``. ``i_0 ~ U{0 .. N-1-round(tau)}``.
    """

    def __init__(
        self,
        keys: str = "image",
        *,
        default_heart_rate: float = 65.0,
        default_fps: float = 30.0,
        select_frames: bool = True,
    ) -> None:
        Randomizable.__init__(self)
        SelectCycleFramesd.__init__(
            self,
            keys,
            default_heart_rate=default_heart_rate,
            default_fps=default_fps,
            select_frames=select_frames,
        )
        self._start = 0
        self.set_random_state()

    def randomize(self, last: int) -> None:
        self._start = int(self.R.randint(0, int(last) + 1))

    def _draw_start(self, last: int) -> int:
        self.randomize(last)
        return self._start


def clip_and_label(d: dict) -> tuple[torch.Tensor, int | None]:
    """``{"image": clip, "label": int | None}`` -> ``(clip (m*k, H, W) float32, label)``.

    The label stays ``None`` when the clip has no trusted view label.
    """
    clip = d["image"]
    if isinstance(clip, MetaTensor):
        clip = clip.as_tensor()
    label = d["label"]
    return torch.as_tensor(clip).to(torch.float32), None if label is None else int(label)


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

    The mask is one ``(H, W)`` boolean array per clip, shared by all its windows.
    """
    clip, label = clip_and_label(d)
    mask = d["mask"]
    if isinstance(mask, MetaTensor):
        mask = mask.as_tensor()
    return {"image": clip, "mask": torch.as_tensor(mask)[0].to(torch.float32) > 0.5, "label": label}


def clip_mask_label_uint8(d: dict) -> dict:
    """:func:`clip_mask_label` for a train item whose scaling moves to the device.

    The clip stays uint8; ``prepare_batch_on_device`` divides it by 255 on the GPU, which is
    the value ``ScaleIntensityRanged`` computes (``(x - 0) / 255 * 1 + 0``). On the training
    thread that transform cost 2 ms per clip through ``MetaTensor`` -- 34 s of every epoch of
    the full runs, against 20 s of GPU work.
    """
    clip = d["image"]
    if isinstance(clip, MetaTensor):
        clip = clip.as_tensor()
    clip = torch.as_tensor(clip)
    if clip.dtype != torch.uint8:
        raise TypeError(f"a train item scaled on the device is uint8, got {clip.dtype}")
    item = clip_mask_label(d)
    item["image"] = clip
    return item


def _cycle_common(d: dict) -> dict:
    """Label, frame positions, angle targets and timing of a cycle item."""
    label = d["label"]
    return {
        "label": None if label is None else int(label),
        "frame_indices": [int(i) for i in d["frame_indices"]],
        "angle_targets": torch.as_tensor(np.asarray(d["angle_targets"], dtype=np.float32)),
        "angle_target_source": d["angle_target_source"],
        "heart_rate": float(d["heart_rate"]),
        "fps": float(d["fps"]),
        "heart_rate_source": d["heart_rate_source"],
        "frame_time_source": d.get("frame_time_source", "dicom"),
    }


def _sector_mask(mask) -> torch.Tensor:
    """The sector mask as ``bool (H, W)`` (the chain carries it as ``(1, H, W)``)."""
    if isinstance(mask, MetaTensor):
        mask = mask.as_tensor()
    return torch.as_tensor(mask).to(torch.float32)[0] > 0.5


def clip_cycle_item(d: dict) -> dict:
    """Cycle item of the ``chain`` paths (val and train/chain).

    ``{"image": (9, H, W) float32 in [0, 1], "mask": (9, H, W) bool (one sector, shared by
    the nine frames), "label", "frame_indices", "angle_targets" float32[8],
    "angle_target_source", "heart_rate", "fps", "heart_rate_source", "frame_time_source"}``.
    """
    clip, _ = clip_and_label(d)
    return {
        "image": clip,
        "mask": _sector_mask(d["mask"]).expand(CYCLE_FRAMES, -1, -1),
        **_cycle_common(d),
    }


def clip_cycle_raw(d: dict) -> dict:
    """Cycle item of the ``buffer`` path: the whole uint8 clip, nine frames not yet gathered.

    ``{"image": uint8 (N, H, W), "mask": bool (H, W), ...}`` with the common keys of
    :func:`_cycle_common`; :func:`collate_cycle_clips` gathers the nine frames of every clip.
    """
    clip = d["image"]
    if isinstance(clip, MetaTensor):
        clip = clip.as_tensor()
    return {"image": clip, "mask": _sector_mask(d["mask"]), **_cycle_common(d)}


def collate_cycle_clips(batch: list) -> dict:
    """Collate raw cycle items (the ``buffer`` path): the nine frames gathered per clip by NumPy.

    A preallocated ``uint8 (B, 9, H, W)`` array is filled with ``clip[frame_indices]`` of every
    item -- ``item["image"]`` is the cached clip seen through ``MetaTensor.as_tensor().numpy()``,
    a zero-copy view -- and each array becomes a tensor with one ``torch.from_numpy``: the
    image, the ``(B, H, W)`` masks, the frame indices and the angle targets. Labels are collated
    like :func:`collate_cine_batches` does.

    Relies on a MONAI implementation detail: with ``copy_cache=False`` the cache dataset hands
    out the cached arrays themselves (nothing after the cache boundary mutates them), so the
    views read the cache's memory. A MONAI version that copies on access would still give the
    same values, only slower.
    """
    height, width = batch[0]["image"].shape[-2:]
    images = np.empty((len(batch), CYCLE_FRAMES, height, width), dtype=np.uint8)
    for position, item in enumerate(batch):
        clip = item["image"]
        if isinstance(clip, MetaTensor):
            clip = clip.as_tensor()
        images[position] = clip.numpy()[np.asarray(item["frame_indices"], dtype=np.int64)]
    masks = np.stack([np.asarray(item["mask"]) for item in batch])
    indices = np.stack([np.asarray(item["frame_indices"], dtype=np.int64) for item in batch])
    targets = np.stack([np.asarray(item["angle_targets"], dtype=np.float32) for item in batch])
    return {
        "image": torch.from_numpy(images),
        "mask": torch.from_numpy(masks),
        "frame_indices": torch.from_numpy(indices),
        "angle_targets": torch.from_numpy(targets),
        "label": _collate_labels([item.get("label") for item in batch]),
        "angle_target_source": [item["angle_target_source"] for item in batch],
        "heart_rate_source": [item["heart_rate_source"] for item in batch],
        "frame_time_source": [item["frame_time_source"] for item in batch],
        "heart_rate": torch.tensor([item["heart_rate"] for item in batch], dtype=torch.float32),
        "fps": torch.tensor([item["fps"] for item in batch], dtype=torch.float32),
    }


def build_transform_chain(
    split: str,
    image_size: int,
    k: int,
    stride: int = 1,
    store_dtype: Any = np.uint8,
    with_mask: bool = False,
    augment: bool | None = None,
    windows_per_clip: int = 1,
    sector: SectorConfig | None = None,
    select_early: bool = False,
    seed: int = 0,
) -> list:
    """The ONE ordered preprocessing chain for a split (dicts in, dicts out).

    Passed whole to a MONAI cache dataset, which natively caches outcomes
    before the first ``Randomizable`` transform and runs the rest per access:

    - train: ``RandSelectKFramesd`` is the first random, so the cache holds the
      whole preprocessed clip ``(N, image_size, image_size)`` and frame selection
      + augmentation run fresh per ``__getitem__``;
    - val/test: nothing is random, so the entire chain -- through fixed-start
      frame selection, the fixed 0..255 -> [0, 1] scaling and the to-float32-tensor
      step -- is cached as ``(m*k, image_size, image_size)`` clips.

    With ``select_early`` (no-cache runs, ``cache_rate == 0``) the frame selection
    moves INTO the reader: the reader uses the selector of a ``SelectKFramesd`` /
    ``RandSelectKFramesd`` to obtain the indices it keeps and decodes only those
    frames of the (usually JPEG-compressed) cine, so an access costs K decodes
    instead of all ``NumberOfFrames``. Every step around it is per-frame, so the
    outputs are identical to the standard order; the RNG of the random train
    selector is seeded with *seed* here (the instance is not a Compose child, so
    ``Compose.set_random_state`` does not reach it).

    MONAI transform order: pydicom read (full cine ``(N, H, W[, C])``) ->
    grayscale -> (sector mask) -> pad to a square -> per-frame ``Resize`` ->
    uint8 cast -> K-frame selection -> intensity scale -> (train) flips + small
    affine -> tensor; with ``select_early`` the selection happens inside the read,
    so grayscale / padding / resize see the selected frames only.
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
    if split == "train" and augment and not with_mask:
        chain += [
            RandFlipd(keys="image", prob=0.5, spatial_axis=0),
            RandFlipd(keys="image", prob=0.5, spatial_axis=1),
            RandAffined(
                keys="image",
                prob=0.5,
                rotate_range=0.05,
                translate_range=0.05 * image_size,
                scale_range=0.1,
                mode="bilinear",
                padding_mode="border",
            ),
        ]
    chain.append(ToTensord(keys=keys))
    return chain


# ----- cache datasets ----------------------------------------------------------------------------
def make_cached_dataset(
    raw: Dataset,
    chain: list,
    cache_rate: float = 1.0,
    cache_num: int | None = None,
    replace_rate: float = 0.0,
    num_workers: int = 0,
    num_replace_workers: int = 1,
    seed: int = 42,
    runtime_cache: bool = False,
    clip_store: ClipStore | None = None,
    cached: int = 0,
) -> Dataset:
    """Wrap the raw dataset and its chain in MONAI's ``CacheDataset`` (``replace_rate == 0``)
    or ``SmartCacheDataset`` (``replace_rate > 0``).

    The cache dataset caches the outcomes before the first Randomizable transform and runs the
    rest per access. ``SmartCacheDataset`` keeps ``cache_num`` whole preprocessed clips in
    memory and swaps ``ceil(cache_num * replace_rate)`` of them per epoch (initial cache in a
    seeded random order; drive it with ``start()`` / ``update_cache()`` / ``shutdown()``).
    ``num_workers`` threads fill the cache. Nothing after the cache boundary mutates the
    cached arrays, so ``copy_cache=False`` skips the per-access deep copy.

    ``runtime_cache`` (MONAI option) fills the cache in background threads instead of
    blocking in the constructor: the first batches are produced while the cache is still
    being filled, so there is no long preflight between construction and training.

    ``cache_rate <= 0`` selects NO cache: a plain ``Dataset`` that runs the whole chain per
    access (demo / debug runs: instant start, no memory for cached clips, at the cost of
    re-decoding every clip on every access).

    ``clip_store`` with ``cached > 0`` puts the first ``cached`` transforms -- the part the
    cache holds -- behind a :class:`~echocg_osc.clipstore.FromClipStore`: a clip the store
    has is not decoded again, one it lacks is decoded and stored for the next run.

    ``chain`` may be a list of transforms or an already composed ``Compose``; it is never
    wrapped in a second ``Compose`` -- a nested one counts as ``Randomizable`` itself, which
    would move the cache boundary in front of everything and re-run the whole chain per access.
    """
    if clip_store is not None and cached > 0:
        chain = serve_from_store(list(chain), clip_store, int(cached))
    transform = chain if isinstance(chain, Compose) else Compose(chain)
    if cache_rate <= 0:
        dataset = MonaiDataset(data=raw, transform=transform)
    elif replace_rate > 0:
        order = np.random.default_rng(int(seed)).permutation(len(raw))
        n_cache = min(int(cache_num if cache_num is not None else len(raw)), len(raw) - 1)
        dataset = SmartCacheDataset(
            data=[raw[i] for i in order],
            transform=transform,
            cache_num=n_cache,
            replace_rate=float(replace_rate),
            num_init_workers=max(1, int(num_workers)),
            num_replace_workers=max(1, int(num_replace_workers)),
            progress=False,
            shuffle=False,
            seed=int(seed),
            copy_cache=False,
        )
    else:
        dataset = CacheDataset(
            data=raw,
            transform=transform,
            cache_rate=float(cache_rate),
            num_workers=int(num_workers),
            progress=False,
            copy_cache=False,
            runtime_cache=runtime_cache,
        )
    # Compose.__init__ re-randomizes its children, so seed the chain once after construction
    dataset.transform.set_random_state(seed=int(seed))
    if getattr(dataset, "_cache", None) and dataset._cache[0] is not None:
        # the cache must hold preprocessed clips, never raw datalist entries
        first = dataset._cache[0]
        cached = (
            first.get("image")
            if isinstance(first, dict)
            else first[0]
            if isinstance(first, tuple)
            else first
        )
        if isinstance(cached, str):
            raise RuntimeError(
                "the cache holds raw datalist entries: every access would re-run the whole chain "
                "(pass a flat chain whose first transform loads the image)"
            )
    return dataset


def compose_cached_dataset(
    raw: Dataset,
    *,
    split: str,
    image_size: int,
    frames_per_clip: int,
    frame_stride: int = 1,
    cache_dtype: Any = np.uint8,
    with_mask: bool = False,
    augment: bool | None = None,
    windows_per_clip: int = 1,
    sector: SectorConfig | None = None,
    cache_rate: float = 1.0,
    cache_num: int | None = None,
    replace_rate: float = 0.0,
    num_workers: int = 0,
    num_replace_workers: int = 1,
    seed: int = 42,
    runtime_cache: bool = False,
    scale_on_device: bool = False,
) -> Dataset:
    """Compose one split's cached dataset: the full chain, the output adapter and the cache.

    The ONE composition shared by the corpus loaders' ``build_dataset`` (MIMIC-IV-ECHO and
    CAMEO), so their preprocessing cannot drift apart: :func:`build_transform_chain` for the
    split, the ``clip_and_label`` / ``clip_mask_label`` output adapter and
    :func:`make_cached_dataset` with the cache parameters.

    ``cache_rate <= 0`` (no-cache mode) also switches the chain to ``select_early`` with the
    lazy-frames reader: every access decodes only the selected K frames instead of the whole
    cine. The outputs are identical to the cached chain (verified per-frame); only the decode
    cost differs.

    ``scale_on_device`` (the train chain with masks) ends the chain at the frame selection and
    hands the uint8 window to :func:`echocg_osc.train.prepare_batch_on_device`, which scales it
    on the GPU: the same float32 values, without the per-item ``MetaTensor`` arithmetic on the
    training thread.
    """
    chain = build_transform_chain(
        split=split,
        image_size=int(image_size),
        k=int(frames_per_clip),
        stride=max(1, int(frame_stride)),
        store_dtype=np.dtype(cache_dtype),
        with_mask=with_mask,
        augment=augment,
        windows_per_clip=windows_per_clip,
        sector=sector,
        select_early=cache_rate <= 0,
        seed=int(seed),
    )
    if scale_on_device:
        if split != "train" or not with_mask:
            raise ValueError("scale_on_device is the train chain with masks")
        # the selection stays where it is (a Compose child, or inside the lazy reader)
        chain = [t for t in chain if not isinstance(t, (ScaleIntensityRanged, ToTensord))]
        chain.append(Lambda(clip_mask_label_uint8))
    else:
        chain.append(Lambda(clip_mask_label if with_mask else clip_and_label))
    return make_cached_dataset(
        raw,
        chain,
        cache_rate=cache_rate,
        cache_num=cache_num,
        replace_rate=replace_rate,
        num_workers=num_workers,
        num_replace_workers=num_replace_workers,
        seed=seed,
        runtime_cache=runtime_cache,
    )


# ----- the cardiac-cycle chain of the GAN --------------------------------------------------------
def build_cycle_chain(
    split: str,
    image_size: int,
    *,
    sector: SectorConfig | None = None,
    default_heart_rate: float = 65.0,
    default_fps: float = 30.0,
    buffer: bool = False,
    seed: int = 0,
) -> list:
    """The preprocessing chain of the cycle GAN (dicts in, dicts out).

    Common part: pydicom read with the sector mask -> grayscale -> mask -> pad to a square ->
    resize (the mask by nearest neighbour) -> resize -> uint8 cast. A cache dataset therefore
    holds the whole clip ``(N, image_size, image_size)`` uint8 with its ``(1, image_size,
    image_size)`` mask and every key of the datalist entry.

    - val: ``SelectCycleFramesd`` -> intensity scale -> tensors -> :func:`clip_cycle_item`
      (nothing is random: the entire chain is cached, nine scaled frames per clip);
    - train, ``chain``: ``RandSelectCycleFramesd`` -> intensity scale -> tensors ->
      :func:`clip_cycle_item` (the nine frames are gathered per access, before the collate);
    - train, ``buffer``: ``RandSelectCycleFramesd(select_frames=False)`` -> :func:`clip_cycle_raw`
      (the item keeps the whole clip; :func:`collate_cycle_clips` gathers the frames).

    *seed* seeds the random selector here, so the chain is reproducible even under a plain
    dataset; :func:`make_cached_dataset` seeds it again once the cache dataset is built.
    """
    if split not in ("train", "val"):
        raise ValueError(f"split must be train or val for the cycle chain, got {split!r}")
    if buffer and split != "train":
        raise ValueError("the buffer path is a train path")
    image_size = int(image_size)
    keys = ("image", "mask")
    timing = {"default_heart_rate": float(default_heart_rate), "default_fps": float(default_fps)}
    chain: list = [
        LoadImaged(
            keys="image", reader=DicomCineReader(with_mask=True, sector=sector), image_only=False
        ),
        ToGrayscaled(keys="image"),
        SectorMaskd(keys="image"),
        PadToSquared(keys=keys),
        Resized(keys="mask", spatial_size=(image_size, image_size), mode="nearest"),
        Resized(keys="image", spatial_size=(image_size, image_size)),
        CastToTyped(keys="image", dtype=np.dtype(np.uint8)),
    ]
    scale = ScaleIntensityRanged(
        keys="image", a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True
    )
    if split == "val":
        chain += [
            SelectCycleFramesd("image", **timing),
            scale,
            ToTensord(keys=keys),
            Lambda(clip_cycle_item),
        ]
    elif buffer:
        chain += [
            RandSelectCycleFramesd("image", select_frames=False, **timing),
            Lambda(clip_cycle_raw),
        ]
    else:
        chain += [
            RandSelectCycleFramesd("image", **timing),
            scale,
            ToTensord(keys=keys),
            Lambda(clip_cycle_item),
        ]
    if split == "train":
        next(t for t in chain if isinstance(t, RandSelectCycleFramesd)).set_random_state(
            seed=int(seed)
        )
    return chain


def compose_cycle_dataset(
    raw: Dataset,
    *,
    split: str,
    image_size: int,
    default_heart_rate: float = 65.0,
    default_fps: float = 30.0,
    buffer: bool = False,
    cache_rate: float = 1.0,
    cache_num: int | None = None,
    replace_rate: float = 0.0,
    num_workers: int = 0,
    num_replace_workers: int = 1,
    seed: int = 42,
    runtime_cache: bool = False,
    sector: SectorConfig | None = None,
    stores: ClipStores | None = None,
) -> Dataset:
    """One split's cached cycle dataset: :func:`build_cycle_chain` and :func:`make_cached_dataset`.

    *raw* must already carry cine timing (``echocg_osc.cine.with_cine_timing``): every entry
    holds one cycle. ``replace_rate > 0`` selects the smart cache (``cache_num`` clips in a
    seeded random order, a share of them swapped per cache epoch). *stores* (optional) keeps
    the clips of the chain's cached part on disk (:mod:`echocg_osc.clipstore`).
    """
    chain = build_cycle_chain(
        split,
        int(image_size),
        sector=sector,
        default_heart_rate=default_heart_rate,
        default_fps=default_fps,
        buffer=buffer,
        seed=int(seed),
    )
    return make_cached_dataset(
        raw,
        chain,
        cache_rate=cache_rate,
        cache_num=cache_num,
        replace_rate=replace_rate,
        num_workers=num_workers,
        num_replace_workers=num_replace_workers,
        seed=seed,
        runtime_cache=runtime_cache,
        clip_store=(
            stores.for_chain(
                "cycle", chain[:CYCLE_CACHED_TRANSFORMS], image_size=int(image_size), sector=sector
            )
            if stores is not None
            else None
        ),
        cached=CYCLE_CACHED_TRANSFORMS,
    )


#: Transforms of the cycle chain before its first random one: what a cache (and a clip store) holds.
CYCLE_CACHED_TRANSFORMS = 7
