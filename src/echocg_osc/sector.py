"""Imaging-sector masks.

Primary source is the DICOM *US Region Calibration* module (``SequenceOfUltrasoundRegions``).
A sector is reconstructed from its region box -- the MIMIC-IV-ECHO writer stores the fan's
bounding box with the apex at the horizontal centre of the top edge: its ``ReferencePixelX0/Y0``
tags (box-relative) repeat exactly that when written, and are used as the apex; a region whose
tags are missing or not apex-like still describes the sector, built from the box itself (apex at
the top-edge centre, depth to the box bottom, ``TransducerData`` theta when valid, else the angle
that inscribes the box width at the apex depth). Philips exports write ``RegionSpatialFormat=1``
for these spatial regions and may type them tissue (1) or colour flow (2); both are accepted and
the largest area wins. A genuinely linear probe (``TransducerType`` LINEAR) keeps its rectangular
box. Candidates that fail the sanity checks are rejected.
Fallbacks: a threshold-based mask computed from the frames, then the full frame. The chosen source
is reported so the paper can state its share.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pydicom
from scipy import ndimage

from echocg_osc.config import SectorConfig

MaskSource = Literal["dicom", "image", "full"]
MASK_SOURCES: tuple[str, ...] = ("dicom", "image", "full")

#: Region Spatial Format values accepted as B-mode image regions.
SPATIAL_FORMATS: frozenset[int] = frozenset({1, 4, 5})
#: Region Data Type values accepted: tissue (1) and colour flow (2) -- Philips boxes both the
#: same way, and the area-based pick keeps the tissue region when both are present.
DATA_TYPES: frozenset[int] = frozenset({1, 2})
#: ``TransducerData`` type code of the theta angle.
TRANSDUCER_THETA_TYPE = 4
MIN_ANGLE_DEG, MAX_ANGLE_DEG = 10.0, 120.0
MIN_SHARE, MAX_SHARE = 0.05, 1.0
ISOTROPY_TOLERANCE = 0.10


@dataclass(frozen=True)
class RegionSpec:
    """Geometry of one ultrasound region in native pixel coordinates."""

    kind: Literal["sector", "rect"]
    x0: float
    y0: float
    x1: float
    y1: float
    apex: tuple[float, float] | None = None
    radius: float | None = None
    half_angle_deg: float | None = None
    axis: tuple[float, float] = (0.0, 1.0)
    angle_source: str = "box"

    @property
    def is_sector(self) -> bool:
        return self.kind == "sector"


def find_region_sequence(ds: pydicom.Dataset) -> pydicom.Sequence | None:
    """Locate ``SequenceOfUltrasoundRegions`` at top level or in the functional groups."""
    seq = ds.get("SequenceOfUltrasoundRegions")
    if seq is not None and len(seq) > 0:
        return seq
    for key in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        groups = ds.get(key)
        if groups is None or len(groups) == 0:
            continue
        seq = groups[0].get("SequenceOfUltrasoundRegions")
        if seq is not None and len(seq) > 0:
            return seq
    return None


def theta_from_transducer_data(ds: pydicom.Dataset) -> float | None:
    """Full opening angle in degrees from the legacy ``TransducerData`` (type 4 = theta), if any.

    The attribute holds ``(type, value)`` pairs; only pairs whose type is *theta* are used.
    Values may arrive as integers or as a backslash-separated string depending on the VR.
    """
    data = ds.get("TransducerData")
    if data is None:
        return None
    items = data if hasattr(data, "__iter__") and not isinstance(data, str) else [data]
    values: list[float] = []
    for item in items:
        values.extend(float(part) for part in str(item).split("\\") if part.strip())
    for i in range(0, len(values) - 1, 2):
        if int(values[i]) == TRANSDUCER_THETA_TYPE:
            return values[i + 1]
    return None


def _is_linear_transducer(item: pydicom.Dataset) -> bool:
    kind = str(item.get("TransducerType", "")).upper()
    return "LINEAR" in kind


def _sector_from_box(
    item: pydicom.Dataset, x0: float, y0: float, x1: float, y1: float
) -> RegionSpec | None:
    """Sector from the region box alone: apex at the top-edge centre, depth to the box bottom.

    The writer stores the box as the fan's bounding box, so the opening angle inscribes the box
    width at the apex depth unless ``TransducerData`` carries a valid theta. ``None`` when the
    box is degenerate or the angle is out of bounds.
    """
    radius = y1 - y0
    if radius <= 0:
        return None
    theta = theta_from_transducer_data(item)
    source = "TransducerData"
    if theta is None or not (MIN_ANGLE_DEG <= theta <= MAX_ANGLE_DEG):
        theta = math.degrees(2.0 * math.asin(min(1.0, (x1 - x0) / (2.0 * radius))))
        source = "box"
    if not (MIN_ANGLE_DEG <= theta <= MAX_ANGLE_DEG):
        return None
    return RegionSpec(
        "sector",
        x0,
        y0,
        x1,
        y1,
        apex=((x0 + x1) / 2.0, y0),
        radius=radius,
        half_angle_deg=theta / 2.0,
        axis=(0.0, 1.0),
        angle_source=source,
    )


def _make_spec(
    item: pydicom.Dataset,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    ref_x: object,
    ref_y: object,
) -> RegionSpec | None:
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    eps = 1e-6
    has_ref = ref_x is not None and ref_y is not None
    if _is_linear_transducer(item):
        return RegionSpec("rect", x0, y0, x1, y1)
    if not has_ref:
        return _sector_from_box(item, x0, y0, x1, y1)
    # the MIMIC-IV-ECHO writer stores the reference pixel relative to the REGION box (the apex
    # sits at the horizontal centre of the box, y at its top edge); translate to image coordinates
    ax, ay = x0 + float(ref_x), y0 + float(ref_y)
    at_corner = abs(ax - x0) <= eps and abs(ay - y0) <= eps
    centred = abs(ax - cx) <= 0.1 * (x1 - x0) + eps
    is_sector = not at_corner and (centred or ay < y0 - eps)
    if not is_sector:
        # the tags are inconsistently written across exports and may not mark the apex; the box
        # still bounds the fan with the apex at its top-edge centre, so build the sector from it
        return _sector_from_box(item, x0, y0, x1, y1)

    vx, vy = cx - ax, cy - ay
    if abs(vx) > abs(vy):
        axis: tuple[float, float] = (math.copysign(1.0, vx), 0.0)
    else:
        axis = (0.0, math.copysign(1.0, vy) if vy != 0 else 1.0)
    if axis[1] > 0:
        radius = y1 - ay
    elif axis[1] < 0:
        radius = ay - y0
    elif axis[0] > 0:
        radius = x1 - ax
    else:
        radius = ax - x0
    if radius <= 0:
        return None

    theta = theta_from_transducer_data(item)
    source = "TransducerData"
    if theta is None or not (MIN_ANGLE_DEG <= theta <= MAX_ANGLE_DEG):
        ratio = min(1.0, (x1 - x0) / (2.0 * radius))
        theta = math.degrees(2.0 * math.asin(ratio))
        source = "box"
    if not (MIN_ANGLE_DEG <= theta <= MAX_ANGLE_DEG):
        return None
    return RegionSpec(
        "sector",
        x0,
        y0,
        x1,
        y1,
        apex=(ax, ay),
        radius=radius,
        half_angle_deg=theta / 2.0,
        axis=axis,
        angle_source=source,
    )


def _spacing_is_plausible(item: pydicom.Dataset) -> bool:
    """Physical pixel spacing positive and, when both axes share units, isotropic (±10 %).

    For sector regions the x axis may carry angular units, in which case the two deltas are
    not comparable and only positivity is checked.
    """
    dx, dy = item.get("PhysicalDeltaX"), item.get("PhysicalDeltaY")
    if dx is None or dy is None:
        return True
    dx, dy = float(dx), float(dy)
    if dx <= 0 or dy <= 0:
        return False
    ux = item.get("PhysicalUnitsXDirection")
    uy = item.get("PhysicalUnitsYDirection")
    if ux is not None and uy is not None and int(ux) != int(uy):
        return True
    return abs(dx / dy - 1.0) <= ISOTROPY_TOLERANCE


def largest_region(
    ds: pydicom.Dataset,
) -> tuple[pydicom.Dataset, tuple[float, float, float, float]] | None:
    """The largest B-mode region item of the sequence and its box ``(x0, y0, x1, y1)``.

    Every reader of the region goes through here -- the sector mask
    (:func:`region_geometry`) and the pixel aspect of the padding
    (:func:`echocg_osc.transforms.physical_aspect`) -- so that they describe the same region
    of a clip that carries several. ``None`` when the sequence is missing or no item is a
    B-mode region with a non-empty box.
    """
    seq = find_region_sequence(ds)
    if seq is None:
        return None
    candidates: list[tuple[float, pydicom.Dataset, tuple[float, float, float, float]]] = []
    for item in seq:
        fmt = item.get("RegionSpatialFormat")
        dtype = item.get("RegionDataType", 1)
        if fmt is None or int(fmt) not in SPATIAL_FORMATS:
            continue
        if dtype is not None and int(dtype) not in DATA_TYPES:
            continue
        box = tuple(
            item.get(k)
            for k in (
                "RegionLocationMinX0",
                "RegionLocationMinY0",
                "RegionLocationMaxX1",
                "RegionLocationMaxY1",
            )
        )
        if any(v is None for v in box):
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if area > 0:
            candidates.append((area, item, (x0, y0, x1, y1)))
    if not candidates:
        return None
    _, item, box = max(candidates, key=lambda c: c[0])
    return item, box


def region_geometry(ds: pydicom.Dataset, frame_shape: tuple[int, int]) -> RegionSpec | None:
    """Geometry of the largest plausible B-mode region, or ``None`` when none passes the checks.

    Sanity checks: positive, isotropic (±10 %) physical pixel spacing where comparable; sector
    angle within 10--120 degrees; the resulting mask covers 5--100 % of the frame.
    """
    found = largest_region(ds)
    if found is None:
        return None
    item, (x0, y0, x1, y1) = found
    if not _spacing_is_plausible(item):
        return None
    spec = _make_spec(
        item, x0, y0, x1, y1, item.get("ReferencePixelX0"), item.get("ReferencePixelY0")
    )
    if spec is None:
        return None
    share = float(region_mask(spec, frame_shape).mean())
    if not (MIN_SHARE <= share <= MAX_SHARE):
        return None
    return spec


def region_mask(spec: RegionSpec, shape: tuple[int, int]) -> np.ndarray:
    """Boolean mask of *spec* at native resolution (pixel centres at integer coordinates)."""
    h, w = shape
    if spec.kind == "rect":
        mask = np.zeros((h, w), dtype=bool)
        xs0, xs1 = max(0, math.floor(spec.x0)), min(w, math.ceil(spec.x1) + 1)
        ys0, ys1 = max(0, math.floor(spec.y0)), min(h, math.ceil(spec.y1) + 1)
        if xs0 < xs1 and ys0 < ys1:
            mask[ys0:ys1, xs0:xs1] = True
        return mask
    assert spec.apex is not None and spec.radius is not None and spec.half_angle_deg is not None
    ax, ay = spec.apex
    ux, uy = spec.axis
    xs = np.arange(w, dtype=np.float64)[None, :] - ax
    ys = np.arange(h, dtype=np.float64)[:, None] - ay
    dist2 = xs * xs + ys * ys
    along = xs * ux + ys * uy
    cos_half = math.cos(math.radians(spec.half_angle_deg))
    with np.errstate(invalid="ignore"):
        inside_angle = along >= np.sqrt(dist2) * cos_half - 1e-6
    return (dist2 <= spec.radius * spec.radius) & inside_angle


def disk_structure(radius: int) -> np.ndarray:
    """Boolean disk of *radius* for binary closing."""
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return xx * xx + yy * yy <= radius * radius


def image_mask(frames: np.ndarray, threshold: float = 0.02, closing_radius: int = 5) -> np.ndarray:
    """Threshold-based sector mask: median of up to three frames, despeckle, closing, largest.

    *frames* are uint8, shape ``[H, W]`` or ``[n, H, W]``. Pixels brighter than ``threshold``
    of the [0, 1] range are foreground after a 5x5 median filter suppresses the thin bright
    overlays (ECG traces, text strokes) that would otherwise bleed into the mask. The border is
    treated as foreground during closing so that a sector touching the image edge is not eroded.
    """
    stack = frames[None] if frames.ndim == 2 else frames
    if stack.shape[0] > 3:
        idx = np.linspace(0, stack.shape[0] - 1, 3).round().astype(int)
        stack = stack[idx]
    h, w = stack.shape[-2:]
    med = np.median(stack.astype(np.float32), axis=0) / 255.0
    med = ndimage.median_filter(med, size=5)
    binary = med > threshold
    if closing_radius > 0:
        disk = disk_structure(closing_radius)
        # Outside the frame counts as background for the dilation and as foreground for the
        # erosion, so a sector touching the image edge is not eaten while a black frame stays
        # empty (padding the array instead would create a false foreground ring).
        dilated = ndimage.binary_dilation(binary, structure=disk, border_value=0)
        binary = ndimage.binary_erosion(dilated, structure=disk, border_value=1)
    labels, n = ndimage.label(binary)
    if n == 0:
        return np.zeros((h, w), dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == int(sizes.argmax()))


def mask_share(mask: np.ndarray) -> float:
    return float(mask.mean())


def resolve_mask(
    ds: pydicom.Dataset,
    frames_uint8: np.ndarray,
    shape: tuple[int, int],
    sector: SectorConfig | None = None,
    forced: str | None = None,
) -> tuple[np.ndarray, str]:
    """Return ``(mask, source)`` with ``source`` in ``{"dicom", "image", "full"}``.

    *forced* replays a source decided earlier (recorded in the pool): ``"dicom"`` recomputes
    the geometry, ``"image"`` the threshold mask, ``"full"`` the whole frame. Without *forced*
    the order is geometry, then threshold, then full.
    """
    sector = sector or SectorConfig()
    if forced not in (None, *MASK_SOURCES):
        raise ValueError(f"unknown mask source {forced!r}")

    def from_image() -> np.ndarray | None:
        mask = image_mask(frames_uint8, sector.threshold, sector.closing_radius)
        share = mask_share(mask)
        return mask if MIN_SHARE <= share <= MAX_SHARE else None

    if forced == "full":
        return np.ones(shape, dtype=bool), "full"
    if forced != "image":
        spec = region_geometry(ds, shape)
        if spec is not None:
            return region_mask(spec, shape), "dicom"
        if forced == "dicom":
            mask = from_image()
            return (mask, "image") if mask is not None else (np.ones(shape, dtype=bool), "full")
    mask = from_image()
    if mask is not None:
        return mask, "image"
    return np.ones(shape, dtype=bool), "full"
