"""Synthetic DICOM files and a synthetic ECHOVIEW table for the tests.

Everything is generated on the fly: explicit VR little endian, uncompressed, multi-frame,
with or without an Ultrasound Region Calibration sequence. No dataset, network or pretrained
weights are needed.
"""

import hashlib
import math
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pydicom.encaps
from PIL import Image
from pydicom.uid import ExplicitVRLittleEndian, JPEGBaseline8Bit, generate_uid

from echocg_osc.splits import mimic_dicom_relpath
from echocg_osc.taxonomy import ECHOVIEW_KEYS

FRAME_TIME_MS = 33.3
SECTOR_VALUE = 160


def draw_sector(
    h: int,
    w: int,
    apex: tuple[float, float],
    radius: float,
    half_angle_deg: float,
    value: int = SECTOR_VALUE,
) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w]
    dx, dy = xs - apex[0], ys - apex[1]
    dist = np.sqrt(dx * dx + dy * dy)
    ang = np.abs(np.arctan2(dx, dy))
    img = np.zeros((h, w), dtype=np.uint8)
    img[(dist <= radius) & (ang <= math.radians(half_angle_deg))] = value
    return img


def draw_rect(
    h: int, w: int, box: tuple[int, int, int, int], value: int = SECTOR_VALUE
) -> np.ndarray:
    x0, y0, x1, y1 = box
    img = np.zeros((h, w), dtype=np.uint8)
    img[y0:y1, x0:x1] = value
    return img


def sector_geometry(h: int, w: int) -> dict:
    """Apex, radius and half-angle of the sector :func:`draw_sector` draws in an ``h x w`` frame."""
    apex = (w / 2.0, 8.0)
    radius = h - 1 - apex[1]
    half = math.degrees(math.asin((w / 2 - 1) / radius))
    return {"apex": apex, "radius": radius, "half": half, "box": (0, 8, w - 1, h - 1)}


def region_item(
    box: tuple[int, int, int, int],
    apex: tuple[float, float] | None = None,
    *,
    spatial_format: int = 1,
    data_type: int = 1,
    physical_delta: tuple[float, float] = (0.3, 0.3),
    transducer_data: list[int] | None = None,
    transducer_type: str | None = None,
    units: tuple[int, int] | None = None,
) -> pydicom.Dataset:
    item = pydicom.Dataset()
    item.RegionSpatialFormat = spatial_format
    item.RegionDataType = data_type
    x0, y0, x1, y1 = box
    item.RegionLocationMinX0 = x0
    item.RegionLocationMinY0 = y0
    item.RegionLocationMaxX1 = x1
    item.RegionLocationMaxY1 = y1
    if apex is not None:
        # the reference pixel is stored relative to the region box (the MIMIC-IV-ECHO
        # convention), while *apex* is given in image coordinates
        item.ReferencePixelX0 = int(round(apex[0] - x0))
        item.ReferencePixelY0 = int(round(apex[1] - y0))
    if physical_delta is not None:
        item.PhysicalDeltaX, item.PhysicalDeltaY = physical_delta
    if units is not None:
        item.PhysicalUnitsXDirection, item.PhysicalUnitsYDirection = units
    if transducer_data is not None:
        # VR US/SS in the standard; the fixture sets it explicitly (the dictionary says LO).
        item.add_new(0x00185010, "US", transducer_data)
    if transducer_type is not None:
        item.TransducerType = transducer_type
    return item


def write_dicom(
    path: Path | str,
    pixel_bytes: bytes,
    *,
    rows: int,
    cols: int,
    n_frames: int,
    bits: int = 8,
    samples_per_pixel: int = 1,
    photometric: str = "MONOCHROME2",
    regions: list[pydicom.Dataset] | None = None,
    frame_time: float | None = FRAME_TIME_MS,
    heart_rate: float | None = None,
    cine_rate: float | None = None,
    extra: dict | None = None,
) -> Path:
    """Write one uncompressed multiframe DICOM; the timing tags go in when they are given."""
    ds = pydicom.Dataset()
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
    ds.SOPInstanceUID = generate_uid()
    ds.PatientName = "TEST^SYNTHETIC"
    ds.PatientID = "SYNTHETIC"
    ds.Modality = "US"
    ds.SamplesPerPixel = samples_per_pixel
    ds.PhotometricInterpretation = photometric
    ds.Rows, ds.Columns = int(rows), int(cols)
    if n_frames > 1:
        ds.NumberOfFrames = int(n_frames)
    ds.BitsAllocated = int(bits)
    ds.BitsStored = int(bits)
    ds.HighBit = int(bits) - 1
    ds.PixelRepresentation = 0
    if samples_per_pixel == 3:
        ds.PlanarConfiguration = 0
    if frame_time is not None:
        ds.FrameTime = float(frame_time)
    if heart_rate is not None:
        ds.HeartRate = int(heart_rate)
    if cine_rate is not None:
        ds.CineRate = int(cine_rate)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    if regions:
        ds.SequenceOfUltrasoundRegions = pydicom.Sequence(regions)
    for key, value in (extra or {}).items():
        setattr(ds, key, value)
    ds.PixelData = pixel_bytes
    ds.file_meta = pydicom.dataset.FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)
    return path


def frames_to_bytes(frames: np.ndarray, photometric: str) -> bytes:
    """Encode ``[n, H, W]`` uint8 frames; YBR_FULL_422 uses the (Y, Y, Cb, Cr) group layout."""
    if photometric != "YBR_FULL_422":
        return np.ascontiguousarray(frames).tobytes()
    n, h, w = frames.shape
    assert w % 2 == 0
    groups = np.zeros((n, h, w // 2, 4), dtype=np.uint8)
    groups[..., 0] = frames[..., 0::2]
    groups[..., 1] = frames[..., 1::2]
    groups[..., 2] = 128
    groups[..., 3] = 128
    return groups.tobytes()


def write_jpeg_cine(
    path: Path,
    frames: np.ndarray,
    *,
    photometric: str = "MONOCHROME2",
    quality: int = 92,
    regions: list[pydicom.Dataset] | None = None,
    heart_rate: float | None = None,
    frame_time: float | None = None,
    cine_rate: float | None = None,
) -> Path:
    """JPEG Baseline multiframe DICOM (transfer syntax ``1.2.840.10008.1.2.4.50``).

    Every frame of the ``(N, H, W)`` grayscale or ``(N, H, W, 3)`` colour stack is encoded as
    one JPEG fragment with Pillow and encapsulated -- the MIMIC-IV-ECHO storage format that
    the reader's Pillow fast path decodes (``photometric`` is only the declared tag). The
    timing tags are written only when given.
    """
    fragments = []
    for frame in frames:
        img = Image.fromarray(frame, mode="L" if frame.ndim == 2 else "RGB")
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        fragments.append(buf.getvalue())

    ds = pydicom.Dataset()
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
    ds.SOPInstanceUID = generate_uid()
    ds.PatientName = "TEST^SYNTHETIC"
    ds.Modality = "US"
    ds.Rows, ds.Columns = int(frames.shape[1]), int(frames.shape[2])
    ds.NumberOfFrames = int(frames.shape[0])
    ds.SamplesPerPixel = 1 if frames.ndim == 3 else 3
    if frames.ndim == 4:
        ds.PlanarConfiguration = 0
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    if regions:
        ds.SequenceOfUltrasoundRegions = pydicom.Sequence(regions)
    if frame_time is not None:
        ds.FrameTime = float(frame_time)
    if heart_rate is not None:
        ds.HeartRate = int(heart_rate)
    if cine_rate is not None:
        ds.CineRate = int(cine_rate)
    ds.file_meta = pydicom.dataset.FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.PixelData = pydicom.encaps.encapsulate(fragments)
    ds["PixelData"].is_undefined_length = True
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)
    return path


#: The synthetic corpus: one dict per clip.
CLIP_SPECS: list[dict] = [
    dict(
        subject=10000001,
        study=10000001,
        seq=1,
        n_frames=12,
        hw=(64, 80),
        label="a4c",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000001,
        study=10000001,
        seq=2,
        n_frames=20,
        hw=(48, 64),
        label="plax_plax",
        photometric="MONOCHROME2",
        bits=8,
        shape="rect",
        regions=False,
    ),
    dict(
        subject=10000002,
        study=10000002,
        seq=1,
        n_frames=9,
        hw=(40, 48),
        label="a2c_laocc",
        photometric="MONOCHROME1",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000002,
        study=10000002,
        seq=2,
        n_frames=15,
        hw=(32, 40),
        label="psax_az",
        photometric="MONOCHROME2",
        bits=16,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000003,
        study=10000003,
        seq=1,
        n_frames=10,
        hw=(32, 40),
        label="subcostal",
        photometric="YBR_FULL_422",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000003,
        study=10000003,
        seq=2,
        n_frames=2,
        hw=(32, 40),
        label="a3c",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000003,
        study=10000003,
        seq=3,
        n_frames=12,
        hw=(32, 40),
        label="other",
        photometric="MONOCHROME2",
        bits=8,
        shape="rect",
        regions=False,
    ),
    dict(
        subject=10000004,
        study=10000004,
        seq=1,
        n_frames=30,
        hw=(40, 48),
        label="psax_mv",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000004,
        study=10000004,
        seq=2,
        n_frames=12,
        hw=(32, 40),
        label="a5c",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000005,
        study=10000005,
        seq=1,
        n_frames=25,
        hw=(40, 56),
        label="psax_pap",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000006,
        study=10000006,
        seq=1,
        n_frames=18,
        hw=(40, 56),
        label="rvinf",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000007,
        study=10000007,
        seq=1,
        n_frames=22,
        hw=(48, 64),
        label="a3c",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000007,
        study=10000007,
        seq=2,
        n_frames=14,
        hw=(48, 64),
        label="plax_laz",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
    ),
    dict(
        subject=10000008,
        study=10000008,
        seq=1,
        n_frames=12,
        hw=(32, 40),
        label="a2c",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        no_subject=True,
    ),
    dict(
        subject=10000008,
        study=10000008,
        seq=2,
        n_frames=12,
        hw=(32, 40),
        label="suprasternal",
        photometric="MONOCHROME2",
        bits=8,
        shape="rect",
        regions=False,
        no_subject=True,
    ),
    # Unannotated clips: on disk and in the study list, but absent from the ECHOVIEW table.
    # One per annotated subject (they follow their subject's split) ...
    *[
        dict(
            subject=subject,
            study=subject,
            seq=90,
            n_frames=30 if subject == 10000003 else 10,
            hw=(32, 40),
            photometric="MONOCHROME2",
            bits=8,
            shape="rect",
            regions=False,
            no_annotation=True,
        )
        for subject in range(10000001, 10000008)
    ],
    # ... a subject owning unannotated clips only (outside ECHOVIEW, so always trained on) ...
    dict(
        subject=10000009,
        study=10000009,
        seq=1,
        n_frames=12,
        hw=(32, 40),
        photometric="MONOCHROME2",
        bits=8,
        shape="rect",
        regions=False,
        no_annotation=True,
    ),
    dict(
        subject=10000009,
        study=10000009,
        seq=2,
        n_frames=14,
        hw=(32, 40),
        photometric="MONOCHROME2",
        bits=8,
        shape="rect",
        regions=False,
        no_annotation=True,
    ),
    # ... and a study missing from the study list entirely (no subject -> skipped).
    dict(
        subject=10000010,
        study=10000010,
        seq=1,
        n_frames=10,
        hw=(32, 40),
        photometric="MONOCHROME2",
        bits=8,
        shape="rect",
        regions=False,
        no_annotation=True,
        no_subject=True,
    ),
]

#: Native frame size of the cycle corpus.
CYCLE_HW = (24, 32)

#: The cycle corpus: five subjects, native frames 24 x 32, 30-60 frames, every timing variant
#: once. With ``split_seed=0`` the third of the five subjects (``10000013``) is the validation
#: subject: it owns 4 clips, 3 of which hold a cycle.
CYCLE_CLIP_SPECS: list[dict] = [
    # train subjects 10000011 / 10000012 / 10000014 / 10000015
    dict(  # HeartRate and FrameTime from the header: the usual clip
        subject=10000011,
        study=10000011,
        seq=1,
        n_frames=60,
        hw=CYCLE_HW,
        label="psax_az",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=60,
        frame_time=33.3,
    ),
    dict(  # HeartRate outside [20, 250]: the default heart rate
        subject=10000011,
        study=10000011,
        seq=2,
        n_frames=40,
        hw=CYCLE_HW,
        label="a3c",
        photometric="MONOCHROME2",
        bits=8,
        shape="rect",
        regions=False,
        heart_rate=300,
        frame_time=33.3,
    ),
    dict(  # no FrameTime: the frame rate comes from CineRate
        subject=10000012,
        study=10000012,
        seq=1,
        n_frames=50,
        hw=CYCLE_HW,
        label="a4c_laocc",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=75,
        frame_time=None,
        cine_rate=25,
    ),
    dict(  # neither FrameTime nor CineRate: the default frame rate
        subject=10000012,
        study=10000012,
        seq=2,
        n_frames=35,
        hw=CYCLE_HW,
        label="subcostal",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=70,
        frame_time=None,
        cine_rate=None,
    ),
    dict(  # heart rate on the upper boundary of the valid range
        subject=10000014,
        study=10000014,
        seq=1,
        n_frames=30,
        hw=CYCLE_HW,
        label="rvinf",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=250,
        frame_time=33.3,
    ),
    dict(  # slower than the clip is long: one cycle of 60 frames in 40 frames
        subject=10000014,
        study=10000014,
        seq=2,
        n_frames=40,
        hw=CYCLE_HW,
        label="plax_laz",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=30,
        frame_time=33.3,
    ),
    dict(  # JPEG Baseline, the storage format of MIMIC-IV-ECHO
        subject=10000015,
        study=10000015,
        seq=1,
        n_frames=48,
        hw=CYCLE_HW,
        label="a4c",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=80,
        frame_time=33.3,
        jpeg=True,
    ),
    dict(  # 16-bit, without an ECHOVIEW annotation
        subject=10000015,
        study=10000015,
        seq=90,
        n_frames=44,
        hw=CYCLE_HW,
        photometric="MONOCHROME2",
        bits=16,
        shape="sector",
        regions=True,
        heart_rate=65,
        frame_time=33.3,
        no_annotation=True,
    ),
    # the validation subject: 4 clips, 3 of them valid
    dict(
        subject=10000013,
        study=10000013,
        seq=1,
        n_frames=40,
        hw=CYCLE_HW,
        label="a4c",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=70,
        frame_time=33.3,
    ),
    dict(  # no HeartRate: the default heart rate, fixed 45-degree targets
        subject=10000013,
        study=10000013,
        seq=2,
        n_frames=45,
        hw=CYCLE_HW,
        label="psax_az",
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=None,
        frame_time=33.3,
    ),
    dict(  # colour
        subject=10000013,
        study=10000013,
        seq=3,
        n_frames=36,
        hw=CYCLE_HW,
        label="a3c",
        photometric="YBR_FULL_422",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=90,
        frame_time=33.3,
    ),
    dict(  # one frame: no cycle
        subject=10000013,
        study=10000013,
        seq=90,
        n_frames=1,
        hw=CYCLE_HW,
        photometric="MONOCHROME2",
        bits=8,
        shape="sector",
        regions=True,
        heart_rate=60,
        frame_time=33.3,
        no_annotation=True,
    ),
]


def clip_frames(spec: dict, n_frames: int) -> np.ndarray:
    """Grayscale uint8 frames ``[n, H, W]`` of a clip spec (bright shape, small drift)."""
    h, w = spec["hw"]
    if spec["shape"] == "sector":
        g = sector_geometry(h, w)
        base = draw_sector(h, w, g["apex"], g["radius"], g["half"])
    else:
        base = draw_rect(h, w, (4, 6, w - 4, h - 3))
    return np.stack(
        [
            np.clip(base.astype(np.int16) + (i % 3) - 1, 0, 255).astype(np.uint8)
            for i in range(n_frames)
        ]
    )


def clip_regions(spec: dict) -> list[pydicom.Dataset] | None:
    if not spec["regions"]:
        return None
    h, w = spec["hw"]
    if spec["shape"] == "sector":
        g = sector_geometry(h, w)
        return [region_item(g["box"], apex=g["apex"])]
    return [region_item((4, 6, w - 4, h - 3), apex=None)]


def write_clip(spec: dict, root: Path) -> Path:
    """Write one clip of the corpus at its MIMIC-IV-ECHO location under *root*.

    A spec may carry the timing tags ``heart_rate``, ``frame_time`` and ``cine_rate`` (``None``:
    the tag is absent; without the key the frame time is the corpus default) and ``jpeg``
    (the JPEG Baseline storage format of MIMIC-IV-ECHO).
    """
    h, w = spec["hw"]
    n = spec["n_frames"]
    gray = clip_frames(spec, n)
    timing = {key: spec[key] for key in ("heart_rate", "frame_time", "cine_rate") if key in spec}
    regions = clip_regions(spec)
    if spec.get("jpeg"):
        return write_jpeg_cine(dicom_path(spec, root), gray, regions=regions, **timing)
    extra: dict = {}
    if spec["bits"] == 16:
        scale = 200
        frames16 = (gray.astype(np.uint32) * scale).astype(np.uint16)
        pixel = frames16.tobytes()
        extra["SmallestImagePixelValue"] = 0
        extra["LargestImagePixelValue"] = scale * 255
    else:
        pixel = frames_to_bytes(gray, spec["photometric"])
    return write_dicom(
        dicom_path(spec, root),
        pixel,
        rows=h,
        cols=w,
        n_frames=n,
        bits=spec["bits"],
        samples_per_pixel=3 if spec["photometric"].startswith("YBR") else 1,
        photometric=spec["photometric"],
        regions=regions,
        extra=extra,
        **timing,
    )


def dicom_image_name(study: int, seq: int) -> str:
    """``<study>_<seq>.dcm`` name of one DICOM (the production format, defined once)."""
    return f"{study}_{seq:04d}.dcm"


def dicom_relpath(spec: dict) -> str:
    """Production MIMIC-IV-ECHO layout of one synthetic clip (delegates to ``splits``)."""
    return mimic_dicom_relpath(
        spec["subject"], spec["study"], dicom_image_name(spec["study"], spec["seq"])
    )


def dicom_path(spec: dict, root: Path) -> Path:
    return root / dicom_relpath(spec)


def clips_table(specs: list[dict] = CLIP_SPECS) -> pd.DataFrame:
    """Annotated clip specs of a corpus as a DataFrame (subject, study, seq, image, label)."""
    return pd.DataFrame(
        [
            {
                "subject": s["subject"],
                "study": s["study"],
                "seq": s["seq"],
                "image": dicom_image_name(s["study"], s["seq"]),
                "label": s["label"],
                "no_subject": s.get("no_subject", False),
            }
            for s in specs
            if not s.get("no_annotation")
        ]
    )


def write_echoview_csv(
    clips: pd.DataFrame,
    path: Path,
    seed: int = 0,
    confidence_range: tuple[float, float] = (0.5, 0.99),
) -> Path:
    """ECHOVIEW-style CSV: unnamed index, ``image``, 23 ``prob_*`` columns (label = argmax).

    The confidence of the hard label is drawn uniformly from *confidence_range* (the default
    straddles the 0.9 trust threshold).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _, c in clips.iterrows():
        probs = rng.uniform(0.0, 0.02, size=len(ECHOVIEW_KEYS))
        idx = ECHOVIEW_KEYS.index(c["label"])
        confidence = rng.uniform(*confidence_range)
        probs[idx] = 0.0
        probs[idx] = confidence * probs.sum() / (1.0 - confidence)
        rows.append(probs / probs.sum())
    df = pd.DataFrame(np.stack(rows), columns=[f"prob_{k}" for k in ECHOVIEW_KEYS])
    df.insert(0, "image", clips["image"].to_numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True, index_label=None)
    return path


def study_list_table(specs: list[dict] = CLIP_SPECS) -> pd.DataFrame:
    """Every study of a corpus except the ``no_subject`` ones, as ``study_id, subject_id``."""
    rows = sorted({(s["study"], s["subject"]) for s in specs if not s.get("no_subject")})
    return pd.DataFrame(rows, columns=["study_id", "subject_id"])


def write_study_list(path: Path, specs: list[dict] = CLIP_SPECS) -> Path:
    """echo-study-list.csv style table: every study of a corpus except the ``no_subject`` ones."""
    path.parent.mkdir(parents=True, exist_ok=True)
    study_list_table(specs).to_csv(path, index=False, lineterminator="\n")
    return path


def write_checksums(root: Path, skip: tuple[str, ...] = ()) -> Path:
    """``SHA256SUMS.txt`` with true digests of every corpus ``*.dcm`` file under *root*.

    Standard ``sha256sum`` format (two-space separator, POSIX relpaths, ``\\n`` endings).
    *skip* excludes relpaths, e.g. to simulate a file missing from a newer dataset version.
    Never written into the shared session corpus: tests copy the corpus and opt in.
    """
    lines = []
    for path in sorted((root / "files").rglob("*.dcm")):
        rel = path.relative_to(root).as_posix()
        if rel not in skip:
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}")
    sums = root / "SHA256SUMS.txt"
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums


def build_corpus(root: Path, seed: int = 0) -> dict[str, Path]:
    """Write the DICOM tree, the ECHOVIEW CSV and the study list under *root*."""
    root = Path(root)
    for spec in CLIP_SPECS:
        write_clip(spec, root / "mimic")
    clips = clips_table()
    return {
        "mimic_root": root / "mimic",
        "csv": write_echoview_csv(
            clips, root / "echoview" / "MIMIC_ECHO_View_Classifications.csv", seed
        ),
        "study_list": write_study_list(root / "mimic" / "echo-study-list.csv"),
        "clips": clips,
    }


def build_cycle_corpus(root: Path, seed: int = 0) -> dict[str, Path]:
    """Write the DICOM tree, the ECHOVIEW CSV and the study list of ``CYCLE_CLIP_SPECS``.

    Every annotated clip is trusted (confidence above 0.9), so the few-shot protocol sees them all.
    """
    root = Path(root)
    for spec in CYCLE_CLIP_SPECS:
        write_clip(spec, root / "mimic")
    clips = clips_table(CYCLE_CLIP_SPECS)
    return {
        "mimic_root": root / "mimic",
        "csv": write_echoview_csv(
            clips,
            root / "echoview" / "MIMIC_ECHO_View_Classifications.csv",
            seed,
            confidence_range=(0.91, 0.99),
        ),
        "study_list": write_study_list(root / "mimic" / "echo-study-list.csv", CYCLE_CLIP_SPECS),
        "clips": clips,
    }
