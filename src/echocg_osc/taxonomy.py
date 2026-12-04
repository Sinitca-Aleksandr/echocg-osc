"""Taxonomy of echocardiographic viewing classes used in the study.

The nine designated views (canonical class order, acquisition variants merged) and the
mapping of the 23 ECHOVIEW view keys onto them. ECHOVIEW (Zhang et al.) ships one
``prob_<key>`` column per class; acquisition variants (zoomed, far/near, occluded
atrium/ventricle) merge onto their parent view, the residual ``other`` class and the
non-standard views (A5C, RV inflow, suprasternal) are reserved as unknowns, and
``subcostal`` lends noise to S4C.

Two label spaces share this module: the nine designated views (classification, CAMEO
comparison) and the 23 raw ECHOVIEW keys (the VAE's supervised-clustering space, where
the reserved keys never receive a supervised label: a reserved unknown is not required
to be compact, so clustering it would be harmful).
"""

from enum import StrEnum
from typing import Final

#: The nine designated views in canonical class order (Zhang et al. taxonomy, acquisition
#: variants merged). Integer labels of every corpus (MIMIC-IV-ECHO, CAMEO) index this tuple.
VIEW9: tuple[str, ...] = (
    "a2c",
    "a3c",
    "a4c",
    "plax",
    "psax_apical",
    "psax_aortic",
    "psax_mitral",
    "psax_papillary",
    "s4c",
)

#: Display names of :data:`VIEW9`, in the same order (the CAMEO protocol names).
VIEW9_NAMES: tuple[str, ...] = (
    "A2C",
    "A3C",
    "A4C",
    "PLAX",
    "PSAX-Apical",
    "PSAX-Aortic",
    "PSAX-Mitral",
    "PSAX-Papillary",
    "S4C",
)

#: ECHOVIEW hard labels that are neither one of the nine views nor ``other``; reserved for
#: post-hoc rejection analysis and never used for training.
RESERVED_UNKNOWN: tuple[str, ...] = ("a5c", "rvinf", "suprasternal", "other")


class ClipRole(StrEnum):
    """Role of an annotated ECHOVIEW clip in the study.

    Every clip whose subject is known belongs to its subject's split (``train``/``val``);
    clips without a subject id cannot be leakage-checked and stay excluded.
    """

    TRAIN = "train"
    VAL = "val"
    EXCLUDED_NO_SUBJECT = "excluded_no_subject"


def view_index(view: str) -> int:
    """Integer label of a designated view (its position in :data:`VIEW9`)."""
    try:
        return VIEW9.index(view)
    except ValueError as e:
        raise ValueError(f"{view!r} is not one of the nine designated views") from e


def echoview_index(key: str) -> int:
    """Integer label of a raw ECHOVIEW view key (its position in :data:`ECHOVIEW_KEYS`)."""
    try:
        return ECHOVIEW_KEYS.index(key)
    except ValueError as e:
        raise ValueError(f"{key!r} is not one of the 23 ECHOVIEW view keys") from e


def view_name(view: str) -> str:
    """Display name of a designated view."""
    return VIEW9_NAMES[view_index(view)]


# ----- ECHOVIEW (Zhang et al.) view-key mapping ------------------------------------------------
ECHOVIEW_KEYS: Final[tuple[str, ...]] = (
    "plax_plax",
    "plax_far",
    "plax_laz",
    "plax_lac",
    "psax_az",
    "psax_avz",
    "psax_mv",
    "psax_pap",
    "psax_apex",
    "a2c",
    "a2c_laocc",
    "a2c_lvocc_s",
    "a3c",
    "a3c_laocc",
    "a3c_lvocc_s",
    "a4c",
    "a4c_laocc",
    "a4c_lvocc_s",
    "a5c",
    "rvinf",
    "suprasternal",
    "subcostal",
    "other",
)

#: ECHOVIEW key -> designated view, or ``None`` when the key is reserved as unknown.
ECHOVIEW_TO_VIEW9: Final[dict[str, str | None]] = {
    "plax_plax": "plax",
    "plax_far": "plax",
    "plax_laz": "plax",
    "plax_lac": "plax",
    "psax_az": "psax_aortic",
    "psax_avz": "psax_aortic",
    "psax_mv": "psax_mitral",
    "psax_pap": "psax_papillary",
    "psax_apex": "psax_apical",
    "a2c": "a2c",
    "a2c_laocc": "a2c",
    "a2c_lvocc_s": "a2c",
    "a3c": "a3c",
    "a3c_laocc": "a3c",
    "a3c_lvocc_s": "a3c",
    "a4c": "a4c",
    "a4c_laocc": "a4c",
    "a4c_lvocc_s": "a4c",
    "subcostal": "s4c",
    "a5c": None,
    "rvinf": None,
    "suprasternal": None,
    "other": None,
}


def view9_of(key: str) -> str | None:
    """Designated view of an ECHOVIEW key, ``None`` for keys reserved as unknown."""
    try:
        return ECHOVIEW_TO_VIEW9[key]
    except KeyError as e:
        raise KeyError(f"unknown ECHOVIEW view key: {key!r}") from e


def is_nine_view(key: str) -> bool:
    """Whether an ECHOVIEW key maps onto one of the nine designated views."""
    return view9_of(key) is not None
