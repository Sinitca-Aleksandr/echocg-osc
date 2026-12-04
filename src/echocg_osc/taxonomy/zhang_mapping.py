"""Mapping of the 23 ECHOVIEW view keys onto the nine designated views.

ECHOVIEW (Zhang et al.) ships one ``prob_<key>`` column per class. Acquisition variants
(zoomed, far/near, occluded atrium/ventricle) are merged onto their parent view; the
residual ``other`` class and the non-standard views (A5C, RV inflow, suprasternal) are
reserved as unknowns. ``subcostal`` lends noise to S4C.
"""

from typing import Final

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
