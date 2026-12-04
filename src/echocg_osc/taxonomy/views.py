"""Taxonomy of echocardiographic viewing classes used in the study."""

from enum import StrEnum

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
    """Role of an ECHOVIEW clip in the study."""

    TRAIN = "train"
    VAL = "val"
    RESERVED_UNKNOWN = "reserved_unknown"
    EXCLUDED_NOT_NINE_VIEW = "excluded_not_nine_view"
    EXCLUDED_NO_SUBJECT = "excluded_no_subject"


#: Roles whose clips carry one of the nine designated views.
NINE_VIEW_ROLES: frozenset[str] = frozenset({ClipRole.TRAIN, ClipRole.VAL})


def view_index(view: str) -> int:
    """Integer label of a designated view (its position in :data:`VIEW9`)."""
    try:
        return VIEW9.index(view)
    except ValueError as e:
        raise ValueError(f"{view!r} is not one of the nine designated views") from e


def view_name(view: str) -> str:
    """Display name of a designated view."""
    return VIEW9_NAMES[view_index(view)]
