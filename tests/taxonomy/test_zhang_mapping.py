import pytest

from echocg_osc.taxonomy import zhang_mapping as zm
from echocg_osc.taxonomy.views import RESERVED_UNKNOWN, VIEW9


def test_mapping_covers_all_23_keys_without_loss():
    assert len(zm.ECHOVIEW_KEYS) == 23
    assert len(set(zm.ECHOVIEW_KEYS)) == 23
    assert set(zm.ECHOVIEW_TO_VIEW9) == set(zm.ECHOVIEW_KEYS)
    for key in zm.ECHOVIEW_KEYS:
        view = zm.ECHOVIEW_TO_VIEW9[key]
        assert view is None or view in VIEW9


def test_variants_merge_onto_parent_views():
    assert {zm.ECHOVIEW_TO_VIEW9[k] for k in ("plax_plax", "plax_far", "plax_laz", "plax_lac")} == {
        "plax"
    }
    assert {zm.ECHOVIEW_TO_VIEW9[k] for k in ("psax_az", "psax_avz")} == {"psax_aortic"}
    assert zm.ECHOVIEW_TO_VIEW9["psax_mv"] == "psax_mitral"
    assert zm.ECHOVIEW_TO_VIEW9["psax_pap"] == "psax_papillary"
    assert zm.ECHOVIEW_TO_VIEW9["psax_apex"] == "psax_apical"
    for parent in ("a2c", "a3c", "a4c"):
        keys = [k for k in zm.ECHOVIEW_KEYS if k == parent or k.startswith(parent + "_")]
        assert len(keys) == 3
        assert {zm.ECHOVIEW_TO_VIEW9[k] for k in keys} == {parent}
    assert zm.ECHOVIEW_TO_VIEW9["subcostal"] == "s4c"


def test_every_designated_view_is_reachable_and_unknowns_are_reserved():
    assert set(v for v in zm.ECHOVIEW_TO_VIEW9.values() if v) == set(VIEW9)
    assert {k for k, v in zm.ECHOVIEW_TO_VIEW9.items() if v is None} == set(RESERVED_UNKNOWN)
    assert sum(v is not None for v in zm.ECHOVIEW_TO_VIEW9.values()) == 19


def test_helpers():
    assert zm.view9_of("a4c_laocc") == "a4c"
    assert zm.view9_of("other") is None
    assert zm.is_nine_view("plax_far") and not zm.is_nine_view("rvinf")
    with pytest.raises(KeyError):
        zm.view9_of("not_a_view")
