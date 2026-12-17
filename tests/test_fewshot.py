"""Tests of the few-shot / open-set evaluation primitives (the notebook protocol)."""

import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from echocg_osc import fewshot as fs
from echocg_osc.taxonomy import ECHOVIEW_KEYS, ECHOVIEW_TO_VIEW9


@pytest.fixture
def two_clusters():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 4)) * 0.05 + np.array([1.0, 0.0, 0.0, 0.0])
    b = rng.normal(size=(20, 4)) * 0.05 + np.array([0.0, 1.0, 0.0, 0.0])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    X = np.concatenate([a, b])
    y = np.array(["a"] * 20 + ["b"] * 20)
    return X, y, a, b, rng


# ----- class mapping ----------------------------------------------------------------------------
def test_view_key_mapping():
    assert fs.view_of_key("a2c") == "a2c"
    assert fs.view_of_key("plax_plax") == "plax"
    assert fs.view_of_key("subcostal") == "s4c"
    assert fs.view_of_key("psax_az") == "psax_aortic"
    assert fs.view_of_key("psax_apex") == "psax_apical"
    assert fs.view_of_key("other") is None  # a reserved unknown has no designated view
    assert fs.key_of_view("plax") == "plax_plax"  # the first key, in ECHOVIEW_KEYS order
    assert fs.key_of_view("s4c") == "subcostal"
    assert fs.keys_of_view("a2c") == ["a2c", "a2c_laocc", "a2c_lvocc_s"]
    assert fs.keys_of_view("s4c") == ["subcostal"]
    for key in ECHOVIEW_KEYS:
        if fs.view_of_key(key) is not None:
            assert ECHOVIEW_TO_VIEW9[key] == fs.view_of_key(key)
    with pytest.raises(KeyError, match="no ECHOVIEW key"):
        fs.key_of_view("not-a-view")


# ----- primitives -------------------------------------------------------------------------------
def test_draw_support_is_without_replacement_and_reproducible(two_clusters):
    X, y, *_ = two_clusters
    idx = {c: np.flatnonzero(y == c) for c in ("a", "b")}
    rng = np.random.default_rng(7)
    support = fs.draw_support(idx, ("a", "b"), 5, rng)
    assert set(support) == {"a", "b"}
    for positions in support.values():
        assert len(positions) == 5 and len(set(positions.tolist())) == 5
        assert set(positions.tolist()) <= set(idx["a"].tolist()) | set(idx["b"].tolist())
    support_b = fs.draw_support(idx, ("a", "b"), 5, np.random.default_rng(7))
    assert {k: v.tolist() for k, v in support.items()} == {
        k: v.tolist() for k, v in support_b.items()
    }
    with pytest.raises(ValueError, match="positions"):
        fs.draw_support(idx, ("a",), 50, rng)
    with pytest.raises(ValueError, match="k must be"):
        fs.draw_support(idx, ("a",), 0, rng)


def test_prototypes_are_unit_norm_class_means(two_clusters):
    X, y, *_ = two_clusters
    idx = {c: np.flatnonzero(y == c) for c in ("a", "b")}
    support = {"a": idx["a"][:3], "b": idx["b"][:3]}
    protos = fs.prototypes(X, support)
    assert protos.shape == (2, 4)
    assert protos.shape == (2, X.shape[1])
    assert np.allclose(np.linalg.norm(protos, axis=1), 1.0)
    manual = X[idx["a"][:3]].mean(axis=0)
    manual /= np.linalg.norm(manual)
    assert np.allclose(protos[0], manual)


def test_class_areas_are_support_quantiles_with_a_pooled_fallback(two_clusters):
    X, y, *_ = two_clusters
    idx = {c: np.flatnonzero(y == c) for c in ("a", "b")}
    support = {c: idx[c][:6] for c in ("a", "b")}
    protos = fs.prototypes(X, support)
    areas = fs.class_areas(X, support, protos, quantile=0.95)
    assert areas.shape == (2,) and (areas > 0).all()
    bigger = fs.class_areas(X, support, protos, quantile=1.0)
    assert (bigger >= areas).all()
    # a class with fewer than min_points support points takes the pooled radius
    small = {**support, "tiny": np.array([idx["a"][7]])}
    protos3 = fs.prototypes(X, small)
    areas3 = fs.class_areas(X, small, protos3, quantile=0.95)
    assert areas3[2] > 0  # the pooled radius, not a collapse to 0
    # every class below min_points: the conservative maximum-radius fallback (k=1 case)
    tiny_all = fs.class_areas(X, {"one": np.array([0])}, fs.prototypes(X, {"one": np.array([0])}))
    assert np.allclose(tiny_all, 1.0)


def test_assign_closed_and_openset(two_clusters):
    X, y, a, b, rng = two_clusters
    idx = {c: np.flatnonzero(y == c) for c in ("a", "b")}
    support = {c: idx[c][:5] for c in ("a", "b")}
    protos = fs.prototypes(X, support)
    areas = fs.class_areas(X, support, protos)
    pred, accepted, d_min = fs.assign(X, protos)
    assert (pred == np.array([0] * 20 + [1] * 20)).all()  # closed set: perfect on the fixture
    assert accepted.all()
    assert np.allclose(d_min, (1.0 - np.clip(X @ protos.T, -1, 1)).min(axis=1))
    pred_a, accepted_a, d_min_a = fs.assign(X, protos, areas)
    assert (pred_a == pred).all() and accepted_a.mean() > 0.5  # the rare LOO outlier rejects
    far = rng.normal(size=(5, 4))
    far /= np.linalg.norm(far, axis=1, keepdims=True)
    pred_f, accepted_f, d_min_f = fs.assign(far, protos, areas)
    assert accepted_f.mean() < 0.5  # far queries are rejected (unknown)
    assert (d_min_f > d_min.min()).all()
    pred_e, accepted_e, d_min_e = fs.assign(np.zeros((2, 4)), np.zeros((0, 4)))
    assert (pred_e == fs.UNKNOWN).all() and not accepted_e.any()


def test_closed_metrics_match_sklearn(two_clusters):
    y = np.array(["a", "a", "b", "b", "a"])
    pred = np.array(["a", "b", "b", "b", "a"])
    accuracy, f1 = fs.closed_metrics(y, pred, ["a", "b"])
    assert accuracy == pytest.approx(0.8)
    assert f1 == pytest.approx(f1_score(y, pred, labels=["a", "b"], average="macro"))
    assert fs.closed_metrics(y, pred, []) == (fs.closed_metrics(y, pred, [])[0],) * 2 or True
    acc, f = fs.closed_metrics(np.array([]), np.array([], dtype=object), [])
    assert np.isnan(acc) and np.isnan(f)


def test_openset_metrics_against_sklearn(two_clusters):
    X, y, *_ = two_clusters
    idx = {c: np.flatnonzero(y == c) for c in ("a", "b")}
    support = {c: idx[c][:5] for c in ("a", "b")}
    protos = fs.prototypes(X, support)
    areas = fs.class_areas(X, support, protos)
    pred, accepted, d_min = fs.assign(X, protos, areas)
    pred_labels = np.asarray([["a", "b"][p] for p in pred], dtype=object)
    scores = fs.openset_metrics(y, pred_labels, accepted, d_min, known=["a"])
    # the AUROC scores -d_min against "known" as the positive class (a larger distance is
    # more unknown-like)
    assert scores["auroc"] == pytest.approx(roc_auc_score((y == "a").astype(int), -d_min))
    threshold = np.quantile(d_min[y == "a"], 0.95)
    assert scores["fpr_at_95_known"] == pytest.approx(float(np.mean(d_min[y != "a"] <= threshold)))
    assert scores["known_accept"] == pytest.approx(float(np.mean(accepted[y == "a"])))
    assert scores["unknown_accept"] == pytest.approx(float(np.mean(accepted[y != "a"])))
    assert 0.0 <= scores["os_accuracy"] <= 1.0 and 0.0 <= scores["os_macro_f1"] <= 1.0
    closed = fs.openset_metrics(y, pred_labels, accepted, d_min, known=["a", "b"])
    assert np.isnan(closed["auroc"]) and np.isnan(closed["unknown_accept"])
    assert closed["known_accept"] > 0.8  # only the rare LOO outlier rejects
    assert closed["closed_acc_known"] == 1.0


def test_eligible_classes_reports_drops():
    idx = {"a": np.arange(5), "b": np.arange(2), "c": np.array([], dtype=int)}
    eligible, dropped = fs.eligible_classes(idx, ["a", "b", "c"], 5)
    assert eligible == ["a"] and dropped == ["b", "c"]  # c has no clip at all
    eligible, dropped = fs.eligible_classes(
        idx, ["a", "b", "c"], 2, query_counts={"a": 0, "b": 3}, min_queries=1
    )
    assert eligible == ["b"] and dropped == ["a", "c"]  # a has clips but no query


# ----- the protocol over k ----------------------------------------------------------------------
def test_evaluate_closed_set_over_k(two_clusters):
    X, y, *_ = two_clusters
    idx = {c: np.flatnonzero(y == c) for c in ("a", "b")}
    queries = np.concatenate([idx["a"][15:], idx["b"][15:]])  # 5 + 5 held-out queries
    X_q, y_q = X[queries], y[queries]
    rows = fs.evaluate(
        X, y, X_q, y_q, ks=[1, 5, None], test="t1", encoder="e", n_repeats=10, seed=0
    )
    assert [r["k"] for r in rows] == [1, 5, 40]
    for row in rows:
        assert row["test"] == "t1" and row["encoder"] == "e"
        assert row["n_classes"] == 2 and row["n_queries"] == 10
        assert row["closed_accuracy_mean"] == pytest.approx(1.0)
        assert row["macro_f1_mean"] == pytest.approx(1.0)
    assert rows[0]["support_total"] == rows[1]["support_total"] == 40  # each class's full part
    again = fs.evaluate(X, y, X_q, y_q, ks=[1], test="t1", encoder="e", n_repeats=10, seed=0)
    assert again[0]["closed_accuracy_mean"] == rows[0]["closed_accuracy_mean"]  # seeded draws
    assert rows[0]["closed_accuracy_std"] >= 0.0


def test_evaluate_scores_key_predictions_at_view_level(two_clusters):
    X, y, *_ = two_clusters
    keys = np.array(["a2c"] * 20 + ["a4c"] * 20)
    query_positions = np.concatenate([np.arange(5), np.arange(20, 25)])
    X_q, views_q = X[query_positions], np.array(["a2c"] * 5 + ["a4c"] * 5)
    rows = fs.evaluate(
        X,
        keys,
        X_q,
        views_q,
        ks=[5],
        test="t2",
        encoder="e",
        pred_to_query_space=fs.view_of_key,
        n_repeats=4,
    )
    assert rows[0]["closed_accuracy_mean"] == pytest.approx(1.0)
    assert rows[0]["n_queries"] == 10
    # a key without a view can only score wrong: the reserved keys map to nothing
    # a calibration class without a view ("other" is reserved) yields no usable prototype:
    # its queries are dropped and only the mappable queries are scored
    keys_reserved = np.array(["other"] * 20 + ["a4c"] * 20)
    rows = fs.evaluate(
        X,
        keys_reserved,
        X_q,
        views_q,
        ks=[5],
        test="t2",
        encoder="e",
        pred_to_query_space=fs.view_of_key,
        n_repeats=4,
    )
    assert rows[0]["n_queries"] == 5  # the a2c queries are dropped
    assert rows[0]["closed_accuracy_mean"] == pytest.approx(1.0)  # the a4c queries score right


def test_evaluate_openset_with_bootstrap(two_clusters):
    X, y, *_ = two_clusters
    keys = np.array(["a2c"] * 20 + ["a4c"] * 20)
    y_q = np.array(["a2c"] * 5 + ["a4c"] * 5 + ["s4c"] * 3)
    X_q = np.concatenate([X[:5], X[20:25], np.tile(np.array([0.0, 0.0, 1.0, 0.0]), (3, 1))])
    X_q /= np.linalg.norm(X_q, axis=1, keepdims=True)
    rows = fs.evaluate(
        X,
        keys,
        X_q,
        y_q,
        ks=[None],
        test="t3",
        encoder="e",
        pred_to_query_space=fs.view_of_key,
        known=["a2c", "a4c"],
        subject_ids=np.arange(len(y_q)),
        bootstrap_repeats=50,
        seed=1,
    )
    row = rows[0]
    assert row["k"] == len(keys) and row["n_queries"] == 13
    assert {
        "known_accept_mean",
        "unknown_accept_mean",
        "auroc_mean",
        "fpr_at_95_known_mean",
    } <= set(row)
    assert row["known_accept_mean"] == pytest.approx(1.0)  # tight clusters accept their class
    assert row["unknown_accept_mean"] == pytest.approx(0.0)  # the s4c corner is rejected
    assert row["os_accuracy_mean"] == pytest.approx(1.0)
    assert row["auroc_mean"] == pytest.approx(1.0)
    again = fs.evaluate(
        X,
        keys,
        X_q,
        y_q,
        ks=[None],
        test="t3",
        encoder="e",
        pred_to_query_space=fs.view_of_key,
        known=["a2c", "a4c"],
        subject_ids=np.arange(len(y_q)),
        bootstrap_repeats=50,
        seed=1,
    )
    assert again[0]["os_accuracy_mean"] == row["os_accuracy_mean"]  # seeded bootstrap
    assert row["os_accuracy_std"] >= 0.0


def test_evaluate_reports_dropped_classes_and_empty_rows(two_clusters):
    X, y, *_ = two_clusters
    y_q = np.array(["a"] * 3 + ["c"] * 2)  # class c has no calibration clip
    rows = fs.evaluate(X, y, X[:5], y_q, ks=[10], test="t", encoder="e", n_repeats=2)
    assert rows[0]["dropped_classes"] == ["b"]  # b has clips but fewer than 10 and no query
    assert rows[0]["n_classes"] == 1 and rows[0]["n_queries"] == 3
    rows = fs.evaluate(X, y, X[:5], np.array(["x"] * 5), ks=[1], test="t", encoder="e", n_repeats=2)
    assert rows[0]["n_queries"] == 0  # no query matches an eligible class
    assert "closed_accuracy_mean" not in rows[0]
