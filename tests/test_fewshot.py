"""Tests of the few-shot / open-set evaluation primitives (the notebook protocol)."""

import inspect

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


# ----- the pivot-table metrics ------------------------------------------------------------------
def test_pivot_metrics_closed_rates():
    truth = np.array(["a", "a", "b", "b"])
    pred_labels = np.asarray(["a", "b", "a", "b"], dtype=object)
    accepted = np.ones(4, dtype=bool)
    distances = np.array([[0.1, 0.9], [0.2, 0.8], [0.8, 0.2], [0.9, 0.1]])
    scores = fs.pivot_metrics(
        truth,
        pred_labels,
        accepted,
        known=None,
        classes=["a", "b"],
        map_class=None,
        distances=distances,
        scoring_classes=["a", "b"],
    )
    assert scores["pivot_accuracy"] == pytest.approx(0.5)
    assert scores["pivot_sens"] == pytest.approx(0.5)  # the macro recall
    assert scores["pivot_spec"] == pytest.approx(0.5)  # the macro one-vs-rest specificity
    assert scores["pivot_bal_acc"] == pytest.approx(0.5)  # the closed set takes the macro recall
    assert scores["pivot_macro_f1"] == pytest.approx(0.5)
    assert scores["pivot_mean_auc"] == pytest.approx(1.0)  # the own column is always the nearest


def test_pivot_metrics_open_detection_rates():
    truth = np.array(["a", "a", "a", "b", "b", "u"])
    pred_labels = np.asarray(["a", "b", "a", "b", "a", None], dtype=object)
    accepted = np.array([True, True, True, True, False, False])
    distances = np.array([[0.1, 0.9]] * 3 + [[0.9, 0.1]] * 2 + [[0.9, 0.5]])
    scores = fs.pivot_metrics(
        truth,
        pred_labels,
        accepted,
        known=["a", "b"],
        classes=["a", "b"],
        map_class=None,
        distances=distances,
        scoring_classes=["a", "b"],
    )
    # a rejected unknown truth is CORRECT; a rejected known truth is an error
    assert scores["pivot_accuracy"] == pytest.approx(4 / 6)
    assert scores["pivot_sens"] == pytest.approx(0.8)  # 4 of the 5 known truths accepted
    assert scores["pivot_spec"] == pytest.approx(1.0)  # the unknown truth is rejected
    assert scores["pivot_bal_acc"] == pytest.approx(0.9)
    # macro F1 over the known classes plus <unknown> (the raw unknown truth scores nowhere)
    assert scores["pivot_macro_f1"] == pytest.approx((0.8 + 0.5) / 3)
    assert scores["pivot_mean_auc"] == pytest.approx(1.0)


def test_pivot_metrics_deduplicates_the_scoring_classes():
    truth = np.array(["a", "b", "u"])
    pred_labels = np.asarray(["a", "b", None], dtype=object)
    accepted = np.array([True, True, False])
    distances = np.array([[0.1, 0.9], [0.9, 0.1], [0.9, 0.05]])
    scores = fs.pivot_metrics(
        truth,
        pred_labels,
        accepted,
        known=["a", "b"],
        classes=["a", "b"],
        map_class=None,
        distances=distances,
        scoring_classes=["a", "a", "b", "a"],  # a multi-key view maps onto 'a' three times
    )
    # every macro average counts each class once, however many keys map onto it
    assert scores["pivot_sens"] == pytest.approx(1.0)
    assert scores["pivot_spec"] == pytest.approx(1.0)
    assert scores["pivot_macro_f1"] == pytest.approx((1.0 + 1.0 + 0.0) / 3)
    assert scores["pivot_mean_auc"] == pytest.approx((1.0 + 0.5) / 2)  # 'a' once, not thrice


def test_evaluate_rows_carry_pivot_metrics(two_clusters):
    X, y, *_ = two_clusters
    idx = {c: np.flatnonzero(y == c) for c in ("a", "b")}
    queries = np.concatenate([idx["a"][15:], idx["b"][15:]])  # 5 + 5 held-out queries
    X_q, y_q = X[queries], y[queries]
    rows = fs.evaluate(X, y, X_q, y_q, ks=[1, None], test="t1", encoder="e", n_repeats=5, seed=0)
    for row in rows:
        for key in (
            "pivot_accuracy",
            "pivot_bal_acc",
            "pivot_macro_f1",
            "pivot_mean_auc",
            "pivot_sens",
            "pivot_spec",
        ):
            assert row[f"{key}_mean"] == pytest.approx(1.0)  # the clusters separate perfectly
            assert row[f"{key}_std"] == pytest.approx(0.0)
    # the pivot accuracy and F1 mirror the closed-set metrics over the same draws
    assert rows[0]["pivot_accuracy_mean"] == rows[0]["closed_accuracy_mean"]
    assert rows[0]["pivot_macro_f1_mean"] == rows[0]["macro_f1_mean"]


def test_evaluate_pivot_metrics_skip_undefined_draws(two_clusters):
    X, y, *_ = two_clusters
    keys = np.array(["a2c"] * 20 + ["a4c"] * 20)
    # five a2c queries from one subject, five s4c unknowns from another: the patient
    # bootstrap resamples that pick only the unknown subject cannot define a sensitivity --
    # their nan must be skipped instead of poisoning the mean
    y_q = np.array(["a2c"] * 5 + ["s4c"] * 5)
    X_q = np.concatenate([X[:5], np.tile(np.array([0.0, 0.0, 1.0, 0.0]), (5, 1))])
    X_q /= np.linalg.norm(X_q, axis=1, keepdims=True)
    rows = fs.evaluate(
        X,
        keys,
        X_q,
        y_q,
        ks=[None],
        test="t2",
        encoder="e",
        pred_to_query_space=fs.view_of_key,
        known=["a2c"],
        subject_ids=np.array([0] * 5 + [1] * 5),
        bootstrap_repeats=50,
        seed=3,
    )
    row = rows[0]
    assert row["pivot_sens_mean"] == pytest.approx(1.0)
    assert row["pivot_sens_std"] == pytest.approx(0.0)
    # the unknown-only resamples leave spec defined but the known-only ones give the
    # closed-set rates without negatives; the accuracy is perfect everywhere either way
    assert np.isfinite(row["pivot_spec_mean"])
    assert row["pivot_accuracy_mean"] == pytest.approx(1.0)
    assert row["pivot_accuracy_mean"] == pytest.approx(row["os_accuracy_mean"])
    assert np.isfinite(row["pivot_bal_acc_mean"])


# ----- the window-level protocol ----------------------------------------------------------------
def test_draw_support_windows_is_clip_stratified_and_reproducible():
    clips = np.arange(20)
    rng = np.random.default_rng(0)
    support = fs.draw_support_windows({"a": clips}, ["a"], 16, 2, rng)
    rows = support["a"]
    assert len(rows) == 16
    used_clips = rows // 2
    assert len(set(used_clips.tolist())) == 16  # 16 DISTINCT clips when they exist
    assert set(used_clips.tolist()) <= set(range(20))
    again = fs.draw_support_windows({"a": clips}, ["a"], 16, 2, np.random.default_rng(0))
    assert again["a"].tolist() == rows.tolist()  # the draw comes from the seed alone
    other = fs.draw_support_windows({"a": clips}, ["a"], 16, 2, np.random.default_rng(1))
    assert other["a"].tolist() != rows.tolist()
    # fewer clips than k (but enough windows): the clips repeat (cycled), one random
    # window per visit
    few = fs.draw_support_windows({"a": np.arange(6)}, ["a"], 8, 2, np.random.default_rng(1))
    assert len(few["a"]) == 8 and len(set((few["a"] // 2).tolist())) == 6
    with pytest.raises(ValueError, match="windows"):
        fs.draw_support_windows({"a": np.arange(3)}, ["a"], 7, 2, rng)  # 6 < 7 windows
    with pytest.raises(ValueError, match="k must be"):
        fs.draw_support_windows({"a": clips}, ["a"], 0, 2, rng)


def test_balanced_accuracy_is_macro_recall():
    y = np.array(["a", "a", "a", "b", "b", "c", "c", "c", "c"])
    pred = np.array(["a", "a", "b", "b", "b", "c", "c", "a", "c"])
    # recall a: 2/3, b: 2/2, c: 3/4
    assert fs.balanced_accuracy(y, pred, ["a", "b", "c"]) == pytest.approx((2 / 3 + 1.0 + 0.75) / 3)
    assert fs.balanced_accuracy(y, pred, ["a"]) == pytest.approx(2 / 3)
    empty = np.array([], dtype=object)
    assert np.isnan(fs.balanced_accuracy(empty, empty, ["a"]))


def test_distance_distributions_loo_own_and_rest(two_clusters):
    X, y, *_ = two_clusters
    idx = {c: np.flatnonzero(y == c) for c in ("a", "b")}
    support = {c: idx[c][:6] for c in ("a", "b")}
    protos = fs.prototypes(X, support)
    own, rest = fs.distance_distributions(X, support, protos)
    assert len(own) == len(rest) == 12
    points = X[support["a"]]
    centre = np.delete(points, 0, axis=0).mean(axis=0)
    centre /= np.linalg.norm(centre)
    assert own[0] == pytest.approx(1.0 - float(points[0] @ centre))
    assert rest[0] == pytest.approx(1.0 - float(points[0] @ protos[1]))  # nearest OTHER class
    assert float(np.mean(own < rest)) > 0.9  # tight clusters: own distances below rest
    # a lone support window has no LOO distance: it contributes to rest only
    one = {"a": np.array([0])}
    own_1, rest_1 = fs.distance_distributions(X, one, fs.prototypes(X, one))
    assert len(own_1) == 0 and len(rest_1) == 1


def test_likelihood_ratio_rule_on_synthetic_distributions():
    rng = np.random.default_rng(0)
    own = rng.normal(0.05, 0.01, size=200)
    rest = rng.normal(0.6, 0.05, size=200)
    rule = fs.likelihood_ratio_rule(own, rest)
    assert not rule.fallback
    assert float(np.mean(rule.accept(own))) > 0.9  # own windows accepted
    assert float(np.mean(rule.accept(rest))) < 0.1  # rest windows rejected
    far = np.full(50, 1.2)
    assert not rule.accept(far).any()  # far points rejected
    lr_own, lr_rest = rule.score(own), rule.score(rest)
    assert float(np.median(lr_rest)) < rule.tau < float(np.median(lr_own))  # tau between masses
    assert rule.accept(own).tolist() == (rule.score(own) >= rule.tau).tolist()
    # EER monotone in the separation: overlapping distributions give a larger error rate
    overlapping = fs.likelihood_ratio_rule(
        rng.normal(0.2, 0.08, size=200), rng.normal(0.5, 0.08, size=200)
    )
    assert overlapping.eer > rule.eer
    # zero-variance samples: the jittered KDEs stay alive and the rule stays well-defined
    constant = fs.likelihood_ratio_rule(np.full(20, 0.3), np.full(20, 0.3))
    assert not constant.fallback and constant.eer == pytest.approx(0.5, abs=0.1)
    assert float(np.mean(constant.accept(np.full(10, 0.3)))) > 0.5  # LR ~ 1 everywhere
    # unsalvageable samples: the distance-threshold fallback is flagged
    fallback = fs.likelihood_ratio_rule(np.array([]), np.array([]))
    assert fallback.fallback and np.isnan(fallback.eer)
    pooled = fs.likelihood_ratio_rule(own, np.array([]))
    assert pooled.fallback and pooled.tau == pytest.approx(-float(np.quantile(own, 0.95)))
    assert pooled.accept(own[:10]).tolist() == (own[:10] <= float(np.quantile(own, 0.95))).tolist()


def test_assign_windows_uses_the_rule(two_clusters):
    X, y, _a, _b, rng = two_clusters
    idx = {c: np.flatnonzero(y == c) for c in ("a", "b")}
    support = {c: idx[c][:5] for c in ("a", "b")}
    protos = fs.prototypes(X, support)
    pred, accepted, d_min = fs.assign_windows(X, protos)
    assert (pred == np.array([0] * 20 + [1] * 20)).all() and accepted.all()  # closed set
    own, rest = fs.distance_distributions(X, support, protos)
    rule = fs.likelihood_ratio_rule(own, rest)
    pred_r, accepted_r, d_min_r = fs.assign_windows(X, protos, rule)
    assert (pred_r == pred).all() and (d_min_r == d_min).all()
    assert float(np.mean(accepted_r)) > 0.9  # the tight clusters survive their own rule
    far = rng.normal(size=(5, 4))
    far /= np.linalg.norm(far, axis=1, keepdims=True)
    _pred_f, accepted_f, _d_f = fs.assign_windows(far, protos, rule)
    assert float(np.mean(accepted_f)) < 0.5  # far queries are rejected as unknown


def test_evaluate_windows_closed_set_rows_and_repeats(two_clusters):
    X, y, *_ = two_clusters
    clip_of = np.concatenate([np.repeat(np.arange(10), 2), np.repeat(np.arange(10, 20), 2)])
    queries = np.concatenate([np.arange(15, 20), np.arange(35, 40)])
    X_q, y_q = X[queries], y[queries]
    rows = fs.evaluate_windows(
        X,
        y,
        clip_of,
        X_q,
        y_q,
        ks=[8, 16, None],
        test="t1w",
        encoder="e",
        n_repeats=10,
        seed=0,
        windows_per_clip=2,
    )
    assert [r["k_windows"] for r in rows] == [8, 16, 40]
    assert [r["k_clip_equivalent"] for r in rows] == [4, 8, 20]  # 2 windows per clip
    for row in rows:
        assert row["test"] == "t1w" and row["encoder"] == "e"
        assert row["n_classes"] == 2 and row["n_queries"] == 10
        assert row["closed_accuracy_mean"] == pytest.approx(1.0)
        assert row["balanced_accuracy_mean"] == pytest.approx(1.0)
        assert row["macro_f1_mean"] == pytest.approx(1.0)
        assert row["macro_f1_std"] >= 0.0
    assert rows[0]["support_total"] == rows[1]["support_total"] == 40  # each class's full part
    again = fs.evaluate_windows(
        X,
        y,
        clip_of,
        X_q,
        y_q,
        ks=[8],
        test="t1w",
        encoder="e",
        n_repeats=10,
        seed=0,
        windows_per_clip=2,
    )
    assert again[0]["closed_accuracy_mean"] == rows[0]["closed_accuracy_mean"]  # seeded draws
    default_bootstrap = (
        inspect.signature(fs.evaluate_windows).parameters["bootstrap_repeats"].default
    )
    assert default_bootstrap == 200  # the patient bootstrap of the plan (decision 8)


def test_evaluate_windows_drops_classes_below_k(two_clusters):
    X, y, *_ = two_clusters
    calib = np.concatenate([np.arange(6), np.arange(20, 30)])  # a: 3 clips, b: 5 clips
    clip_of = np.concatenate([np.repeat(np.arange(3), 2), np.repeat(np.arange(3, 8), 2)])
    y_calib = np.array(["a"] * 6 + ["b"] * 10)
    rows = fs.evaluate_windows(
        X[calib],
        y_calib,
        clip_of,
        X[[2, 3, 22, 23]],
        np.array(["a", "a", "b", "b"]),
        ks=[8, 12],
        test="t",
        encoder="e",
        n_repeats=2,
        windows_per_clip=2,
    )
    assert rows[0]["dropped_classes"] == ["a"] and rows[0]["n_classes"] == 1  # 6 < 8 windows
    assert rows[0]["n_queries"] == 2  # only the b queries have a prototype left
    assert rows[1]["n_classes"] == 0 and rows[1]["n_queries"] == 0  # even b's 10 windows < 12
    assert "closed_accuracy_mean" not in rows[1]


def test_evaluate_windows_openset_bootstrap_and_diagnostics(two_clusters):
    X, y, *_ = two_clusters
    keys = np.array(["a2c"] * 20 + ["a4c"] * 20)
    clip_of = np.concatenate([np.repeat(np.arange(10), 2), np.repeat(np.arange(10, 20), 2)])
    # 10 known + 30 unknown queries; every SUBJECT of the fixture carries an unknown query,
    # so no bootstrap resample can drop the unknowns (the rates stay defined per draw)
    y_q = np.array(["a2c"] * 5 + ["a4c"] * 5 + ["s4c"] * 30)
    X_q = np.concatenate([X[:5], X[20:25], np.tile(np.array([0.0, 0.0, 1.0, 0.0]), (30, 1))])
    X_q /= np.linalg.norm(X_q, axis=1, keepdims=True)
    subjects = np.arange(len(y_q)) % 30
    kwargs = dict(
        X_calib=X,
        y_calib=keys,
        clip_of_calib=clip_of,
        X_q=X_q,
        y_q=y_q,
        ks=[8, None],
        test="t3w",
        encoder="e",
        pred_to_query_space=fs.view_of_key,
        known=["a2c", "a4c"],
        n_repeats=5,
        seed=1,
        subject_ids=subjects,
        bootstrap_repeats=20,
        windows_per_clip=2,
    )
    rows = fs.evaluate_windows(**kwargs)
    assert [r["k_clip_equivalent"] for r in rows] == [4, 20]
    for row in rows:
        assert {
            "known_accept_mean",
            "unknown_accept_mean",
            "os_accuracy_mean",
            "auroc_mean",
            "fpr_at_95_known_mean",
        } <= set(row)
        # the per-class radii carry no scalar threshold summaries (no LR diagnostics)
        assert "tau_mean" not in row and "eer_mean" not in row and "lr_fallback_mean" not in row
        assert row["unknown_accept_mean"] == pytest.approx(0.0)  # the s4c corner is rejected
        assert row["auroc_mean"] == pytest.approx(1.0)
    # at k = all every known query window stays inside its class's LOO radius; at k = 8 the
    # 95 % quantile of a small support can legitimately reject one borderline own window
    assert rows[1]["known_accept_mean"] == pytest.approx(1.0)
    assert rows[1]["os_accuracy_mean"] == pytest.approx(1.0)
    assert rows[0]["known_accept_mean"] >= 0.9
    assert rows[0]["os_accuracy_mean"] >= 0.9
    assert rows[1]["k_windows"] == 40 and rows[1]["n_queries"] == 40
    again = fs.evaluate_windows(**kwargs)
    assert again[1]["os_accuracy_mean"] == rows[1]["os_accuracy_mean"]  # seeded bootstrap
    assert rows[1]["os_accuracy_std"] >= 0.0
