"""Few-shot and open-set evaluation of the L2 embeddings (numpy only, no training).

The protocol of the ``vae_l2_fewshot_openset`` notebook, as unit-tested library code so the
notebook only orchestrates: prototypes are the normalised class means of a support draw, an
open-set decision accepts a query when its nearest-prototype cosine distance is within the
class area (radius) and rejects it as *unknown* otherwise. The five tests of the plan share
these primitives:

1. MIMIC val few-shot (closed set, ECHOVIEW keys);
2. CAMEO few-shot scored with the calibration of test 1 (key predictions scored at view level);
3. CAMEO open-set with the four known views (calibration of test 1, key space);
4. CAMEO open-set with all nine views known (CAMEO calibration, view space);
5. CAMEO open-set with the four known views (CAMEO calibration, view space).

Class/truth mapping between the ECHOVIEW key space and the CAMEO view space lives here:
:func:`view_of_key`, :func:`key_of_view` and :func:`keys_of_view` over
:data:`echocg_osc.taxonomy.ECHOVIEW_TO_VIEW9`. The pivot tables of the
``l2_fewshot_openset_window`` notebook (``l2w_pivot_<test>``) aggregate :func:`pivot_metrics` --
the per-draw summary metrics (accuracy with rejected unknowns correct, detection rates,
balanced accuracy, macro F1 over the known + ``unknown`` classes, mean class-vs-rest AUC) --
over the same draws as :func:`evaluate`.

The window-level variant of the protocol (:func:`draw_support_windows`, :func:`balanced_accuracy`,
:func:`distance_distributions`, :class:`LRRule`, :func:`likelihood_ratio_rule`,
:func:`assign_windows`, :func:`evaluate_windows`) scores the per-window embeddings of the same
export -- every window of a query clip is an independent query and a support shot is a WINDOW,
drawn clip-stratified. Open sets keep the clip protocol's rule: acceptance is decided by the
per-class acceptance radii (:func:`class_areas`) of the window support, so the threshold is
individual for each class; the two-distribution likelihood ratio (:class:`LRRule`,
:func:`likelihood_ratio_rule`) stays available as an alternative rule. It is the
granularity/robustness analysis of the ``l2_fewshot_openset_window`` notebook, reported
alongside (never instead of) the clip protocol.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import f1_score, roc_auc_score

from echocg_osc.seeds import derive_seed
from echocg_osc.taxonomy import ECHOVIEW_KEYS, ECHOVIEW_TO_VIEW9

UNKNOWN = -1  # prototype index assign() writes when there is no prototype


def view_of_key(key: str) -> str | None:
    """The designated view of an ECHOVIEW key (``None`` for the reserved unknowns)."""
    try:
        return ECHOVIEW_TO_VIEW9[key]
    except KeyError as e:
        raise KeyError(f"unknown ECHOVIEW view key: {key!r}") from e


def key_of_view(view: str) -> str:
    """The FIRST ECHOVIEW key that maps to *view*, in :data:`ECHOVIEW_KEYS` order.

    The truth of a CAMEO clip in the key space of tests 2-3: a key-level prediction is scored
    at view level (``view_of_key(pred_key) == view``), so any key of the view would do -- the
    first is kept for determinism.
    """
    for key in ECHOVIEW_KEYS:
        if ECHOVIEW_TO_VIEW9[key] == view:
            return key
    raise KeyError(f"no ECHOVIEW key maps onto view {view!r}")


def keys_of_view(view: str) -> list[str]:
    """Every ECHOVIEW key that maps onto *view* (the known key set of test 3)."""
    return [key for key in ECHOVIEW_KEYS if ECHOVIEW_TO_VIEW9[key] == view]


# ----- protocol primitives ----------------------------------------------------------------------
def draw_support(
    idx_by_class: dict[Any, np.ndarray], classes: Sequence[Any], k: int, rng: np.random.Generator
) -> dict[Any, np.ndarray]:
    """Per class, *k* drawn calibration positions (without replacement).

    Every class in *classes* must hold at least *k* positions (the caller filters by
    eligibility); the draws come from *rng* alone, so the same seed reproduces the support.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    support: dict[Any, np.ndarray] = {}
    for c in classes:
        positions = np.asarray(idx_by_class[c])
        if len(positions) < k:
            raise ValueError(f"class {c!r} holds {len(positions)} < {k} positions")
        picked = rng.choice(len(positions), size=k, replace=False)
        support[c] = positions[np.sort(picked)]
    return support


def prototypes(X: np.ndarray, support: dict[Any, np.ndarray]) -> np.ndarray:
    """``[C, D]`` unit-norm class means over the support positions (rows follow ``support``)."""
    rows = [
        np.asarray(X[positions], dtype=np.float64).mean(axis=0) for positions in support.values()
    ]
    protos = np.stack(rows) if rows else np.zeros((0, X.shape[1]))
    norms = np.linalg.norm(protos, axis=1, keepdims=True)
    return protos / np.clip(norms, 1e-12, None)


def class_areas(
    X: np.ndarray,
    support: dict[Any, np.ndarray],
    protos: np.ndarray,
    quantile: float = 0.95,
    min_points: int = 3,
) -> np.ndarray:
    """``[C]`` acceptance radii: the *quantile* of the leave-one-out support distances.

    For a class with at least ``min_points`` support points, each point's cosine distance to
    the prototype of its class WITHOUT that point (true leave-one-out); the radius is the
    *quantile* of those distances. Classes with fewer points take the POOLED quantile over all
    classes' computed distances (one value), so a 1-2 clip class does not collapse to radius 0.
    """
    X = np.asarray(X, dtype=np.float64)
    per_class: list[np.ndarray | None] = []
    for positions in support.values():
        points = np.asarray(X[positions], dtype=np.float64)
        count = len(positions)
        if count < min_points:
            per_class.append(None)
            continue
        distances = np.empty(count)
        for i in range(count):
            rest = np.delete(points, i, axis=0)
            centre = rest.mean(axis=0)
            centre /= max(float(np.linalg.norm(centre)), 1e-12)
            distances[i] = 1.0 - float(points[i] @ centre)
        per_class.append(distances)
    computed = [d for d in per_class if d is not None]
    if not computed:
        # Edge case: all classes have < min_points support (e.g., k=1 with min_points=3).
        # Use a conservative default radius of 1.0 (maximum cosine distance).
        return np.ones(len(per_class))
    pooled = float(np.quantile(np.concatenate(computed), quantile))
    return np.asarray([pooled if d is None else float(np.quantile(d, quantile)) for d in per_class])


def assign(
    Xq: np.ndarray, protos: np.ndarray, areas: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest prototype of every query: ``(pred, accepted, d_min)``.

    ``pred`` indexes *protos* (``UNKNOWN`` when there is none); ``d_min`` is the smallest
    cosine distance; ``accepted`` is all-True for a closed set (``areas=None``) and elsewhere
    ``d_min <= areas[pred]`` -- the open-set rule of the plan.
    """
    Xq = np.asarray(Xq, dtype=np.float64)
    if len(protos) == 0:
        return (
            np.full(len(Xq), UNKNOWN, dtype=np.int64),
            np.zeros(len(Xq), dtype=bool),
            np.ones(len(Xq)),
        )
    distances = 1.0 - np.clip(Xq @ np.asarray(protos, dtype=np.float64).T, -1.0, 1.0)
    pred = distances.argmin(axis=1).astype(np.int64)
    d_min = distances[np.arange(len(Xq)), pred]
    if areas is None:
        accepted = np.ones(len(Xq), dtype=bool)
    else:
        accepted = d_min <= np.asarray(areas, dtype=np.float64)[pred]
    return pred, accepted, d_min


def closed_metrics(y: np.ndarray, pred: np.ndarray, classes: Sequence[Any]) -> tuple[float, float]:
    """``(accuracy, macro F1)`` of label-valued predictions against label-valued truths.

    *classes* is the scoring space's class list (the F1 averaging set); *pred* may already be
    mapped to that space by the caller (:func:`view_of_key` for the key-space calibrations).
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    if len(classes) == 0:
        return float("nan"), float("nan")
    accuracy = float(np.mean(pred == y))
    macro_f1 = float(f1_score(y, pred, labels=list(classes), average="macro"))
    return accuracy, macro_f1


def openset_metrics(
    y: np.ndarray,
    pred: np.ndarray,
    accepted: np.ndarray,
    d_min: np.ndarray,
    known: Sequence[Any],
) -> dict[str, float]:
    """The open-set metrics over queries whose truths are in *known* or not.

    - ``closed_acc_known``: nearest-prototype accuracy over the known truths, rejection
      ignored (the closed-set quality of the embedding on this query set);
    - ``known_accept``: fraction of known-truth queries accepted (1 - false rejects);
    - ``unknown_accept``: fraction of unknown-truth queries accepted (false accepts);
    - ``os_accuracy`` / ``os_macro_f1``: accuracy and macro F1 with ``unknown`` as a class
      (a rejected query predicts ``unknown``);
    - ``auroc``: separation of known from unknown truths by ``d_min`` (a larger distance is
      more unknown-like); ``nan`` without unknowns;
    - ``fpr_at_95_known``: the unknown-accept rate at the distance threshold that keeps 95 %
      of the known queries accepted; ``nan`` without unknowns.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    accepted = np.asarray(accepted, dtype=bool)
    d_min = np.asarray(d_min)
    known_set = set(known)
    is_known = np.asarray([item in known_set for item in y.tolist()], dtype=bool)
    metrics: dict[str, float] = {}
    metrics["closed_acc_known"] = (
        float(np.mean(pred[is_known] == y[is_known])) if is_known.any() else float("nan")
    )
    metrics["known_accept"] = float(np.mean(accepted[is_known])) if is_known.any() else float("nan")
    metrics["unknown_accept"] = (
        float(np.mean(accepted[~is_known])) if (~is_known).any() else float("nan")
    )

    # every metric below is computed over string labels: "unknown" is one class, a rejected
    # query predicts it, and an unmapped prediction (None) can only score wrong
    def _label(value: Any) -> str:
        return "<unknown>" if value is None else str(value)

    truth = np.asarray(
        [_label(t) if is_known[i] else "<unknown>" for i, t in enumerate(y.tolist())],
        dtype=object,
    )
    prediction = np.asarray(
        [_label(p) if accepted[i] else "<unknown>" for i, p in enumerate(pred.tolist())],
        dtype=object,
    )
    metrics["os_accuracy"] = float(np.mean(truth == prediction))
    space = sorted(set(truth.tolist()) | set(prediction.tolist()))
    metrics["os_macro_f1"] = float(f1_score(truth, prediction, labels=space, average="macro"))
    if is_known.any() and (~is_known).any():
        metrics["auroc"] = float(roc_auc_score(is_known.astype(np.int64), -d_min))
        threshold = float(np.quantile(d_min[is_known], 0.95))
        metrics["fpr_at_95_known"] = float(np.mean(d_min[~is_known] <= threshold))
    else:
        metrics["auroc"] = float("nan")
        metrics["fpr_at_95_known"] = float("nan")
    return metrics


def pivot_metrics(
    truth: np.ndarray,
    pred_labels: np.ndarray,
    accepted: np.ndarray,
    *,
    known: Sequence[Any] | None,
    classes: Sequence[Any],
    map_class: Callable[[Any], Any] | None,
    distances: np.ndarray,
    scoring_classes: Sequence[str],
) -> dict[str, float]:
    """The summary metrics of the pivot tables (``l2w_pivot_<test>`` in the
    ``l2_fewshot_openset_window`` notebook), per support draw or over the full query set.

    - ``pivot_accuracy``: accuracy with a REJECTED unknown-truth query counted as CORRECT
      (the true negative of the open-set regime); for a closed set the plain accuracy;
    - ``pivot_sens`` / ``pivot_spec``: for an open set with unknown truths present, the
      detection rates (sensitivity = known acceptance, specificity = unknown rejection);
      otherwise the macro one-vs-rest sensitivity / specificity of the predictions;
    - ``pivot_bal_acc``: their mean for the open set, the macro sensitivity otherwise;
    - ``pivot_macro_f1``: macro F1 over the scoring classes plus ``<unknown>`` for the open set;
    - ``pivot_mean_auc``: the mean class-vs-rest AUC of the negated smallest cosine distance
      to the prototypes mapping onto the class (``nan`` when no class can be ranked).

    *known* marks the open-set protocol (a rejected query predicts ``<unknown>``); the switch
    to the closed-set rates happens per call when no unknown truth is scored (the false-reject
    control). *classes* are the calibration classes in prototype order, *scoring_classes*
    their mapped strings (the F1 / detection-rate averaging set) and *distances* the
    ``[n, C]`` cosine distances of the scored queries to the prototypes.
    """
    truth_s = np.asarray([str(t) for t in np.asarray(truth).tolist()], dtype=object)
    prediction = np.asarray(
        ["<none>" if p is None else str(p) for p in np.asarray(pred_labels, dtype=object).tolist()],
        dtype=object,
    )
    accepted = np.asarray(accepted, dtype=bool)
    if known is not None:
        prediction = np.where(accepted, prediction, "<unknown>")
    # the scoring classes must be UNIQUE: a key-space calibration maps several keys onto one
    # view, and a duplicated class would count several times in every macro average
    known_classes = sorted({str(c) for c in scoring_classes})
    known_set = set(known_classes)
    is_known = np.asarray([t in known_set for t in truth_s.tolist()], dtype=bool)
    open_set = known is not None and bool((~is_known).any())
    if open_set:
        sens = float(np.mean(accepted[is_known])) if is_known.any() else float("nan")
        spec = float(np.mean(~accepted[~is_known])) if (~is_known).any() else float("nan")
        balanced = (sens + spec) / 2
        f1_labels = known_classes + ["<unknown>"]
    else:
        sens_list: list[float] = []
        spec_list: list[float] = []
        for c in known_classes:
            pos = truth_s == c
            if not pos.any():
                continue  # a known class without queries: nothing to score
            pred_c = prediction == c
            tp = int((pos & pred_c).sum())
            fp = int((~pos & pred_c).sum())
            fn = int(pos.sum() - tp)
            tn = int((~pos).sum() - fp)
            sens_list.append(tp / max(1, tp + fn))
            spec_list.append(tn / max(1, tn + fp))
        sens = float(np.mean(sens_list)) if sens_list else float("nan")
        spec = float(np.mean(spec_list)) if spec_list else float("nan")
        balanced = sens
        f1_labels = known_classes
    correct = ((truth_s == prediction) & is_known) | ((~is_known) & (prediction == "<unknown>"))
    view_of = {cl: (map_class(cl) if map_class is not None else cl) for cl in classes}
    aucs: list[float] = []
    for c in known_classes:
        pos = truth_s == c
        if not pos.any() or pos.all():
            continue  # a known class without queries, or nothing to rank it against
        own = [j for j, cl in enumerate(classes) if str(view_of[cl]) == c]
        if own:
            score = -np.asarray(distances, dtype=np.float64)[:, own].min(axis=1)
            aucs.append(float(roc_auc_score(pos.astype(np.int64), score)))
    return {
        "pivot_accuracy": float(np.mean(correct)),
        "pivot_bal_acc": balanced,
        "pivot_macro_f1": float(
            f1_score(truth_s, prediction, labels=f1_labels, average="macro", zero_division=0)
        ),
        "pivot_mean_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "pivot_sens": sens,
        "pivot_spec": spec,
    }


def eligible_classes(
    idx_by_class: dict[Any, np.ndarray],
    classes: Sequence[Any],
    k: int,
    query_counts: dict[Any, int] | None = None,
    min_queries: int = 0,
) -> tuple[list[Any], list[Any]]:
    """``(eligible, dropped)``: classes with at least *k* calibration clips.

    With *query_counts* (and ``min_queries``), a closed-set class additionally needs that many
    queries; dropped classes are returned so the caller can print them (``psax_apex`` in
    test 2 has no MIMIC calibration clip).
    """
    eligible: list[Any] = []
    dropped: list[Any] = []
    for c in classes:
        enough_clips = len(idx_by_class.get(c, np.array([]))) >= k
        enough_queries = query_counts is None or query_counts.get(c, 0) >= min_queries
        if enough_clips and enough_queries:
            eligible.append(c)
        else:
            dropped.append(c)
    return eligible, dropped


# ----- the protocol over k ----------------------------------------------------------------------
def evaluate(
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    X_q: np.ndarray,
    y_q: np.ndarray,
    *,
    ks: Sequence[int | None],
    test: str = "",
    encoder: str = "",
    pred_to_query_space: Callable[[Any], Any] | None = None,
    known: Sequence[Any] | None = None,
    n_repeats: int = 100,
    seed: int = 0,
    area_quantile: float = 0.95,
    subject_ids: Sequence[Any] | None = None,
    bootstrap_repeats: int = 2000,
) -> list[dict[str, Any]]:
    """Rows of the protocol over the requested *ks* (``None`` = the whole calibration part).

    The calibration labels live in one space (ECHOVIEW keys or views), the query truths in the
    same space or, for the key-space calibrations, in the view space: *pred_to_query_space*
    maps a predicted calibration class onto the query space (``view_of_key``; a key without a
    view maps to nothing and can only score wrong). ``known=None`` scores a closed set (a
    class must hold >= *k* calibration clips and at least one query); an open set (``known``
    given, in the query space) scores every query whose truth is unknown or an eligible known
    class, and computes the metrics of :func:`openset_metrics`.

    Supports are drawn ``n_repeats`` times per k from ``rng(seed, "support", shots, repeat)``.
    At ``k=None`` the whole calibration part is the support; with *subject_ids* (one per
    query) the queries are then bootstrapped patient-level over ``bootstrap_repeats``
    resamples (each resample's metrics enter the ``*_mean`` / ``*_std``). Every draw also
    carries the pivot-table metrics (:func:`pivot_metrics`); a metric that is undefined for a
    draw (``nan`` -- e.g. an open-set resample without unknown truths) is skipped in the
    aggregation instead of poisoning the ``*_mean`` / ``*_std``.
    """
    X_calib = np.asarray(X_calib, dtype=np.float64)
    X_q = np.asarray(X_q, dtype=np.float64)
    y_calib = np.asarray(y_calib)
    y_q = np.asarray(y_q)
    subjects = np.asarray(subject_ids) if subject_ids is not None else None
    map_class = pred_to_query_space or (lambda c: c)
    rows: list[dict[str, Any]] = []
    for k in ks:
        all_support = k is None
        # at k = all a class's whole calibration part IS its support: one clip suffices
        min_clips = 1 if all_support else int(k)
        calib_idx = {c: np.flatnonzero(y_calib == c) for c in np.unique(y_calib)}
        # a closed-set class needs >= 1 query: counted in the QUERY space through the mapping
        # (tests 2-3 count view queries against mapped keys)
        query_counts = {c: int(np.sum(y_q == map_class(c))) for c in np.unique(y_calib)}
        eligible, dropped = eligible_classes(
            calib_idx,
            sorted(calib_idx),
            min_clips,
            query_counts=None if known is not None else query_counts,
            min_queries=0 if known is not None else 1,
        )
        mapped_eligible = [map_class(c) for c in eligible]
        scored = np.ones(len(y_q), dtype=bool)
        if known is not None:
            is_known_q = np.isin(y_q, list(known))
            scored = ~is_known_q | np.isin(y_q, [c for c in mapped_eligible if c is not None])
        else:
            scored = np.isin(y_q, [c for c in mapped_eligible if c is not None])
        row: dict[str, Any] = {
            "test": test,
            "encoder": encoder,
            "k": k if k is not None else len(y_calib),
            "n_classes": len(eligible),
            "dropped_classes": dropped,
            "n_queries": int(np.sum(scored)),
            "support_total": int(sum(len(calib_idx[c]) for c in eligible)),
        }
        if not eligible or not scored.any():
            rows.append(row)
            continue

        def metrics_of(
            positions: np.ndarray,
            protos: np.ndarray,
            areas: np.ndarray | None,
            precomputed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
            eligible=eligible,
            mapped_eligible=mapped_eligible,
        ):
            if precomputed is not None:
                # k = all: the prototypes and the radii do not move between bootstrap
                # resamples, so the per-query work happens once, outside the loop
                pred_all, d_min_all, accepted_all, dist_all = precomputed
                pred = pred_all[positions]
                d_min = d_min_all[positions]
                accepted = accepted_all[positions]
                distances = dist_all[positions]
            else:
                pred, accepted, d_min = assign(X_q[positions], protos, areas)
                distances = 1.0 - np.clip(X_q[positions] @ protos.T, -1.0, 1.0)
            pred_labels = np.asarray(
                [None if p == UNKNOWN else map_class(eligible[p]) for p in pred], dtype=object
            )
            query_space = sorted({c for c in mapped_eligible if c is not None}, key=str)
            truth = y_q[positions]
            accuracy, f1 = closed_metrics(truth, pred_labels, query_space)
            result: dict[str, float] = {"closed_accuracy": accuracy, "macro_f1": f1}
            if known is not None:
                result.update(openset_metrics(truth, pred_labels, accepted, d_min, list(known)))
            result.update(
                pivot_metrics(
                    truth,
                    pred_labels,
                    accepted,
                    known=known,
                    classes=eligible,
                    map_class=map_class,
                    distances=distances,
                    scoring_classes=[str(c) for c in query_space],
                )
            )
            return result

        per_draw: list[dict[str, float]] = []
        if all_support:
            support = {c: calib_idx[c] for c in eligible}
            protos = prototypes(X_calib, support)
            areas = (
                class_areas(X_calib, support, protos, area_quantile) if known is not None else None
            )
            pred_all, _acc_all, d_min_all = assign(X_q, protos, None)
            accepted_all = (
                d_min_all <= areas[pred_all]
                if areas is not None
                else np.ones(len(d_min_all), dtype=bool)
            )
            dist_all = 1.0 - np.clip(X_q @ np.asarray(protos, dtype=np.float64).T, -1.0, 1.0)
            precomputed = (pred_all, d_min_all, accepted_all, dist_all)
            base = np.flatnonzero(scored)
            if subjects is not None and bootstrap_repeats > 0:
                unique = np.unique(subjects[base])
                for repeat in range(int(bootstrap_repeats)):
                    rng = np.random.default_rng(derive_seed(seed, "bootstrap", repeat))
                    pick = rng.choice(len(unique), size=len(unique), replace=True)
                    positions = np.concatenate(
                        [np.flatnonzero(subjects == unique[i]) for i in pick]
                    )
                    per_draw.append(metrics_of(positions, protos, areas, precomputed))
            else:
                per_draw.append(metrics_of(base, protos, areas, precomputed))
        else:
            for repeat in range(int(n_repeats)):
                rng = np.random.default_rng(derive_seed(seed, "support", min_clips, repeat))
                support = draw_support(calib_idx, eligible, min_clips, rng)
                protos = prototypes(X_calib, support)
                areas = (
                    class_areas(X_calib, support, protos, area_quantile)
                    if known is not None
                    else None
                )
                per_draw.append(metrics_of(np.flatnonzero(scored), protos, areas))
        for key in per_draw[0]:
            values = np.asarray([d[key] for d in per_draw], dtype=np.float64)
            finite = values[np.isfinite(values)]
            if len(finite):
                row[f"{key}_mean"] = float(np.mean(finite))
                row[f"{key}_std"] = float(np.std(finite))
            else:
                row[f"{key}_mean"] = float("nan")
                row[f"{key}_std"] = float("nan")
        rows.append(row)
    return rows


# ----- the window-level protocol ----------------------------------------------------------------
def draw_support_windows(
    idx_by_clip: dict[Any, np.ndarray],
    classes: Sequence[Any],
    k: int,
    windows_per_clip: int,
    rng: np.random.Generator,
) -> dict[Any, np.ndarray]:
    """Per class, *k* drawn WINDOW rows, clip-stratified.

    The class's clips cycle in a seeded order (``rng.permutation``), one random window per clip
    (``rng.integers(0, windows_per_clip)``), clips repeating only when the class holds fewer
    clips than *k* -- so ``k = windows_per_clip`` takes *k* DISTINCT clips whenever they exist.
    ``idx_by_clip[c]`` holds the clip rows of class *c*, where clip *r* occupies the
    ``windows_per_clip`` consecutive matrix rows
    ``[r * windows_per_clip, (r + 1) * windows_per_clip)`` -- the layout the window export
    writes (also after a whole-clip subsetting, which keeps the blocks contiguous). The returned
    positions are WINDOW rows into the same matrix. The draw comes from *rng* alone, so the same
    seed reproduces the support; a class with fewer than *k* windows raises.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if windows_per_clip < 1:
        raise ValueError(f"windows_per_clip must be >= 1, got {windows_per_clip}")
    support: dict[Any, np.ndarray] = {}
    for c in classes:
        clips = np.asarray(idx_by_clip[c])
        if len(clips) * windows_per_clip < k:
            raise ValueError(f"class {c!r} holds {len(clips) * windows_per_clip} < {k} windows")
        picked: list[int] = []
        order = rng.permutation(len(clips))
        while len(picked) < k:
            for j in order:
                if len(picked) >= k:
                    break
                offset = int(rng.integers(0, windows_per_clip))
                picked.append(int(clips[j]) * windows_per_clip + offset)
        support[c] = np.asarray(picked, dtype=np.int64)
    return support


def balanced_accuracy(y: np.ndarray, pred: np.ndarray, classes: Sequence[Any]) -> float:
    """Macro recall over *classes* (the mean of the per-class recall where the class has truths).

    Classes without truth samples are skipped (sklearn's convention); without any truth sample
    at all the result is ``nan``.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    recalls = [float(np.mean(pred[y == c] == c)) for c in classes if bool(np.any(y == c))]
    return float(np.mean(recalls)) if recalls else float("nan")


def distance_distributions(
    X: np.ndarray, support: dict[Any, np.ndarray], protos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(own_loo, rest)`` -- the calibration support distances the LR rule is fitted on.

    ``own_loo``: for every support window with at least one classmate, the cosine distance to
    its own-class prototype rebuilt WITHOUT that window (leave-one-out, the loop of
    :func:`class_areas` vectorised). ``rest``: for every support window, the distance to the
    NEAREST prototype of any OTHER class. A lone support window contributes to ``rest`` only
    (it has no LOO distance), so the two samples may differ in length.
    """
    X = np.asarray(X, dtype=np.float64)
    protos = np.asarray(protos, dtype=np.float64)
    own: list[np.ndarray] = []
    rest: list[np.ndarray] = []
    for ci, positions in enumerate(support.values()):
        points = np.asarray(X[positions], dtype=np.float64)
        others = np.asarray([j for j in range(len(protos)) if j != ci], dtype=np.int64)
        if len(others):
            rest_d = 1.0 - np.clip(points @ protos[others].T, -1.0, 1.0)
            rest.append(rest_d.min(axis=1))
        else:  # a single-class support has no rest: a constant keeps the KDE alive
            rest.append(np.ones(len(points)))
        if len(points) >= 2:
            centres = (points.sum(axis=0) - points) / (len(points) - 1)
            centres /= np.clip(np.linalg.norm(centres, axis=1, keepdims=True), 1e-12, None)
            own.append(1.0 - np.sum(points * centres, axis=1))
    own_all = np.concatenate(own) if own else np.empty(0)
    rest_all = np.concatenate(rest) if rest else np.empty(0)
    return own_all, rest_all


def _jitter(values: np.ndarray) -> np.ndarray:
    """*values* unchanged when they vary, else a deterministic 1e-6 ramp (a KDE-able spread)."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0 or float(np.ptp(values)) > 0.0:
        return values
    return values + 1e-6 * np.linspace(-0.5, 0.5, len(values))


def _equal_error_point(lr_own: np.ndarray, lr_rest: np.ndarray) -> tuple[float, float]:
    """``(tau, eer)``: the empirical equal-error point of the two LR samples.

    *tau* is the midpoint of the two adjacent observed LR values that bracket the crossing of
    the own-miss rate (``LR < tau``) and the rest-accept rate (``LR >= tau``); *eer* is their
    common value at *tau*.
    """
    values = np.unique(np.concatenate([lr_own, lr_rest]))
    if len(values) == 1:
        tau = float(values[0])
    else:
        own_miss = np.asarray([float(np.mean(lr_own < v)) for v in values])
        rest_accept = np.asarray([float(np.mean(lr_rest >= v)) for v in values])
        below = np.flatnonzero(own_miss - rest_accept < 0)
        if len(below) == 0:  # even the smallest value rejects more own than rest
            i = 0
        elif (own_miss - rest_accept)[-1] < 0:  # the samples overlap everywhere
            i = len(values) - 2
        else:
            i = int(below[-1])  # the last bracket with own_miss < rest_accept
        tau = float((values[i] + values[i + 1]) / 2.0)
    eer = float((np.mean(lr_own < tau) + np.mean(lr_rest >= tau)) / 2.0)
    return tau, eer


@dataclass(frozen=True)
class LRRule:
    """The two-distribution likelihood-ratio open-set rule on nearest-prototype distances.

    ``score(d)`` is ``p_own(d) / p_rest(d)`` (two 1-D Gaussian KDEs over the calibration
    support's own and rest distances) and a query is accepted iff ``score(d) >= tau`` with
    *tau* the equal-error point (:func:`likelihood_ratio_rule`). ``eer`` is the error rate at
    *tau*. In the degenerate fallback (``fallback=True``, the KDEs could not be built even
    after jittering) ``score(d)`` is ``-d`` and *tau* the NEGATED pooled 95 % quantile of the
    own distances -- i.e. a plain distance threshold on the same ``score >= tau`` contract;
    ``eer`` is then ``nan`` and the row must carry the flag.
    """

    kde_own: gaussian_kde | None
    kde_rest: gaussian_kde | None
    tau: float
    eer: float
    fallback: bool

    def score(self, d: np.ndarray) -> np.ndarray:
        if self.fallback or self.kde_own is None or self.kde_rest is None:
            return -np.asarray(d, dtype=np.float64)
        return _lr(self.kde_own, self.kde_rest, d)

    def accept(self, d: np.ndarray) -> np.ndarray:
        return np.asarray(self.score(d)) >= self.tau


def _lr(kde_own: gaussian_kde, kde_rest: gaussian_kde, d: np.ndarray) -> np.ndarray:
    """``p_own(d) / p_rest(d)``, capped at 1e30 (an astronomically separated LR stays finite
    so the mean/std aggregation over draws cannot overflow)."""
    d = np.asarray(d, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore"):
        ratio = kde_own(d) / np.clip(kde_rest(d), np.finfo(np.float64).tiny, None)
    return np.minimum(ratio, 1e30)


def likelihood_ratio_rule(own: np.ndarray, rest: np.ndarray) -> LRRule:
    """Fit the LR rule on the own / rest distance samples (the calibration support's).

    Zero-variance samples take a deterministic 1e-6 jitter first; when a KDE still cannot be
    built (empty samples, singular geometry) the rule falls back to the pooled 95 % quantile
    of the own distances as a plain threshold, with ``fallback=True`` so the caller can flag
    the row.
    """
    own = np.asarray(own, dtype=np.float64)
    rest = np.asarray(rest, dtype=np.float64)
    try:
        if len(own) == 0 or len(rest) == 0:
            raise ValueError("empty distance sample")
        kde_own = gaussian_kde(_jitter(own))
        kde_rest = gaussian_kde(_jitter(rest))
    except (np.linalg.LinAlgError, ValueError):
        threshold = float(np.quantile(own, 0.95)) if len(own) else 1.0
        return LRRule(None, None, -threshold, float("nan"), True)
    lr_own = _lr(kde_own, kde_rest, own)
    lr_rest = _lr(kde_own, kde_rest, rest)
    tau, eer = _equal_error_point(lr_own, lr_rest)
    return LRRule(kde_own, kde_rest, tau, eer, False)


def assign_windows(
    Xq: np.ndarray, protos: np.ndarray, rule: LRRule | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest prototype of every query window: ``(pred, accepted, d_min)`` -- as :func:`assign`.

    ``accepted`` is all-True for a closed set (``rule=None``) and elsewhere
    ``rule.accept(d_min)`` -- the likelihood-ratio rule of the plan.
    """
    pred, _accepted, d_min = assign(Xq, protos, None)
    if rule is None:
        accepted = np.ones(len(d_min), dtype=bool)
    else:
        accepted = rule.accept(d_min)
    return pred, accepted, d_min


def evaluate_windows(
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    clip_of_calib: np.ndarray,
    X_q: np.ndarray,
    y_q: np.ndarray,
    *,
    ks: Sequence[int | None],
    test: str = "",
    encoder: str = "",
    pred_to_query_space: Callable[[Any], Any] | None = None,
    known: Sequence[Any] | None = None,
    n_repeats: int = 100,
    seed: int = 0,
    subject_ids: Sequence[Any] | None = None,
    bootstrap_repeats: int = 200,
    windows_per_clip: int = 16,
) -> list[dict[str, Any]]:
    """Rows of the WINDOW-level protocol over the requested *ks* -- the mirror of :func:`evaluate`.

    ``X_calib`` / ``X_q`` hold one row per WINDOW (the ``[N * windows_per_clip, D]`` export),
    ``y_calib`` / ``y_q`` one label per window and ``clip_of_calib`` one clip row per window,
    where clip *r* occupies the ``windows_per_clip`` consecutive rows
    ``[r * windows_per_clip, (r + 1) * windows_per_clip)`` (the export layout, also after a
    whole-clip subsetting). Every window of a query clip is an independent query.

    Supports are drawn clip-stratified ``n_repeats`` times per k from
    ``rng(seed, "support-window", k, repeat)`` -- encoder-independent, so all encoder columns
    see identical draws. A class is eligible at k when it holds >= k calibration windows
    (and, closed set, at least one query). At ``k = None`` ("all") the whole calibration part
    is the support; with *subject_ids* (one per query WINDOW) the queries are then bootstrapped
    patient-level over ``bootstrap_repeats``     resamples, each resample taking all windows of the
    resampled subjects. Open sets decide acceptance with the per-class acceptance radii
    (:func:`class_areas`) of the draw's support -- the clip protocol's rule at window
    granularity: a query window is accepted iff its nearest-prototype distance stays within
    the radius of its predicted class (the threshold is individual for each class).
    """
    X_calib = np.asarray(X_calib, dtype=np.float64)
    X_q = np.asarray(X_q, dtype=np.float64)
    y_calib = np.asarray(y_calib)
    y_q = np.asarray(y_q)
    clip_rows = np.asarray(clip_of_calib)
    subjects = np.asarray(subject_ids) if subject_ids is not None else None
    map_class = pred_to_query_space or (lambda c: c)
    m = int(windows_per_clip)
    rows: list[dict[str, Any]] = []
    for k in ks:
        all_support = k is None
        # at k = all a class's whole calibration part IS its support: one window suffices
        min_windows = 1 if all_support else int(k)
        calib_classes = np.unique(y_calib)
        win_idx = {c: np.flatnonzero(y_calib == c) for c in calib_classes}
        clip_idx = {c: np.unique(clip_rows[win_idx[c]]) for c in calib_classes}
        # a closed-set class needs >= 1 query: counted in the QUERY space through the mapping
        # (tests 2-3 count view queries against mapped keys)
        query_counts = {c: int(np.sum(y_q == map_class(c))) for c in calib_classes}
        eligible, dropped = eligible_classes(
            win_idx,
            sorted(calib_classes),
            min_windows,
            query_counts=None if known is not None else query_counts,
            min_queries=0 if known is not None else 1,
        )
        mapped_eligible = [map_class(c) for c in eligible]
        scored = np.ones(len(y_q), dtype=bool)
        if known is not None:
            is_known_q = np.isin(y_q, list(known))
            scored = ~is_known_q | np.isin(y_q, [c for c in mapped_eligible if c is not None])
        else:
            scored = np.isin(y_q, [c for c in mapped_eligible if c is not None])
        row: dict[str, Any] = {
            "test": test,
            "encoder": encoder,
            "k_windows": k if k is not None else len(y_calib),
            "k_clip_equivalent": (int(k) // m) if k is not None else len(np.unique(clip_rows)),
            "n_classes": len(eligible),
            "dropped_classes": dropped,
            "n_queries": int(np.sum(scored)),
            "support_total": int(sum(len(win_idx[c]) for c in eligible)),
        }
        if not eligible or not scored.any():
            rows.append(row)
            continue

        def metrics_of(
            positions: np.ndarray,
            protos: np.ndarray,
            areas: np.ndarray | None,
            precomputed: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
            eligible=eligible,
            mapped_eligible=mapped_eligible,
        ):
            if precomputed is not None:
                # k = all: the prototypes and the radii do not move between bootstrap
                # resamples, so the per-query work happens once, outside the loop
                pred_all, d_min_all, accepted_all = precomputed
                pred = pred_all[positions]
                d_min = d_min_all[positions]
                accepted = accepted_all[positions]
            else:
                pred, accepted, d_min = assign(X_q[positions], protos, areas)
            pred_labels = np.asarray(
                [None if p == UNKNOWN else map_class(eligible[p]) for p in pred], dtype=object
            )
            query_space = sorted({c for c in mapped_eligible if c is not None}, key=str)
            truth = y_q[positions]
            accuracy, f1 = closed_metrics(truth, pred_labels, query_space)
            result: dict[str, float] = {
                "closed_accuracy": accuracy,
                "balanced_accuracy": balanced_accuracy(truth, pred_labels, query_space),
                "macro_f1": f1,
            }
            if known is not None:
                result.update(openset_metrics(truth, pred_labels, accepted, d_min, list(known)))
            return result

        per_draw: list[dict[str, float]] = []
        if all_support:
            support = {c: win_idx[c] for c in eligible}
            protos = prototypes(X_calib, support)
            areas = class_areas(X_calib, support, protos) if known is not None else None
            pred_all, _acc, d_min_all = assign(X_q, protos, None)
            accepted_all = (
                d_min_all <= areas[pred_all]
                if areas is not None
                else np.ones(len(d_min_all), dtype=bool)
            )
            base = np.flatnonzero(scored)
            if subjects is not None and bootstrap_repeats > 0:
                unique = np.unique(subjects[base])
                for repeat in range(int(bootstrap_repeats)):
                    rng = np.random.default_rng(derive_seed(seed, "bootstrap-window", repeat))
                    pick = rng.choice(len(unique), size=len(unique), replace=True)
                    positions = np.concatenate(
                        [np.flatnonzero(subjects == unique[i]) for i in pick]
                    )
                    per_draw.append(
                        metrics_of(positions, protos, areas, (pred_all, d_min_all, accepted_all))
                    )
            else:
                per_draw.append(
                    metrics_of(base, protos, areas, (pred_all, d_min_all, accepted_all))
                )
        else:
            for repeat in range(int(n_repeats)):
                rng = np.random.default_rng(
                    derive_seed(seed, "support-window", min_windows, repeat)
                )
                support = draw_support_windows(clip_idx, eligible, min_windows, m, rng)
                protos = prototypes(X_calib, support)
                areas = class_areas(X_calib, support, protos) if known is not None else None
                per_draw.append(metrics_of(np.flatnonzero(scored), protos, areas))
        for key in per_draw[0]:
            values = np.asarray([d[key] for d in per_draw], dtype=np.float64)
            row[f"{key}_mean"] = float(np.mean(values))
            row[f"{key}_std"] = float(np.std(values))
        rows.append(row)
    return rows
