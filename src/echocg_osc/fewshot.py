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
:data:`echocg_osc.taxonomy.ECHOVIEW_TO_VIEW9`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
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
    resamples (each resample's metrics enter the ``*_mean`` / ``*_std``).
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
            eligible=eligible,
            mapped_eligible=mapped_eligible,
        ):
            pred, accepted, d_min = assign(X_q[positions], protos, areas)
            pred_labels = np.asarray(
                [None if p == UNKNOWN else map_class(eligible[p]) for p in pred], dtype=object
            )
            query_space = sorted({c for c in mapped_eligible if c is not None}, key=str)
            truth = y_q[positions]
            if known is None:
                accuracy, f1 = closed_metrics(truth, pred_labels, query_space)
                return {"closed_accuracy": accuracy, "macro_f1": f1}
            scores = openset_metrics(truth, pred_labels, accepted, d_min, list(known))
            accuracy, f1 = closed_metrics(truth, pred_labels, query_space)
            return {"closed_accuracy": accuracy, "macro_f1": f1, **scores}

        per_draw: list[dict[str, float]] = []
        if all_support:
            support = {c: calib_idx[c] for c in eligible}
            protos = prototypes(X_calib, support)
            areas = (
                class_areas(X_calib, support, protos, area_quantile) if known is not None else None
            )
            base = np.flatnonzero(scored)
            if subjects is not None and bootstrap_repeats > 0:
                unique = np.unique(subjects[base])
                for repeat in range(int(bootstrap_repeats)):
                    rng = np.random.default_rng(derive_seed(seed, "bootstrap", repeat))
                    pick = rng.choice(len(unique), size=len(unique), replace=True)
                    positions = np.concatenate(
                        [np.flatnonzero(subjects == unique[i]) for i in pick]
                    )
                    per_draw.append(metrics_of(positions, protos, areas))
            else:
                per_draw.append(metrics_of(base, protos, areas))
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
            row[f"{key}_mean"] = float(np.mean(values))
            row[f"{key}_std"] = float(np.std(values))
        rows.append(row)
    return rows
