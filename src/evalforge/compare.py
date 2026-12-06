"""Paired comparison: bootstrap interval and sign-flip randomization test."""

from typing import Any

import numpy as np

from evalforge.errors import ConfigError, DatasetMismatchError
from evalforge.schema import Comparison, MetricComparison, QueryResult, RunRecord

MIN_CATEGORY_N = 5
_CHUNK = 1000


def interval(
    deltas: np.ndarray[Any, Any], alpha: float = 0.05, n_resamples: int = 10000, seed: int = 0
) -> tuple[float, float]:
    d = np.asarray(deltas, dtype=float)
    if d.size == 0 or not np.any(d):
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means: list[np.ndarray[Any, Any]] = []
    remaining = n_resamples
    while remaining > 0:
        m = min(_CHUNK, remaining)
        idx = rng.integers(0, d.size, size=(m, d.size))
        means.append(d[idx].mean(axis=1))
        remaining -= m
    allm = np.concatenate(means)
    lo, hi = np.percentile(allm, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def randomization_p(deltas: np.ndarray[Any, Any], n_resamples: int = 10000, seed: int = 0) -> float:
    d = np.asarray(deltas, dtype=float)
    if d.size == 0 or not np.any(d):
        return 1.0
    rng = np.random.default_rng(seed)
    observed = abs(float(d.mean()))
    count, remaining = 0, n_resamples
    while remaining > 0:
        m = min(_CHUNK, remaining)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(m, d.size))
        count += int(np.sum(np.abs((signs * d).mean(axis=1)) >= observed - 1e-12))
        remaining -= m
    return (count + 1) / (n_resamples + 1)


def _aligned(
    base: RunRecord, cand: RunRecord, category: str | None
) -> tuple[list[str], dict[str, QueryResult], dict[str, QueryResult]]:
    b = {q.query_id: q for q in base.per_query}
    c = {q.query_id: q for q in cand.per_query}
    ids = sorted(set(b) & set(c))
    if category is not None:
        ids = [i for i in ids if b[i].category == category]
    return ids, b, c


def compare_metric(
    base: RunRecord,
    cand: RunRecord,
    metric: str,
    category: str | None = None,
    alpha: float = 0.05,
    n_resamples: int = 10000,
    seed: int = 0,
) -> MetricComparison:
    ids, b, c = _aligned(base, cand, category)
    if ids and (metric not in b[ids[0]].metrics or metric not in c[ids[0]].metrics):
        raise ConfigError(f"metric {metric!r} missing from one of the runs")
    bv = np.array([b[i].metrics[metric] for i in ids], dtype=float)
    cv = np.array([c[i].metrics[metric] for i in ids], dtype=float)
    d = cv - bv
    lo, hi = interval(d, alpha, n_resamples, seed)
    return MetricComparison(
        metric=metric,
        category=category,
        n=len(ids),
        mean_baseline=float(bv.mean()) if ids else 0.0,
        mean_candidate=float(cv.mean()) if ids else 0.0,
        mean_delta=float(d.mean()) if ids else 0.0,
        ci_low=lo,
        ci_high=hi,
        p_value=randomization_p(d, n_resamples, seed),
    )


def compare(
    baseline: RunRecord,
    candidate: RunRecord,
    metrics: list[str],
    n_resamples: int = 10000,
    seed: int = 0,
    categories: bool = True,
) -> Comparison:
    if baseline.dataset_hashes.combined != candidate.dataset_hashes.combined:
        raise DatasetMismatchError("runs were made on different datasets")
    out: list[MetricComparison] = []
    cats = sorted({q.category for q in baseline.per_query})
    for m in metrics:
        out.append(compare_metric(baseline, candidate, m, None, 0.05, n_resamples, seed))
        if categories:
            for cat in cats:
                mc = compare_metric(baseline, candidate, m, cat, 0.05, n_resamples, seed)
                if mc.n >= MIN_CATEGORY_N:
                    out.append(mc)
    ids, b, c = _aligned(baseline, candidate, None)
    first = metrics[0]
    rows = sorted(
        ((c[i].metrics[first] - b[i].metrics[first], i) for i in ids), key=lambda t: (t[0], t[1])
    )
    worst = [
        {
            "query_id": i,
            "delta": delta,
            "baseline_top5": [s.doc_id for s in b[i].ranking[:5]],
            "candidate_top5": [s.doc_id for s in c[i].ranking[:5]],
        }
        for delta, i in rows[:10]
        if delta < 0
    ]
    return Comparison(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        metrics=out,
        worst_queries=worst,
    )
