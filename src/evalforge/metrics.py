"""Metric computation over ranx (primary) with a pytrec_eval cross-check."""

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from evalforge.errors import ConfigError
from evalforge.schema import Query, ScoredDoc

METRIC_ENGINE = "ranx"
_NAME = re.compile(r"^(recall|precision|ndcg|mrr|map)(@\d+)?$")


def validate_metric_names(metrics: Sequence[str]) -> None:
    for m in metrics:
        mt = _NAME.match(m)
        if not mt or (mt.group(1) in ("recall", "precision", "ndcg") and not mt.group(2)):
            raise ConfigError(f"unsupported metric name: {m!r}")


def _scorable(
    qrels: dict[str, dict[str, int]], run: dict[str, list[ScoredDoc]]
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, float]]]:
    q = {qid: docs for qid, docs in qrels.items() if any(g > 0 for g in docs.values())}
    # Strictly decreasing synthetic scores preserve the given order and avoid engine tie rules.
    r = {
        qid: {sd.doc_id: float(len(run[qid]) - i) for i, sd in enumerate(run[qid])}
        for qid in q
        if run.get(qid)
    }
    return q, r


def compute_metrics(
    qrels: dict[str, dict[str, int]], run: dict[str, list[ScoredDoc]], metrics: list[str]
) -> dict[str, dict[str, float]]:
    from ranx import Qrels, Run, evaluate

    validate_metric_names(metrics)
    q, r = _scorable(qrels, run)
    out: dict[str, dict[str, float]] = {qid: {m: 0.0 for m in metrics} for qid in q}
    if not r:
        return out
    sub_q = {qid: q[qid] for qid in r}
    qr, rn = Qrels(sub_q), Run(r)
    for m in metrics:
        scores = evaluate(qr, rn, m, return_mean=False)
        ids = list(qr.get_query_ids()) if hasattr(qr, "get_query_ids") else sorted(sub_q)
        for qid, v in zip(ids, np.asarray(scores).tolist(), strict=True):
            out[qid][m] = float(v)
    return out


_TREC = {"recall": "recall", "precision": "P", "ndcg": "ndcg_cut"}


def compute_metrics_pytrec(
    qrels: dict[str, dict[str, int]], run: dict[str, list[ScoredDoc]], metrics: list[str]
) -> dict[str, dict[str, float]]:
    import pytrec_eval

    validate_metric_names(metrics)
    q, r = _scorable(qrels, run)
    out: dict[str, dict[str, float]] = {qid: {m: 0.0 for m in metrics} for qid in q}
    if not r:
        return out
    names: dict[str, str] = {}
    for m in metrics:
        base, _, cut = m.partition("@")
        if base in _TREC:
            names[m] = f"{_TREC[base]}.{cut}"
        elif base == "mrr" and not cut:
            names[m] = "recip_rank"
        elif base == "map" and not cut:
            names[m] = "map"
        else:
            raise ConfigError(f"pytrec cross-check does not support {m!r}")
    judged = {qid: {d: int(g) for d, g in docs.items()} for qid, docs in q.items() if qid in r}
    ev: Any = pytrec_eval.RelevanceEvaluator(judged, set(names.values()))
    for qid, vals in ev.evaluate(r).items():
        for m, n in names.items():
            out[qid][m] = float(vals[n.replace(".", "_")])
    return out


def aggregate(
    per_query: dict[str, dict[str, float]], queries: dict[str, Query]
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    if not per_query:
        return {}, {}
    metric_names = sorted(next(iter(per_query.values())))
    overall = {m: float(np.mean([v[m] for v in per_query.values()])) for m in metric_names}
    cats: dict[str, dict[str, float]] = {}
    for cat in sorted({queries[q].category for q in per_query}):
        members = [v for q, v in sorted(per_query.items()) if queries[q].category == cat]
        cats[cat] = {m: float(np.mean([v[m] for v in members])) for m in metric_names}
    return overall, cats
