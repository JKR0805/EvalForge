"""Independent reference implementation (numpy) vs ranx on seeded random runs.

Stands in for the pytrec_eval cross-check where that library cannot be installed.
"""

import math
import random

import pytest

from evalforge.metrics import compute_metrics
from evalforge.schema import ScoredDoc


def reference(rel: dict[str, int], ranked: list[str], m: str) -> float:
    base, _, cut = m.partition("@")
    k = int(cut) if cut else len(ranked)
    top = ranked[:k]
    n_rel = len(rel)
    if base == "recall":
        return sum(d in rel for d in top) / n_rel
    if base == "precision":
        return sum(d in rel for d in top) / k
    if base == "mrr":
        return next((1 / (i + 1) for i, d in enumerate(top) if d in rel), 0.0)
    if base == "map":
        hits, total = 0, 0.0
        for i, d in enumerate(top):
            if d in rel:
                hits += 1
                total += hits / (i + 1)
        return total / n_rel
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(top))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg


METRICS = ["recall@10", "precision@10", "ndcg@10", "mrr", "map", "mrr@5", "recall@3"]


def test_ranx_matches_reference() -> None:
    rng = random.Random(1)
    docs = [f"d{i}" for i in range(30)]
    qrels: dict[str, dict[str, int]] = {}
    ranked: dict[str, list[str]] = {}
    for q in range(50):
        qid = f"q{q}"
        qrels[qid] = {d: rng.choice([1, 2]) for d in rng.sample(docs, rng.randint(1, 6))}
        ranked[qid] = rng.sample(docs, rng.randint(1, 30))
    run = {
        q: [ScoredDoc(doc_id=d, score=float(len(r) - i)) for i, d in enumerate(r)]
        for q, r in ranked.items()
    }
    got = compute_metrics(qrels, run, METRICS)
    for q, rel in qrels.items():
        for m in METRICS:
            assert got[q][m] == pytest.approx(reference(rel, ranked[q], m), abs=1e-6), (q, m)
