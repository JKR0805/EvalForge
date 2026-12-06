import random

import pytest

from evalforge.schema import ScoredDoc

pytest.importorskip("ranx")
pytest.importorskip("pytrec_eval")

from evalforge.metrics import compute_metrics, compute_metrics_pytrec

METRICS = ["recall@10", "precision@10", "ndcg@10", "mrr", "map"]


def test_engines_agree() -> None:
    rng = random.Random(0)
    docs = [f"d{i}" for i in range(30)]
    qrels: dict[str, dict[str, int]] = {}
    run: dict[str, list[ScoredDoc]] = {}
    for q in range(50):
        qid = f"q{q}"
        qrels[qid] = {d: rng.choice([1, 2]) for d in rng.sample(docs, rng.randint(1, 6))}
        ranked = rng.sample(docs, rng.randint(5, 30))
        run[qid] = [ScoredDoc(doc_id=d, score=float(len(ranked) - i)) for i, d in enumerate(ranked)]
    a = compute_metrics(qrels, run, METRICS)
    b = compute_metrics_pytrec(qrels, run, METRICS)
    for qid in qrels:
        for m in METRICS:
            assert a[qid][m] == pytest.approx(b[qid][m], abs=1e-6), (qid, m)
