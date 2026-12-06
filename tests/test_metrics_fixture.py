import math

import pytest
from conftest import RANKINGS, as_run

from evalforge.errors import ConfigError
from evalforge.metrics import aggregate, compute_metrics, validate_metric_names
from evalforge.schema import Dataset

METRICS = ["recall@3", "recall@1", "precision@3", "mrr", "ndcg@3", "map"]
EXPECTED = {
    "recall@3": (1.0, 1.0, 0.0, 0.66667),
    "recall@1": (0.0, 1.0, 0.0, 0.33333),
    "precision@3": (0.66667, 0.33333, 0.0, 0.33333),
    "mrr": (0.5, 1.0, 0.0, 0.5),
    "ndcg@3": (0.66967, 1.0, 0.0, 0.55656),
    "map": (0.58333, 1.0, 0.0, 0.52778),
}


def test_section6_table(tiny: Dataset) -> None:
    res = compute_metrics(tiny.qrels, as_run(RANKINGS), METRICS)
    agg, by_cat = aggregate(res, tiny.queries)
    for m, (q1, q2, q3, mean) in EXPECTED.items():
        assert math.isclose(res["q1"][m], q1, abs_tol=1e-4), m
        assert math.isclose(res["q2"][m], q2, abs_tol=1e-4), m
        assert math.isclose(res["q3"][m], q3, abs_tol=1e-4), m
        assert math.isclose(agg[m], mean, abs_tol=1e-4), m
        assert math.isclose(by_cat["lookup"][m], mean, abs_tol=1e-4)


def test_empty_ranking_zeros_and_unjudged_absent(tiny: Dataset) -> None:
    run = as_run({"q1": ["d1"], "q2": []})
    res = compute_metrics(tiny.qrels, run, METRICS)
    assert all(v == 0.0 for v in res["q2"].values())
    assert all(v == 0.0 for v in res["q3"].values())  # no ranking supplied at all
    qrels = {"q1": tiny.qrels["q1"]}
    assert set(compute_metrics(qrels, as_run(RANKINGS), METRICS)) == {"q1"}


def test_metric_names() -> None:
    validate_metric_names(["recall@10", "mrr", "mrr@5", "map", "map@3", "ndcg@10"])
    for bad in ["recall", "ndcg", "f1@3", "recall@x"]:
        with pytest.raises(ConfigError):
            validate_metric_names([bad])
