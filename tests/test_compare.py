import numpy as np
import pytest
from helpers import make_record

from evalforge.compare import compare, interval
from evalforge.errors import DatasetMismatchError

Q = {f"q{i:02d}": 0.5 for i in range(20)}


def test_identical_runs() -> None:
    a = make_record(Q)
    mc = compare(a, a, ["ndcg@10"], 500).metrics[0]
    assert mc.mean_delta == 0 and (mc.ci_low, mc.ci_high) == (0, 0) and mc.p_value == 1.0


def test_uniform_gain() -> None:
    b = make_record(Q)
    c = make_record({q: v + 0.1 for q, v in Q.items()}, name="c")
    mc = compare(b, c, ["ndcg@10"], 500).metrics[0]
    assert mc.mean_delta == pytest.approx(0.1) and mc.ci_low > 0 and mc.p_value < 0.01


def test_mismatch_raises_and_seed_determinism() -> None:
    with pytest.raises(DatasetMismatchError):
        compare(make_record(Q), make_record(Q, dataset="other"), ["ndcg@10"])
    rng = np.random.default_rng(3)
    noisy = {q: float(rng.random()) for q in Q}
    b, c = make_record(noisy), make_record({q: v * 0.9 for q, v in noisy.items()}, name="c")
    assert compare(b, c, ["ndcg@10"], 800, seed=7) == compare(b, c, ["ndcg@10"], 800, seed=7)


def test_interval_helper_and_categories() -> None:
    lo, hi = interval(np.array([0.1, 0.2, 0.3, 0.4]), 0.05, 2000, 0)
    assert 0.1 <= lo < hi <= 0.4
    cats = {q: "a" if i < 10 else "b" for i, q in enumerate(Q)}
    b = make_record(Q, categories=cats)
    c = make_record({q: v - 0.1 for q, v in Q.items()}, categories=cats, name="c")
    out = compare(b, c, ["ndcg@10"], 200)
    assert {m.category for m in out.metrics} == {None, "a", "b"}
    assert len(out.worst_queries) == 10 and out.worst_queries[0]["delta"] < 0
