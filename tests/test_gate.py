import pytest
from helpers import make_record

from evalforge.errors import DirtyBaselineError
from evalforge.gate import evaluate_policy
from evalforge.schema import Policy, PolicyRule

Q = {f"q{i:02d}": 0.6 for i in range(20)}


def pol(**kw: object) -> Policy:
    return Policy(rules=[PolicyRule(metric="ndcg@10", **kw)], n_resamples=500)  # type: ignore[arg-type]


def test_uniform_drop_fails_both_modes() -> None:
    b = make_record(Q)
    c = make_record({q: v - 0.2 for q, v in Q.items()}, name="c")
    for mode in ("detect_regression", "non_inferiority"):
        ok, out = evaluate_policy(pol(mode=mode), b, c)
        assert not ok and "fell by 0.200" in out[0].reason
    ok, _ = evaluate_policy(pol(test="randomization"), b, c)
    assert not ok


def test_identical_passes_both_modes() -> None:
    b = make_record(Q)
    for mode in ("detect_regression", "non_inferiority"):
        ok, out = evaluate_policy(pol(mode=mode), b, b)
        assert ok and out[0].passed


def test_floor_and_dirty_and_empty_category() -> None:
    b = make_record(Q)
    ok, out = evaluate_policy(pol(floor=0.9), b, b)
    assert not ok and "floor" in out[0].reason
    ok, out = evaluate_policy(pol(category="table"), b, b)
    assert not ok and "no queries" in out[0].reason
    dirty = make_record(Q, dirty=True)
    with pytest.raises(DirtyBaselineError):
        evaluate_policy(pol(), dirty, b)
    assert evaluate_policy(pol(), dirty, b, allow_dirty_baseline=True)[0]
