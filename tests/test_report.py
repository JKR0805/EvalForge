from helpers import make_record

from evalforge.compare import compare
from evalforge.gate import evaluate_policy
from evalforge.report import render_markdown, write_csv, write_json
from evalforge.schema import Policy, PolicyRule

Q = {f"q{i:02d}": 0.6 for i in range(10)}


def test_markdown_contents(tmp_path) -> None:  # type: ignore[no-untyped-def]
    b = make_record(Q, k=10)
    c = make_record({q: v - 0.2 for q, v in Q.items()}, k=20, name="c")
    pol = Policy(rules=[PolicyRule(metric="ndcg@10")], n_resamples=200)
    _, outcomes = evaluate_policy(pol, b, c)
    cmp = compare(b, c, ["ndcg@10"], 200)
    md = render_markdown(b, c, cmp, outcomes)
    assert "FAIL" in md and "ndcg@10" in md and "`k`" in md and "Worst regressed" in md
    _, out2 = evaluate_policy(pol, b, b)
    assert "PASS" in render_markdown(b, b, compare(b, b, ["ndcg@10"], 200), out2)
    write_json(cmp, tmp_path / "c.json")
    write_csv(cmp, tmp_path / "c.csv")
    assert (tmp_path / "c.csv").read_text().startswith("metric,category")
