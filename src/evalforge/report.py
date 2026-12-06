import csv
import json
from pathlib import Path
from typing import Any

from evalforge.schema import Comparison, RuleOutcome, RunRecord


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def config_differences(baseline: RunRecord, candidate: RunRecord) -> list[tuple[str, Any, Any]]:
    a = _flatten(baseline.config.model_dump(mode="json"))
    b = _flatten(candidate.config.model_dump(mode="json"))
    return [(k, a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def render_markdown(
    baseline: RunRecord,
    candidate: RunRecord,
    comparison: Comparison,
    outcomes: list[RuleOutcome] | None = None,
) -> str:
    outcomes = outcomes or []
    passed = all(o.passed for o in outcomes)
    lines = [f"# Evaluation report: {baseline.run_id[:12]} vs {candidate.run_id[:12]}", ""]
    lines += ["## Verdict", ""]
    if outcomes:
        lines.append(f"**{'PASS' if passed else 'FAIL'}**")
        lines.append("")
        for o in outcomes:
            lines.append(f"- {'PASS' if o.passed else 'FAIL'} `{o.rule.metric}`: {o.reason}")
    else:
        lines.append("No policy evaluated (comparison only).")
    lines += ["", "## Configuration differences", ""]
    diffs = config_differences(baseline, candidate)
    if diffs:
        lines += ["| key | baseline | candidate |", "|---|---|---|"]
        lines += [f"| `{k}` | `{a}` | `{b}` |" for k, a, b in diffs]
    else:
        lines.append("None.")
    head = "| metric | n | baseline | candidate | delta | 95% CI | p |"
    sep = "|---|---|---|---|---|---|---|"

    def row(m: Any) -> str:
        return (
            f"| {m.metric} | {m.n} | {m.mean_baseline:.4f} | {m.mean_candidate:.4f} | "
            f"{m.mean_delta:+.4f} | [{m.ci_low:+.4f}, {m.ci_high:+.4f}] | {m.p_value:.4f} |"
        )

    overall = [m for m in comparison.metrics if m.category is None]
    bycat = [m for m in comparison.metrics if m.category is not None]
    lines += ["", "## Aggregate", "", head, sep, *[row(m) for m in overall]]
    lines += ["", "## By category", ""]
    if bycat:
        lines += ["| category " + head, "|---" + sep]
        lines += [f"| {m.category} " + row(m) for m in bycat]
    else:
        lines.append("No category has enough queries.")
    lines += ["", "## Worst regressed queries", ""]
    if comparison.worst_queries:
        lines += ["| query | delta | baseline top-5 | candidate top-5 |", "|---|---|---|---|"]
        for w in comparison.worst_queries:
            lines.append(
                f"| {w['query_id']} | {w['delta']:+.4f} | {', '.join(w['baseline_top5'])} | "
                f"{', '.join(w['candidate_top5'])} |"
            )
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_json(comparison: Comparison, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(comparison.model_dump(mode="json"), indent=2) + "\n")


def write_csv(comparison: Comparison, path: Path) -> None:
    fields = [
        "metric",
        "category",
        "n",
        "mean_baseline",
        "mean_candidate",
        "mean_delta",
        "ci_low",
        "ci_high",
        "p_value",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for m in comparison.metrics:
            w.writerow(m.model_dump(mode="json"))
