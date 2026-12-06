from pathlib import Path

import yaml

from evalforge.compare import compare_metric
from evalforge.errors import DatasetMismatchError, DirtyBaselineError
from evalforge.schema import MetricComparison, Policy, PolicyRule, RuleOutcome, RunRecord


def load_policy(path: Path) -> Policy:
    return Policy.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _judge(rule: PolicyRule, mc: MetricComparison) -> tuple[bool, str]:
    conf = f"{round((1 - rule.alpha) * 100)}% CI {mc.ci_low:.3f} to {mc.ci_high:.3f}"
    verb = "fell" if mc.mean_delta < 0 else "rose"
    head = f"{rule.metric} {verb} by {abs(mc.mean_delta):.3f} ({conf}, n={mc.n})"
    if mc.n == 0:
        return False, f"{rule.metric}: no queries to compare in scope"
    failures: list[str] = []
    if rule.mode == "detect_regression":
        if rule.test == "bootstrap" and mc.ci_high < -rule.margin:
            failures.append(f"upper bound {mc.ci_high:.3f} is below -{rule.margin:.3f}")
        if (
            rule.test == "randomization"
            and mc.p_value < rule.alpha
            and mc.mean_delta < -rule.margin
        ):
            failures.append(
                f"p={mc.p_value:.4f} < {rule.alpha} with delta below -{rule.margin:.3f}"
            )
    elif mc.ci_low < -rule.margin:
        failures.append(f"lower bound {mc.ci_low:.3f} is below -{rule.margin:.3f}")
    if rule.floor is not None and mc.mean_candidate < rule.floor:
        failures.append(f"candidate mean {mc.mean_candidate:.3f} is below floor {rule.floor:.3f}")
    if failures:
        return False, f"{head}; " + "; ".join(failures)
    return True, f"{head}; within policy"


def evaluate_policy(
    policy: Policy,
    baseline: RunRecord,
    candidate: RunRecord,
    allow_dirty_baseline: bool = False,
) -> tuple[bool, list[RuleOutcome]]:
    if baseline.code.dirty and not allow_dirty_baseline:
        raise DirtyBaselineError("baseline was produced from a dirty working tree")
    if baseline.dataset_hashes.combined != candidate.dataset_hashes.combined:
        raise DatasetMismatchError("runs were made on different datasets")
    outcomes: list[RuleOutcome] = []
    for rule in policy.rules:
        mc = compare_metric(
            baseline,
            candidate,
            rule.metric,
            rule.category,
            rule.alpha,
            policy.n_resamples,
            policy.seed,
        )
        ok, reason = _judge(rule, mc)
        outcomes.append(RuleOutcome(rule=rule, passed=ok, reason=reason, comparison=mc))
    return all(o.passed for o in outcomes), outcomes
