# EvalForge

Retrieval evaluation with immutable run records, paired statistics (bootstrap interval and
sign-flip randomization) and a CI gate. See PLAN.md, IMPLEMENTATION_PLAN.md, BUILD_SPEC.md.

    py -3.11 -m venv .venv && .venv/Scripts/pip install -e .[dev]
    pytest && ruff check . && mypy
    evalforge run configs/scifact_bm25.yaml
    evalforge gate BASE CAND --policy policies/default.yaml

**Status:** see the section "Status" in the repository notes below.

## Status
- Built and unit-tested: schema, hashing, loader, metrics (ranx; checked against the BUILD_SPEC
  fixture table and an independent numpy reference), BM25 / dense / hybrid / rerank retrievers,
  run store and runner, comparator, gate, report, CLI.
- `pytrec_eval` could not be installed on this machine (needs a C compiler); its cross-check test
  is skipped and `compute_metrics_pytrec` is untested.
- Dense and cross-encoder retrievers are exercised only with fakes unless `sentence-transformers`
  is installed (`pip install -e .[models]`).
- Not done: golden set (annotation), variance study, `baselines/golden_baseline.json`, CI demo PRs.
- Policy margins are placeholders until the variance study.
