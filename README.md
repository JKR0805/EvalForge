# EvalForge

Retrieval evaluation with immutable run records, paired statistics (bootstrap interval and
sign-flip randomization) and a CI gate. See PLAN.md, IMPLEMENTATION_PLAN.md, BUILD_SPEC.md.

    py -3.11 -m venv .venv && .venv/Scripts/pip install -e .[dev]
    pytest && ruff check . && mypy
    evalforge run configs/scifact_bm25.yaml
    evalforge gate BASE CAND --policy policies/default.yaml

**Results:** [docs/report.md](docs/report.md) (technical report),
[docs/variance_study.md](docs/variance_study.md) (how the gate margin was chosen).

## Status (2026-12)
All items in IMPLEMENTATION_PLAN.md §10 are done:
- Metrics checked against a hand-calculated fixture and pytrec_eval
  (`pip install -e .[crosscheck]`).
- Four retrieval configurations on SciFact and the golden set, with clean, reproducible run
  records; reruns are bit-identical.
- Variance study with a stated minimum detectable effect: about −0.09 nDCG@10 at the gated
  n = 60.
- Golden set of 120 questions that I verified by hand: 70 dev, plus 50 holdout, sealed with an
  access log. I evaluated the holdout once per reported configuration.
- Gate margin (0.01) derived from measured false-fail rates.
- CI demo: [#1](https://github.com/JKR0805/EvalForge/pull/1) fails the gate,
  [#2](https://github.com/JKR0805/EvalForge/pull/2) passes.
- Report with per-category results, failure analysis and limitations; licence notes in
  DATA_LICENSES.md. No BEIR data is committed.
