# EvalForge — Reproducible RAG Evaluation Framework (Plan)

**Skill category:** Evaluation · **Status:** planning only, nothing built or run · **Facts verified:** 2026-11-16 unless stated

Labels used throughout: **[F]** sourced fact · **[R]** my recommendation · **[A]** assumption or estimate to be measured later · **UNVERIFIED** could not be confirmed from a primary source.

---

## A. Executive definition

| | |
|---|---|
| Problem | Teams change chunking, embeddings, rerankers and prompts with no way to tell a real regression from noise. |
| User | A developer who owns a retrieval/RAG pipeline and wants a pass/fail signal in CI. |
| Why it matters | A retrieval regression that ships silently degrades every downstream answer; a flaky gate that fails randomly gets disabled within a week. |
| What it proves to a hiring manager | Metric literacy (qrels, graded relevance, nDCG), statistical judgement (paired tests, variance-aware thresholds), and experiment hygiene (immutable run records, held-out data). |
| Differentiator | Not the metrics, which are commodity. The contribution is a **statistically justified regression gate**: thresholds derived from measured run-to-run variance and a paired significance test on per-query deltas, plus content-addressed run records. |
| **Verdict** | **GO WITH SCOPE REDUCTION** — CLI library, retrieval-first, no web app, no annotation UI, no agent-trajectory evaluation in the MVP. |

## B. Market and competitor assessment

| Tool | What it already does well | Consequence for EvalForge |
|---|---|---|
| Ragas | LLM-judged RAG metrics (faithfulness, answer relevance). A secondary 2026 review reports its last commit as 24 Feb 2026 and calls maintenance "fading" [F, secondary — re-check the repo]. | Reuse as an optional scorer; do not reimplement its judges. |
| DeepEval | Pytest-style assertions that fail a build [F]. | The "CI fails on bad eval" idea is commoditized. A plain threshold gate is not a contribution. |
| promptfoo | YAML/CLI multi-model comparison and red-teaming [F]. | Same. |
| Langfuse, Phoenix, Braintrust | Tracing, dataset management, dashboards [F]. | Do not build a dashboard or trace store. |
| `pytrec_eval`, `ranx`, `ir_measures` | Reference-quality IR metrics; `ranx` is tested against trec_eval and also does fusion and statistical comparison [F]. | **Use one as the metric engine and cross-check against the other.** Hand-writing nDCG is only justified as a tested teaching fixture. |

**Honest gap:** the listed tools gate on fixed thresholds or raw score drops. What is under-served, and feasible for one person, is (1) per-query paired comparison with a significance test and a non-inferiority margin, (2) a measured flake rate for the gate itself, and (3) a run record that pins dataset hash, config hash, code commit and model revision so any two runs can be diffed. That is the whole project. No novelty is claimed beyond packaging these correctly and demonstrating them.

## C. Dataset and benchmark audit

| Dataset | Source | Size | Licence | Use | Limits |
|---|---|---|---|---|---|
| **SciFact** (BEIR) | [BEIR repo](https://github.com/beir-cellar/beir), original AllenAI release | ~5.2K docs, 300 test queries — **UNVERIFIED, from memory; count rows at the pinned revision** | **CC BY-NC 2.0** per the BEIR paper [F] | Primary public benchmark; small enough for CPU | Non-commercial; do not redistribute; binary relevance; scientific-claim domain only |
| **NFCorpus** (BEIR) | same | UNVERIFIED | **Licence not reported** by its authors per the BEIR paper [F]; one HF table says CC BY-SA 4.0, which conflicts [F] | Optional second benchmark (graded relevance) | Because the licence is unresolved: fetch-by-script only, never commit data or derived text |
| **FiQA** (BEIR) | same | UNVERIFIED | Not reported [F] | **Exclude** [R] | No resolved licence, and larger than needed |
| **Custom golden set** | Self-authored over a public-domain technical corpus (the first 10–15 documents of the Fieldnote corpus) | ≥100 queries; target 120 [R] | Own work over US federal works (17 U.S.C. §105) — per-document audit still required | Regression set (dev) plus sealed holdout | Small; single annotator unless a second reviewer is found |

Rules for a future implementation [R]: pin the Hugging Face dataset revision SHA; store a SHA-256 of corpus, queries and qrels files in every run record; the repository ships download scripts and hashes, not BEIR data. The BEIR wiki itself tells users to check licences per dataset [F]. Fallback if SciFact's terms are judged unsuitable: run the public-benchmark experiments only on the self-authored set and say so.

Golden set design [R]: 120 queries split 70 dev / 50 holdout, stratified by category (lookup, multi-passage, paraphrase, table-dependent, unanswerable). Graded relevance 0–2. Each row records query, category, difficulty, relevant IDs with grades, evidence span, author, reviewer notes. LLM-drafted questions are allowed only as candidates; every kept row is human-verified against the source page.

## D. Feasibility and resources

- **Local, CPU only:** BM25, a small sentence-embedding model, and a small cross-encoder reranker over a ~5K-document corpus [A — confirm timings in the first milestone]. 8 GB RAM and under 5 GB disk [A].
- **Paid API:** none required. Generation metrics are an optional stage; if used, Claude Haiku 5.5 is $0.10/$0.50 per MTok (skill-cached price list dated 2026-11-03) [F] and batch processing is half price [F]. Estimate [A]: 120 questions × 3 configs × ~4K input tokens ≈ 1.4M tokens, well under $1.
- **Riskiest unknown:** whether run-to-run variance on a 70-query set is small enough for a gate to detect a realistic regression. Resolve first: run the same config several times, measure the spread, and compute the minimum detectable effect before designing any threshold.
- **Compatibility risk:** `ranx` depends on Numba, which lags new Python releases [A]; keep `pytrec_eval` as the alternate engine.

## E. Architecture

```
dataset (corpus, queries, qrels) ──hash──┐
config (retriever, k, chunking) ──hash───┼─> runner ─> per-query results (JSONL) ─> metrics ─> run record
code commit, model revision, seed ───────┘                                              │
                                                                baseline run record ─> comparator ─> gate (exit code) + Markdown report
```

| Component | Responsibility | Interface (design level) |
|---|---|---|
| Dataset loader | Validate schema, compute content hashes | In: path or HF ID + revision. Out: typed dataset. Error: schema or hash mismatch |
| Retriever adapter | One method: query → ranked `(doc_id, score)` list | Adapters: BM25, dense, hybrid (RRF), hybrid + reranker |
| Metric engine | Thin wrapper over the chosen IR library | Per-query and aggregate Recall@k, MRR, nDCG@k, MAP |
| Run store | Append-only directory of run records, keyed by hash | Immutable; a rerun with identical inputs yields the same key |
| Comparator | Paired per-query deltas, bootstrap CI, significance test, per-category breakdown | In: two run IDs. Out: comparison object |
| Gate | Applies a policy file, returns exit code 0 or 1 with reasons | Policy: metric, non-inferiority margin, alpha, absolute floors |
| Reporter | JSON, CSV, Markdown; top-N regressed queries with retrieved-vs-gold diff | |
| Generation stage (optional) | Separate run type that consumes a retrieval run | Never merged into one score |

**Persistence:** files (JSONL + JSON) in a run directory. PostgreSQL, FastAPI and MLflow are **rejected for the MVP** [R]: a single-user CLI has no concurrent writers, and each adds operational cost with no measured need. Add SQLite only if run listing becomes slow.

**Security and privacy:** no user documents; API keys from environment only; run records must never contain keys; raw generation outputs stay out of public artefacts if the corpus licence is unresolved.

**Observability:** structured log line per query with run ID; no tracing stack.

**Deployment:** a Python package plus a GitHub Actions workflow that runs the gate on pull requests.

## F. Scope and roadmap

**MVP:** loader, four retriever adapters, metric engine, run records, comparator, gate, Markdown report, CI demo.
**Non-goals:** dashboard, annotation UI, hosted service, agent-trajectory evaluation, its own LLM judges, vector-database benchmarking.
**Optional later:** generation metrics via Ragas adapter; agent trajectory checks; SQLite index.

| # | Milestone | Deliverable | Depends on | Acceptance | Effort |
|---|---|---|---|---|---|
| 1 | Data and metric correctness | Loader, hashes, metric wrapper | — | Metrics match a hand-calculated 5-query fixture **and** agree with the second IR library to 1e-6 | S |
| 2 | Baselines on SciFact | BM25, dense, hybrid, hybrid+rerank runs | 1 | Four run records reproducible from a clean checkout; BM25 nDCG@10 within tolerance of the BEIR paper's published figure, or the gap is explained | M |
| 3 | Variance study | Repeated-run spread, minimum detectable effect | 2 | Written note stating what size of regression the gate can and cannot detect | S |
| 4 | Golden set | 120 human-verified queries, sealed holdout | corpus slice | Annotation guideline, provenance per row, holdout untouched by tuning | M–L (annotation dominates) |
| 5 | Comparator and gate | Paired test, policy file, exit codes | 3 | Bad config fails CI; restored config passes; A/A comparisons fail at roughly the configured alpha | M |
| 6 | Report | Technical report per §8.3 of the brief | all | Per-category tables, top failures explained, limits stated | S |

## G. Experimental plan

**Question:** can a gate built on paired per-query statistics catch realistic retrieval regressions while failing A/A comparisons no more often than its stated alpha?

- **Baselines:** BM25; dense; hybrid (RRF); hybrid + cross-encoder. For the gate itself: a naive "aggregate drop > X" threshold as the comparison baseline.
- **Ablations:** chunk size and overlap (golden set only, since BEIR is pre-chunked); two embedding models; k for fusion.
- **Gate evaluation matrix:** inject known degradations (halve k, remove the reranker, shuffle 10% of rankings, swap to a weaker embedder) and count detections; run A/A pairs to estimate the false-fail rate. Report detection rate versus regression size for naive and paired gates.
- **Statistics:** paired bootstrap (≥1,000 resamples) or randomization test on per-query nDCG@10 deltas; report 95% CIs. With 50–70 queries, only large effects are detectable; say so.
- **Leakage controls:** tune on dev only; holdout evaluated once per reported configuration; holdout hash recorded.
- **Human evaluation:** second-reviewer agreement on a 30-query sample of the golden set if a reviewer is available; otherwise report single-annotator status as a limitation.
- **Failure taxonomy:** vocabulary mismatch, chunk boundary split, wrong-section same-document, reranker demotion, gold-label error.
- **Ship gate:** thresholds are set from milestone 3's measured variance, not chosen in advance.

## H. Risks and fallbacks

| Risk | Mitigation | Fallback |
|---|---|---|
| Looks like a DeepEval clone | Lead with the variance study and gate error rates | Reposition as a written methodology study with a small tool |
| BEIR licence ambiguity | Script-only download, no redistribution | Use only the self-authored set |
| Golden set too small for significance | State minimum detectable effect; pool categories | Grow to 200 queries |
| Tuning on the holdout | Hash-sealed holdout, single-use log | New holdout slice |
| LLM-judge bias (optional stage) | Calibrate on a human-rated sample, report agreement | Drop generation metrics from the MVP |
| Scope creep toward a platform | Non-goals above | — |

## I. Hiring-manager assessment

- **Demonstrates:** IR metrics, statistical testing, reproducibility engineering, CI integration.
- **Unimpressive if:** the gate is `if recall < 0.8: fail`; metrics are unverified; there is one aggregate number and no per-query analysis.
- **Hard questions to prepare for:** Why paired rather than unpaired tests? What does nDCG reward that Recall@k ignores? What is your gate's false-fail rate and how did you measure it? How would an incomplete qrels set bias a comparison between BM25 and a dense model? What does a 50-query holdout let you claim?
- **Evidence to show:** fixture test, variance note, a failing and a passing CI run, run records, per-category tables.
- **Claims that need the experiments first:** any detection rate, any "catches regressions of size X".

## J. Recommendation

- **MVP:** CLI + CI gate over SciFact and a 120-query golden set.
- **Deferred:** generation scoring, agent evaluation, any UI.
- **Data:** SciFact (pinned, non-commercial, not redistributed) + self-authored set on public-domain documents.
- **Architecture:** file-based run records and an existing IR metric library; rejected FastAPI/PostgreSQL/MLflow for lack of a requirement.
- **Primary success metric:** gate detection rate at a fixed, measured A/A false-fail rate.
- **Main blocker:** annotation time for the golden set.
- **Why worth it:** it is the cheapest of the six, needs no GPU or paid API, and its run-record format and golden set are reused by Fieldnote and ModelMesh.

## Sources

- [BEIR paper (licence appendix)](https://arxiv.org/pdf/2104.08663) · [BEIR datasets wiki](https://github.com/beir-cellar/beir/wiki/Datasets-available) · [BEIR repo](https://github.com/beir-cellar/beir)
- [ranx on PyPI](https://pypi.org/project/ranx/0.3.9) · [ranx ECIR 2022 paper](https://ecir2022.org/uploads/445.pdf)
- [Ragas alternatives review, 2026](https://futureagi.com/blog/ragas-alternatives-2026/) · [LLM evaluation frameworks compared](https://machinelearningmastery.com/llm-evaluation-frameworks-compared-how-to-actually-measure-what-your-model-does/)
- [17 U.S.C. §105](https://www.law.cornell.edu/uscode/text/17/105)
