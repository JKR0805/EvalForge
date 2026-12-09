# EvalForge — Implementation Plan

Companion to [PLAN.md](PLAN.md), which holds the rationale, market review, dataset audit and sources. This document says how I'll build it: layout, contracts, ordered tasks, tests and done criteria. It contains no code and nothing here has been executed. Items marked **VERIFY** must be checked at build time; items marked **DECIDE** are choices to make at a named point.

---

## 1. Outcome

A Python package with a command-line tool, `evalforge`, that:

1. runs a retrieval configuration over a pinned dataset and writes an immutable run record;
2. compares two runs per query with a paired statistical test;
3. exits non-zero when a policy file says the candidate is worse than the baseline;
4. writes a Markdown report with per-category tables and the worst regressed queries.

Plus: a GitHub Actions workflow demonstrating a failing and a passing gate, a 120-query golden set, and a technical report.

## 2. Environment and prerequisites

| Item | Choice | Note |
|---|---|---|
| OS | Windows 11 native is sufficient | No Docker needed |
| Python | 3.11 | **VERIFY** the chosen IR library supports it (Numba lags new Python releases) |
| Package manager | `uv` or `pip` + `venv` | Lock file committed |
| Hardware | CPU, 8 GB RAM, ~5 GB disk | Estimate; record actuals in milestone 2 |
| Accounts | Hugging Face (dataset download), GitHub | No paid API in the MVP |

Dependencies to pin (exact versions chosen on day one and recorded): an IR metric library (`ranx`) and a second one for cross-checking (`pytrec_eval`), a BM25 implementation, `sentence-transformers`, `datasets`, `pydantic`, `numpy`, `typer` or `click`, `pytest`, `ruff`, `mypy`.

**DECIDE on day one:** primary metric engine. Default `ranx`; fall back to `pytrec_eval` if install fails on Windows.

## 3. Repository layout

```
evalforge/
  pyproject.toml
  README.md
  LICENSE
  DATA_LICENSES.md            # per-dataset licence notes and attribution
  src/evalforge/
    schema.py                 # dataset, run record, comparison, policy models
    hashing.py                # canonical JSON + SHA-256 helpers
    datasets/
      loader.py               # load + validate + hash
      beir.py                 # fetch-by-script adapter for BEIR sets
    retrievers/
      base.py                 # the adapter protocol
      bm25.py
      dense.py
      hybrid.py               # reciprocal-rank fusion
      rerank.py               # wraps any retriever with a cross-encoder
    metrics.py                # thin wrapper over the IR library
    runner.py                 # dataset + config -> run record
    store.py                  # append-only run directory
    compare.py                # paired deltas, bootstrap, randomization test
    gate.py                   # policy evaluation -> exit code + reasons
    report.py                 # Markdown / JSON / CSV
    cli.py
  configs/
    scifact_bm25.yaml
    scifact_dense.yaml
    scifact_hybrid.yaml
    scifact_hybrid_rerank.yaml
    bad_config.yaml           # deliberately degraded, for the CI demo
  policies/
    default.yaml
  data/
    golden/                   # self-authored set (committed)
      corpus.jsonl  queries_dev.jsonl  qrels_dev.jsonl
      holdout.sha256          # hash only; holdout files kept out of the tuning path
    fixtures/                 # 5-query hand-calculated fixture
  scripts/
    fetch_scifact.py          # downloads at a pinned revision, verifies hash
  runs/                       # git-ignored except the committed baseline
  baselines/
    golden_baseline.json      # the run record CI compares against
  tests/
  docs/
    annotation_guideline.md
    variance_study.md
    report.md
  .github/workflows/
    ci.yml                    # lint, types, unit tests
    eval-gate.yml             # runs the gate on pull requests
```

## 4. Data contracts

**Corpus row:** `doc_id` (string, stable), `title`, `text`, `source_url`, `source_sha256`.

**Query row:** `query_id`, `text`, `category` (lookup | multi_passage | paraphrase | table | unanswerable), `difficulty` (1–3), `author`, `notes`.

**Qrel row:** `query_id`, `doc_id`, `grade` (0, 1, 2), `evidence_span`. Unanswerable queries have zero qrels and are scored separately.

**Retrieval config:** `name`, `retriever` (type + parameters), `k`, `chunking` (size, overlap, strategy — golden set only), `models` (ID + revision), `seed`.

**Run record** (one JSON file, never edited after writing):

| Field | Content |
|---|---|
| `run_id` | SHA-256 of the canonical JSON of dataset hash + config hash + code commit |
| `dataset` | name, revision, hashes of corpus / queries / qrels, split |
| `config` | full resolved config and its hash |
| `code` | git commit, dirty flag |
| `environment` | Python version, package versions, OS, CPU, RAM |
| `timing` | start, end, index build seconds, per-query latency p50/p95 |
| `per_query` | for each query: ranked `doc_id`s with scores, and each metric value |
| `aggregate` | metric means overall and per category |
| `exclusions` | any skipped queries with reasons |

A run with the dirty flag set is allowed locally but refused as a baseline.

**Policy file:** list of rules, each with `metric`, `margin` (non-inferiority margin, absolute), `alpha`, `test` (bootstrap | randomization), optional `floor` (absolute minimum), optional `category` scope.

**Comparison object:** per-query deltas, mean delta, confidence interval, p-value, per-category deltas, list of worst regressions, rule outcomes.

## 5. Module specifications

**`hashing`** — canonical JSON (sorted keys, fixed float formatting, UTF-8) so the same content always hashes the same on every platform. Test with reordered keys and Windows line endings.

**`datasets.loader`** — reads the three files, validates with the schema, checks every qrel references an existing query and document, computes hashes. Fails loudly on duplicates. Returns an immutable dataset object.

**`retrievers.base`** — one method: given a list of queries and `k`, return for each query a ranked list of `(doc_id, score)`. An optional `build(corpus)` step. Adapters must be deterministic given a seed; ties broken by `doc_id` so rankings are stable.

**`retrievers.hybrid`** — reciprocal-rank fusion over any two adapters; constant exposed in config.

**`retrievers.rerank`** — takes top-N from an inner retriever and reorders with a cross-encoder; N in config.

**`metrics`** — converts run and qrels to the IR library's format, returns per-query and mean Recall@k, Precision@k, MRR, nDCG@k, MAP. No metric maths written by hand except in the fixture test.

**`runner`** — load dataset → build index (cache keyed by dataset hash + model revision) → retrieve → score → assemble run record → hand to store. Logs one structured line per query.

**`store`** — writes `runs/<run_id>.json`; refuses to overwrite; `list`, `get`, `diff-config` helpers.

**`compare`** — aligns two runs on `query_id` (error if the dataset hashes differ), computes paired deltas, runs a paired bootstrap (default 10,000 resamples, seeded) and a paired randomization test, and produces the comparison object.

**`gate`** — for each rule: fail if the upper bound of the confidence interval on (candidate − baseline) is below `−margin`, or if the candidate is under an absolute floor. Returns exit code and human-readable reasons. The exact decision rule is finalised after the variance study (task 3.4).

**`report`** — Markdown with: configuration diff, aggregate table, per-category table, worst ten regressed queries each showing gold documents against retrieved documents, and the gate verdict.

**`cli`** — commands: `run`, `compare`, `gate`, `report`, `runs list`, `dataset validate`.

## 6. Work breakdown

Effort is relative: S ≈ a few focused sessions, M ≈ about a week of part-time work, L ≈ several weeks. Each task lists its output and its check.

### Phase 0 — Skeleton (S)

| # | Task | Output | Check |
|---|---|---|---|
| 0.1 | Create package, lock dependencies, record versions | `pyproject.toml`, lock file | Clean install on a fresh environment |
| 0.2 | Lint, type-check, test workflow | `ci.yml` | Passes on an empty test |
| 0.3 | Schema models and canonical hashing | `schema.py`, `hashing.py` | Hash stable across key order and line endings |

### Phase 1 — Metric correctness (S)

| # | Task | Output | Check |
|---|---|---|---|
| 1.1 | Build a 5-query, 10-document fixture; compute Recall@5, MRR, nDCG@5, MAP by hand in a spreadsheet | `data/fixtures/`, worked calculation in `docs/` | Reviewed line by line |
| 1.2 | Metric wrapper | `metrics.py` | Matches the hand values to 1e-9 |
| 1.3 | Cross-check against the second IR library | test | Agreement to 1e-6 on fixture and on random synthetic runs |
| 1.4 | Edge cases: query with no relevant documents, empty ranking, tied scores, graded relevance | tests | Behaviour documented, not accidental |

### Phase 2 — Baselines on SciFact (M)

| # | Task | Output | Check |
|---|---|---|---|
| 2.1 | Fetch script pinned to a dataset revision; record row counts and hashes | `fetch_scifact.py`, `DATA_LICENSES.md` | Counts written down (replaces the UNVERIFIED figures in PLAN.md); data directory git-ignored |
| 2.2 | BM25 adapter | run record | nDCG@10 close to the BEIR paper's published BM25 figure; any gap explained (tokenisation, BM25 variant) |
| 2.3 | Dense adapter with a small embedding model; cache embeddings | run record | Rerun gives an identical `run_id` |
| 2.4 | Hybrid and hybrid + reranker | run records | Four configurations compared in one table |
| 2.5 | Record hardware and timings | `docs/` | Actuals replace estimates |

### Phase 3 — Variance study (S)

| # | Task | Output | Check |
|---|---|---|---|
| 3.1 | Rerun each configuration several times with different seeds; identify every nondeterminism source | table of spreads | Sources named (index build, tie-breaking, model inference) |
| 3.2 | A/A comparisons on query subsamples of 50, 70, 100, 300 | false-fail rate by size | Matches configured alpha within sampling error |
| 3.3 | Inject graded degradations and measure detection rate by effect size and sample size | power curve | Minimum detectable effect stated for a 70-query set |
| 3.4 | Fix the gate's decision rule and default margins from these results | `variance_study.md`, `policies/default.yaml` | Every threshold traceable to a measurement |

### Phase 4 — Golden set (M–L; annotation dominates)

| # | Task | Output | Check |
|---|---|---|---|
| 4.1 | Select 10–15 audited public-domain documents; record rights evidence | manifest | Same manifest format Fieldnote will extend |
| 4.2 | Chunk into passages with stable IDs | `corpus.jsonl` | Re-chunking yields identical IDs |
| 4.3 | Write the annotation guideline: what counts as grade 1 versus 2, how to write unanswerable questions, forbidden shortcuts | guideline | Applied to 10 trial questions and revised |
| 4.4 | Author 120 queries across the five categories; LLM drafts allowed only as candidates | queries + qrels | I verify every row against the source passage myself |
| 4.5 | Pooling pass: run all four retrievers, judge unjudged documents in each top-10 | updated qrels | Reduces the bias toward whichever retriever inspired the question |
| 4.6 | Stratified 70/50 split; seal the holdout (commit only its hash; keep files outside the tuning path) | split files, `holdout.sha256` | Access log file created |
| 4.7 | Second-reviewer agreement on 30 queries, if I can find a reviewer | agreement figure | Otherwise recorded as a limitation |

### Phase 5 — Comparator, gate, CI demo (M)

| # | Task | Output | Check |
|---|---|---|---|
| 5.1 | Comparator | `compare.py` | Known synthetic delta recovered; mismatched datasets rejected |
| 5.2 | Gate with policy file | `gate.py` | Unit tests for pass, fail-by-margin, fail-by-floor |
| 5.3 | Naive baseline gate (aggregate drop > X) for comparison | option flag | Used only in the study |
| 5.4 | Report generator | `report.py` | Renders on GitHub |
| 5.5 | Pull-request workflow: build index from cache, run candidate, compare to committed baseline, post the report as an artefact | `eval-gate.yml` | Completes in a few minutes on a hosted runner |
| 5.6 | Demonstration: one pull request with `bad_config.yaml` (fails), one restoring the good config (passes) | two linked PRs | Screenshots and links in the README |

### Phase 6 — Final evaluation and report (S)

| # | Task | Output | Check |
|---|---|---|---|
| 6.1 | Chunking and embedding ablations on the dev split only | tables | Holdout untouched |
| 6.2 | Single holdout pass for the reported configurations; log the access | results | One entry per configuration in the access log |
| 6.3 | Failure analysis: classify the worst 30 queries by the taxonomy in PLAN.md | section | Each with an example |
| 6.4 | Technical report following my project brief's eight headings | `docs/report.md` | Limitations and minimum detectable effect stated |

## 7. Test plan

| Layer | What |
|---|---|
| Unit | hashing, schema validation, metric fixture, fusion ordering, tie-breaking, gate rules |
| Property | A/A comparison of a run with itself yields zero delta and a pass; permuting query order changes nothing |
| Integration | End-to-end on the fixture dataset in under a few seconds |
| Evaluation | Phase 3 studies, rerunnable with one command |
| CI | Lint, types, unit and integration on every push; gate workflow on pull requests |

## 8. Reproducibility checklist for every published number

Dataset name, revision and hashes · split · config and hash · model IDs and revisions · seed · code commit (clean) · package versions · hardware · timestamp · exclusions. All of these are already fields of the run record; a number without a `run_id` does not go in the report.

## 9. Decision points

| When | Decision | Default |
|---|---|---|
| Phase 0 | Metric engine | `ranx`, else `pytrec_eval` |
| After 2.1 | Whether SciFact's non-commercial licence is acceptable for the public repository | Yes, with script-only download |
| After 3.3 | Whether 70 dev queries give useful power | If not, grow the golden set before Phase 5 |
| After 4.7 | Whether to add a generation-metrics stage | No, defer |

## 10. Definition of done

- [ ] Metrics match a hand-calculated fixture and a second library
- [ ] Four retrieval configurations with reproducible run records
- [ ] Variance study with a stated minimum detectable effect
- [ ] 120 human-verified queries with a sealed holdout and access log
- [ ] Gate thresholds derived from measured variance
- [ ] One failing and one passing CI run, linked
- [ ] Report with per-category results, failure analysis and limitations
- [ ] No BEIR data committed; licence notes present
