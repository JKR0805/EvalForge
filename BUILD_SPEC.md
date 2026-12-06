# EvalForge — Build Specification (for code generation)

**Reader:** a coding model implementing this project file by file.
**Authority:** where this conflicts with `IMPLEMENTATION_PLAN.md`, this document wins. `PLAN.md` explains why; you do not need it to write the code.
**Status:** specification only. Nothing here has been run.

---

## 0. Rules for the implementer

1. Python 3.11, `src/` layout, package name `evalforge`. Pydantic v2 for all models. Typer for the CLI. Pytest, Ruff, Mypy (`strict = true` on `src/`).
2. Build in the order of section 3. After each step, the tests listed for that step must pass before continuing.
3. Do not add features, options, files or dependencies that are not in this document.
4. **Third-party APIs:** signatures marked *(expected API)* come from memory, not from a check against the installed version. Before using one, inspect the installed package (`help()`, source, or docs). If it differs, adapt **only inside the module named** and leave the public interface in this spec unchanged.
5. Tests make no network calls and download no models. Use the fakes in section 8.
6. Determinism: every random draw takes an explicit seed; every iteration over a dict or set that affects output is sorted; ranking ties are broken by ascending `doc_id`.
7. Never commit dataset files other than `data/golden/` and `data/fixtures/`. Never write API keys anywhere.
8. All file I/O is UTF-8 with `newline="\n"`.

## 1. Dependencies (`pyproject.toml`)

Runtime: `pydantic>=2`, `typer`, `pyyaml`, `numpy`, `ranx`, `pytrec_eval`, `rank-bm25`, `sentence-transformers`, `datasets`.
Dev: `pytest`, `ruff`, `mypy`, `types-PyYAML`.
Console script: `evalforge = "evalforge.cli:app"`.
Pin exact versions in a lock file after the first successful install. If `ranx` fails to install, set `METRIC_ENGINE = "pytrec_eval"` in `metrics.py` (section 4.5) and continue.

## 2. Repository layout

```
pyproject.toml  README.md  DATA_LICENSES.md  .gitignore
src/evalforge/__init__.py
src/evalforge/errors.py
src/evalforge/hashing.py
src/evalforge/schema.py
src/evalforge/datasets/__init__.py  loader.py  beir.py
src/evalforge/retrievers/__init__.py  base.py  bm25.py  dense.py  hybrid.py  rerank.py  factory.py
src/evalforge/metrics.py
src/evalforge/envinfo.py
src/evalforge/store.py
src/evalforge/runner.py
src/evalforge/compare.py
src/evalforge/gate.py
src/evalforge/report.py
src/evalforge/cli.py
configs/*.yaml   policies/default.yaml
data/fixtures/tiny/{corpus,queries,qrels}.jsonl
data/golden/{corpus,queries_dev,qrels_dev}.jsonl   data/golden/holdout.sha256
scripts/fetch_scifact.py
baselines/golden_baseline.json
tests/...
.github/workflows/ci.yml  eval-gate.yml
```

`.gitignore` must include `runs/`, `data/beir/`, `.cache/`.

## 3. Build order

| Step | Files | Tests that must pass |
|---|---|---|
| 1 | `errors`, `hashing`, `schema` | `test_hashing.py`, `test_schema.py` |
| 2 | `datasets/loader`, fixture data | `test_loader.py` |
| 3 | `metrics` | `test_metrics_fixture.py`, `test_metrics_crosscheck.py` |
| 4 | `retrievers/*` | `test_bm25.py`, `test_hybrid.py`, `test_rerank.py` |
| 5 | `envinfo`, `store`, `runner` | `test_store.py`, `test_runner.py` |
| 6 | `compare` | `test_compare.py` |
| 7 | `gate` | `test_gate.py` |
| 8 | `report`, `cli` | `test_report.py`, `test_cli.py` |
| 9 | `datasets/beir`, `scripts/fetch_scifact.py`, configs, workflows | manual run (section 9) |

## 4. Module specifications

### 4.1 `errors.py`

Exception hierarchy, all deriving from `EvalForgeError(Exception)`:
`DatasetError`, `SchemaError(DatasetError)`, `DuplicateIdError(DatasetError)`, `DanglingQrelError(DatasetError)`, `ConfigError`, `RunExistsError`, `RunNotFoundError`, `DatasetMismatchError`, `DirtyBaselineError`.

### 4.2 `hashing.py`

| Function | Behaviour |
|---|---|
| `canonical_json(obj: Any) -> str` | `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` after recursively rounding every `float` to 12 decimal places and converting tuples to lists. Reject NaN and infinity with `ValueError`. |
| `sha256_hex(data: bytes) -> str` | Lowercase hex digest. |
| `hash_obj(obj: Any) -> str` | `sha256_hex(canonical_json(obj).encode("utf-8"))`. |
| `hash_text_file(path: Path) -> str` | Read bytes, replace `b"\r\n"` with `b"\n"`, hash. |

### 4.3 `schema.py`

All models use `model_config = ConfigDict(frozen=True, extra="forbid")`.

| Model | Fields |
|---|---|
| `CorpusDoc` | `doc_id: str`, `title: str = ""`, `text: str`, `source_url: str = ""`, `source_sha256: str = ""` |
| `Query` | `query_id: str`, `text: str`, `category: Literal["lookup","multi_passage","paraphrase","table","unanswerable","uncategorized"] = "uncategorized"`, `difficulty: int = 1` (1–3), `author: str = ""`, `notes: str = ""` |
| `Qrel` | `query_id: str`, `doc_id: str`, `grade: int` (0–2), `evidence_span: str = ""` |
| `DatasetHashes` | `corpus: str`, `queries: str`, `qrels: str`, `combined: str` (hash of the three joined by `":"`) |
| `Dataset` | `name: str`, `revision: str`, `split: str`, `corpus: dict[str, CorpusDoc]`, `queries: dict[str, Query]`, `qrels: dict[str, dict[str, int]]` (query → doc → grade; only grades > 0 stored), `hashes: DatasetHashes` |
| `ScoredDoc` | `doc_id: str`, `score: float` |
| `RetrieverConfig` | `type: Literal["bm25","dense","hybrid","rerank"]`, `params: dict[str, Any] = {}`, `inner: list[RetrieverConfig] = []` |
| `RunConfig` | `name: str`, `dataset_dir: str`, `dataset_name: str`, `dataset_revision: str = "local"`, `split: str = "dev"`, `retriever: RetrieverConfig`, `k: int = 100`, `metrics: list[str]`, `seed: int = 0` |
| `QueryResult` | `query_id: str`, `category: str`, `ranking: list[ScoredDoc]`, `metrics: dict[str, float]`, `latency_ms: float` |
| `EnvInfo` | `python: str`, `platform: str`, `cpu: str`, `ram_gb: float`, `packages: dict[str, str]` |
| `CodeInfo` | `commit: str`, `dirty: bool` |
| `RunRecord` | `run_id: str`, `created_at: str` (UTC ISO 8601), `config: RunConfig`, `config_hash: str`, `dataset_hashes: DatasetHashes`, `code: CodeInfo`, `env: EnvInfo`, `index_build_s: float`, `per_query: list[QueryResult]` (sorted by `query_id`), `aggregate: dict[str, float]`, `aggregate_by_category: dict[str, dict[str, float]]`, `latency_p50_ms: float`, `latency_p95_ms: float`, `exclusions: list[dict[str, str]]` (`query_id`, `reason`) |
| `PolicyRule` | `metric: str`, `mode: Literal["detect_regression","non_inferiority"] = "detect_regression"`, `margin: float = 0.0`, `alpha: float = 0.05`, `test: Literal["bootstrap","randomization"] = "bootstrap"`, `floor: float | None = None`, `category: str | None = None` |
| `Policy` | `rules: list[PolicyRule]`, `n_resamples: int = 10000`, `seed: int = 0` |
| `MetricComparison` | `metric: str`, `category: str | None`, `n: int`, `mean_baseline: float`, `mean_candidate: float`, `mean_delta: float`, `ci_low: float`, `ci_high: float`, `p_value: float` |
| `RuleOutcome` | `rule: PolicyRule`, `passed: bool`, `reason: str`, `comparison: MetricComparison` |
| `Comparison` | `baseline_run_id: str`, `candidate_run_id: str`, `metrics: list[MetricComparison]`, `worst_queries: list[dict[str, Any]]` |

**`run_id`** = `hash_obj({"dataset": dataset_hashes.combined, "config": config_hash, "commit": code.commit})`. File name is the first 16 hex characters plus `.json`.
**`config_hash`** = `hash_obj(config.model_dump(mode="json"))`.

### 4.4 `datasets/loader.py`

`load_dataset(directory: Path, name: str, revision: str = "local", split: str = "dev") -> Dataset`

- Reads `corpus.jsonl`, `queries.jsonl` (or `queries_{split}.jsonl` if present), `qrels.jsonl` (or `qrels_{split}.jsonl`). One JSON object per line; blank lines ignored.
- Validates each row with the schema; a failure raises `SchemaError` naming file and line number.
- Duplicate `doc_id` or `query_id` → `DuplicateIdError`.
- A qrel naming an unknown query or document → `DanglingQrelError`.
- Qrels with `grade == 0` are dropped from `Dataset.qrels`.
- Hashes use `hash_text_file`.

`datasets/beir.py`: `convert_beir(src_dir: Path, dst_dir: Path, split: str) -> None` converts BEIR's `corpus.jsonl` (`_id`, `title`, `text`), `queries.jsonl` (`_id`, `text`) and `qrels/{split}.tsv` (header row; columns `query-id`, `corpus-id`, `score`) into the format above. *(Expected file layout — confirm after download.)*

### 4.5 `metrics.py`

Metric names accepted in configs (regex `^(recall|precision|ndcg|mrr|map)(@\d+)?$`): `recall@k`, `precision@k`, `ndcg@k`, `mrr`, `mrr@k`, `map`, `map@k`.

`compute_metrics(qrels: dict[str, dict[str, int]], run: dict[str, list[ScoredDoc]], metrics: list[str]) -> dict[str, dict[str, float]]` → `query_id → metric → value`.

- Only queries present in `qrels` with at least one positive grade are scored. Others are skipped; the runner records them as exclusions.
- A scored query with an empty ranking gets `0.0` for every metric.
- nDCG uses **linear gain** (`gain = grade`) and discount `1 / log2(rank + 1)`, which matches trec_eval's `ndcg_cut`.
- Recall, precision, MRR and MAP treat any grade ≥ 1 as relevant.
- Engine: `ranx` *(expected API: `Qrels(dict)`, `Run(dict)`, `evaluate(qrels, run, metrics, return_mean=False)` returning per-query arrays in the order of `qrels` query IDs — confirm the ordering and convert to a dict keyed by `query_id`)*.
- `compute_metrics_pytrec(...)` with the same signature, used for cross-checking *(expected API: `pytrec_eval.RelevanceEvaluator(qrels, {"recall.10", "P.10", "ndcg_cut.10", "recip_rank", "map"}).evaluate(run)`; map names accordingly; `recip_rank` and `map` have no cut-off form, so cross-check only the uncut `mrr` and `map`)*.

`aggregate(per_query, queries) -> tuple[dict[str, float], dict[str, dict[str, float]]]` returns overall means and means by category.

### 4.6 Retrievers

`base.py` — `class Retriever(Protocol)`:
- `name: str`
- `build(self, corpus: Sequence[CorpusDoc]) -> None`
- `search(self, queries: Sequence[Query], k: int) -> dict[str, list[ScoredDoc]]` — lists sorted by descending score then ascending `doc_id`, length ≤ `k`.

`bm25.py` — `BM25Retriever(k1: float = 1.5, b: float = 0.75)`.
Tokeniser: lowercase, then `re.findall(r"[a-z0-9]+", text)`. Document text = `title + " " + text`. Uses `rank_bm25.BM25Okapi(tokenized_corpus, k1=k1, b=b)` and `get_scores(tokenized_query)` *(expected API)*. A query with no tokens returns an empty list.

`dense.py` — `DenseRetriever(model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64, cache_dir: Path = Path(".cache/emb"), encoder: Encoder | None = None)`.
`Encoder` is a Protocol with `encode(texts: list[str]) -> np.ndarray` returning L2-normalised float32 rows. Default encoder wraps `SentenceTransformer(model_name).encode(texts, batch_size=..., normalize_embeddings=True, convert_to_numpy=True)` *(expected API)*. Corpus embeddings cached as `.npy` under `cache_dir`, keyed by `hash_obj([model_name, [doc_id + doc_text hash ...]])`. Scores are dot products; top-`k` by `np.argpartition` then exact sort.

`hybrid.py` — `HybridRetriever(inner: list[Retriever], rrf_k: int = 60, depth: int = 100)`.
Each inner retriever is searched with `k = depth`. Fused score for a document = Σ over inner retrievers that returned it of `1 / (rrf_k + rank)`, rank starting at 1.

`rerank.py` — `RerankRetriever(inner: Retriever, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_n: int = 50, scorer: PairScorer | None = None)`.
`PairScorer` Protocol: `score(pairs: list[tuple[str, str]]) -> list[float]`. Default wraps `sentence_transformers.CrossEncoder(model_name).predict(pairs)` *(expected API)*. Takes the inner top `top_n`, rescoring each `(query.text, title + " " + text)`; documents beyond `top_n` are dropped.

`factory.py` — `build_retriever(cfg: RetrieverConfig) -> Retriever`. `hybrid` requires ≥ 2 `inner`; `rerank` requires exactly 1; otherwise `ConfigError`.

### 4.7 `envinfo.py`

`collect_env() -> EnvInfo` (packages = versions of the runtime dependencies via `importlib.metadata`), `collect_code() -> CodeInfo` (via `git rev-parse HEAD` and `git status --porcelain`; outside a git repository return `commit="unknown"`, `dirty=True`).

### 4.8 `store.py`

`class RunStore(root: Path = Path("runs"))`:
- `save(record: RunRecord) -> Path` — raises `RunExistsError` if the file exists.
- `get(run_id_or_prefix: str) -> RunRecord` — unique-prefix match; otherwise `RunNotFoundError`.
- `list() -> list[RunRecord]` sorted by `created_at`.
- `load_file(path: Path) -> RunRecord` for baselines stored outside `runs/`.

### 4.9 `runner.py`

`run(config: RunConfig, store: RunStore, retriever: Retriever | None = None) -> RunRecord`

1. Load dataset. 2. Build retriever (factory unless injected), timing `build`. 3. For each query in sorted `query_id` order, call `search([query], k)` and time it. 4. Compute metrics; queries with no positive qrels go to `exclusions` with reason `"no_relevant_docs"`. 5. Aggregate. 6. Latency percentiles by `numpy.percentile` (linear interpolation). 7. Assemble and save. If a record with the same `run_id` exists, return the stored record without rerunning.

`load_config(path: Path) -> RunConfig` from YAML.

### 4.10 `compare.py`

`compare(baseline: RunRecord, candidate: RunRecord, metrics: list[str], n_resamples: int = 10000, seed: int = 0, categories: bool = True) -> Comparison`

- Raise `DatasetMismatchError` unless `dataset_hashes.combined` is equal.
- Align on the intersection of scored `query_id`s, sorted. Delta = candidate − baseline.
- **Bootstrap interval:** `rng = np.random.default_rng(seed)`; draw `n_resamples × n` indices with replacement; take the mean of deltas per resample; interval = percentiles `100·alpha/2` and `100·(1 − alpha/2)` with `alpha = 0.05` stored in the comparison (the gate recomputes for other alphas via `interval(deltas, alpha, ...)`, a public helper).
- **Randomization p-value (two-sided sign-flip):** draw `n_resamples` sign vectors in {−1, +1}; statistic = |mean(sign × delta)|; `p = (count(stat ≥ |observed|) + 1) / (n_resamples + 1)`.
- If every delta is zero: interval `(0, 0)`, `p = 1.0`.
- Produce one `MetricComparison` per metric overall and, if `categories`, one per metric per category with `n ≥ 5`.
- `worst_queries`: the 10 queries with the most negative delta on the first metric, each with `query_id`, query text is not available in the record so include `delta`, baseline top-5 `doc_id`s, candidate top-5 `doc_id`s.

### 4.11 `gate.py`

`evaluate_policy(policy: Policy, baseline: RunRecord, candidate: RunRecord) -> tuple[bool, list[RuleOutcome]]`

For each rule, compute the paired comparison for that metric (and category, if set) at the rule's `alpha`:

- `mode = "detect_regression"`: **fail** if `ci_high < -margin` (bootstrap) or if `p_value < alpha and mean_delta < -margin` (randomization).
- `mode = "non_inferiority"`: **fail** if `ci_low < -margin`.
- If `floor` is set: **fail** if `mean_candidate < floor`.
- `reason` is one sentence stating the numbers, for example `"ndcg@10 fell by 0.041 (95% CI -0.068 to -0.015); upper bound is below -0.000"`.

Overall pass = all rules pass. `load_policy(path) -> Policy`.
If the baseline record has `code.dirty == True`, raise `DirtyBaselineError` unless `allow_dirty_baseline=True` is passed.

### 4.12 `report.py`

`render_markdown(baseline, candidate, comparison, outcomes) -> str` with sections in this order: title with both run IDs; **Verdict** (PASS or FAIL and each rule's reason); **Configuration differences** (flattened key paths whose values differ); **Aggregate** table (metric, baseline, candidate, delta, CI, p); **By category** table; **Worst regressed queries** table. Also `write_json(comparison, path)` and `write_csv(comparison, path)` (one row per `MetricComparison`).

### 4.13 `cli.py`

| Command | Arguments | Behaviour | Exit code |
|---|---|---|---|
| `evalforge dataset validate DIR --name N [--split S]` | | Loads, prints counts and hashes | 0, or 2 on `DatasetError` |
| `evalforge run CONFIG [--runs-dir runs]` | | Runs, prints `run_id` and aggregate table | 0 / 2 |
| `evalforge runs list [--runs-dir]` | | Table: id prefix, name, created, first metric | 0 |
| `evalforge compare BASE CAND [--metrics m1,m2] [--out report.md]` | `BASE`/`CAND` are run ID prefixes or file paths | Writes the report | 0 / 2 |
| `evalforge gate BASE CAND --policy P [--out report.md] [--allow-dirty-baseline]` | | Compare, evaluate, write report | **0 pass, 1 fail, 2 error** |

## 5. Config file formats

`configs/scifact_hybrid_rerank.yaml`:

```yaml
name: scifact-hybrid-rerank
dataset_dir: data/beir/scifact
dataset_name: scifact
dataset_revision: "<pinned revision SHA>"
split: test
k: 100
metrics: [recall@10, recall@100, precision@10, mrr@10, ndcg@10, map]
seed: 0
retriever:
  type: rerank
  params: {top_n: 50}
  inner:
    - type: hybrid
      params: {rrf_k: 60, depth: 100}
      inner:
        - {type: bm25, params: {k1: 1.5, b: 0.75}}
        - {type: dense, params: {model_name: sentence-transformers/all-MiniLM-L6-v2}}
```

Provide the three simpler configs (`bm25`, `dense`, `hybrid`) the same way, the same four for `data/golden` with `split: dev`, and `configs/bad_config.yaml` = the golden BM25 config with `k: 3` and `b: 0.0` (a deliberately poor setting for the CI demonstration).

`policies/default.yaml`:

```yaml
n_resamples: 10000
seed: 0
rules:
  - {metric: ndcg@10, mode: detect_regression, margin: 0.0, alpha: 0.05, test: bootstrap}
  - {metric: recall@10, mode: detect_regression, margin: 0.0, alpha: 0.05, test: bootstrap}
```

The margins are placeholders; the variance study (IMPLEMENTATION_PLAN Phase 3) replaces them.

## 6. Fixture dataset `data/fixtures/tiny`

Corpus: nine documents `d1`…`d9` with distinct short texts. Queries `q1`, `q2`, `q3` (category `lookup`). Qrels: `q1→d1:2`, `q1→d2:1`, `q2→d4:1`, `q3→d6:1`.

Test with these fixed rankings (bypass retrieval):

| Query | Ranking |
|---|---|
| q1 | d3, d1, d2 |
| q2 | d4, d5 |
| q3 | d7, d8, d9 |

Expected values (assert with `abs_tol=1e-4`):

| Metric | q1 | q2 | q3 | Mean |
|---|---|---|---|---|
| recall@3 | 1.0 | 1.0 | 0.0 | 0.66667 |
| recall@1 | 0.0 | 1.0 | 0.0 | 0.33333 |
| precision@3 | 0.66667 | 0.33333 | 0.0 | 0.33333 |
| mrr | 0.5 | 1.0 | 0.0 | 0.5 |
| ndcg@3 | 0.66967 | 1.0 | 0.0 | 0.55656 |
| map | 0.58333 | 1.0 | 0.0 | 0.52778 |

Working for q1 nDCG@3: DCG = 2/log2(3) + 1/log2(4) = 1.26186 + 0.5 = 1.76186; ideal DCG = 2/log2(2) + 1/log2(3) = 2.63093; ratio 0.66967. Working for q1 AP: (1/2 + 2/3) / 2 = 0.58333.

## 7. Test specifications

| File | Cases |
|---|---|
| `test_hashing.py` | Same hash for dicts with different key order; `1.0000000000001` and `1.0` hash equal after rounding; CRLF and LF files hash equal; NaN raises |
| `test_schema.py` | Extra field rejected; grade 3 rejected; `run_id` stable for identical inputs and different when `k` changes |
| `test_loader.py` | Loads fixture; duplicate doc → `DuplicateIdError`; qrel to unknown doc → `DanglingQrelError`; malformed line → `SchemaError` with line number; grade 0 dropped |
| `test_metrics_fixture.py` | Table in section 6; empty ranking → zeros; query without qrels absent from output |
| `test_metrics_crosscheck.py` | 50 random queries × 30 docs with random grades and rankings (seeded): `ranx` and `pytrec_eval` agree to 1e-6 on `recall@10`, `precision@10`, `ndcg@10`, `mrr`, `map`. Skip if either library is missing |
| `test_bm25.py` | On a 4-document toy corpus, the query's exact-match document ranks first; empty query → empty list; ties ordered by `doc_id` |
| `test_hybrid.py` | Two stub retrievers returning `[a,b,c]` and `[b,a,d]` with `rrf_k=60`: fused order is `a, b` tied (`1/61 + 1/62` each) → `a` before `b` by `doc_id`, then `c` and `d` tied → `c, d` |
| `test_rerank.py` | Stub scorer reversing the order reverses the output; documents beyond `top_n` dropped |
| `test_store.py` | Save then get by prefix; second save raises; ambiguous prefix raises |
| `test_runner.py` | Fixture + stub retriever returns the section 6 metrics; rerun returns the stored record |
| `test_compare.py` | Identical runs → delta 0, CI (0,0), p = 1; candidate with +0.1 on every query → `mean_delta = 0.1`, `ci_low > 0`; mismatched dataset hash raises; same seed → identical output |
| `test_gate.py` | Uniform −0.2 → fail in both modes; identical → pass in both; floor above candidate mean → fail; dirty baseline raises unless allowed |
| `test_report.py` | Output contains "PASS" or "FAIL", every rule's metric name, and a config-difference row for a changed `k` |
| `test_cli.py` | Using Typer's test runner on the fixture with stub retrievers registered through a test-only factory hook: `gate` returns exit code 1 for a degraded run and 0 for an identical one |

## 8. Fakes for tests

- `StubRetriever(rankings: dict[str, list[str]])` — returns the given order with scores `1.0, 0.9, …`.
- `HashEncoder(dim=16)` — deterministic vectors from `sha256(text)`, L2-normalised.
- `StubPairScorer(fn)`.

`factory.py` exposes `register_retriever(type_name, constructor)` used only by tests.

## 9. Workflows and manual acceptance

`ci.yml` (push, pull request): checkout → Python 3.11 → install with dev extras → `ruff check .` → `mypy src` → `pytest -q`.

`eval-gate.yml` (pull request): checkout → install → restore `.cache/emb` (key: hash of `data/golden/corpus.jsonl`) → `evalforge run configs/golden_candidate.yaml` → `evalforge gate baselines/golden_baseline.json <new run id> --policy policies/default.yaml --out report.md` → upload `report.md` as an artefact → step fails on exit code 1.

Manual acceptance after step 9:

1. `python scripts/fetch_scifact.py --revision <sha>` downloads to `data/beir/scifact`, converts, prints row counts and hashes, and exits non-zero if a previously recorded hash in `DATA_LICENSES.md` differs.
2. Four `evalforge run` commands on SciFact produce four records; running each twice prints the same `run_id`.
3. `evalforge gate` between the hybrid run and the `bad_config` run exits 1; between a run and itself exits 0.

## 10. Out of scope — do not build

Web UI, database, annotation tool, LLM-judged metrics, agent evaluation, vector database adapters, experiment-tracking integrations.
