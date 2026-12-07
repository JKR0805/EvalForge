# EvalForge: technical report

EvalForge is a retrieval-evaluation harness. It produces immutable run records, compares runs
with paired statistics, and blocks a pull request when retrieval quality falls. This report
covers what was built, the data, how the gate thresholds were chosen, the results, how the
systems fail, and what the numbers cannot support. Every number below comes from a run record
built from a clean commit; run ids are given as 8-character prefixes.

## 1. Problem and motivation

Retrieval changes are usually judged by a single aggregate number on a small query set, and
compared against a fixed threshold. On 50–100 queries, per-query differences between two
reasonable systems have a standard deviation of 0.2–0.4 nDCG@10, so a fixed threshold mostly
measures which queries happened to be sampled. EvalForge sets out to show three things:

- **Records:** a run record that pins everything a number depends on (data hashes, config,
  model revisions, code commit, packages), so a result can be reproduced or refused.
- **A gate:** a CI check whose false-fail rate and power are measured rather than assumed.
- **Test data:** a small, human-verified golden set with a sealed holdout, so the reported
  numbers are not tuned on the data they are reported on.

## 2. Data provenance and licence

| Dataset | Use | Source and licence |
|---|---|---|
| SciFact (BEIR test split, 300 queries, 5,183 documents) | Baselines, variance study | BEIR zip, sha256 `536e1444…`, fetched by `scripts/fetch_scifact.py`, never committed. CC BY-NC 2.0 (allenai/scifact dataset card). |
| Golden set (`data/golden/`) | Gate, final evaluation | 15 English Wikipedia articles at pinned revision ids (`MANIFEST.csv`, with an HTML sha256 per revision), split into 1,005 passages. Text is CC BY-SA 4.0, attributed in `DATA_LICENSES.md` with a note of the changes made. |

**Golden set construction** (`docs/annotation_guideline.md`):
- **Questions.** 129 questions were drafted across five categories: lookup, paraphrase, table,
  multi_passage and unanswerable. Each has graded labels (0–2) with a verbatim evidence span,
  pooled from the top 10 of the four retrievers.
- **Verification.** One verifier, Janaki Ram, reported checking all 129 drafts individually
  and accepting them without changes. No export was made from the review page, so
  `data/golden/review_decisions.json` records the decisions from that report; its `source`
  field says so. The later label top-up (`topup_decisions.json`) is an export from the page.
- **Split.** 120 questions were kept by a seeded draw. A stratified split gave 70 dev questions
  (committed) and 50 holdout questions (git-ignored). Only the holdout's hash is committed, and
  every access is logged in `data/golden/holdout_access.log`.
- **Gated sample.** The 10 dev and 8 holdout unanswerable questions have no relevant passage
  and are excluded from the retrieval metrics, so dev gives **n = 60** and the holdout
  **n = 42**.

**Dev label top-up.** The failure analysis showed that pooling had missed passages that answer
the question: at least 6 of the 30 worst dev questions were affected. Every unlabelled passage
that one of the four systems ranked in its top 3 for a dev question was then judged: 248 pairs,
drafted and then verified (`data/golden/topup_decisions.json`). This added 24 relevant labels
to the 82 already there (commit bc0ee00). The holdout was not topped up; doing so would have
meant opening it.

## 3. Baselines and methodology

**Systems:**
- **BM25:** rank-bm25, k1 = 1.5, b = 0.75, over title and text.
- **Dense:** all-MiniLM-L6-v2 at revision `1110a243`, exact cosine search.
- **Hybrid:** reciprocal rank fusion of BM25 and dense (k = 60, depth 100).
- **Hybrid + rerank:** ms-marco-MiniLM-L-6-v2 cross-encoder at revision `233902d2`, applied
  to the top 50 of the hybrid.

All runs use CPU torch 2.15.0 on an Intel 12th-generation laptop CPU (16 GB RAM), Python 3.11.9.

**Metrics.** nDCG@10 (graded), recall@10, MRR@10 and recall@100 are computed with ranx and
cross-checked against pytrec_eval. Per-query latency is wall time for one query, embedding
included.

**Statistics.** Comparisons are paired by query:
- 95% percentile bootstrap interval of the mean delta (10,000 resamples, seed 0);
- a sign-flip randomization test as a second check.

**Gate.** The gate (`policies/default.yaml`) fails a pull request if the upper end of the
interval for nDCG@10 or recall@10 is below −0.01. The margin was set by a written rule from the
variance study (`docs/variance_study.md` §5): the smallest margin whose false-fail rate stays at
or below 0.05 at n = 60 under both a sign-flip (A/A) null and a centred stress test.

**Leakage controls:**
- All tuning and ablations used dev only.
- The holdout was evaluated once per reported configuration, after the configurations were
  fixed. Four configurations were run, giving four "loaded" entries in the access log, each
  with `repeat: false`.
- The holdout files match the sealed hash `67bfb75a…`.

**Reproducibility.** Every reported run was built from a clean commit. All four SciFact
configurations were rerun, and the rankings, scores, run ids and dense embeddings came out
identical.

## 4. Results

### 4.1 SciFact (300 test queries, code eaf7a71)

| Config | Run | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | p50 latency |
|---|---|---|---|---|---|---|
| BM25 | 595e7576 | 0.652 | 0.776 | 0.618 | 0.873 | 15 ms |
| Dense | 272a49ed | 0.645 | 0.783 | 0.605 | 0.925 | 11 ms |
| Hybrid | 1fcd5431 | 0.682 | 0.806 | 0.647 | 0.958 | 37 ms |
| Hybrid + rerank | 2ec7fa93 | 0.696 | 0.831 | 0.662 | 0.940 | 2,254 ms |

The BEIR paper (Table 2) reports 0.665 for BM25 (Anserini) and 0.688 for BM25 + cross-encoder.
The BM25 gap of −0.013 comes from implementation differences: rank-bm25 on title and text
concatenated, against Anserini's separate fields and its own analyzer.

### 4.2 Golden set: dev (n = 60) and holdout (n = 42)

| Config | Dev run | Dev nDCG@10 | Dev Recall@10 | Holdout run | Holdout nDCG@10 | Holdout Recall@10 | Holdout MRR@10 | p50 latency |
|---|---|---|---|---|---|---|---|---|
| BM25 | cad847d2 | 0.792 | 0.869 | a25fa04b | 0.808 | 0.948 | 0.770 | 2 ms |
| Dense | add6090e | 0.822 | 0.933 | a05e5e4c | 0.844 | 0.988 | 0.836 | 6 ms |
| Hybrid | 8ef3732a | 0.838 | 0.944 | 203867fb | 0.860 | 0.972 | 0.841 | 10 ms |
| Hybrid + rerank | c0a52453 | 0.919 | 0.978 | 50395234 | **0.939** | **1.000** | 0.921 | 1,292 ms |

Dev runs are at code bc0ee00. The holdout runs were made at four consecutive commits, one per
access-log entry (2e21a06 to ea459c6); none of those commits changed code.

**Paired nDCG@10 differences (95% bootstrap interval)**

| Comparison | Dev | Holdout |
|---|---|---|
| Dense − BM25 | +0.030 [−0.059, +0.121] | +0.036 [−0.056, +0.133] |
| Hybrid − BM25 | +0.046 [+0.001, +0.090] | +0.052 [−0.009, +0.114] |
| Rerank − hybrid | +0.082 [+0.037, +0.133] | +0.080 [+0.020, +0.145] |
| Rerank − BM25 | +0.127 [+0.069, +0.193] | +0.131 [+0.056, +0.217] |

What these intervals support:
- **The reranker effect is the one finding that clearly holds on both splits.**
- Hybrid over BM25 is borderline: barely clear of zero on dev, not on the holdout.
- Dense against BM25 cannot be separated at this sample size.

The holdout scores are slightly higher than dev for every system. That is within sampling
error at n = 42, and the holdout's labels were not topped up, so any missing labels would push
its scores down, not up.

**nDCG@10 by category (dev / holdout)**

| Category | n (dev/holdout) | BM25 | Dense | Hybrid | Hybrid + rerank |
|---|---|---|---|---|---|
| Lookup | 18 / 12 | 0.974 / 0.897 | 0.907 / 0.904 | 0.938 / 0.902 | 0.988 / 0.965 |
| Paraphrase | 14 / 10 | 0.662 / 0.750 | 0.884 / 0.936 | 0.749 / 0.876 | 0.914 / 0.963 |
| Table | 14 / 10 | 0.654 / 0.733 | 0.586 / 0.662 | 0.737 / 0.723 | 0.823 / 0.863 |
| Multi-passage | 14 / 10 | 0.826 / 0.836 | 0.885 / 0.863 | 0.898 / 0.930 | 0.933 / 0.961 |

Two category patterns hold on both splits:
- **Paraphrase:** BM25 is weak on paraphrased questions, and dense is far ahead of it (0.884
  against 0.662 on dev, 0.936 against 0.750 on the holdout).
- **Tables:** dense is the weakest system. Table rows flattened to "header: value; …" text
  embed poorly.

Other patterns are less stable:
- BM25 leads on lookup questions on dev (0.974), but not on the holdout, where all three
  first-stage systems score about 0.90.
- Fusion sometimes beats both of its inputs: on dev tables, and on multi-passage questions on
  both splits.
- The reranker is best in every category on both splits.

With 10–18 questions per category, each per-category number has an interval of roughly ±0.1;
read these as patterns, not measurements.

### 4.3 Gate: variance, power and the CI demonstration

From `docs/variance_study.md`:
- **False fails.** At n = 60 with margin 0.01, the gate fails 1–3% of the time under the
  sign-flip null (worst 0.028), close to the nominal one-sided 2.5%. The worst meaningful
  centred-stress cell is 0.033.
- **Naive threshold.** A rule of "fail if the mean fell by more than 0.02" false-fails 14–34%
  of the time on the same data.
- **Minimum detectable effect, 80% power, golden dev n = 60:**
  - about **−0.09 nDCG@10**, when a tenth of the questions lose their answer from the top 10;
  - about **−0.10 recall@10**, about 6 of 60 questions.
- **Smaller regressions.** A regression where the answer drops 3 places on a tenth of the
  questions (−0.037 nDCG@10) is caught 42% of the time.
- **Holdout and SciFact.** On the holdout (n = 42) the detectable drop is about −0.12
  nDCG@10. On SciFact at n = 70 it is about −0.08.

**CI demonstration** (`eval-gate.yml`, GitHub-hosted Ubuntu runner, CPU torch 2.15.0, against
the baseline in force at the time, hybrid + rerank run 30a1ef6b):

| Pull request | Change | Gate |
|---|---|---|
| [#1](https://github.com/JKR0805/EvalForge/pull/1) `demo/gate-fail` | Candidate switched to BM25 with b = 0 and only 3 results | **Failed** |
| [#2](https://github.com/JKR0805/EvalForge/pull/2) `demo/gate-pass` | Candidate unchanged | **Passed** |

Locally against the current baseline (c0a52453), the bad configuration fails with interval
upper bounds of −0.126 (nDCG@10) and −0.179 (recall@10).

### 4.4 Ablations on dev (n = 60, code bc0ee00)

Paired nDCG@10 difference against the same system with default settings (passage target 180
words, maximum 260, mean 118;
MiniLM embeddings), with its 95% interval:

| Variant | BM25 | Dense | Hybrid | Hybrid + rerank | Rerank p50 |
|---|---|---|---|---|---|
| Passages: target 90, max 130, mean 75 words (1,576 passages) | −0.049 [−0.093, −0.017] | −0.032 [−0.073, +0.009] | −0.060 [−0.104, −0.019] | −0.013 [−0.049, +0.018] | 778 ms |
| Passages: target 360, max 520, mean 176 words (672 passages) | +0.021 [−0.012, +0.052] | −0.013 [−0.057, +0.027] | +0.002 [−0.026, +0.028] | −0.012 [−0.057, +0.023] | 1,850 ms |
| multi-qa-MiniLM-L6-cos-v1 embeddings | — | −0.047 [−0.094, +0.000] | −0.013 [−0.041, +0.018] | +0.000 | 1,339 ms |
| all-mpnet-base-v2 embeddings | — | −0.026 [−0.076, +0.024] | +0.010 [−0.020, +0.042] | +0.000 | 1,330 ms |

The default hybrid + rerank p50 is 1,285 ms.

- **Smaller passages hurt the first-stage systems** (−0.05 to −0.06 for BM25 and hybrid) and
  barely matter after reranking, but they cut rerank latency by 40%.
- **Larger passages and the two other embedding models** produce no difference the dev set can
  detect.
- **Reranking erases the embedding choice.** With reranking, the embedding model makes no
  difference at all (+0.000): all three models feed the cross-encoder nearly the same top 50.

Caveat on the passage-size rows: labels were carried over by evidence span (all 106 spans
landed whole in one new passage), but only the default corpus was pooled for the top-up.
Passages that the variants retrieve but the default does not were never judged, which biases
the comparison slightly towards the default.

## 5. Trade-offs and failure cases

| Trade-off | Detail |
|---|---|
| Rerank latency | The reranker is the only change that clearly helps (+0.08 nDCG@10 on both splits), and it costs ~1.3 s per query on this CPU against 10 ms for the hybrid. Smaller passages cut that cost by about 40% with no detectable loss after reranking. |
| Dense model size | mpnet is 4× slower to encode than MiniLM, with no detectable gain. |

**Failure analysis** (`scripts/failure_analysis.py`, `docs/failure_signals.json`). The 30 dev
questions with the lowest nDCG@10, averaged over the four systems, were each classified by the
taxonomy in PLAN.md, plus one class the taxonomy lacks:

| Class | Count | Example |
|---|---|---|
| Wrong section, same document | 8 | **mp06** (Nichrome V vs the stainless-steel minimum). The reranker's top passage is the ferritic section ("between 10.5% and 27% chromium"), not the definition of the minimum. **tb11:** dense ranks the NK-32's *dry* consumption row (another table chunk) above the reheat row asked for. |
| Vocabulary mismatch | 6 | **pp20** ("which environmental conditions change the voltage at which the insulating layer fails"). BM25 never retrieves "Breakdown voltage is also affected by pressure, humidity and temperature"; dense ranks it first; fusion drops it to 46, because a document absent from one list loses half its fusion score. **tb05:** dense misses the rare identifier "V-1". |
| Chunk boundary split | 2 | **tb22** (direct carbon fuel cell temperature). The table row "Direct carbon fuel cell \| Several different \| 700–850" landed in a passage without the column headers, so no system ranks it above 14. **tb07:** the explanation of the capacitor letter code and the letter table are in different passages. |
| Reranker demotion | 1 | **mp07.** The hybrid had the transformer half of the Faraday/Jacobi question at rank 2. The reranker moves it to rank 3, below a passage about Faraday's 1821 motor demonstration (nDCG@10 0.765 → 0.704). |
| Gold-label error or ambiguous question | 1 | **tb04** ("how many charge cycles"). The article gives 400–1,200 in the infobox and 1,000–2,000 elsewhere. Before the top-up this class held at least 6 more questions: pp06, tb19, mp06, mp07, mp08 and mp11 each had an answering passage that was never labelled. |
| Second evidence passage ranked low | 1 | **mp09.** One half of a two-part question is found at rank 1, the other lower. |
| Ordering among relevant passages only | 11 | **pp08, lk04, mp02 and others.** The best system has a relevant passage at rank 1. The loss comes from a grade-1 passage ranked above a grade-2, not from a missed answer. |

So about a third of the "worst" questions are not failures in any practical sense, and the
largest true class is retrieval of the right article but the wrong part of it.

## 6. Limitations and external validity

- **Small samples.** 60 dev and 42 holdout judged questions. Only regressions of roughly 0.09
  (dev) and 0.12 (holdout) nDCG@10 are detected reliably; smaller real changes will usually
  pass the gate. Per-category numbers rest on 10–18 questions.
- **One author, one verifier.** Claude drafted every question and label; one person verified
  them. No second-annotator agreement was measured. The questions reflect one drafter's idea of
  a lookup or paraphrase, and the drafter had read the passages, so questions may share more
  wording with their answers than real user questions do.
- **Incomplete labels.** Dev labels were pooled from the top 10 and topped up from the top 3 of
  four systems. A new system that finds different passages will still meet unjudged ones.
  Holdout labels were not topped up; if the holdout misses labels at the dev rate (about 0.4
  per question before the top-up), absolute holdout scores are understated.
- **Narrow corpus.** 15 engineering articles from one source. On SciFact (biomedical claims)
  hybrid + rerank and hybrid again come first and second, but BM25 edges out dense there, and
  all the gaps are smaller.
- **Windows vs Linux floats.** The Windows baseline and the Linux CI run were compared only
  through the gate's pass. Whether the Linux run reproduced the scores exactly or within the
  0.01 margin was not recorded.
- **Hardware-specific latency.** Latency is from one laptop CPU with no GPU. It shows the
  relative cost of reranking, not production latency.
- **Retrieval only.** Answer generation is not evaluated.

## 7. Reproduction

```bash
py -3.11 -m venv .venv
.venv/Scripts/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install -e .[dev,models,crosscheck,golden]
pytest && ruff check . && mypy src

# SciFact
python scripts/fetch_scifact.py
evalforge run configs/scifact_bm25.yaml      # likewise _dense, _hybrid, _hybrid_rerank
python scripts/variance_study.py --out docs/variance_study.json

# Golden set
python scripts/build_golden_corpus.py --offline   # or without --offline to fetch the revisions
evalforge run configs/golden_hybrid_rerank.yaml   # and the other golden_* configs
python scripts/variance_study.py --prefix golden --dataset data/golden --split dev \
    --sizes 42 60 --out docs/variance_study_golden.json
evalforge gate baselines/golden_baseline.json <run id> --policy policies/default.yaml

# Ablations and failure analysis (dev only)
python scripts/ablation_prepare.py
evalforge run configs/ablations/<name>.yaml
python scripts/failure_analysis.py --out docs/failure_signals.json
```

Each run prints a run id. That id is a hash of the dataset hashes, the config hash and the code
commit, so a matching id means the same inputs. The holdout is not distributed. Its sealed
hash and access log are in the repository, and the runner refuses to evaluate it if the files
do not match the hash, or a second time for the same configuration.

## 8. Next experiments

1. **Fix the table failures at the chunker.** Repeat column headers in every table passage, so
   that rows like the direct-carbon fuel cell's are self-describing, and measure the table
   category again.
2. **Second annotator.** Have a second person label a 30-question sample to measure agreement,
   which the plan calls for.
3. **Grow the dev split.** Aim for 120 or more judged questions, bringing the detectable effect
   to about −0.06 nDCG@10.
4. **Record Linux vs Windows float differences** in the CI run (per-query deltas in the
   report artifact) rather than only pass/fail.
5. **Weight fusion by score.** Rank fusion drops a passage that only one system finds (pp20);
   compare RRF with score-weighted fusion.
6. **Cheaper reranking.** Rerank the top 20 instead of 50, or use smaller passages, to bring
   rerank latency under 500 ms on CPU.
