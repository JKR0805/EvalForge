# Variance study: how far the gate can be trusted

This study sets the margins in `policies/default.yaml` from measured variance. It has two
parts. The first measures how often the gate fails when nothing changed (false fails). The
second measures how often it catches a regression of known size (power). Both parts were run
on SciFact (BEIR test split, 300 queries) and on the golden dev set (60 judged queries). They
use the gate's own statistics (`evalforge.compare`), with the gate's alpha of 0.05.

| Input | Value |
|---|---|
| Script | `scripts/variance_study.py`, seeded; a rerun on the same records reproduces the JSON |
| SciFact results | `docs/variance_study.json`, code 96fdb64, clean. Runs: bm25 595e7576, dense 272a49ed, hybrid 1fcd5431, hybrid_rerank 2ec7fa93 |
| Golden results | `docs/variance_study_golden.json`, code bc0ee00 (dev labels after the verified top-up), clean. Runs: bm25 cad847d2, dense add6090e, hybrid 8ef3732a, hybrid_rerank c0a52453 |
| Trials | 1,000 per null cell, 400 per power cell, 2,000 bootstrap resamples per verdict |

## 1. Size of the gated sample

The golden dev split has 70 queries, but 10 of them are unanswerable and have no relevance
labels. The runner leaves those out of the retrieval metrics. **The gate therefore sees n = 60
on golden dev.** For the same reason, the sealed holdout gives n = 42 judged queries out of
50. The golden results below are quoted at 60 and 42. The SciFact results are quoted at 70,
the size the plan was written for.

The golden figures use the dev labels after the verified top-up (commit bc0ee00). Every
unlabelled passage that one of the four configurations ranked in its top 3 was judged, which
added 24 relevant labels to the 82 already there. An earlier version of this study, on the
labels before the top-up (code 3530f42), led to the same margin. The holdout labels were not
topped up.

## 2. Sources of nondeterminism

**Same machine.** All four SciFact configs were rerun from a clean commit. Every ranking,
score and run_id matched exactly, and freshly computed dense embeddings were bit-identical.
On one machine, the only variation between runs is the query sample.

**Pinned so they cannot drift:**
- dataset hashes, so a changed file changes the run_id
- Hugging Face model revisions:
  - all-MiniLM-L6-v2 at `1110a243`
  - ms-marco-MiniLM-L-6-v2 at `233902d2`
- package versions, recorded in every run record
- the bootstrap seed

**Not controlled:**
- Floating-point results from torch and BLAS on a different CPU or operating system. The
  baseline is computed on Windows and CI runs on Linux. A different last bit in a dense or
  cross-encoder score can reorder two passages whose scores were nearly tied.
- Ties in BM25 scores, which are broken by document order.

How much the first of these moves the metrics was not measured. The CI run on Linux (pull
request #2) passed against the Windows baseline. That shows only that any difference stayed
within the 0.01 margin, and the margin is chosen partly to absorb it.

## 3. False fails: the null

Comparing a run with itself gives all-zero deltas, which can never fail, so that says nothing
about the false-fail rate. Each null is therefore built from the real per-query deltas between
two configurations, resampled at n queries:

- **Sign-flip (A/A).** Each resampled delta gets a random sign, as if a coin per query decided
  which run was the baseline. The deltas keep their real spread and are symmetric. This is the
  primary null.
- **Centred.** The real deltas minus their mean. This keeps any skew, so it is a harsher
  stress test.

The gate is one-sided at alpha 0.05, so the nominal false-fail rate per metric is 0.025.

**Golden dev, n = 60: false-fail rate per metric for the bootstrap rule**

| Pair | Metric | Sign-flip, margin 0 | Sign-flip, margin 0.01 | Centred, margin 0 | Centred, margin 0.01 | Naive "mean fell > 0.02" |
|---|---|---|---|---|---|---|
| bm25 vs dense | nDCG@10 | .045 | .028 | .050 | .029 | .34 |
| bm25 vs hybrid | nDCG@10 | .029 | .014 | .031 | .013 | .19 |
| hybrid vs rerank | nDCG@10 | .034 | .013 | .058 | .023 | .25 |
| bm25 vs dense | recall@10 | .030 | .015 | .057 | .033 | .31 |
| bm25 vs hybrid | recall@10 | .033 | .011 | .062 | .029 | .19 |
| hybrid vs rerank | recall@10 | .023 | .003 | (.161)\* | (.044)\* | .14 |

\* This cell is not a null. Only 3 of the 60 recall@10 deltas between hybrid and rerank are
non-zero. Centring therefore subtracts their mean (0.033) from every query, which is a real and
uniform regression on all 60 queries. It is reported for completeness and is not used for the
margin. It also shows that the centred null breaks down when deltas are sparse.

**SciFact, n = 70.** The sign-flip null stays between .031 and .040 at margin 0, and drops to
.014–.030 at margin 0.01. The centred null exceeds .05 in one cell: bm25 vs hybrid recall@10,
at .063 at margin 0 and .039 at margin 0.01. At n = 50 the same cell reaches .106. Small,
skewed samples are where the bootstrap percentile interval is too liberal.

**Naive threshold.** A rule of "fail if the mean fell by more than 0.02" false-fails 12–36%
of the time at these sample sizes. That is the main reason the gate uses an interval rather
than a fixed drop.

**Bootstrap vs randomization.** The randomization test rarely false-fails (≤ .033 under
sign-flip), and its rate does not change with the margin. A randomization fail needs p < .05,
which at n = 60 already implies a mean delta well beyond −0.02. It is also less powerful: for
a drop of −0.061 nDCG@10 at n = 60 it detects .22 against the bootstrap's .59. Part of the
bootstrap's extra power comes from being slightly liberal on sparse, skewed deltas, as the
centred null shows. The gate keeps the bootstrap as its test, with the margin below as the
correction.

## 4. Power: injected regressions

The hybrid+rerank baseline was degraded on a chosen fraction of queries. Metrics were then
recomputed with the production metric code, and the paired deltas were resampled at n.

- **drop:** every relevant passage in the top 10 moves to just below rank 10. This is a
  "lost the answer" failure.
- **demote:** the highest-ranked relevant passage moves down 3 places. This is a "still found
  it, ranked it worse" failure. It barely changes recall@10, so only nDCG@10 is reported for
  it.

**Golden dev, detection rate of the bootstrap rule**

| Injected change | Effect on full set | n = 60, margin 0 | n = 60, margin 0.01 | n = 42, margin 0.01 |
|---|---|---|---|---|
| drop, 5% of queries | −0.042 nDCG@10 | .35 | .18 | .16 |
| drop, 7% | −0.061 nDCG@10 | .60 | .60 | .34 |
| drop, 10% | −0.090 nDCG@10 | .86 | .78 | .63 |
| drop, 15% | −0.127 nDCG@10 | .99 | .98 | .85 |
| drop, 10% | −0.100 recall@10 | .83 | .83 | .60 |
| drop, 15% | −0.150 recall@10 | .98 | .98 | .93 |
| demote, 10% | −0.037 nDCG@10 | .85 | .42 | .23 |
| demote, 15% | −0.035 nDCG@10 | .99 | .50 | .29 |
| demote, 20% | −0.067 nDCG@10 | 1.00 | .92 | .79 |

**SciFact, nDCG@10 drop, margin 0.01**

| Effect | n = 50 | n = 70 | n = 100 | n = 300 |
|---|---|---|---|---|
| −0.051 | .29 | .41 | .56 | 1.00 |
| −0.079 | .64 | .78 | .87 | 1.00 |
| −0.114 | .86 | .98 | .99 | 1.00 |

### Minimum detectable effect (80% power, margin 0.01)

| Setting | nDCG@10 | recall@10 |
|---|---|---|
| Golden dev, n = 60 | about −0.09 (drop pattern) | about −0.10, i.e. 6 of 60 queries losing their passage |
| Golden holdout, n = 42 | about −0.12 | about −0.13 |
| SciFact, n = 70 | about −0.08 | about −0.09 |

Regressions smaller than these will usually pass the gate. The golden set is small enough
that it guards against large failures: a broken index, a wrong model, a bad tokenizer or
fusion setting. It does not guard against tuning-sized changes. A change that ranks the
answer two or three places lower on a tenth of the queries (about −0.04 nDCG@10) is caught
less than half the time.

## 5. Policy and the rule behind it

**Rule:** choose the smallest margin from {0, 0.01, 0.02} such that, at the gated n = 60:
- the sign-flip false-fail rate is at most 0.05 for every pair and metric, and
- the centred false-fail rate is at most 0.05 wherever the centred null is meaningful (at
  least 10 non-zero deltas).

The same margin is used for both metrics so that one number is reported.

| Margin | Worst sign-flip rate | Worst meaningful centred rate | Result |
|---|---|---|---|
| 0 | .045 | .062 (bm25 vs hybrid recall@10), .058 (hybrid vs rerank nDCG@10) | fails the rule |
| **0.01** | **.028** | **.033** | **chosen** |

A margin of 0.01 also covers float differences between the Windows baseline and Linux CI.
Without one, a few queries shifting in the same direction by rounding could put the upper
end of the interval just below zero. It costs power against small "demote" regressions; see
the table above.

`policies/default.yaml` therefore sets the following for both ndcg@10 and recall@10:
- margin 0.01
- alpha 0.05
- the bootstrap test
- 10,000 resamples
- seed 0

Checked locally against the golden baseline (hybrid+rerank, c0a52453):
- `bad_config` (BM25, b = 0, k = 3) fails both rules. The upper end of the interval is
  −0.126 for nDCG@10 and −0.179 for recall@10, well past −0.01.
- `golden_candidate` passes with a delta of zero.

## 6. Open items

- **Float differences between Windows and Linux** were not recorded. The passing CI run (the
  same config on Linux, compared with the Windows baseline) shows only that they stayed within
  the 0.01 margin. Recording its per-query deltas is a next step.
- **The golden queries were written by one author**, with one verifier. The variance measured
  here is sampling variance over those queries; it does not cover what a different author
  would have asked.
