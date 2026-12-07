"""Variance study for the EvalForge gate (IMPLEMENTATION_PLAN tasks 3.1-3.4).

    python scripts/variance_study.py --runs runs --dataset data/beir/scifact --out docs/variance_study.json
    python scripts/variance_study.py --prefix golden --dataset data/golden --split dev --sizes 42 60         --out docs/variance_study_golden.json
    python scripts/variance_study.py --determinism A.json B.json

Uses the gate's own statistics (evalforge.compare.interval / randomization_p). Everything is
seeded, so a rerun on the same run records reproduces the JSON exactly.

Null (false-fail rate), two constructions from real per-query deltas between two configurations,
resampled with replacement at n queries (comparing a run with itself gives all-zero deltas,
which can never fail and says nothing about alpha):
  signflip: each resampled delta gets a random sign, i.e. which run is the baseline is decided
            by a coin per query. The deltas are symmetric with the real spread: an A/A test.
  centred:  the deltas minus their mean. Keeps any skew of the real deltas, so it is harsher
            than an A/A test; used as a stress test for small, skewed samples.

Power: the baseline run is degraded on a known fraction of queries, metrics are recomputed with
the production metric code, and the paired deltas are resampled at n queries.
  drop:   every relevant document in the top 10 is moved to just below rank 10
  demote: the highest-ranked relevant document moves down 3 places
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from evalforge.compare import interval, randomization_p
from evalforge.datasets.loader import load_dataset
from evalforge.envinfo import collect_code
from evalforge.metrics import compute_metrics
from evalforge.schema import RunRecord, ScoredDoc
from evalforge.store import RunStore

SIZES = [50, 70, 100, 300]
METRICS = ["ndcg@10", "recall@10"]
FRACTIONS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]
MARGINS = [0.0, 0.01, 0.02]
NAIVE_DROPS = [0.01, 0.02, 0.05]
ALPHA = 0.05


def latest_clean(store: RunStore, name: str) -> RunRecord:
    runs = [r for r in store.list() if r.config.name == name and not r.code.dirty]
    if not runs:
        sys.exit(f"no clean run for {name}")
    return max(runs, key=lambda r: r.created_at)


def deltas(base: RunRecord, cand: RunRecord, metric: str) -> np.ndarray[Any, Any]:
    b = {q.query_id: q.metrics[metric] for q in base.per_query}
    c = {q.query_id: q.metrics[metric] for q in cand.per_query}
    ids = sorted(set(b) & set(c))
    return np.array([c[i] - b[i] for i in ids], dtype=float)


def verdicts(d: np.ndarray[Any, Any], b: int, seed: int) -> dict[str, Any]:
    _lo, hi = interval(d, ALPHA, b, seed)
    p = randomization_p(d, b, seed)
    m = float(d.mean())
    return {"hi": hi, "p": p, "mean": m}


def fail_flags(v: dict[str, Any]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for mg in MARGINS:
        out[f"bootstrap_m{mg}"] = v["hi"] < -mg
        out[f"randomization_m{mg}"] = v["p"] < ALPHA and v["mean"] < -mg
    for x in NAIVE_DROPS:
        out[f"naive_drop{x}"] = v["mean"] < -x
    return out


def rates(
    d: np.ndarray[Any, Any],
    n: int,
    trials: int,
    b: int,
    rng: np.random.Generator,
    signflip: bool = False,
) -> dict[str, float]:
    counts: dict[str, int] = {}
    for t in range(trials):
        sample = d[rng.integers(0, d.size, size=n)]
        if signflip:
            sample = sample * rng.choice(np.array([-1.0, 1.0]), size=n)
        for k, f in fail_flags(verdicts(sample, b, t)).items():
            counts[k] = counts.get(k, 0) + int(f)
    return {k: v / trials for k, v in counts.items()}


def degrade(
    rec: RunRecord, qrels: dict[str, dict[str, int]], frac: float, kind: str, seed: int
) -> dict[str, list[ScoredDoc]]:
    rng = np.random.default_rng(seed)
    ids = sorted(q.query_id for q in rec.per_query)
    hit = set(rng.choice(ids, size=round(frac * len(ids)), replace=False).tolist())
    out: dict[str, list[ScoredDoc]] = {}
    for q in rec.per_query:
        docs = [s.doc_id for s in q.ranking]
        if q.query_id in hit:
            rel = qrels.get(q.query_id, {})
            if kind == "drop":
                top, rest = docs[:10], docs[10:]
                moved = [x for x in top if x in rel]
                keep = [x for x in top if x not in rel]
                fill = [x for x in rest if x not in rel][: len(moved)]
                remaining = [x for x in rest if x not in fill]
                # relevant docs from the top 10 now sit just below rank 10
                docs = keep + fill + moved + remaining
            else:
                first = next((i for i, x in enumerate(docs) if x in rel), None)
                if first is not None:
                    x = docs.pop(first)
                    docs.insert(min(first + 3, len(docs)), x)
        n = len(docs)
        out[q.query_id] = [ScoredDoc(doc_id=x, score=float(n - i)) for i, x in enumerate(docs)]
    return out


def determinism(a: Path, b: Path) -> None:
    ra, rb = RunStore.load_file(a), RunStore.load_file(b)
    qa = {q.query_id: q for q in ra.per_query}
    qb = {q.query_id: q for q in rb.per_query}
    same_rank = sum(
        [s.doc_id for s in qa[i].ranking] == [s.doc_id for s in qb[i].ranking] for i in qa
    )
    max_score = max(
        (
            abs(x.score - y.score)
            for i in qa
            for x, y in zip(qa[i].ranking, qb[i].ranking, strict=False)
        ),
        default=0.0,
    )
    max_metric = max(abs(qa[i].metrics[m] - qb[i].metrics[m]) for i in qa for m in qa[i].metrics)
    print(
        json.dumps(
            {
                "config": ra.config.name,
                "queries": len(qa),
                "identical_rankings": same_rank,
                "max_abs_score_diff": max_score,
                "max_abs_metric_diff": max_metric,
                "run_ids_equal": ra.run_id == rb.run_id,
            },
            indent=2,
        )
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--dataset", type=Path, default=Path("data/beir/scifact"))
    ap.add_argument("--out", type=Path, default=Path("docs/variance_study.json"))
    ap.add_argument("--null-trials", type=int, default=1000)
    ap.add_argument("--power-trials", type=int, default=400)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--prefix", default="scifact", help="config name prefix, e.g. golden")
    ap.add_argument("--split", default="test")
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--determinism", nargs=2, type=Path)
    a = ap.parse_args()
    if a.determinism:
        determinism(*a.determinism)
        return 0

    store = RunStore(a.runs)
    px = a.prefix
    names = [f"{px}-bm25", f"{px}-dense", f"{px}-hybrid", f"{px}-hybrid-rerank"]
    runs = {n: latest_clean(store, n) for n in names}
    ds = load_dataset(a.dataset, px, split=a.split)
    result: dict[str, Any] = {
        "code": collect_code().model_dump(),
        "runs": {n: r.run_id for n, r in runs.items()},
        "settings": {
            "alpha": ALPHA,
            "resamples": a.resamples,
            "null_trials": a.null_trials,
            "power_trials": a.power_trials,
            "sizes": a.sizes,
            "dataset": {"dir": str(a.dataset), "split": a.split, "combined": ds.hashes.combined},
        },
        "null": [],
        "power": [],
    }

    pairs = [
        (f"{px}-bm25", f"{px}-dense"),
        (f"{px}-bm25", f"{px}-hybrid"),
        (f"{px}-hybrid", f"{px}-hybrid-rerank"),
    ]
    rng = np.random.default_rng(0)
    for base, cand in pairs:
        for m in METRICS:
            d = deltas(runs[base], runs[cand], m)
            for null in ["signflip", "centred"]:
                for n in a.sizes:
                    r = rates(
                        d if null == "signflip" else d - d.mean(),
                        n,
                        a.null_trials,
                        a.resamples,
                        rng,
                        signflip=null == "signflip",
                    )
                    row = {
                        "null": null,
                        "pair": f"{base} vs {cand}",
                        "metric": m,
                        "n": n,
                        "delta_sd": float(d.std(ddof=1)),
                        "observed_mean_delta": float(d.mean()),
                        "false_fail": r,
                    }
                    result["null"].append(row)
                    print(
                        "null",
                        null,
                        row["pair"],
                        m,
                        n,
                        {
                            k: round(v, 3)
                            for k, v in r.items()
                            if k.endswith("m0.0") or "drop0.02" in k
                        },
                    )

    base = runs[f"{px}-hybrid-rerank"]
    for kind in ["drop", "demote"]:
        for frac in FRACTIONS:
            deg = degrade(base, ds.qrels, frac, kind, seed=int(frac * 1000))
            met = compute_metrics(ds.qrels, deg, METRICS)
            for m in METRICS:
                b = {q.query_id: q.metrics[m] for q in base.per_query}
                d = np.array([met[i][m] - b[i] for i in sorted(b)], dtype=float)
                for n in a.sizes:
                    r = rates(d, n, a.power_trials, a.resamples, rng)
                    row = {
                        "kind": kind,
                        "fraction": frac,
                        "metric": m,
                        "n": n,
                        "effect": float(d.mean()),
                        "detect": r,
                    }
                    result["power"].append(row)
                    print(
                        "power",
                        kind,
                        frac,
                        m,
                        n,
                        round(float(d.mean()), 4),
                        round(r["bootstrap_m0.0"], 3),
                    )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
