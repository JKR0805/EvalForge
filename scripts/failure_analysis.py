"""Signals for the failure analysis (IMPLEMENTATION_PLAN task 6.3) on golden dev.

    python scripts/failure_analysis.py --out docs/failure_signals.json

Takes the latest clean run of each of the four golden configs and ranks dev queries by mean
nDCG@10 across them; the worst 30 get, per config, the rank of the first relevant passage and
the top-3 retrieved passages, plus signals used to assign a taxonomy class:
  vocab:      BM25 misses the gold in its top 10 but dense finds it (or the reverse)
  rerank:     hybrid has gold in the top 3 but the reranker pushes it lower
  section:    the top retrieved passage is from the gold article but another section
  boundary:   the evidence of a multi-passage question is split and only part is retrieved
The class itself is assigned by reading each case; the signals only point at it.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from evalforge.datasets.loader import load_dataset
from evalforge.schema import RunRecord
from evalforge.store import RunStore

CONFIGS = ["golden-bm25", "golden-dense", "golden-hybrid", "golden-hybrid-rerank"]


def latest_clean(store: RunStore, name: str) -> RunRecord:
    runs = [r for r in store.list() if r.config.name == name and not r.code.dirty]
    if not runs:
        sys.exit(f"no clean run for {name}")
    return max(runs, key=lambda r: r.created_at)


def article(doc_id: str) -> str:
    return doc_id.rsplit("-s", 1)[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--worst", type=int, default=30)
    ap.add_argument("--out", type=Path, default=Path("docs/failure_signals.json"))
    a = ap.parse_args()
    store = RunStore(a.runs)
    runs = {n: latest_clean(store, n) for n in CONFIGS}
    ds = load_dataset(Path("data/golden"), "golden", split="dev")
    queries = ds.queries
    pq = {n: {q.query_id: q for q in r.per_query} for n, r in runs.items()}
    ids = sorted(pq[CONFIGS[0]])
    mean = {i: sum(pq[n][i].metrics["ndcg@10"] for n in CONFIGS) / len(CONFIGS) for i in ids}
    worst = sorted(ids, key=lambda i: (mean[i], i))[: a.worst]
    cases: list[dict[str, Any]] = []
    for qid in worst:
        rel = {d: g for d, g in ds.qrels[qid].items() if g > 0}
        per: dict[str, Any] = {}
        for n in CONFIGS:
            ranking = [s.doc_id for s in pq[n][qid].ranking]
            first = next((i + 1 for i, d in enumerate(ranking) if d in rel), None)
            found = [d for d in rel if d in ranking[:10]]
            per[n] = {
                "ndcg@10": round(pq[n][qid].metrics["ndcg@10"], 3),
                "recall@10": round(pq[n][qid].metrics["recall@10"], 3),
                "first_rel_rank": first,
                "gold_in_top10": found,
                "top3": ranking[:3],
            }
        gold_arts = {article(d) for d in rel}
        top = per["golden-hybrid-rerank"]["top3"][0]
        q = queries[qid]
        signals = {
            "vocab": (
                (per["golden-bm25"]["first_rel_rank"] or 999) > 10
                and (per["golden-dense"]["first_rel_rank"] or 999) <= 10
            )
            or (
                (per["golden-dense"]["first_rel_rank"] or 999) > 10
                and (per["golden-bm25"]["first_rel_rank"] or 999) <= 10
            ),
            "rerank": (per["golden-hybrid"]["first_rel_rank"] or 999) <= 3
            and (per["golden-hybrid-rerank"]["first_rel_rank"] or 999) > 3,
            "section": top not in rel and article(top) in gold_arts,
            "boundary": len(rel) > 1
            and 0 < len(per["golden-hybrid-rerank"]["gold_in_top10"]) < len(rel),
        }
        cases.append(
            {
                "query_id": qid,
                "category": q.category,
                "text": q.text,
                "mean_ndcg@10": round(mean[qid], 3),
                "gold": rel,
                "signals": signals,
                "per_config": per,
            }
        )
    a.out.write_text(
        json.dumps(
            {"runs": {n: r.run_id for n, r in runs.items()}, "cases": cases},
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for c in cases:
        s = ",".join(k for k, v in c["signals"].items() if v) or "-"
        print(c["query_id"], c["category"], c["mean_ndcg@10"], s, c["text"][:70])
    return 0


if __name__ == "__main__":
    sys.exit(main())
