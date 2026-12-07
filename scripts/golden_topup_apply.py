"""Merge the verified label top-up into the golden dev split.

    python scripts/golden_topup_apply.py golden_review_decisions.json [--root data/golden]

The top-up judged every passage that one of the four golden configurations ranked in its top 3
for a dev question but that had no label (drafts in <root>/drafts/topup/). This script applies
the verifier's grades (drafted grade unless changed), adds every judged pair to
qrels_dev.jsonl (grade-0 rows too, so the judgement is kept), applies edited question text, and
copies the decisions file to <root>/topup_decisions.json. A raised grade without a drafted span
keeps an empty evidence span; those pairs are listed. Rejected questions stop the script: they
need a decision (rewrite or drop) before the dev split changes. The holdout is not touched.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from evalforge.datasets.loader import load_dataset


def read_jsonl(p: Path) -> list[dict]:  # type: ignore[type-arg]
    return [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:  # type: ignore[type-arg]
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("decisions", type=Path)
    ap.add_argument("--root", type=Path, default=Path("data/golden"))
    a = ap.parse_args()
    root = a.root
    dec = json.loads(a.decisions.read_text(encoding="utf-8"))
    if not dec.get("reviewer", "").strip():
        sys.exit("decisions file has no reviewer name")
    draft_q = read_jsonl(root / "drafts" / "topup" / "queries_review.jsonl")
    draft_r = read_jsonl(root / "drafts" / "topup" / "qrels_review.jsonl")
    d = dec["decisions"]
    todo = [
        q["query_id"] for q in draft_q if d.get(q["query_id"], {}).get("decision", "todo") == "todo"
    ]
    if todo:
        sys.exit(f"{len(todo)} questions not yet reviewed: {', '.join(todo[:10])}")
    rejected = [q["query_id"] for q in draft_q if d[q["query_id"]]["decision"] == "reject"]
    if rejected:
        sys.exit(f"rejected questions need a decision before merging: {rejected}")

    corpus = {r["doc_id"]: r for r in read_jsonl(root / "corpus.jsonl")}
    qrels = read_jsonl(root / "qrels_dev.jsonl")
    have = {(r["query_id"], r["doc_id"]) for r in qrels}
    added, changed, no_span = 0, [], []
    for r in draft_r:
        key = (r["query_id"], r["doc_id"])
        if key in have:
            sys.exit(f"{key} is already labelled")
        g = int(d[r["query_id"]]["grades"].get(r["doc_id"], r["grade"]))
        span = r["evidence_span"] if g > 0 else ""
        if g != r["grade"]:
            changed.append(f"{key[0]} {key[1]} {r['grade']}->{g}")
        if g > 0 and not span:
            no_span.append(f"{key[0]} {key[1]}")
        if span and span not in corpus[r["doc_id"]]["text"]:
            sys.exit(f"{key}: evidence span not found in passage")
        qrels.append({"query_id": key[0], "doc_id": key[1], "grade": g, "evidence_span": span})
        added += 1

    queries = read_jsonl(root / "queries_dev.jsonl")
    edited = []
    for q in queries:
        new = d.get(q["query_id"], {}).get("text", q["text"]).strip()
        if new != q["text"]:
            edited.append(q["query_id"])
            q["text"] = new
    qrels.sort(key=lambda r: (r["query_id"], -r["grade"], r["doc_id"]))
    write_jsonl(root / "qrels_dev.jsonl", qrels)
    write_jsonl(root / "queries_dev.jsonl", queries)
    shutil.copy(a.decisions, root / "topup_decisions.json")

    ds = load_dataset(root, "golden", split="dev")
    pos = sum(1 for r in qrels if r["grade"] > 0)
    print(f"reviewer {dec['reviewer']}: added {added} judged pairs; positives now {pos}")
    print(f"grades changed from draft: {changed or 'none'}")
    print(f"raised without a span: {no_span or 'none'}; questions edited: {edited or 'none'}")
    print(f"dev judged queries {len(ds.qrels)}; combined {ds.hashes.combined}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
