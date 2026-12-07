"""Apply the verifier's decisions, split 70/50 by category, and seal the holdout.

    python scripts/golden_finalize.py golden_review_decisions.json [--root data/golden]

Inputs: <root>/drafts/{queries_review,qrels_review}.jsonl and the JSON exported by the review
page. Rejected rows (and unanswerable rows where the verifier found the answer) are dropped;
accepted and fixed rows take the verifier's question text and grades. Every positive evidence
span must still occur in its passage. If a category has more accepted rows than its target
share of 120, the extra rows are dropped by a seeded draw; if it has fewer, the script stops
and says how many more are needed.

Outputs: <root>/queries_dev.jsonl and qrels_dev.jsonl (committed), <root>/holdout/ with
corpus.jsonl, queries_holdout.jsonl and qrels_holdout.jsonl (git-ignored), then seals the
holdout (<root>/holdout.sha256, <root>/holdout_access.log).
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

from evalforge.datasets.loader import load_dataset
from evalforge.datasets.sealed import seal

TARGET = {"lookup": 30, "paraphrase": 24, "table": 24, "multi_passage": 24, "unanswerable": 18}
DEV_TOTAL = 70
SEED = 20261207


def read_jsonl(p: Path) -> list[dict]:  # type: ignore[type-arg]
    return [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:  # type: ignore[type-arg]
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def dev_counts(n_by_cat: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder allocation of `total` dev rows in proportion to category sizes."""
    n = sum(n_by_cat.values())
    raw = {c: k * total / n for c, k in n_by_cat.items()}
    out = {c: int(v) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: (-(raw[c] - out[c]), c))[: total - sum(out.values())]:
        out[c] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("decisions", type=Path)
    ap.add_argument("--root", type=Path, default=Path("data/golden"))
    a = ap.parse_args()
    root = a.root
    dec = json.loads(a.decisions.read_text(encoding="utf-8"))
    reviewer = dec["reviewer"].strip()
    if not reviewer:
        sys.exit("decisions file has no reviewer name")
    corpus = {r["doc_id"]: r for r in read_jsonl(root / "corpus.jsonl")}
    queries = read_jsonl(root / "drafts" / "queries_review.jsonl")
    qrels = read_jsonl(root / "drafts" / "qrels_review.jsonl")

    todo = [
        q["query_id"]
        for q in queries
        if dec["decisions"].get(q["query_id"], {}).get("decision", "todo") == "todo"
    ]
    if todo:
        sys.exit(f"{len(todo)} questions not yet reviewed: {', '.join(todo[:10])}")

    kept: list[dict] = []  # type: ignore[type-arg]
    dropped: list[str] = []
    for q in queries:
        d = dec["decisions"][q["query_id"]]
        if d["decision"] == "reject" or (q["category"] == "unanswerable" and d["answer_found_in"]):
            dropped.append(q["query_id"])
            continue
        note = f"verified_by={reviewer}; decision={d['decision']}"
        if d.get("note"):
            note += f"; reviewer_note={d['note']}"
        if q.get("notes"):
            note += f"; drafter_note={q['notes']}"
        kept.append({**q, "text": d["text"].strip(), "notes": note})
    kept_ids = {q["query_id"] for q in kept}

    final_qrels = []
    for r in qrels:
        if r["query_id"] not in kept_ids:
            continue
        g = dec["decisions"][r["query_id"]]["grades"].get(r["doc_id"], r["grade"])
        r = {**r, "grade": int(g)}
        if r["grade"] > 0 and r["evidence_span"] not in corpus[r["doc_id"]]["text"]:
            sys.exit(f"{r['query_id']} {r['doc_id']}: evidence span not found in passage")
        final_qrels.append(r)
    no_pos = [
        q["query_id"]
        for q in kept
        if q["category"] != "unanswerable"
        and not any(r["query_id"] == q["query_id"] and r["grade"] > 0 for r in final_qrels)
    ]
    if no_pos:
        sys.exit(f"answerable questions left without a relevant passage: {no_pos}")

    rng = random.Random(SEED)
    by_cat: dict[str, list[dict]] = {}  # type: ignore[type-arg]
    for q in kept:
        by_cat.setdefault(q["category"], []).append(q)
    short = {
        c: TARGET[c] - len(by_cat.get(c, [])) for c in TARGET if len(by_cat.get(c, [])) < TARGET[c]
    }
    if short:
        sys.exit(f"not enough accepted questions; still needed per category: {short}")
    final: list[dict] = []  # type: ignore[type-arg]
    for c, n in TARGET.items():
        rows = sorted(by_cat[c], key=lambda q: q["query_id"])
        if len(rows) > n:
            surplus = set(rng.sample([q["query_id"] for q in rows], len(rows) - n))
            dropped += sorted(surplus)
            rows = [q for q in rows if q["query_id"] not in surplus]
        final += rows

    counts = dev_counts(TARGET, DEV_TOTAL)
    dev, hold = [], []
    for c in TARGET:
        rows = sorted((q for q in final if q["category"] == c), key=lambda q: q["query_id"])
        rng.shuffle(rows)
        dev += rows[: counts[c]]
        hold += rows[counts[c] :]
    dev_ids, hold_ids = {q["query_id"] for q in dev}, {q["query_id"] for q in hold}
    by_id = lambda rows: sorted(rows, key=lambda r: r["query_id"])
    write_jsonl(root / "queries_dev.jsonl", by_id(dev))
    write_jsonl(root / "qrels_dev.jsonl", [r for r in final_qrels if r["query_id"] in dev_ids])
    hdir = root / "holdout"
    hdir.mkdir(exist_ok=True)
    shutil.copy(root / "corpus.jsonl", hdir / "corpus.jsonl")
    write_jsonl(hdir / "queries_holdout.jsonl", by_id(hold))
    write_jsonl(hdir / "qrels_holdout.jsonl", [r for r in final_qrels if r["query_id"] in hold_ids])

    dds = load_dataset(root, "golden", split="dev")
    hds = load_dataset(hdir, "golden", split="holdout")
    seal(hdir, hds.hashes.combined)
    cats = lambda rows: {c: sum(q["category"] == c for q in rows) for c in TARGET}
    print(
        f"reviewer {reviewer}: kept {len(final)}, dropped {len(dropped)} ({', '.join(sorted(dropped))})"
    )
    print(f"dev {len(dev)} {cats(dev)}; judged queries {len(dds.qrels)}")
    print(f"holdout {len(hold)} {cats(hold)}; judged queries {len(hds.qrels)}")
    print(f"dev combined {dds.hashes.combined}\nholdout sealed {hds.hashes.combined}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
