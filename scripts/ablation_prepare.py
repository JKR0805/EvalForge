"""Prepare the dev-only ablations (IMPLEMENTATION_PLAN task 6.1).

    python scripts/ablation_prepare.py

Chunking: rebuilds the golden corpus from the cached Wikipedia revisions at half and double
the default passage size, into data/ablations/chunk<target>/ (git-ignored, deterministic).
Relevance labels move with the verified evidence: a new passage gets a query's grade when it
contains that query's evidence span from the same article. A span that a new boundary cuts in
two is matched by its first and last eight words, and both passages get the grade; these are
counted and reported. Unjudged (grade 0) labels are dropped: they do not change any metric.
Only the dev split is used. The holdout is not read.

Embeddings: two other sentence-transformers models replace all-MiniLM-L6-v2 on the default
corpus, alone and inside the hybrid.

Writes configs/ablations/*.yaml and prints the label mapping summary.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

GOLDEN = Path("data/golden")
OUT = Path("data/ablations")
CONFIGS = Path("configs/ablations")
CHUNKS = {"chunk90": (90, 130), "chunk360": (360, 520)}  # default is 180 / 260
MINILM = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
EMBEDDINGS = {
    "multiqa": (
        "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
        "b207367332321f8e44f96e224ef15bc607f4dbf0",
    ),
    "mpnet": (
        "sentence-transformers/all-mpnet-base-v2",
        "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    ),
}
RERANK = ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a")
METRICS = ["recall@10", "recall@100", "precision@10", "mrr@10", "ndcg@10", "map"]


def read_jsonl(p: Path) -> list[dict]:  # type: ignore[type-arg]
    return [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:  # type: ignore[type-arg]
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def article(doc_id: str) -> str:
    return doc_id.rsplit("-s", 1)[0]


def map_qrels(corpus: list[dict], qrels: list[dict]) -> tuple[list[dict], dict[str, int]]:  # type: ignore[type-arg]
    by_art: dict[str, list[dict]] = {}  # type: ignore[type-arg]
    for d in corpus:
        by_art.setdefault(article(d["doc_id"]), []).append(d)
    best: dict[tuple[str, str], tuple[int, str]] = {}
    stats = {"labels": 0, "whole": 0, "split": 0, "lost": 0}
    for r in qrels:
        if r["grade"] <= 0:
            continue
        stats["labels"] += 1
        span, docs = r["evidence_span"], by_art[article(r["doc_id"])]
        hits = [d for d in docs if span in d["text"]]
        if hits:
            stats["whole"] += 1
        else:
            w = span.split()
            head, tail = " ".join(w[:8]), " ".join(w[-8:])
            hits = [d for d in docs if head in d["text"] or tail in d["text"]]
            stats["split" if hits else "lost"] += 1
        for d in hits:
            key = (r["query_id"], d["doc_id"])
            if key not in best or best[key][0] < r["grade"]:
                best[key] = (r["grade"], span)
    rows = [
        {"query_id": q, "doc_id": d, "grade": g, "evidence_span": s}
        for (q, d), (g, s) in sorted(best.items())
    ]
    return rows, stats


def retr(kind: str, model: tuple[str, str]) -> dict:  # type: ignore[type-arg]
    bm25 = {"type": "bm25", "params": {"k1": 1.5, "b": 0.75}}
    dense = {"type": "dense", "params": {"model_name": model[0], "revision": model[1]}}
    hybrid = {"type": "hybrid", "params": {"rrf_k": 60, "depth": 100}, "inner": [bm25, dense]}
    if kind == "bm25":
        return bm25
    if kind == "dense":
        return dense
    if kind == "hybrid":
        return hybrid
    rr = {"top_n": 50, "model_name": RERANK[0], "revision": RERANK[1]}
    return {"type": "rerank", "params": rr, "inner": [hybrid]}


def config(name: str, dataset_dir: Path, kind: str, model: tuple[str, str] = MINILM) -> None:
    cfg = {
        "name": name,
        "dataset_dir": dataset_dir.as_posix(),
        "dataset_name": "golden",
        "dataset_revision": "local",
        "split": "dev",
        "k": 100,
        "metrics": METRICS,
        "seed": 0,
        "retriever": retr(kind, model),
    }
    CONFIGS.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False, width=120)
    (CONFIGS / f"{name}.yaml").write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    queries = GOLDEN / "queries_dev.jsonl"
    qrels = read_jsonl(GOLDEN / "qrels_dev.jsonl")
    for name, (target, mx) in CHUNKS.items():
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "scripts/build_golden_corpus.py", "--offline"]
        cmd += ["--target-words", str(target), "--max-words", str(mx)]
        subprocess.run([*cmd, "--out", str(d / "corpus.jsonl")], check=True, capture_output=True)
        corpus = read_jsonl(d / "corpus.jsonl")
        rows, stats = map_qrels(corpus, qrels)
        write_jsonl(d / "qrels_dev.jsonl", rows)
        shutil.copy(queries, d / "queries_dev.jsonl")
        words = sum(len(x["text"].split()) for x in corpus) / len(corpus)
        print(f"{name}: {len(corpus)} passages, mean {words:.0f} words; labels {stats}")
        for kind in ["bm25", "dense", "hybrid", "hybrid_rerank"]:
            config(f"abl-{name}-{kind.replace('_', '-')}", d, kind)
    for name, model in EMBEDDINGS.items():
        for kind in ["dense", "hybrid", "hybrid_rerank"]:
            config(f"abl-{name}-{kind.replace('_', '-')}", GOLDEN, kind, model)
    print(f"configs in {CONFIGS}: {len(list(CONFIGS.glob('*.yaml')))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
