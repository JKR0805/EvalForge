"""Convert BEIR files into EvalForge's dataset layout."""

import csv
import json
from pathlib import Path

from evalforge.errors import DatasetError


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def convert_beir(src_dir: Path, dst_dir: Path, split: str) -> None:
    """corpus.jsonl, queries_{split}.jsonl (only queries judged in the split), qrels_{split}.jsonl.

    BEIR ships one queries.jsonl covering every split; keeping unjudged queries would fill the
    run with thousands of "no_relevant_docs" exclusions, so they are dropped here.
    """
    src, dst = Path(src_dir), Path(dst_dir)
    qrels_path = src / "qrels" / f"{split}.tsv"
    if not qrels_path.exists():
        raise DatasetError(f"missing {qrels_path}")
    dst.mkdir(parents=True, exist_ok=True)

    corpus: list[dict[str, str]] = []
    with open(src / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                corpus.append(
                    {
                        "doc_id": str(r["_id"]),
                        "title": r.get("title", ""),
                        "text": r.get("text", ""),
                    }
                )

    qrels: list[dict[str, str | int]] = []
    with open(qrels_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.append(
                {
                    "query_id": str(row["query-id"]),
                    "doc_id": str(row["corpus-id"]),
                    "grade": int(row["score"]),
                }
            )
    judged = {str(r["query_id"]) for r in qrels}

    queries: list[dict[str, str]] = []
    with open(src / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if str(r["_id"]) in judged:
                    queries.append({"query_id": str(r["_id"]), "text": r["text"]})

    _write_jsonl(dst / "corpus.jsonl", corpus)
    _write_jsonl(dst / f"queries_{split}.jsonl", queries)
    with open(dst / f"qrels_{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in qrels)
