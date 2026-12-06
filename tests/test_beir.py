import json
from pathlib import Path

from evalforge.datasets.beir import convert_beir
from evalforge.datasets.loader import load_dataset


def test_convert_and_load(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "qrels").mkdir(parents=True)
    docs = [{"_id": "1", "title": "T1", "text": "alpha"}, {"_id": "2", "title": "", "text": "beta"}]
    qs = [{"_id": "10", "text": "alpha?"}, {"_id": "11", "text": "unjudged"}]
    (src / "corpus.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
    (src / "queries.jsonl").write_text("".join(json.dumps(d) + "\n" for d in qs))
    (src / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n10\t1\t1\n10\t2\t0\n")
    dst = tmp_path / "dst"
    convert_beir(src, dst, "test")
    ds = load_dataset(dst, "x", split="test")
    assert set(ds.queries) == {"10"} and ds.qrels == {"10": {"1": 1}} and len(ds.corpus) == 2
