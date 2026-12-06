import json
import shutil
from pathlib import Path

import pytest
from conftest import FIXTURE

from evalforge.datasets.loader import load_dataset
from evalforge.errors import DanglingQrelError, DuplicateIdError, SchemaError


def copy(tmp_path: Path) -> Path:
    d = tmp_path / "ds"
    shutil.copytree(FIXTURE, d)
    return d


def append(path: Path, row: dict[str, object] | str) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write((row if isinstance(row, str) else json.dumps(row)) + "\n")


def test_fixture_loads() -> None:
    ds = load_dataset(FIXTURE, "tiny")
    assert len(ds.corpus) == 9 and len(ds.queries) == 3
    assert ds.qrels["q1"] == {"d1": 2, "d2": 1}
    assert len(ds.hashes.combined) == 64


def test_duplicate_doc(tmp_path: Path) -> None:
    d = copy(tmp_path)
    append(d / "corpus.jsonl", {"doc_id": "d1", "text": "x"})
    with pytest.raises(DuplicateIdError):
        load_dataset(d, "t")


def test_dangling_qrel(tmp_path: Path) -> None:
    d = copy(tmp_path)
    append(d / "qrels.jsonl", {"query_id": "q1", "doc_id": "nope", "grade": 1})
    with pytest.raises(DanglingQrelError):
        load_dataset(d, "t")


def test_malformed_line_has_number(tmp_path: Path) -> None:
    d = copy(tmp_path)
    append(d / "queries.jsonl", "{not json")
    with pytest.raises(SchemaError, match=r"queries\.jsonl:4"):
        load_dataset(d, "t")


def test_grade_zero_dropped(tmp_path: Path) -> None:
    d = copy(tmp_path)
    append(d / "qrels.jsonl", {"query_id": "q2", "doc_id": "d5", "grade": 0})
    assert "d5" not in load_dataset(d, "t").qrels["q2"]
