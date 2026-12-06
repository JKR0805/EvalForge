"""Load, validate and hash a dataset directory."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from evalforge.errors import DanglingQrelError, DuplicateIdError, SchemaError
from evalforge.hashing import hash_text_file
from evalforge.schema import CorpusDoc, Dataset, DatasetHashes, Qrel, Query

T = TypeVar("T", bound=BaseModel)


def _read(path: Path, model: type[T]) -> list[T]:
    rows: list[T] = []
    with open(path, encoding="utf-8", newline="") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(model.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValidationError) as e:
                raise SchemaError(f"{path.name}:{n}: {e}") from e
    return rows


def _pick(directory: Path, stem: str, split: str) -> Path:
    split_file = directory / f"{stem}_{split}.jsonl"
    return split_file if split_file.exists() else directory / f"{stem}.jsonl"


def _unique(rows: list[T], key: Callable[[T], str], what: str) -> dict[str, T]:
    out: dict[str, T] = {}
    for r in rows:
        k = key(r)
        if k in out:
            raise DuplicateIdError(f"duplicate {what} id: {k}")
        out[k] = r
    return out


def load_dataset(
    directory: Path, name: str, revision: str = "local", split: str = "dev"
) -> Dataset:
    d = Path(directory)
    cpath = d / "corpus.jsonl"
    qpath = _pick(d, "queries", split)
    rpath = _pick(d, "qrels", split)
    corpus = _unique(_read(cpath, CorpusDoc), lambda r: r.doc_id, "document")
    queries = _unique(_read(qpath, Query), lambda r: r.query_id, "query")
    qrels: dict[str, dict[str, int]] = {}
    for r in _read(rpath, Qrel):
        if r.query_id not in queries:
            raise DanglingQrelError(f"qrel names unknown query {r.query_id}")
        if r.doc_id not in corpus:
            raise DanglingQrelError(f"qrel names unknown document {r.doc_id}")
        if r.grade > 0:
            qrels.setdefault(r.query_id, {})[r.doc_id] = r.grade
    hashes = DatasetHashes.from_parts(
        hash_text_file(cpath), hash_text_file(qpath), hash_text_file(rpath)
    )
    return Dataset(
        name=name,
        revision=revision,
        split=split,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        hashes=hashes,
    )
