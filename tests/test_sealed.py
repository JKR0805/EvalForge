import json
import shutil
from pathlib import Path

import pytest
from conftest import FIXTURE, RANKINGS
from fakes import StubRetriever

from evalforge.datasets.loader import load_dataset
from evalforge.datasets.sealed import LOG_NAME, SEAL_NAME, guard, seal
from evalforge.errors import SealError
from evalforge.runner import run
from evalforge.schema import RetrieverConfig, RunConfig
from evalforge.store import RunStore


def holdout_dir(tmp_path: Path) -> Path:
    d = tmp_path / "golden" / "holdout"
    d.mkdir(parents=True)
    shutil.copy(FIXTURE / "corpus.jsonl", d / "corpus.jsonl")
    shutil.copy(FIXTURE / "queries.jsonl", d / "queries_holdout.jsonl")
    shutil.copy(FIXTURE / "qrels.jsonl", d / "qrels_holdout.jsonl")
    return d


def cfg(d: Path, name: str = "h") -> RunConfig:
    return RunConfig(
        name=name,
        dataset_dir=str(d),
        dataset_name="tiny",
        split="holdout",
        k=3,
        metrics=["recall@3"],
        retriever=RetrieverConfig(type="bm25"),
    )


def log_events(d: Path) -> list[dict[str, object]]:
    return [json.loads(x) for x in (d.parent / LOG_NAME).read_text(encoding="utf-8").splitlines()]


def test_seal_then_one_logged_run_per_config(tmp_path: Path) -> None:
    d = holdout_dir(tmp_path)
    combined = load_dataset(d, "tiny", split="holdout").hashes.combined
    seal(d, combined)
    assert (d.parent / SEAL_NAME).read_text(encoding="utf-8").split()[0] == combined
    with pytest.raises(SealError, match="sealed once"):
        seal(d, combined)

    store = RunStore(tmp_path / "runs")
    run(cfg(d), store, StubRetriever(RANKINGS))
    with pytest.raises(SealError, match="already evaluated"):
        run(cfg(d), RunStore(tmp_path / "runs2"), StubRetriever(RANKINGS))
    run(cfg(d), RunStore(tmp_path / "runs3"), StubRetriever(RANKINGS), allow_repeat=True)
    events = log_events(d)
    assert [e["event"] for e in events] == ["sealed", "loaded", "loaded"]
    assert [e.get("repeat") for e in events[1:]] == [False, True]


def test_stored_record_is_returned_without_a_new_access(tmp_path: Path) -> None:
    d = holdout_dir(tmp_path)
    seal(d, load_dataset(d, "tiny", split="holdout").hashes.combined)
    store = RunStore(tmp_path / "runs")
    first = run(cfg(d), store, StubRetriever(RANKINGS))
    assert run(cfg(d), store, StubRetriever(RANKINGS)) == first
    assert len(log_events(d)) == 2


def test_edited_or_unsealed_holdout_is_refused(tmp_path: Path) -> None:
    d = holdout_dir(tmp_path)
    with pytest.raises(SealError, match="seal the holdout first"):
        run(cfg(d), RunStore(tmp_path / "runs"), StubRetriever(RANKINGS))
    seal(d, load_dataset(d, "tiny", split="holdout").hashes.combined)
    q = d / "queries_holdout.jsonl"
    q.write_text(
        q.read_text(encoding="utf-8").replace("how often", "how frequently", 1), encoding="utf-8"
    )
    with pytest.raises(SealError, match="changed since sealing"):
        guard(d, load_dataset(d, "tiny", split="holdout").hashes.combined, "h")
