import math

from conftest import FIXTURE, RANKINGS
from fakes import StubRetriever

from evalforge.runner import load_config, run
from evalforge.schema import RetrieverConfig, RunConfig
from evalforge.store import RunStore


def cfg(k: int = 3) -> RunConfig:
    return RunConfig(
        name="t",
        dataset_dir=str(FIXTURE),
        dataset_name="tiny",
        split="dev",
        k=k,
        metrics=["recall@3", "mrr", "ndcg@3", "map"],
        retriever=RetrieverConfig(type="bm25"),
    )


def test_matches_fixture_and_rerun_returns_stored(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = RunStore(tmp_path)
    rec = run(cfg(), store, StubRetriever(RANKINGS))
    assert math.isclose(rec.aggregate["ndcg@3"], 0.55656, abs_tol=1e-4)
    assert math.isclose(rec.aggregate["map"], 0.52778, abs_tol=1e-4)
    assert [q.query_id for q in rec.per_query] == ["q1", "q2", "q3"]
    assert (
        rec.exclusions == [] and rec.aggregate_by_category["lookup"]["mrr"] == rec.aggregate["mrr"]
    )
    again = run(cfg(), store, StubRetriever({}))  # would score zero if it actually reran
    assert again == rec and len(store.list()) == 1
    assert run(cfg(2), store, StubRetriever(RANKINGS)).run_id != rec.run_id


def test_load_config_from_repo_yaml() -> None:
    from pathlib import Path

    c = load_config(Path(__file__).resolve().parents[1] / "configs" / "scifact_bm25.yaml")
    assert c.retriever.type == "bm25"
