import pytest
from pydantic import ValidationError

from evalforge.schema import (
    Qrel,
    RetrieverConfig,
    RunConfig,
    compute_run_id,
    config_hash,
)


def cfg(k: int) -> RunConfig:
    return RunConfig(
        name="n",
        dataset_dir="d",
        dataset_name="x",
        k=k,
        metrics=["ndcg@10"],
        retriever=RetrieverConfig(type="bm25"),
    )


def test_extra_and_grade_rejected() -> None:
    with pytest.raises(ValidationError):
        Qrel.model_validate({"query_id": "q", "doc_id": "d", "grade": 1, "x": 1})
    with pytest.raises(ValidationError):
        Qrel(query_id="q", doc_id="d", grade=3)


def test_run_id_stable_and_sensitive() -> None:
    def rid(k: int) -> str:
        return compute_run_id("ds", config_hash(cfg(k)), "abc")

    assert rid(10) == rid(10) and rid(10) != rid(11)
