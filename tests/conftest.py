from pathlib import Path

import pytest

from evalforge.datasets.loader import load_dataset
from evalforge.schema import Dataset, ScoredDoc

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "tiny"

RANKINGS = {"q1": ["d3", "d1", "d2"], "q2": ["d4", "d5"], "q3": ["d7", "d8", "d9"]}


def as_run(rankings: dict[str, list[str]]) -> dict[str, list[ScoredDoc]]:
    return {
        q: [ScoredDoc(doc_id=d, score=1.0 - 0.1 * i) for i, d in enumerate(ds)]
        for q, ds in rankings.items()
    }


@pytest.fixture
def tiny() -> Dataset:
    return load_dataset(FIXTURE, "tiny")


@pytest.fixture(autouse=True)
def clean_code(monkeypatch: pytest.MonkeyPatch) -> None:
    from evalforge.schema import CodeInfo

    monkeypatch.setattr(
        "evalforge.runner.collect_code", lambda: CodeInfo(commit="abc", dirty=False)
    )
