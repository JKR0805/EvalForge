from collections.abc import Sequence
from typing import Protocol

from evalforge.schema import CorpusDoc, Query, ScoredDoc


class Retriever(Protocol):
    name: str

    def build(self, corpus: Sequence[CorpusDoc]) -> None: ...

    def search(self, queries: Sequence[Query], k: int) -> dict[str, list[ScoredDoc]]:
        """Per query: sorted by descending score then ascending doc_id; length <= k."""
        ...


def sort_scored(pairs: list[tuple[str, float]], k: int) -> list[ScoredDoc]:
    pairs = sorted(pairs, key=lambda p: (-p[1], p[0]))[:k]
    return [ScoredDoc(doc_id=d, score=float(s)) for d, s in pairs]
