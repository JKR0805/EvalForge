import hashlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from evalforge.schema import CorpusDoc, Query, ScoredDoc


class StubRetriever:
    name = "stub"

    def __init__(self, rankings: dict[str, list[str]]) -> None:
        self.rankings = rankings

    def build(self, corpus: Sequence[CorpusDoc]) -> None:
        pass

    def search(self, queries: Sequence[Query], k: int) -> dict[str, list[ScoredDoc]]:
        return {
            q.query_id: [
                ScoredDoc(doc_id=d, score=1.0 - 0.1 * i)
                for i, d in enumerate(self.rankings.get(q.query_id, [])[:k])
            ]
            for q in queries
        }


class HashEncoder:
    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray[Any, Any]:
        rows = []
        for t in texts:
            raw = hashlib.sha256(t.encode()).digest()
            v = np.array([b - 127.5 for b in (raw * 2)[: self.dim]], dtype=np.float32)
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows)


class StubPairScorer:
    def __init__(self, fn: Callable[[str, str], float]) -> None:
        self.fn = fn

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [self.fn(q, d) for q, d in pairs]
