import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from evalforge.retrievers.base import sort_scored
from evalforge.schema import CorpusDoc, Query, ScoredDoc

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._ids: list[str] = []
        self._bm25: BM25Okapi | None = None

    def build(self, corpus: Sequence[CorpusDoc]) -> None:
        docs = sorted(corpus, key=lambda d: d.doc_id)
        self._ids = [d.doc_id for d in docs]
        self._bm25 = BM25Okapi(
            [tokenize(f"{d.title} {d.text}") for d in docs], k1=self.k1, b=self.b
        )

    def search(self, queries: Sequence[Query], k: int) -> dict[str, list[ScoredDoc]]:
        assert self._bm25 is not None, "build() first"
        out: dict[str, list[ScoredDoc]] = {}
        for q in queries:
            toks = tokenize(q.text)
            if not toks:
                out[q.query_id] = []
                continue
            scores = self._bm25.get_scores(toks)
            out[q.query_id] = sort_scored(list(zip(self._ids, scores.tolist(), strict=True)), k)
        return out
