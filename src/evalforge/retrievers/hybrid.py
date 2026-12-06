from collections.abc import Sequence

from evalforge.retrievers.base import Retriever, sort_scored
from evalforge.schema import CorpusDoc, Query, ScoredDoc


class HybridRetriever:
    name = "hybrid"

    def __init__(self, inner: list[Retriever], rrf_k: int = 60, depth: int = 100) -> None:
        self.inner, self.rrf_k, self.depth = inner, rrf_k, depth

    def build(self, corpus: Sequence[CorpusDoc]) -> None:
        for r in self.inner:
            r.build(corpus)

    def search(self, queries: Sequence[Query], k: int) -> dict[str, list[ScoredDoc]]:
        per = [r.search(queries, self.depth) for r in self.inner]
        out: dict[str, list[ScoredDoc]] = {}
        for q in queries:
            fused: dict[str, float] = {}
            for res in per:
                for rank, sd in enumerate(res.get(q.query_id, []), start=1):
                    fused[sd.doc_id] = fused.get(sd.doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
            # round so float summation order cannot break exact ties
            out[q.query_id] = sort_scored([(d, round(s, 12)) for d, s in fused.items()], k)
        return out
