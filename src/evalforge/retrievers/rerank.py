from collections.abc import Sequence
from typing import Protocol

from evalforge.retrievers.base import Retriever, sort_scored
from evalforge.schema import CorpusDoc, Query, ScoredDoc


class PairScorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class CrossEncoderScorer:
    def __init__(self, model_name: str, revision: str | None = None) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name, revision=revision)

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(s) for s in self._model.predict(pairs)]


class RerankRetriever:
    name = "rerank"

    def __init__(
        self,
        inner: Retriever,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n: int = 50,
        scorer: PairScorer | None = None,
        revision: str | None = None,
    ) -> None:
        self.inner, self.model_name, self.top_n, self._scorer = inner, model_name, top_n, scorer
        self.revision = revision
        self._text: dict[str, str] = {}

    def build(self, corpus: Sequence[CorpusDoc]) -> None:
        self.inner.build(corpus)
        self._text = {d.doc_id: f"{d.title} {d.text}".strip() for d in corpus}

    def search(self, queries: Sequence[Query], k: int) -> dict[str, list[ScoredDoc]]:
        if self._scorer is None:
            self._scorer = CrossEncoderScorer(self.model_name, self.revision)
        base = self.inner.search(queries, self.top_n)
        out: dict[str, list[ScoredDoc]] = {}
        for q in queries:
            cand = base.get(q.query_id, [])[: self.top_n]
            scores = (
                self._scorer.score([(q.text, self._text[c.doc_id]) for c in cand]) if cand else []
            )
            out[q.query_id] = sort_scored(
                [(c.doc_id, s) for c, s in zip(cand, scores, strict=True)], k
            )
        return out
