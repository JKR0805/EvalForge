from pathlib import Path

import pytest
from fakes import HashEncoder, StubPairScorer, StubRetriever

from evalforge.errors import ConfigError
from evalforge.retrievers.bm25 import BM25Retriever
from evalforge.retrievers.dense import DenseRetriever
from evalforge.retrievers.factory import build_retriever
from evalforge.retrievers.hybrid import HybridRetriever
from evalforge.retrievers.rerank import RerankRetriever
from evalforge.schema import CorpusDoc, Query, RetrieverConfig


def q(text: str, qid: str = "q") -> Query:
    return Query(query_id=qid, text=text)


CORPUS = [
    CorpusDoc(doc_id="b", text="apples and oranges"),
    CorpusDoc(doc_id="a", text="apples and oranges"),
    CorpusDoc(doc_id="c", text="torque specification for valves"),
    CorpusDoc(doc_id="d", text="grease for bearings"),
]


def test_bm25_exact_match_empty_and_ties() -> None:
    r = BM25Retriever()
    r.build(CORPUS)
    assert r.search([q("torque valves")], 3)["q"][0].doc_id == "c"
    assert r.search([q("!!!")], 3)["q"] == []
    tied = r.search([q("apples")], 4)["q"]
    assert [x.doc_id for x in tied[:2]] == ["a", "b"] and tied[0].score == tied[1].score


def test_hybrid_rrf_ordering() -> None:
    a = StubRetriever({"q": ["a", "b", "c"]})
    b = StubRetriever({"q": ["b", "a", "d"]})
    out = HybridRetriever([a, b], rrf_k=60).search([q("x")], 10)["q"]
    assert [x.doc_id for x in out] == ["a", "b", "c", "d"]
    assert out[0].score == out[1].score


def test_rerank_reverses_and_drops() -> None:
    inner = StubRetriever({"q": ["a", "b", "c", "d"]})
    rank = {"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0}
    scorer = StubPairScorer(lambda query, doc: -rank[doc.strip()])
    docs = [CorpusDoc(doc_id=d, text=d) for d in "abcd"]
    r = RerankRetriever(inner, top_n=3, scorer=scorer)
    r.build(docs)
    assert [x.doc_id for x in r.search([q("x")], 10)["q"]] == ["c", "b", "a"]  # d dropped


def test_dense_with_hash_encoder_caches(tmp_path: Path) -> None:
    r = DenseRetriever(cache_dir=tmp_path, encoder=HashEncoder())
    r.build(CORPUS)
    top = r.search([q("grease for bearings")], 1)["q"][0]
    assert top.doc_id == "d"
    assert len(list(tmp_path.glob("*.npy"))) == 1
    again = DenseRetriever(cache_dir=tmp_path, encoder=HashEncoder())
    again.build(CORPUS)  # loads from cache
    assert again.search([q("grease for bearings")], 1)["q"][0].doc_id == "d"


def test_factory_validation() -> None:
    with pytest.raises(ConfigError):
        build_retriever(RetrieverConfig(type="hybrid", inner=[RetrieverConfig(type="bm25")]))
    with pytest.raises(ConfigError):
        build_retriever(RetrieverConfig(type="rerank"))
