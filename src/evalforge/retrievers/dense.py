from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from evalforge.hashing import hash_obj, sha256_hex
from evalforge.schema import CorpusDoc, Query, ScoredDoc


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray[Any, Any]:
        """L2-normalised float32 rows."""
        ...


class SentenceTransformerEncoder:
    def __init__(self, model_name: str, batch_size: int = 64, revision: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, revision=revision)
        self._bs = batch_size

    def encode(self, texts: list[str]) -> np.ndarray[Any, Any]:
        return np.asarray(
            self._model.encode(
                texts, batch_size=self._bs, normalize_embeddings=True, convert_to_numpy=True
            ),
            dtype=np.float32,
        )


class DenseRetriever:
    name = "dense"

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
        cache_dir: Path = Path(".cache/emb"),
        encoder: Encoder | None = None,
        revision: str | None = None,
    ) -> None:
        self.model_name, self.batch_size, self.cache_dir = model_name, batch_size, Path(cache_dir)
        self.revision = revision
        self._encoder = encoder
        self._ids: list[str] = []
        self._emb: np.ndarray[Any, Any] | None = None

    def _enc(self) -> Encoder:
        if self._encoder is None:
            self._encoder = SentenceTransformerEncoder(
                self.model_name, self.batch_size, self.revision
            )
        return self._encoder

    def build(self, corpus: Sequence[CorpusDoc]) -> None:
        docs = sorted(corpus, key=lambda d: d.doc_id)
        self._ids = [d.doc_id for d in docs]
        texts = [f"{d.title} {d.text}".strip() for d in docs]
        key = hash_obj(
            [
                self.model_name if self.revision is None else f"{self.model_name}@{self.revision}",
                [d.doc_id + sha256_hex(t.encode()) for d, t in zip(docs, texts, strict=True)],
            ]
        )
        path = self.cache_dir / f"{key}.npy"
        if path.exists():
            self._emb = np.load(path)
            return
        self._emb = self._enc().encode(texts).astype(np.float32)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, self._emb)

    def search(self, queries: Sequence[Query], k: int) -> dict[str, list[ScoredDoc]]:
        assert self._emb is not None, "build() first"
        qs = list(queries)
        if not qs:
            return {}
        sims = self._enc().encode([q.text for q in qs]) @ self._emb.T
        order_ids = np.arange(len(self._ids))  # corpus is sorted by doc_id, so index = tie-break
        out: dict[str, list[ScoredDoc]] = {}
        for q, row in zip(qs, sims, strict=True):
            idx = np.lexsort((order_ids, -row))[:k]
            out[q.query_id] = [ScoredDoc(doc_id=self._ids[i], score=float(row[i])) for i in idx]
        return out
