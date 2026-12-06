from collections.abc import Callable

from evalforge.errors import ConfigError
from evalforge.retrievers.base import Retriever
from evalforge.schema import RetrieverConfig

_REGISTRY: dict[str, Callable[[RetrieverConfig], Retriever]] = {}


def register_retriever(type_name: str, constructor: Callable[[RetrieverConfig], Retriever]) -> None:
    """Override a retriever type (used by tests)."""
    _REGISTRY[type_name] = constructor


def unregister_all() -> None:
    _REGISTRY.clear()


def build_retriever(cfg: RetrieverConfig) -> Retriever:
    if cfg.type in _REGISTRY:
        return _REGISTRY[cfg.type](cfg)
    if cfg.type == "bm25":
        from evalforge.retrievers.bm25 import BM25Retriever

        return BM25Retriever(**cfg.params)
    if cfg.type == "dense":
        from evalforge.retrievers.dense import DenseRetriever

        return DenseRetriever(**cfg.params)
    if cfg.type == "hybrid":
        if len(cfg.inner) < 2:
            raise ConfigError("hybrid requires at least 2 inner retrievers")
        from evalforge.retrievers.hybrid import HybridRetriever

        return HybridRetriever([build_retriever(c) for c in cfg.inner], **cfg.params)
    if len(cfg.inner) != 1:
        raise ConfigError("rerank requires exactly 1 inner retriever")
    from evalforge.retrievers.rerank import RerankRetriever

    return RerankRetriever(build_retriever(cfg.inner[0]), **cfg.params)
