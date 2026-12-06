"""All data models. Frozen, unknown fields rejected."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from evalforge.hashing import hash_obj, sha256_hex


class _M(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CorpusDoc(_M):
    doc_id: str
    title: str = ""
    text: str
    source_url: str = ""
    source_sha256: str = ""


class Query(_M):
    query_id: str
    text: str
    category: Literal[
        "lookup",
        "multi_passage",
        "paraphrase",
        "table",
        "unanswerable",
        "uncategorized",
        "text",
        "figure",
        "multi_page",
    ] = "uncategorized"
    difficulty: Annotated[int, Field(ge=1, le=3)] = 1
    author: str = ""
    notes: str = ""


class Qrel(_M):
    query_id: str
    doc_id: str
    grade: Annotated[int, Field(ge=0, le=2)]
    evidence_span: str = ""


class DatasetHashes(_M):
    corpus: str
    queries: str
    qrels: str
    combined: str

    @classmethod
    def from_parts(cls, corpus: str, queries: str, qrels: str) -> "DatasetHashes":
        combined = sha256_hex(f"{corpus}:{queries}:{qrels}".encode())
        return cls(corpus=corpus, queries=queries, qrels=qrels, combined=combined)


class Dataset(_M):
    name: str
    revision: str
    split: str
    corpus: dict[str, CorpusDoc]
    queries: dict[str, Query]
    qrels: dict[str, dict[str, int]]  # query -> doc -> grade (> 0 only)
    hashes: DatasetHashes


class ScoredDoc(_M):
    doc_id: str
    score: float


class RetrieverConfig(_M):
    type: Literal["bm25", "dense", "hybrid", "rerank"]
    params: dict[str, Any] = {}
    inner: list["RetrieverConfig"] = []


class RunConfig(_M):
    name: str
    dataset_dir: str
    dataset_name: str
    dataset_revision: str = "local"
    split: str = "dev"
    retriever: RetrieverConfig
    k: int = 100
    metrics: list[str]
    seed: int = 0


class QueryResult(_M):
    query_id: str
    category: str
    ranking: list[ScoredDoc]
    metrics: dict[str, float]
    latency_ms: float


class EnvInfo(_M):
    python: str
    platform: str
    cpu: str
    ram_gb: float
    packages: dict[str, str]


class CodeInfo(_M):
    commit: str
    dirty: bool


class RunRecord(_M):
    run_id: str
    created_at: str
    config: RunConfig
    config_hash: str
    dataset_hashes: DatasetHashes
    code: CodeInfo
    env: EnvInfo
    index_build_s: float
    per_query: list[QueryResult]
    aggregate: dict[str, float]
    aggregate_by_category: dict[str, dict[str, float]]
    latency_p50_ms: float
    latency_p95_ms: float
    exclusions: list[dict[str, str]]


class PolicyRule(_M):
    metric: str
    mode: Literal["detect_regression", "non_inferiority"] = "detect_regression"
    margin: float = 0.0
    alpha: float = 0.05
    test: Literal["bootstrap", "randomization"] = "bootstrap"
    floor: float | None = None
    category: str | None = None


class Policy(_M):
    rules: list[PolicyRule]
    n_resamples: int = 10000
    seed: int = 0


class MetricComparison(_M):
    metric: str
    category: str | None
    n: int
    mean_baseline: float
    mean_candidate: float
    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float


class RuleOutcome(_M):
    rule: PolicyRule
    passed: bool
    reason: str
    comparison: MetricComparison


class Comparison(_M):
    baseline_run_id: str
    candidate_run_id: str
    metrics: list[MetricComparison]
    worst_queries: list[dict[str, Any]]


def config_hash(config: RunConfig) -> str:
    return hash_obj(config.model_dump(mode="json"))


def compute_run_id(dataset_combined: str, cfg_hash: str, commit: str) -> str:
    return hash_obj({"dataset": dataset_combined, "config": cfg_hash, "commit": commit})
