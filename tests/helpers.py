from evalforge.schema import (
    CodeInfo,
    DatasetHashes,
    EnvInfo,
    QueryResult,
    RetrieverConfig,
    RunConfig,
    RunRecord,
    ScoredDoc,
    compute_run_id,
    config_hash,
)


def make_record(
    values: dict[str, float],
    metric: str = "ndcg@10",
    k: int = 10,
    dataset: str = "ds",
    dirty: bool = False,
    categories: dict[str, str] | None = None,
    name: str = "r",
) -> RunRecord:
    cfg = RunConfig(
        name=name,
        dataset_dir="d",
        dataset_name="x",
        k=k,
        metrics=[metric],
        retriever=RetrieverConfig(type="bm25"),
    )
    ch = config_hash(cfg)
    hashes = DatasetHashes(corpus="c", queries="q", qrels="r", combined=dataset)
    cats = categories or {}
    per = [
        QueryResult(
            query_id=q,
            category=cats.get(q, "lookup"),
            ranking=[ScoredDoc(doc_id=f"d{i}", score=1.0 - 0.1 * i) for i in range(3)],
            metrics={metric: v},
            latency_ms=1.0,
        )
        for q, v in sorted(values.items())
    ]
    mean = sum(values.values()) / len(values)
    return RunRecord(
        run_id=compute_run_id(dataset, ch, f"{name}{k}"),
        created_at="2026-01-01T00:00:00+00:00",
        config=cfg,
        config_hash=ch,
        dataset_hashes=hashes,
        code=CodeInfo(commit="abc", dirty=dirty),
        env=EnvInfo(python="3", platform="p", cpu="c", ram_gb=1.0, packages={}),
        index_build_s=0.0,
        per_query=per,
        aggregate={metric: mean},
        aggregate_by_category={},
        latency_p50_ms=1.0,
        latency_p95_ms=1.0,
        exclusions=[],
    )
