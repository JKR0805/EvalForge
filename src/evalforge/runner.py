import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from evalforge.datasets.loader import load_dataset
from evalforge.datasets.sealed import guard
from evalforge.envinfo import collect_code, collect_env
from evalforge.errors import RunNotFoundError
from evalforge.metrics import aggregate, compute_metrics, validate_metric_names
from evalforge.retrievers.base import Retriever
from evalforge.retrievers.factory import build_retriever
from evalforge.schema import (
    QueryResult,
    RunConfig,
    RunRecord,
    ScoredDoc,
    compute_run_id,
    config_hash,
)
from evalforge.store import RunStore


def load_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def run(
    config: RunConfig,
    store: RunStore,
    retriever: Retriever | None = None,
    allow_repeat: bool = False,
) -> RunRecord:
    validate_metric_names(config.metrics)
    ds = load_dataset(
        Path(config.dataset_dir), config.dataset_name, config.dataset_revision, config.split
    )
    code = collect_code()
    cfg_hash = config_hash(config)
    run_id = compute_run_id(ds.hashes.combined, cfg_hash, code.commit)
    try:
        return store.get(run_id)
    except RunNotFoundError:
        pass
    if config.split == "holdout":
        guard(Path(config.dataset_dir), ds.hashes.combined, config.name, allow_repeat)

    retr = retriever or build_retriever(config.retriever)
    t0 = time.perf_counter()
    retr.build(list(ds.corpus.values()))
    build_s = time.perf_counter() - t0

    scored_ids = sorted(q for q in ds.queries if q in ds.qrels)
    exclusions = [
        {"query_id": q, "reason": "no_relevant_docs"}
        for q in sorted(ds.queries)
        if q not in ds.qrels
    ]
    rankings: dict[str, list[ScoredDoc]] = {}
    latency: dict[str, float] = {}
    for qid in scored_ids:
        t = time.perf_counter()
        res = retr.search([ds.queries[qid]], config.k)
        latency[qid] = (time.perf_counter() - t) * 1000
        rankings[qid] = res.get(qid, [])[: config.k]

    per_q_metrics = compute_metrics(ds.qrels, rankings, config.metrics)
    overall, by_cat = aggregate(per_q_metrics, ds.queries)
    lat = list(latency.values())
    record = RunRecord(
        run_id=run_id,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        config=config,
        config_hash=cfg_hash,
        dataset_hashes=ds.hashes,
        code=code,
        env=collect_env(),
        index_build_s=build_s,
        per_query=[
            QueryResult(
                query_id=q,
                category=ds.queries[q].category,
                ranking=rankings[q],
                metrics=per_q_metrics[q],
                latency_ms=latency[q],
            )
            for q in scored_ids
        ],
        aggregate=overall,
        aggregate_by_category=by_cat,
        latency_p50_ms=float(np.percentile(lat, 50)) if lat else 0.0,
        latency_p95_ms=float(np.percentile(lat, 95)) if lat else 0.0,
        exclusions=exclusions,
    )
    store.save(record)
    return record
