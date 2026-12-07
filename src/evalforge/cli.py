from pathlib import Path
from typing import Annotated

import typer

from evalforge.errors import EvalForgeError
from evalforge.schema import RunRecord

app = typer.Typer(no_args_is_help=True, add_completion=False)
dataset_app = typer.Typer(no_args_is_help=True)
runs_app = typer.Typer(no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")
app.add_typer(runs_app, name="runs")

RunsDir = Annotated[Path, typer.Option(help="Run store directory.")]


def _fail(e: Exception) -> typer.Exit:
    typer.echo(f"error: {e}", err=True)
    return typer.Exit(2)


def _resolve(ref: str, runs_dir: Path) -> RunRecord:
    from evalforge.store import RunStore

    p = Path(ref)
    return RunStore.load_file(p) if p.is_file() else RunStore(runs_dir).get(ref)


@dataset_app.command("validate")
def dataset_validate(
    directory: Path, name: Annotated[str, typer.Option(help="Dataset name.")], split: str = "dev"
) -> None:
    from evalforge.datasets.loader import load_dataset

    try:
        ds = load_dataset(directory, name, split=split)
    except EvalForgeError as e:
        raise _fail(e) from e
    typer.echo(f"documents={len(ds.corpus)} queries={len(ds.queries)} judged={len(ds.qrels)}")
    typer.echo(f"corpus={ds.hashes.corpus}\nqueries={ds.hashes.queries}")
    typer.echo(f"qrels={ds.hashes.qrels}\ncombined={ds.hashes.combined}")


@dataset_app.command("seal")
def dataset_seal(directory: Path, name: Annotated[str, typer.Option(help="Dataset name.")]) -> None:
    """Seal DIRECTORY (split 'holdout'): write holdout.sha256 and start the access log."""
    from evalforge.datasets.loader import load_dataset
    from evalforge.datasets.sealed import seal

    try:
        ds = load_dataset(directory, name, split="holdout")
        path = seal(directory, ds.hashes.combined)
    except EvalForgeError as e:
        raise _fail(e) from e
    typer.echo(f"sealed {directory} as {ds.hashes.combined} in {path}")


@app.command()
def run(
    config: Path,
    runs_dir: RunsDir = Path("runs"),
    allow_repeat: Annotated[
        bool, typer.Option(help="Allow a second holdout evaluation of this config (logged).")
    ] = False,
) -> None:
    from evalforge.runner import load_config
    from evalforge.runner import run as do_run
    from evalforge.store import RunStore

    try:
        rec = do_run(load_config(config), RunStore(runs_dir), allow_repeat=allow_repeat)
    except EvalForgeError as e:
        raise _fail(e) from e
    typer.echo(f"run_id={rec.run_id}")
    for m, v in sorted(rec.aggregate.items()):
        typer.echo(f"  {m:<14} {v:.4f}")
    typer.echo(f"  latency p50={rec.latency_p50_ms:.1f}ms p95={rec.latency_p95_ms:.1f}ms")


@runs_app.command("list")
def runs_list(runs_dir: RunsDir = Path("runs")) -> None:
    from evalforge.store import RunStore

    for r in RunStore(runs_dir).list():
        first = next(iter(sorted(r.aggregate.items())), ("-", 0.0))
        typer.echo(
            f"{r.run_id[:12]}  {r.config.name:<28} {r.created_at}  {first[0]}={first[1]:.4f}"
        )


@app.command()
def compare(
    base: str,
    cand: str,
    metrics: str = "",
    out: Path = Path("report.md"),
    runs_dir: RunsDir = Path("runs"),
) -> None:
    from evalforge.compare import compare as do_compare
    from evalforge.report import render_markdown

    try:
        b, c = _resolve(base, runs_dir), _resolve(cand, runs_dir)
        ms = [m for m in metrics.split(",") if m] or b.config.metrics
        cmp = do_compare(b, c, ms)
    except EvalForgeError as e:
        raise _fail(e) from e
    out.write_text(render_markdown(b, c, cmp), encoding="utf-8", newline="\n")
    typer.echo(f"wrote {out}")


@app.command()
def gate(
    base: str,
    cand: str,
    policy: Annotated[Path, typer.Option(help="Policy YAML.")],
    out: Path = Path("report.md"),
    allow_dirty_baseline: bool = False,
    runs_dir: RunsDir = Path("runs"),
) -> None:
    from evalforge.compare import compare as do_compare
    from evalforge.gate import evaluate_policy, load_policy
    from evalforge.report import render_markdown

    try:
        b, c = _resolve(base, runs_dir), _resolve(cand, runs_dir)
        pol = load_policy(policy)
        ok, outcomes = evaluate_policy(pol, b, c, allow_dirty_baseline)
        metrics = list(dict.fromkeys(o.rule.metric for o in outcomes)) or b.config.metrics
        cmp = do_compare(b, c, metrics, pol.n_resamples, pol.seed)
    except EvalForgeError as e:
        raise _fail(e) from e
    out.write_text(render_markdown(b, c, cmp, outcomes), encoding="utf-8", newline="\n")
    typer.echo(f"{'PASS' if ok else 'FAIL'}: report at {out}")
    for o in outcomes:
        typer.echo(f"  {'ok  ' if o.passed else 'FAIL'} {o.reason}")
    raise typer.Exit(0 if ok else 1)
