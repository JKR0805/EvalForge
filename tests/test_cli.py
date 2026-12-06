import json
from pathlib import Path

import pytest
import yaml
from conftest import FIXTURE
from fakes import StubRetriever
from typer.testing import CliRunner

from evalforge.cli import app
from evalforge.retrievers.factory import register_retriever, unregister_all

GOOD = {"q1": ["d1", "d2"], "q2": ["d4"], "q3": ["d6"]}
BAD = {"q1": ["d9"], "q2": ["d9"], "q3": ["d9"]}
runner = CliRunner()


@pytest.fixture(autouse=True)
def stub_factory():  # type: ignore[no-untyped-def]
    register_retriever("bm25", lambda cfg: StubRetriever(cfg.params["rankings"]))
    yield
    unregister_all()


def write_cfg(path: Path, name: str, rankings: dict[str, list[str]]) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "name": name,
                "dataset_dir": str(FIXTURE),
                "dataset_name": "tiny",
                "k": 3,
                "metrics": ["ndcg@3", "recall@3"],
                "retriever": {"type": "bm25", "params": {"rankings": rankings}},
            }
        )
    )
    return path


POLICY = {"n_resamples": 300, "rules": [{"metric": "ndcg@3", "mode": "detect_regression"}]}


def run_cfg(cfg: Path, runs: Path) -> str:
    r = runner.invoke(app, ["run", str(cfg), "--runs-dir", str(runs)])
    assert r.exit_code == 0, r.output
    return next(ln for ln in r.output.splitlines() if ln.startswith("run_id=")).split("=")[1]


def test_gate_exit_codes(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    good = run_cfg(write_cfg(tmp_path / "g.yaml", "good", GOOD), runs)
    bad = run_cfg(write_cfg(tmp_path / "b.yaml", "bad", BAD), runs)
    pol = tmp_path / "p.yaml"
    pol.write_text(yaml.safe_dump(POLICY))
    out = tmp_path / "r.md"
    base = ["gate", good[:12]]
    r = runner.invoke(
        app, [*base, bad[:12], "--policy", str(pol), "--runs-dir", str(runs), "--out", str(out)]
    )
    assert r.exit_code == 1 and "FAIL" in out.read_text()
    r = runner.invoke(
        app, [*base, good[:12], "--policy", str(pol), "--runs-dir", str(runs), "--out", str(out)]
    )
    assert r.exit_code == 0 and "PASS" in out.read_text()
    r = runner.invoke(app, [*base, "nope", "--policy", str(pol), "--runs-dir", str(runs)])
    assert r.exit_code == 2


def test_validate_list_compare(tmp_path: Path) -> None:
    r = runner.invoke(app, ["dataset", "validate", str(FIXTURE), "--name", "tiny"])
    assert r.exit_code == 0 and "documents=9" in r.output
    r = runner.invoke(app, ["dataset", "validate", str(tmp_path), "--name", "x"])
    assert r.exit_code != 0
    runs = tmp_path / "runs"
    a = run_cfg(write_cfg(tmp_path / "g.yaml", "good", GOOD), runs)
    b = run_cfg(write_cfg(tmp_path / "b.yaml", "bad", BAD), runs)
    assert "good" in runner.invoke(app, ["runs", "list", "--runs-dir", str(runs)]).output
    out = tmp_path / "c.md"
    r = runner.invoke(app, ["compare", a[:10], b[:10], "--runs-dir", str(runs), "--out", str(out)])
    assert r.exit_code == 0 and out.exists()
    # baseline given as a file path
    f = next(runs.glob(f"{a[:16]}.json"))
    r = runner.invoke(app, ["compare", str(f), b[:10], "--runs-dir", str(runs), "--out", str(out)])
    assert r.exit_code == 0
    assert json.loads(f.read_text())["run_id"] == a
