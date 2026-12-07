"""Sealed holdout split: hash check and append-only access log.

Layout, for a dataset root such as ``data/golden``::

    data/golden/holdout/              corpus.jsonl, queries_holdout.jsonl, qrels_holdout.jsonl
                                      (kept out of version control)
    data/golden/holdout.sha256        combined dataset hash of the holdout directory (committed)
    data/golden/holdout_access.log    one JSON line per event (committed)

The runner calls :func:`guard` whenever a config uses ``split: holdout``. It refuses to run if
the files no longer match the sealed hash, and refuses a second evaluation of the same config
name unless ``allow_repeat`` is set; a repeat is logged as such. The hash proves the files were
not edited after sealing; it cannot prove nobody read them.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from evalforge.errors import SealError

SEAL_NAME = "holdout.sha256"
LOG_NAME = "holdout_access.log"


def _paths(directory: Path) -> tuple[Path, Path]:
    root = Path(directory).resolve().parent
    return root / SEAL_NAME, root / LOG_NAME


def _append(log: Path, event: dict[str, object]) -> None:
    line = json.dumps({"at": datetime.now(UTC).isoformat(timespec="seconds"), **event})
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def _events(log: Path) -> list[dict[str, object]]:
    if not log.exists():
        return []
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]


def seal(directory: Path, combined: str) -> Path:
    """Record ``combined`` as the holdout hash. Refuses to reseal."""
    seal_file, log = _paths(directory)
    if seal_file.exists():
        raise SealError(f"{seal_file} already exists; a holdout is sealed once")
    seal_file.write_text(f"{combined}  {Path(directory).name}\n", encoding="utf-8", newline="\n")
    _append(log, {"event": "sealed", "sha256": combined})
    return seal_file


def guard(directory: Path, combined: str, config_name: str, allow_repeat: bool = False) -> None:
    """Check the seal and log this access; raise SealError if not allowed."""
    seal_file, log = _paths(directory)
    if not seal_file.exists():
        raise SealError(f"no {SEAL_NAME} next to {directory}; seal the holdout first")
    expected = seal_file.read_text(encoding="utf-8").split()[0]
    if expected != combined:
        raise SealError(f"holdout files changed since sealing: {combined} != sealed {expected}")
    seen = any(e.get("event") == "loaded" and e.get("config") == config_name for e in _events(log))
    if seen and not allow_repeat:
        raise SealError(
            f"config {config_name!r} was already evaluated on the holdout; "
            "pass allow_repeat to run it again (the repeat is logged)"
        )
    _append(log, {"event": "loaded", "config": config_name, "sha256": combined, "repeat": seen})
