import json
from pathlib import Path

from evalforge.errors import RunExistsError, RunNotFoundError
from evalforge.schema import RunRecord


class RunStore:
    def __init__(self, root: Path = Path("runs")) -> None:
        self.root = Path(root)

    def _path(self, run_id: str) -> Path:
        return self.root / f"{run_id[:16]}.json"

    def save(self, record: RunRecord) -> Path:
        path = self._path(record.run_id)
        if path.exists():
            raise RunExistsError(str(path))
        self.root.mkdir(parents=True, exist_ok=True)
        text = json.dumps(record.model_dump(mode="json"), indent=2, ensure_ascii=False)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
        return path

    @staticmethod
    def load_file(path: Path) -> RunRecord:
        return RunRecord.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def list(self) -> list[RunRecord]:
        if not self.root.exists():
            return []
        runs = [self.load_file(p) for p in sorted(self.root.glob("*.json"))]
        return sorted(runs, key=lambda r: (r.created_at, r.run_id))

    def get(self, run_id_or_prefix: str) -> RunRecord:
        if not run_id_or_prefix:
            raise RunNotFoundError("empty run id")
        hits = [r for r in self.list() if r.run_id.startswith(run_id_or_prefix)]
        if not hits:
            raise RunNotFoundError(run_id_or_prefix)
        if len(hits) > 1:
            raise RunNotFoundError(f"ambiguous run id prefix: {run_id_or_prefix}")
        return hits[0]
