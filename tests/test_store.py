import pytest
from helpers import make_record

from evalforge.errors import RunExistsError, RunNotFoundError
from evalforge.store import RunStore


def test_save_get_prefix_and_duplicate(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = RunStore(tmp_path)
    rec = make_record({"q1": 0.5})
    path = store.save(rec)
    assert path.name == rec.run_id[:16] + ".json"
    assert store.get(rec.run_id[:8]) == rec
    with pytest.raises(RunExistsError):
        store.save(rec)
    assert store.list() == [rec]
    assert RunStore.load_file(path) == rec


def test_missing_and_ambiguous(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = RunStore(tmp_path)
    recs = [make_record({"q1": 0.5}, name=f"r{i}") for i in range(20)]
    for r in recs:
        store.save(r)
    with pytest.raises(RunNotFoundError):
        store.get("zzzz")
    firsts = [r.run_id[0] for r in recs]
    shared = next(c for c in firsts if firsts.count(c) > 1)  # pigeonhole: 20 ids, 16 digits
    with pytest.raises(RunNotFoundError, match="ambiguous"):
        store.get(shared)
