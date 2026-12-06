from pathlib import Path

import pytest

from evalforge.hashing import hash_obj, hash_text_file


def test_key_order_and_rounding() -> None:
    assert hash_obj({"a": 1, "b": [1, 2]}) == hash_obj({"b": [1, 2], "a": 1})
    assert hash_obj({"x": 1.0000000000001}) == hash_obj({"x": 1.0})
    assert hash_obj({"t": (1, 2)}) == hash_obj({"t": [1, 2]})


def test_crlf_equal(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"x\r\ny\r\n")
    b.write_bytes(b"x\ny\n")
    assert hash_text_file(a) == hash_text_file(b)


def test_nan_raises() -> None:
    with pytest.raises(ValueError):
        hash_obj({"x": float("nan")})
    with pytest.raises(ValueError):
        hash_obj({"x": float("inf")})
