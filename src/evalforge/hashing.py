"""Canonical JSON and SHA-256 helpers."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _norm(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError("NaN and infinity cannot be hashed")
        return round(obj, 12)
    if isinstance(obj, dict):
        return {k: _norm(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_norm(v) for v in obj]
    return obj


def canonical_json(obj: Any) -> str:
    return json.dumps(_norm(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_obj(obj: Any) -> str:
    return sha256_hex(canonical_json(obj).encode("utf-8"))


def hash_text_file(path: Path) -> str:
    return sha256_hex(Path(path).read_bytes().replace(b"\r\n", b"\n"))
