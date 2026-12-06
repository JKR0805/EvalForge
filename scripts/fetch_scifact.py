"""Download SciFact (BEIR), convert it, print counts and hashes, and verify a recorded hash.

The BEIR zip URL carries no revision, so the data is pinned by the SHA-256 of the converted
dataset recorded in DATA_LICENSES.md (line: ``scifact-combined-sha256: <hex>``).
"""

import argparse
import hashlib
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

from evalforge.datasets.beir import convert_beir
from evalforge.datasets.loader import load_dataset

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    ap.add_argument("--dst", type=Path, default=ROOT / "data" / "beir" / "scifact")
    ap.add_argument("--split", default="test")
    ap.add_argument("--licenses", type=Path, default=ROOT / "DATA_LICENSES.md")
    a = ap.parse_args()

    raw = a.dst.parent / "_raw"
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / "scifact.zip"
    if not zpath.exists():
        print(f"downloading {a.url}")
        urllib.request.urlretrieve(a.url, zpath)  # noqa: S310
    print(f"zip sha256: {hashlib.sha256(zpath.read_bytes()).hexdigest()}")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)
    convert_beir(raw / "scifact", a.dst, a.split)

    ds = load_dataset(a.dst, "scifact", split=a.split)
    print(f"documents={len(ds.corpus)} queries={len(ds.queries)} judged={len(ds.qrels)}")
    print(f"corpus={ds.hashes.corpus}\nqueries={ds.hashes.queries}\nqrels={ds.hashes.qrels}")
    print(f"scifact-combined-sha256: {ds.hashes.combined}")

    if a.licenses.exists():
        m = re.search(r"scifact-combined-sha256:\s*([0-9a-f]{64})", a.licenses.read_text("utf-8"))
        if m and m.group(1) != ds.hashes.combined:
            print(f"HASH MISMATCH: recorded {m.group(1)}", file=sys.stderr)
            return 1
        if not m:
            print("no recorded hash in DATA_LICENSES.md yet; add the line above")
    return 0


if __name__ == "__main__":
    sys.exit(main())
