"""Build data/golden/corpus.jsonl from pinned Wikipedia revisions.

    python scripts/build_golden_corpus.py            # fetch (cached) + chunk + verify manifest
    python scripts/build_golden_corpus.py --offline  # rebuild from data/golden/_raw only

Each article is fetched at a fixed revision id (data/golden/MANIFEST.csv) as rendered HTML,
cached under data/golden/_raw/ (git-ignored), and its SHA-256 checked against the manifest
once recorded. Prose, lists, tables and the infobox are kept in reading order; references,
edit links, navigation boxes and back-matter sections are dropped. Passages are cut within a
section at about TARGET_WORDS words; a table becomes its own passage(s), each row written as
"header: value; ..." with the header repeated in every piece.

Passage ids are <slug>-s<section>-p<piece> (both zero-padded), so the same revision always
yields the same ids. Requires lxml and requests (extra: golden).
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import requests
from lxml import html as lh

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "golden"
API = "https://en.wikipedia.org/w/api.php"
UA = "EvalForge-golden-builder/0.1 (evaluation dataset research)"
TARGET_WORDS = 180
MAX_WORDS = 260
SKIP_SECTIONS = {
    "references",
    "external links",
    "see also",
    "further reading",
    "notes",
    "bibliography",
    "sources",
    "citations",
    "footnotes",
    "notes and references",
    "general and cited references",
}
DROP_XPATH = (
    "//sup[contains(@class,'reference')] | //span[contains(@class,'mw-editsection')]"
    " | //div[contains(@class,'navbox')] | //table[contains(@class,'navbox')]"
    " | //div[contains(@class,'reflist')] | //style | //script"
    " | //div[contains(@class,'hatnote')] | //table[contains(@class,'sidebar')]"
    " | //table[contains(@class,'ambox')] | //div[contains(@class,'thumb')]"
    " | //figure | //span[contains(@class,'mw-cite-backlink')] | //sup[contains(@class,'noprint')]"
    " | //div[contains(@class,'shortdescription')] | //span[@class='mwe-math-mathml-inline']"
    " | //div[contains(@class,'mw-references-wrap')]"
)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace(" ", " ")).strip()


def fetch(revid: int, raw: Path) -> bytes:
    path = raw / f"{revid}.html"
    if path.exists():
        return path.read_bytes()
    for attempt in range(6):
        time.sleep(3 if attempt == 0 else 15 * attempt)  # stay well under API rate limits
        r = requests.get(
            API,
            params={
                "action": "parse",
                "oldid": revid,
                "prop": "text",
                "format": "json",
                "formatversion": 2,
                "disableeditsection": 1,
            },
            headers={"User-Agent": UA},
            timeout=60,
        )
        if r.status_code != 429:
            break
    r.raise_for_status()
    body = r.json()["parse"]["text"].encode("utf-8")
    raw.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return body


def table_rows(t: lh.HtmlElement) -> tuple[str, list[str]]:
    cap = t.find("caption")
    caption = norm(cap.text_content()) if cap is not None else ""
    rows = t.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr")
    header: list[str] = []
    out: list[str] = []
    for tr in rows:
        cells = tr.xpath("./th | ./td")
        texts = [norm(c.text_content()) for c in cells]
        if not any(texts):
            continue
        if not header and all(c.tag == "th" for c in cells) and len(cells) > 1:
            header = texts
            continue
        if header and len(texts) == len(header):
            out.append(
                "; ".join(f"{h}: {v}" if h else v for h, v in zip(header, texts, strict=True) if v)
            )
        else:
            out.append(" | ".join(x for x in texts if x))
    return caption, out


def blocks(root: lh.HtmlElement) -> list[tuple[str, str, str]]:
    """(section, kind, text) in reading order. kind is prose or table."""
    for el in root.xpath(DROP_XPATH):
        el.drop_tree()
    section = "Introduction"
    skipping = False
    out: list[tuple[str, str, str]] = []
    body = root.xpath("//div[contains(@class,'mw-parser-output')]")
    container = body[0] if body else root
    for el in container.iterchildren():
        tag = el.tag if isinstance(el.tag, str) else ""
        heading = el if tag in {"h2", "h3", "h4"} else None
        if tag == "div" and "mw-heading" in (el.get("class") or ""):
            hs = el.xpath("./h2 | ./h3 | ./h4")
            heading = hs[0] if hs else None
        if heading is not None:
            name = norm(heading.text_content())
            if heading.tag == "h2":
                skipping = name.lower() in SKIP_SECTIONS
                section = name
            elif not skipping:
                section = f"{section.split(' / ')[0]} / {name}"
            continue
        if skipping:
            continue
        if tag == "table" and (
            "wikitable" in (el.get("class") or "") or "infobox" in (el.get("class") or "")
        ):
            caption, rows = table_rows(el)
            if "infobox" in (el.get("class") or ""):
                caption = caption or "Infobox"
            if rows:
                out.append((section, "table", json.dumps([caption, rows])))
        elif tag == "p":
            t = norm(el.text_content())
            if t:
                out.append((section, "prose", t))
        elif tag in {"ul", "ol", "dl"}:
            items = [norm(li.text_content()) for li in el.xpath("./li | ./dt | ./dd")]
            t = " ".join(f"- {x}" for x in items if x)
            if t:
                out.append((section, "prose", t))
    return out


def _flush(buf: list[str], pieces: list[str]) -> None:
    if buf:
        pieces.append(" ".join(buf))
        buf.clear()


def chunk(
    title: str,
    slug: str,
    bl: list[tuple[str, str, str]],
    target: int = TARGET_WORDS,
    max_words: int = MAX_WORDS,
) -> list[dict[str, str]]:
    sections: list[str] = []
    for s, _, _ in bl:
        if s not in sections:
            sections.append(s)
    out: list[dict[str, str]] = []
    for si, sec in enumerate(sections):
        pieces: list[str] = []
        buf: list[str] = []

        for s, kind, text in bl:
            if s != sec:
                continue
            if kind == "table":
                _flush(buf, pieces)
                caption, rows = json.loads(text)
                head = f"Table: {caption}." if caption else "Table."
                cur: list[str] = []
                for r in rows:
                    if cur and len(" ".join(cur + [r]).split()) > max_words:
                        pieces.append(head + " " + " ".join(cur))
                        cur = []
                    cur.append(r if r.endswith(".") else r + ".")
                if cur:
                    pieces.append(head + " " + " ".join(cur))
                continue
            words = text.split()
            while len(words) > max_words:  # very long paragraph: split at sentence ends
                cut = target
                for j in range(target, min(len(words), max_words)):
                    if words[j - 1].endswith((".", "?", "!")):
                        cut = j
                        break
                _flush(buf, pieces)
                pieces.append(" ".join(words[:cut]))
                words = words[cut:]
            if buf and len(" ".join(buf).split()) + len(words) > target:
                _flush(buf, pieces)
            buf.append(" ".join(words))
        _flush(buf, pieces)
        for pi, p in enumerate(pieces):
            out.append(
                {"doc_id": f"{slug}-s{si:02d}-p{pi:02d}", "title": f"{title} — {sec}", "text": p}
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--target-words", type=int, default=TARGET_WORDS)
    ap.add_argument("--max-words", type=int, default=MAX_WORDS)
    ap.add_argument("--out", type=Path, default=GOLDEN / "corpus.jsonl", help="for ablations")
    a = ap.parse_args()
    manifest = GOLDEN / "MANIFEST.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    raw = GOLDEN / "_raw"
    corpus: list[dict[str, str]] = []
    changed = False
    for r in rows:
        revid = int(r["revision_id"])
        if a.offline and not (raw / f"{revid}.html").exists():
            sys.exit(f"missing cached revision {revid}")
        body = fetch(revid, raw)
        digest = hashlib.sha256(body).hexdigest()
        if r["html_sha256"] and r["html_sha256"] != digest:
            sys.exit(
                f"{r['slug']}: html sha256 {digest} does not match manifest {r['html_sha256']}"
            )
        if not r["html_sha256"]:
            r["html_sha256"], changed = digest, True
        bl = blocks(lh.fromstring(body.decode("utf-8")))
        docs = chunk(r["title"], r["slug"], bl, a.target_words, a.max_words)
        url = f"https://en.wikipedia.org/w/index.php?oldid={revid}"
        for d in docs:
            corpus.append({**d, "source_url": url, "source_sha256": digest})
        print(
            f"{r['slug']}: {len(docs)} passages, {sum(len(d['text'].split()) for d in docs)} words"
        )
    if changed:
        with manifest.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    ids = [d["doc_id"] for d in corpus]
    assert len(ids) == len(set(ids)), "duplicate passage ids"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        for d in corpus:
            f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{len(corpus)} passages written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
