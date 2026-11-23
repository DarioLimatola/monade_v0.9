"""PMC Open Access, the articles a commercial use is allowed for, from the public bucket on AWS.

    pmc get --max-mb 500        <data>/corpus/pmc/en/<PMCID>.txt.zst

Since August 2026 the full texts of PMC are served by the PMC Cloud Service: the bucket
`pmc-oa-opendata` is world-readable over plain HTTPS, no account needed. Every article version
has a JSON metadata object with its licence (`license_code`) and the address of its plain text
(`text_url`). Only CC0, CC BY, CC BY-SA and CC BY-ND are taken (commercial use allowed).

Polite and resumable: one request at a time, a pause between requests, the listing position
saved in `state.json`, articles already taken skipped.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import zstandard

from . import cards, corpus
from .net import user_agent

BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
METADATA = "metadata/"
ALLOWED = {"CC0", "CC BY", "CC BY-SA", "CC BY-ND"}
PAUSE = 0.1  # seconds between requests: at most 10 per second
_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent()})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def https(s3_url: str) -> str:
    """`s3://pmc-oa-opendata/PMC1.1/PMC1.1.txt?md5=…` → its HTTPS address."""
    path = s3_url.split("?", 1)[0].removeprefix("s3://pmc-oa-opendata/")
    return f"{BUCKET}/{path}"


def listing(xml: bytes) -> tuple[list[str], list[str], str | None]:
    """Keys, common prefixes and the next continuation token of a ListObjectsV2 answer."""
    root = ET.fromstring(xml)
    keys = [e.text or "" for e in root.findall("s3:Contents/s3:Key", _NS)]
    prefixes = [e.text or "" for e in root.findall("s3:CommonPrefixes/s3:Prefix", _NS)]
    token = root.findtext("s3:NextContinuationToken", default=None, namespaces=_NS)
    return keys, prefixes, token


def list_url(prefix: str, token: str | None = None, delimiter: str | None = None) -> str:
    q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    if token:
        q["continuation-token"] = token
    if delimiter:
        q["delimiter"] = delimiter
    return f"{BUCKET}/?{urllib.parse.urlencode(q)}"


def get(
    out: Path,
    max_mb: int,
    fetch: Callable[[str], bytes] = _get,
    progress: Callable[[str], None] = print,
    pause: float = PAUSE,
) -> dict:
    """Takes articles until `max_mb` megabytes of text are in `out` (or the bucket ends)."""
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    works_path = out / "works.jsonl"
    have = {json.loads(l)["id"] for l in works_path.read_text(encoding="utf-8").splitlines()} if works_path.is_file() else set()
    total = state.get("bytes", 0)
    comp = zstandard.ZstdCompressor(level=10)
    counts = {"taken": 0, "licence": 0, "no text": 0, "not prose": 0, "errors": 0}
    token = state.get("token")
    while total < max_mb << 20:
        page_token = token
        keys, prefixes, token = listing(fetch(list_url(METADATA, token)))
        time.sleep(pause)
        if not keys and not state.get("token"):
            _, top, _ = listing(fetch(list_url("", None, "/")))
            raise RuntimeError(
                "no metadata found under metadata/ in the bucket; its top folders are: "
                + ", ".join(top[:20]) + " — the layout may have changed, tell the author")
        for key in keys:
            pmcid = key.rsplit("/", 1)[-1].removesuffix(".json")
            if not key.endswith(".json") or pmcid in have:
                continue
            try:
                meta = json.loads(fetch(f"{BUCKET}/{key}"))
                time.sleep(pause)
                if meta.get("license_code") not in ALLOWED:
                    counts["licence"] += 1
                    continue
                if not meta.get("text_url"):
                    counts["no text"] += 1
                    continue
                text = corpus.clean(fetch(https(meta["text_url"])).decode("utf-8", "replace"))
                time.sleep(pause)
            except (OSError, ValueError) as e:
                counts["errors"] += 1
                progress(f"  {pmcid}: {e}")
                continue
            if corpus.why_not(text):
                counts["not prose"] += 1
                continue
            data = text.encode("utf-8")
            (out / f"{pmcid}.txt.zst").write_bytes(comp.compress(data))
            row = {"id": pmcid, "licence": meta["license_code"], "chars": len(text),
                   "title": meta.get("title", ""), "path": f"{pmcid}.txt.zst"}
            with open(works_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            have.add(pmcid)
            total += len(data)
            counts["taken"] += 1
            if counts["taken"] % 100 == 0:
                progress(f"  {counts['taken']} articles, {total >> 20} MB")
            if total >= max_mb << 20:
                break
        full = total >= max_mb << 20
        state = {"token": page_token if full else token, "bytes": total}
        state_path.write_text(json.dumps(state), encoding="utf-8")
        if not token or full:
            break
    if works_path.is_file():
        card = cards.new_card(
            name="pmc-oa-commercial",
            description="PMC Open Access articles with a licence that allows commercial use, plain text",
            source="PMC Article Datasets on AWS (bucket pmc-oa-opendata)",
            url="https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/",
            licence="per article: CC0, CC BY, CC BY-SA or CC BY-ND (field licence in works.jsonl)",
            non_commercial=False,
            languages=["en"],
            split="train",
            root=out,
            files=[works_path],
            notes="Attribution: each article keeps its licence; the list is in works.jsonl.",
        )
        cards.write(card, out / "card.json")
    counts["megabytes"] = total >> 20
    return counts
