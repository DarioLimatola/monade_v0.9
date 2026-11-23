"""The corpus: every work of a Wikimedia dump as one clean text file, read by the mind.

    corpus build --project wikisource --lang it      <data>/corpus/wikisource/it/<work>.txt.zst

From a CirrusSearch dump (`dump get`) it takes every page of the main namespace, groups the
pages of one work (Wikisource: the root title and its chapters `Work/Chapter`; Wikipedia: one
article = one work), cleans the text, removes what is not text and removes duplicates —
exact and near — before the mind ever splits training from validation (council 23: a copy in
training and one in validation would make the bench lie). The dump is read once, streaming;
pages are spread over shards on disk, so memory stays small even for the English dump.

Beside the texts: `works.jsonl` (one line per kept work: id, title, Wikidata item, characters,
licence, path), `report.json` (what was removed and why) and `card.json` (the dataset card).
The originals are never touched: the corpus can always be rebuilt from the dumps.
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
import unicodedata
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

import blake3
import zstandard

from . import cards

#: Shards of pass 1 (pages of one work always land in the same shard).
SHARDS = 64
#: A work shorter than this (characters) is an index, a list of versions or a fragment.
MIN_CHARS = 2000
#: Share of letters among the characters that are not spaces, below which it is not prose.
MIN_LETTERS = 0.70
#: Near duplicates: bottom-k sketch of word 5-grams in the first characters of a work.
SKETCH = 16
SKETCH_CHARS = 20_000
NEAR_SHARED = 8
#: A sketch value shared by more works than this is boilerplate, not evidence.
COMMON = 50

LICENCES = {
    "wikisource": "public domain or free licence (Wikisource policy); transcription CC BY-SA 4.0",
    "wikipedia": "CC BY-SA 4.0 (Wikipedia), attribution required",
}

_SPACES = re.compile(r"[ \t  -​　]+")
_CONTROL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]")
_WORD = re.compile(r"\w+")


def clean(text: str) -> str:
    """Unicode NFC, one kind of line end, no control characters, single spaces."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    out = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def letters_share(text: str) -> float:
    visible = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in visible) / len(visible) if visible else 0.0


def why_not(text: str) -> str | None:
    """Why a work is not kept as text (None: it is kept)."""
    if len(text) < MIN_CHARS:
        return "short"
    if letters_share(text) < MIN_LETTERS:
        return "not prose"
    return None


def sketch(text: str) -> list[int]:
    """The SKETCH smallest CRC32 of the word 5-grams at the start of a work."""
    words = _WORD.findall(text[:SKETCH_CHARS].lower())
    grams = {zlib.crc32(" ".join(words[i : i + 5]).encode("utf-8")) for i in range(max(0, len(words) - 4))}
    return sorted(grams)[:SKETCH]


def near_duplicates(works: list[tuple[str, int, list[int]]]) -> set[str]:
    """Ids to drop: of two works sharing at least NEAR_SHARED sketch values, the shorter goes."""
    by_value: dict[int, list[int]] = defaultdict(list)
    for i, (_, _, sk) in enumerate(works):
        for v in sk:
            by_value[v].append(i)
    shared: dict[tuple[int, int], int] = defaultdict(int)
    for members in by_value.values():
        if 1 < len(members) <= COMMON:
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    shared[(members[a], members[b])] += 1
    drop: set[str] = set()
    for (a, b), n in sorted(shared.items()):
        if n >= NEAR_SHARED:
            (ia, ca, _), (ib, cb, _) = works[a], works[b]
            if ia in drop or ib in drop:
                continue
            drop.add(ib if (ca, ib) >= (cb, ia) else ia)
    return drop


def _natural(title: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", title)]


def work_id(root: str, item: str | None) -> str:
    """A file name safe on every system: the Wikidata item, or a hash of the title."""
    if item and re.fullmatch(r"Q\d+", item):
        return item
    return "h" + blake3.blake3(root.encode("utf-8")).hexdigest()[:16]


def pages(dump_file: Path) -> Iterator[dict]:
    """Pages of the main namespace of a CirrusSearch dump (an action line, then the page)."""
    with gzip.open(dump_file, "rt", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            if "index" in doc or "create" in doc:
                continue
            if doc.get("namespace", 0) == 0 and doc.get("title"):
                yield doc


def build(
    dump_file: Path,
    out: Path,
    project: str,
    lang: str,
    seen: set[str] | None = None,
    progress: Callable[[str], None] = print,
) -> dict:
    """Builds `out` (the folder of one project and language) from a dump. `seen` holds the
    hashes of texts already kept elsewhere (other languages, other projects): exact copies
    across the whole corpus are dropped too. Returns the report."""
    seen = seen if seen is not None else set()
    tmp = out / ".build"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    report = {"project": project, "lang": lang, "dump": dump_file.name, "pages": 0,
              "works_seen": 0, "kept": 0, "chars_kept": 0,
              "removed": {"short": 0, "not prose": 0, "exact duplicate": 0, "near duplicate": 0}}

    # Pass 1: pages to shards (by root title), compressed.
    # One compressor per shard: a compressor shared by several streams mixes their frames.
    raws = [open(tmp / f"shard-{i:02d}.zst", "wb") for i in range(SHARDS)]
    writers = [zstandard.ZstdCompressor(level=1).stream_writer(r) for r in raws]
    try:
        for doc in pages(dump_file):
            title = doc["title"]
            root = title.split("/")[0] if project == "wikisource" else title
            row = {"root": root, "title": title, "item": doc.get("wikibase_item"), "text": doc.get("text") or ""}
            k = zlib.crc32(root.encode("utf-8")) % SHARDS
            writers[k].write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            report["pages"] += 1
            if report["pages"] % 50_000 == 0:
                progress(f"  {report['pages']} pages read")
    finally:
        for w in writers:
            w.close()
        for r in raws:
            r.close()

    # Pass 2: works, cleaned and checked, written; sketches kept for pass 3.
    out.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    sketches: list[tuple[str, int, list[int]]] = []
    dec = zstandard.ZstdDecompressor()
    wcomp = zstandard.ZstdCompressor(level=10)
    for i in range(SHARDS):
        groups: dict[str, list[dict]] = defaultdict(list)
        with open(tmp / f"shard-{i:02d}.zst", "rb") as f:
            # Split on "\n" only: splitlines() also cuts at U+2028, U+0085 and other separators,
            # which json.dumps leaves inside strings (the Italian dump has them).
            for line in dec.stream_reader(f).read().decode("utf-8").split("\n"):
                if not line:
                    continue
                row = json.loads(line)
                groups[row["root"]].append(row)
        for root in sorted(groups):
            rows = sorted(groups[root], key=lambda r: (r["title"] != root, _natural(r["title"])))
            report["works_seen"] += 1
            text = clean("\n\n".join(r["text"] for r in rows))
            why = why_not(text)
            if why:
                report["removed"][why] += 1
                continue
            h = blake3.blake3(text.encode("utf-8")).hexdigest()
            if h in seen:  # already kept in another folder of the corpus
                report["removed"]["exact duplicate"] += 1
                continue
            item = next((r["item"] for r in rows if r["title"] == root and r["item"]), None)
            wid = work_id(root, item)
            path = out / f"{wid}.txt.zst"
            if path.exists():
                wid = work_id(root, None)
                path = out / f"{wid}.txt.zst"
            path.write_bytes(wcomp.compress(text.encode("utf-8")))
            kept.append({"id": wid, "title": root, "item": item, "chars": len(text), "pages": len(rows),
                         "blake3": h, "licence": LICENCES.get(project, "see the source"),
                         "path": path.name})
            sketches.append((wid, len(text), sketch(text)))
        progress(f"  shard {i + 1}/{SHARDS}: {len(kept)} works kept so far")
    shutil.rmtree(tmp)

    # Pass 3: exact copies inside this dump (the work with a Wikidata item, then the first title,
    # stays), then near duplicates (editions of the same work, re-uploads).
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for w in kept:
        by_hash[w["blake3"]].append(w)
    exact: set[str] = set()
    for group in by_hash.values():
        group.sort(key=lambda w: (w["item"] is None, w["title"]))
        exact.update(w["id"] for w in group[1:])
    for w in kept:
        if w["id"] in exact:
            (out / w["path"]).unlink(missing_ok=True)
    kept = [w for w in kept if w["id"] not in exact]
    seen.update(by_hash)
    report["removed"]["exact duplicate"] += len(exact)
    sketches = [x for x in sketches if x[0] not in exact]
    drop = near_duplicates(sketches)
    for w in kept:
        if w["id"] in drop:
            (out / w["path"]).unlink(missing_ok=True)
    kept = [w for w in kept if w["id"] not in drop]
    report["removed"]["near duplicate"] = len(drop)
    report["kept"] = len(kept)
    report["chars_kept"] = sum(w["chars"] for w in kept)

    with open(out / "works.jsonl", "w", encoding="utf-8") as f:
        for w in kept:
            f.write(json.dumps(w, ensure_ascii=False, sort_keys=True) + "\n")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if kept:
        card = cards.new_card(
            name=f"{project}-{lang}",
            description=f"Every work of {lang}.{project} (main namespace), cleaned and deduplicated",
            source=f"Wikimedia CirrusSearch dump {dump_file.name}",
            url="https://dumps.wikimedia.org/other/cirrussearch/",
            licence=LICENCES.get(project, "see the source"),
            non_commercial=False,
            languages=[lang],
            split="train",
            root=out,
            files=[out / "works.jsonl", out / "report.json"],
            notes="Splits are decided by the mind (BLAKE3 of the path, modulo 10); one file per work in works.jsonl.",
        )
        cards.write(card, out / "card.json")
    return report


def summary(report: dict) -> str:
    r = report["removed"]
    return (f"{report['project']} {report['lang']}: {report['pages']} pages, {report['works_seen']} works; "
            f"kept {report['kept']} ({report['chars_kept'] / 1e6:.1f} M characters); removed: "
            f"{r['short']} short, {r['not prose']} not prose, {r['exact duplicate']} exact duplicates, "
            f"{r['near duplicate']} near duplicates")
