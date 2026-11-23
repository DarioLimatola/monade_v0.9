"""Tests of the corpus builder and of the PMC reader. No network.

Run: uv run --project tools python -m unittest discover -s tools/tests
"""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import zstandard

from monade_tools import corpus, pmc

PROSE = "Nel mezzo del cammin di nostra vita mi ritrovai per una selva oscura, che la diritta via era smarrita. "


def dump(path: Path, pages: list[tuple[str, str, str | None]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i, (title, text, item) in enumerate(pages):
            f.write(json.dumps({"index": {"_id": i}}) + "\n")
            f.write(json.dumps({"title": title, "text": text, "namespace": 0, "wikibase_item": item}) + "\n")
        f.write(json.dumps({"index": {"_id": 99}}) + "\n")
        f.write(json.dumps({"title": "Autore:Dante", "text": PROSE * 40, "namespace": 102}) + "\n")


def read(p: Path) -> str:
    return zstandard.ZstdDecompressor().decompress(p.read_bytes()).decode("utf-8")


class Corpus(unittest.TestCase):
    def test_build_groups_cleans_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            other = ("Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor. " * 40)
            dump(d / "it.json.gz", [
                ("Commedia/Canto II", "Secondo canto. " + PROSE * 20, None),
                ("Commedia", "Proemio.\r\n" + PROSE * 20, "Q1"),
                ("Indice", "a b c", None),                                  # short
                ("Numeri", "1 2 3 4 5 6 7 8 9 0 " * 300, None),             # not prose
                ("Copia", "Proemio.\n" + PROSE * 20 + "\n\nSecondo canto. " + PROSE * 20, None),  # exact copy of Commedia
                ("Altra", other, "Q2"),
                ("Altra edizione", other + " Fine.", "Q3"),                # near duplicate of Altra
            ])
            out = d / "corpus" / "wikisource" / "it"
            r = corpus.build(d / "it.json.gz", out, "wikisource", "it", progress=lambda _: None)
            self.assertEqual(r["works_seen"], 6)
            self.assertEqual(r["removed"]["short"], 1)
            self.assertEqual(r["removed"]["not prose"], 1)
            self.assertEqual(r["removed"]["exact duplicate"], 1)
            self.assertEqual(r["removed"]["near duplicate"], 1)
            self.assertEqual(r["kept"], 2)
            text = read(out / "Q1.txt.zst")
            self.assertTrue(text.startswith("Proemio.\n"), text[:40])   # root page first, CRLF cleaned
            self.assertIn("Secondo canto.", text)
            works = [json.loads(l) for l in (out / "works.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sorted(w["id"] for w in works), ["Q1", "Q3"])  # the longer edition stays
            self.assertTrue((out / "card.json").is_file())
            self.assertFalse((out / ".build").exists())

    def test_many_works_through_every_shard(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            odd = "\u2028\u2029\x85\x1c\x1d\x1e\x0b\x0c"  # separators splitlines() would cut at
            dump(d / "x.json.gz", [(f"Opera {i}", f"Opera numero {i}.{odd} " + PROSE * 25 + f" Fine {i}.", f"Q{i + 1}") for i in range(200)])
            r = corpus.build(d / "x.json.gz", d / "out", "wikisource", "it", progress=lambda _: None)
            self.assertEqual(r["works_seen"], 200)
            self.assertEqual(r["kept"] + r["removed"]["near duplicate"], 200)

    def test_clean(self):
        self.assertEqual(corpus.clean("a  b\r\n\r\n\r\n\r\nc\x07"), "a b\n\nc")
        self.assertEqual(corpus.work_id("A/B:C?", None)[0], "h")


class Pmc(unittest.TestCase):
    def test_get_takes_only_allowed_licences(self):
        ns = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
        listing = (f'<ListBucketResult {ns}><Contents><Key>metadata/PMC1.1.json</Key></Contents>'
                   f'<Contents><Key>metadata/PMC2.1.json</Key></Contents></ListBucketResult>').encode()
        objects = {
            pmc.list_url(pmc.METADATA, None): listing,
            f"{pmc.BUCKET}/metadata/PMC1.1.json": json.dumps({"license_code": "CC BY", "text_url": "s3://pmc-oa-opendata/PMC1.1/PMC1.1.txt?md5=x"}).encode(),
            f"{pmc.BUCKET}/metadata/PMC2.1.json": json.dumps({"license_code": "CC BY-NC", "text_url": "s3://pmc-oa-opendata/PMC2.1/PMC2.1.txt"}).encode(),
            f"{pmc.BUCKET}/PMC1.1/PMC1.1.txt": (PROSE * 30).encode(),
        }
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "pmc"
            c = pmc.get(out, 10, fetch=lambda u: objects[u], progress=lambda _: None, pause=0)
            self.assertEqual((c["taken"], c["licence"]), (1, 1))
            self.assertIn("selva", read(out / "PMC1.1.txt.zst"))
            again = pmc.get(out, 10, fetch=lambda u: objects[u], progress=lambda _: None, pause=0)
            self.assertEqual(again["taken"], 0)


if __name__ == "__main__":
    unittest.main()
