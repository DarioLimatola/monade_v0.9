# CONTEXT — for every helper who works on Monade

Read this first. Update it at the end of every session (section "Sessions").
Helpers change; this file stays.

## Guiding principle (the author's)

**Simplicity, elegance and recursion.** Little code, clear, repeating the same at
every scale; no superfluous abstraction; the same rule at every level.

In this code: a Monade of any size is `8^k` words, and the same word operations
(XOR, AND, popcount, Hamming, majority) work on all of them. Point 0 and the
specifications are the same thing — a readable append-only log — read and written
by the same `record` module.

## Who decides

- **The author** (the owner) designs and decides. Only he writes point 0 and the
  specifications, through `monade-run`.
- The mind may propose, never write foundations.
- The design lives in the claude.ai project "Tesseract": **structure v8** is the single
  source of truth; its technical part is copied in `docs/design/structure-v8.md`
  (with the parliament in `docs/design/parliament.md`), extended by council 24 in
  `docs/design/constitution.md` (three layers, scores, protection, self-test) and
  `docs/design/grammar.md` (8 recursive rules, planes, Logos rules), and by
  `docs/design/addresses-and-planes.md` (plane `n` at recursion `n − 1`, addresses from learned
  features, the mixer as the gate; Decided 2026-11-23, not yet implemented). The start document
  of this repository, historical, is `docs/history/monade_v0.8.md`.
  Anything not confirmed there is labelled **Proposed**.
- Wording: where a conventional technical term exists, use it (e.g. **seed**).

## Language

Code, identifiers, comments, documents: English. Conversation with the author:
Italian, brief and essential; instructions for Windows.

## Rules

1. Every kernel has a slow, obvious reference in `oracle` (tests only); the fast
   one is property-tested against it (`proptest`).
2. No `unsafe` (forbidden by lint). No floating point in `monade-core`: no
   floating-point type even in comments (checked by `cargo all`). Floating point
   will be allowed only in virtualizations, outside the core (none yet).
   Never the old name of the author in this repository: write "the author".
3. Reuse well-maintained open-source libraries where possible and efficient (a
   criterion of good programming). `monade-core` keeps few, vetted ones (today only the
   official `blake3`). `monade-run` uses `serde`, `serde_json`, `tiny_http` (Specchio), `flate2` (the gzip
   baseline), `ruzstd` (reading `.txt.zst`) and `blake3`. The Python tools in `tools/` use `blake3`; they run outside the mind.
4. Errors are values; library code never panics on bad input.
5. Every public item has documentation and a runnable example.
6. Small modules, one job each; tests next to the code.
7. Measure before optimising: no fast path without a before/after number.
8. Before every commit: `cargo all` (fmt, clippy `-D warnings`, no-float, tests in
   debug and release). CI runs the same command on Windows and Linux.
9. This repository holds only the engine and its technical design. Data lives outside
   it (`MONADE_DATA`; default `D:\monade-data`, or `C:\monade-data` without a D: drive), described by dataset cards (`docs/data-cards.md`).
10. Rust version pinned in `rust-toolchain.toml` (1.97.0): rustup uses it in this folder
    automatically. Raise it on purpose, in its own commit, after `cargo all` passes.
11. Thresholds of new checks are computed before the first run (exact formula or a
    simulation of the model, outside the repo) and written in the code with their
    expected values; each check has a control that must fail. New checks are
    appended before `foundations.read`, so the input stream of older checks, and
    their numbers, never change.

## Structure

```
crates/
  monade-core/        integers only, no unsafe, one dependency (blake3)
    src/word.rs       Word (u64), Block (8 words), XOR, AND, popcount, Hamming, majority
    src/record.rs     readable log format shared by origin and specs
    src/origin.rs     point 0: append-only log of foundations, EMPTY for now
    src/specs.rs      specifications: versioned history, locked seed
    src/size.rs       sizes 64 bits → 2 MB (powers of 8), arenas, Ref::ORIGIN
    src/space.rs      generated space (GEN): vectors from id/name + seed, BLAKE3 v1
    src/address.rs    octal address of 0.6.5 (root + base-8 path, Morton point)
    src/tally.rs      counters per bit (i8, saturating)
    src/atom.rs       v8: the atom (synapse), Tensor8, input gates, character classes
    src/vector.rs     D34: the word readings (8 atoms, vector r 1-7), Address (24 bits,
                      8 coordinates D0..D7), function 5 bits, Logos opcode | mode
    src/score.rs      v8: the score byte (255 reserved, unused … 0 deleted)
    src/scars.rs      v8: Bloom filter of deletions, two generations
    src/mix.rs        fixed hasher for the tables, log2 in Q16
    src/coder.rs      range coder (encode/decode proves the code length), Fenwick tree
    src/table.rs      v8: fixed arenas of contexts (buckets of 8, key column, contexts
                      that branch 1:8 with totals, doorkeeper, errors apart, Space-Saving
                      at the deepest level, 8 partitions)
    src/spelling.rs   spelling of units never seen; the sinks of the coding events
    src/see.rs        SEE: the escape learned per class of context (order, distinct units,
                      total); 576 cells, saved in the arena `see` (0.9.7)
    src/signature.rs  0.9.8: word signatures (plane 3, one 512-bit block), random indexing
    src/mind.rs       v8: the reading cycle (units, contexts, vote with escape and
                      exclusion, surprise, score, inheritance, sleep, prediction), the
                      coder of a text, the arenas (`Mind::ARENAS`, 8 names)
    src/mixer.rs      the octal mixer (0.9.8, T4): every order predicts each bit of the unit's
                      tag; logistic mixing, adaptive maps, integers; arena `mixer`
    src/oracle.rs     slow references + state_hash() (tests / feature `oracle`)
  monade-run/         CLI, the only writer of point 0 and specs
    src/main.rs       the commands; self-test ring 1 (the checks before `learn`, `bench`)
    src/check.rs      `check`: 18 checks (16 foundations of 0.6.5, structure.golden,
                      mind.determinism) in words and numbers
    src/runs.rs       run folders: runs/YYYYMMDD-HHMMSS/{run.json, results.jsonl}
    src/store.rs      foundations on disk (origin.txt, specs.txt)
    src/mindstore.rs  the mind on disk: mind/current.txt names gen-NNNNNN/ with
                      <arena>.arena + manifest.txt (BLAKE3 per page); atomic save, the
                      previous generation kept; a lost checkpoint is a hard error
    src/bench.rs      `bench`: splits by work; frozen-global, prequential, cold (coded and
                      decoded), plain PPM vs compressors (cold and conditional), on
                      held-out text with a fingerprint
    src/learn.rs      `learn`: the saved mind reads the training works (resumable)
    src/ppm.rs        the plain PPM baseline of `bench` (council 21)
    src/words.rs      `words`: word signatures from a corpus, nearest words, T6
    src/talk.rs       the text of a prediction: probabilities, continuation, copy indicator
    src/specchio.rs   Specchio, the interface: one page on 127.0.0.1 (Mind, Read, Predict,
                      Bench, Checks, Foundations); commands only as POST + X-Monade: 1
  xtask/              `cargo all`: every check
tools/                Python tools with uv (outside the mind): doctor, dataset cards, crawler
fuzz/                 cargo-fuzz target for the log readers (Linux, nightly)
docs/design           structure v8, constitution, grammar, addresses and planes, parliament
docs/spec             bit formats (bits-v1.md)
docs/history          documents kept as written (monade_v0.8.md)
prereg/               pre-registered experiments (v0.8-cycle.md, v0.9.7.md)
.github/workflows/ci.yml   Windows + Linux; nightly fuzzing
```

## Decisions embodied in the code

- **Point 0 as coordinate:** `Word::ZERO`, `Block::ZERO`, and `Ref::ORIGIN` (index 0
  of every arena) hold the zero Monade. v ⊕ 0 = v. Storing the zero Monade is an
  error (`SizeError::Zero`): self-binding gives point 0, and point 0 holds no data.
- **Point 0 as object:** empty. Mechanism only: append-only, ids from 1 never
  reused, no delete or modify function; a change is a new entry that amends an
  old one (chains are linear: an entry can be amended once). Fields: id, name,
  text, version, date, motive, state (active/suspended), amends.
- **Specifications:** a history, never rewritten. Genesis has two **locked**
  entries: `space.seed = 0x4d4f4e4144450001` (ASCII "MONADE" + 0x0001) and
  `space.hash_version = 1`. Nothing can change them: a new seed is a new mind.
  Reading the file is its check (genesis prefix + replay).
- **Files:** `foundations/origin.txt` and `foundations/specs.txt` (folder set by
  `--dir`). A missing file means the start. A hand edit is refused (not canonical).
  A write is refused unless the new text begins with the old one.
- **Sizes:** level 0 word (64 b), 1 block (512 b), 2 symbol (4096 b), 3, 4, 5,
  6 thought (2 MB). Defined recursively (one size = 8 of the one below); any other
  length is `Err`, never a panic.
- **Generated space, hash version 1 (locked):** key = BLAKE3 `derive_key("monade space
  v1", seed as 8 bytes LE)`; vector of an id = BLAKE3 keyed output of `[0] + id (8
  bytes LE)`, of a name = output of `[1] + UTF-8 name`; read as little-endian words;
  block k = output bytes 64k..64k+64 (random access); smaller sizes are prefixes.
  Golden fingerprints in `space.rs` tests: if they change, it is another mind.
- **Octal address, packed 56 bits:** `Address` = root (< 2²⁸, which arena) + up to 8
  base-8 digits (digit 0 = topmost split). A Monade of `8^e` bits (`e = level + 2`)
  is a cube of side `2^e`; each digit is an octant (bit 0 → x, 1 → y, 2 → z), so the
  path is the Morton order. Packed: digits bits 0–23 (top digit highest, unused 0),
  depth 24–27, root 28–55, 56–63 zero; the top size is not packed. `Arena::part`
  returns whole words only (a byte or a bit is an error for now).
- **Majority:** a bit is set when more than half of the inputs are set; a tie gives 0.
- **state_hash:** FNV-1a 64 over little-endian bytes; for comparing runs, not
  cryptographic. (The generated space, step 4, needs a cryptographic-quality hash.)
- **Counters per bit (step 5, council sessions 11–12; Decided):**
  `Tally` owns one `i8` per bit, stored apart from the bits (64 counters of one word =
  one 64-byte cache line); symmetric limit ±127 (−128 unused), saturating, never
  wrapping. **Weights are 1, 2, 4 or 8** (`WEIGHTS`; Decided in session 12: more than
  3 bits of weight add no accuracy, and small weights leave room for at least 15 votes
  before saturation); the weight of a voice is its reliability, measured on verified
  outcomes, never by agreement with the majority. `is_exact()` is true while nothing was
  clamped or decayed: then add/subtract are inverses and the reading is the majority.
  `decay(k)` is linear (the structure's sleep rule: subtract the same amount from all
  counters), never crosses 0, keeps the voices, and returns how many bits went back to
  point 0. Residue in both forms: per voice (`residue`) and global (`uncertain`).
  Plain array first; a bit-sliced fast path only after a measurement shows the need.
  Tallies are standalone; an arena of tallies waits for the blackboard (step 6).
  The niche reserve (nothing that is the last of its kind disappears) is enforced by
  sleep (step 14), where kinds exist; `decay` reports what it erased so sleep can.
- Arenas store words contiguously (`Vec<Word>`, 8-byte aligned). 64-byte alignment
  of arena storage is deferred to the fast paths, with measurements.

- **Structure v8 (Decided 2026-11-21; formats in `docs/spec/bits-v1.md`):** every
  structure begins with 3 bits of recursion; relation always 1:8. Atom = 1 byte
  (`000 | logic | quantity`) + 1 byte score. Vector = address 3 bytes BE (digit
  `dk` = bits `21-3k..23-3k`), function 1 byte, value u32 LE. Polymorphism by
  address; reserved zone `d1 = d2 = 0`; input at `d3 = 0`, Logos at `d3 = 1`. Replaced 2026-12-06
  by format D34 in `vector.rs`: r 3 bits | F 5 | D0..D7 | V; no reserved zone in the space.
- **The mind of 0.9.7 (Built):** a counting, PPM-like model. Units are tokens of at most
  8 characters; the context is the last 8 units (words and separators), not yet 8 words;
  abstraction planes above the unit (word, concept …) are not built yet. Contexts in a
  fixed table, 8 partitions (one thread each in bulk learning); large contexts branch 1:8.
  Escape learned by SEE, exclusion up to 256 units, information inheritance, range coder.
  Floating point: none.
- **Manifest of the mind:** `manifest.txt` in the generation folder, plain lines (`arena`,
  `page`), not yet the `record` format named in `docs/history/monade_v0.8.md` (Proposed:
  move to it later). Format in `docs/spec/bits-v1.md`.
- **Defaults pending pre-registration:** no sleep in `bench` unless `--sleep-every`;
  nearest context off (`--near 0`); new link score 2 (the first link of a new context
  inherits, 0.9.7). Sleep measured harmful on the reference run (T10, 0.9.6). Numbers in
  CHANGELOG.

## Order of writing

1. 0.8.0: formats of structure v8, the reading cycle, the measure.
2. 0.9.x: the corpus, the engine (fixed table, 1:8 trees, partitions), the compression track
   (0.9.7: exclusion, SEE, inheritance, self-test ring 1).
3. Next (`prereg/v0.9.7.md`): the mixer (T4), sleep that does not cost bits (T10), `bench
   --mind` (T11), a faster held-out measure; then 0.10, executable concepts and Logos.

## Commands (Windows PowerShell)

```powershell
cargo all                                          # must end "all checks passed"
cargo run -p monade-run -- check
cargo run --release -p monade-run -- learn         # <data>\corpus into mind\
cargo run --release -p monade-run -- specchio
```

Data: `MONADE_DATA`, else `D:\monade-data`, or `C:\monade-data` without a D: drive. The
reference run (fixed corpus and command in `prereg\v0.9.7.md`; compare only equal fingerprints):

```powershell
[Console]::OutputEncoding = [Text.UTF8Encoding]::new()
cargo run --release -p monade-run -- bench --corpus C:\monade-data\ref-0.9.6 --memory 1 --held 2 --limit 20 | Tee-Object runs\ref-<version>.txt
```

Where 1.97.0 cannot be downloaded: `$env:RUSTUP_TOOLCHAIN = "stable"`.

## Sessions

- 2026-11-23 — 0.9.8 (v0.098): external review and council 26. Frozen-global measure and
  conditional baselines (F-01, F-07, F-09); lost checkpoints are hard errors (F-03); eviction
  takes subtrees, exact totals, exclusion as a set (F-04, F-05: a real decoding bug fixed);
  bulk = read except SEE (F-02, documented); octal mixer in the core (T4, default in bench);
  word signatures of plane 3 (T6: 25× random within languages; translations 0, expected);
  docs/design/addresses-and-planes.md. Five parallel workstreams in git worktrees.
- 2026-11-23 — 0.9.7 (v0.097): council 24 (constitution, grammar of 8 recursive rules, Logos
  rules, plan in `prereg/v0.9.7.md`). Reference run fixed on the author's PC. Exclusion up to 256
  units, SEE, information inheritance, self-test ring 1. Cold monade beats plain PPM. Sleep
  measured harmful (T10): to fix next. The toolchain may be overridden with
  `RUSTUP_TOOLCHAIN=stable` where 1.97.0 cannot be downloaded. Reference run of 0.9.7:
  trained 1.831 bpc (below PPMd 1.877), frozen 1.997, cold 2.030; held-out measure 3 s → 29 s.
  Docs brought to 0.9.7 (README, bits-v1 with arena `see`, constitution and grammar);
  `monade_v0.8.md` moved to `docs/history/`.
- 2026-11-23 — 0.9.6 (v0.096): step 2b (1:8 trees, doorkeeper, atomic save, frozen measure).
  On a sample of the real corpus monade cold 3.114 bpc beats plain PPM 3.134. Decided for 0.10:
  executable concepts; the head of a structure is implicit in its address (option C).
- 2026-11-22 — 0.9.0-alpha.2: step 2, the engine (fixed table, linked dimension, 2C, 3B,
  8 threads). Cold 1.279 bpc on the smoke corpus, plain PPM 1.122.
- 2026-11-22 — 0.9.0-alpha.1: step 1 of council 23 (data). Corpus from the dumps (clean,
  dedup before split), Wikipedia and PMC sources, `.txt.zst` read by the mind, frozen benchmark.
- 2026-11-22 — 0.8.3: council 22 (what it is: a counting language model, no neural
  network; it mostly recalls). Memory pruning, probabilities and copy indicator in
  Predict, learned list in the manifest, crawler UTF-8 fix.
- 2026-11-22 — 0.8.2: council 21 items 1–5 (coder, penalty, learn, memory, baseline,
  Specchio Library). Plain PPM beats the mind cold on the smoke corpus (1.125 vs 1.389):
  the 1:8 limit and the scores cost bits. Open for the author.
- 2026-11-21 — 0.8.0 written from structure v8: new repository, foundations of
  0.6.5 copied; atom, vector, score, scars, mind; read/predict/sleep/stats/bench;
  disk format with BLAKE3 per page. 18 checks pass. Smoke bench in CHANGELOG.
