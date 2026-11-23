> Historical: the start document of 0.8.0 (2026-11-21), kept as written. Superseded by the code, `CONTEXT.md`, `docs/design/` and `docs/spec/bits-v1.md`.

# Monade 0.8 — start document for the new repository

**Date:** 2026-11-21 · **Version:** 0.8.0 · **Status:** design decided by the author, implementation not started.
**Source of truth:** `structure v8` (claude.ai project "Tesseract", `claude/monade-structure-v8.md`). This file is the operational extract for the development window.
**Labels:** **Decided** = confirmed by the author · **Proposed** = council recommendation, implement but keep easy to change · **Deferred** = noted, not in 0.8.0.

---

## 0. Mandate for the development assistant

1. Read this file, then `docs/design/structure-v8.md` (copy of structure v8) and `CONTEXT.md`.
2. The author creates the repository. Build **0.8.0** in it, imitating the layout and the discipline of Monade 0.6.5 (section 2).
3. Copy the foundations of 0.6.5 **unchanged** (section 3): same seed, same hash, same golden fingerprints. A different fingerprint is a different mind.
4. Implement only what this file lists. Anything **Proposed** must be isolated behind one constant, one table or one module, so the author can change it.
5. No `unsafe`, no floating point in `monade-core`, no new crate per type. Rust 1.97.0 pinned.
6. Every kernel has a slow oracle and property tests. `cargo all` green on Windows and Linux before delivery.
7. Do not present a proposal as a demonstrated capability. Report measurements, including failures.
8. Conversation with the author: Italian, brief, instructions for Windows. Code, identifiers, comments and repository documents: English.

## 1. The design in one page (Decided)

- **Atom (recursion 0)**, the synapse: 1 byte of data + 1 byte of metadata. Meaningless outside a word.
- **Every structure begins with 3 bits of recursion level.** Recursion 0–7: 1 B, 8 B, 64 B, 512 B, 4 KiB, 32 KiB, 256 KiB, 2 MiB. Relation always 1 : 8.
- **Recursion and abstraction are independent.** Abstraction (character, token, word, concept = neuron, idea, semantic network, sentence, thought) is a dimension.
- **The word (recursion 1) is polymorphic:** `000…` = tensor of 8 atoms; `001…` = dimensional vector.
- **Dimensional vector:** 24-bit address (8 octal digits; digit 0 is the recursion) · 8-bit function · 32-bit value. **The address decides how the rest is read.**
- **Metadata** have the same size as data, in a parallel column. Atom score: 255 foundational · 2–254 strength · 1 to delete · 0 deleted.
- **Point 0** = all zeros. **The input dimension** = `001` + 21 zeros (dimension 0, next to point 0, where every input passes). **Logos** = reserved dimension 1.
- **Reserved zone:** addresses whose digits 1 and 2 are `0` (prefix `00` after the recursion): system dimensions, immutable by the mind. The rest is constructible.
- **Address = identity.** References are relative; links are children of their start dimension.
- **The void is zero;** explored-and-deleted is a scar in a Bloom filter.
- **Economy criterion:** prequential MDL oriented to prediction.
- **Learning in 0.8.0:** Hebbian association, three-factor score rule, mutation and selection in sleep.
- **Floating point** only in virtualizations (not in 0.8.0).

## 2. Repository layout (Decided: imitate 0.6.5)

```
Cargo.toml                 workspace, version 0.8.0, lints: unsafe_code forbid, missing_docs warn, clippy float_arithmetic warn
rust-toolchain.toml        1.97.0, components clippy + rustfmt
.cargo/config.toml         alias all = "run --quiet -p xtask --"
.github/workflows/         CI: cargo all on windows-latest and ubuntu-latest; Python tools tests
CONTEXT.md                 for every helper; update at the end of each session
CHANGELOG.md
README.md
docs/design/structure-v8.md   technical copy of structure v8 (always "the author")
docs/design/parliament.md     copied from 0.6.5
docs/spec/bits-v1.md          the bit-level specification of section 4, with the golden vectors
prereg/                    pre-registered thresholds (section 12)
crates/monade-core/        the mind: no floating point, no I/O except through `monade-run`
crates/monade-run/         CLI, files, runs, reports, Specchio (later)
crates/xtask/              cargo all
tools/                     Python tools (crawler, cards, store) copied from 0.6.5
```

`cargo all` (xtask), as in 0.6.5: format check; clippy with `-D warnings`; scan `monade-core/src` for floating-point types (including comments); tests debug; tests release.

## 3. Carried over from Monade 0.6.5 unchanged (Decided)

| Module | Why | Check |
|---|---|---|
| `word.rs` | XOR, AND, popcount, Hamming, majority | oracle + property tests |
| `space.rs` | generated space: BLAKE3 keyed from the seed, context `monade space v1` | golden fingerprints identical (space IDs `1125fbd0ff9f9379`, name `93cda09673f69172`) |
| `origin.rs`, `specs.rs`, `record.rs` | point 0 and specifications, append-only readable logs; seed `0x4d4f4e4144450001`, hash version 1 locked | same tests |
| `tally.rs` | per-bit evidence | golden `020a54a0446aacf3` |
| `oracle.rs` | slow references | — |
| `address.rs` | octal address | becomes the base of the dimensional address (section 4.3); keep its tests |
| `size.rs` | arenas | extended (section 5) |
| `tools/` | crawler, dataset cards, store | Python tests offline |

Not carried in 0.8.0: stars, HR, map, Specchio, report HTML (they can return later). Keep the 0.6.5 repository untouched as history.

## 4. Bit-level specification (Decided 2026-11-21)

All multi-bit fields are written **most significant bit first** inside a byte. Bytes of a word are numbered 0–7 in memory order. The first 3 bits of every structure are the **top 3 bits of its byte 0**.

### 4.1 Atom (recursion 0)

| Bits of byte 0 | 7–5 | 4–3 | 2–0 |
|---|---|---|---|
| Field | recursion `000` | logical function | quantity 0–7 |

Logical function: `00` AND · `01` OR · `10` XOR · `11` NOT. Quantity: one octal digit; its reading (number, multiplier, one of the 8 neighbours) is given by the dimension.

Metadata byte: unsigned score. 255 foundational (only the author) · 2–254 strength · 1 to delete · 0 deleted (void).

### 4.2 Word (recursion 1)

| First 3 bits | Reading |
|---|---|
| `000` | tensor of 8 atoms: bytes 0–7 are 8 atoms; metadata bytes 0–7 their 8 scores |
| `001` | dimensional vector (4.3) |

### 4.3 Dimensional vector

| Bytes | 0–2 | 3 | 4–7 |
|---|---|---|---|
| Field | address: 24-bit big-endian number = 8 octal digits d0…d7, d0 = recursion | function | value: `u32` little-endian |

- The address reads as the 24-bit number `b0<<16 | b1<<8 | b2`; digit dk is bits `21-3k … 23-3k`.
- **Polymorphism by address:** the address selects the reading of bytes 3–7 (4.5).
- **Metadata word:** byte k = score of digit dk of the address (Proposed). 0.8.0 may use only byte 0 (the vector's score) and keep the others at 0.

### 4.4 Link (child of its start dimension)

| Bytes | 0–2 | 3–5 | 6–7 |
|---|---|---|---|
| Field | start address (check) | arrival address | quantity `u16` little-endian |

Links live in the children of their start dimension; their identity is their position among the children. The type "link" is known from the container, not from bytes 0–2.

### 4.5 Reserved zone map (Decided 2026-11-21; addresses are dimensions)

Reserved when d1 = 0 and d2 = 0. Digit d3 selects the system dimension:

| d3 | System dimension | Bytes 3–7 |
|---:|---|---|
| 0 | **input** (UTF-8) | function = reading; value = Unicode code point; d4…d7 = position in the input window |
| 1 | **Logos** (d4…d7 = 0) | byte 3 = 3-bit operator + 5-bit local argument; value = constant or mask |
| 2 | links (container type) | — |
| 3 | abstraction | value = abstraction level 1–8 |
| 4 | memory address | value = arena index (addresses are dimensions) |
| 5 | score and metadata dimensions | value = score or aggregate |
| 6 | order and time | value = position in a sequence |
| 7 | reserved for the author | — |

Logos operators (byte 3, bits 7–5): 0 GEN · 1 LOAD · 2 BIND · 3 PERM · 4 BUNDLE · 5 MATCH · 6 AND · 7 CALL. Arguments are local (one of 32 nearby positions); far references use the following words.

### 4.6 Golden vectors (Decided; become tests)

| Structure | Bytes (memory order) |
|---|---|
| Atom `AND 3` | `03` |
| Atom `NOT 5` | `1D` |
| Point 0 (word) | `00 00 00 00 00 00 00 00` |
| Input, position 0, character `a` (U+0061), function 0 | `20 00 00 00 61 00 00 00` |
| Logos `AND`, argument 3, value `0x000000FF` | `20 10 00 C3 FF 00 00 00` |

## 5. Memory in RAM (Decided)

- **Arenas:** one contiguous block per recursion level and partition: 8 × 8 = 64 arenas. Append at the end; the index is the slot number (`u32`).
- **Columns:** data, metadata (and, where needed, children) in parallel vectors.
- **Partitions:** 8, by the first address digit after the recursion.
- **Alignment:** 64 B.
- **Deduplication:** a structure with the same content is the same node: table content → index with a fast 64-bit hash (xxh3) **and** a content comparison on equal hashes. BLAKE3 only for seed and identity.
- **Void:** unwritten = 0. Pruned slots are reused or compacted in sleep. Scars: Bloom filter.
- Low recursions in expanded form (contiguous bytes); high recursions by reference to children.

## 6. Disk format (Decided 2026-11-21)

- One file per arena (`r{level}-p{partition}.arena`), append-only, written in 4 KiB pages.
- A manifest (`mind.manifest`, readable text in the 0.6.5 `record` format) lists arenas, lengths and the BLAKE3 of every page.
- A snapshot is written to a temporary file and renamed (atomic on Windows and Linux).
- Reading: positioned reads, safe Rust. No memory mapping (needs `unsafe`, **Deferred**).
- Zero pages are not written; cold arenas may be compressed with zstd (later).

## 7. Determinism with several threads (Decided principle)

- Problem: if two threads add nodes to the same arena, the order of arrival changes from run to run, so indices and scores change, and the golden tests fail.
- Rule: **each partition has its own arenas and is written by one thread only**; results are merged in a fixed order (partition 0 to 7); every random choice comes from the seed; nothing depends on timing.
- Test: the same input gives byte-identical files with 1 and with N threads.

## 8. The 0.8.0 cycle (Decided; details Proposed)

1. **Input:** raw UTF-8 text in a buffer; it passes through point 0 without staying.
2. **Input gates:** atoms route each character; each character becomes a dimensional vector of the input dimension (code point in the value).
3. **Ascent:** token (up to 8 characters, never splitting a character) → word (up to 8 tokens; split on spaces and punctuation) → context of the last 8 words, each bound to its position (PERM + XOR).
4. **Virtualization with Hamming** (no learned Transformer, no floating point): exact context; else shorter contexts (7, 6, …, as PPM); else nearest contexts by Hamming distance. Candidate next words voted with the tally, weighted by scores; beam of 8.
5. **Associative descent:** from the predicted word to its stored tokens and characters; for unseen words, character-level statistics.
6. **Surprise:** XOR of predicted and real.
7. **Score:** +1 for good predictions (up to 254), −1 for wrong ones; new transitions start low.
8. **Sleep:** decay; 1 → delete; 0 → deleted, scar.

## 9. Functions in 0.8.0 (Decided: only those needed)

Logos operators (section 4.5) plus: read character · compose token · compose word · bind position · Hamming compare · tally vote · threshold · descend. Each with an oracle.

## 10. CLI (Decided)

`monade-run` with: `show` (point 0, specifications) · `read <file>` · `predict <text>` · `sleep` · `stats` · `bench` · `check` (all checks, as in 0.6.5) · `set-spec` (author only).

## 11. Data, splits, baselines (Decided 2026-11-21)

- Data outside the repository, in `MONADE_DATA` (`C:\monade-data` on the author's laptop), collected by the crawler.
- First corpus, public domain, 100–500 MB, Italian, English, German. Candidates: Wikisource (it, de), Project Gutenberg (en, de). Thomas Mann (died 1955) is in the public domain in the EU from 2026.
- **Split by work, never by sentence:** BLAKE3 of the work identifier modulo 10: 0–1 sealed test, 2 validation, others training. The author keeps the seal of the test set.
- **Baselines:** gzip -9, xz -9, zstd -19, 7-Zip PPMd (order 6). Measure: bits per character on the held-out works.

## 12. Tests and pre-registration (Decided)

- Unit and property tests for every format (round-trip of every field, polymorphic readings, reserved-zone protection, golden vectors of 4.6).
- Fingerprints of 0.6.5 identical.
- Determinism test of section 7.
- `prereg/v0.8-cycle.md`, written before the first run on the held-out works: the criterion is **beat gzip and approach PPMd**; report memory (bytes per node, per million characters), speed (MB/s, target ≥ 10 per core), latency (p50/p99 per word, target < 1 ms), and ablations (without Hamming fallback, without pruning, without context hierarchy).
- Note: prediction is used here as a **measure and learning signal**. It does not contradict the earlier decision against next-token prediction as the goal of language: the goal is the next thought.

## 13. Deferred (noted, not in 0.8.0)

- `unsafe` for memory mapping, large pages, asynchronous I/O: decide later, on measurements, in an isolated reviewed module.
- Sleep schedule and the initial parameters (decay, thresholds, minimum evidence, confidence level, beam width): to be fixed and pre-registered before the first long run.
- Learned dimensional Transformer and virtualization with floating point; table softmax.
- Concepts from co-occurrences; distant languages; parallel corpora.
- Recursions 5–7, reorganization in sleep, full 8-axis address.
- Logos programs beyond the operators; answers, deductions, questions; Specchio on real structures.

## 14. Decisions of the author

- [x] Bit-level specification of section 4 — confirmed 2026-11-21.
- [x] Reserved-zone map of 4.5 — confirmed 2026-11-21, with input at dimension 0 and Logos at dimension 1.
- [x] Disk format of section 6 — confirmed 2026-11-21.
- [x] First corpus of section 11 — confirmed 2026-11-21.

No decision blocks the start of 0.8.0. Deferred items are listed in section 13.

## 15. Definition of done for 0.8.0

- `cargo all` green on Windows and Linux; CI green.
- Fingerprints of 0.6.5 identical.
- Golden vectors and round-trip tests pass; determinism test passes.
- `monade-run read` and `predict` work on the corpus; `bench` reports speed, memory, latency, bits per character against the baselines.
- `CHANGELOG.md`, `CONTEXT.md`, `docs/design/structure-v8.md` and `docs/spec/bits-v1.md` coherent with the code; labels Decided / Proposed / Deferred respected.
