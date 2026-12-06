# Monade — the constitution (council 24, 2026-11-23)

**Status.** Technical summary of council 24. Extends `structure-v8.md`; where they disagree, the
newer decision holds. Every item is **Proposed** unless marked **Decided** (confirmed by the
author) or **Built** (in the code). Full discussion: claude.ai project "Tesseract",
`claude/monade-council-24-intelligence.md`, `claude/monade-constitution.md`.

## 1. Three layers

| Layer | Holds | Who changes it | Where |
|---|---|---|---|
| **Constitution** | the grammar (`grammar.md`), the semantics of Logos, the primitives, the budgets, the rules of use and saving, the judge, the seed, point 0, the foundations | only the author | Rust kernel and specifications; readable by the mind in `d3 = 0`, channel 7 |
| **Author policies** | starting policies written by the author | the mind, by evidence | Logos programs |
| **Learned** | everything the mind builds | the mind | arenas |

## 2. Scores

| Value | Meaning |
|---|---|
| 0 | void (deleted) |
| 1 | to delete |
| 2 | initial |
| 3–254 | learned |
| 255 | unused |

**Decided:** the foundations move into the specifications; no score 255. (In the code, since
0.9.8, `score.rs` documents 255 as reserved and unused; the constant keeps its old name and the
byte format is unchanged; nothing sets it.)

## 3. Protection

Protection is dimensional: a write to the reserved zone is refused by the kernel.
**D34 (2026-12-06):** protection is by place: the constitution, Logos, the primitives, memory addresses, scores and
the dialogue with the author live in the kernel memory, outside the dimensional space, read-only for
the mind (`docs/spec/bits-v1.md`). The `d3` references below are the old v1 zone.

## 4. The function byte and the metadata

- **Function byte** = 3-bit Logos operator + 5-bit argument, in every dimension (**D34 (2026-12-06):** 5-bit function, polymorphic; in Logos 3-bit operator + 2-bit mode). A new function
  is a program, reached by `CALL`.
- **Metadata of a vector**, 8 bytes: score, confidence, errors, age, use, cost, provenance, flags.
  Composites compute theirs on demand (not stored).

## 5. Growth

New dimensions are born by MDL splits during sleep: a split happens only when it saves bits.

## 6. Self-knowledge

- The mind reads all of itself. It cannot write the constitution, and cannot see the content of
  the sealed test.
- Self-perception enters through dimension 0, channel 1, like any input; it is learned only in
  sleep.

## 7. Efficient paths

Shortcuts, fusion, proximity, and the shortest path measured in bits.

## 8. Against self-dismantling

- No destructive change.
- Health check at the end of every sleep: on failure `current.txt` is not switched (the previous
  generation stays the mind).
- Seed policies are never deleted.
- At most `k` changes per sleep.
- The judge stays outside the mind (in the kernel).

## 9. Self-test, three rings

- **Ring 1 (Built, 0.9.7):** the 18 checks run before every `learn` and `bench`; if one fails,
  nothing runs.
- Rings 2 and 3: in the design file; ring 2 is test T9 of `prereg/v0.9.7.md`.

## 10. Dimension 0 channels

| Channel | Input |
|---|---|
| 0 | text |
| 1 | self-perception |
| 2–6 | worlds |
| 7 | the constitution (read only) |

`d3 = 7` is the dialogue with the author: proposals of the mind, append-only.

## 11. Proposals

A proposal is a typed record: kind, target, evidence (in bits), change, cost. It is appended to
the dialogue with the author (`d3 = 7`).

## 12. Speaking with the mind

The author speaks to the mind through examples, Logos programs, numbers and a curriculum (the
order of what it reads).
