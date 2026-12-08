# Bit formats, version 1 (structure v8)

All values are fixed forever: a change is a new format, never an edit of this one.
2026-12-06: the word and the dimensional vector are now format **D34** (Ludus v2 §04), which
replaced the v1 vector (24-bit address with `d0` = recursion, 8-bit function, reserved zone
`d1 = d2 = 0`). The v1 vector was never saved in a mind, so nothing on disk changes.
Bits are numbered MSB-first inside a byte (bit 7 is the first).

## Every structure

The first 3 bits are the recursion level `r` (0–7); the size is `8^r` bytes:
1 B, 8 B, 64 B, 512 B, 4 KiB, 32 KiB, 256 KiB, 2 MiB. Relation always 1:8.

## Atom (r = 0): the synapse

```
bit  7 6 5 | 4 3   | 2 1 0
     0 0 0 | logic | quantity (0–7)
```

Logic: `00` AND · `01` OR · `10` XOR · `11` NOT (inhibition). In a tensor, atom `k`
reads lane `k` and lane `quantity`. Metadata: 1 byte score.

## Score (1 byte, unsigned)

| Value | Meaning |
|---|---|
| 255 | reserved, unused |
| 2–254 | strength |
| 1 | the weakest live score |
| 0 | deleted (void) |

255 was "foundational" (set only by the author) in 0.8.0. Council 24 (Decided) moved the
foundations into the specifications, and 255 is no longer used: nothing sets it, learning never
reaches it, sleep never deletes it (see `docs/design/constitution.md`). The byte format is
unchanged and backward compatible: every value keeps its place, and a score byte of any saved
mind reads the same.

Learning (0.9.7): the unit that came +1 in every context of the chain, up to 254; a link at 254
that is rewarded first halves every score of its record (`1 + (s − 1) / 2`). A wrong first
choice adds one error to its context (decision 2C), never −1 to a score. A new link starts at 2;
the first link of a new context starts at `2 + v` (at most 125), `v` from the order-0 count of
its unit with the initial frequency of PPMd (information inheritance, 0.9.7,
`Mind::inherited`). The count of a link in a prediction is `max(score − 1, 1)`.

Sleep (0.9.7, `table.rs`): **no score is ever lowered.** A sleep first tidies: the unreliable
contexts of decision 2C (wrong more often than they were used) are removed, without scars, with
the records no context reaches; totals are rebuilt. Then, per partition of the table, only if
more than 90 % of its records are in use (`FILL_HIGH = 900` ‰), a threshold is chosen: the
lowest score such that deleting every link of that score or less brings the use down to at most
75 % (`FILL_LOW = 750` ‰); those links are deleted. With room, no link is deleted. Each deleted
link leaves a scar (`scars`, a two-generation Bloom filter); a scarred link is not taken back at
its first sighting after the deletion, only at the second (the doorkeeper's rule).
(Until 0.9.6 sleep took 1 from every score and deleted the links reaching 0; T10 measured it
harmful and 0.9.7 replaced it with the rule above.)

## Word, format D34 — why

The v1 vector spent digit `d0` of the 24-bit address on the recursion, leaving 7 coordinates. D34 moves
the recursion to its own 3 bits: **8 true dimensions `D0 … D7` plus the recursion `r`**.

## Dimensional vector (r = 1–7)

```
byte 0          | byte 1 2 3                         | byte 4 5 6 7
r[7:5] | F[4:0] | D0 D1 … D7 (3 bits each, MSB-first) | V, u32 little-endian
```

- `r`: recursion 0–7, in the same 3 bits as every other structure; `Reading` decides by
  the first 3 bits (`000` atoms, `001`–`111` vector).
- `D0 … D7`: 8 octal coordinates, unsigned 0–7; 8^8 = 16 777 216 positions per level.
  Coordinates, object identity, composition path and memory address are distinct things.
- `F`: 5-bit function. **Polymorphic**: its meaning is chosen by the address (dimension) and by
  `r`, as in v1 the address chose how bytes 3–7 are read. There is no global meaning of `F`.
- `V`: 32-bit value (quantity, mask, code point, handle…), read according to the address.

Golden (packing only): r = 1, F = 27, all coordinates 0, V = 0xFF → `3B 00 00 00 FF 00 00 00`.

## Point 0 and the kernel memory (decided by the author, 2026-12-06)

Point 0 is a concept outside the dimensional structure, not a word. The procedural rules and the
foundations of the system live in a **kernel memory outside the dimensional space**, read-only
for the mind and reached by the kernel (and by the mind through `CALL`), not by coordinates.

So every one of the 2^64 words is a valid word of the space: no reserved zone inside it, no
collision with atoms, no check at write. The zero word is an ordinary word (at r = 0, 8 atoms
`00`). "Void" in the arenas (score 0 = deleted, empty slot) is a convention of storage and is
not affected.

Reading by the first 3 bits: `000` tensor of 8 atoms (as v1); `001`–`111` dimensional vector
of recursion r.

## Where the v1 system dimensions go

| v1 `d3` | Dimension | D34 |
|---|---|---|
| 0 | input | ordinary dimension of the space |
| 1 | Logos (programs, primitives) | kernel memory |
| 2 | links | ordinary dimension of the space |
| 3 | abstraction | ordinary dimension of the space |
| 4 | memory addresses (handle table) | kernel memory |
| 5 | scores and metadata | kernel memory (metadata stay separate from the word) |
| 6 | order and time | ordinary dimension of the space |
| 7 | the author | kernel memory |

An ordinary dimension has no fixed bits: which axes and coordinates it takes is assigned (or
learned) and recorded, as any other dimension; the specification does not fix them.

## Logos (in the kernel memory)

`F = opcode[4:2] | mode[1:0]`. Opcodes as v1: 0 GEN · 1 LOAD · 2 BIND · 3 PERM · 4 BUNDLE ·
5 MATCH · 6 AND · 7 CALL. The meaning of `mode` is defined per opcode: the table of 0.9.13
is in `crates/monade-core/src/logos.rs` (operands `D0` destination, `D1 D2 D3` registers or `D3`
a position in the window of words, `D4` digits of a concept, `D5 … D7` zero; the only primitive
of `CALL` is 0, return).
Arguments wider than a mode go in `V`, an operand pool or following words, counted in the cost.
Elsewhere `F` is polymorphic (by
dimension and r): opcode | mode is the reading of Logos only.

## Link

Open. Candidate: a link is a vector in the links dimension of its container (r implicit from the
container), with the arrival as a fixed 32-bit handle in `V` (decision on pointers, 2026-12-01).
The v1 link (start 3 B, arrival 3 B, quantity u16) is removed with the v1 vector.

## Golden words (tested in `atom.rs`, `vector.rs` and by `check`)

| Value | Bytes |
|---|---|
| atom AND 3 | `03` |
| atom NOT 5 | `1D` |
| the zero word | `00 00 00 00 00 00 00 00` = 8 atoms AND 0 (not point 0) |
| r 1, Logos AND mode 3 (F = 27), coordinates 0, V 0xFF | `3B 00 00 00 FF 00 00 00` |

## The mind on disk (0.9.8)

The mind folder (`mind\` by default) holds `current.txt`, naming the generation folder
`gen-NNNNNN` in use. A generation holds `manifest.txt` and one `NAME.arena` per arena.
`manifest.txt`: the header line `monade mind 0.8 · arenas with BLAKE3 per page of 4096 bytes`,
then for each arena `arena NAME BYTES` followed by one `page HASH` line per 4096 bytes
(BLAKE3, hex). Arenas, in the order of `Mind::ARENAS` (`units`, `contexts`, `near`,
`spelling`, `scars`, `state`, `see`), little-endian:

- `units`: per unit, count u32, length u8, UTF-8 bytes;
- `contexts` (0.9.6): records per partition (u64); then for each of the 8 partitions: records
  given way (u64), doorkeeper bits set (u64), doorkeeper length in words (u64) and its words,
  every occupied record as its index (u64) and its 7 words, then `u64::MAX`. Record words: key;
  4 words (leaf: 8 unit ids u32; node: 8 child totals u32); 1 word (leaf: 8 scores; head node:
  distinct units u32 | strongest unit u32 << 32); 1 word (bits 0–7 links of a leaf, 8–15 errors,
  16 node, 17 head). The child `d` of a node of key `k` has key `mix64(k ^ (d+1)·φ)` with the
  partition bits of `k`; the digit of a unit at depth `L` is `(mix64(id ^ 0xa5a55a5ac3c33c3c) >> 3L) & 7`.
- `near`: per last unit, id u32, n u8, n × (context key u64, sketch u64);
- `spelling`: 258 × 257 counts u32 (order 1 by previous byte or start, then order 0);
- `scars`: marked u64, then two generations of words u64;
- `state`: sleeps, characters, units, novel, hits, cost Q16, history length (u64 each),
  then the history (u32 each, at most 8);
- `see` (0.9.7, `see.rs`): 576 cells = 9 orders (0–8; the nearest context, −1, counts as 0)
  × 8 classes of distinct units (1–7, 8 or more) × 8 classes of total (powers of two: 1, 2–3,
  … , 128 or more); cell index
  `(order · 8 + distinct class) · 8 + total class`. Each cell is two u32: escapes, trials, both
  counted by 2 per visit (halved when trials pass 1024); a valid cell has `1 ≤ escapes < trials`.

The manifest may hold one more arena, `learned`: the ids of the training works the mind has
read, one per line (saved with the mind, so the two never disagree).

The header line is a format constant: it names the manifest format, first written by 0.8, not
the version of Monade that saved the mind, and it does not change while this format holds.

Save (0.9.8): the new generation is written whole in `gen-NNNNNN.tmp` (NNNNNN = 1 + the highest
generation in the folder; every file flushed to disk, the manifest last), the folder is renamed
to `gen-NNNNNN`, then `current.txt` is replaced by one rename. Only then is anything removed:
every generation but the new one and the previous one (kept for recovery), and the folders of
interrupted saves. A save over a generation whose manifest or arena sizes are wrong is refused.

Load: nothing saved (no `current.txt`, no arena, no complete generation) gives a new mind.
Otherwise every arena of `Mind::ARENAS` must be in the manifest, with its size and the hash of
every page (and `learned`, if listed). A `current.txt` that is malformed or names a missing
generation, a generation without its manifest, an arena missing, of the wrong size or with a
page that does not match its hash: a hard error, "checkpoint lost or corrupt", which says how to
go back to the previous generation (write its name in `current.txt`); never a new mind. A mind
without `see` (saved by 0.9.6 or earlier) is refused. A mind of 0.9.0-alpha (arenas and manifest
in the mind folder itself, no `current.txt`) still loads; its first save moves it into a
generation.

## Coded text (`Mind::encode`)

8 bytes: number of units (u64 LE); then the bytes of a 64-bit carry-less range coder
(Subbotin; `TOP = 2^56`, `BOT = 2^48`, 8 bytes of flush). Every prediction is an
interval of integer counts. For each unit:

1. The contexts of orders 8 down to 1 (first the nearest context, order −1, when it is on and
   the order-8 context was never seen), each
   seen without the excluded units: total `t` of the counts and distinct units `d`. A context
   absent or with `d = 0` is skipped.
2. In a context: the units with their counts (a leaf in slot order; a branched context depth
   first through its 1:8 tree, children in digit order; excluded units left out), then the
   escape with width `e = See::escape(order, d, t)` (learned per class; starts from method C). The class is
   updated after every visit (escaped or not), alike in encoder and decoder.
3. After an escape, the units of that context join the excluded ones if it holds at most
   256 units (`EXCLUDE_MAX`); a larger context excludes nothing.
4. Then the dictionary in id order (Fenwick tree), without the excluded units, with the escape
   of width = number of units left; then spelling by bytes (order 1, order 0, uniform over 257
   with 256 = end of unit).

Only a mind in the same state decodes the bytes.
