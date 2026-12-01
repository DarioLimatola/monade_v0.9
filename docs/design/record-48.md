# Records of the table: 64 → 56 → 48 bytes, handles of 32 bits

**Status:** Proposed (0.9.11). Author's choices so far: records of 48 B with 32-bit handles
(2026-12-01); pointers are fixed 32-bit handles with a table of handles
(`addresses-and-planes.md` §5, Proposed).

## Today (0.9.8 – 0.9.9)

A record costs 64 B: a column of keys (`u64`, so that a bucket's 8 keys are one cache line) and
`Rec = [u64; 7]`:

| word | leaf | node |
|---|---|---|
| `keys[i]` | key of the context | key |
| `r[0]` | **the same key again** | the same key again |
| `r[1..5]` | 8 unit ids, `u32` | 8 child totals, `u32` |
| `r[5]` | 8 scores, `u8` | head: distinct `u32` · best `u32`; inner node: unused |
| `r[6]` | len 8 · errors 8 · NODE/HEAD 2 · parent digit 6 · parent index 40 | the same |

## Step A — 56 B, same algorithm (safe) — done in 0.9.11

`r[0]` duplicates `keys[i]` (written together in `take`, cleared together everywhere). Read the
key from the column and drop `r[0]`: `Rec = [u64; 6]`, `RECORD_BYTES = 56`. Nothing else changes:
same keys, same parent links, same eviction, same codes. At equal bytes the table holds 8/7 the
records (+14 %). Acceptance: every test passes unchanged except the ones that
state the record size; on the small profile, bits per character equal or lower at equal bytes.
Done: the format on disk did not even change (each record is written as its key, then its
words), so minds of 0.9.8 still load.

## Step B — 48 B, handles of 32 bits

`r[6]` must go. The parent index becomes a 32-bit handle (enough: 2³² records); with len 4,
errors 8, flags 2, digit 3 the meta word still needs 49 bits, and only 48 B − 8 (key) − 32 (ids)
− 8 (scores) = 0 remain. Two ways:

1. **Meta in the key word.** The key keeps 3 bits of partition and 44 of identity, 17 bits of
   meta (collisions ~2⁻⁴⁴ per lookup: negligible); the bucket is chosen by the identity bits.
   **The parent link goes**: when a record gives way, its ancestors' totals are not corrected at
   once; a node whose child is missing repairs its total for that digit when a walk finds it
   missing (the same walk in the encoder and the decoder: deterministic). Risk: the "ghost totals"
   fixed in 0.9.8 (F-04/F-05, a real decoding bug) come back between eviction and repair; the
   repair must happen before any interval is computed from that total. Needs its own
   failure-injection tests (evict, then code through the node).
2. **Variable leaves** (if the census shows most leaves hold 1–2 links): leaves of 2, 4 or 8
   slots in separate arenas. Saves more where leaves are mostly empty (the tiny test corpus: 15 %
   of leaf slots in use), but breaks "every record is 8 values".

## Order

Step A now. Step B after the census of the small profile (`tools/memory.ps1`): if leaves are
mostly empty, 2 is worth more than 1; if the table is not full at the chosen size, neither shows
in bits per character and B waits.
