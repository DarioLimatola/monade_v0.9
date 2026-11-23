# Bit formats, version 1 (structure v8)

All values are fixed forever: a change is a new format, never an edit of this one.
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

255 foundational (only the author) · 2–254 strength · 1 to delete · 0 deleted (void).
Learning: +1 up to 254, −1 down to 1; sleep −1, 1 → 0. A new link starts at 2.

## Word (r = 1), read by its first 3 bits

| Bytes | Reading |
|---|---|
| all `00` | point 0, the void |
| first 3 bits `000` | tensor of 8 atoms (metadata: 8 scores) |
| first 3 bits `001` | dimensional vector |
| other | error (reserved) |

## Dimensional vector

```
byte 0 1 2                 | 3        | 4 5 6 7
     address, 24 bits, BE  | function | value, u32 LE
```

Address = 8 octal digits `d0 … d7`; digit `dk` = bits `21-3k … 23-3k` of the 24-bit
number; `d0` = recursion (1). Metadata: 64 bits, byte `k` = score of digit `dk`
(0.8.0 uses byte 0 only).

Reserved zone: `d1 = 0` and `d2 = 0`; `d3` chooses the system dimension:

| d3 | Dimension | Bytes 3–7 |
|---|---|---|
| 0 | input (UTF-8) | function; value = code point; `d4…d7` = position 0–4095 |
| 1 | Logos | byte 3 = operator (3 bits) + local argument (5 bits); value = constant or mask |
| 2 | links | — |
| 3 | abstraction | value 1–8 |
| 4 | memory addresses | value = arena index |
| 5 | scores and metadata | — |
| 6 | order and time | — |
| 7 | reserved for the author | — |

Logos operators: 0 GEN · 1 LOAD · 2 BIND · 3 PERM · 4 BUNDLE · 5 MATCH · 6 AND · 7 CALL.

## Link (8 bytes)

`start` 3 bytes (also the address of its container: a check) · `arrival` 3 bytes ·
`quantity` u16 LE. A link is a child of its start dimension.

## Golden vectors (tested in `atom.rs`, `vector.rs` and by `check`)

| Value | Bytes |
|---|---|
| atom AND 3 | `03` |
| atom NOT 5 | `1D` |
| point 0 | `00 00 00 00 00 00 00 00` |
| input 'a', position 0, function 0 | `20 00 00 00 61 00 00 00` |
| Logos AND, argument 3, value 0xFF (address 0x201000) | `20 10 00 C3 FF 00 00 00` |

## The mind on disk (0.8.0)

`mind/manifest.txt`: a header line, then for each arena `arena NAME BYTES` followed by
one `page HASH` line per 4096 bytes (BLAKE3, hex). Arenas (`NAME.arena`, little-endian):

- `units`: per unit, count u32, length u8, UTF-8 bytes;
- `contexts` (0.9.6): records per partition (u64); then for each of the 8 partitions: records
  given way (u64), doorkeeper bits set (u64), doorkeeper length in words (u64) and its words,
  every occupied record as its index (u64) and its 7 words, then `u64::MAX`. Record words: key;
  4 words (leaf: 8 unit ids u32; node: 8 child totals u32); 1 word (leaf: 8 scores; head node:
  distinct units u32 | strongest unit u32 << 32); 1 word (bits 0–7 links of a leaf, 8–15 errors,
  16 node, 17 head). The child `d` of a node of key `k` has key `mix64(k ^ (d+1)·φ)` with the
  partition bits of `k`; the digit of a unit at depth `L` is `(mix64(id ^ 0xa5a55a5ac3c33c3c) >> 3L) & 7`.
- The mind folder: `current.txt` names the generation folder `gen-NNNNNN` holding the arenas
  and the manifest.
- `near`: per last unit, id u32, n u8, n × (context key u64, sketch u64);
- `spelling`: 258 × 257 counts u32 (order 1 by previous byte or start, then order 0);
- `scars`: marked u64, then two generations of words u64;
- `state`: sleeps, characters, units, novel, hits, cost Q16, history length (u64 each),
  then the history (u32 each).

Written beside (`.tmp`) and renamed, manifest last. The manifest may hold one more arena,
`learned`: the ids of the training works the mind has read, one per line (saved with the
mind, so the two never disagree).

## Coded text (`Mind::encode`)

8 bytes: number of units (u64 LE); then the bytes of a 64-bit carry-less range coder
(Subbotin; `TOP = 2^56`, `BOT = 2^48`, 8 bytes of flush). Every prediction is an
interval of integer counts: in a context, the links in slot order with count
`max(score − 1, 1)`, then the escape with width = number of links; the dictionary in id
order (Fenwick tree), then the escape; spelling by bytes (order 1, order 0, uniform
over 257 with 256 = end of unit). Only a mind in the same state decodes the bytes.
