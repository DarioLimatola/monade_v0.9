# Monade — the grammar: 8 recursive rules (council 24, 2026-11-23)

**Status.** Technical summary of council 24. Extends `structure-v8.md`; the grammar is part of
the constitution (`constitution.md`). Every item is **Proposed** unless marked **Decided**.
Full discussion: claude.ai project "Tesseract", `claude/monade-0.9.7-planes.md`,
`claude/monade-0.9.7-logos-rules.md`, `claude/monade-council-24-weights-and-network.md`.

## The 8 rules

1. **Size.** `structure(r) = 8 × structure(r − 1)`, `r ≤ 7`.
2. **Address.** child = parent + 1 octal digit; identity = path; void = 0. A new dimension is
   born by 1:8 branching, when MDL pays.
3. **Element.** The element of every plane = identity vector (r1) + score + at most 8 links +
   an optional 512-bit signature (r2). A plane is one digit of its address.
4. **Composition.** An element of plane `n + 1` = at most 8 elements of plane `n`, joined by
   one operator chosen by MDL:
   - `SEQ` — order matters: `PERM`, then `BUNDLE`;
   - `SET` — no order: `BUNDLE`;
   - `REL` — roles: `BIND` of role ⊕ part.
5. **Birth.** An element is born when it was seen at least twice and coding it as one symbol
   saves bits.
6. **Signature.** The same Hebbian rule on every plane; width 512 bits.
7. **Prediction.** `predict(n) = mix(contexts(n), descend(predict(n + 1)))`.
8. **Sleep and survival.** The same pruning everywhere. A plane lives while its input to the
   mixer of the plane below keeps a weight above 0.

## Recursion and abstraction

Recursion (size, rule 1) and abstraction plane (meaning) are independent axes. The planes:

| Plane | Holds |
|---|---|
| 1 | character |
| 2 | unit |
| 3 | word |
| 4 | concept |
| 5 | idea |
| 6 | semantic network |
| 7 | sentence |
| 8 | thought |

In 0.9.7 only planes 1–2 are built (characters, units of at most 8 characters, contexts of up
to 8 units).

Where the element of each plane lives (plane `n` at recursion `n − 1`), addresses made of learned
features instead of hashes, and the mixer as the gate of every plane, concept and program:
`addresses-and-planes.md` (Decided 2026-11-23, not yet implemented).

## Concepts (Decided)

- **Data** concepts are changed in place.
- **Executable** concepts are changed as a candidate at a new address that "derives from" the
  old one. At most 2 alive; the loser is pruned and leaves a scar; callers move by a forwarding
  pointer.

## Logos

- **Mechanism in Rust:** the interpreter, the coder, the hot loop of the table, persistence,
  the judge, the primitives. **Policy in Logos.**
- `CALL` may be conditional.
- **Decided:** programs are pre-decoded into an array of Rust operations before they run.
- A static verifier checks every program before it runs.
- Primitives are `CALL`s into a reserved range: `d3 = 1`, `d4 = 7`. **D34 (2026-12-06):** Logos and the primitives live in the
  kernel memory, outside the space; the instruction is 3-bit operator + 2-bit mode (`docs/spec/bits-v1.md`).
- Programs written by the author start at prior score 128.
