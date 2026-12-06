# Monade — addresses and planes (2026-11-23)

**Status.** **Decided** by the author, 2026-11-23. **Design, not yet implemented**: nothing here
is in the code of 0.9.8. Extends `grammar.md` (rules 2, 3, 7 and 8) and `structure-v8.md`
(rule 1); the formats stay those of `docs/spec/bits-v1.md` until a new format is written. The
tests of section 4 are **Proposed** (their thresholds are computed before the first run, as for
every check).

## 1. An element of plane n lives at recursion r(n)

Abstraction plane (meaning) and recursion (size) are independent axes (`grammar.md`); this rule
ties them: **an element of abstraction plane `n` lives at recursion `r(n) = n − 1`**, so each
plane up is 8 times larger than the one below (relation always 1:8).

| Plane `n` | Element | Recursion | Size of the data | Reading |
|---|---|---|---|---|
| 3 | word | r2 | 64 B | one 512-bit signature |
| 4 | concept | r3 | 512 B | 8 facets of 512 bits |
| 5 | idea | r4 | 4 KiB | 8 concepts' worth of facets |
| 6 | semantic network | r5 | 32 KiB | and so on, ×8 per plane |
| 7 | sentence | r6 | 256 KiB | |
| 8 | thought | r7 | 2 MiB | the largest structure |

Planes 1 (character, r0, 1 B) and 2 (unit, r1, 8 B: a unit of at most 8 characters) follow from
the same rule. A thought at r7 is the 2 MiB size the sizes of `size.rs` already call "thought".

- **Metadata have the same size as the data** (structure v8, rule 1: 1 B of data + 1 B of
  metadata). So the metadata of an element grow ×8 per level too: 64 B for a word, 512 B for a
  concept, 4 KiB for an idea. From plane 3 up this is room for more than a score: **local
  distributions** (what follows this element), **a local mixer** (the weights of its inputs,
  section 3), **small programs** (Logos).
- **Sparse.** Void is zero and is not stored (point 0 holds no data). An element uses the size of
  its recursion as an address space, not as bytes on disk: only the parts that are not zero are
  kept.
- This refines rule 3 of `grammar.md` (identity vector at r1, score, at most 8 links, an
  optional 512-bit signature at r2): the signature is the element of plane 3, and every plane
  above is built of 8 elements of the plane below (rule 4).

## 2. Addresses from learned features, not hashes

Today an address is a hash: the octal digit of a unit at depth `L` of a context tree is 3 bits
of a mix of its id (`table.rs`). Two units side by side in the tree have nothing in common.

**Decided:** each octal digit of an address becomes a **learned feature with 8 values**, born
from an **MDL split in sleep** (constitution §5: a split happens only when it saves bits). An
address is then a list of **coordinates on learned axes**: near in the address tree means
similar.

- **Two geometries**, both kept:
  - the **ultrametric tree** (hierarchy): the distance of two addresses is set by the first digit
    where they differ (the longer the common prefix, the nearer);
  - **Hamming on signatures** (similarity): the distance of two 512-bit signatures, across
    branches of the tree.
- **Deterministic.** The same input, seed and history give the same addresses on every machine;
  a split is a function of the counts, never of chance or of time.
- **Versioned.** Every split that moves elements gives a new address version; the old address
  keeps a **forwarding pointer** to the new one (as for executable concepts in `grammar.md`), so
  nothing that refers to an element is lost when the axes change.
- (**D34 (2026-12-06):** no reserved zone in the space, see `docs/spec/bits-v1.md`.) (Proposed) The reserved zone (`d1 = d2 = 0`) and the system dimensions of `d3` keep their
  fixed meaning; learned digits live in the constructible space.

## 3. The mixer is the gate

Rules 7 and 8 of `grammar.md`: `predict(n) = mix(contexts(n), descend(predict(n + 1)))`, and a
plane lives while its input to the mixer of the plane below keeps a weight above 0.

**Decided:** the mixer is the single gate for everything new. **Every plane, every concept and
every Logos program enters prediction as an input of a mixer, and lives while its weight is
above 0.** Nothing is kept because it was built: it is kept because it makes the code shorter.
Sleep prunes an input whose weight stays at 0, with the same rule everywhere. In the core the
weights are integers, as everything else.

## 4. Tests (Proposed)

- **T6 — signatures of plane 3.** The nearest neighbours of a word by Hamming distance of its
  signature are compared with lists of synonyms and of translations, against random words of the
  same frequency. Pass only if the neighbours beat random by a margin fixed before the run.
- **R17 — explicit features.** With `n` features made explicit (digits of the address), the
  results must be **invariant under relabeling**: permuting the 8 values of a digit, or renaming
  the units, gives the same code length and the same neighbours. A control that must fail: a
  structure that depends on the labels.

**The Skeptic's caveat (recorded):** a 1:8 branching is a tree, not yet n-dimensional reasoning.
Calling addresses "coordinates on learned axes" is a claim, and it holds only once tests such as
T6 and R17 pass; until then the planes above 2 are a design.
