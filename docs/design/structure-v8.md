# Monade — structure, version 8 (2026-11-21)

> Extended by council 24 (0.9.7): `constitution.md` (three layers, scores, protection, self-test) and `grammar.md` (8 recursive rules, planes, Logos rules). The start document `claude/monade_v0.8.md` named below is kept in this repository as `docs/history/monade_v0.8.md`.

**Status.**
- Redesign of the foundations of the engine, decided on 2026-11-21. The v0700 branch was rejected and removed.
- **This document replaces sections 5 (The Monade), 7 (Memory) and 8 (Engine and learning) of `claude/monade-structure-v6.md`**, and amends section 6 (computation levels). Every other section of v6 (principles, vocabulary of point 0, specifications, generated space, language direction, parliament, inputs and library, verification, Specchio, worlds) stays valid unless contradicted here.
- When v6 and v8 disagree, **v8 holds**.
- **Decided** = confirmed by the author · **Built** = in the code · **Proposed** = council recommendation · **Open** = needs the author.
- The working document with the full discussion is the Claude Doc "Monade — struttura v8". The start document for the new repository is `claude/monade_v0.8.md` (bit-level specification, reserved-zone map, disk format, corpus).

## 1. What changes from v6

| Aspect | v6 / code 0.6.5 | v8 |
|---|---|---|
| Minimal unit | 64-bit word | the atom: 1 byte of data + 1 byte of metadata |
| Sizes | 7, from 64 bits to 2 MiB | 8 recursion levels, from 1 B to 2 MiB |
| Metadata | none | part of the core, same size as the data |
| Arithmetic | bits and integers | bits and integers in the core; floating point only in virtualizations (Logos, Transformer) |
| Identity | arena reference | the dimensional address |
| Learning | per-bit tally | three mechanisms (mutation, reorganization, functions) under MDL; tally kept for evidence |
| Neuron | not defined | metatensor of explored and saved dimensions; equals the concept |
| Versioning | planned | none: changes are tested before they are applied |
| The continuous | enters only as signs of random projections | lives in virtualizations; results are written back as discrete values |

## 2. The rules (Decided)

1. **Unit.** 1 B of data + 1 B of metadata. Nothing exists alone: there is always at least one recursion. The smallest meaningful unit is the dimension (a word).
2. **Composition.** Every level is made of 8 structures of the level below, data and metadata together: the relation is always 1 : 8. At most 8 recursions.
3. **Dimension.** A vector + a function. Metadata are dimensions too; the function decides the role (dimensional polymorphism). Base case: the atom's metadata is an unsigned score.
4. **The void is zero.** Every structure not yet activated is a run of zeros: its value is known and it compresses to almost nothing.
5. **Address.** Identity is the path of octal digits; references are relative; a move leaves a forwarding pointer; only what was visited and saved exists.
6. **Ascent.** Input enters and climbs; at each level a shared function computes activations and keeps a beam of the best candidates.
7. **Descent.** From the top the mind descends, predicting the level below. Surprise = XOR of prediction and input.
8. **Score.** Surprise updates the scores along the path.
9. **Growth and pruning.** Explore 8 options, evaluate with MDL, prune what is useless, save the rest with a 1 : 8 relation (promotion or branching).
10. **Reorganization.** In sleep, structures move to shorten references when MDL improves.

**Cross-cutting criteria:** one economy criterion, prequential MDL oriented to prediction (bits of the model + bits of the errors on unseen data). Learning, compressing and organizing are the same operation.

## 3. Recursion and abstraction (Decided)

The two are independent: abstraction says what a structure is, recursion how much space it takes.

**Recursion level** (structure; stored in the first 3 bits of every structure):

| Recursion | Data | Hardware |
|---:|---:|---|
| 0 | 1 B | byte |
| 1 | 8 B | word |
| 2 | 64 B | cache line |
| 3 | 512 B | |
| 4 | 4 KiB | memory page |
| 5 | 32 KiB | |
| 6 | 256 KiB | |
| 7 | 2 MiB | large page |

**Abstraction level** (meaning; a dimension with its own operations; the 8 cognitive levels, a fixed dimension with its own structural rules):

| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| character | token | word | **concept = neuron** | idea | semantic network | sentence | thought |

The 8 axes of recursion have no names; their meaning comes from use. Only the abstraction axis is fixed.

## 4. The base of the core (Decided)

The first 3 bits of every structure are its recursion level. The exact bit layout and the golden vectors are in `claude/monade_v0.8.md`, section 4.

**Atom (recursion 0): the synapse.** It has no meaning outside a word; it selects one of 8 options and acts on it.

| Bits | Field | Values |
|---|---|---|
| 3 | recursion | `000` |
| 2 | logical function | AND, OR, XOR, NOT (functionally complete) |
| 3 | quantity | 0–7: one octal digit (a number, a multiplier, or one of the 8 neighbours) |

**Atom metadata (1 B, unsigned):** 255 = foundational, never pruned (set only by the author) · 2…254 = strength · 1 = to be deleted · 0 = deleted (void). Inhibition is the NOT operator, not a sign.

**Recursion 1: the word, polymorphic by its first 3 bits.**

| First 3 bits | Reading | Content (64 bits) | Metadata (64 bits) |
|---|---|---|---|
| `000` | **tensor of 8 atoms** (8 synapses; not yet a neuron) | 8 atoms | 8 strengths |
| `001` | **dimensional vector** | 24-bit dimensional address (8 dimensions × 3 bits, the first is the recursion) · 8-bit function · 32-bit value | 64 bits |

**The dimensional vector, byte-aligned:**

| Bytes | 0–2 | 3 | 4–7 |
|---|---|---|---|
| Field | address: recursion + 7 dimensions (24 bits) | function (8 bits) | value (32 bits: a mask, a quantity or else, depending on the operator) |

- Every field is byte-aligned: the function reads as a byte, the value as a 32-bit integer, with no bit shifting.
- **Capacity per recursion level:** 8⁷ ≈ 2.1 M addresses × 256 functions × 2³² values.
- **Polymorphism by address:** the address decides how bytes 3–7 are read (Logos, link, vector, 3D space…). A structure may use only some dimensions (e.g. 3 for a three-dimensional space) and leave the others at 0.
- **Links** (start 3 B · arrival 3 B · quantity 2 B) are children of their start dimension; their identity is their position among the children.
- **Reserved zone:** addresses whose digits 1 and 2 are `0` (prefix `00` after the recursion; 1/64 of the space). System dimensions, immutable by the mind, selected by digit 3: **0 input** · **1 Logos** · 2 links · 3 abstraction · 4 memory addresses · 5 scores and metadata · 6 order and time · 7 reserved for the author. The rest of the space is constructible. **D34 (2026-12-06):** superseded: no reserved zone inside the space; point 0 is a concept, Logos, memory addresses, scores and the author go to the kernel memory, input, links, abstraction and order become ordinary dimensions (`docs/spec/bits-v1.md`).
- **Point 0 and the input:** point 0 is the vector made only of zeros. The **input dimension** is dimension 0 of recursion 1 (address `001` followed by 21 zeros; the last 4 digits give the position in the input window), next to point 0, where every input passes. Raw text (UTF-8) stays in an input buffer, passes through point 0 without staying and becomes recursion-1 vectors of the input dimension (code point in the value). Memory keeps what is learned, not the corpus.
- **Logos** is reserved dimension 1. Byte 3 = 3-bit operator (GEN, LOAD, BIND, PERM, BUNDLE, MATCH, AND, CALL) + 5-bit local argument (one of 32 nearby positions); the value is a constant or a mask. Elementary logic lives at recursion 0 (4 functions × 8 arguments, scaled by 8 like the structure). Far references use the following words. Data and programs share one structure. **D34 (2026-12-06):** the function takes 5 bits, polymorphic by dimension and recursion; in Logos it is 3-bit operator + 2-bit mode (per operator); wider arguments go in the value or in following words.
- **Input gates:** atoms route incoming signals, each choosing one of 8 ways and applying its function.
- **Scars:** explored-and-deleted structures are remembered in a Bloom filter, decaying over time.
- The measure is deliberately coarse: precision comes from recursion.

## 5. Dimensions, tensors, neurons (Decided)

| Unit | Composition |
|---|---|
| dimension | one vector (+ function) |
| tensor | 8 vectors (atoms or dimensions) |
| metatensor = **neuron = concept** | 8 tensors (64 dimensions) |
| group of neurons (metatensor) | 8 neurons |
| neuron of higher order | 8 groups, and so on |

- Terms: *dimension* = a single vector; *metadimension* = a dimension spanning several levels; *tensor* = a union of dimensions or metadimensions.
- **Neurons are not predefined:** they are groups of dimensions already explored and saved. Branching opens 8 dimensions at once (a tensor); 8 branchings under one node form a neuron.
- **Affinities are dimensions.** Position follows the dominant affinity; others remain dimensions with references.
- Forms in different languages ("cane", "dog", "Hund") are dimensions of the same concept; senses ("pesca" fruit / sport) are different concepts sharing a form.
- Higher-order neurons reference their parts by address; they never copy them.

## 6. The space of points and identity (Decided)

- Potential space: 8⁶⁴ B ≈ 6.3 × 10⁵⁷ B (more than the atoms of the Earth); only visited points exist. A point costs at most 192 bits.
- **Address = identity.** Relative references: a sibling costs one octal digit, far structures more (good for MDL).
- **Moves:** a forwarding pointer at the old position; path compression on use; at most one forward per structure; cleanup in sleep.
- **Reorganization is learning:** bringing together what calls each other shortens references and lowers MDL (cf. self-organizing maps, word embeddings).
- **Distances:** hierarchical (XOR + leading zeros = level of the common ancestor; an ultrametric, as in 8-adic numbers) and numeric (difference of coordinates). Both are needed. Neighbours via a prefix tree (trie) and Hamming buckets.
- Unexplored vs explored-and-empty: zero vs scar (Bloom filter).

## 7. Learning (Decided unless marked)

| Mechanism | Changes | Learns |
|---|---|---|
| Mutation | content (bits) | what a thing is |
| Reorganization | position | what goes with what |
| Functions (the neural part) | how a dimension is read | how to interpret and predict |

**Cycle:** explore 8 options → evaluate (MDL) → prune → save with 1 : 8 → group into tensors and neurons.
- **Promotion:** one winner takes the space of the 8 and climbs one level (a unique vector, 8 times more detailed).
- **Branching:** several winners open a recursion with 8 new dimensions; unused places stay ideal (zero). The number of winners is variable.
- Minority residues are kept in compressed form.
- **Credit:** three-factor rule (activity × surprise) in 0.8.0; predictive coding later; counterfactual check in sleep.
- **Few data:** confidence intervals before promoting or pruning; optimistic exploration (bandit) inside the beam.
- **Eight learning methods**, chosen per circumstance by a selector (contextual bandit): 1 three-factor rule · 2 bit-flip counters (Bop) · 3 mutation and selection with MDL · 4 float shadow in a virtualization, discretization-aware (as BitNet) · 5 predictive coding · 6 Hebbian association · 7 reorganization · 8 distillation from an external teacher. **Version 0.8.0 uses 1, 3, 6.**

## 8. Neural role, virtualization, Transformer (Decided unless marked)

- **Geometry is memory and logic; functions are intuition.** The neural part realizes and learns the functions of dimensions, shared per axis and level.
- **Virtualization:** a temporary workspace that opens after some input (even a single "e"), holds read-only references to the active path plus buffers, allows floating point, has a step budget, and writes back only what passes MDL, in bits and integers.
- **Dimensional Transformer:** attention on differences between dimensions instead of float dot products: score = popcount(NOT(q XOR k) AND mask) or difference of octal measures; several dimensions combined; heads = dimensions; **table softmax** (subtract the max, a 65-entry exponential table, integer sum and division; temperature = choice of table; cf. I-BERT); weighted vote (tally) instead of weighted sum; LUT or ternary feed-forward; residual = XOR. Task: measure the distances between vectors inside the 8 Monadi of each level, with lateral communication between windows and ordering at the next level.
- **Windows** grow with the level (8^L potential elements) up to a cap of active elements; zeros do not take part (Proposed cap: 4,096).
- **Scaling:** the Transformer grows with the abstraction level: tiny at levels 1–3, small at 4–5 (~1–5 M parameters), a "small LLM of thoughts" at 6–8 (~25–100 M). Total of the order of 100 M parameters (Proposed). Knowledge lives in memory, not in weights (cf. RETRO, Large Concept Model).

## 9. The thinking cycle (Decided)

1. Input climbs as far as it can.
2. A virtualization opens; the Transformer traces the distances between the active dimensions and the context.
3. The type of output is a dimension: continuation, answer, deduction, question.
4. Descent from the highest level reached down to characters, with the beam at each level.
5. Output; write-back of what passes MDL; learning from the next real input (surprise).
- Shared functions must work both ways: up (encode) and down (generate). First version of the descent: associative (retrieve stored children).

## 10. Efficiency and physical layout (Decided)

- **Columns:** data and metadata in two parallel columns.
- **Arenas:** one contiguous block per recursion level and partition (8 × 8 = 64); regular sizes; append at the end; freed slots reused or compacted in sleep.
- **Reference (64 bits):** 32 bits arena index · 24 bits coordinates (8 octal digits) · 8 bits tiny vector. Scores stay in the metadata.
- **Alignment:** 64 B; recursion 4 = 4 KiB page; recursion 7 = 2 MiB large page.
- **Partitions:** 8, by the first octal digit; each partition written by one thread, merged in fixed order: deterministic.
- **Compute:** XOR and popcount on 256 bits (AVX2); PEXT/PDEP for polymorphic bit permutations; fast hashes (xxh3) for internal tables; BLAKE3 only for seed and identity.
- **Compression:** zeros are skipped; cold parts compressed with zstd.
- **Bounded-memory algorithms:** Space-Saving (top-k transitions = the beam), Lossy Counting (score, decay, pruning), prefix tree + Hamming buckets.
- **Disk:** one file per arena, 4 KiB pages, a readable manifest with the BLAKE3 of every page, snapshots written to a temporary file and renamed, positioned reads.
- **No kernel code, no `unsafe` for now.** Large pages, memory mapping and asynchronous I/O are Deferred: only when measurements justify them, in an isolated reviewed module.
- **Metrics from day one:** reading speed (≥ 10 MB/s of text per core), latency (< 1 ms per word, p50/p99), bytes per node, cache misses, bits per character.
- Worst case, the result is a hierarchical, content-addressed, compressing, self-organizing store that forgets with memory guarantees.

## 11. Scale (Proposed estimates)

- Data: tens of billions of tokens are reachable (Gutenberg, Wikipedia, Wikisource, open textbooks, dialogue). Rule of thumb: ~20 tokens per parameter (Chinchilla); a 100 M-parameter Transformer wants ~2 G tokens (~8 GB of text), ~1.5 days on an RTX 4060.
- With 64 GB of RAM: ~8 GB system, ~24 GB hot memory of the mind (~24 M concepts of 1 KiB), ~24 GB Transformer training, ~8 GB workspace.
- Goal: **powerful thought at reduced size.** Measured by quality per parameter, per byte, per training token, and cost per thought.

## 12. Languages (Decided direction)

Italian, English, German first; distant languages later (e.g. Chinese, Arabic, Finnish or Hungarian) to separate concept from form. UTF-8 at the input; a token never splits a character. Parallel corpora (Tatoeba, OPUS, Europarl) to verify that forms meet in the same concept. Concepts come from text (co-occurrences); dictionaries are used to verify.

## 13. Version 0.8.0 (Decided)

In a new repository created by the author; start document `claude/monade_v0.8.md`. The first complete, measurable system: text only, abstraction levels 1–4, no floating point, no learned Transformer (Hamming distance instead).
- Memory: atoms and dimensional vectors in columns; deduplication (64-bit hash + content check); void = zero; scars in a Bloom filter.
- Ascent: input buffer → point 0 → input gates → vectors of the input dimension → token → word → context of the last 8 words (position bound by permutation + XOR).
- Virtualization with Hamming: exact context, then shorter contexts (as PPM), then nearest contexts; candidates voted by the tally; beam of 8.
- Associative descent to characters.
- Score: +1 for good predictions (up to 254), −1 for wrong ones; new transitions start low; sleep decays; 1 → delete, 0 → deleted.
- Data: public-domain corpus of 100–500 MB in Italian, English and German, split by work (sealed test kept by the author). Baselines gzip, xz, zstd, PPMd.
- Measures: bits per character on held-out works; memory; time; ablations. Pre-registered criterion: beat gzip and approach PPMd. Its value is infrastructure and baseline.
- After 0.8.0: concepts from co-occurrences and several languages; learned dimensional Transformer in the virtualization; recursion 5–7, reorganization, full octal address; Logos programs, answers, Specchio on real structures.

## 14. Open

- Meaning of the 8-bit function field beyond the atom shape (which 256 operations, how they compose).
- `unsafe` for memory mapping and large pages (Deferred).
- Sleep: when, what, budget. Initial parameters (decay, thresholds, minimum evidence, confidence level, beam width), to be pre-registered before the first long run (Deferred).

## 15. Reconciliation with the code (Decided)

- New repository for 0.8.0, imitating the layout of 0.6.5 (`monade-core`, `monade-run`, `xtask` with `cargo all`, `tools/`, `docs/`, `prereg/`, `CONTEXT.md`, `CHANGELOG.md`, Rust 1.97.0, CI on Windows and Linux).
- Copied unchanged from 0.6.5: `word`, `space` (seed, hash, golden fingerprints), `origin`, `specs`, `record`, `tally`, `oracle`; `address` becomes the base of the dimensional address; `size` is extended to the byte and to partitions; Python tools kept.
- Not carried in 0.8.0: stars, HR, map, Specchio, HTML reports (they may return later). The 0.6.5 repository stays as history.
