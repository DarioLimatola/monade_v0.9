# Changelog

## 0.9.13 — unreleased (levels and Logos; experimental)

- **Two levels of the neural part (`mixer::Levels`, bench `--levels 1|2`, default 1):** two
  planes of 8 input slots (units: orders 0 … 6 and the longer of 7 and 8; words: the last 2, 3,
  4 words, the group, 4 slots of Logos); a first level of 4 mixers that all see every input,
  each with its own weight sets (top order × decision, top order × count, top word slot ×
  decision, first digit of the concept of the last word × decision); a final mixer that learns
  to join them (starts at the average); every mixer learns from its own error. The flag (new or
  known unit) the same way with 2 mixers. Integers only. One level is unchanged to the byte
  (golden test `the_mixer_of_one_level_is_unchanged`); a mind with two levels saves the arena
  `mixer` at version 4 (a mind of one level reads as before).
- **Logos, the first interpreter (`logos.rs`):** D34 words of recursion 1 (opcode | mode,
  operands in `D0 … D4`, constant in `V`), a verifier (1 … 8 words, every mode defined, every
  register written before it is read, `CALL` return last and only last, primitive 0 only), the
  pre-decoded program on 8 registers of 64 bits, wrapping integers. First use: a program
  computes the key of a context of the plane of words (in the same table). Tested: the program
  of the last k words gives exactly the key of the mind's context of k words.
- **Training of Logos (`Mind::train_logos`, `logos::search`; bench `--logos
  yes|no|control|ordinary`, `--logos-mb MB`):** after the first MB of training, 756 programs
  (1 to 3 of the last 8 words, the last 4 to 6, by identity or concept digits, with or without
  the tail) are tried on the last 16,384 words learned, as an MDL choice: prequential
  Witten-Bell over the context of the last 2 words; gain minus the length of the program;
  shortlist on the first half, confirmed on the second minus log2 K, at the 95 % lower bound
  over blocks of 256 words. At most 4 accepted, in the slots of Logos. `control` moves the
  targets (nothing should pass); `ordinary` puts 4 contexts written by the author in the same
  slots (control of capacity). Programs are saved in the new arena `logos` (optional: minds
  saved before read with no programs). Never trained while coding.
- **Logos learns along the training (Dario, 2026-12-08):** the search runs on the last 65,536
  words, against all the contexts of words the mind already has (the gain is marginal), and
  again at every sleep (`--sleep-every`): the programs in the slots compete with every
  candidate; a slot that changes program starts again in the mixer (`Mixer::reset_slot`). The
  bench defaults to two levels with Logos (`--levels 1` or `--logos no` to turn them off).
- **The gate of Logos is calibrated:** the base is an adaptive mixture of the frequency of the
  words and of their contexts, and a program joins it in an adaptive mixture that starts at
  1/16: a coarse context no longer gains by smoothing a base that trusts sparse contexts (the
  control accepted 4 programs on Dario's corpus; now 0).
- **Three levels (`--levels 3`, the bench default):** a third plane of 8 slots, the concepts:
  the language of the last 8 words (the first digit of their concepts most frequent), the
  language with the classes of the last 2 words, the classes of the last 4 words, their
  concepts at 2 digits, the group with the group 8 words before, the group before with the
  concept of the last word; 2 slots left for Logos. The 4th mixer is chosen by the language.
  Arena `mixer` version 5.

## 0.9.12 — unreleased (neural plan, first steps C and A; experimental)

- **Word format D34 replaces the v1 vector (`vector.rs`, `docs/spec/bits-v1.md`; Ludus v2
  §04):** recursion in its own 3 bits, 5-bit polymorphic function (Logos: operator + 2-bit
  mode), 8 true dimensions `D0 … D7`, value u32 LE. Point 0 is a concept; Logos, primitives,
  memory addresses, scores and the author move to the kernel memory, outside the space: every
  word is valid (the zero word reads as 8 atoms). Removed with v1: the reserved zone, the system
  dimensions by `d3`, the v1 link. `structure.golden` checks the new golden word. The v1 vector
  was never saved: no mind changes.

- **Vectors of groups (`vsa.rs`, test C):** up to 8 blocks of 512 bits bound to 8 fixed roles
  (XOR) and joined by majority (a 9th fixed block breaks the ties of an even number), the parts
  read back by the nearest known block (Hamming). The same function joins groups into sentences
  (recursion 1 : 8). Oracle + property tests. `monade-run words --vsa yes` measures it on the
  validation works, with thresholds fixed before the run. Not used by prediction.
- **Window over words (test A, `--words yes|no|control` in bench, default no):** the contexts
  of the last 2, 3, 4 words (spaces and signs skipped, with the unit after the last word), in
  the same table, as 3 more inputs of the octal mixer (`mixer::WORD_ORDERS`). `control`: the
  window skips the last 8 words. The arena `mixer` grows (version 2): minds saved before are
  refused. Off, the codes are unchanged (golden checks).
- **The mixer learns in training (`Mind::tune_mixer`, bench `--tune-mixer KB`, default 0):**
  before each training work is learned in bulk, the mixer learns on its first KB, coded by the
  mind as it is (frozen: the regime of the frozen-global measure); nothing else changes.
- **Gate of plan P1 (`monade-run words --predict yes`):** do the signatures of the words before
  (turned back by their position, order 1 and majority of order 3) rank the word after among
  the 8 nearest index vectors more often than its frequency? Groups: pair of the two words
  before seen or never seen in training; baseline of exact successors (information only);
  control with permuted signatures. Thresholds fixed in the code before the run. Measure only.
- **Concepts ordered by meaning (`concepts.rs`, `monade-run words --concepts yes`):** the
  semantic octal address of the words: split into 8 by the Hamming distance of their signatures
  (centres far apart, then majority rounds), each group again into 8, 3 levels (8, 64, 512
  concepts, 2 bytes per word; digit 0 the largest group). Measured: the words of each concept,
  the gold pairs sharing a prefix against chance, the descent (bits saved on the concept of
  the word after, given the concept of the word before) against permuted signatures.
- **Concepts in the mixer (`Mind::set_concepts`, bench `--concepts yes|no|control`, default
  no):** the window over words holds the concept of each word instead of its id; its 3
  contexts become the concept of the last word, of the last 2 (3 digits) and of the last 3
  (2 digits), with the tail, in the same table and the same mixer slots. The bench learns the
  addresses from signatures of the first 18 MB of training (4096 units, centred); `control`:
  addresses of permuted signatures. Not saved; encoder and decoder agree.
- **Concepts: rare words, reorganization, on by default.** Rare words take the concept of
  the most frequent word with the same ending (3 to 5 characters; `concepts::Lexicon`;
  `--concepts exact` without). 16,384 words get a concept from their signature
  (`--concept-words K`). `Mind::organize_concepts` reorganizes the concepts from new
  signatures starting from the last tree of centres, a word leaving its concept only if
  another is nearer by more than 16 bits (`concepts::organize`, `STAY`); the bench does it at
  every sleep with `--concept-reorganize yes` (signatures learned before training on
  `--concept-mb MB`, then on every training work). The bench turns the concepts on by
  default (`--concepts no` for the old predictor).
- **Concepts of higher order (groups):** `monade-run words --groups yes` measures the group of
  the last 8 words (majority of the centres of their concepts, bag or ordered) organized by
  8 with the same function (`concepts::Tree::locate`, `centre`). `Mind::organize_groups`:
  the mind organizes (and reorganizes, from its last tree) the concepts of the groups; the
  window gives the mixer a 4th context, the concept of the group of the last 8 words
  (2 digits) with the tail (`mixer::WORD_ORDERS` 4, arena `mixer` version 3). Bench
  `--groups yes|no`, on by default (with concepts; reorganized with them at every sleep).
- **How sure a bench number is (`stats.rs`):** the bench prints the 95 % interval of the
  frozen-global bits per character (bootstrap over the held-out works, 2000 rounds, fixed
  seed) and, with `--per-work FILE`, writes the cost of every work; `monade-run compare A B`
  gives B minus A on the works in common with its 95 % paired interval and the verdict
  (better, worse, not distinguishable). The vector of a group uses a table of the centres of
  the concepts (same numbers, faster).

## 0.9.11 — unreleased (memory plan, clean save)

0.9.9 (`tools/t11.ps1`, reference run and learn curve) had no entry; 0.9.10 is skipped.

- **bench `--save` saves the trained mind, not the measured one (P0).** The prequential measure
  makes the mind read the held-out works; `--save` saved the mind after it, so a saved mind had
  learned validation (or test) text. Now the mind is saved right after training, before any
  held-out work is read, with the list of the works it learned (arena `learned`, as `learn`
  does). `--save` with `--mind` or `--census` with `--mind` is refused. Test: the saved mind's
  arenas equal those of a mind trained alone on the same works; the list has every training work
  and no held-out one. **Minds saved by `bench --save` before 0.9.11 hold held-out text: do not
  measure them with `bench --mind`** (their `learned` list is empty: that is how to tell them).
- **bench `--census yes` (memory plan, phase 0):** after training, where the table goes
  (records, in use, contexts, nodes, leaves by number of links, share of leaf slots used) and,
  per order 1–8 along the training text, the positions with a record, the distinct contexts and
  those whose first guess is their parent's (candidates for pruning as redundant). Not saved;
  does not change the measures.
- **bench `--memory-mb MB`:** the table in megabytes, for the curve of bits per character
  against memory (`--memory GB` starts at 1 GB).
- **`tools/memory.ps1`:** the small profile (training 18 MB + held-out 2 MB, the held-out works
  of `t11.ps1`): bench at 64, 256 and 1024 MB, the census at 1024 MB.
- **Compact dictionary (`dict.rs`, memory plan phase 1):** the units in one byte arena with the
  end of each as `u32` and an open-addressing index of `u32` ids (the unit's fixed handle)
  compared in the arena: about 2 × length + 10 bytes per unit instead of 2 × length + 110 (two
  copies of a `String` and a map entry). Oracle property test. The arena `units` on disk is
  unchanged: minds of 0.9.8 still load; predictions and coding are identical (golden checks
  unchanged). `memory_bytes` counts the dictionary as it is.
- **Records of 56 bytes instead of 64 (memory plan, step A of `docs/design/record-48.md`):**
  every record held its key twice (the column of keys and its first word). The key is now read
  from the column only: `Rec = [u64; 6]`, `RECORD_BYTES = 56`; at equal bytes the table holds
  8/7 the records (+14 %). Same keys, parent links, eviction and codes. The arena `contexts` on
  disk is unchanged (each record still written as its key, then its words): minds of 0.9.8 load,
  with a table of 7/8 the bytes. The same `--memory` now holds more contexts, so measures at equal
  `--memory` are not equal to 0.9.8's: compare them on the curve of `tools/memory.ps1`.

## 0.9.8 — 2026-11-23 (v0.098: honest measures, consistent core, octal mixer, word signatures)

External code review (findings F-01 … F-16) and council 26. Summary on the developer subset
(fingerprint `a7fc95ed9e1e7ced`, 20 MB training, bits per character):

| | 0.9.7 | 0.9.8, vote | 0.9.8, mixer (default in bench) |
|---|---|---|---|
| frozen-global (new, honest: one untouched trained mind) | — (old "frozen" 2.052) | 2.264 | **2.107** |
| prequential (was "monade") | 1.787 | 1.784 | **1.639** |
| cold (decoded identical) | 1.910 | 1.910 | **1.778** |
| PPMd cold / PPMd conditional (same training) | 1.748 / — | 1.748 / 1.719 | 1.748 / 1.719 |

With the mixer the mind, trained, beats PPMd given the same training text (1.639 vs 1.719);
cold it is near PPMd (1.778 vs 1.748). Minds saved by 0.9.7 are refused (new arena `mixer`,
new bits in `contexts`): rename the folder and learn again.


- **Lost checkpoints are hard errors (F-03):** a `current.txt` that is malformed or names a
  missing generation, a generation without its manifest, an arena missing, of the wrong size or
  with a bad page: "checkpoint lost or corrupt", with how to go back to the previous generation
  (PowerShell `Set-Content` on `current.txt`); never a new mind. Only nothing saved gives a new
  mind; a mind of 0.9.0-alpha still loads. A save writes `gen-NNNNNN.tmp`, renames it, then
  switches `current.txt`; the previous generation is kept, and a save over a lost checkpoint is
  refused. Failure-injection tests for every case and for saves interrupted at each step.
- **Docs brought to 0.9.7 (F-13):** `bits-v1.md` and `score.rs` describe the deployed sleep (no
  score lowered; pruning only above 90 % down to 75 %; 2C; scars) and 255 as reserved and unused
  (format unchanged); `Score::decay` removed (unused); `mind.rs` module doc; `monade-run` usage
  (self-test, `--save`, `sleep`, `specchio` options).
- **Design:** `docs/design/addresses-and-planes.md` (Decided 2026-11-23, not yet implemented):
  plane `n` at recursion `n − 1`, addresses from learned features, the mixer as the gate, tests
  T6 and R17.
- **bench, frozen-global (F-01):** the row `monade fro.` measured each held-out work after the
  mind had read the earlier ones; now `monade frozen-global` measures every held-out work with
  the same trained mind, untouched, before any is read (dev bench: 2.052 → 2.269). `monade` is
  renamed `monade prequential` (unchanged); the report states the history policy at work
  boundaries (frozen-global: each work from the trained mind; prequential: history goes on).
- **bench, conditional baselines (F-07):** `PPMd conditional` (7-Zip, order 32, memory = the
  table, at most 4095 MB, from standard input) and `xz conditional` (training ≤ 64 MiB):
  (training + held-out) − training, on the training works the mind learned (`--limit` kept).
- **bench, text policy (F-09):** invalid UTF-8 is replaced by U+FFFD and counted; the counts
  are printed (training, held-out); the joined held-out text is documented.
- **bench, memory line:** table of the trained mind, cold minds, peak RSS (Linux `VmHWM`;
  "not measured" elsewhere).
- **Word signatures, plane 3 at recursion 2 (T6)** (`signature.rs`, `monade-run words`): every
  unit of the dictionary (the K most frequent, default 65,536) gets a learned 512-bit signature
  by random indexing: the GEN index vectors (name `unit.` + unit) of the neighbours within ±4
  units, turned by their relative position, are added to 512 `i16` counters (halved every
  16,384 adds, never saturated); the signature is their sign. Integers only; oracle and property
  tests. `words` prints the 8 nearest words (Hamming), measures T6 against `prereg/t6-pairs.txt`
  and saves the signatures as text. On `ref-0.9.6` (80 training works, 28 MB): 16 s, 187 MB.
  **T6 (a) passed**: within-language precision@8 27,777 ppm against a random baseline of 1,102
  (25.1×; hit@8 68 of 306 queries; en 20.7×, it 23.3×, de 67.8×). **(b) translations, the
  expected-negative control: 0 of 66** (monolingual signatures with independent index vectors do
  not align across languages). Explored: window 1/2/8, bag of neighbours, all units / words only,
  K 8,192, centering — none better than the pre-registered setting (`prereg/v0.9.8.md`).
- **Octal mixer (test T4, `mixer.rs`):** instead of escaping from the longest context to the
  shorter ones, every order 0–8 predicts together. A known unit is coded along the bits of its
  tag (the octal digits that branch the context trees), 3 binary decisions per digit; sides with
  no known unit cost nothing; coding stops when the bits identify one known unit (order 0 is a
  binary trie of the dictionary, derived, not saved). Per decision each order gives its counts
  through an adaptive map and a direct estimate; two logistic mixers (top order × decision,
  top order × total) averaged, then an adaptive map. A new unit: one known/new flag mixed the
  same way, then the spelling. Integers only (12-bit probabilities, Q16 weights, stretch and
  squash tables); every probability stays in 1–4095 of 4096 (a test sums the probability of
  every way out exactly to 1). `Mind::set_mixer(bool)` (not saved; the vote stays the core's
  default, so the golden checks do not change); `bench --mixer on|off`, default **on**. Learned
  state in a new arena `mixer` (337,080 bytes); minds saved without it are refused.
  Bulk learning does not teach the mixer (measured: reading the last 4096 / 32768 units of every
  work one by one gained ≤ 0.007 frozen, 0.001 trained, for much slower training).
  Hook for later planes: `PLANES` more inputs of the same decisions (grammar rule 7).
- `mix::log2_q16` reads arguments up to 4096 from a table (same values; the mixer's events).
- Measured (dev subset, `--memory 1 --held 2 --limit 20`, fingerprint `a7fc95ed9e1e7ced`),
  mixer off → on: trained 1.787 → **1.638**, frozen 2.052 → 2.058, cold 1.910 → **1.778**
  (decoded identical); held-out measure 8.6 / 8.3 s → 7.7 / 7.6 s; cold phase 9.9 s both
  (bounded by the plain-PPM thread); cold encode alone, CPU time: +34 %.
External code review, core state consistency (monade-core: `table.rs`, `mind.rs`, `see.rs`):

- **Orphans (F-04, invalid coding).** When a branched context (or a node below one) gave way for
  room, its children stayed; when the same key branched again they were found again, with links
  the new totals did not count: intervals past the total, overlapping ones, duplicate units. A
  collision-heavy property test (64 records per partition, deep splits, after every observation)
  found broken intervals. Now a record gives way with its whole subtree; a leaf that branches
  clears any stale record at its child keys (a mind saved by 0.9.7 may hold some until a sleep).
- **Ghost totals (F-04).** A child that gave way stayed counted in its ancestors' totals and in
  the head's distinct units until a sleep: valid, but wasted probability (dev bench: 40 681 of
  111 564 branched contexts, 1.4% of their totals; with a 64 MB table 44 163 of 44 281, 41%).
  Each child now keeps a link to its parent (index and digit, in free bits of the flags word;
  checked by key before use; set again by every sleep), and its ancestors forget its total and
  links when it gives way. Totals are exact after every observation (property-tested).
- **Exclusion is a set (F-05).** A unit listed twice by one context was excluded twice: the
  dictionary subtracted its count twice and a branched context its total twice (an interval
  could cross into the next unit's). Each unit is now excluded once, everywhere.
- **Bulk learning and SEE (F-02), a documented regime.** `learn_bulk` gives exactly the mind of
  `read` except two arenas: `see` (SEE does not learn in bulk) and the measures of `state`; the
  test now compares every other arena. Measured: SEE trained on the training text made the
  held-out text cost more — exactly by `read` (trained 1.791, frozen 2.058) or replayed in bulk
  without exclusion (1.791, 2.054) — than SEE left untrained (1.785, 2.049).
- **Limits (F-16).** SEE: saved cells above the halving limit are refused, the escape product
  saturates (at most 2⁴⁰), `d = 0` cannot underflow. Inheritance in 128 bits (no overflow at any
  count). Property tests: SEE cells and escapes, inheritance bounded and monotone, node totals
  saturating at `u32`, halving at 254 with exact totals, coder totals up to 2⁴⁸, every event of
  a tiny mind under pressure valid with decode(encode(x)) == x.

Dev bench (fingerprint `a7fc95ed9e1e7ced`; bits per character):

| | 0.9.7 | 0.9.8 (this part) |
|---|---|---|
| monade after training | 1.787 (1.7878) | **1.784** (1.7849) |
| monade frozen | 2.052 (2.0523) | **2.049** (2.0492) |
| monade cold | 1.910 (1.9103) | 1.910 (1.9101) |
| with a 64 MB table: trained / frozen | 2.070 / 2.334 | **1.958 / 2.223** |

## 0.9.7 — 2026-11-23 (v0.097: compression track)

Council 24. A fixed reference run was recorded on the author's PC (0.9.6, held-out fingerprint
`a850a0d8ed79813f`, see `prereg\v0.9.7.md`): trained 1.941 bpc, cold 2.134, plain PPM 2.063,
xz 2.150, **PPMd 1.877**. The prediction engine lost bits to plain PPM; measured with a harness
of PPM variants on the same held-out bytes, the causes were: exclusion only at leaves (+0.061),
the doorkeeper (+0.017), halving at score 254 (+0.032). Changes:

- **Exclusion up to 256 units** (`mind::EXCLUDE_MAX`): after an escape, the units of a context
  of up to 256 units are excluded, branched or not. Larger contexts exclude nothing (measured:
  little gain, much time). The excluded list is sorted; a branched context with exclusions is
  counted by visiting its units when they are few, by looking the excluded up when they are many
  (encoder and decoder choose alike).
- **SEE, secondary escape estimation** (`see.rs`): the escape weight is learned per class of
  context (order, distinct units, total in powers of two), starting from method C. Saved in a new
  arena `see`.
- **Information inheritance:** the first link of a new context starts from the order-0
  probability of its unit, with the initial frequency of PPMd (D. Shkarin). Read and bulk
  learning compute it at the same moment: they still give the same mind.
- **Self-test, ring 1:** the 18 checks run before every `learn` and `bench` (about 0.1 s); if one
  fails, nothing runs.
- A mind saved by 0.9.6 (no arena `see`) is refused with a clear message: rename its folder and
  learn again.
- Measured and not kept: admitting contexts at once while their bucket has room (the doorkeeper
  only under pressure) — cold better by 0.007, trained worse by 0.017 (the table fills with
  one-off contexts).

Measured on the developer's subset of the reference corpus (100 works, 20 MB training, 2 MB
held-out, fingerprint `a7fc95ed9e1e7ced`; bits per character, lower is better):

| | 0.9.6 | 0.9.7 |
|---|---|---|
| monade after training | 1.898 | **1.787** |
| monade frozen | 2.146 | 2.052 |
| monade cold (decoded identical) | 2.014 | **1.910** |
| plain PPM | 1.934 | 1.934 |
| xz -9e | 2.034 | 2.034 |

Cold monade now beats plain PPM. Time of the held-out measure: about 4 s → 15 s (exclusion);
training speed unchanged.

On the author's reference run (fingerprint `a850a0d8ed79813f`): trained 1.831 bpc (0.9.6:
1.941), frozen 1.997 (2.104), cold 2.030 (2.134); plain PPM 2.063, gzip 2.735, xz 2.150,
zstd 2.181, PPMd 1.877. Trained, the mind beats PPMd. Held-out measure about 3 s → 29 s.

### Part 2 (council 25)

- **Speed, same bits:** `Table::view` gathers each context once per prediction; the excluded set
  is a stamped mark per unit id (`Excluded`, membership in one read, clearing free); excluded
  units of a large context are looked up level by level. Held-out measure about 35 % faster on the
  developer machine; every number identical (property test against the 0.9.7 functions).
- **Sleep keeps what was learned (T10):** scores are never lowered. Sleep removes unreliable
  contexts (decision 2C) and, only when a partition is more than 90 % full, prunes links up to the
  lowest score that brings it under 75 %. With room it deletes nothing. A scar no longer blocks a
  link forever: it only asks for a second sighting. `Sleep` reports threshold and fill.
  T10 on the developer subset (`--sleep-every 2000`): 1.783 bpc vs 1.787 without sleep
  (old sleep 1.958, links 16.5 M → 3.7 M): **passed**.
- **Tools for the learn curve (T11):** `bench --mind M` (measure from a saved mind, never saved
  back), `bench --write-held FILE` (ids of validation and test works, Wikidata Q id when present),
  `learn --exclude FILE`. Commands in `prereg\v0.9.7.md`.
- **Documentation:** README for 0.9.7; `monade_v0.8.md` moved to `docs/history/`; arena `see`
  and the on-disk layout in `docs/spec/bits-v1.md`; `docs/design/constitution.md` and
  `grammar.md` (council 24); CONTEXT updated. Dead code removed (`Table::leaf_links`, `Links`).
- **Mixer prototype (outside the repo, T4):** coding a known unit digit by digit along its octal
  digits, each digit as 3 binary decisions mixed by two integer logistic mixers over orders 0–8,
  gave **−0.15 bpc cold** in the harness (1.923 → 1.772) with a valid code. To be written in the
  core next; speed and the warm (trained) gain still to be measured there.

## 0.9.6 — 2026-11-23 (v0.096: step 2b)

The author's sample of the corpus (90 works it/de/en from `C:\monade-data`) showed the 0.9
engine losing even to gzip on real text: the limit of 64 links per context dropped most followers
of short contexts ("di ", "the "), and training made it worse. Fixed:

- **Large contexts branch 1:8** (`table`): a full record becomes a node with 8 children chosen by
  an octal digit of the unit; nodes keep the total of each child, the head the number of distinct
  units and the strongest one. Finding, counting, coding and decoding a unit take one record per
  level (up to 8^9 units). Exclusion as in PPM after small contexts; a branched context adds none
  (still a valid code, proven by the decoder).
- **The doorkeeper:** a context gets a record the second time it is seen (one bit in a filter of
  its partition the first time): contexts seen once no longer push out the useful ones.
- **Atomic save:** a new generation folder (`mind\gen-NNNNNN`) is written whole, then
  `current.txt` is replaced (one rename) and the old generation removed; an interruption leaves the
  previous mind whole. A mind of 0.9.0 in the folder itself is read and replaced.
- **Frozen measure:** `bench` adds the trained mind measured without learning (`monade fro.`).
- `mind.rs` split: the spelling model and the coding sinks in `spelling.rs`.

Measured (bits per character, lower is better):

| | sample of the author's corpus | smoke corpus (licences) |
|---|---|---|
| monade cold, 0.9.0-alpha.2 | 3.783 | 1.279 |
| **monade cold, 0.9.6** | **3.114** | 1.251 |
| plain PPM | 3.134 | 1.122 |
| monade after training, 0.9.0-alpha.2 | 4.018 | 0.495 |
| **monade after training, 0.9.6** | **2.998** | 0.523 |
| monade frozen after training, 0.9.6 | 3.402 | — |
| gzip -9 / xz -9e | 3.264 / 2.924 | 1.782 / 0.993 |

On real text the mind now beats the plain PPM cold, and training helps again. The table format
changed: a mind saved by 0.9.0 must be learned again.

## 0.9.0-alpha.2 — 2026-11-22 (0.9, step 2: the engine)

Council 23, step 2, and decisions 1, 2C, 3B (`monade-0.9-decisions.md`).

- **Fixed arenas addressed by the context** (new module `table`): the contexts live in a table
  allocated once (`--memory GB`; 6 by default for `learn` and Specchio, 3 for `bench`), in
  buckets of 8 records chosen by the key, with the keys in a column of their own (a bucket's 8
  keys are one cache line). When a bucket is full the weakest record gives way: memory never
  grows, no more pruning passes. 64 bytes per record (56 + key), against about 100 before.
- **The linked dimension (decision 1):** a context with 8 links that meets a 9th links to a
  child record (key derived from the parent's, same partition), up to 8 records = 64 links.
- **Errors apart (decision 2C):** no −1 on the counts; each context counts the times its
  strongest link was not what came; sleep prunes a context wrong more often than it was used.
- **Space-Saving (decision 3B):** past 64 links the weakest gives way and the newcomer enters at
  its score + 1.
- **8 threads:** the first octal digit of the key chooses one of 8 partitions; `learn` and
  `bench` update each partition in its own thread, in text order (`Mind::learn_bulk`): the same
  mind as one thread (tested on random input). Works are read and decompressed ahead in another
  thread. Keys of the 8 orders in one pass; the sketch of the nearest context only when it is on.
- `learn` saves every 2 GB of text (a 6 GB table takes a while to write).

Smoke corpus (same as 0.8; 2-core test machine): training 0.7 → 2.4 MB/s; cold 1.389 → 1.279 bpc
(real bytes, decoded identical); after training 0.533 → 0.495; plain PPM 1.122.

## 0.9.0-alpha.1 — 2026-11-22 (0.9, step 1: data)

Council 23, step 1, with the data part of the planned 0.8.5. Engine unchanged: the numbers of
0.8.3 hold; compact contexts come with the fixed arenas of step 2 (the same code).

- **The corpus from the dumps:** `tools corpus build --lang it|de|en|all [--project
  wikisource|wikipedia]` reads a CirrusSearch dump once (streaming, 64 shards on disk, small
  memory), groups the pages of a work (root title and chapters), cleans (Unicode NFC, line ends,
  spaces, control characters), removes what is not text (under 2 000 characters, under 70 %
  letters), removes exact duplicates across the whole corpus and near duplicates (bottom-16
  sketch of word 5-grams, 8 shared) before any split. One `.txt.zst` per work, `works.jsonl`
  (title, Wikidata item, licence), `report.json` (what was removed and why), `card.json`.
  On the author's data: Italian Wikisource alone is 17 325 works and 1.1 GB of text, against
  358 works and 32 MB in the crawler's library.
- The flat export of 0.8.2 (`corpus\it`, `\de`, `\en`) would duplicate the new corpus: it is
  moved, not deleted, to `corpus-old`; `library export` now writes to `biblioteca-export`.
- **Wikipedia:** `tools dump get --lang it --project wikipedia` (CC BY-SA, its own folder and card).
- **PMC Open Access:** `tools pmc get --max-mb 500`: articles with a licence that allows
  commercial use (CC0, CC BY, CC BY-SA, CC BY-ND) from the public bucket on AWS (PMC Cloud
  Service, no account), one request at a time, resumable, licence recorded per article.
  Not yet tried against the live bucket: if its layout differs, the command says what it found.
- **The mind reads `.txt.zst`** (pure-Rust decoder `ruzstd`, MIT) in `learn` and `bench`.
- **Frozen benchmark:** `bench` measures at most `--held MB` (default 16) of held-out text in a
  fixed order and prints its fingerprint: the same fingerprint means the same bytes, so numbers
  of different versions compare.
- Memory ceiling by default 4 GB (hash tables may briefly need twice that while growing).
- Specchio › Library: Build corpus, PMC, Learn; Crawl kept for authors and links.
- Fixed while testing: shard writers shared one zstd compressor, which mixes frames.
- Fixed: Specchio › Read file read `.txt.zst` works as raw bytes (16 bpc of noise); now decompressed.
- Fixed on the author's Italian dump: shards were split with `splitlines()`, which also cuts
  at U+2028 and other separators left inside JSON strings; now only at line ends.

## 0.8.4 — 2026-11-22

- Crawler: a second guard. A line the screen cannot show (an old code page and "Č")
  is printed with a replacement character instead of stopping the crawl; the log file
  keeps it exactly (UTF-8). Test with a cp1252 output.

## 0.8.3 — 2026-11-22

Council 22 (code review of 0.8.2), items 1–3, and a crawler fix.

- **Crawler on Windows:** printing a name such as "Čapek" to a pipe stopped the crawl
  (`UnicodeEncodeError`, code page cp1252). The tools now always print UTF-8, and
  `monade-run` starts them with `PYTHONIOENCODING=utf-8`.
- **Memory ceiling without forgetting everything:** past the ceiling, the weakest
  contexts (whose strongest link has the lowest score) are removed down to three
  quarters of it, once; no global sleep, no scar, foundational links kept. Before, a
  mind at the ceiling slept up to 8 times at every work.
- **Predict tells the truth:** candidates ordered by their real probability (‰, the
  full vote with escapes and exclusion); the continuation shows the context order of
  each unit and a copy indicator (8 = a sequence recalled from what it read).
- The list of works read is saved with the mind, under one manifest (arena `learned`;
  a `learned.txt` of 0.8.2 is read and replaced).
- Specchio: Read file works by pieces of about 1 MB (the other rooms are not kept
  waiting); the tools folder is found from where the program lives.

## 0.8.2 — 2026-11-22

Council 21 (code review), items 1–5.

- **The measure is proven.** New module `coder`: a 64-bit range coder and a Fenwick
  tree. `Mind::encode` writes real bits, `Mind::decode` rebuilds the text bit for bit
  with a new mind that learns exactly as the encoder did (tested on any text). `bench`
  now reports the cold row from real bytes, decoded back: 1.389 bpc against 1.388
  measured on the smoke corpus.
- **Penalty fixed:** a wrong first choice now costs −1 in the context that made it
  (before: only when the longest context existed).
- **Learn from the corpus:** `monade-run learn` (and Specchio › Library › Learn) makes
  the saved mind read the training works, never validation or test; resumable
  (`mind\learned.txt`), saved every 256 MB. Training order mixed by hash (languages
  and authors interleaved), in `bench` too.
- **Memory:** a ceiling (`--memory GB`, default 8): above it the mind sleeps.
  Arenas are streamed to and from disk (no copy of the whole mind in memory); every
  page is checked while reading; arena names in the manifest are validated.
- **The Skeptic's baseline:** `bench` adds a plain PPM (same units and contexts,
  counts only, no limit of 8, no score, no sleep), cold.
- **Specchio:** room Library (status, crawl, export, learn), background jobs with a
  job bar and Stop, Read file accepts quoted paths ("Copy as path"), predict length,
  bench options; answers only when the `Host` is this computer (DNS rebinding).

Smoke measurement (same corpus as 0.8.0; validation 1.66 M characters):

| | after training | cold |
|---|---|---|
| monade 0.8.2 (8 links, penalty) | 0.533 | 1.389 |
| experiment: 32 links per context | 0.486 | 1.249 |
| experiment: no penalty | 0.505 | 1.375 |
| plain PPM (baseline) | — | 1.125 |
| gzip -9 / xz -9e | — | 1.672 / 0.995 |

The Skeptic was right on this corpus: the plain PPM beats the mind cold. The limit of
8 links per context costs about 0.14 bpc and the penalty about 0.01–0.03; the rest of
the gap comes from scores (saturation, halving, new links at 2). These are decisions
for the author (1:8 and the penalty are in structure v8): see council 21.

## 0.8.1 — 2026-11-22

- Specchio is back, rewritten for the mind of 0.8: `monade-run specchio` (or double
  click `Specchio.cmd`) opens one page on this computer only, with six rooms: Mind
  (stats, sleep), Read (a file or a pasted text), Predict (8 candidates and the
  continuation), Bench (in the background), Checks, Foundations.
- `bench` without `--corpus` uses `<data>\corpus` (`MONADE_DATA`, else `D:\monade-data`
  or `C:\monade-data`); a missing, empty or too small corpus is explained in words.
- `monade-tools library export`: every work of the crawler's library as one `.txt`
  (`<data>\corpus\<lang>\<work_id>.txt`), the corpus of `bench`.

## 0.8.0 — 2026-11-21

New repository, structure v8 (`docs/design/structure-v8.md`). The foundations of
0.6.5 are copied unchanged: point 0, the specifications, the seed
`0x4d4f4e4144450001` (locked), hash version 1, the golden fingerprints, the 16
foundation checks.

- `atom`: the atom (recursion 0), the synapse: `000 | logic (AND OR XOR NOT) |
  quantity 0–7`; the tensor of 8 atoms, one step 8 bits → 8 bits; the input gates.
- `vector`: the word (recursion 1) is polymorphic by its first 3 bits (void, 8 atoms,
  dimensional vector). The vector: 24-bit address (8 octal digits, `d0` = recursion),
  function byte, u32 value. Reserved zone `d1 = d2 = 0`, chosen by `d3`: 0 input,
  1 Logos, 2 links, 3 abstraction, 4 memory, 5 scores, 6 order, 7 the author. Links
  (start, arrival, quantity). Golden vectors in `docs/spec/bits-v1.md`.
- `score`: 255 foundational (only the author), 2–254 strength, 1 to delete, 0 deleted.
- `scars`: deletions remembered in a two-generation Bloom filter.
- `mix`: a fixed hasher (same tables on every machine); `log2` in Q16, integers only.
- `mind`: the reading cycle. Units (letters and digits, ≤ 8 characters; any other
  character alone); contexts of the last 8 units bound by permutation and XOR, every
  order 8…1, then the dictionary, then spelling byte by byte (PPM, escape method C,
  exclusion); 8 links per context; score +1 / −1, new links start at 2; sleep −1,
  deletion leaves a scar; the nearest context by Hamming distance of a majority
  sketch, as a setting (`--near`, off by default); arenas of 64-byte records.
- `monade-run`: new commands `read`, `predict`, `sleep`, `stats`, `bench`; the mind on
  disk: one file per arena, a manifest with BLAKE3 per 4 KiB page, written beside and
  renamed (no half-written mind). Two new checks: `structure.golden`,
  `mind.determinism` (18 in all).
- Removed from 0.6.5 (the stars, the HR relation, Specchio, the HTML report):
  they belong to the old structure.

Smoke measurement (not the pre-registered run; corpus: 1 042 licence texts from a
Linux system, 24 MB, English, very repetitive): validation 1.66 M characters —
monade 0.544 bpc after training, monade cold 1.382, gzip -9 1.672, xz -9e 0.995.
The same corpus showed (sleep every 2 M characters, nearest context at distance 20):
order 8 better than 6 and 3 (0.817 / 0.944 / 1.428); that sleep costs bits (order 8
without sleep: 0.559); the nearest context costs bits (without sleep: 0.559 at
distance 20, 0.550 at 14, 0.545 at 8, 0.544 off).
Hence `--near` off and no sleep by default until the pre-registered run.
