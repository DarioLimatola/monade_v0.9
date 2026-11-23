# Monade

A binary, multi-dimensional AI architecture, built by recursion: the same rule at every
scale, relation always 1:8. Read `CONTEXT.md` first.

## Status: version 0.9.7

Today the Monade is a counting language model, close to PPM, that reads text and is measured
in bits per character. No neural network, no floating point.

- **Units:** the text is cut into units (a run of letters and digits up to 8 characters, or one
  other character); the context is the last 8 units.
- **Fixed memory:** contexts live in a table of fixed size, chosen at start, in 8 partitions
  (one thread each). A small context is one record of up to 8 links (unit and score); a large
  one branches 1:8 into a tree. When the table is full the weakest record gives way.
- **Prediction:** the contexts vote from the longest to the shortest, with escape and
  exclusion as in PPM (exclusion up to 256 units); the escape is learned per class of context
  (SEE); a new context inherits the order-0 probability of its unit (information inheritance);
  a unit never seen is spelled byte by byte.
- **Proof:** a range coder turns every prediction into real bytes; another new mind decodes
  them back to the same text.
- **Self-test:** the 18 checks run before every `learn` and `bench`; if one fails, nothing runs.

What is not built yet: words of several units, concepts, Logos programs, the mixer. The design
is in `docs/design/` (structure v8, constitution, grammar).

## Measures

Reference run on the author's PC (held-out fingerprint `a850a0d8ed79813f`, see
`prereg/v0.9.7.md`); bits per character, lower is better:

| | 0.9.6 | 0.9.7 |
|---|---|---|
| monade after training | 1.941 | **1.831** |
| monade frozen | 2.104 | 1.997 |
| monade cold (decoded identical) | 2.134 | 2.030 |
| plain PPM | 2.063 | 2.063 |
| gzip -9 | 2.735 | 2.735 |
| xz -9e | 2.150 | 2.150 |
| zstd -19 | 2.181 | 2.181 |
| PPMd (7-Zip) | 1.877 | 1.877 |

Trained, the mind beats PPMd; cold, it beats plain PPM and xz. The held-out measure takes
about 29 s (3 s in 0.9.6: exclusion); being optimized.

`bench` reads a folder of UTF-8 `.txt` files, one work per file. Each work goes to a
split by BLAKE3 of its path, modulo 10: 0–1 **test** (sealed, opened only with
`--unseal yes`, by the author), 2 **validation**, 3–9 **training**. It prints:

- `monade frozen-global`: every held-out work measured by the same trained mind, untouched
  (learning nothing; each work starts from the trained mind; before 0.9.8 the row `monade fro.`
  measured each work after the mind had read the earlier ones);
- `monade prequential` (before 0.9.8: `monade`): the trained mind reads the held-out works in
  order and learns while it reads; the history of the units goes on across works;
- `monade cold`: a new mind on the held-out text only — the fair match for compressors;
  real bytes from the range coder, decoded back by another new mind;
- `plain PPM`: the same units and contexts without scores, limits or sleep (baseline);
- `gzip -9` (always), `xz -9e`, `zstd -19`, `PPMd (7-Zip)` when installed;
- `PPMd conditional`, `xz conditional`: the compressor sees the training text the mind learned:
  (training + held-out) − training, per held-out character — the fair match for the trained rows.

Invalid UTF-8 is replaced by U+FFFD and counted (the report says how many: 0 on a clean
corpus); the held-out works are joined as they are, the same bytes for every cold row.

On Windows, install 7-Zip (<https://www.7-zip.org>) for PPMd; `xz` and `zstd` are found
if on `PATH`. The held-out text has a fingerprint: same fingerprint, same bytes, comparable
numbers.

## Commands (Windows PowerShell, in the repository folder)

Install Rust once: <https://rustup.rs> (`rustup-init.exe`); the version is fixed by
`rust-toolchain.toml`.

```powershell
cargo all                                           # every check, as in CI: must end "all checks passed"
cargo run -p monade-run -- check                    # the 18 checks, in words and numbers; saved in runs\
cargo run --release -p monade-run -- specchio       # the interface (or double click Specchio.cmd)
cargo run -p monade-run -- show                     # point 0 and the specifications
```

The reference run (corpus `C:\monade-data\ref-0.9.6`, see `prereg\v0.9.7.md`):

```powershell
[Console]::OutputEncoding = [Text.UTF8Encoding]::new()
cargo run --release -p monade-run -- bench --corpus C:\monade-data\ref-0.9.6 --memory 1 --held 2 --limit 20 | Tee-Object runs\ref-0.9.7.txt
```

The mind saved in `mind\`:

```powershell
cargo run --release -p monade-run -- learn                         # reads the training works of <data>\corpus (resumable)
cargo run --release -p monade-run -- read libro.txt                # reads one file
cargo run --release -p monade-run -- predict "Nel mezzo del "      # the 8 best next units
cargo run --release -p monade-run -- predict "Nel mezzo del " --length 20
cargo run --release -p monade-run -- sleep                         # one sleep
cargo run --release -p monade-run -- stats                         # what is in the mind
```

A mind saved by 0.9.6 is refused (no arena `see`): rename its folder and learn again.

Data (outside the repository): `MONADE_DATA` if set, else `D:\monade-data`, or
`C:\monade-data` without a D: drive. The corpus:

```powershell
cargo run -p monade-run -- tools corpus build --lang all    # every work of the Wikisource dumps -> <data>\corpus
cargo run -p monade-run -- tools pmc get --max-mb 500       # PMC Open Access, commercial use allowed
cargo run -p monade-run -- tools doctor                     # the Python tools (needs uv)
```

Where Rust 1.97.0 cannot be downloaded, `$env:RUSTUP_TOOLCHAIN = "stable"` overrides it.

## Layout

```
crates/monade-core   the engine: integers only, no unsafe, one dependency (blake3)
crates/monade-run    the command line: the only writer of point 0 and the specifications
crates/xtask         `cargo all`
fuzz/                fuzzing of the readers of point 0 and the specifications (nightly)
tools/               Python tools outside the mind (uv)
docs/design          structure v8, constitution, grammar, the parliament
docs/spec            the bit formats, golden vectors
docs/history         documents kept as written (the start document of 0.8.0)
prereg/              pre-registered experiments
```
