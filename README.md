# Monade

A binary, multi-dimensional AI architecture. Version 0.8.0: the first complete,
measurable mind on structure v8 — atoms (synapses), dimensional vectors, scores,
sleep — reading text and measured in bits per character. Read `CONTEXT.md` first.

## Commands (Windows: PowerShell or Command Prompt, in the repository folder)

```
cargo test                                   # all tests
cargo all                                    # every check, as in CI
cargo run --release -p monade-run -- specchio   # the interface (or double click Specchio.cmd)
cargo run -p monade-run -- show              # point 0 and the specifications
cargo run -p monade-run -- check             # verify, in words and numbers; saved in runs\
cargo run --release -p monade-run -- read libro.txt          # the mind reads a file (saved in mind\)
cargo run --release -p monade-run -- predict "Nel mezzo del "  # the 8 best next units
cargo run --release -p monade-run -- predict "Nel mezzo del " --length 20
cargo run --release -p monade-run -- sleep   # one sleep
cargo run --release -p monade-run -- stats   # what is in the mind
cargo run -p monade-run -- tools corpus build --lang all      # every work of the Wikisource dumps → <data>\corpus
cargo run -p monade-run -- tools pmc get --max-mb 500         # PMC Open Access, commercial use allowed
cargo run --release -p monade-run -- learn   # the saved mind reads the training works of <data>\corpus
cargo run --release -p monade-run -- bench   # bits per character vs compressors (on <data>\corpus)
cargo run -p monade-run -- tools doctor      # the Python tools (needs uv)
```

Install Rust once: <https://rustup.rs> (`rustup-init.exe`); the version is fixed by
`rust-toolchain.toml`.

## Measures

`bench` reads a folder of UTF-8 `.txt` files, one work per file. Each work goes to a
split by BLAKE3 of its path, modulo 10: 0–1 **test** (sealed, opened only with
`--unseal yes`, by the author), 2 **validation**, 3–9 **training**. It prints:

- `monade`: bits per character on validation after training (prequential);
- `monade cold`: a new mind on validation only — the fair match for compressors;
  real bytes from the range coder, decoded back by another new mind;
- `plain PPM`: the same units and contexts without scores, limits or sleep (baseline);
- `gzip -9` (always), `xz -9e`, `zstd -19`, `PPMd (7-Zip)` when installed.

On Windows, install 7-Zip (<https://www.7-zip.org>) for PPMd; `xz` and `zstd` are found
if on `PATH`. The pre-registered protocol is `prereg/v0.8-cycle.md`.

## Layout

```
crates/monade-core   the engine: integers only, no unsafe, one dependency (blake3)
crates/monade-run    the command line: the only writer of point 0 and the specifications
crates/xtask         `cargo all`
fuzz/                fuzzing of the readers of point 0 and the specifications (nightly)
tools/               Python tools outside the mind (uv)
docs/design          structure v8 (technical copy), the parliament
docs/spec            the bit formats, golden vectors
prereg/              pre-registered experiments
```
