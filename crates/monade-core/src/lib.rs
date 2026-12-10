//! The core of the Monade.
//!
//! One rule at every scale: a Monade of any size is `8^k` words, and the same
//! word operations (XOR, AND, popcount, Hamming, majority) work on all of them.
//!
//! Modules, in the order they were written:
//!
//! - [`word`]: the 64-bit word, the 64-byte block, the bit operations.
//! - [`record`]: the readable text format shared by point 0 and the specifications.
//! - [`origin`]: point 0, an append-only log of foundations (empty for now).
//! - [`specs`]: the specifications, mutable with history, one locked entry (the seed).
//! - [`size`]: the sizes of the Monade (64 bits to 2 MB in powers of 8) and arenas.
//! - [`address`]: the octal address (a root and a path of base-8 digits), down to one bit.
//! - [`space`]: the generated space: vectors computed from an id and the seed (BLAKE3).
//! - [`tally`]: counters per bit, the first learning: the bit is the reading, the counter the memory.
//!
//! New in 0.8.0 (structure v8):
//!
//! - [`atom`]: the atom (recursion 0), the synapse; the tensor of 8 atoms; the input gates.
//! - [`vector`]: the dimensional vector, format D34 (2026-12-06): recursion 3 bits, function 5, 8 coordinates, value.
//! - [`score`]: the score byte (255 reserved and unused, 2–254 strength, 1 the weakest, 0 deleted).
//! - [`scars`]: what was explored and deleted, in a Bloom filter.
//! - [`mix`]: the fixed hasher of the tables and the integer logarithm.
//! - [`mind`]: the reading cycle: contexts, prediction, surprise, score, sleep.
//! - [`coder`]: the range coder that proves the code length; a Fenwick tree.
//!
//! New in 0.9:
//!
//! - [`table`]: the fixed table of contexts: buckets of 8, 1:8 trees, the doorkeeper, 8 partitions.
//! - [`spelling`]: the spelling of units never seen; the sinks of the coding events.
//! - [`see`]: secondary escape estimation, the escape learned per class of context (0.9.7).
//! - [`mixer`]: the octal mixer, every order predicting together bit by bit (0.9.8, T4).
//!
//! New in 0.9.8:
//!
//! - [`signature`]: word signatures (plane 3 at recursion 2): 512 bits learned by random indexing.
//!
//! New in 0.9.12:
//!
//! - [`vsa`]: vectors of groups: up to 8 blocks joined by role and majority, the parts readable back.
//! - [`concepts`]: the semantic octal address of the words: split by 8 on their signatures.
//! - [`logos`]: the first interpreter of Logos (D34 words, verifier, 8 registers) and the search of
//!   its programs (keys of contexts of the plane of words, chosen by MDL).
//! - [`learnable`]: one cycle for every structure that learns: propose, evaluate on the second
//!   half, accept by MDL (price `log2 K`, lower 95 % bound).
//!
//! No floating point, no `unsafe`; one dependency, `blake3`, for the generated space. Errors are values.

#![forbid(unsafe_code)]

pub mod address;
pub mod atom;
pub mod coder;
pub mod concepts;
pub mod dict;
pub mod exchange;
pub mod learnable;
pub mod logos;
pub mod mind;
pub mod mix;
pub mod mixer;
pub mod origin;
pub mod record;
pub mod scars;
pub mod score;
pub mod see;
pub mod signature;
pub mod size;
pub mod space;
pub mod specs;
pub mod spelling;
pub mod table;
pub mod tally;
pub mod vector;
pub mod vsa;
pub mod word;

#[cfg(any(test, feature = "oracle"))]
pub mod oracle;
