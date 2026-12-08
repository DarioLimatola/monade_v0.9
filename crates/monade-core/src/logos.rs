//! Logos (0.9.13): the first interpreter of the internal language, and its first use: programs
//! that compute the key of a context of the plane of words ("programmed keys").
//!
//! A program is a short list of D34 words (`docs/spec/bits-v1.md`) of recursion 1 whose
//! function is `opcode (3) | mode (2)`; it lives in the kernel memory (arena `logos`), outside
//! the dimensional space. Before it runs it is checked once ([`verify`]) and pre-decoded into
//! operations ([`Verified`]); only a verified program runs, on 8 registers of 64 bits, with
//! integers only and wrapping arithmetic: the same result in debug and release, on every
//! machine. There are no jumps, so every program stops after at most [`MAX_LEN`] steps.
//!
//! The coordinates of a word are its operands: `D0` the register written, `D1` `D2` `D3` the
//! registers read (or `D3` a position in the window of words), `D4` the digits of a concept,
//! `D5 … D7` zero. `V` is a constant: a rotation, a mask, a salt, a distance, a primitive.
//!
//! | Opcode | Mode 0 | Mode 1 | Mode 2 | Mode 3 |
//! |---|---|---|---|---|
//! | GEN | `d = mix(V)` | `d = V · SALT` | `d = 0` | — |
//! | LOAD | `d = rot(word(D3, D4), V)` | `d ^= rot(word(D3, D4), V)` | `d = rot(tail, V)` | `d = rot(group, V)` |
//! | BIND | `d = a ^ b` | `d ^= a` | — | — |
//! | PERM | `d = rot(a, V)` | — | — | — |
//! | BUNDLE | `d = majority(a, b, c)` | — | — | — |
//! | MATCH | `d = [popcount(a ^ b) ≤ V]` | — | — | — |
//! | AND | `d = a & b` | `d = a & (V ‖ V)` | — | — |
//! | CALL | `return mix(a ^ b)` | `return mix(a ^ b)` if `c ≠ 0`, else no context | — | — |
//!
//! `word(p, k)` is the vector of the word `p` places back (0: the last one): with `k = 0` its
//! identity, with `k = 1 … 3` the first `k` digits of its concept. A word, a concept, a tail or
//! a group that is missing gives no context (as the contexts of words of the mind).
//! The only primitive now is `return` (`V = 0`).
//!
//! # Example
//!
//! ```
//! use monade_core::logos::{verify, Instr, Window};
//! use monade_core::vector::LogosOp;
//! // The key of the last word with the tail.
//! let p = verify(&[
//!     Instr::new(LogosOp::Load, 2, [0, 0, 0, 0, 0], 29),
//!     Instr::new(LogosOp::Load, 1, [0, 0, 0, 0, 0], 3),
//!     Instr::new(LogosOp::Gen, 2, [1, 0, 0, 0, 0], 0),
//!     Instr::new(LogosOp::Call, 0, [0, 0, 1, 0, 0], 0),
//! ])
//! .unwrap();
//! let w = Window { ids: [7, 3, 0, 0, 0, 0, 0, 0], concepts: [u16::MAX; 8], len: 2, tail: 5, group: None };
//! assert!(p.run(&w).is_some());
//! assert_eq!(p.run(&Window::default()), None);
//! ```

use crate::mix::mix64;
use crate::vector::{logos_function, logos_parts, Address, LogosOp, Vector, VectorError};
use core::fmt;

/// The longest program: 8 words (one tensor of 8 instructions).
pub const MAX_LEN: usize = 8;
/// Registers of the machine.
pub const REGISTERS: usize = 8;
/// The salt of `GEN` mode 1 (a kernel constant: the salt of the contexts of words).
pub const SALT: u64 = 0xc2b2_ae3d_27d4_eb4f;
/// The seed of the generated vectors of units (the same as the mind's).
const SEED: u64 = crate::mind::SEED;
/// The concepts flag of a word read by digits (as the contexts of concepts of the mind).
const CONCEPT_FLAG: u32 = 0x8000_0000;

/// The window a program reads: the last words (0: the last one), the tail, the group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// Ids of the last words (`u32::MAX`: a unit not yet in the dictionary).
    pub ids: [u32; 8],
    /// Their concepts (semantic octal addresses; `u16::MAX`: none).
    pub concepts: [u16; 8],
    /// How many words are in the window (0 … 8).
    pub len: u8,
    /// The last unit if it was not a word, else `u32::MAX - 1`.
    pub tail: u32,
    /// The concept of the group of the last 8 words, if any.
    pub group: Option<u16>,
}

impl Default for Window {
    fn default() -> Self {
        Window {
            ids: [0; 8],
            concepts: [u16::MAX; 8],
            len: 0,
            tail: u32::MAX - 1,
            group: None,
        }
    }
}

/// The vector of a unit in the generated space (as the mind's).
fn unit_vector(id: u32) -> u64 {
    mix64(SEED ^ u64::from(id))
}

/// One instruction, as written: opcode, mode, the operands `D0 … D4`, the constant `V`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Instr {
    /// The operator.
    pub op: u8,
    /// The mode (0 … 3).
    pub mode: u8,
    /// `D0 … D4` (`D5 … D7` are zero).
    pub d: [u8; 5],
    /// The constant.
    pub v: u32,
}

impl Instr {
    /// An instruction (not checked: see [`verify`]).
    pub fn new(op: LogosOp, mode: u8, d: [u8; 5], v: u32) -> Instr {
        Instr {
            op: op as u8,
            mode,
            d,
            v,
        }
    }

    /// The D34 word of the instruction (recursion 1).
    pub fn to_word(self) -> Result<[u8; 8], VectorError> {
        let f = logos_function(LogosOp::from_code(self.op & 7), self.mode)?;
        let mut digits = [0u8; 8];
        digits[..5].copy_from_slice(&self.d);
        Ok(Vector::new(1, f, Address::from_digits(digits)?, self.v)?.to_bytes())
    }

    /// From a D34 word (recursion 1, coordinates `D5 … D7` zero).
    pub fn from_word(b: [u8; 8]) -> Result<Instr, LogosError> {
        let v = Vector::from_bytes(b).map_err(LogosError::Word)?;
        if v.recursion() != 1 {
            return Err(LogosError::Recursion(v.recursion()));
        }
        let (op, mode) = logos_parts(v.function());
        let digits = v.coords.digits();
        if digits[5..].iter().any(|&x| x != 0) {
            return Err(LogosError::Operand);
        }
        let mut d = [0u8; 5];
        d.copy_from_slice(&digits[..5]);
        Ok(Instr {
            op: op as u8,
            mode,
            d,
            v: v.value,
        })
    }
}

/// Why a program is refused. Never a panic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogosError {
    /// Empty, or longer than [`MAX_LEN`].
    Length(usize),
    /// Not a D34 word.
    Word(VectorError),
    /// A Logos word has recursion 1.
    Recursion(u8),
    /// A mode the operator does not have (step, opcode, mode).
    Mode(usize, u8, u8),
    /// An operand out of range (coordinates `D5 … D7`, a position, digits).
    Operand,
    /// A register read before it is written (step, register).
    Unwritten(usize, u8),
    /// A primitive that does not exist.
    Call(u32),
    /// The program does not end with `CALL` (return), or returns before its end.
    Return,
}

impl fmt::Display for LogosError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LogosError::Length(n) => write!(f, "a program has 1 to {MAX_LEN} words, not {n}"),
            LogosError::Word(e) => write!(f, "not a word: {e}"),
            LogosError::Recursion(r) => write!(f, "a Logos word has recursion 1, not {r}"),
            LogosError::Mode(i, op, m) => write!(f, "step {i}: opcode {op} has no mode {m}"),
            LogosError::Operand => write!(f, "an operand is out of range"),
            LogosError::Unwritten(i, r) => write!(f, "step {i}: register {r} read before written"),
            LogosError::Call(p) => write!(f, "primitive {p} does not exist"),
            LogosError::Return => write!(f, "a program ends with CALL, and only there"),
        }
    }
}

impl std::error::Error for LogosError {}

/// One pre-decoded operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Mix {
        d: usize,
        v: u64,
    },
    Salt {
        d: usize,
        v: u64,
    },
    Zero {
        d: usize,
    },
    Word {
        d: usize,
        pos: usize,
        digits: u32,
        rot: u32,
        xor: bool,
    },
    Tail {
        d: usize,
        rot: u32,
    },
    Group {
        d: usize,
        rot: u32,
    },
    Bind {
        d: usize,
        a: usize,
        b: usize,
    },
    BindInto {
        d: usize,
        a: usize,
    },
    Perm {
        d: usize,
        a: usize,
        rot: u32,
    },
    Bundle {
        d: usize,
        a: usize,
        b: usize,
        c: usize,
    },
    Match {
        d: usize,
        a: usize,
        b: usize,
        dist: u32,
    },
    And {
        d: usize,
        a: usize,
        b: usize,
    },
    Mask {
        d: usize,
        a: usize,
        m: u64,
    },
    Return {
        a: usize,
        b: usize,
        cond: Option<usize>,
    },
}

/// A program that passed [`verify`]: the only kind that runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    code: Vec<Instr>,
    ops: Vec<Op>,
}

/// Checks a program and pre-decodes it: 1 … [`MAX_LEN`] instructions, every mode defined,
/// operands in range, every register written before it is read, `CALL` (return, primitive 0)
/// last and only last.
pub fn verify(code: &[Instr]) -> Result<Verified, LogosError> {
    if code.is_empty() || code.len() > MAX_LEN {
        return Err(LogosError::Length(code.len()));
    }
    let mut written = [false; REGISTERS];
    let mut ops = Vec::with_capacity(code.len());
    for (i, ins) in code.iter().enumerate() {
        if ins.d.iter().any(|&x| x > 7) || ins.mode > 3 || ins.op > 7 {
            return Err(LogosError::Operand);
        }
        let [d, a, b, c, k] = ins.d.map(usize::from);
        let read = |r: usize| {
            if written[r] {
                Ok(r)
            } else {
                Err(LogosError::Unwritten(i, r as u8))
            }
        };
        let rot = ins.v & 63;
        let last = i + 1 == code.len();
        let op = match (LogosOp::from_code(ins.op), ins.mode) {
            (LogosOp::Gen, 0) => Op::Mix {
                d,
                v: u64::from(ins.v),
            },
            (LogosOp::Gen, 1) => Op::Salt {
                d,
                v: u64::from(ins.v),
            },
            (LogosOp::Gen, 2) => Op::Zero { d },
            (LogosOp::Load, m @ (0 | 1)) => {
                if k > 3 {
                    return Err(LogosError::Operand);
                }
                if m == 1 {
                    read(d)?;
                }
                Op::Word {
                    d,
                    pos: c,
                    digits: k as u32,
                    rot,
                    xor: m == 1,
                }
            }
            (LogosOp::Load, 2) => Op::Tail { d, rot },
            (LogosOp::Load, 3) => Op::Group { d, rot },
            (LogosOp::Bind, 0) => Op::Bind {
                d,
                a: read(a)?,
                b: read(b)?,
            },
            (LogosOp::Bind, 1) => {
                read(d)?;
                Op::BindInto { d, a: read(a)? }
            }
            (LogosOp::Perm, 0) => Op::Perm {
                d,
                a: read(a)?,
                rot,
            },
            (LogosOp::Bundle, 0) => Op::Bundle {
                d,
                a: read(a)?,
                b: read(b)?,
                c: read(c)?,
            },
            (LogosOp::Match, 0) => Op::Match {
                d,
                a: read(a)?,
                b: read(b)?,
                dist: ins.v.min(64),
            },
            (LogosOp::And, 0) => Op::And {
                d,
                a: read(a)?,
                b: read(b)?,
            },
            (LogosOp::And, 1) => Op::Mask {
                d,
                a: read(a)?,
                m: u64::from(ins.v) | (u64::from(ins.v) << 32),
            },
            (LogosOp::Call, m @ (0 | 1)) => {
                if ins.v != 0 {
                    return Err(LogosError::Call(ins.v));
                }
                if !last {
                    return Err(LogosError::Return);
                }
                Op::Return {
                    a: read(a)?,
                    b: read(b)?,
                    cond: if m == 1 { Some(read(c)?) } else { None },
                }
            }
            (op, m) => return Err(LogosError::Mode(i, op as u8, m)),
        };
        if last && !matches!(op, Op::Return { .. }) {
            return Err(LogosError::Return);
        }
        if let Op::Mix { d, .. }
        | Op::Salt { d, .. }
        | Op::Zero { d }
        | Op::Word { d, .. }
        | Op::Tail { d, .. }
        | Op::Group { d, .. }
        | Op::Bind { d, .. }
        | Op::BindInto { d, .. }
        | Op::Perm { d, .. }
        | Op::Bundle { d, .. }
        | Op::Match { d, .. }
        | Op::And { d, .. }
        | Op::Mask { d, .. } = op
        {
            written[d] = true;
        }
        ops.push(op);
    }
    Ok(Verified {
        code: code.to_vec(),
        ops,
    })
}

impl Verified {
    /// The instructions as written.
    pub fn code(&self) -> &[Instr] {
        &self.code
    }

    /// The length of the program in bits (its cost, MDL): per instruction 5 bits of function,
    /// 15 of operands, and the constant in an Elias-gamma code.
    pub fn bits(&self) -> u64 {
        self.code
            .iter()
            .map(|i| 20 + 2 * u64::from(32 - (i.v + 1).leading_zeros()) - 1)
            .sum()
    }

    /// Runs the program on a window: the key of its context, or `None` (no context).
    pub fn run(&self, w: &Window) -> Option<u64> {
        let mut r = [0u64; REGISTERS];
        for &op in &self.ops {
            match op {
                Op::Mix { d, v } => r[d] = mix64(v ^ SEED),
                Op::Salt { d, v } => r[d] = v.wrapping_mul(SALT),
                Op::Zero { d } => r[d] = 0,
                Op::Word {
                    d,
                    pos,
                    digits,
                    rot,
                    xor,
                } => {
                    if pos >= usize::from(w.len) {
                        return None;
                    }
                    let x = if digits == 0 {
                        w.ids[pos]
                    } else {
                        let a = w.concepts[pos];
                        u32::from(crate::concepts::prefix(a, digits)) | CONCEPT_FLAG
                    };
                    let v = unit_vector(x).rotate_left(rot);
                    r[d] = if xor { r[d] ^ v } else { v };
                }
                Op::Tail { d, rot } => r[d] = unit_vector(w.tail).rotate_left(rot),
                Op::Group { d, rot } => {
                    let g = w.group?;
                    r[d] = unit_vector(u32::from(g) | 0x4000_0000).rotate_left(rot);
                }
                Op::Bind { d, a, b } => r[d] = r[a] ^ r[b],
                Op::BindInto { d, a } => r[d] ^= r[a],
                Op::Perm { d, a, rot } => r[d] = r[a].rotate_left(rot),
                Op::Bundle { d, a, b, c } => {
                    let (x, y, z) = (r[a], r[b], r[c]);
                    r[d] = (x & y) | (x & z) | (y & z);
                }
                Op::Match { d, a, b, dist } => r[d] = u64::from((r[a] ^ r[b]).count_ones() <= dist),
                Op::And { d, a, b } => r[d] = r[a] & r[b],
                Op::Mask { d, a, m } => r[d] = r[a] & m,
                Op::Return { a, b, cond } => {
                    if cond.is_some_and(|c| r[c] == 0) {
                        return None;
                    }
                    return Some(mix64(r[a] ^ r[b]));
                }
            }
        }
        None
    }
}

/// The program of the context of the last `n` words (`digits`: 0 their identities, 1 … 3 the
/// first digits of their concepts), with the tail if `tail`, salted by `salt`: the family of
/// programs the search explores ([`crate::mind::Mind::train_logos`]). With `n` 2 … 4, no
/// concepts, the tail and salt `n` it computes exactly the key of the context of the last `n`
/// words of the mind (tested).
pub fn words_program(positions: &[u8], digits: u8, tail: bool, salt: u32) -> Vec<Instr> {
    let mut code = Vec::with_capacity(positions.len() + 3);
    let mut have = false;
    if tail {
        code.push(Instr::new(LogosOp::Load, 2, [0; 5], 29));
        have = true;
    }
    for (i, &p) in positions.iter().enumerate() {
        let mode = u8::from(have);
        code.push(Instr::new(
            LogosOp::Load,
            mode,
            [0, 0, 0, p, digits],
            (11 * i + 3) as u32,
        ));
        have = true;
    }
    code.push(Instr::new(LogosOp::Gen, 1, [1, 0, 0, 0, 0], salt));
    code.push(Instr::new(LogosOp::Call, 0, [0, 0, 1, 0, 0], 0));
    code
}

/// The positions a search needs at least (two halves of 16 blocks).
pub const MIN_POSITIONS: usize = 2 * 16 * BLOCK;
/// Positions of a block of the confidence bound (neighbouring positions are correlated).
const BLOCK: usize = 256;
/// Candidates kept after the first half, confirmed on the second.
const SHORTLIST: usize = 16;
/// The salt of the first candidate (the contexts of words of the mind use 2 … 4).
const SALT0: u32 = 16;

/// A program the search accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    /// The program.
    pub program: Verified,
    /// Bits saved on the second half of the buffer, beyond its cost (Q16).
    pub gain_q16: i64,
}

/// What a search did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Search {
    /// Programs tried (the `K` of the cost `log2 K`).
    pub tried: usize,
    /// Positions read.
    pub positions: usize,
    /// The programs accepted, best first.
    pub found: Vec<Found>,
}

/// Counts of the contexts of one model, for the Witten-Bell estimate.
#[derive(Default)]
struct Counts {
    ctx: crate::mix::FixedMap<u64, (u32, u32)>,
    link: crate::mix::FixedMap<(u64, u32), u32>,
}

impl Counts {
    /// The probability (Q32) of `w` after `key`, backing off to `back`.
    fn p(&self, key: Option<u64>, w: u32, back: u64) -> u64 {
        let Some(k) = key else { return back };
        let Some(&(t, d)) = self.ctx.get(&k) else {
            return back;
        };
        let c = u64::from(self.link.get(&(k, w)).copied().unwrap_or(0));
        ((c << 32) + u64::from(d) * back) / u64::from(t + d)
    }
    fn add(&mut self, key: Option<u64>, w: u32) {
        let Some(k) = key else { return };
        let c = self.link.entry((k, w)).or_insert(0);
        *c += 1;
        let e = self.ctx.entry(k).or_insert((0, 0));
        e.0 += 1;
        e.1 += u32::from(*c == 1);
    }
}

/// The candidates of the search, in a fixed order: the contexts of 1 to 3 of the last 8
/// words and of the last 4, 5, 6 words, by identity or by 1 … 3 digits of their concepts,
/// with or without the tail.
pub fn candidates() -> Vec<Vec<Instr>> {
    let mut out = Vec::new();
    let mut sets: Vec<Vec<u8>> = Vec::new();
    for a in 0..8u8 {
        sets.push(vec![a]);
        for b in a + 1..8 {
            sets.push(vec![a, b]);
            for c in b + 1..8 {
                sets.push(vec![a, b, c]);
            }
        }
    }
    // The longer contexts: the last 4, 5 and 6 words.
    for len in 4..=6u8 {
        sets.push((0..len).collect());
    }
    sets.sort_by_key(|s| (s.len(), s.clone()));
    for s in &sets {
        for digits in 0..4u8 {
            for tail in [true, false] {
                let salt = SALT0 + out.len() as u32;
                let code = words_program(s, digits, tail, salt);
                if code.len() <= MAX_LEN {
                    out.push(code);
                }
            }
        }
    }
    out
}

/// Weights of the adaptive mixtures, Q16: one half, and the start of a program.
const LAMBDA_HALF: u32 = 1 << 15;
const LAMBDA_START: u32 = 1 << 12;

/// The mixture `(1 − λ) a + λ b` of two probabilities (Q32), `λ` in Q16.
fn mix2(a: u64, b: u64, lam: u32) -> u64 {
    let l = u128::from(lam);
    (((u128::from(a) * ((1 << 16) - l)) + u128::from(b) * l) >> 16).max(1) as u64
}

/// One online step of the weight of a mixture on the log-likelihood (gradient
/// `(b − a) / mixture`, rate 1/256), integers only.
fn adapt(lam: u32, a: u64, b: u64, mixed: u64) -> u32 {
    let d = ((i128::from(b) - i128::from(a)) << 16) / i128::from(mixed.max(1));
    let d = d.clamp(-(8 << 16), 8 << 16) >> 8;
    (i128::from(lam) + d).clamp(0, 1 << 16) as u32
}

/// The integer square root.
fn isqrt(x: u64) -> u64 {
    if x < 2 {
        return x;
    }
    let mut r = (x as u128).isqrt() as u64;
    while r * r > x {
        r -= 1;
    }
    r
}

/// Searches the programs of [`candidates`] (and the programs `kept`, already in the slots)
/// that predict the next word of `buffer` (window, next word) better than the contexts of
/// words the mind already has (`base`, shortest first), as an MDL choice:
///
/// - every model is a code: Witten-Bell over each context of `base` in turn, over the
///   frequency of the words, counts updated only after each position (prequential); a
///   program is one more context above them (its gain is marginal);
/// - the gain of a program is the bits it saves over that code, minus its length
///   ([`Verified::bits`]);
/// - the first half chooses a shortlist; the second half confirms: a program is accepted if
///   its gain there, minus `log2 K` (`K` the programs tried: the price of choosing among
///   many), stays above 0 at the lower 95 % bound over blocks of 256 positions;
/// - at most `max` programs, with different word positions.
///
/// `shift` is the control: the next word is taken half a buffer away, so nothing should pass.
/// Deterministic: fixed order, fixed hasher, integers only.
pub fn search(
    buffer: &[(Window, u32)],
    base: &[Verified],
    kept: &[Verified],
    shift: bool,
    max: usize,
) -> Search {
    let n = buffer.len();
    let mut out = Search {
        positions: n,
        ..Search::default()
    };
    if n < MIN_POSITIONS || max == 0 {
        return out;
    }
    let target = |i: usize| {
        if shift {
            buffer[(i + n / 2) % n].1
        } else {
            buffer[i].1
        }
    };
    // The base code: unigram (Krichevsky-Trofimov on the words of the buffer), then the
    // context of the last 2 words.
    let mut distinct = crate::mix::fixed_map::<u32, ()>();
    (0..n).for_each(|i| {
        distinct.insert(target(i), ());
    });
    let u = distinct.len() as u64 + 1;
    let mut uni = crate::mix::fixed_map::<u32, u64>();
    let mut models: Vec<Counts> = base.iter().map(|_| Counts::default()).collect();
    let mut back = Vec::with_capacity(n);
    let mut base_cost = Vec::with_capacity(n);
    // The base is calibrated: an adaptive mixture of the frequency of the words and of the
    // contexts of words, so a candidate cannot gain only by smoothing a base that trusts sparse
    // contexts too much (the control of 2026-12-08 failed for that reason).
    let mut lam0 = LAMBDA_HALF;
    for (i, (w, _)) in buffer.iter().enumerate() {
        let y = target(i);
        let c = uni.get(&y).copied().unwrap_or(0);
        let p_uni = ((2 * c + 1) << 32) / (2 * i as u64 + u);
        let mut p_chain = p_uni;
        let keys: Vec<Option<u64>> = base.iter().map(|b| b.run(w)).collect();
        for (m, &key) in models.iter().zip(&keys) {
            p_chain = m.p(key, y, p_chain);
        }
        let p = mix2(p_uni, p_chain, lam0);
        lam0 = adapt(lam0, p_uni, p_chain, p);
        back.push(p);
        base_cost.push(crate::mix::cost_q16(p, 1 << 32) as i64);
        *uni.entry(y).or_insert(0) += 1;
        for (m, key) in models.iter_mut().zip(keys) {
            m.add(key, y);
        }
    }
    let mut all: Vec<Verified> = kept.to_vec();
    all.extend(candidates().iter().filter_map(|c| verify(c).ok()));
    out.tried = all.len();
    let half = n / 2;
    // The candidates in parallel, in fixed chunks: the result does not depend on the threads.
    let score = |prog: &Verified| {
        let mut m = Counts::default();
        let mut gains = Vec::with_capacity(n);
        // The program joins the base in an adaptive mixture that starts almost without it:
        // it gains only where its context predicts better than the base.
        let mut lam = LAMBDA_START;
        for (i, (w, _)) in buffer.iter().enumerate() {
            let y = target(i);
            let key = prog.run(w);
            let pc = m.p(key, y, back[i]);
            let p = mix2(back[i], pc, lam);
            lam = adapt(lam, back[i], pc, p);
            gains.push(base_cost[i] - crate::mix::cost_q16(p, 1 << 32) as i64);
            m.add(key, y);
        }
        let cost = (prog.bits() << 16) as i64;
        (gains[..half].iter().sum::<i64>() - cost, gains)
    };
    let chunk = all.len().div_ceil(8).max(1);
    let parts: Vec<Vec<(i64, Vec<i64>)>> = std::thread::scope(|sc| {
        let handles: Vec<_> = all
            .chunks(chunk)
            .map(|c| sc.spawn(move || c.iter().map(score).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });
    let mut scored: Vec<(i64, usize, Verified, Vec<i64>)> = parts
        .into_iter()
        .flatten()
        .zip(all)
        .enumerate()
        .map(|(ci, ((a, gains), prog))| (a, ci, prog, gains))
        .collect();
    scored.sort_by_key(|s| (core::cmp::Reverse(s.0), s.1));
    scored.truncate(SHORTLIST);
    let price = (crate::mix::log2_q16(out.tried as u64)) as i64;
    let mut confirmed: Vec<(i64, usize, Verified)> = Vec::new();
    for (_, ci, prog, gains) in scored {
        let b = &gains[half..];
        let blocks: Vec<i64> = b.chunks_exact(BLOCK).map(|c| c.iter().sum()).collect();
        let k = blocks.len() as i64;
        let sum: i64 = blocks.iter().sum();
        let mean = sum / k;
        let var = blocks
            .iter()
            .map(|&x| ((x - mean) as i128).pow(2))
            .sum::<i128>()
            / (k - 1).max(1) as i128;
        // 1.645 · sd · sqrt(k), in integers.
        let bound = 1645
            * isqrt((var.min(i128::from(u64::MAX)) as u64).saturating_mul(k as u64)) as i64
            / 1000;
        let gain = sum - ((prog.bits() << 16) as i64) - price;
        if gain - bound > 0 {
            confirmed.push((gain, ci, prog));
        }
    }
    confirmed.sort_by_key(|c| (core::cmp::Reverse(c.0), c.1));
    let mut used: Vec<Vec<u8>> = Vec::new();
    for (gain, _, prog) in confirmed {
        let positions: Vec<u8> = prog
            .code()
            .iter()
            .filter(|i| i.op == LogosOp::Load as u8 && i.mode < 2)
            .map(|i| i.d[3])
            .collect();
        if used.contains(&positions) {
            continue;
        }
        used.push(positions);
        out.found.push(Found {
            program: prog,
            gain_q16: gain,
        });
        if out.found.len() == max {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn the_verifier_refuses_what_it_must() {
        let ret = Instr::new(LogosOp::Call, 0, [0, 0, 0, 0, 0], 0);
        let gen = Instr::new(LogosOp::Gen, 0, [0; 5], 1);
        assert_eq!(verify(&[]), Err(LogosError::Length(0)));
        assert_eq!(verify(&[gen; 9]), Err(LogosError::Length(9)));
        // A register read before it is written.
        assert_eq!(verify(&[ret]), Err(LogosError::Unwritten(0, 0)));
        // A primitive that does not exist; a return before the end; no return.
        let mut bad = ret;
        bad.v = 1;
        assert_eq!(verify(&[gen, bad]), Err(LogosError::Call(1)));
        assert_eq!(verify(&[gen, ret, gen]), Err(LogosError::Return));
        assert_eq!(verify(&[gen, gen]), Err(LogosError::Return));
        // A mode the operator does not have; operands out of range.
        let perm3 = Instr::new(LogosOp::Perm, 3, [0; 5], 0);
        assert_eq!(verify(&[gen, perm3, ret]), Err(LogosError::Mode(1, 3, 3)));
        let deep = Instr::new(LogosOp::Load, 0, [0, 0, 0, 0, 4], 0);
        assert_eq!(verify(&[deep, ret]), Err(LogosError::Operand));
        assert!(verify(&[gen, ret]).is_ok());
    }

    #[test]
    fn words_are_read_written_and_refused() {
        let i = Instr::new(LogosOp::Load, 1, [3, 0, 0, 5, 2], 0xdead_beef);
        let w = i.to_word().unwrap();
        assert_eq!(Instr::from_word(w), Ok(i));
        // Recursion 2 is not Logos; a coordinate beyond D4 is refused.
        let mut r2 = w;
        r2[0] = (r2[0] & 31) | (2 << 5);
        assert_eq!(Instr::from_word(r2), Err(LogosError::Recursion(2)));
        let mut far = w;
        far[3] |= 1;
        assert_eq!(Instr::from_word(far), Err(LogosError::Operand));
    }

    #[test]
    fn a_missing_word_gives_no_context() {
        let p = verify(&words_program(&[0, 3], 0, false, 2)).unwrap();
        let mut w = Window {
            len: 3,
            ..Window::default()
        };
        assert_eq!(p.run(&w), None);
        w.len = 4;
        assert!(p.run(&w).is_some());
        let g = verify(&[
            Instr::new(LogosOp::Load, 3, [0; 5], 5),
            Instr::new(LogosOp::Call, 0, [0; 5], 0),
        ])
        .unwrap();
        assert_eq!(g.run(&w), None);
        w.group = Some(9);
        assert!(g.run(&w).is_some());
    }

    #[test]
    fn a_conditional_return_and_a_match() {
        // MATCH of a register with itself is 1: the context exists; with a far one, none.
        let code = |dist| {
            verify(&[
                Instr::new(LogosOp::Gen, 0, [0; 5], 1),
                Instr::new(LogosOp::Gen, 0, [1, 0, 0, 0, 0], 2),
                Instr::new(LogosOp::Match, 0, [2, 0, 1, 0, 0], dist),
                Instr::new(LogosOp::Call, 1, [0, 0, 1, 2, 0], 0),
            ])
            .unwrap()
        };
        let w = Window::default();
        assert!(code(64).run(&w).is_some());
        assert_eq!(code(0).run(&w), None);
    }

    /// A buffer where the next word is decided by the word 3 places back: the search finds a
    /// program that reads position 2 (the word 3 places before the next), and the control
    /// (targets moved half a buffer) finds nothing.
    #[test]
    fn the_search_finds_a_rule_and_the_control_does_not() {
        let mut ids = vec![0u32; MIN_POSITIONS + 20];
        let mut x = 12345u64;
        for i in 0..ids.len() {
            x = mix64(x);
            ids[i] = if i >= 3 {
                ids[i - 3] + 100
            } else {
                (x % 50) as u32
            };
            if ids[i] > 1000 {
                ids[i] = (x % 50) as u32;
            }
        }
        let buffer: Vec<(Window, u32)> = (8..ids.len())
            .map(|i| {
                let mut w = Window {
                    len: 8,
                    ..Window::default()
                };
                for p in 0..8 {
                    w.ids[p] = ids[i - 1 - p];
                }
                (w, ids[i])
            })
            .collect();
        let base = [verify(&words_program(&[0, 1], 0, true, 2)).unwrap()];
        let s = search(&buffer, &base, &[], false, 4);
        assert!(!s.found.is_empty());
        let reads: Vec<u8> = s.found[0]
            .program
            .code()
            .iter()
            .filter(|i| i.op == LogosOp::Load as u8 && i.mode < 2)
            .map(|i| i.d[3])
            .collect();
        assert!(reads.contains(&2), "{reads:?}");
        assert!(search(&buffer, &base, &[], true, 4).found.is_empty());
        // Deterministic.
        assert_eq!(search(&buffer, &base, &[], false, 4), s);
        // A program kept in a slot is tried again: still found.
        let kept = [s.found[0].program.clone()];
        let again = search(&buffer, &base, &kept, false, 4);
        assert_eq!(again.found[0].program, kept[0]);
        assert_eq!(again.tried, s.tried + 1);
    }

    /// The control on words with no rule (Zipf-like, independent) and sparse contexts of words
    /// in the base: the targets moved must give nothing, even to coarse contexts (concepts at
    /// 1 digit), which only smooth a base that is not calibrated (Dario's run, 2026-12-08).
    #[test]
    fn the_control_accepts_nothing_on_words_without_rules() {
        let n = MIN_POSITIONS * 2;
        let mut x = 777u64;
        let mut ids = Vec::with_capacity(n + 8);
        for _ in 0..n + 8 {
            x = mix64(x);
            // Zipf-like: small ids far more often.
            let r = (x >> 40) % 4096 + 1;
            ids.push((4096 / r) as u32);
        }
        let concept = |id: u32| (mix64(u64::from(id)) % 512) as u16;
        let buffer: Vec<(Window, u32)> = (8..n + 8)
            .map(|i| {
                let mut w = Window {
                    len: 8,
                    ..Window::default()
                };
                for p in 0..8 {
                    w.ids[p] = ids[i - 1 - p];
                    w.concepts[p] = concept(ids[i - 1 - p]);
                }
                (w, ids[i])
            })
            .collect();
        let base: Vec<Verified> = [(&[0u8][..], 3u8), (&[0, 1][..], 3), (&[0, 1, 2][..], 2)]
            .iter()
            .map(|(p, d)| verify(&words_program(p, *d, true, 2)).unwrap())
            .collect();
        let s = search(&buffer, &base, &[], true, 4);
        assert!(
            s.found.is_empty(),
            "{:?}",
            s.found.iter().map(|f| f.gain_q16 >> 16).collect::<Vec<_>>()
        );
        let s = search(&buffer, &base, &[], false, 4);
        assert!(s.found.is_empty(), "no rule: nothing to find");
    }

    #[test]
    fn the_candidates_verify() {
        let c = candidates();
        // The last 6 words with the tail do not fit in 8 instructions.
        assert_eq!(c.len(), 95 * 8 - 4);
        assert!(c.iter().all(|p| verify(p).is_ok()));
    }

    proptest! {
        /// Any 8 words: the verifier never panics, and what it accepts runs and stops.
        #[test]
        fn the_verifier_never_panics(words in proptest::collection::vec(any::<u64>(), 0..10)) {
            let code: Vec<Instr> = words
                .iter()
                .filter_map(|&x| Instr::from_word(x.to_le_bytes()).ok())
                .collect();
            if let Ok(p) = verify(&code) {
                let _ = p.run(&Window { len: 8, group: Some(1), ..Window::default() });
                prop_assert!(p.bits() > 0);
            }
        }

        /// A changed constant changes the key (the program is what it says).
        #[test]
        fn one_bit_changes_the_key(salt in 0u32..1000, bit in 0u32..32) {
            let w = Window { ids: [1, 2, 3, 4, 5, 6, 7, 8], len: 8, ..Window::default() };
            let a = verify(&words_program(&[0, 1], 0, true, salt)).unwrap();
            let b = verify(&words_program(&[0, 1], 0, true, salt ^ (1 << bit))).unwrap();
            prop_assert_ne!(a.run(&w), b.run(&w));
        }
    }
}
