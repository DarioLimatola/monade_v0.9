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
//! | LOAD | `d = rot(word(D3, D4), V)` | `d ^= rot(word(D3, D4), V)` | `d = rot(tail, V)` | `d = rot(source(D4), V)` |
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
//! `source(k)` (B3, the plane of concepts): `k = 0` the group of the last 8 words, `1` the group
//! before it (8 words back), `2` the language of the last words.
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
//! let w = Window { ids: [7, 3, 0, 0, 0, 0, 0, 0], len: 2, tail: 5, ..Window::default() };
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
    /// The concept of the group before it (8 words back), if any (B3).
    pub group_before: Option<u16>,
    /// The language of the last words (the first digit of their concepts most frequent; 8:
    /// none) (B3).
    pub language: u8,
}

impl Default for Window {
    fn default() -> Self {
        Window {
            ids: [0; 8],
            concepts: [u16::MAX; 8],
            len: 0,
            tail: u32::MAX - 1,
            group: None,
            group_before: None,
            language: 8,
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
        src: u8,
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
            (LogosOp::Load, 3) => {
                if k > 2 {
                    return Err(LogosError::Operand);
                }
                Op::Group {
                    d,
                    rot,
                    src: k as u8,
                }
            }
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
                Op::Group { d, rot, src } => {
                    let x = match src {
                        0 => u32::from(w.group?) | 0x4000_0000,
                        1 => u32::from(w.group_before?) | 0x4000_0000,
                        _ if w.language < 8 => u32::from(w.language) | 0x2000_0000,
                        _ => return None,
                    };
                    r[d] = unit_vector(x).rotate_left(rot);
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
use crate::learnable::BLOCK;
/// The salt of the first candidate (the contexts of words of the mind use 2 … 4).
const SALT0: u32 = 16;

/// A program the search accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    /// The program.
    pub program: Verified,
    /// Bits saved on the second half of the buffer, beyond its cost (Q16).
    pub gain_q16: i64,
    /// Not among the enumerated candidates ([`candidates`]), whatever its salt: a program
    /// grown by mutation (B1).
    pub outside: bool,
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
    /// Mutants of the programs kept among the programs tried (B1, [`search_with`]).
    pub mutants: usize,
    /// Candidates left out as copies of a context of the base (with mutation, B3), or, in the
    /// plane of concepts, because they read the identity of a word.
    pub copies: usize,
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

/// The salt of the first candidate of the plane of concepts.
const SALT_CONCEPTS: u32 = 4096;

/// The candidates of the plane of concepts (B3), in a fixed order: the classes (1 … 3 digits)
/// of the last 0 … 4 words, with or without the tail, bound with nothing, the language, the
/// group, the group before it, or both groups. The six contexts of the plane written by hand
/// (0.9.13) are among them, as members of the family, not as seeds.
///
/// ```
/// use monade_core::logos::{concept_candidates, verify};
/// let c = concept_candidates();
/// assert!(c.iter().all(|p| verify(p).is_ok()));
/// assert_eq!(c.len(), 104);
/// ```
pub fn concept_candidates() -> Vec<Vec<Instr>> {
    let mut out = Vec::new();
    // Sources of LOAD mode 3: none, language, group, group before, both groups.
    let extras: [&[u8]; 5] = [&[], &[2], &[0], &[1], &[0, 1]];
    for n in 0..=4u8 {
        for digits in 1..=3u8 {
            if n == 0 && digits > 1 {
                continue;
            }
            for tail in [true, false] {
                for extra in extras {
                    if n == 0 && extra.is_empty() {
                        continue;
                    }
                    let mut code = Vec::new();
                    let mut have = false;
                    if tail {
                        code.push(Instr::new(LogosOp::Load, 2, [0; 5], 29));
                        have = true;
                    }
                    for p in 0..n {
                        code.push(Instr::new(
                            LogosOp::Load,
                            u8::from(have),
                            [0, 0, 0, p, digits],
                            (11 * u32::from(p) + 5) & 63,
                        ));
                        have = true;
                    }
                    for (j, &src) in extra.iter().enumerate() {
                        let rot = (41 + 17 * j as u32) & 63;
                        if have {
                            code.push(Instr::new(LogosOp::Load, 3, [2, 0, 0, 0, src], rot));
                            code.push(Instr::new(LogosOp::Bind, 1, [0, 2, 0, 0, 0], 0));
                        } else {
                            code.push(Instr::new(LogosOp::Load, 3, [0, 0, 0, 0, src], rot));
                            have = true;
                        }
                    }
                    let salt = SALT_CONCEPTS + out.len() as u32;
                    code.push(Instr::new(LogosOp::Gen, 1, [1, 0, 0, 0, 0], salt));
                    code.push(Instr::new(LogosOp::Call, 0, [0, 0, 1, 0, 0], 0));
                    if code.len() <= MAX_LEN {
                        out.push(code);
                    }
                }
            }
        }
    }
    out
}

/// Searches programs of the plane of concepts (B3): [`search_family`] over
/// [`concept_candidates`], the programs accepted different in what they read, no copy of a
/// context of the base and no identity of a word, the programs kept favoured (hysteresis).
pub fn search_concepts(
    buffer: &[(Window, u32)],
    warm: &[(Window, u32)],
    base: &[Verified],
    kept: &[Verified],
    shift: bool,
    max: usize,
    mutate: bool,
) -> Search {
    search_in(
        buffer,
        warm,
        base,
        kept,
        shift,
        max,
        mutate,
        &concept_candidates(),
        reads,
        true,
        true,
    )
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
    search_with(buffer, &[], base, kept, shift, max, false)
}

/// [`search`], and with `mutate` the programs kept grow (B1, Logos evolutive): every one
/// proposes its [`neighbours`] (8 mutations, verified, new), tried with the candidates, so the
/// `K` of the price grows with them; the mutations of a position go first to the positions of
/// the window that predict best where the base predicts worst (the residual).
pub fn search_with(
    buffer: &[(Window, u32)],
    warm: &[(Window, u32)],
    base: &[Verified],
    kept: &[Verified],
    shift: bool,
    max: usize,
    mutate: bool,
) -> Search {
    search_in(
        buffer,
        warm,
        base,
        kept,
        shift,
        max,
        mutate,
        &candidates(),
        word_positions,
        mutate,
        false,
    )
}

/// The word positions a program reads: two programs accepted by a search of [`candidates`]
/// read different words.
fn word_positions(code: &[Instr]) -> Vec<u8> {
    code.iter()
        .filter(|i| i.op == LogosOp::Load as u8 && i.mode < 2)
        .map(|i| i.d[3])
        .collect()
}

/// What a program reads, whatever its salt, its rotations and its order: the programs
/// accepted by a search of [`concept_candidates`] differ in it.
fn reads(code: &[Instr]) -> Vec<u8> {
    let mut r: Vec<[u8; 3]> = code
        .iter()
        .filter(|i| i.op == LogosOp::Load as u8)
        .map(|i| [if i.mode < 2 { 0 } else { i.mode }, i.d[3], i.d[4]])
        .collect();
    r.sort_unstable();
    r.dedup();
    r.concat()
}

/// [`search_with`] over another `family` of candidates (in a fixed order), the programs
/// accepted distinct by `key` (B3: the plane of concepts, [`concept_candidates`]).
#[allow(clippy::too_many_arguments)]
pub fn search_family(
    buffer: &[(Window, u32)],
    base: &[Verified],
    kept: &[Verified],
    shift: bool,
    max: usize,
    mutate: bool,
    family: &[Vec<Instr>],
    key: fn(&[Instr]) -> Vec<u8>,
) -> Search {
    search_in(
        buffer,
        &[],
        base,
        kept,
        shift,
        max,
        mutate,
        family,
        key,
        mutate,
        false,
    )
}

/// A program kept in its slot stays unless a new one gains more by this fraction (1/8):
/// a slot that changes program starts again, so it changes only for a clear gain. Without
/// positions to warm up on only: with them the cost of a change is measured (`warm`).
const STAY_SHIFT: u32 = 3;

/// The search itself; `evolve`: the candidates that read exactly what a context of the base
/// reads (a copy under another salt or rotation) are left out, and the programs kept stay
/// unless beaten by [`STAY_SHIFT`] (hysteresis).
///
/// `warm`: the positions read just before `buffer` (the cost of a change, learned). The base
/// and the programs kept learn on them first, as in the mind, where they have read all that
/// came before; a new program starts from nothing, as its slot would. So a new program takes
/// a slot only if it gains more, starting cold, than the program in it gains, warm: the bits
/// a change costs are measured, not set by a threshold. Empty: as before (with hysteresis).
#[allow(clippy::too_many_arguments)]
fn search_in(
    buffer: &[(Window, u32)],
    warm: &[(Window, u32)],
    base: &[Verified],
    kept: &[Verified],
    shift: bool,
    max: usize,
    mutate: bool,
    family: &[Vec<Instr>],
    key: fn(&[Instr]) -> Vec<u8>,
    evolve: bool,
    concepts_only: bool,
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
    for (_, y) in warm {
        distinct.insert(*y, ());
    }
    let u = distinct.len() as u64 + 1;
    let mut uni = crate::mix::fixed_map::<u32, u64>();
    let mut models: Vec<Counts> = base.iter().map(|_| Counts::default()).collect();
    let mut back = Vec::with_capacity(n);
    let mut base_cost = Vec::with_capacity(n);
    // The base is calibrated: an adaptive mixture of the frequency of the words and of the
    // contexts of words, so a candidate cannot gain only by smoothing a base that trusts sparse
    // contexts too much (the control of 2026-12-08 failed for that reason).
    let mut lam0 = LAMBDA_HALF;
    let mut back_warm = Vec::with_capacity(warm.len());
    let seen = warm.len();
    let steps = warm.iter().map(|(w, y)| (w, *y, true)).chain(
        buffer
            .iter()
            .enumerate()
            .map(|(i, (w, _))| (w, target(i), false)),
    );
    for (t, (w, y, warming)) in steps.enumerate() {
        let i = t.wrapping_sub(seen);
        let c = uni.get(&y).copied().unwrap_or(0);
        let p_uni = ((2 * c + 1) << 32) / (2 * t as u64 + u);
        let mut p_chain = p_uni;
        let keys: Vec<Option<u64>> = base.iter().map(|b| b.run(w)).collect();
        for (m, &key) in models.iter().zip(&keys) {
            p_chain = m.p(key, y, p_chain);
        }
        let p = mix2(p_uni, p_chain, lam0);
        lam0 = adapt(lam0, p_uni, p_chain, p);
        if warming {
            back_warm.push(p);
        } else {
            debug_assert_eq!(i, back.len());
            back.push(p);
            base_cost.push(crate::mix::cost_q16(p, 1 << 32) as i64);
        }
        *uni.entry(y).or_insert(0) += 1;
        for (m, key) in models.iter_mut().zip(keys) {
            m.add(key, y);
        }
    }
    let mut all: Vec<Verified> = kept.to_vec();
    let enumerated = family;
    all.extend(enumerated.iter().filter_map(|c| verify(c).ok()));
    if mutate && !kept.is_empty() {
        let rank = residual_rank(buffer, &target, &back, &base_cost);
        let mut seen: std::collections::BTreeSet<Vec<Instr>> =
            all.iter().map(|p| p.code().to_vec()).collect();
        for p in kept {
            for m in neighbours(p, &rank) {
                if seen.insert(m.code().to_vec()) {
                    all.push(m);
                    out.mutants += 1;
                }
            }
        }
    }
    if evolve {
        let copies: Vec<Vec<u8>> = base.iter().map(|b| reads(b.code())).collect();
        let before = all.len();
        all.retain(|p| !copies.contains(&reads(p.code())));
        out.copies = before - all.len();
    }
    if concepts_only {
        // The plane of concepts reads concepts, groups and the language, never the identity
        // of a word (the plane of words and the orders of units have those).
        let words = |p: &Verified| {
            p.code()
                .iter()
                .any(|i| i.op == LogosOp::Load as u8 && i.mode < 2 && i.d[4] == 0)
        };
        let before = all.len();
        all.retain(|p| !words(p));
        out.copies += before - all.len();
    }
    let unsalted: std::collections::BTreeSet<Vec<Instr>> =
        enumerated.iter().map(|c| unsalt(c)).collect();
    let mut l = Programs {
        buffer,
        warm,
        back_warm,
        shift,
        back,
        base_cost,
        all,
        max,
        key,
        kept: if evolve { kept.to_vec() } else { Vec::new() },
        found: Vec::new(),
    };
    out.tried = crate::learnable::learn(&mut l);
    out.found = l.found;
    for f in &mut out.found {
        f.outside = !unsalted.contains(&unsalt(f.program.code()));
    }
    out
}

/// A program with the constants of its `GEN` zeroed (the salts): two programs that differ only
/// there compute the same contexts under other keys.
fn unsalt(code: &[Instr]) -> Vec<Instr> {
    code.iter()
        .map(|i| {
            let mut i = *i;
            if i.op == LogosOp::Gen as u8 {
                i.v = 0;
            }
            i
        })
        .collect()
}

/// The positions of the window (0 … 7) in the order the mutations try them (B1): by the bits
/// the context of the word at that position alone saves over the base on the positions of the
/// first half where the base costs more than its median (the residual is high).
fn residual_rank(
    buffer: &[(Window, u32)],
    target: &dyn Fn(usize) -> u32,
    back: &[u64],
    base_cost: &[i64],
) -> [u8; 8] {
    let half = buffer.len() / 2;
    let mut sorted = base_cost[..half].to_vec();
    let mid = half / 2;
    let median = if sorted.is_empty() {
        0
    } else {
        *sorted.select_nth_unstable(mid).1
    };
    let mut score = [(0i64, 0u8); 8];
    for (p, sc) in score.iter_mut().enumerate() {
        let mut m = Counts::default();
        let mut lam = LAMBDA_START;
        let mut gain = 0i64;
        for (i, (w, _)) in buffer[..half].iter().enumerate() {
            let y = target(i);
            let key = (p < usize::from(w.len)).then(|| unit_vector(w.ids[p]) ^ p as u64);
            let pc = m.p(key, y, back[i]);
            let q = mix2(back[i], pc, lam);
            lam = adapt(lam, back[i], pc, q);
            if base_cost[i] >= median {
                gain += base_cost[i] - crate::mix::cost_q16(q, 1 << 32) as i64;
            }
            m.add(key, y);
        }
        *sc = (gain, p as u8);
    }
    score.sort_by_key(|&(g, p)| (core::cmp::Reverse(g), p));
    score.map(|s| s.1)
}

/// The mutations of a program (B1): 8 kinds, one neighbour each if it verifies and differs.
const KINDS: u64 = 8;
/// Tries of a kind before it gives up.
const TRIES: u64 = 4;

/// The neighbours of a program (B1, Logos evolutive): at most 8, one per kind of mutation —
/// (0) a word read as the tail or the group, (1) a rotation `V` changed, (2) a word read at
/// another position (the positions of `rank` first), (3) other digits of a concept, (4) one
/// more word read, (5) one word less, (6) the group bound in, (7) a position and digits
/// together. The random choices come from [`crate::mind::SEED`] and the program itself, so the
/// same program has the same neighbours on every machine; each is checked by [`verify`].
///
/// ```
/// use monade_core::logos::{neighbours, verify, words_program};
/// let p = verify(&words_program(&[0, 2], 0, true, 40)).unwrap();
/// let n = neighbours(&p, &[1, 3, 4, 5, 6, 7, 0, 2]);
/// assert!(!n.is_empty() && n.len() <= 8);
/// assert!(n.iter().all(|m| m != &p));
/// assert_eq!(n, neighbours(&p, &[1, 3, 4, 5, 6, 7, 0, 2]));
/// ```
pub fn neighbours(p: &Verified, rank: &[u8; 8]) -> Vec<Verified> {
    let mut h = SEED ^ 0x6c6f_676f_735f_6231;
    for i in p.code() {
        h = mix64(h ^ i.to_word().map_or(0, u64::from_le_bytes));
    }
    let mut out: Vec<Verified> = Vec::new();
    for kind in 0..KINDS {
        for t in 0..TRIES {
            let r = mix64(h ^ (kind << 8) ^ t);
            let Some(code) = mutate(p.code(), kind, r, rank) else {
                continue;
            };
            if let Ok(m) = verify(&code) {
                if &m != p && !out.contains(&m) {
                    out.push(m);
                    break;
                }
            }
        }
    }
    out
}

/// One mutation of a kind (see [`neighbours`]); `None` if the kind does not apply.
fn mutate(code: &[Instr], kind: u64, r: u64, rank: &[u8; 8]) -> Option<Vec<Instr>> {
    let mut c = code.to_vec();
    let words: Vec<usize> = (0..c.len())
        .filter(|&i| c[i].op == LogosOp::Load as u8 && c[i].mode < 2)
        .collect();
    let read: Vec<u8> = words.iter().map(|&i| c[i].d[3]).collect();
    let pick = |n: usize| (r >> 16) as usize % n.max(1);
    let free = rank.iter().copied().find(|p| !read.contains(p));
    let last = c.len().checked_sub(1)?;
    match kind {
        0 => {
            let &i = words.get(pick(words.len()))?;
            let mode = 2 + (r & 1) as u8;
            if c[i].mode == 0 {
                c[i].mode = mode;
                c[i].d[3] = 0;
                c[i].d[4] = 0;
            } else {
                let d = c[i].d[0];
                c[i] = Instr::new(LogosOp::Load, mode, [6, 0, 0, 0, 0], c[i].v);
                c.insert(i + 1, Instr::new(LogosOp::Bind, 1, [d, 6, 0, 0, 0], 0));
            }
        }
        1 => {
            let rot: Vec<usize> = (0..c.len())
                .filter(|&i| c[i].op == LogosOp::Load as u8 || c[i].op == LogosOp::Perm as u8)
                .collect();
            let &i = rot.get(pick(rot.len()))?;
            c[i].v = (c[i].v + 1 + (r % 63) as u32) & 63;
        }
        2 => {
            let &i = words.get(pick(words.len()))?;
            c[i].d[3] = free?;
        }
        3 => {
            let &i = words.get(pick(words.len()))?;
            c[i].d[4] = (c[i].d[4] + 1 + (r % 3) as u8) % 4;
        }
        4 => {
            let p = free?;
            let digits = words.first().map_or(0, |&i| c[i].d[4]);
            let written = c[..last]
                .iter()
                .any(|i| i.d[0] == 0 && i.op != LogosOp::Call as u8);
            let v = (11 * words.len() + 3) as u32 & 63;
            c.insert(
                last,
                Instr::new(LogosOp::Load, u8::from(written), [0, 0, 0, p, digits], v),
            );
        }
        5 => {
            if words.len() < 2 {
                return None;
            }
            let i = words[pick(words.len())];
            let gone = c.remove(i);
            if gone.mode == 0 {
                // The next write of the register becomes its first.
                if let Some(j) = (i..c.len()).find(|&j| c[j].d[0] == gone.d[0]) {
                    if c[j].op == LogosOp::Load as u8 && c[j].mode == 1 {
                        c[j].mode = 0;
                    }
                }
            }
        }
        6 => {
            let rot = (r % 64) as u32;
            c.insert(last, Instr::new(LogosOp::Load, 3, [6, 0, 0, 0, 0], rot));
            c.insert(last + 1, Instr::new(LogosOp::Bind, 1, [0, 6, 0, 0, 0], 0));
        }
        _ => {
            let &i = words.get(pick(words.len()))?;
            c[i].d[3] = free?;
            c[i].d[4] = (c[i].d[4] + 1 + (r % 3) as u8) % 4;
        }
    }
    Some(c)
}

/// The search of programs as a [`crate::learnable::Learnable`]: the candidates over the code
/// of the base (`back`, its cost at every position).
struct Programs<'a> {
    buffer: &'a [(Window, u32)],
    /// The positions before the buffer, and the code of the base on them (see [`search_in`]).
    warm: &'a [(Window, u32)],
    back_warm: Vec<u64>,
    shift: bool,
    back: Vec<u64>,
    base_cost: Vec<i64>,
    all: Vec<Verified>,
    max: usize,
    key: fn(&[Instr]) -> Vec<u8>,
    /// The programs kept, favoured by [`STAY_SHIFT`] (empty: no hysteresis).
    kept: Vec<Verified>,
    found: Vec<Found>,
}

impl Programs<'_> {
    fn target(&self, i: usize) -> u32 {
        let n = self.buffer.len();
        if self.shift {
            self.buffer[(i + n / 2) % n].1
        } else {
            self.buffer[i].1
        }
    }
}

impl crate::learnable::Learnable for Programs<'_> {
    type Candidate = Verified;

    fn propose(&self) -> Vec<Verified> {
        self.all.clone()
    }

    fn cost_bits(&self, p: &Verified) -> u64 {
        p.bits()
    }

    fn gains(&self, prog: &Verified) -> Vec<i64> {
        let mut m = Counts::default();
        let mut gains = Vec::with_capacity(self.buffer.len());
        // The program joins the base in an adaptive mixture that starts almost without it:
        // it gains only where its context predicts better than the base.
        let mut lam = LAMBDA_START;
        // A program kept has read what came before, as in its slot (its counts and its weight).
        if self.kept.contains(prog) {
            for ((w, y), &b) in self.warm.iter().zip(&self.back_warm) {
                let key = prog.run(w);
                let pc = m.p(key, *y, b);
                lam = adapt(lam, b, pc, mix2(b, pc, lam));
                m.add(key, *y);
            }
        }
        for (i, (w, _)) in self.buffer.iter().enumerate() {
            let y = self.target(i);
            let key = prog.run(w);
            let pc = m.p(key, y, self.back[i]);
            let p = mix2(self.back[i], pc, lam);
            lam = adapt(lam, self.back[i], pc, p);
            gains.push(self.base_cost[i] - crate::mix::cost_q16(p, 1 << 32) as i64);
            m.add(key, y);
        }
        gains
    }

    /// At most `max` programs, different by the key of the family (the word positions).
    fn apply(&mut self, mut accepted: Vec<(Verified, i64)>) {
        if !self.kept.is_empty() && self.warm.is_empty() {
            let kept = &self.kept;
            // A stable sort: ties keep the order of the cycle.
            accepted.sort_by_key(|(p, g)| {
                let bonus = if kept.contains(p) {
                    g.max(&0) >> STAY_SHIFT
                } else {
                    0
                };
                core::cmp::Reverse(g + bonus)
            });
        }
        let mut used: Vec<Vec<u8>> = Vec::new();
        for (prog, gain) in accepted {
            if self.found.len() == self.max {
                break;
            }
            let positions = (self.key)(prog.code());
            if used.contains(&positions) {
                continue;
            }
            used.push(positions);
            self.found.push(Found {
                program: prog,
                gain_q16: gain,
                outside: false,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const GOLDEN_SEARCH: [u64; 3] = [
        0x5e46_3bed_5bd2_b500,
        0xfeae_b39a_7343_c8e6,
        0xc2ae_2822_5b8c_4dbe,
    ];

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

    /// B3: LOAD mode 3 reads the group, the group before it or the language (`D4` 0, 1, 2),
    /// nothing when missing; `D4` above 2 is refused.
    #[test]
    fn the_sources_of_the_plane_of_concepts() {
        let load = |src| {
            verify(&[
                Instr::new(LogosOp::Load, 3, [0, 0, 0, 0, src], 5),
                Instr::new(LogosOp::Gen, 1, [1, 0, 0, 0, 0], 9),
                Instr::new(LogosOp::Call, 0, [0, 0, 1, 0, 0], 0),
            ])
        };
        assert_eq!(load(3), Err(LogosError::Operand));
        let mut w = Window::default();
        for src in 0..3 {
            assert_eq!(load(src).unwrap().run(&w), None);
        }
        w.group = Some(3);
        w.group_before = Some(3);
        w.language = 3;
        let keys: Vec<Option<u64>> = (0..3).map(|k| load(k).unwrap().run(&w)).collect();
        assert!(keys.iter().all(Option::is_some));
        assert_eq!(keys[0], keys[1]);
        assert_ne!(keys[0], keys[2]);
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

    /// The rule buffer of the tests: the next word is decided by the word 3 places back.
    fn rule_buffer() -> Vec<(Window, u32)> {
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
        (8..ids.len())
            .map(|i| {
                let mut w = Window {
                    len: 8,
                    ..Window::default()
                };
                for p in 0..8 {
                    w.ids[p] = ids[i - 1 - p];
                    w.concepts[p] = (mix64(u64::from(ids[i - 1 - p])) % 512) as u16;
                }
                (w, ids[i])
            })
            .collect()
    }

    /// A hash of what a search found: programs (as D34 words), gains, programs tried.
    fn search_hash(s: &Search) -> u64 {
        let mut h = mix64(s.tried as u64 ^ (s.positions as u64) << 32);
        for f in &s.found {
            for i in f.program.code() {
                h = mix64(h ^ u64::from_le_bytes(i.to_word().unwrap()));
            }
            h = mix64(h ^ f.gain_q16 as u64);
        }
        h
    }

    /// Golden (A1, 2026-12-09): the search gives exactly what it gave before the cycle was
    /// shared ([`crate::learnable`]), on the rule buffer, its control, and with a program kept.
    #[test]
    fn the_search_is_golden() {
        let buffer = rule_buffer();
        let base = [
            verify(&words_program(&[0], 3, true, 2)).unwrap(),
            verify(&words_program(&[0, 1], 0, true, 2)).unwrap(),
        ];
        let a = search(&buffer, &base, &[], false, 4);
        let b = search(&buffer, &base, &[], true, 4);
        let kept = [verify(&words_program(&[1, 4], 1, false, 99)).unwrap()];
        let c = search(&buffer, &base, &kept, false, 4);
        let got = [search_hash(&a), search_hash(&b), search_hash(&c)];
        assert!(!a.found.is_empty() && b.found.is_empty() && !c.found.is_empty());
        assert_eq!(got, GOLDEN_SEARCH, "{got:#x?}");
    }

    /// A buffer where the next word is decided by the word 1 back and the first digit of the
    /// concept of the word 3 back: no enumerated candidate reads both (they read every word
    /// with the same digits).
    fn mixed_buffer() -> Vec<(Window, u32)> {
        let n = MIN_POSITIONS + 2000;
        let mut x = 4242u64;
        let ids: Vec<u32> = (0..n + 8)
            .map(|_| {
                x = mix64(x);
                (x % 200) as u32
            })
            .collect();
        let concept = |id: u32| (mix64(u64::from(id) ^ 77) % 512) as u16;
        (8..n + 8)
            .map(|i| {
                let mut w = Window {
                    len: 8,
                    ..Window::default()
                };
                for p in 0..8 {
                    w.ids[p] = ids[i - 1 - p];
                    w.concepts[p] = concept(ids[i - 1 - p]);
                }
                let y = 1000
                    + (mix64(u64::from(w.ids[0]) << 8 | u64::from(w.concepts[2] & 7)) % 40) as u32;
                (w, y)
            })
            .collect()
    }

    /// B1: the neighbours of a program verify, differ from it, and do not depend on anything
    /// but the program and the ranking.
    #[test]
    fn neighbours_verify_and_are_fixed() {
        let rank = [0, 1, 2, 3, 4, 5, 6, 7];
        for c in candidates().iter().step_by(37) {
            let p = verify(c).unwrap();
            let n = neighbours(&p, &rank);
            assert!(!n.is_empty() && n.len() <= 8, "{}", n.len());
            assert!(n.iter().all(|m| m != &p));
            assert_eq!(n, neighbours(&p, &rank));
        }
    }

    /// B1 (and the gate of B3 in small): from a program kept that reads the right words with
    /// the wrong digits, the mutations reach a program outside the enumeration that beats every
    /// enumerated candidate; the control (targets moved) accepts nothing, mutants included.
    #[test]
    fn mutations_grow_a_program_outside_the_enumeration() {
        let buffer = mixed_buffer();
        let base = [verify(&words_program(&[0], 0, false, 2)).unwrap()];
        let plain = search(&buffer, &base, &[], false, 4);
        let best_enumerated = plain.found.iter().map(|f| f.gain_q16).max().unwrap_or(0);
        let mut kept = vec![verify(&words_program(&[0, 2], 1, false, 70)).unwrap()];
        let mut best = None;
        for _ in 0..3 {
            let s = search_with(&buffer, &[], &base, &kept, false, 4, true);
            assert!(
                s.mutants > 0 && s.tried + s.copies == kept.len() + candidates().len() + s.mutants
            );
            if let Some(f) = s.found.iter().find(|f| f.outside) {
                best = Some(f.clone());
                break;
            }
            kept = s.found.iter().map(|f| f.program.clone()).collect();
        }
        let f = best.expect("a program outside the enumeration");
        assert!(
            f.gain_q16 > best_enumerated,
            "{} vs {best_enumerated}",
            f.gain_q16
        );
        let control = search_with(
            &buffer,
            &[],
            &base,
            std::slice::from_ref(&f.program),
            true,
            4,
            true,
        );
        assert!(control.found.is_empty());
    }

    /// B3: the search of the plane of concepts leaves out the copies of the contexts of its base
    /// (the same words and digits under another salt or rotation), and its control accepts
    /// nothing.
    #[test]
    fn the_plane_of_concepts_copies_nothing() {
        let buffer = mixed_buffer();
        let base = [verify(&words_program(&[0], 1, true, 2)).unwrap()];
        let s = search_concepts(&buffer, &[], &base, &[], false, 8, true);
        assert!(s.copies >= 1);
        let copy = reads(base[0].code());
        assert!(s.found.iter().all(|f| reads(f.program.code()) != copy));
        let identity = |f: &Found| {
            f.program
                .code()
                .iter()
                .any(|i| i.op == LogosOp::Load as u8 && i.mode < 2 && i.d[4] == 0)
        };
        assert!(!s.found.iter().any(identity));
        assert!(search_concepts(&buffer, &[], &base, &[], true, 8, true)
            .found
            .is_empty());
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
