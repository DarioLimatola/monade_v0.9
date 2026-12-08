//! The octal mixer (0.9.8, test T4): the contexts of every order predict together.
//!
//! The vote of [`crate::mind`] asks the longest context first and escapes to a shorter one
//! (PPM). The mixer asks them all at once, bit by bit:
//!
//! - **A known unit** is coded along the bits of its tag ([`crate::table::tag`], the same
//!   octal digits that branch the context trees), lowest first: each octal digit is 3 binary
//!   decisions. A side that holds no known unit is skipped at no cost, and coding stops as
//!   soon as the bits read identify one known unit (the dictionary is a binary trie of the
//!   tags, with the count and the distinct units of every prefix: order 0).
//! - **At every decision** each order 0 … 8 whose context still holds units with the bits
//!   read so far gives two inputs: its counts on either side through an adaptive map
//!   (context: order, decision number, one unit left, count buckets) and a direct estimate
//!   from the counts. Two logistic mixers (weights chosen by top order × decision number, and
//!   by top order × total bucket) are averaged, then an adaptive map of the result refines it.
//! - **A new unit**: first one flag (known or new), mixed the same way from the totals and the
//!   distinct units of every context; then it is spelled ([`crate::spelling`]).
//!
//! Probabilities have 12 bits, weights 16 fractional bits, learning rate 4; every probability
//! is kept in `1 … 4095` of 4096, so every known unit keeps a probability of at least
//! `4096^-65` and the code is always valid. Integers only: the stretch and squash of the
//! logistic domain are tables. The encoder and the decoder compute the same decisions and
//! learn after each unit ([`Mixer::learn`]), so they stay equal.
//!
//! **Planes** (grammar rule 7: `predict(n) = mix(contexts(n), descend(predict(n+1)))`): a
//! plane above the units (word signatures, concepts) joins as more inputs of the same
//! decisions: raise [`PLANES`] and fill its slots in `Mixer::planes`; the saved weights keep
//! the number of inputs, so a mind saved with other planes is refused, not misread.
//!
//! # Example
//!
//! ```
//! use monade_core::mind::Mind;
//! let text = "the cat and the dog and the cat and the dog and the cat ".repeat(4);
//! let mut a = Mind::new();
//! a.set_mixer(true);
//! let (bytes, _) = a.encode(&text);
//! let mut b = Mind::new();
//! b.set_mixer(true);
//! assert_eq!(b.decode(&bytes).unwrap(), text);
//! ```

use crate::coder::Decoder;
use crate::mind::MAX_ORDER;
use crate::spelling::Sink;
use crate::table::{tag, Branch, Table};
use std::io::{self, Read, Write};

/// Orders 0 (the dictionary) to 8.
pub const ORDERS: usize = MAX_ORDER + 1;
/// Contexts of the last 2, 3 and 4 words (0.9.12, the attention window over words,
/// [`crate::mind::Mind::set_words`]), then the concept of the group of the last 8 words
/// ([`crate::mind::Mind::organize_groups`]): more inputs of the same decisions, after the orders.
pub const WORD_ORDERS: usize = 4;
/// The contexts that give inputs: the orders 0 … 8, then the word contexts.
pub const SLOTS: usize = ORDERS + WORD_ORDERS;
/// Inputs given by the planes above the units (none yet: the hook of grammar rule 7).
pub const PLANES: usize = 0;
/// Inputs of one decision: per order an adaptive map and a direct estimate, the planes, a bias.
pub const INPUTS: usize = 2 * SLOTS + PLANES + 1;
/// Classes of the decision number in the maps of the digits.
const CLASSES: usize = 16;
/// The count limit of the adaptive maps (their rate falls to 1/limit).
const LIMIT: u32 = 255;
/// Learning rate of the mixers of the digits and of the flag.
const LR: i32 = 4;
const LR_FLAG: i32 = 2;
/// Starting weight (Q16: one quarter) and the largest weight (Q16: 256).
const W0: i32 = 16384;
const W_MAX: i32 = 1 << 24;
/// Rate of the final adaptive maps (1/128).
const APM_RATE: i32 = 7;
/// Weight sets: top order × decision number (8); top order × total bucket (16); flag.
const SETS1: usize = ORDERS * 8;
const SETS2: usize = ORDERS * 16;
const SETS_FLAG: usize = ORDERS * 2;
const MAP_DIGITS: usize = SLOTS * CLASSES * 2 * 256;
const MAP_FLAG: usize = SLOTS * 2 * 256;
/// The bits of a tag.
const TAG_BITS: usize = 64;
/// Version of the saved arena.
const VERSION: u32 = 3;

/// Squash: the logistic of `d / 256`, as a 12-bit probability (`1 … 4095`, table and
/// interpolation, integers only).
///
/// ```
/// use monade_core::mixer::squash;
/// assert_eq!(squash(0), 2047);
/// assert!(squash(-2047) < 4 && squash(2047) > 4092);
/// assert!(squash(100) > squash(99));
/// ```
pub const fn squash(d: i32) -> i32 {
    const SQ: [i32; 33] = [
        1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994,
        3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094,
    ];
    if d > 2047 {
        return 4095;
    }
    if d < -2047 {
        return 1;
    }
    let w = d & 127;
    let i = ((d >> 7) + 16) as usize;
    (SQ[i] * (128 - w) + SQ[i + 1] * w + 64) >> 7
}

/// [`squash`] of every `d` in `-2047 … 2047`.
static SQUASH: [i16; 4095] = {
    let mut t = [0i16; 4095];
    let mut i = 0;
    while i < 4095 {
        t[i] = squash(i as i32 - 2047) as i16;
        i += 1;
    }
    t
};

/// [`squash`] from the table (`d` already in `-2047 … 2047`, as the mixers give it).
fn sq(d: i32) -> i32 {
    i32::from(SQUASH[(d.clamp(-2047, 2047) + 2047) as usize])
}

/// The inverse of [`squash`]: the smallest `d` whose squash reaches `p`.
static STRETCH: [i16; 4096] = {
    let mut t = [0i16; 4096];
    let mut next = 0usize;
    let mut x = -2047i32;
    while x <= 2047 {
        let v = squash(x) as usize;
        while next <= v {
            t[next] = x as i16;
            next += 1;
        }
        x += 1;
    }
    while next < 4096 {
        t[next] = 2047;
        next += 1;
    }
    t
};

/// Stretch: the logistic domain of a 12-bit probability (`-2047 … 2047`).
///
/// ```
/// use monade_core::mixer::{squash, stretch};
/// assert_eq!(stretch(2047), 0);
/// assert!(squash(stretch(3000)) >= 3000);
/// ```
pub fn stretch(p: i32) -> i32 {
    i32::from(STRETCH[p.clamp(1, 4095) as usize])
}

/// `2 / (2n + 3)` in Q16: the rate of an adaptive map seen `n` times.
static RATE: [u32; 1024] = {
    let mut t = [0u32; 1024];
    let mut i = 0;
    while i < 1024 {
        t[i] = (2 << 16) / (2 * i as u32 + 3);
        i += 1;
    }
    t
};

/// Counts below this read the direct estimate from a table.
const SMALL: usize = 32;

/// The direct estimate of small counts (see [`direct`]).
static DIRECT: [[i16; SMALL]; SMALL] = {
    let mut t = [[0i16; SMALL]; SMALL];
    let mut a = 0;
    while a < SMALL {
        let mut b = 0;
        while b < SMALL {
            let p = ((2 * b + 1) << 12) / (2 * (a + b) + 2);
            t[a][b] = STRETCH[if p < 1 {
                1
            } else if p > 4095 {
                4095
            } else {
                p
            }];
            b += 1;
        }
        a += 1;
    }
    t
};

/// The direct estimate of a bit from the counts on its two sides: the stretch of
/// `(2·n1 + 1) / (2·(n0 + n1) + 2)`.
fn direct(n0: u64, n1: u64) -> i16 {
    if n0 < SMALL as u64 && n1 < SMALL as u64 {
        return DIRECT[n0 as usize][n1 as usize];
    }
    st((((2 * n1 + 1) << 12) / (2 * (n0 + n1) + 2)) as i32)
}

/// [`stretch`] as an input of the mixers.
fn st(p: i32) -> i16 {
    STRETCH[p.clamp(1, 4095) as usize]
}

/// Count buckets of the map contexts: 0–4 alone, then wider and wider up to 2001 and more.
const fn bucket_of(n: u64) -> usize {
    match n {
        0..=4 => n as usize,
        5..=6 => 5,
        7..=9 => 6,
        10..=14 => 7,
        15..=22 => 8,
        23..=35 => 9,
        36..=60 => 10,
        61..=100 => 11,
        101..=200 => 12,
        201..=500 => 13,
        501..=2000 => 14,
        _ => 15,
    }
}

/// [`bucket_of`] of the counts below 2001.
static BUCKETS: [u8; 2001] = {
    let mut t = [0u8; 2001];
    let mut n = 0;
    while n < 2001 {
        t[n] = bucket_of(n as u64) as u8;
        n += 1;
    }
    t
};

fn bucket(n: u64) -> usize {
    if n < 2001 {
        usize::from(BUCKETS[n as usize])
    } else {
        15
    }
}

/// A count of each bucket, for the starting probability of a map cell.
const BUCKET_COUNT: [u64; 16] = [
    0, 1, 2, 3, 4, 5, 8, 12, 18, 28, 47, 80, 150, 350, 1000, 4000,
];

/// Adaptive probabilities: per cell 22 bits of probability and a 10-bit count.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Map(Vec<u32>);

impl Map {
    fn p(&self, cx: usize) -> i32 {
        (self.0[cx] >> 20) as i32
    }
    fn set(&mut self, cx: usize, p12: u64) {
        self.0[cx] = (p12.clamp(1, 4095) as u32) << 20;
    }
    fn update(&mut self, cx: usize, y: u8) {
        let v = self.0[cx];
        let n = v & 1023;
        let p = i64::from(v >> 10);
        let target = i64::from(y) << 22;
        let np =
            (p + (((target - p) * i64::from(RATE[n as usize])) >> 16)).clamp(64, (1 << 22) - 64);
        self.0[cx] = ((np as u32) << 10) | (n + 1).min(LIMIT);
    }
}

/// Weights of a logistic mixer, in sets chosen by a small context (Q16).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Weights {
    w: Vec<i32>,
    lr: i32,
}

impl Weights {
    fn new(sets: usize, lr: i32) -> Weights {
        Weights {
            w: vec![W0; sets * INPUTS],
            lr,
        }
    }
    /// The weighted sum of the inputs (only the two of every order in `mask`, the planes and
    /// the bias can be non-zero), Q8.
    fn dot(&self, set: usize, x: &[i16; INPUTS], mask: u16) -> i32 {
        let w = &self.w[set * INPUTS..(set + 1) * INPUTS];
        let mut s = 0i64;
        let mut m = mask;
        while m != 0 {
            let i = 2 * m.trailing_zeros() as usize;
            s += i64::from(x[i]) * i64::from(w[i]) + i64::from(x[i + 1]) * i64::from(w[i + 1]);
            m &= m - 1;
        }
        for i in 2 * SLOTS..INPUTS {
            s += i64::from(x[i]) * i64::from(w[i]);
        }
        (s >> 16).clamp(-2047, 2047) as i32
    }
    /// One step of gradient: a zero input changes nothing, so only those of `mask` move.
    fn update(&mut self, set: usize, x: &[i16; INPUTS], mask: u16, err: i32) {
        let e = err * self.lr;
        let w = &mut self.w[set * INPUTS..(set + 1) * INPUTS];
        let step = |w: &mut i32, x: i16| {
            *w = (*w + ((i32::from(x) * e + (1 << 13)) >> 14)).clamp(-W_MAX, W_MAX);
        };
        let mut m = mask;
        while m != 0 {
            let i = 2 * m.trailing_zeros() as usize;
            step(&mut w[i], x[i]);
            step(&mut w[i + 1], x[i + 1]);
            m &= m - 1;
        }
        for i in 2 * SLOTS..INPUTS {
            step(&mut w[i], x[i]);
        }
    }
}

/// An adaptive map of a stretched probability (33 buckets per context, interpolated).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Apm(Vec<u16>);

impl Apm {
    fn new(contexts: usize) -> Apm {
        Apm((0..contexts * 33)
            .map(|i| (squash((i % 33) as i32 * 128 - 2048) * 16) as u16)
            .collect())
    }
    /// The refined probability and the cell to update.
    fn p(&self, st: i32, cx: usize) -> (i32, usize) {
        let s = st.clamp(-2047, 2047) + 2048;
        let lo = cx * 33 + (s >> 7) as usize;
        let w = s & 127;
        let p = (i32::from(self.0[lo]) * (128 - w) + i32::from(self.0[lo + 1]) * w) >> 11;
        (p.clamp(1, 4095), lo + (w >> 6) as usize)
    }
    fn update(&mut self, cell: usize, y: u8) {
        let y = i32::from(y);
        let g = (y << 16) + (y << APM_RATE) - y - y;
        let t = &mut self.0[cell];
        *t = (i32::from(*t) + ((g - i32::from(*t)) >> APM_RATE)) as u16;
    }
}

/// One node of the dictionary trie: its children (0: none), the count and the distinct units
/// below it; a node with one unit is a leaf and names it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Node {
    ch: [u32; 2],
    count: u64,
    distinct: u32,
    id: u32,
}

/// The dictionary as a binary trie of the tags, lowest bit first (order 0 of the mixer): the
/// count and the distinct units of every prefix. Derived from the units and their counts,
/// so it is not saved: rebuilt when needed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Trie {
    nodes: Vec<Node>,
}

impl Trie {
    fn new() -> Trie {
        Trie {
            nodes: vec![Node::default()],
        }
    }

    /// The trie of the units `0 … n-1` with these counts.
    pub(crate) fn build(counts: &[u32]) -> Trie {
        let mut t = Trie::new();
        t.nodes.reserve(2 * counts.len());
        for (id, &c) in counts.iter().enumerate() {
            t.insert(id as u32);
            t.add(id as u32, u64::from(c));
        }
        t
    }

    /// A new unit (count 0): a leaf met on the way is pushed down until the two part.
    fn insert(&mut self, id: u32) {
        let g = tag(id);
        let mut node = 0usize;
        for j in 0..TAG_BITS {
            if self.nodes[node].distinct == 1 {
                let old = self.nodes[node];
                let c = self.nodes.len();
                self.nodes.push(Node {
                    ch: [0, 0],
                    count: old.count,
                    distinct: 1,
                    id: old.id,
                });
                self.nodes[node].ch[((tag(old.id) >> j) & 1) as usize] = c as u32;
            }
            self.nodes[node].distinct += 1;
            if self.nodes[node].distinct == 1 {
                self.nodes[node].id = id;
                return;
            }
            let b = ((g >> j) & 1) as usize;
            let mut c = self.nodes[node].ch[b] as usize;
            if c == 0 {
                c = self.nodes.len();
                self.nodes.push(Node::default());
                self.nodes[node].ch[b] = c as u32;
            }
            node = c;
        }
        // Tags are distinct (a bijective mix of the id): two units never share 64 bits.
    }

    /// Adds `n` to the count of `id` along its path.
    fn add(&mut self, id: u32, n: u64) {
        let g = tag(id);
        let mut node = 0usize;
        for j in 0..=TAG_BITS {
            self.nodes[node].count += n;
            if self.nodes[node].distinct <= 1 || j == TAG_BITS {
                return;
            }
            node = self.nodes[node].ch[((g >> j) & 1) as usize] as usize;
        }
    }

    /// The count and the distinct units of prefix `prefix` of `j` bits (tests).
    #[cfg(test)]
    fn prefix(&self, j: usize, prefix: u64) -> (u64, u32) {
        let mut node = 0usize;
        for b in 0..j {
            let n = &self.nodes[node];
            if n.distinct <= 1 {
                let inside = n.distinct == 1 && (tag(n.id) ^ prefix) & ((1u64 << j) - 1) == 0;
                return if inside { (n.count, 1) } else { (0, 0) };
            }
            node = n.ch[((prefix >> b) & 1) as usize] as usize;
            if node == 0 {
                return (0, 0);
            }
        }
        (self.nodes[node].count, self.nodes[node].distinct)
    }
}

/// Where the bits of a coding go: to a sink (measure, encoder) or from a decoder.
pub(crate) enum Io<'a, 'b> {
    /// Measures or encodes (the unit is known).
    Put(&'a mut dyn Sink),
    /// Decodes.
    Get(&'a mut Decoder<'b>),
}

impl Io<'_, '_> {
    /// One binary event: `p1` (of 4096) is the probability of a 1; `y` the bit to put.
    fn bit(&mut self, p1: i32, y: u8) -> u8 {
        let p = p1.clamp(1, 4095) as u64;
        match self {
            Io::Put(s) => {
                if y == 1 {
                    s.event(0, p, 4096);
                } else {
                    s.event(p, 4096 - p, 4096);
                }
                y
            }
            Io::Get(d) => {
                let y = u8::from(d.target(4096) < p);
                if y == 1 {
                    d.consume(0, p, 4096);
                } else {
                    d.consume(p, 4096 - p, 4096);
                }
                y
            }
        }
    }
}

/// The probability of what was put, in Q32 (a sink for [`crate::mind::Mind::predict`]).
pub(crate) struct Probe(pub(crate) u128);

impl Sink for Probe {
    fn wants_low(&self) -> bool {
        false
    }
    fn event(&mut self, _: u64, freq: u64, total: u64) {
        self.0 = self.0 * u128::from(freq) / u128::from(total.max(1));
    }
}

/// One decision as it was made, to learn from after the unit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Decision {
    flag: bool,
    y: u8,
    x: [i16; INPUTS],
    mask: u16,
    cells: [u32; SLOTS],
    s1: u16,
    s2: u16,
    d1: i32,
    d2: i32,
    apm: u32,
}

const NONE: u32 = u32::MAX;

/// The orders that gave inputs (their map cell is set).
fn mask_of(cells: &[u32; SLOTS]) -> u16 {
    cells
        .iter()
        .enumerate()
        .filter(|c| *c.1 != NONE)
        .fold(0, |m, (o, _)| m | 1 << o)
}

/// The learned state of the mixer: adaptive maps, weights, final maps (saved in the arena
/// `mixer`), and the dictionary trie (derived, not saved).
///
/// ```
/// use monade_core::mind::Mind;
/// let mut m = Mind::new();
/// m.set_mixer(true);
/// let a = m.read(&"one two three one two three ".repeat(3));
/// let b = m.read(&"one two three one two three ".repeat(3));
/// assert!(b.cost_q16 < a.cost_q16);
/// ```
#[derive(Clone, Debug)]
pub struct Mixer {
    digits: Map,
    flag: Map,
    w1: Weights,
    w2: Weights,
    wf: Weights,
    apm: Apm,
    apm_flag: Apm,
    prev_novel: bool,
    trie: Option<Trie>,
    trace: Vec<Decision>,
}

impl PartialEq for Mixer {
    /// The learned state (the trie is derived from the dictionary).
    fn eq(&self, o: &Mixer) -> bool {
        (&self.digits, &self.flag, &self.w1, &self.w2, &self.wf)
            == (&o.digits, &o.flag, &o.w1, &o.w2, &o.wf)
            && (&self.apm, &self.apm_flag, self.prev_novel) == (&o.apm, &o.apm_flag, o.prev_novel)
    }
}

impl Eq for Mixer {}

impl Default for Mixer {
    fn default() -> Self {
        Mixer::new()
    }
}

impl Mixer {
    /// A new mixer: every map cell starts at the estimate of its count buckets.
    pub fn new() -> Mixer {
        let mut digits = Map(vec![0; MAP_DIGITS]);
        for cell in 0..MAP_DIGITS {
            let (a, b) = (BUCKET_COUNT[cell / 16 % 16], BUCKET_COUNT[cell % 16]);
            digits.set(cell, ((2 * b + 1) << 12) / (2 * (a + b) + 2));
        }
        let mut flag = Map(vec![0; MAP_FLAG]);
        (0..MAP_FLAG).for_each(|cell| flag.set(cell, 400));
        Mixer {
            digits,
            flag,
            w1: Weights::new(SETS1, LR),
            w2: Weights::new(SETS2, LR),
            wf: Weights::new(SETS_FLAG, LR_FLAG),
            apm: Apm::new(SETS1),
            apm_flag: Apm::new(SETS_FLAG),
            prev_novel: false,
            trie: None,
            trace: Vec::new(),
        }
    }

    /// The dictionary trie, if it is kept now.
    pub(crate) fn trie(&self) -> Option<&Trie> {
        self.trie.as_ref()
    }

    /// Forgets the trie (bulk learning does not keep it; it is rebuilt when needed).
    pub(crate) fn forget(&mut self) {
        self.trie = None;
    }

    /// The dictionary learned one unit: new (count 0) and/or counted once more.
    pub(crate) fn observe(&mut self, id: u32, new: bool, counted: bool) {
        if let Some(t) = &mut self.trie {
            if new {
                t.insert(id);
            }
            if counted {
                t.add(id, 1);
            }
        }
    }

    /// Codes one unit and learns from it: `known` is the unit to put (None: a new unit; the
    /// decoder ignores it). Returns the unit coded (None: a new unit, to be spelled).
    pub(crate) fn unit(
        &mut self,
        table: &Table,
        counts: &[u32],
        chain: &[(i8, u64)],
        known: Option<u32>,
        io: &mut Io<'_, '_>,
    ) -> Option<u32> {
        let trie = self.trie.take().unwrap_or_else(|| Trie::build(counts));
        let mut trace = core::mem::take(&mut self.trace);
        trace.clear();
        let got = self.code(&trie, table, chain, known, io, &mut trace);
        self.learn(&trace, got.is_none());
        self.trie = Some(trie);
        self.trace = trace;
        got
    }

    /// Codes one unit without learning (frozen measure, prediction).
    pub(crate) fn code(
        &self,
        trie: &Trie,
        table: &Table,
        chain: &[(i8, u64)],
        known: Option<u32>,
        io: &mut Io<'_, '_>,
        trace: &mut Vec<Decision>,
    ) -> Option<u32> {
        let mut branch: [Option<Branch>; SLOTS] = [None; SLOTS];
        for &(order, key) in chain {
            if order >= 1 {
                branch[order as usize] = table.branch(key);
            }
        }
        let root = trie.nodes[0];
        if root.distinct == 0 || self.flag_bit(&branch, root, known.is_none(), io, trace) == 1 {
            return None;
        }
        Some(self.digits(trie, table, &mut branch, known.map_or(0, tag), io, trace))
    }

    /// The flag: a new unit (1) or a known one (0).
    fn flag_bit(
        &self,
        branch: &[Option<Branch>; SLOTS],
        root: Node,
        novel: bool,
        io: &mut Io<'_, '_>,
        trace: &mut Vec<Decision>,
    ) -> u8 {
        let mut x = [0i16; INPUTS];
        let mut cells = [NONE; SLOTS];
        let pn = usize::from(self.prev_novel);
        let mut top = 0;
        for (o, b) in branch.iter().enumerate() {
            let Some(b) = b else { continue };
            let (t, d) = b.summary();
            let cell = (o * 2 + pn) * 256 + bucket(d) * 16 + bucket(t);
            cells[o] = cell as u32;
            x[2 * o] = st(self.flag.p(cell));
            x[2 * o + 1] = st((((d + 1) << 12) / (t + d + 2)) as i32);
            if o < ORDERS {
                top = o;
            }
        }
        let (v, t) = (u64::from(root.distinct), root.count);
        let cell = pn * 256 + bucket(v >> 6);
        cells[0] = cell as u32;
        x[0] = st(self.flag.p(cell));
        x[1] = st(((v << 12) / (t + v)) as i32);
        x[INPUTS - 1] = 256;
        let set = top * 2 + pn;
        let mask = mask_of(&cells);
        let d1 = self.wf.dot(set, &x, mask);
        let (a, apm) = self.apm_flag.p(d1, set);
        let p = ((sq(d1) + 3 * a) / 4).clamp(1, 4095);
        let y = io.bit(p, u8::from(novel));
        trace.push(Decision {
            flag: true,
            y,
            x,
            mask,
            cells,
            s1: set as u16,
            s2: 0,
            d1,
            d2: 0,
            apm: apm as u32,
        });
        y
    }

    /// The bits of a known unit, until they identify one; returns it.
    fn digits(
        &self,
        trie: &Trie,
        table: &Table,
        branch: &mut [Option<Branch>; SLOTS],
        g: u64,
        io: &mut Io<'_, '_>,
        trace: &mut Vec<Decision>,
    ) -> u32 {
        let mut node = 0usize;
        let mut prefix = 0u64;
        let mut k = 0usize;
        for j in 0..TAG_BITS {
            let n = trie.nodes[node];
            if n.distinct <= 1 {
                break;
            }
            let [c0, c1] = n.ch.map(|c| trie.nodes[c as usize]);
            let (e0, e1) = (
                n.ch[0] == 0 || c0.distinct == 0,
                n.ch[1] == 0 || c1.distinct == 0,
            );
            let y = if e0 || e1 {
                u8::from(e0)
            } else {
                let mut counts = [(0u64, 0u64, false); SLOTS];
                counts[0] = (c0.count, c1.count, false);
                let mut top = 0;
                for (o, slot) in branch.iter_mut().enumerate().skip(1) {
                    let Some(b) = slot else { continue };
                    let (n0, n1, single) = table.split(b, j, prefix);
                    if n0 + n1 == 0 {
                        *slot = None;
                        continue;
                    }
                    counts[o] = (n0, n1, single);
                    if o < ORDERS {
                        top = o;
                    }
                }
                let p = self.decision(&counts, branch, top, k, j, prefix, trace);
                k += 1;
                let y = io.bit(p, ((g >> j) & 1) as u8);
                if let Some(last) = trace.last_mut() {
                    last.y = y;
                }
                y
            };
            prefix |= u64::from(y) << j;
            for slot in branch.iter_mut().skip(1) {
                if let Some(b) = slot {
                    if !table.advance(b, j, prefix) {
                        *slot = None;
                    }
                }
            }
            node = n.ch[usize::from(y)] as usize;
        }
        trie.nodes[node].id
    }

    /// The inputs and the mixed probability of one decision (number `k`, bit `j`); the
    /// decision is pushed to the trace (its bit set by the caller). Returns the probability
    /// of a 1 (of 4096).
    #[allow(clippy::too_many_arguments)]
    fn decision(
        &self,
        counts: &[(u64, u64, bool); SLOTS],
        branch: &[Option<Branch>; SLOTS],
        top: usize,
        k: usize,
        j: usize,
        prefix: u64,
        trace: &mut Vec<Decision>,
    ) -> i32 {
        let mut x = [0i16; INPUTS];
        let mut cells = [NONE; SLOTS];
        let kc = k.min(CLASSES - 1);
        for o in 0..SLOTS {
            if o > 0 && branch[o].is_none() {
                continue;
            }
            let (n0, n1, single) = counts[o];
            let cell =
                ((o * CLASSES + kc) * 2 + usize::from(single)) * 256 + bucket(n0) * 16 + bucket(n1);
            cells[o] = cell as u32;
            x[2 * o] = st(self.digits.p(cell));
            x[2 * o + 1] = direct(n0, n1);
        }
        self.planes(&mut x, j, prefix);
        x[INPUTS - 1] = 256;
        let s1 = top * 8 + k.min(7);
        let s2 = top * 16 + bucket(counts[top].0 + counts[top].1);
        let mask = mask_of(&cells);
        let d1 = self.w1.dot(s1, &x, mask);
        let d2 = self.w2.dot(s2, &x, mask);
        let d = (d1 + d2) / 2;
        let (a, apm) = self.apm.p(d, s1);
        let p = ((sq(d) + 3 * a) / 4).clamp(1, 4095);
        trace.push(Decision {
            flag: false,
            y: 0,
            x,
            mask,
            cells,
            s1: s1 as u16,
            s2: s2 as u16,
            d1,
            d2,
            apm: apm as u32,
        });
        p
    }

    /// The hook of the planes above the units (grammar rule 7): each fills its slot of
    /// `x[2 * SLOTS ..]` with its stretched probability that bit `j` of the unit's tag is 1,
    /// given the bits `prefix` read so far. No plane yet.
    fn planes(&self, x: &mut [i16; INPUTS], j: usize, prefix: u64) {
        let _ = (x, j, prefix);
    }

    /// Learns from the decisions of one unit (`novel`: it was new).
    pub(crate) fn learn(&mut self, trace: &[Decision], novel: bool) {
        for d in trace {
            let (map, apm) = if d.flag {
                let err = (i32::from(d.y) << 12) - sq(d.d1);
                self.wf.update(usize::from(d.s1), &d.x, d.mask, err);
                (&mut self.flag, &mut self.apm_flag)
            } else {
                let e1 = (i32::from(d.y) << 12) - sq(d.d1);
                let e2 = (i32::from(d.y) << 12) - sq(d.d2);
                self.w1.update(usize::from(d.s1), &d.x, d.mask, e1);
                self.w2.update(usize::from(d.s2), &d.x, d.mask, e2);
                (&mut self.digits, &mut self.apm)
            };
            apm.update(d.apm as usize, d.y);
            for &c in d.cells.iter().filter(|&&c| c != NONE) {
                map.update(c as usize, d.y);
            }
        }
        self.prev_novel = novel;
    }

    /// Writes the arena `mixer`: version, inputs, the last flag (u32 each), the maps of the
    /// digits and of the flag (u32), the weights of the three mixers (i32), the final maps
    /// (u16); little-endian.
    pub fn write(&self, w: &mut dyn Write) -> io::Result<()> {
        for n in [VERSION, INPUTS as u32, u32::from(self.prev_novel)] {
            w.write_all(&n.to_le_bytes())?;
        }
        let mut buf = Vec::with_capacity(4 * (MAP_DIGITS + MAP_FLAG));
        for &c in self.digits.0.iter().chain(&self.flag.0) {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        for &x in self.w1.w.iter().chain(&self.w2.w).chain(&self.wf.w) {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for &x in self.apm.0.iter().chain(&self.apm_flag.0) {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf)
    }

    /// Bytes of the arena `mixer`.
    pub const BYTES: u64 = 12
        + 4 * (MAP_DIGITS + MAP_FLAG) as u64
        + 4 * ((SETS1 + SETS2 + SETS_FLAG) * INPUTS) as u64
        + 2 * ((SETS1 + SETS_FLAG) * 33) as u64;

    /// Reads the arena `mixer` (None: not a mixer of this version and these inputs).
    pub fn read(r: &mut dyn Read) -> Option<Mixer> {
        let mut b = vec![0u8; Mixer::BYTES as usize];
        r.read_exact(&mut b).ok()?;
        let mut words = b.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]);
        let mut next = || words.next();
        let (v, inputs, pn) = (
            u32::from_le_bytes(next()?),
            u32::from_le_bytes(next()?),
            u32::from_le_bytes(next()?),
        );
        if v != VERSION || inputs != INPUTS as u32 || pn > 1 {
            return None;
        }
        let mut m = Mixer::new();
        m.prev_novel = pn == 1;
        for c in m.digits.0.iter_mut().chain(&mut m.flag.0) {
            *c = u32::from_le_bytes(next()?);
        }
        for x in m.w1.w.iter_mut().chain(&mut m.w2.w).chain(&mut m.wf.w) {
            *x = i32::from_le_bytes(next()?);
        }
        let tail = &b[(Mixer::BYTES as usize) - 2 * (SETS1 + SETS_FLAG) * 33..];
        for (x, c) in m
            .apm
            .0
            .iter_mut()
            .chain(&mut m.apm_flag.0)
            .zip(tail.chunks_exact(2))
        {
            *x = u16::from_le_bytes([c[0], c[1]]);
        }
        Some(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn stretch_equals_the_reference() {
        for p in 0..=4096 {
            assert_eq!(stretch(p), crate::oracle::stretch(p.clamp(1, 4095)), "{p}");
        }
        // Monotonic both ways.
        assert!((-2047..2047).all(|d| squash(d) <= squash(d + 1)));
        assert!((1..4095).all(|p| stretch(p) <= stretch(p + 1)));
    }

    #[test]
    fn bucket_table_equals_the_computation() {
        assert!((0..5000).all(|n| bucket(n) == bucket_of(n)));
    }

    #[test]
    fn squash_table_equals_the_computation() {
        assert!((-2047..=2047).all(|d| sq(d) == squash(d)));
    }

    #[test]
    fn direct_table_equals_the_computation() {
        for n0 in 0..40u64 {
            for n1 in 0..40u64 {
                let p = (((2 * n1 + 1) << 12) / (2 * (n0 + n1) + 2)) as i32;
                assert_eq!(i32::from(direct(n0, n1)), stretch(p), "{n0} {n1}");
            }
        }
    }

    #[test]
    fn saved_exactly() {
        let mut m = Mixer::new();
        m.prev_novel = true;
        m.w2.w[7] = -12345;
        m.apm.0[3] = 777;
        m.digits.0[9] = 42 << 10;
        let mut b = Vec::new();
        m.write(&mut b).unwrap();
        assert_eq!(b.len() as u64, Mixer::BYTES);
        assert_eq!(Mixer::read(&mut b.as_slice()), Some(m));
        b[4] = 99; // another number of inputs
        assert_eq!(Mixer::read(&mut b.as_slice()), None);
        assert_eq!(Mixer::read(&mut &b[..100]), None);
    }

    proptest! {
        /// The trie gives every prefix the count and the distinct units of the reference.
        #[test]
        fn trie_equals_the_reference(
            counts in proptest::collection::vec(1u32..20, 0..300),
            probe in 0u32..400,
            extra in proptest::collection::vec(0u32..300, 0..50),
        ) {
            let mut t = Trie::build(&counts);
            let mut counts = counts;
            for &e in &extra {
                if (e as usize) < counts.len() {
                    t.add(e, 1);
                    counts[e as usize] += 1;
                }
            }
            let units: Vec<(u32, u64)> =
                counts.iter().enumerate().map(|(i, &c)| (i as u32, u64::from(c))).collect();
            let g = tag(probe);
            for j in 0..24 {
                let prefix = g & ((1u64 << j) - 1);
                let (n0, n1) = crate::oracle::prefix_split(&units, j, prefix);
                let d = units
                    .iter()
                    .filter(|u| tag(u.0) & ((1u64 << j) - 1) == prefix)
                    .count() as u32;
                prop_assert_eq!(t.prefix(j, prefix), (n0 + n1, d));
            }
        }
    }
}
