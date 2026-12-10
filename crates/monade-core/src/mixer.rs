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
/// Slots of programmed keys (Logos) in the plane of words (0.9.13, two levels).
pub const LOGOS_SLOTS: usize = 4;
/// Every context slot of a chain with two levels: the orders, the words, the programmed keys.
pub const SLOTS_MAX: usize = SLOTS + LOGOS_SLOTS;
/// Input slots of one plane with two levels: 8 (units: orders 0 … 6 and the longer of 7, 8;
/// words: the last 2, 3, 4 words, the group, the programmed keys).
pub const PLANE_SLOTS: usize = 8;
/// Inputs of one decision with two levels: two planes of 8 slots, two inputs each, a bias.
pub const INPUTS2: usize = 2 * 2 * PLANE_SLOTS + 1;
/// Every context slot of a chain with three levels: those of two levels, then the plane of
/// concepts ([`PLANE_SLOTS`] slots: language, classes of concepts, groups of groups).
pub const SLOTS3: usize = SLOTS_MAX + PLANE_SLOTS;
/// Inputs of one decision with three levels: three planes of 8 slots, two inputs each, a bias.
pub const INPUTS3: usize = 2 * 3 * PLANE_SLOTS + 1;
/// The longest input vector.
const INPUTS_MAX: usize = INPUTS3;
/// Mixers of the first level with two levels: top order × decision, top order × bucket,
/// top word slot × decision, selector (first digit of the concept of the last word) × decision.
pub const FIRST: usize = 4;
/// Values of the top word slot (0: none, 1 … 8) and of the selector (0 … 7, 8: none).
const WTOPS: usize = PLANE_SLOTS + 1;
const SELS: usize = 9;
/// The order of the chain entry that carries the selector (not a context).
pub const SELECTOR: i8 = -2;
/// Learning rate of the final mixer.
const LR_FINAL: i32 = 2;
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
/// The bits of a tag.
const TAG_BITS: usize = 64;
/// Version of the saved arena (one level).
const VERSION: u32 = 3;
/// Version of the saved arena with two levels.
const VERSION2: u32 = 4;
/// Version of the saved arena with three levels.
const VERSION3: u32 = 5;

/// The levels of the neural part of the mixer (0.9.13).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Levels {
    /// One level (0.9.8 … 0.9.12): 13 slots, two mixers averaged.
    #[default]
    One,
    /// Two levels: two planes of 8 slots (units, words); a first level of [`FIRST`] mixers
    /// with different selectors, all on every input; a final mixer that learns to join them
    /// (grammar rule 7: the plane of words predicts the same decision as the plane of units).
    Two,
    /// Three levels (0.9.13): the planes of units and of words, and the plane of concepts (the
    /// language of the last words, classes of concepts, the group before the group); the
    /// selector of the fourth mixer is the language. The same function on every plane.
    Three,
}

impl Levels {
    /// The context slots (rows of the maps).
    const fn slots(self) -> usize {
        match self {
            Levels::One => SLOTS,
            Levels::Two => SLOTS_MAX,
            Levels::Three => SLOTS3,
        }
    }
    /// The inputs of one decision.
    const fn inputs(self) -> usize {
        match self {
            Levels::One => INPUTS,
            Levels::Two => INPUTS2,
            Levels::Three => INPUTS3,
        }
    }
    /// The input slot of context slot `o`.
    const fn input(self, o: usize) -> usize {
        match self {
            Levels::One => o,
            Levels::Two | Levels::Three => {
                if o >= SLOTS_MAX {
                    2 * PLANE_SLOTS + o - SLOTS_MAX
                } else if o < ORDERS {
                    if o < PLANE_SLOTS {
                        o
                    } else {
                        PLANE_SLOTS - 1
                    }
                } else {
                    PLANE_SLOTS + o - ORDERS
                }
            }
        }
    }
}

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
    /// Inputs of a set.
    n: usize,
    /// The first input that is not a pair of a slot (the planes, the bias).
    from: usize,
}

impl Weights {
    fn sized(sets: usize, n: usize, from: usize, lr: i32) -> Weights {
        Weights {
            w: vec![W0; sets * n],
            lr,
            n,
            from,
        }
    }
    /// A mixer of mixers: `k` inputs that start at the average, a bias that starts at 0.
    fn joining(sets: usize, k: usize, lr: i32) -> Weights {
        let mut w = Weights::sized(sets, k + 1, 0, lr);
        for (i, x) in w.w.iter_mut().enumerate() {
            *x = if i % (k + 1) == k {
                0
            } else {
                (1 << 16) / k as i32
            };
        }
        w
    }
    /// The weighted sum of the inputs (only the two of every slot in `mask`, the planes and
    /// the bias can be non-zero), Q8.
    fn dot(&self, set: usize, x: &[i16; INPUTS_MAX], mask: u32) -> i32 {
        let n = self.n;
        let w = &self.w[set * n..(set + 1) * n];
        let mut s = 0i64;
        let mut m = mask;
        while m != 0 {
            let i = 2 * m.trailing_zeros() as usize;
            s += i64::from(x[i]) * i64::from(w[i]) + i64::from(x[i + 1]) * i64::from(w[i + 1]);
            m &= m - 1;
        }
        for i in self.from..n {
            s += i64::from(x[i]) * i64::from(w[i]);
        }
        (s >> 16).clamp(-2047, 2047) as i32
    }
    /// One step of gradient: a zero input changes nothing, so only those of `mask` move.
    fn update(&mut self, set: usize, x: &[i16; INPUTS_MAX], mask: u32, err: i32) {
        let e = err * self.lr;
        let n = self.n;
        let w = &mut self.w[set * n..(set + 1) * n];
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
        for i in self.from..n {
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
    x: [i16; INPUTS_MAX],
    mask: u32,
    cells: [u32; SLOTS3],
    /// The weight sets of the first level (two levels: [`FIRST`] of them; one level: 2).
    s: [u16; FIRST],
    /// Their outputs (stretched, Q8).
    d: [i32; FIRST],
    /// The set of the final mixer and its output (two levels).
    sf: u16,
    df: i32,
    apm: u32,
}

const NONE: u32 = u32::MAX;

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
    levels: Levels,
    digits: Map,
    flag: Map,
    w1: Weights,
    w2: Weights,
    wf: Weights,
    /// Two levels: the mixers of the top word slot and of the selector (digits), the final
    /// mixer of the digits, the second mixer of the flag and the final mixer of the flag.
    w3: Weights,
    w4: Weights,
    fin: Weights,
    wf2: Weights,
    fin_flag: Weights,
    apm: Apm,
    apm_flag: Apm,
    prev_novel: bool,
    trie: Option<Trie>,
    trace: Vec<Decision>,
    /// A measure (0.9.12, not saved): a single context whose unit is its parent's first guess
    /// is left out of the inputs, as if pruned.
    pub(crate) skip_redundant: bool,
}

impl PartialEq for Mixer {
    /// The learned state (the trie is derived from the dictionary).
    fn eq(&self, o: &Mixer) -> bool {
        self.levels == o.levels
            && (&self.digits, &self.flag, &self.w1, &self.w2, &self.wf)
                == (&o.digits, &o.flag, &o.w1, &o.w2, &o.wf)
            && (&self.w3, &self.w4, &self.fin, &self.wf2, &self.fin_flag)
                == (&o.w3, &o.w4, &o.fin, &o.wf2, &o.fin_flag)
            && (&self.apm, &self.apm_flag, self.prev_novel) == (&o.apm, &o.apm_flag, o.prev_novel)
    }
}

impl Eq for Mixer {}

impl Default for Mixer {
    fn default() -> Self {
        Mixer::new()
    }
}

/// Weight sets of the mixers with two levels.
const SETS3: usize = WTOPS * 8;
const SETS4: usize = SELS * 8;
const SETS_FINAL: usize = ORDERS * WTOPS;
const SETS_FLAG2: usize = WTOPS * 2;
const SETS_FINAL_FLAG: usize = 2;

impl Mixer {
    /// A new mixer of one level: every map cell starts at the estimate of its count buckets.
    pub fn new() -> Mixer {
        Mixer::with_levels(Levels::One)
    }

    /// A new mixer with these levels.
    pub fn with_levels(levels: Levels) -> Mixer {
        let rows = levels.slots();
        let n = levels.inputs();
        let from = n - 1;
        let map_digits = rows * CLASSES * 2 * 256;
        let map_flag = rows * 2 * 256;
        let mut digits = Map(vec![0; map_digits]);
        for cell in 0..map_digits {
            let (a, b) = (BUCKET_COUNT[cell / 16 % 16], BUCKET_COUNT[cell % 16]);
            digits.set(cell, ((2 * b + 1) << 12) / (2 * (a + b) + 2));
        }
        let mut flag = Map(vec![0; map_flag]);
        (0..map_flag).for_each(|cell| flag.set(cell, 400));
        let two = levels != Levels::One;
        let sized = |sets: usize, lr: i32| Weights::sized(if two { sets } else { 0 }, n, from, lr);
        Mixer {
            levels,
            digits,
            flag,
            w1: Weights::sized(SETS1, n, from, LR),
            w2: Weights::sized(SETS2, n, from, LR),
            wf: Weights::sized(SETS_FLAG, n, from, LR_FLAG),
            w3: sized(SETS3, LR),
            w4: sized(SETS4, LR),
            wf2: sized(SETS_FLAG2, LR_FLAG),
            fin: Weights::joining(if two { SETS_FINAL } else { 0 }, FIRST, LR_FINAL),
            fin_flag: Weights::joining(if two { SETS_FINAL_FLAG } else { 0 }, 2, LR_FINAL),
            apm: Apm::new(SETS1),
            apm_flag: Apm::new(SETS_FLAG),
            prev_novel: false,
            trie: None,
            trace: Vec::new(),
            skip_redundant: false,
        }
    }

    /// A context slot starts again (its context changed meaning: a new program of Logos in
    /// it): its rows of the maps go back to their first values, the weights of its input slot
    /// back to the starting weight. Other slots keep what they learned.
    pub(crate) fn reset_slot(&mut self, o: usize) {
        let lv = self.levels;
        if o >= lv.slots() {
            return;
        }
        let fresh = Mixer::with_levels(lv);
        let rd = CLASSES * 2 * 256;
        self.digits.0[o * rd..(o + 1) * rd].copy_from_slice(&fresh.digits.0[o * rd..(o + 1) * rd]);
        let rf = 2 * 256;
        self.flag.0[o * rf..(o + 1) * rf].copy_from_slice(&fresh.flag.0[o * rf..(o + 1) * rf]);
        let i = lv.input(o);
        for ws in [
            &mut self.w1,
            &mut self.w2,
            &mut self.wf,
            &mut self.w3,
            &mut self.w4,
            &mut self.wf2,
        ] {
            let n = ws.n;
            for set in 0..ws.w.len() / n.max(1) {
                ws.w[set * n + 2 * i] = W0;
                ws.w[set * n + 2 * i + 1] = W0;
            }
        }
    }

    /// A context slot that never learned takes, as its starting weights, the mean of the
    /// weights of the slots `from` in every weight set (a new program of Logos in an empty
    /// slot: it starts as its plane trusts its contexts, not from the first weight). Its maps
    /// are left as they are.
    pub(crate) fn adopt_slot(&mut self, o: usize, from: &[usize]) {
        let lv = self.levels;
        let from: Vec<usize> = from
            .iter()
            .copied()
            .filter(|&f| f < lv.slots() && f != o)
            .map(|f| lv.input(f))
            .collect();
        if o >= lv.slots() || from.is_empty() {
            return;
        }
        let i = lv.input(o);
        let k = from.len() as i64;
        for ws in [
            &mut self.w1,
            &mut self.w2,
            &mut self.wf,
            &mut self.w3,
            &mut self.w4,
            &mut self.wf2,
        ] {
            let n = ws.n;
            for set in 0..ws.w.len() / n.max(1) {
                for j in 0..2 {
                    let sum: i64 = from
                        .iter()
                        .map(|&f| i64::from(ws.w[set * n + 2 * f + j]))
                        .sum();
                    ws.w[set * n + 2 * i + j] = (sum / k) as i32;
                }
            }
        }
    }

    #[cfg(test)]
    fn clone_weights(&self) -> Vec<Vec<i32>> {
        self.weights().iter().map(|w| w.w.clone()).collect()
    }

    /// The pressure of the error on context slot `o` in the last unit coded (A2): the sum over
    /// its decisions of the error of the first mixer times the input of the slot (its map),
    /// the direction its weight was pushed. Integers; 0 if the slot gave no input.
    pub(crate) fn pressure(&self, o: usize) -> i32 {
        if o >= self.levels.slots() {
            return 0;
        }
        let i = self.levels.input(o);
        let mut s = 0i64;
        for d in self
            .trace
            .iter()
            .filter(|d| !d.flag && d.mask & (1 << i) != 0)
        {
            let err = (i32::from(d.y) << 12) - sq(d.d[0]);
            s += (i64::from(err) * i64::from(d.x[2 * i])) >> 10;
        }
        s.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }

    /// The weight of context slot `o` in the first level (B3: a program of Logos lives while it
    /// is above 0): the mean of the two weights of its input over the weight sets that learned
    /// (moved from the start), Q16; `None` if none did.
    pub(crate) fn slot_weight(&self, o: usize) -> Option<i64> {
        if o >= self.levels.slots() {
            return None;
        }
        let i = self.levels.input(o);
        let (mut sum, mut n) = (0i64, 0i64);
        for ws in [&self.w1, &self.w2, &self.w3, &self.w4] {
            let k = ws.n;
            for set in 0..ws.w.len() / k.max(1) {
                let (a, b) = (ws.w[set * k + 2 * i], ws.w[set * k + 2 * i + 1]);
                if a != W0 || b != W0 {
                    sum += i64::from(a) + i64::from(b);
                    n += 2;
                }
            }
        }
        (n > 0).then(|| sum / n)
    }

    /// The levels of this mixer.
    pub fn levels(&self) -> Levels {
        self.levels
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
        let rows = self.levels.slots();
        let mut branch: [Option<Branch>; SLOTS3] = [None; SLOTS3];
        let mut keys = [None; SLOTS3];
        let mut sel = SELS - 1;
        for &(order, key) in chain {
            if order == SELECTOR {
                sel = (key as usize).min(SELS - 1);
            }
            if order < 0 || order as usize >= rows {
                continue;
            }
            if order >= 1 {
                branch[order as usize] = table.branch(key);
            }
            keys[order as usize] = Some(key);
        }
        if self.skip_redundant {
            for o in (1..ORDERS).rev() {
                let single = branch[o].is_some_and(|b| b.summary().1 == 1);
                if let (true, Some(k), Some(p)) = (single, keys[o], keys[o - 1]) {
                    if table.best(k).is_some() && table.best(k) == table.best(p) {
                        branch[o] = None;
                    }
                }
            }
        }
        if self.levels != Levels::One && branch[ORDERS - 1].is_some() {
            // One input slot for orders 7 and 8: the longer one present.
            branch[ORDERS - 2] = None;
        }
        let root = trie.nodes[0];
        if root.distinct == 0 || self.flag_bit(&branch, root, known.is_none(), io, trace) == 1 {
            return None;
        }
        Some(self.digits(
            trie,
            table,
            &mut branch,
            known.map_or(0, tag),
            sel,
            io,
            trace,
        ))
    }

    /// The top word slot present (0: none, 1 … 8).
    fn wtop(branch: &[Option<Branch>; SLOTS3]) -> usize {
        (ORDERS..SLOTS_MAX)
            .rev()
            .find(|&o| branch[o].is_some())
            .map_or(0, |o| o - ORDERS + 1)
    }

    /// The flag: a new unit (1) or a known one (0).
    fn flag_bit(
        &self,
        branch: &[Option<Branch>; SLOTS3],
        root: Node,
        novel: bool,
        io: &mut Io<'_, '_>,
        trace: &mut Vec<Decision>,
    ) -> u8 {
        let lv = self.levels;
        let mut x = [0i16; INPUTS_MAX];
        let mut cells = [NONE; SLOTS3];
        let mut mask = 0u32;
        let pn = usize::from(self.prev_novel);
        let mut top = 0;
        for (o, b) in branch.iter().enumerate().take(lv.slots()) {
            let Some(b) = b else { continue };
            let (t, d) = b.summary();
            let cell = (o * 2 + pn) * 256 + bucket(d) * 16 + bucket(t);
            let i = lv.input(o);
            cells[o] = cell as u32;
            mask |= 1 << i;
            x[2 * i] = st(self.flag.p(cell));
            x[2 * i + 1] = st((((d + 1) << 12) / (t + d + 2)) as i32);
            if o < ORDERS {
                top = o;
            }
        }
        let (v, t) = (u64::from(root.distinct), root.count);
        let cell = pn * 256 + bucket(v >> 6);
        cells[0] = cell as u32;
        mask |= 1;
        x[0] = st(self.flag.p(cell));
        x[1] = st(((v << 12) / (t + v)) as i32);
        x[lv.inputs() - 1] = 256;
        let set = top * 2 + pn;
        let d1 = self.wf.dot(set, &x, mask);
        let mut s = [set as u16, 0, 0, 0];
        let mut d = [d1, 0, 0, 0];
        let (mut sf, mut df) = (0, d1);
        if lv != Levels::One {
            s[1] = (Mixer::wtop(branch) * 2 + pn) as u16;
            d[1] = self.wf2.dot(usize::from(s[1]), &x, mask);
            sf = pn as u16;
            df = self.fin_flag.dot(pn, &joined(&d, 2), 0);
        }
        let (a, apm) = self.apm_flag.p(df, set);
        let p = ((sq(df) + 3 * a) / 4).clamp(1, 4095);
        let y = io.bit(p, u8::from(novel));
        trace.push(Decision {
            flag: true,
            y,
            x,
            mask,
            cells,
            s,
            d,
            sf,
            df,
            apm: apm as u32,
        });
        y
    }

    /// The bits of a known unit, until they identify one; returns it.
    #[allow(clippy::too_many_arguments)]
    fn digits(
        &self,
        trie: &Trie,
        table: &Table,
        branch: &mut [Option<Branch>; SLOTS3],
        g: u64,
        sel: usize,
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
                let mut counts = [(0u64, 0u64, false); SLOTS3];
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
                let p = self.decision(&counts, branch, top, k, sel, j, prefix, trace);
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
        counts: &[(u64, u64, bool); SLOTS3],
        branch: &[Option<Branch>; SLOTS3],
        top: usize,
        k: usize,
        sel: usize,
        j: usize,
        prefix: u64,
        trace: &mut Vec<Decision>,
    ) -> i32 {
        let lv = self.levels;
        let mut x = [0i16; INPUTS_MAX];
        let mut cells = [NONE; SLOTS3];
        let mut mask = 0u32;
        let kc = k.min(CLASSES - 1);
        for o in 0..lv.slots() {
            if o > 0 && branch[o].is_none() {
                continue;
            }
            let (n0, n1, single) = counts[o];
            let cell =
                ((o * CLASSES + kc) * 2 + usize::from(single)) * 256 + bucket(n0) * 16 + bucket(n1);
            let i = lv.input(o);
            cells[o] = cell as u32;
            mask |= 1 << i;
            x[2 * i] = st(self.digits.p(cell));
            x[2 * i + 1] = direct(n0, n1);
        }
        if lv == Levels::One {
            self.planes(&mut x, j, prefix);
        }
        x[lv.inputs() - 1] = 256;
        let s1 = top * 8 + k.min(7);
        let s2 = top * 16 + bucket(counts[top].0 + counts[top].1);
        let d1 = self.w1.dot(s1, &x, mask);
        let d2 = self.w2.dot(s2, &x, mask);
        let mut s = [s1 as u16, s2 as u16, 0, 0];
        let mut d = [d1, d2, 0, 0];
        let (sf, df) = match lv {
            Levels::One => (0, (d1 + d2) / 2),
            Levels::Two | Levels::Three => {
                let wtop = Mixer::wtop(branch);
                s[2] = (wtop * 8 + k.min(7)) as u16;
                s[3] = (sel * 8 + k.min(7)) as u16;
                d[2] = self.w3.dot(usize::from(s[2]), &x, mask);
                d[3] = self.w4.dot(usize::from(s[3]), &x, mask);
                let sf = top * WTOPS + wtop;
                (sf as u16, self.fin.dot(sf, &joined(&d, FIRST), 0))
            }
        };
        let (a, apm) = self.apm.p(df, s1);
        let p = ((sq(df) + 3 * a) / 4).clamp(1, 4095);
        trace.push(Decision {
            flag: false,
            y: 0,
            x,
            mask,
            cells,
            s,
            d,
            sf,
            df,
            apm: apm as u32,
        });
        p
    }

    /// The hook of the planes above the units (grammar rule 7): each fills its slot of
    /// `x[2 * SLOTS ..]` with its stretched probability that bit `j` of the unit's tag is 1,
    /// given the bits `prefix` read so far. No plane yet (with two levels the plane of words
    /// takes part in every decision instead).
    fn planes(&self, x: &mut [i16; INPUTS_MAX], j: usize, prefix: u64) {
        let _ = (x, j, prefix);
    }

    /// Learns from the decisions of one unit (`novel`: it was new). Every mixer learns from its
    /// own error, in a fixed order: the first level, then the final mixer, then the maps.
    pub(crate) fn learn(&mut self, trace: &[Decision], novel: bool) {
        let two = self.levels != Levels::One;
        for d in trace {
            let y12 = i32::from(d.y) << 12;
            let err = |s: i32| y12 - sq(s);
            let (map, apm) = if d.flag {
                self.wf
                    .update(usize::from(d.s[0]), &d.x, d.mask, err(d.d[0]));
                if two {
                    self.wf2
                        .update(usize::from(d.s[1]), &d.x, d.mask, err(d.d[1]));
                    let jx = joined(&d.d, 2);
                    self.fin_flag.update(usize::from(d.sf), &jx, 0, err(d.df));
                }
                (&mut self.flag, &mut self.apm_flag)
            } else {
                self.w1
                    .update(usize::from(d.s[0]), &d.x, d.mask, err(d.d[0]));
                self.w2
                    .update(usize::from(d.s[1]), &d.x, d.mask, err(d.d[1]));
                if two {
                    self.w3
                        .update(usize::from(d.s[2]), &d.x, d.mask, err(d.d[2]));
                    self.w4
                        .update(usize::from(d.s[3]), &d.x, d.mask, err(d.d[3]));
                    let jx = joined(&d.d, FIRST);
                    self.fin.update(usize::from(d.sf), &jx, 0, err(d.df));
                }
                (&mut self.digits, &mut self.apm)
            };
            apm.update(d.apm as usize, d.y);
            for &c in d.cells.iter().filter(|&&c| c != NONE) {
                map.update(c as usize, d.y);
            }
        }
        self.prev_novel = novel;
    }

    /// Every weight of the mixer, in the order of the arena.
    fn weights(&self) -> [&Weights; 8] {
        [
            &self.w1,
            &self.w2,
            &self.wf,
            &self.w3,
            &self.w4,
            &self.fin,
            &self.wf2,
            &self.fin_flag,
        ]
    }

    /// Writes the arena `mixer`: version, inputs, the last flag (u32 each), the maps of the
    /// digits and of the flag (u32), the weights of the mixers (i32: one level the three of
    /// 0.9.8, two levels also the second level), the final maps (u16); little-endian.
    pub fn write(&self, w: &mut dyn Write) -> io::Result<()> {
        let v = match self.levels {
            Levels::One => VERSION,
            Levels::Two => VERSION2,
            Levels::Three => VERSION3,
        };
        for n in [v, self.levels.inputs() as u32, u32::from(self.prev_novel)] {
            w.write_all(&n.to_le_bytes())?;
        }
        let mut buf = Vec::with_capacity(Mixer::bytes(self.levels) as usize);
        for &c in self.digits.0.iter().chain(&self.flag.0) {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        for ws in self.weights() {
            for &x in &ws.w {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        for &x in self.apm.0.iter().chain(&self.apm_flag.0) {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf)
    }

    /// Bytes of the arena `mixer` of one level.
    pub const BYTES: u64 = Mixer::bytes(Levels::One);

    /// The newest version of the arena `mixer` (older ones: 1 … this).
    pub const VERSION_MAX: u32 = VERSION3;

    /// Bytes of the arena `mixer` with these levels.
    pub const fn bytes(levels: Levels) -> u64 {
        let rows = levels.slots();
        let n = levels.inputs();
        let mut weights = (SETS1 + SETS2 + SETS_FLAG) * n;
        if !matches!(levels, Levels::One) {
            weights +=
                (SETS3 + SETS4 + SETS_FLAG2) * n + SETS_FINAL * (FIRST + 1) + SETS_FINAL_FLAG * 3;
        }
        12 + 4 * (rows * CLASSES * 2 * 256 + rows * 2 * 256) as u64
            + 4 * weights as u64
            + 2 * ((SETS1 + SETS_FLAG) * 33) as u64
    }

    /// Reads the arena `mixer` (None: not a mixer of a known version and its inputs).
    pub fn read(r: &mut dyn Read) -> Option<Mixer> {
        let mut head = [0u8; 12];
        r.read_exact(&mut head).ok()?;
        let word = |i: usize| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
        let (v, inputs, pn) = (word(0), word(4), word(8));
        let levels = match v {
            VERSION => Levels::One,
            VERSION2 => Levels::Two,
            VERSION3 => Levels::Three,
            _ => return None,
        };
        if inputs != levels.inputs() as u32 || pn > 1 {
            return None;
        }
        let mut b = vec![0u8; Mixer::bytes(levels) as usize - 12];
        r.read_exact(&mut b).ok()?;
        let mut words = b.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]);
        let mut next = || words.next();
        let mut m = Mixer::with_levels(levels);
        m.prev_novel = pn == 1;
        for c in m.digits.0.iter_mut().chain(&mut m.flag.0) {
            *c = u32::from_le_bytes(next()?);
        }
        for ws in [
            &mut m.w1,
            &mut m.w2,
            &mut m.wf,
            &mut m.w3,
            &mut m.w4,
            &mut m.fin,
            &mut m.wf2,
            &mut m.fin_flag,
        ] {
            for x in &mut ws.w {
                *x = i32::from_le_bytes(next()?);
            }
        }
        let tail = &b[b.len() - 2 * (SETS1 + SETS_FLAG) * 33..];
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

/// The outputs of the first level as the inputs of the final mixer: `k` stretches and a bias.
fn joined(d: &[i32; FIRST], k: usize) -> [i16; INPUTS_MAX] {
    let mut x = [0i16; INPUTS_MAX];
    for i in 0..k {
        x[i] = d[i] as i16;
    }
    x[k] = 256;
    x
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

    /// A slot that never learned takes the mean weights of the slots given; the others keep
    /// theirs; a slot out of range, or no slot to learn from, changes nothing.
    #[test]
    fn a_new_slot_adopts_the_weights_of_its_plane() {
        let mut m = Mixer::with_levels(Levels::Three);
        let (a, b, o) = (SLOTS_MAX, SLOTS_MAX + 1, SLOTS_MAX + 2);
        let (ia, ib, io) = (m.levels.input(a), m.levels.input(b), m.levels.input(o));
        let n = m.w1.n;
        for set in 0..m.w1.w.len() / n {
            m.w1.w[set * n + 2 * ia] = 1000;
            m.w1.w[set * n + 2 * ib] = 3000;
            m.w1.w[set * n + 2 * ia + 1] = -10;
            m.w1.w[set * n + 2 * ib + 1] = 30;
        }
        assert_eq!(m.slot_weight(o), None);
        let before = m.clone_weights();
        m.adopt_slot(o, &[]);
        m.adopt_slot(SLOTS3 + 5, &[a, b]);
        assert_eq!(m.clone_weights(), before);
        m.adopt_slot(o, &[a, b, o]);
        assert_eq!(m.w1.w[2 * io], 2000);
        assert_eq!(m.w1.w[2 * io + 1], 10);
        assert_eq!(m.w1.w[2 * ia], 1000);
        assert_eq!(m.w2.w[2 * io], W0);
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
