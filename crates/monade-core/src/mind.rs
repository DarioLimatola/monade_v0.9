//! The mind of 0.9.7: the reading cycle, prediction, score, sleep and code length.
//!
//! The cycle, for every unit of the input:
//!
//! 1. the input passes through point 0 and the input gates ([`crate::atom::input_gates`])
//!    and is cut into units: a run of letters and digits (at most 8 characters, a
//!    character is never split) or one other character;
//! 2. the context is the last [`MAX_ORDER`] units, bound by permutation and XOR
//!    into one key per order (the exact context and every shorter one);
//! 3. virtualization: when the longest exact context was never seen, the nearest
//!    known context by Hamming distance of its sketch can take its place
//!    ([`Mind::set_near`]; off by default);
//! 4. the contexts vote, from the longest to the shortest, as in PPM: each with an escape
//!    learned per class of context (SEE, [`crate::see`], starting from method C), and after an
//!    escape the units already offered are excluded (contexts of up to [`EXCLUDE_MAX`] units);
//!    a unit never seen is spelled byte by byte; or, with [`Mind::set_mixer`] (0.9.8), every
//!    order predicts together, bit by bit ([`crate::mixer`]);
//! 5. the surprise is the code length of what really came, in bits (integers, Q16);
//! 6. score: the unit that came +1 (up to 254) in every context; a wrong first choice counts
//!    one error in its context (decision 2C), never −1 to a score; a new link starts at 2, the
//!    first link of a new context higher, from the order-0 count of its unit (information
//!    inheritance, 0.9.7);
//! 7. sleep (0.9.7): no score is lowered; unreliable contexts (2C) are removed; only when a
//!    partition of the table is more than 90 % full are the weakest links deleted, from the
//!    lowest score upward, until it is at most 75 % full; each deletion leaves a scar, and a
//!    scarred link comes back at its second sighting ([`crate::table`]).
//!
//! Every context holds at most 8 links (1:8), each a unit with its score.
//! The code length is proven by a real coder ([`Mind::encode`], [`Mind::decode`]):
//! every prediction is an interval of integers, and the text comes back bit for bit.
//! Integers only; the same input gives the same mind on every machine.
//!
//! # Example
//!
//! ```
//! use monade_core::mind::Mind;
//! let mut m = Mind::new();
//! let first = m.read("the cat and the cat and the cat");
//! let again = m.read(" and the cat and the cat");
//! assert!(again.cost_q16 / again.chars < first.cost_q16 / first.chars);
//! ```

use crate::atom::{input_gates, route, CharClass, Tensor8};
use crate::coder::{Decoder, Encoder, Fenwick};
use crate::dict::Dict;
use crate::mix::{cost_q16, fixed_map, mix64, FixedMap};
use crate::mixer::{Io, Mixer, Probe, Trie};
use crate::scars::Scars;
use crate::score::Score;
use crate::see::See;
pub use crate::spelling::Spelling;
use crate::spelling::{Measure, Sink, Writing, SYMS};
use crate::table::{Excluded, Table, View};
use core::fmt;
use std::io::{self, Read, Write};

/// The longest context, in units.
pub const MAX_ORDER: usize = 8;
/// Links per context: always 8.
pub const SLOTS: usize = 8;
/// Longest unit, in characters.
pub const MAX_UNIT: usize = 8;
/// The largest context whose units are excluded after an escape (0.9.7, measured).
pub const EXCLUDE_MAX: u64 = 256;
/// Known long contexts kept per last unit, for the nearest-context search.
const NEAR_RING: usize = 8;
/// Default largest Hamming distance (of 64 bits) for a nearest context to be used:
/// 0, off. Measured in 0.8.0 on the smoke corpus: the nearest context costs bits
/// (see CHANGELOG); kept as a setting until the pre-registered run decides.
pub const NEAR_DEFAULT: u32 = 0;
/// The seed of the space (the genesis seed, locked).
pub(crate) const SEED: u64 = 0x4d4f_4e41_4445_0001;
/// Bits of the scar filter.
const SCAR_BITS: usize = 1 << 22;

/// Cuts a text into units: runs of letters and digits up to 8 characters, or one
/// other character. Lossless: the units, joined, are the text.
pub fn units(text: &str) -> Vec<&str> {
    let gates = input_gates();
    let mut out = Vec::new();
    let mut start = None::<(usize, usize)>;
    for (i, c) in text.char_indices() {
        let joins = gate_joins(&gates, c);
        if let Some((s, n)) = start {
            if joins && n < MAX_UNIT {
                start = Some((s, n + 1));
                continue;
            }
            out.push(&text[s..i]);
            start = None;
        }
        if joins {
            start = Some((i, 1));
        } else {
            out.push(&text[i..i + c.len_utf8()]);
        }
    }
    if let Some((s, _)) = start {
        out.push(&text[s..]);
    }
    out
}

fn gate_joins(gates: &Tensor8, c: char) -> bool {
    let way = route(gates, c);
    way == CharClass::Letter as u8 || way == CharClass::Digit as u8
}

/// The measures of one reading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    /// Characters read.
    pub chars: u64,
    /// Units read.
    pub units: u64,
    /// Units never seen before.
    pub novel: u64,
    /// Units equal to the first choice of the prediction.
    pub hits: u64,
    /// Total surprise: code length in bits, Q16 (divide by 65536).
    pub cost_q16: u64,
}

impl Reading {
    fn add(&mut self, o: &Reading) {
        self.chars += o.chars;
        self.units += o.units;
        self.novel += o.novel;
        self.hits += o.hits;
        self.cost_q16 += o.cost_q16;
    }

    /// Bits per character, in thousandths.
    pub fn milli_bpc(&self) -> u64 {
        if self.chars == 0 {
            return 0;
        }
        (u128::from(self.cost_q16) * 1000 / (u128::from(self.chars) << 16)) as u64
    }
}

/// What one sleep did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sleep {
    /// Links before the sleep.
    pub links_before: u64,
    /// Links deleted (each leaves a scar, except those of unreliable contexts and of packed
    /// single contexts).
    pub deleted: u64,
    /// Packed single contexts deleted (no scar: a pack keeps no key; 0.9.12).
    pub packed_deleted: u64,
    /// Contexts removed (left without links, or unreliable).
    pub contexts_removed: u64,
    /// Unreliable contexts removed (decision 2C: wrong more often than used).
    pub unreliable: u64,
    /// The highest score deleted (0: memory had room, nothing was deleted).
    pub threshold: u8,
    /// Records of the table.
    pub records: u64,
    /// Records in use before the sleep.
    pub used_before: u64,
    /// Records in use after the sleep.
    pub used_after: u64,
    /// Words whose concept the exchange moved (A2, [`Mind::set_exchange`]).
    pub concepts_moved: u64,
    /// Programs of Logos tried in the sleep (B2, [`Mind::set_logos_sleep`]; 0: no search).
    pub logos_tried: u64,
    /// Programs of Logos accepted in the sleep.
    pub logos_accepted: u64,
    /// Of them, the programs outside the enumeration (grown by mutation, B1).
    pub logos_outside: u64,
    /// Levels the exchange tried (its `K`).
    pub exchange_tried: u64,
}

/// One candidate of a prediction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// The unit.
    pub unit: String,
    /// The context that proposed it: its order, `-1` for the nearest context, `0` for the dictionary.
    pub order: i8,
    /// Its count in that context.
    pub count: u32,
    /// Its probability, in thousandths (the full vote: escapes and exclusion included).
    pub permille: u32,
}

/// What a pruning for memory did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prune {
    /// Contexts removed (the weakest: their strongest link was weak).
    pub contexts: u64,
    /// Links removed with them.
    pub links: u64,
}

/// The counts of what is in the mind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Distinct units known.
    pub units: u64,
    /// Contexts.
    pub contexts: u64,
    /// Links (unit and score) in all contexts.
    pub links: u64,
    /// Links per score band: 1, 2–3, 4–15, 16–63, 64–253, 254.
    pub bands: [u64; 6],
    /// Scars marked.
    pub scars: u64,
    /// Sleeps.
    pub sleeps: u64,
}

/// The contexts of one order along a text, for the memory census (0.9.11, phase 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrderCensus {
    /// Positions where a context of this order exists (enough units before).
    pub positions: u64,
    /// Positions whose context has a record.
    pub present: u64,
    /// Distinct contexts with a record.
    pub distinct: u64,
    /// Distinct contexts with a record whose strongest unit is the strongest of the context one
    /// unit shorter (same first guess: candidates for pruning as redundant).
    pub same_best: u64,
}

/// Errors of a saved mind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MindError(pub String);

impl fmt::Display for MindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "saved mind is not valid: {}", self.0)
    }
}

impl std::error::Error for MindError {}

/// The buffers of one vote, reused from unit to unit: the excluded units and the context seen.
#[derive(Default)]
struct Vote {
    ex: Excluded,
    view: View,
}

/// The mind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mind {
    units: Dict,
    counts: Vec<u32>,
    total: u64,
    contexts: Table,
    near: FixedMap<u32, Vec<(u64, u64)>>,
    spelling: Spelling,
    scars: Scars,
    history: Vec<u32>,
    sleeps: u64,
    life: Reading,
    near_max: u32,
    cumulative: Fenwick,
    see: See,
    mixer: Mixer,
    mixed: bool,
    words: bool,
    window: Words,
    /// The semantic octal addresses of the words ([`Mind::set_concepts`]; empty: none).
    concepts: crate::concepts::Lexicon,
    /// The centres of the last organization of the concepts ([`Mind::organize_concepts`]).
    concept_tree: crate::concepts::Tree,
    /// The centres of the concepts of the groups of words ([`Mind::organize_groups`]; empty:
    /// no groups).
    group_tree: crate::concepts::Tree,
    /// The centre of every concept of the words (512, then the zero block for `NONE`),
    /// derived from `concept_tree` (the vectors of the groups, fast).
    concept_centres: Vec<crate::word::Block>,
    /// The programs of Logos (0.9.13): each computes the key of a context of the plane of
    /// words, in its slot (0 … 3) of the mixer with two levels (saved: arena `logos`).
    logos: Vec<LogosSlot>,
    /// The positions kept for the search of programs (window, next word): at most
    /// `logos_keep` of the last words learned (0: none kept). Not saved.
    logos_buffer: Vec<(crate::logos::Window, u32)>,
    logos_keep: usize,
    /// The programs kept grow by mutation in the search (B1, [`Mind::set_logos_mutate`]).
    logos_mutate: bool,
    /// Logos learns in the sleep (B2, [`Mind::set_logos_sleep`]): `Some(shift)`, the control
    /// if `shift`.
    logos_sleep: Option<bool>,
    /// The last search of Logos.
    logos_last: Option<crate::logos::Search>,
    /// Logos fills the plane of concepts too (B3, [`Mind::set_concept_logos`]).
    concept_logos: bool,
    /// The last search of the plane of concepts.
    logos_last_concepts: Option<crate::logos::Search>,
    /// The mixer of the saved mind was of an older version and started again (on load).
    mixer_restarted: bool,
    /// The cost of a change of program is measured (`Mind::set_logos_warm`). Not saved.
    logos_warm: bool,
    /// A slot that changes program keeps its weights (`Mind::set_logos_weights`). Not saved.
    logos_weights: bool,
    /// Programs of the plane of concepts dropped for their weight (at most 0), since made.
    logos_died: u64,
    /// Units learned since the mind was made (training: [`Mind::learn_bulk`], reading). Not saved.
    units_read: u64,
    /// For every slot of Logos (0 … 15), `units_read` when its program entered. Not saved.
    logos_born: [u64; 16],
    /// The exchange of the concepts in the sleep (A2; `None`: off). Not saved.
    exchange: Option<crate::exchange::Control>,
    /// The last words read (ids), at most `2 · exchange_keep`, for the exchange. Not saved.
    exchange_words: Vec<u32>,
    exchange_keep: usize,
    /// The pressure of the mixer on the concept of every word (by id), gathered while coding.
    pressure: crate::mix::FixedMap<u32, i32>,
}

/// The first slot of the plane of concepts for a program of Logos (B3): slots 0 … 3 are in the
/// plane of words, 8 … 15 in the plane of concepts.
pub const CONCEPT_SLOT0: u8 = 8;

/// The order (context slot of the mixer) of a slot of Logos.
fn slot_order(slot: u8) -> usize {
    if slot >= CONCEPT_SLOT0 {
        crate::mixer::SLOTS_MAX + usize::from(slot - CONCEPT_SLOT0)
    } else {
        crate::mixer::SLOTS + usize::from(slot)
    }
}

/// A program of Logos in a slot of the mixer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogosSlot {
    /// The slot of the plane of words (0 … [`crate::mixer::LOGOS_SLOTS`] − 1), or of the plane
    /// of concepts ([`CONCEPT_SLOT0`] … `CONCEPT_SLOT0 + 7`, three levels).
    pub slot: u8,
    /// The program.
    pub program: crate::logos::Verified,
    /// Bits it saved when it was chosen (Q16; 0 for a program of the author).
    pub gain_q16: i64,
}

/// The attention window over words (0.9.12, [`Mind::set_words`]): the last words read,
/// skipping the units between them, and the unit after the last word if it was not a word.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Words {
    /// The last [`WORDS_KEPT`] words (ids; `u32::MAX` for a unit not yet in the dictionary).
    last: Vec<u32>,
    /// The last unit if it was not a word (a space, a sign), else [`AFTER_WORD`].
    tail: u32,
    /// Words skipped before the window (0; the control of the bench: 8, a window of words
    /// as frequent but not the last ones read).
    lag: usize,
    /// The window holds the concepts of the words (their semantic addresses), not their ids.
    concepts: bool,
    /// The concept of the group of the last [`GROUP_WORDS`] words (2 digits), if any.
    group: Option<u16>,
    /// The ids of the last words, beside their concepts (0.9.13, read by Logos).
    ids: Vec<u32>,
    /// The groups of the last 9 words (0.9.13, three levels: the group before the group).
    groups: Vec<Option<u16>>,
}

/// A replay of the training for the programs of Logos ([`Mind::consolidate`]).
#[derive(Clone, Debug)]
pub struct Consolidation {
    window: Words,
    /// The units replayed.
    pub at: u64,
    /// The observations given to the contexts of the programs.
    pub observed: u64,
}

/// The words kept by the window: the longest word context.
const WORDS_KEPT: usize = GROUP_WORDS;
/// The longest context of words of the window (words).
const WORD_KEYS: usize = 4;
/// The words of a group (concepts of higher order).
pub const GROUP_WORDS: usize = 8;
/// The tail of a window whose last unit is a word.
const AFTER_WORD: u32 = u32::MAX - 1;

/// Whether a unit is (a piece of) a word: a run of letters and digits.
fn is_word_unit(unit: &str) -> bool {
    unit.chars().next().is_some_and(char::is_alphanumeric)
}

impl Words {
    fn push(&mut self, id: u32, word: bool) {
        if word {
            self.last.push(id);
            if self.last.len() > WORDS_KEPT + self.lag {
                self.last.remove(0);
            }
            self.tail = AFTER_WORD;
        } else {
            self.tail = id;
        }
    }

    /// The window as Logos reads it (0.9.13): the last 8 words, ids and concepts, the tail,
    /// the group.
    fn logos_window(&self) -> crate::logos::Window {
        let n = self.groups.len();
        let mut w = crate::logos::Window {
            tail: self.tail,
            group: self.group,
            group_before: if n > GROUP_WORDS {
                self.groups[n - 1 - GROUP_WORDS]
            } else {
                None
            },
            language: self.language() as u8,
            ..crate::logos::Window::default()
        };
        let ids = self.ids.iter().rev().skip(self.lag);
        let concepts = self.last.iter().rev().skip(self.lag);
        for (p, (&id, &c)) in ids.zip(concepts).take(8).enumerate() {
            w.ids[p] = id;
            if self.concepts {
                w.concepts[p] = u16::try_from(c).unwrap_or(crate::concepts::NONE);
            }
            w.len = p as u8 + 1;
        }
        w
    }

    /// The language of the last words (0.9.13, three levels): the first digit of their
    /// concepts most frequent among the last 8 words (ties: the one of the most recent word);
    /// 8 without concepts.
    fn language(&self) -> u64 {
        if !self.concepts {
            return 8;
        }
        let mut n = [0u8; 8];
        let mut order = Vec::with_capacity(8);
        for &a in self.last.iter().rev().skip(self.lag).take(8) {
            if let Ok(a) = u16::try_from(a) {
                if a != crate::concepts::NONE {
                    let d = usize::from(crate::concepts::prefix(a, 1));
                    n[d] += 1;
                    order.push(d);
                }
            }
        }
        let best = n.iter().copied().max().unwrap_or(0);
        order
            .into_iter()
            .find(|&d| n[d] == best)
            .map_or(8, |d| d as u64)
    }

    /// The contexts of the plane of concepts (0.9.13, three levels), as orders
    /// `SLOTS_MAX …` of the mixer: the language; the language with the classes (1 digit) of
    /// the last 2 words; the classes of the last 4 words; the concepts (2 digits) of the last 4
    /// words; the group with the group before it (8 words back); the group before with the
    /// concept of the last word. Only with concepts; the last 2 slots are left to Logos.
    fn concept_keys(&self) -> Vec<(i8, u64)> {
        if !self.concepts {
            return Vec::new();
        }
        let t = unit_vector(self.tail).rotate_left(29);
        let words: Vec<u16> = self
            .last
            .iter()
            .rev()
            .skip(self.lag)
            .map(|&a| u16::try_from(a).unwrap_or(crate::concepts::NONE))
            .collect();
        let lang = self.language();
        let lv = unit_vector(lang as u32 | 0x2000_0000).rotate_left(41);
        let classes = |n: usize, digits: u32| -> Option<u64> {
            (words.len() >= n).then(|| {
                words.iter().take(n).enumerate().fold(0u64, |acc, (i, &a)| {
                    let v = u32::from(crate::concepts::prefix(a, digits)) | 0x8000_0000;
                    acc ^ unit_vector(v).rotate_left((11 * i + 5) as u32)
                })
            })
        };
        let g = |back: usize| -> Option<u16> {
            let n = self.groups.len();
            if n > back {
                self.groups[n - 1 - back]
            } else {
                None
            }
        };
        let gv = |x: u16| unit_vector(u32::from(x) | 0x4000_0000);
        let base = crate::mixer::SLOTS_MAX;
        let mut out = Vec::with_capacity(6);
        let mut put = |j: usize, acc: Option<u64>| {
            if let Some(acc) = acc {
                let salt = (0x3c00 + j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                out.push(((base + j) as i8, mix64(acc ^ salt)));
            }
        };
        put(0, (lang < 8).then_some(t ^ lv));
        put(1, classes(2, 1).filter(|_| lang < 8).map(|c| c ^ lv));
        put(2, classes(4, 1).map(|c| c ^ t));
        put(3, classes(4, 2));
        put(
            4,
            g(0).zip(g(GROUP_WORDS))
                .map(|(a, b)| gv(a) ^ gv(b).rotate_left(17)),
        );
        put(
            5,
            g(GROUP_WORDS)
                .zip(words.first())
                .map(|(b, &a)| gv(b).rotate_left(17) ^ unit_vector(u32::from(a) | 0x8000_0000)),
        );
        out
    }

    /// The selector of the mixers with two levels: the first digit of the concept of the last
    /// word (0 … 7), 8 without concepts or without a word.
    fn selector(&self) -> u64 {
        let last = self.last.iter().rev().nth(self.lag);
        match (self.concepts, last) {
            (true, Some(&a)) => match u16::try_from(a) {
                Ok(a) if a != crate::concepts::NONE => u64::from(crate::concepts::prefix(a, 1)),
                _ => 8,
            },
            _ => 8,
        }
    }

    /// The keys of the contexts of the last 2, 3 and 4 words with the tail, as orders
    /// `ORDERS …` of the mixer (bound by permutation and XOR, apart from the unit contexts).
    /// With concepts ([`Mind::set_concepts`]): the concept of the last word (3 digits), of the
    /// last 2 words (3 digits), of the last 3 words (2 digits), with the tail.
    fn keys(&self) -> impl Iterator<Item = (i8, u64)> + '_ {
        let t = unit_vector(self.tail).rotate_left(29);
        let lag = self.lag;
        let concepts = self.concepts;
        let group = self.group.map(|g| {
            let acc = t ^ unit_vector(u32::from(g) | 0x4000_0000).rotate_left(5);
            (
                (crate::mixer::ORDERS + WORD_KEYS - 1) as i8,
                mix64(acc ^ 0x27d4_eb2f_1656_67c5),
            )
        });
        (2..=WORD_KEYS)
            .filter(move |&k| self.last.len() >= k + lag)
            .map(move |k| {
                let mut acc = t;
                let (n, digits) = match (concepts, k) {
                    (false, _) => (k, 0),
                    (true, 4) => (3, 2),
                    (true, _) => (k - 1, 3),
                };
                for (i, &id) in self.last.iter().rev().skip(lag).take(n).enumerate() {
                    let v = if concepts {
                        let a = u16::try_from(id).unwrap_or(crate::concepts::NONE);
                        u32::from(crate::concepts::prefix(a, digits)) | 0x8000_0000
                    } else {
                        id
                    };
                    acc ^= unit_vector(v).rotate_left((11 * i + 3) as u32);
                }
                let salt = if concepts { 0x5bd1_e995 } else { 0 };
                let key = mix64(acc ^ (k as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ salt);
                ((crate::mixer::ORDERS + k - 2) as i8, key)
            })
            .chain(group)
    }
}

/// The table of a new mind made with [`Mind::new`]: 4 MB (tests, small texts).
pub const SMALL_TABLE: u64 = 4 << 20;

impl Default for Mind {
    fn default() -> Self {
        Mind::new()
    }
}

/// The vector of a unit in the generated space.
fn unit_vector(id: u32) -> u64 {
    mix64(SEED ^ u64::from(id))
}

/// The keys of the contexts of 1 … 8 units at the end of `history`, in one pass
/// (entry `k` is the context of `k + 1` units); as many as the history allows.
pub fn context_keys(history: &[u32]) -> Vec<u64> {
    let mut acc = 0u64;
    history
        .iter()
        .rev()
        .take(MAX_ORDER)
        .enumerate()
        .map(|(i, &id)| {
            acc ^= unit_vector(id).rotate_left((7 * i + 1) as u32);
            mix64(acc ^ ((i + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        })
        .collect()
}

/// The initial score of a unit (count `count`, already including this sighting) in a new
/// context, from a dictionary of `units` units and total count `total` (see
/// [`Mind`]'s inheritance): from 2 (rare) to 125, never more however large the numbers.
fn inherit(count: u32, total: u64, units: u64) -> Score {
    let cf = u128::from(count.saturating_sub(1));
    let s0 = u128::from(total.saturating_add(units))
        .saturating_sub(cf)
        .max(1);
    let v = if 2 * cf <= s0 {
        u128::from(5 * cf > s0)
    } else {
        (2 * cf + 3 * s0 - 1) / (2 * s0)
    };
    Score::new((2 + v).min(125) as u8)
}

/// The key of the context of `order` units at the end of `history` (bound by permutation and XOR).
/// Public so that the baselines of `bench` use the very same contexts.
pub fn context_key(history: &[u32], order: usize) -> u64 {
    let mut acc = 0u64;
    for (i, &id) in history.iter().rev().take(order).enumerate() {
        acc ^= unit_vector(id).rotate_left((7 * i + 1) as u32);
    }
    mix64(acc ^ (order as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

/// The sketch of the longest context: the bitwise majority of its permuted units,
/// ties broken by the last unit. Close sketches mean shared units in the same places.
fn sketch(history: &[u32]) -> u64 {
    let vs: Vec<u64> = history
        .iter()
        .rev()
        .take(MAX_ORDER)
        .enumerate()
        .map(|(i, &id)| unit_vector(id).rotate_left((7 * i) as u32))
        .collect();
    let tie = vs.first().map(|&v| mix64(v)).unwrap_or(0);
    let mut out = 0u64;
    for b in 0..64 {
        let ones = vs.iter().filter(|&&v| (v >> b) & 1 == 1).count() * 2;
        let n = vs.len();
        if ones > n || (ones == n && (tie >> b) & 1 == 1) {
            out |= 1 << b;
        }
    }
    out
}

impl Mind {
    /// A new, empty mind with a small table ([`SMALL_TABLE`]).
    pub fn new() -> Mind {
        Mind::with_memory(SMALL_TABLE)
    }

    /// A new, empty mind whose table of contexts holds `bytes` bytes (fixed for its life).
    pub fn with_memory(bytes: u64) -> Mind {
        Mind {
            units: Dict::new(),
            counts: Vec::new(),
            total: 0,
            contexts: Table::with_bytes(bytes),
            near: fixed_map(),
            spelling: Spelling::new(),
            scars: Scars::new(SCAR_BITS),
            history: Vec::new(),
            sleeps: 0,
            life: Reading::default(),
            near_max: NEAR_DEFAULT,
            cumulative: Fenwick::new(),
            see: See::new(),
            mixer: Mixer::new(),
            mixed: false,
            words: false,
            window: Words::default(),
            concepts: crate::concepts::Lexicon::default(),
            concept_tree: crate::concepts::Tree::default(),
            group_tree: crate::concepts::Tree::default(),
            concept_centres: Vec::new(),
            logos: Vec::new(),
            logos_buffer: Vec::new(),
            logos_keep: 0,
            logos_mutate: false,
            logos_sleep: None,
            logos_last: None,
            concept_logos: false,
            logos_last_concepts: None,
            mixer_restarted: false,
            logos_warm: false,
            logos_weights: false,
            logos_died: 0,
            units_read: 0,
            logos_born: [0; 16],
            exchange: None,
            exchange_words: Vec::new(),
            exchange_keep: 0,
            pressure: crate::mix::fixed_map(),
        }
    }

    /// Adds the attention window over words (0.9.12): the contexts of the last 2, 3 and 4
    /// words, skipping spaces and signs, learned in the table and mixed by the octal mixer
    /// ([`crate::mixer::WORD_ORDERS`]). Only with the mixer. Not saved (nor is the window);
    /// encoder and decoder must agree.
    pub fn set_words(&mut self, on: bool) {
        self.words = on;
    }

    /// The control of the window over words: the window skips the last `lag` words (0: the
    /// window itself). Not saved.
    pub fn set_words_lag(&mut self, lag: usize) {
        self.window.lag = lag;
    }

    /// Puts the concepts of the words in the window over words (plan P1, 0.9.12): the window
    /// holds the semantic octal address of each word ([`crate::concepts`]; `NONE` for the words
    /// without one, [`crate::concepts::Lexicon`]) and its contexts are made of concepts
    /// ([`Mind::set_words`] is turned on). An empty lexicon turns the concepts off. Not saved;
    /// encoder and decoder must agree.
    pub fn set_concepts(&mut self, lex: crate::concepts::Lexicon) {
        self.window.concepts = !lex.is_empty();
        if !lex.is_empty() {
            self.words = true;
        }
        self.concepts = lex;
    }

    /// Organizes (or reorganizes) the concepts of the words from their signatures (plan P1):
    /// `sigs[i]` is the signature of the unit `units[i]`, `members` the ids to split (words,
    /// most frequent first). Each node of the tree starts from its centres of the last
    /// organization, so the concepts keep their digits while the signatures change slowly
    /// ([`crate::concepts::organize`]); then [`Mind::set_concepts`] with the new addresses
    /// (rare words by their ending if `spelling`). Contexts learned with the old addresses stay
    /// in the table and fade as any other. Returns how many members changed address.
    pub fn organize_concepts(
        &mut self,
        sigs: &[crate::word::Block],
        units: &[&str],
        members: &[u32],
        spelling: bool,
    ) -> usize {
        use crate::concepts::{organize, Lexicon, DEPTH, NONE};
        let last: Vec<u16> = units
            .iter()
            .map(|u| {
                if self.concept_tree.is_empty() {
                    NONE
                } else {
                    self.concepts.get(u)
                }
            })
            .collect();
        let (addr, tree) = organize(sigs, members, DEPTH, &self.concept_tree, &last);
        let words: Vec<(String, u16)> = members
            .iter()
            .filter(|&&m| addr[m as usize] != NONE)
            .map(|&m| (units[m as usize].to_string(), addr[m as usize]))
            .collect();
        let changed = if self.concept_tree.is_empty() {
            words.len()
        } else {
            words
                .iter()
                .filter(|(w, a)| self.concepts.get(w) != *a)
                .count()
        };
        self.concept_centres = (0..512u16)
            .map(|a| tree.centre(a, DEPTH).unwrap_or(crate::word::Block::ZERO))
            .chain([crate::word::Block::ZERO])
            .collect();
        self.concept_tree = tree;
        self.set_concepts(Lexicon::new(&words, spelling));
        changed
    }

    /// The vector of a group of words (their concepts): the majority of the centres of their
    /// concepts, with a fixed tie breaker (no order: a semantic field).
    fn group_vector(&self, concepts: &[u16]) -> crate::word::Block {
        use crate::word::{majority, Block, Word};
        const TIE: Block = Block([
            Word::new(0x9e37_79b9_7f4a_7c15),
            Word::new(0xbf58_476d_1ce4_e5b9),
            Word::new(0x94d0_49bb_1331_11eb),
            Word::new(0x2545_f491_4f6c_dd1d),
            Word::new(0xd6e8_feb8_6659_fd93),
            Word::new(0xa076_1d64_78bd_642f),
            Word::new(0xe703_7ed1_a0b4_28db),
            Word::new(0x8ebc_6af0_9c88_c6e3),
        ]);
        let zero = Block::ZERO;
        let mut all: Vec<&[Word]> = concepts
            .iter()
            .map(|&a| {
                let b = self.concept_centres.get(usize::from(a)).unwrap_or(&zero);
                &b.0[..]
            })
            .collect();
        if all.len().is_multiple_of(2) {
            all.push(&TIE.0[..]);
        }
        let mut out = Block::ZERO;
        if !all.is_empty() {
            let _ = majority(&all, &mut out.0);
        }
        out
    }

    /// Organizes (or reorganizes) the concepts of higher order (plan P1, round 6): the groups
    /// of words in `windows` (each the [`GROUP_WORDS`] words before a word, as units), as the
    /// vectors of their concepts, split by 8 for 3 levels from the last organization (as the
    /// concepts of the words). Then the window gives the mixer the concept of the group of the
    /// last words (2 digits), the contexts of a semantic field that grows with training.
    /// Needs the concepts of the words ([`Mind::organize_concepts`]). Returns how many sample
    /// groups changed concept.
    pub fn organize_groups(&mut self, windows: &[Vec<&str>]) -> usize {
        use crate::concepts::{organize, DEPTH};
        if self.concept_tree.is_empty() || windows.is_empty() {
            return 0;
        }
        let vs: Vec<crate::word::Block> = windows
            .iter()
            .map(|w| {
                let c: Vec<u16> = w.iter().map(|u| self.concepts.get(u)).collect();
                self.group_vector(&c)
            })
            .collect();
        let last: Vec<u16> = if self.group_tree.is_empty() {
            Vec::new()
        } else {
            vs.iter()
                .map(|v| self.group_tree.locate(v, DEPTH))
                .collect()
        };
        let ids: Vec<u32> = (0..vs.len() as u32).collect();
        let (addr, tree) = organize(&vs, &ids, DEPTH, &self.group_tree, &last);
        let changed = if last.is_empty() {
            addr.len()
        } else {
            addr.iter().zip(&last).filter(|(a, b)| a != b).count()
        };
        self.group_tree = tree;
        changed
    }

    /// Pushes a unit into a window over words; with groups, the concept of the group follows.
    fn push_window(&self, window: &mut Words, id: Option<u32>, unit: &str) {
        let word = is_word_unit(unit);
        let v = if window.concepts && word {
            u32::from(self.concepts.get(unit))
        } else {
            id.unwrap_or(u32::MAX)
        };
        window.push(v, word);
        if word {
            window.ids.push(id.unwrap_or(u32::MAX));
            if window.ids.len() > WORDS_KEPT + window.lag {
                window.ids.remove(0);
            }
        }
        if word && window.concepts && !self.group_tree.is_empty() {
            window.group = (window.last.len() >= GROUP_WORDS).then(|| {
                let c: Vec<u16> = window.last[window.last.len() - GROUP_WORDS..]
                    .iter()
                    .map(|&x| u16::try_from(x).unwrap_or(crate::concepts::NONE))
                    .collect();
                self.group_tree.locate(&self.group_vector(&c), 2)
            });
            window.groups.push(window.group);
            if window.groups.len() > GROUP_WORDS + 1 {
                window.groups.remove(0);
            }
        }
    }

    /// The concepts of the words ([`Mind::set_concepts`]).
    pub fn concepts(&self) -> &crate::concepts::Lexicon {
        &self.concepts
    }

    /// Whether the attention window over words is on ([`Mind::set_words`]).
    pub fn words(&self) -> bool {
        self.words
    }

    /// The chain of the mixer: [`Mind::chain`] and, with the window over words, its contexts.
    fn chain_mixed(&self, history: &[u32], window: &Words) -> Vec<(i8, u64)> {
        let mut chain = self.chain(history);
        if self.mixed && self.words {
            chain.extend(window.keys());
            match self.mixer.levels() {
                crate::mixer::Levels::One => {}
                crate::mixer::Levels::Two => {
                    chain.push((crate::mixer::SELECTOR, window.selector()));
                    chain.extend(self.logos_keys(window));
                }
                crate::mixer::Levels::Three => {
                    chain.push((crate::mixer::SELECTOR, window.language()));
                    chain.extend(self.logos_keys(window));
                    if !self.concept_programs() {
                        chain.extend(window.concept_keys());
                    }
                }
            }
        }
        chain
    }

    /// Codes with the octal mixer ([`crate::mixer`], 0.9.8) instead of the vote with escapes.
    /// Not saved (the mixer's learned state is: arena `mixer`); encoder and decoder must agree.
    pub fn set_mixer(&mut self, on: bool) {
        self.mixed = on;
    }

    /// A measure (0.9.12): the mixer leaves out a single context whose unit is its parent's
    /// first guess, as if pruned (not saved; encoder and decoder must agree).
    pub fn set_skip_redundant(&mut self, on: bool) {
        self.mixer.skip_redundant = on;
    }

    /// Whether the mixer of the saved mind was of an older version and started again when the
    /// mind was loaded (its learned weights lost; the contexts kept).
    pub fn mixer_restarted(&self) -> bool {
        self.mixer_restarted
    }

    /// The levels of the neural part of the mixer (0.9.13, [`crate::mixer::Levels`]). A new
    /// mixer: set them before learning. Saved with the mixer (arena `mixer`).
    pub fn set_levels(&mut self, levels: crate::mixer::Levels) {
        if self.mixer.levels() != levels {
            let skip = self.mixer.skip_redundant;
            self.mixer = Mixer::with_levels(levels);
            self.mixer.skip_redundant = skip;
        }
    }

    /// The keys of the contexts of the programs of Logos on a window (two levels only).
    fn logos_keys(&self, window: &Words) -> Vec<(i8, u64)> {
        if self.logos.is_empty() || self.mixer.levels() == crate::mixer::Levels::One {
            return Vec::new();
        }
        let w = window.logos_window();
        let three = self.mixer.levels() == crate::mixer::Levels::Three;
        self.logos
            .iter()
            .filter(|l| three || l.slot < CONCEPT_SLOT0)
            .filter_map(|l| l.program.run(&w).map(|k| (slot_order(l.slot) as i8, k)))
            .collect()
    }

    /// Whether programs of Logos fill the plane of concepts (B3): then its contexts written by
    /// hand are off.
    fn concept_programs(&self) -> bool {
        self.logos.iter().any(|l| l.slot >= CONCEPT_SLOT0)
    }

    /// The programs of Logos ([`Mind::train_logos`], [`Mind::set_logos`]).
    pub fn logos(&self) -> &[LogosSlot] {
        &self.logos
    }

    /// Sets the programs of Logos (the author's, or a control); slots beyond
    /// [`crate::mixer::LOGOS_SLOTS`] are refused. Used with two levels and the window over words.
    pub fn set_logos(&mut self, programs: Vec<LogosSlot>) -> Result<(), MindError> {
        let ok = |s: u8| {
            usize::from(s) < crate::mixer::LOGOS_SLOTS
                || (CONCEPT_SLOT0..CONCEPT_SLOT0 + crate::mixer::PLANE_SLOTS as u8).contains(&s)
        };
        if programs.iter().any(|p| !ok(p.slot)) {
            return Err(MindError("a Logos slot is not 0 … 3 or 8 … 15".into()));
        }
        self.mark_born(&programs);
        self.logos = programs;
        Ok(())
    }

    /// The slots of `next` whose program is new enter now ([`Mind::consolidate`]).
    fn mark_born(&mut self, next: &[LogosSlot]) {
        for n in next {
            let same = self
                .logos
                .iter()
                .any(|l| l.slot == n.slot && l.program == n.program);
            if !same {
                self.logos_born[usize::from(n.slot) & 15] = self.units_read;
            }
        }
    }

    /// The cost of a change of program in a slot is measured, not set by hysteresis (Logos):
    /// the last `2 · keep` positions are kept, and in every search the base and the programs
    /// in the slots first read the `keep` before those searched, as they have in the mind; a
    /// new program starts cold ([`crate::logos::search_with`]). Not saved.
    pub fn set_logos_warm(&mut self, on: bool) {
        self.logos_warm = on;
    }

    /// A slot of Logos that changes program keeps its weights and maps in the mixer instead of
    /// starting again; a slot that never learned starts from the mean weights of its plane.
    /// Not saved.
    pub fn set_logos_weights(&mut self, on: bool) {
        self.logos_weights = on;
    }

    /// Programs of the plane of concepts dropped because their weight in the mixer fell to 0
    /// or below, since the mind was made.
    pub fn logos_died(&self) -> u64 {
        self.logos_died
    }

    /// Units learned since the mind was made (not saved).
    pub fn units_read(&self) -> u64 {
        self.units_read
    }

    /// The units learned before the program of Logos in `slot` entered (its contexts did not
    /// see them: [`Mind::consolidate`]).
    pub fn logos_born(&self, slot: u8) -> u64 {
        self.logos_born[usize::from(slot) & 15]
    }

    /// A replay of the training for the programs of Logos that entered late
    /// ([`Mind::consolidate`]): a window over words from the start, at unit 0.
    pub fn consolidation(&self) -> Consolidation {
        Consolidation {
            window: Words {
                lag: self.window.lag,
                concepts: self.window.concepts,
                ..Words::default()
            },
            at: 0,
            observed: 0,
        }
    }

    /// The consolidation of Logos (an epoch for the programs only): replays a text the mind
    /// already learned, in the order it was learned ([`Mind::consolidation`] counts the units
    /// from the start), and gives the contexts of every program of Logos the units learned
    /// before it entered its slot: at the end each program has seen all the training, as a
    /// context written by hand would have. Nothing else moves (the dictionary, the other
    /// contexts, the history, the mixer). The window is rebuilt with the concepts of today.
    /// Returns whether units remain to replay.
    pub fn consolidate(&mut self, c: &mut Consolidation, text: &str) -> bool {
        let three = self.mixer.levels() == crate::mixer::Levels::Three;
        let young: Vec<(u64, crate::logos::Verified)> = self
            .logos
            .iter()
            .filter(|l| three || l.slot < CONCEPT_SLOT0)
            .map(|l| (self.logos_born(l.slot), l.program.clone()))
            .filter(|(born, _)| *born > c.at)
            .collect();
        let end = young.iter().map(|(b, _)| *b).max().unwrap_or(0);
        if !(self.words && self.mixed) || c.at >= end {
            return false;
        }
        let mut obs: Vec<(u64, u32, Score)> = Vec::with_capacity(1 << 20);
        let flush = |m: &mut Mind, obs: &mut Vec<(u64, u32, Score)>| {
            let scars = &m.scars;
            let none = scars.marked() == 0;
            m.contexts
                .observe_all(obs, &|k, u| !none && scars.has(k ^ unit_vector(u)), true);
            obs.clear();
        };
        for unit in units(text) {
            if c.at >= end {
                break;
            }
            let id = self.units.get(unit);
            if let Some(id) = id {
                let w = c.window.logos_window();
                let init = self.inherited(id);
                for (born, p) in &young {
                    if c.at < *born {
                        if let Some(k) = p.run(&w) {
                            obs.push((k, id, init));
                        }
                    }
                }
            }
            self.push_window(&mut c.window, id, unit);
            c.at += 1;
            if obs.len() >= 1 << 22 {
                c.observed += obs.len() as u64;
                flush(self, &mut obs);
            }
        }
        c.observed += obs.len() as u64;
        flush(self, &mut obs);
        c.at < end
    }

    /// Keeps the last `n` positions of the words learned in bulk (window, next word) for
    /// [`Mind::train_logos`] (0: none; the buffer is not saved).
    pub fn set_logos_keep(&mut self, n: usize) {
        self.logos_keep = n;
        let extra = self.logos_buffer.len().saturating_sub(n);
        self.logos_buffer.drain(..extra);
    }

    /// The exchange of the concepts in the sleep (A2, [`crate::exchange`]): the last `keep`
    /// words read are kept, and every [`Mind::sleep`] moves the concepts of the frequent words
    /// one octal level at a time if the second half confirms it (MDL). `None`: off. With
    /// concepts only ([`Mind::set_concepts`]); the addresses changed are in
    /// [`Mind::concepts`] (not saved: encoder and decoder must agree, as for the concepts).
    pub fn set_exchange(&mut self, mode: Option<crate::exchange::Control>, keep: usize) {
        self.exchange = mode;
        self.exchange_keep = if mode.is_some() { keep } else { 0 };
        self.exchange_words.clear();
        self.pressure.clear();
    }

    /// The pressure of the mixer on the concept of the last word, after a unit coded (A2): the
    /// concept of the last word gives the first slot of the plane of words. Encoder and decoder
    /// gather the same.
    fn gather_pressure(&mut self) {
        if self.exchange.is_none() || !self.window.concepts {
            return;
        }
        if let Some(&w) = self.window.ids.iter().rev().nth(self.window.lag) {
            let p = self.mixer.pressure(crate::mixer::ORDERS);
            let e = self.pressure.entry(w).or_insert(0);
            *e = e.saturating_add(p);
        }
    }

    /// Keeps a word read for the exchange.
    fn keep_word(&mut self, id: u32, unit: &str) {
        if self.exchange_keep > 0 && is_word_unit(unit) {
            if self.exchange_words.len() >= 2 * self.exchange_keep {
                self.exchange_words.drain(..self.exchange_keep);
            }
            self.exchange_words.push(id);
        }
    }

    /// The exchange of the concepts (A2): words moved and levels tried.
    fn exchange_concepts(&mut self) -> (u64, u64) {
        let Some(control) = self.exchange else {
            return (0, 0);
        };
        let from = self.exchange_words.len().saturating_sub(self.exchange_keep);
        let stream = &self.exchange_words[from..];
        if self.concepts.is_empty() || stream.len() < 2 * crate::logos::MIN_POSITIONS {
            return (0, 0);
        }
        let n = self.units.len();
        let mut addr = vec![crate::concepts::NONE; n];
        let mut movable = vec![false; n];
        let mut donor = vec![u32::MAX; n];
        let mut pressure = vec![0i32; n];
        for id in 0..n as u32 {
            let u = self.units.unit(id);
            if !is_word_unit(u) {
                continue;
            }
            addr[id as usize] = self.concepts.get(u);
            movable[id as usize] = self.concepts.has(u);
            if let Some(d) = self.concepts.donor(u).and_then(|d| self.units.get(d)) {
                donor[id as usize] = d;
            }
        }
        for (&w, &p) in &self.pressure {
            if let Some(x) = pressure.get_mut(w as usize) {
                *x = p;
            }
        }
        let mut x = crate::exchange::Exchange::new(
            stream,
            &addr,
            &movable,
            &donor,
            &pressure,
            control,
            self.sleeps,
        );
        let tried = crate::learnable::learn(&mut x) as u64;
        let moves = x.moves().to_vec();
        drop(x);
        let mut lex = std::mem::take(&mut self.concepts);
        let mut moved = 0;
        for (w, a) in moves {
            if lex.set(self.units.unit(w), a) {
                moved += 1;
            }
        }
        self.set_concepts(lex);
        self.pressure.clear();
        (moved, tried)
    }

    /// The programs of Logos kept in the slots grow by mutation at every search (B1,
    /// [`crate::logos::search_with`]): their neighbours are tried with the candidates. Not
    /// saved (the programs found are).
    pub fn set_logos_mutate(&mut self, on: bool) {
        self.logos_mutate = on;
    }

    /// Logos learns in the sleep (B2): every [`Mind::sleep`] runs [`Mind::train_logos`] (all
    /// the slots) when the positions kept are full ([`Mind::set_logos_keep`]: they are kept
    /// only by bulk learning, so a sleep while coding, on the encoder as on the decoder, does
    /// not search). `Some(true)`: the control (targets moved). `None`: off. Not saved.
    pub fn set_logos_sleep(&mut self, mode: Option<bool>) {
        self.logos_sleep = mode;
    }

    /// The last search of Logos ([`Mind::train_logos`]), if any.
    pub fn logos_last(&self) -> Option<&crate::logos::Search> {
        self.logos_last.as_ref()
    }

    /// The positions kept for the search of Logos.
    pub fn logos_positions(&self) -> usize {
        self.logos_buffer.len().min(self.logos_keep)
    }

    /// The training of Logos (0.9.13): searches programs on the positions kept
    /// ([`crate::logos::search`]: an MDL choice over the contexts of words the mind already
    /// has, confirmed on the second half) among the candidates and the programs already in the
    /// slots; the best (at most `max`) fill the slots of the plane of words. A program still
    /// chosen keeps its slot; a slot that changes program starts again (its maps and weights in
    /// the mixer). `shift` is the control (targets moved: nothing should pass). Only between
    /// readings (training, sleep), never while coding: encoder and decoder see the same programs.
    pub fn train_logos(&mut self, shift: bool, max: usize) -> crate::logos::Search {
        use crate::logos::{verify, words_program};
        let max = max.min(crate::mixer::LOGOS_SLOTS);
        let from = self
            .logos_buffer
            .len()
            .saturating_sub(self.logos_keep.max(1));
        // The contexts of words of the mind, as programs, shortest first.
        let base: Vec<crate::logos::Verified> = if self.window.concepts {
            [(&[0u8][..], 3u8), (&[0, 1][..], 3), (&[0, 1, 2][..], 2)]
        } else {
            [
                (&[0u8, 1][..], 0u8),
                (&[0, 1, 2][..], 0),
                (&[0, 1, 2, 3][..], 0),
            ]
        }
        .iter()
        .filter_map(|(p, d)| verify(&words_program(p, *d, true, 2)).ok())
        .collect();
        let buffer = &self.logos_buffer[from..];
        let words = |l: &&LogosSlot| usize::from(l.slot) < crate::mixer::LOGOS_SLOTS;
        let kept: Vec<crate::logos::Verified> = self
            .logos
            .iter()
            .filter(words)
            .map(|l| l.program.clone())
            .collect();
        let warm: &[(crate::logos::Window, u32)] = if self.logos_warm {
            &self.logos_buffer[from.saturating_sub(self.logos_keep)..from]
        } else {
            &[]
        };
        let found =
            crate::logos::search_with(buffer, warm, &base, &kept, shift, max, self.logos_mutate);
        let mut next = self.place(&found, 0, crate::mixer::LOGOS_SLOTS as u8);
        // The plane of concepts (B3): its programs live while their weight in the mixer is
        // above 0; the search fills the 8 slots.
        let concepts = self.concept_logos
            && self.window.concepts
            && self.mixer.levels() == crate::mixer::Levels::Three;
        if concepts {
            let alive: Vec<crate::logos::Verified> = self
                .logos
                .iter()
                .filter(|l| l.slot >= CONCEPT_SLOT0)
                .filter(|l| {
                    let o = crate::mixer::SLOTS_MAX + usize::from(l.slot - CONCEPT_SLOT0);
                    self.mixer.slot_weight(o).is_none_or(|w| w > 0)
                })
                .map(|l| l.program.clone())
                .collect();
            self.logos_died += (self
                .logos
                .iter()
                .filter(|l| l.slot >= CONCEPT_SLOT0)
                .count()
                - alive.len()) as u64;
            // Its gain is marginal over the contexts of words and the programs just chosen for
            // the plane of words: no slot repeats them.
            let mut base = base;
            base.extend(found.found.iter().map(|f| f.program.clone()));
            let c = crate::logos::search_concepts(
                &self.logos_buffer[from..],
                warm,
                &base,
                &alive,
                shift,
                crate::mixer::PLANE_SLOTS,
                self.logos_mutate,
            );
            next.extend(self.place(&c, CONCEPT_SLOT0, crate::mixer::PLANE_SLOTS as u8));
            self.logos_last_concepts = Some(c);
        } else {
            next.extend(
                self.logos
                    .iter()
                    .filter(|l| l.slot >= CONCEPT_SLOT0)
                    .cloned(),
            );
        }
        if self.logos_weights {
            // A slot that changes program keeps what its mixer learned; a slot that never
            // learned, or whose weight fell to 0 or below (its program dropped), starts as the
            // other slots of its plane.
            for n in &next {
                let o = slot_order(n.slot);
                if self.mixer.slot_weight(o).is_none_or(|w| w <= 0) {
                    let concept = n.slot >= CONCEPT_SLOT0;
                    let mates: Vec<usize> = next
                        .iter()
                        .filter(|m| (m.slot >= CONCEPT_SLOT0) == concept && m.slot != n.slot)
                        .map(|m| slot_order(m.slot))
                        .filter(|&m| self.mixer.slot_weight(m).is_some_and(|w| w > 0))
                        .collect();
                    self.mixer.adopt_slot(o, &mates);
                }
            }
        } else {
            for l in &self.logos {
                let after = next.iter().find(|n| n.slot == l.slot).map(|n| &n.program);
                if after != Some(&l.program) {
                    self.mixer.reset_slot(slot_order(l.slot));
                }
            }
        }
        self.mark_born(&next);
        next.sort_by_key(|l| l.slot);
        self.logos = next;
        self.logos_last = Some(found.clone());
        found
    }

    /// The programs found by a search in the slots `first ..` (`n` of them): a program still
    /// chosen keeps its slot, a new one takes a free slot.
    fn place(&self, found: &crate::logos::Search, first: u8, n: u8) -> Vec<LogosSlot> {
        let mine = |l: &&LogosSlot| l.slot >= first && l.slot < first + n;
        let mut next: Vec<LogosSlot> = Vec::new();
        for f in &found.found {
            if let Some(old) = self
                .logos
                .iter()
                .filter(mine)
                .find(|l| l.program == f.program)
            {
                next.push(LogosSlot {
                    gain_q16: f.gain_q16,
                    ..old.clone()
                });
            }
        }
        for f in &found.found {
            if next.iter().any(|l| l.program == f.program) {
                continue;
            }
            let Some(slot) = (first..first + n).find(|s| next.iter().all(|l| l.slot != *s)) else {
                break;
            };
            next.push(LogosSlot {
                slot,
                program: f.program.clone(),
                gain_q16: f.gain_q16,
            });
        }
        next
    }

    /// The programs of the plane of concepts are searched too (B3, three levels and concepts):
    /// they fill its 8 slots (`LogosSlot::slot` 8 … 15) in place of the contexts written by
    /// hand, and live while their weight in the mixer is above 0. Not saved (the programs are).
    pub fn set_concept_logos(&mut self, on: bool) {
        self.concept_logos = on;
    }

    /// The last search of the plane of concepts ([`Mind::set_concept_logos`]), if any.
    pub fn logos_last_concepts(&self) -> Option<&crate::logos::Search> {
        self.logos_last_concepts.as_ref()
    }

    /// The levels of the neural part ([`Mind::set_levels`]).
    pub fn levels(&self) -> crate::mixer::Levels {
        self.mixer.levels()
    }

    /// Whether the octal mixer codes ([`Mind::set_mixer`]).
    pub fn mixer(&self) -> bool {
        self.mixed
    }

    /// The dictionary trie of the mixer: the one kept, or one built now into `own`.
    fn trie<'a>(&'a self, own: &'a mut Option<Trie>) -> &'a Trie {
        match self.mixer.trie() {
            Some(t) => t,
            None => own.get_or_insert_with(|| Trie::build(&self.counts)),
        }
    }

    /// Sets the largest Hamming distance of a nearest context (0: off). Not saved.
    pub fn set_near(&mut self, distance: u32) {
        self.near_max = distance;
    }

    /// The chain of context keys for a history, longest first; the nearest context
    /// (order `-1`) takes the place of the longest exact one when that was never seen.
    fn chain(&self, history: &[u32]) -> Vec<(i8, u64)> {
        let top = history.len().min(MAX_ORDER);
        let keys = context_keys(history);
        let mut chain = Vec::with_capacity(top + 1);
        for order in (1..=top).rev() {
            let key = keys[order - 1];
            if self.near_max > 0
                && order == top
                && order == MAX_ORDER
                && !self.contexts.contains(key)
            {
                if let Some(near) = self.nearest(history) {
                    chain.push((-1, near));
                }
            }
            chain.push((order as i8, key));
        }
        chain
    }

    /// The known long context closest by Hamming distance, among those ending with the same unit.
    fn nearest(&self, history: &[u32]) -> Option<u64> {
        let last = *history.last()?;
        let s = sketch(history);
        self.near
            .get(&last)?
            .iter()
            .rev()
            .map(|&(key, sk)| ((sk ^ s).count_ones(), key))
            .min_by_key(|&(d, _)| d)
            .filter(|&(d, _)| d <= self.near_max)
            .map(|(_, key)| key)
    }

    /// Reads a text: predicts every unit before seeing it, measures the surprise, learns.
    pub fn read(&mut self, text: &str) -> Reading {
        let mut r = Reading::default();
        let mut vote = Vote::default();
        for u in units(text) {
            let mut m = Measure(0);
            let mut x = self.step(u, &mut m, &mut vote);
            x.cost_q16 = m.0;
            r.add(&x);
        }
        self.life.add(&r);
        r
    }

    /// Measures a text with the mind frozen: the same vote, but nothing is learned (no
    /// dictionary, no contexts, no spelling counts change). The measure of what the mind
    /// knows, apart from what it learns while reading (prequential, [`Mind::read`]).
    pub fn measure_frozen(&self, text: &str) -> Reading {
        let mut r = Reading::default();
        let mut history = self.history.clone();
        let Vote { mut ex, mut view } = Vote::default();
        let mut own = None;
        let mut trace = Vec::new();
        let mut window = self.window.clone();
        for unit in units(text) {
            r.chars += unit.chars().count() as u64;
            r.units += 1;
            let id = self.units.get(unit);
            let chain = self.chain_mixed(&history, &window);
            if id.is_some() && self.first_choice(&chain).map(|f| f.1) == id {
                r.hits += 1;
            }
            if self.mixed {
                let mut m = Measure(0);
                trace.clear();
                let trie = self.trie(&mut own);
                let io = &mut Io::Put(&mut m);
                self.mixer
                    .code(trie, &self.contexts, &chain, id, io, &mut trace);
                r.cost_q16 += m.0;
                if id.is_none() {
                    r.cost_q16 += self.spelling.spell_frozen(unit);
                    r.novel += 1;
                }
                history.push(id.unwrap_or(u32::MAX));
                if history.len() > MAX_ORDER {
                    history.remove(0);
                }
                if self.words {
                    self.push_window(&mut window, id, unit);
                }
                continue;
            }
            ex.clear();
            let mut done = false;
            for &(order, key) in &chain {
                let Some((t, d)) = self.contexts.view(key, &ex, &mut view) else {
                    continue;
                };
                if d == 0 {
                    continue;
                }
                let e = self.see.escape(order, d, t);
                if let Some((_, c)) = id.and_then(|i| self.contexts.locate(&view, i, &ex)) {
                    r.cost_q16 += cost_q16(c, t + e);
                    done = true;
                    break;
                }
                r.cost_q16 += cost_q16(e, t + e);
                self.exclude(&view, &mut ex);
            }
            if !done {
                let (t, d) = self.dictionary(&ex);
                match id {
                    Some(i) => r.cost_q16 += cost_q16(u64::from(self.counts[i as usize]), t + d),
                    None => {
                        if d > 0 {
                            r.cost_q16 += cost_q16(d, t + d);
                        }
                        r.cost_q16 += self.spelling.spell_frozen(unit);
                        r.novel += 1;
                    }
                }
            }
            history.push(id.unwrap_or(u32::MAX));
            if history.len() > MAX_ORDER {
                history.remove(0);
            }
        }
        r
    }

    /// Teaches the octal mixer on a text with everything else frozen (0.9.12, the mixer in
    /// training): each unit is coded as [`Mind::measure_frozen`] codes it, then only the mixer
    /// learns from its decisions; the dictionary, the contexts, the spelling and the history do
    /// not change. Bulk learning does not teach the mixer ([`Mind::learn_bulk`]): calling this on
    /// the start of each work before learning it in bulk teaches the mixer in the very regime
    /// of the frozen measure (a work the trained mind has not read). Returns the measure of the
    /// text, as frozen. Without the mixer it only measures.
    ///
    /// ```
    /// use monade_core::mind::Mind;
    /// let text = "the cat and the dog and the cat and the dog ".repeat(8);
    /// let mut m = Mind::new();
    /// m.set_mixer(true);
    /// m.learn_bulk(&text);
    /// let before = m.measure_frozen(&text);
    /// m.tune_mixer(&text);
    /// m.tune_mixer(&text);
    /// assert!(m.measure_frozen(&text).cost_q16 < before.cost_q16);
    /// ```
    pub fn tune_mixer(&mut self, text: &str) -> Reading {
        if !self.mixed {
            return self.measure_frozen(text);
        }
        let mut r = Reading::default();
        let mut history = self.history.clone();
        let mut window = self.window.clone();
        let trie = Trie::build(&self.counts);
        let mut trace = Vec::new();
        for unit in units(text) {
            r.chars += unit.chars().count() as u64;
            r.units += 1;
            let id = self.units.get(unit);
            let chain = self.chain_mixed(&history, &window);
            let mut m = Measure(0);
            trace.clear();
            self.mixer.code(
                &trie,
                &self.contexts,
                &chain,
                id,
                &mut Io::Put(&mut m),
                &mut trace,
            );
            self.mixer.learn(&trace, id.is_none());
            r.cost_q16 += m.0;
            if id.is_none() {
                r.cost_q16 += self.spelling.spell_frozen(unit);
                r.novel += 1;
            }
            history.push(id.unwrap_or(u32::MAX));
            if history.len() > MAX_ORDER {
                history.remove(0);
            }
            if self.words {
                self.push_window(&mut window, id, unit);
            }
        }
        r
    }

    /// Reads a text and writes it as real bits: the bytes a mind that knows the same
    /// (for example a new mind, if this one is new) decodes with [`Mind::decode`].
    pub fn encode(&mut self, text: &str) -> (Vec<u8>, Reading) {
        let us = units(text);
        let mut w = Writing(0, Encoder::new());
        let mut r = Reading::default();
        let mut vote = Vote::default();
        for u in &us {
            let before = w.0;
            let mut x = self.step(u, &mut w, &mut vote);
            x.cost_q16 = w.0 - before;
            r.add(&x);
        }
        self.life.add(&r);
        let mut out = (us.len() as u64).to_le_bytes().to_vec();
        out.extend(w.1.finish());
        (out, r)
    }

    /// Decodes the bytes of [`Mind::encode`], learning exactly as the encoder did.
    pub fn decode(&mut self, bytes: &[u8]) -> Result<String, MindError> {
        let bad = || MindError("coded text is truncated or corrupt".into());
        let n = bytes.get(..8).ok_or_else(bad)?;
        let mut b = [0u8; 8];
        b.copy_from_slice(n);
        let n = u64::from_le_bytes(b);
        let mut dec = Decoder::new(&bytes[8..]);
        let mut out = String::new();
        let mut r = Reading::default();
        let mut vote = Vote::default();
        for _ in 0..n {
            let u = self.decode_unit(&mut dec, &mut vote)?;
            r.chars += u.chars().count() as u64;
            r.units += 1;
            out.push_str(&u);
        }
        self.life.add(&r);
        Ok(out)
    }

    /// The first choice before seeing the unit, and the context that made it.
    fn first_choice(&self, chain: &[(i8, u64)]) -> Option<(u64, u32)> {
        chain
            .iter()
            .find_map(|&(_, key)| self.contexts.best(key).map(|id| (key, id)))
    }

    /// After an escape, the units of the context join the excluded ones (exclusion as in PPM),
    /// unless the context holds more than [`EXCLUDE_MAX`] units (measured: excluding the very
    /// large low-order contexts costs time and gains nothing).
    fn exclude(&self, view: &View, ex: &mut Excluded) {
        if view.units() <= EXCLUDE_MAX {
            self.contexts.exclude(view, ex);
        }
    }

    /// The total count of the excluded units in the dictionary, of those below `below`.
    fn excluded_count(&self, ex: &Excluded, below: u32) -> u64 {
        ex.iter()
            .filter(|&&e| e < below)
            .map(|&e| u64::from(self.counts[e as usize]))
            .sum()
    }

    /// The dictionary without the excluded units: total count and number of units.
    fn dictionary(&self, ex: &Excluded) -> (u64, u64) {
        (
            self.total.saturating_sub(self.excluded_count(ex, u32::MAX)),
            self.units.len() as u64 - ex.len() as u64,
        )
    }

    /// The low of unit `i` in the dictionary without the excluded units.
    fn dictionary_low(&self, i: u32, ex: &Excluded) -> u64 {
        self.cumulative.prefix(i as usize) - self.excluded_count(ex, i)
    }

    /// One unit of the cycle: the vote, the surprise (to the sink), the learning.
    fn step(&mut self, unit: &str, sink: &mut dyn Sink, vote: &mut Vote) -> Reading {
        let mut r = Reading {
            chars: unit.chars().count() as u64,
            units: 1,
            ..Reading::default()
        };
        let id = self.units.get(unit);
        let chain = self.chain_mixed(&self.history, &self.window);
        let first = self.first_choice(&chain);
        if id.is_some() && first.map(|f| f.1) == id {
            r.hits = 1;
        }
        if self.mixed {
            let io = &mut Io::Put(sink);
            if self
                .mixer
                .unit(&self.contexts, &self.counts, &chain, id, io)
                .is_none()
            {
                self.spelling.spell(unit, sink);
                r.novel = 1;
            }
            self.gather_pressure();
            self.learn(&chain, first, unit);
            return r;
        }
        let Vote { ex, view } = vote;
        ex.clear();
        let mut found = false;
        for &(order, key) in &chain {
            let Some((t, d)) = self.contexts.view(key, ex, view) else {
                continue;
            };
            if d == 0 {
                continue;
            }
            let e = self.see.escape(order, d, t);
            if let Some((low, c)) = id.and_then(|i| self.contexts.locate(view, i, ex)) {
                sink.event(low, c, t + e);
                self.see.update(order, d, t, false);
                found = true;
                break;
            }
            sink.event(t, e, t + e);
            self.see.update(order, d, t, true);
            self.exclude(view, ex);
        }
        if !found {
            let (t, d) = self.dictionary(ex);
            match id {
                Some(i) => {
                    let low = if sink.wants_low() {
                        self.dictionary_low(i, ex)
                    } else {
                        0
                    };
                    sink.event(low, u64::from(self.counts[i as usize]), t + d);
                }
                None => {
                    if d > 0 {
                        sink.event(t, d, t + d);
                    }
                    self.spelling.spell(unit, sink);
                    r.novel = 1;
                }
            }
        }
        self.learn(&chain, first, unit);
        r
    }

    /// Decodes one unit: the same vote as [`Mind::step`], read from the coder.
    fn decode_unit(&mut self, dec: &mut Decoder<'_>, vote: &mut Vote) -> Result<String, MindError> {
        let corrupt = || MindError("coded text is corrupt".into());
        let chain = self.chain_mixed(&self.history, &self.window);
        let first = self.first_choice(&chain);
        if self.mixed {
            let io = &mut Io::Get(dec);
            let unit = match self
                .mixer
                .unit(&self.contexts, &self.counts, &chain, None, io)
            {
                Some(i) => self
                    .units
                    .try_unit(i)
                    .map(str::to_string)
                    .ok_or_else(corrupt)?,
                None => String::from_utf8(self.spelling.unspell(dec)).map_err(|_| corrupt())?,
            };
            self.gather_pressure();
            self.learn(&chain, first, &unit);
            return Ok(unit);
        }
        let Vote { ex, view } = vote;
        ex.clear();
        let mut id = None;
        for &(order, key) in &chain {
            let Some((t, d)) = self.contexts.view(key, ex, view) else {
                continue;
            };
            if d == 0 {
                continue;
            }
            let e = self.see.escape(order, d, t);
            let x = dec.target(t + e);
            if x < t {
                let (lid, low, c) = self.contexts.seek(view, x, ex).ok_or_else(corrupt)?;
                dec.consume(low, c, t + e);
                self.see.update(order, d, t, false);
                id = Some(lid);
                break;
            }
            dec.consume(t, e, t + e);
            self.see.update(order, d, t, true);
            self.exclude(view, ex);
        }
        let unit = match id {
            Some(i) => self
                .units
                .try_unit(i)
                .map(str::to_string)
                .ok_or_else(corrupt)?,
            None => {
                let (t, d) = self.dictionary(ex);
                let mut known = None;
                if d > 0 {
                    let x = dec.target(t + d);
                    if x < t {
                        // The smallest unit whose cumulative count, without the excluded, passes x.
                        let mut adj = 0u64;
                        let i = loop {
                            let i = self.cumulative.find(x + adj) as u32;
                            let e = self.excluded_count(ex, i.saturating_add(1));
                            if e == adj {
                                break i;
                            }
                            adj = e;
                        };
                        if i as usize >= self.units.len() {
                            return Err(corrupt());
                        }
                        let low = self.dictionary_low(i, ex);
                        dec.consume(low, u64::from(self.counts[i as usize]), t + d);
                        known = Some(self.units.unit(i).to_string());
                    } else {
                        dec.consume(t, d, t + d);
                    }
                }
                match known {
                    Some(u) => u,
                    None => String::from_utf8(self.spelling.unspell(dec)).map_err(|_| corrupt())?,
                }
            }
        };
        self.learn(&chain, first, &unit);
        Ok(unit)
    }

    /// Learning after one unit: dictionary, penalty of a wrong first choice, links, history.
    fn learn(&mut self, chain: &[(i8, u64)], first: Option<(u64, u32)>, unit: &str) {
        let (id, new) = match self.units.get(unit) {
            Some(i) => (i, false),
            None => {
                let i = self.units.push(unit);
                self.counts.push(0);
                self.cumulative.push(0);
                (i, true)
            }
        };
        let counted = self.counts[id as usize] < u32::MAX;
        if counted {
            self.counts[id as usize] += 1;
            self.cumulative.add(id as usize, 1);
            self.total += 1;
        }
        self.mixer.observe(id, new, counted);
        self.units_read += 1;
        // Decision 2C: no penalty on the counts; each context counts its own errors (table).
        let _ = first;
        let init = self.inherited(id);
        for &(order, key) in chain {
            if order < 0 {
                continue;
            }
            let scars = &self.scars;
            self.contexts
                .observe_inherit(key, id, init, &|k, u| scars.has(k ^ unit_vector(u)));
        }
        self.remember_near();
        self.keep_word(id, unit);
        self.history.push(id);
        if self.history.len() > MAX_ORDER {
            self.history.remove(0);
        }
        if self.words {
            let mut w = std::mem::take(&mut self.window);
            self.push_window(&mut w, Some(id), unit);
            self.window = w;
        }
    }

    /// Information inheritance (0.9.7): the first link of a new context starts from the
    /// probability of its unit in the dictionary (order 0), with the initial frequency of PPMd
    /// (D. Shkarin): a frequent unit enters a new context already strong. Read and bulk
    /// learning compute it at the same moment, so they still give the same mind.
    fn inherited(&self, id: u32) -> Score {
        inherit(
            self.counts[id as usize],
            self.total,
            self.units.len() as u64,
        )
    }
    /// The history of a prompt (units unknown to the mind break nothing: their contexts are empty).
    fn history_of(&self, prompt: &str) -> Vec<u32> {
        let us = units(prompt);
        us.iter()
            .rev()
            .take(MAX_ORDER)
            .rev()
            .map(|u| self.units.get(u).unwrap_or(u32::MAX))
            .collect()
    }

    /// Up to 8 candidates for the unit after `prompt`, most probable first (does not learn).
    pub fn predict(&self, prompt: &str) -> Vec<Candidate> {
        self.candidates(&self.history_of(prompt), &self.dictionary_top())
    }

    /// The 8 most frequent units.
    fn dictionary_top(&self) -> Vec<u32> {
        let mut top: Vec<(u32, u32)> = Vec::with_capacity(SLOTS + 1);
        for (i, &c) in self.counts.iter().enumerate() {
            if top.len() < SLOTS || c > top[SLOTS - 1].0 {
                top.push((c, i as u32));
                top.sort_by_key(|&(c, i)| (core::cmp::Reverse(c), i));
                top.truncate(SLOTS);
            }
        }
        top.into_iter().map(|(_, i)| i).collect()
    }

    /// The probability of a known unit after a chain, in Q32 (integers only).
    fn probability_q32(
        &self,
        chain: &[(i8, u64)],
        id: u32,
        vote: &mut Vote,
        mixed: Option<&Trie>,
    ) -> u64 {
        if let Some(trie) = mixed {
            let mut p = Probe(1 << 32);
            let io = &mut Io::Put(&mut p);
            self.mixer
                .code(trie, &self.contexts, chain, Some(id), io, &mut Vec::new());
            return p.0 as u64;
        }
        let mut p: u128 = 1 << 32;
        let Vote { ex, view } = vote;
        ex.clear();
        for &(order, key) in chain {
            let Some((t, d)) = self.contexts.view(key, ex, view) else {
                continue;
            };
            if d == 0 {
                continue;
            }
            let e = self.see.escape(order, d, t);
            if let Some((_, c)) = self.contexts.locate(view, id, ex) {
                return (p * u128::from(c) / u128::from(t + e)) as u64;
            }
            p = p * u128::from(e) / u128::from(t + e);
            self.exclude(view, ex);
        }
        let (t, d) = self.dictionary(ex);
        let c = u64::from(self.counts[id as usize]);
        if c == 0 || t + d == 0 {
            return 0;
        }
        (p * u128::from(c) / u128::from(t + d)) as u64
    }

    fn candidates(&self, history: &[u32], dictionary: &[u32]) -> Vec<Candidate> {
        let chain = self.chain(history);
        let mut ids: Vec<(u32, i8, u32)> = Vec::new();
        for &(order, key) in &chain {
            let mut all = self.contexts.all_links(key);
            all.sort_by_key(|&(id, c)| (core::cmp::Reverse(c), id));
            for (id, c) in all.into_iter().take(4 * SLOTS) {
                if !ids.iter().any(|x| x.0 == id) {
                    ids.push((id, order, c as u32));
                }
            }
        }
        for &id in dictionary {
            if !ids.iter().any(|x| x.0 == id) {
                ids.push((id, 0, self.counts[id as usize]));
            }
        }
        let mut vote = Vote::default();
        let mut own = None;
        let mixed = self.mixed.then(|| self.trie(&mut own));
        let mut out: Vec<(u64, Candidate)> = ids
            .into_iter()
            .map(|(id, order, c)| {
                let p = self.probability_q32(&chain, id, &mut vote, mixed);
                (
                    p,
                    Candidate {
                        unit: self.units.unit(id).to_string(),
                        order,
                        count: c,
                        permille: ((u128::from(p) * 1000) >> 32) as u32,
                    },
                )
            })
            .collect();
        out.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.unit.cmp(&b.1.unit)));
        out.into_iter().take(SLOTS).map(|(_, c)| c).collect()
    }

    /// Continues `prompt` by `n` units, always taking the most probable (does not learn).
    pub fn continue_text(&self, prompt: &str, n: usize) -> String {
        self.continue_with_orders(prompt, n).0
    }

    /// As [`Mind::continue_text`], with the order of the longest context that proposed
    /// each unit: a long run of 8 means the mind is copying a sequence it has read.
    pub fn continue_with_orders(&self, prompt: &str, n: usize) -> (String, Vec<i8>) {
        let mut history = self.history_of(prompt);
        let dictionary = self.dictionary_top();
        let mut out = String::new();
        let mut orders = Vec::new();
        for _ in 0..n {
            let Some(c) = self.candidates(&history, &dictionary).into_iter().next() else {
                break;
            };
            out.push_str(&c.unit);
            orders.push(c.order);
            history.push(self.units.get(&c.unit).unwrap_or(u32::MAX));
            if history.len() > MAX_ORDER {
                history.remove(0);
            }
        }
        (out, orders)
    }

    /// Sleep: the scars age one generation; a context wrong more often than it was used is
    /// pruned (decision 2C); no score is lowered, and links are deleted only when memory needs
    /// it: above [`crate::table::FILL_HIGH`] of the records in use, the weakest go (from the
    /// lowest score upward) until the use is at most [`crate::table::FILL_LOW`]. Each deleted
    /// link leaves a scar.
    pub fn sleep(&mut self) -> Sleep {
        let mut s = Sleep::default();
        self.scars.sleep();
        let scars = &mut self.scars;
        self.contexts
            .sleep(&mut |key, id| scars.mark(key ^ unit_vector(id)), &mut s);
        (s.concepts_moved, s.exchange_tried) = self.exchange_concepts();
        if let Some(shift) = self.logos_sleep {
            let full = self.logos_keep > 0 && self.logos_buffer.len() >= self.logos_keep;
            if full && self.mixer.levels() != crate::mixer::Levels::One {
                let f = self.train_logos(shift, crate::mixer::LOGOS_SLOTS);
                s.logos_tried = f.tried as u64;
                s.logos_accepted = f.found.len() as u64;
                s.logos_outside = f.found.iter().filter(|x| x.outside).count() as u64;
            }
        }
        self.sleeps += 1;
        s
    }

    /// The memory the mind uses, in bytes: the fixed table, the dictionary, the rest.
    pub fn memory_bytes(&self) -> u64 {
        let units: u64 = self.units.bytes() + 4 * self.counts.len() as u64;
        let near: u64 = self.near.values().map(|r| 16 * r.len() as u64 + 40).sum();
        self.contexts.bytes() + units + near + 300_000 + self.scars.words().0.len() as u64 * 16
    }

    /// Bytes of the table of contexts (fixed).
    pub fn contexts_bytes(&self) -> u64 {
        self.contexts.bytes()
    }

    /// Records of the table given way for room since the mind was made.
    pub fn evicted(&self) -> u64 {
        self.contexts.evicted()
    }

    /// Reads a text into the mind without measuring it, for large corpora: the contexts are
    /// updated by 8 threads, one per partition.
    ///
    /// The contract (0.9.8): the dictionary, the contexts, the nearest contexts, the spelling,
    /// the scars and the history come out exactly as after [`Mind::read`]. Bulk learning is a
    /// regime of its own in two things: nothing is measured (the measures of life in the arena
    /// `state` do not move), and SEE does not learn (the arena `see` does not move). SEE learns
    /// from the vote, with its exclusions, which the threads do not share. Measured at the dev
    /// bench (CHANGELOG 0.9.8): SEE trained during training, exactly (by [`Mind::read`]) or
    /// replayed in bulk without exclusion, made the held-out text cost more than SEE left to
    /// learn on the text it is measured on.
    ///
    /// The octal mixer learns only by coding, so bulk learning does not teach it either (0.9.8:
    /// reading the last 4096 or 32768 units of every work one by one, for it to learn, was
    /// measured and gained at most 0.007 bits per character frozen, 0.001 after training, for
    /// much slower learning). Its dictionary trie follows the dictionary if the mixer is on
    /// and has one; otherwise it is dropped (rebuilt when needed).
    pub fn learn_bulk(&mut self, text: &str) -> Reading {
        if !self.mixed {
            self.mixer.forget();
        }
        let mut r = Reading::default();
        let mut obs: Vec<(u64, u32, Score)> = Vec::with_capacity(1 << 22);
        let flush = |m: &mut Mind, obs: &mut Vec<(u64, u32, Score)>| {
            let scars = &m.scars;
            let none = scars.marked() == 0;
            m.contexts
                .observe_all(obs, &|k, u| !none && scars.has(k ^ unit_vector(u)), true);
            obs.clear();
        };
        for unit in units(text) {
            r.chars += unit.chars().count() as u64;
            r.units += 1;
            let known = self.units.get(unit);
            if known.is_none() {
                r.novel += 1;
                self.spelling.spell_cost(unit);
            }
            let id = known.unwrap_or_else(|| {
                let i = self.units.push(unit);
                self.counts.push(0);
                self.cumulative.push(0);
                i
            });
            let counted = self.counts[id as usize] < u32::MAX;
            if counted {
                self.counts[id as usize] += 1;
                self.cumulative.add(id as usize, 1);
                self.total += 1;
            }
            self.mixer.observe(id, known.is_none(), counted);
            self.units_read += 1;
            let top = self.history.len().min(MAX_ORDER);
            let init = self.inherited(id);
            for order in (1..=top).rev() {
                let key = context_key(&self.history, order);
                obs.push((key, id, init));
            }
            if self.words && self.mixed {
                for (_, key) in self.window.keys() {
                    obs.push((key, id, init));
                }
                for (_, key) in self.logos_keys(&self.window) {
                    obs.push((key, id, init));
                }
                if self.mixer.levels() == crate::mixer::Levels::Three && !self.concept_programs() {
                    for (_, key) in self.window.concept_keys() {
                        obs.push((key, id, init));
                    }
                }
                if self.logos_keep > 0 && is_word_unit(unit) {
                    let k = self.logos_keep;
                    if self.logos_warm {
                        // Always the last 2 · keep: the search reads the last keep, the
                        // programs kept warm up on the keep before (in steps of keep / 8).
                        if self.logos_buffer.len() >= 2 * k + k / 8 {
                            let extra = self.logos_buffer.len() - 2 * k;
                            self.logos_buffer.drain(..extra);
                        }
                    } else if self.logos_buffer.len() >= 2 * k {
                        self.logos_buffer.drain(..k);
                    }
                    self.logos_buffer.push((self.window.logos_window(), id));
                }
            }
            self.remember_near();
            self.keep_word(id, unit);
            self.history.push(id);
            if self.history.len() > MAX_ORDER {
                self.history.remove(0);
            }
            if self.words {
                let mut w = std::mem::take(&mut self.window);
                self.push_window(&mut w, Some(id), unit);
                self.window = w;
            }
            if obs.len() >= 1 << 22 {
                flush(self, &mut obs);
            }
        }
        flush(self, &mut obs);
        r
    }

    fn remember_near(&mut self) {
        // Only when the nearest context is in use (it costs a sketch per unit).
        if self.near_max > 0 && self.history.len() >= MAX_ORDER {
            let key = context_key(&self.history, MAX_ORDER);
            let last = self.history[self.history.len() - 1];
            let sk = sketch(&self.history);
            let ring = self.near.entry(last).or_default();
            if !ring.iter().any(|&(k, _)| k == key) {
                if ring.len() >= NEAR_RING {
                    ring.remove(0);
                }
                ring.push((key, sk));
            }
        }
    }

    /// The counts of what is in the mind.
    pub fn stats(&self) -> Stats {
        let mut st = Stats {
            units: self.units.len() as u64,
            contexts: self.contexts.occupied(),
            scars: self.scars.marked(),
            sleeps: self.sleeps,
            ..Stats::default()
        };
        for (_, scores) in self.contexts.records() {
            for s in scores {
                st.links += 1;
                let band = match s.get() {
                    0 | 1 => 0,
                    2..=3 => 1,
                    4..=15 => 2,
                    16..=63 => 3,
                    64..=253 => 4,
                    _ => 5,
                };
                st.bands[band] += 1;
            }
        }
        st
    }

    /// The census of the contexts along `text`, order 1 … 8 (entry `k` is order `k + 1`); does
    /// not learn. `seen` keeps the contexts already counted across calls (one text per work).
    ///
    /// ```
    /// use monade_core::mind::{Mind, OrderCensus, MAX_ORDER};
    /// let mut m = Mind::new();
    /// m.read("a b a b a b a b");
    /// let mut c = [OrderCensus::default(); MAX_ORDER];
    /// let mut seen = Default::default();
    /// m.census("a b a b", &mut c, &mut seen);
    /// assert_eq!(c[0].positions, 6); // 7 units: the spaces are units too
    /// assert!(c[0].present >= 1);
    /// ```
    pub fn census(
        &self,
        text: &str,
        out: &mut [OrderCensus; MAX_ORDER],
        seen: &mut [FixedMap<u64, ()>; MAX_ORDER],
    ) {
        let mut history: Vec<u32> = Vec::with_capacity(MAX_ORDER + 1);
        for unit in units(text) {
            if !history.is_empty() {
                let keys = context_keys(&history);
                for (k, &key) in keys.iter().enumerate() {
                    let c = &mut out[k];
                    c.positions += 1;
                    if !self.contexts.contains(key) {
                        continue;
                    }
                    c.present += 1;
                    if seen[k].insert(key, ()).is_none() {
                        c.distinct += 1;
                        if k > 0 {
                            let best = self.contexts.best(key);
                            if best.is_some() && best == self.contexts.best(keys[k - 1]) {
                                c.same_best += 1;
                            }
                        }
                    }
                }
            }
            history.push(self.units.get(unit).unwrap_or(u32::MAX));
            if history.len() > MAX_ORDER {
                history.remove(0);
            }
        }
    }

    /// The shape of the table of contexts (records, nodes, leaves by links).
    pub fn table_shape(&self) -> crate::table::Shape {
        self.contexts.shape()
    }

    /// Everything read since the mind was born.
    pub fn life(&self) -> Reading {
        self.life
    }

    /// The names of the arenas, in the order they are written and read.
    pub const ARENAS: [&'static str; 9] = [
        "units", "contexts", "near", "spelling", "scars", "state", "see", "mixer", "logos",
    ];

    /// The arenas a mind saved by an older Monade may lack (read as empty).
    pub const OPTIONAL_ARENAS: [&'static str; 1] = ["logos"];

    /// Writes one arena (canonical: the same mind gives the same bytes).
    pub fn write_arena(&self, name: &str, w: &mut dyn Write) -> io::Result<()> {
        match name {
            "units" => {
                for (u, &c) in self.units.iter().zip(&self.counts) {
                    w.write_all(&c.to_le_bytes())?;
                    w.write_all(&[u.len() as u8])?;
                    w.write_all(u.as_bytes())?;
                }
            }
            "contexts" => self.contexts.write(w)?,
            "near" => {
                let mut lasts: Vec<u32> = self.near.keys().copied().collect();
                lasts.sort_unstable();
                for last in lasts {
                    let ring = &self.near[&last];
                    w.write_all(&last.to_le_bytes())?;
                    w.write_all(&[ring.len() as u8])?;
                    for &(k, s) in ring {
                        w.write_all(&k.to_le_bytes())?;
                        w.write_all(&s.to_le_bytes())?;
                    }
                }
            }
            "spelling" => {
                for row in self
                    .spelling
                    .c1
                    .iter()
                    .chain(core::iter::once(&self.spelling.c0))
                {
                    for c in row {
                        w.write_all(&c.to_le_bytes())?;
                    }
                }
            }
            "scars" => {
                let (cur, prev, marked) = self.scars.words();
                w.write_all(&marked.to_le_bytes())?;
                for x in cur.iter().chain(prev) {
                    w.write_all(&x.to_le_bytes())?;
                }
            }
            "state" => {
                for n in [
                    self.sleeps,
                    self.life.chars,
                    self.life.units,
                    self.life.novel,
                    self.life.hits,
                    self.life.cost_q16,
                    self.history.len() as u64,
                ] {
                    w.write_all(&n.to_le_bytes())?;
                }
                for &h in &self.history {
                    w.write_all(&h.to_le_bytes())?;
                }
            }
            "see" => {
                for &(e, n) in self.see.cells() {
                    w.write_all(&e.to_le_bytes())?;
                    w.write_all(&n.to_le_bytes())?;
                }
            }
            "mixer" => self.mixer.write(w)?,
            "logos" => {
                // The programs: their number (u32), then each: slot, length, 2 bytes zero,
                // the gain (i64), the D34 words of the program.
                w.write_all(&(self.logos.len() as u32).to_le_bytes())?;
                for l in &self.logos {
                    let code = l.program.code();
                    w.write_all(&[l.slot, code.len() as u8, 0, 0])?;
                    w.write_all(&l.gain_q16.to_le_bytes())?;
                    for i in code {
                        let b = i.to_word().map_err(|_| {
                            io::Error::new(io::ErrorKind::InvalidData, "a Logos word")
                        })?;
                        w.write_all(&b)?;
                    }
                }
            }
            _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, "unknown arena")),
        }
        Ok(())
    }

    /// Reads one arena of `size` bytes into a mind being loaded (arenas in the order of [`Mind::ARENAS`]).
    pub fn read_arena(&mut self, name: &str, r: &mut dyn Read, size: u64) -> Result<(), MindError> {
        let bad = || MindError(format!("arena {name} is truncated or malformed"));
        let mut rd = Reader { r, left: size };
        match name {
            "units" => {
                while rd.left > 0 {
                    let c = rd.u32().ok_or_else(bad)?;
                    let n = usize::from(rd.u8().ok_or_else(bad)?);
                    let b = rd.take(n).ok_or_else(bad)?;
                    let s = String::from_utf8(b).map_err(|_| bad())?;
                    let n = self.units.len() as u32;
                    if self.units.push(&s) != n {
                        return Err(bad());
                    }
                    self.counts.push(c);
                    self.total += u64::from(c);
                }
            }
            "contexts" => {
                let max = self.units.len() as u32;
                let mut next = || rd.u64();
                self.contexts = Table::read(&mut next, max).ok_or_else(bad)?;
            }
            "near" => {
                while rd.left > 0 {
                    let last = rd.u32().ok_or_else(bad)?;
                    let n = rd.u8().ok_or_else(bad)?;
                    let mut ring = Vec::with_capacity(usize::from(n));
                    for _ in 0..n {
                        ring.push((rd.u64().ok_or_else(bad)?, rd.u64().ok_or_else(bad)?));
                    }
                    self.near.insert(last, ring);
                }
            }
            "spelling" => {
                for p in 0..=SYMS {
                    for x in 0..SYMS {
                        let c = rd.u32().ok_or_else(bad)?;
                        if p < SYMS {
                            self.spelling.c1[p][x] = c;
                        } else {
                            self.spelling.c0[x] = c;
                        }
                    }
                }
                self.spelling.recount();
            }
            "scars" => {
                let marked = rd.u64().ok_or_else(bad)?;
                let words = (rd.left / 16) as usize;
                let mut cur = Vec::with_capacity(words);
                let mut prev = Vec::with_capacity(words);
                for k in 0..words * 2 {
                    let x = rd.u64().ok_or_else(bad)?;
                    if k < words {
                        cur.push(x);
                    } else {
                        prev.push(x);
                    }
                }
                self.scars = Scars::from_words(cur, prev, marked).ok_or_else(bad)?;
            }
            "state" => {
                let mut n = [0u64; 7];
                for x in &mut n {
                    *x = rd.u64().ok_or_else(bad)?;
                }
                self.sleeps = n[0];
                self.life = Reading {
                    chars: n[1],
                    units: n[2],
                    novel: n[3],
                    hits: n[4],
                    cost_q16: n[5],
                };
                for _ in 0..n[6].min(MAX_ORDER as u64) {
                    self.history.push(rd.u32().ok_or_else(bad)?);
                }
            }
            "see" => {
                let mut cells = Vec::with_capacity(crate::see::CELLS);
                for _ in 0..crate::see::CELLS {
                    let e = rd.u32().ok_or_else(bad)?;
                    let n = rd.u32().ok_or_else(bad)?;
                    cells.push((e, n));
                }
                self.see = See::from_cells(cells).ok_or_else(bad)?;
            }
            "mixer" => {
                let known = [
                    crate::mixer::Levels::One,
                    crate::mixer::Levels::Two,
                    crate::mixer::Levels::Three,
                ];
                if known.iter().any(|&l| size == Mixer::bytes(l)) {
                    self.mixer = Mixer::read(rd.r).ok_or_else(bad)?;
                } else {
                    // A mixer saved by an older Monade (other inputs, 0.9.8 … 0.9.12): it is
                    // read through (its pages are checked) and starts again; the rest is kept.
                    let v = rd.u32().ok_or_else(bad)?;
                    if !(1..=Mixer::VERSION_MAX).contains(&v) {
                        return Err(bad());
                    }
                    let rest = rd.left;
                    let read = io::copy(&mut (&mut *rd.r).take(rest), &mut io::sink())
                        .map_err(|_| bad())?;
                    if read != rest {
                        return Err(bad());
                    }
                    self.mixer = Mixer::new();
                    self.mixer_restarted = true;
                }
                rd.left = 0;
            }
            "logos" => {
                let n = rd.u32().ok_or_else(bad)?;
                let mut programs = Vec::new();
                for _ in
                    0..n.min((crate::mixer::LOGOS_SLOTS + crate::mixer::PLANE_SLOTS) as u32 + 1)
                {
                    let head = rd.take(12).ok_or_else(bad)?;
                    let (slot, len) = (head[0], usize::from(head[1]));
                    let mut g = [0u8; 8];
                    g.copy_from_slice(&head[4..12]);
                    let mut code = Vec::with_capacity(len);
                    for _ in 0..len {
                        let b = rd.take(8).ok_or_else(bad)?;
                        let mut word = [0u8; 8];
                        word.copy_from_slice(&b);
                        code.push(crate::logos::Instr::from_word(word).map_err(|_| bad())?);
                    }
                    let program = crate::logos::verify(&code).map_err(|_| bad())?;
                    programs.push(LogosSlot {
                        slot,
                        program,
                        gain_q16: i64::from_le_bytes(g),
                    });
                }
                if rd.left != 0 {
                    return Err(bad());
                }
                self.set_logos(programs).map_err(|_| bad())?;
            }
            _ => return Err(MindError(format!("unknown arena {name}"))),
        }
        if rd.left != 0 {
            return Err(bad());
        }
        if name == "units" {
            for &c in &self.counts {
                self.cumulative.push(u64::from(c));
            }
        }
        Ok(())
    }

    /// The mind as named arenas of bytes in memory (for tests and small minds).
    pub fn to_arenas(&self) -> Vec<(&'static str, Vec<u8>)> {
        Mind::ARENAS
            .iter()
            .map(|&n| {
                let mut v = Vec::new();
                // Writing to a vector cannot fail.
                let _ = self.write_arena(n, &mut v);
                (n, v)
            })
            .collect()
    }

    /// A mind from arenas in memory.
    pub fn from_arenas(arenas: &[(String, Vec<u8>)]) -> Result<Mind, MindError> {
        let mut m = Mind::new();
        for name in Mind::ARENAS {
            let Some((_, b)) = arenas.iter().find(|(n, _)| n == name) else {
                if Mind::OPTIONAL_ARENAS.contains(&name) {
                    continue;
                }
                return Err(MindError(format!("arena {name} missing")));
            };
            m.read_arena(name, &mut b.as_slice(), b.len() as u64)?;
        }
        Ok(m)
    }
}

/// A reader of little-endian values from a stream of known length.
struct Reader<'a> {
    r: &'a mut dyn Read,
    left: u64,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<Vec<u8>> {
        if self.left < n as u64 {
            return None;
        }
        let mut b = vec![0u8; n];
        self.r.read_exact(&mut b).ok()?;
        self.left -= n as u64;
        Some(b)
    }
    fn fixed<const N: usize>(&mut self) -> Option<[u8; N]> {
        if self.left < N as u64 {
            return None;
        }
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).ok()?;
        self.left -= N as u64;
        Some(b)
    }
    fn u8(&mut self) -> Option<u8> {
        self.fixed::<1>().map(|b| b[0])
    }
    fn u32(&mut self) -> Option<u32> {
        self.fixed::<4>().map(u32::from_le_bytes)
    }
    fn u64(&mut self) -> Option<u64> {
        self.fixed::<8>().map(u64::from_le_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const TEXT: &str = "Nel mezzo del cammin di nostra vita mi ritrovai per una selva oscura, \
                        ché la diritta via era smarrita. Ahi quanto a dir qual era è cosa dura \
                        esta selva selvaggia e aspra e forte che nel pensier rinova la paura!";

    #[test]
    fn units_are_lossless_and_short() {
        let us = units("Precipitevolissimevolmente, è 42!\n");
        assert_eq!(us.concat(), "Precipitevolissimevolmente, è 42!\n");
        assert!(us.iter().all(|u| u.chars().count() <= MAX_UNIT));
        assert_eq!(us[0], "Precipit");
        assert!(us.contains(&"è") && us.contains(&"42") && us.contains(&"\n"));
    }

    #[test]
    fn repetition_is_cheaper() {
        let mut m = Mind::new();
        let a = m.read(TEXT);
        // The doorkeeper: contexts get a record at their second sighting; the third reading uses them.
        m.read(TEXT);
        let b = m.read(TEXT);
        assert!(
            b.milli_bpc() * 3 < a.milli_bpc(),
            "{} vs {}",
            b.milli_bpc(),
            a.milli_bpc()
        );
        assert!(b.hits > b.units / 2);
        assert_eq!(b.novel, 0);
    }

    #[test]
    fn deterministic_and_saved_exactly() {
        let mut a = Mind::new();
        let mut b = Mind::new();
        a.read(TEXT);
        b.read(TEXT);
        assert_eq!(a.to_arenas(), b.to_arenas());
        a.sleep();
        let saved: Vec<(String, Vec<u8>)> = a
            .to_arenas()
            .into_iter()
            .map(|(n, v)| (n.to_string(), v))
            .collect();
        let back = Mind::from_arenas(&saved).unwrap();
        assert_eq!(back.to_arenas(), a.to_arenas());
        // The restored mind reads on exactly as the original.
        let mut a2 = a.clone();
        let mut back2 = back;
        assert_eq!(a2.read(TEXT), back2.read(TEXT));
    }

    #[test]
    fn sleep_keeps_knowledge_with_room_and_prunes_the_weakest_when_full() {
        // With room: no link deleted, no score lowered, no scar.
        let mut m = Mind::new();
        m.read(TEXT);
        let links = m.stats().links;
        let before: Vec<_> = m.contexts.records().collect();
        let s = m.sleep();
        assert_eq!(s.links_before, links);
        assert_eq!((s.deleted, s.threshold, m.stats().scars), (0, 0, 0));
        assert_eq!(m.contexts.records().collect::<Vec<_>>(), before);
        // Nearly full (1024 records): the weakest go, each with a scar, until there is room.
        let mut f = Mind::with_memory(1 << 16);
        let text: String = (0..6000u64)
            .map(|i| format!("w{} ", (i * 7919) % 1009))
            .collect();
        f.learn_bulk(&text);
        let full: Vec<_> = f.contexts.records().collect();
        let s = f.sleep();
        assert!(s.threshold > 0 && s.deleted > s.unreliable, "{s:?}");
        assert!(s.used_after * 1000 <= s.records * crate::table::FILL_LOW);
        assert!(f.stats().scars > 0 && f.stats().scars <= s.deleted);
        assert_eq!(f.stats().links, s.links_before - s.deleted);
        // The control that must fail: under pressure the links are not all kept.
        assert_ne!(f.contexts.records().collect::<Vec<_>>(), full);
    }

    #[test]
    fn prediction_after_learning() {
        let mut m = Mind::new();
        for _ in 0..4 {
            m.read(TEXT);
        }
        let p = m.predict("Nel mezzo del ");
        assert_eq!(p[0].unit, "cammin");
        assert!(p[0].permille > 500, "{}", p[0].permille);
        assert!(p.windows(2).all(|w| w[0].permille >= w[1].permille));
        let (_, orders) = m.continue_with_orders("Nel mezzo del ", 4);
        assert_eq!(orders.len(), 4);
        assert!(p.len() <= SLOTS);
        assert_eq!(m.continue_text("Nel mezzo del ", 3), "cammin di");
    }

    #[test]
    fn encode_decode_round_trip_and_size() {
        let text = format!("{TEXT} {TEXT} Ahi, è dura! 42 × 7 = 294.\n{TEXT}");
        let mut a = Mind::new();
        let (bytes, r) = a.encode(&text);
        let mut b = Mind::new();
        assert_eq!(b.decode(&bytes).unwrap(), text);
        // The decoder learned exactly as the encoder, SEE included (the arena `state` also
        // holds the measures, which differ: the decoder does not measure).
        assert_eq!(arenas_but(&a, &["state"]), arenas_but(&b, &["state"]));
        assert_eq!(a.history, b.history);
        // The real size matches the measured code length (8 bytes of header, 8 of flush).
        let measured = r.cost_q16 >> 16;
        let real = (bytes.len() as u64 - 16) * 8;
        assert!(
            real <= measured + measured / 50 + 64,
            "{real} vs {measured}"
        );
        assert!(real + real / 50 + 64 >= measured, "{real} vs {measured}");
        assert_eq!(r, Mind::new().read(&text));
        assert!(Mind::new().decode(&bytes[..4]).is_err());
    }

    #[test]
    fn penalty_hits_the_context_that_chose() {
        let mut m = Mind::new();
        m.read("a b a b a b a b a b a c");
        // After "a " the first choice was "b"; "c" came, so the context of order 1 that chose lost a step.
        let h = m.history_of("a ");
        let chain = m.chain(&h);
        let (key, choice) = m.first_choice(&chain).unwrap();
        assert_eq!(m.units.unit(choice), "b");
        assert!(m.contexts.contains(key));
    }

    /// A sink that encodes and checks every event: `0 < freq`, `low + freq ≤ total ≤ 2⁴⁸`.
    struct Checked(Writing, Vec<(u64, u64, u64)>);

    impl Sink for Checked {
        fn wants_low(&self) -> bool {
            true
        }
        fn event(&mut self, low: u64, freq: u64, total: u64) {
            if freq > 0 && low + freq <= total && total <= crate::coder::MAX_TOTAL {
                self.0.event(low, freq, total);
            } else {
                self.1.push((low, freq, total));
            }
        }
    }

    /// Encodes `text` unit by unit with a mind of `bytes`, checking every event, sleeping
    /// every `sleep` units; decodes it with a second mind that sleeps at the same units.
    fn checked_round_trip(text: &str, bytes: u64, sleep: usize) -> Result<(), String> {
        let us = units(text);
        let mut a = Mind::with_memory(bytes);
        let mut sink = Checked(Writing(0, Encoder::new()), Vec::new());
        let mut vote = Vote::default();
        for (n, u) in us.iter().enumerate() {
            a.step(u, &mut sink, &mut vote);
            if let Some(bad) = sink.1.first() {
                return Err(format!("unit {n} {u:?}: event {bad:?} (low, freq, total)"));
            }
            if (n + 1) % sleep == 0 {
                a.sleep();
            }
        }
        let coded = sink.0 .1.finish();
        let mut b = Mind::with_memory(bytes);
        let mut dec = Decoder::new(&coded);
        for (n, u) in us.iter().enumerate() {
            let got = b.decode_unit(&mut dec, &mut vote).map_err(|e| e.0)?;
            if got != *u {
                return Err(format!("unit {n}: decoded {got:?}, not {u:?}"));
            }
            if (n + 1) % sleep == 0 {
                b.sleep();
            }
        }
        if arenas_but(&a, &["state"]) != arenas_but(&b, &["state"]) {
            return Err("the decoder learned another mind".into());
        }
        Ok(())
    }

    #[test]
    fn a_tiny_mind_under_pressure_codes_every_unit_validly() {
        // 64 records per partition: records give way all the time, branched contexts too.
        let text: String = (0..6000u64)
            .map(|i| {
                let r = mix64(i / 3);
                format!(
                    "w{} ",
                    if r.is_multiple_of(4) {
                        i % 9
                    } else {
                        (r >> 8) % 300
                    }
                )
            })
            .collect();
        checked_round_trip(&text, 1 << 12, 997).unwrap();
        checked_round_trip(&text, 1 << 16, usize::MAX).unwrap();
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        /// Collisions everywhere, at the level of the mind: a table of 64 records per partition,
        /// few distinct words, repeated runs (deep contexts that branch and give way), sleeps.
        /// Every event of every unit is a valid interval and decode(encode(x)) == x.
        #[test]
        fn tiny_minds_code_validly(
            words in proptest::collection::vec((0u32..120, 0u8..4), 1..700),
            sleep in 50usize..400,
        ) {
            let mut text = String::new();
            for &(w, rep) in &words {
                for _ in 0..=rep {
                    text.push_str(&format!("w{w} x{} ", w % 7));
                }
            }
            if let Err(m) = checked_round_trip(&text, 1 << 12, sleep) {
                prop_assert!(false, "{}", m);
            }
        }
    }

    #[test]
    fn inheritance_at_the_limits() {
        // A unit seen once (or a count of 0) inherits nothing; the strongest start is 125.
        assert_eq!(inherit(1, 1, 1), Score::INITIAL);
        assert_eq!(inherit(0, 0, 0), Score::INITIAL);
        assert_eq!(inherit(u32::MAX, u64::from(u32::MAX), 1).get(), 125);
        assert_eq!(inherit(u32::MAX, u64::MAX, u64::MAX), Score::INITIAL);
        // Half of the dictionary: the first step above 1 (PPMd's rule).
        assert_eq!(inherit(51, 100, 0).get(), 2 + 2);
    }

    proptest! {
        /// Inheritance never overflows, stays in 2 ..= 125, and grows with the count.
        #[test]
        fn inheritance_is_bounded_and_monotone(
            count in 0u32..=u32::MAX,
            extra in 0u64..=u64::MAX,
            units in 0u64..=u64::MAX,
            step in 0u32..1000,
        ) {
            let total = u64::from(count).saturating_add(extra);
            let a = inherit(count, total, units).get();
            prop_assert!((2..=125).contains(&a));
            let more = count.saturating_add(step);
            let total2 = total.saturating_add(u64::from(more - count));
            prop_assert!(inherit(more, total2, units).get() >= a || total2 == u64::MAX);
        }
    }

    #[test]
    fn keys_in_one_pass_equal_keys_one_by_one() {
        let h = [5u32, 9, 1, 300, 7, 7, 2, 11, 40];
        for o in 1..=8 {
            assert_eq!(context_keys(&h)[o - 1], context_key(&h, o));
        }
    }

    #[test]
    fn bulk_learning_gives_the_same_mind() {
        let text = format!("{TEXT} {TEXT} e poi ancora: {TEXT}");
        let mut a = Mind::new();
        let mut b = Mind::new();
        a.read(&text);
        b.learn_bulk(&text);
        // Every arena but the two that bulk learning leaves alone by contract: `see` and the
        // measures of `state` (its history is the same).
        assert_eq!(
            arenas_but(&a, &["see", "state"]),
            arenas_but(&b, &["see", "state"])
        );
        assert_eq!((a.history.clone(), a.sleeps), (b.history.clone(), b.sleeps));
        assert_eq!(b.see, See::new());
        // The control: reading did train SEE (the check of `see` is not empty).
        assert_ne!(a.see, See::new());
        assert_eq!(a.stats().links, a.contexts.link_count());
        // Also in a small table where records give way (branched contexts included).
        let text: String = (0..20_000u64)
            .map(|i| format!("w{} ", (i * 7919) % 2003))
            .collect();
        let mut a = Mind::with_memory(1 << 16);
        let mut b = Mind::with_memory(1 << 16);
        a.read(&text);
        b.learn_bulk(&text);
        assert!(b.evicted() > 0);
        assert_eq!(
            arenas_but(&a, &["see", "state"]),
            arenas_but(&b, &["see", "state"])
        );
    }

    /// The window over words (0.9.12): encoder and decoder agree; bulk learning puts the
    /// same contexts in the table as reading (off, the golden checks of the mixer hold).
    #[test]
    fn the_window_over_words_codes_and_learns_alike() {
        let text = format!("{TEXT} {TEXT}, e poi ancora: {TEXT}");
        let on = |m: &mut Mind| {
            m.set_mixer(true);
            m.set_words(true);
        };
        let mut e = Mind::new();
        on(&mut e);
        let (bytes, _) = e.encode(&text);
        let mut d = Mind::new();
        on(&mut d);
        assert_eq!(d.decode(&bytes).unwrap(), text);
        let mut a = Mind::new();
        let mut b = Mind::new();
        on(&mut a);
        on(&mut b);
        a.read(&text);
        b.learn_bulk(&text);
        assert_eq!(
            arenas_but(&a, &["see", "state", "mixer"]),
            arenas_but(&b, &["see", "state", "mixer"])
        );
        assert_eq!(a.window, b.window);
        // The control: the window adds contexts to the table.
        let mut c = Mind::new();
        c.set_mixer(true);
        c.read(&text);
        assert!(a.contexts.occupied() > c.contexts.occupied());
    }

    /// The concepts in the window (plan P1): encoder and decoder agree, bulk learning and
    /// reading put the same contexts in the table, and words of one concept give one context.
    #[test]
    fn the_concepts_code_and_learn_alike() {
        let text = format!("{TEXT} {TEXT}, e poi ancora: {TEXT}");
        let words: Vec<(String, u16)> = text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 4)
            .map(|w| (w.to_string(), (w.len() % 8) as u16 * 9))
            .collect();
        let map = crate::concepts::Lexicon::new(&words, true);
        let on = |m: &mut Mind| {
            m.set_mixer(true);
            m.set_concepts(map.clone());
        };
        let mut e = Mind::new();
        on(&mut e);
        assert!(e.words());
        let (bytes, _) = e.encode(&text);
        let mut d = Mind::new();
        on(&mut d);
        assert_eq!(d.decode(&bytes).unwrap(), text);
        let mut a = Mind::new();
        let mut b = Mind::new();
        on(&mut a);
        on(&mut b);
        a.read(&text);
        b.learn_bulk(&text);
        assert_eq!(
            arenas_but(&a, &["see", "state", "mixer"]),
            arenas_but(&b, &["see", "state", "mixer"])
        );
        assert_eq!(a.window, b.window);
        // The window holds the concept of the last word, not its id.
        let last = words.last().map(|w| w.0.as_str());
        let tail_word = text
            .split(|c: char| !c.is_alphanumeric())
            .rfind(|w| !w.is_empty())
            .unwrap();
        assert_eq!(Some(tail_word), last);
        assert_eq!(a.window.last.last(), Some(&u32::from(map.get(tail_word))));
        // Two windows whose last words differ only in the third digit of their concept: the
        // contexts at 3 digits differ, the context of 3 words at 2 digits is the same.
        let mut x = Words {
            concepts: true,
            ..Words::default()
        };
        let mut y = x.clone();
        for (u, v) in [(0o11, 0o11), (0o22, 0o22), (0o33, 0o33), (0o144, 0o744)] {
            x.push(u, true);
            y.push(v, true);
        }
        let (kx, ky): (Vec<_>, Vec<_>) = (x.keys().collect(), y.keys().collect());
        assert_eq!(kx.len(), 3);
        assert_ne!(kx[0], ky[0]);
        assert_ne!(kx[1], ky[1]);
        assert_eq!(kx[2], ky[2]);
        // Off, the same mind has fewer contexts.
        let mut c = Mind::new();
        c.set_mixer(true);
        c.read(&text);
        assert!(a.contexts.occupied() > c.contexts.occupied());
    }

    /// A text of 32 words in 8 classes (A2): the next class follows the class before, the
    /// word in its class the word before (fixed rules, some noise); and a lexicon of the true classes or, `scrambled`, with the
    /// first digit of 16 words scrambled.
    fn class_text(words: usize, scrambled: bool) -> (String, crate::concepts::Lexicon) {
        const C: [&str; 8] = ["ba", "ce", "di", "fo", "gu", "la", "me", "ni"];
        const K: [&str; 4] = ["ro", "sa", "te", "vu"];
        let mut x = 5u64;
        let (mut c, mut k) = (0usize, 0usize);
        let mut text = String::new();
        for _ in 0..words {
            x = mix64(x);
            c = (c * 5 + 3 + usize::from(x.is_multiple_of(4))) % 8;
            k = (k + 1 + usize::from((x >> 8).is_multiple_of(4))) % 4;
            text.push_str(C[c]);
            text.push_str(K[k]);
            text.push(' ');
        }
        let lex: Vec<(String, u16)> = (0..32usize)
            .map(|w| {
                let (c, k) = (w / 4, w % 4);
                let a = if scrambled && k < 2 {
                    ((c + 1 + k) % 8) as u16 | ((k + 4) as u16) << 3
                } else {
                    c as u16 | (k as u16) << 3
                };
                (format!("{}{}", C[c], K[k]), a)
            })
            .collect();
        (text, crate::concepts::Lexicon::new(&lex, false))
    }

    /// The exchange of the concepts in the sleep (A2): it moves the scrambled words, the
    /// control does not; with sleeps while coding, encoder and decoder agree.
    #[test]
    fn the_exchange_moves_concepts_in_the_sleep() {
        let (text, lex) = class_text(4 * crate::logos::MIN_POSITIONS, true);
        let keep = 2 * crate::logos::MIN_POSITIONS;
        let on = |m: &mut Mind, c: crate::exchange::Control, lex: &crate::concepts::Lexicon| {
            m.set_mixer(true);
            m.set_concepts(lex.clone());
            m.set_exchange(Some(c), keep);
        };
        let mut a = Mind::new();
        on(&mut a, crate::exchange::Control::Off, &lex);
        a.learn_bulk(&text);
        let s = a.sleep();
        assert!(s.concepts_moved >= 8, "{s:?}");
        assert!(s.exchange_tried >= 1);
        assert_ne!(a.concepts(), &lex);
        // From the true classes, nothing moves, nor do the controls.
        let (_, truth) = class_text(0, false);
        for c in [
            crate::exchange::Control::Off,
            crate::exchange::Control::Shuffled,
            crate::exchange::Control::Random,
        ] {
            let mut m = Mind::new();
            on(&mut m, c, &truth);
            m.learn_bulk(&text);
            assert_eq!(m.sleep().concepts_moved, 0, "{c:?}");
        }
        // Coding with a sleep in the middle: the decoder follows.
        let (one, two) = text.split_at(text.len() / 2);
        let mut e = Mind::new();
        on(&mut e, crate::exchange::Control::Off, &lex);
        let (b1, _) = e.encode(one);
        e.sleep();
        let (b2, _) = e.encode(two);
        let mut d = Mind::new();
        on(&mut d, crate::exchange::Control::Off, &lex);
        assert_eq!(d.decode(&b1).unwrap(), one);
        d.sleep();
        assert_eq!(d.decode(&b2).unwrap(), two);
        assert_eq!(d.concepts(), e.concepts());
        assert_ne!(e.concepts(), &lex);
    }

    /// Logos in the sleep (B2): the sleep searches when the positions are full, as a search
    /// called by hand would; the control accepts nothing; a sleep while coding does not search.
    #[test]
    fn logos_learns_in_the_sleep() {
        let (text, lex) = class_text(3 * crate::logos::MIN_POSITIONS, false);
        let make = |sleep: Option<bool>| {
            let mut m = Mind::new();
            m.set_mixer(true);
            m.set_levels(crate::mixer::Levels::Two);
            m.set_concepts(lex.clone());
            m.set_logos_keep(2 * crate::logos::MIN_POSITIONS);
            m.set_logos_mutate(true);
            m.set_logos_sleep(sleep);
            m.learn_bulk(&text);
            m
        };
        let mut a = make(Some(false));
        let s = a.sleep();
        assert!(s.logos_tried > 0 && s.logos_accepted > 0, "{s:?}");
        let mut b = make(None);
        assert_eq!(b.sleep().logos_tried, 0);
        b.train_logos(false, crate::mixer::LOGOS_SLOTS);
        assert_eq!(a.logos(), b.logos());
        assert_eq!(a.logos_last(), b.logos_last());
        let mut c = make(Some(true));
        let s = c.sleep();
        assert!(s.logos_tried > 0 && s.logos_accepted == 0, "{s:?}");
        // Coding: nothing kept, no search.
        let mut e = Mind::new();
        e.set_mixer(true);
        e.set_levels(crate::mixer::Levels::Two);
        e.set_logos_keep(2 * crate::logos::MIN_POSITIONS);
        e.set_logos_sleep(Some(false));
        e.read(&text[..2000]);
        assert_eq!(e.sleep().logos_tried, 0);
    }

    /// A mixer saved by an older Monade (other inputs) starts again on load; the rest is kept.
    /// Bytes that are not a mixer are still refused.
    #[test]
    fn an_old_mixer_starts_again() {
        let mut m = Mind::new();
        m.set_mixer(true);
        m.read("the cat sat on the mat. the cat sat on the hat. ");
        let arenas: Vec<(String, Vec<u8>)> = m
            .to_arenas()
            .into_iter()
            .map(|(n, b)| (n.to_string(), b))
            .collect();
        let with = |mixer: Vec<u8>| -> Vec<(String, Vec<u8>)> {
            arenas
                .iter()
                .map(|(n, b)| {
                    (
                        n.clone(),
                        if n == "mixer" {
                            mixer.clone()
                        } else {
                            b.clone()
                        },
                    )
                })
                .collect()
        };
        let mut old = Vec::new();
        for x in [3u32, 11, 0] {
            old.extend_from_slice(&x.to_le_bytes());
        }
        old.extend(std::iter::repeat_n(7u8, 4000));
        let back = Mind::from_arenas(&with(old)).unwrap();
        assert!(back.mixer_restarted());
        assert_eq!(back.units.len(), m.units.len());
        assert!(!Mind::from_arenas(&arenas).unwrap().mixer_restarted());
        let mut junk = 99u32.to_le_bytes().to_vec();
        junk.extend([0u8; 64]);
        assert!(Mind::from_arenas(&with(junk)).is_err());
    }

    /// The consolidation of Logos: a program that entered at the end of training, once the
    /// training is replayed, has in its contexts the links of a program there from the start;
    /// nothing else moves, and a second replay adds nothing.
    #[test]
    fn the_consolidation_gives_late_programs_the_training() {
        let (text, lex) = class_text(crate::logos::MIN_POSITIONS, false);
        let p = crate::logos::verify(&crate::logos::words_program(&[0, 1], 2, true, 2)).unwrap();
        let slot = LogosSlot {
            slot: 1,
            program: p,
            gain_q16: 0,
        };
        let make = || {
            let mut m = Mind::new();
            m.set_mixer(true);
            m.set_levels(crate::mixer::Levels::Two);
            m.set_concepts(lex.clone());
            m
        };
        // The links of the contexts of the program, over the text, and all the links.
        let links = |m: &Mind| {
            let mut c = m.consolidation();
            let mut v: Vec<(u64, Vec<u32>)> = Vec::new();
            for unit in units(&text) {
                if let Some(k) = slot.program.run(&c.window.logos_window()) {
                    let mut u: Vec<u32> = m.contexts.all_links(k).iter().map(|l| l.0).collect();
                    u.sort_unstable();
                    v.push((k, u));
                }
                m.push_window(&mut c.window, m.units.get(unit), unit);
            }
            (m.contexts.link_count(), v)
        };
        let mut a = make();
        a.set_logos(vec![slot.clone()]).unwrap();
        a.learn_bulk(&text);
        let mut b = make();
        b.learn_bulk(&text);
        let before = links(&b);
        b.set_logos(vec![slot.clone()]).unwrap();
        assert_eq!(b.logos_born(1), b.units_read());
        let mut c = b.consolidation();
        assert!(!b.consolidate(&mut c, &text));
        assert_eq!(c.at, b.units_read());
        assert!(c.observed > 0);
        assert_ne!(links(&b), before);
        assert_eq!(links(&a), links(&b));
        assert_eq!(a.history, b.history);
        // Replayed again: nothing (the program has seen it all).
        let after = links(&b);
        let mut d = a.consolidation();
        assert!(!a.consolidate(&mut d, &text));
        assert_eq!(d.observed, 0);
        assert_eq!(links(&b), after);
    }

    /// The plane of concepts filled by Logos (B3): programs in its slots, the contexts written
    /// by hand off; encoder and decoder agree, the arena keeps them; the control accepts none.
    #[test]
    fn logos_fills_the_plane_of_concepts() {
        let (text, lex) = class_text(3 * crate::logos::MIN_POSITIONS, false);
        let make = || {
            let mut m = Mind::new();
            m.set_mixer(true);
            m.set_levels(crate::mixer::Levels::Three);
            m.set_concepts(lex.clone());
            m
        };
        let mut a = make();
        a.set_logos_keep(2 * crate::logos::MIN_POSITIONS);
        a.set_concept_logos(true);
        a.learn_bulk(&text);
        let mut c = a.clone();
        a.train_logos(false, crate::mixer::LOGOS_SLOTS);
        let concept: Vec<&LogosSlot> = a.logos().iter().filter(|l| l.slot >= 8).collect();
        assert!(!concept.is_empty(), "{:?}", a.logos_last_concepts());
        assert!(concept.len() <= 8);
        assert!(a.concept_programs());
        c.train_logos(true, crate::mixer::LOGOS_SLOTS);
        assert!(c.logos().is_empty(), "{:?}", c.logos());
        // Coding with the programs: the contexts written by hand are off.
        let programs = a.logos().to_vec();
        let sample = &text[..3000];
        let mut e = make();
        e.set_logos(programs.clone()).unwrap();
        let w = {
            let mut m = make();
            m.read(sample);
            m.window.clone()
        };
        assert!(!w.concept_keys().is_empty());
        let chain = e.chain_mixed(&[], &w);
        let plane = |o: i8| o as usize >= crate::mixer::SLOTS_MAX && o >= 0;
        assert!(chain
            .iter()
            .all(|&(o, k)| !plane(o) || e.logos_keys(&w).contains(&(o, k))));
        let (bytes, _) = e.encode(sample);
        let mut d = make();
        d.set_logos(programs.clone()).unwrap();
        assert_eq!(d.decode(&bytes).unwrap(), sample);
        let back = Mind::from_arenas(
            &e.to_arenas()
                .into_iter()
                .map(|(n, b)| (n.to_string(), b))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(back.logos(), &programs[..]);
        // A slot of the plane of words beyond 3, or of concepts beyond 15, is refused.
        let mut bad = programs[0].clone();
        bad.slot = 16;
        assert!(make().set_logos(vec![bad]).is_err());
    }

    /// The cost of a change measured (Logos, `set_logos_warm`): the last 2 · keep positions
    /// stay; the search still finds programs (here the warm contexts of words leave nothing to
    /// the plane of concepts on this small language), the control none, and a second
    /// search on the same positions changes nothing (the programs kept read the positions
    /// before, warm). With the weights kept, encoder and decoder still agree.
    #[test]
    fn the_cost_of_a_change_is_measured() {
        let (text, lex) = class_text(3 * crate::logos::MIN_POSITIONS, false);
        let k = crate::logos::MIN_POSITIONS;
        let make = || {
            let mut m = Mind::new();
            m.set_mixer(true);
            m.set_levels(crate::mixer::Levels::Three);
            m.set_concepts(lex.clone());
            m.set_logos_keep(k);
            m.set_concept_logos(true);
            m.set_logos_warm(true);
            m.set_logos_weights(true);
            m
        };
        let mut a = make();
        a.learn_bulk(&text);
        let n = a.logos_buffer.len();
        assert!(n >= 2 * k && n <= 2 * k + k / 8, "{n}");
        let mut c = a.clone();
        a.train_logos(false, crate::mixer::LOGOS_SLOTS);
        assert!(a.logos().iter().any(|l| l.slot < 8), "{:?}", a.logos_last());
        let first = a.logos().to_vec();
        a.train_logos(false, crate::mixer::LOGOS_SLOTS);
        let same = |x: &[LogosSlot]| -> Vec<(u8, crate::logos::Verified)> {
            x.iter().map(|l| (l.slot, l.program.clone())).collect()
        };
        assert_eq!(same(a.logos()), same(&first));
        c.train_logos(true, crate::mixer::LOGOS_SLOTS);
        assert!(c.logos().is_empty(), "{:?}", c.logos());
        let sample = &text[..3000];
        let mut e = make();
        e.set_logos(first.clone()).unwrap();
        let (bytes, _) = e.encode(sample);
        let mut d = make();
        d.set_logos(first).unwrap();
        assert_eq!(d.decode(&bytes).unwrap(), sample);
    }

    /// The concepts of the groups (plan P1, round 6): encoder and decoder agree, bulk learning
    /// and reading put the same contexts in the table, and the window gives a group.
    #[test]
    fn the_groups_code_and_learn_alike() {
        let text = format!("{TEXT} {TEXT}, e poi ancora: {TEXT}");
        let words: Vec<&str> = text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();
        let mut units: Vec<&str> = words.clone();
        units.sort_unstable();
        units.dedup();
        let space = crate::space::Space::genesis();
        let sigs: Vec<crate::word::Block> = units
            .iter()
            .map(|u| crate::signature::index(&space, u))
            .collect();
        let members: Vec<u32> = (0..units.len() as u32).collect();
        let windows: Vec<Vec<&str>> = words.windows(GROUP_WORDS).map(|w| w.to_vec()).collect();
        let on = |m: &mut Mind| {
            m.set_mixer(true);
            m.organize_concepts(&sigs, &units, &members, true);
            assert!(m.organize_groups(&windows) > 0);
        };
        let mut e = Mind::new();
        on(&mut e);
        let (bytes, _) = e.encode(&text);
        let mut d = Mind::new();
        on(&mut d);
        assert_eq!(d.decode(&bytes).unwrap(), text);
        let mut a = Mind::new();
        let mut b = Mind::new();
        on(&mut a);
        on(&mut b);
        a.read(&text);
        b.learn_bulk(&text);
        assert_eq!(
            arenas_but(&a, &["see", "state", "mixer"]),
            arenas_but(&b, &["see", "state", "mixer"])
        );
        assert_eq!(a.window, b.window);
        assert!(a.window.group.is_some());
        // Reorganized from itself: few groups move.
        let moved = a.organize_groups(&windows);
        assert!(moved * 4 <= windows.len(), "{moved} of {}", windows.len());
    }

    /// Three levels (0.9.13): the plane of concepts codes and learns alike in reading and in
    /// bulk, round-trips, is saved; the language is the majority of the first digits.
    #[test]
    fn three_levels_code_and_learn_alike() {
        use crate::mixer::Levels;
        let text = format!("{TEXT} {TEXT}, e poi ancora: {TEXT}");
        let words: Vec<&str> = text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();
        let mut units: Vec<&str> = words.clone();
        units.sort_unstable();
        units.dedup();
        let space = crate::space::Space::genesis();
        let sigs: Vec<crate::word::Block> = units
            .iter()
            .map(|u| crate::signature::index(&space, u))
            .collect();
        let members: Vec<u32> = (0..units.len() as u32).collect();
        let windows: Vec<Vec<&str>> = words.windows(GROUP_WORDS).map(|w| w.to_vec()).collect();
        let on = |m: &mut Mind| {
            m.set_mixer(true);
            m.set_levels(Levels::Three);
            m.organize_concepts(&sigs, &units, &members, true);
            assert!(m.organize_groups(&windows) > 0);
        };
        let mut e = Mind::new();
        on(&mut e);
        let (bytes, _) = e.encode(&text);
        mixer_code_is_complete(&e);
        let mut d = Mind::new();
        on(&mut d);
        assert_eq!(d.decode(&bytes).unwrap(), text);
        let mut a = Mind::new();
        let mut b = Mind::new();
        on(&mut a);
        on(&mut b);
        a.read(&text);
        b.learn_bulk(&text);
        assert_eq!(
            arenas_but(&a, &["see", "state", "mixer"]),
            arenas_but(&b, &["see", "state", "mixer"])
        );
        assert_eq!(a.window, b.window);
        let keys = a.window.concept_keys();
        assert!(keys.len() >= 4, "{keys:?}");
        assert!(keys
            .iter()
            .all(|&(o, _)| (o as usize) >= crate::mixer::SLOTS_MAX
                && (o as usize) < crate::mixer::SLOTS3));
        let saved: Vec<(String, Vec<u8>)> = e
            .to_arenas()
            .into_iter()
            .map(|(n, b)| (n.to_string(), b))
            .collect();
        assert_eq!(Mind::from_arenas(&saved).unwrap().levels(), Levels::Three);
        // The language: the most frequent first digit, ties to the most recent word.
        let mut w = Words {
            concepts: true,
            ..Words::default()
        };
        assert_eq!(w.language(), 8);
        for a in [0o13, 0o23, 0o33, 0o5] {
            w.push(a, true);
        }
        assert_eq!(w.language(), 3);
        w.push(0o15, true);
        assert_eq!(w.language(), 3);
        w.push(0o25, true);
        assert_eq!(w.language(), 5);
    }

    /// The arenas of a mind, without those named.
    fn arenas_but(m: &Mind, skip: &[&str]) -> Vec<(&'static str, Vec<u8>)> {
        m.to_arenas()
            .into_iter()
            .filter(|(n, _)| !skip.contains(n))
            .collect()
    }

    #[test]
    fn a_small_table_forgets_the_weakest() {
        let mut m = Mind::with_memory(1 << 16);
        let text: String = (0..30_000u64)
            .map(|i| format!("w{} ", (i * 7919) % 3001))
            .collect();
        m.learn_bulk(&text);
        assert!(m.evicted() > 0);
        assert!(m.memory_bytes() < (1 << 16) + (1 << 22));
        // Still a working mind.
        let mut c = m.clone();
        let r = c.read(&text[..2000]);
        assert!(r.units > 0);
    }

    proptest! {
        #[test]
        fn any_text_round_trips(s in "\\PC{0,120}") {
            let mut a = Mind::new();
            let (bytes, _) = a.encode(&s);
            prop_assert_eq!(Mind::new().decode(&bytes).unwrap(), s);
        }
    }

    /// The events of one coding, for the exact sum below.
    struct Events(Vec<(u64, u64)>);

    impl Sink for Events {
        fn wants_low(&self) -> bool {
            false
        }
        fn event(&mut self, _: u64, freq: u64, total: u64) {
            self.0.push((freq, total));
        }
    }

    /// A whole number in base 2^32, lowest limb first (for exact sums of probabilities).
    fn big_mul(a: &mut Vec<u64>, k: u64) {
        let mut carry = 0;
        for x in a.iter_mut() {
            let v = *x * k + carry;
            *x = v & 0xffff_ffff;
            carry = v >> 32;
        }
        while carry > 0 {
            a.push(carry & 0xffff_ffff);
            carry >>= 32;
        }
    }

    fn big_add(a: &mut Vec<u64>, b: &[u64]) {
        let mut carry = 0;
        for i in 0..a.len().max(b.len()) {
            if i == a.len() {
                a.push(0);
            }
            let v = a[i] + b.get(i).copied().unwrap_or(0) + carry;
            a[i] = v & 0xffff_ffff;
            carry = v >> 32;
        }
        if carry > 0 {
            a.push(carry);
        }
    }

    /// The probability of every way out (a new unit, every known unit) after the history, as
    /// numerators over 4096^depth: they must sum exactly to 1 (a valid code), each above 0.
    fn mixer_code_is_complete(m: &Mind) {
        let chain = m.chain(&m.history);
        let trie = Trie::build(&m.counts);
        let mut all = Vec::new();
        for known in core::iter::once(None).chain((0..m.units.len() as u32).map(Some)) {
            let mut ev = Events(Vec::new());
            let io = &mut Io::Put(&mut ev);
            let got = m
                .mixer
                .code(&trie, &m.contexts, &chain, known, io, &mut Vec::new());
            assert_eq!(got, known);
            assert!(ev.0.iter().all(|&(f, t)| f > 0 && f < t && t == 4096));
            all.push(ev.0);
        }
        let depth = all.iter().map(Vec::len).max().unwrap_or(0);
        let mut sum = vec![0u64];
        for ev in &all {
            let mut p = vec![1u64];
            ev.iter().for_each(|&(f, _)| big_mul(&mut p, f));
            (ev.len()..depth).for_each(|_| big_mul(&mut p, 4096));
            big_add(&mut sum, &p);
        }
        let mut one = vec![1u64];
        (0..depth).for_each(|_| big_mul(&mut one, 4096));
        while sum.last() == Some(&0) && sum.len() > 1 {
            sum.pop();
        }
        assert_eq!(sum, one);
    }

    /// The golden of the mixer of one level (0.9.13, before the levels): the code and the
    /// learned arena of a fixed text, with and without the window over words, stay the same
    /// to the byte.
    #[test]
    fn the_mixer_of_one_level_is_unchanged() {
        let text = format!("{TEXT} {TEXT} Ahi, è dura! 42 × 7 = 294.\n{TEXT}");
        let mut got = Vec::new();
        for words in [false, true] {
            let mut a = Mind::new();
            a.set_mixer(true);
            a.set_words(words);
            let (bytes, _) = a.encode(&text);
            let mut arena = Vec::new();
            a.write_arena("mixer", &mut arena).unwrap();
            got.push(blake3::hash(&bytes).to_hex()[..16].to_string());
            got.push(blake3::hash(&arena).to_hex()[..16].to_string());
        }
        assert_eq!(
            got,
            [
                "97dceb9b4af5421e",
                "35a27c4e28bc7952",
                "a829da05a7c26e87",
                "63435be18f5096cc"
            ]
        );
    }

    /// Two levels (0.9.13): the code is valid and round-trips, the decoder learns exactly as
    /// the encoder, the mind is saved and read on exactly, and a mind of one level does not
    /// read as one of two (control).
    #[test]
    fn the_mixer_of_two_levels_round_trips_and_is_saved() {
        use crate::mixer::Levels;
        let text = format!("{TEXT} {TEXT} Ahi, è dura! 42 × 7 = 294.\n{TEXT}");
        let two = || {
            let mut m = Mind::new();
            m.set_mixer(true);
            m.set_words(true);
            m.set_levels(Levels::Two);
            m
        };
        let mut a = two();
        let (bytes, r) = a.encode(&text);
        mixer_code_is_complete(&a);
        let mut b = two();
        assert_eq!(b.decode(&bytes).unwrap(), text);
        let (sa, sb) = (a.to_arenas(), b.to_arenas());
        assert!(sa[..5] == sb[..5] && sa[6..] == sb[6..]);
        assert_eq!(r, two().read(&text));
        let saved: Vec<(String, Vec<u8>)> = a
            .to_arenas()
            .into_iter()
            .map(|(n, b)| (n.to_string(), b))
            .collect();
        let c = Mind::from_arenas(&saved).unwrap();
        assert_eq!(c.levels(), Levels::Two);
        assert_eq!(c.mixer, a.mixer);
        // A mind of one level decodes something else.
        let mut e = Mind::new();
        e.set_mixer(true);
        e.set_words(true);
        assert_ne!(e.decode(&bytes).ok(), Some(text));
    }

    /// Logos (0.9.13): the program of the last `k` words computes exactly the key of the
    /// context of the last `k` words of the window (`k` = 2, 3, 4).
    #[test]
    fn a_logos_program_equals_the_context_of_words() {
        let mut w = Words::default();
        let mut m = Mind::new();
        for (i, u) in ["il", " ", "cane", " ", "dorme", " ", "sempre", ","]
            .iter()
            .enumerate()
        {
            m.push_window(&mut w, Some(i as u32 * 7 + 1), u);
        }
        let keys: Vec<(i8, u64)> = w.keys().collect();
        assert_eq!(keys.len(), 3);
        for k in 2..=4u8 {
            let positions: Vec<u8> = (0..k).collect();
            let p = crate::logos::verify(&crate::logos::words_program(
                &positions,
                0,
                true,
                u32::from(k),
            ))
            .unwrap();
            assert_eq!(
                p.run(&w.logos_window()),
                Some(keys[usize::from(k) - 2].1),
                "{k}"
            );
        }
        m.set_words(true);
        assert_eq!(m.window.logos_window().len, 0);
    }

    /// Logos with two levels: programs in the slots of the plane of words code validly,
    /// round-trip, and are saved and read back with the mind; a mind without the arena
    /// `logos` (older) still reads.
    #[test]
    fn logos_programs_round_trip_and_are_saved() {
        use crate::logos::{verify, words_program};
        use crate::mixer::Levels;
        let text = format!("{TEXT} {TEXT} Ahi, è dura! 42 × 7 = 294.\n{TEXT}");
        let programs: Vec<LogosSlot> = [(0u8, vec![0u8, 2]), (3, vec![1])]
            .into_iter()
            .map(|(slot, pos)| LogosSlot {
                slot,
                program: verify(&words_program(&pos, 0, true, 50 + u32::from(slot))).unwrap(),
                gain_q16: -3,
            })
            .collect();
        let make = || {
            let mut m = Mind::new();
            m.set_mixer(true);
            m.set_words(true);
            m.set_levels(Levels::Two);
            m.set_logos(programs.clone()).unwrap();
            m
        };
        let mut a = make();
        let (bytes, r) = a.encode(&text);
        mixer_code_is_complete(&a);
        assert_eq!(make().decode(&bytes).unwrap(), text);
        // The programs take part: without them the code differs.
        let mut plain = make();
        plain.set_logos(Vec::new()).unwrap();
        assert_ne!(plain.read(&text), r);
        let saved: Vec<(String, Vec<u8>)> = a
            .to_arenas()
            .into_iter()
            .map(|(n, b)| (n.to_string(), b))
            .collect();
        let b = Mind::from_arenas(&saved).unwrap();
        assert_eq!(b.logos(), a.logos());
        let older: Vec<(String, Vec<u8>)> = saved
            .iter()
            .filter(|(n, _)| n != "logos")
            .cloned()
            .collect();
        assert!(Mind::from_arenas(&older).unwrap().logos().is_empty());
        let mut bad = make();
        assert!(bad
            .set_logos(vec![LogosSlot {
                slot: 4,
                ..programs[0].clone()
            }])
            .is_err());
    }

    #[test]
    fn the_mixer_codes_validly_and_round_trips() {
        let text = format!("{TEXT} {TEXT} Ahi, è dura! 42 × 7 = 294.\n{TEXT}");
        let mut a = Mind::new();
        a.set_mixer(true);
        let (bytes, r) = a.encode(&text);
        mixer_code_is_complete(&a);
        let mut b = Mind::new();
        b.set_mixer(true);
        assert_eq!(b.decode(&bytes).unwrap(), text);
        // The decoder learned exactly as the encoder (the state arena also holds the measures).
        let (sa, sb) = (a.to_arenas(), b.to_arenas());
        assert!(sa[..5] == sb[..5] && sa[6..] == sb[6..]);
        // The real size matches the measured code length; the mixer beats the vote here.
        let measured = r.cost_q16 >> 16;
        let real = (bytes.len() as u64 - 16) * 8;
        assert!(
            real <= measured + measured / 50 + 64,
            "{real} vs {measured}"
        );
        let mut c = Mind::new();
        c.set_mixer(true);
        assert_eq!(r, c.read(&text));
        assert!(r.cost_q16 < Mind::new().read(&text).cost_q16);
        // A mind coded with the vote does not decode as a mixer (control).
        let (plain, _) = Mind::new().encode(&text);
        let mut d = Mind::new();
        d.set_mixer(true);
        assert_ne!(d.decode(&plain).ok(), Some(text));
    }

    #[test]
    fn the_mixer_is_saved_and_reads_on_exactly() {
        let mut a = Mind::new();
        a.set_mixer(true);
        a.read(TEXT);
        let saved: Vec<(String, Vec<u8>)> = a
            .to_arenas()
            .into_iter()
            .map(|(n, v)| (n.to_string(), v))
            .collect();
        let mut back = Mind::from_arenas(&saved).unwrap();
        back.set_mixer(true);
        assert_eq!(back.to_arenas(), a.to_arenas());
        assert_eq!(a.clone().read(TEXT), back.read(TEXT));
        // Frozen measure and prediction use the mixer and learn nothing.
        let before = a.to_arenas();
        let f = a.measure_frozen(TEXT);
        assert_eq!(a.to_arenas(), before);
        assert!(f.cost_q16 > 0 && f.novel == 0);
        let p = a.predict("Nel mezzo del ");
        assert!(!p.is_empty() && p.windows(2).all(|w| w[0].permille >= w[1].permille));
        assert!(p.iter().map(|c| c.permille).sum::<u32>() <= 1000);
        // Bulk learning keeps the same table with the mixer on; its trie follows the dictionary.
        let mut bulk = a.clone();
        bulk.learn_bulk(TEXT);
        a.read(TEXT);
        assert!(a.to_arenas()[..5] == bulk.to_arenas()[..5]);
        mixer_code_is_complete(&bulk);
    }

    proptest! {
        #[test]
        fn any_text_round_trips_with_the_mixer(s in "\\PC{0,120}", t in "[a-c ]{0,80}") {
            let text = format!("{t}{s}{t}");
            let mut a = Mind::new();
            a.set_mixer(true);
            let (bytes, _) = a.encode(&text);
            let mut b = Mind::new();
            b.set_mixer(true);
            prop_assert_eq!(b.decode(&bytes).unwrap(), text);
            mixer_code_is_complete(&a);
        }
    }

    #[test]
    fn nearest_context_when_on() {
        let mut a = Mind::new();
        let mut b = Mind::new();
        a.set_near(20);
        b.set_near(20);
        let text =
            "il gatto nero e il cane nero e il gatto bianco e il cane bianco e il topo nero ";
        let ra = a.read(&text.repeat(3));
        let rb = b.read(&text.repeat(3));
        assert_eq!(ra, rb);
        assert_eq!(a.to_arenas(), b.to_arenas());
        assert!(a.predict("e il topo bianco e il ").len() <= SLOTS);
    }

    #[test]
    fn corrupt_arenas_are_refused() {
        let m = Mind::new();
        let mut saved: Vec<(String, Vec<u8>)> = m
            .to_arenas()
            .into_iter()
            .map(|(n, v)| (n.to_string(), v))
            .collect();
        saved[1].1 = vec![1, 2, 3];
        assert!(Mind::from_arenas(&saved).is_err());
        assert!(Mind::from_arenas(&[]).is_err());
    }

    proptest! {
        #[test]
        fn units_round_trip(s in "\\PC{0,64}") {
            prop_assert_eq!(units(&s).concat(), s);
        }

        #[test]
        fn reading_never_panics(s in "\\PC{0,200}") {
            let mut m = Mind::new();
            let r = m.read(&s);
            prop_assert_eq!(r.chars, s.chars().count() as u64);
            m.sleep();
            m.read(&s);
        }
    }
}
