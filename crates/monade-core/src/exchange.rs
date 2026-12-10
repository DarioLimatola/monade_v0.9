//! Concepts moved by the error (A2, 2026-12-09): the exchange algorithm (Kneser and Ney
//! 1993; Martin, Liermann and Ney 1998) on the semantic octal addresses of the words, in the
//! sleep, one octal level at a time.
//!
//! The data is a stream of words (ids; the last words read). On its first half (A) the counts
//! are integers: `N(c, c')` of the classes (at level `l` the first `l + 1` digits, and one class
//! for the words without a concept) of every two words in a row, with both sides (the class before a word and the
//! class after it). The log-likelihood of the class bigrams is
//! `Σ N(c, c') log N(c, c') − Σ N(c·) log N(c·) − Σ N(·c) log N(·c)` (Q16, integers).
//!
//! A pass at level `l` visits the frequent words (at least [`MIN_COUNT`] times in A; the rare
//! words inherit by their ending) in a fixed order (the pressure of the mixer on their concept,
//! then frequency, then id), at most [`BUDGET`] of them, and moves a word to the sister digit
//! at level `l` (the same digits above, the same below) that raises the log-likelihood most, if
//! the rise is more than [`MOVE_Q16`] (threshold and hysteresis), at most [`MAX_MOVES`] words.
//!
//! Every level is one candidate of [`crate::learnable::learn`]: its gains are the bits a
//! prequential class-bigram code (classes of that level) saves on the stream with the new
//! addresses (the second half,
//! B, confirms), its length 3 bits per word moved. The best accepted level is applied: one
//! level per sleep, and the held-out half stops the exchange when it stops paying.
//!
//! The controls ([`Control`]), which must be refused: the pass made on the first half with the
//! words shuffled (targets permuted), and words moved to random sister digits.
//!
//! # Example
//!
//! ```
//! use monade_core::concepts::NONE;
//! use monade_core::exchange::{Control, Exchange};
//! // A stream too short: no candidate.
//! let stream = vec![0u32, 1, 0, 1];
//! let addr = vec![0u16, 1];
//! let x = Exchange::new(&stream, &addr, &[true, true], &[u32::MAX; 2], &[], Control::Off, 1);
//! assert!(x.moves().is_empty());
//! assert_ne!(addr[0], NONE);
//! ```

use crate::concepts::NONE;
use crate::mix::{cost_q16, fixed_map, log2_q16, mix64};

/// Occurrences in the first half for a word to move.
pub const MIN_COUNT: u32 = 8;
/// The rise of the log-likelihood (Q16) a move needs: 3 bits (the digit) and 1 of hysteresis.
pub const MOVE_Q16: i64 = 4 << 16;
/// Words visited by one pass.
pub const BUDGET: usize = 4096;
/// Words moved by one pass at most: the contexts the table learned with the old address of a
/// word go stale when it moves, so the concepts change a little at every sleep.
pub const MAX_MOVES: usize = 64;
/// Classes: 512 concepts and the words without one.
const C: usize = 513;
/// Levels of the addresses.
const LEVELS: u32 = crate::concepts::DEPTH;

/// `n log2 n` (Q16).
fn g(n: u32) -> i64 {
    if n < 2 {
        0
    } else {
        i64::from(n) * log2_q16(u64::from(n)) as i64
    }
}

/// The class of an address at `depth` digits (the words without a concept: the last class).
fn class(a: u16, depth: u32) -> usize {
    if a == NONE {
        C - 1
    } else {
        usize::from(crate::concepts::prefix(a, depth))
    }
}

/// The classes at `depth` digits, with the class of the words without a concept.
fn classes(depth: u32) -> u64 {
    (1u64 << (3 * depth)) + 1
}

/// One candidate: the words moved by a pass at one level (the rare words that follow their
/// donor included) and how many of them paid their digit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Moves {
    /// The level (0 the most general digit).
    pub level: u32,
    /// (word id, new address).
    pub moves: Vec<(u32, u16)>,
    /// The words moved by the pass (the others followed a donor).
    pub paid: u64,
}

/// The controls of the exchange.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Control {
    /// The exchange itself.
    #[default]
    Off,
    /// The pass learns on the first half with its words shuffled (the targets permuted).
    Shuffled,
    /// The words the pass moves (at least 16) go to random sister digits.
    Random,
}

/// The exchange on a stream of words: a [`crate::learnable::Learnable`].
pub struct Exchange<'a> {
    stream: &'a [u32],
    addr: &'a [u16],
    /// The words that may move, in the order they are visited.
    order: Vec<u32>,
    /// The donor of each rare word (`u32::MAX`: none).
    donor: &'a [u32],
    control: Control,
    seed: u64,
    /// The first half, as the pass learns it (shuffled for [`Control::Shuffled`]).
    train: Vec<u32>,
    /// The cost of every position with the addresses as they are (Q16), at 1, 2, 3 digits.
    base_cost: Vec<Vec<i64>>,
    chosen: Option<Moves>,
}

/// The counts of the first half.
struct Counts {
    n: Vec<u32>,
    left: Vec<u32>,
    right: Vec<u32>,
}

impl<'a> Exchange<'a> {
    /// The exchange on `stream` (word ids; `u32::MAX` a word not in the dictionary) with the
    /// addresses `addr` (by id), the words that may move `movable` (by id: with their own
    /// address), the donor of each rare word (by id), the pressure of the mixer (by id; empty:
    /// none). `seed`: the controls' (the sleep).
    pub fn new(
        stream: &'a [u32],
        addr: &'a [u16],
        movable: &[bool],
        donor: &'a [u32],
        pressure: &[i32],
        control: Control,
        seed: u64,
    ) -> Exchange<'a> {
        let half = stream.len() / 2;
        let mut count = fixed_map::<u32, u32>();
        for &w in &stream[..half] {
            *count.entry(w).or_insert(0) += 1;
        }
        let mut order: Vec<(i64, u32, u32)> = count
            .iter()
            .filter(|(&w, &n)| {
                n >= MIN_COUNT
                    && movable.get(w as usize).copied().unwrap_or(false)
                    && addr.get(w as usize).is_some_and(|&a| a != NONE)
            })
            .map(|(&w, &n)| {
                let p = pressure.get(w as usize).map_or(0, |p| i64::from(*p).abs());
                (p, n, w)
            })
            .collect();
        order.sort_by_key(|&(p, n, w)| (core::cmp::Reverse(p), core::cmp::Reverse(n), w));
        order.truncate(BUDGET);
        let mut train = stream[..half].to_vec();
        if control == Control::Shuffled {
            for i in (1..train.len()).rev() {
                let j = (mix64(seed ^ 0x5bd1 ^ i as u64) % (i as u64 + 1)) as usize;
                train.swap(i, j);
            }
        }
        let mut x = Exchange {
            stream,
            addr,
            order: order.into_iter().map(|o| o.2).collect(),
            donor,
            control,
            seed,
            train,
            base_cost: Vec::new(),
            chosen: None,
        };
        x.base_cost = (1..=LEVELS).map(|d| x.costs(&fixed_map(), d)).collect();
        x
    }

    fn addr_of(&self, w: u32, over: &crate::mix::FixedMap<u32, u16>) -> u16 {
        if let Some(&a) = over.get(&w) {
            return a;
        }
        self.addr.get(w as usize).copied().unwrap_or(NONE)
    }

    /// The counts of the first half with the addresses `addr` (by id, overridden by `over`),
    /// classes at `depth` digits.
    fn counts(&self, over: &crate::mix::FixedMap<u32, u16>, depth: u32) -> Counts {
        let half = self.train.len();
        let mut c = Counts {
            n: vec![0; C * C],
            left: vec![0; C],
            right: vec![0; C],
        };
        for i in 1..half {
            let a = class(self.addr_of(self.train[i - 1], over), depth);
            let b = class(self.addr_of(self.train[i], over), depth);
            c.n[a * C + b] += 1;
            c.left[a] += 1;
            c.right[b] += 1;
        }
        c
    }

    /// One pass at `level` from the addresses as they are: the words moved.
    fn pass(&self, level: u32) -> Vec<(u32, u16)> {
        let half = self.train.len();
        let depth = level + 1;
        let mut over = fixed_map::<u32, u16>();
        let mut c = self.counts(&over, depth);
        // The neighbours of the movable words in the first half.
        let mut next = fixed_map::<u32, Vec<u32>>();
        let mut prev = fixed_map::<u32, Vec<u32>>();
        let visit: std::collections::BTreeSet<u32> = self.order.iter().copied().collect();
        for i in 1..half {
            let (a, b) = (self.train[i - 1], self.train[i]);
            if visit.contains(&a) {
                next.entry(a).or_default().push(b);
            }
            if visit.contains(&b) {
                prev.entry(b).or_default().push(a);
            }
        }
        let shift = 3 * level;
        let mut moved = Vec::new();
        for &w in &self.order {
            let a0 = self.addr_of(w, &over);
            let from = class(a0, depth);
            let digit = (a0 >> shift) & 7;
            let empty = Vec::new();
            let nx = next.get(&w).unwrap_or(&empty);
            let pv = prev.get(&w).unwrap_or(&empty);
            let mut best = (MOVE_Q16, digit);
            for d in (0..8u16).filter(|&d| d != digit) {
                let a1 = (a0 & !(7 << shift)) | (d << shift);
                let delta = self.delta(&c, &over, depth, w, (from, class(a1, depth)), nx, pv);
                if delta > best.0 {
                    best = (delta, d);
                }
            }
            if best.1 != digit {
                let a1 = (a0 & !(7 << shift)) | (best.1 << shift);
                self.shift(&mut c, &over, depth, w, (from, class(a1, depth)), nx, pv);
                over.insert(w, a1);
                moved.push((w, a1));
                if moved.len() == MAX_MOVES {
                    break;
                }
            }
        }
        moved
    }

    /// The changes of the counts if `w` moves from class `a` to `b`: (cell, change) of the
    /// bigrams, of the left and the right sides.
    fn changes(
        &self,
        over: &crate::mix::FixedMap<u32, u16>,
        depth: u32,
        w: u32,
        (a, b): (usize, usize),
        nx: &[u32],
        pv: &[u32],
    ) -> (Vec<(usize, i64)>, i64, i64) {
        let mut cells = fixed_map::<usize, i64>();
        let (mut l, mut r) = (0i64, 0i64);
        for &v in nx {
            l += 1;
            if v == w {
                *cells.entry(a * C + a).or_insert(0) -= 1;
                *cells.entry(b * C + b).or_insert(0) += 1;
            } else {
                let c = class(self.addr_of(v, over), depth);
                *cells.entry(a * C + c).or_insert(0) -= 1;
                *cells.entry(b * C + c).or_insert(0) += 1;
            }
        }
        for &v in pv {
            r += 1;
            if v != w {
                let c = class(self.addr_of(v, over), depth);
                *cells.entry(c * C + a).or_insert(0) -= 1;
                *cells.entry(c * C + b).or_insert(0) += 1;
            }
        }
        let mut v: Vec<(usize, i64)> = cells.into_iter().filter(|c| c.1 != 0).collect();
        v.sort_unstable();
        (v, l, r)
    }

    /// The rise of the log-likelihood (Q16) if `w` moves from class `a` to `b`.
    #[allow(clippy::too_many_arguments)]
    fn delta(
        &self,
        c: &Counts,
        over: &crate::mix::FixedMap<u32, u16>,
        depth: u32,
        w: u32,
        (a, b): (usize, usize),
        nx: &[u32],
        pv: &[u32],
    ) -> i64 {
        let (cells, l, r) = self.changes(over, depth, w, (a, b), nx, pv);
        let gd = |n: u32, d: i64| g((i64::from(n) + d).max(0) as u32) - g(n);
        let mut s: i64 = cells.iter().map(|&(k, d)| gd(c.n[k], d)).sum();
        s -= gd(c.left[a], -l) + gd(c.left[b], l);
        s -= gd(c.right[a], -r) + gd(c.right[b], r);
        s
    }

    /// Moves `w` in the counts.
    #[allow(clippy::too_many_arguments)]
    fn shift(
        &self,
        c: &mut Counts,
        over: &crate::mix::FixedMap<u32, u16>,
        depth: u32,
        w: u32,
        (a, b): (usize, usize),
        nx: &[u32],
        pv: &[u32],
    ) {
        let (cells, l, r) = self.changes(over, depth, w, (a, b), nx, pv);
        let add = |n: &mut u32, d: i64| *n = (i64::from(*n) + d).max(0) as u32;
        for (k, d) in cells {
            add(&mut c.n[k], d);
        }
        add(&mut c.left[a], -l);
        add(&mut c.left[b], l);
        add(&mut c.right[a], -r);
        add(&mut c.right[b], r);
    }

    /// The moves of a pass, the control's random digits, the rare words that follow.
    fn candidate(&self, level: u32) -> Moves {
        let mut moves = self.pass(level);
        if self.control == Control::Random {
            let shift = 3 * level;
            let n = moves.len().max(16).min(self.order.len());
            moves = self.order[..n]
                .iter()
                .enumerate()
                .map(|(k, &w)| {
                    let a0 = self.addr[w as usize];
                    let digit = (a0 >> shift) & 7;
                    let r = mix64(self.seed ^ u64::from(level) << 40 ^ k as u64) % 7;
                    let d = (digit + 1 + r as u16) % 8;
                    (w, (a0 & !(7 << shift)) | (d << shift))
                })
                .collect();
        }
        let paid = moves.len() as u64;
        let to: crate::mix::FixedMap<u32, u16> = moves.iter().copied().collect();
        if !to.is_empty() {
            for (w, &d) in self.donor.iter().enumerate() {
                if let Some(&a) = to.get(&d) {
                    moves.push((w as u32, a));
                }
            }
        }
        Moves { level, moves, paid }
    }

    /// The cost (Q16) of every position of the stream (from the second word) under a
    /// prequential code of class bigrams: Witten-Bell over the class before, backing off to
    /// the frequency of the classes, then the word in its class (Krichevsky-Trofimov over the
    /// words of the class in the stream).
    fn costs(&self, over: &crate::mix::FixedMap<u32, u16>, depth: u32) -> Vec<i64> {
        let n = self.stream.len();
        let mut out = Vec::with_capacity(n.saturating_sub(1));
        if n < 2 {
            return out;
        }
        let cls: Vec<usize> = self
            .stream
            .iter()
            .map(|&w| class(self.addr_of(w, over), depth))
            .collect();
        // The words of every class.
        let mut words = vec![0u64; C];
        let mut seen = fixed_map::<u32, ()>();
        for (i, &w) in self.stream.iter().enumerate() {
            if seen.insert(w, ()).is_none() {
                words[cls[i]] += 1;
            }
        }
        let mut big = vec![0u32; C * C];
        let mut t = vec![0u64; C];
        let mut d = vec![0u64; C];
        let mut uni = vec![0u64; C];
        let mut nw = fixed_map::<u32, u64>();
        for i in 1..n {
            let (a, b) = (cls[i - 1], cls[i]);
            let pu = ((uni[b] + 1) << 32) / ((i - 1) as u64 + classes(depth));
            let k = a * C + b;
            let pc = if t[a] == 0 {
                pu
            } else {
                ((u64::from(big[k]) << 32) + d[a] * pu) / (t[a] + d[a])
            };
            let w = self.stream[i];
            let cw = nw.get(&w).copied().unwrap_or(0);
            let pw = ((2 * cw + 1) << 32) / (2 * uni[b] + words[b].max(1));
            out.push((cost_q16(pc, 1 << 32) + cost_q16(pw, 1 << 32)) as i64);
            big[k] += 1;
            d[a] += u64::from(big[k] == 1);
            t[a] += 1;
            uni[b] += 1;
            *nw.entry(w).or_insert(0) += 1;
        }
        out
    }

    /// The moves applied by the last [`crate::learnable::learn`] (empty: none accepted).
    pub fn moves(&self) -> &[(u32, u16)] {
        self.chosen.as_ref().map_or(&[], |m| &m.moves)
    }

    /// The candidate applied, if any.
    pub fn chosen(&self) -> Option<&Moves> {
        self.chosen.as_ref()
    }
}

impl crate::learnable::Learnable for Exchange<'_> {
    type Candidate = Moves;

    fn propose(&self) -> Vec<Moves> {
        if self.stream.len() < 2 * crate::logos::MIN_POSITIONS {
            return Vec::new();
        }
        (0..LEVELS)
            .map(|l| self.candidate(l))
            .filter(|m| !m.moves.is_empty())
            .collect()
    }

    fn cost_bits(&self, m: &Moves) -> u64 {
        3 * m.paid
    }

    fn gains(&self, m: &Moves) -> Vec<i64> {
        let over: crate::mix::FixedMap<u32, u16> = m.moves.iter().copied().collect();
        let c = self.costs(&over, m.level + 1);
        self.base_cost[m.level as usize]
            .iter()
            .zip(c)
            .map(|(a, b)| a - b)
            .collect()
    }

    fn apply(&mut self, accepted: Vec<(Moves, i64)>) {
        self.chosen = accepted.into_iter().next().map(|a| a.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learnable::learn;

    /// A language of 32 words in 8 true classes of 4; the next class is decided by the class
    /// before, the word in its class at random or, `ordered`, by the word before (fixed rules,
    /// with some noise). The addresses
    /// start from the true classes, the first digit of the first `bad` words of every class
    /// scrambled (their second digit moved to 4 … 7, so no two words share an address).
    fn language(n: usize, bad: u32, shuffled: bool, ordered: bool) -> (Vec<u32>, Vec<u16>) {
        let mut x = 99u64;
        let mut stream = Vec::with_capacity(n);
        let (mut c, mut k) = (0u32, 0u32);
        for _ in 0..n {
            x = mix64(x);
            c = (c * 5 + 3 + u32::from(x.is_multiple_of(4))) % 8;
            k = if ordered {
                (k + 1 + u32::from((x >> 8).is_multiple_of(4))) % 4
            } else {
                ((x >> 8) % 4) as u32
            };
            stream.push(c * 4 + k);
        }
        if shuffled {
            for i in (1..stream.len()).rev() {
                let j = (mix64(0x5eed ^ i as u64) % (i as u64 + 1)) as usize;
                stream.swap(i, j);
            }
        }
        let addr: Vec<u16> = (0..32u32)
            .map(|w| {
                let (true_class, idx) = ((w / 4) as u16, (w % 4) as u16);
                if w % 4 < bad {
                    ((true_class + 1 + idx) % 8) | ((idx + 4) << 3)
                } else {
                    true_class | idx << 3
                }
            })
            .collect();
        (stream, addr)
    }

    fn run(stream: &[u32], addr: &[u16], control: Control) -> (Option<Moves>, usize) {
        let movable = vec![true; addr.len()];
        let donor = vec![u32::MAX; addr.len()];
        let mut x = Exchange::new(stream, addr, &movable, &donor, &[], control, 7);
        let k = learn(&mut x);
        (x.chosen().cloned(), k)
    }

    /// The exchange puts the scrambled words back at level 0 and is accepted; on the stream
    /// shuffled (no rule) nothing is.
    #[test]
    fn the_exchange_finds_the_classes_and_the_controls_do_not() {
        let n = 4 * crate::logos::MIN_POSITIONS;
        let (stream, addr) = language(n, 2, false, false);
        let (m, k) = run(&stream, &addr, Control::Off);
        let m = m.expect("accepted");
        assert!(k >= 1);
        assert_eq!(m.level, 0);
        // The partition at the first digit is purer (labels are free: the majority of true
        // classes in every class).
        let purity = |a: &[u16]| {
            let mut n = [[0usize; 8]; 8];
            for (w, &x) in a.iter().enumerate() {
                n[usize::from(x & 7)][w / 4] += 1;
            }
            n.iter()
                .map(|r| r.iter().max().copied().unwrap_or(0))
                .sum::<usize>()
        };
        let mut after = addr.clone();
        for &(w, a) in &m.moves {
            after[w as usize] = a;
        }
        assert!(
            purity(&after) >= purity(&addr) + 8,
            "{} {}",
            purity(&addr),
            purity(&after)
        );
        assert!(m.paid >= 12, "{}", m.paid);
        // Deterministic.
        assert_eq!(run(&stream, &addr, Control::Off).0, Some(m));
        // No rule to find.
        let (shuffled, addr) = language(n, 2, true, false);
        assert_eq!(run(&shuffled, &addr, Control::Off).0, None);
    }

    /// With the true classes nothing is accepted, nor are the controls.
    #[test]
    fn true_classes_stay() {
        let (stream, addr) = language(4 * crate::logos::MIN_POSITIONS, 0, false, true);
        assert_eq!(run(&stream, &addr, Control::Off).0, None);
        assert_eq!(run(&stream, &addr, Control::Random).0, None);
        // The control: the pass learns on the targets permuted.
        assert_eq!(run(&stream, &addr, Control::Shuffled).0, None);
    }

    /// The counts kept by a pass equal the counts made again from the new addresses.
    #[test]
    fn a_move_keeps_the_counts_exact() {
        let (stream, addr) = language(4000, 2, false, false);
        let movable = vec![true; addr.len()];
        let donor = vec![u32::MAX; addr.len()];
        let x = Exchange::new(&stream, &addr, &movable, &donor, &[], Control::Off, 7);
        let moves = x.pass(0);
        assert!(!moves.is_empty());
        let over: crate::mix::FixedMap<u32, u16> = moves.iter().copied().collect();
        let fresh = x.counts(&over, 1);
        // Replay the moves on the counts.
        let mut c = x.counts(&fixed_map(), 1);
        let mut o = fixed_map::<u32, u16>();
        let half = stream.len() / 2;
        for &(w, a1) in &moves {
            let nx: Vec<u32> = (1..half)
                .filter(|&i| stream[i - 1] == w)
                .map(|i| stream[i])
                .collect();
            let pv: Vec<u32> = (1..half)
                .filter(|&i| stream[i] == w)
                .map(|i| stream[i - 1])
                .collect();
            let from = class(x.addr_of(w, &o), 1);
            x.shift(&mut c, &o, 1, w, (from, class(a1, 1)), &nx, &pv);
            o.insert(w, a1);
        }
        assert_eq!(c.n, fresh.n);
        assert_eq!(c.left, fresh.left);
        assert_eq!(c.right, fresh.right);
    }

    /// Words without rules (Zipf-like, independent) and random addresses: neither the exchange
    /// nor its controls are accepted.
    #[test]
    fn words_without_rules_move_nothing() {
        let n = 4 * crate::logos::MIN_POSITIONS;
        let mut x = 3u64;
        let stream: Vec<u32> = (0..n)
            .map(|_| {
                x = mix64(x);
                let r = (x >> 40) % 4000 + 1;
                (4000 / r) as u32
            })
            .collect();
        let addr: Vec<u16> = (0..4001u32)
            .map(|w| (mix64(u64::from(w)) % 512) as u16)
            .collect();
        for c in [Control::Off, Control::Shuffled, Control::Random] {
            assert_eq!(run(&stream, &addr, c).0, None, "{c:?}");
        }
    }
}
