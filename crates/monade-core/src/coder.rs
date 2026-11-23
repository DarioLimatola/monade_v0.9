//! The coder: a range coder that turns the mind's predictions into real bits,
//! and a Fenwick tree for cumulative counts. Integers only.
//!
//! The mind measures its surprise as a code length; the coder proves the measure:
//! the encoder writes the bytes, a second mind that knows nothing decodes them,
//! and the text must come back bit for bit. The coder is the 64-bit carry-less range
//! coder of D. Subbotin: every event is an interval `[low, low + freq)` of `total`,
//! with `total` at most 2⁴⁸.
//!
//! # Example
//!
//! ```
//! use monade_core::coder::{Decoder, Encoder};
//! let mut e = Encoder::new();
//! e.encode(3, 1, 10);
//! e.encode(0, 7, 8);
//! let bytes = e.finish();
//! let mut d = Decoder::new(&bytes);
//! assert_eq!(d.target(10), 3);
//! d.consume(3, 1, 10);
//! assert!(d.target(8) < 7);
//! ```

const TOP: u64 = 1 << 56;
const BOT: u64 = 1 << 48;

/// The largest total of one event.
pub const MAX_TOTAL: u64 = BOT;

/// The encoder.
#[derive(Clone, Debug)]
pub struct Encoder {
    low: u64,
    range: u64,
    out: Vec<u8>,
}

impl Default for Encoder {
    fn default() -> Self {
        Encoder::new()
    }
}

impl Encoder {
    /// A new encoder.
    pub fn new() -> Encoder {
        Encoder {
            low: 0,
            range: u64::MAX,
            out: Vec::new(),
        }
    }

    /// Encodes the interval `[low, low + freq)` of `total` (`0 < freq`, `low + freq ≤ total ≤ 2⁴⁸`).
    pub fn encode(&mut self, low: u64, freq: u64, total: u64) {
        debug_assert!(freq > 0 && low + freq <= total && total <= MAX_TOTAL);
        let r = self.range / total;
        self.low = self.low.wrapping_add(r * low);
        self.range = r * freq;
        loop {
            if (self.low ^ self.low.wrapping_add(self.range)) >= TOP {
                if self.range >= BOT {
                    break;
                }
                self.range = self.low.wrapping_neg() & (BOT - 1);
            }
            self.out.push((self.low >> 56) as u8);
            self.low <<= 8;
            self.range <<= 8;
        }
    }

    /// Bytes written so far (without the final flush).
    pub fn len(&self) -> usize {
        self.out.len()
    }

    /// Whether nothing was written yet.
    pub fn is_empty(&self) -> bool {
        self.out.is_empty()
    }

    /// The bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..8 {
            self.out.push((self.low >> 56) as u8);
            self.low <<= 8;
        }
        self.out
    }
}

/// The decoder.
#[derive(Clone, Debug)]
pub struct Decoder<'a> {
    low: u64,
    range: u64,
    code: u64,
    input: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    /// A decoder of `input`.
    pub fn new(input: &'a [u8]) -> Decoder<'a> {
        let mut d = Decoder {
            low: 0,
            range: u64::MAX,
            code: 0,
            input,
            pos: 0,
        };
        for _ in 0..8 {
            d.code = (d.code << 8) | u64::from(d.next());
        }
        d
    }

    fn next(&mut self) -> u8 {
        let b = self.input.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    /// The position of the next event inside `[0, total)`.
    pub fn target(&self, total: u64) -> u64 {
        let r = self.range / total;
        (self.code.wrapping_sub(self.low) / r).min(total - 1)
    }

    /// Consumes the interval found for the last target.
    pub fn consume(&mut self, low: u64, freq: u64, total: u64) {
        let r = self.range / total;
        self.low = self.low.wrapping_add(r * low);
        self.range = r * freq;
        loop {
            if (self.low ^ self.low.wrapping_add(self.range)) >= TOP {
                if self.range >= BOT {
                    break;
                }
                self.range = self.low.wrapping_neg() & (BOT - 1);
            }
            self.code = (self.code << 8) | u64::from(self.next());
            self.low <<= 8;
            self.range <<= 8;
        }
    }
}

/// A Fenwick tree of counts: prefix sums and search in `O(log n)`, growing by appends.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fenwick {
    tree: Vec<u64>,
}

impl Fenwick {
    /// An empty tree.
    pub fn new() -> Fenwick {
        Fenwick::default()
    }

    /// Number of counts.
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    /// Whether there are no counts.
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Appends a count.
    pub fn push(&mut self, count: u64) {
        let n = self.tree.len() + 1;
        let lowbit = n & n.wrapping_neg();
        let below = self.prefix(n - 1) - self.prefix(n - lowbit);
        self.tree.push(count + below);
    }

    /// Adds `delta` to count `i`.
    pub fn add(&mut self, i: usize, delta: u64) {
        let mut n = i + 1;
        while n <= self.tree.len() {
            self.tree[n - 1] += delta;
            n += n & n.wrapping_neg();
        }
    }

    /// The sum of counts `0 … i-1`.
    pub fn prefix(&self, i: usize) -> u64 {
        let mut n = i.min(self.tree.len());
        let mut s = 0;
        while n > 0 {
            s += self.tree[n - 1];
            n &= n - 1;
        }
        s
    }

    /// The smallest `i` with `prefix(i + 1) > target` (`len()` if none).
    pub fn find(&self, target: u64) -> usize {
        let mut pos = 0usize;
        let mut rest = target;
        let mut step = self.tree.len().checked_next_power_of_two().unwrap_or(0);
        if step > self.tree.len() {
            step /= 2;
        }
        while step > 0 {
            let next = pos + step;
            if next <= self.tree.len() && self.tree[next - 1] <= rest {
                pos = next;
                rest -= self.tree[next - 1];
            }
            step /= 2;
        }
        pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn round_trip(events in proptest::collection::vec((1u64..1000, 0u64..1000, 1u64..1000), 0..400)) {
            // (total, low, freq) made valid.
            let ev: Vec<(u64, u64, u64)> = events
                .into_iter()
                .map(|(t, l, f)| { let total = t + 1; let low = l % total; let freq = 1 + f % (total - low); (low, freq, total) })
                .collect();
            let mut e = Encoder::new();
            for &(l, f, t) in &ev { e.encode(l, f, t); }
            let bytes = e.finish();
            let mut d = Decoder::new(&bytes);
            for &(l, f, t) in &ev {
                let x = d.target(t);
                prop_assert!(x >= l && x < l + f, "{x} not in [{l}, {})", l + f);
                d.consume(l, f, t);
            }
        }

        #[test]
        fn fenwick_equals_sums(counts in proptest::collection::vec(0u64..50, 0..300), add in 0usize..300) {
            let mut f = Fenwick::new();
            for &c in &counts { f.push(c); }
            let mut c = counts.clone();
            if !c.is_empty() { let i = add % c.len(); c[i] += 7; f.add(i, 7); }
            for i in 0..=c.len() {
                prop_assert_eq!(f.prefix(i), c[..i].iter().sum::<u64>());
            }
            let total: u64 = c.iter().sum();
            for t in 0..total.min(200) {
                let i = f.find(t);
                prop_assert!(c[..=i].iter().sum::<u64>() > t && c[..i].iter().sum::<u64>() <= t);
            }
        }
    }

    proptest! {
        /// Totals up to the limit, 2⁴⁸: the smallest and the largest intervals, at both ends,
        /// round trip.
        #[test]
        fn totals_up_to_the_limit(events in proptest::collection::vec((0u64..=MAX_TOTAL, 0u64..=MAX_TOTAL, 0u8..4), 1..300)) {
            let ev: Vec<(u64, u64, u64)> = events
                .into_iter()
                .map(|(t, x, kind)| {
                    let total = (MAX_TOTAL - t % 1024).max(1);
                    let (low, freq) = match kind {
                        0 => (0, 1),
                        1 => (total - 1, 1),
                        2 => (0, total),
                        _ => (x % total, 1),
                    };
                    (low, freq, total)
                })
                .collect();
            let mut e = Encoder::new();
            for &(l, f, t) in &ev { e.encode(l, f, t); }
            let bytes = e.finish();
            let mut d = Decoder::new(&bytes);
            for &(l, f, t) in &ev {
                let x = d.target(t);
                prop_assert!(x >= l && x < l + f, "{x} not in [{l}, {})", l + f);
                d.consume(l, f, t);
            }
        }
    }

    #[test]
    fn large_totals_and_size() {
        let mut e = Encoder::new();
        // 10 000 events of probability 1/2: about 10 000 bits.
        for i in 0..10_000u64 {
            e.encode((i % 2) << 40, 1 << 40, 1 << 41);
        }
        let n = e.finish().len();
        assert!((1250..=1262).contains(&n), "{n}");
    }
}
