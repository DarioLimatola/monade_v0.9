//! Secondary escape estimation (SEE, 0.9.7): the escape of a context is learned, not fixed.
//!
//! Method C gives an escape the weight `d` (distinct units) against the total `t` of the
//! counts. SEE keeps, for each class of contexts — order, distinct units (0–7+), total in
//! powers of two (8 classes) — how often contexts of that class actually escaped, and
//! weighs the escape by that frequency: `escape = t · e / (n − e)`, so that
//! `escape / (t + escape) = e / n`. Integers only; encoder and decoder update it alike.
//!
//! ```
//! use monade_core::see::See;
//! let mut s = See::new();
//! let first = s.escape(3, 2, 10);
//! for _ in 0..100 {
//!     s.update(3, 2, 10, false); // contexts of this class never escape
//! }
//! assert!(s.escape(3, 2, 10) < first);
//! ```

/// Orders 0 (nearest context) to 8.
const ORDERS: usize = 9;
/// Cells: order × distinct class × total class.
pub const CELLS: usize = ORDERS * 8 * 8;
/// A cell is halved when its trials pass this (adaptation).
const LIMIT: u32 = 1 << 10;
/// The weight of the starting estimate, in trials.
const PRIOR: u32 = 16;

/// The learned escape frequencies: (escapes, trials) per class, doubled (each event adds 2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct See {
    cells: Vec<(u32, u32)>,
}

impl Default for See {
    fn default() -> Self {
        See::new()
    }
}

fn class(order: i8, d: u64, t: u64) -> usize {
    let o = order.clamp(0, 8) as usize;
    let dc = d.min(8) as usize - 1;
    let tc = (64 - t.max(1).leading_zeros() as usize).min(8) - 1;
    (o * 8 + dc) * 8 + tc
}

impl See {
    /// Every class starts at the escape of method C for its smallest member (`d / (t + d)`),
    /// as if seen a few times only, so experience soon decides.
    pub fn new() -> See {
        let cells = (0..CELLS)
            .map(|i| {
                let d = (i / 8 % 8 + 1) as u32;
                let t = 1u32 << (i % 8);
                let n = t + d;
                let scale = n.div_ceil(PRIOR);
                let e = (d / scale).max(1);
                (e, (n / scale).max(e + 1))
            })
            .collect();
        See { cells }
    }

    /// The escape weight for a context of `order` with `d > 0` distinct units and total `t > 0`.
    pub fn escape(&self, order: i8, d: u64, t: u64) -> u64 {
        let (e, n) = self.cells[class(order, d, t)];
        (t * u64::from(e) / u64::from((n - e).max(1))).clamp(1, 1 << 40)
    }

    /// One visit of a context of that class: it escaped or not.
    pub fn update(&mut self, order: i8, d: u64, t: u64, escaped: bool) {
        let c = &mut self.cells[class(order, d, t)];
        c.1 += 2;
        if escaped {
            c.0 += 2;
        }
        if c.1 > LIMIT {
            c.0 = c.0.div_ceil(2).max(1);
            c.1 = c.1.div_ceil(2).max(c.0 + 1);
        }
    }

    /// The cells, for saving (escapes, trials).
    pub fn cells(&self) -> &[(u32, u32)] {
        &self.cells
    }

    /// Rebuilt from saved cells; `None` if their number or values are not valid.
    pub fn from_cells(cells: Vec<(u32, u32)>) -> Option<See> {
        (cells.len() == CELLS && cells.iter().all(|&(e, n)| e >= 1 && n > e))
            .then_some(See { cells })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_cover_the_cells() {
        assert_eq!(class(0, 1, 1), 0);
        assert_eq!(class(8, 100, u64::MAX), CELLS - 1);
        assert_eq!(class(-1, 1, 1), 0);
    }

    #[test]
    fn learns_both_ways_and_stays_valid() {
        let mut s = See::new();
        // Start: method C for the class (d = 3, t = 8): 8 · 3 / 8.
        assert_eq!(s.escape(2, 3, 8), 3);
        for _ in 0..5000 {
            s.update(2, 3, 12, true);
        }
        assert!(s.escape(2, 3, 12) > 100);
        for _ in 0..5000 {
            s.update(2, 3, 12, false);
        }
        assert!(s.escape(2, 3, 12) <= 1);
        assert!(See::from_cells(s.cells().to_vec()).is_some());
        assert!(See::from_cells(vec![(0, 2); CELLS]).is_none());
    }
}
