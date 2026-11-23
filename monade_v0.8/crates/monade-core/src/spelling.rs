//! The spelling of units never seen (an order-1 byte model with escapes) and the sinks
//! that receive the coding events of a reading (measure only, or measure and encode).

use crate::coder::{Decoder, Encoder};
use crate::mind::MAX_UNIT;
use crate::mix::cost_q16;

/// Symbols of the byte model: 256 bytes and the end of a unit.
pub(crate) const SYMS: usize = 257;
/// The end of a unit, in the byte model.
pub(crate) const END: usize = 256;

/// Receives the coding events of a reading: the interval `[low, low + freq)` of `total`.
pub(crate) trait Sink {
    /// Whether `low` is needed (the encoder needs it; the measure does not).
    fn wants_low(&self) -> bool;
    /// One event.
    fn event(&mut self, low: u64, freq: u64, total: u64);
}

/// Only measures: the sum of the code lengths.
pub(crate) struct Measure(pub(crate) u64);

impl Sink for Measure {
    fn wants_low(&self) -> bool {
        false
    }
    fn event(&mut self, _: u64, freq: u64, total: u64) {
        self.0 += cost_q16(freq, total);
    }
}

/// Measures and encodes.
pub(crate) struct Writing(pub(crate) u64, pub(crate) Encoder);

impl Sink for Writing {
    fn wants_low(&self) -> bool {
        true
    }
    fn event(&mut self, low: u64, freq: u64, total: u64) {
        self.0 += cost_q16(freq, total);
        self.1.encode(low, freq, total);
    }
}

/// The byte model that spells units never seen: order 1 over bytes, escape to order 0, then uniform.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spelling {
    pub(crate) c1: Vec<[u32; SYMS]>,
    t1: Vec<u64>,
    d1: Vec<u64>,
    pub(crate) c0: [u32; SYMS],
    t0: u64,
    d0: u64,
}

impl Default for Spelling {
    fn default() -> Self {
        Spelling::new()
    }
}

impl Spelling {
    /// A new byte model.
    pub fn new() -> Spelling {
        Spelling {
            c1: vec![[0; SYMS]; SYMS],
            t1: vec![0; SYMS],
            d1: vec![0; SYMS],
            c0: [0; SYMS],
            t0: 0,
            d0: 0,
        }
    }

    pub(crate) fn recount(&mut self) {
        for p in 0..SYMS {
            self.t1[p] = self.c1[p].iter().map(|&c| u64::from(c)).sum();
            self.d1[p] = self.c1[p].iter().filter(|&&c| c > 0).count() as u64;
        }
        self.t0 = self.c0.iter().map(|&c| u64::from(c)).sum();
        self.d0 = self.c0.iter().filter(|&&c| c > 0).count() as u64;
    }

    fn update(&mut self, prev: usize, sym: usize) {
        if self.c1[prev][sym] == u32::MAX || self.c0[sym] == u32::MAX {
            return;
        }
        if self.c1[prev][sym] == 0 {
            self.d1[prev] += 1;
        }
        if self.c0[sym] == 0 {
            self.d0 += 1;
        }
        self.c1[prev][sym] += 1;
        self.t1[prev] += 1;
        self.c0[sym] += 1;
        self.t0 += 1;
    }

    /// The code length (Q16) of spelling a unit, without learning (a frozen model).
    pub fn spell_frozen(&self, unit: &str) -> u64 {
        let mut cost = 0;
        let mut prev = END;
        for sym in unit.bytes().map(usize::from).chain(core::iter::once(END)) {
            let c = u64::from(self.c1[prev][sym]);
            let (t, d) = (self.t1[prev], self.d1[prev]);
            if c > 0 {
                cost += cost_q16(c, t + d);
            } else {
                if d > 0 {
                    cost += cost_q16(d, t + d);
                }
                let c0 = u64::from(self.c0[sym]);
                if c0 > 0 {
                    cost += cost_q16(c0, self.t0 + self.d0);
                } else {
                    if self.d0 > 0 {
                        cost += cost_q16(self.d0, self.t0 + self.d0);
                    }
                    cost += cost_q16(1, SYMS as u64);
                }
            }
            prev = sym;
        }
        cost
    }

    /// Spells a unit and learns it; returns the code length (Q16).
    pub fn spell_cost(&mut self, unit: &str) -> u64 {
        let mut m = Measure(0);
        self.spell(unit, &mut m);
        m.0
    }

    pub(crate) fn spell(&mut self, unit: &str, sink: &mut dyn Sink) {
        let wants = sink.wants_low();
        let mut prev = END;
        for sym in unit.bytes().map(usize::from).chain(core::iter::once(END)) {
            let c = u64::from(self.c1[prev][sym]);
            let (t, d) = (self.t1[prev], self.d1[prev]);
            if c > 0 {
                let low = if wants {
                    self.c1[prev][..sym].iter().map(|&x| u64::from(x)).sum()
                } else {
                    0
                };
                sink.event(low, c, t + d);
            } else {
                if d > 0 {
                    sink.event(t, d, t + d);
                }
                let c0 = u64::from(self.c0[sym]);
                if c0 > 0 {
                    let low = if wants {
                        self.c0[..sym].iter().map(|&x| u64::from(x)).sum()
                    } else {
                        0
                    };
                    sink.event(low, c0, self.t0 + self.d0);
                } else {
                    if self.d0 > 0 {
                        sink.event(self.t0, self.d0, self.t0 + self.d0);
                    }
                    sink.event(sym as u64, 1, SYMS as u64);
                }
            }
            self.update(prev, sym);
            prev = sym;
        }
    }

    /// The symbol at `target` among the counts of `row`, with its low and count.
    fn find(row: &[u32; SYMS], target: u64) -> (usize, u64, u64) {
        let mut low = 0u64;
        for (s, &c) in row.iter().enumerate() {
            let c = u64::from(c);
            if target < low + c {
                return (s, low, c);
            }
            low += c;
        }
        (END, low, 0)
    }

    pub(crate) fn unspell(&mut self, dec: &mut Decoder<'_>) -> Vec<u8> {
        let mut out = Vec::new();
        let mut prev = END;
        loop {
            let (t, d) = (self.t1[prev], self.d1[prev]);
            let mut sym = None;
            if d > 0 {
                let x = dec.target(t + d);
                if x < t {
                    let (s, low, c) = Spelling::find(&self.c1[prev], x);
                    dec.consume(low, c, t + d);
                    sym = Some(s);
                } else {
                    dec.consume(t, d, t + d);
                }
            }
            let sym = match sym {
                Some(s) => s,
                None => {
                    let (t0, d0) = (self.t0, self.d0);
                    let mut s0 = None;
                    if d0 > 0 {
                        let x = dec.target(t0 + d0);
                        if x < t0 {
                            let (s, low, c) = Spelling::find(&self.c0, x);
                            dec.consume(low, c, t0 + d0);
                            s0 = Some(s);
                        } else {
                            dec.consume(t0, d0, t0 + d0);
                        }
                    }
                    s0.unwrap_or_else(|| {
                        let s = dec.target(SYMS as u64);
                        dec.consume(s, 1, SYMS as u64);
                        s as usize
                    })
                }
            };
            self.update(prev, sym);
            if sym == END || out.len() > 4 * MAX_UNIT {
                return out;
            }
            out.push(sym as u8);
            prev = sym;
        }
    }
}
