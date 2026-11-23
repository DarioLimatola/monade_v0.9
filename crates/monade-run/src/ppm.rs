//! The Skeptic's baseline: a plain PPM over the same units and the same contexts as
//! the mind, without its structure — counts instead of scores, no limit of 8 links,
//! no penalty, no sleep, no scars. If the mind does not beat it, scores and sleep
//! add nothing (council 21).

use monade_core::mind::{context_key, units, Spelling, MAX_ORDER};
use monade_core::mix::{cost_q16, fixed_map, FixedMap};

/// The baseline model.
pub struct Ppm {
    index: FixedMap<String, u32>,
    counts: Vec<u64>,
    total: u64,
    contexts: FixedMap<u64, Vec<(u32, u32)>>,
    spelling: Spelling,
    history: Vec<u32>,
}

impl Default for Ppm {
    fn default() -> Self {
        Ppm::new()
    }
}

impl Ppm {
    /// A new, empty model.
    pub fn new() -> Ppm {
        Ppm {
            index: fixed_map(),
            counts: Vec::new(),
            total: 0,
            contexts: fixed_map(),
            spelling: Spelling::new(),
            history: Vec::new(),
        }
    }

    /// Reads a text (prequential); returns the code length in Q16 bits.
    pub fn read(&mut self, text: &str) -> u64 {
        let mut cost = 0;
        for u in units(text) {
            cost += self.step(u);
        }
        cost
    }

    fn step(&mut self, unit: &str) -> u64 {
        let id = self.index.get(unit).copied();
        let top = self.history.len().min(MAX_ORDER);
        let keys: Vec<u64> = (1..=top)
            .rev()
            .map(|o| context_key(&self.history, o))
            .collect();
        let mut cost = 0;
        let mut excluded: Vec<u32> = Vec::new();
        let mut found = false;
        for key in &keys {
            let Some(ctx) = self.contexts.get(key) else {
                continue;
            };
            let (mut t, mut d, mut c) = (0u64, 0u64, None);
            for &(lid, n) in ctx {
                if excluded.binary_search(&lid).is_ok() {
                    continue;
                }
                t += u64::from(n);
                d += 1;
                if Some(lid) == id {
                    c = Some(u64::from(n));
                }
            }
            if d == 0 {
                continue;
            }
            if let Some(c) = c {
                cost += cost_q16(c, t + d);
                found = true;
                break;
            }
            cost += cost_q16(d, t + d);
            for &(lid, _) in ctx {
                if excluded.binary_search(&lid).is_err() {
                    excluded.push(lid);
                }
            }
            excluded.sort_unstable();
            excluded.dedup();
        }
        if !found {
            let ex: u64 = excluded.iter().map(|&e| self.counts[e as usize]).sum();
            let t = self.total - ex;
            let d = self.counts.len() as u64 - excluded.len() as u64;
            match id {
                Some(i) => cost += cost_q16(self.counts[i as usize], t + d),
                None => {
                    if d > 0 {
                        cost += cost_q16(d, t + d);
                    }
                    cost += self.spelling.spell_cost(unit);
                }
            }
        }
        let id = id.unwrap_or_else(|| {
            let i = self.counts.len() as u32;
            self.counts.push(0);
            self.index.insert(unit.to_string(), i);
            i
        });
        self.counts[id as usize] += 1;
        self.total += 1;
        for key in keys {
            let ctx = self.contexts.entry(key).or_default();
            match ctx.binary_search_by_key(&id, |&(lid, _)| lid) {
                Ok(k) => ctx[k].1 = ctx[k].1.saturating_add(1),
                Err(k) => ctx.insert(k, (id, 1)),
            }
        }
        self.history.push(id);
        if self.history.len() > MAX_ORDER {
            self.history.remove(0);
        }
        cost
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_is_cheaper() {
        let mut p = Ppm::new();
        let t = "la donzelletta vien dalla campagna in sul calar del sole ";
        let a = p.read(t);
        let b = p.read(t);
        assert!(b * 4 < a);
    }
}
