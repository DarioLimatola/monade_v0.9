//! The dictionary of units, compact (0.9.11, memory plan phase 1): every unit's bytes one after
//! the other in one arena, the end of each as a `u32`, and an open-addressing index of `u32`
//! handles (the unit's id) compared in the arena. About 2 × its length + 10 bytes per unit,
//! instead of two copies of a `String` and a map entry (about 2 × its length + 110).
//!
//! Ids are given in order (0, 1, 2 …) and never change: the id of a unit is its fixed 32-bit
//! handle.

use crate::mix::mix64;

/// The empty slot of the index.
const EMPTY: u32 = u32::MAX;

/// The dictionary: unit ↔ id.
///
/// ```
/// use monade_core::dict::Dict;
/// let mut d = Dict::new();
/// assert_eq!(d.push("casa"), 0);
/// assert_eq!(d.push("mare"), 1);
/// assert_eq!(d.get("mare"), Some(1));
/// assert_eq!(d.get("sole"), None);
/// assert_eq!(d.unit(0), "casa");
/// assert_eq!(d.len(), 2);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dict {
    bytes: Vec<u8>,
    ends: Vec<u32>,
    slots: Vec<u32>,
}

impl Default for Dict {
    fn default() -> Self {
        Dict::new()
    }
}

fn hash(unit: &str) -> u64 {
    let mut h = 0x6469_6374_0000_0001u64 ^ unit.len() as u64;
    for chunk in unit.as_bytes().chunks(8) {
        let mut w = [0u8; 8];
        w[..chunk.len()].copy_from_slice(chunk);
        h = mix64(h ^ u64::from_le_bytes(w));
    }
    h
}

impl Dict {
    /// An empty dictionary.
    pub fn new() -> Dict {
        Dict {
            bytes: Vec::new(),
            ends: Vec::new(),
            slots: vec![EMPTY; 16],
        }
    }

    /// Units known.
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether no unit is known.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// The unit of `id` (empty for an unknown id: [`Dict::try_unit`] tells them apart).
    pub fn unit(&self, id: u32) -> &str {
        self.try_unit(id).unwrap_or_default()
    }

    /// The unit of `id`, if known.
    pub fn try_unit(&self, id: u32) -> Option<&str> {
        let i = id as usize;
        let end = *self.ends.get(i)? as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        // The arena holds only whole units pushed as `&str`: always valid UTF-8.
        core::str::from_utf8(&self.bytes[start..end]).ok()
    }

    fn find(&self, unit: &str) -> (usize, Option<u32>) {
        let mask = self.slots.len() - 1;
        let mut s = hash(unit) as usize & mask;
        loop {
            match self.slots[s] {
                EMPTY => return (s, None),
                id if self.try_unit(id) == Some(unit) => return (s, Some(id)),
                _ => s = (s + 1) & mask,
            }
        }
    }

    /// The id of a unit, if known.
    pub fn get(&self, unit: &str) -> Option<u32> {
        self.find(unit).1
    }

    /// The id of a unit, added if new (ids in order).
    pub fn push(&mut self, unit: &str) -> u32 {
        let (s, found) = self.find(unit);
        if let Some(id) = found {
            return id;
        }
        let id = self.ends.len() as u32;
        self.bytes.extend_from_slice(unit.as_bytes());
        self.ends.push(self.bytes.len() as u32);
        self.slots[s] = id;
        if self.ends.len() * 4 > self.slots.len() * 3 {
            self.grow();
        }
        id
    }

    fn grow(&mut self) {
        self.slots = vec![EMPTY; self.slots.len() * 2];
        let mask = self.slots.len() - 1;
        for id in 0..self.ends.len() as u32 {
            let mut s = hash(self.unit(id)) as usize & mask;
            while self.slots[s] != EMPTY {
                s = (s + 1) & mask;
            }
            self.slots[s] = id;
        }
    }

    /// The units in id order.
    pub fn iter(&self) -> impl Iterator<Item = &str> + '_ {
        (0..self.ends.len() as u32).map(|id| self.unit(id))
    }

    /// Bytes held (arena, ends, index).
    pub fn bytes(&self) -> u64 {
        (self.bytes.capacity() + 4 * self.ends.capacity() + 4 * self.slots.len()) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::HashMap;

    proptest! {
        /// The dictionary against the obvious one (a vector and a map).
        #[test]
        fn dict_matches_the_oracle(units in proptest::collection::vec("[a-zàè]{1,8}", 0..400)) {
            let mut d = Dict::new();
            let mut v: Vec<String> = Vec::new();
            let mut m: HashMap<String, u32> = HashMap::new();
            for u in &units {
                let want = *m.entry(u.clone()).or_insert_with(|| {
                    v.push(u.clone());
                    v.len() as u32 - 1
                });
                prop_assert_eq!(d.push(u), want);
            }
            prop_assert_eq!(d.len(), v.len());
            for (i, u) in v.iter().enumerate() {
                prop_assert_eq!(d.get(u), Some(i as u32));
                prop_assert_eq!(d.unit(i as u32), u.as_str());
            }
            prop_assert_eq!(d.get("zzzzzzzzz"), None);
            prop_assert!(d.iter().eq(v.iter().map(String::as_str)));
        }
    }

    #[test]
    fn empty_and_unknown() {
        let d = Dict::new();
        assert!(d.is_empty());
        assert_eq!(d.try_unit(0), None);
        assert_eq!(d.unit(7), "");
        assert_eq!(d.get(""), None);
    }

    #[test]
    fn small_per_unit() {
        let mut d = Dict::new();
        for i in 0..65_536u32 {
            d.push(&format!("u{i:05}"));
        }
        // 6 bytes of text per unit: at most 2 × 6 + 24 bytes each, all counted.
        assert!(d.bytes() <= 65_536 * 36, "{}", d.bytes());
    }
}
