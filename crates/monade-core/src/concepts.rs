//! Concepts ordered by meaning: the semantic octal address of the words (plan P1, 0.9.12).
//!
//! The words are split into 8 groups by the Hamming distance of their signatures
//! ([`crate::signature`]), each group again into 8, for [`DEPTH`] levels: every word gets one
//! octal digit per level, the first the most general. The same rule as the rest of the Monade
//! (always 1 : 8): 8 concepts, 64, 512. Words near in meaning share a longer prefix.
//!
//! - **Split** ([`split8`]): 8 centres chosen far apart (the most frequent member first, then
//!   each time the member farthest from the centres already chosen), then [`ROUNDS`] rounds:
//!   every member goes to its nearest centre (ties: the lower group), every centre becomes the
//!   bitwise majority of its members (an even tie keeps the old bit; an empty group keeps its
//!   centre). Groups are then numbered by size, the largest 0 (ties: the group with the most
//!   frequent member first), so digit 0 is the most common concept of its level.
//! - **Address** ([`addresses`]): digit of level `l` in bits `3l .. 3l + 3` (the first level in
//!   the lowest bits, as the tags are read); 2 bytes per word; [`NONE`] for the units that are
//!   not split (signs, units outside the dictionary).
//!
//! Integers only; the same signatures give the same addresses on every machine. The order is
//! learned: new signatures give a new order (the sleep can rebuild it).
//!
//! # Example
//!
//! ```
//! use monade_core::concepts::{addresses, prefix, NONE};
//! use monade_core::signature::index;
//! use monade_core::space::Space;
//! use monade_core::word::Word;
//! // 8 families of 2 words: a random block and the same block with one bit changed.
//! let s = Space::genesis();
//! let mut sigs = Vec::new();
//! for f in 0..8 {
//!     let a = index(&s, &format!("family{f}"));
//!     let mut b = a;
//!     b.0[0] = Word::new(b.0[0].bits() ^ 1);
//!     sigs.extend([a, b]);
//! }
//! let members: Vec<u32> = (0..16).collect();
//! let a = addresses(&sigs, &members, 1);
//! // The words of one family share their first digit, the families do not.
//! assert_eq!(prefix(a[0], 1), prefix(a[1], 1));
//! assert_eq!(prefix(a[2], 1), prefix(a[3], 1));
//! assert_ne!(prefix(a[0], 1), prefix(a[2], 1));
//! assert_ne!(a[0], NONE);
//! ```

use crate::word::{Block, Word};

/// Levels of the address: 3 octal digits, 512 concepts.
pub const DEPTH: u32 = 3;
/// Rounds of the split.
pub const ROUNDS: u32 = 8;
/// The address of a unit that is not split.
pub const NONE: u16 = u16::MAX;

/// The first `digits` digits of an address (the more general part); [`NONE`] stays [`NONE`].
///
/// # Example
///
/// ```
/// use monade_core::concepts::{prefix, NONE};
/// assert_eq!(prefix(0o765, 1), 0o5);
/// assert_eq!(prefix(0o765, 2), 0o65);
/// assert_eq!(prefix(NONE, 2), NONE);
/// ```
pub fn prefix(addr: u16, digits: u32) -> u16 {
    if addr == NONE {
        NONE
    } else {
        addr & ((1u16 << (3 * digits.min(5))) - 1)
    }
}

/// The bitwise majority of the signatures of `members` (an even tie keeps the bit of `old`).
fn centre(sigs: &[Block], members: &[u32], old: &Block) -> Block {
    let mut ones = [0u32; 512];
    for &m in members {
        let s = &sigs[m as usize];
        for (j, c) in ones.iter_mut().enumerate() {
            *c += ((s.0[j / 64].bits() >> (j % 64)) & 1) as u32;
        }
    }
    let n = members.len() as u32;
    let mut out = *old;
    for (j, &c) in ones.iter().enumerate() {
        let bit = 1u64 << (j % 64);
        let w = out.0[j / 64].bits();
        let v = if 2 * c > n {
            w | bit
        } else if 2 * c < n {
            w & !bit
        } else {
            w
        };
        out.0[j / 64] = Word::new(v);
    }
    out
}

/// The nearest of `centres` (ties: the lower index).
fn nearest_centre(s: &Block, centres: &[Block]) -> u8 {
    let mut best = (u64::MAX, 0u8);
    for (k, c) in centres.iter().enumerate() {
        let d = s.hamming(c);
        if d < best.0 {
            best = (d, k as u8);
        }
    }
    best.1
}

/// Splits `members` (ids into `sigs`, most frequent first) into 8 groups; the group (0..8) of
/// each member, in the order of `members`. With 8 members or fewer, each has its own group.
///
/// # Example
///
/// ```
/// use monade_core::concepts::split8;
/// use monade_core::word::Block;
/// let sigs = vec![Block::ZERO; 20];
/// let members: Vec<u32> = (0..20).collect();
/// let g = split8(&sigs, &members);
/// assert_eq!(g.len(), 20);
/// assert!(g.iter().all(|&x| x < 8));
/// ```
pub fn split8(sigs: &[Block], members: &[u32]) -> Vec<u8> {
    let n = members.len();
    if n <= 8 {
        return (0..n as u8).collect();
    }
    let sig = |i: usize| &sigs[members[i] as usize];
    // Centres far apart.
    let mut centres: Vec<Block> = vec![*sig(0)];
    let mut far: Vec<u64> = (0..n).map(|i| sig(i).hamming(&centres[0])).collect();
    while centres.len() < 8 {
        let mut best = 0usize;
        for i in 1..n {
            if far[i] > far[best] {
                best = i;
            }
        }
        let c = *sig(best);
        for (i, f) in far.iter_mut().enumerate() {
            *f = (*f).min(sig(i).hamming(&c));
        }
        centres.push(c);
    }
    let mut group: Vec<u8> = (0..n).map(|i| nearest_centre(sig(i), &centres)).collect();
    for _ in 0..ROUNDS {
        for (k, c) in centres.iter_mut().enumerate() {
            let inside: Vec<u32> = (0..n)
                .filter(|&i| group[i] == k as u8)
                .map(|i| members[i])
                .collect();
            if !inside.is_empty() {
                *c = centre(sigs, &inside, c);
            }
        }
        let next: Vec<u8> = (0..n).map(|i| nearest_centre(sig(i), &centres)).collect();
        if next == group {
            break;
        }
        group = next;
    }
    // Number the groups by size, the largest 0; ties: the group with the most frequent member.
    let mut size = [(0usize, usize::MAX, 0u8); 8];
    for (k, s) in size.iter_mut().enumerate() {
        s.2 = k as u8;
    }
    for (i, &g) in group.iter().enumerate() {
        let s = &mut size[g as usize];
        s.0 += 1;
        s.1 = s.1.min(i);
    }
    size.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut rename = [0u8; 8];
    for (new, s) in size.iter().enumerate() {
        rename[s.2 as usize] = new as u8;
    }
    group.iter().map(|&g| rename[g as usize]).collect()
}

/// The address of every unit of `sigs` ([`NONE`] for the units not in `members`), split for
/// `depth` levels (at most 5).
///
/// # Example
///
/// ```
/// use monade_core::concepts::{addresses, NONE};
/// use monade_core::word::Block;
/// let sigs = vec![Block::ZERO; 4];
/// let a = addresses(&sigs, &[0, 2], 2);
/// assert_eq!((a[1], a[3]), (NONE, NONE));
/// assert_ne!(a[0], a[2]);
/// ```
pub fn addresses(sigs: &[Block], members: &[u32], depth: u32) -> Vec<u16> {
    let mut out = vec![NONE; sigs.len()];
    let depth = depth.min(5);
    for &m in members {
        out[m as usize] = 0;
    }
    // Groups to split: (members, level).
    let mut todo: Vec<(Vec<u32>, u32)> = vec![(members.to_vec(), 0)];
    while let Some((ms, level)) = todo.pop() {
        if level >= depth || ms.is_empty() {
            continue;
        }
        let g = split8(sigs, &ms);
        let mut parts: Vec<Vec<u32>> = vec![Vec::new(); 8];
        for (&m, &d) in ms.iter().zip(&g) {
            out[m as usize] |= u16::from(d) << (3 * level);
            parts[d as usize].push(m);
        }
        for p in parts {
            todo.push((p, level + 1));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn block() -> impl Strategy<Value = Block> {
        prop::array::uniform8(any::<u64>()).prop_map(|a| Block(a.map(Word::new)))
    }

    #[test]
    fn eight_families_get_eight_first_digits() {
        // 8 random centres, 10 words each at a few bits from their centre.
        let space = crate::space::Space::genesis();
        let mut sigs = Vec::new();
        let mut family = Vec::new();
        for f in 0..8 {
            let c = crate::signature::index(&space, &format!("centre{f}"));
            for k in 0..10u64 {
                let mut s = c;
                s.0[(k % 8) as usize] = Word::new(s.0[(k % 8) as usize].bits() ^ (k * 0x1111));
                sigs.push(s);
                family.push(f);
            }
        }
        let members: Vec<u32> = (0..sigs.len() as u32).collect();
        let a = addresses(&sigs, &members, 2);
        for i in 0..sigs.len() {
            for j in 0..sigs.len() {
                let same = prefix(a[i], 1) == prefix(a[j], 1);
                assert_eq!(same, family[i] == family[j], "{i} {j}");
            }
        }
    }

    proptest! {
        #[test]
        fn addresses_are_digits_and_deterministic(
            sigs in prop::collection::vec(block(), 1..120),
            depth in 1u32..4,
        ) {
            let members: Vec<u32> = (0..sigs.len() as u32).filter(|i| i % 3 != 1).collect();
            let a = addresses(&sigs, &members, depth);
            prop_assert_eq!(&a, &addresses(&sigs, &members, depth));
            for (i, &x) in a.iter().enumerate() {
                if members.contains(&(i as u32)) {
                    prop_assert!(x < 1 << (3 * depth));
                } else {
                    prop_assert_eq!(x, NONE);
                }
            }
        }

        #[test]
        fn groups_are_numbered_by_size(sigs in prop::collection::vec(block(), 9..80)) {
            let members: Vec<u32> = (0..sigs.len() as u32).collect();
            let g = split8(&sigs, &members);
            let mut size = [0usize; 8];
            for &x in &g {
                size[x as usize] += 1;
            }
            prop_assert!(size.windows(2).all(|w| w[0] >= w[1]));
        }
    }
}
