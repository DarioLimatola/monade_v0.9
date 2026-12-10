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
use std::collections::BTreeMap;

/// The shortest and longest ending (in characters) that gives a rare word a concept.
pub const ENDING: (usize, usize) = (3, 5);

/// The concepts of the words, as the mind reads them: the address of each word that has one
/// and, for the other (rare) words, the address of the most frequent word with the same
/// ending (the longest of [`ENDING`] characters, the word at least one character longer):
/// spelling as the first guess of meaning (`-zione`, `-mente`, `-ness`). [`NONE`] if no ending
/// matches. Empty: no concepts.
///
/// # Example
///
/// ```
/// use monade_core::concepts::{Lexicon, NONE};
/// let words = vec![("nazione".to_string(), 0o12), ("lentamente".to_string(), 0o34)];
/// let lex = Lexicon::new(&words, true);
/// assert_eq!(lex.get("nazione"), 0o12);
/// assert_eq!(lex.get("stazione"), 0o12); // ending "zione"
/// assert_eq!(lex.get("dolcemente"), 0o34); // ending "mente"
/// assert_eq!(lex.get("casa"), NONE);
/// assert_eq!(Lexicon::new(&words, false).get("stazione"), NONE);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lexicon {
    exact: BTreeMap<String, u16>,
    /// The ending → the word that gives it (index into `order`): a rare word follows the
    /// address of its donor when it changes ([`Lexicon::set`]).
    ending: BTreeMap<String, u32>,
    /// The words with their own address, most frequent first.
    order: Vec<String>,
}

impl Lexicon {
    /// The lexicon of `words` (most frequent first; the first address of a word wins), with
    /// endings for the rare words if `spelling`.
    pub fn new(words: &[(String, u16)], spelling: bool) -> Lexicon {
        let mut lex = Lexicon::default();
        for (w, a) in words {
            if lex.exact.contains_key(w) {
                continue;
            }
            lex.exact.insert(w.clone(), *a);
            let i = lex.order.len() as u32;
            lex.order.push(w.clone());
            if !spelling {
                continue;
            }
            let chars: Vec<char> = w.chars().collect();
            for n in ENDING.0..=ENDING.1 {
                if chars.len() > n {
                    let end: String = chars[chars.len() - n..].iter().collect();
                    lex.ending.entry(end).or_insert(i);
                }
            }
        }
        lex
    }

    /// Whether a word has its own address (not by its ending).
    pub fn has(&self, word: &str) -> bool {
        self.exact.contains_key(word)
    }

    /// The word whose ending gives a rare word its concept ([`Lexicon::get`]), if any.
    pub fn donor(&self, word: &str) -> Option<&str> {
        if self.exact.contains_key(word) || self.ending.is_empty() {
            return None;
        }
        let chars: Vec<char> = word.chars().collect();
        for n in (ENDING.0..=ENDING.1).rev() {
            if chars.len() > n {
                let end: String = chars[chars.len() - n..].iter().collect();
                if let Some(&i) = self.ending.get(&end) {
                    return self.order.get(i as usize).map(String::as_str);
                }
            }
        }
        None
    }

    /// Gives a word with its own address a new one (the exchange, A2); the rare words that
    /// take their concept from it by their ending follow. False if the word has none.
    ///
    /// ```
    /// use monade_core::concepts::Lexicon;
    /// let mut lex = Lexicon::new(&[("nazione".to_string(), 0o12)], true);
    /// assert!(lex.set("nazione", 0o13));
    /// assert_eq!(lex.get("stazione"), 0o13);
    /// assert!(!lex.set("casa", 1));
    /// ```
    pub fn set(&mut self, word: &str, addr: u16) -> bool {
        match self.exact.get_mut(word) {
            Some(a) => {
                *a = addr;
                true
            }
            None => false,
        }
    }

    /// Whether there are no concepts.
    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
    }

    /// The words with their own address.
    pub fn len(&self) -> usize {
        self.exact.len()
    }

    /// The concept of a word.
    pub fn get(&self, word: &str) -> u16 {
        if let Some(&a) = self.exact.get(word) {
            return a;
        }
        if self.ending.is_empty() {
            return NONE;
        }
        let chars: Vec<char> = word.chars().collect();
        for n in (ENDING.0..=ENDING.1).rev() {
            if chars.len() > n {
                let end: String = chars[chars.len() - n..].iter().collect();
                if let Some(&i) = self.ending.get(&end) {
                    return self
                        .order
                        .get(i as usize)
                        .and_then(|w| self.exact.get(w))
                        .copied()
                        .unwrap_or(NONE);
                }
            }
        }
        NONE
    }
}

/// Levels of the address: 3 octal digits, 512 concepts.
pub const DEPTH: u32 = 3;
/// How much nearer (bits) another concept must be for a word to leave its concept when the
/// concepts are reorganized ([`organize`]).
pub const STAY: u64 = 16;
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
    split8_from(sigs, members, None, &[]).0
}

/// [`split8`], starting from the centres `init` of an earlier split (then the groups keep
/// their numbers: the same concept keeps its digit) or, with none, from centres far apart
/// (groups numbered by size). `prev`: the group each member had (8 or missing: none).
/// Returns the groups and the centres.
fn split8_from(
    sigs: &[Block],
    members: &[u32],
    init: Option<&[Block; 8]>,
    prev: &[u8],
) -> (Vec<u8>, [Block; 8]) {
    let n = members.len();
    let sig = |i: usize| &sigs[members[i] as usize];
    if n <= 8 && init.is_none() {
        let mut c = [Block::ZERO; 8];
        for (k, x) in c.iter_mut().enumerate().take(n) {
            *x = *sig(k);
        }
        return ((0..n as u8).collect(), c);
    }
    let mut centres: [Block; 8] = match init {
        Some(c) => *c,
        None => {
            // Centres far apart.
            let mut c = [Block::ZERO; 8];
            c[0] = *sig(0);
            let mut far: Vec<u64> = (0..n).map(|i| sig(i).hamming(&c[0])).collect();
            for ck in c.iter_mut().skip(1) {
                let mut best = 0usize;
                for i in 1..n {
                    if far[i] > far[best] {
                        best = i;
                    }
                }
                *ck = *sig(best);
                for (i, f) in far.iter_mut().enumerate() {
                    *f = (*f).min(sig(i).hamming(ck));
                }
            }
            c
        }
    };
    // With an earlier split, a member stays in its group unless another centre is nearer by
    // more than [`STAY`] bits (hysteresis: the concepts do not flicker).
    let assign = |i: usize, centres: &[Block; 8]| {
        let best = nearest_centre(sig(i), centres);
        match prev.get(i).copied().filter(|&p| p < 8) {
            Some(p)
                if sig(i).hamming(&centres[p as usize])
                    <= sig(i).hamming(&centres[best as usize]) + STAY =>
            {
                p
            }
            _ => best,
        }
    };
    let mut group: Vec<u8> = (0..n).map(|i| assign(i, &centres)).collect();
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
        let next: Vec<u8> = (0..n).map(|i| assign(i, &centres)).collect();
        if next == group {
            break;
        }
        group = next;
    }
    if init.is_some() {
        return (group, centres);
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
    let mut renamed = [Block::ZERO; 8];
    for (new, s) in size.iter().enumerate() {
        rename[s.2 as usize] = new as u8;
        renamed[new] = centres[s.2 as usize];
    }
    (group.iter().map(|&g| rename[g as usize]).collect(), renamed)
}

/// The centres of an organization of the concepts: for every node of the tree (its level and
/// the address prefix that leads to it), the 8 centres of its split. Kept by the mind so that a
/// new organization starts from the last one ([`organize`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tree {
    nodes: BTreeMap<(u32, u16), [Block; 8]>,
}

impl Tree {
    /// Nodes of the tree (73 for 3 full levels: 1 + 8 + 64).
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the tree is empty (never organized).
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The address of a new block: at every level the nearest of the 8 centres of the node
    /// reached (ties: the lower digit), for `depth` levels or until a node is missing.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::concepts::{organize, Tree};
    /// use monade_core::signature::index;
    /// use monade_core::space::Space;
    /// let s = Space::genesis();
    /// let sigs: Vec<_> = (0..40).map(|i| index(&s, &format!("w{i}"))).collect();
    /// let members: Vec<u32> = (0..40).collect();
    /// let (a, tree) = organize(&sigs, &members, 1, &Tree::default(), &[]);
    /// assert_eq!(tree.locate(&sigs[5], 1), a[5]);
    /// ```
    pub fn locate(&self, v: &Block, depth: u32) -> u16 {
        let mut addr = 0u16;
        for level in 0..depth.min(5) {
            let Some(c) = self.nodes.get(&(level, addr)) else {
                break;
            };
            addr |= u16::from(nearest_centre(v, c)) << (3 * level);
        }
        addr
    }

    /// The centre of the concept `addr` at `depth` digits (the centre its last split gave it).
    pub fn centre(&self, addr: u16, depth: u32) -> Option<Block> {
        if depth == 0 || addr == NONE {
            return None;
        }
        let level = depth - 1;
        let digit = (addr >> (3 * level)) & 7;
        self.nodes
            .get(&(level, prefix(addr, level)))
            .map(|c| c[digit as usize])
    }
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
    organize(sigs, members, depth, &Tree::default(), &[]).0
}

/// The reorganization of the concepts (plan P1, the `reorganize()` of the neural plan): the
/// addresses as [`addresses`], each node starting from its centres in `last` when it has them,
/// so a concept keeps its digits while the signatures change slowly; a node new to the tree
/// starts from centres far apart; a word keeps its digit (`last_addr`, by unit id; [`NONE`] or
/// missing: none) unless another centre is nearer by more than [`STAY`] bits. Returns the
/// addresses and the new tree.
///
/// # Example
///
/// ```
/// use monade_core::concepts::{organize, Tree};
/// use monade_core::signature::index;
/// use monade_core::space::Space;
/// let s = Space::genesis();
/// let sigs: Vec<_> = (0..40).map(|i| index(&s, &format!("w{i}"))).collect();
/// let members: Vec<u32> = (0..40).collect();
/// let (a, tree) = organize(&sigs, &members, 2, &Tree::default(), &[]);
/// // The same signatures again, from the tree and the addresses: the same addresses.
/// assert_eq!(organize(&sigs, &members, 2, &tree, &a).0, a);
/// ```
pub fn organize(
    sigs: &[Block],
    members: &[u32],
    depth: u32,
    last: &Tree,
    last_addr: &[u16],
) -> (Vec<u16>, Tree) {
    let mut out = vec![NONE; sigs.len()];
    let mut tree = Tree::default();
    let depth = depth.min(5);
    for &m in members {
        out[m as usize] = 0;
    }
    // Nodes to split: (members, level, prefix).
    let mut todo: Vec<(Vec<u32>, u32, u16)> = vec![(members.to_vec(), 0, 0)];
    while let Some((ms, level, pre)) = todo.pop() {
        if level >= depth || ms.is_empty() {
            continue;
        }
        let init = last.nodes.get(&(level, pre));
        // The digit each member had at this level, if it was in this node.
        let prev: Vec<u8> = ms
            .iter()
            .map(|&m| match last_addr.get(m as usize).copied() {
                Some(a) if a != NONE && init.is_some() && prefix(a, level) == pre => {
                    ((a >> (3 * level)) & 7) as u8
                }
                _ => 8,
            })
            .collect();
        let (g, centres) = split8_from(sigs, &ms, init, &prev);
        tree.nodes.insert((level, pre), centres);
        let mut parts: Vec<Vec<u32>> = vec![Vec::new(); 8];
        for (&m, &d) in ms.iter().zip(&g) {
            out[m as usize] |= u16::from(d) << (3 * level);
            parts[d as usize].push(m);
        }
        for (d, p) in parts.into_iter().enumerate() {
            todo.push((p, level + 1, pre | (d as u16) << (3 * level)));
        }
    }
    (out, tree)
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

    /// A reorganization from the last tree and addresses moves fewer words than a new
    /// organization when the signatures change a little.
    #[test]
    fn reorganizing_keeps_most_concepts() {
        let space = crate::space::Space::genesis();
        let sigs: Vec<Block> = (0..600)
            .map(|i| crate::signature::index(&space, &format!("w{i}")))
            .collect();
        let members: Vec<u32> = (0..600).collect();
        let (a, tree) = organize(&sigs, &members, DEPTH, &Tree::default(), &[]);
        // 4 bits change in every signature.
        let moved: Vec<Block> = sigs
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let mut b = *b;
                b.0[i % 8] = Word::new(b.0[i % 8].bits() ^ (0x1111 << (i % 40)));
                b
            })
            .collect();
        let (warm, _) = organize(&moved, &members, DEPTH, &tree, &a);
        let changed = |x: &[u16]| x.iter().zip(&a).filter(|(p, q)| p != q).count();
        assert!(changed(&warm) * 20 <= a.len(), "{}", changed(&warm));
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
