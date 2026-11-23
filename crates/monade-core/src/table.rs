//! The table of contexts: fixed arenas addressed by the hash of the context (structure v8:
//! the address is the identity), in 8 partitions that learn in parallel.
//!
//! - **Fixed memory.** Allocated once, never grows. A record lives in a bucket of 8 chosen by
//!   its key (keys in a column of their own: a bucket's keys are one cache line); when the
//!   bucket is full the weakest record gives way.
//! - **Small contexts** are one record: up to 8 links (unit id, score).
//! - **Large contexts branch 1:8** (decision 1 of 0.9): a full record becomes a *node* with 8
//!   children, chosen by one octal digit of the unit (digit `L` of a mix of its id at depth
//!   `L`); each node keeps the total count of each child, the head also the number of distinct
//!   units and the strongest one. Finding, counting, coding and decoding a unit take one record
//!   per level (8^8 units at most), however many units follow the context.
//! - **The doorkeeper:** a context gets a record only the second time it is seen; the first
//!   time leaves one bit in a filter of its partition. Contexts seen once (most of the long
//!   ones) no longer push out the useful ones. (0.9.7: admitting at once while the bucket has
//!   room was measured worse after training: the table fills with one-off contexts.)
//! - **Errors apart** (decision 2C): each context counts the times its strongest unit was not
//!   what came; sleep prunes a context wrong more often than it was used.
//! - **Space-Saving** (decision 3B): a full leaf at the deepest level replaces its weakest link;
//!   the newcomer enters at its score + 1.
//! - **Partitions:** the 3 high bits of the key (one octal digit) choose the partition; all
//!   records of a context stay in it, so each partition has its own thread, in text order.

use crate::mix::mix64;
use crate::score::Score;

/// Records per bucket.
pub const WAYS: usize = 8;
/// Deepest level of a context tree (8^9 places).
pub const DEPTH: usize = 8;
/// Partitions (one octal digit).
pub const PARTS: usize = 8;
/// Bytes of one record (56) with its key in the key column (8).
pub const RECORD_BYTES: u64 = 64;

/// One record: key; 4 words (leaf: 8 ids; node: 8 child totals); 1 word (leaf: 8 scores;
/// head node: distinct units | strongest unit << 32); 1 word (length, errors, flags).
type Rec = [u64; 7];

const PART_MASK: u64 = 7 << 61;
const NODE: u64 = 1 << 16;
const HEAD: u64 = 1 << 17;

/// The count a score gives to the vote (a link to be deleted still counts 1).
pub fn count(s: Score) -> u64 {
    u64::from(s.get().saturating_sub(1).max(1))
}

fn normal(key: u64) -> u64 {
    key | 1
}

/// The key of child `digit` of the node `key`, in the same partition.
fn child(key: u64, digit: usize) -> u64 {
    let k = mix64(key ^ ((digit as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
    (k & !PART_MASK) | (key & PART_MASK) | 1
}

/// The octal digit of a unit at depth `level` of a context tree.
fn digit(id: u32, level: usize) -> usize {
    ((mix64(u64::from(id) ^ 0xa5a5_5a5a_c3c3_3c3c) >> (3 * level)) & 7) as usize
}

fn part_of(key: u64) -> usize {
    (key >> 61) as usize
}

fn len(r: &Rec) -> usize {
    (r[6] & 0xff) as usize
}
fn set_len(r: &mut Rec, n: usize) {
    r[6] = (r[6] & !0xff) | n as u64;
}
fn id_at(r: &Rec, k: usize) -> u32 {
    (r[1 + k / 2] >> (32 * (k % 2))) as u32
}
fn set_id(r: &mut Rec, k: usize, id: u32) {
    let shift = 32 * (k % 2);
    let w = &mut r[1 + k / 2];
    *w = (*w & !(0xffff_ffffu64 << shift)) | (u64::from(id) << shift);
}
/// A node's total for child `k` (the same slots as the ids of a leaf).
fn total_at(r: &Rec, k: usize) -> u64 {
    u64::from(id_at(r, k))
}
fn add_total(r: &mut Rec, k: usize, delta: i64) {
    let t = (total_at(r, k) as i64 + delta).clamp(0, u32::MAX as i64) as u32;
    set_id(r, k, t);
}
fn score_at(r: &Rec, k: usize) -> Score {
    Score::new((r[5] >> (8 * k)) as u8)
}
fn set_score(r: &mut Rec, k: usize, s: Score) {
    let shift = 8 * k;
    r[5] = (r[5] & !(0xffu64 << shift)) | (u64::from(s.get()) << shift);
}
fn errors(r: &Rec) -> u8 {
    (r[6] >> 8) as u8
}
fn set_errors(r: &mut Rec, e: u8) {
    r[6] = (r[6] & !0xff00) | (u64::from(e) << 8);
}
fn is_node(r: &Rec) -> bool {
    r[6] & NODE != 0
}
fn is_head(r: &Rec) -> bool {
    r[6] & HEAD != 0
}
fn node_distinct(r: &Rec) -> u64 {
    r[5] & 0xffff_ffff
}
fn node_best(r: &Rec) -> u32 {
    (r[5] >> 32) as u32
}
fn set_node_info(r: &mut Rec, distinct: u64, best: u32) {
    r[5] = (distinct.min(u64::from(u32::MAX))) | (u64::from(best) << 32);
}
fn leaf_total(r: &Rec) -> u64 {
    (0..len(r)).map(|k| count(score_at(r, k))).sum()
}
fn strength(r: &Rec) -> u64 {
    if is_node(r) {
        (0..8).map(|k| total_at(r, k)).sum::<u64>().min(254)
    } else {
        (0..len(r))
            .map(|k| u64::from(score_at(r, k).get()))
            .max()
            .unwrap_or(0)
    }
}

/// The check of a scar for (context key, unit), shared by the threads.
pub type ScarCheck<'a> = &'a (dyn Fn(u64, u32) -> bool + Sync);

/// The links of a small context (one record), in order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Links {
    /// Unit ids and their scores.
    pub items: Vec<(u32, Score)>,
}

impl Links {
    /// The links, in order.
    pub fn links(&self) -> impl Iterator<Item = (u32, Score)> + '_ {
        self.items.iter().copied()
    }

    /// The strongest link (ties: the first).
    pub fn best(&self) -> Option<u32> {
        self.items
            .iter()
            .enumerate()
            .max_by_key(|&(k, &(_, s))| (s, core::cmp::Reverse(k)))
            .map(|(_, &(id, _))| id)
    }
}

/// One partition: a fixed arena of records in buckets of 8, and the doorkeeper.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    keys: Vec<u64>,
    recs: Vec<Rec>,
    buckets: usize,
    links: u64,
    evicted: u64,
    door: Vec<u64>,
    door_set: u64,
}

impl Part {
    fn new(records: usize) -> Part {
        let buckets = (records / WAYS).max(1);
        let n = buckets * WAYS;
        Part {
            keys: vec![0u64; n],
            recs: vec![[0u64; 7]; n],
            buckets,
            links: 0,
            evicted: 0,
            door: vec![0u64; (n * 4).div_ceil(64).max(1)],
            door_set: 0,
        }
    }

    fn base(&self, key: u64) -> usize {
        ((key >> 3) % self.buckets as u64) as usize * WAYS
    }

    fn slot(&self, key: u64) -> Option<usize> {
        let b = self.base(key);
        self.keys[b..b + WAYS]
            .iter()
            .position(|&k| k == key)
            .map(|i| b + i)
    }

    /// The first sighting of a context only marks the doorkeeper; true from the second on.
    fn admit(&mut self, key: u64) -> bool {
        let bits = (self.door.len() * 64) as u64;
        let b = mix64(key ^ 0x5bd1_e995) % bits;
        let (w, m) = ((b / 64) as usize, 1u64 << (b % 64));
        if self.door[w] & m != 0 {
            return true;
        }
        self.door[w] |= m;
        self.door_set += 1;
        if self.door_set * 2 > bits {
            self.door.iter_mut().for_each(|x| *x = 0);
            self.door_set = 0;
        }
        false
    }

    /// A free record for `key`, never one of `pinned` (the path being written).
    fn take(&mut self, key: u64, pinned: &[usize]) -> Option<usize> {
        let b = self.base(key);
        let i = (b..b + WAYS).find(|&i| self.keys[i] == 0).or_else(|| {
            (b..b + WAYS)
                .filter(|i| !pinned.contains(i))
                .min_by_key(|&i| (strength(&self.recs[i]), i))
        })?;
        if self.keys[i] != 0 {
            self.evicted += 1;
            if !is_node(&self.recs[i]) {
                self.links -= len(&self.recs[i]) as u64;
            }
        }
        self.recs[i] = [key, 0, 0, 0, 0, 0, 0];
        self.keys[i] = key;
        Some(i)
    }

    /// The strongest unit of a context and its count.
    fn best_of(&self, head: usize) -> Option<(u32, u64)> {
        let r = &self.recs[head];
        if is_node(r) {
            let b = node_best(r);
            return self.count_of(r[0], b).map(|c| (b, c));
        }
        (0..len(r))
            .max_by_key(|&k| (score_at(r, k), core::cmp::Reverse(k)))
            .map(|k| (id_at(r, k), count(score_at(r, k))))
    }

    /// The count of `id` in the context `key` (None: absent).
    fn count_of(&self, key: u64, id: u32) -> Option<u64> {
        let mut i = self.slot(key)?;
        for level in 0..=DEPTH {
            let r = &self.recs[i];
            if !is_node(r) {
                return (0..len(r))
                    .find(|&k| id_at(r, k) == id)
                    .map(|k| count(score_at(r, k)));
            }
            i = self.slot(child(r[0], digit(id, level)))?;
        }
        None
    }

    /// One observation: `id` followed the context `key`. Returns whether a link was added.
    fn observe(&mut self, key: u64, id: u32, init: Score, scar: ScarCheck<'_>) -> bool {
        let Some(head) = self.slot(key) else {
            if scar(key, id) || !self.admit(key) {
                return false;
            }
            let Some(i) = self.take(key, &[]) else {
                return false;
            };
            let r = &mut self.recs[i];
            r[6] |= HEAD;
            set_len(r, 1);
            set_id(r, 0, id);
            set_score(r, 0, init);
            self.links += 1;
            return true;
        };
        let best = self.best_of(head);
        if best.is_some_and(|(b, _)| b != id) {
            let e = errors(&self.recs[head]).saturating_add(1);
            set_errors(&mut self.recs[head], e);
        }
        // Descend to the leaf of `id`, remembering the path (node, digit).
        let mut path: Vec<(usize, usize)> = Vec::with_capacity(DEPTH + 1);
        let mut i = head;
        let mut level = 0;
        loop {
            if !is_node(&self.recs[i]) {
                break;
            }
            let d = digit(id, level);
            path.push((i, d));
            let ck = child(self.recs[i][0], d);
            i = match self.slot(ck) {
                Some(c) => c,
                None => {
                    if scar(key, id) {
                        return false;
                    }
                    let pinned: Vec<usize> = path.iter().map(|p| p.0).collect();
                    let Some(c) = self.take(ck, &pinned) else {
                        return false;
                    };
                    c
                }
            };
            level += 1;
        }
        let leaf = i;
        let before = leaf_total(&self.recs[leaf]);
        let at = (0..len(&self.recs[leaf])).find(|&k| id_at(&self.recs[leaf], k) == id);
        let mut added = false;
        match at {
            Some(k) => {
                let r = &mut self.recs[leaf];
                if score_at(r, k) >= Score::MAX_LEARNED {
                    for j in 0..len(r) {
                        let s = score_at(r, j).get();
                        set_score(r, j, Score::new(1 + (s - 1) / 2));
                    }
                }
                let mut s = score_at(r, k);
                s.reward();
                set_score(r, k, s);
            }
            None => {
                if scar(key, id) {
                    return false;
                }
                if len(&self.recs[leaf]) < WAYS {
                    let r = &mut self.recs[leaf];
                    let n = len(r);
                    set_id(r, n, id);
                    set_score(r, n, Score::INITIAL);
                    set_len(r, n + 1);
                    self.links += 1;
                    added = true;
                } else if level < DEPTH {
                    // The leaf branches 1:8: it becomes a node, its links go to its children.
                    return self.split_and_insert(key, head, path, leaf, level, id);
                } else {
                    // Deepest level: the weakest link gives way at its score + 1.
                    let r = &mut self.recs[leaf];
                    let k = (0..WAYS).min_by_key(|&k| (score_at(r, k), k)).unwrap_or(0);
                    let mut s = score_at(r, k);
                    s.reward();
                    set_id(r, k, id);
                    set_score(
                        r,
                        k,
                        if s < Score::INITIAL {
                            Score::INITIAL
                        } else {
                            s
                        },
                    );
                }
            }
        }
        let delta = leaf_total(&self.recs[leaf]) as i64 - before as i64;
        self.finish(head, &path, id, delta, added);
        added
    }

    /// Updates the totals along the path, the distinct count and the strongest unit of the head.
    fn finish(&mut self, head: usize, path: &[(usize, usize)], id: u32, delta: i64, added: bool) {
        for &(n, d) in path {
            add_total(&mut self.recs[n], d, delta);
        }
        if is_node(&self.recs[head]) {
            let r = self.recs[head];
            let distinct = node_distinct(&r) + u64::from(added);
            let mut best = node_best(&r);
            let mine = self.count_of(r[0], id).unwrap_or(0);
            let theirs = self.count_of(r[0], best).unwrap_or(0);
            if mine > theirs {
                best = id;
            }
            set_node_info(&mut self.recs[head], distinct, best);
        }
    }

    fn split_and_insert(
        &mut self,
        key: u64,
        head: usize,
        mut path: Vec<(usize, usize)>,
        leaf: usize,
        level: usize,
        id: u32,
    ) -> bool {
        let old = self.recs[leaf];
        let was_head = leaf == head;
        let best_before = if was_head {
            self.best_of(head).map(|b| b.0)
        } else {
            None
        };
        let distinct_before = if was_head { len(&old) as u64 } else { 0 };
        // The leaf becomes a node.
        let mut node = [old[0], 0, 0, 0, 0, 0, old[6] & (HEAD | 0xff00)];
        node[6] |= NODE;
        self.recs[leaf] = node;
        self.links -= len(&old) as u64;
        let mut pinned: Vec<usize> = path.iter().map(|p| p.0).collect();
        pinned.push(leaf);
        for k in 0..len(&old) {
            let (lid, s) = (id_at(&old, k), score_at(&old, k));
            let d = digit(lid, level);
            let ck = child(old[0], d);
            let c = match self.slot(ck) {
                Some(c) => c,
                None => match self.take(ck, &pinned) {
                    Some(c) => c,
                    None => continue,
                },
            };
            let r = &mut self.recs[c];
            let n = len(r);
            if n < WAYS {
                set_id(r, n, lid);
                set_score(r, n, s);
                set_len(r, n + 1);
                self.links += 1;
                add_total(&mut self.recs[leaf], d, count(s) as i64);
            }
        }
        if was_head {
            set_node_info(
                &mut self.recs[leaf],
                distinct_before,
                best_before.unwrap_or(id),
            );
        }
        // The totals above did not change; now insert `id` from this node down.
        let _ = &mut path;
        self.observe_from(key, head, path, leaf, level, id)
    }

    /// Inserts a new `id` below node `at` (level `level`) without counting an error again.
    fn observe_from(
        &mut self,
        _key: u64,
        head: usize,
        mut path: Vec<(usize, usize)>,
        at: usize,
        mut level: usize,
        id: u32,
    ) -> bool {
        let mut i = at;
        loop {
            if !is_node(&self.recs[i]) {
                break;
            }
            let d = digit(id, level);
            path.push((i, d));
            let ck = child(self.recs[i][0], d);
            i = match self.slot(ck) {
                Some(c) => c,
                None => {
                    let pinned: Vec<usize> = path.iter().map(|p| p.0).collect();
                    let Some(c) = self.take(ck, &pinned) else {
                        return false;
                    };
                    c
                }
            };
            level += 1;
        }
        let leaf = i;
        let before = leaf_total(&self.recs[leaf]);
        let r = &mut self.recs[leaf];
        let added = if len(r) < WAYS {
            let n = len(r);
            set_id(r, n, id);
            set_score(r, n, Score::INITIAL);
            set_len(r, n + 1);
            self.links += 1;
            true
        } else if level < DEPTH {
            return self.split_and_insert(_key, head, path, leaf, level, id);
        } else {
            let k = (0..WAYS).min_by_key(|&k| (score_at(r, k), k)).unwrap_or(0);
            let mut s = score_at(r, k);
            s.reward();
            set_id(r, k, id);
            set_score(
                r,
                k,
                if s < Score::INITIAL {
                    Score::INITIAL
                } else {
                    s
                },
            );
            false
        };
        let delta = leaf_total(&self.recs[leaf]) as i64 - before as i64;
        self.finish(head, &path, id, delta, added);
        added
    }

    /// Whether the excluded units of a branched context are best found by visiting its units
    /// (few units) or by looking each excluded unit up (many units). Encoder and decoder decide
    /// alike, so the code stays valid either way.
    fn visit(&self, r: &Rec, excluded: &[u32]) -> bool {
        node_distinct(r) <= 4 * excluded.len() as u64
    }

    /// Total count and distinct units of a context, without the excluded units
    /// (`excluded` is sorted).
    fn totals(&self, key: u64, excluded: &[u32]) -> Option<(u64, u64)> {
        let head = self.slot(key)?;
        let r = &self.recs[head];
        if !is_node(r) || (!excluded.is_empty() && self.visit(r, excluded)) {
            let (mut t, mut d) = (0, 0);
            self.each_link(head, &mut |lid, c| {
                if excluded.binary_search(&lid).is_err() {
                    t += c;
                    d += 1;
                }
                false
            });
            return Some((t, d));
        }
        let mut t: u64 = (0..8).map(|k| total_at(r, k)).sum();
        let mut d = node_distinct(r);
        for &e in excluded {
            if let Some(c) = self.count_of(key, e) {
                t = t.saturating_sub(c);
                d = d.saturating_sub(1);
            }
        }
        Some((t, d))
    }

    /// Visits the units of the tree at record `i` in code order (digits, then slots) with their
    /// counts, until `f` returns true.
    fn each_link(&self, i: usize, f: &mut dyn FnMut(u32, u64) -> bool) -> bool {
        let r = &self.recs[i];
        if is_node(r) {
            for d in 0..8 {
                if total_at(r, d) == 0 {
                    continue;
                }
                if let Some(c) = self.slot(child(r[0], d)) {
                    if self.each_link(c, f) {
                        return true;
                    }
                }
            }
            return false;
        }
        (0..len(r)).any(|k| f(id_at(r, k), count(score_at(r, k))))
    }

    /// The excluded units present in the context, with their counts.
    fn present(&self, key: u64, excluded: &[u32]) -> Vec<(u32, u64)> {
        excluded
            .iter()
            .filter_map(|&e| self.count_of(key, e).map(|c| (e, c)))
            .collect()
    }

    /// Child total `s` of node `r` at `level` under the digits `prefix`, without the excluded below it.
    fn adjusted(&self, r: &Rec, s: usize, prefix: &[usize], ex: &[(u32, u64)]) -> u64 {
        let level = prefix.len();
        let mut t = total_at(r, s);
        for &(e, c) in ex {
            if digit(e, level) == s && prefix.iter().enumerate().all(|(l, &p)| digit(e, l) == p) {
                t = t.saturating_sub(c);
            }
        }
        t
    }

    /// The interval of `id` among the non-excluded units: (low, count).
    fn locate(&self, key: u64, id: u32, excluded: &[u32]) -> Option<(u64, u64)> {
        let mut i = self.slot(key)?;
        if !is_node(&self.recs[i]) || (!excluded.is_empty() && self.visit(&self.recs[i], excluded))
        {
            let (mut low, mut out) = (0u64, None);
            self.each_link(i, &mut |lid, c| {
                if excluded.binary_search(&lid).is_ok() {
                    return false;
                }
                if lid == id {
                    out = Some((low, c));
                    return true;
                }
                low += c;
                false
            });
            return out;
        }
        let ex = self.present(key, excluded);
        let mut low = 0u64;
        let mut prefix: Vec<usize> = Vec::new();
        for _ in 0..=DEPTH {
            let r = &self.recs[i];
            if !is_node(r) {
                for k in 0..len(r) {
                    let lid = id_at(r, k);
                    if excluded.binary_search(&lid).is_ok() {
                        continue;
                    }
                    let c = count(score_at(r, k));
                    if lid == id {
                        return Some((low, c));
                    }
                    low += c;
                }
                return None;
            }
            let d = digit(id, prefix.len());
            for s in 0..d {
                low += self.adjusted(r, s, &prefix, &ex);
            }
            prefix.push(d);
            i = self.slot(child(r[0], d))?;
        }
        None
    }

    /// The unit at `target` among the non-excluded units: (id, low, count).
    fn seek(&self, key: u64, target: u64, excluded: &[u32]) -> Option<(u32, u64, u64)> {
        let mut i = self.slot(key)?;
        if !is_node(&self.recs[i]) || (!excluded.is_empty() && self.visit(&self.recs[i], excluded))
        {
            let (mut low, mut out) = (0u64, None);
            self.each_link(i, &mut |lid, c| {
                if excluded.binary_search(&lid).is_ok() {
                    return false;
                }
                if target < low + c {
                    out = Some((lid, low, c));
                    return true;
                }
                low += c;
                false
            });
            return out;
        }
        let ex = self.present(key, excluded);
        let mut low = 0u64;
        let mut prefix: Vec<usize> = Vec::new();
        for _ in 0..=DEPTH {
            let r = &self.recs[i];
            if !is_node(r) {
                for k in 0..len(r) {
                    let lid = id_at(r, k);
                    if excluded.binary_search(&lid).is_ok() {
                        continue;
                    }
                    let c = count(score_at(r, k));
                    if target < low + c {
                        return Some((lid, low, c));
                    }
                    low += c;
                }
                return None;
            }
            let mut chosen = None;
            for s in 0..8 {
                let t = self.adjusted(r, s, &prefix, &ex);
                if target < low + t {
                    chosen = Some(s);
                    break;
                }
                low += t;
            }
            let s = chosen?;
            prefix.push(s);
            i = self.slot(child(r[0], s))?;
        }
        None
    }

    /// Every unit of a context with its count (all leaves; for prediction).
    fn all_links(&self, key: u64, out: &mut Vec<(u32, u64)>) {
        let Some(i) = self.slot(key) else { return };
        let r = &self.recs[i];
        if is_node(r) {
            for d in 0..8 {
                if total_at(r, d) > 0 {
                    self.all_links(child(r[0], d), out);
                }
            }
        } else {
            out.extend((0..len(r)).map(|k| (id_at(r, k), count(score_at(r, k)))));
        }
    }

    /// Sleep of one tree: decay leaves, rebuild totals; returns (total, distinct, best).
    fn sleep_tree(
        &mut self,
        i: usize,
        head_key: u64,
        touched: &mut [u64],
        mark: &mut dyn FnMut(u64, u32),
        out: &mut crate::mind::Sleep,
    ) -> (u64, u64, Option<(u32, u64)>) {
        touched[i / 64] |= 1 << (i % 64);
        let r = self.recs[i];
        if is_node(&r) {
            let (mut t, mut d, mut best): (u64, u64, Option<(u32, u64)>) = (0, 0, None);
            let mut node = r;
            for s in 0..8 {
                let ck = child(r[0], s);
                let (ct, cd, cb) = match self.slot(ck) {
                    Some(c) => self.sleep_tree(c, head_key, touched, mark, out),
                    None => (0, 0, None),
                };
                set_id(&mut node, s, ct.min(u64::from(u32::MAX)) as u32);
                t += ct;
                d += cd;
                if let Some((b, bc)) = cb {
                    if best.is_none_or(|(_, x)| bc > x) {
                        best = Some((b, bc));
                    }
                }
            }
            if t == 0 && !is_head(&r) {
                self.recs[i] = [0; 7];
                self.keys[i] = 0;
                out.contexts_removed += 1;
                return (0, 0, None);
            }
            if is_head(&r) {
                set_node_info(&mut node, d, best.map_or(0, |b| b.0));
            }
            self.recs[i] = node;
            return (t, d, best);
        }
        let n = len(&r);
        out.links_before += n as u64;
        let mut kept = [r[0], 0, 0, 0, 0, 0, r[6] & !0xff];
        let mut m = 0;
        let mut best: Option<(u32, u64)> = None;
        for k in 0..n {
            let mut s = score_at(&r, k);
            if s.decay() {
                out.deleted += 1;
                self.links -= 1;
                mark(head_key, id_at(&r, k));
            } else {
                set_id(&mut kept, m, id_at(&r, k));
                set_score(&mut kept, m, s);
                if best.is_none_or(|(_, x)| count(s) > x) {
                    best = Some((id_at(&r, k), count(s)));
                }
                m += 1;
            }
        }
        if m == 0 {
            self.recs[i] = [0; 7];
            self.keys[i] = 0;
            out.contexts_removed += 1;
            return (0, 0, None);
        }
        set_len(&mut kept, m);
        let t = leaf_total(&kept);
        self.recs[i] = kept;
        (t, m as u64, best)
    }

    fn clear_tree(&mut self, i: usize, out: &mut crate::mind::Sleep) {
        let r = self.recs[i];
        if is_node(&r) {
            for s in 0..8 {
                if let Some(c) = self.slot(child(r[0], s)) {
                    self.clear_tree(c, out);
                }
            }
        } else {
            out.deleted += len(&r) as u64;
            out.links_before += len(&r) as u64;
            self.links -= len(&r) as u64;
        }
        self.recs[i] = [0; 7];
        self.keys[i] = 0;
    }

    fn sleep(&mut self, mark: &mut dyn FnMut(u64, u32), out: &mut crate::mind::Sleep) {
        let mut touched = vec![0u64; self.recs.len().div_ceil(64)];
        for i in 0..self.recs.len() {
            let r = self.recs[i];
            if self.keys[i] == 0 || !is_head(&r) {
                continue;
            }
            // Decision 2C: a context wrong more often than it was used is pruned (no scar).
            let used = if is_node(&r) {
                (0..8).map(|k| total_at(&r, k)).sum::<u64>()
            } else {
                (0..len(&r))
                    .map(|k| u64::from(score_at(&r, k).get().saturating_sub(1)))
                    .sum()
            };
            if u64::from(errors(&r)) > used.max(8) {
                self.clear_tree(i, out);
                out.contexts_removed += 1;
                continue;
            }
            let (t, _, _) = self.sleep_tree(i, r[0], &mut touched, mark, out);
            if t == 0 && self.keys[i] != 0 {
                self.recs[i] = [0; 7];
                self.keys[i] = 0;
                out.contexts_removed += 1;
            }
            if self.keys[i] != 0 {
                set_errors(&mut self.recs[i], 0);
            }
        }
        // Records no head reaches any more (their head gave way) are cleared.
        for i in 0..self.recs.len() {
            if self.keys[i] != 0
                && !is_head(&self.recs[i])
                && touched[i / 64] & (1 << (i % 64)) == 0
            {
                if !is_node(&self.recs[i]) {
                    self.links -= len(&self.recs[i]) as u64;
                }
                self.recs[i] = [0; 7];
                self.keys[i] = 0;
            }
        }
    }
}

/// The table: 8 partitions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    parts: Vec<Part>,
    scratch: Vec<Vec<(u64, u32, Score)>>,
}

impl Table {
    /// A table of about `bytes` bytes (at least 8 buckets per partition).
    pub fn with_bytes(bytes: u64) -> Table {
        let records = (bytes / RECORD_BYTES) as usize / PARTS;
        Table {
            parts: (0..PARTS)
                .map(|_| Part::new(records.max(WAYS * 8)))
                .collect(),
            scratch: vec![Vec::new(); PARTS],
        }
    }

    /// Bytes the table holds (fixed).
    pub fn bytes(&self) -> u64 {
        self.parts
            .iter()
            .map(|p| p.recs.len() as u64 * RECORD_BYTES)
            .sum()
    }

    /// Records per partition.
    pub fn records_per_part(&self) -> usize {
        self.parts[0].recs.len()
    }

    fn part(&self, key: u64) -> (&Part, u64) {
        let key = normal(key);
        (&self.parts[part_of(key)], key)
    }

    /// Whether the context has a record.
    pub fn contains(&self, key: u64) -> bool {
        let (p, k) = self.part(key);
        p.slot(k).is_some()
    }

    /// The links of a small context (None when absent or when it has branched).
    pub fn leaf_links(&self, key: u64) -> Option<Links> {
        let (p, k) = self.part(key);
        let r = &p.recs[p.slot(k)?];
        if is_node(r) {
            return None;
        }
        Some(Links {
            items: (0..len(r)).map(|j| (id_at(r, j), score_at(r, j))).collect(),
        })
    }

    /// The strongest unit of a context.
    pub fn best(&self, key: u64) -> Option<u32> {
        let (p, k) = self.part(key);
        p.best_of(p.slot(k)?).map(|b| b.0)
    }

    /// Total count and distinct units, without the excluded (None: no context).
    pub fn totals(&self, key: u64, excluded: &[u32]) -> Option<(u64, u64)> {
        let (p, k) = self.part(key);
        p.totals(k, excluded)
    }

    /// The interval (low, count) of a unit among the non-excluded ones.
    pub fn locate(&self, key: u64, id: u32, excluded: &[u32]) -> Option<(u64, u64)> {
        let (p, k) = self.part(key);
        p.locate(k, id, excluded)
    }

    /// The unit at `target` among the non-excluded ones: (id, low, count).
    pub fn seek(&self, key: u64, target: u64, excluded: &[u32]) -> Option<(u32, u64, u64)> {
        let (p, k) = self.part(key);
        p.seek(k, target, excluded)
    }

    /// Every unit of a context with its count.
    pub fn all_links(&self, key: u64) -> Vec<(u32, u64)> {
        let (p, k) = self.part(key);
        let mut out = Vec::new();
        p.all_links(k, &mut out);
        out
    }

    /// One observation (see the module documentation).
    pub fn observe(&mut self, key: u64, id: u32, scar: ScarCheck<'_>) -> bool {
        self.observe_inherit(key, id, Score::INITIAL, scar)
    }

    /// One observation; a new context starts its first link at `init` (inheritance, 0.9.7).
    pub fn observe_inherit(&mut self, key: u64, id: u32, init: Score, scar: ScarCheck<'_>) -> bool {
        let key = normal(key);
        self.parts[part_of(key)].observe(key, id, init, scar)
    }

    /// Many observations, each partition by its own thread, in the order given: the same
    /// result as [`Table::observe`] one by one.
    pub fn observe_all(&mut self, obs: &[(u64, u32, Score)], scar: ScarCheck<'_>, threads: bool) {
        let mut per = std::mem::take(&mut self.scratch);
        per.iter_mut().for_each(Vec::clear);
        for &(k, id, init) in obs {
            let k = normal(k);
            per[part_of(k)].push((k, id, init));
        }
        if threads {
            std::thread::scope(|s| {
                for (p, list) in self.parts.iter_mut().zip(&per) {
                    s.spawn(move || {
                        for &(k, id, init) in list {
                            p.observe(k, id, init, scar);
                        }
                    });
                }
            });
        } else {
            for (p, list) in self.parts.iter_mut().zip(&per) {
                for &(k, id, init) in list {
                    p.observe(k, id, init, scar);
                }
            }
        }
        per.iter_mut().for_each(Vec::clear);
        self.scratch = per;
    }

    /// Sleep over every context; `mark(context key, unit)` for every deleted link.
    pub fn sleep(&mut self, mark: &mut dyn FnMut(u64, u32), out: &mut crate::mind::Sleep) {
        for p in &mut self.parts {
            p.sleep(mark, out);
        }
    }

    /// Links in the table.
    pub fn link_count(&self) -> u64 {
        self.parts.iter().map(|p| p.links).sum()
    }

    /// Records given way for room since the table was made.
    pub fn evicted(&self) -> u64 {
        self.parts.iter().map(|p| p.evicted).sum()
    }

    /// The scores of every leaf (for the statistics).
    pub fn records(&self) -> impl Iterator<Item = (u64, Vec<Score>)> + '_ {
        self.parts.iter().flat_map(|p| {
            p.recs
                .iter()
                .filter(|r| r[0] != 0 && !is_node(r))
                .map(|r| (r[0], (0..len(r)).map(|k| score_at(r, k)).collect()))
        })
    }

    /// Contexts (heads) in the table.
    pub fn occupied(&self) -> u64 {
        self.parts
            .iter()
            .map(|p| p.recs.iter().filter(|r| r[0] != 0 && is_head(r)).count() as u64)
            .sum()
    }

    /// The table as words: records per partition; per partition: records given way, the
    /// doorkeeper (length and words), every occupied record with its index, then `u64::MAX`.
    pub fn write(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(&(self.records_per_part() as u64).to_le_bytes())?;
        for p in &self.parts {
            w.write_all(&p.evicted.to_le_bytes())?;
            w.write_all(&p.door_set.to_le_bytes())?;
            w.write_all(&(p.door.len() as u64).to_le_bytes())?;
            for x in &p.door {
                w.write_all(&x.to_le_bytes())?;
            }
            for (i, r) in p.recs.iter().enumerate() {
                if r[0] != 0 {
                    w.write_all(&(i as u64).to_le_bytes())?;
                    for x in r {
                        w.write_all(&x.to_le_bytes())?;
                    }
                }
            }
            w.write_all(&u64::MAX.to_le_bytes())?;
        }
        Ok(())
    }

    /// A table from [`Table::write`]; `next` reads one little-endian word.
    pub fn read(next: &mut dyn FnMut() -> Option<u64>, max_id: u32) -> Option<Table> {
        let per = usize::try_from(next()?).ok()?;
        if per < WAYS || !per.is_multiple_of(WAYS) || per > (1 << 34) {
            return None;
        }
        let mut t = Table {
            parts: (0..PARTS).map(|_| Part::new(per)).collect(),
            scratch: vec![Vec::new(); PARTS],
        };
        for p in &mut t.parts {
            p.evicted = next()?;
            p.door_set = next()?;
            let n = usize::try_from(next()?).ok()?;
            if n != p.door.len() {
                return None;
            }
            for x in &mut p.door {
                *x = next()?;
            }
            loop {
                let i = next()?;
                if i == u64::MAX {
                    break;
                }
                let i = usize::try_from(i).ok().filter(|&i| i < p.recs.len())?;
                let mut r = [0u64; 7];
                for x in &mut r {
                    *x = next()?;
                }
                if r[0] == 0 || len(&r) > WAYS {
                    return None;
                }
                if !is_node(&r) {
                    if (0..len(&r)).any(|k| id_at(&r, k) >= max_id) {
                        return None;
                    }
                    p.links += len(&r) as u64;
                }
                p.keys[i] = r[0];
                p.recs[i] = r;
            }
        }
        Some(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const NO: ScarCheck<'static> = &|_, _| false;

    fn seen_twice(t: &mut Table, key: u64, id: u32) {
        t.observe(key, id, NO);
        t.observe(key, id, NO);
    }

    #[test]
    fn the_doorkeeper_lets_in_the_second_sighting() {
        let mut t = Table::with_bytes(1 << 20);
        assert!(!t.observe(77, 1, NO));
        assert!(!t.contains(77));
        assert!(t.observe(77, 1, NO));
        assert!(t.contains(77));
    }

    #[test]
    fn a_large_context_branches_and_still_counts_exactly() {
        let mut t = Table::with_bytes(1 << 22);
        let key = 0x1234_5678_9abc_def1;
        seen_twice(&mut t, key, 0);
        let mut counts = vec![1u64; 1];
        for id in 1..3000u32 {
            t.observe(key, id, NO);
            counts.push(1);
        }
        for _ in 0..10 {
            t.observe(key, 7, NO);
            counts[7] += 1;
        }
        let (tot, d) = t.totals(key, &[]).unwrap();
        assert_eq!(d, 3000);
        assert_eq!(tot, counts.iter().sum::<u64>());
        assert_eq!(t.best(key), Some(7));
        // Every unit is found where the intervals say, and the intervals tile [0, total).
        let mut seen = vec![false; tot as usize];
        for id in 0..3000u32 {
            let (low, c) = t.locate(key, id, &[]).unwrap();
            assert_eq!(c, counts[id as usize]);
            for x in low..low + c {
                assert!(!seen[x as usize]);
                seen[x as usize] = true;
                assert_eq!(t.seek(key, x, &[]).map(|s| s.0), Some(id));
            }
        }
        assert!(seen.iter().all(|&s| s));
        // With exclusions, the same tiling over what is left.
        let ex = [5u32, 7, 2999];
        let (tot2, d2) = t.totals(key, &ex).unwrap();
        assert_eq!(d2, 2997);
        assert_eq!(tot2, tot - 1 - 11 - 1);
        let mut low_sum = 0;
        for id in (0..3000u32).filter(|i| !ex.contains(i)) {
            let (low, c) = t.locate(key, id, &ex).unwrap();
            assert_eq!(t.seek(key, low, &ex).map(|s| s.0), Some(id));
            low_sum += c;
        }
        assert_eq!(low_sum, tot2);
        assert_eq!(t.all_links(key).len(), 3000);
    }

    #[test]
    fn sleep_keeps_trees_consistent() {
        let mut t = Table::with_bytes(1 << 22);
        let key = 99;
        seen_twice(&mut t, key, 0);
        for id in 1..500u32 {
            for _ in 0..(1 + id % 3) {
                t.observe(key, id, NO);
            }
        }
        let mut s = crate::mind::Sleep::default();
        t.sleep(&mut |_, _| {}, &mut s);
        t.sleep(&mut |_, _| {}, &mut s);
        let (tot, d) = t.totals(key, &[]).unwrap();
        let all = t.all_links(key);
        assert_eq!(d, all.len() as u64);
        assert_eq!(tot, all.iter().map(|x| x.1).sum::<u64>());
        assert!(s.deleted > 0);
    }

    proptest! {
        #[test]
        fn parallel_equals_serial(obs in proptest::collection::vec((0u64..300, 0u32..40), 0..3000)) {
            let obs: Vec<(u64, u32, Score)> = obs
                .into_iter()
                .map(|(k, id)| (mix64(k % 30), id, Score::new(2 + (id % 3) as u8)))
                .collect();
            let scar = |k: u64, id: u32| (k ^ u64::from(id)).is_multiple_of(23);
            let mut a = Table::with_bytes(1 << 16);
            let mut b = a.clone();
            for &(k, id, init) in &obs {
                a.observe_inherit(k, id, init, &scar);
            }
            b.observe_all(&obs, &scar, true);
            prop_assert!(a == b);
            let mut bytes = Vec::new();
            a.write(&mut bytes).unwrap();
            let mut it = bytes.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()));
            let back = Table::read(&mut || it.next(), 40).unwrap();
            prop_assert!(back == a);
        }
    }
}
