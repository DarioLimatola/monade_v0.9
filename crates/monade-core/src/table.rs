//! The table of contexts: fixed arenas addressed by the hash of the context (structure v8:
//! the address is the identity), in 8 partitions that learn in parallel.
//!
//! - **Fixed memory.** Allocated once, never grows. A record lives in a bucket of 8 chosen by
//!   its key (keys in a column of their own: a bucket's keys are one cache line); when the
//!   bucket is full the weakest record gives way, with every record below it, and the context
//!   above forgets it (0.9.8: totals and distinct units stay exact, no orphan is left).
//! - **Small contexts** are one record: up to 8 links (unit id, score).
//! - **Single contexts are packed** (0.9.12): a context with one link takes one of the 8
//!   places of a *pack*, a record shared by 8 such contexts of its bucket (unit id, score, and a
//!   15-bit fingerprint of the key instead of the key: 7 bits in the key column, 8 in the
//!   record). At its second unit the context gets a record of its own; a sleep packs a context
//!   left with one link again. Most contexts have one link: they took 56 bytes, now 7.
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
//! - **Sleep keeps what it learned** (0.9.7): sleep never lowers a score. It tidies (the
//!   unreliable contexts of decision 2C, records no context reaches, totals rebuilt) and
//!   deletes links only when memory needs it: when more than [`FILL_HIGH`] of a partition's
//!   records are in use, a threshold rises from the lowest score until deleting every link up to
//!   it brings the use down to [`FILL_LOW`]; with room it deletes no link. A deleted link leaves
//!   a scar, and a scarred link comes back at its second sighting (the doorkeeper's rule).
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
pub const RECORD_BYTES: u64 = 56;
/// Use of a partition (records in use, in thousandths) above which sleep deletes (Proposed).
pub const FILL_HIGH: u64 = 900;
/// Use of a partition (in thousandths) a sleep under pressure brings it down to (Proposed).
pub const FILL_LOW: u64 = 750;

/// One record: key; 4 words (leaf: 8 ids; node: 8 child totals); 1 word (leaf: 8 scores;
/// head node: distinct units | strongest unit << 32); 1 word (length, errors, flags, and for a
/// child its parent: the digit it hangs from and the parent's index + 1, 0 if unknown).
type Rec = [u64; 6];

const PART_MASK: u64 = 7 << 61;
const NODE: u64 = 1 << 16;
const HEAD: u64 = 1 << 17;
/// The bits of word 6 below the parent link: length, errors, flags.
const OWN: u64 = (1 << 18) - 1;
const UP_DIGIT: u32 = 18;
const UP_INDEX: u32 = 24;
/// The key column of a pack: bit 0 clear (every key has it set), bit 1 set, and from bit 8 the
/// high fingerprints of its 8 places, 7 bits each (0: the place is free).
const PACK: u64 = 2;

fn is_pack(k: u64) -> bool {
    k & 1 == 0 && k != 0
}
/// The fingerprint of a key in a pack: 7 bits in the key column (never 0), 8 in the record.
/// Taken from a mix of the key (the bucket already spends the key's own bits), with the
/// place of the context in any pack of its bucket (fixed: one place to compare per pack).
fn fingerprint(key: u64) -> (u64, u64, usize) {
    let h = mix64(key ^ 0x6a09_e667_f3bc_c909);
    (1 + h % 127, (h >> 8) & 0xff, ((h >> 16) & 7) as usize)
}
fn pack_hi(w: u64, e: usize) -> u64 {
    (w >> (8 + 7 * e)) & 0x7f
}
fn set_pack_hi(w: &mut u64, e: usize, v: u64) {
    let shift = 8 + 7 * e;
    *w = (*w & !(0x7f << shift)) | (v << shift);
}
fn pack_lo(r: &Rec, e: usize) -> u64 {
    (r[5] >> (8 * e)) & 0xff
}
fn set_pack_lo(r: &mut Rec, e: usize, v: u64) {
    let shift = 8 * e;
    r[5] = (r[5] & !(0xff << shift)) | (v << shift);
}
/// The places of a pack in use.
fn pack_places(w: u64) -> impl Iterator<Item = usize> {
    (0..WAYS).filter(move |&e| pack_hi(w, e) != 0)
}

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
    ((tag(id) >> (3 * level)) & 7) as usize
}

/// The mix of a unit whose octal digits are its digits at each depth (see [`digit`]); the
/// octal mixer codes a unit along its bits, lowest first ([`Branch`]).
pub(crate) fn tag(id: u32) -> u64 {
    mix64(u64::from(id) ^ 0xa5a5_5a5a_c3c3_3c3c)
}

fn part_of(key: u64) -> usize {
    (key >> 61) as usize
}

fn len(r: &Rec) -> usize {
    (r[5] & 0xff) as usize
}
fn set_len(r: &mut Rec, n: usize) {
    r[5] = (r[5] & !0xff) | n as u64;
}
fn id_at(r: &Rec, k: usize) -> u32 {
    (r[k / 2] >> (32 * (k % 2))) as u32
}
fn set_id(r: &mut Rec, k: usize, id: u32) {
    let shift = 32 * (k % 2);
    let w = &mut r[k / 2];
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
    Score::new((r[4] >> (8 * k)) as u8)
}
fn set_score(r: &mut Rec, k: usize, s: Score) {
    let shift = 8 * k;
    r[4] = (r[4] & !(0xffu64 << shift)) | (u64::from(s.get()) << shift);
}
fn errors(r: &Rec) -> u8 {
    (r[5] >> 8) as u8
}
fn set_errors(r: &mut Rec, e: u8) {
    r[5] = (r[5] & !0xff00) | (u64::from(e) << 8);
}
/// Links a child record to its parent (record index, digit), so that when the child gives
/// way the parent's totals can forget it (0.9.8).
fn set_parent(r: &mut Rec, parent: usize, digit: usize) {
    r[5] = (r[5] & OWN) | ((digit as u64) << UP_DIGIT) | ((parent as u64 + 1) << UP_INDEX);
}
fn parent_of(r: &Rec) -> Option<(usize, usize)> {
    let up = r[5] >> UP_INDEX;
    (up != 0).then(|| ((up - 1) as usize, ((r[5] >> UP_DIGIT) & 7) as usize))
}
fn is_node(r: &Rec) -> bool {
    r[5] & NODE != 0
}
fn is_head(r: &Rec) -> bool {
    r[5] & HEAD != 0
}
fn node_distinct(r: &Rec) -> u64 {
    r[4] & 0xffff_ffff
}
fn node_best(r: &Rec) -> u32 {
    (r[4] >> 32) as u32
}
fn set_node_info(r: &mut Rec, distinct: u64, best: u32) {
    r[4] = (distinct.min(u64::from(u32::MAX))) | (u64::from(best) << 32);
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

/// The units excluded from one prediction (exclusion as in PPM): a set, each unit once, in
/// the order they were excluded. Every unit id has a mark: the prediction that excluded it; the
/// marks of an earlier prediction are below the current one, so clearing costs nothing and
/// membership one read. (0.9.8: a context that lists a unit twice, possible after records gave
/// way, no longer adds it twice: the dictionary and the branched contexts subtract each unit once.)
#[derive(Clone, Debug)]
pub struct Excluded {
    list: Vec<u32>,
    mark: Vec<u32>,
    now: u32,
}

impl Default for Excluded {
    fn default() -> Self {
        Excluded::new()
    }
}

impl Excluded {
    /// No unit excluded.
    pub fn new() -> Excluded {
        Excluded {
            list: Vec::new(),
            mark: Vec::new(),
            now: 1,
        }
    }

    /// Forgets every excluded unit (a new prediction).
    pub fn clear(&mut self) {
        self.list.clear();
        if self.now == u32::MAX {
            self.mark.iter_mut().for_each(|m| *m = 0);
            self.now = 0;
        }
        self.now += 1;
    }

    /// Adds `id`, unless it is already excluded.
    pub(crate) fn add(&mut self, id: u32) {
        let i = id as usize;
        if i >= self.mark.len() {
            self.mark.resize(i + 1, 0);
        }
        if self.mark[i] != self.now {
            self.mark[i] = self.now;
            self.list.push(id);
        }
    }

    /// Whether `id` is excluded.
    pub fn contains(&self, id: u32) -> bool {
        self.mark.get(id as usize) == Some(&self.now)
    }

    /// Units excluded (each once).
    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// Whether no unit is excluded.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// The excluded units, in the order they were excluded.
    pub fn iter(&self) -> impl Iterator<Item = &u32> + '_ {
        self.list.iter()
    }
}

/// One context as a prediction sees it: gathered once by [`Table::view`], then read by
/// [`Table::locate`], [`Table::seek`] and [`Table::exclude`] while the table and the excluded
/// units do not change. Reused from context to context (its buffers stay allocated).
#[derive(Clone, Debug, Default)]
pub struct View {
    part: usize,
    head: usize,
    visit: bool,
    units: u64,
    links: Vec<(u32, u64)>,
    present: Vec<(u64, u64)>,
    work: Vec<(u32, u64, usize)>,
}

impl View {
    /// Distinct units of the context, exclusions apart.
    pub fn units(&self) -> u64 {
        self.units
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
            recs: vec![[0u64; 6]; n],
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

    /// Whether a link deleted by a sleep (a scar) is kept out: the first sighting after its
    /// deletion only marks the doorkeeper, from the second on it comes back (the same rule as
    /// a new context). Without scars the doorkeeper is not touched.
    fn scarred(&mut self, key: u64, id: u32, scar: ScarCheck<'_>) -> bool {
        scar(key, id) && !self.admit(key ^ mix64(u64::from(id) ^ 0x2545_f491_4f6c_dd1d))
    }

    /// A free record for `key`, never one of `pinned` (the path being written); `up` is the
    /// parent of a child record (index, digit), `None` for a head.
    fn take(&mut self, key: u64, pinned: &[usize], up: Option<(usize, usize)>) -> Option<usize> {
        let b = self.base(key);
        let i = (b..b + WAYS).find(|&i| self.keys[i] == 0).or_else(|| {
            (b..b + WAYS)
                .filter(|i| !pinned.contains(i))
                .min_by_key(|&i| (self.strength_at(i), i))
        })?;
        if self.keys[i] != 0 {
            self.give_way(i);
        }
        self.recs[i] = [0; 6];
        self.keys[i] = key;
        if let Some((p, d)) = up {
            set_parent(&mut self.recs[i], p, d);
        }
        Some(i)
    }

    /// The record `i` gives way, with every record below it, and its ancestors forget its
    /// links: their totals and the distinct units of the head (0.9.8; before, they kept
    /// counting them, "ghost" totals, until a sleep). The parent link is trusted only if the
    /// parent is a node whose child at that digit is this very key.
    fn give_way(&mut self, i: usize) {
        if is_pack(self.keys[i]) {
            self.links -= pack_places(self.keys[i]).count() as u64;
            self.evicted += 1;
            self.keys[i] = 0;
            self.recs[i] = [0; 6];
            return;
        }
        let (key, up) = (self.keys[i], parent_of(&self.recs[i]));
        let (t, d) = self.drop_tree(i);
        self.forget(up, key, t, d);
    }

    /// The ancestors of the record `key` (from its parent `up`) forget `t` of their totals, and
    /// the head `d` distinct units.
    fn forget(&mut self, mut up: Option<(usize, usize)>, mut key: u64, t: u64, d: u64) {
        for _ in 0..=DEPTH {
            let Some((p, digit)) = up else { break };
            let Some(&r) = self.recs.get(p) else { break };
            if self.keys[p] == 0 || !is_node(&r) || child(self.keys[p], digit) != key {
                break;
            }
            add_total(
                &mut self.recs[p],
                digit,
                -(t.min(u64::from(u32::MAX)) as i64),
            );
            if is_head(&r) {
                let distinct = node_distinct(&r).saturating_sub(d);
                set_node_info(&mut self.recs[p], distinct, node_best(&r));
                break;
            }
            (key, up) = (self.keys[p], parent_of(&r));
        }
    }

    /// Clears the record `i` and, if it is a node, every record below it (0.9.8). A subtree
    /// left behind (an orphan) would be found again when the same key branches anew, with links
    /// its parent's totals do not count: intervals past the total, the code broken.
    /// Returns the total and the number of the links cleared.
    fn drop_tree(&mut self, i: usize) -> (u64, u64) {
        let (r, key) = (self.recs[i], self.keys[i]);
        self.recs[i] = [0; 6];
        self.keys[i] = 0;
        self.evicted += 1;
        if !is_node(&r) {
            self.links -= len(&r) as u64;
            return (leaf_total(&r), len(&r) as u64);
        }
        let (mut t, mut d) = (0, 0);
        for s in 0..8 {
            if let Some(c) = self.slot(child(key, s)) {
                let (ct, cd) = self.drop_tree(c);
                t += ct;
                d += cd;
            }
        }
        (t, d)
    }

    /// How much record `i` is worth keeping: a leaf its strongest score, a node its total (at
    /// most 254), a pack its strongest context (as a leaf: the same measure).
    fn strength_at(&self, i: usize) -> u64 {
        let w = self.keys[i];
        if !is_pack(w) {
            return strength(&self.recs[i]);
        }
        let r = &self.recs[i];
        pack_places(w)
            .map(|e| u64::from(score_at(r, e).get()))
            .max()
            .unwrap_or(0)
    }

    /// The place (pack, place) of a single context.
    fn single(&self, key: u64) -> Option<(usize, usize)> {
        let b = self.base(key);
        let (hi, lo, e) = fingerprint(key);
        (b..b + WAYS)
            .find(|&i| {
                is_pack(self.keys[i])
                    && pack_hi(self.keys[i], e) == hi
                    && pack_lo(&self.recs[i], e) == lo
            })
            .map(|i| (i, e))
    }

    /// The unit and score of the single context at (pack, place).
    fn single_link(&self, (i, e): (usize, usize)) -> (u32, Score) {
        (id_at(&self.recs[i], e), score_at(&self.recs[i], e))
    }

    /// Frees a place of a pack; an empty pack frees its record.
    fn clear_single(&mut self, i: usize, e: usize) {
        set_pack_hi(&mut self.keys[i], e, 0);
        let r = &mut self.recs[i];
        set_id(r, e, 0);
        set_score(r, e, Score::VOID);
        set_pack_lo(r, e, 0);
        if pack_places(self.keys[i]).next().is_none() {
            self.keys[i] = 0;
            self.recs[i] = [0; 6];
        }
    }

    /// A new single context in its bucket, at its place (see [`fingerprint`]): the place free
    /// in a pack, else a free record made a pack, else the weakest single at that place gives
    /// way if no record is weaker, else the weakest record gives way to a new pack. False only
    /// if no record can be taken.
    fn put_single(&mut self, key: u64, id: u32, s: Score) -> bool {
        let b = self.base(key);
        let (hi, lo, e) = fingerprint(key);
        let free = (b..b + WAYS).find(|&i| is_pack(self.keys[i]) && pack_hi(self.keys[i], e) == 0);
        let i = match free {
            Some(i) => i,
            None if (b..b + WAYS).any(|i| self.keys[i] == 0) => {
                let i = (b..b + WAYS).find(|&i| self.keys[i] == 0).unwrap_or(b);
                self.keys[i] = PACK;
                self.recs[i] = [0; 6];
                i
            }
            None => {
                let weakest = (b..b + WAYS)
                    .filter(|&i| is_pack(self.keys[i]))
                    .min_by_key(|&i| (score_at(&self.recs[i], e), i));
                let record = (b..b + WAYS)
                    .filter(|&i| !is_pack(self.keys[i]))
                    .map(|i| self.strength_at(i))
                    .min();
                let gives_way = |i: usize| u64::from(score_at(&self.recs[i], e).get());
                match weakest {
                    Some(i) if record.is_none_or(|r| gives_way(i) <= r) => {
                        self.clear_single(i, e);
                        self.links -= 1;
                        self.evicted += 1;
                        if self.keys[i] == 0 {
                            self.keys[i] = PACK;
                        }
                        i
                    }
                    _ => {
                        let Some(i) = self.take(PACK, &[], None) else {
                            return false;
                        };
                        i
                    }
                }
            }
        };
        set_pack_hi(&mut self.keys[i], e, hi);
        let r = &mut self.recs[i];
        set_pack_lo(r, e, lo);
        set_id(r, e, id);
        set_score(r, e, s);
        self.links += 1;
        true
    }

    /// One observation of a single context: the same unit is rewarded; a second unit gives
    /// the context a record of its own (two links, one error: its strongest unit did not come).
    fn observe_single(
        &mut self,
        key: u64,
        (i, e): (usize, usize),
        id: u32,
        scar: ScarCheck<'_>,
    ) -> bool {
        let (old, mut s) = self.single_link((i, e));
        if old == id {
            if s >= Score::MAX_LEARNED {
                s = Score::new(1 + (s.get() - 1) / 2);
            }
            s.reward();
            set_score(&mut self.recs[i], e, s);
            return false;
        }
        if self.scarred(key, id, scar) {
            return false;
        }
        let Some(h) = self.take(key, &[i], None) else {
            return false;
        };
        self.clear_single(i, e);
        let r = &mut self.recs[h];
        r[5] |= HEAD;
        set_len(r, 2);
        set_id(r, 0, old);
        set_score(r, 0, s);
        set_id(r, 1, id);
        set_score(r, 1, Score::INITIAL);
        set_errors(r, 1);
        self.links += 1;
        true
    }

    /// The strongest unit of a context and its count.
    fn best_of(&self, head: usize) -> Option<(u32, u64)> {
        let r = &self.recs[head];
        if is_node(r) {
            let b = node_best(r);
            return self.count_of(self.keys[head], b).map(|c| (b, c));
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
            i = self.slot(child(self.keys[i], digit(id, level)))?;
        }
        None
    }

    /// One observation: `id` followed the context `key`. Returns whether a link was added.
    fn observe(&mut self, key: u64, id: u32, init: Score, scar: ScarCheck<'_>) -> bool {
        let Some(head) = self.slot(key) else {
            if let Some(at) = self.single(key) {
                return self.observe_single(key, at, id, scar);
            }
            if self.scarred(key, id, scar) || !self.admit(key) {
                return false;
            }
            return self.put_single(key, id, init);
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
            let ck = child(self.keys[i], d);
            i = match self.slot(ck) {
                Some(c) => c,
                None => {
                    if self.scarred(key, id, scar) {
                        return false;
                    }
                    let pinned: Vec<usize> = path.iter().map(|p| p.0).collect();
                    let Some(c) = self.take(ck, &pinned, path.last().copied()) else {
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
                if self.scarred(key, id, scar) {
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
            let mine = self.count_of(self.keys[head], id).unwrap_or(0);
            let theirs = self.count_of(self.keys[head], best).unwrap_or(0);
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
        let (old, old_key) = (self.recs[leaf], self.keys[leaf]);
        let was_head = leaf == head;
        let best_before = if was_head {
            self.best_of(head).map(|b| b.0)
        } else {
            None
        };
        let distinct_before = if was_head { len(&old) as u64 } else { 0 };
        // A leaf has no children: a record at a child key is an orphan of an earlier life of this
        // key (a mind saved by 0.9.7 may hold some until its next sleep).
        for d in 0..8 {
            if let Some(c) = self.slot(child(old_key, d)) {
                self.drop_tree(c);
            }
        }
        // The leaf becomes a node (a head keeps its distinct units and strongest unit).
        let mut node = [0, 0, 0, 0, 0, old[5] & !0xff];
        node[5] |= NODE;
        self.recs[leaf] = node;
        if was_head {
            set_node_info(
                &mut self.recs[leaf],
                distinct_before,
                best_before.unwrap_or(id),
            );
        }
        self.links -= len(&old) as u64;
        let mut pinned: Vec<usize> = path.iter().map(|p| p.0).collect();
        pinned.push(leaf);
        for k in 0..len(&old) {
            let (lid, s) = (id_at(&old, k), score_at(&old, k));
            let d = digit(lid, level);
            let ck = child(old_key, d);
            let placed = match self.slot(ck) {
                Some(c) => Some(c),
                None => self.take(ck, &pinned, Some((leaf, d))),
            };
            match placed {
                Some(c) if len(&self.recs[c]) < WAYS => {
                    let r = &mut self.recs[c];
                    let n = len(r);
                    set_id(r, n, lid);
                    set_score(r, n, s);
                    set_len(r, n + 1);
                    self.links += 1;
                    add_total(&mut self.recs[leaf], d, count(s) as i64);
                }
                // No room (every way of the bucket on the path): the link is lost, and the
                // context above forgets it (this node never counted it).
                _ if was_head => {
                    let r = self.recs[leaf];
                    let distinct = node_distinct(&r).saturating_sub(1);
                    set_node_info(&mut self.recs[leaf], distinct, node_best(&r));
                }
                _ => self.forget(parent_of(&self.recs[leaf]), old_key, count(s), 1),
            }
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
            let ck = child(self.keys[i], d);
            i = match self.slot(ck) {
                Some(c) => c,
                None => {
                    let pinned: Vec<usize> = path.iter().map(|p| p.0).collect();
                    let Some(c) = self.take(ck, &pinned, path.last().copied()) else {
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
    fn visit(&self, r: &Rec, excluded: &Excluded) -> bool {
        node_distinct(r) <= 4 * excluded.len() as u64
    }

    /// Gathers the context `key` into `v` once for a prediction; returns its total count and
    /// distinct units without the excluded ones. A leaf, or a branched context with many
    /// exclusions, keeps every unit (code order); a branched one keeps the excluded units present.
    fn view(&self, key: u64, ex: &Excluded, v: &mut View) -> Option<(u64, u64)> {
        v.links.clear();
        v.present.clear();
        let Some(head) = self.slot(key) else {
            let (id, s) = self.single_link(self.single(key)?);
            v.head = 0;
            v.units = 1;
            v.visit = true;
            v.links.push((id, count(s)));
            let free = !ex.contains(id);
            return Some((if free { count(s) } else { 0 }, u64::from(free)));
        };
        let r = &self.recs[head];
        v.head = head;
        v.units = if is_node(r) {
            node_distinct(r)
        } else {
            len(r) as u64
        };
        v.visit = !is_node(r) || (!ex.is_empty() && self.visit(r, ex));
        if v.visit {
            let links = &mut v.links;
            self.each_link(head, &mut |lid, c| {
                links.push((lid, c));
                false
            });
            let (mut t, mut d) = (0, 0);
            for &(lid, c) in &v.links {
                if !ex.contains(lid) {
                    t += c;
                    d += 1;
                }
            }
            return Some((t, d));
        }
        let mut t: u64 = (0..8).map(|k| total_at(r, k)).sum();
        let mut d = node_distinct(r);
        // The excluded units are looked up as by `count_of`, but level by level: the lookups
        // of one level do not depend on each other, so the memory serves them together.
        v.work.clear();
        v.work.extend(ex.iter().map(|&e| (e, tag(e), head)));
        for level in 0..=DEPTH {
            let mut kept = 0;
            for j in 0..v.work.len() {
                let (e, g, i) = v.work[j];
                let r = &self.recs[i];
                if !is_node(r) {
                    if let Some(k) = (0..len(r)).find(|&k| id_at(r, k) == e) {
                        let c = count(score_at(r, k));
                        v.present.push((g, c));
                        t = t.saturating_sub(c);
                        d = d.saturating_sub(1);
                    }
                } else if let Some(c) =
                    self.slot(child(self.keys[i], ((g >> (3 * level)) & 7) as usize))
                {
                    v.work[kept] = (e, g, c);
                    kept += 1;
                }
            }
            v.work.truncate(kept);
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
                if let Some(c) = self.slot(child(self.keys[i], d)) {
                    if self.each_link(c, f) {
                        return true;
                    }
                }
            }
            return false;
        }
        (0..len(r)).any(|k| f(id_at(r, k), count(score_at(r, k))))
    }

    /// The child totals of node `r` at `level` under the digits `prefix` (3 bits each, the
    /// first lowest), without the excluded units present below them.
    fn adjusted(r: &Rec, level: usize, prefix: u64, present: &[(u64, u64)]) -> [u64; 8] {
        let mask = (1u64 << (3 * level)) - 1;
        let mut sub = [0u64; 8];
        for &(t, c) in present {
            if t & mask == prefix {
                sub[((t >> (3 * level)) & 7) as usize] += c;
            }
        }
        core::array::from_fn(|s| total_at(r, s).saturating_sub(sub[s]))
    }

    /// The first unit of the leaf `r`, among the non-excluded, for which `hit(id, low, count)`;
    /// `low` starts at `low`.
    fn scan(
        r: &Rec,
        mut low: u64,
        ex: &Excluded,
        hit: impl Fn(u32, u64, u64) -> bool,
    ) -> Option<(u32, u64, u64)> {
        for k in 0..len(r) {
            let lid = id_at(r, k);
            if ex.contains(lid) {
                continue;
            }
            let c = count(score_at(r, k));
            if hit(lid, low, c) {
                return Some((lid, low, c));
            }
            low += c;
        }
        None
    }

    /// The first unit of a gathered context, among the non-excluded, for which
    /// `hit(id, low, count)`; a branched one is descended choosing the child with `pick`.
    fn find(
        &self,
        v: &View,
        ex: &Excluded,
        hit: impl Fn(u32, u64, u64) -> bool,
        pick: impl Fn(&[u64; 8], usize, u64) -> Option<usize>,
    ) -> Option<(u32, u64, u64)> {
        if v.visit {
            let mut low = 0u64;
            for &(lid, c) in &v.links {
                if ex.contains(lid) {
                    continue;
                }
                if hit(lid, low, c) {
                    return Some((lid, low, c));
                }
                low += c;
            }
            return None;
        }
        let (mut i, mut low, mut prefix) = (v.head, 0u64, 0u64);
        for level in 0..=DEPTH {
            let r = &self.recs[i];
            if !is_node(r) {
                return Self::scan(r, low, ex, hit);
            }
            let totals = Self::adjusted(r, level, prefix, &v.present);
            let s = pick(&totals, level, low)?;
            low += totals[..s].iter().sum::<u64>();
            prefix |= (s as u64) << (3 * level);
            i = self.slot(child(self.keys[i], s))?;
        }
        None
    }

    /// The interval of `id` among the non-excluded units of a gathered context: (low, count).
    fn locate(&self, v: &View, id: u32, ex: &Excluded) -> Option<(u64, u64)> {
        self.find(
            v,
            ex,
            |lid, _, _| lid == id,
            |_, level, _| Some(digit(id, level)),
        )
        .map(|(_, low, c)| (low, c))
    }

    /// The unit at `target` among the non-excluded units of a gathered context: (id, low, count).
    fn seek(&self, v: &View, target: u64, ex: &Excluded) -> Option<(u32, u64, u64)> {
        self.find(
            v,
            ex,
            |_, low, c| target < low + c,
            |totals, _, low| {
                let mut low = low;
                for (s, &t) in totals.iter().enumerate() {
                    if target < low + t {
                        return Some(s);
                    }
                    low += t;
                }
                None
            },
        )
    }

    /// Adds every unit of a gathered context to the excluded ones.
    fn exclude(&self, v: &View, ex: &mut Excluded) {
        if v.visit {
            for &(lid, _) in &v.links {
                ex.add(lid);
            }
        } else {
            self.each_link(v.head, &mut |lid, _| {
                ex.add(lid);
                false
            });
        }
    }

    /// Every unit of a context with its count (all leaves; for prediction).
    fn all_links(&self, key: u64, out: &mut Vec<(u32, u64)>) {
        let Some(i) = self.slot(key) else {
            if let Some(at) = self.single(key) {
                let (id, s) = self.single_link(at);
                out.push((id, count(s)));
            }
            return;
        };
        let r = &self.recs[i];
        if is_node(r) {
            for d in 0..8 {
                if total_at(r, d) > 0 {
                    self.all_links(child(self.keys[i], d), out);
                }
            }
        } else {
            out.extend((0..len(r)).map(|k| (id_at(r, k), count(score_at(r, k)))));
        }
    }

    /// Sleep of one tree: the links of score `threshold` or less are deleted (each leaves a
    /// scar through `mark`), the others keep their score; totals, distinct units and the
    /// strongest unit are rebuilt. Returns (total, distinct, best).
    fn sleep_tree(
        &mut self,
        i: usize,
        head_key: u64,
        threshold: u8,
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
                let ck = child(self.keys[i], s);
                let (ct, cd, cb) = match self.slot(ck) {
                    Some(c) => {
                        let x = self.sleep_tree(c, head_key, threshold, touched, mark, out);
                        if self.keys[c] != 0 {
                            // The parent link, also for a mind saved before 0.9.8.
                            set_parent(&mut self.recs[c], i, s);
                        }
                        x
                    }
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
                self.recs[i] = [0; 6];
                self.keys[i] = 0;
                return (0, 0, None);
            }
            if is_head(&r) {
                set_node_info(&mut node, d, best.map_or(0, |b| b.0));
            }
            self.recs[i] = node;
            return (t, d, best);
        }
        let n = len(&r);
        let mut kept = [0, 0, 0, 0, 0, r[5] & !0xff];
        let mut m = 0;
        let mut best: Option<(u32, u64)> = None;
        for k in 0..n {
            let s = score_at(&r, k);
            if s.get() <= threshold && !s.is_foundational() {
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
            self.recs[i] = [0; 6];
            self.keys[i] = 0;
            return (0, 0, None);
        }
        set_len(&mut kept, m);
        let t = leaf_total(&kept);
        self.recs[i] = kept;
        (t, m as u64, best)
    }

    /// Sleep of a pack: its single contexts of score `threshold` or less are deleted (no scar:
    /// a pack keeps no key; the context comes back at its second sighting, the doorkeeper's
    /// rule for a new context).
    fn sleep_pack(&mut self, i: usize, threshold: u8, out: &mut crate::mind::Sleep) {
        for e in pack_places(self.keys[i]).collect::<Vec<_>>() {
            let s = score_at(&self.recs[i], e);
            if s.get() <= threshold && !s.is_foundational() {
                out.deleted += 1;
                out.packed_deleted += 1;
                out.contexts_removed += 1;
                self.links -= 1;
                self.clear_single(i, e);
            }
        }
    }

    fn clear_tree(&mut self, i: usize, out: &mut crate::mind::Sleep) {
        let r = self.recs[i];
        if is_node(&r) {
            for s in 0..8 {
                if let Some(c) = self.slot(child(self.keys[i], s)) {
                    self.clear_tree(c, out);
                }
            }
        } else {
            out.deleted += len(&r) as u64;
            self.links -= len(&r) as u64;
        }
        self.recs[i] = [0; 6];
        self.keys[i] = 0;
    }

    /// Records in use.
    fn used(&self) -> u64 {
        self.keys.iter().filter(|&&k| k != 0).count() as u64
    }

    /// The threshold of a sleep: 0 (nothing to delete) while at most [`FILL_HIGH`] of the
    /// records are in use; above it, the lowest score such that deleting every link up to it
    /// brings the use down to [`FILL_LOW`]. It counts only the leaves it would empty (nodes
    /// and contexts emptied with them free more), so the use ends at or below the low mark.
    fn threshold(&self) -> u8 {
        let n = self.recs.len() as u64;
        let used = self.used();
        if used * 1000 <= n * FILL_HIGH {
            return 0;
        }
        // A pack is freed as a leaf: when its strongest context goes.
        let need = used - n * FILL_LOW / 1000;
        let mut leaves = [0u64; 256];
        for i in 0..self.recs.len() {
            let k = self.keys[i];
            if is_pack(k) || (k != 0 && !is_node(&self.recs[i])) {
                leaves[self.strength_at(i) as usize] += 1;
            }
        }
        let mut freed = leaves[0];
        for t in 1..=Score::MAX_LEARNED.get() {
            freed += leaves[usize::from(t)];
            if freed >= need {
                return t;
            }
        }
        Score::MAX_LEARNED.get()
    }

    /// Sleep of a partition: first a sweep that deletes no link of a reliable context
    /// (unreliable contexts and unreachable records go, totals are rebuilt); then, only if
    /// memory needs it, a second sweep deletes the links up to the threshold.
    fn sleep(&mut self, mark: &mut dyn FnMut(u64, u32), out: &mut crate::mind::Sleep) {
        out.records += self.recs.len() as u64;
        out.used_before += self.used();
        out.links_before += self.links;
        self.sweep(0, mark, out);
        let threshold = self.threshold();
        if threshold > 0 {
            self.sweep(threshold, mark, out);
            out.threshold = out.threshold.max(threshold);
        }
        out.used_after += self.used();
    }

    /// One pass over every context: unreliable contexts (decision 2C) and records no context
    /// reaches are removed, every tree goes through [`Part::sleep_tree`].
    fn sweep(
        &mut self,
        threshold: u8,
        mark: &mut dyn FnMut(u64, u32),
        out: &mut crate::mind::Sleep,
    ) {
        let mut touched = vec![0u64; self.recs.len().div_ceil(64)];
        for i in 0..self.recs.len() {
            if is_pack(self.keys[i]) {
                self.sleep_pack(i, threshold, out);
                continue;
            }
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
                out.unreliable += 1;
                continue;
            }
            self.sleep_tree(i, self.keys[i], threshold, &mut touched, mark, out);
            if self.keys[i] == 0 {
                out.contexts_removed += 1;
            } else if !is_node(&self.recs[i]) && len(&self.recs[i]) == 1 {
                // A context left with one link is packed again.
                let (key, r) = (self.keys[i], self.recs[i]);
                self.keys[i] = 0;
                self.recs[i] = [0; 6];
                self.links -= 1;
                self.put_single(key, id_at(&r, 0), score_at(&r, 0));
            } else if !is_node(&self.recs[i]) || (0..8).any(|k| total_at(&self.recs[i], k) > 0) {
                set_errors(&mut self.recs[i], 0);
            } else {
                // A branched context left without links.
                self.recs[i] = [0; 6];
                self.keys[i] = 0;
                out.contexts_removed += 1;
            }
        }
        // Records no head reaches any more (their head gave way) are cleared.
        for i in 0..self.recs.len() {
            if self.keys[i] != 0
                && !is_pack(self.keys[i])
                && !is_head(&self.recs[i])
                && touched[i / 64] & (1 << (i % 64)) == 0
            {
                if !is_node(&self.recs[i]) {
                    self.links -= len(&self.recs[i]) as u64;
                }
                self.recs[i] = [0; 6];
                self.keys[i] = 0;
            }
        }
    }
}

/// The shape of a table ([`Table::shape`]).
///
/// ```
/// use monade_core::table::Table;
/// let sh = Table::with_bytes(1 << 20).shape();
/// assert_eq!(sh.used, 0);
/// assert!(sh.records > 0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    /// Records of the table (fixed).
    pub records: u64,
    /// Records in use.
    pub used: u64,
    /// Heads: one per context.
    pub heads: u64,
    /// Nodes of branched contexts (8 totals each).
    pub nodes: u64,
    /// Leaves by their number of links, 0 … 8.
    pub leaf_len: [u64; WAYS + 1],
    /// Heads that are leaves with one link: contexts that ever saw one unit (0.9.12, the
    /// measure for a compact arena of single links).
    pub single_heads: u64,
    /// Packs: records shared by up to 8 single contexts (0.9.12).
    pub packs: u64,
    /// Single contexts in packs (counted in `heads`, not in `leaf_len`).
    pub packed: u64,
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
        p.slot(k).is_some() || p.single(k).is_some()
    }

    /// The strongest unit of a context.
    pub fn best(&self, key: u64) -> Option<u32> {
        let (p, k) = self.part(key);
        match p.slot(k) {
            Some(h) => p.best_of(h).map(|b| b.0),
            None => p.single(k).map(|at| p.single_link(at).0),
        }
    }

    /// Gathers the context `key` into `v` for one prediction; returns its total count and
    /// distinct units without the excluded (None: no context).
    pub fn view(&self, key: u64, ex: &Excluded, v: &mut View) -> Option<(u64, u64)> {
        let (p, k) = self.part(key);
        v.part = part_of(k);
        p.view(k, ex, v)
    }

    /// The interval (low, count) of a unit among the non-excluded ones of a gathered context.
    pub fn locate(&self, v: &View, id: u32, ex: &Excluded) -> Option<(u64, u64)> {
        self.parts[v.part].locate(v, id, ex)
    }

    /// The unit at `target` among the non-excluded ones of a gathered context: (id, low, count).
    pub fn seek(&self, v: &View, target: u64, ex: &Excluded) -> Option<(u32, u64, u64)> {
        self.parts[v.part].seek(v, target, ex)
    }

    /// Adds every unit of a gathered context to the excluded ones.
    pub fn exclude(&self, v: &View, ex: &mut Excluded) {
        self.parts[v.part].exclude(v, ex);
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

    /// Sleep over every partition (the rule is in the module documentation): no score is
    /// lowered; links are deleted only in a partition filled above [`FILL_HIGH`], and
    /// `mark(context key, unit)` is called for each of them (not for the links of unreliable
    /// contexts, decision 2C).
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
            p.keys
                .iter()
                .zip(&p.recs)
                .filter(|(k, r)| **k != 0 && (is_pack(**k) || !is_node(r)))
                .flat_map(|(&k, r)| -> Vec<(u64, Vec<Score>)> {
                    if is_pack(k) {
                        pack_places(k)
                            .map(|e| (k ^ (e as u64) << 3, vec![score_at(r, e)]))
                            .collect()
                    } else {
                        vec![(k, (0..len(r)).map(|j| score_at(r, j)).collect())]
                    }
                })
        })
    }

    /// The shape of the table, for the memory census (0.9.11, phase 0): records, records in
    /// use, heads (contexts), nodes, and leaves by number of links.
    pub fn shape(&self) -> Shape {
        let mut sh = Shape::default();
        for p in &self.parts {
            sh.records += p.recs.len() as u64;
            for (key, r) in p.keys.iter().zip(&p.recs) {
                if *key == 0 {
                    continue;
                }
                sh.used += 1;
                if is_pack(*key) {
                    let n = pack_places(*key).count() as u64;
                    sh.packs += 1;
                    sh.packed += n;
                    sh.heads += n;
                    continue;
                }
                sh.heads += u64::from(is_head(r));
                if is_node(r) {
                    sh.nodes += 1;
                } else {
                    sh.leaf_len[len(r).min(WAYS)] += 1;
                    sh.single_heads += u64::from(is_head(r) && len(r) == 1);
                }
            }
        }
        sh
    }

    /// Contexts (heads) in the table.
    pub fn occupied(&self) -> u64 {
        self.parts
            .iter()
            .map(|p| {
                p.keys
                    .iter()
                    .zip(&p.recs)
                    .map(|(&k, r)| {
                        if is_pack(k) {
                            pack_places(k).count() as u64
                        } else {
                            u64::from(k != 0 && is_head(r))
                        }
                    })
                    .sum::<u64>()
            })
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
            // Each record as before 0.9.11: its key, then its words (the format is unchanged).
            for (i, (key, r)) in p.keys.iter().zip(&p.recs).enumerate() {
                if *key != 0 {
                    w.write_all(&(i as u64).to_le_bytes())?;
                    w.write_all(&key.to_le_bytes())?;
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
                let key = next()?;
                let mut r = [0u64; 6];
                for x in &mut r {
                    *x = next()?;
                }
                if is_pack(key) {
                    let live: Vec<usize> = pack_places(key).collect();
                    let ok = key & 0xff == PACK
                        && (0..WAYS).all(|e| {
                            (pack_hi(key, e) != 0) == score_at(&r, e).is_alive()
                                && (live.contains(&e) || (id_at(&r, e) == 0 && pack_lo(&r, e) == 0))
                        })
                        && live.iter().all(|&e| id_at(&r, e) < max_id);
                    if !ok {
                        return None;
                    }
                    p.links += live.len() as u64;
                    p.keys[i] = key;
                    p.recs[i] = r;
                    continue;
                }
                if key == 0 || len(&r) > WAYS {
                    return None;
                }
                if !is_node(&r) {
                    if (0..len(&r)).any(|k| id_at(&r, k) >= max_id) {
                        return None;
                    }
                    p.links += len(&r) as u64;
                }
                p.keys[i] = key;
                p.recs[i] = r;
            }
        }
        Some(t)
    }
}

/// One context walked down along the bits of a unit's tag, lowest first (the octal mixer,
/// 0.9.8): the context's units that share the bits read so far. A branched context is walked
/// by its nodes (the 8 child totals give the counts of every prefix inside a digit), a leaf by
/// its units. Gathered by [`Table::branch`], read by [`Table::split`], moved by
/// [`Table::advance`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Branch {
    part: usize,
    rec: usize,
    level: usize,
    node: bool,
    n: usize,
    units: [(u64, u64); WAYS],
    total: u64,
    distinct: u64,
}

impl Branch {
    /// The total count and the distinct units of the whole context (as gathered).
    pub fn summary(&self) -> (u64, u64) {
        (self.total, self.distinct)
    }
}

impl Table {
    /// The context `key` at the root of its walk (None: no context).
    pub fn branch(&self, key: u64) -> Option<Branch> {
        let (p, k) = self.part(key);
        let mut b = Branch {
            part: part_of(k),
            ..Branch::default()
        };
        let Some(head) = p.slot(k) else {
            let (id, s) = p.single_link(p.single(k)?);
            b.n = 1;
            b.units[0] = (tag(id), count(s));
            b.total = count(s);
            b.distinct = 1;
            return Some(b);
        };
        let r = &p.recs[head];
        if is_node(r) {
            b.node = true;
            b.rec = head;
            b.total = (0..8).map(|s| total_at(r, s)).sum();
            b.distinct = node_distinct(r);
        } else {
            Self::load_leaf(&mut b, r);
            b.total = b.units[..b.n].iter().map(|u| u.1).sum();
            b.distinct = b.n as u64;
        }
        Some(b)
    }

    fn load_leaf(b: &mut Branch, r: &Rec) {
        b.node = false;
        b.n = len(r);
        for k in 0..b.n {
            b.units[k] = (tag(id_at(r, k)), count(score_at(r, k)));
        }
    }

    /// The counts of the units under the current prefix (`prefix`: the tag bits `0 … j-1`)
    /// whose bit `j` is 0 and 1, and whether exactly one unit is left (a leaf only).
    pub fn split(&self, b: &Branch, j: usize, prefix: u64) -> (u64, u64, bool) {
        let (mut n0, mut n1) = (0u64, 0u64);
        if b.node {
            let r = &self.parts[b.part].recs[b.rec];
            let bit = j - 3 * b.level;
            let low = (1usize << bit) - 1;
            let want = (prefix >> (3 * b.level)) as usize & low;
            for d in (0..8).filter(|d| d & low == want) {
                if (d >> bit) & 1 == 0 {
                    n0 += total_at(r, d);
                } else {
                    n1 += total_at(r, d);
                }
            }
            return (n0, n1, false);
        }
        for &(t, c) in &b.units[..b.n] {
            if (t >> j) & 1 == 0 {
                n0 += c;
            } else {
                n1 += c;
            }
        }
        (n0, n1, b.n == 1)
    }

    /// Moves the walk past bit `j` (`prefix`: the tag bits `0 … j`); false when no unit is left.
    pub fn advance(&self, b: &mut Branch, j: usize, prefix: u64) -> bool {
        if !b.node {
            let y = (prefix >> j) & 1;
            let mut m = 0;
            for k in 0..b.n {
                if (b.units[k].0 >> j) & 1 == y {
                    b.units[m] = b.units[k];
                    m += 1;
                }
            }
            b.n = m;
            return m > 0;
        }
        if j != 3 * b.level + 2 {
            return true;
        }
        let p = &self.parts[b.part];
        let d = ((prefix >> (3 * b.level)) & 7) as usize;
        let Some(c) = p.slot(child(p.keys[b.rec], d)) else {
            b.n = 0;
            b.node = false;
            return false;
        };
        let r = &p.recs[c];
        if is_node(r) {
            b.rec = c;
            b.level += 1;
        } else {
            Self::load_leaf(b, r);
        }
        b.node || b.n > 0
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

    /// The excluded units `ids`.
    fn excluded(ids: &[u32]) -> Excluded {
        let mut ex = Excluded::new();
        ids.iter().for_each(|&id| ex.add(id));
        ex
    }

    fn totals(t: &Table, key: u64, ids: &[u32]) -> Option<(u64, u64)> {
        t.view(key, &excluded(ids), &mut View::default())
    }

    fn locate(t: &Table, key: u64, id: u32, ids: &[u32]) -> Option<(u64, u64)> {
        let (ex, mut v) = (excluded(ids), View::default());
        t.view(key, &ex, &mut v)?;
        t.locate(&v, id, &ex)
    }

    fn seek(t: &Table, key: u64, target: u64, ids: &[u32]) -> Option<(u32, u64, u64)> {
        let (ex, mut v) = (excluded(ids), View::default());
        t.view(key, &ex, &mut v)?;
        t.seek(&v, target, &ex)
    }

    /// The reference of 0.9.7: totals, interval and seek with a sorted list of excluded units,
    /// every context walked again for each question.
    mod reference {
        use super::super::*;

        fn visit(r: &Rec, excluded: &[u32]) -> bool {
            node_distinct(r) <= 4 * excluded.len() as u64
        }

        pub fn totals(p: &Part, key: u64, excluded: &[u32]) -> Option<(u64, u64)> {
            let Some(head) = p.slot(key) else {
                let (id, s) = p.single_link(p.single(key)?);
                let free = excluded.binary_search(&id).is_err();
                return Some((if free { count(s) } else { 0 }, u64::from(free)));
            };
            let r = &p.recs[head];
            if !is_node(r) || (!excluded.is_empty() && visit(r, excluded)) {
                let (mut t, mut d) = (0, 0);
                p.each_link(head, &mut |lid, c| {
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
                if let Some(c) = p.count_of(key, e) {
                    t = t.saturating_sub(c);
                    d = d.saturating_sub(1);
                }
            }
            Some((t, d))
        }

        fn adjusted(r: &Rec, s: usize, prefix: &[usize], ex: &[(u32, u64)]) -> u64 {
            let level = prefix.len();
            let mut t = total_at(r, s);
            for &(e, c) in ex {
                if digit(e, level) == s && prefix.iter().enumerate().all(|(l, &p)| digit(e, l) == p)
                {
                    t = t.saturating_sub(c);
                }
            }
            t
        }

        /// `target`: Ok(id) locates a unit, Err(x) seeks the unit at x.
        pub fn find(
            p: &Part,
            key: u64,
            target: Result<u32, u64>,
            excluded: &[u32],
        ) -> Option<(u32, u64, u64)> {
            let hit = |lid: u32, low: u64, c: u64| match target {
                Ok(id) => lid == id,
                Err(x) => x < low + c,
            };
            let Some(mut i) = p.slot(key) else {
                let (id, s) = p.single_link(p.single(key)?);
                let c = count(s);
                return (excluded.binary_search(&id).is_err() && hit(id, 0, c))
                    .then_some((id, 0, c));
            };
            if !is_node(&p.recs[i]) || (!excluded.is_empty() && visit(&p.recs[i], excluded)) {
                let (mut low, mut out) = (0u64, None);
                p.each_link(i, &mut |lid, c| {
                    if excluded.binary_search(&lid).is_ok() {
                        return false;
                    }
                    if hit(lid, low, c) {
                        out = Some((lid, low, c));
                        return true;
                    }
                    low += c;
                    false
                });
                return out;
            }
            let ex: Vec<(u32, u64)> = excluded
                .iter()
                .filter_map(|&e| p.count_of(key, e).map(|c| (e, c)))
                .collect();
            let mut low = 0u64;
            let mut prefix: Vec<usize> = Vec::new();
            for _ in 0..=DEPTH {
                let r = &p.recs[i];
                if !is_node(r) {
                    for k in 0..len(r) {
                        let lid = id_at(r, k);
                        if excluded.binary_search(&lid).is_ok() {
                            continue;
                        }
                        let c = count(score_at(r, k));
                        if hit(lid, low, c) {
                            return Some((lid, low, c));
                        }
                        low += c;
                    }
                    return None;
                }
                let mut chosen = None;
                for s in 0..8 {
                    let t = adjusted(r, s, &prefix, &ex);
                    let stop = match target {
                        Ok(id) => digit(id, prefix.len()) == s,
                        Err(x) => x < low + t,
                    };
                    if stop {
                        chosen = Some(s);
                        break;
                    }
                    low += t;
                }
                let s = chosen?;
                prefix.push(s);
                i = p.slot(child(p.keys[i], s))?;
            }
            None
        }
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
    fn a_single_context_is_packed_then_gets_a_record_and_is_packed_again() {
        let mut t = Table::with_bytes(1 << 20);
        seen_twice(&mut t, 77, 1);
        t.observe(77, 1, NO);
        assert_eq!(
            t.all_links(77),
            vec![(1, count(Score::new(Score::INITIAL.get() + 1)))]
        );
        assert_eq!(t.shape().packed, 1);
        // A second unit: a record of its own, the first link kept.
        assert!(t.observe(77, 2, NO));
        assert_eq!((t.shape().packed, t.link_count()), (0, 2));
        assert_eq!(t.all_links(77)[0].0, 1);
        // Control: a context never seen twice is nowhere.
        assert!(!t.contains(78));
        let mut bytes = Vec::new();
        t.write(&mut bytes).unwrap();
        let mut words = bytes
            .chunks(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()));
        assert_eq!(Table::read(&mut || words.next(), 10), Some(t));
    }

    /// Phantoms (0.9.12): a context never seen found in a pack because its fingerprint (15
    /// bits, one place per pack) matches. Expected per probe: the packs of its bucket / 32 512,
    /// at most 8 / 32 512; 100 000 probes in a table of full packs: at most 24.6 on average, so
    /// more than 60 fails (Poisson: under 10^-9). Control: with the 7 bits of the key column
    /// alone, the same probes find hundreds.
    #[test]
    fn phantoms_of_packed_contexts_stay_rare() {
        let mut t = Table::with_bytes(1 << 18);
        let mut shadow = std::collections::HashSet::new();
        for i in 0..40_000u64 {
            let k = normal(mix64(i));
            seen_twice(&mut t, k, (i % 50) as u32);
            shadow.insert(k);
        }
        let sh = t.shape();
        assert!(sh.packed * 2 > sh.heads, "{sh:?}");
        let (mut phantoms, mut seven_bits) = (0u64, 0u64);
        for i in 1_000_000..1_100_000u64 {
            let k = normal(mix64(i));
            assert!(!shadow.contains(&k));
            phantoms += u64::from(t.contains(k));
            let p = &t.parts[part_of(k)];
            let (hi, _, e) = fingerprint(k);
            let b = p.base(k);
            seven_bits +=
                u64::from((b..b + WAYS).any(|i| is_pack(p.keys[i]) && pack_hi(p.keys[i], e) == hi));
        }
        assert!(phantoms <= 60, "{phantoms}");
        assert!(seven_bits > 60, "{seven_bits}");
    }

    #[test]
    fn the_census_counts_heads_with_one_link() {
        let mut t = Table::with_bytes(1 << 20);
        for _ in 0..2 {
            t.observe(77, 1, NO);
            t.observe(99, 1, NO);
        }
        t.observe(99, 2, NO);
        let sh = t.shape();
        // 77 is packed, 99 has a record of its own with two links.
        assert_eq!(
            (sh.heads, sh.packs, sh.packed, sh.single_heads),
            (2, 1, 1, 0)
        );
        assert_eq!(sh.leaf_len[1..3], [0, 1]);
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
        let (tot, d) = totals(&t, key, &[]).unwrap();
        assert_eq!(d, 3000);
        assert_eq!(tot, counts.iter().sum::<u64>());
        assert_eq!(t.best(key), Some(7));
        // Every unit is found where the intervals say, and the intervals tile [0, total).
        let mut seen = vec![false; tot as usize];
        for id in 0..3000u32 {
            let (low, c) = locate(&t, key, id, &[]).unwrap();
            assert_eq!(c, counts[id as usize]);
            for x in low..low + c {
                assert!(!seen[x as usize]);
                seen[x as usize] = true;
                assert_eq!(seek(&t, key, x, &[]).map(|s| s.0), Some(id));
            }
        }
        assert!(seen.iter().all(|&s| s));
        // With exclusions, the same tiling over what is left.
        let ex = [5u32, 7, 2999];
        let (tot2, d2) = totals(&t, key, &ex).unwrap();
        assert_eq!(d2, 2997);
        assert_eq!(tot2, tot - 1 - 11 - 1);
        let mut low_sum = 0;
        for id in (0..3000u32).filter(|i| !ex.contains(i)) {
            let (low, c) = locate(&t, key, id, &ex).unwrap();
            assert_eq!(seek(&t, key, low, &ex).map(|s| s.0), Some(id));
            low_sum += c;
        }
        assert_eq!(low_sum, tot2);
        assert_eq!(t.all_links(key).len(), 3000);
    }

    /// Every context of `keys` in the table has exact totals, distinct count and strongest unit.
    fn consistent(t: &Table, keys: &[u64]) -> bool {
        keys.iter().all(|&k| {
            let Some((tot, d)) = totals(t, k, &[]) else {
                return true;
            };
            let all = t.all_links(k);
            let top = all.iter().map(|x| x.1).max().unwrap_or(0);
            let best = t
                .best(k)
                .and_then(|b| all.iter().find(|x| x.0 == b))
                .map(|x| x.1);
            d == all.len() as u64
                && tot == all.iter().map(|x| x.1).sum::<u64>()
                && best == Some(top)
        })
    }

    /// The table of `sleep_under_pressure`: one large context (key 99, 300 units seen 1 to 3
    /// times) and 400 small ones, all in partition 0 of a table of 128 records per partition.
    fn crowded() -> (Table, Vec<u64>) {
        let mut t = Table::with_bytes(1 << 16);
        let key = 99;
        seen_twice(&mut t, key, 0);
        for id in 1..300u32 {
            for _ in 0..(1 + id % 3) {
                t.observe(key, id, NO);
            }
        }
        let mut keys = vec![key];
        for j in 0..400u64 {
            let k = 1000 + 2 * j;
            for n in 0..(2 + j % 4) {
                t.observe(k, (j % 7 + n % 2) as u32, NO);
            }
            keys.push(k);
        }
        (t, keys)
    }

    #[test]
    fn sleep_with_room_deletes_nothing() {
        let mut t = Table::with_bytes(1 << 22);
        let (_, keys) = crowded();
        for &k in &keys {
            seen_twice(&mut t, k, (k % 5) as u32);
            t.observe(k, 9, NO);
        }
        let before: Vec<_> = t.records().collect();
        let mut s = crate::mind::Sleep::default();
        t.sleep(&mut |_, _| panic!("no link is deleted with room"), &mut s);
        assert_eq!((s.deleted, s.threshold, s.contexts_removed), (0, 0, 0));
        assert_eq!(s.used_before, s.used_after);
        // Every link kept with its score (control: a sleep under pressure changes them, below).
        assert_eq!(t.records().collect::<Vec<_>>(), before);
        assert!(consistent(&t, &keys));
    }

    #[test]
    fn sleep_under_pressure_deletes_the_weakest_until_there_is_room() {
        let (mut t, keys) = crowded();
        let before: Vec<_> = t.records().collect();
        let mut s = crate::mind::Sleep::default();
        let mut marked = Vec::new();
        t.sleep(&mut |k, id| marked.push((k, id)), &mut s);
        // Partition 0 was full: above the high mark before, at or below the low mark after.
        let per = t.records_per_part() as u64;
        assert!(s.used_before * 1000 > per * FILL_HIGH, "{s:?}");
        assert!(s.threshold >= Score::INITIAL.get(), "{s:?}");
        assert!(s.used_after * 1000 <= per * FILL_LOW, "{s:?}");
        assert_eq!(s.unreliable, 0);
        assert!(s.deleted > 0 && marked.len() as u64 + s.packed_deleted == s.deleted);
        assert_eq!(t.link_count(), s.links_before - s.deleted);
        // What is left is above the threshold; the check is not empty: before the sleep some
        // links were at or below it (the control that must fail).
        let above = |r: &[(u64, Vec<Score>)]| {
            r.iter()
                .all(|(_, sc)| sc.iter().all(|x| x.get() > s.threshold))
        };
        assert!(above(&t.records().collect::<Vec<_>>()));
        assert!(!above(&before));
        assert!(consistent(&t, &keys));
        // A second sleep finds room and deletes nothing.
        let mut s2 = crate::mind::Sleep::default();
        t.sleep(&mut |_, _| {}, &mut s2);
        assert_eq!((s2.deleted, s2.threshold), (0, 0));
    }

    #[test]
    fn a_scarred_link_comes_back_at_its_second_sighting() {
        let mut t = Table::with_bytes(1 << 20);
        seen_twice(&mut t, 77, 1);
        let scar: ScarCheck<'_> = &|k, id| k == normal(77) && id == 2;
        // Control: an unscarred unit enters a known context at once.
        assert!(t.observe(77, 3, scar));
        assert!(!t.observe(77, 2, scar));
        assert!(t.all_links(77).iter().all(|x| x.0 != 2));
        assert!(t.observe(77, 2, scar));
        assert!(t.all_links(77).iter().any(|x| x.0 == 2));
    }

    #[test]
    fn excluded_is_a_set_and_survives_the_last_stamp() {
        let mut ex = Excluded::new();
        ex.clear();
        [5u32, 9, 5].iter().for_each(|&i| ex.add(i));
        // Each unit once (0.9.7 kept the second 5 of one context).
        assert_eq!(ex.len(), 2);
        [5u32, 7].iter().for_each(|&i| ex.add(i));
        assert_eq!(ex.iter().copied().collect::<Vec<_>>(), [5, 9, 7]);
        assert!(ex.contains(7) && !ex.contains(6) && !ex.contains(1 << 30));
        // The last stamp: clearing wraps around and forgets every mark.
        ex.now = u32::MAX;
        ex.mark[9] = u32::MAX;
        assert!(ex.contains(9) && !ex.contains(5));
        ex.clear();
        assert!(ex.is_empty() && !ex.contains(9) && !ex.contains(5));
        ex.add(5);
        assert!(ex.contains(5) && !ex.contains(9) && ex.len() == 1);
    }

    /// Units whose tags share their first `digits` octal digits with unit 0's (deep splits).
    fn deep_ids(digits: usize, n: usize) -> Vec<u32> {
        let mask = (1u64 << (3 * digits)) - 1;
        let want = tag(0) & mask;
        (0u32..)
            .filter(|&i| tag(i) & mask == want)
            .take(n)
            .collect()
    }

    /// The coding of context `key` with the excluded units `ids` is valid: every unit the
    /// encoder can locate has an interval inside the total, and the decoder seeking any point
    /// of that interval finds the same unit and interval (so decode(encode(x)) == x).
    /// Returns the waste: the part of the total no unit can be coded in (ghost mass), and the
    /// distinct units counted but not coded.
    fn coding_is_valid(t: &Table, key: u64, ids: &[u32]) -> Result<(u64, u64), String> {
        coding_is_valid_ex(t, key, &excluded(ids))
    }

    /// [`coding_is_valid`] with the exclusions already built (an [`Excluded`] holds a mark per
    /// unit id up to the largest: deep ids are near 2^20, so building it at every check costs
    /// megabytes of zeroing).
    fn coding_is_valid_ex(t: &Table, key: u64, ex: &Excluded) -> Result<(u64, u64), String> {
        let mut v = View::default();
        let Some((tot, d)) = t.view(key, ex, &mut v) else {
            return Ok((0, 0));
        };
        let mut units: Vec<u32> = t.all_links(key).into_iter().map(|x| x.0).collect();
        units.sort_unstable();
        units.dedup();
        let mut coded = Vec::new();
        for &u in units.iter().filter(|u| !ex.contains(**u)) {
            let Some((low, c)) = t.locate(&v, u, ex) else {
                continue; // The encoder escapes: valid.
            };
            if c == 0 || low + c > tot {
                return Err(format!(
                    "unit {u}: [{low}, {}) outside total {tot}",
                    low + c
                ));
            }
            for x in [low, low + c / 2, low + c - 1] {
                if t.seek(&v, x, ex) != Some((u, low, c)) {
                    return Err(format!(
                        "unit {u} [{low}, {}): seek({x}) = {:?}",
                        low + c,
                        t.seek(&v, x, ex)
                    ));
                }
            }
            coded.push((low, c));
        }
        coded.sort_unstable();
        if coded.windows(2).any(|w| w[0].0 + w[0].1 > w[1].0) {
            return Err(format!("overlapping intervals {coded:?}"));
        }
        if d == 0 && tot > 0 {
            return Err(format!("total {tot} without units"));
        }
        let waste = tot - coded.iter().map(|x| x.1).sum::<u64>();
        Ok((waste, d - (coded.len() as u64).min(d)))
    }

    /// [`coding_is_valid`], and no ghost (0.9.8): the total and the distinct units are exactly
    /// those of the links.
    fn coding_is_exact(t: &Table, key: u64, ids: &[u32]) -> Result<(), String> {
        coding_is_exact_ex(t, key, &excluded(ids))
    }

    /// [`coding_is_exact`] with the exclusions already built.
    fn coding_is_exact_ex(t: &Table, key: u64, ex: &Excluded) -> Result<(), String> {
        match coding_is_valid_ex(t, key, ex)? {
            (0, 0) => Ok(()),
            (w, d) => Err(format!("ghost: {w} of the total, {d} distinct units")),
        }
    }

    #[test]
    fn an_evicted_branched_context_leaves_no_orphans() {
        let mut t = Table::with_bytes(1 << 12);
        let a = 1u64 << 6;
        seen_twice(&mut t, a, 100);
        for id in 101..112u32 {
            t.observe(a, id, NO);
        }
        let ka = normal(a);
        let p = &t.parts[0];
        assert!(is_node(&p.recs[p.slot(ka).unwrap()]));
        // Strong contexts in the same bucket push the branched one out.
        let mut k = 2u64;
        while t.contains(a) {
            for _ in 0..40 {
                t.observe(k << 6, 7, NO);
            }
            k += 1;
        }
        // Nothing of it is left behind (0.9.7 left its children: 6 orphans here).
        assert!((0..8).all(|d| t.parts[0].slot(child(ka, d)).is_none()));
        // The context comes back and branches again: its intervals tile its total.
        for id in [100u32, 101, 102, 103, 200, 201, 202, 203, 204, 205] {
            t.observe(a, id, NO);
        }
        let p = &t.parts[0];
        assert!(is_node(&p.recs[p.slot(ka).unwrap()]));
        assert_eq!(coding_is_exact(&t, a, &[]), Ok(()));
        assert_eq!(coding_is_exact(&t, a, &[100, 201]), Ok(()));
        assert!(consistent(&t, &[a]));
    }

    /// Ghost totals (0.9.7: a record below a branched context gave way and its ancestors kept
    /// counting it until a sleep rebuilt the totals; at the dev bench 40 681 of 111 564 branched
    /// contexts had some). A long collision-heavy run: after every observation the coding is
    /// valid and every total is exact.
    #[test]
    fn records_that_give_way_leave_no_ghost_totals() {
        let mut t = Table::with_bytes(1 << 13);
        let mut ids = deep_ids(4, 32);
        ids.extend(0..32u32);
        let keys: Vec<u64> = (0..12u64).map(|k| (k + 1) << 6).collect();
        for n in 0..3000u64 {
            let r = mix64(n);
            let k = (r % 12) as usize;
            let id = if k >= 6 {
                ids[k]
            } else {
                ids[(r >> 8) as usize % ids.len()]
            };
            t.observe(keys[k], id, NO);
            for &key in &keys[..6] {
                assert_eq!(coding_is_exact(&t, key, &[]), Ok(()), "step {n}");
                assert_eq!(coding_is_exact(&t, key, &ids[..3]), Ok(()), "step {n}");
            }
        }
        // The control: records did give way, branched contexts among them.
        assert!(t.evicted() > 100, "{}", t.evicted());
    }

    /// Halving at 254: a unit that keeps coming halves the scores of its leaf; the totals above
    /// follow (a negative change), in a leaf context and in a branched one, deep or not.
    #[test]
    fn halving_at_254_keeps_totals_exact() {
        let mut t = Table::with_bytes(1 << 16);
        let deep = deep_ids(3, 20);
        let (leafy, branched) = (8u64, 16u64);
        seen_twice(&mut t, leafy, 1);
        seen_twice(&mut t, branched, deep[0]);
        for (n, &id) in deep.iter().enumerate() {
            t.observe(leafy, (n % 6) as u32 + 1, NO);
            t.observe(branched, id, NO);
        }
        let mut halvings = 0;
        for n in 0..1200u32 {
            for (key, id) in [(leafy, 1 + n % 2), (branched, deep[(n % 2) as usize])] {
                let before = t.all_links(key).iter().map(|x| x.1).max().unwrap_or(0);
                t.observe(key, id, NO);
                let after = t.all_links(key).iter().map(|x| x.1).max().unwrap_or(0);
                halvings += u32::from(after < before);
                assert!(t
                    .records()
                    .all(|(_, sc)| sc.iter().all(|s| (1..=254).contains(&s.get()))));
                for ex in [&[][..], &[1u32, deep[1]][..]] {
                    assert_eq!(coding_is_exact(&t, key, ex), Ok(()), "step {n}");
                }
            }
        }
        // The control: scores did reach 254 and halve, in both contexts.
        assert!(halvings >= 4, "{halvings}");
        assert!(consistent(&t, &[leafy, branched]));
    }

    /// Totals near the limit of a node's slots (u32): they saturate, never wrap, and the coding
    /// stays valid (the slack is wasted, never overlapped).
    #[test]
    fn totals_near_u32_saturate_and_stay_valid() {
        let mut t = Table::with_bytes(1 << 20);
        let key = 40u64;
        seen_twice(&mut t, key, 0);
        for id in 1..40u32 {
            t.observe(key, id, NO);
        }
        let k = normal(key);
        let p = &mut t.parts[part_of(k)];
        let head = p.slot(k).unwrap();
        assert!(is_node(&p.recs[head]));
        for d in 0..8 {
            if total_at(&p.recs[head], d) > 0 {
                set_id(&mut p.recs[head], d, u32::MAX - 2);
            }
        }
        // The slots saturate at both ends.
        let mut r: Rec = [0, 0, 0, 0, 0, NODE];
        set_id(&mut r, 0, u32::MAX - 2);
        add_total(&mut r, 0, i64::from(u32::MAX));
        add_total(&mut r, 1, -(1 << 40));
        assert_eq!((total_at(&r, 0), total_at(&r, 1)), (u64::from(u32::MAX), 0));
        for n in 0..300u32 {
            t.observe(key, n % 50, NO);
            let (tot, _) = totals(&t, key, &[]).unwrap();
            assert!(tot <= 8 * u64::from(u32::MAX));
            for ex in [&[][..], &[3u32, 4, 5][..]] {
                coding_is_valid(&t, key, ex).unwrap();
            }
        }
        // A sleep rebuilds the exact totals.
        t.sleep(&mut |_, _| {}, &mut crate::mind::Sleep::default());
        assert_eq!(coding_is_exact(&t, key, &[]), Ok(()));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]
        /// Collisions everywhere: a table of 64 to 256 records per partition, every context in
        /// partition 0 and its heads in one bucket, units that split deep (5 digits shared),
        /// overwrites and reinsertion. Contexts 0 to 5 read bursts of units (they branch, give
        /// way, come back and branch again); contexts 6 to 15 follow one unit, often (strong
        /// leaves that push trees out). After EVERY observation, the coding of every context is
        /// valid, with and without exclusions. (0.9.7 failed it: orphans of a tree that gave way,
        /// and a unit excluded twice.)
        #[test]
        fn coding_stays_valid_under_collisions(
            obs in proptest::collection::vec((0u64..16, 0usize..48, 0usize..12), 1..120),
            ex in proptest::collection::vec(0usize..48, 0..12),
            size in 12u32..15,
        ) {
            let mut t = Table::with_bytes(1 << size);
            let mut ids = deep_ids(5, 24);
            ids.extend(0..24u32);
            let keys: Vec<u64> = (0..16u64).map(|k| (k + 1) << 6).collect();
            let ex: Vec<u32> = ex.iter().map(|&i| ids[i]).collect();
            let sets = [excluded(&[]), excluded(&ex[..ex.len() / 2]), excluded(&ex)];
            for &(k, i, n) in &obs {
                for j in 0..=n {
                    let id = if k >= 6 { ids[k as usize] } else { ids[(i + j) % ids.len()] };
                    t.observe(keys[k as usize], id, NO);
                    for &key in &keys[..6] {
                        for e in &sets {
                            if let Err(m) = coding_is_exact_ex(&t, key, e) {
                                prop_assert!(false, "context {key}: {m}");
                            }
                        }
                    }
                }
            }
        }
    }

    proptest! {
        /// Gathering a context once answers exactly as the reference, which walks it again for
        /// every question, also in a small table where records give way (orphans, duplicates).
        #[test]
        fn view_equals_the_reference(
            obs in proptest::collection::vec((0u64..6, 0u32..400), 0..4000),
            ex in proptest::collection::vec(0u32..400, 0..300),
            probes in proptest::collection::vec(0u64..2000, 1..20),
        ) {
            let mut t = Table::with_bytes(1 << 15);
            for &(k, id) in &obs {
                t.observe(mix64(k), id ^ (k as u32 & 3), NO);
            }
            let mut sorted = ex.clone();
            sorted.sort_unstable();
            sorted.dedup();
            let ex = excluded(&ex);
            let mut v = View::default();
            for k in 0..6 {
                let (p, key) = t.part(mix64(k));
                let got = t.view(key, &ex, &mut v);
                prop_assert_eq!(got, reference::totals(p, key, &sorted));
                if got.is_none() {
                    continue;
                }
                for id in 0..400 {
                    prop_assert_eq!(
                        t.locate(&v, id, &ex),
                        reference::find(p, key, Ok(id), &sorted).map(|x| (x.1, x.2))
                    );
                }
                for &x in &probes {
                    prop_assert_eq!(t.seek(&v, x, &ex), reference::find(p, key, Err(x), &sorted));
                }
                let mut a = excluded(&sorted);
                t.exclude(&v, &mut a);
                let mut b = sorted.clone();
                let before = b.len();
                for (lid, _) in t.all_links(key) {
                    if b[..before].binary_search(&lid).is_err() {
                        b.push(lid);
                    }
                }
                let mut a: Vec<u32> = a.iter().copied().collect();
                a.sort_unstable();
                b.sort_unstable();
                b.dedup();
                prop_assert_eq!(a, b);
            }
        }

        /// Walking a context bit by bit gives, at every bit, the counts of the reference: every
        /// unit of the context with the bits read so far, split by the next bit.
        #[test]
        fn branch_equals_the_reference(
            obs in proptest::collection::vec((0u64..4, 0u32..3000), 0..3000),
            probe in 0u32..3000,
        ) {
            // Room enough that no record gives way (then the totals of a node can count links
            // lost with a child, and the reference below would not see them).
            let mut t = Table::with_bytes(1 << 23);
            for &(k, id) in &obs {
                t.observe(mix64(k), id, NO);
            }
            prop_assert_eq!(t.evicted(), 0);
            for k in 0..4 {
                let key = mix64(k);
                let Some(mut b) = t.branch(key) else { continue };
                let links = t.all_links(key);
                prop_assert_eq!(b.summary(), (links.iter().map(|l| l.1).sum(), links.len() as u64));
                let target = tag(probe);
                let mut alive = true;
                for j in 0..64 {
                    let prefix = target & ((1u64 << j) - 1);
                    let want = crate::oracle::prefix_split(&links, j, prefix);
                    if !alive {
                        prop_assert_eq!(want, (0, 0));
                        break;
                    }
                    let (n0, n1, single) = t.split(&b, j, prefix);
                    prop_assert_eq!((n0, n1), want);
                    if single {
                        prop_assert_eq!(links.iter().filter(|l| tag(l.0) & ((1u64 << j) - 1) == prefix).count(), 1);
                    }
                    alive = t.advance(&mut b, j, target & ((2u64 << j).wrapping_sub(1)));
                }
            }
        }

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

        #[test]
        fn sleep_keeps_the_rule(obs in proptest::collection::vec((0u64..2000, 0u32..60), 0..6000)) {
            let mut t = Table::with_bytes(1 << 16);
            // One partition (small keys), so the threshold reported is its own.
            for &(k, id) in &obs {
                t.observe(k % 600 * 2, id % (1 + (k % 50) as u32), NO);
            }
            let keys: Vec<u64> = (0..600u64).map(|k| k * 2).collect();
            let mut s = crate::mind::Sleep::default();
            t.sleep(&mut |_, _| {}, &mut s);
            prop_assert!(consistent(&t, &keys));
            prop_assert_eq!(t.link_count(), t.records().map(|r| r.1.len() as u64).sum::<u64>());
            let per = t.records_per_part() as u64;
            if s.threshold == 0 {
                // With room (after tidying), no link of a reliable context goes.
                prop_assert!(s.unreliable > 0 || s.deleted == 0);
            } else {
                prop_assert!(s.used_after * 1000 <= per * FILL_LOW);
                prop_assert!(t.records().all(|(_, sc)| sc.iter().all(|x| x.get() > s.threshold)));
            }
        }
    }
}
