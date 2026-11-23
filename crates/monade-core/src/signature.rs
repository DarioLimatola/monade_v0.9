//! Word signatures: plane 3 (the word) at recursion 2 (one 512-bit [`Block`]).
//!
//! Every unit of the dictionary gets a learned signature, by random indexing (as in
//! BEAGLE), with integers only:
//!
//! - every unit has a fixed 512-bit **index** vector, generated from the seed ([`index`]:
//!   the generated space, GEN, of the name `unit.` + the unit);
//! - for each occurrence of a unit `w`, the index of each neighbour at relative position `p`
//!   (`1 ≤ |p| ≤ window`) is turned by [`turn`]`(p)` bits ([`rotate`]; with
//!   [`Settings::positions`] off every turn is 0, a bag of neighbours) and added to the 512
//!   counters of `w`: +1 where its bit is set, −1 where it is clear;
//! - the **signature** is the sign of the counters: bit 1 when the counter is above 0, a tie
//!   gives 0 (as in [`majority`](crate::word::majority)). With [`Settings::center`] the bit is 1
//!   when the counter is above the unit's share of the corpus-wide counter (`c·T > m·G`, `m` the
//!   adds of the unit, `T` all adds, `G` the sum of every add).
//!
//! The counters are `i16`, never saturated: after [`Settings::halve_after`] adds (at most
//! 16,384) since the last halving, the 512 counters of the unit are halved (rounding toward
//! 0), like the rescaling of a PPM model; so `|c| ≤ 16,383 + halve_after ≤ 32,767`.
//! Memory: 1 KB of counters and 1 KB of expanded index per unit of the dictionary (the `K`
//! most frequent units, [`Dictionary::top`]).
//!
//! The units are those of the mind ([`units`]), filtered by [`Keep`]; a neighbour outside the
//! dictionary keeps its position and adds nothing. The engine of prediction does not use
//! signatures yet.

use crate::mind::units;
use crate::size::Size;
use crate::space::Space;
use crate::word::{Block, Word};
use core::fmt;
use std::collections::HashMap;

/// Bits of a signature (one block).
pub const BITS: usize = 512;
/// The largest window: 8 units on each side.
pub const WINDOW_MAX: u8 = 8;
/// The default window: 4 units on each side.
pub const WINDOW_DEFAULT: u8 = 4;
/// The default size of the dictionary: 65,536 units (128 MB of counters and indexes).
pub const TOP_DEFAULT: usize = 65_536;
/// The largest (and default) number of adds between two halvings of a unit's counters.
pub const HALVE_AFTER: u16 = 16_384;

/// Errors of the signatures.
///
/// # Example
///
/// ```
/// use monade_core::signature::{SignatureError, Settings};
/// let s = Settings { window: 9, ..Settings::default() };
/// assert_eq!(s.check(), Err(SignatureError::Window(9)));
/// ```
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SignatureError {
    /// The window is not 1 to 8.
    Window(u8),
    /// The dictionary must hold at least one unit.
    Top,
    /// The number of adds between halvings is not 1 to 16,384.
    HalveAfter(u16),
}

impl fmt::Display for SignatureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SignatureError::Window(w) => write!(f, "window {w} is not 1 to {WINDOW_MAX}"),
            SignatureError::Top => write!(f, "the dictionary must hold at least one unit"),
            SignatureError::HalveAfter(h) => {
                write!(f, "halve after {h} adds: must be 1 to {HALVE_AFTER}")
            }
        }
    }
}

impl std::error::Error for SignatureError {}

/// Which units of the text make the stream the signatures are learned from.
///
/// # Example
///
/// ```
/// use monade_core::signature::Keep;
/// assert!(Keep::All.keeps(" "));
/// assert!(!Keep::NoSpace.keeps(" ") && Keep::NoSpace.keeps(","));
/// assert!(!Keep::Words.keeps(",") && Keep::Words.keeps("casa"));
/// assert_eq!(Keep::parse("nospace"), Some(Keep::NoSpace));
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Keep {
    /// Every unit, spaces and line breaks included.
    All,
    /// Every unit but spaces and line breaks (punctuation kept).
    NoSpace,
    /// Only units made of letters ([`is_word`]).
    Words,
}

impl Keep {
    /// Whether the unit stays in the stream.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::Keep;
    /// assert!(Keep::Words.keeps("Haus") && !Keep::Words.keeps("1848"));
    /// ```
    pub fn keeps(self, unit: &str) -> bool {
        match self {
            Keep::All => true,
            Keep::NoSpace => !unit.chars().all(char::is_whitespace),
            Keep::Words => is_word(unit),
        }
    }

    /// The setting named `all`, `nospace` or `words`.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::Keep;
    /// assert_eq!(Keep::parse("words"), Some(Keep::Words));
    /// assert_eq!(Keep::parse("some"), None);
    /// ```
    pub fn parse(name: &str) -> Option<Keep> {
        match name {
            "all" => Some(Keep::All),
            "nospace" => Some(Keep::NoSpace),
            "words" => Some(Keep::Words),
            _ => None,
        }
    }

    /// The name of the setting.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::Keep;
    /// assert_eq!(Keep::NoSpace.name(), "nospace");
    /// ```
    pub fn name(self) -> &'static str {
        match self {
            Keep::All => "all",
            Keep::NoSpace => "nospace",
            Keep::Words => "words",
        }
    }
}

/// Whether a unit is a word: not empty and made of letters only.
///
/// # Example
///
/// ```
/// use monade_core::signature::is_word;
/// assert!(is_word("città") && is_word("König"));
/// assert!(!is_word("") && !is_word("a1") && !is_word(" "));
/// ```
pub fn is_word(unit: &str) -> bool {
    !unit.is_empty() && unit.chars().all(char::is_alphabetic)
}

/// The settings of the learning.
///
/// # Example
///
/// ```
/// use monade_core::signature::{Keep, Settings};
/// let s = Settings::default();
/// assert_eq!((s.window, s.positions, s.keep, s.center), (4, true, Keep::NoSpace, false));
/// assert_eq!(s.check(), Ok(()));
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Settings {
    /// Neighbours on each side, 1 to 8.
    pub window: u8,
    /// Turn each neighbour by its relative position (else a bag of neighbours).
    pub positions: bool,
    /// The units that make the stream.
    pub keep: Keep,
    /// The size of the dictionary: the `top` most frequent units.
    pub top: usize,
    /// Read the counters against the unit's share of the corpus-wide counter.
    pub center: bool,
    /// Adds between two halvings of a unit's counters, 1 to 16,384.
    pub halve_after: u16,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            window: WINDOW_DEFAULT,
            positions: true,
            keep: Keep::NoSpace,
            top: TOP_DEFAULT,
            center: false,
            halve_after: HALVE_AFTER,
        }
    }
}

impl Settings {
    /// An error if a setting is out of its range.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Settings, SignatureError};
    /// let s = Settings { top: 0, ..Settings::default() };
    /// assert_eq!(s.check(), Err(SignatureError::Top));
    /// ```
    pub fn check(&self) -> Result<(), SignatureError> {
        if self.window == 0 || self.window > WINDOW_MAX {
            return Err(SignatureError::Window(self.window));
        }
        if self.top == 0 {
            return Err(SignatureError::Top);
        }
        if self.halve_after == 0 || self.halve_after > HALVE_AFTER {
            return Err(SignatureError::HalveAfter(self.halve_after));
        }
        Ok(())
    }
}

/// The index vector of a unit: the generated vector (GEN) of the name `unit.` + the unit,
/// one block.
///
/// # Example
///
/// ```
/// use monade_core::signature::index;
/// use monade_core::space::Space;
/// let s = Space::genesis();
/// assert_eq!(index(&s, "casa"), index(&s, "casa"));
/// let d = index(&s, "casa").hamming(&index(&s, "house"));
/// assert!(d > 190 && d < 322); // independent: about half the bits differ
/// ```
pub fn index(space: &Space, unit: &str) -> Block {
    let v = space.named(&format!("unit.{unit}"), Size::BLOCK);
    let mut b = Block::ZERO;
    for (o, w) in b.0.iter_mut().zip(v) {
        *o = w;
    }
    b
}

/// The block turned left by `r` bits (modulo 512): bit `i` goes to bit `(i + r) mod 512`
/// (bit `i` is bit `i mod 64` of word `i / 64`).
///
/// # Example
///
/// ```
/// use monade_core::signature::rotate;
/// use monade_core::word::{Block, Word};
/// let mut b = Block::ZERO;
/// b.0[7] = Word::new(1 << 63); // bit 511
/// let r = rotate(&b, 1);
/// assert_eq!(r.0[0], Word::new(1)); // back to bit 0
/// assert_eq!(rotate(&b, 512), b);
/// ```
pub fn rotate(b: &Block, r: u32) -> Block {
    let r = (r as usize) % BITS;
    let (q, s) = (r / 64, r % 64);
    let mut out = Block::ZERO;
    for j in 0..8 {
        let hi = b.0[(j + 8 - q) % 8].bits();
        let lo = b.0[(j + 16 - q - 1) % 8].bits();
        let v = if s == 0 {
            hi
        } else {
            (hi << s) | (lo >> (64 - s))
        };
        out.0[j] = Word::new(v);
    }
    out
}

/// The turn (in bits) of a neighbour at relative position `p`: `p mod 512`.
///
/// # Example
///
/// ```
/// use monade_core::signature::turn;
/// assert_eq!((turn(1), turn(-1), turn(4)), (1, 511, 4));
/// ```
pub fn turn(p: i8) -> u32 {
    i32::from(p).rem_euclid(BITS as i32) as u32
}

/// How often each unit occurs, counted on a stream of units.
///
/// # Example
///
/// ```
/// use monade_core::signature::{Counts, Keep};
/// let mut c = Counts::default();
/// c.add_text("la casa, la", Keep::NoSpace);
/// assert_eq!((c.count("la"), c.count(","), c.count(" ")), (2, 1, 0));
/// assert_eq!(c.len(), 3);
/// ```
#[derive(Clone, Default, Debug)]
pub struct Counts {
    map: HashMap<String, u64>,
}

impl Counts {
    /// Counts the units of a text that `keep` keeps.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Keep};
    /// let mut c = Counts::default();
    /// c.add_text("a b a", Keep::All);
    /// assert_eq!(c.count(" "), 2);
    /// ```
    pub fn add_text(&mut self, text: &str, keep: Keep) {
        for u in units(text) {
            if keep.keeps(u) {
                match self.map.get_mut(u) {
                    Some(n) => *n += 1,
                    None => {
                        self.map.insert(u.to_string(), 1);
                    }
                }
            }
        }
    }

    /// How often a unit was counted.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::Counts;
    /// assert_eq!(Counts::default().count("x"), 0);
    /// ```
    pub fn count(&self, unit: &str) -> u64 {
        self.map.get(unit).copied().unwrap_or(0)
    }

    /// The number of distinct units.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::Counts;
    /// assert_eq!(Counts::default().len(), 0);
    /// ```
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether nothing was counted.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::Counts;
    /// assert!(Counts::default().is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// The dictionary: the units that get a signature, most frequent first; the id of a unit is
/// its rank (0 = the most frequent).
///
/// # Example
///
/// ```
/// use monade_core::signature::{Counts, Dictionary, Keep};
/// let mut c = Counts::default();
/// c.add_text("b a b c b a", Keep::Words);
/// let d = Dictionary::top(&c, 2);
/// assert_eq!((d.unit(0), d.unit(1), d.len()), ("b", "a", 2));
/// assert_eq!((d.id("a"), d.id("c")), (Some(1), None));
/// assert_eq!(d.count(0), 3);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dictionary {
    units: Vec<String>,
    counts: Vec<u64>,
    ids: HashMap<String, u32>,
}

impl Dictionary {
    /// The `k` most frequent units of `counts` (ties by the unit's bytes, so the order is fixed).
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Keep};
    /// let mut c = Counts::default();
    /// c.add_text("y x", Keep::Words);
    /// assert_eq!(Dictionary::top(&c, 9).unit(0), "x"); // tie: by bytes
    /// ```
    pub fn top(counts: &Counts, k: usize) -> Dictionary {
        let mut all: Vec<(&String, u64)> = counts.map.iter().map(|(u, n)| (u, *n)).collect();
        all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        all.truncate(k.min(u32::MAX as usize));
        let units: Vec<String> = all.iter().map(|(u, _)| (*u).clone()).collect();
        let counts: Vec<u64> = all.iter().map(|(_, n)| *n).collect();
        let ids = units
            .iter()
            .enumerate()
            .map(|(i, u)| (u.clone(), i as u32))
            .collect();
        Dictionary { units, counts, ids }
    }

    /// The id of a unit, if it is in the dictionary.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary};
    /// assert_eq!(Dictionary::top(&Counts::default(), 4).id("x"), None);
    /// ```
    pub fn id(&self, unit: &str) -> Option<u32> {
        self.ids.get(unit).copied()
    }

    /// The unit of an id (empty if the id is not in the dictionary).
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary};
    /// assert_eq!(Dictionary::top(&Counts::default(), 4).unit(3), "");
    /// ```
    pub fn unit(&self, id: u32) -> &str {
        self.units.get(id as usize).map_or("", String::as_str)
    }

    /// How often the unit of an id was counted (0 if the id is not in the dictionary).
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary};
    /// assert_eq!(Dictionary::top(&Counts::default(), 4).count(0), 0);
    /// ```
    pub fn count(&self, id: u32) -> u64 {
        self.counts.get(id as usize).copied().unwrap_or(0)
    }

    /// The number of units.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary};
    /// assert_eq!(Dictionary::top(&Counts::default(), 4).len(), 0);
    /// ```
    pub fn len(&self) -> usize {
        self.units.len()
    }

    /// Whether the dictionary is empty.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary};
    /// assert!(Dictionary::top(&Counts::default(), 4).is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    /// The stream of a text: its units that `keep` keeps, as ids (`None` outside the dictionary).
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Keep};
    /// let mut c = Counts::default();
    /// c.add_text("a a b", Keep::Words);
    /// let d = Dictionary::top(&c, 1);
    /// assert_eq!(d.stream("a b, a", Keep::Words), vec![Some(0), None, Some(0)]);
    /// ```
    pub fn stream(&self, text: &str, keep: Keep) -> Vec<Option<u32>> {
        units(text)
            .into_iter()
            .filter(|u| keep.keeps(u))
            .map(|u| self.id(u))
            .collect()
    }
}

/// The learning of the signatures: per unit of the dictionary, 512 counters.
///
/// # Example
///
/// ```
/// use monade_core::signature::{Counts, Dictionary, Learner, Settings};
/// use monade_core::space::Space;
/// let s = Settings { window: 1, ..Settings::default() };
/// let text = "a king b. a queen b. c dog d.";
/// let mut c = Counts::default();
/// c.add_text(text, s.keep);
/// let mut l = Learner::new(Dictionary::top(&c, 100), &Space::genesis(), s).unwrap();
/// l.learn(text);
/// let d = l.dictionary();
/// let sig = l.signatures();
/// let (king, queen, dog) = (d.id("king").unwrap(), d.id("queen").unwrap(), d.id("dog").unwrap());
/// // king and queen have the same neighbours: the same signature.
/// assert_eq!(sig[king as usize], sig[queen as usize]);
/// assert!(sig[king as usize].hamming(&sig[dog as usize]) > 0);
/// ```
#[derive(Clone, Debug)]
pub struct Learner {
    settings: Settings,
    dict: Dictionary,
    /// Index vectors, one block per unit.
    index: Vec<Block>,
    /// Index vectors expanded to ±1, 512 per unit.
    expanded: Vec<i16>,
    /// Counters, 512 per unit.
    lanes: Vec<i16>,
    /// Adds since the last halving, per unit.
    adds: Vec<u16>,
    /// Adds, halved with the counters, per unit.
    mass: Vec<u32>,
    /// How often each unit was added at each turn (16 per unit: positions −8..−1, 1..8).
    uses: Vec<u64>,
}

/// The slot of position `p` among the 16 uses of a unit.
fn slot(p: i8) -> usize {
    if p < 0 {
        (p + 8) as usize
    } else {
        (p + 7) as usize
    }
}

impl Learner {
    /// A learner with all counters at 0; the index vectors are generated from `space`.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Learner, Settings};
    /// use monade_core::space::Space;
    /// let bad = Settings { window: 0, ..Settings::default() };
    /// assert!(Learner::new(Dictionary::top(&Counts::default(), 1), &Space::genesis(), bad).is_err());
    /// ```
    pub fn new(
        dict: Dictionary,
        space: &Space,
        settings: Settings,
    ) -> Result<Learner, SignatureError> {
        settings.check()?;
        let n = dict.len();
        let index: Vec<Block> = (0..n).map(|i| index(space, dict.unit(i as u32))).collect();
        let mut expanded = vec![0i16; n * BITS];
        for (e, b) in expanded.chunks_exact_mut(BITS).zip(&index) {
            for (j, x) in e.iter_mut().enumerate() {
                *x = if (b.0[j / 64].bits() >> (j % 64)) & 1 == 1 {
                    1
                } else {
                    -1
                };
            }
        }
        Ok(Learner {
            settings,
            dict,
            index,
            expanded,
            lanes: vec![0; n * BITS],
            adds: vec![0; n],
            mass: vec![0; n],
            uses: vec![0; n * 16],
        })
    }

    /// The dictionary.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Learner, Settings};
    /// use monade_core::space::Space;
    /// let l = Learner::new(Dictionary::top(&Counts::default(), 1), &Space::genesis(), Settings::default()).unwrap();
    /// assert!(l.dictionary().is_empty());
    /// ```
    pub fn dictionary(&self) -> &Dictionary {
        &self.dict
    }

    /// The settings.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Learner, Settings};
    /// use monade_core::space::Space;
    /// let l = Learner::new(Dictionary::top(&Counts::default(), 1), &Space::genesis(), Settings::default()).unwrap();
    /// assert_eq!(l.settings(), &Settings::default());
    /// ```
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// The index vector of a unit of the dictionary.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{index, Counts, Dictionary, Keep, Learner, Settings};
    /// use monade_core::space::Space;
    /// let mut c = Counts::default();
    /// c.add_text("casa", Keep::Words);
    /// let l = Learner::new(Dictionary::top(&c, 1), &Space::genesis(), Settings::default()).unwrap();
    /// assert_eq!(l.index(0), Some(index(&Space::genesis(), "casa")));
    /// assert_eq!(l.index(1), None);
    /// ```
    pub fn index(&self, id: u32) -> Option<Block> {
        self.index.get(id as usize).copied()
    }

    /// Bytes of memory held by the counters and the indexes.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Keep, Learner, Settings};
    /// use monade_core::space::Space;
    /// let mut c = Counts::default();
    /// c.add_text("casa", Keep::Words);
    /// let l = Learner::new(Dictionary::top(&c, 1), &Space::genesis(), Settings::default()).unwrap();
    /// assert_eq!(l.memory_bytes(), 64 + 1024 + 1024 + 2 + 4 + 128);
    /// ```
    pub fn memory_bytes(&self) -> u64 {
        (self.index.len() * 64
            + (self.expanded.len() + self.lanes.len()) * 2
            + self.adds.len() * 2
            + self.mass.len() * 4
            + self.uses.len() * 8) as u64
    }

    /// Learns from the units of a text (cut by [`units`], filtered by [`Settings::keep`]).
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Learner, Settings};
    /// use monade_core::space::Space;
    /// let mut l = Learner::new(Dictionary::top(&Counts::default(), 1), &Space::genesis(), Settings::default()).unwrap();
    /// l.learn("nothing in the dictionary");
    /// assert!(l.signatures().is_empty());
    /// ```
    pub fn learn(&mut self, text: &str) {
        let ids = self.dict.stream(text, self.settings.keep);
        self.learn_ids(&ids);
    }

    /// Learns from a stream of ids (`None`: a unit outside the dictionary, which keeps its
    /// position and adds nothing). Ids not in the dictionary are treated as `None`.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Keep, Learner, Settings};
    /// use monade_core::space::Space;
    /// let mut c = Counts::default();
    /// c.add_text("a b", Keep::Words);
    /// let s = Settings { window: 1, ..Settings::default() };
    /// let mut l = Learner::new(Dictionary::top(&c, 2), &Space::genesis(), s).unwrap();
    /// l.learn_ids(&[Some(0), Some(1)]);
    /// // a's only neighbour is b at +1: a's signature is b's index turned by 1.
    /// let b = l.index(1).unwrap();
    /// assert_eq!(l.signatures()[0], monade_core::signature::rotate(&b, 1));
    /// ```
    pub fn learn_ids(&mut self, ids: &[Option<u32>]) {
        let n = self.dict.len();
        let ok = |x: &Option<u32>| x.filter(|&v| (v as usize) < n);
        let w = i64::from(self.settings.window);
        for (i, t) in ids.iter().enumerate() {
            let Some(t) = ok(t) else { continue };
            for p in -w..=w {
                let j = i as i64 + p;
                if p == 0 || j < 0 || j >= ids.len() as i64 {
                    continue;
                }
                let Some(nb) = ok(&ids[j as usize]) else {
                    continue;
                };
                self.add(t as usize, nb as usize, p as i8);
            }
        }
    }

    /// Adds the index of `nb`, at relative position `p`, to the counters of `t`.
    fn add(&mut self, t: usize, nb: usize, p: i8) {
        if self.adds[t] >= self.settings.halve_after {
            for c in &mut self.lanes[t * BITS..(t + 1) * BITS] {
                *c /= 2;
            }
            self.mass[t] /= 2;
            self.adds[t] = 0;
        }
        self.adds[t] += 1;
        self.mass[t] += 1;
        let r = if self.settings.positions {
            turn(p) as usize
        } else {
            0
        };
        self.uses[nb * 16 + slot(p)] += 1;
        let e = &self.expanded[nb * BITS..(nb + 1) * BITS];
        let c = &mut self.lanes[t * BITS..(t + 1) * BITS];
        // Turned left by r: counter j takes bit (j - r) mod 512 of the index.
        let (head, tail) = e.split_at(BITS - r);
        let (c_low, c_high) = c.split_at_mut(r);
        for (x, y) in c_high.iter_mut().zip(head) {
            *x = x.saturating_add(*y);
        }
        for (x, y) in c_low.iter_mut().zip(tail) {
            *x = x.saturating_add(*y);
        }
    }

    /// The counters of a unit (512; empty if the id is not in the dictionary).
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Keep, Learner, Settings};
    /// use monade_core::space::Space;
    /// let mut c = Counts::default();
    /// c.add_text("a", Keep::Words);
    /// let l = Learner::new(Dictionary::top(&c, 1), &Space::genesis(), Settings::default()).unwrap();
    /// assert_eq!(l.counters(0).len(), 512);
    /// assert!(l.counters(1).is_empty());
    /// ```
    pub fn counters(&self, id: u32) -> &[i16] {
        let i = id as usize;
        if i < self.dict.len() {
            &self.lanes[i * BITS..(i + 1) * BITS]
        } else {
            &[]
        }
    }

    /// The sum of every add, per bit, and the number of adds (`G` and `T` of the centering).
    fn global(&self) -> (Vec<i64>, i64) {
        let mut g = vec![0i64; BITS];
        let mut total = 0i64;
        for nb in 0..self.dict.len() {
            let e = &self.expanded[nb * BITS..(nb + 1) * BITS];
            for p in (-8i8..=8).filter(|&p| p != 0) {
                let k = self.uses[nb * 16 + slot(p)] as i64;
                if k == 0 {
                    continue;
                }
                total += k;
                let r = if self.settings.positions {
                    turn(p) as usize
                } else {
                    0
                };
                for (j, x) in g.iter_mut().enumerate() {
                    *x += k * i64::from(e[(j + BITS - r) % BITS]);
                }
            }
        }
        (g, total)
    }

    /// The signatures, one per unit of the dictionary (in id order).
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::signature::{Counts, Dictionary, Keep, Learner, Settings};
    /// use monade_core::space::Space;
    /// use monade_core::word::Block;
    /// let mut c = Counts::default();
    /// c.add_text("a", Keep::Words);
    /// let l = Learner::new(Dictionary::top(&c, 1), &Space::genesis(), Settings::default()).unwrap();
    /// assert_eq!(l.signatures(), vec![Block::ZERO]); // nothing learned: point 0
    /// ```
    pub fn signatures(&self) -> Vec<Block> {
        let center = self.settings.center.then(|| self.global());
        (0..self.dict.len())
            .map(|t| {
                let c = &self.lanes[t * BITS..(t + 1) * BITS];
                let m = i128::from(self.mass[t]);
                let mut b = Block::ZERO;
                for (j, x) in c.iter().enumerate() {
                    let on = match &center {
                        None => *x > 0,
                        Some((g, total)) => {
                            i128::from(*x) * i128::from(*total) > m * i128::from(g[j])
                        }
                    };
                    if on {
                        b.0[j / 64] = Word::new(b.0[j / 64].bits() | (1 << (j % 64)));
                    }
                }
                b
            })
            .collect()
    }
}

/// The `n` candidates nearest to `query` (Hamming distance), with their distance; ties by
/// id; `skip` (the query's own id) is left out.
///
/// # Example
///
/// ```
/// use monade_core::signature::nearest;
/// use monade_core::word::{Block, Word};
/// let a = Block::ZERO;
/// let mut b = Block::ZERO;
/// b.0[0] = Word::new(1);
/// let sigs = [a, b, Block([Word::new(u64::MAX); 8])];
/// assert_eq!(nearest(&sigs, &a, &[0, 1, 2], 2, Some(0)), vec![(1, 1), (2, 512)]);
/// ```
pub fn nearest(
    sigs: &[Block],
    query: &Block,
    candidates: &[u32],
    n: usize,
    skip: Option<u32>,
) -> Vec<(u32, u64)> {
    let mut d: Vec<(u64, u32)> = candidates
        .iter()
        .filter(|&&c| Some(c) != skip)
        .filter_map(|&c| sigs.get(c as usize).map(|s| (s.hamming(query), c)))
        .collect();
    if d.len() > n && n > 0 {
        d.select_nth_unstable(n - 1);
    }
    d.truncate(n);
    d.sort_unstable();
    d.into_iter().map(|(dist, c)| (c, dist)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle;
    use proptest::prelude::*;

    fn block() -> impl Strategy<Value = Block> {
        prop::array::uniform8(any::<u64>()).prop_map(|a| Block(a.map(Word::new)))
    }

    /// A dictionary of `n` synthetic units `u0`, `u1` … (`u0` the most frequent).
    fn dict(n: usize) -> Dictionary {
        let mut c = Counts::default();
        for i in 0..n {
            for _ in 0..(n - i) {
                c.add_text(&format!("u{i}"), Keep::All);
            }
        }
        Dictionary::top(&c, n)
    }

    #[test]
    fn index_is_fixed() {
        // Golden: the index of "casa" in the genesis space (if it changes, it is another mind).
        let b = index(&Space::genesis(), "casa");
        let again = Space::genesis().named("unit.casa", Size::BLOCK);
        assert_eq!(b.0.to_vec(), again);
        assert_eq!(b.0[0].bits(), 0x1d6a_6b76_d780_c736);
        assert_eq!(b.0[7].bits(), 0x4824_68a1_b262_be85);
    }

    #[test]
    fn halving_keeps_counters_in_range() {
        let d = dict(2);
        let s = Settings {
            window: 1,
            halve_after: HALVE_AFTER,
            ..Settings::default()
        };
        let mut l = Learner::new(d, &Space::genesis(), s).unwrap();
        // u0 sees u1 at +1 again and again: 100,000 adds of the same vector.
        let ids: Vec<Option<u32>> = (0..100_000)
            .flat_map(|_| [Some(0), Some(1), None])
            .collect();
        l.learn_ids(&ids);
        assert!(l.counters(0).iter().all(|c| c.unsigned_abs() <= 32_767));
        assert_eq!(l.signatures()[0], rotate(&l.index(1).unwrap(), 1));
    }

    proptest! {
        #[test]
        fn rotate_matches_oracle(b in block(), r in 0u32..2000) {
            prop_assert_eq!(rotate(&b, r), oracle::rotate_block(&b, r));
        }

        #[test]
        fn rotate_composes(b in block(), r in 0u32..512, s in 0u32..512) {
            prop_assert_eq!(rotate(&rotate(&b, r), s), rotate(&b, r + s));
            prop_assert_eq!(rotate(&b, r).popcount(), b.popcount());
        }

        #[test]
        fn learning_matches_oracle(
            n in 1usize..12,
            raw in prop::collection::vec(prop::option::of(0u32..14), 0..120),
            window in 1u8..=8,
            positions: bool,
            center: bool,
            halve_after in 1u16..40,
        ) {
            let s = Settings { window, positions, keep: Keep::All, top: n, center, halve_after };
            let mut l = Learner::new(dict(n), &Space::genesis(), s).unwrap();
            // Learned in two parts: the window never crosses a text.
            let (a, b) = raw.split_at(raw.len() / 2);
            l.learn_ids(a);
            l.learn_ids(b);
            let index: Vec<Block> = (0..n as u32).map(|i| l.index(i).unwrap()).collect();
            let want = oracle::signatures(&[a, b], &index, window, positions, center, halve_after);
            prop_assert_eq!(l.signatures(), want);
        }

        #[test]
        fn nearest_matches_oracle(
            sigs in prop::collection::vec(block(), 1..40),
            q in block(),
            n in 0usize..12,
            skip in prop::option::of(0u32..40),
        ) {
            let cands: Vec<u32> = (0..sigs.len() as u32).rev().collect();
            prop_assert_eq!(
                nearest(&sigs, &q, &cands, n, skip),
                oracle::nearest(&sigs, &q, &cands, n, skip)
            );
        }
    }
}
