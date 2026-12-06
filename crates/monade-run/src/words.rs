//! `monade-run words`: word signatures (plane 3) learned from the training works of a corpus.
//!
//! Two passes over the training split (never validation or test): the first counts the units
//! and keeps the `K` most frequent as the dictionary; the second learns their signatures
//! ([`monade_core::signature`]). Then: the 8 nearest words of the words asked (`--near`), the
//! T6 measure against a gold list (`--gold`, `prereg/v0.9.8.md`), and the signatures saved to a
//! file (`--out`).
//!
//! **File of signatures** (`--out`), UTF-8 text: lines beginning with `#` are comments (the
//! format and the settings); then one line per word of the dictionary (units made of letters
//! only), most frequent first: the signature as 128 hexadecimal digits (word 0 first, each word
//! as 16 digits, most significant first; bit `i` of the signature is bit `i mod 64` of word
//! `i / 64`), a space, the count of the word in the training works, a space, the word.

use crate::bench::{self, prefetch, training, Work};
use monade_core::signature::{is_word, nearest, Counts, Dictionary, Learner};
use monade_core::space::Space;
use monade_core::word::Block;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The settings of `words`.
pub struct Settings {
    /// The learning.
    pub sig: monade_core::signature::Settings,
    /// Stop after so many bytes of training text (checked before each work; none: all).
    pub limit: Option<u64>,
    /// Save the signatures of the words to this file.
    pub out: Option<PathBuf>,
    /// Print the 8 nearest words of these.
    pub near: Vec<String>,
    /// Measure T6 against this gold list.
    pub gold: Option<PathBuf>,
    /// Measure the vectors of groups (test C of the neural plan) on the validation works.
    pub vsa: bool,
    /// Measure whether the signatures predict the word after (gate of plan P1).
    pub predict: bool,
    /// Build the semantic octal address of the words and measure it (plan P1).
    pub concepts: bool,
    /// Measure the concepts of higher order: groups of 8 words (plan P1, round 6).
    pub groups: bool,
}

/// How many nearest words are listed and measured.
pub const NEAREST: usize = 8;

/// The floor of log2 of a count (its frequency band); 0 for 0 and 1.
fn band(count: u64) -> u32 {
    63 - count.max(1).leading_zeros()
}

/// A part of the gold list: its pairs, measured or missing.
#[derive(Default)]
struct Part {
    pairs: u64,
    missing: Vec<String>,
    /// Query id → gold ids.
    gold: BTreeMap<u32, BTreeSet<u32>>,
}

/// The parts of a gold list: `within <lang>` for pairs of one language, `cross` for the others.
fn read_gold(text: &str, dict: &Dictionary) -> Result<BTreeMap<String, Part>, String> {
    let mut parts: BTreeMap<String, Part> = BTreeMap::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let [la, a, lb, b] = f[..] else {
            return Err(format!(
                "gold line {}: expected LANG WORD LANG WORD, got `{line}`",
                n + 1
            ));
        };
        let name = if la == lb {
            format!("within {la}")
        } else {
            "cross".to_string()
        };
        let part = parts.entry(name).or_default();
        part.pairs += 1;
        let word = |w: &str| dict.id(w).filter(|_| is_word(w));
        match (word(a), word(b)) {
            (Some(x), Some(y)) if x != y => {
                part.gold.entry(x).or_default().insert(y);
                part.gold.entry(y).or_default().insert(x);
            }
            _ => part.missing.push(format!("{a}/{b}")),
        }
    }
    Ok(parts)
}

/// The T6 numbers of a set of queries.
#[derive(Default, Clone, Copy)]
struct Score {
    queries: u64,
    /// Sum of precision@8, parts per million.
    precision: u64,
    /// Sum of the random baseline, parts per million.
    baseline: u64,
    /// Queries with at least one gold word among the 8.
    hit: u64,
}

impl Score {
    fn add(&mut self, o: Score) {
        self.queries += o.queries;
        self.precision += o.precision;
        self.baseline += o.baseline;
        self.hit += o.hit;
    }

    fn passes(&self) -> bool {
        self.queries > 0 && self.precision >= 3 * self.baseline
    }

    fn line(&self, name: &str, extra: &str) -> String {
        let q = self.queries.max(1);
        let ratio = (self.precision * 10)
            .checked_div(self.baseline)
            .map_or("-".to_string(), |r| format!("{}.{}x", r / 10, r % 10));
        format!(
            "  {name:<10} {:>4} queries · precision@8 {:>6} ppm · random {:>5} ppm · ratio {ratio:>7} · hit@8 {:>3}/{:<3}{extra}\n",
            self.queries,
            self.precision / q,
            self.baseline / q,
            self.hit,
            self.queries
        )
    }
}

/// 1-based rank of the best gold word among all candidates (by distance, then id).
fn best_rank(sigs: &[Block], q: u32, gold: &BTreeSet<u32>, cands: &[u32]) -> u64 {
    let qs = &sigs[q as usize];
    let key = |c: u32| (sigs[c as usize].hamming(qs), c);
    let best = gold.iter().map(|&g| key(g)).min();
    let Some(best) = best else { return 0 };
    1 + cands.iter().filter(|&&c| c != q && key(c) < best).count() as u64
}

/// Measures T6: precision@8 per part against the exact random baseline.
fn measure(
    gold_text: &str,
    dict: &Dictionary,
    sigs: &[Block],
    cands: &[u32],
) -> Result<String, String> {
    let parts = read_gold(gold_text, dict)?;
    let mut band_size: BTreeMap<u32, u64> = BTreeMap::new();
    for &c in cands {
        *band_size.entry(band(dict.count(c))).or_default() += 1;
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "T6 (prereg/v0.9.8.md): {} candidate words; random = 8 words of the gold words' frequency bands",
        cands.len()
    );
    let mut within = Score::default();
    let mut cross = None::<Score>;
    let mut examples = String::new();
    for (name, part) in &parts {
        let mut s = Score::default();
        let mut ranks = Vec::new();
        for (&q, g) in &part.gold {
            let nn = nearest(sigs, &sigs[q as usize], cands, NEAREST, Some(q));
            let hits = nn.iter().filter(|(c, _)| g.contains(c)).count() as u64;
            let bands: BTreeSet<u32> = g.iter().map(|&x| band(dict.count(x))).collect();
            let mut b: u64 = bands.iter().map(|k| band_size[k]).sum();
            if bands.contains(&band(dict.count(q))) {
                b -= 1;
            }
            s.queries += 1;
            s.precision += hits * 1_000_000 / NEAREST as u64;
            s.baseline += g.len() as u64 * 1_000_000 / b.max(NEAREST as u64);
            s.hit += u64::from(hits > 0);
            ranks.push(best_rank(sigs, q, g, cands));
            if hits > 0 && examples.len() < 6000 {
                let near: Vec<String> = nn
                    .iter()
                    .map(|(c, _)| {
                        let w = dict.unit(*c);
                        if g.contains(c) {
                            format!("[{w}]")
                        } else {
                            w.to_string()
                        }
                    })
                    .collect();
                let _ = writeln!(
                    examples,
                    "  {name:<10} {} → {}",
                    dict.unit(q),
                    near.join(" ")
                );
            }
        }
        ranks.sort_unstable();
        let median = ranks.get(ranks.len() / 2).copied().unwrap_or(0);
        let extra = format!(
            " · median rank of the best gold word {median} of {} · pairs {}/{}",
            cands.len(),
            part.pairs - part.missing.len() as u64,
            part.pairs
        );
        out.push_str(&s.line(name, &extra));
        if !part.missing.is_empty() {
            let _ = writeln!(
                out,
                "             missing (not in the dictionary): {}",
                part.missing.join(" ")
            );
        }
        if name.starts_with("within") {
            within.add(s);
        } else {
            cross = Some(s);
        }
    }
    out.push_str(&within.line("within", ""));
    let _ = writeln!(
        out,
        "T6 (a) within language: {} (precision@8 ≥ 3 × random)",
        if within.passes() { "PASSED" } else { "FAILED" }
    );
    if let Some(c) = cross {
        let _ = writeln!(
            out,
            "T6 (b) translations, expected-negative control: {} the 3 × random bar",
            if c.passes() {
                "above (look for leakage)"
            } else {
                "below"
            }
        );
    }
    let _ = writeln!(out, "queries with a gold word among the 8 ([gold]):");
    out.push_str(&examples);
    Ok(out)
}

/// The signatures of the words as text (the format in the module documentation).
fn signatures_text(
    s: &monade_core::signature::Settings,
    dict: &Dictionary,
    sigs: &[Block],
    cands: &[u32],
) -> String {
    let mut t = String::new();
    t.push_str("# monade word signatures v1: per line, 128 hex digits (512 bits: word 0 first, each word most significant digit first), count, word\n");
    let _ = writeln!(
        t,
        "# window {} · positions {} · keep {} · top {} · center {} · halve after {}",
        s.window,
        s.positions,
        s.keep.name(),
        s.top,
        s.center,
        s.halve_after
    );
    for &c in cands {
        for w in sigs[c as usize].0 {
            let _ = write!(t, "{:016x}", w.bits());
        }
        let _ = writeln!(t, " {} {}", dict.count(c), dict.unit(c));
    }
    t
}

/// Runs `words` on the training works of `corpus`; returns the report.
/// Test C of the neural plan (`docs`: piano-motore-neurale, 2026-12-05): bundles of 8 words.
/// Thresholds fixed before the first run: random index vectors ≥ 99 % of the parts back;
/// learned signatures ≥ 90 % (stop below: 512 bits do not hold groups of 8 learned words);
/// a sentence with one word changed nearer than another sentence in ≥ 95 % of the samples,
/// with mean distance ≤ 0.7 of it; the control that must fail: the same words in another
/// order (reversed) at ≥ 0.9 of the distance of another sentence.
fn vsa_measure(index: &[Block], sigs: &[Block], cands: &[u32], windows: &[[u32; 8]]) -> String {
    use monade_core::mix::mix64;
    use monade_core::vsa::Roles;
    const SAMPLES: u64 = 2000;
    let roles = Roles::new(&Space::genesis());
    let mut out = String::new();
    let _ = writeln!(
        out,
        "vsa (test C): {} candidate words · {} windows of 8 words in the validation works · {SAMPLES} samples each",
        cands.len(),
        windows.len()
    );
    if cands.is_empty() {
        return out;
    }
    let pick = |seed: u64| cands[(mix64(seed) % cands.len() as u64) as usize];
    let recovery = |known: &[Block], groups: &mut dyn Iterator<Item = [u32; 8]>| {
        let (mut part, mut all, mut n) = (0u64, 0u64, 0u64);
        for g in groups {
            let parts: Vec<Block> = g.iter().map(|&i| known[i as usize]).collect();
            let v = roles.bundle(&parts).expect("8 parts");
            let back = roles.recover(&v, 8, known, cands);
            let right = back.iter().zip(&g).filter(|(a, b)| a == b).count() as u64;
            part += right;
            all += u64::from(right == 8);
            n += 1;
        }
        (part * 1000 / (8 * n).max(1), all * 1000 / n.max(1))
    };
    let random_groups = |salt: u64| {
        (0..SAMPLES).map(move |s| {
            let mut g = [0u32; 8];
            for (k, x) in g.iter_mut().enumerate() {
                *x = pick(salt ^ (s * 8 + k as u64));
            }
            g
        })
    };
    let pct = |x: u64| format!("{}.{} %", x / 10, x % 10);
    let verdict = |ok: bool| if ok { "PASSED" } else { "FAILED" };
    let (p1, a1) = recovery(index, &mut random_groups(0x5157));
    let _ = writeln!(
        out,
        "  random vectors, random groups:   part back {} · all 8 back {} · {} (≥ 99 %)",
        pct(p1),
        pct(a1),
        verdict(p1 >= 990)
    );
    let (p2, a2) = recovery(sigs, &mut random_groups(0x5158));
    let _ = writeln!(
        out,
        "  learned signatures, random groups: part back {} · all 8 back {} · {} (≥ 90 %)",
        pct(p2),
        pct(a2),
        verdict(p2 >= 900)
    );
    if windows.len() < 2 {
        let _ = writeln!(
            out,
            "  not enough windows of 8 words in the validation works"
        );
        return out;
    }
    let take = |s: u64| windows[(mix64(0x5159 ^ s) % windows.len() as u64) as usize];
    let (p3, a3) = recovery(sigs, &mut (0..SAMPLES).map(take));
    let _ = writeln!(
        out,
        "  learned signatures, real windows: part back {} · all 8 back {} · {} (≥ 90 %)",
        pct(p3),
        pct(a3),
        verdict(p3 >= 900)
    );
    let bundle = |g: &[u32; 8]| {
        let parts: Vec<Block> = g.iter().map(|&i| sigs[i as usize]).collect();
        roles.bundle(&parts).expect("8 parts")
    };
    let (mut nearer, mut d_one, mut d_other, mut d_rev) = (0u64, 0u64, 0u64, 0u64);
    for s in 0..SAMPLES {
        let w = take(s);
        let mut other = take(s ^ 0xffff_0000);
        if other == w {
            other = take(s.wrapping_add(7_777_777));
        }
        let mut one = w;
        let k = (mix64(0x515a ^ s) % 8) as usize;
        one[k] = pick(0x515b ^ s);
        let mut rev = w;
        rev.reverse();
        let v = bundle(&w);
        let (a, b, c) = (
            v.hamming(&bundle(&one)),
            v.hamming(&bundle(&other)),
            v.hamming(&bundle(&rev)),
        );
        nearer += u64::from(a < b);
        d_one += a;
        d_other += b;
        d_rev += c;
    }
    let near = nearer * 1000 / SAMPLES;
    let ratio = d_one * 1000 / d_other.max(1);
    let rev = d_rev * 1000 / d_other.max(1);
    let _ = writeln!(
        out,
        "  one word changed: nearer than another sentence {} (≥ 95 %) · mean distance {} vs {} (ratio {}, ≤ 0.700) · {}",
        pct(near),
        d_one / SAMPLES,
        d_other / SAMPLES,
        format_args!("0.{ratio:03}"),
        verdict(near >= 950 && ratio <= 700)
    );
    let _ = writeln!(
        out,
        "  control, same words reversed: mean distance {} (ratio {}.{:03} of another sentence, must be ≥ 0.900) · {}",
        d_rev / SAMPLES,
        rev / 1000,
        rev % 1000,
        verdict(rev >= 900)
    );
    out
}

/// One sample of the test of prediction: the three words before and the word after.
type Sample = [u32; 4];

/// Majority of three blocks, bit by bit.
fn majority3(a: &Block, b: &Block, c: &Block) -> Block {
    let mut out = Block::ZERO;
    for j in 0..8 {
        let (x, y, z) = (a.0[j].bits(), b.0[j].bits(), c.0[j].bits());
        out.0[j] = monade_core::word::Word::new((x & y) | (x & z) | (y & z));
    }
    out
}

/// The rank of `t` among the candidates by Hamming distance of their index vector to `q`
/// (ties by id): 0 is the nearest.
fn rank(index: &[Block], q: &Block, t: u32, cands: &[u32]) -> u64 {
    let dt = q.hamming(&index[t as usize]);
    cands
        .iter()
        .filter(|&&c| c != t)
        .filter(|&&c| {
            let d = q.hamming(&index[c as usize]);
            d < dt || (d == dt && c < t)
        })
        .count() as u64
}

/// Hits at 1 and at 8 of one predictor in one group of samples.
#[derive(Default, Clone, Copy)]
struct Hits {
    one: u64,
    eight: u64,
}

impl Hits {
    fn add(&mut self, r: u64) {
        self.one += u64::from(r == 0);
        self.eight += u64::from(r < 8);
    }
}

/// The upstream gate of plan P1 (plane 3 in the mixer), without the mixer: do the signatures
/// predict the word after better than its frequency alone?
///
/// A signature holds the index vectors of the neighbours turned by their relative position, so
/// the signature of the word before turned back by 1 (and of the words 2 and 3 before turned
/// back by 2 and 3) is a query for the index vector of the word after: order 1 = that query,
/// order 3 = majority of the three. The true word is ranked among the candidate words by
/// Hamming distance. Groups: all samples; the pair of the two words before seen in training or
/// never seen (where the table has only order 1 of words and generalization must help).
/// Baselines: the 8 most frequent words; the 8 most frequent successors of the word before in
/// training (exact identities, no signatures: information only). Control: the same queries with
/// the signatures permuted among the units.
///
/// Thresholds fixed before the first run: PASSED if, for the query of order 1 or of order 3,
/// hit@8 is at least 2.0 points over the frequency both on all samples and on the unseen pairs,
/// and the control's gain over frequency on the unseen pairs is below 1/3 of that gain.
fn predict_measure(
    index: &[Block],
    sigs: &[Block],
    cands: &[u32],
    samples: &[Sample],
    seen: &HashSet<u64>,
    succ: &[Vec<u32>],
) -> String {
    use monade_core::mix::mix64;
    use monade_core::signature::rotate;
    const SAMPLES: u64 = 5000;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "predict (gate of P1): {} candidate words · {} positions in the validation works · {} samples",
        cands.len(),
        samples.len(),
        SAMPLES.min(samples.len() as u64)
    );
    if samples.is_empty() || cands.len() < 9 {
        return out;
    }
    // Signatures permuted among the units (Fisher-Yates, fixed seed).
    let mut perm: Vec<Block> = sigs.to_vec();
    for i in (1..perm.len()).rev() {
        let j = (mix64(0x9e3 ^ i as u64) % (i as u64 + 1)) as usize;
        perm.swap(i, j);
    }
    let pos: BTreeMap<u32, u64> = cands
        .iter()
        .enumerate()
        .map(|(k, &c)| (c, k as u64))
        .collect();
    // Groups: 0 all, 1 pair seen, 2 pair never seen. Predictors: 0 frequency, 1 successors,
    // 2 order 1, 3 order 3, 4 control order 1, 5 control order 3.
    let mut h = [[Hits::default(); 6]; 3];
    let mut n = [0u64; 3];
    let take = SAMPLES.min(samples.len() as u64);
    for s in 0..take {
        let k = if samples.len() as u64 <= SAMPLES {
            s as usize
        } else {
            (mix64(0x7e57 ^ s) % samples.len() as u64) as usize
        };
        let [w3, w2, w1, t] = samples[k];
        let g = if seen.contains(&(u64::from(w2) << 32 | u64::from(w1))) {
            1
        } else {
            2
        };
        let freq = pos[&t];
        let suc = succ[w1 as usize]
            .iter()
            .position(|&x| x == t)
            .map_or(u64::MAX, |p| p as u64);
        let ranks = |sg: &[Block]| {
            let q1 = rotate(&sg[w1 as usize], 511);
            let q2 = rotate(&sg[w2 as usize], 510);
            let q3 = rotate(&sg[w3 as usize], 509);
            (
                rank(index, &q1, t, cands),
                rank(index, &majority3(&q1, &q2, &q3), t, cands),
            )
        };
        let (o1, o3) = ranks(sigs);
        let (c1, c3) = ranks(&perm);
        for gg in [0, g] {
            n[gg] += 1;
            for (p, r) in [freq, suc, o1, o3, c1, c3].into_iter().enumerate() {
                h[gg][p].add(r);
            }
        }
    }
    let pct = |x: u64, m: u64| {
        let t = x * 1000 / m.max(1);
        format!("{}.{} %", t / 10, t % 10)
    };
    let names = [
        "frequency",
        "successors of w-1 (exact, info)",
        "signatures, order 1",
        "signatures, order 3",
        "control permuted, order 1",
        "control permuted, order 3",
    ];
    for (g, gname) in ["all", "pair (w-2,w-1) seen", "pair (w-2,w-1) never seen"]
        .iter()
        .enumerate()
    {
        let _ = writeln!(out, "  {gname}: {} samples", n[g]);
        for (p, name) in names.iter().enumerate() {
            let _ = writeln!(
                out,
                "    {name:<32} hit@1 {:>7} · hit@8 {:>7}",
                pct(h[g][p].one, n[g]),
                pct(h[g][p].eight, n[g])
            );
        }
    }
    // Gains in tenths of a point.
    let gain = |g: usize, p: usize| {
        (h[g][p].eight as i64 - h[g][0].eight as i64) * 1000 / n[g].max(1) as i64
    };
    let mut pass = false;
    for (q, c, name) in [(2, 4, "order 1"), (3, 5, "order 3")] {
        let (all, unseen, ctl) = (gain(0, q), gain(2, q), gain(2, c));
        let ok = all >= 20 && unseen >= 20 && ctl * 3 < unseen;
        pass |= ok;
        let _ = writeln!(
            out,
            "  {name}: gain hit@8 over frequency all {:+}.{} · never seen {:+}.{} points · control {:+}.{} (< 1/3) · {}",
            all / 10,
            (all % 10).abs(),
            unseen / 10,
            (unseen % 10).abs(),
            ctl / 10,
            (ctl % 10).abs(),
            if ok { "PASSED" } else { "FAILED" }
        );
    }
    let _ = writeln!(
        out,
        "  gate (≥ +2.0 points all and never seen, control < 1/3): {}",
        if pass { "PASSED" } else { "FAILED" }
    );
    out
}

/// The cross-entropy (millibits per word) of the concept of the word after, at `digits`
/// digits: given the concept of the word before (first) or alone (second), with add-one counts
/// learned on the training pairs.
fn descent_bits(train: &[(u16, u16)], valid: &[(u16, u16)], digits: u32) -> (u64, u64) {
    use monade_core::concepts::prefix;
    use monade_core::mix::cost_q16;
    let k = 1usize << (3 * digits);
    let mut pair = vec![0u64; k * k];
    let mut row = vec![0u64; k];
    let mut col = vec![0u64; k];
    for &(a, b) in train {
        let (a, b) = (prefix(a, digits) as usize, prefix(b, digits) as usize);
        pair[a * k + b] += 1;
        row[a] += 1;
        col[b] += 1;
    }
    let total = train.len() as u64;
    let (mut cond, mut alone) = (0u64, 0u64);
    for &(a, b) in valid {
        let (a, b) = (prefix(a, digits) as usize, prefix(b, digits) as usize);
        cond += cost_q16(pair[a * k + b] + 1, row[a] + k as u64);
        alone += cost_q16(col[b] + 1, total + k as u64);
    }
    let n = valid.len().max(1) as u64;
    (cond * 1000 / 65536 / n, alone * 1000 / 65536 / n)
}

/// The semantic octal address of the words (plan P1): the concepts of the first level with
/// their most frequent words; the gold pairs that share a prefix against chance; the descent
/// (the concept of the word before tells the concept of the word after), against the same
/// measure on addresses made from permuted signatures (control).
///
/// Thresholds fixed before the first run: the gold pairs within a language share their first
/// digit at least 2 × chance; the descent saves at least 0.100 bits per word at 1 digit and the
/// control saves less than 1/3 of it.
fn concepts_measure(
    dict: &Dictionary,
    sigs: &[Block],
    cands: &[u32],
    gold: Option<&BTreeMap<String, Part>>,
    train: &[(u32, u32)],
    valid: &[(u32, u32)],
) -> String {
    use monade_core::concepts::{addresses, prefix, DEPTH};
    use monade_core::mix::mix64;
    let mut out = String::new();
    let addr = addresses(sigs, cands, DEPTH);
    let mut size = [0usize; 8];
    for &c in cands {
        size[prefix(addr[c as usize], 1) as usize] += 1;
    }
    let _ = writeln!(
        out,
        "concepts: {} words · {DEPTH} octal digits · sizes of the first level {:?}",
        cands.len(),
        size
    );
    for d in 0..8u16 {
        let words: Vec<&str> = cands
            .iter()
            .filter(|&&c| prefix(addr[c as usize], 1) == d)
            .take(12)
            .map(|&c| dict.unit(c))
            .collect();
        let _ = writeln!(out, "  {d}: {}", words.join(" "));
    }
    // Chance that two random words share a prefix of `digits` digits.
    let chance = |digits: u32| {
        let mut n: BTreeMap<u16, u64> = BTreeMap::new();
        for &c in cands {
            *n.entry(prefix(addr[c as usize], digits)).or_insert(0) += 1;
        }
        let t = cands.len() as u64;
        n.values().map(|x| x * x).sum::<u64>() * 1000 / (t * t).max(1)
    };
    let pm = |x: u64| format!("{}.{} %", x / 10, x % 10);
    let mut gold_ok = true;
    if let Some(parts) = gold {
        for (name, part) in parts {
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for (&q, set) in &part.gold {
                for &g in set {
                    if q < g {
                        pairs.push((q, g));
                    }
                }
            }
            if pairs.is_empty() {
                continue;
            }
            let mut line = format!("  gold {name} ({} pairs): share", pairs.len());
            for digits in 1..=DEPTH {
                let same = pairs
                    .iter()
                    .filter(|(a, b)| {
                        prefix(addr[*a as usize], digits) == prefix(addr[*b as usize], digits)
                    })
                    .count() as u64;
                let got = same * 1000 / pairs.len() as u64;
                let ch = chance(digits);
                if digits == 1 && name.starts_with("within") && got < 2 * ch {
                    gold_ok = false;
                }
                let _ = write!(line, " · {digits} digit {} (chance {})", pm(got), pm(ch));
            }
            let _ = writeln!(out, "{line}");
        }
        let _ = writeln!(
            out,
            "  gold within a language: first digit ≥ 2 × chance: {}",
            if gold_ok { "PASSED" } else { "FAILED" }
        );
    }
    // Descent, on the real addresses and on addresses of permuted signatures.
    let mut perm: Vec<Block> = sigs.to_vec();
    for i in (1..perm.len()).rev() {
        let j = (mix64(0xc0c ^ i as u64) % (i as u64 + 1)) as usize;
        perm.swap(i, j);
    }
    let control = addresses(&perm, cands, DEPTH);
    let map = |a: &[u16], v: &[(u32, u32)]| -> Vec<(u16, u16)> {
        v.iter()
            .map(|&(x, y)| (a[x as usize], a[y as usize]))
            .collect()
    };
    let (tr, va) = (map(&addr, train), map(&addr, valid));
    let (ctr, cva) = (map(&control, train), map(&control, valid));
    let _ = writeln!(
        out,
        "  descent (concept of the word after, given the concept of the word before): {} training pairs · {} validation pairs",
        train.len(),
        valid.len()
    );
    let mut saved1 = (0i64, 0i64);
    let mb = |x: i64| {
        format!(
            "{}{}.{:03}",
            if x < 0 { "-" } else { "" },
            x.abs() / 1000,
            x.abs() % 1000
        )
    };
    for digits in 1..=DEPTH {
        let (c, a) = descent_bits(&tr, &va, digits);
        let (cc, ca) = descent_bits(&ctr, &cva, digits);
        let (save, csave) = (a as i64 - c as i64, ca as i64 - cc as i64);
        if digits == 1 {
            saved1 = (save, csave);
        }
        let _ = writeln!(
            out,
            "    {digits} digit: {} bits given the word before vs {} alone (saves {}) · control {} vs {} (saves {})",
            mb(c as i64),
            mb(a as i64),
            mb(save),
            mb(cc as i64),
            mb(ca as i64),
            mb(csave)
        );
    }
    let ok = saved1.0 >= 100 && saved1.1 * 3 < saved1.0;
    let _ = writeln!(
        out,
        "  descent at 1 digit: saves ≥ 0.100 bits, control < 1/3: {}",
        if ok { "PASSED" } else { "FAILED" }
    );
    out
}

/// Counts of targets per context, for a Witten-Bell estimate backed off to a coarser model.
#[derive(Default)]
struct Wb {
    pair: HashMap<(u64, u16), u64>,
    /// Per context: samples and distinct targets.
    row: HashMap<u64, (u64, u64)>,
}

impl Wb {
    fn new(samples: impl Iterator<Item = (u64, u16)>) -> Wb {
        let mut w = Wb::default();
        for (c, t) in samples {
            let n = w.pair.entry((c, t)).or_insert(0);
            *n += 1;
            let r = w.row.entry(c).or_insert((0, 0));
            r.0 += 1;
            r.1 += u64::from(*n == 1);
        }
        w
    }

    /// The probability of `t` in `c` as (numerator, denominator), backed off to `back`.
    fn prob(&self, c: u64, t: u16, back: (u64, u64)) -> (u64, u64) {
        let (r, u) = self.row.get(&c).copied().unwrap_or((0, 0));
        if r == 0 {
            return back;
        }
        let n = self.pair.get(&(c, t)).copied().unwrap_or(0);
        // (n + u · b/B) / (r + u) = (n·B + u·b) / ((r + u)·B)
        let num = u128::from(n) * u128::from(back.1) + u128::from(u) * u128::from(back.0);
        let den = u128::from(r + u) * u128::from(back.1);
        // Scale into u64.
        let shift = (128 - den.leading_zeros()).saturating_sub(62);
        ((num >> shift).max(1) as u64, (den >> shift) as u64)
    }
}

/// Millibits per sample of a list of (numerator, denominator) probabilities.
fn millibits(probs: &[(u64, u64)]) -> u64 {
    let c: u64 = probs
        .iter()
        .map(|&(n, d)| monade_core::mix::cost_q16(n, d))
        .sum();
    c * 1000 / 65536 / probs.len().max(1) as u64
}

/// Concepts of higher order (plan P1, round 6; estimates: Witten-Bell, backed off to the word
/// before, then to the word alone): the last 8 words before a word, as the bundle
/// of the centres of their concepts (`bag`: majority alone; `ordered`: each bound to its
/// place, vsa.rs), organized by 8 for 3 levels with the same function as the words (the
/// concept of the group: a semantic field). Measured: the bits of the concept of the word
/// after (3 digits) given the concept of the word before, and given it with the concept of
/// the group (1 or 2 digits); control: the groups made from permuted concept centres.
///
/// Thresholds fixed before the first run: PASSED if, for bag or ordered, the group at 2
/// digits saves at least 0.050 bits over the word before alone, and the control saves less
/// than 1/3 of it.
fn groups_measure(sigs: &[Block], cands: &[u32], train: &[Vec<u32>], valid: &[Vec<u32>]) -> String {
    use monade_core::concepts::{organize, prefix, Tree, DEPTH, NONE};
    use monade_core::mix::mix64;
    use monade_core::vsa::Roles;
    use monade_core::word::{majority, Word};
    const SAMPLE: usize = 30_000;
    let mut out = String::new();
    let (addr, tree) = organize(sigs, cands, DEPTH, &Tree::default(), &[]);
    let centre = |a: u16| tree.centre(a, DEPTH).unwrap_or(Block::ZERO);
    // Centres permuted among the concepts (control).
    let mut perm: Vec<u16> = (0..512).collect();
    for i in (1..perm.len()).rev() {
        let j = (mix64(0x9a7 ^ i as u64) % (i as u64 + 1)) as usize;
        perm.swap(i, j);
    }
    let roles = Roles::new(&Space::genesis());
    let bag = |parts: &[Block]| {
        let mut all: Vec<&[Word]> = parts.iter().map(|b| &b.0[..]).collect();
        let tie = roles.tie();
        if all.len().is_multiple_of(2) {
            all.push(&tie.0[..]);
        }
        let mut o = Block::ZERO;
        majority(&all, &mut o.0).expect("parts");
        o
    };
    // The group vector before each position >= 8 of a run of words.
    let vectors = |runs: &[Vec<u32>], ordered: bool, control: bool| -> Vec<Vec<Block>> {
        runs.iter()
            .map(|r| {
                (8..r.len())
                    .map(|t| {
                        let parts: Vec<Block> = r[t - 8..t]
                            .iter()
                            .map(|&w| {
                                let a = addr[w as usize];
                                let a = if control && a != NONE {
                                    perm[a as usize]
                                } else {
                                    a
                                };
                                centre(a)
                            })
                            .collect();
                        if ordered {
                            roles.bundle(&parts).expect("8 parts")
                        } else {
                            bag(&parts)
                        }
                    })
                    .collect()
            })
            .collect()
    };
    let _ = writeln!(
        out,
        "groups (concepts of higher order): {} training runs of words · {} validation runs",
        train.len(),
        valid.len()
    );
    // Samples: (concept of w-1, concept of the word), and the group at 1 and 2 digits.
    let samples = |runs: &[Vec<u32>], g: &[Vec<u16>]| -> Vec<(u16, u16, u16)> {
        let mut v = Vec::new();
        for (r, gs) in runs.iter().zip(g) {
            for (t, &ga) in (8..r.len()).zip(gs) {
                v.push((addr[r[t - 1] as usize], addr[r[t] as usize], ga));
            }
        }
        v
    };
    let mut pass = false;
    for ordered in [false, true] {
        let name = if ordered { "ordered" } else { "bag" };
        let mut saved = [0i64; 2];
        for control in [false, true] {
            let tv = vectors(train, ordered, control);
            let flat: Vec<Block> = tv.iter().flatten().copied().collect();
            let step = (flat.len() / SAMPLE).max(1);
            let pick: Vec<Block> = flat.iter().step_by(step).copied().collect();
            let ids: Vec<u32> = (0..pick.len() as u32).collect();
            let (_, gtree) = organize(&pick, &ids, DEPTH, &Tree::default(), &[]);
            let loc = |vs: &[Vec<Block>]| -> Vec<Vec<u16>> {
                vs.iter()
                    .map(|r| r.iter().map(|v| gtree.locate(v, DEPTH)).collect())
                    .collect()
            };
            let tg = loc(&tv);
            let vg = loc(&vectors(valid, ordered, control));
            let ts = samples(train, &tg);
            let vs = samples(valid, &vg);
            // Models (Witten-Bell): word after alone (add-one), given w-1, given the group,
            // given w-1 and the group (backed off to w-1).
            let mut uni = vec![0u64; 513];
            for x in &ts {
                uni[usize::from(x.1.min(512))] += 1;
            }
            let total = ts.len() as u64;
            let p0 = |t: u16| (uni[usize::from(t.min(512))] + 1, total + 513);
            let m1 = Wb::new(ts.iter().map(|x| (u64::from(x.0), x.1)));
            let alone = millibits(&vs.iter().map(|x| p0(x.1)).collect::<Vec<_>>());
            let p1 = |x: &(u16, u16, u16)| m1.prob(u64::from(x.0), x.1, p0(x.1));
            let w1 = millibits(&vs.iter().map(p1).collect::<Vec<_>>());
            let mut line = format!(
                "  {name}{}: word after alone {} · given w-1 {}",
                if control { " (control)" } else { "" },
                alone,
                w1
            );
            for d in 1..=2u32 {
                let gk = |x: &(u16, u16, u16)| u64::from(prefix(x.2, d));
                let bk = |x: &(u16, u16, u16)| u64::from(x.0) << 16 | gk(x);
                let mg = Wb::new(ts.iter().map(|x| (gk(x), x.1)));
                let mb = Wb::new(ts.iter().map(|x| (bk(x), x.1)));
                let galone = millibits(
                    &vs.iter()
                        .map(|x| mg.prob(gk(x), x.1, p0(x.1)))
                        .collect::<Vec<_>>(),
                );
                let both = millibits(
                    &vs.iter()
                        .map(|x| mb.prob(bk(x), x.1, p1(x)))
                        .collect::<Vec<_>>(),
                );
                if d == 2 {
                    saved[usize::from(control)] = w1 as i64 - both as i64;
                }
                let _ = write!(
                    line,
                    " · group {d} digit alone {galone} · w-1 + group {d} digit {both} (saves {})",
                    w1 as i64 - both as i64
                );
            }
            let _ = writeln!(out, "{line} (millibits)");
        }
        let ok = saved[0] >= 50 && saved[1] * 3 < saved[0];
        pass |= ok;
        let _ = writeln!(
            out,
            "  {name}: group at 2 digits saves {} millibits, control {} (≥ 50, control < 1/3): {}",
            saved[0],
            saved[1],
            if ok { "PASSED" } else { "FAILED" }
        );
    }
    let _ = writeln!(
        out,
        "  gate of the concepts of higher order: {}",
        if pass { "PASSED" } else { "FAILED" }
    );
    out
}

pub fn run(corpus: &Path, s: &Settings) -> Result<String, String> {
    s.sig.check().map_err(|e| e.to_string())?;
    bench::ready(corpus)?;
    let all = bench::works(corpus).map_err(|e| format!("{}: {e}", corpus.display()))?;
    let train = training(&all);
    let mut out = String::new();
    let st = &s.sig;
    let _ = writeln!(
        out,
        "words: window ±{} · positions {} · keep {} · top {} · center {}",
        st.window,
        if st.positions { "yes" } else { "no (bag)" },
        st.keep.name(),
        st.top,
        if st.center { "yes" } else { "no" }
    );

    // Pass 1: count.
    let start = Instant::now();
    let mut counts = Counts::default();
    let mut used: Vec<&Work> = Vec::new();
    let mut bytes = 0u64;
    for (w, item) in train.iter().zip(prefetch(&train)) {
        if s.limit.is_some_and(|l| bytes >= l) {
            break;
        }
        let (_, text, _) = item.map_err(|e| e.to_string())?;
        bytes += text.len() as u64;
        counts.add_text(&text, st.keep);
        used.push(w);
    }
    let count_ms = start.elapsed().as_millis();
    let dict = Dictionary::top(&counts, st.top);
    let distinct = counts.len();
    drop(counts);

    // Pass 2: learn.
    let start = Instant::now();
    let mut learner = Learner::new(dict, &Space::genesis(), *st).map_err(|e| e.to_string())?;
    for item in prefetch(&used) {
        let (_, text, _) = item.map_err(|e| e.to_string())?;
        learner.learn(&text);
    }
    let learn_ms = start.elapsed().as_millis();
    let start = Instant::now();
    let sigs = learner.signatures();
    let read_ms = start.elapsed().as_millis();
    let dict = learner.dictionary();
    let cands: Vec<u32> = (0..dict.len() as u32)
        .filter(|&i| is_word(dict.unit(i)))
        .collect();
    let last = dict.len().saturating_sub(1) as u32;
    let _ = writeln!(
        out,
        "corpus {}: {} training works read ({} MB) · {distinct} distinct units · dictionary {} (least frequent: {} times) · {} words",
        corpus.display(),
        used.len(),
        bytes >> 20,
        dict.len(),
        dict.count(last),
        cands.len()
    );
    let _ = writeln!(
        out,
        "time: count {count_ms} ms · learn {learn_ms} ms · signatures {read_ms} ms · memory of the learner {} MB",
        learner.memory_bytes() >> 20
    );

    for w in &s.near {
        match dict.id(w) {
            None => {
                let _ = writeln!(out, "near {w}: not in the dictionary");
            }
            Some(q) => {
                let nn = nearest(&sigs, &sigs[q as usize], &cands, NEAREST, Some(q));
                let list: Vec<String> = nn
                    .iter()
                    .map(|(c, d)| format!("{} {d}", dict.unit(*c)))
                    .collect();
                let _ = writeln!(
                    out,
                    "near {w} ({} times): {}",
                    dict.count(q),
                    list.join(" · ")
                );
            }
        }
    }
    let mut gold_parts = None;
    if let Some(g) = &s.gold {
        let text = std::fs::read_to_string(g).map_err(|e| format!("{}: {e}", g.display()))?;
        out.push_str(&measure(&text, dict, &sigs, &cands)?);
        gold_parts = Some(read_gold(&text, dict)?);
    }
    if s.concepts {
        let is_cand: Vec<bool> = (0..dict.len() as u32)
            .map(|i| is_word(dict.unit(i)))
            .collect();
        // Pairs of words next to each other (signs and other units break a pair).
        let pairs = |ids: &[Option<u32>], into: &mut Vec<(u32, u32)>| {
            for w in ids.windows(2) {
                if let [Some(a), Some(b)] = *w {
                    if is_cand[a as usize] && is_cand[b as usize] {
                        into.push((a, b));
                    }
                }
            }
        };
        let mut train_pairs: Vec<(u32, u32)> = Vec::new();
        for item in prefetch(&used) {
            let (_, text, _) = item.map_err(|e| e.to_string())?;
            pairs(&dict.stream(&text, st.keep), &mut train_pairs);
        }
        let valid: Vec<&Work> = all
            .iter()
            .filter(|w| bench::split(w.bucket) == "validation")
            .collect();
        let mut valid_pairs: Vec<(u32, u32)> = Vec::new();
        for item in prefetch(&valid) {
            let (_, text, _) = item.map_err(|e| e.to_string())?;
            pairs(&dict.stream(&text, st.keep), &mut valid_pairs);
        }
        out.push_str(&concepts_measure(
            dict,
            &sigs,
            &cands,
            gold_parts.as_ref(),
            &train_pairs,
            &valid_pairs,
        ));
    }
    if s.vsa {
        let valid: Vec<&Work> = all
            .iter()
            .filter(|w| bench::split(w.bucket) == "validation")
            .collect();
        let mut windows: Vec<[u32; 8]> = Vec::new();
        let is_cand: Vec<bool> = (0..dict.len() as u32)
            .map(|i| is_word(dict.unit(i)))
            .collect();
        for item in prefetch(&valid) {
            let (_, text, _) = item.map_err(|e| e.to_string())?;
            let ids = dict.stream(&text, st.keep);
            // Windows of 8 consecutive words of the dictionary, not overlapping.
            let mut run: Vec<u32> = Vec::new();
            for id in ids {
                match id.filter(|&i| is_cand[i as usize]) {
                    Some(i) => {
                        run.push(i);
                        if run.len() == 8 {
                            let mut w = [0u32; 8];
                            w.copy_from_slice(&run);
                            windows.push(w);
                            run.clear();
                        }
                    }
                    None => run.clear(),
                }
            }
        }
        let index: Vec<Block> = (0..dict.len() as u32)
            .map(|i| learner.index(i).unwrap_or(Block::ZERO))
            .collect();
        out.push_str(&vsa_measure(&index, &sigs, &cands, &windows));
    }
    if s.predict {
        let is_cand: Vec<bool> = (0..dict.len() as u32)
            .map(|i| is_word(dict.unit(i)))
            .collect();
        // Training: pairs of units seen, successors (words) of each unit.
        let mut seen: HashSet<u64> = HashSet::new();
        let mut pairs: HashMap<u64, u32> = HashMap::new();
        for item in prefetch(&used) {
            let (_, text, _) = item.map_err(|e| e.to_string())?;
            let ids = dict.stream(&text, st.keep);
            for w in ids.windows(2) {
                if let [Some(a), Some(b)] = *w {
                    let key = u64::from(a) << 32 | u64::from(b);
                    seen.insert(key);
                    if is_cand[b as usize] {
                        *pairs.entry(key).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut list: Vec<(u32, u32, u32)> = pairs
            .into_iter()
            .map(|(k, c)| ((k >> 32) as u32, c, k as u32))
            .collect();
        list.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(y.1.cmp(&x.1)).then(x.2.cmp(&y.2)));
        let mut succ: Vec<Vec<u32>> = vec![Vec::new(); dict.len()];
        for (a, _, b) in list {
            if succ[a as usize].len() < NEAREST {
                succ[a as usize].push(b);
            }
        }
        let valid: Vec<&Work> = all
            .iter()
            .filter(|w| bench::split(w.bucket) == "validation")
            .collect();
        let mut samples: Vec<Sample> = Vec::new();
        for item in prefetch(&valid) {
            let (_, text, _) = item.map_err(|e| e.to_string())?;
            let ids = dict.stream(&text, st.keep);
            for w in ids.windows(4) {
                if let [Some(a), Some(b), Some(c), Some(t)] = *w {
                    if is_cand[t as usize] {
                        samples.push([a, b, c, t]);
                    }
                }
            }
        }
        let index: Vec<Block> = (0..dict.len() as u32)
            .map(|i| learner.index(i).unwrap_or(Block::ZERO))
            .collect();
        out.push_str(&predict_measure(
            &index, &sigs, &cands, &samples, &seen, &succ,
        ));
    }
    if s.groups {
        let is_cand: Vec<bool> = (0..dict.len() as u32)
            .map(|i| is_word(dict.unit(i)))
            .collect();
        // Runs of words of the dictionary (signs skipped, other units break a run).
        let runs = |ids: &[Option<u32>], into: &mut Vec<Vec<u32>>| {
            let mut run: Vec<u32> = Vec::new();
            for id in ids {
                match id {
                    Some(i) if is_cand[*i as usize] => run.push(*i),
                    Some(_) => {}
                    None => {
                        if run.len() > 8 {
                            into.push(std::mem::take(&mut run));
                        }
                        run.clear();
                    }
                }
            }
            if run.len() > 8 {
                into.push(run);
            }
        };
        let mut train_runs: Vec<Vec<u32>> = Vec::new();
        for item in prefetch(&used) {
            let (_, text, _) = item.map_err(|e| e.to_string())?;
            runs(&dict.stream(&text, st.keep), &mut train_runs);
        }
        let valid: Vec<&Work> = all
            .iter()
            .filter(|w| bench::split(w.bucket) == "validation")
            .collect();
        let mut valid_runs: Vec<Vec<u32>> = Vec::new();
        for item in prefetch(&valid) {
            let (_, text, _) = item.map_err(|e| e.to_string())?;
            runs(&dict.stream(&text, st.keep), &mut valid_runs);
        }
        out.push_str(&groups_measure(&sigs, &cands, &train_runs, &valid_runs));
    }
    if let Some(path) = &s.out {
        let text = signatures_text(st, dict, &sigs, &cands);
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        let _ = writeln!(
            out,
            "signatures of {} words written to {}",
            cands.len(),
            path.display()
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use monade_core::signature::Keep;

    #[test]
    fn bands() {
        assert_eq!(
            (band(0), band(1), band(2), band(3), band(1024)),
            (0, 0, 1, 1, 10)
        );
    }

    #[test]
    fn words_on_a_tiny_corpus() {
        let dir = std::env::temp_dir().join(format!("monade-words-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..40 {
            let t = format!(
                "the king {i} spoke. the queen {i} spoke. a dog ran; a cat ran. the king and the queen.\n"
            )
            .repeat(20);
            std::fs::write(dir.join(format!("w{i}.txt")), t).unwrap();
        }
        let side = dir.with_extension("side");
        let _ = std::fs::remove_dir_all(&side);
        std::fs::create_dir_all(&side).unwrap();
        let gold = side.join("gold.txt");
        std::fs::write(
            &gold,
            "# test\nen king en queen\nen dog en cat\nen king de König\n",
        )
        .unwrap();
        let out_file = side.join("sigs.txt");
        let s = Settings {
            sig: monade_core::signature::Settings {
                window: 2,
                keep: Keep::NoSpace,
                top: 1000,
                ..Default::default()
            },
            limit: None,
            out: Some(out_file.clone()),
            near: vec!["king".into(), "nowhere".into()],
            gold: Some(gold),
            vsa: true,
            predict: true,
            concepts: true,
            groups: true,
        };
        let out = run(&dir, &s).unwrap();
        assert!(out.contains("near king"), "{out}");
        assert!(out.contains("near nowhere: not in the dictionary"), "{out}");
        assert!(out.contains("T6 (a) within language:"), "{out}");
        assert!(out.contains("random vectors, random groups"), "{out}");
        assert!(out.contains("gate (≥ +2.0 points"), "{out}");
        assert!(out.contains("descent at 1 digit"), "{out}");
        assert!(
            out.contains("gate of the concepts of higher order"),
            "{out}"
        );
        assert!(out.contains("times): queen 92"), "{out}");
        assert!(
            out.contains("missing (not in the dictionary): king/König"),
            "{out}"
        );
        let saved = std::fs::read_to_string(&out_file).unwrap();
        let line = saved.lines().find(|l| l.ends_with(" king")).unwrap();
        assert_eq!(line.split(' ').next().unwrap().len(), 128);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&side);
    }
}
