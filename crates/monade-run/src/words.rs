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
use std::collections::{BTreeMap, BTreeSet};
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
    if let Some(g) = &s.gold {
        let text = std::fs::read_to_string(g).map_err(|e| format!("{}: {e}", g.display()))?;
        out.push_str(&measure(&text, dict, &sigs, &cands)?);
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
        };
        let out = run(&dir, &s).unwrap();
        assert!(out.contains("near king"), "{out}");
        assert!(out.contains("near nowhere: not in the dictionary"), "{out}");
        assert!(out.contains("T6 (a) within language:"), "{out}");
        assert!(out.contains("random vectors, random groups"), "{out}");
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
