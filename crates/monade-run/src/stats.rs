//! How sure a bench number is: intervals over the held-out works (bootstrap), integers only.
//!
//! A bench measures a few dozen works; another choice of works would give other numbers. The
//! **interval** of a run resamples its works with replacement ([`ROUNDS`] times, a fixed seed)
//! and keeps the middle 95 % of the bits per character. The **paired comparison** of two runs
//! on the same works ([`compare`]) resamples the works once for both, so what the works have in
//! common cancels: the difference of B minus A with its 95 % interval; when the interval does
//! not hold 0, the difference is not an accident of the works chosen.
//!
//! **Per-work file** (`bench --per-work FILE`), UTF-8 text: `#` lines are comments; then one
//! line per held-out work of the frozen-global measure: the work id, its characters, its cost
//! in Q16 bits (divide by 65536), separated by spaces.

use monade_core::mix::mix64;
use std::fmt::Write as _;

/// Resamplings of the bootstrap.
pub const ROUNDS: u64 = 2000;

/// One work of a run: id, characters, cost (Q16 bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Work {
    pub id: String,
    pub chars: u64,
    pub cost_q16: u64,
}

/// Micro-bits per character of a cost over characters.
fn micro(cost_q16: i128, chars: u64) -> i128 {
    if chars == 0 {
        0
    } else {
        cost_q16 * 1_000_000 / (i128::from(chars) << 16)
    }
}

/// A micro-bpc number as bits per character with 3 decimals (rounded toward zero), signed.
pub fn fmt_micro(x: i128) -> String {
    let sign = if x < 0 { "-" } else { "" };
    let a = x.unsigned_abs() / 1000;
    format!("{sign}{}.{:03}", a / 1000, a % 1000)
}

/// The resampled indices of round `r` of `n` works.
fn resample(r: u64, n: usize) -> impl Iterator<Item = usize> {
    (0..n as u64).map(move |k| (mix64(0xb007 ^ (r << 32) ^ k) % n as u64) as usize)
}

/// The 2.5 % and 97.5 % points of sorted values.
fn middle(mut v: Vec<i128>) -> (i128, i128) {
    v.sort_unstable();
    let n = v.len();
    if n == 0 {
        return (0, 0);
    }
    (v[n * 25 / 1000], v[(n * 975 / 1000).min(n - 1)])
}

/// The 95 % interval of the bits per character of a run (micro-bpc).
///
/// # Example
///
/// ```ignore
/// let w = |c| Work { id: String::new(), chars: 1000, cost_q16: c };
/// let (lo, hi) = interval(&[w(65536 * 1800), w(65536 * 2200)]);
/// assert!(lo >= 1_800_000 && hi <= 2_200_000);
/// ```
pub fn interval(works: &[Work]) -> (i128, i128) {
    let v = (0..ROUNDS)
        .map(|r| {
            let (mut c, mut n) = (0i128, 0u64);
            for i in resample(r, works.len()) {
                c += i128::from(works[i].cost_q16);
                n += works[i].chars;
            }
            micro(c, n)
        })
        .collect();
    middle(v)
}

/// The per-work file of a run.
pub fn per_work_text(works: &[Work]) -> String {
    let mut out = String::from("# monade bench per-work frozen-global: id chars cost_q16\n");
    for w in works {
        let _ = writeln!(out, "{} {} {}", w.id, w.chars, w.cost_q16);
    }
    out
}

/// Reads a per-work file.
pub fn read_per_work(text: &str) -> Result<Vec<Work>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let bad = || format!("line {}: expected ID CHARS COST, got `{line}`", n + 1);
        let [id, c, q] = f[..] else {
            return Err(bad());
        };
        out.push(Work {
            id: id.to_string(),
            chars: c.parse().map_err(|_| bad())?,
            cost_q16: q.parse().map_err(|_| bad())?,
        });
    }
    Ok(out)
}

/// The paired comparison of two runs on the same works: the report (B minus A).
pub fn compare(a: &[Work], b: &[Work]) -> Result<String, String> {
    let mut pairs: Vec<(&Work, &Work)> = Vec::new();
    for x in a {
        if let Some(y) = b.iter().find(|y| y.id == x.id) {
            if y.chars != x.chars {
                return Err(format!("work {}: different characters in A and B", x.id));
            }
            pairs.push((x, y));
        }
    }
    if pairs.is_empty() {
        return Err("no work in common".into());
    }
    let total = |f: &dyn Fn(&(&Work, &Work)) -> u64| -> (i128, u64) {
        let c = pairs.iter().map(|p| i128::from(f(p))).sum();
        (c, pairs.iter().map(|p| p.0.chars).sum())
    };
    let (ca, n) = total(&|p| p.0.cost_q16);
    let (cb, _) = total(&|p| p.1.cost_q16);
    let diff = micro(cb - ca, n);
    let v = (0..ROUNDS)
        .map(|r| {
            let (mut d, mut m) = (0i128, 0u64);
            for i in resample(r, pairs.len()) {
                d += i128::from(pairs[i].1.cost_q16) - i128::from(pairs[i].0.cost_q16);
                m += pairs[i].0.chars;
            }
            micro(d, m)
        })
        .collect();
    let (lo, hi) = middle(v);
    let better = pairs.iter().filter(|p| p.1.cost_q16 < p.0.cost_q16).count();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "compare     {} works in common (A {} · B {}) · {n} characters",
        pairs.len(),
        a.len(),
        b.len()
    );
    let _ = writeln!(
        out,
        "A           {} bpc · B {} bpc",
        fmt_micro(micro(ca, n)),
        fmt_micro(micro(cb, n))
    );
    let _ = writeln!(
        out,
        "B − A       {} bpc · 95 % interval {} … {} (bootstrap over the works, {ROUNDS} rounds) · B better in {} of {} works",
        fmt_micro(diff),
        fmt_micro(lo),
        fmt_micro(hi),
        better,
        pairs.len()
    );
    let verdict = if hi < 0 {
        "B is better: the interval is below 0"
    } else if lo > 0 {
        "B is worse: the interval is above 0"
    } else {
        "not distinguishable: the interval holds 0"
    };
    let _ = writeln!(out, "verdict     {verdict}");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(id: &str, chars: u64, bpc_milli: u64) -> Work {
        Work {
            id: id.into(),
            chars,
            cost_q16: chars * bpc_milli * 65536 / 1000,
        }
    }

    #[test]
    fn the_interval_holds_the_mean() {
        let ws: Vec<Work> = (0..30)
            .map(|i| w(&format!("w{i}"), 1000, 1700 + i * 10))
            .collect();
        let (lo, hi) = interval(&ws);
        assert!(lo < 1_845_000 && hi > 1_845_000, "{lo} {hi}");
        assert!(lo > 1_700_000 && hi < 1_990_000);
    }

    #[test]
    fn a_better_run_on_every_work_is_better() {
        let a: Vec<Work> = (0..30)
            .map(|i| w(&format!("w{i}"), 1000, 1700 + i * 10))
            .collect();
        let b: Vec<Work> = (0..30)
            .map(|i| w(&format!("w{i}"), 1000, 1690 + i * 10))
            .collect();
        let r = compare(&a, &b).unwrap();
        assert!(r.contains("B is better"), "{r}");
        assert!(r.contains("-0.010"), "{r}");
        let same = compare(&a, &a).unwrap();
        assert!(same.contains("not distinguishable"), "{same}");
    }

    #[test]
    fn the_file_reads_back() {
        let a = vec![w("x", 10, 2000), w("y", 20, 1500)];
        assert_eq!(read_per_work(&per_work_text(&a)).unwrap(), a);
        assert!(read_per_work("x 1").is_err());
    }
}
