//! `monade-run learn`: the saved mind reads the training works of a corpus.
//!
//! Only the training split (never validation, never the sealed test), in the fixed
//! order of [`bench::training`]. Resumable: the works already read are listed in the
//! arena `learned`, saved with the mind under one manifest; a new run goes on from there.
//! Works listed in an exclude list (by [`bench::work_key`]: Wikidata id, else file stem) are
//! never read: the held-out works of another corpus (`bench --write-held`) stay unseen.

use crate::{bench, mindstore};
use monade_core::mind::Mind;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// The settings of a learning run.
pub struct Settings {
    /// Memory ceiling of the mind, in bytes.
    pub memory: u64,
    /// Stop after so many bytes read in this run (none: all).
    pub limit: Option<u64>,
    /// Save after every so many bytes read.
    pub save_every: u64,
    /// Keys of works never to read ([`bench::work_key`]); empty: none.
    pub exclude: BTreeSet<String>,
}

/// The keys in an exclude list: one per line; blank lines and lines starting with `#` are
/// skipped; spaces around a key are ignored.
pub fn parse_exclude(text: &str) -> BTreeSet<String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect()
}

/// The keys in the exclude list `file`, or what went wrong, in words.
pub fn read_exclude(file: &Path) -> Result<BTreeSet<String>, String> {
    std::fs::read(file)
        .map(|b| parse_exclude(&String::from_utf8_lossy(&b)))
        .map_err(|e| format!("cannot read the exclude list {}: {e}", file.display()))
}

fn read_learned(dir: &Path) -> BTreeSet<String> {
    mindstore::load_learned(dir)
        .map(|b| {
            String::from_utf8_lossy(&b)
                .lines()
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Saves the mind and the list of works read, as one.
fn save(dir: &Path, mind: &Mind, learned: &BTreeSet<String>) -> Result<(), String> {
    let mut text = String::new();
    for id in learned {
        text.push_str(id);
        text.push('\n');
    }
    mindstore::save_with(dir, mind, text.as_bytes()).map_err(|e| e.to_string())
}

/// How many training works there are and how many the mind in `dir` has read.
pub fn status(corpus: &Path, dir: &Path) -> String {
    let Ok(all) = bench::works(corpus) else {
        return format!("no corpus in {}", corpus.display());
    };
    let count = |s: &str| all.iter().filter(|w| bench::split(w.bucket) == s).count();
    let learned = read_learned(dir);
    let read = bench::training(&all)
        .iter()
        .filter(|w| learned.contains(&w.id))
        .count();
    format!(
        "corpus {}: {} works · training {} · validation {} · test {} (sealed)\nthe mind in {} has read {read} of {} training works\n",
        corpus.display(),
        all.len(),
        count("training"),
        count("validation"),
        count("test"),
        dir.display(),
        count("training")
    )
}

/// Reads the training works not read yet into the mind; saves as it goes.
/// `progress` receives a line after every work; `stop` ends the run after the current work.
pub fn learn(
    corpus: &Path,
    dir: &Path,
    mind: &Mutex<Mind>,
    s: &Settings,
    progress: &dyn Fn(String),
    stop: &AtomicBool,
) -> Result<String, String> {
    bench::ready(corpus)?;
    let all = bench::works(corpus).map_err(|e| e.to_string())?;
    let training = bench::training(&all);
    let excluded = training
        .iter()
        .filter(|w| s.exclude.contains(&bench::work_key(&w.id)))
        .count();
    let todo: Vec<&bench::Work> = {
        let learned = read_learned(dir);
        training
            .into_iter()
            .filter(|w| !learned.contains(&w.id) && !s.exclude.contains(&bench::work_key(&w.id)))
            .collect()
    };
    if !s.exclude.is_empty() {
        progress(format!(
            "excluded · {excluded} training works skipped (listed in the exclude list of {} ids)",
            s.exclude.len()
        ));
    }
    let mut learned = read_learned(dir);
    let lock = || mind.lock().unwrap_or_else(|p| p.into_inner());
    {
        // A new mind gets the table it will learn into (fixed for its life).
        let mut m = lock();
        if m.stats().units == 0 && m.memory_bytes() < s.memory / 2 {
            *m = Mind::with_memory(s.memory);
        }
    }
    let start = Instant::now();
    let (mut bytes, mut since_save, mut n) = (0u64, 0u64, 0usize);
    for item in bench::prefetch(&todo) {
        if stop.load(Ordering::Relaxed) || s.limit.is_some_and(|l| bytes >= l) {
            break;
        }
        let (id, text, _) = item.map_err(|e| e.to_string())?;
        let evicted = {
            let mut m = lock();
            m.learn_bulk(&text);
            m.evicted()
        };
        learned.insert(id.clone());
        n += 1;
        bytes += text.len() as u64;
        since_save += text.len() as u64;
        let secs = start.elapsed().as_secs().max(1);
        progress(format!(
            "running · {n} of {} works · {} MB · {}.{} MB/s · {evicted} records given way for room · {} s · last: {id}",
            todo.len(),
            bytes >> 20,
            bytes * 10 / (secs << 20) / 10,
            bytes * 10 / (secs << 20) % 10,
            start.elapsed().as_secs()
        ));
        if since_save >= s.save_every {
            save(dir, &lock(), &learned)?;
            since_save = 0;
        }
    }
    save(dir, &lock(), &learned)?;
    let (table, evicted) = {
        let m = lock();
        (m.contexts_bytes(), m.evicted())
    };
    let left = todo.len() - n;
    let secs = start.elapsed().as_secs().max(1);
    let skipped = if s.exclude.is_empty() {
        String::new()
    } else {
        format!(" · {excluded} works skipped (excluded)")
    };
    Ok(format!(
        "learned {n} works ({} MB) in {secs} s · {} MB/s · table {} MB · {} records given way for room · {left} works left{skipped}\nmind saved in {}\n",
        bytes >> 20,
        (bytes >> 20) / secs,
        table >> 20,
        evicted,
        dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_only_training_and_resumes() {
        let base = std::env::temp_dir().join(format!("monade-learn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let corpus = base.join("corpus");
        std::fs::create_dir_all(&corpus).unwrap();
        for i in 0..40 {
            std::fs::write(
                corpus.join(format!("w{i}.txt")),
                format!("opera {i}: la selva oscura "),
            )
            .unwrap();
        }
        let dir = base.join("mind");
        let mind = Mutex::new(Mind::new());
        let s = Settings {
            memory: 64 << 20,
            limit: None,
            save_every: 1 << 20,
            exclude: BTreeSet::new(),
        };
        let stop = AtomicBool::new(false);
        let out = learn(&corpus, &dir, &mind, &s, &|_| {}, &stop).unwrap();
        assert!(out.contains("0 works left"), "{out}");
        let all = bench::works(&corpus).unwrap();
        let learned = read_learned(&dir);
        assert_eq!(learned.len(), bench::training(&all).len());
        assert!(all
            .iter()
            .filter(|w| bench::split(w.bucket) != "training")
            .all(|w| !learned.contains(&w.id)));
        let again = learn(&corpus, &dir, &mind, &s, &|_| {}, &stop).unwrap();
        assert!(again.starts_with("learned 0 works"), "{again}");
        assert!(status(&corpus, &dir).contains("has read"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn exclude_lists() {
        let keys = parse_exclude("Q1\n\n  Q2  \r\n# a note\nInferno\nQ1\n");
        let want: BTreeSet<String> = ["Q1", "Q2", "Inferno"].map(String::from).into();
        assert_eq!(keys, want);
        assert!(read_exclude(Path::new("no-such-exclude-list.txt")).is_err());
    }

    #[test]
    fn excluded_works_are_never_read() {
        let base = std::env::temp_dir().join(format!("monade-exclude-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let corpus = base.join("corpus");
        std::fs::create_dir_all(corpus.join("en")).unwrap();
        std::fs::create_dir_all(corpus.join("de")).unwrap();
        for i in 0..40 {
            std::fs::write(
                corpus.join("en").join(format!("en-Q{i}.txt")),
                format!("work {i}: the dark wood "),
            )
            .unwrap();
        }
        for i in 0..10 {
            std::fs::write(
                corpus.join("de").join(format!("h{i:04}.txt")),
                format!("Werk {i}: der dunkle Wald "),
            )
            .unwrap();
        }
        let all = bench::works(&corpus).unwrap();
        let training = bench::training(&all);
        // Exclude every other training work, by Wikidata id or by stem, plus unknown ids.
        let mut exclude: BTreeSet<String> = training
            .iter()
            .step_by(2)
            .map(|w| bench::work_key(&w.id))
            .collect();
        let skipped = exclude.len();
        exclude.insert("Q999999".into());
        let file = base.join("held.txt");
        let mut text = String::from("# held-out works\n");
        for k in &exclude {
            text.push_str(k);
            text.push('\n');
        }
        std::fs::write(&file, text).unwrap();
        let s = Settings {
            memory: 64 << 20,
            limit: None,
            save_every: 1 << 20,
            exclude: read_exclude(&file).unwrap(),
        };
        let dir = base.join("mind");
        let mind = Mutex::new(Mind::new());
        let stop = AtomicBool::new(false);
        let lines = Mutex::new(Vec::new());
        let progress = |l: String| lines.lock().unwrap().push(l);
        let out = learn(&corpus, &dir, &mind, &s, &progress, &stop).unwrap();
        assert!(
            out.contains(&format!("{skipped} works skipped (excluded)")),
            "{out}"
        );
        assert!(out.contains("0 works left"), "{out}");
        assert!(lines.lock().unwrap()[0].contains(&format!("{skipped} training works skipped")));
        let learned = read_learned(&dir);
        assert_eq!(learned.len(), training.len() - skipped);
        for w in &training {
            let key = bench::work_key(&w.id);
            assert_eq!(
                learned.contains(&w.id),
                !s.exclude.contains(&key),
                "{}",
                w.id
            );
        }
        // Resumed, the excluded works stay unread.
        let again = learn(&corpus, &dir, &mind, &s, &|_| {}, &stop).unwrap();
        assert!(again.starts_with("learned 0 works"), "{again}");
        let _ = std::fs::remove_dir_all(&base);
    }
}
