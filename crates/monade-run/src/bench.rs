//! `monade-run bench`: bits per character on held-out works, against gzip.
//!
//! A corpus is a folder of UTF-8 `.txt` files, one work per file. Every work goes
//! to a split by the BLAKE3 hash of its id (its path inside the folder) modulo 10:
//! 0–1 test (sealed: used only when the author opens it), 2 validation, 3–9 training.
//! The mind reads the training works, then is measured on the held-out works, in bits per
//! character. The rows of the report:
//!
//! - `monade frozen-global`: every held-out work is measured by the same trained mind,
//!   untouched ([`Mind::measure_frozen`], before any held-out work is read): each work starts
//!   from the state of the trained mind, its history included (the last units of training);
//!   the sum does not depend on the order of the works.
//! - `monade prequential`: then the mind reads the held-out works in their fixed order,
//!   learning ([`Mind::read`]: every unit is predicted before it is seen); the history of the
//!   units goes on across works (no reset at a work boundary), as it does in training.
//! - `monade cold`: a new mind on the held-out text alone, written as real bytes by the range
//!   coder and decoded back by another new mind.
//! - `plain PPM` and the compressors (`gzip -9`, `xz -9e`, `zstd -19`, `PPMd (7-Zip)`): cold,
//!   on the same held-out text.
//! - `PPMd conditional` (and `xz conditional` when the training fits the 64 MiB window of
//!   `xz -9e`): the compressor sees the same training text as the mind (the same works, in the
//!   same order, the same `--limit`): (size of training + held-out) − (size of training),
//!   over the held-out characters. Not measured from a loaded mind (`--mind`).
//!
//! Text policy: a work is decoded as UTF-8; every invalid sequence is replaced by U+FFFD and
//! counted (the report gives the counts: 0 on a clean corpus). The held-out works are joined
//! as they are, in their fixed order, without separator: the cold rows (monade cold, plain PPM,
//! compressors) all measure these same bytes.
//!
//! With [`Settings::mind`] the bench starts from a saved mind (made by `learn`) instead of
//! training one: the held-out measure is the same, with the same fingerprint, and the loaded
//! mind is never saved back. [`held_ids`] lists the held-out works (validation and test) by
//! their key ([`work_key`]: the Wikidata id, else the file stem), so that `learn --exclude`
//! can keep them out of another corpus.

use flate2::write::GzEncoder;
use flate2::Compression;
use monade_core::mind::{Mind, Reading};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// One work of a corpus.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Work {
    /// The path inside the corpus, with `/`.
    pub id: String,
    /// The file.
    pub path: PathBuf,
    /// The bucket: BLAKE3(id) mod 10.
    pub bucket: u8,
}

/// The split of a bucket.
pub fn split(bucket: u8) -> &'static str {
    match bucket {
        0 | 1 => "test",
        2 => "validation",
        _ => "training",
    }
}

/// The bucket of a work id.
pub fn bucket(id: &str) -> u8 {
    let h = blake3::hash(id.as_bytes());
    let mut b = [0u8; 8];
    b.copy_from_slice(&h.as_bytes()[..8]);
    (u64::from_le_bytes(b) % 10) as u8
}

/// The Wikidata id in a file name (`Q` and digits, alone between word boundaries), if any.
/// A word character is an ASCII letter or digit; the first such id is taken
/// (`en-Q1165434.txt` → `Q1165434`; `hQ12.txt` → none).
pub fn wikidata_id(name: &str) -> Option<&str> {
    let b = name.as_bytes();
    let word = |i: usize| b.get(i).is_some_and(u8::is_ascii_alphanumeric);
    for (i, &c) in b.iter().enumerate() {
        if c != b'Q' || (i > 0 && word(i - 1)) {
            continue;
        }
        let digits = b[i + 1..].iter().take_while(|d| d.is_ascii_digit()).count();
        let end = i + 1 + digits;
        if digits > 0 && !word(end) {
            return Some(&name[i..end]);
        }
    }
    None
}

/// The key of a work, for lists of works across corpora: the Wikidata id in its file name if
/// there is one, else the file name without `.txt` or `.txt.zst` (`en/en-Q42.txt` → `Q42`;
/// `it/Inferno.txt.zst` → `Inferno`). The folders of the id do not count.
pub fn work_key(id: &str) -> String {
    let name = id.rsplit(['/', '\\']).next().unwrap_or(id);
    if let Some(q) = wikidata_id(name) {
        return q.to_string();
    }
    let stem = name.strip_suffix(".zst").unwrap_or(name);
    stem.strip_suffix(".txt").unwrap_or(stem).to_string()
}

/// The keys of the held-out works of a corpus (validation and test), sorted, without repeats.
pub fn held_ids(all: &[Work]) -> Vec<String> {
    let mut ids: Vec<String> = all
        .iter()
        .filter(|w| split(w.bucket) != "training")
        .map(|w| work_key(&w.id))
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

/// Whether a file is a work: `.txt`, or `.txt.zst` (compressed by the corpus builder).
pub fn is_text(p: &Path) -> bool {
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    name.ends_with(".txt") || name.ends_with(".txt.zst")
}

/// Decodes UTF-8: every invalid sequence becomes U+FFFD (as `String::from_utf8_lossy`);
/// returns the text and the number of sequences replaced.
pub fn decode_text(raw: &[u8]) -> (String, u64) {
    let mut text = String::with_capacity(raw.len());
    let mut replaced = 0;
    for chunk in raw.utf8_chunks() {
        text.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            text.push(char::REPLACEMENT_CHARACTER);
            replaced += 1;
        }
    }
    (text, replaced)
}

/// The text of a work (decompressed if `.zst`) and the number of invalid UTF-8 sequences
/// replaced by U+FFFD ([`decode_text`]).
pub fn read_text_counted(p: &Path) -> std::io::Result<(String, u64)> {
    let bytes = std::fs::read(p)?;
    let raw = if p.to_string_lossy().ends_with(".zst") {
        let mut d = ruzstd::decoding::StreamingDecoder::new(bytes.as_slice()).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{}: {e}", p.display()),
            )
        })?;
        let mut v = Vec::new();
        std::io::Read::read_to_end(&mut d, &mut v)?;
        v
    } else {
        bytes
    };
    Ok(decode_text(&raw))
}

/// The text of a work (decompressed if `.zst`; invalid UTF-8 replaced by U+FFFD).
pub fn read_text(p: &Path) -> std::io::Result<String> {
    read_text_counted(p).map(|(t, _)| t)
}

/// A work read by [`prefetch`]: its id, its text, the invalid UTF-8 sequences replaced.
pub type Loaded = (String, String, u64);

/// Reads and decompresses works ahead, in a thread of its own, in the given order: the mind
/// never waits for the disk. Dropping the receiver stops the reader.
pub fn prefetch(works: &[&Work]) -> std::sync::mpsc::Receiver<std::io::Result<Loaded>> {
    let list: Vec<(String, PathBuf)> = works
        .iter()
        .map(|w| (w.id.clone(), w.path.clone()))
        .collect();
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    std::thread::spawn(move || {
        for (id, path) in list {
            let item = read_text_counted(&path).map(|(t, n)| (id, t, n));
            if tx.send(item).is_err() {
                break;
            }
        }
    });
    rx
}

/// The works of a corpus folder, sorted by id.
pub fn works(dir: &Path) -> std::io::Result<Vec<Work>> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d)? {
            let p = e?.path();
            if p.is_dir() {
                stack.push(p);
            } else if is_text(&p) {
                let rel = p.strip_prefix(dir).unwrap_or(&p);
                let id: Vec<String> = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect();
                let id = id.join("/");
                out.push(Work {
                    bucket: bucket(&id),
                    id,
                    path: p,
                });
            }
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

/// Whether `dir` holds a corpus; if not, what to do, in words.
pub fn ready(dir: &Path) -> Result<(), String> {
    let how = "make one from the library of the crawler:\n  cargo run -p monade-run -- tools library export\n(or put .txt files there, one work per file, in subfolders if you like)";
    if !dir.is_dir() {
        return Err(format!(
            "no corpus: the folder {} does not exist;\n{how}",
            dir.display()
        ));
    }
    let all = works(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let train = all.iter().filter(|w| split(w.bucket) == "training").count();
    let valid = all
        .iter()
        .filter(|w| split(w.bucket) == "validation")
        .count();
    if all.is_empty() {
        return Err(format!(
            "no corpus: no .txt file in {};\n{how}",
            dir.display()
        ));
    }
    if train == 0 || valid == 0 {
        return Err(format!(
            "corpus too small: {} works ({train} training, {valid} validation); about 30 works or more are needed",
            all.len()
        ));
    }
    Ok(())
}

/// The settings of a bench.
pub struct Settings {
    /// Measure on the sealed test split instead of validation.
    pub unseal: bool,
    /// Sleep after every so many characters of training (none: never).
    pub sleep_every: Option<u64>,
    /// Stop training after so many bytes (none: all).
    pub limit: Option<u64>,
    /// Largest Hamming distance of a nearest context (0: off).
    pub near: u32,
    /// Largest size of the held-out text measured, in bytes (the frozen benchmark).
    pub held: u64,
    /// Bytes of the table of the trained mind (fixed; when full, the weakest records give way);
    /// also the ceiling of the table of the cold minds.
    pub memory: u64,
    /// Start from the mind saved in this folder (made by `learn`) instead of training one; the
    /// loaded mind is never saved back.
    pub mind: Option<PathBuf>,
    /// Code with the octal mixer (0.9.8, T4) instead of the vote with escapes: the trained,
    /// frozen and cold minds alike.
    pub mixer: bool,
    /// The attention window over words (0.9.12, test A of the neural plan): `Some(0)` on,
    /// `Some(8)` the control (a window of words that skips the last 8), `None` off. Only with
    /// the mixer; the trained, frozen and cold minds alike.
    pub words: Option<usize>,
    /// The concepts of the words in the window (0.9.12, plan P1; `None` off). The addresses
    /// are learned from the first [`CONCEPT_BYTES`] of the training works. Only with the mixer;
    /// the trained, frozen and cold minds alike. Turns the window over words on.
    pub concepts: Option<Concepts>,
    /// The words given a concept from their signature (the most frequent units).
    pub concept_words: usize,
    /// The training text read to learn the signatures before the training.
    pub concept_bytes: u64,
    /// Reorganize the concepts at every sleep, the signatures learning on every training work.
    pub concept_reorganize: bool,
    /// The concepts of the groups of the last 8 words too (plan P1, round 6; with concepts).
    pub groups: bool,
    /// Write the frozen-global cost of every held-out work to this file (for `compare`).
    pub per_work: Option<PathBuf>,
    /// The mixer in training (0.9.12): before each training work is learned in bulk, the mixer
    /// learns on its first so many bytes, coded by the mind as it is (frozen, as a held-out
    /// work is measured); 0: off (bulk learning alone does not teach the mixer).
    pub tune: u64,
    /// Save the trained mind in this folder, with the list of the works it learned, right after
    /// training and before any held-out work is read (0.9.11, P0: the mind saved is the mind
    /// measured frozen, never one that read validation or test text). Not with `mind`.
    pub save: Option<PathBuf>,
    /// Print the census of the trained mind (0.9.11, phase 0 of the memory plan): the table's
    /// records, nodes and leaves by links; per order, the contexts along the training text that
    /// have a record and those whose first guess is their parent's. Training only.
    pub census: bool,
    /// A measure (0.9.12): the mixer leaves out the single contexts whose unit is their
    /// parent's first guess, as if pruned (trained, frozen and cold minds alike).
    pub skip_redundant: bool,
    /// The levels of the neural part of the mixer (0.9.13): the trained, frozen and cold minds
    /// alike (a loaded mind keeps its own).
    pub levels: monade_core::mixer::Levels,
    /// Logos (0.9.13, with two levels): no programs; programs searched on the training text
    /// (`Yes`); the control of the search (targets moved: nothing should pass); the control
    /// of capacity (4 ordinary contexts written by the author in the same slots).
    pub logos: Logos,
    /// The training text read before the search of Logos (the last positions are its data).
    pub logos_bytes: u64,
    /// The exchange of the concepts at every sleep (A2; `None` off): the exchange itself or a
    /// control (targets permuted, random sister digits). With concepts and sleeps.
    pub exchange: Option<monade_core::exchange::Control>,
    /// The programs of Logos grow by mutation at every search (B1).
    pub logos_mutate: bool,
    /// Logos learns inside the sleep of the mind (B2) instead of a search called by the bench.
    pub logos_sleep: bool,
    /// Logos fills the plane of concepts too (B3, three levels and concepts).
    pub concept_logos: bool,
    /// After training, the programs of Logos that entered late see the training they missed
    /// ([`monade_core::mind::Mind::consolidate`]: an epoch for their contexts only).
    pub consolidate: bool,
    /// Logos searches only until this much training text is read (bytes); then the programs
    /// stay and the mixer learns them (a measure of the change of programs late in training).
    pub logos_until: Option<u64>,
    /// The cost of a change of program is measured: the programs kept warm up on the
    /// positions before those searched, a new one starts cold ([`monade_core::mind::Mind::set_logos_warm`]).
    pub logos_warm: bool,
    /// A slot that changes program keeps its weights in the mixer ([`monade_core::mind::Mind::set_logos_weights`]).
    pub logos_weights: bool,
}

/// The words kept for the exchange of the concepts (the last ones read in training).
pub const EXCHANGE_WORDS: usize = 1 << 17;

/// What fills the slots of Logos ([`Settings::logos`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Logos {
    /// Empty slots.
    #[default]
    No,
    /// Programs searched on the training text.
    Yes,
    /// The search with the targets moved (control: nothing should be accepted).
    Control,
    /// Four ordinary contexts of words written by the author (control of capacity).
    Ordinary,
}

/// The positions kept for the search of Logos.
pub const LOGOS_POSITIONS: usize = 65_536;
/// The training text read before the search of Logos, by default.
pub const LOGOS_BYTES: u64 = 2 << 20;

/// The four ordinary contexts of the control of capacity: the last 5 words with the tail, the
/// last 6 words, the concepts (3 digits) of the last 3 words with the tail, the words 1 and 3
/// back with the tail.
fn ordinary_logos() -> Vec<monade_core::mind::LogosSlot> {
    use monade_core::logos::{verify, words_program};
    [
        words_program(&[0, 1, 2, 3, 4], 0, true, 101),
        words_program(&[0, 1, 2, 3, 4, 5], 0, false, 102),
        words_program(&[0, 1, 2], 3, true, 103),
        words_program(&[0, 2], 0, true, 104),
    ]
    .into_iter()
    .enumerate()
    .filter_map(|(i, code)| {
        verify(&code)
            .ok()
            .map(|program| monade_core::mind::LogosSlot {
                slot: i as u8,
                program,
                gain_q16: 0,
            })
    })
    .collect()
}

/// A program of Logos in words: the word positions it reads (with the digits of their
/// concepts), the tail, the group.
fn describe_logos(p: &monade_core::logos::Verified) -> String {
    use monade_core::vector::LogosOp;
    let mut pos = Vec::new();
    let mut digits = Vec::new();
    let (mut tail, mut group) = (false, false);
    for i in p.code() {
        if i.op == LogosOp::Load as u8 {
            match i.mode {
                0 | 1 => {
                    pos.push((i.d[3] + 1).to_string());
                    digits.push(i.d[4]);
                }
                2 => tail = true,
                _ => group = true,
            }
        }
    }
    let same = digits.windows(2).all(|w| w[0] == w[1]);
    let what = match digits.first() {
        _ if !same => format!(
            "words {} back, digits {}",
            pos.join(","),
            digits
                .iter()
                .map(u8::to_string)
                .collect::<Vec<_>>()
                .join(",")
        ),
        None => "no words".to_string(),
        Some(0) => format!("words {} back", pos.join(",")),
        Some(d) => format!("concepts at {d} digits {} back", pos.join(",")),
    };
    format!(
        "{what}{}{}",
        if tail { " + tail" } else { "" },
        if group { " + group" } else { "" }
    )
}

/// Whether a program outside the enumeration was accepted with a gain above every enumerated
/// program accepted (the gate of B3).
fn outside_wins(s: &monade_core::logos::Search) -> bool {
    let best = |out: bool| {
        s.found
            .iter()
            .filter(|f| f.outside == out)
            .map(|f| f.gain_q16)
            .max()
    };
    match (best(true), best(false)) {
        (Some(a), Some(b)) => a > b,
        (Some(_), None) => true,
        _ => false,
    }
}

/// The table of the saved mind (`learn`, Specchio): 6 GB, fixed (16 GB of RAM leave room
/// for the dictionary, the system and Specchio).
pub const MEMORY_DEFAULT: u64 = 6 << 30;
/// The table of the mind trained by `bench`: 3 GB (it may run beside Specchio's mind).
pub const BENCH_MEMORY_DEFAULT: u64 = 3 << 30;
/// The default size of the held-out text measured: 16 MB.
pub const HELD_DEFAULT: u64 = 16 << 20;
/// Whether the bench codes with the octal mixer when not told (0.9.8, T4: measured better by
/// 0.15 bits per character after training, 0.13 cold, and not slower on the held-out measure).
pub const MIXER_DEFAULT: bool = true;

/// The window over words of a mind (see [`Settings::words`]).
fn set_words(mind: &mut Mind, words: Option<usize>) {
    mind.set_words(words.is_some());
    mind.set_words_lag(words.unwrap_or(0));
}

/// The training works, in a fixed order mixed by hash (languages and authors interleaved).
pub fn training(all: &[Work]) -> Vec<&Work> {
    let mut t: Vec<&Work> = all
        .iter()
        .filter(|w| split(w.bucket) == "training")
        .collect();
    t.sort_by_key(|w| *blake3::hash(format!("order {}", w.id).as_bytes()).as_bytes());
    t
}

/// The 7-Zip programs tried, in order.
const SEVEN_ZIP: [&str; 4] = ["7z", "7za", "7zz", r"C:\Program Files\7-Zip\7z.exe"];

/// The 7-Zip settings of the cold `PPMd (7-Zip)` row, as printed.
const PPMD_COLD: &str = "-m0=PPMd -mx=9: order 32, memory chosen by 7-Zip for the file";

/// The window of `xz -9e` (its dictionary): the conditional xz row is measured only when the
/// training text fits in it.
const XZ_WINDOW: u64 = 64 << 20;

/// Bytes written by an external compressor, if it is installed.
fn external(name: &str, input: &Path) -> Option<u64> {
    let tmp = std::env::temp_dir().join(format!("monade-bench-{}.7z", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let out = match name {
        "xz -9e" => std::process::Command::new("xz")
            .args(["-9e", "-c", "-T1"])
            .arg(input)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| o.stdout.len() as u64),
        "zstd -19" => std::process::Command::new("zstd")
            .args(["-19", "-c", "-q"])
            .arg(input)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| o.stdout.len() as u64),
        _ => SEVEN_ZIP
            .iter()
            .find_map(|exe| {
                std::process::Command::new(exe)
                    .args(["a", "-t7z", "-m0=PPMd", "-mx=9", "-bd", "-y"])
                    .arg(&tmp)
                    .arg(input)
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
            })
            .and_then(|_| std::fs::metadata(&tmp).ok())
            .map(|m| m.len()),
    };
    let _ = std::fs::remove_file(&tmp);
    out
}

/// Writes the training works (read again from disk, in the order the mind read them), then
/// `held` if given.
fn feed(w: &mut dyn std::io::Write, train: &[&Work], held: Option<&str>) -> std::io::Result<()> {
    for item in prefetch(train) {
        let (_, text, _) = item?;
        w.write_all(text.as_bytes())?;
    }
    if let Some(h) = held {
        w.write_all(h.as_bytes())?;
    }
    w.flush()
}

/// A compressor of the conditional rows: it reads its standard input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piped {
    /// 7-Zip PPMd, order 32, with this many MB of memory; it writes an archive.
    Ppmd(u64),
    /// `xz -9e`, one thread; it writes to its standard output.
    Xz,
}

/// Bytes written by a compressor fed by [`feed`]; `Err("not installed")` when no program
/// of it starts, `Err("failed")` when it stops with an error.
fn piped(kind: Piped, train: &[&Work], held: Option<&str>) -> Result<u64, &'static str> {
    use std::process::{Command, Stdio};
    let tmp = std::env::temp_dir().join(format!("monade-cond-{}.7z", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let commands: Vec<Command> = match kind {
        Piped::Ppmd(mb) => SEVEN_ZIP
            .iter()
            .map(|exe| {
                let mut c = Command::new(exe);
                c.args([
                    "a",
                    "-t7z",
                    &format!("-m0=PPMd:mem={mb}m:o=32"),
                    "-bd",
                    "-y",
                    "-si",
                ])
                .arg(&tmp)
                .stdout(Stdio::null());
                c
            })
            .collect(),
        Piped::Xz => {
            let mut c = Command::new("xz");
            c.args(["-9e", "-c", "-T1"]).stdout(Stdio::piped());
            vec![c]
        }
    };
    let mut child = commands
        .into_iter()
        .find_map(|mut c| c.stdin(Stdio::piped()).stderr(Stdio::null()).spawn().ok())
        .ok_or("not installed")?;
    let out = child.stdout.take();
    let counter = std::thread::spawn(move || {
        out.map_or(Ok(0), |mut o| std::io::copy(&mut o, &mut std::io::sink()))
    });
    // Standard input is closed at the end of this statement: the compressor ends.
    let fed = child
        .stdin
        .take()
        .map_or(Ok(()), |mut i| feed(&mut i, train, held));
    let ok = child.wait().is_ok_and(|st| st.success());
    let counted = counter.join().ok().and_then(Result::ok);
    let size = match kind {
        Piped::Ppmd(_) => std::fs::metadata(&tmp).ok().map(|m| m.len()),
        Piped::Xz => counted,
    };
    let _ = std::fs::remove_file(&tmp);
    match (fed, ok, size) {
        (Ok(()), true, Some(n)) => Ok(n),
        _ => Err("failed"),
    }
}

/// The conditional size of `held` after `train`, in bytes: (training + held-out) − training.
/// The two xz runs go side by side (about 0.7 GB each); the two PPMd runs one after the other
/// (each takes the memory of the table).
fn conditional(kind: Piped, train: &[&Work], held: &str) -> Result<u64, &'static str> {
    let (alone, both) = match kind {
        Piped::Xz => std::thread::scope(|sc| {
            let alone = sc.spawn(|| piped(kind, train, None));
            let both = piped(kind, train, Some(held));
            (alone.join().unwrap_or(Err("failed")), both)
        }),
        Piped::Ppmd(_) => (piped(kind, train, None), piped(kind, train, Some(held))),
    };
    Ok(both?.saturating_sub(alone?))
}

/// The memory of the conditional PPMd, in MB: the table of the trained mind (the same budget),
/// at most 4095 MB (the largest 7-Zip accepts).
fn ppmd_memory_mb(memory: u64) -> u64 {
    (memory >> 20).clamp(1, 4095)
}

/// The peak resident memory of this process in MB, where the system gives it without new
/// dependencies (Linux: `VmHWM` in `/proc/self/status`); none elsewhere (Windows).
fn peak_rss_mb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb >> 10)
}

/// The frozen-global measure, work by work: every text measured by the same mind, untouched
/// (each starts from the state of `mind`).
pub fn frozen_works(mind: &Mind, texts: &[&str]) -> Vec<Reading> {
    texts.iter().map(|t| mind.measure_frozen(t)).collect()
}

/// The sum of readings.
fn sum(rs: &[Reading]) -> Reading {
    rs.iter().fold(Reading::default(), |mut sum, r| {
        sum.chars += r.chars;
        sum.units += r.units;
        sum.novel += r.novel;
        sum.hits += r.hits;
        sum.cost_q16 += r.cost_q16;
        sum
    })
}

/// The frozen-global measure: every text measured by the same mind, untouched (each starts
/// from the state of `mind`); the sum does not depend on the order of the texts.
#[cfg(test)]
pub fn frozen_global(mind: &Mind, texts: &[&str]) -> Reading {
    sum(&frozen_works(mind, texts))
}

fn milli(bits_x1000: u128, chars: u64) -> u64 {
    if chars == 0 {
        0
    } else {
        (bits_x1000 / u128::from(chars)) as u64
    }
}

/// Megabytes per second with one decimal, as text (integers only).
fn f64_free_mb_s(bytes: u64, ms: u128) -> String {
    let tenths = u128::from(bytes) * 10_000 / (ms.max(1) << 20);
    format!("{}.{}", tenths / 10, tenths % 10)
}

fn fmt_milli(m: u64) -> String {
    format!("{}.{:03}", m / 1000, m % 1000)
}

/// The census of a trained mind along the works it learned (0.9.11, phase 0 of the memory
/// plan): where the bytes of the table go, and how many contexts of each order the training text
/// left, with those that guess first as their parent does.
fn census_report(mind: &Mind, learned: &[&Work]) -> std::io::Result<String> {
    use monade_core::mind::{OrderCensus, MAX_ORDER};
    let sh = mind.table_shape();
    let mut out = String::new();
    let pct = |a: u64, b: u64| (a * 1000).checked_div(b).unwrap_or(0);
    let _ = writeln!(
        out,
        "census      table {} records · in use {} ({}‰) · contexts {} · nodes {} ({}‰ of use)",
        sh.records,
        sh.used,
        pct(sh.used, sh.records),
        sh.heads,
        sh.nodes,
        pct(sh.nodes, sh.used)
    );
    let leaves: u64 = sh.leaf_len.iter().sum();
    let links: u64 = sh
        .leaf_len
        .iter()
        .enumerate()
        .map(|(k, n)| k as u64 * n)
        .sum();
    let _ = writeln!(
        out,
        "census      leaves by links 0…8: {:?} · slots used {}‰ · heads with one link {} ({}‰ of the leaves)",
        sh.leaf_len,
        pct(links, leaves * 8),
        sh.single_heads,
        pct(sh.single_heads, leaves)
    );
    let _ = writeln!(
        out,
        "census      packs {} · single contexts packed {} ({}‰ of the contexts)",
        sh.packs,
        sh.packed,
        pct(sh.packed, sh.heads)
    );
    let mut c = [OrderCensus::default(); MAX_ORDER];
    let mut seen: [monade_core::mix::FixedMap<u64, ()>; MAX_ORDER] = Default::default();
    for w in learned {
        mind.census(&read_text(&w.path)?, &mut c, &mut seen);
    }
    let total: u64 = c.iter().map(|o| o.distinct).sum();
    let _ = writeln!(
        out,
        "census      order: positions · with a record ‰ · distinct contexts (‰ of all) · same first guess as the parent ‰"
    );
    for (k, o) in c.iter().enumerate() {
        let _ = writeln!(
            out,
            "census      {}: {} · {}‰ · {} ({}‰) · {}‰",
            k + 1,
            o.positions,
            pct(o.present, o.positions),
            o.distinct,
            pct(o.distinct, total),
            pct(o.same_best, o.distinct)
        );
    }
    Ok(out)
}

/// How the bench gives the words their concepts ([`Settings::concepts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Concepts {
    /// The addresses of the known words; the rare words by their ending.
    On,
    /// The addresses of the known words only (the rare words: none).
    Exact,
    /// The control: addresses of permuted signatures (endings as `On`).
    Control,
}

/// The words given a concept from their signature by default.
pub const CONCEPT_WORDS: usize = 16_384;

/// The training text read to learn the signatures of the concepts: 18 MB.
pub const CONCEPT_BYTES: u64 = 18 << 20;

/// The concepts of a bench (plan P1): the learner of the signatures of the words, kept to
/// reorganize the concepts at every sleep ([`Settings::concept_reorganize`]).
struct ConceptRun {
    learner: monade_core::signature::Learner,
    /// The words split into concepts (ids of the learner, most frequent first).
    members: Vec<u32>,
    mode: Concepts,
    /// Training works read before the training (their signatures are learned).
    works_read: usize,
    /// Concepts of the groups of words too ([`Settings::groups`]).
    groups: bool,
    /// Sample groups of words (ids of the learner), the most recent kept.
    windows: std::collections::VecDeque<Vec<u32>>,
}

/// The sample groups kept to organize the concepts of the groups.
const GROUP_SAMPLES: usize = 30_000;

impl ConceptRun {
    /// Signatures learned (window 4, positions, centred, the `top` most frequent units) on the
    /// first `bytes` of `works`; then the first organization of the concepts of `mind`.
    fn start(
        works: &[&Work],
        mode: Concepts,
        top: usize,
        bytes: u64,
        groups: bool,
        mind: &mut Mind,
    ) -> std::io::Result<(ConceptRun, String)> {
        use monade_core::signature::{is_word, Counts, Dictionary, Learner};
        let start = Instant::now();
        let st = monade_core::signature::Settings {
            top,
            center: true,
            ..Default::default()
        };
        let mut counts = Counts::default();
        let mut used: Vec<&Work> = Vec::new();
        let mut read = 0u64;
        for (w, item) in works.iter().zip(prefetch(works)) {
            if read >= bytes {
                break;
            }
            let (_, text, _) = item?;
            read += text.len() as u64;
            counts.add_text(&text, st.keep);
            used.push(w);
        }
        let learner = Learner::new(
            Dictionary::top(&counts, st.top),
            &monade_core::space::Space::genesis(),
            st,
        )
        .map_err(|e| std::io::Error::other(e.to_string()))?;
        drop(counts);
        let dict = learner.dictionary();
        let members: Vec<u32> = (0..dict.len() as u32)
            .filter(|&i| is_word(dict.unit(i)))
            .collect();
        let mut run = ConceptRun {
            learner,
            members,
            mode,
            works_read: used.len(),
            groups,
            windows: std::collections::VecDeque::new(),
        };
        for item in prefetch(&used) {
            let (_, text, _) = item?;
            run.learn(&text);
        }
        run.apply(mind);
        let line = format!(
            "{} ({} words, 512 concepts, signatures of the first {} MB of training, {} ms)",
            match mode {
                Concepts::Control => "control: addresses of permuted signatures, rare words by ending",
                Concepts::Exact => "exact: concept of the last word, of the last 2 (3 digits), of the last 3 (2 digits); rare words none",
                Concepts::On => "on: concept of the last word, of the last 2 (3 digits), of the last 3 (2 digits); rare words by ending",
            },
            run.members.len(),
            read >> 20,
            start.elapsed().as_millis()
        );
        Ok((run, line))
    }

    /// Learns the signatures of a text; with groups, keeps sample groups of 8 words (every
    /// 7th position of the runs of words; signs skipped, other units break a run).
    fn learn(&mut self, text: &str) {
        use monade_core::signature::is_word;
        self.learner.learn(text);
        if !self.groups {
            return;
        }
        let dict = self.learner.dictionary();
        let keep = self.learner.settings().keep;
        let mut run: Vec<u32> = Vec::new();
        for (k, id) in dict.stream(text, keep).into_iter().enumerate() {
            match id {
                Some(i) if is_word(dict.unit(i)) => {
                    run.push(i);
                    if run.len() > 8 {
                        run.remove(0);
                    }
                    if run.len() == 8 && k % 7 == 0 {
                        self.windows.push_back(run.clone());
                        if self.windows.len() > GROUP_SAMPLES {
                            self.windows.pop_front();
                        }
                    }
                }
                Some(_) => {}
                None => run.clear(),
            }
        }
    }

    /// Organizes the concepts of `mind` from the signatures as they are now (the control:
    /// permuted), then the concepts of the groups. Returns how many words changed concept.
    fn apply(&self, mind: &mut Mind) -> usize {
        let mut sigs = self.learner.signatures();
        if self.mode == Concepts::Control {
            for i in (1..sigs.len()).rev() {
                let j = (monade_core::mix::mix64(0xc0c ^ i as u64) % (i as u64 + 1)) as usize;
                sigs.swap(i, j);
            }
        }
        let dict = self.learner.dictionary();
        let units: Vec<&str> = (0..dict.len() as u32).map(|i| dict.unit(i)).collect();
        let changed =
            mind.organize_concepts(&sigs, &units, &self.members, self.mode != Concepts::Exact);
        if self.groups {
            let windows: Vec<Vec<&str>> = self
                .windows
                .iter()
                .map(|w| w.iter().map(|&i| units[i as usize]).collect())
                .collect();
            mind.organize_groups(&windows);
        }
        changed
    }
}

/// Runs a bench; returns the report.
pub fn run(dir: &Path, s: &Settings) -> std::io::Result<String> {
    if s.mind.is_some() && s.save.is_some() {
        return Err(std::io::Error::other(
            "save does not go with mind (bench never saves a loaded mind)",
        ));
    }
    let all = works(dir)?;
    let held = if s.unseal { "test" } else { "validation" };
    let (mut mind, train_works) = match &s.mind {
        Some(m) => {
            if !crate::mindstore::exists(m) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("no mind in {}: run `learn` first", m.display()),
                ));
            }
            eprintln!("bench: loading the mind in {}", m.display());
            let mind =
                crate::mindstore::load(m).map_err(|e| std::io::Error::other(e.to_string()))?;
            (mind, Vec::new())
        }
        None => {
            eprintln!("bench: allocating training mind ({} MB)", s.memory >> 20);
            (Mind::with_memory(s.memory), training(&all))
        }
    };
    mind.set_near(s.near);
    mind.set_mixer(s.mixer);
    if s.mind.is_none() {
        mind.set_levels(s.levels);
    }
    if s.logos != Logos::No && s.mind.is_none() && mind.levels() == monade_core::mixer::Levels::One
    {
        return Err(std::io::Error::other("--logos needs --levels 2 or 3"));
    }
    match s.logos {
        Logos::Ordinary => {
            mind.set_logos(ordinary_logos())
                .map_err(|e| std::io::Error::other(e.to_string()))?;
        }
        Logos::Yes | Logos::Control if s.mind.is_none() => {
            mind.set_logos_keep(LOGOS_POSITIONS);
            mind.set_logos_mutate(s.logos_mutate);
            mind.set_concept_logos(s.concept_logos);
            mind.set_logos_warm(s.logos_warm);
            mind.set_logos_weights(s.logos_weights);
            if s.logos_sleep {
                mind.set_logos_sleep(Some(s.logos == Logos::Control));
            }
        }
        _ => {}
    }
    let mut logos_search: Option<(monade_core::logos::Search, u64, u128)> = None;
    let mut logos_searches = 0u64;
    // Searches where a program outside the enumeration beat the enumerated (B1, B3).
    let mut logos_outside = 0u64;
    let mut concept_outside = 0u64;
    let logos_learns = matches!(s.logos, Logos::Yes | Logos::Control) && s.mind.is_none();
    set_words(&mut mind, s.words);
    let mut concepts = match s.concepts {
        Some(mode) if s.mixer => {
            eprintln!("bench: learning the concepts of the words");
            Some(ConceptRun::start(
                &training(&all),
                mode,
                s.concept_words,
                s.concept_bytes,
                s.groups,
                &mut mind,
            )?)
        }
        _ => None,
    };
    let mut reorganized = (0u64, 0u64);
    // The exchange: sleeps that moved concepts, words moved, levels tried.
    let mut exchanged = (0u64, 0u64, 0u64);
    if s.mind.is_none() {
        mind.set_exchange(s.exchange, EXCHANGE_WORDS);
    }
    mind.set_skip_redundant(s.skip_redundant);
    let mut train = Reading::default();
    let mut read_bytes = 0u64;
    let mut since_sleep = 0u64;
    let mut sleeps = 0u64;
    let start = Instant::now();
    let mut n_train = 0u64;
    let mut last_progress_ms = 0u128;
    // Said before the held-out works are read (the mind learns while it reads them).
    let from_mind = s.mind.as_ref().map(|m| {
        let st = mind.stats();
        let learned = crate::mindstore::load_learned(m)
            .map(|b| String::from_utf8_lossy(&b).lines().count())
            .unwrap_or(0);
        format!(
            "training    none, mind from {} ({} units · {} contexts · {} links · {learned} works learned · table {} MB)",
            m.display(),
            st.units,
            st.contexts,
            st.links,
            mind.memory_bytes() >> 20
        )
    });
    match &from_mind {
        Some(line) => eprintln!("bench: {line}"),
        None => eprintln!("bench: training start"),
    }
    let mut learned: Vec<&Work> = Vec::new();
    let mut train_replaced = 0u64;
    for (item, w) in prefetch(&train_works).into_iter().zip(&train_works) {
        if s.limit.is_some_and(|l| read_bytes >= l) {
            break;
        }
        let (_, text, replaced) = item?;
        learned.push(w);
        train_replaced += replaced;
        read_bytes += text.len() as u64;
        if s.tune > 0 && s.mixer {
            let mut end = (s.tune as usize).min(text.len());
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            mind.tune_mixer(&text[..end]);
        }
        let r = mind.learn_bulk(&text);
        let logos_open = s.logos_until.is_none_or(|u| read_bytes < u);
        if !logos_open && s.logos_sleep {
            mind.set_logos_sleep(None);
        }
        if logos_learns && !s.logos_sleep && logos_search.is_none() && read_bytes >= s.logos_bytes {
            eprintln!(
                "bench: Logos search on {} positions",
                mind.logos_positions()
            );
            let t = Instant::now();
            let found =
                mind.train_logos(s.logos == Logos::Control, monade_core::mixer::LOGOS_SLOTS);
            logos_searches += 1;
            logos_outside += u64::from(outside_wins(&found));
            concept_outside += u64::from(mind.logos_last_concepts().is_some_and(outside_wins));
            logos_search = Some((found, read_bytes, t.elapsed().as_millis()));
        }
        if let Some((run, _)) = &mut concepts {
            if s.concept_reorganize && n_train as usize >= run.works_read {
                run.learn(&text);
            }
        }
        n_train += 1;
        train.chars += r.chars;
        since_sleep += r.chars;
        let elapsed_ms = start.elapsed().as_millis();
        if n_train.is_multiple_of(100) || elapsed_ms >= last_progress_ms + 2000 {
            eprintln!(
                "bench: training {n_train} works · {} MB · {} ms",
                read_bytes >> 20,
                elapsed_ms
            );
            last_progress_ms = elapsed_ms;
        }
        if let Some(every) = s.sleep_every {
            if since_sleep >= every {
                let slept = mind.sleep();
                if slept.concepts_moved > 0 {
                    exchanged.0 += 1;
                    exchanged.1 += slept.concepts_moved;
                }
                exchanged.2 += slept.exchange_tried;
                sleeps += 1;
                since_sleep = 0;
                // Logos learns at every sleep after the first search: the programs in the
                // slots are tried again against all the candidates.
                if logos_learns && s.logos_sleep && slept.logos_tried > 0 {
                    if let Some(found) = mind.logos_last().cloned() {
                        logos_searches += 1;
                        logos_outside += u64::from(outside_wins(&found));
                        concept_outside +=
                            u64::from(mind.logos_last_concepts().is_some_and(outside_wins));
                        logos_search = Some((found, read_bytes, 0));
                    }
                }
                if logos_learns && !s.logos_sleep && logos_search.is_some() && logos_open {
                    let t = Instant::now();
                    let found = mind
                        .train_logos(s.logos == Logos::Control, monade_core::mixer::LOGOS_SLOTS);
                    logos_searches += 1;
                    logos_outside += u64::from(outside_wins(&found));
                    concept_outside +=
                        u64::from(mind.logos_last_concepts().is_some_and(outside_wins));
                    logos_search = Some((found, read_bytes, t.elapsed().as_millis()));
                }
                if let Some((run, _)) = &concepts {
                    if s.concept_reorganize {
                        reorganized.0 += 1;
                        reorganized.1 += run.apply(&mut mind) as u64;
                    }
                }
            }
        }
    }
    mind.set_logos_keep(0);
    mind.set_exchange(None, 0);
    let train_units = mind.units_read();
    // The consolidation of Logos: the training replayed for the programs that entered late.
    let mut consolidated = None;
    if s.consolidate && logos_learns && s.mind.is_none() && !mind.logos().is_empty() {
        eprintln!("bench: consolidation of Logos");
        let t = Instant::now();
        let mut c = mind.consolidation();
        for item in prefetch(&learned) {
            let (_, text, _) = item?;
            if !mind.consolidate(&mut c, &text) {
                break;
            }
        }
        consolidated = Some((c.at, c.observed, t.elapsed().as_millis()));
    }
    let evicted = mind.evicted();
    let train_ms = start.elapsed().as_millis();
    eprintln!("bench: training complete in {} ms", train_ms);
    // Saved now, before the held-out works: the prequential measure below makes the mind read
    // them (0.9.11, P0: before, the mind was saved after it and kept the validation text).
    if let Some(dir) = &s.save {
        let mut list = String::new();
        for w in &learned {
            list.push_str(&w.id);
            list.push('\n');
        }
        crate::mindstore::save_with(dir, &mind, list.as_bytes())
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        eprintln!(
            "bench: trained mind saved in {} ({} works learned)",
            dir.display(),
            learned.len()
        );
    }

    // The census, before any held-out work is read (the training text only).
    let census = if s.census && s.mind.is_none() {
        eprintln!("bench: census start");
        Some(census_report(&mind, &learned)?)
    } else {
        None
    };

    // The frozen benchmark: held-out works in a fixed order, up to a fixed size, and a fingerprint
    // of exactly what was measured (the same fingerprint = the same bytes = comparable numbers).
    // The works are joined as they are, without separator: `held_text` is what every cold row
    // measures; `bounds` cut it back into works.
    let mut held_works: Vec<&Work> = all.iter().filter(|w| split(w.bucket) == held).collect();
    held_works.sort_by_key(|w| *blake3::hash(format!("held {}", w.id).as_bytes()).as_bytes());
    let mut print = blake3::Hasher::new();
    let mut held_text = String::new();
    let mut bounds = vec![0usize];
    let mut held_ids: Vec<String> = Vec::new();
    let mut held_replaced = 0u64;
    for w in held_works {
        if held_text.len() as u64 >= s.held {
            break;
        }
        let (text, replaced) = read_text_counted(&w.path)?;
        held_replaced += replaced;
        print.update(w.id.as_bytes());
        print.update(blake3::hash(text.as_bytes()).as_bytes());
        held_text.push_str(&text);
        bounds.push(held_text.len());
        held_ids.push(w.id.clone());
    }
    let texts: Vec<&str> = bounds.windows(2).map(|b| &held_text[b[0]..b[1]]).collect();
    let n_eval = texts.len();
    let fingerprint = print.finalize().to_hex()[..16].to_string();
    // Frozen-global first, by the trained mind untouched; then prequential, learning.
    eprintln!("bench: held-out measure start (frozen-global)");
    let start = Instant::now();
    let readings = frozen_works(&mind, &texts);
    let frozen = sum(&readings);
    let per_work: Vec<crate::stats::Work> = readings
        .iter()
        .zip(&held_ids)
        .map(|(r, id)| crate::stats::Work {
            id: id.clone(),
            chars: r.chars,
            cost_q16: r.cost_q16,
        })
        .collect();
    if let Some(path) = &s.per_work {
        std::fs::write(path, crate::stats::per_work_text(&per_work))?;
    }
    let frozen_ms = start.elapsed().as_millis();
    eprintln!("bench: frozen-global complete in {frozen_ms} ms; prequential start");
    let start = Instant::now();
    let mut eval = Reading::default();
    for text in &texts {
        let r = mind.read(text);
        eval.chars += r.chars;
        eval.units += r.units;
        eval.novel += r.novel;
        eval.hits += r.hits;
        eval.cost_q16 += r.cost_q16;
    }
    let eval_ms = start.elapsed().as_millis();
    eprintln!("bench: prequential complete in {eval_ms} ms");
    // Cold: a new mind writes the held-out works as real bits; another new mind decodes them;
    // the plain PPM measures the same text at the same time, in its own thread.
    let cold_bytes = (held_text.len() as u64 * 40).clamp(64 << 20, s.memory);
    let (near, mixer, words, skip) = (s.near, s.mixer, s.words, s.skip_redundant);
    let levels = mind.levels();
    let programs = mind.logos().to_vec();
    let lexicon = mind.concepts().clone();
    eprintln!("bench: cold PPM and encode/decode start");
    let cold_start = Instant::now();
    let (ppm_q16, coded, cold, decoded) = std::thread::scope(|sc| {
        let ppm_thread = sc.spawn(|| crate::ppm::Ppm::new().read(&held_text));
        let mut cold_mind = Mind::with_memory(cold_bytes);
        cold_mind.set_near(near);
        cold_mind.set_mixer(mixer);
        cold_mind.set_levels(levels);
        let _ = cold_mind.set_logos(programs.clone());
        set_words(&mut cold_mind, words);
        if concepts.is_some() {
            cold_mind.set_concepts(lexicon.clone());
        }
        cold_mind.set_skip_redundant(skip);
        let (coded, cold) = cold_mind.encode(&held_text);
        drop(cold_mind);
        let mut decoder = Mind::with_memory(cold_bytes);
        decoder.set_near(near);
        decoder.set_mixer(mixer);
        decoder.set_levels(levels);
        let _ = decoder.set_logos(programs.clone());
        set_words(&mut decoder, words);
        if concepts.is_some() {
            decoder.set_concepts(lexicon.clone());
        }
        decoder.set_skip_redundant(skip);
        let decoded = decoder
            .decode(&coded)
            .map(|t| t == held_text)
            .unwrap_or(false);
        let ppm_q16 = ppm_thread.join().unwrap_or(0);
        (ppm_q16, coded, cold, decoded)
    });
    eprintln!(
        "bench: cold PPM and encode/decode complete in {} ms",
        cold_start.elapsed().as_millis()
    );
    let cold_real = milli(u128::from(coded.len() as u64) * 8000, eval.chars);
    let ppm = milli((u128::from(ppm_q16) * 1000) >> 16, eval.chars);
    eprintln!("bench: gzip start");
    let mut gz = GzEncoder::new(Vec::new(), Compression::best());
    gz.write_all(held_text.as_bytes())?;
    let gz_len = gz.finish()?.len() as u64;
    eprintln!("bench: gzip complete");
    let gzip = milli(u128::from(gz_len) * 8000, eval.chars);
    let st = mind.stats();

    let mut out = String::new();
    let _ = writeln!(
        out,
        "MONADE BENCH  v{}  corpus {}",
        env!("CARGO_PKG_VERSION"),
        dir.display()
    );
    match &from_mind {
        Some(line) => {
            let _ = writeln!(out, "{line}");
        }
        None => {
            let _ = writeln!(
                out,
                "training    {n_train} works · {} characters · {} MB/s (8 threads) · {} s · {sleeps} sleeps · {evicted} records given way for room · table {} MB",
                train.chars,
                f64_free_mb_s(read_bytes, train_ms),
                train_ms / 1000,
                mind.memory_bytes() >> 20
            );
        }
    }
    let _ = writeln!(
        out,
        "{held:<11} {n_eval} works · {} characters · {} units ({} new) · first choice right {}‰ · frozen-global {} s · prequential {} s\nbenchmark   fingerprint {fingerprint} (the same fingerprint means the same held-out bytes: numbers compare)",
        eval.chars,
        eval.units,
        eval.novel,
        (eval.hits * 1000).checked_div(eval.units).unwrap_or(0),
        frozen_ms / 1000,
        eval_ms / 1000
    );
    let _ = writeln!(
        out,
        "text        UTF-8; invalid sequences replaced by U+FFFD and counted: training {}, {held} {held_replaced} (0 on a clean corpus); held-out works joined as they are, no separator: the same bytes for every cold row",
        if from_mind.is_some() {
            "not read".to_string()
        } else {
            train_replaced.to_string()
        }
    );
    let _ = writeln!(
        out,
        "predictor   {} · words {}",
        if s.mixer {
            "octal mixer"
        } else {
            "vote with escapes"
        },
        match s.words {
            None if concepts.is_some() => "concepts (below)".to_string(),
            None => "off".to_string(),
            Some(0) => "on (contexts of the last 2, 3, 4 words, test A)".to_string(),
            Some(l) => format!("control (the window skips the last {l} words)"),
        }
    );
    if let Some((_, line)) = &concepts {
        let _ = writeln!(out, "concepts    {line}");
        if s.groups {
            let _ = writeln!(
                out,
                "concepts    groups: the concept of the group of the last 8 words (2 digits), organized on {} sample groups",
                concepts.as_ref().map_or(0, |(r, _)| r.windows.len())
            );
        }
        if let Some(c) = s.exchange {
            let _ = writeln!(
                out,
                "concepts    exchange{} at every sleep (last {} words, one octal level, MDL on the second half): {} sleeps moved {} words · {} levels tried",
                match c {
                    monade_core::exchange::Control::Off => String::new(),
                    c => format!(" CONTROL {c:?}"),
                },
                EXCHANGE_WORDS,
                exchanged.0,
                exchanged.1,
                exchanged.2
            );
        }
        if s.concept_reorganize {
            let _ = writeln!(
                out,
                "concepts    reorganized at every sleep, the signatures learning on the whole training: {} times · {} words changed concept in all",
                reorganized.0, reorganized.1
            );
        }
    }
    if s.tune > 0 {
        let _ = writeln!(
            out,
            "mixer       learns in training: the first {} KB of every training work, coded frozen before the work is learned",
            s.tune >> 10
        );
    }
    if levels == monade_core::mixer::Levels::Three {
        let _ = writeln!(
            out,
            "levels      3: planes of units, of words and of concepts (language of the last 8 words, classes of concepts, the group before the group), 8 slots each; 4 mixers on every input (the 4th chosen by the language), then a final mixer"
        );
    }
    if levels == monade_core::mixer::Levels::Two {
        let _ = writeln!(
            out,
            "levels      2: planes of units and of words, 8 slots each; 4 mixers on every input (top order, count, top word slot, concept of the last word), then a final mixer"
        );
    }
    match (&logos_search, s.logos) {
        (Some((found, at, ms)), mode) => {
            let _ = writeln!(
                out,
                "logos       {}{logos_searches} searches ({}, then at every sleep); the last at {} MB: {} programs tried on {} positions (MDL over the contexts of words, chosen on the first half, confirmed on the second, price log2 K) · {} accepted · {ms} ms",
                if mode == Logos::Control { "CONTROL (targets moved) " } else { "" },
                if s.logos_sleep {
                    "in the sleep of the mind, once its positions are full".to_string()
                } else {
                    format!("after {} MB", s.logos_bytes >> 20)
                },
                at >> 20,
                found.tried,
                found.positions,
                found.found.len()
            );
            if s.logos_warm || s.logos_weights {
                let _ = writeln!(
                    out,
                    "logos       change of program: {} · {}",
                    if s.logos_warm {
                        "its cost measured (the programs kept read the positions before, warm; a new one starts cold)"
                    } else {
                        "hysteresis 1/8"
                    },
                    if s.logos_weights {
                        "the slot keeps its weights in the mixer (an empty one takes the mean of its plane)"
                    } else {
                        "the slot starts again in the mixer"
                    }
                );
            }
            if let Some(u) = s.logos_until {
                let _ = writeln!(
                    out,
                    "logos       programs fixed after {} MB of training (no search after it)",
                    u >> 20
                );
            }
            if s.logos_mutate {
                let _ = writeln!(
                    out,
                    "logos       mutation (B1): {} mutants of the programs kept in the last search · a program outside the enumeration beat the enumerated in {logos_outside} of {logos_searches} searches",
                    found.mutants
                );
            }
            if let Some(c) = mind.logos_last_concepts() {
                let full = mind.logos().iter().filter(|l| l.slot >= 8).count();
                let _ = writeln!(
                    out,
                    "logos       plane of concepts (B3, slots 8 … 15, contexts written by hand off): the last search tried {} programs ({} mutants) · {} accepted · a program outside the enumeration beat the enumerated in {concept_outside} of {logos_searches} searches · {} slots empty · {} programs dropped for their weight in all",
                    c.tried,
                    c.mutants,
                    c.found.len(),
                    8 - full.min(8),
                    mind.logos_died()
                );
            }
            if let Some((at, observed, ms)) = consolidated {
                let _ = writeln!(
                    out,
                    "logos       consolidation: the training replayed for the programs that entered late ({} of {} units, {observed} observations, {ms} ms)",
                    at,
                    train_units
                );
            }
            for l in mind.logos() {
                let _ = writeln!(
                    out,
                    "logos         slot {} · {} · {} bits saved on the second half beyond its cost ({} bits) · entered at {}% of training",
                    l.slot,
                    describe_logos(&l.program),
                    l.gain_q16 >> 16,
                    l.program.bits(),
                    mind.logos_born(l.slot) * 100 / train_units.max(1)
                );
            }
        }
        (None, Logos::Ordinary) => {
            let _ = writeln!(
                out,
                "logos       CONTROL of capacity: 4 ordinary contexts of the author in the slots of Logos"
            );
            for l in mind.logos() {
                let _ = writeln!(out, "logos         {}", describe_logos(&l.program));
            }
        }
        _ => {}
    }
    let _ = writeln!(
        out,
        "boundaries  frozen-global: every held-out work starts from the trained mind, untouched (its history: the last units of training); prequential: works read in order, learning, the history goes on across works (as in training); cold: the held-out works as one text"
    );
    let _ = writeln!(
        out,
        "memory      table {} MB (trained mind) · cold minds {} MB each, one at a time · {}",
        mind.memory_bytes() >> 20,
        cold_bytes >> 20,
        peak_rss_mb().map_or("peak RSS not measured".to_string(), |mb| format!(
            "peak RSS {mb} MB (VmHWM)"
        ))
    );
    if let Some(c) = &census {
        out.push_str(c);
    }
    let _ = writeln!(out, "\nbits per character on {held} (lower is better)");
    let mut row = |name: &str, value: String, note: &str| {
        let _ = writeln!(out, "  {name:<20} {value}{note}");
    };
    row(
        "monade frozen-global",
        fmt_milli(frozen.milli_bpc()),
        "  (the trained mind, untouched: every work measured alone, learning nothing)",
    );
    let (lo, hi) = crate::stats::interval(&per_work);
    row(
        "  95 % interval",
        format!(
            "{} … {}",
            crate::stats::fmt_micro(lo),
            crate::stats::fmt_micro(hi)
        ),
        "  (frozen-global, bootstrap over the held-out works; compare two runs with `compare`)",
    );
    row(
        "monade prequential",
        fmt_milli(eval.milli_bpc()),
        "  (the trained mind reads the works in order, learning: each unit predicted before it is seen)",
    );
    row(
        "monade cold",
        fmt_milli(cold_real),
        &format!(
            "  (a new mind, held-out text only: real bytes, decoded {}; measured {})",
            if decoded { "identical" } else { "DIFFERENT" },
            fmt_milli(cold.milli_bpc())
        ),
    );
    row(
        "plain PPM",
        fmt_milli(ppm),
        "  (same units and contexts, counts only, cold: the Skeptic's baseline)",
    );
    row("gzip -9", fmt_milli(gzip), "");
    let held_file = std::env::temp_dir().join(format!("monade-held-{}.txt", std::process::id()));
    std::fs::write(&held_file, held_text.as_bytes())?;
    for name in ["xz -9e", "zstd -19", "PPMd (7-Zip)"] {
        eprintln!("bench: {} start", name);
        let note = if name == "PPMd (7-Zip)" {
            format!("  ({PPMD_COLD})")
        } else {
            String::new()
        };
        match external(name, &held_file) {
            Some(n) => row(
                name,
                fmt_milli(milli(u128::from(n) * 8000, eval.chars)),
                &note,
            ),
            None => row(name, "not installed".into(), ""),
        }
    }
    let _ = std::fs::remove_file(&held_file);
    // Conditional: the compressor sees the same training text as the mind.
    let learned_mb = read_bytes >> 20;
    let mb = ppmd_memory_mb(s.memory);
    let pairs = [
        (
            "PPMd conditional",
            Piped::Ppmd(mb),
            format!("7-Zip -m0=PPMd:mem={mb}m:o=32 -si"),
        ),
        ("xz conditional", Piped::Xz, "xz -9e -T1".to_string()),
    ];
    for (name, kind, settings) in pairs {
        if from_mind.is_some() {
            row(
                name,
                "not measured".into(),
                "  (mind loaded: its training text is not read)",
            );
            continue;
        }
        if kind == Piped::Xz && read_bytes > XZ_WINDOW {
            row(
                name,
                "skipped".into(),
                "  (the training is larger than the 64 MiB window of xz -9e)",
            );
            continue;
        }
        eprintln!("bench: {name} start");
        let t = Instant::now();
        let size = conditional(kind, &learned, &held_text);
        eprintln!("bench: {name} complete in {} ms", t.elapsed().as_millis());
        match size {
            Ok(n) => row(
                name,
                fmt_milli(milli(u128::from(n) * 8000, eval.chars)),
                &format!("  ({settings}: (training + {held}) − training; the {n_train} works, {learned_mb} MB, the mind learned)"),
            ),
            Err(why) => row(name, why.into(), &format!("  ({settings})")),
        }
    }
    let verdict = if eval.chars == 0 {
        "no held-out works"
    } else if !decoded {
        "ERROR: the coded text did not decode"
    } else if cold_real < gzip {
        "monade cold beats gzip"
    } else {
        "gzip beats monade cold"
    };
    row("verdict", verdict.into(), "");
    let _ = writeln!(
        out,
        "\nmind: {} units · {} contexts · {} links · {} scars",
        st.units, st.contexts, st.links, st.scars
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_are_fixed() {
        // The split of a work never changes: fixed by the hash of its id.
        assert_eq!(bucket("a.txt"), bucket("a.txt"));
        let counts = (0..1000).fold([0u32; 10], |mut c, i| {
            c[usize::from(bucket(&format!("w{i}.txt")))] += 1;
            c
        });
        assert!(counts.iter().all(|&c| c > 60), "{counts:?}");
        assert_eq!(split(0), "test");
        assert_eq!(split(2), "validation");
        assert_eq!(split(9), "training");
    }

    #[test]
    fn work_keys() {
        assert_eq!(wikidata_id("en-Q1165434.txt"), Some("Q1165434"));
        assert_eq!(wikidata_id("Q42.txt.zst"), Some("Q42"));
        assert_eq!(wikidata_id("Title (Q7) 2.txt"), Some("Q7"));
        assert_eq!(wikidata_id("a_Q9"), Some("Q9"));
        // Not at a word boundary, or no digits: no id.
        assert_eq!(wikidata_id("hQ12.txt"), None);
        assert_eq!(wikidata_id("Q12a.txt"), None);
        assert_eq!(wikidata_id("Quijote.txt"), None);
        assert_eq!(wikidata_id("Q"), None);
        assert_eq!(wikidata_id("xQ1-Q2"), Some("Q2"));
        assert_eq!(wikidata_id("è-Q3"), Some("Q3"));
        assert_eq!(work_key("en/en-Q1165434.txt"), "Q1165434");
        assert_eq!(work_key("de\\Q5.txt.zst"), "Q5");
        assert_eq!(work_key("it/h0123abcd.txt.zst"), "h0123abcd");
        assert_eq!(work_key("it/Inferno.txt"), "Inferno");
        assert_eq!(work_key("Inferno"), "Inferno");
    }

    #[test]
    fn held_ids_are_validation_and_test() {
        let all: Vec<Work> = (0..200)
            .map(|i| {
                let id = format!("en/en-Q{i}.txt");
                Work {
                    bucket: bucket(&id),
                    path: PathBuf::from(&id),
                    id,
                }
            })
            .collect();
        let ids = held_ids(&all);
        let held = all.iter().filter(|w| split(w.bucket) != "training").count();
        assert_eq!(ids.len(), held);
        assert!(ids.windows(2).all(|p| p[0] < p[1]), "sorted, no repeats");
        for w in &all {
            let listed = ids.binary_search(&work_key(&w.id)).is_ok();
            assert_eq!(listed, split(w.bucket) != "training", "{}", w.id);
        }
    }

    #[test]
    fn bench_from_a_saved_mind() {
        let d = std::env::temp_dir().join(format!("monade-bench-mind-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let corpus = d.join("corpus");
        std::fs::create_dir_all(&corpus).unwrap();
        let line = "Nel mezzo del cammin di nostra vita mi ritrovai per una selva oscura.\n";
        for i in 0..40 {
            std::fs::write(corpus.join(format!("it-Q{i}.txt")), line.repeat(3)).unwrap();
        }
        let s = |mind: Option<PathBuf>| Settings {
            unseal: false,
            sleep_every: None,
            limit: None,
            near: 0,
            memory: 64 << 20,
            held: HELD_DEFAULT,
            mind,
            mixer: true,
            words: None,
            concepts: None,
            concept_words: CONCEPT_WORDS,
            concept_bytes: CONCEPT_BYTES,
            concept_reorganize: false,
            groups: false,
            per_work: None,
            tune: 0,
            skip_redundant: false,
            levels: monade_core::mixer::Levels::One,
            logos: Logos::No,
            logos_bytes: LOGOS_BYTES,
            exchange: None,
            logos_mutate: false,
            logos_sleep: false,
            concept_logos: false,
            consolidate: false,
            logos_until: None,
            logos_warm: false,
            logos_weights: false,
            save: None,
            census: false,
        };
        let saved = d.join("mind");
        // No mind there: an error, not a new mind.
        assert!(run(&corpus, &s(Some(saved.clone()))).is_err());
        let mut m = Mind::with_memory(64 << 20);
        m.learn_bulk(&line.repeat(20));
        crate::mindstore::save(&saved, &m).unwrap();
        let before = crate::mindstore::current(&saved);
        let out = run(&corpus, &s(Some(saved.clone()))).unwrap();
        assert!(out.contains("training    none, mind from"), "{out}");
        assert!(out.contains("training not read, validation 0"), "{out}");
        assert!(
            out.contains("PPMd conditional     not measured  (mind loaded"),
            "{out}"
        );
        assert!(out.contains("decoded identical"), "{out}");
        // The same held-out works as a bench that trains: the same fingerprint.
        let trained = run(&corpus, &s(None)).unwrap();
        let print = |o: &str| {
            o.split("fingerprint ")
                .nth(1)
                .map(|t| t[..16].to_string())
                .unwrap()
        };
        assert_eq!(print(&out), print(&trained));
        // The loaded mind is never saved back.
        assert_eq!(crate::mindstore::current(&saved), before);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// P0 (0.9.11): `save` keeps the mind as training left it, before any held-out work is
    /// read, with the list of exactly the training works it learned.
    #[test]
    fn bench_saves_the_mind_before_the_held_out_works() {
        let d = std::env::temp_dir().join(format!("monade-bench-save-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let corpus = d.join("corpus");
        std::fs::create_dir_all(&corpus).unwrap();
        for i in 0..40 {
            let text = format!("Opera {i}: nel mezzo del cammin di nostra vita, parola{i}.\n");
            std::fs::write(corpus.join(format!("it-Q{i}.txt")), text.repeat(3)).unwrap();
        }
        let saved = d.join("mind");
        let s = Settings {
            unseal: false,
            sleep_every: None,
            limit: None,
            near: 0,
            memory: 64 << 20,
            held: HELD_DEFAULT,
            mind: None,
            mixer: true,
            words: None,
            concepts: None,
            concept_words: CONCEPT_WORDS,
            concept_bytes: CONCEPT_BYTES,
            concept_reorganize: false,
            groups: false,
            per_work: None,
            tune: 0,
            skip_redundant: false,
            levels: monade_core::mixer::Levels::One,
            logos: Logos::No,
            logos_bytes: LOGOS_BYTES,
            exchange: None,
            logos_mutate: false,
            logos_sleep: false,
            concept_logos: false,
            consolidate: false,
            logos_until: None,
            logos_warm: false,
            logos_weights: false,
            save: Some(saved.clone()),
            census: true,
        };
        let out = run(&corpus, &s).unwrap();
        assert!(out.contains("census      8: "), "{out}");
        // The mind a training alone makes, work by work in the bench's order.
        let all = works(&corpus).unwrap();
        let train = training(&all);
        let mut alone = Mind::with_memory(64 << 20);
        alone.set_mixer(true);
        for w in &train {
            alone.learn_bulk(&read_text(&w.path).unwrap());
        }
        let loaded = crate::mindstore::load(&saved).unwrap();
        for name in Mind::ARENAS {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            loaded.write_arena(name, &mut a).unwrap();
            alone.write_arena(name, &mut b).unwrap();
            assert!(a == b, "arena {name} differs from the trained mind");
        }
        // The list: the training works, no held-out one.
        let list = crate::mindstore::load_learned(&saved).unwrap();
        let list = String::from_utf8(list).unwrap();
        let ids: Vec<&str> = list.lines().collect();
        assert_eq!(ids.len(), train.len());
        for w in &all {
            assert_eq!(
                ids.contains(&w.id.as_str()),
                split(w.bucket) == "training",
                "{}",
                w.id
            );
        }
        // Not with a loaded mind.
        let both = Settings {
            mind: Some(saved.clone()),
            ..s
        };
        assert!(run(&corpus, &both).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn bench_on_a_tiny_corpus() {
        let d = std::env::temp_dir().join(format!("monade-bench-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("it")).unwrap();
        let line = "Nel mezzo del cammin di nostra vita mi ritrovai per una selva oscura.\n";
        for i in 0..40 {
            std::fs::write(d.join("it").join(format!("w{i}.txt")), line.repeat(3)).unwrap();
        }
        // Compressed works (corpus build) are read too.
        for i in 40..50 {
            let z = ruzstd::encoding::compress_to_vec(
                line.repeat(3).as_bytes(),
                ruzstd::encoding::CompressionLevel::Fastest,
            );
            std::fs::write(d.join("it").join(format!("w{i}.txt.zst")), z).unwrap();
        }
        let zst = d.join("it").join("w40.txt.zst");
        assert_eq!(read_text(&zst).unwrap(), line.repeat(3));
        assert_eq!(works(&d).unwrap().len(), 50);
        let s = Settings {
            unseal: false,
            sleep_every: Some(1000),
            limit: None,
            near: 0,
            memory: 64 << 20,
            held: HELD_DEFAULT,
            mind: None,
            mixer: false,
            words: None,
            concepts: None,
            concept_words: CONCEPT_WORDS,
            concept_bytes: CONCEPT_BYTES,
            concept_reorganize: false,
            groups: false,
            per_work: None,
            tune: 0,
            skip_redundant: false,
            levels: monade_core::mixer::Levels::One,
            logos: Logos::No,
            logos_bytes: LOGOS_BYTES,
            exchange: None,
            logos_mutate: false,
            logos_sleep: false,
            concept_logos: false,
            consolidate: false,
            logos_until: None,
            logos_warm: false,
            logos_weights: false,
            save: None,
            census: false,
        };
        let out = run(&d, &s).unwrap();
        assert!(out.contains("verdict"), "{out}");
        for row in [
            "monade frozen-global ",
            "monade prequential ",
            "monade cold ",
            "PPMd conditional ",
            "xz conditional ",
            "boundaries  frozen-global: every held-out work starts from the trained mind",
            "invalid sequences replaced by U+FFFD and counted: training 0, validation 0",
            "memory      table ",
        ] {
            assert!(out.contains(row), "{row}\n{out}");
        }
        assert!(out.contains("decoded identical"), "{out}");
        assert!(
            out.contains("plain PPM") && out.contains("fingerprint"),
            "{out}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn invalid_utf8_is_replaced_and_counted() {
        let raw = b"ab\xffc\xfe\xfd\xe2\x82 \xc3\xa8";
        let (text, replaced) = decode_text(raw);
        assert_eq!(text, String::from_utf8_lossy(raw));
        assert_eq!(text, "ab\u{fffd}c\u{fffd}\u{fffd}\u{fffd} è");
        assert_eq!(replaced, 4);
        // A U+FFFD already in the text is not a replacement.
        assert_eq!(decode_text("x\u{fffd}".as_bytes()), ("x\u{fffd}".into(), 0));
        let d = std::env::temp_dir().join(format!("monade-bench-utf8-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.txt"), raw).unwrap();
        assert_eq!(read_text_counted(&d.join("a.txt")).unwrap(), (text, 4));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn xz_conditional_when_installed() {
        // (training + held-out) − training; with no training, the held-out text alone.
        match conditional(Piped::Xz, &[], "abcabcabc") {
            Ok(n) => assert!(n > 0 && n < 64, "{n}"),
            Err(why) => assert_eq!(why, "not installed"),
        }
        assert_eq!(ppmd_memory_mb(1 << 30), 1024);
        assert_eq!(ppmd_memory_mb(6 << 30), 4095);
        assert_eq!(ppmd_memory_mb(64 << 20), 64);
    }

    #[test]
    fn frozen_global_is_one_untouched_mind() {
        // The held-out works share a sentence that training never shows: a mind that learned
        // the earlier works would measure the later ones better. Frozen-global must not.
        let d = std::env::temp_dir().join(format!("monade-bench-frozen-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let line = "Nel mezzo del cammin di nostra vita mi ritrovai per una selva oscura.\n";
        let secret = "Tanto gentile e tanto onesta pare la donna mia quand'ella altrui saluta.\n";
        for i in 0..40 {
            let id = format!("w{i}.txt");
            let mut text = line.repeat(3);
            if split(bucket(&id)) != "training" {
                text.push_str(&secret.repeat(2));
            }
            std::fs::write(d.join(&id), text).unwrap();
        }
        let s = Settings {
            unseal: false,
            sleep_every: None,
            limit: None,
            near: 0,
            memory: 64 << 20,
            held: HELD_DEFAULT,
            mind: None,
            mixer: false,
            words: None,
            concepts: None,
            concept_words: CONCEPT_WORDS,
            concept_bytes: CONCEPT_BYTES,
            concept_reorganize: false,
            groups: false,
            per_work: None,
            tune: 0,
            skip_redundant: false,
            levels: monade_core::mixer::Levels::One,
            logos: Logos::No,
            logos_bytes: LOGOS_BYTES,
            exchange: None,
            logos_mutate: false,
            logos_sleep: false,
            concept_logos: false,
            consolidate: false,
            logos_until: None,
            logos_warm: false,
            logos_weights: false,
            save: None,
            census: false,
        };
        let out = run(&d, &s).unwrap();
        let all = works(&d).unwrap();
        let trained = || {
            let mut m = Mind::with_memory(64 << 20);
            for w in training(&all) {
                m.learn_bulk(&read_text(&w.path).unwrap());
            }
            m
        };
        let held: Vec<String> = all
            .iter()
            .filter(|w| split(w.bucket) == "validation")
            .map(|w| read_text(&w.path).unwrap())
            .collect();
        assert!(held.len() >= 2, "{}", held.len());
        let texts: Vec<&str> = held.iter().map(String::as_str).collect();
        let m = trained();
        let global = frozen_global(&m, &texts);
        // The order of the works does not matter, and the mind is untouched.
        let reversed: Vec<&str> = texts.iter().rev().copied().collect();
        assert_eq!(frozen_global(&m, &reversed).cost_q16, global.cost_q16);
        assert!(
            out.contains(&format!(
                "monade frozen-global {}",
                fmt_milli(global.milli_bpc())
            )),
            "{out}"
        );
        // The old row (frozen per work, then read) measured later works with a mind that had
        // learned the earlier ones: lower, and wrong.
        let mut m = trained();
        let per_work = texts.iter().fold(0u64, |sum, t| {
            let f = m.measure_frozen(t).cost_q16;
            m.read(t);
            sum + f
        });
        assert!(per_work < global.cost_q16, "{per_work} {}", global.cost_q16);
        let _ = std::fs::remove_dir_all(&d);
    }
}
