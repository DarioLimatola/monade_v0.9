//! `monade-run bench`: bits per character on held-out works, against gzip.
//!
//! A corpus is a folder of UTF-8 `.txt` files, one work per file. Every work goes
//! to a split by the BLAKE3 hash of its id (its path inside the folder) modulo 10:
//! 0–1 test (sealed: used only when the author opens it), 2 validation, 3–9 training.
//! The mind reads the training works, then the held-out works; the surprise on the
//! held-out works, in bits per character, is the measure (prequential: every unit
//! is predicted before it is seen).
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

/// The text of a work (decompressed if `.zst`; invalid UTF-8 replaced).
pub fn read_text(p: &Path) -> std::io::Result<String> {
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
    Ok(String::from_utf8_lossy(&raw).into_owned())
}

/// Reads and decompresses works ahead, in a thread of its own, in the given order: the mind
/// never waits for the disk. Dropping the receiver stops the reader.
pub fn prefetch(works: &[&Work]) -> std::sync::mpsc::Receiver<std::io::Result<(String, String)>> {
    let list: Vec<(String, PathBuf)> = works
        .iter()
        .map(|w| (w.id.clone(), w.path.clone()))
        .collect();
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    std::thread::spawn(move || {
        for (id, path) in list {
            let item = read_text(&path).map(|t| (id, t));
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

/// The training works, in a fixed order mixed by hash (languages and authors interleaved).
pub fn training(all: &[Work]) -> Vec<&Work> {
    let mut t: Vec<&Work> = all
        .iter()
        .filter(|w| split(w.bucket) == "training")
        .collect();
    t.sort_by_key(|w| *blake3::hash(format!("order {}", w.id).as_bytes()).as_bytes());
    t
}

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
        _ => ["7z", "7za", r"C:\Program Files\7-Zip\7z.exe"]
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

/// Runs a bench; returns the report and the mind.
pub fn run(dir: &Path, s: &Settings) -> std::io::Result<(String, Mind)> {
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
    for item in prefetch(&train_works) {
        if s.limit.is_some_and(|l| read_bytes >= l) {
            break;
        }
        let (_, text) = item?;
        read_bytes += text.len() as u64;
        let r = mind.learn_bulk(&text);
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
                mind.sleep();
                sleeps += 1;
                since_sleep = 0;
            }
        }
    }
    let evicted = mind.evicted();
    let train_ms = start.elapsed().as_millis();
    eprintln!("bench: training complete in {} ms", train_ms);

    let mut eval = Reading::default();
    let mut frozen = Reading::default();
    let mut eval_bytes = Vec::new();
    let mut n_eval = 0;
    let start = Instant::now();
    eprintln!("bench: held-out measure start");
    // The frozen benchmark: held-out works in a fixed order, up to a fixed size, and a fingerprint
    // of exactly what was measured (the same fingerprint = the same bytes = comparable numbers).
    let mut held_works: Vec<&Work> = all.iter().filter(|w| split(w.bucket) == held).collect();
    held_works.sort_by_key(|w| *blake3::hash(format!("held {}", w.id).as_bytes()).as_bytes());
    let mut print = blake3::Hasher::new();
    for w in held_works {
        if eval_bytes.len() as u64 >= s.held {
            break;
        }
        let text = read_text(&w.path)?;
        print.update(w.id.as_bytes());
        print.update(blake3::hash(text.as_bytes()).as_bytes());
        let f = mind.measure_frozen(&text);
        frozen.chars += f.chars;
        frozen.cost_q16 += f.cost_q16;
        let r = mind.read(&text);
        n_eval += 1;
        eval.chars += r.chars;
        eval.units += r.units;
        eval.novel += r.novel;
        eval.hits += r.hits;
        eval.cost_q16 += r.cost_q16;
        eval_bytes.extend_from_slice(text.as_bytes());
    }
    let eval_ms = start.elapsed().as_millis();
    eprintln!("bench: held-out measure complete in {} ms", eval_ms);
    let fingerprint = print.finalize().to_hex()[..16].to_string();
    // Cold: a new mind writes the held-out works as real bits; another new mind decodes them;
    // the plain PPM measures the same text at the same time, in its own thread.
    let held_text = String::from_utf8_lossy(&eval_bytes).into_owned();
    let cold_bytes = (held_text.len() as u64 * 40).clamp(64 << 20, s.memory);
    let (near, mixer) = (s.near, s.mixer);
    eprintln!("bench: cold PPM and encode/decode start");
    let cold_start = Instant::now();
    let (ppm_q16, coded, cold, decoded) = std::thread::scope(|sc| {
        let ppm_thread = sc.spawn(|| crate::ppm::Ppm::new().read(&held_text));
        let mut cold_mind = Mind::with_memory(cold_bytes);
        cold_mind.set_near(near);
        cold_mind.set_mixer(mixer);
        let (coded, cold) = cold_mind.encode(&held_text);
        drop(cold_mind);
        let mut decoder = Mind::with_memory(cold_bytes);
        decoder.set_near(near);
        decoder.set_mixer(mixer);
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
    gz.write_all(&eval_bytes)?;
    let gz_len = gz.finish()?.len() as u64;
    eprintln!("bench: gzip complete");
    let gzip = milli(u128::from(gz_len) * 8000, eval.chars);
    let model = eval.milli_bpc();
    let st = mind.stats();

    let mut out = String::new();
    let _ = writeln!(
        out,
        "MONADE BENCH  v{}  corpus {}",
        env!("CARGO_PKG_VERSION"),
        dir.display()
    );
    match from_mind {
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
        "{held:<11} {n_eval} works · {} characters · {} units ({} new) · first choice right {}‰ · {} s\nbenchmark   fingerprint {fingerprint} (the same fingerprint means the same held-out bytes: numbers compare)",
        eval.chars,
        eval.units,
        eval.novel,
        (eval.hits * 1000).checked_div(eval.units).unwrap_or(0),
        eval_ms / 1000
    );
    let _ = writeln!(out, "\nbits per character on {held} (lower is better)");
    let _ = writeln!(
        out,
        "  monade      {}  (after training, learning while it reads)",
        fmt_milli(model)
    );
    let _ = writeln!(
        out,
        "  monade fro. {}  (after training, frozen: it learns nothing while it reads)",
        fmt_milli(frozen.milli_bpc())
    );
    let _ = writeln!(
        out,
        "  monade cold {}  (a new mind, held-out works only: real bytes, decoded {}; measured {})",
        fmt_milli(cold_real),
        if decoded { "identical" } else { "DIFFERENT" },
        fmt_milli(cold.milli_bpc())
    );
    let _ = writeln!(
        out,
        "  plain PPM   {}  (same units and contexts, counts only, cold: the Skeptic's baseline)",
        fmt_milli(ppm)
    );
    let _ = writeln!(out, "  gzip -9     {}", fmt_milli(gzip));
    let held_file = std::env::temp_dir().join(format!("monade-held-{}.txt", std::process::id()));
    std::fs::write(&held_file, &eval_bytes)?;
    for name in ["xz -9e", "zstd -19", "PPMd (7-Zip)"] {
        eprintln!("bench: {} start", name);
        match external(name, &held_file) {
            Some(n) => {
                let _ = writeln!(
                    out,
                    "  {name:<11} {}",
                    fmt_milli(milli(u128::from(n) * 8000, eval.chars))
                );
            }
            None => {
                let _ = writeln!(out, "  {name:<11} not installed");
            }
        }
    }
    let _ = std::fs::remove_file(&held_file);
    let _ = writeln!(
        out,
        "  verdict     {}",
        if eval.chars == 0 {
            "no held-out works"
        } else if !decoded {
            "ERROR: the coded text did not decode"
        } else if cold_real < gzip {
            "monade cold beats gzip"
        } else {
            "gzip beats monade cold"
        }
    );
    let _ = writeln!(
        out,
        "\nmind: {} units · {} contexts · {} links · {} scars",
        st.units, st.contexts, st.links, st.scars
    );
    Ok((out, mind))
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
        };
        let saved = d.join("mind");
        // No mind there: an error, not a new mind.
        assert!(run(&corpus, &s(Some(saved.clone()))).is_err());
        let mut m = Mind::with_memory(64 << 20);
        m.learn_bulk(&line.repeat(20));
        crate::mindstore::save(&saved, &m).unwrap();
        let before = crate::mindstore::current(&saved);
        let (out, _) = run(&corpus, &s(Some(saved.clone()))).unwrap();
        assert!(out.contains("training    none, mind from"), "{out}");
        assert!(out.contains("decoded identical"), "{out}");
        // The same held-out works as a bench that trains: the same fingerprint.
        let (trained, _) = run(&corpus, &s(None)).unwrap();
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
        };
        let (out, _) = run(&d, &s).unwrap();
        assert!(out.contains("verdict"), "{out}");
        assert!(out.contains("decoded identical"), "{out}");
        assert!(
            out.contains("plain PPM") && out.contains("fingerprint"),
            "{out}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }
}
