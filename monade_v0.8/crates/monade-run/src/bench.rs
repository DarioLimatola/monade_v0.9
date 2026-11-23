//! `monade-run bench`: bits per character on held-out works, against gzip.
//!
//! A corpus is a folder of UTF-8 `.txt` files, one work per file. Every work goes
//! to a split by the BLAKE3 hash of its id (its path inside the folder) modulo 10:
//! 0–1 test (sealed: used only when the author opens it), 2 validation, 3–9 training.
//! The mind reads the training works, then the held-out works; the surprise on the
//! held-out works, in bits per character, is the measure (prequential: every unit
//! is predicted before it is seen).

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
    /// Bytes of the table of the trained mind (fixed; when full, the weakest records give way).
    pub memory: u64,
    /// Quick run: no cold mind, no decode, no plain PPM, no external compressors (gzip only).
    pub quick: bool,
}

/// The text cut to at most `max` bytes, at a character boundary.
fn cut(mut text: String, max: u64) -> String {
    let max = usize::try_from(max).unwrap_or(usize::MAX);
    if text.len() > max {
        let mut end = max;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

/// A progress line on stderr (the report itself goes to stdout at the end).
fn tell(msg: &str) {
    eprintln!("  .. {msg}");
}

/// The table of the saved mind (`learn`, Specchio): 6 GB, fixed (16 GB of RAM leave room
/// for the dictionary, the system and Specchio).
pub const MEMORY_DEFAULT: u64 = 6 << 30;
/// The table of the mind trained by `bench`: 3 GB (it may run beside Specchio's mind).
pub const BENCH_MEMORY_DEFAULT: u64 = 3 << 30;
/// The default size of the held-out text measured: 16 MB.
pub const HELD_DEFAULT: u64 = 16 << 20;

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
    let t0 = Instant::now();
    tell(&format!("listing the works of {}", dir.display()));
    let all = works(dir)?;
    tell(&format!(
        "{} works listed in {} ms; table {} MB",
        all.len(),
        t0.elapsed().as_millis(),
        s.memory >> 20
    ));
    let held = if s.unseal { "test" } else { "validation" };
    let mut mind = Mind::with_memory(s.memory);
    mind.set_near(s.near);
    let mut train = Reading::default();
    let mut read_bytes = 0u64;
    let mut since_sleep = 0u64;
    let mut sleeps = 0u64;
    let start = Instant::now();
    let mut n_train = 0;
    let train_works = training(&all);
    let mut last_tell = Instant::now();
    for item in prefetch(&train_works) {
        if s.limit.is_some_and(|l| read_bytes >= l) {
            break;
        }
        let (_, text) = item?;
        let text = match s.limit {
            Some(l) => cut(text, l - read_bytes),
            None => text,
        };
        read_bytes += text.len() as u64;
        let r = mind.learn_bulk(&text);
        n_train += 1;
        if last_tell.elapsed().as_secs() >= 2 {
            last_tell = Instant::now();
            tell(&format!(
                "training: {n_train} works, {} MB, {} MB/s",
                read_bytes >> 20,
                f64_free_mb_s(read_bytes, start.elapsed().as_millis())
            ));
        }
        train.chars += r.chars;
        since_sleep += r.chars;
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
    tell(&format!(
        "training done: {n_train} works, {} MB in {} ms",
        read_bytes >> 20,
        train_ms
    ));

    let mut eval = Reading::default();
    let mut frozen = Reading::default();
    let mut eval_bytes = Vec::new();
    let mut n_eval = 0;
    let start = Instant::now();
    // The frozen benchmark: held-out works in a fixed order, up to a fixed size, and a fingerprint
    // of exactly what was measured (the same fingerprint = the same bytes = comparable numbers).
    let mut held_works: Vec<&Work> = all.iter().filter(|w| split(w.bucket) == held).collect();
    held_works.sort_by_key(|w| *blake3::hash(format!("held {}", w.id).as_bytes()).as_bytes());
    let mut print = blake3::Hasher::new();
    for w in held_works {
        if eval_bytes.len() as u64 >= s.held {
            break;
        }
        let text = cut(read_text(&w.path)?, s.held - eval_bytes.len() as u64);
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
    tell(&format!(
        "held-out measured: {n_eval} works, {} KB in {eval_ms} ms",
        eval_bytes.len() >> 10
    ));
    let fingerprint = print.finalize().to_hex()[..16].to_string();
    // Cold: a new mind writes the held-out works as real bits; another new mind decodes them;
    // the plain PPM measures the same text at the same time, in its own thread.
    let held_text = String::from_utf8_lossy(&eval_bytes).into_owned();
    let cold_bytes = (held_text.len() as u64 * 40).clamp(64 << 20, s.memory);
    let near = s.near;
    let start = Instant::now();
    let (coded, cold, decoded, ppm_q16) = if s.quick {
        (Vec::new(), Reading::default(), true, 0)
    } else {
        tell("cold mind: encode and decode; plain PPM beside it");
        std::thread::scope(|sc| {
            let ppm = sc.spawn(|| crate::ppm::Ppm::new().read(&held_text));
            let mut cold_mind = Mind::with_memory(cold_bytes);
            cold_mind.set_near(near);
            let (coded, cold) = cold_mind.encode(&held_text);
            drop(cold_mind);
            let mut decoder = Mind::with_memory(cold_bytes);
            decoder.set_near(near);
            let decoded = decoder
                .decode(&coded)
                .map(|t| t == held_text)
                .unwrap_or(false);
            (coded, cold, decoded, ppm.join().unwrap_or(0))
        })
    };
    let cold_ms = start.elapsed().as_millis();
    if !s.quick {
        tell(&format!("cold and PPM done in {cold_ms} ms"));
    }
    let cold_real = milli(u128::from(coded.len() as u64) * 8000, eval.chars);
    let ppm = milli((u128::from(ppm_q16) * 1000) >> 16, eval.chars);
    let mut gz = GzEncoder::new(Vec::new(), Compression::best());
    gz.write_all(&eval_bytes)?;
    let gz_len = gz.finish()?.len() as u64;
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
    let _ = writeln!(
        out,
        "training    {n_train} works · {} characters · {} MB/s (8 threads) · {} s · {sleeps} sleeps · {evicted} records given way for room · table {} MB",
        train.chars,
        f64_free_mb_s(read_bytes, train_ms),
        train_ms / 1000,
        mind.memory_bytes() >> 20
    );
    let _ = writeln!(
        out,
        "{held:<11} {n_eval} works · {} characters · {} units ({} new) · first choice right {}‰ · {} s (cold and PPM {} s)\nbenchmark   fingerprint {fingerprint} (the same fingerprint means the same held-out bytes: numbers compare)",
        eval.chars,
        eval.units,
        eval.novel,
        (eval.hits * 1000).checked_div(eval.units).unwrap_or(0),
        eval_ms / 1000,
        cold_ms / 1000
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
    if s.quick {
        let _ = writeln!(
            out,
            "  monade cold -      (quick run: no cold mind, no plain PPM, no external compressors)"
        );
    } else {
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
    }
    let _ = writeln!(out, "  gzip -9     {}", fmt_milli(gzip));
    let held_file = std::env::temp_dir().join(format!("monade-held-{}.txt", std::process::id()));
    std::fs::write(&held_file, &eval_bytes)?;
    let externals: &[&str] = if s.quick {
        &[]
    } else {
        &["xz -9e", "zstd -19", "PPMd (7-Zip)"]
    };
    for &name in externals {
        tell(&format!("external compressor: {name}"));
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
        } else if s.quick {
            if model < gzip {
                "monade (trained) beats gzip"
            } else {
                "gzip beats monade (trained)"
            }
        } else if cold_real < gzip {
            "monade cold beats gzip"
        } else {
            "gzip beats monade cold"
        }
    );
    let _ = writeln!(out, "  total time  {} s", t0.elapsed().as_secs());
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
    fn cut_keeps_whole_characters() {
        assert_eq!(cut("caffè".to_string(), 5), "caff");
        assert_eq!(cut("caffè".to_string(), 6), "caffè");
        assert_eq!(cut("abc".to_string(), 10), "abc");
    }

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
            quick: false,
        };
        let quick = Settings {
            unseal: false,
            sleep_every: None,
            limit: Some(100),
            near: 0,
            memory: 64 << 20,
            held: 50,
            quick: true,
        };
        let (q, _) = run(&d, &quick).unwrap();
        assert!(q.contains("quick run") && !q.contains("plain PPM "), "{q}");
        assert!(q.contains("training    1 works · "), "{q}");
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
