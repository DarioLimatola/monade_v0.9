//! The mind on disk: one folder per generation, one file per arena and a manifest with a BLAKE3
//! hash per 4 KiB page (format in `docs/spec/bits-v1.md`).
//!
//! The mind folder holds `current.txt`, naming the generation in use, and the generation
//! folders `gen-NNNNNN`. Arenas are streamed in both directions: a large mind is never copied
//! whole in memory to be saved or loaded.
//!
//! - **Save.** The new generation is written whole in `gen-NNNNNN.tmp` (every file flushed to
//!   disk, the manifest last), the folder is renamed to `gen-NNNNNN`, then `current.txt` is
//!   replaced by one rename. Only then is anything removed: every generation but the new one and
//!   the previous one (kept for recovery), and the folders of interrupted saves. An interruption
//!   at any point leaves the mind in use whole.
//! - **Load.** All or nothing. Nothing saved (no `current.txt`, no arena) gives a new mind.
//!   Anything else that is wrong — `current.txt` malformed or naming a missing generation, a
//!   generation without its manifest, an arena missing, of the wrong size or with a page that
//!   does not match its hash — is a hard error ([`MindStoreError::Lost`]) that says how to go
//!   back to the previous generation. A lost checkpoint is never replaced by a new mind, and
//!   a save refuses to go on over one whose manifest or arena sizes are wrong (the pages are
//!   checked by the load that gave the mind): the author decides.
//! - **0.9.0-alpha:** a mind saved before generations (arenas and manifest in the mind folder
//!   itself) still loads; its first save moves it into a generation.

use monade_core::mind::Mind;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// The manifest file.
pub const MANIFEST: &str = "manifest.txt";
/// First line of the manifest. A format constant: it names the manifest format, first written by
/// 0.8, not the version of Monade that saved the mind. It stays as written, so that every mind
/// saved since 0.8 is recognised; a new manifest format would get a new header.
const HEADER: &str = "monade mind 0.8 · arenas with BLAKE3 per page of 4096 bytes";
/// Page size.
const PAGE: usize = 4096;
/// The extra arena kept beside the mind: the ids of the works it has read.
pub const LEARNED: &str = "learned";
/// The file naming the generation in use.
pub const CURRENT: &str = "current.txt";
/// The prefix of a generation folder (`gen-` and 6 digits).
const GEN: &str = "gen-";
/// The suffix of a file or folder still being written.
const TMP: &str = ".tmp";

/// Errors of the mind on disk.
#[derive(Debug)]
pub enum MindStoreError {
    /// A file cannot be read or written.
    Io(PathBuf, io::Error),
    /// The files are not a mind this version can load; the text says why.
    Invalid(String),
    /// A mind was saved, but its checkpoint is lost or corrupt; the text says what is wrong and
    /// how to go back to the previous generation. Never answered with a new mind.
    Lost(String),
}

impl fmt::Display for MindStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MindStoreError::Io(p, e) => write!(f, "{}: {e}", p.display()),
            MindStoreError::Invalid(m) => write!(f, "mind: {m}"),
            MindStoreError::Lost(m) => write!(f, "checkpoint lost or corrupt: {m}"),
        }
    }
}

fn io_err(p: &Path) -> impl FnOnce(io::Error) -> MindStoreError + '_ {
    move |e| MindStoreError::Io(p.to_path_buf(), e)
}

/// Writes pages and remembers the hash of each.
struct PagedWriter<W: Write> {
    inner: W,
    page: Vec<u8>,
    hashes: Vec<String>,
    size: u64,
}

impl<W: Write> PagedWriter<W> {
    fn new(inner: W) -> Self {
        PagedWriter {
            inner,
            page: Vec::with_capacity(PAGE),
            hashes: Vec::new(),
            size: 0,
        }
    }

    fn flush_page(&mut self) -> io::Result<()> {
        if !self.page.is_empty() {
            self.hashes
                .push(blake3::hash(&self.page).to_hex().to_string());
            self.inner.write_all(&self.page)?;
            self.page.clear();
        }
        Ok(())
    }

    fn finish(mut self) -> io::Result<(u64, Vec<String>, W)> {
        self.flush_page()?;
        self.inner.flush()?;
        Ok((self.size, self.hashes, self.inner))
    }
}

impl<W: Write> Write for PagedWriter<W> {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let n = buf.len();
        while !buf.is_empty() {
            let take = (PAGE - self.page.len()).min(buf.len());
            self.page.extend_from_slice(&buf[..take]);
            buf = &buf[take..];
            if self.page.len() == PAGE {
                self.flush_page()?;
            }
        }
        self.size += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Reads pages and checks each against its hash.
struct PagedReader<R: Read> {
    inner: R,
    page: Vec<u8>,
    pos: usize,
    hashes: std::vec::IntoIter<String>,
    left: u64,
    name: String,
}

impl<R: Read> Read for PagedReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.pos == self.page.len() {
            if self.left == 0 {
                return Ok(0);
            }
            let n = (PAGE as u64).min(self.left) as usize;
            self.page.resize(n, 0);
            self.inner.read_exact(&mut self.page)?;
            self.left -= n as u64;
            self.pos = 0;
            let h = blake3::hash(&self.page).to_hex().to_string();
            if self.hashes.next().as_deref() != Some(h.as_str()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("arena {}: a page does not match its hash", self.name),
                ));
            }
        }
        let n = out.len().min(self.page.len() - self.pos);
        out[..n].copy_from_slice(&self.page[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Whether a mind was saved in `dir`: a generation, a mind of 0.9.0-alpha, or what is left of
/// one (then [`load`] says what is wrong).
pub fn exists(dir: &Path) -> bool {
    !matches!(locate(dir), Ok(None))
}

/// The number of a generation folder named `gen-` and digits, if `name` is one.
fn gen_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix(GEN)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// The generation folders in `dir` (complete or not, not the `.tmp` ones), by number.
fn generations(dir: &Path) -> Vec<(u64, PathBuf)> {
    let mut out: Vec<(u64, PathBuf)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| Some((gen_number(e.file_name().to_str()?)?, e.path())))
        .collect();
    out.sort();
    out
}

/// A lost checkpoint in `dir`: what is wrong, then how to recover. `bad` is the generation found
/// wrong, if any; the newest other complete generation is offered.
fn lost(dir: &Path, bad: Option<&Path>, what: String) -> MindStoreError {
    let back = generations(dir)
        .into_iter()
        .rev()
        .find(|(_, g)| Some(g.as_path()) != bad && g.join(MANIFEST).is_file());
    let how = match back {
        Some((n, _)) => format!(
            "the generation {GEN}{n:06} is kept: to go back to it, in PowerShell \
             `Set-Content -Path '{}' -Value '{GEN}{n:06}'`, then `monade-run stats --mind '{}'` \
             loads it and verifies every page",
            dir.join(CURRENT).display(),
            dir.display()
        ),
        None => format!(
            "no other generation is kept: rename the folder (in PowerShell \
             `Rename-Item -Path '{}' -NewName mind-lost`) and learn again",
            dir.display()
        ),
    };
    MindStoreError::Lost(format!("{what}. Nothing was changed on disk; {how}"))
}

/// Where the mind in `dir` is: `None` if nothing was ever saved there; else the generation
/// named by `current.txt` (it exists and has its manifest), or `dir` itself for a mind of
/// 0.9.0-alpha. Anything in between is [`MindStoreError::Lost`].
fn locate(dir: &Path) -> Result<Option<PathBuf>, MindStoreError> {
    let cur = dir.join(CURRENT);
    match fs::read(&cur) {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes);
            let name = text.trim();
            if gen_number(name).is_none() {
                let shown: String = name.chars().take(40).collect();
                return Err(lost(
                    dir,
                    None,
                    format!(
                        "{} is malformed: it holds {shown:?}, not the name of a generation \
                         folder (like {GEN}000001)",
                        cur.display()
                    ),
                ));
            }
            let g = dir.join(name);
            if !g.is_dir() {
                return Err(lost(
                    dir,
                    Some(&g),
                    format!("{} names {name}, which does not exist", cur.display()),
                ));
            }
            if !g.join(MANIFEST).is_file() {
                return Err(lost(
                    dir,
                    Some(&g),
                    format!("the generation {} lacks its {MANIFEST}", g.display()),
                ));
            }
            Ok(Some(g))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if dir.join(MANIFEST).is_file() {
                return Ok(Some(dir.to_path_buf()));
            }
            let stray: Vec<String> = Mind::ARENAS
                .iter()
                .map(|a| format!("{a}.arena"))
                .filter(|f| dir.join(f).is_file())
                .collect();
            if !stray.is_empty() {
                return Err(lost(
                    dir,
                    None,
                    format!(
                        "{} holds arena files ({}) but neither {CURRENT} nor {MANIFEST}",
                        dir.display(),
                        stray.join(", ")
                    ),
                ));
            }
            if let Some((_, g)) = generations(dir)
                .into_iter()
                .rev()
                .find(|(_, g)| g.join(MANIFEST).is_file())
            {
                return Err(lost(
                    dir,
                    None,
                    format!(
                        "{} holds the generation {} but no {CURRENT}",
                        dir.display(),
                        g.display()
                    ),
                ));
            }
            Ok(None)
        }
        Err(e) => Err(MindStoreError::Io(cur, e)),
    }
}

/// A failure inside the generation `g` of `dir`, as a lost checkpoint (an older format stays
/// [`MindStoreError::Invalid`]).
fn corrupt(dir: &Path, g: &Path, e: MindStoreError) -> MindStoreError {
    match e {
        MindStoreError::Lost(m) => lost(dir, Some(g), m),
        MindStoreError::Io(p, e) => lost(dir, Some(g), format!("{}: {e}", p.display())),
        MindStoreError::Invalid(m) => MindStoreError::Invalid(m),
    }
}

/// One arena of the manifest.
struct Entry {
    name: String,
    size: u64,
    pages: Vec<String>,
}

fn manifest(dir: &Path) -> Result<Vec<Entry>, MindStoreError> {
    let mpath = dir.join(MANIFEST);
    let text = fs::read_to_string(&mpath).map_err(io_err(&mpath))?;
    let bad = |m: String| MindStoreError::Lost(format!("{}: {m}", mpath.display()));
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(bad("unknown manifest header".into()));
    }
    let mut out: Vec<Entry> = Vec::new();
    for line in lines {
        let parts: Vec<&str> = line.split(' ').collect();
        match parts.as_slice() {
            ["arena", name, size] => {
                if !Mind::ARENAS.contains(name) && *name != LEARNED {
                    return Err(bad(format!("unknown arena `{name}`")));
                }
                let size = size
                    .parse()
                    .map_err(|_| bad(format!("bad size of {name}")))?;
                out.push(Entry {
                    name: name.to_string(),
                    size,
                    pages: Vec::new(),
                });
            }
            ["page", hash] => match out.last_mut() {
                Some(e) => e.pages.push(hash.to_string()),
                None => return Err(bad("page before arena".into())),
            },
            [""] => {}
            _ => return Err(bad(format!("unknown line `{line}`"))),
        }
    }
    for e in &out {
        if e.pages.len() as u64 != e.size.div_ceil(PAGE as u64) {
            return Err(bad(format!("arena {}: page count", e.name)));
        }
    }
    Ok(out)
}

/// Opens the arena `e` of the generation `dir`, checking its size; the reader checks every page.
fn open(dir: &Path, e: &Entry) -> Result<PagedReader<BufReader<File>>, MindStoreError> {
    let p = dir.join(format!("{}.arena", e.name));
    let f = File::open(&p)
        .map_err(|err| MindStoreError::Lost(format!("arena {}: {}: {err}", e.name, p.display())))?;
    let real = f.metadata().map_err(io_err(&p))?.len();
    if real != e.size {
        return Err(MindStoreError::Lost(format!(
            "arena {}: {real} bytes, the manifest says {}",
            e.name, e.size
        )));
    }
    Ok(PagedReader {
        inner: BufReader::with_capacity(1 << 20, f),
        page: Vec::new(),
        pos: 0,
        hashes: e.pages.clone().into_iter(),
        left: e.size,
        name: e.name.clone(),
    })
}

/// The arena `learned` of the generation `dir`, every page checked (empty if it has none; a
/// `learned.txt` of 0.8.2 is read too).
fn learned_of(dir: &Path, entries: &[Entry]) -> Result<Vec<u8>, MindStoreError> {
    match entries.iter().find(|e| e.name == LEARNED) {
        Some(e) => {
            let mut out = Vec::new();
            open(dir, e)?
                .read_to_end(&mut out)
                .map_err(|err| MindStoreError::Lost(format!("arena {LEARNED}: {err}")))?;
            Ok(out)
        }
        None => Ok(fs::read(dir.join("learned.txt")).unwrap_or_default()),
    }
}

/// Loads the mind in `dir`; a new mind only if nothing was ever saved there. A lost or corrupt
/// checkpoint is an error ([`MindStoreError::Lost`]), never a new mind.
pub fn load(dir: &Path) -> Result<Mind, MindStoreError> {
    match locate(dir)? {
        None => Ok(Mind::new()),
        Some(g) => load_gen(&g).map_err(|e| corrupt(dir, &g, e)),
    }
}

/// The folder of the generation in use: `dir/<name in current.txt>`, or `dir` itself for a mind
/// saved before generations (0.9.0-alpha), when nothing is saved or when the checkpoint is lost
/// (for the tests; [`load`] and [`save`] check).
#[cfg(test)]
pub fn current(dir: &Path) -> PathBuf {
    locate(dir)
        .ok()
        .flatten()
        .unwrap_or_else(|| dir.to_path_buf())
}

fn load_gen(dir: &Path) -> Result<Mind, MindStoreError> {
    let entries = manifest(dir)?;
    let mut mind = Mind::new();
    for name in Mind::ARENAS {
        if Mind::OPTIONAL_ARENAS.contains(&name) && !entries.iter().any(|e| e.name == name) {
            continue;
        }
        let e = entries.iter().find(|e| e.name == name).ok_or_else(|| {
            MindStoreError::Invalid(format!(
                "arena {name} missing: this mind was saved by an older Monade (v{} needs it); \
                     rename its folder (for example mind-old) and learn again",
                env!("CARGO_PKG_VERSION")
            ))
        })?;
        let mut r = open(dir, e)?;
        mind.read_arena(name, &mut r, e.size).map_err(|err| {
            MindStoreError::Lost(format!("{err} (a page may not match its hash)"))
        })?;
    }
    learned_of(dir, &entries)?;
    if mind.mixer_restarted() {
        eprintln!(
            "note: the mixer of this mind was saved by an older Monade: it starts again \
             (the contexts and the dictionary are kept); the next save writes the new one"
        );
    }
    Ok(mind)
}

/// The quick check of the generation `g`: its manifest, and every arena it names present with
/// its size (the pages are checked by every load). Returns the manifest.
fn complete(g: &Path) -> Result<Vec<Entry>, MindStoreError> {
    let entries = manifest(g)?;
    for e in &entries {
        open(g, e)?;
    }
    Ok(entries)
}

/// The list of works the mind in `dir` has read, saved with it (empty if none).
/// A `learned.txt` of 0.8.2 is read too.
pub fn load_learned(dir: &Path) -> Result<Vec<u8>, MindStoreError> {
    match locate(dir)? {
        None => Ok(fs::read(dir.join("learned.txt")).unwrap_or_default()),
        Some(g) => complete(&g)
            .and_then(|entries| learned_of(&g, &entries))
            .map_err(|e| corrupt(dir, &g, e)),
    }
}

/// Saves the mind in `dir`, keeping the list of works it has read.
pub fn save(dir: &Path, mind: &Mind) -> Result<(), MindStoreError> {
    let learned = load_learned(dir)?;
    save_with(dir, mind, &learned)
}

/// Saves the mind and the list of works it has read, as one, atomically: everything is written
/// into a new generation folder; only then `current.txt` is replaced (one rename). The previous
/// generation is kept for recovery, older ones and leftovers of interrupted saves are removed.
/// An interruption at any point leaves the previous mind whole. A lost checkpoint in `dir` (one
/// that `current.txt` does not name whole, or whose manifest or arena sizes are wrong) is
/// refused ([`MindStoreError::Lost`]): it is never overwritten. The pages are checked by every
/// load, not here (a save would read the whole mind again).
pub fn save_with(dir: &Path, mind: &Mind, learned: &[u8]) -> Result<(), MindStoreError> {
    fs::create_dir_all(dir).map_err(io_err(dir))?;
    let old = locate(dir)?;
    if let Some(g) = &old {
        complete(g).map_err(|e| corrupt(dir, g, e))?;
    }
    let n = generations(dir).last().map_or(0, |(n, _)| *n) + 1;
    let name = format!("{GEN}{n:06}");
    let next = dir.join(&name);
    let tmp = dir.join(format!("{name}{TMP}"));
    if tmp.exists() {
        fs::remove_dir_all(&tmp).map_err(io_err(&tmp))?;
    }
    save_gen(&tmp, mind, learned)?;
    fault("folder")?;
    fs::rename(&tmp, &next).map_err(io_err(&next))?;
    fault("current")?;
    let ctmp = dir.join(format!("{CURRENT}{TMP}"));
    write_synced(&ctmp, format!("{name}\n").as_bytes())?;
    fs::rename(&ctmp, dir.join(CURRENT)).map_err(io_err(dir))?;
    tidy(dir, &name, old.as_deref());
    Ok(())
}

/// After a save: removes every generation folder but `keep` and the previous one, the folders
/// of interrupted saves, and the files of a mind of 0.9.0-alpha once moved into a generation.
/// Failures are ignored (the mind in use is already whole).
fn tidy(dir: &Path, keep: &str, previous: Option<&Path>) {
    let previous_name = previous
        .filter(|p| *p != dir)
        .and_then(|p| p.file_name())
        .and_then(|f| f.to_str());
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let file_name = entry.file_name();
        let Some(f) = file_name.to_str() else {
            continue;
        };
        let generation = gen_number(f.strip_suffix(TMP).unwrap_or(f)).is_some();
        if generation && f != keep && Some(f) != previous_name && entry.path().is_dir() {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
    if previous == Some(dir) {
        for f in Mind::ARENAS.iter().map(|a| format!("{a}.arena")).chain([
            MANIFEST.into(),
            format!("{LEARNED}.arena"),
            "learned.txt".into(),
        ]) {
            let _ = fs::remove_file(dir.join(f));
        }
    }
}

/// Writes `bytes` to `p` and flushes them to disk.
fn write_synced(p: &Path, bytes: &[u8]) -> Result<(), MindStoreError> {
    let mut f = File::create(p).map_err(io_err(p))?;
    f.write_all(bytes).map_err(io_err(p))?;
    f.sync_all().map_err(io_err(p))
}

/// Writes one arena file through `fill`, flushes it to disk; returns its size and page hashes.
fn write_arena(
    p: &Path,
    fill: impl FnOnce(&mut PagedWriter<BufWriter<File>>) -> io::Result<()>,
) -> Result<(u64, Vec<String>), MindStoreError> {
    let f = File::create(p).map_err(io_err(p))?;
    let mut w = PagedWriter::new(BufWriter::with_capacity(1 << 20, f));
    fill(&mut w).map_err(io_err(p))?;
    let (size, pages, inner) = w.finish().map_err(io_err(p))?;
    let f = inner
        .into_inner()
        .map_err(|e| MindStoreError::Io(p.to_path_buf(), e.into_error()))?;
    f.sync_all().map_err(io_err(p))?;
    Ok((size, pages))
}

/// Writes a whole generation in the new folder `dir`: the arenas, then the manifest.
fn save_gen(dir: &Path, mind: &Mind, learned: &[u8]) -> Result<(), MindStoreError> {
    fs::create_dir_all(dir).map_err(io_err(dir))?;
    let mut text = format!("{HEADER}\n");
    let mut add = |name: &str, (size, pages): (u64, Vec<String>)| {
        text.push_str(&format!("arena {name} {size}\n"));
        for h in pages {
            text.push_str(&format!("page {h}\n"));
        }
    };
    for name in Mind::ARENAS {
        let p = dir.join(format!("{name}.arena"));
        add(name, write_arena(&p, |w| mind.write_arena(name, w))?);
        fault("arena")?;
    }
    if !learned.is_empty() {
        let p = dir.join(format!("{LEARNED}.arena"));
        add(LEARNED, write_arena(&p, |w| w.write_all(learned))?);
    }
    write_synced(&dir.join(MANIFEST), text.as_bytes())
}

/// A failure injected by the tests at the step `at` of a save; outside tests, nothing.
#[cfg(not(test))]
fn fault(_at: &str) -> Result<(), MindStoreError> {
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// The step of a save at which the tests make it fail.
    static FAULT: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// A failure injected by the tests at the step `at` of a save.
#[cfg(test)]
fn fault(at: &str) -> Result<(), MindStoreError> {
    if FAULT.with(std::cell::Cell::get) == Some(at) {
        return Err(MindStoreError::Io(
            PathBuf::from(at),
            io::Error::other("injected failure"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty folder for one test.
    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("monade-mind-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    /// Two different minds.
    fn minds() -> (Mind, Mind) {
        let mut a = Mind::new();
        a.read(&"una selva oscura, una selva selvaggia ".repeat(200));
        let mut b = Mind::new();
        b.read(&"nel mezzo del cammin di nostra vita ".repeat(200));
        (a, b)
    }

    /// The names of the generation folders in `d` (the `.tmp` ones too), sorted.
    fn folders(d: &Path) -> Vec<String> {
        let mut v: Vec<String> = fs::read_dir(d)
            .unwrap()
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .collect();
        v.sort();
        v
    }

    /// `d` with mind `a` saved, then mind `b` (with a list of works): the previous generation
    /// holds `a`, the current one `b`.
    fn two_generations(name: &str) -> (PathBuf, Mind, Mind) {
        let d = folder(name);
        let (a, b) = minds();
        save(&d, &a).unwrap();
        save_with(&d, &b, b"it/it-Q1.txt\n").unwrap();
        assert_eq!(folders(&d), ["gen-000001", "gen-000002"]);
        (d, a, b)
    }

    /// The load is a lost checkpoint whose text holds `what`; nothing loads, nothing saves, and
    /// the disk is not changed.
    fn assert_lost(d: &Path, what: &str) -> String {
        assert_lost_as(d, what, true)
    }

    /// [`assert_lost`]; `refused`: a save is refused too (false for a page that does not match
    /// its hash: only a load reads every page).
    fn assert_lost_as(d: &Path, what: &str, refused: bool) -> String {
        let before = folders(d);
        let m = match load(d) {
            Err(e @ MindStoreError::Lost(_)) => e.to_string(),
            Err(e) => panic!("not a lost checkpoint: {e}"),
            Ok(_) => panic!("a lost checkpoint loaded as a mind ({what})"),
        };
        assert!(m.starts_with("checkpoint lost or corrupt: "), "{m}");
        assert!(m.contains(what), "{what:?} not in {m}");
        assert!(exists(d), "a lost checkpoint is not `no mind`");
        if !refused {
            return m;
        }
        assert!(matches!(load_learned(d), Err(MindStoreError::Lost(_))));
        let (x, _) = minds();
        assert!(matches!(save(d, &x), Err(MindStoreError::Lost(_))));
        assert!(matches!(
            save_with(d, &x, b""),
            Err(MindStoreError::Lost(_))
        ));
        assert_eq!(folders(d), before, "a refused save changed the disk");
        m
    }

    /// Follows the advice of a lost checkpoint: `current.txt` names the previous generation.
    fn go_back(d: &Path, m: &str, previous: &str) {
        assert!(
            m.contains(&format!("generation {previous} is kept")) && m.contains("Set-Content"),
            "{m}"
        );
        fs::write(d.join(CURRENT), format!("{previous}\n")).unwrap();
    }

    #[test]
    fn save_load_and_tamper() {
        let d = folder("tamper");
        assert!(!exists(&d));
        let (m, _) = minds();
        save(&d, &m).unwrap();
        let back = load(&d).unwrap();
        assert_eq!(back.to_arenas(), m.to_arenas());
        save_with(&d, &m, b"it/it-Q1.txt\n").unwrap();
        assert!(d.join(CURRENT).is_file() && current(&d) != d);
        save(&d, &m).unwrap();
        assert_eq!(load_learned(&d).unwrap(), b"it/it-Q1.txt\n");
        let p = current(&d).join("contexts.arena");
        let mut bytes = fs::read(&p).unwrap();
        bytes[5000] ^= 1;
        fs::write(&p, bytes).unwrap();
        assert!(matches!(load(&d), Err(MindStoreError::Lost(_))));
        let mp = current(&d).join(MANIFEST);
        let text = fs::read_to_string(&mp)
            .unwrap()
            .replace("arena state", "arena ../x");
        fs::write(&mp, text).unwrap();
        assert!(matches!(load(&d), Err(MindStoreError::Lost(m)) if m.contains("unknown arena")));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn only_nothing_saved_is_a_new_mind() {
        let d = folder("nothing");
        // No folder at all, then an empty folder.
        assert!(!exists(&d));
        assert_eq!(load(&d).unwrap().stats().units, 0);
        fs::create_dir_all(&d).unwrap();
        assert_eq!(load(&d).unwrap().stats().units, 0);
        assert!(load_learned(&d).unwrap().is_empty());
        // The first save interrupted while its folder was written: still nothing saved.
        fs::create_dir_all(d.join("gen-000001.tmp")).unwrap();
        fs::write(d.join("gen-000001.tmp").join("units.arena"), b"half").unwrap();
        assert!(!exists(&d));
        assert_eq!(load(&d).unwrap().stats().units, 0);
        let (a, _) = minds();
        save(&d, &a).unwrap();
        assert_eq!(folders(&d), ["gen-000001"]);
        assert_eq!(load(&d).unwrap().to_arenas(), a.to_arenas());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_missing_or_renamed_generation_is_an_error() {
        let (d, a, _) = two_generations("renamed");
        fs::rename(d.join("gen-000002"), d.join("gen-x")).unwrap();
        let m = assert_lost(&d, "names gen-000002, which does not exist");
        go_back(&d, &m, "gen-000001");
        assert_eq!(load(&d).unwrap().to_arenas(), a.to_arenas());
        // Saving again after the recovery works and keeps the generation recovered.
        save(&d, &a).unwrap();
        assert_eq!(folders(&d), ["gen-000001", "gen-000002", "gen-x"]);
        let _ = fs::remove_dir_all(&d);
        // With no previous generation the advice is to rename the folder.
        let d = folder("removed");
        save(&d, &a).unwrap();
        fs::remove_dir_all(d.join("gen-000001")).unwrap();
        let m = assert_lost(&d, "which does not exist");
        assert!(m.contains("no other generation is kept"), "{m}");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_generation_without_manifest_is_an_error() {
        let (d, a, _) = two_generations("manifest");
        fs::remove_file(d.join("gen-000002").join(MANIFEST)).unwrap();
        let m = assert_lost(&d, "lacks its manifest.txt");
        go_back(&d, &m, "gen-000001");
        assert_eq!(load(&d).unwrap().to_arenas(), a.to_arenas());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_corrupt_current_txt_is_an_error() {
        for text in [
            "",
            "garbage",
            "gen-",
            "gen-../x",
            "gen-00000a",
            "\u{0}\u{1}",
        ] {
            let (d, _, b) = two_generations("current");
            fs::write(d.join(CURRENT), text).unwrap();
            let m = assert_lost(&d, "is malformed");
            go_back(&d, &m, "gen-000002");
            assert_eq!(load(&d).unwrap().to_arenas(), b.to_arenas());
            let _ = fs::remove_dir_all(&d);
        }
        // `current.txt` deleted, the generations still there.
        let (d, _, b) = two_generations("no-current");
        fs::remove_file(d.join(CURRENT)).unwrap();
        let m = assert_lost(&d, "but no current.txt");
        go_back(&d, &m, "gen-000002");
        assert_eq!(load(&d).unwrap().to_arenas(), b.to_arenas());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn an_incomplete_generation_is_an_error() {
        type Damage = fn(&Path);
        let cases: [(&str, Damage, &str, bool); 6] = [
            (
                "missing arena",
                |g| fs::remove_file(g.join("near.arena")).unwrap(),
                "arena near",
                true,
            ),
            (
                "longer arena",
                |g| {
                    let p = g.join("units.arena");
                    let mut b = fs::read(&p).unwrap();
                    b.push(0);
                    fs::write(&p, b).unwrap();
                },
                "the manifest says",
                true,
            ),
            (
                "shorter arena",
                |g| {
                    let p = g.join("contexts.arena");
                    let b = fs::read(&p).unwrap();
                    fs::write(&p, &b[..b.len() - 1]).unwrap();
                },
                "the manifest says",
                true,
            ),
            (
                "page hash",
                |g| {
                    let p = g.join("spelling.arena");
                    let mut b = fs::read(&p).unwrap();
                    b[4097] ^= 0x40;
                    fs::write(&p, b).unwrap();
                },
                "arena spelling",
                false,
            ),
            (
                "learned page hash",
                |g| {
                    let p = g.join("learned.arena");
                    let mut b = fs::read(&p).unwrap();
                    b[0] ^= 1;
                    fs::write(&p, b).unwrap();
                },
                "arena learned",
                false,
            ),
            (
                "manifest",
                |g| {
                    let p = g.join(MANIFEST);
                    let t = fs::read_to_string(&p).unwrap();
                    fs::write(&p, &t[..t.len() / 2]).unwrap();
                },
                "manifest.txt",
                true,
            ),
        ];
        for (case, damage, what, refused) in cases {
            let (d, a, _) = two_generations("incomplete");
            damage(&d.join("gen-000002"));
            let m = assert_lost_as(&d, what, refused);
            assert!(!m.contains("older Monade"), "{case}: {m}");
            go_back(&d, &m, "gen-000001");
            assert_eq!(load(&d).unwrap().to_arenas(), a.to_arenas(), "{case}");
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn an_interrupted_save_keeps_the_previous_generation() {
        for at in ["arena", "folder", "current"] {
            let (d, _, b) = two_generations("interrupted");
            let (mut c, _) = minds();
            c.read("a third mind, different from the other two ");
            FAULT.with(|f| f.set(Some(at)));
            let failed = save(&d, &c);
            FAULT.with(|f| f.set(None));
            assert!(failed.is_err(), "{at}");
            // The mind in use and the previous generation are whole, whatever was left behind.
            assert_eq!(load(&d).unwrap().to_arenas(), b.to_arenas(), "{at}");
            assert_eq!(load_learned(&d).unwrap(), b"it/it-Q1.txt\n");
            let left = folders(&d);
            assert!(
                left.starts_with(&["gen-000001".into(), "gen-000002".into()]),
                "{at}: {left:?}"
            );
            assert_eq!(
                left.len(),
                3,
                "{at}: the interrupted save leaves its folder"
            );
            // The next save completes; it keeps only itself and the previous generation.
            save(&d, &c).unwrap();
            assert_eq!(load(&d).unwrap().to_arenas(), c.to_arenas(), "{at}");
            assert_eq!(load_learned(&d).unwrap(), b"it/it-Q1.txt\n");
            let left = folders(&d);
            assert_eq!(left.len(), 2, "{at}: {left:?}");
            assert_eq!(
                left[0], "gen-000002",
                "{at}: the previous generation is kept"
            );
            assert!(!d.join(format!("{CURRENT}{TMP}")).exists());
            fs::write(d.join(CURRENT), "gen-000002\n").unwrap();
            assert_eq!(load(&d).unwrap().to_arenas(), b.to_arenas(), "{at}");
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn a_mind_of_0_9_0_alpha_still_loads() {
        let d = folder("alpha");
        let (a, b) = minds();
        // Arenas and manifest in the mind folder itself.
        save_gen(&d, &a, b"it/it-Q2.txt\n").unwrap();
        assert!(exists(&d) && current(&d) == d);
        assert_eq!(load(&d).unwrap().to_arenas(), a.to_arenas());
        assert_eq!(load_learned(&d).unwrap(), b"it/it-Q2.txt\n");
        // Damaged, it is lost too.
        let p = d.join("scars.arena");
        let bytes = fs::read(&p).unwrap();
        fs::write(&p, b"x").unwrap();
        assert_lost(&d, "arena scars");
        fs::write(&p, bytes).unwrap();
        // Its first save moves it into a generation and removes the old files.
        save(&d, &b).unwrap();
        assert_eq!(folders(&d), ["gen-000001"]);
        assert!(!d.join(MANIFEST).exists() && !d.join("units.arena").exists());
        assert_eq!(load(&d).unwrap().to_arenas(), b.to_arenas());
        assert_eq!(load_learned(&d).unwrap(), b"it/it-Q2.txt\n");
        // Arena files with neither current.txt nor a manifest: lost, not a new mind.
        let e = folder("stray");
        fs::create_dir_all(&e).unwrap();
        fs::write(e.join("units.arena"), b"").unwrap();
        assert_lost(&e, "neither current.txt nor manifest.txt");
        let _ = fs::remove_dir_all(&d);
        let _ = fs::remove_dir_all(&e);
    }
}
