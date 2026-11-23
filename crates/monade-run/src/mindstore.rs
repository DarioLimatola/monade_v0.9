//! The mind on disk: one file per arena and a manifest with a BLAKE3 hash per 4 KiB page.
//!
//! Arenas are streamed in both directions: a large mind is never copied whole in
//! memory to be saved or loaded. A save never leaves a half-written mind: every
//! file is written beside its final name and renamed only when all are complete;
//! the manifest is renamed last. A load verifies the size and every page.

use monade_core::mind::Mind;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// The manifest file.
pub const MANIFEST: &str = "manifest.txt";
/// First line of the manifest.
const HEADER: &str = "monade mind 0.8 · arenas with BLAKE3 per page of 4096 bytes";
/// Page size.
const PAGE: usize = 4096;
/// The extra arena kept beside the mind: the ids of the works it has read.
pub const LEARNED: &str = "learned";

/// Errors of the mind on disk.
#[derive(Debug)]
pub enum MindStoreError {
    /// A file cannot be read or written.
    Io(PathBuf, io::Error),
    /// The files are not a valid mind; the text says why.
    Invalid(String),
}

impl fmt::Display for MindStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MindStoreError::Io(p, e) => write!(f, "{}: {e}", p.display()),
            MindStoreError::Invalid(m) => write!(f, "mind: {m}"),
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

    fn finish(mut self) -> io::Result<(u64, Vec<String>)> {
        self.flush_page()?;
        self.inner.flush()?;
        Ok((self.size, self.hashes))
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

/// Whether a mind is saved in `dir`.
pub fn exists(dir: &Path) -> bool {
    current(dir).join(MANIFEST).is_file()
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
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(MindStoreError::Invalid("unknown manifest".into()));
    }
    let mut out: Vec<Entry> = Vec::new();
    for line in lines {
        let parts: Vec<&str> = line.split(' ').collect();
        match parts.as_slice() {
            ["arena", name, size] => {
                if !Mind::ARENAS.contains(name) && *name != LEARNED {
                    return Err(MindStoreError::Invalid(format!("unknown arena `{name}`")));
                }
                let size = size
                    .parse()
                    .map_err(|_| MindStoreError::Invalid(format!("bad size of {name}")))?;
                out.push(Entry {
                    name: name.to_string(),
                    size,
                    pages: Vec::new(),
                });
            }
            ["page", hash] => match out.last_mut() {
                Some(e) => e.pages.push(hash.to_string()),
                None => return Err(MindStoreError::Invalid("page before arena".into())),
            },
            [""] => {}
            _ => return Err(MindStoreError::Invalid(format!("unknown line `{line}`"))),
        }
    }
    for e in &out {
        if e.pages.len() as u64 != e.size.div_ceil(PAGE as u64) {
            return Err(MindStoreError::Invalid(format!(
                "arena {}: page count",
                e.name
            )));
        }
    }
    Ok(out)
}

/// Loads the mind in `dir`, or a new mind if there is none.
pub fn load(dir: &Path) -> Result<Mind, MindStoreError> {
    load_gen(&current(dir))
}

/// The file naming the generation in use.
pub const CURRENT: &str = "current.txt";

/// The folder of the generation in use: `dir/<name in current.txt>`, or `dir` itself for a
/// mind saved before generations (0.9.0-alpha).
pub fn current(dir: &Path) -> PathBuf {
    fs::read_to_string(dir.join(CURRENT))
        .ok()
        .map(|n| n.trim().to_string())
        .filter(|n| n.starts_with("gen-") && !n.contains(['/', '\\', '.']))
        .map_or_else(|| dir.to_path_buf(), |n| dir.join(n))
}

fn load_gen(dir: &Path) -> Result<Mind, MindStoreError> {
    if !exists(dir) {
        return Ok(Mind::new());
    }
    let entries = manifest(dir)?;
    let mut mind = Mind::new();
    for name in Mind::ARENAS {
        let e = entries.iter().find(|e| e.name == name).ok_or_else(|| {
            MindStoreError::Invalid(format!(
                "arena {name} missing: this mind was saved by an older Monade (v{} needs it); \
                     rename its folder (for example mind-old) and learn again",
                env!("CARGO_PKG_VERSION")
            ))
        })?;
        let p = dir.join(format!("{name}.arena"));
        let f = File::open(&p).map_err(io_err(&p))?;
        let real = f.metadata().map_err(io_err(&p))?.len();
        if real != e.size {
            return Err(MindStoreError::Invalid(format!(
                "arena {name}: {real} bytes, the manifest says {}",
                e.size
            )));
        }
        let mut r = PagedReader {
            inner: BufReader::with_capacity(1 << 20, f),
            page: Vec::new(),
            pos: 0,
            hashes: e.pages.clone().into_iter(),
            left: e.size,
            name: name.to_string(),
        };
        mind.read_arena(name, &mut r, e.size).map_err(|err| {
            MindStoreError::Invalid(format!("{err} (a page may not match its hash)"))
        })?;
    }
    Ok(mind)
}

/// The list of works the mind in `dir` has read, saved with it (empty if none).
/// A `learned.txt` of 0.8.2 is read too.
pub fn load_learned(dir: &Path) -> Result<Vec<u8>, MindStoreError> {
    let dir = &current(dir);
    if exists(dir) {
        if let Some(e) = manifest(dir)?.into_iter().find(|e| e.name == LEARNED) {
            let p = dir.join(format!("{LEARNED}.arena"));
            let f = File::open(&p).map_err(io_err(&p))?;
            let mut r = PagedReader {
                inner: BufReader::new(f),
                page: Vec::new(),
                pos: 0,
                hashes: e.pages.into_iter(),
                left: e.size,
                name: LEARNED.into(),
            };
            let mut out = Vec::new();
            r.read_to_end(&mut out).map_err(io_err(&p))?;
            return Ok(out);
        }
    }
    let old = dir.join("learned.txt");
    Ok(fs::read(old).unwrap_or_default())
}

/// Saves the mind in `dir`, keeping the list of works it has read.
pub fn save(dir: &Path, mind: &Mind) -> Result<(), MindStoreError> {
    let learned = load_learned(dir)?;
    save_with(dir, mind, &learned)
}

/// Saves the mind and the list of works it has read, as one, atomically: everything is written
/// into a new generation folder; only then `current.txt` is replaced (one rename) and the old
/// generation removed. An interruption at any point leaves the previous mind whole.
pub fn save_with(dir: &Path, mind: &Mind, learned: &[u8]) -> Result<(), MindStoreError> {
    fs::create_dir_all(dir).map_err(io_err(dir))?;
    let old = current(dir);
    let n = old
        .file_name()
        .and_then(|f| f.to_str())
        .and_then(|f| f.strip_prefix("gen-"))
        .and_then(|f| f.parse::<u64>().ok())
        .unwrap_or(0);
    let name = format!("gen-{:06}", n + 1);
    let next = dir.join(&name);
    if next.exists() {
        fs::remove_dir_all(&next).map_err(io_err(&next))?;
    }
    save_gen(&next, mind, learned)?;
    let tmp = dir.join(format!("{CURRENT}.tmp"));
    fs::write(&tmp, format!("{name}\n")).map_err(io_err(&tmp))?;
    fs::rename(&tmp, dir.join(CURRENT)).map_err(io_err(dir))?;
    if old != dir {
        let _ = fs::remove_dir_all(&old);
    } else {
        // A mind of 0.9.0-alpha in the folder itself: its files are no longer needed.
        for f in Mind::ARENAS.iter().map(|a| format!("{a}.arena")).chain([
            MANIFEST.into(),
            format!("{LEARNED}.arena"),
            "learned.txt".into(),
        ]) {
            let _ = fs::remove_file(dir.join(f));
        }
    }
    Ok(())
}

fn save_gen(dir: &Path, mind: &Mind, learned: &[u8]) -> Result<(), MindStoreError> {
    fs::create_dir_all(dir).map_err(io_err(dir))?;
    let mut text = format!("{HEADER}\n");
    let mut renames = Vec::new();
    for name in Mind::ARENAS {
        let fin = dir.join(format!("{name}.arena"));
        let tmp = dir.join(format!("{name}.arena.tmp"));
        let f = File::create(&tmp).map_err(io_err(&tmp))?;
        let mut w = PagedWriter::new(BufWriter::with_capacity(1 << 20, f));
        mind.write_arena(name, &mut w).map_err(io_err(&tmp))?;
        let (size, pages) = w.finish().map_err(io_err(&tmp))?;
        text.push_str(&format!("arena {name} {size}\n"));
        for h in pages {
            text.push_str(&format!("page {h}\n"));
        }
        renames.push((tmp, fin));
    }
    if !learned.is_empty() {
        let fin = dir.join(format!("{LEARNED}.arena"));
        let tmp = dir.join(format!("{LEARNED}.arena.tmp"));
        let f = File::create(&tmp).map_err(io_err(&tmp))?;
        let mut w = PagedWriter::new(BufWriter::new(f));
        w.write_all(learned).map_err(io_err(&tmp))?;
        let (size, pages) = w.finish().map_err(io_err(&tmp))?;
        text.push_str(&format!("arena {LEARNED} {size}\n"));
        for h in pages {
            text.push_str(&format!("page {h}\n"));
        }
        renames.push((tmp, fin));
    }
    let tmp = dir.join(format!("{MANIFEST}.tmp"));
    fs::write(&tmp, text).map_err(io_err(&tmp))?;
    renames.push((tmp, dir.join(MANIFEST)));
    for (tmp, fin) in renames {
        fs::rename(&tmp, &fin).map_err(io_err(&fin))?;
    }
    if !learned.is_empty() {
        let _ = fs::remove_file(dir.join("learned.txt"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_load_and_tamper() {
        let d = std::env::temp_dir().join(format!("monade-mind-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        assert!(!exists(&d));
        let mut m = Mind::new();
        m.read(&"una selva oscura, una selva selvaggia ".repeat(200));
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
        assert!(matches!(load(&d), Err(MindStoreError::Invalid(_))));
        let mp = current(&d).join(MANIFEST);
        let text = fs::read_to_string(&mp)
            .unwrap()
            .replace("arena state", "arena ../x");
        fs::write(&mp, text).unwrap();
        assert!(matches!(load(&d), Err(MindStoreError::Invalid(m)) if m.contains("unknown arena")));
        let _ = fs::remove_dir_all(&d);
    }
}
