//! `monade-run`: the command line of the Monade.
//!
//! The only writer of point 0 and of the specifications; it also verifies the
//! Monade (`check`), runs the mind (`read`, `predict`, `sleep`, `stats`, `learn`, `bench`) and
//! serves its interface (`specchio`). Before `learn` and `bench` the checks run as a self-test
//! (ring 1): if one fails, nothing runs. Errors are values: every command returns its text or an
//! error, and `main` prints it.

#![forbid(unsafe_code)]

mod bench;
mod check;
mod learn;
mod mindstore;
mod parallel;
mod ppm;
mod runs;
mod specchio;
mod stats;
mod store;
mod talk;
mod words;

use monade_core::origin::{Draft, State};
use monade_core::specs::Specs;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};
use store::StoreError;

const USAGE: &str = "\
monade-run — the only writer of point 0 and of the specifications

USAGE
  monade-run show
  monade-run check   [--runs R]
  monade-run read    FILE [--mind M]
  monade-run predict TEXT [--mind M] [--length N]
  monade-run sleep   [--mind M]
  monade-run stats   [--mind M]
  monade-run learn   [--corpus C] [--mind M] [--memory GB] [--limit MB] [--exclude FILE]
  monade-run specchio [--port P] [--open no] [--runs R] [--mind M]
  monade-run bench   [--corpus C] [--sleep-every K] [--limit MB] [--save M] [--unseal yes] [--near D] [--memory GB | --memory-mb MB] [--held MB] [--mixer on|off] [--words yes|no|control] [--concepts yes|exact|no|control] [--concept-words K] [--concept-mb MB] [--concept-reorganize yes|no] [--groups yes|no] [--tune-mixer KB] [--census yes] [--redundant keep|skip] [--levels 3|2|1] [--logos yes|no|control|ordinary] [--logos-mb MB] [--exchange yes|no|control|shuffled] [--logos-mutate yes|no] [--logos-sleep yes|no] [--concept-logos yes|no] [--consolidate yes|no] [--logos-until MB] [--logos-warm yes|no] [--logos-weights yes|no] [--per-work FILE]
  monade-run bench   [--corpus C] --mind M [--unseal yes] [--near D] [--memory GB] [--held MB] [--mixer on|off]
  monade-run bench   [--corpus C] --write-held FILE
  monade-run compare A B
  monade-run parallel [--dir D] [--control yes]
  monade-run words   [--corpus C] [--limit MB] [--top K] [--window N] [--positions yes|no]
                     [--keep all|nospace|words] [--center yes|no] [--near WORDS]
                     [--gold FILE] [--out FILE] [--vsa yes|no] [--predict yes|no]
                     [--concepts yes|no] [--groups yes|no]
  monade-run tools ARGS...
  monade-run append-foundation --name N --text T --motive M [--state active|suspended] [--amends ID]
  monade-run set-spec KEY VALUE --motive M

  show     point 0 and the specifications
  specchio the interface: a page on this computer only (127.0.0.1, port P, default
           8088), opened in the browser; Ctrl+C or closing the window stops it
  check    verifies the Monade, says what it verified, saves the run in R
  read     the mind reads a UTF-8 file: predicts every unit, measures the surprise,
           learns; prints bits per character and saves the mind
  predict  the 8 best candidates for what follows TEXT; with --length N, the
           continuation of N units (the mind does not learn)
  sleep    tidies the mind: no score is lowered; unreliable contexts are removed; only
           when a partition of the table is more than 90% full, the weakest links are
           deleted (from the lowest score up) until it is at most 75% full; each
           deleted link leaves a scar and comes back only at its second sighting
  stats    what is in the mind
  learn    first the self-test (the checks of `check`; if one fails, nothing runs);
           then the mind reads the training works of corpus C (never validation or test),
           saving as it goes; resumable (the works read are saved with the mind);
           the table of contexts has GB gigabytes (default 6, fixed): when full the weakest
           records give way; 8 threads learn, one per partition;
           reads .txt and .txt.zst (the corpus of `tools corpus build`);
           --limit MB: at most MB megabytes in this run (a new run goes on from there,
           so runs of 20, 80, 400 MB make a mind of 500 MB);
           --exclude FILE: never reads the works whose key is listed in FILE (one per
           line, as written by `bench --write-held`); the key of a work is the Wikidata
           id in its file name (Q and digits, between non-alphanumeric characters), else
           its file name without .txt / .txt.zst; says how many works were skipped
  bench    first the self-test, as `learn` (not with --write-held);
           bits per character on the held-out works of corpus C (folder of .txt,
           one work per file; default: <data>\\corpus, made by `tools library export`) against gzip; validation split unless --unseal yes
           (the sealed test split: only the author opens it); sleeps every K
           thousand characters of training if given; trains on at most MB megabytes;
           --near D uses the nearest context within D bits of Hamming (default 0: off);
           rows: monade frozen-global (every held-out work measured by the same trained
           mind, untouched), monade prequential (the trained mind reads the works in
           order, learning; history goes on across works), monade cold (a new mind on
           the held-out text: real bytes, decoded back), plain PPM (the baseline without
           scores), gzip; xz, zstd and PPMd (7-Zip) when installed; PPMd conditional and
           xz conditional (training <= 64 MiB): (training + held-out) - training, the
           compressor sees the training text the mind learned (PPMd memory = the table,
           at most 4095 MB); invalid UTF-8 is replaced by U+FFFD and counted;
           --memory GB: table of the trained mind (default 3); --memory-mb MB the same
           in megabytes (for the curve of bits per character against memory);
           --census yes: after training, where the table's bytes go and the contexts
           of each order along the training text (phase 0 of the memory plan);
           --redundant skip: a measure (0.9.12): the mixer leaves out the single
           contexts whose unit is their parent's first guess, as if pruned;
           --save M: saves the trained mind in M right after training, before any
           held-out work is read, with the list of the works learned, as a new
           generation (the previous one is kept; a lost or corrupt mind in M is
           refused, never overwritten);
           --mixer on|off: code with the octal mixer instead of the vote with
           escapes (0.9.8, test T4; default on);
           --held MB: size of the held-out text measured (default 16), fixed order,
           with a fingerprint (same fingerprint = same bytes = comparable numbers);
           --mind M: no training: starts from the mind saved in M (made by `learn`)
           and measures the same held-out works; M is never written (not with
           --limit, --sleep-every or --save); --memory then bounds only the cold minds;
           --write-held FILE: writes the keys of the validation and test works of C
           (Wikidata id, else file stem; sorted, one per line) to FILE and stops,
           without training or measuring (the list for `learn --exclude`)
  compare  two benches on the same works, from their --per-work files: B minus A in bits
           per character, its 95 % interval (bootstrap over the works), the verdict
  words    word signatures (plane 3, 512 bits each) learned by random indexing from the
           training works of C (never validation or test): counts the units, keeps the K most
           frequent (default 65536), and for each occurrence adds the index vectors of the
           neighbours within ±N units (default 4; 1 to 8), turned by their position unless
           --positions no; --keep: which units make the stream (default nospace: spaces and
           line breaks dropped; words: letters only); --center yes reads each counter against
           the corpus-wide one; --limit MB: at most MB megabytes of training text;
           --near WORDS: prints the 8 nearest words (Hamming distance) of each word
           of WORDS (separated by spaces or commas);
           --gold FILE: measures T6 (prereg/v0.9.8.md, gold list prereg/t6-pairs.txt);
           --out FILE: writes the signatures of the words (text, one per line: 128 hex
           digits, count, word)
           --vsa yes: test C of the neural plan: bundles of 8 words (roles + majority)
           read back, on random groups and on windows of the validation works
           --predict yes: gate of plan P1: do the signatures of the words before predict the
           word after (hit@8 by Hamming) better than frequency? With a permuted control
           --concepts yes: the semantic octal address of the words (8 concepts, 64, 512):
           the words of each concept, the gold pairs (--gold) and the descent
           --groups yes: concepts of higher order: the last 8 words as one vector (bag and
           ordered), organized by 8; do they tell the concept of the word after?
  tools    runs the Python tools with uv: `tools doctor`, `tools card new ...`

OPTIONS
  --dir D    folder of origin.txt and specs.txt (default: foundations)
  --runs R   folder of the runs (default: runs)
  --mind M   folder of the mind (default: mind): current.txt names the generation in
             use (gen-NNNNNN); a lost or corrupt one stops the command and says how to
             go back to the previous generation, never starts a new mind
  data       MONADE_DATA if set; else D:\\monade-data (C:\\monade-data without a D: drive)
";

/// Errors of the command line.
#[derive(Debug)]
enum CliError {
    /// Wrong arguments; the text says which.
    Usage(String),
    /// The files refused the change.
    Store(StoreError),
    /// A run folder cannot be read or written.
    Runs(runs::RunError),
    /// Some checks failed; the text is the full output.
    ChecksFailed(String),
    /// An external tool (uv, the Python tools) could not run or failed.
    Tool(String),
    /// The mind on disk cannot be read or written.
    Mind(mindstore::MindStoreError),
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CliError::Usage(m) => write!(f, "{m}\n\n{USAGE}"),
            CliError::Store(e) => write!(f, "{e}"),
            CliError::Runs(e) => write!(f, "runs: {e}"),
            CliError::ChecksFailed(out) => write!(f, "some checks failed\n\n{out}"),
            CliError::Tool(m) => write!(f, "{m}"),
            CliError::Mind(e) => write!(f, "{e}"),
        }
    }
}

impl From<StoreError> for CliError {
    fn from(e: StoreError) -> Self {
        CliError::Store(e)
    }
}

impl From<mindstore::MindStoreError> for CliError {
    fn from(e: mindstore::MindStoreError) -> Self {
        CliError::Mind(e)
    }
}

impl From<runs::RunError> for CliError {
    fn from(e: runs::RunError) -> Self {
        CliError::Runs(e)
    }
}

impl From<monade_core::origin::OriginError> for CliError {
    fn from(e: monade_core::origin::OriginError) -> Self {
        CliError::Store(e.into())
    }
}

impl From<monade_core::specs::SpecError> for CliError {
    fn from(e: monade_core::specs::SpecError) -> Self {
        CliError::Store(e.into())
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args, &now()) {
        Ok(out) => {
            print!("{out}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Positional arguments and `--flag value` pairs.
struct Args {
    positional: Vec<String>,
    flags: Vec<(String, String)>,
}

impl Args {
    fn parse(args: &[String]) -> Result<Args, CliError> {
        let mut out = Args {
            positional: Vec::new(),
            flags: Vec::new(),
        };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            match a.strip_prefix("--") {
                Some(name) => {
                    let value = it
                        .next()
                        .ok_or_else(|| CliError::Usage(format!("--{name} needs a value")))?;
                    out.flags.push((name.to_string(), value.clone()));
                }
                None => out.positional.push(a.clone()),
            }
        }
        Ok(out)
    }

    /// The value of a flag, if given.
    fn flag(&self, name: &str) -> Option<&str> {
        self.flags
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }

    /// The value of a flag that must be given.
    fn required(&self, name: &str) -> Result<&str, CliError> {
        self.flag(name)
            .ok_or_else(|| CliError::Usage(format!("missing --{name}")))
    }

    /// Error unless every flag is allowed and given once, with `positional` arguments.
    fn only(&self, allowed: &[&str], positional: usize) -> Result<(), CliError> {
        for (i, (n, _)) in self.flags.iter().enumerate() {
            if !allowed.contains(&n.as_str()) && n != "dir" {
                return Err(CliError::Usage(format!("unknown option --{n}")));
            }
            if self.flags[..i].iter().any(|(m, _)| m == n) {
                return Err(CliError::Usage(format!("--{n} given twice")));
            }
        }
        if self.positional.len() != positional {
            return Err(CliError::Usage(format!(
                "expected {positional} argument(s) after the command"
            )));
        }
        Ok(())
    }

    fn dir(&self) -> PathBuf {
        PathBuf::from(self.flag("dir").unwrap_or("foundations"))
    }

    fn runs(&self) -> PathBuf {
        PathBuf::from(self.flag("runs").unwrap_or(runs::RUNS_DIR))
    }
}

/// Runs one command; `now` is the UTC time, `YYYY-MM-DDTHH:MM:SSZ`.
pub(crate) fn run(args: &[String], now: &str) -> Result<String, CliError> {
    let today = &now[..10.min(now.len())];
    let Some((command, rest)) = args.split_first() else {
        return Ok(USAGE.to_string());
    };
    if command == "tools" {
        return tools_command(rest);
    }
    let a = Args::parse(rest)?;
    match command.as_str() {
        "show" => {
            a.only(&[], 0)?;
            show(&a)
        }
        "append-foundation" => {
            a.only(&["name", "text", "motive", "state", "amends"], 0)?;
            append_foundation(&a, today)
        }
        "set-spec" => {
            a.only(&["motive"], 2)?;
            set_spec(&a, today)
        }
        "check" => {
            a.only(&["runs"], 0)?;
            check_command(&a, now)
        }
        "read" => {
            a.only(&["mind"], 1)?;
            read_command(&a)
        }
        "predict" => {
            a.only(&["mind", "length"], 1)?;
            predict_command(&a)
        }
        "sleep" => {
            a.only(&["mind"], 0)?;
            sleep_command(&a)
        }
        "stats" => {
            a.only(&["mind"], 0)?;
            stats_command(&a)
        }
        "specchio" => {
            a.only(&["port", "runs", "mind", "open"], 0)?;
            specchio_command(&a)
        }
        "learn" => {
            a.only(&["corpus", "mind", "memory", "limit", "exclude"], 0)?;
            learn_command(&a)
        }
        "bench" => {
            a.only(
                &[
                    "corpus",
                    "sleep-every",
                    "limit",
                    "save",
                    "unseal",
                    "near",
                    "memory",
                    "held",
                    "mind",
                    "write-held",
                    "mixer",
                    "words",
                    "concepts",
                    "concept-words",
                    "concept-mb",
                    "concept-reorganize",
                    "groups",
                    "per-work",
                    "tune-mixer",
                    "memory-mb",
                    "census",
                    "redundant",
                    "levels",
                    "logos",
                    "logos-mb",
                    "exchange",
                    "logos-mutate",
                    "logos-sleep",
                    "concept-logos",
                    "consolidate",
                    "logos-until",
                    "logos-warm",
                    "logos-weights",
                ],
                0,
            )?;
            bench_command(&a)
        }
        "compare" => {
            a.only(&[], 2)?;
            compare_command(&a)
        }
        "words" => {
            a.only(
                &[
                    "corpus",
                    "limit",
                    "top",
                    "window",
                    "positions",
                    "keep",
                    "center",
                    "near",
                    "gold",
                    "out",
                    "vsa",
                    "predict",
                    "concepts",
                    "groups",
                ],
                0,
            )?;
            words_command(&a)
        }
        "parallel" => {
            a.only(&["dir", "control"], 0)?;
            let dir = a
                .flag("dir")
                .map_or_else(|| PathBuf::from(r"C:\monade-data\tatoeba"), PathBuf::from);
            let control = yes_no(&a, "control", false)?;
            parallel::run(&dir, control).map_err(|e| CliError::Store(StoreError::Io(dir, e)))
        }
        "help" | "--help" | "-h" => Ok(USAGE.to_string()),
        other => Err(CliError::Usage(format!("unknown command `{other}`"))),
    }
}

fn show(a: &Args) -> Result<String, CliError> {
    show_foundations(&a.dir())
}

/// Point 0 and the specifications in `dir`, as readable text.
fn show_foundations(dir: &std::path::Path) -> Result<String, CliError> {
    let origin = store::load_origin(dir)?;
    let specs = store::load_specs(dir)?;
    let mut out = format!("Monade · foundations in {}\n\n", dir.display());
    let n = origin.entries().len();
    if n == 0 {
        out.push_str("POINT 0  empty (decided last)\n");
    } else {
        let _ = writeln!(out, "POINT 0  {n} entries");
    }
    for f in origin.entries() {
        let amends = f.amends.map_or(String::new(), |id| format!(" amends {id}"));
        let _ = writeln!(
            out,
            "  [{}] {} · v{} · {} · {}{}\n      {}\n      motive: {}",
            f.id,
            f.name,
            f.version,
            f.state.as_str(),
            f.date,
            amends,
            f.text,
            f.motive
        );
    }
    let _ = writeln!(
        out,
        "\nSPECIFICATIONS  checked · {} entries in history",
        specs.history().len()
    );
    let mut seen: Vec<&str> = Vec::new();
    for s in specs.history() {
        if seen.contains(&s.key.as_str()) {
            continue;
        }
        seen.push(&s.key);
        if let Some(cur) = specs.get(&s.key) {
            let lock = if Specs::is_locked(&cur.key) {
                " · locked"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "  {} = {}  (v{} · {}{})",
                cur.key, cur.value, cur.version, cur.date, lock
            );
        }
    }
    Ok(out)
}

fn append_foundation(a: &Args, today: &str) -> Result<String, CliError> {
    let dir = a.dir();
    let mut origin = store::load_origin(&dir)?;
    let state = match a.flag("state") {
        None => State::Active,
        Some(s) => State::parse(s)
            .ok_or_else(|| CliError::Usage("--state is active or suspended".into()))?,
    };
    let amends = match a.flag("amends") {
        None => None,
        Some(s) => Some(
            s.parse()
                .map_err(|_| CliError::Usage("--amends is a foundation id".into()))?,
        ),
    };
    let id = origin.append(Draft {
        name: a.required("name")?.into(),
        text: a.required("text")?.into(),
        date: today.into(),
        motive: a.required("motive")?.into(),
        state,
        amends,
    })?;
    store::save_origin(&dir, &origin)?;
    Ok(format!("point 0: foundation {id} appended\n"))
}

fn set_spec(a: &Args, today: &str) -> Result<String, CliError> {
    let dir = a.dir();
    let mut specs = store::load_specs(&dir)?;
    let (key, value) = (&a.positional[0], &a.positional[1]);
    let version = specs.set(key, value, today, a.required("motive")?)?.version;
    store::save_specs(&dir, &specs)?;
    Ok(format!("specifications: {key} = {value} (v{version})\n"))
}

/// Self-test, ring 1 (0.9.7): the checks run before every `learn` and `bench`, in
/// milliseconds; if one fails the command does not start (a broken kernel must not learn
/// or measure). Nothing is saved in `runs`.
fn self_test(a: &Args) -> Result<(), CliError> {
    let outcomes = check::all(&a.dir());
    let failed: Vec<&check::Outcome> = outcomes.iter().filter(|o| !o.passed).collect();
    let ms = outcomes.iter().map(|o| o.micros).sum::<u64>() / 1000;
    if failed.is_empty() {
        eprintln!(
            "self-test: {} of {} passed in {ms} ms",
            outcomes.len(),
            outcomes.len()
        );
        return Ok(());
    }
    let mut out = format!(
        "self-test failed: {} of {} checks; nothing was run\n",
        failed.len(),
        outcomes.len()
    );
    for o in failed {
        let _ = writeln!(
            out,
            "FAIL  {:<24} {}\n      expected: {}",
            o.id, o.result, o.expected
        );
    }
    Err(CliError::ChecksFailed(out))
}

fn check_command(a: &Args, now: &str) -> Result<String, CliError> {
    let outcomes = check::all(&a.dir());
    let (os, arch, cpu, threads) = runs::machine();
    let passed = outcomes.iter().filter(|o| o.passed).count() as u64;
    let failed = outcomes.len() as u64 - passed;
    let micros = outcomes.iter().map(|o| o.micros).sum();
    let name: String = now
        .chars()
        .filter(char::is_ascii_digit)
        .enumerate()
        .flat_map(|(i, c)| if i == 8 { vec!['-', c] } else { vec![c] })
        .collect();
    let mut meta = runs::Meta {
        name,
        version: env!("CARGO_PKG_VERSION").into(),
        started: now.into(),
        os,
        arch,
        cpu,
        threads,
        passed,
        failed,
        micros,
    };
    let dir = runs::save(&a.runs(), &mut meta, &outcomes)?;
    let mut out = format!(
        "MONADE CHECK  v{}  {}  {} {}  {}  {} threads\n\n",
        meta.version,
        now.replace('T', " ").replace('Z', " UTC"),
        meta.os,
        meta.arch,
        meta.cpu.join(" "),
        meta.threads
    );
    for o in &outcomes {
        let _ = writeln!(
            out,
            "{}  {:<24} {}",
            if o.passed { "ok  " } else { "FAIL" },
            o.id,
            o.result
        );
        if !o.passed {
            let _ = writeln!(out, "      {:<24} expected: {}", "", o.expected);
        }
    }
    let _ = writeln!(
        out,
        "\n{passed} of {} passed in {} ms · saved in {}\n",
        outcomes.len(),
        micros / 1000,
        dir.display()
    );
    if failed == 0 {
        Ok(out)
    } else {
        Err(CliError::ChecksFailed(out))
    }
}

fn mind_dir(a: &Args) -> PathBuf {
    PathBuf::from(a.flag("mind").unwrap_or("mind"))
}

fn number(a: &Args, name: &str) -> Result<Option<u64>, CliError> {
    a.flag(name)
        .map(|v| {
            v.parse()
                .map_err(|_| CliError::Usage(format!("--{name} is a whole number")))
        })
        .transpose()
}

fn read_command(a: &Args) -> Result<String, CliError> {
    let dir = mind_dir(a);
    let mut mind = mindstore::load(&dir)?;
    let path = PathBuf::from(&a.positional[0]);
    let bytes =
        std::fs::read(&path).map_err(|e| CliError::Store(StoreError::Io(path.clone(), e)))?;
    let text = String::from_utf8_lossy(&bytes);
    let start = std::time::Instant::now();
    let r = mind.read(&text);
    let ms = start.elapsed().as_millis();
    mindstore::save(&dir, &mind)?;
    Ok(format!(
        "read {}: {} characters · {} units ({} new) · {}.{:03} bits per character · first choice right {}‰ · {ms} ms\nmind saved in {}\n",
        path.display(),
        r.chars,
        r.units,
        r.novel,
        r.milli_bpc() / 1000,
        r.milli_bpc() % 1000,
        (r.hits * 1000).checked_div(r.units).unwrap_or(0),
        dir.display()
    ))
}

fn predict_command(a: &Args) -> Result<String, CliError> {
    let dir = mind_dir(a);
    if !mindstore::exists(&dir) {
        return Err(CliError::Usage(format!(
            "no mind in {}: run `read` first",
            dir.display()
        )));
    }
    let mind = mindstore::load(&dir)?;
    let prompt = &a.positional[0];
    let n = number(a, "length")?.unwrap_or(0).min(10_000) as usize;
    Ok(format!(
        "after {prompt:?}\n{}",
        talk::prediction(&mind, prompt, n)
    ))
}

fn sleep_command(a: &Args) -> Result<String, CliError> {
    let dir = mind_dir(a);
    let mut mind = mindstore::load(&dir)?;
    let s = mind.sleep();
    mindstore::save(&dir, &mind)?;
    Ok(format!(
        "sleep: {} links before · {} deleted (scarred) · {} contexts removed\n",
        s.links_before, s.deleted, s.contexts_removed
    ))
}

fn stats_command(a: &Args) -> Result<String, CliError> {
    let dir = mind_dir(a);
    let mind = mindstore::load(&dir)?;
    let st = mind.stats();
    let life = mind.life();
    Ok(format!(
        "mind in {}\n  units     {}\n  contexts  {}\n  links     {}  (score 1: {} · 2-3: {} · 4-15: {} · 16-63: {} · 64-253: {} · 254: {})\n  scars     {}\n  sleeps    {}\n  read      {} characters · {}.{:03} bits per character\n",
        dir.display(),
        st.units,
        st.contexts,
        st.links,
        st.bands[0],
        st.bands[1],
        st.bands[2],
        st.bands[3],
        st.bands[4],
        st.bands[5],
        st.scars,
        st.sleeps,
        life.chars,
        life.milli_bpc() / 1000,
        life.milli_bpc() % 1000
    ))
}

/// The data folder: MONADE_DATA if set; on Windows D:\\monade-data if a D: drive exists,
/// else C:\\monade-data; elsewhere ~/monade-data (the same rule as the Python tools).
pub(crate) fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("MONADE_DATA") {
        return PathBuf::from(d);
    }
    if cfg!(windows) {
        if std::path::Path::new("D:\\").exists() {
            PathBuf::from("D:\\monade-data")
        } else {
            PathBuf::from("C:\\monade-data")
        }
    } else {
        std::env::var_os("HOME")
            .map_or_else(|| PathBuf::from("."), PathBuf::from)
            .join("monade-data")
    }
}

fn memory(a: &Args) -> Result<u64, CliError> {
    Ok(number(a, "memory")?.map_or(bench::MEMORY_DEFAULT, |gb| gb.max(1) << 30))
}

fn corpus(a: &Args) -> PathBuf {
    a.flag("corpus")
        .map_or_else(|| data_dir().join("corpus"), PathBuf::from)
}

fn learn_command(a: &Args) -> Result<String, CliError> {
    self_test(a)?;
    let dir = mind_dir(a);
    let mind = std::sync::Mutex::new(mindstore::load(&dir)?);
    let s = learn::Settings {
        memory: memory(a)?,
        limit: number(a, "limit")?.map(|mb| mb << 20),
        save_every: 2 << 30,
        exclude: match a.flag("exclude") {
            Some(f) => learn::read_exclude(std::path::Path::new(f)).map_err(CliError::Tool)?,
            None => std::collections::BTreeSet::new(),
        },
    };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let progress = |line: String| eprint!("\r{line}   ");
    let out =
        learn::learn(&corpus(a), &dir, &mind, &s, &progress, &stop).map_err(CliError::Tool)?;
    eprintln!();
    Ok(out)
}

fn specchio_command(a: &Args) -> Result<String, CliError> {
    let port = match number(a, "port")? {
        None => specchio::PORT,
        Some(p) => u16::try_from(p).map_err(|_| CliError::Usage("--port is 1-65535".into()))?,
    };
    let open = a.flag("open") != Some("no");
    let s = specchio::Specchio::new(a.dir(), a.runs(), mind_dir(a), data_dir().join("corpus"))?;
    specchio::serve(&s, port, open).map_err(CliError::Tool)?;
    Ok(String::new())
}

/// `bench --write-held FILE`: the keys of the held-out works (validation and test) of the
/// corpus, one per line, written to FILE; nothing is trained or measured.
fn write_held(a: &Args, file: &str) -> Result<String, CliError> {
    a.only(&["corpus", "write-held"], 0)
        .map_err(|_| CliError::Usage("--write-held goes only with --corpus".into()))?;
    let corpus = corpus(a);
    bench::ready(&corpus).map_err(CliError::Tool)?;
    let all =
        bench::works(&corpus).map_err(|e| CliError::Store(StoreError::Io(corpus.clone(), e)))?;
    let ids = bench::held_ids(&all);
    let count = |s: &str| all.iter().filter(|w| bench::split(w.bucket) == s).count();
    let mut text = String::new();
    for id in &ids {
        text.push_str(id);
        text.push('\n');
    }
    let path = PathBuf::from(file);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| CliError::Store(StoreError::Io(parent.to_path_buf(), e)))?;
    }
    std::fs::write(&path, text).map_err(|e| CliError::Store(StoreError::Io(path.clone(), e)))?;
    Ok(format!(
        "held-out list: {} ids ({} validation and {} test works of {}) written to {}\n",
        ids.len(),
        count("validation"),
        count("test"),
        corpus.display(),
        path.display()
    ))
}

fn bench_command(a: &Args) -> Result<String, CliError> {
    if let Some(file) = a.flag("write-held") {
        return write_held(a, file);
    }
    let from = a.flag("mind").map(PathBuf::from);
    if let Some(m) = &from {
        if let Some(f) = ["limit", "sleep-every", "save", "census"]
            .into_iter()
            .find(|f| a.flag(f).is_some())
        {
            return Err(CliError::Usage(format!(
                "--{f} does not go with --mind (bench neither trains nor saves a loaded mind)"
            )));
        }
        if !mindstore::exists(m) {
            return Err(CliError::Usage(format!(
                "no mind in {}: run `learn --mind {}` first",
                m.display(),
                m.display()
            )));
        }
    }
    self_test(a)?;
    let corpus = corpus(a);
    bench::ready(&corpus).map_err(CliError::Tool)?;
    let unseal = match a.flag("unseal") {
        None => false,
        Some("yes") => true,
        Some(_) => return Err(CliError::Usage("--unseal is yes".into())),
    };
    let settings = bench_settings(a, from, unseal)?;
    bench::run(&corpus, &settings).map_err(|e| CliError::Store(StoreError::Io(corpus.clone(), e)))
}

/// The settings of a bench from its flags (the command line and Specchio alike).
fn bench_settings(
    a: &Args,
    from: Option<PathBuf>,
    unseal: bool,
) -> Result<bench::Settings, CliError> {
    Ok(bench::Settings {
        unseal,
        sleep_every: number(a, "sleep-every")?.map(|k| k * 1000),
        limit: number(a, "limit")?.map(|mb| mb << 20),
        near: number(a, "near")?.map_or(0, |d| d.min(64) as u32),
        memory: match number(a, "memory-mb")? {
            Some(mb) => mb.max(1) << 20,
            None => number(a, "memory")?.map_or(bench::BENCH_MEMORY_DEFAULT, |gb| gb.max(1) << 30),
        },
        held: number(a, "held")?.map_or(bench::HELD_DEFAULT, |mb| mb.max(1) << 20),
        mind: from,
        save: a.flag("save").map(PathBuf::from),
        census: yes_no(a, "census", false)?,
        mixer: match a.flag("mixer") {
            None => bench::MIXER_DEFAULT,
            Some("on") => true,
            Some("off") => false,
            Some(_) => return Err(CliError::Usage("--mixer is on or off".into())),
        },
        words: match a.flag("words") {
            None | Some("no") => None,
            Some("yes") => Some(0),
            Some("control") => Some(8),
            Some(_) => return Err(CliError::Usage("--words is yes, no or control".into())),
        },
        concepts: match a.flag("concepts") {
            Some("no") => None,
            None | Some("yes") => Some(bench::Concepts::On),
            Some("exact") => Some(bench::Concepts::Exact),
            Some("control") => Some(bench::Concepts::Control),
            Some(_) => {
                return Err(CliError::Usage(
                    "--concepts is yes, exact, no or control".into(),
                ))
            }
        },
        concept_words: number(a, "concept-words")?.map_or(bench::CONCEPT_WORDS, |k| k as usize),
        concept_bytes: number(a, "concept-mb")?.map_or(bench::CONCEPT_BYTES, |mb| mb << 20),
        concept_reorganize: yes_no(a, "concept-reorganize", false)?,
        groups: yes_no(a, "groups", true)?,
        per_work: a.flag("per-work").map(PathBuf::from),
        tune: number(a, "tune-mixer")?.map_or(0, |kb| kb << 10),
        logos: match a.flag("logos") {
            None if a.flag("levels") != Some("1") => bench::Logos::Yes,
            None | Some("no") => bench::Logos::No,
            Some("yes") => bench::Logos::Yes,
            Some("control") => bench::Logos::Control,
            Some("ordinary") => bench::Logos::Ordinary,
            Some(_) => {
                return Err(CliError::Usage(
                    "--logos is yes, no, control or ordinary".into(),
                ))
            }
        },
        logos_bytes: number(a, "logos-mb")?.map_or(bench::LOGOS_BYTES, |mb| mb << 20),
        logos_mutate: yes_no(a, "logos-mutate", false)?,
        logos_sleep: yes_no(a, "logos-sleep", false)?,
        concept_logos: yes_no(a, "concept-logos", false)?,
        consolidate: yes_no(a, "consolidate", false)?,
        logos_until: number(a, "logos-until")?.map(|mb| mb << 20),
        logos_warm: yes_no(a, "logos-warm", false)?,
        logos_weights: yes_no(a, "logos-weights", false)?,
        exchange: match a.flag("exchange") {
            None | Some("no") => None,
            Some("yes") => Some(monade_core::exchange::Control::Off),
            Some("control") => Some(monade_core::exchange::Control::Random),
            Some("shuffled") => Some(monade_core::exchange::Control::Shuffled),
            Some(_) => {
                return Err(CliError::Usage(
                    "--exchange is yes, no, control or shuffled".into(),
                ))
            }
        },
        levels: match a.flag("levels") {
            Some("1") => monade_core::mixer::Levels::One,
            Some("2") => monade_core::mixer::Levels::Two,
            None | Some("3") => monade_core::mixer::Levels::Three,
            Some(_) => return Err(CliError::Usage("--levels is 1, 2 or 3".into())),
        },
        skip_redundant: match a.flag("redundant") {
            None | Some("keep") => false,
            Some("skip") => true,
            Some(_) => return Err(CliError::Usage("--redundant is keep or skip".into())),
        },
    })
}

/// The settings of a bench of Specchio: the same flags and defaults as the command line,
/// written on one line (`--tune-mixer 16 --exchange yes`), then sleep, near and limit of the
/// form on top.
pub(crate) fn specchio_bench_settings(
    flags: &str,
    sleep_every: Option<u64>,
    near: u32,
    limit: Option<u64>,
) -> Result<bench::Settings, String> {
    let words: Vec<String> = flags.split_whitespace().map(str::to_string).collect();
    let a = Args::parse(&words).map_err(|e| e.to_string())?;
    if let Some((f, _)) = a
        .flags
        .iter()
        .find(|(f, _)| ["mind", "save", "unseal", "corpus"].contains(&f.as_str()))
    {
        return Err(format!("--{f} is not for a bench of Specchio"));
    }
    let mut s = bench_settings(&a, None, false).map_err(|e| e.to_string())?;
    if sleep_every.is_some() {
        s.sleep_every = sleep_every;
    }
    if near > 0 {
        s.near = near;
    }
    if limit.is_some() {
        s.limit = limit;
    }
    Ok(s)
}

fn yes_no(a: &Args, name: &str, default: bool) -> Result<bool, CliError> {
    match a.flag(name) {
        None => Ok(default),
        Some("yes") => Ok(true),
        Some("no") => Ok(false),
        Some(_) => Err(CliError::Usage(format!("--{name} is yes or no"))),
    }
}

/// `compare A B`: the paired comparison of two benches on the same works (`--per-work`).
fn compare_command(a: &Args) -> Result<String, CliError> {
    let read = |p: &str| -> Result<Vec<stats::Work>, CliError> {
        let path = PathBuf::from(p);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| CliError::Store(StoreError::Io(path.clone(), e)))?;
        stats::read_per_work(&text).map_err(|e| CliError::Usage(format!("{p}: {e}")))
    };
    let (x, y) = (read(&a.positional[0])?, read(&a.positional[1])?);
    stats::compare(&x, &y).map_err(CliError::Usage)
}

fn words_command(a: &Args) -> Result<String, CliError> {
    use monade_core::signature::{Keep, Settings};
    let d = Settings::default();
    let keep = match a.flag("keep") {
        None => d.keep,
        Some(k) => Keep::parse(k)
            .ok_or_else(|| CliError::Usage("--keep is all, nospace or words".into()))?,
    };
    let window = match number(a, "window")? {
        None => d.window,
        Some(w) => u8::try_from(w).unwrap_or(0),
    };
    let sig = Settings {
        window,
        positions: yes_no(a, "positions", d.positions)?,
        keep,
        top: number(a, "top")?.map_or(d.top, |k| usize::try_from(k).unwrap_or(0)),
        center: yes_no(a, "center", d.center)?,
        halve_after: d.halve_after,
    };
    sig.check().map_err(|e| CliError::Usage(e.to_string()))?;
    let settings = words::Settings {
        sig,
        limit: number(a, "limit")?.map(|mb| mb << 20),
        out: a.flag("out").map(PathBuf::from),
        near: a
            .flag("near")
            .map(|n| {
                n.split([' ', ','])
                    .filter(|w| !w.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        gold: a.flag("gold").map(PathBuf::from),
        vsa: yes_no(a, "vsa", false)?,
        predict: yes_no(a, "predict", false)?,
        concepts: yes_no(a, "concepts", false)?,
        groups: yes_no(a, "groups", false)?,
    };
    words::run(&corpus(a), &settings).map_err(CliError::Tool)
}

/// The command that runs the Python tools: `uv run --project tools monade-tools ARGS`.
pub(crate) fn uv(args: &[String]) -> std::process::Command {
    let mut c = std::process::Command::new("uv");
    c.args(["run", "--quiet", "--project"])
        .arg(tools_dir())
        .arg("monade-tools")
        .args(args)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1");
    c
}

/// The folder of the Python tools: found from the current folder or from where the
/// program lives (target\release\monade-run.exe is two levels below the repository).
pub(crate) fn tools_dir() -> PathBuf {
    let mut places: Vec<PathBuf> = Vec::new();
    if let Ok(d) = std::env::current_dir() {
        places.push(d);
    }
    if let Ok(e) = std::env::current_exe() {
        places.extend(e.ancestors().skip(1).map(std::path::Path::to_path_buf));
    }
    places
        .into_iter()
        .map(|d| d.join("tools"))
        .find(|t| t.join("pyproject.toml").is_file())
        .unwrap_or_else(|| PathBuf::from("tools"))
}

fn uv_missing(e: &std::io::Error) -> CliError {
    CliError::Tool(format!(
        "cannot start uv ({e}).\nInstall it: powershell -ExecutionPolicy ByPass -c \"irm https://astral.sh/uv/install.ps1 | iex\"\nthen open a new terminal in the repository folder."
    ))
}

/// Runs the Python tools with the terminal attached: their output appears as they work.
fn tools_command(args: &[String]) -> Result<String, CliError> {
    let status = uv(args).status().map_err(|e| uv_missing(&e))?;
    if status.success() {
        Ok(String::new())
    } else {
        Err(CliError::Tool(format!("the tools ended with {status}")))
    }
}

/// The current time (UTC), `YYYY-MM-DDTHH:MM:SSZ`.
pub(crate) fn now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    let t = secs % 86_400;
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        t / 3600,
        (t / 60) % 60,
        t % 60
    )
}

/// Year, month, day of a count of days since 1970-01-01 (H. Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str], dir: &std::path::Path) -> Vec<String> {
        let mut v: Vec<String> = s.iter().map(|x| x.to_string()).collect();
        v.push("--dir".into());
        v.push(dir.display().to_string());
        v
    }

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("monade-run-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_017), (2000, 3, 1));
        assert_eq!(civil_from_days(20_775), (2026, 11, 18));
        assert!(monade_core::record::is_date(&now()[..10]));
        assert_eq!(now().len(), 20);
    }

    #[test]
    fn show_on_a_new_mind() {
        let d = temp("show");
        let out = run(&args(&["show"], &d), "2026-11-18").unwrap();
        assert!(out.contains("POINT 0  empty"));
        assert!(out.contains("space.seed = 0x4d4f4e4144450001"));
        assert!(!d.exists(), "show never writes");
    }

    #[test]
    fn append_and_set_then_show() {
        let d = temp("write");
        let day = "2026-11-18";
        run(
            &args(
                &[
                    "append-foundation",
                    "--name",
                    "n",
                    "--text",
                    "t",
                    "--motive",
                    "m",
                ],
                &d,
            ),
            day,
        )
        .unwrap();
        run(
            &args(&["set-spec", "vigilance", "0.625", "--motive", "m"], &d),
            day,
        )
        .unwrap();
        let out = run(&args(&["show"], &d), day).unwrap();
        assert!(out.contains("[1] n · v1 · active"));
        assert!(out.contains("vigilance = 0.625"));
        let locked = run(
            &args(&["set-spec", "space.seed", "1", "--motive", "m"], &d),
            day,
        );
        assert!(locked.is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn hand_edits_are_refused() {
        let d = temp("edit");
        let day = "2026-11-18";
        run(&args(&["set-spec", "a", "1", "--motive", "m"], &d), day).unwrap();
        let p = d.join(store::SPECS_FILE);
        let text = std::fs::read_to_string(&p).unwrap();
        std::fs::write(&p, format!("{text}# a note added by hand\n")).unwrap();
        assert!(run(&args(&["show"], &d), day).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn check_saves_a_run() {
        let d = temp("check");
        let r = temp("check-runs");
        let mut a = args(&["check", "--runs"], &d);
        a.insert(2, r.display().to_string());
        let out = run(&a, "2026-11-18T18:10:05Z").unwrap();
        assert!(out.contains("18 of 18 passed"), "{out}");
        assert!(out.contains("word.xor.laws"));
        assert!(r.join("20261118-181005").join("results.jsonl").is_file());
        let _ = std::fs::remove_dir_all(&r);
    }

    #[test]
    fn read_predict_sleep_stats() {
        let d = temp("mind-found");
        let m = temp("mind");
        let f = temp("mind-text.txt");
        std::fs::write(&f, "il gatto e il cane e il gatto e il cane e il gatto ").unwrap();
        let mind = m.display().to_string();
        let day = "2026-11-21";
        let with = |v: &[&str]| {
            let mut x = args(v, &d);
            x.push("--mind".into());
            x.push(mind.clone());
            x
        };
        let out = run(&with(&["read", &f.display().to_string()]), day).unwrap();
        assert!(out.contains("bits per character"), "{out}");
        let out = run(&with(&["predict", "il gatto e il ", "--length", "4"]), day).unwrap();
        assert!(
            out.contains("\"cane\"") && out.contains("copy indicator"),
            "{out}"
        );
        let out = run(&with(&["sleep"]), day).unwrap();
        assert!(out.contains("deleted"));
        let out = run(&with(&["stats"]), day).unwrap();
        assert!(out.contains("sleeps    1"), "{out}");
        let _ = std::fs::remove_dir_all(&m);
        let _ = std::fs::remove_file(&f);
    }

    #[test]
    fn bench_write_held_and_mind_flags() {
        let d = temp("held-found");
        let corpus = temp("held-corpus");
        std::fs::create_dir_all(corpus.join("en")).unwrap();
        for i in 0..40 {
            std::fs::write(
                corpus.join("en").join(format!("en-Q{i}.txt")),
                format!("work {i}"),
            )
            .unwrap();
        }
        let file = temp("held-list").join("held.txt");
        let c = corpus.display().to_string();
        let f = file.display().to_string();
        let day = "2026-11-23";
        let out = run(
            &args(&["bench", "--corpus", &c, "--write-held", &f], &d),
            day,
        )
        .unwrap();
        assert!(out.starts_with("held-out list: "), "{out}");
        let all = bench::works(&corpus).unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        let listed: Vec<&str> = text.lines().collect();
        assert_eq!(listed, bench::held_ids(&all));
        assert!(listed.iter().all(|k| k.starts_with('Q')));
        // --write-held goes only with --corpus; --mind refuses training flags and a missing mind.
        let bad = |v: &[&str]| run(&args(v, &d), day).is_err();
        assert!(bad(&["bench", "--write-held", &f, "--held", "2"]));
        let none = temp("held-no-mind").display().to_string();
        assert!(bad(&["bench", "--corpus", &c, "--mind", &none]));
        assert!(bad(&[
            "bench", "--corpus", &c, "--mind", &none, "--limit", "1"
        ]));
        assert!(bad(&[
            "learn",
            "--corpus",
            &c,
            "--mind",
            &none,
            "--exclude",
            &none
        ]));
        let _ = std::fs::remove_dir_all(&corpus);
        let _ = std::fs::remove_dir_all(file.parent().unwrap());
    }

    #[test]
    fn usage_errors_are_values() {
        let d = temp("usage");
        assert!(run(&args(&["nope"], &d), "2026-11-18").is_err());
        assert!(run(&args(&["show", "--x", "1"], &d), "2026-11-18").is_err());
        assert!(run(&args(&["set-spec", "only-key"], &d), "2026-11-18").is_err());
        assert!(run(&args(&["append-foundation"], &d), "2026-11-18").is_err());
    }
}
