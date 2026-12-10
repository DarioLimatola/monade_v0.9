//! Specchio, the interface of the Monade: one page served **on this computer only**
//! (127.0.0.1). It reads, predicts, sleeps, shows the mind, learns from the corpus,
//! runs the crawler, the checks and the bench.
//!
//! Every answer is built by [`Specchio::handle`], so it can be tested without a server;
//! [`serve`] only moves bytes. Commands are accepted only as POST with the header
//! `X-Monade: 1`, which a page of another site cannot send here (the browser blocks
//! it), and only when the `Host` is this computer (no DNS rebinding). Long work runs
//! as one background job at a time, shown at the bottom of the page.

use crate::{bench, learn, mindstore};
use monade_core::mind::Mind;
use std::io::{BufRead as _, Read as _};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Default port.
pub const PORT: u16 = 8088;
/// Largest body accepted (a pasted text): 16 MB.
const MAX_BODY: u64 = 16 << 20;

/// One answer: status, type, body.
#[derive(Debug, PartialEq, Eq)]
pub struct Reply {
    /// HTTP status code.
    pub status: u16,
    /// Content type.
    pub content_type: &'static str,
    /// The body.
    pub body: String,
}

fn text(status: u16, body: String) -> Reply {
    Reply {
        status,
        content_type: "text/plain; charset=utf-8",
        body,
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The background job: one at a time.
#[derive(Default)]
struct Job {
    name: String,
    text: String,
    running: bool,
}

/// Whether the `Host` header names this computer on `port` (against DNS rebinding).
pub fn host_ok(host: Option<&str>, port: u16) -> bool {
    host.is_some_and(|h| h == format!("127.0.0.1:{port}") || h == format!("localhost:{port}"))
}

/// A path pasted from Windows: spaces and quotes ("Copy as path") removed.
pub fn clean_path(s: &str) -> PathBuf {
    let t = s.trim();
    let t = t
        .strip_prefix('"')
        .and_then(|x| x.strip_suffix('"'))
        .or_else(|| t.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')))
        .unwrap_or(t);
    PathBuf::from(t.trim())
}

/// The state of the interface: the mind in memory, the job, and where things are.
pub struct Specchio {
    /// Folder of point 0 and the specifications.
    pub dir: PathBuf,
    /// Folder of the runs of `check`.
    pub runs: PathBuf,
    /// Folder of the mind.
    pub mind_dir: PathBuf,
    /// The corpus (made by `tools library export`).
    pub corpus: PathBuf,
    mind: Arc<Mutex<Mind>>,
    job: Arc<Mutex<Job>>,
    stop: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
}

impl Specchio {
    /// Loads the mind (a new one if none is saved).
    pub fn new(
        dir: PathBuf,
        runs: PathBuf,
        mind_dir: PathBuf,
        corpus: PathBuf,
    ) -> Result<Specchio, mindstore::MindStoreError> {
        let mind = mindstore::load(&mind_dir)?;
        Ok(Specchio {
            dir,
            runs,
            mind_dir,
            corpus,
            mind: Arc::new(Mutex::new(mind)),
            job: Arc::new(Mutex::new(Job::default())),
            stop: Arc::new(AtomicBool::new(false)),
            child: Arc::new(Mutex::new(None)),
        })
    }

    fn save(&self) -> String {
        match mindstore::save(&self.mind_dir, &lock(&self.mind)) {
            Ok(()) => format!("mind saved in {}", self.mind_dir.display()),
            Err(e) => format!("NOT SAVED: {e}"),
        }
    }

    fn cli(&self, args: &[&str]) -> String {
        let mut v: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        v.extend(["--dir".into(), self.dir.display().to_string()]);
        if args.first() == Some(&"check") {
            v.extend(["--runs".into(), self.runs.display().to_string()]);
        }
        match crate::run(&v, &crate::now()) {
            Ok(s) => s,
            Err(e) => e.to_string(),
        }
    }

    fn stats(&self) -> String {
        let m = lock(&self.mind);
        let (st, life, mem) = (m.stats(), m.life(), m.memory_bytes());
        format!(
            "units     {}\ncontexts  {}\nlinks     {}  (score 1: {} · 2-3: {} · 4-15: {} · 16-63: {} · 64-253: {} · 254: {})\nscars     {}\nsleeps    {}\nread      {} characters · {}.{:03} bits per character\nmemory    about {} MB\nfolder    {}\n",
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
            life.milli_bpc() % 1000,
            mem >> 20,
            self.mind_dir.display()
        )
    }

    fn read(&self, t: &str) -> String {
        let r = lock(&self.mind).read(t);
        format!(
            "{} characters · {} units ({} new) · {}.{:03} bits per character · first choice right {}‰\n{}\n",
            r.chars,
            r.units,
            r.novel,
            r.milli_bpc() / 1000,
            r.milli_bpc() % 1000,
            (r.hits * 1000).checked_div(r.units).unwrap_or(0),
            self.save()
        )
    }

    /// Body: first line the length of the continuation, then the prompt.
    fn predict(&self, body: &str) -> String {
        let (first, prompt) = body.split_once('\n').unwrap_or(("24", body));
        let n = first.trim().parse::<usize>().unwrap_or(24).min(400);
        crate::talk::prediction(&lock(&self.mind), prompt, n)
    }

    fn job_text(&self) -> String {
        let j = lock(&self.job);
        if j.name.is_empty() {
            "no job yet".into()
        } else {
            format!(
                "{} · {}\n{}",
                j.name,
                if j.running { "running" } else { "done" },
                j.text
            )
        }
    }

    /// Starts `work` in the background as job `name`, unless a job is running.
    fn spawn(
        &self,
        name: &str,
        work: impl FnOnce(Arc<Mutex<Job>>) -> String + Send + 'static,
    ) -> String {
        {
            let mut j = lock(&self.job);
            if j.running {
                return format!("busy: {} is running; wait or press Stop", j.name);
            }
            *j = Job {
                name: name.into(),
                text: "started".into(),
                running: true,
            };
        }
        self.stop.store(false, Ordering::Relaxed);
        let job = Arc::clone(&self.job);
        std::thread::spawn(move || {
            let out = work(Arc::clone(&job));
            let mut j = lock(&job);
            j.text = out;
            j.running = false;
        });
        format!("{name} started")
    }

    fn job_readfile(&self, body: &str) -> String {
        let path = clean_path(body);
        if !path.is_file() {
            let shown = std::fs::canonicalize(&path).unwrap_or(path.clone());
            return format!(
                "no file at {} (paste the full path, e.g. D:\\monade-data\\corpus\\it\\it-Q1.txt)",
                shown.display()
            );
        }
        let mind = Arc::clone(&self.mind);
        let dir = self.mind_dir.clone();
        self.spawn("read file", move |_| {
            // .txt.zst works of the corpus are decompressed (before: read as bytes, 16 bpc of noise).
            let text = match bench::read_text(&path) {
                Ok(t) => t,
                Err(e) => return format!("cannot read {}: {e}", path.display()),
            };
            // By pieces of about 1 MB cut at a line end, so that the other rooms are not kept waiting.
            let mut r = monade_core::mind::Reading::default();
            let mut rest: &str = &text;
            while !rest.is_empty() {
                let mut cut = rest.len().min(1 << 20);
                while !rest.is_char_boundary(cut) {
                    cut -= 1;
                }
                if cut < rest.len() {
                    cut = rest[..cut].rfind('\n').map_or(cut, |i| i + 1);
                }
                let x = lock(&mind).read(&rest[..cut]);
                r.chars += x.chars;
                r.units += x.units;
                r.novel += x.novel;
                r.cost_q16 += x.cost_q16;
                rest = &rest[cut..];
            }
            let saved = mindstore::save(&dir, &lock(&mind))
                .map_or_else(|e| format!("NOT SAVED: {e}"), |()| "saved".into());
            format!(
                "{}: {} characters · {} units ({} new) · {}.{:03} bits per character · mind {saved}",
                path.display(),
                r.chars,
                r.units,
                r.novel,
                r.milli_bpc() / 1000,
                r.milli_bpc() % 1000
            )
        })
    }

    fn job_learn(&self, body: &str) -> String {
        let gb = body.trim().parse::<u64>().unwrap_or(6).clamp(1, 12);
        let (mind, dir, corpus, stop) = (
            Arc::clone(&self.mind),
            self.mind_dir.clone(),
            self.corpus.clone(),
            Arc::clone(&self.stop),
        );
        if let Err(e) = bench::ready(&corpus) {
            return e;
        }
        self.spawn("learn", move |job| {
            let s = learn::Settings {
                memory: gb << 30,
                limit: None,
                save_every: 2 << 30,
                exclude: std::collections::BTreeSet::new(),
            };
            let progress = |line: String| lock(&job).text = line;
            learn::learn(&corpus, &dir, &mind, &s, &progress, &stop).unwrap_or_else(|e| e)
        })
    }

    fn job_bench(&self, body: &str) -> String {
        let mut lines = body.lines();
        let corpus = lines
            .next()
            .map(clean_path)
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| self.corpus.clone());
        let num = |x: Option<&str>| {
            x.and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&v| v > 0)
        };
        let sleep_every = num(lines.next()).map(|k| k * 1000);
        let near = num(lines.next()).map_or(0, |d| d.min(64) as u32);
        let limit = num(lines.next()).map(|mb| mb << 20);
        let flags = lines.next().unwrap_or("");
        if let Err(e) = bench::ready(&corpus) {
            return e;
        }
        // The same settings as `monade-run bench` (0.9.13 onward: three levels, concepts,
        // Logos), with the flags written in the form.
        let s = match crate::specchio_bench_settings(flags, sleep_every, near, limit) {
            Ok(s) => s,
            Err(e) => return format!("bench flags: {e}"),
        };
        self.spawn("bench", move |_| match bench::run(&corpus, &s) {
            Ok(out) => out,
            Err(e) => format!("bench failed: {e}"),
        })
    }

    /// Runs the Python tools (needs uv), showing their output as it comes.
    fn job_tools(&self, name: &str, args: &[&str]) -> String {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let child_slot = Arc::clone(&self.child);
        self.spawn(name, move |job| {
            let mut child = match crate::uv(&args)
                .env("PYTHONUNBUFFERED", "1")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(e) => {
                    return format!(
                        "cannot start uv ({e}). Install it in PowerShell:\npowershell -ExecutionPolicy ByPass -c \"irm https://astral.sh/uv/install.ps1 | iex\"\nthen restart Specchio. Tools folder: {}",
                        crate::tools_dir().display()
                    )
                }
            };
            let out = child.stdout.take();
            let mut err = child.stderr.take();
            *lock(&child_slot) = Some(child);
            let mut all = String::new();
            if let Some(out) = out {
                for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                    all.push_str(&line);
                    all.push('\n');
                    let tail: Vec<&str> = all.lines().rev().take(40).collect();
                    lock(&job).text = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
                }
            }
            let mut e = String::new();
            if let Some(err) = err.as_mut() {
                let _ = err.read_to_string(&mut e);
            }
            let status = lock(&child_slot).take().and_then(|mut c| c.wait().ok());
            let tail: Vec<&str> = all.lines().rev().take(60).collect();
            format!(
                "{}\n{e}{}",
                tail.into_iter().rev().collect::<Vec<_>>().join("\n"),
                status.map_or("stopped".into(), |s| format!("ended: {s}"))
            )
        })
    }

    fn stop_job(&self) -> String {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(c) = lock(&self.child).as_mut() {
            let _ = c.kill();
        }
        "stop asked: the job ends after the current work (learning saves first)".into()
    }

    /// The answer to one request. `allowed` is true for a POST marked `X-Monade: 1`
    /// from this computer.
    pub fn handle(&self, path: &str, body: &str, allowed: bool) -> Reply {
        let ok = |b: String| text(200, b);
        match path {
            "/" => Reply {
                status: 200,
                content_type: "text/html; charset=utf-8",
                body: PAGE.replace("{VERSION}", env!("CARGO_PKG_VERSION")),
            },
            "/api/stats" => ok(self.stats()),
            "/api/show" => ok(self.cli(&["show"])),
            "/api/job" => ok(self.job_text()),
            "/api/library" => ok(format!(
                "{}\nThe steps: (1) Build corpus: every work of the downloaded Wikisource dumps (it, de, en), cleaned and deduplicated; (2) PMC: scientific articles (commercial use allowed), 500 MB per run; (3) Learn: the mind reads the training works. Crawl adds authors and links to the library.",
                learn::status(&self.corpus, &self.mind_dir)
            )),
            p if p.starts_with("/api/") && !allowed => {
                text(403, "commands need a POST from Specchio itself\n".into())
            }
            "/api/read" => ok(self.read(body)),
            "/api/predict" => ok(self.predict(body)),
            "/api/sleep" => {
                let s = lock(&self.mind).sleep();
                ok(format!(
                    "{} links before · {} deleted (scarred) · {} contexts removed\n{}\n",
                    s.links_before,
                    s.deleted,
                    s.contexts_removed,
                    self.save()
                ))
            }
            "/api/check" => ok(self.cli(&["check"])),
            "/api/stop" => ok(self.stop_job()),
            "/api/job/readfile" => ok(self.job_readfile(body)),
            "/api/job/learn" => ok(self.job_learn(body)),
            "/api/job/bench" => ok(self.job_bench(body)),
            "/api/job/crawl" => ok(self.job_tools("crawl", &["crawl", "run"])),
            "/api/job/crawlstatus" => ok(self.job_tools("library status", &["crawl", "status"])),
            "/api/job/corpusbuild" => ok(self.job_tools(
                "build corpus",
                &["corpus", "build", "--lang", "all"],
            )),
            "/api/job/corpusstatus" => ok(self.job_tools("corpus status", &["corpus", "status"])),
            "/api/job/pmc" => ok(self.job_tools("PMC", &["pmc", "get", "--max-mb", "500"])),
            _ => text(404, "not found\n".into()),
        }
    }
}

/// Serves Specchio on 127.0.0.1 until the window is closed.
pub fn serve(s: &Specchio, port: u16, open: bool) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let server = tiny_http::Server::http(&addr).map_err(|e| {
        format!("cannot listen on {addr}: {e} (another program on this port? try --port 8089)")
    })?;
    let url = format!("http://{addr}/");
    println!("Specchio: {url}  (only on this computer; close this window or Ctrl+C to stop)");
    if open {
        open_browser(&url);
    }
    for mut request in server.incoming_requests() {
        let path = request.url().split('?').next().unwrap_or("/").to_string();
        let post = *request.method() == tiny_http::Method::Post;
        let header = |name: &'static str| {
            request
                .headers()
                .iter()
                .find(|h| h.field.equiv(name))
                .map(|h| h.value.as_str().to_string())
        };
        let marked = header("X-Monade").as_deref() == Some("1");
        let local = host_ok(header("Host").as_deref(), port);
        let r = if !local {
            text(403, "Specchio answers only to this computer\n".into())
        } else {
            let mut bytes = Vec::new();
            let _ = request.as_reader().take(MAX_BODY).read_to_end(&mut bytes);
            s.handle(&path, &String::from_utf8_lossy(&bytes), post && marked)
        };
        let header = tiny_http::Header::from_bytes(&b"Content-Type"[..], r.content_type.as_bytes())
            .map_err(|()| "bad header".to_string())?;
        let response = tiny_http::Response::from_string(r.body)
            .with_status_code(r.status)
            .with_header(header);
        if let Err(e) = request.respond(response) {
            eprintln!("specchio: {e}");
        }
    }
    Ok(())
}

/// Asks the system to open `url` in the default browser; failures are only reported.
fn open_browser(url: &str) {
    let result = if cfg!(target_os = "windows") {
        Command::new("cmd").args(["/C", "start", "", url]).status()
    } else if cfg!(target_os = "macos") {
        Command::new("open").arg(url).status()
    } else {
        Command::new("xdg-open").arg(url).status()
    };
    if let Err(e) = result {
        eprintln!("open the browser at {url} ({e})");
    }
}

/// The page: rooms of panels; every button posts to `/api/...`; the job bar at the bottom.
const PAGE: &str = r##"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Specchio · Monade</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--fg:#e6e6e6;--mute:#8a8f98;--line:#262a33;--acc:#5fb3a1}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,Segoe UI,sans-serif;padding-bottom:170px}
header{padding:14px 24px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline}
header h1{font-size:16px;letter-spacing:.08em;margin:0}
header span{color:var(--mute);font-size:13px}
nav{display:flex;gap:4px;padding:10px 24px;border-bottom:1px solid var(--line);flex-wrap:wrap}
nav button{background:none;border:0;color:var(--mute);padding:6px 12px;cursor:pointer;font:inherit;border-radius:6px}
nav button.on{color:var(--fg);background:var(--panel)}
main{max-width:1000px;padding:20px 24px}
section{display:none}section.on{display:block}
p.what{color:var(--mute);margin:0 0 12px}
textarea,input{width:100%;background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:10px;font:14px/1.4 Consolas,monospace}
textarea{min-height:140px}
.row{display:flex;gap:8px;margin:10px 0;align-items:center}
.row input{flex:1}.row input.small{flex:0 0 120px}
label{color:var(--mute);font-size:13px}
button.go{background:var(--acc);color:#0b0d10;border:0;border-radius:6px;padding:8px 16px;font:inherit;font-weight:600;cursor:pointer;white-space:nowrap}
button.go:disabled{opacity:.5;cursor:wait}
button.alt{background:var(--panel);color:var(--fg);border:1px solid var(--line)}
pre{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px;white-space:pre-wrap;min-height:48px;font:13px/1.45 Consolas,monospace}
#jobbar{position:fixed;left:0;right:0;bottom:0;background:#12151b;border-top:1px solid var(--line);padding:8px 24px}
#jobbar pre{margin:6px 0 0;max-height:110px;overflow:auto;min-height:0}
</style></head><body>
<header><h1>SPECCHIO · MONADE v{VERSION}</h1><span>only on this computer</span></header>
<nav id="nav"></nav>
<main>
<section id="mind"><p class="what">What is in the mind.</p>
<div class="row"><button class="go" onclick="get('stats','o-mind')">Refresh</button>
<button class="go alt" onclick="post('sleep','','o-mind')">Sleep</button></div><pre id="o-mind"></pre></section>

<section id="library"><p class="what">Where the mind gets its texts. Build corpus reads the downloaded Wikisource dumps (it, de, en) once: every work, cleaned, without duplicates (long: tens of minutes for English). PMC adds scientific articles (commercial use allowed), 500 MB per run, resumable. Learn makes the mind read the training works (never validation or the sealed test; resumable, saved as it goes).</p>
<div class="row"><button class="go alt" onclick="get('library','o-lib')">Status</button>
<button class="go alt" onclick="job('corpusstatus','')">Corpus contents</button>
<button class="go" onclick="job('corpusbuild','')">1 · Build corpus</button>
<button class="go" onclick="job('pmc','')">2 · PMC</button>
<label>table GB (new mind)</label><input class="small" id="mem" value="6">
<button class="go" onclick="job('learn',v('mem'))">3 · Learn</button></div>
<div class="row"><button class="go alt" onclick="job('crawl','')">Crawl (authors and links)</button>
<button class="go alt" onclick="job('crawlstatus','')">Library contents</button></div><pre id="o-lib"></pre></section>

<section id="read"><p class="what">The mind reads one text: it predicts every unit before seeing it, measures the surprise, learns, and is saved. For many texts use Library › Learn.</p>
<div class="row"><input id="file" placeholder="full path of a UTF-8 .txt file (quotes are fine), e.g. D:\monade-data\corpus\it\it-Q1.txt"><button class="go" onclick="job('readfile',v('file'))">Read file</button></div>
<textarea id="txt" placeholder="or paste a text here"></textarea>
<div class="row"><button class="go" onclick="post('read',v('txt'),'o-read')">Read text</button></div><pre id="o-read"></pre></section>

<section id="predict"><p class="what">The 8 best candidates for what follows, and the continuation by first choices. The mind does not learn here.</p>
<div class="row"><input id="prompt" placeholder="Nel mezzo del "><label>units</label><input class="small" id="len" value="24"><button class="go" onclick="post('predict',v('len')+'\n'+v('prompt'),'o-predict')">Predict</button></div><pre id="o-predict"></pre></section>

<section id="bench"><p class="what">Bits per character on the validation works of the corpus against gzip, xz, zstd, PPMd and a plain PPM. A new mind is trained for the bench; the saved mind is not touched. The result appears in the job bar.</p>
<div class="row"><input id="corpus" placeholder="corpus folder (empty: the default)"></div>
<div class="row"><label>sleep every (thousand characters, empty: never)</label><input class="small" id="sleep">
<label>nearest context (bits, empty: off)</label><input class="small" id="near">
<label>training MB (empty: all)</label><input class="small" id="limit"></div>
<div class="row"><input id="bflags" value="--held 2 --tune-mixer 16" placeholder="other flags of monade-run bench, e.g. --held 2 --tune-mixer 16 --exchange yes">
<button class="go" onclick="job('bench',[v('corpus'),v('sleep'),v('near'),v('limit'),v('bflags')].join('\n'))">Start</button></div></section>

<section id="checks"><p class="what">The 18 checks: the foundations of 0.6.5, the formats of structure v8 and D34, the determinism of the mind. Each run is saved in runs\.</p>
<div class="row"><button class="go" onclick="post('check','','o-checks')">Run the checks</button></div><pre id="o-checks"></pre></section>

<section id="found"><p class="what">Point 0 and the specifications (read-only here; only the author writes them, with monade-run).</p>
<div class="row"><button class="go" onclick="get('show','o-found')">Show</button></div><pre id="o-found"></pre></section>
</main>
<div id="jobbar"><div class="row" style="margin:0"><label>job</label><button class="go alt" onclick="post('stop','','o-job')">Stop</button></div><pre id="o-job">no job yet</pre></div>
<script>
const rooms=[["mind","Mind"],["library","Library"],["read","Read"],["predict","Predict"],["bench","Bench"],["checks","Checks"],["found","Foundations"]];
const nav=document.getElementById('nav');
function show(id){rooms.forEach(([r])=>{document.getElementById(r).className=r===id?'on':'';});
[...nav.children].forEach(b=>b.className=b.dataset.r===id?'on':'');location.hash=id;}
rooms.forEach(([r,n])=>{const b=document.createElement('button');b.textContent=n;b.dataset.r=r;b.onclick=()=>show(r);nav.appendChild(b);});
function v(id){return document.getElementById(id).value;}
function busy(on){document.querySelectorAll('main button.go').forEach(b=>b.disabled=on);}
async function get(p,out){const r=await fetch('/api/'+p);document.getElementById(out).textContent=await r.text();}
async function post(p,body,out){const o=document.getElementById(out);o.textContent='…';busy(true);
try{const r=await fetch('/api/'+p,{method:'POST',headers:{'X-Monade':'1'},body});o.textContent=await r.text();}
catch(e){o.textContent='error: '+e;}finally{busy(false);}}
async function job(name,body){await post('job/'+name,body,'o-job');poll();}
let timer=null;function poll(){clearInterval(timer);timer=setInterval(async()=>{const r=await fetch('/api/job');const t=await r.text();
document.getElementById('o-job').textContent=t;if(!t.split('\n')[0].endsWith('running'))clearInterval(timer);},2000);}
show((location.hash||'#mind').slice(1)||'mind');get('stats','o-mind');get('job','o-job');poll();
</script></body></html>
"##;

#[cfg(test)]
mod tests {
    use super::*;

    fn specchio(name: &str) -> Specchio {
        let base =
            std::env::temp_dir().join(format!("monade-specchio-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        Specchio::new(
            base.join("foundations"),
            base.join("runs"),
            base.join("mind"),
            base.join("corpus"),
        )
        .unwrap()
    }

    fn wait(s: &Specchio) -> String {
        for _ in 0..500 {
            let t = s.handle("/api/job", "", false).body;
            if !t.lines().next().unwrap_or("").ends_with("running") {
                return t;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        panic!("job did not end");
    }

    #[test]
    fn page_and_read_predict_sleep() {
        let s = specchio("rps");
        let page = s.handle("/", "", false);
        assert_eq!(page.status, 200);
        assert!(page
            .body
            .contains(concat!("SPECCHIO · MONADE v", env!("CARGO_PKG_VERSION"))));
        let t = "il gatto e il cane e il gatto e il cane ";
        assert!(s
            .handle("/api/read", t, true)
            .body
            .contains("bits per character"));
        let p = s.handle("/api/predict", "5\nil ", true).body;
        assert!(
            p.contains("next unit") && p.contains("continuation of 5 units"),
            "{p}"
        );
        assert!(s.handle("/api/sleep", "", true).body.contains("deleted"));
        assert!(s
            .handle("/api/stats", "", false)
            .body
            .contains("sleeps    1"));
        assert!(mindstore::exists(&s.mind_dir));
        let _ = std::fs::remove_dir_all(s.mind_dir.parent().unwrap());
    }

    #[test]
    fn read_file_with_quotes_in_the_background() {
        let s = specchio("file");
        let f = s.mind_dir.parent().unwrap().join("a b.txt");
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(&f, "la selva oscura").unwrap();
        let r = s.handle(
            "/api/job/readfile",
            &format!("  \"{}\"\n", f.display()),
            true,
        );
        assert!(r.body.contains("started"), "{}", r.body);
        assert!(wait(&s).contains("15 characters"));
        assert!(s
            .handle("/api/job/readfile", "nowhere.txt", true)
            .body
            .contains("no file"));
        let _ = std::fs::remove_dir_all(s.mind_dir.parent().unwrap());
    }

    /// The bench of Specchio has the settings of the command line: its defaults, its flags.
    #[test]
    fn the_bench_of_specchio_is_the_bench_of_the_command_line() {
        let s = crate::specchio_bench_settings("", Some(1_000_000), 0, Some(18 << 20)).unwrap();
        assert_eq!(s.levels, monade_core::mixer::Levels::Three);
        assert_eq!(s.logos, bench::Logos::Yes);
        assert_eq!((s.sleep_every, s.limit), (Some(1_000_000), Some(18 << 20)));
        let s = crate::specchio_bench_settings("--tune-mixer 16 --exchange yes", None, 0, None)
            .unwrap();
        assert_eq!(s.tune, 16 << 10);
        assert!(s.exchange.is_some());
        assert!(crate::specchio_bench_settings("--exchange maybe", None, 0, None).is_err());
        assert!(crate::specchio_bench_settings("--mind x", None, 0, None).is_err());
    }

    #[test]
    fn guards() {
        let s = specchio("mark");
        assert_eq!(s.handle("/api/read", "x", false).status, 403);
        assert_eq!(s.handle("/api/check", "", false).status, 403);
        assert_eq!(s.handle("/nothing", "", true).status, 404);
        assert!(s
            .handle("/api/job/bench", "", true)
            .body
            .contains("no corpus"));
        assert!(s
            .handle("/api/job/learn", "", true)
            .body
            .contains("no corpus"));
        assert!(host_ok(Some("127.0.0.1:8088"), 8088));
        assert!(host_ok(Some("localhost:8088"), 8088));
        assert!(!host_ok(Some("evil.example:8088"), 8088));
        assert!(!host_ok(None, 8088));
        assert_eq!(
            clean_path(" 'C:\\a b\\c.txt' "),
            PathBuf::from("C:\\a b\\c.txt")
        );
    }
}
