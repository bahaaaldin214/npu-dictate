//! npu-dictate: a small dictation widget for the Snapdragon X Elite NPU.
//!
//! Run it (normally from a keyboard shortcut) to start listening; the widget
//! shows the transcript while you talk. Run it again to finish: the text is
//! copied to the clipboard and the widget hides. Escape cancels.
//!
//! Speech recognition is done by `npu-whisper --serve`, which keeps the model
//! loaded on the NPU. Audio comes from `pw-record`.
mod cleanup;

use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
use std::{
    cell::RefCell,
    collections::VecDeque,
    io::{BufRead, BufReader, Read, Write},
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    rc::Rc,
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::{Duration, Instant},
};

const RATE: usize = 16_000;
/// Do not ask for a live update before this much audio exists / has been added.
const FIRST_PARTIAL: usize = RATE / 2;
const PARTIAL_STEP: usize = RATE * 2 / 5;
/// Audio sent for a live update: the engine's one 30 s window, minus a margin.
const PARTIAL_WINDOW: usize = RATE * 28;
/// A guard against a recording left running; the badge counts down the last part.
const MAX_RECORDING: Duration = Duration::from_secs(30 * 60);
const WARN_BEFORE_LIMIT: Duration = Duration::from_secs(30);
const HIDE_AFTER: Duration = Duration::from_millis(1600);
const QUIT_AFTER_IDLE: Duration = Duration::from_secs(600);
const SHOWN_CHARS: usize = 120;
const TOGGLE_DEBOUNCE: Duration = Duration::from_millis(500);

/// What the engine process reports back.
#[derive(Debug, PartialEq)]
enum Event {
    Ready,
    Text { ms: u64, text: String },
    Failed(String),
    Gone,
}

/// Parses one stdout line of `npu-whisper --serve`; other lines (library chatter) give `None`.
fn parse_line(line: &str) -> Option<Event> {
    let line = line.trim_end();
    if line == "READY" {
        return Some(Event::Ready);
    }
    if let Some(rest) = line.strip_prefix("OK ") {
        let (ms, text) = rest.split_once(' ').unwrap_or((rest, ""));
        return Some(Event::Text { ms: ms.parse().ok()?, text: text.trim().to_string() });
    }
    line.strip_prefix("ERR ").map(|m| Event::Failed(m.to_string()))
}

/// 16-bit mono WAV file contents for `pcm`.
fn wav_bytes(pcm: &[i16]) -> Vec<u8> {
    let data = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&(RATE as u32).to_le_bytes());
    out.extend_from_slice(&(RATE as u32 * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// The end of `text`, cut at a word, so the newest words stay visible in a small widget.
fn tail(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let cut: String = text.chars().skip(count - max_chars).collect();
    let cut = cut.split_once(' ').map(|(_, rest)| rest).unwrap_or(&cut);
    format!("… {cut}")
}

/// Runs `gpaste-client` with a time limit (it can block when the daemon is busy).
fn gpaste(args: &[&str]) -> Option<String> {
    let out = Command::new("timeout").arg("3").arg("gpaste-client").args(args).stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// A GPaste history file (format 2.0) with `text` inserted as the newest item.
/// `existing` is the current file contents, if the file exists. `None` if the
/// contents are not a format this code knows.
fn gpaste_file_with(existing: Option<&str>, text: &str, uuid: &str) -> Option<String> {
    const OPEN: &str = "<history version=\"2.0\">";
    let fresh = format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n{OPEN}\n</history>\n");
    let base = existing.unwrap_or(&fresh);
    let at = base.find(OPEN)? + OPEN.len();
    // "]]>" cannot appear inside CDATA; split it across two sections.
    let item = format!("\n  <item kind=\"Text\" uuid=\"{uuid}\">\n    <value><![CDATA[{}]]></value>\n  </item>", text.replace("]]>", "]]]]><![CDATA[>"));
    Some(format!("{}{item}{}", &base[..at], &base[at..]))
}

/// Files the dictation in GPaste's `voice` history (see `NPU_DICTATE_GPASTE_HISTORY`)
/// and puts it on the clipboard, without it landing in the history the user has
/// selected. Returns false when that is not possible, so the caller can fall back.
///
/// GPaste only keeps the selected history in memory; the others are files. Switching
/// histories would replace the clipboard with the other history's newest item, so
/// instead: pause tracking, set the clipboard, resume, and add the item to the file.
fn copy_via_gpaste(text: &str) -> bool {
    let target = std::env::var("NPU_DICTATE_GPASTE_HISTORY").unwrap_or_else(|_| "voice".into());
    if target.is_empty() || target.contains('/') {
        return false;
    }
    let Some(current) = gpaste(&["get-history"]) else { return false };
    if current == target {
        return gpaste(&["add", text]).is_some();
    }
    let setting = |key: &str| Command::new("gsettings").args(["get", "org.gnome.GPaste", key]).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    if setting("storage-backend").as_deref() != Some("'file'") {
        return false; // other backends: let the clipboard manager file it as usual
    }
    let data = std::env::var("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local/share"));
    let file = data.join("gpaste").join(format!("{target}.xml"));
    let existing = std::fs::read_to_string(&file).ok();
    let Ok(uuid) = std::fs::read_to_string("/proc/sys/kernel/random/uuid") else { return false };
    let Some(updated) = gpaste_file_with(existing.as_deref(), text, uuid.trim()) else { return false };

    let was_tracking = setting("track-changes").as_deref() == Some("true");
    if was_tracking && gpaste(&["stop"]).is_none() {
        return false;
    }
    let copied = Command::new("wl-copy")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .and_then(|mut c| {
            c.stdin.take().map(|mut i| i.write_all(text.as_bytes())).transpose()?;
            c.wait()
        })
        .map(|s| s.success())
        .unwrap_or(false);
    // Give the daemon time to see (and ignore) the clipboard change before tracking resumes.
    std::thread::sleep(Duration::from_millis(350));
    if was_tracking {
        gpaste(&["start"]);
    }
    if copied {
        let tmp = file.with_extension("xml.npu-dictate");
        let _ = std::fs::write(&tmp, updated).and_then(|_| std::fs::rename(&tmp, &file));
    }
    copied
}

/// The recording clock, or a countdown when the time limit is close.
fn badge_text(elapsed: Duration) -> String {
    let left = MAX_RECORDING.saturating_sub(elapsed);
    if left <= WARN_BEFORE_LIMIT {
        format!("stops in {}s", left.as_secs_f32().ceil() as u64)
    } else {
        format!("{}:{:02}", elapsed.as_secs() / 60, elapsed.as_secs() % 60)
    }
}

fn engine_path() -> PathBuf {
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let beside = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("npu-whisper")));
    [beside, Some(home.join(".local/bin/npu-whisper"))].into_iter().flatten().find(|p| p.exists()).unwrap_or_else(|| PathBuf::from("npu-whisper"))
}

fn wav_path() -> PathBuf {
    PathBuf::from(std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into())).join("npu-dictate.wav")
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Partial,
    Final,
}

#[derive(Default)]
struct State {
    engine: Option<Child>,
    engine_in: Option<ChildStdin>,
    ready: bool,
    recorder: Option<Child>,
    reader: Option<JoinHandle<()>>,
    pcm: Arc<Mutex<Vec<i16>>>,
    started: Option<Instant>,
    /// Bumped for every recording and every cancel; answers for older sessions are dropped.
    session: u64,
    /// Requests the engine has not answered yet, oldest first.
    outstanding: VecDeque<(u64, Kind)>,
    sent_samples: usize,
    finishing: bool,
    final_pending: bool,
    last_toggle: Option<Instant>,
}

struct App {
    /// The user's corrections, read once at start (see `cleanup`).
    words: Vec<cleanup::Fix>,
    app: gtk::Application,
    window: gtk::ApplicationWindow,
    dot: gtk::Box,
    badge: gtk::Label,
    text: gtk::Label,
    state: RefCell<State>,
    tx: async_channel::Sender<Event>,
}

const CSS: &str = "
window.npu-dictate { background: transparent; }
.npu-pill {
  background: alpha(#1c1c1f, 0.92);
  color: #f5f5f7;
  border-radius: 26px;
  border: 1px solid alpha(white, 0.10);
  box-shadow: 0 1px 4px alpha(black, 0.45);
  padding: 13px 20px;
}
.npu-dot { min-width: 11px; min-height: 11px; border-radius: 50%; background: alpha(white, 0.35); }
.npu-dot.rec  { background: #ff453a; animation: npu-pulse 1.3s ease-in-out infinite; }
.npu-dot.busy { background: #ffb340; animation: npu-pulse 0.7s ease-in-out infinite; }
.npu-dot.done { background: #32d74b; }
.npu-dot.err  { background: #ff453a; }
@keyframes npu-pulse { 0% { opacity: 1; } 50% { opacity: 0.25; } 100% { opacity: 1; } }
.npu-text { font-size: 15px; font-weight: 500; }
.npu-text.placeholder { color: alpha(white, 0.50); font-weight: 400; }
.npu-badge { font-size: 12px; font-feature-settings: 'tnum'; color: alpha(white, 0.55); }
";

impl App {
    fn new(app: &gtk::Application) -> Rc<Self> {
        let window = gtk::ApplicationWindow::builder().application(app).title("NPU Dictate").decorated(false).resizable(false).build();
        window.add_css_class("npu-dictate");
        let css = gtk::CssProvider::new();
        css.load_from_data(CSS);
        if let Some(display) = gdk::Display::default() {
            gtk::style_context_add_provider_for_display(&display, &css, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION);
        }
        // A dark pill: status dot, the newest words, and a small badge (timer / result).
        let pill = gtk::Box::builder().orientation(gtk::Orientation::Horizontal).spacing(14).margin_top(6).margin_bottom(5).margin_start(8).margin_end(8).build();
        pill.add_css_class("npu-pill");
        let dot = gtk::Box::builder().valign(gtk::Align::Center).build();
        dot.add_css_class("npu-dot");
        let text = gtk::Label::builder().xalign(0.0).hexpand(true).valign(gtk::Align::Center).wrap(true).wrap_mode(gtk::pango::WrapMode::WordChar).lines(2).ellipsize(gtk::pango::EllipsizeMode::End).build();
        text.add_css_class("npu-text");
        text.set_size_request(520, 42);
        let badge = gtk::Label::builder().valign(gtk::Align::Center).width_chars(7).xalign(1.0).build();
        badge.add_css_class("npu-badge");
        pill.append(&dot);
        pill.append(&text);
        pill.append(&badge);
        window.set_child(Some(&pill));

        let (tx, rx) = async_channel::unbounded::<Event>();
        let this = Rc::new(App { app: app.clone(), window, dot, badge, text, words: cleanup::load_words(), state: RefCell::new(State::default()), tx });
        this.start_engine();

        glib::spawn_future_local({
            let this = this.clone();
            async move {
                while let Ok(ev) = rx.recv().await {
                    this.on_event(ev);
                }
            }
        });
        glib::timeout_add_local(Duration::from_millis(200), {
            let this = Rc::downgrade(&this);
            move || match this.upgrade() {
                Some(this) => {
                    this.tick();
                    glib::ControlFlow::Continue
                }
                None => glib::ControlFlow::Break,
            }
        });
        let keys = gtk::EventControllerKey::new();
        keys.connect_key_pressed({
            let this = Rc::downgrade(&this);
            move |_, key, _, _| {
                let Some(this) = this.upgrade() else { return glib::Propagation::Proceed };
                // Only Escape: the widget may take keyboard focus while you are typing
                // elsewhere, so ordinary keys must never finish or restart a recording.
                if key != gdk::Key::Escape {
                    return glib::Propagation::Proceed;
                }
                this.cancel();
                glib::Propagation::Stop
            }
        });
        this.window.add_controller(keys);
        this.window.connect_close_request({
            let this = Rc::downgrade(&this);
            move |_| {
                if let Some(this) = this.upgrade() {
                    this.cancel();
                }
                glib::Propagation::Stop // keep the process (and the loaded model) for the next use
            }
        });
        app.connect_shutdown({
            let this = Rc::downgrade(&this);
            move |_| {
                if let Some(this) = this.upgrade() {
                    this.stop_capture();
                    let mut st = this.state.borrow_mut();
                    st.engine_in = None;
                    if let Some(mut e) = st.engine.take() {
                        let _ = e.kill();
                        let _ = e.wait();
                    }
                    let _ = std::fs::remove_file(wav_path());
                }
            }
        });
        this
    }

    /// Dot colour (`rec`, `busy`, `done`, `err` or empty) and the small label on the right.
    fn mode(&self, dot: &str, badge: &str) {
        for c in ["rec", "busy", "done", "err"] {
            self.dot.remove_css_class(c);
        }
        if !dot.is_empty() {
            self.dot.add_css_class(dot);
        }
        self.badge.set_label(badge);
    }

    /// Shows transcript text, or a dimmed message when there is none yet.
    fn say(&self, text: &str, placeholder: bool) {
        if placeholder {
            self.text.add_css_class("placeholder");
        } else {
            self.text.remove_css_class("placeholder");
        }
        self.text.set_label(text);
    }

    fn start_engine(self: &Rc<Self>) {
        match Command::new(engine_path()).args(["--serve", "--quiet"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn() {
            Ok(mut child) => {
                let out = child.stdout.take().expect("piped stdout");
                let mut st = self.state.borrow_mut();
                st.engine_in = child.stdin.take();
                st.engine = Some(child);
                let tx = self.tx.clone();
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(out);
                    let mut buf = Vec::new();
                    while reader.read_until(b'\n', &mut buf).map(|n| n > 0).unwrap_or(false) {
                        if let Some(ev) = parse_line(&String::from_utf8_lossy(&buf)) {
                            let _ = tx.send_blocking(ev);
                        }
                        buf.clear();
                    }
                    let _ = tx.send_blocking(Event::Gone);
                });
            }
            Err(e) => {
                self.mode("err", "Error");
                self.say(&format!("Cannot start {}: {e}", engine_path().display()), true);
            }
        }
    }

    fn recording(&self) -> bool {
        self.state.borrow().recorder.is_some()
    }

    /// The shortcut: start listening, or finish and copy.
    fn toggle(self: &Rc<Self>) {
        // One physical key press can arrive twice (two shortcuts matching the same key,
        // or key repeat); without this the second would finish what the first started.
        {
            let mut st = self.state.borrow_mut();
            if st.last_toggle.is_some_and(|t| t.elapsed() < TOGGLE_DEBOUNCE) {
                return;
            }
            st.last_toggle = Some(Instant::now());
        }
        if self.recording() {
            self.finish();
        } else if !self.state.borrow().finishing {
            self.start();
        }
    }

    fn start(self: &Rc<Self>) {
        let spawned = Command::new("pw-record")
            .args(["--raw", "--rate", "16000", "--channels", "1", "--format", "s16", "--latency", "50ms", "-"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn();
        let mut child = match spawned {
            Ok(c) => c,
            Err(e) => {
                self.mode("err", "Error");
                self.say(&format!("Cannot start pw-record: {e}"), true);
                self.window.present();
                return;
            }
        };
        let mut out = child.stdout.take().expect("piped stdout");
        let pcm = Arc::new(Mutex::new(Vec::<i16>::new()));
        let sink = pcm.clone();
        let reader = std::thread::spawn(move || {
            let mut buf = [0u8; 4096];
            let mut odd: Option<u8> = None;
            while let Ok(n) = out.read(&mut buf) {
                if n == 0 {
                    break;
                }
                let mut samples = sink.lock().unwrap();
                for &b in &buf[..n] {
                    match odd.take() {
                        Some(lo) => samples.push(i16::from_le_bytes([lo, b])),
                        None => odd = Some(b),
                    }
                }
            }
        });
        {
            let mut st = self.state.borrow_mut();
            st.session += 1;
            st.recorder = Some(child);
            st.reader = Some(reader);
            st.pcm = pcm;
            st.started = Some(Instant::now());
            st.sent_samples = 0;
            st.finishing = false;
            st.final_pending = false;
        }
        self.mode("rec", "0:00");
        self.say(if self.state.borrow().ready { "Listening… press the shortcut again to copy, Esc to cancel" } else { "Listening… (loading the model)" }, true);
        self.window.present();
    }

    /// Stops the microphone and waits until every captured sample is in `pcm`.
    fn stop_capture(&self) {
        let (rec, reader) = {
            let mut st = self.state.borrow_mut();
            st.started = None;
            (st.recorder.take(), st.reader.take())
        };
        if let Some(mut rec) = rec {
            let _ = Command::new("kill").args(["-INT", &rec.id().to_string()]).status();
            let _ = rec.wait();
        }
        if let Some(reader) = reader {
            let _ = reader.join();
        }
    }

    fn finish(self: &Rc<Self>) {
        self.stop_capture();
        let send_now = {
            let mut st = self.state.borrow_mut();
            st.finishing = true;
            st.final_pending = true;
            st.ready && st.outstanding.is_empty()
        };
        self.mode("busy", "");
        if send_now {
            self.request(Kind::Final);
        }
    }

    fn cancel(self: &Rc<Self>) {
        self.stop_capture();
        {
            let mut st = self.state.borrow_mut();
            st.session += 1;
            st.finishing = false;
            st.final_pending = false;
        }
        self.window.set_visible(false);
        self.quit_when_idle();
    }

    /// Hands the audio captured so far to the engine.
    fn request(self: &Rc<Self>, kind: Kind) {
        let mut st = self.state.borrow_mut();
        let shared = st.pcm.clone();
        let bytes = {
            let pcm = shared.lock().unwrap();
            st.sent_samples = pcm.len();
            // A live update only needs the recent part (the bar shows the last line or
            // so); sending everything made updates slower the longer one spoke.
            let from = if kind == Kind::Partial { pcm.len().saturating_sub(PARTIAL_WINDOW) } else { 0 };
            wav_bytes(&pcm[from..])
        };
        if kind == Kind::Final {
            st.final_pending = false;
        }
        let path = wav_path();
        let sent = std::fs::write(&path, bytes).is_ok() && st.engine_in.as_mut().map(|i| writeln!(i, "{}", path.display()).and_then(|_| i.flush()).is_ok()).unwrap_or(false);
        if sent {
            let session = st.session;
            st.outstanding.push_back((session, kind));
        } else {
            drop(st);
            self.on_event(Event::Gone);
        }
    }

    fn tick(self: &Rc<Self>) {
        let (elapsed, want_partial) = {
            let st = self.state.borrow();
            let Some(started) = st.started else { return };
            let have = st.pcm.lock().unwrap().len();
            let due = have >= FIRST_PARTIAL && have >= st.sent_samples + PARTIAL_STEP;
            (started.elapsed(), st.ready && st.outstanding.is_empty() && due)
        };
        self.badge.set_label(&badge_text(elapsed));
        if elapsed >= MAX_RECORDING {
            self.finish();
        } else if want_partial {
            self.request(Kind::Partial);
        }
    }

    fn on_event(self: &Rc<Self>, ev: Event) {
        match ev {
            Event::Ready => {
                self.state.borrow_mut().ready = true;
                if self.recording() && self.text.has_css_class("placeholder") {
                    self.say("Listening… press the shortcut again to copy, Esc to cancel", true);
                }
            }
            Event::Gone => {
                let mut st = self.state.borrow_mut();
                st.ready = false;
                st.outstanding.clear();
                st.finishing = false;
                st.final_pending = false;
                drop(st);
                self.stop_capture();
                self.mode("err", "Error");
                self.say("The speech engine is not running. Press Esc and try again.", true);
                self.window.present();
                return;
            }
            Event::Text { .. } | Event::Failed(_) => {
                let (answered, current) = {
                    let mut st = self.state.borrow_mut();
                    (st.outstanding.pop_front(), st.session)
                };
                match (answered, ev) {
                    (Some((session, kind)), Event::Text { ms, text }) if session == current => self.show(kind, ms, &text),
                    (Some((session, Kind::Final)), Event::Failed(m)) if session == current => {
                        self.state.borrow_mut().finishing = false;
                        self.mode("err", "Error");
                        self.say(&m, true);
                    }
                    _ => {} // an answer for a cancelled or older recording
                }
            }
        }
        let send_final = {
            let st = self.state.borrow();
            st.final_pending && st.ready && st.outstanding.is_empty()
        };
        if send_final {
            self.request(Kind::Final);
        }
    }

    fn show(self: &Rc<Self>, kind: Kind, ms: u64, text: &str) {
        if std::env::var_os("NPU_DICTATE_DEBUG").is_some() {
            eprintln!("{} {ms} ms: {text}", if kind == Kind::Final { "final" } else { "partial" });
        }
        let tidied = cleanup::tidy(text, &self.words);
        let text = tidied.as_str();
        if !text.is_empty() {
            self.say(&tail(text, SHOWN_CHARS), false);
        }
        if kind == Kind::Partial {
            return;
        }
        self.state.borrow_mut().finishing = false;
        if text.is_empty() {
            self.mode("", "");
            self.say("No speech recognised", true);
        } else {
            self.copy(text);
            self.mode("done", "Copied");
        }
        let session = self.state.borrow().session;
        glib::timeout_add_local_once(HIDE_AFTER, {
            let this = self.clone();
            move || {
                if this.state.borrow().session == session && !this.recording() {
                    this.window.set_visible(false);
                }
            }
        });
        self.quit_when_idle();
    }

    /// Puts the text on the clipboard. With GPaste running, the dictation is filed in
    /// its own history (default `voice`, see `NPU_DICTATE_GPASTE_HISTORY`) so ordinary
    /// copies and dictations stay apart; otherwise `wl-copy`, then GTK's clipboard.
    fn copy(&self, text: &str) {
        if copy_via_gpaste(text) {
            return;
        }
        let piped = Command::new("wl-copy").stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().and_then(|mut c| {
            c.stdin.take().map(|mut i| i.write_all(text.as_bytes())).transpose()?;
            c.wait()
        });
        if !piped.map(|s| s.success()).unwrap_or(false) {
            gtk::prelude::WidgetExt::clipboard(&self.window).set_text(text);
        }
    }

    /// Frees the NPU when the widget has not been used for a while.
    fn quit_when_idle(self: &Rc<Self>) {
        let session = self.state.borrow().session;
        glib::timeout_add_local_once(QUIT_AFTER_IDLE, {
            let this = self.clone();
            move || {
                let idle = {
                    let st = this.state.borrow();
                    st.session == session && st.recorder.is_none() && !st.finishing
                };
                if idle {
                    this.app.quit();
                }
            }
        });
    }
}

fn main() -> glib::ExitCode {
    // `npu-dictate --tidy < text`: run only the cleanup rules, for trying out a word list.
    if std::env::args().nth(1).as_deref() == Some("--tidy") {
        let mut text = String::new();
        let _ = std::io::Read::read_to_string(&mut std::io::stdin(), &mut text);
        println!("{}", cleanup::tidy(text.trim(), &cleanup::load_words()));
        return glib::ExitCode::SUCCESS;
    }
    let app = gtk::Application::builder().application_id("io.github.bahaaaldin214.NpuDictate").build();
    let instance: Rc<RefCell<Option<Rc<App>>>> = Rc::default();
    // Every launch lands here: the first one builds the widget, later ones reach
    // the running instance. Each one acts as a press of the shortcut.
    app.connect_activate(move |app| {
        let this = instance.borrow_mut().get_or_insert_with(|| App::new(app)).clone();
        this.toggle();
    });
    app.run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_engine_lines() {
        assert_eq!(parse_line("READY\n"), Some(Event::Ready));
        assert_eq!(parse_line("OK 303 Front, center.\n"), Some(Event::Text { ms: 303, text: "Front, center.".into() }));
        assert_eq!(parse_line("OK 120 \n"), Some(Event::Text { ms: 120, text: String::new() }));
        assert_eq!(parse_line("OK 120"), Some(Event::Text { ms: 120, text: String::new() }));
        assert_eq!(parse_line("ERR x.wav: No such file\n"), Some(Event::Failed("x.wav: No such file".into())));
        assert_eq!(parse_line(" <W> Initializing HtpProvider\n"), None);
        assert_eq!(parse_line("OK notanumber text"), None);
    }

    #[test]
    fn gpaste_file_gets_the_new_item_first() {
        let old = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<history version=\"2.0\">\n  <item kind=\"Text\" uuid=\"a\">\n    <value><![CDATA[old]]></value>\n  </item>\n</history>\n";
        let new = gpaste_file_with(Some(old), "hello ]]> world", "b").unwrap();
        assert!(new.find("uuid=\"b\"").unwrap() < new.find("uuid=\"a\"").unwrap());
        assert!(new.contains("<![CDATA[hello ]]]]><![CDATA[> world]]>"));
        assert!(new.ends_with("</history>\n") && new.matches("<item ").count() == 2);
        let fresh = gpaste_file_with(None, "x", "c").unwrap();
        assert!(fresh.starts_with("<?xml") && fresh.contains("uuid=\"c\"") && fresh.ends_with("</history>\n"));
        assert_eq!(gpaste_file_with(Some("<history version=\"3.0\">"), "x", "d"), None);
    }

    #[test]
    fn badge_counts_down_near_the_limit() {
        assert_eq!(badge_text(Duration::from_secs(65)), "1:05");
        assert_eq!(badge_text(MAX_RECORDING - Duration::from_secs(31)), "29:29");
        assert_eq!(badge_text(MAX_RECORDING - Duration::from_millis(9500)), "stops in 10s");
        assert_eq!(badge_text(MAX_RECORDING + Duration::from_secs(1)), "stops in 0s");
    }

    #[test]
    fn wav_header_is_valid() {
        let w = wav_bytes(&[0, 1, -1]);
        assert_eq!(w.len(), 44 + 6);
        assert_eq!(&w[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(w[4..8].try_into().unwrap()), 36 + 6);
        assert_eq!(u32::from_le_bytes(w[24..28].try_into().unwrap()), 16_000);
        assert_eq!(u32::from_le_bytes(w[40..44].try_into().unwrap()), 6);
        assert_eq!(&w[46..50], &[1, 0, 0xff, 0xff]);
    }

    #[test]
    fn tail_keeps_the_newest_words() {
        assert_eq!(tail("short", 20), "short");
        let t = tail("one two three four five six", 12);
        assert_eq!(t, "… five six");
        assert_eq!(tail("ééééé ééééé", 5), "… ééééé"); // counts characters, not bytes
    }
}
