use crate::actions::ActionExecutor;
use crate::config::{load_workflows, save_settings, AppPaths, Settings};
use crate::llm::{LocalLlmEngine, StorageSummary};
use crate::resources::SystemSnapshot;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

const INDEX_HTML: &str = include_str!("../ui/index.html");
const STYLES_CSS: &str = include_str!("../ui/styles.css");
const APP_JS: &str = include_str!("../ui/app.js");
const BC_LOGO_PNG: &[u8] = include_bytes!("../ui/BC.png");
const BC_SQUARE_PNG: &[u8] = include_bytes!("../ui/bc_square.png");
const BC_ICON_ICO: &[u8] = include_bytes!("../ui/bc_icon.ico");

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssistantStatus {
    Standby,
    Listening,
    Thinking,
    Speaking,
}

impl AssistantStatus {
    pub fn as_wire(&self) -> &'static str {
        match self {
            AssistantStatus::Standby => "sleeping",
            AssistantStatus::Listening => "listening",
            AssistantStatus::Thinking => "thinking",
            AssistantStatus::Speaking => "speaking",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct UiChatItem {
    pub kind: String,
    pub text: String,
    pub image_url: Option<String>,
}

#[derive(Debug, Clone)]
pub enum UiUpdate {
    Status(AssistantStatus),
    UserText(String),
    AssistantDelta(String),
    AssistantDone(String, Option<PathBuf>),
    ActionNote(String, Option<PathBuf>),
    SystemNote(String),
}

#[derive(Debug, Clone)]
pub enum AppCommand {
    Wake,
    Sleep,
    InterruptSpeech,
    ToggleMic,
    SetResourceMode(String),
    SendText(String),
    SeeScreen,
    TestVoice,
    AddKnowledge { filename: String, content: String },
    RebuildKnowledge,
    SaveWorkflow { name: String, apps: Vec<String>, urls: Vec<String>, eco: bool },
    Shutdown,
}

pub struct SharedUiBridge {
    pub paths: AppPaths,
    pub settings: Arc<Mutex<Settings>>,
    pub engine: LocalLlmEngine,
    pub actions: ActionExecutor,
    pub cmd_tx: mpsc::Sender<AppCommand>,
    pub status: Mutex<AssistantStatus>,
    pub mic_level: Arc<AtomicU32>,
    pub tts_level: Arc<AtomicU32>,
    pub mic_paused: Arc<AtomicBool>,
    pub telemetry: Mutex<Option<SystemSnapshot>>,
    pub storage: Mutex<Option<StorageSummary>>,
    pub active_model: Mutex<Option<String>>,
    pub history: Mutex<Vec<UiChatItem>>,
    pub streaming_idx: Mutex<Option<usize>>,
    pub sse_clients: Mutex<Vec<mpsc::SyncSender<String>>>,
}

impl SharedUiBridge {
    pub fn media_url_for_path(&self, path: &Path) -> Option<String> {
        let fname = path.file_name()?.to_string_lossy().to_string();
        if path.starts_with(&self.paths.screenshots_dir) {
            Some(format!("/media/shot/{}", url_encode_segment(&fname)))
        } else {
            Some(format!("/media/thumb/{}", url_encode_segment(&fname)))
        }
    }

    pub fn broadcast(&self, payload: Value) {
        let msg = format!("data: {}\n\n", payload);
        if let Ok(mut clients) = self.sse_clients.lock() {
            clients.retain(|tx| match tx.try_send(msg.clone()) {
                Ok(()) => true,
                Err(mpsc::TrySendError::Full(_)) => true,
                Err(mpsc::TrySendError::Disconnected(_)) => false,
            });
        }
    }

    pub fn push_history(&self, kind: &str, text: String, image_url: Option<String>) {
        if let Ok(mut h) = self.history.lock() {
            h.push(UiChatItem {
                kind: kind.to_string(),
                text,
                image_url,
            });
            if h.len() > 80 {
                let drop_n = h.len() - 80;
                h.drain(0..drop_n);
            }
        }
    }

    pub fn telemetry_json(&self) -> Value {
        let snap = self.telemetry.lock().unwrap().clone();
        let active_model = self.active_model.lock().unwrap().clone();
        let storage = self.storage.lock().unwrap().clone();
        let mut v = match snap {
            Some(s) => json!({
                "gpu_name": s.gpu_name,
                "gpu_util_percent": s.gpu_util_percent,
                "vram_used_mb": s.vram_used_mb,
                "vram_free_mb": s.vram_free_mb,
                "vram_total_mb": s.vram_total_mb,
                "cpu_percent": s.cpu_percent,
                "ram_used_gb": s.ram_used_gb,
                "ram_total_gb": s.ram_total_gb,
                "ram_percent": s.ram_percent,
                "reason": s.reason,
                "mode_override": s.mode_override,
                "active_model": active_model,
            }),
            None => json!({ "active_model": active_model }),
        };
        if let Some(st) = storage {
            v["storage"] = json!({
                "used_gb": st.used_gb,
                "budget_gb": st.budget_gb,
                "remaining_gb": st.remaining_gb,
            });
        }
        v
    }

    pub fn apply_ui_update(&self, upd: UiUpdate) {
        match upd {
            UiUpdate::Status(st) => {
                *self.status.lock().unwrap() = st.clone();
                self.broadcast(json!({ "type": "state", "status": st.as_wire() }));
            }
            UiUpdate::UserText(t) => {
                *self.streaming_idx.lock().unwrap() = None;
                self.push_history("user", t.clone(), None);
                self.broadcast(json!({ "type": "user_text", "text": t }));
            }
            UiUpdate::AssistantDelta(tok) => {
                {
                    let mut idx_g = self.streaming_idx.lock().unwrap();
                    let mut hist = self.history.lock().unwrap();
                    if let Some(idx) = *idx_g {
                        if let Some(item) = hist.get_mut(idx) {
                            item.text.push_str(&tok);
                        }
                    } else {
                        hist.push(UiChatItem {
                            kind: "bc".into(),
                            text: tok.clone(),
                            image_url: None,
                        });
                        *idx_g = Some(hist.len() - 1);
                    }
                }
                self.broadcast(json!({ "type": "bc_delta", "text": tok }));
            }
            UiUpdate::AssistantDone(full, img) => {
                let image_url = img.as_deref().and_then(|p| self.media_url_for_path(p));
                {
                    let mut idx_g = self.streaming_idx.lock().unwrap();
                    let mut hist = self.history.lock().unwrap();
                    if let Some(idx) = idx_g.take() {
                        if let Some(item) = hist.get_mut(idx) {
                            if !full.is_empty() {
                                item.text = full.clone();
                            }
                            if image_url.is_some() {
                                item.image_url = image_url.clone();
                            }
                        }
                    } else if !full.is_empty() {
                        hist.push(UiChatItem {
                            kind: "bc".into(),
                            text: full.clone(),
                            image_url: image_url.clone(),
                        });
                    }
                }
                self.broadcast(json!({ "type": "bc_done", "text": full, "image_url": image_url }));
            }
            UiUpdate::ActionNote(txt, img) => {
                let image_url = img.as_deref().and_then(|p| self.media_url_for_path(p));
                self.push_history("action", txt.clone(), image_url.clone());
                self.broadcast(json!({ "type": "action", "text": txt, "image_url": image_url }));
            }
            UiUpdate::SystemNote(txt) => {
                self.push_history("system", txt.clone(), None);
                self.broadcast(json!({ "type": "system", "text": txt }));
            }
        }
    }
}

pub fn start_web_server(bridge: Arc<SharedUiBridge>, stop_flag: Arc<AtomicBool>) -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:8765")
        .or_else(|_| TcpListener::bind("127.0.0.1:0"))
        .map_err(|e| format!("Failed to bind local UI server: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();

    // Level & state ticker (~16 Hz only while active, silent in standby)
    {
        let b = Arc::clone(&bridge);
        let st = Arc::clone(&stop_flag);
        std::thread::spawn(move || {
            let mut sent_zero = false;
            while !st.load(Ordering::Relaxed) {
                let active = *b.status.lock().unwrap() != AssistantStatus::Standby;
                if active {
                    sent_zero = false;
                    let mic = f32::from_bits(b.mic_level.load(Ordering::Relaxed));
                    let tts = f32::from_bits(b.tts_level.load(Ordering::Relaxed));
                    b.broadcast(json!({ "type": "levels", "mic": mic, "tts": tts }));
                    std::thread::sleep(Duration::from_millis(65));
                } else {
                    if !sent_zero {
                        sent_zero = true;
                        b.broadcast(json!({ "type": "levels", "mic": 0.0, "tts": 0.0 }));
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
            }
        });
    }

    // Accept loop
    std::thread::spawn(move || {
        for stream_res in listener.incoming() {
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            if let Ok(stream) = stream_res {
                let b = Arc::clone(&bridge);
                let st = Arc::clone(&stop_flag);
                std::thread::spawn(move || handle_connection(stream, b, st));
            }
        }
    });

    Ok(port)
}

fn handle_connection(mut stream: TcpStream, bridge: Arc<SharedUiBridge>, stop_flag: Arc<AtomicBool>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let cloned = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(cloned);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path_raw = parts[1].split('?').next().unwrap_or("/");

    let mut content_len = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 {
            return;
        }
        let trimmed = h.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_len.min(2 * 1024 * 1024)];
    if !body.is_empty() && reader.read_exact(&mut body).is_err() {
        return;
    }

    if method == "GET" && path_raw == "/events" {
        let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let init_payload = json!({
            "type": "init",
            "status": bridge.status.lock().unwrap().as_wire(),
            "mic_paused": bridge.mic_paused.load(Ordering::Relaxed),
            "telemetry": bridge.telemetry_json(),
            "history": bridge.history.lock().unwrap().clone(),
        });
        let init_msg = format!("data: {}\n\n", init_payload);
        if stream.write_all(init_msg.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();

        let (tx, rx) = mpsc::sync_channel::<String>(128);
        bridge.sse_clients.lock().unwrap().push(tx);

        while !stop_flag.load(Ordering::Relaxed) {
            match rx.recv_timeout(Duration::from_secs(15)) {
                Ok(chunk) => {
                    if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        return;
    }

    match (method, path_raw) {
        ("GET", "/") | ("GET", "/index.html") => write_bytes(&mut stream, "200 OK", "text/html; charset=utf-8", INDEX_HTML.as_bytes()),
        ("GET", "/styles.css") => write_bytes(&mut stream, "200 OK", "text/css; charset=utf-8", STYLES_CSS.as_bytes()),
        ("GET", "/app.js") => write_bytes(&mut stream, "200 OK", "application/javascript; charset=utf-8", APP_JS.as_bytes()),
        ("GET", "/BC.png") => write_bytes(&mut stream, "200 OK", "image/png", BC_LOGO_PNG),
        ("GET", "/bc_square.png") => write_bytes(&mut stream, "200 OK", "image/png", BC_SQUARE_PNG),
        ("GET", "/bc_icon.ico") => write_bytes(&mut stream, "200 OK", "image/x-icon", BC_ICON_ICO),
        ("GET", p) if p.starts_with("/media/thumb/") || p.starts_with("/media/shot/") => {
            let (dir, seg) = if let Some(s) = p.strip_prefix("/media/shot/") {
                (&bridge.paths.screenshots_dir, s)
            } else {
                (&bridge.paths.thumbnails_dir, p.strip_prefix("/media/thumb/").unwrap_or(""))
            };
            let decoded = url_decode_segment(seg);
            if let Some(fname) = Path::new(&decoded).file_name() {
                let target = dir.join(fname);
                if let Ok(bytes) = fs::read(&target) {
                    let mime = if decoded.to_lowercase().ends_with(".jpg") || decoded.to_lowercase().ends_with(".jpeg") {
                        "image/jpeg"
                    } else {
                        "image/png"
                    };
                    write_bytes(&mut stream, "200 OK", mime, &bytes);
                    return;
                }
            }
            write_bytes(&mut stream, "404 Not Found", "text/plain", b"Not Found");
        }
        ("GET", "/api/thumbnails") => {
            let mut entries: Vec<(std::time::SystemTime, String)> = Vec::new();
            if let Ok(rd) = fs::read_dir(&bridge.paths.thumbnails_dir) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("png") {
                        if let Some(name) = p.file_name().map(|s| s.to_string_lossy().to_string()) {
                            let mtime = fs::metadata(&p)
                                .and_then(|m| m.modified())
                                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                            entries.push((mtime, name));
                        }
                    }
                }
            }
            entries.sort_by(|a, b| b.0.cmp(&a.0));
            let items: Vec<Value> = entries
                .into_iter()
                .take(24)
                .map(|(_, name)| json!({ "name": name, "url": format!("/media/thumb/{}", url_encode_segment(&name)) }))
                .collect();
            write_json(&mut stream, json!({ "ai_ready": bridge.actions.image_gen.is_ready(), "items": items }));
        }
        ("GET", "/api/knowledge") => {
            let docs: Vec<Value> = bridge
                .actions
                .knowledge
                .list_documents()
                .into_iter()
                .map(|d| json!({ "name": d.name, "size_kb": d.size_kb }))
                .collect();
            write_json(&mut stream, json!({ "chunk_count": bridge.actions.knowledge.chunk_count(), "docs": docs }));
        }
        ("GET", "/api/workflows") => {
            let wf = load_workflows(&bridge.paths);
            let apps = bridge.actions.list_app_names();
            write_json(&mut stream, json!({ "workflows": wf.workflows, "apps": apps }));
        }
        ("GET", "/api/engine") => {
            let s = bridge.settings.lock().unwrap().clone();
            let models: Vec<Value> = bridge
                .engine
                .discover_models()
                .into_iter()
                .map(|m| json!({ "name": m.name, "size_gb": m.size_gb, "kind": m.kind }))
                .collect();
            let stor = bridge.engine.storage_summary(false);
            write_json(
                &mut stream,
                json!({
                    "settings": s,
                    "models": models,
                    "storage": { "used_gb": stor.used_gb, "budget_gb": stor.budget_gb, "remaining_gb": stor.remaining_gb },
                    "image_ready": bridge.actions.image_gen.is_ready(),
                    "tts_backend": "Kokoro Neural (Local)",
                    "stt_backend": format!("Whisper.cpp ({})", s.stt.whisper_model),
                }),
            );
        }
        ("POST", "/api/command") => {
            if let Ok(val) = serde_json::from_slice::<Value>(&body) {
                let kind = val["type"].as_str().unwrap_or("");
                match kind {
                    "wake" => { let _ = bridge.cmd_tx.send(AppCommand::Wake); }
                    "sleep" => { let _ = bridge.cmd_tx.send(AppCommand::Sleep); }
                    "interrupt" => { let _ = bridge.cmd_tx.send(AppCommand::InterruptSpeech); }
                    "toggle_mic" => { let _ = bridge.cmd_tx.send(AppCommand::ToggleMic); }
                    "see_screen" => { let _ = bridge.cmd_tx.send(AppCommand::SeeScreen); }
                    "test_voice" => { let _ = bridge.cmd_tx.send(AppCommand::TestVoice); }
                    "set_mode" => {
                        if let Some(m) = val["mode"].as_str() {
                            let _ = bridge.cmd_tx.send(AppCommand::SetResourceMode(m.to_string()));
                        }
                    }
                    "command" => {
                        if let Some(t) = val["text"].as_str() {
                            let _ = bridge.cmd_tx.send(AppCommand::SendText(t.to_string()));
                        }
                    }
                    _ => {}
                }
            }
            write_json(&mut stream, json!({ "ok": true }));
        }
        ("POST", "/api/ai_image") => {
            #[derive(Deserialize)]
            struct AiReq {
                prompt: String,
                style: String,
                width: u32,
                height: u32,
                overlay_title: String,
                overlay_badge: String,
            }
            match serde_json::from_slice::<AiReq>(&body) {
                Ok(req) => match bridge.actions.image_gen.generate(
                    &req.prompt,
                    &req.style,
                    req.width,
                    req.height,
                    8,
                    &req.overlay_title,
                    &req.overlay_badge,
                ) {
                    Ok((msg, path)) => {
                        let url = bridge.media_url_for_path(&path);
                        bridge.push_history("action", msg.clone(), url.clone());
                        write_json(&mut stream, json!({ "ok": true, "message": msg, "image_url": url }));
                    }
                    Err(e) => {
                        write_json(&mut stream, json!({ "ok": false, "message": e }));
                    }
                },
                Err(e) => write_json(&mut stream, json!({ "ok": false, "message": e.to_string() })),
            }
        }
        ("POST", "/api/thumbnails") => {
            #[derive(Deserialize)]
            struct ThumbReq {
                title: String,
                subtitle: String,
                badge: String,
                theme: String,
            }
            match serde_json::from_slice::<ThumbReq>(&body) {
                Ok(req) => match bridge.actions.image_gen.create_quick_thumbnail(&req.title, &req.subtitle, &req.badge, &req.theme) {
                    Ok((msg, path)) => {
                        let url = bridge.media_url_for_path(&path);
                        bridge.push_history("action", msg.clone(), url.clone());
                        write_json(&mut stream, json!({ "ok": true, "message": msg, "image_url": url }));
                    }
                    Err(e) => write_json(&mut stream, json!({ "ok": false, "message": e })),
                },
                Err(e) => write_json(&mut stream, json!({ "ok": false, "message": e.to_string() })),
            }
        }
        ("POST", "/api/knowledge") => {
            if let Ok(val) = serde_json::from_slice::<Value>(&body) {
                let filename = val["filename"].as_str().unwrap_or("note.md").to_string();
                let content = val["content"].as_str().unwrap_or("").to_string();
                let _ = bridge.cmd_tx.send(AppCommand::AddKnowledge { filename, content });
            }
            write_json(&mut stream, json!({ "ok": true }));
        }
        ("POST", "/api/knowledge/rebuild") => {
            let _ = bridge.cmd_tx.send(AppCommand::RebuildKnowledge);
            write_json(&mut stream, json!({ "ok": true }));
        }
        ("POST", "/api/workflows") => {
            if let Ok(val) = serde_json::from_slice::<Value>(&body) {
                let name = val["name"].as_str().unwrap_or("").to_string();
                let apps = val["apps"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default();
                let urls = val["urls"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default();
                let eco = val["eco_mode"].as_bool().unwrap_or(false);
                let _ = bridge.cmd_tx.send(AppCommand::SaveWorkflow { name, apps, urls, eco });
            }
            write_json(&mut stream, json!({ "ok": true }));
        }
        ("POST", "/api/settings") => {
            if let Ok(val) = serde_json::from_slice::<Value>(&body) {
                let mut s = bridge.settings.lock().unwrap();
                if let Some(v) = val["kokoro_voice"].as_str() {
                    s.tts.kokoro_voice = v.to_string();
                }
                if let Some(sp) = val["kokoro_speed"].as_f64() {
                    s.tts.kokoro_speed = sp as f32;
                }
                if let Some(sil) = val["silence_seconds_awake"].as_f64() {
                    s.audio.silence_seconds_awake = sil as f32;
                }
                if let Some(wm) = val["whisper_model"].as_str() {
                    s.stt.whisper_model = wm.to_string();
                }
                if let Some(sl) = val["stt_language"].as_str() {
                    s.stt.language = sl.to_string();
                }
                if let Some(pm) = val["preferred_primary"].as_str() {
                    s.engine.preferred_primary = pm.to_string();
                }
                let _ = save_settings(&bridge.paths, &s);
            }
            write_json(&mut stream, json!({ "ok": true }));
        }
        ("POST", "/api/shortcut") => match bridge.actions.create_desktop_shortcut() {
            Ok(p) => write_json(&mut stream, json!({ "ok": true, "path": p.to_string_lossy() })),
            Err(e) => write_json(&mut stream, json!({ "ok": false, "message": e })),
        },
        _ => write_bytes(&mut stream, "404 Not Found", "text/plain", b"Not Found"),
    }
}

fn write_json(stream: &mut TcpStream, v: Value) {
    let body = v.to_string();
    write_bytes(stream, "200 OK", "application/json; charset=utf-8", body.as_bytes());
}

fn write_bytes(stream: &mut TcpStream, status: &str, mime: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn url_encode_segment(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' => out.push(*b as char),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

fn url_decode_segment(s: &str) -> String {
    let mut bytes = Vec::with_capacity(s.len());
    let raw = s.as_bytes();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%' && i + 2 < raw.len() {
            if let Ok(hex) = std::str::from_utf8(&raw[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    bytes.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        bytes.push(raw[i]);
        i += 1;
    }
    String::from_utf8_lossy(&bytes).to_string()
}
