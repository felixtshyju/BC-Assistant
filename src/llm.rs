use crate::actions::{tool_definitions, ActionExecutor};
use crate::config::{load_workflows, AppPaths, Settings};
use crate::resources::{ResourceMonitor, ResourceTier, SystemSnapshot};
use base64::Engine as _;
use regex::Regex;
use reqwest::blocking::Client;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::net::TcpListener;
use std::fs;
use std::io::{BufRead, BufReader};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone)]
pub struct LocalModelInfo {
    pub id: String,
    pub name: String,
    pub path: PathBuf,
    pub size_gb: f64,
    pub kind: String, // "light", "primary", "eco", "vision"
    pub mmproj_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct StorageSummary {
    pub used_gb: f64,
    pub budget_gb: f64,
    pub remaining_gb: f64,
}

fn is_gguf(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() < 10_000_000 {
        return false;
    }
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    use std::io::Read;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

pub struct ThinkTagFilter {
    in_think: bool,
    buf: String,
}

impl ThinkTagFilter {
    pub fn new() -> Self {
        Self {
            in_think: false,
            buf: String::new(),
        }
    }

    pub fn feed(&mut self, token: &str) -> String {
        self.buf.push_str(token);
        let mut out = String::new();
        while !self.buf.is_empty() {
            if self.in_think {
                if let Some(end) = self.buf.find("</think>") {
                    self.buf = self.buf[end + 8..].to_string();
                    self.in_think = false;
                } else {
                    if self.buf.len() > 10 {
                        let keep_from = self.buf.len() - 10;
                        self.buf = self.buf[keep_from..].to_string();
                    }
                    break;
                }
            } else if let Some(start) = self.buf.find("<think>") {
                out.push_str(&self.buf[..start]);
                self.buf = self.buf[start + 7..].to_string();
                self.in_think = true;
            } else {
                let safe = self.buf.len().saturating_sub(7);
                if safe > 0 {
                    // Ensure UTF-8 boundary
                    let mut split_at = safe;
                    while split_at > 0 && !self.buf.is_char_boundary(split_at) {
                        split_at -= 1;
                    }
                    if split_at > 0 {
                        out.push_str(&self.buf[..split_at]);
                        self.buf = self.buf[split_at..].to_string();
                    }
                }
                break;
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.in_think {
            self.buf.clear();
            String::new()
        } else {
            std::mem::take(&mut self.buf)
        }
    }
}

struct LlmProcState {
    proc: Option<Child>,
    active_model_id: Option<String>,
    active_tier_key: Option<String>,
    active_port: u16,
    starting: bool,
    last_used: Instant,
    storage_cache: Option<(StorageSummary, Instant)>,
}

#[derive(Clone)]
pub struct LocalLlmEngine {
    paths: AppPaths,
    settings: Arc<Mutex<Settings>>,
    state: Arc<Mutex<LlmProcState>>,
    load_mutex: Arc<Mutex<()>>,
    client: Client,
}

impl LocalLlmEngine {
    pub fn new(paths: AppPaths, settings: Arc<Mutex<Settings>>) -> Self {
        Self {
            paths,
            settings,
            state: Arc::new(Mutex::new(LlmProcState {
                proc: None,
                active_model_id: None,
                active_tier_key: None,
                active_port: 0,
                starting: false,
                last_used: Instant::now(),
                storage_cache: None,
            })),
            load_mutex: Arc::new(Mutex::new(())),
            client: Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(120))
                .build()
                .unwrap_or_else(|_| Client::new()),
        }
    }

    pub fn is_embedded_installed(&self) -> bool {
        self.paths.engine_dir.join("llama-cpp").join("llama-server.exe").exists()
    }

    pub fn is_running(&self) -> bool {
        let mut g = self.state.lock().unwrap();
        if let Some(child) = &mut g.proc {
            if child.try_wait().ok().flatten().is_none() {
                return true;
            }
            g.proc = None;
            g.active_model_id = None;
            g.active_tier_key = None;
            g.active_port = 0;
            g.starting = false;
        }
        false
    }

    pub fn is_starting(&self) -> bool {
        self.state.lock().map(|g| g.starting).unwrap_or(false)
    }

    pub fn active_model_id(&self) -> Option<String> {
        if self.is_running() {
            self.state.lock().unwrap().active_model_id.clone()
        } else {
            None
        }
    }

    pub fn idle_seconds(&self) -> u64 {
        if !self.is_running() {
            return 0;
        }
        let g = self.state.lock().unwrap();
        if g.starting {
            return 0;
        }
        g.last_used.elapsed().as_secs()
    }

    pub fn touch(&self) {
        if let Ok(mut g) = self.state.lock() {
            g.last_used = Instant::now();
        }
    }

    pub fn stop(&self) {
        if let Ok(mut g) = self.state.lock() {
            if let Some(mut child) = g.proc.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            g.active_model_id = None;
            g.active_tier_key = None;
            g.active_port = 0;
            g.starting = false;
        }
    }

    pub fn discover_models(&self) -> Vec<LocalModelInfo> {
        let dir = self.paths.models_dir.join("llm");
        let _ = fs::create_dir_all(&dir);
        let mut mmprojs = Vec::new();
        let mut llms = Vec::new();
        if let Ok(rd) = fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                    let name = p.file_name().unwrap().to_string_lossy().to_lowercase();
                    if name.contains("mmproj") {
                        mmprojs.push(p);
                    } else {
                        llms.push(p);
                    }
                }
            }
        }
        llms.sort();
        let mut out = Vec::new();
        for p in llms {
            if !is_gguf(&p) {
                continue;
            }
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let low = stem.to_lowercase();
            let sz = fs::metadata(&p).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
            let sz = (sz * 100.0).round() / 100.0;
            let (kind, mmproj) = if low.contains("vl") || low.contains("vision") || low.contains("llava") {
                ("vision".to_string(), mmprojs.first().cloned())
            } else if low.contains("3b") || low.contains("4b") || low.contains("mini") || low.contains("phi3") {
                (if sz < 2.2 { "eco" } else { "light" }.to_string(), None)
            } else {
                ("primary".to_string(), None)
            };
            out.push(LocalModelInfo {
                id: stem.clone(),
                name: stem,
                path: p,
                size_gb: sz,
                kind,
                mmproj_path: mmproj,
            });
        }
        out
    }

    pub fn storage_summary(&self, force: bool) -> StorageSummary {
        {
            let g = self.state.lock().unwrap();
            if !force {
                if let Some((sum, at)) = &g.storage_cache {
                    if at.elapsed() < Duration::from_secs(60) {
                        return sum.clone();
                    }
                }
            }
        }
        let budget = self.settings.lock().unwrap().engine.storage_budget_gb;
        let bytes = dir_size_bytes(&self.paths.models_dir) + dir_size_bytes(&self.paths.engine_dir);
        let used = ((bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0;
        let sum = StorageSummary {
            used_gb: used,
            budget_gb: budget,
            remaining_gb: ((budget - used).max(0.0) * 100.0).round() / 100.0,
        };
        if let Ok(mut g) = self.state.lock() {
            g.storage_cache = Some((sum.clone(), Instant::now()));
        }
        sum
    }

    pub fn select_model(&self, tier: &ResourceTier, need_vision: bool) -> Option<LocalModelInfo> {
        let models = self.discover_models();
        if models.is_empty() {
            return None;
        }
        if need_vision {
            if let Some(m) = models.iter().find(|m| m.kind == "vision") {
                return Some(m.clone());
            }
        }
        let cfg = self.settings.lock().unwrap().engine.clone();
        let pref_pri = cfg.preferred_primary.to_lowercase();
        let pref_eco = cfg.preferred_eco.to_lowercase();

        if *tier == ResourceTier::PowerSaver {
            if let Some(m) = models
                .iter()
                .find(|m| (m.kind == "eco" || m.kind == "light") && m.id.to_lowercase().contains(&pref_eco))
            {
                return Some(m.clone());
            }
            let mut small: Vec<_> = models
                .iter()
                .filter(|m| m.kind == "eco" || m.kind == "light")
                .cloned()
                .collect();
            small.sort_by(|a, b| a.size_gb.partial_cmp(&b.size_gb).unwrap());
            if let Some(m) = small.first() {
                return Some(m.clone());
            }
        }

        if let Some(m) = models
            .iter()
            .find(|m| m.kind != "vision" && m.id.to_lowercase().contains(&pref_pri))
        {
            return Some(m.clone());
        }

        let mut non_vis: Vec<_> = models.into_iter().filter(|m| m.kind != "vision").collect();
        non_vis.sort_by(|a, b| a.size_gb.partial_cmp(&b.size_gb).unwrap());
        non_vis.into_iter().next()
    }

    pub fn ensure_loaded(
        &self,
        tier: &ResourceTier,
        need_vision: bool,
        on_status: Option<&dyn Fn(&str)>,
    ) -> Result<LocalModelInfo, String> {
        let _load_guard = self.load_mutex.lock().unwrap();
        let server_exe = self.paths.engine_dir.join("llama-cpp").join("llama-server.exe");
        if !server_exe.exists() {
            return Err("llama-server.exe missing in engine/llama-cpp/.".into());
        }
        let target = self
            .select_model(tier, need_vision)
            .ok_or_else(|| "No local GGUF models found in models/llm/.".to_string())?;
        let desired_key = format!("{}:{}:{}", target.id, tier.as_str(), if need_vision { "vis" } else { "txt" });

        {
            let mut g = self.state.lock().unwrap();
            let alive = g.proc.as_mut().map(|c| c.try_wait().ok().flatten().is_none()).unwrap_or(false);
            if alive && g.active_tier_key.as_deref() == Some(&desired_key) && g.active_port != 0 {
                g.last_used = Instant::now();
                return Ok(target);
            }
            if let Some(mut old) = g.proc.take() {
                let _ = old.kill();
                let _ = old.wait();
            }
            g.active_model_id = None;
            g.active_tier_key = None;
            g.active_port = 0;
            g.starting = true;
            g.last_used = Instant::now();
        }

        let (eng_cfg, res_cfg) = {
            let s = self.settings.lock().unwrap();
            (s.engine.clone(), s.resources.clone())
        };
        let ctx = if *tier == ResourceTier::PowerSaver {
            res_cfg.eco_num_ctx
        } else {
            res_cfg.perf_num_ctx
        };
        let ngl = if *tier == ResourceTier::PowerSaver && res_cfg.eco_use_cpu_only {
            "0"
        } else {
            "99"
        };
        let threads = eng_cfg.cpu_threads.clamp(2, 6).to_string();

        // Pick configured port if available, otherwise fall back to an ephemeral free port
        let listen_port = match TcpListener::bind(("127.0.0.1", eng_cfg.port)) {
            Ok(l) => {
                drop(l);
                eng_cfg.port
            }
            Err(_) => TcpListener::bind(("127.0.0.1", 0))
                .ok()
                .and_then(|l| l.local_addr().ok())
                .map(|a| a.port())
                .unwrap_or(eng_cfg.port),
        };

        if let Some(cb) = on_status {
            cb(&format!("Loading {}...", target.name));
        }

        let mut args = vec![
            "-m".to_string(),
            target.path.to_string_lossy().to_string(),
            "--host".into(),
            eng_cfg.host.clone(),
            "--port".into(),
            listen_port.to_string(),
            "-c".into(),
            ctx.to_string(),
            "-ngl".into(),
            ngl.into(),
            "-t".into(),
            threads,
            "--jinja".into(),
            "--no-webui".into(),
        ];
        if ngl != "0" {
            args.extend([
                "-fa".into(),
                "on".into(),
                "-ctk".into(),
                eng_cfg.kv_cache_quant.clone(),
                "-ctv".into(),
                eng_cfg.kv_cache_quant.clone(),
            ]);
        }
        if let Some(mm) = &target.mmproj_path {
            if mm.exists() {
                args.push("--mmproj".into());
                args.push(mm.to_string_lossy().to_string());
            }
        }

        let llama_dir = server_exe.parent().unwrap();
        let mut child = match Command::new(&server_exe)
            .current_dir(llama_dir)
            .args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                if let Ok(mut g) = self.state.lock() {
                    g.starting = false;
                }
                return Err(format!("Failed to start llama-server.exe: {e}"));
            }
        };

        let stderr_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        if let Some(err_pipe) = child.stderr.take() {
            let tail_ref = Arc::clone(&stderr_tail);
            std::thread::spawn(move || {
                let reader = BufReader::new(err_pipe);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(mut buf) = tail_ref.lock() {
                        if buf.len() >= 30 {
                            buf.remove(0);
                        }
                        buf.push(line);
                    }
                }
            });
        }

        {
            let mut g = self.state.lock().unwrap();
            g.proc = Some(child);
            g.active_port = listen_port;
            g.last_used = Instant::now();
        }

        let health_url = format!("http://{}:{}/health", eng_cfg.host, listen_port);
        let deadline = Instant::now() + Duration::from_secs(75);
        while Instant::now() < deadline {
            {
                let mut g = self.state.lock().unwrap();
                match &mut g.proc {
                    Some(c) => match c.try_wait() {
                        Ok(Some(status)) => {
                            g.proc = None;
                            g.active_port = 0;
                            g.starting = false;
                            let tail = stderr_tail
                                .lock()
                                .map(|b| b.iter().rev().take(4).cloned().collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | "))
                                .unwrap_or_default();
                            return Err(if tail.is_empty() {
                                format!("Local LLM exited early ({status}).")
                            } else {
                                format!("Local LLM exited ({status}): {tail}")
                            });
                        }
                        Err(_) | Ok(None) => {}
                    },
                    None => {
                        g.starting = false;
                        return Err("Local LLM process was stopped while loading.".into());
                    }
                }
            }

            if let Ok(resp) = self.client.get(&health_url).timeout(Duration::from_millis(900)).send() {
                if resp.status().is_success() {
                    let mut g = self.state.lock().unwrap();
                    g.active_model_id = Some(target.id.clone());
                    g.active_tier_key = Some(desired_key);
                    g.active_port = listen_port;
                    g.last_used = Instant::now();
                    g.starting = false;
                    return Ok(target);
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        }

        self.stop();
        let tail = stderr_tail
            .lock()
            .map(|b| b.iter().rev().take(4).cloned().collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | "))
            .unwrap_or_default();
        if tail.is_empty() {
            Err("Timed out waiting for local LLM server.".into())
        } else {
            Err(format!("Timed out waiting for local LLM server ({tail})."))
        }
    }

    pub fn base_url(&self) -> String {
        let g_s = self.settings.lock().unwrap();
        let host = g_s.engine.host.clone();
        let cfg_port = g_s.engine.port;
        drop(g_s);
        let active_p = self.state.lock().map(|g| g.active_port).unwrap_or(0);
        let port = if active_p != 0 { active_p } else { cfg_port };
        format!("http://{host}:{port}")
    }
}

pub struct AssistantBrain {
    pub paths: AppPaths,
    pub settings: Arc<Mutex<Settings>>,
    pub resources: ResourceMonitor,
    pub actions: ActionExecutor,
    pub engine: LocalLlmEngine,
    history: Arc<Mutex<Vec<Value>>>,
}

impl AssistantBrain {
    pub fn new(
        paths: AppPaths,
        settings: Arc<Mutex<Settings>>,
        resources: ResourceMonitor,
        actions: ActionExecutor,
        engine: LocalLlmEngine,
    ) -> Self {
        let res_clone = resources.clone();
        let eng_clone = engine.clone();
        res_clone.set_self_gpu_checker(move || eng_clone.is_running());

        let brain = Self {
            paths,
            settings,
            resources,
            actions: actions.clone(),
            engine,
            history: Arc::new(Mutex::new(Vec::new())),
        };

        let b_vis = brain.clone_for_vision();
        actions.set_vision_fn(move |img_path, question| b_vis.analyze_image(img_path, question));
        brain
    }

    fn clone_for_vision(&self) -> Self {
        Self {
            paths: self.paths.clone(),
            settings: Arc::clone(&self.settings),
            resources: self.resources.clone(),
            actions: self.actions.clone(),
            engine: self.engine.clone(),
            history: Arc::clone(&self.history),
        }
    }

    fn build_system_prompt(&self, snap: &SystemSnapshot, rag_context: &str) -> String {
        let wf = load_workflows(&self.paths);
        let routines = wf.workflows.keys().cloned().collect::<Vec<_>>().join(", ");
        let mem = self.actions.describe_memory();
        let vram_note = snap
            .vram_free_mb
            .map(|v| format!(", GPU free VRAM {:.0} MB.", v))
            .unwrap_or_else(|| ".".into());

        let mut p = format!(
            "You are BC, a warm, clear, humanized personal desktop assistant running inside BC Assistant on Windows.\n\
            Rules:\n\
            1. Your replies are spoken aloud. Use natural, concise spoken sentences (1 to 3 sentences) with no markdown, asterisks, bullet lists, or code blocks unless requested.\n\
            2. Never emit <think> reasoning tags. Speak directly.\n\
            3. Use your tools to open or close apps, open websites, run routines (streaming_setup, gaming_mode, coding_setup), generate AI images or thumbnails, take screenshots, inspect the screen, search notes, control media/volume, check system resources, and save memories. Always call the matching tool and briefly state the exact outcome.\n\
            4. System state: {} mode ({}), CPU {:.0}%, RAM {:.1}/{:.1} GB{vram_note}\n\
            5. Available routines: {}\n\
            6. Remembered user facts: {mem}",
            snap.tier.label(),
            snap.reason,
            snap.cpu_percent,
            snap.ram_used_gb,
            snap.ram_total_gb,
            if routines.is_empty() { "none" } else { &routines }
        );
        if !rag_context.is_empty() {
            p.push_str(&format!("\n7. Relevant saved notes:\n{rag_context}"));
        }
        p
    }

    pub fn analyze_image(&self, image_path: &Path, question: &str) -> String {
        let Ok(bytes) = fs::read(image_path) else {
            return "Screenshot file not found.".into();
        };
        if let Err(e) = self.engine.ensure_loaded(&ResourceTier::Balanced, true, None) {
            return format!("Screen vision unavailable: {e}");
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
        let payload = json!({
            "model": "vision",
            "stream": false,
            "max_tokens": 220,
            "messages": [
                { "role": "system", "content": "You are BC looking at the user's screen. Describe clearly in 2 concise spoken sentences." },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": question },
                        { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{b64}") } }
                    ]
                }
            ]
        });
        let url = format!("{}/v1/chat/completions", self.engine.base_url());
        match self.engine.client.post(url).json(&payload).send() {
            Ok(resp) => {
                if let Ok(v) = resp.json::<Value>() {
                    let txt = v["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let re = Regex::new(r"(?is)<think>.*?</think>").unwrap();
                    let clean = re.replace_all(&txt, "").trim().to_string();
                    if !clean.is_empty() {
                        return clean;
                    }
                }
                "I captured the screen, but could not read it.".into()
            }
            Err(e) => format!("Screen vision error: {e}"),
        }
    }

    pub fn ask(
        &self,
        user_text: &str,
        on_token: Option<&dyn Fn(&str)>,
        on_sentence: Option<&dyn Fn(&str)>,
        on_action: Option<&dyn Fn(&str, Option<&Path>)>,
        on_status: Option<&dyn Fn(&str)>,
    ) -> String {
        self.actions.clear_last_media();
        if let Some(fast) = self.actions.try_fast_command(user_text) {
            self.append_turn(user_text, &fast);
            let media = self.actions.take_last_media();
            if let Some(cb) = on_action {
                cb(&fast, media.as_deref());
            }
            if let Some(cb) = on_token {
                cb(&fast);
            }
            if let Some(cb) = on_sentence {
                cb(&fast);
            }
            return fast;
        }

        let snap = self.resources.snapshot(false);
        let hits = self.actions.knowledge.search(user_text, 2);
        let rag_ctx = hits
            .into_iter()
            .filter(|h| h.score >= 0.4)
            .map(|h| format!("- [{}]: {}", h.source, h.text))
            .collect::<Vec<_>>()
            .join("\n");

        if let Err(e) = self.engine.ensure_loaded(&snap.tier, false, on_status) {
            let msg = format!("Assistant model could not start: {e}");
            if let Some(cb) = on_token {
                cb(&msg);
            }
            if let Some(cb) = on_sentence {
                cb(&msg);
            }
            return msg;
        }

        let mut messages = vec![json!({
            "role": "system",
            "content": self.build_system_prompt(&snap, &rag_ctx)
        })];
        {
            let h = self.history.lock().unwrap();
            messages.extend(h.iter().cloned());
        }
        messages.push(json!({ "role": "user", "content": user_text }));

        let tools = tool_definitions();
        let mut seen_calls = HashSet::new();
        let mut final_reply = String::new();

        for round in 0..5 {
            let allow_tools = round < 3;
            match self.stream_turn(&messages, if allow_tools { Some(&tools) } else { None }, on_token, on_sentence) {
                Ok((txt, calls)) => {
                    if !calls.is_empty() {
                        let mut fresh = Vec::new();
                        for c in calls {
                            let sig = format!(
                                "{}:{}",
                                c["function"]["name"].as_str().unwrap_or(""),
                                c["function"]["arguments"].as_str().unwrap_or("")
                            );
                            if seen_calls.insert(sig) {
                                fresh.push(c);
                            }
                        }
                        if fresh.is_empty() {
                            if let Ok((summary, _)) = self.stream_turn(&messages, None, on_token, on_sentence) {
                                final_reply = summary;
                            }
                            break;
                        }
                        messages.push(json!({
                            "role": "assistant",
                            "content": if txt.is_empty() { Value::Null } else { Value::String(txt.clone()) },
                            "tool_calls": fresh
                        }));
                        for tc in fresh {
                            let fn_name = tc["function"]["name"].as_str().unwrap_or("");
                            let raw_args = tc["function"]["arguments"].as_str().unwrap_or("{}");
                            let args_val: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
                            self.actions.clear_last_media();
                            let result = self.actions.execute_tool(fn_name, &args_val);
                            let media = self.actions.take_last_media();
                            if let Some(cb) = on_action {
                                cb(&format!("{fn_name}: {result}"), media.as_deref());
                            }
                            messages.push(json!({
                                "role": "tool",
                                "tool_call_id": tc["id"].as_str().unwrap_or(fn_name),
                                "name": fn_name,
                                "content": result
                            }));
                        }
                        continue;
                    }
                    final_reply = txt;
                    break;
                }
                Err(e) => {
                    if allow_tools && (e.to_lowercase().contains("tool") || e.to_lowercase().contains("jinja")) {
                        if let Ok((txt, _)) = self.stream_turn(&messages, None, on_token, on_sentence) {
                            final_reply = txt;
                            break;
                        }
                    }
                    let err_msg = format!("Engine error: {e}");
                    if let Some(cb) = on_token {
                        cb(&err_msg);
                    }
                    if let Some(cb) = on_sentence {
                        cb(&err_msg);
                    }
                    return err_msg;
                }
            }
        }

        if final_reply.trim().is_empty() {
            final_reply = "Done.".into();
            if let Some(cb) = on_token {
                cb(&final_reply);
            }
            if let Some(cb) = on_sentence {
                cb(&final_reply);
            }
        }
        self.append_turn(user_text, &final_reply);
        final_reply
    }

    fn append_turn(&self, user: &str, assistant: &str) {
        let mut h = self.history.lock().unwrap();
        h.push(json!({ "role": "user", "content": user }));
        h.push(json!({ "role": "assistant", "content": assistant }));
        if h.len() > 18 {
            let drain_n = h.len() - 18;
            h.drain(..drain_n);
        }
    }

    fn stream_turn(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        on_token: Option<&dyn Fn(&str)>,
        on_sentence: Option<&dyn Fn(&str)>,
    ) -> Result<(String, Vec<Value>), String> {
        self.engine.touch();
        let mut payload = json!({
            "model": self.engine.active_model_id().unwrap_or_else(|| "local".into()),
            "messages": messages,
            "stream": true,
            "temperature": 0.5,
            "max_tokens": 360
        });
        if let Some(t) = tools {
            payload["tools"] = Value::Array(t.to_vec());
            payload["tool_choice"] = json!("auto");
        }

        let url = format!("{}/v1/chat/completions", self.engine.base_url());
        let resp = self
            .engine
            .client
            .post(url)
            .json(&payload)
            .send()
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().unwrap_or_default();
            return Err(format!("HTTP {status}: {body}"));
        }

        let reader = BufReader::new(resp);
        let mut think = ThinkTagFilter::new();
        let mut full_text = String::new();
        let mut pending_buf = String::new();
        let mut streamed_any = false;
        let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let sent_re = Regex::new(r"[.!?]\s+").unwrap();

        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
            let trimmed = line.trim();
            if !trimmed.starts_with("data:") {
                continue;
            }
            let data = trimmed[5..].trim();
            if data == "[DONE]" {
                break;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            let delta = &chunk["choices"][0]["delta"];

            if let Some(tc_arr) = delta["tool_calls"].as_array() {
                for tc in tc_arr {
                    let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                    let entry = tool_acc
                        .entry(idx)
                        .or_insert_with(|| (format!("call_{idx}"), String::new(), String::new()));
                    if let Some(id) = tc["id"].as_str() {
                        entry.0 = id.to_string();
                    }
                    if let Some(n) = tc["function"]["name"].as_str() {
                        entry.1.push_str(n);
                    }
                    if let Some(a) = tc["function"]["arguments"].as_str() {
                        entry.2.push_str(a);
                    }
                }
            }

            if let Some(piece) = delta["content"].as_str() {
                let clean = think.feed(piece);
                if !clean.is_empty() {
                    full_text.push_str(&clean);
                    if tool_acc.is_empty() {
                        if let Some(cb) = on_token {
                            cb(&clean);
                        }
                        if let Some(scb) = on_sentence {
                            pending_buf.push_str(&clean);
                            while let Some(m) = sent_re.find(&pending_buf) {
                                let cand = pending_buf[..m.start() + 1].trim().to_string();
                                if cand.len() < 12 {
                                    break;
                                }
                                scb(&cand);
                                streamed_any = true;
                                pending_buf = pending_buf[m.end()..].to_string();
                            }
                        }
                    }
                }
            }
        }

        let tail = think.flush();
        if !tail.is_empty() {
            full_text.push_str(&tail);
            if tool_acc.is_empty() {
                if let Some(cb) = on_token {
                    cb(&tail);
                }
                pending_buf.push_str(&tail);
            }
        }

        if tool_acc.is_empty() {
            if let Some(scb) = on_sentence {
                let rem = pending_buf.trim();
                if !rem.is_empty() {
                    scb(rem);
                } else if !streamed_any && !full_text.trim().is_empty() {
                    scb(full_text.trim());
                }
            }
        }

        self.engine.touch();
        let ordered_tools = tool_acc
            .into_values()
            .map(|(id, name, args)| {
                json!({
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": args }
                })
            })
            .collect();
        Ok((full_text.trim().to_string(), ordered_tools))
    }
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut sum = 0u64;
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                sum += dir_size_bytes(&p);
            } else if let Ok(m) = fs::metadata(&p) {
                sum += m.len();
            }
        }
    }
    sum
}
