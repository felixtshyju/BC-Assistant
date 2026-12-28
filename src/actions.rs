use crate::config::{
    load_memory, load_workflows, save_memory_fact, save_workflows, AppPaths, Settings, WorkflowEntry,
};
use crate::image_gen::LocalImageGenerator;
use crate::rag::LocalKnowledgeBase;
use crate::resources::ResourceMonitor;
use chrono::Local;
use image::{ImageBuffer, Rgba};
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use sysinfo::{ProcessRefreshKind, RefreshKind, Signal, System};
use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC, GetDIBits,
    ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, RGBQUAD, SRCCOPY,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    keybd_event, KEYEVENTF_KEYUP, VK_MEDIA_NEXT_TRACK, VK_MEDIA_PLAY_PAUSE, VK_MEDIA_PREV_TRACK,
    VK_VOLUME_DOWN, VK_VOLUME_MUTE, VK_VOLUME_UP,
};
use windows_sys::Win32::UI::Shell::ShellExecuteW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetSystemMetrics, GetWindowTextW, GetWindowThreadProcessId, IsWindowVisible,
    PostMessageW, SM_CXSCREEN, SM_CYSCREEN, SW_SHOWNORMAL, WM_CLOSE,
};
use winreg::enums::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE};
use winreg::RegKey;

const CREATE_NO_WINDOW: u32 = 0x08000000;

pub fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "open_app",
                "description": "Open an installed Windows desktop application by name.",
                "parameters": {
                    "type": "object",
                    "properties": { "app_name": { "type": "string" } },
                    "required": ["app_name"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "close_app",
                "description": "Close a running desktop application or window by app name or window title.",
                "parameters": {
                    "type": "object",
                    "properties": { "app_name": { "type": "string" } },
                    "required": ["app_name"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "open_website",
                "description": "Open a URL or search Google or YouTube in the browser.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url_or_query": { "type": "string" },
                        "site": { "type": "string", "enum": ["url", "google", "youtube"] }
                    },
                    "required": ["url_or_query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_workflow",
                "description": "Run a saved routine like streaming_setup, gaming_mode, or coding_setup.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "workflow_name": { "type": "string" },
                        "topic": { "type": "string" },
                        "make_thumbnail": { "type": "boolean" }
                    },
                    "required": ["workflow_name"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "generate_ai_image",
                "description": "Generate a custom AI image or thumbnail from a prompt.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": { "type": "string" },
                        "style": { "type": "string", "enum": ["cinematic_thumbnail", "photorealistic", "digital_art", "gaming", "none"] },
                        "overlay_title": { "type": "string" },
                        "overlay_badge": { "type": "string" }
                    },
                    "required": ["prompt"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "create_thumbnail",
                "description": "Create a quick 1280x720 graphic thumbnail card with title and subtitle.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string" },
                        "subtitle": { "type": "string" },
                        "badge": { "type": "string" },
                        "theme": { "type": "string", "enum": ["slate_blue", "cyber_neon", "fire_gaming", "clean_tech"] }
                    },
                    "required": ["title"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "take_screenshot",
                "description": "Capture a screenshot of the screen.",
                "parameters": { "type": "object", "properties": { "label": { "type": "string" } } }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "control_media",
                "description": "Control volume or media playback.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["volume_up", "volume_down", "mute", "play_pause", "next_track", "prev_track"] }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "get_system_status",
                "description": "Check CPU, RAM, GPU load, free VRAM, and current power mode.",
                "parameters": { "type": "object", "properties": {} }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_resource_mode",
                "description": "Switch resource mode between auto, eco, and performance.",
                "parameters": {
                    "type": "object",
                    "properties": { "mode": { "type": "string", "enum": ["auto", "eco", "performance"] } },
                    "required": ["mode"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "save_memory",
                "description": "Remember a user preference or fact permanently.",
                "parameters": {
                    "type": "object",
                    "properties": { "key": { "type": "string" }, "value": { "type": "string" } },
                    "required": ["key", "value"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search_knowledge",
                "description": "Search the user's saved notes and documents in knowledge/.",
                "parameters": {
                    "type": "object",
                    "properties": { "query": { "type": "string" } },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "analyze_screen",
                "description": "Capture the screen and inspect what is visible.",
                "parameters": {
                    "type": "object",
                    "properties": { "question": { "type": "string" } },
                    "required": ["question"]
                }
            }
        }),
    ]
}

fn to_wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

pub fn shell_open(target: &str) -> Result<(), String> {
    if target.starts_with("shell:") {
        Command::new("explorer.exe")
            .arg(target)
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("Failed to open Start app '{target}': {e}"))?;
        return Ok(());
    }
    let op = to_wide("open");
    let file = to_wide(target);
    let rc = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            op.as_ptr(),
            file.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    if (rc as isize) <= 32 {
        Err(format!("Windows ShellExecute failed for '{target}'"))
    } else {
        Ok(())
    }
}

fn process_aliases(key: &str) -> &'static [&'static str] {
    match key {
        "obs" | "obs studio" => &["obs64.exe", "obs32.exe"],
        "chrome" | "google chrome" => &["chrome.exe"],
        "edge" | "microsoft edge" => &["msedge.exe"],
        "discord" => &["discord.exe"],
        "spotify" => &["spotify.exe"],
        "vscode" | "vs code" | "visual studio code" => &["code.exe"],
        "notepad" => &["notepad.exe"],
        "calculator" | "calc" => &["calculatorapp.exe", "calc.exe"],
        "paint" => &["mspaint.exe"],
        "vlc" => &["vlc.exe"],
        "steam" => &["steam.exe"],
        "settings" | "windows settings" => &["systemsettings.exe"],
        "task manager" => &["taskmgr.exe"],
        "whatsapp" => &["whatsapp.exe", "whatsapp.root.exe"],
        "telegram" => &["telegram.exe"],
        "terminal" => &["windowsterminal.exe", "cmd.exe", "powershell.exe"],
        "powershell" => &["powershell.exe", "pwsh.exe"],
        "cmd" => &["cmd.exe"],
        _ => &[],
    }
}

#[derive(Clone)]
pub struct ActionExecutor {
    pub paths: AppPaths,
    pub settings: Arc<Mutex<Settings>>,
    pub resources: ResourceMonitor,
    pub knowledge: LocalKnowledgeBase,
    pub image_gen: LocalImageGenerator,
    app_index: Arc<Mutex<BTreeMap<String, String>>>,
    pub last_media_path: Arc<Mutex<Option<PathBuf>>>,
    vision_fn: Arc<Mutex<Option<Arc<dyn Fn(&Path, &str) -> String + Send + Sync>>>>,
    mode_changed_cb: Arc<Mutex<Option<Arc<dyn Fn(&str) + Send + Sync>>>>,
}

impl ActionExecutor {
    pub fn new(
        paths: AppPaths,
        settings: Arc<Mutex<Settings>>,
        resources: ResourceMonitor,
        knowledge: LocalKnowledgeBase,
        image_gen: LocalImageGenerator,
    ) -> Self {
        let exec = Self {
            paths,
            settings,
            resources,
            knowledge,
            image_gen,
            app_index: Arc::new(Mutex::new(BTreeMap::new())),
            last_media_path: Arc::new(Mutex::new(None)),
            vision_fn: Arc::new(Mutex::new(None)),
            mode_changed_cb: Arc::new(Mutex::new(None)),
        };
        exec.refresh_app_index();
        exec
    }

    pub fn set_vision_fn<F>(&self, f: F)
    where
        F: Fn(&Path, &str) -> String + Send + Sync + 'static,
    {
        *self.vision_fn.lock().unwrap() = Some(Arc::new(f));
    }

    pub fn set_mode_changed_cb<F>(&self, f: F)
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        *self.mode_changed_cb.lock().unwrap() = Some(Arc::new(f));
    }

    pub fn take_last_media(&self) -> Option<PathBuf> {
        self.last_media_path.lock().unwrap().take()
    }

    pub fn clear_last_media(&self) {
        *self.last_media_path.lock().unwrap() = None;
    }

    pub fn refresh_app_index(&self) -> usize {
        let mut idx = BTreeMap::new();
        for (k, v) in [
            ("notepad", "notepad.exe"),
            ("calculator", "calc.exe"),
            ("calc", "calc.exe"),
            ("paint", "mspaint.exe"),
            ("explorer", "explorer.exe"),
            ("file explorer", "explorer.exe"),
            ("task manager", "taskmgr.exe"),
            ("command prompt", "cmd.exe"),
            ("cmd", "cmd.exe"),
            ("powershell", "powershell.exe"),
            ("settings", "ms-settings:"),
            ("windows settings", "ms-settings:"),
            ("control panel", "control.exe"),
        ] {
            idx.insert(k.to_string(), v.to_string());
        }

        // Scan Registry App Paths
        for hive in [HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER] {
            if let Ok(root) = RegKey::predef(hive).open_subkey(r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths") {
                for sub_name in root.enum_keys().flatten() {
                    if let Ok(sub) = root.open_subkey(&sub_name) {
                        if let Ok(exe_path) = sub.get_value::<String, _>("") {
                            let clean = exe_path.trim_matches('"').to_string();
                            if Path::new(&clean).exists() {
                                let stem = Path::new(&sub_name)
                                    .file_stem()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or(&sub_name)
                                    .to_lowercase();
                                idx.entry(stem).or_insert(clean);
                            }
                        }
                    }
                }
            }
        }

        // Scan Start Menu & Desktop shortcuts
        let mut dirs = Vec::new();
        if let Ok(pd) = env::var("ProgramData") {
            dirs.push(PathBuf::from(pd).join(r"Microsoft\Windows\Start Menu\Programs"));
        }
        if let Ok(ad) = env::var("AppData") {
            dirs.push(PathBuf::from(ad).join(r"Microsoft\Windows\Start Menu\Programs"));
        }
        if let Ok(up) = env::var("UserProfile") {
            dirs.push(PathBuf::from(up).join("Desktop"));
        }
        for dir in dirs {
            collect_shortcuts(&dir, &mut idx);
        }

        // Index Windows Store / Start Apps cleanly (WhatsApp, Calculator, Camera, Terminal, etc.)
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "Get-StartApps | ForEach-Object { \"$($_.Name)`t$($_.AppID)\" }",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    if let Some((name, app_id)) = line.split_once('\t') {
                        let key = name.trim().to_lowercase();
                        let app_id = app_id.trim();
                        if key.is_empty()
                            || app_id.is_empty()
                            || key.contains("uninstall")
                            || app_id.starts_with("microsoft-edge:http")
                        {
                            continue;
                        }
                        let target = if app_id.contains("://") {
                            app_id.to_string()
                        } else {
                            format!("shell:AppsFolder\\{app_id}")
                        };
                        idx.entry(key).or_insert(target);
                    }
                }
            }
        }

        let len = idx.len();
        *self.app_index.lock().unwrap() = idx;
        len
    }

    pub fn list_app_names(&self) -> Vec<String> {
        self.app_index.lock().unwrap().keys().cloned().collect()
    }

    fn resolve_app_target(&self, app_name: &str) -> Option<(String, String)> {
        let wf = load_workflows(&self.paths);
        let raw = app_name.trim();
        let mut canonical = raw.to_string();
        for (k, v) in &wf.app_aliases {
            if k.eq_ignore_ascii_case(raw) {
                canonical = v.clone();
                break;
            }
        }
        let key = canonical.to_lowercase();
        let idx = self.app_index.lock().unwrap();

        if let Some(target) = idx.get(&key) {
            return Some((target.clone(), canonical));
        }
        if key.starts_with("ms-") || key.ends_with(".exe") {
            return Some((canonical.clone(), canonical));
        }
        let mut subs: Vec<(&String, &String)> = idx
            .iter()
            .filter(|(k, _)| k.contains(&key) || key.contains(k.as_str()))
            .collect();
        subs.sort_by_key(|(k, _)| k.len());
        if let Some((k, v)) = subs.first() {
            return Some(((*v).clone(), (*k).clone()));
        }
        None
    }

    pub fn open_app(&self, app_name: &str) -> String {
        let resolved = self.resolve_app_target(app_name).or_else(|| {
            self.refresh_app_index();
            self.resolve_app_target(app_name)
        });
        let Some((target, display)) = resolved else {
            return format!("I could not find {app_name} installed on this laptop.");
        };
        match shell_open(&target) {
            Ok(_) => format!("Opened {display}."),
            Err(e) => format!("Could not open {display}: {e}"),
        }
    }

    pub fn close_app(&self, app_name: &str) -> String {
        let raw = app_name.trim();
        let re_noise = Regex::new(r"\b(app|application|program|window|the)\b").unwrap();
        let raw_lower = raw.to_lowercase();
        let cleaned = re_noise.replace_all(&raw_lower, " ");
        let key = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
        if key.is_empty() {
            return "Please specify which app to close.".into();
        }

        let wf = load_workflows(&self.paths);
        let mut canonical = key.clone();
        for (k, v) in &wf.app_aliases {
            if k.eq_ignore_ascii_case(&key) {
                canonical = v.to_lowercase();
                break;
            }
        }

        let mut exe_candidates: BTreeSet<String> = BTreeSet::new();
        for k in [&key, &canonical] {
            for &alias in process_aliases(k.as_str()) {
                exe_candidates.insert(alias.to_string());
            }
        }
        exe_candidates.insert(if key.ends_with(".exe") { key.clone() } else { format!("{key}.exe") });
        exe_candidates.insert(format!("{}.exe", key.replace(' ', "")));
        if let Some((target, _)) = self.resolve_app_target(&key) {
            if target.to_lowercase().ends_with(".exe") {
                if let Some(fname) = Path::new(&target).file_name() {
                    exe_candidates.insert(fname.to_string_lossy().to_lowercase());
                }
            }
        }

        let mut sys = System::new_with_specifics(
            RefreshKind::nothing().with_processes(ProcessRefreshKind::nothing()),
        );
        sys.refresh_processes_specifics(sysinfo::ProcessesToUpdate::All, true, ProcessRefreshKind::nothing());

        struct EnumCtx {
            key: String,
            canonical: String,
            exe_candidates: BTreeSet<String>,
            pid_names: std::collections::HashMap<u32, String>,
            closed_windows: usize,
            matched_pids: BTreeSet<u32>,
        }

        let mut pid_names = std::collections::HashMap::new();
        for (pid, p) in sys.processes() {
            pid_names.insert(pid.as_u32(), p.name().to_string_lossy().to_lowercase());
        }

        let mut ctx = EnumCtx {
            key: key.clone(),
            canonical,
            exe_candidates: exe_candidates.clone(),
            pid_names,
            closed_windows: 0,
            matched_pids: BTreeSet::new(),
        };

        unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let ctx = &mut *(lparam as *mut EnumCtx);
            if IsWindowVisible(hwnd) == 0 {
                return 1;
            }
            let mut buf = [0u16; 256];
            let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if len <= 0 {
                return 1;
            }
            let title = String::from_utf16_lossy(&buf[..len as usize]).to_lowercase();
            let mut pid: u32 = 0;
            GetWindowThreadProcessId(hwnd, &mut pid);
            let proc_name = ctx.pid_names.get(&pid).cloned().unwrap_or_default();

            let title_match = title.contains(&ctx.key) || title.contains(&ctx.canonical);
            let compact_key = ctx.key.replace(' ', "");
            let proc_match = ctx.exe_candidates.contains(&proc_name)
                || (compact_key.len() >= 3 && proc_name.trim_end_matches(".exe").contains(&compact_key));

            if title_match || proc_match {
                if proc_name == "explorer.exe" && (title == "program manager" || title.is_empty()) {
                    return 1;
                }
                PostMessageW(hwnd, WM_CLOSE, 0, 0);
                ctx.closed_windows += 1;
                if proc_name != "explorer.exe" && pid != 0 {
                    ctx.matched_pids.insert(pid);
                }
            }
            1
        }

        unsafe {
            EnumWindows(Some(enum_cb), (&mut ctx as *mut EnumCtx) as LPARAM);
        }

        let compact_key = key.replace(' ', "");
        for (pid, p) in sys.processes() {
            let pname = p.name().to_string_lossy().to_lowercase();
            if pname == "explorer.exe" {
                continue;
            }
            if exe_candidates.contains(&pname)
                || (compact_key.len() >= 3 && pname.trim_end_matches(".exe").contains(&compact_key))
            {
                ctx.matched_pids.insert(pid.as_u32());
            }
        }

        if ctx.matched_pids.is_empty() && ctx.closed_windows == 0 {
            return format!("{raw} does not appear to be running.");
        }

        if ctx.closed_windows > 0 {
            std::thread::sleep(Duration::from_millis(500));
        }

        sys.refresh_processes_specifics(sysinfo::ProcessesToUpdate::All, true, ProcessRefreshKind::nothing());
        for pid_u32 in ctx.matched_pids {
            let spid = sysinfo::Pid::from_u32(pid_u32);
            if let Some(proc_ref) = sys.process(spid) {
                if proc_ref.kill_with(Signal::Term).is_none() {
                    proc_ref.kill();
                }
            }
        }
        std::thread::sleep(Duration::from_millis(250));
        sys.refresh_processes_specifics(sysinfo::ProcessesToUpdate::All, true, ProcessRefreshKind::nothing());
        // Force kill any remaining stubborn processes
        for (pid, p) in sys.processes() {
            let pname = p.name().to_string_lossy().to_lowercase();
            if pname != "explorer.exe" && exe_candidates.contains(&pname) {
                let _ = pid;
                p.kill();
            }
        }

        format!("Closed {raw}.")
    }

    pub fn open_website(&self, url_or_query: &str, site: &str) -> String {
        let val = url_or_query.trim();
        let (url, label) = match site.trim().to_lowercase().as_str() {
            "youtube" => (
                format!("https://www.youtube.com/results?search_query={}", url_encode(val)),
                format!("YouTube search for {val}"),
            ),
            "google" => (
                format!("https://www.google.com/search?q={}", url_encode(val)),
                format!("Google search for {val}"),
            ),
            _ if val.contains(' ') && !val.contains('.') => (
                format!("https://www.google.com/search?q={}", url_encode(val)),
                format!("Google search for {val}"),
            ),
            _ => {
                let u = if val.starts_with("http://") || val.starts_with("https://") {
                    val.to_string()
                } else {
                    format!("https://{val}")
                };
                (u.clone(), u)
            }
        };
        match shell_open(&url) {
            Ok(_) => format!("Opened {label}."),
            Err(e) => format!("Could not open {label}: {e}"),
        }
    }

    pub fn take_screenshot(&self, label: &str) -> String {
        let _ = fs::create_dir_all(&self.paths.screenshots_dir);
        let safe: String = label
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let safe = if safe.is_empty() { "screen".into() } else { safe };
        let ts = Local::now().format("%Y%m%d_%H%M%S");
        let out_path = self.paths.screenshots_dir.join(format!("{safe}_{ts}.png"));

        match capture_primary_screen_png(&out_path) {
            Ok(_) => {
                *self.last_media_path.lock().unwrap() = Some(out_path.clone());
                format!("Saved screenshot to {}.", out_path.file_name().unwrap().to_string_lossy())
            }
            Err(e) => format!("Could not capture screenshot: {e}"),
        }
    }

    pub fn control_media(&self, action: &str) -> String {
        let (vk, reps, msg) = match action.trim().to_lowercase().as_str() {
            "mute" | "unmute" => (VK_VOLUME_MUTE, 1, "Audio mute toggled."),
            "volume_up" => (VK_VOLUME_UP, 5, "Volume increased."),
            "volume_down" => (VK_VOLUME_DOWN, 5, "Volume decreased."),
            "play_pause" | "pause" | "play" => (VK_MEDIA_PLAY_PAUSE, 1, "Media play/pause toggled."),
            "next_track" => (VK_MEDIA_NEXT_TRACK, 1, "Skipped to next track."),
            "prev_track" => (VK_MEDIA_PREV_TRACK, 1, "Returned to previous track."),
            other => return format!("Unknown media action '{other}'."),
        };
        unsafe {
            for _ in 0..reps {
                keybd_event(vk as u8, 0, 0, 0);
                keybd_event(vk as u8, 0, KEYEVENTF_KEYUP, 0);
                std::thread::sleep(Duration::from_millis(25));
            }
        }
        msg.to_string()
    }

    pub fn set_resource_mode(&self, mode: &str) -> String {
        match self.resources.set_mode(mode) {
            Ok(new_mode) => {
                if let Some(cb) = self.mode_changed_cb.lock().unwrap().as_ref() {
                    cb(&new_mode);
                }
                format!("Resource mode switched to {new_mode}.")
            }
            Err(e) => e,
        }
    }

    pub fn run_workflow(&self, workflow_name: &str, topic: &str, make_thumbnail: bool) -> String {
        let cfg = load_workflows(&self.paths);
        let norm_req = workflow_name.trim().to_lowercase().replace(' ', "_");
        let matched = cfg
            .workflows
            .keys()
            .find(|k| *k == &norm_req || k.to_lowercase().contains(&norm_req) || norm_req.contains(&k.to_lowercase()))
            .cloned();

        let Some(key) = matched else {
            return format!("No routine named '{workflow_name}' found.");
        };
        let wf = cfg.workflows.get(&key).cloned().unwrap_or_default();
        let mut reports = Vec::new();

        if wf.eco_mode {
            reports.push(self.set_resource_mode("eco"));
        }
        for app in &wf.apps {
            reports.push(self.open_app(app));
        }
        for url in &wf.urls {
            reports.push(self.open_website(url, "url"));
        }

        if make_thumbnail || !topic.trim().is_empty() {
            let title = if topic.trim().is_empty() {
                if wf.thumbnail_default_title.is_empty() {
                    "LIVE STREAM".to_string()
                } else {
                    wf.thumbnail_default_title.clone()
                }
            } else {
                topic.trim().to_string()
            };
            if self.image_gen.is_ready() {
                match self.image_gen.generate(&format!("{title}, dramatic studio scene"), "cinematic_thumbnail", 1280, 720, 8, &title, "LIVE") {
                    Ok((msg, p)) => {
                        *self.last_media_path.lock().unwrap() = Some(p);
                        reports.push(msg);
                    }
                    Err(e) => reports.push(e),
                }
            } else if let Ok((msg, p)) = self.image_gen.create_quick_thumbnail(&title, &wf.thumbnail_default_subtitle, "LIVE STREAM", "slate_blue") {
                *self.last_media_path.lock().unwrap() = Some(p);
                reports.push(msg);
            }
        }

        format!("Routine {} completed. {}", key.replace('_', " "), reports.join(" "))
    }

    pub fn save_workflow(&self, name: &str, apps: Vec<String>, urls: Vec<String>, eco_mode: bool) -> String {
        let slug: String = name
            .trim()
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>()
            .trim_matches('_')
            .to_string();
        if slug.is_empty() {
            return "Please provide a valid routine name.".into();
        }
        let mut cfg = load_workflows(&self.paths);
        cfg.workflows.insert(
            slug.clone(),
            WorkflowEntry {
                description: format!("Custom routine {name}"),
                eco_mode,
                apps: apps.clone(),
                urls,
                ..Default::default()
            },
        );
        let _ = save_workflows(&self.paths, &cfg);
        format!("Saved routine '{slug}' with {} apps.", apps.len())
    }

    pub fn analyze_screen(&self, question: &str) -> String {
        let shot_msg = self.take_screenshot("vision");
        let path_opt = self.last_media_path.lock().unwrap().clone();
        let Some(img_path) = path_opt else {
            return shot_msg;
        };
        if let Some(vfn) = self.vision_fn.lock().unwrap().as_ref() {
            return vfn(&img_path, question);
        }
        format!("{shot_msg} Local vision model not active.")
    }

    pub fn execute_tool(&self, name: &str, args: &Value) -> String {
        let get_s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        match name {
            "open_app" => self.open_app(&get_s("app_name")),
            "close_app" => self.close_app(&get_s("app_name")),
            "open_website" => self.open_website(&get_s("url_or_query"), &get_s("site")),
            "run_workflow" => {
                let make_t = args.get("make_thumbnail").and_then(|v| v.as_bool()).unwrap_or(false);
                self.run_workflow(&get_s("workflow_name"), &get_s("topic"), make_t)
            }
            "generate_ai_image" => {
                let style = args.get("style").and_then(|v| v.as_str()).unwrap_or("cinematic_thumbnail");
                match self.image_gen.generate(
                    &get_s("prompt"),
                    style,
                    1280,
                    720,
                    8,
                    &get_s("overlay_title"),
                    &get_s("overlay_badge"),
                ) {
                    Ok((msg, p)) => {
                        *self.last_media_path.lock().unwrap() = Some(p);
                        msg
                    }
                    Err(e) => e,
                }
            }
            "create_thumbnail" => {
                let badge = args.get("badge").and_then(|v| v.as_str()).unwrap_or("LIVE STREAM");
                let theme = args.get("theme").and_then(|v| v.as_str()).unwrap_or("slate_blue");
                match self.image_gen.create_quick_thumbnail(&get_s("title"), &get_s("subtitle"), badge, theme) {
                    Ok((msg, p)) => {
                        *self.last_media_path.lock().unwrap() = Some(p);
                        msg
                    }
                    Err(e) => e,
                }
            }
            "take_screenshot" => {
                let lbl = args.get("label").and_then(|v| v.as_str()).unwrap_or("screen");
                self.take_screenshot(lbl)
            }
            "control_media" => self.control_media(&get_s("action")),
            "get_system_status" => self.resources.format_summary(true),
            "set_resource_mode" => self.set_resource_mode(&get_s("mode")),
            "save_memory" => {
                let k = get_s("key");
                let v = get_s("value");
                let _ = save_memory_fact(&self.paths, &k, &v);
                format!("Remembered that {k} is {v}.")
            }
            "search_knowledge" => {
                let hits = self.knowledge.search(&get_s("query"), 3);
                if hits.is_empty() {
                    "No matching notes were found.".into()
                } else {
                    hits.into_iter()
                        .map(|h| format!("[{}] {}", h.source, h.text))
                        .collect::<Vec<_>>()
                        .join("\n")
                }
            }
            "analyze_screen" => {
                let q = args.get("question").and_then(|v| v.as_str()).unwrap_or("What is on my screen?");
                self.analyze_screen(q)
            }
            _ => format!("Unknown tool: {name}"),
        }
    }

    pub fn try_fast_command(&self, text: &str) -> Option<String> {
        let low = text
            .trim()
            .to_lowercase()
            .trim_end_matches(&[' ', '.', '!', '?'][..])
            .to_string();
        let re_prefix = Regex::new(
            r"^(?:(?:please|can you|could you|would you|hey|hi|ok|okay|bc|b\.?c\.?)[,\s]+)+",
        )
        .unwrap();
        let re_suffix = Regex::new(r"[,\s]+(?:now|right now|please|for me)$").unwrap();
        let clean = re_prefix.replace(&low, "");
        let clean = re_suffix.replace(&clean, "").trim().to_string();

        let re_open = Regex::new(r"^(?:open|launch|start|run)\s+(?:the\s+|my\s+)?([a-z0-9 ._-]{2,40})$").unwrap();
        if let Some(c) = re_open.captures(&clean) {
            if !clean.contains(" and ")
                && !clean.contains(" then ")
                && !clean.contains(" thumbnail")
                && !clean.contains(" setup")
                && !clean.contains("routine")
                && !clean.contains("workflow")
            {
                let re_tail = Regex::new(r"\s+(?:app|application|program|browser|website)$").unwrap();
                let target = re_tail.replace(c.get(1)?.as_str().trim(), "").trim().to_string();
                match target.as_str() {
                    "youtube" => return Some(self.open_website("https://www.youtube.com", "url")),
                    "google" => return Some(self.open_website("https://www.google.com", "url")),
                    "gmail" => return Some(self.open_website("https://mail.google.com", "url")),
                    "github" => return Some(self.open_website("https://github.com", "url")),
                    "chatgpt" => return Some(self.open_website("https://chatgpt.com", "url")),
                    "whatsapp" => {
                        let res = self.open_app("whatsapp");
                        if !res.contains("could not find") {
                            return Some(res);
                        }
                        return Some(self.open_website("https://web.whatsapp.com", "url"));
                    }
                    _ => {}
                }
                if target.contains('.') && !target.contains(' ') && !target.ends_with(".exe") {
                    return Some(self.open_website(&target, "url"));
                }
                return Some(self.open_app(&target));
            }
        }

        let re_close = Regex::new(r"^(?:close|quit|exit|kill|stop|turn off)\s+(?:the\s+|my\s+)?([a-z0-9 ._-]{2,40})$").unwrap();
        if let Some(c) = re_close.captures(&clean) {
            if !clean.contains(" and ") {
                let re_tail = Regex::new(r"\s+(?:app|application|program|browser|window)$").unwrap();
                let target = re_tail.replace(c.get(1)?.as_str().trim(), "").trim().to_string();
                return Some(self.close_app(&target));
            }
        }

        match clean.as_str() {
            "mute" | "mute volume" | "mute audio" => return Some(self.control_media("mute")),
            "unmute" | "unmute volume" => return Some(self.control_media("unmute")),
            "volume up" | "increase volume" | "louder" => return Some(self.control_media("volume_up")),
            "volume down" | "decrease volume" | "quieter" | "lower volume" => return Some(self.control_media("volume_down")),
            "pause" | "pause music" | "play music" | "resume music" | "play pause" => return Some(self.control_media("play_pause")),
            "next song" | "next track" | "skip song" => return Some(self.control_media("next_track")),
            "previous song" | "previous track" => return Some(self.control_media("prev_track")),
            "system status" | "check system" | "resource status" | "check resources" => return Some(self.resources.format_summary(true)),
            "take screenshot" | "take a screenshot" | "screenshot" => return Some(self.take_screenshot("screen")),
            "prepare streaming setup" | "prepare a streaming setup" | "streaming setup" | "start streaming setup" => {
                return Some(self.run_workflow("streaming_setup", "", false))
            }
            _ => {}
        }

        if clean.contains("eco mode") || clean.contains("power saver") || clean.contains("save resources") {
            return Some(self.set_resource_mode("eco"));
        }
        if clean.contains("performance mode") || clean.contains("balanced mode") {
            return Some(self.set_resource_mode("performance"));
        }
        if clean.contains("auto mode") || clean.contains("automatic resource mode") {
            return Some(self.set_resource_mode("auto"));
        }
        None
    }

    pub fn describe_memory(&self) -> String {
        let mem = load_memory(&self.paths);
        if mem.facts.is_empty() {
            "None saved yet.".into()
        } else {
            mem.facts
                .iter()
                .map(|(k, v)| format!("{k}: {v}"))
                .collect::<Vec<_>>()
                .join("; ")
        }
    }

    pub fn create_desktop_shortcut(&self) -> Result<PathBuf, String> {
        let desktop = PathBuf::from(env::var("UserProfile").unwrap_or_else(|_| ".".into())).join("Desktop");
        let lnk = desktop.join("BC Assistant.lnk");
        let exe = env::current_exe().unwrap_or_else(|_| self.paths.base_dir.join("BC Assistant.exe"));
        let ico = self.paths.ui_dir.join("bc_icon.ico");
        let ps = r#"
$ws = New-Object -ComObject WScript.Shell
$s = $ws.CreateShortcut($env:BC_LNK_PATH)
$s.TargetPath = $env:BC_LNK_TARGET
$s.WorkingDirectory = $env:BC_LNK_WORKDIR
$s.IconLocation = "$($env:BC_LNK_ICON),0"
$s.Description = "BC Assistant"
$s.Save()
Add-Type -TypeDefinition '
using System;
using System.Runtime.InteropServices;
public class ShellRefresh {
    [DllImport("shell32.dll")]
    public static extern void SHChangeNotify(int wEventId, int uFlags, IntPtr dwItem1, IntPtr dwItem2);
}'
[ShellRefresh]::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)
"#;
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", ps])
            .env("BC_LNK_PATH", &lnk)
            .env("BC_LNK_TARGET", &exe)
            .env("BC_LNK_WORKDIR", &self.paths.base_dir)
            .env("BC_LNK_ICON", &ico)
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| e.to_string())?;
        if out.status.success() {
            Ok(lnk)
        } else {
            Err("Shortcut creation failed".into())
        }
    }
}

fn collect_shortcuts(dir: &Path, idx: &mut BTreeMap<String, String>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_shortcuts(&p, idx);
        } else if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
            let ext_low = ext.to_lowercase();
            if matches!(ext_low.as_str(), "lnk" | "url" | "exe") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    let key = stem.trim().to_lowercase();
                    if !key.is_empty()
                        && !key.contains("uninstall")
                        && !key.contains("readme")
                        && !key.contains("help")
                    {
                        idx.entry(key).or_insert_with(|| p.to_string_lossy().to_string());
                    }
                }
            }
        }
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(*b as char),
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

fn capture_primary_screen_png(dest: &Path) -> Result<(), String> {
    unsafe {
        let w = GetSystemMetrics(SM_CXSCREEN);
        let h = GetSystemMetrics(SM_CYSCREEN);
        if w <= 0 || h <= 0 {
            return Err("Invalid screen dimensions".into());
        }
        let h_screen = GetDC(std::ptr::null_mut());
        let h_dc = CreateCompatibleDC(h_screen);
        let h_bmp = CreateCompatibleBitmap(h_screen, w, h);
        let old = SelectObject(h_dc, h_bmp);
        BitBlt(h_dc, 0, 0, w, h, h_screen, 0, 0, SRCCOPY);

        let mut bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [RGBQUAD {
                rgbBlue: 0,
                rgbGreen: 0,
                rgbRed: 0,
                rgbReserved: 0,
            }; 1],
        };

        let mut bgra = vec![0u8; (w * h * 4) as usize];
        GetDIBits(
            h_dc,
            h_bmp,
            0,
            h as u32,
            bgra.as_mut_ptr() as *mut _,
            &mut bmi,
            DIB_RGB_COLORS,
        );

        SelectObject(h_dc, old);
        DeleteObject(h_bmp);
        DeleteDC(h_dc);
        ReleaseDC(std::ptr::null_mut(), h_screen);

        for px in bgra.chunks_exact_mut(4) {
            px.swap(0, 2); // BGRA -> RGBA
            px[3] = 255;
        }
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_raw(w as u32, h as u32, bgra).ok_or("Buffer mismatch")?;
        img.save(dest).map_err(|e| e.to_string())
    }
}
