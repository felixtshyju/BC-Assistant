#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod actions;
mod audio;
mod config;
mod image_gen;
mod llm;
mod rag;
mod resources;
mod stt;
mod tray;
mod tts;
mod web_server;

use actions::{shell_open, ActionExecutor};
use audio::{play_soft_chime, AudioCapture};
use config::{load_settings, AppPaths};
use image_gen::LocalImageGenerator;
use llm::{AssistantBrain, LocalLlmEngine};
use rag::LocalKnowledgeBase;
use resources::ResourceMonitor;
use serde_json::json;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use stt::{classify_wake_sleep, WakeSleepIntent, WhisperStt};
use tray::TrayEvent;
use tts::VoiceSpeaker;
use web_server::{start_web_server, AppCommand, AssistantStatus, SharedUiBridge, UiUpdate};
use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetWindowTextW, IsWindowVisible, LoadImageW, PostMessageW, SendMessageW,
    SetForegroundWindow, ShowWindow, ICON_BIG, ICON_SMALL, IMAGE_ICON, LR_DEFAULTSIZE,
    LR_LOADFROMFILE, SW_RESTORE, WM_CLOSE, WM_SETICON,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let paths = AppPaths::discover();
    let settings = Arc::new(Mutex::new(load_settings(&paths)));
    let resources = ResourceMonitor::new(settings.lock().unwrap().clone());
    let engine = LocalLlmEngine::new(paths.clone(), Arc::clone(&settings));
    let knowledge = LocalKnowledgeBase::new(paths.knowledge_dir.clone());

    let eng_for_img = engine.clone();
    let image_gen = LocalImageGenerator::new(paths.clone(), Some(Arc::new(move || eng_for_img.stop())));
    let actions = ActionExecutor::new(
        paths.clone(),
        Arc::clone(&settings),
        resources.clone(),
        knowledge.clone(),
        image_gen.clone(),
    );
    let brain = Arc::new(AssistantBrain::new(
        paths.clone(),
        Arc::clone(&settings),
        resources.clone(),
        actions.clone(),
        engine.clone(),
    ));
    let stt = Arc::new(WhisperStt::new(paths.clone(), Arc::clone(&settings)));

    if args.iter().any(|a| a == "--check") {
        println!("=== BC Assistant (Rust) Diagnostics ===");
        println!("Hardware: {}", resources.format_summary(true));
        println!("Indexed apps: {}", actions.list_app_names().len());
        println!("Knowledge sections: {}", knowledge.chunk_count());
        println!("LLM engine ready: {}", engine.is_embedded_installed());
        println!(
            "LLM models: {:?}",
            engine.discover_models().iter().map(|m| &m.name).collect::<Vec<_>>()
        );
        println!("Whisper STT ready: {}", stt.is_ready());
        println!("Image Studio ready: {}", image_gen.is_ready());
        let st = engine.storage_summary(true);
        println!("Storage: {:.2} / {:.0} GB", st.used_gb, st.budget_gb);
        return;
    }

    let (ui_tx, ui_rx) = mpsc::channel::<UiUpdate>();
    let (cmd_tx, cmd_rx) = mpsc::channel::<AppCommand>();
    let (tray_tx, tray_rx) = mpsc::channel();

    let status_ui = ui_tx.clone();
    let speaker = Arc::new(VoiceSpeaker::new(
        paths.clone(),
        Arc::clone(&settings),
        Some(Arc::new(move |speaking| {
            let _ = status_ui.send(UiUpdate::Status(if speaking {
                AssistantStatus::Speaking
            } else {
                AssistantStatus::Listening
            }));
        })),
    ));

    let bridge = Arc::new(SharedUiBridge {
        paths: paths.clone(),
        settings: Arc::clone(&settings),
        engine: engine.clone(),
        actions: actions.clone(),
        cmd_tx: cmd_tx.clone(),
        status: Mutex::new(AssistantStatus::Standby),
        mic_level: Arc::new(AtomicU32::new(0)),
        tts_level: Arc::clone(&speaker.tts_level),
        mic_paused: Arc::new(AtomicBool::new(false)),
        telemetry: Mutex::new(Some(resources.snapshot(true))),
        storage: Mutex::new(Some(engine.storage_summary(true))),
        active_model: Mutex::new(None),
        history: Mutex::new(Vec::new()),
        streaming_idx: Mutex::new(None),
        sse_clients: Mutex::new(Vec::new()),
    });

    let stop_all = Arc::new(AtomicBool::new(false));
    let awake_flag = Arc::new(AtomicBool::new(settings.lock().unwrap().start_awake));
    let last_interaction = Arc::new(Mutex::new(Instant::now()));

    let eng_mode_cb = engine.clone();
    let stt_mode_cb = Arc::clone(&stt);
    actions.set_mode_changed_cb(move |mode| {
        if mode == "eco" {
            eng_mode_cb.stop();
            stt_mode_cb.stop();
        }
    });

    // Apply UI updates -> SSE bridge immediately
    {
        let b_u = Arc::clone(&bridge);
        std::thread::spawn(move || {
            while let Ok(upd) = ui_rx.recv() {
                b_u.apply_ui_update(upd);
            }
        });
    }

    // Background telemetry + idle VRAM auto-release loop
    {
        let bridge_t = Arc::clone(&bridge);
        let res_t = resources.clone();
        let eng_t = engine.clone();
        let set_t = Arc::clone(&settings);
        let stop_t = Arc::clone(&stop_all);
        let stt_t = Arc::clone(&stt);
        let awake_t = Arc::clone(&awake_flag);
        let last_t = Arc::clone(&last_interaction);
        let ui_t = ui_tx.clone();
        std::thread::spawn(move || {
            while !stop_t.load(Ordering::Relaxed) {
                let (idle_unload, idle_sleep) = {
                    let s = set_t.lock().unwrap();
                    (s.engine.idle_unload_seconds, s.idle_sleep_seconds)
                };
                if idle_unload > 0
                    && eng_t.is_running()
                    && !eng_t.is_starting()
                    && eng_t.idle_seconds() >= idle_unload
                {
                    eng_t.stop();
                }
                if awake_t.load(Ordering::Relaxed) && idle_sleep > 0 {
                    let elapsed = last_t.lock().unwrap().elapsed().as_secs();
                    if elapsed >= idle_sleep {
                        awake_t.store(false, Ordering::Relaxed);
                        eng_t.stop();
                        stt_t.stop();
                        let _ = ui_t.send(UiUpdate::Status(AssistantStatus::Standby));
                    }
                }
                let snap = res_t.snapshot(false);
                *bridge_t.telemetry.lock().unwrap() = Some(snap);
                *bridge_t.active_model.lock().unwrap() = eng_t.active_model_id();
                *bridge_t.storage.lock().unwrap() = Some(eng_t.storage_summary(false));
                let tel = bridge_t.telemetry_json();
                bridge_t.broadcast(json!({ "type": "telemetry", "data": tel }));
                std::thread::sleep(Duration::from_secs(3));
            }
        });
    }

    // Command + chat worker thread
    {
        let brain_c = Arc::clone(&brain);
        let actions_c = actions.clone();
        let speaker_c = Arc::clone(&speaker);
        let stt_c = Arc::clone(&stt);
        let eng_c = engine.clone();
        let ui_c = ui_tx.clone();
        let bridge_c = Arc::clone(&bridge);
        let stop_c = Arc::clone(&stop_all);
        let awake_c = Arc::clone(&awake_flag);
        let last_c = Arc::clone(&last_interaction);
        let set_c = Arc::clone(&settings);
        let res_c = resources.clone();
        std::thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    AppCommand::Wake => {
                        awake_c.store(true, Ordering::Relaxed);
                        *last_c.lock().unwrap() = Instant::now();
                        let _ = ui_c.send(UiUpdate::Status(AssistantStatus::Listening));
                        play_soft_chime(true);
                        let msg = "I'm listening. How can I help?";
                        let _ = ui_c.send(UiUpdate::AssistantDone(msg.into(), None));
                        speaker_c.speak(msg);
                    }
                    AppCommand::Sleep => {
                        awake_c.store(false, Ordering::Relaxed);
                        eng_c.stop();
                        stt_c.stop();
                        let _ = ui_c.send(UiUpdate::Status(AssistantStatus::Standby));
                        play_soft_chime(false);
                    }
                    AppCommand::InterruptSpeech => {
                        speaker_c.stop();
                        let st = if awake_c.load(Ordering::Relaxed) {
                            AssistantStatus::Listening
                        } else {
                            AssistantStatus::Standby
                        };
                        let _ = ui_c.send(UiUpdate::Status(st));
                    }
                    AppCommand::ToggleMic => {
                        let prev = bridge_c.mic_paused.fetch_xor(true, Ordering::Relaxed);
                        let paused_now = !prev;
                        bridge_c.broadcast(json!({ "type": "mic", "paused": paused_now }));
                        let _ = ui_c.send(UiUpdate::SystemNote(
                            if paused_now { "Microphone muted." } else { "Microphone active." }.into(),
                        ));
                    }
                    AppCommand::SetResourceMode(m) => {
                        let msg = actions_c.set_resource_mode(&m);
                        *bridge_c.telemetry.lock().unwrap() = Some(res_c.snapshot(true));
                        let tel = bridge_c.telemetry_json();
                        bridge_c.broadcast(json!({ "type": "telemetry", "data": tel }));
                        let _ = ui_c.send(UiUpdate::SystemNote(msg));
                    }
                    AppCommand::SendText(txt) => {
                        let s_copy = set_c.lock().unwrap().clone();
                        match classify_wake_sleep(&txt, &s_copy) {
                            WakeSleepIntent::Sleep => {
                                awake_c.store(false, Ordering::Relaxed);
                                eng_c.stop();
                                stt_c.stop();
                                let _ = ui_c.send(UiUpdate::Status(AssistantStatus::Standby));
                                let _ = ui_c.send(UiUpdate::AssistantDone("Going to standby.".into(), None));
                                continue;
                            }
                            WakeSleepIntent::Wake(rem) if rem.is_empty() => {
                                awake_c.store(true, Ordering::Relaxed);
                                *last_c.lock().unwrap() = Instant::now();
                                let _ = ui_c.send(UiUpdate::Status(AssistantStatus::Listening));
                                let msg = "I'm listening. How can I help?";
                                let _ = ui_c.send(UiUpdate::AssistantDone(msg.into(), None));
                                speaker_c.speak(msg);
                                continue;
                            }
                            _ => {}
                        }
                        handle_prompt(&txt, &brain_c, &speaker_c, &ui_c, &awake_c, &last_c, false);
                    }
                    AppCommand::SeeScreen => {
                        let _ = ui_c.send(UiUpdate::UserText("[Screen Check] Describe what is on my screen.".into()));
                        let _ = ui_c.send(UiUpdate::Status(AssistantStatus::Thinking));
                        actions_c.clear_last_media();
                        let ans = actions_c.analyze_screen("Describe what is on my screen.");
                        let media = actions_c.take_last_media();
                        let _ = ui_c.send(UiUpdate::AssistantDone(ans.clone(), media));
                        speaker_c.speak(&ans);
                    }
                    AppCommand::TestVoice => {
                        let msg = "Hello, I am BC, your personal desktop assistant. Ready whenever you are.";
                        let _ = ui_c.send(UiUpdate::AssistantDone(msg.into(), None));
                        speaker_c.speak(msg);
                    }
                    AppCommand::AddKnowledge { filename, content } => {
                        let _ = actions_c.knowledge.add_document(&filename, &content);
                        let _ = ui_c.send(UiUpdate::SystemNote("Note saved and indexed.".into()));
                        bridge_c.broadcast(json!({ "type": "refresh_views" }));
                    }
                    AppCommand::RebuildKnowledge => {
                        let _ = actions_c.knowledge.rebuild();
                        bridge_c.broadcast(json!({ "type": "refresh_views" }));
                    }
                    AppCommand::SaveWorkflow { name, apps, urls, eco } => {
                        let msg = actions_c.save_workflow(&name, apps, urls, eco);
                        let _ = ui_c.send(UiUpdate::SystemNote(msg));
                        bridge_c.broadcast(json!({ "type": "refresh_views" }));
                    }
                    AppCommand::Shutdown => {
                        stop_c.store(true, Ordering::Relaxed);
                        speaker_c.shutdown();
                        eng_c.stop();
                        stt_c.stop();
                        break;
                    }
                }
            }
        });
    }

    // Native WASAPI voice listener thread
    {
        let paths_v = paths.clone();
        let set_v = Arc::clone(&settings);
        let bridge_v = Arc::clone(&bridge);
        let speaker_v = Arc::clone(&speaker);
        let stt_v = Arc::clone(&stt);
        let brain_v = Arc::clone(&brain);
        let eng_v = engine.clone();
        let ui_v = ui_tx.clone();
        let stop_v = Arc::clone(&stop_all);
        let awake_v = Arc::clone(&awake_flag);
        let last_v = Arc::clone(&last_interaction);

        std::thread::spawn(move || {
            let mut capture = match AudioCapture::start(
                &paths_v,
                Arc::clone(&set_v),
                Arc::clone(&speaker_v.is_speaking),
                Arc::clone(&bridge_v.mic_paused),
                Arc::clone(&bridge_v.mic_level),
            ) {
                Ok(c) => c,
                Err(e) => {
                    let _ = ui_v.send(UiUpdate::SystemNote(format!("Microphone unavailable: {e}")));
                    return;
                }
            };

            while !stop_v.load(Ordering::Relaxed) {
                let awake = awake_v.load(Ordering::Relaxed);
                let timeout = if awake { Duration::from_secs(4) } else { Duration::from_secs(8) };
                let Some(pcm) = capture.listen_utterance(!awake, &stop_v, timeout) else {
                    continue;
                };
                let Some(text) = stt_v.transcribe(&pcm, !awake) else {
                    continue;
                };
                let s_snap = set_v.lock().unwrap().clone();
                match classify_wake_sleep(&text, &s_snap) {
                    WakeSleepIntent::Wake(rem) => {
                        awake_v.store(true, Ordering::Relaxed);
                        *last_v.lock().unwrap() = Instant::now();
                        play_soft_chime(true);
                        if rem.is_empty() {
                            let _ = ui_v.send(UiUpdate::Status(AssistantStatus::Listening));
                            let greet = "I'm listening. How can I help?";
                            let _ = ui_v.send(UiUpdate::AssistantDone(greet.into(), None));
                            speaker_v.speak(greet);
                            speaker_v.wait_until_done();
                            capture.flush();
                        } else {
                            handle_prompt(&rem, &brain_v, &speaker_v, &ui_v, &awake_v, &last_v, true);
                            capture.flush();
                        }
                    }
                    WakeSleepIntent::Sleep if awake => {
                        awake_v.store(false, Ordering::Relaxed);
                        eng_v.stop();
                        stt_v.stop();
                        play_soft_chime(false);
                        let _ = ui_v.send(UiUpdate::Status(AssistantStatus::Standby));
                    }
                    _ if awake => {
                        handle_prompt(&text, &brain_v, &speaker_v, &ui_v, &awake_v, &last_v, true);
                        capture.flush();
                    }
                    _ => {}
                }
            }
        });
    }

    let port = match start_web_server(Arc::clone(&bridge), Arc::clone(&stop_all)) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Fatal UI server error: {e}");
            return;
        }
    };
    let app_url = format!("http://127.0.0.1:{port}");
    let ico_path = paths.ui_dir.join("bc_icon.ico");
    tray::spawn_tray_thread(ico_path.clone(), tray_tx);

    let app_proc: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
    let headless = args.iter().any(|a| a == "--headless");

    // System tray handler thread
    {
        let cmd_tr = cmd_tx.clone();
        let stop_tr = Arc::clone(&stop_all);
        let url_tr = app_url.clone();
        let paths_tr = paths.clone();
        let proc_tr = Arc::clone(&app_proc);
        let ico_tr = ico_path.clone();
        std::thread::spawn(move || {
            while let Ok(ev) = tray_rx.recv() {
                match ev {
                    TrayEvent::ShowWindow => {
                        if !focus_bc_window() {
                            if let Some(ch) = spawn_app_window(&url_tr, &paths_tr.base_dir) {
                                *proc_tr.lock().unwrap() = Some(ch);
                                apply_window_icon_async(ico_tr.clone());
                            }
                        }
                    }
                    TrayEvent::Wake => { let _ = cmd_tr.send(AppCommand::Wake); }
                    TrayEvent::Sleep => { let _ = cmd_tr.send(AppCommand::Sleep); }
                    TrayEvent::EcoMode => { let _ = cmd_tr.send(AppCommand::SetResourceMode("eco".into())); }
                    TrayEvent::BalancedMode => { let _ = cmd_tr.send(AppCommand::SetResourceMode("performance".into())); }
                    TrayEvent::Exit => {
                        stop_tr.store(true, Ordering::Relaxed);
                        let _ = cmd_tr.send(AppCommand::Shutdown);
                        close_bc_window();
                        if let Some(mut p) = proc_tr.lock().unwrap().take() {
                            let _ = p.kill();
                        }
                        break;
                    }
                }
            }
        });
    }

    if headless {
        while !stop_all.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(250));
        }
    } else if let Some(child) = spawn_app_window(&app_url, &paths.base_dir) {
        apply_window_icon_async(ico_path);
        *app_proc.lock().unwrap() = Some(child);
        loop {
            if stop_all.load(Ordering::Relaxed) {
                break;
            }
            let exited = {
                let mut g = app_proc.lock().unwrap();
                match &mut *g {
                    Some(p) => p.try_wait().ok().flatten().is_some(),
                    None => true,
                }
            };
            if exited {
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    } else {
        let _ = shell_open(&app_url);
        while !stop_all.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    stop_all.store(true, Ordering::Relaxed);
    let _ = cmd_tx.send(AppCommand::Shutdown);
    speaker.shutdown();
    engine.stop();
    stt.stop();
}

fn find_app_browser() -> Option<PathBuf> {
    for p in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ] {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    None
}

fn spawn_app_window(url: &str, base_dir: &Path) -> Option<Child> {
    let browser = find_app_browser()?;
    let profile_dir = base_dir.join("ui_profile");
    let _ = std::fs::create_dir_all(&profile_dir);
    Command::new(browser)
        .args([
            &format!("--app={url}"),
            "--window-size=1240,820",
            &format!("--user-data-dir={}", profile_dir.display()),
            "--no-first-run",
            "--no-default-browser-check",
        ])
        .spawn()
        .ok()
}

fn find_bc_window_hwnd() -> Option<HWND> {
    struct Ctx {
        found: Option<HWND>,
    }
    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let mut buf = [0u16; 256];
        let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        if len > 0 {
            let title = String::from_utf16_lossy(&buf[..len as usize]);
            if title == "BC Assistant" {
                let ctx = &mut *(lparam as *mut Ctx);
                ctx.found = Some(hwnd);
                return 0;
            }
        }
        1
    }
    let mut ctx = Ctx { found: None };
    unsafe {
        EnumWindows(Some(enum_cb), &mut ctx as *mut Ctx as LPARAM);
    }
    ctx.found
}

fn apply_window_icon_async(ico_path: PathBuf) {
    if !ico_path.exists() {
        return;
    }
    std::thread::spawn(move || {
        let ico_w: Vec<u16> = ico_path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            let hicon_big = LoadImageW(
                std::ptr::null_mut(),
                ico_w.as_ptr(),
                IMAGE_ICON,
                128,
                128,
                LR_LOADFROMFILE,
            );
            let hicon_small = LoadImageW(
                std::ptr::null_mut(),
                ico_w.as_ptr(),
                IMAGE_ICON,
                32,
                32,
                LR_LOADFROMFILE | LR_DEFAULTSIZE,
            );
            for _ in 0..40 {
                if let Some(hwnd) = find_bc_window_hwnd() {
                    if !hicon_big.is_null() {
                        SendMessageW(hwnd, WM_SETICON, ICON_BIG as usize, hicon_big as isize);
                    }
                    if !hicon_small.is_null() {
                        SendMessageW(hwnd, WM_SETICON, ICON_SMALL as usize, hicon_small as isize);
                    }
                    break;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    });
}

fn focus_bc_window() -> bool {
    if let Some(hwnd) = find_bc_window_hwnd() {
        unsafe {
            ShowWindow(hwnd, SW_RESTORE);
            SetForegroundWindow(hwnd);
        }
        true
    } else {
        false
    }
}

fn close_bc_window() {
    if let Some(hwnd) = find_bc_window_hwnd() {
        unsafe {
            PostMessageW(hwnd, WM_CLOSE, 0, 0);
        }
    }
}

fn handle_prompt(
    text: &str,
    brain: &AssistantBrain,
    speaker: &VoiceSpeaker,
    ui_tx: &mpsc::Sender<UiUpdate>,
    awake_flag: &AtomicBool,
    last_interaction: &Mutex<Instant>,
    wait_tts: bool,
) {
    awake_flag.store(true, Ordering::Relaxed);
    *last_interaction.lock().unwrap() = Instant::now();
    let _ = ui_tx.send(UiUpdate::UserText(text.to_string()));
    let _ = ui_tx.send(UiUpdate::Status(AssistantStatus::Thinking));

    let tx_tok = ui_tx.clone();
    let tx_act = ui_tx.clone();
    let tx_stat = ui_tx.clone();

    let on_tok = move |tok: &str| {
        let _ = tx_tok.send(UiUpdate::AssistantDelta(tok.to_string()));
    };
    let on_sent = move |sent: &str| {
        speaker.speak(sent);
    };
    let on_act = move |act: &str, img: Option<&Path>| {
        let _ = tx_act.send(UiUpdate::ActionNote(
            act.to_string(),
            img.map(|p| p.to_path_buf()),
        ));
    };
    let on_stat = move |st: &str| {
        let _ = tx_stat.send(UiUpdate::SystemNote(st.to_string()));
    };

    let reply = brain.ask(text, Some(&on_tok), Some(&on_sent), Some(&on_act), Some(&on_stat));
    let media = brain.actions.take_last_media();
    let _ = ui_tx.send(UiUpdate::AssistantDone(reply, media));

    if wait_tts {
        speaker.wait_until_done();
    }
    if !speaker.is_busy_or_cooldown() {
        let _ = ui_tx.send(UiUpdate::Status(AssistantStatus::Listening));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::resample_i16_to_16k;
    use crate::config::Settings;
    use crate::llm::ThinkTagFilter;
    use crate::tts::clean_for_speech;

    #[test]
    fn test_wake_sleep_matching() {
        let s = Settings::default();
        assert_eq!(classify_wake_sleep("BC wake", &s), WakeSleepIntent::Wake("".into()));
        assert_eq!(classify_wake_sleep("Bay Seawake.", &s), WakeSleepIntent::Wake("".into()));
        assert_eq!(classify_wake_sleep("B.C.W.W.K.", &s), WakeSleepIntent::Wake("".into()));
        assert_eq!(classify_wake_sleep("PC wake open Chrome", &s), WakeSleepIntent::Wake("open chrome".into()));
        assert_eq!(classify_wake_sleep("BC sleep", &s), WakeSleepIntent::Sleep);
        assert_eq!(classify_wake_sleep("open notepad", &s), WakeSleepIntent::None("open notepad".into()));
    }

    #[test]
    fn test_think_filter_and_speech_clean() {
        let mut flt = ThinkTagFilter::new();
        let out = format!(
            "{}{}{}",
            flt.feed("<thi"),
            flt.feed("nk>secret</think>Hello "),
            flt.feed("world!")
        ) + &flt.flush();
        assert_eq!(out, "Hello world!");
        let cleaned = clean_for_speech("**Hi** `code` [link](https://example.com)");
        assert!(!cleaned.contains("**"));
        assert!(cleaned.contains("Hi"));
    }

    #[test]
    fn test_resampler_44100_to_16000() {
        let input: Vec<i16> = (0..44100)
            .map(|i| (((i as f32 * 440.0 * std::f32::consts::TAU) / 44100.0).sin() * 16000.0) as i16)
            .collect();
        let out = resample_i16_to_16k(&input, 44100);
        assert!((15800..=16200).contains(&out.len()));
    }

    #[test]
    fn test_knowledge_base_rag() {
        let dir = std::env::temp_dir().join(format!("bc_rag_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let kb = LocalKnowledgeBase::new(dir.clone());
        let cnt = kb
            .add_document(
                "stream_prefs.md",
                "BC uses OBS Studio for 1080p60 streaming and prefers dark blue 1280x720 thumbnails.",
            )
            .expect("add_document should succeed");
        assert!(cnt >= 1);
        assert!(kb.chunk_count() >= 1);
        let hits = kb.search("OBS Studio thumbnails", 2);
        assert!(!hits.is_empty(), "Expected RAG hit for OBS Studio thumbnails");
        assert_eq!(hits[0].source, "stream_prefs.md");
        assert!(hits[0].text.contains("OBS Studio"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_resource_monitor_tiers() {
        let res = ResourceMonitor::new(Settings::default());
        let snap = res.snapshot(true);
        assert!(snap.ram_total_gb > 1.0);
        assert!(snap.cpu_percent >= 0.0);

        assert_eq!(res.set_mode("eco").unwrap(), "eco");
        assert_eq!(res.snapshot(true).tier, crate::resources::ResourceTier::PowerSaver);

        assert_eq!(res.set_mode("performance").unwrap(), "performance");
        assert_eq!(res.snapshot(true).tier, crate::resources::ResourceTier::Balanced);

        assert_eq!(res.set_mode("auto").unwrap(), "auto");
        assert!(res.set_mode("invalid_mode").is_err());
    }

    #[test]
    fn test_actions_app_lifecycle_and_media() {
        let paths = AppPaths::discover();
        let settings = Arc::new(Mutex::new(load_settings(&paths)));
        let res = ResourceMonitor::new(settings.lock().unwrap().clone());
        let kb = LocalKnowledgeBase::new(paths.knowledge_dir.clone());
        let img_gen = LocalImageGenerator::new(paths.clone(), None);
        let actions = ActionExecutor::new(paths.clone(), settings, res, kb, img_gen);

        assert!(actions.list_app_names().iter().any(|n| n == "notepad"));
        assert!(actions.list_app_names().iter().any(|n| n == "calculator"));

        // Verify punctuation-tolerant fast website & app matching
        assert!(actions.try_fast_command("BC, open youtube.").is_some());

        // Quick thumbnail generation + pixel dimension validation
        let (msg, thumb_path) = actions
            .image_gen
            .create_quick_thumbnail("BC STREAM", "Rust Native Test", "LIVE", "slate_blue")
            .expect("create_quick_thumbnail should succeed");
        assert!(msg.contains("thumbnail") || msg.contains("Saved") || msg.contains("Created"));
        let thumb_img = image::open(&thumb_path).expect("generated thumbnail should open as PNG");
        assert_eq!(image::GenericImageView::dimensions(&thumb_img), (1280, 720));
        let _ = std::fs::remove_file(&thumb_path);

        // Native GDI BitBlt screenshot validation
        let shot_msg = actions.take_screenshot("rust_test_shot");
        let shot_path = actions.take_last_media().expect("screenshot path should be recorded");
        assert!(shot_msg.contains("Saved screenshot"));
        let shot_img = image::open(&shot_path).expect("screenshot should open as valid PNG");
        let (sw, sh) = image::GenericImageView::dimensions(&shot_img);
        assert!(sw > 100 && sh > 100, "unexpected screenshot size {sw}x{sh}");
        let _ = std::fs::remove_file(&shot_path);

        // App open (with comma prefix) + close validation using Notepad
        let count_notepad = || -> usize {
            let mut sys = sysinfo::System::new_with_specifics(
                sysinfo::RefreshKind::nothing().with_processes(sysinfo::ProcessRefreshKind::nothing()),
            );
            sys.refresh_processes_specifics(
                sysinfo::ProcessesToUpdate::All,
                true,
                sysinfo::ProcessRefreshKind::nothing(),
            );
            sys.processes()
                .values()
                .filter(|p| p.name().to_string_lossy().eq_ignore_ascii_case("notepad.exe"))
                .count()
        };
        let open_msg = actions
            .try_fast_command("BC, open notepad please.")
            .expect("try_fast_command should match 'BC, open notepad please.'");
        assert!(open_msg.contains("Opened"), "open_app failed: {open_msg}");
        std::thread::sleep(Duration::from_millis(900));
        assert!(count_notepad() >= 1, "notepad.exe did not launch");
        let close_msg = actions
            .try_fast_command("hey bc, close notepad")
            .expect("try_fast_command should match 'hey bc, close notepad'");
        assert!(close_msg.contains("Closed"), "close_app failed: {close_msg}");
        std::thread::sleep(Duration::from_millis(450));
        assert_eq!(count_notepad(), 0, "notepad.exe was still running after close_app");
    }

    #[test]
    fn test_web_server_routes_and_assets() {
        let paths = AppPaths::discover();
        let settings = Arc::new(Mutex::new(load_settings(&paths)));
        let res = ResourceMonitor::new(settings.lock().unwrap().clone());
        let engine = LocalLlmEngine::new(paths.clone(), Arc::clone(&settings));
        let kb = LocalKnowledgeBase::new(paths.knowledge_dir.clone());
        let img_gen = LocalImageGenerator::new(paths.clone(), None);
        let actions = ActionExecutor::new(paths.clone(), Arc::clone(&settings), res.clone(), kb, img_gen);
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let bridge = Arc::new(SharedUiBridge {
            paths,
            settings,
            engine,
            actions,
            cmd_tx,
            status: Mutex::new(AssistantStatus::Standby),
            mic_level: Arc::new(AtomicU32::new(0)),
            tts_level: Arc::new(AtomicU32::new(0)),
            mic_paused: Arc::new(AtomicBool::new(false)),
            telemetry: Mutex::new(Some(res.snapshot(true))),
            storage: Mutex::new(None),
            active_model: Mutex::new(None),
            history: Mutex::new(Vec::new()),
            streaming_idx: Mutex::new(None),
            sse_clients: Mutex::new(Vec::new()),
        });
        let port = start_web_server(Arc::clone(&bridge), Arc::clone(&stop)).expect("start_web_server");
        let client = reqwest::blocking::Client::builder().no_proxy().build().unwrap();
        let html = client.get(format!("http://127.0.0.1:{port}/")).send().unwrap().text().unwrap();
        assert!(html.contains("BC Assistant"));
        assert!(html.contains("/BC.png"));
        let logo_res = client.get(format!("http://127.0.0.1:{port}/BC.png")).send().unwrap();
        assert_eq!(logo_res.status().as_u16(), 200);
        assert!(logo_res.bytes().unwrap().starts_with(b"\x89PNG"));
        let wf: serde_json::Value = client
            .get(format!("http://127.0.0.1:{port}/api/workflows"))
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert!(wf["apps"].as_array().map(|a| !a.is_empty()).unwrap_or(false));
        let _ = client
            .post(format!("http://127.0.0.1:{port}/api/command"))
            .json(&json!({ "type": "wake" }))
            .send()
            .unwrap();
        assert!(matches!(cmd_rx.recv_timeout(Duration::from_secs(2)), Ok(AppCommand::Wake)));
        stop.store(true, Ordering::Relaxed);
    }

    #[test]
    fn test_live_ai_engines_end_to_end() {
        let paths = AppPaths::discover();
        let settings = Arc::new(Mutex::new(load_settings(&paths)));
        let res = ResourceMonitor::new(settings.lock().unwrap().clone());
        let kb = LocalKnowledgeBase::new(paths.knowledge_dir.clone());
        let engine = LocalLlmEngine::new(paths.clone(), Arc::clone(&settings));
        let eng_stop = engine.clone();
        let image_gen = LocalImageGenerator::new(paths.clone(), Some(Arc::new(move || eng_stop.stop())));
        let actions = ActionExecutor::new(paths.clone(), Arc::clone(&settings), res.clone(), kb, image_gen.clone());
        let brain = AssistantBrain::new(paths.clone(), Arc::clone(&settings), res.clone(), actions.clone(), engine.clone());
        let stt = WhisperStt::new(paths.clone(), Arc::clone(&settings));

        // 1. Silero VAD v6 + Kokoro ONNX TTS synthesis -> 16 kHz resampler -> Whisper.cpp STT round-trip
        let mut vad = crate::audio::SileroVad::try_load(&paths).expect("SileroVad::try_load");
        let silence = [0i16; 512];
        let sil_prob = vad.prob(&silence);
        assert!(sil_prob < 0.5, "Expected low Silero VAD prob on silence, got {sil_prob}");

        let t_tts = Instant::now();
        let mut kokoro = crate::tts::KokoroEngine::load(&paths, 4).expect("KokoroEngine::load");
        let pcm_f32 = kokoro
            .synthesize("BC wake. Check system status.", "bm_george", 1.05)
            .expect("Kokoro synthesis");
        assert!(pcm_f32.len() > 12000, "Expected >=0.5s audio from Kokoro, got {} samples", pcm_f32.len());
        let pcm_24k: Vec<i16> = pcm_f32
            .iter()
            .map(|&x| (x.clamp(-1.0, 1.0) * 32767.0) as i16)
            .collect();
        let pcm_16k = resample_i16_to_16k(&pcm_24k, 24000);
        let peak_vad_prob = pcm_16k
            .chunks_exact(512)
            .map(|c| vad.prob(c))
            .fold(0.0f32, f32::max);
        assert!(
            peak_vad_prob > 0.35,
            "Expected Silero VAD to detect speech in Kokoro PCM, peak prob={peak_vad_prob}"
        );
        println!(
            "[TEST] Silero VAD (sil={sil_prob:.3}, speech_peak={peak_vad_prob:.3}) + Kokoro synth {} -> 16k {} samples in {:.2?}",
            pcm_f32.len(),
            pcm_16k.len(),
            t_tts.elapsed()
        );

        let t_stt = Instant::now();
        assert!(stt.is_ready(), "Whisper STT binaries/model missing");
        let transcript = stt
            .transcribe(&pcm_16k, true)
            .expect("Whisper STT should transcribe synthesized Kokoro speech");
        println!("[TEST] Whisper STT transcribed '{}' in {:.2?}", transcript, t_stt.elapsed());
        let s_snap = settings.lock().unwrap().clone();
        match classify_wake_sleep(&transcript, &s_snap) {
            WakeSleepIntent::Wake(rem) => {
                println!("[TEST] Wake intent matched with remainder: '{}'", rem);
            }
            other => {
                let low = transcript.to_lowercase();
                assert!(
                    low.contains("wake") || low.contains("status") || low.contains("system") || low.contains("seawake"),
                    "Unexpected Whisper round-trip transcript/intent: {transcript} -> {other:?}"
                );
            }
        }
        stt.stop();

        // 2. Local LLM (Qwen3-4B) tool calling + startup race guard + VRAM check
        assert!(engine.is_embedded_installed(), "llama-server.exe missing");
        assert!(!engine.discover_models().is_empty(), "No LLM GGUF models discovered");
        let t_llm = Instant::now();
        let actions_seen = Mutex::new(Vec::new());
        let reply = brain.ask(
            "Use get_system_status to check hardware metrics, then answer in one short sentence.",
            None,
            None,
            Some(&|a, _| actions_seen.lock().unwrap().push(a.to_string())),
            None,
        );
        let snap_llm = res.snapshot(true);
        println!(
            "[TEST] LLM reply ({:.2?}, VRAM {:?}/{:?} MB, tools {:?}): {}",
            t_llm.elapsed(),
            snap_llm.vram_used_mb,
            snap_llm.vram_total_mb,
            actions_seen.lock().unwrap(),
            reply
        );
        assert!(!reply.trim().is_empty() && !reply.starts_with("Engine error:") && !reply.starts_with("Assistant model could not start:"), "LLM failed: {reply}");
        assert!(!engine.is_starting(), "is_starting should be false after load completes");
        engine.stop();
        std::thread::sleep(Duration::from_millis(400));

        // 3. Z-Image-Turbo GPU generation + VRAM unload check
        assert!(image_gen.is_ready(), "Z-Image-Turbo dependencies missing");
        let t_img = Instant::now();
        let (img_msg, img_path) = image_gen
            .generate(
                "minimalist glowing blue geometric cube on dark slate",
                "digital_art",
                512,
                512,
                4,
                "BC TEST",
                "4 STEP",
            )
            .expect("Z-Image-Turbo generation should succeed");
        let img = image::open(&img_path).expect("Z-Image-Turbo output should be readable PNG");
        assert_eq!(image::GenericImageView::dimensions(&img), (512, 512));
        let snap_post_img = res.snapshot(true);
        println!(
            "[TEST] Z-Image-Turbo '{}' in {:.2?}, post-exit VRAM {:?}/{:?} MB",
            img_msg,
            t_img.elapsed(),
            snap_post_img.vram_used_mb,
            snap_post_img.vram_total_mb
        );
        let _ = std::fs::remove_file(&img_path);
    }
}
