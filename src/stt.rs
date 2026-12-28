use crate::config::{AppPaths, Settings};
use regex::Regex;
use reqwest::blocking::{multipart, Client};
use serde::Deserialize;
use std::net::TcpListener;
use std::os::windows::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WakeSleepIntent {
    Wake(String),
    Sleep,
    None(String),
}

const BC_PREFIXES: &[&str] = &[
    "bc", "b c", "be see", "be c", "bay see", "bay sea", "pc", "busy", "dc", "vc", "bisi", "betsy",
];

fn normalize_phrase(text: &str) -> String {
    let low = text.to_lowercase().replace("b.c.", "bc").replace("b.c", "bc");
    let cleaned: String = low
        .chars()
        .map(|c| if c.is_alphanumeric() || c.is_whitespace() { c } else { ' ' })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn classify_wake_sleep(text: &str, settings: &Settings) -> WakeSleepIntent {
    let norm = normalize_phrase(text);
    if norm.is_empty() {
        return WakeSleepIntent::None(String::new());
    }

    let mut sleep_phrases: Vec<String> = settings
        .sleep_phrases
        .iter()
        .map(|p| normalize_phrase(p))
        .filter(|p| !p.is_empty())
        .collect();
    sleep_phrases.sort_by(|a, b| b.len().cmp(&a.len()));

    for phrase in &sleep_phrases {
        if &norm == phrase || norm.starts_with(&(phrase.clone() + " ")) || norm.contains(phrase) {
            return WakeSleepIntent::Sleep;
        }
    }

    for prefix in BC_PREFIXES {
        let pat = format!(
            r"\b{0}\b.*\bsleep\b|\bsleep\b.*\b{0}\b",
            regex::escape(prefix)
        );
        if Regex::new(&pat).map(|r| r.is_match(&norm)).unwrap_or(false) {
            return WakeSleepIntent::Sleep;
        }
    }

    let clean_rem = |rem: &str| -> String {
        let r = rem.trim();
        if r == "up" {
            String::new()
        } else if let Some(rest) = r.strip_prefix("up ") {
            rest.trim().to_string()
        } else {
            r.to_string()
        }
    };

    let mut wake_phrases: Vec<String> = settings
        .wake_phrases
        .iter()
        .map(|p| normalize_phrase(p))
        .filter(|p| !p.is_empty())
        .collect();
    wake_phrases.sort_by(|a, b| b.len().cmp(&a.len()));

    for phrase in &wake_phrases {
        if &norm == phrase {
            return WakeSleepIntent::Wake(String::new());
        }
        if let Some(rest) = norm.strip_prefix(&(phrase.clone() + " ")) {
            return WakeSleepIntent::Wake(clean_rem(rest));
        }
        if let Some(idx) = norm.find(phrase) {
            return WakeSleepIntent::Wake(clean_rem(&norm[idx + phrase.len()..]));
        }
    }

    for prefix in BC_PREFIXES {
        let pat = format!(
            r"^(?:hey\s+|ok(?:ay)?\s+|hello\s+)?{}\s+(?:please\s+)?(?:wake(?:\s+up)?|awake|week|way|w+\s*k)(?:\s+(.*))?$",
            regex::escape(prefix)
        );
        if let Ok(re) = Regex::new(&pat) {
            if let Some(caps) = re.captures(&norm) {
                let rem = caps.get(1).map(|m| m.as_str()).unwrap_or("").trim().to_string();
                return WakeSleepIntent::Wake(rem);
            }
        }
    }

    let squashed = Regex::new(r"\b(?:bay\s*seawake|be\s*seawake|seawake|bc\s*w\s*w\s*k|bcwwk)\b").unwrap();
    if squashed.is_match(&norm) {
        return WakeSleepIntent::Wake(String::new());
    }

    WakeSleepIntent::None(text.to_string())
}

#[derive(Deserialize)]
struct WhisperJsonResp {
    text: Option<String>,
}

pub struct WhisperStt {
    paths: AppPaths,
    settings: Arc<Mutex<Settings>>,
    proc: Arc<Mutex<Option<Child>>>,
    client: Client,
    active_lang: Arc<Mutex<String>>,
    active_port: Arc<Mutex<u16>>,
}

impl WhisperStt {
    pub fn new(paths: AppPaths, settings: Arc<Mutex<Settings>>) -> Self {
        Self {
            paths,
            settings,
            proc: Arc::new(Mutex::new(None)),
            client: Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(20))
                .build()
                .unwrap_or_else(|_| Client::new()),
            active_lang: Arc::new(Mutex::new(String::new())),
            active_port: Arc::new(Mutex::new(0)),
        }
    }

    pub fn is_ready(&self) -> bool {
        self.paths.engine_dir.join("whisper-cpp").join("whisper-server.exe").exists()
            && self.paths.models_dir.join("stt").join("ggml-base.bin").exists()
    }

    pub fn stop(&self) {
        if let Ok(mut guard) = self.proc.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    fn ensure_server(&self, lang: &str) -> Result<u16, String> {
        let stt_cfg = self.settings.lock().unwrap().stt.clone();
        let port = stt_cfg.server_port;
        let server_exe = self.paths.engine_dir.join("whisper-cpp").join("whisper-server.exe");
        let model_path = self.paths.models_dir.join("stt").join("ggml-base.bin");
        if !server_exe.exists() || !model_path.exists() {
            return Err("whisper-server.exe or ggml-base.bin missing".into());
        }

        let mut guard = self.proc.lock().unwrap();
        let mut active_l = self.active_lang.lock().unwrap();
        let mut active_p = self.active_port.lock().unwrap();
        let alive = guard
            .as_mut()
            .map(|c| c.try_wait().ok().flatten().is_none())
            .unwrap_or(false);

        if alive && *active_l == lang && *active_p != 0 {
            return Ok(*active_p);
        }
        if let Some(mut old) = guard.take() {
            let _ = old.kill();
            let _ = old.wait();
        }

        let listen_port = match TcpListener::bind(("127.0.0.1", port)) {
            Ok(l) => {
                drop(l);
                port
            }
            Err(_) => TcpListener::bind(("127.0.0.1", 0))
                .ok()
                .and_then(|l| l.local_addr().ok())
                .map(|a| a.port())
                .unwrap_or(port),
        };

        let threads = stt_cfg.cpu_threads.clamp(2, 4).to_string();
        let child = Command::new(&server_exe)
            .current_dir(server_exe.parent().unwrap())
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &listen_port.to_string(),
                "-m",
                &model_path.to_string_lossy(),
                "-t",
                &threads,
                "-l",
                lang,
                "--no-timestamps",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("Failed to start whisper-server: {e}"))?;

        *guard = Some(child);
        *active_l = lang.to_string();
        *active_p = listen_port;
        drop(guard);
        drop(active_l);
        drop(active_p);

        let health_url = format!("http://127.0.0.1:{listen_port}/");
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if self.client.get(&health_url).timeout(Duration::from_millis(600)).send().is_ok() {
                return Ok(listen_port);
            }
            if let Ok(mut g) = self.proc.lock() {
                if g.as_mut().and_then(|c| c.try_wait().ok().flatten()).is_some() {
                    return Err("whisper-server exited early".into());
                }
            }
            std::thread::sleep(Duration::from_millis(120));
        }
        Err("Timed out waiting for whisper-server".into())
    }

    pub fn transcribe(&self, pcm_16k: &[i16], sleep_mode: bool) -> Option<String> {
        if pcm_16k.is_empty() {
            return None;
        }
        let lang = self.settings.lock().unwrap().stt.language.clone();
        let effective_lang = if lang == "auto" { "auto" } else { "en" };
        let port = self.ensure_server(effective_lang).ok()?;

        // Gentle peak normalization for quiet voices
        let peak = pcm_16k
            .iter()
            .map(|&s| (s as i32).abs())
            .max()
            .unwrap_or(0) as f32
            / 32768.0;
        let normalized: Vec<i16> = if peak > 0.015 && peak < 0.45 {
            let gain = 0.55 / peak;
            pcm_16k
                .iter()
                .map(|&s| ((s as f32) * gain).clamp(-32768.0, 32767.0) as i16)
                .collect()
        } else {
            pcm_16k.to_vec()
        };

        let wav = encode_wav_16k_mono(&normalized);
        let part = multipart::Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .ok()?;
        let mut form = multipart::Form::new()
            .part("file", part)
            .text("response_format", "json")
            .text("temperature", "0.0");
        if sleep_mode {
            form = form.text("prompt", "Hey BC, wake up. BC, go to sleep.");
        }

        let url = format!("http://127.0.0.1:{port}/inference");
        let resp = self.client.post(url).multipart(form).send().ok()?;
        let parsed: WhisperJsonResp = resp.json().ok()?;
        let txt = parsed.text?.trim().to_string();
        let low = txt.to_lowercase().trim_matches(|c: char| !c.is_alphanumeric()).to_string();
        if matches!(
            low.as_str(),
            "" | "thank you" | "thanks for watching" | "you" | "bye" | "blankaudio"
        ) || txt.contains("[BLANK_AUDIO]")
        {
            return None;
        }
        Some(txt)
    }
}

impl Drop for WhisperStt {
    fn drop(&mut self) {
        self.stop();
    }
}

fn encode_wav_16k_mono(pcm: &[i16]) -> Vec<u8> {
    let data_bytes = (pcm.len() * 2) as u32;
    let file_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&16000u32.to_le_bytes());
    out.extend_from_slice(&32000u32.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}
