use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineSettings {
    pub host: String,
    pub port: u16,
    pub preferred_primary: String,
    pub preferred_eco: String,
    pub storage_budget_gb: f64,
    pub idle_unload_seconds: u64,
    pub cpu_threads: usize,
    pub kv_cache_quant: String,
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 11435,
            preferred_primary: "qwen3-4b".into(),
            preferred_eco: "qwen3-4b".into(),
            storage_budget_gb: 50.0,
            idle_unload_seconds: 30,
            cpu_threads: 4,
            kv_cache_quant: "q8_0".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioSettings {
    pub sample_rate: u32,
    pub pre_roll_ms: usize,
    pub silence_seconds_awake: f32,
    pub silence_seconds_sleep: f32,
    pub max_record_seconds: f32,
    pub min_speech_seconds: f32,
    pub vad_threshold: f32,
    pub vad_neg_threshold: f32,
    pub energy_multiplier: f32,
    pub min_rms_threshold: f32,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            pre_roll_ms: 420,
            silence_seconds_awake: 0.90,
            silence_seconds_sleep: 0.55,
            max_record_seconds: 45.0,
            min_speech_seconds: 0.25,
            vad_threshold: 0.45,
            vad_neg_threshold: 0.25,
            energy_multiplier: 2.2,
            min_rms_threshold: 160.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SttSettings {
    pub language: String,
    pub whisper_model: String,
    pub cpu_threads: usize,
    pub server_port: u16,
}

impl Default for SttSettings {
    fn default() -> Self {
        Self {
            language: "en".into(),
            whisper_model: "base".into(),
            cpu_threads: 4,
            server_port: 11436,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TtsSettings {
    pub kokoro_voice: String,
    pub kokoro_speed: f32,
    pub cpu_threads: usize,
}

impl Default for TtsSettings {
    fn default() -> Self {
        Self {
            kokoro_voice: "bm_george".into(),
            kokoro_speed: 1.05,
            cpu_threads: 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceSettings {
    pub mode: String,
    pub high_gpu_util_percent: f32,
    pub min_free_vram_mb: f32,
    pub high_cpu_percent: f32,
    pub eco_num_ctx: u32,
    pub perf_num_ctx: u32,
    pub eco_use_cpu_only: bool,
    pub heavy_processes: Vec<String>,
}

impl Default for ResourceSettings {
    fn default() -> Self {
        Self {
            mode: "auto".into(),
            high_gpu_util_percent: 55.0,
            min_free_vram_mb: 3200.0,
            high_cpu_percent: 78.0,
            eco_num_ctx: 1536,
            perf_num_ctx: 2048,
            eco_use_cpu_only: true,
            heavy_processes: vec![
                "obs64.exe".into(),
                "obs32.exe".into(),
                "resolve.exe".into(),
                "blender.exe".into(),
                "valorant-win64-shipping.exe".into(),
                "cs2.exe".into(),
            ],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub assistant_name: String,
    pub engine: EngineSettings,
    pub start_awake: bool,
    pub idle_sleep_seconds: u64,
    pub wake_phrases: Vec<String>,
    pub sleep_phrases: Vec<String>,
    pub audio: AudioSettings,
    pub stt: SttSettings,
    pub tts: TtsSettings,
    pub resources: ResourceSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            assistant_name: "BC".into(),
            engine: EngineSettings::default(),
            start_awake: false,
            idle_sleep_seconds: 180,
            wake_phrases: vec![
                "bc wake".into(),
                "b.c. wake".into(),
                "wake up bc".into(),
                "hey bc".into(),
                "ok bc".into(),
                "okay bc".into(),
                "bc wake up".into(),
                "wake bc".into(),
                "pc wake".into(),
                "be see wake".into(),
                "busy wake".into(),
                "dc wake".into(),
            ],
            sleep_phrases: vec![
                "bc sleep".into(),
                "b.c. sleep".into(),
                "sleep bc".into(),
                "go to sleep".into(),
                "bc go to sleep".into(),
                "bc standby".into(),
                "pc sleep".into(),
                "be see sleep".into(),
                "busy sleep".into(),
                "dc sleep".into(),
            ],
            audio: AudioSettings::default(),
            stt: SttSettings::default(),
            tts: TtsSettings::default(),
            resources: ResourceSettings::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct WorkflowEntry {
    pub description: String,
    pub eco_mode: bool,
    pub apps: Vec<String>,
    pub urls: Vec<String>,
    pub thumbnail_default_title: String,
    pub thumbnail_default_subtitle: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct WorkflowsConfig {
    pub app_aliases: BTreeMap<String, String>,
    pub workflows: BTreeMap<String, WorkflowEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct MemoryConfig {
    pub facts: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub base_dir: PathBuf,
    pub config_dir: PathBuf,
    pub settings_path: PathBuf,
    pub workflows_path: PathBuf,
    pub memory_path: PathBuf,
    pub knowledge_dir: PathBuf,
    pub thumbnails_dir: PathBuf,
    pub screenshots_dir: PathBuf,
    pub engine_dir: PathBuf,
    pub models_dir: PathBuf,
    pub ui_dir: PathBuf,
}

impl AppPaths {
    pub fn discover() -> Self {
        let base_dir = Self::resolve_base_dir();
        let config_dir = base_dir.join("config");
        Self {
            settings_path: config_dir.join("settings.json"),
            workflows_path: config_dir.join("workflows.json"),
            memory_path: config_dir.join("memory.json"),
            knowledge_dir: base_dir.join("knowledge"),
            thumbnails_dir: base_dir.join("thumbnails"),
            screenshots_dir: base_dir.join("screenshots"),
            engine_dir: base_dir.join("engine"),
            models_dir: base_dir.join("models"),
            ui_dir: base_dir.join("ui"),
            config_dir,
            base_dir,
        }
    }

    fn resolve_base_dir() -> PathBuf {
        if let Ok(cwd) = env::current_dir() {
            if cwd.join("config").join("settings.json").exists() || cwd.join("ui").join("BC.png").exists() {
                return cwd;
            }
        }
        if let Ok(exe) = env::current_exe() {
            let mut cur: Option<&Path> = exe.parent();
            for _ in 0..4 {
                if let Some(p) = cur {
                    if p.join("config").join("settings.json").exists() || p.join("ui").join("BC.png").exists() {
                        return p.to_path_buf();
                    }
                    cur = p.parent();
                }
            }
        }
        PathBuf::from(r"D:\BC Assistant")
    }
}

pub fn load_settings(paths: &AppPaths) -> Settings {
    if let Ok(raw) = fs::read_to_string(&paths.settings_path) {
        if let Ok(s) = serde_json::from_str::<Settings>(&raw) {
            return s;
        }
    }
    Settings::default()
}

pub fn save_settings(paths: &AppPaths, settings: &Settings) -> Result<(), String> {
    fs::create_dir_all(&paths.config_dir).map_err(|e| e.to_string())?;
    let raw = serde_json::to_string_pretty(settings).map_err(|e| e.to_string())?;
    fs::write(&paths.settings_path, raw).map_err(|e| e.to_string())
}

pub fn load_workflows(paths: &AppPaths) -> WorkflowsConfig {
    if let Ok(raw) = fs::read_to_string(&paths.workflows_path) {
        if let Ok(w) = serde_json::from_str::<WorkflowsConfig>(&raw) {
            return w;
        }
    }
    WorkflowsConfig::default()
}

pub fn save_workflows(paths: &AppPaths, cfg: &WorkflowsConfig) -> Result<(), String> {
    fs::create_dir_all(&paths.config_dir).map_err(|e| e.to_string())?;
    let raw = serde_json::to_string_pretty(cfg).map_err(|e| e.to_string())?;
    fs::write(&paths.workflows_path, raw).map_err(|e| e.to_string())
}

pub fn load_memory(paths: &AppPaths) -> MemoryConfig {
    if let Ok(raw) = fs::read_to_string(&paths.memory_path) {
        if let Ok(m) = serde_json::from_str::<MemoryConfig>(&raw) {
            return m;
        }
    }
    MemoryConfig::default()
}

pub fn save_memory_fact(paths: &AppPaths, key: &str, value: &str) -> Result<MemoryConfig, String> {
    let mut mem = load_memory(paths);
    mem.facts.insert(key.trim().to_lowercase(), value.trim().to_string());
    fs::create_dir_all(&paths.config_dir).map_err(|e| e.to_string())?;
    let raw = serde_json::to_string_pretty(&mem).map_err(|e| e.to_string())?;
    fs::write(&paths.memory_path, raw).map_err(|e| e.to_string())?;
    Ok(mem)
}
