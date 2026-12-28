use crate::config::Settings;
use std::collections::BTreeSet;
use std::os::windows::process::CommandExt;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, ProcessRefreshKind, RefreshKind, System};

const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceTier {
    Balanced,
    PowerSaver,
}

impl ResourceTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            ResourceTier::Balanced => "performance",
            ResourceTier::PowerSaver => "eco",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            ResourceTier::Balanced => "Balanced",
            ResourceTier::PowerSaver => "Power Saver",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SystemSnapshot {
    pub cpu_percent: f32,
    pub ram_used_gb: f64,
    pub ram_total_gb: f64,
    pub ram_percent: f32,
    pub gpu_name: String,
    pub gpu_util_percent: Option<f32>,
    pub vram_used_mb: Option<f32>,
    pub vram_free_mb: Option<f32>,
    pub vram_total_mb: Option<f32>,
    pub heavy_apps_running: Vec<String>,
    pub tier: ResourceTier,
    pub reason: String,
    pub mode_override: String,
}

struct MonitorInner {
    sys: System,
    mode_override: String,
    cached: Option<SystemSnapshot>,
    cached_at: Option<Instant>,
    self_gpu_active_fn: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
}

#[derive(Clone)]
pub struct ResourceMonitor {
    settings: Arc<Mutex<Settings>>,
    inner: Arc<Mutex<MonitorInner>>,
}

impl ResourceMonitor {
    pub fn new(settings: Settings) -> Self {
        let mode_override = settings.resources.mode.to_lowercase();
        let mut sys = System::new_with_specifics(
            RefreshKind::nothing()
                .with_cpu(CpuRefreshKind::everything())
                .with_memory(MemoryRefreshKind::everything())
                .with_processes(ProcessRefreshKind::nothing()),
        );
        sys.refresh_cpu_usage();
        Self {
            settings: Arc::new(Mutex::new(settings)),
            inner: Arc::new(Mutex::new(MonitorInner {
                sys,
                mode_override,
                cached: None,
                cached_at: None,
                self_gpu_active_fn: None,
            })),
        }
    }

    pub fn set_self_gpu_checker<F>(&self, f: F)
    where
        F: Fn() -> bool + Send + Sync + 'static,
    {
        if let Ok(mut guard) = self.inner.lock() {
            guard.self_gpu_active_fn = Some(Arc::new(f));
        }
    }

    pub fn set_mode(&self, mode: &str) -> Result<String, String> {
        let norm = mode.trim().to_lowercase();
        if !matches!(norm.as_str(), "auto" | "eco" | "performance") {
            return Err("Mode must be 'auto', 'eco', or 'performance'.".into());
        }
        if let Ok(mut guard) = self.inner.lock() {
            guard.mode_override = norm.clone();
            guard.cached = None;
        }
        Ok(norm)
    }

    pub fn mode_override(&self) -> String {
        self.inner
            .lock()
            .map(|g| g.mode_override.clone())
            .unwrap_or_else(|_| "auto".into())
    }

    pub fn snapshot(&self, force_refresh: bool) -> SystemSnapshot {
        let mut guard = self.inner.lock().unwrap();
        if !force_refresh {
            if let (Some(snap), Some(at)) = (&guard.cached, guard.cached_at) {
                if at.elapsed() < Duration::from_secs(6) {
                    return snap.clone();
                }
            }
        }

        guard.sys.refresh_cpu_usage();
        guard.sys.refresh_memory();
        guard.sys.refresh_processes_specifics(
            sysinfo::ProcessesToUpdate::All,
            true,
            ProcessRefreshKind::nothing(),
        );

        let cpu_percent = guard.sys.global_cpu_usage().clamp(0.0, 100.0);
        let total_bytes = guard.sys.total_memory() as f64;
        let used_bytes = guard.sys.used_memory() as f64;
        let ram_total_gb = total_bytes / (1024.0 * 1024.0 * 1024.0);
        let ram_used_gb = used_bytes / (1024.0 * 1024.0 * 1024.0);
        let ram_percent = if total_bytes > 0.0 {
            ((used_bytes / total_bytes) * 100.0) as f32
        } else {
            0.0
        };

        let res_cfg = self.settings.lock().unwrap().resources.clone();
        let heavy_targets: BTreeSet<String> = res_cfg
            .heavy_processes
            .iter()
            .map(|s| s.to_lowercase())
            .collect();

        let mut heavy_found = BTreeSet::new();
        for proc_info in guard.sys.processes().values() {
            let name = proc_info.name().to_string_lossy().to_lowercase();
            if heavy_targets.contains(&name) {
                heavy_found.insert(name);
            }
        }
        let heavy_apps_running: Vec<String> = heavy_found.into_iter().collect();

        let (gpu_name, gpu_util_percent, vram_used_mb, vram_free_mb, vram_total_mb) =
            query_nvidia_gpu();

        let self_gpu_active = guard
            .self_gpu_active_fn
            .as_ref()
            .map(|f| f())
            .unwrap_or(false);
        let effective_min_vram = if self_gpu_active {
            700.0
        } else {
            res_cfg.min_free_vram_mb
        };

        let (tier, reason) = if guard.mode_override == "eco" {
            (ResourceTier::PowerSaver, "Manual Power Saver".to_string())
        } else if guard.mode_override == "performance" {
            (ResourceTier::Balanced, "Manual Balanced".to_string())
        } else if !heavy_apps_running.is_empty() {
            (
                ResourceTier::PowerSaver,
                format!("Heavy app active ({})", heavy_apps_running.join(", ")),
            )
        } else if !self_gpu_active
            && gpu_util_percent.map(|u| u >= res_cfg.high_gpu_util_percent).unwrap_or(false)
        {
            (
                ResourceTier::PowerSaver,
                format!("High GPU load ({:.0}%)", gpu_util_percent.unwrap_or(0.0)),
            )
        } else if vram_free_mb.map(|v| v < effective_min_vram).unwrap_or(false) {
            (
                ResourceTier::PowerSaver,
                format!("Low free VRAM ({:.0} MB)", vram_free_mb.unwrap_or(0.0)),
            )
        } else if cpu_percent >= res_cfg.high_cpu_percent {
            (
                ResourceTier::PowerSaver,
                format!("High CPU load ({:.0}%)", cpu_percent),
            )
        } else {
            (ResourceTier::Balanced, "System resources healthy".to_string())
        };

        let snap = SystemSnapshot {
            cpu_percent: (cpu_percent * 10.0).round() / 10.0,
            ram_used_gb: (ram_used_gb * 10.0).round() / 10.0,
            ram_total_gb: (ram_total_gb * 10.0).round() / 10.0,
            ram_percent: ram_percent.round(),
            gpu_name,
            gpu_util_percent,
            vram_used_mb,
            vram_free_mb,
            vram_total_mb,
            heavy_apps_running,
            tier,
            reason,
            mode_override: guard.mode_override.clone(),
        };

        guard.cached = Some(snap.clone());
        guard.cached_at = Some(Instant::now());
        snap
    }

    pub fn format_summary(&self, force_refresh: bool) -> String {
        let s = self.snapshot(force_refresh);
        let mut parts = vec![
            format!("CPU is at {:.0}%", s.cpu_percent),
            format!(
                "RAM is {:.1} of {:.1} GB ({:.0}%)",
                s.ram_used_gb, s.ram_total_gb, s.ram_percent
            ),
        ];
        if let (Some(util), Some(free)) = (s.gpu_util_percent, s.vram_free_mb) {
            parts.push(format!(
                "GPU {} is at {:.0}% with {:.0} MB VRAM free",
                s.gpu_name, util, free
            ));
        }
        parts.push(format!("BC is in {} mode ({})", s.tier.label(), s.reason));
        parts.join(". ") + "."
    }
}

fn query_nvidia_gpu() -> (String, Option<f32>, Option<f32>, Option<f32>, Option<f32>) {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output();

    if let Ok(output) = out {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(line) = text.lines().next() {
                let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
                if parts.len() >= 5 {
                    return (
                        parts[0].to_string(),
                        parts[1].parse::<f32>().ok(),
                        parts[2].parse::<f32>().ok(),
                        parts[3].parse::<f32>().ok(),
                        parts[4].parse::<f32>().ok(),
                    );
                }
            }
        }
    }
    ("Unavailable".into(), None, None, None, None)
}
