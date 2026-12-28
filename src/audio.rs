use crate::config::{AppPaths, Settings};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, SampleRate, Stream, StreamConfig};
use ndarray::{Array2, Array3};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

static ORT_ENV: std::sync::OnceLock<Option<Environment>> = std::sync::OnceLock::new();

pub fn ensure_ort_initialized(paths: &AppPaths) -> Option<&'static Environment> {
    ORT_ENV
        .get_or_init(|| {
            let dll_path = paths.engine_dir.join("onnx").join("onnxruntime.dll");
            if dll_path.exists() {
                if let Ok(builder) = ort::init_from(dll_path) {
                    return builder.with_name("bc_assistant").build().ok();
                }
            }
            ort::init().with_name("bc_assistant").build().ok()
        })
        .as_ref()
}

/// Anti-aliased windowed-sinc / decimation resampler to 16 kHz mono i16.
pub fn resample_i16_to_16k(input: &[i16], src_rate: u32) -> Vec<i16> {
    if input.is_empty() || src_rate == 16000 {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / 16000.0;
    let out_len = ((input.len() as f64) / ratio).floor() as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let cutoff = 0.45 / ratio.max(1.0);
    let half_width = 8isize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let center = (i as f64) * ratio;
        let center_idx = center.floor() as isize;
        let mut acc = 0.0f64;
        let mut norm = 0.0f64;
        for k in (center_idx - half_width)..=(center_idx + half_width) {
            if k < 0 || (k as usize) >= input.len() {
                continue;
            }
            let x = (k as f64) - center;
            let sinc = if x.abs() < 1e-6 {
                2.0 * cutoff
            } else {
                (2.0 * std::f64::consts::PI * cutoff * x).sin() / (std::f64::consts::PI * x)
            };
            let win_arg = std::f64::consts::PI * (x / (half_width as f64 + 1.0));
            let hann = 0.5 * (1.0 + win_arg.cos());
            let w = sinc * hann;
            acc += (input[k as usize] as f64) * w;
            norm += w;
        }
        let sample = if norm.abs() > 1e-9 { acc / norm } else { 0.0 };
        out.push(sample.clamp(-32768.0, 32767.0) as i16);
    }
    out
}

pub(crate) struct SileroVad {
    session: Session,
    h: Array3<f32>,
    c: Array3<f32>,
    context: Vec<f32>,
}

impl SileroVad {
    pub(crate) fn try_load(paths: &AppPaths) -> Option<Self> {
        let env = ensure_ort_initialized(paths)?;
        let model_path = paths.engine_dir.join("onnx").join("silero_vad_v6.onnx");
        if !model_path.exists() {
            return None;
        }
        let session = Session::builder(env)
            .ok()?
            .with_intra_threads(1)
            .ok()?
            .with_inter_threads(1)
            .ok()?
            .commit_from_file(model_path)
            .ok()?;

        Some(Self {
            session,
            h: Array3::zeros((1, 1, 128)),
            c: Array3::zeros((1, 1, 128)),
            context: vec![0.0f32; 64],
        })
    }

    fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
        self.context.fill(0.0);
    }

    pub(crate) fn prob(&mut self, chunk_512: &[i16]) -> f32 {
        if chunk_512.len() != 512 {
            return 0.0;
        }
        let mut inp_vec = Vec::with_capacity(64 + 512);
        inp_vec.extend_from_slice(&self.context);
        for &s in chunk_512 {
            inp_vec.push((s as f32) / 32768.0);
        }
        self.context.copy_from_slice(&inp_vec[512..576]);

        let inp_arr = match Array2::from_shape_vec((1, 576), inp_vec) {
            Ok(a) => a,
            Err(_) => return 0.0,
        };
        let inp_t = match Tensor::from_array(inp_arr) {
            Ok(t) => t,
            Err(_) => return 0.0,
        };
        let h_t = match Tensor::from_array(self.h.clone()) {
            Ok(t) => t,
            Err(_) => return 0.0,
        };
        let c_t = match Tensor::from_array(self.c.clone()) {
            Ok(t) => t,
            Err(_) => return 0.0,
        };

        let outputs = match self
            .session
            .run(ort::inputs!["input" => inp_t, "h" => h_t, "c" => c_t])
        {
            Ok(o) => o,
            Err(_) => return 0.0,
        };

        let prob = outputs[0]
            .try_extract_tensor::<f32>()
            .ok()
            .and_then(|(_, data)| data.first().copied())
            .unwrap_or(0.0);

        if let Ok((shape, data)) = outputs[1].try_extract_tensor::<f32>() {
            if data.len() == 128 && shape.len() == 3 {
                if let Ok(arr) = Array3::from_shape_vec((1, 1, 128), data.to_vec()) {
                    self.h = arr;
                }
            }
        }
        if let Ok((shape, data)) = outputs[2].try_extract_tensor::<f32>() {
            if data.len() == 128 && shape.len() == 3 {
                if let Ok(arr) = Array3::from_shape_vec((1, 1, 128), data.to_vec()) {
                    self.c = arr;
                }
            }
        }
        prob
    }
}

pub struct AudioCapture {
    _stream: Option<Stream>,
    rx: mpsc::Receiver<Vec<i16>>,
    vad: Option<SileroVad>,
    settings: Arc<Mutex<Settings>>,
    pub paused: Arc<AtomicBool>,
    pub mic_level: Arc<AtomicU32>,
    speaker_busy: Arc<AtomicBool>,
    noise_floor: f32,
}

impl AudioCapture {
    pub fn start(
        paths: &AppPaths,
        settings: Arc<Mutex<Settings>>,
        speaker_busy: Arc<AtomicBool>,
        paused: Arc<AtomicBool>,
        mic_level: Arc<AtomicU32>,
    ) -> Result<Self, String> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| "No microphone input device found".to_string())?;

        let mut chosen_rate = 16000u32;
        let mut chosen_channels = 1u16;
        let mut chosen_fmt = SampleFormat::I16;

        let config_16k = StreamConfig {
            channels: 1,
            sample_rate: SampleRate(16000),
            buffer_size: cpal::BufferSize::Default,
        };
        let config_to_use = if device
            .supported_input_configs()
            .map(|mut cfgs| {
                cfgs.any(|c| {
                    c.channels() == 1
                        && c.min_sample_rate().0 <= 16000
                        && c.max_sample_rate().0 >= 16000
                })
            })
            .unwrap_or(false)
        {
            config_16k
        } else {
            let def = device.default_input_config().map_err(|e| e.to_string())?;
            chosen_rate = def.sample_rate().0;
            chosen_channels = def.channels();
            chosen_fmt = def.sample_format();
            def.into()
        };

        let (tx, rx) = mpsc::sync_channel::<Vec<i16>>(180);
        let paused_cb = Arc::clone(&paused);
        let busy_cb = Arc::clone(&speaker_busy);
        let lvl_push = Arc::clone(&mic_level);
        let lvl_cb = Arc::clone(&mic_level);

        let err_fn = |err| {
            eprintln!("[Audio input warning] {err}");
        };

        let push_chunk = move |mono_16k: Vec<i16>| {
            if mono_16k.is_empty() {
                return;
            }
            let sum_sq: f32 = mono_16k.iter().map(|&s| (s as f32) * (s as f32)).sum();
            let rms = (sum_sq / mono_16k.len() as f32).sqrt();
            lvl_push.store((rms / 3200.0).min(1.0).to_bits(), Ordering::Relaxed);
            let _ = tx.try_send(mono_16k);
        };

        let stream = match chosen_fmt {
            SampleFormat::I16 => {
                let p = push_chunk;
                device
                    .build_input_stream(
                        &config_to_use,
                        move |data: &[i16], _| {
                            if paused_cb.load(Ordering::Relaxed) || busy_cb.load(Ordering::Relaxed) {
                                lvl_cb.store(0.0f32.to_bits(), Ordering::Relaxed);
                                return;
                            }
                            let mono: Vec<i16> = if chosen_channels <= 1 {
                                data.to_vec()
                            } else {
                                data.chunks(chosen_channels as usize).map(|c| c[0]).collect()
                            };
                            let out = resample_i16_to_16k(&mono, chosen_rate);
                            p(out);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| e.to_string())?
            }
            SampleFormat::F32 => {
                let p = push_chunk;
                device
                    .build_input_stream(
                        &config_to_use,
                        move |data: &[f32], _| {
                            if paused_cb.load(Ordering::Relaxed) || busy_cb.load(Ordering::Relaxed) {
                                lvl_cb.store(0.0f32.to_bits(), Ordering::Relaxed);
                                return;
                            }
                            let mono: Vec<i16> = data
                                .chunks(chosen_channels.max(1) as usize)
                                .map(|c| (c[0].clamp(-1.0, 1.0) * 32767.0) as i16)
                                .collect();
                            let out = resample_i16_to_16k(&mono, chosen_rate);
                            p(out);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| e.to_string())?
            }
            _ => return Err("Unsupported microphone sample format".into()),
        };

        stream.play().map_err(|e| e.to_string())?;
        let vad = SileroVad::try_load(paths);

        Ok(Self {
            _stream: Some(stream),
            rx,
            vad,
            settings,
            paused,
            mic_level,
            speaker_busy,
            noise_floor: 90.0,
        })
    }

    pub fn flush(&mut self) {
        while self.rx.try_recv().is_ok() {}
        if let Some(v) = &mut self.vad {
            v.reset();
        }
    }

    pub fn listen_utterance(
        &mut self,
        sleep_mode: bool,
        stop_flag: &AtomicBool,
        timeout: Duration,
    ) -> Option<Vec<i16>> {
        let cfg = self.settings.lock().unwrap().audio.clone();
        let silence_limit = if sleep_mode {
            cfg.silence_seconds_sleep
        } else {
            cfg.silence_seconds_awake
        };
        let pre_roll_frames = (cfg.pre_roll_ms / 32).max(1);
        let mut pre_roll: VecDeque<Vec<i16>> = VecDeque::with_capacity(pre_roll_frames + 1);
        let mut pending_samples: Vec<i16> = Vec::with_capacity(1024);
        let mut recorded: Vec<i16> = Vec::new();

        let mut recording = false;
        let mut consecutive_speech = 0u32;
        let mut speech_frames = 0usize;
        let mut silent_frames = 0usize;
        let wait_start = Instant::now();
        let mut last_voice_at = Instant::now();

        loop {
            if stop_flag.load(Ordering::Relaxed) {
                return None;
            }
            if self.paused.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(80));
                return None;
            }
            if !recording && wait_start.elapsed() >= timeout {
                return None;
            }

            let chunk = match self.rx.recv_timeout(Duration::from_millis(120)) {
                Ok(c) => c,
                Err(_) => {
                    if recording && last_voice_at.elapsed().as_secs_f32() >= silence_limit {
                        break;
                    }
                    continue;
                }
            };

            if self.speaker_busy.load(Ordering::Relaxed) {
                pre_roll.clear();
                pending_samples.clear();
                if recording {
                    recorded.clear();
                    recording = false;
                    consecutive_speech = 0;
                    if let Some(v) = &mut self.vad {
                        v.reset();
                    }
                }
                continue;
            }

            pending_samples.extend_from_slice(&chunk);
            while pending_samples.len() >= 512 {
                let frame: Vec<i16> = pending_samples.drain(..512).collect();
                let rms = (frame.iter().map(|&s| (s as f32) * (s as f32)).sum::<f32>() / 512.0).sqrt();

                let is_voice = if let Some(vad) = &mut self.vad {
                    if !recording && rms < 70.0 {
                        false
                    } else {
                        let p = vad.prob(&frame);
                        let thresh = if recording {
                            cfg.vad_neg_threshold
                        } else {
                            cfg.vad_threshold
                        };
                        p >= thresh
                    }
                } else {
                    let threshold = (self.noise_floor * cfg.energy_multiplier)
                        .max(cfg.min_rms_threshold)
                        .min(3500.0);
                    if !recording && rms < threshold {
                        self.noise_floor = (0.96 * self.noise_floor + 0.04 * rms).clamp(40.0, 2500.0);
                    }
                    rms >= if recording { threshold * 0.72 } else { threshold }
                };

                if !recording {
                    if pre_roll.len() >= pre_roll_frames {
                        pre_roll.pop_front();
                    }
                    pre_roll.push_back(frame);
                    if is_voice {
                        consecutive_speech += 1;
                        if consecutive_speech >= 2 {
                            recording = true;
                            last_voice_at = Instant::now();
                            for pr in pre_roll.drain(..) {
                                recorded.extend_from_slice(&pr);
                            }
                            speech_frames = recorded.len() / 512;
                            silent_frames = 0;
                        }
                    } else {
                        consecutive_speech = 0;
                    }
                } else {
                    recorded.extend_from_slice(&frame);
                    speech_frames += 1;
                    if is_voice {
                        last_voice_at = Instant::now();
                        silent_frames = 0;
                    } else {
                        silent_frames += 1;
                    }
                    let total_sec = (speech_frames as f32) * 0.032;
                    let silence_sec = (silent_frames as f32) * 0.032;
                    if silence_sec >= silence_limit || total_sec >= cfg.max_record_seconds {
                        if (recorded.len() as f32 / 16000.0) < cfg.min_speech_seconds {
                            return None;
                        }
                        return Some(recorded);
                    }
                }
            }
        }

        if recorded.is_empty() || (recorded.len() as f32 / 16000.0) < cfg.min_speech_seconds {
            return None;
        }
        Some(recorded)
    }
}

/// Play float32 samples at given rate via native WASAPI speaker output with live RMS metering.
pub fn play_f32_blocking(
    samples: &[f32],
    sample_rate: u32,
    stop_flag: &AtomicBool,
    level_out: &AtomicU32,
) -> Result<(), String> {
    if samples.is_empty() {
        return Ok(());
    }
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "No speaker output device found".to_string())?;
    let def_cfg = device.default_output_config().map_err(|e| e.to_string())?;
    let out_channels = def_cfg.channels().max(1) as usize;
    let out_rate = def_cfg.sample_rate().0;

    // Resample Kokoro 24kHz -> device native rate if needed via linear interpolation
    let resampled: Vec<f32> = if out_rate == sample_rate {
        samples.to_vec()
    } else {
        let ratio = sample_rate as f64 / out_rate as f64;
        let out_len = ((samples.len() as f64) / ratio).floor() as usize;
        (0..out_len)
            .map(|i| {
                let pos = (i as f64) * ratio;
                let idx = (pos.floor() as usize).min(samples.len().saturating_sub(1));
                let next = (idx + 1).min(samples.len().saturating_sub(1));
                let frac = (pos - (idx as f64)) as f32;
                samples[idx] * (1.0 - frac) + samples[next] * frac
            })
            .collect()
    };

    let pos = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let pos_cb = Arc::clone(&pos);
    let done_cb = Arc::clone(&done);
    let data = Arc::new(resampled);
    let data_cb = Arc::clone(&data);

    let cfg: StreamConfig = def_cfg.into();
    let stream = device
        .build_output_stream(
            &cfg,
            move |out: &mut [f32], _| {
                let frames = out.len() / out_channels;
                let start = pos_cb.fetch_add(frames, Ordering::Relaxed);
                for f in 0..frames {
                    let s = if start + f < data_cb.len() {
                        data_cb[start + f]
                    } else {
                        0.0
                    };
                    for ch in 0..out_channels {
                        out[f * out_channels + ch] = s;
                    }
                }
                if start + frames >= data_cb.len() {
                    done_cb.store(true, Ordering::Relaxed);
                }
            },
            |e| eprintln!("[Audio output warning] {e}"),
            None,
        )
        .map_err(|e| e.to_string())?;

    stream.play().map_err(|e| e.to_string())?;
    let total_len = data.len();
    while !done.load(Ordering::Relaxed) && !stop_flag.load(Ordering::Relaxed) {
        let cur = pos.load(Ordering::Relaxed).min(total_len);
        let end = (cur + 1024).min(total_len);
        if end > cur {
            let slice = &data[cur..end];
            let rms = (slice.iter().map(|&v| v * v).sum::<f32>() / slice.len() as f32).sqrt();
            level_out.store((rms * 3.8).min(1.0).to_bits(), Ordering::Relaxed);
        }
        std::thread::sleep(Duration::from_millis(35));
    }
    level_out.store(0.0f32.to_bits(), Ordering::Relaxed);
    Ok(())
}

pub fn play_soft_chime(wake: bool) {
    let wake_copy = wake;
    std::thread::spawn(move || {
        let sr = 24000u32;
        let dur = 0.075f32;
        let n = (sr as f32 * dur) as usize;
        let (f1, f2) = if wake_copy { (587.3f32, 880.0f32) } else { (659.2f32, 440.0f32) };
        let mut samples = Vec::with_capacity(n * 2);
        for freq in [f1, f2] {
            for i in 0..n {
                let t = i as f32 / sr as f32;
                let env = (std::f32::consts::PI * t / dur).sin();
                samples.push(0.09 * env * (2.0 * std::f32::consts::PI * freq * t).sin());
            }
        }
        let dummy_stop = AtomicBool::new(false);
        let dummy_lvl = AtomicU32::new(0);
        let _ = play_f32_blocking(&samples, sr, &dummy_stop, &dummy_lvl);
    });
}
