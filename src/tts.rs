use crate::audio::{ensure_ort_initialized, play_f32_blocking};
use crate::config::{AppPaths, Settings};
use libloading::Library;
use ndarray::{Array1, Array2};
use ort::session::Session;
use ort::value::Tensor;
use regex::Regex;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::Read;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const KOKORO_VOCAB_JSON: &str = include_str!("../config/kokoro_vocab.json");

type EspeakInitFn = unsafe extern "C" fn(c_int, c_int, *const c_char, c_int) -> c_int;
type EspeakSetVoiceFn = unsafe extern "C" fn(*const c_char) -> c_int;
type EspeakTextToPhonemesFn =
    unsafe extern "C" fn(*mut *const c_void, c_int, c_int) -> *const c_char;

struct EspeakEngine {
    _lib: Library,
    set_voice: EspeakSetVoiceFn,
    to_phonemes: EspeakTextToPhonemesFn,
}

impl EspeakEngine {
    fn load(paths: &AppPaths) -> Result<Self, String> {
        let dll = paths.engine_dir.join("espeak").join("espeak-ng.dll");
        let data_dir = paths.engine_dir.join("espeak").join("espeak-ng-data");
        if !dll.exists() {
            return Err(format!("Missing espeak-ng.dll at {}", dll.display()));
        }
        unsafe {
            let lib = Library::new(&dll).map_err(|e| e.to_string())?;
            let init_fn: libloading::Symbol<EspeakInitFn> =
                lib.get(b"espeak_Initialize\0").map_err(|e| e.to_string())?;
            let set_voice_sym: libloading::Symbol<EspeakSetVoiceFn> =
                lib.get(b"espeak_SetVoiceByName\0").map_err(|e| e.to_string())?;
            let to_phon_sym: libloading::Symbol<EspeakTextToPhonemesFn> =
                lib.get(b"espeak_TextToPhonemes\0").map_err(|e| e.to_string())?;

            let data_c = CString::new(data_dir.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
            // 0x02 = AUDIO_OUTPUT_SYNCHRONOUS
            let res = init_fn(0x02, 0, data_c.as_ptr(), 0);
            if res <= 0 {
                return Err("espeak_Initialize failed".into());
            }

            let set_voice: EspeakSetVoiceFn = *set_voice_sym;
            let to_phonemes: EspeakTextToPhonemesFn = *to_phon_sym;
            Ok(Self {
                _lib: lib,
                set_voice,
                to_phonemes,
            })
        }
    }

    fn phonemize_clause(&self, clause: &str) -> String {
        let text_c = match CString::new(clause.trim()) {
            Ok(c) if !clause.trim().is_empty() => c,
            _ => return String::new(),
        };
        unsafe {
            let mut ptr = text_c.as_ptr() as *const c_void;
            let mut out = String::new();
            while !ptr.is_null() && *(ptr as *const u8) != 0 {
                let prev = ptr;
                // textmode=1 (UTF8), phonememode=0x02 (IPA)
                let res_ptr = (self.to_phonemes)(&mut ptr as *mut *const c_void, 1, 0x02);
                if !res_ptr.is_null() {
                    if let Ok(s) = CStr::from_ptr(res_ptr).to_str() {
                        if !out.is_empty() && !s.is_empty() {
                            out.push(' ');
                        }
                        out.push_str(s);
                    }
                }
                if ptr == prev {
                    break;
                }
            }
            out
        }
    }

    fn phonemize(&self, text: &str, lang: &str) -> String {
        let candidates: &[&str] = match lang {
            "en-gb" => &["gmw/en", "en-GB-x-rp", "en", "en-us"],
            _ => &["en-us", "gmw/en-US", "en", "gmw/en"],
        };
        let mut voice_ok = false;
        unsafe {
            for &cand in candidates {
                if let Ok(lang_c) = CString::new(cand) {
                    if (self.set_voice)(lang_c.as_ptr()) == 0 {
                        voice_ok = true;
                        break;
                    }
                }
            }
        }
        if !voice_ok {
            return String::new();
        }

        // Preserve sentence/clause punctuation for natural Kokoro prosody & batching
        let mut out = String::new();
        let mut buf = String::new();
        for ch in text.chars() {
            if matches!(ch, '.' | ',' | '!' | '?' | ';' | ':') {
                let p = self.phonemize_clause(&buf);
                buf.clear();
                if !p.is_empty() {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(p.trim());
                    out.push(ch);
                }
            } else {
                buf.push(ch);
            }
        }
        let tail = self.phonemize_clause(&buf);
        if !tail.is_empty() {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(tail.trim());
        }
        out
    }
}

pub(crate) struct KokoroEngine {
    session: Session,
    espeak: EspeakEngine,
    vocab: HashMap<char, i64>,
    voices: HashMap<String, Vec<f32>>,
    input_ids_mode: bool,
    speed_int_mode: bool,
}

impl KokoroEngine {
    pub(crate) fn load(paths: &AppPaths, threads: usize) -> Result<Self, String> {
        let env = ensure_ort_initialized(paths)
            .ok_or_else(|| "ONNX Runtime environment unavailable".to_string())?;
        let model_path = paths.models_dir.join("voice").join("kokoro").join("kokoro-v1.0.onnx");
        let voices_path = paths.models_dir.join("voice").join("kokoro").join("voices-v1.0.bin");
        if !model_path.exists() || !voices_path.exists() {
            return Err("Kokoro ONNX model files missing in models/voice/kokoro/".into());
        }

        let session = Session::builder(env)
            .map_err(|e| e.to_string())?
            .with_intra_threads(threads.clamp(1, 4))
            .map_err(|e| e.to_string())?
            .with_inter_threads(1)
            .map_err(|e| e.to_string())?
            .commit_from_file(&model_path)
            .map_err(|e| e.to_string())?;

        let mut input_ids_mode = false;
        let mut speed_int_mode = false;
        for inp in session.inputs() {
            if inp.name() == "input_ids" {
                input_ids_mode = true;
            }
            if inp.name() == "speed" {
                let dbg = format!("{:?}", inp.dtype());
                speed_int_mode = dbg.contains("Int");
            }
        }

        let raw_vocab: HashMap<String, i64> =
            serde_json::from_str(KOKORO_VOCAB_JSON).map_err(|e| e.to_string())?;
        let mut vocab = HashMap::new();
        for (k, v) in raw_vocab {
            if let Some(ch) = k.chars().next() {
                vocab.insert(ch, v);
            }
        }

        let voices = load_npz_voices(&voices_path)?;
        let espeak = EspeakEngine::load(paths)?;

        Ok(Self {
            session,
            espeak,
            vocab,
            voices,
            input_ids_mode,
            speed_int_mode,
        })
    }

    pub fn synthesize(&mut self, text: &str, voice: &str, speed: f32) -> Result<Vec<f32>, String> {
        let lang = if voice.starts_with('b') { "en-gb" } else { "en-us" };
        let style_data = self
            .voices
            .get(voice)
            .or_else(|| self.voices.get("bm_george"))
            .or_else(|| self.voices.values().next())
            .ok_or_else(|| "No voices found in voices-v1.0.bin".to_string())?
            .clone();

        let raw_phonemes = self.espeak.phonemize(text, lang);
        let filtered: String = raw_phonemes
            .chars()
            .filter(|c| self.vocab.contains_key(c))
            .collect();
        let phonemes = filtered.trim();
        if phonemes.is_empty() {
            return Ok(Vec::new());
        }

        let batches = split_phoneme_batches(phonemes, 500);
        let speed = speed.clamp(0.6, 1.8);
        let mut full_audio = Vec::new();

        for batch in batches {
            let mut toks: Vec<i64> = batch
                .chars()
                .filter_map(|c| self.vocab.get(&c).copied())
                .take(510)
                .collect();
            if toks.is_empty() {
                continue;
            }
            let n_toks = toks.len();
            let mut padded = Vec::with_capacity(n_toks + 2);
            padded.push(0);
            padded.append(&mut toks);
            padded.push(0);

            // Voices tensor shape is (510, 1, 256) flattened -> 256 floats at index n_toks
            let style_idx = n_toks.min(509);
            let offset = style_idx * 256;
            if offset + 256 > style_data.len() {
                continue;
            }
            let style_slice = style_data[offset..offset + 256].to_vec();

            let tokens_arr =
                Array2::from_shape_vec((1, padded.len()), padded).map_err(|e| e.to_string())?;
            let style_arr =
                Array2::from_shape_vec((1, 256), style_slice).map_err(|e| e.to_string())?;

            let tokens_t = Tensor::from_array(tokens_arr).map_err(|e| e.to_string())?;
            let style_t = Tensor::from_array(style_arr).map_err(|e| e.to_string())?;

            let outputs = if self.input_ids_mode && self.speed_int_mode {
                let sp = Array1::from_vec(vec![speed.round() as i32]);
                let sp_t = Tensor::from_array(sp).map_err(|e| e.to_string())?;
                self.session
                    .run(ort::inputs!["input_ids" => tokens_t, "style" => style_t, "speed" => sp_t])
                    .map_err(|e| e.to_string())?
            } else if self.input_ids_mode {
                let sp = Array1::from_vec(vec![speed]);
                let sp_t = Tensor::from_array(sp).map_err(|e| e.to_string())?;
                self.session
                    .run(ort::inputs!["input_ids" => tokens_t, "style" => style_t, "speed" => sp_t])
                    .map_err(|e| e.to_string())?
            } else {
                let sp = Array1::from_vec(vec![speed]);
                let sp_t = Tensor::from_array(sp).map_err(|e| e.to_string())?;
                self.session
                    .run(ort::inputs!["tokens" => tokens_t, "style" => style_t, "speed" => sp_t])
                    .map_err(|e| e.to_string())?
            };

            if let Ok((_, audio_slice)) = outputs[0].try_extract_tensor::<f32>() {
                full_audio.extend_from_slice(trim_silence(audio_slice, 0.008));
            }
        }
        Ok(full_audio)
    }
}

fn trim_silence(samples: &[f32], threshold: f32) -> &[f32] {
    let start = samples.iter().position(|&x| x.abs() > threshold).unwrap_or(0);
    let end = samples
        .iter()
        .rposition(|&x| x.abs() > threshold)
        .map(|i| (i + 1).min(samples.len()))
        .unwrap_or(samples.len());
    if start >= end {
        &[]
    } else {
        &samples[start..end]
    }
}

fn split_phoneme_batches(phonemes: &str, max_len: usize) -> Vec<String> {
    let mut batches = Vec::new();
    let mut current = String::new();
    for word in phonemes.split_inclusive(&['.', ',', '!', '?', ';'][..]) {
        let w = word.trim();
        if w.is_empty() {
            continue;
        }
        if current.chars().count() + w.chars().count() + 1 >= max_len {
            if !current.is_empty() {
                batches.push(current.trim().to_string());
                current.clear();
            }
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(w);
    }
    if !current.trim().is_empty() {
        batches.push(current.trim().to_string());
    }
    batches
}

fn load_npz_voices(path: &Path) -> Result<HashMap<String, Vec<f32>>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    let mut out = HashMap::new();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let name = entry.name().trim_end_matches(".npy").to_string();
        let mut buf = Vec::new();
        entry.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        if buf.len() < 12 || &buf[..6] != b"\x93NUMPY" {
            continue;
        }
        let major = buf[6];
        let hdr_len = if major == 1 {
            u16::from_le_bytes([buf[8], buf[9]]) as usize + 10
        } else {
            u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize + 12
        };
        if hdr_len >= buf.len() {
            continue;
        }
        let floats: Vec<f32> = buf[hdr_len..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        out.insert(name, floats);
    }
    Ok(out)
}

pub fn clean_for_speech(text: &str) -> String {
    let re_code = Regex::new(r"(?s)```.*?```").unwrap();
    let re_inline = Regex::new(r"`([^`]+)`").unwrap();
    let re_link = Regex::new(r"\[([^\]]+)\]\([^)]+\)").unwrap();
    let re_url = Regex::new(r"https?://\S+").unwrap();
    let re_sym = Regex::new(r"[*_~#>]+").unwrap();
    let re_ws = Regex::new(r"\s+").unwrap();

    let t = re_code.replace_all(text, " Code omitted. ");
    let t = re_inline.replace_all(&t, "$1");
    let t = re_link.replace_all(&t, "$1");
    let t = re_url.replace_all(&t, "");
    let t = re_sym.replace_all(&t, " ");
    let t = t.replace("B.C.", "BC");
    re_ws.replace_all(&t, " ").trim().to_string()
}

pub struct VoiceSpeaker {
    tx: mpsc::Sender<Option<String>>,
    stop_flag: Arc<AtomicBool>,
    pub is_speaking: Arc<AtomicBool>,
    pub tts_level: Arc<AtomicU32>,
    pending_count: Arc<AtomicU32>,
    last_finished: Arc<Mutex<Instant>>,
}

impl VoiceSpeaker {
    pub fn new(
        paths: AppPaths,
        settings: Arc<Mutex<Settings>>,
        on_speaking_change: Option<Arc<dyn Fn(bool) + Send + Sync>>,
    ) -> Self {
        let (tx, rx) = mpsc::channel::<Option<String>>();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let is_speaking = Arc::new(AtomicBool::new(false));
        let tts_level = Arc::new(AtomicU32::new(0));
        let pending_count = Arc::new(AtomicU32::new(0));
        let last_finished = Arc::new(Mutex::new(Instant::now() - Duration::from_secs(5)));

        let stop_w = Arc::clone(&stop_flag);
        let speaking_w = Arc::clone(&is_speaking);
        let lvl_w = Arc::clone(&tts_level);
        let pend_w = Arc::clone(&pending_count);
        let fin_w = Arc::clone(&last_finished);
        let set_w = Arc::clone(&settings);

        std::thread::spawn(move || {
            let mut kokoro: Option<KokoroEngine> = None;
            while let Ok(item) = rx.recv() {
                let Some(text) = item else {
                    break;
                };
                if !stop_w.load(Ordering::Relaxed) {
                    speaking_w.store(true, Ordering::Relaxed);
                    if let Some(cb) = &on_speaking_change {
                        cb(true);
                    }
                    let tts_cfg = set_w.lock().unwrap().tts.clone();
                    if kokoro.is_none() {
                        match KokoroEngine::load(&paths, tts_cfg.cpu_threads) {
                            Ok(k) => kokoro = Some(k),
                            Err(e) => eprintln!("[TTS load warning] {e}"),
                        }
                    }
                    if let Some(k) = &mut kokoro {
                        match k.synthesize(&text, &tts_cfg.kokoro_voice, tts_cfg.kokoro_speed) {
                            Ok(samples) if !samples.is_empty() => {
                                let _ = play_f32_blocking(&samples, 24000, &stop_w, &lvl_w);
                            }
                            Err(e) => eprintln!("[TTS synth warning] {e}"),
                            _ => {}
                        }
                    }
                }
                if let Ok(mut f) = fin_w.lock() {
                    *f = Instant::now();
                }
                let prev = pend_w.fetch_sub(1, Ordering::Relaxed);
                if prev <= 1 {
                    speaking_w.store(false, Ordering::Relaxed);
                    if let Some(cb) = &on_speaking_change {
                        cb(false);
                    }
                }
            }
        });

        Self {
            tx,
            stop_flag,
            is_speaking,
            tts_level,
            pending_count,
            last_finished,
        }
    }

    pub fn is_busy_or_cooldown(&self) -> bool {
        if self.is_speaking.load(Ordering::Relaxed) || self.pending_count.load(Ordering::Relaxed) > 0 {
            return true;
        }
        self.last_finished
            .lock()
            .map(|t| t.elapsed() < Duration::from_millis(250))
            .unwrap_or(false)
    }

    pub fn speak(&self, text: &str) {
        let cleaned = clean_for_speech(text);
        if cleaned.is_empty() {
            return;
        }
        self.stop_flag.store(false, Ordering::Relaxed);
        self.pending_count.fetch_add(1, Ordering::Relaxed);
        let _ = self.tx.send(Some(cleaned));
    }

    pub fn wait_until_done(&self) {
        while self.pending_count.load(Ordering::Relaxed) > 0
            || self.is_speaking.load(Ordering::Relaxed)
        {
            std::thread::sleep(Duration::from_millis(30));
        }
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.tts_level.store(0.0f32.to_bits(), Ordering::Relaxed);
    }

    pub fn shutdown(&self) {
        self.stop();
        let _ = self.tx.send(None);
    }
}
