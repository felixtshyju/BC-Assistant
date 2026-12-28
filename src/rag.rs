use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeChunk {
    pub source: String,
    pub text: String,
    pub tokens: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct KnowledgeHit {
    pub source: String,
    pub text: String,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct DocInfo {
    pub name: String,
    pub size_kb: f64,
}

#[derive(Clone)]
pub struct LocalKnowledgeBase {
    knowledge_dir: PathBuf,
    chunks: Arc<Mutex<Vec<KnowledgeChunk>>>,
    word_re: Regex,
}

impl LocalKnowledgeBase {
    pub fn new(knowledge_dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(&knowledge_dir);
        let kb = Self {
            knowledge_dir,
            chunks: Arc::new(Mutex::new(Vec::new())),
            word_re: Regex::new(r"[a-zA-Z0-9_\u0D00-\u0D7F]{2,}").unwrap(),
        };
        kb.rebuild();
        kb
    }

    fn tokenize(&self, text: &str) -> Vec<String> {
        self.word_re
            .find_iter(text)
            .map(|m| m.as_str().to_lowercase())
            .collect()
    }

    fn chunk_text(text: &str, size: usize, overlap: usize) -> Vec<String> {
        let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let chars: Vec<char> = collapsed.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let step = (size.saturating_sub(overlap)).max(100);
        let mut start = 0;
        while start < chars.len() {
            let end = (start + size).min(chars.len());
            let piece: String = chars[start..end].iter().collect();
            let trimmed = piece.trim().to_string();
            if !trimmed.is_empty() {
                out.push(trimmed);
            }
            if end >= chars.len() {
                break;
            }
            start += step;
        }
        out
    }

    fn read_file_text(path: &Path) -> String {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        if ext == "pdf" {
            if let Ok(doc) = lopdf::Document::load(path) {
                let pages: Vec<u32> = doc.get_pages().keys().copied().collect();
                if let Ok(text) = doc.extract_text(&pages) {
                    return text;
                }
            }
            return String::new();
        }

        const TEXT_EXTS: &[&str] = &[
            "txt", "md", "py", "rs", "toml", "json", "csv", "log", "ini", "yaml", "yml", "html", "js", "ts",
        ];
        if TEXT_EXTS.contains(&ext.as_str()) {
            return fs::read_to_string(path).unwrap_or_default();
        }
        String::new()
    }

    pub fn rebuild(&self) -> usize {
        let _ = fs::create_dir_all(&self.knowledge_dir);
        let mut all_chunks = Vec::new();
        let mut files = Vec::new();
        collect_files(&self.knowledge_dir, &mut files);
        files.sort();

        for path in files {
            let text = Self::read_file_text(&path);
            if text.is_empty() {
                continue;
            }
            let rel = path
                .strip_prefix(&self.knowledge_dir)
                .unwrap_or(&path)
                .to_string_lossy()
                .to_string();
            for piece in Self::chunk_text(&text, 550, 90) {
                let tokens = self.tokenize(&piece);
                if !tokens.is_empty() {
                    all_chunks.push(KnowledgeChunk {
                        source: rel.clone(),
                        text: piece,
                        tokens,
                    });
                }
            }
        }
        let count = all_chunks.len();
        if let Ok(mut guard) = self.chunks.lock() {
            *guard = all_chunks;
        }
        count
    }

    pub fn add_document(&self, filename: &str, content: &str) -> Result<usize, String> {
        let base_name = Path::new(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("note.md");
        let safe: String = base_name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let final_name = if safe.is_empty() {
            "note.md".to_string()
        } else if !safe.contains('.') {
            format!("{safe}.md")
        } else {
            safe
        };
        let dest = self.knowledge_dir.join(final_name);
        fs::write(dest, content).map_err(|e| e.to_string())?;
        Ok(self.rebuild())
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn list_documents(&self) -> Vec<DocInfo> {
        let mut files = Vec::new();
        collect_files(&self.knowledge_dir, &mut files);
        files.sort();
        files
            .into_iter()
            .filter_map(|p| {
                let sz = fs::metadata(&p).ok()?.len() as f64 / 1024.0;
                let rel = p
                    .strip_prefix(&self.knowledge_dir)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .to_string();
                Some(DocInfo {
                    name: rel,
                    size_kb: (sz * 10.0).round() / 10.0,
                })
            })
            .collect()
    }

    pub fn search(&self, query: &str, top_k: usize) -> Vec<KnowledgeHit> {
        let q_tokens = self.tokenize(query);
        let guard = self.chunks.lock().unwrap();
        if q_tokens.is_empty() || guard.is_empty() {
            return Vec::new();
        }

        let n_docs = guard.len() as f64;
        let avg_len = (guard.iter().map(|c| c.tokens.len()).sum::<usize>() as f64 / n_docs).max(1.0);
        let mut df: HashMap<String, usize> = HashMap::new();
        for c in guard.iter() {
            let uniq: HashSet<&String> = c.tokens.iter().collect();
            for term in uniq {
                *df.entry(term.clone()).or_insert(0) += 1;
            }
        }

        let k1 = 1.5;
        let b = 0.75;
        let mut scored = Vec::new();
        for c in guard.iter() {
            let mut tf: HashMap<&str, usize> = HashMap::new();
            for tok in &c.tokens {
                *tf.entry(tok.as_str()).or_insert(0) += 1;
            }
            let doc_len = c.tokens.len() as f64;
            let mut score = 0.0;
            for term in &q_tokens {
                if let Some(&freq_u) = tf.get(term.as_str()) {
                    let df_val = *df.get(term).unwrap_or(&0) as f64;
                    let idf = (1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5)).ln();
                    let freq = freq_u as f64;
                    let denom = freq + k1 * (1.0 - b + b * (doc_len / avg_len));
                    score += idf * ((freq * (k1 + 1.0)) / denom.max(1e-6));
                }
            }
            if score > 0.0 {
                scored.push((score, c));
            }
        }

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .take(top_k)
            .map(|(score, c)| KnowledgeHit {
                source: c.source.clone(),
                text: c.text.clone(),
                score: (score * 1000.0).round() / 1000.0,
            })
            .collect()
    }
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_files(&p, out);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
}
