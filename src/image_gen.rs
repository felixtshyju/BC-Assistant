use crate::config::AppPaths;
use ab_glyph::{FontArc, PxScale};
use chrono::Local;
use image::{ImageBuffer, Rgba, RgbaImage};
use std::fs;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Clone)]
pub struct LocalImageGenerator {
    paths: AppPaths,
    on_before_generate: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl LocalImageGenerator {
    pub fn new(paths: AppPaths, on_before_generate: Option<Arc<dyn Fn() + Send + Sync>>) -> Self {
        Self {
            paths,
            on_before_generate,
        }
    }

    fn find_sd_exe(&self) -> Option<PathBuf> {
        let dir = self.paths.engine_dir.join("sd-cpp");
        for name in ["sd-cli.exe", "sd.exe"] {
            let p = dir.join(name);
            if p.exists() {
                return Some(p);
            }
        }
        None
    }

    fn find_llm_encoder(&self) -> Option<PathBuf> {
        let dir = self.paths.models_dir.join("llm");
        let mut files: Vec<PathBuf> = fs::read_dir(&dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("gguf"))
            .collect();
        files.sort();
        for pat in ["qwen3-4b", "qwen"] {
            for f in &files {
                let low = f.file_name()?.to_string_lossy().to_lowercase();
                if low.contains(pat) && !low.contains("vl") && !low.contains("mmproj") {
                    return Some(f.clone());
                }
            }
        }
        None
    }

    fn find_diffusion_model(&self) -> Option<PathBuf> {
        let dir = self.paths.models_dir.join("image");
        let mut files: Vec<PathBuf> = fs::read_dir(&dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .collect();
        files.sort();
        for f in files {
            let low = f.file_name()?.to_string_lossy().to_lowercase();
            if (low.ends_with(".gguf") || low.ends_with(".safetensors")) && low != "ae.safetensors" {
                return Some(f);
            }
        }
        None
    }

    fn find_vae(&self) -> Option<PathBuf> {
        let p = self.paths.models_dir.join("image").join("ae.safetensors");
        p.exists().then_some(p)
    }

    pub fn is_ready(&self) -> bool {
        self.find_sd_exe().is_some()
            && self.find_diffusion_model().is_some()
            && self.find_llm_encoder().is_some()
            && self.find_vae().is_some()
    }

    pub fn generate(
        &self,
        prompt: &str,
        style: &str,
        width: u32,
        height: u32,
        steps: u32,
        overlay_title: &str,
        overlay_badge: &str,
    ) -> Result<(String, PathBuf), String> {
        let sd_exe = self
            .find_sd_exe()
            .ok_or_else(|| "Image engine sd-cli.exe not found in engine/sd-cpp/.".to_string())?;
        let diff_model = self
            .find_diffusion_model()
            .ok_or_else(|| "Z-Image-Turbo model not found in models/image/.".to_string())?;
        let llm_enc = self
            .find_llm_encoder()
            .ok_or_else(|| "Qwen text encoder GGUF not found in models/llm/.".to_string())?;
        let vae = self
            .find_vae()
            .ok_or_else(|| "ae.safetensors VAE not found in models/image/.".to_string())?;

        let clean_prompt = prompt.trim();
        if clean_prompt.is_empty() {
            return Err("Please provide a prompt describing the image.".into());
        }

        let w = ((width / 16) * 16).clamp(512, 1536);
        let h = ((height / 16) * 16).clamp(512, 1536);
        let steps = steps.clamp(4, 16);

        let suffix = match style {
            "cinematic_thumbnail" => ", high contrast dramatic studio lighting, ultra sharp, vibrant focal point, youtube thumbnail style",
            "photorealistic" => ", photorealistic, natural lighting, 35mm lens, sharp detail",
            "digital_art" => ", sleek modern digital illustration, crisp edges, rich color palette",
            "gaming" => ", intense esports atmosphere, neon rim lighting, dynamic composition, sharp focus",
            _ => "",
        };
        let full_prompt = format!("{clean_prompt}{suffix}");

        let _ = fs::create_dir_all(&self.paths.thumbnails_dir);
        let slug: String = clean_prompt
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>()
            .trim_matches('_')
            .chars()
            .take(28)
            .collect();
        let slug = if slug.is_empty() { "ai_image".into() } else { slug };
        let ts = Local::now().format("%Y%m%d_%H%M%S");
        let out_path = self.paths.thumbnails_dir.join(format!("ai_{slug}_{ts}.png"));

        if let Some(cb) = &self.on_before_generate {
            cb();
        }

        let sd_dir = sd_exe.parent().unwrap();
        let output = Command::new(&sd_exe)
            .current_dir(sd_dir)
            .args([
                "--diffusion-model",
                &diff_model.to_string_lossy(),
                "--llm",
                &llm_enc.to_string_lossy(),
                "--vae",
                &vae.to_string_lossy(),
                "-p",
                &full_prompt,
                "--cfg-scale",
                "1.0",
                "--steps",
                &steps.to_string(),
                "-W",
                &w.to_string(),
                "-H",
                &h.to_string(),
                "-t",
                "4",
                "--offload-to-cpu",
                "--attn-type",
                "off,diffusion=flash",
                "--vae-tiling",
                "-o",
                &out_path.to_string_lossy(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| format!("Failed to start sd-cli.exe: {e}"))?;

        if !output.status.success() || !out_path.exists() {
            let err = String::from_utf8_lossy(&output.stderr);
            let tail = err.lines().rev().take(3).collect::<Vec<_>>().join(" ");
            return Err(format!("AI image generation failed: {tail}"));
        }

        if !overlay_title.trim().is_empty() || !overlay_badge.trim().is_empty() {
            apply_overlay_to_png(&out_path, overlay_title.trim(), overlay_badge.trim());
        }

        let msg = format!(
            "Generated {w}x{h} AI image at {}.",
            out_path.file_name().unwrap().to_string_lossy()
        );
        Ok((msg, out_path))
    }

    pub fn create_quick_thumbnail(
        &self,
        title: &str,
        subtitle: &str,
        badge: &str,
        theme: &str,
    ) -> Result<(String, PathBuf), String> {
        let _ = fs::create_dir_all(&self.paths.thumbnails_dir);
        let slug: String = title
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>()
            .trim_matches('_')
            .chars()
            .take(28)
            .collect();
        let slug = if slug.is_empty() { "thumb".into() } else { slug };
        let ts = Local::now().format("%Y%m%d_%H%M%S");
        let out_path = self.paths.thumbnails_dir.join(format!("thumb_{slug}_{ts}.png"));

        let (c1, c2, accent, badge_bg) = match theme {
            "cyber_neon" => ([20u8, 7, 38], [42u8, 10, 74], [255u8, 46, 147], [0u8, 210, 185]),
            "fire_gaming" => ([24, 10, 8], [59, 17, 11], [255, 107, 0], [245, 158, 11]),
            "clean_tech" => ([11, 19, 32], [22, 42, 62], [56, 189, 248], [34, 197, 94]),
            _ => ([11, 17, 32], [23, 37, 84], [56, 189, 248], [2, 132, 199]),
        };

        let (w, h) = (1280u32, 720u32);
        let mut img: RgbaImage = ImageBuffer::new(w, h);
        for y in 0..h {
            let t = y as f32 / h as f32;
            let r = (c1[0] as f32 + (c2[0] as f32 - c1[0] as f32) * t) as u8;
            let g = (c1[1] as f32 + (c2[1] as f32 - c1[1] as f32) * t) as u8;
            let b = (c1[2] as f32 + (c2[2] as f32 - c1[2] as f32) * t) as u8;
            for x in 0..w {
                let px = if x < 16 {
                    Rgba([accent[0], accent[1], accent[2], 255])
                } else {
                    Rgba([r, g, b, 255])
                };
                img.put_pixel(x, y, px);
            }
        }

        if let Some(font) = load_windows_bold_font() {
            if !badge.trim().is_empty() {
                let bw = (badge.len() as u32 * 22 + 44).min(480);
                fill_rect(&mut img, 72, 74, bw, 56, Rgba([badge_bg[0], badge_bg[1], badge_bg[2], 240]));
                draw_text(&mut img, &font, &badge.to_uppercase(), 92, 86, 32.0, Rgba([255, 255, 255, 255]));
            }
            let lines = wrap_words(&title.to_uppercase(), 18, 3);
            let mut y_cur = 185i32;
            for line in lines {
                draw_text(&mut img, &font, &line, 76, y_cur + 5, 86.0, Rgba([0, 0, 0, 190]));
                draw_text(&mut img, &font, &line, 72, y_cur, 86.0, Rgba([255, 255, 255, 255]));
                y_cur += 98;
            }
            if !subtitle.trim().is_empty() {
                draw_text(
                    &mut img,
                    &font,
                    subtitle.trim(),
                    74,
                    (y_cur + 24).min(610),
                    42.0,
                    Rgba([203, 213, 225, 255]),
                );
            }
        }

        img.save(&out_path).map_err(|e| e.to_string())?;
        let msg = format!(
            "Created 1280 by 720 thumbnail at {}.",
            out_path.file_name().unwrap().to_string_lossy()
        );
        Ok((msg, out_path))
    }
}

fn load_windows_bold_font() -> Option<FontArc> {
    for path in [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ] {
        if let Ok(bytes) = fs::read(path) {
            if let Ok(f) = FontArc::try_from_vec(bytes) {
                return Some(f);
            }
        }
    }
    None
}

fn apply_overlay_to_png(path: &Path, title: &str, badge: &str) {
    let Ok(dyn_img) = image::open(path) else {
        return;
    };
    let mut img = dyn_img.to_rgba8();
    let (w, h) = img.dimensions();

    // Bottom dark gradient scrim
    let start_y = (h as f32 * 0.56) as u32;
    for y in start_y..h {
        let alpha = ((y - start_y) as f32 / (h - start_y).max(1) as f32 * 0.72).min(0.75);
        for x in 0..w {
            let p = img.get_pixel_mut(x, y);
            p[0] = ((p[0] as f32) * (1.0 - alpha)) as u8;
            p[1] = ((p[1] as f32) * (1.0 - alpha)) as u8;
            p[2] = ((p[2] as f32) * (1.0 - alpha)) as u8;
        }
    }

    if let Some(font) = load_windows_bold_font() {
        if !badge.is_empty() {
            let bx = (w as f32 * 0.05) as u32;
            let by = (h as f32 * 0.06) as u32;
            let bw = (badge.len() as u32 * 22 + 44).min(w / 2);
            fill_rect(&mut img, bx, by, bw, 52, Rgba([2, 132, 199, 235]));
            draw_text(&mut img, &font, &badge.to_uppercase(), bx as i32 + 20, by as i32 + 10, 30.0, Rgba([255, 255, 255, 255]));
        }
        if !title.is_empty() {
            let tx = (w as f32 * 0.05) as i32;
            let ty = (h as f32 * 0.76) as i32;
            let scale = (h as f32 * 0.11).clamp(44.0, 92.0);
            draw_text(&mut img, &font, &title.to_uppercase(), tx + 4, ty + 4, scale, Rgba([0, 0, 0, 220]));
            draw_text(&mut img, &font, &title.to_uppercase(), tx, ty, scale, Rgba([255, 255, 255, 255]));
        }
    }
    let _ = img.save(path);
}

fn fill_rect(img: &mut RgbaImage, x: u32, y: u32, w: u32, h: u32, color: Rgba<u8>) {
    let (iw, ih) = img.dimensions();
    for py in y..(y + h).min(ih) {
        for px in x..(x + w).min(iw) {
            blend_pixel(img, px, py, color);
        }
    }
}

fn draw_text(img: &mut RgbaImage, font: &FontArc, text: &str, x: i32, y: i32, px_size: f32, color: Rgba<u8>) {
    use ab_glyph::{Font, ScaleFont};
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let mut caret_x = x as f32;
    let baseline_y = y as f32 + scaled.ascent();
    let (iw, ih) = img.dimensions();

    for ch in text.chars() {
        let g = scaled.scaled_glyph(ch);
        let positioned = ab_glyph::Glyph {
            id: g.id,
            scale,
            position: ab_glyph::point(caret_x, baseline_y),
        };
        if let Some(outlined) = font.outline_glyph(positioned) {
            let bounds = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| {
                let px = bounds.min.x as i32 + gx as i32;
                let py = bounds.min.y as i32 + gy as i32;
                if px >= 0 && py >= 0 && (px as u32) < iw && (py as u32) < ih {
                    let a = ((color[3] as f32) * cov).round() as u8;
                    if a > 0 {
                        blend_pixel(img, px as u32, py as u32, Rgba([color[0], color[1], color[2], a]));
                    }
                }
            });
        }
        caret_x += scaled.h_advance(g.id);
    }
}

fn blend_pixel(img: &mut RgbaImage, x: u32, y: u32, src: Rgba<u8>) {
    let dst = img.get_pixel_mut(x, y);
    let a = src[3] as f32 / 255.0;
    dst[0] = ((src[0] as f32 * a) + (dst[0] as f32 * (1.0 - a))) as u8;
    dst[1] = ((src[1] as f32 * a) + (dst[1] as f32 * (1.0 - a))) as u8;
    dst[2] = ((src[2] as f32 * a) + (dst[2] as f32 * (1.0 - a))) as u8;
    dst[3] = 255;
}

fn wrap_words(text: &str, max_chars: usize, max_lines: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    for w in text.split_whitespace() {
        let test = if cur.is_empty() {
            w.to_string()
        } else {
            format!("{cur} {w}")
        };
        if test.len() <= max_chars {
            cur = test;
        } else {
            if !cur.is_empty() {
                lines.push(cur);
            }
            cur = w.to_string();
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines.truncate(max_lines);
    lines
}
