// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Zero-dependency Rust client for the resident `mos_normal_worker.py` ONNX backend.
//!
//! Protocol (`MNM1`, little-endian):
//!   Request:  b"MNM1" + w(u32) + h(u32) + mode(u32) + path_len(u32) + model_path(utf8) + rgb_u8(w*h*3)
//!   Response: status(u32, 0=ok) + ow(u32) + oh(u32) + normals_xyz_f32(ow*oh*3*4)
//!
//! Modes:
//!   0 = Metric3D direct surface normal (or 3D-unprojected depth fallback)
//!   1 = Depth Anything V2 Base/Small -> edge-preserving 3D unprojected surface normals

use std::collections::hash_map::DefaultHasher;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};

const MAGIC: &[u8; 4] = b"MNM1";
const MODEL_METRIC3D: &str = "metric3d_vit_small_fp16.onnx";
const MODEL_DEPTH_BASE: &str = "depth_anything_v2_base.onnx";
const MODEL_DEPTH_SMALL: &str = "depth_anything_v2_small.onnx";
const WORKER_FILENAME: &str = "mos_normal_worker.py";
const MAX_INFER_SIDE: usize = 518;
const LRU_CAPACITY: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerBackend {
    Metric3d,
    DepthV2Base,
    DepthV2Small,
}

impl WorkerBackend {
    fn mode_code(self) -> u32 {
        match self {
            WorkerBackend::Metric3d => 0,
            WorkerBackend::DepthV2Base | WorkerBackend::DepthV2Small => 1,
        }
    }
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct CacheEntry {
    hash: u64,
    w: usize,
    h: usize,
    mode: u32,
    model_path: PathBuf,
    normals: Vec<f32>,
}

struct LruCache {
    cap: usize,
    entries: VecDeque<CacheEntry>,
}

impl LruCache {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: VecDeque::with_capacity(cap.max(1)),
        }
    }

    fn get(
        &mut self,
        hash: u64,
        w: usize,
        h: usize,
        mode: u32,
        model_path: &Path,
    ) -> Option<Vec<f32>> {
        let pos = self.entries.iter().position(|e| {
            e.hash == hash && e.w == w && e.h == h && e.mode == mode && e.model_path == model_path
        })?;
        let entry = self.entries.remove(pos)?;
        let cloned = entry.normals.clone();
        self.entries.push_back(entry);
        Some(cloned)
    }

    fn put(
        &mut self,
        hash: u64,
        w: usize,
        h: usize,
        mode: u32,
        model_path: PathBuf,
        normals: Vec<f32>,
    ) {
        if let Some(pos) = self.entries.iter().position(|e| {
            e.hash == hash && e.w == w && e.h == h && e.mode == mode && e.model_path == model_path
        }) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back(CacheEntry {
            hash,
            w,
            h,
            mode,
            model_path,
            normals,
        });
    }
}

fn worker_slot() -> &'static Mutex<Option<Worker>> {
    static W: OnceLock<Mutex<Option<Worker>>> = OnceLock::new();
    W.get_or_init(|| Mutex::new(None))
}

fn cache_slot() -> &'static Mutex<LruCache> {
    static C: OnceLock<Mutex<LruCache>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(LruCache::new(LRU_CAPACITY)))
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

fn find_named_model(filename: &str, env_var: &str) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(env_p) = std::env::var(env_var) {
        if !env_p.trim().is_empty() {
            candidates.push(PathBuf::from(env_p.trim()));
        }
    }
    if let Some(dir) = exe_dir() {
        candidates.push(dir.join("..").join("models").join(filename));
        candidates.push(dir.join("models").join(filename));
    }
    if let Ok(st) = std::env::var("EFFECTCRAFT_HELPER_STATE_DIR") {
        candidates.push(PathBuf::from(st).join("models").join(filename));
    }
    candidates.push(
        PathBuf::from(
            "/run/media/koggua/43B58C294509EAD9/ruanjian/EffectCraft/EffectCraftData/models",
        )
        .join(filename),
    );
    candidates.push(
        PathBuf::from(
            "/run/media/koggua/43B58C294509EAD9/mossls/mos/vfx/mos_AI法线/models",
        )
        .join(filename),
    );
    candidates.into_iter().find(|p| p.is_file())
}

pub fn resolve_model_path(explicit: &str, backend: WorkerBackend) -> Option<(PathBuf, u32)> {
    let trimmed = explicit.trim();
    if !trimmed.is_empty() {
        let p = PathBuf::from(trimmed);
        return p.is_file().then_some((p, backend.mode_code()));
    }
    match backend {
        WorkerBackend::Metric3d => find_named_model(MODEL_METRIC3D, "MOS_NORMAL_MODEL")
            .map(|p| (p, 0))
            .or_else(|| find_named_model(MODEL_DEPTH_BASE, "MOS_DEPTH_MODEL_BASE").map(|p| (p, 1)))
            .or_else(|| find_named_model(MODEL_DEPTH_SMALL, "MOS_DEPTH_MODEL").map(|p| (p, 1))),
        WorkerBackend::DepthV2Base => find_named_model(MODEL_DEPTH_BASE, "MOS_DEPTH_MODEL_BASE")
            .map(|p| (p, 1))
            .or_else(|| find_named_model(MODEL_DEPTH_SMALL, "MOS_DEPTH_MODEL").map(|p| (p, 1))),
        WorkerBackend::DepthV2Small => find_named_model(MODEL_DEPTH_SMALL, "MOS_DEPTH_MODEL")
            .map(|p| (p, 1))
            .or_else(|| find_named_model(MODEL_DEPTH_BASE, "MOS_DEPTH_MODEL_BASE").map(|p| (p, 1))),
    }
}

fn resolve_worker_script(model_path: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(parent) = model_path.parent() {
        candidates.push(parent.join(WORKER_FILENAME));
    }
    if let Some(dir) = exe_dir() {
        candidates.push(dir.join("..").join("models").join(WORKER_FILENAME));
        candidates.push(dir.join("models").join(WORKER_FILENAME));
    }
    candidates.push(
        PathBuf::from(
            "/run/media/koggua/43B58C294509EAD9/ruanjian/EffectCraft/EffectCraftData/models",
        )
        .join(WORKER_FILENAME),
    );
    candidates.push(
        PathBuf::from(
            "/run/media/koggua/43B58C294509EAD9/mossls/mos/vfx/mos_AI法线/tools",
        )
        .join(WORKER_FILENAME),
    );
    candidates.into_iter().find(|p| p.is_file())
}

fn resolve_python() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(env_py) = std::env::var("MOS_NORMAL_PYTHON") {
        if !env_py.trim().is_empty() {
            candidates.push(PathBuf::from(env_py.trim()));
        }
    }
    if let Ok(env_py) = std::env::var("MOS_DEPTH_PYTHON") {
        if !env_py.trim().is_empty() {
            candidates.push(PathBuf::from(env_py.trim()));
        }
    }
    candidates.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/Ultimate Vocal Remover/.venv/bin/python",
    ));
    candidates.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/app edit/GPT-SoVITS-Desktop/.venv/bin/python",
    ));
    candidates.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/alh-pro/py-env/bin/python",
    ));
    candidates.into_iter().find(|p| p.is_file())
}

fn spawn_worker(model_path: &Path) -> Result<Worker, String> {
    let script = resolve_worker_script(model_path)
        .ok_or_else(|| format!("missing {WORKER_FILENAME}"))?;
    let py =
        resolve_python().ok_or_else(|| "no python runtime with onnxruntime found".to_owned())?;
    let mut child = Command::new(py)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn normal worker: {e}"))?;
    let stdin = child.stdin.take().ok_or("normal worker stdin unavailable")?;
    let stdout = child
        .stdout
        .take()
        .ok_or("normal worker stdout unavailable")?;
    Ok(Worker {
        child,
        stdin,
        stdout,
    })
}

pub fn frame_hash(pixels: &[f32], w: usize, h: usize) -> u64 {
    let mut hasher = DefaultHasher::new();
    w.hash(&mut hasher);
    h.hash(&mut hasher);
    let n = w.saturating_mul(h);
    let step = (n / 2048).max(1);
    let mut i = 0usize;
    while i < n {
        let o = i * 4;
        if o + 3 < pixels.len() {
            hasher.write_u32(pixels[o].to_bits());
            hasher.write_u32(pixels[o + 1].to_bits());
            hasher.write_u32(pixels[o + 2].to_bits());
            hasher.write_u32(pixels[o + 3].to_bits());
        }
        i += step;
    }
    hasher.finish()
}

fn infer_dims(w: usize, h: usize) -> (usize, usize) {
    let long = w.max(h).max(1);
    let target_long = long.min(MAX_INFER_SIDE).max(140);
    let (rw, rh) = if w >= h {
        let tw = ((target_long as f64) / 14.0).round().max(1.0) as usize * 14;
        let th = ((h as f64 * (tw as f64 / w as f64)) / 14.0).round().max(1.0) as usize * 14;
        (tw, th)
    } else {
        let th = ((target_long as f64) / 14.0).round().max(1.0) as usize * 14;
        let tw = ((w as f64 * (th as f64 / h as f64)) / 14.0).round().max(1.0) as usize * 14;
        (tw, th)
    };
    (rw.max(14).min(2048), rh.max(14).min(2048))
}

fn downsample_rgb_u8(pixels: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let sample = |px: usize, py: usize| -> [f32; 3] {
                let o = (py * sw + px) * 4;
                let a = pixels[o + 3];
                if a.is_finite() && a > 1e-4 {
                    let inv = 1.0 / a.min(1.0);
                    [
                        (pixels[o] * inv).clamp(0.0, 1.0),
                        (pixels[o + 1] * inv).clamp(0.0, 1.0),
                        (pixels[o + 2] * inv).clamp(0.0, 1.0),
                    ]
                } else {
                    [0.0, 0.0, 0.0]
                }
            };
            let c00 = sample(x0, y0);
            let c10 = sample(x1, y0);
            let c01 = sample(x0, y1);
            let c11 = sample(x1, y1);
            let dst = (y * dw + x) * 3;
            for ch in 0..3 {
                let top = c00[ch] + (c10[ch] - c00[ch]) * wx;
                let bot = c01[ch] + (c11[ch] - c01[ch]) * wx;
                let v = top + (bot - top) * wy;
                rgb[dst + ch] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    rgb
}

fn upsample_normals_bilinear(
    src: &[f32],
    sw: usize,
    sh: usize,
    pixels: &[f32],
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let i = y * dw + x;
            let dst = i * 3;
            let a = pixels[i * 4 + 3];
            if !a.is_finite() || a <= 0.005 {
                out[dst] = 0.0;
                out[dst + 1] = 0.0;
                out[dst + 2] = 1.0;
                continue;
            }
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let i00 = (y0 * sw + x0) * 3;
            let i10 = (y0 * sw + x1) * 3;
            let i01 = (y1 * sw + x0) * 3;
            let i11 = (y1 * sw + x1) * 3;
            let mut v = [0.0f32; 3];
            for ch in 0..3 {
                let top = src[i00 + ch] + (src[i10 + ch] - src[i00 + ch]) * wx;
                let bot = src[i01 + ch] + (src[i11 + ch] - src[i01 + ch]) * wx;
                v[ch] = top + (bot - top) * wy;
            }
            v[2] = v[2].max(0.0);
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if len.is_finite() && len > 1e-6 {
                out[dst] = v[0] / len;
                out[dst + 1] = v[1] / len;
                out[dst + 2] = v[2] / len;
            } else {
                out[dst] = 0.0;
                out[dst + 1] = 0.0;
                out[dst + 2] = 1.0;
            }
        }
    }
    out
}

fn call_worker(
    worker: &mut Worker,
    model_path: &Path,
    mode: u32,
    dw: usize,
    dh: usize,
    rgb: &[u8],
) -> Result<(usize, usize, Vec<f32>), String> {
    let pbytes = model_path.to_string_lossy().into_owned().into_bytes();
    let mut hdr = [0u8; 20];
    hdr[0..4].copy_from_slice(MAGIC);
    hdr[4..8].copy_from_slice(&(dw as u32).to_le_bytes());
    hdr[8..12].copy_from_slice(&(dh as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&mode.to_le_bytes());
    hdr[16..20].copy_from_slice(&(pbytes.len() as u32).to_le_bytes());
    worker.stdin.write_all(&hdr).map_err(|e| e.to_string())?;
    worker.stdin.write_all(&pbytes).map_err(|e| e.to_string())?;
    worker.stdin.write_all(rgb).map_err(|e| e.to_string())?;
    worker.stdin.flush().map_err(|e| e.to_string())?;

    let mut rhdr = [0u8; 12];
    worker
        .stdout
        .read_exact(&mut rhdr)
        .map_err(|e| e.to_string())?;
    let status = u32::from_le_bytes([rhdr[0], rhdr[1], rhdr[2], rhdr[3]]);
    let a = u32::from_le_bytes([rhdr[4], rhdr[5], rhdr[6], rhdr[7]]) as usize;
    let b = u32::from_le_bytes([rhdr[8], rhdr[9], rhdr[10], rhdr[11]]) as usize;
    if status != 0 {
        let mut msg = vec![0u8; a.min(4096)];
        worker
            .stdout
            .read_exact(&mut msg)
            .map_err(|e| e.to_string())?;
        return Err(String::from_utf8_lossy(&msg).into_owned());
    }
    let count = a
        .checked_mul(b)
        .and_then(|c| c.checked_mul(3))
        .ok_or("normal output overflow")?;
    let mut raw = vec![0u8; count * 4];
    worker
        .stdout
        .read_exact(&mut raw)
        .map_err(|e| e.to_string())?;
    let normals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((a, b, normals))
}

/// Estimate OpenGL unit surface normals (`nx, ny, nz` with `nz >= 0`, `w * h * 3` f32).
pub fn estimate(
    pixels: &[f32],
    width: usize,
    height: usize,
    explicit_model_path: &str,
    backend: WorkerBackend,
) -> Result<Vec<f32>, String> {
    let (model, mode) = resolve_model_path(explicit_model_path, backend)
        .ok_or_else(|| "normal ONNX model not found".to_owned())?;
    let n = width.checked_mul(height).ok_or("image dimensions overflow")?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if pixels.len() < n * 4 {
        return Err("pixel buffer shorter than width * height * 4".to_owned());
    }

    let hash = frame_hash(pixels, width, height);
    if let Ok(mut guard) = cache_slot().lock() {
        if let Some(hit) = guard.get(hash, width, height, mode, &model) {
            return Ok(hit);
        }
    }

    let (dw, dh) = infer_dims(width, height);
    let rgb = downsample_rgb_u8(pixels, width, height, dw, dh);

    let (ow, oh, low_normals) = {
        let mut guard = worker_slot()
            .lock()
            .map_err(|_| "normal worker lock poisoned")?;
        if guard.is_none() {
            *guard = Some(spawn_worker(&model)?);
        }
        let first_try = match guard.as_mut() {
            Some(w) => call_worker(w, &model, mode, dw, dh, &rgb),
            None => Err("worker missing".to_owned()),
        };
        match first_try {
            Ok(res) => res,
            Err(_) => {
                *guard = None;
                let mut nw = spawn_worker(&model)?;
                let res = call_worker(&mut nw, &model, mode, dw, dh, &rgb)?;
                *guard = Some(nw);
                res
            }
        }
    };

    let normals = upsample_normals_bilinear(&low_normals, ow, oh, pixels, width, height);
    if let Ok(mut guard) = cache_slot().lock() {
        guard.put(hash, width, height, mode, model, normals.clone());
    }
    Ok(normals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_cache_evicts_least_recently_used() {
        let mut cache = LruCache::new(3);
        let p = PathBuf::from("test.onnx");
        cache.put(1, 2, 2, 0, p.clone(), vec![0.0, 0.0, 1.0]);
        cache.put(2, 2, 2, 0, p.clone(), vec![1.0, 0.0, 0.0]);
        cache.put(3, 2, 2, 0, p.clone(), vec![0.0, 1.0, 0.0]);
        assert!(cache.get(1, 2, 2, 0, &p).is_some());
        cache.put(4, 2, 2, 0, p.clone(), vec![0.0, 0.0, 1.0]);
        assert_eq!(cache.get(2, 2, 2, 0, &p), None);
        assert!(cache.get(1, 2, 2, 0, &p).is_some());
        assert!(cache.get(3, 2, 2, 0, &p).is_some());
        assert!(cache.get(4, 2, 2, 0, &p).is_some());
    }

    #[test]
    fn infer_dims_are_multiples_of_14() {
        let (w, h) = infer_dims(1920, 1080);
        assert_eq!(w % 14, 0);
        assert_eq!(h % 14, 0);
        assert!(w <= MAX_INFER_SIDE);
        assert!(h <= MAX_INFER_SIDE);
    }
}
