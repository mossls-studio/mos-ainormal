// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Core rendering engine for `mos.ainormal`.
//!
//! Pipeline:
//!   1. Raw unit surface normal estimation (OpenGL Y+ up, Z+ toward camera):
//!      - Metric3D ViT-Small ONNX direct normals (or 3D depth unprojection)
//!      - Depth Anything V2 Base / Small ONNX 3D unprojection
//!      - Built-in multi-scale bilateral shading-to-normal fallback (no AI)
//!   2. Spherical normal vector temporal deflickering with motion & cut protection
//!   3. `normal_strength` tangent-space tilt scaling
//!   4. `detail_enhance` Reoriented Normal Mapping (RNM) micro-detail fusion from luminance
//!   5. `edge_refine` joint bilateral edge refinement guided by source luminance
//!   6. `smooth_px` separable smoothing + re-normalization
//!   7. Coordinate format (`OpenGL` / `DirectX`, `flip_x`, `flip_y`, `z_range`)
//!   8. Output mode (`NormalMap`, `MatCap`, `SingleLightDiffuse`, `XyzChannelCheck`)
//!   9. `preserve_alpha` & `mix`

use crate::onnx_normal::{self, WorkerBackend};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum NormalBackend {
    Metric3d = 0,
    DepthV2Base = 1,
    DepthV2Small = 2,
    BuiltinFast = 3,
}

impl NormalBackend {
    pub fn from_index(i: i32) -> Self {
        match i {
            0 => Self::Metric3d,
            1 => Self::DepthV2Base,
            2 => Self::DepthV2Small,
            3 => Self::BuiltinFast,
            _ => Self::Metric3d,
        }
    }

    pub fn worker_backend(self) -> Option<WorkerBackend> {
        match self {
            Self::Metric3d => Some(WorkerBackend::Metric3d),
            Self::DepthV2Base => Some(WorkerBackend::DepthV2Base),
            Self::DepthV2Small => Some(WorkerBackend::DepthV2Small),
            Self::BuiltinFast => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Convention {
    OpenGl = 0,
    DirectX = 1,
}

impl Convention {
    pub fn from_index(i: i32) -> Self {
        if i == 1 {
            Self::DirectX
        } else {
            Self::OpenGl
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ZRange {
    StandardTangent = 0, // 0.5..1.0
    Full = 1,            // 0.0..1.0
}

impl ZRange {
    pub fn from_index(i: i32) -> Self {
        if i == 1 {
            Self::Full
        } else {
            Self::StandardTangent
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum OutputMode {
    NormalMap = 0,
    MatCap = 1,
    SingleLightDiffuse = 2,
    XyzChannelCheck = 3,
}

impl OutputMode {
    pub fn from_index(i: i32) -> Self {
        match i {
            0 => Self::NormalMap,
            1 => Self::MatCap,
            2 => Self::SingleLightDiffuse,
            3 => Self::XyzChannelCheck,
            _ => Self::NormalMap,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub backend: NormalBackend,
    pub model_path: String,
    pub deflicker_enable: bool,
    pub temporal_window: u32,
    pub deflicker_strength: f32,
    pub motion_threshold: f32,
    pub normal_strength: f32,
    pub detail_enhance: f32,
    pub edge_refine: f32,
    pub smooth_px: f32,
    pub convention: Convention,
    pub flip_x: bool,
    pub flip_y: bool,
    pub z_range: ZRange,
    pub output_mode: OutputMode,
    pub preserve_alpha: bool,
    pub mix: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            backend: NormalBackend::Metric3d,
            model_path: String::new(),
            deflicker_enable: true,
            temporal_window: 2,
            deflicker_strength: 0.75,
            motion_threshold: 0.20,
            normal_strength: 1.0,
            detail_enhance: 0.25,
            edge_refine: 0.35,
            smooth_px: 0.0,
            convention: Convention::OpenGl,
            flip_x: false,
            flip_y: false,
            z_range: ZRange::StandardTangent,
            output_mode: OutputMode::NormalMap,
            preserve_alpha: true,
            mix: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameMeta {
    pub width: usize,
    pub height: usize,
    #[allow(dead_code)]
    pub origin: [f64; 2],
    #[allow(dead_code)]
    pub scale: f64,
}

#[derive(Clone, Debug)]
pub struct NeighborFrame {
    pub offset_frames: f64,
    pub meta: FrameMeta,
    pub pixels: Vec<f32>,
}

pub fn padding(_params: &Params, _scale: f64) -> u32 {
    0
}

pub fn safe_fps(fps: f64) -> f64 {
    if fps.is_finite() && fps > 1.0 {
        fps
    } else {
        24.0
    }
}

pub fn needs_neighbors(params: &Params) -> bool {
    params.deflicker_enable && params.deflicker_strength > 1e-4 && params.temporal_window >= 1
}

pub fn neighbor_times(
    time: f64,
    frame_rate: f64,
    frame_range: Option<(f64, f64)>,
    window: u32,
) -> Vec<(f64, f64)> {
    let fps = safe_fps(frame_rate);
    let dt = 1.0 / fps;
    let w = window.clamp(1, 4) as i32;
    let (t_min, t_max) = frame_range
        .filter(|(a, b)| a.is_finite() && b.is_finite() && *b >= *a)
        .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    let mut out = Vec::with_capacity((w * 2) as usize);
    for d in -w..=w {
        if d == 0 {
            continue;
        }
        let t = time + d as f64 * dt;
        if t < t_min - 1e-6 || t > t_max + 1e-6 {
            continue;
        }
        out.push((t, d as f64));
    }
    out
}

#[inline]
fn normalize3(x: f32, y: f32, z: f32) -> [f32; 3] {
    let zz = z.max(0.0);
    let len = (x * x + y * y + zz * zz).sqrt();
    if len.is_finite() && len > 1e-6 {
        [x / len, y / len, zz / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn pixel_luma(pixels: &[f32], i: usize) -> f32 {
    let o = i * 4;
    let a = pixels[o + 3];
    if !a.is_finite() || a <= 1e-4 {
        return 0.0;
    }
    let inv = 1.0 / a.min(1.0);
    let r = (pixels[o] * inv).clamp(0.0, 1.0);
    let g = (pixels[o + 1] * inv).clamp(0.0, 1.0);
    let b = (pixels[o + 2] * inv).clamp(0.0, 1.0);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn extract_luma(pixels: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut out = vec![0.0f32; n];
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = pixel_luma(pixels, i);
    }
    out
}

/// Separable box blur (3 passes approximate Gaussian).
fn box_blur_1d(src: &[f32], dst: &mut [f32], w: usize, h: usize, radius: usize, horizontal: bool) {
    if radius == 0 || w == 0 || h == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let r = radius as isize;
    if horizontal {
        for y in 0..h {
            let row = y * w;
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for dx in -r..=r {
                let xx = dx.clamp(0, w as isize - 1) as usize;
                sum += src[row + xx];
                cnt += 1.0;
            }
            for x in 0..w {
                dst[row + x] = sum / cnt;
                let left = (x as isize - r).clamp(0, w as isize - 1) as usize;
                let right = (x as isize + r + 1).clamp(0, w as isize - 1) as usize;
                sum += src[row + right] - src[row + left];
            }
        }
    } else {
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for dy in -r..=r {
                let yy = dy.clamp(0, h as isize - 1) as usize;
                sum += src[yy * w + x];
                cnt += 1.0;
            }
            for y in 0..h {
                dst[y * w + x] = sum / cnt;
                let top = (y as isize - r).clamp(0, h as isize - 1) as usize;
                let bot = (y as isize + r + 1).clamp(0, h as isize - 1) as usize;
                sum += src[bot * w + x] - src[top * w + x];
            }
        }
    }
}

fn blur_scalar(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut a = src.to_vec();
    let mut b = vec![0.0f32; w * h];
    box_blur_1d(&a, &mut b, w, h, radius, true);
    box_blur_1d(&b, &mut a, w, h, radius, false);
    box_blur_1d(&a, &mut b, w, h, radius, true);
    box_blur_1d(&b, &mut a, w, h, radius, false);
    a
}

/// Built-in non-AI multi-scale bilateral shading-to-normal fallback.
pub fn estimate_builtin_normals(pixels: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }
    let luma = extract_luma(pixels, w, h);
    let coarse = blur_scalar(&luma, w, h, (w.max(h) / 48).clamp(2, 16));
    let mid = blur_scalar(&luma, w, h, (w.max(h) / 140).clamp(1, 6));

    // Combine multi-scale luminance relief as pseudo-height
    let mut height = vec![0.0f32; n];
    for i in 0..n {
        height[i] = 0.45 * coarse[i] + 0.35 * mid[i] + 0.20 * luma[i];
    }

    let mut out = vec![0.0f32; n * 3];
    let gain = 3.2f32;
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            // Sobel gradients
            let tl = height[ym * w + xm];
            let tc = height[ym * w + x];
            let tr = height[ym * w + xp];
            let ml = height[y * w + xm];
            let mr = height[y * w + xp];
            let bl = height[yp * w + xm];
            let bc = height[yp * w + x];
            let br = height[yp * w + xp];
            let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
            // OpenGL Y+ up: downward positive gy tilts normal downward (-y)
            let v = normalize3(-gx * gain, gy * gain, 1.0);
            let o = (y * w + x) * 3;
            out[o] = v[0];
            out[o + 1] = v[1];
            out[o + 2] = v[2];
        }
    }
    out
}

fn estimate_frame_normals(
    pixels: &[f32],
    w: usize,
    h: usize,
    params: &Params,
) -> Vec<f32> {
    if let Some(wb) = params.backend.worker_backend() {
        if let Ok(nrm) = onnx_normal::estimate(pixels, w, h, &params.model_path, wb) {
            return nrm;
        }
    }
    estimate_builtin_normals(pixels, w, h)
}

/// Spherical normal vector temporal deflickering with motion & scene-cut protection.
fn temporal_deflicker(
    cur_normals: &[f32],
    cur_luma: &[f32],
    w: usize,
    h: usize,
    neighbors: &[NeighborFrame],
    params: &Params,
) -> Vec<f32> {
    if neighbors.is_empty() || !params.deflicker_enable || params.deflicker_strength <= 1e-4 {
        return cur_normals.to_vec();
    }
    let n = w * h;
    let mut sum = vec![0.0f32; n * 3];
    let mut wsum = vec![0.0f32; n];
    for i in 0..n {
        let o = i * 3;
        sum[o] = cur_normals[o];
        sum[o + 1] = cur_normals[o + 1];
        sum[o + 2] = cur_normals[o + 2];
        wsum[i] = 1.0;
    }

    let sigma_t = (params.temporal_window.max(1) as f32) * 0.75;
    let motion_th = params.motion_threshold.max(0.01);
    let inv_two_sigma_m2 = 1.0 / (2.0 * motion_th * motion_th);
    let strength = params.deflicker_strength.clamp(0.0, 1.0);

    for nb in neighbors {
        if nb.meta.width != w || nb.meta.height != h {
            continue;
        }
        let nb_luma = extract_luma(&nb.pixels, w, h);
        // Global scene-cut guard
        let mut sad = 0.0f32;
        let step = (n / 1024).max(1);
        let mut cnt = 0usize;
        let mut i = 0usize;
        while i < n {
            sad += (cur_luma[i] - nb_luma[i]).abs();
            cnt += 1;
            i += step;
        }
        let mean_diff = if cnt > 0 { sad / cnt as f32 } else { 1.0 };
        if mean_diff > 0.35 {
            continue;
        }

        let nb_nrm = estimate_frame_normals(&nb.pixels, w, h, params);
        let wt = (-0.5 * (nb.offset_frames as f32 / sigma_t).powi(2)).exp() * strength;
        for i in 0..n {
            let dl = (cur_luma[i] - nb_luma[i]).abs();
            let wm = (-(dl * dl) * inv_two_sigma_m2).exp();
            let o = i * 3;
            let dot = (cur_normals[o] * nb_nrm[o]
                + cur_normals[o + 1] * nb_nrm[o + 1]
                + cur_normals[o + 2] * nb_nrm[o + 2])
                .clamp(-1.0, 1.0);
            // Reject wildly conflicting normal flips across motion boundaries
            let wa = if dot > 0.25 { (dot - 0.25) / 0.75 } else { 0.0 };
            let ww = wt * wm * wa;
            sum[o] += nb_nrm[o] * ww;
            sum[o + 1] += nb_nrm[o + 1] * ww;
            sum[o + 2] += nb_nrm[o + 2] * ww;
            wsum[i] += ww;
        }
    }

    let mut out = vec![0.0f32; n * 3];
    for i in 0..n {
        let o = i * 3;
        let inv = 1.0 / wsum[i].max(1e-6);
        let v = normalize3(sum[o] * inv, sum[o + 1] * inv, sum[o + 2] * inv);
        out[o] = v[0];
        out[o + 1] = v[1];
        out[o + 2] = v[2];
    }
    out
}

/// Reoriented Normal Mapping (RNM) blend of base normal `n1` and detail normal `n2` (OpenGL tangent space).
#[inline]
fn rnm_blend(n1: [f32; 3], n2: [f32; 3]) -> [f32; 3] {
    let t = [n1[0], n1[1], n1[2] + 1.0];
    let u = [-n2[0], -n2[1], n2[2]];
    let td = (t[0] * u[0] + t[1] * u[1] + t[2] * u[2]) / t[2].max(1e-5);
    normalize3(t[0] * td - u[0], t[1] * td - u[1], t[2] * td - u[2])
}

/// Fuse high-frequency luminance micro-detail into base normals via RNM.
fn apply_detail_rnm(normals: &mut [f32], luma: &[f32], w: usize, h: usize, amount: f32) {
    if amount <= 1e-4 {
        return;
    }
    let gain = amount * 2.2;
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let gx = (luma[y * w + xp] - luma[y * w + xm]) * 0.5;
            let gy = (luma[yp * w + x] - luma[ym * w + x]) * 0.5;
            let detail = normalize3(-gx * gain, gy * gain, 1.0);
            let o = (y * w + x) * 3;
            let base = [normals[o], normals[o + 1], normals[o + 2]];
            let blended = rnm_blend(base, detail);
            normals[o] = blended[0];
            normals[o + 1] = blended[1];
            normals[o + 2] = blended[2];
        }
    }
}

/// Joint bilateral edge refinement guided by source RGB luminance.
fn apply_edge_refine(normals: &[f32], luma: &[f32], w: usize, h: usize, amount: f32) -> Vec<f32> {
    if amount <= 1e-4 || w < 3 || h < 3 {
        return normals.to_vec();
    }
    let r = 2isize;
    let sigma_r = 0.08f32;
    let inv_two_sr2 = 1.0 / (2.0 * sigma_r * sigma_r);
    let mut out = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let ci = y * w + x;
            let cl = luma[ci];
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sz = 0.0f32;
            let mut ws = 0.0f32;
            for dy in -r..=r {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -r..=r {
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let ni = yy * w + xx;
                    let dl = luma[ni] - cl;
                    let dist2 = (dx * dx + dy * dy) as f32;
                    let wt = (-dist2 / 8.0).exp() * (-(dl * dl) * inv_two_sr2).exp();
                    let o = ni * 3;
                    sx += normals[o] * wt;
                    sy += normals[o + 1] * wt;
                    sz += normals[o + 2] * wt;
                    ws += wt;
                }
            }
            let o = ci * 3;
            let ref_n = normalize3(sx / ws.max(1e-6), sy / ws.max(1e-6), sz / ws.max(1e-6));
            let mix_n = normalize3(
                normals[o] + (ref_n[0] - normals[o]) * amount,
                normals[o + 1] + (ref_n[1] - normals[o + 1]) * amount,
                normals[o + 2] + (ref_n[2] - normals[o + 2]) * amount,
            );
            out[o] = mix_n[0];
            out[o + 1] = mix_n[1];
            out[o + 2] = mix_n[2];
        }
    }
    out
}

/// Separable smoothing on normal vectors with re-normalization.
fn apply_smooth(normals: &[f32], w: usize, h: usize, smooth_px: f32) -> Vec<f32> {
    let radius = smooth_px.round().clamp(0.0, 20.0) as usize;
    if radius == 0 || w == 0 || h == 0 {
        return normals.to_vec();
    }
    let n = w * h;
    let mut ch = vec![0.0f32; n];
    let mut out = vec![0.0f32; n * 3];
    for c in 0..3 {
        for i in 0..n {
            ch[i] = normals[i * 3 + c];
        }
        let b = blur_scalar(&ch, w, h, radius);
        for i in 0..n {
            out[i * 3 + c] = b[i];
        }
    }
    for i in 0..n {
        let o = i * 3;
        let v = normalize3(out[o], out[o + 1], out[o + 2]);
        out[o] = v[0];
        out[o + 1] = v[1];
        out[o + 2] = v[2];
    }
    out
}

/// Procedural studio MatCap 3D preview shader from OpenGL unit normal `(nx, ny, nz)`.
#[inline]
fn shade_matcap(n: [f32; 3]) -> [f32; 3] {
    // Clay/satin neutral studio MatCap with soft key + cool rim + subtle spec
    let l1 = normalize3(0.45, 0.55, 0.70);
    let l2 = normalize3(-0.65, 0.25, 0.35);
    let diff1 = (n[0] * l1[0] + n[1] * l1[1] + n[2] * l1[2]).max(0.0);
    let diff2 = (n[0] * l2[0] + n[1] * l2[1] + n[2] * l2[2]).max(0.0);
    let fresnel = (1.0 - n[2].max(0.0)).powf(3.0);
    // Blinn-Phong half vector for view=(0,0,1)
    let h1 = normalize3(l1[0], l1[1], l1[2] + 1.0);
    let spec = (n[0] * h1[0] + n[1] * h1[1] + n[2] * h1[2]).max(0.0).powf(28.0);
    let r = (0.14 + 0.62 * diff1 + 0.14 * diff2 + 0.18 * fresnel + 0.38 * spec).clamp(0.0, 1.0);
    let g = (0.13 + 0.56 * diff1 + 0.18 * diff2 + 0.21 * fresnel + 0.36 * spec).clamp(0.0, 1.0);
    let b = (0.13 + 0.50 * diff1 + 0.24 * diff2 + 0.26 * fresnel + 0.34 * spec).clamp(0.0, 1.0);
    [r, g, b]
}

/// Single-light studio diffuse preview.
#[inline]
fn shade_single_light(n: [f32; 3]) -> [f32; 3] {
    let l = normalize3(0.48, 0.52, 0.71);
    let ndl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
    let v = (0.08 + 0.90 * ndl).clamp(0.0, 1.0);
    [v, v, v]
}

#[inline]
fn encode_normal(n: [f32; 3], z_range: ZRange) -> [f32; 3] {
    let r = (n[0] * 0.5 + 0.5).clamp(0.0, 1.0);
    let g = (n[1] * 0.5 + 0.5).clamp(0.0, 1.0);
    let b = match z_range {
        ZRange::StandardTangent => (n[2] * 0.5 + 0.5).clamp(0.5, 1.0),
        ZRange::Full => n[2].clamp(0.0, 1.0),
    };
    [r, g, b]
}

pub fn render(
    pixels: &mut [f32],
    meta: FrameMeta,
    neighbors: &[NeighborFrame],
    params: &Params,
) -> Result<(), String> {
    let w = meta.width;
    let h = meta.height;
    let n = w.checked_mul(h).ok_or("image dimensions overflow")?;
    if n == 0 {
        return Ok(());
    }
    if pixels.len() < n * 4 {
        return Err("pixel buffer shorter than width * height * 4".to_owned());
    }

    let luma = extract_luma(pixels, w, h);
    let base_normals = estimate_frame_normals(pixels, w, h, params);
    let mut normals = temporal_deflicker(&base_normals, &luma, w, h, neighbors, params);

    // Apply tangent normal strength
    if (params.normal_strength - 1.0).abs() > 1e-4 {
        let s = params.normal_strength;
        for i in 0..n {
            let o = i * 3;
            let v = normalize3(normals[o] * s, normals[o + 1] * s, normals[o + 2]);
            normals[o] = v[0];
            normals[o + 1] = v[1];
            normals[o + 2] = v[2];
        }
    }

    // Reoriented Normal Mapping micro-detail fusion
    if params.detail_enhance > 1e-4 {
        apply_detail_rnm(&mut normals, &luma, w, h, params.detail_enhance);
    }

    // Joint bilateral edge refinement
    if params.edge_refine > 1e-4 {
        normals = apply_edge_refine(&normals, &luma, w, h, params.edge_refine);
    }

    // Optional smoothing
    if params.smooth_px > 0.25 {
        normals = apply_smooth(&normals, w, h, params.smooth_px);
    }

    // Apply coordinate convention & flips
    let dx_flip = params.convention == Convention::DirectX;
    let sx = if params.flip_x { -1.0f32 } else { 1.0f32 };
    let sy = if params.flip_y ^ dx_flip { -1.0f32 } else { 1.0f32 };
    for i in 0..n {
        let o = i * 3;
        normals[o] *= sx;
        normals[o + 1] *= sy;
    }

    let mix = params.mix.clamp(0.0, 1.0);
    let hw = w / 2;
    let hh = h / 2;

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let po = i * 4;
            let src_a = if pixels[po + 3].is_finite() {
                pixels[po + 3].clamp(0.0, 1.0)
            } else {
                0.0
            };
            let out_a = if params.preserve_alpha { src_a } else { 1.0 };

            let rgb = match params.output_mode {
                OutputMode::NormalMap => {
                    let o = i * 3;
                    encode_normal([normals[o], normals[o + 1], normals[o + 2]], params.z_range)
                }
                OutputMode::MatCap => {
                    let o = i * 3;
                    shade_matcap([normals[o], normals[o + 1], normals[o + 2]])
                }
                OutputMode::SingleLightDiffuse => {
                    let o = i * 3;
                    shade_single_light([normals[o], normals[o + 1], normals[o + 2]])
                }
                OutputMode::XyzChannelCheck => {
                    // 2x2 split panel: TL=RGB, TR=X, BL=Y, BR=Z
                    let sx_pos = (x % hw.max(1)) * 2;
                    let sy_pos = (y % hh.max(1)) * 2;
                    let qx = sx_pos.min(w - 1);
                    let qy = sy_pos.min(h - 1);
                    let qi = (qy * w + qx) * 3;
                    let nq = [normals[qi], normals[qi + 1], normals[qi + 2]];
                    if y < hh && x < hw {
                        encode_normal(nq, params.z_range)
                    } else if y < hh {
                        let vx = (nq[0] * 0.5 + 0.5).clamp(0.0, 1.0);
                        [vx, vx, vx]
                    } else if x < hw {
                        let vy = (nq[1] * 0.5 + 0.5).clamp(0.0, 1.0);
                        [vy, vy, vy]
                    } else {
                        let vz = match params.z_range {
                            ZRange::StandardTangent => (nq[2] * 0.5 + 0.5).clamp(0.0, 1.0),
                            ZRange::Full => nq[2].clamp(0.0, 1.0),
                        };
                        [vz, vz, vz]
                    }
                }
            };

            // Output premultiplied RGBA f32 blended with original via `mix`.
            let dr = rgb[0] * out_a;
            let dg = rgb[1] * out_a;
            let db = rgb[2] * out_a;
            pixels[po] = pixels[po] + (dr - pixels[po]) * mix;
            pixels[po + 1] = pixels[po + 1] + (dg - pixels[po + 1]) * mix;
            pixels[po + 2] = pixels[po + 2] + (db - pixels[po + 2]) * mix;
            pixels[po + 3] = src_a + (out_a - src_a) * mix;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_sphere_rgba(w: usize, h: usize) -> Vec<f32> {
        let mut px = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let nx = (x as f32 / w as f32 - 0.5) * 2.4;
                let ny = -(y as f32 / h as f32 - 0.5) * 2.4;
                let r2 = nx * nx + ny * ny;
                let v = if r2 <= 1.0 {
                    let nz = (1.0 - r2).sqrt();
                    (0.5 * nx + 0.5 * ny + 0.7 * nz).clamp(0.05, 1.0)
                } else {
                    0.15
                };
                let o = (y * w + x) * 4;
                px[o] = v;
                px[o + 1] = v;
                px[o + 2] = v;
                px[o + 3] = 1.0;
            }
        }
        px
    }

    #[test]
    fn builtin_normals_are_unit_length_and_facing_camera() {
        let (w, h) = (64, 64);
        let px = synthetic_sphere_rgba(w, h);
        let nrm = estimate_builtin_normals(&px, w, h);
        assert_eq!(nrm.len(), w * h * 3);
        for c in nrm.chunks_exact(3) {
            let len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-4);
            assert!(c[2] >= 0.0);
        }
    }

    #[test]
    fn directx_convention_flips_green_channel() {
        let (w, h) = (48, 48);
        let meta = FrameMeta {
            width: w,
            height: h,
            origin: [0.0, 0.0],
            scale: 1.0,
        };
        let mut gl = synthetic_sphere_rgba(w, h);
        let mut dx = gl.clone();
        let mut p = Params::default();
        p.backend = NormalBackend::BuiltinFast;
        p.deflicker_enable = false;
        p.detail_enhance = 0.0;
        p.edge_refine = 0.0;
        p.convention = Convention::OpenGl;
        render(&mut gl, meta, &[], &p).unwrap();
        p.convention = Convention::DirectX;
        render(&mut dx, meta, &[], &p).unwrap();

        let mut max_g_diff = 0.0f32;
        for i in 0..(w * h) {
            let o = i * 4;
            assert!((gl[o] - dx[o]).abs() < 1e-5);
            assert!((gl[o + 2] - dx[o + 2]).abs() < 1e-5);
            assert!((gl[o + 1] + dx[o + 1] - 1.0).abs() < 1e-4);
            max_g_diff = max_g_diff.max((gl[o + 1] - dx[o + 1]).abs());
        }
        assert!(max_g_diff > 0.1);
    }

    #[test]
    fn mix_zero_preserves_input() {
        let (w, h) = (32, 32);
        let meta = FrameMeta {
            width: w,
            height: h,
            origin: [0.0, 0.0],
            scale: 1.0,
        };
        let orig = synthetic_sphere_rgba(w, h);
        let mut out = orig.clone();
        let mut p = Params::default();
        p.backend = NormalBackend::BuiltinFast;
        p.mix = 0.0;
        render(&mut out, meta, &[], &p).unwrap();
        for (a, b) in orig.iter().zip(out.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
