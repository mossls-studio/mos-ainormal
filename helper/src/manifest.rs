// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! EffectCraft API 2 manifest and flat-parameter decoding for `mos.ainormal`.

use crate::engine::{Convention, NormalBackend, OutputMode, Params, ZRange};
use serde_json::{json, Value};

pub const EFFECT_ID: &str = "mos.ainormal";
pub const HELPER_VERSION: &str = "1.0.0";

// Flat parameter indices (must match `manifest()` declaration order).
// Note: `model_path` is type `text`, so it occupies 0 flat slots and lives at `texts[0]`.
pub const IDX_BACKEND: usize = 0;
// text: model_path -> texts[0]
pub const IDX_DEFLICKER_ENABLE: usize = 1;
pub const IDX_TEMPORAL_WINDOW: usize = 2;
pub const IDX_DEFLICKER_STRENGTH: usize = 3;
pub const IDX_MOTION_THRESHOLD: usize = 4;
pub const IDX_NORMAL_STRENGTH: usize = 5;
pub const IDX_DETAIL_ENHANCE: usize = 6;
pub const IDX_EDGE_REFINE: usize = 7;
pub const IDX_SMOOTH_PX: usize = 8;
pub const IDX_CONVENTION: usize = 9;
pub const IDX_FLIP_X: usize = 10;
pub const IDX_FLIP_Y: usize = 11;
pub const IDX_Z_RANGE: usize = 12;
pub const IDX_OUTPUT_MODE: usize = 13;
pub const IDX_PRESERVE_ALPHA: usize = 14;
pub const IDX_MIX: usize = 15;

#[cfg(test)]
pub const FLAT_LEN: usize = 16;

pub fn manifest() -> Value {
    json!({
        "api": 2,
        "id": EFFECT_ID,
        "name": "mos_AI法线",
        "category": "MOS 视效",
        "version": HELPER_VERSION,
        "author": "MOSSLS",
        "description": "独立 AI 表面法线估计插件：支持 Metric3D ViT-Small 直接法线预测、Depth Anything V2 Base/Small 3D 反投影法线推导，内置多尺度双边明暗转法线兜底、16 帧 LRU 缓存、球面向量时序去闪烁、RNM 细节增强、联合双边边缘细化、OpenGL/DirectX 格式切换及 MatCap/单灯漫反射预览。",
        "params": [
            {
                "id": "backend",
                "name": "法线后端",
                "group": "AI 引擎",
                "type": "popup",
                "options": [
                    "AI 法线 (Metric3D)",
                    "AI 深度推导 (Depth V2 Base)",
                    "AI 深度推导 (Depth V2 Small)",
                    "内置快速 (无 AI)"
                ],
                "default": 0
            },
            {
                "id": "model_path",
                "name": "ONNX 模型路径 (留空自动用内置)",
                "group": "AI 引擎",
                "type": "text",
                "default": ""
            },
            {
                "id": "deflicker_enable",
                "name": "启用去闪烁",
                "group": "时序稳定",
                "type": "checkbox",
                "default": true
            },
            {
                "id": "temporal_window",
                "name": "时间窗口 (帧)",
                "group": "时序稳定",
                "type": "slider",
                "default": 2,
                "min": 1,
                "max": 4,
                "sliderMin": 1,
                "sliderMax": 4,
                "integer": true
            },
            {
                "id": "deflicker_strength",
                "name": "去闪烁强度 %",
                "group": "时序稳定",
                "type": "slider",
                "default": 75.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            },
            {
                "id": "motion_threshold",
                "name": "运动保护阈值",
                "group": "时序稳定",
                "type": "slider",
                "default": 0.20,
                "min": 0.01,
                "max": 1.0,
                "sliderMin": 0.02,
                "sliderMax": 0.60,
                "decimals": 2
            },
            {
                "id": "normal_strength",
                "name": "法线强度",
                "group": "法线调校",
                "type": "slider",
                "default": 1.0,
                "min": 0.0,
                "max": 5.0,
                "sliderMin": 0.0,
                "sliderMax": 3.0,
                "decimals": 2
            },
            {
                "id": "detail_enhance",
                "name": "细节增强 (RNM) %",
                "group": "法线调校",
                "type": "slider",
                "default": 25.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            },
            {
                "id": "edge_refine",
                "name": "边缘细化 %",
                "group": "法线调校",
                "type": "slider",
                "default": 35.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            },
            {
                "id": "smooth_px",
                "name": "平滑 px",
                "group": "法线调校",
                "type": "slider",
                "default": 0.0,
                "min": 0.0,
                "max": 20.0,
                "sliderMin": 0.0,
                "sliderMax": 10.0,
                "decimals": 1
            },
            {
                "id": "convention",
                "name": "法线格式",
                "group": "坐标格式",
                "type": "popup",
                "options": ["OpenGL (Y+ 向上)", "DirectX (Y- 向下)"],
                "default": 0
            },
            {
                "id": "flip_x",
                "name": "翻转 X",
                "group": "坐标格式",
                "type": "checkbox",
                "default": false
            },
            {
                "id": "flip_y",
                "name": "翻转 Y",
                "group": "坐标格式",
                "type": "checkbox",
                "default": false
            },
            {
                "id": "z_range",
                "name": "Z 通道范围",
                "group": "坐标格式",
                "type": "popup",
                "options": ["标准切线 (0.5..1.0)", "全范围 (0.0..1.0)"],
                "default": 0
            },
            {
                "id": "output_mode",
                "name": "输出模式",
                "group": "输出",
                "type": "popup",
                "options": ["法线贴图 (RGB)", "MatCap 3D 预览", "单灯漫反射预览", "XYZ 通道检查"],
                "default": 0
            },
            {
                "id": "preserve_alpha",
                "name": "保留 Alpha",
                "group": "输出",
                "type": "checkbox",
                "default": true
            },
            {
                "id": "mix",
                "name": "混合 %",
                "group": "输出",
                "type": "slider",
                "default": 100.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            }
        ]
    })
}

#[inline]
fn get_f32(flat: &[f64], idx: usize, default: f32) -> f32 {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v as f32)
        .unwrap_or(default)
}

#[inline]
fn get_bool(flat: &[f64], idx: usize, default: bool) -> bool {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v >= 0.5)
        .unwrap_or(default)
}

#[inline]
fn get_idx(flat: &[f64], idx: usize, default: i32) -> i32 {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v.round() as i32)
        .unwrap_or(default)
}

pub fn parse_params(
    flat: &[f64],
    texts: &[String],
    _origin: [f64; 2],
    _layer_size: [f64; 2],
    _scale: f64,
) -> Params {
    let d = Params::default();
    Params {
        backend: NormalBackend::from_index(get_idx(flat, IDX_BACKEND, d.backend as i32)),
        model_path: texts.first().cloned().unwrap_or_default(),
        deflicker_enable: get_bool(flat, IDX_DEFLICKER_ENABLE, d.deflicker_enable),
        temporal_window: get_idx(flat, IDX_TEMPORAL_WINDOW, d.temporal_window as i32).clamp(1, 4)
            as u32,
        deflicker_strength: (get_f32(flat, IDX_DEFLICKER_STRENGTH, d.deflicker_strength * 100.0)
            / 100.0)
            .clamp(0.0, 1.0),
        motion_threshold: get_f32(flat, IDX_MOTION_THRESHOLD, d.motion_threshold).clamp(0.01, 1.0),
        normal_strength: get_f32(flat, IDX_NORMAL_STRENGTH, d.normal_strength).clamp(0.0, 5.0),
        detail_enhance: (get_f32(flat, IDX_DETAIL_ENHANCE, d.detail_enhance * 100.0) / 100.0)
            .clamp(0.0, 1.0),
        edge_refine: (get_f32(flat, IDX_EDGE_REFINE, d.edge_refine * 100.0) / 100.0).clamp(0.0, 1.0),
        smooth_px: get_f32(flat, IDX_SMOOTH_PX, d.smooth_px).clamp(0.0, 20.0),
        convention: Convention::from_index(get_idx(flat, IDX_CONVENTION, d.convention as i32)),
        flip_x: get_bool(flat, IDX_FLIP_X, d.flip_x),
        flip_y: get_bool(flat, IDX_FLIP_Y, d.flip_y),
        z_range: ZRange::from_index(get_idx(flat, IDX_Z_RANGE, d.z_range as i32)),
        output_mode: OutputMode::from_index(get_idx(flat, IDX_OUTPUT_MODE, d.output_mode as i32)),
        preserve_alpha: get_bool(flat, IDX_PRESERVE_ALPHA, d.preserve_alpha),
        mix: (get_f32(flat, IDX_MIX, d.mix * 100.0) / 100.0).clamp(0.0, 1.0),
    }
}

pub fn padding_from_flat(flat: &[f64], scale: f64) -> u32 {
    let params = parse_params(flat, &[], [0.0, 0.0], [0.0, 0.0], scale);
    crate::engine::padding(&params, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_groups_i18n_and_flat_len_are_valid() {
        let m = manifest();
        assert_eq!(m["api"], 2);
        assert_eq!(m["id"], EFFECT_ID);
        assert_eq!(m["category"], "MOS 视效");
        let params = m["params"].as_array().unwrap();
        let i18n: Value = serde_json::from_str(include_str!("i18n.json")).unwrap();
        let i18n_params = i18n["params"].as_object().unwrap();

        let mut flat_count = 0usize;
        let mut seen_groups = Vec::<String>::new();
        for p in params {
            let id = p["id"].as_str().unwrap();
            assert!(i18n_params.contains_key(id), "missing i18n entry for {id}");
            let grp = p["group"].as_str().unwrap().to_owned();
            if seen_groups.last().map(String::as_str) != Some(grp.as_str()) {
                assert!(
                    !seen_groups.contains(&grp),
                    "non-contiguous group `{grp}` on param `{id}`"
                );
                seen_groups.push(grp);
            }
            match p["type"].as_str().unwrap() {
                "text" => {}
                "slider" => {
                    flat_count += 1;
                    let min = p["min"].as_f64().unwrap();
                    let def = p["default"].as_f64().unwrap();
                    let max = p["max"].as_f64().unwrap();
                    assert!(min <= def && def <= max, "bad slider range on {id}");
                }
                "popup" => {
                    flat_count += 1;
                    let opts = p["options"].as_array().unwrap();
                    let def = p["default"].as_u64().unwrap() as usize;
                    assert!(def < opts.len(), "bad popup default on {id}");
                    let zh_opts = i18n_params[id]["options"]["zh"].as_array().unwrap();
                    let en_opts = i18n_params[id]["options"]["en"].as_array().unwrap();
                    assert_eq!(zh_opts.len(), opts.len(), "zh options len mismatch on {id}");
                    assert_eq!(en_opts.len(), opts.len(), "en options len mismatch on {id}");
                }
                "checkbox" => {
                    flat_count += 1;
                }
                other => panic!("unexpected param type {other} on {id}"),
            }
        }
        assert_eq!(flat_count, FLAT_LEN);
        assert_eq!(params.last().unwrap()["id"], "mix");
    }

    #[test]
    fn parse_params_decodes_all_fields() {
        let flat = [
            2.0,  // backend: DepthSmall
            1.0,  // deflicker_enable
            3.0,  // temporal_window
            60.0, // deflicker_strength %
            0.35, // motion_threshold
            1.8,  // normal_strength
            40.0, // detail_enhance %
            50.0, // edge_refine %
            2.5,  // smooth_px
            1.0,  // convention: DirectX
            1.0,  // flip_x
            0.0,  // flip_y
            1.0,  // z_range: Full
            1.0,  // output_mode: MatCap
            0.0,  // preserve_alpha
            80.0, // mix %
        ];
        let texts = vec!["custom/normal.onnx".to_owned()];
        let p = parse_params(&flat, &texts, [0.0, 0.0], [100.0, 100.0], 1.0);
        assert_eq!(p.backend, NormalBackend::DepthV2Small);
        assert_eq!(p.model_path, "custom/normal.onnx");
        assert!(p.deflicker_enable);
        assert_eq!(p.temporal_window, 3);
        assert!((p.deflicker_strength - 0.6).abs() < 1e-6);
        assert!((p.motion_threshold - 0.35).abs() < 1e-6);
        assert!((p.normal_strength - 1.8).abs() < 1e-6);
        assert!((p.detail_enhance - 0.4).abs() < 1e-6);
        assert!((p.edge_refine - 0.5).abs() < 1e-6);
        assert!((p.smooth_px - 2.5).abs() < 1e-6);
        assert_eq!(p.convention, Convention::DirectX);
        assert!(p.flip_x);
        assert!(!p.flip_y);
        assert_eq!(p.z_range, ZRange::Full);
        assert_eq!(p.output_mode, OutputMode::MatCap);
        assert!(!p.preserve_alpha);
        assert!((p.mix - 0.8).abs() < 1e-6);
    }
}
