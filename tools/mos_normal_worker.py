#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 MOSSLS

"""Persistent binary-framed ONNX surface normal estimation worker for `mos.ainormal`.

Loads Metric3D ViT-Small (direct surface normal) or Depth Anything V2 Base/Small
(edge-preserving 3D unprojected surface normals) once and keeps the session warm.

Protocol (little-endian):
  Request:  b"MNM1" + w(u32) + h(u32) + mode(u32) + path_len(u32) + model_path(utf8) + rgb_u8(w*h*3)
  Response: status(u32, 0=ok) + ow(u32) + oh(u32) + normals_xyz_f32(ow*oh*3*4)
            (unit vectors (nx, ny, nz) with nz >= 0 facing camera, OpenGL Y+ up convention)
"""

import os
import struct
import sys
import numpy as np
import onnxruntime as ort

# Keep stdout strictly clean for binary protocol frames.
ort.set_default_logger_severity(3)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_SESSIONS = {}


def get_session(model_path: str):
    sess = _SESSIONS.get(model_path)
    if sess is not None:
        return sess
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpus = os.cpu_count() or 4
    so.intra_op_num_threads = max(1, min(8, cpus))
    # Auto-prefer GPU when a compatible CUDA runtime is installed, silently fall back to CPU.
    sess = ort.InferenceSession(
        model_path,
        sess_options=so,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    _SESSIONS[model_path] = sess
    return sess


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def write_error(out, msg: str):
    data = msg.encode("utf-8", errors="replace")[:4096]
    out.write(struct.pack("<III", 1, len(data), 0))
    out.write(data)
    out.flush()


def normalize_normals_gl(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray) -> np.ndarray:
    """Clamp to camera-facing hemisphere (nz >= 0) and unit-normalize into HxWx3 float32."""
    nz = np.maximum(nz, 0.0)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    safe = np.where(length > 1e-6, length, 1.0)
    ox = np.where(length > 1e-6, nx / safe, 0.0)
    oy = np.where(length > 1e-6, ny / safe, 0.0)
    oz = np.where(length > 1e-6, nz / safe, 1.0)
    stacked = np.stack([ox, oy, oz], axis=-1).astype(np.float32, copy=False)
    bad = ~np.isfinite(stacked)
    if bad.any():
        stacked = stacked.copy()
        stacked[bad] = 0.0
        stacked[:, :, 2] = np.where(bad.any(axis=-1), 1.0, stacked[:, :, 2])
    return np.ascontiguousarray(stacked, dtype="<f4")


def depth_to_normals_unprojected(depth: np.ndarray, inverse_disparity: bool) -> np.ndarray:
    """Convert a 2D depth/disparity map into OpenGL unit normals via 3D unprojection.

    P(u, v) = D * [(u - cx)/f, (v - cy)/f, 1]
    normal  = normalize(dP/du x dP/dv)
    """
    h, w = depth.shape
    d = np.asarray(depth, dtype=np.float32)
    finite = np.isfinite(d)
    if not finite.any():
        return normalize_normals_gl(
            np.zeros((h, w), dtype=np.float32),
            np.zeros((h, w), dtype=np.float32),
            np.ones((h, w), dtype=np.float32),
        )
    fill = float(np.median(d[finite]))
    d = np.where(finite, d, fill)

    if inverse_disparity:
        # Depth Anything V2 outputs relative inverse depth (larger = nearer).
        dmin = float(d.min())
        dmax = float(d.max())
        span = max(dmax - dmin, 1e-6)
        dn = np.clip((d - dmin) / span, 0.0, 1.0)
        # Map disparity [0..1] to positive metric-like depth [far..near] smoothly
        # so unprojection preserves sharp silhouettes without divide-by-zero spikes.
        z = 1.0 + (1.0 - dn) * 2.5
    else:
        # Metric3D predicted_depth is positive metric depth in meters (smaller = nearer).
        p1 = float(np.percentile(d, 1.0))
        p99 = float(np.percentile(d, 99.0))
        span = max(p99 - p1, 1e-4)
        z = 1.0 + np.clip((d - p1) / span, 0.0, 1.0) * 2.5

    # Pinhole intrinsics approximation (FoV ~50 deg).
    f = float(max(w, h)) * 0.9
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    uu, vv = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    # Use OpenGL camera space directly: X right, Y up, Z toward camera (-z distance).
    px = z * (uu - cx) / f
    py = -z * (vv - cy) / f
    pz = -z

    # Central differences with edge clamping via np.gradient
    dpx_du = np.gradient(px, axis=1)
    dpy_du = np.gradient(py, axis=1)
    dpz_du = np.gradient(pz, axis=1)

    dpx_dv = np.gradient(px, axis=0)
    dpy_dv = np.gradient(py, axis=0)
    dpz_dv = np.gradient(pz, axis=0)

    # Cross product (dP/dv x dP/du) points toward camera (+Z) when v increases downward.
    nx = dpy_dv * dpz_du - dpz_dv * dpy_du
    ny = dpz_dv * dpx_du - dpx_dv * dpz_du
    nz = dpx_dv * dpy_du - dpy_dv * dpx_du

    # Ensure hemisphere faces camera.
    flip = np.where(nz < 0.0, -1.0, 1.0).astype(np.float32)
    nx *= flip
    ny *= flip
    nz *= flip

    return normalize_normals_gl(nx, ny, nz)


def run_metric3d(sess, rgb_u8: np.ndarray) -> np.ndarray:
    """Metric3D ViT-Small ONNX inference.

    Verified against onnx-community/metric3d-vit-small/resolve/main/onnx/model_fp16.onnx:
    - Input `pixel_values`: [1, 3, H, W], tensor(float16), raw [0..255] (normalization baked in graph).
    - Output `predicted_normal`: [1, 3, H', W'] in OpenCV coords (+X right, +Y down, +Z into scene).
      Converted to OpenGL (+X right, +Y up, +Z toward camera) via (nx, -ny, -nz).
    """
    in_info = sess.get_inputs()[0]
    in_dtype = np.float16 if "float16" in in_info.type else np.float32
    arr = rgb_u8.astype(np.float32)
    chw = np.transpose(arr, (2, 0, 1))[None, :, :, :].astype(in_dtype)

    out_names = [o.name for o in sess.get_outputs()]
    outs = sess.run(out_names, {in_info.name: chw})
    by_name = dict(zip(out_names, outs))

    if "predicted_normal" in by_name:
        pred_n = np.asarray(by_name["predicted_normal"], dtype=np.float32)
        if pred_n.ndim == 4 and pred_n.shape[1] == 3:
            n = pred_n[0]
            # OpenCV (+X right, +Y down, +Z into scene) -> OpenGL (+X right, +Y up, +Z toward camera)
            return normalize_normals_gl(n[0], -n[1], -n[2])

    # Fallback if a custom Metric3D model only exports depth
    depth_tensor = by_name.get("predicted_depth", outs[0])
    d = np.squeeze(np.asarray(depth_tensor, dtype=np.float32))
    if d.ndim != 2:
        raise RuntimeError(f"unexpected Metric3D output shape {np.asarray(depth_tensor).shape}")
    return depth_to_normals_unprojected(d, inverse_disparity=False)


def run_depth_v2(sess, rgb_u8: np.ndarray) -> np.ndarray:
    """Depth Anything V2 Small/Base ONNX inference -> 3D unprojected OpenGL normals."""
    in_info = sess.get_inputs()[0]
    in_dtype = np.float16 if "float16" in in_info.type else np.float32
    arr = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))[None, :, :, :].astype(in_dtype)

    pred = sess.run(None, {in_info.name: chw})[0]
    d = np.squeeze(np.asarray(pred, dtype=np.float32))
    if d.ndim != 2:
        raise RuntimeError(f"unexpected depth output shape {np.asarray(pred).shape}")
    return depth_to_normals_unprojected(d, inverse_disparity=True)


def main():
    inp = sys.stdin.buffer
    out = sys.stdout.buffer
    while True:
        hdr = read_exact(inp, 20)
        if not hdr or len(hdr) < 20:
            break
        magic, w, h, mode, plen = struct.unpack("<4sIIII", hdr)
        if magic != b"MNM1" or w == 0 or h == 0 or w > 2048 or h > 2048 or plen > 4096:
            write_error(out, "bad request header")
            break
        path_bytes = read_exact(inp, plen)
        if len(path_bytes) < plen:
            break
        rgb_len = w * h * 3
        rgb_bytes = read_exact(inp, rgb_len)
        if len(rgb_bytes) < rgb_len:
            break
        model_path = path_bytes.decode("utf-8", errors="replace")
        try:
            sess = get_session(model_path)
            rgb_u8 = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3))
            if mode == 0:
                normals = run_metric3d(sess, rgb_u8)
            elif mode == 1:
                normals = run_depth_v2(sess, rgb_u8)
            else:
                raise RuntimeError(f"unsupported worker mode {mode}")
            oh, ow, ch = normals.shape
            if ch != 3:
                raise RuntimeError(f"unexpected normal channel count {ch}")
            out.write(struct.pack("<III", 0, ow, oh))
            out.write(np.ascontiguousarray(normals, dtype="<f4").tobytes())
            out.flush()
        except Exception as exc:
            write_error(out, str(exc))


if __name__ == "__main__":
    main()
