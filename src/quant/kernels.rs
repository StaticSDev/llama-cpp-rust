//! Tensor dequantization/quantization used by the driver.
//!
//! `llama-quant.cpp` calls into ggml for the actual kernels. The Rust port has
//! no ggml runtime, so that dependency is expressed as the `Quantizer` trait.
//! `NativeQuantizer` implements the legacy types in pure Rust; other types
//! return a descriptive error so a backend can supply its own implementation.

use crate::core::{Error, Result};
use crate::ggml::quants::{
    dequantize_row_q5_K, fp16_to_fp32, fp32_to_fp16, quantize_q5_K, BlockQ5K,
};

use super::types::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, QType};

/// Equivalent of the ggml type traits used by `llama-quant.cpp`.
pub trait Quantizer {
    /// `qtype->to_float` plus the F16/BF16 conversions.
    fn dequantize_row(&self, ty: QType, src: &[u8], dst: &mut [f32]) -> Result<()>;
    /// `ggml_quantize_chunk` for one row.
    fn quantize_row(
        &self,
        ty: QType,
        src: &[f32],
        dst: &mut [u8],
        imatrix: Option<&[f32]>,
    ) -> Result<usize>;
    /// `ggml_validate_row_data`.
    fn validate_row(&self, ty: QType, data: &[u8]) -> bool;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NativeQuantizer;

/// Pick a scale with a small weighted-MSE search when an imatrix is present.
fn weighted_scale(x: &[f32], weights: Option<&[f32]>, initial: f32, span: f32) -> f32 {
    let Some(w) = weights else {
        return initial;
    };
    if w.len() < x.len() || !initial.is_finite() || initial <= 0.0 {
        return initial;
    }
    let mut best = initial;
    let mut best_err = f64::INFINITY;
    for k in -4..=4 {
        let d = initial * (1.0 + 0.02 * k as f32);
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        let mut err = 0.0f64;
        for (j, &v) in x.iter().enumerate() {
            let q = ((v * id).round() as f64).clamp(-span as f64, span as f64 - 1.0);
            let e = v as f64 - q * d as f64;
            err += w[j] as f64 * e * e;
        }
        if err < best_err {
            best_err = err;
            best = d;
        }
    }
    best
}

fn read_f16(src: &[u8], i: usize) -> f32 {
    let b = [src[2 * i], src[2 * i + 1]];
    f16_to_f32(u16::from_le_bytes(b))
}

fn write_f16(dst: &mut [u8], i: usize, value: f32) {
    let b = f32_to_f16(value).to_le_bytes();
    dst[2 * i] = b[0];
    dst[2 * i + 1] = b[1];
}

fn max_abs(x: &[f32]) -> (f32, f32) {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    (amax, max)
}

fn min_max(x: &[f32]) -> (f32, f32) {
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for &v in x {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

fn quant_q4_0(x: &[f32], dst: &mut [u8], w: Option<&[f32]>) {
    let (_, max) = max_abs(x);
    let d = weighted_scale(x, w, max / -8.0, 8.0);
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    write_f16(dst, 0, d);
    for j in 0..16 {
        let a = ((x[j] * id) + 8.5) as i32;
        let b = ((x[16 + j] * id) + 8.5) as i32;
        let qa = a.clamp(0, 15) as u8;
        let qb = b.clamp(0, 15) as u8;
        dst[2 + j] = qa | (qb << 4);
    }
}

fn dequant_q4_0(src: &[u8], dst: &mut [f32]) {
    let d = read_f16(src, 0);
    for j in 0..16 {
        let q = src[2 + j];
        dst[j] = ((q & 0x0f) as i32 - 8) as f32 * d;
        dst[16 + j] = ((q >> 4) as i32 - 8) as f32 * d;
    }
}

fn quant_q4_1(x: &[f32], dst: &mut [u8], w: Option<&[f32]>) {
    let (lo, hi) = min_max(x);
    let d = weighted_scale(x, w, (hi - lo) / 15.0, 15.0);
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let min = if w.is_some() { lo } else { lo };
    write_f16(dst, 0, d);
    write_f16(dst, 1, min);
    for j in 0..16 {
        let a = (((x[j] - min) * id) + 0.5) as i32;
        let b = (((x[16 + j] - min) * id) + 0.5) as i32;
        dst[4 + j] = a.clamp(0, 15) as u8 | ((b.clamp(0, 15) as u8) << 4);
    }
}

fn dequant_q4_1(src: &[u8], dst: &mut [f32]) {
    let d = read_f16(src, 0);
    let m = read_f16(src, 1);
    for j in 0..16 {
        let q = src[4 + j];
        dst[j] = (q & 0x0f) as f32 * d + m;
        dst[16 + j] = (q >> 4) as f32 * d + m;
    }
}

fn quant_q5_0(x: &[f32], dst: &mut [u8], w: Option<&[f32]>) {
    let (_, max) = max_abs(x);
    let d = weighted_scale(x, w, max / -16.0, 16.0);
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    write_f16(dst, 0, d);
    let mut qh = 0u32;
    for j in 0..16 {
        let a = ((x[j] * id) + 16.5) as i32;
        let b = ((x[16 + j] * id) + 16.5) as i32;
        let qa = a.clamp(0, 31) as u32;
        let qb = b.clamp(0, 31) as u32;
        dst[6 + j] = ((qa & 0x0f) | ((qb & 0x0f) << 4)) as u8;
        qh |= ((qa >> 4) & 1) << j;
        qh |= ((qb >> 4) & 1) << (j + 16);
    }
    dst[2..6].copy_from_slice(&qh.to_le_bytes());
}

fn dequant_q5_0(src: &[u8], dst: &mut [f32]) {
    let d = read_f16(src, 0);
    let mut qh = [0u8; 4];
    qh.copy_from_slice(&src[2..6]);
    let qh = u32::from_le_bytes(qh);
    for j in 0..16 {
        let q = src[6 + j];
        let qa = (q & 0x0f) as u32 | ((qh >> j) & 1) << 4;
        let qb = (q >> 4) as u32 | ((qh >> (j + 16)) & 1) << 4;
        dst[j] = (qa as i32 - 16) as f32 * d;
        dst[16 + j] = (qb as i32 - 16) as f32 * d;
    }
}

fn quant_q5_1(x: &[f32], dst: &mut [u8], w: Option<&[f32]>) {
    let (lo, hi) = min_max(x);
    let d = weighted_scale(x, w, (hi - lo) / 31.0, 31.0);
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    write_f16(dst, 0, d);
    write_f16(dst, 1, lo);
    let mut qh = 0u32;
    for j in 0..16 {
        let a = (((x[j] - lo) * id) + 0.5) as i32;
        let b = (((x[16 + j] - lo) * id) + 0.5) as i32;
        let qa = a.clamp(0, 31) as u32;
        let qb = b.clamp(0, 31) as u32;
        dst[8 + j] = ((qa & 0x0f) | ((qb & 0x0f) << 4)) as u8;
        qh |= ((qa >> 4) & 1) << j;
        qh |= ((qb >> 4) & 1) << (j + 16);
    }
    dst[4..8].copy_from_slice(&qh.to_le_bytes());
}

fn dequant_q5_1(src: &[u8], dst: &mut [f32]) {
    let d = read_f16(src, 0);
    let m = read_f16(src, 1);
    let mut qh = [0u8; 4];
    qh.copy_from_slice(&src[4..8]);
    let qh = u32::from_le_bytes(qh);
    for j in 0..16 {
        let q = src[8 + j];
        let qa = (q & 0x0f) as u32 | ((qh >> j) & 1) << 4;
        let qb = (q >> 4) as u32 | ((qh >> (j + 16)) & 1) << 4;
        dst[j] = qa as f32 * d + m;
        dst[16 + j] = qb as f32 * d + m;
    }
}

const QK_K: usize = 256;
const GROUP_MAX_EPS: f32 = 1e-15;

// ggml rounds by adding a magic float and reading the mantissa bits.
fn nearest_int(x: f32) -> i32 {
    let bits = (x + 12582912.0f32).to_bits() as i32;
    (bits & 0x007fffff) - 0x00400000
}

// ggml make_qx_quants with rmse_type = 1.
fn make_qx_quants(x: &[f32], nmax: i32, w: Option<&[f32]>) -> (f32, Vec<i8>) {
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    let mut l = vec![0i8; x.len()];
    if amax < GROUP_MAX_EPS {
        return (0.0, l);
    }
    let mut iscale = -(nmax as f32) / max;
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for (i, &v) in x.iter().enumerate() {
        let q = nearest_int(iscale * v).clamp(-nmax, nmax - 1);
        l[i] = (q + nmax) as i8;
        let weight = w.map_or(v * v, |m| m[i]);
        sumlx += weight * v * q as f32;
        suml2 += weight * (q * q) as f32;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -((nmax as f32) + 0.1f32 * is as f32) / max;
        let (mut slx, mut sl2) = (0.0f32, 0.0f32);
        for (i, &v) in x.iter().enumerate() {
            let q = nearest_int(iscale * v).clamp(-nmax, nmax - 1);
            let weight = w.map_or(v * v, |m| m[i]);
            slx += weight * v * q as f32;
            sl2 += weight * (q * q) as f32;
        }
        if sl2 > 0.0 && slx * slx > best * sl2 {
            for (i, &v) in x.iter().enumerate() {
                let q = nearest_int(iscale * v).clamp(-nmax, nmax - 1);
                l[i] = (q + nmax) as i8;
            }
            scale = slx / sl2;
            best = scale * slx;
        }
    }
    (scale, l)
}

// ggml make_qkx2_quants / make_qkx3_quants (use_mad = false).
fn make_qkx_quants(
    x: &[f32],
    weights: &[f32],
    nmax: i32,
    the_min: &mut f32,
    l: &mut [u8],
    laux: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
) -> f32 {
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        sum_w += weights[i];
        sum_x += weights[i] * v;
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max <= min {
        l.fill(0);
        *the_min = -min;
        return 0.0;
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0.0f32;
    for (i, &v) in x.iter().enumerate() {
        let q = nearest_int(iscale * (v - min)).clamp(0, nmax) as u8;
        l[i] = q;
        let diff = scale * q as f32 + min - v;
        best_error += weights[i] * diff * diff;
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for (i, &v) in x.iter().enumerate() {
            let vq = iscale * (v - min);
            let q = if vq > 0.0 {
                nearest_int(vq.min(nmax as f32)).clamp(0, nmax) as u8
            } else {
                0
            };
            laux[i] = q;
            sum_l += weights[i] * q as f32;
            sum_l2 += weights[i] * q as f32 * q as f32;
            sum_xl += weights[i] * q as f32 * v;
        }
        let denom = sum_w * sum_l2 - sum_l * sum_l;
        if denom > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / denom;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / denom;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0.0f32;
            for (i, &v) in x.iter().enumerate() {
                let diff = this_scale * laux[i] as f32 + this_min - v;
                cur_error += weights[i] * diff * diff;
            }
            if cur_error < best_error {
                l.copy_from_slice(laux);
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    scale
}

// ggml make_qp_quants.
fn make_qp_quants(x: &[f32], nmax: i32, w: &[f32]) -> (f32, Vec<u8>) {
    let mut max = 0.0f32;
    for &v in x {
        if v > max {
            max = v;
        }
    }
    let mut l = vec![0u8; x.len()];
    if max < GROUP_MAX_EPS {
        return (0.0, l);
    }
    let mut iscale = nmax as f32 / max;
    for (i, &v) in x.iter().enumerate() {
        l[i] = nearest_int(iscale * v).min(nmax) as u8;
    }
    let scale = 1.0 / iscale;
    let mut best_mse = 0.0f32;
    for (i, &v) in x.iter().enumerate() {
        let diff = v - scale * l[i] as f32;
        best_mse += w[i] * diff * diff;
    }
    for is in -4..=4 {
        if is == 0 {
            continue;
        }
        let trial = (0.1f32 * is as f32 + nmax as f32) / max;
        let mut mse = 0.0f32;
        for (i, &v) in x.iter().enumerate() {
            let q = nearest_int(trial * v).min(nmax) as u8;
            let diff = v - (1.0 / trial) * q as f32;
            mse += w[i] * diff * diff;
        }
        if mse < best_mse {
            best_mse = mse;
            iscale = trial;
        }
    }
    for (i, &v) in x.iter().enumerate() {
        l[i] = nearest_int(iscale * v).min(nmax) as u8;
    }
    let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
    for (i, &v) in x.iter().enumerate() {
        let q = l[i] as f32;
        sumlx += w[i] * v * q;
        suml2 += w[i] * q * q;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for (i, &v) in x.iter().enumerate() {
            let slx = sumlx - w[i] * v * l[i] as f32;
            let sl2 = suml2 - w[i] * l[i] as f32 * l[i] as f32;
            if slx > 0.0 && sl2 > 0.0 {
                let new_l = nearest_int(v * sl2 / slx).min(nmax) as u8;
                if new_l != l[i] {
                    let nlx = slx + w[i] * v * new_l as f32;
                    let nl2 = sl2 + w[i] * new_l as f32 * new_l as f32;
                    if nlx * nlx * suml2 > sumlx * sumlx * nl2 {
                        l[i] = new_l;
                        sumlx = nlx;
                        suml2 = nl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    let scale = if suml2 > 0.0 { sumlx / suml2 } else { 0.0 };
    (scale, l)
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn quant_q4_k(x: &[f32], dst: &mut [u8], imatrix: Option<&[f32]>) {
    let mut l = [0u8; QK_K];
    let mut laux = [0u8; 32];
    let mut weights = [0.0f32; 32];
    let mut sw = [0.0f32; 8];
    let mut scales = [0.0f32; 8];
    let mut mins = [0.0f32; 8];
    for (b, xb) in x.chunks_exact(QK_K).enumerate() {
        let wb = imatrix.and_then(|m| m.get(b * QK_K..(b + 1) * QK_K));
        if let Some(wb) = wb {
            let sum_x2: f32 = xb.iter().map(|v| v * v).sum();
            let sigma2 = 2.0 * sum_x2 / QK_K as f32;
            for j in 0..8 {
                let wj = &wb[j * 32..(j + 1) * 32];
                for i in 0..32 {
                    let v = xb[j * 32 + i];
                    weights[i] = wj[i] * (sigma2 + v * v).sqrt();
                }
            }
        }
        for j in 0..8 {
            let xj = &xb[j * 32..(j + 1) * 32];
            if wb.is_none() {
                let sum_x2: f32 = xj.iter().map(|v| v * v).sum();
                let av_x = (sum_x2 / 32.0).sqrt();
                for (i, &v) in xj.iter().enumerate() {
                    weights[i] = av_x + v.abs();
                }
            }
            let (rmin, rdelta, nstep) = if wb.is_some() {
                (-0.9f32, 0.05f32, 36)
            } else {
                (-1.0f32, 0.1f32, 20)
            };
            scales[j] = make_qkx_quants(
                xj,
                &weights,
                15,
                &mut mins[j],
                &mut l[j * 32..(j + 1) * 32],
                &mut laux,
                rmin,
                rdelta,
                nstep,
            );
            sw[j] = weights.iter().sum();
        }
        let (d, ls, dmin, lm) = if wb.is_some() {
            let (d, ls) = make_qp_quants(&scales, 63, &sw);
            let (dmin, lm) = make_qp_quants(&mins, 63, &sw);
            (d, ls, dmin, lm)
        } else {
            let mut max_scale = 0.0f32;
            let mut max_min = 0.0f32;
            for j in 0..8 {
                max_scale = max_scale.max(scales[j]);
                max_min = max_min.max(mins[j]);
            }
            let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
            let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
            let ls: Vec<u8> = (0..8)
                .map(|j| (nearest_int(inv_scale * scales[j]) as u8).min(63))
                .collect();
            let lm: Vec<u8> = (0..8)
                .map(|j| (nearest_int(inv_min * mins[j]) as u8).min(63))
                .collect();
            (max_scale / 63.0, ls, max_min / 63.0, lm)
        };
        let out = &mut dst[b * 144..(b + 1) * 144];
        out[4..16].fill(0);
        for j in 0..8 {
            if j < 4 {
                out[4 + j] = ls[j];
                out[8 + j] = lm[j];
            } else {
                out[8 + j] = (ls[j] & 0x0f) | ((lm[j] & 0x0f) << 4);
                out[j] |= (ls[j] >> 4) << 6;
                out[4 + j] |= (lm[j] >> 4) << 6;
            }
        }
        out[0..2].copy_from_slice(&fp32_to_fp16(d).to_le_bytes());
        out[2..4].copy_from_slice(&fp32_to_fp16(dmin).to_le_bytes());
        let d_deq = fp16_to_fp32(u16::from_le_bytes([out[0], out[1]]));
        let min_deq = fp16_to_fp32(u16::from_le_bytes([out[2], out[3]]));
        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &out[4..16]);
            let d = d_deq * sc as f32;
            if d == 0.0 {
                continue;
            }
            let dm = min_deq * m as f32;
            for i in 0..32 {
                let v = (xb[j * 32 + i] + dm) / d;
                l[j * 32 + i] = nearest_int(v).clamp(0, 15) as u8;
            }
        }
        for j in (0..QK_K).step_by(64) {
            for i in 0..32 {
                out[16 + j / 2 + i] = l[j + i] | (l[j + i + 32] << 4);
            }
        }
    }
}

fn dequant_q4_k(src: &[u8], dst: &mut [f32]) {
    let d = fp16_to_fp32(u16::from_le_bytes([src[0], src[1]]));
    let min = fp16_to_fp32(u16::from_le_bytes([src[2], src[3]]));
    let mut is = 0;
    for j in (0..QK_K).step_by(64) {
        let (sc1, m1) = get_scale_min_k4(is, &src[4..16]);
        let (sc2, m2) = get_scale_min_k4(is + 1, &src[4..16]);
        let (d1, m1) = (d * sc1 as f32, min * m1 as f32);
        let (d2, m2) = (d * sc2 as f32, min * m2 as f32);
        for i in 0..32 {
            dst[j + i] = d1 * (src[16 + j / 2 + i] & 0x0f) as f32 - m1;
            dst[j + 32 + i] = d2 * (src[16 + j / 2 + i] >> 4) as f32 - m2;
        }
        is += 2;
    }
}

fn quant_q6_k(x: &[f32], dst: &mut [u8], imatrix: Option<&[f32]>) {
    let mut l = [0i16; QK_K];
    let mut scales = [0.0f32; 16];
    let mut max_scale = 0.0f32;
    let mut max_abs_scale = 0.0f32;
    for (ib, xb) in x.chunks_exact(16).take(16).enumerate() {
        let w = imatrix.and_then(|m| m.get(ib * 16..(ib + 1) * 16));
        let (scale, q) = make_qx_quants(xb, 32, w);
        scales[ib] = scale;
        for i in 0..16 {
            l[ib * 16 + i] = q[i] as i16 + 32;
        }
        if scale.abs() > max_abs_scale {
            max_abs_scale = scale.abs();
            max_scale = scale;
        }
    }
    let out = &mut dst[..210];
    out.fill(0);
    if max_abs_scale < GROUP_MAX_EPS {
        return;
    }
    let iscale = -128.0f32 / max_scale;
    out[208..210].copy_from_slice(&fp32_to_fp16(1.0 / iscale).to_le_bytes());
    for ib in 0..16 {
        out[192 + ib] = 127i32.min(nearest_int(iscale * scales[ib])) as u8;
    }
    let d_block = fp16_to_fp32(u16::from_le_bytes([out[208], out[209]]));
    for j in 0..16 {
        let d = d_block * out[192 + j] as i8 as f32;
        if d == 0.0 {
            continue;
        }
        for i in 0..16 {
            l[j * 16 + i] = nearest_int(x[j * 16 + i] / d).clamp(-32, 31) as i16 + 32;
        }
    }
    let (mut ql_off, mut qh_off) = (0usize, 128usize);
    for base in (0..QK_K).step_by(128) {
        for i in 0..32 {
            let q1 = l[base + i] & 0x0f;
            let q2 = l[base + 32 + i] & 0x0f;
            let q3 = l[base + 64 + i] & 0x0f;
            let q4 = l[base + 96 + i] & 0x0f;
            out[ql_off + i] = (q1 | (q3 << 4)) as u8;
            out[ql_off + 32 + i] = (q2 | (q4 << 4)) as u8;
            out[qh_off + i] = ((l[base + i] >> 4)
                | ((l[base + 32 + i] >> 4) << 2)
                | ((l[base + 64 + i] >> 4) << 4)
                | ((l[base + 96 + i] >> 4) << 6)) as u8;
        }
        ql_off += 64;
        qh_off += 32;
    }
}

fn dequant_q6_k(src: &[u8], dst: &mut [f32]) {
    let d = fp16_to_fp32(u16::from_le_bytes([src[208], src[209]]));
    for (qo, ho, so, yo) in [
        (0usize, 128usize, 192usize, 0usize),
        (64, 160, 200, 128),
    ] {
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((src[qo + l] & 0x0f) | (((src[ho + l] >> 0) & 3) << 4)) as i8 - 32;
            let q2 = ((src[qo + 32 + l] & 0x0f) | (((src[ho + l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((src[qo + l] >> 4) | (((src[ho + l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((src[qo + 32 + l] >> 4) | (((src[ho + l] >> 6) & 3) << 4)) as i8 - 32;
            dst[yo + l] = d * src[so + is] as i8 as f32 * q1 as f32;
            dst[yo + 32 + l] = d * src[so + is + 2] as i8 as f32 * q2 as f32;
            dst[yo + 64 + l] = d * src[so + is + 4] as i8 as f32 * q3 as f32;
            dst[yo + 96 + l] = d * src[so + is + 6] as i8 as f32 * q4 as f32;
        }
    }
}

fn block_q5_k_from_bytes(src: &[u8]) -> BlockQ5K {
    let mut b = BlockQ5K {
        d: 0,
        dmin: 0,
        scales: [0; 12],
        qh: [0; QK_K / 8],
        qs: [0; QK_K / 2],
    };
    b.d = u16::from_le_bytes([src[0], src[1]]);
    b.dmin = u16::from_le_bytes([src[2], src[3]]);
    b.scales.copy_from_slice(&src[4..16]);
    b.qh.copy_from_slice(&src[16..48]);
    b.qs.copy_from_slice(&src[48..176]);
    b
}

fn block_q5_k_to_bytes(b: &BlockQ5K, dst: &mut [u8]) {
    dst[0..2].copy_from_slice(&b.d.to_le_bytes());
    dst[2..4].copy_from_slice(&b.dmin.to_le_bytes());
    dst[4..16].copy_from_slice(&b.scales);
    dst[16..48].copy_from_slice(&b.qh);
    dst[48..176].copy_from_slice(&b.qs);
}

fn quant_q8_0(x: &[f32], dst: &mut [u8], w: Option<&[f32]>) {
    let (amax, _) = max_abs(x);
    let d = weighted_scale(x, w, amax / 127.0, 127.0);
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    write_f16(dst, 0, d);
    for (j, &v) in x.iter().enumerate().take(32) {
        dst[2 + j] = (v * id).round().clamp(-128.0, 127.0) as i8 as u8;
    }
}

fn dequant_q8_0(src: &[u8], dst: &mut [f32]) {
    let d = read_f16(src, 0);
    for j in 0..32 {
        dst[j] = (src[2 + j] as i8) as f32 * d;
    }
}

impl Quantizer for NativeQuantizer {
    fn dequantize_row(&self, ty: QType, src: &[u8], dst: &mut [f32]) -> Result<()> {
        match ty {
            QType::F32 => {
                if src.len() < dst.len() * 4 {
                    return Err(Error::new("f32 row data is too short"));
                }
                for (i, out) in dst.iter_mut().enumerate() {
                    let mut b = [0u8; 4];
                    b.copy_from_slice(&src[i * 4..i * 4 + 4]);
                    *out = f32::from_le_bytes(b);
                }
            }
            QType::F16 => {
                if src.len() < dst.len() * 2 {
                    return Err(Error::new("f16 row data is too short"));
                }
                for (i, out) in dst.iter_mut().enumerate() {
                    *out = f16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                }
            }
            QType::Bf16 => {
                if src.len() < dst.len() * 2 {
                    return Err(Error::new("bf16 row data is too short"));
                }
                for (i, out) in dst.iter_mut().enumerate() {
                    *out = bf16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                }
            }
            QType::Q4_0
            | QType::Q4_1
            | QType::Q5_0
            | QType::Q5_1
            | QType::Q8_0
            | QType::Q4K
            | QType::Q5K
            | QType::Q6K => {
                let bs = ty.blck_size() as usize;
                if dst.len() % bs != 0 {
                    return Err(Error::new(format!(
                        "row length {} is not divisible by block size {}",
                        dst.len(),
                        bs
                    )));
                }
                let row = ty.row_size(dst.len() as i64);
                if src.len() < row {
                    return Err(Error::new(format!("{} row data is too short", ty.name())));
                }
                let blck_bytes = ty.type_size();
                let nblocks = dst.len() / bs;
                for b in 0..nblocks {
                    let s = &src[b * blck_bytes..(b + 1) * blck_bytes];
                    let d = &mut dst[b * bs..(b + 1) * bs];
                    match ty {
                        QType::Q4_0 => dequant_q4_0(s, d),
                        QType::Q4_1 => dequant_q4_1(s, d),
                        QType::Q5_0 => dequant_q5_0(s, d),
                        QType::Q5_1 => dequant_q5_1(s, d),
                        QType::Q8_0 => dequant_q8_0(s, d),
                        QType::Q4K => dequant_q4_k(s, d),
                        QType::Q5K => dequantize_row_q5_K(
                            std::slice::from_mut(&mut block_q5_k_from_bytes(s)),
                            d,
                            d.len(),
                        )?,
                        QType::Q6K => dequant_q6_k(s, d),
                        _ => unreachable!(),
                    }
                }
            }
            other => {
                return Err(Error::new(format!(
                    "no pure-Rust dequantizer for type {}; supply a Quantizer implementation",
                    other.name()
                )))
            }
        }
        Ok(())
    }

    fn quantize_row(
        &self,
        ty: QType,
        src: &[f32],
        dst: &mut [u8],
        imatrix: Option<&[f32]>,
    ) -> Result<usize> {
        let row = ty.row_size(src.len() as i64);
        if dst.len() < row {
            return Err(Error::new(format!(
                "{} output row buffer is too short",
                ty.name()
            )));
        }
        match ty {
            QType::F32 => {
                for (i, &v) in src.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            QType::F16 => {
                for (i, &v) in src.iter().enumerate() {
                    dst[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            QType::Bf16 => {
                for (i, &v) in src.iter().enumerate() {
                    dst[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            }
            QType::Q5K => {
                if src.len() % QK_K != 0 {
                    return Err(Error::new(format!(
                        "row length {} is not divisible by block size {}",
                        src.len(),
                        QK_K
                    )));
                }
                let bb = ty.type_size();
                for b in 0..src.len() / QK_K {
                    let w = imatrix.and_then(|m| m.get(b * QK_K..(b + 1) * QK_K));
                    let mut block = BlockQ5K {
                        d: 0,
                        dmin: 0,
                        scales: [0; 12],
                        qh: [0; QK_K / 8],
                        qs: [0; QK_K / 2],
                    };
                    quantize_q5_K(
                        &src[b * QK_K..(b + 1) * QK_K],
                        std::slice::from_mut(&mut block),
                        1,
                        QK_K,
                        w,
                    )?;
                    block_q5_k_to_bytes(&block, &mut dst[b * bb..(b + 1) * bb]);
                }
            }
            QType::Q4_0
            | QType::Q4_1
            | QType::Q5_0
            | QType::Q5_1
            | QType::Q8_0
            | QType::Q4K
            | QType::Q6K => {
                let bs = ty.blck_size() as usize;
                if src.len() % bs != 0 {
                    return Err(Error::new(format!(
                        "row length {} is not divisible by block size {}",
                        src.len(),
                        bs
                    )));
                }
                let bb = ty.type_size();
                let nblocks = src.len() / bs;
                for b in 0..nblocks {
                    let x = &src[b * bs..(b + 1) * bs];
                    let w = imatrix.and_then(|m| m.get(b * bs..(b + 1) * bs));
                    let out = &mut dst[b * bb..(b + 1) * bb];
                    match ty {
                        QType::Q4_0 => quant_q4_0(x, out, w),
                        QType::Q4_1 => quant_q4_1(x, out, w),
                        QType::Q5_0 => quant_q5_0(x, out, w),
                        QType::Q5_1 => quant_q5_1(x, out, w),
                        QType::Q8_0 => quant_q8_0(x, out, w),
                        QType::Q4K => quant_q4_k(x, out, w),
                        QType::Q6K => quant_q6_k(x, out, w),
                        _ => unreachable!(),
                    }
                }
            }
            other => {
                return Err(Error::new(format!(
                    "no pure-Rust quantizer for type {}; supply a Quantizer implementation",
                    other.name()
                )))
            }
        }
        Ok(row)
    }

    fn validate_row(&self, ty: QType, data: &[u8]) -> bool {
        let bs = ty.blck_size();
        bs > 0 && ty.type_size() > 0 && data.len() % ty.type_size() == 0
    }
}

/// `llama_tensor_dequantize_impl`: split a slab into thread-sized ranges.
pub fn dequantize_slab(
    quant: &impl Quantizer,
    ty: QType,
    src: &[u8],
    dst: &mut [f32],
    nthread: usize,
) -> Result<()> {
    if ty != QType::F16 && ty != QType::Bf16 && ty != QType::F8E4M3 && !ty.is_quantized() {
        return Err(Error::new(format!(
            "cannot dequantize/convert tensor type {}",
            ty.name()
        )));
    }
    if nthread < 2 {
        return quant.dequantize_row(ty, src, dst);
    }
    let block_size = if ty == QType::F16 || ty == QType::Bf16 {
        1usize
    } else {
        ty.blck_size().max(1) as usize
    };
    let block_bytes = ty.type_size();
    if dst.len() % block_size != 0 {
        return Err(Error::new("element count is not divisible by block size"));
    }
    let nblocks = dst.len() / block_size;
    let per = nblocks / nthread;
    let spare = nblocks - per * nthread;
    let mut in_off = 0;
    let mut out_off = 0;
    for t in 0..nthread {
        let blocks = per + if t == nthread - 1 { spare } else { 0 };
        let elems = blocks * block_size;
        let bytes = blocks * block_bytes;
        quant.dequantize_row(
            ty,
            src.get(in_off..in_off + bytes).unwrap_or(&[]),
            &mut dst[out_off..out_off + elems],
        )?;
        in_off += bytes;
        out_off += elems;
    }
    Ok(())
}

/// `llama_tensor_quantize_impl`: rows are split at expert boundaries.
pub fn quantize_slab(
    quant: &impl Quantizer,
    new_type: QType,
    src: &[f32],
    dst: &mut Vec<u8>,
    first_row: i64,
    nrows: i64,
    nrows_per_expert: i64,
    n_per_row: usize,
    imatrix: Option<&[f32]>,
) -> Result<usize> {
    let row_size = new_type.row_size(n_per_row as i64);
    let mut written = 0usize;
    let mut row = 0i64;
    while row < nrows {
        let global = first_row + row;
        let this_nrow = (nrows - row).min(nrows_per_expert - global % nrows_per_expert.max(1));
        // Quantize row groups so each expert gets its own imatrix slice.
        let end = (row + this_nrow) as usize * row_size;
        if dst.len() < end {
            dst.resize(end, 0);
        }
        for r in 0..this_nrow as usize {
            let row_global = global + r as i64;
            let slice = if let Some(im) = imatrix {
                let idx = (row_global / nrows_per_expert.max(1)) as usize * n_per_row;
                im.get(idx..idx + n_per_row)
            } else {
                None
            };
            let out_begin = (row as usize + r) * row_size;
            let size = quant.quantize_row(
                new_type,
                &src[(row as usize + r) * n_per_row..(row as usize + r + 1) * n_per_row],
                &mut dst[out_begin..end],
                slice,
            )?;
            if !quant.validate_row(new_type, &dst[out_begin..out_begin + size]) {
                return Err(Error::new("quantized data validation failed"));
            }
        }
        written += this_nrow as usize * row_size;
        row += this_nrow;
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_round_trip() {
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 16.0).collect();
        let q = NativeQuantizer;
        let mut buf = vec![0u8; 34];
        let n = q.quantize_row(QType::Q8_0, &x, &mut buf, None).unwrap();
        assert_eq!(n, 34);
        let mut out = vec![0.0f32; 32];
        q.dequantize_row(QType::Q8_0, &buf, &mut out).unwrap();
        for (a, b) in x.iter().zip(out.iter()) {
            assert!((a - b).abs() < 0.01);
        }
    }

    #[test]
    fn k_quant_block_layout() {
        assert_eq!(QType::Q4K.type_size(), 144);
        assert_eq!(QType::Q4K.blck_size(), 256);
        assert_eq!(QType::Q4K.bits_per_weight(), 4.5);
        assert_eq!(QType::Q4K.name(), "q4_K");
        assert_eq!(QType::Q5K.type_size(), 176);
        assert_eq!(QType::Q5K.blck_size(), 256);
        assert_eq!(QType::Q5K.bits_per_weight(), 5.5);
        assert_eq!(QType::Q5K.name(), "q5_K");
        assert_eq!(QType::Q6K.type_size(), 210);
        assert_eq!(QType::Q6K.blck_size(), 256);
        assert_eq!(QType::Q6K.name(), "q6_K");
    }

    fn synthetic_row() -> Vec<f32> {
        (0..512)
            .map(|i| {
                let t = i as f32;
                (t * 0.37).sin() * (0.4 + (t / 97.0).fract()) - 0.2
            })
            .collect()
    }

    #[test]
    fn k_quants_match_ggml_reference_bytes() {
        use crate::ggml::quants::{
            quantize_row_q4_K_ref, quantize_row_q5_K_ref, quantize_row_q6_K_ref, BlockQ4K,
            BlockQ5K, BlockQ6K,
        };
        let x = synthetic_row();
        let q = NativeQuantizer;
        let mut ours4 = vec![0u8; 2 * 144];
        q.quantize_row(QType::Q4K, &x, &mut ours4, None).unwrap();
        let mut b4 = [BlockQ4K { d: 0, dmin: 0, scales: [0; 12], qs: [0; 128] }; 2];
        quantize_row_q4_K_ref(&x, &mut b4, x.len()).unwrap();
        let mut ref4 = Vec::new();
        for b in &b4 {
            ref4.extend_from_slice(&b.d.to_le_bytes());
            ref4.extend_from_slice(&b.dmin.to_le_bytes());
            ref4.extend_from_slice(&b.scales);
            ref4.extend_from_slice(&b.qs);
        }
        assert_eq!(ours4, ref4);

        let mut ours5 = vec![0u8; 2 * 176];
        q.quantize_row(QType::Q5K, &x, &mut ours5, None).unwrap();
        let mut b5 = [BlockQ5K {
            d: 0,
            dmin: 0,
            scales: [0; 12],
            qh: [0; 32],
            qs: [0; 128],
        }; 2];
        quantize_row_q5_K_ref(&x, &mut b5, x.len()).unwrap();
        let mut ref5 = Vec::new();
        for b in &b5 {
            ref5.extend_from_slice(&b.d.to_le_bytes());
            ref5.extend_from_slice(&b.dmin.to_le_bytes());
            ref5.extend_from_slice(&b.scales);
            ref5.extend_from_slice(&b.qh);
            ref5.extend_from_slice(&b.qs);
        }
        assert_eq!(ours5, ref5);

        let mut ours6 = vec![0u8; 2 * 210];
        q.quantize_row(QType::Q6K, &x, &mut ours6, None).unwrap();
        let mut b6 = [BlockQ6K { ql: [0; 128], qh: [0; 64], scales: [0; 16], d: 0 }; 2];
        quantize_row_q6_K_ref(&x, &mut b6, x.len()).unwrap();
        let mut ref6 = Vec::new();
        for b in &b6 {
            ref6.extend_from_slice(&b.ql);
            ref6.extend_from_slice(&b.qh);
            for &s in &b.scales {
                ref6.push(s as u8);
            }
            ref6.extend_from_slice(&b.d.to_le_bytes());
        }
        assert_eq!(ours6, ref6);
    }

    #[test]
    fn q4_k_round_trip_error_bound() {
        let x = synthetic_row();
        let q = NativeQuantizer;
        let mut buf = vec![0u8; 2 * 144];
        assert_eq!(q.quantize_row(QType::Q4K, &x, &mut buf, None).unwrap(), 288);
        let mut out = vec![0.0f32; x.len()];
        q.dequantize_row(QType::Q4K, &buf, &mut out).unwrap();
        let mse: f64 = x
            .iter()
            .zip(out.iter())
            .map(|(a, b)| {
                let d = *a as f64 - *b as f64;
                d * d
            })
            .sum::<f64>()
            / x.len() as f64;
        assert!(mse < 0.01, "q4_K mse {mse}");
    }

    #[test]
    fn q5_k_round_trip_error_bound() {
        let x = synthetic_row();
        let q = NativeQuantizer;
        let mut buf = vec![0u8; 2 * 176];
        assert_eq!(q.quantize_row(QType::Q5K, &x, &mut buf, None).unwrap(), 352);
        let mut out = vec![0.0f32; x.len()];
        q.dequantize_row(QType::Q5K, &buf, &mut out).unwrap();
        let mae: f64 = x
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (*a as f64 - *b as f64).abs())
            .sum::<f64>()
            / x.len() as f64;
        assert!(mae < 0.05, "q5_K mae {mae}");
    }

    #[test]
    fn q5_k_dequant_byte_layout() {
        let q = NativeQuantizer;
        let mut buf = vec![0u8; 176];
        buf[0..2].copy_from_slice(&fp32_to_fp16(0.25).to_le_bytes());
        buf[2..4].copy_from_slice(&fp32_to_fp16(0.5).to_le_bytes());
        buf[4] = 16;
        buf[5] = 8;
        buf[16] = 0x01;
        buf[48] = 3 | (5 << 4);
        let mut out = vec![0.0f32; 256];
        q.dequantize_row(QType::Q5K, &buf, &mut out).unwrap();
        let d = fp16_to_fp32(fp32_to_fp16(0.25));
        assert_eq!(out[0], d * 16.0 * 19.0);
        assert_eq!(out[32], d * 8.0 * 5.0);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn q6_k_round_trip_error_bound() {
        let x = synthetic_row();
        let q = NativeQuantizer;
        let mut buf = vec![0u8; 2 * 210];
        assert_eq!(q.quantize_row(QType::Q6K, &x, &mut buf, None).unwrap(), 420);
        let mut out = vec![0.0f32; x.len()];
        q.dequantize_row(QType::Q6K, &buf, &mut out).unwrap();
        let mse: f64 = x
            .iter()
            .zip(out.iter())
            .map(|(a, b)| {
                let d = *a as f64 - *b as f64;
                d * d
            })
            .sum::<f64>()
            / x.len() as f64;
        assert!(mse < 0.005, "q6_K mse {mse}");
    }
}
