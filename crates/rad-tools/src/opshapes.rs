//! Operand shapes, dtype widening/narrowing, and seeded normal fill (`tools/opshapes.{h,cpp}`).

use std::ffi::{c_char, c_void};

use rad_core::{RAD_E_SHAPE, RAD_E_UNSUPPORTED, RAD_OK};
use rad_format::{
    rad_bf16_to_f32, rad_dtype_bytes, rad_f16_to_f32, rad_fp8e4m3_to_f32, rad_fp8e5m2_to_f32,
    RAD_BF16, RAD_BOOL, RAD_F16, RAD_F32, RAD_F8E4M3, RAD_F8E5M2, RAD_I16, RAD_I32, RAD_I64,
    RAD_I8, RAD_MAX_RANK, RAD_U32, RAD_U8,
};

use crate::abi::{
    bytes_to_str, for_blocks, params_get_i, params_get_s, splitmix64, RadOpdDesc, RadParam,
    RAD_FILL_GATE_CUMSUM, RAD_FILL_INDEX, RAD_FILL_SAMPLE_PARAMS, RAD_FILL_SIGMOID,
    RAD_FILL_TRI_LOWER, RAD_FILL_UNIT_ROW, RAD_OPD_F_ABSENT, RAD_OPD_F_IDX_CU,
    RAD_OPD_F_IDX_HISTORY, RAD_OPD_F_IDX_PREFIX, RAD_OPD_F_IDX_UNIQUE,
};

pub const RAD_FILL_BLOCK: i64 = 1 << 16;

pub const OP_FILL_NORMAL: i32 = 0;
pub const OP_FILL_SIGMOID: i32 = 1;
pub const OP_FILL_GATE_CUMSUM: i32 = 2;
pub const OP_FILL_TRI_LOWER: i32 = 3;
pub const OP_FILL_UNIT_ROW: i32 = 4;
pub const OP_FILL_SAMPLE_PARAMS: i32 = 5;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpdShape {
    pub dtype: u32,
    pub shape: Vec<i64>,
    pub is_index: bool,
    pub idx_max: i64,
    pub idx_const: i64,
    pub idx_unique: bool,
    pub idx_cu: bool,
    pub idx_prefix: bool,
    pub idx_history: bool,
    pub fill: i32,
    pub fill_chunk: i64,
    pub absent: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RadRustOpdShape {
    pub dtype: u32,
    pub rank: u32,
    pub shape: [i64; RAD_MAX_RANK],
    pub is_index: bool,
    pub idx_max: i64,
    pub idx_const: i64,
    pub idx_unique: bool,
    pub idx_cu: bool,
    pub idx_prefix: bool,
    pub idx_history: bool,
    pub fill: i32,
    pub fill_chunk: i64,
    pub absent: bool,
}

impl From<&OpdShape> for RadRustOpdShape {
    fn from(o: &OpdShape) -> Self {
        let mut r = RadRustOpdShape {
            dtype: o.dtype,
            rank: o.shape.len().min(RAD_MAX_RANK) as u32,
            shape: [0; RAD_MAX_RANK],
            is_index: o.is_index,
            idx_max: o.idx_max,
            idx_const: o.idx_const,
            idx_unique: o.idx_unique,
            idx_cu: o.idx_cu,
            idx_prefix: o.idx_prefix,
            idx_history: o.idx_history,
            fill: o.fill,
            fill_chunk: o.fill_chunk,
            absent: o.absent,
        };
        for (i, &d) in o.shape.iter().take(RAD_MAX_RANK).enumerate() {
            r.shape[i] = d;
        }
        r
    }
}

pub fn convert_opd_desc(d: &RadOpdDesc) -> Result<OpdShape, i32> {
    if d.rank == 0 || d.rank > RAD_MAX_RANK as u32 {
        if (d.flags & RAD_OPD_F_ABSENT) == 0 {
            return Err(RAD_E_SHAPE);
        }
    }
    let rank = (d.rank as usize).min(RAD_MAX_RANK);
    let shape = d.shape[..rank].to_vec();
    let absent = (d.flags & RAD_OPD_F_ABSENT) != 0;
    for &e in &shape {
        if e <= 0 && !absent {
            return Err(RAD_E_SHAPE);
        }
    }
    let fill = match d.fill {
        RAD_FILL_SIGMOID => OP_FILL_SIGMOID,
        RAD_FILL_GATE_CUMSUM => OP_FILL_GATE_CUMSUM,
        RAD_FILL_TRI_LOWER => OP_FILL_TRI_LOWER,
        RAD_FILL_UNIT_ROW => OP_FILL_UNIT_ROW,
        RAD_FILL_SAMPLE_PARAMS => OP_FILL_SAMPLE_PARAMS,
        _ => OP_FILL_NORMAL,
    };
    Ok(OpdShape {
        dtype: d.dtype,
        shape,
        is_index: d.fill == RAD_FILL_INDEX,
        idx_max: d.idx_max,
        idx_const: d.idx_const,
        idx_unique: (d.flags & RAD_OPD_F_IDX_UNIQUE) != 0,
        idx_cu: (d.flags & RAD_OPD_F_IDX_CU) != 0,
        idx_prefix: (d.flags & RAD_OPD_F_IDX_PREFIX) != 0,
        idx_history: (d.flags & RAD_OPD_F_IDX_HISTORY) != 0,
        fill,
        fill_chunk: d.fill_chunk,
        absent,
    })
}

pub fn operand_shapes(op: &str, params: &[RadParam], n_opd: i32, m: i64) -> Result<Vec<OpdShape>, i32> {
    if op != "gemm_nt_q" {
        return Err(RAD_E_UNSUPPORTED);
    }
    let gi = |k: &str, dflt: i64| -> i64 { params_get_i(params, k).unwrap_or(dflt) };
    let n = gi("N", 0);
    let k = gi("K", 0);
    let group = gi("group", 128);
    let q = params_get_s(params, "dtype");

    let mut out = Vec::new();
    let push_shape = |out: &mut Vec<OpdShape>, dtype: u32, shape: Vec<i64>| {
        out.push(OpdShape {
            dtype,
            shape,
            idx_const: -1,
            ..OpdShape::default()
        });
    };
    let skip_opd = |out: &mut Vec<OpdShape>| {
        out.push(OpdShape {
            dtype: RAD_F32,
            absent: true,
            idx_const: -1,
            ..OpdShape::default()
        });
    };

    match q {
        Some("mxfp4a8") => {
            if n <= 0 || k <= 0 || group != 32 {
                return Err(RAD_E_UNSUPPORTED);
            }
            push_shape(&mut out, RAD_F8E4M3, vec![m, k]);
            push_shape(&mut out, RAD_F32, vec![m, (k + 127) / 128]);
            push_shape(&mut out, RAD_U8, vec![n, k / 2]);
            push_shape(&mut out, RAD_U8, vec![k / 32, n]);
            push_shape(&mut out, RAD_BF16, vec![m, n]);
            skip_opd(&mut out);
            push_shape(&mut out, RAD_U8, vec![n]);
        }
        Some("w2a8") => {
            if n <= 0 || k <= 0 || group != 128 || (k % 128) != 0 || (n % 16) != 0 {
                return Err(RAD_E_UNSUPPORTED);
            }
            push_shape(&mut out, RAD_I8, vec![m, k]);
            push_shape(&mut out, RAD_F32, vec![m, 1]);
            push_shape(&mut out, RAD_U8, vec![n, k / 4]);
            push_shape(&mut out, RAD_U32, vec![n, k / group]);
            push_shape(&mut out, RAD_BF16, vec![m, n]);
            push_shape(&mut out, RAD_F32, vec![k / group, (m + 15) / 16 * 16]);
            skip_opd(&mut out);
        }
        Some("w5a8i8") | Some("w4a8i8_asym") => {
            if n <= 0 || k <= 0 || group != 128 || (k % 128) != 0 || (n % 16) != 0 {
                return Err(RAD_E_UNSUPPORTED);
            }
            let pb1 = gi("pb1", 0);
            let pb2 = gi("pb2", 0);
            let e1 = if pb1 > 0 && pb1 < n { pb1 } else { n };
            let mut e2 = if pb2 > 0 && pb2 < n { pb2 } else { n };
            if e2 < e1 {
                e2 = e1;
            }
            let parts = if e2 < n {
                3
            } else if e1 < n {
                2
            } else {
                1
            };
            let five = q == Some("w5a8i8");
            push_shape(&mut out, RAD_I8, vec![m, parts * k]);
            push_shape(&mut out, RAD_F32, vec![m, parts * (k / 128)]);
            push_shape(&mut out, RAD_U8, vec![n, if five { k * 5 / 8 } else { k / 2 }]);
            push_shape(&mut out, RAD_U32, vec![n, k / group]);
            push_shape(&mut out, RAD_BF16, vec![m, n]);
            skip_opd(&mut out);
            skip_opd(&mut out);
        }
        _ => return Err(RAD_E_UNSUPPORTED),
    }

    if out.len() as i32 != n_opd {
        return Err(RAD_E_UNSUPPORTED);
    }
    for s in &out {
        for &d in &s.shape {
            if d <= 0 {
                return Err(RAD_E_UNSUPPORTED);
            }
        }
    }
    Ok(out)
}

pub fn widen(src: &[u8], dtype: u32, n: usize, out: &mut [f32]) {
    out.fill(0.0);
    match dtype {
        RAD_F32 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                let b = &src[i * 4..i * 4 + 4];
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        RAD_BF16 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                let u = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                *o = rad_bf16_to_f32(u);
            }
        }
        RAD_F16 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                let u = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                *o = rad_f16_to_f32(u);
            }
        }
        RAD_F8E4M3 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                *o = rad_fp8e4m3_to_f32(src[i]);
            }
        }
        RAD_F8E5M2 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                *o = rad_fp8e5m2_to_f32(src[i]);
            }
        }
        RAD_I8 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                *o = (src[i] as i8) as f32;
            }
        }
        RAD_U8 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                *o = src[i] as f32;
            }
        }
        RAD_I32 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                let b = &src[i * 4..i * 4 + 4];
                *o = i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32;
            }
        }
        RAD_I16 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                let b = &src[i * 2..i * 2 + 2];
                *o = i16::from_le_bytes([b[0], b[1]]) as f32;
            }
        }
        RAD_I64 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                let b = &src[i * 8..i * 8 + 8];
                *o = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32;
            }
        }
        RAD_U32 => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                let b = &src[i * 4..i * 4 + 4];
                *o = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32;
            }
        }
        RAD_BOOL => {
            for (i, o) in out.iter_mut().take(n).enumerate() {
                *o = if src[i] != 0 { 1.0 } else { 0.0 };
            }
        }
        _ => {}
    }
}

extern "C" {
    fn lrintf(x: f32) -> libc::c_long;
    fn llrintf(x: f32) -> libc::c_longlong;
}

#[inline]
fn lrintf_c(v: f32) -> i64 {
    // SAFETY: Pure mathematical rounding function in libm.
    unsafe { lrintf(v) as i64 }
}

#[inline]
fn llrintf_c(v: f32) -> i64 {
    // SAFETY: Pure mathematical rounding function in libm.
    unsafe { llrintf(v) as i64 }
}

pub fn narrow(src: &[f32], dtype: u32, n: usize, dst: &mut [u8]) {
    match dtype {
        RAD_F32 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        RAD_BF16 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let b = v.to_bits();
                let h = ((b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1)) >> 16) as u16;
                dst[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        RAD_F16 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let x = v.to_bits();
                let sign = (x >> 16) & 0x8000;
                let e = (((x >> 23) & 0xFF) as i32) - 127 + 15;
                let m = x & 0x7F_FFFF;
                let h = if e >= 0x1F {
                    (sign | 0x7C00) as u16
                } else if e <= 0 {
                    sign as u16
                } else {
                    (sign | ((e as u32) << 10) | (m >> 13)) as u16
                };
                dst[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        RAD_F8E4M3 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let mut a = if v < 0.0 { -v } else { v };
                let sb = v.to_bits();
                let sign = ((sb >> 24) & 0x80) as u8;
                if !(a > 0.0) {
                    dst[i] = sign;
                    continue;
                }
                if a > 448.0 {
                    a = 448.0;
                }
                if a >= f32::from_bits(0x3C80_0000) {
                    // 0x1p-6f == 2^-6 == 0.015625
                    let u = a.to_bits();
                    let mut e = ((u >> 23) & 0xFF) as i32 - 127;
                    let mut mm = (u & 0x7F_FFFF) >> 20;
                    let rem = u & 0xF_FFFF;
                    let half = 1u32 << 19;
                    if rem > half || (rem == half && (mm & 1) != 0) {
                        mm += 1;
                        if mm == 8 {
                            mm = 0;
                            e += 1;
                        }
                    }
                    if e > 8 {
                        e = 8;
                        mm = 7;
                    }
                    dst[i] = sign | (((e + 7) as u32) << 3) as u8 | (mm as u8);
                } else {
                    let scaled = a * 512.0;
                    let mut m = (scaled + 0.5) as u32;
                    if (m as f32) - scaled == 0.5 && (m & 1) != 0 {
                        m -= 1;
                    }
                    dst[i] = if m > 7 {
                        sign | (1u8 << 3)
                    } else {
                        sign | (m as u8)
                    };
                }
            }
        }
        RAD_F8E5M2 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let x = v.to_bits();
                let sign = (x >> 24) & 0x80;
                let e = (((x >> 23) & 0xFF) as i32) - 127 + 15;
                let m = x & 0x7F_FFFF;
                let h = if e >= 0x1F {
                    (sign | 0x7C) as u8
                } else if e <= 0 {
                    sign as u8
                } else {
                    (sign | ((e as u32) << 2) | (m >> 21)) as u8
                };
                dst[i] = h;
            }
        }
        RAD_I8 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let s = (v * 32.0).clamp(-127.0, 127.0);
                dst[i] = (lrintf_c(s) as i8) as u8;
            }
        }
        RAD_U8 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let s = v.clamp(0.0, 255.0);
                dst[i] = lrintf_c(s) as u8;
            }
        }
        RAD_I32 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let r = lrintf_c(v) as i32;
                dst[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
            }
        }
        RAD_I64 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let r = llrintf_c(v);
                dst[i * 8..i * 8 + 8].copy_from_slice(&r.to_le_bytes());
            }
        }
        RAD_I16 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let r = lrintf_c(v) as i16;
                dst[i * 2..i * 2 + 2].copy_from_slice(&r.to_le_bytes());
            }
        }
        RAD_U32 => {
            for (i, &v) in src.iter().take(n).enumerate() {
                let s = if v < 0.0 { 0.0 } else { v };
                let r = llrintf_c(s) as u32;
                dst[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
            }
        }
        RAD_BOOL => {
            for (i, &v) in src.iter().take(n).enumerate() {
                dst[i] = if v != 0.0 { 1 } else { 0 };
            }
        }
        _ => {
            let bytes = rad_dtype_bytes(dtype, n as i64).max(0) as usize;
            let fill_len = bytes.min(dst.len());
            dst[..fill_len].fill(0);
        }
    }
}

pub fn case_seed(base: u64, op: &[u8], band: i32, domain: i32, operand: i32) -> u64 {
    let mut h = base ^ 0xCBF2_9CE4_8422_2325;
    for &c in op {
        h ^= c as u64;
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h ^= (band as i64 as u64).wrapping_mul(0x9E37);
    h = h.wrapping_mul(0x100_0000_01B3);
    h ^= (domain as i64 as u64).wrapping_mul(0x85EB);
    h = h.wrapping_mul(0x100_0000_01B3);
    h ^= (operand as i64 as u64).wrapping_mul(0xC2B2);
    h = h.wrapping_mul(0x100_0000_01B3);
    if h == 0 { 1 } else { h }
}

fn fill_block(p: &mut [f32], seed: u64, sigma: f32) {
    let mut s = seed;
    let n = p.len();
    let mut i = 0usize;
    while i < n {
        let u1 = ((splitmix64(&mut s) >> 11) as f64 + 1.0) * (1.0 / 9007199254740992.0);
        let u2 = ((splitmix64(&mut s) >> 11) as f64) * (1.0 / 9007199254740992.0);
        let r = (-2.0 * u1.ln()).sqrt();
        let t = 6.283_185_307_179_586 * u2;
        p[i] = ((sigma as f64) * r * t.cos()) as f32;
        if i + 1 < n {
            p[i + 1] = ((sigma as f64) * r * t.sin()) as f32;
        }
        i += 2;
    }
}

#[inline]
fn block_seed(seed: u64, b: i64) -> u64 {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul((b + 1) as u64);
    splitmix64(&mut s)
}

pub fn fill_normal_block(p: &mut [f32], seed: u64, block: i64, sigma: f32) {
    fill_block(p, block_seed(seed, block), sigma);
}

pub fn fill_normal(p: &mut [f32], seed: u64, sigma: f32) {
    let n = p.len() as i64;
    if n <= 0 {
        return;
    }
    let nb = (n + RAD_FILL_BLOCK - 1) / RAD_FILL_BLOCK;
    let ptr_addr = p.as_mut_ptr() as usize;
    for_blocks(nb, move |b| {
        let lo = b * RAD_FILL_BLOCK;
        let len = RAD_FILL_BLOCK.min(n - lo) as usize;
        // SAFETY: Disjoint slice `[lo, lo + len)` per block `b`.
        let slice = unsafe {
            std::slice::from_raw_parts_mut((ptr_addr as *mut f32).add(lo as usize), len)
        };
        fill_block(slice, block_seed(seed, b), sigma);
    });
}

// ---- C ABI exports ----

#[no_mangle]
pub extern "C" fn rad_rust_opd_desc_convert(
    d: *const RadOpdDesc,
    out: *mut RadRustOpdShape,
) -> i32 {
    if d.is_null() || out.is_null() {
        return RAD_E_SHAPE;
    }
    // SAFETY: Null checked above; caller provides valid pointers.
    let desc = unsafe { &*d };
    match convert_opd_desc(desc) {
        Ok(s) => {
            // SAFETY: `out` is valid for writes.
            unsafe { *out = RadRustOpdShape::from(&s) };
            RAD_OK
        }
        Err(rc) => rc,
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_operand_shapes(
    op: *const u8,
    op_len: usize,
    params: *const RadParam,
    n_params: i32,
    n_opd: i32,
    m: i64,
    on_shape: Option<extern "C" fn(*mut c_void, *const RadRustOpdShape)>,
    ctx: *mut c_void,
) -> i32 {
    let op_str = bytes_to_str(op, op_len);
    let ps = if params.is_null() || n_params <= 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `params` has `n_params` valid entries.
        unsafe { std::slice::from_raw_parts(params, n_params as usize) }
    };
    match operand_shapes(op_str, ps, n_opd, m) {
        Ok(shapes) => {
            if let Some(cb) = on_shape {
                for s in &shapes {
                    let cs = RadRustOpdShape::from(s);
                    cb(ctx, &cs);
                }
            }
            RAD_OK
        }
        Err(rc) => rc,
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_widen(src: *const c_void, dtype: u32, n: i64, out: *mut f32) {
    if n <= 0 || out.is_null() {
        return;
    }
    let len = n as usize;
    // SAFETY: Caller guarantees `out` holds `n` f32s.
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out, len) };
    let bytes = rad_dtype_bytes(dtype, n).max(0) as usize;
    if src.is_null() && bytes > 0 {
        out_slice.fill(0.0);
        return;
    }
    let src_slice = if bytes == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `src` holds at least `rad_dtype_bytes(dtype, n)` bytes.
        unsafe { std::slice::from_raw_parts(src as *const u8, bytes) }
    };
    widen(src_slice, dtype, len, out_slice);
}

#[no_mangle]
pub extern "C" fn rad_rust_narrow(src: *const f32, dtype: u32, n: i64, dst: *mut c_void) {
    if n <= 0 || src.is_null() || dst.is_null() {
        return;
    }
    let len = n as usize;
    let bytes = rad_dtype_bytes(dtype, n).max(0) as usize;
    // SAFETY: Caller guarantees `src` has `n` f32s and `dst` has `rad_dtype_bytes(dtype, n)` bytes.
    let src_slice = unsafe { std::slice::from_raw_parts(src, len) };
    // SAFETY: Caller guarantees `dst` has `bytes` writable bytes.
    let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
    narrow(src_slice, dtype, len, dst_slice);
}

#[no_mangle]
pub extern "C" fn rad_rust_case_seed(
    base: u64,
    op: *const u8,
    op_len: usize,
    band: i32,
    domain: i32,
    operand: i32,
) -> u64 {
    let op_bytes = if op.is_null() || op_len == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `op..op+op_len` is valid.
        unsafe { std::slice::from_raw_parts(op, op_len) }
    };
    case_seed(base, op_bytes, band, domain, operand)
}

#[no_mangle]
pub extern "C" fn rad_rust_fill_normal_block(
    p: *mut f32,
    n: i64,
    seed: u64,
    block: i64,
    sigma: f32,
) {
    if p.is_null() || n <= 0 {
        return;
    }
    // SAFETY: Caller guarantees `p` holds `n` writable f32s.
    let slice = unsafe { std::slice::from_raw_parts_mut(p, n as usize) };
    fill_normal_block(slice, seed, block, sigma);
}

#[no_mangle]
pub extern "C" fn rad_rust_fill_normal(p: *mut f32, n: i64, seed: u64, sigma: f32) {
    if p.is_null() || n <= 0 {
        return;
    }
    // SAFETY: Caller guarantees `p` holds `n` writable f32s.
    let slice = unsafe { std::slice::from_raw_parts_mut(p, n as usize) };
    fill_normal(slice, seed, sigma);
}

#[no_mangle]
pub extern "C" fn rad_rust_for_blocks(
    nb: i64,
    cb: Option<extern "C" fn(*mut c_void, i64)>,
    ctx: *mut c_void,
) {
    let Some(f) = cb else {
        return;
    };
    let ctx_addr = ctx as usize;
    for_blocks(nb, move |b| {
        f(ctx_addr as *mut c_void, b);
    });
}

#[allow(dead_code)]
fn _keep_c_char_imported(_: *const c_char) {}
