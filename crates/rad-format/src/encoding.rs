//! Weight encoding geometry, `codes_row` fast decoders, and runtime-dispatched AVX2 FWHT
//! (`core/format/encoding.{h,cpp}` and `abi/rad_encoding.h`).

use rad_core::isa::{active_level, CpuLevel};

use crate::dtype::{
    rad_dtype_bits, rad_dtype_bytes, rad_dtype_name, rad_fp8e4m3_to_f32, rad_load_f32, RAD_F16,
    RAD_F8E4M3, RAD_I4, RAD_I8, RAD_U1, RAD_U4, RAD_U8,
};

pub const RAD_ENC_MAX_PLANES: usize = 8;
pub const RAD_ENC_STR: usize = 24;

pub const RAD_PLANE_TILED: u32 = 0;
pub const RAD_PLANE_TABLE: u32 = 1;

/// Fixed-size C-compatible plane descriptor matching `RadEncPlane` in `abi/rad_encoding.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadEncPlane {
    pub role: [u8; RAD_ENC_STR],
    pub dtype: u32,
    pub kind: u32,
    pub block: [i64; 2],
    pub extent: [i64; 2],
}

impl Default for RadEncPlane {
    fn default() -> Self {
        Self {
            role: [0u8; RAD_ENC_STR],
            dtype: 0,
            kind: 0,
            block: [0; 2],
            extent: [0; 2],
        }
    }
}

impl RadEncPlane {
    pub fn role_str(&self) -> &str {
        cstr_fixed(&self.role)
    }
}

/// Fixed-size C-compatible encoding descriptor matching `RadEncoding` in `abi/rad_encoding.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadEncoding {
    pub scheme: [u8; RAD_ENC_STR],
    pub transform: [u8; RAD_ENC_STR],
    pub n_planes: i32,
    pub reserved: i32,
    pub plane: [RadEncPlane; RAD_ENC_MAX_PLANES],
}

impl Default for RadEncoding {
    fn default() -> Self {
        Self {
            scheme: [0u8; RAD_ENC_STR],
            transform: [0u8; RAD_ENC_STR],
            n_planes: 0,
            reserved: 0,
            plane: [RadEncPlane::default(); RAD_ENC_MAX_PLANES],
        }
    }
}

fn cstr_fixed(buf: &[u8; RAD_ENC_STR]) -> &str {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    std::str::from_utf8(&buf[..end]).unwrap_or("")
}

pub fn copy_enc_str(dst: &mut [u8; RAD_ENC_STR], src: &str) {
    dst.fill(0);
    let b = src.as_bytes();
    let n = b.len().min(RAD_ENC_STR - 1);
    dst[..n].copy_from_slice(&b[..n]);
}

impl RadEncoding {
    pub fn scheme_str(&self) -> &str {
        cstr_fixed(&self.scheme)
    }

    pub fn transform_str(&self) -> &str {
        cstr_fixed(&self.transform)
    }

    pub fn is_scheme(&self, s: &str) -> bool {
        self.scheme_str() == s
    }

    pub fn find(&self, role: &str) -> Option<usize> {
        let n = self.n_planes.clamp(0, RAD_ENC_MAX_PLANES as i32) as usize;
        (0..n).find(|&i| self.plane[i].role_str() == role)
    }

    pub fn find_level(&self, base: &str, level: i32) -> Option<usize> {
        if level == 0 {
            self.find(base)
        } else {
            let role = format!("{base}.{level}");
            self.find(&role)
        }
    }

    pub fn fwht_order(&self) -> i64 {
        let t = self.transform_str();
        let Some(rest) = t.strip_prefix("fwht") else {
            return 0;
        };
        let Ok(n) = rest.parse::<i64>() else {
            return -1;
        };
        if n < 2 || (n & (n - 1)) != 0 {
            -1
        } else {
            n
        }
    }

    pub fn givens_parts(&self) -> i64 {
        let Some(i) = self.find("t.part") else {
            return 1;
        };
        let p = &self.plane[i];
        if p.kind == RAD_PLANE_TABLE && p.extent[0] == 1 && p.extent[1] >= 1 {
            p.extent[1]
        } else {
            0
        }
    }

    /// Validates all encoding invariants matching `rad_enc_valid` in `abi/rad_encoding.h`.
    pub fn is_valid(&self) -> bool {
        if self.n_planes < 1
            || self.n_planes > RAD_ENC_MAX_PLANES as i32
            || self.scheme[0] == 0
            || self.scheme[RAD_ENC_STR - 1] != 0
            || self.transform[RAD_ENC_STR - 1] != 0
        {
            return false;
        }
        let n = self.n_planes as usize;
        for i in 0..n {
            let p = &self.plane[i];
            if p.role[0] == 0 || p.role[RAD_ENC_STR - 1] != 0 || rad_dtype_bits(p.dtype) == 0 {
                return false;
            }
            match p.kind {
                RAD_PLANE_TILED => {
                    if p.block[0] < 0 || p.block[1] < 0 {
                        return false;
                    }
                }
                RAD_PLANE_TABLE => {
                    if p.extent[0] < 1 || p.extent[1] < 1 {
                        return false;
                    }
                }
                _ => return false,
            }
            if self.find(p.role_str()) != Some(i) {
                return false;
            }
        }
        if self.plane[0].role_str() != "codes"
            || self.plane[0].kind != RAD_PLANE_TILED
            || self.plane[0].block[0] != 1
        {
            return false;
        }
        if self.is_scheme("plain") {
            return n == 1 && self.transform[0] == 0 && self.plane[0].block[1] == 1;
        }
        if !self.is_scheme("affine") {
            return self.plane[0].block[1] >= 1;
        }
        if n == 1 && self.transform[0] == 0 {
            return false;
        }
        let v = self.plane[0].block[1];
        if v < 1 {
            return false;
        }
        let g = self.find("grid");
        if let Some(gi) = g {
            if self.plane[gi].kind != RAD_PLANE_TABLE || self.plane[gi].extent[1] != v {
                return false;
            }
        } else if v != 1 {
            return false;
        }
        if let Some(ti) = self.find("table") {
            if g.is_some() || self.plane[ti].kind != RAD_PLANE_TABLE {
                return false;
            }
        }
        for i in 1..n {
            let p = &self.plane[i];
            let r = p.role_str();
            let tiled = role_in_chain(r, "scale")
                || role_in_chain(r, "min")
                || r == "zero"
                || r == "signs";
            let table = r == "grid" || r == "table" || r.starts_with("t.");
            if !tiled && !table {
                return false;
            }
            if tiled && p.kind != RAD_PLANE_TILED {
                return false;
            }
            if table && p.kind != RAD_PLANE_TABLE {
                return false;
            }
        }
        for i in 1..n {
            let r = self.plane[i].role_str();
            let base = if role_in_chain(r, "scale") {
                Some("scale")
            } else if role_in_chain(r, "min") {
                Some("min")
            } else {
                None
            };
            if let (Some(b), Some(dot)) = (base, r.find('.')) {
                if let Ok(lv) = r[dot + 1..].parse::<i32>() {
                    if self.find_level(b, lv - 1).is_none() {
                        return false;
                    }
                }
            }
        }
        if let Some(si) = self.find("signs") {
            let sp = &self.plane[si];
            if sp.dtype != RAD_U1 || sp.block[0] != 1 || sp.block[1] != 1 {
                return false;
            }
        }

        let t = self.transform_str();
        if t.is_empty() {
            return true;
        }
        if t.starts_with("fwht") {
            return self.fwht_order() > 0;
        }
        if t == "perm" {
            return self.find("t.perm").is_some_and(|i| i > 0);
        }
        if t == "givens" {
            let (Some(ip), Some(ia)) = (self.find("t.pairs"), self.find("t.angle")) else {
                return false;
            };
            if ip == 0 || ia == 0 {
                return false;
            }
            let np = self.givens_parts();
            if np < 1 {
                return false;
            }
            let pp = &self.plane[ip];
            let pa = &self.plane[ia];
            if pp.kind != RAD_PLANE_TABLE || pa.kind != RAD_PLANE_TABLE {
                return false;
            }
            if pp.extent[0] % np != 0 || pa.extent[0] != pp.extent[0] {
                return false;
            }
            if pa.extent[1] * 2 != pp.extent[1] {
                return false;
            }
            if let Some(is) = self.find("t.scale") {
                let ps = &self.plane[is];
                if is == 0 || ps.kind != RAD_PLANE_TABLE || ps.extent[0] != np || ps.extent[1] != pp.extent[1] {
                    return false;
                }
            }
            if let Some(id) = self.find("t.dense") {
                let pd = &self.plane[id];
                if id == 0
                    || pd.kind != RAD_PLANE_TABLE
                    || pd.dtype != RAD_F16
                    || pp.extent[1] % 128 != 0
                    || pd.extent[0] != np * (pp.extent[1] / 128)
                    || pd.extent[1] != 128 * 128
                {
                    return false;
                }
            }
            return true;
        }
        false
    }
}

/// Checks if `role` belongs to chain `base` (`"scale"`, `"scale.1"`, ...).
pub fn role_in_chain(role: &str, base: &str) -> bool {
    if !role.starts_with(base) {
        return false;
    }
    let rest = &role[base.len()..];
    if rest.is_empty() {
        return true;
    }
    let Some(num) = rest.strip_prefix('.') else {
        return false;
    };
    num.parse::<i32>().is_ok_and(|lv| lv > 0)
}

/// Computes `(rows, cols)` view of a logical shape matching `rad_enc_view`.
pub fn rad_enc_view(shape: &[i64]) -> (i64, i64) {
    if shape.is_empty() {
        return (1, 1);
    }
    let mut r = 1i64;
    for &d in &shape[..shape.len() - 1] {
        r = r.saturating_mul(d);
    }
    (r, shape[shape.len() - 1])
}

/// Computes a plane's `(prows, pcols)` extents over a `[rows, cols]` weight.
pub fn rad_enc_plane_dims(p: &RadEncPlane, rows: i64, cols: i64) -> (i64, i64) {
    if p.kind == RAD_PLANE_TABLE {
        return (p.extent[0], p.extent[1]);
    }
    let pr = if p.block[0] > 0 {
        (rows + p.block[0] - 1) / p.block[0]
    } else {
        1
    };
    let pc = if p.block[1] > 0 {
        (cols + p.block[1] - 1) / p.block[1]
    } else {
        1
    };
    (pr, pc)
}

/// Byte size of one plane over `[rows, cols]`.
pub fn rad_enc_plane_bytes(p: &RadEncPlane, rows: i64, cols: i64) -> i64 {
    let (pr, pc) = rad_enc_plane_dims(p, rows, cols);
    pr * rad_dtype_bytes(p.dtype, pc)
}

/// Canonical string spelling of an encoding matching `rad_enc_format`.
pub fn enc_name(e: &RadEncoding) -> String {
    if e.n_planes < 1 {
        return "(none)".to_string();
    }
    let mut out = if e.is_scheme("plain") && e.n_planes == 1 {
        rad_dtype_name(e.plane[0].dtype).to_string()
    } else {
        let mut s = format!("{}:", e.scheme_str());
        let n = (e.n_planes as usize).min(RAD_ENC_MAX_PLANES);
        for i in 0..n {
            if i > 0 {
                s.push(',');
            }
            let p = &e.plane[i];
            let shp = if p.kind == RAD_PLANE_TABLE {
                format!("{{{}x{}}}", p.extent[0], p.extent[1])
            } else {
                let r = if p.block[0] > 0 {
                    p.block[0].to_string()
                } else {
                    "*".to_string()
                };
                let c = if p.block[1] > 0 {
                    p.block[1].to_string()
                } else {
                    "*".to_string()
                };
                format!("[{r}x{c}]")
            };
            s.push_str(&format!("{}={}{}", p.role_str(), rad_dtype_name(p.dtype), shp));
        }
        s
    };
    if !e.transform_str().is_empty() {
        out.push('/');
        out.push_str(e.transform_str());
    }
    out
}

/// Fast row decoder for code planes (`I4`, `U4`, `I8`, `U8`, `F8E4M3`, and generic fallback).
pub fn codes_row(row: &[u8], dtype: u32, n: usize, out: &mut [f32]) {
    let out = &mut out[..n];
    match dtype {
        RAD_I4 => {
            let pairs = n / 2;
            for i in 0..pairs {
                let b = row[i];
                let c0 = (b & 0x0f) as i32;
                let c1 = (b >> 4) as i32;
                out[i * 2] = ((c0 ^ 8) - 8) as f32;
                out[i * 2 + 1] = ((c1 ^ 8) - 8) as f32;
            }
            if n & 1 != 0 {
                let c = (row[pairs] & 0x0f) as i32;
                out[n - 1] = ((c ^ 8) - 8) as f32;
            }
        }
        RAD_U4 => {
            let pairs = n / 2;
            for i in 0..pairs {
                let b = row[i];
                out[i * 2] = (b & 0x0f) as f32;
                out[i * 2 + 1] = (b >> 4) as f32;
            }
            if n & 1 != 0 {
                out[n - 1] = (row[pairs] & 0x0f) as f32;
            }
        }
        RAD_I8 => {
            for (dst, &src) in out.iter_mut().zip(&row[..n]) {
                *dst = (src as i8) as f32;
            }
        }
        RAD_U8 => {
            for (dst, &src) in out.iter_mut().zip(&row[..n]) {
                *dst = src as f32;
            }
        }
        RAD_F8E4M3 => {
            for (dst, &src) in out.iter_mut().zip(&row[..n]) {
                *dst = rad_fp8e4m3_to_f32(src);
            }
        }
        _ => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = rad_load_f32(row, dtype, i);
            }
        }
    }
}

/// Scalar unnormalised Sylvester Walsh-Hadamard transform of `v` (`v.len()` power of two).
pub fn fwht_inplace_scalar(v: &mut [f32]) {
    let n = v.len();
    if n <= 1 || (n & (n - 1)) != 0 {
        return;
    }
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn fwht_inplace_avx2(v: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = v.len();
    let ptr = v.as_mut_ptr();

    // Stages h = 1, 2, 4 within 8-float __m256 registers: 1 load + 1 store for 3 stages.
    let mut i = 0usize;
    while i < n {
        let mut x = _mm256_loadu_ps(ptr.add(i));

        // h = 1: swap adjacent elements within pairs (0<->1, 2<->3, 4<->5, 6<->7)
        let sw1 = _mm256_permute_ps::<0xB1>(x);
        let sum1 = _mm256_add_ps(x, sw1);
        let diff1 = _mm256_sub_ps(sw1, x);
        x = _mm256_blend_ps::<0xAA>(sum1, diff1);

        // h = 2: swap pairs of 2 (0,1 <-> 2,3; 4,5 <-> 6,7)
        let sw2 = _mm256_permute_ps::<0x4E>(x);
        let sum2 = _mm256_add_ps(x, sw2);
        let diff2 = _mm256_sub_ps(sw2, x);
        x = _mm256_blend_ps::<0xCC>(sum2, diff2);

        // h = 4: swap 128-bit halves (0..4 <-> 4..8)
        let sw4 = _mm256_permute2f128_ps::<0x01>(x, x);
        let sum4 = _mm256_add_ps(x, sw4);
        let diff4 = _mm256_sub_ps(sw4, x);
        x = _mm256_blend_ps::<0xF0>(sum4, diff4);

        _mm256_storeu_ps(ptr.add(i), x);
        i += 8;
    }

    // Stages h >= 8: 8-float vector butterflies across blocks.
    let mut h = 8usize;
    while h < n {
        let step = h << 1;
        let mut blk = 0usize;
        while blk < n {
            let mut j = blk;
            let end = blk + h;
            while j < end {
                let a = _mm256_loadu_ps(ptr.add(j));
                let b = _mm256_loadu_ps(ptr.add(j + h));
                _mm256_storeu_ps(ptr.add(j), _mm256_add_ps(a, b));
                _mm256_storeu_ps(ptr.add(j + h), _mm256_sub_ps(a, b));
                j += 8;
            }
            blk += step;
        }
        h = step;
    }
}

/// Unnormalised Walsh-Hadamard transform in place (`v.len()` power of two), dispatching to AVX2
/// when `rad_core::isa::active_level() >= CpuLevel::Avx2` and `v.len() >= 8`.
pub fn fwht_inplace(v: &mut [f32]) {
    let n = v.len();
    if n <= 1 || (n & (n - 1)) != 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 8 && active_level() >= CpuLevel::Avx2 {
            // SAFETY: active_level() >= Avx2 guarantees AVX2+FMA support and `n >= 8` is power of 2.
            unsafe {
                fwht_inplace_avx2(v);
            }
            return;
        }
    }
    fwht_inplace_scalar(v);
}

/// C ABI wrapper for [`codes_row`].
///
/// # Safety
/// `row` must point to at least `row_bytes` readable bytes, and `out` must point to `n` writable `f32`s.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_codes_row(
    row: *const u8,
    row_bytes: usize,
    dtype: u32,
    n: usize,
    out: *mut f32,
) {
    if row.is_null() || out.is_null() || n == 0 || row_bytes == 0 {
        return;
    }
    let r = std::slice::from_raw_parts(row, row_bytes);
    let o = std::slice::from_raw_parts_mut(out, n);
    codes_row(r, dtype, n, o);
}

/// C ABI wrapper for [`fwht_inplace`].
///
/// # Safety
/// `v` must be null or point to `n` writable `f32` elements (`n` power of two).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_fwht_inplace_f32(v: *mut f32, n: i64) {
    if v.is_null() || n <= 1 || (n & (n - 1)) != 0 {
        return;
    }
    let slice = std::slice::from_raw_parts_mut(v, n as usize);
    fwht_inplace(slice);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rad_core::isa::{detect_level, force_level};

    #[test]
    fn fwht_scalar_and_avx2_parity() {
        let top = detect_level();
        for &len in &[32usize, 64, 128, 256] {
            let mut input = vec![0.0f32; len];
            for (i, x) in input.iter_mut().enumerate() {
                *x = ((i as f32) * 0.37 - 11.25).sin() * 3.5;
            }

            let mut scalar_buf = input.clone();
            fwht_inplace_scalar(&mut scalar_buf);

            // Force scalar via ISA dispatch and verify match.
            force_level(CpuLevel::Scalar as i32);
            let mut forced_scalar = input.clone();
            fwht_inplace(&mut forced_scalar);
            assert_eq!(forced_scalar, scalar_buf);

            // Verify AVX2 path if supported on host.
            force_level(top as i32);
            if active_level() >= CpuLevel::Avx2 {
                let mut avx2_buf = input.clone();
                unsafe {
                    rad_rust_fwht_inplace_f32(avx2_buf.as_mut_ptr(), len as i64);
                }
                for i in 0..len {
                    assert_eq!(
                        avx2_buf[i].to_bits(),
                        scalar_buf[i].to_bits(),
                        "mismatch at len={len} idx={i}: {} vs {}",
                        avx2_buf[i],
                        scalar_buf[i]
                    );
                }
            }

            // H_n * H_n = n * I property.
            let mut roundtrip = scalar_buf.clone();
            fwht_inplace(&mut roundtrip);
            for i in 0..len {
                let expected = input[i] * (len as f32);
                assert!(
                    (roundtrip[i] - expected).abs() < 1e-3,
                    "involution failed at len={len} idx={i}"
                );
            }
        }
        force_level(top as i32);
    }

    #[test]
    fn codes_row_decodes_fast_dtypes() {
        let mut out = [0.0f32; 4];
        // I4: nibbles [0x0, 0xf, 0x8, 0x7] -> [0, -1, -8, 7]
        codes_row(&[0xf0, 0x78], RAD_I4, 4, &mut out);
        assert_eq!(out, [0.0, -1.0, -8.0, 7.0]);

        // U4: nibbles [0x1, 0xa, 0x0, 0xf] -> [1, 10, 0, 15]
        codes_row(&[0xa1, 0xf0], RAD_U4, 4, &mut out);
        assert_eq!(out, [1.0, 10.0, 0.0, 15.0]);

        // I8 / U8
        codes_row(&[0xff, 0x80, 0x00, 0x7f], RAD_I8, 4, &mut out);
        assert_eq!(out, [-1.0, -128.0, 0.0, 127.0]);
        codes_row(&[0xff, 0x80, 0x00, 0x7f], RAD_U8, 4, &mut out);
        assert_eq!(out, [255.0, 128.0, 0.0, 127.0]);

        // FP8 E4M3: 0x38 = 1.0, 0xb8 = -1.0, 0x40 = 2.0, 0x00 = 0.0
        codes_row(&[0x38, 0xb8, 0x40, 0x00], RAD_F8E4M3, 4, &mut out);
        assert_eq!(out, [1.0, -1.0, 2.0, 0.0]);
    }
}
