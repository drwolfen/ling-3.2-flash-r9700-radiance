//! Shared C ABI structs, constants, and dtype/conversion helpers for `rad-tools`.

use std::ffi::{c_char, c_int, c_longlong, c_void, CStr};
use std::sync::OnceLock;

use rad_format::{
    rad_dtype_bits, rad_f16_to_f32, rad_load_f32, RAD_BF16, RAD_BOOL, RAD_F16, RAD_F32,
    RAD_F8E4M3, RAD_F8E5M2, RAD_I16, RAD_I32, RAD_I4R, RAD_I64, RAD_I6R, RAD_I8, RAD_MAX_RANK,
    RAD_P_F64, RAD_P_INT, RAD_P_STR, RAD_U16, RAD_U32, RAD_U8,
};

pub const RAD_OPD_IN: i32 = 0;
pub const RAD_OPD_OUT: i32 = 1;
pub const RAD_OPD_INOUT: i32 = 2;
pub const RAD_OPD_WEIGHT: i32 = 3;
pub const RAD_OPD_WTAB: i32 = 4;

pub const RAD_FILL_NORMAL: u32 = 0;
pub const RAD_FILL_SIGMOID: u32 = 1;
pub const RAD_FILL_GATE_CUMSUM: u32 = 2;
pub const RAD_FILL_TRI_LOWER: u32 = 3;
pub const RAD_FILL_INDEX: u32 = 4;
pub const RAD_FILL_UNIT_ROW: u32 = 5;
pub const RAD_FILL_SAMPLE_PARAMS: u32 = 6;

pub const RAD_OPD_F_ABSENT: u32 = 1 << 0;
pub const RAD_OPD_F_IDX_UNIQUE: u32 = 1 << 1;
pub const RAD_OPD_F_IDX_CU: u32 = 1 << 2;
pub const RAD_OPD_F_IDX_PREFIX: u32 = 1 << 3;
pub const RAD_OPD_F_IDX_HISTORY: u32 = 1 << 4;

pub const RAD_SP_GREEDY: i32 = 1 << 0;
pub const RAD_SP_PENALTY: i32 = 1 << 1;
pub const RAD_SP_MASK: i32 = 1 << 2;
pub const RAD_SP_XTC: i32 = 1 << 3;
pub const RAD_SP_DRY: i32 = 1 << 4;
pub const RAD_SP_LOGPROBS: i32 = 1 << 5;

pub const RAD_C_EQ: c_int = 0;
pub const RAD_C_LE: c_int = 1;
pub const RAD_C_GE: c_int = 2;
pub const RAD_C_DIV: c_int = 3;
pub const RAD_C_IN: c_int = 4;

pub const RAD_DEVICE_FACT_PREFIX: &str = "device.";

pub const RAD_TOK_BPE: u32 = 1;
pub const RAD_TOK_UNIGRAM: u32 = 2;
pub const RAD_TOK_WORDPIECE: u32 = 3;
pub const RAD_TOK_RWKV: u32 = 4;

pub const RAD_TT_NORMAL: u8 = 1;
pub const RAD_TT_UNKNOWN: u8 = 2;
pub const RAD_TT_CONTROL: u8 = 3;
pub const RAD_TT_USER_DEFINED: u8 = 4;
pub const RAD_TT_BYTE: u8 = 6;

pub const RAD_NORM_NFC: u32 = 1;
pub const RAD_NORM_NFKC: u32 = 2;
pub const RAD_NORM_NFD: u32 = 3;
pub const RAD_NORM_NFKD: u32 = 4;
pub const RAD_NORM_LOWERCASE: u32 = 5;
pub const RAD_NORM_STRIP: u32 = 6;
pub const RAD_NORM_REPLACE: u32 = 7;
pub const RAD_NORM_PREPEND: u32 = 8;
pub const RAD_NORM_PRECOMPILED: u32 = 9;
pub const RAD_PRE_BYTELEVEL: u32 = 32;
pub const RAD_PRE_SPLIT: u32 = 33;
pub const RAD_PRE_METASPACE: u32 = 34;
pub const RAD_PRE_WHITESPACE: u32 = 35;
pub const RAD_PRE_PUNCTUATION: u32 = 36;
pub const RAD_PRE_DIGITS: u32 = 37;
pub const RAD_PRE_BYTE_FALLBACK: u32 = 38;
pub const RAD_PRE_END_OF_WORD: u32 = 39;
pub const RAD_PRE_ADDED_NORMALIZED: u32 = 40;
pub const RAD_PRE_DIGIT_GROUPS3: u32 = 41;
pub const RAD_DEC_BYTELEVEL: u32 = 64;
pub const RAD_DEC_METASPACE: u32 = 65;
pub const RAD_DEC_REPLACE: u32 = 66;
pub const RAD_DEC_STRIP: u32 = 67;
pub const RAD_DEC_FUSE: u32 = 68;
pub const RAD_DEC_BYTE_FALLBACK: u32 = 69;

pub type BytesCb = Option<extern "C" fn(*mut c_void, *const u8, usize)>;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadParam {
    pub key: *const c_char,
    pub kind: c_int,
    pub ival: c_longlong,
    pub ihi: c_longlong,
    pub sval: *const c_char,
    pub dval: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadConstraint {
    pub key: *const c_char,
    pub op: c_int,
    pub ival: c_longlong,
    pub sval: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RadOpdDesc {
    pub dtype: u32,
    pub rank: u32,
    pub shape: [i64; RAD_MAX_RANK],
    pub fill: u32,
    pub fill_chunk: i64,
    pub idx_max: i64,
    pub idx_const: i64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RadSampleParams {
    pub seed: u64,
    pub pos: u64,
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub rep_penalty: f32,
    pub freq_penalty: f32,
    pub pres_penalty: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub top_k: i32,
    pub penalty_last_n: i32,
    pub dry_allowed_length: i32,
    pub dry_penalty_last_n: i32,
    pub hist_off: i32,
    pub hist_len: i32,
    pub mask_row: i32,
    pub flags: i32,
    pub dry_rep_limit: i32,
}

const _: () = assert!(std::mem::size_of::<RadSampleParams>() == 96);

#[inline]
pub fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn cstr_to_str<'a>(p: *const c_char) -> &'a str {
    if p.is_null() {
        return "";
    }
    // SAFETY: Caller guarantees `p` is a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
}

#[inline]
pub fn opt_cstr_to_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `p` is a valid NUL-terminated C string.
    Some(unsafe { CStr::from_ptr(p) }.to_str().unwrap_or(""))
}

#[inline]
pub fn bytes_to_str<'a>(ptr: *const u8, len: usize) -> &'a str {
    if ptr.is_null() || len == 0 {
        return "";
    }
    // SAFETY: Caller guarantees `ptr..ptr+len` is valid for reads.
    let s = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(s).unwrap_or("")
}

#[inline]
pub fn emit_bytes(cb: BytesCb, ctx: *mut c_void, data: &[u8]) {
    if let Some(f) = cb {
        f(ctx, data.as_ptr(), data.len());
    }
}

pub fn write_err(buf: *mut u8, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let b = msg.as_bytes();
    let n = b.len().min(cap - 1);
    // SAFETY: Caller guarantees `buf` has at least `cap` writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), buf, n);
        *buf.add(n) = 0;
    }
}

pub fn write_cstr_buf(buf: *mut c_char, cap: usize, msg: &str) -> usize {
    if buf.is_null() || cap == 0 {
        return 0;
    }
    let b = msg.as_bytes();
    let n = b.len().min(cap - 1);
    // SAFETY: Caller guarantees `buf` has at least `cap` writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr() as *const c_char, buf, n);
        *buf.add(n) = 0;
    }
    n
}

pub fn params_get_i(params: &[RadParam], key: &str) -> Option<i64> {
    for p in params {
        if p.kind == RAD_P_INT as c_int && cstr_to_str(p.key) == key {
            return Some(p.ival as i64);
        }
    }
    None
}

pub fn params_get_s<'a>(params: &'a [RadParam], key: &str) -> Option<&'a str> {
    for p in params {
        if p.kind == RAD_P_STR as c_int && cstr_to_str(p.key) == key {
            return opt_cstr_to_str(p.sval);
        }
    }
    None
}

pub fn split_ws(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c| c == ' ' || c == '\t' || c == ',')
        .filter(|tok| !tok.is_empty())
}

pub fn constraint_holds(c: &RadConstraint, params: &[RadParam]) -> bool {
    let key = cstr_to_str(c.key);
    if c.op == RAD_C_IN {
        let sval = cstr_to_str(c.sval);
        if let Some(v) = params_get_s(params, key) {
            return split_ws(sval).any(|tok| tok == v);
        }
        let Some(iv) = params_get_i(params, key) else {
            return false;
        };
        let s = iv.to_string();
        return split_ws(sval).any(|tok| tok == s);
    }
    let Some(v) = params_get_i(params, key) else {
        return false;
    };
    match c.op {
        RAD_C_EQ => v == c.ival as i64,
        RAD_C_LE => v <= c.ival as i64,
        RAD_C_GE => v >= c.ival as i64,
        RAD_C_DIV => c.ival != 0 && (v % (c.ival as i64)) == 0,
        _ => false,
    }
}

pub fn hw_threads() -> usize {
    static HW: OnceLock<usize> = OnceLock::new();
    *HW.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    })
}

pub fn for_blocks<F: Fn(i64) + Sync>(nb: i64, f: F) {
    if nb <= 0 {
        return;
    }
    let nt = (nb as usize).min(hw_threads()).max(1);
    if nt <= 1 {
        for b in 0..nb {
            f(b);
        }
        return;
    }
    std::thread::scope(|s| {
        let f_ref = &f;
        for t in 0..nt {
            s.spawn(move || {
                let mut b = t as i64;
                while b < nb {
                    f_ref(b);
                    b += nt as i64;
                }
            });
        }
    });
}

#[inline]
pub fn rad_store_bits(base: &mut [u8], bits: usize, i: usize, mut code: u32) {
    let o = i * bits;
    let mut byte = o >> 3;
    let mut sh = o & 7;
    let mut left = bits;
    code &= (1u32 << bits) - 1;
    while left > 0 {
        let take = (8 - sh).min(left);
        let m = (((1u32 << take) - 1) << sh) as u8;
        base[byte] = (base[byte] & !m) | (((code << sh) as u8) & m);
        code >>= take;
        left -= take;
        sh = 0;
        byte += 1;
    }
}

#[inline]
pub fn rad_round_even_sat(v: f32, lo: f64, hi: f64) -> f64 {
    if v.is_nan() {
        return 0.0;
    }
    let d = v as f64;
    let r = if d >= 8_388_608.0 || d <= -8_388_608.0 {
        d
    } else {
        let t = d as i64;
        let f = d - (t as f64);
        let mut n = t;
        if f > 0.5 || (f == 0.5 && (t & 1) != 0) {
            n += 1;
        } else if f < -0.5 || (f == -0.5 && (t & 1) != 0) {
            n -= 1;
        }
        n as f64
    };
    r.clamp(lo, hi)
}

#[inline]
pub fn rad_f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

#[inline]
pub fn rad_f32_to_f16(f: f32) -> u16 {
    let u = f.to_bits();
    let s = (u >> 16) & 0x8000;
    let a = u & 0x7fff_ffff;
    if a >= 0x7f80_0000 {
        let nan_bits = if a > 0x7f80_0000 {
            ((a >> 13) & 0x3ff) | 0x200
        } else {
            0
        };
        return (s | 0x7c00 | nan_bits) as u16;
    }
    if a >= 0x4780_0000 {
        return (s | 0x7c00) as u16;
    }
    if a < 0x3300_0000 {
        return s as u16;
    }
    let e = ((a >> 23) as i32) - 127;
    let mut m = a & 0x7f_ffff;
    if e < -14 {
        let sh = (-14 - e + 13) as u32;
        m |= 0x80_0000;
        let lo = m & ((1u32 << sh) - 1);
        let mut q = m >> sh;
        let half = 1u32 << (sh - 1);
        if lo > half || (lo == half && (q & 1) != 0) {
            q += 1;
        }
        return (s | q) as u16;
    }
    let mut q = m >> 13;
    let lo = m & 0x1fff;
    if lo > 0x1000 || (lo == 0x1000 && (q & 1) != 0) {
        q += 1;
    }
    let mut he = (e + 15) as u32;
    if q == 0x400 {
        q = 0;
        he += 1;
    }
    if he >= 0x1f {
        return (s | 0x7c00) as u16;
    }
    (s | (he << 10) | q) as u16
}

#[inline]
pub fn rad_f32_to_fp8e4m3(f: f32) -> u8 {
    let u = f.to_bits();
    let s = ((u >> 24) & 0x80) as u8;
    let a = u & 0x7fff_ffff;
    if a > 0x7f80_0000 {
        return s | 0x7f;
    }
    if a >= 0x43e0_0000 {
        return s | 0x7e;
    }
    let e = ((a >> 23) as i32) - 127;
    let mut m = a & 0x7f_ffff;
    if e < -10 {
        return s;
    }
    if e < -6 {
        let sh = (-6 - e + 20) as u32;
        m |= 0x80_0000;
        let lo = m & ((1u32 << sh) - 1);
        let mut q = m >> sh;
        let half = 1u32 << (sh - 1);
        if lo > half || (lo == half && (q & 1) != 0) {
            q += 1;
        }
        return s | (q as u8);
    }
    let mut q = m >> 20;
    let lo = m & 0xf_ffff;
    if lo > 0x8_0000 || (lo == 0x8_0000 && (q & 1) != 0) {
        q += 1;
    }
    let mut ee = e + 7;
    if q == 0x8 {
        q = 0;
        ee += 1;
    }
    if ee > 15 || (ee == 15 && q >= 7) {
        return s | 0x7e;
    }
    s | (((ee as u32) << 3) as u8) | (q as u8)
}

#[inline]
pub fn rad_f32_to_fp8e5m2(f: f32) -> u8 {
    let h = rad_f32_to_f16(f);
    let lo = h & 0xff;
    let mut q = h >> 8;
    if (h & 0x7fff) > 0x7c00 {
        return (q | 0x02) as u8;
    }
    if lo == 0x80 && (h & 0x7c00) != 0x7c00 {
        let t = rad_f16_to_f32(h);
        let uf = f.to_bits() & 0x7fff_ffff;
        let ut = t.to_bits() & 0x7fff_ffff;
        if uf != ut {
            return if uf > ut { (q + 1) as u8 } else { q as u8 };
        }
    }
    if lo > 0x80 || (lo == 0x80 && (q & 1) != 0) {
        q += 1;
    }
    q as u8
}

#[inline]
pub fn rad_store_code(base: &mut [u8], dtype: u32, i: usize, code: i32) -> bool {
    let bits = rad_dtype_bits(dtype);
    if !(1..=16).contains(&bits) {
        return false;
    }
    if bits == 16 {
        let bytes = (code as u16).to_le_bytes();
        base[i * 2..i * 2 + 2].copy_from_slice(&bytes);
        return true;
    }
    if bits == 8 {
        base[i] = code as u8;
        return true;
    }
    rad_store_bits(base, bits as usize, i, code as u32);
    true
}

#[inline]
pub fn rad_store_f32(base: &mut [u8], dtype: u32, i: usize, v: f32) {
    match dtype {
        RAD_F32 => {
            let b = v.to_le_bytes();
            base[i * 4..i * 4 + 4].copy_from_slice(&b);
        }
        RAD_F16 => {
            let b = rad_f32_to_f16(v).to_le_bytes();
            base[i * 2..i * 2 + 2].copy_from_slice(&b);
        }
        RAD_BF16 => {
            let b = rad_f32_to_bf16(v).to_le_bytes();
            base[i * 2..i * 2 + 2].copy_from_slice(&b);
        }
        RAD_F8E4M3 => base[i] = rad_f32_to_fp8e4m3(v),
        RAD_F8E5M2 => base[i] = rad_f32_to_fp8e5m2(v),
        RAD_I8 => base[i] = (rad_round_even_sat(v, -128.0, 127.0) as i8) as u8,
        RAD_U8 | RAD_I4R | RAD_I6R => base[i] = rad_round_even_sat(v, 0.0, 255.0) as u8,
        RAD_U16 => {
            let b = (rad_round_even_sat(v, 0.0, 65535.0) as u16).to_le_bytes();
            base[i * 2..i * 2 + 2].copy_from_slice(&b);
        }
        RAD_I16 => {
            let b = (rad_round_even_sat(v, -32768.0, 32767.0) as i16).to_le_bytes();
            base[i * 2..i * 2 + 2].copy_from_slice(&b);
        }
        RAD_I32 => {
            let b = (rad_round_even_sat(v, -2_147_483_648.0, 2_147_483_647.0) as i32).to_le_bytes();
            base[i * 4..i * 4 + 4].copy_from_slice(&b);
        }
        RAD_U32 => {
            let b = (rad_round_even_sat(v, 0.0, 4_294_967_295.0) as u32).to_le_bytes();
            base[i * 4..i * 4 + 4].copy_from_slice(&b);
        }
        RAD_I64 => {
            let r = rad_round_even_sat(v, -9_223_372_036_854_775_808.0, 9_223_372_036_854_775_808.0);
            let val = if r >= 9_223_372_036_854_775_808.0 {
                i64::MAX
            } else {
                r as i64
            };
            base[i * 8..i * 8 + 8].copy_from_slice(&val.to_le_bytes());
        }
        RAD_BOOL => base[i] = if v != 0.0 { 1 } else { 0 },
        _ => {}
    }
}

#[inline]
pub fn load_f32_at(base: *const c_void, dtype: u32, idx: i64) -> f32 {
    if base.is_null() || idx < 0 {
        return 0.0;
    }
    let i = idx as usize;
    let bits = rad_dtype_bits(dtype);
    if bits <= 0 {
        return 0.0;
    }
    let min_bytes = ((i + 1) * (bits as usize) + 7) / 8;
    // SAFETY: Caller guarantees `base` holds at least `idx + 1` elements of `dtype`.
    let slice = unsafe { std::slice::from_raw_parts(base as *const u8, min_bytes) };
    rad_load_f32(slice, dtype, i)
}

#[allow(dead_code)]
#[inline]
pub fn unused_rad_p_f64() -> u32 {
    RAD_P_F64 + RAD_P_INT + RAD_P_STR
}
