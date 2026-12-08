//! Runtime CPU ISA detection and dispatch table (`rad_rust_simd_*`).

use core::sync::atomic::{AtomicI32, Ordering};

use crate::exports::*;
use crate::scalar;

#[repr(i32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Level {
    Scalar = 0,
    Sse4 = 1,
    Avx = 2,
    Avx2 = 3,
    Avx512 = 4,
}

pub const NUM_LEVELS: usize = 5;

static DETECTED_LEVEL: AtomicI32 = AtomicI32::new(-1);
static LIVE_LEVEL: AtomicI32 = AtomicI32::new(-1);

fn compute_detect_level() -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if !std::is_x86_feature_detected!("popcnt") {
            return Level::Scalar as i32;
        }
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx2")
        {
            return Level::Avx512 as i32;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            return Level::Avx2 as i32;
        }
        if std::is_x86_feature_detected!("avx")
            && std::is_x86_feature_detected!("sse4.2")
            && std::is_x86_feature_detected!("sse4.1")
        {
            return Level::Avx as i32;
        }
        if std::is_x86_feature_detected!("sse4.2") && std::is_x86_feature_detected!("sse4.1") {
            return Level::Sse4 as i32;
        }
    }
    Level::Scalar as i32
}

#[inline]
pub fn detect_level() -> i32 {
    let cached = DETECTED_LEVEL.load(Ordering::Relaxed);
    if cached >= 0 {
        return cached;
    }
    let lvl = compute_detect_level();
    DETECTED_LEVEL.store(lvl, Ordering::Relaxed);
    lvl
}

#[inline]
pub fn level() -> i32 {
    let l = LIVE_LEVEL.load(Ordering::Relaxed);
    if l < 0 {
        detect_level()
    } else {
        l
    }
}

pub fn level_name(lvl: i32) -> &'static str {
    match lvl {
        0 => "scalar",
        1 => "sse4",
        2 => "avx",
        3 => "avx2",
        4 => "avx512",
        _ => "?",
    }
}

pub fn force_level(mut lvl: i32) -> i32 {
    let top = detect_level();
    if lvl > top {
        lvl = top;
    }
    if lvl < 0 {
        lvl = 0;
    }
    LIVE_LEVEL.store(lvl, Ordering::Relaxed);
    lvl
}

#[derive(Copy, Clone)]
struct Table {
    max_i32: unsafe extern "C" fn(*const i32, usize) -> i32,
    count_eq_i32: unsafe extern "C" fn(*const i32, usize, i32) -> usize,
    find_eq_i64: unsafe extern "C" fn(*const i64, usize, i64) -> i64,
    first_non_ascii: unsafe extern "C" fn(*const u8, usize) -> usize,
    first_json_special: unsafe extern "C" fn(*const u8, usize) -> usize,
    bitstream_shr: unsafe extern "C" fn(*mut u32, *const u32, usize, u32),
    bitmap_marks: unsafe extern "C" fn(*mut u8, *const i32, usize, *const u32, usize),
    or3_u8: unsafe extern "C" fn(*mut u8, *const u8, *const u8, *const u8, usize),
    or_adjacent_u8: unsafe extern "C" fn(*mut u8, *const u8, usize),
    madd_i32_i64: unsafe extern "C" fn(*mut i64, *const i32, i32, usize),
    b64_encode_run: unsafe extern "C" fn(*const u8, usize, *mut u8) -> usize,
    b64_decode_run: unsafe extern "C" fn(*const u8, usize, *mut u8) -> usize,
    stripe_acc_u64x8: unsafe extern "C" fn(*mut u64, *const u8, usize),
    level_bits_f32: unsafe extern "C" fn(
        *const f32,
        usize,
        f32,
        f32,
        *mut u64,
        *mut u64,
        *mut u64,
        *mut u64,
    ),
}

macro_rules! make_table {
    ($sfx_max:ident, $sfx_cnt:ident, $sfx_find:ident, $sfx_na:ident, $sfx_js:ident,
     $sfx_shr:ident, $sfx_bm:ident, $sfx_or3:ident, $sfx_ora:ident, $sfx_madd:ident,
     $sfx_b64e:ident, $sfx_b64d:ident, $sfx_st:ident, $sfx_lb:ident) => {
        Table {
            max_i32: $sfx_max,
            count_eq_i32: $sfx_cnt,
            find_eq_i64: $sfx_find,
            first_non_ascii: $sfx_na,
            first_json_special: $sfx_js,
            bitstream_shr: $sfx_shr,
            bitmap_marks: $sfx_bm,
            or3_u8: $sfx_or3,
            or_adjacent_u8: $sfx_ora,
            madd_i32_i64: $sfx_madd,
            b64_encode_run: $sfx_b64e,
            b64_decode_run: $sfx_b64d,
            stripe_acc_u64x8: $sfx_st,
            level_bits_f32: $sfx_lb,
        }
    };
}

static K_TABLES: [Table; NUM_LEVELS] = [
    make_table!(
        rad_simd_max_i32_sc,
        rad_simd_count_eq_i32_sc,
        rad_simd_find_eq_i64_sc,
        rad_simd_first_non_ascii_sc,
        rad_simd_first_json_special_sc,
        rad_simd_bitstream_shr_sc,
        rad_simd_bitmap_marks_sc,
        rad_simd_or3_u8_sc,
        rad_simd_or_adjacent_u8_sc,
        rad_simd_madd_i32_i64_sc,
        rad_simd_b64_encode_run_sc,
        rad_simd_b64_decode_run_sc,
        rad_simd_stripe_acc_u64x8_sc,
        rad_simd_level_bits_f32_sc
    ),
    make_table!(
        rad_simd_max_i32_s4,
        rad_simd_count_eq_i32_s4,
        rad_simd_find_eq_i64_s4,
        rad_simd_first_non_ascii_s4,
        rad_simd_first_json_special_s4,
        rad_simd_bitstream_shr_s4,
        rad_simd_bitmap_marks_s4,
        rad_simd_or3_u8_s4,
        rad_simd_or_adjacent_u8_s4,
        rad_simd_madd_i32_i64_s4,
        rad_simd_b64_encode_run_s4,
        rad_simd_b64_decode_run_s4,
        rad_simd_stripe_acc_u64x8_s4,
        rad_simd_level_bits_f32_s4
    ),
    make_table!(
        rad_simd_max_i32_v1,
        rad_simd_count_eq_i32_v1,
        rad_simd_find_eq_i64_v1,
        rad_simd_first_non_ascii_v1,
        rad_simd_first_json_special_v1,
        rad_simd_bitstream_shr_v1,
        rad_simd_bitmap_marks_v1,
        rad_simd_or3_u8_v1,
        rad_simd_or_adjacent_u8_v1,
        rad_simd_madd_i32_i64_v1,
        rad_simd_b64_encode_run_v1,
        rad_simd_b64_decode_run_v1,
        rad_simd_stripe_acc_u64x8_v1,
        rad_simd_level_bits_f32_v1
    ),
    make_table!(
        rad_simd_max_i32_v2,
        rad_simd_count_eq_i32_v2,
        rad_simd_find_eq_i64_v2,
        rad_simd_first_non_ascii_v2,
        rad_simd_first_json_special_v2,
        rad_simd_bitstream_shr_v2,
        rad_simd_bitmap_marks_v2,
        rad_simd_or3_u8_v2,
        rad_simd_or_adjacent_u8_v2,
        rad_simd_madd_i32_i64_v2,
        rad_simd_b64_encode_run_v2,
        rad_simd_b64_decode_run_v2,
        rad_simd_stripe_acc_u64x8_v2,
        rad_simd_level_bits_f32_v2
    ),
    make_table!(
        rad_simd_max_i32_v3,
        rad_simd_count_eq_i32_v3,
        rad_simd_find_eq_i64_v3,
        rad_simd_first_non_ascii_v3,
        rad_simd_first_json_special_v3,
        rad_simd_bitstream_shr_v3,
        rad_simd_bitmap_marks_v3,
        rad_simd_or3_u8_v3,
        rad_simd_or_adjacent_u8_v3,
        rad_simd_madd_i32_i64_v3,
        rad_simd_b64_encode_run_v3,
        rad_simd_b64_decode_run_v3,
        rad_simd_stripe_acc_u64x8_v3,
        rad_simd_level_bits_f32_v3
    ),
];

#[inline]
fn live() -> &'static Table {
    let mut l = LIVE_LEVEL.load(Ordering::Relaxed);
    if l < 0 {
        l = detect_level();
        LIVE_LEVEL.store(l, Ordering::Relaxed);
    }
    let idx = if (l as usize) < NUM_LEVELS {
        l as usize
    } else {
        0
    };
    &K_TABLES[idx]
}

#[inline]
pub unsafe fn max_i32(v: *const i32, n: usize) -> i32 {
    (live().max_i32)(v, n)
}

#[inline]
pub unsafe fn count_eq_i32(v: *const i32, n: usize, x: i32) -> usize {
    (live().count_eq_i32)(v, n, x)
}

#[inline]
pub unsafe fn find_eq_i64(v: *const i64, n: usize, x: i64) -> i64 {
    (live().find_eq_i64)(v, n, x)
}

#[inline]
pub unsafe fn first_non_ascii(p: *const u8, n: usize) -> usize {
    if n < 32 {
        return scalar::first_non_ascii(p, n);
    }
    (live().first_non_ascii)(p, n)
}

#[inline]
pub unsafe fn first_json_special(p: *const u8, n: usize) -> usize {
    if n < 32 {
        return scalar::first_json_special(p, n);
    }
    (live().first_json_special)(p, n)
}

#[inline]
pub unsafe fn bitstream_shr(dst: *mut u32, src: *const u32, n_words: usize, sh: u32) {
    (live().bitstream_shr)(dst, src, n_words, sh);
}

#[inline]
pub unsafe fn bitmap_marks(
    dst: *mut u8,
    ids: *const i32,
    n: usize,
    bits: *const u32,
    n_words: usize,
) {
    (live().bitmap_marks)(dst, ids, n, bits, n_words);
}

#[inline]
pub unsafe fn or3_u8(dst: *mut u8, a: *const u8, b: *const u8, c: *const u8, n: usize) {
    let b = if b.is_null() { a } else { b };
    let c = if c.is_null() { a } else { c };
    (live().or3_u8)(dst, a, b, c, n);
}

#[inline]
pub unsafe fn or_adjacent_u8(dst: *mut u8, s: *const u8, n: usize) {
    (live().or_adjacent_u8)(dst, s, n);
}

#[inline]
pub unsafe fn madd_i32_i64(acc: *mut i64, h: *const i32, c: i32, n: usize) {
    (live().madd_i32_i64)(acc, h, c, n);
}

#[inline]
pub unsafe fn b64_encode_run(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    (live().b64_encode_run)(in_ptr, n, out_ptr)
}

#[inline]
pub unsafe fn b64_decode_run(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    (live().b64_decode_run)(in_ptr, n, out_ptr)
}

#[inline]
pub unsafe fn stripe_acc_u64x8(acc: *mut u64, p: *const u8, stripes: usize) {
    (live().stripe_acc_u64x8)(acc, p, stripes);
}

#[inline]
pub unsafe fn level_bits_f32(
    v: *const f32,
    n: usize,
    lv: f32,
    band: f32,
    gt: *mut u64,
    lt: *mut u64,
    nan: *mut u64,
    near: *mut u64,
) {
    (live().level_bits_f32)(v, n, lv, band, gt, lt, nan, near);
}

// Dispatched C ABI exports (`rad_rust_simd_*`)

#[no_mangle]
pub extern "C" fn rad_rust_simd_detect_level() -> i32 {
    detect_level()
}

#[no_mangle]
pub extern "C" fn rad_rust_simd_level() -> i32 {
    level()
}

#[no_mangle]
pub extern "C" fn rad_rust_simd_force_level(lvl: i32) -> i32 {
    force_level(lvl)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_max_i32(v: *const i32, n: usize) -> i32 {
    max_i32(v, n)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_count_eq_i32(
    v: *const i32,
    n: usize,
    x: i32,
) -> usize {
    count_eq_i32(v, n, x)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_find_eq_i64(
    v: *const i64,
    n: usize,
    x: i64,
) -> i64 {
    find_eq_i64(v, n, x)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_first_non_ascii(p: *const u8, n: usize) -> usize {
    first_non_ascii(p, n)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_first_json_special(p: *const u8, n: usize) -> usize {
    first_json_special(p, n)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_bitstream_shr(
    dst: *mut u32,
    src: *const u32,
    n_words: usize,
    sh: u32,
) {
    bitstream_shr(dst, src, n_words, sh);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_bitmap_marks(
    dst: *mut u8,
    ids: *const i32,
    n: usize,
    bits: *const u32,
    n_words: usize,
) {
    bitmap_marks(dst, ids, n, bits, n_words);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_or3_u8(
    dst: *mut u8,
    a: *const u8,
    b: *const u8,
    c: *const u8,
    n: usize,
) {
    or3_u8(dst, a, b, c, n);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_or_adjacent_u8(
    dst: *mut u8,
    s: *const u8,
    n: usize,
) {
    or_adjacent_u8(dst, s, n);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_madd_i32_i64(
    acc: *mut i64,
    h: *const i32,
    c: i32,
    n: usize,
) {
    madd_i32_i64(acc, h, c, n);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_b64_encode_run(
    in_ptr: *const u8,
    n: usize,
    out_ptr: *mut u8,
) -> usize {
    b64_encode_run(in_ptr, n, out_ptr)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_b64_decode_run(
    in_ptr: *const u8,
    n: usize,
    out_ptr: *mut u8,
) -> usize {
    b64_decode_run(in_ptr, n, out_ptr)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_stripe_acc_u64x8(
    acc: *mut u64,
    p: *const u8,
    stripes: usize,
) {
    stripe_acc_u64x8(acc, p, stripes);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_simd_level_bits_f32(
    v: *const f32,
    n: usize,
    lv: f32,
    band: f32,
    gt: *mut u64,
    lt: *mut u64,
    nan: *mut u64,
    near: *mut u64,
) {
    level_bits_f32(v, n, lv, band, gt, lt, nan, near);
}
