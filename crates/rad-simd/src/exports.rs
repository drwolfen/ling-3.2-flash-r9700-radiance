//! Per-level C ABI exports (`rad_simd_<op>_{sc,s4,v1,v2,v3}` — 70 symbols).

use crate::scalar;

#[cfg(target_arch = "x86_64")]
use crate::{avx1, avx2, avx512, sse4};

macro_rules! export_sc {
    ($fn_name:ident, $impl_fn:path, ($($arg:ident : $ty:ty),*) -> $ret:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $fn_name($($arg: $ty),*) -> $ret {
            $impl_fn($($arg),*)
        }
    };
    ($fn_name:ident, $impl_fn:path, ($($arg:ident : $ty:ty),*)) => {
        #[no_mangle]
        pub unsafe extern "C" fn $fn_name($($arg: $ty),*) {
            $impl_fn($($arg),*)
        }
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! export_level {
    ($fn_name:ident, $feat:literal, $impl_fn:path, ($($arg:ident : $ty:ty),*) -> $ret:ty) => {
        #[no_mangle]
        #[target_feature(enable = $feat)]
        pub unsafe extern "C" fn $fn_name($($arg: $ty),*) -> $ret {
            $impl_fn($($arg),*)
        }
    };
    ($fn_name:ident, $feat:literal, $impl_fn:path, ($($arg:ident : $ty:ty),*)) => {
        #[no_mangle]
        #[target_feature(enable = $feat)]
        pub unsafe extern "C" fn $fn_name($($arg: $ty),*) {
            $impl_fn($($arg),*)
        }
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! export_level {
    ($fn_name:ident, $feat:literal, $impl_fn:path, ($($arg:ident : $ty:ty),*) -> $ret:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $fn_name($($arg: $ty),*) -> $ret {
            $impl_fn($($arg),*)
        }
    };
    ($fn_name:ident, $feat:literal, $impl_fn:path, ($($arg:ident : $ty:ty),*)) => {
        #[no_mangle]
        pub unsafe extern "C" fn $fn_name($($arg: $ty),*) {
            $impl_fn($($arg),*)
        }
    };
}

macro_rules! export_all_levels {
    ($sc:ident, $s4:ident, $v1:ident, $v2:ident, $v3:ident,
     $sc_fn:path, $s4_fn:path, $v1_fn:path, $v2_fn:path, $v3_fn:path,
     ($($arg:ident : $ty:ty),*) $(-> $ret:ty)?) => {
        export_sc!($sc, $sc_fn, ($($arg: $ty),*) $(-> $ret)?);
        #[cfg(target_arch = "x86_64")]
        export_level!($s4, "sse4.1,sse4.2,popcnt", $s4_fn, ($($arg: $ty),*) $(-> $ret)?);
        #[cfg(not(target_arch = "x86_64"))]
        export_level!($s4, "", $sc_fn, ($($arg: $ty),*) $(-> $ret)?);

        #[cfg(target_arch = "x86_64")]
        export_level!($v1, "avx,sse4.1,sse4.2,popcnt", $v1_fn, ($($arg: $ty),*) $(-> $ret)?);
        #[cfg(not(target_arch = "x86_64"))]
        export_level!($v1, "", $sc_fn, ($($arg: $ty),*) $(-> $ret)?);

        #[cfg(target_arch = "x86_64")]
        export_level!($v2, "avx2,fma,f16c,popcnt", $v2_fn, ($($arg: $ty),*) $(-> $ret)?);
        #[cfg(not(target_arch = "x86_64"))]
        export_level!($v2, "", $sc_fn, ($($arg: $ty),*) $(-> $ret)?);

        #[cfg(target_arch = "x86_64")]
        export_level!($v3, "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt", $v3_fn, ($($arg: $ty),*) $(-> $ret)?);
        #[cfg(not(target_arch = "x86_64"))]
        export_level!($v3, "", $sc_fn, ($($arg: $ty),*) $(-> $ret)?);
    };
}

export_all_levels!(
    rad_simd_max_i32_sc,
    rad_simd_max_i32_s4,
    rad_simd_max_i32_v1,
    rad_simd_max_i32_v2,
    rad_simd_max_i32_v3,
    scalar::max_i32,
    sse4::max_i32_sse4,
    avx1::max_i32_avx1,
    avx2::max_i32_avx2,
    avx512::max_i32_avx512,
    (v: *const i32, n: usize) -> i32
);

export_all_levels!(
    rad_simd_count_eq_i32_sc,
    rad_simd_count_eq_i32_s4,
    rad_simd_count_eq_i32_v1,
    rad_simd_count_eq_i32_v2,
    rad_simd_count_eq_i32_v3,
    scalar::count_eq_i32,
    sse4::count_eq_i32_sse4,
    avx1::count_eq_i32_avx1,
    avx2::count_eq_i32_avx2,
    avx512::count_eq_i32_avx512,
    (v: *const i32, n: usize, x: i32) -> usize
);

export_all_levels!(
    rad_simd_find_eq_i64_sc,
    rad_simd_find_eq_i64_s4,
    rad_simd_find_eq_i64_v1,
    rad_simd_find_eq_i64_v2,
    rad_simd_find_eq_i64_v3,
    scalar::find_eq_i64,
    sse4::find_eq_i64_sse4,
    avx1::find_eq_i64_avx1,
    avx2::find_eq_i64_avx2,
    avx512::find_eq_i64_avx512,
    (v: *const i64, n: usize, x: i64) -> i64
);

export_all_levels!(
    rad_simd_first_non_ascii_sc,
    rad_simd_first_non_ascii_s4,
    rad_simd_first_non_ascii_v1,
    rad_simd_first_non_ascii_v2,
    rad_simd_first_non_ascii_v3,
    scalar::first_non_ascii,
    sse4::first_non_ascii_sse4,
    avx1::first_non_ascii_avx1,
    avx2::first_non_ascii_avx2,
    avx512::first_non_ascii_avx512,
    (p: *const u8, n: usize) -> usize
);

export_all_levels!(
    rad_simd_first_json_special_sc,
    rad_simd_first_json_special_s4,
    rad_simd_first_json_special_v1,
    rad_simd_first_json_special_v2,
    rad_simd_first_json_special_v3,
    scalar::first_json_special,
    sse4::first_json_special_sse4,
    avx1::first_json_special_avx1,
    avx2::first_json_special_avx2,
    avx512::first_json_special_avx512,
    (p: *const u8, n: usize) -> usize
);

export_all_levels!(
    rad_simd_bitstream_shr_sc,
    rad_simd_bitstream_shr_s4,
    rad_simd_bitstream_shr_v1,
    rad_simd_bitstream_shr_v2,
    rad_simd_bitstream_shr_v3,
    scalar::bitstream_shr,
    sse4::bitstream_shr_sse4,
    avx1::bitstream_shr_avx1,
    avx2::bitstream_shr_avx2,
    avx512::bitstream_shr_avx512,
    (dst: *mut u32, src: *const u32, n_words: usize, sh: u32)
);

export_all_levels!(
    rad_simd_bitmap_marks_sc,
    rad_simd_bitmap_marks_s4,
    rad_simd_bitmap_marks_v1,
    rad_simd_bitmap_marks_v2,
    rad_simd_bitmap_marks_v3,
    scalar::bitmap_marks,
    sse4::bitmap_marks_sse4,
    avx1::bitmap_marks_avx1,
    avx2::bitmap_marks_avx2,
    avx512::bitmap_marks_avx512,
    (dst: *mut u8, ids: *const i32, n: usize, bits: *const u32, n_words: usize)
);

export_all_levels!(
    rad_simd_or3_u8_sc,
    rad_simd_or3_u8_s4,
    rad_simd_or3_u8_v1,
    rad_simd_or3_u8_v2,
    rad_simd_or3_u8_v3,
    scalar::or3_u8,
    sse4::or3_u8_sse4,
    avx1::or3_u8_avx1,
    avx2::or3_u8_avx2,
    avx512::or3_u8_avx512,
    (dst: *mut u8, a: *const u8, b: *const u8, c: *const u8, n: usize)
);

export_all_levels!(
    rad_simd_or_adjacent_u8_sc,
    rad_simd_or_adjacent_u8_s4,
    rad_simd_or_adjacent_u8_v1,
    rad_simd_or_adjacent_u8_v2,
    rad_simd_or_adjacent_u8_v3,
    scalar::or_adjacent_u8,
    sse4::or_adjacent_u8_sse4,
    avx1::or_adjacent_u8_avx1,
    avx2::or_adjacent_u8_avx2,
    avx512::or_adjacent_u8_avx512,
    (dst: *mut u8, s: *const u8, n: usize)
);

export_all_levels!(
    rad_simd_madd_i32_i64_sc,
    rad_simd_madd_i32_i64_s4,
    rad_simd_madd_i32_i64_v1,
    rad_simd_madd_i32_i64_v2,
    rad_simd_madd_i32_i64_v3,
    scalar::madd_i32_i64,
    sse4::madd_i32_i64_sse4,
    avx1::madd_i32_i64_avx1,
    avx2::madd_i32_i64_avx2,
    avx512::madd_i32_i64_avx512,
    (acc: *mut i64, h: *const i32, c: i32, n: usize)
);

export_all_levels!(
    rad_simd_b64_encode_run_sc,
    rad_simd_b64_encode_run_s4,
    rad_simd_b64_encode_run_v1,
    rad_simd_b64_encode_run_v2,
    rad_simd_b64_encode_run_v3,
    scalar::b64_encode_run,
    sse4::b64_encode_run_sse4,
    avx1::b64_encode_run_avx1,
    avx2::b64_encode_run_avx2,
    avx512::b64_encode_run_avx512,
    (in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize
);

export_all_levels!(
    rad_simd_b64_decode_run_sc,
    rad_simd_b64_decode_run_s4,
    rad_simd_b64_decode_run_v1,
    rad_simd_b64_decode_run_v2,
    rad_simd_b64_decode_run_v3,
    scalar::b64_decode_run,
    sse4::b64_decode_run_sse4,
    avx1::b64_decode_run_avx1,
    avx2::b64_decode_run_avx2,
    avx512::b64_decode_run_avx512,
    (in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize
);

export_all_levels!(
    rad_simd_stripe_acc_u64x8_sc,
    rad_simd_stripe_acc_u64x8_s4,
    rad_simd_stripe_acc_u64x8_v1,
    rad_simd_stripe_acc_u64x8_v2,
    rad_simd_stripe_acc_u64x8_v3,
    scalar::stripe_acc_u64x8,
    sse4::stripe_acc_u64x8_sse4,
    avx1::stripe_acc_u64x8_avx1,
    avx2::stripe_acc_u64x8_avx2,
    avx512::stripe_acc_u64x8_avx512,
    (acc: *mut u64, p: *const u8, stripes: usize)
);

export_all_levels!(
    rad_simd_level_bits_f32_sc,
    rad_simd_level_bits_f32_s4,
    rad_simd_level_bits_f32_v1,
    rad_simd_level_bits_f32_v2,
    rad_simd_level_bits_f32_v3,
    scalar::level_bits_f32,
    sse4::level_bits_f32_sse4,
    avx1::level_bits_f32_avx1,
    avx2::level_bits_f32_avx2,
    avx512::level_bits_f32_avx512,
    (v: *const f32, n: usize, lv: f32, band: f32, gt: *mut u64, lt: *mut u64, nan: *mut u64, near: *mut u64)
);
