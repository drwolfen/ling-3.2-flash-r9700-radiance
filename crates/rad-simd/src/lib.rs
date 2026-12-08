//! Runtime-dispatched exact SIMD primitives (`rad-simd`).
//!
//! Exports all 70 per-level C ABI symbols `rad_simd_<op>_{sc,s4,v1,v2,v3}`,
//! dispatched C ABI symbols `rad_rust_simd_<op>`, and Rust APIs `rad_simd::<op>`.
#![allow(non_camel_case_types)]

pub mod dispatch;
pub mod exports;
pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx1;
#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
#[cfg(target_arch = "x86_64")]
pub mod sse4;

pub use dispatch::{
    b64_decode_run, b64_encode_run, bitmap_marks, bitstream_shr, count_eq_i32, detect_level,
    find_eq_i64, first_json_special, first_non_ascii, force_level, level, level_bits_f32,
    level_name, madd_i32_i64, max_i32, or3_u8, or_adjacent_u8, stripe_acc_u64x8, Level,
    NUM_LEVELS,
};

#[cfg(test)]
mod tests;
