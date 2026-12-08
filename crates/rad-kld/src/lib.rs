//! rad-kld crate: KL divergence math primitives, parallel full/sparse row scoring,
//! distribution summaries, and C ABI bridge helpers matching `core/kld.cpp`.
#![allow(non_camel_case_types)]

pub mod math;
pub mod score;

pub use math::{
    exp_le0, f16_to_f32, f16_to_f32_lut, quantile, row_sums, row_sums_base, summarise, RowSums,
    Summary,
};
#[cfg(target_arch = "x86_64")]
pub use math::{exp_le0_avx2, row_sums_avx2};
pub use score::{
    logit_at, score_row_full, score_row_sparse, score_rows_parallel, KldError, KldShard, RefSource,
    RowScore, ScoreJob, ScoredRows, TopEntry, KLD_TOP, KLD_TOP_MAX,
};

/// C ABI wrapper for [`row_sums`].
///
/// # Safety
/// When `n > 0`, `logits` must point to at least `n` readable `f32` elements, and if `mark` is
/// non-null it must point to at least `n` readable `u8` elements.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_kld_row_sums(
    logits: *const f32,
    n: i64,
    max_v: f32,
    thr: f32,
    mark: *const u8,
) -> RowSums {
    if logits.is_null() || n <= 0 {
        return RowSums::default();
    }
    let len = n as usize;
    let slice = std::slice::from_raw_parts(logits, len);
    let mark_slice = if mark.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts(mark, len))
    };
    row_sums(slice, max_v, thr, mark_slice)
}

/// C ABI wrapper for [`summarise`].
///
/// # Safety
/// When `n > 0`, `kl` must point to at least `n` readable `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_kld_summarise(
    kl: *const f32,
    n: i64,
    top1: i64,
    nll_q: f64,
    nll_p: f64,
) -> Summary {
    if kl.is_null() || n <= 0 {
        return Summary::default();
    }
    let slice = std::slice::from_raw_parts(kl, n as usize);
    summarise(slice, top1, nll_q, nll_p)
}

/// C ABI wrapper for Radiance's 64-bit FNV-1a continuation hash (`core/kld.cpp:33-37`).
///
/// # Safety
/// When `n > 0`, `p` must point to at least `n` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_kld_fnv1a(
    p: *const std::ffi::c_void,
    n: usize,
    seed: u64,
) -> u64 {
    if p.is_null() || n == 0 {
        return seed;
    }
    let bytes = std::slice::from_raw_parts(p as *const u8, n);
    rad_core::util::fnv1a64_cont(seed, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_helpers_work() {
        let logits = [0.0f32, -1.0, -2.0, -2.0];
        let mark = [1u8, 0, 1, 0];
        unsafe {
            let rs_null = rad_rust_kld_row_sums(std::ptr::null(), 4, 0.0, -2.0, std::ptr::null());
            assert_eq!(rs_null, RowSums::default());

            let rs_thr = rad_rust_kld_row_sums(logits.as_ptr(), 4, 0.0, -2.0, std::ptr::null());
            assert_eq!(rs_thr, row_sums(&logits, 0.0, -2.0, None));

            let rs_mk = rad_rust_kld_row_sums(logits.as_ptr(), 4, 0.0, -2.0, mark.as_ptr());
            assert_eq!(rs_mk, row_sums(&logits, 0.0, -2.0, Some(&mark)));

            let sum_empty = rad_rust_kld_summarise(std::ptr::null(), 0, 0, 0.0, 0.0);
            assert_eq!(sum_empty, Summary::default());

            let kl = [0.1f32, 0.3, 0.2];
            let sum_ok = rad_rust_kld_summarise(kl.as_ptr(), 3, 2, 1.5, 1.2);
            assert_eq!(sum_ok, summarise(&kl, 2, 1.5, 1.2));

            let h0 = rad_rust_kld_fnv1a(std::ptr::null(), 0, rad_core::util::FNV1A64_OFFSET);
            assert_eq!(h0, rad_core::util::FNV1A64_OFFSET);
            let data = b"radiance";
            let h1 = rad_rust_kld_fnv1a(
                data.as_ptr() as *const std::ffi::c_void,
                data.len(),
                rad_core::util::FNV1A64_OFFSET,
            );
            assert_eq!(h1, rad_core::util::fnv1a64(data));
        }
    }
}
