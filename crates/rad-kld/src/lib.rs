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

/// C ABI wrapper for [`exp_le0`].
#[no_mangle]
pub extern "C" fn rad_rust_kld_exp_le0(x: f32) -> f32 {
    exp_le0(x)
}

/// C ABI job descriptor matching `Kld::Job` in `core/kld.cpp`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustKldJob {
    pub row: i64,
    pub at: i64,
    pub next_tok: i32,
    pub _pad: i32,
}

/// C ABI logit shard descriptor matching `KldShard` in `core/kld.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustKldShard {
    pub rows: *const f32,
    pub vocab0: i64,
    pub width: i64,
}

/// C ABI wrapper for [`score_rows_parallel`] against file-backed full or sparse references.
///
/// # Safety
/// - `jobs` must point to `n_jobs` readable [`RadRustKldJob`] items.
/// - `shards` must point to `n_shards` readable [`RadRustKldShard`] items, each covering at least
///   `(max_at + 1) * width` floats when `width > 0`.
/// - `fd_top` and `fd_rows` (and `fd_logp` when `!sparse`) must be valid open file descriptors
///   borrowed for the duration of the call (they are NOT closed by Rust).
/// - `kl_out`, `nll_q_out`, `nll_p_out`, `top1_out` must each point to `n_rows` writable elements.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_kld_score_rows(
    jobs: *const RadRustKldJob,
    n_jobs: usize,
    shards: *const RadRustKldShard,
    n_shards: usize,
    fd_logp: i32,
    fd_top: i32,
    fd_rows: i32,
    n_vocab: i64,
    top_k: i32,
    sparse: bool,
    n_rows: usize,
    kl_out: *mut f32,
    nll_q_out: *mut f32,
    nll_p_out: *mut f32,
    top1_out: *mut u8,
) -> i32 {
    use std::fs::File;
    use std::mem::ManuallyDrop;
    use std::os::unix::io::FromRawFd;

    if n_jobs == 0 {
        return rad_core::RAD_OK;
    }
    if jobs.is_null()
        || (n_shards > 0 && shards.is_null())
        || kl_out.is_null()
        || nll_q_out.is_null()
        || nll_p_out.is_null()
        || top1_out.is_null()
        || n_vocab <= 0
        || top_k <= 0
        || fd_top < 0
        || fd_rows < 0
        || (!sparse && fd_logp < 0)
    {
        return rad_core::RAD_E_INVAL;
    }

    let c_jobs = std::slice::from_raw_parts(jobs, n_jobs);
    let mut rust_jobs = Vec::with_capacity(n_jobs);
    let mut max_at = 0usize;
    for j in c_jobs {
        if j.row < 0 || (j.row as usize) >= n_rows || j.at < 0 {
            return rad_core::RAD_E_INVAL;
        }
        let at = j.at as usize;
        max_at = max_at.max(at);
        rust_jobs.push(ScoreJob {
            row: j.row as usize,
            at,
            next_tok: j.next_tok,
        });
    }

    let c_shards = if n_shards == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(shards, n_shards)
    };
    let mut rust_shards = Vec::with_capacity(n_shards);
    let block_rows = match max_at.checked_add(1) {
        Some(v) => v,
        None => return rad_core::RAD_E_INVAL,
    };
    for s in c_shards {
        if s.width < 0 || s.vocab0 < 0 {
            return rad_core::RAD_E_INVAL;
        }
        let w = s.width as usize;
        let len = match block_rows.checked_mul(w) {
            Some(v) => v,
            None => return rad_core::RAD_E_INVAL,
        };
        let slice = if len == 0 {
            &[]
        } else {
            if s.rows.is_null() {
                return rad_core::RAD_E_INVAL;
            }
            std::slice::from_raw_parts(s.rows, len)
        };
        rust_shards.push(KldShard {
            rows: slice,
            vocab0: s.vocab0,
            width: w,
        });
    }

    let f_top = ManuallyDrop::new(File::from_raw_fd(fd_top));
    let f_rows = ManuallyDrop::new(File::from_raw_fd(fd_rows));
    let f_logp = if !sparse {
        Some(ManuallyDrop::new(File::from_raw_fd(fd_logp)))
    } else {
        None
    };

    let ref_src = match &f_logp {
        Some(fl) => RefSource::FullFiles {
            logp_f16: fl,
            top: &f_top,
            rows: &f_rows,
            n_vocab: n_vocab as usize,
            top_k: top_k as usize,
        },
        None => RefSource::SparseFiles {
            top: &f_top,
            rows: &f_rows,
            n_vocab: n_vocab as usize,
            top_k: top_k as usize,
        },
    };

    let scored = match score_rows_parallel(&rust_jobs, &rust_shards, &ref_src) {
        Ok(s) => s,
        Err(KldError::Io(_)) => return rad_core::RAD_E_IO,
        Err(KldError::InvalidInput(_)) => return rad_core::RAD_E_FORMAT,
    };

    let kl_slice = std::slice::from_raw_parts_mut(kl_out, n_rows);
    let nq_slice = std::slice::from_raw_parts_mut(nll_q_out, n_rows);
    let np_slice = std::slice::from_raw_parts_mut(nll_p_out, n_rows);
    let top1_slice = std::slice::from_raw_parts_mut(top1_out, n_rows);
    for (i, j) in rust_jobs.iter().enumerate() {
        let r = j.row;
        kl_slice[r] = scored.kl[i];
        nq_slice[r] = scored.nll_q[i];
        np_slice[r] = scored.nll_p[i];
        top1_slice[r] = scored.top1[i];
    }
    rad_core::RAD_OK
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
