//! Speculative acceptance over greedy chains and draft trees, mirroring
//! `core/sample/accept.h` and `core/sample/accept.cpp`.

use rad_core::{RAD_E_INVAL, RAD_OK};

/// Speculative acceptance by agreement over precomputed target tokens.
///
/// `target` must have at least `draft.len() + 1` elements and `out` must have
/// capacity for at least `draft.len() + 1` elements. Writes `n_accepted + 1`
/// emitted tokens into `out` and returns `Ok(n_accepted)`.
pub fn accept_greedy(draft: &[i32], target: &[i32], out: &mut [i32]) -> Result<i32, i32> {
    let n_draft = draft.len();
    if target.len() < n_draft + 1 || out.len() < n_draft + 1 {
        return Err(RAD_E_INVAL);
    }

    let mut i = 0;
    while i < n_draft {
        if draft[i] != target[i] {
            break;
        }
        out[i] = draft[i];
        i += 1;
    }
    out[i] = target[i];
    Ok(i as i32)
}

/// Speculative acceptance over a draft tree (`rad_drafter_tree`).
///
/// Node 0 is the verify's first row; node `j` (`1 <= j <= n_draft`) is
/// `draft[j - 1]`, whose parent is `parent[j - 1]` (or `j - 1` when `parent`
/// is `None`, i.e., a chain). Writes accepted node ids into `path[..n_acc]`
/// and emitted tokens into `out[..=n_acc]`.
pub fn accept_tree(
    draft: &[i32],
    parent: Option<&[i32]>,
    target: &[i32],
    out: &mut [i32],
    path: &mut [i32],
) -> Result<i32, i32> {
    let n_draft = draft.len();
    if let Some(par) = parent {
        if par.len() < n_draft {
            return Err(RAD_E_INVAL);
        }
    }
    if target.len() < n_draft + 1 || out.len() < n_draft + 1 || path.len() < n_draft {
        return Err(RAD_E_INVAL);
    }

    let mut cur: usize = 0;
    let mut acc: usize = 0;
    loop {
        let mut nxt: Option<usize> = None;
        for j in (cur + 1)..=n_draft {
            let mut p = match parent {
                Some(par) => par[j - 1],
                None => (j - 1) as i32,
            };
            if p < 0 || p >= j as i32 {
                p = (j - 1) as i32;
            }
            if p as usize == cur && draft[j - 1] == target[cur] {
                nxt = Some(j);
                break;
            }
        }
        let Some(next_node) = nxt else {
            break;
        };
        path[acc] = next_node as i32;
        acc += 1;
        cur = next_node;
    }

    for t in 0..=acc {
        let idx = if t == 0 { 0 } else { path[t - 1] as usize };
        out[t] = target[idx];
    }
    Ok(acc as i32)
}

/// Returns the commit count cut at the first end-of-generation token in
/// `out[..=n_accepted]`, or `n_accepted` if none is EOG.
pub fn accept_cut_at_eog<F>(out: &[i32], n_accepted: i32, mut is_eog: F) -> i32
where
    F: FnMut(i32) -> bool,
{
    if n_accepted < 0 {
        return 0;
    }
    let limit = (n_accepted as usize).min(out.len().saturating_sub(1));
    for (j, &tok) in out.iter().enumerate().take(limit + 1) {
        if is_eog(tok) {
            return j as i32;
        }
    }
    n_accepted
}

/// Cactus speculative acceptance parameters with convex escape mixture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CactusParams {
    pub delta: f64,
    pub cap_r: f64,
    pub fade_start: u32,
    pub fade_end: u32,
    pub escape: f64,
}

impl Default for CactusParams {
    fn default() -> Self {
        Self {
            delta: 0.0,
            cap_r: 0.5,
            fade_start: 4096,
            fade_end: 16384,
            escape: 0.25,
        }
    }
}

impl CactusParams {
    /// Loads `CactusParams` from `RADIANCE_CACTUS_*` / `AFF_CACTUS_*` environment overrides.
    pub fn from_env() -> Self {
        let read_env = |a: &str, b: &str| std::env::var(a).ok().or_else(|| std::env::var(b).ok());
        let mut p = Self::default();
        if let Some(v) = read_env("RADIANCE_CACTUS_DELTA", "AFF_CACTUS_DELTA")
            .and_then(|s| s.trim().parse::<f64>().ok())
        {
            p.delta = v;
        }
        if let Some(v) = read_env("RADIANCE_CACTUS_CAP_R", "AFF_CACTUS_CAP_R")
            .and_then(|s| s.trim().parse::<f64>().ok())
        {
            p.cap_r = v;
        }
        if let Some(v) = read_env("RADIANCE_CACTUS_FADE_START", "AFF_CACTUS_FADE_START")
            .and_then(|s| s.trim().parse::<u32>().ok())
        {
            p.fade_start = v;
        }
        if let Some(v) = read_env("RADIANCE_CACTUS_FADE_END", "AFF_CACTUS_FADE_END")
            .and_then(|s| s.trim().parse::<u32>().ok())
        {
            p.fade_end = v;
        }
        if let Some(v) = read_env("RADIANCE_CACTUS_ESCAPE", "AFF_CACTUS_ESCAPE")
            .and_then(|s| s.trim().parse::<f64>().ok())
        {
            p.escape = v;
        }
        p.escape = p.escape.clamp(0.0, 1.0);
        p
    }
}

/// Computes Cactus effective probability threshold for target probability `q` at `generated` tokens.
#[inline]
pub fn cactus_threshold(
    q: f64,
    generated: u32,
    delta: f64,
    cap_r: f64,
    fade_start: u32,
    fade_end: u32,
) -> f64 {
    if delta <= 0.0 || q <= 0.0 || q >= 1.0 {
        return q;
    }
    let fade = if fade_end > fade_start {
        (((fade_end as i64 - generated as i64) as f64) / ((fade_end - fade_start) as f64))
            .clamp(0.0, 1.0)
    } else {
        1.0
    };
    let delta_eff = delta * fade;
    let h_raw = (q * (1.0 + 2.0 * delta_eff * (1.0 - q))).min(1.0);
    if cap_r > 0.0 {
        let h_cap = 1.0 - cap_r * (1.0 - q);
        return q.max(h_raw.min(h_cap));
    }
    h_raw
}

/// Computes Cactus speculative acceptance probability with convex escape mixture.
#[inline]
pub fn cactus_accept_prob(q: f64, p: f64, generated: u32, params: &CactusParams) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    let p_safe = if p > 0.0 { p } else { 1.0 };
    let a_stock = (q / p_safe).min(1.0);
    if params.delta <= 0.0 {
        return a_stock;
    }
    let h = cactus_threshold(
        q,
        generated,
        params.delta,
        params.cap_r,
        params.fade_start,
        params.fade_end,
    );
    let a_relaxed = (h / p_safe).min(1.0);
    let eps = params.escape.clamp(0.0, 1.0);
    (1.0 - eps) * a_relaxed + eps * a_stock
}

/// C ABI wrapper for [`accept_greedy`].
///
/// # Safety
/// - `target` and `out` must be valid for `n_draft + 1` `i32` reads/writes.
/// - `draft` must be valid for `n_draft` `i32` reads when `n_draft > 0`.
/// - `n_accepted` must be valid for one `i32` write.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_accept_greedy(
    draft: *const i32,
    n_draft: i32,
    target: *const i32,
    out: *mut i32,
    n_accepted: *mut i32,
) -> i32 {
    if target.is_null() || out.is_null() || n_accepted.is_null() || n_draft < 0 {
        return RAD_E_INVAL;
    }
    if n_draft > 0 && draft.is_null() {
        return RAD_E_INVAL;
    }

    let n = n_draft as usize;
    let draft_slice = if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(draft, n)
    };
    let target_slice = std::slice::from_raw_parts(target, n + 1);
    let out_slice = std::slice::from_raw_parts_mut(out, n + 1);

    match accept_greedy(draft_slice, target_slice, out_slice) {
        Ok(acc) => {
            *n_accepted = acc;
            RAD_OK
        }
        Err(rc) => rc,
    }
}

/// C ABI wrapper for [`accept_tree`].
///
/// # Safety
/// - `draft` and `path` must be non-null and valid for `n_draft` elements.
/// - `parent`, if non-null, must be valid for `n_draft` `i32` reads.
/// - `target` and `out` must be valid for `n_draft + 1` elements.
/// - `n_accepted` must be valid for one `i32` write.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_accept_tree(
    draft: *const i32,
    parent: *const i32,
    n_draft: i32,
    target: *const i32,
    out: *mut i32,
    path: *mut i32,
    n_accepted: *mut i32,
) -> i32 {
    if draft.is_null()
        || target.is_null()
        || out.is_null()
        || path.is_null()
        || n_accepted.is_null()
        || n_draft < 0
    {
        return RAD_E_INVAL;
    }

    let n = n_draft as usize;
    let draft_slice = if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(draft, n)
    };
    let parent_slice = if parent.is_null() {
        None
    } else if n == 0 {
        Some(&[][..])
    } else {
        Some(std::slice::from_raw_parts(parent, n))
    };
    let target_slice = std::slice::from_raw_parts(target, n + 1);
    let out_slice = std::slice::from_raw_parts_mut(out, n + 1);
    let path_slice = if n == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(path, n)
    };

    match accept_tree(draft_slice, parent_slice, target_slice, out_slice, path_slice) {
        Ok(acc) => {
            *n_accepted = acc;
            RAD_OK
        }
        Err(rc) => rc,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_partial_full_and_zero() {
        let mut out = [0i32; 5];
        assert_eq!(accept_greedy(&[10, 20, 30, 40], &[10, 20, 99, 40, 50], &mut out), Ok(2));
        assert_eq!(&out[..3], &[10, 20, 99]);

        assert_eq!(accept_greedy(&[1, 2, 3, 4], &[1, 2, 3, 4, 5], &mut out), Ok(4));
        assert_eq!(out, [1, 2, 3, 4, 5]);

        assert_eq!(accept_greedy(&[1, 2], &[9, 2, 3], &mut out), Ok(0));
        assert_eq!(out[0], 9);

        let mut single_out = [0i32; 1];
        assert_eq!(accept_greedy(&[], &[77], &mut single_out), Ok(0));
        assert_eq!(single_out, [77]);
    }

    #[test]
    fn tree_chain_and_branching() {
        // Chain (parent = None)
        let draft = [10, 20, 30];
        let target = [10, 20, 99, 40];
        let mut out = [0i32; 4];
        let mut path = [0i32; 3];
        let acc = accept_tree(&draft, None, &target, &mut out, &mut path).unwrap();
        assert_eq!(acc, 2);
        assert_eq!(&path[..2], &[1, 2]);
        assert_eq!(&out[..3], &[10, 20, 99]);

        // Branching tree:
        // node 0 (target=100) -> children 1 (draft=10), 2 (draft=100, target=200)
        // node 2 -> children 3 (draft=55), 4 (draft=200, target=300)
        let draft = [10, 100, 55, 200];
        let parent = [0, 0, 2, 2];
        let target = [100, 11, 200, 56, 300];
        let mut out = [0i32; 5];
        let mut path = [0i32; 4];
        let acc = accept_tree(&draft, Some(&parent), &target, &mut out, &mut path).unwrap();
        assert_eq!(acc, 2);
        assert_eq!(&path[..2], &[2, 4]);
        assert_eq!(&out[..3], &[100, 200, 300]);

        // Lowest-numbered matching child wins when duplicate draft tokens share parent.
        let draft = [7, 7];
        let parent = [0, 0];
        let target = [7, 88, 99];
        let mut out = [0i32; 3];
        let mut path = [0i32; 2];
        let acc = accept_tree(&draft, Some(&parent), &target, &mut out, &mut path).unwrap();
        assert_eq!(acc, 1);
        assert_eq!(&path[..1], &[1]);
        assert_eq!(&out[..2], &[7, 88]);
    }

    #[test]
    fn cut_at_eog_and_c_abi() {
        let out = [10, 2, 30, 40];
        assert_eq!(accept_cut_at_eog(&out, 3, |t| t == 2), 1);
        assert_eq!(accept_cut_at_eog(&out, 3, |t| t == 999), 3);

        unsafe {
            let mut n_acc = -1;
            let mut c_out = [0i32; 3];
            assert_eq!(
                rad_rust_accept_greedy(std::ptr::null(), 0, [42].as_ptr(), c_out.as_mut_ptr(), &mut n_acc),
                RAD_OK
            );
            assert_eq!(n_acc, 0);
            assert_eq!(c_out[0], 42);

            assert_eq!(
                rad_rust_accept_greedy(std::ptr::null(), 1, [42, 43].as_ptr(), c_out.as_mut_ptr(), &mut n_acc),
                RAD_E_INVAL
            );

            let draft = [5, 6];
            let target = [5, 6, 7];
            let mut path = [0i32; 2];
            assert_eq!(
                rad_rust_accept_tree(
                    draft.as_ptr(),
                    std::ptr::null(),
                    2,
                    target.as_ptr(),
                    c_out.as_mut_ptr(),
                    path.as_mut_ptr(),
                    &mut n_acc
                ),
                RAD_OK
            );
            assert_eq!(n_acc, 2);
            assert_eq!(path, [1, 2]);
            assert_eq!(c_out, [5, 6, 7]);
        }
    }

    #[test]
    fn cactus_accept_prob_relaxes_within_cap_and_fades_cleanly() {
        let mut cp = CactusParams::default();
        assert!((cp.escape - 0.25).abs() < 1e-12);
        // With delta=0.0 (opt-in default), behaves identically to stock q/p.
        assert!((cactus_accept_prob(0.2, 0.8, 0, &cp) - 0.25).abs() < 1e-12);

        cp.delta = 0.5;
        let p_early = cactus_accept_prob(0.2, 0.8, 0, &cp);
        let p_late = cactus_accept_prob(0.2, 0.8, 20000, &cp);
        assert!(p_early > 0.25, "expected relaxed acceptance > 0.25, got {p_early}");
        assert!((p_late - 0.25).abs() < 1e-12, "expected full fade to 0.25, got {p_late}");
    }
}
