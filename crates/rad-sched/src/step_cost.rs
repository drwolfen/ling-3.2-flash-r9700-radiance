//! Online decode-step wall-time model keyed by query row count, mirroring `core/sched/step_cost.h`.

use std::sync::OnceLock;

/// Cached `RADIANCE_SPEC_RECOVERY_V2` check (`"1..."` enables v2 outlier/recovery damping).
static REC_V2: OnceLock<bool> = OnceLock::new();

#[inline]
fn rec_v2_enabled() -> bool {
    *REC_V2.get_or_init(|| {
        std::env::var("RADIANCE_SPEC_RECOVERY_V2")
            .map(|v| v.starts_with('1'))
            .unwrap_or(false)
    })
}

/// Online decode-step wall-time model keyed by query row count.
#[derive(Debug, Clone)]
pub struct StepCost {
    row_cost: f64,
    r: [f64; Self::K_KEYS],
    ms: [f64; Self::K_KEYS],
    n: [i64; Self::K_KEYS],
}

impl Default for StepCost {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl StepCost {
    /// Moving-average half-life in samples once the running mean yields to EMA.
    pub const K_HALF_LIFE: f64 = 32.0;
    /// Maximum multiplier against the key mean once `K_CLIP_AFTER` samples are present.
    pub const K_OUTLIER: f64 = 4.0;
    /// Minimum sample count before outlier clipping (and v2 fast recovery) engages.
    pub const K_CLIP_AFTER: i64 = 4;
    /// Exact row-count buckets (`1..=128`).
    pub const K_EXACT: usize = 128;
    /// Band width above `K_EXACT` rows (`32`).
    pub const K_BAND: usize = 32;
    /// Total number of row-count buckets (`128 + 32` bands = `160`).
    pub const K_KEYS: usize = 160;

    /// Creates a `StepCost` model with prior slope `row_cost`.
    pub fn new(row_cost: f64) -> Self {
        Self {
            row_cost,
            r: [0.0; Self::K_KEYS],
            ms: [0.0; Self::K_KEYS],
            n: [0; Self::K_KEYS],
        }
    }

    /// Forgets every sample and sets a new prior slope `row_cost`.
    pub fn reset(&mut self, row_cost: f64) {
        self.row_cost = row_cost;
        self.r.fill(0.0);
        self.ms.fill(0.0);
        self.n.fill(0);
    }

    /// Records a step of `rows` query rows taking `ms` milliseconds using the cached env flag.
    #[inline]
    pub fn sample(&mut self, rows: i64, ms: f64) {
        self.sample_with_rec_v2(rows, ms, rec_v2_enabled());
    }

    /// Records a step sample with an explicit `rec_v2` recovery flag.
    pub fn sample_with_rec_v2(&mut self, rows: i64, mut ms: f64, rec_v2: bool) {
        if rows < 1 || !(ms > 0.0) || !ms.is_finite() {
            return;
        }
        let k = Self::key(rows);
        let n = self.n[k];
        let m = self.ms[k];
        let r = self.r[k];
        if rec_v2 && n >= 1 && n < Self::K_CLIP_AFTER && ms > 1.5 * m {
            ms = 1.5 * m;
        }
        if n >= Self::K_CLIP_AFTER && ms > Self::K_OUTLIER * m {
            ms = Self::K_OUTLIER * m;
        }
        let mut w = f64::max(1.0 - (-1.0 / Self::K_HALF_LIFE).exp2(), 1.0 / (n + 1) as f64);
        if rec_v2 && n >= Self::K_CLIP_AFTER && ms < 0.9 * m {
            w = f64::max(0.30, w);
        }
        self.ms[k] = if n != 0 { m + w * (ms - m) } else { ms };
        self.r[k] = if n != 0 {
            r + w * (rows as f64 - r)
        } else {
            rows as f64
        };
        self.n[k] = n + 1;
    }

    /// Expected wall time of a step carrying `rows` query rows (ms once timed, else unitless prior).
    pub fn cost(&self, mut rows: i64) -> f64 {
        if rows < 1 {
            rows = 1;
        }
        let big_r = rows as f64;
        let mut lo: Option<usize> = None;
        let mut hi: Option<usize> = None;
        for k in 0..Self::K_KEYS {
            if self.n[k] <= 0 {
                continue;
            }
            if self.r[k] <= big_r {
                lo = Some(k);
            }
            if self.r[k] >= big_r && hi.is_none() {
                hi = Some(k);
            }
        }
        match (lo, hi) {
            (Some(l), Some(h)) => {
                let r0 = self.r[l];
                let r1 = self.r[h];
                if l == h || r1 <= r0 {
                    self.ms[l]
                } else {
                    self.ms[l] + (self.ms[h] - self.ms[l]) * (big_r - r0) / (r1 - r0)
                }
            }
            (Some(l), None) => self.ms[l] * self.prior(big_r) / self.prior(self.r[l]),
            (None, Some(h)) => self.ms[h] * self.prior(big_r) / self.prior(self.r[h]),
            (None, None) => self.prior(big_r),
        }
    }

    /// Number of samples accumulated in the bucket covering `rows`.
    #[inline]
    pub fn samples(&self, rows: i64) -> i64 {
        self.n[Self::key(rows)]
    }

    #[inline]
    fn key(mut rows: i64) -> usize {
        if rows < 1 {
            rows = 1;
        }
        if rows <= Self::K_EXACT as i64 {
            return (rows - 1) as usize;
        }
        let k = Self::K_EXACT as i64 + (rows - Self::K_EXACT as i64 - 1) / Self::K_BAND as i64;
        k.min((Self::K_KEYS - 1) as i64) as usize
    }

    #[inline]
    fn prior(&self, rows: f64) -> f64 {
        1.0 + self.row_cost * (rows - 1.0)
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_step_cost_new(row_cost: f64) -> *mut StepCost {
    Box::into_raw(Box::new(StepCost::new(row_cost)))
}

/// # Safety
/// `sc` must be null or a pointer returned by `rad_rust_step_cost_new` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_step_cost_free(sc: *mut StepCost) {
    if !sc.is_null() {
        drop(Box::from_raw(sc));
    }
}

/// # Safety
/// `sc` must be null or a valid pointer to `StepCost`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_step_cost_clone(sc: *const StepCost) -> *mut StepCost {
    if sc.is_null() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new((*sc).clone()))
}

/// # Safety
/// `sc` must be null or a valid pointer to `StepCost`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_step_cost_reset(sc: *mut StepCost, row_cost: f64) {
    if let Some(s) = sc.as_mut() {
        s.reset(row_cost);
    }
}

/// # Safety
/// `sc` must be null or a valid pointer to `StepCost`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_step_cost_sample(sc: *mut StepCost, rows: i64, ms: f64) {
    if let Some(s) = sc.as_mut() {
        s.sample(rows, ms);
    }
}

/// # Safety
/// `sc` must be null or a valid pointer to `StepCost`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_step_cost_cost(sc: *const StepCost, rows: i64) -> f64 {
    sc.as_ref().map_or(0.0, |s| s.cost(rows))
}

/// # Safety
/// `sc` must be null or a valid pointer to `StepCost`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_step_cost_samples(sc: *const StepCost, rows: i64) -> i64 {
    sc.as_ref().map_or(0, |s| s.samples(rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_and_buckets_match_cpp() {
        assert_eq!(StepCost::K_EXACT, 128);
        assert_eq!(StepCost::K_BAND, 32);
        assert_eq!(StepCost::K_KEYS, 160);
        assert_eq!(StepCost::K_HALF_LIFE, 32.0);
        assert_eq!(StepCost::K_OUTLIER, 4.0);
        assert_eq!(StepCost::K_CLIP_AFTER, 4);

        assert_eq!(StepCost::key(0), 0);
        assert_eq!(StepCost::key(1), 0);
        assert_eq!(StepCost::key(128), 127);
        assert_eq!(StepCost::key(129), 128);
        assert_eq!(StepCost::key(160), 128);
        assert_eq!(StepCost::key(161), 129);
        assert_eq!(StepCost::key(100_000), 159);
    }

    #[test]
    fn prior_interpolation_and_extrapolation() {
        let mut sc = StepCost::new(0.10);
        // Untimed prior: 1 + 0.1 * (rows - 1)
        assert!((sc.cost(1) - 1.0).abs() < 1e-12);
        assert!((sc.cost(5) - 1.4).abs() < 1e-12);

        // Invalid samples ignored
        sc.sample_with_rec_v2(0, 10.0, false);
        sc.sample_with_rec_v2(1, 0.0, false);
        sc.sample_with_rec_v2(1, -5.0, false);
        sc.sample_with_rec_v2(1, f64::NAN, false);
        sc.sample_with_rec_v2(1, f64::INFINITY, false);
        assert_eq!(sc.samples(1), 0);

        // Exact hit + interpolation + extrapolation
        sc.sample_with_rec_v2(2, 10.0, false);
        sc.sample_with_rec_v2(6, 18.0, false);
        assert!((sc.cost(2) - 10.0).abs() < 1e-12);
        assert!((sc.cost(4) - 14.0).abs() < 1e-12);
        // Extrapolate below 2 using prior(1)/prior(2) = 1.0 / 1.1
        assert!((sc.cost(1) - 10.0 / 1.1).abs() < 1e-12);
        // Extrapolate above 6 using prior(8)/prior(6) = 1.7 / 1.5
        assert!((sc.cost(8) - 18.0 * 1.7 / 1.5).abs() < 1e-12);
    }

    #[test]
    fn rec_v2_false_vs_true_behavior() {
        // Without rec_v2: sample #2 (n=1 < 4) is NOT clipped to 1.5x; sample #5 (n=4) is clipped to 4x;
        // low sample at n=4 uses normal weight 1/(4+1)=0.2, not 0.30.
        let mut off = StepCost::new(0.12);
        off.sample_with_rec_v2(1, 10.0, false);
        off.sample_with_rec_v2(1, 30.0, false); // w = 0.5 -> m = 10 + 0.5*(30-10) = 20.0
        assert!((off.cost(1) - 20.0).abs() < 1e-12);

        // With rec_v2: sample #2 (n=1 < 4) IS clipped to 1.5 * 10 = 15.0 -> m = 10 + 0.5*(15-10) = 12.5
        let mut on = StepCost::new(0.12);
        on.sample_with_rec_v2(1, 10.0, true);
        on.sample_with_rec_v2(1, 30.0, true);
        assert!((on.cost(1) - 12.5).abs() < 1e-12);

        // Compare recovery speed after n >= K_CLIP_AFTER (4) when a fast sample (< 0.9 * m) arrives
        let mut a = StepCost::new(0.0);
        let mut b = StepCost::new(0.0);
        for _ in 0..4 {
            a.sample_with_rec_v2(4, 100.0, false);
            b.sample_with_rec_v2(4, 100.0, true);
        }
        assert!((a.cost(4) - 100.0).abs() < 1e-12);
        assert!((b.cost(4) - 100.0).abs() < 1e-12);

        // Outlier at n=4 clipped to 4.0 * 100 = 400 in both, w = 1/5 = 0.2 -> 100 + 0.2*300 = 160
        a.sample_with_rec_v2(4, 1000.0, false);
        b.sample_with_rec_v2(4, 1000.0, true);
        assert!((a.cost(4) - 160.0).abs() < 1e-12);
        assert!((b.cost(4) - 160.0).abs() < 1e-12);

        // Fast sample (50.0 < 0.9 * 160 = 144):
        // rec_v2=false uses w = max(1 - 2^(-1/32), 1/6) = 1/6
        // rec_v2=true uses w = max(0.30, 1/6) = 0.30
        a.sample_with_rec_v2(4, 50.0, false);
        b.sample_with_rec_v2(4, 50.0, true);
        let exp_a = 160.0 + (1.0 / 6.0) * (50.0 - 160.0);
        let exp_b = 160.0 + 0.30 * (50.0 - 160.0);
        assert!((a.cost(4) - exp_a).abs() < 1e-12);
        assert!((b.cost(4) - exp_b).abs() < 1e-12);
    }

    #[test]
    fn c_abi_roundtrip() {
        unsafe {
            let sc = rad_rust_step_cost_new(0.06);
            assert!(!sc.is_null());
            rad_rust_step_cost_sample(sc, 3, 12.0);
            assert_eq!(rad_rust_step_cost_samples(sc, 3), 1);
            assert!((rad_rust_step_cost_cost(sc, 3) - 12.0).abs() < 1e-12);
            rad_rust_step_cost_reset(sc, 0.12);
            assert_eq!(rad_rust_step_cost_samples(sc, 3), 0);
            assert!((rad_rust_step_cost_cost(sc, 3) - 1.24).abs() < 1e-12);
            rad_rust_step_cost_free(sc);
        }
    }
}
