//! Online decode-step wall-time model keyed by query row count, mirroring `core/sched/step_cost.h`.

use std::sync::OnceLock;

/// Cached `RADIANCE_SPEC_RECOVERY_V2` check (default `true`; `"0"` or `"false"` disables).
static REC_V2: OnceLock<bool> = OnceLock::new();
/// Cached `RADIANCE_ADAPTIVE_COST_RESCALE` check (default `true`; `"0"` or `"false"` disables).
static ADAPTIVE_RESCALE: OnceLock<bool> = OnceLock::new();
/// Cached `RADIANCE_SPEC_QUAD_PRIOR` check (default `false`; `"1"` or `"true"` enables quadratic cold prior).
static QUAD_PRIOR: OnceLock<bool> = OnceLock::new();

#[inline]
fn env_bool(cell: &OnceLock<bool>, name: &str, default: bool) -> bool {
    *cell.get_or_init(|| match std::env::var(name) {
        Ok(v) => {
            let s = v.trim();
            if default {
                !(s == "0" || s.eq_ignore_ascii_case("false"))
            } else {
                s == "1" || s.eq_ignore_ascii_case("true")
            }
        }
        Err(_) => default,
    })
}

#[inline]
fn rec_v2_enabled() -> bool {
    env_bool(&REC_V2, "RADIANCE_SPEC_RECOVERY_V2", true)
}

#[inline]
fn adaptive_rescale_enabled() -> bool {
    env_bool(&ADAPTIVE_RESCALE, "RADIANCE_ADAPTIVE_COST_RESCALE", true)
}

#[inline]
fn quad_prior_enabled() -> bool {
    env_bool(&QUAD_PRIOR, "RADIANCE_SPEC_QUAD_PRIOR", false)
}

/// Online decode-step wall-time model keyed by query row count.
#[derive(Debug, Clone)]
pub struct StepCost {
    row_cost: f64,
    r: [f64; Self::K_KEYS],
    ms: [f64; Self::K_KEYS],
    n: [i64; Self::K_KEYS],
    last_step: [u64; Self::K_KEYS],
    step_seq: u64,
    quad_prior: bool,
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
    /// Maximum additive ceiling (ms) over rescaled prior for stale wider-q buckets.
    pub const K_STALE_CEIL_MS: f64 = 35.0;

    /// Creates a `StepCost` model with prior slope `row_cost`.
    pub fn new(row_cost: f64) -> Self {
        Self {
            row_cost,
            r: [0.0; Self::K_KEYS],
            ms: [0.0; Self::K_KEYS],
            n: [0; Self::K_KEYS],
            last_step: [0; Self::K_KEYS],
            step_seq: 0,
            quad_prior: quad_prior_enabled(),
        }
    }

    /// Creates a `StepCost` model with explicit quadratic-prior override for tests.
    pub fn with_quad_prior(row_cost: f64, quad_prior: bool) -> Self {
        let mut s = Self::new(row_cost);
        s.quad_prior = quad_prior;
        s
    }

    /// Forgets every sample and sets a new prior slope `row_cost`.
    pub fn reset(&mut self, row_cost: f64) {
        self.row_cost = row_cost;
        self.r.fill(0.0);
        self.ms.fill(0.0);
        self.n.fill(0);
        self.last_step.fill(0);
        self.step_seq = 0;
    }

    /// Records a step of `rows` query rows taking `ms` milliseconds using the cached env flags.
    #[inline]
    pub fn sample(&mut self, rows: i64, ms: f64) {
        self.sample_with_options(rows, ms, rec_v2_enabled(), adaptive_rescale_enabled());
    }

    /// Records a step sample with an explicit `rec_v2` recovery flag (adjacent rescaling off for exact compatibility).
    pub fn sample_with_rec_v2(&mut self, rows: i64, ms: f64, rec_v2: bool) {
        self.sample_with_options(rows, ms, rec_v2, false);
    }

    /// Records a step sample with explicit `rec_v2` and `adaptive_rescale` controls.
    pub fn sample_with_options(
        &mut self,
        rows: i64,
        mut ms: f64,
        rec_v2: bool,
        adaptive_rescale: bool,
    ) {
        if rows < 1 || !(ms > 0.0) || !ms.is_finite() {
            return;
        }
        self.step_seq = self.step_seq.saturating_add(1);
        let k = Self::key(rows);
        let n = self.n[k];
        let m = self.ms[k];
        let r = self.r[k];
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
        self.last_step[k] = self.step_seq;

        // Propagate genuine speedups to stale neighboring/wider buckets so wide speculative widths
        // can recover after transient stalls without re-sampling every bucket individually.
        if rec_v2 && adaptive_rescale && n >= 1 && m > 0.0 && self.ms[k] < m {
            let ratio = (self.ms[k] / m).clamp(0.35, 1.0);
            let p_k = self.prior(self.r[k]).max(1e-6);
            for k2 in 0..Self::K_KEYS {
                if k2 == k || self.n[k2] <= 0 {
                    continue;
                }
                let age = self.step_seq.saturating_sub(self.last_step[k2]);
                if k2.abs_diff(k) <= 4 && age >= 4 {
                    self.ms[k2] *= ratio;
                }
                if k2 > k && age >= 16 {
                    let ceil = self.ms[k] * self.prior(self.r[k2]) / p_k + Self::K_STALE_CEIL_MS;
                    if self.ms[k2] > ceil {
                        self.ms[k2] = ceil;
                    }
                }
            }
        }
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
        let q = (rows - 1.0).max(0.0);
        if self.quad_prior {
            1.0 + 0.08 * q + 0.006 * q * q
        } else {
            1.0 + self.row_cost * q
        }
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
        // Both rec_v2=false and rec_v2=true allow n < K_CLIP_AFTER (4) upward calibration unclipped
        // so an initially fast warmup sample does not trap slow real decode steps below true cost.
        let mut off = StepCost::new(0.12);
        off.sample_with_rec_v2(1, 0.02, false);
        off.sample_with_rec_v2(1, 40.0, false);
        let mut on = StepCost::new(0.12);
        on.sample_with_rec_v2(1, 0.02, true);
        on.sample_with_rec_v2(1, 40.0, true);
        assert!((off.cost(1) - 20.01).abs() < 1e-12);
        assert!((on.cost(1) - 20.01).abs() < 1e-12);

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

    #[test]
    fn adaptive_rescale_and_stale_wide_q_ceiling_plus_quad_prior() {
        let mut sc = StepCost::new(0.12);
        // Stale wide-q bucket (rows=10, k=9) starts inflated at 200ms.
        sc.sample_with_options(10, 200.0, true, true);
        // Sample adjacent bucket (rows=4, k=3) first high then dropping via 20 steps.
        sc.sample_with_options(4, 100.0, true, true);
        for _ in 0..4 {
            sc.sample_with_options(5, 100.0, true, true);
        }
        for _ in 0..16 {
            sc.sample_with_options(4, 20.0, true, true);
        }
        // Adjacent bucket (rows=5, |k2-k|=1, age >= 4) must have rescaled down substantially.
        assert!(sc.cost(5) < 60.0, "expected neighbor rescale < 60ms, got {}", sc.cost(5));
        // Stale wide-q bucket (rows=10, age >= 16) must respect prior(10)/prior(4)*ms[4] + 35ms.
        let ceil = sc.cost(4) * (1.0 + 0.12 * 9.0) / (1.0 + 0.12 * 3.0) + 35.0;
        assert!(
            sc.cost(10) <= ceil + 1e-9,
            "expected stale wide-q <= {}, got {}",
            ceil,
            sc.cost(10)
        );

        let qp = StepCost::with_quad_prior(0.12, true);
        assert!((qp.cost(1) - 1.0).abs() < 1e-12);
        assert!((qp.cost(6) - (1.0 + 0.08 * 5.0 + 0.006 * 25.0)).abs() < 1e-12);
    }
}
