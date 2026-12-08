//! Prompt-lookup verify gate mirroring `core/sched/lookup.h` and `core/sched/lookup.cpp`.

use std::sync::atomic::{AtomicI64, Ordering};

use crate::draft::RAD_SCHED_MAX_SPEC;
use crate::ngram::TokenSeq;
use crate::step_cost::StepCost;

/// Per-sequence survival estimates and pending proposal evaluation state.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct LookupSeq {
    pub started: bool,
    pub s: [[f32; RAD_SCHED_MAX_SPEC]; 2],
    pub n: [u16; 2],
    pub pend_pos: i64,
    pub pend_len: i32,
    pub pend_done: i32,
    pub pend_cls: i32,
    pub pend_held: bool,
    pub last_taken: bool,
    pub pend: [i32; RAD_SCHED_MAX_SPEC],
    pub proposed: i64,
    pub held: i64,
    pub held_drafts: i64,
    pub held_hits: i64,
}

impl Default for LookupSeq {
    fn default() -> Self {
        Self {
            started: false,
            s: [[0.0; RAD_SCHED_MAX_SPEC]; 2],
            n: [0; 2],
            pend_pos: -1,
            pend_len: 0,
            pend_done: 0,
            pend_cls: 0,
            pend_held: false,
            last_taken: false,
            pend: [0; RAD_SCHED_MAX_SPEC],
            proposed: 0,
            held: 0,
            held_drafts: 0,
            held_hits: 0,
        }
    }
}

/// Cost/benefit gate deciding whether a prompt-lookup proposal pays for its verify rows.
#[derive(Debug)]
pub struct LookupGate {
    max_depth: i32,
    alpha: f64,
    cost: StepCost,
    proposed: AtomicI64,
    held: AtomicI64,
    held_drafts: AtomicI64,
    held_hits: AtomicI64,
}

impl Default for LookupGate {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for LookupGate {
    fn clone(&self) -> Self {
        Self {
            max_depth: self.max_depth,
            alpha: self.alpha,
            cost: self.cost.clone(),
            proposed: AtomicI64::new(self.proposed.load(Ordering::Relaxed)),
            held: AtomicI64::new(self.held.load(Ordering::Relaxed)),
            held_drafts: AtomicI64::new(self.held_drafts.load(Ordering::Relaxed)),
            held_hits: AtomicI64::new(self.held_hits.load(Ordering::Relaxed)),
        }
    }
}

impl LookupGate {
    /// Minimum backward match length classified as long-match (`1`).
    pub const K_LONG_MATCH: i32 = 8;
    /// Prior survival probability per position for short matches.
    pub const K_PRIOR_SHORT: f64 = 0.0;
    /// Prior survival probability per position for long matches.
    pub const K_PRIOR_LONG: f64 = 0.8;
    /// Weight of the prior in equivalent evaluated proposals.
    pub const K_PRIOR_WEIGHT: f64 = 2.0;
    /// Half-life in proposals once the running mean yields to EMA.
    pub const K_HALF_LIFE: f64 = 8.0;
    /// Prior per-row cost slope for untimed row counts.
    pub const K_ROW_COST: f64 = 0.06;

    /// Creates an unconfigured `LookupGate` with the default `K_ROW_COST` prior.
    pub fn new() -> Self {
        Self {
            max_depth: 0,
            alpha: 0.0,
            cost: StepCost::new(Self::K_ROW_COST),
            proposed: AtomicI64::new(0),
            held: AtomicI64::new(0),
            held_drafts: AtomicI64::new(0),
            held_hits: AtomicI64::new(0),
        }
    }

    /// Configures the gate for `max_depth` and resets cost and counter state.
    pub fn configure(&mut self, max_depth: i32) {
        self.max_depth = max_depth.clamp(0, RAD_SCHED_MAX_SPEC as i32);
        self.alpha = 1.0 - (-1.0 / Self::K_HALF_LIFE).exp2();
        self.cost.reset(Self::K_ROW_COST);
        self.proposed.store(0, Ordering::Relaxed);
        self.held.store(0, Ordering::Relaxed);
        self.held_drafts.store(0, Ordering::Relaxed);
        self.held_hits.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn max_depth(&self) -> i32 {
        self.max_depth
    }

    /// Classifies a match length (`1` for long matches `>= K_LONG_MATCH`, `0` otherwise).
    #[inline]
    pub fn class_of(match_len: i32) -> i32 {
        if match_len >= Self::K_LONG_MATCH {
            1
        } else {
            0
        }
    }

    /// Initializes `q`'s class priors and clears pending state.
    pub fn start(&self, q: &mut LookupSeq) {
        for j in 0..RAD_SCHED_MAX_SPEC {
            q.s[0][j] = Self::K_PRIOR_SHORT as f32;
            q.s[1][j] = Self::K_PRIOR_LONG as f32;
        }
        q.n = [0, 0];
        q.pend_pos = -1;
        q.pend_len = 0;
        q.pend_done = 0;
        q.pend_cls = 0;
        q.pend_held = false;
        q.last_taken = false;
        q.proposed = 0;
        q.held = 0;
        q.held_drafts = 0;
        q.held_hits = 0;
        q.started = true;
    }

    /// Expected accepted drafts if the first `k` tokens of class `cls` are verified.
    pub fn expect(&self, q: &mut LookupSeq, mut cls: i32, mut k: i32) -> f64 {
        if !q.started {
            self.start(q);
        }
        if !(0..=1).contains(&cls) {
            cls = 0;
        }
        if k > RAD_SCHED_MAX_SPEC as i32 {
            k = RAD_SCHED_MAX_SPEC as i32;
        }
        if k <= 0 {
            return 0.0;
        }
        let mut e = 0.0f64;
        for j in 0..(k as usize) {
            e += q.s[cls as usize][j] as f64;
        }
        e
    }

    /// Offers a proposal of `n` tokens starting at sequence position `pos` for tracking.
    pub fn offer(&self, q: &mut LookupSeq, pos: i64, prop: &[i32], mut n: i32, match_len: i32) {
        if !q.started {
            self.start(q);
        }
        if n <= 0 || prop.is_empty() {
            return;
        }
        q.proposed += 1;
        self.proposed.fetch_add(1, Ordering::Relaxed);
        q.last_taken = false;
        if q.pend_pos >= 0 {
            return;
        }
        if n > RAD_SCHED_MAX_SPEC as i32 {
            n = RAD_SCHED_MAX_SPEC as i32;
        }
        let n_use = n.min(prop.len() as i32);
        q.pend_pos = pos;
        q.pend_len = n_use;
        q.pend_done = 0;
        q.pend_cls = Self::class_of(match_len);
        q.pend_held = false;
        q.last_taken = true;
        q.pend[..n_use as usize].copy_from_slice(&prop[..n_use as usize]);
    }

    /// Records that the last offered proposal was held back rather than verified.
    pub fn held(&self, q: &mut LookupSeq, n: i32) {
        if n <= 0 {
            return;
        }
        q.held += 1;
        q.held_drafts += n as i64;
        self.held.fetch_add(1, Ordering::Relaxed);
        self.held_drafts.fetch_add(n as i64, Ordering::Relaxed);
        if q.last_taken {
            q.pend_held = true;
        }
    }

    /// Folds a resolved proposal (`hits` matched out of `len`) into class `cls`.
    pub fn fold(&self, q: &mut LookupSeq, cls: i32, len: i32, hits: i32) {
        let c = if (0..=1).contains(&cls) {
            cls as usize
        } else {
            0
        };
        let w = f64::max(
            self.alpha,
            1.0 / (q.n[c] as f64 + Self::K_PRIOR_WEIGHT + 1.0),
        );
        for j in 0..len {
            let x = if j < hits { 1.0 } else { 0.0 };
            let sj = q.s[c][j as usize] as f64;
            q.s[c][j as usize] = (sj + w * (x - sj)) as f32;
        }
        if q.n[c] < u16::MAX {
            q.n[c] += 1;
        }
    }

    /// Compares the pending proposal against committed tokens in `seq` and folds once resolved.
    pub fn advance(&self, q: &mut LookupSeq, seq: &TokenSeq<'_>) {
        if !q.started || q.pend_pos < 0 {
            return;
        }
        let len = seq.size();
        while q.pend_done < q.pend_len && q.pend_pos + (q.pend_done as i64) < len {
            if seq.get(q.pend_pos + q.pend_done as i64) != q.pend[q.pend_done as usize] {
                break;
            }
            q.pend_done += 1;
        }
        let missed = q.pend_done < q.pend_len && q.pend_pos + (q.pend_done as i64) < len;
        if !missed && q.pend_done < q.pend_len {
            return;
        }
        self.fold(q, q.pend_cls, q.pend_len, q.pend_done);
        if q.pend_held {
            q.held_hits += q.pend_done as i64;
            self.held_hits
                .fetch_add(q.pend_done as i64, Ordering::Relaxed);
        }
        q.pend_pos = -1;
    }

    /// Returns `true` iff verifying `k` drafts with expected gain `gain` pays over `rows`.
    pub fn pays(&self, gain: f64, k: i32, mut rows: i64, mut tokens: f64) -> bool {
        if k <= 0 || !(gain > 0.0) {
            return false;
        }
        if rows < 1 {
            rows = 1;
        }
        if tokens < 1.0 {
            tokens = 1.0;
        }
        let t0 = self.step_cost(rows);
        let t1 = self.step_cost(rows + k as i64);
        gain * t0 > tokens * (t1 - t0)
    }

    /// Feeds a pure decode step measurement into the gate's `StepCost` model.
    #[inline]
    pub fn step_time(&mut self, rows: i64, ms: f64) {
        self.cost.sample(rows, ms);
    }

    /// Samples recorded at the bucket covering `rows`.
    #[inline]
    pub fn cost_samples(&self, rows: i64) -> i64 {
        self.cost.samples(rows)
    }

    /// Expected step wall time (or unitless prior) for `rows` query rows.
    #[inline]
    pub fn step_cost(&self, rows: i64) -> f64 {
        self.cost.cost(rows)
    }

    #[inline]
    pub fn proposed(&self) -> i64 {
        self.proposed.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn held_count(&self) -> i64 {
        self.held.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn held_drafts(&self) -> i64 {
        self.held_drafts.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn held_hits(&self) -> i64 {
        self.held_hits.load(Ordering::Relaxed)
    }
}

// ------------------------------------------------------------------ C ABI

#[no_mangle]
pub extern "C" fn rad_rust_lookup_new() -> *mut LookupGate {
    Box::into_raw(Box::new(LookupGate::new()))
}

/// # Safety
/// `g` must be null or returned by `rad_rust_lookup_new` / `rad_rust_lookup_clone`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_free(g: *mut LookupGate) {
    if !g.is_null() {
        drop(Box::from_raw(g));
    }
}

/// # Safety
/// `g` must be null or a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_clone(g: *const LookupGate) -> *mut LookupGate {
    if g.is_null() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new((*g).clone()))
}

/// # Safety
/// `g` must be a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_configure(g: *mut LookupGate, max_depth: i32) {
    if let Some(gate) = g.as_mut() {
        gate.configure(max_depth);
    }
}

/// # Safety
/// `g` must be null or a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_max_depth(g: *const LookupGate) -> i32 {
    g.as_ref().map_or(0, LookupGate::max_depth)
}

/// # Safety
/// `g` and `q` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_expect(
    g: *const LookupGate,
    q: *mut LookupSeq,
    cls: i32,
    k: i32,
) -> f64 {
    match (g.as_ref(), q.as_mut()) {
        (Some(gate), Some(seq)) => gate.expect(seq, cls, k),
        _ => 0.0,
    }
}

/// # Safety
/// `g` and `q` must be valid; `prop` must point to `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_offer(
    g: *const LookupGate,
    q: *mut LookupSeq,
    pos: i64,
    prop: *const i32,
    n: i32,
    match_len: i32,
) {
    let (Some(gate), Some(seq)) = (g.as_ref(), q.as_mut()) else {
        return;
    };
    let prop_slice = if n <= 0 || prop.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(prop, n as usize)
    };
    gate.offer(seq, pos, prop_slice, n, match_len);
}

/// # Safety
/// `g` and `q` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_held(g: *const LookupGate, q: *mut LookupSeq, n: i32) {
    if let (Some(gate), Some(seq)) = (g.as_ref(), q.as_mut()) {
        gate.held(seq, n);
    }
}

/// # Safety
/// `g` and `q` must be valid; `a` (`na`) and `b` (`nb`) must be valid slices when non-empty.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_advance(
    g: *const LookupGate,
    q: *mut LookupSeq,
    a: *const i32,
    na: i64,
    b: *const i32,
    nb: i64,
) {
    let (Some(gate), Some(seq)) = (g.as_ref(), q.as_mut()) else {
        return;
    };
    let sa = if na > 0 && !a.is_null() {
        std::slice::from_raw_parts(a, na as usize)
    } else {
        &[]
    };
    let sb = if nb > 0 && !b.is_null() {
        std::slice::from_raw_parts(b, nb as usize)
    } else {
        &[]
    };
    gate.advance(seq, &TokenSeq::new(sa, sb));
}

/// # Safety
/// `g` must be null or a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_pays(
    g: *const LookupGate,
    gain: f64,
    k: i32,
    rows: i64,
    tokens: f64,
) -> bool {
    g.as_ref().is_some_and(|gate| gate.pays(gain, k, rows, tokens))
}

/// # Safety
/// `g` must be a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_step_time(g: *mut LookupGate, rows: i64, ms: f64) {
    if let Some(gate) = g.as_mut() {
        gate.step_time(rows, ms);
    }
}

/// # Safety
/// `g` must be null or a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_step_cost(g: *const LookupGate, rows: i64) -> f64 {
    g.as_ref().map_or(0.0, |gate| gate.step_cost(rows))
}

/// # Safety
/// `g` must be null or a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_cost_samples(g: *const LookupGate, rows: i64) -> i64 {
    g.as_ref().map_or(0, |gate| gate.cost_samples(rows))
}

/// # Safety
/// `g` must be null or a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_proposed(g: *const LookupGate) -> i64 {
    g.as_ref().map_or(0, LookupGate::proposed)
}

/// # Safety
/// `g` must be null or a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_held_count(g: *const LookupGate) -> i64 {
    g.as_ref().map_or(0, LookupGate::held_count)
}

/// # Safety
/// `g` must be null or a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_held_drafts(g: *const LookupGate) -> i64 {
    g.as_ref().map_or(0, LookupGate::held_drafts)
}

/// # Safety
/// `g` must be null or a valid `LookupGate` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_lookup_held_hits(g: *const LookupGate) -> i64 {
    g.as_ref().map_or(0, LookupGate::held_hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_and_priors_match_cpp() {
        assert_eq!(LookupGate::K_LONG_MATCH, 8);
        assert_eq!(LookupGate::K_PRIOR_SHORT, 0.0);
        assert!((LookupGate::K_PRIOR_LONG - 0.8).abs() < 1e-12);
        assert_eq!(LookupGate::K_PRIOR_WEIGHT, 2.0);
        assert_eq!(LookupGate::K_HALF_LIFE, 8.0);
        assert!((LookupGate::K_ROW_COST - 0.06).abs() < 1e-12);

        let mut gate = LookupGate::new();
        gate.configure(4);
        assert_eq!(gate.max_depth(), 4);
        let mut seq = LookupSeq::default();
        // Short class starts at 0.0; long class starts at 0.8 per position
        assert!((gate.expect(&mut seq, 0, 4) - 0.0).abs() < 1e-6);
        assert!((gate.expect(&mut seq, 1, 4) - 4.0 * 0.8_f32 as f64).abs() < 1e-6);
        assert_eq!(LookupGate::class_of(7), 0);
        assert_eq!(LookupGate::class_of(8), 1);
    }

    #[test]
    fn pays_and_held_advance_learning() {
        let mut gate = LookupGate::new();
        gate.configure(4);
        // Untimed prior at row_cost=0.06: T(1)=1.0, T(5)=1.24 -> 1 * 0.24 = 0.24
        assert!(!gate.pays(0.24, 4, 1, 1.0));
        assert!(gate.pays(0.25, 4, 1, 1.0));

        // Sample real timings: T(1) = 10.0 ms, T(5) = 12.0 ms -> gain > 0.20 pays
        gate.step_time(1, 10.0);
        gate.step_time(5, 12.0);
        assert_eq!(gate.cost_samples(1), 1);
        assert!((gate.step_cost(1) - 10.0).abs() < 1e-12);
        assert!(gate.pays(0.21, 4, 1, 1.0));
        assert!(!gate.pays(0.19, 4, 1, 1.0));

        // Held proposal learns from committed tokens in advance()
        let mut q = LookupSeq::default();
        let prop = [100, 200, 300];
        gate.offer(&mut q, 2, &prop, 3, 2);
        gate.held(&mut q, 3);
        assert_eq!(gate.proposed(), 1);
        assert_eq!(gate.held_count(), 1);
        assert_eq!(gate.held_drafts(), 3);

        // Partial commit: matches first 2, still pending
        let a_part = [1, 2, 100, 200];
        gate.advance(&mut q, &TokenSeq::from_slice(&a_part));
        assert_eq!(q.pend_pos, 2);
        assert_eq!(q.pend_done, 2);

        // Mismatch on 3rd token resolves and folds (hits=2, len=3, w=1/(0+2+1)=1/3)
        let a_full = [1, 2, 100, 200, 999];
        gate.advance(&mut q, &TokenSeq::from_slice(&a_full));
        assert_eq!(q.pend_pos, -1);
        assert_eq!(gate.held_hits(), 2);
        assert_eq!(q.held_hits, 2);
        // s[0][0] = 1/3, s[0][1] = 1/3, s[0][2] = 0 -> expect(3) = 2/3
        assert!((gate.expect(&mut q, 0, 3) - (2.0 / 3.0)).abs() < 1e-5);
    }
}
