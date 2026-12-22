//! Speculative draft-depth controller mirroring `core/sched/draft.h` and `core/sched/draft.cpp`.

use std::sync::OnceLock;

use rad_core::{RAD_E_INVAL, RAD_OK};

use crate::step_cost::StepCost;

/// Cached `RADIANCE_SPEC_MONO_SURV` check (default `false`; conditional `a[j]` product is
/// already monotonically non-increasing in Radiance; `"1"` or `"true"` enables strict cap).
static MONO_SURV: OnceLock<bool> = OnceLock::new();

#[inline]
fn mono_surv_enabled() -> bool {
    *MONO_SURV.get_or_init(|| match std::env::var("RADIANCE_SPEC_MONO_SURV") {
        Ok(v) => {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true")
        }
        Err(_) => false,
    })
}

/// Maximum verify-step speculative window (`libr4d` decode kernel band = 64 query rows).
pub const RAD_SCHED_MAX_SPEC: usize = 64;

const K_PRIOR_WEIGHT: f64 = 4.0;

#[inline]
fn settle_weight(h: f64, n: i64) -> f64 {
    f64::max(1.0 - (-1.0 / h).exp2(), 1.0 / (n + 1) as f64)
}

/// Per-sequence adaptive state: conditional acceptance estimates and current stop depth.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct DraftAdapt {
    /// Sequence stop depth (`0` means not started yet).
    pub depth: i32,
    /// Verifies elapsed since `depth` last moved.
    pub held: i32,
    /// Conditional acceptance estimate at each draft position.
    pub a: [f32; RAD_SCHED_MAX_SPEC],
    /// Number of verifies that evaluated each position (saturating at `u16::MAX`).
    pub n: [u16; RAD_SCHED_MAX_SPEC],
}

impl Default for DraftAdapt {
    fn default() -> Self {
        Self {
            depth: 0,
            held: 0,
            a: [0.0; RAD_SCHED_MAX_SPEC],
            n: [0; RAD_SCHED_MAX_SPEC],
        }
    }
}

/// Configuration parameters for `DraftController`, matching `rad::DraftController::Params`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DraftParams {
    pub max_depth: i32,
    pub head_depth: i32,
    pub adapt: bool,
    pub depth0: bool,
    pub probe_every: i32,
    pub backoff: i32,
}

/// Static and adaptive speculative draft-depth controller (including depth-0 switching).
#[derive(Debug, Clone)]
pub struct DraftController {
    p: DraftParams,
    tot_drafted: i64,
    tot_accepted: i64,
    reach: [i64; RAD_SCHED_MAX_SPEC],
    hit: [i64; RAD_SCHED_MAX_SPEC],
    seen: i32,

    adapt: bool,
    alpha: f64,
    by_depth: [i64; RAD_SCHED_MAX_SPEC + 1],
    step_d: i32,
    step_w: i32,
    step_held: i32,

    prior: [f32; RAD_SCHED_MAX_SPEC],
    prior_n: i64,
    bucket_prior: [[f32; RAD_SCHED_MAX_SPEC]; Self::K_CTX_BUCKETS],
    bucket_prior_n: [i64; Self::K_CTX_BUCKETS],

    cost: StepCost,
    timed: i64,

    depth0: bool,
    probe_every: i32,
    zero: bool,
    zero_held: i32,
    probe_left: i32,
    probe_d: i32,
    since_probe: i32,
    zero_run: i32,
    backoff_max: i32,
    backoff_k: i32,
    cycles: i64,

    plain: StepCost,
    plain_n: [i64; Self::K_COST_CLASSES],
    plain_at: [i64; Self::K_COST_CLASSES],
    plain_probe_at: i64,

    dn: [i64; Self::K_COST_CLASSES],
    dtok: [f64; Self::K_COST_CLASSES],
    dms: [f64; Self::K_COST_CLASSES],
    dtn: [i64; Self::K_COST_CLASSES],
    n_zero: i64,
    n_probe: i64,
    n_zero_moves: i64,
}

impl Default for DraftController {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftController {
    pub const K_HYST: f64 = 0.02;
    pub const K_HOLD: i32 = 8;
    pub const K_HALF_LIFE: f64 = 16.0;
    pub const K_PRIOR: f64 = 0.8;
    pub const K_PRIOR_MIN_SEQS: i64 = 4;
    pub const K_PRIOR_HALF_LIFE_SEQS: f64 = 32.0;
    /// Context-length EMA buckets: `<8K`, `8-32K`, `32-128K`, `>=128K`.
    pub const K_CTX_BUCKETS: usize = 4;
    pub const K_MIN_DEPTH: i32 = 1;
    pub const K_DRAFT_MIN_CHANCE: f64 = 0.1;
    pub const K_ROW_COST: f64 = 0.12;
    pub const K_COST_CLASSES: usize = 5;
    pub const K_PROBE_EVERY: i32 = 16;
    pub const K_PROBE_STEPS: i32 = 2;
    pub const K_PLAIN_STALE: i32 = 16;
    pub const K_PLAIN_WARM: i32 = 2;
    pub const K_BACKOFF_MAX: i32 = 8;

    /// Creates an unconfigured `DraftController` with zeroed state.
    pub fn new() -> Self {
        Self {
            p: DraftParams::default(),
            tot_drafted: 0,
            tot_accepted: 0,
            reach: [0; RAD_SCHED_MAX_SPEC],
            hit: [0; RAD_SCHED_MAX_SPEC],
            seen: 0,
            adapt: false,
            alpha: 0.0,
            by_depth: [0; RAD_SCHED_MAX_SPEC + 1],
            step_d: 0,
            step_w: 0,
            step_held: 0,
            prior: [0.0; RAD_SCHED_MAX_SPEC],
            prior_n: 0,
            bucket_prior: [[0.0; RAD_SCHED_MAX_SPEC]; Self::K_CTX_BUCKETS],
            bucket_prior_n: [0; Self::K_CTX_BUCKETS],
            cost: StepCost::new(Self::K_ROW_COST),
            timed: 0,
            depth0: false,
            probe_every: Self::K_PROBE_EVERY,
            zero: false,
            zero_held: 0,
            probe_left: 0,
            probe_d: 0,
            since_probe: 0,
            zero_run: 0,
            backoff_max: 0,
            backoff_k: 0,
            cycles: 0,
            plain: StepCost::new(Self::K_ROW_COST),
            plain_n: [0; Self::K_COST_CLASSES],
            plain_at: [0; Self::K_COST_CLASSES],
            plain_probe_at: 0,
            dn: [0; Self::K_COST_CLASSES],
            dtok: [0.0; Self::K_COST_CLASSES],
            dms: [0.0; Self::K_COST_CLASSES],
            dtn: [0; Self::K_COST_CLASSES],
            n_zero: 0,
            n_probe: 0,
            n_zero_moves: 0,
        }
    }

    /// Configures the controller from `p`. Returns `RAD_OK` or `RAD_E_INVAL`.
    pub fn configure(&mut self, p: DraftParams) -> i32 {
        if p.max_depth < 0 || p.max_depth > RAD_SCHED_MAX_SPEC as i32 {
            return RAD_E_INVAL;
        }
        self.p = p;
        self.tot_drafted = 0;
        self.tot_accepted = 0;
        self.reach.fill(0);
        self.hit.fill(0);
        self.seen = 0;

        self.adapt = p.adapt && p.max_depth > 0;
        self.alpha = 1.0 - (-1.0 / Self::K_HALF_LIFE).exp2();
        self.step_d = 0;
        self.step_w = 0;
        self.step_held = 0;
        self.prior_n = 0;
        self.prior.fill(0.0);
        self.bucket_prior_n.fill(0);
        for bp in &mut self.bucket_prior {
            bp.fill(0.0);
        }
        self.by_depth.fill(0);
        self.cost.reset(Self::K_ROW_COST);
        self.timed = 0;

        self.depth0 = p.depth0;
        self.probe_every = if p.probe_every > 0 {
            p.probe_every
        } else {
            Self::K_PROBE_EVERY
        };
        self.zero = false;
        self.zero_held = Self::K_HOLD;
        self.probe_left = 0;
        self.probe_d = 0;
        self.since_probe = 0;
        self.zero_run = 0;
        self.cycles = 0;
        self.plain.reset(Self::K_ROW_COST);
        self.plain_n.fill(0);
        self.plain_at.fill(0);
        self.dn.fill(0);
        self.dtn.fill(0);
        self.dtok.fill(0.0);
        self.dms.fill(0.0);
        self.plain_probe_at = -(RAD_SCHED_MAX_SPEC as i64) * 4096;
        self.n_zero = 0;
        self.n_probe = 0;
        self.n_zero_moves = 0;
        self.set_backoff(p.backoff);
        RAD_OK
    }

    #[inline]
    pub fn params(&self) -> &DraftParams {
        &self.p
    }

    #[inline]
    pub fn next_depth(&self) -> i32 {
        if self.p.head_depth > 0 {
            self.p.head_depth
        } else {
            self.p.max_depth
        }
    }

    #[inline]
    pub fn adaptive(&self) -> bool {
        self.adapt
    }

    #[inline]
    pub fn depth0(&self) -> bool {
        self.depth0
    }

    pub fn set_depth0(&mut self, on: bool) {
        if on && !self.depth0 {
            self.zero_held = Self::K_HOLD;
        }
        self.depth0 = on;
        if !on {
            self.zero = false;
            self.probe_left = 0;
            self.since_probe = 0;
            self.backoff_k = 0;
        }
    }

    #[inline]
    pub fn probe_every(&self) -> i32 {
        self.probe_every
    }

    #[inline]
    pub fn set_probe_every(&mut self, n: i32) {
        self.probe_every = if n > 0 { n } else { Self::K_PROBE_EVERY };
    }

    #[inline]
    pub fn backoff(&self) -> i32 {
        self.backoff_max
    }

    #[inline]
    pub fn set_backoff(&mut self, n: i32) {
        self.backoff_max = n.clamp(0, Self::K_BACKOFF_MAX);
        self.backoff_k = 0;
    }

    #[inline]
    pub fn backoff_k(&self) -> i32 {
        self.backoff_k
    }

    #[inline]
    pub fn probe_interval(&self) -> i32 {
        if self.backoff_k <= 0 {
            return self.probe_every;
        }
        let p = (self.probe_every as i64) << self.backoff_k;
        p.min(4096) as i32
    }

    #[inline]
    fn zero_now(&self) -> bool {
        self.adapt
            && self.depth0
            && if self.probe_left > 0 {
                self.probe_d == 0
            } else {
                self.zero
            }
    }

    #[inline]
    pub fn head_runs(&self) -> bool {
        self.p.max_depth > 0 && !self.zero_now()
    }

    #[inline]
    pub fn zero_cycles(&self) -> i64 {
        self.n_zero
    }

    #[inline]
    pub fn probe_cycles(&self) -> i64 {
        self.n_probe
    }

    #[inline]
    pub fn zero_moves(&self) -> i64 {
        self.n_zero_moves
    }

    /// Deepest draft position whose cumulative emission probability is at least `K_DRAFT_MIN_CHANCE`.
    pub fn stop_of(&self, a: &[f32]) -> i32 {
        let mut p = 1.0f64;
        let mut d = 0i32;
        let limit = (self.p.max_depth.max(0) as usize).min(a.len());
        while (d as usize) < limit {
            p *= a[d as usize] as f64;
            if p < Self::K_DRAFT_MIN_CHANCE {
                break;
            }
            d += 1;
        }
        d.max(Self::K_MIN_DEPTH)
    }

    /// Maps a sequence context length (tokens) to one of four EMA buckets:
    /// `0: <8K`, `1: 8-32K`, `2: 32-128K`, `3: >=128K`.
    #[inline]
    pub fn ctx_bucket(ctx_len: usize) -> usize {
        if ctx_len < 8_192 {
            0
        } else if ctx_len < 32_768 {
            1
        } else if ctx_len < 131_072 {
            2
        } else {
            3
        }
    }

    /// Number of retired sequences folded into context-length bucket `bucket`.
    #[inline]
    pub fn bucket_samples(&self, bucket: usize) -> i64 {
        self.bucket_prior_n.get(bucket).copied().unwrap_or(0)
    }

    /// Prior acceptance probability for position `j` given to newly started sequences.
    #[inline]
    pub fn prior_at(&self, j: i32) -> f64 {
        if j < 0 || j >= RAD_SCHED_MAX_SPEC as i32 {
            return 0.0;
        }
        if self.prior_n >= Self::K_PRIOR_MIN_SEQS {
            self.prior[j as usize] as f64
        } else {
            Self::K_PRIOR
        }
    }

    /// Prior acceptance probability for position `j` in `ctx_len`'s bucket, falling back to the
    /// global prior until that bucket reaches `K_PRIOR_MIN_SEQS`.
    #[inline]
    pub fn prior_at_ctx(&self, j: i32, ctx_len: usize) -> f64 {
        if j < 0 || j >= RAD_SCHED_MAX_SPEC as i32 {
            return 0.0;
        }
        let b = Self::ctx_bucket(ctx_len);
        if self.bucket_prior_n[b] >= Self::K_PRIOR_MIN_SEQS {
            self.bucket_prior[b][j as usize] as f64
        } else {
            self.prior_at(j)
        }
    }

    /// Initializes a sequence's adaptive state from the current global prior.
    pub fn start(&self, s: &mut DraftAdapt) {
        let max_d = self.p.max_depth.max(0) as usize;
        for j in 0..max_d {
            s.a[j] = self.prior_at(j as i32) as f32;
            s.n[j] = 0;
        }
        s.depth = self.stop_of(&s.a);
        s.held = 0;
    }

    /// Initializes a sequence's adaptive state from `ctx_len`'s EMA bucket prior.
    pub fn start_for_ctx(&self, s: &mut DraftAdapt, ctx_len: usize) {
        let max_d = self.p.max_depth.max(0) as usize;
        for j in 0..max_d {
            s.a[j] = self.prior_at_ctx(j as i32, ctx_len) as f32;
            s.n[j] = 0;
        }
        s.depth = self.stop_of(&s.a);
        s.held = 0;
    }

    /// Folds a finished sequence's estimate into the prior for future sequences.
    pub fn adapt_retire(&mut self, s: &DraftAdapt) {
        if !self.adapt || s.depth <= 0 || (s.n[0] as f64) < Self::K_HALF_LIFE {
            return;
        }
        let w = settle_weight(Self::K_PRIOR_HALF_LIFE_SEQS, self.prior_n);
        for j in 0..(self.p.max_depth.max(0) as usize) {
            self.prior[j] = if self.prior_n != 0 {
                (self.prior[j] as f64 + w * (s.a[j] as f64 - self.prior[j] as f64)) as f32
            } else {
                s.a[j]
            };
        }
        self.prior_n += 1;
    }

    /// Folds a finished sequence's estimate into both the global prior and `ctx_len`'s bucket.
    pub fn adapt_retire_ctx(&mut self, s: &DraftAdapt, ctx_len: usize) {
        if !self.adapt || s.depth <= 0 || (s.n[0] as f64) < Self::K_HALF_LIFE {
            return;
        }
        self.adapt_retire(s);
        let b = Self::ctx_bucket(ctx_len);
        let w = settle_weight(Self::K_PRIOR_HALF_LIFE_SEQS, self.bucket_prior_n[b]);
        for j in 0..(self.p.max_depth.max(0) as usize) {
            self.bucket_prior[b][j] = if self.bucket_prior_n[b] != 0 {
                (self.bucket_prior[b][j] as f64
                    + w * (s.a[j] as f64 - self.bucket_prior[b][j] as f64)) as f32
            } else {
                s.a[j]
            };
        }
        self.bucket_prior_n[b] += 1;
    }

    /// Expected tokens emitted by a verify of `d` drafts, including the verified token itself.
    pub fn yield_of(&self, s: &DraftAdapt, mut d: i32) -> f64 {
        if d > self.p.max_depth {
            d = self.p.max_depth;
        }
        let mut e = 1.0f64;
        let mut run = 1.0f64;
        for k in 1..=d {
            run *= s.a[(k - 1) as usize] as f64;
            e += run;
        }
        e
    }

    /// Sequence window `min(D, s.depth)` without starting an uninitialized sequence (`0` if unstarted).
    pub fn window_of(&self, s: &DraftAdapt) -> i32 {
        if !self.adapt {
            return self.p.max_depth;
        }
        if s.depth <= 0 || self.zero_now() {
            return 0;
        }
        let d = self.step_depth();
        let cap_d = if d > 0 { d } else { self.p.max_depth };
        s.depth.min(cap_d)
    }

    /// Sequence window `min(D, s.depth)`, starting `s` on first ask.
    pub fn window_for(&self, s: &mut DraftAdapt) -> i32 {
        if !self.adapt {
            return self.next_depth();
        }
        if s.depth <= 0 {
            self.start(s);
        }
        self.window_of(s)
    }

    /// Sequence window `min(D, s.depth)`, starting `s` from `ctx_len`'s bucket prior on first ask.
    pub fn window_for_ctx(&self, s: &mut DraftAdapt, ctx_len: usize) -> i32 {
        if !self.adapt {
            return self.next_depth();
        }
        if s.depth <= 0 {
            self.start_for_ctx(s, ctx_len);
        }
        self.window_of(s)
    }

    /// Updates a sequence's conditional acceptance estimates and stop depth from a verify outcome.
    pub fn adapt_observe(&self, s: &mut DraftAdapt, drafted: i32, accepted: i32) -> i32 {
        self.adapt_observe_with_mono(s, drafted, accepted, mono_surv_enabled())
    }

    /// Updates a sequence's conditional acceptance estimates with explicit monotonic survival floor control.
    pub fn adapt_observe_with_mono(
        &self,
        s: &mut DraftAdapt,
        mut drafted: i32,
        mut accepted: i32,
        mono_surv: bool,
    ) -> i32 {
        if !self.adapt {
            return self.p.max_depth;
        }
        if s.depth <= 0 {
            self.start(s);
        }
        if drafted <= 0 {
            return s.depth;
        }
        let cap_d = self.p.max_depth;
        if drafted > cap_d {
            drafted = cap_d;
        }
        if accepted < 0 {
            accepted = 0;
        }
        if accepted > drafted {
            accepted = drafted;
        }

        let last = if accepted < drafted {
            accepted
        } else {
            drafted - 1
        };
        for j in 0..=(last as usize) {
            let w = f64::max(self.alpha, 1.0 / (s.n[j] as f64 + K_PRIOR_WEIGHT + 1.0));
            let x = if (j as i32) < accepted { 1.0 } else { 0.0 };
            let aj = s.a[j] as f64;
            s.a[j] = (aj + w * (x - aj)) as f32;
            if s.n[j] < u16::MAX {
                s.n[j] += 1;
            }
        }

        let edge = s.a[(drafted - 1) as usize] as f64;
        for j in (drafted as usize)..(cap_d as usize) {
            let aj = s.a[j] as f64;
            s.a[j] = (aj + self.alpha * (edge - aj)) as f32;
        }
        if mono_surv {
            for j in 1..(cap_d as usize) {
                if s.a[j] > s.a[j - 1] {
                    s.a[j] = s.a[j - 1];
                }
            }
        }

        if s.held < i32::MAX {
            s.held += 1;
        }
        if s.held < Self::K_HOLD {
            return s.depth;
        }
        let d = self.stop_of(&s.a);
        if d != s.depth {
            s.depth = d;
            s.held = 0;
        }
        s.depth
    }

    /// Chooses step depth `D` for the next step across `seq` drafting sequences and `n_rows` total decode rows.
    pub fn plan_step(&mut self, seq: &mut [&mut DraftAdapt], n_rows: i32) -> i32 {
        let n_seq = seq.len() as i32;
        if !self.adapt || n_seq <= 0 {
            return self.step_d;
        }
        let n_rows = n_rows.max(n_seq);
        let m = self.p.max_depth;

        let mut tok = [0.0f64; RAD_SCHED_MAX_SPEC + 1];
        let mut drafts = [0i32; RAD_SCHED_MAX_SPEC + 1];
        let mut top = Self::K_MIN_DEPTH;
        for s in seq.iter_mut() {
            if s.depth <= 0 {
                self.start(s);
            }
            if s.depth > top {
                top = s.depth;
            }
            let mut e = 1.0f64;
            let mut run = 1.0f64;
            for d in 1..=(m as usize) {
                if (d as i32) <= s.depth {
                    run *= s.a[d - 1] as f64;
                    e += run;
                }
                tok[d] += e;
                drafts[d] += (d as i32).min(s.depth);
            }
        }
        let plain = (n_rows - n_seq) as f64;
        if top > m {
            top = m;
        }

        let cost = &self.cost;
        let gain = |d: i32| -> f64 {
            (tok[d as usize] + plain) / cost.cost((n_rows + drafts[d as usize]) as i64)
        };

        let mut best = Self::K_MIN_DEPTH;
        let mut best_g = -1.0f64;
        for d in Self::K_MIN_DEPTH..=top {
            let g = gain(d);
            if g > best_g {
                best_g = g;
                best = d;
            }
        }

        if self.step_d <= 0 {
            self.step_d = best;
            self.step_held = 0;
        } else {
            if self.step_held < i32::MAX {
                self.step_held += 1;
            }
            let cur = self.step_d.min(top);
            let cur_g = gain(cur);
            if best != cur
                && self.step_held >= Self::K_HOLD
                && best_g > cur_g * (1.0 + Self::K_HYST)
            {
                self.step_d = best;
                self.step_held = 0;
            }
        }
        self.step_w = self.step_d.min(top);
        if self.depth0 {
            self.plan_zero(&tok, &drafts, plain, n_rows);
            self.zero_run = if self.zero_now() {
                if self.zero_run < i32::MAX {
                    self.zero_run + 1
                } else {
                    self.zero_run
                }
            } else {
                0
            };
        }
        self.step_depth()
    }

    fn plan_zero(
        &mut self,
        tok: &[f64; RAD_SCHED_MAX_SPEC + 1],
        drafts: &[i32; RAD_SCHED_MAX_SPEC + 1],
        plain: f64,
        n_rows: i32,
    ) {
        self.cycles += 1;
        if self.zero_held < i32::MAX {
            self.zero_held += 1;
        }
        let c = Self::cost_class(n_rows);
        let dd = if self.step_w > 0 {
            self.step_w
        } else {
            Self::K_MIN_DEPTH
        };

        let mut probed = false;
        if self.probe_left > 0 {
            self.probe_left -= 1;
            if self.probe_left > 0 {
                if self.probe_d > 0 {
                    self.probe_d = dd;
                }
                self.n_probe += 1;
                return;
            }
            probed = self.probe_d > 0;
        }

        let measured = self.plain_n[c] > 0 && self.timed > 0;
        let mut moved = false;
        if measured {
            let mut g_d =
                (tok[dd as usize] + plain) / self.step_cost(n_rows + drafts[dd as usize]);
            if self.dtn[c] >= StepCost::K_CLIP_AFTER && self.dms[c] > 0.0 {
                g_d = f64::min(g_d, self.dtok[c] / self.dms[c]);
            }
            let g_0 = (n_rows as f64) / self.plain.cost(n_rows as i64);
            let want = if self.zero {
                !(g_d > g_0 * (1.0 + Self::K_HYST))
            } else {
                g_0 > g_d * (1.0 + Self::K_HYST)
            };
            if want != self.zero && self.zero_held >= Self::K_HOLD {
                self.zero = want;
                self.zero_held = 0;
                self.since_probe = 0;
                self.n_zero_moves += 1;
                self.backoff_k = 0;
                moved = true;
            }
        }
        if probed && !moved && self.zero && self.backoff_k < self.backoff_max {
            self.backoff_k += 1;
        }

        if self.zero {
            self.since_probe += 1;
            if self.since_probe >= self.probe_interval() {
                self.since_probe = 0;
                self.probe_d = dd;
                self.probe_left = Self::K_PROBE_STEPS;
                self.n_probe += 1;
                return;
            }
            self.n_zero += 1;
            return;
        }

        let stale = self.plain_n[c] <= 0
            || self.cycles - self.plain_at[c]
                > (Self::K_PLAIN_STALE as i64) * (self.probe_every as i64);
        if stale
            && self.dn[c] >= StepCost::K_CLIP_AFTER
            && self.cycles - self.plain_probe_at >= self.probe_every as i64
        {
            self.plain_probe_at = self.cycles;
            self.probe_d = 0;
            self.probe_left = 1 + Self::K_PLAIN_WARM + if self.plain_n[c] > 0 { 1 } else { 3 };
            self.n_probe += 1;
        }
    }

    #[inline]
    pub fn step_depth(&self) -> i32 {
        if self.zero_now() {
            return 0;
        }
        if self.probe_left > 0 && self.probe_d > 0 {
            self.probe_d
        } else {
            self.step_d
        }
    }

    #[inline]
    pub fn step_window(&self) -> i32 {
        if self.zero_now() {
            return 0;
        }
        if self.adapt && self.step_w > 0 {
            self.step_w
        } else {
            self.p.max_depth
        }
    }

    /// Records a drafting decode step taking `ms` for `q_rows` query rows.
    pub fn step_time(&mut self, q_rows: i32, ms: f64, n_rows: i32, tokens: f64) {
        if !self.adapt {
            return;
        }
        self.cost.sample(q_rows as i64, ms);
        if q_rows < 1 || !(ms > 0.0) || !ms.is_finite() {
            return;
        }
        self.timed += 1;
        if n_rows < 1 {
            return;
        }
        let c = Self::cost_class(n_rows);
        self.dn[c] += 1;
        if tokens > 0.0 && tokens.is_finite() {
            let mut t = ms;
            if self.dtn[c] >= StepCost::K_CLIP_AFTER && t > StepCost::K_OUTLIER * self.dms[c] {
                t = StepCost::K_OUTLIER * self.dms[c];
            }
            let w = settle_weight(StepCost::K_HALF_LIFE, self.dtn[c]);
            self.dtok[c] = if self.dtn[c] != 0 {
                self.dtok[c] + w * (tokens - self.dtok[c])
            } else {
                tokens
            };
            self.dms[c] = if self.dtn[c] != 0 {
                self.dms[c] + w * (t - self.dms[c])
            } else {
                t
            };
            self.dtn[c] += 1;
        }
    }

    /// Records a plain decode step at `D = 0` of `n_rows` decode rows taking `ms`.
    pub fn plain_time(&mut self, n_rows: i32, ms: f64) {
        if !self.adapt || !self.depth0 || n_rows < 1 || !(ms > 0.0) || !ms.is_finite() {
            return;
        }
        if self.zero_run <= 1 + Self::K_PLAIN_WARM {
            return;
        }
        let c = Self::cost_class(n_rows);
        self.plain.sample(n_rows as i64, ms);
        self.plain_n[c] += 1;
        self.plain_at[c] = self.cycles;
    }

    #[inline]
    pub fn plain_samples(&self, n_rows: i32) -> i64 {
        if n_rows >= 1 {
            self.plain.samples(n_rows as i64)
        } else {
            0
        }
    }

    #[inline]
    pub fn step_cost(&self, q_rows: i32) -> f64 {
        self.cost.cost(q_rows as i64)
    }

    #[inline]
    pub fn cost_samples(&self, q_rows: i32) -> i64 {
        if q_rows >= 1 {
            self.cost.samples(q_rows as i64)
        } else {
            0
        }
    }

    #[inline]
    pub fn verified_at(&self, d: i32) -> i64 {
        if (0..=RAD_SCHED_MAX_SPEC as i32).contains(&d) {
            self.by_depth[d as usize]
        } else {
            0
        }
    }

    /// Records cumulative and per-position verify metrics for `drafted` proposed, `accepted` taken.
    pub fn observe(&mut self, mut drafted: i32, mut accepted: i32) {
        if drafted <= 0 {
            return;
        }
        if drafted > RAD_SCHED_MAX_SPEC as i32 {
            drafted = RAD_SCHED_MAX_SPEC as i32;
        }
        if accepted < 0 {
            accepted = 0;
        }
        if accepted > drafted {
            accepted = drafted;
        }
        self.tot_drafted += drafted as i64;
        self.tot_accepted += accepted as i64;
        let last = if accepted < drafted {
            accepted
        } else {
            drafted - 1
        };
        for j in 0..=(last as usize) {
            self.reach[j] += 1;
            if (j as i32) < accepted {
                self.hit[j] += 1;
            }
        }
        if drafted > self.seen {
            self.seen = drafted;
        }
        if self.adapt {
            self.by_depth[drafted as usize] += 1;
        }
    }

    #[inline]
    pub fn drafted(&self) -> i64 {
        self.tot_drafted
    }

    #[inline]
    pub fn accepted(&self) -> i64 {
        self.tot_accepted
    }

    #[inline]
    pub fn acceptance(&self) -> f32 {
        if self.tot_drafted != 0 {
            (self.tot_accepted as f64 / self.tot_drafted as f64) as f32
        } else {
            0.0
        }
    }

    #[inline]
    pub fn reached(&self, j: i32) -> i64 {
        if (0..RAD_SCHED_MAX_SPEC as i32).contains(&j) {
            self.reach[j as usize]
        } else {
            0
        }
    }

    #[inline]
    pub fn hits(&self, j: i32) -> i64 {
        if (0..RAD_SCHED_MAX_SPEC as i32).contains(&j) {
            self.hit[j as usize]
        } else {
            0
        }
    }

    #[inline]
    pub fn depth_seen(&self) -> i32 {
        self.seen
    }

    #[inline]
    fn cost_class(n_rows: i32) -> usize {
        let mut c = 0usize;
        let mut r = n_rows;
        while r > 1 && c < Self::K_COST_CLASSES - 1 {
            r >>= 1;
            c += 1;
        }
        c
    }
}

// ------------------------------------------------------------------ C ABI

#[no_mangle]
pub extern "C" fn rad_rust_draft_new() -> *mut DraftController {
    Box::into_raw(Box::new(DraftController::new()))
}

/// # Safety
/// `dc` must be null or returned by `rad_rust_draft_new` / `rad_rust_draft_clone`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_free(dc: *mut DraftController) {
    if !dc.is_null() {
        drop(Box::from_raw(dc));
    }
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_clone(dc: *const DraftController) -> *mut DraftController {
    if dc.is_null() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new((*dc).clone()))
}

/// # Safety
/// `dc` and `p` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_configure(
    dc: *mut DraftController,
    p: *const DraftParams,
) -> i32 {
    match (dc.as_mut(), p.as_ref()) {
        (Some(c), Some(params)) => c.configure(*params),
        _ => RAD_E_INVAL,
    }
}

/// # Safety
/// `dc` and `out` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_params(
    dc: *const DraftController,
    out: *mut DraftParams,
) {
    if let (Some(c), Some(dst)) = (dc.as_ref(), out.as_mut()) {
        *dst = *c.params();
    }
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_next_depth(dc: *const DraftController) -> i32 {
    dc.as_ref().map_or(0, DraftController::next_depth)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_adaptive(dc: *const DraftController) -> bool {
    dc.as_ref().is_some_and(DraftController::adaptive)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_depth0(dc: *const DraftController) -> bool {
    dc.as_ref().is_some_and(DraftController::depth0)
}

/// # Safety
/// `dc` must be a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_set_depth0(dc: *mut DraftController, on: bool) {
    if let Some(c) = dc.as_mut() {
        c.set_depth0(on);
    }
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_probe_every(dc: *const DraftController) -> i32 {
    dc.as_ref()
        .map_or(DraftController::K_PROBE_EVERY, DraftController::probe_every)
}

/// # Safety
/// `dc` must be a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_set_probe_every(dc: *mut DraftController, n: i32) {
    if let Some(c) = dc.as_mut() {
        c.set_probe_every(n);
    }
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_backoff(dc: *const DraftController) -> i32 {
    dc.as_ref().map_or(0, DraftController::backoff)
}

/// # Safety
/// `dc` must be a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_set_backoff(dc: *mut DraftController, n: i32) {
    if let Some(c) = dc.as_mut() {
        c.set_backoff(n);
    }
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_backoff_k(dc: *const DraftController) -> i32 {
    dc.as_ref().map_or(0, DraftController::backoff_k)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_probe_interval(dc: *const DraftController) -> i32 {
    dc.as_ref()
        .map_or(DraftController::K_PROBE_EVERY, DraftController::probe_interval)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_head_runs(dc: *const DraftController) -> bool {
    dc.as_ref().is_some_and(DraftController::head_runs)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_zero_cycles(dc: *const DraftController) -> i64 {
    dc.as_ref().map_or(0, DraftController::zero_cycles)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_probe_cycles(dc: *const DraftController) -> i64 {
    dc.as_ref().map_or(0, DraftController::probe_cycles)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_zero_moves(dc: *const DraftController) -> i64 {
    dc.as_ref().map_or(0, DraftController::zero_moves)
}

/// # Safety
/// `dc` and `s` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_window_for(
    dc: *const DraftController,
    s: *mut DraftAdapt,
) -> i32 {
    match (dc.as_ref(), s.as_mut()) {
        (Some(c), Some(ad)) => c.window_for(ad),
        _ => 0,
    }
}

/// # Safety
/// `dc` and `s` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_window_of(
    dc: *const DraftController,
    s: *const DraftAdapt,
) -> i32 {
    match (dc.as_ref(), s.as_ref()) {
        (Some(c), Some(ad)) => c.window_of(ad),
        _ => 0,
    }
}

/// # Safety
/// `dc` and `s` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_window_for_ctx(
    dc: *const DraftController,
    s: *mut DraftAdapt,
    ctx_len: usize,
) -> i32 {
    match (dc.as_ref(), s.as_mut()) {
        (Some(c), Some(ad)) => c.window_for_ctx(ad, ctx_len),
        _ => 0,
    }
}

/// # Safety
/// `dc` and `s` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_adapt_observe(
    dc: *const DraftController,
    s: *mut DraftAdapt,
    drafted: i32,
    accepted: i32,
) -> i32 {
    match (dc.as_ref(), s.as_mut()) {
        (Some(c), Some(ad)) => c.adapt_observe(ad, drafted, accepted),
        _ => 0,
    }
}

/// # Safety
/// `dc` and `s` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_adapt_retire(
    dc: *mut DraftController,
    s: *const DraftAdapt,
) {
    if let (Some(c), Some(ad)) = (dc.as_mut(), s.as_ref()) {
        c.adapt_retire(ad);
    }
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_prior_at(dc: *const DraftController, j: i32) -> f64 {
    dc.as_ref().map_or(0.0, |c| c.prior_at(j))
}

#[no_mangle]
pub extern "C" fn rad_rust_draft_ctx_bucket(ctx_len: usize) -> usize {
    DraftController::ctx_bucket(ctx_len)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_prior_at_ctx(
    dc: *const DraftController,
    j: i32,
    ctx_len: usize,
) -> f64 {
    dc.as_ref().map_or(0.0, |c| c.prior_at_ctx(j, ctx_len))
}

/// # Safety
/// `dc` and `s` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_adapt_retire_ctx(
    dc: *mut DraftController,
    s: *const DraftAdapt,
    ctx_len: usize,
) {
    if let (Some(c), Some(ad)) = (dc.as_mut(), s.as_ref()) {
        c.adapt_retire_ctx(ad, ctx_len);
    }
}

/// # Safety
/// `dc` must be valid; `seq` must point to `n_seq` distinct non-null `DraftAdapt` pointers when
/// `n_seq > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_plan_step(
    dc: *mut DraftController,
    seq: *const *mut DraftAdapt,
    n_seq: i32,
    n_rows: i32,
) -> i32 {
    let Some(c) = dc.as_mut() else {
        return 0;
    };
    if n_seq <= 0 || seq.is_null() {
        return c.plan_step(&mut [], n_rows);
    }
    let ptrs = std::slice::from_raw_parts(seq, n_seq as usize);
    let mut refs = Vec::with_capacity(ptrs.len());
    for &p in ptrs {
        if p.is_null() {
            return c.step_depth();
        }
        refs.push(&mut *p);
    }
    c.plan_step(&mut refs, n_rows)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_step_depth(dc: *const DraftController) -> i32 {
    dc.as_ref().map_or(0, DraftController::step_depth)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_step_window(dc: *const DraftController) -> i32 {
    dc.as_ref().map_or(0, DraftController::step_window)
}

/// # Safety
/// `dc` must be a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_step_time(
    dc: *mut DraftController,
    q_rows: i32,
    ms: f64,
    n_rows: i32,
    tokens: f64,
) {
    if let Some(c) = dc.as_mut() {
        c.step_time(q_rows, ms, n_rows, tokens);
    }
}

/// # Safety
/// `dc` must be a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_plain_time(
    dc: *mut DraftController,
    n_rows: i32,
    ms: f64,
) {
    if let Some(c) = dc.as_mut() {
        c.plain_time(n_rows, ms);
    }
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_plain_samples(
    dc: *const DraftController,
    n_rows: i32,
) -> i64 {
    dc.as_ref().map_or(0, |c| c.plain_samples(n_rows))
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_step_cost(
    dc: *const DraftController,
    q_rows: i32,
) -> f64 {
    dc.as_ref().map_or(0.0, |c| c.step_cost(q_rows))
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_cost_samples(
    dc: *const DraftController,
    q_rows: i32,
) -> i64 {
    dc.as_ref().map_or(0, |c| c.cost_samples(q_rows))
}

/// # Safety
/// `dc` and `s` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_yield(
    dc: *const DraftController,
    s: *const DraftAdapt,
    d: i32,
) -> f64 {
    match (dc.as_ref(), s.as_ref()) {
        (Some(c), Some(ad)) => c.yield_of(ad, d),
        _ => 0.0,
    }
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_verified_at(
    dc: *const DraftController,
    d: i32,
) -> i64 {
    dc.as_ref().map_or(0, |c| c.verified_at(d))
}

/// # Safety
/// `dc` must be a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_observe(
    dc: *mut DraftController,
    drafted: i32,
    accepted: i32,
) {
    if let Some(c) = dc.as_mut() {
        c.observe(drafted, accepted);
    }
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_drafted(dc: *const DraftController) -> i64 {
    dc.as_ref().map_or(0, DraftController::drafted)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_accepted(dc: *const DraftController) -> i64 {
    dc.as_ref().map_or(0, DraftController::accepted)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_acceptance(dc: *const DraftController) -> f32 {
    dc.as_ref().map_or(0.0, DraftController::acceptance)
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_reached(dc: *const DraftController, j: i32) -> i64 {
    dc.as_ref().map_or(0, |c| c.reached(j))
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_hits(dc: *const DraftController, j: i32) -> i64 {
    dc.as_ref().map_or(0, |c| c.hits(j))
}

/// # Safety
/// `dc` must be null or a valid `DraftController` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_draft_depth_seen(dc: *const DraftController) -> i32 {
    dc.as_ref().map_or(0, DraftController::depth_seen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_and_configure_bounds() {
        assert_eq!(RAD_SCHED_MAX_SPEC, 64);
        assert_eq!(DraftController::K_HOLD, 8);
        assert_eq!(DraftController::K_MIN_DEPTH, 1);
        assert!((DraftController::K_HYST - 0.02).abs() < 1e-12);
        assert!((DraftController::K_PRIOR - 0.8).abs() < 1e-12);
        assert!((DraftController::K_DRAFT_MIN_CHANCE - 0.1).abs() < 1e-12);
        assert!((DraftController::K_ROW_COST - 0.12).abs() < 1e-12);

        let mut dc = DraftController::new();
        assert_eq!(
            dc.configure(DraftParams {
                max_depth: -1,
                ..Default::default()
            }),
            RAD_E_INVAL
        );
        assert_eq!(
            dc.configure(DraftParams {
                max_depth: 65,
                ..Default::default()
            }),
            RAD_E_INVAL
        );
        assert_eq!(
            dc.configure(DraftParams {
                max_depth: 6,
                head_depth: 3,
                adapt: false,
                ..Default::default()
            }),
            RAD_OK
        );
        assert!(!dc.adaptive());
        assert_eq!(dc.next_depth(), 3);
        assert!(dc.head_runs());
    }

    #[test]
    fn start_stop_yield_and_adapt_observe() {
        let mut dc = DraftController::new();
        assert_eq!(
            dc.configure(DraftParams {
                max_depth: 12,
                adapt: true,
                ..Default::default()
            }),
            RAD_OK
        );
        let mut s = DraftAdapt::default();
        dc.start(&mut s);
        // 0.8^10 = 0.107374 >= 0.1, 0.8^11 = 0.085899 < 0.1 -> stop_of = 10
        assert_eq!(s.depth, 10);
        // yield(1) = 1 + 0.8 = 1.8
        assert!((dc.yield_of(&s, 1) - 1.8).abs() < 1e-5);
        assert!((dc.prior_at(0) - 0.8).abs() < 1e-12);
        assert_eq!(dc.prior_at(-1), 0.0);
        assert_eq!(dc.prior_at(64), 0.0);

        // Rejecting position 0 lowers a[0] to 0.266667 after 8 verifies while a[1..12] stay 0.8:
        // 0.266667 * 0.8^4 = 0.1092 >= 0.1, 0.266667 * 0.8^5 = 0.0874 < 0.1 -> stop_of = 5.
        for i in 1..=7 {
            let d = dc.adapt_observe(&mut s, 4, 0);
            assert_eq!(d, 10, "should hold before step 8 (at {i})");
        }
        let d8 = dc.adapt_observe(&mut s, 4, 0);
        assert_eq!(d8, 5);
        assert_eq!(s.held, 0);
        assert_eq!(dc.window_of(&s), 5);

        // Further rejections at drafted=1 pull edge (a[0]) below 0.1 and clamp to K_MIN_DEPTH = 1.
        for _ in 0..40 {
            let _ = dc.adapt_observe(&mut s, 1, 0);
        }
        assert_eq!(s.depth, DraftController::K_MIN_DEPTH);
    }

    #[test]
    fn adapt_retire_updates_prior_after_half_life() {
        let mut dc = DraftController::new();
        assert_eq!(
            dc.configure(DraftParams {
                max_depth: 4,
                adapt: true,
                ..Default::default()
            }),
            RAD_OK
        );
        let mut short = DraftAdapt::default();
        dc.start(&mut short);
        short.n[0] = 15; // < K_HALF_LIFE (16.0)
        dc.adapt_retire(&short);
        assert!((dc.prior_at(0) - 0.8).abs() < 1e-12);

        for _ in 0..4 {
            let mut seq = DraftAdapt::default();
            dc.start(&mut seq);
            seq.n[0] = 16;
            seq.a[0] = 0.5;
            dc.adapt_retire(&seq);
        }
        assert!((dc.prior_at(0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn plan_step_and_depth0_switching() {
        let mut dc = DraftController::new();
        assert_eq!(
            dc.configure(DraftParams {
                max_depth: 5,
                adapt: true,
                depth0: true,
                probe_every: 4,
                backoff: 2,
                ..Default::default()
            }),
            RAD_OK
        );

        let mut s1 = DraftAdapt::default();
        let d = dc.plan_step(&mut [&mut s1], 1);
        assert!(d >= 1 && d <= 5);
        assert_eq!(dc.step_depth(), d);
        assert_eq!(dc.step_window(), d);
        assert_eq!(dc.window_for(&mut s1), d.min(s1.depth));

        // Feed slow drafting times and fast plain times after warm-up.
        for _ in 0..5 {
            dc.step_time(1 + d, 50.0, 1, 1.5);
        }
        // Trigger plain probe -> cycles 1..4 in plain probe, zero_run increments past 1 + K_PLAIN_WARM (3)
        for _ in 0..10 {
            let _ = dc.plan_step(&mut [&mut s1], 1);
            if !dc.head_runs() {
                dc.plain_time(1, 5.0);
            }
        }
        assert!(dc.plain_samples(1) > 0);
        // Once zero_held >= K_HOLD and plain beats drafting by >2%, switches to D = 0
        for _ in 0..12 {
            let _ = dc.plan_step(&mut [&mut s1], 1);
        }
        assert!(dc.zero_moves() >= 1);
        assert!(dc.zero_cycles() > 0 || dc.probe_cycles() > 0);
        assert_eq!(dc.backoff(), 2);
        assert!(dc.probe_interval() >= 4);

        dc.set_depth0(false);
        assert!(!dc.depth0());
        assert_eq!(dc.backoff_k(), 0);
        assert!(dc.head_runs());
    }

    #[test]
    fn observe_metrics_and_cost_classes() {
        let mut dc = DraftController::new();
        dc.configure(DraftParams {
            max_depth: 4,
            adapt: true,
            ..Default::default()
        });
        dc.observe(4, 2);
        dc.observe(3, 3);
        assert_eq!(dc.drafted(), 7);
        assert_eq!(dc.accepted(), 5);
        assert!((dc.acceptance() - (5.0 / 7.0)).abs() < 1e-6);
        assert_eq!(dc.reached(0), 2);
        assert_eq!(dc.hits(0), 2);
        assert_eq!(dc.reached(2), 2);
        assert_eq!(dc.hits(2), 1);
        assert_eq!(dc.reached(3), 0);
        assert_eq!(dc.depth_seen(), 4);
        assert_eq!(dc.verified_at(4), 1);
        assert_eq!(dc.verified_at(3), 1);
        assert_eq!(dc.cost_samples(0), 0);
        assert_eq!(DraftController::cost_class(1), 0);
        assert_eq!(DraftController::cost_class(2), 1);
        assert_eq!(DraftController::cost_class(4), 2);
        assert_eq!(DraftController::cost_class(8), 3);
        assert_eq!(DraftController::cost_class(16), 4);
        assert_eq!(DraftController::cost_class(64), 4);
    }

    #[test]
    fn monotonic_survival_floor_clamps_trailing_positions() {
        let mut dc = DraftController::new();
        assert_eq!(
            dc.configure(DraftParams {
                max_depth: 6,
                adapt: true,
                ..Default::default()
            }),
            RAD_OK
        );
        let mut s = DraftAdapt::default();
        // Repeated rejections at position 0 push s.a[0] down; monotonic floor must keep
        // later positions <= s.a[j - 1] instead of staying overly optimistic.
        for _ in 0..4 {
            dc.adapt_observe_with_mono(&mut s, 4, 0, true);
        }
        for j in 1..6 {
            assert!(
                s.a[j] <= s.a[j - 1] + 1e-6,
                "position {j} ({}) > position {} ({})",
                s.a[j],
                j - 1,
                s.a[j - 1]
            );
        }
    }

    #[test]
    fn ctx_buckets_boundaries_and_independent_emas() {
        assert_eq!(DraftController::K_CTX_BUCKETS, 4);
        assert_eq!(DraftController::ctx_bucket(0), 0);
        assert_eq!(DraftController::ctx_bucket(8_191), 0);
        assert_eq!(DraftController::ctx_bucket(8_192), 1);
        assert_eq!(DraftController::ctx_bucket(32_767), 1);
        assert_eq!(DraftController::ctx_bucket(32_768), 2);
        assert_eq!(DraftController::ctx_bucket(131_071), 2);
        assert_eq!(DraftController::ctx_bucket(131_072), 3);
        assert_eq!(DraftController::ctx_bucket(524_288), 3);

        let mut dc = DraftController::new();
        assert_eq!(
            dc.configure(DraftParams {
                max_depth: 6,
                adapt: true,
                ..Default::default()
            }),
            RAD_OK
        );

        let retire = |dc: &mut DraftController, ctx_len: usize, p: f32, count: usize| {
            for _ in 0..count {
                let mut seq = DraftAdapt::default();
                dc.start_for_ctx(&mut seq, ctx_len);
                seq.n[0] = 16;
                for j in 0..6 {
                    seq.a[j] = p;
                }
                dc.adapt_retire_ctx(&seq, ctx_len);
            }
        };

        // Short context (<8K) warms bucket 0 to 0.9; bucket 3 (>=128K) falls back to global.
        retire(&mut dc, 4_096, 0.9, 4);
        assert_eq!(dc.bucket_samples(0), 4);
        assert_eq!(dc.bucket_samples(3), 0);
        assert!((dc.prior_at_ctx(0, 1_024) - 0.9).abs() < 1e-6);
        assert!((dc.prior_at_ctx(0, 200_000) - 0.9).abs() < 1e-6);

        // Long context (>=128K) gets its own EMA (0.3) without overwriting bucket 0 (0.9).
        retire(&mut dc, 131_072, 0.3, 4);
        assert_eq!(dc.bucket_samples(3), 4);
        assert!((dc.prior_at_ctx(0, 4_096) - 0.9).abs() < 1e-6);
        assert!((dc.prior_at_ctx(0, 200_000) - 0.3).abs() < 1e-6);

        // Middle buckets remain untouched and independently configurable.
        retire(&mut dc, 16_384, 0.7, 4);
        retire(&mut dc, 65_536, 0.5, 4);
        assert!((dc.prior_at_ctx(0, 8_192) - 0.7).abs() < 1e-6);
        assert!((dc.prior_at_ctx(0, 32_768) - 0.5).abs() < 1e-6);

        let mut short_seq = DraftAdapt::default();
        let mut long_seq = DraftAdapt::default();
        dc.start_for_ctx(&mut short_seq, 2_048);
        dc.start_for_ctx(&mut long_seq, 196_608);
        assert!(short_seq.depth > long_seq.depth);

        let mut short_win = DraftAdapt::default();
        let mut long_win = DraftAdapt::default();
        assert!(dc.window_for_ctx(&mut short_win, 2_048) > dc.window_for_ctx(&mut long_win, 196_608));

        // Reconfigure resets all buckets.
        assert_eq!(
            dc.configure(DraftParams {
                max_depth: 6,
                adapt: true,
                ..Default::default()
            }),
            RAD_OK
        );
        for b in 0..DraftController::K_CTX_BUCKETS {
            assert_eq!(dc.bucket_samples(b), 0);
        }
        assert!((dc.prior_at_ctx(0, 4_096) - DraftController::K_PRIOR).abs() < 1e-12);
    }
}
