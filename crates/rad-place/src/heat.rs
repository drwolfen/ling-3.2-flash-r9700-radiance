//! Heat engine for conditional weight placement (`core/place/heat.h`, `heat.cpp`).
//!
//! Pure host policy: from per-unit tiers, heats, and routing histograms it ranks
//! promotion/demotion swap pairs per slab class with hysteresis, additive `min_gain`,
//! per-layer residency floors, and atomic tier mirroring.

use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use rad_core::{RAD_E_INVAL, RAD_OK};

/// Default move budget: swaps per step per slab class (`RAD_PLACE_MOVES_PER_STEP`).
pub const RAD_PLACE_MOVES_PER_STEP: i32 = 64;

const K_LANES: usize = 16;
const K_BLOCK: usize = 64;

/// Storage tier for a weight or movement unit (`core/rad_core.h`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tier {
    #[default]
    VRAM = 0,
    HostPinned = 1,
    HostPageable = 2,
    SSD = 3,
    Mapped = 4,
}

impl Tier {
    /// Converts a raw integer tier code to `Tier`, returning `None` if out of range.
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::VRAM),
            1 => Some(Self::HostPinned),
            2 => Some(Self::HostPageable),
            3 => Some(Self::SSD),
            4 => Some(Self::Mapped),
            _ => None,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::VRAM,
            1 => Self::HostPinned,
            2 => Self::HostPageable,
            3 => Self::SSD,
            4 => Self::Mapped,
            _ => Self::VRAM,
        }
    }
}

/// Movement-unit descriptor consumed by `HeatEngine::init`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveUnitInfo {
    pub layer: i32,
    pub expert: i32,
    pub slab_class: i32,
    pub bytes: i64,
    pub tier: Tier,
    pub movable: bool,
    pub pinned: bool,
}

impl Default for MoveUnitInfo {
    fn default() -> Self {
        Self {
            layer: -1,
            expert: -1,
            slab_class: -1,
            bytes: 0,
            tier: Tier::VRAM,
            movable: false,
            pinned: false,
        }
    }
}

/// Tunable parameters for the heat policy (`HeatParams`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatParams {
    pub decay: f32,
    pub hysteresis: f32,
    pub min_gain: f32,
    pub layer_floor_frac: f32,
    pub moves_per_step: i32,
    pub credit_cap: f32,
    pub warmup_dispatches: i32,
    pub admit_heat: f32,
}

impl Default for HeatParams {
    fn default() -> Self {
        Self {
            decay: 0.985,
            hysteresis: 1.50,
            min_gain: 1.50,
            layer_floor_frac: 0.80,
            moves_per_step: RAD_PLACE_MOVES_PER_STEP,
            credit_cap: 512.0,
            warmup_dispatches: 0,
            admit_heat: 8.0,
        }
    }
}

/// A promotion and its matching demotion (`Swap`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swap {
    pub promote: i32,
    pub demote: i32,
}

impl Default for Swap {
    fn default() -> Self {
        Self {
            promote: -1,
            demote: -1,
        }
    }
}

/// One movable unit as `step()` ranks it: its heat, its layer's resident count, its index.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatRanked {
    pub h: f32,
    pub rc: i32,
    pub unit: i32,
}

/// Snapshot of `HeatEngine` counters (`HeatStats`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeatStats {
    pub dispatches: u64,
    pub proposed: u64,
    pub promotions: u64,
    pub demotions: u64,
    pub refused: u64,
    pub no_candidate: u64,
    pub distinct_promoted: u64,
    pub readmits: u64,
    pub routed: u64,
    pub routed_resident: u64,
    pub stream_bytes: u64,
}

/// Atomic counters written by the dispatch thread and snapshot-read by observers.
#[derive(Debug, Default)]
pub struct HeatCounters {
    pub dispatches: AtomicU64,
    pub proposed: AtomicU64,
    pub promotions: AtomicU64,
    pub demotions: AtomicU64,
    pub refused: AtomicU64,
    pub no_candidate: AtomicU64,
    pub distinct_promoted: AtomicU64,
    pub readmits: AtomicU64,
    pub routed: AtomicU64,
    pub routed_resident: AtomicU64,
    pub stream_bytes: AtomicU64,
}

impl Clone for HeatCounters {
    fn clone(&self) -> Self {
        Self {
            dispatches: AtomicU64::new(self.dispatches.load(Ordering::Relaxed)),
            proposed: AtomicU64::new(self.proposed.load(Ordering::Relaxed)),
            promotions: AtomicU64::new(self.promotions.load(Ordering::Relaxed)),
            demotions: AtomicU64::new(self.demotions.load(Ordering::Relaxed)),
            refused: AtomicU64::new(self.refused.load(Ordering::Relaxed)),
            no_candidate: AtomicU64::new(self.no_candidate.load(Ordering::Relaxed)),
            distinct_promoted: AtomicU64::new(self.distinct_promoted.load(Ordering::Relaxed)),
            readmits: AtomicU64::new(self.readmits.load(Ordering::Relaxed)),
            routed: AtomicU64::new(self.routed.load(Ordering::Relaxed)),
            routed_resident: AtomicU64::new(self.routed_resident.load(Ordering::Relaxed)),
            stream_bytes: AtomicU64::new(self.stream_bytes.load(Ordering::Relaxed)),
        }
    }
}

impl HeatCounters {
    /// Returns a relaxed point-in-time copy of all counters.
    pub fn snapshot(&self) -> HeatStats {
        HeatStats {
            dispatches: self.dispatches.load(Ordering::Relaxed),
            proposed: self.proposed.load(Ordering::Relaxed),
            promotions: self.promotions.load(Ordering::Relaxed),
            demotions: self.demotions.load(Ordering::Relaxed),
            refused: self.refused.load(Ordering::Relaxed),
            no_candidate: self.no_candidate.load(Ordering::Relaxed),
            distinct_promoted: self.distinct_promoted.load(Ordering::Relaxed),
            readmits: self.readmits.load(Ordering::Relaxed),
            routed: self.routed.load(Ordering::Relaxed),
            routed_resident: self.routed_resident.load(Ordering::Relaxed),
            stream_bytes: self.stream_bytes.load(Ordering::Relaxed),
        }
    }
}

/// Lock-free per-unit atomic tier mirror readable from observer threads (`TierMirror`).
#[derive(Debug, Default)]
pub struct TierMirror {
    a: Vec<AtomicU8>,
}

impl Clone for TierMirror {
    fn clone(&self) -> Self {
        let a = self
            .a
            .iter()
            .map(|v| AtomicU8::new(v.load(Ordering::Relaxed)))
            .collect();
        Self { a }
    }
}

impl TierMirror {
    /// Resizes the mirror to `m` zero-initialized relaxed atomic bytes.
    pub fn assign(&mut self, m: usize) {
        self.a = (0..m).map(|_| AtomicU8::new(0)).collect();
    }

    /// Writes unit `i`'s tier byte with relaxed ordering.
    pub fn set(&self, i: usize, v: u8) {
        self.a[i].store(v, Ordering::Relaxed);
    }

    /// Reads unit `i`'s tier byte with relaxed ordering.
    pub fn get(&self, i: usize) -> u8 {
        self.a[i].load(Ordering::Relaxed)
    }

    /// Number of mirrored units.
    pub fn len(&self) -> usize {
        self.a.len()
    }

    /// Whether the mirror holds zero units.
    pub fn is_empty(&self) -> bool {
        self.a.is_empty()
    }
}

#[inline]
fn hotter(a: &HeatRanked, b: &HeatRanked) -> bool {
    if a.h != b.h {
        return a.h > b.h;
    }
    if a.rc != b.rc {
        return a.rc < b.rc;
    }
    a.unit < b.unit
}

#[inline]
fn colder(a: &HeatRanked, b: &HeatRanked) -> bool {
    if a.h != b.h {
        return a.h < b.h;
    }
    if a.rc != b.rc {
        return a.rc > b.rc;
    }
    a.unit < b.unit
}

#[inline]
fn keep_best<F>(v: &mut [HeatRanked], n: &mut i32, k: usize, x: HeatRanked, less: F)
where
    F: Fn(&HeatRanked, &HeatRanked) -> bool,
{
    let cur = *n as usize;
    if cur == k && !less(&x, &v[k - 1]) {
        return;
    }
    let mut i = if cur < k {
        *n += 1;
        cur
    } else {
        k - 1
    };
    while i > 0 && less(&x, &v[i - 1]) {
        v[i] = v[i - 1];
        i -= 1;
    }
    v[i] = x;
}

/// LFU-with-decay placement policy engine (`HeatEngine`).
#[derive(Clone, Debug, Default)]
pub struct HeatEngine {
    params_: HeatParams,
    enabled_: bool,
    has_ssd_: bool,
    n_layer_: i32,
    stats_: HeatCounters,

    // Position-indexed arrays padded to K_LANES (16) per layer, K_BLOCK (64) for no-layer slot.
    heat_: Vec<f32>,
    pos_: Vec<i32>,
    unit_at_: Vec<i32>,
    rank_as_: Vec<u8>,
    routed_as_: Vec<u8>,
    miss_bytes_: Vec<i64>,
    slot_lo_: Vec<i32>,
    n_ex_: Vec<i32>,

    // Unit-indexed metadata.
    bytes_: Vec<i64>,
    tier_: Vec<Tier>,
    tier_pub_: TierMirror,
    busy_: Vec<u8>,
    evictable_: Vec<u8>,
    movable_: Vec<u8>,
    pinned_: Vec<u8>,
    layer_of_: Vec<i32>,
    ever_: Vec<u8>,

    // Per-layer and per-(class, layer) residency tracking.
    res_count_: Vec<i32>,
    cls_layer_res_: Vec<i32>,
    cls_layer_busy_res_: Vec<i32>,
    cls_total_res_: Vec<i32>,
    cls_active_layers_: Vec<i32>,

    cls_: Vec<i32>,
    n_cls_: i32,
    rank_hot_: Vec<HeatRanked>,
    rank_cold_: Vec<HeatRanked>,
    n_hot_: Vec<i32>,
    n_cold_: Vec<i32>,
    m_of_: Vec<i32>,
    mc_of_: Vec<usize>,
    min_unit_: Vec<i32>,

    // Incremental per-slot extrema for fast no-op steps.
    end_hot_: Vec<f32>,
    end_cold_: Vec<f32>,
    end_n_off_: Vec<i32>,
    end_n_on_: Vec<i32>,
    end_n_cold_: Vec<i32>,
    end_ok_: Vec<u8>,
}

impl HeatEngine {
    /// Creates an uninitialized disabled `HeatEngine`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Initializes the engine from plan dynamicity, movement units, and policy parameters.
    pub fn init(&mut self, dynamic: bool, units: &[MoveUnitInfo], mut params: HeatParams) -> i32 {
        if let Ok(s) = std::env::var("RADIANCE_HEAT_HYSTERESIS") {
            if let Ok(v) = s.trim().parse::<f32>() {
                if v.is_finite() && v >= 1.0 {
                    params.hysteresis = v;
                }
            }
        }
        if let Ok(s) = std::env::var("RADIANCE_HEAT_MIN_GAIN") {
            if let Ok(v) = s.trim().parse::<f32>() {
                if v.is_finite() && v >= 0.0 {
                    params.min_gain = v;
                }
            }
        }
        if let Ok(s) = std::env::var("RADIANCE_HEAT_LAYER_FLOOR_FRAC") {
            if let Ok(v) = s.trim().parse::<f32>() {
                if v.is_finite() && (0.0..=1.0).contains(&v) {
                    params.layer_floor_frac = v;
                }
            }
        }
        self.params_ = params;
        self.stats_ = HeatCounters::default();

        let n = units.len();
        self.tier_ = vec![Tier::VRAM; n];
        self.tier_pub_.assign(n);
        self.busy_ = vec![0; n];
        self.movable_ = vec![0; n];
        self.evictable_ = vec![0; n];
        self.pinned_ = vec![0; n];
        self.layer_of_ = vec![-1; n];
        self.bytes_ = vec![0; n];
        self.ever_ = vec![0; n];

        self.cls_ = vec![-1; n];
        {
            let mut dense: Vec<i32> = Vec::new();
            let mut dense_of = |k: i32| -> i32 {
                if let Some(pos) = dense.iter().position(|&x| x == k) {
                    pos as i32
                } else {
                    dense.push(k);
                    (dense.len() - 1) as i32
                }
            };
            for (u, mu) in units.iter().enumerate() {
                if mu.movable || (mu.tier == Tier::SSD && mu.slab_class >= 0) {
                    self.cls_[u] = dense_of(mu.slab_class);
                }
            }
            self.n_cls_ = if dense.is_empty() {
                1
            } else {
                dense.len() as i32
            };
        }

        let nc = self.n_cls_ as usize;
        self.n_hot_ = vec![0; nc];
        self.n_cold_ = vec![0; nc];
        self.m_of_ = vec![0; nc];
        self.mc_of_ = vec![0; nc];

        self.n_layer_ = 0;
        for mu in units {
            if mu.layer + 1 > self.n_layer_ {
                self.n_layer_ = mu.layer + 1;
            }
        }
        let nl = self.n_layer_ as usize;
        self.res_count_ = vec![0; nl];
        self.cls_layer_res_ = vec![0; nc * nl];
        self.cls_layer_busy_res_ = vec![0; nc * nl];
        self.cls_total_res_ = vec![0; nc];
        self.cls_active_layers_ = vec![0; nc];
        let mut cls_has_layer = vec![0u8; nc * nl];

        let mut by_expert: Vec<Vec<i32>> = vec![Vec::new(); nl];
        let mut other: Vec<Vec<i32>> = vec![Vec::new(); nl + 1];
        let mut movable_count: i64 = 0;
        self.has_ssd_ = false;

        for (u, mu) in units.iter().enumerate() {
            if mu.tier == Tier::SSD {
                self.has_ssd_ = true;
            }
            self.tier_[u] = mu.tier;
            self.tier_pub_.set(u, mu.tier as u8);
            self.layer_of_[u] = mu.layer;
            self.bytes_[u] = mu.bytes;
            self.movable_[u] = u8::from(mu.movable);
            self.pinned_[u] = u8::from(mu.pinned);
            if mu.movable {
                movable_count += 1;
            }
            if mu.layer < 0 {
                if mu.movable {
                    other[nl].push(u as i32);
                }
                continue;
            }
            let l = mu.layer as usize;
            if self.cls_[u] >= 0 {
                let c = self.cls_[u] as usize;
                let idx = c * nl + l;
                cls_has_layer[idx] = 1;
                if mu.tier == Tier::VRAM {
                    self.cls_layer_res_[idx] += 1;
                    self.cls_total_res_[c] += 1;
                }
            }
            if mu.tier == Tier::VRAM {
                self.res_count_[l] += 1;
            }
            if mu.expert >= 0 {
                let row = &mut by_expert[l];
                let e = mu.expert as usize;
                if e >= row.len() {
                    row.resize(e + 1, -1);
                }
                let was = row[e];
                if was >= 0 && self.movable_[was as usize] != 0 {
                    other[l].push(was);
                }
                row[e] = u as i32;
            } else if mu.movable {
                other[l].push(u as i32);
            }
        }

        self.pos_ = vec![-1; n];
        self.unit_at_.clear();
        self.unit_at_
            .reserve(n + (nl + 1) * K_LANES + K_BLOCK);
        self.n_ex_ = vec![0; nl];
        self.slot_lo_ = vec![0; nl + 2];

        for s in 0..=nl {
            self.slot_lo_[s] = self.unit_at_.len() as i32;
            if s < nl {
                for &u in &by_expert[s] {
                    if u >= 0 {
                        self.pos_[u as usize] = self.unit_at_.len() as i32;
                    }
                    self.unit_at_.push(u);
                }
                self.n_ex_[s] = by_expert[s].len() as i32;
            }
            for &u in &other[s] {
                if u >= 0 {
                    self.pos_[u as usize] = self.unit_at_.len() as i32;
                }
                self.unit_at_.push(u);
            }
            let to = if s < nl { K_LANES } else { K_BLOCK };
            while self.unit_at_.len() % to != 0 {
                self.unit_at_.push(-1);
            }
        }
        self.slot_lo_[nl + 1] = self.unit_at_.len() as i32;

        for c in 0..nc {
            let mut active = 0i32;
            for l in 0..nl {
                if cls_has_layer[c * nl + l] != 0 {
                    active += 1;
                }
            }
            self.cls_active_layers_[c] = active;
        }
        for u in 0..n {
            if self.pos_[u] < 0 {
                self.pos_[u] = self.unit_at_.len() as i32;
                self.unit_at_.push(u as i32);
            }
        }

        let np = self.unit_at_.len();
        self.heat_ = vec![0.0; np];
        self.rank_as_ = vec![0; np];
        self.routed_as_ = vec![0; np];
        self.miss_bytes_ = vec![0; np];
        for u in 0..n {
            self.set_place(u);
        }

        self.min_unit_ = vec![i32::MAX; nl + 1];
        for sl in 0..=nl {
            for p in self.slot_lo_[sl]..self.slot_lo_[sl + 1] {
                let u = self.unit_at_[p as usize];
                if u >= 0 && self.movable_[u as usize] != 0 && u < self.min_unit_[sl] {
                    self.min_unit_[sl] = u;
                }
            }
        }

        self.end_hot_ = vec![0.0; nl + 1];
        self.end_cold_ = vec![0.0; nl + 1];
        self.end_n_off_ = vec![0; nl + 1];
        self.end_n_on_ = vec![0; nl + 1];
        self.end_n_cold_ = vec![0; nl + 1];
        self.end_ok_ = vec![0; nl + 1];

        self.enabled_ = dynamic && movable_count > 0;
        RAD_OK
    }

    /// Whether dynamic heat-driven placement is active.
    pub fn enabled(&self) -> bool {
        self.enabled_
    }

    /// Credits a dense routing histogram for `layer`, decaying the layer's plane first.
    pub fn observe(&mut self, layer: i32, counts: &[i32], weight: f32) {
        self.observe_ex(layer, counts, weight, false);
    }

    /// Credits a dense routing histogram; when `prefill && has_ssd_`, updates routing telemetry
    /// only so bulk NVMe prefills do not wash out the decode hot set.
    pub fn observe_ex(&mut self, layer: i32, counts: &[i32], weight: f32, prefill: bool) {
        if !self.enabled_ || layer < 0 || layer >= self.n_layer_ {
            return;
        }
        let weight = if weight > 0.0 { weight } else { 1.0 };
        let passes: u64 = if weight >= 1.0 {
            (weight + 0.5) as u64
        } else {
            1
        };

        let l = layer as usize;
        let lo = self.slot_lo_[l] as usize;
        let len = (self.slot_lo_[l + 1] - self.slot_lo_[l]) as usize;
        let n = counts.len().min(self.n_ex_[l] as usize);
        if prefill && self.has_ssd_ {
            let mut routed: i32 = 0;
            let mut resident: i32 = 0;
            let mut miss: i64 = 0;
            for j in 0..n {
                if counts[j] <= 0 {
                    continue;
                }
                let q = lo + j;
                routed += i32::from(self.routed_as_[q] != 0);
                resident += i32::from(self.routed_as_[q] == 2);
                miss += self.miss_bytes_[q];
            }
            self.stats_
                .routed
                .fetch_add((routed as u64) * passes, Ordering::Relaxed);
            self.stats_
                .routed_resident
                .fetch_add((resident as u64) * passes, Ordering::Relaxed);
            self.stats_
                .stream_bytes
                .fetch_add((miss as u64) * passes, Ordering::Relaxed);
            return;
        }
        let d = self.params_.decay;

        let mut total: i64 = 0;
        for &c in &counts[..n] {
            if c > 0 {
                total += c as i64;
            }
        }
        let cap = self.params_.credit_cap;
        let w = if cap > 0.0 && (total as f32) > cap {
            weight * cap / (total as f32)
        } else {
            weight
        };

        // Padded 16-lane decay loop for clean auto-vectorization without global AVX2 flags.
        {
            let h = &mut self.heat_[lo..lo + len];
            let mut chunks = h.chunks_exact_mut(K_LANES);
            for chunk in &mut chunks {
                for x in chunk.iter_mut() {
                    *x *= d;
                }
            }
            for x in chunks.into_remainder() {
                *x *= d;
            }
        }

        let mut ends = self.end_ok_[l] != 0;
        let mut hot = if ends && self.end_n_off_[l] > 0 {
            self.end_hot_[l] * d
        } else {
            f32::NEG_INFINITY
        };
        let cold = if ends && self.end_n_on_[l] > 0 {
            self.end_cold_[l] * d
        } else {
            f32::INFINITY
        };
        let mut n_cold = if ends { self.end_n_cold_[l] } else { 0 };
        let mut routed: i32 = 0;
        let mut resident: i32 = 0;
        let mut miss: i64 = 0;

        let mut credit_one = |j: usize| {
            let c = counts[j];
            let q = lo + j;
            let was = self.heat_[q];
            let x = was + (c as f32) * w;
            self.heat_[q] = x;
            routed += i32::from(self.routed_as_[q] != 0);
            resident += i32::from(self.routed_as_[q] == 2);
            miss += self.miss_bytes_[q];
            let ra = self.rank_as_[q];
            if ra == 1 {
                if x > hot {
                    hot = x;
                }
            } else if ra == 2 && was <= cold {
                n_cold -= 1;
                if n_cold <= 0 {
                    ends = false;
                }
            }
        };

        let mut j0 = 0usize;
        while j0 + K_LANES <= n {
            let block = &counts[j0..j0 + K_LANES];
            let mut m: u32 = 0;
            for j in 0..K_LANES {
                m |= (u32::from(block[j] > 0)) << j;
            }
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                credit_one(j0 + bit);
            }
            j0 += K_LANES;
        }
        for j in j0..n {
            if counts[j] > 0 {
                credit_one(j);
            }
        }

        if ends {
            self.end_hot_[l] = if self.end_n_off_[l] > 0 { hot } else { 0.0 };
            self.end_cold_[l] = if self.end_n_on_[l] > 0 { cold } else { 0.0 };
            self.end_n_cold_[l] = n_cold;
        } else {
            self.end_rebuild(l);
        }

        self.stats_
            .routed
            .fetch_add((routed as u64) * passes, Ordering::Relaxed);
        self.stats_
            .routed_resident
            .fetch_add((resident as u64) * passes, Ordering::Relaxed);
        self.stats_
            .stream_bytes
            .fetch_add((miss as u64) * passes, Ordering::Relaxed);
        self.stats_.dispatches.fetch_add(1, Ordering::Relaxed);
    }

    /// Sparse histogram entry point: densifies `(experts, counts)` and calls `observe`.
    pub fn observe_ids(&mut self, layer: i32, experts: &[i32], counts: Option<&[i32]>) {
        if !self.enabled_ || layer < 0 || layer >= self.n_layer_ {
            return;
        }
        let n_ex = self.n_ex_[layer as usize] as usize;
        let mut dense = vec![0i32; n_ex];
        for (i, &e) in experts.iter().enumerate() {
            if e >= 0 && (e as usize) < n_ex {
                let c = counts.map_or(1, |s| s.get(i).copied().unwrap_or(1));
                dense[e as usize] += c;
            }
        }
        self.observe(layer, &dense, 1.0);
    }

    /// Updates a unit's tier, residency counts, atomic mirror, and promotion/readmit stats.
    pub fn set_tier(&mut self, unit: i32, t: Tier) {
        if unit < 0 || (unit as usize) >= self.tier_.len() {
            return;
        }
        let u = unit as usize;
        let l = self.layer_of_[u];
        let was = self.tier_[u];
        if l >= 0 {
            let lu = l as usize;
            if was == Tier::VRAM && t != Tier::VRAM {
                self.res_count_[lu] -= 1;
            } else if was != Tier::VRAM && t == Tier::VRAM {
                self.res_count_[lu] += 1;
            }
            let c = self.cls_[u];
            if c >= 0 && was != t && (was == Tier::VRAM || t == Tier::VRAM) {
                let cu = c as usize;
                let nl = self.n_layer_ as usize;
                let delta = if t == Tier::VRAM { 1 } else { -1 };
                let idx = cu * nl + lu;
                let frac = self.params_.layer_floor_frac;
                let active = self.cls_active_layers_[cu];
                let old_total = self.cls_total_res_[cu];
                self.cls_layer_res_[idx] += delta;
                if self.busy_[u] != 0 {
                    self.cls_layer_busy_res_[idx] += delta;
                }
                let new_total = old_total + delta;
                self.cls_total_res_[cu] = new_total;
                if frac > 0.0 && active >= 2 {
                    let old_floor = ((old_total as f32) * frac / (active as f32)) as i32;
                    let new_floor = ((new_total as f32) * frac / (active as f32)) as i32;
                    if old_floor != new_floor {
                        for l2 in 0..nl {
                            if self.cls_layer_res_[cu * nl + l2] > 0 {
                                self.end_ok_[l2] = 0;
                            }
                        }
                    }
                }
            }
        }
        self.tier_[u] = t;
        self.tier_pub_.set(u, t as u8);
        self.set_place(u);
        self.end_invalidate(unit);

        if was != Tier::VRAM && t == Tier::VRAM {
            self.stats_.promotions.fetch_add(1, Ordering::Relaxed);
            if (self.ever_[u] & 2) != 0 {
                self.stats_.readmits.fetch_add(1, Ordering::Relaxed);
            }
            if (self.ever_[u] & 1) == 0 {
                self.stats_.distinct_promoted.fetch_add(1, Ordering::Relaxed);
                self.ever_[u] |= 1;
            }
        } else if was == Tier::VRAM && t != Tier::VRAM {
            self.stats_.demotions.fetch_add(1, Ordering::Relaxed);
            self.ever_[u] |= 2;
        }
    }

    /// Marks or clears a unit's in-flight busy guard.
    pub fn set_busy(&mut self, unit: i32, busy: bool) {
        if unit < 0 || (unit as usize) >= self.busy_.len() {
            return;
        }
        let uu = unit as usize;
        let next = u8::from(busy);
        if self.busy_[uu] != next {
            self.busy_[uu] = next;
            let l = self.layer_of_[uu];
            let c = self.cls_[uu];
            if l >= 0 && c >= 0 && self.tier_[uu] == Tier::VRAM {
                let idx = (c as usize) * (self.n_layer_ as usize) + (l as usize);
                self.cls_layer_busy_res_[idx] += if next != 0 { 1 } else { -1 };
            }
        }
        self.set_place(uu);
        self.end_invalidate(unit);
    }

    /// Marks whether a non-movable hot-cache unit may be evicted as a demotion victim.
    pub fn set_evictable(&mut self, unit: i32, evictable: bool) {
        if unit < 0 || (unit as usize) >= self.evictable_.len() {
            return;
        }
        self.evictable_[unit as usize] = u8::from(evictable);
        self.set_place(unit as usize);
        self.end_invalidate(unit);
    }

    /// Overrides whether a unit can participate in promotions/demotions.
    pub fn set_movable(&mut self, unit: i32, movable: bool) {
        if unit < 0 || (unit as usize) >= self.movable_.len() {
            return;
        }
        self.movable_[unit as usize] = u8::from(movable);
        self.set_place(unit as usize);
        self.end_invalidate(unit);
    }

    /// Current tier (dispatch-thread view).
    pub fn tier(&self, unit: i32) -> Tier {
        if unit < 0 || (unit as usize) >= self.tier_.len() {
            return Tier::VRAM;
        }
        self.tier_[unit as usize]
    }

    /// Lock-free atomic tier mirror safe to read from observer threads.
    pub fn tier_published(&self, unit: i32) -> Tier {
        if unit < 0 || (unit as usize) >= self.tier_pub_.len() {
            return Tier::VRAM;
        }
        Tier::from_u8(self.tier_pub_.get(unit as usize))
    }

    /// Whether `unit` is currently marked busy in flight.
    pub fn busy(&self, unit: i32) -> bool {
        if unit < 0 || (unit as usize) >= self.busy_.len() {
            return false;
        }
        self.busy_[unit as usize] != 0
    }

    /// Whether `unit` is marked evictable.
    pub fn evictable(&self, unit: i32) -> bool {
        if unit < 0 || (unit as usize) >= self.evictable_.len() {
            return false;
        }
        self.evictable_[unit as usize] != 0
    }

    /// Returns true if an SSD unit is non-busy and meets the `admit_heat` bar.
    pub fn admit_hot(&self, unit: i32) -> bool {
        if !self.enabled_ || unit < 0 {
            return false;
        }
        let u = unit as usize;
        u < self.tier_.len()
            && self.tier_[u] == Tier::SSD
            && self.busy_[u] == 0
            && self.pos_[u] >= 0
            && self.heat_[self.pos_[u] as usize] >= self.params_.admit_heat
    }

    pub fn can_demote_unit(&self, unit: i32) -> bool {
        if !self.enabled_ || unit < 0 || (unit as usize) >= self.tier_.len() {
            return false;
        }
        let i = unit as usize;
        if self.tier_[i] != Tier::VRAM || self.busy_[i] != 0 || self.pinned_[i] != 0 {
            return false;
        }
        if self.movable_[i] == 0 && self.evictable_[i] == 0 {
            return false;
        }
        self.layer_can_demote(self.cls_[i], self.layer_of_[i])
    }

    /// Current heat of `unit`.
    pub fn heat(&self, unit: i32) -> f32 {
        if unit < 0 || (unit as usize) >= self.pos_.len() {
            return 0.0;
        }
        let p = self.pos_[unit as usize];
        if p < 0 {
            0.0
        } else {
            self.heat_[p as usize]
        }
    }

    /// Resident units in `unit`'s layer.
    pub fn layer_residents(&self, unit: i32) -> i32 {
        if unit < 0 || (unit as usize) >= self.layer_of_.len() {
            return 0;
        }
        let l = self.layer_of_[unit as usize];
        if l >= 0 && (l as usize) < self.res_count_.len() {
            self.res_count_[l as usize]
        } else {
            0
        }
    }

    /// Snapshot of engine counters.
    pub fn stats(&self) -> HeatStats {
        self.stats_.snapshot()
    }

    /// Releases busy guards on an unissued swap pair.
    pub fn abandon(&mut self, s: Swap) {
        self.set_busy(s.promote, false);
        self.set_busy(s.demote, false);
    }

    /// Reference single-pair selection matching repeated `step()` calls.
    pub fn pick(&self, out: &mut Swap) -> bool {
        if !self.enabled_ || !self.warm() {
            return false;
        }
        let nc = self.n_cls_ as usize;
        let mut hot = vec![-1i32; nc];
        let mut cold = vec![-1i32; nc];
        let mut hot_h = vec![0.0f32; nc];
        let mut cold_h = vec![0.0f32; nc];
        let mut hot_res = vec![0i32; nc];
        let mut cold_res = vec![0i32; nc];

        for i in 0..self.movable_.len() {
            if self.busy_[i] != 0 || (self.movable_[i] == 0 && self.evictable_[i] == 0) {
                continue;
            }
            if self.cls_[i] < 0 {
                continue;
            }
            let c = self.cls_[i] as usize;
            let l = self.layer_of_[i];
            let rc = if l >= 0 {
                self.res_count_[l as usize]
            } else {
                0
            };
            let h = self.heat_[self.pos_[i] as usize];
            if self.tier_[i] == Tier::VRAM {
                if self.pinned_[i] != 0 || !self.layer_can_demote(self.cls_[i], l) {
                    continue;
                }
                if cold[c] < 0 || h < cold_h[c] || (h == cold_h[c] && rc > cold_res[c]) {
                    cold[c] = i as i32;
                    cold_h[c] = h;
                    cold_res[c] = rc;
                }
            } else if self.movable_[i] != 0
                && (hot[c] < 0 || h > hot_h[c] || (h == hot_h[c] && rc < hot_res[c]))
            {
                hot[c] = i as i32;
                hot_h[c] = h;
                hot_res[c] = rc;
            }
        }

        let mut best: i32 = -1;
        for c in 0..nc {
            if hot[c] < 0 || cold[c] < 0 {
                continue;
            }
            if hot_h[c] < cold_h[c] * self.params_.hysteresis + self.params_.min_gain {
                continue;
            }
            if best < 0 {
                best = c as i32;
            } else {
                let b = best as usize;
                let better = hot_h[c] > hot_h[b]
                    || (hot_h[c] == hot_h[b]
                        && (hot_res[c] < hot_res[b]
                            || (hot_res[c] == hot_res[b] && hot[c] < hot[b])));
                if better {
                    best = c as i32;
                }
            }
        }
        if best < 0 {
            return false;
        }
        let b = best as usize;
        out.promote = hot[b];
        out.demote = cold[b];
        true
    }

    /// Proposes up to `moves_per_step` swaps per slab class and marks selected units busy.
    pub fn step(&mut self, out: &mut Vec<Swap>) -> i32 {
        out.clear();
        if !self.enabled_ {
            return RAD_OK;
        }
        if !self.warm() {
            self.stats_.refused.fetch_add(1, Ordering::Relaxed);
            return RAD_OK;
        }
        let k_i32 = self.params_.moves_per_step;
        if k_i32 <= 0 {
            return RAD_OK;
        }
        let k = k_i32 as usize;

        let mut n_off: i64 = 0;
        let mut n_on: i64 = 0;
        let bar: f32;
        {
            let mut hot_h = 0.0f32;
            let mut cold_h = 0.0f32;
            for l in 0..self.end_ok_.len() {
                if self.end_ok_[l] == 0 {
                    self.end_rebuild(l);
                }
                if self.end_n_off_[l] > 0 && (n_off == 0 || self.end_hot_[l] > hot_h) {
                    hot_h = self.end_hot_[l];
                }
                if self.end_n_on_[l] > 0 && (n_on == 0 || self.end_cold_[l] < cold_h) {
                    cold_h = self.end_cold_[l];
                }
                n_off += self.end_n_off_[l] as i64;
                n_on += self.end_n_on_[l] as i64;
            }
            if !self.warm()
                || n_off == 0
                || n_on == 0
                || hot_h < cold_h * self.params_.hysteresis + self.params_.min_gain
            {
                if n_off > 0 && n_on > 0 {
                    self.stats_.refused.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.stats_.no_candidate.fetch_add(1, Ordering::Relaxed);
                }
                return RAD_OK;
            }
            bar = cold_h * self.params_.hysteresis + self.params_.min_gain;
        }

        let nc = self.n_cls_ as usize;
        let zero_ranked = HeatRanked {
            h: 0.0,
            rc: 0,
            unit: 0,
        };
        self.rank_hot_.resize(k * nc, zero_ranked);
        self.rank_cold_.resize(k * nc, zero_ranked);
        self.n_hot_.fill(0);
        self.n_cold_.fill(0);

        let n_pool = n_off;
        let n_vram = n_on;

        let hot_bar = |n_hot: &[i32], rank_hot: &[HeatRanked]| -> f32 {
            let mut t = f32::INFINITY;
            for c in 0..nc {
                let bound = if n_hot[c] as usize == k {
                    rank_hot[c * k + k - 1].h
                } else {
                    f32::NEG_INFINITY
                };
                if bound < t {
                    t = bound;
                }
            }
            t.max(bar)
        };
        let cold_bar = |n_cold: &[i32], rank_cold: &[HeatRanked]| -> f32 {
            let mut t = f32::NEG_INFINITY;
            for c in 0..nc {
                let bound = if n_cold[c] as usize == k {
                    rank_cold[c * k + k - 1].h
                } else {
                    f32::INFINITY
                };
                if bound > t {
                    t = bound;
                }
            }
            t
        };

        let nl = self.n_layer_ as usize;
        let mut pass = [0u8; K_LANES];
        for sl in 0..=nl {
            let lo = self.slot_lo_[sl] as usize;
            let hi = self.slot_lo_[sl + 1] as usize;
            if lo >= hi {
                continue;
            }
            let th0 = hot_bar(&self.n_hot_, &self.rank_hot_);
            let some_hot = self.end_n_off_[sl] > 0 && self.end_hot_[sl] >= th0;
            let mut some_cold = self.end_n_on_[sl] > 0;
            if some_cold && nc == 1 && self.n_cold_[0] as usize == k {
                let last = self.rank_cold_[k - 1];
                let c = self.end_cold_[sl];
                let rc = if sl < nl { self.res_count_[sl] } else { 0 };
                some_cold = c < last.h
                    || (c == last.h
                        && (rc > last.rc || (rc == last.rc && self.min_unit_[sl] < last.unit)));
            } else if some_cold {
                some_cold = self.end_cold_[sl] <= cold_bar(&self.n_cold_, &self.rank_cold_);
            }
            if !some_hot && !some_cold {
                continue;
            }

            let mut b = lo;
            while b < hi {
                let th = hot_bar(&self.n_hot_, &self.rank_hot_);
                let tc = cold_bar(&self.n_cold_, &self.rank_cold_);
                let h_blk = &self.heat_[b..b + K_LANES];
                let r_blk = &self.rank_as_[b..b + K_LANES];
                let mut any = 0u8;
                for j in 0..K_LANES {
                    let h = h_blk[j];
                    let r = r_blk[j];
                    let p = u8::from(r == 1 && h >= th) | (u8::from(r == 2 && h <= tc) << 1);
                    pass[j] = p;
                    any |= p;
                }
                if any != 0 {
                    for j in 0..K_LANES {
                        if pass[j] == 0 {
                            continue;
                        }
                        let u = self.unit_at_[b + j];
                        if u < 0 {
                            continue;
                        }
                        let uu = u as usize;
                        let c = self.cls_[uu];
                        if c < 0 {
                            continue;
                        }
                        let l = self.layer_of_[uu];
                        let r = HeatRanked {
                            h: self.heat_[b + j],
                            rc: if l >= 0 {
                                self.res_count_[l as usize]
                            } else {
                                0
                            },
                            unit: u,
                        };
                        let cu = c as usize;
                        if (pass[j] & 2) != 0 {
                            if !self.layer_can_demote(c, l) {
                                continue;
                            }
                            keep_best(
                                &mut self.rank_cold_[cu * k..(cu + 1) * k],
                                &mut self.n_cold_[cu],
                                k,
                                r,
                                colder,
                            );
                        } else {
                            keep_best(
                                &mut self.rank_hot_[cu * k..(cu + 1) * k],
                                &mut self.n_hot_[cu],
                                k,
                                r,
                                hotter,
                            );
                        }
                    }
                }
                b += K_LANES;
            }
        }

        self.m_of_.fill(0);
        self.mc_of_.clear();
        self.mc_of_.resize(nc, 0);
        let mut made: i64 = 0;
        let mut short_of_budget = false;
        loop {
            let mut best: i32 = -1;
            let mut best_cold = zero_ranked;
            for c in 0..nc {
                let mh = self.m_of_[c] as usize;
                if mh >= k || mh >= self.n_hot_[c] as usize {
                    if mh < k {
                        short_of_budget = true;
                    }
                    continue;
                }
                while self.mc_of_[c] < self.n_cold_[c] as usize {
                    let cu = self.rank_cold_[c * k + self.mc_of_[c]].unit as usize;
                    if self.busy_[cu] == 0 && self.layer_can_demote(c as i32, self.layer_of_[cu]) {
                        break;
                    }
                    self.mc_of_[c] += 1;
                }
                let mut cur_cold = zero_ranked;
                let mut have_cold = false;
                if self.mc_of_[c] < self.n_cold_[c] as usize {
                    cur_cold = self.rank_cold_[c * k + self.mc_of_[c]];
                    have_cold = true;
                } else if self.n_cold_[c] as usize == k && self.params_.layer_floor_frac > 0.0 {
                    if let Some(found) = self.find_next_cold(c) {
                        cur_cold = found;
                        have_cold = true;
                    }
                }
                if !have_cold {
                    short_of_budget = true;
                    continue;
                }
                let h = self.rank_hot_[c * k + mh];
                if h.h < cur_cold.h * self.params_.hysteresis + self.params_.min_gain {
                    short_of_budget = true;
                    continue;
                }
                if best < 0
                    || hotter(
                        &h,
                        &self.rank_hot_[(best as usize) * k + self.m_of_[best as usize] as usize],
                    )
                {
                    best = c as i32;
                    best_cold = cur_cold;
                }
            }
            if best < 0 {
                break;
            }
            let b = best as usize;
            let mb = self.m_of_[b] as usize;
            let s = Swap {
                promote: self.rank_hot_[b * k + mb].unit,
                demote: best_cold.unit,
            };
            self.m_of_[b] += 1;
            if self.mc_of_[b] < self.n_cold_[b] as usize
                && self.rank_cold_[b * k + self.mc_of_[b]].unit == best_cold.unit
            {
                self.mc_of_[b] += 1;
            }
            self.set_busy(s.promote, true);
            self.set_busy(s.demote, true);
            out.push(s);
            self.stats_.proposed.fetch_add(1, Ordering::Relaxed);
            made += 1;
        }
        if short_of_budget {
            if n_pool - made > 0 && n_vram - made > 0 {
                self.stats_.refused.fetch_add(1, Ordering::Relaxed);
            } else {
                self.stats_.no_candidate.fetch_add(1, Ordering::Relaxed);
            }
        }
        RAD_OK
    }

    /// Exit summary matching `HeatEngine::report()`.
    pub fn report(&self) -> String {
        if !self.enabled_ {
            return "heat engine: off (static placement); residency and therefore the summation \
                    order are fixed for the run\n"
                .to_string();
        }
        let st = self.stats();
        let readmit_pct = if st.promotions > 0 {
            100.0 * (st.readmits as f64) / (st.promotions as f64)
        } else {
            0.0
        };
        let mut s = String::new();
        let _ = writeln!(
            s,
            "heat engine: {} dispatches, {} swaps proposed, {} promotions, {} demotions",
            st.dispatches, st.proposed, st.promotions, st.demotions
        );
        let _ = writeln!(
            s,
            "  {} dispatches declined on hysteresis, {} found no candidate at one end",
            st.refused, st.no_candidate
        );
        let _ = writeln!(
            s,
            "  {} distinct units promoted, {} readmits ({readmit_pct:.0}% of promotions were of \
             something already demoted)",
            st.distinct_promoted, st.readmits
        );

        if !self.res_count_.is_empty() {
            let mut lo = self.res_count_[0];
            let mut hi = self.res_count_[0];
            let mut sum = 0.0f64;
            for &v in &self.res_count_ {
                lo = lo.min(v);
                hi = hi.max(v);
                sum += v as f64;
            }
            let mean = sum / (self.res_count_.len() as f64);
            let mut var = 0.0f64;
            for &v in &self.res_count_ {
                let d = (v as f64) - mean;
                var += d * d;
            }
            let sd = (var / (self.res_count_.len() as f64)).sqrt();
            let _ = writeln!(
                s,
                "  resident units a layer: min {lo} max {hi} mean {mean:.1} sd {sd:.1}"
            );
            s.push_str("  per layer:");
            for (i, &v) in self.res_count_.iter().enumerate() {
                if i % 12 == 0 {
                    let _ = write!(s, "\n   L{i:<3} ");
                }
                let _ = write!(s, "{v:5}");
            }
            s.push('\n');
        }
        s
    }

    fn find_next_cold(&self, c: usize) -> Option<HeatRanked> {
        let mut best: Option<HeatRanked> = None;
        for sl in 0..=self.n_layer_ as usize {
            if sl < self.n_layer_ as usize && !self.layer_can_demote(c as i32, sl as i32) {
                continue;
            }
            let lo = self.slot_lo_[sl] as usize;
            let hi = self.slot_lo_[sl + 1] as usize;
            for pos in lo..hi {
                if self.rank_as_[pos] != 2 {
                    continue;
                }
                let u = self.unit_at_[pos];
                if u < 0 {
                    continue;
                }
                let uu = u as usize;
                if self.cls_[uu] != c as i32 {
                    continue;
                }
                let l = self.layer_of_[uu];
                if !self.layer_can_demote(c as i32, l) {
                    continue;
                }
                let cand = HeatRanked {
                    h: self.heat_[pos],
                    rc: if l >= 0 { self.res_count_[l as usize] } else { 0 },
                    unit: u,
                };
                if best.as_ref().is_none_or(|b| colder(&cand, b)) {
                    best = Some(cand);
                }
            }
        }
        best
    }

    fn layer_can_demote(&self, c: i32, l: i32) -> bool {
        if c < 0 || l < 0 || l >= self.n_layer_ || self.params_.layer_floor_frac <= 0.0 {
            return true;
        }
        let active = self.cls_active_layers_[c as usize];
        if active < 2 {
            return true;
        }
        let floor = ((self.cls_total_res_[c as usize] as f32)
            * self.params_.layer_floor_frac
            / (active as f32)) as i32;
        let idx = (c as usize) * (self.n_layer_ as usize) + (l as usize);
        (self.cls_layer_res_[idx] - self.cls_layer_busy_res_[idx]) > floor
    }

    fn set_place(&mut self, u: usize) {
        let p = self.pos_[u] as usize;
        let vram = self.tier_[u] == Tier::VRAM;
        self.rank_as_[p] = if self.busy_[u] != 0 {
            0
        } else if vram {
            if (self.movable_[u] == 0 && self.evictable_[u] == 0) || self.pinned_[u] != 0 {
                0
            } else {
                2
            }
        } else if self.movable_[u] != 0 {
            1
        } else {
            0
        };
        self.routed_as_[p] = if vram { 2 } else { 1 };
        self.miss_bytes_[p] = if vram { 0 } else { self.bytes_[u] };
    }

    fn end_rebuild(&mut self, slot: usize) {
        let mut hot = 0.0f32;
        let mut cold = 0.0f32;
        let mut n_off = 0i32;
        let mut n_on = 0i32;
        let mut n_cold = 0i32;

        let lo = self.slot_lo_[slot] as usize;
        let hi = self.slot_lo_[slot + 1] as usize;
        for p in lo..hi {
            let r = self.rank_as_[p];
            if r == 0 {
                continue;
            }
            let h = self.heat_[p];
            if r == 2 {
                let u = self.unit_at_[p];
                if u >= 0
                    && !self.layer_can_demote(self.cls_[u as usize], self.layer_of_[u as usize])
                {
                    continue;
                }
                if n_on == 0 || h < cold {
                    cold = h;
                    n_cold = 1;
                } else if h == cold {
                    n_cold += 1;
                }
                n_on += 1;
            } else {
                if n_off == 0 || h > hot {
                    hot = h;
                }
                n_off += 1;
            }
        }
        self.end_hot_[slot] = hot;
        self.end_cold_[slot] = cold;
        self.end_n_off_[slot] = n_off;
        self.end_n_on_[slot] = n_on;
        self.end_n_cold_[slot] = n_cold;
        self.end_ok_[slot] = 1;
    }

    fn end_invalidate(&mut self, unit: i32) {
        if self.end_ok_.is_empty() {
            return;
        }
        let l = if unit >= 0 && (unit as usize) < self.layer_of_.len() {
            self.layer_of_[unit as usize]
        } else {
            -1
        };
        let slot = if l >= 0 {
            l as usize
        } else {
            self.n_layer_ as usize
        };
        self.end_ok_[slot] = 0;
    }

    fn warm(&self) -> bool {
        (self.stats_.dispatches.load(Ordering::Relaxed) as i64)
            >= (self.params_.warmup_dispatches as i64)
    }
}

// ---------------------------------------------------------------------------
// Opaque-handle C ABI (`rad_rust_heat_*`)
// ---------------------------------------------------------------------------

/// Allocates a new opaque `HeatEngine` handle.
#[no_mangle]
pub extern "C" fn rad_rust_heat_new() -> *mut c_void {
    Box::into_raw(Box::new(HeatEngine::new())).cast::<c_void>()
}

/// Frees an opaque `HeatEngine` handle created by `rad_rust_heat_new`.
///
/// # Safety
/// `h` must be null or a pointer returned by `rad_rust_heat_new` that has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_free(h: *mut c_void) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h.cast::<HeatEngine>()) });
    }
}

/// Initializes a `HeatEngine` handle from C descriptors and parameters.
///
/// # Safety
/// `h` must be a valid `HeatEngine` handle; `units` must point to `n_units` valid
/// `MoveUnitInfo` structs when `n_units > 0`; `params` may be null for defaults.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_init(
    h: *mut c_void,
    dynamic: bool,
    units: *const MoveUnitInfo,
    n_units: usize,
    params: *const HeatParams,
) -> i32 {
    if h.is_null() || (n_units > 0 && units.is_null()) {
        return RAD_E_INVAL;
    }
    let eng = unsafe { &mut *h.cast::<HeatEngine>() };
    let unit_slice = if n_units == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(units, n_units) }
    };
    let hp = if params.is_null() {
        HeatParams::default()
    } else {
        unsafe { *params }
    };
    eng.init(dynamic, unit_slice, hp)
}

/// Credits a dense routing histogram on `layer`.
///
/// # Safety
/// `h` must be a valid `HeatEngine` handle; `counts` must be valid for `n_expert` elements when
/// `n_expert > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_observe(
    h: *mut c_void,
    layer: i32,
    counts: *const i32,
    n_expert: i32,
    weight: f32,
) {
    if h.is_null() || counts.is_null() || n_expert < 0 {
        return;
    }
    let eng = unsafe { &mut *h.cast::<HeatEngine>() };
    let slice = unsafe { std::slice::from_raw_parts(counts, n_expert as usize) };
    eng.observe(layer, slice, weight);
}

/// Credits a dense routing histogram on `layer`, optionally skipping decay/credit during
/// pure NVMe prefill passes.
///
/// # Safety
/// `h` must be a valid `HeatEngine` handle; `counts` must be valid for `n_expert` elements when
/// `n_expert > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_observe_ex(
    h: *mut c_void,
    layer: i32,
    counts: *const i32,
    n_expert: i32,
    weight: f32,
    prefill: bool,
) {
    if h.is_null() || counts.is_null() || n_expert < 0 {
        return;
    }
    let eng = unsafe { &mut *h.cast::<HeatEngine>() };
    let slice = unsafe { std::slice::from_raw_parts(counts, n_expert as usize) };
    eng.observe_ex(layer, slice, weight, prefill);
}

/// Proposes swap pairs into `out_swaps` (up to `cap` entries) and writes the count to `*out_len`.
/// Any excess pairs beyond `cap` are abandoned so no unit leaks a busy flag.
///
/// # Safety
/// `h`, `out_len`, and `out_swaps` (when `cap > 0`) must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_step(
    h: *mut c_void,
    out_swaps: *mut Swap,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    if h.is_null() || out_len.is_null() || (cap > 0 && out_swaps.is_null()) {
        return RAD_E_INVAL;
    }
    let eng = unsafe { &mut *h.cast::<HeatEngine>() };
    let mut swaps = Vec::new();
    let rc = eng.step(&mut swaps);
    if rc != RAD_OK {
        unsafe { *out_len = 0 };
        return rc;
    }
    let n = swaps.len().min(cap);
    if n > 0 {
        let dst = unsafe { std::slice::from_raw_parts_mut(out_swaps, n) };
        dst.copy_from_slice(&swaps[..n]);
    }
    for &extra in &swaps[n..] {
        eng.abandon(extra);
    }
    unsafe { *out_len = n };
    RAD_OK
}

/// Updates `unit`'s tier (`0..=4`) and atomic tier mirror.
///
/// # Safety
/// `h` must be a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_set_tier(h: *mut c_void, unit: i32, tier: i32) {
    if h.is_null() {
        return;
    }
    if let Some(t) = Tier::from_i32(tier) {
        let eng = unsafe { &mut *h.cast::<HeatEngine>() };
        eng.set_tier(unit, t);
    }
}

/// Copies a relaxed snapshot of `HeatStats` into `*out`.
///
/// # Safety
/// `h` and `out` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_stats(h: *const c_void, out: *mut HeatStats) -> i32 {
    if h.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    let eng = unsafe { &*h.cast::<HeatEngine>() };
    unsafe { *out = eng.stats() };
    RAD_OK
}

/// Marks or clears `unit`'s busy flag.
///
/// # Safety
/// `h` must be a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_set_busy(h: *mut c_void, unit: i32, busy: bool) {
    if !h.is_null() {
        unsafe { &mut *h.cast::<HeatEngine>() }.set_busy(unit, busy);
    }
}

/// Releases busy guards for an unissued swap pair.
///
/// # Safety
/// `h` must be a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_abandon(h: *mut c_void, promote: i32, demote: i32) {
    if !h.is_null() {
        unsafe { &mut *h.cast::<HeatEngine>() }.abandon(Swap { promote, demote });
    }
}

/// Returns whether an SSD unit passes the `admit_heat` bar.
///
/// # Safety
/// `h` must be a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_admit_hot(h: *const c_void, unit: i32) -> bool {
    if h.is_null() {
        return false;
    }
    unsafe { &*h.cast::<HeatEngine>() }.admit_hot(unit)
}

/// Returns whether a VRAM resident unit is non-busy, non-pinned, movable/evictable,
/// and its layer is above `layer_floor_frac`.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_can_demote_unit(h: *const c_void, unit: i32) -> bool {
    if h.is_null() {
        return false;
    }
    unsafe { &*h.cast::<HeatEngine>() }.can_demote_unit(unit)
}

/// Deep-clones an opaque `HeatEngine` handle (returning null if `h` is null).
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_clone(h: *const c_void) -> *mut c_void {
    if h.is_null() {
        return std::ptr::null_mut();
    }
    let cloned = unsafe { &*h.cast::<HeatEngine>() }.clone();
    Box::into_raw(Box::new(cloned)).cast::<c_void>()
}

/// Returns whether dynamic heat placement is enabled.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_enabled(h: *const c_void) -> bool {
    !h.is_null() && unsafe { &*h.cast::<HeatEngine>() }.enabled()
}

/// Credits a sparse routing histogram (`experts`, optional `counts`) on `layer`.
///
/// # Safety
/// `h` must be valid; `experts` (and `counts` if non-null) must point to `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_observe_ids(
    h: *mut c_void,
    layer: i32,
    experts: *const i32,
    counts: *const i32,
    n: i32,
) {
    if h.is_null() || n < 0 || (n > 0 && experts.is_null()) {
        return;
    }
    let eng = unsafe { &mut *h.cast::<HeatEngine>() };
    let exp_slice = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(experts, n as usize) }
    };
    let cnt_slice = if n == 0 || counts.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(counts, n as usize) })
    };
    eng.observe_ids(layer, exp_slice, cnt_slice);
}

/// Marks whether a non-movable hot-cache unit may be evicted as a demotion victim.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_set_evictable(
    h: *mut c_void,
    unit: i32,
    evictable: bool,
) {
    if !h.is_null() {
        unsafe { &mut *h.cast::<HeatEngine>() }.set_evictable(unit, evictable);
    }
}

/// Overrides whether a unit can participate in promotions/demotions.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_set_movable(h: *mut c_void, unit: i32, movable: bool) {
    if !h.is_null() {
        unsafe { &mut *h.cast::<HeatEngine>() }.set_movable(unit, movable);
    }
}

/// Returns `unit`'s current tier (`0..=4`).
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_tier(h: *const c_void, unit: i32) -> i32 {
    if h.is_null() {
        return Tier::VRAM as i32;
    }
    unsafe { &*h.cast::<HeatEngine>() }.tier(unit) as i32
}

/// Lock-free atomic read of `unit`'s published tier (`0..=4`) safe from observer threads.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle whose `init` is not concurrently running.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_tier_published(h: *const c_void, unit: i32) -> i32 {
    if h.is_null() || unit < 0 {
        return Tier::VRAM as i32;
    }
    let ptr = h.cast::<HeatEngine>();
    let mirror = unsafe { &*std::ptr::addr_of!((*ptr).tier_pub_) };
    let u = unit as usize;
    if u >= mirror.len() {
        return Tier::VRAM as i32;
    }
    Tier::from_u8(mirror.get(u)) as i32
}

/// Returns whether `unit` is currently marked busy in flight.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_busy(h: *const c_void, unit: i32) -> bool {
    !h.is_null() && unsafe { &*h.cast::<HeatEngine>() }.busy(unit)
}

/// Returns whether `unit` is marked evictable.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_evictable(h: *const c_void, unit: i32) -> bool {
    !h.is_null() && unsafe { &*h.cast::<HeatEngine>() }.evictable(unit)
}

/// Returns `unit`'s current heat value.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_heat(h: *const c_void, unit: i32) -> f32 {
    if h.is_null() {
        return 0.0;
    }
    unsafe { &*h.cast::<HeatEngine>() }.heat(unit)
}

/// Returns resident unit count in `unit`'s layer.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_layer_residents(h: *const c_void, unit: i32) -> i32 {
    if h.is_null() {
        return 0;
    }
    unsafe { &*h.cast::<HeatEngine>() }.layer_residents(unit)
}

/// Picks the best single swap pair without marking units busy.
///
/// # Safety
/// `h` and `out` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_pick(h: *const c_void, out: *mut Swap) -> bool {
    if h.is_null() || out.is_null() {
        return false;
    }
    let mut sw = Swap::default();
    if unsafe { &*h.cast::<HeatEngine>() }.pick(&mut sw) {
        unsafe { *out = sw };
        true
    } else {
        false
    }
}

/// Proposes all swaps for the current step and delivers them via `cb(ctx, ptr, len)`.
///
/// # Safety
/// `h` must be a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_step_cb(
    h: *mut c_void,
    cb: extern "C" fn(*mut c_void, *const Swap, usize),
    ctx: *mut c_void,
) -> i32 {
    if h.is_null() {
        return RAD_E_INVAL;
    }
    let eng = unsafe { &mut *h.cast::<HeatEngine>() };
    let mut swaps = Vec::new();
    let rc = eng.step(&mut swaps);
    if rc == RAD_OK {
        cb(ctx, swaps.as_ptr(), swaps.len());
    }
    rc
}

/// Renders the exit banner report via `cb(ctx, ptr, len)`.
///
/// # Safety
/// `h` must be null or a valid `HeatEngine` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_heat_report(
    h: *const c_void,
    cb: extern "C" fn(*mut c_void, *const u8, usize),
    ctx: *mut c_void,
) {
    let text = if h.is_null() {
        "heat engine: off (static placement); residency and therefore the summation \
         order are fixed for the run\n"
            .to_string()
    } else {
        unsafe { &*h.cast::<HeatEngine>() }.report()
    };
    cb(ctx, text.as_ptr(), text.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_moe_units(n_layer: i32, n_expert: i32, vram_per_layer: i32) -> Vec<MoveUnitInfo> {
        let mut units = Vec::new();
        for l in 0..n_layer {
            for e in 0..n_expert {
                units.push(MoveUnitInfo {
                    layer: l,
                    expert: e,
                    slab_class: 0,
                    bytes: 1 << 20,
                    tier: if e < vram_per_layer {
                        Tier::VRAM
                    } else {
                        Tier::HostPinned
                    },
                    movable: true,
                    pinned: false,
                });
            }
        }
        units
    }

    fn repeated_picks(ref_eng: &mut HeatEngine, moves: i32) -> Vec<Swap> {
        let mut want = Vec::new();
        for _ in 0..moves {
            let mut sw = Swap::default();
            if !ref_eng.pick(&mut sw) {
                break;
            }
            ref_eng.set_busy(sw.promote, true);
            ref_eng.set_busy(sw.demote, true);
            want.push(sw);
        }
        want
    }

    struct Rnd(u32);
    impl Rnd {
        fn next(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % n
        }
    }

    #[test]
    fn decay_and_credit_cap_match_policy() {
        let units = make_moe_units(1, 8, 4);
        let mut h = HeatEngine::new();
        let hp = HeatParams {
            credit_cap: 512.0,
            ..HeatParams::default()
        };
        assert_eq!(h.init(true, &units, hp), RAD_OK);
        assert!(h.enabled());

        // 10x cap (5120 total) scales each count by 0.1.
        h.observe_ids(0, &[4, 5], Some(&[4000, 1120]));
        assert!((h.heat(4) - 400.0).abs() < 1e-3);
        assert!((h.heat(5) - 112.0).abs() < 1e-3);

        // Uncapped histogram decays prior heats first and credits in full.
        h.observe_ids(0, &[6], Some(&[12]));
        assert_eq!(h.heat(6), 12.0);
        assert!((h.heat(4) - 400.0 * hp.decay).abs() < 1e-3);
    }

    #[test]
    fn padded_lanes_decay_across_irregular_expert_counts() {
        // Test 1, 5, 17, 33 experts (non-multiples of 16) + holes + extra no-layer units.
        let n_ex = [5usize, 17, 33, 16, 1];
        let mut units = Vec::new();
        let mut by_expert = vec![Vec::new(); 5];
        for (l, &cnt) in n_ex.iter().enumerate() {
            by_expert[l].resize(cnt, -1i32);
            for e in 0..cnt {
                if l == 2 && (e == 7 || e == 20) {
                    continue; // hole
                }
                let u = units.len() as i32;
                by_expert[l][e] = u;
                units.push(MoveUnitInfo {
                    layer: l as i32,
                    expert: e as i32,
                    slab_class: 0,
                    bytes: ((1 + l * 64 + e) as i64) << 10,
                    tier: if u % 3 == 0 {
                        Tier::VRAM
                    } else {
                        Tier::HostPinned
                    },
                    movable: e % 7 != 6,
                    pinned: false,
                });
            }
        }
        units.push(MoveUnitInfo {
            layer: -1,
            expert: -1,
            slab_class: 0,
            bytes: 11 << 10,
            tier: Tier::HostPinned,
            movable: true,
            pinned: false,
        });

        let hp = HeatParams {
            moves_per_step: 3,
            ..HeatParams::default()
        };
        let mut h = HeatEngine::new();
        assert_eq!(h.init(true, &units, hp), RAD_OK);

        let mut want = vec![0.0f32; units.len()];
        let mut routed = 0u64;
        let mut resident = 0u64;
        let mut stream = 0u64;
        let mut rnd = Rnd(0x9E37_79B9);

        for _ in 0..100 {
            for (l, &cnt) in n_ex.iter().enumerate() {
                if rnd.next(6) == 0 {
                    continue;
                }
                let n = (cnt as i32 + rnd.next(9) as i32 - 4).max(0) as usize;
                let mut counts = vec![0i32; n];
                for c in &mut counts {
                    *c = if rnd.next(3) == 0 {
                        rnd.next(7) as i32 - 1
                    } else {
                        0
                    };
                }
                let w = if rnd.next(4) == 0 { 3.0f32 } else { 1.0f32 };
                let passes = if w >= 1.0 { (w + 0.5) as u64 } else { 1 };
                h.observe(l as i32, &counts, w);
                for (u, mu) in units.iter().enumerate() {
                    if mu.layer == l as i32 {
                        want[u] *= hp.decay;
                    }
                }
                for e in 0..n.min(cnt) {
                    let u = by_expert[l][e];
                    if u < 0 || counts[e] <= 0 {
                        continue;
                    }
                    let uu = u as usize;
                    want[uu] += (counts[e] as f32) * w;
                    routed += passes;
                    if h.tier(u) == Tier::VRAM {
                        resident += passes;
                    } else {
                        stream += (units[uu].bytes as u64) * passes;
                    }
                }
            }
            for (u, mu) in units.iter().enumerate() {
                if mu.movable {
                    assert_eq!(h.heat(u as i32), want[u]);
                }
            }
            let st = h.stats();
            assert_eq!(st.routed, routed);
            assert_eq!(st.routed_resident, resident);
            assert_eq!(st.stream_bytes, stream);

            let mut ref_eng = h.clone();
            let expected = repeated_picks(&mut ref_eng, hp.moves_per_step);
            let mut got = Vec::new();
            assert_eq!(h.step(&mut got), RAD_OK);
            assert_eq!(got, expected);
            for sw in got {
                if rnd.next(4) == 0 {
                    h.abandon(sw);
                } else {
                    h.set_tier(sw.promote, Tier::VRAM);
                    h.set_tier(sw.demote, Tier::HostPinned);
                    h.set_busy(sw.promote, false);
                    h.set_busy(sw.demote, false);
                }
            }
        }
    }

    #[test]
    fn hysteresis_and_min_gain_prevent_alternating_thrash() {
        let run = |hp: HeatParams| -> u64 {
            let units = make_moe_units(1, 8, 4);
            let mut h = HeatEngine::new();
            assert_eq!(h.init(true, &units, hp), RAD_OK);
            let resident = [0, 1, 2, 3];
            let pooled = [4, 5, 6, 7];
            let ones = [1, 1, 1, 1];
            let mut proposed = 0u64;
            for step_idx in 0..200 {
                let ids = if (step_idx & 1) != 0 {
                    &pooled
                } else {
                    &resident
                };
                h.observe_ids(0, ids, Some(&ones));
                let mut sw = Vec::new();
                assert_eq!(h.step(&mut sw), RAD_OK);
                proposed += sw.len() as u64;
                for s in sw {
                    h.abandon(s);
                }
            }
            proposed
        };

        let guarded = run(HeatParams::default());
        let unguarded = run(HeatParams {
            hysteresis: 1.0,
            min_gain: 0.0,
            ..HeatParams::default()
        });
        assert_eq!(guarded, 0);
        assert!(unguarded > 100);
    }

    #[test]
    fn step_matches_repeated_picks_per_class_without_cross_class_swaps() {
        // Two classes: even experts class 0, odd experts class 1 across 4 layers.
        let mut units = Vec::new();
        for l in 0..4 {
            for e in 0..16 {
                units.push(MoveUnitInfo {
                    layer: l,
                    expert: e,
                    slab_class: e % 2,
                    bytes: if e % 2 == 0 { 3 << 20 } else { 2 << 20 },
                    tier: if e < 8 {
                        Tier::VRAM
                    } else {
                        Tier::HostPinned
                    },
                    movable: true,
                    pinned: false,
                });
            }
        }

        let mut rnd = Rnd(0x2545_F491);
        let mut total_proposed = 0usize;
        for _ in 0..200 {
            let hp = HeatParams {
                moves_per_step: 1 + rnd.next(6) as i32,
                min_gain: rnd.next(3) as f32,
                hysteresis: 1.0 + 0.25 * (rnd.next(3) as f32),
                ..HeatParams::default()
            };
            let mut h = HeatEngine::new();
            assert_eq!(h.init(true, &units, hp), RAD_OK);
            let n_unit = units.len() as i32;
            for _ in 0..6 {
                let u = rnd.next(n_unit as u32) as i32;
                let next_t = if h.tier(u) == Tier::VRAM {
                    Tier::HostPinned
                } else {
                    Tier::VRAM
                };
                h.set_tier(u, next_t);
            }
            for l in 0..4 {
                let mut counts = [0i32; 16];
                let only = rnd.next(3) as i32;
                for e in 0..16 {
                    counts[e] = if only < 2 && (e as i32 % 2) != only {
                        0
                    } else {
                        rnd.next(5) as i32
                    };
                }
                h.observe(l, &counts, 1.0);
            }
            for _ in 0..5 {
                h.set_busy(rnd.next(n_unit as u32) as i32, true);
            }

            let mut ref_eng = h.clone();
            let mut want = Vec::new();
            let mut per = [0i32; 2];
            let mut aside = vec![false; units.len()];
            for _ in 0..units.len() {
                let mut sw = Swap::default();
                if !ref_eng.pick(&mut sw) {
                    break;
                }
                ref_eng.set_busy(sw.promote, true);
                ref_eng.set_busy(sw.demote, true);
                let cls = units[sw.promote as usize].slab_class as usize;
                if per[cls] >= hp.moves_per_step {
                    aside[sw.promote as usize] = true;
                    aside[sw.demote as usize] = true;
                    continue;
                }
                per[cls] += 1;
                want.push(sw);
            }

            let mut got = Vec::new();
            assert_eq!(h.step(&mut got), RAD_OK);
            assert_eq!(got, want);
            for u in 0..units.len() {
                if !aside[u] {
                    assert_eq!(h.busy(u as i32), ref_eng.busy(u as i32));
                }
            }
            for &sw in &got {
                assert_eq!(
                    units[sw.promote as usize].slab_class,
                    units[sw.demote as usize].slab_class
                );
            }
            total_proposed += got.len();
        }
        assert!(total_proposed > 0);
    }

    #[test]
    fn layer_floor_protects_layer_from_being_stripped() {
        // 2 layers, 8 experts each: layer 0 has 6 residents (units 0..6), layer 1 has 2 (units 8..10).
        // Mean residents = 4.0; with layer_floor_frac = 0.85, floor = int(8 * 0.85 / 2) = 3.
        // Layer 1 (2 <= 3) is protected even when its residents are colder (heat 0) than layer 0's (heat 2).
        let mut units = Vec::new();
        for l in 0..2 {
            let res = if l == 0 { 6 } else { 2 };
            for e in 0..8 {
                units.push(MoveUnitInfo {
                    layer: l,
                    expert: e,
                    slab_class: 0,
                    bytes: 1 << 20,
                    tier: if e < res { Tier::VRAM } else { Tier::HostPinned },
                    movable: true,
                    pinned: false,
                });
            }
        }
        let mut h = HeatEngine::new();
        let hp = HeatParams {
            layer_floor_frac: 0.85,
            moves_per_step: 4,
            ..HeatParams::default()
        };
        assert_eq!(h.init(true, &units, hp), RAD_OK);

        // Warm all 6 residents of layer 0 to heat ~2.0; keep layer 1 residents at heat 0.0 and
        // heat pooled expert 7 of layer 1 to 10.0.
        h.observe_ids(0, &[0, 1, 2, 3, 4, 5], Some(&[2, 2, 2, 2, 2, 2]));
        h.observe_ids(1, &[7], Some(&[10]));

        let mut picked = Swap::default();
        assert!(h.pick(&mut picked));
        assert_eq!(picked.promote, 8 + 7);
        assert!(picked.demote >= 0 && picked.demote < 6);

        let mut sw = Vec::new();
        assert_eq!(h.step(&mut sw), RAD_OK);
        assert_eq!(sw.len(), 1);
        assert_eq!(sw[0], picked);
    }

    #[test]
    fn readmit_distinct_tier_mirror_and_admit_hot_tracking() {
        let mut units = make_moe_units(1, 4, 2);
        units[3].tier = Tier::SSD;
        units[3].movable = false;

        let mut h = HeatEngine::new();
        assert_eq!(h.init(true, &units, HeatParams::default()), RAD_OK);
        assert_eq!(h.tier_published(0), Tier::VRAM);
        assert_eq!(h.tier_published(2), Tier::HostPinned);
        assert!(!h.admit_hot(3));

        // Demote unit 0 -> HostPinned, then promote back -> VRAM (readmit + distinct).
        h.set_tier(0, Tier::HostPinned);
        assert_eq!(h.tier_published(0), Tier::HostPinned);
        h.set_tier(0, Tier::VRAM);
        assert_eq!(h.tier_published(0), Tier::VRAM);

        // Promote unit 2 first time (distinct, not a readmit).
        h.set_tier(2, Tier::VRAM);

        // Heat SSD unit 3 past default admit_heat (8.0).
        h.observe_ids(0, &[3], Some(&[10]));
        assert!(h.admit_hot(3));
        h.set_busy(3, true);
        assert!(!h.admit_hot(3));
        h.set_busy(3, false);
        assert!(h.admit_hot(3));

        let st = h.stats();
        assert_eq!(st.demotions, 1);
        assert_eq!(st.promotions, 2);
        assert_eq!(st.readmits, 1);
        assert_eq!(st.distinct_promoted, 2);
    }

    #[test]
    fn c_abi_opaque_handle_lifecycle() {
        let units = make_moe_units(1, 4, 2);
        let hp = HeatParams::default();
        unsafe {
            let h = rad_rust_heat_new();
            assert!(!h.is_null());
            assert_eq!(
                rad_rust_heat_init(h, true, units.as_ptr(), units.len(), &hp),
                RAD_OK
            );
            let counts = [0i32, 0, 12, 1];
            rad_rust_heat_observe(h, 0, counts.as_ptr(), counts.len() as i32, 1.0);

            let mut swaps = [Swap::default(); 4];
            let mut n_swaps: usize = 0;
            assert_eq!(
                rad_rust_heat_step(h, swaps.as_mut_ptr(), swaps.len(), &mut n_swaps),
                RAD_OK
            );
            assert_eq!(n_swaps, 1);
            assert_eq!(swaps[0].promote, 2);
            assert!(swaps[0].demote == 0 || swaps[0].demote == 1);

            rad_rust_heat_set_tier(h, swaps[0].promote, Tier::VRAM as i32);
            rad_rust_heat_set_tier(h, swaps[0].demote, Tier::HostPinned as i32);
            rad_rust_heat_abandon(h, swaps[0].promote, swaps[0].demote);

            let mut st = HeatStats::default();
            assert_eq!(rad_rust_heat_stats(h, &mut st), RAD_OK);
            assert_eq!(st.dispatches, 1);
            assert_eq!(st.proposed, 1);
            assert_eq!(st.promotions, 1);
            assert_eq!(st.demotions, 1);

            rad_rust_heat_free(h);
        }
    }

    #[test]
    fn step_falls_back_past_top_k_when_layer_floor_blocks_cold() {
        // 3 layers x 4 experts/layer = 12 units (moves_per_step = 2 -> top-k cold list is length 2).
        // Layer 0 starts hot (all 4 resident, mean 2.0 * floor 0.5 = 1), wait: let's put 6 resident:
        // L0: 4 resident (all 4 initially cold in L0 -> protected once floor 1 reached if 2 busy),
        // L1: 2 resident (heat 50, 60 -> demotable past floor 1 -> only 1 demotable above top-k!),
        // L2: 0 resident, all 4 off-card (2 very hot at 200, 190).
        // Put 2 units in L0 with lowest heat 1, 2 (both blocked by layer_floor? No: L0 has 4 > floor 1!).
        // Make L0 have 1 resident (at floor!), L1 have 4 resident, L2 have 1 resident (heat 0, blocked),
        // wait: rank_cold keeps up to k=2 coldest demotable units ONLY? No, step() inserts only
        // layer_can_demote into rank_cold_ BEFORE loop, EXCEPT if set_busy demotes layer during loop!
        // Specifically: 2 units in L1 have identical low heat 1.0, 2.0 (rank_cold size = k = 2),
        // floor = 1 (total 6 * 0.5 / 3 = 1 -> only 3 demotable in L1? Put floor = int(8*0.8/3)=2,
        // so L1 (3 residents) allows 1 demotion and L0 (3 residents) allows 1 demotion).
        let mut units = Vec::new();
        for l in 0..3i32 {
            for e in 0..4i32 {
                // Make L0 have 3 residents (floor 2 -> 1 demotable), L1 have 3 residents, L2 have 0.
                let on_vram = l < 2 && e < 3;
                units.push(MoveUnitInfo {
                    tier: if on_vram { Tier::VRAM } else { Tier::HostPinned },
                    layer: l,
                    expert: e,
                    slab_class: 0,
                    bytes: 4096,
                    movable: true,
                    pinned: false,
                });
            }
        }
        let hp = HeatParams {
            decay: 1.0,
            hysteresis: 1.0,
            min_gain: 1.0,
            layer_floor_frac: 0.75,
            moves_per_step: 2,
            credit_cap: 100.0,
            admit_heat: 0.0,
            warmup_dispatches: 0,
        };
        let mut h = HeatEngine::new();
        assert_eq!(h.init(true, &units, hp), RAD_OK);
        // Active layers are all 3 because L2 has movable units? Active = cls_has_layer (=3).
        // Total residents = 6 -> floor = int(6 * 0.75 / 3) = 1 -> each layer stops at 1 resident.
        // Give L0 units heats [1, 2, 3] -> rank_cold (k=2) fills entirely from L0!
        // Make L0 busy on 1 unit so once 1st swap demotes L0's coldest (1), L0 drops to busy_res=2 -> 3-2=1 <= floor!
        h.observe_ids(0, &[0, 1, 2], Some(&[1, 2, 5]));
        h.observe_ids(1, &[0, 1, 2], Some(&[10, 11, 12]));
        h.observe_ids(2, &[0, 1], Some(&[200, 190]));
        h.set_busy(2, true); // 1 resident in L0 is already busy (unavailable & counts against floor)
        let mut swaps = Vec::new();
        assert_eq!(h.step(&mut swaps), RAD_OK);
        // First swap promotes L2 unit 8 and demotes L0 unit 0 (now L0 has res=3, busy=2 -> 3-2=1 == floor).
        // Second swap cannot take L0 unit 1 because of cls_layer_busy_res_, so find_next_cold must scan
        // beyond top-k rank_cold and pick L1 unit 4!
        assert_eq!(swaps.len(), 2);
        assert_eq!(swaps[0].demote, 0);
        assert_eq!(swaps[1].demote, 4);
    }
}
