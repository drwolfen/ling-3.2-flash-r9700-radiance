//! SuffixDecoding proposal and frequency scoring mirroring `core/sched/suffix.h`.

use std::mem::size_of;
use std::slice;
use std::sync::OnceLock;

use crate::ngram::{token_seq_from_raw, NgramIndex, TokenSeq};

/// Cached check for `RADIANCE_SAM_PROGRESSION=1`, enabling stride-1 arithmetic progression
/// proposals when verbatim suffix matching finds no continuation.
fn sam_progression_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RADIANCE_SAM_PROGRESSION")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"))
    })
}

/// Optional vocabulary table mapping ASCII single-digit tokens `'0'..'9'` (or small non-negative
/// integer tokens) to their numeric values and token IDs, used to bound stride-1 arithmetic
/// progressions safely without overflowing `'9'` into non-digit tokens.
#[derive(Debug, Clone, Default)]
pub struct DigitVocabTable {
    digit_ids: [i32; 10],
    valid: bool,
}

impl DigitVocabTable {
    /// Constructs a validated `'0'..'9'` digit token table.
    pub fn from_digits(digit_ids: [i32; 10]) -> Self {
        let valid = digit_ids.iter().all(|&id| id >= 0);
        Self { digit_ids, valid }
    }

    /// Returns the numeric value `0..=9` for `id`, if registered.
    #[inline]
    pub fn digit_value(&self, id: i32) -> Option<u8> {
        if !self.valid {
            return None;
        }
        self.digit_ids
            .iter()
            .position(|&tok| tok == id)
            .map(|p| p as u8)
    }

    /// Returns the next digit token ID (`d + 1`) if `id` is `'0'..'8'`.
    #[inline]
    pub fn next_digit(&self, id: i32) -> Option<i32> {
        let d = self.digit_value(id)?;
        if d < 9 {
            Some(self.digit_ids[(d + 1) as usize])
        } else {
            None
        }
    }
}

/// Detects a periodic stride-1 arithmetic progression at the tail of `seq`:
/// three consecutive blocks of period `p` (`2 <= p <= 24`) that are identical at every position
/// except one counter slot `var_pos` where `t1 == t0 + 1` and `t2 == t1 + 1` (either validated
/// via `digits` or bounded to a conservative short run of contiguous BPE digit IDs).
/// When matched, proposes up to `max_rows` continuation tokens for the next period(s).
pub fn propose_stride1_progression(
    seq: &TokenSeq<'_>,
    digits: Option<&DigitVocabTable>,
    min_match: i32,
    max_rows: i32,
    out: &mut [i32],
) -> SuffixOut {
    let mut r = SuffixOut::default();
    let l = seq.size();
    if l < 6 || max_rows < 1 || out.len() < max_rows as usize {
        return r;
    }
    let max_p = ((l / 3) as usize).min(24);
    for p in 2..=max_p {
        let p_i64 = p as i64;
        let b2 = l - p_i64;
        let b1 = l - 2 * p_i64;
        let b0 = l - 3 * p_i64;
        let mut var_pos: Option<usize> = None;
        let mut ok = true;
        for j in 0..p {
            let j_i64 = j as i64;
            let t0 = seq.get(b0 + j_i64);
            let t1 = seq.get(b1 + j_i64);
            let t2 = seq.get(b2 + j_i64);
            if t0 == t1 && t1 == t2 {
                continue;
            }
            let step_ok = if let Some(tbl) = digits.filter(|d| d.valid) {
                tbl.next_digit(t0) == Some(t1) && tbl.next_digit(t1) == Some(t2)
            } else {
                t1.checked_sub(t0) == Some(1) && t2.checked_sub(t1) == Some(1)
            };
            if step_ok && var_pos.is_none() {
                var_pos = Some(j);
            } else {
                ok = false;
                break;
            }
        }
        let Some(vp) = var_pos else {
            continue;
        };
        if !ok {
            continue;
        }
        // Require the repeating context to satisfy min_match (2 * p - 1 matching template tokens).
        let match_len = (2 * p - 1) as i32;
        if match_len < min_match {
            continue;
        }
        // Advance counter one step and emit the next period's tokens.
        let mut cur_val = seq.get(b2 + vp as i64);
        let next_val = if let Some(tbl) = digits.filter(|d| d.valid) {
            match tbl.next_digit(cur_val) {
                Some(nv) => nv,
                None => continue,
            }
        } else {
            // Without a DigitVocabTable, avoid stepping past a 7-step contiguous digit run.
            let mut back_steps = 2i32;
            let mut probe = b0 - p_i64;
            while probe >= 0 && back_steps < 7 {
                let prev = seq.get(probe + vp as i64);
                if seq.get(probe + p_i64 + vp as i64).checked_sub(prev) == Some(1) {
                    back_steps += 1;
                    probe -= p_i64;
                } else {
                    break;
                }
            }
            if back_steps >= 7 {
                continue;
            }
            match cur_val.checked_add(1) {
                Some(nv) => nv,
                None => continue,
            }
        };
        cur_val = next_val;
        let emit = (max_rows as usize).min(p);
        for j in 0..emit {
            out[j] = if j == vp {
                cur_val
            } else {
                seq.get(b2 + j as i64)
            };
        }
        r.n = emit as i32;
        r.match_len = match_len;
        r.score = 0.75;
        r.expect = 0.75 * (emit as f32);
        return r;
    }
    r
}

/// Output of a `SuffixIndex::propose` query, matching `rad::SuffixIndex::Out`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SuffixOut {
    /// Number of tokens proposed.
    pub n: i32,
    /// How far the match behind the proposal runs back (`>= min_match`).
    pub match_len: i32,
    /// Path score `D` of the last proposed node.
    pub score: f32,
    /// Expected accepted tokens (`sum` of `D` along the proposed chain).
    pub expect: f32,
}

/// Open-addressed 64-bit hash-count table storing `(key << 32) | count` entries.
#[derive(Debug, Clone, Default)]
struct Table {
    t: Vec<u64>,
    mask: u64,
    n: i64,
}

impl Table {
    fn clear(&mut self) {
        self.t = Vec::new();
        self.mask = 0;
        self.n = 0;
    }

    #[inline]
    fn key_of(h: u64) -> u32 {
        ((h >> 32) as u32) | 1u32
    }

    #[inline]
    fn start(key: u32) -> u64 {
        ((key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15u64)) >> 29
    }

    fn get(&self, h: u64) -> u32 {
        if self.t.is_empty() {
            return 0;
        }
        let key = Self::key_of(h);
        let mut i = Self::start(key) & self.mask;
        loop {
            let e = self.t[i as usize];
            if e == 0 {
                return 0;
            }
            if (e >> 32) as u32 == key {
                return e as u32;
            }
            i = (i + 1) & self.mask;
        }
    }

    fn bump(&mut self, h: u64) {
        if self.t.is_empty() || ((self.n + 1) as u64) * 2 > self.mask + 1 {
            self.grow();
        }
        let key = Self::key_of(h);
        let mut i = Self::start(key) & self.mask;
        loop {
            let e = self.t[i as usize];
            if e == 0 {
                self.t[i as usize] = ((key as u64) << 32) | 1u64;
                self.n += 1;
                return;
            }
            if (e >> 32) as u32 == key {
                if (e as u32) != 0xffff_ffffu32 {
                    self.t[i as usize] = e + 1;
                }
                return;
            }
            i = (i + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let cap = if self.t.is_empty() {
            1024u64
        } else {
            (self.mask + 1) * 2
        };
        let old = std::mem::replace(&mut self.t, vec![0u64; cap as usize]);
        self.mask = cap - 1;
        for e in old {
            if e == 0 {
                continue;
            }
            let mut i = Self::start((e >> 32) as u32) & self.mask;
            loop {
                if self.t[i as usize] == 0 {
                    self.t[i as usize] = e;
                    break;
                }
                i = (i + 1) & self.mask;
            }
        }
    }
}

/// Anti-thrashing gate for SuffixDecoding preemption against GPU draft heads.
#[derive(Debug, Clone)]
pub struct SuffixGate {
    pub acc_ema: f32,
    pub miss_streak: u32,
    pub cooldown: u32,
    pub steps: u32,
    pub good_steps: u32,
    pub last_rejected: bool,
    pub sfx_burst_max: u32,
    pub v2: bool,
}

impl Default for SuffixGate {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixGate {
    pub fn new() -> Self {
        let v2 = match std::env::var("RADIANCE_SUFFIX_GATE_V2") {
            Ok(v) => {
                let s = v.trim();
                !(s == "0" || s.eq_ignore_ascii_case("false"))
            }
            Err(_) => true,
        };
        let burst = std::env::var("RADIANCE_DRAFT_SUFFIX_BURST_MAX")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(12)
            .max(1);
        Self {
            acc_ema: 0.90,
            miss_streak: 0,
            cooldown: 0,
            steps: 0,
            good_steps: 0,
            last_rejected: false,
            sfx_burst_max: burst,
            v2,
        }
    }

    pub fn reset(&mut self) {
        self.acc_ema = 0.90;
        self.miss_streak = 0;
        self.cooldown = 0;
        self.steps = 0;
        self.good_steps = 0;
        self.last_rejected = false;
    }

    pub fn observe_head(&mut self) {
        self.last_rejected = false;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn should_preempt(
        &mut self,
        prop_len: usize,
        match_len: usize,
        expect: f32,
        min_match: usize,
        min_expect: f32,
        head_active: bool,
        head_exp_acc: f32,
        head_cost_ms: f32,
        sfx_cost_ms: f32,
        min_gain: f32,
    ) -> bool {
        if prop_len < min_match || expect < min_expect {
            return false;
        }
        if head_active {
            // Allow cold-start match_len == min_match on step 0 unless previously rejected;
            // tighten anchor requirement after misses/rejections to prevent MTP thrashing.
            let mut req_match = if self.steps == 0 && self.miss_streak == 0 && !self.last_rejected {
                min_match
            } else if self.steps > 0 && self.miss_streak == 0 && self.acc_ema >= 0.80 {
                min_match + 1
            } else {
                min_match + 2
            };
            if self.v2 && self.last_rejected {
                req_match = req_match.max(min_match + 3);
            }
            if match_len < req_match {
                if self.cooldown > 0 {
                    self.cooldown -= 1;
                }
                return false;
            }
        }
        let proven_verbatim_relock =
            self.v2 && self.good_steps >= 2 && match_len >= 12 && prop_len >= 8 && expect >= 8.0;
        if self.cooldown > 0 {
            if proven_verbatim_relock
                || (match_len >= min_match + 2
                    && prop_len >= min_match + 2
                    && self.acc_ema >= 0.65)
            {
                self.cooldown = 0;
            } else {
                self.cooldown -= 1;
                return false;
            }
        }
        let eff_acc = if proven_verbatim_relock {
            self.acc_ema.max(0.85)
        } else {
            self.acc_ema
        };
        let eff_expect = expect * eff_acc;
        if eff_expect < min_expect {
            return false;
        }
        if !head_active {
            return true;
        }
        if eff_expect <= head_exp_acc {
            return false;
        }
        let sfx_u = (1.0 + eff_expect) / sfx_cost_ms.max(1.0);
        let head_u = (1.0 + head_exp_acc.max(0.0)) / head_cost_ms.max(1.0);
        sfx_u >= head_u * min_gain
    }

    pub fn observe(&mut self, nd: u32, k: u32) {
        if nd == 0 {
            return;
        }
        let rate = k as f32 / nd as f32;
        let alpha = if self.v2 && self.good_steps >= 3 && self.miss_streak == 0 {
            0.25
        } else {
            0.45
        };
        self.acc_ema = (1.0 - alpha) * self.acc_ema + alpha * rate;
        self.steps += 1;
        self.last_rejected = k == 0 || (k < nd && (nd - k) >= 4 && k * 2 >= nd);
        if k >= 4 && k * 2 >= nd {
            self.good_steps += 1;
        }
        if k < 2 || k * 2 < nd {
            self.miss_streak += 1;
            self.cooldown = 16u32.min(2u32 << (self.miss_streak - 1).min(3));
        } else {
            self.miss_streak = 0;
            self.cooldown = 0;
        }
    }
}

/// Incremental per-request suffix matcher and follower frequency scorer.
#[derive(Debug, Clone, Default)]
pub struct SuffixIndex {
    ix: NgramIndex,
    followed: Table,
    follow: Table,
    filled: i64,
    k: i32,
    gate: SuffixGate,
    digits: Option<DigitVocabTable>,
}

impl SuffixIndex {
    /// Additional pattern lengths above `min_match` searched by `NgramIndex`.
    pub const K_EXTRA: i32 = 3;
    /// Maximum supported `min_match` context length.
    pub const K_MAX_K: usize = 12;

    /// Creates an empty `SuffixIndex`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets the index and binds it to sequence `owner`.
    pub fn reset(&mut self, owner: u64) {
        self.ix.reset(owner);
        self.followed.clear();
        self.follow.clear();
        self.filled = 0;
        self.k = 0;
        self.gate.reset();
    }

    /// Sequence owner id this index tracks.
    #[inline]
    pub fn owner(&self) -> u64 {
        self.ix.owner()
    }

    /// Number of positions already counted into the frequency tables.
    #[inline]
    pub fn indexed(&self) -> i64 {
        self.filled
    }

    /// Total heap capacity in bytes across the n-gram and frequency tables.
    #[inline]
    pub fn bytes(&self) -> usize {
        self.ix.bytes()
            + (self.followed.t.capacity() + self.follow.t.capacity()) * size_of::<u64>()
    }

    #[inline]
    fn mix(mut h: u64, v: u64) -> u64 {
        h ^= v
            .wrapping_add(0x9e37_79b9_7f4a_7c15u64)
            .wrapping_add(h << 6)
            .wrapping_add(h >> 2);
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccdu64);
        h ^= h >> 32;
        h
    }

    #[inline]
    fn hash_ctx(t: &[i32]) -> u64 {
        let mut h = 0x8422_2325_cbf2_9ce4u64;
        for &tok in t {
            h = Self::mix(h, (tok as u32) as u64);
        }
        h
    }

    fn index_to(&mut self, seq: &TokenSeq<'_>, upto: i64) {
        let k_usize = self.k as usize;
        let k = self.k as i64;
        let mut win = [0i32; Self::K_MAX_K];
        let start = self.filled.max(k);
        for e in start..upto {
            for (i, slot) in win[..k_usize].iter_mut().enumerate() {
                *slot = seq.get(e - k + i as i64);
            }
            let h = Self::hash_ctx(&win[..k_usize]);
            self.followed.bump(h);
            self.follow
                .bump(Self::mix(h, (seq.get(e) as u32) as u64));
        }
        self.filled = upto;
    }

    /// Proposes up to `max_rows` tokens into `out`, scored by conditional follower frequencies.
    pub fn propose(
        &mut self,
        seq: &TokenSeq<'_>,
        owner: u64,
        min_match: i32,
        max_rows: i32,
        min_score: f32,
        out: &mut [i32],
    ) -> SuffixOut {
        let mut r = SuffixOut::default();
        if min_match < 1
            || min_match > Self::K_MAX_K as i32
            || max_rows < 1
            || seq.size() <= min_match as i64
            || out.len() < max_rows as usize
        {
            return r;
        }
        if self.ix.owner() != owner || self.k != min_match {
            self.reset(owner);
            self.k = min_match;
        }
        let l = seq.size();
        if l < self.filled {
            self.reset(owner);
            self.k = min_match;
        }
        self.index_to(seq, l);

        let mut match_len = 0i32;
        let n = self.ix.propose(
            seq,
            min_match,
            min_match + Self::K_EXTRA,
            max_rows,
            out,
            Some(&mut match_len),
            64,
        );
        if n <= 0 {
            if sam_progression_enabled() {
                return propose_stride1_progression(
                    seq,
                    self.digits.as_ref(),
                    min_match,
                    max_rows,
                    out,
                );
            }
            return r;
        }

        let k_usize = self.k as usize;
        let k_i64 = self.k as i64;
        let mut win = [0i32; Self::K_MAX_K];
        for (i, slot) in win[..k_usize].iter_mut().enumerate() {
            *slot = seq.get(l - k_i64 + i as i64);
        }

        let mut d: f32 = 1.0;
        let mut sum: f32 = 0.0;
        let mut m: i32 = 0;
        while m < n {
            let h = Self::hash_ctx(&win[..k_usize]);
            let a = self.followed.get(h);
            let b = self
                .follow
                .get(Self::mix(h, (out[m as usize] as u32) as u64));
            if a == 0 || b == 0 {
                break;
            }
            let c = (b as f32) / (a as f32);
            if d * c < min_score {
                break;
            }
            d *= c;
            sum += d;
            for i in 0..k_usize - 1 {
                win[i] = win[i + 1];
            }
            win[k_usize - 1] = out[m as usize];
            m += 1;
        }

        r.n = m;
        r.match_len = match_len;
        r.score = if m > 0 { d } else { 0.0 };
        r.expect = sum;
        r
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_suffix_new() -> *mut SuffixIndex {
    Box::into_raw(Box::new(SuffixIndex::new()))
}

/// # Safety
/// `s` must be null or a pointer returned by `rad_rust_suffix_new` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_free(s: *mut SuffixIndex) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

/// # Safety
/// `s` must be null or a valid pointer to `SuffixIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_reset(s: *mut SuffixIndex, owner: u64) {
    if let Some(idx) = s.as_mut() {
        idx.reset(owner);
    }
}

/// # Safety
/// `s` must be null or a valid pointer to `SuffixIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_owner(s: *const SuffixIndex) -> u64 {
    s.as_ref().map_or(0, SuffixIndex::owner)
}

/// # Safety
/// `s` must be null or a valid pointer to `SuffixIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_indexed(s: *const SuffixIndex) -> i64 {
    s.as_ref().map_or(0, SuffixIndex::indexed)
}

/// # Safety
/// `s` must be null or a valid pointer to `SuffixIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_bytes(s: *const SuffixIndex) -> usize {
    s.as_ref().map_or(0, SuffixIndex::bytes)
}

/// # Safety
/// `s`, `a`, `b`, and `out` (at least `max_rows` elements when `max_rows > 0`) must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_propose(
    s: *mut SuffixIndex,
    a: *const i32,
    na: i64,
    b: *const i32,
    nb: i64,
    owner: u64,
    min_match: i32,
    max_rows: i32,
    min_score: f32,
    out: *mut i32,
) -> SuffixOut {
    let Some(idx) = s.as_mut() else {
        return SuffixOut::default();
    };
    if max_rows <= 0 || out.is_null() {
        return SuffixOut::default();
    }
    let Some(seq) = token_seq_from_raw(a, na, b, nb) else {
        return SuffixOut::default();
    };
    let out_slice = slice::from_raw_parts_mut(out, max_rows as usize);
    idx.propose(&seq, owner, min_match, max_rows, min_score, out_slice)
}

/// # Safety
/// `s` must be null or a valid pointer to `SuffixIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_gate_should_preempt(
    s: *mut SuffixIndex,
    prop_len: i32,
    match_len: i32,
    expect: f32,
    min_match: i32,
    min_expect: f32,
    head_active: bool,
    head_exp_acc: f32,
    head_cost_ms: f32,
    sfx_cost_ms: f32,
    min_gain: f32,
) -> bool {
    let Some(idx) = s.as_mut() else {
        return false;
    };
    if prop_len < 0 || match_len < 0 || min_match < 0 {
        return false;
    }
    idx.gate.should_preempt(
        prop_len as usize,
        match_len as usize,
        expect,
        min_match as usize,
        min_expect,
        head_active,
        head_exp_acc,
        head_cost_ms,
        sfx_cost_ms,
        min_gain,
    )
}

/// # Safety
/// `s` must be null or a valid pointer to `SuffixIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_gate_observe(
    s: *mut SuffixIndex,
    drafted: i32,
    accepted: i32,
) {
    if let Some(idx) = s.as_mut() {
        if drafted > 0 && accepted >= 0 {
            idx.gate.observe(drafted as u32, accepted as u32);
        }
    }
}

/// # Safety
/// `s` must be null or a valid pointer to `SuffixIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_gate_observe_head(s: *mut SuffixIndex) {
    if let Some(idx) = s.as_mut() {
        idx.gate.observe_head();
    }
}

/// # Safety
/// `s` must be null or a valid pointer to `SuffixIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_gate_burst_max(s: *const SuffixIndex) -> i32 {
    s.as_ref().map_or(12, |idx| idx.gate.sfx_burst_max as i32)
}

/// # Safety
/// `s` must be null or a valid pointer to `SuffixIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_gate_cooling(s: *const SuffixIndex) -> bool {
    s.as_ref().is_some_and(|idx| idx.gate.cooldown > 0)
}

/// # Safety
/// `s` and `ids` (10 elements) must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_suffix_set_digits(s: *mut SuffixIndex, ids: *const i32) {
    if let Some(idx) = s.as_mut() {
        if ids.is_null() {
            idx.digits = None;
        } else {
            let sl = slice::from_raw_parts(ids, 10);
            let mut arr = [0i32; 10];
            arr.copy_from_slice(sl);
            let d = DigitVocabTable::from_digits(arr);
            idx.digits = if d.valid { Some(d) } else { None };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_cpp() {
        assert_eq!(SuffixIndex::K_EXTRA, 3);
        assert_eq!(SuffixIndex::K_MAX_K, 12);
    }

    #[test]
    fn exact_frequency_scoring_and_cutoff() {
        let mut sx = SuffixIndex::new();
        // Context [1, 2] occurs twice before: followed by 3, and followed by 4.
        // Then [1, 2] at the end -> NgramIndex picks latest occurrence (after 2nd [1,2] which is 4).
        // Wait: [1, 2, 3, 5, 1, 2, 4, 5, 1, 2]:
        // context [1,2] followed by 3 (1x), 4 (1x) -> P(4 | 1,2) = 0.5
        // context [2,4] followed by 5 (1x) -> P(5 | 2,4) = 1.0, D_2 = 0.5
        // context [4,5] followed by 1 (1x) -> P(1 | 4,5) = 1.0, D_3 = 0.5
        // context [5,1] followed by 2 (1x) -> P(2 | 5,1) = 1.0, D_4 = 0.5
        let toks = [1, 2, 3, 5, 1, 2, 4, 5, 1, 2];
        let seq = TokenSeq::from_slice(&toks);
        let mut out = [0i32; 4];
        let res = sx.propose(&seq, 10, 2, 4, 0.25, &mut out);
        assert_eq!(res.n, 4);
        assert_eq!(res.match_len, 3);
        assert!((res.score - 0.5).abs() < 1e-6);
        assert!((res.expect - 2.0).abs() < 1e-6);
        assert_eq!(out, [4, 5, 1, 2]);
        assert_eq!(sx.indexed(), 10);
        assert_eq!(sx.owner(), 10);

        // With min_score = 0.6, even the first token (0.5 < 0.6) is cut off.
        let res_cut = sx.propose(&seq, 10, 2, 4, 0.6, &mut out);
        assert_eq!(res_cut.n, 0);
        assert_eq!(res_cut.match_len, 3);
        assert_eq!(res_cut.score, 0.0);
        assert_eq!(res_cut.expect, 0.0);
    }

    #[test]
    fn table_grows_above_512_entries_and_c_abi_works() {
        let mut sx = SuffixIndex::new();
        let toks: Vec<i32> = (0..600).chain([10, 11]).collect();
        let seq = TokenSeq::from_slice(&toks);
        let mut out = [0i32; 3];
        let res = sx.propose(&seq, 1, 2, 3, 0.5, &mut out);
        assert_eq!(res.n, 3);
        assert_eq!(out, [12, 13, 14]);
        assert!(sx.bytes() > 0);

        unsafe {
            let p = rad_rust_suffix_new();
            let mut cout = [0i32; 3];
            let cres = rad_rust_suffix_propose(
                p,
                toks.as_ptr(),
                toks.len() as i64,
                std::ptr::null(),
                0,
                55,
                2,
                3,
                0.5,
                cout.as_mut_ptr(),
            );
            assert_eq!(cres, res);
            assert_eq!(cout, out);
            assert_eq!(rad_rust_suffix_owner(p), 55);
            assert_eq!(rad_rust_suffix_indexed(p), toks.len() as i64);
            assert_eq!(rad_rust_suffix_bytes(p), sx.bytes());
            rad_rust_suffix_reset(p, 0);
            assert_eq!(rad_rust_suffix_indexed(p), 0);
            rad_rust_suffix_free(p);
        }
    }

    #[test]
    fn suffix_gate_v2_cooldown_relock_and_utility() {
        let mut g = SuffixGate::new();
        g.v2 = true;
        // Step 0 without rejection passes with min_match=4 when utility beats head.
        assert!(g.should_preempt(8, 4, 6.0, 4, 1.5, true, 1.8, 25.0, 32.0, 1.0));
        // Full rejection triggers exponential cooldown=2 and last_rejected lock.
        g.observe(8, 0);
        assert!(g.last_rejected);
        assert_eq!(g.miss_streak, 1);
        assert_eq!(g.cooldown, 2);
        assert!(!g.should_preempt(8, 5, 6.0, 4, 1.5, true, 1.8, 25.0, 32.0, 1.0));
        assert_eq!(g.cooldown, 1);
        // Second miss raises cooldown to 4 (exp backoff 2,4,8,16).
        g.observe(8, 1);
        assert_eq!(g.cooldown, 4);
        // Good steps earn proven verbatim relock which clears cooldown immediately.
        g.observe(10, 8);
        g.observe(10, 9);
        assert!(g.good_steps >= 2);
        g.observe(8, 0);
        assert!(g.cooldown > 0);
        g.observe_head();
        assert!(!g.last_rejected);
        assert!(g.should_preempt(12, 12, 10.0, 4, 1.5, true, 1.8, 25.0, 32.0, 1.0));
        assert_eq!(g.cooldown, 0);
    }

    #[test]
    fn digit_vocab_table_and_stride1_progression() {
        let digits = DigitVocabTable::from_digits([100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
        assert_eq!(digits.digit_value(100), Some(0));
        assert_eq!(digits.next_digit(103), Some(104));
        assert_eq!(digits.next_digit(109), None);

        // Numbered list template: "\n 1 . item \n 2 . item \n 3 . item" -> predicts "\n 4 . item"
        let toks = [10, 101, 20, 30, 10, 102, 20, 30, 10, 103, 20, 30];
        let seq = TokenSeq::from_slice(&toks);
        let mut out = [0i32; 4];
        let res = propose_stride1_progression(&seq, Some(&digits), 4, 4, &mut out);
        assert_eq!(res.n, 4);
        assert_eq!(out, [10, 104, 20, 30]);

        // Stops safely at '9' (109) when validated by DigitVocabTable.
        let toks_nine = [10, 107, 20, 30, 10, 108, 20, 30, 10, 109, 20, 30];
        let seq_nine = TokenSeq::from_slice(&toks_nine);
        let res_nine = propose_stride1_progression(&seq_nine, Some(&digits), 4, 4, &mut out);
        assert_eq!(res_nine.n, 0);

        // Also works without DigitVocabTable for short contiguous BPE digit ID runs.
        let res_auto = propose_stride1_progression(&seq, None, 4, 4, &mut out);
        assert_eq!(res_auto.n, 4);
        assert_eq!(out, [10, 104, 20, 30]);
    }
}
