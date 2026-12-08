//! SuffixDecoding proposal and frequency scoring mirroring `core/sched/suffix.h`.

use std::mem::size_of;
use std::slice;

use crate::ngram::{token_seq_from_raw, NgramIndex, TokenSeq};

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

/// Incremental per-request suffix matcher and follower frequency scorer.
#[derive(Debug, Clone, Default)]
pub struct SuffixIndex {
    ix: NgramIndex,
    followed: Table,
    follow: Table,
    filled: i64,
    k: i32,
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
}
