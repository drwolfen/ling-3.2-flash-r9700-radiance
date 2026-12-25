//! Prompt-lookup n-gram index mirroring `core/sched/ngram.h` and `core/sched/ngram.cpp`.

use std::mem::size_of;
use std::slice;

/// A two-part token sequence view (`a ++ b`) representing prompt + generated tokens without copying.
#[derive(Debug, Clone, Copy)]
pub struct TokenSeq<'a> {
    pub a: &'a [i32],
    pub b: &'a [i32],
}

impl<'a> TokenSeq<'a> {
    /// Creates a `TokenSeq` from prompt slice `a` and output slice `b`.
    #[inline]
    pub fn new(a: &'a [i32], b: &'a [i32]) -> Self {
        Self { a, b }
    }

    /// Creates a `TokenSeq` from a single slice.
    #[inline]
    pub fn from_slice(a: &'a [i32]) -> Self {
        Self { a, b: &[] }
    }

    /// Total number of tokens (`a.len() + b.len()`).
    #[inline]
    pub fn size(&self) -> i64 {
        (self.a.len() + self.b.len()) as i64
    }

    /// Total number of tokens as `usize`.
    #[inline]
    pub fn len(&self) -> usize {
        self.a.len() + self.b.len()
    }

    /// Returns `true` when both slices are empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.a.is_empty() && self.b.is_empty()
    }

    /// Returns token at index `i` across `a ++ b`.
    #[inline]
    pub fn get(&self, i: i64) -> i32 {
        let idx = i as usize;
        if idx < self.a.len() {
            self.a[idx]
        } else {
            self.b[idx - self.a.len()]
        }
    }
}

/// Open-addressed incremental n-gram index mapping each n-gram to its latest end position.
#[derive(Debug, Clone, Default)]
pub struct NgramIndex {
    tab: Vec<u32>,
    mask: u64,
    filled: i64,
    entries: i64,
    owner: u64,
    nmin: i32,
    nmax: i32,
}

impl NgramIndex {
    /// Maximum pattern length representable in the 4-bit length tag.
    pub const K_MAX_N: i32 = 15;
    /// Maximum sequence length indexed before stopping growth (`(1 << 27) - 1`).
    pub const K_MAX_LEN: i64 = (1i64 << 27) - 1;

    /// Creates an empty index with owner 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Empties the index, releases its table, and records `owner`.
    pub fn reset(&mut self, owner: u64) {
        self.tab = Vec::new();
        self.mask = 0;
        self.filled = 0;
        self.entries = 0;
        self.owner = owner;
        self.nmin = 0;
        self.nmax = 0;
    }

    /// Returns the sequence owner id this index is built for.
    #[inline]
    pub fn owner(&self) -> u64 {
        self.owner
    }

    /// Number of token end positions already indexed (`e < indexed()`).
    #[inline]
    pub fn indexed(&self) -> i64 {
        self.filled
    }

    /// Number of occupied slots in the hash table.
    #[inline]
    pub fn entries(&self) -> i64 {
        self.entries
    }

    /// Heap capacity in bytes held by the hash table.
    #[inline]
    pub fn bytes(&self) -> usize {
        self.tab.capacity() * size_of::<u32>()
    }

    #[inline]
    fn hash(s: &TokenSeq<'_>, end: i64, n: i32) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul((n + 1) as u64);
        let start = end - (n as i64) + 1;
        for i in start..=end {
            h ^= (s.get(i) as u32) as u64;
            h = h.wrapping_mul(0xff51_afd7_ed55_8ccdu64);
            h ^= h >> 32;
        }
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53u64);
        h ^ (h >> 29)
    }

    #[inline]
    fn same(s: &TokenSeq<'_>, e1: i64, e2: i64, n: i32) -> bool {
        for k in 0..(n as i64) {
            if s.get(e1 - k) != s.get(e2 - k) {
                return false;
            }
        }
        true
    }

    fn insert(&mut self, s: &TokenSeq<'_>, end: i64, n: i32) {
        let v = (((end + 1) as u32) << 4) | (n as u32);
        let mut i = Self::hash(s, end, n) & self.mask;
        loop {
            let t = self.tab[i as usize];
            if t == 0 {
                self.tab[i as usize] = v;
                self.entries += 1;
                return;
            }
            if (t & 15) as i32 == n && Self::same(s, ((t >> 4) as i64) - 1, end, n) {
                self.tab[i as usize] = v;
                return;
            }
            i = (i + 1) & self.mask;
        }
    }

    fn grow(&mut self, s: &TokenSeq<'_>, want_entries: i64) {
        let mut cap: u64 = 1024;
        while (cap as i64) < 2 * want_entries {
            cap <<= 1;
        }
        if cap <= self.tab.len() as u64 {
            return;
        }
        let old = std::mem::replace(&mut self.tab, vec![0u32; cap as usize]);
        self.mask = cap - 1;
        self.entries = 0;
        for t in old {
            if t != 0 {
                self.insert(s, ((t >> 4) as i64) - 1, (t & 15) as i32);
            }
        }
    }

    fn index_to(&mut self, s: &TokenSeq<'_>, upto: i64) {
        if upto <= self.filled {
            return;
        }
        let nn = (self.nmax - self.nmin + 1) as i64;
        self.grow(s, self.entries + (upto - self.filled) * nn);
        for e in self.filled..upto {
            for n in self.nmin..=self.nmax {
                if (n as i64) > e + 1 {
                    break;
                }
                self.insert(s, e, n);
            }
        }
        self.filled = upto;
    }

    /// Returns true if any `n`-gram ending in `seq` (or extended by `draft[..count]`) may repeat.
    pub fn may_repeat(&mut self, seq: &TokenSeq<'_>, n: i32, draft: &[i32]) -> bool {
        let len = seq.size();
        if n < 1 || n > Self::K_MAX_N || len > Self::K_MAX_LEN {
            return true;
        }
        let upto = (len - 1).max(0);
        if self.nmin != n || self.nmax != n || self.filled > upto {
            let own = self.owner;
            self.reset(own);
            self.nmin = n;
            self.nmax = n;
        }
        self.index_to(seq, upto);
        if self.find_suffix(seq, n) >= 0 {
            return true;
        }
        let at = |j: i64| -> i32 {
            if j < len {
                seq.get(j)
            } else {
                draft[(j - len) as usize]
            }
        };
        let n_i64 = n as i64;
        let mut key = [0i32; Self::K_MAX_N as usize];
        for k in 1..=(draft.len() as i64) {
            let end = len + k;
            if end <= n_i64 {
                continue;
            }
            for j in 0..n {
                key[j as usize] = at(end - n_i64 + j as i64);
            }
            if !self.tab.is_empty() {
                let probe = TokenSeq::new(&key[..n as usize], &[]);
                let mut i = Self::hash(&probe, n_i64 - 1, n) & self.mask;
                while self.tab[i as usize] != 0 {
                    let start = ((self.tab[i as usize] >> 4) as i64) - n_i64;
                    let mut j = 0;
                    while j < n && seq.get(start + j as i64) == key[j as usize] {
                        j += 1;
                    }
                    if j == n {
                        return true;
                    }
                    i = (i + 1) & self.mask;
                }
            }
            let mut prev = len.max(n_i64);
            while prev < end {
                let mut j = 0;
                while j < n && at(prev - n_i64 + j as i64) == key[j as usize] {
                    j += 1;
                }
                if j == n {
                    return true;
                }
                prev += 1;
            }
        }
        false
    }

    /// Finds the latest earlier occurrence `e < seq.size() - 1` of the sequence's last `n` tokens,
    /// or `-1` if none exists.
    pub fn find_suffix(&self, seq: &TokenSeq<'_>, n: i32) -> i64 {
        let end = seq.size() - 1;
        if self.tab.is_empty() || n < 1 || (n as i64) > end {
            return -1;
        }
        let mut i = Self::hash(seq, end, n) & self.mask;
        loop {
            let t = self.tab[i as usize];
            if t == 0 {
                return -1;
            }
            let e = ((t >> 4) as i64) - 1;
            if (t & 15) as i32 == n && e < end && Self::same(seq, e, end, n) {
                return e;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Proposes up to `depth` tokens into `out` from the longest recurring suffix in `nmin..=nmax`.
    /// Returns the number of tokens written (`depth` on hit, `0` on miss).
    pub fn propose(
        &mut self,
        seq: &TokenSeq<'_>,
        nmin: i32,
        nmax: i32,
        depth: i32,
        out: &mut [i32],
        match_out: Option<&mut i32>,
        match_cap: i32,
    ) -> i32 {
        let len = seq.size();
        if depth <= 0 || len < 2 || out.len() < depth as usize {
            return 0;
        }
        let nmin = nmin.clamp(1, Self::K_MAX_N);
        let nmax = nmax.clamp(nmin, Self::K_MAX_N);
        let upto = (len - 1).min(Self::K_MAX_LEN);
        if nmin != self.nmin || nmax != self.nmax || self.filled > upto {
            let own = self.owner;
            self.reset(own);
            self.nmin = nmin;
            self.nmax = nmax;
        }
        self.index_to(seq, upto);
        let mut n = (nmax as i64).min(len - 1) as i32;
        while n >= nmin {
            let e = self.find_suffix(seq, n);
            if e >= 0 {
                for d in 0..depth {
                    let i = e + 1 + (d as i64);
                    out[d as usize] = if i < len {
                        seq.get(i)
                    } else {
                        out[(i - len) as usize]
                    };
                }
                if let Some(m_ref) = match_out {
                    let mut m = n;
                    while m < match_cap
                        && e - (m as i64) >= 0
                        && seq.get(e - (m as i64)) == seq.get(len - 1 - (m as i64))
                    {
                        m += 1;
                    }
                    *m_ref = m;
                }
                return depth;
            }
            n -= 1;
        }
        0
    }
}

/// Builds a `TokenSeq` from raw C pointers; null with zero length maps to an empty slice.
///
/// # Safety
/// Non-zero-length slices must point to valid `i32` arrays of at least `na` / `nb` elements.
#[inline]
pub(crate) unsafe fn token_seq_from_raw<'a>(
    a: *const i32,
    na: i64,
    b: *const i32,
    nb: i64,
) -> Option<TokenSeq<'a>> {
    if na < 0 || nb < 0 {
        return None;
    }
    let sa = if na == 0 {
        &[]
    } else if a.is_null() {
        return None;
    } else {
        slice::from_raw_parts(a, na as usize)
    };
    let sb = if nb == 0 {
        &[]
    } else if b.is_null() {
        return None;
    } else {
        slice::from_raw_parts(b, nb as usize)
    };
    Some(TokenSeq::new(sa, sb))
}

#[no_mangle]
pub extern "C" fn rad_rust_ngram_new() -> *mut NgramIndex {
    Box::into_raw(Box::new(NgramIndex::new()))
}

/// # Safety
/// `ix` must be null or a pointer returned by `rad_rust_ngram_new` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ngram_free(ix: *mut NgramIndex) {
    if !ix.is_null() {
        drop(Box::from_raw(ix));
    }
}

/// # Safety
/// `ix` must be null or a valid pointer to `NgramIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ngram_reset(ix: *mut NgramIndex, owner: u64) {
    if let Some(idx) = ix.as_mut() {
        idx.reset(owner);
    }
}

/// # Safety
/// `ix` must be null or a valid pointer to `NgramIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ngram_owner(ix: *const NgramIndex) -> u64 {
    ix.as_ref().map_or(0, NgramIndex::owner)
}

/// # Safety
/// `ix` must be null or a valid pointer to `NgramIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ngram_indexed(ix: *const NgramIndex) -> i64 {
    ix.as_ref().map_or(0, NgramIndex::indexed)
}

/// # Safety
/// `ix` must be null or a valid pointer to `NgramIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ngram_entries(ix: *const NgramIndex) -> i64 {
    ix.as_ref().map_or(0, NgramIndex::entries)
}

/// # Safety
/// `ix` must be null or a valid pointer to `NgramIndex`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ngram_bytes(ix: *const NgramIndex) -> usize {
    ix.as_ref().map_or(0, NgramIndex::bytes)
}

/// # Safety
/// `ix`, `a`, and `b` must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ngram_may_repeat(
    ix: *mut NgramIndex,
    a: *const i32,
    na: i64,
    b: *const i32,
    nb: i64,
    n: i32,
    draft: *const i32,
    count: i32,
) -> bool {
    let Some(idx) = ix.as_mut() else {
        return true;
    };
    if count < 0 || (count > 0 && draft.is_null()) {
        return true;
    }
    let Some(seq) = token_seq_from_raw(a, na, b, nb) else {
        return true;
    };
    let dslice = if count == 0 {
        &[]
    } else {
        slice::from_raw_parts(draft, count as usize)
    };
    idx.may_repeat(&seq, n, dslice)
}

/// # Safety
/// `ix`, `a`, and `b` must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ngram_find_suffix(
    ix: *const NgramIndex,
    a: *const i32,
    na: i64,
    b: *const i32,
    nb: i64,
    n: i32,
) -> i64 {
    let Some(idx) = ix.as_ref() else {
        return -1;
    };
    let Some(seq) = token_seq_from_raw(a, na, b, nb) else {
        return -1;
    };
    idx.find_suffix(&seq, n)
}

/// # Safety
/// `ix`, `a`, `b`, `out` (at least `depth` elements), and optional `match_out` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ngram_propose(
    ix: *mut NgramIndex,
    a: *const i32,
    na: i64,
    b: *const i32,
    nb: i64,
    nmin: i32,
    nmax: i32,
    depth: i32,
    out: *mut i32,
    match_out: *mut i32,
    match_cap: i32,
) -> i32 {
    let Some(idx) = ix.as_mut() else {
        return 0;
    };
    if depth <= 0 || out.is_null() {
        return 0;
    }
    let Some(seq) = token_seq_from_raw(a, na, b, nb) else {
        return 0;
    };
    let out_slice = slice::from_raw_parts_mut(out, depth as usize);
    let m_opt = match_out.as_mut();
    idx.propose(&seq, nmin, nmax, depth, out_slice, m_opt, match_cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_cpp() {
        assert_eq!(NgramIndex::K_MAX_N, 15);
        assert_eq!(NgramIndex::K_MAX_LEN, (1i64 << 27) - 1);
    }

    #[test]
    fn propose_finds_latest_longest_and_self_repeats() {
        let mut ix = NgramIndex::new();
        ix.reset(42);
        assert_eq!(ix.owner(), 42);

        // Prompt: [1, 2, 3, 4, 5, 1, 2, 3, 9] ++ output: [1, 2, 3]
        // Latest 3-gram [1,2,3] earlier ended at index 7 (followed by 9), whereas index 2 was followed by 4.
        let a = [1, 2, 3, 4, 5, 1, 2, 3, 9];
        let b = [1, 2, 3];
        let seq = TokenSeq::new(&a, &b);
        let mut out = [0i32; 4];
        let mut m = 0;
        let n = ix.propose(&seq, 2, 4, 4, &mut out, Some(&mut m), 16);
        assert_eq!(n, 4);
        assert_eq!(m, 3);
        // e = 7 -> out = [seq[8]=9, seq[9]=1, seq[10]=2, seq[11]=3]
        assert_eq!(out, [9, 1, 2, 3]);
        assert_eq!(ix.indexed(), 11);
        assert_eq!(ix.find_suffix(&seq, 3), 7);
        assert_eq!(ix.find_suffix(&seq, 4), -1);

        // Self-repeating tail: [10, 20, 10, 20] -> e = 1, depth = 5 wraps into `out`.
        let rep = [10, 20, 10, 20];
        let seq_rep = TokenSeq::from_slice(&rep);
        let mut out_rep = [0i32; 5];
        let mut m_rep = 0;
        let nr = ix.propose(&seq_rep, 2, 4, 5, &mut out_rep, Some(&mut m_rep), 64);
        assert_eq!(nr, 5);
        assert_eq!(m_rep, 2);
        assert_eq!(out_rep, [10, 20, 10, 20, 10]);
    }

    #[test]
    fn incremental_grow_and_shrink_rebuild() {
        let mut ix = NgramIndex::new();
        // Force table grow (> 512 entries)
        let toks: Vec<i32> = (0..400).collect();
        let seq = TokenSeq::from_slice(&toks);
        let mut out = [0i32; 2];
        assert_eq!(ix.propose(&seq, 2, 4, 2, &mut out, None, 0), 0);
        assert!(ix.entries() > 512);
        assert!(ix.bytes() >= 2048 * 4);

        // Append matching suffix [10, 11]
        let tail = [10, 11];
        let seq2 = TokenSeq::new(&toks, &tail);
        assert_eq!(ix.propose(&seq2, 2, 4, 2, &mut out, None, 0), 2);
        assert_eq!(out, [12, 13]);

        // Shorter sequence resets while preserving owner
        ix.reset(99);
        assert_eq!(ix.propose(&seq2, 2, 4, 2, &mut out, None, 0), 2);
        let short = [5, 6, 5, 6];
        let seq_short = TokenSeq::from_slice(&short);
        assert_eq!(ix.propose(&seq_short, 2, 4, 2, &mut out, None, 0), 2);
        assert_eq!(out, [5, 6]);
        assert_eq!(ix.owner(), 99);
    }

    #[test]
    fn match_cap_counts_backward_context() {
        let mut ix = NgramIndex::new();
        // Prefix [7, 8, 9, 1, 2, 99, 7, 8, 9, 1, 2]
        let a = [7, 8, 9, 1, 2, 99, 7, 8, 9, 1, 2];
        let seq = TokenSeq::from_slice(&a);
        let mut out = [0i32; 1];
        let mut m = 0;
        // nmax = 2, so n = 2 matches at e = 4, and backward match continues through 9, 8, 7 -> 5 tokens
        let n = ix.propose(&seq, 2, 2, 1, &mut out, Some(&mut m), 4);
        assert_eq!(n, 1);
        assert_eq!(out, [99]);
        assert_eq!(m, 4);

        let n2 = ix.propose(&seq, 2, 2, 1, &mut out, Some(&mut m), 16);
        assert_eq!(n2, 1);
        assert_eq!(m, 5);
    }

    #[test]
    fn c_abi_roundtrip() {
        unsafe {
            let ix = rad_rust_ngram_new();
            assert!(!ix.is_null());
            rad_rust_ngram_reset(ix, 7);
            assert_eq!(rad_rust_ngram_owner(ix), 7);

            let a = [1, 2, 3, 4, 1, 2];
            let mut out = [0i32; 2];
            let mut m = 0i32;
            let got = rad_rust_ngram_propose(
                ix,
                a.as_ptr(),
                a.len() as i64,
                std::ptr::null(),
                0,
                2,
                4,
                2,
                out.as_mut_ptr(),
                &mut m,
                8,
            );
            assert_eq!(got, 2);
            assert_eq!(out, [3, 4]);
            assert_eq!(m, 2);
            assert_eq!(rad_rust_ngram_indexed(ix), 5);
            assert!(rad_rust_ngram_entries(ix) > 0);
            assert!(rad_rust_ngram_bytes(ix) > 0);
            assert_eq!(
                rad_rust_ngram_find_suffix(ix, a.as_ptr(), a.len() as i64, std::ptr::null(), 0, 2),
                1
            );
            rad_rust_ngram_free(ix);
        }
    }
}
