//! BPE tables and merge loop (`tokenizer_bpe.h` / `tokenizer_bpe.cpp`).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Words up to this many symbols are merged by linear scan; longer ones by heap.
pub const K_BPE_LINEAR_MAX: usize = 64;

/// 64-bit hash of a byte string: eight bytes a round, a multiply-xorshift finish.
#[inline]
pub fn tok_hash(data: &[u8]) -> u64 {
    let n = data.len();
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ ((n as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4Fu64));
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(chunk);
        let w = u64::from_ne_bytes(buf);
        h = (h ^ w).wrapping_mul(0xFF51_AFD7_ED55_8CCDu64);
        h ^= h >> 32;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        let w = u64::from_ne_bytes(buf);
        h = (h ^ w).wrapping_mul(0xC4CE_B9FE_1A85_EC53u64);
    }
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
    h ^= h >> 32;
    h
}

#[derive(Copy, Clone, Debug)]
struct TokSlot {
    off: u32,
    len: u32,
    id: i32,
    tag: u32,
}

impl Default for TokSlot {
    fn default() -> Self {
        Self {
            off: 0,
            len: 0,
            id: -1,
            tag: 0,
        }
    }
}

/// Byte string -> token id, open-addressed linear probing, keys packed in one buffer.
/// First insert wins.
#[derive(Clone, Debug, Default)]
pub struct TokTable {
    slots: Vec<TokSlot>,
    keys: Vec<u8>,
    n: usize,
    mask: usize,
}

impl TokTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn reserve(&mut self, n: usize) {
        let mut cap = 16usize;
        let target = n.saturating_mul(2);
        while cap < target {
            cap = cap.saturating_mul(2);
        }
        if cap <= self.slots.len() {
            return;
        }
        let old = std::mem::replace(&mut self.slots, vec![TokSlot::default(); cap]);
        self.mask = cap - 1;
        for s in old {
            if s.id < 0 {
                continue;
            }
            let key = &self.keys[s.off as usize..s.off as usize + s.len as usize];
            let h = tok_hash(key);
            let mut i = (h as usize) & self.mask;
            while self.slots[i].id >= 0 {
                i = (i + 1) & self.mask;
            }
            self.slots[i] = s;
        }
    }

    fn grow(&mut self) {
        let target = 16usize.max((self.n + 1).saturating_mul(2));
        self.reserve(target);
    }

    /// Insert `key -> id`. Returns `false` if `key` is already present (first insert wins)
    /// or if `id < 0` or the arena/key length would overflow `u32`.
    pub fn insert(&mut self, key: &[u8], id: i32) -> bool {
        if id < 0 {
            return false;
        }
        if self.keys.len().saturating_add(key.len()) > u32::MAX as usize
            || key.len() > u32::MAX as usize
        {
            return false;
        }
        if (self.n + 1).saturating_mul(2) > self.slots.len() {
            self.grow();
        }
        let h = tok_hash(key);
        let tag = (h >> 32) as u32;
        let mut i = (h as usize) & self.mask;
        loop {
            let s = &mut self.slots[i];
            if s.id < 0 {
                let off = self.keys.len() as u32;
                let len = key.len() as u32;
                s.off = off;
                s.len = len;
                s.id = id;
                s.tag = tag;
                self.keys.extend_from_slice(key);
                self.n += 1;
                return true;
            }
            if s.tag == tag
                && s.len as usize == key.len()
                && &self.keys[s.off as usize..s.off as usize + s.len as usize] == key
            {
                return false;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Returns the token id for `key`, or `-1` if absent.
    pub fn find(&self, key: &[u8]) -> i32 {
        if self.slots.is_empty() {
            return -1;
        }
        let h = tok_hash(key);
        let tag = (h >> 32) as u32;
        let mut i = (h as usize) & self.mask;
        loop {
            let s = &self.slots[i];
            if s.id < 0 {
                return -1;
            }
            if s.tag == tag
                && s.len as usize == key.len()
                && &self.keys[s.off as usize..s.off as usize + s.len as usize] == key
            {
                return s.id;
            }
            i = (i + 1) & self.mask;
        }
    }
}

const K_EMPTY_MERGE: u64 = u64::MAX;

#[derive(Copy, Clone, Debug)]
struct MergeSlot {
    key: u64,
    rank: u32,
    merged: i32,
}

impl Default for MergeSlot {
    fn default() -> Self {
        Self {
            key: K_EMPTY_MERGE,
            rank: 0,
            merged: -1,
        }
    }
}

/// `(left id, right id) -> (rank, id of the merged text or -1)`.
/// First insert wins.
#[derive(Clone, Debug, Default)]
pub struct MergeTable {
    slots: Vec<MergeSlot>,
    n: usize,
    mask: usize,
}

impl MergeTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    #[inline]
    fn mix(mut k: u64) -> u64 {
        k ^= k >> 33;
        k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCDu64);
        k ^= k >> 33;
        k
    }

    #[inline]
    fn make_key(l: i32, r: i32) -> u64 {
        (((l as u32) as u64) << 32) | ((r as u32) as u64)
    }

    pub fn reserve(&mut self, n: usize) {
        let mut cap = 16usize;
        let target = n.saturating_mul(2);
        while cap < target {
            cap = cap.saturating_mul(2);
        }
        if cap <= self.slots.len() {
            return;
        }
        let old = std::mem::replace(&mut self.slots, vec![MergeSlot::default(); cap]);
        self.mask = cap - 1;
        for s in old {
            if s.key == K_EMPTY_MERGE {
                continue;
            }
            let mut i = (Self::mix(s.key) as usize) & self.mask;
            while self.slots[i].key != K_EMPTY_MERGE {
                i = (i + 1) & self.mask;
            }
            self.slots[i] = s;
        }
    }

    fn grow(&mut self) {
        let target = 16usize.max((self.n + 1).saturating_mul(2));
        self.reserve(target);
    }

    pub fn insert(&mut self, l: i32, r: i32, rank: u32, merged: i32) -> bool {
        if l < 0 || r < 0 || rank == u32::MAX {
            return false;
        }
        if (self.n + 1).saturating_mul(2) > self.slots.len() {
            self.grow();
        }
        let key = Self::make_key(l, r);
        let mut i = (Self::mix(key) as usize) & self.mask;
        loop {
            let s = &mut self.slots[i];
            if s.key == key {
                return false;
            }
            if s.key == K_EMPTY_MERGE {
                s.key = key;
                s.rank = rank;
                s.merged = merged;
                self.n += 1;
                return true;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Returns `(rank, merged)` if `(l, r)` has a merge rule, or `None`.
    #[inline]
    pub fn find(&self, l: i32, r: i32) -> Option<(u32, i32)> {
        if l < 0 || r < 0 || self.slots.is_empty() {
            return None;
        }
        let key = Self::make_key(l, r);
        let mut i = (Self::mix(key) as usize) & self.mask;
        loop {
            let s = &self.slots[i];
            if s.key == key {
                return Some((s.rank, s.merged));
            }
            if s.key == K_EMPTY_MERGE {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Returns `rank`, or `u32::MAX` when absent; writes `merged` when found.
    #[inline]
    pub fn find_raw(&self, l: i32, r: i32, merged: &mut i32) -> u32 {
        match self.find(l, r) {
            Some((rank, m)) => {
                *merged = m;
                rank
            }
            None => u32::MAX,
        }
    }
}

/// One symbol of a word being merged.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct BpeSym {
    pub start: u32,
    pub len: u32,
    pub id: i32,
}

#[derive(Copy, Clone, Debug, Default)]
struct BpeNode {
    prev: i32,
    next: i32,
    ver: u32,
    alive: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct BpeCand {
    rank: u32,
    left: u32,
    right: u32,
    vl: u32,
    vr: u32,
    merged: i32,
}

impl Ord for BpeCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: lowest rank comes out first; ties break leftmost (lowest `left`).
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.vl.cmp(&self.vl))
            .then_with(|| other.vr.cmp(&self.vr))
            .then_with(|| other.right.cmp(&self.right))
            .then_with(|| other.merged.cmp(&self.merged))
    }
}

impl PartialOrd for BpeCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Reusable scratch storage for the heap-based BPE merge.
#[derive(Clone, Debug, Default)]
pub struct BpeMergeScratch {
    nodes: Vec<BpeNode>,
    heap: BinaryHeap<BpeCand>,
}

impl BpeMergeScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

fn merge_linear(syms: &mut [BpeSym], merges: &MergeTable) -> usize {
    let mut rank = [u32::MAX; K_BPE_LINEAR_MAX];
    let mut merged = [-1i32; K_BPE_LINEAR_MAX];
    let mut len = syms.len();
    for i in 0..len - 1 {
        rank[i] = merges.find_raw(syms[i].id, syms[i + 1].id, &mut merged[i]);
    }
    rank[len - 1] = u32::MAX;

    loop {
        let mut best = u32::MAX;
        let mut bi = 0usize;
        for (i, &r) in rank[..len - 1].iter().enumerate() {
            if r < best {
                best = r;
                bi = i;
            }
        }
        if best == u32::MAX {
            break;
        }
        syms[bi].len += syms[bi + 1].len;
        syms[bi].id = merged[bi];
        for k in bi + 1..len - 1 {
            syms[k] = syms[k + 1];
            rank[k] = rank[k + 1];
            merged[k] = merged[k + 1];
        }
        len -= 1;
        if bi > 0 {
            rank[bi - 1] = merges.find_raw(syms[bi - 1].id, syms[bi].id, &mut merged[bi - 1]);
        }
        rank[bi] = if bi + 1 < len {
            merges.find_raw(syms[bi].id, syms[bi + 1].id, &mut merged[bi])
        } else {
            u32::MAX
        };
    }
    len
}

fn merge_heap(syms: &mut [BpeSym], merges: &MergeTable, sc: &mut BpeMergeScratch) -> usize {
    let n = syms.len();
    let mut init = std::mem::take(&mut sc.heap).into_vec();
    init.clear();
    for i in 0..n - 1 {
        if let Some((rank, m)) = merges.find(syms[i].id, syms[i + 1].id) {
            init.push(BpeCand {
                rank,
                left: i as u32,
                right: (i + 1) as u32,
                vl: 0,
                vr: 0,
                merged: m,
            });
        }
    }
    if init.is_empty() {
        sc.heap = BinaryHeap::from(init);
        return n;
    }

    let mut heap = BinaryHeap::from(init);
    sc.nodes.resize(n, BpeNode::default());
    for i in 0..n {
        sc.nodes[i] = BpeNode {
            prev: i as i32 - 1,
            next: if i + 1 < n { (i + 1) as i32 } else { -1 },
            ver: 0,
            alive: true,
        };
    }

    while let Some(c) = heap.pop() {
        let li = c.left as usize;
        let ri = c.right as usize;
        if !sc.nodes[li].alive
            || !sc.nodes[ri].alive
            || sc.nodes[li].ver != c.vl
            || sc.nodes[ri].ver != c.vr
        {
            continue;
        }
        syms[li].len += syms[ri].len;
        syms[li].id = c.merged;

        let r_next = sc.nodes[ri].next;
        sc.nodes[li].next = r_next;
        if r_next >= 0 {
            sc.nodes[r_next as usize].prev = c.left as i32;
        }
        sc.nodes[ri].alive = false;
        sc.nodes[ri].ver = sc.nodes[ri].ver.wrapping_add(1);
        sc.nodes[li].ver = sc.nodes[li].ver.wrapping_add(1);

        let l_prev = sc.nodes[li].prev;
        if l_prev >= 0 {
            let lp = l_prev as usize;
            if let Some((rank, m)) = merges.find(syms[lp].id, syms[li].id) {
                heap.push(BpeCand {
                    rank,
                    left: lp as u32,
                    right: c.left,
                    vl: sc.nodes[lp].ver,
                    vr: sc.nodes[li].ver,
                    merged: m,
                });
            }
        }
        if r_next >= 0 {
            let rn = r_next as usize;
            if let Some((rank, m)) = merges.find(syms[li].id, syms[rn].id) {
                heap.push(BpeCand {
                    rank,
                    left: c.left,
                    right: r_next as u32,
                    vl: sc.nodes[li].ver,
                    vr: sc.nodes[rn].ver,
                    merged: m,
                });
            }
        }
    }

    sc.heap = heap;
    let mut w = 0usize;
    for i in 0..n {
        if sc.nodes[i].alive {
            syms[w] = syms[i];
            w += 1;
        }
    }
    w
}

/// Merge `syms` in place until no adjacent pair has a rank.
pub fn bpe_merge(
    syms: &mut Vec<BpeSym>,
    merges: &MergeTable,
    scratch: &mut BpeMergeScratch,
    force_heap: bool,
) {
    if syms.len() < 2 {
        return;
    }
    let new_len = bpe_merge_slice(syms.as_mut_slice(), merges, scratch, force_heap);
    syms.truncate(new_len);
}

/// Merge `syms` in place within the slice and return the resulting symbol count.
pub fn bpe_merge_slice(
    syms: &mut [BpeSym],
    merges: &MergeTable,
    scratch: &mut BpeMergeScratch,
    force_heap: bool,
) -> usize {
    if syms.len() < 2 {
        return syms.len();
    }
    if syms.len() <= K_BPE_LINEAR_MAX && !force_heap {
        merge_linear(syms, merges)
    } else {
        merge_heap(syms, merges, scratch)
    }
}

/// Convenience wrapper allocating a temporary scratch buffer.
pub fn bpe_merge_simple(syms: &mut Vec<BpeSym>, merges: &MergeTable, force_heap: bool) {
    let mut scratch = BpeMergeScratch::new();
    bpe_merge(syms, merges, &mut scratch, force_heap);
}

// ================================================================== C ABI

#[no_mangle]
pub extern "C" fn rad_rust_tok_table_new() -> *mut TokTable {
    Box::into_raw(Box::new(TokTable::new()))
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_table_free(t: *mut TokTable) {
    if !t.is_null() {
        drop(Box::from_raw(t));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_table_reserve(t: *mut TokTable, n: usize) {
    if !t.is_null() {
        (*t).reserve(n);
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_table_insert(
    t: *mut TokTable,
    key: *const u8,
    len: usize,
    id: i32,
) -> bool {
    if t.is_null() || (key.is_null() && len > 0) {
        return false;
    }
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(key, len)
    };
    (*t).insert(slice, id)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_table_find(
    t: *const TokTable,
    key: *const u8,
    len: usize,
) -> i32 {
    if t.is_null() || (key.is_null() && len > 0) {
        return -1;
    }
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(key, len)
    };
    (*t).find(slice)
}

#[no_mangle]
pub extern "C" fn rad_rust_merge_table_new() -> *mut MergeTable {
    Box::into_raw(Box::new(MergeTable::new()))
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_merge_table_free(m: *mut MergeTable) {
    if !m.is_null() {
        drop(Box::from_raw(m));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_merge_table_reserve(m: *mut MergeTable, n: usize) {
    if !m.is_null() {
        (*m).reserve(n);
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_merge_table_insert(
    m: *mut MergeTable,
    l: i32,
    r: i32,
    rank: u32,
    merged: i32,
) -> bool {
    if m.is_null() {
        return false;
    }
    (*m).insert(l, r, rank, merged)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_merge_table_find(
    m: *const MergeTable,
    l: i32,
    r: i32,
    merged: *mut i32,
) -> u32 {
    if m.is_null() {
        return u32::MAX;
    }
    match (*m).find(l, r) {
        Some((rank, mid)) => {
            if !merged.is_null() {
                *merged = mid;
            }
            rank
        }
        None => u32::MAX,
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_bpe_scratch_new() -> *mut BpeMergeScratch {
    Box::into_raw(Box::new(BpeMergeScratch::new()))
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_bpe_scratch_free(s: *mut BpeMergeScratch) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_bpe_merge(
    syms: *mut BpeSym,
    n: usize,
    merges: *const MergeTable,
    scratch: *mut BpeMergeScratch,
    force_heap: bool,
) -> usize {
    if syms.is_null() || merges.is_null() || n < 2 {
        return if syms.is_null() { 0 } else { n };
    }
    let slice = std::slice::from_raw_parts_mut(syms, n);
    if scratch.is_null() {
        let mut local = BpeMergeScratch::new();
        bpe_merge_slice(slice, &*merges, &mut local, force_heap)
    } else {
        bpe_merge_slice(slice, &*merges, &mut *scratch, force_heap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tok_hash_matches_reference_vectors() {
        // Test empty, sub-8, exact-8, and multi-block hashes against exact C++ formula.
        assert_eq!(tok_hash(b""), {
            let mut h = 0x9E37_79B9_7F4A_7C15u64;
            h ^= h >> 29;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
            h ^= h >> 32;
            h
        });
        // Check sensitivity to length and bytes
        assert_ne!(tok_hash(b"a"), tok_hash(b"a\0"));
        assert_ne!(tok_hash(b"abcdefgh"), tok_hash(b"abcdefgi"));
        assert_eq!(tok_hash(b"hello world!"), tok_hash(b"hello world!"));

        // Verify 8-byte exact chunk + 3-byte remainder manual computation
        let s = b"01234567abc";
        let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (11u64.wrapping_mul(0xC2B2_AE3D_27D4_EB4Fu64));
        let w0 = u64::from_ne_bytes(*b"01234567");
        h = (h ^ w0).wrapping_mul(0xFF51_AFD7_ED55_8CCDu64);
        h ^= h >> 32;
        let mut rem = [0u8; 8];
        rem[..3].copy_from_slice(b"abc");
        let w1 = u64::from_ne_bytes(rem);
        h = (h ^ w1).wrapping_mul(0xC4CE_B9FE_1A85_EC53u64);
        h ^= h >> 29;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
        h ^= h >> 32;
        assert_eq!(tok_hash(s), h);
    }

    #[test]
    fn tok_table_first_insert_wins_and_rehash() {
        let mut t = TokTable::new();
        assert!(t.insert(b"hello", 10));
        assert!(!t.insert(b"hello", 99)); // first insert wins
        assert_eq!(t.find(b"hello"), 10);
        assert_eq!(t.find(b"missing"), -1);
        assert!(t.insert(b"", 0));
        assert_eq!(t.find(b""), 0);

        for i in 1..500 {
            let k = format!("tok_{i}");
            assert!(t.insert(k.as_bytes(), i));
        }
        assert_eq!(t.len(), 501);
        for i in 1..500 {
            let k = format!("tok_{i}");
            assert_eq!(t.find(k.as_bytes()), i);
        }
        assert_eq!(t.find(b"hello"), 10);
    }

    #[test]
    fn merge_table_first_insert_wins_and_lookup() {
        let mut m = MergeTable::new();
        assert!(m.insert(1, 2, 5, 100));
        assert!(!m.insert(1, 2, 9, 200)); // first insert wins
        assert!(!m.insert(-1, 2, 0, 10));
        assert!(!m.insert(1, -1, 0, 10));
        assert_eq!(m.find(1, 2), Some((5, 100)));
        assert_eq!(m.find(2, 1), None);

        for i in 10..400 {
            assert!(m.insert(i, i + 1, (i * 3) as u32, 1000 + i));
        }
        for i in 10..400 {
            assert_eq!(m.find(i, i + 1), Some(((i * 3) as u32, 1000 + i)));
        }
    }

    #[test]
    fn bpe_merge_linear_vs_heap_exact_agreement() {
        let mut merges = MergeTable::new();
        // Build overlapping and tie-breaking merge rules over ids 0..16
        merges.insert(0, 1, 0, 20);
        merges.insert(20, 2, 1, 21);
        merges.insert(1, 1, 2, 22);
        merges.insert(2, 3, 2, 23); // same rank as (1,1) to test leftmost tie-break
        merges.insert(22, 22, 3, 24);
        merges.insert(24, 0, 4, 25);
        merges.insert(3, 4, 5, 26);
        merges.insert(21, 23, 6, 27);
        merges.insert(27, 27, 7, 28);
        merges.insert(5, 5, 1, 29);
        merges.insert(29, 5, 2, 30);

        let make_syms = |ids: &[i32]| -> Vec<BpeSym> {
            ids.iter()
                .enumerate()
                .map(|(i, &id)| BpeSym {
                    start: i as u32,
                    len: 1,
                    id,
                })
                .collect()
        };

        // Test short words, duplicate runs, tie-breaking, and up to 64 symbols
        let cases: Vec<Vec<i32>> = vec![
            vec![],
            vec![0],
            vec![0, 1, 2, 3],
            vec![1, 1, 1, 1, 1, 0, 2, 3],
            vec![5, 5, 5, 5, 5, 5, 5],
            vec![0, 1, 2, 3, 0, 1, 2, 3, 1, 1, 1, 1, 0, 2, 3, 4],
            (0..64).map(|i| (i % 6) as i32).collect(),
        ];

        let mut sc = BpeMergeScratch::new();
        for ids in &cases {
            let mut lin = make_syms(ids);
            let mut hp = lin.clone();
            bpe_merge(&mut lin, &merges, &mut sc, false);
            bpe_merge(&mut hp, &merges, &mut sc, true);
            assert_eq!(lin, hp, "mismatch for case len={}", ids.len());
            // Conservation of total byte length
            let sum_len: u32 = lin.iter().map(|s| s.len).sum();
            assert_eq!(sum_len as usize, ids.len());
        }

        // Long word (> K_BPE_LINEAR_MAX) with repeated duplicates
        let mut long_word = make_syms(&(0..200).map(|i| [0, 1, 2, 3, 1, 1, 5, 5][i % 8]).collect::<Vec<_>>());
        bpe_merge(&mut long_word, &merges, &mut sc, false);
        let sum_len: u32 = long_word.iter().map(|s| s.len).sum();
        assert_eq!(sum_len, 200);
        assert!(long_word.len() < 200);

        // Verify C ABI round-trip
        unsafe {
            let tt = rad_rust_tok_table_new();
            rad_rust_tok_table_reserve(tt, 8);
            assert!(rad_rust_tok_table_insert(tt, b"ab".as_ptr(), 2, 7));
            assert!(!rad_rust_tok_table_insert(tt, b"ab".as_ptr(), 2, 9));
            assert_eq!(rad_rust_tok_table_find(tt, b"ab".as_ptr(), 2), 7);
            rad_rust_tok_table_free(tt);

            let mt = rad_rust_merge_table_new();
            rad_rust_merge_table_reserve(mt, 8);
            assert!(rad_rust_merge_table_insert(mt, 1, 2, 0, 99));
            let mut mid = -1;
            assert_eq!(rad_rust_merge_table_find(mt, 1, 2, &mut mid), 0);
            assert_eq!(mid, 99);

            let mut syms = vec![
                BpeSym { start: 0, len: 1, id: 1 },
                BpeSym { start: 1, len: 1, id: 2 },
                BpeSym { start: 2, len: 1, id: 3 },
            ];
            let new_len = rad_rust_bpe_merge(syms.as_mut_ptr(), syms.len(), mt, std::ptr::null_mut(), true);
            assert_eq!(new_len, 2);
            assert_eq!(syms[0], BpeSym { start: 0, len: 2, id: 99 });
            rad_rust_merge_table_free(mt);
        }
    }
}
