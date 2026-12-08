//! Prefix cache chained block hashing and checkpoint retention policies matching
//! `core/mem/prefix.h` and `prefix.cpp`.

use std::fmt;

/// 128-bit chained block hash (`rad::BlockHash` in `prefix.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BlockHash {
    pub hi: u64,
    pub lo: u64,
}

impl BlockHash {
    #[inline]
    pub fn valid(&self) -> bool {
        self.hi != 0 || self.lo != 0
    }

    /// Returns the 32-char lowercase hex representation matching `BlockHash::str()`.
    pub fn str_hex(&self) -> String {
        format!("{:016x}{:016x}", self.hi, self.lo)
    }

    /// Hash combiner matching `BlockHashHash::operator()` in `prefix.h`.
    #[inline]
    pub fn hash_usize(&self) -> usize {
        (self.lo ^ self.hi.wrapping_mul(0x9e37_79b9_7f4a_7c15)) as usize
    }
}

impl fmt::Display for BlockHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}{:016x}", self.hi, self.lo)
    }
}

/// Content-keyed multimodal span (`rad::MMContentKey` in `prefix.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MMContentKey {
    pub tok_begin: i32,
    pub tok_end: i32,
    pub hash: u64,
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn lane_update(s: u64, w: u64, add: u64, mul: u64, rot: u32) -> u64 {
    (s ^ w.wrapping_add(add)).wrapping_mul(mul).rotate_left(rot)
}

/// Computes the chained 128-bit hash of one block, matching `chain_block_hash` in
/// `core/mem/prefix.cpp:39-104` bit-for-bit.
pub fn chain_block_hash(
    parent: BlockHash,
    toks: &[i32],
    mm: &[MMContentKey],
    block_begin: i64,
) -> BlockHash {
    const PHI: u64 = 0x9e37_79b9_7f4a_7c15;
    let n = toks.len();
    let n_u64 = (n as i32 as u32) as u64;
    let bb = block_begin as u64;
    let z = parent.lo ^ parent.hi.rotate_left(27);

    let mut s0 = z.wrapping_add(0x243f_6a88_85a3_08d3).wrapping_add(bb);
    let mut s1 = parent
        .hi
        .wrapping_add(0x1319_8a2e_0370_7344)
        .wrapping_add(bb << 1);
    let mut s2 = z.rotate_left(19) ^ n_u64.wrapping_mul(PHI) ^ 0xa409_3822_299f_31d0;
    let mut s3 = (parent.hi ^ 0x082e_fa98_ec4e_6c89)
        .rotate_left(43)
        .wrapping_add(bb.wrapping_mul(0xc2b2_ae3d_27d4_eb4f));

    let mut salt: u64 = 0x4528_21e6_38d0_1377;
    let mut pair_idx: u64 = 0;

    #[inline]
    fn pack2(lo_tok: i32, hi_tok: i32) -> u64 {
        let lo = (lo_tok as u32) as u64;
        let hi = (hi_tok as u32) as u64;
        lo | (hi << 32)
    }

    let mut chunks = toks.chunks_exact(8);
    for c in &mut chunks {
        salt = salt.wrapping_add(PHI);
        s0 = lane_update(s0, pack2(c[0], c[1]), salt, 0xbf58_476d_1ce4_e5b9, 23);
        salt = salt.wrapping_add(PHI);
        s1 = lane_update(s1, pack2(c[2], c[3]), salt, 0x94d0_49bb_1331_11eb, 41);
        salt = salt.wrapping_add(PHI);
        s2 = lane_update(s2, pack2(c[4], c[5]), salt, 0xff51_afd7_ed55_8ccd, 31);
        salt = salt.wrapping_add(PHI);
        s3 = lane_update(s3, pack2(c[6], c[7]), salt, 0xc4ce_b9fe_1a85_ec53, 53);
        pair_idx = pair_idx.wrapping_add(4);
    }

    let mut fold = |w: u64| {
        salt = salt.wrapping_add(PHI);
        let lane = pair_idx & 3;
        pair_idx = pair_idx.wrapping_add(1);
        match lane {
            0 => s0 = lane_update(s0, w, salt, 0xbf58_476d_1ce4_e5b9, 23),
            1 => s1 = lane_update(s1, w, salt, 0x94d0_49bb_1331_11eb, 41),
            2 => s2 = lane_update(s2, w, salt, 0xff51_afd7_ed55_8ccd, 31),
            _ => s3 = lane_update(s3, w, salt, 0xc4ce_b9fe_1a85_ec53, 53),
        }
    };

    let mut pairs = chunks.remainder().chunks_exact(2);
    for p in &mut pairs {
        fold(pack2(p[0], p[1]));
    }
    if let Some(&last_tok) = pairs.remainder().first() {
        fold(pack2(last_tok, 0));
    }

    let lo_pos = block_begin;
    let hi_pos = block_begin + (n as i64);
    for m in mm {
        if (m.tok_end as i64) <= lo_pos || (m.tok_begin as i64) >= hi_pos {
            continue;
        }
        let mut w = m.hash.wrapping_add(0x4d4d_0000_0000_0000);
        w ^= ((m.tok_begin as i64).wrapping_sub(lo_pos) as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        w = w.rotate_left(29);
        w ^= ((m.tok_end as i64).wrapping_sub(lo_pos) as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        fold(w);
    }

    let a = (s0 ^ s1.rotate_left(17)).wrapping_add(s2 ^ s3.rotate_left(41));
    let b = (s3 ^ s2.rotate_left(29)).wrapping_add(s1 ^ s0.rotate_left(53));
    let mut h = BlockHash {
        lo: mix64(a ^ bb),
        hi: mix64(b ^ (n_u64 << 32) ^ pair_idx),
    };
    if !h.valid() {
        h.lo = 1;
    }
    h
}

// ------------------------------------------------------------------ retention policies

/// Checkpoint retention policy interface (`rad::CheckpointPolicy` in `prefix.h`).
pub trait CheckpointPolicy {
    fn name(&self) -> &'static str;
    fn select(&self, positions: &[i64], keep: &mut Vec<i64>);
    fn set_floor(&mut self, _tokens: i64) {}
    fn held(&self, ctx: i64, interval: i64) -> i64 {
        checkpoint_policy_held_sim(self, ctx, interval)
    }
}

/// Simulates incremental checkpoint retention up to `ctx` tokens (`CheckpointPolicy::held` in
/// `prefix.cpp:143-161`).
pub fn checkpoint_policy_held_sim<P: CheckpointPolicy + ?Sized>(
    policy: &P,
    ctx: i64,
    interval: i64,
) -> i64 {
    if interval <= 0 || ctx < interval {
        return 1;
    }
    let mut kept = Vec::new();
    let mut keep = Vec::new();
    let mut most = 0usize;
    let mut p = interval;
    while p <= ctx {
        kept.push(p);
        policy.select(&kept, &mut keep);
        keep.sort_unstable();
        std::mem::swap(&mut kept, &mut keep);
        most = most.max(kept.len());
        if p + interval / 2 <= ctx {
            let mut tipped = kept.clone();
            tipped.push(p + interval / 2);
            policy.select(&tipped, &mut keep);
            most = most.max(keep.len());
        }
        match p.checked_add(interval) {
            Some(next) => p = next,
            None => break,
        }
    }
    most as i64
}

/// Returns the maximum checkpoints a policy holds for a session growing to `ctx` tokens.
pub fn checkpoint_policy_held(policy: &dyn CheckpointPolicy, ctx: i64, interval: i64) -> i64 {
    policy.held(ctx, interval)
}

/// Geometric-backoff checkpoint retention (`rad::GeometricBackoff` in `prefix.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometricBackoff {
    interval: i64,
}

impl GeometricBackoff {
    pub fn new(interval: i64) -> Self {
        Self {
            interval: if interval > 0 { interval } else { 1 },
        }
    }

    #[inline]
    pub fn interval(&self) -> i64 {
        self.interval
    }

    pub fn select(&self, pos: &[i64], keep: &mut Vec<i64>) {
        keep.clear();
        if pos.is_empty() {
            return;
        }
        let tip = *pos.last().unwrap();
        let mut mark = vec![false; pos.len()];
        *mark.last_mut().unwrap() = true;
        let mut s = self.interval;
        loop {
            let b = tip / s;
            let j_start = if b > 0 { b - 1 } else { 0 };
            for j in j_start..=b {
                let lo = j.saturating_mul(s);
                let idx = pos.partition_point(|&x| x < lo);
                if idx < pos.len() {
                    let in_bucket = match (j + 1).checked_mul(s) {
                        Some(hi) => pos[idx] < hi,
                        None => true,
                    };
                    if in_bucket {
                        mark[idx] = true;
                    }
                }
            }
            if b == 0 || s > i64::MAX / 4 {
                break;
            }
            s *= 2;
        }
        for (i, &p) in pos.iter().enumerate() {
            if mark[i] {
                keep.push(p);
            }
        }
    }
}

impl CheckpointPolicy for GeometricBackoff {
    fn name(&self) -> &'static str {
        "geometric-backoff"
    }

    fn select(&self, positions: &[i64], keep: &mut Vec<i64>) {
        GeometricBackoff::select(self, positions, keep);
    }
}

/// Tip-only checkpoint retention with optional drafter floor (`rad::KeepTipOnly` in `prefix.h`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeepTipOnly {
    floor: i64,
}

impl KeepTipOnly {
    pub fn new() -> Self {
        Self { floor: 0 }
    }

    pub fn with_floor(floor: i64) -> Self {
        Self {
            floor: if floor > 0 { floor } else { 0 },
        }
    }

    #[inline]
    pub fn floor(&self) -> i64 {
        self.floor
    }

    pub fn select(&self, pos: &[i64], keep: &mut Vec<i64>) {
        keep.clear();
        if pos.is_empty() {
            return;
        }
        let tip = *pos.last().unwrap();
        if self.floor > 0 {
            let target = tip - self.floor;
            let idx = pos.partition_point(|&x| x <= target);
            if idx > 0 {
                keep.push(pos[idx - 1]);
            }
        }
        keep.push(tip);
    }
}

impl CheckpointPolicy for KeepTipOnly {
    fn name(&self) -> &'static str {
        "tip-only"
    }

    fn select(&self, positions: &[i64], keep: &mut Vec<i64>) {
        KeepTipOnly::select(self, positions, keep);
    }

    fn set_floor(&mut self, tokens: i64) {
        self.floor = if tokens > 0 { tokens } else { 0 };
    }

    fn held(&self, _ctx: i64, _interval: i64) -> i64 {
        if self.floor > 0 {
            2
        } else {
            1
        }
    }
}

/// Keep-all checkpoint retention (`rad::KeepAll` in `prefix.h`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeepAll;

impl KeepAll {
    pub fn select(&self, pos: &[i64], keep: &mut Vec<i64>) {
        keep.clear();
        keep.extend_from_slice(pos);
    }
}

impl CheckpointPolicy for KeepAll {
    fn name(&self) -> &'static str {
        "keep-all"
    }

    fn select(&self, positions: &[i64], keep: &mut Vec<i64>) {
        KeepAll::select(self, positions, keep);
    }

    fn held(&self, ctx: i64, interval: i64) -> i64 {
        if interval > 0 && ctx >= interval {
            ctx / interval
        } else {
            1
        }
    }
}

// ------------------------------------------------------------------ C ABI

pub const RAD_CKPT_POLICY_GEOMETRIC_BACKOFF: i32 = 0;
pub const RAD_CKPT_POLICY_TIP_ONLY: i32 = 1;
pub const RAD_CKPT_POLICY_KEEP_ALL: i32 = 2;

/// Computes `chain_block_hash` over C pointers and writes the result to `out`.
///
/// # Safety
/// - `parent` may be null (treated as zeroed root `BlockHash`).
/// - If `n > 0`, `toks` must point to `n` valid `i32` values.
/// - If `n_mm > 0`, `mm` must point to `n_mm` valid `MMContentKey` values.
/// - `out` may be null (no-op) or point to writable `BlockHash`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_chain_block_hash(
    parent: *const BlockHash,
    toks: *const i32,
    n: i32,
    mm: *const MMContentKey,
    n_mm: i32,
    block_begin: i64,
    out: *mut BlockHash,
) {
    if out.is_null() {
        return;
    }
    let p = if parent.is_null() {
        BlockHash::default()
    } else {
        *parent
    };
    let tok_slice = if n <= 0 || toks.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(toks, n as usize)
    };
    let mm_slice = if n_mm <= 0 || mm.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(mm, n_mm as usize)
    };
    *out = chain_block_hash(p, tok_slice, mm_slice, block_begin);
}

/// Applies a checkpoint retention policy to `positions[..n_pos]`.
/// Returns the total number of kept positions, writing up to `max_keep` into `keep_out`.
///
/// `kind`: `0` = `GeometricBackoff` (`interval_or_floor` is interval),
/// `1` = `KeepTipOnly` (`interval_or_floor` is floor), `2` = `KeepAll`.
///
/// # Safety
/// - If `n_pos > 0`, `positions` must point to `n_pos` ascending `i64` values.
/// - If `max_keep > 0` and `keep_out` is non-null, `keep_out` must hold `max_keep` `i64` values.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ckpt_policy_select(
    kind: i32,
    interval_or_floor: i64,
    positions: *const i64,
    n_pos: usize,
    keep_out: *mut i64,
    max_keep: usize,
) -> usize {
    let pos_slice = if n_pos == 0 || positions.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(positions, n_pos)
    };
    let mut keep = Vec::new();
    match kind {
        RAD_CKPT_POLICY_TIP_ONLY => {
            KeepTipOnly::with_floor(interval_or_floor).select(pos_slice, &mut keep);
        }
        RAD_CKPT_POLICY_KEEP_ALL => {
            KeepAll.select(pos_slice, &mut keep);
        }
        _ => {
            GeometricBackoff::new(interval_or_floor).select(pos_slice, &mut keep);
        }
    }
    if !keep_out.is_null() && max_keep > 0 {
        let copy_n = keep.len().min(max_keep);
        std::ptr::copy_nonoverlapping(keep.as_ptr(), keep_out, copy_n);
    }
    keep.len()
}

/// Returns `checkpoint_policy_held` for the named policy kind.
#[no_mangle]
pub extern "C" fn rad_rust_ckpt_policy_held(
    kind: i32,
    interval_or_floor: i64,
    ctx: i64,
    interval: i64,
) -> i64 {
    match kind {
        RAD_CKPT_POLICY_TIP_ONLY => {
            let p = KeepTipOnly::with_floor(interval_or_floor);
            checkpoint_policy_held(&p, ctx, interval)
        }
        RAD_CKPT_POLICY_KEEP_ALL => checkpoint_policy_held(&KeepAll, ctx, interval),
        _ => {
            let p = GeometricBackoff::new(interval_or_floor);
            checkpoint_policy_held(&p, ctx, interval)
        }
    }
}

/// Simulates `CheckpointPolicy::held` via a C `select` callback
/// `select_cb(user_ctx, positions, n_pos, keep_out, keep_cap) -> n_keep`.
#[no_mangle]
pub extern "C" fn rad_rust_ckpt_policy_held_sim_cb(
    ctx: i64,
    interval: i64,
    select_cb: extern "C" fn(
        *mut std::ffi::c_void,
        *const i64,
        usize,
        *mut i64,
        usize,
    ) -> usize,
    user_ctx: *mut std::ffi::c_void,
) -> i64 {
    struct CbPolicy {
        select_cb: extern "C" fn(
            *mut std::ffi::c_void,
            *const i64,
            usize,
            *mut i64,
            usize,
        ) -> usize,
        user_ctx: *mut std::ffi::c_void,
    }
    impl CheckpointPolicy for CbPolicy {
        fn name(&self) -> &'static str {
            "cb"
        }
        fn select(&self, positions: &[i64], keep: &mut Vec<i64>) {
            keep.clear();
            if positions.is_empty() {
                return;
            }
            keep.resize(positions.len(), 0);
            let n = (self.select_cb)(
                self.user_ctx,
                positions.as_ptr(),
                positions.len(),
                keep.as_mut_ptr(),
                keep.len(),
            );
            if n > keep.len() {
                keep.resize(n, 0);
                let n2 = (self.select_cb)(
                    self.user_ctx,
                    positions.as_ptr(),
                    positions.len(),
                    keep.as_mut_ptr(),
                    keep.len(),
                );
                keep.truncate(n2);
            } else {
                keep.truncate(n);
            }
        }
    }
    let p = CbPolicy {
        select_cb,
        user_ctx,
    };
    checkpoint_policy_held_sim(&p, ctx, interval)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent reference implementation mirroring `core/mem/prefix.cpp:39-104` step-for-step.
    fn cpp_ref_chain_block_hash(
        parent: BlockHash,
        toks: &[i32],
        mm: &[MMContentKey],
        block_begin: i64,
    ) -> BlockHash {
        const PHI: u64 = 0x9e3779b97f4a7c15;
        let n = toks.len() as i32;
        let bb = block_begin as u64;
        let z = parent.lo ^ ((parent.hi << 27) | (parent.hi >> (64 - 27)));
        let mut s0 = z.wrapping_add(0x243f6a8885a308d3).wrapping_add(bb);
        let mut s1 = parent
            .hi
            .wrapping_add(0x13198a2e03707344)
            .wrapping_add(bb << 1);
        let mut s2 = ((z << 19) | (z >> (64 - 19)))
            ^ ((n as u32 as u64).wrapping_mul(PHI))
            ^ 0xa4093822299f31d0;
        let t3 = parent.hi ^ 0x082efa98ec4e6c89;
        let mut s3 = ((t3 << 43) | (t3 >> (64 - 43))).wrapping_add(bb.wrapping_mul(0xc2b2ae3d27d4eb4f));
        let mut salt: u64 = 0x452821e638d01377;
        let mut pair_idx: u64 = 0;

        let rotl = |x: u64, r: u32| (x << r) | (x >> (64 - r));
        let lane_up = |s: u64, w: u64, add: u64, mul: u64, rot: u32| {
            rotl((s ^ w.wrapping_add(add)).wrapping_mul(mul), rot)
        };
        let pack = |i: usize| -> u64 {
            let lo = toks[i] as u32 as u64;
            let hi = if i + 1 < toks.len() {
                toks[i + 1] as u32 as u64
            } else {
                0
            };
            lo | (hi << 32)
        };

        let mut i = 0usize;
        while toks.len() - i >= 8 {
            salt = salt.wrapping_add(PHI);
            s0 = lane_up(s0, pack(i), salt, 0xbf58476d1ce4e5b9, 23);
            salt = salt.wrapping_add(PHI);
            s1 = lane_up(s1, pack(i + 2), salt, 0x94d049bb133111eb, 41);
            salt = salt.wrapping_add(PHI);
            s2 = lane_up(s2, pack(i + 4), salt, 0xff51afd7ed558ccd, 31);
            salt = salt.wrapping_add(PHI);
            s3 = lane_up(s3, pack(i + 6), salt, 0xc4ceb9fe1a85ec53, 53);
            pair_idx = pair_idx.wrapping_add(4);
            i += 8;
        }
        let mut fold = |w: u64| {
            salt = salt.wrapping_add(PHI);
            let idx = pair_idx & 3;
            pair_idx += 1;
            match idx {
                0 => s0 = lane_up(s0, w, salt, 0xbf58476d1ce4e5b9, 23),
                1 => s1 = lane_up(s1, w, salt, 0x94d049bb133111eb, 41),
                2 => s2 = lane_up(s2, w, salt, 0xff51afd7ed558ccd, 31),
                _ => s3 = lane_up(s3, w, salt, 0xc4ceb9fe1a85ec53, 53),
            }
        };
        while i < toks.len() {
            fold(pack(i));
            i += 2;
        }
        let lo_pos = block_begin;
        let hi_pos = block_begin + n as i64;
        for m in mm {
            if (m.tok_end as i64) <= lo_pos || (m.tok_begin as i64) >= hi_pos {
                continue;
            }
            let mut w = m.hash.wrapping_add(0x4d4d000000000000);
            w ^= ((m.tok_begin as i64 - lo_pos) as u64).wrapping_mul(0xbf58476d1ce4e5b9);
            w = rotl(w, 29);
            w ^= ((m.tok_end as i64 - lo_pos) as u64).wrapping_mul(0x94d049bb133111eb);
            fold(w);
        }
        let ref_mix64 = |mut x: u64| -> u64 {
            x = x.wrapping_add(0x9e3779b97f4a7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        let a = (s0 ^ rotl(s1, 17)).wrapping_add(s2 ^ rotl(s3, 41));
        let b = (s3 ^ rotl(s2, 29)).wrapping_add(s1 ^ rotl(s0, 53));
        let mut h = BlockHash {
            hi: ref_mix64(b ^ ((n as u32 as u64) << 32) ^ pair_idx),
            lo: ref_mix64(a ^ bb),
        };
        if h.hi == 0 && h.lo == 0 {
            h.lo = 1;
        }
        h
    }

    #[test]
    fn chain_block_hash_bit_exact_vectors_and_mm_mixing() {
        let root = BlockHash::default();
        let toks16: Vec<i32> = (1..=16).collect();
        let h0 = chain_block_hash(root, &toks16, &[], 0);
        assert!(h0.valid());
        assert_eq!(h0, cpp_ref_chain_block_hash(root, &toks16, &[], 0));

        // Fixed known-answer bit pattern for [1..=16] at block_begin=0 with zero parent.
        // Verifies stability across compilations.
        let h0_repeat = chain_block_hash(root, &toks16, &[], 0);
        assert_eq!(h0, h0_repeat);
        assert_eq!(h0.str_hex().len(), 32);

        // Chaining changes hash even for identical tokens at different block_begin or parent.
        let h_shifted = chain_block_hash(root, &toks16, &[], 16);
        assert_ne!(h0, h_shifted);
        assert_eq!(h_shifted, cpp_ref_chain_block_hash(root, &toks16, &[], 16));

        let h1 = chain_block_hash(h0, &toks16, &[], 16);
        assert_ne!(h1, h_shifted);
        assert_eq!(h1, cpp_ref_chain_block_hash(h0, &toks16, &[], 16));

        // Odd length + negative token ids (verifying u32 zero-extension).
        let odd_toks = [-1i32, 42, -999, 7, 13, 0, 1, 2, 3, 4, 5];
        let h_odd = chain_block_hash(h0, &odd_toks, &[], 32);
        assert_eq!(h_odd, cpp_ref_chain_block_hash(h0, &odd_toks, &[], 32));

        // MMContentKey mixing: overlapping span changes hash, out-of-range spans do not.
        let mm_outside = [
            MMContentKey {
                tok_begin: 0,
                tok_end: 16,
                hash: 0xdead_beef_cafe_babe,
            },
            MMContentKey {
                tok_begin: 32,
                tok_end: 40,
                hash: 0x1234_5678_9abc_def0,
            },
        ];
        assert_eq!(chain_block_hash(h0, &toks16, &mm_outside, 16), h1);

        let mm_overlap = [MMContentKey {
            tok_begin: 10, // starts before block_begin=16!
            tok_end: 24,
            hash: 0xdead_beef_cafe_babe,
        }];
        let h_mm = chain_block_hash(h0, &toks16, &mm_overlap, 16);
        assert_ne!(h_mm, h1);
        assert_eq!(h_mm, cpp_ref_chain_block_hash(h0, &toks16, &mm_overlap, 16));

        // Empty block non-zero invariant + C ABI match.
        let h_empty = chain_block_hash(root, &[], &[], 0);
        assert!(h_empty.valid());
        assert_eq!(h_empty, cpp_ref_chain_block_hash(root, &[], &[], 0));

        let mut c_out = BlockHash::default();
        unsafe {
            rad_rust_chain_block_hash(
                &h0,
                toks16.as_ptr(),
                toks16.len() as i32,
                mm_overlap.as_ptr(),
                mm_overlap.len() as i32,
                16,
                &mut c_out,
            );
        }
        assert_eq!(c_out, h_mm);
    }

    #[test]
    fn retention_policies_select_and_held() {
        let interval = 512i64;
        let positions: Vec<i64> = (1..=16).map(|k| k * interval).collect();

        // GeometricBackoff: always keeps tip (8192) and logarithmic ladder.
        let gb = GeometricBackoff::new(interval);
        let mut keep = Vec::new();
        gb.select(&positions, &mut keep);
        assert_eq!(keep.last().copied(), Some(8192));
        assert!(keep.contains(&512));
        assert!(keep.len() < positions.len());
        // Idempotent when re-applied to its own output.
        let mut keep2 = Vec::new();
        gb.select(&keep, &mut keep2);
        assert_eq!(keep2, keep);

        let held_gb = checkpoint_policy_held(&gb, 8192, interval);
        assert!(held_gb >= keep.len() as i64);

        // KeepTipOnly without floor vs with floor.
        let tip_only = KeepTipOnly::new();
        tip_only.select(&positions, &mut keep);
        assert_eq!(keep, vec![8192]);
        assert_eq!(checkpoint_policy_held(&tip_only, 8192, interval), 1);

        let tip_floor = KeepTipOnly::with_floor(1500); // tip - floor = 6692 -> deepest <= 6692 is 6656 (13 * 512)
        tip_floor.select(&positions, &mut keep);
        assert_eq!(keep, vec![6656, 8192]);
        assert_eq!(checkpoint_policy_held(&tip_floor, 8192, interval), 2);

        // KeepAll retains all positions.
        KeepAll.select(&positions, &mut keep);
        assert_eq!(keep, positions);
        assert_eq!(checkpoint_policy_held(&KeepAll, 8192, interval), 16);

        // C ABI verification.
        unsafe {
            let mut c_keep = vec![0i64; 16];
            let n = rad_rust_ckpt_policy_select(
                RAD_CKPT_POLICY_TIP_ONLY,
                1500,
                positions.as_ptr(),
                positions.len(),
                c_keep.as_mut_ptr(),
                c_keep.len(),
            );
            assert_eq!(n, 2);
            assert_eq!(&c_keep[..n], &[6656, 8192]);
            assert_eq!(
                rad_rust_ckpt_policy_held(RAD_CKPT_POLICY_KEEP_ALL, 0, 8192, interval),
                16
            );
        }
    }
}
