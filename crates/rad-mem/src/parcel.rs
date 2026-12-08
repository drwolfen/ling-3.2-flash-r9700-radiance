//! Disaggregated parcel interval and snapshot slicing math matching `core/mem/parcel.h` and
//! `parcel.cpp`.

pub const RAD_KV_FULL: i32 = 0;
pub const RAD_KV_WINDOW: i32 = 1;
pub const RAD_KV_LINEAR: i32 = 2;
pub const RAD_KV_CONV: i32 = 3;
pub const RAD_KV_RING: i32 = 4;

/// One contiguous sub-slice mapping bytes or channels from a prefill rank into a decode rank.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParcelSliceSpan {
    pub pre_rank: i32,
    pub pre_off: i64,
    pub dec_off: i64,
    pub len: i64,
}

/// Cross-rank snapshot slice span (`rad::ParcelSnapSpan` in `parcel.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParcelSnapSpan {
    pub pre_rank: i32,
    pub dec_rank: i32,
    pub pre_off: i64,
    pub dec_off: i64,
    pub len: i64,
}

/// Per-snapshot-group layout metadata (`ParcelLayout::SnapGroup` in `parcel.h`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapGroup {
    pub kind: i32,
    pub group_idx: i32,
    pub n_layers: i64,
    pub conv_width: i64,
    pub conv_slots: i64,
    pub elem_bytes: i64,
    pub window_blocks: i64,
    pub total_layer_bytes: i64,
    pub replicated: bool,
    pub drafter: bool,
    pub conv_parts: Vec<i64>,
    pub rank_conv_parts: Vec<Vec<i64>>,
    pub rank_off: Vec<i64>,
    pub rank_layer_off: Vec<i64>,
    pub rank_layer_bytes: Vec<i64>,
}

impl Default for SnapGroup {
    fn default() -> Self {
        Self {
            kind: 0,
            group_idx: -1,
            n_layers: 0,
            conv_width: 0,
            conv_slots: 0,
            elem_bytes: 0,
            window_blocks: 0,
            total_layer_bytes: 0,
            replicated: false,
            drafter: false,
            conv_parts: Vec::new(),
            rank_conv_parts: Vec::new(),
            rank_off: Vec::new(),
            rank_layer_off: Vec::new(),
            rank_layer_bytes: Vec::new(),
        }
    }
}

/// Intersects a decode rank's logical interval `[d_lo, d_lo + d_len)` against all prefill ranks'
/// intervals `[pre_off[r], pre_off[r] + pre_len[r])`.
///
/// When prefill ranks overlap, deterministically sources each sub-interval from the lowest
/// covering prefill rank. Returns `false` if any sub-range is uncovered.
pub fn parcel_intersect_intervals(
    pre_off: &[i64],
    pre_len: &[i64],
    d_lo: i64,
    d_len: i64,
    mut out: Option<&mut Vec<ParcelSliceSpan>>,
) -> bool {
    if let Some(ref mut v) = out {
        v.clear();
    }
    if d_len <= 0 {
        return true;
    }
    if d_lo < 0 || pre_off.len() != pre_len.len() || pre_off.is_empty() {
        return false;
    }
    let d_hi = d_lo + d_len;
    let mut cur = d_lo;
    while cur < d_hi {
        let mut best_r: i32 = -1;
        let mut best_p_lo: i64 = 0;
        let mut best_p_hi: i64 = 0;
        for r in 0..pre_off.len() {
            if pre_len[r] <= 0 || pre_off[r] < 0 {
                continue;
            }
            let p_lo = pre_off[r];
            let p_hi = p_lo + pre_len[r];
            if p_lo <= cur && cur < p_hi {
                best_r = r as i32;
                best_p_lo = p_lo;
                best_p_hi = p_hi;
                break;
            }
        }
        if best_r < 0 {
            return false;
        }
        let take = d_hi.min(best_p_hi) - cur;
        if take <= 0 {
            return false;
        }
        if let Some(ref mut v) = out {
            v.push(ParcelSliceSpan {
                pre_rank: best_r,
                pre_off: cur - best_p_lo,
                dec_off: cur - d_lo,
                len: take,
            });
        }
        cur += take;
    }
    true
}

/// Computes effective per-rank layer byte offsets for a non-conv snapshot group.
pub fn snap_effective_offs(g: &SnapGroup, tp_n: i32, offs: &mut Vec<i64>) -> bool {
    if tp_n <= 0 {
        offs.clear();
        return false;
    }
    let n = tp_n as usize;
    offs.clear();
    offs.resize(n, 0);
    if g.rank_layer_bytes.len() != n || g.total_layer_bytes <= 0 {
        return false;
    }
    if g.rank_layer_off.len() == n {
        for r in 0..n {
            let ro = g.rank_layer_off[r];
            let rb = g.rank_layer_bytes[r];
            if ro < 0 || rb < 0 || ro + rb > g.total_layer_bytes {
                return false;
            }
            offs[r] = ro;
        }
        return true;
    }
    let mut sum = 0i64;
    let mut all_full = true;
    let mut all_eq = true;
    let r0 = g.rank_layer_bytes[0];
    for r in 0..n {
        let rb = g.rank_layer_bytes[r];
        if rb < 0 || rb > g.total_layer_bytes {
            return false;
        }
        if rb != g.total_layer_bytes {
            all_full = false;
        }
        if rb != r0 {
            all_eq = false;
        }
        sum += rb;
    }
    if g.replicated || all_full {
        return all_full;
    }
    if g.kind == RAD_KV_LINEAR && !all_eq {
        return false;
    }
    if sum != g.total_layer_bytes {
        return false;
    }
    let mut off = 0i64;
    for r in 0..n {
        offs[r] = off;
        off += g.rank_layer_bytes[r];
    }
    true
}

/// Resolves per-rank channel part counts and global part totals for a `RAD_KV_CONV` group.
pub fn conv_effective_parts(
    g: &SnapGroup,
    tp_n: i32,
    out: &mut Vec<Vec<i64>>,
    part_totals: &mut Vec<i64>,
) -> bool {
    out.clear();
    part_totals.clear();
    if tp_n <= 0
        || g.elem_bytes <= 0
        || g.conv_slots <= 0
        || g.rank_layer_bytes.len() != tp_n as usize
    {
        return false;
    }
    let n = tp_n as usize;
    let cb = g.conv_slots * g.elem_bytes;
    let mut tot_ch = 0i64;
    if g.replicated {
        if g.rank_layer_bytes[0] <= 0 || g.rank_layer_bytes[0] % cb != 0 {
            return false;
        }
        tot_ch = g.rank_layer_bytes[0] / cb;
        for r in 1..n {
            if g.rank_layer_bytes[r] != g.rank_layer_bytes[0] {
                return false;
            }
        }
    } else {
        for r in 0..n {
            if g.rank_layer_bytes[r] < 0 || g.rank_layer_bytes[r] % cb != 0 {
                return false;
            }
            tot_ch += g.rank_layer_bytes[r] / cb;
        }
    }
    if tot_ch <= 0 {
        return false;
    }
    out.resize(n, Vec::new());
    if g.rank_conv_parts.len() == n && !g.rank_conv_parts[0].is_empty() {
        let np = g.rank_conv_parts[0].len();
        for r in 0..n {
            if g.rank_conv_parts[r].len() != np {
                return false;
            }
            let mut rsum = 0i64;
            for &c in &g.rank_conv_parts[r] {
                if c < 0 {
                    return false;
                }
                rsum += c;
            }
            if rsum != g.rank_layer_bytes[r] / cb {
                return false;
            }
            out[r] = g.rank_conv_parts[r].clone();
        }
        part_totals.assign_val(np, 0);
        for p in 0..np {
            if g.replicated {
                part_totals[p] = out[0][p];
                for r in 1..n {
                    if out[r][p] != part_totals[p] {
                        return false;
                    }
                }
            } else {
                for r in 0..n {
                    part_totals[p] += out[r][p];
                }
            }
        }
    } else if g.replicated || tp_n == 1 {
        let parts = if !g.conv_parts.is_empty() {
            g.conv_parts.clone()
        } else {
            vec![tot_ch]
        };
        let mut psum = 0i64;
        for &c in &parts {
            if c < 0 {
                return false;
            }
            psum += c;
        }
        if psum != tot_ch {
            return false;
        }
        for r in 0..n {
            if g.rank_layer_bytes[r] != tot_ch * cb {
                return false;
            }
            out[r] = parts.clone();
        }
        *part_totals = parts;
    } else {
        if g.conv_parts.is_empty() {
            return false;
        }
        let np = g.conv_parts.len();
        let mut rsum = 0i64;
        for &c in &g.conv_parts {
            if c <= 0 {
                return false;
            }
            rsum += c;
        }
        if rsum * (tp_n as i64) != tot_ch {
            return false;
        }
        part_totals.assign_val(np, 0);
        for p in 0..np {
            part_totals[p] = g.conv_parts[p] * (tp_n as i64);
        }
        for r in 0..n {
            if g.rank_layer_bytes[r] != rsum * cb {
                return false;
            }
            out[r] = g.conv_parts.clone();
        }
    }
    let check_tot: i64 = part_totals.iter().sum();
    check_tot == tot_ch
}

trait VecAssignVal<T> {
    fn assign_val(&mut self, n: usize, val: T);
}
impl<T: Clone> VecAssignVal<T> for Vec<T> {
    fn assign_val(&mut self, n: usize, val: T) {
        self.clear();
        self.resize(n, val);
    }
}

/// Aligns conv part decompositions between prefill and decode `SnapGroup`s.
pub fn conv_align_parts(
    pg: &SnapGroup,
    pre_tp: i32,
    dg: &SnapGroup,
    dec_tp: i32,
    pp: &mut Vec<Vec<i64>>,
    dp: &mut Vec<Vec<i64>>,
    tot: Option<&mut Vec<i64>>,
) -> bool {
    let mut ptot = Vec::new();
    let mut dtot = Vec::new();
    if !conv_effective_parts(pg, pre_tp, pp, &mut ptot)
        || !conv_effective_parts(dg, dec_tp, dp, &mut dtot)
    {
        return false;
    }
    if pp[0].len() == 1 && dp[0].len() > 1 && (pre_tp == 1 || pg.replicated) {
        let dtot_sum: i64 = dtot.iter().sum();
        if dtot_sum != ptot[0] {
            return false;
        }
        for v in pp.iter_mut() {
            *v = dtot.clone();
        }
        ptot = dtot.clone();
    } else if dp[0].len() == 1 && pp[0].len() > 1 && (dec_tp == 1 || dg.replicated) {
        let ptot_sum: i64 = ptot.iter().sum();
        if ptot_sum != dtot[0] {
            return false;
        }
        for v in dp.iter_mut() {
            *v = ptot.clone();
        }
        dtot = ptot.clone();
    }
    if ptot != dtot {
        return false;
    }
    if let Some(t) = tot {
        *t = ptot;
    }
    true
}

/// Computes cross-rank channel slice spans for a `RAD_KV_CONV` group.
pub fn conv_slice_spans(
    pg: &SnapGroup,
    pre_tp: i32,
    dg: &SnapGroup,
    dec_tp: i32,
    mut out: Option<&mut Vec<ParcelSnapSpan>>,
) -> bool {
    if let Some(ref mut v) = out {
        v.clear();
    }
    let mut pp = Vec::new();
    let mut dp = Vec::new();
    let mut ptot = Vec::new();
    if !conv_align_parts(pg, pre_tp, dg, dec_tp, &mut pp, &mut dp, Some(&mut ptot)) {
        return false;
    }
    let pre_n = pre_tp as usize;
    let dec_n = dec_tp as usize;
    let mut pre_ch_cur = vec![0i64; pre_n];
    let mut dec_ch_cur = vec![0i64; dec_n];
    let mut spans = Vec::new();
    for part in 0..ptot.len() {
        let mut p_off = vec![0i64; pre_n];
        let mut p_len = vec![0i64; pre_n];
        let mut po = 0i64;
        for pr in 0..pre_n {
            p_off[pr] = if pg.replicated { 0 } else { po };
            p_len[pr] = pp[pr][part];
            if !pg.replicated {
                po += p_len[pr];
            }
        }
        let mut doff = 0i64;
        for dr in 0..dec_n {
            let d_lo = if dg.replicated { 0 } else { doff };
            let d_len = dp[dr][part];
            if !dg.replicated {
                doff += d_len;
            }
            if d_len <= 0 {
                continue;
            }
            let want_spans = if out.is_some() {
                Some(&mut spans)
            } else {
                None
            };
            if !parcel_intersect_intervals(&p_off, &p_len, d_lo, d_len, want_spans) {
                return false;
            }
            if let Some(ref mut v) = out {
                for sp in &spans {
                    v.push(ParcelSnapSpan {
                        pre_rank: sp.pre_rank,
                        dec_rank: dr as i32,
                        pre_off: pre_ch_cur[sp.pre_rank as usize] + sp.pre_off,
                        dec_off: dec_ch_cur[dr] + sp.dec_off,
                        len: sp.len,
                    });
                }
            }
        }
        for pr in 0..pre_n {
            pre_ch_cur[pr] += pp[pr][part];
        }
        for dr in 0..dec_n {
            dec_ch_cur[dr] += dp[dr][part];
        }
    }
    true
}

/// Computes cross-rank byte slice spans for a `RAD_KV_LINEAR` or `RAD_KV_WINDOW` group.
pub fn snap_slice_spans(
    pg: &SnapGroup,
    pre_tp: i32,
    dg: &SnapGroup,
    dec_tp: i32,
    mut out: Option<&mut Vec<ParcelSnapSpan>>,
) -> bool {
    if let Some(ref mut v) = out {
        v.clear();
    }
    let mut p_offs = Vec::new();
    let mut d_offs = Vec::new();
    if !snap_effective_offs(pg, pre_tp, &mut p_offs)
        || !snap_effective_offs(dg, dec_tp, &mut d_offs)
    {
        return false;
    }
    let mut spans = Vec::new();
    for dr in 0..(dec_tp as usize) {
        let db = dg.rank_layer_bytes[dr];
        if db <= 0 {
            continue;
        }
        let want_spans = if out.is_some() {
            Some(&mut spans)
        } else {
            None
        };
        if !parcel_intersect_intervals(&p_offs, &pg.rank_layer_bytes, d_offs[dr], db, want_spans) {
            return false;
        }
        if let Some(ref mut v) = out {
            for sp in &spans {
                v.push(ParcelSnapSpan {
                    pre_rank: sp.pre_rank,
                    dec_rank: dr as i32,
                    pre_off: sp.pre_off,
                    dec_off: sp.dec_off,
                    len: sp.len,
                });
            }
        }
    }
    true
}

// ------------------------------------------------------------------ C ABI

/// Intersects `[d_lo, d_lo + d_len)` against `n_pre` prefill intervals.
/// Returns `true` if the full interval is covered, `false` otherwise.
/// Writes the total span count to `*out_count` (if non-null) and copies up to `max_out` spans into
/// `out_spans` (if non-null).
///
/// # Safety
/// If `n_pre > 0`, `pre_off` and `pre_len` must point to `n_pre` valid `i64` elements.
/// `out_spans` (when non-null) must point to space for at least `max_out` `ParcelSliceSpan` values.
/// `out_count` may be null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_parcel_intersect_intervals(
    pre_off: *const i64,
    pre_len: *const i64,
    n_pre: i32,
    d_lo: i64,
    d_len: i64,
    out_spans: *mut ParcelSliceSpan,
    max_out: i32,
    out_count: *mut i32,
) -> bool {
    if !out_count.is_null() {
        *out_count = 0;
    }
    if d_len <= 0 {
        return true;
    }
    if n_pre <= 0 || pre_off.is_null() || pre_len.is_null() {
        return false;
    }
    let po = std::slice::from_raw_parts(pre_off, n_pre as usize);
    let pl = std::slice::from_raw_parts(pre_len, n_pre as usize);
    let mut spans = Vec::new();
    let ok = parcel_intersect_intervals(po, pl, d_lo, d_len, Some(&mut spans));
    if !ok {
        return false;
    }
    if !out_count.is_null() {
        *out_count = spans.len() as i32;
    }
    if !out_spans.is_null() && max_out > 0 {
        let copy_n = spans.len().min(max_out as usize);
        std::ptr::copy_nonoverlapping(spans.as_ptr(), out_spans, copy_n);
    }
    true
}

/// FFI view of `ParcelLayout::SnapGroup`.
#[repr(C)]
pub struct RadRustSnapGroupRef {
    pub kind: i32,
    pub group_idx: i32,
    pub n_layers: i64,
    pub conv_width: i64,
    pub conv_slots: i64,
    pub elem_bytes: i64,
    pub window_blocks: i64,
    pub total_layer_bytes: i64,
    pub replicated: bool,
    pub drafter: bool,
    pub conv_parts: *const i64,
    pub conv_parts_len: usize,
    pub rank_conv_parts_flat: *const i64,
    pub rank_conv_parts_lens: *const usize,
    pub rank_conv_parts_ranks: usize,
    pub rank_off: *const i64,
    pub rank_off_len: usize,
    pub rank_layer_off: *const i64,
    pub rank_layer_off_len: usize,
    pub rank_layer_bytes: *const i64,
    pub rank_layer_bytes_len: usize,
}

unsafe fn slice_i64(ptr: *const i64, len: usize) -> Vec<i64> {
    if len == 0 || ptr.is_null() {
        Vec::new()
    } else {
        std::slice::from_raw_parts(ptr, len).to_vec()
    }
}

unsafe fn ref_to_snap_group(r: &RadRustSnapGroupRef) -> SnapGroup {
    let mut rank_conv_parts = Vec::with_capacity(r.rank_conv_parts_ranks);
    if r.rank_conv_parts_ranks > 0 && !r.rank_conv_parts_lens.is_null() {
        let lens = std::slice::from_raw_parts(r.rank_conv_parts_lens, r.rank_conv_parts_ranks);
        let total: usize = lens.iter().sum();
        let flat = if total > 0 && !r.rank_conv_parts_flat.is_null() {
            std::slice::from_raw_parts(r.rank_conv_parts_flat, total)
        } else {
            &[]
        };
        let mut cur = 0usize;
        for &l in lens {
            let end = cur.saturating_add(l).min(flat.len());
            rank_conv_parts.push(flat[cur..end].to_vec());
            cur = end;
        }
    }
    SnapGroup {
        kind: r.kind,
        group_idx: r.group_idx,
        n_layers: r.n_layers,
        conv_width: r.conv_width,
        conv_slots: r.conv_slots,
        elem_bytes: r.elem_bytes,
        window_blocks: r.window_blocks,
        total_layer_bytes: r.total_layer_bytes,
        replicated: r.replicated,
        drafter: r.drafter,
        conv_parts: slice_i64(r.conv_parts, r.conv_parts_len),
        rank_conv_parts,
        rank_off: slice_i64(r.rank_off, r.rank_off_len),
        rank_layer_off: slice_i64(r.rank_layer_off, r.rank_layer_off_len),
        rank_layer_bytes: slice_i64(r.rank_layer_bytes, r.rank_layer_bytes_len),
    }
}

/// Computes effective per-rank layer byte offsets for a non-conv `SnapGroup`.
///
/// # Safety
/// `g` must be valid; `out_offs` must hold at least `tp_n` elements when `tp_n > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_parcel_snap_effective_offs(
    g: *const RadRustSnapGroupRef,
    tp_n: i32,
    out_offs: *mut i64,
    cap: usize,
    out_len: *mut usize,
) -> bool {
    if g.is_null() || tp_n <= 0 {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return false;
    }
    let sg = ref_to_snap_group(&*g);
    let mut offs = Vec::new();
    let ok = snap_effective_offs(&sg, tp_n, &mut offs);
    if !out_len.is_null() {
        *out_len = offs.len();
    }
    if !out_offs.is_null() && cap > 0 {
        let n = offs.len().min(cap);
        std::ptr::copy_nonoverlapping(offs.as_ptr(), out_offs, n);
    }
    ok
}

/// Resolves per-rank channel parts and global totals for a `RAD_KV_CONV` group, delivering the
/// result via `cb(ctx, parts_flat, part_lens, n_ranks, totals, n_parts)`.
///
/// # Safety
/// `g` must point to a valid `RadRustSnapGroupRef`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_parcel_conv_effective_parts(
    g: *const RadRustSnapGroupRef,
    tp_n: i32,
    cb: Option<
        extern "C" fn(
            *mut std::ffi::c_void,
            *const i64,
            *const usize,
            usize,
            *const i64,
            usize,
        ),
    >,
    ctx: *mut std::ffi::c_void,
) -> bool {
    if g.is_null() {
        return false;
    }
    let sg = ref_to_snap_group(&*g);
    let mut out = Vec::new();
    let mut totals = Vec::new();
    if !conv_effective_parts(&sg, tp_n, &mut out, &mut totals) {
        return false;
    }
    if let Some(f) = cb {
        let lens: Vec<usize> = out.iter().map(Vec::len).collect();
        let flat: Vec<i64> = out.iter().flat_map(|v| v.iter().copied()).collect();
        f(
            ctx,
            flat.as_ptr(),
            lens.as_ptr(),
            lens.len(),
            totals.as_ptr(),
            totals.len(),
        );
    }
    true
}

/// Aligns conv part decompositions between prefill and decode `SnapGroup`s, delivering `(pp, dp, tot)`
/// via `cb`.
///
/// # Safety
/// `pg` and `dg` must point to valid `RadRustSnapGroupRef` structs.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_parcel_conv_align_parts(
    pg: *const RadRustSnapGroupRef,
    pre_tp: i32,
    dg: *const RadRustSnapGroupRef,
    dec_tp: i32,
    cb: Option<
        extern "C" fn(
            *mut std::ffi::c_void,
            *const i64,
            *const usize,
            usize,
            *const i64,
            *const usize,
            usize,
            *const i64,
            usize,
        ),
    >,
    ctx: *mut std::ffi::c_void,
) -> bool {
    if pg.is_null() || dg.is_null() {
        return false;
    }
    let psg = ref_to_snap_group(&*pg);
    let dsg = ref_to_snap_group(&*dg);
    let mut pp = Vec::new();
    let mut dp = Vec::new();
    let mut tot = Vec::new();
    if !conv_align_parts(&psg, pre_tp, &dsg, dec_tp, &mut pp, &mut dp, Some(&mut tot)) {
        return false;
    }
    if let Some(f) = cb {
        let plens: Vec<usize> = pp.iter().map(Vec::len).collect();
        let pflat: Vec<i64> = pp.iter().flat_map(|v| v.iter().copied()).collect();
        let dlens: Vec<usize> = dp.iter().map(Vec::len).collect();
        let dflat: Vec<i64> = dp.iter().flat_map(|v| v.iter().copied()).collect();
        f(
            ctx,
            pflat.as_ptr(),
            plens.as_ptr(),
            plens.len(),
            dflat.as_ptr(),
            dlens.as_ptr(),
            dlens.len(),
            tot.as_ptr(),
            tot.len(),
        );
    }
    true
}

/// Computes cross-rank channel slice spans for a `RAD_KV_CONV` group.
///
/// # Safety
/// `pg` and `dg` must point to valid `RadRustSnapGroupRef` structs.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_parcel_conv_slice_spans(
    pg: *const RadRustSnapGroupRef,
    pre_tp: i32,
    dg: *const RadRustSnapGroupRef,
    dec_tp: i32,
    cb: Option<extern "C" fn(*mut std::ffi::c_void, *const ParcelSnapSpan, usize)>,
    ctx: *mut std::ffi::c_void,
) -> bool {
    if pg.is_null() || dg.is_null() {
        return false;
    }
    let psg = ref_to_snap_group(&*pg);
    let dsg = ref_to_snap_group(&*dg);
    let mut spans = Vec::new();
    let ok = conv_slice_spans(
        &psg,
        pre_tp,
        &dsg,
        dec_tp,
        if cb.is_some() { Some(&mut spans) } else { None },
    );
    if ok {
        if let Some(f) = cb {
            f(ctx, spans.as_ptr(), spans.len());
        }
    }
    ok
}

/// Computes cross-rank byte slice spans for a `RAD_KV_LINEAR` or `RAD_KV_WINDOW` group.
///
/// # Safety
/// `pg` and `dg` must point to valid `RadRustSnapGroupRef` structs.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_parcel_snap_slice_spans(
    pg: *const RadRustSnapGroupRef,
    pre_tp: i32,
    dg: *const RadRustSnapGroupRef,
    dec_tp: i32,
    cb: Option<extern "C" fn(*mut std::ffi::c_void, *const ParcelSnapSpan, usize)>,
    ctx: *mut std::ffi::c_void,
) -> bool {
    if pg.is_null() || dg.is_null() {
        return false;
    }
    let psg = ref_to_snap_group(&*pg);
    let dsg = ref_to_snap_group(&*dg);
    let mut spans = Vec::new();
    let ok = snap_slice_spans(
        &psg,
        pre_tp,
        &dsg,
        dec_tp,
        if cb.is_some() { Some(&mut spans) } else { None },
    );
    if ok {
        if let Some(f) = cb {
            f(ctx, spans.as_ptr(), spans.len());
        }
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intersect_intervals_disjoint_and_overlapping_deterministic() {
        // Two prefill ranks covering [0, 64) and [64, 128), decode asks [32, 128).
        let mut out = Vec::new();
        assert!(parcel_intersect_intervals(
            &[0, 64],
            &[64, 64],
            32,
            96,
            Some(&mut out)
        ));
        assert_eq!(
            out,
            vec![
                ParcelSliceSpan {
                    pre_rank: 0,
                    pre_off: 32,
                    dec_off: 0,
                    len: 32,
                },
                ParcelSliceSpan {
                    pre_rank: 1,
                    pre_off: 0,
                    dec_off: 32,
                    len: 64,
                },
            ]
        );

        // Overlapping / replicated heads: lowest rank wins deterministically.
        assert!(parcel_intersect_intervals(
            &[0, 0, 32],
            &[64, 64, 96],
            16,
            80,
            Some(&mut out)
        ));
        assert_eq!(
            out,
            vec![
                ParcelSliceSpan {
                    pre_rank: 0,
                    pre_off: 16,
                    dec_off: 0,
                    len: 48,
                },
                ParcelSliceSpan {
                    pre_rank: 2,
                    pre_off: 32,
                    dec_off: 48,
                    len: 32,
                },
            ]
        );

        // Uncovered gap returns false.
        assert!(!parcel_intersect_intervals(
            &[0, 80],
            &[64, 48],
            32,
            64,
            Some(&mut out)
        ));

        // C ABI check.
        unsafe {
            let mut buf = [ParcelSliceSpan::default(); 4];
            let mut count = 0i32;
            let pre_o = [0i64, 64];
            let pre_l = [64i64, 64];
            assert!(rad_rust_parcel_intersect_intervals(
                pre_o.as_ptr(),
                pre_l.as_ptr(),
                2,
                32,
                96,
                buf.as_mut_ptr(),
                4,
                &mut count
            ));
            assert_eq!(count, 2);
            assert_eq!(buf[0].pre_rank, 0);
            assert_eq!(buf[1].pre_rank, 1);
        }
    }

    #[test]
    fn snap_effective_offs_and_conv_align() {
        let g = SnapGroup {
            kind: RAD_KV_LINEAR,
            total_layer_bytes: 2048,
            rank_layer_bytes: vec![1024, 1024],
            ..Default::default()
        };
        let mut offs = Vec::new();
        assert!(snap_effective_offs(&g, 2, &mut offs));
        assert_eq!(offs, vec![0, 1024]);

        // Uneven LINEAR without explicit rank_layer_off is rejected.
        let bad = SnapGroup {
            kind: RAD_KV_LINEAR,
            total_layer_bytes: 2048,
            rank_layer_bytes: vec![1536, 512],
            ..Default::default()
        };
        assert!(!snap_effective_offs(&bad, 2, &mut offs));

        // Conv align parts: TP=1 prefill (single unsplit total) -> TP=2 decode [q|k|v].
        let pg = SnapGroup {
            kind: RAD_KV_CONV,
            conv_slots: 4,
            elem_bytes: 2,
            rank_layer_bytes: vec![16 * 8],
            ..Default::default()
        };
        let dg = SnapGroup {
            kind: RAD_KV_CONV,
            conv_slots: 4,
            elem_bytes: 2,
            conv_parts: vec![2, 2, 4],
            rank_layer_bytes: vec![8 * 8, 8 * 8],
            ..Default::default()
        };
        let mut pp = Vec::new();
        let mut dp = Vec::new();
        let mut tot = Vec::new();
        assert!(conv_align_parts(&pg, 1, &dg, 2, &mut pp, &mut dp, Some(&mut tot)));
        assert_eq!(tot, vec![4, 4, 8]);
        assert_eq!(pp, vec![vec![4, 4, 8]]);
        assert_eq!(dp, vec![vec![2, 2, 4], vec![2, 2, 4]]);
    }
}
