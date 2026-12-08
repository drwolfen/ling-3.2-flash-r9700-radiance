//! Parallel row-level KL divergence scoring in full (`logp.f16` + `top.bin`)
//! and sparse (`top.bin` + `rows.f32`) modes, matching `core/kld.cpp`.

use std::fmt;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

use rayon::prelude::*;

use crate::math::{f16_to_f32_lut, row_sums};

/// Exact head width stored beside every `logp.f16` row (`kKldTop` in `core/kld.h`).
pub const KLD_TOP: usize = 16;

/// Maximum `--kld-top` width supported in sparse mode (`kKldTopMax` in `core/kld.h`).
pub const KLD_TOP_MAX: usize = 8192;

/// One rank's shard of copied-back `f32` logits: rows of `width` covering `[vocab0, vocab0 + width)`.
#[derive(Debug, Clone, Copy)]
pub struct KldShard<'a> {
    pub rows: &'a [f32],
    pub vocab0: i64,
    pub width: usize,
}

impl<'a> KldShard<'a> {
    #[inline]
    fn row(&self, at: usize) -> &[f32] {
        let start = at * self.width;
        &self.rows[start..start + self.width]
    }
}

/// One exact head entry from `top.bin`: `{ int32 id, float lp }`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TopEntry {
    pub id: i32,
    pub lp: f32,
}

/// One scored position in a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScoreJob {
    /// Row index in the reference files/slices.
    pub row: usize,
    /// Row index in the candidate's copied-back logit block.
    pub at: usize,
    /// Corpus's ground-truth next token ID.
    pub next_tok: i32,
}

/// Per-row scoring results parallel to the submitted `jobs` slice.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScoredRows {
    pub kl: Vec<f32>,
    pub nll_q: Vec<f32>,
    pub nll_p: Vec<f32>,
    pub top1: Vec<u8>,
}

/// Single-row scoring result.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RowScore {
    pub kl: f32,
    pub nll_q: f32,
    pub nll_p: f32,
    pub top1: u8,
}

/// Reference data source for [`score_rows_parallel`].
pub enum RefSource<'a> {
    /// In-memory full-vocabulary reference (`logp.f16`, `top.bin`, `rows.f32`).
    FullSlice {
        logp_f16: &'a [u16],
        top: &'a [TopEntry],
        rows: &'a [f32],
        n_vocab: usize,
        top_k: usize,
    },
    /// In-memory sparse reference (`top.bin`, `rows.f32` with 3 columns).
    SparseSlice {
        top: &'a [TopEntry],
        rows: &'a [f32],
        n_vocab: usize,
        top_k: usize,
    },
    /// File-backed full-vocabulary reference read concurrently via `pread`.
    FullFiles {
        logp_f16: &'a File,
        top: &'a File,
        rows: &'a File,
        n_vocab: usize,
        top_k: usize,
    },
    /// File-backed sparse reference read concurrently via `pread`.
    SparseFiles {
        top: &'a File,
        rows: &'a File,
        n_vocab: usize,
        top_k: usize,
    },
}

/// Errors returned during reference validation or I/O in [`score_rows_parallel`].
#[derive(Debug)]
pub enum KldError {
    InvalidInput(&'static str),
    Io(io::Error),
}

impl fmt::Display for KldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => f.write_str(msg),
            Self::Io(err) => write!(f, "kld I/O error: {err}"),
        }
    }
}

impl std::error::Error for KldError {}

impl From<io::Error> for KldError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Returns the logit of global token `id` from whichever shard holds it, or `-inf` if absent.
#[inline]
pub fn logit_at(shards: &[KldShard<'_>], at: usize, id: i64) -> f32 {
    for s in shards {
        let w = s.width as i64;
        if id >= s.vocab0 && id < s.vocab0 + w {
            let off = at * s.width + (id - s.vocab0) as usize;
            return s.rows[off];
        }
    }
    f32::NEG_INFINITY
}

#[inline]
fn candidate_max_and_argmax(shards: &[KldShard<'_>], at: usize) -> (f32, i64) {
    let mut m = f32::NEG_INFINITY;
    let mut arg = 0i64;
    for s in shards {
        for (i, &l) in s.row(at).iter().enumerate() {
            if l > m {
                m = l;
                arg = s.vocab0 + i as i64;
            }
        }
    }
    (m, arg)
}

/// Scores one row against a full-vocabulary reference (`logp.f16` + `top.bin` + `rows[0]`).
pub fn score_row_full(
    shards: &[KldShard<'_>],
    at: usize,
    next_tok: i32,
    f16_row: &[u16],
    top: &[TopEntry],
    ref_nll_p: f32,
) -> Result<RowScore, KldError> {
    if top.is_empty() {
        return Err(KldError::InvalidInput("top entries must be non-empty"));
    }
    let lut = f16_to_f32_lut();
    let (m, arg) = candidate_max_and_argmax(shards, at);

    let mut sum = 0.0f64;
    for s in shards {
        for &l in s.row(at) {
            sum += ((l - m) as f64).exp();
        }
    }
    let lse = (m as f64) + sum.ln();

    let mut big_s = 0.0f64;
    let mut big_a = 0.0f64;
    for s in shards {
        let v0 = usize::try_from(s.vocab0)
            .map_err(|_| KldError::InvalidInput("negative shard vocab0"))?;
        let h_slice = f16_row
            .get(v0..v0 + s.width)
            .ok_or(KldError::InvalidInput("shard exceeds f16_row length"))?;
        for (&l, &h) in s.row(at).iter().zip(h_slice.iter()) {
            let lp = lut[h as usize];
            let p = (lp as f64).exp();
            if !(p > 0.0) {
                continue;
            }
            big_s += p;
            big_a += p * ((lp as f64) - ((l as f64) - lse));
        }
    }

    for t in top {
        let tid = usize::try_from(t.id)
            .ok()
            .filter(|&id| id < f16_row.len())
            .ok_or(KldError::InvalidInput("top token id out of range"))?;
        let lq = (logit_at(shards, at, t.id as i64) as f64) - lse;
        let lp16 = lut[f16_row[tid] as usize];
        let p16 = (lp16 as f64).exp();
        let px = (t.lp as f64).exp();
        if p16 > 0.0 {
            big_s -= p16;
            big_a -= p16 * ((lp16 as f64) - lq);
        }
        if px > 0.0 {
            big_s += px;
            big_a += px * ((t.lp as f64) - lq);
        }
    }

    Ok(RowScore {
        kl: (big_a / big_s - big_s.ln()) as f32,
        nll_q: (lse - (logit_at(shards, at, next_tok as i64) as f64)) as f32,
        nll_p: ref_nll_p,
        top1: u8::from(arg == top[0].id as i64),
    })
}

/// Scores one row against a sparse reference (`top.bin` + `rows[0]` + `rows[2]` tail mass).
///
/// `mark` must have length `>= n_vocab` and be all zeros on entry; it is cleared before return.
pub fn score_row_sparse(
    shards: &[KldShard<'_>],
    at: usize,
    next_tok: i32,
    top: &[TopEntry],
    ref_nll_p: f32,
    p_tail: f32,
    mark: &mut [u8],
) -> Result<RowScore, KldError> {
    if top.is_empty() {
        return Err(KldError::InvalidInput("top entries must be non-empty"));
    }
    let (m, arg) = candidate_max_and_argmax(shards, at);

    for t in top {
        let tid = usize::try_from(t.id)
            .ok()
            .filter(|&id| id < mark.len())
            .ok_or(KldError::InvalidInput("top token id out of range"))?;
        mark[tid] = 1;
    }

    let res = (|| -> Result<RowScore, KldError> {
        let mut sum = 0.0f64;
        let mut rest = 0.0f64;
        for s in shards {
            let v0 = usize::try_from(s.vocab0)
                .map_err(|_| KldError::InvalidInput("negative shard vocab0"))?;
            let m_slice = mark
                .get(v0..v0 + s.width)
                .ok_or(KldError::InvalidInput("shard exceeds mark length"))?;
            let o = row_sums(s.row(at), m, 0.0f32, Some(m_slice));
            sum += o.s;
            rest += o.rest;
        }
        let lse = (m as f64) + sum.ln();
        let mut q_tail = rest / sum;
        if q_tail < 1e-30 {
            q_tail = 0.0;
            for s in shards {
                let v0 = s.vocab0 as usize;
                let m_slice = &mark[v0..v0 + s.width];
                for (&l, &mk) in s.row(at).iter().zip(m_slice.iter()) {
                    if mk == 0 {
                        q_tail += ((l as f64) - lse).exp();
                    }
                }
            }
        }

        let mut big_s = 0.0f64;
        let mut big_a = 0.0f64;
        for t in top {
            let lp = t.lp as f64;
            let lq = (logit_at(shards, at, t.id as i64) as f64) - lse;
            let p = lp.exp();
            if !(p > 0.0) {
                continue;
            }
            big_s += p;
            big_a += p * (lp - lq);
        }
        let pt = p_tail as f64;
        if pt > 0.0 {
            big_s += pt;
            big_a += pt * (pt.ln() - q_tail.max(f64::MIN_POSITIVE).ln());
        }

        Ok(RowScore {
            kl: (big_a / big_s - big_s.ln()) as f32,
            nll_q: (lse - (logit_at(shards, at, next_tok as i64) as f64)) as f32,
            nll_p: ref_nll_p,
            top1: u8::from(arg == top[0].id as i64),
        })
    })();

    for t in top {
        if let Ok(tid) = usize::try_from(t.id) {
            if let Some(slot) = mark.get_mut(tid) {
                *slot = 0;
            }
        }
    }
    res
}

struct Scratch {
    f16_row: Vec<u16>,
    top: Vec<TopEntry>,
    mark: Vec<u8>,
}

impl Scratch {
    fn new(n_vocab: usize, top_k: usize, sparse: bool, need_buffers: bool) -> Self {
        if !need_buffers {
            return Self {
                f16_row: Vec::new(),
                top: Vec::new(),
                mark: if sparse { vec![0u8; n_vocab] } else { Vec::new() },
            };
        }
        Self {
            f16_row: if sparse { Vec::new() } else { vec![0u16; n_vocab] },
            top: vec![TopEntry::default(); top_k],
            mark: if sparse { vec![0u8; n_vocab] } else { Vec::new() },
        }
    }
}

#[inline]
fn read_top_at(file: &File, dst: &mut [TopEntry], row: usize) -> io::Result<()> {
    let byte_len = std::mem::size_of_val(dst);
    let offset = (row as u64) * (byte_len as u64);
    // SAFETY: `TopEntry` is `#[repr(C)]` containing `(i32, f32)` with no padding or invalid bit patterns.
    let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, byte_len) };
    file.read_exact_at(bytes, offset)
}

#[inline]
fn read_u16_at(file: &File, dst: &mut [u16], row: usize) -> io::Result<()> {
    let byte_len = std::mem::size_of_val(dst);
    let offset = (row as u64) * (byte_len as u64);
    // SAFETY: `u16` has no invalid bit patterns.
    let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, byte_len) };
    file.read_exact_at(bytes, offset)
}

#[inline]
fn read_f32_at(file: &File, dst: &mut [f32], row: usize) -> io::Result<()> {
    let byte_len = std::mem::size_of_val(dst);
    let offset = (row as u64) * (byte_len as u64);
    // SAFETY: `f32` has no invalid bit patterns.
    let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, byte_len) };
    file.read_exact_at(bytes, offset)
}

/// Scores all `jobs` in parallel using `rayon` across both full and sparse reference modes.
pub fn score_rows_parallel(
    jobs: &[ScoreJob],
    shards: &[KldShard<'_>],
    ref_src: &RefSource<'_>,
) -> Result<ScoredRows, KldError> {
    if jobs.is_empty() {
        return Ok(ScoredRows::default());
    }
    // Warm up the f16 LUT on the calling thread once before fanning out.
    let _ = f16_to_f32_lut();

    let (n_vocab, top_k, is_sparse, is_files) = match ref_src {
        RefSource::FullSlice {
            n_vocab, top_k, ..
        } => (*n_vocab, *top_k, false, false),
        RefSource::SparseSlice {
            n_vocab, top_k, ..
        } => (*n_vocab, *top_k, true, false),
        RefSource::FullFiles {
            n_vocab, top_k, ..
        } => (*n_vocab, *top_k, false, true),
        RefSource::SparseFiles {
            n_vocab, top_k, ..
        } => (*n_vocab, *top_k, true, true),
    };
    if n_vocab == 0 || top_k == 0 || top_k > n_vocab {
        return Err(KldError::InvalidInput("invalid n_vocab or top_k"));
    }

    let results: Result<Vec<RowScore>, KldError> = jobs
        .par_iter()
        .map_init(
            || Scratch::new(n_vocab, top_k, is_sparse, is_files),
            |w, job| match ref_src {
                RefSource::FullSlice {
                    logp_f16,
                    top,
                    rows,
                    n_vocab,
                    top_k,
                } => {
                    let f16_off = job.row * (*n_vocab);
                    let top_off = job.row * (*top_k);
                    let rows_off = job.row * 2;
                    let f16_row = logp_f16
                        .get(f16_off..f16_off + *n_vocab)
                        .ok_or(KldError::InvalidInput("logp_f16 row out of bounds"))?;
                    let top_row = top
                        .get(top_off..top_off + *top_k)
                        .ok_or(KldError::InvalidInput("top row out of bounds"))?;
                    let nll_p = *rows
                        .get(rows_off)
                        .ok_or(KldError::InvalidInput("rows.f32 row out of bounds"))?;
                    score_row_full(shards, job.at, job.next_tok, f16_row, top_row, nll_p)
                }
                RefSource::SparseSlice {
                    top,
                    rows,
                    top_k,
                    ..
                } => {
                    let top_off = job.row * (*top_k);
                    let rows_off = job.row * 3;
                    let top_row = top
                        .get(top_off..top_off + *top_k)
                        .ok_or(KldError::InvalidInput("top row out of bounds"))?;
                    let r_slice = rows
                        .get(rows_off..rows_off + 3)
                        .ok_or(KldError::InvalidInput("rows.f32 row out of bounds"))?;
                    score_row_sparse(
                        shards,
                        job.at,
                        job.next_tok,
                        top_row,
                        r_slice[0],
                        r_slice[2],
                        &mut w.mark,
                    )
                }
                RefSource::FullFiles {
                    logp_f16,
                    top,
                    rows,
                    ..
                } => {
                    read_u16_at(logp_f16, &mut w.f16_row, job.row)?;
                    read_top_at(top, &mut w.top, job.row)?;
                    let mut r_buf = [0.0f32; 2];
                    read_f32_at(rows, &mut r_buf, job.row)?;
                    score_row_full(shards, job.at, job.next_tok, &w.f16_row, &w.top, r_buf[0])
                }
                RefSource::SparseFiles { top, rows, .. } => {
                    read_top_at(top, &mut w.top, job.row)?;
                    let mut r_buf = [0.0f32; 3];
                    read_f32_at(rows, &mut r_buf, job.row)?;
                    score_row_sparse(
                        shards,
                        job.at,
                        job.next_tok,
                        &w.top,
                        r_buf[0],
                        r_buf[2],
                        &mut w.mark,
                    )
                }
            },
        )
        .collect();

    let rows = results?;
    let mut out = ScoredRows {
        kl: Vec::with_capacity(rows.len()),
        nll_q: Vec::with_capacity(rows.len()),
        nll_p: Vec::with_capacity(rows.len()),
        top1: Vec::with_capacity(rows.len()),
    };
    for r in rows {
        out.kl.push(r.kl);
        out.nll_q.push(r.nll_q);
        out.nll_p.push(r.nll_p);
        out.top1.push(r.top1);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Exact RTNE f32 -> f16 encoder matching `rad_f32_to_f16` in `abi/rad_plugin.h` for tests.
    fn f32_to_f16_test(f: f32) -> u16 {
        let u = f.to_bits();
        let s = ((u >> 16) & 0x8000) as u16;
        let a = u & 0x7fff_ffff;
        if a >= 0x7f80_0000 {
            return s | 0x7c00 | if a > 0x7f80_0000 { ((a >> 13) & 0x3ff) as u16 | 0x200 } else { 0 };
        }
        if a >= 0x4780_0000 {
            return s | 0x7c00;
        }
        if a < 0x3300_0000 {
            return s;
        }
        if a < 0x3880_0000 {
            let m = 0x0080_0000u32 | (a & 0x007f_ffff);
            let sh = 113i32 - ((a >> 23) as i32);
            let half = (m >> (sh - 1)) + ((m >> sh) & 1);
            let rem = m & ((1u32 << sh) - 1);
            let round = if rem > (1u32 << (sh - 1)) || (rem == (1u32 << (sh - 1)) && ((m >> sh) & 1) != 0) {
                1
            } else {
                0
            };
            let _ = half;
            return s | (((m >> sh) + round) as u16);
        }
        let mant = (a & 0x007f_ffff) + 0x0000_0fff + ((a >> 13) & 1);
        let exp = ((a >> 23) - 112) << 10;
        s | (((exp + (mant >> 13)) as u16) & 0x7fff)
    }

    fn log_softmax_exact(logits: &[f32]) -> Vec<f64> {
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = logits.iter().map(|&l| ((l as f64) - m).exp()).sum();
        let lse = m + sum.ln();
        logits.iter().map(|&l| (l as f64) - lse).collect()
    }

    #[test]
    fn full_kld_exact_known_distributions() {
        // 2 rows, 20-token vocabulary split across two shards ([0..12), [12..20)).
        let n_vocab = 20usize;
        let top_k = KLD_TOP;

        // Row 0: candidate identical to reference -> KL == 0.
        let ref0: Vec<f32> = (0..n_vocab).map(|i| -0.4 * (i as f32) + if i == 3 { 4.5 } else { 0.0 }).collect();
        let cand0 = ref0.clone();

        // Row 1: distinct distributions, different argmaxes, known analytic KL.
        let ref1: Vec<f32> = (0..n_vocab).map(|i| if i == 15 { 3.0 } else if i == 2 { 1.5 } else { -1.2 - 0.1 * (i as f32) }).collect();
        let cand1: Vec<f32> = (0..n_vocab).map(|i| if i == 2 { 2.8 } else if i == 15 { 1.1 } else { -0.8 - 0.15 * (i as f32) }).collect();

        let lp_ref0 = log_softmax_exact(&ref0);
        let lp_ref1 = log_softmax_exact(&ref1);
        let lp_cand0 = log_softmax_exact(&cand0);
        let lp_cand1 = log_softmax_exact(&cand1);

        let exact_kl0: f64 = lp_ref0.iter().zip(lp_cand0.iter()).map(|(&p, &q)| p.exp() * (p - q)).sum();
        let exact_kl1: f64 = lp_ref1.iter().zip(lp_cand1.iter()).map(|(&p, &q)| p.exp() * (p - q)).sum();

        let build_top = |lp: &[f64]| -> Vec<TopEntry> {
            let mut v: Vec<TopEntry> = lp
                .iter()
                .enumerate()
                .map(|(i, &x)| TopEntry { id: i as i32, lp: x as f32 })
                .collect();
            v.sort_by(|a, b| b.lp.total_cmp(&a.lp).then(a.id.cmp(&b.id)));
            v.truncate(top_k);
            v
        };

        let mut logp_f16 = Vec::with_capacity(2 * n_vocab);
        for &x in lp_ref0.iter().chain(lp_ref1.iter()) {
            logp_f16.push(f32_to_f16_test(x as f32));
        }
        let mut top = build_top(&lp_ref0);
        top.extend(build_top(&lp_ref1));

        let next0 = 3i32;
        let next1 = 15i32;
        let rows = vec![
            (-lp_ref0[next0 as usize]) as f32,
            0.0,
            (-lp_ref1[next1 as usize]) as f32,
            0.0,
        ];

        // Pack shards: block has 2 rows (row 0 = cand1, row 1 = cand0) to test job.at != job.row.
        let mut shard0_rows = Vec::new();
        shard0_rows.extend_from_slice(&cand1[..12]);
        shard0_rows.extend_from_slice(&cand0[..12]);
        let mut shard1_rows = Vec::new();
        shard1_rows.extend_from_slice(&cand1[12..]);
        shard1_rows.extend_from_slice(&cand0[12..]);

        let shards = [
            KldShard { rows: &shard0_rows, vocab0: 0, width: 12 },
            KldShard { rows: &shard1_rows, vocab0: 12, width: 8 },
        ];
        let jobs = [
            ScoreJob { row: 0, at: 1, next_tok: next0 },
            ScoreJob { row: 1, at: 0, next_tok: next1 },
        ];
        let ref_src = RefSource::FullSlice {
            logp_f16: &logp_f16,
            top: &top,
            rows: &rows,
            n_vocab,
            top_k,
        };

        let scored = score_rows_parallel(&jobs, &shards, &ref_src).unwrap();
        assert!((scored.kl[0] as f64 - exact_kl0).abs() < 1e-5, "kl0={} exact={exact_kl0}", scored.kl[0]);
        assert!((scored.kl[1] as f64 - exact_kl1).abs() < 1e-4, "kl1={} exact={exact_kl1}", scored.kl[1]);
        assert_eq!(scored.top1, vec![1, 0]);
        assert!((scored.nll_q[0] as f64 - (-lp_cand0[next0 as usize])).abs() < 1e-5);
        assert!((scored.nll_q[1] as f64 - (-lp_cand1[next1 as usize])).abs() < 1e-5);
        assert!((scored.nll_p[0] - rows[0]).abs() < 1e-7);
        assert!((scored.nll_p[1] - rows[2]).abs() < 1e-7);

        // Verify FullFiles produces the exact same values via pread.
        let tmp_dir = std::env::temp_dir().join(format!("rad_kld_full_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let p_logp = tmp_dir.join("logp.f16");
        let p_top = tmp_dir.join("top.bin");
        let p_rows = tmp_dir.join("rows.f32");
        {
            let mut f = File::create(&p_logp).unwrap();
            let bytes = unsafe {
                std::slice::from_raw_parts(logp_f16.as_ptr() as *const u8, logp_f16.len() * 2)
            };
            f.write_all(bytes).unwrap();
        }
        {
            let mut f = File::create(&p_top).unwrap();
            let bytes = unsafe {
                std::slice::from_raw_parts(top.as_ptr() as *const u8, top.len() * std::mem::size_of::<TopEntry>())
            };
            f.write_all(bytes).unwrap();
        }
        {
            let mut f = File::create(&p_rows).unwrap();
            let bytes = unsafe {
                std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4)
            };
            f.write_all(bytes).unwrap();
        }
        let f_logp = File::open(&p_logp).unwrap();
        let f_top = File::open(&p_top).unwrap();
        let f_rows = File::open(&p_rows).unwrap();
        let file_src = RefSource::FullFiles {
            logp_f16: &f_logp,
            top: &f_top,
            rows: &f_rows,
            n_vocab,
            top_k,
        };
        let scored_files = score_rows_parallel(&jobs, &shards, &file_src).unwrap();
        assert_eq!(scored_files, scored);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn sparse_kld_exact_known_distributions() {
        // 40-token vocabulary, sparse top_k = 8, plus deep-tail test row.
        let n_vocab = 40usize;
        let top_k = 8usize;

        let ref0: Vec<f32> = (0..n_vocab).map(|i| if i == 5 { 3.5 } else if i < 12 { 1.0 - 0.1 * (i as f32) } else { -1.5 - 0.05 * (i as f32) }).collect();
        let cand0: Vec<f32> = (0..n_vocab).map(|i| if i == 5 { 2.9 } else if i == 25 { 2.2 } else { -0.9 - 0.08 * (i as f32) }).collect();

        // Row 1: extreme peaked candidate where tail mass < 1e-30 triggers exact f64 fallback.
        let ref1: Vec<f32> = (0..n_vocab).map(|i| if i == 1 { 5.0 } else { -2.0 }).collect();
        let cand1: Vec<f32> = (0..n_vocab).map(|i| if i == 1 { 100.0 } else { 0.0 }).collect();

        let make_sparse_ref = |logits: &[f32], next_tok: usize| -> (Vec<TopEntry>, [f32; 3]) {
            let lp = log_softmax_exact(logits);
            let mut all: Vec<TopEntry> = lp
                .iter()
                .enumerate()
                .map(|(i, &x)| TopEntry { id: i as i32, lp: x as f32 })
                .collect();
            all.sort_by(|a, b| b.lp.total_cmp(&a.lp).then(a.id.cmp(&b.id)));
            let head = all[..top_k].to_vec();
            let p_tail: f64 = all[top_k..].iter().map(|e| lp[e.id as usize].exp()).sum();
            let rows = [(-lp[next_tok]) as f32, 0.0f32, p_tail as f32];
            (head, rows)
        };

        let expected_coarsened_kl = |ref_logits: &[f32], cand_logits: &[f32], head: &[TopEntry]| -> f64 {
            let lp_p = log_softmax_exact(ref_logits);
            let lp_q = log_softmax_exact(cand_logits);
            let mut in_head = vec![false; n_vocab];
            for e in head {
                in_head[e.id as usize] = true;
            }
            let p_tail: f64 = (0..n_vocab).filter(|&i| !in_head[i]).map(|i| lp_p[i].exp()).sum();
            let q_tail: f64 = (0..n_vocab).filter(|&i| !in_head[i]).map(|i| lp_q[i].exp()).sum();
            let mut kl = 0.0f64;
            for e in head {
                let i = e.id as usize;
                let p = lp_p[i].exp();
                kl += p * (lp_p[i] - lp_q[i]);
            }
            if p_tail > 0.0 {
                kl += p_tail * (p_tail.ln() - q_tail.max(f64::MIN_POSITIVE).ln());
            }
            kl
        };

        let (head0, rows0) = make_sparse_ref(&ref0, 5);
        let (head1, rows1) = make_sparse_ref(&ref1, 1);
        let exact_kl0 = expected_coarsened_kl(&ref0, &cand0, &head0);
        let exact_kl1 = expected_coarsened_kl(&ref1, &cand1, &head1);

        let mut top = head0.clone();
        top.extend(head1.clone());
        let mut rows = Vec::new();
        rows.extend_from_slice(&rows0);
        rows.extend_from_slice(&rows1);

        let mut cand_block = Vec::new();
        cand_block.extend_from_slice(&cand0);
        cand_block.extend_from_slice(&cand1);

        let shards = [KldShard { rows: &cand_block, vocab0: 0, width: n_vocab }];
        let jobs = [
            ScoreJob { row: 0, at: 0, next_tok: 5 },
            ScoreJob { row: 1, at: 1, next_tok: 1 },
        ];
        let ref_src = RefSource::SparseSlice {
            top: &top,
            rows: &rows,
            n_vocab,
            top_k,
        };

        let scored = score_rows_parallel(&jobs, &shards, &ref_src).unwrap();
        assert!((scored.kl[0] as f64 - exact_kl0).abs() < 1e-5, "kl0={} exact={exact_kl0}", scored.kl[0]);
        assert!((scored.kl[1] as f64 - exact_kl1).abs() < 1e-4, "kl1={} exact={exact_kl1}", scored.kl[1]);
        assert_eq!(scored.top1, vec![1, 1]);
    }
}
