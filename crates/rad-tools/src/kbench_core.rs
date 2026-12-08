//! `rad-kbench` pure rules: comparison, tolerances, digests, keys, memory budgets,
//! timing stats, GPU metrics, XXH64 hashing, reference cache, ratchet, and skeleton containers
//! (`tools/kbench_core.{h,cpp}`).

use std::collections::BTreeSet;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use rad_core::{humanb, RAD_E_FORMAT, RAD_E_IO, RAD_OK};
use rad_format::{
    rad_dtype_bits, rad_dtype_bytes, RadEncoding, RadFileEntry, RadFileHeader, RadFileKV,
    RadFilePlane, RadFileProfile, RAD_MAGIC, RAD_P_INT, RAD_P_STR,
};

use crate::abi::{
    bytes_to_str, cstr_to_str, emit_bytes, for_blocks, load_f32_at, opt_cstr_to_str, split_ws,
    splitmix64, write_err, BytesCb, RadConstraint, RadParam, RAD_C_DIV, RAD_C_EQ, RAD_C_GE,
    RAD_C_IN, RAD_C_LE, RAD_DEVICE_FACT_PREFIX, RAD_OPD_IN, RAD_OPD_WEIGHT, RAD_OPD_WTAB,
};
use crate::kfixture::{
    reduce, sample_positions, sketch, view_to_operand, weight_seed, KfOperand,
    RadRustKfOperandView, KF_SAMPLES, KF_SKETCH,
};
use crate::opshapes::narrow;

const K_TIE_NORM_TOL: f64 = 1e-3;
const K_ROUTE_SKEW: f64 = 0.5;
const K_CACHE_MAGIC: [u8; 4] = *b"RKC1";
const K_CACHE_VERSION: u32 = 1;

// ---- Elementwise comparison ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RadRustKbErr {
    pub max_abs: f64,
    pub max_rel: f64,
    pub rel_l2: f64,
    pub n_nonfinite_mismatch: i64,
    pub n: i64,
}

pub fn compare(got: &[f32], ref_: &[f32]) -> RadRustKbErr {
    let n = got.len().min(ref_.len());
    let mut e = RadRustKbErr {
        n: n as i64,
        ..RadRustKbErr::default()
    };
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..n {
        let fg = got[i].is_finite();
        let fr = ref_[i].is_finite();
        if fg != fr {
            e.n_nonfinite_mismatch += 1;
            continue;
        }
        if !fg {
            continue;
        }
        let g = got[i] as f64;
        let r = ref_[i] as f64;
        let d = g - r;
        e.max_abs = e.max_abs.max(d.abs());
        let scale = r.abs();
        if scale > 1e-30 {
            e.max_rel = e.max_rel.max(d.abs() / scale);
        }
        num += d * d;
        den += r * r;
    }
    e.rel_l2 = if den > 0.0 {
        (num / den).sqrt()
    } else if num > 0.0 {
        1.0
    } else {
        0.0
    };
    e
}

#[inline]
pub fn takes_worst(rel: f64, bad: bool, worst_rel: f64, worst_bad: bool) -> bool {
    if worst_rel.is_nan() {
        return false;
    }
    (bad && !worst_bad) || (bad == worst_bad && !(rel <= worst_rel))
}

#[inline]
pub fn worst_of(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a > b { a } else { b }
}

// ---- Tolerances ----

#[repr(C)]
pub struct RadRustTolRow {
    pub op: *const c_char,
    pub dtype: *const c_char,
    pub rel_l2: f64,
}

// SAFETY: Static C-string pointers point to `'static` byte literals.
unsafe impl Sync for RadRustTolRow {}

static TOL_ROWS: &[RadRustTolRow] = &[
    RadRustTolRow { op: b"gemm_nt_q_gated\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 3e-2 },
    RadRustTolRow { op: b"gemm_nt_q\0".as_ptr() as *const c_char, dtype: b"m2xfp4\0".as_ptr() as *const c_char, rel_l2: 4e-2 },
    RadRustTolRow { op: b"gemm_nt\0".as_ptr() as *const c_char, dtype: b"bf16\0".as_ptr() as *const c_char, rel_l2: 8e-3 },
    RadRustTolRow { op: b"gemm_nt\0".as_ptr() as *const c_char, dtype: b"f16\0".as_ptr() as *const c_char, rel_l2: 4e-3 },
    RadRustTolRow { op: b"gemm_nt\0".as_ptr() as *const c_char, dtype: b"f32\0".as_ptr() as *const c_char, rel_l2: 2e-5 },
    RadRustTolRow { op: b"gemm_nt\0".as_ptr() as *const c_char, dtype: b"fp8a8\0".as_ptr() as *const c_char, rel_l2: 5e-3 },
    RadRustTolRow { op: b"gemm_nt\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 3e-2 },
    RadRustTolRow { op: b"logits_gemm\0".as_ptr() as *const c_char, dtype: b"bf16\0".as_ptr() as *const c_char, rel_l2: 8e-3 },
    RadRustTolRow { op: b"logits_gemm\0".as_ptr() as *const c_char, dtype: b"f32\0".as_ptr() as *const c_char, rel_l2: 2e-5 },
    RadRustTolRow { op: b"logit_rerank\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 8e-3 },
    RadRustTolRow { op: b"moe_gemm\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 3e-2 },
    RadRustTolRow { op: b"lora_shrink\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 2e-5 },
    RadRustTolRow { op: b"attn_\0".as_ptr() as *const c_char, dtype: b"bf16\0".as_ptr() as *const c_char, rel_l2: 2e-2 },
    RadRustTolRow { op: b"attn_\0".as_ptr() as *const c_char, dtype: b"f32\0".as_ptr() as *const c_char, rel_l2: 1e-4 },
    RadRustTolRow { op: b"attn_\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 3e-2 },
    RadRustTolRow { op: b"rmsnorm\0".as_ptr() as *const c_char, dtype: b"bf16\0".as_ptr() as *const c_char, rel_l2: 4e-3 },
    RadRustTolRow { op: b"rmsnorm\0".as_ptr() as *const c_char, dtype: b"f32\0".as_ptr() as *const c_char, rel_l2: 1e-6 },
    RadRustTolRow { op: b"layernorm\0".as_ptr() as *const c_char, dtype: b"f32\0".as_ptr() as *const c_char, rel_l2: 1e-6 },
    RadRustTolRow { op: b"softmax\0".as_ptr() as *const c_char, dtype: b"f32\0".as_ptr() as *const c_char, rel_l2: 1e-6 },
    RadRustTolRow { op: b"quant_act\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 1e-6 },
    RadRustTolRow { op: b"dequant\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 1e-6 },
    RadRustTolRow { op: b"cast\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 1e-6 },
    RadRustTolRow { op: b"gather_rows\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 0.0 },
    RadRustTolRow { op: b"scatter_rows\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 0.0 },
    RadRustTolRow { op: b"embed_lookup\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 0.0 },
    RadRustTolRow { op: b"kv_store\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 0.0 },
    RadRustTolRow { op: b"row_topk\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 0.0 },
    RadRustTolRow { op: b"pair_argmax\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 0.0 },
    RadRustTolRow { op: b"all_gather\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 0.0 },
    RadRustTolRow { op: b"rope_table\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 1e-5 },
    RadRustTolRow { op: b"rope\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 2e-3 },
    RadRustTolRow { op: b"gdn_chunk_scan\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 2e-2 },
    RadRustTolRow { op: b"gdn_kkt_solve\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 2e-3 },
    RadRustTolRow { op: b"gdn_conv_update\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 2e-3 },
    RadRustTolRow { op: b"gdn_gated_rmsnorm\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 2e-3 },
    RadRustTolRow { op: b"gdn_\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 2e-2 },
    RadRustTolRow { op: b"sample_logprobs\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 1e-5 },
    RadRustTolRow { op: b"sample_\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 1e-6 },
    RadRustTolRow { op: b"all_reduce\0".as_ptr() as *const c_char, dtype: b"f32\0".as_ptr() as *const c_char, rel_l2: 1e-6 },
    RadRustTolRow { op: b"all_reduce\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 4e-3 },
    RadRustTolRow { op: b"*\0".as_ptr() as *const c_char, dtype: b"f32\0".as_ptr() as *const c_char, rel_l2: 1e-5 },
    RadRustTolRow { op: b"*\0".as_ptr() as *const c_char, dtype: b"bf16\0".as_ptr() as *const c_char, rel_l2: 6e-3 },
    RadRustTolRow { op: b"*\0".as_ptr() as *const c_char, dtype: b"f16\0".as_ptr() as *const c_char, rel_l2: 3e-3 },
    RadRustTolRow { op: b"*\0".as_ptr() as *const c_char, dtype: b"*\0".as_ptr() as *const c_char, rel_l2: 2e-2 },
];

static OPD_TOL_OVERRIDES: &[(&str, &str, f64)] = &[
    ("hc_read", "q", 3e-2),
    ("hc_read", "rq", 3e-2),
];

#[repr(C)]
pub struct RadRustTolPick {
    pub rel_l2: f64,
    pub row: *const RadRustTolRow,
    pub catch_all: bool,
}

pub fn tolerance_for(op: &str, params: &[RadParam], operand: Option<&str>) -> RadRustTolPick {
    if let Some(opd) = operand {
        for &(o, nm, tol) in OPD_TOL_OVERRIDES {
            if op == o && opd == nm {
                return RadRustTolPick {
                    rel_l2: tol,
                    row: std::ptr::null(),
                    catch_all: false,
                };
            }
        }
    }
    let dt = ["dtype", "q_dtype", "kv_dtype"]
        .iter()
        .find_map(|k| crate::abi::params_get_s(params, k))
        .unwrap_or("*");
    for row in TOL_ROWS {
        let row_op = cstr_to_str(row.op);
        let row_dt = cstr_to_str(row.dtype);
        let op_match = row_op == "*" || op.starts_with(row_op);
        let dt_match = row_dt == "*" || row_dt == dt;
        if op_match && dt_match {
            return RadRustTolPick {
                rel_l2: row.rel_l2,
                row: row as *const RadRustTolRow,
                catch_all: row_op == "*" && row_dt == "*",
            };
        }
    }
    RadRustTolPick {
        rel_l2: 2e-2,
        row: std::ptr::null(),
        catch_all: true,
    }
}

// ---- Index outputs ----

#[inline]
pub fn is_index_dtype(dt: u32) -> bool {
    matches!(
        dt,
        rad_format::RAD_I16
            | rad_format::RAD_I32
            | rad_format::RAD_I64
            | rad_format::RAD_U32
            | rad_format::RAD_U16
            | rad_format::RAD_BOOL
    )
}

#[repr(C)]
pub struct RadRustTieRule {
    pub op: *const c_char,
    pub output: *const c_char,
    pub input: *const c_char,
    pub lane_stride: i32,
}

// SAFETY: Static C-string pointers point to `'static` byte literals.
unsafe impl Sync for RadRustTieRule {}

static TIE_RULES: &[RadRustTieRule] = &[
    RadRustTieRule { op: b"sample_argmax\0".as_ptr() as *const c_char, output: b"token\0".as_ptr() as *const c_char, input: b"logits\0".as_ptr() as *const c_char, lane_stride: 1 },
    RadRustTieRule { op: b"router_topk\0".as_ptr() as *const c_char, output: b"expert_ids\0".as_ptr() as *const c_char, input: b"logits\0".as_ptr() as *const c_char, lane_stride: 1 },
    RadRustTieRule { op: b"sample_topk\0".as_ptr() as *const c_char, output: b"cand_idx\0".as_ptr() as *const c_char, input: b"logits\0".as_ptr() as *const c_char, lane_stride: 1 },
    RadRustTieRule { op: b"sample_topk\0".as_ptr() as *const c_char, output: b"pairs\0".as_ptr() as *const c_char, input: b"logits\0".as_ptr() as *const c_char, lane_stride: 2 },
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustTieView {
    pub input: *const c_void,
    pub in_dtype: u32,
    pub in_rows: i64,
    pub in_width: i64,
    pub out_width: i64,
    pub lane_stride: i32,
    pub id_base: i64,
}

pub fn tie_rule(op: &str, output: &str) -> Option<&'static RadRustTieRule> {
    TIE_RULES
        .iter()
        .find(|t| cstr_to_str(t.op) == op && cstr_to_str(t.output) == output)
}

pub fn index_matches(tie: Option<&RadRustTieView>, pos: i64, got: i64, want: i64) -> bool {
    if got == want {
        return true;
    }
    let Some(t) = tie else {
        return false;
    };
    if t.input.is_null() || t.in_width <= 0 || t.out_width <= 0 {
        return false;
    }
    let ls = if t.lane_stride > 0 { t.lane_stride as i64 } else { 1 };
    if pos % ls != 0 {
        return false;
    }
    let row = pos / t.out_width;
    if row < 0 || row >= t.in_rows {
        return false;
    }
    let g = got - t.id_base;
    let w = want - t.id_base;
    if g < 0 || w < 0 || g >= t.in_width || w >= t.in_width {
        return false;
    }
    let vg = load_f32_at(t.input, t.in_dtype, row * t.in_width + g);
    let vw = load_f32_at(t.input, t.in_dtype, row * t.in_width + w);
    vg == vw
}

// ---- Verdicts ----

#[derive(Debug, Clone, Default)]
pub struct Digest {
    pub n: i64,
    pub sumsq: f64,
    pub nonfinite: i64,
    pub sample: Vec<f32>,
    pub sketch: Vec<f64>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustDigestView {
    pub n: i64,
    pub sumsq: f64,
    pub nonfinite: i64,
    pub sample: *const f32,
    pub n_sample: usize,
    pub sketch: *const f64,
    pub n_sketch: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RadRustOpdVerdict {
    pub rel: f64,
    pub sample_rel: f64,
    pub norm_rel: f64,
    pub sketch_rel: f64,
    pub max_abs: f64,
    pub max_rel: f64,
    pub nonfinite_gap: i64,
    pub index: bool,
    pub index_mismatch: i64,
    pub ties: i64,
    pub vacuous: bool,
    pub bad: bool,
}

fn sketch_rel(mine: &[f64], ref_: &[f64], ref_sumsq: f64) -> f64 {
    if mine.len() != KF_SKETCH || ref_.len() != KF_SKETCH {
        return -1.0;
    }
    let mut dn = 0.0f64;
    for j in 0..KF_SKETCH {
        let d = mine[j] - ref_[j];
        dn += d * d;
    }
    if !(ref_sumsq > 0.0) {
        if dn > 0.0 { 1.0 } else { 0.0 }
    } else {
        (dn / (KF_SKETCH as f64)).sqrt() / ref_sumsq.sqrt()
    }
}

pub fn judge_operand(
    rec: &KfOperand,
    mine: &Digest,
    pos_seed: u64,
    tol: f64,
    exact: bool,
    tie: Option<&RadRustTieView>,
) -> RadRustOpdVerdict {
    let mut v = RadRustOpdVerdict {
        sketch_rel: -1.0,
        index: is_index_dtype(rec.dtype),
        ..RadRustOpdVerdict::default()
    };
    let pos = if v.index {
        sample_positions(pos_seed, rec.ref_n)
    } else {
        Vec::new()
    };

    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let ns = mine.sample.len().min(rec.sample.len());
    for i in 0..ns {
        let a = mine.sample[i];
        let b = rec.sample[i];
        let fa = a.is_finite();
        let fb = b.is_finite();
        if fa != fb {
            v.nonfinite_gap += 1;
            continue;
        }
        if !fa {
            if a.is_nan() != b.is_nan() || (!a.is_nan() && a != b) {
                v.nonfinite_gap += 1;
            }
            continue;
        }
        let da = a as f64;
        let db = b as f64;
        let diff = da - db;
        v.max_abs = v.max_abs.max(diff.abs());
        let sc = db.abs();
        if sc > 1e-30 {
            v.max_rel = v.max_rel.max(diff.abs() / sc);
        }
        num += diff * diff;
        den += db * db;
        if v.index && diff != 0.0 {
            let p = if i < pos.len() { pos[i] } else { i as i64 };
            if index_matches(tie, p, a as i64, b as i64) {
                v.ties += 1;
            } else {
                v.index_mismatch += 1;
            }
        }
    }
    if mine.sample.len() != rec.sample.len() {
        v.nonfinite_gap += 1;
    }
    v.sample_rel = if den > 0.0 {
        (num / den).sqrt()
    } else if num > 0.0 {
        1.0
    } else {
        0.0
    };
    v.norm_rel = if rec.ref_sumsq > 0.0 {
        (mine.sumsq.sqrt() - rec.ref_sumsq.sqrt()).abs() / rec.ref_sumsq.sqrt()
    } else if mine.sumsq > 0.0 {
        1.0
    } else {
        0.0
    };
    v.nonfinite_gap += (mine.nonfinite - rec.ref_nonfinite).abs();
    let ties_allowed = v.index && tie.is_some();
    if !ties_allowed {
        v.sketch_rel = sketch_rel(&mine.sketch, &rec.sketch, rec.ref_sumsq);
    }
    v.rel = v.sample_rel.max(v.norm_rel.max(v.sketch_rel));
    if v.sample_rel.is_nan() || v.norm_rel.is_nan() || v.sketch_rel.is_nan() {
        v.rel = f64::NAN;
    }
    v.vacuous = rec.ref_sumsq == 0.0
        && rec.ref_nonfinite == 0
        && mine.sumsq == 0.0
        && mine.nonfinite == 0;

    if v.index {
        let mut ok = v.index_mismatch == 0 && v.nonfinite_gap == 0;
        if ties_allowed {
            ok = ok && v.norm_rel <= K_TIE_NORM_TOL;
        } else {
            ok = ok && mine.sumsq == rec.ref_sumsq && !(v.sketch_rel > 0.0);
        }
        v.bad = !ok;
        return v;
    }
    let t = if exact { 0.0 } else { tol };
    v.bad = !(v.rel >= 0.0 && v.rel <= t) || v.nonfinite_gap != 0;
    v
}

// ---- Keys ----

pub fn cap_key(
    op: &str,
    kernel: &str,
    lib: &str,
    dom: i32,
    g_str: &str,
    opd: &[KfOperand],
) -> String {
    let mut k = format!("{op}\x1f{kernel}\x1f{lib}\x1f{dom}\x1f{g_str}");
    for d in opd {
        k.push('\x1f');
        if d.absent {
            k.push('-');
            continue;
        }
        k.push_str(&format!("{}:", d.dtype));
        for &x in &d.shape {
            k.push_str(&format!("{x},"));
        }
    }
    k
}

pub fn host_weight_key(d: &KfOperand, k: usize) -> u64 {
    let wk = weight_seed(d, k);
    let mut ck = wk;
    if d.has_enc {
        // SAFETY: `RadEncoding` is `#[repr(C)]` POD.
        let enc_bytes = unsafe {
            std::slice::from_raw_parts(
                (&d.enc as *const RadEncoding) as *const u8,
                std::mem::size_of::<RadEncoding>(),
            )
        };
        for &b in enc_bytes {
            ck = (ck ^ (b as u64)).wrapping_mul(0x100_0000_01B3);
        }
        for &s in &d.sel {
            ck = (ck ^ (s as u32 as u64)).wrapping_mul(0x100_0000_01B3);
        }
        let mut mix = ck ^ 0x5BD1_E995;
        ck = splitmix64(&mut mix);
    }
    ck
}

pub fn device_weight_key(lib: &str, kernel: &str, d: &KfOperand, k: usize, bytes: usize) -> String {
    format!("{lib}\x1f{kernel}\x1f{}\x1f{bytes}", host_weight_key(d, k))
}

// ---- Memory ----

pub fn case_bytes(opd: &[KfOperand]) -> i64 {
    let mut want: i64 = 0;
    for d in opd {
        if d.absent {
            continue;
        }
        let mut n: i64 = 1;
        for &x in &d.shape {
            if x <= 0 || n > i64::MAX / x {
                return -1;
            }
            n *= x;
        }
        let bits = rad_dtype_bits(d.dtype) as i64;
        if bits <= 0 || n > i64::MAX / 3 / bits {
            return -1;
        }
        let b = rad_dtype_bytes(d.dtype, n);
        if want > i64::MAX - 3 * b {
            return -1;
        }
        want += 3 * b;
    }
    want
}

pub fn default_case_budget(meminfo: &str) -> (i64, i64) {
    let mut kb: i64 = -1;
    if let Some(at) = meminfo.find("MemAvailable:") {
        let rest = meminfo[at + "MemAvailable:".len()..].trim_start();
        let digits: String = rest
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '-' || *c == '+')
            .collect();
        if let Ok(v) = digits.parse::<i64>() {
            if v >= 0 {
                kb = v;
            }
        }
    }
    let avail = if kb >= 0 { kb * 1024 } else { 0 };
    let mut want = if avail > 0 { avail / 2 } else { 8i64 << 30 };
    want = want.min(8i64 << 30).max(512i64 << 20);
    (want, avail)
}

// ---- Red zones ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RadRustOverrun {
    pub before: i64,
    pub after: i64,
}

pub fn scan_margins(lo: &[u8], hi: &[u8], red_bytes: i64, fill: u8) -> RadRustOverrun {
    let mut o = RadRustOverrun::default();
    for i in 0..red_bytes {
        let iu = i as usize;
        if lo[iu] != fill {
            o.before = o.before.max(red_bytes - i);
        }
        if hi[iu] != fill {
            o.after = o.after.max(i + 1);
        }
    }
    o
}

// ---- Exit code & Phase line ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RadRustKbStats {
    pub checked: i32,
    pub passed: i32,
    pub failed: i32,
    pub skipped: i32,
    pub capped: i32,
    pub diverged: i32,
    pub overrun: i32,
    pub guarded: i32,
    pub timed: i32,
    pub fuse_failed: i32,
    pub input_written: i32,
    pub vacuous: i32,
    pub stale: i32,
    pub unserved: i32,
    pub cached: i32,
    pub worst: f64,
}

#[inline]
pub fn exit_code(st: &RadRustKbStats, strict: bool) -> i32 {
    if st.failed != 0 || st.overrun != 0 || st.fuse_failed != 0 || st.input_written != 0 {
        return 1;
    }
    if strict && st.stale != 0 {
        return 1;
    }
    0
}

pub fn phase_line(phases: &[f64], launch_libs: &[(&str, f64)], wall_s: f64) -> String {
    const NAMES: [&str; 11] = [
        "load", "draw", "hash", "layout", "upload", "launch", "readback", "compare", "cache",
        "timing", "report",
    ];
    const PH_LAUNCH: usize = 5;
    let mut s = String::from("time:");
    let mut first = true;
    for (p, &name) in NAMES.iter().enumerate() {
        let sec = phases.get(p).copied().unwrap_or(0.0);
        if sec < 0.0005 && p != PH_LAUNCH {
            continue;
        }
        s.push_str(&format!("{} {name} {sec:.2} s", if first { "" } else { "," }));
        first = false;
        if p == PH_LAUNCH && !launch_libs.is_empty() {
            s.push_str(" (");
            for (idx, &(lib, t)) in launch_libs.iter().enumerate() {
                s.push_str(&format!("{}{lib} {t:.2} s", if idx == 0 { "" } else { ", " }));
            }
            s.push(')');
        }
    }
    s.push_str(&format!("; {wall_s:.2} s wall"));
    s
}

// ---- Timing ----

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustTimeStats {
    pub n: i32,
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub p90: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    pub ci_pct: f64,
}

impl Default for RadRustTimeStats {
    fn default() -> Self {
        Self {
            n: 0,
            median: -1.0,
            min: -1.0,
            max: -1.0,
            p90: -1.0,
            ci_lo: -1.0,
            ci_hi: -1.0,
            ci_pct: -1.0,
        }
    }
}

pub fn time_stats(mut v: Vec<f64>) -> RadRustTimeStats {
    v.retain(|x| x.is_finite());
    let n = v.len() as i64;
    let mut s = RadRustTimeStats {
        n: n as i32,
        ..RadRustTimeStats::default()
    };
    if n == 0 {
        return s;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    s.min = v[0];
    s.max = v[v.len() - 1];
    s.median = if n % 2 != 0 {
        v[(n / 2) as usize]
    } else {
        0.5 * (v[(n / 2 - 1) as usize] + v[(n / 2) as usize])
    };
    s.p90 = v[((9 * n + 9) / 10 - 1) as usize];
    if n < 2 {
        return s;
    }
    let h = 0.98 * (n as f64).sqrt();
    let lo = 1i64.max(((n as f64) / 2.0 - h).floor() as i64);
    let hi = n.min(((n as f64) / 2.0 + 1.0 + h).ceil() as i64);
    s.ci_lo = v[(lo - 1) as usize];
    s.ci_hi = v[(hi - 1) as usize];
    if s.median > 0.0 {
        s.ci_pct = 100.0 * (s.ci_hi - s.ci_lo) / 2.0 / s.median;
    }
    s
}

pub fn timing_done(v: &[f64], min_n: i32, max_n: i32, ci_pct: f64) -> bool {
    let n = v.len() as i32;
    if n >= max_n {
        return true;
    }
    if n < min_n {
        return false;
    }
    let s = time_stats(v.to_vec());
    s.ci_pct >= 0.0 && s.ci_pct <= ci_pct
}

#[inline]
pub fn batch_target_us(floor_us: f64) -> f64 {
    1000.0f64.max(50.0 * floor_us.max(0.0))
}

pub fn timing_caveat(median_us: f64, floor_us: f64, restore_pct: f64) -> String {
    if median_us > 0.0 && floor_us > 0.0 && median_us < 0.95 * floor_us {
        return format!("under the launch floor ({floor_us:.2} us): an order of magnitude");
    }
    if restore_pct >= 75.0 {
        return format!("restore-dominated ({restore_pct:.0}% of the batch): an order of magnitude");
    }
    String::new()
}

pub fn batch_launches(est_us: f64, target_us: f64, room: i64, fixed: i64) -> i64 {
    const K_MAX_BATCH: i64 = 4096;
    let mut n: i64 = 1;
    if fixed > 0 {
        n = fixed;
    } else if est_us > 0.0 && target_us > 0.0 {
        n = (target_us / est_us).ceil() as i64;
    }
    n = n.max(1).min(K_MAX_BATCH);
    if room >= 1 {
        n = n.min(room);
    }
    n
}

#[inline]
pub fn rotation_stride(bytes: i64) -> i64 {
    if bytes <= 0 { 0 } else { (bytes + 255) & !255 }
}

#[inline]
pub fn rotation_copies(per_launch: i64, footprint: i64) -> i64 {
    if footprint <= 0 || per_launch <= 0 || per_launch >= footprint {
        1
    } else {
        (footprint + per_launch - 1) / per_launch + 1
    }
}

#[inline]
pub fn default_footprint(cache_bytes: i64) -> i64 {
    (256i64 << 20).max(2 * cache_bytes.max(0))
}

#[inline]
pub fn rotated(role: i32, bytes: i64, big_input: i64) -> bool {
    if role == RAD_OPD_WEIGHT || role == RAD_OPD_WTAB {
        return true;
    }
    role == RAD_OPD_IN && big_input > 0 && bytes >= big_input
}

#[inline]
fn unit(s: &mut u64) -> f64 {
    ((splitmix64(s) >> 11) as f64) * f64::from_bits(0x3CA0_0000_0000_0000) // 2^-53
}

fn seeded_order(n: i64, seed: u64) -> Vec<i64> {
    let len = n.max(0) as usize;
    let mut o: Vec<i64> = (0..len as i64).collect();
    let mut s = seed;
    for i in (1..len).rev() {
        let j = (splitmix64(&mut s) % ((i + 1) as u64)) as usize;
        o.swap(i, j);
    }
    o
}

fn route_weights(n: i64, seed: u64) -> Vec<f64> {
    let order = seeded_order(n, seed);
    let mut w = vec![0.0f64; n as usize];
    for r in 0..n as usize {
        w[order[r] as usize] = ((r + 1) as f64).powf(-K_ROUTE_SKEW);
    }
    w
}

pub fn table_permutation(n: i64, mut seed: u64, l: i64) -> Vec<i64> {
    let s = splitmix64(&mut seed) ^ 0xD6E8_FEB8_6659_FD93u64.wrapping_mul((l + 1) as u64);
    seeded_order(n, s)
}

#[inline]
pub fn table_count(mut copies: i64) -> i64 {
    const K_TABLES: i64 = 64;
    if copies < 1 {
        copies = 1;
    }
    copies * ((K_TABLES + copies - 1) / copies)
}

pub fn table_pointers(bases: &[u64], n: i64, entry: i64, seed: u64, l: i64, out: &mut Vec<u64>) {
    if bases.is_empty() || n <= 0 {
        return;
    }
    let perm = table_permutation(n, seed, l);
    let base = bases[(l as usize) % bases.len()];
    for &p in &perm {
        out.push(base.wrapping_add((p * entry) as u64));
    }
}

pub fn skewed_counts(buckets: i64, total: i64, mut cap: i64, seed: u64) -> Vec<i64> {
    let mut c = vec![0i64; buckets.max(0) as usize];
    if buckets <= 0 || total <= 0 {
        return c;
    }
    if cap <= 0 || cap > total || cap * buckets < total {
        cap = total;
    }
    let order = seeded_order(buckets, seed);
    let mut sum = 0.0f64;
    for r in 0..buckets {
        sum += ((r + 1) as f64).powf(-K_ROUTE_SKEW);
    }
    let mut by_rank = vec![0i64; buckets as usize];
    let mut frac = Vec::with_capacity(buckets as usize);
    let mut placed = 0i64;
    for r in 0..buckets {
        let x = (total as f64) * ((r + 1) as f64).powf(-K_ROUTE_SKEW) / sum;
        let fl = x.floor();
        by_rank[r as usize] = fl as i64;
        placed += by_rank[r as usize];
        frac.push((x - fl, r));
    }
    frac.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut idx = 0usize;
    while placed < total && idx < frac.len() {
        by_rank[frac[idx].1 as usize] += 1;
        placed += 1;
        idx += 1;
    }
    let mut excess = 0i64;
    for x in &mut by_rank {
        if *x > cap {
            excess += *x - cap;
            *x = cap;
        }
    }
    for x in &mut by_rank {
        if excess <= 0 {
            break;
        }
        let take = excess.min(cap - *x);
        *x += take;
        excess -= take;
    }
    for r in 0..buckets as usize {
        c[order[r] as usize] = by_rank[r];
    }
    c
}

pub fn timing_input(
    d: &KfOperand,
    params: &[RadParam],
    mut seed: u64,
) -> Option<Vec<u8>> {
    if d.role != RAD_OPD_IN || !d.is_index || d.absent || d.shape.is_empty() {
        return None;
    }
    let mut n: i64 = 1;
    for &x in &d.shape {
        n *= x;
    }
    if n <= 0 {
        return None;
    }
    let plain = !d.idx_unique && !d.idx_cu && !d.idx_prefix && !d.idx_history && d.idx_const < 0;
    let ne = crate::abi::params_get_i(params, "n_expert").unwrap_or(0);
    let m = crate::abi::params_get_i(params, "M").unwrap_or(0);
    let mut v = vec![0.0f32; n as usize];
    if d.idx_prefix {
        let buckets = if n > 1 { n - 1 } else { 1 };
        let total = if d.idx_max > 0 { d.idx_max - 1 } else { 0 };
        let cnt = skewed_counts(buckets, total, m, seed);
        let mut acc = 0i64;
        for i in 1..n as usize {
            acc += cnt[i - 1];
            v[i] = acc as f32;
        }
    } else if plain && ne > 0 && d.idx_max == ne && d.shape.len() == 2 && d.shape[1] <= ne {
        let rows = d.shape[0];
        let width = d.shape[1];
        let w0 = route_weights(ne, seed);
        let mut s = splitmix64(&mut seed);
        for r in 0..rows {
            let mut w = w0.clone();
            for j in 0..width {
                let tot: f64 = w.iter().sum();
                let mut u = unit(&mut s) * tot;
                let mut pick = -1i64;
                for e in 0..ne as usize {
                    if w[e] <= 0.0 {
                        continue;
                    }
                    pick = e as i64;
                    if u < w[e] {
                        break;
                    }
                    u -= w[e];
                }
                if pick < 0 {
                    return None;
                }
                w[pick as usize] = 0.0;
                v[(r * width + j) as usize] = pick as f32;
            }
        }
    } else if plain && d.shape.len() >= 2 && d.idx_max == n {
        let p = seeded_order(n, seed);
        for i in 0..n as usize {
            v[i] = p[i] as f32;
        }
    } else {
        return None;
    }
    let bytes = rad_dtype_bytes(d.dtype, n);
    if bytes <= 0 {
        return None;
    }
    let mut out = vec![0u8; bytes as usize];
    narrow(&v, d.dtype, n as usize, &mut out);
    Some(out)
}

// ---- GPU metrics & Bandwidth refusal ----

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustGpuMetrics {
    pub format: i32,
    pub content: i32,
    pub gfxclk_mhz: f64,
    pub gfxclk_now_mhz: f64,
    pub hotspot_c: f64,
    pub power_w: f64,
    pub gfx_busy_pct: f64,
    pub throttle: u64,
}

impl Default for RadRustGpuMetrics {
    fn default() -> Self {
        Self {
            format: 0,
            content: 0,
            gfxclk_mhz: -1.0,
            gfxclk_now_mhz: -1.0,
            hotspot_c: -1.0,
            power_w: -1.0,
            gfx_busy_pct: -1.0,
            throttle: 0,
        }
    }
}

pub fn parse_gpu_metrics(p: &[u8]) -> (bool, RadRustGpuMetrics) {
    let mut out = RadRustGpuMetrics::default();
    if p.len() < 4 {
        return (false, out);
    }
    let size = u16::from_le_bytes([p[0], p[1]]);
    out.format = p[2] as i32;
    out.content = p[3] as i32;
    if out.format != 1 || out.content != 3 || size < 120 || p.len() < 120 {
        return (false, out);
    }
    let u16_at = |off: usize| -> f64 {
        let v = u16::from_le_bytes([p[off], p[off + 1]]);
        if v == 0xFFFF { -1.0 } else { v as f64 }
    };
    out.hotspot_c = u16_at(6);
    out.gfx_busy_pct = u16_at(16);
    out.power_w = u16_at(22);
    out.gfxclk_mhz = u16_at(40);
    out.gfxclk_now_mhz = u16_at(54);
    let indep = u64::from_le_bytes(p[112..120].try_into().unwrap());
    out.throttle = if indep == u64::MAX { 0 } else { indep };
    (true, out)
}

pub fn throttle_names(mut bits: u64) -> String {
    const BITS: [(u32, &str); 34] = [
        (0, "PPT0"), (1, "PPT1"), (2, "PPT2"), (3, "PPT3"), (4, "SPL"), (5, "FPPT"),
        (6, "SPPT"), (7, "SPPT_APU"), (16, "TDC_GFX"), (17, "TDC_SOC"), (18, "TDC_MEM"),
        (19, "TDC_VDD"), (20, "TDC_CVIP"), (21, "EDC_CPU"), (22, "EDC_GFX"), (23, "APCC"),
        (32, "TEMP_GPU"), (33, "TEMP_CORE"), (34, "TEMP_MEM"), (35, "TEMP_EDGE"),
        (36, "TEMP_HOTSPOT"), (37, "TEMP_SOC"), (38, "TEMP_VR_GFX"), (39, "TEMP_VR_SOC"),
        (40, "TEMP_VR_MEM0"), (41, "TEMP_VR_MEM1"), (42, "TEMP_LIQUID0"),
        (43, "TEMP_LIQUID1"), (44, "VRHOT0"), (45, "VRHOT1"), (46, "PROCHOT_CPU"),
        (47, "PROCHOT_GFX"), (56, "PPM"), (57, "FIT"),
    ];
    let mut s = String::new();
    for &(bit, name) in &BITS {
        if ((bits >> bit) & 1) == 0 {
            continue;
        }
        if !s.is_empty() {
            s.push('+');
        }
        s.push_str(name);
        bits &= !(1u64 << bit);
    }
    for bit in 0..64 {
        if ((bits >> bit) & 1) != 0 {
            if !s.is_empty() {
                s.push('+');
            }
            s.push_str(&format!("BIT{bit}"));
        }
    }
    s
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustBwProbe {
    pub bytes: i64,
    pub warm_gbs: f64,
    pub cold_gbs: f64,
}

pub fn bandwidth_refusal(probes: &[RadRustBwProbe]) -> String {
    if probes.is_empty() {
        return "no bandwidth probe ran".to_owned();
    }
    let mut big = &probes[0];
    for p in probes {
        if !(p.warm_gbs > 0.0)
            || !(p.cold_gbs > 0.0)
            || !p.warm_gbs.is_finite()
            || !p.cold_gbs.is_finite()
        {
            return format!("the {} read probe measured no rate", humanb(p.bytes));
        }
        if p.bytes > big.bytes {
            big = p;
        }
    }
    for p in probes {
        if std::ptr::eq(p, big) || p.cold_gbs <= 1.5 * big.cold_gbs {
            continue;
        }
        return format!(
            "cold reads of {} ran at {:.0} GB/s, {:.1}x the {:.0} GB/s of the {} probe: the \
             rotation was served from a cache, so a cold timing would be a cache hit",
            humanb(p.bytes),
            p.cold_gbs,
            p.cold_gbs / big.cold_gbs,
            big.cold_gbs,
            humanb(big.bytes)
        );
    }
    let r = big.warm_gbs / big.cold_gbs;
    if r > 1.5 || r < 1.0 / 1.5 {
        return format!(
            "the {} probe, past every cache either way, ran at {:.0} GB/s warm and {:.0} GB/s \
             cold: the clock moved during calibration",
            humanb(big.bytes),
            big.warm_gbs,
            big.cold_gbs
        );
    }
    String::new()
}

// ---- XXH64 hashing & Code identity ----

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;
const P4: u64 = 0x85EB_CA77_C2B2_AE63;
const P5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
fn rd64(p: &[u8]) -> u64 {
    u64::from_le_bytes(p[..8].try_into().unwrap())
}

#[inline]
fn rd32(p: &[u8]) -> u32 {
    u32::from_le_bytes(p[..4].try_into().unwrap())
}

#[inline]
fn round1(mut acc: u64, input: u64) -> u64 {
    acc = acc.wrapping_add(input.wrapping_mul(P2));
    acc = acc.rotate_left(31);
    acc.wrapping_mul(P1)
}

#[inline]
fn merge(mut acc: u64, v: u64) -> u64 {
    acc ^= round1(0, v);
    acc.wrapping_mul(P1).wrapping_add(P4)
}

pub fn hash64(data: &[u8], seed: u64) -> u64 {
    let len = data.len();
    let mut i = 0usize;
    let mut h: u64;
    if len >= 32 {
        let limit = len - 32;
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);
        loop {
            v1 = round1(v1, rd64(&data[i..]));
            i += 8;
            v2 = round1(v2, rd64(&data[i..]));
            i += 8;
            v3 = round1(v3, rd64(&data[i..]));
            i += 8;
            v4 = round1(v4, rd64(&data[i..]));
            i += 8;
            if i > limit {
                break;
            }
        }
        h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = merge(h, v1);
        h = merge(h, v2);
        h = merge(h, v3);
        h = merge(h, v4);
    } else {
        h = seed.wrapping_add(P5);
    }
    h = h.wrapping_add(len as u64);
    while i + 8 <= len {
        h ^= round1(0, rd64(&data[i..]));
        h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        i += 8;
    }
    if i + 4 <= len {
        h ^= (rd32(&data[i..]) as u64).wrapping_mul(P1);
        h = h.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        i += 4;
    }
    while i < len {
        h ^= (data[i] as u64).wrapping_mul(P5);
        h = h.rotate_left(11).wrapping_mul(P1);
        i += 1;
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^= h >> 32;
    h
}

#[inline]
pub fn hash_combine(h: u64, v: u64) -> u64 {
    hash64(&v.to_le_bytes(), h ^ 0x9E37_79B9_7F4A_7C15)
}

#[inline]
fn hash_str(h: u64, s: &str) -> u64 {
    hash_combine(hash64(s.as_bytes(), h), s.len() as u64)
}

pub fn fingerprint(p: &[u8]) -> u64 {
    const K_BLOCK: usize = 4 << 20;
    let n = p.len();
    let nb = (n + K_BLOCK - 1) / K_BLOCK;
    if nb <= 1 {
        return hash_combine(hash64(p, 0), n as u64);
    }
    let mut part = vec![0u64; nb];
    let part_addr = part.as_mut_ptr() as usize;
    let p_addr = p.as_ptr() as usize;
    for_blocks(nb as i64, move |b| {
        let bu = b as usize;
        let lo = bu * K_BLOCK;
        let len = K_BLOCK.min(n - lo);
        // SAFETY: `p` lives for the scope; `[lo..lo+len)` is within `p`.
        let slice = unsafe { std::slice::from_raw_parts((p_addr as *const u8).add(lo), len) };
        let hv = hash64(slice, b as u64);
        // SAFETY: Distinct index `bu` in `0..nb`.
        unsafe {
            *(part_addr as *mut u64).add(bu) = hv;
        }
    });
    let mut h = n as u64;
    for x in part {
        h = hash_combine(h, x);
    }
    h
}

#[repr(C)]
struct ElfNhdr {
    n_namesz: u32,
    n_descsz: u32,
    n_type: u32,
}

const PT_NOTE: u32 = 4;
const NT_GNU_BUILD_ID: u32 = 3;

unsafe fn build_id_in(info: &libc::dl_phdr_info) -> String {
    if info.dlpi_phdr.is_null() {
        return String::new();
    }
    let phdrs = std::slice::from_raw_parts(info.dlpi_phdr, info.dlpi_phnum as usize);
    for ph in phdrs {
        if ph.p_type != PT_NOTE {
            continue;
        }
        let mut p = (info.dlpi_addr as usize).wrapping_add(ph.p_vaddr as usize) as *const u8;
        let end = p.add(ph.p_memsz as usize);
        while p.add(std::mem::size_of::<ElfNhdr>()) <= end {
            let nh = &*(p as *const ElfNhdr);
            let name_sz = (nh.n_namesz as usize + 3) & !3;
            let desc_sz = (nh.n_descsz as usize + 3) & !3;
            let name = p.add(std::mem::size_of::<ElfNhdr>());
            let desc = name.add(name_sz);
            if desc.add(nh.n_descsz as usize) > end {
                break;
            }
            if nh.n_type == NT_GNU_BUILD_ID
                && nh.n_namesz == 4
                && std::slice::from_raw_parts(name, 4) == b"GNU\0"
            {
                let dbytes = std::slice::from_raw_parts(desc, nh.n_descsz as usize);
                let mut hex = String::with_capacity(dbytes.len() * 2);
                for &b in dbytes {
                    hex.push_str(&format!("{b:02x}"));
                }
                return hex;
            }
            p = desc.add(desc_sz);
        }
    }
    String::new()
}

fn real_path_str(p: &str) -> String {
    fs::canonicalize(p)
        .map(|pb| pb.to_string_lossy().into_owned())
        .unwrap_or_else(|_| p.to_owned())
}

struct LoadedObj {
    path: String,
    build_id: String,
}

unsafe extern "C" fn collect_phdr(
    info: *mut libc::dl_phdr_info,
    _size: usize,
    data: *mut c_void,
) -> c_int {
    if info.is_null() || data.is_null() {
        return 0;
    }
    let info_ref = &*info;
    if info_ref.dlpi_name.is_null() {
        return 0;
    }
    let name = CStr::from_ptr(info_ref.dlpi_name).to_string_lossy();
    if name.is_empty() {
        return 0;
    }
    let out = &mut *(data as *mut Vec<LoadedObj>);
    out.push(LoadedObj {
        path: real_path_str(&name),
        build_id: build_id_in(info_ref),
    });
    0
}

fn loaded_objects() -> Vec<LoadedObj> {
    let mut v: Vec<LoadedObj> = Vec::new();
    // SAFETY: `collect_phdr` reads valid `dl_phdr_info` entries passed by the dynamic linker.
    unsafe {
        libc::dl_iterate_phdr(Some(collect_phdr), (&mut v as *mut Vec<LoadedObj>) as *mut c_void);
    }
    v
}

fn cpu_identity() -> String {
    let Ok(txt) = fs::read_to_string("/proc/cpuinfo") else {
        return "?".to_owned();
    };
    let mut model = String::new();
    let mut flags = String::new();
    for line in txt.split_inclusive('\n') {
        if model.is_empty() && line.starts_with("model name") {
            model = line.to_owned();
        }
        if flags.is_empty() && line.starts_with("flags") {
            flags = line.to_owned();
        }
        if !model.is_empty() && !flags.is_empty() {
            break;
        }
    }
    format!("{model}{flags}")
}

pub fn build_id_of(path: &str) -> String {
    let want = real_path_str(path);
    for l in loaded_objects() {
        if l.path == want {
            return l.build_id;
        }
    }
    String::new()
}

pub fn code_identity(lib_path: &str, exclude: &[String]) -> u64 {
    let me = real_path_str(lib_path);
    let ex: Vec<String> = exclude.iter().map(|e| real_path_str(e)).collect();
    let objs = loaded_objects();
    let mut have_lib = false;
    let mut ids = Vec::new();
    for l in objs {
        if l.path == me {
            if l.build_id.is_empty() {
                return 0;
            }
            have_lib = true;
        } else if ex.iter().any(|e| e == &l.path) {
            continue;
        }
        ids.push(if l.build_id.is_empty() {
            format!("path:{}", l.path)
        } else {
            l.build_id
        });
    }
    if !have_lib {
        return 0;
    }
    ids.sort();
    let mut h = 0x6B62_656E_6368_6964u64;
    h = hash_str(h, &format!("lib:{}", build_id_of(lib_path)));
    for s in &ids {
        h = hash_str(h, s);
    }
    h = hash_str(h, &cpu_identity());
    if h == 0 { 1 } else { h }
}

// ---- Reference cache ----

fn prune_cache(root: &Path, keep: &str, spare: usize) {
    let Ok(rd) = fs::read_dir(root) else {
        return;
    };
    let mut dirs: Vec<(i64, std::path::PathBuf)> = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name();
        let ns = name.to_string_lossy();
        if ns == "." || ns == ".." || ns == keep || ns.len() != 16 {
            continue;
        }
        let p = entry.path();
        if let Ok(md) = fs::metadata(&p) {
            if md.is_dir() {
                dirs.push((md.mtime(), p));
            }
        }
    }
    dirs.sort_by(|a, b| b.cmp(a));
    for (_, p) in dirs.into_iter().skip(spare) {
        let _ = fs::remove_dir_all(&p);
    }
}

pub fn ref_cache_open(dir: &str, identity: u64) -> Result<String, String> {
    if dir.is_empty() || identity == 0 {
        return Err(String::new());
    }
    let sub = format!("{identity:016x}");
    let full = Path::new(dir).join(&sub);
    if let Err(e) = fs::create_dir_all(&full) {
        return Err(e.to_string());
    }
    if !full.is_dir() {
        return Err("not a directory".to_owned());
    }
    prune_cache(Path::new(dir), &sub, 1);
    Ok(full.to_string_lossy().into_owned())
}

pub fn ref_cache_get(dir: &str, key: u64) -> Option<Vec<Digest>> {
    let path = Path::new(dir).join(format!("{key:016x}.rkc"));
    let b = fs::read(path).ok()?;
    if b.len() < 4 + 4 + 8 + 4 + 8 {
        return None;
    }
    let body = b.len() - 8;
    let sum = u64::from_le_bytes(b[body..].try_into().ok()?);
    if hash64(&b[..body], key) != sum {
        return None;
    }
    let mut o = 0usize;
    let take = |o: &mut usize, n: usize| -> Option<&[u8]> {
        if *o + n > body {
            return None;
        }
        let s = &b[*o..*o + n];
        *o += n;
        Some(s)
    };
    if take(&mut o, 4)? != K_CACHE_MAGIC {
        return None;
    }
    let ver = u32::from_le_bytes(take(&mut o, 4)?.try_into().ok()?);
    if ver != K_CACHE_VERSION {
        return None;
    }
    let k2 = u64::from_le_bytes(take(&mut o, 8)?.try_into().ok()?);
    if k2 != key {
        return None;
    }
    let nout = u32::from_le_bytes(take(&mut o, 4)?.try_into().ok()?);
    if nout > 64 {
        return None;
    }
    let mut out = Vec::with_capacity(nout as usize);
    for _ in 0..nout {
        let n = i64::from_le_bytes(take(&mut o, 8)?.try_into().ok()?);
        let sumsq = f64::from_le_bytes(take(&mut o, 8)?.try_into().ok()?);
        let nonfinite = i64::from_le_bytes(take(&mut o, 8)?.try_into().ok()?);
        let ns = u32::from_le_bytes(take(&mut o, 4)?.try_into().ok()?);
        if ns as usize > KF_SAMPLES {
            return None;
        }
        let sbytes = take(&mut o, (ns as usize) * 4)?;
        let sample = sbytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let nk = u32::from_le_bytes(take(&mut o, 4)?.try_into().ok()?);
        if nk != 0 && nk as usize != KF_SKETCH {
            return None;
        }
        let kbytes = take(&mut o, (nk as usize) * 8)?;
        let sketch = kbytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        out.push(Digest {
            n,
            sumsq,
            nonfinite,
            sample,
            sketch,
        });
    }
    if o != body {
        return None;
    }
    Some(out)
}

pub fn ref_cache_put(dir: &str, key: u64, outs: &[Digest]) -> Result<(), String> {
    let mut b = Vec::new();
    b.extend_from_slice(&K_CACHE_MAGIC);
    b.extend_from_slice(&K_CACHE_VERSION.to_le_bytes());
    b.extend_from_slice(&key.to_le_bytes());
    b.extend_from_slice(&(outs.len() as u32).to_le_bytes());
    for d in outs {
        b.extend_from_slice(&d.n.to_le_bytes());
        b.extend_from_slice(&d.sumsq.to_le_bytes());
        b.extend_from_slice(&d.nonfinite.to_le_bytes());
        b.extend_from_slice(&(d.sample.len() as u32).to_le_bytes());
        for &x in &d.sample {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(&(d.sketch.len() as u32).to_le_bytes());
        for &x in &d.sketch {
            b.extend_from_slice(&x.to_le_bytes());
        }
    }
    let sum = hash64(&b, key);
    b.extend_from_slice(&sum.to_le_bytes());

    let final_path = Path::new(dir).join(format!("{key:016x}.rkc"));
    let pid = unsafe { libc::getpid() };
    let tmp_path = Path::new(dir).join(format!("{key:016x}.rkc.{pid}.tmp"));
    let res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&b)?;
        f.flush()?;
        drop(f);
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e.to_string());
    }
    Ok(())
}

pub fn ref_cache_key(
    identity: u64,
    kernel: &str,
    op: &str,
    seed: u64,
    m: i64,
    params: &[RadParam],
    opd: &[KfOperand],
    input_hash: u64,
) -> u64 {
    let mut h = hash_combine(identity, K_CACHE_VERSION as u64);
    h = hash_combine(h, KF_SAMPLES as u64);
    h = hash_combine(h, KF_SKETCH as u64);
    h = hash_str(h, kernel);
    h = hash_str(h, op);
    h = hash_combine(h, seed);
    h = hash_combine(h, m as u64);
    for p in params {
        h = hash_str(h, cstr_to_str(p.key));
        h = hash_combine(h, p.kind as u64);
        h = hash_combine(h, p.ival as u64);
        h = hash_combine(h, p.ihi as u64);
        h = hash_combine(h, p.dval.to_bits());
        h = hash_str(h, opt_cstr_to_str(p.sval).unwrap_or(""));
    }
    for d in opd {
        h = hash_combine(h, d.role as u64);
        h = hash_combine(h, d.dtype as u64);
        h = hash_combine(h, if d.absent { 1 } else { 0 });
        for &x in &d.shape {
            h = hash_combine(h, x as u64);
        }
        h = hash_combine(h, if d.have_ref { 1 } else { 0 });
    }
    hash_combine(h, input_hash)
}

// ---- Row coverage ratchet ----

pub fn read_rows_file(path: &Path) -> (bool, BTreeSet<String>) {
    let Ok(txt) = fs::read_to_string(path) else {
        return (false, BTreeSet::new());
    };
    let mut rows = BTreeSet::new();
    for line in txt.lines() {
        let s = line.trim_matches(|c| c == '\n' || c == '\r' || c == ' ');
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        rows.insert(s.to_owned());
    }
    (true, rows)
}

pub fn write_rows_file(path: &Path, rows: &BTreeSet<String>) -> i32 {
    let Ok(mut f) = File::create(path) else {
        return RAD_E_IO;
    };
    let header = "# Kernel rows a replay of this fixture reaches (rad-kbench --coverage).\n\
                  # A row listed here and not reached fails the replay; regenerate with\n\
                  # --coverage-write when a row is added or deliberately retired.\n";
    if f.write_all(header.as_bytes()).is_err() {
        return RAD_E_IO;
    }
    for r in rows {
        if writeln!(f, "{r}").is_err() {
            return RAD_E_IO;
        }
    }
    if f.flush().is_err() {
        RAD_E_IO
    } else {
        RAD_OK
    }
}

pub fn rows_file_name(fixture_path: &str, lib: &str) -> String {
    let base = match fixture_path.rfind('/') {
        Some(pos) => &fixture_path[pos + 1..],
        None => fixture_path,
    };
    let stem = match base.rfind('.') {
        Some(dot) => &base[..dot],
        None => base,
    };
    format!("kbench_rows_{stem}_{lib}.txt")
}

// ---- Synthetic geometry ----

#[derive(Clone)]
struct OwnedParam {
    key: CString,
    kind: c_int,
    ival: i64,
    ihi: i64,
    sval: Option<CString>,
    dval: f64,
}

struct OwnedGeom {
    params: Vec<OwnedParam>,
}

impl OwnedGeom {
    fn from_raw(raw: &[RadParam]) -> Self {
        let mut params = Vec::with_capacity(raw.len());
        for p in raw {
            let key = CString::new(cstr_to_str(p.key)).unwrap_or_default();
            let sval = if p.kind == RAD_P_STR as c_int {
                Some(CString::new(cstr_to_str(p.sval)).unwrap_or_default())
            } else {
                None
            };
            params.push(OwnedParam {
                key,
                kind: p.kind,
                ival: p.ival as i64,
                ihi: p.ihi as i64,
                sval,
                dval: p.dval,
            });
        }
        Self { params }
    }

    fn as_rad_params(&self) -> Vec<RadParam> {
        self.params
            .iter()
            .map(|p| RadParam {
                key: p.key.as_ptr(),
                kind: p.kind,
                ival: p.ival as libc::c_longlong,
                ihi: p.ihi as libc::c_longlong,
                sval: p.sval.as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                dval: p.dval,
            })
            .collect()
    }

    fn get_i(&self, key: &str) -> Option<i64> {
        self.params
            .iter()
            .find(|p| p.kind == RAD_P_INT as c_int && p.key.to_str().ok() == Some(key))
            .map(|p| p.ival)
    }

    fn set_i(&mut self, key: &str, v: i64) {
        if let Some(p) = self
            .params
            .iter_mut()
            .find(|p| p.key.to_str().ok() == Some(key))
        {
            p.kind = RAD_P_INT as c_int;
            p.ival = v;
            p.sval = None;
        } else {
            self.params.push(OwnedParam {
                key: CString::new(key).unwrap_or_default(),
                kind: RAD_P_INT as c_int,
                ival: v,
                ihi: 0,
                sval: None,
                dval: 0.0,
            });
        }
    }

    fn set_s(&mut self, key: &str, s: &str) {
        let cs = CString::new(s).unwrap_or_default();
        if let Some(p) = self
            .params
            .iter_mut()
            .find(|p| p.key.to_str().ok() == Some(key))
        {
            p.kind = RAD_P_STR as c_int;
            p.sval = Some(cs);
        } else {
            self.params.push(OwnedParam {
                key: CString::new(key).unwrap_or_default(),
                kind: RAD_P_STR as c_int,
                ival: 0,
                ihi: 0,
                sval: Some(cs),
                dval: 0.0,
            });
        }
    }
}

pub fn satisfy_constraints_list(
    constraints: &[RadConstraint],
    params_in: &[RadParam],
) -> Option<Vec<(String, Option<i64>, Option<String>)>> {
    let mut g = OwnedGeom::from_raw(params_in);
    for _pass in 0..2 {
        for c in constraints {
            let key = cstr_to_str(c.key);
            if key.is_empty() || key.starts_with(RAD_DEVICE_FACT_PREFIX) {
                continue;
            }
            let view = g.as_rad_params();
            if crate::abi::constraint_holds(c, &view) {
                continue;
            }
            let cur_i = g.get_i(key);
            match c.op {
                RAD_C_EQ | RAD_C_LE | RAD_C_GE => g.set_i(key, c.ival as i64),
                RAD_C_DIV => {
                    if c.ival > 0 {
                        let iv = c.ival as i64;
                        let next = match cur_i {
                            Some(v) if v > 0 => (v + iv - 1) / iv * iv,
                            _ => iv,
                        };
                        g.set_i(key, next);
                    }
                }
                RAD_C_IN => {
                    let set = cstr_to_str(c.sval);
                    if let Some(first) = split_ws(set).next() {
                        if let Ok(iv) = first.parse::<i64>() {
                            if cur_i.is_some() {
                                g.set_i(key, iv);
                                continue;
                            }
                        }
                        g.set_s(key, first);
                    }
                }
                _ => {}
            }
        }
    }
    let view = g.as_rad_params();
    for c in constraints {
        let key = cstr_to_str(c.key);
        if key.is_empty() || key.starts_with(RAD_DEVICE_FACT_PREFIX) {
            return None;
        }
        if !crate::abi::constraint_holds(c, &view) {
            return None;
        }
    }
    let mut updates = Vec::new();
    for p in g.params {
        let key = p.key.to_string_lossy().into_owned();
        if p.kind == RAD_P_INT as c_int {
            updates.push((key, Some(p.ival), None));
        } else if p.kind == RAD_P_STR as c_int {
            let s = p.sval.map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            updates.push((key, None, Some(s)));
        }
    }
    Some(updates)
}

// ---- Skeleton containers ----

pub fn write_skeleton(src: &Path, dst: &Path) -> Result<(), (i32, String)> {
    let mut inf = File::open(src)
        .map_err(|e| (RAD_E_IO, format!("{}: {e}", src.display())))?;
    let mut hdr_buf = [0u8; RadFileHeader::SIZE];
    if inf.read_exact(&mut hdr_buf).is_err() {
        return Err((RAD_E_FORMAT, format!("{}: not a .rad container", src.display())));
    }
    let rd_u32 = |off: usize| u32::from_le_bytes(hdr_buf[off..off + 4].try_into().unwrap());
    let rd_u64 = |off: usize| u64::from_le_bytes(hdr_buf[off..off + 8].try_into().unwrap());
    if rd_u32(0) != RAD_MAGIC {
        return Err((RAD_E_FORMAT, format!("{}: not a .rad container", src.display())));
    }
    let md = inf
        .metadata()
        .map_err(|e| (RAD_E_IO, e.to_string()))?;
    let size = md.len();

    let spans: [(u64, u64); 8] = [
        (0, RadFileHeader::SIZE as u64),
        (rd_u64(56), rd_u64(64)),                                   // str_off, str_bytes
        (rd_u64(72), rd_u64(80) * (RadFileKV::SIZE as u64)),        // meta
        (rd_u64(88), rd_u64(96) * (RadFileEntry::SIZE as u64)),     // dir
        (rd_u64(104), rd_u64(112) * (RadFilePlane::SIZE as u64)),   // plane
        (rd_u64(120), rd_u64(128) * (std::mem::size_of::<RadEncoding>() as u64)), // enc
        (rd_u64(136), rd_u64(144)),                                 // vocab
        (rd_u64(152), rd_u64(160) * (RadFileProfile::SIZE as u64)), // prof
    ];
    for &(off, bytes) in &spans {
        if bytes != 0 && (off > size || bytes > size - off) {
            return Err((
                RAD_E_FORMAT,
                format!("{}: a table lies outside the file", src.display()),
            ));
        }
    }

    let mut outf = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(dst)
        .map_err(|e| (RAD_E_IO, format!("{}: {e}", dst.display())))?;
    let res: Result<(), String> = (|| {
        outf.set_len(size).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; 1 << 20];
        for &(off, bytes) in &spans {
            let mut done = 0u64;
            while done < bytes {
                let n = buf.len().min((bytes - done) as usize);
                inf.seek(SeekFrom::Start(off + done)).map_err(|e| e.to_string())?;
                inf.read_exact(&mut buf[..n]).map_err(|_| "short read".to_owned())?;
                outf.seek(SeekFrom::Start(off + done)).map_err(|e| e.to_string())?;
                outf.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                done += n as u64;
            }
        }
        outf.flush().map_err(|e| e.to_string())?;
        Ok(())
    })();
    drop(outf);
    if let Err(why) = res {
        let _ = fs::remove_file(dst);
        return Err((RAD_E_IO, format!("{}: {why}", dst.display())));
    }
    Ok(())
}

// ---- C ABI exports ----

#[no_mangle]
pub extern "C" fn rad_rust_kb_compare(got: *const f32, ref_: *const f32, n: i64) -> RadRustKbErr {
    if n <= 0 || got.is_null() || ref_.is_null() {
        return RadRustKbErr {
            n: n.max(0),
            ..RadRustKbErr::default()
        };
    }
    // SAFETY: Caller guarantees `got` and `ref_` have `n` elements.
    let g = unsafe { std::slice::from_raw_parts(got, n as usize) };
    // SAFETY: Caller guarantees `ref_` has `n` elements.
    let r = unsafe { std::slice::from_raw_parts(ref_, n as usize) };
    compare(g, r)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_takes_worst(
    rel: f64,
    bad: bool,
    worst_rel: f64,
    worst_bad: bool,
) -> bool {
    takes_worst(rel, bad, worst_rel, worst_bad)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_worst_of(a: f64, b: f64) -> f64 {
    worst_of(a, b)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_tolerance_for(
    op: *const u8,
    op_len: usize,
    params: *const RadParam,
    n_params: i32,
    operand: *const c_char,
) -> RadRustTolPick {
    let op_str = bytes_to_str(op, op_len);
    let ps = if params.is_null() || n_params <= 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `n_params` valid elements.
        unsafe { std::slice::from_raw_parts(params, n_params as usize) }
    };
    tolerance_for(op_str, ps, opt_cstr_to_str(operand))
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_is_index_dtype(dt: u32) -> bool {
    is_index_dtype(dt)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_tie_rule(
    op: *const u8,
    op_len: usize,
    output: *const c_char,
) -> *const RadRustTieRule {
    let Some(out_str) = opt_cstr_to_str(output) else {
        return std::ptr::null();
    };
    match tie_rule(bytes_to_str(op, op_len), out_str) {
        Some(r) => r as *const RadRustTieRule,
        None => std::ptr::null(),
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_index_matches(
    tie: *const RadRustTieView,
    pos: i64,
    got: i64,
    want: i64,
) -> bool {
    // SAFETY: Null checked via `.as_ref()`.
    index_matches(unsafe { tie.as_ref() }, pos, got, want)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_digest_of(
    v: *const f32,
    n: i64,
    seed: u64,
    do_sketch: bool,
    out_sumsq: *mut f64,
    out_nonfinite: *mut i64,
    on_sample: Option<extern "C" fn(*mut c_void, *const f32, usize)>,
    on_sketch: Option<extern "C" fn(*mut c_void, *const f64, usize)>,
    ctx: *mut c_void,
) {
    let slice = if v.is_null() || n <= 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `n` valid elements.
        unsafe { std::slice::from_raw_parts(v, n as usize) }
    };
    let (ss, nf, sample) = reduce(slice, seed);
    if !out_sumsq.is_null() {
        // SAFETY: Null checked.
        unsafe { *out_sumsq = ss };
    }
    if !out_nonfinite.is_null() {
        // SAFETY: Null checked.
        unsafe { *out_nonfinite = nf };
    }
    if let Some(cb) = on_sample {
        cb(ctx, sample.as_ptr(), sample.len());
    }
    if do_sketch {
        let sk = sketch(slice, seed);
        if let Some(cb) = on_sketch {
            cb(ctx, sk.as_ptr(), sk.len());
        }
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_judge_operand(
    rec: *const RadRustKfOperandView,
    mine: *const RadRustDigestView,
    pos_seed: u64,
    tol: f64,
    exact: bool,
    tie: *const RadRustTieView,
) -> RadRustOpdVerdict {
    if rec.is_null() || mine.is_null() {
        return RadRustOpdVerdict::default();
    }
    // SAFETY: Null checked; caller guarantees valid views for call duration.
    let rec_o = unsafe { view_to_operand(&*rec) };
    // SAFETY: `mine` valid.
    let mv = unsafe { &*mine };
    let sample = if mv.sample.is_null() || mv.n_sample == 0 {
        Vec::new()
    } else {
        // SAFETY: `mv.n_sample` elements valid.
        unsafe { std::slice::from_raw_parts(mv.sample, mv.n_sample).to_vec() }
    };
    let sk = if mv.sketch.is_null() || mv.n_sketch == 0 {
        Vec::new()
    } else {
        // SAFETY: `mv.n_sketch` elements valid.
        unsafe { std::slice::from_raw_parts(mv.sketch, mv.n_sketch).to_vec() }
    };
    let d = Digest {
        n: mv.n,
        sumsq: mv.sumsq,
        nonfinite: mv.nonfinite,
        sample,
        sketch: sk,
    };
    // SAFETY: Null checked via `.as_ref()`.
    judge_operand(&rec_o, &d, pos_seed, tol, exact, unsafe { tie.as_ref() })
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_cap_key(
    op: *const u8,
    op_len: usize,
    kernel: *const u8,
    kernel_len: usize,
    lib: *const u8,
    lib_len: usize,
    dom: i32,
    g_str: *const u8,
    g_str_len: usize,
    opd: *const RadRustKfOperandView,
    n_opd: usize,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let opds: Vec<KfOperand> = if opd.is_null() || n_opd == 0 {
        Vec::new()
    } else {
        // SAFETY: `n_opd` valid views.
        unsafe { std::slice::from_raw_parts(opd, n_opd) }
            .iter()
            .map(|o| unsafe { view_to_operand(o) })
            .collect()
    };
    let s = cap_key(
        bytes_to_str(op, op_len),
        bytes_to_str(kernel, kernel_len),
        bytes_to_str(lib, lib_len),
        dom,
        bytes_to_str(g_str, g_str_len),
        &opds,
    );
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_host_weight_key(
    opd: *const RadRustKfOperandView,
    k: usize,
) -> u64 {
    if opd.is_null() {
        return 0;
    }
    // SAFETY: Valid operand view.
    let o = unsafe { view_to_operand(&*opd) };
    host_weight_key(&o, k)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_device_weight_key(
    lib: *const u8,
    lib_len: usize,
    kernel: *const u8,
    kernel_len: usize,
    opd: *const RadRustKfOperandView,
    k: usize,
    bytes: usize,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    if opd.is_null() {
        return;
    }
    // SAFETY: Valid operand view.
    let o = unsafe { view_to_operand(&*opd) };
    let s = device_weight_key(
        bytes_to_str(lib, lib_len),
        bytes_to_str(kernel, kernel_len),
        &o,
        k,
        bytes,
    );
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_case_bytes(
    opd: *const RadRustKfOperandView,
    n_opd: usize,
) -> i64 {
    if opd.is_null() || n_opd == 0 {
        return 0;
    }
    // SAFETY: `n_opd` valid views.
    let slice = unsafe { std::slice::from_raw_parts(opd, n_opd) };
    let ops: Vec<KfOperand> = slice.iter().map(|o| unsafe { view_to_operand(o) }).collect();
    case_bytes(&ops)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_default_case_budget(
    meminfo: *const u8,
    meminfo_len: usize,
    avail: *mut i64,
) -> i64 {
    let (want, av) = default_case_budget(bytes_to_str(meminfo, meminfo_len));
    if !avail.is_null() {
        // SAFETY: Valid pointer.
        unsafe { *avail = av };
    }
    want
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_scan_margins(
    lo: *const u8,
    hi: *const u8,
    red_bytes: i64,
    fill: u8,
) -> RadRustOverrun {
    if lo.is_null() || hi.is_null() || red_bytes <= 0 {
        return RadRustOverrun::default();
    }
    let n = red_bytes as usize;
    // SAFETY: Caller guarantees `lo` and `hi` each hold `red_bytes` readable bytes.
    let ls = unsafe { std::slice::from_raw_parts(lo, n) };
    // SAFETY: Valid slice.
    let hs = unsafe { std::slice::from_raw_parts(hi, n) };
    scan_margins(ls, hs, red_bytes, fill)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_exit_code(st: *const RadRustKbStats, strict: bool) -> i32 {
    if st.is_null() {
        return 0;
    }
    // SAFETY: Null checked.
    exit_code(unsafe { &*st }, strict)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_phase_line(
    phases: *const f64,
    n_phases: usize,
    lib_names: *const *const u8,
    lib_lens: *const usize,
    lib_times: *const f64,
    n_libs: usize,
    wall_s: f64,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let ph = if phases.is_null() || n_phases == 0 {
        &[]
    } else {
        // SAFETY: `n_phases` elements valid.
        unsafe { std::slice::from_raw_parts(phases, n_phases) }
    };
    let mut libs = Vec::with_capacity(n_libs);
    if n_libs > 0 && !lib_names.is_null() && !lib_lens.is_null() && !lib_times.is_null() {
        // SAFETY: Arrays have `n_libs` valid entries.
        unsafe {
            let names = std::slice::from_raw_parts(lib_names, n_libs);
            let lens = std::slice::from_raw_parts(lib_lens, n_libs);
            let times = std::slice::from_raw_parts(lib_times, n_libs);
            for i in 0..n_libs {
                libs.push((bytes_to_str(names[i], lens[i]), times[i]));
            }
        }
    }
    let s = phase_line(ph, &libs, wall_s);
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_time_stats(v: *const f64, n: usize) -> RadRustTimeStats {
    if v.is_null() || n == 0 {
        return RadRustTimeStats::default();
    }
    // SAFETY: `n` elements valid.
    let slice = unsafe { std::slice::from_raw_parts(v, n) };
    time_stats(slice.to_vec())
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_timing_done(
    v: *const f64,
    n: usize,
    min_n: i32,
    max_n: i32,
    ci_pct: f64,
) -> bool {
    let slice = if v.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: `n` elements valid.
        unsafe { std::slice::from_raw_parts(v, n) }
    };
    timing_done(slice, min_n, max_n, ci_pct)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_batch_target_us(floor_us: f64) -> f64 {
    batch_target_us(floor_us)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_timing_caveat(
    median_us: f64,
    floor_us: f64,
    restore_pct: f64,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let s = timing_caveat(median_us, floor_us, restore_pct);
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_batch_launches(
    est_us: f64,
    target_us: f64,
    room: i64,
    fixed: i64,
) -> i64 {
    batch_launches(est_us, target_us, room, fixed)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_rotation_stride(bytes: i64) -> i64 {
    rotation_stride(bytes)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_rotation_copies(per_launch: i64, footprint: i64) -> i64 {
    rotation_copies(per_launch, footprint)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_default_footprint(cache_bytes: i64) -> i64 {
    default_footprint(cache_bytes)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_rotated(role: i32, bytes: i64, big_input: i64) -> bool {
    rotated(role, bytes, big_input)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_table_permutation(
    n: i64,
    seed: u64,
    l: i64,
    on_i64: Option<extern "C" fn(*mut c_void, *const i64, usize)>,
    ctx: *mut c_void,
) {
    let v = table_permutation(n, seed, l);
    if let Some(cb) = on_i64 {
        cb(ctx, v.as_ptr(), v.len());
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_table_count(copies: i64) -> i64 {
    table_count(copies)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_table_pointers(
    bases: *const u64,
    n_bases: usize,
    n: i64,
    entry: i64,
    seed: u64,
    l: i64,
    on_u64: Option<extern "C" fn(*mut c_void, *const u64, usize)>,
    ctx: *mut c_void,
) {
    if bases.is_null() || n_bases == 0 {
        return;
    }
    // SAFETY: `n_bases` elements valid.
    let bs = unsafe { std::slice::from_raw_parts(bases, n_bases) };
    let mut out = Vec::new();
    table_pointers(bs, n, entry, seed, l, &mut out);
    if let Some(cb) = on_u64 {
        cb(ctx, out.as_ptr(), out.len());
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_skewed_counts(
    buckets: i64,
    total: i64,
    cap: i64,
    seed: u64,
    on_i64: Option<extern "C" fn(*mut c_void, *const i64, usize)>,
    ctx: *mut c_void,
) {
    let v = skewed_counts(buckets, total, cap, seed);
    if let Some(cb) = on_i64 {
        cb(ctx, v.as_ptr(), v.len());
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_timing_input(
    opd: *const RadRustKfOperandView,
    params: *const RadParam,
    n_params: i32,
    seed: u64,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) -> bool {
    if opd.is_null() {
        return false;
    }
    // SAFETY: Valid operand view.
    let o = unsafe { view_to_operand(&*opd) };
    let ps = if params.is_null() || n_params <= 0 {
        &[]
    } else {
        // SAFETY: `n_params` valid params.
        unsafe { std::slice::from_raw_parts(params, n_params as usize) }
    };
    if let Some(bytes) = timing_input(&o, ps, seed) {
        emit_bytes(on_bytes, ctx, &bytes);
        true
    } else {
        false
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_parse_gpu_metrics(
    p: *const u8,
    n: usize,
    out: *mut RadRustGpuMetrics,
) -> bool {
    let slice = if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: `n` bytes readable.
        unsafe { std::slice::from_raw_parts(p, n) }
    };
    let (ok, m) = parse_gpu_metrics(slice);
    if !out.is_null() {
        // SAFETY: Valid pointer.
        unsafe { *out = m };
    }
    ok
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_throttle_names(bits: u64, on_bytes: BytesCb, ctx: *mut c_void) {
    let s = throttle_names(bits);
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_bandwidth_refusal(
    probes: *const RadRustBwProbe,
    n: usize,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let ps = if probes.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: `n` probes valid.
        unsafe { std::slice::from_raw_parts(probes, n) }
    };
    let s = bandwidth_refusal(ps);
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_hash64(data: *const c_void, len: usize, seed: u64) -> u64 {
    let slice = if data.is_null() || len == 0 {
        &[]
    } else {
        // SAFETY: `len` bytes readable.
        unsafe { std::slice::from_raw_parts(data as *const u8, len) }
    };
    hash64(slice, seed)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_hash_combine(h: u64, v: u64) -> u64 {
    hash_combine(h, v)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_fingerprint(p: *const c_void, n: usize) -> u64 {
    let slice = if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: `n` bytes readable.
        unsafe { std::slice::from_raw_parts(p as *const u8, n) }
    };
    fingerprint(slice)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_build_id_of(
    path: *const u8,
    path_len: usize,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let s = build_id_of(bytes_to_str(path, path_len));
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_code_identity(
    lib_path: *const u8,
    lib_len: usize,
    ex_ptrs: *const *const u8,
    ex_lens: *const usize,
    n_ex: usize,
) -> u64 {
    let mut ex = Vec::with_capacity(n_ex);
    if n_ex > 0 && !ex_ptrs.is_null() && !ex_lens.is_null() {
        // SAFETY: `n_ex` elements valid.
        unsafe {
            let ps = std::slice::from_raw_parts(ex_ptrs, n_ex);
            let ls = std::slice::from_raw_parts(ex_lens, n_ex);
            for i in 0..n_ex {
                ex.push(bytes_to_str(ps[i], ls[i]).to_owned());
            }
        }
    }
    code_identity(bytes_to_str(lib_path, lib_len), &ex)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_ref_cache_open(
    dir: *const u8,
    dir_len: usize,
    identity: u64,
    on_dir: BytesCb,
    ctx: *mut c_void,
    err: *mut u8,
    err_cap: usize,
) -> bool {
    let dir_s = bytes_to_str(dir, dir_len);
    if dir_s.is_empty() || identity == 0 {
        return false;
    }
    match ref_cache_open(dir_s, identity) {
        Ok(sub) => {
            emit_bytes(on_dir, ctx, sub.as_bytes());
            true
        }
        Err(why) => {
            write_err(err, err_cap, &why);
            false
        }
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_ref_cache_get(
    dir: *const u8,
    dir_len: usize,
    key: u64,
    on_digest: Option<extern "C" fn(*mut c_void, *const RadRustDigestView)>,
    ctx: *mut c_void,
) -> bool {
    let Some(digests) = ref_cache_get(bytes_to_str(dir, dir_len), key) else {
        return false;
    };
    if let Some(cb) = on_digest {
        for d in &digests {
            let dv = RadRustDigestView {
                n: d.n,
                sumsq: d.sumsq,
                nonfinite: d.nonfinite,
                sample: d.sample.as_ptr(),
                n_sample: d.sample.len(),
                sketch: d.sketch.as_ptr(),
                n_sketch: d.sketch.len(),
            };
            cb(ctx, &dv);
        }
    }
    true
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_ref_cache_put(
    dir: *const u8,
    dir_len: usize,
    key: u64,
    digests: *const RadRustDigestView,
    n_digests: usize,
    err: *mut u8,
    err_cap: usize,
) -> bool {
    let slice = if digests.is_null() || n_digests == 0 {
        &[]
    } else {
        // SAFETY: `n_digests` elements valid.
        unsafe { std::slice::from_raw_parts(digests, n_digests) }
    };
    let ds: Vec<Digest> = slice
        .iter()
        .map(|dv| Digest {
            n: dv.n,
            sumsq: dv.sumsq,
            nonfinite: dv.nonfinite,
            sample: if dv.sample.is_null() || dv.n_sample == 0 {
                Vec::new()
            } else {
                // SAFETY: `dv.n_sample` valid.
                unsafe { std::slice::from_raw_parts(dv.sample, dv.n_sample).to_vec() }
            },
            sketch: if dv.sketch.is_null() || dv.n_sketch == 0 {
                Vec::new()
            } else {
                // SAFETY: `dv.n_sketch` valid.
                unsafe { std::slice::from_raw_parts(dv.sketch, dv.n_sketch).to_vec() }
            },
        })
        .collect();
    match ref_cache_put(bytes_to_str(dir, dir_len), key, &ds) {
        Ok(()) => true,
        Err(why) => {
            write_err(err, err_cap, &why);
            false
        }
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_ref_cache_key(
    identity: u64,
    kernel: *const u8,
    kernel_len: usize,
    op: *const u8,
    op_len: usize,
    seed: u64,
    m: i64,
    params: *const RadParam,
    n_params: i32,
    opd: *const RadRustKfOperandView,
    n_opd: usize,
    input_hash: u64,
) -> u64 {
    let ps = if params.is_null() || n_params <= 0 {
        &[]
    } else {
        // SAFETY: `n_params` elements valid.
        unsafe { std::slice::from_raw_parts(params, n_params as usize) }
    };
    let ops: Vec<KfOperand> = if opd.is_null() || n_opd == 0 {
        Vec::new()
    } else {
        // SAFETY: `n_opd` elements valid.
        unsafe { std::slice::from_raw_parts(opd, n_opd) }
            .iter()
            .map(|o| unsafe { view_to_operand(o) })
            .collect()
    };
    ref_cache_key(
        identity,
        bytes_to_str(kernel, kernel_len),
        bytes_to_str(op, op_len),
        seed,
        m,
        ps,
        &ops,
        input_hash,
    )
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_read_rows_file(
    path: *const u8,
    path_len: usize,
    exists: *mut bool,
    on_row: BytesCb,
    ctx: *mut c_void,
) {
    let (ex, rows) = read_rows_file(Path::new(bytes_to_str(path, path_len)));
    if !exists.is_null() {
        // SAFETY: Null checked.
        unsafe { *exists = ex };
    }
    for r in rows {
        emit_bytes(on_row, ctx, r.as_bytes());
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_write_rows_file(
    path: *const u8,
    path_len: usize,
    row_ptrs: *const *const u8,
    row_lens: *const usize,
    n_rows: usize,
) -> i32 {
    let mut rows = BTreeSet::new();
    if n_rows > 0 && !row_ptrs.is_null() && !row_lens.is_null() {
        // SAFETY: `n_rows` elements valid.
        unsafe {
            let ps = std::slice::from_raw_parts(row_ptrs, n_rows);
            let ls = std::slice::from_raw_parts(row_lens, n_rows);
            for i in 0..n_rows {
                rows.insert(bytes_to_str(ps[i], ls[i]).to_owned());
            }
        }
    }
    write_rows_file(Path::new(bytes_to_str(path, path_len)), &rows)
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_ratchet(
    listed_ptrs: *const *const u8,
    listed_lens: *const usize,
    n_listed: usize,
    reached_ptrs: *const *const u8,
    reached_lens: *const usize,
    n_reached: usize,
    unknown_ptrs: *const *const u8,
    unknown_lens: *const usize,
    n_unknown: usize,
    on_lost: BytesCb,
    on_gained: BytesCb,
    ctx: *mut c_void,
) {
    let collect = |ptrs: *const *const u8, lens: *const usize, n: usize| -> BTreeSet<String> {
        let mut s = BTreeSet::new();
        if n > 0 && !ptrs.is_null() && !lens.is_null() {
            // SAFETY: `n` elements valid.
            unsafe {
                let ps = std::slice::from_raw_parts(ptrs, n);
                let ls = std::slice::from_raw_parts(lens, n);
                for i in 0..n {
                    s.insert(bytes_to_str(ps[i], ls[i]).to_owned());
                }
            }
        }
        s
    };
    let listed = collect(listed_ptrs, listed_lens, n_listed);
    let reached = collect(reached_ptrs, reached_lens, n_reached);
    let unknown = collect(unknown_ptrs, unknown_lens, n_unknown);
    for s in &listed {
        if !reached.contains(s) && !unknown.contains(s) {
            emit_bytes(on_lost, ctx, s.as_bytes());
        }
    }
    for s in &reached {
        if !listed.contains(s) {
            emit_bytes(on_gained, ctx, s.as_bytes());
        }
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_rows_file_name(
    fixture_path: *const u8,
    fixture_len: usize,
    lib: *const u8,
    lib_len: usize,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let s = rows_file_name(
        bytes_to_str(fixture_path, fixture_len),
        bytes_to_str(lib, lib_len),
    );
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_satisfy_constraints(
    constraints: *const RadConstraint,
    n_constraints: i32,
    params: *const RadParam,
    n_params: i32,
    on_set_i: Option<extern "C" fn(*mut c_void, *const u8, usize, i64)>,
    on_set_s: Option<extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize)>,
    ctx: *mut c_void,
) -> bool {
    let cs = if constraints.is_null() || n_constraints <= 0 {
        &[]
    } else {
        // SAFETY: `n_constraints` valid constraints.
        unsafe { std::slice::from_raw_parts(constraints, n_constraints as usize) }
    };
    let ps = if params.is_null() || n_params <= 0 {
        &[]
    } else {
        // SAFETY: `n_params` valid params.
        unsafe { std::slice::from_raw_parts(params, n_params as usize) }
    };
    let Some(updates) = satisfy_constraints_list(cs, ps) else {
        return false;
    };
    for (k, iv, sv) in updates {
        if let Some(v) = iv {
            if let Some(cb) = on_set_i {
                cb(ctx, k.as_ptr(), k.len(), v);
            }
        } else if let Some(s) = sv {
            if let Some(cb) = on_set_s {
                cb(ctx, k.as_ptr(), k.len(), s.as_ptr(), s.len());
            }
        }
    }
    true
}

#[no_mangle]
pub extern "C" fn rad_rust_kb_write_skeleton(
    src: *const u8,
    src_len: usize,
    dst: *const u8,
    dst_len: usize,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    match write_skeleton(
        Path::new(bytes_to_str(src, src_len)),
        Path::new(bytes_to_str(dst, dst_len)),
    ) {
        Ok(()) => RAD_OK,
        Err((rc, why)) => {
            write_err(err, err_cap, &why);
            rc
        }
    }
}
