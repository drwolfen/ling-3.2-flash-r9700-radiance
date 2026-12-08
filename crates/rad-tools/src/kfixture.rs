//! Recorded kernel fixtures: binary `RKB1` I/O, input draw, and output reductions (`tools/kfixture.{h,cpp}`).

use std::ffi::{c_char, c_void};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use rad_core::{RAD_E_DTYPE, RAD_E_FORMAT, RAD_E_IO, RAD_E_NOTFOUND, RAD_E_SHAPE, RAD_OK};
use rad_format::{
    rad_dtype_bits, rad_dtype_bytes, rad_dtype_packed_int, role_in_chain, RadEncoding, RAD_E8M0,
    RAD_ENC_MAX_PLANES, RAD_FP4E2M1, RAD_FP6E2M3, RAD_FP6E3M2, RAD_I16, RAD_I32, RAD_I8,
    RAD_MAX_RANK, RAD_U16, RAD_U32, RAD_U8,
};

use crate::abi::{
    bytes_to_str, cstr_to_str, for_blocks, rad_store_bits, rad_store_f32, splitmix64, write_err,
    RadSampleParams, RAD_OPD_IN, RAD_OPD_INOUT, RAD_OPD_WEIGHT, RAD_OPD_WTAB, RAD_SP_DRY,
    RAD_SP_GREEDY, RAD_SP_LOGPROBS, RAD_SP_MASK, RAD_SP_PENALTY, RAD_SP_XTC,
};
use crate::opshapes::{fill_normal, fill_normal_block, narrow, RAD_FILL_BLOCK};

pub const KF_SAMPLES: usize = 1024;
pub const KF_REDUCE_BLOCK: i64 = 1 << 18;
pub const KF_SKETCH: usize = 32;
pub const KF_VERSION: u32 = 6;
pub const KF_MAX_NUMEL: i64 = 1 << 40;

pub const KF_FILL_NORMAL: i32 = 0;
pub const KF_FILL_SIGMOID: i32 = 1;
pub const KF_FILL_GATE_CUMSUM: i32 = 2;
pub const KF_FILL_TRI_LOWER: i32 = 3;
pub const KF_FILL_UNIT_ROW: i32 = 4;
pub const KF_FILL_SAMPLE_PARAMS: i32 = 5;

const KF_MAGIC: [u8; 4] = *b"RKB1";

#[derive(Debug, Clone, Default)]
pub struct KfParam {
    pub key: String,
    pub kind: i32,
    pub i: i64,
    pub d: f64,
    pub s: String,
}

#[derive(Debug, Clone, Default)]
pub struct KfOperand {
    pub role: i32,
    pub dtype: u32,
    pub shape: Vec<i64>,
    pub absent: bool,

    pub fill: i32,
    pub is_index: bool,
    pub idx_unique: bool,
    pub idx_cu: bool,
    pub idx_prefix: bool,
    pub idx_history: bool,
    pub idx_max: i64,
    pub idx_const: i64,
    pub fill_chunk: i64,
    pub undrawn: bool,

    pub has_enc: bool,
    pub enc: RadEncoding,
    pub sel: Vec<i32>,
    pub sel_rows: Vec<i64>,
    pub sel_cols: Vec<i64>,

    pub have_ref: bool,
    pub ref_n: i64,
    pub ref_sumsq: f64,
    pub ref_nonfinite: i64,
    pub sample: Vec<f32>,
    pub sketch: Vec<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct KfCase {
    pub op: String,
    pub params: Vec<KfParam>,
    pub opd: Vec<KfOperand>,
    pub seed: u64,
    pub m: i64,
    pub band: String,
}

#[derive(Debug, Clone, Default)]
pub struct Kfixture {
    pub version: u32,
    pub source: String,
    pub oracle: String,
    pub recorded: String,
    pub cases: Vec<KfCase>,
}

// ---- Binary reader/writer matching tools/kfixture.cpp ----

struct Writer<W: Write> {
    w: W,
    ok: bool,
}

impl<W: Write> Writer<W> {
    fn new(w: W) -> Self {
        Self { w, ok: true }
    }
    fn raw(&mut self, b: &[u8]) {
        if self.ok && self.w.write_all(b).is_err() {
            self.ok = false;
        }
    }
    fn u8(&mut self, v: u8) {
        self.raw(&[v]);
    }
    fn u32(&mut self, v: u32) {
        self.raw(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.raw(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.raw(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.raw(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.raw(s.as_bytes());
    }
    fn f32v(&mut self, v: &[f32]) {
        self.u32(v.len() as u32);
        for &x in v {
            self.raw(&x.to_le_bytes());
        }
    }
    fn i64v(&mut self, v: &[i64]) {
        self.u32(v.len() as u32);
        for &x in v {
            self.i64(x);
        }
    }
}

struct Reader<R: Read> {
    r: R,
    ok: bool,
}

impl<R: Read> Reader<R> {
    fn new(r: R) -> Self {
        Self { r, ok: true }
    }
    fn raw(&mut self, buf: &mut [u8]) {
        if !self.ok {
            return;
        }
        if self.r.read_exact(buf).is_err() {
            self.ok = false;
        }
    }
    fn u8(&mut self) -> u8 {
        let mut b = [0u8; 1];
        self.raw(&mut b);
        b[0]
    }
    fn u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.raw(&mut b);
        u32::from_le_bytes(b)
    }
    fn i64(&mut self) -> i64 {
        let mut b = [0u8; 8];
        self.raw(&mut b);
        i64::from_le_bytes(b)
    }
    fn u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.raw(&mut b);
        u64::from_le_bytes(b)
    }
    fn f64(&mut self) -> f64 {
        let mut b = [0u8; 8];
        self.raw(&mut b);
        f64::from_le_bytes(b)
    }
    fn str(&mut self) -> String {
        let n = self.u32();
        if !self.ok || n > (1u32 << 20) {
            self.ok = false;
            return String::new();
        }
        let mut buf = vec![0u8; n as usize];
        self.raw(&mut buf);
        if !self.ok {
            return String::new();
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
    fn f32v(&mut self) -> Vec<f32> {
        let n = self.u32();
        if !self.ok || n > (1u32 << 24) {
            self.ok = false;
            return Vec::new();
        }
        let mut bytes = vec![0u8; (n as usize) * 4];
        self.raw(&mut bytes);
        if !self.ok {
            return Vec::new();
        }
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    fn i64v(&mut self) -> Vec<i64> {
        let n = self.u32();
        if !self.ok || (n as usize) > RAD_MAX_RANK {
            self.ok = false;
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n as usize);
        for _ in 0..n {
            out.push(self.i64());
        }
        out
    }
}

pub fn operand_valid(o: &KfOperand) -> bool {
    if o.role < RAD_OPD_IN || o.role > RAD_OPD_WTAB {
        return false;
    }
    if o.absent {
        return true;
    }
    if rad_dtype_bits(o.dtype) <= 0 {
        return false;
    }
    if o.shape.is_empty() || o.shape.len() > RAD_MAX_RANK {
        return false;
    }
    let mut n: i64 = 1;
    for &x in &o.shape {
        if x <= 0 || x > KF_MAX_NUMEL || n > KF_MAX_NUMEL / x {
            return false;
        }
        n *= x;
    }
    if o.fill < KF_FILL_NORMAL || o.fill > KF_FILL_SAMPLE_PARAMS {
        return false;
    }
    if o.idx_max < 0 || o.fill_chunk < 0 || o.idx_const < -1 {
        return false;
    }
    if o.has_enc {
        if o.sel.is_empty()
            || o.sel.len() != o.sel_rows.len()
            || o.sel.len() != o.sel_cols.len()
        {
            return false;
        }
        for k in 0..o.sel.len() {
            if o.sel_rows[k] <= 0
                || o.sel_cols[k] <= 0
                || o.sel_rows[k] > KF_MAX_NUMEL
                || o.sel_cols[k] > KF_MAX_NUMEL / o.sel_rows[k]
            {
                return false;
            }
        }
    }
    if o.have_ref {
        if o.ref_n != n || o.ref_nonfinite < 0 || o.ref_nonfinite > n {
            return false;
        }
        if o.sample.len() != (n.min(KF_SAMPLES as i64) as usize) {
            return false;
        }
    }
    true
}

impl Kfixture {
    pub fn save(&self, path: &Path) -> i32 {
        let Ok(file) = File::create(path) else {
            return RAD_E_IO;
        };
        let mut w = Writer::new(BufWriter::new(file));
        w.raw(&KF_MAGIC);
        w.u32(KF_VERSION);
        w.u32(KF_SAMPLES as u32);
        w.str(&self.source);
        w.str(&self.oracle);
        w.str(&self.recorded);
        w.u32(self.cases.len() as u32);
        for c in &self.cases {
            w.str(&c.op);
            w.u64(c.seed);
            w.i64(c.m);
            w.str(&c.band);
            w.u32(c.params.len() as u32);
            for p in &c.params {
                w.str(&p.key);
                w.u32(p.kind as u32);
                w.u64(p.i as u64);
                w.f64(p.d);
                w.str(&p.s);
            }
            w.u32(c.opd.len() as u32);
            for o in &c.opd {
                w.u32(o.role as u32);
                w.u32(o.dtype);
                w.i64v(&o.shape);
                w.u8(if o.absent { 1 } else { 0 });
                w.u32(o.fill as u32);
                let flags = (if o.is_index { 1u8 } else { 0 })
                    | (if o.idx_unique { 2 } else { 0 })
                    | (if o.idx_cu { 4 } else { 0 })
                    | (if o.idx_prefix { 8 } else { 0 })
                    | (if o.idx_history { 16 } else { 0 });
                w.u8(flags);
                w.i64(o.idx_max);
                w.i64(o.idx_const);
                w.i64(o.fill_chunk);
                w.u8(if o.has_enc { 1 } else { 0 });
                if o.has_enc {
                    // SAFETY: `RadEncoding` is `#[repr(C)]` matching `abi/rad_encoding.h`.
                    let enc_bytes = unsafe {
                        std::slice::from_raw_parts(
                            (&o.enc as *const RadEncoding) as *const u8,
                            std::mem::size_of::<RadEncoding>(),
                        )
                    };
                    w.raw(enc_bytes);
                    w.u32(o.sel.len() as u32);
                    for k in 0..o.sel.len() {
                        w.u32(o.sel[k] as u32);
                        w.i64(o.sel_rows[k]);
                        w.i64(o.sel_cols[k]);
                    }
                }
                w.u8(if o.have_ref { 1 } else { 0 });
                if o.have_ref {
                    w.i64(o.ref_n);
                    w.f64(o.ref_sumsq);
                    w.i64(o.ref_nonfinite);
                    w.f32v(&o.sample);
                    w.u32(o.sketch.len() as u32);
                    for &x in &o.sketch {
                        w.f64(x);
                    }
                }
            }
        }
        if !w.ok || w.w.flush().is_err() {
            RAD_E_IO
        } else {
            RAD_OK
        }
    }

    pub fn load(&mut self, path: &Path) -> i32 {
        let Ok(file) = File::open(path) else {
            return RAD_E_NOTFOUND;
        };
        let mut r = Reader::new(BufReader::new(file));
        let mut magic = [0u8; 4];
        r.raw(&mut magic);
        if !r.ok || magic != KF_MAGIC {
            return RAD_E_FORMAT;
        }
        self.version = r.u32();
        let samples = r.u32();
        if !r.ok || self.version < 4 || self.version > KF_VERSION || samples != KF_SAMPLES as u32 {
            return RAD_E_FORMAT;
        }
        let v4 = self.version == 4;
        let sampler_laws = self.version >= 6;
        self.source = r.str();
        self.oracle = r.str();
        self.recorded = r.str();
        let n = r.u32();
        if !r.ok || n > (1u32 << 20) {
            return RAD_E_FORMAT;
        }
        self.cases.clear();
        self.cases.reserve(n as usize);
        for _ in 0..n {
            if !r.ok {
                break;
            }
            let mut c = KfCase {
                op: r.str(),
                seed: r.u64(),
                m: r.i64(),
                band: r.str(),
                ..KfCase::default()
            };
            if v4 {
                let _ = r.u8();
            }
            let np = r.u32();
            if !r.ok || np > 256 {
                r.ok = false;
                break;
            }
            for _ in 0..np {
                if !r.ok {
                    break;
                }
                c.params.push(KfParam {
                    key: r.str(),
                    kind: r.u32() as i32,
                    i: r.u64() as i64,
                    d: r.f64(),
                    s: r.str(),
                });
            }
            let no = r.u32();
            if !r.ok || no > 64 {
                r.ok = false;
                break;
            }
            for _ in 0..no {
                if !r.ok {
                    break;
                }
                let role = r.u32() as i32;
                let dtype = r.u32();
                let shape = r.i64v();
                let absent = r.u8() != 0;
                let fill = r.u32() as i32;
                let flags = r.u8();
                let is_index = (flags & 1) != 0;
                let idx_unique = (flags & 2) != 0;
                let idx_cu = (flags & 4) != 0;
                let idx_prefix = (flags & 8) != 0;
                let idx_history = (flags & 16) != 0;
                if (flags & !0x1F) != 0 {
                    r.ok = false;
                }
                if !sampler_laws && (idx_history || fill == KF_FILL_SAMPLE_PARAMS) {
                    r.ok = false;
                }
                let idx_max = r.i64();
                let idx_const = r.i64();
                let fill_chunk = r.i64();
                let has_enc = r.u8() != 0;
                let mut enc = RadEncoding::default();
                let mut sel = Vec::new();
                let mut sel_rows = Vec::new();
                let mut sel_cols = Vec::new();
                if has_enc {
                    // SAFETY: `RadEncoding` is `#[repr(C)]` matching `abi/rad_encoding.h`.
                    let enc_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            (&mut enc as *mut RadEncoding) as *mut u8,
                            std::mem::size_of::<RadEncoding>(),
                        )
                    };
                    r.raw(enc_bytes);
                    let ns = r.u32();
                    if !r.ok || ns == 0 || ns as usize > RAD_ENC_MAX_PLANES || !enc.is_valid() {
                        r.ok = false;
                        break;
                    }
                    for _ in 0..ns {
                        let ix = r.u32();
                        if ix >= enc.n_planes as u32 {
                            r.ok = false;
                        }
                        sel.push(ix as i32);
                        sel_rows.push(r.i64());
                        sel_cols.push(r.i64());
                    }
                }
                let have_ref = r.u8() != 0;
                let mut ref_n = 0;
                let mut ref_sumsq = 0.0;
                let mut ref_nonfinite = 0;
                let mut sample = Vec::new();
                let mut sketch = Vec::new();
                if have_ref {
                    ref_n = r.i64();
                    ref_sumsq = r.f64();
                    ref_nonfinite = r.i64();
                    sample = r.f32v();
                    if !v4 {
                        let nk = r.u32();
                        if !r.ok || (nk != 0 && nk != KF_SKETCH as u32) {
                            r.ok = false;
                            break;
                        }
                        sketch.reserve(nk as usize);
                        for _ in 0..nk {
                            sketch.push(r.f64());
                        }
                    }
                }
                let undrawn = v4 && role == RAD_OPD_WTAB;
                let o = KfOperand {
                    role,
                    dtype,
                    shape,
                    absent,
                    fill,
                    is_index,
                    idx_unique,
                    idx_cu,
                    idx_prefix,
                    idx_history,
                    idx_max,
                    idx_const,
                    fill_chunk,
                    undrawn,
                    has_enc,
                    enc,
                    sel,
                    sel_rows,
                    sel_cols,
                    have_ref,
                    ref_n,
                    ref_sumsq,
                    ref_nonfinite,
                    sample,
                    sketch,
                };
                if r.ok && !operand_valid(&o) {
                    r.ok = false;
                }
                c.opd.push(o);
            }
            self.cases.push(c);
        }
        if r.ok {
            RAD_OK
        } else {
            RAD_E_FORMAT
        }
    }
}

#[inline]
pub fn operand_seed(case_seed: u64, k: i32) -> u64 {
    let mut x = case_seed ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul((k as i64 + 1) as u64);
    splitmix64(&mut x)
}

pub fn sample_positions(seed: u64, n: i64) -> Vec<i64> {
    if n <= 0 {
        return Vec::new();
    }
    if n <= KF_SAMPLES as i64 {
        return (0..n).collect();
    }
    let mut out = Vec::with_capacity(KF_SAMPLES);
    let mut s = seed;
    for _ in 0..KF_SAMPLES {
        out.push((splitmix64(&mut s) % (n as u64)) as i64);
    }
    out
}

pub fn reduce(v: &[f32], seed: u64) -> (f64, i64, Vec<f32>) {
    let n = v.len() as i64;
    let nb = (n + KF_REDUCE_BLOCK - 1) / KF_REDUCE_BLOCK;
    let slots = nb.max(1) as usize;
    let mut part = vec![0.0f64; slots];
    let mut partnf = vec![0i64; slots];
    let part_addr = part.as_mut_ptr() as usize;
    let partnf_addr = partnf.as_mut_ptr() as usize;
    let v_addr = v.as_ptr() as usize;
    for_blocks(nb, move |b| {
        let lo = (b * KF_REDUCE_BLOCK) as usize;
        let hi = (lo + KF_REDUCE_BLOCK as usize).min(v.len());
        // SAFETY: `v` lives for the scope and `[lo..hi)` is within `v`.
        let slice = unsafe { std::slice::from_raw_parts((v_addr as *const f32).add(lo), hi - lo) };
        let mut ss = 0.0f64;
        let mut nf = 0i64;
        for &x in slice {
            if !x.is_finite() {
                nf += 1;
            } else {
                let d = x as f64;
                ss += d * d;
            }
        }
        // SAFETY: Distinct index `b` in `[0, nb)`.
        unsafe {
            *(part_addr as *mut f64).add(b as usize) = ss;
            *(partnf_addr as *mut i64).add(b as usize) = nf;
        }
    });
    let mut ss = 0.0f64;
    let mut nf = 0i64;
    for b in 0..nb as usize {
        ss += part[b];
        nf += partnf[b];
    }
    let pos = sample_positions(seed, n);
    let sample = pos.into_iter().map(|p| v[p as usize]).collect();
    (ss, nf, sample)
}

pub fn sketch(v: &[f32], seed: u64) -> Vec<f64> {
    let mut out = vec![0.0f64; KF_SKETCH];
    let n = v.len() as i64;
    if n <= 0 {
        return out;
    }
    let nb = (n + KF_REDUCE_BLOCK - 1) / KF_REDUCE_BLOCK;
    let mut part = vec![0.0f64; (nb as usize) * KF_SKETCH];
    let part_addr = part.as_mut_ptr() as usize;
    let v_addr = v.as_ptr() as usize;
    let key = seed ^ 0xD6E8_FEB8_6659_FD93;
    for_blocks(nb, move |b| {
        let lo = (b * KF_REDUCE_BLOCK) as usize;
        let hi = (lo + KF_REDUCE_BLOCK as usize).min(v.len());
        // SAFETY: `v` lives for the scope and `[lo..hi)` is within `v`.
        let slice = unsafe { std::slice::from_raw_parts((v_addr as *const f32).add(lo), hi - lo) };
        let mut acc = [0.0f64; KF_SKETCH];
        for (idx, &val) in slice.iter().enumerate() {
            if !val.is_finite() {
                continue;
            }
            let i = lo + idx;
            let mut z = key.wrapping_add(((i + 1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let x = val as f64;
            for (j, a) in acc.iter_mut().enumerate() {
                if ((z >> j) & 1) != 0 {
                    *a -= x;
                } else {
                    *a += x;
                }
            }
        }
        // SAFETY: Disjoint slice `[b * KF_SKETCH .. (b+1) * KF_SKETCH)` per block `b`.
        unsafe {
            let dst = (part_addr as *mut f64).add((b as usize) * KF_SKETCH);
            std::ptr::copy_nonoverlapping(acc.as_ptr(), dst, KF_SKETCH);
        }
    });
    for b in 0..nb as usize {
        for j in 0..KF_SKETCH {
            out[j] += part[b * KF_SKETCH + j];
        }
    }
    out
}

#[inline]
fn unit24(s: &mut u64) -> f32 {
    ((splitmix64(s) >> 40) as f32) * (1.0f32 / 16_777_216.0f32)
}

#[inline]
fn below(s: &mut u64, n: i64) -> i64 {
    if n > 0 {
        (splitmix64(s) % (n as u64)) as i64
    } else {
        0
    }
}

#[inline]
fn row_stream(seed: u64, r: i64) -> u64 {
    seed ^ 0xD1B5_4A32_D192_ED03u64.wrapping_mul((r + 1) as u64)
}

fn draw_sample_params(d: &KfOperand, seed: u64, rows: i64, out: &mut [u8]) {
    let hw = if d.fill_chunk > 0 { d.fill_chunk } else { 0 };
    let mask_rows = if d.idx_max > 0 { d.idx_max } else { 0 };
    let span = if hw > 0 { hw } else { 64 };
    let sz = std::mem::size_of::<RadSampleParams>();
    for r in 0..rows {
        let mut s = row_stream(seed, r);
        let all = r == 0;
        let mut p = RadSampleParams {
            seed: splitmix64(&mut s),
            pos: below(&mut s, 4096) as u64,
            ..RadSampleParams::default()
        };
        let kind = if all { 15 } else { below(&mut s, 16) };
        let greedy = kind < 2;
        let top1 = kind == 2;
        let on = |s: &mut u64| all || below(s, 8) != 0;

        let t = unit24(&mut s);
        p.temp = if greedy || top1 {
            0.0
        } else if on(&mut s) {
            if t < 0.5 { 0.5 + t } else { 2.0 - t }
        } else {
            1.0
        };
        p.top_k = if top1 {
            1
        } else if on(&mut s) {
            (20 + below(&mut s, 81)) as i32
        } else {
            0
        };
        p.top_p = if on(&mut s) {
            0.8 + 0.19 * unit24(&mut s)
        } else {
            1.0
        };
        p.min_p = if on(&mut s) {
            0.01 + 0.09 * unit24(&mut s)
        } else {
            0.0
        };
        p.typical_p = if on(&mut s) {
            0.7 + 0.29 * unit24(&mut s)
        } else {
            1.0
        };

        let pen = on(&mut s);
        p.rep_penalty = 1.0;
        p.penalty_last_n = 64;
        if pen {
            if all || below(&mut s, 4) != 0 {
                p.rep_penalty = 1.0 + 0.3 * (1.0 - unit24(&mut s));
            }
            if all || below(&mut s, 4) != 0 {
                p.freq_penalty = 0.5 * (1.0 - unit24(&mut s));
            }
            if all || below(&mut s, 4) != 0 {
                p.pres_penalty = 0.5 * (1.0 - unit24(&mut s));
            }
            if p.rep_penalty == 1.0 && p.freq_penalty == 0.0 && p.pres_penalty == 0.0 {
                p.rep_penalty = 1.1;
            }
            let w = if all { 0 } else { below(&mut s, 3) };
            p.penalty_last_n = if w == 0 {
                -1
            } else if w == 1 {
                64
            } else {
                (1 + below(&mut s, span)) as i32
            };
            p.flags |= RAD_SP_PENALTY;
        } else if below(&mut s, 2) != 0 {
            p.penalty_last_n = 0;
        }

        let dry = on(&mut s);
        p.dry_base = 1.75;
        p.dry_allowed_length = 2;
        p.dry_penalty_last_n = -1;
        if dry {
            p.dry_multiplier = 0.25 + 0.75 * unit24(&mut s);
            p.dry_base = 1.5 + 0.5 * unit24(&mut s);
            if !all && below(&mut s, 4) == 0 {
                p.dry_allowed_length = (1 + below(&mut s, 3)) as i32;
            }
            if !all && below(&mut s, 2) != 0 {
                let bound = if span > 8 { span - 7 } else { 1 };
                p.dry_penalty_last_n = (8 + below(&mut s, bound)) as i32;
            }
            if !all && below(&mut s, 4) == 0 {
                p.dry_rep_limit = p.dry_allowed_length + below(&mut s, 7) as i32;
            }
            p.flags |= RAD_SP_DRY;
        }

        p.xtc_threshold = 0.1;
        if on(&mut s) {
            p.xtc_probability = if all { 1.0 } else { 0.75 + 0.25 * unit24(&mut s) };
            let base_thr = if all || below(&mut s, 2) != 0 {
                1e-4f32
            } else {
                1e-3f32
            };
            p.xtc_threshold = base_thr * (1.0 + 9.0 * unit24(&mut s));
            p.flags |= RAD_SP_XTC;
        }

        if hw > 0 && (pen || dry) {
            let off = if all || below(&mut s, 2) != 0 {
                0
            } else {
                below(&mut s, hw / 2 + 1)
            };
            let rem = hw - off;
            p.hist_off = off as i32;
            p.hist_len = if all || below(&mut s, 2) != 0 {
                rem as i32
            } else {
                ((rem + 1) / 2 + below(&mut s, rem / 2 + 1)) as i32
            };
        }

        p.mask_row = -1;
        if mask_rows > 0 && on(&mut s) {
            p.mask_row = below(&mut s, mask_rows) as i32;
            p.flags |= RAD_SP_MASK;
        }

        if greedy {
            p.flags |= RAD_SP_GREEDY;
        }
        if top1 || (!greedy && on(&mut s)) {
            p.flags |= RAD_SP_LOGPROBS;
        }
        // SAFETY: `RadSampleParams` is `#[repr(C)]` plain data of size 96.
        let src = unsafe { std::slice::from_raw_parts((&p as *const RadSampleParams) as *const u8, sz) };
        let off = (r as usize) * sz;
        out[off..off + sz].copy_from_slice(src);
    }
}

fn draw_history(rows: i64, w: i64, range: i64, seed: u64, v: &mut [f32]) {
    for r in 0..rows {
        let mut s = row_stream(seed, r);
        let mut ids = [0i64; 16];
        for x in &mut ids {
            *x = below(&mut s, range);
        }
        let row = &mut v[(r * w) as usize..((r + 1) * w) as usize];
        let mut i = 0i64;
        while i < w {
            if i >= 4 && below(&mut s, 5) < 4 {
                let src = below(&mut s, i - 2);
                let len = 3 + below(&mut s, 10);
                for t in 0..len {
                    if i >= w {
                        break;
                    }
                    row[i as usize] = row[(src + t) as usize];
                    i += 1;
                }
                if i < w {
                    let pick = below(&mut s, 16) as usize;
                    row[i as usize] = ids[pick] as f32;
                    i += 1;
                }
            } else {
                let len = 1 + below(&mut s, 3);
                for _ in 0..len {
                    if i >= w {
                        break;
                    }
                    let pick = below(&mut s, 16) as usize;
                    row[i as usize] = ids[pick] as f32;
                    i += 1;
                }
            }
        }
        let p = 2 + below(&mut s, 3);
        if w >= 8 * p {
            for j in (w - 3 * p)..w {
                row[j as usize] = row[(j - p) as usize];
            }
        }
    }
}

pub fn weight_seed(d: &KfOperand, k: usize) -> u64 {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ ((k as u64) + 1) ^ ((d.dtype as u64) << 17);
    for &x in &d.shape {
        s ^= x as u64;
        s = splitmix64(&mut s);
    }
    splitmix64(&mut s)
}

pub fn table_entry(d: &KfOperand) -> KfOperand {
    let mut one = d.clone();
    one.role = RAD_OPD_WEIGHT;
    if !d.shape.is_empty() {
        one.shape = d.shape[1..].to_vec();
    }
    one
}

fn codebook_entries(e: &RadEncoding) -> i64 {
    if let Some(gi) = e.find("grid") {
        return e.plane[gi].extent[0];
    }
    if let Some(ti) = e.find("table") {
        return e.plane[ti].extent[1];
    }
    0
}

fn draw_plane(
    e: &RadEncoding,
    p_idx: usize,
    rows: i64,
    cols: i64,
    rb: i64,
    seed: u64,
    out: &mut [u8],
) {
    let p = &e.plane[p_idx];
    let n = rows * cols;
    let mut s = seed;
    if p.role_str() == "t.perm" {
        for r in 0..rows {
            let mut v: Vec<i64> = (0..cols).collect();
            for j in (1..cols as usize).rev() {
                let k = (splitmix64(&mut s) % ((j + 1) as u64)) as usize;
                v.swap(j, k);
            }
            let row_slice = &mut out[(r * rb) as usize..((r + 1) * rb) as usize];
            for (j, &val) in v.iter().enumerate() {
                rad_store_f32(row_slice, p.dtype, j, val as f32);
            }
        }
        return;
    }
    let (pb, _) = rad_dtype_packed_int(p.dtype);
    let ints = pb != 0
        || matches!(
            p.dtype,
            RAD_I8 | RAD_U8 | RAD_I16 | RAD_U16 | RAD_I32 | RAD_U32
        );
    let codes = p.role_str() == "codes";
    let minifloat = matches!(p.dtype, RAD_FP4E2M1 | RAD_FP6E2M3 | RAD_FP6E3M2);
    if ints || minifloat {
        let bits = rad_dtype_bits(p.dtype);
        let mut range = if bits >= 16 { 1u64 << 12 } else { 1u64 << bits };
        let entries = if codes { codebook_entries(e) } else { 0 };
        if entries > 0 && (entries as u64) < range {
            range = entries as u64;
        }
        let neg = matches!(p.dtype, RAD_I8 | RAD_I16 | RAD_I32);
        for r in 0..rows {
            let row_slice = &mut out[(r * rb) as usize..((r + 1) * rb) as usize];
            for j in 0..cols as usize {
                let c = (splitmix64(&mut s) % range) as u32;
                if pb != 0 || minifloat {
                    rad_store_bits(row_slice, bits as usize, j, c);
                } else {
                    let v = if neg {
                        ((c as i64) - ((range / 2) as i64)) as f32
                    } else {
                        c as f32
                    };
                    rad_store_f32(row_slice, p.dtype, j, v);
                }
            }
        }
        return;
    }
    if p.dtype == RAD_E8M0 {
        for r in 0..rows {
            for j in 0..cols {
                out[(r * rb + j) as usize] = (123 + splitmix64(&mut s) % 9) as u8;
            }
        }
        return;
    }
    let mut f = vec![0.0f32; n as usize];
    fill_normal(&mut f, seed, 1.0);
    let role = p.role_str();
    let mag = role_in_chain(role, "scale") || role == "t.scale";
    let chunk = (RAD_FILL_BLOCK / cols.max(1)).max(1);
    let nb = (rows + chunk - 1) / chunk;
    let out_addr = out.as_mut_ptr() as usize;
    let f_addr = f.as_ptr() as usize;
    let dtype = p.dtype;
    for_blocks(nb, move |b| {
        let r0 = b * chunk;
        let r1 = rows.min((b + 1) * chunk);
        for r in r0..r1 {
            // SAFETY: Disjoint row `[r*rb .. (r+1)*rb)` per `r`.
            let row_slice = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut u8).add((r * rb) as usize), rb as usize)
            };
            // SAFETY: `f` covers `rows * cols` elements.
            let f_row = unsafe {
                std::slice::from_raw_parts((f_addr as *const f32).add((r * cols) as usize), cols as usize)
            };
            for j in 0..cols as usize {
                let mut v = f_row[j];
                if mag {
                    v = 0.25 + v.abs();
                }
                rad_store_f32(row_slice, dtype, j, v);
            }
        }
    });
}

pub fn draw_planes(d: &KfOperand, seed: u64) -> Vec<Vec<u8>> {
    let mut out = vec![Vec::new(); d.sel.len()];
    for k in 0..d.sel.len() {
        let p_idx = d.sel[k] as usize;
        let rows = d.sel_rows[k];
        let cols = d.sel_cols[k];
        let rb = rad_dtype_bytes(d.enc.plane[p_idx].dtype, cols);
        let mut buf = vec![0u8; (rows * rb) as usize];
        let mut ps = seed ^ 0xA24B_AED4_963E_E407u64.wrapping_mul((d.sel[k] + 1) as u64);
        let ps = splitmix64(&mut ps);
        draw_plane(&d.enc, p_idx, rows, cols, rb, ps, &mut buf);
        out[k] = buf;
    }
    out
}

pub fn draw_entry_planes(d: &KfOperand, k: usize, e: i64) -> Vec<Vec<u8>> {
    let mut es = weight_seed(d, k) ^ 0xC2B2_AE3D_27D4_EB4Fu64.wrapping_mul((e + 1) as u64);
    let seed = splitmix64(&mut es);
    draw_planes(&table_entry(d), seed)
}

pub fn vocab_rows(opd: &[KfOperand]) -> i64 {
    let mut v = 0i64;
    for d in opd {
        if let Some(&s0) = d.shape.first() {
            if s0 > v {
                v = s0;
            }
        }
    }
    v
}

pub fn draw_plain_operand(
    opd: &[KfOperand],
    k: usize,
    m: i64,
    vrows: i64,
    mut seed: u64,
    out: &mut Vec<u8>,
) {
    let d = &opd[k];
    let mut n: i64 = 1;
    for &x in &d.shape {
        n *= x;
    }
    let bytes = rad_dtype_bytes(d.dtype, n).max(0) as usize;
    out.clear();
    out.resize(bytes, 0);
    if n <= 0 || d.absent || out.is_empty() {
        return;
    }
    if d.role != RAD_OPD_IN
        && d.role != RAD_OPD_INOUT
        && d.role != RAD_OPD_WEIGHT
        && d.role != RAD_OPD_WTAB
    {
        return;
    }
    if d.undrawn {
        return;
    }
    let weightish = d.role == RAD_OPD_WEIGHT || d.role == RAD_OPD_WTAB;
    if weightish {
        seed = weight_seed(d, k);
    }
    if !weightish && !d.is_index && d.fill == KF_FILL_SAMPLE_PARAMS {
        let rows = (out.len() / std::mem::size_of::<RadSampleParams>()) as i64;
        draw_sample_params(d, seed, rows, out);
        return;
    }
    let plain = (weightish && !d.is_index) || (!d.is_index && d.fill == KF_FILL_NORMAL);
    if plain {
        let sigma = if weightish { 0.02f32 } else { 1.0f32 };
        let nb = (n + RAD_FILL_BLOCK - 1) / RAD_FILL_BLOCK;
        let dst_addr = out.as_mut_ptr() as usize;
        let dtype = d.dtype;
        for_blocks(nb, move |b| {
            let lo = b * RAD_FILL_BLOCK;
            let len = RAD_FILL_BLOCK.min(n - lo) as usize;
            let mut blk = vec![0.0f32; len];
            fill_normal_block(&mut blk, seed, b, sigma);
            let byte_off = rad_dtype_bytes(dtype, lo) as usize;
            let byte_len = rad_dtype_bytes(dtype, len as i64) as usize;
            // SAFETY: Blocks align on `RAD_FILL_BLOCK` (65536), which is a multiple of 8 bytes,
            // so `byte_off..byte_off+byte_len` is disjoint across blocks.
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut((dst_addr as *mut u8).add(byte_off), byte_len)
            };
            narrow(&blk, dtype, len, dst_slice);
        });
        return;
    }

    let mut tmp = vec![0.0f32; n as usize];
    if d.is_index && d.idx_prefix {
        let buckets = if n > 1 { n - 1 } else { 1 };
        let t = if d.idx_max > 0 { d.idx_max - 1 } else { 0 };
        let mut cnt = vec![0i64; buckets as usize];
        let mut s2 = seed;
        for _ in 0..t {
            let idx = (splitmix64(&mut s2) % (buckets as u64)) as usize;
            cnt[idx] += 1;
        }
        let mut acc = 0i64;
        for i in 1..n as usize {
            acc += cnt[i - 1];
            tmp[i] = acc as f32;
        }
    } else if d.is_index && d.idx_cu {
        let s = if n > 1 { n - 1 } else { 1 };
        for i in 0..n {
            tmp[i as usize] = ((i * m) / s) as f32;
        }
    } else if d.is_index && d.idx_const >= 0 {
        for x in &mut tmp {
            *x = d.idx_const as f32;
        }
    } else if d.is_index && d.idx_unique {
        let mut s2 = seed;
        let range = if d.idx_max > 0 { d.idx_max } else { n };
        let mut pool: Vec<i32> = (0..range as i32).collect();
        let lim = n.min(range) as usize;
        for i in 0..lim {
            let j = i + (splitmix64(&mut s2) % ((range as usize - i) as u64)) as usize;
            pool.swap(i, j);
            tmp[i] = pool[i] as f32;
        }
        for i in lim..n as usize {
            tmp[i] = -1.0;
        }
    } else if d.is_index {
        let mut rows = if vrows > 0 { vrows } else { 32000 };
        if k > 0 && !opd[k - 1].shape.is_empty() {
            rows = opd[k - 1].shape[0];
        }
        if d.idx_max > 0 {
            rows = d.idx_max;
        }
        if rows <= 0 {
            rows = 1;
        }
        if d.idx_history {
            let w = d.shape.last().copied().unwrap_or(n);
            draw_history(n / w, w, rows, seed, &mut tmp);
        } else {
            let mut s2 = seed;
            for x in &mut tmp {
                *x = (splitmix64(&mut s2) % (rows as u64)) as f32;
            }
        }
    } else {
        fill_normal(&mut tmp, seed, 1.0);
        if d.fill == KF_FILL_SIGMOID {
            for x in &mut tmp {
                *x = (1.0 / (1.0 + (-(*x as f64)).exp())) as f32;
            }
        } else if d.fill == KF_FILL_TRI_LOWER {
            let ch = if d.fill_chunk > 0 { d.fill_chunk } else { 1 };
            let heads = if d.shape.len() >= 3 { d.shape[1] } else { 1 };
            let rows = if heads * ch != 0 { n / (heads * ch) } else { n };
            for t in 0..rows {
                for h in 0..heads {
                    for j in 0..ch {
                        let i = ((t * heads + h) * ch + j) as usize;
                        let diag = t % ch;
                        if j > diag {
                            tmp[i] = 0.0;
                        } else if j == diag {
                            tmp[i] = 1.0;
                        } else {
                            tmp[i] *= 0.25;
                        }
                    }
                }
            }
        } else if d.fill == KF_FILL_GATE_CUMSUM {
            let heads = if d.shape.len() >= 2 {
                *d.shape.last().unwrap()
            } else {
                1
            };
            let rows = if heads > 0 { n / heads } else { n };
            let ch = if d.fill_chunk > 0 { d.fill_chunk } else { rows };
            for h in 0..heads {
                let mut acc = 0.0f32;
                for t in 0..rows {
                    if t % ch == 0 {
                        acc = 0.0;
                    }
                    let idx = (t * heads + h) as usize;
                    acc -= ((tmp[idx] as f64).exp().ln_1p()) as f32;
                    tmp[idx] = acc;
                }
            }
        } else if d.fill == KF_FILL_UNIT_ROW {
            let w = d.shape.last().copied().unwrap_or(n);
            if w > 0 {
                let wu = w as usize;
                let mut r = 0usize;
                while r + wu <= n as usize {
                    let mut ss = 0.0f64;
                    for i in 0..wu {
                        let v = tmp[r + i] as f64;
                        ss += v * v;
                    }
                    let inv = if ss > 0.0 {
                        (1.0 / ss.sqrt()) as f32
                    } else {
                        0.0
                    };
                    for i in 0..wu {
                        tmp[r + i] *= inv;
                    }
                    r += wu;
                }
            }
        }
    }
    narrow(&tmp, d.dtype, n as usize, out);
}

// ---- FFI bridge structs and callbacks ----

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustKfParamView {
    pub key: *const u8,
    pub key_len: usize,
    pub kind: i32,
    pub i: i64,
    pub d: f64,
    pub s: *const u8,
    pub s_len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustKfOperandView {
    pub role: i32,
    pub dtype: u32,
    pub shape: *const i64,
    pub rank: usize,
    pub absent: bool,
    pub fill: i32,
    pub is_index: bool,
    pub idx_unique: bool,
    pub idx_cu: bool,
    pub idx_prefix: bool,
    pub idx_history: bool,
    pub idx_max: i64,
    pub idx_const: i64,
    pub fill_chunk: i64,
    pub undrawn: bool,
    pub has_enc: bool,
    pub enc: RadEncoding,
    pub sel: *const i32,
    pub sel_rows: *const i64,
    pub sel_cols: *const i64,
    pub n_sel: usize,
    pub have_ref: bool,
    pub ref_n: i64,
    pub ref_sumsq: f64,
    pub ref_nonfinite: i64,
    pub sample: *const f32,
    pub n_sample: usize,
    pub sketch: *const f64,
    pub n_sketch: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustKfCaseView {
    pub op: *const u8,
    pub op_len: usize,
    pub params: *const RadRustKfParamView,
    pub n_params: usize,
    pub opd: *const RadRustKfOperandView,
    pub n_opd: usize,
    pub seed: u64,
    pub m: i64,
    pub band: *const u8,
    pub band_len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustKfFileView {
    pub version: u32,
    pub source: *const u8,
    pub source_len: usize,
    pub oracle: *const u8,
    pub oracle_len: usize,
    pub recorded: *const u8,
    pub recorded_len: usize,
    pub cases: *const RadRustKfCaseView,
    pub n_cases: usize,
}

pub unsafe fn view_to_operand(v: &RadRustKfOperandView) -> KfOperand {
    let shape = if v.shape.is_null() || v.rank == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(v.shape, v.rank).to_vec()
    };
    let sel = if v.sel.is_null() || v.n_sel == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(v.sel, v.n_sel).to_vec()
    };
    let sel_rows = if v.sel_rows.is_null() || v.n_sel == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(v.sel_rows, v.n_sel).to_vec()
    };
    let sel_cols = if v.sel_cols.is_null() || v.n_sel == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(v.sel_cols, v.n_sel).to_vec()
    };
    let sample = if v.sample.is_null() || v.n_sample == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(v.sample, v.n_sample).to_vec()
    };
    let sketch = if v.sketch.is_null() || v.n_sketch == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(v.sketch, v.n_sketch).to_vec()
    };
    KfOperand {
        role: v.role,
        dtype: v.dtype,
        shape,
        absent: v.absent,
        fill: v.fill,
        is_index: v.is_index,
        idx_unique: v.idx_unique,
        idx_cu: v.idx_cu,
        idx_prefix: v.idx_prefix,
        idx_history: v.idx_history,
        idx_max: v.idx_max,
        idx_const: v.idx_const,
        fill_chunk: v.fill_chunk,
        undrawn: v.undrawn,
        has_enc: v.has_enc,
        enc: v.enc,
        sel,
        sel_rows,
        sel_cols,
        have_ref: v.have_ref,
        ref_n: v.ref_n,
        ref_sumsq: v.ref_sumsq,
        ref_nonfinite: v.ref_nonfinite,
        sample,
        sketch,
    }
}

pub type RadRustKfLoadMetaCb = Option<
    extern "C" fn(
        ctx: *mut c_void,
        version: u32,
        source: *const u8,
        source_len: usize,
        oracle: *const u8,
        oracle_len: usize,
        recorded: *const u8,
        recorded_len: usize,
        n_cases: usize,
    ),
>;

pub type RadRustKfLoadCaseCb = Option<
    extern "C" fn(
        ctx: *mut c_void,
        op: *const u8,
        op_len: usize,
        seed: u64,
        m: i64,
        band: *const u8,
        band_len: usize,
        n_params: usize,
        n_opd: usize,
    ) -> *mut c_void,
>;

pub type RadRustKfLoadParamCb = Option<
    extern "C" fn(
        case_ctx: *mut c_void,
        key: *const u8,
        key_len: usize,
        kind: i32,
        i: i64,
        d: f64,
        s: *const u8,
        s_len: usize,
    ),
>;

pub type RadRustKfLoadOpdCb =
    Option<extern "C" fn(case_ctx: *mut c_void, opd: *const RadRustKfOperandView)>;

pub type RadRustKfPlanesLogicalFn = Option<
    extern "C" fn(
        ctx: *mut c_void,
        enc: *const RadEncoding,
        sel: *const i32,
        n_sel: i32,
        rows: *const i64,
        cols: *const i64,
        data: *const *const u8,
        dt: u32,
        n: i64,
        out: *mut u8,
        why: *mut u8,
        why_cap: usize,
    ) -> i32,
>;

#[no_mangle]
pub extern "C" fn rad_rust_kf_operand_seed(case_seed: u64, k: i32) -> u64 {
    operand_seed(case_seed, k)
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_sample_positions(
    seed: u64,
    n: i64,
    on_pos: Option<extern "C" fn(*mut c_void, *const i64, usize)>,
    ctx: *mut c_void,
) {
    let pos = sample_positions(seed, n);
    if let Some(cb) = on_pos {
        cb(ctx, pos.as_ptr(), pos.len());
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_reduce(
    v: *const f32,
    n: i64,
    seed: u64,
    out_sumsq: *mut f64,
    out_nonfinite: *mut i64,
    on_sample: Option<extern "C" fn(*mut c_void, *const f32, usize)>,
    ctx: *mut c_void,
) {
    let slice = if v.is_null() || n <= 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `v` has `n` elements.
        unsafe { std::slice::from_raw_parts(v, n as usize) }
    };
    let (ss, nf, sample) = reduce(slice, seed);
    if !out_sumsq.is_null() {
        // SAFETY: Valid pointer checked above.
        unsafe { *out_sumsq = ss };
    }
    if !out_nonfinite.is_null() {
        // SAFETY: Valid pointer checked above.
        unsafe { *out_nonfinite = nf };
    }
    if let Some(cb) = on_sample {
        cb(ctx, sample.as_ptr(), sample.len());
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_sketch(
    v: *const f32,
    n: i64,
    seed: u64,
    on_sketch: Option<extern "C" fn(*mut c_void, *const f64, usize)>,
    ctx: *mut c_void,
) {
    let slice = if v.is_null() || n <= 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `v` has `n` elements.
        unsafe { std::slice::from_raw_parts(v, n as usize) }
    };
    let sk = sketch(slice, seed);
    if let Some(cb) = on_sketch {
        cb(ctx, sk.as_ptr(), sk.len());
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_save(path: *const c_char, file: *const RadRustKfFileView) -> i32 {
    if path.is_null() || file.is_null() {
        return RAD_E_IO;
    }
    // SAFETY: Caller guarantees valid view pointers for the call duration.
    let fv = unsafe { &*file };
    let cases_view = if fv.cases.is_null() || fv.n_cases == 0 {
        &[]
    } else {
        // SAFETY: `fv.n_cases` elements valid.
        unsafe { std::slice::from_raw_parts(fv.cases, fv.n_cases) }
    };
    let mut kf = Kfixture {
        version: fv.version,
        source: bytes_to_str(fv.source, fv.source_len).to_owned(),
        oracle: bytes_to_str(fv.oracle, fv.oracle_len).to_owned(),
        recorded: bytes_to_str(fv.recorded, fv.recorded_len).to_owned(),
        cases: Vec::with_capacity(cases_view.len()),
    };
    for cv in cases_view {
        let p_slice = if cv.params.is_null() || cv.n_params == 0 {
            &[]
        } else {
            // SAFETY: `cv.n_params` valid.
            unsafe { std::slice::from_raw_parts(cv.params, cv.n_params) }
        };
        let o_slice = if cv.opd.is_null() || cv.n_opd == 0 {
            &[]
        } else {
            // SAFETY: `cv.n_opd` valid.
            unsafe { std::slice::from_raw_parts(cv.opd, cv.n_opd) }
        };
        let params = p_slice
            .iter()
            .map(|p| KfParam {
                key: bytes_to_str(p.key, p.key_len).to_owned(),
                kind: p.kind,
                i: p.i,
                d: p.d,
                s: bytes_to_str(p.s, p.s_len).to_owned(),
            })
            .collect();
        // SAFETY: Operand views point to valid C++ buffers for the call.
        let opd = o_slice.iter().map(|o| unsafe { view_to_operand(o) }).collect();
        kf.cases.push(KfCase {
            op: bytes_to_str(cv.op, cv.op_len).to_owned(),
            params,
            opd,
            seed: cv.seed,
            m: cv.m,
            band: bytes_to_str(cv.band, cv.band_len).to_owned(),
        });
    }
    kf.save(Path::new(cstr_to_str(path)))
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_load(
    path: *const c_char,
    on_meta: RadRustKfLoadMetaCb,
    on_case: RadRustKfLoadCaseCb,
    on_param: RadRustKfLoadParamCb,
    on_opd: RadRustKfLoadOpdCb,
    ctx: *mut c_void,
) -> i32 {
    if path.is_null() {
        return RAD_E_NOTFOUND;
    }
    let mut kf = Kfixture::default();
    let rc = kf.load(Path::new(cstr_to_str(path)));
    if rc != RAD_OK {
        return rc;
    }
    if let Some(cb) = on_meta {
        cb(
            ctx,
            kf.version,
            kf.source.as_ptr(),
            kf.source.len(),
            kf.oracle.as_ptr(),
            kf.oracle.len(),
            kf.recorded.as_ptr(),
            kf.recorded.len(),
            kf.cases.len(),
        );
    }
    for c in &kf.cases {
        let case_ctx = if let Some(cb) = on_case {
            cb(
                ctx,
                c.op.as_ptr(),
                c.op.len(),
                c.seed,
                c.m,
                c.band.as_ptr(),
                c.band.len(),
                c.params.len(),
                c.opd.len(),
            )
        } else {
            std::ptr::null_mut()
        };
        if let Some(pcb) = on_param {
            for p in &c.params {
                pcb(
                    case_ctx,
                    p.key.as_ptr(),
                    p.key.len(),
                    p.kind,
                    p.i,
                    p.d,
                    p.s.as_ptr(),
                    p.s.len(),
                );
            }
        }
        if let Some(ocb) = on_opd {
            for o in &c.opd {
                let ov = RadRustKfOperandView {
                    role: o.role,
                    dtype: o.dtype,
                    shape: o.shape.as_ptr(),
                    rank: o.shape.len(),
                    absent: o.absent,
                    fill: o.fill,
                    is_index: o.is_index,
                    idx_unique: o.idx_unique,
                    idx_cu: o.idx_cu,
                    idx_prefix: o.idx_prefix,
                    idx_history: o.idx_history,
                    idx_max: o.idx_max,
                    idx_const: o.idx_const,
                    fill_chunk: o.fill_chunk,
                    undrawn: o.undrawn,
                    has_enc: o.has_enc,
                    enc: o.enc,
                    sel: o.sel.as_ptr(),
                    sel_rows: o.sel_rows.as_ptr(),
                    sel_cols: o.sel_cols.as_ptr(),
                    n_sel: o.sel.len(),
                    have_ref: o.have_ref,
                    ref_n: o.ref_n,
                    ref_sumsq: o.ref_sumsq,
                    ref_nonfinite: o.ref_nonfinite,
                    sample: o.sample.as_ptr(),
                    n_sample: o.sample.len(),
                    sketch: o.sketch.as_ptr(),
                    n_sketch: o.sketch.len(),
                };
                ocb(case_ctx, &ov);
            }
        }
    }
    RAD_OK
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_weight_seed(opd: *const RadRustKfOperandView, k: usize) -> u64 {
    if opd.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid operand view.
    let o = unsafe { view_to_operand(&*opd) };
    weight_seed(&o, k)
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_vocab_rows(opd: *const RadRustKfOperandView, n_opd: usize) -> i64 {
    if opd.is_null() || n_opd == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `n_opd` valid operand views.
    let slice = unsafe { std::slice::from_raw_parts(opd, n_opd) };
    let mut v = 0i64;
    for o in slice {
        if o.rank > 0 && !o.shape.is_null() {
            // SAFETY: `o.rank > 0` guarantees `o.shape[0]` is readable.
            let s0 = unsafe { *o.shape };
            if s0 > v {
                v = s0;
            }
        }
    }
    v
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_draw_planes(
    opd: *const RadRustKfOperandView,
    seed: u64,
    on_plane: Option<extern "C" fn(*mut c_void, usize, *const u8, usize)>,
    ctx: *mut c_void,
) {
    if opd.is_null() {
        return;
    }
    // SAFETY: Valid pointer.
    let o = unsafe { view_to_operand(&*opd) };
    let planes = draw_planes(&o, seed);
    if let Some(cb) = on_plane {
        for (i, p) in planes.iter().enumerate() {
            cb(ctx, i, p.as_ptr(), p.len());
        }
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_draw_entry_planes(
    opd: *const RadRustKfOperandView,
    k: usize,
    e: i64,
    on_plane: Option<extern "C" fn(*mut c_void, usize, *const u8, usize)>,
    ctx: *mut c_void,
) {
    if opd.is_null() {
        return;
    }
    // SAFETY: Valid pointer.
    let o = unsafe { view_to_operand(&*opd) };
    let planes = draw_entry_planes(&o, k, e);
    if let Some(cb) = on_plane {
        for (i, p) in planes.iter().enumerate() {
            cb(ctx, i, p.as_ptr(), p.len());
        }
    }
}

pub fn draw_table(
    d: &KfOperand,
    k: usize,
    logical_fn: RadRustKfPlanesLogicalFn,
    logical_ctx: *mut c_void,
) -> Result<Vec<u8>, (i32, String)> {
    if !d.has_enc || d.shape.len() < 2 || d.shape[0] <= 0 {
        return Err((
            RAD_E_SHAPE,
            "a weight table needs an encoding and a leading expert dimension".to_owned(),
        ));
    }
    let ne = d.shape[0];
    let one = table_entry(d);
    let mut numel: i64 = 1;
    for &x in &one.shape {
        numel *= x;
    }
    let per = rad_dtype_bytes(d.dtype, numel);
    if per <= 0 {
        return Err((RAD_E_DTYPE, "a dtype the core cannot size".to_owned()));
    }
    let per_u = per as usize;
    let mut out = vec![0u8; per_u * (ne as usize)];
    let Some(lfn) = logical_fn else {
        return Err((RAD_E_SHAPE, "no logical decoder".to_owned()));
    };
    let mut logical = vec![0u8; per_u];
    for e in 0..ne {
        let pl = draw_entry_planes(d, k, e);
        let ptrs: Vec<*const u8> = pl.iter().map(|v| v.as_ptr()).collect();
        let mut why_buf = [0u8; 512];
        let rc = lfn(
            logical_ctx,
            &one.enc,
            one.sel.as_ptr(),
            one.sel.len() as i32,
            one.sel_rows.as_ptr(),
            one.sel_cols.as_ptr(),
            ptrs.as_ptr(),
            one.dtype,
            numel,
            logical.as_mut_ptr(),
            why_buf.as_mut_ptr(),
            why_buf.len(),
        );
        if rc != RAD_OK {
            let end = why_buf.iter().position(|&b| b == 0).unwrap_or(why_buf.len());
            let w = String::from_utf8_lossy(&why_buf[..end]).into_owned();
            return Err((rc, w));
        }
        let off = (e as usize) * per_u;
        out[off..off + per_u].copy_from_slice(&logical);
    }
    Ok(out)
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_draw_table(
    opd: *const RadRustKfOperandView,
    k: usize,
    logical_fn: RadRustKfPlanesLogicalFn,
    logical_ctx: *mut c_void,
    on_bytes: Option<extern "C" fn(*mut c_void, *const u8, usize)>,
    out_ctx: *mut c_void,
    why: *mut u8,
    why_cap: usize,
) -> i32 {
    if opd.is_null() {
        return RAD_E_SHAPE;
    }
    // SAFETY: Caller guarantees valid view.
    let o = unsafe { view_to_operand(&*opd) };
    match draw_table(&o, k, logical_fn, logical_ctx) {
        Ok(bytes) => {
            if let Some(cb) = on_bytes {
                cb(out_ctx, bytes.as_ptr(), bytes.len());
            }
            RAD_OK
        }
        Err((rc, w)) => {
            write_err(why, why_cap, &w);
            rc
        }
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_kf_draw(
    opd: *const RadRustKfOperandView,
    n_opd: usize,
    k: usize,
    m: i64,
    vocab_rows_val: i64,
    seed: u64,
    logical_fn: RadRustKfPlanesLogicalFn,
    logical_ctx: *mut c_void,
    on_bytes: Option<extern "C" fn(*mut c_void, *const u8, usize)>,
    out_ctx: *mut c_void,
) {
    if opd.is_null() || k >= n_opd {
        return;
    }
    // SAFETY: Caller guarantees `n_opd` valid operand views.
    let slice = unsafe { std::slice::from_raw_parts(opd, n_opd) };
    let ops: Vec<KfOperand> = slice.iter().map(|o| unsafe { view_to_operand(o) }).collect();
    let d = &ops[k];
    if d.role == RAD_OPD_WTAB && d.has_enc && !d.absent && !d.undrawn {
        let mut n: i64 = 1;
        for &x in &d.shape {
            n *= x;
        }
        let bytes = rad_dtype_bytes(d.dtype, n).max(0) as usize;
        if n > 0 && bytes > 0 {
            let out = match draw_table(d, k, logical_fn, logical_ctx) {
                Ok(b) => b,
                Err(_) => vec![0u8; bytes],
            };
            if let Some(cb) = on_bytes {
                cb(out_ctx, out.as_ptr(), out.len());
            }
            return;
        }
    }
    let mut out = Vec::new();
    draw_plain_operand(&ops, k, m, vocab_rows_val, seed, &mut out);
    if let Some(cb) = on_bytes {
        cb(out_ctx, out.as_ptr(), out.len());
    }
}
