//! Safe bounds-checked `.rad` container reader and validator (`abi/rad_format.h` &
//! `core/format/radfile.{h,cpp}`).

use std::collections::{HashMap, HashSet};
use std::ffi::{c_void, CStr};
use std::fs::File;
use std::os::raw::c_char;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use rad_core::{RAD_E_FORMAT, RAD_E_INVAL, RAD_E_IO, RAD_OK};

use crate::dtype::{rad_dtype_bits, RAD_KV_F64, RAD_MAX_RANK, RAD_P_INT, RAD_P_STR};
use crate::encoding::{RadEncPlane, RadEncoding, RAD_ENC_MAX_PLANES, RAD_ENC_STR, RAD_PLANE_TABLE};

pub const RAD_MAGIC: u32 = 0x3144_4152; // "RAD1" LE
pub const RAD_FORMAT_VER: u32 = 2;

pub const RAD_ALIGN_POOL: u64 = 2 * 1024 * 1024;
pub const RAD_ALIGN_UNIT: u64 = 4096;
pub const RAD_ALIGN_SUB: u64 = 256;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RadFileHeader {
    pub magic: u32,
    pub version: u32,
    pub file_bytes: u64,
    pub arch_id: u64,
    pub model_name: u64,
    pub quant: u64,
    pub recipe: u64,
    pub created_by: u64,
    pub str_off: u64,
    pub str_bytes: u64,
    pub meta_off: u64,
    pub meta_count: u64,
    pub dir_off: u64,
    pub dir_count: u64,
    pub plane_off: u64,
    pub plane_count: u64,
    pub enc_off: u64,
    pub enc_count: u64,
    pub vocab_off: u64,
    pub vocab_bytes: u64,
    pub prof_off: u64,
    pub prof_count: u64,
    pub data_off: u64,
    pub data_bytes: u64,
    pub aux_vocab_off: u64,
    pub aux_vocab_bytes: u64,
    pub reserved: [u64; 6],
}

impl RadFileHeader {
    pub const SIZE: usize = 248;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadFileKV {
    pub key: u64,
    pub kv_type: u32,
    pub pad: u32,
    pub val_bits: u64,
}

impl RadFileKV {
    pub const SIZE: usize = 24;
    pub const ALIGN: u64 = 8;

    pub fn as_i64(&self) -> i64 {
        self.val_bits as i64
    }

    pub fn as_f64(&self) -> f64 {
        f64::from_bits(self.val_bits)
    }

    pub fn as_stroff(&self) -> u64 {
        self.val_bits
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadFileEntry {
    pub name: u64,
    pub quantizer: u64,
    pub options: u64,
    pub enc: u32,
    pub rank: u32,
    pub shape: [i64; RAD_MAX_RANK],
    pub layer: i32,
    pub expert: i32,
    pub slot: i32,
    pub n_planes: u32,
    pub plane_first: u64,
    pub offset: u64,
    pub bytes: u64,
    pub reserved: [u64; 2],
}

impl RadFileEntry {
    pub const SIZE: usize = 136;
    pub const ALIGN: u64 = 8;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadFilePlane {
    pub offset: u64,
    pub bytes: u64,
}

impl RadFilePlane {
    pub const SIZE: usize = 16;
    pub const ALIGN: u64 = 8;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadFileProfile {
    pub layer: i32,
    pub expert: i32,
    pub share: f32,
    pub reserved: f32,
}

impl RadFileProfile {
    pub const SIZE: usize = 16;
    pub const ALIGN: u64 = 4;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadVocabHeader {
    pub kind: u32,
    pub n_tokens: u32,
    pub n_merges: u32,
    pub n_steps: u32,
    pub tok_text_off: u64,
    pub tok_score_off: u64,
    pub tok_type_off: u64,
    pub merge_off: u64,
    pub step_off: u64,
    pub bos: i32,
    pub eos: i32,
    pub eot: i32,
    pub pad_id: i32,
    pub unk: i32,
    pub sep: i32,
    pub add_bos: u32,
    pub add_eos: u32,
    pub chat_template: u64,
    pub flags: u64,
    pub reserved: [u64; 3],
}

impl RadVocabHeader {
    pub const SIZE: usize = 128;
    pub const ALIGN: u64 = 8;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadVocabStep {
    pub kind: u32,
    pub flags: u32,
    pub arg0: u64,
    pub arg1: u64,
    pub iarg: i64,
}

impl RadVocabStep {
    pub const SIZE: usize = 32;
    pub const ALIGN: u64 = 8;
}

const RAD_ENC_ALIGN: u64 = 8;

/// Verified fixed-stride expert group for a single MoE layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertGroup {
    pub layer: i32,
    pub n_expert: i32,
    pub n_slot: i32,
    pub first_index: usize,
    pub base: u64,
    pub stride: u64,
    pub unit_bytes: u64,
    pub slot_off: [u64; 8],
    pub slot_bytes: [u64; 8],
}

enum Backing {
    Mmap { mmap: Mmap, file: File },
    Owned(Vec<u8>),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Backing::Mmap { mmap, .. } => mmap.as_ref(),
            Backing::Owned(v) => v.as_slice(),
        }
    }
}

#[inline]
fn u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn i32_le(b: &[u8], off: usize) -> i32 {
    u32_le(b, off) as i32
}

#[inline]
fn u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn i64_le(b: &[u8], off: usize) -> i64 {
    u64_le(b, off) as i64
}

fn parse_header(b: &[u8]) -> RadFileHeader {
    let mut reserved = [0u64; 6];
    for (i, slot) in reserved.iter_mut().enumerate() {
        *slot = u64_le(b, 200 + i * 8);
    }
    RadFileHeader {
        magic: u32_le(b, 0),
        version: u32_le(b, 4),
        file_bytes: u64_le(b, 8),
        arch_id: u64_le(b, 16),
        model_name: u64_le(b, 24),
        quant: u64_le(b, 32),
        recipe: u64_le(b, 40),
        created_by: u64_le(b, 48),
        str_off: u64_le(b, 56),
        str_bytes: u64_le(b, 64),
        meta_off: u64_le(b, 72),
        meta_count: u64_le(b, 80),
        dir_off: u64_le(b, 88),
        dir_count: u64_le(b, 96),
        plane_off: u64_le(b, 104),
        plane_count: u64_le(b, 112),
        enc_off: u64_le(b, 120),
        enc_count: u64_le(b, 128),
        vocab_off: u64_le(b, 136),
        vocab_bytes: u64_le(b, 144),
        prof_off: u64_le(b, 152),
        prof_count: u64_le(b, 160),
        data_off: u64_le(b, 168),
        data_bytes: u64_le(b, 176),
        aux_vocab_off: u64_le(b, 184),
        aux_vocab_bytes: u64_le(b, 192),
        reserved,
    }
}

const RAD_ENC_PLANE_SIZE: usize = 64;
const RAD_ENC_TOTAL_SIZE: usize = 56 + RAD_ENC_MAX_PLANES * RAD_ENC_PLANE_SIZE; // 568 bytes

fn parse_encoding_exact(b: &[u8]) -> RadEncoding {
    let mut enc = RadEncoding::default();
    enc.scheme.copy_from_slice(&b[0..RAD_ENC_STR]);
    enc.transform.copy_from_slice(&b[RAD_ENC_STR..RAD_ENC_STR * 2]);
    enc.n_planes = i32_le(b, 48);
    enc.reserved = i32_le(b, 52);
    for i in 0..RAD_ENC_MAX_PLANES {
        let base = 56 + i * RAD_ENC_PLANE_SIZE;
        let mut p = RadEncPlane::default();
        p.role.copy_from_slice(&b[base..base + RAD_ENC_STR]);
        p.dtype = u32_le(b, base + 24);
        p.kind = u32_le(b, base + 28);
        p.block = [i64_le(b, base + 32), i64_le(b, base + 40)];
        p.extent = [i64_le(b, base + 48), i64_le(b, base + 56)];
        enc.plane[i] = p;
    }
    enc
}

fn parse_vocab_header(b: &[u8]) -> RadVocabHeader {
    RadVocabHeader {
        kind: u32_le(b, 0),
        n_tokens: u32_le(b, 4),
        n_merges: u32_le(b, 8),
        n_steps: u32_le(b, 12),
        tok_text_off: u64_le(b, 16),
        tok_score_off: u64_le(b, 24),
        tok_type_off: u64_le(b, 32),
        merge_off: u64_le(b, 40),
        step_off: u64_le(b, 48),
        bos: i32_le(b, 56),
        eos: i32_le(b, 60),
        eot: i32_le(b, 64),
        pad_id: i32_le(b, 68),
        unk: i32_le(b, 72),
        sep: i32_le(b, 76),
        add_bos: u32_le(b, 80),
        add_eos: u32_le(b, 84),
        chat_template: u64_le(b, 88),
        flags: u64_le(b, 96),
        reserved: [u64_le(b, 104), u64_le(b, 112), u64_le(b, 120)],
    }
}

/// Checks if `[p, p + n)` lies wholly inside `[base, base + size)`, returning `(off, len)`.
pub fn rad_blob_range(
    base: *const u8,
    size: i64,
    p: *const u8,
    n: i64,
) -> Option<(i64, i64)> {
    if base.is_null() || size <= 0 || p.is_null() || n <= 0 {
        return None;
    }
    let lo = base as usize as u64;
    let a = p as usize as u64;
    let hi = lo.checked_add(size as u64)?;
    let end = a.checked_add(n as u64)?;
    if a < lo || end > hi || end < a {
        return None;
    }
    Some(((a - lo) as i64, n))
}

/// Computes the page-aligned complement of `keep` ranges within `[tables, size)`.
pub fn rad_keep_complement(
    tables: i64,
    size: i64,
    keep: &[(i64, i64)],
) -> Vec<(i64, i64)> {
    let mut k = Vec::with_capacity(keep.len());
    for &(off, len) in keep {
        let a = off.max(tables);
        let b = off.saturating_add(len).min(size);
        if b > a {
            k.push((a, b));
        }
    }
    k.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::with_capacity(k.len());
    for (a, b) in k {
        if let Some(last) = merged.last_mut() {
            if a <= last.1 {
                last.1 = last.1.max(b);
                continue;
            }
        }
        merged.push((a, b));
    }

    const PG: i64 = 4096;
    let mut out = Vec::new();
    let mut gap = |mut a: i64, mut b: i64| {
        a = ((a + PG - 1) / PG) * PG;
        if b < size {
            b = (b / PG) * PG;
        }
        if b > a {
            out.push((a, b - a));
        }
    };
    let mut cur = tables;
    for (a, b) in merged {
        if a > cur {
            gap(cur, a);
        }
        cur = cur.max(b);
    }
    if cur < size {
        gap(cur, size);
    }
    out
}

/// Safe bounds-checked `.rad` container reader matching `core/format/radfile.{h,cpp}`.
pub struct RadFileReader {
    path: String,
    backing: Arc<Backing>,
    hdr: RadFileHeader,
    meta: Vec<RadFileKV>,
    dir: Vec<RadFileEntry>,
    planes: Vec<RadFilePlane>,
    encs: Vec<RadEncoding>,
    prof: Vec<RadFileProfile>,
    vocab: Option<RadVocabHeader>,
    aux_vocab: Option<RadVocabHeader>,
    groups: Vec<ExpertGroup>,
    by_name: HashMap<String, usize>,
    keep: Vec<(i64, i64)>,
}

impl RadFileReader {
    /// Opens, mmaps, and validates a `.rad` file on disk.
    pub fn open(path: &Path) -> Result<Self, (i32, String)> {
        let file = File::open(path).map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        let meta = file
            .metadata()
            .map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        if meta.len() < RadFileHeader::SIZE as u64 {
            return Err((
                RAD_E_FORMAT,
                format!(
                    "{}: {} bytes is shorter than a .rad header ({})",
                    path.display(),
                    meta.len(),
                    RadFileHeader::SIZE
                ),
            ));
        }
        // SAFETY: Read-only mapping of an immutable `.rad` container.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| (RAD_E_IO, format!("{}: mmap: {e}", path.display())))?;
        let rf = Self::from_backing(path.display().to_string(), Arc::new(Backing::Mmap { mmap, file }))?;
        if let Backing::Mmap { mmap, .. } = &*rf.backing {
            let base = mmap.as_ptr() as *mut libc::c_void;
            let size = mmap.len() as i64;
            let tables = (rf.hdr.data_off as i64).min(size);
            if tables > 0 {
                // SAFETY: `[base, base + tables)` lies inside the mmap.
                unsafe {
                    libc::madvise(base, tables as usize, libc::MADV_WILLNEED);
                }
            }
            let blob_end = (rf.hdr.data_off + rf.hdr.data_bytes) as i64;
            if (rf.hdr.str_off as i64) >= blob_end && blob_end < size {
                let tail_off = blob_end & !(RAD_ALIGN_UNIT as i64 - 1);
                // SAFETY: `[base + tail_off, base + size)` lies inside the mmap.
                unsafe {
                    libc::madvise(
                        base.add(tail_off as usize),
                        (size - tail_off) as usize,
                        libc::MADV_WILLNEED,
                    );
                }
            }
        }
        Ok(rf)
    }

    /// Validates and opens a `.rad` container from an in-memory buffer (useful for tests).
    pub fn open_bytes(label: &str, bytes: Vec<u8>) -> Result<Self, (i32, String)> {
        if bytes.len() < RadFileHeader::SIZE {
            return Err((
                RAD_E_FORMAT,
                format!(
                    "{label}: {} bytes is shorter than a .rad header ({})",
                    bytes.len(),
                    RadFileHeader::SIZE
                ),
            ));
        }
        Self::from_backing(label.to_string(), Arc::new(Backing::Owned(bytes)))
    }

    fn from_backing(path: String, backing: Arc<Backing>) -> Result<Self, (i32, String)> {
        let raw = backing.as_slice();
        let n = raw.len() as u64;
        let hdr = parse_header(raw);

        if hdr.magic != RAD_MAGIC {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: not a .rad container (magic {:08x}, expected {:08x})", hdr.magic, RAD_MAGIC),
            ));
        }
        if hdr.version != RAD_FORMAT_VER {
            return Err((
                RAD_E_FORMAT,
                format!(
                    "{path}: .rad version {}, expected {RAD_FORMAT_VER} (convert with rad-convert)",
                    hdr.version
                ),
            ));
        }
        if hdr.file_bytes > n {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: header claims {} bytes, file is {n} -- truncated", hdr.file_bytes),
            ));
        }

        let span_ok = |off: u64, bytes: u64| -> bool {
            if bytes == 0 {
                off <= n
            } else {
                off <= n && bytes <= n - off
            }
        };
        let span_n = |off: u64, count: u64, elem: u64| -> bool {
            if count == 0 {
                off <= n
            } else {
                off <= n && count <= (n - off) / elem
            }
        };
        let check_align = |off: u64, count: u64, align: u64, what: &str| -> Result<(), (i32, String)> {
            if count == 0 || off % align == 0 {
                Ok(())
            } else {
                Err((
                    RAD_E_FORMAT,
                    format!("{path}: {what} starts at {off}, which is not {align}-aligned"),
                ))
            }
        };

        if !span_ok(hdr.str_off, hdr.str_bytes) {
            return Err((RAD_E_FORMAT, format!("{path}: the string blob lies outside the file")));
        }
        if hdr.str_bytes == 0 || raw[(hdr.str_off + hdr.str_bytes - 1) as usize] != 0 {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: the string blob is empty or its last byte is not NUL"),
            ));
        }
        let str_bytes = hdr.str_bytes;
        let str_ok = |o: u64| o < str_bytes;

        if !span_n(hdr.meta_off, hdr.meta_count, RadFileKV::SIZE as u64) {
            return Err((RAD_E_FORMAT, format!("{path}: the metadata table lies outside the file")));
        }
        if !span_n(hdr.dir_off, hdr.dir_count, RadFileEntry::SIZE as u64) {
            return Err((RAD_E_FORMAT, format!("{path}: the weight directory lies outside the file")));
        }
        if !span_n(hdr.plane_off, hdr.plane_count, RadFilePlane::SIZE as u64) {
            return Err((RAD_E_FORMAT, format!("{path}: the plane table lies outside the file")));
        }
        if !span_n(hdr.enc_off, hdr.enc_count, RAD_ENC_TOTAL_SIZE as u64) {
            return Err((RAD_E_FORMAT, format!("{path}: the encoding table lies outside the file")));
        }
        if !span_n(hdr.prof_off, hdr.prof_count, RadFileProfile::SIZE as u64) {
            return Err((RAD_E_FORMAT, format!("{path}: the expert profile lies outside the file")));
        }
        if !span_ok(hdr.vocab_off, hdr.vocab_bytes) {
            return Err((RAD_E_FORMAT, format!("{path}: the vocab section lies outside the file")));
        }
        if !span_ok(hdr.aux_vocab_off, hdr.aux_vocab_bytes) {
            return Err((RAD_E_FORMAT, format!("{path}: the second vocab section lies outside the file")));
        }
        if !span_ok(hdr.data_off, hdr.data_bytes) {
            return Err((RAD_E_FORMAT, format!("{path}: the data blob lies outside the file")));
        }
        if hdr.data_bytes != 0 && (hdr.data_off % RAD_ALIGN_POOL) != 0 {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: data blob at {} is not {RAD_ALIGN_POOL}-aligned", hdr.data_off),
            ));
        }

        check_align(hdr.meta_off, hdr.meta_count, RadFileKV::ALIGN, "the metadata table")?;
        check_align(hdr.dir_off, hdr.dir_count, RadFileEntry::ALIGN, "the weight directory")?;
        check_align(hdr.plane_off, hdr.plane_count, RadFilePlane::ALIGN, "the plane table")?;
        check_align(hdr.enc_off, hdr.enc_count, RAD_ENC_ALIGN, "the encoding table")?;
        check_align(hdr.prof_off, hdr.prof_count, RadFileProfile::ALIGN, "the expert profile")?;

        if !str_ok(hdr.arch_id)
            || !str_ok(hdr.model_name)
            || !str_ok(hdr.quant)
            || !str_ok(hdr.recipe)
            || !str_ok(hdr.created_by)
        {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: a header string offset points outside the string blob"),
            ));
        }

        let mut meta = Vec::with_capacity(hdr.meta_count as usize);
        for i in 0..hdr.meta_count as usize {
            let off = hdr.meta_off as usize + i * RadFileKV::SIZE;
            let kv = RadFileKV {
                key: u64_le(raw, off),
                kv_type: u32_le(raw, off + 8),
                pad: u32_le(raw, off + 12),
                val_bits: u64_le(raw, off + 16),
            };
            if !str_ok(kv.key) || (kv.kv_type == RAD_P_STR && !str_ok(kv.as_stroff())) {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: metadata row {i} has a string offset outside the string blob"),
                ));
            }
            meta.push(kv);
        }

        let mut encs = Vec::with_capacity(hdr.enc_count as usize);
        for i in 0..hdr.enc_count as usize {
            let off = hdr.enc_off as usize + i * RAD_ENC_TOTAL_SIZE;
            let enc = parse_encoding_exact(&raw[off..off + RAD_ENC_TOTAL_SIZE]);
            if !enc.is_valid() {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: encoding {i} is not one the core can read"),
                ));
            }
            encs.push(enc);
        }

        let mut planes = Vec::with_capacity(hdr.plane_count as usize);
        for i in 0..hdr.plane_count as usize {
            let off = hdr.plane_off as usize + i * RadFilePlane::SIZE;
            planes.push(RadFilePlane {
                offset: u64_le(raw, off),
                bytes: u64_le(raw, off + 8),
            });
        }

        let mut prof = Vec::with_capacity(hdr.prof_count as usize);
        for i in 0..hdr.prof_count as usize {
            let off = hdr.prof_off as usize + i * RadFileProfile::SIZE;
            prof.push(RadFileProfile {
                layer: i32_le(raw, off),
                expert: i32_le(raw, off + 4),
                share: f32::from_bits(u32_le(raw, off + 8)),
                reserved: f32::from_bits(u32_le(raw, off + 12)),
            });
        }

        let mut dir = Vec::with_capacity(hdr.dir_count as usize);
        for i in 0..hdr.dir_count as usize {
            let off = hdr.dir_off as usize + i * RadFileEntry::SIZE;
            let mut shape = [0i64; RAD_MAX_RANK];
            for (d, slot) in shape.iter_mut().enumerate() {
                *slot = i64_le(raw, off + 32 + d * 8);
            }
            let e = RadFileEntry {
                name: u64_le(raw, off),
                quantizer: u64_le(raw, off + 8),
                options: u64_le(raw, off + 16),
                enc: u32_le(raw, off + 24),
                rank: u32_le(raw, off + 28),
                shape,
                layer: i32_le(raw, off + 80),
                expert: i32_le(raw, off + 84),
                slot: i32_le(raw, off + 88),
                n_planes: u32_le(raw, off + 92),
                plane_first: u64_le(raw, off + 96),
                offset: u64_le(raw, off + 104),
                bytes: u64_le(raw, off + 112),
                reserved: [u64_le(raw, off + 120), u64_le(raw, off + 128)],
            };
            if !str_ok(e.name) || !str_ok(e.quantizer) || !str_ok(e.options) {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: directory row {i} has a string offset outside the string blob"),
                ));
            }
            if e.rank == 0 || e.rank as usize > RAD_MAX_RANK {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} has rank {}; the ABI allows 1..{RAD_MAX_RANK}", e.rank),
                ));
            }
            for d in 0..e.rank as usize {
                if e.shape[d] <= 0 {
                    return Err((
                        RAD_E_FORMAT,
                        format!("{path}: entry {i} has extent {} in dim {d}", e.shape[d]),
                    ));
                }
            }
            if !span_ok(e.offset, e.bytes) {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} spans outside the file -- truncated"),
                ));
            }
            if e.bytes != 0 && (e.offset % RAD_ALIGN_UNIT) != 0 {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} at {} is not {RAD_ALIGN_UNIT}-aligned", e.offset),
                ));
            }
            if e.enc as u64 >= hdr.enc_count {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} names encoding {} of {}", e.enc, hdr.enc_count),
                ));
            }
            let enc = &encs[e.enc as usize];
            if e.n_planes != enc.n_planes as u32
                || e.plane_first > hdr.plane_count
                || (e.n_planes as u64) > hdr.plane_count - e.plane_first
            {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} plane span invalid"),
                ));
            }

            let mut rows = 1i64;
            let cols = e.shape[e.rank as usize - 1];
            for d in 0..(e.rank as usize - 1) {
                rows = rows.checked_mul(e.shape[d]).ok_or((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} shape overflows int64"),
                ))?;
            }
            if rows <= 0 || cols <= 0 {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} has non-positive view [{rows}, {cols}]"),
                ));
            }
            for k in 0..e.n_planes as usize {
                let p = &planes[e.plane_first as usize + k];
                let ep = &enc.plane[k];
                let (pr, pc) = if ep.kind == RAD_PLANE_TABLE {
                    (ep.extent[0], ep.extent[1])
                } else {
                    let (b0, b1) = (ep.block[0], ep.block[1]);
                    if b0 < 0 || b1 < 0 {
                        return Err((RAD_E_FORMAT, format!("{path}: negative block size")));
                    }
                    let pr = if b0 == 0 {
                        1
                    } else {
                        rows.checked_add(b0 - 1)
                            .ok_or((
                                RAD_E_FORMAT,
                                format!("{path}: entry {i} plane {k} its encoding over [{rows}, {cols}] overflows"),
                            ))?
                            / b0
                    };
                    let pc = if b1 == 0 {
                        1
                    } else {
                        cols.checked_add(b1 - 1)
                            .ok_or((
                                RAD_E_FORMAT,
                                format!("{path}: entry {i} plane {k} its encoding over [{rows}, {cols}] overflows"),
                            ))?
                            / b1
                    };
                    (pr, pc)
                };
                let bits = rad_dtype_bits(ep.dtype) as i64;
                let rbits = bits.checked_mul(pc).ok_or((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} plane {k} its encoding over [{rows}, {cols}] overflows"),
                ))?;
                let rbits7 = rbits.checked_add(7).ok_or((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} plane {k} its encoding over [{rows}, {cols}] overflows"),
                ))?;
                let want = pr.checked_mul(rbits7 / 8).ok_or((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} plane {k} its encoding over [{rows}, {cols}] overflows"),
                ))?;
                if pr < 0
                    || pc < 0
                    || bits <= 0
                    || (p.bytes as i64) != want
                    || (p.offset % RAD_ALIGN_SUB) != 0
                    || p.offset < e.offset
                    || p.offset - e.offset > e.bytes
                    || p.bytes > e.bytes - (p.offset - e.offset)
                {
                    return Err((
                        RAD_E_FORMAT,
                        format!("{path}: entry {i} plane {k} its encoding over [{rows}, {cols}] mismatch"),
                    ));
                }
            }
            dir.push(e);
        }

        let read_vocab = |voff: u64, vbytes: u64, what: &str| -> Result<Option<RadVocabHeader>, (i32, String)> {
            if vbytes == 0 {
                return Ok(None);
            }
            if vbytes < RadVocabHeader::SIZE as u64 {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: the {what} section is {vbytes} bytes, shorter than its own header"),
                ));
            }
            if voff % RadVocabHeader::ALIGN != 0 {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: the {what} section starts at {voff}, which is not 8-aligned"),
                ));
            }
            let vh = parse_vocab_header(&raw[voff as usize..voff as usize + RadVocabHeader::SIZE]);
            let arr_ok = |off: u64, count: u64, elem: u64, align: u64, optional: bool| -> bool {
                if count == 0 {
                    return true;
                }
                if off == 0 {
                    return optional;
                }
                let Some(bytes) = count.checked_mul(elem) else {
                    return false;
                };
                off >= voff && off - voff <= vbytes && bytes <= vbytes - (off - voff) && off % align == 0
            };
            let nt = vh.n_tokens as u64;
            let nm = vh.n_merges as u64;
            let ns = vh.n_steps as u64;
            if !arr_ok(vh.tok_text_off, nt, 8, 8, false)
                || !arr_ok(vh.tok_score_off, nt, 4, 4, true)
                || !arr_ok(vh.tok_type_off, nt, 1, 1, true)
                || !arr_ok(vh.merge_off, nm, 8, 4, false)
                || !arr_ok(vh.step_off, ns, RadVocabStep::SIZE as u64, RadVocabStep::ALIGN, false)
            {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: {what} section arrays do not fit or are misaligned"),
                ));
            }
            if nt > 0 && vh.tok_text_off != 0 {
                for i in 0..nt as usize {
                    let s_off = u64_le(raw, vh.tok_text_off as usize + i * 8);
                    if !str_ok(s_off) {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: {what} token {i} points outside string blob"),
                        ));
                    }
                }
            }
            if ns > 0 && vh.step_off != 0 {
                for i in 0..ns as usize {
                    let base = vh.step_off as usize + i * RadVocabStep::SIZE;
                    let arg0 = u64_le(raw, base + 8);
                    let arg1 = u64_le(raw, base + 16);
                    if !str_ok(arg0) || !str_ok(arg1) {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: {what} step {i} points outside string blob"),
                        ));
                    }
                }
            }
            if nm > 0 && vh.merge_off != 0 {
                for i in 0..(nm as usize * 2) {
                    let tok = u32_le(raw, vh.merge_off as usize + i * 4);
                    if tok as u64 >= nt {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: {what} merge {} names token {tok} of {nt}", i / 2),
                        ));
                    }
                }
            }
            if !str_ok(vh.chat_template) {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: the {what} section's chat template offset is outside the string blob"),
                ));
            }
            Ok(Some(vh))
        };

        let vocab = read_vocab(hdr.vocab_off, hdr.vocab_bytes, "vocab")?;
        let aux_vocab = read_vocab(hdr.aux_vocab_off, hdr.aux_vocab_bytes, "second vocab")?;

        let groups = index_experts(&path, &dir)?;

        let mut by_name = HashMap::with_capacity(dir.len() * 2);
        for (i, e) in dir.iter().enumerate() {
            let name = read_str(raw, hdr.str_off, str_bytes, e.name).to_string();
            if let Some(prev) = by_name.insert(name.clone(), i) {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: '{name}' is in the directory twice (rows {prev} and {i})"),
                ));
            }
        }

        Ok(Self {
            path,
            backing,
            hdr,
            meta,
            dir,
            planes,
            encs,
            prof,
            vocab,
            aux_vocab,
            groups,
            by_name,
            keep: Vec::new(),
        })
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn header(&self) -> &RadFileHeader {
        &self.hdr
    }

    pub fn size(&self) -> usize {
        self.backing.as_slice().len()
    }

    pub fn bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    pub fn str_at(&self, off: u64) -> &str {
        read_str(
            self.backing.as_slice(),
            self.hdr.str_off,
            self.hdr.str_bytes,
            off,
        )
    }

    pub fn meta(&self) -> &[RadFileKV] {
        &self.meta
    }

    pub fn get_i(&self, key: &str) -> Option<i64> {
        self.meta
            .iter()
            .find(|kv| kv.kv_type == RAD_P_INT && self.str_at(kv.key) == key)
            .map(|kv| kv.as_i64())
    }

    pub fn get_f(&self, key: &str) -> Option<f64> {
        for kv in &self.meta {
            if self.str_at(kv.key) == key {
                if kv.kv_type == RAD_KV_F64 {
                    return Some(kv.as_f64());
                }
                if kv.kv_type == RAD_P_INT {
                    return Some(kv.as_i64() as f64);
                }
            }
        }
        None
    }

    pub fn get_s(&self, key: &str) -> Option<&str> {
        self.meta
            .iter()
            .find(|kv| kv.kv_type == RAD_P_STR && self.str_at(kv.key) == key)
            .map(|kv| self.str_at(kv.as_stroff()))
    }

    pub fn get_s_cptr(&self, key: &str) -> *const c_char {
        let Some(kv) = self
            .meta
            .iter()
            .find(|kv| kv.kv_type == RAD_P_STR && self.str_at(kv.key) == key)
        else {
            return std::ptr::null();
        };
        let off = kv.as_stroff();
        let rel = if off < self.hdr.str_bytes { off } else { 0 };
        let idx = (self.hdr.str_off + rel) as usize;
        // SAFETY: `idx < raw.len()` and string blob is NUL-terminated at its end.
        unsafe { self.backing.as_slice().as_ptr().add(idx) as *const c_char }
    }

    pub fn entries(&self) -> &[RadFileEntry] {
        &self.dir
    }

    pub fn find(&self, name: &str) -> Option<&RadFileEntry> {
        self.by_name.get(name).map(|&i| &self.dir[i])
    }

    pub fn encoding(&self, e: &RadFileEntry) -> &RadEncoding {
        &self.encs[e.enc as usize]
    }

    pub fn encodings(&self) -> &[RadEncoding] {
        &self.encs
    }

    pub fn plane(&self, e: &RadFileEntry, k: usize) -> &RadFilePlane {
        &self.planes[e.plane_first as usize + k]
    }

    pub fn entry_data(&self, e: &RadFileEntry) -> &[u8] {
        let start = e.offset as usize;
        &self.backing.as_slice()[start..start + e.bytes as usize]
    }

    pub fn plane_data(&self, p: &RadFilePlane) -> &[u8] {
        let start = p.offset as usize;
        &self.backing.as_slice()[start..start + p.bytes as usize]
    }

    pub fn groups(&self) -> &[ExpertGroup] {
        &self.groups
    }

    pub fn group_for_layer(&self, layer: i32) -> Option<&ExpertGroup> {
        self.groups.iter().find(|g| g.layer == layer)
    }

    pub fn profile(&self) -> &[RadFileProfile] {
        &self.prof
    }

    pub fn vocab(&self) -> Option<&RadVocabHeader> {
        self.vocab.as_ref()
    }

    pub fn aux_vocab(&self) -> Option<&RadVocabHeader> {
        self.aux_vocab.as_ref()
    }

    /// Marks `[p, p + n)` as kept in page cache when dropping the blob cache. Returns total kept.
    pub fn keep_cached(&mut self, p: *const u8, n: i64) -> i64 {
        let raw = self.backing.as_slice();
        if let Some(range) = rad_blob_range(raw.as_ptr(), raw.len() as i64, p, n) {
            if !self.keep.contains(&range) {
                self.keep.push(range);
            }
        }
        self.keep.iter().map(|r| r.1).sum()
    }

    /// Advises the kernel to drop page-cache pages in `[off, off + bytes)` via `posix_fadvise`.
    pub fn drop_range(&self, off: i64, bytes: i64) {
        if bytes <= 0 || off < 0 {
            return;
        }
        if let Backing::Mmap { file, .. } = &*self.backing {
            // SAFETY: Valid file descriptor and advisory hint.
            unsafe {
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    off as libc::off_t,
                    bytes as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
    }

    /// Drops the data blob from page tables and page cache except ranges marked with `keep_cached`.
    pub fn drop_blob_cache(&self) {
        let Backing::Mmap { mmap, file } = &*self.backing else {
            return;
        };
        let size = mmap.len() as i64;
        let tables = (self.hdr.data_off as i64).min(size);
        if tables >= size {
            return;
        }
        let base = mmap.as_ptr() as *mut libc::c_void;
        for (off, len) in rad_keep_complement(tables, size, &self.keep) {
            // SAFETY: `[off, off + len)` is within the mmap and page-aligned for gap start.
            unsafe {
                libc::madvise(base.add(off as usize), len as usize, libc::MADV_DONTNEED);
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    off as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
    }
}

/// Validates and reads a `.rad` file from `path`, returning `RAD_E_INVAL` on null/invalid input.
pub fn rad_open(path: &Path) -> Result<RadFileReader, (i32, String)> {
    if path.as_os_str().is_empty() {
        return Err((RAD_E_INVAL, "empty path".to_string()));
    }
    RadFileReader::open(path)
}

/// C ABI representation of [`ExpertGroup`] matching `RadFile::ExpertGroup`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustExpertGroup {
    pub layer: i32,
    pub n_expert: i32,
    pub n_slot: i32,
    pub _pad: i32,
    pub first_index: i64,
    pub base: u64,
    pub stride: u64,
    pub unit_bytes: u64,
    pub slot_off: [u64; 8],
    pub slot_bytes: [u64; 8],
}

pub type RadRustKeepRangeCb = unsafe extern "C" fn(ctx: *mut c_void, off: i64, len: i64);

unsafe fn write_err_buf(err: *mut u8, cap: usize, msg: &str) {
    if err.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), err, n);
    *err.add(n) = 0;
}

/// C ABI wrapper for [`rad_blob_range`].
///
/// # Safety
/// `out_off` and `out_len` must be writable when non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_rad_blob_range(
    base: *const u8,
    size: i64,
    p: *const u8,
    n: i64,
    out_off: *mut i64,
    out_len: *mut i64,
) -> bool {
    match rad_blob_range(base, size, p, n) {
        Some((off, len)) => {
            if !out_off.is_null() {
                *out_off = off;
            }
            if !out_len.is_null() {
                *out_len = len;
            }
            true
        }
        None => false,
    }
}

/// C ABI wrapper for [`rad_keep_complement`].
///
/// # Safety
/// `keep_offs` and `keep_lens` must hold `n_keep` elements when `n_keep > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_rad_keep_complement(
    tables: i64,
    size: i64,
    keep_offs: *const i64,
    keep_lens: *const i64,
    n_keep: usize,
    on_range: Option<RadRustKeepRangeCb>,
    ctx: *mut c_void,
) {
    let Some(cb) = on_range else {
        return;
    };
    let mut keep = Vec::with_capacity(n_keep);
    if n_keep > 0 && !keep_offs.is_null() && !keep_lens.is_null() {
        let offs = std::slice::from_raw_parts(keep_offs, n_keep);
        let lens = std::slice::from_raw_parts(keep_lens, n_keep);
        for i in 0..n_keep {
            keep.push((offs[i], lens[i]));
        }
    }
    for (off, len) in rad_keep_complement(tables, size, &keep) {
        cb(ctx, off, len);
    }
}

/// C ABI wrapper for [`rad_open`].
///
/// # Safety
/// `path` must be a valid NUL-terminated C string; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_open(
    path: *const c_char,
    out: *mut *mut RadFileReader,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    if out.is_null() {
        return RAD_E_INVAL;
    }
    *out = std::ptr::null_mut();
    if path.is_null() {
        return RAD_E_INVAL;
    }
    let Ok(s) = CStr::from_ptr(path).to_str() else {
        write_err_buf(err, err_cap, "invalid UTF-8 path");
        return RAD_E_INVAL;
    };
    if s.is_empty() {
        return RAD_E_INVAL;
    }
    match rad_open(Path::new(s)) {
        Ok(rf) => {
            *out = Box::into_raw(Box::new(rf));
            RAD_OK
        }
        Err((code, msg)) => {
            write_err_buf(err, err_cap, &msg);
            code
        }
    }
}

/// C ABI wrapper to close and free a [`RadFileReader`].
///
/// # Safety
/// `rf` must be null or a pointer returned by [`rad_rust_radfile_open`] not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_close(rf: *mut RadFileReader) {
    if !rf.is_null() {
        drop(Box::from_raw(rf));
    }
}

/// # Safety
/// `rf` must be null or a valid [`RadFileReader`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_base(rf: *const RadFileReader) -> *const u8 {
    if rf.is_null() {
        std::ptr::null()
    } else {
        (*rf).bytes().as_ptr()
    }
}

/// # Safety
/// `rf` must be null or a valid [`RadFileReader`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_size(rf: *const RadFileReader) -> i64 {
    if rf.is_null() { 0 } else { (*rf).size() as i64 }
}

/// # Safety
/// `rf` must be null or a valid [`RadFileReader`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_fd(rf: *const RadFileReader) -> i32 {
    if rf.is_null() {
        return -1;
    }
    match &*(*rf).backing {
        Backing::Mmap { file, .. } => file.as_raw_fd(),
        Backing::Owned(_) => -1,
    }
}

/// # Safety
/// `rf` must be null or a valid [`RadFileReader`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_group_count(rf: *const RadFileReader) -> usize {
    if rf.is_null() { 0 } else { (*rf).groups().len() }
}

/// # Safety
/// `rf` must be a valid [`RadFileReader`] handle; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_group_get(
    rf: *const RadFileReader,
    idx: usize,
    out: *mut RadRustExpertGroup,
) -> bool {
    if rf.is_null() || out.is_null() {
        return false;
    }
    let Some(g) = (*rf).groups().get(idx) else {
        return false;
    };
    *out = RadRustExpertGroup {
        layer: g.layer,
        n_expert: g.n_expert,
        n_slot: g.n_slot,
        _pad: 0,
        first_index: g.first_index as i64,
        base: g.base,
        stride: g.stride,
        unit_bytes: g.unit_bytes,
        slot_off: g.slot_off,
        slot_bytes: g.slot_bytes,
    };
    true
}

/// # Safety
/// `rf` must be a valid [`RadFileReader`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_keep_cached(
    rf: *mut RadFileReader,
    p: *const u8,
    n: i64,
) -> i64 {
    if rf.is_null() { 0 } else { (*rf).keep_cached(p, n) }
}

/// # Safety
/// `rf` must be a valid [`RadFileReader`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_drop_blob_cache(rf: *const RadFileReader) {
    if !rf.is_null() {
        (*rf).drop_blob_cache();
    }
}

/// # Safety
/// `rf` must be a valid [`RadFileReader`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_drop_range(
    rf: *const RadFileReader,
    off: i64,
    bytes: i64,
) {
    if !rf.is_null() {
        (*rf).drop_range(off, bytes);
    }
}

/// # Safety
/// `rf` and `key` must be valid; `out` must be writable if non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_get_i(
    rf: *const RadFileReader,
    key: *const c_char,
    out: *mut i64,
) -> bool {
    if rf.is_null() || key.is_null() {
        return false;
    }
    let Ok(k) = CStr::from_ptr(key).to_str() else {
        return false;
    };
    let Some(v) = (*rf).get_i(k) else {
        return false;
    };
    if !out.is_null() {
        *out = v;
    }
    true
}

/// # Safety
/// `rf` and `key` must be valid; `out` must be writable if non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_get_f(
    rf: *const RadFileReader,
    key: *const c_char,
    out: *mut f64,
) -> bool {
    if rf.is_null() || key.is_null() {
        return false;
    }
    let Ok(k) = CStr::from_ptr(key).to_str() else {
        return false;
    };
    let Some(v) = (*rf).get_f(k) else {
        return false;
    };
    if !out.is_null() {
        *out = v;
    }
    true
}

/// # Safety
/// `rf` and `key` must be valid. Returns NUL-terminated pointer into mapped string blob or null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_radfile_get_s(
    rf: *const RadFileReader,
    key: *const c_char,
) -> *const c_char {
    if rf.is_null() || key.is_null() {
        return std::ptr::null();
    }
    let Ok(k) = CStr::from_ptr(key).to_str() else {
        return std::ptr::null();
    };
    (*rf).get_s_cptr(k)
}

fn read_str(raw: &[u8], str_off: u64, str_bytes: u64, off: u64) -> &str {
    let rel = if off < str_bytes { off } else { 0 };
    let start = (str_off + rel) as usize;
    let end_limit = (str_off + str_bytes) as usize;
    let slice = &raw[start..end_limit];
    let len = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    std::str::from_utf8(&slice[..len]).unwrap_or("")
}

fn index_experts(path: &str, dir: &[RadFileEntry]) -> Result<Vec<ExpertGroup>, (i32, String)> {
    let n = dir.len();
    let mut i = 0usize;
    let mut seen_layers = HashSet::new();
    let mut groups = Vec::new();

    while i < n {
        if dir[i].expert < 0 {
            i += 1;
            continue;
        }
        let layer = dir[i].layer;
        if !seen_layers.insert(layer) {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: layer {layer}'s experts are not contiguous in the directory"),
            ));
        }

        let mut j = i;
        while j < n && dir[j].layer == layer && dir[j].expert == 0 {
            j += 1;
        }
        let n_slot = (j - i) as i32;
        if n_slot <= 0 || n_slot > 8 {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: layer {layer} expert 0 has {n_slot} slots; supports 1..8"),
            ));
        }
        let base = dir[i].offset;
        let mut slot_off = [0u64; 8];
        let mut slot_bytes = [0u64; 8];
        let mut unit_end = base;

        for s in 0..n_slot as usize {
            let e = &dir[i + s];
            if e.slot != s as i32 {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: layer {layer} expert 0's slots are {} at position {s}", e.slot),
                ));
            }
            if e.offset < base {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: layer {layer} expert 0 slot {s} is before the expert's base"),
                ));
            }
            slot_off[s] = e.offset - base;
            slot_bytes[s] = e.bytes;
            unit_end = unit_end.max(e.offset + e.bytes);
        }
        let unit_bytes = unit_end - base;
        let mut stride = 0u64;
        let mut e_id = 1i32;

        while j < n && dir[j].layer == layer && dir[j].expert >= 0 {
            if dir[j].expert != e_id {
                return Err((
                    RAD_E_FORMAT,
                    format!(
                        "{path}: layer {layer}'s experts are listed out of order (expected {e_id}, found {})",
                        dir[j].expert
                    ),
                ));
            }
            let ebase = dir[j].offset;
            if e_id == 1 {
                if ebase < base || ebase - base < unit_bytes {
                    return Err((
                        RAD_E_FORMAT,
                        format!("{path}: layer {layer} expert 1 overlaps expert 0"),
                    ));
                }
                stride = ebase - base;
            }
            if ebase != base + (e_id as u64) * stride {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: layer {layer} expert {e_id} breaks fixed stride"),
                ));
            }
            for s in 0..n_slot as usize {
                if j + s >= n || dir[j + s].expert != e_id || dir[j + s].slot != s as i32 {
                    return Err((
                        RAD_E_FORMAT,
                        format!("{path}: layer {layer} expert {e_id} does not have the same {n_slot} slots"),
                    ));
                }
                let e = &dir[j + s];
                if e.offset - ebase != slot_off[s] || e.bytes != slot_bytes[s] {
                    return Err((
                        RAD_E_FORMAT,
                        format!(
                            "{path}: layer {layer} expert {e_id} slot {s} differs -- experts in a layer must share a shape and format"
                        ),
                    ));
                }
            }
            j += n_slot as usize;
            e_id += 1;
        }
        if e_id == 1 {
            stride = (unit_bytes + RAD_ALIGN_UNIT - 1) & !(RAD_ALIGN_UNIT - 1);
        }

        groups.push(ExpertGroup {
            layer,
            n_expert: e_id,
            n_slot,
            first_index: i,
            base,
            stride,
            unit_bytes,
            slot_off,
            slot_bytes,
        });
        i = j;
    }
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::RAD_F16;
    use crate::encoding::copy_enc_str;

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn write_i32(buf: &mut [u8], off: usize, v: i32) {
        write_u32(buf, off, v as u32);
    }
    fn write_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn write_i64(buf: &mut [u8], off: usize, v: i64) {
        write_u64(buf, off, v as u64);
    }

    fn build_minimal_rad(n_experts: i32, break_stride: bool) -> Vec<u8> {
        // String blob: "\0arch\0m\0e0\0e1\0"
        let mut strblob = vec![0u8];
        let mut intern = |s: &str| -> u64 {
            let off = strblob.len() as u64;
            strblob.extend_from_slice(s.as_bytes());
            strblob.push(0);
            off
        };
        let s_arch = intern("qwen");
        let s_model = intern("m");
        let s_e0 = intern("blk.0.e0");
        let s_e1 = intern("blk.0.e1");

        let str_off = 256u64;
        let enc_off = 512u64;
        let dir_off = 1200u64;
        let plane_off = 2048u64;
        let data_off = RAD_ALIGN_POOL;
        let total = (data_off + 2 * RAD_ALIGN_UNIT) as usize;
        let mut buf = vec![0u8; total];

        // Header
        write_u32(&mut buf, 0, RAD_MAGIC);
        write_u32(&mut buf, 4, RAD_FORMAT_VER);
        write_u64(&mut buf, 8, total as u64);
        write_u64(&mut buf, 16, s_arch);
        write_u64(&mut buf, 24, s_model);
        write_u64(&mut buf, 56, str_off);
        write_u64(&mut buf, 64, strblob.len() as u64);
        write_u64(&mut buf, 88, dir_off);
        write_u64(&mut buf, 96, n_experts as u64);
        write_u64(&mut buf, 104, plane_off);
        write_u64(&mut buf, 112, n_experts as u64);
        write_u64(&mut buf, 120, enc_off);
        write_u64(&mut buf, 128, 1);
        write_u64(&mut buf, 168, data_off);
        write_u64(&mut buf, 176, 2 * RAD_ALIGN_UNIT);

        buf[str_off as usize..str_off as usize + strblob.len()].copy_from_slice(&strblob);

        // Encoding 0: plain F16
        let eo = enc_off as usize;
        let mut scheme = [0u8; RAD_ENC_STR];
        copy_enc_str(&mut scheme, "plain");
        buf[eo..eo + RAD_ENC_STR].copy_from_slice(&scheme);
        write_i32(&mut buf, eo + 48, 1);
        let po = eo + 56;
        let mut role = [0u8; RAD_ENC_STR];
        copy_enc_str(&mut role, "codes");
        buf[po..po + RAD_ENC_STR].copy_from_slice(&role);
        write_u32(&mut buf, po + 24, RAD_F16);
        write_u32(&mut buf, po + 28, 0);
        write_i64(&mut buf, po + 32, 1);
        write_i64(&mut buf, po + 40, 1);

        // Directory & Planes: [2, 4] F16 = 16 bytes
        for e in 0..n_experts {
            let doff = dir_off as usize + (e as usize) * RadFileEntry::SIZE;
            let poff = plane_off as usize + (e as usize) * RadFilePlane::SIZE;
            let data_pos = if e == 0 {
                data_off
            } else if break_stride {
                data_off + RAD_ALIGN_UNIT - 4096 // overlaps expert 0
            } else {
                data_off + RAD_ALIGN_UNIT
            };
            write_u64(&mut buf, doff, if e == 0 { s_e0 } else { s_e1 });
            write_u32(&mut buf, doff + 24, 0); // enc
            write_u32(&mut buf, doff + 28, 2); // rank
            write_i64(&mut buf, doff + 32, 2);
            write_i64(&mut buf, doff + 40, 4);
            write_i32(&mut buf, doff + 80, 0); // layer
            write_i32(&mut buf, doff + 84, e); // expert
            write_i32(&mut buf, doff + 88, 0); // slot
            write_u32(&mut buf, doff + 92, 1); // n_planes
            write_u64(&mut buf, doff + 96, e as u64);
            write_u64(&mut buf, doff + 104, data_pos);
            write_u64(&mut buf, doff + 112, 16);

            write_u64(&mut buf, poff, data_pos);
            write_u64(&mut buf, poff + 8, 16);
        }
        buf
    }

    #[test]
    fn radfile_validates_experts_and_rejects_bad_headers() {
        let ok_bytes = build_minimal_rad(2, false);
        let rf = RadFileReader::open_bytes("ok.rad", ok_bytes.clone()).unwrap();
        assert_eq!(rf.str_at(rf.header().arch_id), "qwen");
        assert_eq!(rf.entries().len(), 2);
        let grp = rf.group_for_layer(0).unwrap();
        assert_eq!(grp.n_expert, 2);
        assert_eq!(grp.n_slot, 1);
        assert_eq!(grp.stride, RAD_ALIGN_UNIT);

        // Corrupt magic
        let mut bad_magic = ok_bytes.clone();
        bad_magic[0] = 0;
        assert_eq!(
            RadFileReader::open_bytes("bad_magic.rad", bad_magic).err().unwrap().0,
            RAD_E_FORMAT
        );

        // Overlapping expert stride
        let bad_stride = build_minimal_rad(2, true);
        assert_eq!(
            RadFileReader::open_bytes("bad_stride.rad", bad_stride).err().unwrap().0,
            RAD_E_FORMAT
        );

        // Unterminated string blob
        let sb_end = (rf.header().str_off + rf.header().str_bytes) as usize;
        let mut bad_str = ok_bytes;
        bad_str[sb_end - 1] = b'X';
        assert_eq!(
            RadFileReader::open_bytes("bad_str.rad", bad_str).err().unwrap().0,
            RAD_E_FORMAT
        );
    }

    #[test]
    fn keep_complement_and_blob_range_helpers() {
        let buf = [0u8; 32768];
        let base = buf.as_ptr();
        assert_eq!(
            rad_blob_range(base, 32768, unsafe { base.add(4096) }, 8192),
            Some((4096, 8192))
        );
        assert_eq!(
            rad_blob_range(base, 32768, unsafe { base.add(30000) }, 4096),
            None
        );

        // Keep [5000, 7000) -> page [4096, 8192) is kept; gaps are [0, 4096) and [8192, 16384)
        let gaps = rad_keep_complement(0, 16384, &[(5000, 2000)]);
        assert_eq!(gaps, vec![(0, 4096), (8192, 8192)]);
    }
}
