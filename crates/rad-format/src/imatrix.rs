//! llama.cpp importance matrix (`imatrix`) reader for both legacy binary and GGUF v3 formats
//! (`core/format/imatrix.{h,cpp}`).

use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::fs::File;
use std::os::raw::c_char;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use rad_core::{RAD_E_FORMAT, RAD_E_INVAL, RAD_E_IO, RAD_OK};

const GGML_TYPE_F32: u32 = 0;

const GGUF_U8: u32 = 0;
const GGUF_I8: u32 = 1;
const GGUF_U16: u32 = 2;
const GGUF_I16: u32 = 3;
const GGUF_U32: u32 = 4;
const GGUF_I32: u32 = 5;
const GGUF_F32: u32 = 6;
const GGUF_BOOL: u32 = 7;
const GGUF_STR: u32 = 8;
const GGUF_ARR: u32 = 9;
const GGUF_U64: u32 = 10;
const GGUF_I64: u32 = 11;
const GGUF_F64: u32 = 12;

const GGML_DTYPES: &[(i64, u64)] = &[
    (1, 4),     // 0: f32
    (1, 2),     // 1: f16
    (32, 18),   // 2: q4_0
    (32, 20),   // 3: q4_1
    (0, 0),     // 4: removed
    (0, 0),     // 5: removed
    (32, 22),   // 6: q5_0
    (32, 24),   // 7: q5_1
    (32, 34),   // 8: q8_0
    (32, 36),   // 9: q8_1
    (256, 84),  // 10: q2_K
    (256, 110), // 11: q3_K
    (256, 144), // 12: q4_K
    (256, 176), // 13: q5_K
    (256, 210), // 14: q6_K
    (256, 292), // 15: q8_K
    (256, 66),  // 16: iq2_xxs
    (256, 74),  // 17: iq2_xs
    (256, 98),  // 18: iq3_xxs
    (256, 50),  // 19: iq1_s
    (32, 18),   // 20: iq4_nl
    (256, 110), // 21: iq3_s
    (256, 82),  // 22: iq2_s
    (256, 136), // 23: iq4_xs
    (1, 1),     // 24: i8
    (1, 2),     // 25: i16
    (1, 4),     // 26: i32
    (1, 8),     // 27: i64
    (1, 8),     // 28: f64
    (256, 56),  // 29: iq1_m
    (1, 2),     // 30: bf16
    (0, 0),     // 31: removed
    (0, 0),     // 32: removed
    (0, 0),     // 33: removed
    (256, 54),  // 34: tq1_0
    (256, 66),  // 35: tq2_0
    (0, 0),     // 36: removed
    (0, 0),     // 37: removed
    (0, 0),     // 38: removed
    (32, 17),   // 39: mxfp4
    (64, 36),   // 40: nvfp4
    (128, 18),  // 41: q1_0
    (32, 34),   // 42: rad4_q8
    (32, 20),   // 43: rad4_q4
    (256, 144), // 44: rad4_q4k
];

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => m.as_ref(),
            Backing::Owned(v) => v.as_slice(),
        }
    }
}

#[derive(Clone)]
enum FloatStorage {
    Owned(Vec<f32>),
    Mapped {
        backing: Arc<Backing>,
        offset: usize,
        len: usize,
    },
}

impl FloatStorage {
    fn read_f32(&self, idx: usize) -> f32 {
        match self {
            FloatStorage::Owned(v) => v[idx],
            FloatStorage::Mapped {
                backing,
                offset,
                len,
            } => {
                debug_assert!(idx < *len);
                let byte_off = offset + idx * 4;
                let s = &backing.as_slice()[byte_off..byte_off + 4];
                f32::from_le_bytes([s[0], s[1], s[2], s[3]])
            }
        }
    }

    fn as_ptr(&self) -> *const f32 {
        match self {
            FloatStorage::Owned(v) => v.as_ptr(),
            FloatStorage::Mapped { backing, offset, .. } => {
                // SAFETY: `offset` was bounds-checked against `backing.as_slice().len()` at parse.
                unsafe { backing.as_slice().as_ptr().add(*offset) as *const f32 }
            }
        }
    }

    fn copy_slice(&self, start: usize, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(self.read_f32(start + i));
        }
        out
    }
}

/// Bounds-checked little-endian forward cursor over an untrusted byte buffer.
pub struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.remaining() {
            return None;
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Some(s)
    }

    pub fn skip(&mut self, n: usize) -> bool {
        if n > self.remaining() {
            return false;
        }
        self.pos += n;
        true
    }

    pub fn u8(&mut self) -> Option<u8> {
        let b = self.take(1)?;
        Some(b[0])
    }

    pub fn u16(&mut self) -> Option<u16> {
        let b = self.take(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn i16(&mut self) -> Option<i16> {
        let b = self.take(2)?;
        Some(i16::from_le_bytes([b[0], b[1]]))
    }

    pub fn u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn i32(&mut self) -> Option<i32> {
        let b = self.take(4)?;
        Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn u64(&mut self) -> Option<u64> {
        let b = self.take(8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn i64(&mut self) -> Option<i64> {
        let b = self.take(8)?;
        Some(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn f32(&mut self) -> Option<f32> {
        let b = self.take(4)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn f64(&mut self) -> Option<f64> {
        let b = self.take(8)?;
        Some(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn gguf_str(&mut self) -> Option<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }
}

/// One tensor's activation second moments and optional per-expert activation counts.
#[derive(Clone)]
pub struct ImatrixEntry {
    pub name: String,
    pub cols: i64,
    pub n_expert: i64,
    pub ncall: i64,
    sum2: FloatStorage,
    counts: Option<FloatStorage>,
}

impl ImatrixEntry {
    pub fn sum2_ptr(&self) -> *const f32 {
        self.sum2.as_ptr()
    }

    pub fn counts_ptr(&self) -> *const f32 {
        self.counts
            .as_ref()
            .map_or(std::ptr::null(), FloatStorage::as_ptr)
    }
}

/// Parsed imatrix container (legacy or GGUF v3).
pub struct ImatrixFile {
    path: String,
    dataset: String,
    chunk_count: i64,
    chunk_size: i64,
    is_gguf: bool,
    entries: Vec<ImatrixEntry>,
    index: HashMap<String, usize>,
}

impl ImatrixFile {
    /// Opens and mmaps an imatrix file, sniffing GGUF vs legacy format.
    pub fn open(path: &Path) -> Result<Self, (i32, String)> {
        let file = File::open(path).map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        let meta = file
            .metadata()
            .map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        if meta.len() < 8 {
            return Err((
                RAD_E_FORMAT,
                format!(
                    "{}: {} bytes -- too short to be an imatrix",
                    path.display(),
                    meta.len()
                ),
            ));
        }
        // SAFETY: Read-only mapping of an immutable imatrix file.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| (RAD_E_IO, format!("{}: mmap: {e}", path.display())))?;
        Self::from_backing(path.display().to_string(), Arc::new(Backing::Mmap(mmap)))
    }

    /// Parses an imatrix from an in-memory buffer (useful for tests).
    pub fn open_bytes(label: &str, bytes: Vec<u8>) -> Result<Self, (i32, String)> {
        if bytes.len() < 8 {
            return Err((
                RAD_E_FORMAT,
                format!(
                    "{label}: {} bytes -- too short to be an imatrix",
                    bytes.len()
                ),
            ));
        }
        Self::from_backing(label.to_string(), Arc::new(Backing::Owned(bytes)))
    }

    fn from_backing(path: String, backing: Arc<Backing>) -> Result<Self, (i32, String)> {
        let raw = backing.as_slice();
        let mut out = if raw.starts_with(b"GGUF") {
            Self::read_gguf(path, backing)?
        } else {
            Self::read_legacy(path, backing)?
        };
        for (i, e) in out.entries.iter().enumerate() {
            out.index.insert(e.name.clone(), i);
        }
        Ok(out)
    }

    fn read_legacy(path: String, backing: Arc<Backing>) -> Result<Self, (i32, String)> {
        let mut c = Cursor::new(backing.as_slice());
        let Some(n_entries) = c.i32() else {
            return Err((RAD_E_FORMAT, format!("{path}: truncated legacy imatrix")));
        };
        if n_entries <= 0 || n_entries > (1 << 20) {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: not a legacy imatrix (entry count {n_entries})"),
            ));
        }

        let mut entries = Vec::with_capacity((n_entries as usize).min(1 << 16));
        for i in 0..n_entries {
            let Some(name_len) = c.i32() else {
                break;
            };
            if name_len < 0 || (name_len as usize) > c.remaining() {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry {i} has a {name_len}-byte name, which does not fit"),
                ));
            }
            let Some(np) = c.take(name_len as usize) else {
                break;
            };
            let name = String::from_utf8_lossy(np).into_owned();
            let (Some(ncall), Some(nval)) = (c.i32(), c.i32()) else {
                return Err((RAD_E_FORMAT, format!("{path}: entry '{name}' is truncated")));
            };
            if nval < 0 {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry '{name}' has negative count {nval}"),
                ));
            }
            let byte_len = (nval as usize).saturating_mul(4);
            let Some(vp) = c.take(byte_len) else {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry '{name}' claims {nval} values past end of file"),
                ));
            };
            let mut vals = Vec::with_capacity(nval as usize);
            for chunk in vp.chunks_exact(4) {
                vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            entries.push(ImatrixEntry {
                name,
                cols: nval as i64,
                n_expert: 1,
                ncall: ncall as i64,
                sum2: FloatStorage::Owned(vals),
                counts: None,
            });
        }

        if entries.is_empty() {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: truncated before the first entry"),
            ));
        }

        Ok(Self {
            path,
            dataset: String::new(),
            chunk_count: 0,
            chunk_size: 0,
            is_gguf: false,
            entries,
            index: HashMap::new(),
        })
    }

    fn read_gguf(path: String, backing: Arc<Backing>) -> Result<Self, (i32, String)> {
        let raw = backing.as_slice();
        let mut c = Cursor::new(raw);
        let (Some(magic), Some(version), Some(n_tensors), Some(n_kv)) =
            (c.take(4), c.u32(), c.u64(), c.u64())
        else {
            return Err((RAD_E_FORMAT, format!("{path}: truncated GGUF header")));
        };
        if magic != b"GGUF" || version != 3 {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: GGUF version {version}; this reader handles 3"),
            ));
        }
        const MIN_KV_BYTES: u64 = 8 + 4 + 1;
        const MIN_TENSOR_BYTES: u64 = 8 + 4 + 4 + 8;
        let rest = c.remaining() as u64;
        if n_kv > rest / MIN_KV_BYTES || n_tensors > rest / MIN_TENSOR_BYTES {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: GGUF declares too many KVs/tensors for file size"),
            ));
        }

        let mut alignment = 32u64;
        let mut chunk_count = 0i64;
        let mut chunk_size = 0i64;
        let mut dataset = String::new();
        let mut seen_keys = HashMap::<String, ()>::new();

        for _ in 0..n_kv {
            let (Some(key), Some(ty_raw)) = (c.gguf_str(), c.u32()) else {
                return Err((RAD_E_FORMAT, format!("{path}: truncated GGUF KV")));
            };
            let is_first = !seen_keys.contains_key(&key);
            seen_keys.insert(key.clone(), ());

            let mut elem_ty = ty_raw;
            let mut arr_len = 1u64;
            let mut is_array = false;
            if ty_raw == GGUF_ARR {
                is_array = true;
                let (Some(et), Some(n)) = (c.u32(), c.u64()) else {
                    return Err((RAD_E_FORMAT, format!("{path}: truncated array KV '{key}'")));
                };
                if et == GGUF_ARR {
                    return Err((RAD_E_FORMAT, format!("{path}: nested array KV '{key}'")));
                }
                let elem_min = if et == GGUF_STR {
                    8
                } else {
                    gguf_scalar_bytes(et)
                };
                if elem_min == 0 || n > (c.remaining() as u64) / (elem_min as u64) {
                    return Err((RAD_E_FORMAT, format!("{path}: invalid array KV '{key}'")));
                }
                elem_ty = et;
                arr_len = n;
            }

            let mut first_int: Option<i64> = None;
            let mut first_str: Option<String> = None;
            for j in 0..arr_len {
                match elem_ty {
                    GGUF_U8 => {
                        let v = c.u8().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                        if j == 0 { first_int = Some(v as i64); }
                    }
                    GGUF_I8 => {
                        let v = c.u8().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))? as i8;
                        if j == 0 { first_int = Some(v as i64); }
                    }
                    GGUF_BOOL => {
                        let v = c.u8().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                        if j == 0 { first_int = Some(if v != 0 { 1 } else { 0 }); }
                    }
                    GGUF_U16 => {
                        let v = c.u16().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                        if j == 0 { first_int = Some(v as i64); }
                    }
                    GGUF_I16 => {
                        let v = c.i16().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                        if j == 0 { first_int = Some(v as i64); }
                    }
                    GGUF_U32 => {
                        let v = c.u32().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                        if j == 0 { first_int = Some(v as i64); }
                    }
                    GGUF_I32 => {
                        let v = c.i32().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                        if j == 0 { first_int = Some(v as i64); }
                    }
                    GGUF_U64 => {
                        let v = c.u64().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                        if j == 0 { first_int = Some(v as i64); }
                    }
                    GGUF_I64 => {
                        let v = c.i64().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                        if j == 0 { first_int = Some(v); }
                    }
                    GGUF_F32 => {
                        c.f32().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                    }
                    GGUF_F64 => {
                        c.f64().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                    }
                    GGUF_STR => {
                        let s = c.gguf_str().ok_or((RAD_E_FORMAT, format!("{path}: truncated KV")))?;
                        if j == 0 { first_str = Some(s); }
                    }
                    _ => {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: unknown GGUF KV type {elem_ty}"),
                        ));
                    }
                }
            }

            if is_first {
                if key == "general.alignment" {
                    let al = if !is_array && elem_ty != GGUF_BOOL {
                        first_int.unwrap_or(0)
                    } else {
                        0
                    };
                    if al <= 0 || (al & (al - 1)) != 0 {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: general.alignment is not a power of two"),
                        ));
                    }
                    alignment = al as u64;
                } else if key == "imatrix.chunk_count" && !is_array && elem_ty == GGUF_U32 {
                    if let Some(v) = first_int {
                        chunk_count = v;
                    }
                } else if key == "imatrix.chunk_size" && !is_array && elem_ty == GGUF_U32 {
                    if let Some(v) = first_int {
                        chunk_size = v;
                    }
                } else if key == "imatrix.datasets" && is_array && elem_ty == GGUF_STR {
                    if let Some(s) = first_str {
                        dataset = s;
                    }
                }
            }
        }

        struct RawTensor {
            name: String,
            ggml_type: u32,
            n_dims: u32,
            ne: [i64; 4],
            offset: u64,
            bytes: u64,
        }

        let mut tensors = Vec::with_capacity((n_tensors as usize).min(1 << 16));
        let mut tensor_names = HashMap::new();
        for _ in 0..n_tensors {
            let (Some(name), Some(n_dims)) = (c.gguf_str(), c.u32()) else {
                return Err((RAD_E_FORMAT, format!("{path}: truncated GGUF tensor")));
            };
            if n_dims > 4 {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: tensor '{name}' has {n_dims} dimensions"),
                ));
            }
            let mut ne = [1i64; 4];
            for item in ne.iter_mut().take(n_dims as usize) {
                let Some(d) = c.i64() else {
                    return Err((RAD_E_FORMAT, format!("{path}: truncated dim for '{name}'")));
                };
                if d < 0 {
                    return Err((RAD_E_FORMAT, format!("{path}: negative dim in '{name}'")));
                }
                *item = d;
            }
            let (Some(ggml_type), Some(offset)) = (c.u32(), c.u64()) else {
                return Err((RAD_E_FORMAT, format!("{path}: truncated type/offset for '{name}'")));
            };
            let Some(&(blck, block_bytes)) = GGML_DTYPES.get(ggml_type as usize) else {
                return Err((RAD_E_FORMAT, format!("{path}: unknown ggml type {ggml_type}")));
            };
            if blck == 0 {
                return Err((RAD_E_FORMAT, format!("{path}: removed ggml type {ggml_type}")));
            }
            if ne[0] % blck != 0 {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: '{name}' row {} not multiple of block {blck}", ne[0]),
                ));
            }
            let mut nelem = 1u64;
            for &d in &ne {
                nelem = nelem
                    .checked_mul(d as u64)
                    .ok_or((RAD_E_FORMAT, format!("{path}: '{name}' size overflow")))?;
            }
            if nelem > i64::MAX as u64 {
                return Err((RAD_E_FORMAT, format!("{path}: '{name}' exceeds i64::MAX")));
            }
            let bytes = (nelem / (blck as u64))
                .checked_mul(block_bytes)
                .ok_or((RAD_E_FORMAT, format!("{path}: '{name}' byte size overflow")))?;

            if tensor_names.contains_key(&name) {
                return Err((RAD_E_FORMAT, format!("{path}: duplicate tensor '{name}'")));
            }
            tensor_names.insert(name.clone(), ());
            tensors.push(RawTensor {
                name,
                ggml_type,
                n_dims,
                ne,
                offset,
                bytes,
            });
        }

        let pos = c.pos() as u64;
        let mut data_off = pos
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or((
                RAD_E_FORMAT,
                format!("{path}: GGUF data offset overflow"),
            ))?;
        if data_off > raw.len() as u64 && tensors.is_empty() {
            data_off = raw.len() as u64;
        }
        if data_off > raw.len() as u64 {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: GGUF data section past end of file"),
            ));
        }

        let data_avail = (raw.len() as u64) - data_off;
        for t in &tensors {
            if t.offset > data_avail || t.bytes > data_avail - t.offset {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: tensor '{}' leaves the file", t.name),
                ));
            }
        }

        struct Partial {
            name: String,
            cols: i64,
            n_expert: i64,
            sum2: Option<FloatStorage>,
            counts: Option<FloatStorage>,
            sum2_numel: u64,
            counts_numel: u64,
        }

        let mut partials = Vec::<Partial>::new();
        let mut by_base = HashMap::<String, usize>::new();

        for t in tensors {
            let base = if let Some(b) = t.name.strip_suffix(".in_sum2") {
                if b.is_empty() {
                    continue;
                }
                (b.to_string(), true)
            } else if let Some(b) = t.name.strip_suffix(".counts") {
                if b.is_empty() {
                    continue;
                }
                (b.to_string(), false)
            } else {
                continue;
            };
            if t.ggml_type != GGML_TYPE_F32 {
                continue;
            }
            let numel = t.bytes / 4;
            let abs_off = (data_off + t.offset) as usize;
            let storage = FloatStorage::Mapped {
                backing: Arc::clone(&backing),
                offset: abs_off,
                len: numel as usize,
            };

            let idx = *by_base.entry(base.0.clone()).or_insert_with(|| {
                let i = partials.len();
                partials.push(Partial {
                    name: base.0,
                    cols: 0,
                    n_expert: 1,
                    sum2: None,
                    counts: None,
                    sum2_numel: 0,
                    counts_numel: 0,
                });
                i
            });
            let p = &mut partials[idx];
            if base.1 {
                p.sum2 = Some(storage);
                p.cols = if t.n_dims > 0 { t.ne[0] } else { 0 };
                p.n_expert = if t.n_dims > 1 { t.ne[1] } else { 1 };
                p.sum2_numel = numel;
            } else {
                p.counts = Some(storage);
                p.counts_numel = numel;
            }
        }

        let mut entries = Vec::with_capacity(partials.len());
        for mut p in partials {
            let Some(sum2) = p.sum2.take() else {
                continue;
            };
            if p.cols <= 0 || p.n_expert < 1 {
                continue;
            }
            if (p.cols as u64) > p.sum2_numel / (p.n_expert as u64) {
                continue;
            }
            let counts = if p.counts.is_some() && p.counts_numel >= (p.n_expert as u64) {
                p.counts.take()
            } else {
                None
            };
            entries.push(ImatrixEntry {
                name: p.name,
                cols: p.cols,
                n_expert: p.n_expert,
                ncall: 0,
                sum2,
                counts,
            });
        }

        Ok(Self {
            path,
            dataset,
            chunk_count,
            chunk_size,
            is_gguf: true,
            entries,
            index: HashMap::new(),
        })
    }

    pub fn find(&self, name: &str) -> Option<&ImatrixEntry> {
        self.index.get(name).map(|&i| &self.entries[i])
    }

    pub fn entries(&self) -> &[ImatrixEntry] {
        &self.entries
    }

    pub fn dataset(&self) -> &str {
        &self.dataset
    }

    pub fn chunk_count(&self) -> i64 {
        self.chunk_count
    }

    pub fn chunk_size(&self) -> i64 {
        self.chunk_size
    }

    pub fn is_gguf(&self) -> bool {
        self.is_gguf
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    /// Column importance for one expert, normalised to mean 1.0 (or uniform 1.0 if all-zero).
    pub fn importance(&self, name: &str, expert: i64) -> Option<Vec<f32>> {
        let e = self.find(name)?;
        if e.cols <= 0 || expert < 0 || expert >= e.n_expert {
            return None;
        }
        let cols = e.cols as usize;
        let start = (expert as usize) * cols;
        let mut out = e.sum2.copy_slice(start, cols);
        let sum: f64 = out.iter().map(|&v| v as f64).sum();
        let mean = sum / (cols as f64);
        if !(mean > 0.0) {
            out.fill(1.0);
            return Some(out);
        }
        let inv = (1.0 / mean) as f32;
        for v in &mut out {
            *v *= inv;
        }
        Some(out)
    }

    /// Resolves `weight` (handling optional `.weight` suffix and `<stem>.<expert>` indexing) and
    /// checks width `cols`.
    pub fn importance_for(&self, weight: &str, cols: i64) -> Option<Vec<f32>> {
        let (base, suffixed) = match weight.strip_suffix(".weight") {
            Some(b) => (b, true),
            None => (weight, false),
        };
        let look = |b: &str| -> Option<&ImatrixEntry> {
            if let Some(e) = self.find(b) {
                return Some(e);
            }
            if suffixed {
                let mut w = String::with_capacity(b.len() + 7);
                w.push_str(b);
                w.push_str(".weight");
                return self.find(&w);
            }
            None
        };

        let mut expert = 0i64;
        let e = if let Some(hit) = look(base) {
            hit
        } else {
            let dot = base.rfind('.')?;
            let tail = &base[dot + 1..];
            if tail.is_empty() {
                return None;
            }
            for b in tail.bytes() {
                if !b.is_ascii_digit() || expert > (1i64 << 40) {
                    return None;
                }
                expert = expert * 10 + (b - b'0') as i64;
            }
            look(&base[..dot])?
        };
        if e.cols != cols {
            return None;
        }
        self.importance(&e.name, expert)
    }

    /// Raw activation count for one expert, or `0.0` if absent.
    pub fn count(&self, name: &str, expert: i64) -> f64 {
        let Some(e) = self.find(name) else {
            return 0.0;
        };
        let Some(ref counts) = e.counts else {
            return 0.0;
        };
        if expert < 0 || expert >= e.n_expert {
            return 0.0;
        }
        counts.read_f32(expert as usize) as f64
    }
}

/// C ABI borrowed view of one [`ImatrixEntry`].
#[repr(C)]
pub struct RadRustImatrixEntry {
    pub name: *const u8,
    pub name_len: usize,
    pub sum2: *const f32,
    pub counts: *const f32,
    pub cols: i64,
    pub n_expert: i64,
    pub ncall: i64,
}

pub type RadRustImatrixFloatsCb =
    unsafe extern "C" fn(ctx: *mut c_void, ptr: *const f32, len: usize);

unsafe fn write_err_buf(err: *mut u8, cap: usize, msg: &str) {
    if err.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), err, n);
    *err.add(n) = 0;
}

/// C ABI wrapper for [`ImatrixFile::open`].
///
/// # Safety
/// `path` must be a valid NUL-terminated C string; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_open(
    path: *const c_char,
    out: *mut *mut ImatrixFile,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    if path.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    *out = std::ptr::null_mut();
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        write_err_buf(err, err_cap, "invalid UTF-8 path");
        return RAD_E_INVAL;
    };
    match ImatrixFile::open(Path::new(p)) {
        Ok(im) => {
            *out = Box::into_raw(Box::new(im));
            RAD_OK
        }
        Err((code, msg)) => {
            write_err_buf(err, err_cap, &msg);
            code
        }
    }
}

/// C ABI wrapper to close and free an [`ImatrixFile`].
///
/// # Safety
/// `im` must be null or a pointer returned by [`rad_rust_imatrix_open`] not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_close(im: *mut ImatrixFile) {
    if !im.is_null() {
        drop(Box::from_raw(im));
    }
}

/// # Safety
/// `im` must be null or a valid [`ImatrixFile`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_is_gguf(im: *const ImatrixFile) -> bool {
    !im.is_null() && (*im).is_gguf()
}

/// # Safety
/// `im` must be null or a valid [`ImatrixFile`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_chunk_count(im: *const ImatrixFile) -> i64 {
    if im.is_null() { 0 } else { (*im).chunk_count() }
}

/// # Safety
/// `im` must be null or a valid [`ImatrixFile`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_chunk_size(im: *const ImatrixFile) -> i64 {
    if im.is_null() { 0 } else { (*im).chunk_size() }
}

/// # Safety
/// `im` must be null or a valid [`ImatrixFile`] handle; `out_len` must be writable if non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_dataset(
    im: *const ImatrixFile,
    out_len: *mut usize,
) -> *const u8 {
    if im.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let ds = (*im).dataset();
    if !out_len.is_null() {
        *out_len = ds.len();
    }
    ds.as_ptr()
}

/// # Safety
/// `im` must be null or a valid [`ImatrixFile`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_entry_count(im: *const ImatrixFile) -> usize {
    if im.is_null() { 0 } else { (*im).entries().len() }
}

/// # Safety
/// `im` must be a valid [`ImatrixFile`] handle; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_entry_get(
    im: *const ImatrixFile,
    idx: usize,
    out: *mut RadRustImatrixEntry,
) -> bool {
    if im.is_null() || out.is_null() {
        return false;
    }
    let Some(e) = (*im).entries().get(idx) else {
        return false;
    };
    *out = RadRustImatrixEntry {
        name: e.name.as_ptr(),
        name_len: e.name.len(),
        sum2: e.sum2_ptr(),
        counts: e.counts_ptr(),
        cols: e.cols,
        n_expert: e.n_expert,
        ncall: e.ncall,
    };
    true
}

/// C ABI wrapper for [`ImatrixFile::importance`]. If `on_floats` is null, only checks availability.
///
/// # Safety
/// `im` must be a valid [`ImatrixFile`] handle; `name` must be valid for `name_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_importance(
    im: *const ImatrixFile,
    name: *const u8,
    name_len: usize,
    expert: i64,
    on_floats: Option<RadRustImatrixFloatsCb>,
    ctx: *mut c_void,
) -> bool {
    if im.is_null() || (name_len > 0 && name.is_null()) {
        return false;
    }
    let name_bytes = if name_len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(name, name_len)
    };
    let Ok(name_str) = std::str::from_utf8(name_bytes) else {
        return false;
    };
    let Some(vals) = (*im).importance(name_str, expert) else {
        return false;
    };
    if let Some(cb) = on_floats {
        cb(ctx, vals.as_ptr(), vals.len());
    }
    true
}

/// C ABI wrapper for [`ImatrixFile::importance_for`]. If `on_floats` is null, only checks.
///
/// # Safety
/// `im` must be a valid [`ImatrixFile`] handle; `weight` must be valid for `weight_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_importance_for(
    im: *const ImatrixFile,
    weight: *const u8,
    weight_len: usize,
    cols: i64,
    on_floats: Option<RadRustImatrixFloatsCb>,
    ctx: *mut c_void,
) -> bool {
    if im.is_null() || (weight_len > 0 && weight.is_null()) {
        return false;
    }
    let w_bytes = if weight_len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(weight, weight_len)
    };
    let Ok(w_str) = std::str::from_utf8(w_bytes) else {
        return false;
    };
    let Some(vals) = (*im).importance_for(w_str, cols) else {
        return false;
    };
    if let Some(cb) = on_floats {
        cb(ctx, vals.as_ptr(), vals.len());
    }
    true
}

/// C ABI wrapper for [`ImatrixFile::count`].
///
/// # Safety
/// `im` must be null or valid; `name` must be valid for `name_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_imatrix_count(
    im: *const ImatrixFile,
    name: *const u8,
    name_len: usize,
    expert: i64,
) -> f64 {
    if im.is_null() || (name_len > 0 && name.is_null()) {
        return 0.0;
    }
    let name_bytes = if name_len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(name, name_len)
    };
    let Ok(name_str) = std::str::from_utf8(name_bytes) else {
        return 0.0;
    };
    (*im).count(name_str, expert)
}

fn gguf_scalar_bytes(t: u32) -> usize {
    match t {
        GGUF_U8 | GGUF_I8 | GGUF_BOOL => 1,
        GGUF_U16 | GGUF_I16 => 2,
        GGUF_U32 | GGUF_I32 | GGUF_F32 => 4,
        GGUF_U64 | GGUF_I64 | GGUF_F64 => 8,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn legacy_imatrix_reads_unaligned_floats_and_normalizes() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1i32.to_le_bytes()); // n_entries
        let name = b"blk.0.attn_q";
        buf.extend_from_slice(&(name.len() as i32).to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&10i32.to_le_bytes()); // ncall
        buf.extend_from_slice(&2i32.to_le_bytes()); // nval
        buf.extend_from_slice(&2.0f32.to_le_bytes());
        buf.extend_from_slice(&6.0f32.to_le_bytes());

        let im = ImatrixFile::open_bytes("legacy.imatrix", buf).unwrap();
        assert!(!im.is_gguf());
        assert_eq!(im.entries().len(), 1);
        let imp = im.importance_for("blk.0.attn_q.weight", 2).unwrap();
        assert!((imp[0] - 0.5).abs() < 1e-6);
        assert!((imp[1] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn gguf_imatrix_reads_experts_and_counts() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&2u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&2u64.to_le_bytes()); // n_kv

        // KV 1: imatrix.chunk_count = 4
        push_gguf_str(&mut buf, "imatrix.chunk_count");
        buf.extend_from_slice(&GGUF_U32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());

        // KV 2: general.alignment = 1 (unaligned test)
        push_gguf_str(&mut buf, "general.alignment");
        buf.extend_from_slice(&GGUF_U32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());

        // Tensor 0: blk.1.ffn_down_exps.in_sum2 [2, 2] -> 16 bytes at offset 0
        push_gguf_str(&mut buf, "blk.1.ffn_down_exps.in_sum2");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&2i64.to_le_bytes());
        buf.extend_from_slice(&2i64.to_le_bytes());
        buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: blk.1.ffn_down_exps.counts [1, 2] -> 8 bytes at offset 16
        push_gguf_str(&mut buf, "blk.1.ffn_down_exps.counts");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&1i64.to_le_bytes());
        buf.extend_from_slice(&2i64.to_le_bytes());
        buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
        buf.extend_from_slice(&16u64.to_le_bytes());

        // Data section: sum2 expert 0 = [1, 3], expert 1 = [4, 4]; counts = [12, 34]
        for v in [1.0f32, 3.0, 4.0, 4.0, 12.0, 34.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let im = ImatrixFile::open_bytes("test.imatrix.gguf", buf).unwrap();
        assert!(im.is_gguf());
        assert_eq!(im.chunk_count(), 4);
        let imp0 = im.importance_for("blk.1.ffn_down_exps.0.weight", 2).unwrap();
        assert!((imp0[0] - 0.5).abs() < 1e-6);
        assert!((imp0[1] - 1.5).abs() < 1e-6);
        let imp1 = im.importance_for("blk.1.ffn_down_exps.1.weight", 2).unwrap();
        assert!((imp1[0] - 1.0).abs() < 1e-6);
        assert_eq!(im.count("blk.1.ffn_down_exps", 1), 34.0);
    }
}
