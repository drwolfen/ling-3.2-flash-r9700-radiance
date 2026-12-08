//! Bounds-checked GGUF v2/v3 container reader and dtype mapping (`gguf.h` / `gguf.cpp`).

use std::collections::HashMap;
use std::ffi::{c_char, CStr, CString};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::OnceLock;

use rad_core::{RAD_E_FORMAT, RAD_E_INVAL, RAD_E_IO, RAD_OK};

// Radiance dtype constants matching `abi/rad_types.h`.
pub const RAD_DT_INVALID: u32 = 0;
pub const RAD_F32: u32 = 1;
pub const RAD_F16: u32 = 2;
pub const RAD_BF16: u32 = 3;
pub const RAD_I8: u32 = 8;
pub const RAD_I16: u32 = 10;
pub const RAD_I32: u32 = 11;
pub const RAD_I64: u32 = 12;

/// GGUF value type numbering (wire values).
pub const GGUF_U8: u32 = 0;
pub const GGUF_I8: u32 = 1;
pub const GGUF_U16: u32 = 2;
pub const GGUF_I16: u32 = 3;
pub const GGUF_U32: u32 = 4;
pub const GGUF_I32: u32 = 5;
pub const GGUF_F32: u32 = 6;
pub const GGUF_BOOL: u32 = 7;
pub const GGUF_STR: u32 = 8;
pub const GGUF_ARR: u32 = 9;
pub const GGUF_U64: u32 = 10;
pub const GGUF_I64: u32 = 11;
pub const GGUF_F64: u32 = 12;

/// Block geometry for a ggml dtype. `blck == 0` marks a removed or unknown type.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GgufDtype {
    pub blck: i32,
    pub block_bytes: usize,
    pub name: Option<&'static str>,
}

/// Exact 45-entry table matching `gguf.cpp:18-64`.
pub static K_DTYPES: [GgufDtype; 45] = [
    GgufDtype { blck: 1, block_bytes: 4, name: Some("f32") },        // 0
    GgufDtype { blck: 1, block_bytes: 2, name: Some("f16") },        // 1
    GgufDtype { blck: 32, block_bytes: 18, name: Some("q4_0") },     // 2
    GgufDtype { blck: 32, block_bytes: 20, name: Some("q4_1") },     // 3
    GgufDtype { blck: 0, block_bytes: 0, name: None },               // 4 removed
    GgufDtype { blck: 0, block_bytes: 0, name: None },               // 5 removed
    GgufDtype { blck: 32, block_bytes: 22, name: Some("q5_0") },     // 6
    GgufDtype { blck: 32, block_bytes: 24, name: Some("q5_1") },     // 7
    GgufDtype { blck: 32, block_bytes: 34, name: Some("q8_0") },     // 8
    GgufDtype { blck: 32, block_bytes: 36, name: Some("q8_1") },     // 9
    GgufDtype { blck: 256, block_bytes: 84, name: Some("q2_K") },    // 10
    GgufDtype { blck: 256, block_bytes: 110, name: Some("q3_K") },   // 11
    GgufDtype { blck: 256, block_bytes: 144, name: Some("q4_K") },   // 12
    GgufDtype { blck: 256, block_bytes: 176, name: Some("q5_K") },   // 13
    GgufDtype { blck: 256, block_bytes: 210, name: Some("q6_K") },   // 14
    GgufDtype { blck: 256, block_bytes: 292, name: Some("q8_K") },   // 15
    GgufDtype { blck: 256, block_bytes: 66, name: Some("iq2_xxs") }, // 16
    GgufDtype { blck: 256, block_bytes: 74, name: Some("iq2_xs") },  // 17
    GgufDtype { blck: 256, block_bytes: 98, name: Some("iq3_xxs") }, // 18
    GgufDtype { blck: 256, block_bytes: 50, name: Some("iq1_s") },   // 19
    GgufDtype { blck: 32, block_bytes: 18, name: Some("iq4_nl") },   // 20
    GgufDtype { blck: 256, block_bytes: 110, name: Some("iq3_s") },  // 21
    GgufDtype { blck: 256, block_bytes: 82, name: Some("iq2_s") },   // 22
    GgufDtype { blck: 256, block_bytes: 136, name: Some("iq4_xs") }, // 23
    GgufDtype { blck: 1, block_bytes: 1, name: Some("i8") },         // 24
    GgufDtype { blck: 1, block_bytes: 2, name: Some("i16") },        // 25
    GgufDtype { blck: 1, block_bytes: 4, name: Some("i32") },        // 26
    GgufDtype { blck: 1, block_bytes: 8, name: Some("i64") },        // 27
    GgufDtype { blck: 1, block_bytes: 8, name: Some("f64") },        // 28
    GgufDtype { blck: 256, block_bytes: 56, name: Some("iq1_m") },   // 29
    GgufDtype { blck: 1, block_bytes: 2, name: Some("bf16") },       // 30
    GgufDtype { blck: 0, block_bytes: 0, name: None },               // 31 removed
    GgufDtype { blck: 0, block_bytes: 0, name: None },               // 32 removed
    GgufDtype { blck: 0, block_bytes: 0, name: None },               // 33 removed
    GgufDtype { blck: 256, block_bytes: 54, name: Some("tq1_0") },   // 34
    GgufDtype { blck: 256, block_bytes: 66, name: Some("tq2_0") },   // 35
    GgufDtype { blck: 0, block_bytes: 0, name: None },               // 36 removed
    GgufDtype { blck: 0, block_bytes: 0, name: None },               // 37 removed
    GgufDtype { blck: 0, block_bytes: 0, name: None },               // 38 removed
    GgufDtype { blck: 32, block_bytes: 17, name: Some("mxfp4") },    // 39
    GgufDtype { blck: 64, block_bytes: 36, name: Some("nvfp4") },    // 40
    GgufDtype { blck: 128, block_bytes: 18, name: Some("q1_0") },    // 41
    GgufDtype { blck: 32, block_bytes: 34, name: Some("rad4_q8") },  // 42
    GgufDtype { blck: 32, block_bytes: 20, name: Some("rad4_q4") },  // 43
    GgufDtype { blck: 256, block_bytes: 144, name: Some("rad4_q4k") }, // 44
];

/// Lookup block geometry for `ggml_type`; returns `None` if out of range or removed.
#[inline]
pub fn gguf_dtype(ggml_type: u32) -> Option<&'static GgufDtype> {
    let dt = K_DTYPES.get(ggml_type as usize)?;
    if dt.blck == 0 {
        None
    } else {
        Some(dt)
    }
}

/// Map a ggml dtype onto `RAD_*` where bytes agree, or `RAD_DT_INVALID` for block-quantised types.
#[inline]
pub fn gguf_to_rad_dtype(ggml_type: u32) -> u32 {
    match ggml_type {
        0 => RAD_F32,
        1 => RAD_F16,
        24 => RAD_I8,
        25 => RAD_I16,
        26 => RAD_I32,
        27 => RAD_I64,
        30 => RAD_BF16,
        _ => RAD_DT_INVALID,
    }
}

/// One GGUF metadata entry. Scalars are stored as one-element vectors.
#[derive(Clone, Debug)]
pub struct GgufKV {
    pub key: String,
    pub val_type: u32,
    pub is_array: bool,
    pub i: Vec<i64>,
    pub f: Vec<f64>,
    pub s: Vec<String>,
}

/// One GGUF tensor directory row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensor {
    pub name: String,
    pub ggml_type: u32,
    pub n_dims: u32,
    pub ne: [i64; 4],
    pub offset: u64,
    pub bytes: u64,
}

enum Backing {
    Owned(Vec<u8>),
    Mmap { ptr: *mut u8, len: usize },
}

// SAFETY: `Mmap` is a read-only private mapping (`PROT_READ, MAP_PRIVATE`) and is never mutated.
unsafe impl Send for Backing {}
// SAFETY: `Mmap` is immutable after creation.
unsafe impl Sync for Backing {}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Backing::Owned(v) => v.as_slice(),
            // SAFETY: `ptr` is valid for `len` bytes until `Drop` unmaps it.
            Backing::Mmap { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Mmap { ptr, len } = *self {
            if !ptr.is_null() && len > 0 {
                // SAFETY: `ptr` and `len` came directly from `libc::mmap`.
                unsafe {
                    libc::munmap(ptr.cast(), len);
                }
            }
        }
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    off: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, off: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.off
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], i32> {
        if n > self.remaining() {
            return Err(RAD_E_FORMAT);
        }
        let s = &self.buf[self.off..self.off + n];
        self.off += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, i32> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8, i32> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16, i32> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn i16(&mut self) -> Result<i16, i32> {
        let s = self.take(2)?;
        Ok(i16::from_le_bytes([s[0], s[1]]))
    }

    fn u32(&mut self) -> Result<u32, i32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn i32(&mut self) -> Result<i32, i32> {
        let s = self.take(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64(&mut self) -> Result<u64, i32> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn i64(&mut self) -> Result<i64, i32> {
        let s = self.take(8)?;
        Ok(i64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn f32(&mut self) -> Result<f32, i32> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn f64(&mut self) -> Result<f64, i32> {
        let s = self.take(8)?;
        Ok(f64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn str(&mut self) -> Result<String, i32> {
        let n = self.u64()?;
        let len = usize::try_from(n).map_err(|_| RAD_E_FORMAT)?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| RAD_E_FORMAT)
    }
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

const K_MIN_KV_BYTES: u64 = 8 + 4 + 1;
const K_MIN_TENSOR_BYTES: u64 = 8 + 2 * 4 + 8;

fn reserve_hint(n: u64) -> usize {
    n.min(1u64 << 16) as usize
}

fn read_scalar(c: &mut Cursor<'_>, t: u32, kv: &mut GgufKV) -> Result<(), i32> {
    match t {
        GGUF_U8 => kv.i.push(c.u8()? as i64),
        GGUF_I8 => kv.i.push(c.i8()? as i64),
        GGUF_BOOL => kv.i.push(if c.i8()? != 0 { 1 } else { 0 }),
        GGUF_U16 => kv.i.push(c.u16()? as i64),
        GGUF_I16 => kv.i.push(c.i16()? as i64),
        GGUF_U32 => kv.i.push(c.u32()? as i64),
        GGUF_I32 => kv.i.push(c.i32()? as i64),
        GGUF_U64 => kv.i.push(c.u64()? as i64),
        GGUF_I64 => kv.i.push(c.i64()?),
        GGUF_F32 => kv.f.push(c.f32()? as f64),
        GGUF_F64 => kv.f.push(c.f64()?),
        GGUF_STR => kv.s.push(c.str()?),
        _ => return Err(RAD_E_FORMAT),
    }
    Ok(())
}

/// Bounds-checked GGUF v2/v3 reader.
pub struct GgufFile {
    path: String,
    backing: Backing,
    file_bytes: u64,
    version: u32,
    alignment: u64,
    data_off: u64,
    kv: Vec<GgufKV>,
    tensors: Vec<GgufTensor>,
    kv_index: HashMap<String, usize>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    /// Mmap and parse a GGUF file on disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, i32> {
        let p = path.as_ref();
        let label = p.to_string_lossy().into_owned();
        let file = File::open(p).map_err(|_| RAD_E_IO)?;
        let meta = file.metadata().map_err(|_| RAD_E_IO)?;
        let len_u64 = meta.len();
        if len_u64 == 0 {
            return Err(RAD_E_IO);
        }
        let len = usize::try_from(len_u64).map_err(|_| RAD_E_IO)?;
        // SAFETY: `file` is open and `len > 0`. Mapping is read-only private.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        drop(file);
        if ptr == libc::MAP_FAILED {
            return Err(RAD_E_IO);
        }
        let backing = Backing::Mmap {
            ptr: ptr.cast(),
            len,
        };
        Self::parse(backing, label, true)
    }

    /// Parse a GGUF buffer already in memory.
    pub fn open_bytes(
        bytes: Vec<u8>,
        label: impl Into<String>,
        require_tensor_alignment: bool,
    ) -> Result<Self, i32> {
        if bytes.is_empty() {
            return Err(RAD_E_IO);
        }
        Self::parse(Backing::Owned(bytes), label.into(), require_tensor_alignment)
    }

    fn parse(
        backing: Backing,
        path: String,
        require_tensor_alignment: bool,
    ) -> Result<Self, i32> {
        let slice = backing.as_slice();
        let file_bytes = slice.len() as u64;
        let mut c = Cursor::new(slice);

        let magic = c.take(4)?;
        if magic != b"GGUF" {
            return Err(RAD_E_FORMAT);
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err(RAD_E_FORMAT);
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;

        let rest = c.remaining() as u64;
        if n_kv > rest / K_MIN_KV_BYTES || n_tensors > rest / K_MIN_TENSOR_BYTES {
            return Err(RAD_E_FORMAT);
        }

        let mut kv = Vec::with_capacity(reserve_hint(n_kv));
        let mut kv_index = HashMap::with_capacity(reserve_hint(n_kv));

        for _ in 0..n_kv {
            let key = c.str()?;
            let mut t = c.u32()?;
            let mut is_array = false;
            let mut n = 1u64;
            if t == GGUF_ARR {
                is_array = true;
                t = c.u32()?;
                n = c.u64()?;
                if t == GGUF_ARR {
                    return Err(RAD_E_FORMAT);
                }
                let w = if t == GGUF_STR {
                    8
                } else {
                    gguf_scalar_bytes(t)
                };
                if w == 0 {
                    return Err(RAD_E_FORMAT);
                }
                if n > (c.remaining() as u64) / (w as u64) {
                    return Err(RAD_E_FORMAT);
                }
            }
            let mut entry = GgufKV {
                key,
                val_type: t,
                is_array,
                i: Vec::new(),
                f: Vec::new(),
                s: Vec::new(),
            };
            match t {
                GGUF_STR => entry.s.reserve(reserve_hint(n)),
                GGUF_F32 | GGUF_F64 => entry.f.reserve(reserve_hint(n)),
                _ => entry.i.reserve(reserve_hint(n)),
            }
            for _ in 0..n {
                read_scalar(&mut c, t, &mut entry)?;
            }
            kv_index.entry(entry.key.clone()).or_insert(kv.len());
            kv.push(entry);
        }

        let mut alignment = 32u64;
        if let Some(&idx) = kv_index.get("general.alignment") {
            let a = &kv[idx];
            let al = if !a.is_array && a.val_type != GGUF_BOOL && a.i.len() == 1 {
                a.i[0]
            } else {
                0
            };
            if al <= 0 || (al & (al - 1)) != 0 {
                return Err(RAD_E_FORMAT);
            }
            alignment = al as u64;
        }

        let mut tensors = Vec::with_capacity(reserve_hint(n_tensors));
        let mut tensor_index = HashMap::with_capacity(reserve_hint(n_tensors));

        for _ in 0..n_tensors {
            let name = c.str()?;
            let n_dims = c.u32()?;
            if n_dims > 4 {
                return Err(RAD_E_FORMAT);
            }
            let mut ne = [1i64; 4];
            for d in 0..n_dims as usize {
                let dim = c.i64()?;
                if dim < 0 {
                    return Err(RAD_E_FORMAT);
                }
                ne[d] = dim;
            }
            let ggml_type = c.u32()?;
            let offset = c.u64()?;
            let dt = gguf_dtype(ggml_type).ok_or(RAD_E_FORMAT)?;
            if ne[0] % (dt.blck as i64) != 0 {
                return Err(RAD_E_FORMAT);
            }

            let mut nelem = 1u64;
            for &dim in &ne {
                nelem = nelem.checked_mul(dim as u64).ok_or(RAD_E_FORMAT)?;
            }
            if nelem > i64::MAX as u64 {
                return Err(RAD_E_FORMAT);
            }
            let bytes = (nelem / (dt.blck as u64))
                .checked_mul(dt.block_bytes as u64)
                .ok_or(RAD_E_FORMAT)?;

            if tensor_index.contains_key(&name) {
                return Err(RAD_E_FORMAT);
            }
            tensor_index.insert(name.clone(), tensors.len());
            tensors.push(GgufTensor {
                name,
                ggml_type,
                n_dims,
                ne,
                offset,
                bytes,
            });
        }

        let mut data_off = (c.off as u64)
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or(RAD_E_FORMAT)?;
        if data_off > file_bytes && tensors.is_empty() {
            data_off = file_bytes;
        }
        if data_off > file_bytes {
            return Err(RAD_E_FORMAT);
        }

        let avail = file_bytes - data_off;
        for ti in &tensors {
            if require_tensor_alignment && ti.offset % alignment != 0 {
                return Err(RAD_E_FORMAT);
            }
            if ti.offset > avail || ti.bytes > avail - ti.offset {
                return Err(RAD_E_FORMAT);
            }
        }

        Ok(Self {
            path,
            backing,
            file_bytes,
            version,
            alignment,
            data_off,
            kv,
            tensors,
            kv_index,
            tensor_index,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn data_off(&self) -> u64 {
        self.data_off
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn kv(&self) -> &[GgufKV] {
        &self.kv
    }

    pub fn tensors(&self) -> &[GgufTensor] {
        &self.tensors
    }

    pub fn find(&self, key: &str) -> Option<&GgufKV> {
        self.kv_index.get(key).map(|&idx| &self.kv[idx])
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.find(key)?.i.first().copied()
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.find(key)?.f.first().copied()
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.find(key)?.s.first().map(String::as_str)
    }

    pub fn get_strs(&self, key: &str) -> Option<&[String]> {
        let e = self.find(key)?;
        if e.val_type != GGUF_STR {
            return None;
        }
        Some(&e.s)
    }

    pub fn get_i64s(&self, key: &str) -> Option<&[i64]> {
        let e = self.find(key)?;
        if e.i.is_empty() {
            return None;
        }
        Some(&e.i)
    }

    pub fn get_f32s(&self, key: &str) -> Option<Vec<f32>> {
        let e = self.find(key)?;
        if e.f.is_empty() {
            return None;
        }
        Some(e.f.iter().map(|&v| v as f32).collect())
    }

    /// Bounds-checked slice of a tensor's raw bytes.
    pub fn tensor_data(&self, t: &GgufTensor) -> Option<&[u8]> {
        let start = self.data_off.checked_add(t.offset)? as usize;
        let len = usize::try_from(t.bytes).ok()?;
        let end = start.checked_add(len)?;
        self.backing.as_slice().get(start..end)
    }
}

// ================================================================== C ABI

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_dtype_info(
    ggml_type: u32,
    out_blck: *mut i32,
    out_block_bytes: *mut usize,
) -> bool {
    match gguf_dtype(ggml_type) {
        Some(dt) => {
            if !out_blck.is_null() {
                *out_blck = dt.blck;
            }
            if !out_block_bytes.is_null() {
                *out_block_bytes = dt.block_bytes;
            }
            true
        }
        None => false,
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_gguf_to_rad_dtype(ggml_type: u32) -> u32 {
    gguf_to_rad_dtype(ggml_type)
}

unsafe fn set_err(out_err: *mut i32, code: i32) {
    if !out_err.is_null() {
        *out_err = code;
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_open(
    path: *const c_char,
    out_err: *mut i32,
) -> *mut GgufFile {
    if path.is_null() {
        set_err(out_err, RAD_E_INVAL);
        return std::ptr::null_mut();
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        set_err(out_err, RAD_E_INVAL);
        return std::ptr::null_mut();
    };
    match GgufFile::open(p) {
        Ok(g) => {
            set_err(out_err, RAD_OK);
            Box::into_raw(Box::new(g))
        }
        Err(e) => {
            set_err(out_err, e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_open_bytes(
    bytes: *const u8,
    len: usize,
    label: *const c_char,
    require_tensor_alignment: bool,
    out_err: *mut i32,
) -> *mut GgufFile {
    if bytes.is_null() && len > 0 {
        set_err(out_err, RAD_E_INVAL);
        return std::ptr::null_mut();
    }
    let lbl = if label.is_null() {
        "<memory>".to_owned()
    } else {
        CStr::from_ptr(label).to_string_lossy().into_owned()
    };
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(bytes, len)
    };
    match GgufFile::open_bytes(slice.to_vec(), lbl, require_tensor_alignment) {
        Ok(g) => {
            set_err(out_err, RAD_OK);
            Box::into_raw(Box::new(g))
        }
        Err(e) => {
            set_err(out_err, e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_close(g: *mut GgufFile) {
    if !g.is_null() {
        drop(Box::from_raw(g));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_version(g: *const GgufFile) -> u32 {
    if g.is_null() { 0 } else { (*g).version() }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_alignment(g: *const GgufFile) -> u64 {
    if g.is_null() { 0 } else { (*g).alignment() }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_data_off(g: *const GgufFile) -> u64 {
    if g.is_null() { 0 } else { (*g).data_off() }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_file_bytes(g: *const GgufFile) -> u64 {
    if g.is_null() { 0 } else { (*g).file_bytes() }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_kv_count(g: *const GgufFile) -> usize {
    if g.is_null() { 0 } else { (*g).kv().len() }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_tensor_count(g: *const GgufFile) -> usize {
    if g.is_null() { 0 } else { (*g).tensors().len() }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_get_i64(
    g: *const GgufFile,
    key: *const c_char,
    out: *mut i64,
) -> bool {
    if g.is_null() || key.is_null() || out.is_null() {
        return false;
    }
    let Ok(k) = CStr::from_ptr(key).to_str() else {
        return false;
    };
    match (*g).get_i64(k) {
        Some(v) => {
            *out = v;
            true
        }
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_get_f64(
    g: *const GgufFile,
    key: *const c_char,
    out: *mut f64,
) -> bool {
    if g.is_null() || key.is_null() || out.is_null() {
        return false;
    }
    let Ok(k) = CStr::from_ptr(key).to_str() else {
        return false;
    };
    match (*g).get_f64(k) {
        Some(v) => {
            *out = v;
            true
        }
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_tensor_data(
    g: *const GgufFile,
    name: *const c_char,
    out_bytes: *mut u64,
) -> *const u8 {
    if g.is_null() || name.is_null() {
        return std::ptr::null();
    }
    let Ok(n) = CStr::from_ptr(name).to_str() else {
        return std::ptr::null();
    };
    let Some(t) = (*g).tensor(n) else {
        return std::ptr::null();
    };
    let Some(data) = (*g).tensor_data(t) else {
        return std::ptr::null();
    };
    if !out_bytes.is_null() {
        *out_bytes = data.len() as u64;
    }
    data.as_ptr()
}

fn dtype_cname(ggml_type: u32) -> *const c_char {
    static CNAMES: OnceLock<Vec<Option<CString>>> = OnceLock::new();
    let table = CNAMES.get_or_init(|| {
        K_DTYPES
            .iter()
            .map(|dt| dt.name.map(|s| CString::new(s).expect("static dtype name")))
            .collect()
    });
    table
        .get(ggml_type as usize)
        .and_then(|o| o.as_ref())
        .map_or(std::ptr::null(), |s| s.as_ptr())
}

#[no_mangle]
pub extern "C" fn rad_rust_gguf_dtype_count() -> usize {
    K_DTYPES.len()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_dtype_cinfo(
    ggml_type: u32,
    out_blck: *mut i32,
    out_block_bytes: *mut usize,
    out_name: *mut *const c_char,
) -> bool {
    match gguf_dtype(ggml_type) {
        Some(dt) => {
            if !out_blck.is_null() {
                *out_blck = dt.blck;
            }
            if !out_block_bytes.is_null() {
                *out_block_bytes = dt.block_bytes;
            }
            if !out_name.is_null() {
                *out_name = dtype_cname(ggml_type);
            }
            true
        }
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_base(g: *const GgufFile) -> *const u8 {
    if g.is_null() {
        std::ptr::null()
    } else {
        (*g).backing.as_slice().as_ptr()
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_kv_at(
    g: *const GgufFile,
    idx: usize,
    out_key: *mut *const u8,
    out_key_len: *mut usize,
    out_type: *mut u32,
    out_is_array: *mut bool,
    out_i: *mut *const i64,
    out_i_len: *mut usize,
    out_f: *mut *const f64,
    out_f_len: *mut usize,
    out_s_len: *mut usize,
) -> bool {
    if g.is_null() {
        return false;
    }
    let Some(kv) = (*g).kv().get(idx) else {
        return false;
    };
    if !out_key.is_null() {
        *out_key = kv.key.as_ptr();
    }
    if !out_key_len.is_null() {
        *out_key_len = kv.key.len();
    }
    if !out_type.is_null() {
        *out_type = kv.val_type;
    }
    if !out_is_array.is_null() {
        *out_is_array = kv.is_array;
    }
    if !out_i.is_null() {
        *out_i = kv.i.as_ptr();
    }
    if !out_i_len.is_null() {
        *out_i_len = kv.i.len();
    }
    if !out_f.is_null() {
        *out_f = kv.f.as_ptr();
    }
    if !out_f_len.is_null() {
        *out_f_len = kv.f.len();
    }
    if !out_s_len.is_null() {
        *out_s_len = kv.s.len();
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_kv_str_at(
    g: *const GgufFile,
    kv_idx: usize,
    str_idx: usize,
    out_ptr: *mut *const u8,
    out_len: *mut usize,
) -> bool {
    if g.is_null() {
        return false;
    }
    let Some(kv) = (*g).kv().get(kv_idx) else {
        return false;
    };
    let Some(s) = kv.s.get(str_idx) else {
        return false;
    };
    if !out_ptr.is_null() {
        *out_ptr = s.as_ptr();
    }
    if !out_len.is_null() {
        *out_len = s.len();
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gguf_tensor_at(
    g: *const GgufFile,
    idx: usize,
    out_name: *mut *const u8,
    out_name_len: *mut usize,
    out_type: *mut u32,
    out_n_dims: *mut u32,
    out_ne: *mut i64,
    out_offset: *mut u64,
    out_bytes: *mut u64,
) -> bool {
    if g.is_null() {
        return false;
    }
    let Some(t) = (*g).tensors().get(idx) else {
        return false;
    };
    if !out_name.is_null() {
        *out_name = t.name.as_ptr();
    }
    if !out_name_len.is_null() {
        *out_name_len = t.name.len();
    }
    if !out_type.is_null() {
        *out_type = t.ggml_type;
    }
    if !out_n_dims.is_null() {
        *out_n_dims = t.n_dims;
    }
    if !out_ne.is_null() {
        std::ptr::copy_nonoverlapping(t.ne.as_ptr(), out_ne, 4);
    }
    if !out_offset.is_null() {
        *out_offset = t.offset;
    }
    if !out_bytes.is_null() {
        *out_bytes = t.bytes;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_valid_gguf(version: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&version.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
        b.extend_from_slice(&3u64.to_le_bytes()); // n_kv

        // KV 0: general.architecture = "qwen"
        push_str(&mut b, "general.architecture");
        b.extend_from_slice(&GGUF_STR.to_le_bytes());
        push_str(&mut b, "qwen");

        // KV 1: test.u32 = 42
        push_str(&mut b, "test.u32");
        b.extend_from_slice(&GGUF_U32.to_le_bytes());
        b.extend_from_slice(&42u32.to_le_bytes());

        // KV 2: test.arr = [1.5f32, 2.5f32]
        push_str(&mut b, "test.arr");
        b.extend_from_slice(&GGUF_ARR.to_le_bytes());
        b.extend_from_slice(&GGUF_F32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&1.5f32.to_le_bytes());
        b.extend_from_slice(&2.5f32.to_le_bytes());

        // Tensor 0: "w" [4] f32 at offset 0 (16 bytes)
        push_str(&mut b, "w");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&4i64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // f32
        b.extend_from_slice(&0u64.to_le_bytes()); // offset

        // Align up to 32 bytes
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn dtype_table_and_rad_mapping() {
        assert_eq!(K_DTYPES.len(), 45);
        assert_eq!(gguf_dtype(0).unwrap().name, Some("f32"));
        assert_eq!(gguf_dtype(12).unwrap().blck, 256);
        assert_eq!(gguf_dtype(12).unwrap().block_bytes, 144);
        assert_eq!(gguf_dtype(44).unwrap().name, Some("rad4_q4k"));
        assert!(gguf_dtype(4).is_none());
        assert!(gguf_dtype(45).is_none());

        assert_eq!(gguf_to_rad_dtype(0), RAD_F32);
        assert_eq!(gguf_to_rad_dtype(1), RAD_F16);
        assert_eq!(gguf_to_rad_dtype(24), RAD_I8);
        assert_eq!(gguf_to_rad_dtype(25), RAD_I16);
        assert_eq!(gguf_to_rad_dtype(26), RAD_I32);
        assert_eq!(gguf_to_rad_dtype(27), RAD_I64);
        assert_eq!(gguf_to_rad_dtype(30), RAD_BF16);
        assert_eq!(gguf_to_rad_dtype(12), RAD_DT_INVALID);
    }

    #[test]
    fn parse_valid_v2_v3_and_mmap_file() {
        for ver in [2u32, 3u32] {
            let bytes = build_valid_gguf(ver);
            let g = GgufFile::open_bytes(bytes.clone(), "mem.gguf", true).unwrap();
            assert_eq!(g.version(), ver);
            assert_eq!(g.alignment(), 32);
            assert_eq!(g.get_str("general.architecture"), Some("qwen"));
            assert_eq!(g.get_i64("test.u32"), Some(42));
            assert_eq!(g.get_f32s("test.arr"), Some(vec![1.5, 2.5]));
            let t = g.tensor("w").unwrap();
            assert_eq!(t.ne, [4, 1, 1, 1]);
            assert_eq!(t.bytes, 16);
            let data = g.tensor_data(t).unwrap();
            assert_eq!(data.len(), 16);
            assert_eq!(f32::from_le_bytes(data[12..16].try_into().unwrap()), 4.0);
        }

        // Also test disk mmap open + C ABI
        let tmp = std::env::temp_dir().join(format!("rad_text_test_{}.gguf", std::process::id()));
        std::fs::write(&tmp, build_valid_gguf(3)).unwrap();
        let g = GgufFile::open(&tmp).unwrap();
        assert_eq!(g.tensors().len(), 1);

        unsafe {
            let cpath = CString::new(tmp.to_str().unwrap()).unwrap();
            let mut err = 0;
            let cg = rad_rust_gguf_open(cpath.as_ptr(), &mut err);
            assert_eq!(err, RAD_OK);
            assert!(!cg.is_null());
            assert_eq!(rad_rust_gguf_version(cg), 3);
            assert_eq!(rad_rust_gguf_kv_count(cg), 3);
            assert_eq!(rad_rust_gguf_tensor_count(cg), 1);

            let k = CString::new("test.u32").unwrap();
            let mut iv = 0i64;
            assert!(rad_rust_gguf_get_i64(cg, k.as_ptr(), &mut iv));
            assert_eq!(iv, 42);

            let tn = CString::new("w").unwrap();
            let mut nbytes = 0u64;
            let ptr = rad_rust_gguf_tensor_data(cg, tn.as_ptr(), &mut nbytes);
            assert!(!ptr.is_null());
            assert_eq!(nbytes, 16);

            assert!(!rad_rust_gguf_base(cg).is_null());
            let mut blck = 0;
            let mut bbytes = 0;
            let mut dname: *const c_char = std::ptr::null();
            assert!(rad_rust_gguf_dtype_cinfo(0, &mut blck, &mut bbytes, &mut dname));
            assert_eq!(blck, 1);
            assert_eq!(bbytes, 4);
            assert_eq!(CStr::from_ptr(dname).to_str().unwrap(), "f32");

            let mut kp: *const u8 = std::ptr::null();
            let mut kl = 0usize;
            let mut kt = 0u32;
            let mut ka = false;
            assert!(rad_rust_gguf_kv_at(
                cg,
                0,
                &mut kp,
                &mut kl,
                &mut kt,
                &mut ka,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ));
            assert_eq!(std::slice::from_raw_parts(kp, kl), b"general.architecture");

            let mut ne = [0i64; 4];
            assert!(rad_rust_gguf_tensor_at(
                cg,
                0,
                &mut kp,
                &mut kl,
                &mut kt,
                std::ptr::null_mut(),
                ne.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ));
            assert_eq!(std::slice::from_raw_parts(kp, kl), b"w");
            assert_eq!(ne, [4, 1, 1, 1]);

            rad_rust_gguf_close(cg);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn rejects_truncated_and_malformed_containers() {
        assert_eq!(
            GgufFile::open_bytes(vec![], "empty", true).err(),
            Some(RAD_E_IO)
        );
        assert_eq!(
            GgufFile::open_bytes(b"BAD!".to_vec(), "short", true).err(),
            Some(RAD_E_FORMAT)
        );

        let full = build_valid_gguf(3);
        // Every strict prefix of a valid GGUF with a tensor must be rejected cleanly
        for cut in 1..full.len() {
            let res = GgufFile::open_bytes(full[..cut].to_vec(), "trunc", true);
            assert_eq!(res.err(), Some(RAD_E_FORMAT), "cut={cut} should fail");
        }

        // Bad magic
        let mut bad = full.clone();
        bad[0] = b'X';
        assert_eq!(GgufFile::open_bytes(bad, "bad_magic", true).err(), Some(RAD_E_FORMAT));

        // Unsupported version 1 and 4
        for v in [1u32, 4u32] {
            let mut bv = full.clone();
            bv[4..8].copy_from_slice(&v.to_le_bytes());
            assert_eq!(GgufFile::open_bytes(bv, "bad_ver", true).err(), Some(RAD_E_FORMAT));
        }

        // Unaligned tensor offset rejected when require_tensor_alignment = true, allowed when false
        let mut unaligned = Vec::new();
        unaligned.extend_from_slice(b"GGUF");
        unaligned.extend_from_slice(&3u32.to_le_bytes());
        unaligned.extend_from_slice(&1u64.to_le_bytes());
        unaligned.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut unaligned, "w");
        unaligned.extend_from_slice(&1u32.to_le_bytes());
        unaligned.extend_from_slice(&1i64.to_le_bytes());
        unaligned.extend_from_slice(&0u32.to_le_bytes());
        unaligned.extend_from_slice(&4u64.to_le_bytes()); // offset=4, not 32-byte aligned
        while unaligned.len() % 32 != 0 {
            unaligned.push(0);
        }
        unaligned.extend_from_slice(&[0u8; 8]);
        assert_eq!(
            GgufFile::open_bytes(unaligned.clone(), "unaligned", true).err(),
            Some(RAD_E_FORMAT)
        );
        assert!(GgufFile::open_bytes(unaligned, "unaligned_ok", false).is_ok());

        // Bogus huge KV count rejected before allocation
        let mut bogus = Vec::new();
        bogus.extend_from_slice(b"GGUF");
        bogus.extend_from_slice(&3u32.to_le_bytes());
        bogus.extend_from_slice(&0u64.to_le_bytes());
        bogus.extend_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(GgufFile::open_bytes(bogus, "bogus_kv", true).err(), Some(RAD_E_FORMAT));
    }
}
