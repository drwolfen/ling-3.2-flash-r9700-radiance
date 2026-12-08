//! Zero-copy `safetensors` parser, fast SIMD-assisted JSON scanner, and Rayon multi-shard index
//! (`core/format/safetensors.{h,cpp}`).

use std::collections::{HashMap, HashSet};
use std::ffi::{c_void, CStr};
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::raw::c_char;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use rad_core::{RAD_E_FORMAT, RAD_E_FULL, RAD_E_INVAL, RAD_E_IO, RAD_E_NOTFOUND, RAD_E_STATE, RAD_OK};
use rayon::prelude::*;

use crate::dtype::{
    rad_dtype_bytes, RAD_BF16, RAD_BOOL, RAD_DT_INVALID, RAD_E8M0, RAD_F16, RAD_F32, RAD_F8E4M3,
    RAD_F8E5M2, RAD_I16, RAD_I32, RAD_I64, RAD_I8, RAD_U32, RAD_U8,
};

/// Filesystem revision used to bind a snapshot's cache key to the descriptor whose bytes were read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FileRevision {
    pub device: u64,
    pub inode: u64,
    pub bytes: u64,
    pub modified_seconds: i64,
    pub changed_seconds: i64,
    pub modified_nanoseconds: i32,
    pub changed_nanoseconds: i32,
}

fn revision_of_metadata(meta: &std::fs::Metadata) -> FileRevision {
    FileRevision {
        device: meta.dev(),
        inode: meta.ino(),
        bytes: meta.size(),
        modified_seconds: meta.mtime(),
        changed_seconds: meta.ctime(),
        modified_nanoseconds: meta.mtime_nsec() as i32,
        changed_nanoseconds: meta.ctime_nsec() as i32,
    }
}

/// Reads filesystem revision metadata for a regular file at `path`.
pub fn read_file_revision(path: &Path) -> Result<FileRevision, i32> {
    let meta = std::fs::metadata(path).map_err(|_| RAD_E_IO)?;
    if !meta.file_type().is_file() {
        return Err(RAD_E_IO);
    }
    Ok(revision_of_metadata(&meta))
}

/// Maps a safetensors dtype name string to its `RAD_*` dtype constant.
pub fn st_dtype(s: &str) -> u32 {
    match s {
        "BF16" => RAD_BF16,
        "F16" => RAD_F16,
        "F32" => RAD_F32,
        "I8" => RAD_I8,
        "U8" => RAD_U8,
        "I16" => RAD_I16,
        "I32" => RAD_I32,
        "I64" => RAD_I64,
        "U32" => RAD_U32,
        "BOOL" => RAD_BOOL,
        "F8_E4M3" => RAD_F8E4M3,
        "F8_E5M2" => RAD_F8E5M2,
        "F8_E8M0" => RAD_E8M0,
        _ => RAD_DT_INVALID,
    }
}

#[derive(Debug)]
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

/// A tensor entry parsed from a safetensors header, pointing zero-copy into the file's backing.
#[derive(Debug, Clone)]
pub struct StTensor {
    pub name: String,
    raw_name: Vec<u8>,
    pub dtype: u32,
    pub dtype_str: String,
    pub shape: Vec<i64>,
    /// Byte offset relative to the data section start.
    pub offset: u64,
    pub bytes: u64,
    backing: Arc<Backing>,
    abs_offset: usize,
}

impl StTensor {
    /// Logical element count (`0` for empty shape or zero extent).
    pub fn numel(&self) -> i64 {
        if self.shape.is_empty() {
            return 0;
        }
        let mut n = 1i64;
        for &d in &self.shape {
            n = n.saturating_mul(d);
        }
        n
    }

    /// Zero-copy slice of this tensor's raw little-endian bytes.
    pub fn data(&self) -> &[u8] {
        let len = self.bytes as usize;
        &self.backing.as_slice()[self.abs_offset..self.abs_offset + len]
    }

    /// Raw pointer to the tensor's bytes (valid for the lifetime of this tensor or `SafeTensorsFile`).
    pub fn data_ptr(&self) -> *const u8 {
        self.data().as_ptr()
    }
}

struct Scan<'a> {
    buf: &'a [u8],
    pos: usize,
    err: String,
}

impl<'a> Scan<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            err: String::new(),
        }
    }

    #[inline]
    fn ws(&mut self) {
        while self.pos < self.buf.len() {
            match self.buf[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn eat(&mut self, c: u8) -> bool {
        self.ws();
        if self.pos < self.buf.len() && self.buf[self.pos] == c {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn peek(&mut self, c: u8) -> bool {
        self.ws();
        self.pos < self.buf.len() && self.buf[self.pos] == c
    }

    fn fail(&mut self, what: &str) -> bool {
        if self.err.is_empty() {
            self.err = format!("{what} at byte {} of the header", self.pos);
        }
        false
    }

    fn hex4(&self, at: usize) -> Option<u32> {
        if at + 4 > self.buf.len() {
            return None;
        }
        let mut v = 0u32;
        for &b in &self.buf[at..at + 4] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return None,
            };
            v = (v << 4) | d;
        }
        Some(v)
    }

    /// Scans a JSON string decoding escapes and surrogate pairs (`\uD800..\uDBFF` + `\uDC00..\uDFFF`).
    fn str_bytes(&mut self) -> Option<Vec<u8>> {
        self.ws();
        if self.pos >= self.buf.len() || self.buf[self.pos] != b'"' {
            self.fail("expected a string");
            return None;
        }
        self.pos += 1;
        let mut out = Vec::new();
        while self.pos < self.buf.len() {
            let rem = &self.buf[self.pos..];
            // Use rad_simd's accelerated scanner to skip plain ASCII runs.
            // SAFETY: `rem.as_ptr()` is valid for `rem.len()` bytes.
            let jump = unsafe { rad_simd::first_json_special(rem.as_ptr(), rem.len()) };
            if jump > 0 {
                out.extend_from_slice(&rem[..jump]);
                self.pos += jump;
                if self.pos >= self.buf.len() {
                    break;
                }
            }
            let b = self.buf[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Some(out);
            }
            if b != b'\\' {
                out.push(b);
                self.pos += 1;
                continue;
            }
            self.pos += 1;
            if self.pos >= self.buf.len() {
                self.fail("string ends inside an escape");
                return None;
            }
            let esc = self.buf[self.pos];
            self.pos += 1;
            match esc {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0c),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    let Some(mut cp) = self.hex4(self.pos) else {
                        self.fail("truncated \\u escape");
                        return None;
                    };
                    self.pos += 4;
                    // Join surrogate pairs into one Unicode scalar value.
                    if (0xD800..0xDC00).contains(&cp)
                        && self.buf.len() - self.pos >= 6
                        && self.buf[self.pos] == b'\\'
                        && self.buf[self.pos + 1] == b'u'
                    {
                        if let Some(lo) = self.hex4(self.pos + 2) {
                            if (0xDC00..0xE000).contains(&lo) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                self.pos += 6;
                            }
                        }
                    }
                    if cp < 0x80 {
                        out.push(cp as u8);
                    } else if cp < 0x800 {
                        out.push((0xC0 | (cp >> 6)) as u8);
                        out.push((0x80 | (cp & 0x3F)) as u8);
                    } else if cp < 0x10000 {
                        out.push((0xE0 | (cp >> 12)) as u8);
                        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
                        out.push((0x80 | (cp & 0x3F)) as u8);
                    } else {
                        out.push((0xF0 | (cp >> 18)) as u8);
                        out.push((0x80 | ((cp >> 12) & 0x3F)) as u8);
                        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
                        out.push((0x80 | (cp & 0x3F)) as u8);
                    }
                }
                _ => {
                    self.fail("unknown escape");
                    return None;
                }
            }
        }
        self.fail("unterminated string");
        None
    }

    fn str(&mut self) -> Option<String> {
        let bytes = self.str_bytes()?;
        Some(match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        })
    }

    fn i64(&mut self) -> Option<i64> {
        self.ws();
        let start = self.pos;
        if self.pos < self.buf.len() && (self.buf[self.pos] == b'-' || self.buf[self.pos] == b'+')
        {
            self.pos += 1;
        }
        if self.pos >= self.buf.len() || !self.buf[self.pos].is_ascii_digit() {
            self.fail("expected an integer");
            return None;
        }
        while self.pos < self.buf.len() && self.buf[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.buf[start..self.pos]).ok()?;
        match s.parse::<i64>() {
            Ok(v) => Some(v),
            Err(_) => {
                self.fail("integer overflow");
                None
            }
        }
    }

    fn skip(&mut self) -> bool {
        self.ws();
        if self.pos >= self.buf.len() {
            return self.fail("truncated");
        }
        let first = self.buf[self.pos];
        if first == b'"' {
            return self.str_bytes().is_some();
        }
        if first == b'{' || first == b'[' {
            let open = first;
            let close = if open == b'{' { b'}' } else { b']' };
            let mut depth = 0i32;
            while self.pos < self.buf.len() {
                let c = self.buf[self.pos];
                if c == b'"' {
                    if self.str_bytes().is_none() {
                        return false;
                    }
                    continue;
                }
                if c == open {
                    depth += 1;
                } else if c == close {
                    depth -= 1;
                    if depth == 0 {
                        self.pos += 1;
                        return true;
                    }
                }
                self.pos += 1;
            }
            return self.fail("unbalanced brackets");
        }
        while self.pos < self.buf.len() {
            let c = self.buf[self.pos];
            if c == b',' || c == b'}' || c == b']' {
                break;
            }
            self.pos += 1;
        }
        true
    }
}

/// Zero-copy reader for a single `.safetensors` file.
pub struct SafeTensorsFile {
    path: String,
    backing: Arc<Backing>,
    size_bytes: u64,
    snapshot_revision: FileRevision,
    metadata: String,
    tensors: Vec<StTensor>,
    index: HashMap<String, usize>,
}

impl SafeTensorsFile {
    /// Opens and mmaps `path`, validating the header and tensor spans.
    pub fn open(path: &Path) -> Result<Self, (i32, String)> {
        let file = File::open(path).map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        let meta = file
            .metadata()
            .map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        let len = meta.len();
        if len < 8 {
            return Err((
                RAD_E_FORMAT,
                format!("{}: {len} bytes -- too short to be safetensors", path.display()),
            ));
        }
        // SAFETY: Read-only mapping of an immutable checkpoint file.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| (RAD_E_IO, format!("{}: mmap: {e}", path.display())))?;
        let mut out = Self::from_backing(
            path.display().to_string(),
            Arc::new(Backing::Mmap(mmap)),
            len,
            FileRevision::default(),
        )?;
        out.snapshot_revision = revision_of_metadata(&meta);
        Ok(out)
    }

    /// Reads `path` into private memory before parsing, checking `max_bytes` and `expected` revision.
    pub fn open_snapshot(
        path: &Path,
        max_bytes: u64,
        expected: Option<FileRevision>,
    ) -> Result<Self, (i32, String)> {
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(path)
            .map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        let before = file
            .metadata()
            .map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        if !before.file_type().is_file() || before.len() < 8 {
            return Err((
                RAD_E_FORMAT,
                format!("{}: invalid or too short for safetensors snapshot", path.display()),
            ));
        }
        let rev = revision_of_metadata(&before);
        if let Some(exp) = expected {
            if rev != exp {
                return Err((RAD_E_STATE, format!("{}: file revision changed", path.display())));
            }
        }
        let bytes = before.len();
        if bytes > max_bytes || bytes > usize::MAX as u64 {
            return Err((
                RAD_E_FULL,
                format!("{}: {bytes} bytes exceeds snapshot limit {max_bytes}", path.display()),
            ));
        }
        let mut buf = vec![0u8; bytes as usize];
        file.read_exact(&mut buf)
            .map_err(|e| (RAD_E_IO, format!("{}: read: {e}", path.display())))?;

        let after = file
            .metadata()
            .map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        let named = std::fs::metadata(path)
            .map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        if rev != revision_of_metadata(&after) || rev != revision_of_metadata(&named) {
            return Err((
                RAD_E_STATE,
                format!("{}: file changed during snapshot read", path.display()),
            ));
        }
        Self::from_backing(
            path.display().to_string(),
            Arc::new(Backing::Owned(buf)),
            bytes,
            rev,
        )
    }

    /// Parses safetensors from an in-memory byte buffer (useful for tests).
    pub fn open_bytes(label: &str, bytes: Vec<u8>) -> Result<Self, (i32, String)> {
        let len = bytes.len() as u64;
        if len < 8 {
            return Err((
                RAD_E_FORMAT,
                format!("{label}: {len} bytes -- too short to be safetensors"),
            ));
        }
        Self::from_backing(
            label.to_string(),
            Arc::new(Backing::Owned(bytes)),
            len,
            FileRevision::default(),
        )
    }

    fn from_backing(
        path: String,
        backing: Arc<Backing>,
        size_bytes: u64,
        snapshot_revision: FileRevision,
    ) -> Result<Self, (i32, String)> {
        let raw = backing.as_slice();
        let hlen = u64::from_le_bytes(raw[0..8].try_into().unwrap());
        if hlen == 0 || hlen > size_bytes - 8 {
            return Err((
                RAD_E_FORMAT,
                format!(
                    "{path}: header length {hlen} does not fit in a {size_bytes}-byte file"
                ),
            ));
        }
        let data_base = 8usize + hlen as usize;
        let data_bytes = size_bytes - 8 - hlen;
        let header_slice = &raw[8..data_base];

        let mut sc = Scan::new(header_slice);
        if !sc.eat(b'{') {
            return Err((RAD_E_FORMAT, format!("{path}: the header is not a JSON object")));
        }

        let mut metadata = String::new();
        let mut tensors = Vec::new();
        let mut index = HashMap::new();

        while !sc.peek(b'}') {
            let Some(name_bytes) = sc.str_bytes() else {
                let msg = if sc.err.is_empty() {
                    "malformed header".to_string()
                } else {
                    sc.err.clone()
                };
                return Err((RAD_E_FORMAT, format!("{path}: {msg}")));
            };
            let name = match String::from_utf8(name_bytes.clone()) {
                Ok(s) => s,
                Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
            };
            if !sc.eat(b':') {
                return Err((RAD_E_FORMAT, format!("{path}: expected ':' after '{name}'")));
            }
            if name_bytes == b"__metadata__" {
                let s = sc.pos;
                if !sc.skip() {
                    return Err((RAD_E_FORMAT, format!("{path}: {}", sc.err)));
                }
                metadata = String::from_utf8_lossy(&header_slice[s..sc.pos]).into_owned();
                if !sc.eat(b',') {
                    break;
                }
                continue;
            }
            if !sc.eat(b'{') {
                return Err((RAD_E_FORMAT, format!("{path}: '{name}' is not an object")));
            }

            let mut dtype_str = String::new();
            let mut dtype = RAD_DT_INVALID;
            let mut shape = Vec::new();
            let mut off_begin: i64 = -1;
            let mut off_end: i64 = -1;

            while !sc.peek(b'}') {
                let Some(key) = sc.str() else {
                    return Err((RAD_E_FORMAT, format!("{path}: malformed entry for '{name}'")));
                };
                if !sc.eat(b':') {
                    return Err((RAD_E_FORMAT, format!("{path}: malformed entry for '{name}'")));
                }
                if key == "dtype" {
                    let Some(dt_s) = sc.str() else {
                        return Err((RAD_E_FORMAT, format!("{path}: {}", sc.err)));
                    };
                    dtype = st_dtype(&dt_s);
                    dtype_str = dt_s;
                } else if key == "shape" {
                    if !sc.eat(b'[') {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: '{name}'.shape is not an array"),
                        ));
                    }
                    while !sc.peek(b']') {
                        let Some(d) = sc.i64() else {
                            return Err((RAD_E_FORMAT, format!("{path}: {}", sc.err)));
                        };
                        shape.push(d);
                        if !sc.eat(b',') {
                            break;
                        }
                    }
                    if !sc.eat(b']') {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: '{name}'.shape is unterminated"),
                        ));
                    }
                } else if key == "data_offsets" {
                    if !sc.eat(b'[') {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: '{name}'.data_offsets is not [begin, end]"),
                        ));
                    }
                    let Some(b) = sc.i64() else {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: '{name}'.data_offsets is not [begin, end]"),
                        ));
                    };
                    if !sc.eat(b',') {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: '{name}'.data_offsets is not [begin, end]"),
                        ));
                    }
                    let Some(e) = sc.i64() else {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: '{name}'.data_offsets is not [begin, end]"),
                        ));
                    };
                    if !sc.eat(b']') {
                        return Err((
                            RAD_E_FORMAT,
                            format!("{path}: '{name}'.data_offsets is not [begin, end]"),
                        ));
                    }
                    off_begin = b;
                    off_end = e;
                } else if !sc.skip() {
                    return Err((RAD_E_FORMAT, format!("{path}: {}", sc.err)));
                }
                if !sc.eat(b',') {
                    break;
                }
            }
            if !sc.eat(b'}') {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: entry for '{name}' is unterminated"),
                ));
            }
            if off_begin < 0 || off_end < off_begin || (off_end as u64) > data_bytes {
                return Err((
                    RAD_E_FORMAT,
                    format!(
                        "{path}: '{name}' spans [{off_begin}, {off_end}) of a {data_bytes}-byte data section -- truncated"
                    ),
                ));
            }
            let offset = off_begin as u64;
            let bytes = (off_end - off_begin) as u64;

            let mut elems = 1i64;
            let mut shape_ok = true;
            for &d in &shape {
                if d < 0 {
                    shape_ok = false;
                } else if d == 0 {
                    elems = 0;
                }
            }
            for &d in &shape {
                if !shape_ok || elems == 0 {
                    break;
                }
                match elems.checked_mul(d) {
                    Some(v) => elems = v,
                    None => {
                        shape_ok = false;
                        break;
                    }
                }
            }
            let want = if shape_ok && dtype != RAD_DT_INVALID {
                if elems > i64::MAX / 64 {
                    -1
                } else {
                    rad_dtype_bytes(dtype, elems)
                }
            } else {
                0
            };
            if !shape_ok || want < 0 || (dtype != RAD_DT_INVALID && (want as u64) != bytes) {
                return Err((
                    RAD_E_FORMAT,
                    format!(
                        "{path}: '{name}' is {dtype_str} {shape:?}, which is not the {bytes} bytes its data_offsets span"
                    ),
                ));
            }
            if index.contains_key(&name) {
                return Err((
                    RAD_E_FORMAT,
                    format!("{path}: the header names '{name}' twice"),
                ));
            }
            let abs_offset = data_base + offset as usize;
            index.insert(name.clone(), tensors.len());
            tensors.push(StTensor {
                name,
                raw_name: name_bytes,
                dtype,
                dtype_str,
                shape,
                offset,
                bytes,
                backing: Arc::clone(&backing),
                abs_offset,
            });

            if !sc.eat(b',') {
                break;
            }
        }
        if !sc.eat(b'}') {
            return Err((
                RAD_E_FORMAT,
                format!("{path}: the header object is unterminated"),
            ));
        }

        Ok(Self {
            path,
            backing,
            size_bytes,
            snapshot_revision,
            metadata,
            tensors,
            index,
        })
    }

    pub fn find(&self, name: &str) -> Option<&StTensor> {
        self.index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn tensors(&self) -> &[StTensor] {
        &self.tensors
    }

    pub fn metadata(&self) -> &str {
        &self.metadata
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    pub fn raw_bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    pub fn snapshot_revision(&self) -> FileRevision {
        self.snapshot_revision
    }
}

/// Parses `model.safetensors.index.json` -> `{ tensor_name: shard_filename }`.
pub fn st_load_index(index_path: &Path) -> Result<HashMap<String, String>, (i32, String)> {
    let bytes = std::fs::read(index_path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            (RAD_E_NOTFOUND, format!("{}: {e}", index_path.display()))
        } else {
            (RAD_E_IO, format!("{}: {e}", index_path.display()))
        }
    })?;
    st_parse_index_bytes(&index_path.display().to_string(), &bytes)
}

/// Parses the JSON bytes of a `.safetensors.index.json` file.
pub fn st_parse_index_bytes(
    label: &str,
    bytes: &[u8],
) -> Result<HashMap<String, String>, (i32, String)> {
    let needle = b"\"weight_map\"";
    let Some(at) = bytes.windows(needle.len()).position(|w| w == needle) else {
        return Err((RAD_E_FORMAT, format!("{label}: no \"weight_map\" object")));
    };
    let Some(brace_rel) = bytes[at..].iter().position(|&b| b == b'{') else {
        return Err((RAD_E_FORMAT, format!("{label}: weight_map is not an object")));
    };
    let mut sc = Scan::new(&bytes[at + brace_rel..]);
    if !sc.eat(b'{') {
        return Err((RAD_E_FORMAT, format!("{label}: malformed weight_map")));
    }
    let mut out = HashMap::new();
    while !sc.peek(b'}') {
        let Some(k) = sc.str() else {
            return Err((RAD_E_FORMAT, format!("{label}: {}", sc.err)));
        };
        if !sc.eat(b':') {
            return Err((RAD_E_FORMAT, format!("{label}: expected ':' in weight_map")));
        }
        let Some(v) = sc.str() else {
            return Err((RAD_E_FORMAT, format!("{label}: {}", sc.err)));
        };
        out.insert(k, v);
        if !sc.eat(b',') {
            break;
        }
    }
    Ok(out)
}

/// Multi-shard safetensors index opened in parallel with Rayon.
pub struct SafeTensorsIndex {
    pub weight_map: HashMap<String, String>,
    pub shards: HashMap<String, SafeTensorsFile>,
}

impl SafeTensorsIndex {
    /// Loads `index_path` and mmaps all unique shard files in parallel using Rayon.
    pub fn open(index_path: &Path) -> Result<Self, (i32, String)> {
        let weight_map = st_load_index(index_path)?;
        let dir = index_path.parent().unwrap_or_else(|| Path::new("."));
        let unique: Vec<String> = weight_map
            .values()
            .cloned()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();

        let opened: Vec<Result<(String, SafeTensorsFile), (i32, String)>> = unique
            .par_iter()
            .map(|shard_name| {
                let full: PathBuf = dir.join(shard_name);
                let st = SafeTensorsFile::open(&full)?;
                Ok((shard_name.clone(), st))
            })
            .collect();

        let mut shards = HashMap::with_capacity(opened.len());
        for res in opened {
            let (name, st) = res?;
            shards.insert(name, st);
        }
        Ok(Self { weight_map, shards })
    }

    pub fn find(&self, name: &str) -> Option<&StTensor> {
        let shard_name = self.weight_map.get(name)?;
        self.shards.get(shard_name)?.find(name)
    }
}

/// C ABI helper: opens a safetensors file and returns an opaque handle, or null on error.
///
/// # Safety
/// `path` must be a valid NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_open(path: *const c_char) -> *mut SafeTensorsFile {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(s) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    match SafeTensorsFile::open(Path::new(s)) {
        Ok(st) => Box::into_raw(Box::new(st)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// C ABI helper: closes and frees an opaque [`SafeTensorsFile`].
///
/// # Safety
/// `st` must be null or a pointer returned by [`rad_rust_st_open`] not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_close(st: *mut SafeTensorsFile) {
    if !st.is_null() {
        drop(Box::from_raw(st));
    }
}

/// C ABI helper: returns the number of tensors in `st` (0 if null).
///
/// # Safety
/// `st` must be null or a valid pointer from [`rad_rust_st_open`].
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_tensor_count(st: *const SafeTensorsFile) -> usize {
    if st.is_null() {
        return 0;
    }
    (*st).tensors().len()
}

/// C ABI helper: looks up tensor `name` in `st`, writing its `RAD_*` dtype, byte length, and
/// zero-copy data pointer. Returns `RAD_OK`, `RAD_E_INVAL`, or `RAD_E_NOTFOUND`.
///
/// # Safety
/// `st` and `name` must be valid; any non-null out pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_find(
    st: *const SafeTensorsFile,
    name: *const c_char,
    out_dtype: *mut u32,
    out_bytes: *mut u64,
    out_data: *mut *const u8,
) -> i32 {
    if st.is_null() || name.is_null() {
        return RAD_E_INVAL;
    }
    let Ok(name_str) = CStr::from_ptr(name).to_str() else {
        return RAD_E_INVAL;
    };
    let Some(t) = (*st).find(name_str) else {
        return RAD_E_NOTFOUND;
    };
    if !out_dtype.is_null() {
        *out_dtype = t.dtype;
    }
    if !out_bytes.is_null() {
        *out_bytes = t.bytes;
    }
    if !out_data.is_null() {
        *out_data = t.data_ptr();
    }
    RAD_OK
}

/// C ABI representation of [`FileRevision`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RadRustFileRevision {
    pub device: u64,
    pub inode: u64,
    pub bytes: u64,
    pub modified_seconds: i64,
    pub changed_seconds: i64,
    pub modified_nanoseconds: i32,
    pub changed_nanoseconds: i32,
}

impl From<FileRevision> for RadRustFileRevision {
    fn from(r: FileRevision) -> Self {
        Self {
            device: r.device,
            inode: r.inode,
            bytes: r.bytes,
            modified_seconds: r.modified_seconds,
            changed_seconds: r.changed_seconds,
            modified_nanoseconds: r.modified_nanoseconds,
            changed_nanoseconds: r.changed_nanoseconds,
        }
    }
}

impl From<RadRustFileRevision> for FileRevision {
    fn from(r: RadRustFileRevision) -> Self {
        Self {
            device: r.device,
            inode: r.inode,
            bytes: r.bytes,
            modified_seconds: r.modified_seconds,
            changed_seconds: r.changed_seconds,
            modified_nanoseconds: r.modified_nanoseconds,
            changed_nanoseconds: r.changed_nanoseconds,
        }
    }
}

/// C ABI borrowed view of one [`StTensor`].
#[repr(C)]
pub struct RadRustStTensor {
    pub name: *const u8,
    pub name_len: usize,
    pub dtype: u32,
    pub _pad: u32,
    pub dtype_str: *const u8,
    pub dtype_str_len: usize,
    pub shape: *const i64,
    pub shape_len: usize,
    pub offset: u64,
    pub bytes: u64,
    pub data: *const u8,
}

pub type RadRustStIndexCb = unsafe extern "C" fn(
    ctx: *mut c_void,
    key: *const u8,
    key_len: usize,
    val: *const u8,
    val_len: usize,
);

unsafe fn write_err_buf(err: *mut u8, cap: usize, msg: &str) {
    if err.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), err, n);
    *err.add(n) = 0;
}

/// C ABI wrapper for [`read_file_revision`].
///
/// # Safety
/// `path` must be a valid NUL-terminated C string; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_read_file_revision(
    path: *const c_char,
    out: *mut RadRustFileRevision,
) -> i32 {
    if path.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    let Ok(s) = CStr::from_ptr(path).to_str() else {
        return RAD_E_INVAL;
    };
    match read_file_revision(Path::new(s)) {
        Ok(rev) => {
            *out = rev.into();
            RAD_OK
        }
        Err(rc) => rc,
    }
}

/// C ABI wrapper for [`SafeTensorsFile::open`] returning error status and message.
///
/// # Safety
/// `path` must be a valid NUL-terminated C string; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_open_detail(
    path: *const c_char,
    out: *mut *mut SafeTensorsFile,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    if path.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    *out = std::ptr::null_mut();
    let Ok(s) = CStr::from_ptr(path).to_str() else {
        write_err_buf(err, err_cap, "invalid UTF-8 path");
        return RAD_E_INVAL;
    };
    match SafeTensorsFile::open(Path::new(s)) {
        Ok(st) => {
            *out = Box::into_raw(Box::new(st));
            RAD_OK
        }
        Err((code, msg)) => {
            write_err_buf(err, err_cap, &msg);
            code
        }
    }
}

/// C ABI wrapper for [`SafeTensorsFile::open_snapshot`].
///
/// # Safety
/// `path` must be a valid NUL-terminated C string; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_open_snapshot(
    path: *const c_char,
    max_bytes: u64,
    expected: *const RadRustFileRevision,
    out: *mut *mut SafeTensorsFile,
    out_rev: *mut RadRustFileRevision,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    if path.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    *out = std::ptr::null_mut();
    let Ok(s) = CStr::from_ptr(path).to_str() else {
        write_err_buf(err, err_cap, "invalid UTF-8 path");
        return RAD_E_INVAL;
    };
    let exp = if expected.is_null() {
        None
    } else {
        Some(FileRevision::from(*expected))
    };
    match SafeTensorsFile::open_snapshot(Path::new(s), max_bytes, exp) {
        Ok(st) => {
            if !out_rev.is_null() {
                *out_rev = st.snapshot_revision().into();
            }
            *out = Box::into_raw(Box::new(st));
            RAD_OK
        }
        Err((code, msg)) => {
            write_err_buf(err, err_cap, &msg);
            code
        }
    }
}

/// # Safety
/// `st` must be null or a valid [`SafeTensorsFile`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_size_bytes(st: *const SafeTensorsFile) -> u64 {
    if st.is_null() { 0 } else { (*st).size_bytes() }
}

/// # Safety
/// `st` must be null or a valid [`SafeTensorsFile`] handle; `out_len` must be writable if non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_metadata(
    st: *const SafeTensorsFile,
    out_len: *mut usize,
) -> *const u8 {
    if st.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let m = (*st).metadata();
    if !out_len.is_null() {
        *out_len = m.len();
    }
    m.as_ptr()
}

/// # Safety
/// `st` must be a valid [`SafeTensorsFile`] handle; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_tensor_get(
    st: *const SafeTensorsFile,
    idx: usize,
    out: *mut RadRustStTensor,
) -> bool {
    if st.is_null() || out.is_null() {
        return false;
    }
    let Some(t) = (*st).tensors().get(idx) else {
        return false;
    };
    *out = RadRustStTensor {
        name: t.raw_name.as_ptr(),
        name_len: t.raw_name.len(),
        dtype: t.dtype,
        _pad: 0,
        dtype_str: t.dtype_str.as_ptr(),
        dtype_str_len: t.dtype_str.len(),
        shape: t.shape.as_ptr(),
        shape_len: t.shape.len(),
        offset: t.offset,
        bytes: t.bytes,
        data: t.data_ptr(),
    };
    true
}

/// C ABI wrapper for [`st_load_index`].
///
/// # Safety
/// `path` must be a valid NUL-terminated C string; `on_entry` must be callable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_st_load_index(
    path: *const c_char,
    on_entry: Option<RadRustStIndexCb>,
    ctx: *mut c_void,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    let Some(cb) = on_entry else {
        return RAD_E_INVAL;
    };
    if path.is_null() {
        return RAD_E_INVAL;
    }
    let Ok(s) = CStr::from_ptr(path).to_str() else {
        write_err_buf(err, err_cap, "invalid UTF-8 path");
        return RAD_E_INVAL;
    };
    match st_load_index(Path::new(s)) {
        Ok(map) => {
            for (k, v) in map {
                cb(ctx, k.as_ptr(), k.len(), v.as_ptr(), v.len());
            }
            RAD_OK
        }
        Err((code, msg)) => {
            write_err_buf(err, err_cap, &msg);
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_st_bytes(header_json: &str, data: &[u8]) -> Vec<u8> {
        let h = header_json.as_bytes();
        let mut out = Vec::with_capacity(8 + h.len() + data.len());
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(h);
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn scanner_handles_surrogate_pairs_and_escapes() {
        // \uD83D\uDE00 is U+1F600 (😀), \u00e9 is 'é', plus \" and \\ escapes.
        let header = r#"{"__metadata__":{"fmt":"pt"},"t\uD83D\uDE00\u00e9\"\\":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let payload = [0u8; 16];
        let st = SafeTensorsFile::open_bytes("test.st", make_st_bytes(header, &payload)).unwrap();
        assert_eq!(st.tensors().len(), 1);
        let t = st.find("t😀é\"\\").unwrap();
        assert_eq!(t.dtype, RAD_F32);
        assert_eq!(t.shape, vec![2, 2]);
        assert_eq!(t.numel(), 4);
        assert_eq!(t.bytes, 16);
        assert_eq!(st.metadata(), r#"{"fmt":"pt"}"#);
    }

    #[test]
    fn scanner_rejects_mismatched_span_and_duplicate_keys() {
        let bad_span = r#"{"w":{"dtype":"F16","shape":[4],"data_offsets":[0,4]}}"#;
        let err = SafeTensorsFile::open_bytes("bad", make_st_bytes(bad_span, &[0u8; 8]))
            .err()
            .unwrap();
        assert_eq!(err.0, RAD_E_FORMAT);

        let dup = r#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let err2 = SafeTensorsFile::open_bytes("dup", make_st_bytes(dup, &[0u8; 2]))
            .err()
            .unwrap();
        assert_eq!(err2.0, RAD_E_FORMAT);
    }

    #[test]
    fn parse_index_and_rayon_shards() {
        let dir = PathBuf::from(format!("/tmp/rad_st_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let s1 = make_st_bytes(
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[1u8; 8],
        );
        let s2 = make_st_bytes(
            r#"{"b\uD83D\uDE00":{"dtype":"I8","shape":[4],"data_offsets":[0,4]}}"#,
            &[2u8; 4],
        );
        std::fs::write(dir.join("shard1.safetensors"), &s1).unwrap();
        std::fs::write(dir.join("shard2.safetensors"), &s2).unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata":{},"weight_map":{"a":"shard1.safetensors","b\uD83D\uDE00":"shard2.safetensors"}}"#,
        )
        .unwrap();

        let idx = SafeTensorsIndex::open(&dir.join("model.safetensors.index.json")).unwrap();
        assert_eq!(idx.find("a").unwrap().bytes, 8);
        assert_eq!(idx.find("b😀").unwrap().data(), &[2u8; 4]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
