//! PyTorch `.pth` ZIP / ZIP64 reader and weights-only pickle VM (`core/format/torch_zip.{h,cpp}`).

use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::fs::File;
use std::os::raw::c_char;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use rad_core::{RAD_E_FORMAT, RAD_E_INVAL, RAD_E_IO, RAD_OK};

use crate::dtype::{
    rad_dtype_bits, RAD_BF16, RAD_BOOL, RAD_DT_INVALID, RAD_F16, RAD_F32, RAD_I16, RAD_I32,
    RAD_I64, RAD_I8, RAD_MAX_RANK, RAD_U8,
};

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

/// A tensor extracted from a PyTorch `.pth` zip archive, pointing zero-copy into the mapped file.
#[derive(Debug, Clone)]
pub struct TorchTensor {
    pub name: String,
    pub dtype: u32,
    pub storage: String,
    pub shape: Vec<i64>,
    pub bytes: u64,
    backing: Arc<Backing>,
    abs_offset: usize,
}

impl TorchTensor {
    /// Zero-copy slice of this tensor's raw little-endian bytes.
    pub fn data(&self) -> &[u8] {
        &self.backing.as_slice()[self.abs_offset..self.abs_offset + self.bytes as usize]
    }

    pub fn data_ptr(&self) -> *const u8 {
        self.data().as_ptr()
    }
}

#[derive(Debug, Clone, Copy)]
struct ZipSpan {
    offset: usize,
    bytes: usize,
}

#[inline]
fn u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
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

fn zip_entries(b: &[u8]) -> Result<HashMap<String, ZipSpan>, (i32, String)> {
    let err = |msg: String| (RAD_E_FORMAT, msg);
    let n = b.len();
    if n < 22 {
        return Err(err("too short to be a zip archive".to_string()));
    }
    let lo = n.saturating_sub(22 + 65535);
    let mut eocd: Option<usize> = None;
    let mut at = n - 22 + 1;
    while at > lo {
        at -= 1;
        if u32_le(b, at) == 0x0605_4b50 {
            eocd = Some(at);
            break;
        }
    }
    let Some(eocd) = eocd else {
        return Err(err("no zip end-of-central-directory record".to_string()));
    };
    if u16_le(b, eocd + 4) != 0 || u16_le(b, eocd + 6) != 0 {
        return Err(err("a multi-disk zip archive".to_string()));
    }
    let mut count = u16_le(b, eocd + 10) as u64;
    let mut cd_size = u32_le(b, eocd + 12) as u64;
    let mut cd_off = u32_le(b, eocd + 16) as u64;

    if count == 0xffff || cd_size == 0xffff_ffff || cd_off == 0xffff_ffff {
        if eocd < 20 || u32_le(b, eocd - 20) != 0x0706_4b50 {
            return Err(err("a ZIP64 archive without its end-record locator".to_string()));
        }
        let z = u64_le(b, eocd - 20 + 8) as usize;
        if n < 56 || z > n - 56 || u32_le(b, z) != 0x0606_4b50 {
            return Err(err("a ZIP64 end record outside the file".to_string()));
        }
        count = u64_le(b, z + 32);
        cd_size = u64_le(b, z + 40);
        cd_off = u64_le(b, z + 48);
    }

    if cd_off > n as u64 || cd_size > (n as u64) - cd_off {
        return Err(err("the central directory lies outside the file".to_string()));
    }
    if count > (1u64 << 20) {
        return Err(err("more than a million zip entries".to_string()));
    }

    let mut out = HashMap::new();
    let mut at = cd_off as usize;
    let end = (cd_off + cd_size) as usize;
    for _ in 0..count {
        if at > end || end - at < 46 || u32_le(b, at) != 0x0201_4b50 {
            return Err(err("a malformed central directory entry".to_string()));
        }
        let flags = u16_le(b, at + 8);
        let method = u16_le(b, at + 10);
        let mut csize = u32_le(b, at + 20) as u64;
        let mut usize_v = u32_le(b, at + 24) as u64;
        let nl = u16_le(b, at + 28) as usize;
        let el = u16_le(b, at + 30) as usize;
        let cl = u16_le(b, at + 32) as usize;
        let mut loff = u32_le(b, at + 42) as u64;

        if 46 + nl + el + cl > end - at {
            return Err(err("a central directory entry runs past its end".to_string()));
        }
        let name = String::from_utf8_lossy(&b[at + 46..at + 46 + nl]).into_owned();
        let ex = &b[at + 46 + nl..at + 46 + nl + el];
        let mut e = 0usize;
        while e + 4 <= el {
            let id = u16_le(ex, e);
            let sz = u16_le(ex, e + 2) as usize;
            if e + 4 + sz > el {
                return Err(err(format!("a malformed extra field in '{name}'")));
            }
            if id == 1 {
                let mut f = e + 4;
                let fe = e + 4 + sz;
                let mut take = |v: &mut u64| -> bool {
                    if *v != 0xffff_ffff {
                        return true;
                    }
                    if f + 8 > fe {
                        return false;
                    }
                    *v = u64_le(ex, f);
                    f += 8;
                    true
                };
                if !take(&mut usize_v) || !take(&mut csize) || !take(&mut loff) {
                    return Err(err(format!("a short ZIP64 extra field in '{name}'")));
                }
            }
            e += 4 + sz;
        }

        if (flags & 1) != 0 {
            return Err(err(format!("'{name}' is encrypted")));
        }
        if method != 0 {
            return Err(err(format!(
                "'{name}' is compressed (method {method}); torch.save stores its entries, and a compressed storage cannot be mapped"
            )));
        }
        if csize != usize_v {
            return Err(err(format!("'{name}' is stored with two different sizes")));
        }
        let loff_u = loff as usize;
        if (loff as u64) > n as u64 || n < 30 || loff_u > n - 30 || u32_le(b, loff_u) != 0x0403_4b50
        {
            return Err(err(format!(
                "'{name}' has no local header where the directory places it"
            )));
        }
        let local_nl = u16_le(b, loff_u + 26) as usize;
        let local_el = u16_le(b, loff_u + 28) as usize;
        let Some(data) = loff_u
            .checked_add(30)
            .and_then(|v| v.checked_add(local_nl))
            .and_then(|v| v.checked_add(local_el))
        else {
            return Err(err(format!("'{name}' local header overflows")));
        };
        if data > n || usize_v > (n - data) as u64 {
            return Err(err(format!("'{name}' runs past the end of the file")));
        }
        if out
            .insert(
                name.clone(),
                ZipSpan {
                    offset: data,
                    bytes: usize_v as usize,
                },
            )
            .is_some()
        {
            return Err(err(format!("'{name}' is in the archive twice")));
        }
        at += 46 + nl + el + cl;
    }
    Ok(out)
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum V {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<usize>),
    List(Vec<usize>),
    Dict(Vec<usize>),
    Global(String),
    Storage {
        cls: String,
        dtype: u32,
        key: String,
        numel: i64,
    },
    Tensor {
        storage: usize,
        offset: i64,
        shape: Vec<i64>,
        stride: Vec<i64>,
    },
}

fn storage_dtype(g: &str) -> u32 {
    match g {
        "torch.FloatStorage" => RAD_F32,
        "torch.HalfStorage" => RAD_F16,
        "torch.BFloat16Storage" => RAD_BF16,
        "torch.LongStorage" => RAD_I64,
        "torch.IntStorage" => RAD_I32,
        "torch.ShortStorage" => RAD_I16,
        "torch.CharStorage" => RAD_I8,
        "torch.ByteStorage" => RAD_U8,
        "torch.BoolStorage" => RAD_BOOL,
        _ => RAD_DT_INVALID,
    }
}

fn allowed_global(g: &str) -> bool {
    g == "collections.OrderedDict"
        || g == "torch._utils._rebuild_tensor_v2"
        || g == "torch._utils._rebuild_parameter"
        || storage_dtype(g) != RAD_DT_INVALID
}

/// Weights-only pickle VM matching `Machine` in `core/format/torch_zip.cpp`.
struct Machine<'a> {
    p: &'a [u8],
    at: usize,
    pool: Vec<V>,
    stack: Vec<usize>,
    marks: Vec<usize>,
    memo: HashMap<u32, usize>,
}

impl<'a> Machine<'a> {
    const MAX_POOL: usize = 1 << 23;
    const MAX_STACK: usize = 1 << 20;
    const MAX_STR: u64 = 1 << 20;

    fn new(p: &'a [u8]) -> Self {
        Self {
            p,
            at: 0,
            pool: Vec::new(),
            stack: Vec::new(),
            marks: Vec::new(),
            memo: HashMap::new(),
        }
    }

    fn no(&self, w: &str) -> (i32, String) {
        (
            RAD_E_FORMAT,
            format!("{w} at byte {} of the pickle", self.at),
        )
    }

    fn need(&self, k: usize) -> bool {
        self.p.len() - self.at >= k
    }

    fn add(&mut self, v: V) -> usize {
        let idx = self.pool.len();
        self.pool.push(v);
        idx
    }

    fn push(&mut self, v: usize) -> Result<(), (i32, String)> {
        if self.stack.len() >= Self::MAX_STACK || self.pool.len() >= Self::MAX_POOL {
            return Err(self.no("the pickle builds more than its bounds allow"));
        }
        self.stack.push(v);
        Ok(())
    }

    fn pop(&mut self) -> Option<usize> {
        let floor = self.marks.last().copied().unwrap_or(0);
        if self.stack.len() <= floor {
            return None;
        }
        self.stack.pop()
    }

    fn pop_mark(&mut self) -> Option<Vec<usize>> {
        let m = self.marks.pop()?;
        let items = self.stack[m..].to_vec();
        self.stack.truncate(m);
        Some(items)
    }

    fn read_line(&mut self) -> Option<String> {
        let rem = &self.p[self.at..];
        let nl = rem.iter().position(|&b| b == b'\n')?;
        if nl > 4096 {
            return None;
        }
        let s = String::from_utf8_lossy(&rem[..nl]).into_owned();
        self.at += nl + 1;
        Some(s)
    }

    fn push_str(&mut self, len: u64, is_bytes: bool) -> Result<(), (i32, String)> {
        if len > Self::MAX_STR || !self.need(len as usize) {
            return Err(self.no("a string past its bound or the pickle's end"));
        }
        let slice = &self.p[self.at..self.at + len as usize];
        self.at += len as usize;
        let v = if is_bytes {
            V::Bytes(slice.to_vec())
        } else {
            V::Str(String::from_utf8_lossy(slice).into_owned())
        };
        let idx = self.add(v);
        self.push(idx)
    }

    fn push_global(&mut self, mod_name: &str, name: &str) -> Result<(), (i32, String)> {
        let g = format!("{mod_name}.{name}");
        if !allowed_global(&g) {
            return Err(self.no(&format!(
                "the global '{g}', which a weights-only checkpoint does not name; nothing in the file is run, so it is refused"
            )));
        }
        let idx = self.add(V::Global(g));
        self.push(idx)
    }

    fn persistent_id(&mut self) -> Result<(), (i32, String)> {
        let Some(pid) = self.pop() else {
            return Err(self.no("BINPERSID with nothing to read"));
        };
        let V::Tuple(ref a) = self.pool[pid] else {
            return Err(self.no("a persistent id that is not a storage"));
        };
        if a.len() != 5 {
            return Err(self.no("a persistent id that is not a storage"));
        }
        let (V::Str(ref tag), V::Global(ref cls), V::Str(ref key), V::Int(numel)) = (
            &self.pool[a[0]],
            &self.pool[a[1]],
            &self.pool[a[2]],
            &self.pool[a[4]],
        ) else {
            return Err(self.no("a persistent id that is not a storage"));
        };
        if tag != "storage" {
            return Err(self.no("a persistent id that is not a storage"));
        }
        let dtype = storage_dtype(cls);
        if dtype == RAD_DT_INVALID {
            return Err(self.no(&format!("the storage class '{cls}'")));
        }
        if *numel < 0 {
            return Err(self.no("a storage of negative size"));
        }
        let st = V::Storage {
            cls: cls.clone(),
            dtype,
            key: key.clone(),
            numel: *numel,
        };
        let idx = self.add(st);
        self.push(idx)
    }

    fn reduce(&mut self) -> Result<(), (i32, String)> {
        let (Some(args), Some(fn_idx)) = (self.pop(), self.pop()) else {
            return Err(self.no("REDUCE without its callable and arguments"));
        };
        let V::Global(g) = self.pool[fn_idx].clone() else {
            return Err(self.no("REDUCE of something that is not a global"));
        };
        let V::Tuple(a) = self.pool[args].clone() else {
            return Err(self.no("REDUCE with arguments that are not a tuple"));
        };
        if g == "collections.OrderedDict" {
            if !a.is_empty() {
                return Err(self.no("an OrderedDict built from arguments"));
            }
            let idx = self.add(V::Dict(Vec::new()));
            return self.push(idx);
        }
        if g == "torch._utils._rebuild_tensor_v2" {
            if a.len() < 4 {
                return Err(self.no("_rebuild_tensor_v2 with arguments that are not a tensor's"));
            }
            let V::Storage { .. } = self.pool[a[0]] else {
                return Err(self.no("_rebuild_tensor_v2 with arguments that are not a tensor's"));
            };
            let V::Int(offset) = self.pool[a[1]] else {
                return Err(self.no("_rebuild_tensor_v2 with arguments that are not a tensor's"));
            };
            let V::Tuple(ref sz_elems) = self.pool[a[2]] else {
                return Err(self.no("_rebuild_tensor_v2 with arguments that are not a tensor's"));
            };
            let V::Tuple(ref st_elems) = self.pool[a[3]] else {
                return Err(self.no("_rebuild_tensor_v2 with arguments that are not a tensor's"));
            };
            let mut shape = Vec::with_capacity(sz_elems.len());
            for &d in sz_elems {
                let V::Int(v) = self.pool[d] else {
                    return Err(self.no("a tensor size that is not one"));
                };
                if v < 0 {
                    return Err(self.no("a tensor size that is not one"));
                }
                shape.push(v);
            }
            let mut stride = Vec::with_capacity(st_elems.len());
            for &d in st_elems {
                let V::Int(v) = self.pool[d] else {
                    return Err(self.no("a tensor stride that is not one"));
                };
                stride.push(v);
            }
            if shape.len() != stride.len() || shape.len() > RAD_MAX_RANK {
                return Err(self.no(&format!(
                    "a tensor whose size and stride disagree, or of rank past {RAD_MAX_RANK}"
                )));
            }
            let idx = self.add(V::Tensor {
                storage: a[0],
                offset,
                shape,
                stride,
            });
            return self.push(idx);
        }
        if g == "torch._utils._rebuild_parameter" {
            if a.is_empty() {
                return Err(self.no("_rebuild_parameter of a non-tensor"));
            }
            let V::Tensor { .. } = self.pool[a[0]] else {
                return Err(self.no("_rebuild_parameter of a non-tensor"));
            };
            return self.push(a[0]);
        }
        Err(self.no(&format!("a call of '{g}'")))
    }

    fn run(&mut self) -> Result<usize, (i32, String)> {
        while self.at < self.p.len() {
            let op = self.p[self.at];
            self.at += 1;
            match op {
                0x80 => {
                    // PROTO
                    if !self.need(1) || self.p[self.at] < 2 || self.p[self.at] > 5 {
                        return Err(self.no("a pickle protocol other than 2..5"));
                    }
                    self.at += 1;
                }
                0x95 => {
                    // FRAME
                    if !self.need(8) {
                        return Err(self.no("a truncated FRAME"));
                    }
                    self.at += 8;
                }
                b'c' => {
                    // GLOBAL
                    let Some(m) = self.read_line() else {
                        return Err(self.no("a malformed GLOBAL"));
                    };
                    let Some(n) = self.read_line() else {
                        return Err(self.no("a malformed GLOBAL"));
                    };
                    self.push_global(&m, &n)?;
                }
                0x93 => {
                    // STACK_GLOBAL
                    let (Some(nm), Some(md)) = (self.pop(), self.pop()) else {
                        return Err(self.no("STACK_GLOBAL without a module and a name"));
                    };
                    let (V::Str(ref m), V::Str(ref n)) = (&self.pool[md], &self.pool[nm]) else {
                        return Err(self.no("STACK_GLOBAL without a module and a name"));
                    };
                    let m = m.clone();
                    let n = n.clone();
                    self.push_global(&m, &n)?;
                }
                b'q' | b'r' | 0x94 => {
                    // BINPUT, LONG_BINPUT, MEMOIZE
                    let k = if op == b'q' {
                        if !self.need(1) {
                            return Err(self.no("a truncated BINPUT"));
                        }
                        let v = self.p[self.at] as u32;
                        self.at += 1;
                        v
                    } else if op == b'r' {
                        if !self.need(4) {
                            return Err(self.no("a truncated LONG_BINPUT"));
                        }
                        let v = u32_le(self.p, self.at);
                        self.at += 4;
                        v
                    } else {
                        self.memo.len() as u32
                    };
                    let Some(&top) = self.stack.last() else {
                        return Err(self.no("a memo store with nothing to store"));
                    };
                    if self.memo.len() >= Self::MAX_STACK {
                        return Err(self.no("a memo past its bound"));
                    }
                    self.memo.insert(k, top);
                }
                b'h' | b'j' => {
                    // BINGET, LONG_BINGET
                    let k = if op == b'h' {
                        if !self.need(1) {
                            return Err(self.no("a truncated BINGET"));
                        }
                        let v = self.p[self.at] as u32;
                        self.at += 1;
                        v
                    } else {
                        if !self.need(4) {
                            return Err(self.no("a truncated LONG_BINGET"));
                        }
                        let v = u32_le(self.p, self.at);
                        self.at += 4;
                        v
                    };
                    let Some(&idx) = self.memo.get(&k) else {
                        return Err(self.no("a memo read of an empty slot"));
                    };
                    self.push(idx)?;
                }
                b'(' => {
                    // MARK
                    if self.marks.len() >= Self::MAX_STACK {
                        return Err(self.no("marks past their bound"));
                    }
                    self.marks.push(self.stack.len());
                }
                b')' => {
                    let idx = self.add(V::Tuple(Vec::new()));
                    self.push(idx)?;
                }
                b't' | 0x85 | 0x86 | 0x87 => {
                    let elems = if op == b't' {
                        let Some(v) = self.pop_mark() else {
                            return Err(self.no("TUPLE without a mark"));
                        };
                        v
                    } else {
                        let k = (op - 0x84) as usize;
                        let mut v = vec![0usize; k];
                        for j in (0..k).rev() {
                            let Some(item) = self.pop() else {
                                return Err(self.no("a short tuple"));
                            };
                            v[j] = item;
                        }
                        v
                    };
                    let idx = self.add(V::Tuple(elems));
                    self.push(idx)?;
                }
                b']' => {
                    let idx = self.add(V::List(Vec::new()));
                    self.push(idx)?;
                }
                b'}' => {
                    let idx = self.add(V::Dict(Vec::new()));
                    self.push(idx)?;
                }
                b'a' | b'e' => {
                    let items = if op == b'a' {
                        let Some(it) = self.pop() else {
                            return Err(self.no("APPEND with nothing to append"));
                        };
                        vec![it]
                    } else {
                        let Some(v) = self.pop_mark() else {
                            return Err(self.no("APPENDS without a mark"));
                        };
                        v
                    };
                    let Some(&top) = self.stack.last() else {
                        return Err(self.no("APPEND to something that is not a list"));
                    };
                    let V::List(ref mut list) = self.pool[top] else {
                        return Err(self.no("APPEND to something that is not a list"));
                    };
                    list.extend_from_slice(&items);
                }
                b's' | b'u' => {
                    let kv = if op == b's' {
                        let (Some(v), Some(k)) = (self.pop(), self.pop()) else {
                            return Err(self.no("SETITEM without a pair"));
                        };
                        vec![k, v]
                    } else {
                        let Some(v) = self.pop_mark() else {
                            return Err(self.no("SETITEMS without whole pairs"));
                        };
                        if v.len() % 2 != 0 {
                            return Err(self.no("SETITEMS without whole pairs"));
                        }
                        v
                    };
                    let Some(&top) = self.stack.last() else {
                        return Err(self.no("a SETITEM on something that is not a dict"));
                    };
                    let V::Dict(ref mut d) = self.pool[top] else {
                        return Err(self.no("a SETITEM on something that is not a dict"));
                    };
                    d.extend_from_slice(&kv);
                }
                b'b' => {
                    if self.pop().is_none() {
                        return Err(self.no("BUILD without a state"));
                    }
                    let Some(&top) = self.stack.last() else {
                        return Err(self.no("BUILD of something other than a dict"));
                    };
                    if !matches!(self.pool[top], V::Dict(_)) {
                        return Err(self.no("BUILD of something other than a dict"));
                    }
                }
                b'X' | 0x8c | 0x8d | b'B' | b'C' | 0x8e => {
                    let w = if op == 0x8c || op == b'C' {
                        1
                    } else if op == 0x8d || op == 0x8e {
                        8
                    } else {
                        4
                    };
                    if !self.need(w) {
                        return Err(self.no("a truncated string length"));
                    }
                    let len = match w {
                        1 => self.p[self.at] as u64,
                        4 => u32_le(self.p, self.at) as u64,
                        _ => u64_le(self.p, self.at),
                    };
                    self.at += w;
                    let is_bytes = op == b'B' || op == b'C' || op == 0x8e;
                    self.push_str(len, is_bytes)?;
                }
                b'J' => {
                    if !self.need(4) {
                        return Err(self.no("a truncated BININT"));
                    }
                    let v = u32_le(self.p, self.at) as i32 as i64;
                    self.at += 4;
                    let idx = self.add(V::Int(v));
                    self.push(idx)?;
                }
                b'K' => {
                    if !self.need(1) {
                        return Err(self.no("a truncated BININT1"));
                    }
                    let v = self.p[self.at] as i64;
                    self.at += 1;
                    let idx = self.add(V::Int(v));
                    self.push(idx)?;
                }
                b'M' => {
                    if !self.need(2) {
                        return Err(self.no("a truncated BININT2"));
                    }
                    let v = u16_le(self.p, self.at) as i64;
                    self.at += 2;
                    let idx = self.add(V::Int(v));
                    self.push(idx)?;
                }
                0x8a => {
                    // LONG1
                    if !self.need(1) {
                        return Err(self.no("a truncated LONG1"));
                    }
                    let k = self.p[self.at] as usize;
                    self.at += 1;
                    if k > 8 || !self.need(k) {
                        return Err(self.no("a LONG1 wider than 64 bits"));
                    }
                    let mut v = 0u64;
                    for j in 0..k {
                        v |= (self.p[self.at + j] as u64) << (8 * j);
                    }
                    if k > 0 && k < 8 && (self.p[self.at + k - 1] & 0x80) != 0 {
                        v |= !0u64 << (8 * k);
                    }
                    self.at += k;
                    let idx = self.add(V::Int(v as i64));
                    self.push(idx)?;
                }
                b'G' => {
                    // BINFLOAT (big-endian)
                    if !self.need(8) {
                        return Err(self.no("a truncated BINFLOAT"));
                    }
                    let bits = u64::from_be_bytes(self.p[self.at..self.at + 8].try_into().unwrap());
                    self.at += 8;
                    let idx = self.add(V::Float(f64::from_bits(bits)));
                    self.push(idx)?;
                }
                0x88 | 0x89 => {
                    let idx = self.add(V::Bool(op == 0x88));
                    self.push(idx)?;
                }
                b'N' => {
                    let idx = self.add(V::None);
                    self.push(idx)?;
                }
                b'Q' => self.persistent_id()?,
                b'R' => self.reduce()?,
                b'.' => {
                    let Some(r) = self.pop() else {
                        return Err(self.no("STOP with nothing to return"));
                    };
                    return Ok(r);
                }
                _ => {
                    return Err(self.no(&format!(
                        "the opcode 0x{op:02x}, which a weights-only checkpoint does not use"
                    )));
                }
            }
        }
        Err(self.no("no STOP before the pickle's end"))
    }
}

const MAX_DICT_DEPTH: usize = 64;

fn walk(
    m: &Machine<'_>,
    d: usize,
    prefix: &str,
    depth: usize,
    seen: &mut [bool],
    out: &mut Vec<(String, usize)>,
) -> Result<(), (i32, String)> {
    if depth > MAX_DICT_DEPTH {
        return Err((
            RAD_E_FORMAT,
            format!("dicts nested deeper than {MAX_DICT_DEPTH} under '{prefix}'"),
        ));
    }
    if seen[d] {
        return Err((
            RAD_E_FORMAT,
            format!("a dict reached twice (under '{prefix}'); a state dict's dicts form a tree"),
        ));
    }
    seen[d] = true;
    let V::Dict(ref pairs) = m.pool[d] else {
        return Ok(());
    };
    let mut j = 0;
    while j + 1 < pairs.len() {
        let k = &m.pool[pairs[j]];
        let val_idx = pairs[j + 1];
        j += 2;
        let V::Str(ref ks) = *k else {
            continue;
        };
        let full = format!("{prefix}{ks}");
        match m.pool[val_idx] {
            V::Tensor { .. } => out.push((full, val_idx)),
            V::Dict(_) => {
                let mut next_prefix = full;
                next_prefix.push('.');
                walk(m, val_idx, &next_prefix, depth + 1, seen, out)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Zero-copy reader for PyTorch `.pth` zip checkpoints.
#[derive(Debug)]
pub struct TorchZipFile {
    path: String,
    tensors: Vec<TorchTensor>,
}

struct ParsedTorchTensor {
    name: String,
    dtype: u32,
    storage: String,
    shape: Vec<i64>,
    bytes: u64,
    abs_offset: usize,
}

fn parse_torch_zip_slice(raw: &[u8]) -> Result<Vec<ParsedTorchTensor>, (i32, String)> {
    let ent = zip_entries(raw)?;

    let mut dir = String::new();
    let mut n_pkl = 0usize;
    for name in ent.keys() {
        if let Some(sl) = name.find('/') {
            if &name[sl..] == "/data.pkl" {
                dir = name[..=sl].to_string();
                n_pkl += 1;
            }
        }
    }
    if n_pkl != 1 {
        return Err((
            RAD_E_FORMAT,
            if n_pkl > 0 {
                "more than one data.pkl".to_string()
            } else {
                "no <archive>/data.pkl: not a torch.save checkpoint".to_string()
            },
        ));
    }

    if let Some(bo) = ent.get(&format!("{dir}byteorder")) {
        let bo_slice = &raw[bo.offset..bo.offset + bo.bytes];
        if bo_slice != b"little" {
            return Err((RAD_E_FORMAT, "a big-endian checkpoint".to_string()));
        }
    }

    let pk = ent[&format!("{dir}data.pkl")];
    let pkl_slice = &raw[pk.offset..pk.offset + pk.bytes];
    let mut m = Machine::new(pkl_slice);
    let root = m.run()?;
    if !matches!(m.pool[root], V::Dict(_)) {
        return Err((
            RAD_E_FORMAT,
            "the pickle's result is not a state dict".to_string(),
        ));
    }

    let mut found = Vec::new();
    let mut seen = vec![false; m.pool.len()];
    walk(&m, root, "", 0, &mut seen, &mut found)?;

    let mut tensors = Vec::with_capacity(found.len());
    for (name, ti) in found {
        let V::Tensor {
            storage,
            offset,
            ref shape,
            ref stride,
        } = m.pool[ti]
        else {
            continue;
        };
        let V::Storage {
            ref cls,
            dtype,
            ref key,
            numel: storage_numel,
        } = m.pool[storage]
        else {
            continue;
        };
        let storage_path = format!("{dir}data/{key}");
        let Some(st_span) = ent.get(&storage_path) else {
            return Err((
                RAD_E_FORMAT,
                format!("'{name}' reads storage '{key}', which the archive does not hold"),
            ));
        };

        let esz = (rad_dtype_bits(dtype) / 8) as i64;
        let mut numel = 1i64;
        let mut contig = true;
        for d in (0..shape.len()).rev() {
            if shape[d] != 1 && stride[d] != numel {
                contig = false;
            }
            numel = numel
                .checked_mul(shape[d])
                .ok_or((RAD_E_FORMAT, format!("'{name}' has a size past 64 bits")))?;
        }

        if offset < 0 {
            return Err((
                RAD_E_FORMAT,
                format!("'{name}' does not fit its storage '{key}'"),
            ));
        }
        let end_elems = offset
            .checked_add(numel)
            .ok_or((RAD_E_FORMAT, format!("'{name}' has a size or offset past 64 bits")))?;
        let end_bytes = end_elems
            .checked_mul(esz)
            .ok_or((RAD_E_FORMAT, format!("'{name}' has a size or offset past 64 bits")))?;

        if !contig {
            return Err((
                RAD_E_FORMAT,
                format!("'{name}' is not contiguous in its storage"),
            ));
        }
        if offset > storage_numel
            || numel > storage_numel - offset
            || (end_bytes as u64) > st_span.bytes as u64
        {
            return Err((
                RAD_E_FORMAT,
                format!("'{name}' does not fit its storage '{key}'"),
            ));
        }
        if numel == 0 {
            continue;
        }
        let abs_offset = st_span.offset + (offset * esz) as usize;
        tensors.push(ParsedTorchTensor {
            name,
            dtype,
            storage: cls.clone(),
            shape: shape.clone(),
            bytes: (numel * esz) as u64,
            abs_offset,
        });
    }
    Ok(tensors)
}

impl TorchZipFile {
    pub fn open(path: &Path) -> Result<Self, (i32, String)> {
        let file = File::open(path).map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        let meta = file
            .metadata()
            .map_err(|e| (RAD_E_IO, format!("{}: {e}", path.display())))?;
        if meta.len() == 0 {
            return Err((RAD_E_FORMAT, format!("{}: empty file", path.display())));
        }
        // SAFETY: Read-only mapping of an immutable checkpoint file.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| (RAD_E_IO, format!("{}: mmap: {e}", path.display())))?;
        Self::from_backing(path.display().to_string(), Arc::new(Backing::Mmap(mmap)))
    }

    pub fn open_bytes(label: &str, bytes: Vec<u8>) -> Result<Self, (i32, String)> {
        Self::from_backing(label.to_string(), Arc::new(Backing::Owned(bytes)))
    }

    fn from_backing(path: String, backing: Arc<Backing>) -> Result<Self, (i32, String)> {
        let parsed = parse_torch_zip_slice(backing.as_slice())?;
        let tensors = parsed
            .into_iter()
            .map(|p| TorchTensor {
                name: p.name,
                dtype: p.dtype,
                storage: p.storage,
                shape: p.shape,
                bytes: p.bytes,
                backing: Arc::clone(&backing),
                abs_offset: p.abs_offset,
            })
            .collect();
        Ok(Self { path, tensors })
    }

    pub fn tensors(&self) -> &[TorchTensor] {
        &self.tensors
    }

    pub fn path(&self) -> &str {
        &self.path
    }
}

/// C ABI borrowed view of one [`TorchTensor`].
#[repr(C)]
pub struct RadRustTorchTensor {
    pub name: *const u8,
    pub name_len: usize,
    pub dtype: u32,
    pub _pad: u32,
    pub storage: *const u8,
    pub storage_len: usize,
    pub shape: *const i64,
    pub shape_len: usize,
    pub data: *const u8,
    pub bytes: u64,
}

pub type RadRustTorchParsedCb = unsafe extern "C" fn(
    ctx: *mut c_void,
    name: *const u8,
    name_len: usize,
    dtype: u32,
    storage: *const u8,
    storage_len: usize,
    shape: *const i64,
    shape_len: usize,
    data_off: usize,
    bytes: u64,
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

/// C ABI wrapper for [`TorchZipFile::open`].
///
/// # Safety
/// `path` must be a valid NUL-terminated C string; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_torch_zip_open(
    path: *const c_char,
    out: *mut *mut TorchZipFile,
    why: *mut u8,
    why_cap: usize,
) -> i32 {
    if path.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    *out = std::ptr::null_mut();
    let Ok(s) = CStr::from_ptr(path).to_str() else {
        write_err_buf(why, why_cap, "invalid UTF-8 path");
        return RAD_E_INVAL;
    };
    match TorchZipFile::open(Path::new(s)) {
        Ok(tz) => {
            *out = Box::into_raw(Box::new(tz));
            RAD_OK
        }
        Err((code, msg)) => {
            write_err_buf(why, why_cap, &msg);
            code
        }
    }
}

/// C ABI wrapper to close and free a [`TorchZipFile`].
///
/// # Safety
/// `tz` must be null or a pointer returned by [`rad_rust_torch_zip_open`] not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_torch_zip_close(tz: *mut TorchZipFile) {
    if !tz.is_null() {
        drop(Box::from_raw(tz));
    }
}

/// # Safety
/// `tz` must be null or a valid [`TorchZipFile`] handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_torch_zip_tensor_count(tz: *const TorchZipFile) -> usize {
    if tz.is_null() { 0 } else { (*tz).tensors().len() }
}

/// # Safety
/// `tz` must be a valid [`TorchZipFile`] handle; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_torch_zip_tensor_get(
    tz: *const TorchZipFile,
    idx: usize,
    out: *mut RadRustTorchTensor,
) -> bool {
    if tz.is_null() || out.is_null() {
        return false;
    }
    let Some(t) = (*tz).tensors().get(idx) else {
        return false;
    };
    *out = RadRustTorchTensor {
        name: t.name.as_ptr(),
        name_len: t.name.len(),
        dtype: t.dtype,
        _pad: 0,
        storage: t.storage.as_ptr(),
        storage_len: t.storage.len(),
        shape: t.shape.as_ptr(),
        shape_len: t.shape.len(),
        data: t.data_ptr(),
        bytes: t.bytes,
    };
    true
}

/// Zero-copy parser over caller-owned bytes (`TorchZipFile::open_bytes`).
///
/// # Safety
/// `data` must point to `bytes` readable bytes when `bytes > 0`; `on_tensor` must be callable.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_torch_zip_parse_bytes(
    data: *const u8,
    bytes: u64,
    on_tensor: Option<RadRustTorchParsedCb>,
    ctx: *mut c_void,
    why: *mut u8,
    why_cap: usize,
) -> i32 {
    let Some(cb) = on_tensor else {
        return RAD_E_INVAL;
    };
    let slice = if bytes == 0 {
        &[][..]
    } else if data.is_null() || bytes > usize::MAX as u64 {
        write_err_buf(why, why_cap, "invalid buffer");
        return RAD_E_INVAL;
    } else {
        std::slice::from_raw_parts(data, bytes as usize)
    };
    match parse_torch_zip_slice(slice) {
        Ok(tensors) => {
            for t in tensors {
                cb(
                    ctx,
                    t.name.as_ptr(),
                    t.name.len(),
                    t.dtype,
                    t.storage.as_ptr(),
                    t.storage.len(),
                    t.shape.as_ptr(),
                    t.shape.len(),
                    t.abs_offset,
                    t.bytes,
                );
            }
            RAD_OK
        }
        Err((code, msg)) => {
            write_err_buf(why, why_cap, &msg);
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        struct Cd {
            name: Vec<u8>,
            size: u32,
            loff: u32,
        }
        let mut cds = Vec::new();
        for &(name, data) in entries {
            let loff = out.len() as u32;
            let nb = name.as_bytes();
            // Local file header (30 bytes + name)
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes()); // ver
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // method = store
            out.extend_from_slice(&0u16.to_le_bytes()); // time
            out.extend_from_slice(&0u16.to_le_bytes()); // date
            out.extend_from_slice(&0u32.to_le_bytes()); // crc
            out.extend_from_slice(&(data.len() as u32).to_le_bytes()); // csize
            out.extend_from_slice(&(data.len() as u32).to_le_bytes()); // usize
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(nb);
            out.extend_from_slice(data);
            cds.push(Cd {
                name: nb.to_vec(),
                size: data.len() as u32,
                loff,
            });
        }
        let cd_off = out.len() as u32;
        for cd in &cds {
            out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // method = store
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&cd.size.to_le_bytes());
            out.extend_from_slice(&cd.size.to_le_bytes());
            out.extend_from_slice(&(cd.name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&cd.loff.to_le_bytes());
            out.extend_from_slice(&cd.name);
        }
        let cd_size = out.len() as u32 - cd_off;
        // EOCD
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(cds.len() as u16).to_le_bytes());
        out.extend_from_slice(&(cds.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn push_short_str(p: &mut Vec<u8>, s: &str) {
        p.push(0x8c); // SHORT_BINUNICODE
        p.push(s.len() as u8);
        p.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn pickle_and_zip_parser_reads_tensor_and_blocks_arbitrary_global() {
        // Build a minimal pickle v2/v4 state dict:
        // { "layer.weight": torch._utils._rebuild_tensor_v2(
        //     BINPERSID(('storage', torch.FloatStorage, '0', 'cpu', 2)), 0, (2,), (1,), False, OrderedDict()) }
        let mut pkl = Vec::new();
        pkl.extend_from_slice(&[0x80, 0x02]); // PROTO 2
        pkl.push(b'}'); // EMPTY_DICT
        push_short_str(&mut pkl, "layer.weight");
        pkl.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n");
        // args tuple:
        pkl.push(b'('); // MARK for outer tuple
        // 1) storage via BINPERSID
        pkl.push(b'(');
        push_short_str(&mut pkl, "storage");
        pkl.extend_from_slice(b"ctorch\nFloatStorage\n");
        push_short_str(&mut pkl, "0");
        push_short_str(&mut pkl, "cpu");
        pkl.extend_from_slice(&[b'K', 2]); // numel = 2
        pkl.push(b't'); // TUPLE (5)
        pkl.push(b'Q'); // BINPERSID
        // 2) offset = 0
        pkl.extend_from_slice(&[b'K', 0]);
        // 3) shape = (2,)
        pkl.extend_from_slice(&[b'K', 2, 0x85]); // TUPLE1
        // 4) stride = (1,)
        pkl.extend_from_slice(&[b'K', 1, 0x85]); // TUPLE1
        // 5) requires_grad = False
        pkl.push(0x89);
        // 6) OrderedDict()
        pkl.extend_from_slice(b"ccollections\nOrderedDict\n)R");
        pkl.push(b't'); // outer TUPLE
        pkl.push(b'R'); // REDUCE _rebuild_tensor_v2
        pkl.push(b's'); // SETITEM
        pkl.push(b'.'); // STOP

        let mut raw_f32 = Vec::new();
        raw_f32.extend_from_slice(&1.5f32.to_le_bytes());
        raw_f32.extend_from_slice(&(-2.25f32).to_le_bytes());

        let zip = build_stored_zip(&[
            ("archive/data.pkl", &pkl),
            ("archive/byteorder", b"little"),
            ("archive/data/0", &raw_f32),
        ]);

        let tz = TorchZipFile::open_bytes("test.pth", zip).unwrap();
        assert_eq!(tz.tensors().len(), 1);
        let t = &tz.tensors()[0];
        assert_eq!(t.name, "layer.weight");
        assert_eq!(t.dtype, RAD_F32);
        assert_eq!(t.shape, vec![2]);
        assert_eq!(t.data(), raw_f32.as_slice());

        // Arbitrary callable (os.system) must be refused.
        let evil_pkl = b"\x80\x02cos\nsystem\n\x8c\x02id\x85R.";
        let evil_zip = build_stored_zip(&[("archive/data.pkl", evil_pkl)]);
        let err = TorchZipFile::open_bytes("evil.pth", evil_zip).unwrap_err();
        assert_eq!(err.0, RAD_E_FORMAT);
        assert!(err.1.contains("os.system"));
    }
}
