//! Pure-host OpenAI/Anthropic/Responses schema parsing, key vetting,
//! message/tool normalization, SSE formatting, and response serialization.

use core::ffi::{c_char, c_void};
use core::fmt::Write as _;
use core::slice;
use std::cell::RefCell;
use std::collections::BTreeMap;

use rad_core::{
    log_sanitize, row_pool_run, RAD_E_INVAL, RAD_E_NOTFOUND, RAD_E_UNSUPPORTED, RAD_OK,
};
use rad_simd::{b64_decode_run, b64_encode_run, level as simd_level, Level as SimdLevel};

use crate::json_partial::{json_complete, json_escape_into, json_quote_append};

pub const JSON_MAX_DEPTH: usize = 1024;
pub const RAD_MAX_LOGPROBS: i64 = 20;
pub const RAD_MEDIA_MARKER: &str = "<__media__>";
pub const SSE_DONE: &str = "data: [DONE]\n\n";

pub type BytesCb = extern "C" fn(*mut c_void, *const u8, usize);
pub type ErrorCb = extern "C" fn(
    *mut c_void,
    i32,               // status
    *const u8,         // type ptr
    usize,             // type len
    *const u8,         // msg ptr
    usize,             // msg len
    *const u8,         // param ptr
    usize,             // param len
    *const u8,         // code ptr
    usize,             // code len
    *const *const u8,  // supported ptrs
    *const usize,      // supported lens
    usize,             // supported count
    i64,               // n_prompt_tokens
    i64,               // n_ctx
);

#[inline]
unsafe fn slice_from_raw<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

#[inline]
unsafe fn str_from_raw<'a>(ptr: *const u8, len: usize) -> &'a str {
    let b = unsafe { slice_from_raw(ptr, len) };
    core::str::from_utf8(b).unwrap_or("")
}

#[inline]
fn emit_bytes(cb: Option<BytesCb>, ctx: *mut c_void, b: &[u8]) {
    if let Some(f) = cb {
        if !b.is_empty() {
            f(ctx, b.as_ptr(), b.len());
        }
    }
}

/* ================================================================== errors */

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: i32,
    pub err_type: String,
    pub message: String,
    pub param: String,
    pub code: String,
    pub supported: Vec<String>,
    pub n_prompt_tokens: i64,
    pub n_ctx: i64,
}

impl Default for ApiError {
    fn default() -> Self {
        Self {
            status: 400,
            err_type: "invalid_request_error".to_string(),
            message: String::new(),
            param: String::new(),
            code: String::new(),
            supported: Vec::new(),
            n_prompt_tokens: -1,
            n_ctx: -1,
        }
    }
}

impl ApiError {
    pub fn bad(param: &str, why: &str) -> Self {
        Self {
            status: 400,
            err_type: "invalid_request_error".to_string(),
            message: if param.is_empty() {
                why.to_string()
            } else {
                format!("{param}: {why}")
            },
            param: param.to_string(),
            ..Self::default()
        }
    }

    pub fn unsupported(param: &str, why: &str) -> Self {
        let mut e = Self::bad(param, why);
        e.code = "unsupported_parameter".to_string();
        e
    }

    pub fn not_implemented(what: &str) -> Self {
        Self {
            status: 501,
            err_type: "not_implemented_error".to_string(),
            message: what.to_string(),
            ..Self::default()
        }
    }

    pub fn dump_bytes(&self, raw_msg_bytes: Option<&[u8]>) -> String {
        let mut out = String::with_capacity(128 + self.message.len());
        out.push_str("{\"error\":{\"message\":");
        if let Some(b) = raw_msg_bytes {
            append_json_str_replace(&mut out, b);
        } else {
            append_json_str_replace(&mut out, self.message.as_bytes());
        }
        out.push_str(",\"type\":");
        append_json_str_replace(&mut out, self.err_type.as_bytes());
        out.push_str(",\"param\":");
        if self.param.is_empty() {
            out.push_str("null");
        } else {
            append_json_str_replace(&mut out, self.param.as_bytes());
        }
        out.push_str(",\"code\":");
        if self.code.is_empty() {
            out.push_str("null");
        } else {
            append_json_str_replace(&mut out, self.code.as_bytes());
        }
        if !self.supported.is_empty() {
            out.push_str(",\"supported\":[");
            for (i, s) in self.supported.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                append_json_str_replace(&mut out, s.as_bytes());
            }
            out.push(']');
        }
        if self.n_prompt_tokens >= 0 {
            let _ = write!(out, ",\"n_prompt_tokens\":{}", self.n_prompt_tokens);
        }
        if self.n_ctx >= 0 {
            let _ = write!(out, ",\"n_ctx\":{}", self.n_ctx);
        }
        out.push_str("}}");
        out
    }

    pub fn emit(&self, cb: Option<ErrorCb>, ctx: *mut c_void) {
        if let Some(f) = cb {
            let ptrs: Vec<*const u8> = self.supported.iter().map(|s| s.as_ptr()).collect();
            let lens: Vec<usize> = self.supported.iter().map(|s| s.len()).collect();
            f(
                ctx,
                self.status,
                self.err_type.as_ptr(),
                self.err_type.len(),
                self.message.as_ptr(),
                self.message.len(),
                self.param.as_ptr(),
                self.param.len(),
                self.code.as_ptr(),
                self.code.len(),
                if ptrs.is_empty() {
                    core::ptr::null()
                } else {
                    ptrs.as_ptr()
                },
                if lens.is_empty() {
                    core::ptr::null()
                } else {
                    lens.as_ptr()
                },
                self.supported.len(),
                self.n_prompt_tokens,
                self.n_ctx,
            );
        }
    }
}

/* ================================================================== small helpers */

pub fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn random_id(prefix: &str) -> String {
    use core::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);

    thread_local! {
        static STATE: Cell<(u64, u64)> = Cell::new((0, 0));
    }

    let (a, b) = STATE.with(|st| {
        let mut s = st.get();
        if s.0 == 0 && s.1 == 0 {
            let mut seed = [0u8; 16];
            let mut filled = false;
            if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
                use std::io::Read;
                if f.read_exact(&mut seed).is_ok() {
                    filled = true;
                }
            }
            if filled {
                s.0 = u64::from_le_bytes(seed[0..8].try_into().unwrap());
                s.1 = u64::from_le_bytes(seed[8..16].try_into().unwrap());
            } else {
                let t = rad_core::mono_ns();
                let c = COUNTER.fetch_add(1, Ordering::Relaxed);
                s.0 = t ^ 0x243f_6a88_85a3_08d3;
                s.1 = c.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1319_8a2e_0370_7344;
            }
            if s.0 == 0 && s.1 == 0 {
                s.0 = 1;
            }
        }
        // xorshift128+
        let mut x = s.0;
        let y = s.1;
        s.0 = y;
        x ^= x << 23;
        s.1 = x ^ y ^ (x >> 17) ^ (y >> 26);
        let out_a = s.1.wrapping_add(y);
        let mut x2 = s.0;
        let y2 = s.1;
        s.0 = y2;
        x2 ^= x2 << 23;
        s.1 = x2 ^ y2 ^ (x2 >> 17) ^ (y2 >> 26);
        let out_b = s.1.wrapping_add(y2);
        st.set(s);
        (out_a, out_b)
    });

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(prefix.len() + 24);
    out.push_str(prefix);
    for i in 0..16 {
        out.push(HEX[((a >> (i * 4)) & 0xF) as usize] as char);
    }
    for i in 0..8 {
        out.push(HEX[((b >> (i * 4)) & 0xF) as usize] as char);
    }
    out
}

pub fn random_u64() -> u64 {
    use core::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0x517c_c1b7_2722_0a95);
    thread_local! {
        static RNG: Cell<u64> = Cell::new(0);
    }
    RNG.with(|c| {
        let mut x = c.get();
        if x == 0 {
            let mut buf = [0u8; 8];
            let mut ok = false;
            if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
                use std::io::Read;
                ok = f.read_exact(&mut buf).is_ok();
            }
            x = if ok {
                u64::from_le_bytes(buf)
            } else {
                rad_core::mono_ns() ^ COUNTER.fetch_add(1, Ordering::Relaxed)
            };
            if x == 0 {
                x = 0x9e37_79b9_7f4a_7c15;
            }
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        c.set(x);
        x
    })
}

pub fn replace_all(s: &str, from: &str, to: &str) -> String {
    if from.is_empty() {
        return s.to_string();
    }
    s.replace(from, to)
}

const KB64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let len = data.len();
    let mut out = vec![0u8; (len + 2) / 3 * 4];
    let mut i = unsafe { b64_encode_run(data.as_ptr(), len, out.as_mut_ptr()) };
    let mut w = i / 3 * 4;
    while i + 2 < len {
        let v = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8) | (data[i + 2] as u32);
        out[w] = KB64[((v >> 18) & 63) as usize];
        out[w + 1] = KB64[((v >> 12) & 63) as usize];
        out[w + 2] = KB64[((v >> 6) & 63) as usize];
        out[w + 3] = KB64[(v & 63) as usize];
        w += 4;
        i += 3;
    }
    if i < len {
        let mut v = (data[i] as u32) << 16;
        let two = i + 1 < len;
        if two {
            v |= (data[i + 1] as u32) << 8;
        }
        out[w] = KB64[((v >> 18) & 63) as usize];
        out[w + 1] = KB64[((v >> 12) & 63) as usize];
        out[w + 2] = if two {
            KB64[((v >> 6) & 63) as usize]
        } else {
            b'='
        };
        out[w + 3] = b'=';
    }
    // SAFETY: `out` contains only ASCII base64 characters and '='.
    unsafe { String::from_utf8_unchecked(out) }
}

const B64_TABLE: [i8; 256] = {
    let mut t = [-1i8; 256];
    let mut i = 0usize;
    while i < 26 {
        t[(b'A' as usize) + i] = i as i8;
        t[(b'a' as usize) + i] = (26 + i) as i8;
        i += 1;
    }
    let mut d = 0usize;
    while d < 10 {
        t[(b'0' as usize) + d] = (52 + d) as i8;
        d += 1;
    }
    t[b'+' as usize] = 62;
    t[b'/' as usize] = 63;
    t[b'=' as usize] = -2;
    t[b'\n' as usize] = -2;
    t[b'\r' as usize] = -2;
    t[b' ' as usize] = -2;
    t[b'\t' as usize] = -2;
    t
};

pub fn base64_decode(input: &[u8]) -> Option<Vec<u8>> {
    let mut out = vec![0u8; input.len() * 3 / 4 + 3];
    let mut p = 0usize;
    let end = input.len();
    let mut o = 0usize;
    let mut acc: u32 = 0;
    let mut bits: i32 = 0;
    let mut vec_from = if simd_level() > SimdLevel::Scalar as i32 {
        0
    } else {
        end
    };

    while p < end {
        if bits == 0 && p >= vec_from && end - p >= 16 {
            let k = unsafe {
                b64_decode_run(
                    input.as_ptr().add(p),
                    end - p,
                    out.as_mut_ptr().add(o),
                )
            };
            p += k;
            o += k / 4 * 3;
            if p == end {
                break;
            }
            vec_from = p + 16;
        }
        if bits == 0 && end - p >= 4 {
            let a = B64_TABLE[input[p] as usize] as i32;
            let b = B64_TABLE[input[p + 1] as usize] as i32;
            let c = B64_TABLE[input[p + 2] as usize] as i32;
            let d = B64_TABLE[input[p + 3] as usize] as i32;
            if (a | b | c | d) >= 0 {
                let v = ((a as u32) << 18)
                    | ((b as u32) << 12)
                    | ((c as u32) << 6)
                    | (d as u32);
                out[o] = (v >> 16) as u8;
                out[o + 1] = (v >> 8) as u8;
                out[o + 2] = v as u8;
                o += 3;
                p += 4;
                continue;
            }
        }
        let v = B64_TABLE[input[p] as usize];
        p += 1;
        if v == -2 {
            continue;
        }
        if v < 0 {
            return None;
        }
        acc = (acc << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out[o] = ((acc >> bits) & 0xFF) as u8;
            o += 1;
        }
    }
    out.truncate(o);
    Some(out)
}

pub fn decode_base64_or_data_url(
    s: &str,
    field: &str,
    require_data_url: bool,
) -> Result<Vec<u8>, ApiError> {
    if let Some(rest) = s.strip_prefix("data:") {
        let Some(comma) = rest.find(',') else {
            return Err(ApiError::bad(field, "malformed data: URL"));
        };
        let meta = &rest[..comma];
        if !meta.contains("base64") {
            return Err(ApiError::bad(field, "data: URL must be base64 encoded"));
        }
        return base64_decode(rest[comma + 1..].as_bytes())
            .ok_or_else(|| ApiError::bad(field, "invalid base64"));
    }
    if require_data_url {
        return Err(ApiError::bad(
            field,
            "only data: URLs are accepted; the server does not fetch remote URLs on a request's behalf",
        ));
    }
    base64_decode(s.as_bytes()).ok_or_else(|| ApiError::bad(field, "invalid base64"))
}

pub fn json_value_budget(max_ctx: i64) -> i64 {
    const FLOOR: i64 = 1 << 20;
    const PER_TOKEN: i64 = 16;
    FLOOR + PER_TOKEN * max_ctx.max(0)
}

pub fn json_text_depth(s: &[u8]) -> i32 {
    let mut d = 0i32;
    let mut most = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for &c in s {
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        if c == b'"' {
            in_str = true;
        } else if c == b'[' || c == b'{' {
            d += 1;
            if d > most {
                most = d;
            }
        } else if (c == b']' || c == b'}') && d > 0 {
            d -= 1;
        }
    }
    most
}

pub fn session_label_of(s: &str) -> String {
    let t = log_sanitize(s);
    const MAX: usize = 128;
    if t.len() <= MAX {
        return t;
    }
    let b = t.as_bytes();
    let mut cut = MAX;
    while cut > 0 && (b[cut] & 0xC0) == 0x80 {
        cut -= 1;
    }
    t[..cut].to_string()
}

pub fn dry_breakers(deployment: &[String], set: bool) -> Vec<String> {
    if set || !deployment.is_empty() {
        deployment.to_vec()
    } else {
        vec![
            "\n".to_string(),
            ":".to_string(),
            "\"".to_string(),
            "*".to_string(),
        ]
    }
}

/* ================================================================== bounded JSON parser & dumper */

#[derive(Debug, Clone, PartialEq)]
pub enum JsonNum {
    I64(i64),
    U64(u64),
    F64(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(JsonNum),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl Drop for JsonVal {
    fn drop(&mut self) {
        let mut stack: Vec<JsonVal> = Vec::new();
        match self {
            JsonVal::Arr(v) => stack.append(v),
            JsonVal::Obj(v) => {
                stack.extend(core::mem::take(v).into_iter().map(|(_, val)| val));
            }
            _ => return,
        }
        while let Some(mut node) = stack.pop() {
            match &mut node {
                JsonVal::Arr(v) => stack.append(v),
                JsonVal::Obj(v) => {
                    stack.extend(core::mem::take(v).into_iter().map(|(_, val)| val));
                }
                _ => {}
            }
        }
    }
}

impl JsonVal {
    pub fn is_null(&self) -> bool {
        matches!(self, JsonVal::Null)
    }
    pub fn is_bool(&self) -> bool {
        matches!(self, JsonVal::Bool(_))
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn is_number(&self) -> bool {
        matches!(self, JsonVal::Num(_))
    }
    pub fn is_integer(&self) -> bool {
        matches!(self, JsonVal::Num(JsonNum::I64(_) | JsonNum::U64(_)))
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(JsonNum::I64(i)) => Some(*i as f64),
            JsonVal::Num(JsonNum::U64(u)) => Some(*u as f64),
            JsonVal::Num(JsonNum::F64(f)) => Some(*f),
            _ => None,
        }
    }
    pub fn as_i64_raw(&self) -> Option<i64> {
        match self {
            JsonVal::Num(JsonNum::I64(i)) => Some(*i),
            JsonVal::Num(JsonNum::U64(u)) => Some(*u as i64),
            _ => None,
        }
    }
    pub fn as_i32_exact(&self) -> Result<i64, String> {
        match self {
            JsonVal::Num(JsonNum::U64(u)) => {
                if *u <= i32::MAX as u64 {
                    Ok(*u as i64)
                } else {
                    Err(format!("must fit in a 32-bit signed integer, got {u}"))
                }
            }
            JsonVal::Num(JsonNum::I64(i)) => {
                if *i >= i32::MIN as i64 && *i <= i32::MAX as i64 {
                    Ok(*i)
                } else {
                    Err(format!("must fit in a 32-bit signed integer, got {i}"))
                }
            }
            _ => Err("expected an integer".to_string()),
        }
    }
    pub fn as_token_id(&self) -> Option<i32> {
        match self {
            JsonVal::Num(JsonNum::U64(u)) if *u <= i32::MAX as u64 => Some(*u as i32),
            JsonVal::Num(JsonNum::I64(i)) if *i >= 0 && *i <= i32::MAX as i64 => Some(*i as i32),
            _ => None,
        }
    }
    pub fn is_str(&self) -> bool {
        matches!(self, JsonVal::Str(_))
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    pub fn as_arr_mut(&mut self) -> Option<&mut Vec<JsonVal>> {
        match self {
            JsonVal::Arr(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            JsonVal::Obj(o) => Some(o.as_slice()),
            _ => None,
        }
    }
    pub fn as_obj_mut(&mut self) -> Option<&mut Vec<(String, JsonVal)>> {
        match self {
            JsonVal::Obj(o) => Some(o),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(o) = self {
            for (k, v) in o {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }
    pub fn get_mut(&mut self, key: &str) -> Option<&mut JsonVal> {
        if let JsonVal::Obj(o) = self {
            for (k, v) in o {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }
    pub fn contains(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
    pub fn set(&mut self, key: String, val: JsonVal) {
        if let JsonVal::Obj(o) = self {
            for (k, v) in o.iter_mut() {
                if *k == key {
                    *v = val;
                    return;
                }
            }
            o.push((key, val));
        }
    }
    pub fn remove(&mut self, key: &str) -> Option<JsonVal> {
        if let JsonVal::Obj(o) = self {
            if let Some(pos) = o.iter().position(|(k, _)| k == key) {
                return Some(o.remove(pos).1);
            }
        }
        None
    }
    pub fn str_or(&self, key: &str, def: &str) -> String {
        self.get(key)
            .and_then(|v| v.as_str())
            .unwrap_or(def)
            .to_string()
    }
    pub fn empty_value(&self) -> bool {
        match self {
            JsonVal::Null => true,
            JsonVal::Str(s) => s.is_empty(),
            JsonVal::Arr(a) => a.is_empty(),
            JsonVal::Obj(o) => o.is_empty(),
            _ => false,
        }
    }

    pub fn dump(&self) -> String {
        let mut out = String::new();
        self.dump_into(&mut out);
        out
    }

    pub fn dump_into(&self, out: &mut String) {
        // Iterative dumper to avoid stack overflow up to JSON_MAX_DEPTH.
        enum Frame<'a> {
            Val(&'a JsonVal),
            Raw(&'static str),
            Key(&'a str),
        }
        let mut stack = Vec::with_capacity(64);
        stack.push(Frame::Val(self));
        while let Some(item) = stack.pop() {
            match item {
                Frame::Raw(s) => out.push_str(s),
                Frame::Key(k) => {
                    append_json_str(out, k);
                    out.push(':');
                }
                Frame::Val(v) => match v {
                    JsonVal::Null => out.push_str("null"),
                    JsonVal::Bool(true) => out.push_str("true"),
                    JsonVal::Bool(false) => out.push_str("false"),
                    JsonVal::Num(JsonNum::I64(i)) => {
                        let _ = write!(out, "{i}");
                    }
                    JsonVal::Num(JsonNum::U64(u)) => {
                        let _ = write!(out, "{u}");
                    }
                    JsonVal::Num(JsonNum::F64(f)) => append_shortest_f64(out, *f),
                    JsonVal::Str(s) => append_json_str(out, s),
                    JsonVal::Arr(a) => {
                        out.push('[');
                        stack.push(Frame::Raw("]"));
                        for (i, el) in a.iter().enumerate().rev() {
                            stack.push(Frame::Val(el));
                            if i > 0 {
                                stack.push(Frame::Raw(","));
                            }
                        }
                    }
                    JsonVal::Obj(o) => {
                        out.push('{');
                        stack.push(Frame::Raw("}"));
                        for (i, (k, val)) in o.iter().enumerate().rev() {
                            stack.push(Frame::Val(val));
                            stack.push(Frame::Key(k.as_str()));
                            if i > 0 {
                                stack.push(Frame::Raw(","));
                            }
                        }
                    }
                },
            }
        }
    }
}

fn append_json_str(out: &mut String, s: &str) {
    if !json_quote_append(out, s.as_bytes()) {
        out.push('"');
        json_escape_into(out, s);
        out.push('"');
    }
}

fn append_json_str_replace(out: &mut String, raw: &[u8]) {
    if json_quote_append(out, raw) {
        return;
    }
    let s = String::from_utf8_lossy(raw);
    out.push('"');
    json_escape_into(out, &s);
    out.push('"');
}

/// Exact `append_shortest` formatting matching `core/util/json.cpp`.
pub fn append_shortest_f64(out: &mut String, d: f64) {
    if !d.is_finite() {
        out.push_str("null");
        return;
    }
    if d == 0.0 {
        out.push_str(if d.is_sign_negative() { "-0.0" } else { "0.0" });
        return;
    }
    let mut sci = SciBuf::new();
    let _ = write!(sci, "{d:e}");
    format_sci_shortest(out, sci.as_str());
}

pub fn append_shortest_f32(out: &mut String, f: f32) {
    if !f.is_finite() {
        out.push_str("null");
        return;
    }
    if f == 0.0 {
        out.push_str(if f.is_sign_negative() { "-0.0" } else { "0.0" });
        return;
    }
    let mut sci = SciBuf::new();
    let _ = write!(sci, "{f:e}");
    format_sci_shortest(out, sci.as_str());
}

struct SciBuf {
    buf: [u8; 48],
    len: usize,
}

impl SciBuf {
    fn new() -> Self {
        Self {
            buf: [0; 48],
            len: 0,
        }
    }
    fn as_str(&self) -> &str {
        // SAFETY: `write!` formats ASCII digits, '.', '-', '+', 'e'.
        unsafe { core::str::from_utf8_unchecked(&self.buf[..self.len]) }
    }
}

impl core::fmt::Write for SciBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let b = s.as_bytes();
        let take = b.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + take].copy_from_slice(&b[..take]);
        self.len += take;
        Ok(())
    }
}

fn format_sci_shortest(out: &mut String, sci: &str) {
    let b = sci.as_bytes();
    let mut o = [0u8; 48];
    let mut w = 0usize;
    let mut p = 0usize;
    if p < b.len() && b[p] == b'-' {
        o[w] = b'-';
        w += 1;
        p += 1;
    }
    let mut dig = [0u8; 24];
    let mut k = 0usize;
    while p < b.len() && b[p] != b'e' {
        if b[p] != b'.' && k < dig.len() {
            dig[k] = b[p];
            k += 1;
        }
        p += 1;
    }
    let mut q = p + 1;
    let neg_e = q < b.len() && b[q] == b'-';
    if q < b.len() && (b[q] == b'-' || b[q] == b'+') {
        q += 1;
    }
    let mut e = 0i32;
    while q < b.len() {
        e = e * 10 + (b[q] - b'0') as i32;
        q += 1;
    }
    if neg_e {
        e = -e;
    }
    let n = e + 1;
    let ki = k as i32;
    if ki <= n && n <= 15 {
        o[w..w + k].copy_from_slice(&dig[..k]);
        w += k;
        let zeros = (n - ki) as usize;
        o[w..w + zeros].fill(b'0');
        w += zeros;
        o[w] = b'.';
        o[w + 1] = b'0';
        w += 2;
    } else if 0 < n && n <= 15 {
        let nu = n as usize;
        o[w..w + nu].copy_from_slice(&dig[..nu]);
        w += nu;
        o[w] = b'.';
        w += 1;
        o[w..w + (k - nu)].copy_from_slice(&dig[nu..k]);
        w += k - nu;
    } else if -4 < n && n <= 0 {
        o[w] = b'0';
        o[w + 1] = b'.';
        w += 2;
        let zeros = (-n) as usize;
        o[w..w + zeros].fill(b'0');
        w += zeros;
        o[w..w + k].copy_from_slice(&dig[..k]);
        w += k;
    } else {
        o[w] = dig[0];
        w += 1;
        if k > 1 {
            o[w] = b'.';
            w += 1;
            o[w..w + (k - 1)].copy_from_slice(&dig[1..k]);
            w += k - 1;
        }
        o[w] = b'e';
        o[w + 1] = if e < 0 { b'-' } else { b'+' };
        w += 2;
        let a = e.abs();
        if a >= 100 {
            o[w] = b'0' + (a / 100) as u8;
            w += 1;
        }
        o[w] = b'0' + ((a / 10) % 10) as u8;
        o[w + 1] = b'0' + (a % 10) as u8;
        w += 2;
    }
    // SAFETY: `o[..w]` contains only ASCII bytes.
    out.push_str(unsafe { core::str::from_utf8_unchecked(&o[..w]) });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonParseErr {
    Syntax,
    OverBudget,
    TooDeep,
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    budget: i64,
    values: i64,
    max_depth: usize,
}

enum BuildFrame {
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>, Option<String>),
}

impl<'a> Parser<'a> {
    fn new(raw: &'a [u8], budget: i64, max_depth: usize) -> Result<Self, JsonParseErr> {
        let s = if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
            &raw[3..]
        } else {
            raw
        };
        if core::str::from_utf8(s).is_err() {
            return Err(JsonParseErr::Syntax);
        }
        Ok(Self {
            s,
            i: 0,
            budget,
            values: 0,
            max_depth,
        })
    }

    #[inline]
    fn ws(&mut self) {
        while self.i < self.s.len() {
            match self.s[self.i] {
                b' ' | b'\t' | b'\n' | b'\r' => self.i += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn count_val(&mut self) -> Result<(), JsonParseErr> {
        self.values += 1;
        if self.budget >= 0 && self.values > self.budget {
            Err(JsonParseErr::OverBudget)
        } else {
            Ok(())
        }
    }

    fn hex4(&mut self) -> Result<u32, JsonParseErr> {
        if self.i + 4 > self.s.len() {
            return Err(JsonParseErr::Syntax);
        }
        let mut v = 0u32;
        for &b in &self.s[self.i..self.i + 4] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(JsonParseErr::Syntax),
            };
            v = (v << 4) | d;
        }
        self.i += 4;
        Ok(v)
    }

    fn parse_str_opt(&mut self, mut out: Option<&mut String>) -> Result<(), JsonParseErr> {
        if self.i >= self.s.len() || self.s[self.i] != b'"' {
            return Err(JsonParseErr::Syntax);
        }
        self.i += 1;
        let start = self.i;
        // Fast path: scan until '"' or '\' or control byte < 0x20.
        while self.i < self.s.len() {
            let b = self.s[self.i];
            if b == b'"' {
                if let Some(ref mut dst) = out {
                    let s = unsafe { core::str::from_utf8_unchecked(&self.s[start..self.i]) };
                    dst.push_str(s);
                }
                self.i += 1;
                return Ok(());
            }
            if b == b'\\' || b < 0x20 {
                break;
            }
            self.i += 1;
        }
        if let Some(ref mut dst) = out {
            let prefix = unsafe { core::str::from_utf8_unchecked(&self.s[start..self.i]) };
            dst.push_str(prefix);
        }
        while self.i < self.s.len() {
            let b = self.s[self.i];
            if b == b'"' {
                self.i += 1;
                return Ok(());
            }
            if b < 0x20 {
                return Err(JsonParseErr::Syntax);
            }
            if b == b'\\' {
                self.i += 1;
                if self.i >= self.s.len() {
                    return Err(JsonParseErr::Syntax);
                }
                let esc_ch = match self.s[self.i] {
                    b'"' => {
                        self.i += 1;
                        '"'
                    }
                    b'\\' => {
                        self.i += 1;
                        '\\'
                    }
                    b'/' => {
                        self.i += 1;
                        '/'
                    }
                    b'b' => {
                        self.i += 1;
                        '\x08'
                    }
                    b'f' => {
                        self.i += 1;
                        '\x0c'
                    }
                    b'n' => {
                        self.i += 1;
                        '\n'
                    }
                    b'r' => {
                        self.i += 1;
                        '\r'
                    }
                    b't' => {
                        self.i += 1;
                        '\t'
                    }
                    b'u' => {
                        self.i += 1;
                        let cp = self.hex4()?;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            if self.i + 2 > self.s.len()
                                || self.s[self.i] != b'\\'
                                || self.s[self.i + 1] != b'u'
                            {
                                return Err(JsonParseErr::Syntax);
                            }
                            self.i += 2;
                            let low = self.hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(JsonParseErr::Syntax);
                            }
                            let full = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            char::from_u32(full).ok_or(JsonParseErr::Syntax)?
                        } else if (0xDC00..=0xDFFF).contains(&cp) {
                            return Err(JsonParseErr::Syntax);
                        } else {
                            char::from_u32(cp).ok_or(JsonParseErr::Syntax)?
                        }
                    }
                    _ => return Err(JsonParseErr::Syntax),
                };
                if let Some(ref mut dst) = out {
                    dst.push(esc_ch);
                }
            } else {
                let rest = unsafe { core::str::from_utf8_unchecked(&self.s[self.i..]) };
                let ch = rest.chars().next().ok_or(JsonParseErr::Syntax)?;
                if let Some(ref mut dst) = out {
                    dst.push(ch);
                }
                self.i += ch.len_utf8();
            }
        }
        Err(JsonParseErr::Syntax)
    }

    fn parse_str(&mut self) -> Result<String, JsonParseErr> {
        let mut s = String::new();
        self.parse_str_opt(Some(&mut s))?;
        Ok(s)
    }

    fn skip_str(&mut self) -> Result<(), JsonParseErr> {
        self.parse_str_opt(None)
    }

    fn parse_num(&mut self) -> Result<JsonNum, JsonParseErr> {
        let start = self.i;
        let neg = self.i < self.s.len() && self.s[self.i] == b'-';
        if neg {
            self.i += 1;
        }
        if self.i >= self.s.len() {
            return Err(JsonParseErr::Syntax);
        }
        if self.s[self.i] == b'0' {
            self.i += 1;
            if self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                return Err(JsonParseErr::Syntax);
            }
        } else if self.s[self.i].is_ascii_digit() {
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                self.i += 1;
            }
        } else {
            return Err(JsonParseErr::Syntax);
        }
        let mut is_float = false;
        if self.i < self.s.len() && self.s[self.i] == b'.' {
            is_float = true;
            self.i += 1;
            if self.i >= self.s.len() || !self.s[self.i].is_ascii_digit() {
                return Err(JsonParseErr::Syntax);
            }
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if self.i < self.s.len() && (self.s[self.i] == b'e' || self.s[self.i] == b'E') {
            is_float = true;
            self.i += 1;
            if self.i < self.s.len() && (self.s[self.i] == b'+' || self.s[self.i] == b'-') {
                self.i += 1;
            }
            if self.i >= self.s.len() || !self.s[self.i].is_ascii_digit() {
                return Err(JsonParseErr::Syntax);
            }
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        let raw = unsafe { core::str::from_utf8_unchecked(&self.s[start..self.i]) };
        if !is_float {
            if neg {
                if let Ok(v) = raw.parse::<i64>() {
                    return Ok(JsonNum::I64(v));
                }
            } else if let Ok(v) = raw.parse::<u64>() {
                return Ok(JsonNum::U64(v));
            }
        }
        let f = raw.parse::<f64>().map_err(|_| JsonParseErr::Syntax)?;
        if !f.is_finite() {
            return Err(JsonParseErr::Syntax);
        }
        Ok(JsonNum::F64(f))
    }

    fn parse_lit_ok(&mut self, lit: &[u8]) -> Result<(), JsonParseErr> {
        if self.s.len() - self.i < lit.len() || &self.s[self.i..self.i + lit.len()] != lit {
            return Err(JsonParseErr::Syntax);
        }
        self.i += lit.len();
        Ok(())
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, JsonParseErr> {
        self.parse_lit_ok(lit)?;
        Ok(val)
    }

    fn parse(&mut self) -> Result<JsonVal, JsonParseErr> {
        let mut stack: Vec<BuildFrame> = Vec::new();
        let root: JsonVal;
        loop {
            self.ws();
            if self.i >= self.s.len() {
                return Err(JsonParseErr::Syntax);
            }
            let b = self.s[self.i];
            let completed = match b {
                b'{' => {
                    self.count_val()?;
                    if stack.len() >= self.max_depth {
                        return Err(JsonParseErr::TooDeep);
                    }
                    self.i += 1;
                    self.ws();
                    if self.i < self.s.len() && self.s[self.i] == b'}' {
                        self.i += 1;
                        JsonVal::Obj(Vec::new())
                    } else {
                        let key = self.parse_str()?;
                        self.ws();
                        if self.i >= self.s.len() || self.s[self.i] != b':' {
                            return Err(JsonParseErr::Syntax);
                        }
                        self.i += 1;
                        stack.push(BuildFrame::Obj(Vec::new(), Some(key)));
                        continue;
                    }
                }
                b'[' => {
                    self.count_val()?;
                    if stack.len() >= self.max_depth {
                        return Err(JsonParseErr::TooDeep);
                    }
                    self.i += 1;
                    self.ws();
                    if self.i < self.s.len() && self.s[self.i] == b']' {
                        self.i += 1;
                        JsonVal::Arr(Vec::new())
                    } else {
                        stack.push(BuildFrame::Arr(Vec::new()));
                        continue;
                    }
                }
                b'"' => {
                    self.count_val()?;
                    JsonVal::Str(self.parse_str()?)
                }
                b't' => {
                    self.count_val()?;
                    self.parse_lit(b"true", JsonVal::Bool(true))?
                }
                b'f' => {
                    self.count_val()?;
                    self.parse_lit(b"false", JsonVal::Bool(false))?
                }
                b'n' => {
                    self.count_val()?;
                    self.parse_lit(b"null", JsonVal::Null)?
                }
                b'-' | b'0'..=b'9' => {
                    self.count_val()?;
                    JsonVal::Num(self.parse_num()?)
                }
                _ => return Err(JsonParseErr::Syntax),
            };

            let mut val = completed;
            loop {
                match stack.pop() {
                    None => {
                        root = val;
                        self.ws();
                        if self.i != self.s.len() {
                            return Err(JsonParseErr::Syntax);
                        }
                        return Ok(root);
                    }
                    Some(BuildFrame::Arr(mut arr)) => {
                        arr.push(val);
                        self.ws();
                        if self.i >= self.s.len() {
                            return Err(JsonParseErr::Syntax);
                        }
                        if self.s[self.i] == b',' {
                            self.i += 1;
                            stack.push(BuildFrame::Arr(arr));
                            break;
                        } else if self.s[self.i] == b']' {
                            self.i += 1;
                            val = JsonVal::Arr(arr);
                        } else {
                            return Err(JsonParseErr::Syntax);
                        }
                    }
                    Some(BuildFrame::Obj(mut obj, key_opt)) => {
                        let key = key_opt.ok_or(JsonParseErr::Syntax)?;
                        if let Some((_, slot)) = obj.iter_mut().find(|(k, _)| *k == key) {
                            *slot = val;
                        } else {
                            obj.push((key, val));
                        }
                        self.ws();
                        if self.i >= self.s.len() {
                            return Err(JsonParseErr::Syntax);
                        }
                        if self.s[self.i] == b',' {
                            self.i += 1;
                            self.ws();
                            let next_key = self.parse_str()?;
                            self.ws();
                            if self.i >= self.s.len() || self.s[self.i] != b':' {
                                return Err(JsonParseErr::Syntax);
                            }
                            self.i += 1;
                            stack.push(BuildFrame::Obj(obj, Some(next_key)));
                            break;
                        } else if self.s[self.i] == b'}' {
                            self.i += 1;
                            val = JsonVal::Obj(obj);
                        } else {
                            return Err(JsonParseErr::Syntax);
                        }
                    }
                }
            }
        }
    }

    fn parse_validate(&mut self) -> Result<(), JsonParseErr> {
        #[derive(Clone, Copy)]
        enum VFrame {
            Arr,
            Obj,
        }
        let mut stack: Vec<VFrame> = Vec::new();
        loop {
            self.ws();
            if self.i >= self.s.len() {
                return Err(JsonParseErr::Syntax);
            }
            match self.s[self.i] {
                b'{' => {
                    if stack.len() >= self.max_depth {
                        return Err(JsonParseErr::TooDeep);
                    }
                    self.i += 1;
                    self.ws();
                    if self.i < self.s.len() && self.s[self.i] == b'}' {
                        self.i += 1;
                    } else {
                        self.skip_str()?;
                        self.ws();
                        if self.i >= self.s.len() || self.s[self.i] != b':' {
                            return Err(JsonParseErr::Syntax);
                        }
                        self.i += 1;
                        stack.push(VFrame::Obj);
                        continue;
                    }
                }
                b'[' => {
                    if stack.len() >= self.max_depth {
                        return Err(JsonParseErr::TooDeep);
                    }
                    self.i += 1;
                    self.ws();
                    if self.i < self.s.len() && self.s[self.i] == b']' {
                        self.i += 1;
                    } else {
                        stack.push(VFrame::Arr);
                        continue;
                    }
                }
                b'"' => self.skip_str()?,
                b't' => self.parse_lit_ok(b"true")?,
                b'f' => self.parse_lit_ok(b"false")?,
                b'n' => self.parse_lit_ok(b"null")?,
                b'-' | b'0'..=b'9' => {
                    self.parse_num()?;
                }
                _ => return Err(JsonParseErr::Syntax),
            }

            loop {
                match stack.pop() {
                    None => {
                        self.ws();
                        return if self.i == self.s.len() {
                            Ok(())
                        } else {
                            Err(JsonParseErr::Syntax)
                        };
                    }
                    Some(VFrame::Arr) => {
                        self.ws();
                        if self.i >= self.s.len() {
                            return Err(JsonParseErr::Syntax);
                        }
                        if self.s[self.i] == b',' {
                            self.i += 1;
                            stack.push(VFrame::Arr);
                            break;
                        } else if self.s[self.i] == b']' {
                            self.i += 1;
                        } else {
                            return Err(JsonParseErr::Syntax);
                        }
                    }
                    Some(VFrame::Obj) => {
                        self.ws();
                        if self.i >= self.s.len() {
                            return Err(JsonParseErr::Syntax);
                        }
                        if self.s[self.i] == b',' {
                            self.i += 1;
                            self.ws();
                            self.skip_str()?;
                            self.ws();
                            if self.i >= self.s.len() || self.s[self.i] != b':' {
                                return Err(JsonParseErr::Syntax);
                            }
                            self.i += 1;
                            stack.push(VFrame::Obj);
                            break;
                        } else if self.s[self.i] == b'}' {
                            self.i += 1;
                        } else {
                            return Err(JsonParseErr::Syntax);
                        }
                    }
                }
            }
        }
    }
}

pub fn parse_json_bounded(raw: &[u8], max_ctx: i64) -> Result<JsonVal, JsonParseErr> {
    let budget = json_value_budget(max_ctx);
    let mut p = Parser::new(raw, budget, JSON_MAX_DEPTH)?;
    p.parse()
}

pub fn parse_request_object(raw: &[u8], max_ctx: i64) -> Result<JsonVal, ApiError> {
    match parse_json_bounded(raw, max_ctx) {
        Ok(v) if matches!(v, JsonVal::Obj(_)) => Ok(v),
        Ok(_) | Err(JsonParseErr::Syntax) => Err(ApiError::bad("", "request body is not a JSON object")),
        Err(JsonParseErr::TooDeep) => Err(ApiError::bad(
            "",
            &format!("the request body nests more than {JSON_MAX_DEPTH} levels deep"),
        )),
        Err(JsonParseErr::OverBudget) => Err(ApiError::bad(
            "",
            &format!(
                "the request body holds more than {} JSON values, which no request this server can serve needs",
                json_value_budget(max_ctx)
            ),
        )),
    }
}

pub fn json_text_too_deep(s: &[u8], max_depth: i32) -> bool {
    if json_text_depth(s) <= max_depth {
        return false;
    }
    let Ok(mut p) = Parser::new(s, -1, usize::MAX) else {
        return false;
    };
    p.parse_validate().is_ok()
}

/* ================================================================== key vetting */

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    Chat = 0,
    Completion = 1,
    Embedding = 2,
    Rerank = 3,
    Classify = 4,
}

impl Endpoint {
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Endpoint::Chat,
            1 => Endpoint::Completion,
            2 => Endpoint::Embedding,
            3 => Endpoint::Rerank,
            4 => Endpoint::Classify,
            _ => Endpoint::Chat,
        }
    }
}

pub const ACCEPTED_COMMON: &[&str] = &[
    "model",
    "stream",
    "stream_options",
    "usage",
    "n",
    "seed",
    "stop",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "max_new_tokens",
    "n_predict",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "typ_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "repeat_penalty",
    "repeat_last_n",
    "xtc_probability",
    "xtc_threshold",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "dry_sequence_breakers",
    "samplers",
    "grammar",
    "json_schema",
    "priority",
    "logprobs",
    "ignore_eos",
    "timings_per_token",
    "return_progress",
    "session_id",
    "n_probs",
    "control_vector",
    "ngram_ban_n",
    "ngram_window",
    "ngram_whitelist",
    "no_repeat_ngram_whitelist",
    "no_repeat_ngram_size",
    "no_repeat_ngram_window_size",
];

pub const ACCEPTED_CHAT: &[&str] = &[
    "messages",
    "tools",
    "tool_choice",
    "response_format",
    "top_logprobs",
    "parallel_tool_calls",
    "add_generation_prompt",
    "max_completion_tokens",
    "chat_template_kwargs",
    "reasoning_effort",
    "reasoning",
    "thinking",
    "enable_thinking",
    "preserve_thinking",
    "thinking_token_budget",
    "thinking_budget",
    "thinking_budget_tokens",
    "reasoning_budget_tokens",
    "reasoning_format",
    "continue_final_message",
    "functions",
    "function_call",
    "images_config",
];

pub const ACCEPTED_COMPLETION: &[&str] = &["prompt", "echo", "preserved_tokens"];

pub const ACCEPTED_EMBEDDING: &[&str] = &[
    "model",
    "input",
    "messages",
    "encoding_format",
    "dimensions",
    "image_tokens",
    "prompt_name",
];

pub const INERT_KEYS: &[&str] = &[
    "user",
    "metadata",
    "store",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "prediction",
    "cache_prompt",
    "id_slot",
    "n_cache_reuse",
    "backend_sampling",
    "reasoning_control",
    "t_max_prompt_ms",
    "n_keep",
    "n_discard",
    "sse_ping_interval",
    "verbose",
    "response_fields",
    "mirostat_tau",
    "mirostat_eta",
    "dynatemp_exponent",
];

pub const INERT_PREFIXES: &[&str] = &["speculative."];

struct Guarded {
    key: &'static str,
    neutral: fn(&JsonVal) -> bool,
    off: &'static str,
    why: &'static str,
}

fn is_zero(v: &JsonVal) -> bool {
    v.is_null() || v.as_f64() == Some(0.0)
}
fn non_positive(v: &JsonVal) -> bool {
    v.is_null() || v.as_f64().is_some_and(|x| x <= 0.0)
}
fn falsy(v: &JsonVal) -> bool {
    v.is_null() || v.as_bool() == Some(false)
}
fn truthy(v: &JsonVal) -> bool {
    v.is_null() || v.as_bool() == Some(true)
}
fn empty_value(v: &JsonVal) -> bool {
    v.empty_value()
}
fn at_most_one(v: &JsonVal) -> bool {
    v.is_null() || v.as_f64().is_some_and(|x| x <= 1.0)
}
fn text_only(v: &JsonVal) -> bool {
    if v.is_null() {
        return true;
    }
    let Some(arr) = v.as_arr() else {
        return false;
    };
    arr.iter().all(|m| m.as_str() == Some("text"))
}

const GUARDED: &[Guarded] = &[
    Guarded {
        key: "logit_bias",
        neutral: empty_value,
        off: "an empty object",
        why: "the device sampler has no per-token bias stage",
    },
    Guarded {
        key: "mirostat",
        neutral: is_zero,
        off: "0",
        why: "mirostat is not one of the device samplers",
    },
    Guarded {
        key: "top_n_sigma",
        neutral: non_positive,
        off: "-1",
        why: "top-n-sigma is not one of the device samplers",
    },
    Guarded {
        key: "dynatemp_range",
        neutral: non_positive,
        off: "0",
        why: "dynamic temperature is not one of the device samplers",
    },
    Guarded {
        key: "min_keep",
        neutral: is_zero,
        off: "0",
        why: "the cut stages keep no minimum candidate count",
    },
    Guarded {
        key: "post_sampling_probs",
        neutral: falsy,
        off: "false",
        why: "logprobs are the raw distribution's; the distribution after the sampler's stages is not returned",
    },
    Guarded {
        key: "best_of",
        neutral: at_most_one,
        off: "1",
        why: "sampling several candidates and returning the best is not implemented",
    },
    Guarded {
        key: "suffix",
        neutral: empty_value,
        off: "an empty string",
        why: "infilling through /v1/completions is not implemented",
    },
    Guarded {
        key: "lora",
        neutral: empty_value,
        off: "an empty list",
        why: "a per-request adapter list is not served; a runtime LoRA adapter is chosen by `model` (--lora)",
    },
    Guarded {
        key: "modalities",
        neutral: text_only,
        off: "[\"text\"]",
        why: "output modalities other than text are not implemented",
    },
    Guarded {
        key: "audio",
        neutral: empty_value,
        off: "null",
        why: "audio output is not implemented",
    },
    Guarded {
        key: "n_indent",
        neutral: is_zero,
        off: "0",
        why: "indentation-limited infill is not implemented",
    },
    Guarded {
        key: "t_max_predict_ms",
        neutral: non_positive,
        off: "0",
        why: "a generation time limit is not implemented",
    },
    Guarded {
        key: "grammar_lazy",
        neutral: falsy,
        off: "false",
        why: "a caller's grammar applies from the first token; the lazy form is the chat format's own",
    },
    Guarded {
        key: "grammar_triggers",
        neutral: empty_value,
        off: "an empty list",
        why: "a caller's grammar applies from the first token; the lazy form is the chat format's own",
    },
    Guarded {
        key: "preserved_tokens",
        neutral: empty_value,
        off: "an empty list",
        why: "the chat format names the control tokens a reply keeps",
    },
    Guarded {
        key: "include_reasoning",
        neutral: truthy,
        off: "true",
        why: "suppressing the reasoning in a reply is not served; it is returned beside the content (`reasoning_format` names the spellings served)",
    },
    Guarded {
        key: "separate_reasoning",
        neutral: truthy,
        off: "true",
        why: "merging the reasoning into the content is `reasoning_format: \"none\"` here",
    },
];

pub fn vet_keys(body: &JsonVal, ep: Endpoint, native: bool) -> Result<String, (i32, ApiError)> {
    let Some(obj) = body.as_obj() else {
        return Ok(String::new());
    };
    let mut ignored = String::new();
    for (k, v) in obj {
        if INERT_KEYS.contains(&k.as_str()) {
            continue;
        }
        if INERT_PREFIXES.iter().any(|p| k.starts_with(p)) {
            continue;
        }
        if ep == Endpoint::Embedding {
            if ACCEPTED_EMBEDDING.contains(&k.as_str()) {
                continue;
            }
        } else {
            if ACCEPTED_COMMON.contains(&k.as_str()) {
                continue;
            }
            if ep == Endpoint::Chat && ACCEPTED_CHAT.contains(&k.as_str()) {
                continue;
            }
            if ep == Endpoint::Completion && ACCEPTED_COMPLETION.contains(&k.as_str()) {
                continue;
            }
        }
        if ep != Endpoint::Embedding
            && (k == "return_tokens" || (!native && k == "return_token_ids"))
        {
            continue;
        }
        let mut is_guarded = false;
        for g in GUARDED {
            if k == g.key {
                is_guarded = true;
                if !(g.neutral)(v) {
                    return Err((
                        RAD_E_UNSUPPORTED,
                        ApiError::unsupported(
                            k,
                            &format!("{}; it is accepted only at {}, where it does nothing", g.why, g.off),
                        ),
                    ));
                }
            }
        }
        if !is_guarded {
            if !ignored.is_empty() {
                ignored.push_str(", ");
            }
            ignored.push_str(k);
        }
    }
    Ok(ignored)
}

/* ================================================================== typed extractors */

fn opt_num(b: &JsonVal, k: &str, out: &mut f64) -> Result<(), ApiError> {
    let Some(v) = b.get(k) else {
        return Ok(());
    };
    if v.is_null() {
        return Ok(());
    }
    let Some(x) = v.as_f64() else {
        return Err(ApiError::bad(k, "expected a number"));
    };
    *out = x;
    Ok(())
}

fn opt_int(b: &JsonVal, k: &str, out: &mut i64) -> Result<(), ApiError> {
    let Some(v) = b.get(k) else {
        return Ok(());
    };
    if v.is_null() {
        return Ok(());
    }
    match v.as_i32_exact() {
        Ok(x) => {
            *out = x;
            Ok(())
        }
        Err(why) => Err(ApiError::bad(k, &why)),
    }
}

fn opt_bool(b: &JsonVal, k: &str, out: &mut bool) -> Result<(), ApiError> {
    let Some(v) = b.get(k) else {
        return Ok(());
    };
    if v.is_null() {
        return Ok(());
    }
    let Some(x) = v.as_bool() else {
        return Err(ApiError::bad(k, "expected a boolean"));
    };
    *out = x;
    Ok(())
}

fn opt_str(b: &JsonVal, k: &str, out: &mut String, param: Option<&str>) -> Result<(), ApiError> {
    let Some(v) = b.get(k) else {
        return Ok(());
    };
    if v.is_null() {
        return Ok(());
    }
    let Some(s) = v.as_str() else {
        return Err(ApiError::bad(param.unwrap_or(k), "expected a string"));
    };
    *out = s.to_string();
    Ok(())
}

fn get_any_f64(b: &JsonVal, keys: &[&str], out: &mut f64) -> Result<bool, ApiError> {
    let mut named: Option<&str> = None;
    let mut val = *out;
    for &k in keys {
        let Some(v) = b.get(k) else {
            continue;
        };
        if v.is_null() {
            continue;
        }
        let mut x = 0.0;
        opt_num(b, k, &mut x)?;
        if let Some(prev) = named {
            if x != val {
                return Err(ApiError::bad(
                    k,
                    &format!("disagrees with {prev}, which is the same field"),
                ));
            }
        }
        val = x;
        named = Some(k);
    }
    *out = val;
    Ok(named.is_some())
}

fn get_any_i64(b: &JsonVal, keys: &[&str], out: &mut i64) -> Result<bool, ApiError> {
    let mut named: Option<&str> = None;
    let mut val = *out;
    for &k in keys {
        let Some(v) = b.get(k) else {
            continue;
        };
        if v.is_null() {
            continue;
        }
        let mut x = 0i64;
        opt_int(b, k, &mut x)?;
        if let Some(prev) = named {
            if x != val {
                return Err(ApiError::bad(
                    k,
                    &format!("disagrees with {prev}, which is the same field"),
                ));
            }
        }
        val = x;
        named = Some(k);
    }
    *out = val;
    Ok(named.is_some())
}

/* ================================================================== sampling validation & order */

struct SamplerRange {
    field: &'static str,
    lo: f64,
    hi: f64,
    lo_open: bool,
    why: Option<&'static str>,
}

const SAMPLER_RANGES: &[SamplerRange] = &[
    SamplerRange { field: "temperature", lo: 0.0, hi: 2.0, lo_open: false, why: None },
    SamplerRange { field: "top_p", lo: 0.0, hi: 1.0, lo_open: true, why: Some("must be in (0, 1]") },
    SamplerRange {
        field: "top_k",
        lo: 0.0,
        hi: f64::INFINITY,
        lo_open: false,
        why: Some("must be >= 0 (0 samples from the 1024 most likely tokens, the sampler's candidate width)"),
    },
    SamplerRange { field: "min_p", lo: 0.0, hi: 1.0, lo_open: false, why: None },
    SamplerRange { field: "typical_p", lo: 0.0, hi: 1.0, lo_open: true, why: Some("must be in (0, 1]") },
    SamplerRange { field: "presence_penalty", lo: -2.0, hi: 2.0, lo_open: false, why: None },
    SamplerRange { field: "frequency_penalty", lo: -2.0, hi: 2.0, lo_open: false, why: None },
    SamplerRange { field: "repetition_penalty", lo: 0.0, hi: f64::INFINITY, lo_open: true, why: Some("must be > 0") },
    SamplerRange { field: "repeat_last_n", lo: -1.0, hi: f64::INFINITY, lo_open: false, why: Some("must be >= -1") },
    SamplerRange { field: "xtc_probability", lo: 0.0, hi: 1.0, lo_open: false, why: None },
    SamplerRange { field: "xtc_threshold", lo: 0.0, hi: 1.0, lo_open: false, why: None },
    SamplerRange { field: "dry_base", lo: 1.0, hi: f64::INFINITY, lo_open: false, why: Some("must be >= 1") },
    SamplerRange { field: "dry_allowed_length", lo: 1.0, hi: f64::INFINITY, lo_open: false, why: Some("must be >= 1") },
    SamplerRange { field: "dry_penalty_last_n", lo: -1.0, hi: f64::INFINITY, lo_open: false, why: Some("must be >= -1") },
];

pub fn sampler_value_ok(field: &str, v: f64) -> Result<(), String> {
    for r in SAMPLER_RANGES {
        if r.field != field {
            continue;
        }
        let ok = if r.lo_open { v > r.lo } else { v >= r.lo } && v <= r.hi;
        if ok {
            return Ok(());
        }
        return Err(match r.why {
            Some(w) => w.to_string(),
            None => format!("must be in [{}, {}], got {}", fmt_g(r.lo), fmt_g(r.hi), fmt_g(v)),
        });
    }
    Ok(())
}

/// Formats `f64` like C `snprintf("%g")` for bounded sampler range errors.
fn fmt_g(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_negative() { "-inf" } else { "inf" }.to_string();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let abs = v.abs();
    if abs >= 1e-4 && abs < 1e6 {
        let s = format!("{v:.6}");
        if let Some(dot) = s.find('.') {
            let trimmed = s.trim_end_matches('0').trim_end_matches('.');
            let _ = dot;
            trimmed.to_string()
        } else {
            s
        }
    } else {
        format!("{v:e}")
    }
}

#[derive(Debug, Clone)]
pub struct SamplingState {
    pub temp: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub rep_penalty: f32,
    pub freq_penalty: f32,
    pub pres_penalty: f32,
    pub penalty_last_n: i32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: i32,
    pub dry_penalty_last_n: i32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub temp_last: bool,
    pub n_probs: i32,
    pub seed: u64,
    pub grammar: String,
    pub dry_seq_breakers: Vec<String>,
    pub thinking_budget: i32,
    pub ignore_eos: bool,
    pub ngram_ban_n: i32,
    pub ngram_window: i32,
    pub ngram_whitelist: Vec<i32>,
}

impl Default for SamplingState {
    fn default() -> Self {
        Self {
            temp: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            typical_p: 1.0,
            rep_penalty: 1.0,
            freq_penalty: 0.0,
            pres_penalty: 0.0,
            penalty_last_n: 64,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: -1,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            temp_last: false,
            n_probs: -1,
            seed: 0,
            grammar: String::new(),
            dry_seq_breakers: Vec::new(),
            thinking_budget: -1,
            ignore_eos: false,
            ngram_ban_n: 0,
            ngram_window: 0,
            ngram_whitelist: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Limits {
    pub model_id: String,
    pub version: String,
    pub max_ctx: i64,
    pub default_max_tokens: i64,
    pub max_tokens_cap: i64,
    pub max_n: i32,
    pub max_stops: i64,
    pub max_stop_bytes: i64,
    pub allow_image: bool,
    pub allow_video: bool,
    pub allow_audio: bool,
    pub supports_logprobs: bool,
    pub control_vector_names: bool,
    pub default_reasoning_effort: String,
    pub reasoning_efforts: Vec<String>,
    pub template_off_efforts: Vec<String>,
    pub reasoning_effort_map: BTreeMap<String, String>,
    pub probe: bool,
    pub default_thinking_budget: i64,
    pub default_sampling: SamplingState,
    pub default_dry_breakers_set: bool,
    pub default_template_kwargs: BTreeMap<String, String>,
    pub reasoning_format: String,
}

#[derive(Debug, Clone)]
pub struct ParsedRequestBase {
    pub id: String,
    pub created: i64,
    pub model: String,
    pub system_fingerprint: String,
    pub stream: bool,
    pub include_usage: bool,
    pub timings_per_token: bool,
    pub return_progress: bool,
    pub session_label: String,
    pub n: i32,
    pub sp: SamplingState,
    pub control_vector: i32,
    pub control_vector_name: String,
    pub control_vector_name2: String,
    pub max_tokens: i32,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    pub priority: i32,
    pub return_tokens: bool,
    pub image_mode: i32,
    pub image_base_size: i32,
    pub image_size: i32,
    pub want_logprobs: bool,
    pub n_logprobs: i32,
    pub schema_json: String,
    pub debug_msgs: Vec<String>,
}

impl Default for ParsedRequestBase {
    fn default() -> Self {
        Self {
            id: String::new(),
            created: 0,
            model: String::new(),
            system_fingerprint: String::new(),
            stream: false,
            include_usage: false,
            timings_per_token: false,
            return_progress: false,
            session_label: String::new(),
            n: 1,
            sp: SamplingState::default(),
            control_vector: -1,
            control_vector_name: String::new(),
            control_vector_name2: String::new(),
            max_tokens: 0,
            stop: Vec::new(),
            ignore_eos: false,
            priority: 0,
            return_tokens: false,
            image_mode: 0,
            image_base_size: 0,
            image_size: 0,
            want_logprobs: false,
            n_logprobs: 0,
            schema_json: String::new(),
            debug_msgs: Vec::new(),
        }
    }
}

fn apply_sampler_order(b: &JsonVal, sp: &mut SamplingState) -> Result<(), (i32, ApiError)> {
    let Some(it) = b.get("samplers") else {
        return Ok(());
    };
    if it.is_null() {
        return Ok(());
    }
    const PEN: usize = 0;
    const DRY: usize = 1;
    const TOPK: usize = 2;
    const TOPP: usize = 3;
    const MINP: usize = 4;
    const TYP: usize = 5;
    const XTC: usize = 6;
    const TEMP: usize = 7;
    const SIGMA: usize = 8;
    const N_STAGE: usize = 9;
    const NAMES: [&str; N_STAGE] = [
        "penalties",
        "dry",
        "top_k",
        "top_p",
        "min_p",
        "typ_p",
        "xtc",
        "temperature",
        "top_n_sigma",
    ];

    let by_name = |s: &str| -> Option<usize> {
        let n = s.replace('-', "_");
        match n.as_str() {
            "penalties" => Some(PEN),
            "dry" => Some(DRY),
            "top_k" => Some(TOPK),
            "top_p" | "nucleus" => Some(TOPP),
            "min_p" => Some(MINP),
            "typ_p" | "typ" | "typical_p" | "typical" => Some(TYP),
            "xtc" => Some(XTC),
            "temperature" | "temp" => Some(TEMP),
            "top_n_sigma" => Some(SIGMA),
            _ => None,
        }
    };
    let by_char = |c: char| -> Option<usize> {
        match c {
            'e' => Some(PEN),
            'd' => Some(DRY),
            'k' => Some(TOPK),
            'p' => Some(TOPP),
            'm' => Some(MINP),
            'y' => Some(TYP),
            'x' => Some(XTC),
            't' => Some(TEMP),
            's' => Some(SIGMA),
            _ => None,
        }
    };
    let unknown = |what: &str| {
        (
            RAD_E_UNSUPPORTED,
            ApiError::unsupported(
                "samplers",
                &format!("{what} names no sampler this server runs (infill and adaptive_p are not served)"),
            ),
        )
    };

    let mut list = Vec::new();
    if let Some(s) = it.as_str() {
        for c in s.chars() {
            let st = by_char(c).ok_or_else(|| unknown(&format!("'{c}'")))?;
            list.push(st);
        }
    } else if let Some(arr) = it.as_arr() {
        for el in arr {
            let Some(name) = el.as_str() else {
                return Err((RAD_E_INVAL, ApiError::bad("samplers", "expected sampler names")));
            };
            let st = by_name(name).ok_or_else(|| unknown(&format!("\"{name}\"")))?;
            list.push(st);
        }
    } else {
        return Err((
            RAD_E_INVAL,
            ApiError::bad("samplers", "expected an array of sampler names or a string of letters"),
        ));
    }

    let listed = |st: usize| list.contains(&st);
    if !listed(PEN) {
        sp.rep_penalty = 1.0;
        sp.freq_penalty = 0.0;
        sp.pres_penalty = 0.0;
    }
    if !listed(DRY) {
        sp.dry_multiplier = 0.0;
    }
    if !listed(TOPK) {
        sp.top_k = 0;
    }
    if !listed(TOPP) {
        sp.top_p = 1.0;
    }
    if !listed(MINP) {
        sp.min_p = 0.0;
    }
    if !listed(TYP) {
        sp.typical_p = 1.0;
    }
    if !listed(XTC) {
        sp.xtc_probability = 0.0;
    }
    if !listed(TEMP) && sp.temp > 0.0 {
        sp.temp = 1.0;
    }

    let mut on = [false; N_STAGE];
    on[PEN] = sp.rep_penalty != 1.0 || sp.freq_penalty != 0.0 || sp.pres_penalty != 0.0;
    on[DRY] = sp.dry_multiplier > 0.0;
    on[TOPK] = sp.top_k > 0;
    on[TOPP] = sp.top_p < 1.0;
    on[MINP] = sp.min_p > 0.0;
    on[TYP] = sp.typical_p < 1.0;
    on[XTC] = sp.xtc_probability > 0.0;
    on[TEMP] = sp.temp > 0.0 && sp.temp != 1.0;
    if sp.temp <= 0.0 {
        return Ok(());
    }

    let mut seq = Vec::new();
    for &st in &list {
        if on[st] && !seq.contains(&st) {
            seq.push(st);
        }
    }
    let pos = |st: usize| seq.iter().position(|&x| x == st).unwrap_or(0) as isize;
    let refuse = |a: usize, bst: usize| {
        (
            RAD_E_UNSUPPORTED,
            ApiError::unsupported(
                "samplers",
                &format!(
                    "\"{}\" after \"{}\" is an order this server's sampler chain cannot run (penalties, dry, top_k, top_p, min_p, typ_p, xtc, with temperature first or last)",
                    NAMES[a], NAMES[bst]
                ),
            ),
        )
    };
    let mut last: isize = -1;
    let mut last_st: usize = 0;
    for st in [PEN, DRY, TOPK, TOPP, MINP, TYP, XTC] {
        if !on[st] {
            continue;
        }
        let p = pos(st);
        if p < last {
            return Err(refuse(last_st, st));
        }
        last = p;
        last_st = st;
    }
    if !on[TEMP] {
        return Ok(());
    }
    let pt = pos(TEMP);
    for st in [PEN, DRY] {
        if on[st] && pos(st) > pt {
            return Err(refuse(st, TEMP));
        }
    }
    let mut before = false;
    let mut after = false;
    let mut first_cut = None;
    for st in [TOPP, MINP, TYP, XTC] {
        if !on[st] {
            continue;
        }
        if first_cut.is_none() {
            first_cut = Some(st);
        }
        if pos(st) > pt {
            before = true;
        } else {
            after = true;
        }
    }
    if before && after {
        return Err(refuse(TEMP, first_cut.unwrap()));
    }
    sp.temp_last = after;
    Ok(())
}

pub fn parse_sampling(b: &JsonVal, lim: &Limits, r: &mut ParsedRequestBase) -> Result<(), (i32, ApiError)> {
    r.sp = lim.default_sampling.clone();
    let check_ok = |k: &str, v: f64| -> Result<(), ApiError> {
        sampler_value_ok(k, v).map_err(|why| ApiError::bad(k, &why))
    };
    let sf = |k: &str, dst: &mut f32, check: bool| -> Result<(), (i32, ApiError)> {
        let mut v = *dst as f64;
        opt_num(b, k, &mut v).map_err(|e| (RAD_E_INVAL, e))?;
        if check {
            check_ok(k, v).map_err(|e| (RAD_E_INVAL, e))?;
        }
        *dst = v as f32;
        Ok(())
    };
    let si = |k: &str, dst: &mut i32| -> Result<(), (i32, ApiError)> {
        let mut v = *dst as i64;
        opt_int(b, k, &mut v).map_err(|e| (RAD_E_INVAL, e))?;
        check_ok(k, v as f64).map_err(|e| (RAD_E_INVAL, e))?;
        *dst = v as i32;
        Ok(())
    };
    let sf_any = |canonical: &str, ks: &[&str], dst: &mut f32| -> Result<(), (i32, ApiError)> {
        let mut v = *dst as f64;
        get_any_f64(b, ks, &mut v).map_err(|e| (RAD_E_INVAL, e))?;
        check_ok(canonical, v).map_err(|e| (RAD_E_INVAL, e))?;
        *dst = v as f32;
        Ok(())
    };

    sf("temperature", &mut r.sp.temp, true)?;
    sf("top_p", &mut r.sp.top_p, true)?;
    si("top_k", &mut r.sp.top_k)?;
    sf("min_p", &mut r.sp.min_p, true)?;
    sf_any("typical_p", &["typical_p", "typ_p"], &mut r.sp.typical_p)?;
    sf("presence_penalty", &mut r.sp.pres_penalty, true)?;
    sf("frequency_penalty", &mut r.sp.freq_penalty, true)?;
    sf_any("repetition_penalty", &["repetition_penalty", "repeat_penalty"], &mut r.sp.rep_penalty)?;
    si("repeat_last_n", &mut r.sp.penalty_last_n)?;
    sf("xtc_probability", &mut r.sp.xtc_probability, true)?;
    sf("xtc_threshold", &mut r.sp.xtc_threshold, true)?;
    sf("dry_multiplier", &mut r.sp.dry_multiplier, false)?;
    sf("dry_base", &mut r.sp.dry_base, true)?;
    si("dry_allowed_length", &mut r.sp.dry_allowed_length)?;
    si("dry_penalty_last_n", &mut r.sp.dry_penalty_last_n)?;

    match b.get("dry_sequence_breakers") {
        None | Some(JsonVal::Null) => {
            r.sp.dry_seq_breakers = dry_breakers(&r.sp.dry_seq_breakers, lim.default_dry_breakers_set);
        }
        Some(JsonVal::Arr(arr)) => {
            r.sp.dry_seq_breakers.clear();
            for s in arr {
                let Some(text) = s.as_str() else {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad("dry_sequence_breakers", "expected an array of strings"),
                    ));
                };
                r.sp.dry_seq_breakers.push(text.to_string());
            }
        }
        Some(_) => {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("dry_sequence_breakers", "expected an array of strings"),
            ));
        }
    }

    match b.get("seed") {
        None | Some(JsonVal::Null) => {
            r.sp.seed = random_u64();
        }
        Some(v) if !v.is_integer() => {
            return Err((RAD_E_INVAL, ApiError::bad("seed", "expected an integer")));
        }
        Some(JsonVal::Num(JsonNum::I64(-1))) => {
            r.sp.seed = random_u64();
        }
        Some(JsonVal::Num(JsonNum::I64(i))) => {
            r.sp.seed = *i as u64;
        }
        Some(JsonVal::Num(JsonNum::U64(u))) => {
            r.sp.seed = *u;
        }
        _ => unreachable!(),
    }

    let mut i64v = 1i64;
    opt_int(b, "n", &mut i64v).map_err(|e| (RAD_E_INVAL, e))?;
    if i64v < 1 || i64v > lim.max_n as i64 {
        return Err((
            RAD_E_INVAL,
            ApiError::bad("n", &format!("must be in [1, {}]", lim.max_n)),
        ));
    }
    r.n = i64v as i32;

    i64v = 0;
    opt_int(b, "priority", &mut i64v).map_err(|e| (RAD_E_INVAL, e))?;
    r.priority = i64v as i32;

    let mut mt = 0i64;
    let mt_named = get_any_i64(
        b,
        &[
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "max_new_tokens",
            "n_predict",
        ],
        &mut mt,
    )
    .map_err(|e| (RAD_E_INVAL, e))?;
    if mt_named && mt == 0 {
        return Err((
            RAD_E_INVAL,
            ApiError::bad("max_tokens", "must be >= 1, or -1 for no limit"),
        ));
    }
    r.max_tokens = if mt > 0 {
        mt as i32
    } else if mt < 0 {
        0
    } else {
        lim.default_max_tokens as i32
    };

    opt_bool(b, "ignore_eos", &mut r.ignore_eos).map_err(|e| (RAD_E_INVAL, e))?;

    if let Some(cv) = b.get("control_vector") {
        if !cv.is_null() {
            if lim.control_vector_names && cv.is_str() {
                let s = cv.as_str().unwrap();
                if s.is_empty() {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad("control_vector", "an empty name; send true, false or a name"),
                    ));
                }
                r.control_vector_name = s.to_string();
                r.control_vector = 1;
            } else if lim.control_vector_names && cv.as_arr().is_some() {
                let arr = cv.as_arr().unwrap();
                if arr.is_empty() || arr.len() > 2 {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad(
                            "control_vector",
                            &format!("expected 1 or 2 slot names, got {}", arr.len()),
                        ),
                    ));
                }
                for item in arr {
                    if item.as_str().is_none_or(|s| s.is_empty()) {
                        return Err((
                            RAD_E_INVAL,
                            ApiError::bad("control_vector", "each entry must be a non-empty slot name"),
                        ));
                    }
                }
                r.control_vector_name = arr[0].as_str().unwrap().to_string();
                if arr.len() == 2 {
                    r.control_vector_name2 = arr[1].as_str().unwrap().to_string();
                }
                r.control_vector = 1;
            } else {
                let mut on = false;
                opt_bool(b, "control_vector", &mut on).map_err(|e| (RAD_E_INVAL, e))?;
                r.control_vector = if on { 1 } else { 0 };
            }
        }
    }

    let max_stops = lim.max_stops as usize;
    let max_stop_bytes = lim.max_stop_bytes as usize;
    if let Some(st) = b.get("stop") {
        if !st.is_null() {
            if let Some(s) = st.as_str() {
                r.stop.push(s.to_string());
            } else if let Some(arr) = st.as_arr() {
                if arr.len() > max_stops {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad(
                            "stop",
                            &format!("at most {max_stops} stop strings are accepted, got {}", arr.len()),
                        ),
                    ));
                }
                for item in arr {
                    let Some(s) = item.as_str() else {
                        return Err((
                            RAD_E_INVAL,
                            ApiError::bad("stop", "expected a string or an array of strings"),
                        ));
                    };
                    r.stop.push(s.to_string());
                }
            } else {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("stop", "expected a string or an array of strings"),
                ));
            }
            for s in &r.stop {
                if s.len() > max_stop_bytes {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad(
                            "stop",
                            &format!(
                                "a stop string may be at most {max_stop_bytes} bytes, got one of {}",
                                s.len()
                            ),
                        ),
                    ));
                }
            }
        }
    }

    opt_bool(b, "stream", &mut r.stream).map_err(|e| (RAD_E_INVAL, e))?;
    opt_bool(b, "timings_per_token", &mut r.timings_per_token).map_err(|e| (RAD_E_INVAL, e))?;
    opt_bool(b, "return_progress", &mut r.return_progress).map_err(|e| (RAD_E_INVAL, e))?;

    if let Some(sid) = b.get("session_id").and_then(|v| v.as_str()) {
        r.session_label = session_label_of(sid);
    }

    let mut ng_n = r.sp.ngram_ban_n as i64;
    get_any_i64(b, &["ngram_ban_n", "no_repeat_ngram_size"], &mut ng_n)
        .map_err(|e| (RAD_E_INVAL, e))?;
    if !(0..=256).contains(&ng_n) {
        return Err((RAD_E_INVAL, ApiError::bad("ngram_ban_n", "must be in [0, 256]")));
    }
    r.sp.ngram_ban_n = ng_n as i32;

    let mut ng_w = r.sp.ngram_window as i64;
    get_any_i64(b, &["ngram_window", "no_repeat_ngram_window_size"], &mut ng_w)
        .map_err(|e| (RAD_E_INVAL, e))?;
    if !(0..=131072).contains(&ng_w) {
        return Err((
            RAD_E_INVAL,
            ApiError::bad(
                "ngram_window",
                "must be 0 (search the whole sequence) or a count of at most 131072 history tokens",
            ),
        ));
    }
    r.sp.ngram_window = ng_w as i32;

    if let Some(nwl) = b.get("ngram_whitelist").or_else(|| b.get("no_repeat_ngram_whitelist")) {
        if !nwl.is_null() {
            let Some(arr) = nwl.as_arr() else {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("ngram_whitelist", "expected an array of integer token ids"),
                ));
            };
            let mut wl = Vec::with_capacity(arr.len().min(1024));
            for v in arr {
                let Some(id) = v.as_token_id() else {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad(
                            "ngram_whitelist",
                            &format!("expected token ids in [0, {}]", i32::MAX),
                        ),
                    ));
                };
                if wl.len() >= (1usize << 20) {
                    return Err((RAD_E_INVAL, ApiError::bad("ngram_whitelist", "at most 1048576 ids")));
                }
                wl.push(id);
            }
            r.sp.ngram_whitelist = wl;
        }
    }

    if let Some(ic) = b.get("images_config") {
        if !ic.is_null() {
            if let Some(m) = ic.as_str() {
                if m == "gundam" {
                    r.image_mode = 1;
                } else if m == "base" {
                    r.image_mode = 2;
                } else if !m.is_empty() {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad("images_config", &format!("expected \"gundam\" or \"base\", got \"{m}\"")),
                    ));
                }
            } else if ic.as_obj().is_some() {
                let mut bs = 0i64;
                let mut is = 0i64;
                opt_int(ic, "base_size", &mut bs).map_err(|e| (RAD_E_INVAL, e))?;
                opt_int(ic, "image_size", &mut is).map_err(|e| (RAD_E_INVAL, e))?;
                let mut crop = true;
                opt_bool(ic, "crop_mode", &mut crop).map_err(|e| (RAD_E_INVAL, e))?;
                if !(0..=65536).contains(&bs) || !(0..=65536).contains(&is) {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad("images_config", "base_size and image_size must be in [0, 65536]"),
                    ));
                }
                r.image_mode = if crop { 1 } else { 2 };
                r.image_base_size = bs as i32;
                r.image_size = is as i32;
            } else {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad(
                        "images_config",
                        "expected \"gundam\", \"base\", or an object with base_size, image_size and crop_mode",
                    ),
                ));
            }
        }
    }

    apply_sampler_order(b, &mut r.sp)?;

    if let Some(so) = b.get("stream_options") {
        if !so.is_null() {
            if so.as_obj().is_none() {
                return Err((RAD_E_INVAL, ApiError::bad("stream_options", "expected an object")));
            }
            let mut iu = false;
            opt_bool(so, "include_usage", &mut iu).map_err(|e| (RAD_E_INVAL, e))?;
            r.include_usage = iu;
            let mut cont = false;
            opt_bool(so, "continuous_usage_stats", &mut cont).map_err(|e| (RAD_E_INVAL, e))?;
            if cont {
                return Err((
                    RAD_E_UNSUPPORTED,
                    ApiError::unsupported(
                        "stream_options.continuous_usage_stats",
                        "usage is sent in the final chunk only; send `stream_options.include_usage`",
                    ),
                ));
            }
        }
    }

    if let Some(uo) = b.get("usage") {
        if !uo.is_null() {
            if uo.as_obj().is_none() {
                return Err((RAD_E_INVAL, ApiError::bad("usage", "expected an object")));
            }
            let mut iu = false;
            opt_bool(uo, "include", &mut iu).map_err(|e| (RAD_E_INVAL, e))?;
            if iu {
                r.include_usage = true;
            }
        }
    }

    Ok(())
}

fn read_return_tokens(b: &JsonVal, native: bool) -> Result<bool, ApiError> {
    let mut a = false;
    let mut v = false;
    opt_bool(b, "return_tokens", &mut a)?;
    if !native {
        opt_bool(b, "return_token_ids", &mut v)?;
    }
    Ok(a || v)
}

fn read_model(b: &JsonVal, lim: &Limits) -> Result<String, ApiError> {
    let mut m = String::new();
    opt_str(b, "model", &mut m, None)?;
    if m.is_empty() {
        m = lim.model_id.clone();
    }
    Ok(m)
}

fn parse_output_format(b: &JsonVal, r: &mut ParsedRequestBase) -> Result<(), (i32, ApiError)> {
    let mut gram = String::new();
    opt_str(b, "grammar", &mut gram, None).map_err(|e| (RAD_E_INVAL, e))?;

    let rf = b.get("response_format");
    let has_rf = rf.is_some_and(|v| !v.is_null());
    if !gram.is_empty() && has_rf {
        return Err((
            RAD_E_INVAL,
            ApiError::bad("response_format", "cannot be combined with an explicit `grammar`"),
        ));
    }

    if let Some(js) = b.get("json_schema") {
        if !js.is_null() {
            if !gram.is_empty() || has_rf {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("json_schema", "cannot be combined with `grammar` or `response_format`"),
                ));
            }
            if js.as_obj().is_none() {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("json_schema", "expected a JSON Schema object"),
                ));
            }
            r.schema_json = js.dump();
            return Ok(());
        }
    }
    if !gram.is_empty() {
        r.sp.grammar = gram;
        return Ok(());
    }
    if !has_rf {
        return Ok(());
    }

    let rf = rf.unwrap();
    if rf.as_obj().is_none() {
        return Err((RAD_E_INVAL, ApiError::bad("response_format", "expected an object")));
    }
    let mut typ = String::new();
    opt_str(rf, "type", &mut typ, None).map_err(|e| (RAD_E_INVAL, e))?;
    if typ.is_empty() || typ == "text" {
        return Ok(());
    }
    if typ == "json_object" {
        r.schema_json = "{\"type\":\"object\"}".to_string();
        return Ok(());
    }
    if typ == "json_schema" {
        let Some(w) = rf.get("json_schema").filter(|v| v.as_obj().is_some()) else {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("response_format.json_schema", "expected an object"),
            ));
        };
        let Some(s) = w.get("schema").filter(|v| v.as_obj().is_some()) else {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("response_format.json_schema.schema", "expected a JSON Schema object"),
            ));
        };
        r.schema_json = s.dump();
        return Ok(());
    }
    Err((
        RAD_E_INVAL,
        ApiError::bad(
            "response_format.type",
            &format!("must be one of \"text\", \"json_object\", \"json_schema\", got \"{typ}\""),
        ),
    ))
}

fn parse_logprobs(b: &JsonVal, lim: &Limits, ep: Endpoint, out: &mut ParsedRequestBase) -> Result<(), (i32, ApiError)> {
    let mut want = false;
    let mut top = 0i64;
    let mut field = "logprobs";
    if ep == Endpoint::Chat {
        opt_bool(b, "logprobs", &mut want).map_err(|e| (RAD_E_INVAL, e))?;
        opt_int(b, "top_logprobs", &mut top).map_err(|e| (RAD_E_INVAL, e))?;
        let named = b.get("top_logprobs").is_some_and(|v| !v.is_null());
        if !want && named {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("top_logprobs", "requires logprobs to be true"),
            ));
        }
        if named {
            field = "top_logprobs";
        }
    } else if let Some(lit) = b.get("logprobs") {
        if !lit.is_null() {
            if !lit.is_integer() {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("logprobs", "expected an integer (the number of alternatives)"),
                ));
            }
            top = lit.as_i64_raw().unwrap();
            want = top > 0;
        }
    }
    if let Some(np) = b.get("n_probs") {
        if !np.is_null() {
            if !np.is_integer() {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("n_probs", "expected an integer (the number of alternatives)"),
                ));
            }
            top = np.as_i64_raw().unwrap();
            want = top > 0;
            field = "n_probs";
        }
    }
    if !(0..=RAD_MAX_LOGPROBS).contains(&top) {
        return Err((
            RAD_E_INVAL,
            ApiError::bad(field, &format!("must be in [0, {RAD_MAX_LOGPROBS}]")),
        ));
    }
    if want && !lim.supports_logprobs {
        return Err((
            RAD_E_UNSUPPORTED,
            ApiError::unsupported(field, "the kernel libraries loaded have no sample_logprobs"),
        ));
    }
    out.want_logprobs = want;
    out.n_logprobs = top as i32;
    out.sp.n_probs = if want { top as i32 } else { -1 };
    Ok(())
}

/* ================================================================== thinking & template kwargs */

pub fn request_thinking(b: &JsonVal) -> (bool, bool) {
    let kw = b.get("chat_template_kwargs");
    let obj = kw.is_some_and(|v| v.as_obj().is_some());
    let top = b.get("enable_thinking");
    let re = b.get("reasoning_effort");
    let ro = b.get("reasoning");
    let ro_obj = ro.is_some_and(|v| v.as_obj().is_some());
    let th = b.get("thinking");
    let th_obj = th.is_some_and(|v| v.as_obj().is_some());

    let effort = (obj && kw.unwrap().contains("reasoning_effort"))
        || re.and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty())
        || (ro_obj
            && ro
                .unwrap()
                .get("effort")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty()));
    let thinking = effort
        || top.is_some_and(|v| !v.is_null())
        || (obj && kw.unwrap().contains("enable_thinking"))
        || (ro_obj && (ro.unwrap().contains("enabled") || ro.unwrap().contains("max_tokens")))
        || th_obj;
    (thinking, effort)
}

#[inline]
pub fn is_off_effort(word: &str) -> bool {
    word == "none" || word == "minimal" || word == "off"
}

pub fn apply_off_effort(
    template_off: &[String],
    word: &str,
    replace: bool,
    enable_thinking: &mut bool,
    template_kwargs: &mut BTreeMap<String, String>,
) {
    let eff = if word == "off" { "none" } else { word };
    if !template_off.iter().any(|w| w == eff) {
        *enable_thinking = false;
        return;
    }
    let dumped = JsonVal::Str(eff.to_string()).dump();
    if replace {
        template_kwargs.insert("reasoning_effort".to_string(), dumped);
    } else {
        template_kwargs
            .entry("reasoning_effort".to_string())
            .or_insert(dumped);
    }
}

pub fn off_efforts_note(template_off: &[String]) -> String {
    let none = template_off.iter().any(|w| w == "none");
    let minimal = template_off.iter().any(|w| w == "minimal");
    if none && minimal {
        return "'none' and 'minimal' are passed to it as levels of its own".to_string();
    }
    if !none && !minimal {
        return "'none' and 'minimal' turn thinking off".to_string();
    }
    let (in_w, out_w) = if none {
        ("none", "minimal")
    } else {
        ("minimal", "none")
    };
    format!("'{in_w}' is passed to it as a level of its own; '{out_w}' sets enable_thinking false, which this template does not read")
}

pub fn apply_template_defaults(
    b: &JsonVal,
    lim: &Limits,
    enable_thinking: &mut bool,
    template_kwargs: &mut BTreeMap<String, String>,
    reasoning_format: &mut String,
) {
    let (says_thinking, says_effort) = request_thinking(b);
    for (k, v) in &lim.default_template_kwargs {
        if k == "enable_thinking" {
            if says_thinking {
                continue;
            }
            *enable_thinking = v == "true";
        }
        if k == "reasoning_effort" && says_effort {
            continue;
        }
        template_kwargs.insert(k.clone(), v.clone());
    }
    *reasoning_format = lim.reasoning_format.clone();
}

pub fn map_reasoning_effort(
    lim: &Limits,
    enable_thinking: &mut bool,
    template_kwargs: &mut BTreeMap<String, String>,
) {
    if lim.reasoning_effort_map.is_empty() {
        return;
    }
    let Some(raw) = template_kwargs.get("reasoning_effort").cloned() else {
        return;
    };
    let Ok(JsonVal::Str(ref val)) = parse_json_bounded(raw.as_bytes(), 0) else {
        return;
    };
    let Some(mapped) = lim.reasoning_effort_map.get(val) else {
        return;
    };
    if is_off_effort(mapped) {
        template_kwargs.remove("reasoning_effort");
        apply_off_effort(
            &lim.template_off_efforts,
            mapped,
            true,
            enable_thinking,
            template_kwargs,
        );
    } else {
        template_kwargs.insert(
            "reasoning_effort".to_string(),
            JsonVal::Str(mapped.clone()).dump(),
        );
    }
}

pub fn template_refusal(
    template_kwargs: &BTreeMap<String, String>,
    lim: &Limits,
    rs: i32,
    why: &str,
) -> ApiError {
    if let Some(raw) = template_kwargs.get("reasoning_effort") {
        if !lim.reasoning_efforts.is_empty() {
            if let Ok(JsonVal::Str(ref val)) = parse_json_bounded(raw.as_bytes(), 0) {
                let set = &lim.reasoning_efforts;
                let off = &lim.template_off_efforts;
                if !set.contains(val) && !off.contains(val) {
                    let mut list = String::new();
                    for (i, item) in set.iter().enumerate() {
                        if i > 0 {
                            list.push_str(if i + 1 == set.len() { " and " } else { ", " });
                        }
                        let _ = write!(list, "'{item}'");
                    }
                    let mut e = ApiError::bad(
                        "reasoning_effort",
                        &format!(
                            "'{val}' is not a level this model's chat template takes. It takes {list}; {}",
                            off_efforts_note(&lim.template_off_efforts)
                        ),
                    );
                    e.code = "unsupported_value".to_string();
                    e.supported.push("none".to_string());
                    e.supported.push("minimal".to_string());
                    e.supported.extend(set.iter().cloned());
                    return e;
                }
            }
        }
    }
    if rs == RAD_E_UNSUPPORTED {
        ApiError::unsupported(
            "messages",
            if why.is_empty() {
                "the chat template refused this request"
            } else {
                why
            },
        )
    } else {
        ApiError::bad(
            "messages",
            if why.is_empty() {
                "the chat template could not render this request"
            } else {
                why
            },
        )
    }
}

fn parse_thinking(
    b: &JsonVal,
    lim: &Limits,
    enable_thinking: &mut bool,
    template_kwargs: &mut BTreeMap<String, String>,
    reasoning_format: &mut String,
) -> Result<(), (i32, ApiError)> {
    let kw = b.get("chat_template_kwargs");
    let has_kw = kw.is_some_and(|v| !v.is_null());
    if has_kw && kw.unwrap().as_obj().is_none() {
        return Err((
            RAD_E_INVAL,
            ApiError::bad("chat_template_kwargs", "expected an object"),
        ));
    }
    let (says_thinking, says_effort) = request_thinking(b);
    apply_template_defaults(b, lim, enable_thinking, template_kwargs, reasoning_format);

    if has_kw {
        for (k, v) in kw.unwrap().as_obj().unwrap() {
            template_kwargs.insert(k.clone(), v.dump());
            if k == "enable_thinking" {
                let Some(bl) = v.as_bool() else {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad("chat_template_kwargs.enable_thinking", "expected a boolean"),
                    ));
                };
                *enable_thinking = bl;
            }
        }
    }
    map_reasoning_effort(lim, enable_thinking, template_kwargs);

    let mut grouped_effort = String::new();
    if let Some(ro) = b.get("reasoning").filter(|v| !v.is_null()) {
        if ro.as_obj().is_none() {
            return Err((RAD_E_INVAL, ApiError::bad("reasoning", "expected an object")));
        }
        let mut enabled = *enable_thinking;
        opt_bool(ro, "enabled", &mut enabled).map_err(|e| (RAD_E_INVAL, e))?;
        if ro.get("enabled").is_some_and(|v| !v.is_null()) {
            *enable_thinking = enabled;
        }
        let mut exclude = false;
        opt_bool(ro, "exclude", &mut exclude).map_err(|e| (RAD_E_INVAL, e))?;
        if exclude {
            return Err((
                RAD_E_UNSUPPORTED,
                ApiError::unsupported(
                    "reasoning.exclude",
                    "the reasoning is returned beside the content, or in it with `reasoning_format: \"none\"`; it is not withheld",
                ),
            ));
        }
        opt_str(ro, "effort", &mut grouped_effort, None).map_err(|e| (RAD_E_INVAL, e))?;
    }

    if let Some(th) = b.get("thinking").filter(|v| !v.is_null()) {
        if th.as_obj().is_none() {
            return Err((RAD_E_INVAL, ApiError::bad("thinking", "expected an object")));
        }
        let mut typ = String::new();
        opt_str(th, "type", &mut typ, Some("thinking.type")).map_err(|e| (RAD_E_INVAL, e))?;
        if typ == "disabled" || typ == "between_tools" {
            *enable_thinking = false;
        } else if typ == "enabled" || typ == "adaptive" {
            *enable_thinking = true;
        } else if !typ.is_empty() {
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    "thinking.type",
                    "must be \"enabled\", \"adaptive\", \"disabled\" or \"between_tools\"",
                ),
            ));
        }
    }

    opt_bool(b, "enable_thinking", enable_thinking).map_err(|e| (RAD_E_INVAL, e))?;

    if let Some(pt) = b.get("preserve_thinking").filter(|v| !v.is_null()) {
        if !pt.is_bool() {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("preserve_thinking", "expected a boolean"),
            ));
        }
        template_kwargs.insert("preserve_thinking".to_string(), pt.dump());
    }

    let mut effort = String::new();
    opt_str(b, "reasoning_effort", &mut effort, None).map_err(|e| (RAD_E_INVAL, e))?;
    if effort.is_empty() {
        effort = grouped_effort;
    }
    if !effort.is_empty() {
        if let Some(mapped) = lim.reasoning_effort_map.get(&effort) {
            effort = mapped.clone();
        }
    }
    if effort.is_empty() {
        let def = &lim.default_reasoning_effort;
        let off = is_off_effort(def);
        if if off { !says_thinking } else { !says_effort } {
            effort = def.clone();
        }
    }
    if !effort.is_empty() {
        if is_off_effort(&effort) {
            apply_off_effort(
                &lim.template_off_efforts,
                &effort,
                false,
                enable_thinking,
                template_kwargs,
            );
        } else {
            template_kwargs
                .entry("reasoning_effort".to_string())
                .or_insert_with(|| JsonVal::Str(effort).dump());
        }
    }
    Ok(())
}

/* ================================================================== multimodal & chat lowering */

fn check_template_json(msg: &JsonVal, role: &str) -> Result<(), (i32, ApiError)> {
    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_arr()) {
        for tc in tcs {
            if let Some(args) = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
            {
                if json_text_too_deep(args.as_bytes(), JSON_MAX_DEPTH as i32) {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad(
                            "messages[].tool_calls[].function.arguments",
                            &format!("nests more than {JSON_MAX_DEPTH} levels deep"),
                        ),
                    ));
                }
            }
        }
    }
    if role == "tool" {
        if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
            if json_text_too_deep(c.as_bytes(), JSON_MAX_DEPTH as i32) {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad(
                        "messages[].content",
                        &format!("a tool result nests more than {JSON_MAX_DEPTH} levels deep"),
                    ),
                ));
            }
        }
    }
    Ok(())
}

pub enum MediaKind {
    Image = 0,
    Video = 1,
    Audio = 2,
}

#[derive(Default, Clone, Copy)]
pub struct MediaCaps {
    pub image: bool,
    pub video: bool,
    pub audio: bool,
}

const AUDIO_FORMATS: &[&str] = &[
    "wav", "mp3", "flac", "ogg", "opus", "m4a", "aac", "webm", "aiff",
];

fn read_media_part(
    part: &JsonVal,
    typ: &str,
    field: &str,
    lim: &Limits,
    caps: MediaCaps,
) -> Result<Option<(MediaKind, Vec<u8>)>, (i32, ApiError)> {
    let from_url = |key: &str| -> Result<Vec<u8>, (i32, ApiError)> {
        let fld = format!("{field}.{key}");
        let url = match part.get(key) {
            Some(v) if v.is_str() => v.as_str().unwrap(),
            Some(v) => match v.get("url").and_then(|u| u.as_str()) {
                Some(u) => u,
                None => return Err((RAD_E_INVAL, ApiError::bad(&fld, "expected {\"url\": ...}"))),
            },
            None => return Err((RAD_E_INVAL, ApiError::bad(&fld, "expected {\"url\": ...}"))),
        };
        decode_base64_or_data_url(url, &format!("{fld}.url"), true).map_err(|e| (RAD_E_INVAL, e))
    };

    let is_image = typ == "image_url" || typ == "input_image";
    let is_video = typ == "video_url" || typ == "input_video";
    if is_image || is_video {
        let kind = if is_image {
            MediaKind::Image
        } else {
            MediaKind::Video
        };
        let (what, allowed, accepted) = if is_image {
            ("image", lim.allow_image, caps.image)
        } else {
            ("video", lim.allow_video, caps.video)
        };
        if !allowed || !accepted {
            return Err((
                RAD_E_UNSUPPORTED,
                ApiError::not_implemented(&format!(
                    "{what} input requires a vision encoder; this model was loaded without one"
                )),
            ));
        }
        let bytes = from_url(if is_image { "image_url" } else { "video_url" })?;
        return Ok(Some((kind, bytes)));
    }
    if typ == "input_audio" || typ == "audio_url" {
        if !lim.allow_audio || !caps.audio {
            return Err((
                RAD_E_UNSUPPORTED,
                ApiError::not_implemented(
                    "audio input requires an audio encoder; this model was loaded without one",
                ),
            ));
        }
        if typ == "audio_url" {
            let bytes = from_url("audio_url")?;
            return Ok(Some((MediaKind::Audio, bytes)));
        }
        let Some(ia) = part.get("input_audio").filter(|v| v.as_obj().is_some()) else {
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    &format!("{field}.input_audio"),
                    "expected {\"data\": ..., \"format\": ...}",
                ),
            ));
        };
        let Some(data) = ia.get("data").and_then(|v| v.as_str()) else {
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    &format!("{field}.input_audio"),
                    "expected {\"data\": ..., \"format\": ...}",
                ),
            ));
        };
        let fmt = ia.str_or("format", "");
        if !AUDIO_FORMATS.contains(&fmt.as_str()) {
            let names = AUDIO_FORMATS.join(", ");
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    &format!("{field}.input_audio.format"),
                    &format!("must be one of {names}"),
                ),
            ));
        }
        let bytes = base64_decode(data.as_bytes()).ok_or_else(|| {
            (
                RAD_E_INVAL,
                ApiError::bad(&format!("{field}.input_audio.data"), "invalid base64"),
            )
        })?;
        return Ok(Some((MediaKind::Audio, bytes)));
    }
    Ok(None)
}

fn spells_media_marker(v: &JsonVal) -> bool {
    let mut todo = vec![v];
    while let Some(j) = todo.pop() {
        match j {
            JsonVal::Str(s) => {
                if s.contains(RAD_MEDIA_MARKER) {
                    return true;
                }
            }
            JsonVal::Obj(o) => {
                if o.iter()
                    .any(|(k, val)| k == "type" && val.as_str() == Some("media_marker"))
                {
                    continue;
                }
                for (k, val) in o {
                    if k.contains(RAD_MEDIA_MARKER) {
                        return true;
                    }
                    todo.push(val);
                }
            }
            JsonVal::Arr(a) => {
                for el in a {
                    todo.push(el);
                }
            }
            _ => {}
        }
    }
    false
}

fn lower_content_parts(
    messages: &mut JsonVal,
    lim: &Limits,
    caps: MediaCaps,
) -> Result<Vec<(MediaKind, Vec<u8>)>, (i32, ApiError)> {
    let Some(arr) = messages.as_arr_mut() else {
        return Err((RAD_E_INVAL, ApiError::bad("messages", "expected an array")));
    };
    if arr.is_empty() {
        return Err((RAD_E_INVAL, ApiError::bad("messages", "must not be empty")));
    }

    let mut media = Vec::new();
    for msg in arr.iter_mut() {
        if msg.as_obj().is_none() {
            return Err((RAD_E_INVAL, ApiError::bad("messages[]", "expected an object")));
        }
        let Some(role) = msg.get("role").and_then(|v| v.as_str()).map(|s| s.to_string()) else {
            return Err((RAD_E_INVAL, ApiError::bad("messages[].role", "expected a string")));
        };
        if !matches!(
            role.as_str(),
            "system" | "developer" | "user" | "assistant" | "tool"
        ) {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("messages[].role", &format!("unknown role \"{role}\"")),
            ));
        }
        check_template_json(msg, &role)?;

        let has_tool_calls = msg.contains("tool_calls");
        let Some(cit) = msg.get_mut("content") else {
            if role == "assistant" && has_tool_calls {
                continue;
            }
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    "messages[].content",
                    "required for every message except an assistant message that carries tool_calls",
                ),
            ));
        };
        if cit.is_null() {
            if role == "assistant" && has_tool_calls {
                continue;
            }
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    "messages[].content",
                    "required for every message except an assistant message that carries tool_calls",
                ),
            ));
        }
        if cit.is_str() {
            continue;
        }
        let Some(parts) = cit.as_arr_mut() else {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("messages[].content", "expected a string or an array of content parts"),
            ));
        };
        for part in parts.iter_mut() {
            let Some(typ) = part
                .get("type")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
            else {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("messages[].content[].type", "expected a string"),
                ));
            };
            if typ == "text" || typ == "input_text" || typ == "output_text" {
                if !part.get("text").is_some_and(|v| v.is_str()) {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad("messages[].content[].text", "expected a string"),
                    ));
                }
                part.set("type".to_string(), JsonVal::Str("text".to_string()));
                continue;
            }
            if matches!(
                typ.as_str(),
                "thinking" | "reasoning" | "reasoning_text" | "redacted_thinking"
            ) {
                continue;
            }
            if let Some((kind, bytes)) =
                read_media_part(part, &typ, "messages[].content[]", lim, caps)?
            {
                media.push((kind, bytes));
                let remove_key = match typ.as_str() {
                    "input_audio" => "input_audio",
                    "audio_url" => "audio_url",
                    "image_url" | "input_image" => "image_url",
                    _ => "video_url",
                };
                part.remove(remove_key);
                part.set("type".to_string(), JsonVal::Str("media_marker".to_string()));
                part.set(
                    "text".to_string(),
                    JsonVal::Str(RAD_MEDIA_MARKER.to_string()),
                );
                continue;
            }
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    "messages[].content[].type",
                    &format!("unsupported content part type \"{typ}\""),
                ),
            ));
        }
    }

    if !media.is_empty() && spells_media_marker(messages) {
        return Err((
            RAD_E_INVAL,
            ApiError::bad(
                "messages",
                &format!(
                    "a message contains \"{RAD_MEDIA_MARKER}\", which this server reserves for the place of a media part, in a request that carries media"
                ),
            ),
        ));
    }

    Ok(media)
}

/* ================================================================== chat request pre-template parse */

pub struct ChatPreParse {
    pub base: ParsedRequestBase,
    pub continued: String,
    pub n_messages: i32,
    pub n_tools: i32,
    pub tools_present: bool,
    pub legacy_functions: bool,
    pub last_user: String,
    pub messages_json: String,
    pub tools_json: String,
    pub tool_choice: String,
    pub tool_name: String,
    pub parallel_tool_calls: bool,
    pub add_generation_prompt: bool,
    pub continue_final: String,
    pub enable_thinking: bool,
    pub reasoning_format: String,
    pub template_kwargs: BTreeMap<String, String>,
    pub media: Vec<(MediaKind, Vec<u8>)>,
    pub thinking_budget: i64,
    pub thinking_budget_named: String,
}

fn parse_thinking_budget_fields(b: &JsonVal) -> Result<(i64, String), ApiError> {
    let mut budget = -1i64;
    let mut named: Option<String> = None;
    for k in [
        "thinking_token_budget",
        "thinking_budget",
        "thinking_budget_tokens",
        "reasoning_budget_tokens",
    ] {
        let Some(it) = b.get(k) else {
            continue;
        };
        if it.is_null() {
            continue;
        }
        let mut v = 0i64;
        opt_int(b, k, &mut v)?;
        if v < 0 {
            v = -1;
        }
        if let Some(prev) = &named {
            if v != budget {
                return Err(ApiError::bad(
                    k,
                    &format!("disagrees with {prev}, which is the same field"),
                ));
            }
        }
        budget = v;
        named = Some(k.to_string());
    }
    for (outer, inner, full) in [
        ("reasoning", "max_tokens", "reasoning.max_tokens"),
        ("thinking", "budget_tokens", "thinking.budget_tokens"),
    ] {
        let Some(o) = b.get(outer).filter(|v| v.as_obj().is_some()) else {
            continue;
        };
        let Some(inn) = o.get(inner) else {
            continue;
        };
        if inn.is_null() {
            continue;
        }
        let mut v = 0i64;
        opt_int(o, inner, &mut v)?;
        if v < 0 {
            v = -1;
        }
        if let Some(prev) = &named {
            if v != budget {
                return Err(ApiError::bad(
                    full,
                    &format!("disagrees with {prev}, which is the same field"),
                ));
            }
        }
        budget = v;
        named = Some(full.to_string());
    }
    Ok((budget, named.unwrap_or_default()))
}

pub fn parse_chat_pre_template(
    body: &[u8],
    lim: &Limits,
    has_chat: bool,
    caps: MediaCaps,
) -> Result<ChatPreParse, (i32, ApiError)> {
    let mut b = parse_request_object(body, lim.max_ctx).map_err(|e| (RAD_E_INVAL, e))?;
    let ignored = vet_keys(&b, Endpoint::Chat, false)?;

    let mut base = ParsedRequestBase::default();
    if !ignored.is_empty() {
        base.debug_msgs
            .push(format!("request fields ignored: {ignored}"));
    }
    base.return_tokens = read_return_tokens(&b, false).map_err(|e| (RAD_E_INVAL, e))?;
    base.id = random_id("chatcmpl-");
    base.created = unix_now();
    base.model = read_model(&b, lim).map_err(|e| (RAD_E_INVAL, e))?;
    if !lim.version.is_empty() {
        base.system_fingerprint = format!("radiance-{}", lim.version);
    }

    parse_sampling(&b, lim, &mut base)?;
    parse_output_format(&b, &mut base)?;
    parse_logprobs(&b, lim, Endpoint::Chat, &mut base)?;

    if !has_chat {
        return Err((
            RAD_E_UNSUPPORTED,
            ApiError::not_implemented(
                "/v1/chat/completions requires a chat template; this model was loaded without one. Use /v1/completions",
            ),
        ));
    }

    let Some(mut messages) = b.get("messages").cloned() else {
        return Err((RAD_E_INVAL, ApiError::bad("messages", "is required")));
    };

    if let Some(arr) = messages.as_arr_mut() {
        let mut call_id = String::new();
        let mut n_calls = 0usize;
        for m in arr.iter_mut() {
            let role = m.str_or("role", "");
            if role == "assistant" && !m.contains("tool_calls") {
                if let Some(fc) = m.get("function_call").filter(|v| v.as_obj().is_some()).cloned()
                {
                    call_id = format!("call_{n_calls}");
                    n_calls += 1;
                    let tc = JsonVal::Obj(vec![
                        ("id".to_string(), JsonVal::Str(call_id.clone())),
                        ("type".to_string(), JsonVal::Str("function".to_string())),
                        ("function".to_string(), fc),
                    ]);
                    m.set("tool_calls".to_string(), JsonVal::Arr(vec![tc]));
                    m.remove("function_call");
                }
            } else if role == "function" {
                m.set("role".to_string(), JsonVal::Str("tool".to_string()));
                m.set("tool_call_id".to_string(), JsonVal::Str(call_id.clone()));
            }
        }
    }

    let mut n_messages = 0i32;
    let mut last_user = String::new();
    if let Some(arr) = messages.as_arr() {
        n_messages = arr.len() as i32;
        for m in arr.iter().rev() {
            if m.as_obj().is_none() || m.get("role").and_then(|v| v.as_str()) != Some("user") {
                continue;
            }
            let Some(cit) = m.get("content") else {
                break;
            };
            const KEEP: usize = 160;
            let mut t = String::new();
            let mut take = |s: &str| {
                if t.len() <= KEEP {
                    let want = KEEP + 1 - t.len();
                    let bytes = s.as_bytes();
                    let n = want.min(bytes.len());
                    // Note: mirrors C++ byte-limited copy, finalized with UTF-8 boundary trim below.
                    t.push_str(&String::from_utf8_lossy(&bytes[..n]));
                }
            };
            if let Some(s) = cit.as_str() {
                take(s);
            } else if let Some(parts) = cit.as_arr() {
                for p in parts {
                    if p.str_or("type", "") == "text" {
                        take(&p.str_or("text", ""));
                    }
                }
            }
            let t = t.replace(['\n', '\r', '\t'], " ");
            if t.len() > KEEP {
                let bytes = t.as_bytes();
                let mut cut = KEEP - 3;
                while cut > 0 && (bytes[cut] & 0xC0) == 0x80 {
                    cut -= 1;
                }
                last_user = format!("{}...", &t[..cut]);
            } else {
                last_user = t;
            }
            break;
        }
    }

    let mut legacy_functions = false;
    if let Some(fns) = b.get("functions").filter(|v| !v.is_null()).cloned() {
        if b.get("tools").is_some_and(|v| !v.is_null()) {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("functions", "send `tools` or the deprecated `functions`, not both"),
            ));
        }
        let Some(arr) = fns.as_arr() else {
            return Err((RAD_E_INVAL, ApiError::bad("functions", "expected an array")));
        };
        let mut t = Vec::with_capacity(arr.len());
        for f in arr {
            t.push(JsonVal::Obj(vec![
                ("type".to_string(), JsonVal::Str("function".to_string())),
                ("function".to_string(), f.clone()),
            ]));
        }
        b.set("tools".to_string(), JsonVal::Arr(t));
        b.set("parallel_tool_calls".to_string(), JsonVal::Bool(false));
        legacy_functions = true;
    }

    if let Some(fcall) = b.get("function_call").filter(|v| !v.is_null()).cloned() {
        if b.get("tool_choice").is_some_and(|v| !v.is_null()) {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("function_call", "send `tool_choice` or the deprecated `function_call`, not both"),
            ));
        }
        if fcall.is_str() {
            b.set("tool_choice".to_string(), fcall);
        } else if let Some(name) = fcall.get("name").and_then(|v| v.as_str()) {
            b.set(
                "tool_choice".to_string(),
                JsonVal::Obj(vec![
                    ("type".to_string(), JsonVal::Str("function".to_string())),
                    (
                        "function".to_string(),
                        JsonVal::Obj(vec![("name".to_string(), JsonVal::Str(name.to_string()))]),
                    ),
                ]),
            );
        } else {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("function_call", "expected \"none\", \"auto\" or {\"name\": ...}"),
            ));
        }
    }

    let mut tools = Vec::new();
    let mut n_tools = 0i32;
    if let Some(tit) = b.get("tools").filter(|v| !v.is_null()) {
        let Some(arr) = tit.as_arr() else {
            return Err((RAD_E_INVAL, ApiError::bad("tools", "expected an array")));
        };
        for t in arr {
            let mut tool = t.clone();
            if tool.as_obj().is_some()
                && tool.get("type").and_then(|v| v.as_str()) == Some("function")
                && !tool.contains("function")
                && tool.get("name").is_some_and(|v| v.is_str())
            {
                let mut fn_obj = Vec::new();
                if let Some(o) = tool.as_obj() {
                    for (k, v) in o {
                        if k != "type" {
                            fn_obj.push((k.clone(), v.clone()));
                        }
                    }
                }
                tool = JsonVal::Obj(vec![
                    ("type".to_string(), JsonVal::Str("function".to_string())),
                    ("function".to_string(), JsonVal::Obj(fn_obj)),
                ]);
            }
            let valid = tool.as_obj().is_some()
                && tool.get("type").and_then(|v| v.as_str()) == Some("function")
                && tool
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .is_some_and(|n| n.is_str());
            if !valid {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("tools[]", "expected {\"type\":\"function\",\"function\":{\"name\":...}}"),
                ));
            }
            tools.push(tool);
        }
        n_tools = tools.len() as i32;
    }

    let mut tool_choice = "auto".to_string();
    let mut named = String::new();
    if let Some(tcit) = b.get("tool_choice").filter(|v| !v.is_null()) {
        if let Some(s) = tcit.as_str() {
            tool_choice = s.to_string();
        } else if tcit.as_obj().is_some() {
            let f = tcit.get("function").filter(|v| v.as_obj().is_some());
            if f.is_none() && tcit.get("name").is_some_and(|v| v.is_str()) {
                named = tcit.get("name").unwrap().as_str().unwrap().to_string();
                tool_choice = "required".to_string();
            } else if let Some(fn_obj) = f.and_then(|fo| fo.get("name")).and_then(|n| n.as_str()) {
                named = fn_obj.to_string();
                tool_choice = "required".to_string();
            } else {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad(
                        "tool_choice",
                        "an object tool_choice must be {\"type\":\"function\",\"function\":{\"name\":...}}",
                    ),
                ));
            }
        } else {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("tool_choice", "expected a string or an object"),
            ));
        }
    }

    if tool_choice == "none" {
        tools.clear();
    } else if tool_choice == "required" {
        if tools.is_empty() {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("tool_choice", "a tool call is required, but `tools` is empty"),
            ));
        }
        if !named.is_empty()
            && !tools.iter().any(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    == Some(named.as_str())
            })
        {
            return Err((
                RAD_E_INVAL,
                ApiError::bad("tool_choice", &format!("names \"{named}\", which is not in `tools`")),
            ));
        }
        if !base.schema_json.is_empty() || !base.sp.grammar.is_empty() {
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    "tool_choice",
                    "a forced tool call is the whole reply, so it cannot be combined with `response_format` or `grammar`",
                ),
            ));
        }
    } else if tool_choice != "auto" {
        return Err((
            RAD_E_INVAL,
            ApiError::bad("tool_choice", "must be \"none\", \"auto\", \"required\", or an object"),
        ));
    }

    let mut parallel = true;
    opt_bool(&b, "parallel_tool_calls", &mut parallel).map_err(|e| (RAD_E_INVAL, e))?;

    let tools_present = !tools.is_empty();
    let agp_named = b.get("add_generation_prompt").is_some_and(|v| !v.is_null());
    let mut add_generation_prompt = true;
    opt_bool(&b, "add_generation_prompt", &mut add_generation_prompt).map_err(|e| (RAD_E_INVAL, e))?;

    let mut rfmt = String::new();
    opt_str(&b, "reasoning_format", &mut rfmt, None).map_err(|e| (RAD_E_INVAL, e))?;
    if rfmt == "deepseek-legacy" {
        return Err((
            RAD_E_UNSUPPORTED,
            ApiError::unsupported(
                "reasoning_format",
                "\"deepseek-legacy\" keeps the reasoning in `content` and `reasoning_content` both, which is not served; send \"none\" or \"deepseek\"",
            ),
        ));
    } else if !rfmt.is_empty() && rfmt != "none" && rfmt != "auto" && rfmt != "deepseek" {
        return Err((
            RAD_E_INVAL,
            ApiError::bad("reasoning_format", "must be \"none\", \"auto\" or \"deepseek\""),
        ));
    }

    let mut continue_final = String::new();
    let mut continued = String::new();
    {
        let mut cont = String::new();
        let cf = b.get("continue_final_message");
        if let Some(cf_val) = cf.filter(|v| !v.is_null()) {
            if let Some(bl) = cf_val.as_bool() {
                if bl {
                    cont = "auto".to_string();
                }
            } else if let Some(s) = cf_val.as_str().filter(|&s| s == "content" || s == "reasoning_content") {
                cont = s.to_string();
            } else {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad(
                        "continue_final_message",
                        "expected a boolean, \"content\" or \"reasoning_content\"",
                    ),
                ));
            }
            if !cont.is_empty() && agp_named && add_generation_prompt {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("continue_final_message", "cannot be combined with add_generation_prompt true"),
                ));
            }
        }
        let msg_slice = messages.as_arr().unwrap_or(&[]);
        let last = msg_slice.last();
        let ends_assistant = last.is_some_and(|m| m.str_or("role", "") == "assistant");
        if cont.is_empty() && cf.is_none() && ends_assistant && !agp_named {
            cont = "auto".to_string();
        }
        if !cont.is_empty() {
            if !ends_assistant {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("continue_final_message", "the last message is not an assistant message to continue"),
                ));
            }
            let last_m = last.unwrap();
            if last_m
                .get("tool_calls")
                .is_some_and(|v| !v.is_null() && !v.empty_value())
            {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("messages", "an assistant message that made tool calls cannot be continued"),
                ));
            }
            if msg_slice.len() >= 2 && msg_slice[msg_slice.len() - 2].str_or("role", "") == "assistant" {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("messages", "two assistant messages at the end cannot be continued"),
                ));
            }
            continue_final = cont;
            add_generation_prompt = false;
            if let Some(c) = last_m.get("content") {
                if let Some(s) = c.as_str() {
                    continued = s.to_string();
                } else if let Some(parts) = c.as_arr() {
                    for p in parts {
                        if p.str_or("type", "") == "text" {
                            continued.push_str(&p.str_or("text", ""));
                        }
                    }
                }
            }
        }
    }

    let mut enable_thinking = true;
    let mut template_kwargs = BTreeMap::new();
    let mut reasoning_format = "auto".to_string();
    parse_thinking(
        &b,
        lim,
        &mut enable_thinking,
        &mut template_kwargs,
        &mut reasoning_format,
    )?;
    if !rfmt.is_empty() {
        reasoning_format = rfmt;
    }

    let media = lower_content_parts(&mut messages, lim, caps)?;
    let (mut thinking_budget, thinking_budget_named) =
        parse_thinking_budget_fields(&b).map_err(|e| (RAD_E_INVAL, e))?;
    if thinking_budget_named.is_empty() && enable_thinking && lim.reasoning_efforts.is_empty() {
        if let Some(raw) = template_kwargs.get("reasoning_effort") {
            if let Ok(JsonVal::Str(ref eff)) = parse_json_bounded(raw.as_bytes(), 0) {
                let mapped = match eff.as_str() {
                    "low" => 1024,
                    "medium" => 2048,
                    "high" => 4096,
                    "xhigh" => 8192,
                    _ => -1,
                };
                if mapped > 0 {
                    thinking_budget = mapped;
                }
            }
        }
    }

    Ok(ChatPreParse {
        base,
        continued,
        n_messages,
        n_tools,
        tools_present,
        legacy_functions,
        last_user,
        messages_json: messages.dump(),
        tools_json: JsonVal::Arr(tools).dump(),
        tool_choice,
        tool_name: named,
        parallel_tool_calls: parallel,
        add_generation_prompt,
        continue_final,
        enable_thinking,
        reasoning_format,
        template_kwargs,
        media,
        thinking_budget,
        thinking_budget_named,
    })
}

pub fn clamp_max_tokens(
    n_prompt: usize,
    lim: &Limits,
    field: &str,
    max_tokens: &mut i32,
) -> Result<Option<String>, (i32, ApiError)> {
    if lim.max_tokens_cap > 0 && (*max_tokens <= 0 || (*max_tokens as i64) > lim.max_tokens_cap) {
        *max_tokens = lim.max_tokens_cap as i32;
    }
    if lim.max_ctx <= 0 {
        return Ok(None);
    }
    let room = lim.max_ctx - n_prompt as i64;
    if room <= 0 {
        let msg = format!(
            "This model's maximum context length is {} tokens: the request ({n_prompt} tokens) exceeds the available context size ({} tokens) and leaves nothing to generate into; shorten the prompt by at least {} tokens",
            lim.max_ctx,
            lim.max_ctx,
            1 - room
        );
        let mut e = ApiError::bad(field, &msg);
        e.message = msg;
        e.code = "context_length_exceeded".to_string();
        e.n_prompt_tokens = n_prompt as i64;
        e.n_ctx = lim.max_ctx;
        return Err((RAD_E_INVAL, e));
    }
    let mut dbg = None;
    if *max_tokens <= 0 {
        *max_tokens = room.min(i32::MAX as i64) as i32;
    } else if (*max_tokens as i64) > room {
        dbg = Some(format!(
            "max_tokens {} does not fit beside {n_prompt} prompt tokens in a {} token context; serving {room}",
            *max_tokens, lim.max_ctx
        ));
        *max_tokens = room as i32;
    }
    Ok(dbg)
}

/* ================================================================== completion, embeddings, rerank, classify */

pub enum CompletionPromptItem {
    Text(String),
    Ids(Vec<i32>),
    Mixed(Vec<MixedSeg>),
}

pub enum MixedSeg {
    Text(String),
    Id(i32),
}

pub struct CompletionPreParse {
    pub base: ParsedRequestBase,
    pub echo: bool,
    pub preserved_tokens: Vec<String>,
    pub grammar_param: String,
    pub prompts: Vec<CompletionPromptItem>,
}

fn token_ids_from_arr(arr: &[JsonVal], param: &str) -> Result<Vec<i32>, ApiError> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        if !v.is_integer() {
            return Err(ApiError::bad(param, "token arrays must contain integers only"));
        }
        let Some(id) = v.as_token_id() else {
            return Err(ApiError::bad(
                param,
                &format!("a token id must be in [0, 2147483647], got {}", v.dump()),
            ));
        };
        out.push(id);
    }
    Ok(out)
}

pub fn parse_completion_pre(
    body: &[u8],
    lim: &Limits,
    native: bool,
) -> Result<CompletionPreParse, (i32, ApiError)> {
    let b = parse_request_object(body, lim.max_ctx).map_err(|e| (RAD_E_INVAL, e))?;
    let ignored = vet_keys(&b, Endpoint::Completion, native)?;

    let mut base = ParsedRequestBase::default();
    if !ignored.is_empty() {
        base.debug_msgs
            .push(format!("request fields ignored: {ignored}"));
    }
    base.return_tokens = read_return_tokens(&b, native).map_err(|e| (RAD_E_INVAL, e))?;
    base.id = random_id("cmpl-");
    base.created = unix_now();
    base.model = read_model(&b, lim).map_err(|e| (RAD_E_INVAL, e))?;
    if !lim.version.is_empty() {
        base.system_fingerprint = format!("radiance-{}", lim.version);
    }

    parse_sampling(&b, lim, &mut base)?;
    parse_output_format(&b, &mut base)?;
    let grammar_param = if b.contains("grammar") {
        "grammar".to_string()
    } else {
        "response_format".to_string()
    };

    let mut echo = false;
    opt_bool(&b, "echo", &mut echo).map_err(|e| (RAD_E_INVAL, e))?;

    let mut preserved_tokens = Vec::new();
    if let Some(pt) = b.get("preserved_tokens").filter(|v| !v.is_null()) {
        let Some(arr) = pt.as_arr() else {
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    "preserved_tokens",
                    &format!("expected an array of at most {} strings", lim.max_stops),
                ),
            ));
        };
        if arr.len() > lim.max_stops as usize {
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    "preserved_tokens",
                    &format!("expected an array of at most {} strings", lim.max_stops),
                ),
            ));
        }
        for s in arr {
            let Some(st) = s.as_str() else {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad(
                        "preserved_tokens",
                        &format!("expected strings of at most {} bytes", lim.max_stop_bytes),
                    ),
                ));
            };
            if st.len() > lim.max_stop_bytes as usize {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad(
                        "preserved_tokens",
                        &format!("expected strings of at most {} bytes", lim.max_stop_bytes),
                    ),
                ));
            }
            preserved_tokens.push(st.to_string());
        }
    }

    parse_logprobs(&b, lim, Endpoint::Completion, &mut base)?;
    if echo && base.want_logprobs {
        return Err((
            RAD_E_UNSUPPORTED,
            ApiError::unsupported(
                "echo",
                "logprobs for the prompt are not returned; send echo without logprobs, or logprobs without echo",
            ),
        ));
    }

    let Some(pit) = b.get("prompt").filter(|v| !v.is_null()) else {
        return Err((RAD_E_INVAL, ApiError::bad("prompt", "is required")));
    };

    let mut prompts = Vec::new();
    let mixed = native
        && pit.as_arr().is_some_and(|arr| {
            let has_s = arr.iter().any(|v| v.is_str());
            let has_n = arr.iter().any(|v| v.is_integer());
            has_s && has_n
        });

    if mixed {
        let mut segs = Vec::new();
        for v in pit.as_arr().unwrap() {
            if let Some(s) = v.as_str() {
                segs.push(MixedSeg::Text(s.to_string()));
            } else if let Some(id) = v.as_token_id() {
                segs.push(MixedSeg::Id(id));
            } else {
                return Err((
                    RAD_E_INVAL,
                    ApiError::bad("prompt", "a mixed prompt holds strings and token ids only"),
                ));
            }
        }
        prompts.push(CompletionPromptItem::Mixed(segs));
    } else if let Some(s) = pit.as_str() {
        prompts.push(CompletionPromptItem::Text(s.to_string()));
    } else if let Some(arr) = pit.as_arr() {
        if arr.is_empty() {
            return Err((RAD_E_INVAL, ApiError::bad("prompt", "must not be empty")));
        }
        if arr[0].is_str() {
            for s in arr {
                let Some(st) = s.as_str() else {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad("prompt", "a prompt array must be all strings or all tokens"),
                    ));
                };
                prompts.push(CompletionPromptItem::Text(st.to_string()));
            }
        } else if arr[0].is_integer() {
            prompts.push(CompletionPromptItem::Ids(
                token_ids_from_arr(arr, "prompt").map_err(|e| (RAD_E_INVAL, e))?,
            ));
        } else if arr[0].as_arr().is_some() {
            for a in arr {
                let Some(sub) = a.as_arr() else {
                    return Err((
                        RAD_E_INVAL,
                        ApiError::bad("prompt", "a batch of token arrays must be all arrays"),
                    ));
                };
                prompts.push(CompletionPromptItem::Ids(
                    token_ids_from_arr(sub, "prompt").map_err(|e| (RAD_E_INVAL, e))?,
                ));
            }
        } else {
            return Err((
                RAD_E_INVAL,
                ApiError::bad(
                    "prompt",
                    "expected a string, an array of strings, an array of token ids, or an array of token id arrays",
                ),
            ));
        }
    } else {
        return Err((
            RAD_E_INVAL,
            ApiError::bad("prompt", "expected a string or an array"),
        ));
    }

    Ok(CompletionPreParse {
        base,
        echo,
        preserved_tokens,
        grammar_param,
        prompts,
    })
}

pub fn classify_probs(problem_type: &str, use_activation: bool, v: &mut [f32]) {
    if !use_activation || v.is_empty() {
        return;
    }
    if problem_type == "regression" {
        return;
    }
    if problem_type == "multi_label_classification" || v.len() == 1 {
        for x in v.iter_mut() {
            *x = (1.0f64 / (1.0f64 + (-(*x as f64)).exp())) as f32;
        }
        return;
    }
    let mut mx = f64::NEG_INFINITY;
    for &x in v.iter() {
        mx = mx.max(x as f64);
    }
    let mut sum = 0.0f64;
    for &x in v.iter() {
        sum += ((x as f64) - mx).exp();
    }
    for x in v.iter_mut() {
        *x = (((*x as f64) - mx).exp() / sum) as f32;
    }
}

/* ================================================================== responses & SSE */

pub fn finish_reason_oai(f: i32) -> &'static str {
    match f {
        1 | 2 => "stop",
        3 => "length",
        4 => "tool_calls",
        5 => "abort",
        6 => "error",
        _ => "",
    }
}

pub fn calls_complete(open_call: bool, calls: &[(&str, &str)]) -> bool {
    if calls.is_empty() || open_call {
        return false;
    }
    for &(name, args) in calls {
        if name.is_empty() || !json_complete(args) {
            return false;
        }
    }
    true
}

pub fn adjusted_finish(finish: i32, open_call: bool, calls: &[(&str, &str)]) -> i32 {
    if finish != 1 && finish != 2 {
        return finish;
    }
    if calls_complete(open_call, calls) {
        4 // Finish::ToolCalls
    } else {
        finish
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TimingsOut {
    pub valid: bool,
    pub prompt_n: i64,
    pub cache_n: i64,
    pub prompt_ms: f64,
    pub predicted_n: i64,
    pub decode_n: i64,
    pub predicted_ms: f64,
    pub preempted_ms: f64,
    pub draft_n: i64,
    pub draft_n_accepted: i64,
    pub ttft_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UsageOut {
    pub prompt: i64,
    pub completion: i64,
    pub cached: i64,
    pub reasoning: i64,
}

pub struct LogprobAltRef<'a> {
    pub token: i32,
    pub text: &'a str,
    pub bytes: &'a [u8],
    pub logprob: f32,
}

pub struct LogprobEntryRef<'a> {
    pub token: i32,
    pub text: &'a str,
    pub bytes: &'a [u8],
    pub logprob: f32,
    pub top: Vec<LogprobAltRef<'a>>,
    pub end: usize,
}

pub struct ChoiceOutRef<'a> {
    pub index: i32,
    pub text: &'a str,
    pub content: &'a str,
    pub reasoning: &'a str,
    pub tool_calls: Vec<(&'a str, &'a str, &'a str)>, // (id, name, arguments)
    pub finish: i32,
    pub logprobs: Vec<LogprobEntryRef<'a>>,
    pub tokens: &'a [i32],
}

pub fn append_timings_json(out: &mut String, t: &TimingsOut) {
    fn append_opt_num(out: &mut String, cond: bool, val: f64) {
        if cond {
            append_shortest_f64(out, val);
        } else {
            out.push_str("null");
        }
    }
    let _ = write!(
        out,
        "{{\"cache_n\":{},\"prompt_n\":{},\"prompt_ms\":",
        t.cache_n, t.prompt_n
    );
    append_opt_num(out, t.prompt_ms >= 0.0, t.prompt_ms);
    out.push_str(",\"prompt_per_token_ms\":");
    append_opt_num(
        out,
        t.prompt_n > 0 && t.prompt_ms > 0.0,
        t.prompt_ms / t.prompt_n as f64,
    );
    out.push_str(",\"prompt_per_second\":");
    append_opt_num(
        out,
        t.prompt_n > 0 && t.prompt_ms > 0.0,
        (t.prompt_n as f64) * 1000.0 / t.prompt_ms,
    );
    let _ = write!(out, ",\"predicted_n\":{},\"predicted_ms\":", t.predicted_n);
    append_shortest_f64(out, t.predicted_ms);
    out.push_str(",\"preempted_ms\":");
    append_shortest_f64(out, t.preempted_ms);
    out.push_str(",\"predicted_per_token_ms\":");
    append_opt_num(
        out,
        t.decode_n > 0 && t.predicted_ms > 0.0,
        t.predicted_ms / t.decode_n as f64,
    );
    out.push_str(",\"predicted_per_second\":");
    append_opt_num(
        out,
        t.decode_n > 0 && t.predicted_ms > 0.0,
        (t.decode_n as f64) * 1000.0 / t.predicted_ms,
    );
    out.push_str(",\"ttft_ms\":");
    append_opt_num(out, t.ttft_ms >= 0.0, t.ttft_ms);
    out.push_str(",\"total_ms\":");
    append_opt_num(out, t.total_ms >= 0.0, t.total_ms);
    if t.draft_n > 0 {
        let _ = write!(
            out,
            ",\"draft_n\":{},\"draft_n_accepted\":{}",
            t.draft_n, t.draft_n_accepted
        );
    }
    out.push('}');
}

fn append_usage_json(out: &mut String, u: &UsageOut) {
    let _ = write!(
        out,
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}",
        u.prompt,
        u.completion,
        u.prompt + u.completion,
        u.cached
    );
    if u.reasoning >= 0 {
        let _ = write!(out, ",\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}", u.reasoning);
    }
    out.push('}');
}

fn append_lp_bytes(out: &mut String, b: &[u8]) {
    out.push('[');
    for (i, &c) in b.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{c}");
    }
    out.push(']');
}

fn append_lp_entry(out: &mut String, e: &LogprobEntryRef<'_>) {
    let _ = write!(out, "{{\"id\":{},\"token\":", e.token);
    append_json_str(out, e.text);
    out.push_str(",\"bytes\":");
    append_lp_bytes(out, e.bytes);
    out.push_str(",\"logprob\":");
    append_shortest_f32(out, e.logprob);
    out.push_str(",\"top_logprobs\":[");
    for (i, a) in e.top.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"id\":{},\"token\":", a.token);
        append_json_str(out, a.text);
        out.push_str(",\"bytes\":");
        append_lp_bytes(out, a.bytes);
        out.push_str(",\"logprob\":");
        append_shortest_f32(out, a.logprob);
        out.push('}');
    }
    out.push_str("]}");
}

pub fn logprobs_content_str(entries: &[LogprobEntryRef<'_>]) -> String {
    let mut out = String::new();
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        append_lp_entry(&mut out, e);
    }
    out
}

pub fn append_logprobs_legacy(out: &mut String, entries: &[LogprobEntryRef<'_>], mut offset: usize) {
    out.push_str("{\"tokens\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        append_json_str(out, e.text);
    }
    out.push_str("],\"token_logprobs\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        append_shortest_f32(out, e.logprob);
    }
    out.push_str("],\"top_logprobs\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        let mut seen = Vec::with_capacity(e.top.len());
        let mut first = true;
        for a in &e.top {
            if seen.contains(&a.text) {
                continue;
            }
            seen.push(a.text);
            if !first {
                out.push(',');
            }
            first = false;
            append_json_str(out, a.text);
            out.push(':');
            append_shortest_f32(out, a.logprob);
        }
        out.push('}');
    }
    out.push_str("],\"text_offset\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{offset}");
        offset = e.end;
    }
    out.push_str("],\"content\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        append_lp_entry(out, e);
    }
    out.push_str("]}");
}

fn append_completion_envelope_head(
    out: &mut String,
    id: &str,
    object: &str,
    created: i64,
    model: &str,
    fp: &str,
) {
    out.push_str("{\"id\":");
    append_json_str(out, id);
    out.push_str(",\"object\":");
    append_json_str(out, object);
    let _ = write!(out, ",\"created\":{created},\"model\":");
    append_json_str(out, model);
    if !fp.is_empty() {
        out.push_str(",\"system_fingerprint\":");
        append_json_str(out, fp);
    }
    out.push_str(",\"choices\":[");
}

fn append_completion_envelope_tail(out: &mut String, u: &UsageOut, t: &TimingsOut) {
    out.push_str("],\"usage\":");
    append_usage_json(out, u);
    if t.valid {
        out.push_str(",\"timings\":");
        append_timings_json(out, t);
    }
    out.push('}');
}

pub fn chat_completion_body(
    id: &str,
    created: i64,
    model: &str,
    fp: &str,
    legacy_functions: bool,
    want_logprobs: bool,
    return_tokens: bool,
    choices: &[ChoiceOutRef<'_>],
    u: &UsageOut,
    t: &TimingsOut,
) -> String {
    let mut out = String::with_capacity(256);
    append_completion_envelope_head(&mut out, id, "chat.completion", created, model, fp);
    for (i, c) in choices.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"index\":{},\"message\":{{\"role\":\"assistant\",\"content\":", c.index);
        if c.content.is_empty() && !c.tool_calls.is_empty() {
            out.push_str("null");
        } else {
            append_json_str(&mut out, c.content);
        }
        if !c.reasoning.is_empty() {
            out.push_str(",\"reasoning_content\":");
            append_json_str(&mut out, c.reasoning);
            out.push_str(",\"reasoning\":");
            append_json_str(&mut out, c.reasoning);
        }
        if !c.tool_calls.is_empty() && legacy_functions {
            out.push_str(",\"function_call\":{\"name\":");
            append_json_str(&mut out, c.tool_calls[0].1);
            out.push_str(",\"arguments\":");
            append_json_str(&mut out, c.tool_calls[0].2);
            out.push('}');
        } else if !c.tool_calls.is_empty() {
            out.push_str(",\"tool_calls\":[");
            for (j, &(tid, name, args)) in c.tool_calls.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str("{\"id\":");
                append_json_str(&mut out, tid);
                out.push_str(",\"type\":\"function\",\"function\":{\"name\":");
                append_json_str(&mut out, name);
                out.push_str(",\"arguments\":");
                append_json_str(&mut out, args);
                out.push_str("}}");
            }
            out.push(']');
        }
        out.push_str("},\"logprobs\":");
        if want_logprobs {
            out.push_str("{\"content\":[");
            for (j, lp) in c.logprobs.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                append_lp_entry(&mut out, lp);
            }
            out.push_str("]}");
        } else {
            out.push_str("null");
        }
        if return_tokens {
            out.push_str(",\"token_ids\":[");
            for (j, &tok) in c.tokens.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{tok}");
            }
            out.push(']');
        }
        out.push_str(",\"finish_reason\":");
        let fr = if legacy_functions && c.finish == 4 {
            "function_call"
        } else {
            finish_reason_oai(c.finish)
        };
        append_json_str(&mut out, fr);
        out.push('}');
    }
    append_completion_envelope_tail(&mut out, u, t);
    out
}

pub fn text_completion_body(
    id: &str,
    created: i64,
    model: &str,
    fp: &str,
    want_logprobs: bool,
    return_tokens: bool,
    choices: &[ChoiceOutRef<'_>],
    u: &UsageOut,
    t: &TimingsOut,
) -> String {
    let mut out = String::with_capacity(256);
    append_completion_envelope_head(&mut out, id, "text_completion", created, model, fp);
    for (i, c) in choices.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"text\":");
        append_json_str(&mut out, c.text);
        let _ = write!(out, ",\"index\":{},\"logprobs\":", c.index);
        if want_logprobs {
            append_logprobs_legacy(&mut out, &c.logprobs, 0);
        } else {
            out.push_str("null");
        }
        if return_tokens {
            out.push_str(",\"token_ids\":[");
            for (j, &tok) in c.tokens.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{tok}");
            }
            out.push(']');
        }
        out.push_str(",\"finish_reason\":");
        append_json_str(&mut out, finish_reason_oai(c.finish));
        out.push('}');
    }
    append_completion_envelope_tail(&mut out, u, t);
    out
}

pub fn embeddings_body(
    model: &str,
    base64_embeddings: bool,
    vecs: &[&[f32]],
    prompt_tokens: i64,
) -> String {
    let mut est = 128 + model.len();
    let mut floats: i64 = 0;
    for v in vecs {
        est += 48 + if base64_embeddings {
            v.len() * 4 / 3 * 4 + 4
        } else {
            v.len() * 20
        };
        floats += v.len() as i64;
    }

    let spell = |o: &mut String, v: &[f32]| {
        o.push('[');
        for (j, &x) in v.iter().enumerate() {
            if j > 0 {
                o.push(',');
            }
            append_shortest_f32(o, x);
        }
        o.push(']');
    };

    const PAR_FLOATS: i64 = 16384;
    let mut spelled: Vec<String> = Vec::new();
    if !base64_embeddings && vecs.len() > 1 && floats >= PAR_FLOATS {
        spelled.resize_with(vecs.len(), String::new);
        let vecs_ptr = vecs.as_ptr() as usize;
        let spelled_ptr = spelled.as_mut_ptr() as usize;
        row_pool_run(vecs.len() as i64, 8, 1, |idx| {
            let i = idx as usize;
            // SAFETY: distinct index `i` across `0..vecs.len()`, read-only `vecs`.
            unsafe {
                let v = *(vecs_ptr as *const &[f32]).add(i);
                let s = &mut *(spelled_ptr as *mut String).add(i);
                s.reserve(v.len() * 20 + 2);
                s.push('[');
                for (j, &x) in v.iter().enumerate() {
                    if j > 0 {
                        s.push(',');
                    }
                    append_shortest_f32(s, x);
                }
                s.push(']');
            }
        });
    }

    let mut out = String::with_capacity(est);
    out.push_str("{\"object\":\"list\",\"data\":[");
    for (i, v) in vecs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"object\":\"embedding\",\"embedding\":");
        if base64_embeddings {
            out.push('"');
            let raw = unsafe {
                slice::from_raw_parts(v.as_ptr() as *const u8, core::mem::size_of_val(*v))
            };
            out.push_str(&base64_encode(raw));
            out.push('"');
        } else if !spelled.is_empty() {
            out.push_str(&spelled[i]);
        } else {
            spell(&mut out, v);
        }
        let _ = write!(out, ",\"index\":{i}}}");
    }
    out.push_str("],\"model\":");
    append_json_str(&mut out, model);
    let _ = write!(
        out,
        ",\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}"
    );
    out
}

pub fn classify_body(
    id: &str,
    created: i64,
    model: &str,
    labels: &[&str],
    probs: &[&[f32]],
    prompt_tokens: i64,
) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"id\":");
    append_json_str(&mut out, id);
    let _ = write!(out, ",\"object\":\"list\",\"created\":{created},\"model\":");
    append_json_str(&mut out, model);
    out.push_str(",\"data\":[");
    for (i, p) in probs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let mut top = 0usize;
        for j in 1..p.len() {
            if p[j] > p[top] {
                top = j;
            }
        }
        let _ = write!(out, "{{\"index\":{i},\"label\":");
        if top < labels.len() {
            append_json_str(&mut out, labels[top]);
        } else {
            out.push_str("null");
        }
        out.push_str(",\"probs\":[");
        for (j, &val) in p.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            append_shortest_f32(&mut out, val);
        }
        let _ = write!(out, "],\"num_classes\":{}}}", p.len());
    }
    let _ = write!(
        out,
        "],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens},\"completion_tokens\":0,\"prompt_tokens_details\":null}}}}"
    );
    out
}

pub fn rerank_body(
    id: &str,
    model: &str,
    top_n: i64,
    return_documents: bool,
    docs_json: &[&str],
    scores: &[f32],
    prompt_tokens: i64,
) -> String {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(core::cmp::Ordering::Equal)
    });
    if top_n > 0 && (top_n as usize) < order.len() {
        order.truncate(top_n as usize);
    }
    let mut out = String::with_capacity(256);
    out.push_str("{\"id\":");
    append_json_str(&mut out, id);
    out.push_str(",\"model\":");
    append_json_str(&mut out, model);
    out.push_str(",\"results\":[");
    for (pos, &i) in order.iter().enumerate() {
        if pos > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"index\":{i},\"relevance_score\":");
        append_shortest_f32(&mut out, scores[i]);
        if return_documents && i < docs_json.len() {
            out.push_str(",\"document\":");
            out.push_str(docs_json[i]);
        }
        out.push('}');
    }
    let _ = write!(
        out,
        "],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}"
    );
    out
}

pub struct ModelCardRef<'a> {
    pub id: &'a str,
    pub created: i64,
    pub max_model_len: i64,
    pub root: &'a str,
    pub capabilities: &'a str,
    pub parent: &'a str,
}

fn append_model_card(out: &mut String, c: &ModelCardRef<'_>) {
    out.push_str("{\"id\":");
    append_json_str(out, c.id);
    let _ = write!(
        out,
        ",\"object\":\"model\",\"created\":{},\"owned_by\":\"radiance\"",
        c.created
    );
    if c.max_model_len > 0 {
        let _ = write!(out, ",\"max_model_len\":{}", c.max_model_len);
    }
    if !c.root.is_empty() {
        out.push_str(",\"root\":");
        append_json_str(out, c.root);
    }
    if !c.parent.is_empty() {
        out.push_str(",\"parent\":");
        append_json_str(out, c.parent);
    }
    if !c.capabilities.is_empty() {
        if let Ok(caps) = parse_json_bounded(c.capabilities.as_bytes(), 0) {
            if caps.as_obj().is_some() {
                out.push_str(",\"capabilities\":");
                caps.dump_into(out);
            }
        }
    }
    out.push('}');
}

pub fn models_body(cards: &[ModelCardRef<'_>]) -> String {
    let mut out = String::from("{\"object\":\"list\",\"data\":[");
    for (i, c) in cards.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        append_model_card(&mut out, c);
    }
    out.push_str("]}");
    out
}

pub fn model_body(c: &ModelCardRef<'_>) -> String {
    let mut out = String::new();
    append_model_card(&mut out, c);
    out
}

pub fn usage_chunk(
    id: &str,
    created: i64,
    model: &str,
    fp: &str,
    object: &str,
    u: &UsageOut,
    t: &TimingsOut,
) -> String {
    let mut payload = String::with_capacity(256);
    append_completion_envelope_head(&mut payload, id, object, created, model, fp);
    append_completion_envelope_tail(&mut payload, u, t);
    sse_event(&payload)
}

pub fn sse_event(json_text: &str) -> String {
    let mut out = String::with_capacity(8 + json_text.len());
    out.push_str("data: ");
    out.push_str(json_text);
    out.push_str("\n\n");
    out
}

/* ================================================================== ChatDeltaStream state */

fn append_chat_delta_head(out: &mut String, id: &str, model: &str, fp: &str, created: i64, index: i32) {
    out.push_str("data: {\"id\":");
    append_json_str(out, id);
    let _ = write!(
        out,
        ",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":"
    );
    append_json_str(out, model);
    if !fp.is_empty() {
        out.push_str(",\"system_fingerprint\":");
        append_json_str(out, fp);
    }
    let _ = write!(out, ",\"choices\":[{{\"index\":{index},\"delta\":");
}

#[inline]
fn append_chat_delta_open_role(out: &mut String, head: &str, role_sent: &mut bool) {
    if *role_sent {
        return;
    }
    *role_sent = true;
    out.push_str(head);
    out.push_str("{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
}

#[inline]
fn append_chat_delta_close(out: &mut String, timings: &str, lp: &str, ids: &str) {
    if !lp.is_empty() {
        out.push_str(",\"logprobs\":{\"content\":[");
        out.push_str(lp);
        out.push_str("]}");
    }
    if !ids.is_empty() {
        out.push_str(",\"token_ids\":[");
        out.push_str(ids);
        out.push(']');
    }
    if timings.is_empty() {
        out.push_str(",\"finish_reason\":null}]}\n\n");
    } else {
        out.push_str(",\"finish_reason\":null}],");
        out.push_str(timings);
        out.push_str("}\n\n");
    }
}

#[allow(clippy::too_many_arguments)]
fn append_chat_delta_emit_into(
    out: &mut String,
    head: &str,
    legacy: bool,
    role_sent: &mut bool,
    timings: &str,
    lp: &str,
    ids: &str,
    kind: u8,
    call_idx: u32,
    text: &str,
    call_id: &str,
    call_name: &str,
    n_calls_before_if_begin: usize,
) -> bool {
    if legacy
        && (kind == 2 || kind == 3)
        && (if kind == 2 {
            n_calls_before_if_begin
        } else {
            call_idx as usize
        }) > 0
    {
        return false;
    }
    append_chat_delta_open_role(out, head, role_sent);
    out.push_str(head);
    match kind {
        0 => {
            // Reasoning
            out.push_str("{\"reasoning_content\":");
            append_json_str(out, text);
            out.push_str(",\"reasoning\":");
            append_json_str(out, text);
            out.push('}');
        }
        1 => {
            // Content
            out.push_str("{\"content\":");
            append_json_str(out, text);
            out.push('}');
        }
        2 => {
            // CallBegin
            if legacy {
                out.push_str("{\"function_call\":{\"name\":");
                append_json_str(out, call_name);
                out.push_str(",\"arguments\":\"\"}}");
            } else {
                let _ = write!(out, "{{\"tool_calls\":[{{\"index\":{call_idx},\"id\":");
                append_json_str(out, call_id);
                out.push_str(",\"type\":\"function\",\"function\":{\"name\":");
                append_json_str(out, call_name);
                out.push_str(",\"arguments\":\"\"}}]}");
            }
        }
        3 => {
            // CallArgs
            if legacy {
                out.push_str("{\"function_call\":{\"arguments\":");
                append_json_str(out, text);
                out.push_str("}}");
            } else {
                let _ = write!(
                    out,
                    "{{\"tool_calls\":[{{\"index\":{call_idx},\"function\":{{\"arguments\":"
                );
                append_json_str(out, text);
                out.push_str("}}]}");
            }
        }
        _ => {}
    }
    append_chat_delta_close(out, timings, lp, ids);
    true
}

fn append_chat_delta_final_into(
    out: &mut String,
    head: &str,
    role_sent: &mut bool,
    lp: &str,
    ids: &str,
    finish_reason: &str,
    t: &TimingsOut,
) {
    append_chat_delta_open_role(out, head, role_sent);
    out.push_str(head);
    out.push_str("{}");
    if !lp.is_empty() {
        out.push_str(",\"logprobs\":{\"content\":[");
        out.push_str(lp);
        out.push_str("]}");
    }
    if !ids.is_empty() {
        out.push_str(",\"token_ids\":[");
        out.push_str(ids);
        out.push(']');
    }
    out.push_str(",\"finish_reason\":");
    if finish_reason.is_empty() {
        out.push_str("null");
    } else {
        append_json_str(out, finish_reason);
    }
    out.push_str("}]");
    if t.valid {
        out.push_str(",\"timings\":");
        append_timings_json(out, t);
    }
    out.push_str("}\n\n");
}

pub struct ChatDeltaState {
    head: String,
    timings: String,
    lp: String,
    ids: String,
    id: String,
    model: String,
    fp: String,
    created: i64,
    index: i32,
    legacy: bool,
    role_sent: bool,
}

impl ChatDeltaState {
    pub fn new(id: &str, model: &str, fp: &str, created: i64, index: i32, legacy: bool) -> Self {
        Self {
            head: String::new(),
            timings: String::new(),
            lp: String::new(),
            ids: String::new(),
            id: id.to_string(),
            model: model.to_string(),
            fp: fp.to_string(),
            created,
            index,
            legacy,
            role_sent: false,
        }
    }

    fn ensure_head(&mut self) {
        if self.head.is_empty() {
            append_chat_delta_head(
                &mut self.head,
                &self.id,
                &self.model,
                &self.fp,
                self.created,
                self.index,
            );
        }
    }

    pub fn started(&mut self) -> String {
        self.ensure_head();
        let mut out = String::new();
        append_chat_delta_open_role(&mut out, &self.head, &mut self.role_sent);
        out
    }

    pub fn set_timings(&mut self, t: &TimingsOut) {
        self.timings.clear();
        if t.valid {
            self.timings.push_str("\"timings\":");
            append_timings_json(&mut self.timings, t);
        }
    }

    pub fn add_logprobs(&mut self, elems: &str) {
        if elems.is_empty() {
            return;
        }
        if !self.lp.is_empty() {
            self.lp.push(',');
        }
        self.lp.push_str(elems);
    }

    pub fn add_token_ids(&mut self, ids: &[i32]) {
        for &id in ids {
            if !self.ids.is_empty() {
                self.ids.push(',');
            }
            let _ = write!(self.ids, "{id}");
        }
    }

    pub fn emit_one(
        &mut self,
        kind: u8,
        call_idx: u32,
        text: &str,
        call_id: &str,
        call_name: &str,
        n_calls_before_if_begin: usize,
    ) -> String {
        self.ensure_head();
        let mut out = String::new();
        if append_chat_delta_emit_into(
            &mut out,
            &self.head,
            self.legacy,
            &mut self.role_sent,
            &self.timings,
            &self.lp,
            &self.ids,
            kind,
            call_idx,
            text,
            call_id,
            call_name,
            n_calls_before_if_begin,
        ) {
            self.lp.clear();
            self.ids.clear();
        }
        out
    }

    pub fn final_chunk(&mut self, finish_reason: &str, t: &TimingsOut) -> String {
        self.ensure_head();
        let mut out = String::new();
        append_chat_delta_final_into(
            &mut out,
            &self.head,
            &mut self.role_sent,
            &self.lp,
            &self.ids,
            finish_reason,
            t,
        );
        self.lp.clear();
        self.ids.clear();
        out
    }
}

/* ================================================================== C ABI bridge */

#[repr(C)]
pub struct RadRustStrSlice {
    pub ptr: *const u8,
    pub len: usize,
}

#[repr(C)]
pub struct RadRustKvSlice {
    pub key: RadRustStrSlice,
    pub val: RadRustStrSlice,
}

#[repr(C)]
pub struct RadRustOaiSampling {
    pub temp: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub rep_penalty: f32,
    pub freq_penalty: f32,
    pub pres_penalty: f32,
    pub penalty_last_n: i32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: i32,
    pub dry_penalty_last_n: i32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub temp_last: bool,
    pub n_probs: i32,
    pub seed: u64,
    pub ngram_ban_n: i32,
    pub ngram_window: i32,
}

#[repr(C)]
pub struct RadRustOaiLimits {
    pub model_id: RadRustStrSlice,
    pub version: RadRustStrSlice,
    pub max_ctx: i64,
    pub default_max_tokens: i64,
    pub max_tokens_cap: i64,
    pub max_n: i32,
    pub max_stops: i64,
    pub max_stop_bytes: i64,
    pub allow_image: bool,
    pub allow_video: bool,
    pub allow_audio: bool,
    pub supports_logprobs: bool,
    pub control_vector_names: bool,
    pub default_reasoning_effort: RadRustStrSlice,
    pub reasoning_efforts: *const RadRustStrSlice,
    pub reasoning_efforts_n: usize,
    pub template_off_efforts: *const RadRustStrSlice,
    pub template_off_efforts_n: usize,
    pub reasoning_effort_map: *const RadRustKvSlice,
    pub reasoning_effort_map_n: usize,
    pub probe: bool,
    pub default_thinking_budget: i64,
    pub default_sampling: RadRustOaiSampling,
    pub default_dry_breakers: *const RadRustStrSlice,
    pub default_dry_breakers_n: usize,
    pub default_dry_breakers_set: bool,
    pub default_template_kwargs: *const RadRustKvSlice,
    pub default_template_kwargs_n: usize,
    pub reasoning_format: RadRustStrSlice,
}

#[repr(C)]
pub struct RadRustOaiTimings {
    pub valid: bool,
    pub prompt_n: i64,
    pub cache_n: i64,
    pub prompt_ms: f64,
    pub predicted_n: i64,
    pub decode_n: i64,
    pub predicted_ms: f64,
    pub preempted_ms: f64,
    pub draft_n: i64,
    pub draft_n_accepted: i64,
    pub ttft_ms: f64,
    pub total_ms: f64,
}

#[repr(C)]
pub struct RadRustOaiUsage {
    pub prompt: i64,
    pub completion: i64,
    pub cached: i64,
    pub reasoning: i64,
}

#[repr(C)]
pub struct RadRustOaiLogprobAlt {
    pub token: i32,
    pub text: RadRustStrSlice,
    pub bytes: RadRustStrSlice,
    pub logprob: f32,
}

#[repr(C)]
pub struct RadRustOaiLogprobEntry {
    pub token: i32,
    pub text: RadRustStrSlice,
    pub bytes: RadRustStrSlice,
    pub logprob: f32,
    pub top: *const RadRustOaiLogprobAlt,
    pub top_n: usize,
    pub end: usize,
}

#[repr(C)]
pub struct RadRustOaiToolCall {
    pub id: RadRustStrSlice,
    pub name: RadRustStrSlice,
    pub arguments: RadRustStrSlice,
}

#[repr(C)]
pub struct RadRustOaiChoice {
    pub index: i32,
    pub text: RadRustStrSlice,
    pub content: RadRustStrSlice,
    pub reasoning: RadRustStrSlice,
    pub tool_calls: *const RadRustOaiToolCall,
    pub tool_calls_n: usize,
    pub finish: i32,
    pub logprobs: *const RadRustOaiLogprobEntry,
    pub logprobs_n: usize,
    pub tokens: *const i32,
    pub tokens_n: usize,
}

#[repr(C)]
pub struct RadRustOaiModelCard {
    pub id: RadRustStrSlice,
    pub created: i64,
    pub max_model_len: i64,
    pub root: RadRustStrSlice,
    pub capabilities: RadRustStrSlice,
    pub parent: RadRustStrSlice,
}

#[repr(C)]
pub struct RadRustOaiParsedBase {
    pub sampling: RadRustOaiSampling,
    pub created: i64,
    pub n: i32,
    pub control_vector: i32,
    pub max_tokens: i32,
    pub priority: i32,
    pub image_mode: i32,
    pub image_base_size: i32,
    pub image_size: i32,
    pub n_logprobs: i32,
    pub stream: bool,
    pub include_usage: bool,
    pub timings_per_token: bool,
    pub return_progress: bool,
    pub ignore_eos: bool,
    pub return_tokens: bool,
    pub want_logprobs: bool,
}

impl From<&RadRustOaiSampling> for SamplingState {
    fn from(s: &RadRustOaiSampling) -> Self {
        Self {
            temp: s.temp,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
            typical_p: s.typical_p,
            rep_penalty: s.rep_penalty,
            freq_penalty: s.freq_penalty,
            pres_penalty: s.pres_penalty,
            penalty_last_n: s.penalty_last_n,
            dry_multiplier: s.dry_multiplier,
            dry_base: s.dry_base,
            dry_allowed_length: s.dry_allowed_length,
            dry_penalty_last_n: s.dry_penalty_last_n,
            xtc_probability: s.xtc_probability,
            xtc_threshold: s.xtc_threshold,
            temp_last: s.temp_last,
            n_probs: s.n_probs,
            seed: s.seed,
            grammar: String::new(),
            dry_seq_breakers: Vec::new(),
            thinking_budget: -1,
            ignore_eos: false,
            ngram_ban_n: s.ngram_ban_n,
            ngram_window: s.ngram_window,
            ngram_whitelist: Vec::new(),
        }
    }
}

impl From<&SamplingState> for RadRustOaiSampling {
    fn from(s: &SamplingState) -> Self {
        Self {
            temp: s.temp,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
            typical_p: s.typical_p,
            rep_penalty: s.rep_penalty,
            freq_penalty: s.freq_penalty,
            pres_penalty: s.pres_penalty,
            penalty_last_n: s.penalty_last_n,
            dry_multiplier: s.dry_multiplier,
            dry_base: s.dry_base,
            dry_allowed_length: s.dry_allowed_length,
            dry_penalty_last_n: s.dry_penalty_last_n,
            xtc_probability: s.xtc_probability,
            xtc_threshold: s.xtc_threshold,
            temp_last: s.temp_last,
            n_probs: s.n_probs,
            seed: s.seed,
            ngram_ban_n: s.ngram_ban_n,
            ngram_window: s.ngram_window,
        }
    }
}

unsafe fn limits_from_raw(raw: &RadRustOaiLimits) -> Limits {
    let mut default_sampling = SamplingState::from(&raw.default_sampling);
    if !raw.default_dry_breakers.is_null() && raw.default_dry_breakers_n > 0 {
        for s in unsafe { slice::from_raw_parts(raw.default_dry_breakers, raw.default_dry_breakers_n) } {
            default_sampling
                .dry_seq_breakers
                .push(unsafe { str_from_raw(s.ptr, s.len) }.to_string());
        }
    }
    let mut reasoning_efforts = Vec::new();
    if !raw.reasoning_efforts.is_null() && raw.reasoning_efforts_n > 0 {
        for s in unsafe { slice::from_raw_parts(raw.reasoning_efforts, raw.reasoning_efforts_n) } {
            reasoning_efforts.push(unsafe { str_from_raw(s.ptr, s.len) }.to_string());
        }
    }
    let mut template_off_efforts = Vec::new();
    if !raw.template_off_efforts.is_null() && raw.template_off_efforts_n > 0 {
        for s in unsafe { slice::from_raw_parts(raw.template_off_efforts, raw.template_off_efforts_n) } {
            template_off_efforts.push(unsafe { str_from_raw(s.ptr, s.len) }.to_string());
        }
    }
    let mut reasoning_effort_map = BTreeMap::new();
    if !raw.reasoning_effort_map.is_null() && raw.reasoning_effort_map_n > 0 {
        for kv in unsafe { slice::from_raw_parts(raw.reasoning_effort_map, raw.reasoning_effort_map_n) } {
            reasoning_effort_map.insert(
                unsafe { str_from_raw(kv.key.ptr, kv.key.len) }.to_string(),
                unsafe { str_from_raw(kv.val.ptr, kv.val.len) }.to_string(),
            );
        }
    }
    let mut default_template_kwargs = BTreeMap::new();
    if !raw.default_template_kwargs.is_null() && raw.default_template_kwargs_n > 0 {
        for kv in unsafe { slice::from_raw_parts(raw.default_template_kwargs, raw.default_template_kwargs_n) } {
            default_template_kwargs.insert(
                unsafe { str_from_raw(kv.key.ptr, kv.key.len) }.to_string(),
                unsafe { str_from_raw(kv.val.ptr, kv.val.len) }.to_string(),
            );
        }
    }
    Limits {
        model_id: unsafe { str_from_raw(raw.model_id.ptr, raw.model_id.len) }.to_string(),
        version: unsafe { str_from_raw(raw.version.ptr, raw.version.len) }.to_string(),
        max_ctx: raw.max_ctx,
        default_max_tokens: raw.default_max_tokens,
        max_tokens_cap: raw.max_tokens_cap,
        max_n: raw.max_n,
        max_stops: raw.max_stops,
        max_stop_bytes: raw.max_stop_bytes,
        allow_image: raw.allow_image,
        allow_video: raw.allow_video,
        allow_audio: raw.allow_audio,
        supports_logprobs: raw.supports_logprobs,
        control_vector_names: raw.control_vector_names,
        default_reasoning_effort: unsafe {
            str_from_raw(
                raw.default_reasoning_effort.ptr,
                raw.default_reasoning_effort.len,
            )
        }
        .to_string(),
        reasoning_efforts,
        template_off_efforts,
        reasoning_effort_map,
        probe: raw.probe,
        default_thinking_budget: raw.default_thinking_budget,
        default_sampling,
        default_dry_breakers_set: raw.default_dry_breakers_set,
        default_template_kwargs,
        reasoning_format: unsafe { str_from_raw(raw.reasoning_format.ptr, raw.reasoning_format.len) }
            .to_string(),
    }
}

impl From<&RadRustOaiTimings> for TimingsOut {
    fn from(t: &RadRustOaiTimings) -> Self {
        Self {
            valid: t.valid,
            prompt_n: t.prompt_n,
            cache_n: t.cache_n,
            prompt_ms: t.prompt_ms,
            predicted_n: t.predicted_n,
            decode_n: t.decode_n,
            predicted_ms: t.predicted_ms,
            preempted_ms: t.preempted_ms,
            draft_n: t.draft_n,
            draft_n_accepted: t.draft_n_accepted,
            ttft_ms: t.ttft_ms,
            total_ms: t.total_ms,
        }
    }
}

impl From<&RadRustOaiUsage> for UsageOut {
    fn from(u: &RadRustOaiUsage) -> Self {
        Self {
            prompt: u.prompt,
            completion: u.completion,
            cached: u.cached,
            reasoning: u.reasoning,
        }
    }
}

unsafe fn logprobs_from_raw<'a>(
    entries: *const RadRustOaiLogprobEntry,
    n: usize,
) -> Vec<LogprobEntryRef<'a>> {
    if entries.is_null() || n == 0 {
        return Vec::new();
    }
    let raw = unsafe { slice::from_raw_parts(entries, n) };
    raw.iter()
        .map(|e| {
            let top = if e.top.is_null() || e.top_n == 0 {
                Vec::new()
            } else {
                unsafe { slice::from_raw_parts(e.top, e.top_n) }
                    .iter()
                    .map(|a| LogprobAltRef {
                        token: a.token,
                        text: unsafe { str_from_raw(a.text.ptr, a.text.len) },
                        bytes: unsafe { slice_from_raw(a.bytes.ptr, a.bytes.len) },
                        logprob: a.logprob,
                    })
                    .collect()
            };
            LogprobEntryRef {
                token: e.token,
                text: unsafe { str_from_raw(e.text.ptr, e.text.len) },
                bytes: unsafe { slice_from_raw(e.bytes.ptr, e.bytes.len) },
                logprob: e.logprob,
                top,
                end: e.end,
            }
        })
        .collect()
}

pub type StrCb = extern "C" fn(*mut c_void, i32, *const u8, usize);
pub type KvCb = extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize);
pub type MediaCb = extern "C" fn(*mut c_void, i32, *const u8, usize);
pub type PromptItemCb = extern "C" fn(*mut c_void, i32, *const u8, usize, *const i32, usize);

#[no_mangle]
pub extern "C" fn rad_rust_oai_unix_now() -> i64 {
    unix_now()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_random_id(
    prefix: *const c_char,
    out: *mut u8,
    cap: usize,
) -> usize {
    let pfx = if prefix.is_null() {
        ""
    } else {
        unsafe { core::ffi::CStr::from_ptr(prefix) }
            .to_str()
            .unwrap_or("")
    };
    let s = random_id(pfx);
    let n = s.len().min(cap);
    if !out.is_null() && n > 0 {
        unsafe { core::ptr::copy_nonoverlapping(s.as_ptr(), out, n) };
    }
    s.len()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_replace_all(
    s_p: *const u8,
    s_n: usize,
    from_p: *const u8,
    from_n: usize,
    to_p: *const u8,
    to_n: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let s = unsafe { str_from_raw(s_p, s_n) };
    let from = unsafe { str_from_raw(from_p, from_n) };
    let to = unsafe { str_from_raw(to_p, to_n) };
    let res = replace_all(s, from, to);
    emit_bytes(cb, ctx, res.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_base64_encode(
    data: *const u8,
    len: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let b = unsafe { slice_from_raw(data, len) };
    let enc = base64_encode(b);
    emit_bytes(cb, ctx, enc.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_base64_decode(
    data: *const u8,
    len: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) -> bool {
    let b = unsafe { slice_from_raw(data, len) };
    match base64_decode(b) {
        Some(dec) => {
            emit_bytes(cb, ctx, &dec);
            true
        }
        None => false,
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_oai_json_value_budget(max_ctx: i64) -> i64 {
    json_value_budget(max_ctx)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_json_text_depth(ptr: *const u8, len: usize) -> i32 {
    json_text_depth(unsafe { slice_from_raw(ptr, len) })
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_json_text_too_deep(
    ptr: *const u8,
    len: usize,
    max_depth: i32,
) -> bool {
    json_text_too_deep(unsafe { slice_from_raw(ptr, len) }, max_depth)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_decode_base64_or_data_url(
    s_p: *const u8,
    s_n: usize,
    field_p: *const u8,
    field_n: usize,
    require_data_url: bool,
    out_cb: Option<BytesCb>,
    out_ctx: *mut c_void,
    err_cb: Option<ErrorCb>,
    err_ctx: *mut c_void,
) -> i32 {
    let s = unsafe { str_from_raw(s_p, s_n) };
    let field = unsafe { str_from_raw(field_p, field_n) };
    match decode_base64_or_data_url(s, field, require_data_url) {
        Ok(bytes) => {
            emit_bytes(out_cb, out_ctx, &bytes);
            RAD_OK
        }
        Err(e) => {
            e.emit(err_cb, err_ctx);
            RAD_E_INVAL
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_api_error_dump(
    status: i32,
    type_p: *const u8,
    type_n: usize,
    msg_p: *const u8,
    msg_n: usize,
    param_p: *const u8,
    param_n: usize,
    code_p: *const u8,
    code_n: usize,
    sup_p: *const RadRustStrSlice,
    sup_n: usize,
    n_prompt_tokens: i64,
    n_ctx: i64,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut supported = Vec::new();
    if !sup_p.is_null() && sup_n > 0 {
        for s in unsafe { slice::from_raw_parts(sup_p, sup_n) } {
            supported.push(unsafe { str_from_raw(s.ptr, s.len) }.to_string());
        }
    }
    let e = ApiError {
        status,
        err_type: String::from_utf8_lossy(unsafe { slice_from_raw(type_p, type_n) }).into_owned(),
        message: String::new(),
        param: String::from_utf8_lossy(unsafe { slice_from_raw(param_p, param_n) }).into_owned(),
        code: String::from_utf8_lossy(unsafe { slice_from_raw(code_p, code_n) }).into_owned(),
        supported,
        n_prompt_tokens,
        n_ctx,
    };
    let raw_msg = unsafe { slice_from_raw(msg_p, msg_n) };
    let dumped = e.dump_bytes(Some(raw_msg));
    emit_bytes(cb, ctx, dumped.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_request_key_policy(cb: Option<StrCb>, ctx: *mut c_void) {
    let Some(f) = cb else {
        return;
    };
    for &k in ACCEPTED_COMMON {
        f(ctx, 0, k.as_ptr(), k.len());
    }
    for &k in ACCEPTED_CHAT {
        f(ctx, 1, k.as_ptr(), k.len());
    }
    for &k in ACCEPTED_COMPLETION {
        f(ctx, 2, k.as_ptr(), k.len());
    }
    for &k in ACCEPTED_EMBEDDING {
        f(ctx, 3, k.as_ptr(), k.len());
    }
    for &k in INERT_KEYS {
        f(ctx, 4, k.as_ptr(), k.len());
    }
    for &k in INERT_PREFIXES {
        f(ctx, 5, k.as_ptr(), k.len());
    }
    for g in GUARDED {
        f(ctx, 6, g.key.as_ptr(), g.key.len());
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_sampler_value_ok(
    field_p: *const u8,
    field_n: usize,
    v: f64,
    why_cb: Option<BytesCb>,
    why_ctx: *mut c_void,
) -> bool {
    let field = unsafe { str_from_raw(field_p, field_n) };
    match sampler_value_ok(field, v) {
        Ok(()) => true,
        Err(why) => {
            emit_bytes(why_cb, why_ctx, why.as_bytes());
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_dry_breakers(
    set: bool,
    dep: *const RadRustStrSlice,
    dep_n: usize,
    cb: Option<StrCb>,
    ctx: *mut c_void,
) {
    let mut v = Vec::new();
    if !dep.is_null() && dep_n > 0 {
        for s in unsafe { slice::from_raw_parts(dep, dep_n) } {
            v.push(unsafe { str_from_raw(s.ptr, s.len) }.to_string());
        }
    }
    let out = dry_breakers(&v, set);
    if let Some(f) = cb {
        for (i, item) in out.iter().enumerate() {
            f(ctx, i as i32, item.as_ptr(), item.len());
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_request_thinking(
    json_p: *const u8,
    json_n: usize,
    out_thinking: *mut bool,
    out_effort: *mut bool,
) {
    let raw = unsafe { slice_from_raw(json_p, json_n) };
    let (th, ef) = match parse_json_bounded(raw, 0) {
        Ok(v) => request_thinking(&v),
        Err(_) => (false, false),
    };
    if !out_thinking.is_null() {
        unsafe { *out_thinking = th };
    }
    if !out_effort.is_null() {
        unsafe { *out_effort = ef };
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_apply_off_effort(
    off_p: *const RadRustStrSlice,
    off_n: usize,
    word_p: *const u8,
    word_n: usize,
    replace: bool,
    io_enable_thinking: *mut bool,
    cur_re_p: *const u8,
    cur_re_n: usize,
    has_cur_re: bool,
    set_re_cb: Option<BytesCb>,
    set_re_ctx: *mut c_void,
) {
    let mut off = Vec::new();
    if !off_p.is_null() && off_n > 0 {
        for s in unsafe { slice::from_raw_parts(off_p, off_n) } {
            off.push(unsafe { str_from_raw(s.ptr, s.len) }.to_string());
        }
    }
    let word = unsafe { str_from_raw(word_p, word_n) };
    let mut en = if io_enable_thinking.is_null() {
        true
    } else {
        unsafe { *io_enable_thinking }
    };
    let mut kwargs = BTreeMap::new();
    if has_cur_re {
        kwargs.insert(
            "reasoning_effort".to_string(),
            unsafe { str_from_raw(cur_re_p, cur_re_n) }.to_string(),
        );
    }
    apply_off_effort(&off, word, replace, &mut en, &mut kwargs);
    if !io_enable_thinking.is_null() {
        unsafe { *io_enable_thinking = en };
    }
    if let Some(val) = kwargs.get("reasoning_effort") {
        emit_bytes(set_re_cb, set_re_ctx, val.as_bytes());
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_off_efforts_note(
    off_p: *const RadRustStrSlice,
    off_n: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut off = Vec::new();
    if !off_p.is_null() && off_n > 0 {
        for s in unsafe { slice::from_raw_parts(off_p, off_n) } {
            off.push(unsafe { str_from_raw(s.ptr, s.len) }.to_string());
        }
    }
    let note = off_efforts_note(&off);
    emit_bytes(cb, ctx, note.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_apply_template_defaults(
    body_json_p: *const u8,
    body_json_n: usize,
    lim_raw: *const RadRustOaiLimits,
    io_enable_thinking: *mut bool,
    kv_cb: Option<KvCb>,
    kv_ctx: *mut c_void,
    rfmt_cb: Option<BytesCb>,
    rfmt_ctx: *mut c_void,
) {
    if lim_raw.is_null() {
        return;
    }
    let lim = unsafe { limits_from_raw(&*lim_raw) };
    let b = parse_json_bounded(unsafe { slice_from_raw(body_json_p, body_json_n) }, lim.max_ctx)
        .unwrap_or(JsonVal::Null);
    let mut en = if io_enable_thinking.is_null() {
        true
    } else {
        unsafe { *io_enable_thinking }
    };
    let mut kwargs = BTreeMap::new();
    let mut rfmt = String::new();
    apply_template_defaults(&b, &lim, &mut en, &mut kwargs, &mut rfmt);
    if !io_enable_thinking.is_null() {
        unsafe { *io_enable_thinking = en };
    }
    if let Some(f) = kv_cb {
        for (k, v) in &kwargs {
            f(kv_ctx, k.as_ptr(), k.len(), v.as_ptr(), v.len());
        }
    }
    emit_bytes(rfmt_cb, rfmt_ctx, rfmt.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_map_reasoning_effort(
    lim_raw: *const RadRustOaiLimits,
    io_enable_thinking: *mut bool,
    cur_re_p: *const u8,
    cur_re_n: usize,
    has_cur_re: bool,
    out_erase: *mut bool,
    set_re_cb: Option<BytesCb>,
    set_re_ctx: *mut c_void,
) {
    if lim_raw.is_null() || !has_cur_re {
        return;
    }
    let lim = unsafe { limits_from_raw(&*lim_raw) };
    let mut en = if io_enable_thinking.is_null() {
        true
    } else {
        unsafe { *io_enable_thinking }
    };
    let mut kwargs = BTreeMap::new();
    let cur = unsafe { str_from_raw(cur_re_p, cur_re_n) }.to_string();
    kwargs.insert("reasoning_effort".to_string(), cur.clone());
    map_reasoning_effort(&lim, &mut en, &mut kwargs);
    if !io_enable_thinking.is_null() {
        unsafe { *io_enable_thinking = en };
    }
    match kwargs.get("reasoning_effort") {
        None => {
            if !out_erase.is_null() {
                unsafe { *out_erase = true };
            }
        }
        Some(val) if val != &cur => {
            if !out_erase.is_null() {
                unsafe { *out_erase = false };
            }
            emit_bytes(set_re_cb, set_re_ctx, val.as_bytes());
        }
        _ => {
            if !out_erase.is_null() {
                unsafe { *out_erase = false };
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_template_refusal(
    re_kwarg_p: *const u8,
    re_kwarg_n: usize,
    has_re_kwarg: bool,
    lim_raw: *const RadRustOaiLimits,
    rs: i32,
    why_p: *const u8,
    why_n: usize,
    err_cb: Option<ErrorCb>,
    err_ctx: *mut c_void,
) {
    if lim_raw.is_null() {
        return;
    }
    let lim = unsafe { limits_from_raw(&*lim_raw) };
    let mut kwargs = BTreeMap::new();
    if has_re_kwarg {
        kwargs.insert(
            "reasoning_effort".to_string(),
            unsafe { str_from_raw(re_kwarg_p, re_kwarg_n) }.to_string(),
        );
    }
    let why = unsafe { str_from_raw(why_p, why_n) };
    let e = template_refusal(&kwargs, &lim, rs, why);
    e.emit(err_cb, err_ctx);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_precheck_request(
    body_p: *const u8,
    body_n: usize,
    ep: i32,
    native: bool,
    control_vector_names: bool,
    err_cb: Option<ErrorCb>,
    err_ctx: *mut c_void,
    dbg_cb: Option<BytesCb>,
    dbg_ctx: *mut c_void,
) -> i32 {
    let mut lim = Limits {
        model_id: "radiance".to_string(),
        version: String::new(),
        max_ctx: 0,
        default_max_tokens: 0,
        max_tokens_cap: 0,
        max_n: i32::MAX,
        max_stops: i64::MAX,
        max_stop_bytes: i64::MAX,
        allow_image: false,
        allow_video: false,
        allow_audio: false,
        supports_logprobs: false,
        control_vector_names,
        default_reasoning_effort: String::new(),
        reasoning_efforts: Vec::new(),
        template_off_efforts: Vec::new(),
        reasoning_effort_map: BTreeMap::new(),
        probe: false,
        default_thinking_budget: -1,
        default_sampling: SamplingState::default(),
        default_dry_breakers_set: false,
        default_template_kwargs: BTreeMap::new(),
        reasoning_format: "auto".to_string(),
    };
    lim.default_sampling.temp = 1.0;
    let body = unsafe { slice_from_raw(body_p, body_n) };
    let b = match parse_request_object(body, lim.max_ctx) {
        Ok(v) => v,
        Err(e) => {
            e.emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    };
    let ignored = match vet_keys(&b, Endpoint::from_i32(ep), native) {
        Ok(ig) => ig,
        Err((rc, e)) => {
            e.emit(err_cb, err_ctx);
            return rc;
        }
    };
    if !ignored.is_empty() {
        let msg = format!("request fields ignored: {ignored}");
        emit_bytes(dbg_cb, dbg_ctx, msg.as_bytes());
    }
    let mut r = ParsedRequestBase::default();
    if let Err(e) = read_return_tokens(&b, native) {
        e.emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    }
    if let Err((rc, e)) = parse_sampling(&b, &lim, &mut r) {
        e.emit(err_cb, err_ctx);
        return rc;
    }
    RAD_OK
}

#[repr(C)]
pub struct RadRustOaiChatPreOut {
    pub base: RadRustOaiParsedBase,
    pub n_messages: i32,
    pub n_tools: i32,
    pub tools_present: bool,
    pub legacy_functions: bool,
    pub parallel_tool_calls: bool,
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    pub thinking_budget: i64,
}

/// Tag values for `str_cb` in `rad_rust_oai_parse_chat_pre`:
/// 0: id, 1: model, 2: system_fingerprint, 3: session_label, 4: grammar, 5: schema_json,
/// 6: dry_seq_breaker, 7: stop, 8: control_vector_name, 9: control_vector_name2,
/// 10: continued, 11: last_user, 12: messages_json, 13: tools_json, 14: tool_choice,
/// 15: tool_name, 16: continue_final, 17: reasoning_format, 18: thinking_budget_named,
/// 19: debug_msg
#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_parse_chat_pre(
    body_p: *const u8,
    body_n: usize,
    lim_raw: *const RadRustOaiLimits,
    has_chat: bool,
    allow_img: bool,
    allow_vid: bool,
    allow_aud: bool,
    out_meta: *mut RadRustOaiChatPreOut,
    str_cb: Option<StrCb>,
    str_ctx: *mut c_void,
    kw_cb: Option<KvCb>,
    kw_ctx: *mut c_void,
    media_cb: Option<MediaCb>,
    media_ctx: *mut c_void,
    wl_cb: Option<extern "C" fn(*mut c_void, *const i32, usize)>,
    wl_ctx: *mut c_void,
    err_cb: Option<ErrorCb>,
    err_ctx: *mut c_void,
) -> i32 {
    if lim_raw.is_null() || out_meta.is_null() {
        return RAD_E_INVAL;
    }
    let lim = unsafe { limits_from_raw(&*lim_raw) };
    let body = unsafe { slice_from_raw(body_p, body_n) };
    let caps = MediaCaps {
        image: allow_img,
        video: allow_vid,
        audio: allow_aud,
    };
    match parse_chat_pre_template(body, &lim, has_chat, caps) {
        Ok(res) => {
            unsafe {
                *out_meta = RadRustOaiChatPreOut {
                    base: RadRustOaiParsedBase {
                        sampling: RadRustOaiSampling::from(&res.base.sp),
                        created: res.base.created,
                        n: res.base.n,
                        control_vector: res.base.control_vector,
                        max_tokens: res.base.max_tokens,
                        priority: res.base.priority,
                        image_mode: res.base.image_mode,
                        image_base_size: res.base.image_base_size,
                        image_size: res.base.image_size,
                        n_logprobs: res.base.n_logprobs,
                        stream: res.base.stream,
                        include_usage: res.base.include_usage,
                        timings_per_token: res.base.timings_per_token,
                        return_progress: res.base.return_progress,
                        ignore_eos: res.base.ignore_eos,
                        return_tokens: res.base.return_tokens,
                        want_logprobs: res.base.want_logprobs,
                    },
                    n_messages: res.n_messages,
                    n_tools: res.n_tools,
                    tools_present: res.tools_present,
                    legacy_functions: res.legacy_functions,
                    parallel_tool_calls: res.parallel_tool_calls,
                    add_generation_prompt: res.add_generation_prompt,
                    enable_thinking: res.enable_thinking,
                    thinking_budget: res.thinking_budget,
                };
            }
            if let Some(f) = str_cb {
                let emit_s = |tag: i32, s: &str| {
                    if !s.is_empty() {
                        f(str_ctx, tag, s.as_ptr(), s.len());
                    }
                };
                emit_s(0, &res.base.id);
                emit_s(1, &res.base.model);
                emit_s(2, &res.base.system_fingerprint);
                emit_s(3, &res.base.session_label);
                emit_s(4, &res.base.sp.grammar);
                emit_s(5, &res.base.schema_json);
                for b in &res.base.sp.dry_seq_breakers {
                    f(str_ctx, 6, b.as_ptr(), b.len());
                }
                for st in &res.base.stop {
                    f(str_ctx, 7, st.as_ptr(), st.len());
                }
                emit_s(8, &res.base.control_vector_name);
                emit_s(9, &res.base.control_vector_name2);
                emit_s(10, &res.continued);
                emit_s(11, &res.last_user);
                emit_s(12, &res.messages_json);
                emit_s(13, &res.tools_json);
                emit_s(14, &res.tool_choice);
                emit_s(15, &res.tool_name);
                emit_s(16, &res.continue_final);
                emit_s(17, &res.reasoning_format);
                emit_s(18, &res.thinking_budget_named);
                for dbg in &res.base.debug_msgs {
                    emit_s(19, dbg);
                }
            }
            if let Some(f) = kw_cb {
                for (k, v) in &res.template_kwargs {
                    f(kw_ctx, k.as_ptr(), k.len(), v.as_ptr(), v.len());
                }
            }
            if let Some(f) = media_cb {
                for (kind, bytes) in &res.media {
                    let k = match kind {
                        MediaKind::Image => 0,
                        MediaKind::Video => 1,
                        MediaKind::Audio => 2,
                    };
                    f(media_ctx, k, bytes.as_ptr(), bytes.len());
                }
            }
            if let Some(f) = wl_cb {
                if !res.base.sp.ngram_whitelist.is_empty() {
                    f(
                        wl_ctx,
                        res.base.sp.ngram_whitelist.as_ptr(),
                        res.base.sp.ngram_whitelist.len(),
                    );
                }
            }
            RAD_OK
        }
        Err((rc, e)) => {
            e.emit(err_cb, err_ctx);
            rc
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_clamp_max_tokens(
    n_prompt: usize,
    lim_raw: *const RadRustOaiLimits,
    field_p: *const u8,
    field_n: usize,
    io_max_tokens: *mut i32,
    err_cb: Option<ErrorCb>,
    err_ctx: *mut c_void,
    dbg_cb: Option<BytesCb>,
    dbg_ctx: *mut c_void,
) -> i32 {
    if lim_raw.is_null() || io_max_tokens.is_null() {
        return RAD_E_INVAL;
    }
    let lim = unsafe { limits_from_raw(&*lim_raw) };
    let field = unsafe { str_from_raw(field_p, field_n) };
    let mut mt = unsafe { *io_max_tokens };
    match clamp_max_tokens(n_prompt, &lim, field, &mut mt) {
        Ok(dbg) => {
            unsafe { *io_max_tokens = mt };
            if let Some(msg) = dbg {
                emit_bytes(dbg_cb, dbg_ctx, msg.as_bytes());
            }
            RAD_OK
        }
        Err((rc, e)) => {
            e.emit(err_cb, err_ctx);
            rc
        }
    }
}

#[repr(C)]
pub struct RadRustOaiCompletionPreOut {
    pub base: RadRustOaiParsedBase,
    pub echo: bool,
}

/// Tag values for `prompt_cb`:
/// 0 = full text prompt, 1 = full token ids prompt, 2 = mixed text segment, 3 = mixed id, 4 = end mixed prompt
#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_parse_completion_pre(
    body_p: *const u8,
    body_n: usize,
    lim_raw: *const RadRustOaiLimits,
    native: bool,
    out_meta: *mut RadRustOaiCompletionPreOut,
    str_cb: Option<StrCb>,
    str_ctx: *mut c_void,
    prompt_cb: Option<PromptItemCb>,
    prompt_ctx: *mut c_void,
    wl_cb: Option<extern "C" fn(*mut c_void, *const i32, usize)>,
    wl_ctx: *mut c_void,
    err_cb: Option<ErrorCb>,
    err_ctx: *mut c_void,
) -> i32 {
    if lim_raw.is_null() || out_meta.is_null() {
        return RAD_E_INVAL;
    }
    let lim = unsafe { limits_from_raw(&*lim_raw) };
    let body = unsafe { slice_from_raw(body_p, body_n) };
    match parse_completion_pre(body, &lim, native) {
        Ok(res) => {
            unsafe {
                *out_meta = RadRustOaiCompletionPreOut {
                    base: RadRustOaiParsedBase {
                        sampling: RadRustOaiSampling::from(&res.base.sp),
                        created: res.base.created,
                        n: res.base.n,
                        control_vector: res.base.control_vector,
                        max_tokens: res.base.max_tokens,
                        priority: res.base.priority,
                        image_mode: res.base.image_mode,
                        image_base_size: res.base.image_base_size,
                        image_size: res.base.image_size,
                        n_logprobs: res.base.n_logprobs,
                        stream: res.base.stream,
                        include_usage: res.base.include_usage,
                        timings_per_token: res.base.timings_per_token,
                        return_progress: res.base.return_progress,
                        ignore_eos: res.base.ignore_eos,
                        return_tokens: res.base.return_tokens,
                        want_logprobs: res.base.want_logprobs,
                    },
                    echo: res.echo,
                };
            }
            if let Some(f) = str_cb {
                let emit_s = |tag: i32, s: &str| {
                    if !s.is_empty() {
                        f(str_ctx, tag, s.as_ptr(), s.len());
                    }
                };
                emit_s(0, &res.base.id);
                emit_s(1, &res.base.model);
                emit_s(2, &res.base.system_fingerprint);
                emit_s(3, &res.base.session_label);
                emit_s(4, &res.base.sp.grammar);
                emit_s(5, &res.base.schema_json);
                for b in &res.base.sp.dry_seq_breakers {
                    f(str_ctx, 6, b.as_ptr(), b.len());
                }
                for st in &res.base.stop {
                    f(str_ctx, 7, st.as_ptr(), st.len());
                }
                emit_s(8, &res.base.control_vector_name);
                emit_s(9, &res.base.control_vector_name2);
                emit_s(18, &res.grammar_param);
                for pt in &res.preserved_tokens {
                    f(str_ctx, 20, pt.as_ptr(), pt.len());
                }
                for dbg in &res.base.debug_msgs {
                    emit_s(19, dbg);
                }
            }
            if let Some(pf) = prompt_cb {
                for item in &res.prompts {
                    match item {
                        CompletionPromptItem::Text(s) => {
                            pf(prompt_ctx, 0, s.as_ptr(), s.len(), core::ptr::null(), 0);
                        }
                        CompletionPromptItem::Ids(ids) => {
                            pf(prompt_ctx, 1, core::ptr::null(), 0, ids.as_ptr(), ids.len());
                        }
                        CompletionPromptItem::Mixed(segs) => {
                            for seg in segs {
                                match seg {
                                    MixedSeg::Text(s) => {
                                        pf(prompt_ctx, 2, s.as_ptr(), s.len(), core::ptr::null(), 0);
                                    }
                                    MixedSeg::Id(id) => {
                                        pf(prompt_ctx, 3, core::ptr::null(), 0, id as *const i32, 1);
                                    }
                                }
                            }
                            pf(prompt_ctx, 4, core::ptr::null(), 0, core::ptr::null(), 0);
                        }
                    }
                }
            }
            if let Some(f) = wl_cb {
                if !res.base.sp.ngram_whitelist.is_empty() {
                    f(
                        wl_ctx,
                        res.base.sp.ngram_whitelist.as_ptr(),
                        res.base.sp.ngram_whitelist.len(),
                    );
                }
            }
            RAD_OK
        }
        Err((rc, e)) => {
            e.emit(err_cb, err_ctx);
            rc
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_classify_probs(
    problem_type_p: *const u8,
    problem_type_n: usize,
    use_activation: bool,
    ptr: *mut f32,
    len: usize,
) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let pt = unsafe { str_from_raw(problem_type_p, problem_type_n) };
    let v = unsafe { slice::from_raw_parts_mut(ptr, len) };
    classify_probs(pt, use_activation, v);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_calls_complete(
    open_call: bool,
    names: *const RadRustStrSlice,
    args: *const RadRustStrSlice,
    count: usize,
) -> bool {
    if count == 0 || names.is_null() || args.is_null() {
        return false;
    }
    let ns = unsafe { slice::from_raw_parts(names, count) };
    let ag = unsafe { slice::from_raw_parts(args, count) };
    let pairs: Vec<(&str, &str)> = ns
        .iter()
        .zip(ag.iter())
        .map(|(n, a)| (unsafe { str_from_raw(n.ptr, n.len) }, unsafe { str_from_raw(a.ptr, a.len) }))
        .collect();
    calls_complete(open_call, &pairs)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_adjusted_finish(
    finish: i32,
    open_call: bool,
    names: *const RadRustStrSlice,
    args: *const RadRustStrSlice,
    count: usize,
) -> i32 {
    if finish != 1 && finish != 2 {
        return finish;
    }
    if count == 0 || names.is_null() || args.is_null() {
        return finish;
    }
    let ns = unsafe { slice::from_raw_parts(names, count) };
    let ag = unsafe { slice::from_raw_parts(args, count) };
    let pairs: Vec<(&str, &str)> = ns
        .iter()
        .zip(ag.iter())
        .map(|(n, a)| (unsafe { str_from_raw(n.ptr, n.len) }, unsafe { str_from_raw(a.ptr, a.len) }))
        .collect();
    adjusted_finish(finish, open_call, &pairs)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_timings_json(
    t: *const RadRustOaiTimings,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    if t.is_null() {
        return;
    }
    let mut out = String::new();
    append_timings_json(&mut out, &TimingsOut::from(unsafe { &*t }));
    emit_bytes(cb, ctx, out.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_logprobs_content(
    e: *const RadRustOaiLogprobEntry,
    n: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let entries = unsafe { logprobs_from_raw(e, n) };
    let s = logprobs_content_str(&entries);
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_logprobs_legacy(
    e: *const RadRustOaiLogprobEntry,
    n: usize,
    offset: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let entries = unsafe { logprobs_from_raw(e, n) };
    let mut out = String::new();
    append_logprobs_legacy(&mut out, &entries, offset);
    emit_bytes(cb, ctx, out.as_bytes());
}

unsafe fn choices_from_raw<'a>(choices: *const RadRustOaiChoice, n: usize) -> Vec<ChoiceOutRef<'a>> {
    if choices.is_null() || n == 0 {
        return Vec::new();
    }
    unsafe { slice::from_raw_parts(choices, n) }
        .iter()
        .map(|c| {
            let tool_calls = if c.tool_calls.is_null() || c.tool_calls_n == 0 {
                Vec::new()
            } else {
                unsafe { slice::from_raw_parts(c.tool_calls, c.tool_calls_n) }
                    .iter()
                    .map(|tc| {
                        (
                            unsafe { str_from_raw(tc.id.ptr, tc.id.len) },
                            unsafe { str_from_raw(tc.name.ptr, tc.name.len) },
                            unsafe { str_from_raw(tc.arguments.ptr, tc.arguments.len) },
                        )
                    })
                    .collect()
            };
            ChoiceOutRef {
                index: c.index,
                text: unsafe { str_from_raw(c.text.ptr, c.text.len) },
                content: unsafe { str_from_raw(c.content.ptr, c.content.len) },
                reasoning: unsafe { str_from_raw(c.reasoning.ptr, c.reasoning.len) },
                tool_calls,
                finish: c.finish,
                logprobs: unsafe { logprobs_from_raw(c.logprobs, c.logprobs_n) },
                tokens: if c.tokens.is_null() || c.tokens_n == 0 {
                    &[]
                } else {
                    unsafe { slice::from_raw_parts(c.tokens, c.tokens_n) }
                },
            }
        })
        .collect()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_completion_body(
    id: RadRustStrSlice,
    created: i64,
    model: RadRustStrSlice,
    fp: RadRustStrSlice,
    legacy_functions: bool,
    want_logprobs: bool,
    return_tokens: bool,
    choices: *const RadRustOaiChoice,
    choices_n: usize,
    usage: *const RadRustOaiUsage,
    timings: *const RadRustOaiTimings,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let ch = unsafe { choices_from_raw(choices, choices_n) };
    let u = if usage.is_null() {
        UsageOut::default()
    } else {
        UsageOut::from(unsafe { &*usage })
    };
    let t = if timings.is_null() {
        TimingsOut::default()
    } else {
        TimingsOut::from(unsafe { &*timings })
    };
    let s = chat_completion_body(
        unsafe { str_from_raw(id.ptr, id.len) },
        created,
        unsafe { str_from_raw(model.ptr, model.len) },
        unsafe { str_from_raw(fp.ptr, fp.len) },
        legacy_functions,
        want_logprobs,
        return_tokens,
        &ch,
        &u,
        &t,
    );
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_text_completion_body(
    id: RadRustStrSlice,
    created: i64,
    model: RadRustStrSlice,
    fp: RadRustStrSlice,
    want_logprobs: bool,
    return_tokens: bool,
    choices: *const RadRustOaiChoice,
    choices_n: usize,
    usage: *const RadRustOaiUsage,
    timings: *const RadRustOaiTimings,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let ch = unsafe { choices_from_raw(choices, choices_n) };
    let u = if usage.is_null() {
        UsageOut::default()
    } else {
        UsageOut::from(unsafe { &*usage })
    };
    let t = if timings.is_null() {
        TimingsOut::default()
    } else {
        TimingsOut::from(unsafe { &*timings })
    };
    let s = text_completion_body(
        unsafe { str_from_raw(id.ptr, id.len) },
        created,
        unsafe { str_from_raw(model.ptr, model.len) },
        unsafe { str_from_raw(fp.ptr, fp.len) },
        want_logprobs,
        return_tokens,
        &ch,
        &u,
        &t,
    );
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_embeddings_body(
    model: RadRustStrSlice,
    base64_embeddings: bool,
    vec_ptrs: *const *const f32,
    vec_lens: *const usize,
    n_vecs: usize,
    prompt_tokens: i64,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut vecs: Vec<&[f32]> = Vec::with_capacity(n_vecs);
    if !vec_ptrs.is_null() && !vec_lens.is_null() {
        let ptrs = unsafe { slice::from_raw_parts(vec_ptrs, n_vecs) };
        let lens = unsafe { slice::from_raw_parts(vec_lens, n_vecs) };
        for (&p, &l) in ptrs.iter().zip(lens.iter()) {
            if p.is_null() || l == 0 {
                vecs.push(&[]);
            } else {
                vecs.push(unsafe { slice::from_raw_parts(p, l) });
            }
        }
    }
    let s = embeddings_body(
        unsafe { str_from_raw(model.ptr, model.len) },
        base64_embeddings,
        &vecs,
        prompt_tokens,
    );
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_classify_body(
    id: RadRustStrSlice,
    created: i64,
    model: RadRustStrSlice,
    labels: *const RadRustStrSlice,
    n_labels: usize,
    prob_ptrs: *const *const f32,
    prob_lens: *const usize,
    n_probs: usize,
    prompt_tokens: i64,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let lbls: Vec<&str> = if labels.is_null() || n_labels == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(labels, n_labels) }
            .iter()
            .map(|s| unsafe { str_from_raw(s.ptr, s.len) })
            .collect()
    };
    let mut probs: Vec<&[f32]> = Vec::with_capacity(n_probs);
    if !prob_ptrs.is_null() && !prob_lens.is_null() {
        let ptrs = unsafe { slice::from_raw_parts(prob_ptrs, n_probs) };
        let lens = unsafe { slice::from_raw_parts(prob_lens, n_probs) };
        for (&p, &l) in ptrs.iter().zip(lens.iter()) {
            if p.is_null() || l == 0 {
                probs.push(&[]);
            } else {
                probs.push(unsafe { slice::from_raw_parts(p, l) });
            }
        }
    }
    let s = classify_body(
        unsafe { str_from_raw(id.ptr, id.len) },
        created,
        unsafe { str_from_raw(model.ptr, model.len) },
        &lbls,
        &probs,
        prompt_tokens,
    );
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_rerank_body(
    id: RadRustStrSlice,
    model: RadRustStrSlice,
    top_n: i64,
    return_documents: bool,
    docs_json: *const RadRustStrSlice,
    n_docs: usize,
    scores: *const f32,
    n_scores: usize,
    prompt_tokens: i64,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let docs: Vec<&str> = if docs_json.is_null() || n_docs == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(docs_json, n_docs) }
            .iter()
            .map(|s| unsafe { str_from_raw(s.ptr, s.len) })
            .collect()
    };
    let sc = if scores.is_null() || n_scores == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(scores, n_scores) }
    };
    let s = rerank_body(
        unsafe { str_from_raw(id.ptr, id.len) },
        unsafe { str_from_raw(model.ptr, model.len) },
        top_n,
        return_documents,
        &docs,
        sc,
        prompt_tokens,
    );
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_models_body(
    cards: *const RadRustOaiModelCard,
    n_cards: usize,
    single_object: bool,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    if cards.is_null() && n_cards > 0 {
        return;
    }
    let slice_cards = if n_cards == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(cards, n_cards) }
    };
    let refs: Vec<ModelCardRef<'_>> = slice_cards
        .iter()
        .map(|c| ModelCardRef {
            id: unsafe { str_from_raw(c.id.ptr, c.id.len) },
            created: c.created,
            max_model_len: c.max_model_len,
            root: unsafe { str_from_raw(c.root.ptr, c.root.len) },
            capabilities: unsafe { str_from_raw(c.capabilities.ptr, c.capabilities.len) },
            parent: unsafe { str_from_raw(c.parent.ptr, c.parent.len) },
        })
        .collect();
    let s = if single_object && !refs.is_empty() {
        model_body(&refs[0])
    } else {
        models_body(&refs)
    };
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_usage_chunk(
    id: RadRustStrSlice,
    created: i64,
    model: RadRustStrSlice,
    fp: RadRustStrSlice,
    object: RadRustStrSlice,
    usage: *const RadRustOaiUsage,
    timings: *const RadRustOaiTimings,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let u = if usage.is_null() {
        UsageOut::default()
    } else {
        UsageOut::from(unsafe { &*usage })
    };
    let t = if timings.is_null() {
        TimingsOut::default()
    } else {
        TimingsOut::from(unsafe { &*timings })
    };
    let s = usage_chunk(
        unsafe { str_from_raw(id.ptr, id.len) },
        created,
        unsafe { str_from_raw(model.ptr, model.len) },
        unsafe { str_from_raw(fp.ptr, fp.len) },
        unsafe { str_from_raw(object.ptr, object.len) },
        &u,
        &t,
    );
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_sse_event(
    json_p: *const u8,
    json_n: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let s = sse_event(unsafe { str_from_raw(json_p, json_n) });
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_new(
    id: RadRustStrSlice,
    model: RadRustStrSlice,
    fp: RadRustStrSlice,
    created: i64,
    index: i32,
    legacy: bool,
) -> *mut ChatDeltaState {
    Box::into_raw(Box::new(ChatDeltaState::new(
        unsafe { str_from_raw(id.ptr, id.len) },
        unsafe { str_from_raw(model.ptr, model.len) },
        unsafe { str_from_raw(fp.ptr, fp.len) },
        created,
        index,
        legacy,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_free(st: *mut ChatDeltaState) {
    if !st.is_null() {
        drop(unsafe { Box::from_raw(st) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_started(
    st: *mut ChatDeltaState,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    if st.is_null() {
        return;
    }
    let s = unsafe { &mut *st }.started();
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_set_timings(
    st: *mut ChatDeltaState,
    t: *const RadRustOaiTimings,
) {
    if st.is_null() || t.is_null() {
        return;
    }
    unsafe { &mut *st }.set_timings(&TimingsOut::from(unsafe { &*t }));
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_add_logprobs(
    st: *mut ChatDeltaState,
    p: *const u8,
    n: usize,
) {
    if st.is_null() {
        return;
    }
    unsafe { &mut *st }.add_logprobs(unsafe { str_from_raw(p, n) });
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_add_token_ids(
    st: *mut ChatDeltaState,
    ids: *const i32,
    n: usize,
) {
    if st.is_null() || ids.is_null() || n == 0 {
        return;
    }
    unsafe { &mut *st }.add_token_ids(unsafe { slice::from_raw_parts(ids, n) });
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_emit_one(
    st: *mut ChatDeltaState,
    kind: u8,
    call_idx: u32,
    text: RadRustStrSlice,
    call_id: RadRustStrSlice,
    call_name: RadRustStrSlice,
    n_calls_before_if_begin: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    if st.is_null() {
        return;
    }
    let s = unsafe { &mut *st }.emit_one(
        kind,
        call_idx,
        unsafe { str_from_raw(text.ptr, text.len) },
        unsafe { str_from_raw(call_id.ptr, call_id.len) },
        unsafe { str_from_raw(call_name.ptr, call_name.len) },
        n_calls_before_if_begin,
    );
    emit_bytes(cb, ctx, s.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_final(
    st: *mut ChatDeltaState,
    finish_reason: RadRustStrSlice,
    t: *const RadRustOaiTimings,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    if st.is_null() {
        return;
    }
    let timings = if t.is_null() {
        TimingsOut::default()
    } else {
        TimingsOut::from(unsafe { &*t })
    };
    let s = unsafe { &mut *st }.final_chunk(
        unsafe { str_from_raw(finish_reason.ptr, finish_reason.len) },
        &timings,
    );
    emit_bytes(cb, ctx, s.as_bytes());
}

thread_local! {
    static CHAT_DELTA_SCRATCH: RefCell<String> = RefCell::new(String::with_capacity(1024));
}

#[inline]
fn with_sse_scratch(f: impl FnOnce(&mut String)) -> () {
    CHAT_DELTA_SCRATCH.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
            f(&mut buf);
        } else {
            let mut buf = String::with_capacity(512);
            f(&mut buf);
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_head(
    id: RadRustStrSlice,
    model: RadRustStrSlice,
    fp: RadRustStrSlice,
    created: i64,
    index: i32,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    with_sse_scratch(|buf| {
        append_chat_delta_head(
            buf,
            unsafe { str_from_raw(id.ptr, id.len) },
            unsafe { str_from_raw(model.ptr, model.len) },
            unsafe { str_from_raw(fp.ptr, fp.len) },
            created,
            index,
        );
        emit_bytes(cb, ctx, buf.as_bytes());
    });
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_started_with_head(
    head: RadRustStrSlice,
    io_role_sent: *mut bool,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut role_sent = !io_role_sent.is_null() && unsafe { *io_role_sent };
    let head_s = unsafe { str_from_raw(head.ptr, head.len) };
    with_sse_scratch(|buf| {
        append_chat_delta_open_role(buf, head_s, &mut role_sent);
        if !io_role_sent.is_null() {
            unsafe { *io_role_sent = role_sent };
        }
        emit_bytes(cb, ctx, buf.as_bytes());
    });
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_emit_with_head(
    head: RadRustStrSlice,
    legacy: bool,
    io_role_sent: *mut bool,
    timings_json_s: RadRustStrSlice,
    lp_s: RadRustStrSlice,
    ids_s: RadRustStrSlice,
    out_clear_lp_ids: *mut bool,
    kind: u8,
    call_idx: u32,
    text: RadRustStrSlice,
    call_id: RadRustStrSlice,
    call_name: RadRustStrSlice,
    n_calls_before_if_begin: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut role_sent = !io_role_sent.is_null() && unsafe { *io_role_sent };
    let head_s = unsafe { str_from_raw(head.ptr, head.len) };
    let timings_s = unsafe { str_from_raw(timings_json_s.ptr, timings_json_s.len) };
    let lp = unsafe { str_from_raw(lp_s.ptr, lp_s.len) };
    let ids = unsafe { str_from_raw(ids_s.ptr, ids_s.len) };
    let text_s = unsafe { str_from_raw(text.ptr, text.len) };
    let cid_s = unsafe { str_from_raw(call_id.ptr, call_id.len) };
    let cname_s = unsafe { str_from_raw(call_name.ptr, call_name.len) };

    with_sse_scratch(|buf| {
        let emitted = append_chat_delta_emit_into(
            buf,
            head_s,
            legacy,
            &mut role_sent,
            timings_s,
            lp,
            ids,
            kind,
            call_idx,
            text_s,
            cid_s,
            cname_s,
            n_calls_before_if_begin,
        );
        if !io_role_sent.is_null() {
            unsafe { *io_role_sent = role_sent };
        }
        if !out_clear_lp_ids.is_null() {
            unsafe { *out_clear_lp_ids = emitted };
        }
        emit_bytes(cb, ctx, buf.as_bytes());
    });
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_final_with_head(
    head: RadRustStrSlice,
    io_role_sent: *mut bool,
    lp_s: RadRustStrSlice,
    ids_s: RadRustStrSlice,
    finish_reason: RadRustStrSlice,
    t: *const RadRustOaiTimings,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut role_sent = !io_role_sent.is_null() && unsafe { *io_role_sent };
    let head_s = unsafe { str_from_raw(head.ptr, head.len) };
    let lp = unsafe { str_from_raw(lp_s.ptr, lp_s.len) };
    let ids = unsafe { str_from_raw(ids_s.ptr, ids_s.len) };
    let fr = unsafe { str_from_raw(finish_reason.ptr, finish_reason.len) };
    let timings = if t.is_null() {
        TimingsOut::default()
    } else {
        TimingsOut::from(unsafe { &*t })
    };
    with_sse_scratch(|buf| {
        append_chat_delta_final_into(buf, head_s, &mut role_sent, lp, ids, fr, &timings);
        if !io_role_sent.is_null() {
            unsafe { *io_role_sent = role_sent };
        }
        emit_bytes(cb, ctx, buf.as_bytes());
    });
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_started_stateless(
    id: RadRustStrSlice,
    model: RadRustStrSlice,
    fp: RadRustStrSlice,
    created: i64,
    index: i32,
    io_role_sent: *mut bool,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut role_sent = !io_role_sent.is_null() && unsafe { *io_role_sent };
    with_sse_scratch(|buf| {
        let mut head = String::with_capacity(128);
        append_chat_delta_head(
            &mut head,
            unsafe { str_from_raw(id.ptr, id.len) },
            unsafe { str_from_raw(model.ptr, model.len) },
            unsafe { str_from_raw(fp.ptr, fp.len) },
            created,
            index,
        );
        append_chat_delta_open_role(buf, &head, &mut role_sent);
        if !io_role_sent.is_null() {
            unsafe { *io_role_sent = role_sent };
        }
        emit_bytes(cb, ctx, buf.as_bytes());
    });
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_emit_stateless(
    id: RadRustStrSlice,
    model: RadRustStrSlice,
    fp: RadRustStrSlice,
    created: i64,
    index: i32,
    legacy: bool,
    io_role_sent: *mut bool,
    timings_json_s: RadRustStrSlice,
    lp_s: RadRustStrSlice,
    ids_s: RadRustStrSlice,
    out_clear_lp_ids: *mut bool,
    kind: u8,
    call_idx: u32,
    text: RadRustStrSlice,
    call_id: RadRustStrSlice,
    call_name: RadRustStrSlice,
    n_calls_before_if_begin: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut head = String::with_capacity(128);
    append_chat_delta_head(
        &mut head,
        unsafe { str_from_raw(id.ptr, id.len) },
        unsafe { str_from_raw(model.ptr, model.len) },
        unsafe { str_from_raw(fp.ptr, fp.len) },
        created,
        index,
    );
    unsafe {
        rad_rust_oai_chat_delta_emit_with_head(
            RadRustStrSlice { ptr: head.as_ptr(), len: head.len() },
            legacy,
            io_role_sent,
            timings_json_s,
            lp_s,
            ids_s,
            out_clear_lp_ids,
            kind,
            call_idx,
            text,
            call_id,
            call_name,
            n_calls_before_if_begin,
            cb,
            ctx,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_chat_delta_final_stateless(
    id: RadRustStrSlice,
    model: RadRustStrSlice,
    fp: RadRustStrSlice,
    created: i64,
    index: i32,
    io_role_sent: *mut bool,
    lp_s: RadRustStrSlice,
    ids_s: RadRustStrSlice,
    finish_reason: RadRustStrSlice,
    t: *const RadRustOaiTimings,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut head = String::with_capacity(128);
    append_chat_delta_head(
        &mut head,
        unsafe { str_from_raw(id.ptr, id.len) },
        unsafe { str_from_raw(model.ptr, model.len) },
        unsafe { str_from_raw(fp.ptr, fp.len) },
        created,
        index,
    );
    unsafe {
        rad_rust_oai_chat_delta_final_with_head(
            RadRustStrSlice { ptr: head.as_ptr(), len: head.len() },
            io_role_sent,
            lp_s,
            ids_s,
            finish_reason,
            t,
            cb,
            ctx,
        );
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_oai_lora_acquire_status(status: i32) -> i32 {
    if status == RAD_E_NOTFOUND {
        404
    } else if status != RAD_E_INVAL {
        503
    } else {
        400
    }
}

/* ================================================================== embeddings / rerank / classify pre-parse */

#[repr(C)]
pub struct RadRustOaiEmbedPreOut {
    pub created: i64,
    pub dimensions: i64,
    pub image_tokens: i32,
    pub base64_embeddings: bool,
    pub is_messages: bool,
}

pub type PromptLookupCb = extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    Option<BytesCb>,
    *mut c_void,
) -> bool;

/// Tag values for `item_cb`:
/// - `0`: text input (`text_p/n`)
/// - `1`: token ids (`ids_p/n`)
/// - `2`: content parts rendered string (`text_p/n`) followed by `3` media items (`kind` in i32, bytes in `text_p/n`) and `4` end parts
/// - `5`: nemotron35 retrieval `messages` JSON (`text_p/n`)
/// - `6`: standard chat-embedding `messages` lowered JSON (`text_p/n`), followed by `3` media items and `4` end
pub type EmbedItemCb = extern "C" fn(
    *mut c_void,
    i32,
    *const u8,
    usize,
    *const i32,
    usize,
);

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_parse_embeddings_pre(
    body_p: *const u8,
    body_n: usize,
    lim_raw: *const RadRustOaiLimits,
    default_prompt_p: *const u8,
    default_prompt_n: usize,
    has_embed: bool,
    has_msg_tpl: bool,
    nemotron35: bool,
    allow_img: bool,
    allow_vid: bool,
    allow_aud: bool,
    lookup_cb: Option<PromptLookupCb>,
    lookup_ctx: *mut c_void,
    out_meta: *mut RadRustOaiEmbedPreOut,
    str_cb: Option<StrCb>,
    str_ctx: *mut c_void,
    item_cb: Option<EmbedItemCb>,
    item_ctx: *mut c_void,
    err_cb: Option<ErrorCb>,
    err_ctx: *mut c_void,
) -> i32 {
    if lim_raw.is_null() || out_meta.is_null() {
        return RAD_E_INVAL;
    }
    let lim = unsafe { limits_from_raw(&*lim_raw) };
    let body = unsafe { slice_from_raw(body_p, body_n) };
    let b = match parse_request_object(body, lim.max_ctx) {
        Ok(v) => v,
        Err(e) => {
            e.emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    };
    let ignored = match vet_keys(&b, Endpoint::Embedding, false) {
        Ok(ig) => ig,
        Err((rc, e)) => {
            e.emit(err_cb, err_ctx);
            return rc;
        }
    };
    let id = random_id("embd-");
    let created = unix_now();
    let model = match read_model(&b, &lim) {
        Ok(m) => m,
        Err(e) => {
            e.emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    };
    let mut enc = "float".to_string();
    if let Err(e) = opt_str(&b, "encoding_format", &mut enc, None) {
        e.emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    }
    if enc != "float" && enc != "base64" {
        ApiError::bad("encoding_format", "must be \"float\" or \"base64\"").emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    }
    let base64_embeddings = enc == "base64";
    let mut dimensions = 0i64;
    if let Some(dv) = b.get("dimensions").filter(|v| !v.is_null()) {
        let Some(d) = dv.as_i64_raw().filter(|&x| dv.is_integer() && x > 0) else {
            ApiError::bad("dimensions", "must be a positive integer").emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        };
        dimensions = d;
    }
    let mut image_tokens = 0i32;
    if let Some(iv) = b.get("image_tokens").filter(|v| !v.is_null()) {
        let n = iv
            .as_i64_raw()
            .filter(|_| iv.is_integer())
            .unwrap_or(0);
        if !matches!(n, 70 | 140 | 280 | 560 | 1120) {
            ApiError::bad("image_tokens", "must be one of 70, 140, 280, 560, 1120")
                .emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
        image_tokens = n as i32;
    }

    let prompt_named = b.get("prompt_name").is_some_and(|v| !v.is_null());
    let mut pname = String::new();
    if prompt_named {
        let Some(s) = b.get("prompt_name").and_then(|v| v.as_str()) else {
            ApiError::bad("prompt_name", "expected a string").emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        };
        pname = s.to_string();
    } else if has_embed {
        pname = unsafe { str_from_raw(default_prompt_p, default_prompt_n) }.to_string();
    }
    let mut prefix = String::new();
    if !pname.is_empty() {
        extern "C" fn collect_prefix(ctx: *mut c_void, p: *const u8, n: usize) {
            let s = unsafe { &mut *(ctx as *mut String) };
            s.push_str(unsafe { str_from_raw(p, n) });
        }
        let ok = if has_embed {
            lookup_cb.is_some_and(|f| {
                f(
                    lookup_ctx,
                    pname.as_ptr(),
                    pname.len(),
                    Some(collect_prefix),
                    (&mut prefix as *mut String) as *mut c_void,
                )
            })
        } else {
            false
        };
        if !ok {
            ApiError::bad(
                "prompt_name",
                &format!("this model states no prompt named \"{pname}\""),
            )
            .emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    }

    unsafe {
        *out_meta = RadRustOaiEmbedPreOut {
            created,
            dimensions,
            image_tokens,
            base64_embeddings,
            is_messages: b.get("messages").is_some_and(|v| !v.is_null()),
        };
    }
    if let Some(f) = str_cb {
        f(str_ctx, 0, id.as_ptr(), id.len());
        f(str_ctx, 1, model.as_ptr(), model.len());
        if !ignored.is_empty() {
            let dbg = format!("request fields ignored: {ignored}");
            f(str_ctx, 19, dbg.as_ptr(), dbg.len());
        }
    }

    let caps = MediaCaps {
        image: allow_img,
        video: allow_vid,
        audio: allow_aud,
    };

    let emit_retrieval = |content: JsonVal| {
        let mut msgs = Vec::new();
        if !prefix.is_empty() {
            msgs.push(JsonVal::Obj(vec![
                ("role".to_string(), JsonVal::Str("system".to_string())),
                ("content".to_string(), JsonVal::Str(prefix.clone())),
            ]));
        }
        msgs.push(JsonVal::Obj(vec![
            ("role".to_string(), JsonVal::Str("user".to_string())),
            ("content".to_string(), content),
        ]));
        let dumped = JsonVal::Arr(msgs).dump();
        if let Some(f) = item_cb {
            f(item_ctx, 5, dumped.as_ptr(), dumped.len(), core::ptr::null(), 0);
        }
    };

    if let Some(msgs_val) = b.get("messages").filter(|v| !v.is_null()) {
        if b.get("input").is_some_and(|v| !v.is_null()) {
            ApiError::bad("messages", "a request takes `input` or `messages`, not both")
                .emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
        if prompt_named {
            ApiError::bad(
                "prompt_name",
                "a `messages` input is rendered by the chat template and takes no prompt",
            )
            .emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
        if nemotron35 {
            let dumped = msgs_val.dump();
            if let Some(f) = item_cb {
                f(item_ctx, 5, dumped.as_ptr(), dumped.len(), core::ptr::null(), 0);
            }
            return RAD_OK;
        }
        if !has_msg_tpl {
            ApiError::bad("messages", "this model has no chat template to render messages with")
                .emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
        let mut msgs = msgs_val.clone();
        match lower_content_parts(&mut msgs, &lim, caps) {
            Ok(media) => {
                let dumped = msgs.dump();
                if let Some(f) = item_cb {
                    f(item_ctx, 6, dumped.as_ptr(), dumped.len(), core::ptr::null(), 0);
                    for (kind, bytes) in &media {
                        let k = match kind {
                            MediaKind::Image => 0,
                            MediaKind::Video => 1,
                            MediaKind::Audio => 2,
                        };
                        f(item_ctx, 3, bytes.as_ptr(), bytes.len(), &k as *const i32, 1);
                    }
                    f(item_ctx, 4, core::ptr::null(), 0, core::ptr::null(), 0);
                }
                return RAD_OK;
            }
            Err((rc, e)) => {
                e.emit(err_cb, err_ctx);
                return rc;
            }
        }
    }

    let Some(it) = b.get("input").filter(|v| !v.is_null()) else {
        ApiError::bad("input", "is required").emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    };

    let push_ids = |arr: &[JsonVal]| -> i32 {
        if prompt_named && !prefix.is_empty() {
            ApiError::bad(
                "prompt_name",
                "a prompt is text and cannot go in front of token ids",
            )
            .emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
        match token_ids_from_arr(arr, "input") {
            Ok(ids) => {
                if let Some(f) = item_cb {
                    f(item_ctx, 1, core::ptr::null(), 0, ids.as_ptr(), ids.len());
                }
                RAD_OK
            }
            Err(e) => {
                e.emit(err_cb, err_ctx);
                RAD_E_INVAL
            }
        }
    };

    let push_text = |s: &str| {
        if nemotron35 {
            emit_retrieval(JsonVal::Str(s.to_string()));
        } else {
            let full = format!("{prefix}{s}");
            if let Some(f) = item_cb {
                f(item_ctx, 0, full.as_ptr(), full.len(), core::ptr::null(), 0);
            }
        }
    };

    let push_parts = |parts: &[JsonVal]| -> i32 {
        if nemotron35 {
            emit_retrieval(JsonVal::Arr(parts.to_vec()));
            return RAD_OK;
        }
        let mut media = Vec::new();
        let mut rendered = prefix.clone();
        for part in parts {
            if part.as_obj().is_none() {
                ApiError::bad("input[]", "a content part must be an object").emit(err_cb, err_ctx);
                return RAD_E_INVAL;
            }
            let Some(typ) = part.get("type").and_then(|v| v.as_str()) else {
                ApiError::bad("input[].type", "expected a string").emit(err_cb, err_ctx);
                return RAD_E_INVAL;
            };
            if typ == "text" || typ == "input_text" || typ == "output_text" {
                let Some(t) = part.get("text").and_then(|v| v.as_str()) else {
                    ApiError::bad("input[].text", "expected a string").emit(err_cb, err_ctx);
                    return RAD_E_INVAL;
                };
                if t.contains(RAD_MEDIA_MARKER) {
                    ApiError::bad(
                        "input[].text",
                        &format!("contains \"{RAD_MEDIA_MARKER}\", which this server reserves for media"),
                    )
                    .emit(err_cb, err_ctx);
                    return RAD_E_INVAL;
                }
                rendered.push_str(t);
                continue;
            }
            match read_media_part(part, typ, "input[]", &lim, caps) {
                Ok(Some((kind, bytes))) => {
                    media.push((kind, bytes));
                    rendered.push_str(RAD_MEDIA_MARKER);
                }
                Ok(None) => {
                    ApiError::bad(
                        "input[].type",
                        &format!("unsupported content part type \"{typ}\""),
                    )
                    .emit(err_cb, err_ctx);
                    return RAD_E_INVAL;
                }
                Err((rc, e)) => {
                    e.emit(err_cb, err_ctx);
                    return rc;
                }
            }
        }
        if let Some(f) = item_cb {
            f(item_ctx, 2, rendered.as_ptr(), rendered.len(), core::ptr::null(), 0);
            for (kind, bytes) in &media {
                let k = match kind {
                    MediaKind::Image => 0,
                    MediaKind::Video => 1,
                    MediaKind::Audio => 2,
                };
                f(item_ctx, 3, bytes.as_ptr(), bytes.len(), &k as *const i32, 1);
            }
            f(item_ctx, 4, core::ptr::null(), 0, core::ptr::null(), 0);
        }
        RAD_OK
    };

    let is_parts = |v: &JsonVal| {
        v.as_arr()
            .is_some_and(|a| !a.is_empty() && a[0].as_obj().is_some())
    };

    if let Some(s) = it.as_str() {
        push_text(s);
    } else if let Some(arr) = it.as_arr() {
        if arr.is_empty() {
            ApiError::bad("input", "must not be empty").emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
        if arr[0].is_integer() {
            let rc = push_ids(arr);
            if rc < 0 {
                return rc;
            }
        } else if is_parts(it) {
            let rc = push_parts(arr);
            if rc < 0 {
                return rc;
            }
        } else {
            for el in arr {
                if let Some(s) = el.as_str() {
                    push_text(s);
                } else if is_parts(el) {
                    let rc = push_parts(el.as_arr().unwrap());
                    if rc < 0 {
                        return rc;
                    }
                } else if let Some(sub) = el.as_arr() {
                    let rc = push_ids(sub);
                    if rc < 0 {
                        return rc;
                    }
                } else {
                    ApiError::bad(
                        "input",
                        "expected strings, token arrays or arrays of content parts",
                    )
                    .emit(err_cb, err_ctx);
                    return RAD_E_INVAL;
                }
            }
        }
    } else {
        ApiError::bad("input", "expected a string or an array").emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    }

    RAD_OK
}

#[repr(C)]
pub struct RadRustOaiRerankPreOut {
    pub created: i64,
    pub top_n: i64,
    pub return_documents: bool,
}

/// Tag values for `doc_cb`:
/// - `0`: echo JSON (`p/n`)
/// - `1`: qwen3 prompt string (`p/n`)
/// - `2`: nemotron35 messages JSON (`p/n`)
#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_parse_rerank_pre(
    body_p: *const u8,
    body_n: usize,
    lim_raw: *const RadRustOaiLimits,
    qwen3: bool,
    out_meta: *mut RadRustOaiRerankPreOut,
    str_cb: Option<StrCb>,
    str_ctx: *mut c_void,
    doc_cb: Option<StrCb>,
    doc_ctx: *mut c_void,
    err_cb: Option<ErrorCb>,
    err_ctx: *mut c_void,
) -> i32 {
    if lim_raw.is_null() || out_meta.is_null() {
        return RAD_E_INVAL;
    }
    let lim = unsafe { limits_from_raw(&*lim_raw) };
    let body = unsafe { slice_from_raw(body_p, body_n) };
    let b = match parse_request_object(body, lim.max_ctx) {
        Ok(v) => v,
        Err(e) => {
            e.emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    };
    if let Some(obj) = b.as_obj() {
        for (k, _) in obj {
            if !matches!(
                k.as_str(),
                "model" | "query" | "documents" | "top_n" | "return_documents" | "use_activation"
            ) && !(qwen3 && k == "instruction")
            {
                ApiError::unsupported(
                    k,
                    "this reranker serves query, documents and top_n without truncation, instructions or activation",
                )
                .emit(err_cb, err_ctx);
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    let id = random_id("rerank-");
    let created = unix_now();
    let model = match read_model(&b, &lim) {
        Ok(m) => m,
        Err(e) => {
            e.emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    };
    let mut top_n = 0i64;
    let mut return_documents = true;
    let mut activation = false;
    if let Err(e) = opt_int(&b, "top_n", &mut top_n)
        .and_then(|()| opt_bool(&b, "return_documents", &mut return_documents))
        .and_then(|()| opt_bool(&b, "use_activation", &mut activation))
    {
        e.emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    }
    if activation {
        ApiError::unsupported("use_activation", "this model returns its native relevance score")
            .emit(err_cb, err_ctx);
        return RAD_E_UNSUPPORTED;
    }
    if top_n < 0 {
        ApiError::bad("top_n", "must be zero (all documents) or positive").emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    }
    let Some(query) = b.get("query").and_then(|v| v.as_str()) else {
        ApiError::bad("query", "expected a text string").emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    };
    let Some(docs) = b
        .get("documents")
        .and_then(|v| v.as_arr())
        .filter(|a| !a.is_empty() && a.len() <= i32::MAX as usize)
    else {
        ApiError::bad(
            "documents",
            "expected a nonempty array of strings or content objects",
        )
        .emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    };
    let mut instruction =
        "Given a web search query, retrieve relevant passages that answer the query".to_string();
    if qwen3 {
        if let Err(e) = opt_str(&b, "instruction", &mut instruction, None) {
            e.emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    }

    let mut pairs = Vec::with_capacity(docs.len());
    for doc in docs {
        let (content, echo) = if let Some(s) = doc.as_str() {
            (
                JsonVal::Str(s.to_string()),
                JsonVal::Obj(vec![("text".to_string(), JsonVal::Str(s.to_string()))]),
            )
        } else if let Some(obj) = doc.as_obj().filter(|o| o.len() == 1) {
            let _ = obj;
            let Some(carr) = doc.get("content").filter(|v| v.as_arr().is_some()) else {
                ApiError::bad(
                    "documents",
                    "each document must be a string or {content: [typed blocks]}",
                )
                .emit(err_cb, err_ctx);
                return RAD_E_INVAL;
            };
            (
                carr.clone(),
                JsonVal::Obj(vec![("multi_modal".to_string(), carr.clone())]),
            )
        } else {
            ApiError::bad(
                "documents",
                "each document must be a string or {content: [typed blocks]}",
            )
            .emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        };

        let echo_json = echo.dump();
        let prompt_or_msgs = if qwen3 {
            let Some(doc_s) = doc.as_str() else {
                ApiError::bad("documents", "Qwen3 reranking requires text strings")
                    .emit(err_cb, err_ctx);
                return RAD_E_INVAL;
            };
            format!(
                "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc_s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        } else {
            JsonVal::Arr(vec![
                JsonVal::Obj(vec![
                    ("role".to_string(), JsonVal::Str("query".to_string())),
                    ("content".to_string(), JsonVal::Str(query.to_string())),
                ]),
                JsonVal::Obj(vec![
                    ("role".to_string(), JsonVal::Str("document".to_string())),
                    ("content".to_string(), content),
                ]),
            ])
            .dump()
        };
        pairs.push((echo_json, prompt_or_msgs));
    }

    unsafe {
        *out_meta = RadRustOaiRerankPreOut {
            created,
            top_n,
            return_documents,
        };
    }
    if let Some(f) = str_cb {
        f(str_ctx, 0, id.as_ptr(), id.len());
        f(str_ctx, 1, model.as_ptr(), model.len());
    }
    if let Some(f) = doc_cb {
        let tag = if qwen3 { 1 } else { 2 };
        for (echo, pom) in &pairs {
            f(doc_ctx, 0, echo.as_ptr(), echo.len());
            f(doc_ctx, tag, pom.as_ptr(), pom.len());
        }
    }
    RAD_OK
}

#[repr(C)]
pub struct RadRustOaiClassifyPreOut {
    pub created: i64,
    pub use_activation: bool,
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_oai_parse_classify_pre(
    body_p: *const u8,
    body_n: usize,
    lim_raw: *const RadRustOaiLimits,
    n_vocab: i64,
    out_meta: *mut RadRustOaiClassifyPreOut,
    str_cb: Option<StrCb>,
    str_ctx: *mut c_void,
    item_cb: Option<EmbedItemCb>,
    item_ctx: *mut c_void,
    err_cb: Option<ErrorCb>,
    err_ctx: *mut c_void,
) -> i32 {
    if lim_raw.is_null() || out_meta.is_null() {
        return RAD_E_INVAL;
    }
    let lim = unsafe { limits_from_raw(&*lim_raw) };
    let body = unsafe { slice_from_raw(body_p, body_n) };
    let b = match parse_request_object(body, lim.max_ctx) {
        Ok(v) => v,
        Err(e) => {
            e.emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    };
    if let Some(obj) = b.as_obj() {
        for (k, v) in obj {
            if matches!(k.as_str(), "model" | "input" | "use_activation" | "user" | "request_id")
                || v.is_null()
            {
                continue;
            }
            if k == "truncate_prompt_tokens" {
                ApiError::unsupported(
                    k,
                    "this server never truncates a classification input; an input longer than the model's maximum is refused",
                )
                .emit(err_cb, err_ctx);
                return RAD_E_UNSUPPORTED;
            }
            if (k == "add_special_tokens" && v.as_bool() == Some(true))
                || (k == "priority" && v.is_integer() && v.as_i64_raw() == Some(0))
            {
                continue;
            }
            ApiError::unsupported(
                k,
                if k == "messages" {
                    "a classifier reads `input`, a string or a list of strings"
                } else {
                    "this classifier serves model, input and use_activation"
                },
            )
            .emit(err_cb, err_ctx);
            return RAD_E_UNSUPPORTED;
        }
    }

    let id = random_id("classify-");
    let created = unix_now();
    let model = match read_model(&b, &lim) {
        Ok(m) => m,
        Err(e) => {
            e.emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    };
    let mut use_activation = true;
    if let Err(e) = opt_bool(&b, "use_activation", &mut use_activation) {
        e.emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    }

    const K_FORMS: &str = "expected a string, a nonempty list of strings, a list of token ids or a nonempty list of them";
    let Some(it) = b.get("input").filter(|v| !v.is_null()) else {
        ApiError::bad("input", "is required").emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    };

    let items: Vec<&JsonVal> = if it.is_str()
        || it
            .as_arr()
            .is_some_and(|a| !a.is_empty() && a[0].is_integer())
    {
        vec![it]
    } else if let Some(arr) = it.as_arr().filter(|a| !a.is_empty()) {
        arr.iter().collect()
    } else {
        ApiError::bad("input", K_FORMS).emit(err_cb, err_ctx);
        return RAD_E_INVAL;
    };

    enum ClsItem {
        Text(String),
        Ids(Vec<i32>),
    }
    let mut parsed_items = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        if let Some(s) = item.as_str() {
            parsed_items.push(ClsItem::Text(s.to_string()));
        } else if let Some(arr) = item.as_arr().filter(|a| !a.is_empty()) {
            let ids = match token_ids_from_arr(arr, "input") {
                Ok(ids) => ids,
                Err(e) => {
                    e.emit(err_cb, err_ctx);
                    return RAD_E_INVAL;
                }
            };
            if n_vocab > 0 {
                for &tok in &ids {
                    if (tok as i64) >= n_vocab {
                        ApiError::bad(
                            "input",
                            &format!(
                                "input {i} holds token id {tok}, past the vocabulary's {n_vocab}"
                            ),
                        )
                        .emit(err_cb, err_ctx);
                        return RAD_E_INVAL;
                    }
                }
            }
            parsed_items.push(ClsItem::Ids(ids));
        } else {
            ApiError::bad("input", K_FORMS).emit(err_cb, err_ctx);
            return RAD_E_INVAL;
        }
    }

    unsafe {
        *out_meta = RadRustOaiClassifyPreOut {
            created,
            use_activation,
        };
    }
    if let Some(f) = str_cb {
        f(str_ctx, 0, id.as_ptr(), id.len());
        f(str_ctx, 1, model.as_ptr(), model.len());
    }
    if let Some(f) = item_cb {
        for item in &parsed_items {
            match item {
                ClsItem::Text(s) => f(item_ctx, 0, s.as_ptr(), s.len(), core::ptr::null(), 0),
                ClsItem::Ids(ids) => f(item_ctx, 1, core::ptr::null(), 0, ids.as_ptr(), ids.len()),
            }
        }
    }
    RAD_OK
}

/* ================================================================== tests */

#[cfg(test)]
mod tests {
    use super::*;

    fn test_limits() -> Limits {
        Limits {
            model_id: "m".to_string(),
            version: "2.0".to_string(),
            max_ctx: 4096,
            default_max_tokens: 0,
            max_tokens_cap: 0,
            max_n: 8,
            max_stops: 64,
            max_stop_bytes: 4096,
            allow_image: true,
            allow_video: false,
            allow_audio: true,
            supports_logprobs: true,
            control_vector_names: true,
            default_reasoning_effort: String::new(),
            reasoning_efforts: Vec::new(),
            template_off_efforts: Vec::new(),
            reasoning_effort_map: BTreeMap::new(),
            probe: false,
            default_thinking_budget: -1,
            default_sampling: SamplingState::default(),
            default_dry_breakers_set: false,
            default_template_kwargs: BTreeMap::new(),
            reasoning_format: "auto".to_string(),
        }
    }

    #[test]
    fn base64_roundtrip_and_data_url() {
        let payloads: &[&[u8]] = &[b"", b"a", b"ab", b"abc", b"hello world! 1234567890abcdef"];
        for p in payloads {
            let enc = base64_encode(p);
            let dec = base64_decode(enc.as_bytes()).unwrap();
            assert_eq!(dec, *p);
        }
        assert!(base64_decode(b"@@@").is_none());

        let url = format!("data:image/png;base64,{}", base64_encode(b"\x89PNG"));
        assert_eq!(
            decode_base64_or_data_url(&url, "img", true).unwrap(),
            b"\x89PNG"
        );
        assert!(decode_base64_or_data_url("https://evil.test/x.png", "img", true).is_err());
        assert!(decode_base64_or_data_url("data:image/png,abc", "img", true).is_err());
    }

    #[test]
    fn json_bounded_and_shortest_float() {
        let j = parse_json_bounded(b"\xef\xbb\xbf{\"a\":1,\"b\":[true,-5,18446744073709551616]}", 0)
            .unwrap();
        assert_eq!(j.get("a").unwrap().as_i32_exact().unwrap(), 1);
        assert!(parse_json_bounded(b"{\"a\":1e309}", 0).is_err());
        assert!(parse_json_bounded(b"{\"a\":\"\xed\xa0\x80\"}", 0).is_err());

        let mut s = String::new();
        for f in [0.1f32, 1.0f32, -2.5e-7f32, 3.4028235e38f32, -0.0f32, 0.0123f32] {
            if !s.is_empty() {
                s.push(',');
            }
            append_shortest_f32(&mut s, f);
        }
        assert_eq!(s, "0.1,1.0,-2.5e-07,3.4028235e+38,-0.0,0.0123");
    }

    #[test]
    fn sampler_validation_and_order() {
        assert!(sampler_value_ok("temperature", 0.7).is_ok());
        assert_eq!(
            sampler_value_ok("temperature", 2.5).unwrap_err(),
            "must be in [0, 2], got 2.5"
        );
        assert_eq!(
            sampler_value_ok("top_p", 0.0).unwrap_err(),
            "must be in (0, 1]"
        );
        assert!(sampler_value_ok("temperature", f64::NAN).is_err());

        let lim = test_limits();
        let body = br#"{"messages":[{"role":"user","content":"hi"}],"temperature":0.8,"top_p":0.9,"samplers":["top_p","temperature"]}"#;
        let parsed = parse_chat_pre_template(
            body,
            &lim,
            true,
            MediaCaps {
                image: true,
                video: false,
                audio: true,
            },
        )
        .unwrap();
        assert!(parsed.base.sp.temp_last);

        let bad_order = br#"{"messages":[{"role":"user","content":"hi"}],"temperature":0.8,"top_p":0.9,"min_p":0.1,"samplers":["top_p","temperature","min_p"]}"#;
        assert!(parse_chat_pre_template(bad_order, &lim, true, MediaCaps::default()).is_err());
    }

    #[test]
    fn key_vetting_and_legacy_normalization() {
        let lim = test_limits();
        let body = br#"{
            "messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","function_call":{"name":"f","arguments":"{}"}},
                {"role":"function","content":"42"}
            ],
            "functions":[{"name":"f","parameters":{"type":"object"}}],
            "function_call":{"name":"f"},
            "logit_bias":{}
        }"#;
        let res = parse_chat_pre_template(body, &lim, true, MediaCaps::default()).unwrap();
        assert!(res.legacy_functions);
        assert!(res.tools_present);
        assert_eq!(res.tool_choice, "required");
        assert_eq!(res.tool_name, "f");
        assert!(!res.parallel_tool_calls);
        assert!(res.messages_json.contains("\"role\":\"tool\""));
        assert!(res.messages_json.contains("\"tool_call_id\":\"call_0\""));

        let bad_bias = br#"{"messages":[{"role":"user","content":"hi"}],"logit_bias":{"1":5}}"#;
        let (rc, err) = parse_chat_pre_template(bad_bias, &lim, true, MediaCaps::default())
            .err()
            .unwrap();
        assert_eq!(rc, RAD_E_UNSUPPORTED);
        assert_eq!(err.param, "logit_bias");
        assert_eq!(err.code, "unsupported_parameter");
    }

    #[test]
    fn embeddings_and_chat_delta_sse() {
        let v1 = [0.1f32, 1.0f32];
        let v2 = [-0.5f32, 0.25f32];
        let body = embeddings_body("m", false, &[&v1, &v2], 8);
        assert!(body.contains("[0.1,1.0]"));
        assert!(body.contains("\"total_tokens\":8"));

        fn assert_sse_valid(sse: &str) {
            assert!(!sse.is_empty());
            for frame in sse.split("\n\n").filter(|s| !s.is_empty()) {
                let json_part = frame.strip_prefix("data: ").expect("missing data: prefix");
                assert!(
                    parse_json_bounded(json_part.as_bytes(), 0).is_ok(),
                    "invalid SSE JSON: {json_part}"
                );
            }
        }

        for legacy in [false, true] {
            let mut st = ChatDeltaState::new("chatcmpl-1", "m", "radiance-2.0", 100, 0, legacy);
            assert_sse_valid(&st.started());
            assert_sse_valid(&st.emit_one(0, 0, "think", "", "", 0));
            assert_sse_valid(&st.emit_one(1, 0, "hello", "", "", 0));
            assert_sse_valid(&st.emit_one(2, 0, "", "call_0", "bash", 0));
            assert_sse_valid(&st.emit_one(3, 0, "{\"cmd\":", "", "", 0));
            st.add_logprobs("{\"token\":\"hi\",\"logprob\":-0.1}");
            st.add_token_ids(&[42, 43]);
            st.set_timings(&TimingsOut {
                valid: true,
                prompt_n: 4,
                prompt_ms: 1.5,
                predicted_n: 2,
                predicted_ms: 2.0,
                ..TimingsOut::default()
            });
            let c_last = st.emit_one(1, 0, "!", "", "", 0);
            assert_sse_valid(&c_last);
            assert_sse_valid(&st.final_chunk("stop", &TimingsOut::default()));
            assert_sse_valid(&st.final_chunk(
                "tool_calls",
                &TimingsOut {
                    valid: true,
                    prompt_n: 4,
                    prompt_ms: 1.5,
                    predicted_n: 2,
                    predicted_ms: 2.0,
                    cache_n: 1,
                    ..TimingsOut::default()
                },
            ));
        }

        unsafe {
            extern "C" fn collect(ctx: *mut c_void, p: *const u8, n: usize) {
                let s = unsafe { &mut *(ctx as *mut Vec<u8>) };
                s.extend_from_slice(unsafe { slice::from_raw_parts(p, n) });
            }
            let mut head = Vec::new();
            let id = b"chatcmpl-fast";
            let model = b"m";
            let fp = b"fp";
            rad_rust_oai_chat_delta_head(
                RadRustStrSlice { ptr: id.as_ptr(), len: id.len() },
                RadRustStrSlice { ptr: model.as_ptr(), len: model.len() },
                RadRustStrSlice { ptr: fp.as_ptr(), len: fp.len() },
                1700000000,
                0,
                Some(collect),
                (&mut head as *mut Vec<u8>) as *mut c_void,
            );
            let head_sl = RadRustStrSlice { ptr: head.as_ptr(), len: head.len() };
            let mut role_sent = false;
            let mut clear_lp = false;
            let mut sse = Vec::new();
            let txt = b"hi";
            rad_rust_oai_chat_delta_emit_with_head(
                head_sl,
                false,
                &mut role_sent,
                RadRustStrSlice { ptr: core::ptr::null(), len: 0 },
                RadRustStrSlice { ptr: core::ptr::null(), len: 0 },
                RadRustStrSlice { ptr: core::ptr::null(), len: 0 },
                &mut clear_lp,
                1,
                0,
                RadRustStrSlice { ptr: txt.as_ptr(), len: txt.len() },
                RadRustStrSlice { ptr: core::ptr::null(), len: 0 },
                RadRustStrSlice { ptr: core::ptr::null(), len: 0 },
                0,
                Some(collect),
                (&mut sse as *mut Vec<u8>) as *mut c_void,
            );
            assert!(role_sent && clear_lp);
            let fr = b"stop";
            rad_rust_oai_chat_delta_final_with_head(
                RadRustStrSlice { ptr: head.as_ptr(), len: head.len() },
                &mut role_sent,
                RadRustStrSlice { ptr: core::ptr::null(), len: 0 },
                RadRustStrSlice { ptr: core::ptr::null(), len: 0 },
                RadRustStrSlice { ptr: fr.as_ptr(), len: fr.len() },
                core::ptr::null(),
                Some(collect),
                (&mut sse as *mut Vec<u8>) as *mut c_void,
            );
            assert_sse_valid(core::str::from_utf8(&sse).unwrap());
        }
    }

    #[test]
    fn deep_json_nesting_no_overflow() {
        let depth = 200_000usize;
        let mut deep = String::with_capacity(depth * 2 + 16);
        deep.extend(core::iter::repeat('[').take(depth));
        deep.push('1');
        deep.extend(core::iter::repeat(']').take(depth));

        assert!(json_text_too_deep(deep.as_bytes(), JSON_MAX_DEPTH as i32));
        let non_json = format!("got: {deep}");
        assert!(!json_text_too_deep(non_json.as_bytes(), JSON_MAX_DEPTH as i32));

        let body = format!("{{\"prompt\":\"x\",\"logit_bias\":{deep}}}");
        let err = parse_request_object(body.as_bytes(), 0).unwrap_err();
        assert!(err.message.contains("levels deep"));

        let mut v = JsonVal::Num(JsonNum::I64(1));
        for _ in 0..50_000 {
            v = JsonVal::Arr(vec![v]);
        }
        drop(v);
    }

    #[test]
    fn control_vector_tristate_and_slots() {
        let lim = test_limits();

        let omitted = br#"{"model":"uncensored","messages":[{"role":"user","content":"hi"}]}"#;
        let r0 = parse_chat_pre_template(omitted, &lim, true, MediaCaps::default()).unwrap();
        assert_eq!(r0.base.control_vector, -1);
        assert!(r0.base.control_vector_name.is_empty());

        let cmpl_omitted = br#"{"model":"uncensored","prompt":"hi"}"#;
        let c0 = parse_completion_pre(cmpl_omitted, &lim, false).unwrap();
        assert_eq!(c0.base.control_vector, -1);

        let null_cv = br#"{"messages":[{"role":"user","content":"hi"}],"control_vector":null}"#;
        let r_null = parse_chat_pre_template(null_cv, &lim, true, MediaCaps::default()).unwrap();
        assert_eq!(r_null.base.control_vector, -1);

        let off_cv = br#"{"messages":[{"role":"user","content":"hi"}],"control_vector":false}"#;
        let r_off = parse_chat_pre_template(off_cv, &lim, true, MediaCaps::default()).unwrap();
        assert_eq!(r_off.base.control_vector, 0);

        let on_cv = br#"{"messages":[{"role":"user","content":"hi"}],"control_vector":true}"#;
        let r_on = parse_chat_pre_template(on_cv, &lim, true, MediaCaps::default()).unwrap();
        assert_eq!(r_on.base.control_vector, 1);

        let slot_cv = br#"{"messages":[{"role":"user","content":"hi"}],"control_vector":"b"}"#;
        let r_slot = parse_chat_pre_template(slot_cv, &lim, true, MediaCaps::default()).unwrap();
        assert_eq!(r_slot.base.control_vector, 1);
        assert_eq!(r_slot.base.control_vector_name, "b");

        let pair_cv = br#"{"messages":[{"role":"user","content":"hi"}],"control_vector":["a","b"]}"#;
        let r_pair = parse_chat_pre_template(pair_cv, &lim, true, MediaCaps::default()).unwrap();
        assert_eq!(r_pair.base.control_vector, 1);
        assert_eq!(r_pair.base.control_vector_name, "a");
        assert_eq!(r_pair.base.control_vector_name2, "b");
    }

    #[test]
    fn ffi_smoke_tests() {
        unsafe {
            extern "C" fn collect(ctx: *mut c_void, p: *const u8, n: usize) {
                let s = unsafe { &mut *(ctx as *mut Vec<u8>) };
                s.extend_from_slice(unsafe { slice::from_raw_parts(p, n) });
            }
            let mut out = Vec::new();
            let raw = b"hello world";
            rad_rust_oai_base64_encode(
                raw.as_ptr(),
                raw.len(),
                Some(collect),
                (&mut out as *mut Vec<u8>) as *mut c_void,
            );
            let mut dec = Vec::new();
            assert!(rad_rust_oai_base64_decode(
                out.as_ptr(),
                out.len(),
                Some(collect),
                (&mut dec as *mut Vec<u8>) as *mut c_void,
            ));
            assert_eq!(dec, raw);
        }
    }

    #[test]
    fn reasoning_effort_maps_to_thinking_budget_when_template_lacks_effort() {
        let mut lim = test_limits();
        assert!(lim.reasoning_efforts.is_empty());

        for (eff, exp) in [
            ("low", 1024),
            ("medium", 2048),
            ("high", 4096),
            ("xhigh", 8192),
        ] {
            let body = format!(
                "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"reasoning_effort\":\"{eff}\"}}"
            );
            let res = parse_chat_pre_template(
                body.as_bytes(),
                &lim,
                true,
                MediaCaps::default(),
            )
            .unwrap();
            assert!(res.enable_thinking);
            assert_eq!(res.thinking_budget, exp);
            assert!(res.thinking_budget_named.is_empty());
        }

        // Explicit budget wins over reasoning_effort mapping.
        let ov = br#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","thinking_token_budget":512}"#;
        let res_ov = parse_chat_pre_template(ov, &lim, true, MediaCaps::default()).unwrap();
        assert_eq!(res_ov.thinking_budget, 512);
        assert_eq!(res_ov.thinking_budget_named, "thinking_token_budget");

        // When the chat template natively supports reasoning_effort, keep thinking_budget unset (-1).
        lim.reasoning_efforts = vec!["low".into(), "medium".into(), "high".into()];
        let nat = br#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"}"#;
        let res_nat = parse_chat_pre_template(nat, &lim, true, MediaCaps::default()).unwrap();
        assert_eq!(res_nat.thinking_budget, -1);
    }
}
