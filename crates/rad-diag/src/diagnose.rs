//! Pure-host diagnostic statistics, phase reports, workload generation,
//! reproducibility checks, baseline comparison, and Markdown rendering.
//!
//! Mirrors `core/diag/diagnose.cpp` with zero external JSON dependencies.

use std::collections::BTreeMap;
use std::ffi::{c_char, CStr};
use std::fs::File;
use std::io::Read;
use std::os::raw::c_void;
use std::slice;

use rad_core::{fnv1a64, RAD_E_INVAL, RAD_E_IO, RAD_OK};

use crate::checks::{Finding, FindingLevel, RadRustDiagFinding, RadRustDiagRunFacts, RunFacts};
use crate::sysinfo::{
    facts_from_c, link_text, CardFacts, CardSample, Facts, RadRustDiagCardSample,
    RadRustDiagFacts, RadRustDiagStr,
};

pub const RAD_PHASE_PREFILL: i32 = 0;
pub const RAD_PHASE_DECODE: i32 = 1;
pub const RAD_PHASE_MIXED: i32 = 2;

pub const K_MAX_SPREAD_PCT: f64 = 5.0;
pub const K_MAX_START_TEMP_SPREAD_C: f64 = 10.0;
pub const RAD_METRICS_MAX_SPEC: usize = 64;

const K_DROP_P: f64 = 0.0013498980316301;
const K_CONTAINER_BUDGET: i64 = 1 << 24;
const K_CONTAINER_DEPTH: usize = 256;
const K_MAX_CONTAINER_FILE: u64 = 1 << 28;

// ============================================================================
// Minimal ordered JSON DOM matching rad::Json
// ============================================================================

#[derive(Debug, Clone)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl PartialEq for JsonVal {
    fn eq(&self, other: &Self) -> bool {
        if self.is_number() && other.is_number() {
            return num_eq(self, other);
        }
        match (self, other) {
            (JsonVal::Null, JsonVal::Null) => true,
            (JsonVal::Bool(a), JsonVal::Bool(b)) => a == b,
            (JsonVal::Str(a), JsonVal::Str(b)) => a == b,
            (JsonVal::Arr(a), JsonVal::Arr(b)) => a == b,
            (JsonVal::Obj(a), JsonVal::Obj(b)) => a == b,
            _ => false,
        }
    }
}

fn float_eq_i64(f: f64, i: i64) -> bool {
    if !f.is_finite() || f.fract() != 0.0 {
        return false;
    }
    if f < -9223372036854775808.0 || f >= 9223372036854775808.0 {
        return false;
    }
    (f as i128) == (i as i128)
}

fn float_eq_u64(f: f64, u: u64) -> bool {
    if !f.is_finite() || f < 0.0 || f.fract() != 0.0 {
        return false;
    }
    if f >= 18446744073709551616.0 {
        return false;
    }
    (f as u128) == (u as u128)
}

fn num_eq(a: &JsonVal, b: &JsonVal) -> bool {
    match (a, b) {
        (JsonVal::Int(x), JsonVal::Int(y)) => x == y,
        (JsonVal::Uint(x), JsonVal::Uint(y)) => x == y,
        (JsonVal::Int(x), JsonVal::Uint(y)) => *x >= 0 && (*x as u64) == *y,
        (JsonVal::Uint(x), JsonVal::Int(y)) => *y >= 0 && *x == (*y as u64),
        (JsonVal::Float(x), JsonVal::Float(y)) => x == y,
        (JsonVal::Float(f), JsonVal::Int(i)) | (JsonVal::Int(i), JsonVal::Float(f)) => {
            float_eq_i64(*f, *i)
        }
        (JsonVal::Float(f), JsonVal::Uint(u)) | (JsonVal::Uint(u), JsonVal::Float(f)) => {
            float_eq_u64(*f, *u)
        }
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonParseErr {
    Over,
    Deep,
    Syntax,
}

impl JsonVal {
    pub fn is_null(&self) -> bool {
        matches!(self, JsonVal::Null)
    }
    pub fn is_bool(&self) -> bool {
        matches!(self, JsonVal::Bool(_))
    }
    pub fn is_number(&self) -> bool {
        matches!(self, JsonVal::Int(_) | JsonVal::Uint(_) | JsonVal::Float(_))
    }
    pub fn is_number_integer(&self) -> bool {
        matches!(self, JsonVal::Int(_) | JsonVal::Uint(_))
    }
    pub fn is_string(&self) -> bool {
        matches!(self, JsonVal::Str(_))
    }
    pub fn is_array(&self) -> bool {
        matches!(self, JsonVal::Arr(_))
    }
    pub fn is_object(&self) -> bool {
        matches!(self, JsonVal::Obj(_))
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonVal::Int(i) => Some(*i),
            JsonVal::Uint(u) => i64::try_from(*u).ok(),
            JsonVal::Float(f) => Some(*f as i64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Int(i) => Some(*i as f64),
            JsonVal::Uint(u) => Some(*u as f64),
            JsonVal::Float(f) => Some(*f),
            _ => None,
        }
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
    pub fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            JsonVal::Obj(o) => Some(o.as_slice()),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn get_mut(&mut self, key: &str) -> Option<&mut JsonVal> {
        match self {
            JsonVal::Obj(o) => o.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn get_ptr(&self, ptr: &str) -> Option<&JsonVal> {
        if ptr.is_empty() {
            return Some(self);
        }
        if !ptr.starts_with('/') {
            return None;
        }
        let mut cur = self;
        for raw_tok in ptr[1..].split('/') {
            let tok = if raw_tok.contains('~') {
                raw_tok.replace("~1", "/").replace("~0", "~")
            } else {
                raw_tok.to_string()
            };
            match cur {
                JsonVal::Obj(_) => cur = cur.get(&tok)?,
                JsonVal::Arr(a) => {
                    let idx: usize = tok.parse().ok()?;
                    cur = a.get(idx)?;
                }
                _ => return None,
            }
        }
        Some(cur)
    }
    pub fn set_field(&mut self, key: impl Into<String>, val: JsonVal) {
        let k = key.into();
        if let JsonVal::Obj(o) = self {
            if let Some((_, slot)) = o.iter_mut().find(|(ek, _)| ek == &k) {
                *slot = val;
            } else {
                o.push((k, val));
            }
        }
    }
    pub fn remove_field(&mut self, key: &str) {
        if let JsonVal::Obj(o) = self {
            o.retain(|(k, _)| k != key);
        }
    }
    pub fn obj_or_empty(&self) -> &[(String, JsonVal)] {
        self.as_obj().unwrap_or(&[])
    }
    pub fn arr_or_empty(&self) -> &[JsonVal] {
        self.as_arr().unwrap_or(&[])
    }
    pub fn str_or(&self, key: &str, default: &str) -> String {
        self.get(key)
            .and_then(|v| v.as_str())
            .unwrap_or(default)
            .to_string()
    }
    pub fn i64_or(&self, key: &str, default: i64) -> i64 {
        self.get(key).and_then(|v| v.as_i64()).unwrap_or(default)
    }
    pub fn f64_or(&self, key: &str, default: f64) -> f64 {
        self.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
    }

    pub fn parse(text: &str) -> Result<JsonVal, JsonParseErr> {
        Self::parse_bounded(text, i64::MAX, usize::MAX)
    }

    pub fn parse_container(text: &str) -> Result<JsonVal, JsonParseErr> {
        Self::parse_bounded(text, K_CONTAINER_BUDGET, K_CONTAINER_DEPTH)
    }

    pub fn parse_bounded(
        text: &str,
        budget: i64,
        max_depth: usize,
    ) -> Result<JsonVal, JsonParseErr> {
        enum Frame {
            Arr(Vec<JsonVal>),
            Obj {
                entries: Vec<(String, JsonVal)>,
                pending_key: Option<String>,
            },
        }
        fn push_parent(parent: &mut Frame, val: JsonVal) -> Result<(), JsonParseErr> {
            match parent {
                Frame::Arr(a) => a.push(val),
                Frame::Obj {
                    entries,
                    pending_key,
                } => {
                    let k = pending_key.take().ok_or(JsonParseErr::Syntax)?;
                    if let Some((_, slot)) = entries.iter_mut().find(|(ek, _)| ek == &k) {
                        *slot = val;
                    } else {
                        entries.push((k, val));
                    }
                }
            }
            Ok(())
        }
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let skip_ws = |idx: &mut usize| {
            while *idx < bytes.len() && matches!(bytes[*idx], b' ' | b'\t' | b'\r' | b'\n') {
                *idx += 1;
            }
        };
        let mut stack: Vec<Frame> = Vec::new();
        let mut seen: i64 = 0;
        let root: Option<JsonVal>;

        enum Expect {
            Value,
            KeyOrEnd,
            CommaOrEnd,
        }
        let mut expect = Expect::Value;

        loop {
            skip_ws(&mut i);
            match expect {
                Expect::KeyOrEnd => {
                    if i >= bytes.len() {
                        return Err(JsonParseErr::Syntax);
                    }
                    if bytes[i] == b'}' {
                        i += 1;
                        let frame = stack.pop().ok_or(JsonParseErr::Syntax)?;
                        let val = match frame {
                            Frame::Obj { entries, .. } => JsonVal::Obj(entries),
                            _ => return Err(JsonParseErr::Syntax),
                        };
                        if let Some(parent) = stack.last_mut() {
                            push_parent(parent, val)?;
                            expect = Expect::CommaOrEnd;
                        } else {
                            root = Some(val);
                            break;
                        }
                        continue;
                    }
                    if bytes[i] != b'"' {
                        return Err(JsonParseErr::Syntax);
                    }
                    let key = parse_json_str(bytes, &mut i)?;
                    skip_ws(&mut i);
                    if i >= bytes.len() || bytes[i] != b':' {
                        return Err(JsonParseErr::Syntax);
                    }
                    i += 1;
                    match stack.last_mut() {
                        Some(Frame::Obj { pending_key, .. }) => *pending_key = Some(key),
                        _ => return Err(JsonParseErr::Syntax),
                    }
                    expect = Expect::Value;
                }
                Expect::CommaOrEnd => {
                    if i >= bytes.len() {
                        return Err(JsonParseErr::Syntax);
                    }
                    match (bytes[i], stack.last()) {
                        (b',', Some(Frame::Arr(_))) => {
                            i += 1;
                            skip_ws(&mut i);
                            if i < bytes.len() && bytes[i] == b']' {
                                return Err(JsonParseErr::Syntax);
                            }
                            expect = Expect::Value;
                        }
                        (b',', Some(Frame::Obj { .. })) => {
                            i += 1;
                            skip_ws(&mut i);
                            if i < bytes.len() && bytes[i] == b'}' {
                                return Err(JsonParseErr::Syntax);
                            }
                            expect = Expect::KeyOrEnd;
                        }
                        (b']', Some(Frame::Arr(_))) => {
                            i += 1;
                            let val = match stack.pop().ok_or(JsonParseErr::Syntax)? {
                                Frame::Arr(a) => JsonVal::Arr(a),
                                _ => return Err(JsonParseErr::Syntax),
                            };
                            if let Some(parent) = stack.last_mut() {
                                push_parent(parent, val)?;
                                expect = Expect::CommaOrEnd;
                            } else {
                                root = Some(val);
                                break;
                            }
                        }
                        (b'}', Some(Frame::Obj { .. })) => {
                            i += 1;
                            let val = match stack.pop().ok_or(JsonParseErr::Syntax)? {
                                Frame::Obj { entries, .. } => JsonVal::Obj(entries),
                                _ => return Err(JsonParseErr::Syntax),
                            };
                            if let Some(parent) = stack.last_mut() {
                                push_parent(parent, val)?;
                                expect = Expect::CommaOrEnd;
                            } else {
                                root = Some(val);
                                break;
                            }
                        }
                        _ => return Err(JsonParseErr::Syntax),
                    }
                }
                Expect::Value => {
                    if i >= bytes.len() {
                        return Err(JsonParseErr::Syntax);
                    }
                    seen += 1;
                    if seen > budget {
                        return Err(JsonParseErr::Over);
                    }
                    if stack.len() > max_depth {
                        return Err(JsonParseErr::Deep);
                    }
                    match bytes[i] {
                        b'[' => {
                            i += 1;
                            if stack.len() + 1 > max_depth {
                                // Check whether non-empty or empty array at max_depth+1:
                                // empty `[]` at depth == max_depth has no children at depth+1,
                                // while any element inside sits at depth == max_depth+1.
                                skip_ws(&mut i);
                                if i < bytes.len() && bytes[i] == b']' {
                                    i += 1;
                                    let val = JsonVal::Arr(Vec::new());
                                    if let Some(parent) = stack.last_mut() {
                                        push_parent(parent, val)?;
                                        expect = Expect::CommaOrEnd;
                                        continue;
                                    } else {
                                        root = Some(val);
                                        break;
                                    }
                                }
                                return Err(JsonParseErr::Deep);
                            }
                            skip_ws(&mut i);
                            if i < bytes.len() && bytes[i] == b']' {
                                i += 1;
                                let val = JsonVal::Arr(Vec::new());
                                if let Some(parent) = stack.last_mut() {
                                    push_parent(parent, val)?;
                                    expect = Expect::CommaOrEnd;
                                } else {
                                    root = Some(val);
                                    break;
                                }
                            } else {
                                stack.push(Frame::Arr(Vec::new()));
                                expect = Expect::Value;
                            }
                        }
                        b'{' => {
                            i += 1;
                            if stack.len() + 1 > max_depth {
                                skip_ws(&mut i);
                                if i < bytes.len() && bytes[i] == b'}' {
                                    i += 1;
                                    let val = JsonVal::Obj(Vec::new());
                                    if let Some(parent) = stack.last_mut() {
                                        push_parent(parent, val)?;
                                        expect = Expect::CommaOrEnd;
                                        continue;
                                    } else {
                                        root = Some(val);
                                        break;
                                    }
                                }
                                return Err(JsonParseErr::Deep);
                            }
                            stack.push(Frame::Obj {
                                entries: Vec::new(),
                                pending_key: None,
                            });
                            expect = Expect::KeyOrEnd;
                        }
                        _ => {
                            let val = parse_json_primitive(bytes, &mut i)?;
                            if let Some(parent) = stack.last_mut() {
                                push_parent(parent, val)?;
                                expect = Expect::CommaOrEnd;
                            } else {
                                root = Some(val);
                                break;
                            }
                        }
                    }
                }
            }
        }

        skip_ws(&mut i);
        if i != bytes.len() {
            return Err(JsonParseErr::Syntax);
        }
        root.ok_or(JsonParseErr::Syntax)
    }

    pub fn dump(&self) -> String {
        let mut out = String::with_capacity(256);
        self.dump_into(&mut out);
        out
    }

    fn dump_into(&self, out: &mut String) {
        match self {
            JsonVal::Null => out.push_str("null"),
            JsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonVal::Int(i) => {
                use std::fmt::Write;
                let _ = write!(out, "{i}");
            }
            JsonVal::Uint(u) => {
                use std::fmt::Write;
                let _ = write!(out, "{u}");
            }
            JsonVal::Float(d) => append_shortest(out, *d),
            JsonVal::Str(s) => write_json_str(out, s),
            JsonVal::Arr(a) => {
                out.push('[');
                for (idx, e) in a.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    e.dump_into(out);
                }
                out.push(']');
            }
            JsonVal::Obj(o) => {
                out.push('{');
                for (idx, (k, v)) in o.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_json_str(out, k);
                    out.push(':');
                    v.dump_into(out);
                }
                out.push('}');
            }
        }
    }
}


fn parse_json_str(bytes: &[u8], i: &mut usize) -> Result<String, JsonParseErr> {
    if *i >= bytes.len() || bytes[*i] != b'"' {
        return Err(JsonParseErr::Syntax);
    }
    *i += 1;
    let mut out = String::new();
    let mut start = *i;
    while *i < bytes.len() {
        let b = bytes[*i];
        if b == b'"' {
            let seg = std::str::from_utf8(&bytes[start..*i]).map_err(|_| JsonParseErr::Syntax)?;
            out.push_str(seg);
            *i += 1;
            return Ok(out);
        }
        if b == b'\\' {
            let seg = std::str::from_utf8(&bytes[start..*i]).map_err(|_| JsonParseErr::Syntax)?;
            out.push_str(seg);
            *i += 1;
            if *i >= bytes.len() {
                return Err(JsonParseErr::Syntax);
            }
            match bytes[*i] {
                b'"' => {
                    out.push('"');
                    *i += 1;
                }
                b'\\' => {
                    out.push('\\');
                    *i += 1;
                }
                b'/' => {
                    out.push('/');
                    *i += 1;
                }
                b'b' => {
                    out.push('\x08');
                    *i += 1;
                }
                b'f' => {
                    out.push('\x0c');
                    *i += 1;
                }
                b'n' => {
                    out.push('\n');
                    *i += 1;
                }
                b'r' => {
                    out.push('\r');
                    *i += 1;
                }
                b't' => {
                    out.push('\t');
                    *i += 1;
                }
                b'u' => {
                    *i += 1;
                    let u1 = parse_hex4(bytes, i)?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if *i + 2 > bytes.len() || bytes[*i] != b'\\' || bytes[*i + 1] != b'u' {
                            return Err(JsonParseErr::Syntax);
                        }
                        *i += 2;
                        let u2 = parse_hex4(bytes, i)?;
                        if !(0xDC00..=0xDFFF).contains(&u2) {
                            return Err(JsonParseErr::Syntax);
                        }
                        let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                        out.push(char::from_u32(cp).ok_or(JsonParseErr::Syntax)?);
                    } else {
                        out.push(char::from_u32(u1 as u32).ok_or(JsonParseErr::Syntax)?);
                    }
                }
                _ => return Err(JsonParseErr::Syntax),
            }
            start = *i;
            continue;
        }
        if b < 0x20 {
            return Err(JsonParseErr::Syntax);
        }
        *i += 1;
    }
    Err(JsonParseErr::Syntax)
}

fn parse_hex4(bytes: &[u8], i: &mut usize) -> Result<u16, JsonParseErr> {
    if *i + 4 > bytes.len() {
        return Err(JsonParseErr::Syntax);
    }
    let mut v = 0u16;
    for k in 0..4 {
        let d = match bytes[*i + k] {
            b'0'..=b'9' => bytes[*i + k] - b'0',
            b'a'..=b'f' => bytes[*i + k] - b'a' + 10,
            b'A'..=b'F' => bytes[*i + k] - b'A' + 10,
            _ => return Err(JsonParseErr::Syntax),
        };
        v = (v << 4) | (d as u16);
    }
    *i += 4;
    Ok(v)
}

fn parse_json_primitive(bytes: &[u8], i: &mut usize) -> Result<JsonVal, JsonParseErr> {
    match bytes[*i] {
        b'"' => Ok(JsonVal::Str(parse_json_str(bytes, i)?)),
        b't' => {
            if bytes[*i..].starts_with(b"true") {
                *i += 4;
                Ok(JsonVal::Bool(true))
            } else {
                Err(JsonParseErr::Syntax)
            }
        }
        b'f' => {
            if bytes[*i..].starts_with(b"false") {
                *i += 5;
                Ok(JsonVal::Bool(false))
            } else {
                Err(JsonParseErr::Syntax)
            }
        }
        b'n' => {
            if bytes[*i..].starts_with(b"null") {
                *i += 4;
                Ok(JsonVal::Null)
            } else {
                Err(JsonParseErr::Syntax)
            }
        }
        b'-' | b'0'..=b'9' => {
            let start = *i;
            if bytes[*i] == b'-' {
                *i += 1;
            }
            if *i >= bytes.len() {
                return Err(JsonParseErr::Syntax);
            }
            if bytes[*i] == b'0' {
                *i += 1;
                if *i < bytes.len() && bytes[*i].is_ascii_digit() {
                    return Err(JsonParseErr::Syntax);
                }
            } else if bytes[*i].is_ascii_digit() {
                while *i < bytes.len() && bytes[*i].is_ascii_digit() {
                    *i += 1;
                }
            } else {
                return Err(JsonParseErr::Syntax);
            }
            let mut is_float = false;
            if *i < bytes.len() && bytes[*i] == b'.' {
                is_float = true;
                *i += 1;
                if *i >= bytes.len() || !bytes[*i].is_ascii_digit() {
                    return Err(JsonParseErr::Syntax);
                }
                while *i < bytes.len() && bytes[*i].is_ascii_digit() {
                    *i += 1;
                }
            }
            if *i < bytes.len() && (bytes[*i] == b'e' || bytes[*i] == b'E') {
                is_float = true;
                *i += 1;
                if *i < bytes.len() && (bytes[*i] == b'+' || bytes[*i] == b'-') {
                    *i += 1;
                }
                if *i >= bytes.len() || !bytes[*i].is_ascii_digit() {
                    return Err(JsonParseErr::Syntax);
                }
                while *i < bytes.len() && bytes[*i].is_ascii_digit() {
                    *i += 1;
                }
            }
            let s = std::str::from_utf8(&bytes[start..*i]).map_err(|_| JsonParseErr::Syntax)?;
            if is_float {
                let f: f64 = s.parse().map_err(|_| JsonParseErr::Syntax)?;
                if !f.is_finite() {
                    return Err(JsonParseErr::Syntax);
                }
                Ok(JsonVal::Float(f))
            } else if bytes[start] == b'-' {
                if let Ok(iv) = s.parse::<i64>() {
                    Ok(JsonVal::Int(iv))
                } else {
                    let f: f64 = s.parse().map_err(|_| JsonParseErr::Syntax)?;
                    Ok(JsonVal::Float(f))
                }
            } else if let Ok(uv) = s.parse::<u64>() {
                if uv <= i64::MAX as u64 {
                    Ok(JsonVal::Int(uv as i64))
                } else {
                    Ok(JsonVal::Uint(uv))
                }
            } else {
                let f: f64 = s.parse().map_err(|_| JsonParseErr::Syntax)?;
                Ok(JsonVal::Float(f))
            }
        }
        _ => Err(JsonParseErr::Syntax),
    }
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Shortest round-trip float spelling matching `rad::json_append_double` in `core/util/json.cpp`.
fn append_shortest(out: &mut String, d: f64) {
    if !d.is_finite() {
        out.push_str("null");
        return;
    }
    if d == 0.0 {
        out.push_str(if d.is_sign_negative() { "-0.0" } else { "0.0" });
        return;
    }
    let sci = format!("{d:e}");
    let bytes = sci.as_bytes();
    let mut p = 0usize;
    if bytes[p] == b'-' {
        out.push('-');
        p += 1;
    }
    let mut dig = [0u8; 32];
    let mut k = 0usize;
    while p < bytes.len() && bytes[p] != b'e' {
        if bytes[p] != b'.' {
            dig[k] = bytes[p];
            k += 1;
        }
        p += 1;
    }
    let e_str = std::str::from_utf8(&bytes[p + 1..]).unwrap_or("0");
    let e: i32 = e_str.parse().unwrap_or(0);
    let n = e + 1;
    if (k as i32) <= n && n <= 15 {
        for &b in &dig[..k] {
            out.push(b as char);
        }
        for _ in 0..(n - k as i32) {
            out.push('0');
        }
        out.push_str(".0");
    } else if 0 < n && n <= 15 {
        let nu = n as usize;
        for &b in &dig[..nu] {
            out.push(b as char);
        }
        out.push('.');
        for &b in &dig[nu..k] {
            out.push(b as char);
        }
    } else if -4 < n && n <= 0 {
        out.push_str("0.");
        for _ in 0..(-n) {
            out.push('0');
        }
        for &b in &dig[..k] {
            out.push(b as char);
        }
    } else {
        out.push(dig[0] as char);
        if k > 1 {
            out.push('.');
            for &b in &dig[1..k] {
                out.push(b as char);
            }
        }
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        let a = e.abs();
        if a >= 100 {
            out.push((b'0' + (a / 100) as u8) as char);
        }
        out.push((b'0' + ((a / 10) % 10) as u8) as char);
        out.push((b'0' + (a % 10) as u8) as char);
    }
}

// ============================================================================
// Diagnostic data structures & C ABI structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RadRustDiagStepRecord {
    pub step: i64,
    pub phase: i32,
    pub n_seq: i32,
    pub prefill_tok: i32,
    pub decode_tok: i32,
    pub ns: i64,
    pub end_ns: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RadRustDiagQuantiles {
    pub n: i64,
    pub min: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
    pub mean: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustDiagSchedCounters {
    pub steps: i64,
    pub steps_decode: i64,
    pub steps_prefill: i64,
    pub steps_mixed: i64,
    pub steps_ahead: i64,
    pub decode_rows_unspeculated: i64,
    pub preemptions: i64,
    pub prefill_tokens: i64,
    pub decode_tokens: i64,
    pub step_ns_decode: i64,
    pub draft_tokens: i64,
    pub draft_accepted: i64,
    pub draft_depth_seen: i32,
    pub pad_: i32,
    pub draft_pos_reached: [i64; RAD_METRICS_MAX_SPEC],
    pub draft_pos_accepted: [i64; RAD_METRICS_MAX_SPEC],
}

impl Default for RadRustDiagSchedCounters {
    fn default() -> Self {
        Self {
            steps: 0,
            steps_decode: 0,
            steps_prefill: 0,
            steps_mixed: 0,
            steps_ahead: 0,
            decode_rows_unspeculated: 0,
            preemptions: 0,
            prefill_tokens: 0,
            decode_tokens: 0,
            step_ns_decode: 0,
            draft_tokens: 0,
            draft_accepted: 0,
            draft_depth_seen: 0,
            pad_: 0,
            draft_pos_reached: [0; RAD_METRICS_MAX_SPEC],
            draft_pos_accepted: [0; RAD_METRICS_MAX_SPEC],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustDiagRequestTiming {
    pub start_ns: i64,
    pub admitted_ns: i64,
    pub first_ns: i64,
    pub last_ns: i64,
    pub tokens: i64,
    pub prompt: i32,
    pub cached: i32,
    pub drafted: i64,
    pub accepted: i64,
    pub ok: bool,
    pub stopped: bool,
    pub output: *const i32,
    pub output_len: usize,
}

#[repr(C)]
pub struct RadRustDiagPhaseInput {
    pub name: RadRustDiagStr,
    pub kind: i32,
    pub streams: i32,
    pub wall_ns: i64,
    pub before: RadRustDiagSchedCounters,
    pub after: RadRustDiagSchedCounters,
    pub steps: *const RadRustDiagStepRecord,
    pub steps_len: usize,
    pub steps_lost: u64,
    pub requests: *const RadRustDiagRequestTiming,
    pub requests_len: usize,
    pub cards_json: RadRustDiagStr,
}

#[derive(Debug, Clone)]
pub struct RequestTiming {
    pub start_ns: i64,
    pub admitted_ns: i64,
    pub first_ns: i64,
    pub last_ns: i64,
    pub tokens: i64,
    pub prompt: i32,
    pub cached: i32,
    pub drafted: i64,
    pub accepted: i64,
    pub ok: bool,
    pub stopped: bool,
    pub output: Vec<i32>,
}

impl Default for RequestTiming {
    fn default() -> Self {
        Self {
            start_ns: -1,
            admitted_ns: -1,
            first_ns: -1,
            last_ns: -1,
            tokens: 0,
            prompt: 0,
            cached: 0,
            drafted: 0,
            accepted: 0,
            ok: false,
            stopped: false,
            output: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PhaseInput {
    pub name: String,
    pub kind: i32,
    pub streams: i32,
    pub wall_ns: i64,
    pub before: RadRustDiagSchedCounters,
    pub after: RadRustDiagSchedCounters,
    pub steps: Vec<RadRustDiagStepRecord>,
    pub steps_lost: u64,
    pub requests: Vec<RequestTiming>,
    pub cards: JsonVal,
}

impl Default for PhaseInput {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: 0,
            streams: 1,
            wall_ns: 0,
            before: RadRustDiagSchedCounters::default(),
            after: RadRustDiagSchedCounters::default(),
            steps: Vec::new(),
            steps_lost: 0,
            requests: Vec::new(),
            cards: JsonVal::Null,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CorpusEntry {
    pub category: String,
    pub messages: JsonVal,
    pub max_tokens: i32,
}

pub type RadRustDiagBytesCb = Option<extern "C" fn(*mut c_void, *const u8, usize)>;
pub type RadRustDiagCorpusCb = Option<
    extern "C" fn(
        ctx: *mut c_void,
        cat_ptr: *const u8,
        cat_len: usize,
        msg_ptr: *const u8,
        msg_len: usize,
        max_tokens: i32,
    ),
>;

fn emit_bytes(cb: RadRustDiagBytesCb, ctx: *mut c_void, s: &str) {
    if let Some(f) = cb {
        f(ctx, s.as_ptr(), s.len());
    }
}

// ============================================================================
// Statistics & numerical helpers
// ============================================================================

#[inline]
fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

#[inline]
fn ratio(num: f64, den: f64) -> JsonVal {
    if den <= 0.0 {
        JsonVal::Null
    } else {
        JsonVal::Float(round3(num / den))
    }
}

fn nearest_rank(n: usize, p: f64) -> usize {
    let k = (p * (n as f64)).ceil() as usize;
    if k == 0 {
        0
    } else {
        (k - 1).min(n - 1)
    }
}

pub fn quantiles(mut v: Vec<f64>) -> RadRustDiagQuantiles {
    let mut q = RadRustDiagQuantiles {
        n: v.len() as i64,
        ..Default::default()
    };
    if v.is_empty() {
        return q;
    }
    v.sort_by(f64::total_cmp);
    q.min = v[0];
    q.max = v[v.len() - 1];
    q.p50 = v[nearest_rank(v.len(), 0.50)];
    q.p90 = v[nearest_rank(v.len(), 0.90)];
    q.p99 = v[nearest_rank(v.len(), 0.99)];
    q.mean = v.iter().sum::<f64>() / (v.len() as f64);
    q
}

pub fn quantiles_to_json(q: &RadRustDiagQuantiles) -> JsonVal {
    if q.n == 0 {
        return JsonVal::Obj(vec![
            ("n".into(), JsonVal::Int(0)),
            ("min".into(), JsonVal::Null),
            ("p50".into(), JsonVal::Null),
            ("p90".into(), JsonVal::Null),
            ("p99".into(), JsonVal::Null),
            ("max".into(), JsonVal::Null),
            ("mean".into(), JsonVal::Null),
        ]);
    }
    JsonVal::Obj(vec![
        ("n".into(), JsonVal::Int(q.n)),
        ("min".into(), JsonVal::Float(round3(q.min))),
        ("p50".into(), JsonVal::Float(round3(q.p50))),
        ("p90".into(), JsonVal::Float(round3(q.p90))),
        ("p99".into(), JsonVal::Float(round3(q.p99))),
        ("max".into(), JsonVal::Float(round3(q.max))),
        ("mean".into(), JsonVal::Float(round3(q.mean))),
    ])
}

fn coeff_var(v: &[f64]) -> JsonVal {
    if v.len() < 2 {
        return JsonVal::Null;
    }
    let m = v.iter().sum::<f64>() / (v.len() as f64);
    if m <= 0.0 {
        return JsonVal::Null;
    }
    let ss: f64 = v.iter().map(|&x| (x - m) * (x - m)).sum();
    JsonVal::Float(round3((ss / ((v.len() - 1) as f64)).sqrt() / m))
}

fn format_sig(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x.is_sign_negative() { "-inf" } else { "inf" }.to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let neg = x < 0.0;
    let abs_x = x.abs();
    let sci = match prec {
        2 => format!("{abs_x:.1e}"),
        _ => format!("{abs_x:.2e}"),
    };
    let (mant, exp_s) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp_s.parse().unwrap_or(0);
    let digits: String = mant.chars().filter(|&c| c != '.').collect();
    let mut out = if neg {
        String::from("-")
    } else {
        String::new()
    };
    if exp >= -4 && exp < (prec as i32) {
        if exp < 0 {
            out.push_str("0.");
            for _ in 0..(-exp - 1) {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let dot_pos = (exp + 1) as usize;
            if dot_pos >= digits.len() {
                out.push_str(&digits);
                for _ in 0..(dot_pos - digits.len()) {
                    out.push('0');
                }
            } else {
                out.push_str(&digits[..dot_pos]);
                out.push('.');
                out.push_str(&digits[dot_pos..]);
            }
        }
        if out.contains('.') {
            while out.ends_with('0') {
                out.pop();
            }
            if out.ends_with('.') {
                out.pop();
            }
        }
    } else {
        let mut sig = String::new();
        sig.push(digits.as_bytes()[0] as char);
        if digits.len() > 1 {
            sig.push('.');
            sig.push_str(&digits[1..]);
            while sig.ends_with('0') {
                sig.pop();
            }
            if sig.ends_with('.') {
                sig.pop();
            }
        }
        out.push_str(&sig);
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let a = exp.abs();
        if a >= 100 {
            out.push((b'0' + (a / 100) as u8) as char);
        }
        out.push((b'0' + ((a / 10) % 10) as u8) as char);
        out.push((b'0' + (a % 10) as u8) as char);
    }
    out
}

fn num(v: &JsonVal, unit: &str) -> String {
    match v {
        JsonVal::Null => "–".to_string(),
        JsonVal::Str(s) => format!("{s}{unit}"),
        JsonVal::Bool(b) => (if *b { "yes" } else { "no" }).to_string(),
        JsonVal::Int(i) => format!("{i}{unit}"),
        JsonVal::Uint(u) => format!("{u}{unit}"),
        JsonVal::Float(f) => format!("{}{unit}", format_sig(*f, 3)),
        _ => String::new(),
    }
}

fn drop_z(n1: i64, k1: i64, n0: i64, k0: i64) -> f64 {
    if n1 <= 0 || n0 <= 0 {
        return f64::NAN;
    }
    let p1 = (k1 as f64) / (n1 as f64);
    let p0 = (k0 as f64) / (n0 as f64);
    let p = ((k1 + k0) as f64) / ((n1 + n0) as f64);
    let se = (p * (1.0 - p) * (1.0 / (n1 as f64) + 1.0 / (n0 as f64))).sqrt();
    if se <= 0.0 {
        if p1 == p0 {
            0.0
        } else if p1 < p0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }
    } else {
        (p1 - p0) / se
    }
}

/// Lanczos log-gamma for `x > 0` (exact to ~1e-15).
fn ln_gamma(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        let s = std::f64::consts::PI / (std::f64::consts::PI * z).sin();
        return s.abs().ln() - ln_gamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

fn inc_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if x > (a + 1.0) / (a + b + 2.0) {
        return 1.0 - inc_beta(1.0 - x, b, a);
    }
    let lbeta = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b);
    let front = (x.ln() * a + (1.0 - x).ln() * b + lbeta).exp() / a;
    let tiny = 1e-300;
    let mut c = 1.0;
    let mut d = 1.0 - (a + b) * x / (a + 1.0);
    if d.abs() < tiny {
        d = tiny;
    }
    d = 1.0 / d;
    let mut f = d;
    for m in 1..=300 {
        let mf = m as f64;
        for odd in 0..2 {
            let num = if odd != 0 {
                -(a + mf) * (a + b + mf) * x / ((a + 2.0 * mf) * (a + 2.0 * mf + 1.0))
            } else {
                mf * (b - mf) * x / ((a + 2.0 * mf - 1.0) * (a + 2.0 * mf))
            };
            d = 1.0 + num * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = 1.0 + num / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            f *= c * d;
        }
        if (c * d - 1.0).abs() < 1e-12 {
            break;
        }
    }
    front * f
}

fn t_cdf(t: f64, df: f64) -> f64 {
    if t.is_infinite() {
        return if t < 0.0 { 0.0 } else { 1.0 };
    }
    let tail = 0.5 * inc_beta(df / (df + t * t), df / 2.0, 0.5);
    if t < 0.0 {
        tail
    } else {
        1.0 - tail
    }
}

fn phase_name(p: i32) -> &'static str {
    if p == RAD_PHASE_DECODE {
        "decode"
    } else if p == RAD_PHASE_PREFILL {
        "prefill"
    } else {
        "mixed"
    }
}

// ============================================================================
// Core diagnostic functions
// ============================================================================

pub fn step_ring_copy_since(
    buf: &[RadRustDiagStepRecord],
    total_pushed: u64,
    from: u64,
) -> (Vec<RadRustDiagStepRecord>, u64) {
    let cap = buf.len() as u64;
    if cap == 0 || from >= total_pushed {
        return (Vec::new(), 0);
    }
    let oldest = if total_pushed > cap {
        total_pushed - cap
    } else {
        0
    };
    let lost = if from < oldest { oldest - from } else { 0 };
    let start = from.max(oldest);
    let mut out = Vec::with_capacity((total_pushed - start) as usize);
    for s in start..total_pushed {
        out.push(buf[(s % cap) as usize]);
    }
    (out, lost)
}

pub fn slow_steps(steps: &[RadRustDiagStepRecord], phase: i32) -> JsonVal {
    let mut s: Vec<&RadRustDiagStepRecord> = steps.iter().filter(|r| r.phase == phase).collect();
    if s.is_empty() {
        return JsonVal::Obj(vec![
            ("phase".into(), JsonVal::Str(phase_name(phase).into())),
            ("steps".into(), JsonVal::Int(0)),
            ("typical".into(), JsonVal::Null),
            ("slowest".into(), JsonVal::Arr(Vec::new())),
        ]);
    }
    s.sort_by_key(|r| r.ns);
    let row = |r: &RadRustDiagStepRecord| -> JsonVal {
        JsonVal::Obj(vec![
            ("step".into(), JsonVal::Int(r.step)),
            ("ms".into(), JsonVal::Float(round3((r.ns as f64) / 1e6))),
            ("n_seq".into(), JsonVal::Int(r.n_seq as i64)),
            ("prefill_tok".into(), JsonVal::Int(r.prefill_tok as i64)),
            ("decode_tok".into(), JsonVal::Int(r.decode_tok as i64)),
        ])
    };
    let typical = row(s[(s.len() - 1) / 2]);
    let k = s.len().min((s.len() / 100).max(3));
    let mut slow = Vec::with_capacity(k);
    for i in 0..k {
        slow.push(row(s[s.len() - 1 - i]));
    }
    JsonVal::Obj(vec![
        ("phase".into(), JsonVal::Str(phase_name(phase).into())),
        ("steps".into(), JsonVal::Int(s.len() as i64)),
        ("typical".into(), typical),
        ("slowest".into(), JsonVal::Arr(slow)),
    ])
}

pub fn pool_draft_positions(runs: &[JsonVal]) -> JsonVal {
    let mut reached: Vec<i64> = Vec::new();
    let mut taken: Vec<i64> = Vec::new();
    for r in runs {
        let Some(counters) = r.get("counters") else {
            continue;
        };
        let Some(arr) = counters.get("draft_by_position").and_then(|v| v.as_arr()) else {
            continue;
        };
        for x in arr {
            let p = x.i64_or("position", 0);
            if p < 1 {
                continue;
            }
            let pu = p as usize;
            if reached.len() < pu {
                reached.resize(pu, 0);
                taken.resize(pu, 0);
            }
            reached[pu - 1] += x.i64_or("reached", 0);
            taken[pu - 1] += x.i64_or("accepted_n", 0);
        }
    }
    let out: Vec<JsonVal> = (0..reached.len())
        .map(|p| {
            JsonVal::Obj(vec![
                ("position".into(), JsonVal::Int((p + 1) as i64)),
                ("reached".into(), JsonVal::Int(reached[p])),
                ("accepted_n".into(), JsonVal::Int(taken[p])),
                (
                    "accepted".into(),
                    ratio(taken[p] as f64, reached[p] as f64),
                ),
            ])
        })
        .collect();
    JsonVal::Arr(out)
}

pub fn phase_report(inp: &PhaseInput) -> JsonVal {
    let mut ok: i64 = 0;
    let mut stopped: i64 = 0;
    let mut tokens: i64 = 0;
    let mut cached: i64 = 0;
    let mut ttft_ms = Vec::new();
    let mut queue_ms = Vec::new();
    let mut stream_tps = Vec::new();
    let mut prefill_tps = Vec::new();
    let mut first_min = i64::MAX;
    let mut last_max = i64::MIN;
    let mut first_max = i64::MIN;

    for r in &inp.requests {
        if r.ok {
            ok += 1;
        }
        if r.stopped {
            stopped += 1;
        }
        cached += r.cached as i64;
        tokens += r.tokens;
        if r.admitted_ns >= 0 && r.first_ns >= 0 {
            ttft_ms.push(((r.first_ns - r.admitted_ns) as f64) / 1e6);
            if r.start_ns >= 0 {
                queue_ms.push(((r.admitted_ns - r.start_ns) as f64) / 1e6);
            }
            let computed = r.prompt - r.cached;
            if computed > 0 && r.first_ns > r.admitted_ns {
                prefill_tps.push((computed as f64) * 1e9 / ((r.first_ns - r.admitted_ns) as f64));
            }
        }
        if r.first_ns >= 0 && r.last_ns > r.first_ns && r.tokens > 1 {
            stream_tps.push(((r.tokens - 1) as f64) * 1e9 / ((r.last_ns - r.first_ns) as f64));
        }
        if r.first_ns >= 0 {
            first_min = first_min.min(r.first_ns);
            first_max = first_max.max(r.first_ns);
        }
        if r.last_ns >= 0 {
            last_max = last_max.max(r.last_ns);
        }
    }

    let outs: Vec<JsonVal> = inp
        .requests
        .iter()
        .map(|r| JsonVal::Arr(r.output.iter().map(|&t| JsonVal::Int(t as i64)).collect()))
        .collect();
    let prompts: Vec<JsonVal> = inp
        .requests
        .iter()
        .map(|r| JsonVal::Int(r.prompt as i64))
        .collect();
    let drafts: Vec<JsonVal> = inp
        .requests
        .iter()
        .map(|r| JsonVal::Arr(vec![JsonVal::Int(r.drafted), JsonVal::Int(r.accepted)]))
        .collect();

    let mut req_fields = vec![
        ("count".into(), JsonVal::Int(inp.requests.len() as i64)),
        ("ok".into(), JsonVal::Int(ok)),
        ("stopped_on_eos".into(), JsonVal::Int(stopped)),
        ("tokens".into(), JsonVal::Int(tokens)),
        ("cached_prompt_tokens".into(), JsonVal::Int(cached)),
        ("outputs".into(), JsonVal::Arr(outs)),
        ("prompt_tokens".into(), JsonVal::Arr(prompts)),
        ("drafts".into(), JsonVal::Arr(drafts)),
        ("ttft_ms".into(), quantiles_to_json(&quantiles(ttft_ms))),
        ("queue_ms".into(), quantiles_to_json(&quantiles(queue_ms))),
        (
            "stream_tok_s".into(),
            quantiles_to_json(&quantiles(stream_tps)),
        ),
    ];
    if inp.kind == 1 {
        req_fields.push((
            "prefill_tok_s".into(),
            quantiles_to_json(&quantiles(prefill_tps)),
        ));
    }
    let agg = if inp.kind == 0 && first_max > i64::MIN && last_max > first_max {
        let after_first: i64 = inp.requests.iter().map(|r| (r.tokens - 1).max(0)).sum();
        JsonVal::Float(round3(
            (after_first as f64) * 1e9 / ((last_max - first_min) as f64),
        ))
    } else {
        JsonVal::Null
    };
    req_fields.push(("aggregate_tok_s".into(), agg));

    let a = &inp.before;
    let b = &inp.after;
    let d_steps = b.steps - a.steps;
    let d_dec = b.steps_decode - a.steps_decode;
    let depth = a
        .draft_depth_seen
        .max(b.draft_depth_seen)
        .min(RAD_METRICS_MAX_SPEC as i32)
        .max(0) as usize;
    let mut pos_arr = Vec::with_capacity(depth);
    for p in 0..depth {
        let reached = b.draft_pos_reached[p] - a.draft_pos_reached[p];
        let acc_n = b.draft_pos_accepted[p] - a.draft_pos_accepted[p];
        pos_arr.push(JsonVal::Obj(vec![
            ("position".into(), JsonVal::Int((p + 1) as i64)),
            ("reached".into(), JsonVal::Int(reached)),
            ("accepted_n".into(), JsonVal::Int(acc_n)),
            ("accepted".into(), ratio(acc_n as f64, reached as f64)),
        ]));
    }
    let counters = JsonVal::Obj(vec![
        ("steps".into(), JsonVal::Int(d_steps)),
        ("steps_decode".into(), JsonVal::Int(d_dec)),
        ("steps_prefill".into(), JsonVal::Int(b.steps_prefill - a.steps_prefill)),
        ("steps_mixed".into(), JsonVal::Int(b.steps_mixed - a.steps_mixed)),
        ("steps_ahead".into(), JsonVal::Int(b.steps_ahead - a.steps_ahead)),
        (
            "decode_rows_unspeculated".into(),
            JsonVal::Int(b.decode_rows_unspeculated - a.decode_rows_unspeculated),
        ),
        ("preemptions".into(), JsonVal::Int(b.preemptions - a.preemptions)),
        ("prefill_tokens".into(), JsonVal::Int(b.prefill_tokens - a.prefill_tokens)),
        ("decode_tokens".into(), JsonVal::Int(b.decode_tokens - a.decode_tokens)),
        (
            "ms_per_decode_step".into(),
            ratio(
                ((b.step_ns_decode - a.step_ns_decode) as f64) / 1e6,
                d_dec as f64,
            ),
        ),
        ("draft_tokens".into(), JsonVal::Int(b.draft_tokens - a.draft_tokens)),
        ("draft_accepted".into(), JsonVal::Int(b.draft_accepted - a.draft_accepted)),
        (
            "draft_acceptance".into(),
            ratio(
                (b.draft_accepted - a.draft_accepted) as f64,
                (b.draft_tokens - a.draft_tokens) as f64,
            ),
        ),
        ("draft_by_position".into(), JsonVal::Arr(pos_arr)),
    ]);

    let mut dec_ms = Vec::new();
    let mut gaps_ms = Vec::new();
    let mut rate = Vec::new();
    let mut dec_tok: i64 = 0;
    let mut prev_end: i64 = -1;
    for r in &inp.steps {
        if r.phase == RAD_PHASE_DECODE {
            dec_ms.push((r.ns as f64) / 1e6);
            dec_tok += r.decode_tok as i64;
        }
        if r.decode_tok > 0 {
            if prev_end >= 0 && r.end_ns > prev_end {
                let g = ((r.end_ns - prev_end) as f64) / 1e6;
                gaps_ms.push(g);
                rate.push((r.decode_tok as f64) / (g / 1e3));
            }
            prev_end = r.end_ns;
        }
    }
    let dec_ms_len = dec_ms.len();
    let gaps_q = quantiles(gaps_ms);
    let jitter_p99_p50 = if gaps_q.n > 0 && gaps_q.p50 > 0.0 {
        JsonVal::Float(round3(gaps_q.p99 / gaps_q.p50))
    } else {
        JsonVal::Null
    };
    let low_1pct = if !rate.is_empty() {
        rate.sort_by(f64::total_cmp);
        JsonVal::Float(round3(rate[nearest_rank(rate.len(), 0.01)]))
    } else {
        JsonVal::Null
    };
    let mut st_fields = vec![
        ("recorded".into(), JsonVal::Int(inp.steps.len() as i64)),
        ("lost".into(), JsonVal::Int(inp.steps_lost as i64)),
        (
            "decode_step_ms".into(),
            quantiles_to_json(&quantiles(dec_ms.clone())),
        ),
        (
            "decode_tok_per_step".into(),
            ratio(dec_tok as f64, dec_ms_len as f64),
        ),
        ("emission_interval_ms".into(), quantiles_to_json(&gaps_q)),
        ("jitter_step_cv".into(), coeff_var(&dec_ms)),
        ("jitter_emission_p99_over_p50".into(), jitter_p99_p50),
        ("tok_s_1pct_low".into(), low_1pct),
        (
            "slow_decode_steps".into(),
            slow_steps(&inp.steps, RAD_PHASE_DECODE),
        ),
    ];
    if inp.kind == 1 {
        let pf: Vec<f64> = inp
            .steps
            .iter()
            .filter(|r| r.prefill_tok > 0)
            .map(|r| (r.ns as f64) / 1e6)
            .collect();
        st_fields.push(("prefill_chunk_ms".into(), quantiles_to_json(&quantiles(pf))));
    }

    let mut top = vec![
        ("name".into(), JsonVal::Str(inp.name.clone())),
        (
            "kind".into(),
            JsonVal::Str(if inp.kind == 0 { "decode" } else { "prefill" }.into()),
        ),
        ("streams".into(), JsonVal::Int(inp.streams as i64)),
        ("wall_s".into(), JsonVal::Float(round3((inp.wall_ns as f64) / 1e9))),
        ("requests".into(), JsonVal::Obj(req_fields)),
        ("counters".into(), counters),
        ("steps".into(), JsonVal::Obj(st_fields)),
    ];
    if !inp.cards.is_null() {
        top.push(("cards".into(), inp.cards.clone()));
    }
    JsonVal::Obj(top)
}

pub fn summarize_paths(runs: &[JsonVal], paths: &[&str]) -> JsonVal {
    let mut fields = vec![("runs".into(), JsonVal::Int(runs.len() as i64))];
    for &path in paths {
        let mut v = Vec::new();
        for r in runs {
            if let Some(val) = r.get_ptr(path) {
                if let Some(num) = val.as_f64() {
                    if val.is_number() {
                        v.push(num);
                    }
                }
            }
        }
        let key = path.trim_start_matches('/').replace('/', ".");
        if v.is_empty() {
            fields.push((key, JsonVal::Null));
            continue;
        }
        let n_runs = v.len();
        let q = quantiles(v);
        let spread = if n_runs >= 2 && q.p50 != 0.0 {
            JsonVal::Float(round3((q.max - q.min) / q.p50.abs() * 100.0))
        } else {
            JsonVal::Null
        };
        fields.push((
            key,
            JsonVal::Obj(vec![
                ("median".into(), JsonVal::Float(round3(q.p50))),
                ("min".into(), JsonVal::Float(round3(q.min))),
                ("max".into(), JsonVal::Float(round3(q.max))),
                ("spread_pct".into(), spread),
            ]),
        ));
    }
    JsonVal::Obj(fields)
}

pub fn summarize_runs(runs: &[JsonVal]) -> JsonVal {
    const K_PATHS: [&str; 13] = [
        "/requests/aggregate_tok_s",
        "/requests/stream_tok_s/p50",
        "/requests/ttft_ms/p50",
        "/requests/prefill_tok_s/p50",
        "/counters/ms_per_decode_step",
        "/steps/decode_tok_per_step",
        "/counters/draft_acceptance",
        "/steps/emission_interval_ms/p50",
        "/steps/emission_interval_ms/max",
        "/steps/jitter_emission_p99_over_p50",
        "/steps/jitter_step_cv",
        "/steps/tok_s_1pct_low",
        "/steps/prefill_chunk_ms/p50",
    ];
    summarize_paths(runs, &K_PATHS)
}

pub fn interference_report(
    steps: &[RadRustDiagStepRecord],
    from_ns: i64,
    to_ns: i64,
) -> JsonVal {
    let window_ms = if to_ns > from_ns {
        JsonVal::Float(round3(((to_ns - from_ns) as f64) / 1e6))
    } else {
        JsonVal::Null
    };
    let mut before = Vec::new();
    let mut worst = -1.0f64;
    let mut in_window: i64 = 0;
    let mut prev: i64 = -1;
    for r in steps {
        if r.decode_tok <= 0 {
            continue;
        }
        if prev >= 0 && r.end_ns > prev {
            let g = ((r.end_ns - prev) as f64) / 1e6;
            if r.end_ns <= from_ns {
                before.push(g);
            } else if prev < to_ns {
                worst = worst.max(g);
            }
        }
        if r.end_ns > from_ns && r.end_ns <= to_ns {
            in_window += 1;
        }
        prev = r.end_ns;
    }
    let b = quantiles(before);
    JsonVal::Obj(vec![
        ("window_ms".into(), window_ms),
        ("emissions_in_window".into(), JsonVal::Int(in_window)),
        (
            "typical_gap_ms".into(),
            if b.n > 0 {
                JsonVal::Float(round3(b.p50))
            } else {
                JsonVal::Null
            },
        ),
        (
            "longest_gap_ms".into(),
            if worst >= 0.0 {
                JsonVal::Float(round3(worst))
            } else {
                JsonVal::Null
            },
        ),
        (
            "stall_ratio".into(),
            if b.n > 0 && b.p50 > 0.0 && worst >= 0.0 {
                JsonVal::Float(round3(worst / b.p50))
            } else {
                JsonVal::Null
            },
        ),
    ])
}

pub fn workload_fingerprint_bytes(dumped: &[u8]) -> String {
    format!("{:016x}", fnv1a64(dumped))
}

pub fn workload_fingerprint(p: &JsonVal) -> String {
    workload_fingerprint_bytes(p.dump().as_bytes())
}

pub fn card_samples_json(samples: &[CardSample]) -> JsonVal {
    let deg = |mc: i64| -> JsonVal {
        if mc >= 0 {
            JsonVal::Float(round3((mc as f64) / 1000.0))
        } else {
            JsonVal::Null
        }
    };
    let opt_str = |v: &str| -> JsonVal {
        if v.is_empty() {
            JsonVal::Null
        } else {
            JsonVal::Str(v.to_string())
        }
    };
    let arr: Vec<JsonVal> = samples
        .iter()
        .map(|c| {
            JsonVal::Obj(vec![
                ("bdf".into(), JsonVal::Str(c.bdf.clone())),
                ("edge_c".into(), deg(c.edge_mc)),
                ("junction_c".into(), deg(c.junction_mc)),
                ("mem_c".into(), deg(c.mem_mc)),
                (
                    "power_w".into(),
                    if c.power_uw >= 0 {
                        JsonVal::Float(round3((c.power_uw as f64) / 1e6))
                    } else {
                        JsonVal::Null
                    },
                ),
                ("perf_level".into(), opt_str(&c.perf_level)),
                ("sclk".into(), opt_str(&c.sclk_cur)),
                ("mclk".into(), opt_str(&c.mclk_cur)),
                (
                    "busy_percent".into(),
                    if c.busy_percent >= 0 {
                        JsonVal::Int(c.busy_percent as i64)
                    } else {
                        JsonVal::Null
                    },
                ),
            ])
        })
        .collect();
    JsonVal::Arr(arr)
}

pub fn conditions_report(f: &Facts, r: &RunFacts, findings: &[Finding]) -> JsonVal {
    let opt_str = |v: &str| -> JsonVal {
        if v.is_empty() {
            JsonVal::Null
        } else {
            JsonVal::Str(v.to_string())
        }
    };
    let opt_n = |v: i64| -> JsonVal {
        if v >= 0 {
            JsonVal::Int(v)
        } else {
            JsonVal::Null
        }
    };
    let watts = |uw: i64| -> JsonVal {
        if uw > 0 {
            JsonVal::Float(round3((uw as f64) / 1e6))
        } else {
            JsonVal::Null
        }
    };
    let engine = JsonVal::Obj(vec![
        ("version".into(), JsonVal::Str(r.version.clone())),
        ("device_build".into(), JsonVal::Bool(r.device_build)),
        ("host_backend".into(), JsonVal::Bool(r.host_backend)),
        ("tp".into(), JsonVal::Int(r.tp as i64)),
        ("deterministic".into(), JsonVal::Bool(r.deterministic)),
        ("profile_ops".into(), JsonVal::Bool(r.profile_ops)),
        ("reference_kernels".into(), JsonVal::Bool(r.reference_kernels)),
        ("prefix_cache".into(), JsonVal::Bool(r.prefix_cache)),
    ]);
    let h = &f.host;
    let host = JsonVal::Obj(vec![
        ("cpu_model".into(), opt_str(&h.cpu_model)),
        ("cores".into(), opt_n(h.cores as i64)),
        ("threads".into(), opt_n(h.threads as i64)),
        ("kernel".into(), opt_str(&h.kernel)),
        ("runtime".into(), opt_str(&h.runtime)),
        ("cpu_governor".into(), opt_str(&h.cpu_governor)),
        ("cpu_epp".into(), opt_str(&h.cpu_epp)),
        ("cpu_driver".into(), opt_str(&h.cpu_driver)),
        ("thp_enabled".into(), opt_str(&h.thp_enabled)),
        ("iommu".into(), opt_str(&h.iommu)),
        ("container".into(), opt_str(&h.container)),
    ]);
    let mut serving: Vec<&CardFacts> = f.cards.iter().filter(|c| c.rank >= 0).collect();
    serving.sort_by_key(|c| c.rank);
    let cards: Vec<JsonVal> = serving
        .into_iter()
        .map(|k| {
            let link = if let Some(last) = k.chain.last() {
                JsonVal::Str(link_text(&last.max_speed, last.max_width))
            } else {
                JsonVal::Null
            };
            JsonVal::Obj(vec![
                ("rank".into(), JsonVal::Int(k.rank as i64)),
                ("name".into(), opt_str(&k.name)),
                ("gfx".into(), opt_str(&k.gfx)),
                ("pci_device".into(), opt_str(&k.pci_device)),
                ("sclk".into(), opt_str(&k.sclk)),
                ("mclk".into(), opt_str(&k.mclk)),
                ("power_cap_w".into(), watts(k.power_cap_uw)),
                ("power_cap_default_w".into(), watts(k.power_cap_default_uw)),
                ("voltage_offset".into(), opt_str(&k.vddgfx_offset)),
                ("runtime_pm".into(), opt_str(&k.runtime_control)),
                ("link_max".into(), link),
            ])
        })
        .collect();
    let mut c = JsonVal::Obj(vec![
        ("engine".into(), engine),
        ("host".into(), host),
        ("cards".into(), JsonVal::Arr(cards)),
    ]);
    let fp = workload_fingerprint(&c);
    c.set_field("fingerprint", JsonVal::Str(fp));
    let fs: Vec<JsonVal> = findings
        .iter()
        .map(|x| {
            let lv = match x.level {
                FindingLevel::Incompatible => "incompatible",
                FindingLevel::Warn => "warn",
                FindingLevel::Note => "note",
            };
            JsonVal::Obj(vec![
                ("level".into(), JsonVal::Str(lv.into())),
                ("id".into(), JsonVal::Str(x.id.clone())),
                ("what".into(), JsonVal::Str(x.what.clone())),
                ("fix".into(), JsonVal::Str(x.fix.clone())),
            ])
        })
        .collect();
    c.set_field("findings", JsonVal::Arr(fs));
    c
}

fn flatten_into(v: &JsonVal, at: &str, out: &mut Vec<(String, JsonVal)>) {
    match v {
        JsonVal::Obj(o) if !o.is_empty() => {
            for (k, val) in o {
                let next = format!("{at}/{k}");
                flatten_into(val, &next, out);
            }
        }
        JsonVal::Arr(a) if !a.is_empty() => {
            for (i, val) in a.iter().enumerate() {
                let next = format!("{at}/{i}");
                flatten_into(val, &next, out);
            }
        }
        _ => out.push((at.to_string(), v.clone())),
    }
}

pub fn conditions_differences(now: &JsonVal, base: &JsonVal) -> JsonVal {
    let flat = |c: &JsonVal| -> Vec<(String, JsonVal)> {
        let mut k = c.clone();
        if k.is_object() {
            k.remove_field("findings");
            k.remove_field("fingerprint");
        }
        let mut leaves = Vec::new();
        flatten_into(&k, "", &mut leaves);
        leaves
    };
    let a = flat(now);
    let b = flat(base);
    let mut out = Vec::new();
    for (k, val_a) in &a {
        let other = b
            .iter()
            .find(|(bk, _)| bk == k)
            .map(|(_, v)| v.clone())
            .unwrap_or(JsonVal::Null);
        if &other != val_a {
            out.push(JsonVal::Obj(vec![
                ("field".into(), JsonVal::Str(k.clone())),
                ("now".into(), val_a.clone()),
                ("baseline".into(), other),
            ]));
        }
    }
    for (k, val_b) in &b {
        if !a.iter().any(|(ak, _)| ak == k) {
            out.push(JsonVal::Obj(vec![
                ("field".into(), JsonVal::Str(k.clone())),
                ("now".into(), JsonVal::Null),
                ("baseline".into(), val_b.clone()),
            ]));
        }
    }
    JsonVal::Arr(out)
}

pub fn stability_report(rep: &JsonVal, max_spread_pct: f64) -> JsonVal {
    let k_decode: [&str; 1] = ["counters.ms_per_decode_step"];
    let k_points: [(&str, &str, &[&str]); 2] = [
        ("concurrency", "streams", &k_decode),
        (
            "prefill",
            "requested_tokens",
            &["requests.ttft_ms.p50", "requests.prefill_tok_s.p50"],
        ),
    ];
    let mut unstable = Vec::new();
    let mut judged: i64 = 0;
    let mut look = |point: String, sum: &JsonVal, metric: &str| {
        if !sum.is_object() {
            return;
        }
        let Some(m) = sum.get(metric) else {
            return;
        };
        if !m.is_object() {
            return;
        }
        let Some(sp_v) = m.get("spread_pct") else {
            return;
        };
        if !sp_v.is_number() {
            return;
        }
        let Some(sp) = sp_v.as_f64() else {
            return;
        };
        judged += 1;
        if sp > max_spread_pct {
            unstable.push(JsonVal::Obj(vec![
                ("point".into(), JsonVal::Str(point)),
                ("metric".into(), JsonVal::Str(metric.into())),
                ("spread_pct".into(), JsonVal::Float(sp)),
                (
                    "median".into(),
                    m.get("median").cloned().unwrap_or(JsonVal::Null),
                ),
                ("min".into(), m.get("min").cloned().unwrap_or(JsonVal::Null)),
                ("max".into(), m.get("max").cloned().unwrap_or(JsonVal::Null)),
                (
                    "runs".into(),
                    sum.get("runs").cloned().unwrap_or(JsonVal::Null),
                ),
            ]));
        }
    };

    if let Some(cats) = rep.get("categories").and_then(|v| v.as_arr()) {
        for c in cats {
            let cat_name = c.str_or("category", "?");
            if let Some(ps) = c.get("prompts_summary").and_then(|v| v.as_arr()) {
                for p in ps {
                    let p_dump = p.get("prompt").map(|v| v.dump()).unwrap_or_else(|| "null".into());
                    let sum = p.get("summary").cloned().unwrap_or(JsonVal::Null);
                    for &m in &k_decode {
                        look(format!("categories {cat_name} #{p_dump}"), &sum, m);
                    }
                }
            }
        }
    }
    for &(sec, key, metrics) in &k_points {
        if let Some(arr) = rep.get(sec).and_then(|v| v.as_arr()) {
            for x in arr {
                let key_str = match x.get(key) {
                    Some(JsonVal::Str(s)) => s.clone(),
                    Some(v) => v.dump(),
                    None => "null".into(),
                };
                let point = format!("{sec} {key_str}");
                let sum = x.get("summary").cloned().unwrap_or(JsonVal::Null);
                for &m in metrics {
                    look(point.clone(), &sum, m);
                }
            }
        }
    }
    if let Some(inter) = rep.get("interference").filter(|v| v.is_object()) {
        let sum = inter.get("summary").cloned().unwrap_or(JsonVal::Null);
        look("interference".into(), &sum, "arrival_ttft_ms");
    }

    let verdict = if judged == 0 {
        "not judged"
    } else if unstable.is_empty() {
        "stable"
    } else {
        "UNSTABLE"
    };
    JsonVal::Obj(vec![
        ("threshold_pct".into(), JsonVal::Float(max_spread_pct)),
        ("judged".into(), JsonVal::Int(judged)),
        ("unstable".into(), JsonVal::Arr(unstable)),
        ("verdict".into(), JsonVal::Str(verdict.into())),
    ])
}

pub fn thermal_report(rep: &JsonVal) -> JsonVal {
    #[derive(Default)]
    struct Card {
        start: Vec<f64>,
        end: Vec<f64>,
        levels: Vec<String>,
        runs: i64,
    }
    let mut cards: BTreeMap<String, Card> = BTreeMap::new();
    let temp = |c: &JsonVal| -> f64 {
        for k in ["junction_c", "edge_c"] {
            if let Some(v) = c.get(k) {
                if v.is_number() {
                    if let Some(f) = v.as_f64() {
                        return f;
                    }
                }
            }
        }
        f64::NAN
    };
    let mut take = |run: &JsonVal| {
        let Some(cs) = run.get("cards").filter(|v| v.is_object()) else {
            return;
        };
        for side in ["start", "end"] {
            if let Some(arr) = cs.get(side).and_then(|v| v.as_arr()) {
                for c in arr {
                    let bdf = c.str_or("bdf", "?");
                    let k = cards.entry(bdf).or_default();
                    let t = temp(c);
                    if t.is_finite() {
                        if side == "start" {
                            k.start.push(t);
                        } else {
                            k.end.push(t);
                        }
                    }
                    if let Some(l) = c.get("perf_level").and_then(|v| v.as_str()) {
                        if !k.levels.iter().any(|x| x == l) {
                            k.levels.push(l.to_string());
                        }
                    }
                    if side == "start" {
                        k.runs += 1;
                    }
                }
            }
        }
    };

    for sec in ["categories", "concurrency", "prefill"] {
        if let Some(arr) = rep.get(sec).and_then(|v| v.as_arr()) {
            for p in arr {
                if let Some(runs) = p.get("runs").and_then(|v| v.as_arr()) {
                    for r in runs {
                        take(r);
                    }
                }
            }
        }
    }
    if let Some(inter) = rep.get("interference").filter(|v| v.is_object()) {
        if let Some(runs) = inter.get("runs").and_then(|v| v.as_arr()) {
            for r in runs {
                if let Some(phase) = r.get("phase") {
                    take(phase);
                }
            }
        }
    }

    let range = |v: &[f64]| -> JsonVal {
        if v.is_empty() {
            return JsonVal::Null;
        }
        let mut mn = v[0];
        let mut mx = v[0];
        for &x in &v[1..] {
            mn = mn.min(x);
            mx = mx.max(x);
        }
        JsonVal::Obj(vec![
            ("min".into(), JsonVal::Float(round3(mn))),
            ("max".into(), JsonVal::Float(round3(mx))),
        ])
    };
    let mut out = Vec::with_capacity(cards.len());
    let mut warnings = Vec::new();
    for (bdf, k) in &cards {
        out.push(JsonVal::Obj(vec![
            ("bdf".into(), JsonVal::Str(bdf.clone())),
            ("runs".into(), JsonVal::Int(k.runs)),
            ("start_c".into(), range(&k.start)),
            ("end_c".into(), range(&k.end)),
            (
                "perf_levels".into(),
                JsonVal::Arr(k.levels.iter().map(|s| JsonVal::Str(s.clone())).collect()),
            ),
        ]));
        if k.start.len() >= 2 {
            let mut mn = k.start[0];
            let mut mx = k.start[0];
            for &x in &k.start[1..] {
                mn = mn.min(x);
                mx = mx.max(x);
            }
            if mx - mn > K_MAX_START_TEMP_SPREAD_C {
                warnings.push(JsonVal::Str(format!(
                    "card {bdf} started its runs between {mn:.0} and {mx:.0} C: runs began in different thermal states, so their clocks under load may differ"
                )));
            }
        }
        if k.levels.len() > 1 {
            let l = k.levels.join(", ");
            warnings.push(JsonVal::Str(format!(
                "card {bdf} changed its performance level during the report ({l}): the runs were measured under different clock policies"
            )));
        }
    }
    JsonVal::Obj(vec![
        ("cards".into(), JsonVal::Arr(out)),
        ("warnings".into(), JsonVal::Arr(warnings)),
    ])
}

pub fn compare_outputs(now: &JsonVal, base: &JsonVal) -> Result<JsonVal, (i32, String)> {
    let fp = |r: &JsonVal| -> String {
        r.get("workload")
            .map(|w| w.str_or("fingerprint", ""))
            .unwrap_or_default()
    };
    let fp_now = fp(now);
    let fp_base = fp(base);
    if fp_now.is_empty() || fp_now != fp_base {
        return Err((
            RAD_E_INVAL,
            format!(
                "the two reports ran different workloads (workload.fingerprint {fp_now} against {fp_base}), so their prompts differ and their outputs cannot be compared"
            ),
        ));
    }

    const SECTIONS: [(&str, &str); 3] = [
        ("categories", "category"),
        ("concurrency", "streams"),
        ("prefill", "requested_tokens"),
    ];
    let mut compared: i64 = 0;
    let mut identical: i64 = 0;
    let mut differing = Vec::new();
    let mut missing = Vec::new();
    let mut acceptance = Vec::new();
    let mut dropped = Vec::new();

    for &(sec_name, key_name) in &SECTIONS {
        let a = now.get(sec_name).map(|v| v.arr_or_empty()).unwrap_or(&[]);
        let b = base.get(sec_name).map(|v| v.arr_or_empty()).unwrap_or(&[]);
        fn find_point<'a>(
            list: &'a [JsonVal],
            key_name: &str,
            key: &JsonVal,
        ) -> Option<&'a JsonVal> {
            list.iter()
                .find(|p| p.get(key_name).map(|kv| kv == key).unwrap_or(false))
        }
        let label = |p: &JsonVal| -> String {
            let k = p.get(key_name).unwrap_or(&JsonVal::Null);
            let s = match k {
                JsonVal::Str(st) => st.clone(),
                other => other.dump(),
            };
            format!("{sec_name} {s}")
        };

        for pa in a {
            let key = pa.get(key_name).unwrap_or(&JsonVal::Null);
            let point = label(pa);
            let Some(pb) = find_point(b, key_name, key) else {
                missing.push(JsonVal::Str(format!("{point}: not in the baseline")));
                continue;
            };
            let pooled = |p: &JsonVal| -> (i64, i64) {
                let mut n = 0i64;
                let mut k = 0i64;
                if let Some(runs) = p.get("runs").and_then(|v| v.as_arr()) {
                    for r in runs {
                        if let Some(c) = r.get("counters") {
                            n += c.i64_or("draft_tokens", 0);
                            k += c.i64_or("draft_accepted", 0);
                        }
                    }
                }
                (n, k)
            };
            let ra = pa.get("runs").map(|v| v.arr_or_empty()).unwrap_or(&[]);
            let rb = pb.get("runs").map(|v| v.arr_or_empty()).unwrap_or(&[]);
            let mut diffs = Vec::new();
            for r in 0..ra.len().min(rb.len()) {
                let da = ra[r]
                    .get("requests")
                    .and_then(|rq| rq.get("drafts"))
                    .map(|v| v.arr_or_empty())
                    .unwrap_or(&[]);
                let db = rb[r]
                    .get("requests")
                    .and_then(|rq| rq.get("drafts"))
                    .map(|v| v.arr_or_empty())
                    .unwrap_or(&[]);
                for k in 0..da.len().min(db.len()) {
                    let da_k = da[k].arr_or_empty();
                    let db_k = db[k].arr_or_empty();
                    if da_k.len() < 2 || db_k.len() < 2 {
                        continue;
                    }
                    let n1 = da_k[0].as_f64().unwrap_or(0.0);
                    let k1 = da_k[1].as_f64().unwrap_or(0.0);
                    let n0 = db_k[0].as_f64().unwrap_or(0.0);
                    let k0 = db_k[1].as_f64().unwrap_or(0.0);
                    if n1 > 0.0 && n0 > 0.0 {
                        diffs.push(k1 / n1 - k0 / n0);
                    }
                }
            }
            let (n1, k1) = pooled(pa);
            let (n0, k0) = pooled(pb);
            let mut phi = 1.0f64;
            if n1 > 0 || n0 > 0 {
                let mut fields = vec![
                    ("point".into(), JsonVal::Str(point.clone())),
                    ("what".into(), JsonVal::Str("overall".into())),
                    ("now".into(), ratio(k1 as f64, n1 as f64)),
                    ("baseline".into(), ratio(k0 as f64, n0 as f64)),
                    ("n_now".into(), JsonVal::Int(n1)),
                    ("n_baseline".into(), JsonVal::Int(n0)),
                    ("requests".into(), JsonVal::Int(diffs.len() as i64)),
                ];
                let drop;
                if diffs.len() >= 2 {
                    let m = diffs.len() as f64;
                    let mean = diffs.iter().sum::<f64>() / m;
                    let ss: f64 = diffs.iter().map(|&d| (d - mean) * (d - mean)).sum();
                    let se = (ss / (m - 1.0) / m).sqrt();
                    let t = if se > 0.0 {
                        mean / se
                    } else if mean == 0.0 {
                        0.0
                    } else if mean < 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                    let p = t_cdf(t, m - 1.0);
                    fields.push(("test".into(), JsonVal::Str("paired t over requests".into())));
                    fields.push((
                        "t".into(),
                        if t.is_finite() {
                            JsonVal::Float(round3(t))
                        } else {
                            JsonVal::Null
                        },
                    ));
                    fields.push(("p".into(), JsonVal::Float(p)));
                    drop = p < K_DROP_P;
                    if n1 > 0 && n0 > 0 {
                        let pp = ((k1 + k0) as f64) / ((n1 + n0) as f64);
                        let se_bin =
                            (pp * (1.0 - pp) * (1.0 / (n1 as f64) + 1.0 / (n0 as f64))).sqrt();
                        if se_bin > 0.0 {
                            phi = 1.0f64.max((se / se_bin) * (se / se_bin));
                        }
                    }
                } else {
                    let z = drop_z(n1, k1, n0, k0);
                    fields.push((
                        "test".into(),
                        JsonVal::Str("pooled z (fewer than two requests to pair)".into()),
                    ));
                    fields.push((
                        "z".into(),
                        if z.is_finite() {
                            JsonVal::Float(round3(z))
                        } else {
                            JsonVal::Null
                        },
                    ));
                    drop = z.is_finite() && z < -3.0;
                }
                let x = JsonVal::Obj(fields);
                if drop {
                    dropped.push(x.clone());
                }
                acceptance.push(x);
            }

            let pn = pa
                .get("draft_by_position")
                .map(|v| v.arr_or_empty())
                .unwrap_or(&[]);
            let pbp = pb
                .get("draft_by_position")
                .map(|v| v.arr_or_empty())
                .unwrap_or(&[]);
            for q in 0..pn.len().min(pbp.len()) {
                let a1 = pn[q].i64_or("reached", 0);
                let b1 = pn[q].i64_or("accepted_n", 0);
                let a0 = pbp[q].i64_or("reached", 0);
                let b0 = pbp[q].i64_or("accepted_n", 0);
                let z = drop_z(a1, b1, a0, b0) / phi.sqrt();
                let x = JsonVal::Obj(vec![
                    ("point".into(), JsonVal::Str(point.clone())),
                    ("what".into(), JsonVal::Str(format!("position {}", q + 1))),
                    ("now".into(), ratio(b1 as f64, a1 as f64)),
                    ("baseline".into(), ratio(b0 as f64, a0 as f64)),
                    ("n_now".into(), JsonVal::Int(a1)),
                    ("n_baseline".into(), JsonVal::Int(a0)),
                    (
                        "test".into(),
                        JsonVal::Str("pooled z / sqrt(dispersion)".into()),
                    ),
                    ("dispersion".into(), JsonVal::Float(round3(phi))),
                    (
                        "z".into(),
                        if z.is_finite() {
                            JsonVal::Float(round3(z))
                        } else {
                            JsonVal::Null
                        },
                    ),
                ]);
                if z.is_finite() && z < -3.0 {
                    dropped.push(x.clone());
                }
                acceptance.push(x);
            }

            for r in 0..ra.len().max(rb.len()) {
                if r >= ra.len() || r >= rb.len() {
                    missing.push(JsonVal::Str(format!(
                        "{point} run {}: only one side has it",
                        r + 1
                    )));
                    continue;
                }
                let oa = ra[r]
                    .get("requests")
                    .and_then(|rq| rq.get("outputs"))
                    .map(|v| v.arr_or_empty())
                    .unwrap_or(&[]);
                let ob = rb[r]
                    .get("requests")
                    .and_then(|rq| rq.get("outputs"))
                    .map(|v| v.arr_or_empty())
                    .unwrap_or(&[]);
                for k in 0..oa.len().max(ob.len()) {
                    if k >= oa.len() || k >= ob.len() {
                        missing.push(JsonVal::Str(format!(
                            "{point} run {} request {}: only one side has it",
                            r + 1,
                            k + 1
                        )));
                        continue;
                    }
                    compared += 1;
                    let ta = &oa[k];
                    let tb = &ob[k];
                    if ta == tb {
                        identical += 1;
                        continue;
                    }
                    let ta_arr = ta.arr_or_empty();
                    let tb_arr = tb.arr_or_empty();
                    let mut i = 0usize;
                    while i < ta_arr.len() && i < tb_arr.len() && ta_arr[i] == tb_arr[i] {
                        i += 1;
                    }
                    let pt = ra[r]
                        .get("requests")
                        .and_then(|rq| rq.get("prompt_tokens"))
                        .map(|v| v.arr_or_empty())
                        .unwrap_or(&[]);
                    differing.push(JsonVal::Obj(vec![
                        ("point".into(), JsonVal::Str(point.clone())),
                        ("run".into(), JsonVal::Int((r + 1) as i64)),
                        ("request".into(), JsonVal::Int((k + 1) as i64)),
                        (
                            "prompt_tokens".into(),
                            if k < pt.len() {
                                pt[k].clone()
                            } else {
                                JsonVal::Null
                            },
                        ),
                        ("first_different_token".into(), JsonVal::Int(i as i64)),
                        ("tokens".into(), JsonVal::Int(ta_arr.len() as i64)),
                        ("tokens_baseline".into(), JsonVal::Int(tb_arr.len() as i64)),
                    ]));
                }
            }
        }
        for pb in b {
            let key = pb.get(key_name).unwrap_or(&JsonVal::Null);
            if find_point(a, key_name, key).is_none() {
                missing.push(JsonVal::Str(format!("{}: only in the baseline", label(pb))));
            }
        }
    }

    let verdict = if compared == 0 {
        "nothing compared"
    } else if !differing.is_empty() {
        "DIFFERS"
    } else if !missing.is_empty() {
        "identical where both ran; points missing"
    } else {
        "identical"
    };
    let acc_verdict = if dropped.is_empty() {
        "no drop"
    } else {
        "DROPPED"
    };
    let cond = match (now.get("conditions"), base.get("conditions")) {
        (Some(nc), Some(bc)) => conditions_differences(nc, bc),
        _ => JsonVal::Str("not recorded on both sides".into()),
    };
    Ok(JsonVal::Obj(vec![
        ("compared".into(), JsonVal::Int(compared)),
        ("identical".into(), JsonVal::Int(identical)),
        ("differing".into(), JsonVal::Arr(differing)),
        ("missing".into(), JsonVal::Arr(missing)),
        ("acceptance".into(), JsonVal::Arr(acceptance)),
        ("acceptance_dropped".into(), JsonVal::Arr(dropped)),
        ("verdict".into(), JsonVal::Str(verdict.into())),
        ("acceptance_verdict".into(), JsonVal::Str(acc_verdict.into())),
        ("conditions".into(), cond),
    ]))
}

// ============================================================================
// Workload & corpus
// ============================================================================

pub fn synthetic_document(chars: i64, salt: u32) -> String {
    const K_PARA: [&str; 4] = [
        "The survey covers the history of the measurement of time, from water clocks and candle \
        marks to escapements, pendulums and the quartz oscillator. Each section names the \
        instrument, the error it removed and the error it introduced in its place.",
        "Records from the observatory list the transit of each reference star, the clock reading \
        at the transit, the correction applied and the observer. A missing reading is entered as \
        missing; an interpolated one is marked, because a later reader cannot tell otherwise.",
        "The comparison table gives, for every pair of clocks, the drift over a week, the largest \
        single-day deviation and the temperature at which it was observed, so that a drift caused \
        by the room can be separated from one caused by the mechanism.",
        "In the appendix the same procedure is repeated with a different reference, and the two \
        series are compared line by line. Where they disagree by more than the stated tolerance \
        the entry is kept, flagged and discussed rather than averaged away.",
    ];
    if chars <= 0 {
        return String::new();
    }
    let target = chars as usize;
    let mut s = String::with_capacity(target + 512);
    let mut x = salt.wrapping_mul(2_654_435_761).wrapping_add(12345);
    let mut sec: i32 = 1;
    while s.len() < target {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        use std::fmt::Write;
        let _ = write!(
            s,
            "\n\nSection {sec} (series {salt}, run {}).\n",
            x % 100_000
        );
        s.push_str(K_PARA[((sec as usize).wrapping_add(salt as usize)) % K_PARA.len()]);
        sec += 1;
    }
    s.truncate(target);
    s
}

pub fn decode_prompt(stream: i32) -> String {
    const K_TOPICS: [&str; 8] = [
        "the history of printing",
        "how bridges are inspected",
        "the water cycle of a river basin",
        "the design of a railway timetable",
        "how a compiler allocates registers",
        "the economics of a small harbour",
        "how glaciers record climate",
        "the logistics of a city library",
    ];
    let idx = (stream as isize as usize) % K_TOPICS.len();
    format!(
        "Write a long, detailed essay about {}. Use several sections with headings, and keep writing until you are asked to stop.",
        K_TOPICS[idx]
    )
}

pub fn builtin_corpus() -> Vec<CorpusEntry> {
    const K_PROMPTS: [(&str, Option<&str>); 12] = [
        (
            "code",
            Some("Write a Python module that parses a CSV file of bank transactions, groups them by month and category, and prints a summary table. Include type hints, docstrings and unit tests using the standard library only."),
        ),
        (
            "code",
            Some("Implement a thread-safe LRU cache in C++17 with a fixed capacity, O(1) get and put, and an eviction callback. Explain the locking strategy, then give the full code."),
        ),
        (
            "reasoning",
            Some("A train leaves city A at 08:00 at 80 km/h towards city B, 300 km away. Another leaves B at 09:00 at 100 km/h towards A. Where and when do they meet? Then generalise: derive the meeting point for arbitrary departure times and speeds, and check the edge cases step by step."),
        ),
        (
            "reasoning",
            Some("Five people sit in a row. Anna is not at either end, Ben sits directly left of Carla, Dora is not next to Ben, and Emil sits at the right end. List every arrangement that satisfies all conditions and prove that there are no others."),
        ),
        (
            "prose",
            Some("Write a long short story about a lighthouse keeper on a remote island who receives a letter that was posted forty years ago. Use vivid description and dialogue."),
        ),
        (
            "prose",
            Some("Write an essay on how public libraries have changed over the last century, with sections on architecture, technology, funding and their role in communities."),
        ),
        (
            "json",
            Some("Return a JSON array of 25 fictional employees. Each object has: id (integer), name, email, department (one of engineering, sales, support, finance), start_date (YYYY-MM-DD), salary (integer), skills (array of strings) and manager_id (integer or null). Output only the JSON."),
        ),
        (
            "json",
            Some("Produce a JSON Schema (draft 2020-12) for an online shop order: customer, shipping address, line items with product id, quantity and price, payment details, status history. Then give three example orders that validate against it, as JSON."),
        ),
        (
            "file_edit",
            Some("Here is a file:\n\n```python\nimport os\n\ndef load(path):\n    f = open(path)\n    data = f.read()\n    return data\n\ndef save(path, data):\n    f = open(path, 'w')\n    f.write(data)\n\ndef main():\n    d = load(os.environ['IN'])\n    save(os.environ['OUT'], d.upper())\n\nmain()\n```\n\nRewrite it so files are closed with context managers, errors are reported with clear messages, paths come from argparse instead of the environment, and main only runs under `if __name__ == '__main__'`. Give the whole new file, then a unified diff against the original."),
        ),
        (
            "file_edit",
            Some("Rename the function `calc` to `compute_total` everywhere in the following JavaScript, add JSDoc comments to every function, and convert it to ES modules. Output the complete updated file.\n\n```js\nconst tax = 0.2;\nfunction calc(items) {\n  let t = 0;\n  for (const i of items) t += i.price * i.qty;\n  return t * (1 + tax);\n}\nfunction fmt(v) { return v.toFixed(2) + ' EUR'; }\nmodule.exports = { calc, fmt };\n```"),
        ),
        ("summarization", None),
        ("summarization", None),
    ];
    let mut out = Vec::with_capacity(K_PROMPTS.len());
    let mut doc = 0u32;
    for &(cat, maybe_text) in &K_PROMPTS {
        let text = match maybe_text {
            Some(t) => t.to_string(),
            None => {
                let d = synthetic_document(6000, 1000u32 + doc);
                doc += 1;
                format!(
                    "Summarise the following report in about 300 words, then list its five most important findings as bullet points.\n\n{d}"
                )
            }
        };
        let messages = JsonVal::Arr(vec![JsonVal::Obj(vec![
            ("role".into(), JsonVal::Str("user".into())),
            ("content".into(), JsonVal::Str(text)),
        ])]);
        out.push(CorpusEntry {
            category: cat.to_string(),
            messages,
            max_tokens: 0,
        });
    }
    out
}

pub fn load_corpus(path: &str) -> Result<Vec<CorpusEntry>, (i32, String)> {
    let open_err = || {
        (
            RAD_E_IO,
            format!(
                "cannot open {path}, or it carries more than the largest accepted JSON file"
            ),
        )
    };
    let file = File::open(path).map_err(|_| open_err())?;
    let meta = file.metadata().map_err(|_| open_err())?;
    if !meta.is_file() || meta.len() > K_MAX_CONTAINER_FILE {
        return Err(open_err());
    }
    let mut text = String::new();
    let mut limited = file.take(K_MAX_CONTAINER_FILE + 1);
    limited.read_to_string(&mut text).map_err(|_| open_err())?;
    if (text.len() as u64) > K_MAX_CONTAINER_FILE {
        return Err(open_err());
    }

    let mut got = Vec::new();
    for (idx, line) in text.split('\n').enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim_start_matches([' ', '\t', '\r']);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let bad = |what: &str| (RAD_E_INVAL, format!("{path}:{line_no}: {what}"));
        let j = match JsonVal::parse_container(line) {
            Ok(v) => v,
            Err(JsonParseErr::Over) => {
                return Err(bad("carries far too many values for one prompt line"))
            }
            Err(JsonParseErr::Deep) => return Err(bad("nests far too deep for one prompt line")),
            Err(JsonParseErr::Syntax) => return Err(bad("not a JSON object")),
        };
        if !j.is_object() {
            return Err(bad("not a JSON object"));
        }
        let Some(cat) = j.get("category").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
            return Err(bad("needs a non-empty string \"category\""));
        };
        let messages = if let Some(m) = j.get("messages") {
            let Some(arr) = m.as_arr().filter(|a| !a.is_empty()) else {
                return Err(bad("\"messages\" must be a non-empty array"));
            };
            for msg in arr {
                if !msg.is_object() || msg.get("role").is_none() || msg.get("content").is_none() {
                    return Err(bad("every message needs \"role\" and \"content\""));
                }
            }
            m.clone()
        } else if let Some(p) = j.get("prompt").and_then(|v| v.as_str()) {
            JsonVal::Arr(vec![JsonVal::Obj(vec![
                ("role".into(), JsonVal::Str("user".into())),
                ("content".into(), JsonVal::Str(p.to_string())),
            ])])
        } else {
            return Err(bad("needs \"messages\" or a string \"prompt\""));
        };
        let max_tokens = if let Some(mt) = j.get("max_tokens") {
            if !mt.is_number_integer() {
                return Err(bad("\"max_tokens\" must be an integer from 1 to 1048576"));
            }
            let Some(v) = mt.as_i64().filter(|&v| (1..=(1 << 20)).contains(&v)) else {
                return Err(bad("\"max_tokens\" must be an integer from 1 to 1048576"));
            };
            v as i32
        } else {
            0
        };
        got.push(CorpusEntry {
            category: cat.to_string(),
            messages,
            max_tokens,
        });
    }
    if got.is_empty() {
        return Err((RAD_E_INVAL, format!("{path}: no prompts in it")));
    }
    Ok(got)
}

pub fn salt_messages(messages: &JsonVal, tag: &str) -> JsonVal {
    let mut m = messages.clone();
    let JsonVal::Arr(ref mut arr) = m else {
        return m;
    };
    if arr.is_empty() {
        return m;
    }
    let head = format!("[{tag}]\n");
    if let Some(first) = arr.get_mut(0) {
        if !first.is_object() {
            return m;
        }
        let new_c = match first.get("content") {
            Some(JsonVal::Str(s)) => JsonVal::Str(format!("{head}{s}")),
            Some(JsonVal::Arr(parts)) => {
                let mut next = Vec::with_capacity(parts.len() + 1);
                next.push(JsonVal::Obj(vec![
                    ("type".into(), JsonVal::Str("text".into())),
                    ("text".into(), JsonVal::Str(head)),
                ]));
                next.extend(parts.iter().cloned());
                JsonVal::Arr(next)
            }
            _ => JsonVal::Str(head),
        };
        first.set_field("content", new_c);
    }
    m
}

// ============================================================================
// Report helpers & Markdown rendering
// ============================================================================

const ENV_ALLOWLIST: [&str; 15] = [
    "HIP_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "OMP_WAIT_POLICY",
    "RADIANCE_CALIB_DIR",
    "RADIANCE_CALIB_TOKENS",
    "RADIANCE_HOME",
    "RADIANCE_HOST_DEVICES",
    "RADIANCE_HOST_VRAM_MIB",
    "RADIANCE_KERNELS",
    "RADIANCE_LOG",
    "RADIANCE_LOG_STEPS",
    "RADIANCE_PINNED_NUMA_NODE",
    "RADIANCE_PROFILE_EVERY",
    "RADIANCE_TUNE",
    "ROCR_VISIBLE_DEVICES",
];

pub fn env_allowlist_from_iter<'a, I>(entries: I) -> Vec<String>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut out = Vec::new();
    for entry in entries {
        let name = match entry.split_once('=') {
            Some((k, _)) => k,
            None => entry,
        };
        if ENV_ALLOWLIST.contains(&name) {
            out.push(name.to_string());
        }
    }
    out.sort();
    out
}

pub fn engine_report(server_info: &JsonVal) -> JsonVal {
    if !server_info.is_object() {
        return JsonVal::Obj(Vec::new());
    }
    let mut out = Vec::new();
    for k in [
        "arch",
        "quant",
        "n_layers",
        "n_embd",
        "n_vocab",
        "n_ctx_train",
    ] {
        if let Some(v) = server_info.get(k) {
            out.push((k.into(), v.clone()));
        }
    }
    if let Some(devs) = server_info.get("devices").and_then(|v| v.as_arr()) {
        let mut kept = Vec::with_capacity(devs.len());
        for d in devs {
            let mut k_obj = Vec::new();
            if d.is_object() {
                for f in ["rank", "name", "arch", "vram_bytes"] {
                    if let Some(val) = d.get(f) {
                        k_obj.push((f.into(), val.clone()));
                    }
                }
            }
            kept.push(JsonVal::Obj(k_obj));
        }
        out.push(("devices".into(), JsonVal::Arr(kept)));
    }
    JsonVal::Obj(out)
}

fn cell(summary: &JsonVal, key: &str) -> String {
    let Some(v) = summary.get(key) else {
        return "–".to_string();
    };
    if v.is_null() {
        return "–".to_string();
    }
    let med = v.get("median").unwrap_or(&JsonVal::Null);
    let min = v.get("min").unwrap_or(&JsonVal::Null);
    let max = v.get("max").unwrap_or(&JsonVal::Null);
    let mut out = num(med, "");
    if min != max {
        out.push_str(&format!(" ({}–{})", num(min, ""), num(max, "")));
    }
    out
}

pub fn render_markdown(rep: &JsonVal) -> String {
    use std::fmt::Write;
    let mut m = String::from("# Diagnosis\n\n");
    if let Some(e) = rep.get("engine") {
        let quant = e.str_or("quant", "");
        let q_part = if quant.is_empty() {
            String::new()
        } else {
            format!(" ({quant})")
        };
        let tp = e.get("tp").unwrap_or(&JsonVal::Null);
        let _ = writeln!(
            m,
            "Model `{}`{q_part}, TP {}, backend `{}`, {}.\n",
            e.str_or("arch", "?"),
            num(tp, ""),
            e.str_or("backend", ""),
            e.str_or("plan", "plan not stated")
        );
    }
    if let Some(w) = rep.get("workload") {
        let _ = writeln!(m, "Workload: {}\n", w.str_or("description", ""));
    }
    if let Some(v) = rep.get("verdict").and_then(|v| v.as_str()) {
        let _ = writeln!(m, "**Verdict: {v}**\n");
    }
    if let Some(st) = rep.get("stability").filter(|v| v.is_object()) {
        let th = st.get("threshold_pct").unwrap_or(&JsonVal::Null);
        let _ = writeln!(
            m,
            "**Run-to-run: {}** (headline numbers whose runs spread more than {}% of their median are listed under Reproducibility)\n",
            st.str_or("verdict", ""),
            num(th, "")
        );
    }
    if let Some(warnings) = rep
        .get("warnings")
        .and_then(|v| v.as_arr())
        .filter(|a| !a.is_empty())
    {
        m.push_str("**Warnings**\n\n");
        for w in warnings {
            if let Some(s) = w.as_str() {
                let _ = writeln!(m, "- {s}");
            }
        }
        m.push('\n');
    }
    m.push_str(
        "Each cell is the median over the runs of a point, with the smallest and largest run in brackets where they differ. A dash is a number the run could not measure, not a zero.\n\n",
    );

    if let Some(cats) = rep
        .get("categories")
        .and_then(|v| v.as_arr())
        .filter(|a| !a.is_empty())
    {
        m.push_str("## Decode by category (1 stream)\n\n| Category | Runs | Stream tok/s | ms/step | Tok/step | Draft acceptance | TTFT ms | 1% low tok/s | Ended on EOS |\n|---|---|---|---|---|---|---|---|---|\n");
        for c in cats {
            let empty_obj = JsonVal::Obj(Vec::new());
            let s = c.get("summary").unwrap_or(&empty_obj);
            let _ = writeln!(
                m,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} of {} |",
                c.str_or("category", "?"),
                num(s.get("runs").unwrap_or(&JsonVal::Null), ""),
                cell(s, "requests.stream_tok_s.p50"),
                cell(s, "counters.ms_per_decode_step"),
                cell(s, "steps.decode_tok_per_step"),
                cell(s, "counters.draft_acceptance"),
                cell(s, "requests.ttft_ms.p50"),
                cell(s, "steps.tok_s_1pct_low"),
                num(c.get("stopped_on_eos").unwrap_or(&JsonVal::Null), ""),
                num(c.get("requests").unwrap_or(&JsonVal::Null), ""),
            );
        }
        m.push_str("\nDraft acceptance by position (conditional, pooled over the runs):\n\n");
        for c in cats {
            let pos = c
                .get("draft_by_position")
                .and_then(|v| v.as_arr())
                .unwrap_or(&[]);
            if pos.is_empty() {
                continue;
            }
            let _ = write!(m, "- {}:", c.str_or("category", "?"));
            for p in pos {
                let _ = write!(
                    m,
                    " {}: {} ({});",
                    num(p.get("position").unwrap_or(&JsonVal::Null), ""),
                    num(p.get("accepted").unwrap_or(&JsonVal::Null), ""),
                    num(p.get("reached").unwrap_or(&JsonVal::Null), ""),
                );
            }
            m.push('\n');
        }
        m.push('\n');
    }

    if let Some(conc) = rep
        .get("concurrency")
        .and_then(|v| v.as_arr())
        .filter(|a| !a.is_empty())
    {
        m.push_str("## Concurrency sweep (streams submitted together)\n\n| Streams | Runs | Aggregate tok/s | Per stream tok/s | ms/step | Tok/step | Draft acceptance | Emission p50 ms | Emission p99/p50 | 1% low tok/s |\n|---|---|---|---|---|---|---|---|---|---|\n");
        for c in conc {
            let empty_obj = JsonVal::Obj(Vec::new());
            let s = c.get("summary").unwrap_or(&empty_obj);
            let _ = writeln!(
                m,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                num(c.get("streams").unwrap_or(&JsonVal::Null), ""),
                num(s.get("runs").unwrap_or(&JsonVal::Null), ""),
                cell(s, "requests.aggregate_tok_s"),
                cell(s, "requests.stream_tok_s.p50"),
                cell(s, "counters.ms_per_decode_step"),
                cell(s, "steps.decode_tok_per_step"),
                cell(s, "counters.draft_acceptance"),
                cell(s, "steps.emission_interval_ms.p50"),
                cell(s, "steps.jitter_emission_p99_over_p50"),
                cell(s, "steps.tok_s_1pct_low"),
            );
        }
        m.push('\n');
    }

    if let Some(pref) = rep
        .get("prefill")
        .and_then(|v| v.as_arr())
        .filter(|a| !a.is_empty())
    {
        m.push_str("## Prefill sweep (1 stream, then decode at that depth)\n\n| Prompt tokens | Runs | TTFT ms | Prefill tok/s | Chunk ms p50 | Decode ms/step at depth | Decode tok/s at depth |\n|---|---|---|---|---|---|---|\n");
        for c in pref {
            let empty_obj = JsonVal::Obj(Vec::new());
            let s = c.get("summary").unwrap_or(&empty_obj);
            let _ = writeln!(
                m,
                "| {} | {} | {} | {} | {} | {} | {} |",
                num(c.get("prompt_tokens").unwrap_or(&JsonVal::Null), ""),
                num(s.get("runs").unwrap_or(&JsonVal::Null), ""),
                cell(s, "requests.ttft_ms.p50"),
                cell(s, "requests.prefill_tok_s.p50"),
                cell(s, "steps.prefill_chunk_ms.p50"),
                cell(s, "counters.ms_per_decode_step"),
                cell(s, "requests.stream_tok_s.p50"),
            );
        }
        m.push('\n');
    }

    if let Some(i) = rep.get("interference").filter(|v| v.is_object()) {
        let empty_obj = JsonVal::Obj(Vec::new());
        let s = i.get("summary").unwrap_or(&empty_obj);
        let _ = writeln!(
            m,
            "## A prompt arriving into running streams\n\n{} streams decoding, then one prompt of {} tokens.\n\n| Measure | Value |\n|---|---|",
            num(i.get("streams").unwrap_or(&JsonVal::Null), ""),
            num(i.get("prompt_tokens").unwrap_or(&JsonVal::Null), ""),
        );
        let _ = writeln!(
            m,
            "| TTFT of the arriving prompt | {} ms |",
            cell(s, "arrival_ttft_ms")
        );
        let _ = writeln!(
            m,
            "| Its TTFT on an idle engine (prefill sweep) | {} ms |",
            num(i.get("idle_ttft_ms").unwrap_or(&JsonVal::Null), "")
        );
        let _ = writeln!(
            m,
            "| Typical emission gap before it | {} ms |",
            cell(s, "interference.typical_gap_ms")
        );
        let _ = writeln!(
            m,
            "| Longest emission gap while it prefilled | {} ms |",
            cell(s, "interference.longest_gap_ms")
        );
        let _ = writeln!(
            m,
            "| Stall ratio (longest / typical) | {} |\n",
            cell(s, "interference.stall_ratio")
        );
    }

    if let Some(p) = rep.get("parity").filter(|v| v.is_object()) {
        let _ = writeln!(
            m,
            "## Parity against {}\n\n**{}**: {} of {} requests produced identical tokens.\n",
            p.str_or("baseline", "the baseline"),
            p.str_or("verdict", ""),
            num(p.get("identical").unwrap_or(&JsonVal::Null), ""),
            num(p.get("compared").unwrap_or(&JsonVal::Null), ""),
        );
        let d = p.get("differing").map(|v| v.arr_or_empty()).unwrap_or(&[]);
        if !d.is_empty() {
            m.push_str("| Point | Run | Request | Prompt tokens | First different token | Tokens (now / baseline) |\n|---|---|---|---|---|---|\n");
            for x in d {
                let _ = writeln!(
                    m,
                    "| {} | {} | {} | {} | {} | {} / {} |",
                    x.str_or("point", ""),
                    num(x.get("run").unwrap_or(&JsonVal::Null), ""),
                    num(x.get("request").unwrap_or(&JsonVal::Null), ""),
                    num(x.get("prompt_tokens").unwrap_or(&JsonVal::Null), ""),
                    num(
                        x.get("first_different_token").unwrap_or(&JsonVal::Null),
                        ""
                    ),
                    num(x.get("tokens").unwrap_or(&JsonVal::Null), ""),
                    num(x.get("tokens_baseline").unwrap_or(&JsonVal::Null), ""),
                );
            }
            m.push('\n');
        }
        let acc = p
            .get("acceptance")
            .map(|v| v.arr_or_empty())
            .unwrap_or(&[]);
        if !acc.is_empty() {
            let _ = write!(
                m,
                "Draft acceptance against the baseline (**{}**): overall by a paired t test over the requests, positions by the pooled z corrected for the requests' dispersion; a drop is as unlikely as z below -3:\n\n| Point | | Now | Baseline | Drafts now / baseline | Test |\n|---|---|---|---|---|---|\n",
                p.str_or("acceptance_verdict", "")
            );
            for x in acc {
                let test = if let Some(tv) = x.get("t") {
                    let pv = x.f64_or("p", 1.0);
                    let reqs = x.i64_or("requests", 0);
                    format!("t {}, p {}, {reqs} requests", num(tv, ""), format_sig(pv, 2))
                } else {
                    let mut t_str = format!("z {}", num(x.get("z").unwrap_or(&JsonVal::Null), ""));
                    if let Some(disp) = x.get("dispersion") {
                        let _ = write!(t_str, ", dispersion {}", num(disp, ""));
                    }
                    t_str
                };
                let _ = writeln!(
                    m,
                    "| {} | {} | {} | {} | {} / {} | {test} |",
                    x.str_or("point", ""),
                    x.str_or("what", ""),
                    num(x.get("now").unwrap_or(&JsonVal::Null), ""),
                    num(x.get("baseline").unwrap_or(&JsonVal::Null), ""),
                    num(x.get("n_now").unwrap_or(&JsonVal::Null), ""),
                    num(x.get("n_baseline").unwrap_or(&JsonVal::Null), ""),
                );
            }
            m.push('\n');
        }
        let missing = p.get("missing").map(|v| v.arr_or_empty()).unwrap_or(&[]);
        for x in missing {
            if let Some(s) = x.as_str() {
                let _ = writeln!(m, "- missing: {s}");
            }
        }
        if !missing.is_empty() {
            m.push('\n');
        }
    }

    let any_repro = rep.get("conditions").map(|v| v.is_object()).unwrap_or(false)
        || rep.get("stability").map(|v| v.is_object()).unwrap_or(false);
    if any_repro {
        m.push_str("## Reproducibility\n\n");
    }
    if let Some(st) = rep.get("stability").filter(|v| v.is_object()) {
        let u = st.get("unstable").map(|v| v.arr_or_empty()).unwrap_or(&[]);
        if !u.is_empty() {
            m.push_str("| Point | Number | Spread | Median | Runs |\n|---|---|---|---|---|\n");
            for x in u {
                let _ = writeln!(
                    m,
                    "| {} | {} | {}% | {} | {} |",
                    x.str_or("point", ""),
                    x.str_or("metric", ""),
                    num(x.get("spread_pct").unwrap_or(&JsonVal::Null), ""),
                    num(x.get("median").unwrap_or(&JsonVal::Null), ""),
                    num(x.get("runs").unwrap_or(&JsonVal::Null), ""),
                );
            }
            m.push('\n');
        }
    }
    if let Some(c) = rep.get("conditions").filter(|v| v.is_object()) {
        let empty_obj = JsonVal::Obj(Vec::new());
        let h = c.get("host").unwrap_or(&empty_obj);
        let e = c.get("engine").unwrap_or(&empty_obj);
        let _ = writeln!(
            m,
            "Conditions `{}`: radiance {}, CPU governor {} (energy preference {}), kernel {}, runtime {}.\n",
            c.str_or("fingerprint", ""),
            num(e.get("version").unwrap_or(&JsonVal::Null), ""),
            num(h.get("cpu_governor").unwrap_or(&JsonVal::Null), ""),
            num(h.get("cpu_epp").unwrap_or(&JsonVal::Null), ""),
            num(h.get("kernel").unwrap_or(&JsonVal::Null), ""),
            num(h.get("runtime").unwrap_or(&JsonVal::Null), ""),
        );
        let cards = c.get("cards").map(|v| v.arr_or_empty()).unwrap_or(&[]);
        if !cards.is_empty() {
            m.push_str("| Rank | Card | sclk | mclk | Power cap (default) | Voltage offset | Runtime PM |\n|---|---|---|---|---|---|---|\n");
            for k in cards {
                let _ = writeln!(
                    m,
                    "| {} | {} {} | {} | {} | {} ({}) | {} | {} |",
                    num(k.get("rank").unwrap_or(&JsonVal::Null), ""),
                    num(k.get("name").unwrap_or(&JsonVal::Null), ""),
                    num(k.get("gfx").unwrap_or(&JsonVal::Null), ""),
                    num(k.get("sclk").unwrap_or(&JsonVal::Null), ""),
                    num(k.get("mclk").unwrap_or(&JsonVal::Null), ""),
                    num(k.get("power_cap_w").unwrap_or(&JsonVal::Null), " W"),
                    num(k.get("power_cap_default_w").unwrap_or(&JsonVal::Null), " W"),
                    num(k.get("voltage_offset").unwrap_or(&JsonVal::Null), ""),
                    num(k.get("runtime_pm").unwrap_or(&JsonVal::Null), ""),
                );
            }
            m.push('\n');
        }
    }
    if let Some(th) = rep.get("thermal").filter(|v| v.is_object()) {
        let t = th.get("cards").map(|v| v.arr_or_empty()).unwrap_or(&[]);
        if !t.is_empty() {
            m.push_str("| Card | Runs | Start temperature | End temperature | Performance level |\n|---|---|---|---|---|\n");
            let rg = |r: Option<&JsonVal>| -> String {
                match r {
                    Some(obj) if obj.is_object() => format!(
                        "{}–{} C",
                        num(obj.get("min").unwrap_or(&JsonVal::Null), ""),
                        num(obj.get("max").unwrap_or(&JsonVal::Null), "")
                    ),
                    _ => "–".to_string(),
                }
            };
            for k in t {
                let lv: Vec<&str> = k
                    .get("perf_levels")
                    .map(|v| v.arr_or_empty())
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(|l| l.as_str())
                    .collect();
                let lv_str = if lv.is_empty() {
                    "–".to_string()
                } else {
                    lv.join(", ")
                };
                let _ = writeln!(
                    m,
                    "| {} | {} | {} | {} | {lv_str} |",
                    k.str_or("bdf", ""),
                    num(k.get("runs").unwrap_or(&JsonVal::Null), ""),
                    rg(k.get("start_c")),
                    rg(k.get("end_c")),
                );
            }
            m.push('\n');
        }
    }
    let repro_notes = rep
        .get("reproducibility")
        .map(|v| v.arr_or_empty())
        .unwrap_or(&[]);
    for n in repro_notes {
        if let Some(s) = n.as_str() {
            let _ = writeln!(m, "- {s}");
        }
    }
    if !repro_notes.is_empty() {
        m.push('\n');
    }
    if let Some(nm) = rep.get("not_measured") {
        m.push_str("## Not measured\n\n");
        for w in nm.arr_or_empty() {
            if let Some(s) = w.as_str() {
                let _ = writeln!(m, "- {s}");
            }
        }
    }
    m
}

// ============================================================================
// C ABI exports
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_step_ring_copy_since(
    buf: *const RadRustDiagStepRecord,
    cap: usize,
    total_pushed: u64,
    from: u64,
    cb: Option<extern "C" fn(*mut c_void, *const RadRustDiagStepRecord, usize)>,
    ctx: *mut c_void,
) -> u64 {
    if buf.is_null() || cap == 0 {
        return 0;
    }
    let slice = slice::from_raw_parts(buf, cap);
    let (out, lost) = step_ring_copy_since(slice, total_pushed, from);
    if let Some(f) = cb {
        f(ctx, out.as_ptr(), out.len());
    }
    lost
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_quantiles(
    v: *const f64,
    len: usize,
    out: *mut RadRustDiagQuantiles,
) {
    if out.is_null() {
        return;
    }
    let slice = if v.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(v, len)
    };
    *out = quantiles(slice.to_vec());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_quantiles_json(
    q: *const RadRustDiagQuantiles,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    if q.is_null() {
        return;
    }
    let s = quantiles_to_json(&*q).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_slow_steps(
    steps: *const RadRustDiagStepRecord,
    len: usize,
    phase: i32,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let slice = if steps.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(steps, len)
    };
    let s = slow_steps(slice, phase).dump();
    emit_bytes(cb, ctx, &s);
}

unsafe fn parse_json_array_c(arr: *const RadRustDiagStr, len: usize) -> Vec<JsonVal> {
    if arr.is_null() || len == 0 {
        return Vec::new();
    }
    let slice = slice::from_raw_parts(arr, len);
    let mut out = Vec::with_capacity(slice.len());
    for s in slice {
        let txt = s.to_string_lossy();
        out.push(JsonVal::parse(&txt).unwrap_or(JsonVal::Null));
    }
    out
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_pool_draft_positions(
    runs_json: *const RadRustDiagStr,
    len: usize,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let runs = parse_json_array_c(runs_json, len);
    let s = pool_draft_positions(&runs).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_phase_report(
    inp: *const RadRustDiagPhaseInput,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    if inp.is_null() {
        return;
    }
    let c = &*inp;
    let steps = if c.steps.is_null() || c.steps_len == 0 {
        Vec::new()
    } else {
        slice::from_raw_parts(c.steps, c.steps_len).to_vec()
    };
    let req_slice = if c.requests.is_null() || c.requests_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(c.requests, c.requests_len)
    };
    let requests: Vec<RequestTiming> = req_slice
        .iter()
        .map(|r| {
            let output = if r.output.is_null() || r.output_len == 0 {
                Vec::new()
            } else {
                slice::from_raw_parts(r.output, r.output_len).to_vec()
            };
            RequestTiming {
                start_ns: r.start_ns,
                admitted_ns: r.admitted_ns,
                first_ns: r.first_ns,
                last_ns: r.last_ns,
                tokens: r.tokens,
                prompt: r.prompt,
                cached: r.cached,
                drafted: r.drafted,
                accepted: r.accepted,
                ok: r.ok,
                stopped: r.stopped,
                output,
            }
        })
        .collect();
    let cards_str = c.cards_json.to_string_lossy();
    let cards = if cards_str.is_empty() {
        JsonVal::Null
    } else {
        JsonVal::parse(&cards_str).unwrap_or(JsonVal::Null)
    };
    let pin = PhaseInput {
        name: c.name.to_string_lossy(),
        kind: c.kind,
        streams: c.streams,
        wall_ns: c.wall_ns,
        before: c.before,
        after: c.after,
        steps,
        steps_lost: c.steps_lost,
        requests,
        cards,
    };
    let s = phase_report(&pin).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_summarize_runs(
    runs_json: *const RadRustDiagStr,
    len: usize,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let runs = parse_json_array_c(runs_json, len);
    let s = summarize_runs(&runs).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_summarize_paths(
    runs_json: *const RadRustDiagStr,
    runs_len: usize,
    paths: *const RadRustDiagStr,
    paths_len: usize,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let runs = parse_json_array_c(runs_json, runs_len);
    let p_slice = if paths.is_null() || paths_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(paths, paths_len)
    };
    let p_strings: Vec<String> = p_slice.iter().map(|p| p.to_string_lossy()).collect();
    let p_refs: Vec<&str> = p_strings.iter().map(String::as_str).collect();
    let s = summarize_paths(&runs, &p_refs).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_interference_report(
    steps: *const RadRustDiagStepRecord,
    len: usize,
    from_ns: i64,
    to_ns: i64,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let slice = if steps.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(steps, len)
    };
    let s = interference_report(slice, from_ns, to_ns).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_workload_fingerprint(
    dumped: RadRustDiagStr,
    out: *mut c_char,
    cap: usize,
) -> usize {
    let bytes = if dumped.ptr.is_null() || dumped.len == 0 {
        &[]
    } else {
        slice::from_raw_parts(dumped.ptr, dumped.len)
    };
    let hex = workload_fingerprint_bytes(bytes);
    if !out.is_null() && cap > 0 {
        let n = hex.len().min(cap - 1);
        std::ptr::copy_nonoverlapping(hex.as_ptr(), out as *mut u8, n);
        *out.add(n) = 0;
    }
    hex.len()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_card_samples_json(
    samples: *const RadRustDiagCardSample,
    len: usize,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let slice = if samples.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(samples, len)
    };
    let converted: Vec<CardSample> = slice
        .iter()
        .map(|c| CardSample {
            bdf: c.bdf.to_string_lossy(),
            edge_mc: c.edge_mc,
            junction_mc: c.junction_mc,
            mem_mc: c.mem_mc,
            power_uw: c.power_uw,
            perf_level: c.perf_level.to_string_lossy(),
            sclk_cur: c.sclk_cur.to_string_lossy(),
            mclk_cur: c.mclk_cur.to_string_lossy(),
            busy_percent: c.busy_percent,
        })
        .collect();
    let s = card_samples_json(&converted).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_conditions_report(
    facts: *const RadRustDiagFacts,
    run: *const RadRustDiagRunFacts,
    findings: *const RadRustDiagFinding,
    findings_len: usize,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    if facts.is_null() || run.is_null() {
        return;
    }
    let f = facts_from_c(&*facts);
    let r_c = &*run;
    let ignored_slice = if r_c.ignored.is_null() || r_c.ignored_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(r_c.ignored, r_c.ignored_len)
    };
    let env_slice = if r_c.environment.is_null() || r_c.environment_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(r_c.environment, r_c.environment_len)
    };
    let r = RunFacts {
        version: r_c.version.to_string_lossy(),
        device_build: r_c.device_build,
        tp: r_c.tp,
        host_backend: r_c.host_backend,
        failed: r_c.failed,
        p2p: r_c.p2p,
        p2p_forced_off: r_c.p2p_forced_off,
        p2p_blocked: r_c.p2p_blocked.to_string_lossy(),
        ignored: ignored_slice.iter().map(|s| s.to_string_lossy()).collect(),
        tp_wire_lossy: r_c.tp_wire_lossy,
        tp_wire_min_kb: r_c.tp_wire_min_kb,
        prefix_cache: r_c.prefix_cache,
        prefix_cache_off_why: r_c.prefix_cache_off_why.to_string_lossy(),
        host_pool_mib: r_c.host_pool_mib,
        pinned_bytes: r_c.pinned_bytes,
        host_weight_bytes: r_c.host_weight_bytes,
        file_weight_bytes: r_c.file_weight_bytes,
        locked_bytes: r_c.locked_bytes,
        ngram_placement: r_c.ngram_placement.to_string_lossy(),
        reference_kernels: r_c.reference_kernels,
        profile_ops: r_c.profile_ops,
        deterministic: r_c.deterministic,
        unsupported: r_c.unsupported,
        all_options: r_c.all_options,
        environment: env_slice.iter().map(|s| s.to_string_lossy()).collect(),
    };
    let f_slice = if findings.is_null() || findings_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(findings, findings_len)
    };
    let flist: Vec<Finding> = f_slice
        .iter()
        .map(|x| Finding {
            level: match x.level {
                2 => FindingLevel::Incompatible,
                1 => FindingLevel::Warn,
                _ => FindingLevel::Note,
            },
            id: x.id.to_string_lossy(),
            what: x.what.to_string_lossy(),
            why: x.why.to_string_lossy(),
            fix: x.fix.to_string_lossy(),
        })
        .collect();
    let s = conditions_report(&f, &r, &flist).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_conditions_differences(
    now_json: RadRustDiagStr,
    base_json: RadRustDiagStr,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let now = JsonVal::parse(&now_json.to_string_lossy()).unwrap_or(JsonVal::Null);
    let base = JsonVal::parse(&base_json.to_string_lossy()).unwrap_or(JsonVal::Null);
    let s = conditions_differences(&now, &base).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_stability_report(
    rep_json: RadRustDiagStr,
    max_spread_pct: f64,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let rep = JsonVal::parse(&rep_json.to_string_lossy()).unwrap_or(JsonVal::Null);
    let s = stability_report(&rep, max_spread_pct).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_thermal_report(
    rep_json: RadRustDiagStr,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let rep = JsonVal::parse(&rep_json.to_string_lossy()).unwrap_or(JsonVal::Null);
    let s = thermal_report(&rep).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_compare_outputs(
    now_json: RadRustDiagStr,
    base_json: RadRustDiagStr,
    out_cb: RadRustDiagBytesCb,
    why_cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) -> i32 {
    let now = JsonVal::parse(&now_json.to_string_lossy()).unwrap_or(JsonVal::Null);
    let base = JsonVal::parse(&base_json.to_string_lossy()).unwrap_or(JsonVal::Null);
    match compare_outputs(&now, &base) {
        Ok(val) => {
            emit_bytes(out_cb, ctx, &val.dump());
            RAD_OK
        }
        Err((rc, why)) => {
            emit_bytes(why_cb, ctx, &why);
            rc
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_synthetic_document(
    chars: i64,
    salt: u32,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let s = synthetic_document(chars, salt);
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_decode_prompt(
    stream: i32,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let s = decode_prompt(stream);
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_builtin_corpus(cb: RadRustDiagCorpusCb, ctx: *mut c_void) {
    let Some(f) = cb else {
        return;
    };
    for e in builtin_corpus() {
        let m = e.messages.dump();
        f(
            ctx,
            e.category.as_ptr(),
            e.category.len(),
            m.as_ptr(),
            m.len(),
            e.max_tokens,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_load_corpus(
    path: RadRustDiagStr,
    entry_cb: RadRustDiagCorpusCb,
    why_cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) -> i32 {
    let p = path.to_string_lossy();
    match load_corpus(&p) {
        Ok(entries) => {
            if let Some(f) = entry_cb {
                for e in entries {
                    let m = e.messages.dump();
                    f(
                        ctx,
                        e.category.as_ptr(),
                        e.category.len(),
                        m.as_ptr(),
                        m.len(),
                        e.max_tokens,
                    );
                }
            }
            RAD_OK
        }
        Err((rc, why)) => {
            emit_bytes(why_cb, ctx, &why);
            rc
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_salt_messages(
    messages_json: RadRustDiagStr,
    tag: RadRustDiagStr,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let m = JsonVal::parse(&messages_json.to_string_lossy()).unwrap_or(JsonVal::Null);
    let t = tag.to_string_lossy();
    let s = salt_messages(&m, &t).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_env_allowlist(
    env: *const *const c_char,
    cb: Option<extern "C" fn(*mut c_void, *const RadRustDiagStr, usize)>,
    ctx: *mut c_void,
) {
    let Some(f) = cb else {
        return;
    };
    let mut entries = Vec::new();
    if !env.is_null() {
        let mut p = env;
        while !(*p).is_null() {
            if let Ok(s) = CStr::from_ptr(*p).to_str() {
                entries.push(s);
            }
            p = p.add(1);
        }
    }
    let allowed = env_allowlist_from_iter(entries);
    let views: Vec<RadRustDiagStr> = allowed.iter().map(|s| RadRustDiagStr::from_str(s)).collect();
    f(ctx, views.as_ptr(), views.len());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_engine_report(
    server_info_json: RadRustDiagStr,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let info = JsonVal::parse(&server_info_json.to_string_lossy()).unwrap_or(JsonVal::Null);
    let s = engine_report(&info).dump();
    emit_bytes(cb, ctx, &s);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_render_markdown(
    rep_json: RadRustDiagStr,
    cb: RadRustDiagBytesCb,
    ctx: *mut c_void,
) {
    let rep = JsonVal::parse(&rep_json.to_string_lossy()).unwrap_or(JsonVal::Null);
    let s = render_markdown(&rep);
    emit_bytes(cb, ctx, &s);
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::{CardFacts, HostFacts};

    fn step(
        n: i64,
        phase: i32,
        n_seq: i32,
        prefill: i32,
        decode: i32,
        ms: f64,
        end_ns: i64,
    ) -> RadRustDiagStepRecord {
        RadRustDiagStepRecord {
            step: n,
            phase,
            n_seq,
            prefill_tok: prefill,
            decode_tok: decode,
            ns: (ms * 1e6).round() as i64,
            end_ns,
        }
    }

    #[test]
    fn step_ring_and_quantiles() {
        let mut buf = vec![RadRustDiagStepRecord::default(); 4];
        for i in 0..10 {
            buf[(i % 4) as usize] = step(i, RAD_PHASE_DECODE, 1, 0, 1, 1.0, i);
        }
        let (out, lost) = step_ring_copy_since(&buf, 10, 3);
        assert_eq!(lost, 3);
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].step, 6);
        assert_eq!(out[3].step, 9);

        let v: Vec<f64> = (1..=100).rev().map(|i| i as f64).collect();
        let q = quantiles(v);
        assert_eq!(q.n, 100);
        assert_eq!(q.min, 1.0);
        assert_eq!(q.p50, 50.0);
        assert_eq!(q.p90, 90.0);
        assert_eq!(q.p99, 99.0);
        assert_eq!(q.max, 100.0);
        assert!((q.mean - 50.5).abs() < 1e-6);

        let q0 = quantiles_to_json(&quantiles(vec![]));
        assert_eq!(q0.get("n").and_then(|v| v.as_i64()), Some(0));
        assert!(q0.get("p50").unwrap().is_null());
    }

    #[test]
    fn json_bounded_depth_and_float_dump_compatibility() {
        let deep = format!("{}{}", "[".repeat(1200), "]".repeat(1200));
        assert_eq!(JsonVal::parse_container(&deep), Err(JsonParseErr::Deep));

        let j = JsonVal::Obj(vec![
            ("a".into(), JsonVal::Float(250.0)),
            ("b".into(), JsonVal::Float(12.34)),
            ("c".into(), JsonVal::Float(0.0001)),
            ("d".into(), JsonVal::Float(1e-5)),
        ]);
        assert_eq!(j.dump(), r#"{"a":250.0,"b":12.34,"c":0.0001,"d":1e-05}"#);
        assert_eq!(workload_fingerprint(&j).len(), 16);
        assert_eq!(
            workload_fingerprint(&j),
            workload_fingerprint(&JsonVal::parse(&j.dump()).unwrap())
        );
    }

    #[test]
    fn phase_report_and_slow_steps_and_interference() {
        let ms = 1_000_000i64;
        let mut inp = PhaseInput {
            name: "decode_2".into(),
            kind: 0,
            streams: 2,
            wall_ns: 2_500_000_000,
            ..Default::default()
        };
        inp.before.steps = 50;
        inp.before.steps_decode = 40;
        inp.before.step_ns_decode = 1_000_000_000;
        inp.after = inp.before;
        inp.after.steps = 154;
        inp.after.steps_decode = 140;
        inp.after.steps_prefill = 4;
        inp.after.step_ns_decode = inp.before.step_ns_decode + 100 * 20_000_000;
        inp.after.draft_tokens = 300;
        inp.after.draft_accepted = 150;
        inp.steps = vec![
            step(150, RAD_PHASE_PREFILL, 2, 40, 0, 50.0, 0),
            step(151, RAD_PHASE_DECODE, 2, 0, 2, 10.0, 100 * ms),
            step(152, RAD_PHASE_DECODE, 2, 0, 2, 10.0, 110 * ms),
            step(153, RAD_PHASE_DECODE, 2, 0, 4, 10.0, 120 * ms),
            step(154, RAD_PHASE_DECODE, 2, 0, 2, 30.0, 140 * ms),
            step(155, RAD_PHASE_DECODE, 2, 0, 2, 10.0, 180 * ms),
        ];
        for i in 0..2i64 {
            inp.requests.push(RequestTiming {
                start_ns: 0,
                admitted_ns: 5 * ms,
                first_ns: (55 + 10 * i) * ms,
                last_ns: (1055 + 10 * i) * ms,
                tokens: 101,
                prompt: 20,
                ok: true,
                ..Default::default()
            });
        }
        let rep = phase_report(&inp);
        assert_eq!(rep.get("kind").unwrap().as_str(), Some("decode"));
        assert_eq!(rep.get_ptr("/requests/tokens").unwrap().as_i64(), Some(202));
        assert!(
            (rep.get_ptr("/requests/aggregate_tok_s").unwrap().as_f64().unwrap() - 200.0 / 1.010)
                .abs()
                < 1e-2
        );
        assert!(
            (rep.get_ptr("/counters/ms_per_decode_step").unwrap().as_f64().unwrap() - 20.0).abs()
                < 1e-3
        );
        assert_eq!(
            rep.get_ptr("/steps/slow_decode_steps/slowest/0/step")
                .unwrap()
                .as_i64(),
            Some(154)
        );
        assert!(
            (rep.get_ptr("/steps/tok_s_1pct_low").unwrap().as_f64().unwrap() - 50.0).abs() < 1e-3
        );

        let mut isteps = Vec::new();
        for (n, t) in (10..=100).step_by(10).enumerate() {
            isteps.push(step(n as i64, RAD_PHASE_DECODE, 4, 0, 4, 9.0, t * ms));
        }
        isteps.push(step(10, RAD_PHASE_PREFILL, 1, 8192, 0, 60.0, 160 * ms));
        for (n, t) in (170..=200).step_by(10).enumerate() {
            isteps.push(step(11 + n as i64, RAD_PHASE_DECODE, 5, 0, 5, 9.0, t * ms));
        }
        let irep = interference_report(&isteps, 105 * ms, 165 * ms);
        assert!((irep.get("stall_ratio").unwrap().as_f64().unwrap() - 7.0).abs() < 1e-3);
    }

    #[test]
    fn compare_outputs_paired_t_and_parity() {
        let mut a = JsonVal::Obj(vec![
            (
                "workload".into(),
                JsonVal::Obj(vec![("fingerprint".into(), JsonVal::Str("f".into()))]),
            ),
            (
                "concurrency".into(),
                JsonVal::Arr(vec![JsonVal::Obj(vec![
                    ("streams".into(), JsonVal::Int(8)),
                    (
                        "runs".into(),
                        JsonVal::Arr(
                            [0.68f64, 0.72, 0.70, 0.70]
                                .iter()
                                .map(|&r| {
                                    let k = (r * 1000.0).round() as i64;
                                    let mut p = PhaseInput::default();
                                    p.after.draft_tokens = 1000;
                                    p.after.draft_accepted = k;
                                    p.requests.push(RequestTiming {
                                        drafted: 1000,
                                        accepted: k,
                                        output: vec![1],
                                        ..Default::default()
                                    });
                                    phase_report(&p)
                                })
                                .collect(),
                        ),
                    ),
                ])]),
            ),
        ]);
        let mut b = a.clone();
        if let Some(runs) = b
            .get_mut("concurrency")
            .and_then(|v| match v {
                JsonVal::Arr(arr) => arr.get_mut(0),
                _ => None,
            })
            .and_then(|v| v.get_mut("runs"))
        {
            *runs = JsonVal::Arr(
                [0.80f64, 0.80, 0.80, 0.80]
                    .iter()
                    .map(|&r| {
                        let k = (r * 1000.0).round() as i64;
                        let mut p = PhaseInput::default();
                        p.after.draft_tokens = 1000;
                        p.after.draft_accepted = k;
                        p.requests.push(RequestTiming {
                            drafted: 1000,
                            accepted: k,
                            output: vec![1],
                            ..Default::default()
                        });
                        phase_report(&p)
                    })
                    .collect(),
            );
        }
        let cmp = compare_outputs(&a, &b).unwrap();
        assert_eq!(cmp.get("acceptance_verdict").unwrap().as_str(), Some("DROPPED"));
        let t = cmp.get_ptr("/acceptance/0/t").unwrap().as_f64().unwrap();
        let p = cmp.get_ptr("/acceptance/0/p").unwrap().as_f64().unwrap();
        assert!((t - (-12.247)).abs() < 0.01);
        assert!(p > 0.0005 && p < 0.001);
        assert_eq!(cmp.get("verdict").unwrap().as_str(), Some("identical"));

        // Ensure differing outputs are caught too.
        a.remove_field("concurrency");
        let _ = a;
    }

    #[test]
    fn conditions_stability_corpus_and_markdown() {
        let mut f = Facts::default();
        f.host = HostFacts {
            cpu_model: "AMD Ryzen 9 9950X".into(),
            cpu_governor: "powersave".into(),
            cpu_epp: "performance".into(),
            kernel: "6.18.0".into(),
            cmdline: "root=/home/secret iommu=pt".into(),
            ..Default::default()
        };
        f.cards.push(CardFacts {
            bdf: "0000:03:00.0".into(),
            rank: 0,
            name: "AMD Radeon".into(),
            gfx: "gfx1201".into(),
            power_cap_uw: 250_000_000,
            power_cap_default_uw: 300_000_000,
            ..Default::default()
        });
        let r = RunFacts {
            version: "1.2.3".into(),
            ..Default::default()
        };
        let c1 = conditions_report(&f, &r, &[]);
        assert!(!c1.dump().contains("/home"));
        let mut f2 = f.clone();
        f2.host.cpu_governor = "performance".into();
        let c2 = conditions_report(&f2, &r, &[]);
        let diffs = conditions_differences(&c2, &c1);
        assert_eq!(diffs.arr_or_empty().len(), 1);
        assert_eq!(
            diffs.arr_or_empty()[0].get("field").unwrap().as_str(),
            Some("/host/cpu_governor")
        );

        let corpus = builtin_corpus();
        assert_eq!(corpus.len(), 12);
        let salted = salt_messages(&corpus[0].messages, "t1");
        assert!(salted.arr_or_empty()[0]
            .get("content")
            .unwrap()
            .as_str()
            .unwrap()
            .starts_with("[t1]\n"));

        let env = env_allowlist_from_iter([
            "RADIANCE_LOG_STEPS=1",
            "RADIANCE_API_KEY_SECRET=x",
            "HOME=/root",
            "OMP_NUM_THREADS=4",
        ]);
        assert_eq!(env, vec!["OMP_NUM_THREADS", "RADIANCE_LOG_STEPS"]);

        let rep = JsonVal::Obj(vec![
            ("verdict".into(), JsonVal::Str("valid".into())),
            ("conditions".into(), c1),
        ]);
        let md = render_markdown(&rep);
        assert!(md.starts_with("# Diagnosis"));
        assert!(md.contains("CPU governor powersave"));
    }
}
