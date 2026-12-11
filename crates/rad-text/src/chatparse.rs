//! Streaming reply parser: reasoning, content, tool calls (`chatparse.h` / `chatparse.cpp`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use rad_core::{RAD_E_INVAL, RAD_E_UNSUPPORTED, RAD_OK};

// ================================================================== format & option types

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ChatValue {
    Raw = 0,
    Cdata = 1,
    Json = 2,
}

impl ChatValue {
    fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Cdata,
            2 => Self::Json,
            _ => Self::Raw,
        }
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ChatThink {
    FromPrompt = 0,
    Always = 1,
    Never = 2,
}

impl ChatThink {
    fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Always,
            2 => Self::Never,
            _ => Self::FromPrompt,
        }
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ChatArgs {
    Tagged = 0,
    Object = 1,
    Harmony = 2,
}

impl ChatArgs {
    fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Object,
            2 => Self::Harmony,
            _ => Self::Tagged,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ChatFormat {
    pub reasoning_open: Vec<u8>,
    pub reasoning_close: Vec<u8>,
    pub reasoning_breaks: Vec<Vec<u8>>,
    pub reasoning_in_prompt: ChatThink,
    pub reasoning_anywhere: bool,
    pub content_open: Vec<u8>,
    pub content_close: Vec<u8>,
    pub message_open: Vec<u8>,

    pub section_open: Vec<u8>,
    pub section_close: Vec<u8>,
    pub call_separator: Vec<u8>,
    pub call_open: Vec<u8>,
    pub call_close: Vec<u8>,
    pub name_prefix: Vec<u8>,
    pub name_suffix: Vec<u8>,
    pub call_end: Vec<u8>,

    pub args_form: ChatArgs,
    pub object_string_open: Vec<u8>,
    pub object_string_close: Vec<u8>,
    pub object_bare_keys: bool,
    pub object_args_key: Vec<u8>,

    pub arg_prefix: Vec<u8>,
    pub arg_name_suffix: Vec<u8>,
    pub arg_value_prefix: Vec<u8>,
    pub arg_json_value_prefix: Vec<u8>,
    pub arg_value_suffix: Vec<u8>,

    pub string_value: ChatValue,
    pub other_value: ChatValue,
    pub value_newlines: bool,
}

impl Default for ChatThink {
    fn default() -> Self {
        Self::FromPrompt
    }
}
impl Default for ChatArgs {
    fn default() -> Self {
        Self::Tagged
    }
}
impl Default for ChatValue {
    fn default() -> Self {
        Self::Raw
    }
}

impl ChatFormat {
    pub fn has_reasoning(&self) -> bool {
        !self.reasoning_close.is_empty() || self.harmony()
    }
    pub fn typed_tags(&self) -> bool {
        !self.arg_json_value_prefix.is_empty()
    }
    pub fn has_tools(&self) -> bool {
        !self.name_prefix.is_empty() || self.harmony()
    }
    pub fn object_args(&self) -> bool {
        self.args_form == ChatArgs::Object
    }
    pub fn harmony(&self) -> bool {
        self.args_form == ChatArgs::Harmony
    }
    pub fn args_envelope(&self) -> bool {
        self.object_args() && !self.object_args_key.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct Param {
    pub typed: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Tool {
    pub name: Vec<u8>,
    pub params: HashMap<Vec<u8>, Param>,
    pub arms: Vec<Vec<u8>>,
    pub has_props: bool,
    pub has_required: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ReplyOptions {
    pub generation_prompt: Vec<u8>,
    pub extract_reasoning: bool,
    pub parallel_tool_calls: bool,
    pub response_format: bool,
    pub terminators: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ReplyCall {
    pub name: Vec<u8>,
    pub arguments: Vec<u8>,
    pub closed: bool,
    pub at: usize,
    pub content_at: usize,
    pub content_held: Vec<u8>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ReplyMessage {
    pub content: Vec<u8>,
    pub reasoning: Vec<u8>,
    pub calls: Vec<ReplyCall>,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EventKind {
    Reasoning = 0,
    Content = 1,
    CallBegin = 2,
    CallArgs = 3,
    CallEnd = 4,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReplyEvent {
    pub kind: EventKind,
    pub call: u32,
    pub text: Vec<u8>,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct RadRustReplyHeld {
    pub delimiter: usize,
    pub space: usize,
    pub structure: usize,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ReasoningMarkers {
    pub open: Vec<u8>,
    pub close: Vec<u8>,
    pub frame: Vec<u8>,
    pub starts_open: bool,
}

pub type JsonAcceptFn = extern "C" fn(ptr: *const u8, len: usize) -> bool;

// ================================================================== helpers & DFA

#[inline]
fn is_ws(c: u8) -> bool {
    c == b' ' || (0x09..=0x0D).contains(&c)
}

#[inline]
fn is_blank(c: u8) -> bool {
    c == b' ' || c == b'\n' || c == b'\r' || c == b'\t'
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > hay.len() {
        return None;
    }
    if needle.len() == 1 {
        return hay.iter().position(|&b| b == needle[0]);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn rfind_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(hay.len());
    }
    if needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).rposition(|w| w == needle)
}

#[derive(Clone, Debug)]
struct Dfa {
    pats: Vec<Vec<u8>>,
    tr: Vec<u16>,
    depth: Vec<u16>,
    word: Vec<i16>,
    first: [bool; 256],
    n_first: usize,
    only: u8,
}

impl Default for Dfa {
    fn default() -> Self {
        Self {
            pats: Vec::new(),
            tr: Vec::new(),
            depth: Vec::new(),
            word: Vec::new(),
            first: [false; 256],
            n_first: 0,
            only: 0,
        }
    }
}

impl Dfa {
    fn build(&mut self, pats: Vec<Vec<u8>>) {
        self.pats = pats;
        struct Node {
            next: [i32; 256],
            depth: usize,
            word: i32,
        }
        let mut t = vec![Node {
            next: [-1; 256],
            depth: 0,
            word: -1,
        }];
        for (i, pat) in self.pats.iter().enumerate() {
            let mut cur = 0usize;
            for &c in pat {
                let ci = c as usize;
                if t[cur].next[ci] < 0 {
                    let d = t[cur].depth + 1;
                    let idx = t.len();
                    t.push(Node {
                        next: [-1; 256],
                        depth: d,
                        word: -1,
                    });
                    t[cur].next[ci] = idx as i32;
                }
                cur = t[cur].next[ci] as usize;
            }
            if cur != 0 && t[cur].word < 0 {
                t[cur].word = i as i32;
            }
        }
        let n = t.len();
        self.tr = vec![0u16; n * 256];
        self.depth = vec![0u16; n];
        self.word = vec![-1i16; n];
        let mut fail = vec![0usize; n];
        let mut order = Vec::with_capacity(n);
        for c in 0..256usize {
            let v = t[0].next[c];
            if v > 0 {
                let vu = v as usize;
                fail[vu] = 0;
                self.tr[c] = v as u16;
                order.push(vu);
            }
        }
        let mut k = 0usize;
        while k < order.len() {
            let u = order[k];
            k += 1;
            let fu = fail[u];
            for c in 0..256usize {
                let v = t[u].next[c];
                let via = self.tr[fu * 256 + c];
                if v > 0 {
                    let vu = v as usize;
                    fail[vu] = via as usize;
                    self.tr[u * 256 + c] = v as u16;
                    order.push(vu);
                } else {
                    self.tr[u * 256 + c] = via;
                }
            }
        }
        for i in 0..n {
            self.depth[i] = t[i].depth as u16;
            self.word[i] = t[i].word as i16;
        }
        self.first = [false; 256];
        self.n_first = 0;
        self.only = 0;
        for p in &self.pats {
            if !p.is_empty() && !self.first[p[0] as usize] {
                self.first[p[0] as usize] = true;
                self.only = p[0];
                self.n_first += 1;
            }
        }
    }

    #[inline]
    fn step(&self, s: u16, c: u8) -> u16 {
        self.tr[(s as usize) * 256 + (c as usize)]
    }

    #[inline]
    fn depth(&self, s: u16) -> usize {
        self.depth[s as usize] as usize
    }

    #[inline]
    fn word(&self, s: u16) -> i32 {
        self.word[s as usize] as i32
    }

    #[inline]
    fn pattern(&self, i: usize) -> &[u8] {
        &self.pats[i]
    }

    #[inline]
    fn skip(&self, slice: &[u8]) -> usize {
        if self.n_first == 1 {
            if slice.is_empty() {
                return 0;
            }
            // SAFETY: `slice` is valid for `slice.len()` bytes.
            let p = unsafe { libc::memchr(slice.as_ptr() as *const c_void, self.only as i32, slice.len()) };
            if p.is_null() {
                slice.len()
            } else {
                (p as usize) - (slice.as_ptr() as usize)
            }
        } else if self.n_first == 0 {
            slice.len()
        } else {
            let mut i = 0usize;
            while i < slice.len() && !self.first[slice[i] as usize] {
                i += 1;
            }
            i
        }
    }
}

// ================================================================== JsonScan & fallback JSON accept

#[derive(Copy, Clone, Eq, PartialEq)]
enum JsonRes {
    More,
    Fail,
    Done,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum JsonSt {
    Value,
    ValueWs,
    Str,
    StrEsc,
    StrHex,
    NumMinus,
    NumZero,
    NumInt,
    NumDot,
    NumFrac,
    NumE,
    NumSign,
    NumExp,
    Lit,
    After,
    ObjOpen,
    ObjKeyWs,
    KeyAfter,
    ArrOpen,
}

struct JsonScan {
    st: JsonSt,
    stack: Vec<u8>,
    lit: &'static [u8],
    lpos: usize,
    need: i32,
    key: bool,
}

impl Default for JsonScan {
    fn default() -> Self {
        Self {
            st: JsonSt::Value,
            stack: Vec::new(),
            lit: &[],
            lpos: 0,
            need: 0,
            key: false,
        }
    }
}

impl JsonScan {
    const K_MAX_DEPTH: usize = 1usize << 16;

    fn reset(&mut self) {
        self.st = JsonSt::Value;
        self.stack.clear();
        self.lit = &[];
        self.lpos = 0;
        self.need = 0;
    }

    #[inline]
    fn num_continues(c: u8) -> bool {
        c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-')
    }

    fn start_value(&mut self, c: u8) -> JsonRes {
        match c {
            b'{' => {
                if self.stack.len() >= Self::K_MAX_DEPTH {
                    return JsonRes::Fail;
                }
                self.stack.push(b'{');
                self.st = JsonSt::ObjOpen;
                JsonRes::More
            }
            b'[' => {
                if self.stack.len() >= Self::K_MAX_DEPTH {
                    return JsonRes::Fail;
                }
                self.stack.push(b'[');
                self.st = JsonSt::ArrOpen;
                JsonRes::More
            }
            b'"' => {
                self.st = JsonSt::Str;
                self.key = false;
                self.need = 0;
                JsonRes::More
            }
            b'-' => {
                self.st = JsonSt::NumMinus;
                JsonRes::More
            }
            b'0' => {
                self.st = JsonSt::NumZero;
                JsonRes::More
            }
            b't' => {
                self.st = JsonSt::Lit;
                self.lit = b"true";
                self.lpos = 1;
                JsonRes::More
            }
            b'f' => {
                self.st = JsonSt::Lit;
                self.lit = b"false";
                self.lpos = 1;
                JsonRes::More
            }
            b'n' => {
                self.st = JsonSt::Lit;
                self.lit = b"null";
                self.lpos = 1;
                JsonRes::More
            }
            b'1'..=b'9' => {
                self.st = JsonSt::NumInt;
                JsonRes::More
            }
            _ => JsonRes::Fail,
        }
    }

    fn push(&mut self, c: u8) -> JsonRes {
        loop {
            match self.st {
                JsonSt::Value => return self.start_value(c),
                JsonSt::ValueWs => {
                    if is_ws(c) {
                        return JsonRes::More;
                    }
                    self.st = JsonSt::Value;
                    continue;
                }
                JsonSt::Str => {
                    if self.need > 0 {
                        if (c & 0xC0) != 0x80 {
                            return JsonRes::Fail;
                        }
                        self.need -= 1;
                        return JsonRes::More;
                    }
                    if c == b'"' {
                        self.st = if self.key { JsonSt::KeyAfter } else { JsonSt::After };
                        return JsonRes::More;
                    }
                    if c == b'\\' {
                        self.st = JsonSt::StrEsc;
                        return JsonRes::More;
                    }
                    if c < 0x20 {
                        return JsonRes::Fail;
                    }
                    if c < 0x80 {
                        return JsonRes::More;
                    }
                    if (c & 0x40) == 0 {
                        return JsonRes::Fail;
                    }
                    if (c & 0x20) == 0 {
                        self.need = 1;
                        return JsonRes::More;
                    }
                    if (c & 0x10) == 0 {
                        self.need = 2;
                        return JsonRes::More;
                    }
                    if (c & 0x08) == 0 {
                        self.need = 3;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::StrEsc => {
                    if matches!(c, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                        self.st = JsonSt::Str;
                        return JsonRes::More;
                    }
                    if c == b'u' {
                        self.st = JsonSt::StrHex;
                        self.need = 4;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::StrHex => {
                    if !c.is_ascii_hexdigit() {
                        return JsonRes::Fail;
                    }
                    self.need -= 1;
                    if self.need == 0 {
                        self.st = JsonSt::Str;
                    }
                    return JsonRes::More;
                }
                JsonSt::NumMinus => {
                    if c == b'0' {
                        self.st = JsonSt::NumZero;
                        return JsonRes::More;
                    }
                    if (b'1'..=b'9').contains(&c) {
                        self.st = JsonSt::NumInt;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::NumZero => {
                    if c == b'.' {
                        self.st = JsonSt::NumDot;
                        return JsonRes::More;
                    }
                    if c == b'e' || c == b'E' {
                        self.st = JsonSt::NumE;
                        return JsonRes::More;
                    }
                    if Self::num_continues(c) {
                        return JsonRes::Fail;
                    }
                    self.st = JsonSt::After;
                    continue;
                }
                JsonSt::NumInt => {
                    if c.is_ascii_digit() {
                        return JsonRes::More;
                    }
                    if c == b'.' {
                        self.st = JsonSt::NumDot;
                        return JsonRes::More;
                    }
                    if c == b'e' || c == b'E' {
                        self.st = JsonSt::NumE;
                        return JsonRes::More;
                    }
                    if Self::num_continues(c) {
                        return JsonRes::Fail;
                    }
                    self.st = JsonSt::After;
                    continue;
                }
                JsonSt::NumDot => {
                    if c.is_ascii_digit() {
                        self.st = JsonSt::NumFrac;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::NumFrac => {
                    if c.is_ascii_digit() {
                        return JsonRes::More;
                    }
                    if c == b'e' || c == b'E' {
                        self.st = JsonSt::NumE;
                        return JsonRes::More;
                    }
                    if Self::num_continues(c) {
                        return JsonRes::Fail;
                    }
                    self.st = JsonSt::After;
                    continue;
                }
                JsonSt::NumE => {
                    if c == b'+' || c == b'-' {
                        self.st = JsonSt::NumSign;
                        return JsonRes::More;
                    }
                    if c.is_ascii_digit() {
                        self.st = JsonSt::NumExp;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::NumSign => {
                    if c.is_ascii_digit() {
                        self.st = JsonSt::NumExp;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::NumExp => {
                    if c.is_ascii_digit() {
                        return JsonRes::More;
                    }
                    if Self::num_continues(c) {
                        return JsonRes::Fail;
                    }
                    self.st = JsonSt::After;
                    continue;
                }
                JsonSt::Lit => {
                    if self.lpos >= self.lit.len() || self.lit[self.lpos] != c {
                        return JsonRes::Fail;
                    }
                    self.lpos += 1;
                    if self.lpos == self.lit.len() {
                        self.st = JsonSt::After;
                    }
                    return JsonRes::More;
                }
                JsonSt::After => {
                    if is_ws(c) {
                        return JsonRes::More;
                    }
                    if self.stack.is_empty() {
                        return JsonRes::Done;
                    }
                    if *self.stack.last().unwrap() == b'{' {
                        if c == b',' {
                            self.st = JsonSt::ObjKeyWs;
                            return JsonRes::More;
                        }
                        if c == b'}' {
                            self.stack.pop();
                            self.st = JsonSt::After;
                            return JsonRes::More;
                        }
                        return JsonRes::Fail;
                    }
                    if c == b',' {
                        self.st = JsonSt::ValueWs;
                        return JsonRes::More;
                    }
                    if c == b']' {
                        self.stack.pop();
                        self.st = JsonSt::After;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::ObjOpen => {
                    if is_ws(c) {
                        return JsonRes::More;
                    }
                    if c == b'}' {
                        self.stack.pop();
                        self.st = JsonSt::After;
                        return JsonRes::More;
                    }
                    if c == b'"' {
                        self.st = JsonSt::Str;
                        self.key = true;
                        self.need = 0;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::ObjKeyWs => {
                    if is_ws(c) {
                        return JsonRes::More;
                    }
                    if c == b'"' {
                        self.st = JsonSt::Str;
                        self.key = true;
                        self.need = 0;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::KeyAfter => {
                    if is_ws(c) {
                        return JsonRes::More;
                    }
                    if c == b':' {
                        self.st = JsonSt::ValueWs;
                        return JsonRes::More;
                    }
                    return JsonRes::Fail;
                }
                JsonSt::ArrOpen => {
                    if is_ws(c) {
                        return JsonRes::More;
                    }
                    if c == b']' {
                        self.stack.pop();
                        self.st = JsonSt::After;
                        return JsonRes::More;
                    }
                    self.st = JsonSt::Value;
                    continue;
                }
            }
        }
    }
}

/// Pure-Rust strict RFC 8259 JSON acceptor (matches `Json::accept` when used in pure-Rust tests).
fn rust_json_accept(mut s: &[u8]) -> bool {
    if s.starts_with(&[0xEF, 0xBB, 0xBF]) {
        s = &s[3..];
    }
    let ok_ws = |b: u8| matches!(b, b' ' | b'\t' | b'\r' | b'\n');
    let skip_ws = |s: &[u8], i: &mut usize| {
        while *i < s.len() && ok_ws(s[*i]) {
            *i += 1;
        }
    };
    fn parse_str(s: &[u8], i: &mut usize) -> bool {
        if *i >= s.len() || s[*i] != b'"' {
            return false;
        }
        *i += 1;
        let mut hi_surrogate = false;
        while *i < s.len() {
            let c = s[*i];
            if c == b'"' {
                if hi_surrogate {
                    return false;
                }
                *i += 1;
                return true;
            }
            if c == b'\\' {
                *i += 1;
                if *i >= s.len() {
                    return false;
                }
                let e = s[*i];
                *i += 1;
                if e == b'u' {
                    if *i + 4 > s.len() {
                        return false;
                    }
                    let Ok(hex) = std::str::from_utf8(&s[*i..*i + 4]) else {
                        return false;
                    };
                    let Ok(cp) = u16::from_str_radix(hex, 16) else {
                        return false;
                    };
                    *i += 4;
                    if (0xD800..=0xDBFF).contains(&cp) {
                        if hi_surrogate {
                            return false;
                        }
                        hi_surrogate = true;
                    } else if (0xDC00..=0xDFFF).contains(&cp) {
                        if !hi_surrogate {
                            return false;
                        }
                        hi_surrogate = false;
                    } else if hi_surrogate {
                        return false;
                    }
                    continue;
                }
                if hi_surrogate {
                    return false;
                }
                if !matches!(e, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    return false;
                }
                continue;
            }
            if hi_surrogate || c < 0x20 {
                return false;
            }
            if c < 0x80 {
                *i += 1;
            } else {
                let len = match c {
                    0xC2..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF4 => 4,
                    _ => return false,
                };
                if *i + len > s.len() || std::str::from_utf8(&s[*i..*i + len]).is_err() {
                    return false;
                }
                *i += len;
            }
        }
        false
    }
    fn parse_val(s: &[u8], i: &mut usize, depth: usize) -> bool {
        if depth > 4096 {
            return false;
        }
        while *i < s.len() && matches!(s[*i], b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        }
        if *i >= s.len() {
            return false;
        }
        match s[*i] {
            b'"' => parse_str(s, i),
            b't' => {
                if s[*i..].starts_with(b"true") {
                    *i += 4;
                    true
                } else {
                    false
                }
            }
            b'f' => {
                if s[*i..].starts_with(b"false") {
                    *i += 5;
                    true
                } else {
                    false
                }
            }
            b'n' => {
                if s[*i..].starts_with(b"null") {
                    *i += 4;
                    true
                } else {
                    false
                }
            }
            b'[' => {
                *i += 1;
                while *i < s.len() && matches!(s[*i], b' ' | b'\t' | b'\r' | b'\n') {
                    *i += 1;
                }
                if *i < s.len() && s[*i] == b']' {
                    *i += 1;
                    return true;
                }
                loop {
                    if !parse_val(s, i, depth + 1) {
                        return false;
                    }
                    while *i < s.len() && matches!(s[*i], b' ' | b'\t' | b'\r' | b'\n') {
                        *i += 1;
                    }
                    if *i >= s.len() {
                        return false;
                    }
                    if s[*i] == b']' {
                        *i += 1;
                        return true;
                    }
                    if s[*i] != b',' {
                        return false;
                    }
                    *i += 1;
                }
            }
            b'{' => {
                *i += 1;
                while *i < s.len() && matches!(s[*i], b' ' | b'\t' | b'\r' | b'\n') {
                    *i += 1;
                }
                if *i < s.len() && s[*i] == b'}' {
                    *i += 1;
                    return true;
                }
                loop {
                    while *i < s.len() && matches!(s[*i], b' ' | b'\t' | b'\r' | b'\n') {
                        *i += 1;
                    }
                    if !parse_str(s, i) {
                        return false;
                    }
                    while *i < s.len() && matches!(s[*i], b' ' | b'\t' | b'\r' | b'\n') {
                        *i += 1;
                    }
                    if *i >= s.len() || s[*i] != b':' {
                        return false;
                    }
                    *i += 1;
                    if !parse_val(s, i, depth + 1) {
                        return false;
                    }
                    while *i < s.len() && matches!(s[*i], b' ' | b'\t' | b'\r' | b'\n') {
                        *i += 1;
                    }
                    if *i >= s.len() {
                        return false;
                    }
                    if s[*i] == b'}' {
                        *i += 1;
                        return true;
                    }
                    if s[*i] != b',' {
                        return false;
                    }
                    *i += 1;
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = *i;
                if s[*i] == b'-' {
                    *i += 1;
                    if *i >= s.len() {
                        return false;
                    }
                }
                if s[*i] == b'0' {
                    *i += 1;
                } else if (b'1'..=b'9').contains(&s[*i]) {
                    while *i < s.len() && s[*i].is_ascii_digit() {
                        *i += 1;
                    }
                } else {
                    return false;
                }
                let mut is_float = false;
                if *i < s.len() && s[*i] == b'.' {
                    is_float = true;
                    *i += 1;
                    if *i >= s.len() || !s[*i].is_ascii_digit() {
                        return false;
                    }
                    while *i < s.len() && s[*i].is_ascii_digit() {
                        *i += 1;
                    }
                }
                if *i < s.len() && (s[*i] == b'e' || s[*i] == b'E') {
                    is_float = true;
                    *i += 1;
                    if *i < s.len() && (s[*i] == b'+' || s[*i] == b'-') {
                        *i += 1;
                    }
                    if *i >= s.len() || !s[*i].is_ascii_digit() {
                        return false;
                    }
                    while *i < s.len() && s[*i].is_ascii_digit() {
                        *i += 1;
                    }
                }
                if is_float {
                    let num_s = std::str::from_utf8(&s[start..*i]).unwrap_or("");
                    if let Ok(v) = num_s.parse::<f64>() {
                        if !v.is_finite() {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }
    let mut i = 0usize;
    if !parse_val(s, &mut i, 0) {
        return false;
    }
    skip_ws(s, &mut i);
    i == s.len()
}

fn rust_json_unquote(s: &[u8]) -> Option<Vec<u8>> {
    if s.len() < 2 || s[0] != b'"' || s[s.len() - 1] != b'"' {
        return None;
    }
    let mut out = Vec::with_capacity(s.len());
    let mut i = 1usize;
    let end = s.len() - 1;
    while i < end {
        let c = s[i];
        if c == b'"' || c < 0x20 {
            return None;
        }
        if c == b'\\' {
            i += 1;
            if i >= end {
                return None;
            }
            let e = s[i];
            i += 1;
            match e {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0C),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    if i + 4 > end {
                        return None;
                    }
                    let hex = std::str::from_utf8(&s[i..i + 4]).ok()?;
                    let cp = u16::from_str_radix(hex, 16).ok()?;
                    i += 4;
                    let code = if (0xD800..=0xDBFF).contains(&cp) {
                        if i + 6 > end || s[i] != b'\\' || s[i + 1] != b'u' {
                            return None;
                        }
                        let hex2 = std::str::from_utf8(&s[i + 2..i + 6]).ok()?;
                        let lo = u16::from_str_radix(hex2, 16).ok()?;
                        if !(0xDC00..=0xDFFF).contains(&lo) {
                            return None;
                        }
                        i += 6;
                        0x10000 + (((cp as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00))
                    } else if (0xDC00..=0xDFFF).contains(&cp) {
                        return None;
                    } else {
                        cp as u32
                    };
                    let ch = char::from_u32(code)?;
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                _ => return None,
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    Some(out)
}

// ================================================================== JSON text helpers & ValueOut

fn json_escape_into(out: &mut Vec<u8>, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut run_start = 0usize;
    for (i, &c) in bytes.iter().enumerate() {
        if c >= 0x20 && c != b'"' && c != b'\\' {
            continue;
        }
        out.extend_from_slice(&bytes[run_start..i]);
        run_start = i + 1;
        match c {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0C => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            _ => {
                out.extend_from_slice(b"\\u00");
                out.push(HEX[(c >> 4) as usize]);
                out.push(HEX[(c & 15) as usize]);
            }
        }
    }
    out.extend_from_slice(&bytes[run_start..]);
}

fn json_quote(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 2);
    out.push(b'"');
    json_escape_into(&mut out, s);
    out.push(b'"');
    out
}

fn utf8_tail(s: &[u8], from: usize) -> usize {
    let n = s.len();
    let avail = n.saturating_sub(from);
    let max_back = 3.min(avail);
    for back in 1..=max_back {
        let c = s[n - back];
        if (c & 0xC0) == 0x80 {
            continue;
        }
        let need = if (c & 0xE0) == 0xC0 {
            2
        } else if (c & 0xF0) == 0xE0 {
            3
        } else if (c & 0xF8) == 0xF0 {
            4
        } else {
            1
        };
        return if back < need { back } else { 0 };
    }
    0
}

fn strip_leading_newline(mut v: &[u8]) -> &[u8] {
    if v.first() == Some(&b'\n') {
        v = &v[1..];
    } else if v.len() >= 2 && v[0] == b'\r' && v[1] == b'\n' {
        v = &v[2..];
    }
    v
}

fn strip_trailing_newline(mut v: &[u8]) -> &[u8] {
    if v.last() == Some(&b'\n') {
        v = &v[..v.len() - 1];
        if v.last() == Some(&b'\r') {
            v = &v[..v.len() - 1];
        }
    }
    v
}

const K_CD_OPEN: &[u8] = b"<![CDATA[";
const K_CD_CLOSE: &[u8] = b"]]>";
const K_FENCE_OPEN: &[u8] = b"```json";
const K_FENCE_CLOSE: &[u8] = b"```";

fn strip_cdata_close<'a>(v: &mut &'a [u8], partial: bool) {
    if v.len() >= K_CD_CLOSE.len() && &v[v.len() - K_CD_CLOSE.len()..] == K_CD_CLOSE {
        *v = &v[..v.len() - K_CD_CLOSE.len()];
        return;
    }
    if !partial {
        return;
    }
    let mut hold = 0usize;
    while hold + 1 < K_CD_CLOSE.len() && v.len() > hold && v[v.len() - 1 - hold] == b']' {
        hold += 1;
    }
    *v = &v[..v.len() - hold];
}

fn unwrap_cdata<'a>(v: &mut &'a [u8], partial: bool) {
    if v.len() < K_CD_OPEN.len() {
        if partial && !v.is_empty() && K_CD_OPEN.starts_with(v) {
            *v = &[];
        }
        return;
    }
    if !v.starts_with(K_CD_OPEN) {
        return;
    }
    *v = &v[K_CD_OPEN.len()..];
    strip_cdata_close(v, partial);
}

fn trim_arg_name(mut v: &[u8]) -> &[u8] {
    if let Some(&b) = v.first() {
        if is_ws(b) {
            v = &v[1..];
        }
    }
    while let Some(&b) = v.last() {
        if is_ws(b) {
            v = &v[..v.len() - 1];
        } else {
            break;
        }
    }
    v
}

fn trim_trailing_ws(mut v: &[u8]) -> &[u8] {
    while let Some(&b) = v.last() {
        if is_ws(b) {
            v = &v[..v.len() - 1];
        } else {
            break;
        }
    }
    v
}

#[derive(Copy, Clone, Eq, PartialEq, Default)]
enum ValueMode {
    #[default]
    String,
    Raw,
}

#[derive(Default)]
struct ValueOut {
    mode: ValueMode,
    cdata: bool,
    lead: bool,
    trail: bool,
    buf: Vec<u8>,
    head: bool,
    opened: bool,
    container: bool,
    scalar: Vec<u8>,
    cont: Vec<u8>,
    json: bool,
    is_str: bool,
}

impl ValueOut {
    const K_HEAD: usize = 16;
    const K_TAIL: usize = 5;
    const K_SCALAR: usize = 28;

    fn begin(
        &mut self,
        m: ValueMode,
        cdata: bool,
        lead: bool,
        trail: bool,
        out: &mut Vec<u8>,
        json: bool,
    ) {
        self.mode = m;
        self.cdata = cdata;
        self.lead = lead;
        self.trail = trail;
        self.json = json;
        self.is_str = false;
        self.buf.clear();
        self.head = false;
        self.opened = false;
        self.container = false;
        self.scalar.clear();
        self.cont.clear();
        if self.mode == ValueMode::String {
            out.push(b'"');
        }
    }

    fn add(&mut self, p: &[u8], out: &mut Vec<u8>) {
        self.buf.extend_from_slice(p);
        if !self.head {
            if self.buf.len() < Self::K_HEAD {
                return;
            }
            let drop = {
                let v: &[u8] = &self.buf;
                let mut d = if self.lead {
                    v.len() - strip_leading_newline(v).len()
                } else {
                    0
                };
                if self.cdata && v[d..].starts_with(K_CD_OPEN) {
                    self.opened = true;
                    d += K_CD_OPEN.len();
                }
                d
            };
            self.buf.drain(..drop);
            self.head = true;
        }
        if self.buf.len() > Self::K_TAIL {
            let k = self.buf.len() - Self::K_TAIL;
            let chunk = self.buf[..k].to_vec();
            self.emit(&chunk, out);
            self.buf.drain(..k);
        }
    }

    fn finish(&mut self, partial: bool, out: &mut Vec<u8>, json_ok: &dyn Fn(&[u8]) -> bool) {
        let mut buf = std::mem::take(&mut self.buf);
        let mut v: &[u8] = &buf;
        if !self.head {
            if self.lead {
                v = strip_leading_newline(v);
            }
            if self.trail {
                v = strip_trailing_newline(v);
            }
            if self.cdata {
                unwrap_cdata(&mut v, partial);
            }
        } else {
            if self.trail {
                v = strip_trailing_newline(v);
            }
            if self.opened {
                strip_cdata_close(&mut v, partial);
            }
        }
        let tail = v.to_vec();
        buf.clear();
        self.buf = buf;
        self.emit(&tail, out);
        if self.mode == ValueMode::Raw && !self.json {
            if self.container {
                self.container_out(partial, out, json_ok);
            } else if self.is_str {
                if !partial {
                    out.push(b'"');
                }
            } else if partial {
                out.extend_from_slice(&self.scalar);
                self.scalar.clear();
            } else {
                self.scalar_out(out, json_ok);
            }
        }
        self.buf.clear();
    }

    fn held(&self) -> usize {
        self.buf.len() + self.scalar.len()
    }

    fn held_container(&self) -> usize {
        self.cont.len()
    }

    fn emit(&mut self, p: &[u8], out: &mut Vec<u8>) {
        if p.is_empty() {
            return;
        }
        if self.mode == ValueMode::String {
            json_escape_into(out, p);
            return;
        }
        if self.json {
            out.extend_from_slice(p);
            return;
        }
        if self.is_str {
            json_escape_into(out, p);
            return;
        }
        if self.container {
            self.cont.extend_from_slice(p);
            return;
        }
        self.scalar.extend_from_slice(p);
        let mut ws = 0usize;
        while ws < self.scalar.len() && is_ws(self.scalar[ws]) {
            ws += 1;
        }
        if ws <= 4 && ws < self.scalar.len() && (self.scalar[ws] == b'[' || self.scalar[ws] == b'{')
        {
            self.container = true;
            self.cont.clear();
            self.cont.extend_from_slice(&self.scalar[ws..]);
            self.scalar.clear();
            return;
        }
        if self.scalar.len() > Self::K_SCALAR || !Self::scalar_prefix(&self.scalar) {
            out.push(b'"');
            json_escape_into(out, &self.scalar);
            self.scalar.clear();
            self.is_str = true;
        }
    }

    fn scalar_prefix(mut v: &[u8]) -> bool {
        let mut ws = 0usize;
        while ws < v.len() && is_ws(v[ws]) {
            ws += 1;
        }
        if ws > 4 {
            return false;
        }
        v = &v[ws..];
        let mut tw = 0usize;
        while tw < v.len() && is_ws(v[v.len() - 1 - tw]) {
            tw += 1;
        }
        if tw > 4 {
            return false;
        }
        if tw > 0 && tw == v.len() {
            return true;
        }
        v = &v[..v.len() - tw];
        if v.is_empty() {
            return true;
        }
        for l in [
            &b"True"[..],
            b"False",
            b"None",
            b"true",
            b"false",
            b"null",
        ] {
            if v.len() <= l.len() && l.starts_with(v) {
                return true;
            }
        }
        Self::number_prefix(v)
    }

    fn number_prefix(v: &[u8]) -> bool {
        let mut i = 0usize;
        if i < v.len() && v[i] == b'-' {
            i += 1;
        }
        if i == v.len() {
            return true;
        }
        if v[i] == b'0' {
            i += 1;
        } else if (b'1'..=b'9').contains(&v[i]) {
            while i < v.len() && v[i].is_ascii_digit() {
                i += 1;
            }
        } else {
            return false;
        }
        if i < v.len() && v[i] == b'.' {
            i += 1;
            while i < v.len() && v[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < v.len() && (v[i] == b'e' || v[i] == b'E') {
            i += 1;
            if i < v.len() && (v[i] == b'+' || v[i] == b'-') {
                i += 1;
            }
            while i < v.len() && v[i].is_ascii_digit() {
                i += 1;
            }
        }
        i == v.len()
    }

    fn json_literal(w: &[u8]) -> Option<&'static [u8]> {
        match w {
            b"True" => Some(b"true"),
            b"False" => Some(b"false"),
            b"None" => Some(b"null"),
            _ => None,
        }
    }

    fn scalar_out(&mut self, out: &mut Vec<u8>, json_ok: &dyn Fn(&[u8]) -> bool) {
        let mut v = trim_trailing_ws(&self.scalar);
        while !v.is_empty() && is_ws(v[0]) {
            v = &v[1..];
        }
        if v.is_empty() {
            out.extend_from_slice(b"null");
        } else if let Some(lit) = Self::json_literal(v) {
            out.extend_from_slice(lit);
        } else if json_ok(v) {
            out.extend_from_slice(v);
        } else {
            out.extend_from_slice(&json_quote(&self.scalar));
        }
        self.scalar.clear();
    }

    fn container_out(&mut self, partial: bool, out: &mut Vec<u8>, json_ok: &dyn Fn(&[u8]) -> bool) {
        let mut j = Vec::with_capacity(self.cont.len() + 8);
        Self::normalise(&self.cont, &mut j);
        if partial || json_ok(&j) {
            out.extend_from_slice(&j);
        } else {
            out.extend_from_slice(&json_quote(&self.cont));
        }
        self.cont.clear();
    }

    fn normalise(v: &[u8], out: &mut Vec<u8>) {
        let mut in_single = false;
        let mut in_double = false;
        let mut i = 0usize;
        while i < v.len() {
            let c = v[i];
            if in_single || in_double {
                if c == b'\\' && i + 1 < v.len() {
                    i += 1;
                    let d = v[i];
                    if d == b'\'' {
                        out.push(b'\'');
                    } else if in_single && d == b'"' {
                        out.extend_from_slice(b"\\\"");
                    } else {
                        out.push(b'\\');
                        out.push(d);
                    }
                } else if c == if in_single { b'\'' } else { b'"' } {
                    in_single = false;
                    in_double = false;
                    out.push(b'"');
                } else if c == b'"' {
                    out.extend_from_slice(b"\\\"");
                } else if c < 0x20 {
                    json_escape_into(out, &[c]);
                } else {
                    out.push(c);
                }
                i += 1;
                continue;
            }
            if c.is_ascii_alphanumeric() || c == b'_' {
                let mut e = i + 1;
                while e < v.len() && (v[e].is_ascii_alphanumeric() || v[e] == b'_') {
                    e += 1;
                }
                let w = &v[i..e];
                if let Some(lit) = Self::json_literal(w) {
                    out.extend_from_slice(lit);
                } else {
                    out.extend_from_slice(w);
                }
                i = e;
                continue;
            }
            if c == b'\'' {
                in_single = true;
            } else if c == b'"' {
                in_double = true;
            }
            out.push(if c == b'\'' { b'"' } else { c });
            i += 1;
        }
    }
}

// ================================================================== ContentOut

#[derive(Default)]
struct ContentOut {
    pend: Vec<u8>,
    ws: usize,
    term: usize,
    ts: u16,
}

impl ContentOut {
    fn add(&mut self, bytes: &[u8], terms: Option<&Dfa>, full: &mut Vec<u8>) {
        for &c in bytes {
            if c == b' ' || c == b'\n' {
                if self.ws == 0 {
                    self.term = match terms {
                        Some(t) if t.word(self.ts) >= 0 => t.depth(self.ts),
                        _ => 0,
                    };
                }
                self.ws += 1;
            } else {
                self.ws = 0;
            }
            if let Some(t) = terms {
                self.ts = t.step(self.ts, c);
            }
        }
        self.pend.extend_from_slice(bytes);
        let hold = if self.ws != 0 {
            self.ws + self.term
        } else {
            terms.map_or(0, |t| t.depth(self.ts))
        };
        if self.pend.len() > hold {
            let cut = self.pend.len() - hold;
            full.extend_from_slice(&self.pend[..cut]);
            self.pend.drain(..cut);
        }
    }

    fn finish(&mut self, list: &[Vec<u8>], full: &mut Vec<u8>) {
        Self::trim_with(&mut self.pend, list);
        full.extend_from_slice(&self.pend);
        self.pend.clear();
    }

    fn held_space(&self) -> usize {
        self.ws.min(self.pend.len())
    }

    fn pending(&self) -> &[u8] {
        &self.pend
    }

    fn trim_with(s: &mut Vec<u8>, list: &[Vec<u8>]) {
        while let Some(&b) = s.last() {
            if b == b'\n' || b == b' ' {
                s.pop();
            } else {
                break;
            }
        }
        for t in list {
            if !t.is_empty() && s.ends_with(t) {
                s.truncate(s.len() - t.len());
                break;
            }
        }
    }

    fn held_other(&self) -> usize {
        self.pend.len() - self.held_space()
    }
}

// ================================================================== ReplyFormat

#[repr(u8)]
#[derive(Copy, Clone, Eq, PartialEq)]
enum ObjLitKind {
    String = 0,
    Close = 1,
    End = 2,
}

pub struct ReplyFormat {
    f: ChatFormat,
    open_core: Vec<u8>,
    open_trail: Vec<u8>,
    close_core: Vec<u8>,
    close_trail: Vec<u8>,
    ns_core: Vec<u8>,
    ns_trail: Vec<u8>,
    end_core: Vec<u8>,
    end_trail: Vec<u8>,
    co_core: Vec<u8>,
    co_trail: Vec<u8>,
    section_open_core: Vec<u8>,
    section_close_core: Vec<u8>,
    openers: Vec<Vec<u8>>,
    text_markers: Vec<Vec<u8>>,
    section_open_hit: usize,
    section_close_hit: usize,
    think_open_hit: usize,
    think_close_hit: usize,
    body_section_close_hit: usize,
    name_end: Vec<u8>,
    name_end_json: Vec<u8>,
    name_end_core: Vec<u8>,
    name_end_json_core: Vec<u8>,
    value_core: Vec<u8>,
    cc_core: Vec<u8>,
    think: Dfa,
    think_breaks: Dfa,
    text: Dfa,
    arg_name: Dfa,
    value: Dfa,
    junk: Dfa,
    arg_name_loose: Dfa,
    value_loose: Dfa,
    longest: usize,

    object: bool,
    ns_object: bool,
    name_open: bool,
    obj_lits: Vec<Vec<u8>>,
    obj_lit_kind: Vec<ObjLitKind>,
    obj_str: Dfa,
    obj_bare: Dfa,
    obj_key: Dfa,
    obj_qstr: Dfa,
    obj_sqstr: Dfa,
    bare_cc: i32,
    bare_ce: i32,
    key_cc: i32,
    key_ce: i32,

    text_think: Dfa,
    think_only: Dfa,
    harmony_hdr: Dfa,
    harmony_body: Dfa,
}

fn split_ws(tag: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut a = 0usize;
    let mut b = tag.len();
    while a < b && is_ws(tag[a]) {
        a += 1;
    }
    while b > a && is_ws(tag[b - 1]) {
        b -= 1;
    }
    (tag[a..b].to_vec(), tag[b..].to_vec())
}

impl ReplyFormat {
    pub fn compile(f: ChatFormat) -> Arc<Self> {
        let mut r = Self {
            f: f.clone(),
            open_core: Vec::new(),
            open_trail: Vec::new(),
            close_core: Vec::new(),
            close_trail: Vec::new(),
            ns_core: Vec::new(),
            ns_trail: Vec::new(),
            end_core: Vec::new(),
            end_trail: Vec::new(),
            co_core: Vec::new(),
            co_trail: Vec::new(),
            section_open_core: Vec::new(),
            section_close_core: Vec::new(),
            openers: Vec::new(),
            text_markers: Vec::new(),
            section_open_hit: usize::MAX,
            section_close_hit: usize::MAX,
            think_open_hit: usize::MAX,
            think_close_hit: usize::MAX,
            body_section_close_hit: usize::MAX,
            name_end: Vec::new(),
            name_end_json: Vec::new(),
            name_end_core: Vec::new(),
            name_end_json_core: Vec::new(),
            value_core: Vec::new(),
            cc_core: Vec::new(),
            think: Dfa::default(),
            think_breaks: Dfa::default(),
            text: Dfa::default(),
            arg_name: Dfa::default(),
            value: Dfa::default(),
            junk: Dfa::default(),
            arg_name_loose: Dfa::default(),
            value_loose: Dfa::default(),
            longest: 0,
            object: false,
            ns_object: false,
            name_open: false,
            obj_lits: Vec::new(),
            obj_lit_kind: Vec::new(),
            obj_str: Dfa::default(),
            obj_bare: Dfa::default(),
            obj_key: Dfa::default(),
            obj_qstr: Dfa::default(),
            obj_sqstr: Dfa::default(),
            bare_cc: -1,
            bare_ce: -1,
            key_cc: -1,
            key_ce: -1,
            text_think: Dfa::default(),
            think_only: Dfa::default(),
            harmony_hdr: Dfa::default(),
            harmony_body: Dfa::default(),
        };

        if f.harmony() {
            r.harmony_hdr.build(vec![
                b"<|message|>".to_vec(),
                b"<|end|>".to_vec(),
                b"<|call|>".to_vec(),
                b"<|return|>".to_vec(),
            ]);
            r.harmony_body.build(vec![
                b"<|end|>".to_vec(),
                b"<|call|>".to_vec(),
                b"<|return|>".to_vec(),
                b"<|start|>".to_vec(),
            ]);
            r.longest = b"<|constrain|>".len();
            return Arc::new(r);
        }

        (r.open_core, r.open_trail) = split_ws(&f.reasoning_open);
        (r.close_core, r.close_trail) = split_ws(&f.reasoning_close);
        (r.ns_core, r.ns_trail) = split_ws(&f.name_suffix);
        (r.end_core, r.end_trail) = split_ws(&f.call_end);
        (r.co_core, r.co_trail) = split_ws(&f.call_open);

        if f.call_open.is_empty() {
            r.openers = vec![f.name_prefix.clone()];
        } else {
            r.openers = vec![r.co_core.clone(), f.name_prefix.clone()];
        }
        r.text_markers = r.openers.clone();
        if !f.section_open.is_empty() {
            (r.section_open_core, _) = split_ws(&f.section_open);
            (r.section_close_core, _) = split_ws(&f.section_close);
            r.section_open_hit = r.text_markers.len();
            r.text_markers.push(r.section_open_core.clone());
            r.section_close_hit = r.text_markers.len();
            r.text_markers.push(r.section_close_core.clone());
        }
        r.name_end.extend_from_slice(&f.arg_name_suffix);
        r.name_end.extend_from_slice(&f.arg_value_prefix);
        if f.typed_tags() {
            r.name_end_json.extend_from_slice(&f.arg_name_suffix);
            r.name_end_json.extend_from_slice(&f.arg_json_value_prefix);
        }
        r.object = f.has_tools() && f.object_args();
        r.name_open = f.has_tools() && !r.object && r.ns_core.is_empty();
        if r.object && f.name_suffix.is_empty() {
            r.ns_object = true;
            r.ns_core = b"{".to_vec();
            r.ns_trail.clear();
        }
        if f.has_reasoning() {
            r.think.build(vec![r.close_core.clone()]);
            let mut b = vec![r.close_core.clone()];
            b.extend(f.reasoning_breaks.iter().cloned());
            r.think_breaks.build(b);
        }
        if f.reasoning_anywhere && f.has_reasoning() {
            let mut t = r.text_markers.clone();
            r.think_open_hit = t.len();
            t.push(r.open_core.clone());
            r.think_close_hit = t.len();
            t.push(r.close_core.clone());
            r.text_think.build(t);
            r.think_only
                .build(vec![r.open_core.clone(), r.close_core.clone()]);
        }
        if r.object {
            r.text.build(r.text_markers.clone());
            (r.cc_core, _) = split_ws(&f.call_close);
            let mut bare = vec![b",".to_vec(), b"}".to_vec(), b"]".to_vec()];
            let mut key = vec![b":".to_vec(), b",".to_vec(), b"}".to_vec()];
            if !f.object_string_open.is_empty() {
                r.obj_lits.push(f.object_string_open.clone());
                r.obj_lit_kind.push(ObjLitKind::String);
                let mut sp = vec![f.object_string_close.clone()];
                let mut qp = vec![b"\"".to_vec(), b"\\\"".to_vec(), f.object_string_close.clone()];
                let mut sq = vec![b"'".to_vec(), b"\\'".to_vec(), f.object_string_close.clone()];
                if !r.cc_core.is_empty() {
                    sp.push(r.cc_core.clone());
                    qp.push(r.cc_core.clone());
                    sq.push(r.cc_core.clone());
                }
                r.obj_str.build(sp);
                r.obj_qstr.build(qp);
                r.obj_sqstr.build(sq);
            }
            if !r.cc_core.is_empty() {
                r.obj_lits.push(r.cc_core.clone());
                r.obj_lit_kind.push(ObjLitKind::Close);
                r.bare_cc = bare.len() as i32;
                bare.push(r.cc_core.clone());
                r.key_cc = key.len() as i32;
                key.push(r.cc_core.clone());
            }
            if !r.end_core.is_empty() && r.end_core != r.cc_core {
                r.obj_lits.push(r.end_core.clone());
                r.obj_lit_kind.push(ObjLitKind::End);
                r.bare_ce = bare.len() as i32;
                bare.push(r.end_core.clone());
                r.key_ce = key.len() as i32;
                key.push(r.end_core.clone());
            }
            r.obj_bare.build(bare);
            r.obj_key.build(key);
        } else if f.has_tools() {
            r.text.build(r.text_markers.clone());
            (r.name_end_core, _) = split_ws(&r.name_end);
            (r.name_end_json_core, _) = split_ws(&r.name_end_json);
            (r.value_core, _) = split_ws(&f.arg_value_suffix);
            if f.typed_tags() {
                r.arg_name
                    .build(vec![r.name_end.clone(), r.name_end_json.clone()]);
                r.arg_name_loose
                    .build(vec![r.name_end_core.clone(), r.name_end_json_core.clone()]);
            } else {
                r.arg_name.build(vec![r.name_end.clone()]);
                r.arg_name_loose.build(vec![r.name_end_core.clone()]);
            }
            r.value.build(vec![f.arg_value_suffix.clone()]);
            r.value_loose.build(vec![r.value_core.clone()]);
            (r.cc_core, _) = split_ws(&f.call_close);
            let apart = |a: &[u8], b: &[u8]| -> bool {
                find_bytes(a, b).is_none() && find_bytes(b, a).is_none()
            };
            if !apart(&r.cc_core, &f.arg_prefix) || !apart(&r.cc_core, &r.end_core) {
                r.cc_core.clear();
            }
            let mut junk = vec![f.arg_prefix.clone(), r.end_core.clone()];
            if !r.cc_core.is_empty() {
                junk.push(r.cc_core.clone());
            }
            if !r.section_close_core.is_empty() {
                r.body_section_close_hit = junk.len();
                junk.push(r.section_close_core.clone());
            }
            r.junk.build(junk);
        }

        let delims: [&[u8]; 15] = [
            &f.reasoning_open,
            &f.reasoning_close,
            &f.section_open,
            &f.section_close,
            &f.call_open,
            &f.call_close,
            &f.name_prefix,
            &f.name_suffix,
            &f.call_end,
            &f.arg_prefix,
            &r.name_end,
            &r.name_end_json,
            &f.arg_value_suffix,
            &f.object_string_open,
            &f.object_string_close,
        ];
        for s in delims {
            r.longest = r.longest.max(s.len());
        }
        for s in &f.reasoning_breaks {
            r.longest = r.longest.max(s.len());
        }
        Arc::new(r)
    }
}

// ================================================================== loose DSML fallback

const K_DSML: &[u8] = b"\xEF\xBD\x9CDSML\xEF\xBD\x9C";

fn tool_declared(tools: &[Tool], name: &[u8]) -> bool {
    tools.iter().any(|t| t.name == name)
}

fn loose_call_open(s: &[u8], at: usize, tools: &[Tool]) -> Option<(Vec<u8>, usize)> {
    if at >= s.len() || s[at] != b'<' {
        return None;
    }
    let mut p = at + 1;
    if p + K_DSML.len() <= s.len() && &s[p..p + K_DSML.len()] == K_DSML {
        p += K_DSML.len();
        while p < s.len() && is_ws(s[p]) {
            p += 1;
        }
    }
    if p + 7 <= s.len() && &s[p..p + 7] == b"invoke " {
        let q_rel = find_bytes(&s[p..], b"name=\"")?;
        let q = p + q_rel;
        if q + 6 >= s.len() {
            return None;
        }
        let e_rel = find_bytes(&s[q + 6..], b"\"")?;
        let e = q + 6 + e_rel;
        let name = s[q + 6..e].to_vec();
        if !tool_declared(tools, &name) {
            return None;
        }
        let gt_rel = find_bytes(&s[e..], b">")?;
        return Some((name, e + gt_rel + 1));
    }
    let mut q = p;
    while q < s.len() && (s[q].is_ascii_alphanumeric() || matches!(s[q], b'_' | b'.' | b':' | b'-'))
    {
        q += 1;
    }
    if q == p {
        return None;
    }
    let name = s[p..q].to_vec();
    if !tool_declared(tools, &name) {
        return None;
    }
    while q < s.len() && is_ws(s[q]) {
        q += 1;
    }
    if q >= s.len() || (s[q] != b'>' && s[q] != b'"') {
        return None;
    }
    let gt_rel = find_bytes(&s[q..], b">")?;
    Some((name, q + gt_rel + 1))
}

fn loose_argument(
    s: &[u8],
    at: usize,
    end: usize,
) -> Option<(Vec<u8>, Vec<u8>, bool, usize)> {
    let p_rel = find_bytes(&s[at..], b"parameter")?;
    let p = at + p_rel;
    if p >= end {
        return None;
    }
    let q_rel = find_bytes(&s[p..], b"name=\"")?;
    let q = p + q_rel;
    if q + 6 >= end {
        return None;
    }
    let e_rel = find_bytes(&s[q + 6..], b"\"")?;
    let e = q + 6 + e_rel;
    if e >= end {
        return None;
    }
    let name = s[q + 6..e].to_vec();
    let close_rel = find_bytes(&s[e..], b">")?;
    let close = e + close_rel;
    if close >= end {
        return None;
    }
    let tail1 = find_bytes(&s[close + 1..], b"</parameter").map(|x| close + 1 + x);
    let mut pat2 = Vec::with_capacity(2 + K_DSML.len() + 10);
    pat2.extend_from_slice(b"</");
    pat2.extend_from_slice(K_DSML);
    pat2.extend_from_slice(b" parameter");
    let tail2 = find_bytes(&s[close + 1..], &pat2).map(|x| close + 1 + x);
    let mut tail: Option<usize> = None;
    if let Some(t1) = tail1 {
        if t1 <= end {
            tail = Some(t1);
        }
    }
    if let Some(t2) = tail2 {
        if t2 <= end && tail.map_or(true, |t| t2 < t) {
            tail = Some(t2);
        }
    }
    let tail = tail?;
    let next_arg = match find_bytes(&s[tail..], b">").map(|x| tail + x) {
        Some(gt) if gt < end => gt + 1,
        _ => end,
    };
    let mut is_text = true;
    if let Some(t_rel) = find_bytes(&s[e..], b"string=\"") {
        let type_pos = e + t_rel;
        if type_pos < close {
            if let Some(te_rel) = find_bytes(&s[type_pos + 8..], b"\"") {
                let type_end = type_pos + 8 + te_rel;
                if type_end < close {
                    is_text = &s[type_pos + 8..type_end] != b"false";
                }
            }
        }
    }
    let value = s[close + 1..tail].to_vec();
    Some((name, value, is_text, next_arg))
}

fn parse_loose_dsml(
    msg: &mut ReplyMessage,
    tools: &[Tool],
    json_ok: &dyn Fn(&[u8]) -> bool,
) -> bool {
    let s = msg.content.clone();
    let mut first = None;
    let mut at = 0usize;
    while let Some(rel) = find_bytes(&s[at..], b"<") {
        let pos = at + rel;
        if loose_call_open(&s, pos, tools).is_some() {
            first = Some(pos);
            break;
        }
        at = pos + 1;
    }
    let Some(first) = first else {
        return false;
    };
    let section_end = find_bytes(&s[first..], b"</calls").map(|x| first + x);
    let last_end = find_bytes(&s[first..], b"</invoke").map(|x| first + x);
    if section_end.is_none() && last_end.is_none() {
        return false;
    }
    let mut calls = Vec::new();
    let mut last_call_end = first;
    let mut p = first;
    while p < s.len() {
        let Some((name, body)) = loose_call_open(&s, p, tools) else {
            break;
        };
        let Some(ce_rel) = find_bytes(&s[body..], b"</invoke") else {
            break;
        };
        let call_end = body + ce_rel;
        if section_end.map_or(false, |se| call_end > se) {
            break;
        }
        let mut args = vec![b'{'];
        let mut first_arg = true;
        let mut arg = body;
        while let Some((aname, avalue, is_text, next_arg)) = loose_argument(&s, arg, call_end) {
            if !first_arg {
                args.push(b',');
            }
            args.extend_from_slice(&json_quote(&aname));
            args.push(b':');
            if is_text {
                args.extend_from_slice(&json_quote(&avalue));
            } else if json_ok(&avalue) {
                args.extend_from_slice(&avalue);
            } else {
                args.extend_from_slice(&json_quote(&avalue));
            }
            first_arg = false;
            if next_arg <= arg {
                break;
            }
            arg = next_arg;
        }
        args.push(b'}');
        calls.push(ReplyCall {
            name,
            arguments: args,
            closed: true,
            at: 0,
            content_at: 0,
            content_held: Vec::new(),
        });
        last_call_end = call_end;
        let Some(nc_rel) = find_bytes(&s[call_end + 8..], b"<") else {
            break;
        };
        let next_call = call_end + 8 + nc_rel;
        if section_end.map_or(false, |se| next_call > se) {
            break;
        }
        p = next_call;
    }
    if calls.is_empty() {
        return false;
    }
    let anchor = section_end.unwrap_or(last_call_end);
    let end = find_bytes(&s[anchor..], b">").map_or(s.len(), |x| anchor + x + 1);
    let mut combined = Vec::with_capacity(first + (s.len() - end));
    combined.extend_from_slice(&s[..first]);
    combined.extend_from_slice(&s[end..]);
    let mut b = 0usize;
    let mut e2 = combined.len();
    while b < e2 && is_ws(combined[b]) {
        b += 1;
    }
    while e2 > b && is_ws(combined[e2 - 1]) {
        e2 -= 1;
    }
    msg.content = combined[b..e2].to_vec();
    msg.calls = calls;
    true
}

// ================================================================== ReplyParser

pub struct ReplyParser {
    fmt: Arc<ReplyFormat>,
    opt: ReplyOptions,
    tail: Vec<u8>,
    calls: bool,
    breaks: bool,
    pure: bool,
    anywhere: bool,
    tools: Vec<Tool>,
    by_name: HashMap<Vec<u8>, usize>,
    terminators: Vec<Vec<u8>>,
    terms: Dfa,
    has_terms: bool,
    json_accept: Option<JsonAcceptFn>,
}

impl ReplyParser {
    pub fn create(
        fmt: Arc<ReplyFormat>,
        opt: ReplyOptions,
        tools_in: Vec<Tool>,
        want_calls: bool,
        json_accept: Option<JsonAcceptFn>,
    ) -> Result<Arc<Self>, (i32, String)> {
        if want_calls && !fmt.f.has_tools() {
            return Err((
                RAD_E_UNSUPPORTED,
                "this model's reply format has no tool calls".to_string(),
            ));
        }

        let mut tools = Vec::new();
        let mut by_name = HashMap::new();
        if want_calls {
            if fmt.f.harmony() {
                for t in tools_in {
                    if !by_name.contains_key(&t.name) {
                        by_name.insert(t.name.clone(), tools.len());
                    }
                    tools.push(t);
                }
            } else {
                for t in tools_in {
                    for pname in &t.arms {
                        for ne in [&fmt.name_end, &fmt.name_end_json] {
                            if ne.is_empty() {
                                continue;
                            }
                            let mut probe = pname.clone();
                            probe.extend_from_slice(ne);
                            if !fmt.object && find_bytes(&probe, ne) != Some(pname.len()) {
                                return Err((
                                    RAD_E_INVAL,
                                    format!(
                                        "parameter '{}' of tool '{}' contains '{}', which this model's tool-call format uses to end an argument name",
                                        String::from_utf8_lossy(pname),
                                        String::from_utf8_lossy(&t.name),
                                        String::from_utf8_lossy(ne)
                                    ),
                                ));
                            }
                        }
                    }
                    if fmt.name_open {
                        for d in [&fmt.f.arg_prefix, &fmt.end_core] {
                            let mut probe = t.name.clone();
                            probe.extend_from_slice(d);
                            if find_bytes(&probe, d) != Some(t.name.len()) {
                                return Err((
                                    RAD_E_INVAL,
                                    format!(
                                        "tool '{}' has a name running into '{}', which this model's tool-call format uses to end a function name",
                                        String::from_utf8_lossy(&t.name),
                                        String::from_utf8_lossy(d)
                                    ),
                                ));
                            }
                        }
                    } else {
                        let mut probe = t.name.clone();
                        probe.extend_from_slice(&fmt.f.name_suffix);
                        if find_bytes(&t.name, &fmt.ns_core).is_some()
                            || (!fmt.ns_object
                                && find_bytes(&probe, &fmt.f.name_suffix) != Some(t.name.len()))
                        {
                            return Err((
                                RAD_E_INVAL,
                                format!(
                                    "tool '{}' has a name containing '{}', which this model's tool-call format uses to end a function name",
                                    String::from_utf8_lossy(&t.name),
                                    String::from_utf8_lossy(&fmt.ns_core)
                                ),
                            ));
                        }
                    }
                    if !by_name.contains_key(&t.name) {
                        by_name.insert(t.name.clone(), tools.len());
                    }
                    tools.push(t);
                }
            }
        }

        let calls = want_calls && !opt.response_format;
        let terminators: Vec<Vec<u8>> = opt
            .terminators
            .iter()
            .filter(|t| !t.is_empty())
            .cloned()
            .collect();
        let has_terms = !terminators.is_empty();
        let mut terms = Dfa::default();
        terms.build(terminators.clone());

        if fmt.f.harmony() {
            return Ok(Arc::new(Self {
                fmt,
                opt,
                tail: Vec::new(),
                calls,
                breaks: false,
                pure: false,
                anywhere: false,
                tools,
                by_name,
                terminators,
                terms,
                has_terms,
                json_accept,
            }));
        }

        let breaks = want_calls && fmt.f.has_reasoning() && !fmt.f.reasoning_breaks.is_empty();
        let pure = !fmt.f.has_reasoning()
            && !want_calls
            && !opt.response_format
            && fmt.f.content_open.is_empty();
        let anywhere =
            fmt.f.reasoning_anywhere && fmt.f.has_reasoning() && opt.extract_reasoning && !opt.response_format;

        let mut tail = Vec::new();
        if fmt.f.has_reasoning() {
            match fmt.f.reasoning_in_prompt {
                ChatThink::FromPrompt => {
                    if !fmt.f.reasoning_open.is_empty() && !opt.generation_prompt.is_empty() {
                        if let Some(at) = find_bytes(&opt.generation_prompt, &fmt.f.reasoning_open) {
                            tail = opt.generation_prompt[at..].to_vec();
                        }
                    }
                }
                ChatThink::Always => tail = fmt.f.reasoning_open.clone(),
                ChatThink::Never => {}
            }
        }

        Ok(Arc::new(Self {
            fmt,
            opt,
            tail,
            calls,
            breaks,
            pure,
            anywhere,
            tools,
            by_name,
            terminators,
            terms,
            has_terms,
            json_accept,
        }))
    }

    pub fn hold_bound(&self) -> usize {
        let mut term = 0usize;
        for t in &self.terminators {
            term = term.max(t.len());
        }
        let mut frame = 0usize;
        if !self.fmt.f.message_open.is_empty() {
            frame = self.fmt.f.message_open.len()
                + self.fmt.open_core.len().max(self.fmt.f.content_open.len());
        }
        self.fmt.longest
            + frame
            + term.max(K_FENCE_OPEN.len())
            + ValueOut::K_HEAD
            + 1
            + 3 * 3
            + ValueOut::K_SCALAR
    }

    pub fn reasoning(&self) -> ReasoningMarkers {
        let f = &self.fmt;
        if !f.f.has_reasoning() {
            return ReasoningMarkers::default();
        }
        let starts_open = f.open_core.is_empty()
            || (!self.tail.is_empty()
                && (f.open_core.len() > self.tail.len()
                    || find_bytes(&self.tail[f.open_core.len()..], &f.close_core).is_none()));
        ReasoningMarkers {
            open: f.open_core.clone(),
            close: f.close_core.clone(),
            frame: f.f.message_open.clone(),
            starts_open,
        }
    }

    pub fn open(self: &Arc<Self>) -> ReplyStream {
        ReplyStream::new(Arc::clone(self))
    }

    #[inline]
    fn json_ok(&self, s: &[u8]) -> bool {
        if let Some(cb) = self.json_accept {
            cb(s.as_ptr(), s.len())
        } else {
            rust_json_accept(s)
        }
    }
}

// ================================================================== ReplyStream

#[derive(Copy, Clone, Eq, PartialEq)]
enum St {
    LeadWs,
    ThinkOpen,
    ThinkOpenWs,
    ContentOpen,
    Think,
    ThinkCloseWs,
    Text,
    OpenCoTail,
    OpenWs,
    OpenPrefix,
    OpenName,
    OpenTail,
    OpenPeek,
    OpenPeekArg,
    Body,
    BodyLit,
    ArgName,
    ValText,
    ValJson,
    ValJsonEnd,
    EndTail,
    Junk,
    AfterEnd,
    AfterEndLit,
    AfterCall,
    RfWs,
    RfFence,
    RfFenceWs,
    RfJson,
    RfClose,
    RfEnd,
    RfRaw,
    ObjStart,
    ObjKey,
    ObjKeyBare,
    ObjColon,
    ObjValue,
    ObjLit,
    ObjStr,
    ObjQStr,
    ObjQLook,
    ObjJStr,
    ObjBare,
    ObjAfter,
    ObjEnd,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Fr {
    Scan,
    Head,
    EnvHead,
    EnvValue,
    EnvTail,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Eh {
    Need,
    Canonical,
    KeyFirst,
    NameOnly,
    NameThenOther,
    Plain,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum HSt {
    Header,
    Body,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum HCh {
    Analysis,
    Commentary,
    Final,
    ToolCall,
    Drop,
}

const K_MAX_LOOSE_NAME: usize = 1024;
const K_MAX_LOOSE_HOLD: usize = 2 * K_MAX_LOOSE_NAME;
const K_HOLD_WINDOW: usize = 160;
const K_BARE_KEEP: usize = 64;
const K_RUN_KEEP: usize = 16;
const K_LOOK_KEEP: usize = 32;
const K_MAX_ENV_HEAD: usize = K_MAX_LOOSE_NAME + 64;

enum SegBuf<'a> {
    Slice(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> SegBuf<'a> {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Slice(s) => s,
            Self::Owned(v) => v,
        }
    }
}

pub struct ReplyStream {
    parser: Arc<ReplyParser>,
    has_text_dfa: bool,
    n_open: usize,

    msg: ReplyMessage,
    content: ContentOut,
    think_text: bool,
    open_answers: i32,
    think_pend: Vec<u8>,

    st: St,
    strict: bool,
    finished: bool,
    fed_tail: bool,
    post_call: bool,
    section_active: bool,
    section_calls_at_open: usize,
    pending_section_call: Option<usize>,

    ds: u16,
    hold: Vec<u8>,
    lhold: Vec<u8>,
    lpos: usize,
    trail: usize,

    origin: St,
    loose: bool,
    wrapped: bool,
    tag_end: usize,
    name_lt: bool,
    att: Vec<u8>,
    name: Vec<u8>,
    tool: i32,

    argc: usize,
    calls: usize,
    depth: i32,
    in_str: bool,
    esc: bool,
    param_typed: bool,
    has_param: bool,
    json_tag: bool,

    val: ValueOut,
    vmode: ValueMode,
    js: JsonScan,
    vheld: Vec<u8>,
    vs_pos: usize,
    fenced: bool,

    think_hold_on: bool,
    think_hold: Vec<u8>,
    think_handoff: bool,

    ostack: Vec<u8>,
    okey: bool,
    ocomma: bool,
    ofirst: bool,
    vpending: bool,
    bare_txt: Vec<u8>,
    jhi: Vec<u8>,
    srun: Vec<u8>,
    qtail: Vec<u8>,
    nq: usize,
    nb: usize,
    ns: usize,
    qmode: u8,
    qc: u8,

    sent_r: usize,
    sent_c: usize,
    sent_a: usize,
    cur: i32,

    fed: usize,
    seg_at: usize,
    att_at: usize,
    refeed: Vec<u8>,
    reread: usize,
    scratch: Vec<u8>,

    fr: Fr,
    fh: Vec<u8>,
    fpass: Vec<u8>,
    fr_on: bool,
    fr_env: bool,
    fr_lead: [bool; 256],
    fr_out: usize,
    fr_dropped: usize,
    fr_drops: Vec<(usize, usize)>,
    env_reversed: bool,
    ev_depth: i32,
    ev_started: bool,
    ev_str: bool,
    ev_esc: bool,
    et_str: bool,
    et_esc: bool,
    ev_end: usize,

    harmony_on: bool,
    hst: HSt,
    hch: HCh,
    hds: u16,
    hhold: Vec<u8>,
    hhdr: Vec<u8>,
    hcall_at: usize,
}

impl ReplyStream {
    fn new(parser: Arc<ReplyParser>) -> Self {
        let f = &parser.fmt;
        let st = if parser.pure { St::Text } else { St::LeadWs };
        let think_hold_on = parser.calls && !f.f.reasoning_breaks.is_empty();
        let (has_text_dfa, n_open) = if parser.anywhere {
            (true, if parser.calls { f.openers.len() } else { 0 })
        } else if parser.calls {
            (true, f.openers.len())
        } else {
            (false, 0)
        };

        let mut s = Self {
            parser,
            has_text_dfa,
            n_open,
            msg: ReplyMessage::default(),
            content: ContentOut::default(),
            think_text: false,
            open_answers: 0,
            think_pend: Vec::new(),
            st,
            strict: true,
            finished: false,
            fed_tail: false,
            post_call: false,
            section_active: false,
            section_calls_at_open: 0,
            pending_section_call: None,
            ds: 0,
            hold: Vec::new(),
            lhold: Vec::new(),
            lpos: 0,
            trail: 0,
            origin: St::Text,
            loose: false,
            wrapped: false,
            tag_end: 0,
            name_lt: false,
            att: Vec::new(),
            name: Vec::new(),
            tool: -1,
            argc: 0,
            calls: 0,
            depth: 0,
            in_str: false,
            esc: false,
            param_typed: false,
            has_param: false,
            json_tag: false,
            val: ValueOut::default(),
            vmode: ValueMode::String,
            js: JsonScan::default(),
            vheld: Vec::new(),
            vs_pos: 0,
            fenced: false,
            think_hold_on,
            think_hold: Vec::new(),
            think_handoff: false,
            ostack: Vec::new(),
            okey: false,
            ocomma: false,
            ofirst: false,
            vpending: false,
            bare_txt: Vec::new(),
            jhi: Vec::new(),
            srun: Vec::new(),
            qtail: Vec::new(),
            nq: 0,
            nb: 0,
            ns: 0,
            qmode: 0,
            qc: b'"',
            sent_r: 0,
            sent_c: 0,
            sent_a: 0,
            cur: -1,
            fed: 0,
            seg_at: 0,
            att_at: 0,
            refeed: Vec::new(),
            reread: 0,
            scratch: Vec::new(),
            fr: Fr::Scan,
            fh: Vec::new(),
            fpass: Vec::new(),
            fr_on: false,
            fr_env: false,
            fr_lead: [false; 256],
            fr_out: 0,
            fr_dropped: 0,
            fr_drops: Vec::new(),
            env_reversed: false,
            ev_depth: 0,
            ev_started: false,
            ev_str: false,
            ev_esc: false,
            et_str: false,
            et_esc: false,
            ev_end: 0,
            harmony_on: false,
            hst: HSt::Header,
            hch: HCh::Final,
            hds: 0,
            hhold: Vec::new(),
            hhdr: Vec::new(),
            hcall_at: 0,
        };
        s.harmony_init();
        s.frame_init();
        s
    }

    pub fn message(&self) -> &ReplyMessage {
        &self.msg
    }

    pub fn strict(&self) -> bool {
        self.strict
    }

    pub fn reread(&self) -> usize {
        self.reread
    }

    pub fn held(&self) -> RadRustReplyHeld {
        let lhold = if self.st == St::OpenPeekArg {
            0
        } else {
            self.lhold.len()
        };
        let call_pend = self
            .msg
            .calls
            .last()
            .map_or(0, |c| c.arguments.len() - self.sent_a);
        let fh_delim = if matches!(self.fr, Fr::Scan | Fr::Head) {
            self.fh.len()
        } else {
            0
        };
        let fh_struct = if matches!(self.fr, Fr::EnvHead | Fr::EnvTail) {
            self.fh.len()
        } else {
            0
        };
        RadRustReplyHeld {
            delimiter: self.hold.len()
                + lhold
                + self.val.held()
                + self.content.held_other()
                + (self.msg.reasoning.len() - self.sent_r)
                + (self.msg.content.len() - self.sent_c)
                + call_pend
                + self.srun.len()
                + self.qtail.len()
                + self.hhold.len()
                + fh_delim,
            space: self.content.held_space() + self.think_pend.len(),
            structure: self.att.len()
                + self.name.len()
                + self.vheld.len()
                + self.val.held_container()
                + self.jhi.len()
                + self.hhdr.len()
                + fh_struct,
        }
    }

    pub fn content_with_open_call(&self, reply: &[u8]) -> Vec<u8> {
        let Some(c) = self.msg.calls.last() else {
            return self.msg.content.clone();
        };
        if c.closed {
            return self.msg.content.clone();
        }
        let mut s = self.msg.content[..c.content_at.min(self.msg.content.len())].to_vec();
        s.extend_from_slice(&c.content_held);
        if c.at < reply.len() {
            s.extend_from_slice(&reply[c.at..]);
        }
        ContentOut::trim_with(&mut s, &self.parser.terminators);
        s
    }

    pub fn feed(&mut self, bytes: &[u8], out: Option<&mut Vec<ReplyEvent>>) {
        if self.finished {
            return;
        }
        let mut events = Vec::new();
        self.feed_tail(&mut events);
        if !bytes.is_empty() {
            if self.harmony_on {
                self.harmony_feed(bytes, &mut events);
            } else if self.fr_on {
                self.frame_feed(bytes, &mut events);
            } else {
                self.feed_raw(bytes, &mut events);
            }
        }
        if self.cur >= 0 {
            self.publish(self.cur, false, &mut events);
        }
        if let Some(dst) = out {
            for e in events {
                push_merged_event(dst, e);
            }
        }
    }

    pub fn finish(&mut self, out: Option<&mut Vec<ReplyEvent>>) {
        if self.finished {
            return;
        }
        let mut events = Vec::new();
        if self.harmony_on {
            self.harmony_finish(&mut events);
        } else {
            self.feed_tail(&mut events);
            if self.fr_on {
                self.frame_finish(&mut events);
            }
            self.finish_all(&mut events);
        }
        if out.is_none() && self.sent_r == 0 && self.sent_c == 0 && recover_unclosed_think_json_enabled() {
            self.promote_unclosed_think_json();
        }
        self.finished = true;
        if let Some(dst) = out {
            for e in events {
                push_merged_event(dst, e);
            }
        }
    }

    /// Promotes a standalone balanced JSON object stranded inside unclosed `<think>` to `content`.
    pub fn promote_unclosed_think_json(&mut self) {
        if self.msg.content.is_empty()
            && self.msg.calls.is_empty()
            && !self.msg.reasoning.is_empty()
            && is_balanced_json_object(&self.msg.reasoning)
        {
            std::mem::swap(&mut self.msg.content, &mut self.msg.reasoning);
            self.lenient();
        }
    }

    #[inline]
    fn lenient(&mut self) {
        self.strict = false;
    }

    fn emit_event(events: &mut Vec<ReplyEvent>, kind: EventKind, call: u32, text: &[u8]) {
        push_merged_event(
            events,
            ReplyEvent {
                kind,
                call,
                text: text.to_vec(),
            },
        );
    }

    fn publish(&mut self, ch: i32, all: bool, events: &mut Vec<ReplyEvent>) {
        let (s, sent, kind, call): (&[u8], usize, EventKind, u32) = if ch == 0 {
            (&self.msg.reasoning, self.sent_r, EventKind::Reasoning, 0)
        } else if ch == 1 {
            (&self.msg.content, self.sent_c, EventKind::Content, 0)
        } else if let Some(last) = self.msg.calls.last() {
            (
                &last.arguments,
                self.sent_a,
                EventKind::CallArgs,
                (self.msg.calls.len() - 1) as u32,
            )
        } else {
            return;
        };
        let end = if all {
            s.len()
        } else {
            s.len() - utf8_tail(s, sent)
        };
        if end > sent {
            Self::emit_event(events, kind, call, &s[sent..end]);
            if ch == 0 {
                self.sent_r = end;
            } else if ch == 1 {
                self.sent_c = end;
            } else {
                self.sent_a = end;
            }
        }
    }

    fn touch(&mut self, ch: i32, events: &mut Vec<ReplyEvent>) {
        if self.cur != ch && self.cur >= 0 {
            self.publish(self.cur, false, events);
        }
        self.cur = ch;
    }

    fn think_out(&mut self, p: &[u8], events: &mut Vec<ReplyEvent>) {
        if p.is_empty() || self.think_handoff {
            return;
        }
        self.touch(0, events);
        if !self.think_hold_on {
            if self.think_text {
                self.msg.reasoning.extend_from_slice(p);
                return;
            }
            for &b in p {
                if !is_blank(b) {
                    self.think_text = true;
                    break;
                }
            }
            self.think_pend.extend_from_slice(p);
            if self.think_text {
                self.msg.reasoning.extend_from_slice(&self.think_pend);
                self.think_pend.clear();
            }
            return;
        }
        self.think_hold.extend_from_slice(p);
        self.flush_think_hold(false);
    }

    fn emit_reasoning_upto(&mut self, emit: usize) {
        if emit == 0 {
            return;
        }
        let part = &self.think_hold[..emit];
        if self.think_text {
            self.msg.reasoning.extend_from_slice(part);
        } else {
            for &b in part {
                if !is_blank(b) {
                    self.think_text = true;
                    break;
                }
            }
            self.think_pend.extend_from_slice(part);
            if self.think_text {
                self.msg.reasoning.extend_from_slice(&self.think_pend);
                self.think_pend.clear();
            }
        }
    }

    fn tool_handoff_at(&self) -> Option<usize> {
        const EOM: &[u8] = b"<|eom|>";
        const START: &[u8] = b"<|start|>assistant";
        const TO: &[u8] = b"to=";
        let wstart = self.think_hold.len() - K_HOLD_WINDOW.min(self.think_hold.len());
        let mut p = None;
        let mut search = wstart;
        while let Some(rel) = find_bytes(&self.think_hold[search..], EOM) {
            let pos = search + rel;
            p = Some(pos);
            search = pos + 1;
        }
        let p = p?;
        let mut k = p + EOM.len();
        if self.think_hold[k..].starts_with(START) {
            k += START.len();
        }
        while k < self.think_hold.len() && is_ws(self.think_hold[k]) {
            k += 1;
        }
        if !self.think_hold[k..].starts_with(TO) {
            return None;
        }
        Some(p)
    }

    fn is_name_byte(c: u8) -> bool {
        c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-')
    }

    fn flush_think_hold(&mut self, final_feed: bool) {
        if self.think_handoff {
            return;
        }
        let mut emit = self.think_hold.len();
        if let Some(handoff) = self.tool_handoff_at() {
            emit = handoff;
            self.think_handoff = true;
        } else if !final_feed {
            let markers: [&[u8]; 3] = [b"<|eom|>", b"<|start|>", b"<|message|>"];
            for mk in markers {
                let max_k = mk.len().min(self.think_hold.len());
                for k in (1..=max_k).rev() {
                    if self.think_hold[self.think_hold.len() - k..] == mk[..k] {
                        emit = emit.min(self.think_hold.len() - k);
                    }
                }
            }
            let wstart_t = self.think_hold.len() - K_HOLD_WINDOW.min(self.think_hold.len());
            let mut at = None;
            let mut search = wstart_t;
            while let Some(rel) = find_bytes(&self.think_hold[search..], b"to=") {
                let pos = search + rel;
                at = Some(pos);
                search = pos + 1;
            }
            if let Some(at_pos) = at {
                let tail = self.think_hold[at_pos + 3..]
                    .iter()
                    .all(|&b| Self::is_name_byte(b));
                if tail {
                    let mut a = at_pos;
                    while a > 0 && is_ws(self.think_hold[a - 1]) {
                        a -= 1;
                    }
                    emit = emit.min(a);
                }
            }
            if emit >= self.think_hold.len() {
                self.emit_reasoning_upto(emit);
                self.think_hold.clear();
                return;
            }
        }
        if emit > 0 {
            self.emit_reasoning_upto(emit);
        }
        self.think_hold.drain(..emit);
        if final_feed {
            self.think_hold.clear();
        }
    }

    fn text_out(&mut self, p: &[u8], events: &mut Vec<ReplyEvent>) {
        if p.is_empty() {
            return;
        }
        if self.post_call
            && (!self.parser.fmt.f.call_open.is_empty() || !self.parser.opt.parallel_tool_calls)
        {
            self.lenient();
        }
        self.touch(1, events);
        let terms = if self.parser.has_terms {
            Some(&self.parser.terms)
        } else {
            None
        };
        self.content.add(p, terms, &mut self.msg.content);
    }

    fn args_out(&mut self, s: &[u8], events: &mut Vec<ReplyEvent>) {
        for &ch in s {
            if self.esc {
                self.esc = false;
                continue;
            }
            if ch == b'\\' && self.in_str {
                self.esc = true;
                continue;
            }
            if ch == b'"' {
                self.in_str = !self.in_str;
                continue;
            }
            if !self.in_str {
                if ch == b'{' {
                    self.depth += 1;
                } else if ch == b'}' {
                    self.depth -= 1;
                }
            }
        }
        self.touch(2, events);
        self.msg.calls.last_mut().unwrap().arguments.extend_from_slice(s);
    }

    fn flush_scratch(&mut self, events: &mut Vec<ReplyEvent>) {
        if !self.scratch.is_empty() {
            let s = std::mem::take(&mut self.scratch);
            self.args_out(&s, events);
        }
    }

    fn read_again(&mut self, bytes: &[u8]) {
        self.refeed.extend_from_slice(bytes);
        self.reread += bytes.len();
    }

    fn scan_with<F>(
        ds: &mut u16,
        hold: &mut Vec<u8>,
        d: &Dfa,
        slice: &[u8],
        mut sink: F,
    ) -> (usize, i32)
    where
        F: FnMut(&[u8]),
    {
        let mut p = 0usize;
        let e = slice.len();
        while p < e {
            if *ds == 0 {
                let q = p + d.skip(&slice[p..e]);
                if q > p {
                    sink(&slice[p..q]);
                }
                p = q;
                if p == e {
                    break;
                }
            }
            let c = slice[p];
            p += 1;
            let ns = d.step(*ds, c);
            let keep = d.depth(ns);
            let win = hold.len() + 1;
            if keep < win {
                let rel = win - keep;
                if rel <= hold.len() {
                    sink(&hold[..rel]);
                    hold.drain(..rel);
                    hold.push(c);
                } else {
                    if !hold.is_empty() {
                        let h = std::mem::take(hold);
                        sink(&h);
                    }
                    sink(&[c]);
                }
            } else {
                hold.push(c);
            }
            *ds = ns;
            let w = d.word(*ds);
            if w >= 0 {
                *ds = 0;
                hold.clear();
                return (p, w);
            }
        }
        (p, -1)
    }

    fn declared_prefix(&self, n: &[u8]) -> bool {
        let f = &self.parser.fmt;
        let suffix = if f.ns_object {
            &f.ns_core
        } else {
            &f.f.name_suffix
        };
        for t in &self.parser.tools {
            if t.name.len() + suffix.len() < n.len() {
                continue;
            }
            if n.len() <= t.name.len() {
                if t.name.starts_with(n) {
                    return true;
                }
            } else if n.starts_with(&t.name) && suffix.starts_with(&n[t.name.len()..]) {
                return true;
            }
        }
        false
    }

    fn name_stop(&self) -> (Option<usize>, usize) {
        let f = &self.parser.fmt;
        let stops: [&[u8]; 2] = [&f.f.arg_prefix, &f.end_core];
        let mut pend = 0usize;
        for (i, &t) in stops.iter().enumerate() {
            if self.name.len() >= t.len() && self.name.ends_with(t) {
                return (Some(i), self.name.len() - t.len());
            }
            let max_k = t.len().saturating_sub(1).min(self.name.len());
            for k in (pend + 1..=max_k).rev() {
                if self.name[self.name.len() - k..] == t[..k] {
                    pend = k;
                    break;
                }
            }
        }
        (None, self.name.len() - pend)
    }

    fn name_plausible(&self, n: &[u8]) -> bool {
        let mut i = 0usize;
        while i < n.len() && is_ws(n[i]) {
            i += 1;
        }
        let mut gap = false;
        while i < n.len() {
            let c = n[i];
            if c == b'<' {
                return self.declared_prefix(n);
            }
            if is_ws(c) {
                gap = true;
            } else if gap {
                return self.declared_prefix(n);
            }
            i += 1;
        }
        true
    }

    fn open_name_byte(&mut self, p: usize, events: &mut Vec<ReplyEvent>) -> usize {
        let (stop, len) = self.name_stop();
        let Some(stop_idx) = stop else {
            if len > K_MAX_LOOSE_NAME || !self.name_plausible(&self.name[..len]) {
                self.fail_attempt(events);
            }
            return p + 1;
        };
        let mut a = 0usize;
        while a < len && is_ws(self.name[a]) {
            a += 1;
        }
        let nm = trim_trailing_ws(&self.name[a..len]).to_vec();
        self.tool = self.parser.by_name.get(&nm).map_or(-1, |&idx| idx as i32);
        if self.tool < 0 && (nm.is_empty() || nm.contains(&b'<')) {
            self.fail_attempt(events);
            return p + 1;
        }
        self.name = nm;
        self.begin_call(a == 0, events);
        self.lpos = 0;
        self.lhold.clear();
        if stop_idx == 0 {
            self.start_arg();
        } else {
            self.finish_call_strictness();
            self.end_core_done(events);
        }
        p + 1
    }

    fn complete_section_call(&mut self, events: &mut Vec<ReplyEvent>) {
        if let Some(idx) = self.pending_section_call.take() {
            self.msg.calls[idx].closed = true;
            Self::emit_event(events, EventKind::CallEnd, idx as u32, &[]);
        }
    }

    fn open_section(&mut self) {
        if self.section_active {
            self.lenient();
            return;
        }
        self.section_active = true;
        self.section_calls_at_open = self.calls;
    }

    fn close_section(&mut self, events: &mut Vec<ReplyEvent>) {
        if !self.section_active {
            self.lenient();
            return;
        }
        if self.calls == self.section_calls_at_open {
            self.lenient();
        }
        self.complete_section_call(events);
        self.section_active = false;
    }

    fn abandon_call_at_section_close(&mut self, events: &mut Vec<ReplyEvent>) {
        self.lenient();
        if self.cur == 2 {
            self.publish(2, true, events);
        }
        self.cur = -1;
        self.section_active = false;
        self.post_call = false;
        self.ds = 0;
        self.hold.clear();
        self.lhold.clear();
        self.st = St::Text;
    }

    fn begin_attempt(&mut self, from: St, events: &mut Vec<ReplyEvent>) {
        self.origin = from;
        self.name.clear();
        self.tool = -1;
        self.lpos = 0;
        self.loose = false;
        self.wrapped = !self.parser.fmt.f.call_open.is_empty();
        if !self.parser.calls {
            self.fail_attempt(events);
            return;
        }
        self.st = if self.parser.fmt.f.call_open.is_empty() {
            St::OpenName
        } else {
            St::OpenWs
        };
    }

    fn begin_text_attempt(&mut self, which: usize) {
        let f = &self.parser.fmt;
        self.origin = St::Text;
        self.name.clear();
        self.tool = -1;
        self.lpos = 0;
        self.trail = 0;
        self.att = f.openers[which].clone();
        if f.f.call_open.is_empty() {
            self.loose = false;
            self.wrapped = false;
            self.st = St::OpenName;
        } else if which == 0 {
            self.loose = false;
            self.wrapped = true;
            self.st = St::OpenCoTail;
        } else {
            self.loose = true;
            self.wrapped = false;
            self.st = St::OpenName;
        }
    }

    #[inline]
    fn loose_ws(c: u8) -> bool {
        c <= b' '
    }

    fn close_with_no_block(&mut self) {
        if self.open_answers > 0 {
            self.open_answers -= 1;
        } else {
            self.lenient();
        }
    }

    fn answer_opened(&mut self) {
        if !self.parser.fmt.f.content_close.is_empty() {
            self.open_answers += 1;
        }
    }

    fn fail_attempt(&mut self, events: &mut Vec<ReplyEvent>) {
        if !self.loose {
            self.lenient();
        }
        self.loose = false;
        self.st = self.origin;
        self.ds = 0;
        self.hold.clear();
        self.lhold.clear();
        let att = std::mem::take(&mut self.att);
        if !att.is_empty() {
            if self.origin == St::Think {
                self.think_out(&att[..1], events);
            } else {
                self.text_out(&att[..1], events);
            }
            self.read_again(&att[1..]);
        }
    }

    fn begin_call(&mut self, exact: bool, events: &mut Vec<ReplyEvent>) {
        self.complete_section_call(events);
        if !exact || self.tool < 0 {
            self.lenient();
        }
        if !self.parser.opt.parallel_tool_calls && self.calls > 0 {
            self.lenient();
        }
        if self.cur >= 0 {
            self.publish(self.cur, false, events);
        }
        if self.cur == 2 {
            self.publish(2, true, events);
        }
        let ns_len = self.parser.fmt.ns_core.len();
        let nm = trim_trailing_ws(&self.name[..self.name.len() - ns_len]).to_vec();
        let call_at = self.fr_raw(self.att_at.saturating_sub(self.parser.tail.len()));
        let call_idx = self.msg.calls.len() as u32;
        self.msg.calls.push(ReplyCall {
            name: nm.clone(),
            arguments: Vec::new(),
            closed: false,
            at: call_at,
            content_at: self.msg.content.len(),
            content_held: self.content.pending().to_vec(),
        });
        self.sent_a = 0;
        self.cur = -1;
        Self::emit_event(events, EventKind::CallBegin, call_idx, &nm);
        self.depth = 0;
        self.in_str = false;
        self.esc = false;
        self.argc = 0;
        self.calls += 1;
        self.att.clear();
        self.post_call = false;
        if self.parser.fmt.object {
            self.obj_out(b"{", events);
            self.ostack.clear();
            self.ostack.push(b'{');
            self.okey = false;
            self.ocomma = false;
            self.vpending = false;
            self.ofirst = true;
            self.jhi.clear();
            self.st = if self.parser.fmt.ns_object {
                St::ObjKey
            } else {
                St::ObjStart
            };
            return;
        }
        self.args_out(b"{", events);
        self.st = St::Body;
    }

    fn obj_out(&mut self, s: &[u8], events: &mut Vec<ReplyEvent>) {
        if s.is_empty() {
            return;
        }
        self.touch(2, events);
        self.msg.calls.last_mut().unwrap().arguments.extend_from_slice(s);
    }

    fn obj_flush(&mut self, events: &mut Vec<ReplyEvent>) {
        if !self.scratch.is_empty() {
            let s = std::mem::take(&mut self.scratch);
            self.obj_out(&s, events);
        }
    }

    fn obj_sep(&mut self, events: &mut Vec<ReplyEvent>) {
        if self.ocomma {
            self.obj_out(b",", events);
            self.ocomma = false;
        }
        self.ofirst = false;
    }

    fn obj_done(&mut self, events: &mut Vec<ReplyEvent>) {
        if !self.parser.fmt.end_core.is_empty() {
            self.lpos = 0;
            self.lhold.clear();
            self.st = St::ObjEnd;
        } else {
            self.end_call(events);
        }
    }

    fn obj_close_bracket(&mut self, c: u8, events: &mut Vec<ReplyEvent>) {
        if self.ocomma {
            self.lenient();
            self.ocomma = false;
        }
        let top = self.ostack.pop().unwrap();
        if (top == b'{') != (c == b'}') {
            self.lenient();
        }
        if self.vpending {
            self.lenient();
            self.obj_out(b"null", events);
            self.vpending = false;
        }
        self.ofirst = false;
        self.obj_out(if top == b'{' { b"}" } else { b"]" }, events);
        if self.ostack.is_empty() {
            self.obj_done(events);
        } else {
            self.st = St::ObjAfter;
        }
    }

    fn obj_struct(&mut self, c: u8, events: &mut Vec<ReplyEvent>) {
        if c != b',' {
            self.obj_close_bracket(c, events);
            return;
        }
        if self.ocomma {
            self.lenient();
        }
        self.ocomma = true;
        self.ofirst = false;
        self.okey = *self.ostack.last().unwrap() == b'{';
        self.st = if self.okey { St::ObjKey } else { St::ObjValue };
    }

    fn obj_lit_start(&self, c: u8) -> bool {
        self.parser.fmt.obj_lits.iter().any(|l| l[0] == c)
    }

    fn obj_bare_begin(&mut self, events: &mut Vec<ReplyEvent>) {
        self.ds = 0;
        self.hold.clear();
        if self.okey {
            if !self.parser.fmt.f.object_bare_keys {
                self.lenient();
            }
            self.name.clear();
            self.st = St::ObjKeyBare;
            return;
        }
        self.obj_sep(events);
        self.vpending = false;
        self.bare_txt.clear();
        self.val
            .begin(ValueMode::Raw, false, false, false, &mut self.scratch, false);
        self.obj_flush(events);
        self.st = St::ObjBare;
    }

    fn bare_done(&mut self) {
        let v = trim_trailing_ws(&self.bare_txt);
        let is_json = self.bare_txt.len() < K_BARE_KEEP
            && !v.is_empty()
            && (v == b"true"
                || v == b"false"
                || v == b"null"
                || ((v[0] == b'-' || v[0].is_ascii_digit()) && self.parser.json_ok(v)));
        if !is_json {
            self.lenient();
        }
    }

    fn json_string_begin(&mut self, events: &mut Vec<ReplyEvent>) {
        if !self.parser.fmt.f.object_string_open.is_empty() {
            self.lenient();
        }
        self.obj_out(b"\"", events);
        self.vheld.clear();
        self.st = St::ObjJStr;
    }

    fn obj_lit_done(&mut self, kind: ObjLitKind, events: &mut Vec<ReplyEvent>) {
        if kind == ObjLitKind::String {
            self.obj_sep(events);
            if !self.okey {
                self.vpending = false;
            }
            self.obj_out(b"\"", events);
            self.ds = 0;
            self.hold.clear();
            self.str_begin();
            self.st = St::ObjStr;
            return;
        }
        self.lenient();
        self.ocomma = false;
        if kind == ObjLitKind::Close {
            self.end_call_at_close(events);
        } else {
            self.end_core_done(events);
        }
    }

    fn jstr_char(&mut self, q: &[u8], events: &mut Vec<ReplyEvent>) {
        if q.is_empty() {
            return;
        }
        if !self.jhi.is_empty() {
            self.lenient();
            self.jhi.clear();
            self.obj_out(b"\\ufffd", events);
        }
        self.touch(2, events);
        json_escape_into(&mut self.msg.calls.last_mut().unwrap().arguments, q);
    }

    fn jstr_escape_done(&mut self, e: &[u8], events: &mut Vec<ReplyEvent>) {
        if e.len() == 6 {
            if let Ok(hex) = std::str::from_utf8(&e[2..6]) {
                if let Ok(cp) = u32::from_str_radix(hex, 16) {
                    if (0xD800..=0xDBFF).contains(&cp) {
                        if !self.jhi.is_empty() {
                            self.lenient();
                            self.obj_out(b"\\ufffd", events);
                        }
                        self.jhi = e.to_vec();
                        return;
                    }
                    if (0xDC00..=0xDFFF).contains(&cp) {
                        if self.jhi.is_empty() {
                            self.lenient();
                            self.obj_out(b"\\ufffd", events);
                            return;
                        }
                        let mut pair = std::mem::take(&mut self.jhi);
                        pair.extend_from_slice(e);
                        self.obj_out(&pair, events);
                        return;
                    }
                }
            }
        }
        if !self.jhi.is_empty() {
            self.lenient();
            self.jhi.clear();
            self.obj_out(b"\\ufffd", events);
        }
        self.obj_out(e, events);
    }

    fn run_byte(c: u8) -> bool {
        matches!(c, b'}' | b']' | b'"' | b'`' | b'\'') || is_ws(c)
    }

    fn str_begin(&mut self) {
        self.srun.clear();
        self.nq = 0;
        self.nb = 0;
        self.ns = 0;
    }

    fn str_emit(&mut self, q: &[u8], events: &mut Vec<ReplyEvent>) {
        if q.is_empty() {
            return;
        }
        for &b in q {
            match b {
                b'"' => self.nq += 1,
                b'`' => self.nb += 1,
                b'\'' => self.ns += 1,
                _ => {}
            }
        }
        self.touch(2, events);
        json_escape_into(&mut self.msg.calls.last_mut().unwrap().arguments, q);
    }

    fn str_flush(&mut self, events: &mut Vec<ReplyEvent>) {
        let srun = std::mem::take(&mut self.srun);
        self.str_emit(&srun, events);
    }

    fn str_text(&mut self, q: &[u8], events: &mut Vec<ReplyEvent>) {
        let mut k = q.len();
        while k > 0 && Self::run_byte(q[k - 1]) {
            k -= 1;
        }
        if k > 0 {
            self.str_flush(events);
            self.str_emit(&q[..k], events);
        }
        self.srun.extend_from_slice(&q[k..]);
        if self.srun.len() > K_RUN_KEEP {
            let out_n = self.srun.len() - K_RUN_KEEP;
            let prefix = self.srun[..out_n].to_vec();
            self.str_emit(&prefix, events);
            self.srun.drain(..out_n);
        }
    }

    fn run_cut(&self) -> Option<usize> {
        let mut i = self.srun.len();
        let mut k = 0usize;
        while i > 0 && k < self.ostack.len() {
            let c = self.srun[i - 1];
            if is_ws(c) {
                i -= 1;
                continue;
            }
            let want = if self.ostack[k] == b'{' { b'}' } else { b']' };
            if c != want {
                break;
            }
            i -= 1;
            k += 1;
        }
        if k == self.ostack.len() && k > 0 {
            Some(i)
        } else {
            None
        }
    }

    fn cut_begin(&mut self, events: &mut Vec<ReplyEvent>) {
        let Some(cut) = self.run_cut() else {
            self.str_flush(events);
            let cc = self.parser.fmt.cc_core.clone();
            self.str_emit(&cc, events);
            return;
        };
        self.lenient();
        let mut keep = cut;
        if keep > 0 && matches!(self.srun[keep - 1], b'"' | b'`' | b'\'') {
            let c = self.srun[keep - 1];
            let base = match c {
                b'"' => self.nq,
                b'`' => self.nb,
                _ => self.ns,
            };
            let n = base + self.srun[..keep].iter().filter(|&&b| b == c).count();
            if n % 2 == 1 {
                keep -= 1;
            }
        }
        let srun_keep = self.srun[..keep].to_vec();
        self.str_emit(&srun_keep, events);
        self.srun.clear();
        self.jhi.clear();
        self.obj_out(if self.okey { b"\":null" } else { b"\"" }, events);
        self.vpending = false;
        self.ocomma = false;
        self.end_call(events);
    }

    fn q_verdict(&self) -> i32 {
        let q = &self.qtail;
        if q.len() > K_LOOK_KEEP {
            return 2;
        }
        let n = q.len();
        let mut i = 0usize;
        let mut top = self.ostack.len();
        while i < n && is_ws(q[i]) {
            i += 1;
        }
        while i < n && top > 0 && q[i] == if self.ostack[top - 1] == b'{' { b'}' } else { b']' } {
            top -= 1;
            i += 1;
            while i < n && is_ws(q[i]) {
                i += 1;
            }
        }
        if i == n {
            return 0;
        }
        let so = &self.parser.fmt.f.object_string_open;
        let r = &q[i..];
        let cc = &self.parser.fmt.cc_core;
        if !cc.is_empty() {
            if r.starts_with(cc) {
                return 1;
            }
            if cc.starts_with(r) {
                return 0;
            }
        }
        if top == 0 || q[i] != b',' {
            return 2;
        }
        i += 1;
        while i < n && is_ws(q[i]) {
            i += 1;
        }
        if i == n {
            return 0;
        }
        let r = &q[i..];
        let c = q[i];
        if r.starts_with(so) {
            return 1;
        }
        if so.starts_with(r) {
            return 0;
        }
        if self.ostack[top - 1] == b'{' {
            if !(c.is_ascii_alphabetic() || c == b'_') {
                return 2;
            }
            while i < n && (q[i].is_ascii_alphanumeric() || q[i] == b'_') {
                i += 1;
            }
            while i < n && is_ws(q[i]) {
                i += 1;
            }
            if i == n {
                return 0;
            }
            return if q[i] == b':' { 1 } else { 2 };
        }
        if matches!(c, b'"' | b'\'' | b'{' | b'[' | b'-') || c.is_ascii_digit() {
            1
        } else {
            2
        }
    }

    fn q_done(&mut self, closed: bool, events: &mut Vec<ReplyEvent>) {
        let again = std::mem::take(&mut self.qtail);
        if closed {
            self.str_flush(events);
            self.obj_string_done(events);
        } else {
            if self.qmode == 0 {
                self.qmode = 2;
            }
            let qc = self.qc;
            self.str_text(&[qc], events);
            self.st = St::ObjQStr;
        }
        self.read_again(&again);
    }

    fn obj_string_done(&mut self, events: &mut Vec<ReplyEvent>) {
        if !self.jhi.is_empty() {
            self.lenient();
            self.jhi.clear();
            self.obj_out(b"\\ufffd", events);
        }
        self.obj_out(b"\"", events);
        self.st = if self.okey { St::ObjColon } else { St::ObjAfter };
    }

    fn end_core_done(&mut self, events: &mut Vec<ReplyEvent>) {
        self.trail = 0;
        if self.parser.fmt.end_trail.is_empty() || self.loose {
            self.end_call(events);
        } else {
            self.st = St::EndTail;
        }
    }

    fn end_call(&mut self, events: &mut Vec<ReplyEvent>) {
        if self.parser.fmt.object {
            let mut close = if self.vpending {
                b"null".to_vec()
            } else {
                Vec::new()
            };
            self.vpending = false;
            for &b in self.ostack.iter().rev() {
                close.push(if b == b'{' { b'}' } else { b']' });
            }
            self.ostack.clear();
            self.obj_out(&close, events);
        } else {
            let close = vec![b'}'; self.depth.max(0) as usize];
            self.args_out(&close, events);
        }
        self.publish(2, true, events);
        let idx = self.msg.calls.len() - 1;
        if self.section_active {
            self.pending_section_call = Some(idx);
        } else {
            self.msg.calls[idx].closed = true;
            Self::emit_event(events, EventKind::CallEnd, idx as u32, &[]);
        }
        self.cur = -1;
        self.lpos = 0;
        self.lhold.clear();
        if self.parser.fmt.f.call_open.is_empty() {
            self.st = St::AfterCall;
        } else if self.wrapped {
            self.st = St::AfterEnd;
        } else {
            self.after_loose_call();
        }
    }

    fn end_call_at_close(&mut self, events: &mut Vec<ReplyEvent>) {
        self.lenient();
        self.end_call(events);
        if self.loose {
            self.after_loose_call();
        } else {
            self.st = St::AfterCall;
        }
    }

    fn end_loose_call_at_arg(&mut self, closed_name: bool, events: &mut Vec<ReplyEvent>) {
        let mut replay = self.parser.fmt.f.arg_prefix.clone();
        replay.extend_from_slice(&self.name);
        if closed_name {
            replay.extend_from_slice(self.name_end());
        }
        self.name.clear();
        self.name_lt = false;
        self.wrapped = false;
        self.end_call(events);
        self.read_again(&replay);
    }

    fn after_loose_call(&mut self) {
        self.loose = false;
        self.post_call = true;
        self.ds = 0;
        self.hold.clear();
        self.st = St::Text;
    }

    fn cur_tool(&self) -> Option<&Tool> {
        if self.tool >= 0 {
            Some(&self.parser.tools[self.tool as usize])
        } else {
            None
        }
    }

    fn begin_value(&mut self, events: &mut Vec<ReplyEvent>) {
        let ne_len = self.name_end().len();
        let name_slice = &self.name[..self.name.len() - ne_len];
        let nm_raw = trim_arg_name(name_slice);
        let mut nm = nm_raw.to_vec();
        let exact = nm.len() + ne_len == self.name.len();

        let mut found_param: Option<bool> = None;
        let mut set_lenient = false;
        if let Some(t) = self.cur_tool() {
            if let Some(p) = t.params.get(&nm) {
                if exact {
                    found_param = Some(p.typed);
                }
            } else if exact {
                let rep = if self.parser.fmt.f.arg_prefix.len() > 1 {
                    &self.parser.fmt.f.arg_prefix[1..]
                } else {
                    &[][..]
                };
                let mut rest: &[u8] = &nm;
                while !rep.is_empty() && rest.len() > rep.len() && rest.starts_with(rep) {
                    rest = &rest[rep.len()..];
                }
                if rest.len() < nm.len() {
                    if let Some(p) = t.params.get(rest) {
                        set_lenient = true;
                        nm = rest.to_vec();
                        found_param = Some(p.typed);
                    }
                }
            }
        }
        if set_lenient {
            self.lenient();
        }
        self.has_param = found_param.is_some();
        self.param_typed = found_param.unwrap_or(false);

        let mut key = if self.argc > 0 {
            vec![b',']
        } else {
            Vec::new()
        };
        key.extend_from_slice(&json_quote(&nm));
        key.push(b':');
        self.args_out(&key, events);
        self.argc += 1;
        self.name.clear();

        let as_json = if self.parser.fmt.f.typed_tags() {
            self.json_tag
        } else {
            self.has_param && self.param_typed
        };
        if as_json {
            self.js.reset();
            self.vheld.clear();
            self.st = St::ValJson;
        } else {
            self.start_text_value(ValueMode::String, events);
        }
    }

    fn name_end(&self) -> &[u8] {
        let f = &self.parser.fmt;
        if self.json_tag {
            if self.loose {
                &f.name_end_json_core
            } else {
                &f.name_end_json
            }
        } else if self.loose {
            &f.name_end_core
        } else {
            &f.name_end
        }
    }

    fn value_suffix(&self) -> &[u8] {
        let f = &self.parser.fmt;
        if self.loose {
            &f.value_core
        } else {
            &f.f.arg_value_suffix
        }
    }

    fn cdata(&self) -> bool {
        self.parser.fmt.f.string_value == ChatValue::Cdata
    }

    fn lead_newline(&self) -> bool {
        let ne = self.name_end();
        self.parser.fmt.f.value_newlines && (ne.is_empty() || *ne.last().unwrap() != b'\n')
    }

    fn extends(&self, lit: &[u8], c: u8) -> bool {
        self.lpos < lit.len() && lit[self.lpos] == c && lit.starts_with(&self.lhold[..self.lpos])
    }

    fn begin_value_out(&mut self, m: ValueMode, json: bool) {
        let cdata = self.cdata();
        let lead = self.lead_newline();
        let trail = self.parser.fmt.f.value_newlines;
        self.val
            .begin(m, cdata, lead, trail, &mut self.scratch, json);
    }

    fn start_text_value(&mut self, m: ValueMode, events: &mut Vec<ReplyEvent>) {
        self.vmode = m;
        self.begin_value_out(m, false);
        self.flush_scratch(events);
        self.ds = 0;
        self.hold.clear();
        self.st = St::ValText;
    }

    fn json_value_done(&mut self, text: &[u8], events: &mut Vec<ReplyEvent>) {
        let accepted = self.parser.json_ok(text);
        self.begin_value_out(ValueMode::Raw, accepted);
        self.val.add(text, &mut self.scratch);
        let p = Arc::clone(&self.parser);
        self.val.finish(false, &mut self.scratch, &|b| p.json_ok(b));
        self.flush_scratch(events);
    }

    // ------------------------------------------------------------ step

    fn step(&mut self, slice: &[u8], p: usize, events: &mut Vec<ReplyEvent>) -> usize {
        let e = slice.len();
        match self.st {
            St::LeadWs => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q < e {
                    self.st = self.after_lead();
                }
                q
            }
            St::ThinkOpen => {
                let c = slice[p];
                let open_core = &self.parser.fmt.open_core;
                if self.lpos < open_core.len() && open_core[self.lpos] == c {
                    self.lhold.push(c);
                    self.lpos += 1;
                    if self.lpos == open_core.len() {
                        self.lhold.clear();
                        self.trail = 0;
                        self.st = St::ThinkOpenWs;
                    }
                    return p + 1;
                }
                self.st = self.after_no_block();
                let again = std::mem::take(&mut self.lhold);
                self.read_again(&again);
                p
            }
            St::ContentOpen => {
                let c = slice[p];
                let co = &self.parser.fmt.f.content_open;
                if self.lpos < co.len() && co[self.lpos] == c {
                    self.lhold.push(c);
                    self.lpos += 1;
                    if self.lpos == co.len() {
                        self.lhold.clear();
                        self.answer_opened();
                        self.st = self.after_think();
                    }
                    return p + 1;
                }
                self.st = self.after_think();
                let again = std::mem::take(&mut self.lhold);
                self.read_again(&again);
                p
            }
            St::ThinkOpenWs => {
                let ot = &self.parser.fmt.open_trail;
                if self.trail >= ot.len() {
                    self.st = St::Think;
                    self.ds = 0;
                    self.hold.clear();
                    return p;
                }
                if slice[p] == ot[self.trail] {
                    self.trail += 1;
                    return p + 1;
                }
                self.trail += 1;
                p
            }
            St::Think => {
                let fmt = Arc::clone(&self.parser.fmt);
                let d = if self.parser.breaks {
                    &fmt.think_breaks
                } else {
                    &fmt.think
                };
                let mut ds = self.ds;
                let mut hold = std::mem::take(&mut self.hold);
                let mut sink_buf = Vec::new();
                let (adv, hit) = Self::scan_with(&mut ds, &mut hold, d, &slice[p..], |chunk| {
                    sink_buf.extend_from_slice(chunk);
                });
                self.ds = ds;
                self.hold = hold;
                if !sink_buf.is_empty() {
                    self.think_out(&sink_buf, events);
                }
                let np = p + adv;
                if hit == 0 {
                    self.flush_think_hold(true);
                    self.trail = 0;
                    self.st = St::ThinkCloseWs;
                } else if hit > 0 {
                    let marker = d.pattern(hit as usize).to_vec();
                    if !fmt.section_open_core.is_empty() && marker == fmt.section_open_core {
                        self.flush_think_hold(true);
                        self.open_section();
                        self.st = St::Text;
                    } else if !fmt.section_open_core.is_empty() && !self.section_active {
                        self.think_out(&marker, events);
                    } else {
                        self.att_at = self.here(np) - marker.len();
                        self.att = marker;
                        self.begin_attempt(St::Think, events);
                    }
                }
                np
            }
            St::ThinkCloseWs => {
                let ct = &self.parser.fmt.close_trail;
                if self.trail >= ct.len() {
                    self.st = self.after_think();
                    return p;
                }
                if slice[p] == ct[self.trail] {
                    self.trail += 1;
                    return p + 1;
                }
                self.trail += 1;
                p
            }
            St::Text => {
                if !self.has_text_dfa {
                    self.text_out(&slice[p..], events);
                    return e;
                }
                let fmt = Arc::clone(&self.parser.fmt);
                let d = if self.parser.anywhere {
                    if self.parser.calls {
                        &fmt.text_think
                    } else {
                        &fmt.think_only
                    }
                } else {
                    &fmt.text
                };
                let mut ds = self.ds;
                let mut hold = std::mem::take(&mut self.hold);
                let mut sink_buf = Vec::new();
                let (adv, hit) = Self::scan_with(&mut ds, &mut hold, d, &slice[p..], |chunk| {
                    sink_buf.extend_from_slice(chunk);
                });
                self.ds = ds;
                self.hold = hold;
                if !sink_buf.is_empty() {
                    self.text_out(&sink_buf, events);
                }
                let np = p + adv;
                if hit < 0 {
                    return np;
                }
                let uhit = hit as usize;
                if self.parser.anywhere && !self.parser.calls {
                    if hit == 0 {
                        self.trail = 0;
                        self.st = St::ThinkOpenWs;
                    } else {
                        self.close_with_no_block();
                    }
                    return np;
                }
                if uhit < self.n_open {
                    if !fmt.section_open_core.is_empty() && !self.section_active {
                        self.text_out(&fmt.text_markers[uhit], events);
                    } else {
                        self.att_at = self.here(np) - fmt.openers[uhit].len();
                        self.begin_text_attempt(uhit);
                    }
                } else if uhit == fmt.section_open_hit {
                    self.open_section();
                } else if uhit == fmt.section_close_hit {
                    if !self.section_active {
                        self.lenient();
                        self.text_out(&fmt.text_markers[uhit], events);
                    } else {
                        self.close_section(events);
                    }
                } else if uhit == fmt.think_open_hit {
                    self.trail = 0;
                    self.st = St::ThinkOpenWs;
                } else if uhit == fmt.think_close_hit {
                    self.close_with_no_block();
                }
                np
            }
            St::OpenCoTail => {
                let co_trail = &self.parser.fmt.co_trail;
                if self.trail < co_trail.len() && slice[p] == co_trail[self.trail] {
                    self.att.push(slice[p]);
                    self.trail += 1;
                    if self.trail == co_trail.len() {
                        self.st = St::OpenWs;
                    }
                    return p + 1;
                }
                self.loose = self.trail < co_trail.len();
                self.st = St::OpenWs;
                p
            }
            St::OpenWs => {
                let mut q = p;
                if self.loose {
                    while q < e && Self::loose_ws(slice[q]) {
                        self.att.push(slice[q]);
                        q += 1;
                    }
                } else {
                    while q < e && is_ws(slice[q]) {
                        self.att.push(slice[q]);
                        q += 1;
                    }
                }
                if q < e {
                    self.lpos = 0;
                    self.st = St::OpenPrefix;
                }
                q
            }
            St::OpenPrefix => {
                let c = slice[p];
                self.att.push(c);
                let np = &self.parser.fmt.f.name_prefix;
                if c != np[self.lpos] {
                    self.fail_attempt(events);
                    return p + 1;
                }
                self.lpos += 1;
                if self.lpos == np.len() {
                    self.name.clear();
                    self.st = St::OpenName;
                }
                p + 1
            }
            St::OpenName => {
                let c = slice[p];
                self.att.push(c);
                self.name.push(c);
                if self.parser.fmt.name_open {
                    return self.open_name_byte(p, events);
                }
                let k = self.parser.fmt.ns_core.len();
                if self.name.len() >= k && self.name.ends_with(&self.parser.fmt.ns_core) {
                    let nm = self.name[..self.name.len() - k].to_vec();
                    self.tool = self.parser.by_name.get(&nm).map_or(-1, |&idx| idx as i32);
                    if self.tool < 0 && (nm.is_empty() || nm.contains(&b'<')) {
                        self.fail_attempt(events);
                        return p + 1;
                    }
                    self.trail = 0;
                    self.lpos = 0;
                    self.lhold.clear();
                    self.tag_end = self.att.len();
                    if self.loose && self.parser.fmt.object {
                        if self.tool < 0 {
                            self.fail_attempt(events);
                            return p + 1;
                        }
                        self.begin_call(false, events);
                    } else if self.loose {
                        self.st = St::OpenPeek;
                    } else if self.parser.fmt.ns_trail.is_empty() {
                        self.begin_call(true, events);
                    } else {
                        self.st = St::OpenTail;
                    }
                    return p + 1;
                }
                if self.name.len() > K_MAX_LOOSE_NAME
                    || (c == b'<' && !self.declared_prefix(&self.name))
                    || (self.loose && self.parser.fmt.object && !self.declared_prefix(&self.name))
                {
                    self.fail_attempt(events);
                    return p + 1;
                }
                p + 1
            }
            St::OpenTail => {
                let ns_trail = &self.parser.fmt.ns_trail;
                if self.trail < ns_trail.len() && slice[p] == ns_trail[self.trail] {
                    self.att.push(slice[p]);
                    self.trail += 1;
                    if self.trail == ns_trail.len() {
                        self.begin_call(true, events);
                    }
                    return p + 1;
                }
                let exact = self.trail == ns_trail.len();
                self.begin_call(exact, events);
                p
            }
            St::OpenPeek => {
                let mut q = p;
                if self.lpos == 0 {
                    while q < e && Self::loose_ws(slice[q]) && self.att.len() <= K_MAX_LOOSE_HOLD
                    {
                        self.att.push(slice[q]);
                        q += 1;
                    }
                    if self.att.len() > K_MAX_LOOSE_HOLD {
                        self.fail_attempt(events);
                        return q;
                    }
                    if q == e {
                        return q;
                    }
                }
                let c = slice[q];
                self.att.push(c);
                let ap = &self.parser.fmt.f.arg_prefix;
                let fc = &self.parser.fmt.end_core;
                let a_ok = self.extends(ap, c);
                let f_ok = self.extends(fc, c);
                if !a_ok && !f_ok {
                    self.fail_attempt(events);
                    return q + 1;
                }
                self.lhold.push(c);
                self.lpos += 1;
                if a_ok && self.lpos == ap.len() {
                    self.lhold.clear();
                    self.st = St::OpenPeekArg;
                } else if f_ok && self.lpos == fc.len() {
                    self.begin_call(false, events);
                    self.end_call(events);
                }
                q + 1
            }
            St::OpenPeekArg => {
                let c = slice[p];
                self.att.push(c);
                self.lhold.push(c);
                if self.lhold.len() > K_MAX_LOOSE_NAME {
                    self.fail_attempt(events);
                    return p + 1;
                }
                let fmt = &self.parser.fmt;
                let ne_len = if !fmt.name_end_core.is_empty() && self.lhold.ends_with(&fmt.name_end_core) {
                    Some(fmt.name_end_core.len())
                } else if !fmt.name_end_json_core.is_empty()
                    && self.lhold.ends_with(&fmt.name_end_json_core)
                {
                    Some(fmt.name_end_json_core.len())
                } else {
                    None
                };
                if let Some(nel) = ne_len {
                    let nm = &self.lhold[..self.lhold.len() - nel];
                    if nm.is_empty() || nm.contains(&b'<') {
                        self.fail_attempt(events);
                        return p + 1;
                    }
                    let replay = self.att[self.tag_end..].to_vec();
                    self.lhold.clear();
                    self.begin_call(false, events);
                    self.read_again(&replay);
                }
                p + 1
            }
            St::Body => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q < e {
                    self.lpos = 0;
                    self.lhold.clear();
                    self.st = St::BodyLit;
                }
                q
            }
            St::BodyLit => {
                let c = slice[p];
                let fmt = &self.parser.fmt;
                let ap = &fmt.f.arg_prefix;
                let fc = &fmt.end_core;
                let cc = &fmt.cc_core;
                let sc = &fmt.section_close_core;
                let a_ok = self.extends(ap, c);
                let f_ok = self.extends(fc, c);
                let c_ok = self.wrapped && self.extends(cc, c);
                let s_ok = !sc.is_empty() && self.extends(sc, c);
                if !a_ok && !f_ok && !c_ok && !s_ok {
                    self.lenient();
                    self.st = St::Junk;
                    self.ds = 0;
                    self.hold.clear();
                    self.lhold.push(c);
                    let again = std::mem::take(&mut self.lhold);
                    self.read_again(&again);
                    return p + 1;
                }
                self.lhold.push(c);
                self.lpos += 1;
                if a_ok && self.lpos == ap.len() {
                    self.start_arg();
                    return p + 1;
                }
                if f_ok && self.lpos == fc.len() {
                    self.finish_call_strictness();
                    self.end_core_done(events);
                    return p + 1;
                }
                if c_ok && self.lpos == cc.len() {
                    self.end_call_at_close(events);
                    return p + 1;
                }
                if s_ok && self.lpos == sc.len() {
                    self.abandon_call_at_section_close(events);
                    return p + 1;
                }
                p + 1
            }
            St::ArgName => {
                let fmt = Arc::clone(&self.parser.fmt);
                let d = if self.loose {
                    &fmt.arg_name_loose
                } else {
                    &fmt.arg_name
                };
                let mut ds = self.ds;
                let mut hold = std::mem::take(&mut self.hold);
                let loose = self.loose;
                let mut name_lt = self.name_lt;
                let mut name = std::mem::take(&mut self.name);
                let (adv, hit) = Self::scan_with(&mut ds, &mut hold, d, &slice[p..], |chunk| {
                    name.extend_from_slice(chunk);
                    if loose && chunk.contains(&b'<') {
                        name_lt = true;
                    }
                });
                self.ds = ds;
                self.hold = hold;
                self.name = name;
                self.name_lt = name_lt;
                self.json_tag = hit == 1;
                let np = p + adv;
                if self.name_lt {
                    self.end_loose_call_at_arg(hit >= 0, events);
                    return np;
                }
                if hit >= 0 {
                    let ne = self.name_end().to_vec();
                    self.name.extend_from_slice(&ne);
                    self.begin_value(events);
                }
                np
            }
            St::ValText => {
                let fmt = Arc::clone(&self.parser.fmt);
                let d = if self.loose {
                    &fmt.value_loose
                } else {
                    &fmt.value
                };
                let mut ds = self.ds;
                let mut hold = std::mem::take(&mut self.hold);
                let mut val = std::mem::take(&mut self.val);
                let mut scratch = std::mem::take(&mut self.scratch);
                let (adv, hit) = Self::scan_with(&mut ds, &mut hold, d, &slice[p..], |chunk| {
                    val.add(chunk, &mut scratch);
                });
                self.ds = ds;
                self.hold = hold;
                self.val = val;
                self.scratch = scratch;
                self.flush_scratch(events);
                let np = p + adv;
                if hit >= 0 {
                    let parser = Arc::clone(&self.parser);
                    let mut val = std::mem::take(&mut self.val);
                    let mut scratch = std::mem::take(&mut self.scratch);
                    val.finish(false, &mut scratch, &|b| parser.json_ok(b));
                    self.val = val;
                    if self.vmode == ValueMode::String {
                        scratch.push(b'"');
                    }
                    self.scratch = scratch;
                    self.flush_scratch(events);
                    self.st = St::Body;
                }
                np
            }
            St::ValJson => {
                let mut q = p;
                while q < e {
                    let c = slice[q];
                    match self.js.push(c) {
                        JsonRes::More => {
                            self.vheld.push(c);
                            q += 1;
                        }
                        JsonRes::Fail => {
                            self.vheld.push(c);
                            self.start_text_value(ValueMode::Raw, events);
                            let again = std::mem::take(&mut self.vheld);
                            self.read_again(&again);
                            return q + 1;
                        }
                        JsonRes::Done => {
                            self.vs_pos = 0;
                            self.st = St::ValJsonEnd;
                            return q;
                        }
                    }
                }
                q
            }
            St::ValJsonEnd => {
                let c = slice[p];
                self.vheld.push(c);
                let vs = self.value_suffix().to_vec();
                if self.vs_pos < vs.len() && c == vs[self.vs_pos] {
                    self.vs_pos += 1;
                    if self.vs_pos == vs.len() {
                        let vheld = std::mem::take(&mut self.vheld);
                        self.json_value_done(&vheld[..vheld.len() - vs.len()], events);
                        self.st = St::Body;
                    }
                    return p + 1;
                }
                self.start_text_value(ValueMode::String, events);
                let again = std::mem::take(&mut self.vheld);
                self.read_again(&again);
                p + 1
            }
            St::EndTail => {
                let et = &self.parser.fmt.end_trail;
                if self.trail < et.len() && slice[p] == et[self.trail] {
                    self.trail += 1;
                    if self.trail == et.len() {
                        self.end_call(events);
                    }
                    return p + 1;
                }
                self.lenient();
                self.end_call(events);
                p
            }
            St::Junk => {
                let fmt = Arc::clone(&self.parser.fmt);
                let mut ds = self.ds;
                let mut hold = std::mem::take(&mut self.hold);
                let mut sink_buf = Vec::new();
                let (adv, hit) =
                    Self::scan_with(&mut ds, &mut hold, &fmt.junk, &slice[p..], |chunk| {
                        sink_buf.extend_from_slice(chunk);
                    });
                self.ds = ds;
                self.hold = hold;
                if !sink_buf.is_empty() {
                    self.text_out(&sink_buf, events);
                }
                let np = p + adv;
                if hit == 0 {
                    self.start_arg();
                } else if hit == 1 {
                    self.end_core_done(events);
                } else if hit >= 0 && (hit as usize) == fmt.body_section_close_hit {
                    self.abandon_call_at_section_close(events);
                } else if hit == 2 && self.wrapped {
                    self.end_call_at_close(events);
                } else if hit == 2 {
                    self.text_out(&fmt.cc_core, events);
                }
                np
            }
            St::AfterEnd => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q < e {
                    self.lpos = 0;
                    self.lhold.clear();
                    self.st = if self.parser.fmt.f.call_close.is_empty() {
                        St::AfterCall
                    } else {
                        St::AfterEndLit
                    };
                }
                q
            }
            St::AfterEndLit => {
                let c = slice[p];
                let cc = &self.parser.fmt.f.call_close;
                if self.lpos < cc.len() && c == cc[self.lpos] {
                    self.lhold.push(c);
                    self.lpos += 1;
                    if self.lpos == cc.len() {
                        self.lhold.clear();
                        if self.loose {
                            self.after_loose_call();
                        } else {
                            self.st = St::AfterCall;
                        }
                    }
                    return p + 1;
                }
                self.lenient();
                if self.loose {
                    self.after_loose_call();
                } else {
                    self.st = St::AfterCall;
                }
                let again = std::mem::take(&mut self.lhold);
                self.read_again(&again);
                p
            }
            St::AfterCall => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q < e {
                    self.post_call = true;
                    self.ds = 0;
                    self.hold.clear();
                    self.st = St::Text;
                }
                q
            }
            St::ObjStart => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q == e {
                    return q;
                }
                if slice[q] == b'{' {
                    self.ofirst = true;
                    self.okey = true;
                    self.st = St::ObjKey;
                    return q + 1;
                }
                self.lenient();
                self.obj_done(events);
                q
            }
            St::ObjKey => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q == e {
                    return q;
                }
                let c = slice[q];
                self.okey = true;
                if c == b'}' || c == b']' {
                    self.obj_close_bracket(c, events);
                    return q + 1;
                }
                if c == b',' {
                    self.lenient();
                    return q + 1;
                }
                if c == b'"' {
                    self.obj_sep(events);
                    self.json_string_begin(events);
                    return q + 1;
                }
                if self.obj_lit_start(c) {
                    self.lhold.clear();
                    self.st = St::ObjLit;
                    return q;
                }
                self.obj_bare_begin(events);
                q
            }
            St::ObjKeyBare => {
                let fmt = Arc::clone(&self.parser.fmt);
                let mut ds = self.ds;
                let mut hold = std::mem::take(&mut self.hold);
                let mut name = std::mem::take(&mut self.name);
                let (adv, hit) =
                    Self::scan_with(&mut ds, &mut hold, &fmt.obj_key, &slice[p..], |chunk| {
                        name.extend_from_slice(chunk);
                    });
                self.ds = ds;
                self.hold = hold;
                self.name = name;
                let np = p + adv;
                if hit < 0 {
                    return np;
                }
                if hit <= 2 {
                    let k_empty = trim_trailing_ws(&self.name).is_empty();
                    if k_empty {
                        self.lenient();
                    }
                    self.obj_sep(events);
                    let mut out = json_quote(trim_trailing_ws(&self.name));
                    self.name.clear();
                    if hit == 0 {
                        out.push(b':');
                        self.obj_out(&out, events);
                        self.vpending = true;
                        self.okey = false;
                        self.st = St::ObjValue;
                        return np;
                    }
                    self.lenient();
                    out.extend_from_slice(b":null");
                    self.obj_out(&out, events);
                    self.obj_struct(if hit == 1 { b',' } else { b'}' }, events);
                    return np;
                }
                self.name.clear();
                self.lenient();
                self.ocomma = false;
                if hit == fmt.key_cc {
                    self.end_call_at_close(events);
                } else {
                    self.end_core_done(events);
                }
                np
            }
            St::ObjColon => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q == e {
                    return q;
                }
                self.vpending = true;
                self.okey = false;
                self.st = St::ObjValue;
                if slice[q] == b':' {
                    self.obj_out(b":", events);
                    return q + 1;
                }
                self.lenient();
                self.obj_out(b":", events);
                q
            }
            St::ObjValue => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q == e {
                    return q;
                }
                let c = slice[q];
                let in_array = *self.ostack.last().unwrap() == b'[';
                self.okey = false;
                if c == b'{' || c == b'[' {
                    self.obj_sep(events);
                    self.vpending = false;
                    self.obj_out(if c == b'{' { b"{" } else { b"[" }, events);
                    self.ostack.push(c);
                    self.ofirst = true;
                    self.okey = c == b'{';
                    self.st = if c == b'{' {
                        St::ObjKey
                    } else {
                        St::ObjValue
                    };
                    return q + 1;
                }
                if c == b']' && in_array && self.ofirst {
                    self.obj_close_bracket(c, events);
                    return q + 1;
                }
                if c == b'}' || c == b']' || c == b',' {
                    self.lenient();
                    if !in_array {
                        self.obj_out(b"null", events);
                        self.vpending = false;
                        self.st = St::ObjAfter;
                        return q;
                    }
                    if c == b',' {
                        return q + 1;
                    }
                    self.obj_close_bracket(c, events);
                    return q + 1;
                }
                if (c == b'"' || c == b'\'') && !self.parser.fmt.f.object_string_open.is_empty() {
                    self.obj_sep(events);
                    self.vpending = false;
                    self.lenient();
                    self.obj_out(b"\"", events);
                    self.qc = c;
                    self.qmode = 0;
                    self.str_begin();
                    self.st = St::ObjQStr;
                    return q + 1;
                }
                if c == b'"' {
                    self.obj_sep(events);
                    self.vpending = false;
                    self.json_string_begin(events);
                    return q + 1;
                }
                if self.obj_lit_start(c) {
                    self.lhold.clear();
                    self.st = St::ObjLit;
                    return q;
                }
                self.obj_bare_begin(events);
                q
            }
            St::ObjLit => {
                let c = slice[p];
                self.lhold.push(c);
                let mut part = false;
                let mut matched_kind = None;
                for (i, l) in self.parser.fmt.obj_lits.iter().enumerate() {
                    if self.lhold.len() > l.len() || !l.starts_with(&self.lhold) {
                        continue;
                    }
                    if self.lhold.len() < l.len() {
                        part = true;
                        continue;
                    }
                    matched_kind = Some(self.parser.fmt.obj_lit_kind[i]);
                    break;
                }
                if let Some(kind) = matched_kind {
                    self.lhold.clear();
                    self.obj_lit_done(kind, events);
                    return p + 1;
                }
                if part {
                    return p + 1;
                }
                let again = std::mem::take(&mut self.lhold);
                self.obj_bare_begin(events);
                self.read_again(&again);
                p + 1
            }
            St::ObjStr => {
                let fmt = Arc::clone(&self.parser.fmt);
                let mut ds = self.ds;
                let mut hold = std::mem::take(&mut self.hold);
                let mut sink_buf = Vec::new();
                let (adv, hit) =
                    Self::scan_with(&mut ds, &mut hold, &fmt.obj_str, &slice[p..], |chunk| {
                        sink_buf.extend_from_slice(chunk);
                    });
                self.ds = ds;
                self.hold = hold;
                if !sink_buf.is_empty() {
                    self.str_text(&sink_buf, events);
                }
                let np = p + adv;
                if hit < 0 {
                    return np;
                }
                if hit == 0 {
                    self.str_flush(events);
                    self.obj_string_done(events);
                } else {
                    self.cut_begin(events);
                }
                np
            }
            St::ObjQStr => {
                let fmt = Arc::clone(&self.parser.fmt);
                let d = if self.qc == b'"' {
                    &fmt.obj_qstr
                } else {
                    &fmt.obj_sqstr
                };
                let mut ds = self.ds;
                let mut hold = std::mem::take(&mut self.hold);
                let mut sink_buf = Vec::new();
                let (adv, hit) = Self::scan_with(&mut ds, &mut hold, d, &slice[p..], |chunk| {
                    sink_buf.extend_from_slice(chunk);
                });
                self.ds = ds;
                self.hold = hold;
                if !sink_buf.is_empty() {
                    self.str_text(&sink_buf, events);
                }
                let np = p + adv;
                if hit < 0 {
                    return np;
                }
                if hit == 0 {
                    self.qtail.clear();
                    self.st = St::ObjQLook;
                } else if hit == 1 {
                    if self.qmode == 0 {
                        self.qmode = 1;
                    }
                    let qc = self.qc;
                    if self.qmode == 1 {
                        self.str_text(&[qc], events);
                    } else {
                        self.str_text(&[b'\\', qc], events);
                    }
                } else if hit == 2 {
                    self.lenient();
                    self.str_flush(events);
                    self.obj_string_done(events);
                } else {
                    self.cut_begin(events);
                }
                np
            }
            St::ObjQLook => {
                self.qtail.push(slice[p]);
                let v = self.q_verdict();
                if v != 0 {
                    self.q_done(v == 1, events);
                }
                p + 1
            }
            St::ObjJStr => {
                let mut q = p;
                let mut run = q;
                while q < e {
                    let c = slice[q];
                    if self.vheld.len() == 1 {
                        if c != 0 && matches!(c, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't')
                        {
                            self.vheld.push(c);
                            let esc = std::mem::take(&mut self.vheld);
                            self.jstr_escape_done(&esc, events);
                            q += 1;
                            run = q;
                            continue;
                        }
                        if c == b'u' {
                            self.vheld.push(b'u');
                            q += 1;
                            run = q;
                            continue;
                        }
                        self.lenient();
                        self.vheld.clear();
                        self.jstr_char(b"\\", events);
                        run = q;
                        continue;
                    }
                    if !self.vheld.is_empty() {
                        if c.is_ascii_hexdigit() {
                            self.vheld.push(c);
                            if self.vheld.len() == 6 {
                                let esc = std::mem::take(&mut self.vheld);
                                self.jstr_escape_done(&esc, events);
                            }
                            q += 1;
                            run = q;
                            continue;
                        }
                        self.lenient();
                        let text = std::mem::take(&mut self.vheld);
                        self.jstr_char(&text, events);
                        run = q;
                        continue;
                    }
                    if c != b'"' && c != b'\\' {
                        q += 1;
                        continue;
                    }
                    self.jstr_char(&slice[run..q], events);
                    q += 1;
                    if c == b'"' {
                        self.obj_string_done(events);
                        return q;
                    }
                    self.vheld.clear();
                    self.vheld.push(b'\\');
                    run = q;
                }
                self.jstr_char(&slice[run..q], events);
                q
            }
            St::ObjBare => {
                let fmt = Arc::clone(&self.parser.fmt);
                let mut ds = self.ds;
                let mut hold = std::mem::take(&mut self.hold);
                let mut bare_txt = std::mem::take(&mut self.bare_txt);
                let mut val = std::mem::take(&mut self.val);
                let mut scratch = std::mem::take(&mut self.scratch);
                let (adv, hit) =
                    Self::scan_with(&mut ds, &mut hold, &fmt.obj_bare, &slice[p..], |chunk| {
                        if bare_txt.len() < K_BARE_KEEP {
                            let take = chunk.len().min(K_BARE_KEEP - bare_txt.len());
                            bare_txt.extend_from_slice(&chunk[..take]);
                        }
                        val.add(chunk, &mut scratch);
                    });
                self.ds = ds;
                self.hold = hold;
                self.bare_txt = bare_txt;
                self.val = val;
                self.scratch = scratch;
                self.obj_flush(events);
                let np = p + adv;
                if hit < 0 {
                    return np;
                }
                let parser = Arc::clone(&self.parser);
                let mut val = std::mem::take(&mut self.val);
                let mut scratch = std::mem::take(&mut self.scratch);
                val.finish(false, &mut scratch, &|b| parser.json_ok(b));
                self.val = val;
                self.scratch = scratch;
                self.obj_flush(events);
                self.bare_done();
                if hit <= 2 {
                    let ch = [b',', b'}', b']'][hit as usize];
                    self.obj_struct(ch, events);
                    return np;
                }
                self.lenient();
                if hit == fmt.bare_cc {
                    self.end_call_at_close(events);
                } else {
                    self.end_core_done(events);
                }
                np
            }
            St::ObjAfter => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q == e {
                    return q;
                }
                let c = slice[q];
                if c == b',' || c == b'}' || c == b']' {
                    self.obj_struct(c, events);
                    return q + 1;
                }
                self.lenient();
                self.ocomma = true;
                self.ofirst = false;
                self.okey = *self.ostack.last().unwrap() == b'{';
                self.st = if self.okey { St::ObjKey } else { St::ObjValue };
                q
            }
            St::ObjEnd => {
                let mut q = p;
                if self.lpos == 0 {
                    while q < e && is_ws(slice[q]) {
                        q += 1;
                    }
                    if q == e {
                        return q;
                    }
                }
                let c = slice[q];
                let ec = &self.parser.fmt.end_core;
                if c == ec[self.lpos] {
                    self.lhold.push(c);
                    self.lpos += 1;
                    if self.lpos == ec.len() {
                        self.lhold.clear();
                        self.lpos = 0;
                        self.end_core_done(events);
                    }
                    return q + 1;
                }
                self.lenient();
                let again = std::mem::take(&mut self.lhold);
                self.lpos = 0;
                self.end_call(events);
                self.read_again(&again);
                q
            }
            St::RfWs => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q < e {
                    if slice[q] == b'`' {
                        self.lpos = 0;
                        self.lhold.clear();
                        self.st = St::RfFence;
                    } else {
                        self.js.reset();
                        self.fenced = false;
                        self.st = St::RfJson;
                    }
                }
                q
            }
            St::RfFence => {
                let c = slice[p];
                if c == K_FENCE_OPEN[self.lpos] {
                    self.lhold.push(c);
                    self.lpos += 1;
                    if self.lpos == K_FENCE_OPEN.len() {
                        self.lhold.clear();
                        self.st = St::RfFenceWs;
                    }
                    return p + 1;
                }
                self.lenient();
                self.st = St::RfRaw;
                let again = std::mem::take(&mut self.lhold);
                self.read_again(&again);
                p
            }
            St::RfFenceWs => {
                let mut q = p;
                while q < e && is_ws(slice[q]) {
                    q += 1;
                }
                if q < e {
                    self.js.reset();
                    self.fenced = true;
                    self.st = St::RfJson;
                }
                q
            }
            St::RfJson => {
                let mut q = p;
                while q < e {
                    let r = self.js.push(slice[q]);
                    if r == JsonRes::More {
                        q += 1;
                        continue;
                    }
                    self.text_out(&slice[p..q], events);
                    if r == JsonRes::Fail || !self.fenced {
                        self.lenient();
                        self.st = St::RfRaw;
                        return q;
                    }
                    self.lpos = 0;
                    self.lhold.clear();
                    self.st = St::RfClose;
                    return q;
                }
                self.text_out(&slice[p..q], events);
                q
            }
            St::RfClose => {
                let c = slice[p];
                if c == K_FENCE_CLOSE[self.lpos] {
                    self.lhold.push(c);
                    self.lpos += 1;
                    if self.lpos == K_FENCE_CLOSE.len() {
                        self.lhold.clear();
                        self.st = St::RfEnd;
                    }
                    return p + 1;
                }
                self.lenient();
                self.st = St::RfRaw;
                let again = std::mem::take(&mut self.lhold);
                self.read_again(&again);
                p
            }
            St::RfEnd => {
                self.lenient();
                self.st = St::RfRaw;
                p
            }
            St::RfRaw => {
                self.text_out(&slice[p..], events);
                e
            }
        }
    }

    #[inline]
    fn here(&self, p: usize) -> usize {
        self.seg_at + p
    }

    fn after_lead(&mut self) -> St {
        let f = &self.parser.fmt;
        if f.f.has_reasoning() && self.parser.opt.extract_reasoning {
            if f.open_core.is_empty() {
                St::Think
            } else {
                self.lpos = 0;
                St::ThinkOpen
            }
        } else {
            self.after_no_block()
        }
    }

    fn after_no_block(&mut self) -> St {
        if self.parser.fmt.f.content_open.is_empty() {
            self.after_think()
        } else {
            self.lpos = 0;
            St::ContentOpen
        }
    }

    fn after_think(&self) -> St {
        if self.parser.opt.response_format {
            St::RfWs
        } else {
            St::Text
        }
    }

    fn start_arg(&mut self) {
        if let Some(t) = self.cur_tool() {
            if !t.has_props {
                self.lenient();
            }
        }
        self.name.clear();
        self.name_lt = false;
        self.ds = 0;
        self.hold.clear();
        self.st = St::ArgName;
    }

    fn finish_arg_name(&mut self, events: &mut Vec<ReplyEvent>) {
        let f = Arc::clone(&self.parser.fmt);
        if !f.f.arg_name_suffix.is_empty() {
            return;
        }
        let found = if let Some(t) = self.cur_tool() {
            let mut matched = None;
            for a in &t.arms {
                if self.name.len() < a.len() || !self.name.starts_with(a) {
                    continue;
                }
                let rest = &self.name[a.len()..];
                if rest.len() >= f.name_end.len() || !f.name_end.starts_with(rest) {
                    continue;
                }
                matched = Some(a.clone());
                break;
            }
            matched
        } else {
            None
        };
        if let Some(a) = found {
            let mut key = if self.argc > 0 {
                vec![b',']
            } else {
                Vec::new()
            };
            key.extend_from_slice(&json_quote(trim_arg_name(&a)));
            key.push(b':');
            self.args_out(&key, events);
            self.argc += 1;
        }
    }

    fn finish_call_strictness(&mut self) {
        let need_lenient = self
            .cur_tool()
            .map_or(false, |t| t.has_required && self.argc == 0);
        if need_lenient {
            self.lenient();
        }
    }

    // ------------------------------------------------------------ message frame

    fn frame_init(&mut self) {
        let f = &self.parser.fmt.f;
        self.fr_env = self.parser.calls && f.args_envelope();
        self.fr_on = !f.message_open.is_empty() || self.fr_env;
        if let Some(&b) = f.message_open.first() {
            self.fr_lead[b as usize] = true;
        }
        if self.fr_env {
            if let Some(&b) = f.name_suffix.first() {
                self.fr_lead[b as usize] = true;
            }
        }
    }

    fn fr_pass(&mut self, s: &[u8]) {
        self.fpass.extend_from_slice(s);
    }

    fn fr_flush(&mut self, events: &mut Vec<ReplyEvent>) {
        if self.fpass.is_empty() {
            return;
        }
        let s = std::mem::take(&mut self.fpass);
        self.feed_raw(&s, events);
        self.fr_out += s.len();
    }

    fn fr_drop(&mut self, n: usize, events: &mut Vec<ReplyEvent>) {
        self.fr_flush(events);
        if n == 0 {
            return;
        }
        self.fr_dropped += n;
        self.fr_drops.push((self.fr_out, self.fr_dropped));
    }

    fn fr_raw(&self, at: usize) -> usize {
        for &(off, drop) in self.fr_drops.iter().rev() {
            if off <= at {
                return at + drop;
            }
        }
        at
    }

    fn starts(lit: &[u8], s: &[u8]) -> bool {
        !lit.is_empty() && s.len() <= lit.len() && lit.starts_with(s)
    }

    fn fr_name_check(&mut self, quoted: &[u8]) {
        let nm = rust_json_unquote(quoted).unwrap_or_else(|| quoted.to_vec());
        if self.msg.calls.last().map_or(true, |c| c.name != nm) {
            self.lenient();
        }
    }

    fn fr_again(&mut self, s: &[u8], events: &mut Vec<ReplyEvent>) {
        for &x in s {
            self.fr_byte(x, events);
        }
    }

    fn frame_feed(&mut self, bytes: &[u8], events: &mut Vec<ReplyEvent>) {
        let mut i = 0usize;
        while i < bytes.len() {
            if self.fr == Fr::Scan && self.fh.is_empty() {
                let mut j = i;
                while j < bytes.len() && !self.fr_lead[bytes[j] as usize] {
                    j += 1;
                }
                self.fr_pass(&bytes[i..j]);
                i = j;
                if i == bytes.len() {
                    break;
                }
            }
            let b = bytes[i];
            i += 1;
            self.fr_byte(b, events);
        }
        self.fr_flush(events);
    }

    fn frame_finish(&mut self, events: &mut Vec<ReplyEvent>) {
        match self.fr {
            Fr::Scan | Fr::Head | Fr::EnvHead => {
                let fh = std::mem::take(&mut self.fh);
                self.fr_pass(&fh);
            }
            Fr::EnvTail => {
                let len = self.fh.len();
                self.fr_drop(len, events);
                self.lenient();
            }
            Fr::EnvValue => {}
        }
        self.fh.clear();
        self.fr = Fr::Scan;
        self.fr_flush(events);
    }

    fn env_head(&self) -> (Eh, Vec<u8>, usize) {
        let s = &self.fh;
        let mut i = 0usize;
        let skip_ws = |i: &mut usize| {
            while *i < s.len() && is_ws(s[*i]) {
                *i += 1;
            }
        };
        let read_str = |i: &mut usize| -> Option<Vec<u8>> {
            let mut esc = false;
            let mut j = *i + 1;
            while j < s.len() {
                if esc {
                    esc = false;
                } else if s[j] == b'\\' {
                    esc = true;
                } else if s[j] == b'"' {
                    let out = s[*i..j + 1].to_vec();
                    *i = j + 1;
                    return Some(out);
                }
                j += 1;
            }
            None
        };

        let mut qkey = Vec::with_capacity(self.parser.fmt.f.object_args_key.len() + 2);
        qkey.push(b'"');
        qkey.extend_from_slice(&self.parser.fmt.f.object_args_key);
        qkey.push(b'"');

        skip_ws(&mut i);
        if i == s.len() {
            return (Eh::Need, Vec::new(), 0);
        }
        if s[i] != b'{' {
            return (Eh::Plain, Vec::new(), 0);
        }
        i += 1;
        skip_ws(&mut i);
        if i == s.len() {
            return (Eh::Need, Vec::new(), 0);
        }
        if s[i] != b'"' {
            return (Eh::Plain, Vec::new(), 0);
        }
        let Some(k) = read_str(&mut i) else {
            return (Eh::Need, Vec::new(), 0);
        };
        let is_name = k == b"\"name\"";
        let is_key = k == qkey;
        if !is_name && !is_key {
            return (Eh::Plain, Vec::new(), 0);
        }
        skip_ws(&mut i);
        if i == s.len() {
            return (Eh::Need, Vec::new(), 0);
        }
        if s[i] != b':' {
            return (Eh::Plain, Vec::new(), 0);
        }
        i += 1;
        if is_key {
            return (Eh::KeyFirst, Vec::new(), 0);
        }
        skip_ws(&mut i);
        if i == s.len() {
            return (Eh::Need, Vec::new(), 0);
        }
        if s[i] != b'"' {
            return (Eh::Plain, Vec::new(), 0);
        }
        let Some(nm) = read_str(&mut i) else {
            return (Eh::Need, Vec::new(), 0);
        };
        skip_ws(&mut i);
        if i == s.len() {
            return (Eh::Need, nm, 0);
        }
        if s[i] == b'}' {
            return (Eh::NameOnly, nm, 0);
        }
        if s[i] != b',' {
            return (Eh::Plain, nm, 0);
        }
        i += 1;
        skip_ws(&mut i);
        if i == s.len() {
            return (Eh::Need, nm, 0);
        }
        if s[i] != b'"' {
            return (Eh::Plain, nm, 0);
        }
        let other_at = i;
        let Some(k2) = read_str(&mut i) else {
            return (Eh::Need, nm, other_at);
        };
        if k2 != qkey {
            return (Eh::NameThenOther, nm, other_at);
        }
        skip_ws(&mut i);
        if i == s.len() {
            return (Eh::Need, nm, other_at);
        }
        if s[i] == b':' {
            (Eh::Canonical, nm, other_at)
        } else {
            (Eh::NameThenOther, nm, other_at)
        }
    }

    fn env_start(&mut self, reversed: bool) {
        self.fh.clear();
        self.env_reversed = reversed;
        self.ev_depth = 0;
        self.ev_started = false;
        self.ev_str = false;
        self.ev_esc = false;
        self.et_str = false;
        self.et_esc = false;
        self.ev_end = 0;
        self.fr = Fr::EnvValue;
    }

    fn fr_byte(&mut self, ch: u8, events: &mut Vec<ReplyEvent>) {
        let fmt = Arc::clone(&self.parser.fmt);
        let h = &fmt.f.message_open;
        match self.fr {
            Fr::Scan => {
                self.fh.push(ch);
                if !h.is_empty() && self.fh == *h {
                    self.fr = Fr::Head;
                    return;
                }
                if self.fr_env && self.fh == fmt.f.name_suffix {
                    let fh = std::mem::take(&mut self.fh);
                    self.fr_pass(&fh);
                    self.fr_flush(events);
                    if self.st == St::ObjStart {
                        self.fr = Fr::EnvHead;
                    }
                    return;
                }
                if Self::starts(h, &self.fh) || (self.fr_env && Self::starts(&fmt.f.name_suffix, &self.fh)) {
                    return;
                }
                let first = self.fh[0];
                let again = self.fh[1..].to_vec();
                self.fr_pass(&[first]);
                self.fh.clear();
                self.fr_again(&again, events);
            }
            Fr::Head => {
                self.fh.push(ch);
                let rest = self.fh[h.len()..].to_vec();
                let ro = &fmt.open_core;
                let co = &fmt.f.content_open;
                if !ro.is_empty() && rest == *ro {
                    self.fr_drop(h.len(), events);
                    self.fr_pass(ro);
                    self.fh.clear();
                    self.fr = Fr::Scan;
                    return;
                }
                if !co.is_empty() && rest == *co {
                    let len = self.fh.len();
                    self.fr_drop(len, events);
                    self.answer_opened();
                    self.fh.clear();
                    self.fr = Fr::Scan;
                    return;
                }
                if Self::starts(ro, &rest) || Self::starts(co, &rest) {
                    return;
                }
                self.fr_pass(h);
                self.fh.clear();
                self.fr = Fr::Scan;
                self.fr_again(&rest, events);
            }
            Fr::EnvHead => {
                if self.fh.is_empty() && is_ws(ch) {
                    self.fr_pass(&[ch]);
                    return;
                }
                self.fh.push(ch);
                let (eh, nm, other) = self.env_head();
                match eh {
                    Eh::Need => {
                        if self.fh.len() > K_MAX_ENV_HEAD {
                            self.lenient();
                            let fh = std::mem::take(&mut self.fh);
                            self.fr_pass(&fh);
                            self.fr = Fr::Scan;
                        }
                        return;
                    }
                    Eh::Canonical => {
                        self.fr_name_check(&nm);
                        let len = self.fh.len();
                        self.fr_drop(len, events);
                        self.env_start(false);
                        return;
                    }
                    Eh::KeyFirst => {
                        self.lenient();
                        let len = self.fh.len();
                        self.fr_drop(len, events);
                        self.env_start(true);
                        return;
                    }
                    Eh::NameOnly => {
                        self.lenient();
                        self.fr_name_check(&nm);
                        let drop_n = self.fh.len() - 2;
                        self.fr_drop(drop_n, events);
                        self.fr_pass(b"{}");
                    }
                    Eh::NameThenOther => {
                        self.lenient();
                        self.fr_name_check(&nm);
                        let mut keep = vec![b'{'];
                        keep.extend_from_slice(&self.fh[other..]);
                        let drop_n = self.fh.len() - keep.len();
                        self.fr_drop(drop_n, events);
                        self.fr_pass(&keep);
                    }
                    Eh::Plain => {
                        self.lenient();
                        let fh = std::mem::take(&mut self.fh);
                        self.fr_pass(&fh);
                    }
                }
                self.fh.clear();
                self.fr = Fr::Scan;
            }
            Fr::EnvValue => {
                let ec = &fmt.end_core;
                if !self.ev_str && !ec.is_empty() {
                    self.ev_end = if ch == ec[self.ev_end] {
                        self.ev_end + 1
                    } else if ch == ec[0] {
                        1
                    } else {
                        0
                    };
                    if self.ev_end == ec.len() {
                        self.lenient();
                        self.fr_pass(&[ch]);
                        self.fr = Fr::Scan;
                        return;
                    }
                }
                if !self.ev_started {
                    if is_ws(ch) {
                        self.fr_pass(&[ch]);
                        return;
                    }
                    self.ev_started = true;
                }
                if self.ev_str {
                    if self.ev_esc {
                        self.ev_esc = false;
                    } else if ch == b'\\' {
                        self.ev_esc = true;
                    } else if ch == b'"' {
                        self.ev_str = false;
                    }
                    self.fr_pass(&[ch]);
                    return;
                }
                if (ch == b'}' || ch == b']' || ch == b',') && self.ev_depth == 0 {
                    self.fr = Fr::EnvTail;
                    self.fr_byte(ch, events);
                    return;
                }
                self.fr_pass(&[ch]);
                if ch == b'"' {
                    self.ev_str = true;
                } else if ch == b'{' || ch == b'[' {
                    self.ev_depth += 1;
                } else if ch == b'}' || ch == b']' {
                    self.ev_depth -= 1;
                    if self.ev_depth == 0 {
                        self.fr = Fr::EnvTail;
                    }
                }
            }
            Fr::EnvTail => {
                self.fh.push(ch);
                if self.et_str {
                    if self.et_esc {
                        self.et_esc = false;
                    } else if ch == b'\\' {
                        self.et_esc = true;
                    } else if ch == b'"' {
                        self.et_str = false;
                    }
                    return;
                }
                if ch == b'"' {
                    self.et_str = true;
                    return;
                }
                let ec = &fmt.end_core;
                if !ec.is_empty() && self.fh.ends_with(ec) {
                    self.lenient();
                    let drop_n = self.fh.len() - ec.len();
                    self.fr_drop(drop_n, events);
                    self.fr_pass(ec);
                    self.fh.clear();
                    self.fr = Fr::Scan;
                    return;
                }
                if ch == b'}' {
                    let mut k = 0usize;
                    while k < self.fh.len() && is_ws(self.fh[k]) {
                        k += 1;
                    }
                    if self.env_reversed || k + 1 != self.fh.len() {
                        self.lenient();
                    }
                    let len = self.fh.len();
                    self.fr_drop(len, events);
                    self.fh.clear();
                    self.fr = Fr::Scan;
                    return;
                }
                if self.fh.len() > K_MAX_ENV_HEAD {
                    self.lenient();
                    let len = self.fh.len();
                    self.fr_drop(len, events);
                    self.fh.clear();
                }
            }
        }
    }

    // ------------------------------------------------------------ driving

    fn run(&mut self, input: &[u8], at: usize, events: &mut Vec<ReplyEvent>) {
        let mut stack: Vec<(SegBuf<'_>, usize, usize)> = vec![(SegBuf::Slice(input), 0, at)];
        while let Some((buf, mut pos, s_at)) = stack.pop() {
            self.seg_at = s_at;
            let len = buf.as_bytes().len();
            while pos < len {
                pos = {
                    let slice = buf.as_bytes();
                    self.step(slice, pos, events)
                };
                if !self.refeed.is_empty() {
                    let now = self.here(pos);
                    if pos < len {
                        stack.push((buf, pos, s_at));
                    }
                    let again = std::mem::take(&mut self.refeed);
                    let n = again.len();
                    stack.push((SegBuf::Owned(again), 0, now.saturating_sub(n)));
                    break;
                }
            }
        }
    }

    fn feed_tail(&mut self, events: &mut Vec<ReplyEvent>) {
        if self.fed_tail {
            return;
        }
        self.fed_tail = true;
        let tail = self.parser.tail.clone();
        if !tail.is_empty() {
            self.run(&tail, 0, events);
        }
        self.fed = tail.len();
    }

    fn feed_raw(&mut self, bytes: &[u8], events: &mut Vec<ReplyEvent>) {
        self.run(bytes, self.fed, events);
        self.fed += bytes.len();
    }

    fn open_viable(&self) -> bool {
        match self.st {
            St::OpenWs | St::OpenPrefix => true,
            St::OpenName => {
                if !self.parser.fmt.name_open {
                    return self.declared_prefix(&self.name);
                }
                let (_, len) = self.name_stop();
                self.declared_prefix(&self.name[..len])
            }
            St::OpenTail => self.tool >= 0,
            _ => true,
        }
    }

    fn in_loose_attempt(&self) -> bool {
        self.loose
            && matches!(
                self.st,
                St::OpenWs | St::OpenPrefix | St::OpenName | St::OpenPeek | St::OpenPeekArg
            )
    }

    fn finish_all(&mut self, events: &mut Vec<ReplyEvent>) {
        let rerun = |this: &mut Self, events: &mut Vec<ReplyEvent>| {
            let again = std::mem::take(&mut this.refeed);
            let start = this.fed.saturating_sub(again.len());
            this.run(&again, start, events);
        };
        while self.st == St::ObjQLook {
            self.q_done(true, events);
            rerun(self, events);
        }
        if matches!(self.st, St::ObjStr | St::ObjQStr) {
            self.str_flush(events);
        }
        while !self.parser.fmt.f.content_open.is_empty()
            && !self.lhold.is_empty()
            && matches!(self.st, St::ContentOpen | St::ThinkOpen)
        {
            self.st = if self.st == St::ThinkOpen {
                self.after_no_block()
            } else {
                self.after_think()
            };
            let again = std::mem::take(&mut self.lhold);
            self.read_again(&again);
            rerun(self, events);
        }
        while self.in_loose_attempt() {
            self.fail_attempt(events);
            rerun(self, events);
        }
        match self.st {
            St::OpenWs | St::OpenPrefix | St::OpenName | St::OpenTail => {
                if !self.open_viable() {
                    self.lenient();
                }
            }
            St::BodyLit => {
                let fmt = &self.parser.fmt;
                if let Some(t) = self.cur_tool() {
                    let args_ok = t.has_props;
                    let end_ok = !t.has_required || self.argc > 0;
                    let a = args_ok && fmt.f.arg_prefix.starts_with(&self.lhold);
                    let f = end_ok && fmt.end_core.starts_with(&self.lhold);
                    if !a && !f {
                        self.lenient();
                    }
                }
            }
            St::ArgName => {
                self.finish_arg_name(events);
            }
            St::ValText => {
                let partial = self.hold.is_empty();
                let parser = Arc::clone(&self.parser);
                let mut val = std::mem::take(&mut self.val);
                let mut scratch = std::mem::take(&mut self.scratch);
                val.finish(partial, &mut scratch, &|b| parser.json_ok(b));
                self.val = val;
                self.scratch = scratch;
                self.flush_scratch(events);
            }
            St::ValJson => {
                self.begin_value_out(ValueMode::Raw, false);
                let vheld = std::mem::take(&mut self.vheld);
                let parser = Arc::clone(&self.parser);
                let mut val = std::mem::take(&mut self.val);
                let mut scratch = std::mem::take(&mut self.scratch);
                val.add(&vheld, &mut scratch);
                val.finish(true, &mut scratch, &|b| parser.json_ok(b));
                self.val = val;
                self.scratch = scratch;
                self.flush_scratch(events);
            }
            St::ValJsonEnd => {
                let vheld = std::mem::take(&mut self.vheld);
                let end = vheld.len() - self.vs_pos;
                self.json_value_done(&vheld[..end], events);
            }
            St::ObjBare => {
                let parser = Arc::clone(&self.parser);
                let mut val = std::mem::take(&mut self.val);
                let mut scratch = std::mem::take(&mut self.scratch);
                val.finish(true, &mut scratch, &|b| parser.json_ok(b));
                self.val = val;
                self.scratch = scratch;
                self.obj_flush(events);
            }
            _ => {}
        }
        if self.section_active {
            self.lenient();
            self.section_active = false;
        }
        self.hold.clear();
        self.ds = 0;
        if self.think_hold_on {
            self.flush_think_hold(true);
        }
        if !self.think_text {
            self.think_pend.clear();
        }
        self.content
            .finish(&self.parser.terminators, &mut self.msg.content);
        if self.parser.calls && self.msg.calls.is_empty() {
            let parser = Arc::clone(&self.parser);
            if parse_loose_dsml(&mut self.msg, &parser.tools, &|b| parser.json_ok(b)) {
                for i in 0..self.msg.calls.len() {
                    let name = self.msg.calls[i].name.clone();
                    let args = self.msg.calls[i].arguments.clone();
                    Self::emit_event(events, EventKind::CallBegin, i as u32, &name);
                    if !args.is_empty() {
                        Self::emit_event(events, EventKind::CallArgs, i as u32, &args);
                    }
                    Self::emit_event(events, EventKind::CallEnd, i as u32, &[]);
                }
                self.sent_a = self.msg.calls.last().unwrap().arguments.len();
            }
        }
        if self.cur >= 0 {
            self.publish(self.cur, true, events);
        }
        self.publish(0, true, events);
        self.publish(1, true, events);
        self.publish(2, true, events);
    }

    // ------------------------------------------------------------ Harmony (GPT-OSS)

    fn harmony_init(&mut self) {
        self.harmony_on = self.parser.fmt.f.harmony();
        if !self.harmony_on {
            return;
        }
        self.hst = HSt::Header;
        self.hch = HCh::Final;
        self.hds = 0;
        self.hhold.clear();
        self.hhdr.clear();
        let gp = &self.parser.opt.generation_prompt;
        let tail = match rfind_bytes(gp, b"<|start|>") {
            Some(pos) => &gp[pos..],
            None => gp.as_slice(),
        };
        if find_bytes(tail, b"<|message|>").is_some() {
            self.hst = HSt::Body;
            let a = rfind_bytes(tail, b"<|channel|>analysis");
            let f = rfind_bytes(tail, b"<|channel|>final");
            if let Some(ap) = a {
                if f.map_or(true, |fp| ap > fp) {
                    self.hch = HCh::Analysis;
                    return;
                }
            }
            self.hch = HCh::Final;
        }
    }

    fn harmony_header_prefix_ok(s: &[u8]) -> bool {
        let mut i = 0usize;
        while i < s.len() && is_ws(s[i]) {
            i += 1;
        }
        if i == s.len() {
            return true;
        }
        let rest = &s[i..];
        if rest[0] == b'<' {
            return true;
        }
        const TO: &[u8] = b"to=";
        let n = rest.len().min(TO.len());
        rest[..n] == TO[..n]
    }

    fn harmony_emit_body(&mut self, p: &[u8], events: &mut Vec<ReplyEvent>) {
        if p.is_empty() {
            return;
        }
        match self.hch {
            HCh::Analysis => {
                if self.parser.opt.extract_reasoning {
                    self.think_out(p, events);
                } else {
                    self.touch(1, events);
                    let terms = if self.parser.has_terms {
                        Some(&self.parser.terms)
                    } else {
                        None
                    };
                    self.content.add(p, terms, &mut self.msg.content);
                }
            }
            HCh::Commentary | HCh::Final => {
                self.touch(1, events);
                let terms = if self.parser.has_terms {
                    Some(&self.parser.terms)
                } else {
                    None
                };
                self.content.add(p, terms, &mut self.msg.content);
            }
            HCh::ToolCall => {
                if !self.msg.calls.is_empty() {
                    self.touch(2, events);
                    self.msg.calls.last_mut().unwrap().arguments.extend_from_slice(p);
                }
            }
            HCh::Drop => {}
        }
    }

    fn harmony_close_call(&mut self, on_eof: bool, events: &mut Vec<ReplyEvent>) {
        if self.hch != HCh::ToolCall
            || self.msg.calls.is_empty()
            || self.msg.calls.last().unwrap().closed
        {
            return;
        }
        let trimmed = {
            let args = &self.msg.calls.last().unwrap().arguments;
            let mut a = 0usize;
            let mut b = args.len();
            while a < b && is_ws(args[a]) {
                a += 1;
            }
            while b > a && is_ws(args[b - 1]) {
                b -= 1;
            }
            args[a..b].to_vec()
        };
        let valid_json = if trimmed.is_empty() {
            if !on_eof {
                self.msg.calls.last_mut().unwrap().arguments = b"{}".to_vec();
                true
            } else {
                false
            }
        } else {
            self.parser.json_ok(&trimmed)
        };
        if !on_eof || valid_json {
            if trimmed.is_empty() {
                self.msg.calls.last_mut().unwrap().arguments = b"{}".to_vec();
            }
            self.publish(2, true, events);
            let idx = self.msg.calls.len() - 1;
            self.msg.calls[idx].closed = true;
            Self::emit_event(events, EventKind::CallEnd, idx as u32, &[]);
        }
    }

    fn harmony_open_channel(&mut self, hdr: &[u8], start_pos: usize, events: &mut Vec<ReplyEvent>) {
        let mut recip: &[u8] = &[];
        let mut search = 0usize;
        while search < hdr.len() {
            let Some(rel) = find_bytes(&hdr[search..], b"to=") else {
                break;
            };
            let pos = search + rel;
            if pos == 0 || is_ws(hdr[pos - 1]) || hdr[pos - 1] == b'>' {
                let mut end = pos + 3;
                while end < hdr.len() && !is_ws(hdr[end]) && hdr[end] != b'<' {
                    end += 1;
                }
                let cand = &hdr[pos + 3..end];
                if !cand.is_empty() {
                    recip = cand;
                }
                search = end;
            } else {
                search = pos + 3;
            }
        }
        let mut chan: &[u8] = &[];
        if let Some(ch_pos) = rfind_bytes(hdr, b"<|channel|>") {
            let s = ch_pos + 11;
            let mut e = s;
            while e < hdr.len() && !is_ws(hdr[e]) && hdr[e] != b'<' {
                e += 1;
            }
            chan = &hdr[s..e];
        }

        const FN_PREFIX: &[u8] = b"functions.";
        if self.parser.calls && recip.len() > FN_PREFIX.len() && recip.starts_with(FN_PREFIX) {
            self.hch = HCh::ToolCall;
            let name = recip[FN_PREFIX.len()..].to_vec();
            let idx = self.msg.calls.len() as u32;
            if self.cur >= 0 {
                self.publish(self.cur, false, events);
            }
            self.msg.calls.push(ReplyCall {
                name: name.clone(),
                arguments: Vec::new(),
                closed: false,
                at: start_pos,
                content_at: self.msg.content.len(),
                content_held: self.content.pending().to_vec(),
            });
            self.sent_a = 0;
            self.cur = 2;
            Self::emit_event(events, EventKind::CallBegin, idx, &name);
            return;
        }
        if !recip.is_empty() && recip != b"assistant" {
            self.hch = HCh::Drop;
            return;
        }
        if chan == b"analysis" {
            self.hch = HCh::Analysis;
        } else if chan == b"commentary" {
            self.hch = HCh::Commentary;
        } else if chan == b"final" {
            self.hch = HCh::Final;
        } else {
            self.lenient();
            self.hch = HCh::Final;
        }
    }

    fn harmony_feed(&mut self, bytes: &[u8], events: &mut Vec<ReplyEvent>) {
        const K_MAX_HARMONY_HEADER: usize = 512;
        let fmt = Arc::clone(&self.parser.fmt);
        let mut p = 0usize;
        let e = bytes.len();
        while p < e {
            if self.hst == HSt::Header {
                if self.hhdr.is_empty() && self.hhold.is_empty() {
                    self.hcall_at = self.fed + p;
                }
                let ch = bytes[p];
                p += 1;
                self.hds = fmt.harmony_hdr.step(self.hds, ch);
                self.hhold.push(ch);
                let w = fmt.harmony_hdr.word(self.hds);
                if w >= 0 {
                    let plen = fmt.harmony_hdr.pattern(w as usize).len();
                    if self.hhold.len() > plen {
                        let cut = self.hhold.len() - plen;
                        self.hhdr.extend_from_slice(&self.hhold[..cut]);
                    }
                    self.hhold.clear();
                    self.hds = 0;
                    if w == 0 {
                        let hdr = std::mem::take(&mut self.hhdr);
                        self.harmony_open_channel(&hdr, self.hcall_at, events);
                        self.hst = HSt::Body;
                    } else {
                        self.hhdr.clear();
                    }
                    continue;
                }
                let keep = fmt.harmony_hdr.depth(self.hds);
                if self.hhold.len() > keep {
                    let cut = self.hhold.len() - keep;
                    self.hhdr.extend_from_slice(&self.hhold[..cut]);
                    self.hhold.drain(..cut);
                }
                let hlen = self.hhdr.len() + self.hhold.len();
                if (!self.hhdr.is_empty() && !Self::harmony_header_prefix_ok(&self.hhdr))
                    || hlen > K_MAX_HARMONY_HEADER
                {
                    self.lenient();
                    let mut fallback = std::mem::take(&mut self.hhdr);
                    fallback.extend_from_slice(&self.hhold);
                    self.hhold.clear();
                    self.hds = 0;
                    self.hch = HCh::Final;
                    self.hst = HSt::Body;
                    self.harmony_emit_body(&fallback, events);
                }
            } else {
                if self.hds == 0 {
                    let q = p + fmt.harmony_body.skip(&bytes[p..e]);
                    if q > p {
                        self.harmony_emit_body(&bytes[p..q], events);
                        p = q;
                        if p == e {
                            break;
                        }
                    }
                }
                let ch = bytes[p];
                p += 1;
                self.hds = fmt.harmony_body.step(self.hds, ch);
                self.hhold.push(ch);
                let w = fmt.harmony_body.word(self.hds);
                if w >= 0 {
                    let plen = fmt.harmony_body.pattern(w as usize).len();
                    if self.hhold.len() > plen {
                        let cut = self.hhold.len() - plen;
                        let part = self.hhold[..cut].to_vec();
                        self.harmony_emit_body(&part, events);
                    }
                    self.hhold.clear();
                    self.hds = 0;
                    self.harmony_close_call(false, events);
                    self.hhdr.clear();
                    self.hst = HSt::Header;
                    if w == 3 {
                        self.hhdr = b"<|start|>".to_vec();
                        self.hcall_at = self.fed + p - plen;
                    }
                    continue;
                }
                let keep = fmt.harmony_body.depth(self.hds);
                if self.hhold.len() > keep {
                    let cut = self.hhold.len() - keep;
                    let part = self.hhold[..cut].to_vec();
                    self.harmony_emit_body(&part, events);
                    self.hhold.drain(..cut);
                }
            }
        }
        self.fed += bytes.len();
    }

    fn harmony_finish(&mut self, events: &mut Vec<ReplyEvent>) {
        if self.hst == HSt::Body {
            if !self.hhold.is_empty() {
                let hhold = std::mem::take(&mut self.hhold);
                self.harmony_emit_body(&hhold, events);
            }
            self.harmony_close_call(true, events);
        } else if !self.hhdr.is_empty() || !self.hhold.is_empty() {
            let mut rem = std::mem::take(&mut self.hhdr);
            rem.extend_from_slice(&self.hhold);
            self.hhold.clear();
            let mut a = 0usize;
            let mut b = rem.len();
            while a < b && is_ws(rem[a]) {
                a += 1;
            }
            while b > a && is_ws(rem[b - 1]) {
                b -= 1;
            }
            let sv = &rem[a..b];
            if !sv.is_empty()
                && sv != b"<|start|>assistant"
                && sv != b"<|start|>"
                && find_bytes(sv, b"<|channel|>").is_none()
            {
                self.lenient();
                self.touch(1, events);
                let terms = if self.parser.has_terms {
                    Some(&self.parser.terms)
                } else {
                    None
                };
                self.content.add(&rem, terms, &mut self.msg.content);
            }
        }
        self.hds = 0;
        if !self.think_text {
            self.think_pend.clear();
        }
        self.content
            .finish(&self.parser.terminators, &mut self.msg.content);
        if self.cur >= 0 {
            self.publish(self.cur, true, events);
        }
        self.publish(0, true, events);
        self.publish(1, true, events);
        self.publish(2, true, events);
    }
}

fn push_merged_event(out: &mut Vec<ReplyEvent>, e: ReplyEvent) {
    if matches!(
        e.kind,
        EventKind::Reasoning | EventKind::Content | EventKind::CallArgs
    ) {
        if let Some(last) = out.last_mut() {
            if last.kind == e.kind && last.call == e.call {
                last.text.extend_from_slice(&e.text);
                return;
            }
        }
    }
    out.push(e);
}

static RECOVER_UNCLOSED_THINK_JSON: OnceLock<bool> = OnceLock::new();

#[inline]
fn recover_unclosed_think_json_enabled() -> bool {
    *RECOVER_UNCLOSED_THINK_JSON.get_or_init(|| match std::env::var("RADIANCE_RECOVER_UNCLOSED_THINK_JSON") {
        Ok(v) => {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true")
        }
        Err(_) => false,
    })
}

/// Returns true when trimmed bytes form a single complete JSON object (`{...}`).
pub fn is_balanced_json_object(bytes: &[u8]) -> bool {
    let trimmed = bytes.trim_ascii();
    if trimmed.len() < 2 || trimmed[0] != b'{' || trimmed[trimmed.len() - 1] != b'}' {
        return false;
    }
    let mut depth: i32 = 0;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in trimmed.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth < 0 || (depth == 0 && i + 1 != trimmed.len()) {
                    return false;
                }
            }
            _ => {}
        }
    }
    !in_str && depth == 0
}

/// Fallback splitter separating `<think>...</think>` or orphan `</think>` reasoning from content.
pub fn split_thinking_fallback(raw: &str, thinking_expected: bool) -> (&str, &str) {
    const CLOSE: &str = "</think>";
    const OPEN: &str = "<think>";
    if let Some(te) = raw.find(CLOSE) {
        let r = raw[..te].strip_prefix(OPEN).unwrap_or(&raw[..te]);
        return (r, &raw[te + CLOSE.len()..]);
    }
    if thinking_expected {
        if let Some(rest) = raw.strip_prefix(OPEN) {
            return (rest, "");
        }
    }
    ("", raw)
}

pub fn reply_parse(p: &Arc<ReplyParser>, text: &[u8]) -> (ReplyMessage, bool) {
    let mut s = p.open();
    s.feed(text, None);
    s.finish(None);
    let strict = s.strict();
    (s.msg, strict)
}

// ================================================================== C FFI

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RadRustStr {
    pub ptr: *const u8,
    pub len: usize,
}

impl Default for RadRustStr {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null(),
            len: 0,
        }
    }
}

impl RadRustStr {
    unsafe fn as_bytes(&self) -> &[u8] {
        if self.ptr.is_null() || self.len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.ptr, self.len)
        }
    }
}

#[repr(C)]
pub struct RadRustChatFormat {
    pub reasoning_open: RadRustStr,
    pub reasoning_close: RadRustStr,
    pub reasoning_breaks: *const RadRustStr,
    pub reasoning_breaks_n: usize,
    pub reasoning_in_prompt: u32,
    pub reasoning_anywhere: bool,
    pub content_open: RadRustStr,
    pub content_close: RadRustStr,
    pub message_open: RadRustStr,

    pub section_open: RadRustStr,
    pub section_close: RadRustStr,
    pub call_separator: RadRustStr,
    pub call_open: RadRustStr,
    pub call_close: RadRustStr,
    pub name_prefix: RadRustStr,
    pub name_suffix: RadRustStr,
    pub call_end: RadRustStr,

    pub args_form: u32,
    pub object_string_open: RadRustStr,
    pub object_string_close: RadRustStr,
    pub object_bare_keys: bool,
    pub object_args_key: RadRustStr,

    pub arg_prefix: RadRustStr,
    pub arg_name_suffix: RadRustStr,
    pub arg_value_prefix: RadRustStr,
    pub arg_json_value_prefix: RadRustStr,
    pub arg_value_suffix: RadRustStr,

    pub string_value: u32,
    pub other_value: u32,
    pub value_newlines: bool,
}

#[repr(C)]
pub struct RadRustChatParam {
    pub name: RadRustStr,
    pub typed: bool,
}

#[repr(C)]
pub struct RadRustChatTool {
    pub name: RadRustStr,
    pub params: *const RadRustChatParam,
    pub params_n: usize,
    pub arms: *const RadRustStr,
    pub arms_n: usize,
    pub has_props: bool,
    pub has_required: bool,
}

#[repr(C)]
pub struct RadRustReplyOptions {
    pub generation_prompt: RadRustStr,
    pub extract_reasoning: bool,
    pub want_calls: bool,
    pub parallel_tool_calls: bool,
    pub response_format: bool,
    pub terminators: *const RadRustStr,
    pub terminators_n: usize,
    pub tools: *const RadRustChatTool,
    pub tools_n: usize,
    pub json_accept: Option<JsonAcceptFn>,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct RadRustReasoningMarkers {
    pub open: RadRustStr,
    pub close: RadRustStr,
    pub frame: RadRustStr,
    pub starts_open: bool,
}

pub type RadRustBytesCb = extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize);
pub type RadRustReplyEventCb =
    extern "C" fn(ctx: *mut c_void, kind: u8, call: u32, ptr: *const u8, len: usize);

pub struct RadRustReplyFormat(pub Arc<ReplyFormat>);
pub struct RadRustReplyParser(pub Arc<ReplyParser>);
pub struct RadRustReplyStream(pub ReplyStream);

/// # Safety
/// `f` and all slices referenced by it must be valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_format_compile(
    f: *const RadRustChatFormat,
) -> *mut RadRustReplyFormat {
    if f.is_null() {
        return std::ptr::null_mut();
    }
    let rf = &*f;
    let breaks = if rf.reasoning_breaks.is_null() || rf.reasoning_breaks_n == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(rf.reasoning_breaks, rf.reasoning_breaks_n)
            .iter()
            .map(|s| s.as_bytes().to_vec())
            .collect()
    };
    let cf = ChatFormat {
        reasoning_open: rf.reasoning_open.as_bytes().to_vec(),
        reasoning_close: rf.reasoning_close.as_bytes().to_vec(),
        reasoning_breaks: breaks,
        reasoning_in_prompt: ChatThink::from_u32(rf.reasoning_in_prompt),
        reasoning_anywhere: rf.reasoning_anywhere,
        content_open: rf.content_open.as_bytes().to_vec(),
        content_close: rf.content_close.as_bytes().to_vec(),
        message_open: rf.message_open.as_bytes().to_vec(),
        section_open: rf.section_open.as_bytes().to_vec(),
        section_close: rf.section_close.as_bytes().to_vec(),
        call_separator: rf.call_separator.as_bytes().to_vec(),
        call_open: rf.call_open.as_bytes().to_vec(),
        call_close: rf.call_close.as_bytes().to_vec(),
        name_prefix: rf.name_prefix.as_bytes().to_vec(),
        name_suffix: rf.name_suffix.as_bytes().to_vec(),
        call_end: rf.call_end.as_bytes().to_vec(),
        args_form: ChatArgs::from_u32(rf.args_form),
        object_string_open: rf.object_string_open.as_bytes().to_vec(),
        object_string_close: rf.object_string_close.as_bytes().to_vec(),
        object_bare_keys: rf.object_bare_keys,
        object_args_key: rf.object_args_key.as_bytes().to_vec(),
        arg_prefix: rf.arg_prefix.as_bytes().to_vec(),
        arg_name_suffix: rf.arg_name_suffix.as_bytes().to_vec(),
        arg_value_prefix: rf.arg_value_prefix.as_bytes().to_vec(),
        arg_json_value_prefix: rf.arg_json_value_prefix.as_bytes().to_vec(),
        arg_value_suffix: rf.arg_value_suffix.as_bytes().to_vec(),
        string_value: ChatValue::from_u32(rf.string_value),
        other_value: ChatValue::from_u32(rf.other_value),
        value_newlines: rf.value_newlines,
    };
    Box::into_raw(Box::new(RadRustReplyFormat(ReplyFormat::compile(cf))))
}

/// # Safety
/// `f` must be null or returned by `rad_rust_reply_format_compile`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_format_free(f: *mut RadRustReplyFormat) {
    if !f.is_null() {
        drop(Box::from_raw(f));
    }
}

/// # Safety
/// `fmt`, `opt`, and `out` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_parser_create(
    fmt: *const RadRustReplyFormat,
    opt: *const RadRustReplyOptions,
    out: *mut *mut RadRustReplyParser,
    err_cb: Option<RadRustBytesCb>,
    err_ctx: *mut c_void,
) -> i32 {
    if out.is_null() {
        return RAD_E_INVAL;
    }
    *out = std::ptr::null_mut();
    if fmt.is_null() || opt.is_null() {
        if let Some(cb) = err_cb {
            let msg = b"no reply format";
            cb(err_ctx, msg.as_ptr(), msg.len());
        }
        return RAD_E_INVAL;
    }
    let o = &*opt;
    let terms = if o.terminators.is_null() || o.terminators_n == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(o.terminators, o.terminators_n)
            .iter()
            .map(|s| s.as_bytes().to_vec())
            .collect()
    };
    let ro = ReplyOptions {
        generation_prompt: o.generation_prompt.as_bytes().to_vec(),
        extract_reasoning: o.extract_reasoning,
        parallel_tool_calls: o.parallel_tool_calls,
        response_format: o.response_format,
        terminators: terms,
    };
    let mut tools = Vec::new();
    if !o.tools.is_null() && o.tools_n > 0 {
        for ct in std::slice::from_raw_parts(o.tools, o.tools_n) {
            let mut params = HashMap::new();
            if !ct.params.is_null() && ct.params_n > 0 {
                for cp in std::slice::from_raw_parts(ct.params, ct.params_n) {
                    params.insert(cp.name.as_bytes().to_vec(), Param { typed: cp.typed });
                }
            }
            let arms = if ct.arms.is_null() || ct.arms_n == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(ct.arms, ct.arms_n)
                    .iter()
                    .map(|s| s.as_bytes().to_vec())
                    .collect()
            };
            tools.push(Tool {
                name: ct.name.as_bytes().to_vec(),
                params,
                arms,
                has_props: ct.has_props,
                has_required: ct.has_required,
            });
        }
    }
    match ReplyParser::create(
        Arc::clone(&(*fmt).0),
        ro,
        tools,
        o.want_calls,
        o.json_accept,
    ) {
        Ok(p) => {
            *out = Box::into_raw(Box::new(RadRustReplyParser(p)));
            RAD_OK
        }
        Err((rc, why)) => {
            if let Some(cb) = err_cb {
                cb(err_ctx, why.as_ptr(), why.len());
            }
            rc
        }
    }
}

/// # Safety
/// `p` must be null or returned by `rad_rust_reply_parser_create`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_parser_free(p: *mut RadRustReplyParser) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

/// # Safety
/// `p` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_parser_hold_bound(p: *const RadRustReplyParser) -> usize {
    if p.is_null() {
        0
    } else {
        (*p).0.hold_bound()
    }
}

/// # Safety
/// `p` must be valid.
/// Returned slices borrow from `p`'s `ReplyParser` / `ReplyFormat` and remain valid while `p` is alive.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_parser_reasoning(
    p: *const RadRustReplyParser,
) -> RadRustReasoningMarkers {
    if p.is_null() {
        return RadRustReasoningMarkers::default();
    }
    let parser = &(*p).0;
    let f = &parser.fmt;
    if !f.f.has_reasoning() {
        return RadRustReasoningMarkers::default();
    }
    let starts_open = f.open_core.is_empty()
        || (!parser.tail.is_empty()
            && (f.open_core.len() > parser.tail.len()
                || find_bytes(&parser.tail[f.open_core.len()..], &f.close_core).is_none()));
    RadRustReasoningMarkers {
        open: RadRustStr {
            ptr: f.open_core.as_ptr(),
            len: f.open_core.len(),
        },
        close: RadRustStr {
            ptr: f.close_core.as_ptr(),
            len: f.close_core.len(),
        },
        frame: RadRustStr {
            ptr: f.f.message_open.as_ptr(),
            len: f.f.message_open.len(),
        },
        starts_open,
    }
}

/// # Safety
/// `p` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_open(
    p: *const RadRustReplyParser,
) -> *mut RadRustReplyStream {
    if p.is_null() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(RadRustReplyStream((*p).0.open())))
}

/// # Safety
/// `s` must be null or returned by `rad_rust_reply_stream_open`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_free(s: *mut RadRustReplyStream) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

/// # Safety
/// `s` must be valid; `bytes` must be valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_feed(
    s: *mut RadRustReplyStream,
    bytes: *const u8,
    len: usize,
    cb: Option<RadRustReplyEventCb>,
    ctx: *mut c_void,
) {
    if s.is_null() {
        return;
    }
    let slice = if bytes.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(bytes, len)
    };
    if let Some(f) = cb {
        let mut events = Vec::new();
        (*s).0.feed(slice, Some(&mut events));
        for e in events {
            f(ctx, e.kind as u8, e.call, e.text.as_ptr(), e.text.len());
        }
    } else {
        (*s).0.feed(slice, None);
    }
}

/// # Safety
/// `s` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_finish(
    s: *mut RadRustReplyStream,
    cb: Option<RadRustReplyEventCb>,
    ctx: *mut c_void,
) {
    if s.is_null() {
        return;
    }
    if let Some(f) = cb {
        let mut events = Vec::new();
        (*s).0.finish(Some(&mut events));
        for e in events {
            f(ctx, e.kind as u8, e.call, e.text.as_ptr(), e.text.len());
        }
    } else {
        (*s).0.finish(None);
    }
}

/// # Safety
/// `s` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_strict(s: *const RadRustReplyStream) -> bool {
    !s.is_null() && (*s).0.strict()
}

/// # Safety
/// `s` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_reread(s: *const RadRustReplyStream) -> usize {
    if s.is_null() {
        0
    } else {
        (*s).0.reread()
    }
}

/// # Safety
/// `s` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_held(
    s: *const RadRustReplyStream,
) -> RadRustReplyHeld {
    if s.is_null() {
        RadRustReplyHeld::default()
    } else {
        (*s).0.held()
    }
}

/// # Safety
/// `s` must be valid; `reply` valid for `reply_len` bytes when `reply_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_content_with_open_call(
    s: *const RadRustReplyStream,
    reply: *const u8,
    reply_len: usize,
    cb: Option<RadRustBytesCb>,
    ctx: *mut c_void,
) {
    if s.is_null() {
        return;
    }
    let r = if reply.is_null() || reply_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(reply, reply_len)
    };
    let out = (*s).0.content_with_open_call(r);
    if let Some(f) = cb {
        f(ctx, out.as_ptr(), out.len());
    }
}

/// # Safety
/// `s` must be valid. Returned slices point into `s`'s `ReplyMessage` until the next `feed`/`finish`/`free`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_message_content(
    s: *const RadRustReplyStream,
) -> RadRustStr {
    if s.is_null() {
        return RadRustStr {
            ptr: std::ptr::null(),
            len: 0,
        };
    }
    let b = &(*s).0.message().content;
    RadRustStr {
        ptr: b.as_ptr(),
        len: b.len(),
    }
}

/// # Safety
/// `s` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_message_reasoning(
    s: *const RadRustReplyStream,
) -> RadRustStr {
    if s.is_null() {
        return RadRustStr {
            ptr: std::ptr::null(),
            len: 0,
        };
    }
    let b = &(*s).0.message().reasoning;
    RadRustStr {
        ptr: b.as_ptr(),
        len: b.len(),
    }
}

/// # Safety
/// `s` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_call_count(s: *const RadRustReplyStream) -> usize {
    if s.is_null() {
        0
    } else {
        (*s).0.message().calls.len()
    }
}

/// # Safety
/// `s` must be valid and `idx < rad_rust_reply_stream_call_count(s)`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_reply_stream_call_at(
    s: *const RadRustReplyStream,
    idx: usize,
    out_name: *mut RadRustStr,
    out_args: *mut RadRustStr,
    out_closed: *mut bool,
    out_at: *mut usize,
    out_content_at: *mut usize,
    out_content_held: *mut RadRustStr,
) -> bool {
    if s.is_null() {
        return false;
    }
    let calls = &(*s).0.message().calls;
    if idx >= calls.len() {
        return false;
    }
    let c = &calls[idx];
    if !out_name.is_null() {
        *out_name = RadRustStr {
            ptr: c.name.as_ptr(),
            len: c.name.len(),
        };
    }
    if !out_args.is_null() {
        *out_args = RadRustStr {
            ptr: c.arguments.as_ptr(),
            len: c.arguments.len(),
        };
    }
    if !out_closed.is_null() {
        *out_closed = c.closed;
    }
    if !out_at.is_null() {
        *out_at = c.at;
    }
    if !out_content_at.is_null() {
        *out_content_at = c.content_at;
    }
    if !out_content_held.is_null() {
        *out_content_held = RadRustStr {
            ptr: c.content_held.as_ptr(),
            len: c.content_held.len(),
        };
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen_format() -> ChatFormat {
        ChatFormat {
            reasoning_open: b"<think>\n".to_vec(),
            reasoning_close: b"\n</think>\n\n".to_vec(),
            reasoning_breaks: vec![b"<tool_call>\n".to_vec()],
            reasoning_in_prompt: ChatThink::FromPrompt,
            call_open: b"<tool_call>\n".to_vec(),
            call_close: b"</tool_call>".to_vec(),
            name_prefix: b"<function=".to_vec(),
            name_suffix: b">\n".to_vec(),
            call_end: b"</function>\n".to_vec(),
            arg_prefix: b"<parameter=".to_vec(),
            arg_name_suffix: b">\n".to_vec(),
            arg_value_suffix: b"</parameter>\n".to_vec(),
            string_value: ChatValue::Cdata,
            other_value: ChatValue::Json,
            value_newlines: true,
            ..ChatFormat::default()
        }
    }

    fn gemma4_format() -> ChatFormat {
        ChatFormat {
            reasoning_open: b"<|thought>\n".to_vec(),
            reasoning_close: b"<thought|>".to_vec(),
            reasoning_in_prompt: ChatThink::Never,
            reasoning_anywhere: true,
            call_open: b"<|tool_call>".to_vec(),
            call_close: b"<tool_call|>".to_vec(),
            name_prefix: b"call:".to_vec(),
            args_form: ChatArgs::Object,
            object_string_open: b"<|\"|>".to_vec(),
            object_string_close: b"<|\"|>".to_vec(),
            object_bare_keys: true,
            ..ChatFormat::default()
        }
    }

    #[test]
    fn qwen_streaming_byte_by_byte_matches_oneshot() {
        let fmt = ReplyFormat::compile(qwen_format());
        let mut params = HashMap::new();
        params.insert(b"city".to_vec(), Param { typed: false });
        params.insert(b"days".to_vec(), Param { typed: true });
        let tools = vec![Tool {
            name: b"weather".to_vec(),
            params,
            arms: vec![b"days".to_vec(), b"city".to_vec()],
            has_props: true,
            has_required: true,
        }];
        let opt = ReplyOptions {
            generation_prompt: b"<think>\n".to_vec(),
            extract_reasoning: true,
            parallel_tool_calls: true,
            response_format: false,
            terminators: vec![b"<|im_end|>".to_vec()],
        };
        let parser = ReplyParser::create(fmt, opt, tools, true, None).unwrap();
        let reply = b"Need weather.</think>\nChecking.\n<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let (expected, strict_one) = reply_parse(&parser, reply);
        assert!(strict_one);
        assert_eq!(expected.reasoning, b"Need weather.");
        assert_eq!(expected.content, b"Checking.");
        assert_eq!(expected.calls.len(), 1);
        assert_eq!(expected.calls[0].name, b"weather");
        assert_eq!(expected.calls[0].arguments, br#"{"city":"Paris","days":3}"#);
        assert!(expected.calls[0].closed);

        let mut s = parser.open();
        let mut events = Vec::new();
        for &b in reply {
            s.feed(&[b], Some(&mut events));
        }
        s.finish(Some(&mut events));
        assert!(s.strict());
        assert_eq!(s.message(), &expected);
    }

    #[test]
    fn gemma4_object_dialect_and_harmony() {
        let fmt = ReplyFormat::compile(gemma4_format());
        let tools = vec![Tool {
            name: b"lookup".to_vec(),
            params: HashMap::new(),
            arms: Vec::new(),
            has_props: false,
            has_required: false,
        }];
        let parser = ReplyParser::create(
            fmt,
            ReplyOptions {
                extract_reasoning: true,
                parallel_tool_calls: true,
                ..ReplyOptions::default()
            },
            tools,
            true,
            None,
        )
        .unwrap();
        let reply = b"<|thought>\nplan<thought|>answer<|tool_call>call:lookup{q:<|\"|>hi<|\"|>,n:2}<tool_call|>";
        let (msg, strict) = reply_parse(&parser, reply);
        assert!(strict);
        assert_eq!(msg.reasoning, b"plan");
        assert_eq!(msg.content, b"answer");
        assert_eq!(msg.calls.len(), 1);
        assert_eq!(msg.calls[0].arguments, br#"{"q":"hi","n":2}"#);

        let hfmt = ReplyFormat::compile(ChatFormat {
            args_form: ChatArgs::Harmony,
            ..ChatFormat::default()
        });
        let hp = ReplyParser::create(
            hfmt,
            ReplyOptions {
                extract_reasoning: true,
                ..ReplyOptions::default()
            },
            Vec::new(),
            true,
            None,
        )
        .unwrap();
        let hreply = b"<|channel|>analysis<|message|>think<|end|><|start|>assistant to=functions.ping<|message|>{}<|call|>";
        let (hmsg, _) = reply_parse(&hp, hreply);
        assert_eq!(hmsg.reasoning, b"think");
        assert_eq!(hmsg.calls.len(), 1);
        assert_eq!(hmsg.calls[0].name, b"ping");
        assert_eq!(hmsg.calls[0].arguments, b"{}");
    }

    #[test]
    fn gemma4_without_tools_keeps_call_text_and_late_thought() {
        let mut f = gemma4_format();
        f.reasoning_open = b"<|channel>thought\n".to_vec();
        f.reasoning_close = b"<channel|>".to_vec();
        f.call_open = b"<|tool_call>".to_vec();
        f.call_close = b"<tool_call|>".to_vec();
        let fmt = ReplyFormat::compile(f);
        let parser = ReplyParser::create(
            fmt,
            ReplyOptions {
                extract_reasoning: true,
                parallel_tool_calls: true,
                ..ReplyOptions::default()
            },
            Vec::new(),
            false,
            None,
        )
        .unwrap();
        let reply = b"Use <|tool_call>call:bash{} to run it.<|channel>thought\nx\n<channel|>";
        let (msg, strict) = reply_parse(&parser, reply);
        assert!(strict);
        assert_eq!(msg.content, b"Use <|tool_call>call:bash{} to run it.");
        assert_eq!(msg.reasoning, b"x\n");
        assert!(msg.calls.is_empty());

        let mut s = parser.open();
        for &b in reply {
            s.feed(&[b], None);
        }
        s.finish(None);
        assert!(s.strict());
        assert_eq!(s.message(), &msg);
    }

    #[test]
    fn inkling2_content_header_without_message_open_is_stripped_and_strict() {
        let fmt = ReplyFormat::compile(ChatFormat {
            reasoning_open: b"<|content_thinking|>".to_vec(),
            reasoning_close: b"<|end_message|>".to_vec(),
            reasoning_in_prompt: ChatThink::FromPrompt,
            reasoning_anywhere: true,
            content_open: b"<|content_text|>".to_vec(),
            content_close: b"<|end_message|>".to_vec(),
            message_open: b"<|message_model|>".to_vec(),
            name_prefix: b"<|message_model|>".to_vec(),
            name_suffix: b"<|content_invoke_tool_json|>".to_vec(),
            call_end: b"<|end_message|>".to_vec(),
            args_form: ChatArgs::Object,
            object_args_key: b"args".to_vec(),
            ..ChatFormat::default()
        });
        let tools = vec![Tool {
            name: b"get_weather".to_vec(),
            params: HashMap::new(),
            arms: Vec::new(),
            has_props: true,
            has_required: true,
        }];
        let parser = ReplyParser::create(
            fmt,
            ReplyOptions {
                extract_reasoning: true,
                parallel_tool_calls: true,
                terminators: vec![b"<|content_model_end_sampling|>".to_vec()],
                ..ReplyOptions::default()
            },
            tools,
            true,
            None,
        )
        .unwrap();
        let reply = b"<|content_text|>Hi.<|end_message|>";
        let (msg, strict) = reply_parse(&parser, reply);
        assert!(strict);
        assert_eq!(msg.content, b"Hi.");
        assert!(msg.reasoning.is_empty());

        let mut s = parser.open();
        for &b in reply {
            s.feed(&[b], None);
        }
        s.finish(None);
        assert!(s.strict());
        assert_eq!(s.message(), &msg);
    }

    #[test]
    fn muse_content_channel_header_dropped_including_streaming() {
        let fmt = ReplyFormat::compile(ChatFormat {
            reasoning_open: b"to=self<|message|>".to_vec(),
            reasoning_close: b"<|eom|><|start|>assistant to=user<|message|>".to_vec(),
            reasoning_breaks: vec![b"<atem:function_calls>".to_vec()],
            reasoning_in_prompt: ChatThink::Never,
            content_open: b"to=user<|message|>".to_vec(),
            section_open: b"<atem:function_calls>".to_vec(),
            section_close: b"</atem:function_calls>".to_vec(),
            call_open: b"<atem:invoke ".to_vec(),
            name_prefix: b"name=\"".to_vec(),
            name_suffix: b"\">".to_vec(),
            call_end: b"</atem:invoke>".to_vec(),
            arg_prefix: b"<atem:parameter name=\"".to_vec(),
            arg_name_suffix: b"\">".to_vec(),
            arg_value_suffix: b"</atem:parameter>".to_vec(),
            string_value: ChatValue::Raw,
            other_value: ChatValue::Json,
            value_newlines: true,
            ..ChatFormat::default()
        });
        let cases: &[(&[u8], &[u8])] = &[
            (
                b" to=user<|message|>Here are five prime numbers: 2, 3, 5, 7, 11.<|eot|>",
                b"Here are five prime numbers: 2, 3, 5, 7, 11.",
            ),
            (b"to=user<|message|>Hi", b"Hi"),
            (b"\n to=user<|message|>\nHi there\n", b"\nHi there"),
            (b" to=user<|message|>", b""),
            (
                b" to=user<|message|>write to=user<|message|> next",
                b"write to=user<|message|> next",
            ),
        ];
        for extract in [true, false] {
            let parser = ReplyParser::create(
                Arc::clone(&fmt),
                ReplyOptions {
                    extract_reasoning: extract,
                    parallel_tool_calls: true,
                    terminators: vec![b"<|eot|>".to_vec()],
                    ..ReplyOptions::default()
                },
                Vec::new(),
                false,
                None,
            )
            .unwrap();
            for &(reply, expected) in cases {
                let (msg, _) = reply_parse(&parser, reply);
                assert_eq!(msg.content, expected);
                assert!(msg.reasoning.is_empty());

                let mut s = parser.open();
                for &b in reply {
                    s.feed(&[b], None);
                }
                s.finish(None);
                assert_eq!(s.message(), &msg);
            }
        }
    }

    #[test]
    fn split_thinking_fallback_and_ling3_tool_call_edge_cases() {
        assert_eq!(
            split_thinking_fallback("<think>plan</think>answer", true),
            ("plan", "answer")
        );
        assert_eq!(
            split_thinking_fallback("orphan thoughts</think>\n\nfinal", false),
            ("orphan thoughts", "\n\nfinal")
        );
        assert_eq!(
            split_thinking_fallback("<think>unclosed", true),
            ("unclosed", "")
        );
        assert_eq!(split_thinking_fallback("plain reply", false), ("", "plain reply"));

        // Ling-3.x / Bailing tool_call format: `<tool_call>NAME\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
        let fmt = ReplyFormat::compile(ChatFormat {
            reasoning_open: b"<think>".to_vec(),
            reasoning_close: b"</think>".to_vec(),
            reasoning_in_prompt: ChatThink::FromPrompt,
            name_prefix: b"<tool_call>".to_vec(),
            name_suffix: b"\n".to_vec(),
            call_end: b"</tool_call>".to_vec(),
            args_form: ChatArgs::Tagged,
            arg_prefix: b"<arg_key>".to_vec(),
            arg_name_suffix: b"</arg_key>".to_vec(),
            arg_value_prefix: b"<arg_value>".to_vec(),
            arg_value_suffix: b"</arg_value>".to_vec(),
            string_value: ChatValue::Raw,
            other_value: ChatValue::Json,
            ..ChatFormat::default()
        });
        let parser = ReplyParser::create(
            Arc::clone(&fmt),
            ReplyOptions {
                generation_prompt: b"<think>".to_vec(),
                extract_reasoning: true,
                parallel_tool_calls: true,
                ..ReplyOptions::default()
            },
            vec![Tool {
                name: b"get_weather".to_vec(),
                params: [
                    (b"city".to_vec(), Param { typed: false }),
                    (b"days".to_vec(), Param { typed: true }),
                ]
                .into_iter()
                .collect(),
                arms: vec![b"city".to_vec(), b"days".to_vec()],
                has_props: true,
                ..Tool::default()
            }],
            true,
            None,
        )
        .unwrap();
        let reply = b"need weather</think><tool_call>get_weather\n<arg_key>city</arg_key><arg_value>Zurich</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
        let (msg, strict) = reply_parse(&parser, reply);
        assert!(strict);
        assert_eq!(msg.reasoning, b"need weather");
        assert_eq!(msg.calls.len(), 1);
        assert_eq!(msg.calls[0].name, b"get_weather");
        assert_eq!(msg.calls[0].arguments, br#"{"city":"Zurich","days":3}"#);
    }

    #[test]
    fn recover_unclosed_think_json_promotes_only_balanced_objects() {
        assert!(is_balanced_json_object(br#" {"analysis": "a \"}\"", "commands": []} "#));
        assert!(!is_balanced_json_object(br#"thinking first {"a": 1}"#));
        assert!(!is_balanced_json_object(br#"{"a": 1} {"b": 2}"#));
        assert!(!is_balanced_json_object(br#"{"a": 1"#));

        let fmt = ReplyFormat::compile(ChatFormat {
            reasoning_open: b"<think>".to_vec(),
            reasoning_close: b"</think>".to_vec(),
            reasoning_in_prompt: ChatThink::FromPrompt,
            ..ChatFormat::default()
        });
        let parser = ReplyParser::create(
            fmt,
            ReplyOptions {
                generation_prompt: b"<think>".to_vec(),
                extract_reasoning: true,
                ..ReplyOptions::default()
            },
            Vec::new(),
            false,
            None,
        )
        .unwrap();

        let mut st = parser.open();
        st.feed(br#"{"analysis":"ok","commands":[],"task_complete":false}"#, None);
        st.finish(None);
        st.promote_unclosed_think_json();
        assert!(!st.msg.content.is_empty());
        assert!(st.msg.reasoning.is_empty());

        let mut prose = parser.open();
        prose.feed(b"pure chain of thought without json", None);
        prose.finish(None);
        prose.promote_unclosed_think_json();
        assert!(prose.msg.content.is_empty());
        assert_eq!(prose.msg.reasoning, b"pure chain of thought without json");
    }
}

