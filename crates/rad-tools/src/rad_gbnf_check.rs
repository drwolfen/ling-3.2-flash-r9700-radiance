//! `rad-gbnf-check` formatting, distributions, mismatch reporting, test corpora,
//! and bitmask helpers (`tools/rad_gbnf_check.cpp`).

use std::ffi::{c_char, c_void};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::abi::{bytes_to_str, cstr_to_str, emit_bytes, BytesCb};

pub const RAD_GBNF_USAGE: &str = "\
usage: rad-gbnf-check --tokenizer PATH/tokenizer.json --template PATH/chat_template.jinja
                      [--tokenizer-config PATH] [--schema FILE.json]... [--gbnf FILE]...
                      [--walks N] [--walk-steps N] [--passes N] [--seed N]
                      [--oracle cold|all|off]
";

pub const K_TOOLS_JSON: &str = r#"[
 {"type":"function","function":{"name":"bash","description":"Run a shell command.",
  "parameters":{"type":"object","properties":{
   "command":{"type":"string","description":"The command"},
   "timeout":{"type":"integer","description":"Timeout in ms"},
   "description":{"type":"string","description":"What it does"}},"required":["command"]}}},
 {"type":"function","function":{"name":"read_file","description":"Read a file.",
  "parameters":{"type":"object","properties":{
   "path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"}},
   "required":["path"]}}},
 {"type":"function","function":{"name":"write_file","description":"Write a file.",
  "parameters":{"type":"object","properties":{
   "path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
 {"type":"function","function":{"name":"edit_file","description":"Replace a string in a file.",
  "parameters":{"type":"object","properties":{
   "path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"},
   "replace_all":{"type":"boolean"}},"required":["path","old_string","new_string"]}}},
 {"type":"function","function":{"name":"glob","description":"Find files.",
  "parameters":{"type":"object","properties":{
   "pattern":{"type":"string"},"path":{"type":"string"}},"required":["pattern"]}}},
 {"type":"function","function":{"name":"grep","description":"Search file contents.",
  "parameters":{"type":"object","properties":{
   "pattern":{"type":"string"},"path":{"type":"string"},"include":{"type":"string"},
   "case_sensitive":{"type":"boolean"}},"required":["pattern"]}}},
 {"type":"function","function":{"name":"todo_write","description":"Update the todo list.",
  "parameters":{"type":"object","properties":{
   "todos":{"type":"array","items":{"type":"object","properties":{
     "content":{"type":"string"},
     "status":{"type":"string","enum":["pending","in_progress","completed"]},
     "id":{"type":"string"}},"required":["content","status","id"]}}},"required":["todos"]}}}
]"#;

#[derive(Debug, Clone, Default)]
pub struct Dist {
    pub v: Vec<f64>,
}

impl Dist {
    pub fn q(&mut self, p: f64) -> f64 {
        if self.v.is_empty() {
            return 0.0;
        }
        self.v.sort_by(|a, b| a.total_cmp(b));
        let idx = ((p * (self.v.len() as f64)) as usize).min(self.v.len() - 1);
        self.v[idx]
    }
    pub fn max(&self) -> f64 {
        self.v.iter().copied().fold(f64::NEG_INFINITY, f64::max).max(0.0).min(if self.v.is_empty() { 0.0 } else { f64::INFINITY })
    }
    pub fn mean(&self) -> f64 {
        if self.v.is_empty() {
            return 0.0;
        }
        self.v.iter().sum::<f64>() / (self.v.len() as f64)
    }
    pub fn line(&mut self) -> String {
        let n = self.v.len();
        let p50 = self.q(0.50);
        let p99 = self.q(0.99);
        let mx = if self.v.is_empty() {
            0.0
        } else {
            self.v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        };
        format!("n={n} p50 {p50:.3} p99 {p99:.3} max {mx:.3} ms")
    }
}

pub fn escape_piece(s: &[u8]) -> String {
    let mut o = String::with_capacity(s.len());
    for &c in s {
        if c == b'\n' {
            o.push_str("\\n");
        } else if c == b'\t' {
            o.push_str("\\t");
        } else if c < 0x20 || c == 0x7f || c == b'\'' {
            o.push_str(&format!("\\x{c:02x}"));
        } else {
            o.push(c as char);
        }
    }
    o
}

pub fn go_file() -> String {
    let mut s = String::from("package cache\n\nimport (\n\t\"container/list\"\n\t\"sync\"\n)\n\n");
    for i in 0..12 {
        s.push_str(&format!(
            "// Shard{i} holds a fixed-capacity LRU keyed by string.\n\
             type Shard{i} struct {{\n\tmu    sync.Mutex\n\tcap   int\n\
             \tll    *list.List\n\titems map[string]*list.Element\n}}\n\n\
             func (s *Shard{i}) Get(key string) (any, bool) {{\n\
             \ts.mu.Lock()\n\tdefer s.mu.Unlock()\n\tif e, ok := s.items[key]; ok {{\n\
             \t\ts.ll.MoveToFront(e)\n\t\treturn e.Value.(*entry).val, true\n\t}}\n\
             \treturn nil, false\n}}\n\n\
             func (s *Shard{i}) Put(key string, val any) {{\n\
             \ts.mu.Lock()\n\tdefer s.mu.Unlock()\n\tif e, ok := s.items[key]; ok {{\n\
             \t\te.Value.(*entry).val = val\n\t\ts.ll.MoveToFront(e)\n\t\treturn\n\t}}\n\
             \tif s.ll.Len() >= s.cap {{\n\t\tlast := s.ll.Back()\n\t\ts.ll.Remove(last)\n\
             \t\tdelete(s.items, last.Value.(*entry).key)\n\t}}\n\
             \ts.items[key] = s.ll.PushFront(&entry{{key: key, val: val}})\n}}\n\n"
        ));
    }
    s
}

pub fn tool_call_texts() -> Vec<String> {
    vec![
        "<tool_call>\n<function=bash>\n<parameter=command>\n\
         cd /repo && go test ./... 2>&1 | head -50\n</parameter>\n\
         <parameter=description>\nRun the test suite\n</parameter>\n</function>\n</tool_call>"
            .to_owned(),
        "<tool_call>\n<function=read_file>\n<parameter=path>\n/repo/cache/lru.go\n</parameter>\n\
         <parameter=limit>\n200\n</parameter>\n</function>\n</tool_call>"
            .to_owned(),
        format!(
            "<tool_call>\n<function=write_file>\n<parameter=path>\n/repo/cache/shards.go\n\
             </parameter>\n\
             <parameter=content>\n{}\n</parameter>\n</function>\n</tool_call>",
            go_file()
        ),
        "<tool_call>\n<function=edit_file>\n<parameter=path>\n/repo/cache/lru.go\n</parameter>\n\
         <parameter=old_string>\n\tif s.ll.Len() >= s.cap {\n\t\tlast := s.ll.Back()\n\
         \t\ts.ll.Remove(last)\n</parameter>\n<parameter=new_string>\n\
         \tfor s.ll.Len() >= s.cap && s.cap > 0 {\n\t\tlast := s.ll.Back()\n\
         \t\ts.ll.Remove(last)\n\t\tevictions.Add(1)\n</parameter>\n</function>\n</tool_call>"
            .to_owned(),
    ]
}

pub struct SchemaCase {
    pub name: &'static str,
    pub schema: &'static str,
    pub docs: &'static [&'static str],
}

pub fn schema_cases() -> Vec<SchemaCase> {
    vec![
        SchemaCase {
            name: "tool-arguments",
            schema: r#"{"type":"object","properties":{"command":{"type":"string"},
              "timeout":{"type":"integer"},
              "env":{"type":"object","additionalProperties":{"type":"string"}},
              "background":{"type":"boolean"}},"required":["command"]}"#,
            docs: &[concat!(
                r#"{"command": "grep -rn \"TODO\" src/ | sort | uniq -c | sort -rn | head -20", "#,
                r#""timeout": 120000, "env": {"LANG": "C.UTF-8", "PAGER": "cat"}, "#,
                r#""background": false}"#
            )],
        },
        SchemaCase {
            name: "answer-with-sources",
            schema: r#"{"type":"object","properties":{"answer":{"type":"string"},
              "confidence":{"type":"number","minimum":0,"maximum":1},
              "sources":{"type":"array","items":{"type":"object","properties":{
                  "title":{"type":"string"},"url":{"type":"string"},"year":{"type":"integer"}},
                  "required":["title","url"]}},
              "language":{"type":"string","enum":["en","de","ja","zh"]}},
              "required":["answer","confidence","sources"]}"#,
            docs: &[
                "{\"answer\": \"Die Hauptstadt ist Berlin \u{2014} seit 1990 wieder, davor Bonn. \
                 \u{6771}\u{4eac}\u{306f}\u{65e5}\u{672c}\u{306e}\u{9996}\u{90fd}\u{3067}\u{3059}\u{3002} \
                 \\\"quoted\\\" \\u00e9\", \"confidence\": 0.93, \
                 \"sources\": [{\"title\": \"Einigungsvertrag\", \"url\": \"https://example.org/ev\", \
                 \"year\": 1990}, {\"title\": \"Hauptstadtbeschluss\", \
                 \"url\": \"https://example.org/hb\"}], \"language\": \"de\"}"
            ],
        },
        SchemaCase {
            name: "records",
            schema: r#"{"type":"array","items":{"type":"object","properties":{
              "id":{"type":"integer"},"name":{"type":"string","minLength":1,"maxLength":40},
              "tags":{"type":"array","items":{"type":"string"},"maxItems":5},
              "score":{"type":["number","null"]},
              "kind":{"oneOf":[{"const":"user"},{"const":"group"}]}},
              "required":["id","name","kind"]},"minItems":1}"#,
            docs: &[concat!(
                r#"[{"id": 1, "name": "alice", "kind": "user", "tags": ["admin", "ops"], "#,
                r#""score": 12.5}, {"id": 2, "name": "wheel", "kind": "group", "tags": [], "#,
                r#""score": null}]"#
            )],
        },
        SchemaCase {
            name: "nested-free-form",
            schema: r#"{"type":"object","properties":{"plan":{"type":"array","items":{
              "type":"object","properties":{"step":{"type":"string"},"detail":{}},
              "required":["step"]}}},"required":["plan"]}"#,
            docs: &[concat!(
                r#"{"plan": [{"step": "read", "detail": {"files": ["a.go", "b.go"], "depth": 2}}, "#,
                r#"{"step": "edit", "detail": {"lines": [1, 2.5e3, true, null, {"k": "v"}]}}, "#,
                r#"{"step": "test"}]}"#
            )],
        },
    ]
}

pub struct GbnfCase {
    pub name: &'static str,
    pub text: &'static str,
    pub docs: &'static [&'static str],
}

pub fn gbnf_cases() -> Vec<GbnfCase> {
    vec![
        GbnfCase {
            name: "arithmetic",
            text: "root ::= expr\nexpr ::= term ([-+*/] term)*\n\
                   term ::= num | \"(\" ws expr ws \")\"\nnum ::= [0-9]+ (\".\" [0-9]+)?\n\
                   ws ::= [ \\t\\n]*\n",
            docs: &["(12.5+3)*4-(7/(2+1.25))"],
        },
        GbnfCase {
            name: "csv",
            text: "root ::= header row+\nheader ::= field (\",\" field)* \"\\n\"\n\
                   row ::= field (\",\" field)* \"\\n\"\n\
                   field ::= [^,\\n\"]* | \"\\\"\" ([^\"] | \"\\\"\\\"\")* \"\\\"\"\n",
            docs: &["name,city,note\nAda,London,\"likes \"\"engines\"\"\"\nLinus,Helsinki,\n"],
        },
        GbnfCase {
            name: "list-of-words",
            text: "root ::= (\"- \" [^\\n]+ \"\\n\"){1,8}\n",
            docs: &["- buy milk\n- r\u{00e9}sum\u{00e9} \u{2713}\n- \u{5199}\u{4f5c}\u{6587}\u{4ef6}\n"],
        },
    ]
}

pub fn fresh_grammar(text: &str) -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    let id = N.fetch_add(1, Ordering::Relaxed) + 1;
    format!("{text}\n# rad-gbnf-check run {id}\n")
}

pub fn rss_mib() -> f64 {
    let Ok(txt) = fs::read_to_string("/proc/self/statm") else {
        return 0.0;
    };
    let resident: f64 = txt
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0) as f64;
    // SAFETY: Standard POSIX sysconf query.
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as f64;
    resident * ps / (1024.0 * 1024.0)
}

#[inline]
pub fn xorshift64(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

pub fn format_mismatch<F: FnMut(i32) -> Vec<u8>>(
    n_tokens: i32,
    m: &[u32],
    st: i32,
    ref_m: &[u32],
    rs: i32,
    n_stacks: usize,
    partial_val: u32,
    partial_remain: i32,
    where_s: &str,
    mut piece_fn: F,
) -> String {
    let mut only_e = 0i64;
    let mut only_o = 0i64;
    let mut ex = String::new();
    for t in 0..n_tokens {
        let w = (t >> 5) as usize;
        let bit = (t & 31) as u32;
        let a = ((m[w] >> bit) & 1) != 0;
        let b = ((ref_m[w] >> bit) & 1) != 0;
        if a == b {
            continue;
        }
        if a {
            only_e += 1;
        } else {
            only_o += 1;
        }
        if only_e + only_o <= 6 {
            let esc = escape_piece(&piece_fn(t));
            ex.push(' ');
            ex.push(if a { '+' } else { '-' });
            ex.push_str(&format!("{t}'{esc}'"));
        }
    }
    format!(
        "  MISMATCH in {where_s}: status {st}, oracle {rs}; {n_stacks} stacks, partial {{{partial_val},{partial_remain}}}; \
         {only_e} tokens only the engine admits, {only_o} only the oracle:{ex}\n"
    )
}

pub type GbnfPieceCb = Option<extern "C" fn(*mut c_void, i32, BytesCb, *mut c_void)>;

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_usage() {
    eprint!("{RAD_GBNF_USAGE}");
}

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_tools_json(on_bytes: BytesCb, ctx: *mut c_void) {
    emit_bytes(on_bytes, ctx, K_TOOLS_JSON.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_rss_mib() -> f64 {
    rss_mib()
}

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_xorshift(s: *mut u64) -> u64 {
    if s.is_null() {
        return 0;
    }
    // SAFETY: Non-null mutable pointer provided by caller.
    unsafe { xorshift64(&mut *s) }
}

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_fresh(
    text: *const u8,
    text_len: usize,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let s = fresh_grammar(bytes_to_str(text, text_len));
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_dist_stats(
    v: *const f64,
    n: usize,
    out_mean: *mut f64,
    out_p50: *mut f64,
    out_p99: *mut f64,
    out_max: *mut f64,
    on_line: BytesCb,
    ctx: *mut c_void,
) {
    let slice = if v.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: `n` elements valid.
        unsafe { std::slice::from_raw_parts(v, n) }
    };
    let mut d = Dist { v: slice.to_vec() };
    let mean = d.mean();
    let p50 = d.q(0.50);
    let p99 = d.q(0.99);
    let mx = if d.v.is_empty() {
        0.0
    } else {
        d.v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    let line = d.line();
    unsafe {
        if !out_mean.is_null() {
            *out_mean = mean;
        }
        if !out_p50.is_null() {
            *out_p50 = p50;
        }
        if !out_p99.is_null() {
            *out_p99 = p99;
        }
        if !out_max.is_null() {
            *out_max = mx;
        }
    }
    emit_bytes(on_line, ctx, line.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_report_mismatch(
    n_tokens: i32,
    m: *const u32,
    n_words: usize,
    st: i32,
    ref_m: *const u32,
    rs: i32,
    n_stacks: usize,
    partial_val: u32,
    partial_remain: i32,
    where_s: *const c_char,
    piece_cb: GbnfPieceCb,
    piece_ctx: *mut c_void,
) {
    if m.is_null() || ref_m.is_null() || n_words == 0 {
        return;
    }
    // SAFETY: `n_words` elements readable.
    let ms = unsafe { std::slice::from_raw_parts(m, n_words) };
    // SAFETY: `n_words` elements readable.
    let refs = unsafe { std::slice::from_raw_parts(ref_m, n_words) };

    extern "C" fn collect_piece(ctx: *mut c_void, ptr: *const u8, len: usize) {
        if ctx.is_null() || ptr.is_null() || len == 0 {
            return;
        }
        // SAFETY: `ctx` is `&mut Vec<u8>`.
        let v = unsafe { &mut *(ctx as *mut Vec<u8>) };
        // SAFETY: `ptr..ptr+len` readable.
        let s = unsafe { std::slice::from_raw_parts(ptr, len) };
        v.extend_from_slice(s);
    }

    let msg = format_mismatch(
        n_tokens,
        ms,
        st,
        refs,
        rs,
        n_stacks,
        partial_val,
        partial_remain,
        cstr_to_str(where_s),
        |t| {
            let mut buf = Vec::new();
            if let Some(cb) = piece_cb {
                cb(
                    piece_ctx,
                    t,
                    Some(collect_piece),
                    (&mut buf as *mut Vec<u8>) as *mut c_void,
                );
            }
            buf
        },
    );
    print!("{msg}");
}

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_tool_call_texts(on_text: BytesCb, ctx: *mut c_void) {
    for t in tool_call_texts() {
        emit_bytes(on_text, ctx, t.as_bytes());
    }
}

pub type SchemaCaseCb = Option<
    extern "C" fn(
        *mut c_void,
        *const u8,
        usize,
        *const u8,
        usize,
        *const *const u8,
        *const usize,
        usize,
    ),
>;

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_schema_cases(cb: SchemaCaseCb, ctx: *mut c_void) {
    let Some(f) = cb else {
        return;
    };
    for sc in schema_cases() {
        let d_ptrs: Vec<*const u8> = sc.docs.iter().map(|d| d.as_ptr()).collect();
        let d_lens: Vec<usize> = sc.docs.iter().map(|d| d.len()).collect();
        f(
            ctx,
            sc.name.as_ptr(),
            sc.name.len(),
            sc.schema.as_ptr(),
            sc.schema.len(),
            d_ptrs.as_ptr(),
            d_lens.as_ptr(),
            sc.docs.len(),
        );
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_gbnf_builtin_cases(cb: SchemaCaseCb, ctx: *mut c_void) {
    let Some(f) = cb else {
        return;
    };
    for gc in gbnf_cases() {
        let d_ptrs: Vec<*const u8> = gc.docs.iter().map(|d| d.as_ptr()).collect();
        let d_lens: Vec<usize> = gc.docs.iter().map(|d| d.len()).collect();
        f(
            ctx,
            gc.name.as_ptr(),
            gc.name.len(),
            gc.text.as_ptr(),
            gc.text.len(),
            d_ptrs.as_ptr(),
            d_lens.as_ptr(),
            gc.docs.len(),
        );
    }
}
