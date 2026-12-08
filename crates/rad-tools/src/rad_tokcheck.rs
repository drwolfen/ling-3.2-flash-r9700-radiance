//! `rad-tokcheck` formatting, diff reporting, conversation chunking, and CLI parsing
//! (`tools/rad_tokcheck.cpp`).

use std::ffi::{c_char, c_int, c_void};

use crate::abi::{bytes_to_str, cstr_to_str, emit_bytes, BytesCb};

pub const RAD_TOKCHECK_USAGE: &str = "\
rad-tokcheck -- compare the tokeniser against its reference encoder and HuggingFace

usage: rad-tokcheck [options] <tokenizer.json> <corpus-file>...

  --hf-dir DIR    compare against HuggingFace ids in DIR/<corpus basename>.ids
                  (little-endian int32, encode(text, add_special_tokens=False))
  --no-ref        skip the reference encoder, which is slow
  --user          encode with parse_special off: a control token's spelling is text
  --turns N       turns in the multi-turn measurement (default 40, 0 skips it)
  --repeat N      timing repeats, best taken (default 3)
  --context N     ids shown either side of a difference (default 6)
  -h, --help
";

pub fn basename_of(p: &str) -> &str {
    match p.rfind('/') {
        Some(s) => &p[s + 1..],
        None => p,
    }
}

pub fn printable(s: &[u8]) -> String {
    let mut o = String::with_capacity(s.len());
    for &c in s {
        if c == b'\n' {
            o.push_str("\\n");
        } else if c == b'\r' {
            o.push_str("\\r");
        } else if c == b'\t' {
            o.push_str("\\t");
        } else if c < 0x20 || c == 0x7F {
            o.push_str(&format!("\\x{c:02x}"));
        } else {
            o.push(c as char);
        }
    }
    o
}

pub fn format_diff<F: FnMut(i32) -> Vec<u8>>(
    what: &str,
    a: &[i32],
    b: &[i32],
    text: &[u8],
    ctx: i32,
    mut piece_fn: F,
) -> Option<String> {
    let mut i = 0usize;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    if i == a.len() && i == b.len() {
        return None;
    }
    let mut byte = 0usize;
    for &id in &a[..i] {
        byte += piece_fn(id).len();
    }
    let mut out = format!(
        "    DIFFERENT from {what} at id {i} (of {} vs {}), about byte {byte}\n",
        a.len(),
        b.len()
    );
    let ctx_u = ctx.max(0) as usize;
    let lo = i.saturating_sub(ctx_u);
    let mut show = |name: &str, v: &[i32]| {
        out.push_str(&format!("      {name:<9}"));
        let hi = v.len().min(i + ctx_u);
        for (k, &id) in v.iter().enumerate().take(hi).skip(lo) {
            let prefix = if k == i { " >>" } else { " " };
            let p = printable(&piece_fn(id));
            out.push_str(&format!("{prefix}{id}'{p}'"));
        }
        out.push('\n');
    };
    show("tokenizer", a);
    show(what, b);
    let t0 = text.len().min(byte.saturating_sub(60));
    let tlen = 120.min(text.len() - t0);
    out.push_str(&format!(
        "      text      '{}'\n",
        printable(&text[t0..t0 + tlen])
    ));
    Some(out)
}

pub fn build_conversation(chatml: bool, text: &str, n: i32) -> Vec<String> {
    if n <= 0 {
        return Vec::new();
    }
    let bytes = text.as_bytes();
    let per = bytes.len() / (n as usize) + 1;
    let mut msgs = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() && (msgs.len() as i32) < n {
        let mut end = bytes.len().min(pos + per);
        if let Some(rel) = bytes[end..].iter().position(|&b| b == b'\n') {
            end = end + rel + 1;
        } else {
            end = bytes.len();
        }
        msgs.push(&text[pos..end]);
        pos = end;
    }
    let mut prompts = Vec::with_capacity(msgs.len());
    let mut conv = String::new();
    for (k, msg) in msgs.iter().enumerate() {
        let role = if k % 2 == 1 { "assistant" } else { "user" };
        if chatml {
            conv.push_str("<|im_start|>");
            conv.push_str(role);
            conv.push('\n');
            conv.push_str(msg);
            conv.push_str("<|im_end|>\n");
            prompts.push(format!("{conv}<|im_start|>assistant\n"));
        } else {
            conv.push_str(msg);
            prompts.push(conv.clone());
        }
    }
    prompts
}

fn parse_flag_int(flag: &str, text: &str, lo: i64, hi: i64) -> Result<i32, i32> {
    match text.parse::<i64>() {
        Ok(v) if v >= lo && v <= hi => Ok(v as i32),
        Ok(v) => {
            if hi == i64::MAX {
                eprintln!("rad-tokcheck: {flag} must be >= {lo}, not {v}");
            } else {
                eprintln!("rad-tokcheck: {flag} must be in [{lo}, {hi}], not {v}");
            }
            Err(2)
        }
        Err(_) => {
            eprintln!("rad-tokcheck: {flag} takes a whole number, not '{text}'");
            Err(2)
        }
    }
}

pub type PieceCb = Option<extern "C" fn(*mut c_void, i32, BytesCb, *mut c_void)>;

#[no_mangle]
pub extern "C" fn rad_rust_tokcheck_usage() {
    print!("{RAD_TOKCHECK_USAGE}");
}

#[no_mangle]
pub extern "C" fn rad_rust_tokcheck_parse_args(
    argc: c_int,
    argv: *const *const c_char,
    out_ref: *mut bool,
    out_parse_special: *mut bool,
    out_turns: *mut i32,
    out_repeat: *mut i32,
    out_ctx: *mut i32,
    on_hf_dir: BytesCb,
    on_arg: BytesCb,
    ctx: *mut c_void,
) -> c_int {
    let mut args = Vec::with_capacity(argc.max(0) as usize);
    if !argv.is_null() && argc > 0 {
        // SAFETY: `argv` has `argc` C string pointers.
        let raw = unsafe { std::slice::from_raw_parts(argv, argc as usize) };
        for &p in raw {
            args.push(cstr_to_str(p).to_owned());
        }
    }
    let mut hf_dir = String::new();
    let mut ref_on = true;
    let mut parse_special = true;
    let mut turns = 40i32;
    let mut repeat = 3i32;
    let mut ctx_n = 6i32;
    let mut pos_args = Vec::new();
    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        let next = |i: &mut usize, flag: &str| -> Result<String, i32> {
            if *i + 1 >= args.len() {
                eprintln!("rad-tokcheck: {flag} needs a value");
                return Err(2);
            }
            *i += 1;
            Ok(args[*i].clone())
        };
        if a == "-h" || a == "--help" {
            print!("{RAD_TOKCHECK_USAGE}");
            return 1;
        } else if a == "--hf-dir" {
            hf_dir = match next(&mut i, a) {
                Ok(v) => v,
                Err(rc) => return rc,
            };
        } else if a == "--no-ref" {
            ref_on = false;
        } else if a == "--user" {
            parse_special = false;
        } else if a == "--turns" {
            let v = match next(&mut i, a) {
                Ok(v) => v,
                Err(rc) => return rc,
            };
            turns = match parse_flag_int("--turns", &v, 0, i32::MAX as i64) {
                Ok(n) => n,
                Err(rc) => return rc,
            };
        } else if a == "--repeat" {
            let v = match next(&mut i, a) {
                Ok(v) => v,
                Err(rc) => return rc,
            };
            repeat = match parse_flag_int("--repeat", &v, 1, i32::MAX as i64) {
                Ok(n) => n,
                Err(rc) => return rc,
            };
        } else if a == "--context" {
            let v = match next(&mut i, a) {
                Ok(v) => v,
                Err(rc) => return rc,
            };
            ctx_n = match parse_flag_int("--context", &v, 0, i32::MAX as i64) {
                Ok(n) => n,
                Err(rc) => return rc,
            };
        } else if a.starts_with('-') {
            eprintln!("rad-tokcheck: unknown option {a}");
            return 2;
        } else {
            pos_args.push(a.clone());
        }
        i += 1;
    }
    if pos_args.len() < 2 {
        print!("{RAD_TOKCHECK_USAGE}");
        return 2;
    }
    unsafe {
        if !out_ref.is_null() {
            *out_ref = ref_on;
        }
        if !out_parse_special.is_null() {
            *out_parse_special = parse_special;
        }
        if !out_turns.is_null() {
            *out_turns = turns;
        }
        if !out_repeat.is_null() {
            *out_repeat = repeat;
        }
        if !out_ctx.is_null() {
            *out_ctx = ctx_n;
        }
    }
    emit_bytes(on_hf_dir, ctx, hf_dir.as_bytes());
    for arg in pos_args {
        emit_bytes(on_arg, ctx, arg.as_bytes());
    }
    0
}

#[no_mangle]
pub extern "C" fn rad_rust_tokcheck_basename(
    path: *const u8,
    path_len: usize,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let b = basename_of(bytes_to_str(path, path_len));
    emit_bytes(on_bytes, ctx, b.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_tokcheck_report_diff(
    what: *const c_char,
    a: *const i32,
    na: usize,
    b: *const i32,
    nb: usize,
    text: *const u8,
    text_len: usize,
    ctx_n: i32,
    piece_cb: PieceCb,
    piece_ctx: *mut c_void,
) -> bool {
    let aslice = if a.is_null() || na == 0 {
        &[]
    } else {
        // SAFETY: `na` valid elements.
        unsafe { std::slice::from_raw_parts(a, na) }
    };
    let bslice = if b.is_null() || nb == 0 {
        &[]
    } else {
        // SAFETY: `nb` valid elements.
        unsafe { std::slice::from_raw_parts(b, nb) }
    };
    let tslice = if text.is_null() || text_len == 0 {
        &[]
    } else {
        // SAFETY: `text_len` bytes readable.
        unsafe { std::slice::from_raw_parts(text, text_len) }
    };

    extern "C" fn collect_piece(ctx: *mut c_void, ptr: *const u8, len: usize) {
        if ctx.is_null() || ptr.is_null() || len == 0 {
            return;
        }
        // SAFETY: `ctx` is `&mut Vec<u8>` created right below.
        let v = unsafe { &mut *(ctx as *mut Vec<u8>) };
        // SAFETY: `ptr..ptr+len` readable.
        let s = unsafe { std::slice::from_raw_parts(ptr, len) };
        v.extend_from_slice(s);
    }

    let diff = format_diff(cstr_to_str(what), aslice, bslice, tslice, ctx_n, |id| {
        let mut buf = Vec::new();
        if let Some(cb) = piece_cb {
            cb(
                piece_ctx,
                id,
                Some(collect_piece),
                (&mut buf as *mut Vec<u8>) as *mut c_void,
            );
        }
        buf
    });
    if let Some(msg) = diff {
        print!("{msg}");
        true
    } else {
        false
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_tokcheck_conversation(
    chatml: bool,
    text: *const u8,
    text_len: usize,
    n: i32,
    on_prompt: BytesCb,
    ctx: *mut c_void,
) {
    let prompts = build_conversation(chatml, bytes_to_str(text, text_len), n);
    for p in prompts {
        emit_bytes(on_prompt, ctx, p.as_bytes());
    }
}
