//! `gen_tokenizer_ucd` UTF-8 encoding, range coalescing, case-folding orbit canonicalization,
//! and `core/text/tokenizer_ucd.cpp` source emission (`tools/gen_tokenizer_ucd.cpp`).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_void, CString};
use std::io::{self, Write};

use crate::abi::{emit_bytes, BytesCb};

pub const UCD_K_MAX: u32 = 0x110000;

pub const UCD_GC_NAMES: [&str; 30] = [
    "Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Me", "Nd", "Nl", "No", "Pc", "Pd", "Ps", "Pe",
    "Pi", "Pf", "Po", "Sm", "Sc", "Sk", "So", "Zs", "Zl", "Zp", "Cc", "Cf", "Cs", "Co", "Cn",
];
pub const UCD_GC_CS: usize = 27;

pub const UCD_SCRIPTS: [&str; 31] = [
    "Han", "Hiragana", "Katakana", "Hangul", "Bopomofo", "Latin", "Greek", "Cyrillic",
    "Armenian", "Hebrew", "Arabic", "Thai", "Lao", "Khmer", "Myanmar", "Tibetan", "Devanagari",
    "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada", "Malayalam",
    "Sinhala", "Georgian", "Ethiopic", "Mongolian", "Common", "Inherited",
];

#[inline]
pub fn is_surrogate(c: u32) -> bool {
    (0xD800..=0xDFFF).contains(&c)
}

/// Encodes a scalar Unicode codepoint into a 4-byte stack buffer, returning `(buf, len)`.
#[inline]
pub fn encode_utf8_buf(c: u32) -> ([u8; 4], usize) {
    if c < 0x80 {
        ([c as u8, 0, 0, 0], 1)
    } else if c < 0x800 {
        ([(0xC0 | (c >> 6)) as u8, (0x80 | (c & 0x3F)) as u8, 0, 0], 2)
    } else if c < 0x10000 {
        (
            [
                (0xE0 | (c >> 12)) as u8,
                (0x80 | ((c >> 6) & 0x3F)) as u8,
                (0x80 | (c & 0x3F)) as u8,
                0,
            ],
            3,
        )
    } else {
        (
            [
                (0xF0 | (c >> 18)) as u8,
                (0x80 | ((c >> 12) & 0x3F)) as u8,
                (0x80 | ((c >> 6) & 0x3F)) as u8,
                (0x80 | (c & 0x3F)) as u8,
            ],
            4,
        )
    }
}

/// Encodes a scalar Unicode codepoint as UTF-8 bytes matching `utf8()` in `gen_tokenizer_ucd.cpp`.
pub fn encode_utf8(c: u32) -> Vec<u8> {
    let (buf, len) = encode_utf8_buf(c);
    buf[..len].to_vec()
}

/// Coalesces non-surrogate codepoints in `[0, UCD_K_MAX)` matching `pred` into inclusive `(start, end)` ranges.
pub fn coalesce_ranges<F: FnMut(u32) -> bool>(mut pred: F) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for c in 0..UCD_K_MAX {
        if is_surrogate(c) || !pred(c) {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last.1 + 1 == c {
                last.1 = c;
                continue;
            }
        }
        out.push((c, c));
    }
    out
}

/// Formats a `CpRange` C++ array table matching `emit_ranges()` in `gen_tokenizer_ucd.cpp`.
pub fn format_ranges(name: &str, ranges: &[(u32, u32)]) -> String {
    let mut out = format!("const CpRange {name}[] = {{\n");
    for (i, &(lo, hi)) in ranges.iter().enumerate() {
        if i % 6 == 0 {
            out.push_str("    ");
        }
        out.push_str(&format!("{{0x{lo:X},0x{hi:X}}},"));
        if i % 6 == 5 || i + 1 == ranges.len() {
            out.push('\n');
        } else {
            out.push(' ');
        }
    }
    out.push_str(&format!(
        "}};\nconst size_t {name}_n = sizeof({name}) / sizeof({name}[0]);\n\n"
    ));
    out
}

/// Closes single-codepoint case-folding relations into sorted equivalence orbits (`len >= 2`)
/// and collects codepoints with multi-codepoint folds.
pub fn canonicalize_case_orbits<F>(mut fold_fn: F) -> (Vec<Vec<u32>>, Vec<u32>)
where
    F: FnMut(u32, &[u8]) -> Vec<(i32, i32, u32)>,
{
    let mut parent: Vec<u32> = (0..UCD_K_MAX).collect();
    let find = |parent: &mut [u32], mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = parent[x as usize];
        }
        x
    };

    let mut multi = BTreeSet::new();
    for c in 0..UCD_K_MAX {
        if is_surrogate(c) {
            continue;
        }
        let (buf, len) = encode_utf8_buf(c);
        let s = &buf[..len];
        for (byte_len, code_len, first_code) in fold_fn(c, s) {
            if byte_len != s.len() as i32 {
                continue;
            }
            if code_len != 1 {
                multi.insert(c);
                continue;
            }
            if first_code >= UCD_K_MAX {
                continue;
            }
            let a = find(&mut parent, c);
            let d = find(&mut parent, first_code);
            if a != d {
                parent[a.max(d) as usize] = a.min(d);
            }
        }
    }

    let mut orbits_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for c in 0..UCD_K_MAX {
        if is_surrogate(c) {
            continue;
        }
        let rep = find(&mut parent, c);
        orbits_map.entry(rep).or_default().push(c);
    }

    let orbits: Vec<Vec<u32>> = orbits_map
        .into_values()
        .filter(|members| members.len() >= 2)
        .collect();
    let multi_vec: Vec<u32> = multi.into_iter().collect();
    (orbits, multi_vec)
}

/// Generates `core/text/tokenizer_ucd.cpp` source text and stderr summary using caller-supplied
/// regex match and case-fold callbacks.
pub fn emit_tokenizer_ucd_source<M, F>(
    onig_major: i32,
    onig_minor: i32,
    onig_teeny: i32,
    mut match_fn: M,
    fold_fn: F,
) -> Result<(String, String), String>
where
    M: FnMut(&str, &[u8]) -> Result<bool, String>,
    F: FnMut(u32, &[u8]) -> Vec<(i32, i32, u32)>,
{
    let mut gc = vec![0xFFu8; UCD_K_MAX as usize];
    for (g, gc_name) in UCD_GC_NAMES.iter().enumerate() {
        if g == UCD_GC_CS {
            continue;
        }
        let pat = format!("\\p{{{gc_name}}}");
        for c in 0..UCD_K_MAX {
            if is_surrogate(c) {
                continue;
            }
            let (buf, len) = encode_utf8_buf(c);
            if !match_fn(&pat, &buf[..len])? {
                continue;
            }
            if gc[c as usize] != 0xFF {
                return Err(format!("U+{c:04X} is in two categories\n"));
            }
            gc[c as usize] = g as u8;
        }
    }
    for c in 0xD800..=0xDFFF {
        gc[c as usize] = UCD_GC_CS as u8;
    }
    for (c, &val) in gc.iter().enumerate() {
        if val == 0xFF {
            return Err(format!("U+{c:04X} is in no category\n"));
        }
    }

    let mut out = format!(
        "/* tokenizer_ucd.cpp -- GENERATED by tools/gen_tokenizer_ucd.cpp; do not edit.\n\
         *\n\
         * Oniguruma {onig_major}.{onig_minor}.{onig_teeny}, which is what HuggingFace tokenizers matches \
         pre-tokeniser patterns\n\
         * with. See the generator for why the tables are read out of it. */\n\
         #include \"text/tokenizer_ucd.h\"\n\nnamespace rad {{\nnamespace ucd {{\n\n"
    );

    out.push_str("const GcRun k_gc_runs[] = {\n");
    let mut n = 0usize;
    for c in 0..UCD_K_MAX {
        if c > 0 && gc[c as usize] == gc[(c - 1) as usize] {
            continue;
        }
        if n % 6 == 0 {
            out.push_str("    ");
        }
        out.push_str(&format!("{{0x{c:X},{}}},", gc[c as usize]));
        out.push(if n % 6 == 5 { '\n' } else { ' ' });
        n += 1;
    }
    out.push_str("\n};\nconst size_t k_gc_runs_n = sizeof(k_gc_runs) / sizeof(k_gc_runs[0]);\n\n");

    let mut ranges_of = |pat: &str| -> Result<Vec<(u32, u32)>, String> {
        let mut err: Option<String> = None;
        let ranges = coalesce_ranges(|c| {
            if err.is_some() {
                return false;
            }
            let (buf, len) = encode_utf8_buf(c);
            match match_fn(pat, &buf[..len]) {
                Ok(m) => m,
                Err(e) => {
                    err = Some(e);
                    false
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(ranges)
    };

    for e in ["\\s", "\\d", "\\h"] {
        let r_atom = ranges_of(e)?;
        let r_class = ranges_of(&format!("[{e}]"))?;
        if r_atom != r_class {
            return Err(format!(
                "{e} differs inside a class; the compiler assumes it does not\n"
            ));
        }
    }

    out.push_str(&format_ranges("k_white_space", &ranges_of("\\s")?));
    out.push_str(&format_ranges("k_digit", &ranges_of("\\d")?));
    out.push_str(&format_ranges("k_word", &ranges_of("\\w")?));
    out.push_str(&format_ranges("k_word_class", &ranges_of("[\\w]")?));

    let mut script_tables = Vec::with_capacity(UCD_SCRIPTS.len());
    for s in UCD_SCRIPTS {
        let name = format!("k_script_{s}");
        let r = ranges_of(&format!("\\p{{{s}}}"))?;
        out.push_str(&format_ranges(&name, &r));
        script_tables.push(name);
    }

    out.push_str("const ScriptTable k_scripts[] = {\n");
    for (s, tbl) in UCD_SCRIPTS.iter().zip(script_tables.iter()) {
        out.push_str(&format!("    {{ \"{s}\", {tbl}, {tbl}_n }},\n"));
    }
    out.push_str("};\nconst size_t k_scripts_n = sizeof(k_scripts) / sizeof(k_scripts[0]);\n\n");

    let (orbits, multi) = canonicalize_case_orbits(fold_fn);

    out.push_str("/* Each orbit is its length followed by its members, ascending. */\n");
    out.push_str("const uint32_t k_case_orbits[] = {\n");
    let w = orbits.len();
    for members in &orbits {
        out.push_str(&format!("    {},", members.len()));
        for &m in members {
            out.push_str(&format!(" 0x{m:X},"));
        }
        out.push('\n');
    }
    out.push_str(
        "};\nconst size_t k_case_orbits_n = sizeof(k_case_orbits) / sizeof(k_case_orbits[0]);\n\n",
    );

    out.push_str("const uint32_t k_case_multi[] = {\n");
    for (idx, &c) in multi.iter().enumerate() {
        if idx % 10 == 0 {
            out.push_str("    ");
        }
        out.push_str(&format!("0x{c:X},"));
        out.push(if idx % 10 == 9 { '\n' } else { ' ' });
    }
    out.push_str(
        "\n};\nconst size_t k_case_multi_n = sizeof(k_case_multi) / sizeof(k_case_multi[0]);\n\n",
    );
    out.push_str("}  /* namespace ucd */\n}  /* namespace rad */\n");

    let summary = format!("{w} case orbits, {} multi-codepoint folds\n", multi.len());
    Ok((out, summary))
}

pub type UcdMatchCb = Option<extern "C" fn(*mut c_void, *const c_char, *const u8, usize) -> bool>;
pub type UcdCaseFoldItemCb = Option<extern "C" fn(*mut c_void, i32, i32, u32)>;
pub type UcdCaseFoldCb =
    Option<extern "C" fn(*mut c_void, *const u8, usize, UcdCaseFoldItemCb, *mut c_void)>;

/// C ABI entry point for `tools/gen_tokenizer_ucd.cpp`.
///
/// Drives pattern evaluation via `match_cb` and case-fold enumeration via `fold_cb`,
/// then emits `tokenizer_ucd.cpp` to `on_out` (or stdout if null) and diagnostics to
/// `on_err` (or stderr if null). Returns `0` on success, `1` on error.
#[no_mangle]
pub extern "C" fn rad_rust_gen_tokenizer_ucd_emit(
    onig_major: i32,
    onig_minor: i32,
    onig_teeny: i32,
    match_cb: UcdMatchCb,
    fold_cb: UcdCaseFoldCb,
    cb_ctx: *mut c_void,
    on_out: BytesCb,
    on_err: BytesCb,
    out_ctx: *mut c_void,
) -> i32 {
    let write_err = |msg: &str| {
        if on_err.is_some() {
            emit_bytes(on_err, out_ctx, msg.as_bytes());
        } else {
            let _ = io::stderr().write_all(msg.as_bytes());
        }
    };

    let Some(mcb) = match_cb else {
        write_err("gen_tokenizer_ucd: null match callback\n");
        return 1;
    };
    let Some(fcb) = fold_cb else {
        write_err("gen_tokenizer_ucd: null case-fold callback\n");
        return 1;
    };

    extern "C" fn collect_fold_item(
        emit_ctx: *mut c_void,
        byte_len: i32,
        code_len: i32,
        first_code: u32,
    ) {
        if emit_ctx.is_null() {
            return;
        }
        // SAFETY: `emit_ctx` points to the `Vec<(i32, i32, u32)>` created in the closure below.
        let items = unsafe { &mut *(emit_ctx as *mut Vec<(i32, i32, u32)>) };
        items.push((byte_len, code_len, first_code));
    }

    let mut cached_pat: Option<(String, CString)> = None;
    let match_fn = |pat: &str, utf8: &[u8]| -> Result<bool, String> {
        let c_pat = match &cached_pat {
            Some((prev, cs)) if prev == pat => cs.as_ptr(),
            _ => {
                let cs = CString::new(pat).map_err(|_| format!("invalid pattern: {pat}\n"))?;
                cached_pat = Some((pat.to_owned(), cs));
                cached_pat.as_ref().unwrap().1.as_ptr()
            }
        };
        Ok(mcb(cb_ctx, c_pat, utf8.as_ptr(), utf8.len()))
    };

    let fold_fn = |_c: u32, utf8: &[u8]| -> Vec<(i32, i32, u32)> {
        let mut items = Vec::new();
        fcb(
            cb_ctx,
            utf8.as_ptr(),
            utf8.len(),
            Some(collect_fold_item),
            (&mut items as *mut Vec<(i32, i32, u32)>) as *mut c_void,
        );
        items
    };

    match emit_tokenizer_ucd_source(onig_major, onig_minor, onig_teeny, match_fn, fold_fn) {
        Ok((cpp, summary)) => {
            if on_out.is_some() {
                emit_bytes(on_out, out_ctx, cpp.as_bytes());
            } else {
                let _ = io::stdout().write_all(cpp.as_bytes());
            }
            write_err(&summary);
            0
        }
        Err(err) => {
            write_err(&err);
            1
        }
    }
}
