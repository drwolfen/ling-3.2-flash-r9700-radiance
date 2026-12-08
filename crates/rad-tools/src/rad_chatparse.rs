//! `rad-chatparse` CLI parsing, marker-loss analysis, SSE framing check, and timing
//! formatting (`tools/rad_chatparse.cpp`).

use std::ffi::{c_char, c_int, c_void};
use std::path::Path;

use crate::abi::{bytes_to_str, cstr_to_str, emit_bytes, BytesCb};

pub const RAD_CHATPARSE_USAGE: &str =
    "usage: rad-chatparse <fixtures root> | --model name=dir ... [--fuzz N] [--long a,b] [--new-long a,b] [--reps N]\n";

pub fn parse_sizes(flag: &str, s: &str) -> Result<Vec<usize>, String> {
    let mut v = Vec::new();
    let mut at = 0usize;
    while at <= s.len() {
        let c = s[at..].find(',').map(|p| at + p).unwrap_or(s.len());
        let part = &s[at..c];
        let val = part.parse::<i64>().map_err(|_| {
            format!("rad-chatparse: {flag} takes a whole number, not '{part}'")
        })?;
        if val < 1 {
            return Err(format!("rad-chatparse: {flag} must be >= 1, not {val}"));
        }
        v.push(val as usize);
        at = c + 1;
    }
    Ok(v)
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    if v.is_empty() {
        0.0
    } else {
        v[v.len() / 2]
    }
}

pub fn format_per(secs: &[f64], units: usize) -> String {
    if secs.is_empty() || units == 0 {
        return format!("{:8.1} ns (0.0..0.0)", 0.0);
    }
    let lo = secs.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = secs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let med = median(secs.to_vec());
    let u = units as f64;
    format!(
        "{:8.1} ns ({:.1}..{:.1})",
        med / u * 1e9,
        lo / u * 1e9,
        hi / u * 1e9
    )
}

fn count_occurrences(s: &str, m: &str, terms: &[(usize, usize)], skip_terms: bool) -> usize {
    if m.is_empty() {
        return 0;
    }
    let mut n = 0usize;
    let mut at = 0usize;
    while let Some(rel) = s[at..].find(m) {
        let pos = at + rel;
        let mut inside = false;
        if skip_terms {
            for &(a, e) in terms {
                if pos < e && a < pos + m.len() {
                    inside = true;
                    break;
                }
            }
        }
        if !inside {
            n += 1;
        }
        at = pos + 1;
    }
    n
}

pub fn find_lost_marker<'a>(
    written: &str,
    text: &str,
    terminators: &[&str],
    preserved_tokens: &[&'a str],
) -> Option<&'a str> {
    let mut terms = Vec::new();
    for &t in terminators {
        if t.is_empty() {
            continue;
        }
        let mut at = 0usize;
        while let Some(rel) = written[at..].find(t) {
            let pos = at + rel;
            terms.push((pos, pos + t.len()));
            at = pos + 1;
        }
    }
    for &m in preserved_tokens {
        if count_occurrences(text, m, &terms, false) < count_occurrences(written, m, &terms, true) {
            return Some(m);
        }
    }
    None
}

pub type CanonicalJsonFn = Option<extern "C" fn(*mut c_void, *const u8, usize) -> bool>;

pub fn sse_not_canonical<F: FnMut(&str) -> bool>(out: &str, events: &mut usize, mut is_canon: F) -> usize {
    let mut bad = 0usize;
    let mut at = 0usize;
    while at < out.len() {
        let Some(rel_end) = out[at..].find("\n\n") else {
            return bad + 1;
        };
        let end = at + rel_end;
        if !out[at..].starts_with("data: ") {
            return bad + 1;
        }
        *events += 1;
        let payload = &out[at + 6..end];
        if !is_canon(payload) {
            if bad < 3 {
                eprintln!("  NOT CANONICAL: {payload}");
            }
            bad += 1;
        }
        at = end + 2;
    }
    bad
}

fn parse_flag_int(flag: &str, text: &str, lo: i64, hi: i64) -> Result<i32, i32> {
    match text.parse::<i64>() {
        Ok(v) if v >= lo && v <= hi => Ok(v as i32),
        Ok(v) => {
            if hi == i64::MAX {
                eprintln!("rad-chatparse: {flag} must be >= {lo}, not {v}");
            } else {
                eprintln!("rad-chatparse: {flag} must be in [{lo}, {hi}], not {v}");
            }
            Err(2)
        }
        Err(_) => {
            eprintln!("rad-chatparse: {flag} takes a whole number, not '{text}'");
            Err(2)
        }
    }
}

pub type ModelCb = Option<extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize)>;
pub type SizesCb = Option<extern "C" fn(*mut c_void, *const usize, usize)>;

#[no_mangle]
pub extern "C" fn rad_rust_chatparse_parse_args(
    argc: c_int,
    argv: *const *const c_char,
    out_fuzz: *mut c_int,
    out_reps: *mut c_int,
    on_model: ModelCb,
    on_old_sizes: SizesCb,
    on_new_sizes: SizesCb,
    ctx: *mut c_void,
) -> c_int {
    let mut args = Vec::with_capacity(argc.max(0) as usize);
    if !argv.is_null() && argc > 0 {
        // SAFETY: `argv` has `argc` C strings.
        let raw = unsafe { std::slice::from_raw_parts(argv, argc as usize) };
        for &p in raw {
            args.push(cstr_to_str(p).to_owned());
        }
    }
    let mut want: Vec<(String, String)> = Vec::new();
    let mut fuzz = 300i32;
    let mut reps = 5i32;
    let mut old_sizes = vec![4096usize, 16384, 65536];
    let mut new_sizes = vec![262144usize, 1048576];

    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        if a == "--model" && i + 1 < args.len() {
            i += 1;
            let v = &args[i];
            let Some(eq) = v.find('=') else {
                eprintln!("--model name=dir");
                return 2;
            };
            want.push((v[..eq].to_owned(), v[eq + 1..].to_owned()));
        } else if a == "--fuzz" && i + 1 < args.len() {
            i += 1;
            fuzz = match parse_flag_int("--fuzz", &args[i], 0, i32::MAX as i64) {
                Ok(n) => n,
                Err(rc) => return rc,
            };
        } else if a == "--long" && i + 1 < args.len() {
            i += 1;
            old_sizes = match parse_sizes("--long", &args[i]) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return 2;
                }
            };
        } else if a == "--reps" && i + 1 < args.len() {
            i += 1;
            reps = match parse_flag_int("--reps", &args[i], 1, i32::MAX as i64) {
                Ok(n) => n,
                Err(rc) => return rc,
            };
        } else if a == "--new-long" && i + 1 < args.len() {
            i += 1;
            new_sizes = match parse_sizes("--new-long", &args[i]) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return 2;
                }
            };
        } else if !a.starts_with('-') {
            const LAYOUT: [(&str, &[&str]); 3] = [
                ("qwen3.8", &["Qwen3.8-Flash-Next", "Qwen3.8-27B-FP8"]),
                ("qwen3.6", &["Qwen3.6-35B-A3B-FP8"]),
                ("minicpm5", &["MiniCPM5-2B"]),
            ];
            for &(name, dirs) in &LAYOUT {
                for &d in dirs {
                    let p = format!("{a}/{d}");
                    if Path::new(&p).is_dir() {
                        want.push((name.to_owned(), p));
                        break;
                    }
                }
            }
        } else {
            eprint!("{RAD_CHATPARSE_USAGE}");
            return 2;
        }
        i += 1;
    }
    if want.is_empty() {
        eprintln!("rad-chatparse: no model folders found");
        return 2;
    }
    unsafe {
        if !out_fuzz.is_null() {
            *out_fuzz = fuzz;
        }
        if !out_reps.is_null() {
            *out_reps = reps;
        }
    }
    if let Some(cb) = on_model {
        for (name, dir) in &want {
            cb(ctx, name.as_ptr(), name.len(), dir.as_ptr(), dir.len());
        }
    }
    if let Some(cb) = on_old_sizes {
        cb(ctx, old_sizes.as_ptr(), old_sizes.len());
    }
    if let Some(cb) = on_new_sizes {
        cb(ctx, new_sizes.as_ptr(), new_sizes.len());
    }
    0
}

#[no_mangle]
pub extern "C" fn rad_rust_chatparse_median(v: *const f64, n: usize) -> f64 {
    if v.is_null() || n == 0 {
        return 0.0;
    }
    // SAFETY: `n` elements valid.
    let slice = unsafe { std::slice::from_raw_parts(v, n) };
    median(slice.to_vec())
}

#[no_mangle]
pub extern "C" fn rad_rust_chatparse_per(
    secs: *const f64,
    n: usize,
    units: usize,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let slice = if secs.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: `n` elements valid.
        unsafe { std::slice::from_raw_parts(secs, n) }
    };
    let s = format_per(slice, units);
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_chatparse_check_lost_marker(
    written: *const u8,
    written_len: usize,
    text: *const u8,
    text_len: usize,
    term_ptrs: *const *const u8,
    term_lens: *const usize,
    n_terms: usize,
    pres_ptrs: *const *const u8,
    pres_lens: *const usize,
    n_pres: usize,
    on_lost: BytesCb,
    ctx: *mut c_void,
) -> bool {
    let collect = |ptrs: *const *const u8, lens: *const usize, n: usize| -> Vec<&str> {
        let mut v = Vec::with_capacity(n);
        if n > 0 && !ptrs.is_null() && !lens.is_null() {
            // SAFETY: `n` elements valid.
            unsafe {
                let ps = std::slice::from_raw_parts(ptrs, n);
                let ls = std::slice::from_raw_parts(lens, n);
                for i in 0..n {
                    v.push(bytes_to_str(ps[i], ls[i]));
                }
            }
        }
        v
    };
    let terms = collect(term_ptrs, term_lens, n_terms);
    let pres = collect(pres_ptrs, pres_lens, n_pres);
    if let Some(m) = find_lost_marker(
        bytes_to_str(written, written_len),
        bytes_to_str(text, text_len),
        &terms,
        &pres,
    ) {
        emit_bytes(on_lost, ctx, m.as_bytes());
        true
    } else {
        false
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_chatparse_sse_not_canonical(
    out: *const u8,
    out_len: usize,
    events: *mut usize,
    is_canon_cb: CanonicalJsonFn,
    cb_ctx: *mut c_void,
) -> usize {
    let mut ev = if events.is_null() {
        0
    } else {
        // SAFETY: Valid pointer.
        unsafe { *events }
    };
    let bad = sse_not_canonical(bytes_to_str(out, out_len), &mut ev, |payload| {
        if let Some(f) = is_canon_cb {
            f(cb_ctx, payload.as_ptr(), payload.len())
        } else {
            true
        }
    });
    if !events.is_null() {
        // SAFETY: Valid pointer.
        unsafe { *events = ev };
    }
    bad
}
