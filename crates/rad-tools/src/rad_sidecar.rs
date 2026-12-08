//! `rad-sidecar` CLI parsing, container entry validation, job sorting, and planning
//! reporting (`tools/rad_sidecar.cpp`).

use std::ffi::{c_char, c_int, c_void};

use rad_format::{enc_name, rad_enc_plane_bytes, RadEncoding, RAD_BF16, RAD_DT_INVALID, RAD_F16, RAD_F32};

use crate::abi::{bytes_to_str, cstr_to_str, emit_bytes, write_err, BytesCb};

pub const RAD_SIDECAR_USAGE: &str = "\
rad-sidecar -- some of a container's plain weights, quantised, as a sidecar the engine serves in their place

usage: rad-sidecar <model.rad> -o <sidecar.rad> (--recipe FILE | --quant RULE)... [options]

  -o, --out FILE     the sidecar to write
      --recipe FILE  rules as rad-convert reads them: PATTERN  QUANTISER  key=value ...;
                     the first rule whose glob matches an entry's name decides it; an
                     entry no rule matches is left out
      --quant RULE   'PATTERN=QUANTISER:key=value,...', ahead of the recipe file's
                     rules. Repeatable
      --home DIR     $RADIANCE_HOME (its quantizers/)
      --plan-only    print what each matched entry becomes, write nothing
  -v, --verbose
  -h, --help

Serve it with weight-sidecar: <sidecar.rad> in the model's entry beside model: <model.rad>.
";

pub fn basename_of(p: &str) -> &str {
    match p.rfind('/') {
        Some(s) => &p[s + 1..],
        None => p,
    }
}

pub fn validate_plain_entry(
    origin: &str,
    pattern: &str,
    name: &str,
    expert: i32,
    se: &RadEncoding,
    rank: u32,
    shape: &[i64],
) -> Result<(i64, i64), String> {
    if expert >= 0 {
        return Err(format!(
            "{origin} ({pattern}) matches '{name}', a routed expert's weight: the container's expert \
             directory addresses those at a fixed stride, so a sidecar does not replace them"
        ));
    }
    let dt = if se.n_planes == 1 {
        se.plane[0].dtype
    } else {
        RAD_DT_INVALID
    };
    if !se.is_scheme("plain")
        || se.n_planes != 1
        || (dt != RAD_BF16 && dt != RAD_F16 && dt != RAD_F32)
    {
        return Err(format!(
            "{origin} ({pattern}) matches '{name}', which the container holds as {}: only plain bf16 / \
             f16 / f32 weights are quantised here, not a quantised one again",
            enc_name(se)
        ));
    }
    let r = rank as usize;
    let cols = if r > 0 && r <= shape.len() {
        shape[r - 1]
    } else {
        1
    };
    let mut rows = 1i64;
    for &d in shape.iter().take(r.saturating_sub(1)) {
        rows *= d;
    }
    Ok((rows, cols))
}

pub fn plan_entry_bytes(enc: &RadEncoding, rows: i64, cols: i64) -> i64 {
    let n = enc.n_planes.max(0) as usize;
    let mut b = 0i64;
    for k in 0..n.min(enc.plane.len()) {
        b += rad_enc_plane_bytes(&enc.plane[k], rows, cols);
    }
    b
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustSidecarJobSortKey {
    pub idx: usize,
    pub layer: i32,
    pub name: *const u8,
    pub name_len: usize,
}

#[no_mangle]
pub extern "C" fn rad_rust_sidecar_parse_args(
    argc: c_int,
    argv: *const *const c_char,
    default_home: *const c_char,
    out_plan_only: *mut bool,
    out_verbose: *mut bool,
    on_in: BytesCb,
    on_out: BytesCb,
    on_home: BytesCb,
    on_recipe: BytesCb,
    on_quant: BytesCb,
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
    let mut in_path = String::new();
    let mut out_path = String::new();
    let mut home = cstr_to_str(default_home).to_owned();
    let mut recipe_files = Vec::new();
    let mut quant_flags = Vec::new();
    let mut plan_only = false;
    let mut verbose = false;

    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        let next = |i: &mut usize, what: &str| -> Result<String, i32> {
            if *i + 1 >= args.len() {
                eprintln!("rad-sidecar: {what} needs a value");
                return Err(2);
            }
            *i += 1;
            Ok(args[*i].clone())
        };
        if a == "-h" || a == "--help" {
            print!("{RAD_SIDECAR_USAGE}");
            return 1;
        } else if a == "-o" || a == "--out" {
            out_path = match next(&mut i, "--out") {
                Ok(v) => v,
                Err(rc) => return rc,
            };
        } else if a == "--recipe" {
            match next(&mut i, "--recipe") {
                Ok(v) => recipe_files.push(v),
                Err(rc) => return rc,
            }
        } else if a == "--quant" {
            match next(&mut i, "--quant") {
                Ok(v) => quant_flags.push(v),
                Err(rc) => return rc,
            }
        } else if a == "--home" {
            home = match next(&mut i, "--home") {
                Ok(v) => v,
                Err(rc) => return rc,
            };
        } else if a == "--plan-only" {
            plan_only = true;
        } else if a == "-v" || a == "--verbose" {
            verbose = true;
        } else if a.starts_with('-') {
            eprintln!("rad-sidecar: unrecognised argument '{a}'. Try --help.");
            return 2;
        } else if in_path.is_empty() {
            in_path = a.clone();
        } else {
            eprintln!("rad-sidecar: more than one input given");
            return 2;
        }
        i += 1;
    }

    if in_path.is_empty()
        || (out_path.is_empty() && !plan_only)
        || (recipe_files.is_empty() && quant_flags.is_empty())
    {
        print!("{RAD_SIDECAR_USAGE}");
        return 2;
    }

    unsafe {
        if !out_plan_only.is_null() {
            *out_plan_only = plan_only;
        }
        if !out_verbose.is_null() {
            *out_verbose = verbose;
        }
    }
    emit_bytes(on_in, ctx, in_path.as_bytes());
    emit_bytes(on_out, ctx, out_path.as_bytes());
    emit_bytes(on_home, ctx, home.as_bytes());
    for f in recipe_files {
        emit_bytes(on_recipe, ctx, f.as_bytes());
    }
    for q in quant_flags {
        emit_bytes(on_quant, ctx, q.as_bytes());
    }
    0
}

#[no_mangle]
pub extern "C" fn rad_rust_sidecar_validate_entry(
    origin: *const u8,
    origin_len: usize,
    pattern: *const u8,
    pattern_len: usize,
    name: *const u8,
    name_len: usize,
    expert: i32,
    se: *const RadEncoding,
    rank: u32,
    shape: *const i64,
    out_rows: *mut i64,
    out_cols: *mut i64,
    err: *mut u8,
    err_cap: usize,
) -> bool {
    if se.is_null() || shape.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid pointers and `shape` has at least `rank` elements.
    let se_ref = unsafe { &*se };
    // SAFETY: `RAD_MAX_RANK` or `rank` elements readable.
    let shape_slice = unsafe { std::slice::from_raw_parts(shape, rank as usize) };
    match validate_plain_entry(
        bytes_to_str(origin, origin_len),
        bytes_to_str(pattern, pattern_len),
        bytes_to_str(name, name_len),
        expert,
        se_ref,
        rank,
        shape_slice,
    ) {
        Ok((rows, cols)) => {
            unsafe {
                if !out_rows.is_null() {
                    *out_rows = rows;
                }
                if !out_cols.is_null() {
                    *out_cols = cols;
                }
            }
            true
        }
        Err(why) => {
            write_err(err, err_cap, &why);
            false
        }
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_sidecar_sort_jobs(
    keys: *const RadRustSidecarJobSortKey,
    n: usize,
    out_order: *mut usize,
) {
    if keys.is_null() || out_order.is_null() || n == 0 {
        return;
    }
    // SAFETY: `n` elements valid.
    let ks = unsafe { std::slice::from_raw_parts(keys, n) };
    let mut items: Vec<(i32, &str, usize)> = ks
        .iter()
        .map(|k| {
            let l = if k.layer < 0 { -1 } else { k.layer };
            (l, bytes_to_str(k.name, k.name_len), k.idx)
        })
        .collect();
    items.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    // SAFETY: `out_order` has `n` writable elements.
    let out = unsafe { std::slice::from_raw_parts_mut(out_order, n) };
    for (pos, item) in items.into_iter().enumerate() {
        out[pos] = item.2;
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_sidecar_plan_bytes(
    enc: *const RadEncoding,
    rows: i64,
    cols: i64,
) -> i64 {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: Valid pointer.
    plan_entry_bytes(unsafe { &*enc }, rows, cols)
}

#[no_mangle]
pub extern "C" fn rad_rust_sidecar_enc_text(
    enc: *const RadEncoding,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    if enc.is_null() {
        return;
    }
    // SAFETY: Valid pointer.
    let s = enc_name(unsafe { &*enc });
    emit_bytes(on_bytes, ctx, s.as_bytes());
}

#[no_mangle]
pub extern "C" fn rad_rust_sidecar_basename(
    path: *const u8,
    path_len: usize,
    on_bytes: BytesCb,
    ctx: *mut c_void,
) {
    let b = basename_of(bytes_to_str(path, path_len));
    emit_bytes(on_bytes, ctx, b.as_bytes());
}
