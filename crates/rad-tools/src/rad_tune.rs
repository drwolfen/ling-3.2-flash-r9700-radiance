//! `rad-tune` CLI parsing, tunable candidate enumeration, and timing statistics
//! (`tools/rad_tune.cpp`).

use std::ffi::{c_char, c_int, c_void};

use rad_format::{RAD_DT_INVALID, RAD_I8, RAD_P_INT};

use crate::abi::{cstr_to_str, emit_bytes, BytesCb, RadParam};

pub const K_MAX_TUNE_CANDIDATES: i64 = 4096;

pub const RAD_TUNE_USAGE: &str = "\
rad-tune -- benchmark each kernel's tunable space at this model's shapes, on this machine

usage: rad-tune -m <model.rad> [options]

  -m, --model FILE   the .rad whose declared graph supplies the shapes
      --home DIR     $RADIANCE_HOME; the cache is written to <home>/tune/<machine>.tune
      --kernels A:B  the kernel libraries to load, first wins; default every library found
      --op NAME      tune only ops whose name starts with NAME
      --machine KEY  override the machine key (for writing a cache for another box)
      --reps N       timing reps, median reported (default 5)
      --iters N      launches per rep (default 32). One launch is short enough that
                     launch overhead and clock ramp would otherwise dominate.
      --max-tok N    the max_tok declare is run at (default 8192)
      --max-seqs N   the max_seqs declare is run at (default 256)
      --max-ctx N    the max_ctx declare is run at (default the container's
                     n_ctx_train, else its model_max_length). A container with
                     neither declares at 0, which windowed-decode scratch refuses;
                     pass the served --max-model-len there.
      --tp N         tensor-parallel width to declare at (default 1). The shapes a
                     sharded deployment runs are not the shapes tp=1 runs.
      --kv-cache-dtype T  bf16 (default) or i8 -- attention bands are gated on it.
                     Declare what the served engine runs, or the tune rows will not
                     match the bands it selects.
      --tp-wire MODE exact (default) or wht6 -- selects the all-reduce family.
      --tp-wire-min-kb N  the message size from which the lossy wire is used.
      --num-speculative-tokens N|auto
                     draft depth to declare at (default auto: the container's own). It puts
                     the drafter's kernels in the measured graph.
      --dry-run      list what would be measured and stop
  -v, --verbose      print every candidate, not just the winner
  -h, --help
";

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadTunable {
    pub key: *const c_char,
    pub values: *const i64,
    pub n_values: c_int,
    pub deflt: i64,
    pub doc: *const c_char,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<RadTunable>() == 40);

pub type RadTuneValidFn =
    Option<extern "C" fn(*const RadParam, c_int, *const RadParam, c_int) -> c_int>;
pub type TuneCandCb = Option<extern "C" fn(*mut c_void, *const i64, usize)>;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadRustTuneOpts {
    pub reps: i32,
    pub iters: i32,
    pub max_tok: i64,
    pub max_seqs: i64,
    pub max_ctx: i64,
    pub tp: i32,
    pub spec: i32,
    pub kv_dtype: i32,
    pub wire_lossy: i32,
    pub wire_min_kb: i64,
    pub dry: bool,
    pub verbose: bool,
    pub has_kernels: bool,
}

impl Default for RadRustTuneOpts {
    fn default() -> Self {
        Self {
            reps: 5,
            iters: 32,
            max_tok: 8192,
            max_seqs: 256,
            max_ctx: 0,
            tp: 1,
            spec: -1,
            kv_dtype: RAD_DT_INVALID as i32,
            wire_lossy: 0,
            wire_min_kb: 128,
            dry: false,
            verbose: false,
            has_kernels: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RadRustTuneStats {
    pub n: i32,
    pub median_us: f64,
    pub spread_pct: f64,
    pub min_us: f64,
    pub max_us: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuneParsedArgs {
    pub model: String,
    pub home: String,
    pub kernels: Vec<String>,
    pub op_filter: String,
    pub machine: String,
    pub opts: RadRustTuneOpts,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TunableAxis {
    pub key: String,
    pub values: Vec<i64>,
    pub deflt: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TuneCandidateSet {
    pub space_size: i64,
    pub has_defaults: bool,
    pub candidates: Vec<Vec<i64>>,
}

/// Splits a kernel hierarchy string on `,` or `:`, dropping empty segments (`core/util/kernel_list.h`).
pub fn split_kernel_list(s: &str) -> Vec<String> {
    s.split([',', ':'])
        .filter(|tok| !tok.is_empty())
        .map(str::to_owned)
        .collect()
}

fn parse_flag_int(flag: &str, text: &str, lo: i64, hi: i64) -> Result<i64, String> {
    if text.is_empty() {
        return Err(format!("rad-tune: {flag} takes a whole number, not ''\n"));
    }
    match text.parse::<i64>() {
        Ok(v) if v >= lo && v <= hi => Ok(v),
        Ok(v) => {
            if hi == i64::MAX {
                Err(format!("rad-tune: {flag} must be >= {lo}, not {v}\n"))
            } else {
                Err(format!(
                    "rad-tune: {flag} must be in [{lo}, {hi}], not {v}\n"
                ))
            }
        }
        Err(_) => Err(format!(
            "rad-tune: {flag} takes a whole number, not '{text}'\n"
        )),
    }
}

/// Parses `rad-tune` CLI arguments into structured options or `(exit_code, stdout, stderr)`.
pub fn parse_tune_args(
    args: &[String],
    default_home: &str,
) -> Result<TuneParsedArgs, (i32, String, String)> {
    let mut parsed = TuneParsedArgs {
        model: String::new(),
        home: default_home.to_owned(),
        kernels: Vec::new(),
        op_filter: String::new(),
        machine: String::new(),
        opts: RadRustTuneOpts::default(),
    };

    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        let next = |i: &mut usize, flag: &str| -> Result<String, (i32, String, String)> {
            if *i + 1 >= args.len() {
                return Err((2, String::new(), format!("rad-tune: {flag} needs a value\n")));
            }
            *i += 1;
            Ok(args[*i].clone())
        };

        if a == "-h" || a == "--help" {
            return Err((1, RAD_TUNE_USAGE.to_owned(), String::new()));
        } else if a == "-m" || a == "--model" {
            parsed.model = next(&mut i, "--model")?;
        } else if a == "--home" {
            parsed.home = next(&mut i, "--home")?;
        } else if a == "--kernels" {
            let v = next(&mut i, "--kernels")?;
            parsed.kernels = split_kernel_list(&v);
            parsed.opts.has_kernels = true;
        } else if a == "--op" {
            parsed.op_filter = next(&mut i, "--op")?;
        } else if a == "--machine" {
            parsed.machine = next(&mut i, "--machine")?;
        } else if a == "--reps" {
            let v = next(&mut i, "--reps")?;
            parsed.opts.reps = parse_flag_int("--reps", &v, 1, i32::MAX as i64)
                .map_err(|e| (2, String::new(), e))? as i32;
        } else if a == "--iters" {
            let v = next(&mut i, "--iters")?;
            parsed.opts.iters = parse_flag_int("--iters", &v, 1, i32::MAX as i64)
                .map_err(|e| (2, String::new(), e))? as i32;
        } else if a == "--max-tok" {
            let v = next(&mut i, "--max-tok")?;
            parsed.opts.max_tok = parse_flag_int("--max-tok", &v, 1, i64::MAX)
                .map_err(|e| (2, String::new(), e))?;
        } else if a == "--max-seqs" {
            let v = next(&mut i, "--max-seqs")?;
            parsed.opts.max_seqs = parse_flag_int("--max-seqs", &v, 1, i64::MAX)
                .map_err(|e| (2, String::new(), e))?;
        } else if a == "--max-ctx" {
            let v = next(&mut i, "--max-ctx")?;
            parsed.opts.max_ctx = parse_flag_int("--max-ctx", &v, 0, i64::MAX)
                .map_err(|e| (2, String::new(), e))?;
        } else if a == "--tp" {
            let v = next(&mut i, "--tp")?;
            parsed.opts.tp = parse_flag_int("--tp", &v, 1, i32::MAX as i64)
                .map_err(|e| (2, String::new(), e))? as i32;
        } else if a == "--kv-cache-dtype" {
            let v = next(&mut i, "--kv-cache-dtype")?;
            if v == "i8" {
                parsed.opts.kv_dtype = RAD_I8 as i32;
            } else if v == "bf16" {
                parsed.opts.kv_dtype = RAD_DT_INVALID as i32;
            } else {
                return Err((
                    2,
                    String::new(),
                    format!(
                        "rad-tune: --kv-cache-dtype: '{v}' is not one of bf16, i8 (the tuner tunes \
                         the bands it declares; other encodings are the engine's)\n"
                    ),
                ));
            }
        } else if a == "--tp-wire" {
            let v = next(&mut i, "--tp-wire")?;
            if v == "wht6" {
                parsed.opts.wire_lossy = 1;
            } else if v == "exact" {
                parsed.opts.wire_lossy = 0;
            } else {
                return Err((
                    2,
                    String::new(),
                    format!("rad-tune: --tp-wire: '{v}' is not one of exact, wht6\n"),
                ));
            }
        } else if a == "--tp-wire-min-kb" {
            let v = next(&mut i, "--tp-wire-min-kb")?;
            parsed.opts.wire_min_kb = parse_flag_int("--tp-wire-min-kb", &v, 0, i64::MAX)
                .map_err(|e| (2, String::new(), e))?;
        } else if a == "--num-speculative-tokens" {
            let v = next(&mut i, "--num-speculative-tokens")?;
            if v == "auto" {
                parsed.opts.spec = -1;
            } else {
                parsed.opts.spec =
                    parse_flag_int("--num-speculative-tokens", &v, 0, i32::MAX as i64)
                        .map_err(|e| (2, String::new(), e))? as i32;
            }
        } else if a == "--dry-run" {
            parsed.opts.dry = true;
        } else if a == "-v" || a == "--verbose" {
            parsed.opts.verbose = true;
        } else {
            return Err((
                2,
                String::new(),
                format!("rad-tune: unrecognised argument '{a}'. Try --help.\n"),
            ));
        }
        i += 1;
    }

    if parsed.model.is_empty() {
        return Err((2, RAD_TUNE_USAGE.to_owned(), String::new()));
    }
    Ok(parsed)
}

/// Enumerates the cross product of tunable axes, pruning with `valid_fn`, and swaps the
/// all-defaults candidate to index 0 when present.
pub fn enumerate_candidates<F>(axes: &[TunableAxis], mut valid_fn: F) -> TuneCandidateSet
where
    F: FnMut(&[i64]) -> bool,
{
    let mut out = TuneCandidateSet::default();
    if axes.is_empty() {
        return out;
    }

    let mut total: i64 = 1;
    for ax in axes {
        let nv = ax.values.len() as i64;
        if nv <= 0 {
            out.space_size = 0;
            return out;
        }
        match total.checked_mul(nv) {
            Some(p) => total = p,
            None => {
                out.space_size = i64::MAX;
                return out;
            }
        }
    }
    out.space_size = total;
    if total <= 0 || total > K_MAX_TUNE_CANDIDATES {
        return out;
    }

    let n_axes = axes.len();
    let mut idx = vec![0usize; n_axes];
    let mut point = vec![0i64; n_axes];

    for n in 0..total {
        let mut rem = n;
        for i in (0..n_axes).rev() {
            let nv = axes[i].values.len() as i64;
            idx[i] = (rem % nv) as usize;
            rem /= nv;
        }
        for i in 0..n_axes {
            point[i] = axes[i].values[idx[i]];
        }
        if !valid_fn(&point) {
            continue;
        }
        out.candidates.push(point.clone());
    }

    for i in 0..out.candidates.len() {
        let all_default = (0..n_axes).all(|a| out.candidates[i][a] == axes[a].deflt);
        if all_default {
            out.candidates.swap(0, i);
            out.has_defaults = true;
            break;
        }
    }
    out
}

/// Computes sorted median (`us[n / 2]`) and percentage spread `100 * (max - min) / median`.
pub fn compute_tune_stats(samples: &[f64]) -> RadRustTuneStats {
    if samples.is_empty() {
        return RadRustTuneStats::default();
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let min_us = sorted[0];
    let max_us = sorted[n - 1];
    let median_us = sorted[n / 2];
    let spread_pct = if median_us > 0.0 {
        100.0 * (max_us - min_us) / median_us
    } else {
        0.0
    };
    RadRustTuneStats {
        n: n.min(i32::MAX as usize) as i32,
        median_us,
        spread_pct,
        min_us,
        max_us,
    }
}

/// C ABI parser for `tools/rad_tune.cpp`.
///
/// Returns `0` on success, `1` when `-h`/`--help` printed usage, or `2` on invalid arguments.
#[no_mangle]
pub extern "C" fn rad_rust_tune_parse_args(
    argc: c_int,
    argv: *const *const c_char,
    default_home: *const c_char,
    out_opts: *mut RadRustTuneOpts,
    on_model: BytesCb,
    on_home: BytesCb,
    on_kernel: BytesCb,
    on_op: BytesCb,
    on_machine: BytesCb,
    ctx: *mut c_void,
) -> c_int {
    let mut args = Vec::with_capacity(argc.max(0) as usize);
    if !argv.is_null() && argc > 0 {
        // SAFETY: `argv` has `argc` valid C string pointers.
        let raw = unsafe { std::slice::from_raw_parts(argv, argc as usize) };
        for &p in raw {
            args.push(cstr_to_str(p).to_owned());
        }
    }
    let def_home = cstr_to_str(default_home);
    match parse_tune_args(&args, def_home) {
        Ok(parsed) => {
            if !out_opts.is_null() {
                // SAFETY: Caller guarantees `out_opts` is writable.
                unsafe {
                    *out_opts = parsed.opts;
                }
            }
            emit_bytes(on_model, ctx, parsed.model.as_bytes());
            emit_bytes(on_home, ctx, parsed.home.as_bytes());
            if parsed.opts.has_kernels {
                for k in &parsed.kernels {
                    emit_bytes(on_kernel, ctx, k.as_bytes());
                }
            }
            emit_bytes(on_op, ctx, parsed.op_filter.as_bytes());
            emit_bytes(on_machine, ctx, parsed.machine.as_bytes());
            0
        }
        Err((rc, out, err)) => {
            if !err.is_empty() {
                eprint!("{err}");
            }
            if !out.is_empty() {
                print!("{out}");
            }
            rc
        }
    }
}

/// C ABI tunable cross-product enumeration and default-first ordering for `tools/rad_tune.cpp`.
///
/// Returns the number of legal candidates emitted via `on_cand`.
#[no_mangle]
pub extern "C" fn rad_rust_tune_enumerate(
    tunables: *const RadTunable,
    n_tunables: c_int,
    geom_params: *const RadParam,
    n_geom_params: c_int,
    tune_valid: RadTuneValidFn,
    out_space_size: *mut i64,
    out_has_defaults: *mut bool,
    on_cand: TuneCandCb,
    ctx: *mut c_void,
) -> i32 {
    if !out_space_size.is_null() {
        // SAFETY: Caller guarantees writable pointer.
        unsafe { *out_space_size = 0 };
    }
    if !out_has_defaults.is_null() {
        // SAFETY: Caller guarantees writable pointer.
        unsafe { *out_has_defaults = false };
    }
    if tunables.is_null() || n_tunables <= 0 {
        return 0;
    }

    // SAFETY: Caller guarantees `tunables` has `n_tunables` valid elements.
    let raw_tunables = unsafe { std::slice::from_raw_parts(tunables, n_tunables as usize) };
    let mut axes = Vec::with_capacity(raw_tunables.len());
    let mut c_keys = Vec::with_capacity(raw_tunables.len());
    for t in raw_tunables {
        let vals = if t.values.is_null() || t.n_values <= 0 {
            Vec::new()
        } else {
            // SAFETY: Caller guarantees `t.values` has `t.n_values` elements.
            unsafe { std::slice::from_raw_parts(t.values, t.n_values as usize) }.to_vec()
        };
        axes.push(TunableAxis {
            key: cstr_to_str(t.key).to_owned(),
            values: vals,
            deflt: t.deflt,
        });
        c_keys.push(t.key);
    }

    let mut cp: Vec<RadParam> = c_keys
        .iter()
        .map(|&key| RadParam {
            key,
            kind: RAD_P_INT as c_int,
            ival: 0,
            ihi: 0,
            sval: std::ptr::null(),
            dval: 0.0,
        })
        .collect();

    let set = enumerate_candidates(&axes, |pt| {
        if let Some(vf) = tune_valid {
            for (i, &val) in pt.iter().enumerate() {
                cp[i].ival = val;
            }
            vf(geom_params, n_geom_params, cp.as_ptr(), cp.len() as c_int) == 1
        } else {
            true
        }
    });

    if !out_space_size.is_null() {
        // SAFETY: Caller guarantees writable pointer.
        unsafe { *out_space_size = set.space_size };
    }
    if !out_has_defaults.is_null() {
        // SAFETY: Caller guarantees writable pointer.
        unsafe { *out_has_defaults = set.has_defaults };
    }
    if let Some(cb) = on_cand {
        for cand in &set.candidates {
            cb(ctx, cand.as_ptr(), cand.len());
        }
    }
    set.candidates.len() as i32
}

/// C ABI median and spread summary computation for `tools/rad_tune.cpp`.
#[no_mangle]
pub extern "C" fn rad_rust_tune_stats(us: *const f64, n: usize) -> RadRustTuneStats {
    if us.is_null() || n == 0 {
        return RadRustTuneStats::default();
    }
    // SAFETY: Caller guarantees `us` has `n` readable elements.
    let slice = unsafe { std::slice::from_raw_parts(us, n) };
    compute_tune_stats(slice)
}
