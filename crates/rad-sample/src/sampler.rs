//! Pure-host sampling math, driver parameter staging, DRY Z-algorithm, logprobs
//! merging/recovery, and C ABI shims for `core/sample/sampler.cpp`.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::slice;
use std::sync::OnceLock;

use rad_core::{RAD_E_INVAL, RAD_E_NOKERNEL, RAD_E_STATE, RAD_E_UNSUPPORTED, RAD_OK};

static DRY_GEN_ONLY: OnceLock<bool> = OnceLock::new();
static DRY_RESET_THINK: OnceLock<bool> = OnceLock::new();
static DRY_SKIP_CONSTRAINED: OnceLock<bool> = OnceLock::new();
static DRY_SKIP_THINK: OnceLock<bool> = OnceLock::new();
static PEN_SKIP_THINK: OnceLock<bool> = OnceLock::new();
static THINK_FREEZE_ON: OnceLock<bool> = OnceLock::new();
static THINK_FREEZE_DIST: OnceLock<usize> = OnceLock::new();
static THINK_FREEZE_MIN_TOK: OnceLock<usize> = OnceLock::new();
static THINK_FREEZE_WINDOW: OnceLock<usize> = OnceLock::new();
static THINK_NOVELTY_MIN_TOK: OnceLock<usize> = OnceLock::new();
static THINK_NOVELTY_RATIO: OnceLock<f32> = OnceLock::new();
static THINK_HESITATION_MAX_NGRAM_REPEAT: OnceLock<usize> = OnceLock::new();
static THINK_HESITATION_MIN_TOK: OnceLock<usize> = OnceLock::new();
static THINK_4GRAM_MIN_RATIO: OnceLock<f32> = OnceLock::new();
static THINK_SOFT_CLOSE_FRAC: OnceLock<f32> = OnceLock::new();

pub fn parse_env_usize(raw: Option<&str>, default: usize, min_val: usize) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(default)
        .max(min_val)
}

pub fn parse_env_ratio(raw: Option<&str>, default: f32) -> f32 {
    match raw.and_then(|s| s.trim().parse::<f32>().ok()) {
        Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
        _ => default,
    }
}

pub fn parse_think_soft_close_frac(raw: Option<&str>) -> f32 {
    parse_env_ratio(raw, 0.0)
}

/// Returns `RADIANCE_THINK_SOFT_CLOSE_FRAC` clamped to `[0.0, 1.0]` (`0.0` = disabled).
#[no_mangle]
pub extern "C" fn rad_rust_sampler_think_soft_close_frac() -> f32 {
    *THINK_SOFT_CLOSE_FRAC.get_or_init(|| {
        let v = std::env::var("RADIANCE_THINK_SOFT_CLOSE_FRAC")
            .ok()
            .or_else(|| std::env::var("AFF_THINK_SOFT_CLOSE_FRAC").ok());
        parse_think_soft_close_frac(v.as_deref())
    })
}

pub fn is_think_boundary_piece(bytes: &[u8]) -> bool {
    bytes.contains(&b'\n')
}

/// Returns whether a vocab token's decoded bytes contain a newline boundary for soft-close.
///
/// # Safety
/// `ptr` must be valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_is_think_boundary_piece(
    ptr: *const u8,
    len: usize,
) -> bool {
    if ptr.is_null() || len == 0 {
        return false;
    }
    is_think_boundary_piece(slice::from_raw_parts(ptr, len))
}

#[inline]
fn env_bool_flag(cell: &OnceLock<bool>, name: &str, alt: &str, default: bool) -> bool {
    *cell.get_or_init(|| {
        let val = std::env::var(name).ok().or_else(|| std::env::var(alt).ok());
        match val {
            Some(v) => {
                let s = v.trim();
                if default {
                    !(s == "0" || s.eq_ignore_ascii_case("false"))
                } else {
                    s == "1" || s.eq_ignore_ascii_case("true")
                }
            }
            None => default,
        }
    })
}

/// Returns whether `RADIANCE_DRY_GEN_ONLY` / `AFF_DRY_GEN_ONLY` is active.
#[no_mangle]
pub extern "C" fn rad_rust_sampler_dry_gen_only() -> bool {
    env_bool_flag(&DRY_GEN_ONLY, "RADIANCE_DRY_GEN_ONLY", "AFF_DRY_GEN_ONLY", false)
}

/// Returns whether `RADIANCE_DRY_RESET_ON_THINK_CLOSE` / `AFF_DRY_RESET_ON_THINK_CLOSE` is active.
#[no_mangle]
pub extern "C" fn rad_rust_sampler_dry_reset_on_think_close() -> bool {
    env_bool_flag(
        &DRY_RESET_THINK,
        "RADIANCE_DRY_RESET_ON_THINK_CLOSE",
        "AFF_DRY_RESET_ON_THINK_CLOSE",
        true,
    )
}

/// Returns whether `RADIANCE_DRY_SKIP_CONSTRAINED` / `AFF_DRY_SKIP_CONSTRAINED` is active.
/// When enabled, grammar-constrained spans (`<tool_call>`, JSON schemas) skip DRY and
/// repetition/frequency/presence penalties so paths, patches, and identifiers stay intact.
#[no_mangle]
pub extern "C" fn rad_rust_sampler_dry_skip_constrained() -> bool {
    env_bool_flag(
        &DRY_SKIP_CONSTRAINED,
        "RADIANCE_DRY_SKIP_CONSTRAINED",
        "AFF_DRY_SKIP_CONSTRAINED",
        false,
    )
}

/// Returns whether `RADIANCE_DRY_SKIP_THINK` / `AFF_DRY_SKIP_THINK` is active.
/// When enabled, DRY is skipped inside `<think>...</think>` blocks (guarded instead by
/// `ThinkFreeze` and `thinking_token_budget` soft-close) so repeated register/code tuples
/// are not exponentially penalized mid-derivation.
#[no_mangle]
pub extern "C" fn rad_rust_sampler_dry_skip_think() -> bool {
    env_bool_flag(
        &DRY_SKIP_THINK,
        "RADIANCE_DRY_SKIP_THINK",
        "AFF_DRY_SKIP_THINK",
        false,
    )
}

/// Returns whether `RADIANCE_PEN_SKIP_THINK` / `AFF_PEN_SKIP_THINK` is active.
/// When enabled, repetition/frequency/presence penalties are skipped inside
/// `<think>...</think>` blocks for clean A/B testing of reasoning decisiveness.
#[no_mangle]
pub extern "C" fn rad_rust_sampler_pen_skip_think() -> bool {
    env_bool_flag(
        &PEN_SKIP_THINK,
        "RADIANCE_PEN_SKIP_THINK",
        "AFF_PEN_SKIP_THINK",
        false,
    )
}

/// Parameters for detecting degenerate repetition / novelty collapse inside reasoning blocks.
#[derive(Clone, Copy, Debug)]
pub struct ThinkFreezeParams {
    pub enabled: bool,
    pub min_tokens: usize,
    pub window: usize,
    pub distinct_max: usize,
    pub short_loop_span: usize,
    pub short_loop_repeats: usize,
    pub short_loop_window: usize,
    pub novelty_window: usize,
    pub novelty_min_ratio: f32,
    pub novelty_min_tokens: usize,
    pub hesitation_max_4gram_repeat: usize,
    pub hesitation_min_tokens: usize,
    pub hesitation_4gram_min_ratio: f32,
}

impl Default for ThinkFreezeParams {
    fn default() -> Self {
        let enabled = env_bool_flag(
            &THINK_FREEZE_ON,
            "RADIANCE_THINK_FREEZE_BREAKER",
            "AFF_THINK_FREEZE_BREAKER",
            true,
        );
        let distinct_max = *THINK_FREEZE_DIST.get_or_init(|| {
            let v = std::env::var("RADIANCE_THINK_FREEZE_DISTINCT")
                .ok()
                .or_else(|| std::env::var("AFF_THINK_FREEZE_DISTINCT").ok());
            parse_env_usize(v.as_deref(), 56, 1)
        });
        let min_tokens = *THINK_FREEZE_MIN_TOK.get_or_init(|| {
            let v = std::env::var("RADIANCE_THINK_FREEZE_MIN_TOK")
                .ok()
                .or_else(|| std::env::var("AFF_THINK_FREEZE_MIN_TOK").ok());
            parse_env_usize(v.as_deref(), 512, 1)
        });
        let window = *THINK_FREEZE_WINDOW.get_or_init(|| {
            let v = std::env::var("RADIANCE_THINK_FREEZE_WINDOW")
                .ok()
                .or_else(|| std::env::var("AFF_THINK_FREEZE_WINDOW").ok());
            parse_env_usize(v.as_deref(), 256, 1)
        });
        let novelty_min_tokens = *THINK_NOVELTY_MIN_TOK.get_or_init(|| {
            let v = std::env::var("RADIANCE_THINK_NOVELTY_MIN_TOK")
                .ok()
                .or_else(|| std::env::var("AFF_THINK_NOVELTY_MIN_TOK").ok());
            parse_env_usize(v.as_deref(), 1024, 1)
        });
        let novelty_min_ratio = *THINK_NOVELTY_RATIO.get_or_init(|| {
            let v = std::env::var("RADIANCE_THINK_NOVELTY_RATIO")
                .ok()
                .or_else(|| std::env::var("AFF_THINK_NOVELTY_RATIO").ok());
            parse_env_ratio(v.as_deref(), 0.28)
        });
        let hesitation_max_4gram_repeat = *THINK_HESITATION_MAX_NGRAM_REPEAT.get_or_init(|| {
            let v = std::env::var("RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT")
                .ok()
                .or_else(|| std::env::var("AFF_THINK_HESITATION_MAX_NGRAM_REPEAT").ok());
            parse_env_usize(v.as_deref(), 0, 0)
        });
        let hesitation_min_tokens = *THINK_HESITATION_MIN_TOK.get_or_init(|| {
            let v = std::env::var("RADIANCE_THINK_HESITATION_MIN_TOK")
                .ok()
                .or_else(|| std::env::var("AFF_THINK_HESITATION_MIN_TOK").ok());
            parse_env_usize(v.as_deref(), 384, 4)
        });
        let hesitation_4gram_min_ratio = *THINK_4GRAM_MIN_RATIO.get_or_init(|| {
            let v = std::env::var("RADIANCE_THINK_4GRAM_MIN_RATIO")
                .ok()
                .or_else(|| std::env::var("AFF_THINK_4GRAM_MIN_RATIO").ok());
            parse_env_ratio(v.as_deref(), 0.0)
        });
        Self {
            enabled,
            min_tokens,
            window,
            distinct_max,
            short_loop_span: 16,
            short_loop_repeats: 3,
            short_loop_window: 1024,
            novelty_window: 512,
            novelty_min_ratio,
            novelty_min_tokens,
            hesitation_max_4gram_repeat,
            hesitation_min_tokens,
            hesitation_4gram_min_ratio,
        }
    }
}

/// Detects periodic short loops, low distinct-token collapse, low lexical novelty,
/// or opt-in 4-gram hesitation loops in `<think>` body tokens.
pub fn think_freeze_tripped(body: &[i32], p: &ThinkFreezeParams) -> bool {
    if !p.enabled || body.is_empty() {
        return false;
    }
    let n = body.len();
    // 1. Short periodic loop detector (`short_loop`: period 1..=16 repeating at the tail).
    let loop_tail = &body[n.saturating_sub(p.short_loop_window)..];
    let ln = loop_tail.len();
    if ln >= 48 && p.short_loop_repeats >= 2 {
        let max_per = p.short_loop_span.min(ln / p.short_loop_repeats);
        for per in 1..=max_per {
            let need = (per * p.short_loop_repeats).max(if per <= 4 { 24 } else { per * p.short_loop_repeats });
            if ln < need {
                continue;
            }
            let win = &loop_tail[ln - need..];
            let pat = &win[need - per..];
            if win.chunks_exact(per).all(|c| c == pat) && win.len() % per == 0 {
                return true;
            }
        }
    }
    // 2. Distinct collapse over trailing window (`FREEZE_DISTINCT=56`).
    if n >= p.min_tokens && p.window > 0 {
        let w = &body[n - p.window.min(n)..];
        let mut uniq: HashSet<i32> = HashSet::with_capacity(p.distinct_max + 8);
        for &tok in w {
            uniq.insert(tok);
            if uniq.len() > p.distinct_max {
                break;
            }
        }
        if uniq.len() <= p.distinct_max {
            return true;
        }
    }
    // 3. Low novelty (`short_low_novelty`).
    if n >= p.novelty_min_tokens && p.novelty_window > 0 && p.novelty_min_ratio > 0.0 {
        let w = &body[n - p.novelty_window.min(n)..];
        let mut uniq: HashSet<i32> = HashSet::with_capacity(w.len() / 2);
        for &tok in w {
            uniq.insert(tok);
        }
        if (uniq.len() as f32) / (w.len() as f32) < p.novelty_min_ratio {
            return true;
        }
    }
    // 4. Opt-in 4-gram hesitation-loop detector (default off: hesitation_max_4gram_repeat == 0).
    // Gated by hesitation_min_tokens (default 384) so short math/logic derivations are never cut.
    if p.hesitation_max_4gram_repeat > 0 && n >= p.hesitation_min_tokens.max(4) && p.window >= 4 {
        let w = &body[n - p.window.min(n)..];
        if w.len() >= 4 {
            let total = w.len() - 3;
            let mut counts: HashMap<[i32; 4], usize> = HashMap::with_capacity(total);
            for g in w.windows(4) {
                let key = [g[0], g[1], g[2], g[3]];
                // Skip uniform padding runs (e.g. repeated whitespace/newline tokens).
                if key[0] == key[1] && key[1] == key[2] && key[2] == key[3] {
                    continue;
                }
                let c = counts.entry(key).or_insert(0);
                *c += 1;
                if *c >= p.hesitation_max_4gram_repeat {
                    return true;
                }
            }
            if n >= p.min_tokens && p.hesitation_4gram_min_ratio > 0.0 && !counts.is_empty() {
                let unique_ratio = (counts.len() as f32) / (total as f32);
                if unique_ratio < p.hesitation_4gram_min_ratio {
                    return true;
                }
            }
        }
    }
    false
}

/// C ABI wrapper for `think_freeze_tripped` over committed reasoning body tokens.
///
/// # Safety
/// `toks` must be valid for `n` `i32` reads when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_think_freeze(toks: *const i32, n: i64) -> bool {
    if toks.is_null() || n <= 0 {
        return false;
    }
    let slice = slice::from_raw_parts(toks, n as usize);
    think_freeze_tripped(slice, &ThinkFreezeParams::default())
}

pub const RAD_SP_GREEDY: i32 = 1 << 0;
pub const RAD_SP_PENALTY: i32 = 1 << 1;
pub const RAD_SP_MASK: i32 = 1 << 2;
pub const RAD_SP_XTC: i32 = 1 << 3;
pub const RAD_SP_DRY: i32 = 1 << 4;
pub const RAD_SP_LOGPROBS: i32 = 1 << 5;

pub const RAD_MAX_LOGPROBS: usize = 20;
pub const K_LP_K: usize = RAD_MAX_LOGPROBS + 1;
pub const K_DRY_MAX_BREAKERS: usize = 16;
pub const RAD_SCHED_MAX_SPEC: usize = 64;

pub const RAD_SAMPLE_KEY_PICK: u64 = 0x0;
pub const RAD_SAMPLE_KEY_XTC: u64 = 0x5854_4311;
pub const RAD_RNG_PICK: u32 = 0;
pub const RAD_RNG_XTC: u32 = 1;

pub const RAD_MTP_COUPLE_MAX_ROUNDS: i32 = 15;
pub const RAD_MTP_COUPLE_MAX_RHEO_M: i32 = 7;

const K_LAZY_NO_TRIGGER: &str =
    "a lazy grammar needs at least one word or token trigger; without one it never constrains";

/// Per-sequence device sampling row matching `RadSampleParams` in `abi/rad_sample.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RadRustSampleParams {
    pub seed: u64,
    pub pos: u64,
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub rep_penalty: f32,
    pub freq_penalty: f32,
    pub pres_penalty: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub top_k: i32,
    pub penalty_last_n: i32,
    pub dry_allowed_length: i32,
    pub dry_penalty_last_n: i32,
    pub hist_off: i32,
    pub hist_len: i32,
    pub mask_row: i32,
    pub flags: i32,
    pub dry_rep_limit: i32,
}

/// Wire layout matching `RadMtpCoupleDraw` in `abi/rad_spechub.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RadRustMtpCoupleDraw {
    pub seed: u64,
    pub base: u64,
    pub seq: u64,
    pub card: i32,
    pub mode: u32,
}

/// Wire layout matching `RadMtpCoupleState` in `abi/rad_spechub.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RadRustMtpCoupleState {
    pub draw: RadRustMtpCoupleDraw,
    pub pos: u64,
    pub status: i32,
    pub round: i32,
    pub x: i32,
    pub count: i32,
    pub ids: [i32; 8],
    pub q: [f64; 8],
    pub nkids: i32,
    pub scheme: i32,
    pub blk: i32,
    pub pad_: i32,
}

/// Grammar trigger passed from C++ to trigger resolution / admission check.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustSamplerTrigger {
    pub trigger_type: i32,
    pub value: *const u8,
    pub value_len: usize,
}

/// Admission inputs matching `SamplingParams` + `Sampler` capabilities.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustSamplerAdmitSpec {
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub rep_penalty: f32,
    pub freq_penalty: f32,
    pub pres_penalty: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub top_k: i32,
    pub penalty_last_n: i32,
    pub dry_allowed_length: i32,
    pub dry_penalty_last_n: i32,
    pub ngram_ban_n: i32,
    pub ngram_window: i32,
    pub n_probs: i32,
    pub thinking_budget: i32,
    pub dry_breakers_count: usize,
    pub has_grammar: bool,
    pub grammar_lazy: bool,
    pub temp_last: bool,
    pub max_candidates: i64,
    pub vocab_parallel: bool,
    pub has_vocab: bool,
    pub has_op_logprobs: bool,
    pub has_op_argmax: bool,
    pub has_op_temp: bool,
    pub has_op_pick: bool,
    pub has_op_topk: bool,
    pub has_op_topp: bool,
    pub has_op_minp: bool,
    pub has_op_typical: bool,
    pub has_op_xtc: bool,
    pub has_op_temp_late: bool,
    pub has_op_dry: bool,
    pub has_op_ngram_ban: bool,
    pub has_op_mask: bool,
    pub has_op_penalties: bool,
    pub triggers: *const RadRustSamplerTrigger,
    pub n_triggers: usize,
}

/// Summary of stage flags scanned across `cur_stage_[0..n_seq_]` in `Sampler::run`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RadRustSamplerRunFlags {
    pub any_mask: bool,
    pub any_greedy: bool,
    pub any_chain: bool,
    pub any_penalty: bool,
    pub any_dry: bool,
    pub any_xtc: bool,
    pub any_topp: bool,
    pub any_minp: bool,
    pub any_typ: bool,
    pub any_temp: bool,
}

/// Emitted token logprobs matching `rad::TokenLogprobs` in `core/rad_core.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustTokenLogprobs {
    pub token: i32,
    pub logprob: f32,
    pub n_top: i32,
    pub top_id: [i32; RAD_MAX_LOGPROBS],
    pub top_lp: [f32; RAD_MAX_LOGPROBS],
}

impl Default for RadRustTokenLogprobs {
    fn default() -> Self {
        Self {
            token: -1,
            logprob: 0.0,
            n_top: 0,
            top_id: [0; RAD_MAX_LOGPROBS],
            top_lp: [0.0; RAD_MAX_LOGPROBS],
        }
    }
}

pub type RadRustSamplerTokenizeFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        text: *const u8,
        len: usize,
        out_n: *mut usize,
        out_first: *mut i32,
    ) -> i32,
>;
pub type RadRustSamplerEmitWordFn =
    Option<unsafe extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize)>;
pub type RadRustSamplerEmitTokFn = Option<unsafe extern "C" fn(ctx: *mut c_void, tok: i32)>;
pub type RadRustSamplerDryRepLimitFn =
    Option<unsafe extern "C" fn(ctx: *const c_void, window: *const i32, n: i32) -> i32>;
pub type RadRustSamplerDryIsSingleFn =
    Option<unsafe extern "C" fn(ctx: *const c_void, tok: i32) -> bool>;

/// Inputs to stage one row in `Sampler::build_step`.
#[repr(C)]
pub struct RadRustSamplerStageRowIn {
    pub row: i64,
    pub seed: u64,
    pub n_out: i64,
    pub dk: i32,
    pub vocab_off: i64,
    pub n_vocab_local: i64,
    pub max_hist: i64,
    pub mask_words: i64,
    pub vocab_parallel: bool,
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub rep_penalty: f32,
    pub freq_penalty: f32,
    pub pres_penalty: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub top_k: i32,
    pub penalty_last_n: i32,
    pub dry_allowed_length: i32,
    pub dry_penalty_last_n: i32,
    pub ngram_ban_n: i32,
    pub ngram_window: i32,
    pub n_probs: i32,
    pub greedy: bool,
    pub temp_last: bool,
    pub pen: bool,
    pub dry: bool,
    pub ngram: bool,
    pub prompt: *const i32,
    pub n_prompt: i64,
    pub output: *const i32,
    pub anc: *const i32,
    pub ngram_whitelist: *const i32,
    pub ngram_wl_len: usize,
    pub brk_ctx: *const c_void,
    pub brk_singles: *const u32,
    pub brk_singles_len: usize,
    pub rep_limit_cb: RadRustSamplerDryRepLimitFn,
    pub is_single_cb: RadRustSamplerDryIsSingleFn,
    pub dry_floor: i64,
}

/// Output flags updated by staging a single row.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RadRustSamplerStageRowOut {
    pub any_brk: bool,
    pub any_late: bool,
    pub any_ngram: bool,
    pub any_ngram_wl: bool,
    pub lp_temp: f32,
}

fn write_err(err_buf: *mut u8, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let max_copy = err_cap - 1;
    let mut n = bytes.len().min(max_copy);
    while n > 0 && (bytes[n - 1] & 0xC0) == 0x80 && !std::str::from_utf8(&bytes[..n]).is_ok() {
        n -= 1;
    }
    if !std::str::from_utf8(&bytes[..n]).is_ok() {
        while n > 0 && !std::str::from_utf8(&bytes[..n]).is_ok() {
            n -= 1;
        }
    }
    // SAFETY: `err_buf` is valid for `err_cap` bytes; `n < err_cap`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf, n);
        *err_buf.add(n) = 0;
    }
}

/// Computes the step staging row capacity bounded by `max_tok`.
pub fn rows_for(max_seqs: i64, max_spec: i32, max_tok: i64) -> i64 {
    let want = max_seqs.saturating_mul((max_spec as i64) + 1);
    if max_tok <= 0 {
        want
    } else {
        want.min(max_tok.max(max_seqs))
    }
}

/// Copies and bit-shifts `mask_full` into this rank's `dst` bitmask shard.
pub fn shard_mask(
    mask_full: &[u32],
    vocab_off: i64,
    n_vocab: i64,
    n_vocab_local: i64,
    dst: &mut [u32],
) {
    dst.fill(0);
    let mask_words = dst.len() as i64;
    let full = mask_full.len() as i64;
    if vocab_off < 0 || mask_words <= 0 || full <= 0 {
        return;
    }
    if (vocab_off & 31) == 0 {
        let w0 = vocab_off >> 5;
        let n = mask_words.min(full - w0);
        if n > 0 {
            let nu = n as usize;
            let w0u = w0 as usize;
            dst[..nu].copy_from_slice(&mask_full[w0u..w0u + nu]);
        }
        return;
    }
    let w0 = vocab_off >> 5;
    let sh = (vocab_off & 31) as u32;
    let have = full - w0;
    let local = n_vocab_local.min(n_vocab - vocab_off);
    if have <= 0 || local <= 0 {
        return;
    }
    let words = mask_words.min(have);
    let w0u = w0 as usize;
    let full_u = full as usize;
    for i in 0..(words as usize) {
        let hi = if w0u + i + 1 < full_u {
            mask_full[w0u + i + 1]
        } else {
            0
        };
        dst[i] = (mask_full[w0u + i] >> sh) | (hi << (32 - sh));
    }
    if local < words * 32 {
        if (local & 31) != 0 {
            dst[(local >> 5) as usize] &= (1u32 << (local & 31) as u32) - 1;
        }
        let start = ((local + 31) >> 5) as usize;
        for slot in &mut dst[start..words as usize] {
            *slot = 0;
        }
    }
}

/// True when any repetition/frequency/presence penalty is active.
#[inline]
pub fn penalties_on(penalty_last_n: i32, rep: f32, freq: f32, pres: f32) -> bool {
    penalty_last_n != 0 && (rep != 1.0 || freq != 0.0 || pres != 0.0)
}

/// True when DRY penalty is active.
#[inline]
pub fn dry_on(multiplier: f32, base: f32, penalty_last_n: i32) -> bool {
    multiplier > 0.0 && base >= 1.0 && penalty_last_n != 0
}

/// True when windowed no-repeat-ngram ban is active.
#[inline]
pub fn ngram_ban_on(ngram_ban_n: i32) -> bool {
    ngram_ban_n > 0
}

/// Validates and resolves grammar triggers using a caller-provided tokenizer closure.
pub fn resolve_triggers<F>(
    triggers: &[(i32, &[u8])],
    mut tokenize: F,
) -> Result<(Vec<String>, Vec<i32>), (i32, String)>
where
    F: FnMut(&[u8]) -> Result<(usize, i32), i32>,
{
    let mut words = Vec::new();
    let mut tokens = Vec::new();
    for &(ttype, raw) in triggers {
        if raw.is_empty() {
            continue;
        }
        let val = String::from_utf8_lossy(raw);
        match ttype {
            0 | 1 => {
                let (n, first) = tokenize(raw).map_err(|st| {
                    (
                        st,
                        format!("grammar trigger '{val}' could not be tokenised"),
                    )
                })?;
                if n == 1 {
                    tokens.push(first);
                } else if ttype == 0 {
                    return Err((
                        RAD_E_INVAL,
                        format!(
                            "grammar trigger token '{val}' is not a single token in this vocabulary"
                        ),
                    ));
                } else {
                    words.push(val.into_owned());
                }
            }
            2 | 3 => {
                return Err((
                    RAD_E_UNSUPPORTED,
                    format!(
                        "this chat template triggers its tool-call grammar on the regular expression '{val}'; only word and token triggers are supported"
                    ),
                ));
            }
            other => {
                return Err((
                    RAD_E_INVAL,
                    format!("unknown grammar trigger type {other}"),
                ));
            }
        }
    }
    Ok((words, tokens))
}

/// Validates request parameters, kernel availability, and grammar triggers.
pub fn check_request<F>(spec: &RadRustSamplerAdmitSpec, tokenize: F) -> Result<(), (i32, String)>
where
    F: FnMut(&[u8]) -> Result<(usize, i32), i32>,
{
    let err_inval = |msg: &str| Err((RAD_E_INVAL, msg.to_string()));
    if spec.top_k < 0 {
        return err_inval("top_k is negative");
    }
    if !(spec.top_p > 0.0 && spec.top_p <= 1.0) {
        return err_inval("top_p is outside (0,1]");
    }
    if !(spec.min_p >= 0.0 && spec.min_p <= 1.0) {
        return err_inval("min_p is outside [0,1]");
    }
    if !(spec.typical_p > 0.0 && spec.typical_p <= 1.0) {
        return err_inval("typical_p is outside (0,1]");
    }
    if !(spec.temp >= 0.0) {
        return err_inval("temperature must be >= 0");
    }
    if !(spec.xtc_probability >= 0.0 && spec.xtc_probability <= 1.0) {
        return err_inval("xtc_probability is outside [0,1]");
    }
    if !(spec.xtc_threshold >= 0.0 && spec.xtc_threshold <= 1.0) {
        return err_inval("xtc_threshold is outside [0,1]");
    }
    if (spec.top_k as i64) > spec.max_candidates {
        return Err((
            RAD_E_INVAL,
            format!(
                "top_k {} is wider than the sampler's candidate width of {} tokens",
                spec.top_k, spec.max_candidates
            ),
        ));
    }
    let pen = penalties_on(
        spec.penalty_last_n,
        spec.rep_penalty,
        spec.freq_penalty,
        spec.pres_penalty,
    );
    if pen && !(spec.rep_penalty > 0.0) {
        return err_inval("rep_penalty must be > 0");
    }
    let dry = dry_on(spec.dry_multiplier, spec.dry_base, spec.dry_penalty_last_n);
    if dry && spec.dry_allowed_length < 1 {
        return err_inval("dry_allowed_length must be >= 1");
    }
    if spec.ngram_ban_n < 0 {
        return err_inval("ngram_ban_n is negative");
    }
    if spec.ngram_window < 0 {
        return err_inval("ngram_window is negative (0 searches the whole history)");
    }
    if spec.n_probs > RAD_MAX_LOGPROBS as i32 {
        return Err((
            RAD_E_INVAL,
            format!(
                "at most {} logprobs alternatives may be asked for",
                RAD_MAX_LOGPROBS
            ),
        ));
    }
    if dry && spec.dry_breakers_count > K_DRY_MAX_BREAKERS {
        return Err((
            RAD_E_INVAL,
            format!(
                "dry_sequence_breakers has {} entries; at most {} are accepted",
                spec.dry_breakers_count, K_DRY_MAX_BREAKERS
            ),
        ));
    }

    let greedy = spec.top_k == 1 || spec.temp <= 0.0;
    let lp = spec.n_probs >= 0;
    let greedy_chain = greedy && (spec.vocab_parallel || lp);
    let checks: [(bool, bool, &str); 14] = [
        (lp, spec.has_op_logprobs, "sample_logprobs"),
        (greedy && !greedy_chain, spec.has_op_argmax, "sample_argmax"),
        (!greedy || greedy_chain, spec.has_op_temp, "sample_temp"),
        (!greedy || greedy_chain, spec.has_op_pick, "sample_pick"),
        (!greedy || greedy_chain, spec.has_op_topk, "sample_topk"),
        (spec.top_p < 1.0, spec.has_op_topp, "sample_topp"),
        (spec.min_p > 0.0, spec.has_op_minp, "sample_minp"),
        (spec.typical_p < 1.0, spec.has_op_typical, "sample_typical"),
        (spec.xtc_probability > 0.0, spec.has_op_xtc, "sample_xtc"),
        (
            !greedy && spec.temp_last,
            spec.has_op_temp_late,
            "sample_temp (over the candidates, for temperature last)",
        ),
        (dry, spec.has_op_dry, "sample_dry"),
        (
            ngram_ban_on(spec.ngram_ban_n),
            spec.has_op_ngram_ban,
            "sample_ngram_ban",
        ),
        (
            spec.has_grammar || spec.thinking_budget >= 0,
            spec.has_op_mask,
            "sample_mask",
        ),
        (pen, spec.has_op_penalties, "sample_penalties"),
    ];
    for (wanted, present, name) in checks {
        if wanted && !present {
            return Err((
                RAD_E_NOKERNEL,
                format!("no kernel resolved for '{name}'"),
            ));
        }
    }

    if spec.has_grammar && !spec.has_vocab {
        return Err((
            RAD_E_STATE,
            "a grammar was requested before the vocabulary was attached".to_string(),
        ));
    }

    if spec.has_grammar && (spec.grammar_lazy || spec.n_triggers > 0) {
        let slice = if spec.n_triggers > 0 && !spec.triggers.is_null() {
            // SAFETY: caller guarantees `triggers` is valid for `n_triggers`.
            unsafe { slice::from_raw_parts(spec.triggers, spec.n_triggers) }
        } else {
            &[]
        };
        let mut pairs = Vec::with_capacity(slice.len());
        for t in slice {
            let bytes = if t.value_len > 0 && !t.value.is_null() {
                // SAFETY: caller guarantees `t.value` is valid for `t.value_len`.
                unsafe { slice::from_raw_parts(t.value, t.value_len) }
            } else {
                &[]
            };
            pairs.push((t.trigger_type, bytes));
        }
        let (words, tokens) = resolve_triggers(&pairs, tokenize)?;
        if spec.grammar_lazy && words.is_empty() && tokens.is_empty() {
            return Err((RAD_E_INVAL, K_LAZY_NO_TRIGGER.to_string()));
        }
    }

    Ok(())
}

/// Initializes a staging array of greedy `RadRustSampleParams` rows.
pub fn init_greedy_stage(out: &mut [RadRustSampleParams], vocab_parallel: bool) {
    let flags = if vocab_parallel { 0 } else { RAD_SP_GREEDY };
    for p in out.iter_mut() {
        *p = RadRustSampleParams {
            top_k: 1,
            mask_row: -1,
            flags,
            ..Default::default()
        };
    }
}

/// Scans staged `RadRustSampleParams` rows to determine which stages must run.
pub fn scan_run_flags(params: &[RadRustSampleParams]) -> RadRustSamplerRunFlags {
    let mut f = RadRustSamplerRunFlags::default();
    for p in params {
        f.any_mask |= (p.flags & RAD_SP_MASK) != 0;
        f.any_penalty |= (p.flags & RAD_SP_PENALTY) != 0;
        f.any_dry |= (p.flags & RAD_SP_DRY) != 0;
        if (p.flags & RAD_SP_GREEDY) != 0 {
            f.any_greedy = true;
        } else {
            f.any_chain = true;
            f.any_temp |= p.temp > 0.0 && p.temp != 1.0;
            if p.top_k != 1 {
                f.any_topp |= p.top_p > 0.0 && p.top_p < 1.0;
                f.any_minp |= p.min_p > 0.0;
                f.any_typ |= p.typical_p > 0.0 && p.typical_p < 1.0;
                f.any_xtc |= (p.flags & RAD_SP_XTC) != 0;
            }
        }
    }
    f
}

/// Forces `row`'s mask to `close` when admitted by any active grammar mask.
pub fn force_close(
    p: &mut RadRustSampleParams,
    row: i64,
    close: i32,
    vocab_off: i64,
    n_vocab_local: i64,
    vocab_parallel: bool,
    mask_full: &[u32],
    dst: &mut [u32],
) {
    let at = (close as i64) - vocab_off;
    let local = at >= 0 && at < n_vocab_local;
    if (p.flags & RAD_SP_MASK) != 0 {
        let admitted = if vocab_parallel {
            close >= 0
                && (close as i64) < (mask_full.len() as i64) * 32
                && ((mask_full[(close >> 5) as usize] >> (close as u32 & 31)) & 1) != 0
        } else {
            local && ((dst[(at >> 5) as usize] >> (at as u32 & 31)) & 1) != 0
        };
        if !admitted {
            return;
        }
    }
    dst.fill(0);
    if local {
        dst[(at >> 5) as usize] |= 1u32 << (at as u32 & 31);
    }
    p.mask_row = row as i32;
    p.flags |= RAD_SP_MASK;
}

/// Clears `ids` from `row`'s bitmask, initializing to all-ones if unmasked.
pub fn suppress(
    p: &mut RadRustSampleParams,
    row: i64,
    ids: &[i32],
    vocab_off: i64,
    n_vocab_local: i64,
    dst: &mut [u32],
) {
    if (p.flags & RAD_SP_MASK) == 0 {
        dst.fill(0xffff_ffff);
        p.mask_row = row as i32;
        p.flags |= RAD_SP_MASK;
    }
    for &id in ids {
        let at = (id as i64) - vocab_off;
        if at >= 0 && at < n_vocab_local {
            dst[(at >> 5) as usize] &= !(1u32 << (at as u32 & 31));
        }
    }
}

/// Validates that `s` could have been produced by the coupling proposer.
pub fn mtp_couple_state_valid(s: &RadRustMtpCoupleState, vocab: i64) -> bool {
    if s.status != 1
        || s.draw.mode != 1
        || s.count < 1
        || s.count > 8
        || s.round < 1
        || s.round > RAD_MTP_COUPLE_MAX_ROUNDS
    {
        return false;
    }
    let mut sum = 0.0f64;
    let mut has_x = false;
    for i in 0..8usize {
        if (i as i32) >= s.count {
            if s.ids[i] != -1 || s.q[i] != 0.0 {
                return false;
            }
            continue;
        }
        if s.ids[i] < 0
            || (s.ids[i] as i64) >= vocab
            || !s.q[i].is_finite()
            || !(s.q[i] > 0.0)
            || s.q[i] > 1.0
        {
            return false;
        }
        for j in 0..i {
            if s.ids[j] == s.ids[i] {
                return false;
            }
        }
        sum += s.q[i];
        has_x |= s.ids[i] == s.x;
    }
    if s.nkids < 0 || s.nkids > s.count || (s.nkids >= 2 && s.ids[0] != s.x) {
        return false;
    }
    if s.scheme < 0
        || s.scheme > RAD_MTP_COUPLE_MAX_RHEO_M + 1
        || (s.scheme != 0 && s.nkids >= 1 && s.ids[0] != s.x)
    {
        return false;
    }
    has_x && (sum - 1.0) <= 1e-12 && (1.0 - sum) <= 1e-12
}

/// Checks whether a coupled state `c` binds draft index `k` at committed output `n_out`.
pub fn mtp_couple_binds(
    c: &RadRustMtpCoupleState,
    seq: u64,
    seed: u64,
    n_out: u64,
    k: i32,
    draft_x: i32,
    vocab: i64,
) -> bool {
    let round = k + 1;
    let verify_pos = n_out + if round > 0 { (round - 1) as u64 } else { 0 };
    c.status == 1
        && c.draw.seq == seq
        && c.draw.seed == seed
        && c.round == round
        && c.pos == verify_pos
        && c.x == draft_x
        && mtp_couple_state_valid(c, vocab)
}

/// Merges `W` ranks' `sample_logprobs` summaries (`W * (2 + 2*k)` floats) into `log_z` and top `cap` pairs.
pub fn merge_logprob_rows(
    st: &[f32],
    w_ranks: i32,
    k: i32,
    ids: &mut [i32],
    vals: &mut [f32],
) -> (f64, i32) {
    let width = 2usize + 2 * (k as usize);
    let live = |r: usize| -> bool {
        let base = r * width;
        let m = st[base];
        let z = st[base + 1];
        m.is_finite() && z.is_finite() && z > 0.0
    };
    let mut mx = f64::NEG_INFINITY;
    for r in 0..(w_ranks as usize) {
        if live(r) {
            mx = mx.max(st[r * width] as f64);
        }
    }
    let mut sum = 0.0f64;
    for r in 0..(w_ranks as usize) {
        if live(r) {
            sum += (st[r * width + 1] as f64) * ((st[r * width] as f64) - mx).exp();
        }
    }
    let log_z = if sum > 0.0 {
        mx + sum.ln()
    } else {
        f64::NAN
    };

    let mut pairs: Vec<(f32, i32)> = Vec::with_capacity((w_ranks as usize) * (k as usize));
    for r in 0..(w_ranks as usize) {
        if !live(r) {
            continue;
        }
        let base = r * width;
        for j in 0..(k as usize) {
            let id = st[base + 2 + 2 * j] as i32;
            let v = st[base + 3 + 2 * j];
            if id >= 0 && v.is_finite() {
                pairs.push((v, id));
            }
        }
    }
    pairs.sort_by(|a, b| {
        if a.0 > b.0 {
            std::cmp::Ordering::Less
        } else if a.0 < b.0 {
            std::cmp::Ordering::Greater
        } else {
            a.1.cmp(&b.1)
        }
    });
    let n = ids.len().min(vals.len()).min(pairs.len());
    for j in 0..n {
        ids[j] = pairs[j].1;
        vals[j] = pairs[j].0;
    }
    (log_z, n as i32)
}

/// Computes the DRY repeat lengths using the reverse Z-algorithm over `window[0..n_rep]`.
fn dry_repeat_lengths(window: &[i32], rep_limit: i32) -> Vec<i32> {
    let n_rep = window.len();
    let mut repeat_count = vec![0i32; n_rep];
    if n_rep <= 1 {
        return repeat_count;
    }
    let rat = |i: usize| -> i32 { window[n_rep - 1 - i] };
    let last = n_rep - 1;
    let mut rt: usize = 0;
    let mut lt: usize = 0;
    for k in 1..n_rep {
        if k > rt {
            let mut n = 0usize;
            while n + k < n_rep && rat(n) == rat(n + k) {
                n += 1;
            }
            repeat_count[last - k] = (n as i32).min(rep_limit);
            if n > 0 {
                lt = k;
                rt = k + n - 1;
            }
        } else {
            let pi = k - lt;
            let right_part_len = rt - k + 1;
            if (repeat_count[last - pi] as usize) < right_part_len {
                repeat_count[last - k] = repeat_count[last - pi].min(rep_limit);
            } else {
                let mut i = rt + 1;
                while i < n_rep && rat(i) == rat(i - k) {
                    i += 1;
                }
                repeat_count[last - k] = ((i - k) as i32).min(rep_limit);
                lt = k;
                rt = i - 1;
            }
        }
    }
    repeat_count
}

/// Computes the DRY logit delta (`0.0f32 - penalty`) for a single `token`, matching `host_dry`.
pub fn dry_delta_for_token<F1, F2>(
    history: &[i32],
    multiplier: f32,
    base: f32,
    allowed_length: i32,
    penalty_last_n: i32,
    token: i32,
    mut rep_limit_fn: F1,
    mut is_single_fn: F2,
) -> f32
where
    F1: FnMut(&[i32]) -> i32,
    F2: FnMut(i32) -> bool,
{
    if multiplier == 0.0 || base < 1.0 || penalty_last_n == 0 || history.is_empty() {
        return 0.0;
    }
    let n_history = history.len() as i64;
    let effective = if penalty_last_n < 0 {
        n_history
    } else {
        penalty_last_n as i64
    };
    let n_rep = n_history.min(effective) as usize;
    if n_rep <= allowed_length as usize {
        return 0.0;
    }
    let window = &history[history.len() - n_rep..];
    let rep_limit = rep_limit_fn(window);
    if rep_limit < allowed_length {
        return 0.0;
    }
    let repeat_count = dry_repeat_lengths(window, rep_limit);
    let mut max_rep: i32 = -1;
    let rat = |i: usize| -> i32 { window[n_rep - 1 - i] };
    for i in 0..(n_rep - 1) {
        let len = repeat_count[i];
        if len < allowed_length {
            continue;
        }
        let tok = rat(n_rep - 2 - i);
        if tok == token && len > max_rep {
            max_rep = len;
        }
    }
    if max_rep < allowed_length || is_single_fn(token) {
        return 0.0;
    }
    const K_FLOAT_MAX_LOG: f32 = 88.722_84;
    let max_exponent = if base > 1.000_001 {
        (K_FLOAT_MAX_LOG / base.ln()) as i32
    } else {
        0
    };
    let mut exp_n = max_rep - allowed_length;
    if max_exponent > 0 && exp_n > max_exponent {
        exp_n = max_exponent;
    }
    0.0f32 - multiplier * base.powf(exp_n as f32)
}

/// Recovers a token's raw logit from the candidate-plane value `v` by undoing temperature, DRY, and penalties.
pub fn raw_logit<F1, F2>(
    p: &RadRustSampleParams,
    temp: f32,
    history: &[i32],
    token: i32,
    v: f32,
    rep_limit_fn: F1,
    is_single_fn: F2,
) -> f32
where
    F1: FnMut(&[i32]) -> i32,
    F2: FnMut(i32) -> bool,
{
    let mut y = (v as f64) * (temp as f64);
    if (p.flags & RAD_SP_DRY) != 0 {
        let allowed = if p.dry_allowed_length > 0 {
            p.dry_allowed_length
        } else {
            2
        };
        let last_n = if p.dry_penalty_last_n < 0 {
            -1
        } else {
            p.dry_penalty_last_n
        };
        let d = dry_delta_for_token(
            history,
            p.dry_multiplier,
            p.dry_base,
            allowed,
            last_n,
            token,
            rep_limit_fn,
            is_single_fn,
        );
        y -= d as f64;
    }
    if (p.flags & RAD_SP_PENALTY) != 0 {
        let slice = if p.penalty_last_n > 0 && history.len() > p.penalty_last_n as usize {
            &history[history.len() - p.penalty_last_n as usize..]
        } else {
            history
        };
        let count = slice.iter().filter(|&&t| t == token).count() as i64;
        if count > 0 {
            y += (count as f64) * (p.freq_penalty as f64) + (p.pres_penalty as f64);
            y = if y > 0.0 {
                y * (p.rep_penalty as f64)
            } else {
                y / (p.rep_penalty as f64)
            };
        }
    }
    y as f32
}

// ============================================================================
// Pure-host sampling primitives (PRNG, penalties, DRY, temp, top-k/p, min-p, typical, XTC, pick, argmax)
// ============================================================================

#[inline]
pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn uniform01(seed: u64, pos: u64) -> f32 {
    let z = splitmix64(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(pos));
    ((z >> 40) as u32 as f32) * (1.0f32 / 16_777_216.0f32)
}

#[inline]
pub fn rng_uniform(seed: u64, pos: u64, stream: u32) -> f32 {
    let key = match stream {
        RAD_RNG_PICK => RAD_SAMPLE_KEY_PICK,
        RAD_RNG_XTC => RAD_SAMPLE_KEY_XTC,
        other => splitmix64(other as u64),
    };
    uniform01(seed ^ key, pos)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub id: i32,
    pub logit: f32,
    pub p: f32,
}

#[derive(Debug, Clone, Default)]
pub struct CandidateSet {
    pub c: Vec<Candidate>,
    pub sorted: bool,
    pub selected: i32,
}

impl CandidateSet {
    pub fn from_logits(logits: &[f32]) -> Self {
        let c = logits
            .iter()
            .enumerate()
            .map(|(i, &logit)| Candidate {
                id: i as i32,
                logit,
                p: 0.0,
            })
            .collect();
        Self {
            c,
            sorted: false,
            selected: -1,
        }
    }

    pub fn sort_desc(&mut self) {
        if self.sorted {
            return;
        }
        self.c.sort_by(|a, b| {
            if a.logit > b.logit {
                std::cmp::Ordering::Less
            } else if a.logit < b.logit {
                std::cmp::Ordering::Greater
            } else {
                a.id.cmp(&b.id)
            }
        });
        self.sorted = true;
    }
}

pub fn host_softmax(s: &mut CandidateSet, do_sort: bool) {
    if s.c.is_empty() {
        return;
    }
    if do_sort {
        s.sort_desc();
    }
    let mut max_l = s.c[0].logit;
    if !s.sorted {
        for e in &s.c[1..] {
            max_l = max_l.max(e.logit);
        }
    }
    let mut cum = 0.0f64;
    for e in &mut s.c {
        let p = (e.logit - max_l).exp();
        e.p = p;
        cum += p as f64;
    }
    if cum <= 0.0 {
        return;
    }
    for e in &mut s.c {
        e.p = ((e.p as f64) / cum) as f32;
    }
}

fn best_index(s: &CandidateSet) -> usize {
    let mut best = 0;
    for i in 1..s.c.len() {
        if s.c[i].logit > s.c[best].logit
            || (s.c[i].logit == s.c[best].logit && s.c[i].id < s.c[best].id)
        {
            best = i;
        }
    }
    best
}

pub fn host_temp(s: &mut CandidateSet, temp: f32) {
    if s.c.is_empty() {
        return;
    }
    if temp <= 0.0 {
        let max_i = best_index(s);
        for (i, e) in s.c.iter_mut().enumerate() {
            if i != max_i {
                e.logit = f32::NEG_INFINITY;
            }
        }
        return;
    }
    for e in &mut s.c {
        e.logit /= temp;
    }
}

pub fn host_top_k(s: &mut CandidateSet, k: i32) {
    if k <= 0 {
        return;
    }
    s.sort_desc();
    if (k as usize) < s.c.len() {
        s.c.truncate(k as usize);
    }
}

pub fn host_top_p(s: &mut CandidateSet, p: f32, min_keep: usize) {
    if p >= 1.0 || !(p > 0.0) || s.c.is_empty() {
        return;
    }
    s.sort_desc();
    host_softmax(s, false);
    let mut cum = 0.0f32;
    let mut last_idx = s.c.len();
    for (i, e) in s.c.iter().enumerate() {
        cum += e.p;
        if cum >= p && i + 1 >= min_keep {
            last_idx = i + 1;
            break;
        }
    }
    s.c.truncate(last_idx);
}

pub fn host_min_p(s: &mut CandidateSet, p: f32, min_keep: usize) {
    if p <= 0.0 || s.c.is_empty() {
        return;
    }
    s.sort_desc();
    let min_logit = s.c[0].logit + p.ln();
    let mut keep = 1usize;
    while keep < s.c.len() {
        if s.c[keep].logit < min_logit && keep >= min_keep {
            break;
        }
        keep += 1;
    }
    s.c.truncate(keep);
}

pub fn host_typical(s: &mut CandidateSet, p: f32, min_keep: usize) {
    if p >= 1.0 || !(p > 0.0) || s.c.is_empty() {
        return;
    }
    host_softmax(s, true);
    let mut entropy = 0.0f32;
    for e in &s.c {
        if e.p > 0.0 {
            entropy += -e.p * e.p.ln();
        }
    }
    let shifted: Vec<f32> = s
        .c
        .iter()
        .map(|e| {
            if e.p > 0.0 {
                (-e.p.ln() - entropy).abs()
            } else {
                f32::INFINITY
            }
        })
        .collect();
    let mut idx: Vec<usize> = (0..s.c.len()).collect();
    idx.sort_by(|&a, &b| {
        if shifted[a] < shifted[b] {
            std::cmp::Ordering::Less
        } else if shifted[a] > shifted[b] {
            std::cmp::Ordering::Greater
        } else {
            s.c[a].id.cmp(&s.c[b].id)
        }
    });
    let mut cum = 0.0f32;
    let mut keep = idx.len();
    for i in 0..idx.len() {
        if !(s.c[idx[i]].p > 0.0) {
            break;
        }
        cum += s.c[idx[i]].p;
        let tie_next = i + 1 < idx.len() && shifted[idx[i + 1]] == shifted[idx[i]];
        if cum >= p && !tie_next {
            keep = i + 1;
            break;
        }
    }
    keep = keep.max(min_keep.min(idx.len()));
    let kept: Vec<Candidate> = idx[..keep].iter().map(|&i| s.c[i]).collect();
    s.c = kept;
    s.sorted = false;
    s.sort_desc();
}

pub fn host_penalties(
    s: &mut CandidateSet,
    history: &[i32],
    last_n: i32,
    rep: f32,
    freq: f32,
    pres: f32,
) {
    if last_n == 0 || (rep == 1.0 && freq == 0.0 && pres == 0.0) || history.is_empty() {
        return;
    }
    let window = if last_n < 0 {
        history.len()
    } else {
        (last_n as usize).min(history.len())
    };
    let mut count: HashMap<i32, i32> = HashMap::with_capacity(window * 2);
    for &t in &history[history.len() - window..] {
        *count.entry(t).or_insert(0) += 1;
    }
    for e in &mut s.c {
        let Some(&n) = count.get(&e.id) else {
            continue;
        };
        if e.logit <= 0.0 {
            e.logit *= rep;
        } else {
            e.logit /= rep;
        }
        e.logit -= (n as f32) * freq + if n > 0 { pres } else { 0.0 };
    }
    s.sorted = false;
}

pub fn host_dry<F1, F2>(
    s: &mut CandidateSet,
    history: &[i32],
    multiplier: f32,
    base: f32,
    allowed_length: i32,
    penalty_last_n: i32,
    mut rep_limit_fn: F1,
    mut is_single_fn: F2,
) where
    F1: FnMut(&[i32]) -> i32,
    F2: FnMut(i32) -> bool,
{
    if multiplier == 0.0 || base < 1.0 || penalty_last_n == 0 || history.is_empty() {
        return;
    }
    let n_history = history.len() as i64;
    let effective = if penalty_last_n < 0 {
        n_history
    } else {
        penalty_last_n as i64
    };
    let n_rep = n_history.min(effective) as usize;
    if n_rep <= allowed_length as usize {
        return;
    }
    let window = &history[history.len() - n_rep..];
    let rep_limit = rep_limit_fn(window);
    if rep_limit < allowed_length {
        return;
    }
    let repeat_count = dry_repeat_lengths(window, rep_limit);
    let mut max_token_repeat: HashMap<i32, i32> = HashMap::new();
    let rat = |i: usize| -> i32 { window[n_rep - 1 - i] };
    for i in 0..(n_rep - 1) {
        let len = repeat_count[i];
        if len < allowed_length {
            continue;
        }
        let tok = rat(n_rep - 2 - i);
        let entry = max_token_repeat.entry(tok).or_insert(len);
        if *entry < len {
            *entry = len;
        }
    }
    const K_FLOAT_MAX_LOG: f32 = 88.722_84;
    let max_exponent = if base > 1.000_001 {
        (K_FLOAT_MAX_LOG / base.ln()) as i32
    } else {
        0
    };
    for e in &mut s.c {
        let Some(&rep_len) = max_token_repeat.get(&e.id) else {
            continue;
        };
        if is_single_fn(e.id) {
            continue;
        }
        let mut exp_n = rep_len - allowed_length;
        if max_exponent > 0 && exp_n > max_exponent {
            exp_n = max_exponent;
        }
        e.logit -= multiplier * base.powf(exp_n as f32);
    }
    s.sorted = false;
}

pub fn host_xtc(
    s: &mut CandidateSet,
    probability: f32,
    threshold: f32,
    min_keep: usize,
    seed: u64,
    pos: u64,
) {
    if probability <= 0.0 || !(threshold > 0.0) || threshold > 0.5 || s.c.len() < 2 {
        return;
    }
    if rng_uniform(seed, pos, RAD_RNG_XTC) >= probability {
        return;
    }
    host_softmax(s, true);
    let mut pos_last = 0usize;
    for (i, e) in s.c.iter().enumerate() {
        if e.p >= threshold {
            pos_last = i;
        } else {
            break;
        }
    }
    if s.c.len() - pos_last >= min_keep && pos_last > 0 {
        s.c.drain(0..pos_last);
    }
}

pub fn host_ngram_ban(
    s: &mut CandidateSet,
    history: &[i32],
    n: i32,
    window: i32,
    whitelist: Option<&[u32]>,
) {
    if n <= 0 || history.len() < n as usize {
        return;
    }
    let len = history.len();
    let win = if window > 0 && (window as usize) < len {
        window as usize
    } else {
        len
    };
    let start = len - win;
    let end = len - (n as usize) + 1;
    if end <= start {
        return;
    }
    let plen = (n as usize) - 1;
    let p0 = len - plen;
    let mut banned = HashSet::new();
    for idx in start..end {
        if history[idx..idx + plen] == history[p0..p0 + plen] {
            banned.insert(history[idx + plen]);
        }
    }
    if let Some(wl) = whitelist {
        banned.retain(|&id| {
            if id < 0 {
                return true;
            }
            let w = (id as usize) >> 5;
            w >= wl.len() || ((wl[w] >> (id as u32 & 31)) & 1) == 0
        });
    }
    if banned.is_empty() {
        return;
    }
    s.sorted = false;
    for e in &mut s.c {
        if banned.contains(&e.id) {
            e.logit = f32::NEG_INFINITY;
        }
    }
}

pub fn host_mask(s: &mut CandidateSet, bitmask: &[u32]) {
    let n_words = bitmask.len() as i64;
    for e in &mut s.c {
        let w = (e.id as i64) >> 5;
        if w < 0 || w >= n_words || ((bitmask[w as usize] >> (e.id as u32 & 31)) & 1) == 0 {
            e.logit = f32::NEG_INFINITY;
        }
    }
    s.sorted = false;
}

pub fn host_pick(s: &mut CandidateSet, seed: u64, pos: u64) -> i32 {
    if s.c.is_empty() {
        s.selected = -1;
        return -1;
    }
    let mut max_l = f32::NEG_INFINITY;
    for e in &s.c {
        max_l = max_l.max(e.logit);
    }
    if !(max_l > f32::NEG_INFINITY) {
        s.selected = -1;
        return -1;
    }
    if s.c.len() == 1 {
        s.selected = 0;
        s.c[0].p = 1.0;
        return s.c[0].id;
    }
    let mut order: Vec<usize> = (0..s.c.len()).collect();
    order.sort_by(|&a, &b| {
        if s.c[a].logit > s.c[b].logit {
            std::cmp::Ordering::Less
        } else if s.c[a].logit < s.c[b].logit {
            std::cmp::Ordering::Greater
        } else {
            s.c[a].id.cmp(&s.c[b].id)
        }
    });
    let mut total = 0.0f64;
    for &i in &order {
        total += ((s.c[i].logit as f64) - (max_l as f64)).exp();
    }
    if !(total > 0.0) {
        s.selected = -1;
        return -1;
    }
    let want = (rng_uniform(seed, pos, RAD_RNG_PICK) as f64) * total;
    let mut acc = 0.0f64;
    let mut chosen = order[0];
    for &i in &order {
        if !(s.c[i].logit > f32::NEG_INFINITY) {
            continue;
        }
        chosen = i;
        acc += ((s.c[i].logit as f64) - (max_l as f64)).exp();
        if acc >= want {
            break;
        }
    }
    for e in &mut s.c {
        e.p = (((e.logit as f64) - (max_l as f64)).exp() / total) as f32;
    }
    s.selected = chosen as i32;
    s.c[chosen].id
}

pub fn host_argmax(logits: &[f32]) -> i32 {
    if logits.is_empty() {
        return -1;
    }
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as i32
}

// ============================================================================
// C ABI exports
// ============================================================================

#[no_mangle]
pub extern "C" fn rad_rust_sampler_rows_for(max_seqs: i64, max_spec: i32, max_tok: i64) -> i64 {
    rows_for(max_seqs, max_spec, max_tok)
}

#[no_mangle]
pub extern "C" fn rad_rust_sampler_penalties_on(
    penalty_last_n: i32,
    rep: f32,
    freq: f32,
    pres: f32,
) -> bool {
    penalties_on(penalty_last_n, rep, freq, pres)
}

#[no_mangle]
pub extern "C" fn rad_rust_sampler_dry_on(
    multiplier: f32,
    base: f32,
    penalty_last_n: i32,
) -> bool {
    dry_on(multiplier, base, penalty_last_n)
}

#[no_mangle]
pub extern "C" fn rad_rust_sampler_ngram_ban_on(ngram_ban_n: i32) -> bool {
    ngram_ban_on(ngram_ban_n)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_shard_mask(
    mask_full: *const u32,
    full_words: usize,
    vocab_off: i64,
    n_vocab: i64,
    n_vocab_local: i64,
    dst: *mut u32,
    mask_words: i64,
) {
    if dst.is_null() || mask_words <= 0 {
        return;
    }
    let dst_slice = slice::from_raw_parts_mut(dst, mask_words as usize);
    if mask_full.is_null() || full_words == 0 {
        dst_slice.fill(0);
        return;
    }
    let full_slice = slice::from_raw_parts(mask_full, full_words);
    shard_mask(full_slice, vocab_off, n_vocab, n_vocab_local, dst_slice);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_resolve_triggers(
    triggers: *const RadRustSamplerTrigger,
    n_triggers: usize,
    tokenize_cb: RadRustSamplerTokenizeFn,
    tokenize_ctx: *mut c_void,
    emit_word: RadRustSamplerEmitWordFn,
    emit_tok: RadRustSamplerEmitTokFn,
    emit_ctx: *mut c_void,
    err_buf: *mut u8,
    err_cap: usize,
) -> i32 {
    let slice = if n_triggers > 0 && !triggers.is_null() {
        slice::from_raw_parts(triggers, n_triggers)
    } else {
        &[]
    };
    let mut pairs = Vec::with_capacity(slice.len());
    for t in slice {
        let bytes = if t.value_len > 0 && !t.value.is_null() {
            slice::from_raw_parts(t.value, t.value_len)
        } else {
            &[]
        };
        pairs.push((t.trigger_type, bytes));
    }
    let res = resolve_triggers(&pairs, |bytes| {
        let Some(cb) = tokenize_cb else {
            return Err(RAD_E_INVAL);
        };
        let mut out_n: usize = 0;
        let mut out_first: i32 = 0;
        let st = cb(
            tokenize_ctx,
            bytes.as_ptr(),
            bytes.len(),
            &mut out_n,
            &mut out_first,
        );
        if st < 0 {
            Err(st)
        } else {
            Ok((out_n, out_first))
        }
    });
    match res {
        Ok((words, tokens)) => {
            if let Some(ew) = emit_word {
                for w in &words {
                    ew(emit_ctx, w.as_ptr(), w.len());
                }
            }
            if let Some(et) = emit_tok {
                for &tok in &tokens {
                    et(emit_ctx, tok);
                }
            }
            RAD_OK
        }
        Err((st, msg)) => {
            write_err(err_buf, err_cap, &msg);
            st
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_check_request(
    spec: *const RadRustSamplerAdmitSpec,
    tokenize_cb: RadRustSamplerTokenizeFn,
    tokenize_ctx: *mut c_void,
    err_buf: *mut u8,
    err_cap: usize,
) -> i32 {
    if spec.is_null() {
        return RAD_E_INVAL;
    }
    let spec_ref = &*spec;
    let res = check_request(spec_ref, |bytes| {
        let Some(cb) = tokenize_cb else {
            return Err(RAD_E_INVAL);
        };
        let mut out_n: usize = 0;
        let mut out_first: i32 = 0;
        let st = cb(
            tokenize_ctx,
            bytes.as_ptr(),
            bytes.len(),
            &mut out_n,
            &mut out_first,
        );
        if st < 0 {
            Err(st)
        } else {
            Ok((out_n, out_first))
        }
    });
    match res {
        Ok(()) => RAD_OK,
        Err((st, msg)) => {
            write_err(err_buf, err_cap, &msg);
            st
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_init_greedy_stage(
    out_params: *mut RadRustSampleParams,
    cap: i64,
    vocab_parallel: bool,
) {
    if out_params.is_null() || cap <= 0 {
        return;
    }
    let slice = slice::from_raw_parts_mut(out_params, cap as usize);
    init_greedy_stage(slice, vocab_parallel);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_scan_run_flags(
    params: *const RadRustSampleParams,
    n_seq: i64,
    out: *mut RadRustSamplerRunFlags,
) {
    if out.is_null() {
        return;
    }
    if params.is_null() || n_seq <= 0 {
        *out = RadRustSamplerRunFlags::default();
        return;
    }
    let slice = slice::from_raw_parts(params, n_seq as usize);
    *out = scan_run_flags(slice);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_force_close(
    p: *mut RadRustSampleParams,
    row: i64,
    close: i32,
    vocab_off: i64,
    n_vocab_local: i64,
    vocab_parallel: bool,
    mask_full: *const u32,
    mask_full_words: usize,
    dst: *mut u32,
    mask_words: i64,
) {
    if p.is_null() || dst.is_null() || mask_words <= 0 {
        return;
    }
    let full = if mask_full.is_null() || mask_full_words == 0 {
        &[]
    } else {
        slice::from_raw_parts(mask_full, mask_full_words)
    };
    let dst_slice = slice::from_raw_parts_mut(dst, mask_words as usize);
    force_close(
        &mut *p,
        row,
        close,
        vocab_off,
        n_vocab_local,
        vocab_parallel,
        full,
        dst_slice,
    );
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_suppress(
    p: *mut RadRustSampleParams,
    row: i64,
    ids: *const i32,
    n_ids: usize,
    vocab_off: i64,
    n_vocab_local: i64,
    dst: *mut u32,
    mask_words: i64,
) {
    if p.is_null() || dst.is_null() || mask_words <= 0 || ids.is_null() || n_ids == 0 {
        return;
    }
    let id_slice = slice::from_raw_parts(ids, n_ids);
    let dst_slice = slice::from_raw_parts_mut(dst, mask_words as usize);
    suppress(
        &mut *p,
        row,
        id_slice,
        vocab_off,
        n_vocab_local,
        dst_slice,
    );
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_build_ancestors(
    k: i32,
    draft: *const i32,
    tpar: *const i32,
    anc_out: *mut i32,
    dk_out: *mut i32,
    trav_row: *mut i32,
    row: i64,
) {
    let mut dk: i32 = 0;
    if !tpar.is_null() && !draft.is_null() {
        let mut chain = [0i32; RAD_SCHED_MAX_SPEC];
        let mut j = k;
        while j > 0 && (dk as usize) < RAD_SCHED_MAX_SPEC {
            chain[dk as usize] = j;
            dk += 1;
            let pj = *tpar.add((j - 1) as usize);
            j = if pj < 0 || pj >= j { j - 1 } else { pj };
        }
        if !anc_out.is_null() {
            for t in 0..dk {
                *anc_out.add(t as usize) = *draft.add((chain[(dk - 1 - t) as usize] - 1) as usize);
            }
        }
    } else if !draft.is_null() && !anc_out.is_null() {
        while dk < k && (dk as usize) < RAD_SCHED_MAX_SPEC {
            *anc_out.add(dk as usize) = *draft.add(dk as usize);
            dk += 1;
        }
    }
    if !dk_out.is_null() {
        *dk_out = dk;
    }
    if !trav_row.is_null() {
        let mut pk: i32 = -1;
        if k > 0 {
            pk = k - 1;
            if !tpar.is_null() {
                let pj = *tpar.add((k - 1) as usize);
                if pj >= 0 && pj < k {
                    pk = pj;
                }
            }
        }
        *trav_row = if pk < 0 {
            -1
        } else {
            (row - (k as i64) + (pk as i64)) as i32
        };
        *trav_row.add(1) = if k > 0 && !draft.is_null() {
            *draft.add((k - 1) as usize)
        } else {
            0
        };
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_couple_bind(
    c: *const RadRustMtpCoupleState,
    seq: u64,
    seed: u64,
    n_out: u64,
    k: i32,
    draft_x: i32,
    vocab: i64,
) -> bool {
    if c.is_null() {
        return false;
    }
    mtp_couple_binds(&*c, seq, seed, n_out, k, draft_x, vocab)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_stage_row(
    inp: *const RadRustSamplerStageRowIn,
    p_out: *mut RadRustSampleParams,
    late_out: *mut RadRustSampleParams,
    ngram_out: *mut i32,
    ngram_wl_out: *mut u32,
    hist_out: *mut i32,
    brk_out: *mut u8,
    flags_out: *mut RadRustSamplerStageRowOut,
) {
    if inp.is_null() || p_out.is_null() || late_out.is_null() || flags_out.is_null() {
        return;
    }
    let s = &*inp;
    let mut out_flags = RadRustSamplerStageRowOut::default();

    let mut p = RadRustSampleParams {
        seed: s.seed,
        pos: (s.n_out + (s.dk as i64)) as u64,
        temp: s.temp,
        top_p: s.top_p,
        min_p: s.min_p,
        typical_p: s.typical_p,
        rep_penalty: s.rep_penalty,
        freq_penalty: s.freq_penalty,
        pres_penalty: s.pres_penalty,
        xtc_probability: s.xtc_probability,
        xtc_threshold: s.xtc_threshold,
        dry_multiplier: s.dry_multiplier,
        dry_base: s.dry_base,
        top_k: s.top_k,
        penalty_last_n: s.penalty_last_n,
        dry_allowed_length: s.dry_allowed_length,
        dry_penalty_last_n: s.dry_penalty_last_n,
        hist_off: 0,
        hist_len: 0,
        mask_row: -1,
        flags: 0,
        dry_rep_limit: 0,
    };

    if !ngram_out.is_null() {
        *ngram_out = s.ngram_ban_n;
        *ngram_out.add(1) = s.ngram_window;
    }

    if s.ngram && !ngram_wl_out.is_null() && s.mask_words > 0 {
        let wl_dst = slice::from_raw_parts_mut(ngram_wl_out, s.mask_words as usize);
        wl_dst.fill(0);
        if !s.ngram_whitelist.is_null() && s.ngram_wl_len > 0 {
            let wl = slice::from_raw_parts(s.ngram_whitelist, s.ngram_wl_len);
            for &id in wl {
                let at = (id as i64) - s.vocab_off;
                if at >= 0 && at < s.n_vocab_local {
                    wl_dst[(at >> 5) as usize] |= 1u32 << (at as u32 & 31);
                    out_flags.any_ngram_wl = true;
                }
            }
        }
    }

    let want_lp = s.n_probs >= 0;
    if s.greedy {
        if s.vocab_parallel || want_lp {
            p.top_k = 1;
        } else {
            p.flags |= RAD_SP_GREEDY;
        }
    }
    if want_lp {
        p.flags |= RAD_SP_LOGPROBS;
    }
    if s.xtc_probability > 0.0 {
        p.flags |= RAD_SP_XTC;
    }

    let late = s.temp_last && !s.greedy && s.temp != 1.0;
    let mut lp = p;
    lp.temp = if late { s.temp } else { 1.0 };
    if late {
        p.temp = 1.0;
        out_flags.any_late = true;
    }
    let t_of = |t: f32| -> f32 {
        if t > 0.0 && t != 1.0 {
            t
        } else {
            1.0
        }
    };
    out_flags.lp_temp = t_of(p.temp) * t_of(lp.temp);

    if (s.pen || s.dry || s.ngram) && !hist_out.is_null() && s.max_hist > 0 {
        let n_total = s.n_prompt + s.n_out;
        let len = n_total + (s.dk as i64);
        let take = len.min(s.max_hist);
        let h_slice = slice::from_raw_parts_mut(hist_out, s.max_hist as usize);
        let mut i: i64 = 0;
        let mut src: i64 = len - take;
        let mut copy_seg = |ptr: *const i32, base: i64, end: i64| {
            if src >= end || i >= take || ptr.is_null() {
                return;
            }
            let n = (end - src).min(take - i);
            if n > 0 {
                std::ptr::copy_nonoverlapping(
                    ptr.add((src - base) as usize),
                    h_slice.as_mut_ptr().add(i as usize),
                    n as usize,
                );
                i += n;
                src += n;
            }
        };
        copy_seg(s.prompt, 0, s.n_prompt);
        copy_seg(s.output, s.n_prompt, n_total);
        copy_seg(s.anc, n_total, len);

        p.hist_len = take as i32;
        if s.pen {
            p.flags |= RAD_SP_PENALTY;
        }
        if s.dry && !brk_out.is_null() {
            let last_n = p.dry_penalty_last_n as i64;
            let mut win = if last_n > 0 { take.min(last_n) } else { take };
            let base_off = len - take;
            if s.dry_floor > base_off {
                let floor_in_hist = (s.dry_floor - base_off).clamp(0, take);
                let post_floor = take - floor_in_hist;
                if post_floor < win {
                    win = post_floor;
                    p.dry_penalty_last_n = win as i32;
                }
            }
            let w0 = take - win;
            let allowed = if p.dry_allowed_length > 0 {
                p.dry_allowed_length
            } else {
                2
            };
            let f_slice = slice::from_raw_parts_mut(brk_out.add(w0 as usize), win as usize);
            let mut dry_ok = win > allowed as i64;
            if !dry_ok {
                // Skip DRY entirely when too few generated tokens sit past dry_floor.
            } else if s.brk_ctx.is_null() {
                f_slice.fill(0);
            } else {
                let rep = match s.rep_limit_cb {
                    Some(cb) => cb(s.brk_ctx, h_slice.as_ptr().add(w0 as usize), win as i32),
                    None => win as i32,
                };
                if rep < allowed {
                    dry_ok = false;
                } else {
                    p.dry_rep_limit = if (rep as i64) < win { rep } else { 0 };
                    if !s.brk_singles.is_null() && s.brk_singles_len > 0 {
                        let singles = slice::from_raw_parts(s.brk_singles, s.brk_singles_len);
                        for j in 0..(win as usize) {
                            let tok = h_slice[w0 as usize + j];
                            let w = (tok >> 5) as usize;
                            f_slice[j] = if tok >= 0
                                && w < singles.len()
                                && ((singles[w] >> (tok as u32 & 31)) & 1) != 0
                            {
                                1
                            } else {
                                0
                            };
                        }
                    } else if let Some(is_s) = s.is_single_cb {
                        for j in 0..(win as usize) {
                            f_slice[j] = if is_s(s.brk_ctx, h_slice[w0 as usize + j]) {
                                1
                            } else {
                                0
                            };
                        }
                    } else {
                        f_slice.fill(0);
                    }
                    out_flags.any_brk = true;
                }
            }
            if dry_ok {
                p.flags |= RAD_SP_DRY;
            }
        }
        if s.ngram && take >= s.ngram_ban_n as i64 {
            out_flags.any_ngram = true;
        }
    }

    *p_out = p;
    *late_out = lp;
    *flags_out = out_flags;
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_merge_logprob_rows(
    st: *const f32,
    w_ranks: i32,
    k: i32,
    log_z: *mut f64,
    ids: *mut i32,
    vals: *mut f32,
    cap: i32,
) -> i32 {
    if st.is_null() || log_z.is_null() || w_ranks <= 0 || k < 0 || cap < 0 {
        if !log_z.is_null() {
            *log_z = f64::NAN;
        }
        return 0;
    }
    let width = 2usize + 2 * (k as usize);
    let st_slice = slice::from_raw_parts(st, (w_ranks as usize) * width);
    let ids_slice = if cap > 0 && !ids.is_null() {
        slice::from_raw_parts_mut(ids, cap as usize)
    } else {
        &mut []
    };
    let vals_slice = if cap > 0 && !vals.is_null() {
        slice::from_raw_parts_mut(vals, cap as usize)
    } else {
        &mut []
    };
    let (lz, n) = merge_logprob_rows(st_slice, w_ranks, k, ids_slice, vals_slice);
    *log_z = lz;
    n
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_raw_logit(
    p: *const RadRustSampleParams,
    temp: f32,
    hist: *const i32,
    hist_len: i64,
    brk_ctx: *const c_void,
    rep_limit_cb: RadRustSamplerDryRepLimitFn,
    is_single_cb: RadRustSamplerDryIsSingleFn,
    token: i32,
    v: f32,
) -> f32 {
    if p.is_null() {
        return f32::NAN;
    }
    let hist_slice = if !hist.is_null() && hist_len > 0 {
        slice::from_raw_parts(hist, hist_len as usize)
    } else {
        &[]
    };
    raw_logit(
        &*p,
        temp,
        hist_slice,
        token,
        v,
        |win| {
            if !brk_ctx.is_null() {
                if let Some(cb) = rep_limit_cb {
                    return cb(brk_ctx, win.as_ptr(), win.len() as i32);
                }
            }
            win.len() as i32
        },
        |tok| {
            if !brk_ctx.is_null() {
                if let Some(cb) = is_single_cb {
                    return cb(brk_ctx, tok);
                }
            }
            false
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_sampler_logprobs_for(
    lp_host_row: *const f32,
    w_ranks: i32,
    lp_k: i32,
    n_top_req: i32,
    token: i32,
    p: *const RadRustSampleParams,
    temp: f32,
    hist: *const i32,
    hist_len: i64,
    brk_ctx: *const c_void,
    rep_limit_cb: RadRustSamplerDryRepLimitFn,
    is_single_cb: RadRustSamplerDryIsSingleFn,
    ci: *const i32,
    cv: *const f32,
    n_cand: i64,
    out: *mut RadRustTokenLogprobs,
    warn_code: *mut i32,
) -> i32 {
    if !warn_code.is_null() {
        *warn_code = 0;
    }
    if lp_host_row.is_null() || p.is_null() || out.is_null() || w_ranks <= 0 || lp_k < 0 {
        return RAD_E_STATE;
    }
    let width = 2usize + 2 * (lp_k as usize);
    let st_slice = slice::from_raw_parts(lp_host_row, (w_ranks as usize) * width);
    let cap = (lp_k as usize) * (w_ranks as usize);
    let mut ids = vec![0i32; cap];
    let mut vals = vec![0.0f32; cap];
    let (log_z, n) = merge_logprob_rows(st_slice, w_ranks, lp_k, &mut ids, &mut vals);
    let out_ref = &mut *out;
    if !log_z.is_finite() {
        out_ref.token = -1;
        if !warn_code.is_null() {
            *warn_code = 1;
        }
        return RAD_E_INVAL;
    }
    out_ref.token = token;
    out_ref.n_top = n_top_req.min(n).min(RAD_MAX_LOGPROBS as i32).max(0);
    for j in 0..(out_ref.n_top as usize) {
        out_ref.top_id[j] = ids[j];
        out_ref.top_lp[j] = ((vals[j] as f64) - log_z) as f32;
    }

    let mut own = f64::NAN;
    for j in 0..(n as usize) {
        if ids[j] == token {
            own = vals[j] as f64;
            break;
        }
    }
    if own.is_nan() && !ci.is_null() && !cv.is_null() && n_cand > 0 {
        let ci_slice = slice::from_raw_parts(ci, n_cand as usize);
        let cv_slice = slice::from_raw_parts(cv, n_cand as usize);
        let hist_slice = if !hist.is_null() && hist_len > 0 {
            slice::from_raw_parts(hist, hist_len as usize)
        } else {
            &[]
        };
        for c in 0..(n_cand as usize) {
            if ci_slice[c] == token {
                own = raw_logit(
                    &*p,
                    temp,
                    hist_slice,
                    token,
                    cv_slice[c],
                    |win| {
                        if !brk_ctx.is_null() {
                            if let Some(cb) = rep_limit_cb {
                                return cb(brk_ctx, win.as_ptr(), win.len() as i32);
                            }
                        }
                        win.len() as i32
                    },
                    |tok| {
                        if !brk_ctx.is_null() {
                            if let Some(cb) = is_single_cb {
                                return cb(brk_ctx, tok);
                            }
                        }
                        false
                    },
                ) as f64;
                break;
            }
        }
    }
    if !own.is_finite() {
        out_ref.token = -1;
        if !warn_code.is_null() {
            *warn_code = 2;
        }
        return RAD_E_INVAL;
    }
    out_ref.logprob = (own - log_z) as f32;
    RAD_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_of(logits: &[f32]) -> CandidateSet {
        CandidateSet::from_logits(logits)
    }

    fn logits_for(p: &[f64]) -> Vec<f32> {
        p.iter().map(|&x| x.ln() as f32).collect()
    }

    #[test]
    fn rad_sample_params_layout_matches_abi() {
        assert_eq!(std::mem::size_of::<RadRustSampleParams>(), 96);
        assert_eq!(std::mem::size_of::<RadRustMtpCoupleDraw>(), 32);
        assert_eq!(std::mem::size_of::<RadRustMtpCoupleState>(), 168);
    }

    #[test]
    fn rows_for_and_shard_mask_aligned_and_unaligned() {
        assert_eq!(rows_for(4, 7, 0), 32);
        assert_eq!(rows_for(4, 7, 8), 8);
        assert_eq!(rows_for(4, 7, 2), 4);

        let full = [0b1010_0101u32 | (0xFFFF_0000u32), 0x0000_000Fu32];
        let mut dst = [0u32; 2];
        shard_mask(&full, 32, 36, 4, &mut dst);
        assert_eq!(dst, [0x0000_000F, 0]);

        // Unaligned shift by 5 bits
        let mut full2 = [0u32; 3];
        full2[1] = 1u32 << 5; // global token 37
        full2[2] = 1u32 << 0; // global token 64
        shard_mask(&full2, 37, 80, 43, &mut dst);
        // token 37 -> bit 0 of dst[0]; token 64 -> local 27 -> bit 27 of dst[0]
        assert_eq!(dst[0], (1u32 << 0) | (1u32 << 27));
        assert_eq!(dst[1], 0);
    }

    #[test]
    fn check_request_validation_and_kernels() {
        let base = RadRustSamplerAdmitSpec {
            temp: 0.8,
            top_p: 1.0,
            min_p: 0.0,
            typical_p: 1.0,
            rep_penalty: 1.0,
            freq_penalty: 0.0,
            pres_penalty: 0.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            top_k: 40,
            penalty_last_n: 64,
            dry_allowed_length: 2,
            dry_penalty_last_n: -1,
            ngram_ban_n: 0,
            ngram_window: 0,
            n_probs: -1,
            thinking_budget: -1,
            dry_breakers_count: 0,
            has_grammar: false,
            grammar_lazy: false,
            temp_last: false,
            max_candidates: 1024,
            vocab_parallel: false,
            has_vocab: true,
            has_op_logprobs: true,
            has_op_argmax: true,
            has_op_temp: true,
            has_op_pick: true,
            has_op_topk: true,
            has_op_topp: true,
            has_op_minp: true,
            has_op_typical: true,
            has_op_xtc: true,
            has_op_temp_late: true,
            has_op_dry: true,
            has_op_ngram_ban: true,
            has_op_mask: true,
            has_op_penalties: true,
            triggers: std::ptr::null(),
            n_triggers: 0,
        };
        assert!(check_request(&base, |_| Ok((1, 0))).is_ok());

        let mut bad_nan = base;
        bad_nan.top_p = f32::NAN;
        assert_eq!(check_request(&bad_nan, |_| Ok((1, 0))).unwrap_err().0, RAD_E_INVAL);

        let mut bad_nokernel = base;
        bad_nokernel.min_p = 0.2;
        bad_nokernel.has_op_minp = false;
        let (st, msg) = check_request(&bad_nokernel, |_| Ok((1, 0))).unwrap_err();
        assert_eq!(st, RAD_E_NOKERNEL);
        assert!(msg.contains("sample_minp"));

        let mut bad_lazy = base;
        bad_lazy.has_grammar = true;
        bad_lazy.grammar_lazy = true;
        assert_eq!(check_request(&bad_lazy, |_| Ok((1, 0))).unwrap_err().0, RAD_E_INVAL);
    }

    #[test]
    fn merge_logprob_rows_and_raw_logit_undo() {
        let rows: [f32; 16] = [
            2.0, 3.0, 5.0, 2.0, 1.0, 1.0, -1.0, f32::NEG_INFINITY,
            5.0, 1.5, 40.0, 5.0, 41.0, 2.0, 42.0, 0.5,
        ];
        let mut ids = [0i32; 8];
        let mut vals = [0.0f32; 8];
        let (lz, n) = merge_logprob_rows(&rows, 2, 3, &mut ids, &mut vals);
        assert_eq!(n, 5);
        let expect_lz = (3.0f64 * 2.0f64.exp() + 1.5f64 * 5.0f64.exp()).ln();
        assert!((lz - expect_lz).abs() < 1e-6);
        assert_eq!(&ids[..5], &[40, 5, 41, 1, 42]);
        assert_eq!(vals[1], 2.0);

        // Undo temp, DRY, and penalties:
        // raw logit = 5.0, rep=1.25 -> 4.0, freq=1.0 (x1) -> 3.0,
        // DRY ("22 23 21 22 23" -> -0.5) -> 2.5, temp=0.8 -> 3.125
        let mut p = RadRustSampleParams::default();
        p.flags = RAD_SP_DRY | RAD_SP_PENALTY;
        p.rep_penalty = 1.25;
        p.freq_penalty = 1.0;
        p.penalty_last_n = 64;
        p.dry_multiplier = 0.5;
        p.dry_base = 1.75;
        p.dry_allowed_length = 2;
        p.dry_penalty_last_n = -1;
        let hist = [22, 23, 21, 22, 23];
        let recovered = raw_logit(&p, 0.8, &hist, 21, 3.125, |w| w.len() as i32, |_| false);
        assert!((recovered - 5.0).abs() < 1e-5, "recovered={recovered}");
    }

    #[test]
    fn host_sampling_primitives_match_hand_calculations() {
        let l = logits_for(&[0.5, 0.3, 0.15, 0.05]);
        let mut s = set_of(&l);
        host_top_p(&mut s, 0.7, 1);
        assert_eq!(s.c.len(), 2);

        let mut s2 = set_of(&l);
        host_min_p(&mut s2, 0.4, 1);
        assert_eq!(s2.c.len(), 2);

        let mut s3 = set_of(&logits_for(&[0.4, 0.2, 0.2, 0.2]));
        host_typical(&mut s3, 0.3, 1);
        let ids: Vec<i32> = s3.c.iter().map(|c| c.id).collect();
        assert_eq!(ids, vec![1, 2, 3]);

        let mut s4 = set_of(&[1.0, -1.0, 0.0]);
        host_penalties(&mut s4, &[0, 0, 1], 3, 2.0, 0.5, 0.25);
        assert!((s4.c[0].logit - (-0.75)).abs() < 1e-6);
        assert!((s4.c[1].logit - (-2.75)).abs() < 1e-6);
        assert!((s4.c[2].logit - 0.0).abs() < 1e-6);

        let mut s5 = set_of(&[1.0, 1.0, 1.0, 1.0, 2.5]);
        host_dry(
            &mut s5,
            &[0, 1, 2, 3, 4, 0, 1, 2, 3],
            1.0,
            2.0,
            2,
            -1,
            |w| w.len() as i32,
            |_| false,
        );
        assert!((s5.c[4].logit - (-1.5)).abs() < 1e-6);

        let mut s6 = set_of(&logits_for(&[0.5, 0.3, 0.15, 0.05]));
        host_xtc(&mut s6, 1.0, 0.2, 1, 7, 0);
        // XTC drops everything >= 0.2 except the least probable of them (0.3), leaving [0.3, 0.15, 0.05]
        let ids6: Vec<i32> = s6.c.iter().map(|c| c.id).collect();
        assert_eq!(ids6, vec![1, 2, 3]);

        assert_eq!(host_argmax(&[1.0, 3.0, 3.0, 0.0]), 1);
        let mut s7 = set_of(&[1.0, 3.0, 3.0, 0.0]);
        host_temp(&mut s7, 0.0);
        assert_eq!(host_pick(&mut s7, 42, 0), 1);
    }

    #[test]
    fn scan_run_flags_skips_top1_cuts_and_greedy_rows() {
        let p_greedy = RadRustSampleParams {
            flags: RAD_SP_GREEDY | RAD_SP_PENALTY,
            temp: 0.7,
            top_p: 0.5,
            ..Default::default()
        };
        let p_top1 = RadRustSampleParams {
            top_k: 1,
            temp: 1.0,
            top_p: 0.5,
            min_p: 0.1,
            typical_p: 0.5,
            flags: RAD_SP_XTC | RAD_SP_LOGPROBS,
            ..Default::default()
        };
        let f = scan_run_flags(&[p_greedy, p_top1]);
        assert!(f.any_greedy);
        assert!(f.any_chain);
        assert!(f.any_penalty);
        assert!(!f.any_temp);
        assert!(!f.any_topp);
        assert!(!f.any_minp);
        assert!(!f.any_typ);
        assert!(!f.any_xtc);
    }

    #[test]
    fn think_freeze_and_dry_floor_behave_accurately() {
        let p = ThinkFreezeParams {
            enabled: true,
            min_tokens: 512,
            window: 256,
            distinct_max: 56,
            short_loop_span: 16,
            short_loop_repeats: 3,
            short_loop_window: 1024,
            novelty_window: 512,
            novelty_min_ratio: 0.28,
            novelty_min_tokens: 1024,
            hesitation_max_4gram_repeat: 0,
            hesitation_min_tokens: 384,
            hesitation_4gram_min_ratio: 0.0,
        };
        // Healthy short reasoning must never freeze.
        let healthy: Vec<i32> = (0..120).collect();
        assert!(!think_freeze_tripped(&healthy, &p));

        // 48-token short loop (period 8 repeated 6x) triggers short_loop.
        let looped: Vec<i32> = (0..48).map(|i| 10 + (i % 8)).collect();
        assert!(think_freeze_tripped(&looped, &p));

        // 512 tokens with only 16 distinct values collapses below distinct_max=56.
        let distinct_collapse: Vec<i32> = (0..512).map(|i| (i * 7) % 16).collect();
        assert!(think_freeze_tripped(&distinct_collapse, &p));

        // Stage row with dry_floor clamping post-prompt scan window.
        let prompt = [1i32, 2, 3, 4, 5, 6];
        let output = [7i32, 8, 9, 7, 8];
        let mut hist = [0i32; 32];
        let mut brk = [0u8; 32];
        let mut p_out = RadRustSampleParams::default();
        let mut late_out = RadRustSampleParams::default();
        let mut flags = RadRustSamplerStageRowOut::default();
        let inp = RadRustSamplerStageRowIn {
            row: 0,
            seed: 1,
            n_out: output.len() as i64,
            dk: 0,
            vocab_off: 0,
            n_vocab_local: 100,
            max_hist: 32,
            mask_words: 4,
            vocab_parallel: false,
            temp: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            typical_p: 1.0,
            rep_penalty: 1.0,
            freq_penalty: 0.0,
            pres_penalty: 0.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.0,
            dry_multiplier: 0.8,
            dry_base: 1.75,
            top_k: 0,
            penalty_last_n: 0,
            dry_allowed_length: 2,
            dry_penalty_last_n: -1,
            ngram_ban_n: 0,
            ngram_window: 0,
            n_probs: -1,
            greedy: false,
            temp_last: false,
            pen: false,
            dry: true,
            ngram: false,
            prompt: prompt.as_ptr(),
            n_prompt: prompt.len() as i64,
            output: output.as_ptr(),
            anc: std::ptr::null(),
            ngram_whitelist: std::ptr::null(),
            ngram_wl_len: 0,
            brk_ctx: std::ptr::null(),
            brk_singles: std::ptr::null(),
            brk_singles_len: 0,
            rep_limit_cb: None,
            is_single_cb: None,
            dry_floor: prompt.len() as i64,
        };
        unsafe {
            rad_rust_sampler_stage_row(
                &inp,
                &mut p_out,
                &mut late_out,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hist.as_mut_ptr(),
                brk.as_mut_ptr(),
                &mut flags,
            );
        }
        assert_eq!(p_out.dry_penalty_last_n, output.len() as i32);
        assert_ne!(p_out.flags & RAD_SP_DRY, 0);
    }

    #[test]
    fn think_soft_close_frac_and_boundary_piece() {
        assert_eq!(parse_think_soft_close_frac(None), 0.0);
        assert_eq!(parse_think_soft_close_frac(Some("0.75")), 0.75);
        assert_eq!(parse_think_soft_close_frac(Some("1.5")), 1.0);
        assert_eq!(parse_think_soft_close_frac(Some("-0.2")), 0.0);
        assert_eq!(parse_think_soft_close_frac(Some("nan")), 0.0);

        assert!(is_think_boundary_piece(b"\n"));
        assert!(is_think_boundary_piece(b".\n"));
        assert!(!is_think_boundary_piece(b"3.14"));
        assert!(!is_think_boundary_piece(b"therefore "));
    }

    #[test]
    fn clean_structured_and_think_dry_skip_clear_stage_flags() {
        let prompt = [1i32, 2, 3, 4, 5, 6];
        let output = [10i32, 11, 12, 13, 14, 15, 10, 11, 12, 13, 14];
        let mut hist = [0i32; 32];
        let mut brk = [0u8; 32];
        let mut p_out = RadRustSampleParams::default();
        let mut late_out = RadRustSampleParams::default();
        let mut flags = RadRustSamplerStageRowOut::default();
        let base_in = RadRustSamplerStageRowIn {
            row: 0,
            seed: 7,
            n_out: output.len() as i64,
            dk: 0,
            vocab_off: 0,
            n_vocab_local: 100,
            max_hist: 32,
            mask_words: 4,
            vocab_parallel: false,
            temp: 1.0,
            top_p: 0.95,
            min_p: 0.01,
            typical_p: 1.0,
            rep_penalty: 1.0,
            freq_penalty: 0.0,
            pres_penalty: 0.35,
            xtc_probability: 0.0,
            xtc_threshold: 0.0,
            dry_multiplier: 0.5,
            dry_base: 1.75,
            top_k: 20,
            penalty_last_n: 128,
            dry_allowed_length: 4,
            dry_penalty_last_n: 2048,
            ngram_ban_n: 0,
            ngram_window: 0,
            n_probs: -1,
            greedy: false,
            temp_last: false,
            pen: false,
            dry: false,
            ngram: false,
            prompt: prompt.as_ptr(),
            n_prompt: prompt.len() as i64,
            output: output.as_ptr(),
            anc: std::ptr::null(),
            ngram_whitelist: std::ptr::null(),
            ngram_wl_len: 0,
            brk_ctx: std::ptr::null(),
            brk_singles: std::ptr::null(),
            brk_singles_len: 0,
            rep_limit_cb: None,
            is_single_cb: None,
            dry_floor: prompt.len() as i64,
        };
        unsafe {
            rad_rust_sampler_stage_row(
                &base_in,
                &mut p_out,
                &mut late_out,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hist.as_mut_ptr(),
                brk.as_mut_ptr(),
                &mut flags,
            );
        }
        assert_eq!(p_out.flags & RAD_SP_DRY, 0);
        assert_eq!(p_out.flags & RAD_SP_PENALTY, 0);
        // Logprob recovery sees matching clean flags and leaves raw logit unmodified.
        let recovered = raw_logit(
            &p_out,
            1.0,
            &output,
            15,
            12.5,
            |w| w.len() as i32,
            |_| false,
        );
        assert!((recovered - 12.5).abs() < 1e-6);

        // Think-only skip clears DRY while keeping penalties when caller requested pen=true.
        let mut think_in = base_in;
        think_in.pen = true;
        think_in.dry = false;
        unsafe {
            rad_rust_sampler_stage_row(
                &think_in,
                &mut p_out,
                &mut late_out,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hist.as_mut_ptr(),
                brk.as_mut_ptr(),
                &mut flags,
            );
        }
        assert_eq!(p_out.flags & RAD_SP_DRY, 0);
        assert_ne!(p_out.flags & RAD_SP_PENALTY, 0);
    }

    #[test]
    fn think_freeze_env_parsers_and_4gram_hesitation_detector() {
        assert_eq!(parse_env_usize(None, 512, 1), 512);
        assert_eq!(parse_env_usize(Some(" 256 "), 512, 1), 256);
        assert_eq!(parse_env_usize(Some("0"), 512, 1), 1);
        assert_eq!(parse_env_usize(Some("0"), 0, 0), 0);
        assert_eq!(parse_env_usize(Some("bad"), 1024, 1), 1024);

        assert!((parse_env_ratio(None, 0.28) - 0.28).abs() < 1e-6);
        assert!((parse_env_ratio(Some("0.42"), 0.28) - 0.42).abs() < 1e-6);
        assert_eq!(parse_env_ratio(Some("1.5"), 0.28), 1.0);
        assert_eq!(parse_env_ratio(Some("-0.1"), 0.28), 0.0);
        assert!((parse_env_ratio(Some("nan"), 0.28) - 0.28).abs() < 1e-6);

        let mut p = ThinkFreezeParams {
            enabled: true,
            min_tokens: 64,
            window: 64,
            distinct_max: 4,
            short_loop_span: 4,
            short_loop_repeats: 8,
            short_loop_window: 64,
            novelty_window: 64,
            novelty_min_ratio: 0.0,
            novelty_min_tokens: 1024,
            hesitation_max_4gram_repeat: 0,
            hesitation_min_tokens: 4,
            hesitation_4gram_min_ratio: 0.0,
        };

        // Construct body with a 4-gram [900, 901, 902, 903] repeated 3 times separated by unique tokens.
        let mut body = Vec::new();
        for i in 0..10 {
            body.push(i);
        }
        body.extend_from_slice(&[900, 901, 902, 903]);
        for i in 10..20 {
            body.push(i);
        }
        body.extend_from_slice(&[900, 901, 902, 903]);
        for i in 20..30 {
            body.push(i);
        }
        body.extend_from_slice(&[900, 901, 902, 903]);

        // Disabled by default (hesitation_max_4gram_repeat == 0).
        assert!(!think_freeze_tripped(&body, &p));

        // Enabled with repeat threshold 3 -> trips.
        p.hesitation_max_4gram_repeat = 3;
        assert!(think_freeze_tripped(&body, &p));

        // Enabled with repeat threshold 4 -> does not trip on 3 repeats.
        p.hesitation_max_4gram_repeat = 4;
        assert!(!think_freeze_tripped(&body, &p));

        // Uniform padding 4-gram [7, 7, 7, 7] is ignored.
        let pad_body: Vec<i32> = (0..12)
            .flat_map(|i| [7, 7, 7, 7, 100 + i])
            .collect();
        p.hesitation_max_4gram_repeat = 2;
        assert!(!think_freeze_tripped(&pad_body, &p));

        // Low unique-4-gram ratio after min_tokens triggers when hesitation_4gram_min_ratio > 0.
        let mut low_ratio = Vec::with_capacity(80);
        for i in 0..20 {
            low_ratio.push(i);
        }
        // Append 20 repeats of two 4-grams (distinct from short periodic loop of period <=4).
        for i in 0..15 {
            if i % 2 == 0 {
                low_ratio.extend_from_slice(&[500, 501, 502, 503]);
            } else {
                low_ratio.extend_from_slice(&[600, 601, 602, 603]);
            }
        }
        p.hesitation_max_4gram_repeat = 99;
        p.hesitation_4gram_min_ratio = 0.85;
        assert!(think_freeze_tripped(&low_ratio, &p));
        p.hesitation_4gram_min_ratio = 0.0;
        assert!(!think_freeze_tripped(&low_ratio, &p));

        // Min-token floor prevents short derivations from tripping early.
        p.hesitation_max_4gram_repeat = 3;
        p.hesitation_min_tokens = 384;
        assert!(!think_freeze_tripped(&body, &p));
        let mut long_body: Vec<i32> = (1000..1360).collect();
        long_body.extend_from_slice(&body);
        assert!(long_body.len() >= 384);
        assert!(think_freeze_tripped(&long_body, &p));
    }
}
