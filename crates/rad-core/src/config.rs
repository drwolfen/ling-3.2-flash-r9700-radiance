//! CLI & configuration table, parser, validator, usage text, and diagnostic row formatting
//! (`core/config.cpp`, `core/rad_core.h`).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::LazyLock;

use rad_core_constants::*;

mod rad_core_constants {
    pub const K_KLD_TOP_MAX: i64 = 8192;
    pub const K_CVEC_MAX_SLOTS: i64 = 64;
    pub const K_DRY_MAX_BREAKERS: usize = 16;
    pub const K_LOAD_SEQS: usize = 8;
    pub const K_JUMPS: usize = 4;

    pub const RAD_P2P_AUTO: i32 = 0;
    pub const RAD_P2P_ON: i32 = 1;
    pub const RAD_P2P_OFF: i32 = 2;

    pub const TP_AUTO: i32 = 0;
    pub const TP_VRAM: i32 = 1;
    pub const TP_RAM: i32 = 2;
    pub const TP_DISK: i32 = 3;

    pub const DW_FIXED: i32 = 0;
    pub const DW_ADAPTIVE: i32 = 1;

    pub const SCHED_LATENCY: u8 = 0;
    pub const SCHED_THROUGHPUT: u8 = 1;
}

use crate::error::{RAD_E_INVAL, RAD_OK};

pub const K_KEYLESS_REMOTE_FLAG: &str =
    "--DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey";

// ================================================================== FFI ABI types

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RadRustConfigFlag {
    pub name: *const c_char,
    pub arg: *const c_char,
    pub help: *const c_char,
}

// SAFETY: Static C strings inside `RadRustConfigFlag` are immutable `'static` byte literals.
unsafe impl Send for RadRustConfigFlag {}
// SAFETY: Static C strings inside `RadRustConfigFlag` are immutable `'static` byte literals.
unsafe impl Sync for RadRustConfigFlag {}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct RadRustConfigStr {
    pub ptr: *const u8,
    pub len: usize,
}

impl RadRustConfigStr {
    unsafe fn to_vec(self) -> Vec<u8> {
        if self.ptr.is_null() || self.len == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(self.ptr, self.len).to_vec()
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct RadRustConfigPair {
    pub key: RadRustConfigStr,
    pub val: RadRustConfigStr,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RadRustConfigScalars {
    pub tp: i32,
    pub tp_wire_exact: i32,
    pub shard_trunk: i32,
    pub shard_attn: i32,
    pub tp_attn_rows: i32,
    pub weight_prefetch: bool,
    pub row_prefetch: bool,
    pub tp_wire_min_kb: i64,
    pub p2p: i32,
    pub max_tok: i64,
    pub busy_prefill_chunk: i64,
    pub prefill_interleave_share: f64,
    pub prefill_interleave_set: bool,
    pub long_prefill_token_threshold: i64,
    pub prefill_interleave: i64,
    pub mixed_step_target_ms: i64,
    pub prefill_room_gate: bool,
    pub preempt_wait_ms: i64,
    pub sched_policy: u8,
    pub sched_max_wait_ms: i64,
    pub max_seqs: i64,
    pub max_ctx: i64,
    pub gpu_headroom_mib: i64,
    pub gpu_memory_mib: i64,
    pub kv_resident: i64,
    pub kv_host_tokens: i64,
    pub host_pool_mib: i64,
    pub host_headroom_mib: i64,
    pub weights_disk_tier: bool,
    pub copyless_residents: bool,
    pub embedding_placement: i32,
    pub embedding_placement_given: bool,
    pub ngram_placement: i32,
    pub tower_placement: i32,
    pub deterministic: bool,
    pub control_vector_given: bool,
    pub control_vector_slots: i32,
    pub checkpoint_interval: i64,
    pub prefill_span: i64,
    pub prefill_span_step: bool,
    pub prefill_span_min: i64,
    pub prefill_tail_snapshot: bool,
    pub prefill_span_first: bool,
    pub checkpoint_slots: i64,
    pub prefix_cache: bool,
    pub prefix_exact: bool,
    pub checkpoint_draft_window: bool,
    pub prefix_cache_mib: i64,
    pub prefix_cache_ttl: i64,
    pub handoff_pool_mib: i64,
    pub handoff_p2p_mib: i64,
    pub handoff_min_tokens: i64,
    pub handoff_mixed_quant: bool,
    pub n_spec: i32,
    pub spec_ngram: i32,
    pub spec_ngram_min: i32,
    pub spec_ngram_max: i32,
    pub draft_window: i32,
    pub draft_short_from: i64,
    pub draft_max_lanes: i64,
    pub draft_min_accept: f64,
    pub draft_depth0: bool,
    pub draft_probe: i32,
    pub draft_probe_backoff: i32,
    pub draft_hybrid: bool,
    pub draft_hybrid_match: i32,
    pub dspark_walk: bool,
    pub draft_coupling: bool,
    pub draft_verify_block: bool,
    pub draft_verify_traversal: bool,
    pub draft_depth_adaptive: bool,
    pub draft_depth_max: i32,
    pub draft_depth_min: i32,
    pub draft_depth_lag: i32,
    pub draft_depth_stat: i32,
    pub draft_depth_stop: f64,
    pub draft_depth_load: bool,
    pub draft_depth_load_from: i32,
    pub draft_depth_load_min: i32,
    pub draft_depth_load_late: bool,
    pub draft_depth_load_online: bool,
    pub draft_suffix: bool,
    pub draft_suffix_min_match: i32,
    pub draft_suffix_max: i32,
    pub draft_suffix_min_score: f32,
    pub kld_top: i32,
    pub calib_layer_lo: i32,
    pub calib_layer_hi: i32,
    pub diagnose_tokens: i32,
    pub diagnose_runs: i32,
    pub autodiagnose: bool,
    pub mm_max_patches: i64,
    pub image_gen_max_pixels: i64,
    pub image_gen_max_refs: i64,
    pub thinking_token_budget: i64,
    pub port: i32,
    pub keyless_remote_access: bool,
    pub sample_temp: f32,
    pub sample_top_k: i32,
    pub sample_top_p: f32,
    pub sample_min_p: f32,

    pub has_sample_typical_p: bool,
    pub sample_typical_p: f32,
    pub has_sample_rep_penalty: bool,
    pub sample_rep_penalty: f32,
    pub has_sample_pres_penalty: bool,
    pub sample_pres_penalty: f32,
    pub has_sample_freq_penalty: bool,
    pub sample_freq_penalty: f32,
    pub has_sample_dry_multiplier: bool,
    pub sample_dry_multiplier: f32,
    pub has_sample_dry_base: bool,
    pub sample_dry_base: f32,
    pub has_sample_xtc_probability: bool,
    pub sample_xtc_probability: f32,
    pub has_sample_xtc_threshold: bool,
    pub sample_xtc_threshold: f32,
    pub has_sample_penalty_last_n: bool,
    pub sample_penalty_last_n: i32,
    pub has_sample_dry_allowed_length: bool,
    pub sample_dry_allowed_length: i32,
    pub has_sample_dry_penalty_last_n: bool,
    pub sample_dry_penalty_last_n: i32,

    pub default_max_tokens: i64,
    pub max_tokens_cap: i64,
    pub max_n: i64,
    pub max_queued_requests: i64,
    pub max_stop_strings: i64,
    pub max_stop_bytes: i64,
    pub http_threads: i32,
    pub http_read_timeout_s: i32,
    pub http_write_timeout_s: i32,
    pub http_keep_alive_timeout_s: i32,
    pub http_max_body_mib: i64,
    pub retry_after_s: i32,
    pub cors: bool,

    pub has_image_min_pixels: bool,
    pub image_min_pixels: i64,
    pub has_image_max_pixels: bool,
    pub image_max_pixels: i64,
    pub has_video_min_pixels: bool,
    pub video_min_pixels: i64,
    pub has_video_max_pixels: bool,
    pub video_max_pixels: i64,
    pub has_video_fps: bool,
    pub video_fps: f64,
    pub has_video_min_frames: bool,
    pub video_min_frames: i32,
    pub has_video_max_frames: bool,
    pub video_max_frames: i32,
    pub has_video_max_frame_tokens: bool,
    pub video_max_frame_tokens: i32,
    pub has_max_source_pixels: bool,
    pub max_source_pixels: i64,
    pub has_image_tokens: bool,
    pub image_tokens: i32,

    pub debug_graph: bool,
    pub debug_selection: bool,
    pub debug_placement: bool,
    pub profile_ops: bool,
    pub expert_pin_top: f32,
    pub draft_expert_placement_given: bool,
    pub live_view: bool,
    pub accept_reference_kernels: bool,
    pub proceed_incompatible: bool,

    pub lora_max_loras: i32,
    pub lora_max_rank: i32,
}

impl Default for RadRustConfigScalars {
    fn default() -> Self {
        Self {
            tp: 1,
            tp_wire_exact: 1,
            shard_trunk: 0,
            shard_attn: 0,
            tp_attn_rows: 0,
            weight_prefetch: true,
            row_prefetch: true,
            tp_wire_min_kb: 128,
            p2p: RAD_P2P_AUTO,
            max_tok: 2048,
            busy_prefill_chunk: -1,
            prefill_interleave_share: 0.25,
            prefill_interleave_set: false,
            long_prefill_token_threshold: 0,
            prefill_interleave: 0,
            mixed_step_target_ms: 0,
            prefill_room_gate: false,
            preempt_wait_ms: 5000,
            sched_policy: SCHED_LATENCY,
            sched_max_wait_ms: 120000,
            max_seqs: 256,
            max_ctx: 0,
            gpu_headroom_mib: 96,
            gpu_memory_mib: 0,
            kv_resident: 0,
            kv_host_tokens: 0,
            host_pool_mib: 0,
            host_headroom_mib: 4096,
            weights_disk_tier: false,
            copyless_residents: false,
            embedding_placement: TP_RAM,
            embedding_placement_given: false,
            ngram_placement: TP_AUTO,
            tower_placement: TP_VRAM,
            deterministic: false,
            control_vector_given: false,
            control_vector_slots: 0,
            checkpoint_interval: 2048,
            prefill_span: 1,
            prefill_span_step: false,
            prefill_span_min: -1,
            prefill_tail_snapshot: true,
            prefill_span_first: false,
            checkpoint_slots: -1,
            prefix_cache: true,
            prefix_exact: true,
            checkpoint_draft_window: false,
            prefix_cache_mib: 0,
            prefix_cache_ttl: 3600,
            handoff_pool_mib: 0,
            handoff_p2p_mib: 0,
            handoff_min_tokens: 1024,
            handoff_mixed_quant: false,
            n_spec: -1,
            spec_ngram: 0,
            spec_ngram_min: 2,
            spec_ngram_max: 4,
            draft_window: DW_FIXED,
            draft_short_from: -1,
            draft_max_lanes: 0,
            draft_min_accept: 0.0,
            draft_depth0: false,
            draft_probe: 16,
            draft_probe_backoff: 0,
            draft_hybrid: false,
            draft_hybrid_match: 8,
            dspark_walk: false,
            draft_coupling: false,
            draft_verify_block: false,
            draft_verify_traversal: false,
            draft_depth_adaptive: false,
            draft_depth_max: 0,
            draft_depth_min: 1,
            draft_depth_lag: 1,
            draft_depth_stat: 0,
            draft_depth_stop: 0.85,
            draft_depth_load: false,
            draft_depth_load_from: 5,
            draft_depth_load_min: 2,
            draft_depth_load_late: true,
            draft_depth_load_online: true,
            draft_suffix: false,
            draft_suffix_min_match: 6,
            draft_suffix_max: 7,
            draft_suffix_min_score: 0.3,
            kld_top: 0,
            calib_layer_lo: 0,
            calib_layer_hi: 0,
            diagnose_tokens: 256,
            diagnose_runs: 3,
            autodiagnose: false,
            mm_max_patches: -1,
            image_gen_max_pixels: 0,
            image_gen_max_refs: 0,
            thinking_token_budget: -1,
            port: 8000,
            keyless_remote_access: false,
            sample_temp: -1.0,
            sample_top_k: -1,
            sample_top_p: -1.0,
            sample_min_p: -1.0,
            has_sample_typical_p: false,
            sample_typical_p: 0.0,
            has_sample_rep_penalty: false,
            sample_rep_penalty: 0.0,
            has_sample_pres_penalty: false,
            sample_pres_penalty: 0.0,
            has_sample_freq_penalty: false,
            sample_freq_penalty: 0.0,
            has_sample_dry_multiplier: false,
            sample_dry_multiplier: 0.0,
            has_sample_dry_base: false,
            sample_dry_base: 0.0,
            has_sample_xtc_probability: false,
            sample_xtc_probability: 0.0,
            has_sample_xtc_threshold: false,
            sample_xtc_threshold: 0.0,
            has_sample_penalty_last_n: false,
            sample_penalty_last_n: 0,
            has_sample_dry_allowed_length: false,
            sample_dry_allowed_length: 0,
            has_sample_dry_penalty_last_n: false,
            sample_dry_penalty_last_n: 0,
            default_max_tokens: -1,
            max_tokens_cap: 0,
            max_n: 0,
            max_queued_requests: 0,
            max_stop_strings: 64,
            max_stop_bytes: 4096,
            http_threads: 0,
            http_read_timeout_s: 30,
            http_write_timeout_s: 600,
            http_keep_alive_timeout_s: 5,
            http_max_body_mib: 512,
            retry_after_s: 1,
            cors: true,
            has_image_min_pixels: false,
            image_min_pixels: 0,
            has_image_max_pixels: false,
            image_max_pixels: 0,
            has_video_min_pixels: false,
            video_min_pixels: 0,
            has_video_max_pixels: false,
            video_max_pixels: 0,
            has_video_fps: false,
            video_fps: 0.0,
            has_video_min_frames: false,
            video_min_frames: 0,
            has_video_max_frames: false,
            video_max_frames: 0,
            has_video_max_frame_tokens: false,
            video_max_frame_tokens: 0,
            has_max_source_pixels: false,
            max_source_pixels: 0,
            has_image_tokens: false,
            image_tokens: 0,
            debug_graph: false,
            debug_selection: false,
            debug_placement: false,
            profile_ops: false,
            expert_pin_top: 0.0,
            draft_expert_placement_given: false,
            live_view: false,
            accept_reference_kernels: false,
            proceed_incompatible: false,
            lora_max_loras: -1,
            lora_max_rank: 0,
        }
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Eq, PartialEq)]
pub enum StrField {
    Model = 0,
    DownloadDir = 1,
    ModelRevision = 2,
    RadianceHome = 3,
    RopeScaling = 4,
    KvCacheDtype = 5,
    StateCacheDtype = 6,
    Placement = 7,
    NgramShareDir = 8,
    NgramDiskDir = 9,
    ControlVector = 10,
    ControlVectorVariant = 11,
    CheckpointDir = 12,
    CheckpointIo = 13,
    CheckpointDtype = 14,
    CheckpointPolicy = 15,
    PrefixCacheSave = 16,
    PrefillModel = 17,
    DraftDepthLoadTokMs = 18,
    DraftDepthLoadRowMs = 19,
    DraftDepthLoadRoundMs = 20,
    DraftDepthLoadJumpMs = 21,
    KldRecord = 22,
    KldRef = 23,
    KldLora = 24,
    KldLoraSources = 25,
    KldCorpus = 26,
    CalibCorpus = 27,
    CalibDir = 28,
    KldOut = 29,
    Diagnose = 30,
    DiagnoseCorpus = 31,
    DiagnoseBaseline = 32,
    Host = 33,
    ReasoningEffort = 34,
    ApiKey = 35,
    ApiKeyEnv = 36,
    ServedModelName = 37,
    ReasoningFormat = 38,
    GenerationConfig = 39,
    OverrideChatTemplate = 40,
    DebugDraftOracle = 41,
    ExpertStats = 42,
    ExpertProfile = 43,
    ExpertSplit = 44,
    WeightSidecar = 45,
    DraftExpertPlacement = 46,
    LoraDir = 47,
}

#[repr(u32)]
#[derive(Copy, Clone, Eq, PartialEq)]
pub enum StrVecField {
    KernelHierarchy = 0,
    AllowHosts = 1,
    TrustedProxies = 2,
    LoraTargets = 3,
    DrySeqBreakers = 4,
}

#[repr(u32)]
#[derive(Copy, Clone, Eq, PartialEq)]
pub enum IntVecField {
    DiagnoseConcurrency = 0,
    DiagnosePrefill = 1,
}

#[repr(u32)]
#[derive(Copy, Clone, Eq, PartialEq)]
pub enum PairMapField {
    LoraAdapters = 0,
    ReasoningEffortMap = 1,
    ChatTemplateKwargs = 2,
    Given = 3,
}

#[repr(C)]
pub struct RadRustConfigStrings {
    pub model: RadRustConfigStr,
    pub download_dir: RadRustConfigStr,
    pub model_revision: RadRustConfigStr,
    pub radiance_home: RadRustConfigStr,
    pub rope_scaling: RadRustConfigStr,
    pub kv_cache_dtype: RadRustConfigStr,
    pub state_cache_dtype: RadRustConfigStr,
    pub placement: RadRustConfigStr,
    pub ngram_share_dir: RadRustConfigStr,
    pub ngram_disk_dir: RadRustConfigStr,
    pub control_vector: RadRustConfigStr,
    pub control_vector_variant: RadRustConfigStr,
    pub checkpoint_dir: RadRustConfigStr,
    pub checkpoint_io: RadRustConfigStr,
    pub checkpoint_dtype: RadRustConfigStr,
    pub checkpoint_policy: RadRustConfigStr,
    pub prefix_cache_save: RadRustConfigStr,
    pub prefill_model: RadRustConfigStr,
    pub draft_depth_load_tok_ms: RadRustConfigStr,
    pub draft_depth_load_row_ms: RadRustConfigStr,
    pub draft_depth_load_round_ms: RadRustConfigStr,
    pub draft_depth_load_jump_ms: RadRustConfigStr,
    pub kld_record: RadRustConfigStr,
    pub kld_ref: RadRustConfigStr,
    pub kld_lora: RadRustConfigStr,
    pub kld_lora_sources: RadRustConfigStr,
    pub kld_corpus: RadRustConfigStr,
    pub calib_corpus: RadRustConfigStr,
    pub calib_dir: RadRustConfigStr,
    pub kld_out: RadRustConfigStr,
    pub diagnose: RadRustConfigStr,
    pub diagnose_corpus: RadRustConfigStr,
    pub diagnose_baseline: RadRustConfigStr,
    pub host: RadRustConfigStr,
    pub reasoning_effort: RadRustConfigStr,
    pub api_key: RadRustConfigStr,
    pub api_key_env: RadRustConfigStr,
    pub served_model_name: RadRustConfigStr,
    pub reasoning_format: RadRustConfigStr,
    pub generation_config: RadRustConfigStr,
    pub override_chat_template: RadRustConfigStr,
    pub debug_draft_oracle: RadRustConfigStr,
    pub expert_stats: RadRustConfigStr,
    pub expert_profile: RadRustConfigStr,
    pub expert_split: RadRustConfigStr,
    pub weight_sidecar: RadRustConfigStr,
    pub draft_expert_placement: RadRustConfigStr,
    pub lora_dir: RadRustConfigStr,
    pub rad_default_home: RadRustConfigStr,
}

#[repr(C)]
pub struct RadRustConfigView {
    pub scalars: RadRustConfigScalars,
    pub strs: RadRustConfigStrings,
    pub kernel_hierarchy: *const RadRustConfigStr,
    pub kernel_hierarchy_n: usize,
    pub allow_hosts: *const RadRustConfigStr,
    pub allow_hosts_n: usize,
    pub trusted_proxies: *const RadRustConfigStr,
    pub trusted_proxies_n: usize,
    pub diagnose_concurrency: *const i32,
    pub diagnose_concurrency_n: usize,
    pub diagnose_prefill: *const i32,
    pub diagnose_prefill_n: usize,
    pub lora_adapters: *const RadRustConfigPair,
    pub lora_adapters_n: usize,
    pub lora_targets: *const RadRustConfigStr,
    pub lora_targets_n: usize,
    pub has_dry_seq_breakers: bool,
    pub dry_seq_breakers: *const RadRustConfigStr,
    pub dry_seq_breakers_n: usize,
    pub reasoning_effort_map: *const RadRustConfigPair,
    pub reasoning_effort_map_n: usize,
    pub chat_template_kwargs: *const RadRustConfigPair,
    pub chat_template_kwargs_n: usize,
    pub given: *const RadRustConfigPair,
    pub given_n: usize,
}

pub type RadRustConfigBytesCb = extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize);
pub type RadRustConfigRowCb = extern "C" fn(
    ctx: *mut c_void,
    flag_ptr: *const u8,
    flag_len: usize,
    val_ptr: *const u8,
    val_len: usize,
    src_ptr: *const u8,
    src_len: usize,
);

pub type SamplerOkFn = extern "C" fn(
    field: *const c_char,
    v: f64,
    why_cb: extern "C" fn(*mut c_void, *const u8, usize),
    why_ctx: *mut c_void,
) -> bool;

pub type CidrOkFn = extern "C" fn(ptr: *const u8, len: usize) -> bool;

#[repr(C)]
pub struct RadRustConfigCallbacks {
    pub set_str: extern "C" fn(ctx: *mut c_void, field: u32, ptr: *const u8, len: usize),
    pub clear_str_vec: extern "C" fn(ctx: *mut c_void, field: u32),
    pub push_str_vec: extern "C" fn(ctx: *mut c_void, field: u32, ptr: *const u8, len: usize),
    pub clear_int_vec: extern "C" fn(ctx: *mut c_void, field: u32),
    pub push_int_vec: extern "C" fn(ctx: *mut c_void, field: u32, val: i32),
    pub clear_pairs: extern "C" fn(ctx: *mut c_void, field: u32),
    pub push_pair: extern "C" fn(
        ctx: *mut c_void,
        field: u32,
        k_ptr: *const u8,
        k_len: usize,
        v_ptr: *const u8,
        v_len: usize,
    ),
    pub set_dry_breakers_present: extern "C" fn(ctx: *mut c_void, present: bool),
    pub set_log_level: extern "C" fn(ctx: *mut c_void, level: i32),
    pub on_err: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize),
    pub sampler_ok: Option<SamplerOkFn>,
    pub cidr_ok: Option<CidrOkFn>,
}

// ================================================================== Rust Config mirror

#[derive(Clone)]
pub struct Config {
    pub sc: RadRustConfigScalars,
    pub model: Vec<u8>,
    pub download_dir: Vec<u8>,
    pub model_revision: Vec<u8>,
    pub radiance_home: Vec<u8>,
    pub rope_scaling: Vec<u8>,
    pub kv_cache_dtype: Vec<u8>,
    pub state_cache_dtype: Vec<u8>,
    pub placement: Vec<u8>,
    pub ngram_share_dir: Vec<u8>,
    pub ngram_disk_dir: Vec<u8>,
    pub control_vector: Vec<u8>,
    pub control_vector_variant: Vec<u8>,
    pub checkpoint_dir: Vec<u8>,
    pub checkpoint_io: Vec<u8>,
    pub checkpoint_dtype: Vec<u8>,
    pub checkpoint_policy: Vec<u8>,
    pub prefix_cache_save: Vec<u8>,
    pub prefill_model: Vec<u8>,
    pub draft_depth_load_tok_ms: Vec<u8>,
    pub draft_depth_load_row_ms: Vec<u8>,
    pub draft_depth_load_round_ms: Vec<u8>,
    pub draft_depth_load_jump_ms: Vec<u8>,
    pub kld_record: Vec<u8>,
    pub kld_ref: Vec<u8>,
    pub kld_lora: Vec<u8>,
    pub kld_lora_sources: Vec<u8>,
    pub kld_corpus: Vec<u8>,
    pub calib_corpus: Vec<u8>,
    pub calib_dir: Vec<u8>,
    pub kld_out: Vec<u8>,
    pub diagnose: Vec<u8>,
    pub diagnose_corpus: Vec<u8>,
    pub diagnose_baseline: Vec<u8>,
    pub host: Vec<u8>,
    pub reasoning_effort: Vec<u8>,
    pub api_key: Vec<u8>,
    pub api_key_env: Vec<u8>,
    pub served_model_name: Vec<u8>,
    pub reasoning_format: Vec<u8>,
    pub generation_config: Vec<u8>,
    pub override_chat_template: Vec<u8>,
    pub debug_draft_oracle: Vec<u8>,
    pub expert_stats: Vec<u8>,
    pub expert_profile: Vec<u8>,
    pub expert_split: Vec<u8>,
    pub weight_sidecar: Vec<u8>,
    pub draft_expert_placement: Vec<u8>,
    pub lora_dir: Vec<u8>,

    pub kernel_hierarchy: Vec<Vec<u8>>,
    pub allow_hosts: Vec<Vec<u8>>,
    pub trusted_proxies: Vec<Vec<u8>>,
    pub diagnose_concurrency: Vec<i32>,
    pub diagnose_prefill: Vec<i32>,
    pub lora_adapters: Vec<(Vec<u8>, Vec<u8>)>,
    pub lora_targets: Vec<Vec<u8>>,
    pub dry_seq_breakers: Option<Vec<Vec<u8>>>,
    pub reasoning_effort_map: BTreeMap<Vec<u8>, Vec<u8>>,
    pub chat_template_kwargs: BTreeMap<Vec<u8>, Vec<u8>>,
    pub given: BTreeMap<Vec<u8>, Vec<u8>>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            sc: RadRustConfigScalars::default(),
            model: Vec::new(),
            download_dir: Vec::new(),
            model_revision: Vec::new(),
            radiance_home: Vec::new(),
            rope_scaling: Vec::new(),
            kv_cache_dtype: b"bf16".to_vec(),
            state_cache_dtype: b"f32".to_vec(),
            placement: b"auto".to_vec(),
            ngram_share_dir: Vec::new(),
            ngram_disk_dir: Vec::new(),
            control_vector: b"disabled".to_vec(),
            control_vector_variant: Vec::new(),
            checkpoint_dir: Vec::new(),
            checkpoint_io: b"direct".to_vec(),
            checkpoint_dtype: b"f32".to_vec(),
            checkpoint_policy: b"geometric-backoff".to_vec(),
            prefix_cache_save: Vec::new(),
            prefill_model: Vec::new(),
            draft_depth_load_tok_ms: Vec::new(),
            draft_depth_load_row_ms: Vec::new(),
            draft_depth_load_round_ms: Vec::new(),
            draft_depth_load_jump_ms: Vec::new(),
            kld_record: Vec::new(),
            kld_ref: Vec::new(),
            kld_lora: Vec::new(),
            kld_lora_sources: Vec::new(),
            kld_corpus: Vec::new(),
            calib_corpus: Vec::new(),
            calib_dir: Vec::new(),
            kld_out: Vec::new(),
            diagnose: Vec::new(),
            diagnose_corpus: Vec::new(),
            diagnose_baseline: Vec::new(),
            host: b"0.0.0.0".to_vec(),
            reasoning_effort: Vec::new(),
            api_key: Vec::new(),
            api_key_env: Vec::new(),
            served_model_name: Vec::new(),
            reasoning_format: b"auto".to_vec(),
            generation_config: Vec::new(),
            override_chat_template: Vec::new(),
            debug_draft_oracle: Vec::new(),
            expert_stats: Vec::new(),
            expert_profile: Vec::new(),
            expert_split: Vec::new(),
            weight_sidecar: Vec::new(),
            draft_expert_placement: b"auto".to_vec(),
            lora_dir: Vec::new(),
            kernel_hierarchy: Vec::new(),
            allow_hosts: Vec::new(),
            trusted_proxies: Vec::new(),
            diagnose_concurrency: vec![1, 2, 4, 8],
            diagnose_prefill: vec![1024, 4096, 16384, 65536],
            lora_adapters: Vec::new(),
            lora_targets: Vec::new(),
            dry_seq_breakers: None,
            reasoning_effort_map: BTreeMap::new(),
            chat_template_kwargs: BTreeMap::new(),
            given: BTreeMap::new(),
        }
    }
}

impl Config {
    unsafe fn from_view(v: &RadRustConfigView) -> Self {
        let slice_strs = |p: *const RadRustConfigStr, n: usize| -> Vec<Vec<u8>> {
            if p.is_null() || n == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(p, n)
                    .iter()
                    .map(|s| s.to_vec())
                    .collect()
            }
        };
        let slice_pairs = |p: *const RadRustConfigPair, n: usize| -> Vec<(Vec<u8>, Vec<u8>)> {
            if p.is_null() || n == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(p, n)
                    .iter()
                    .map(|pr| (pr.key.to_vec(), pr.val.to_vec()))
                    .collect()
            }
        };
        let to_map = |p: *const RadRustConfigPair, n: usize| -> BTreeMap<Vec<u8>, Vec<u8>> {
            slice_pairs(p, n).into_iter().collect()
        };

        Self {
            sc: v.scalars,
            model: v.strs.model.to_vec(),
            download_dir: v.strs.download_dir.to_vec(),
            model_revision: v.strs.model_revision.to_vec(),
            radiance_home: v.strs.radiance_home.to_vec(),
            rope_scaling: v.strs.rope_scaling.to_vec(),
            kv_cache_dtype: v.strs.kv_cache_dtype.to_vec(),
            state_cache_dtype: v.strs.state_cache_dtype.to_vec(),
            placement: v.strs.placement.to_vec(),
            ngram_share_dir: v.strs.ngram_share_dir.to_vec(),
            ngram_disk_dir: v.strs.ngram_disk_dir.to_vec(),
            control_vector: v.strs.control_vector.to_vec(),
            control_vector_variant: v.strs.control_vector_variant.to_vec(),
            checkpoint_dir: v.strs.checkpoint_dir.to_vec(),
            checkpoint_io: v.strs.checkpoint_io.to_vec(),
            checkpoint_dtype: v.strs.checkpoint_dtype.to_vec(),
            checkpoint_policy: v.strs.checkpoint_policy.to_vec(),
            prefix_cache_save: v.strs.prefix_cache_save.to_vec(),
            prefill_model: v.strs.prefill_model.to_vec(),
            draft_depth_load_tok_ms: v.strs.draft_depth_load_tok_ms.to_vec(),
            draft_depth_load_row_ms: v.strs.draft_depth_load_row_ms.to_vec(),
            draft_depth_load_round_ms: v.strs.draft_depth_load_round_ms.to_vec(),
            draft_depth_load_jump_ms: v.strs.draft_depth_load_jump_ms.to_vec(),
            kld_record: v.strs.kld_record.to_vec(),
            kld_ref: v.strs.kld_ref.to_vec(),
            kld_lora: v.strs.kld_lora.to_vec(),
            kld_lora_sources: v.strs.kld_lora_sources.to_vec(),
            kld_corpus: v.strs.kld_corpus.to_vec(),
            calib_corpus: v.strs.calib_corpus.to_vec(),
            calib_dir: v.strs.calib_dir.to_vec(),
            kld_out: v.strs.kld_out.to_vec(),
            diagnose: v.strs.diagnose.to_vec(),
            diagnose_corpus: v.strs.diagnose_corpus.to_vec(),
            diagnose_baseline: v.strs.diagnose_baseline.to_vec(),
            host: v.strs.host.to_vec(),
            reasoning_effort: v.strs.reasoning_effort.to_vec(),
            api_key: v.strs.api_key.to_vec(),
            api_key_env: v.strs.api_key_env.to_vec(),
            served_model_name: v.strs.served_model_name.to_vec(),
            reasoning_format: v.strs.reasoning_format.to_vec(),
            generation_config: v.strs.generation_config.to_vec(),
            override_chat_template: v.strs.override_chat_template.to_vec(),
            debug_draft_oracle: v.strs.debug_draft_oracle.to_vec(),
            expert_stats: v.strs.expert_stats.to_vec(),
            expert_profile: v.strs.expert_profile.to_vec(),
            expert_split: v.strs.expert_split.to_vec(),
            weight_sidecar: v.strs.weight_sidecar.to_vec(),
            draft_expert_placement: v.strs.draft_expert_placement.to_vec(),
            lora_dir: v.strs.lora_dir.to_vec(),
            kernel_hierarchy: slice_strs(v.kernel_hierarchy, v.kernel_hierarchy_n),
            allow_hosts: slice_strs(v.allow_hosts, v.allow_hosts_n),
            trusted_proxies: slice_strs(v.trusted_proxies, v.trusted_proxies_n),
            diagnose_concurrency: if v.diagnose_concurrency.is_null() || v.diagnose_concurrency_n == 0
            {
                Vec::new()
            } else {
                std::slice::from_raw_parts(v.diagnose_concurrency, v.diagnose_concurrency_n).to_vec()
            },
            diagnose_prefill: if v.diagnose_prefill.is_null() || v.diagnose_prefill_n == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(v.diagnose_prefill, v.diagnose_prefill_n).to_vec()
            },
            lora_adapters: slice_pairs(v.lora_adapters, v.lora_adapters_n),
            lora_targets: slice_strs(v.lora_targets, v.lora_targets_n),
            dry_seq_breakers: if v.has_dry_seq_breakers {
                Some(slice_strs(v.dry_seq_breakers, v.dry_seq_breakers_n))
            } else {
                None
            },
            reasoning_effort_map: to_map(v.reasoning_effort_map, v.reasoning_effort_map_n),
            chat_template_kwargs: to_map(v.chat_template_kwargs, v.chat_template_kwargs_n),
            given: to_map(v.given, v.given_n),
        }
    }

    fn lora_enabled(&self) -> bool {
        !self.lora_adapters.is_empty() || self.sc.lora_max_loras > 0 || !self.lora_dir.is_empty()
    }

    fn lora_slots(&self) -> i32 {
        if self.sc.lora_max_loras >= 0 {
            self.sc.lora_max_loras
        } else if !self.lora_adapters.is_empty() {
            self.lora_adapters.len() as i32
        } else if !self.lora_dir.is_empty() {
            2
        } else {
            0
        }
    }

    fn kld(&self) -> bool {
        !self.kld_record.is_empty() || !self.kld_ref.is_empty()
    }

    fn calib(&self) -> bool {
        !self.calib_corpus.is_empty()
    }

    fn diagnose_mode(&self) -> bool {
        !self.diagnose.is_empty()
    }

    fn autodiagnose_mode(&self) -> bool {
        self.sc.autodiagnose
    }
}

// ================================================================== formatting & parsing helpers

fn onoff(b: bool) -> Vec<u8> {
    if b { b"on".to_vec() } else { b"off".to_vec() }
}

fn num_s(v: i64) -> Vec<u8> {
    v.to_string().into_bytes()
}

fn or_none(s: &[u8], none: &str) -> Vec<u8> {
    if s.is_empty() {
        none.as_bytes().to_vec()
    } else {
        s.to_vec()
    }
}

/// Formats `v` matching C `printf("%.*g", sig, v)`.
fn fmt_g(v: f64, sig: usize) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let neg = v < 0.0;
    let abs = v.abs();
    let exp = abs.log10().floor() as i32;
    let sig_i = sig.max(1) as i32;
    // Scale to [10^(sig-1), 10^sig) and round half-to-even via `format!("{:.0}", ...)`.
    let shift = sig_i - 1 - exp;
    let scale = 10f64.powi(shift);
    let rounded = (abs * scale).round();
    let mut digits = format!("{rounded:.0}");
    let mut actual_exp = exp;
    if digits.len() > sig {
        // Rounding carried over a power of 10 (e.g. 9.9999 -> 10.000).
        digits.pop();
        actual_exp += 1;
    }
    let prefix = if neg { "-" } else { "" };
    if actual_exp >= -4 && actual_exp < sig_i {
        // Fixed notation
        let dot_pos = actual_exp + 1;
        let mut s = if dot_pos <= 0 {
            let mut tmp = String::from("0.");
            for _ in 0..(-dot_pos) {
                tmp.push('0');
            }
            tmp.push_str(&digits);
            tmp
        } else if (dot_pos as usize) >= digits.len() {
            let mut tmp = digits;
            while tmp.len() < dot_pos as usize {
                tmp.push('0');
            }
            tmp
        } else {
            let (a, b) = digits.split_at(dot_pos as usize);
            format!("{a}.{b}")
        };
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        format!("{prefix}{s}")
    } else {
        // Scientific notation
        let first = &digits[..1];
        let mut frac = &digits[1..];
        while frac.ends_with('0') {
            frac = &frac[..frac.len() - 1];
        }
        if frac.is_empty() {
            format!("{prefix}{first}e{actual_exp:+03}")
        } else {
            format!("{prefix}{first}.{frac}e{actual_exp:+03}")
        }
    }
}

fn joined_map(m: &BTreeMap<Vec<u8>, Vec<u8>>, sep: &str) -> Vec<u8> {
    if m.is_empty() {
        return b"none".to_vec();
    }
    let mut s = Vec::new();
    for (k, v) in m {
        if !s.is_empty() {
            s.push(b',');
        }
        s.extend_from_slice(k);
        s.extend_from_slice(sep.as_bytes());
        s.extend_from_slice(v);
    }
    s
}

fn joined_vec(v: &[Vec<u8>], empty_label: &str) -> Vec<u8> {
    if v.is_empty() {
        return empty_label.as_bytes().to_vec();
    }
    let mut s = Vec::new();
    for e in v {
        if !s.is_empty() {
            s.push(b',');
        }
        s.extend_from_slice(e);
    }
    s
}

fn joined_ints(v: &[i32]) -> Vec<u8> {
    let mut s = Vec::new();
    for &n in v {
        if !s.is_empty() {
            s.push(b',');
        }
        s.extend_from_slice(&num_s(n as i64));
    }
    s
}

fn table_placement_name(p: i32) -> &'static str {
    match p {
        TP_VRAM => "vram",
        TP_RAM => "ram",
        TP_DISK => "disk",
        _ => "auto",
    }
}

fn parse_table_placement(v: &[u8]) -> Option<i32> {
    match v {
        b"auto" => Some(TP_AUTO),
        b"vram" => Some(TP_VRAM),
        b"ram" => Some(TP_RAM),
        b"disk" => Some(TP_DISK),
        _ => None,
    }
}

fn draft_window_name(w: i32) -> &'static str {
    if w == DW_ADAPTIVE {
        "adaptive"
    } else {
        "fixed"
    }
}

fn split_kernel_list(v: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for &c in v {
        if c == b',' || c == b':' {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn valid_fleet_name(v: &[u8]) -> bool {
    if v.is_empty() {
        return false;
    }
    for &ch in v {
        if ch == b':' || matches!(ch, b' ' | 0x09..=0x0D) || ch < 0x20 || ch == 0x7F {
            return false;
        }
    }
    true
}

fn rope_spec_parse(s: &[u8]) -> bool {
    if s.is_empty() || s == b"none" {
        return true;
    }
    let Some(rest) = s.strip_prefix(b"yarn:") else {
        return false;
    };
    let Ok(rest_str) = std::str::from_utf8(rest) else {
        return false;
    };
    let (factor_s, orig_opt) = match rest_str.split_once(':') {
        Some((f, o)) => (f, Some(o)),
        None => (rest_str, None),
    };
    let factor_trim = factor_s.trim_start_matches(|c: char| c.is_ascii_whitespace());
    if factor_trim.is_empty() || factor_trim.len() != factor_s.len() && false {
        return false;
    }
    let Ok(factor) = factor_trim.parse::<f64>() else {
        return false;
    };
    if !(factor > 1.0) || factor > 1e6 {
        return false;
    }
    if let Some(orig_s) = orig_opt {
        let orig_trim = orig_s.trim_start_matches(|c: char| c.is_ascii_whitespace());
        let Ok(orig) = orig_trim.parse::<i64>() else {
            return false;
        };
        if orig <= 0 {
            return false;
        }
    }
    true
}

fn draft_depth_parse_list(v: &[u8], cap: usize, lo: f64, hi: f64) -> bool {
    if v.is_empty() {
        return false;
    }
    let Ok(s) = std::str::from_utf8(v) else {
        return false;
    };
    let mut n = 0usize;
    for part in s.split(',') {
        if n >= cap {
            return false;
        }
        let trimmed = part.trim_start_matches(|c: char| c.is_ascii_whitespace());
        if trimmed.is_empty() {
            return false;
        }
        let Ok(val) = trimmed.parse::<f64>() else {
            return false;
        };
        if !(val >= lo && val <= hi) {
            return false;
        }
        n += 1;
    }
    n >= 1
}

fn parse_num_bytes(flag: &str, v: &[u8]) -> Result<f64, String> {
    let vs = String::from_utf8_lossy(v);
    let trimmed = vs.trim_start_matches(|c: char| c.is_ascii_whitespace());
    if !trimmed.is_empty() {
        if let Ok(d) = trimmed.parse::<f64>() {
            if d.is_finite() {
                return Ok(d);
            }
        }
    }
    Err(format!("{flag} takes a number, not '{vs}'"))
}

fn parse_int_bytes(flag: &str, v: &[u8], lo: i64, hi: i64) -> Result<i64, String> {
    let vs = String::from_utf8_lossy(v);
    let trimmed = vs.trim_start_matches(|c: char| c.is_ascii_whitespace());
    if trimmed.is_empty() {
        return Err(format!("{flag} takes a whole number, not '{vs}'"));
    }
    let n = match trimmed.parse::<i64>() {
        Ok(x) => x,
        Err(_) => return Err(format!("{flag} takes a whole number, not '{vs}'")),
    };
    if n < lo || n > hi {
        if lo > i32::MIN as i64 && (hi == i32::MAX as i64 || hi == i64::MAX) {
            return Err(format!("{flag} must be >= {lo}, not {n}"));
        }
        return Err(format!("{flag} must be in [{lo}, {hi}], not {n}"));
    }
    Ok(n)
}

fn parse_int_list_bytes(flag: &str, v: &[u8], lo: i64, hi: i64) -> Result<Vec<i32>, String> {
    let mut got = Vec::new();
    for part in v.split(|&b| b == b',') {
        let n = parse_int_bytes(flag, part, lo, hi)?;
        got.push(n as i32);
    }
    Ok(got)
}

fn default_sampler_value_ok(field: &str, v: f64) -> Result<(), String> {
    struct Row {
        field: &'static str,
        lo: f64,
        hi: f64,
        lo_open: bool,
        why: Option<&'static str>,
    }
    const ROWS: &[Row] = &[
        Row { field: "temperature", lo: 0.0, hi: 2.0, lo_open: false, why: None },
        Row { field: "top_p", lo: 0.0, hi: 1.0, lo_open: true, why: Some("must be in (0, 1]") },
        Row {
            field: "top_k",
            lo: 0.0,
            hi: f64::INFINITY,
            lo_open: false,
            why: Some("must be >= 0 (0 samples from the 1024 most likely tokens, the sampler's candidate width)"),
        },
        Row { field: "min_p", lo: 0.0, hi: 1.0, lo_open: false, why: None },
        Row { field: "typical_p", lo: 0.0, hi: 1.0, lo_open: true, why: Some("must be in (0, 1]") },
        Row { field: "presence_penalty", lo: -2.0, hi: 2.0, lo_open: false, why: None },
        Row { field: "frequency_penalty", lo: -2.0, hi: 2.0, lo_open: false, why: None },
        Row { field: "repetition_penalty", lo: 0.0, hi: f64::INFINITY, lo_open: true, why: Some("must be > 0") },
        Row { field: "repeat_last_n", lo: -1.0, hi: f64::INFINITY, lo_open: false, why: Some("must be >= -1") },
        Row { field: "xtc_probability", lo: 0.0, hi: 1.0, lo_open: false, why: None },
        Row { field: "xtc_threshold", lo: 0.0, hi: 1.0, lo_open: false, why: None },
        Row { field: "dry_base", lo: 1.0, hi: f64::INFINITY, lo_open: false, why: Some("must be >= 1") },
        Row { field: "dry_allowed_length", lo: 1.0, hi: f64::INFINITY, lo_open: false, why: Some("must be >= 1") },
        Row { field: "dry_penalty_last_n", lo: -1.0, hi: f64::INFINITY, lo_open: false, why: Some("must be >= -1") },
    ];
    for r in ROWS {
        if r.field != field {
            continue;
        }
        let ok = (if r.lo_open { v > r.lo } else { v >= r.lo }) && v <= r.hi;
        if ok {
            return Ok(());
        }
        return Err(match r.why {
            Some(w) => w.to_string(),
            None => format!("must be in [{}, {}], got {}", fmt_g(r.lo, 6), fmt_g(r.hi, 6), fmt_g(v, 6)),
        });
    }
    Ok(())
}

fn default_cidr_ok(v: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(v) else {
        return false;
    };
    let Some((net, pfx)) = s.split_once('/') else {
        return false;
    };
    if net.is_empty() || pfx.is_empty() || pfx.len() > 3 || !pfx.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Ok(bits) = pfx.parse::<i32>() else {
        return false;
    };
    if net.parse::<std::net::Ipv4Addr>().is_ok() {
        return (0..=32).contains(&bits);
    }
    if net.parse::<std::net::Ipv6Addr>().is_ok() {
        return (0..=128).contains(&bits);
    }
    false
}

// ================================================================== minimal JSON parser/dumper

enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn is_bool(&self) -> bool {
        matches!(self, JsonVal::Bool(_))
    }

    fn dump_into(&self, out: &mut String) {
        match self {
            JsonVal::Null => out.push_str("null"),
            JsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonVal::Int(i) => out.push_str(&i.to_string()),
            JsonVal::Uint(u) => out.push_str(&u.to_string()),
            JsonVal::Float(f) => {
                if !f.is_finite() {
                    out.push_str("null");
                } else {
                    let s = f.to_string();
                    out.push_str(&s);
                    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                        out.push_str(".0");
                    }
                }
            }
            JsonVal::Str(s) => json_dump_str(s.as_bytes(), out),
            JsonVal::Arr(a) => {
                out.push('[');
                for (i, el) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    el.dump_into(out);
                }
                out.push(']');
            }
            JsonVal::Obj(o) => {
                out.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    json_dump_str(k.as_bytes(), out);
                    out.push(':');
                    v.dump_into(out);
                }
                out.push('}');
            }
        }
    }
}

fn json_dump_str(bytes: &[u8], out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    let lossy = String::from_utf8_lossy(bytes);
    for ch in lossy.chars() {
        let code = ch as u32;
        if code < 0x20 {
            match ch {
                '\x08' => out.push_str("\\b"),
                '\x0C' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                _ => {
                    out.push_str("\\u00");
                    out.push(HEX[(code >> 4) as usize] as char);
                    out.push(HEX[(code & 15) as usize] as char);
                }
            }
        } else if ch == '"' {
            out.push_str("\\\"");
        } else if ch == '\\' {
            out.push_str("\\\\");
        } else {
            out.push(ch);
        }
    }
    out.push('"');
}

fn json_dump_str_array(arr: &[Vec<u8>]) -> Vec<u8> {
    let mut out = String::from("[");
    for (i, s) in arr.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_dump_str(s, &mut out);
    }
    out.push(']');
    out.into_bytes()
}

struct JsonParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn new(mut s: &'a [u8]) -> Self {
        if s.starts_with(&[0xEF, 0xBB, 0xBF]) {
            s = &s[3..];
        }
        Self { s, i: 0 }
    }

    fn skip_ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn parse_str(&mut self) -> Result<String, ()> {
        if self.i >= self.s.len() || self.s[self.i] != b'"' {
            return Err(());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.s.len() {
            let b = self.s[self.i];
            if b == b'"' {
                self.i += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.i += 1;
                if self.i >= self.s.len() {
                    return Err(());
                }
                let e = self.s[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.i + 4 > self.s.len() {
                            return Err(());
                        }
                        let hex = std::str::from_utf8(&self.s[self.i..self.i + 4]).map_err(|_| ())?;
                        let cp = u16::from_str_radix(hex, 16).map_err(|_| ())?;
                        self.i += 4;
                        let code = if (0xD800..=0xDBFF).contains(&cp) {
                            if self.i + 6 > self.s.len()
                                || self.s[self.i] != b'\\'
                                || self.s[self.i + 1] != b'u'
                            {
                                return Err(());
                            }
                            let hex2 = std::str::from_utf8(&self.s[self.i + 2..self.i + 6])
                                .map_err(|_| ())?;
                            let lo = u16::from_str_radix(hex2, 16).map_err(|_| ())?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(());
                            }
                            self.i += 6;
                            0x10000 + (((cp as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00))
                        } else if (0xDC00..=0xDFFF).contains(&cp) {
                            return Err(());
                        } else {
                            cp as u32
                        };
                        out.push(char::from_u32(code).ok_or(())?);
                    }
                    _ => return Err(()),
                }
                continue;
            }
            if b < 0x20 {
                return Err(());
            }
            if b < 0x80 {
                out.push(b as char);
                self.i += 1;
            } else {
                let len = match b {
                    0xC2..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF4 => 4,
                    _ => return Err(()),
                };
                if self.i + len > self.s.len() {
                    return Err(());
                }
                let st = std::str::from_utf8(&self.s[self.i..self.i + len]).map_err(|_| ())?;
                out.push_str(st);
                self.i += len;
            }
        }
        Err(())
    }

    fn parse_val(&mut self, depth: usize) -> Result<JsonVal, ()> {
        if depth > 1024 {
            return Err(());
        }
        self.skip_ws();
        if self.i >= self.s.len() {
            return Err(());
        }
        match self.s[self.i] {
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => {
                if self.s[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err(())
                }
            }
            b'f' => {
                if self.s[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err(())
                }
            }
            b'n' => {
                if self.s[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err(())
                }
            }
            b'[' => {
                self.i += 1;
                self.skip_ws();
                let mut arr = Vec::new();
                if self.i < self.s.len() && self.s[self.i] == b']' {
                    self.i += 1;
                    return Ok(JsonVal::Arr(arr));
                }
                loop {
                    arr.push(self.parse_val(depth + 1)?);
                    self.skip_ws();
                    if self.i >= self.s.len() {
                        return Err(());
                    }
                    if self.s[self.i] == b']' {
                        self.i += 1;
                        return Ok(JsonVal::Arr(arr));
                    }
                    if self.s[self.i] != b',' {
                        return Err(());
                    }
                    self.i += 1;
                }
            }
            b'{' => {
                self.i += 1;
                self.skip_ws();
                let mut obj: Vec<(String, JsonVal)> = Vec::new();
                if self.i < self.s.len() && self.s[self.i] == b'}' {
                    self.i += 1;
                    return Ok(JsonVal::Obj(obj));
                }
                loop {
                    self.skip_ws();
                    let k = self.parse_str()?;
                    self.skip_ws();
                    if self.i >= self.s.len() || self.s[self.i] != b':' {
                        return Err(());
                    }
                    self.i += 1;
                    let v = self.parse_val(depth + 1)?;
                    if let Some(existing) = obj.iter_mut().find(|(ek, _)| ek == &k) {
                        existing.1 = v;
                    } else {
                        obj.push((k, v));
                    }
                    self.skip_ws();
                    if self.i >= self.s.len() {
                        return Err(());
                    }
                    if self.s[self.i] == b'}' {
                        self.i += 1;
                        return Ok(JsonVal::Obj(obj));
                    }
                    if self.s[self.i] != b',' {
                        return Err(());
                    }
                    self.i += 1;
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = self.i;
                let neg = self.s[self.i] == b'-';
                if neg {
                    self.i += 1;
                    if self.i >= self.s.len() {
                        return Err(());
                    }
                }
                if self.s[self.i] == b'0' {
                    self.i += 1;
                } else if (b'1'..=b'9').contains(&self.s[self.i]) {
                    while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                } else {
                    return Err(());
                }
                let mut is_float = false;
                if self.i < self.s.len() && self.s[self.i] == b'.' {
                    is_float = true;
                    self.i += 1;
                    if self.i >= self.s.len() || !self.s[self.i].is_ascii_digit() {
                        return Err(());
                    }
                    while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                }
                if self.i < self.s.len() && (self.s[self.i] == b'e' || self.s[self.i] == b'E') {
                    is_float = true;
                    self.i += 1;
                    if self.i < self.s.len() && (self.s[self.i] == b'+' || self.s[self.i] == b'-')
                    {
                        self.i += 1;
                    }
                    if self.i >= self.s.len() || !self.s[self.i].is_ascii_digit() {
                        return Err(());
                    }
                    while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                }
                let num_str = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| ())?;
                if !is_float {
                    if neg {
                        if let Ok(iv) = num_str.parse::<i64>() {
                            return Ok(JsonVal::Int(iv));
                        }
                    } else if let Ok(uv) = num_str.parse::<u64>() {
                        return Ok(JsonVal::Uint(uv));
                    }
                }
                let fv = num_str.parse::<f64>().map_err(|_| ())?;
                if !fv.is_finite() {
                    return Err(());
                }
                Ok(JsonVal::Float(fv))
            }
            _ => Err(()),
        }
    }

    fn parse_whole(s: &'a [u8]) -> Result<JsonVal, ()> {
        let mut p = Self::new(s);
        let v = p.parse_val(0)?;
        p.skip_ws();
        if p.i != p.s.len() {
            return Err(());
        }
        Ok(v)
    }
}

// ================================================================== option table

type ParseFn = fn(flag: &str, v: &[u8], c: &mut Config, ctx: &mut ParseCtx) -> Result<(), String>;
type ShowFn = fn(c: &Config) -> Vec<u8>;

struct ParseCtx<'a> {
    pool_all: bool,
    log_level: i32,
    sampler_ok: Option<SamplerOkFn>,
    cidr_ok: Option<CidrOkFn>,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> ParseCtx<'a> {
    fn check_sampler(&self, flag: &str, field: &str, v: &[u8]) -> Result<f64, String> {
        let d = parse_num_bytes(flag, v)?;
        let vs = String::from_utf8_lossy(v);
        if let Some(cb) = self.sampler_ok {
            let c_field = CString::new(field).unwrap();
            let mut why = String::new();
            extern "C" fn collect_why(ctx: *mut c_void, ptr: *const u8, len: usize) {
                if ctx.is_null() || ptr.is_null() || len == 0 {
                    return;
                }
                unsafe {
                    let s = &mut *(ctx as *mut String);
                    let sl = std::slice::from_raw_parts(ptr, len);
                    s.push_str(&String::from_utf8_lossy(sl));
                }
            }
            if !cb(
                c_field.as_ptr(),
                d,
                collect_why,
                (&mut why as *mut String) as *mut c_void,
            ) {
                return Err(format!("{flag} {vs}: {field} {why}"));
            }
        } else if let Err(why) = default_sampler_value_ok(field, d) {
            return Err(format!("{flag} {vs}: {field} {why}"));
        }
        Ok(d)
    }

    fn check_sampler_int(&self, flag: &str, field: &str, v: &[u8]) -> Result<i32, String> {
        let n = parse_int_bytes(flag, v, i32::MIN as i64, i32::MAX as i64)?;
        let _ = self.check_sampler(flag, field, v)?;
        Ok(n as i32)
    }

    fn check_cidr(&self, v: &[u8]) -> bool {
        if let Some(cb) = self.cidr_ok {
            cb(v.as_ptr(), v.len())
        } else {
            default_cidr_ok(v)
        }
    }
}

struct OptDef {
    name: &'static str,
    name_c: &'static CStr,
    arg: Option<&'static str>,
    arg_c: Option<&'static CStr>,
    help: &'static str,
    help_c: &'static CStr,
    alias: Option<&'static str>,
    parse: Option<ParseFn>,
    show: Option<ShowFn>,
}

macro_rules! opt_def {
    ($name:literal, None, $help:literal, $alias:expr, $parse:expr, $show:expr) => {
        OptDef {
            name: $name,
            name_c: unsafe { CStr::from_bytes_with_nul_unchecked(concat!($name, "\0").as_bytes()) },
            arg: None,
            arg_c: None,
            help: $help,
            help_c: unsafe { CStr::from_bytes_with_nul_unchecked(concat!($help, "\0").as_bytes()) },
            alias: $alias,
            parse: $parse,
            show: $show,
        }
    };
    ($name:literal, $arg:literal, $help:literal, $alias:expr, $parse:expr, $show:expr) => {
        OptDef {
            name: $name,
            name_c: unsafe { CStr::from_bytes_with_nul_unchecked(concat!($name, "\0").as_bytes()) },
            arg: Some($arg),
            arg_c: Some(unsafe {
                CStr::from_bytes_with_nul_unchecked(concat!($arg, "\0").as_bytes())
            }),
            help: $help,
            help_c: unsafe { CStr::from_bytes_with_nul_unchecked(concat!($help, "\0").as_bytes()) },
            alias: $alias,
            parse: $parse,
            show: $show,
        }
    };
}

const K_TEMPLATE_OWN_NAMES: &[&str] = &[
    "messages",
    "tools",
    "bos_token",
    "eos_token",
    "add_generation_prompt",
];

fn parse_template_kwargs(v: &[u8], out: &mut BTreeMap<Vec<u8>, Vec<u8>>) -> Result<(), String> {
    let vs = String::from_utf8_lossy(v);
    let mut src = String::from("--chat-template-kwargs");
    let text_bytes: Vec<u8> = if v.first() == Some(&b'@') {
        let path_bytes = &v[1..];
        let path_lossy = String::from_utf8_lossy(path_bytes);
        let path_str = std::str::from_utf8(path_bytes)
            .map_err(|_| format!("--chat-template-kwargs {vs}: cannot read {path_lossy}"))?;
        let data = std::fs::read(path_str)
            .map_err(|_| format!("--chat-template-kwargs {vs}: cannot read {path_lossy}"))?;
        src.push(' ');
        src.push_str(&path_lossy);
        data
    } else {
        v.to_vec()
    };
    let Ok(JsonVal::Obj(members)) = JsonParser::parse_whole(&text_bytes) else {
        return Err(format!(
            "{src} takes a JSON object, such as '{{\"enable_thinking\": false}}'"
        ));
    };
    for (k, val) in members {
        for &own in K_TEMPLATE_OWN_NAMES {
            if k == own {
                return Err(format!(
                    "{src}: '{own}' is set by the server for every request and cannot be a template variable"
                ));
            }
        }
        if k == "enable_thinking" && !val.is_bool() {
            return Err(format!("{src}: enable_thinking takes true or false"));
        }
        let mut dumped = String::new();
        val.dump_into(&mut dumped);
        out.insert(k.into_bytes(), dumped.into_bytes());
    }
    Ok(())
}

fn parse_dry_breakers(v: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let vs = String::from_utf8_lossy(v);
    let Ok(JsonVal::Arr(elems)) = JsonParser::parse_whole(v) else {
        return Err(format!(
            "--dry-sequence-breakers takes a JSON array of strings, such as '[\"\\n\", \":\"]', not '{vs}'"
        ));
    };
    let mut out = Vec::with_capacity(elems.len());
    for e in elems {
        match e {
            JsonVal::Str(s) => out.push(s.into_bytes()),
            _ => {
                return Err(format!(
                    "--dry-sequence-breakers takes a JSON array of strings, such as '[\"\\n\", \":\"]', not '{vs}'"
                ));
            }
        }
    }
    if out.len() > K_DRY_MAX_BREAKERS {
        return Err(format!(
            "--dry-sequence-breakers holds {} strings; the sampler takes at most {K_DRY_MAX_BREAKERS}",
            out.len()
        ));
    }
    Ok(out)
}

const K_OPTS: &[OptDef] = &[
    opt_def!(
        "--model",
        "PATH",
        "the .rad container, a checkpoint served as it stands, or a\nHugging Face repo id (owner/name), fetched before startup",
        None,
        Some(|_, v, c, _| { c.model = v.to_vec(); Ok(()) }),
        Some(|c| c.model.clone())
    ),
    opt_def!(
        "--download-dir",
        "DIR",
        "where a repo id is fetched to; default\n$XDG_CACHE_HOME/radiance/hf, else ~/.cache/radiance/hf",
        None,
        Some(|_, v, c, _| { c.download_dir = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.download_dir, "the XDG cache (~/.cache/radiance/hf)"))
    ),
    opt_def!(
        "--model-revision",
        "REV",
        "the hub revision -- a branch, tag, full commit sha or refs/pr/N --\na repo id is fetched at; default the repo's moving main branch",
        None,
        Some(|_, v, c, _| { c.model_revision = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.model_revision, "the repo's main branch"))
    ),
    opt_def!(
        "--radiance-home",
        "DIRS",
        "where kernels/, architectures/ and quantizers/ live; several\nhomes separated by ':' are searched in order, the first winning",
        None,
        Some(|_, v, c, _| { c.radiance_home = v.to_vec(); Ok(()) }),
        Some(|c| c.radiance_home.clone())
    ),
    opt_def!(
        "--kernels",
        "LIST",
        "the kernel libraries to use, separated by ',' or ':', first wins; unnamed ones are not loaded. Default: every library found",
        None,
        Some(|_, v, c, _| { c.kernel_hierarchy = split_kernel_list(v); Ok(()) }),
        Some(|c| joined_vec(&c.kernel_hierarchy, "every library found"))
    ),
    opt_def!(
        "--tp",
        "N",
        "tensor-parallel ranks",
        None,
        Some(|f, v, c, _| { c.sc.tp = parse_int_bytes(f, v, 1, i32::MAX as i64)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.tp as i64))
    ),
    opt_def!(
        "--tp-wire",
        "MODE",
        "cross-rank all-reduce payload: exact (default) or wht6, a\nlossy wire: rotated 6-bit at 2 ranks, tiered int8 at 3\nand 4, none at 8",
        None,
        Some(|f, v, c, _| {
            if v == b"wht6" { c.sc.tp_wire_exact = 0; Ok(()) }
            else if v == b"exact" { c.sc.tp_wire_exact = 1; Ok(()) }
            else { Err(format!("{f} takes exact or wht6, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.tp_wire_exact != 0 { b"exact".to_vec() } else { b"wht6".to_vec() })
    ),
    opt_def!(
        "--tp-wire-min-kb",
        "N",
        "smallest all-reduce, in KiB, the lossy wire is used for",
        None,
        Some(|f, v, c, _| { c.sc.tp_wire_min_kb = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }),
        Some(|c| num_s(c.sc.tp_wire_min_kb))
    ),
    opt_def!(
        "--shard-trunk",
        "MODE",
        "auto (default) | on | off -- shard replicated shared expert\nacross ranks (auto weighs bytes saved vs collectives; off when drafting)",
        None,
        Some(|_, v, c, _| {
            if v == b"auto" { c.sc.shard_trunk = 0; Ok(()) }
            else if v == b"on" { c.sc.shard_trunk = 1; Ok(()) }
            else if v == b"off" { c.sc.shard_trunk = -1; Ok(()) }
            else { Err(format!("--shard-trunk takes auto, on or off, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.shard_trunk > 0 { b"on".to_vec() } else if c.sc.shard_trunk < 0 { b"off".to_vec() } else { b"auto".to_vec() })
    ),
    opt_def!(
        "--shard-attn",
        "MODE",
        "auto (default) | on | off -- shard attention heads across\nattn_world (auto weighs bytes saved vs collectives; off when drafting)",
        None,
        Some(|_, v, c, _| {
            if v == b"auto" { c.sc.shard_attn = 0; Ok(()) }
            else if v == b"on" { c.sc.shard_attn = 1; Ok(()) }
            else if v == b"off" { c.sc.shard_attn = -1; Ok(()) }
            else { Err(format!("--shard-attn takes auto, on or off, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.shard_attn > 0 { b"on".to_vec() } else if c.sc.shard_attn < 0 { b"off".to_vec() } else { b"auto".to_vec() })
    ),
    opt_def!(
        "--tp-attn-split",
        "MODE",
        "heads (default) | rows -- how a prefill-sized step's\nattention splits over the ranks: rows gives each rank all\nheads of its rows, a faster prefill for the projections at\nfull width on every card; not bit-identical to heads",
        None,
        Some(|f, v, c, _| {
            if v == b"heads" { c.sc.tp_attn_rows = 0; Ok(()) }
            else if v == b"rows" { c.sc.tp_attn_rows = 1; Ok(()) }
            else { Err(format!("{f} takes heads or rows, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.tp_attn_rows != 0 { b"rows".to_vec() } else { b"heads".to_vec() })
    ),
    opt_def!(
        "--weight-prefetch",
        "MODE",
        "on (default) | off -- read a GEMM's weight into the cache\nbeside the collective before it; off for an engine that\nshares its cards with another server",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.weight_prefetch = true; Ok(()) }
            else if v == b"off" { c.sc.weight_prefetch = false; Ok(()) }
            else { Err(format!("{f} takes on or off, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.weight_prefetch))
    ),
    opt_def!(
        "--p2p",
        "MODE",
        "how the collectives reach the other cards: auto (default)\nasks the driver, on requires peer access and stops without\nit, off exchanges through pinned host memory",
        None,
        Some(|_, v, c, _| {
            if v == b"auto" { c.sc.p2p = RAD_P2P_AUTO; Ok(()) }
            else if v == b"on" { c.sc.p2p = RAD_P2P_ON; Ok(()) }
            else if v == b"off" { c.sc.p2p = RAD_P2P_OFF; Ok(()) }
            else { Err(format!("--p2p takes auto, on or off, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| match c.sc.p2p {
            RAD_P2P_ON => b"on".to_vec(),
            RAD_P2P_OFF => b"off".to_vec(),
            _ => b"auto".to_vec(),
        })
    ),
    opt_def!(
        "--max-num-batched-tokens",
        "N",
        "the largest token count one step may carry",
        None,
        Some(|f, v, c, _| { c.sc.max_tok = parse_int_bytes(f, v, 1, i64::MAX)?; Ok(()) }),
        Some(|c| num_s(c.sc.max_tok))
    ),
    opt_def!(
        "--busy-prefill-chunk",
        "MODE",
        "a prefill chunk's share of a step that has other work: auto\n(default) leaves decode rows and new requests their room,\noff takes the whole step, N holds the chunk to N tokens",
        None,
        Some(|f, v, c, _| {
            if v == b"auto" { c.sc.busy_prefill_chunk = -1; Ok(()) }
            else if v == b"off" { c.sc.busy_prefill_chunk = 0; Ok(()) }
            else { c.sc.busy_prefill_chunk = parse_int_bytes(f, v, 1, i64::MAX)?; Ok(()) }
        }),
        Some(|c| if c.sc.busy_prefill_chunk < 0 { b"auto".to_vec() } else if c.sc.busy_prefill_chunk == 0 { b"off".to_vec() } else { num_s(c.sc.busy_prefill_chunk) })
    ),
    opt_def!(
        "--prefill-interleave",
        "N",
        "decode-only steps after each prefill chunk while other\nsequences decode, at most 64; auto fits them in a quarter\nof the chunk step's time, auto:SHARE in SHARE of it (0-4];\n0 lets every step carry a chunk; served default auto:1\n(0 under --deterministic, KL mode, generators)",
        None,
        Some(|f, v, c, _| {
            c.sc.prefill_interleave_set = true;
            if v == b"auto" {
                c.sc.prefill_interleave = -1;
                c.sc.prefill_interleave_share = 0.25;
                return Ok(());
            }
            if let Some(rest) = v.strip_prefix(b"auto:") {
                let vs = String::from_utf8_lossy(v);
                let rs = String::from_utf8_lossy(rest);
                let trimmed = rs.trim_start_matches(|ch: char| ch.is_ascii_whitespace());
                if let Ok(sh) = trimmed.parse::<f64>() {
                    if sh > 0.0 && sh <= 4.0 {
                        c.sc.prefill_interleave = -1;
                        c.sc.prefill_interleave_share = sh;
                        return Ok(());
                    }
                }
                return Err(format!("--prefill-interleave {vs}: auto:SHARE takes a share in (0, 4]"));
            }
            c.sc.prefill_interleave = parse_int_bytes(f, v, 0, 64)?;
            Ok(())
        }),
        Some(|c| if c.sc.prefill_interleave > 0 {
            num_s(c.sc.prefill_interleave)
        } else if c.sc.prefill_interleave < 0 {
            format!("auto:{:.6}", c.sc.prefill_interleave_share).into_bytes()
        } else {
            b"off".to_vec()
        })
    ),
    opt_def!(
        "--mixed-step-target-ms",
        "N",
        "soft duration target in milliseconds for a mixed prefill/decode\nstep. The scheduler learns an aggregate prefill cap from\ncompleted mixed steps; 0 (default) is off",
        None,
        Some(|f, v, c, _| { c.sc.mixed_step_target_ms = parse_int_bytes(f, v, 0, 60000)?; Ok(()) }),
        Some(|c| if c.sc.mixed_step_target_ms > 0 { num_s(c.sc.mixed_step_target_ms) } else { b"off".to_vec() })
    ),
    opt_def!(
        "--long-prefill-token-threshold",
        "N",
        "cap a long prefill's chunk at N tokens when other\nrequests exist; adaptive floor budget/eligible; 0 (default) off",
        None,
        Some(|f, v, c, _| { c.sc.long_prefill_token_threshold = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }),
        Some(|c| if c.sc.long_prefill_token_threshold > 0 { num_s(c.sc.long_prefill_token_threshold) } else { b"0 (off)".to_vec() })
    ),
    opt_def!(
        "--prefill-room-gate",
        "MODE",
        "on: a fresh prefill starts only when its whole prompt plus one\ndecode position fits beside every runner; off (the default)\nadmits a prompt when its first chunk fits",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.prefill_room_gate = true; Ok(()) }
            else if v == b"off" { c.sc.prefill_room_gate = false; Ok(()) }
            else { Err(format!("{f} takes on or off, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.prefill_room_gate))
    ),
    opt_def!(
        "--preempt-wait-ms",
        "N",
        "how long a preempted prefill may wait for the whole-\nrecompute gate before reclaiming cache blocks and\npreempting the lowest-priority running request; 0\n(default 5000) falls back on the next step",
        None,
        Some(|f, v, c, _| { c.sc.preempt_wait_ms = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }),
        Some(|c| num_s(c.sc.preempt_wait_ms))
    ),
    opt_def!(
        "--sched-policy",
        "MODE",
        "latency (default): waiting requests are admitted in arrival\norder; throughput: the one with the least prefill left after\nits prefix-cache hit first, so cached sessions keep decoding.\nRequest priority still comes first in both",
        None,
        Some(|_, v, c, _| {
            if v == b"latency" { c.sc.sched_policy = SCHED_LATENCY; Ok(()) }
            else if v == b"throughput" { c.sc.sched_policy = SCHED_THROUGHPUT; Ok(()) }
            else { Err(format!("--sched-policy takes latency or throughput -- got '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.sched_policy == SCHED_THROUGHPUT { b"throughput".to_vec() } else { b"latency".to_vec() })
    ),
    opt_def!(
        "--sched-max-wait-ms",
        "N",
        "throughput: a request waiting this long goes ahead of\nevery request of its priority (default 120000)",
        None,
        Some(|f, v, c, _| { c.sc.sched_max_wait_ms = parse_int_bytes(f, v, 1, i64::MAX)?; Ok(()) }),
        Some(|c| num_s(c.sc.sched_max_wait_ms))
    ),
    opt_def!(
        "--max-num-seqs",
        "N",
        "the largest number of sequences one step may carry",
        None,
        Some(|f, v, c, _| { c.sc.max_seqs = parse_int_bytes(f, v, 1, i64::MAX)?; Ok(()) }),
        Some(|c| num_s(c.sc.max_seqs))
    ),
    opt_def!(
        "--max-model-len",
        "N",
        "context bound; 0 takes the model's training context",
        None,
        Some(|f, v, c, _| { c.sc.max_ctx = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }),
        Some(|c| if c.sc.max_ctx > 0 { num_s(c.sc.max_ctx) } else { b"0 (the model's training context)".to_vec() })
    ),
    opt_def!(
        "--rope-scaling",
        "SPEC",
        "yarn:FACTOR[:ORIG]: static YaRN over the container's own rotary\nkeys, no reconvert (docs/YARN.md); none: off",
        None,
        Some(|_, v, c, _| {
            if v.is_empty() || !rope_spec_parse(v) {
                return Err(format!(
                    "--rope-scaling takes yarn:FACTOR (above 1) with an optional :ORIG trained length, or none -- got '{}'",
                    String::from_utf8_lossy(v)
                ));
            }
            c.rope_scaling = v.to_vec();
            Ok(())
        }),
        Some(|c| or_none(&c.rope_scaling, "the checkpoint's own"))
    ),
    opt_def!(
        "--gpu-memory-mib",
        "N",
        "VRAM claimed on every card; the rest is left unclaimed.\nNot with --gpu-headroom-mib",
        None,
        Some(|f, v, c, _| { c.sc.gpu_memory_mib = parse_int_bytes(f, v, 1, i64::MAX)?; Ok(()) }),
        Some(|c| if c.sc.gpu_memory_mib > 0 { num_s(c.sc.gpu_memory_mib) } else { b"0 (use --gpu-headroom-mib)".to_vec() })
    ),
    opt_def!(
        "--gpu-headroom-mib",
        "N",
        "VRAM left unclaimed on every card (default 96).\nNot with --gpu-memory-mib",
        Some("--gpu-headroom"),
        Some(|f, v, c, _| { c.sc.gpu_headroom_mib = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }),
        Some(|c| num_s(c.sc.gpu_headroom_mib))
    ),
    opt_def!(
        "--kv-cache-dtype",
        "T",
        "bf16 (default) | i8 | i6r | i4r | fp8 -- i8 halves what a\ntoken of context costs: K and V as int8 with one scale each per\ntoken and head. i6r/i4r: the rotated caches at 6/4-bit codes,\n3/4 and half of i8's bytes, where a plugin serves them. fp8\n(E4M3): GLM-5.3's latent cache; DeepSeek-V4.1's compressed\nlatent and index keys, exact (the bf16 cache's bits)",
        None,
        Some(|_, v, c, _| {
            let vs = String::from_utf8_lossy(v);
            if v == b"fp8_v4" || v == b"k6_v4" {
                return Err(format!(
                    "--kv-cache-dtype {vs}: the packed caches are no longer served; i8 is the 8-bit cache (int8 K and V, a scale each per token and head)"
                ));
            }
            if !matches!(v, b"bf16" | b"i8" | b"i6r" | b"i4r" | b"fp8") {
                return Err(format!("--kv-cache-dtype takes bf16, i8, i6r, i4r or fp8, not '{vs}'"));
            }
            c.kv_cache_dtype = v.to_vec();
            Ok(())
        }),
        Some(|c| c.kv_cache_dtype.clone())
    ),
    opt_def!(
        "--state-cache-dtype",
        "T",
        "f32 (default) | f16 -- the recurrent state cache (delta net):\nf16 halves the state pool, its checkpoints and its traffic,\nand is lossy; the qwen35 plugins serve it",
        None,
        Some(|f, v, c, _| {
            if matches!(v, b"f32" | b"f16") {
                c.state_cache_dtype = v.to_vec();
                Ok(())
            } else {
                Err(format!("{f} takes f32 or f16, not '{}'", String::from_utf8_lossy(v)))
            }
        }),
        Some(|c| c.state_cache_dtype.clone())
    ),
    opt_def!(
        "--kv-resident",
        "N",
        "stream the sparse attention group's KV from host memory,\n                                    keeping N tokens of it in a VRAM ring (0, the default, is\n                                    off). Raised to 32768 and to what one decode step selects;\n                                    a ring that covers the context (sequences x\n                                    --max-model-len) streams nothing",
        None,
        Some(|f, v, c, _| { c.sc.kv_resident = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }),
        Some(|c| if c.sc.kv_resident > 0 { num_s(c.sc.kv_resident) } else { b"0 (off)".to_vec() })
    ),
    opt_def!(
        "--kv-host-tokens",
        "N",
        "with --kv-resident: the tokens all sequences together keep in\n                                    the streamed group's host mirror (0, the default, is\n                                    --max-num-seqs x --max-model-len). At least --max-model-len\n                                    plus one step; a full mirror evicts the prefix cache, then\n                                    preempts",
        None,
        Some(|f, v, c, _| { c.sc.kv_host_tokens = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }),
        Some(|c| if c.sc.kv_host_tokens > 0 { num_s(c.sc.kv_host_tokens) } else { b"0 (--max-num-seqs x --max-model-len)".to_vec() })
    ),
    opt_def!(
        "--host-pool-mib",
        "N",
        "pinned host tier for weights, in all: the ranks of a model\n                                    pin equal shares of it (N / --tp each)",
        None,
        Some(|f, v, c, ctx| {
            c.sc.host_pool_mib = parse_int_bytes(f, v, 0, i64::MAX)?;
            ctx.pool_all = true;
            Ok(())
        }),
        Some(|c| num_s(c.sc.host_pool_mib * (c.sc.tp.max(1) as i64)))
    ),
    opt_def!(
        "--host-headroom-mib",
        "N",
        "host RAM to leave free for the system when radiance\n                                    pins its host memory at startup (default 4096)",
        None,
        Some(|f, v, c, _| { c.sc.host_headroom_mib = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }),
        Some(|c| num_s(c.sc.host_headroom_mib))
    ),
    opt_def!(
        "--embedding-placement",
        "WHERE",
        "ram (default) | vram: where the token embedding lives. ram\n                                    pins it in host memory beside --host-pool-mib, read over the\n                                    link in place; by default a model whose output head reads the\n                                    table, or a host without the memory, keeps it on the card",
        None,
        Some(|_, v, c, _| {
            let p = parse_table_placement(v);
            if p != Some(TP_RAM) && p != Some(TP_VRAM) {
                if p == Some(TP_AUTO) {
                    return Err("--embedding-placement auto was removed: ram, the default, holds the table in pinned host memory, and vram keeps it on the card".to_string());
                }
                return Err(format!("--embedding-placement takes ram or vram, not '{}'", String::from_utf8_lossy(v)));
            }
            c.sc.embedding_placement = p.unwrap();
            c.sc.embedding_placement_given = true;
            Ok(())
        }),
        Some(|c| table_placement_name(c.sc.embedding_placement).as_bytes().to_vec())
    ),
    opt_def!(
        "--vision-tower-placement",
        "WHERE",
        "vram (default) | ram: where the encoder towers live (the\n                                    vision tower; the audio encoder too). ram pins them in host\n                                    memory beside --host-pool-mib, read over the link once an\n                                    image, and gives their VRAM to the KV cache",
        None,
        Some(|_, v, c, _| {
            let p = parse_table_placement(v);
            if p != Some(TP_RAM) && p != Some(TP_VRAM) {
                return Err(format!("--vision-tower-placement takes vram or ram, not '{}'", String::from_utf8_lossy(v)));
            }
            c.sc.tower_placement = p.unwrap();
            Ok(())
        }),
        Some(|c| table_placement_name(c.sc.tower_placement).as_bytes().to_vec())
    ),
    opt_def!(
        "--ngram-placement",
        "WHERE",
        "auto (default) | vram | ram | disk: where an n-gram\n                                    embedding table lives (Qwen3.8-Flash-Next: 47.7 GiB).\n                                    vram puts all of it on every card; ram copies it into\n                                    host memory at load, pinned for the cards to read\n                                    (locked, where only a host kernel reads it); disk reads\n                                    its rows from the container on the host. auto takes the\n                                    first of the three that holds it. ram=DIR makes the\n                                    pinned copy a file in DIR (a tmpfs) mapped shared, so\n                                    two engines on separate cards hold one table: the\n                                    first fills it, the last to exit deletes it",
        None,
        Some(|f, v, c, _| {
            let mut share_dir = Vec::new();
            let mut disk_dir = Vec::new();
            let p = if let Some(rest) = v.strip_prefix(b"ram=") {
                if rest.is_empty() {
                    return Err("--ngram-placement ram= needs a directory: ram=DIR, the tmpfs that holds the shared table".to_string());
                }
                share_dir = rest.to_vec();
                TP_RAM
            } else if let Some(rest) = v.strip_prefix(b"disk=") {
                if rest.is_empty() {
                    return Err("--ngram-placement disk= needs a directory: disk=DIR, where the table is read from its own file".to_string());
                }
                disk_dir = rest.to_vec();
                TP_DISK
            } else if let Some(p) = parse_table_placement(v) {
                p
            } else {
                return Err(format!("{f} takes auto, vram, ram, ram=DIR, disk or disk=DIR, not '{}'", String::from_utf8_lossy(v)));
            };
            c.ngram_share_dir = share_dir;
            c.ngram_disk_dir = disk_dir;
            c.sc.ngram_placement = p;
            Ok(())
        }),
        Some(|c| {
            let mut v = table_placement_name(c.sc.ngram_placement).as_bytes().to_vec();
            let dir = if c.ngram_share_dir.is_empty() { &c.ngram_disk_dir } else { &c.ngram_share_dir };
            if !dir.is_empty() {
                v.push(b'=');
                v.extend_from_slice(dir);
            }
            v
        })
    ),
    opt_def!(
        "--weights-disk-tier",
        None,
        "read weights that fit neither VRAM nor the host pool from the\n                                    container on disk (O_DIRECT) -- the file tier, units on\n                                    Tier::SSD; a routed expert is read a layer at\n                                    a time, so a step is paced by the drive",
        None,
        Some(|_, _, c, _| { c.sc.weights_disk_tier = true; Ok(()) }),
        Some(|c| onoff(c.sc.weights_disk_tier))
    ),
    opt_def!(
        "--prefix-cache-mib",
        "N",
        "copy finished conversations' KV to host memory, up to N MiB,\n                                    so their VRAM can go to experts and a return restores\n                                    instead of re-prefilling. A full tier drops its least\n                                    recently used entries. 0 is off. Off while a KV group\n                                    streams (--kv-resident)",
        None,
        Some(|f, v, c, _| { c.sc.prefix_cache_mib = parse_int_bytes(f, v, 0, i32::MAX as i64)?; Ok(()) }),
        Some(|c| if c.sc.prefix_cache_mib > 0 { num_s(c.sc.prefix_cache_mib) } else { b"0 (off)".to_vec() })
    ),
    opt_def!(
        "--prefix-cache-ttl",
        "S",
        "seconds a cached conversation no request uses is kept, in VRAM\n                                    or host memory (default 3600). 0 keeps it until the memory\n                                    is wanted",
        None,
        Some(|f, v, c, _| { c.sc.prefix_cache_ttl = parse_int_bytes(f, v, 0, i32::MAX as i64)?; Ok(()) }),
        Some(|c| if c.sc.prefix_cache_ttl == 0 { b"0 (never)".to_vec() } else { format!("{} s", c.sc.prefix_cache_ttl).into_bytes() })
    ),
    opt_def!(
        "--prefix-cache-save",
        "FILE",
        "keep the prefix cache across a graceful restart: on SIGTERM\n                                    or an unload, write the host tier and the checkpoint slots\n                                    to FILE; at start, load it if the model, build and KV\n                                    layout match, then delete it. Nothing is written while\n                                    serving. Needs --prefix-cache-mib",
        None,
        Some(|_, v, c, _| { c.prefix_cache_save = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.prefix_cache_save, "off"))
    ),
    opt_def!(
        "--prefill-model",
        "NAME",
        "disaggregated prefill: prompts of this model are computed by\n                                    the model NAME (the same container on other cards) and\n                                    generated from here, so a long prompt never holds up\n                                    the sequences decoding. Needs --prefix-cache-mib here\n                                    and there, and --handoff-pool-mib there",
        None,
        Some(|_, v, c, _| { c.prefill_model = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.prefill_model, "(none)"))
    ),
    opt_def!(
        "--handoff-pool-mib",
        "N",
        "disaggregated prefill, the prefill end: N MiB of pinned host\n                                    memory for computed prompts on their way to the model\n                                    that generates from them. 0 is off",
        None,
        Some(|f, v, c, _| { c.sc.handoff_pool_mib = parse_int_bytes(f, v, 0, i32::MAX as i64)?; Ok(()) }),
        Some(|c| if c.sc.handoff_pool_mib > 0 { num_s(c.sc.handoff_pool_mib) } else { b"0 (off)".to_vec() })
    ),
    opt_def!(
        "--handoff-p2p-mib",
        "N",
        "disaggregated prefill, the decode end: N MiB per decode card\n                                    of VRAM staging for direct GPU-to-GPU P2P KV handoff\n                                    (posted writes from prefill into decode VRAM). 0 is off",
        None,
        Some(|f, v, c, _| { c.sc.handoff_p2p_mib = parse_int_bytes(f, v, 0, i32::MAX as i64)?; Ok(()) }),
        Some(|c| if c.sc.handoff_p2p_mib > 0 { num_s(c.sc.handoff_p2p_mib) } else { b"0 (off)".to_vec() })
    ),
    opt_def!(
        "--handoff-min-tokens",
        "N",
        "disaggregated prefill: the shortest prefix handed over\n                                    (default 1024); a shorter prompt is computed where it\n                                    is generated",
        None,
        Some(|f, v, c, _| { c.sc.handoff_min_tokens = parse_int_bytes(f, v, 1, i32::MAX as i64)?; Ok(()) }),
        Some(|c| num_s(c.sc.handoff_min_tokens))
    ),
    opt_def!(
        "--handoff-mixed-quant",
        None,
        "disaggregated quantization: allow --prefill-model to serve\n                                    a different container of the same architecture, vocabulary\n                                    and KV/state layout (default off)",
        None,
        Some(|_, _, c, _| { c.sc.handoff_mixed_quant = true; Ok(()) }),
        Some(|c| onoff(c.sc.handoff_mixed_quant))
    ),
    opt_def!(
        "--lora",
        "ADAPTER",
        "NAME=PATH: serve a LoRA adapter beside the base model\n                                    (repeatable). A text model takes a PEFT directory and\n                                    serves it as model NAME; an image or video generator takes\n                                    a .safetensors file (kohya, ComfyUI, PEFT, LyCORIS) that\n                                    a request names in `loras`. The base stays as it is",
        None,
        Some(|_, v, c, _| {
            let Some(eq) = v.iter().position(|&b| b == b'=') else {
                return Err(format!("--lora wants NAME=PATH, got '{}'", String::from_utf8_lossy(v)));
            };
            if eq == 0 || eq + 1 >= v.len() {
                return Err(format!("--lora wants NAME=PATH, got '{}'", String::from_utf8_lossy(v)));
            }
            c.lora_adapters.push((v[..eq].to_vec(), v[eq + 1..].to_vec()));
            Ok(())
        }),
        Some(|c| {
            if c.lora_adapters.is_empty() {
                return b"none".to_vec();
            }
            let mut o = Vec::new();
            for (n, p) in &c.lora_adapters {
                if !o.is_empty() {
                    o.extend_from_slice(b", ");
                }
                o.extend_from_slice(n);
                o.push(b'=');
                o.extend_from_slice(p);
            }
            o
        })
    ),
    opt_def!(
        "--lora-dir",
        "DIR",
        "image and video generators: a request may name any\n                                    NAME.safetensors under DIR in `loras`, opened when first\n                                    asked for",
        None,
        Some(|_, v, c, _| { c.lora_dir = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.lora_dir, "none"))
    ),
    opt_def!(
        "--max-loras",
        "N",
        "adapter slots resident at once (default: the number of\n                                    --lora, 2 with --lora-dir alone). A text model's slot holds\n                                    one adapter, a generator's one request's combination",
        None,
        Some(|f, v, c, _| { c.sc.lora_max_loras = parse_int_bytes(f, v, 0, 64)? as i32; Ok(()) }),
        Some(|c| if c.lora_enabled() { num_s(c.lora_slots() as i64) } else { b"0 (off)".to_vec() })
    ),
    opt_def!(
        "--max-lora-rank",
        "R",
        "the rank each slot is sized for (default 16 for a text\n                                    model, 64 for a generator); a text model's larger adapter is\n                                    refused, a generator's larger combination truncated",
        None,
        Some(|f, v, c, _| { c.sc.lora_max_rank = parse_int_bytes(f, v, 1, 512)? as i32; Ok(()) }),
        Some(|c| if c.sc.lora_max_rank > 0 { num_s(c.sc.lora_max_rank as i64) } else { b"auto (16 text, 64 generator)".to_vec() })
    ),
    opt_def!(
        "--lora-target-modules",
        "LIST",
        "comma-separated HF module leaf names adapters may\n                                    target (q_proj,k_proj,...). Default: what the --lora\n                                    adapters target. Needed with --max-loras and no --lora",
        None,
        Some(|_, v, c, _| {
            let mut leaves = BTreeSet::new();
            let mut cur = Vec::new();
            for &ch in v {
                if ch == b',' {
                    if !cur.is_empty() {
                        leaves.insert(std::mem::take(&mut cur));
                    }
                } else if ch.is_ascii_alphanumeric() || ch == b'_' {
                    cur.push(ch);
                } else if ch != b' ' {
                    return Err(format!(
                        "--lora-target-modules takes module leaf names (q_proj,k_proj,...); '{}' holds '{}'",
                        String::from_utf8_lossy(v),
                        ch as char
                    ));
                }
            }
            if !cur.is_empty() {
                leaves.insert(cur);
            }
            if leaves.is_empty() {
                return Err("--lora-target-modules names no module".to_string());
            }
            c.lora_targets = leaves.into_iter().collect();
            Ok(())
        }),
        Some(|c| joined_vec(&c.lora_targets, if c.lora_enabled() { "the adapters' own" } else { "-" }))
    ),
    opt_def!(
        "--placement",
        "MODE",
        "all_vram | layer_offload | expert_tiered | auto",
        None,
        Some(|_, v, c, _| {
            if !matches!(v, b"all_vram" | b"layer_offload" | b"expert_tiered" | b"auto") {
                return Err(format!(
                    "--placement takes all_vram, layer_offload, expert_tiered or auto, not '{}'",
                    String::from_utf8_lossy(v)
                ));
            }
            c.placement = v.to_vec();
            Ok(())
        }),
        Some(|c| c.placement.clone())
    ),
    opt_def!(
        "--control-vector",
        "MODE",
        "off | on | disabled: load the control-vector file found\n                                    for this model and start requests off (off) or on (on).\n                                    disabled -- the default, also with no flag at all -- loads\n                                    nothing: no projection op is declared, and a request that\n                                    asks for the vector is refused",
        None,
        Some(|f, v, c, _| {
            if matches!(v, b"off" | b"on" | b"disabled") {
                c.control_vector = v.to_vec();
                c.sc.control_vector_given = true;
                Ok(())
            } else {
                Err(format!("{f} takes off, on or disabled, not '{}'", String::from_utf8_lossy(v)))
            }
        }),
        Some(|c| c.control_vector.clone())
    ),
    opt_def!(
        "--control-vector-slots",
        "N",
        "hold N control vectors (1..64; 0, the default: one, found\n                                    at startup), uploaded, re-tuned and deleted while serving\n                                    (/admin/control-vectors); a request's `control_vector` names\n                                    one. A file found at startup fills the slot `default`.\n                                    Implies --control-vector off. Uploads are not kept across\n                                    a restart or an unload",
        None,
        Some(|f, v, c, _| { c.sc.control_vector_slots = parse_int_bytes(f, v, 0, K_CVEC_MAX_SLOTS)? as i32; Ok(()) }),
        Some(|c| if c.sc.control_vector_slots > 0 { num_s(c.sc.control_vector_slots as i64) } else { b"0 (one vector, found at startup)".to_vec() })
    ),
    opt_def!(
        "--control-vector-variant",
        "NAME",
        "list MODEL:NAME, a name of this model whose\n                                    requests run with the control vector on; the model's\n                                    own name keeps --control-vector's default. Needs\n                                    --control-vector off or on",
        None,
        Some(|_, v, c, _| {
            if !valid_fleet_name(v) {
                return Err(format!(
                    "--control-vector-variant takes a name with no ':' or whitespace -- got '{}'",
                    String::from_utf8_lossy(v)
                ));
            }
            c.control_vector_variant = v.to_vec();
            Ok(())
        }),
        Some(|c| or_none(&c.control_vector_variant, "none: no variant listed"))
    ),
    opt_def!(
        "--deterministic",
        None,
        "pin placement to the plan the loader made, so the resident\n                                    set cannot change under the heat engine. The sampler is\n                                    already order-independent and needs no pinning; note that\n                                    this does NOT make the engine bit-reproducible across\n                                    batch positions -- see spec §19",
        None,
        Some(|_, _, c, _| { c.sc.deterministic = true; Ok(()) }),
        Some(|c| onoff(c.sc.deterministic))
    ),
    opt_def!(
        "--copyless-residents",
        None,
        "keep a host copy of every movable expert for life (seeded\n                                    at load), so a demotion is a copyless drop with no device-\n                                    to-host traffic. The host pool must hold the whole expert\n                                    plane. Off by default (classic overflow pool)",
        None,
        Some(|_, _, c, _| { c.sc.copyless_residents = true; Ok(()) }),
        Some(|c| onoff(c.sc.copyless_residents))
    ),
    opt_def!(
        "--checkpoint-interval",
        "N",
        "linear-attention state checkpoint interval, in tokens",
        None,
        Some(|f, v, c, _| { c.sc.checkpoint_interval = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }),
        Some(|c| num_s(c.sc.checkpoint_interval))
    ),
    opt_def!(
        "--prefill-span",
        "N",
        "checkpoint intervals one step may carry of a prefill alone\n                                    in its step, from the prompt's second interval on (default\n                                    1); needs --max-num-batched-tokens of N intervals. Prompts\n                                    prefilling side by side with nothing decoding take such\n                                    steps one at a time, the fewest tokens left first. Every\n                                    other step is planned at the budget less the extra\n                                    intervals, and the checkpoints inside a span are not\n                                    written",
        None,
        Some(|f, v, c, _| { c.sc.prefill_span = parse_int_bytes(f, v, 1, i32::MAX as i64)?; Ok(()) }),
        Some(|c| num_s(c.sc.prefill_span))
    ),
    opt_def!(
        "--prefill-span-pass",
        "MODE",
        "piece (default) | step -- the routed (MoE) block's pass of a\n                                    spanned step: a pass an interval, or one pass over the\n                                    whole step where the model runs such a step serially\n                                    (Flash-Next at one or two ranks). Each expert's weight is\n                                    then read once for all the step's rows; the arena grows by\n                                    the expert planes' extra rows and the output differs from\n                                    piece passes at tie level. Needs --prefill-span above 1",
        None,
        Some(|f, v, c, _| {
            if v == b"step" { c.sc.prefill_span_step = true; Ok(()) }
            else if v == b"piece" { c.sc.prefill_span_step = false; Ok(()) }
            else { Err(format!("{f} takes piece or step, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.prefill_span_step { b"step".to_vec() } else { b"piece".to_vec() })
    ),
    opt_def!(
        "--prefill-tail-snapshot",
        "MODE",
        "on (default): a prompt's last chunk ends where the\n                                    next turn's linear-state snapshot goes (prefix resume\n                                    nearest), leaving its last tokens a step of their own (a\n                                    lone spanned prefill on a model that snapshots inside a step\n                                    takes it inside the chunk, no step more); off: the last chunk\n                                    runs to the prompt's end, one step fewer, and a next turn\n                                    resumes up to an interval earlier",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.prefill_tail_snapshot = true; Ok(()) }
            else if v == b"off" { c.sc.prefill_tail_snapshot = false; Ok(()) }
            else { Err(format!("{f} takes on or off, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.prefill_tail_snapshot))
    ),
    opt_def!(
        "--prefill-span-first",
        "MODE",
        "off (default) | on -- whether a lone prefill may span from\n                                    its first token; on: the first interval rides the span (its\n                                    rows read QSA's selection, the same keys as the dense pass\n                                    below the exactness bound, summed in another order)",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.prefill_span_first = true; Ok(()) }
            else if v == b"off" { c.sc.prefill_span_first = false; Ok(()) }
            else { Err(format!("{f} takes on or off, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.prefill_span_first))
    ),
    opt_def!(
        "--prefill-span-min",
        "N",
        "the shortest prompt, in tokens, a prefill spans for: auto\n                                    (default) is 8 intervals where routed experts are read from\n                                    host memory and 0 elsewhere; 0 spans every lone prefill",
        None,
        Some(|f, v, c, _| {
            if v == b"auto" { c.sc.prefill_span_min = -1; Ok(()) }
            else { c.sc.prefill_span_min = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }
        }),
        Some(|c| if c.sc.prefill_span_min < 0 { b"auto".to_vec() } else { num_s(c.sc.prefill_span_min) })
    ),
    opt_def!(
        "--checkpoint-slots",
        "N",
        "linear-state or sliding-window snapshots the server holds in\n                                    total, in pinned host memory. Default `auto`: what\n                                    --checkpoint-policy keeps for a --max-model-len session, plus\n                                    one, for each of --max-num-seqs, within an eighth of host\n                                    memory. N fixes the total; 0 keeps none",
        None,
        Some(|f, v, c, _| {
            if v == b"auto" { c.sc.checkpoint_slots = -1; return Ok(()); }
            if v.is_empty() || !v.iter().all(|b| b.is_ascii_digit()) {
                return Err(format!("--checkpoint-slots takes auto or a whole number, not '{}'", String::from_utf8_lossy(v)));
            }
            c.sc.checkpoint_slots = parse_int_bytes(f, v, 0, i64::MAX)?;
            Ok(())
        }),
        Some(|c| if c.sc.checkpoint_slots < 0 { b"auto".to_vec() } else { num_s(c.sc.checkpoint_slots) })
    ),
    opt_def!(
        "--checkpoint-dtype",
        "T",
        "f32 (default) | bf16 | f16 -- the precision a snapshot\n                                    stores an f32 recurrent state in. bf16 and f16 about\n                                    halve a slot, so the same memory holds about twice the\n                                    snapshots; a resume then rounds the state once. The live\n                                    state is not narrowed",
        None,
        Some(|_, v, c, _| {
            if !matches!(v, b"f32" | b"bf16" | b"f16") {
                return Err(format!("--checkpoint-dtype takes f32, bf16 or f16, not '{}'", String::from_utf8_lossy(v)));
            }
            c.checkpoint_dtype = v.to_vec();
            Ok(())
        }),
        Some(|c| c.checkpoint_dtype.clone())
    ),
    opt_def!(
        "--checkpoint-dir",
        "DIR",
        "back checkpoint slots with a named sparse file\n                                    radiance-ckpt-PID-N.bin in DIR instead of holding every\n                                    slot in pinned host RAM. Only a 2-slot pinned staging ring\n                                    uses host RAM; empty (default) keeps all slots in pinned\n                                    host RAM",
        None,
        Some(|_, v, c, _| { c.checkpoint_dir = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.checkpoint_dir, "none: pinned host RAM"))
    ),
    opt_def!(
        "--checkpoint-io",
        "MODE",
        "I/O mode for --checkpoint-dir: direct (default, O_DIRECT)\n                                    or buffered (Linux page cache)",
        None,
        Some(|f, v, c, _| {
            if matches!(v, b"direct" | b"buffered") {
                c.checkpoint_io = v.to_vec();
                Ok(())
            } else {
                Err(format!("{f} takes direct or buffered, not '{}'", String::from_utf8_lossy(v)))
            }
        }),
        Some(|c| c.checkpoint_io.clone())
    ),
    opt_def!(
        "--no-prefix-cache",
        None,
        "disable prefix caching",
        None,
        Some(|_, _, c, _| { c.sc.prefix_cache = false; Ok(()) }),
        Some(|c| if c.sc.prefix_cache { b"not given: prefix caching on".to_vec() } else { b"prefix caching off".to_vec() })
    ),
    opt_def!(
        "--checkpoint-draft-window",
        None,
        "keep a block drafter's own sliding-window KV in the checkpoint\n                                    slots of a model with linear state (no effect elsewhere), so\n                                    a prefix hit restores it rather than re-prefilling for it.\n                                    One drafter window more pinned host memory per slot (fewer\n                                    auto slots). Needs the prefix cache",
        None,
        Some(|_, _, c, _| { c.sc.checkpoint_draft_window = true; Ok(()) }),
        Some(|c| onoff(c.sc.checkpoint_draft_window))
    ),
    opt_def!(
        "--prefix-resume",
        "MODE",
        "where a prefix hit resumes: exact (default) only where\n                                    an idle server's cold prefill of the prompt starts a\n                                    chunk, so the hit answers bit-identically to a cold run;\n                                    nearest at the deepest snapshot, up to a chunk less to\n                                    re-prefill",
        None,
        Some(|f, v, c, _| {
            if v == b"exact" { c.sc.prefix_exact = true; Ok(()) }
            else if v == b"nearest" { c.sc.prefix_exact = false; Ok(()) }
            else { Err(format!("{f} takes exact or nearest, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.prefix_exact { b"exact".to_vec() } else { b"nearest".to_vec() })
    ),
    opt_def!(
        "--checkpoint-policy",
        "NAME",
        "which snapshots a session retains: geometric-backoff (default), tip-only, keep-all",
        None,
        Some(|f, v, c, _| {
            if matches!(v, b"geometric-backoff" | b"tip-only" | b"keep-all") {
                c.checkpoint_policy = v.to_vec();
                Ok(())
            } else {
                Err(format!("{f} takes geometric-backoff, tip-only or keep-all, not '{}'", String::from_utf8_lossy(v)))
            }
        }),
        Some(|c| c.checkpoint_policy.clone())
    ),
    opt_def!(
        "--num-speculative-tokens",
        "N",
        "speculative window; 0 disables. Default `auto`: the drafter's\n                                    own operating point, which the plugin states. A container\n                                    with no draft head is unaffected -- auto resolves to 0.",
        None,
        Some(|f, v, c, _| {
            if v == b"auto" { c.sc.n_spec = -1; Ok(()) }
            else { c.sc.n_spec = parse_int_bytes(f, v, 0, i32::MAX as i64)? as i32; Ok(()) }
        }),
        Some(|c| if c.sc.n_spec < 0 { b"auto".to_vec() } else { num_s(c.sc.n_spec as i64) })
    ),
    opt_def!(
        "--spec-ngram",
        "K",
        "speculate by prompt lookup alone: up to K drafts a step\n                                    copied from what followed the latest earlier occurrence of\n                                    the sequence's last n tokens (no weights, no draft pass).\n                                    Sets the window to K; a draft head the container carries is\n                                    not loaded. A proposal is verified only when its record\n                                    says it pays at the measured step cost. 0 (default) off",
        None,
        Some(|f, v, c, _| { c.sc.spec_ngram = parse_int_bytes(f, v, 0, 64)? as i32; Ok(()) }),
        Some(|c| if c.sc.spec_ngram > 0 { num_s(c.sc.spec_ngram as i64) } else { b"0 (off)".to_vec() })
    ),
    opt_def!(
        "--spec-ngram-min",
        "N",
        "shortest pattern prompt lookup matches (default 2)",
        None,
        Some(|f, v, c, _| { c.sc.spec_ngram_min = parse_int_bytes(f, v, 1, 15)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.spec_ngram_min as i64))
    ),
    opt_def!(
        "--spec-ngram-max",
        "N",
        "longest pattern prompt lookup matches, tried first\n(default 4, at most 15)",
        None,
        Some(|f, v, c, _| { c.sc.spec_ngram_max = parse_int_bytes(f, v, 1, 15)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.spec_ngram_max as i64))
    ),
    opt_def!(
        "--draft-window",
        "MODE",
        "fixed | adaptive: how many drafts each sequence carries. fixed drafts\n                                    --num-speculative-tokens every step; adaptive makes that\n                                    the ceiling and follows each sequence's acceptance and the\n                                    measured step cost (a draft head, or prompt lookup alone). Default fixed",
        None,
        Some(|_, v, c, _| {
            if v == b"fixed" { c.sc.draft_window = DW_FIXED; Ok(()) }
            else if v == b"adaptive" { c.sc.draft_window = DW_ADAPTIVE; Ok(()) }
            else { Err(format!("--draft-window takes fixed or adaptive, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| draft_window_name(c.sc.draft_window).as_bytes().to_vec())
    ),
    opt_def!(
        "--draft-short-from",
        "N",
        "a block drafter that also serves a shorter block runs it\nfrom N decoding sequences on (0 never): the long block pays\nat one sequence, the short one at many. auto (the default):\nnever for a chain, from 2 for a tree drafter",
        None,
        Some(|f, v, c, _| {
            if v == b"auto" { c.sc.draft_short_from = -1; Ok(()) }
            else { c.sc.draft_short_from = parse_int_bytes(f, v, 0, i32::MAX as i64)?; Ok(()) }
        }),
        Some(|c| if c.sc.draft_short_from < 0 { b"auto".to_vec() } else if c.sc.draft_short_from == 0 { b"0 (never)".to_vec() } else { num_s(c.sc.draft_short_from) })
    ),
    opt_def!(
        "--draft-max-lanes",
        "K",
        "a block drafter drafts only while at most K sequences decode;\nabove K the scheduler runs the plain target step for all of\nthem (the drafter's context pass still runs, so drafting\nresumes at once when load falls back to K). Steps gated off\nare counted in radiance:draft_gated_steps_total. 0 (default)\nnever gates",
        None,
        Some(|f, v, c, _| { c.sc.draft_max_lanes = parse_int_bytes(f, v, 0, i32::MAX as i64)?; Ok(()) }),
        Some(|c| if c.sc.draft_max_lanes > 0 { num_s(c.sc.draft_max_lanes) } else { b"0 (no gating)".to_vec() })
    ),
    opt_def!(
        "--draft-depth0",
        "MODE",
        "off (default) | on -- under --draft-window adaptive the window\nmay also choose depth 0: no query pass and no verify row, the\nplain step (a block drafter's context pass still runs), where\nthe measured plain step emits more tokens a millisecond than\nthe drafting depth. The output is the same",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.draft_depth0 = true; Ok(()) }
            else if v == b"off" { c.sc.draft_depth0 = false; Ok(()) }
            else { Err(format!("{f} takes off or on, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.draft_depth0))
    ),
    opt_def!(
        "--draft-probe",
        "N",
        "with --draft-depth0 on, a step at the drafting depth every N\ncycles at depth 0 keeps its estimate measured (default 16,\n2 to 4096)",
        None,
        Some(|f, v, c, _| { c.sc.draft_probe = parse_int_bytes(f, v, 2, 4096)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.draft_probe as i64))
    ),
    opt_def!(
        "--draft-probe-backoff",
        "N",
        "with --draft-depth0 on, each probe that leaves depth 0 in place\ndoubles the probe interval, up to N doublings; a move starts it\nover. 0 (default) keeps the interval, at most 8",
        None,
        Some(|f, v, c, _| { c.sc.draft_probe_backoff = parse_int_bytes(f, v, 0, 8)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.draft_probe_backoff as i64))
    ),
    opt_def!(
        "--draft-hybrid",
        "MODE",
        "off (default) | on -- beside a chain draft head (serial or\nblock, not a tree), a sequence whose prompt lookup matches at\nleast --draft-hybrid-match tokens back verifies the lookup's\nproposal instead of the head's, and its next step is planned\nafter the commit. The output is the same",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.draft_hybrid = true; Ok(()) }
            else if v == b"off" { c.sc.draft_hybrid = false; Ok(()) }
            else { Err(format!("{f} takes off or on, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.draft_hybrid))
    ),
    opt_def!(
        "--draft-hybrid-match",
        "N",
        "the lookup match --draft-hybrid needs, in tokens (default 8,\n1 to 256)",
        None,
        Some(|f, v, c, _| { c.sc.draft_hybrid_match = parse_int_bytes(f, v, 1, 256)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.draft_hybrid_match as i64))
    ),
    opt_def!(
        "--dspark-walk",
        "MODE",
        "off (default) | on -- DeepSeek-V4.1's DSpark drafter walks its\nMarkov tables over the whole vocabulary, as the reference\nimplementation does, instead of re-ranking the draft head's top\ncandidates. The trunk verifies, so the output is the same",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.dspark_walk = true; Ok(()) }
            else if v == b"off" { c.sc.dspark_walk = false; Ok(()) }
            else { Err(format!("{f} takes off or on, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.dspark_walk))
    ),
    opt_def!(
        "--draft-min-accept",
        "X",
        "a block drafter stops drafting for a sequence whose smoothed\ntokens per verify step (1 + accepted drafts) falls below X,\nand resumes above X + 0.4. A plain step gives 1 token, so X\nis a value above 1 at which a draft step pays for its extra\ncost; that depends on the model and the load, so measure it.\nWhile stopped, one block is proposed after 128 generated\ntokens (doubling after each failed try, up to 1024) to\nmeasure again; the context pass keeps running. Counted in\nradiance:draft_acc_gated_steps_total. 0 (default) never gates",
        None,
        Some(|f, v, c, _| {
            let d = parse_num_bytes(f, v)?;
            let vs = String::from_utf8_lossy(v);
            if !(0.0..=16.0).contains(&d) {
                return Err(format!("--draft-min-accept must be in [0, 16] tokens per verify step, not '{vs}'"));
            }
            if d > 0.0 && d <= 1.0 {
                return Err(format!("--draft-min-accept {vs} never gates: a verify yields at least 1 token; give 0 (off) or a value above 1"));
            }
            c.sc.draft_min_accept = d;
            Ok(())
        }),
        Some(|c| if c.sc.draft_min_accept > 0.0 { fmt_g(c.sc.draft_min_accept, 6).into_bytes() } else { b"0 (no gating)".to_vec() })
    ),
    opt_def!(
        "--draft-coupling",
        "MODE",
        "off (default) | on -- a linear MTP drafter or DFlash2's walk\n                                    samples each proposal from its own shortlist and the sampler\n                                    couples the target's draw to it: more accepted drafts on sampled\n                                    requests, the same output law, other tokens than off for a fixed\n                                    seed",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.draft_coupling = true; Ok(()) }
            else if v == b"off" { c.sc.draft_coupling = false; Ok(()) }
            else { Err(format!("{f} takes off or on, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.draft_coupling))
    ),
    opt_def!(
        "--draft-verify",
        "MODE",
        "token (default, alias rowwise) | block | traversal -- how a coupled draft chain is\n                                    verified: token decides each row on its own (maximal coupling);\n                                    block decides the whole chain at once (Block Verification, arXiv\n                                    2403.10444; switches --draft-coupling on); traversal decides a\n                                    root-to-leaf path bottom-up (Traversal Verification, arXiv\n                                    2505.12398; needs --draft-coupling on). The same output law in\n                                    every mode, more drafts accepted per step in block and traversal",
        None,
        Some(|_, v, c, _| {
            if v == b"token" || v == b"rowwise" {
                c.sc.draft_verify_block = false;
                c.sc.draft_verify_traversal = false;
                Ok(())
            } else if v == b"block" {
                c.sc.draft_verify_block = true;
                c.sc.draft_verify_traversal = false;
                Ok(())
            } else if v == b"traversal" {
                c.sc.draft_verify_block = false;
                c.sc.draft_verify_traversal = true;
                Ok(())
            } else {
                Err(format!("--draft-verify takes token (rowwise), block or traversal, not '{}'", String::from_utf8_lossy(v)))
            }
        }),
        Some(|c| if c.sc.draft_verify_block { b"block".to_vec() } else if c.sc.draft_verify_traversal { b"traversal".to_vec() } else { b"token".to_vec() })
    ),
    opt_def!(
        "--draft-depth",
        "MODE",
        "fixed (default) | adaptive -- a coupled serial chain stops within\n                                    the step once the product of the head's probabilities along it falls\n                                    below --draft-depth-stop, and the next verify carries only the drafts\n                                    made (1 .. --draft-depth-max). Same output law (the rule reads the\n                                    draft's own laws only); switches --draft-coupling on (an explicit\n                                    off is refused) and needs --draft-window fixed (both choose the\n                                    depth, so they are not served together)",
        None,
        Some(|f, v, c, _| {
            if v == b"adaptive" { c.sc.draft_depth_adaptive = true; Ok(()) }
            else if v == b"fixed" { c.sc.draft_depth_adaptive = false; Ok(()) }
            else { Err(format!("{f} takes fixed or adaptive, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.draft_depth_adaptive { b"adaptive".to_vec() } else { b"fixed".to_vec() })
    ),
    opt_def!(
        "--draft-depth-max",
        "N",
        "--draft-depth adaptive: the deepest chain (default 0 =\nnum-speculative-tokens)",
        None,
        Some(|f, v, c, _| { c.sc.draft_depth_max = parse_int_bytes(f, v, 0, 16)? as i32; Ok(()) }),
        Some(|c| if c.sc.draft_depth_max > 0 { num_s(c.sc.draft_depth_max as i64) } else { b"auto".to_vec() })
    ),
    opt_def!(
        "--draft-depth-min",
        "N",
        "--draft-depth adaptive: rounds that always run (default 1)",
        None,
        Some(|f, v, c, _| { c.sc.draft_depth_min = parse_int_bytes(f, v, 1, 16)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.draft_depth_min as i64))
    ),
    opt_def!(
        "--draft-depth-stop",
        "P",
        "--draft-depth adaptive: the chain goes on while its confidence\nis at least P (default 0.85)",
        None,
        Some(|f, v, c, _| {
            let d = parse_num_bytes(f, v).ok().filter(|&d| (0.0..=1.0).contains(&d));
            let Some(d) = d else {
                return Err(format!("{f} takes a probability in [0, 1], not '{}'", String::from_utf8_lossy(v)));
            };
            c.sc.draft_depth_stop = d;
            Ok(())
        }),
        Some(|c| fmt_g(c.sc.draft_depth_stop, 6).into_bytes())
    ),
    opt_def!(
        "--draft-depth-lag",
        "K",
        "--draft-depth adaptive: rounds the decision trails the chain,\n0 or 1 (default 1: the host decides while the next round runs)",
        None,
        Some(|f, v, c, _| { c.sc.draft_depth_lag = parse_int_bytes(f, v, 0, 1)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.draft_depth_lag as i64))
    ),
    opt_def!(
        "--draft-depth-stat",
        "S",
        "--draft-depth adaptive: top (default, each round's largest\nprobability) | path (the probability of the token it drew)",
        None,
        Some(|f, v, c, _| {
            if v == b"top" { c.sc.draft_depth_stat = 0; Ok(()) }
            else if v == b"path" { c.sc.draft_depth_stat = 1; Ok(()) }
            else { Err(format!("{f} takes top or path, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.draft_depth_stat != 0 { b"path".to_vec() } else { b"top".to_vec() })
    ),
    opt_def!(
        "--draft-depth-load",
        "MODE",
        "off (default) | on -- --draft-depth adaptive with several sequences\n                                    in a step: draft round j only for the rows whose expected accepted\n                                    drafts pay their verify\n                                    rows, the kernel tile they open and the round, at the measured\n                                    throughput; fewer sequences than --draft-depth-load-from keep the\n                                    stop rule. Same output law",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.draft_depth_load = true; Ok(()) }
            else if v == b"off" { c.sc.draft_depth_load = false; Ok(()) }
            else { Err(format!("{f} takes off or on, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.draft_depth_load))
    ),
    opt_def!(
        "--draft-depth-load-from",
        "N",
        "--draft-depth-load: the fewest drafting sequences of a step the\nload-aware rule decides (default 5)",
        None,
        Some(|f, v, c, _| { c.sc.draft_depth_load_from = parse_int_bytes(f, v, 2, 64)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.draft_depth_load_from as i64))
    ),
    opt_def!(
        "--draft-depth-load-min",
        "N",
        "--draft-depth-load: rounds a load-aware step always runs (default 2)",
        None,
        Some(|f, v, c, _| { c.sc.draft_depth_load_min = parse_int_bytes(f, v, 1, 16)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.draft_depth_load_min as i64))
    ),
    opt_def!(
        "--draft-depth-load-late",
        "MODE",
        "on (default) | off -- --draft-depth-load: choose each row's verified\ndrafts again when the next verify is issued, from the laws read by then",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.draft_depth_load_late = true; Ok(()) }
            else if v == b"off" { c.sc.draft_depth_load_late = false; Ok(()) }
            else { Err(format!("{f} takes off or on, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.draft_depth_load_late))
    ),
    opt_def!(
        "--draft-depth-load-calib",
        "MODE",
        "--draft-depth-load: online (default; acceptance by confidence,\n                                    throughput and row/round/tile prices follow the running server) |\n                                    static (the built-in or given tables only)",
        None,
        Some(|f, v, c, _| {
            if v == b"online" { c.sc.draft_depth_load_online = true; Ok(()) }
            else if v == b"static" { c.sc.draft_depth_load_online = false; Ok(()) }
            else { Err(format!("{f} takes online or static, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| if c.sc.draft_depth_load_online { b"online".to_vec() } else { b"static".to_vec() })
    ),
    opt_def!(
        "--draft-depth-load-tok-ms",
        "LIST",
        "--draft-depth-load: tokens a millisecond by drafting sequences\n1..8, comma-separated (a short list repeats its last; default built in)",
        None,
        Some(|f, v, c, _| {
            if !v.is_empty() && !draft_depth_parse_list(v, K_LOAD_SEQS, 1e-6, 1000.0) {
                return Err(format!("{f} takes 1..{K_LOAD_SEQS} comma-separated positive numbers, not '{}'", String::from_utf8_lossy(v)));
            }
            c.draft_depth_load_tok_ms = v.to_vec();
            Ok(())
        }),
        Some(|c| or_none(&c.draft_depth_load_tok_ms, "builtin"))
    ),
    opt_def!(
        "--draft-depth-load-row-ms",
        "LIST",
        "--draft-depth-load: a verify row's milliseconds, by drafting\nsequences 1..8",
        None,
        Some(|f, v, c, _| {
            if !v.is_empty() && !draft_depth_parse_list(v, K_LOAD_SEQS, 1e-6, 1000.0) {
                return Err(format!("{f} takes 1..{K_LOAD_SEQS} comma-separated positive numbers, not '{}'", String::from_utf8_lossy(v)));
            }
            c.draft_depth_load_row_ms = v.to_vec();
            Ok(())
        }),
        Some(|c| or_none(&c.draft_depth_load_row_ms, "builtin"))
    ),
    opt_def!(
        "--draft-depth-load-round-ms",
        "LIST",
        "--draft-depth-load: a draft round's milliseconds, by drafting\nsequences 1..8",
        None,
        Some(|f, v, c, _| {
            if !v.is_empty() && !draft_depth_parse_list(v, K_LOAD_SEQS, 1e-6, 1000.0) {
                return Err(format!("{f} takes 1..{K_LOAD_SEQS} comma-separated positive numbers, not '{}'", String::from_utf8_lossy(v)));
            }
            c.draft_depth_load_round_ms = v.to_vec();
            Ok(())
        }),
        Some(|c| or_none(&c.draft_depth_load_round_ms, "builtin"))
    ),
    opt_def!(
        "--draft-depth-load-jump-ms",
        "LIST",
        "--draft-depth-load: what a verify of more than 16, 32, 48, 64\nrows costs on top, in milliseconds (four numbers)",
        None,
        Some(|f, v, c, _| {
            if !v.is_empty() && !draft_depth_parse_list(v, K_JUMPS, 0.0, 1000.0) {
                return Err(format!("{f} takes 1..{K_JUMPS} comma-separated non-negative numbers, not '{}'", String::from_utf8_lossy(v)));
            }
            c.draft_depth_load_jump_ms = v.to_vec();
            Ok(())
        }),
        Some(|c| or_none(&c.draft_depth_load_jump_ms, "builtin"))
    ),
    opt_def!(
        "--draft-suffix",
        "MODE",
        "off (default) | on -- SuffixDecoding as a step selector on a serial head's chain: when the\nsequence's last --draft-suffix-min-match tokens occurred earlier in\nits own prompt ++ output, a host-built step verifies the earlier\ncontinuation (a chain, up to --draft-suffix-max rows) instead of the\nhead's draft. Lossless; works beside the fixed chain, --draft-verify\ntraversal and --draft-depth adaptive, not --draft-verify block",
        None,
        Some(|f, v, c, _| {
            if v == b"on" { c.sc.draft_suffix = true; Ok(()) }
            else if v == b"off" { c.sc.draft_suffix = false; Ok(()) }
            else { Err(format!("{f} takes off or on, not '{}'", String::from_utf8_lossy(v))) }
        }),
        Some(|c| onoff(c.sc.draft_suffix))
    ),
    opt_def!(
        "--draft-suffix-min-match",
        "L",
        "shortest suffix match that selects a suffix step (default 6)",
        None,
        Some(|f, v, c, _| { c.sc.draft_suffix_min_match = parse_int_bytes(f, v, 1, 12)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.draft_suffix_min_match as i64))
    ),
    opt_def!(
        "--draft-suffix-max",
        "N",
        "most rows of a suffix step (default 7; the verify window becomes\nmax(--num-speculative-tokens, N), the head still drafts its own)",
        None,
        Some(|f, v, c, _| { c.sc.draft_suffix_max = parse_int_bytes(f, v, 1, 32)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.draft_suffix_max as i64))
    ),
    opt_def!(
        "--draft-suffix-min-score",
        "D",
        "cut the suffix chain where its path score (the product of the\nfollower frequencies along it, SuffixDecoding's D) falls under D\n(default 0.3)",
        None,
        Some(|f, v, c, _| {
            let d = parse_num_bytes(f, v).ok().filter(|&d| (0.0..=1.0).contains(&d));
            let Some(d) = d else {
                return Err(format!("{f} takes a number in [0, 1], not '{}'", String::from_utf8_lossy(v)));
            };
            c.sc.draft_suffix_min_score = d as f32;
            Ok(())
        }),
        Some(|c| fmt_g(c.sc.draft_suffix_min_score as f64, 6).into_bytes())
    ),
    opt_def!(
        "--draft-model",
        "PATH",
        "NOT IMPLEMENTED -- merge the drafter at convert time",
        None,
        Some(|_, _, _, _| {
            Err("--draft-model is not implemented. This engine loads its drafter from the model container, not from a second one: merge it at conversion time with `rad-convert --draft-model DIR` and pass the container to --model. An MTP head that ships inside the target checkpoint needs neither flag.".to_string())
        }),
        Some(|_| b"not implemented (the container's own drafter)".to_vec())
    ),
    opt_def!(
        "--host",
        "ADDR",
        "listen address",
        None,
        Some(|_, v, c, _| { c.host = v.to_vec(); Ok(()) }),
        Some(|c| c.host.clone())
    ),
    opt_def!(
        "--port",
        "N",
        "listen port",
        None,
        Some(|f, v, c, _| { c.sc.port = parse_int_bytes(f, v, 0, 65535)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.port as i64))
    ),
    opt_def!(
        "--api-key",
        "KEY",
        "require `Authorization: Bearer KEY` or `X-Api-Key: KEY` on every request but /health,\n                                    /v1/health, /ping and the dashboard page",
        None,
        Some(|_, v, c, _| {
            if v.is_empty() {
                return Err("--api-key takes a non-empty key; an empty value guards nothing".to_string());
            }
            c.api_key = v.to_vec();
            Ok(())
        }),
        Some(|c| if c.api_key.is_empty() { b"not set".to_vec() } else { b"set".to_vec() })
    ),
    opt_def!(
        "--api-key-env",
        "NAME",
        "read the API key from the named environment variable; keeps it off the\n                                    command line, where every process on the machine can read it",
        None,
        Some(|_, v, c, _| {
            if v.is_empty() {
                return Err("--api-key-env takes the name of an environment variable".to_string());
            }
            let Ok(cname) = CString::new(v) else {
                return Err(format!("--api-key-env: {} is unset or empty; refusing to serve keyless under a guarded-looking command line", String::from_utf8_lossy(v)));
            };
            // SAFETY: `cname` is a valid NUL-terminated string.
            let val = unsafe {
                let p = libc::getenv(cname.as_ptr());
                if p.is_null() { None } else { Some(CStr::from_ptr(p).to_bytes().to_vec()) }
            };
            let Some(k) = val.filter(|k| !k.is_empty()) else {
                return Err(format!("--api-key-env: {} is unset or empty; refusing to serve keyless under a guarded-looking command line", String::from_utf8_lossy(v)));
            };
            c.api_key = k;
            c.api_key_env = v.to_vec();
            Ok(())
        }),
        Some(|c| or_none(&c.api_key_env, "not used"))
    ),
    opt_def!(
        "--allow-host",
        "NAME",
        "a Host name the keyless loopback-only routes (/diagnostics,\n                                    /admin/control-vector, the LoRA and session admin) accept besides\n                                    localhost; repeatable",
        None,
        Some(|_, v, c, _| {
            if v.is_empty() {
                return Err("--allow-host takes a non-empty name".to_string());
            }
            c.allow_hosts.push(v.to_vec());
            Ok(())
        }),
        Some(|c| joined_vec(&c.allow_hosts, "the loopback names only"))
    ),
    opt_def!(
        "--DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey",
        None,
        "with no --api-key, open every keyless loopback-only route\n                                    (/diagnostics, /admin/control-vector, the LoRA and session admin,\n                                    /reset_prefix_cache) to any client that can reach the port, a browser\n                                    page on another origin excepted. DO NOT USE UNLESS YOU KNOW WHAT YOU\n                                    ARE DOING; refused together with --api-key; warns at every start",
        None,
        Some(|_, _, c, _| { c.sc.keyless_remote_access = true; Ok(()) }),
        Some(|c| if c.sc.keyless_remote_access {
            b"ON: the keyless loopback-only routes answer any client without an Origin".to_vec()
        } else {
            b"not given: those routes answer the machine itself only".to_vec()
        })
    ),
    opt_def!(
        "--trusted-proxy",
        "CIDR",
        "a network whose sockets may name the client behind them via\n                                    X-Forwarded-For, for the log; vouching changes attribution,\n                                    never access; repeatable",
        None,
        Some(|_, v, c, ctx| {
            if !ctx.check_cidr(v) {
                return Err(format!(
                    "--trusted-proxy takes a numeric network with a prefix length, like 127.0.0.0/8 or ::1/128 (no brackets, no bare address), got '{}'",
                    String::from_utf8_lossy(v)
                ));
            }
            c.trusted_proxies.push(v.to_vec());
            Ok(())
        }),
        Some(|c| joined_vec(&c.trusted_proxies, "no socket vouches for a caller"))
    ),
    opt_def!(
        "--served-model-name",
        "NAME",
        "the model id /v1/models lists and responses carry; default the container's name",
        None,
        Some(|_, v, c, _| {
            if v.is_empty() {
                return Err("--served-model-name takes a non-empty name".to_string());
            }
            c.served_model_name = v.to_vec();
            Ok(())
        }),
        Some(|c| or_none(&c.served_model_name, "the container's name"))
    ),
    opt_def!(
        "--mm-max-patches",
        "N",
        "patches one encoder pass carries, and so the largest image (a patch is 16x16\npixels). Default `auto`: 16384 when the container carries a vision tower (0 in a build\nwithout a media decoder, which would refuse every media part). 0 serves text\nonly and keeps the tower off the card",
        None,
        Some(|f, v, c, _| {
            if v == b"auto" { c.sc.mm_max_patches = -1; Ok(()) }
            else { c.sc.mm_max_patches = parse_int_bytes(f, v, 0, i64::MAX)?; Ok(()) }
        }),
        Some(|c| if c.sc.mm_max_patches < 0 { b"auto".to_vec() } else { num_s(c.sc.mm_max_patches) })
    ),
    opt_def!(
        "--image-gen-max-pixels",
        "N",
        "an image generator's largest image, in pixels (1048576: 1024 x 1024).\n                              Default: the model's. Its per-image buffers, and the activation\n                              arena with them, are sized for it; larger requests are refused",
        None,
        Some(|f, v, c, _| { c.sc.image_gen_max_pixels = parse_int_bytes(f, v, 256, i64::MAX)?; Ok(()) }),
        Some(|c| if c.sc.image_gen_max_pixels > 0 { num_s(c.sc.image_gen_max_pixels) } else { b"the model's".to_vec() })
    ),
    opt_def!(
        "--image-gen-max-refs",
        "N",
        "the reference pictures an image generator takes a request. Default: the\n                              model's; its conditioning buffers are sized for them",
        None,
        Some(|f, v, c, _| { c.sc.image_gen_max_refs = parse_int_bytes(f, v, 1, i64::MAX)?; Ok(()) }),
        Some(|c| if c.sc.image_gen_max_refs > 0 { num_s(c.sc.image_gen_max_refs) } else { b"the model's".to_vec() })
    ),
    opt_def!(
        "--generation-config",
        "PATH",
        "a generation_config.json whose sampler settings become the default\n                                    for requests that send none. Without it a <model>.generation.json\n                                    beside the container is used, then the container's own\n                                    `generation.*` metadata, then the built-in defaults",
        None,
        Some(|_, v, c, _| { c.generation_config = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.generation_config, "none"))
    ),
    opt_def!(
        "--override-chat-template",
        "PATH",
        "a Jinja chat template file, used in place of the one the container carries",
        None,
        Some(|_, v, c, _| { c.override_chat_template = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.override_chat_template, "none (the container's)"))
    ),
    opt_def!(
        "--temp",
        "F",
        "default temperature for requests that do not set one",
        None,
        Some(|_, v, c, ctx| { c.sc.sample_temp = ctx.check_sampler("--temp", "temperature", v)? as f32; Ok(()) }),
        Some(|c| if c.sc.sample_temp < 0.0 { b"unset".to_vec() } else { fmt_g(c.sc.sample_temp as f64, 6).into_bytes() })
    ),
    opt_def!(
        "--top-k",
        "N",
        "default top_k for requests that do not set one; 0 is the 1024 most\n                                    likely tokens, the sampler's candidate width",
        None,
        Some(|_, v, c, ctx| { c.sc.sample_top_k = ctx.check_sampler_int("--top-k", "top_k", v)?; Ok(()) }),
        Some(|c| if c.sc.sample_top_k < 0 { b"unset".to_vec() } else { num_s(c.sc.sample_top_k as i64) })
    ),
    opt_def!(
        "--top-p",
        "F",
        "default top_p for requests that do not set one",
        None,
        Some(|_, v, c, ctx| { c.sc.sample_top_p = ctx.check_sampler("--top-p", "top_p", v)? as f32; Ok(()) }),
        Some(|c| if c.sc.sample_top_p < 0.0 { b"unset".to_vec() } else { fmt_g(c.sc.sample_top_p as f64, 6).into_bytes() })
    ),
    opt_def!(
        "--min-p",
        "F",
        "default min_p (0 = off) for requests that do not set one.\n                                    These four override whatever the container or its generation\n                                    config asked for; unset, they are resolved from it",
        None,
        Some(|_, v, c, ctx| { c.sc.sample_min_p = ctx.check_sampler("--min-p", "min_p", v)? as f32; Ok(()) }),
        Some(|c| if c.sc.sample_min_p < 0.0 { b"unset".to_vec() } else { fmt_g(c.sc.sample_min_p as f64, 6).into_bytes() })
    ),
    opt_def!(
        "--reasoning-effort",
        "S",
        "default `reasoning_effort` for chat requests that do not set one.\n                                    The value goes to the model's chat template verbatim, so the legal\n                                    set is the template's: Qwen3.8 takes xhigh|medium|low and defaults\n                                    to xhigh, which on a short task can spend the whole token budget\n                                    inside <think> and answer nothing. \"none\" turns thinking off, or is\n                                    passed as the level where the template has one by that name",
        None,
        Some(|_, v, c, _| { c.reasoning_effort = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.reasoning_effort, "the template's default"))
    ),
    opt_def!(
        "--reasoning-effort-map",
        "MAP",
        "FROM=TO[,FROM=TO...]: a `reasoning_effort` a request sends, replaced before\n                                    the chat template sees it -- high=xhigh lets a client that always sends\n                                    OpenAI's top level reach Qwen3.8's. TO is checked against the template at\n                                    startup; none and minimal turn thinking off, or are passed where the\n                                    template has levels by those names. Repeatable",
        None,
        Some(|_, v, c, _| {
            for pair in v.split(|&b| b == b',') {
                let eq = pair.iter().position(|&b| b == b'=');
                let has_second = eq.map_or(false, |e| pair[e + 1..].contains(&b'='));
                match eq {
                    Some(e) if e > 0 && e + 1 < pair.len() && !has_second => {
                        c.reasoning_effort_map.insert(pair[..e].to_vec(), pair[e + 1..].to_vec());
                    }
                    _ => {
                        return Err(format!(
                            "--reasoning-effort-map takes FROM=TO pairs separated by commas, not '{}'",
                            String::from_utf8_lossy(pair)
                        ));
                    }
                }
            }
            Ok(())
        }),
        Some(|c| joined_map(&c.reasoning_effort_map, "="))
    ),
    opt_def!(
        "--thinking-token-budget",
        "N",
        "default `thinking_token_budget` for chat requests that do not set one: at\n                                    N reasoning tokens the reasoning block is closed and the answer follows,\n                                    so a client's max_tokens is not spent on reasoning alone. Unset is no\n                                    limit. Needs a reasoning block that ends in one token, as </think> is",
        None,
        Some(|f, v, c, _| { c.sc.thinking_token_budget = parse_int_bytes(f, v, 0, i32::MAX as i64)?; Ok(()) }),
        Some(|c| if c.sc.thinking_token_budget < 0 { b"none".to_vec() } else { num_s(c.sc.thinking_token_budget) })
    ),
    opt_def!(
        "--typical-p",
        "F",
        "default typical_p, (0, 1]. This flag and the eleven below set the default\n                                    for requests that do not name the field; a request that names it wins",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_typical_p = ctx.check_sampler(f, "typical_p", v)? as f32;
            c.sc.has_sample_typical_p = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_typical_p { fmt_g(c.sc.sample_typical_p as f64, 6).into_bytes() } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--presence-penalty",
        "F",
        "default presence_penalty, [-2, 2]",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_pres_penalty = ctx.check_sampler(f, "presence_penalty", v)? as f32;
            c.sc.has_sample_pres_penalty = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_pres_penalty { fmt_g(c.sc.sample_pres_penalty as f64, 6).into_bytes() } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--frequency-penalty",
        "F",
        "default frequency_penalty, [-2, 2]",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_freq_penalty = ctx.check_sampler(f, "frequency_penalty", v)? as f32;
            c.sc.has_sample_freq_penalty = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_freq_penalty { fmt_g(c.sc.sample_freq_penalty as f64, 6).into_bytes() } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--repetition-penalty",
        "F",
        "default repetition_penalty, > 0",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_rep_penalty = ctx.check_sampler(f, "repetition_penalty", v)? as f32;
            c.sc.has_sample_rep_penalty = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_rep_penalty { fmt_g(c.sc.sample_rep_penalty as f64, 6).into_bytes() } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--repeat-last-n",
        "N",
        "default repeat_last_n, the tokens those penalties look back over; -1 is all",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_penalty_last_n = ctx.check_sampler_int(f, "repeat_last_n", v)?;
            c.sc.has_sample_penalty_last_n = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_penalty_last_n { num_s(c.sc.sample_penalty_last_n as i64) } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--dry-multiplier",
        "F",
        "default dry_multiplier; 0 is DRY off",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_dry_multiplier = ctx.check_sampler(f, "dry_multiplier", v)? as f32;
            c.sc.has_sample_dry_multiplier = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_dry_multiplier { fmt_g(c.sc.sample_dry_multiplier as f64, 6).into_bytes() } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--dry-base",
        "F",
        "default dry_base, >= 1",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_dry_base = ctx.check_sampler(f, "dry_base", v)? as f32;
            c.sc.has_sample_dry_base = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_dry_base { fmt_g(c.sc.sample_dry_base as f64, 6).into_bytes() } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--dry-allowed-length",
        "N",
        "default dry_allowed_length, >= 1",
        None,
        Some(|f, v, c, ctx| {
            let x = ctx.check_sampler_int(f, "dry_allowed_length", v)?;
            if x < 1 {
                return Err(format!("{f} must be >= 1, not {x}"));
            }
            c.sc.sample_dry_allowed_length = x;
            c.sc.has_sample_dry_allowed_length = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_dry_allowed_length { num_s(c.sc.sample_dry_allowed_length as i64) } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--dry-penalty-last-n",
        "N",
        "default dry_penalty_last_n; -1 is the whole context",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_dry_penalty_last_n = ctx.check_sampler_int(f, "dry_penalty_last_n", v)?;
            c.sc.has_sample_dry_penalty_last_n = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_dry_penalty_last_n { num_s(c.sc.sample_dry_penalty_last_n as i64) } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--dry-sequence-breakers",
        "JSON",
        "default dry_sequence_breakers, a JSON array of at most 16 strings",
        None,
        Some(|_, v, c, _| { c.dry_seq_breakers = Some(parse_dry_breakers(v)?); Ok(()) }),
        Some(|c| match &c.dry_seq_breakers {
            Some(arr) => json_dump_str_array(arr),
            None => b"the request default".to_vec(),
        })
    ),
    opt_def!(
        "--xtc-probability",
        "F",
        "default xtc_probability, [0, 1]",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_xtc_probability = ctx.check_sampler(f, "xtc_probability", v)? as f32;
            c.sc.has_sample_xtc_probability = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_xtc_probability { fmt_g(c.sc.sample_xtc_probability as f64, 6).into_bytes() } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--xtc-threshold",
        "F",
        "default xtc_threshold, [0, 1]",
        None,
        Some(|f, v, c, ctx| {
            c.sc.sample_xtc_threshold = ctx.check_sampler(f, "xtc_threshold", v)? as f32;
            c.sc.has_sample_xtc_threshold = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_sample_xtc_threshold { fmt_g(c.sc.sample_xtc_threshold as f64, 6).into_bytes() } else { b"the request default".to_vec() })
    ),
    opt_def!(
        "--default-max-tokens",
        "N",
        "max_tokens for requests that do not set one: N, or `auto` (default),\n                                    whatever the context leaves after the prompt",
        None,
        Some(|f, v, c, _| {
            if v == b"auto" { c.sc.default_max_tokens = 0; return Ok(()); }
            if let Ok(x) = parse_int_bytes(f, v, 1, i32::MAX as i64) {
                c.sc.default_max_tokens = x;
                Ok(())
            } else {
                Err("--default-max-tokens takes a token count >= 1, or auto".to_string())
            }
        }),
        Some(|c| if c.sc.default_max_tokens > 0 {
            num_s(c.sc.default_max_tokens)
        } else {
            b"auto (what the context leaves after the prompt)".to_vec()
        })
    ),
    opt_def!(
        "--max-tokens-cap",
        "N",
        "the most any request may generate. A larger max_tokens is cut to it rather\n                                    than refused, and the reply ends with finish_reason \"length\". 0 is none\n                                    (default)",
        None,
        Some(|f, v, c, _| { c.sc.max_tokens_cap = parse_int_bytes(f, v, 0, i32::MAX as i64)?; Ok(()) }),
        Some(|c| if c.sc.max_tokens_cap > 0 { num_s(c.sc.max_tokens_cap) } else { b"none".to_vec() })
    ),
    opt_def!(
        "--max-n",
        "N",
        "the largest `n` a request may ask for (default: the larger of 8 and\n                                    --max-num-seqs)",
        None,
        Some(|f, v, c, _| { c.sc.max_n = parse_int_bytes(f, v, 1, i32::MAX as i64)?; Ok(()) }),
        Some(|c| if c.sc.max_n > 0 { num_s(c.sc.max_n) } else { b"auto (the larger of 8 and --max-num-seqs)".to_vec() })
    ),
    opt_def!(
        "--max-queued-requests",
        "N",
        "requests admitted and unfinished at once, past which the answer is 429\n                                    (default 8 x --max-num-seqs)",
        None,
        Some(|f, v, c, _| { c.sc.max_queued_requests = parse_int_bytes(f, v, 1, i32::MAX as i64)?; Ok(()) }),
        Some(|c| if c.sc.max_queued_requests > 0 { num_s(c.sc.max_queued_requests) } else { b"auto (8 x --max-num-seqs)".to_vec() })
    ),
    opt_def!(
        "--max-stop-strings",
        "N",
        "stop strings one request may send (default 64)",
        None,
        Some(|f, v, c, _| { c.sc.max_stop_strings = parse_int_bytes(f, v, 1, i32::MAX as i64)?; Ok(()) }),
        Some(|c| num_s(c.sc.max_stop_strings))
    ),
    opt_def!(
        "--max-stop-bytes",
        "N",
        "bytes in one stop string (default 4096)",
        None,
        Some(|f, v, c, _| { c.sc.max_stop_bytes = parse_int_bytes(f, v, 1, i32::MAX as i64)?; Ok(()) }),
        Some(|c| num_s(c.sc.max_stop_bytes))
    ),
    opt_def!(
        "--chat-template-kwargs",
        "JSON",
        "variables handed to the chat template on every chat request: a JSON object,\n                                    or @FILE to read one. Repeatable, a later key replacing an earlier one.\n                                    A key the request's own chat_template_kwargs names is the request's, and a\n                                    request that says anything about thinking replaces enable_thinking and\n                                    reasoning_effort here",
        None,
        Some(|_, v, c, _| parse_template_kwargs(v, &mut c.chat_template_kwargs)),
        Some(|c| joined_map(&c.chat_template_kwargs, "="))
    ),
    opt_def!(
        "--reasoning-format",
        "MODE",
        "auto (default): a reasoning block comes back as reasoning_content.\n                                    none: it stays inline in content",
        None,
        Some(|f, v, c, _| {
            if matches!(v, b"auto" | b"none") {
                c.reasoning_format = v.to_vec();
                Ok(())
            } else {
                Err(format!("{f} takes auto or none, not '{}'", String::from_utf8_lossy(v)))
            }
        }),
        Some(|c| c.reasoning_format.clone())
    ),
    opt_def!(
        "--http-threads",
        "N",
        "HTTP workers kept while idle (default: one per core, at least 4)",
        None,
        Some(|f, v, c, _| { c.sc.http_threads = parse_int_bytes(f, v, 4, i32::MAX as i64)? as i32; Ok(()) }),
        Some(|c| if c.sc.http_threads > 0 { num_s(c.sc.http_threads as i64) } else { b"auto (one a hardware thread, at least 4)".to_vec() })
    ),
    opt_def!(
        "--read-timeout",
        "S",
        "seconds a client may go silent while sending a request (default 30)",
        None,
        Some(|f, v, c, _| { c.sc.http_read_timeout_s = parse_int_bytes(f, v, 1, i32::MAX as i64)? as i32; Ok(()) }),
        Some(|c| format!("{} s", c.sc.http_read_timeout_s).into_bytes())
    ),
    opt_def!(
        "--write-timeout",
        "S",
        "seconds one write to a client may block (default 600)",
        None,
        Some(|f, v, c, _| { c.sc.http_write_timeout_s = parse_int_bytes(f, v, 1, i32::MAX as i64)? as i32; Ok(()) }),
        Some(|c| format!("{} s", c.sc.http_write_timeout_s).into_bytes())
    ),
    opt_def!(
        "--keep-alive-timeout",
        "S",
        "seconds an idle connection is held open between requests (default 5)",
        None,
        Some(|f, v, c, _| { c.sc.http_keep_alive_timeout_s = parse_int_bytes(f, v, 1, i32::MAX as i64)? as i32; Ok(()) }),
        Some(|c| format!("{} s", c.sc.http_keep_alive_timeout_s).into_bytes())
    ),
    opt_def!(
        "--max-body-mib",
        "N",
        "the largest request body; images and video arrive base64 inside it\n                                    (default 512)",
        None,
        Some(|f, v, c, _| { c.sc.http_max_body_mib = parse_int_bytes(f, v, 1, 1i64 << 20)?; Ok(()) }),
        Some(|c| num_s(c.sc.http_max_body_mib))
    ),
    opt_def!(
        "--retry-after",
        "S",
        "the Retry-After a 429 carries, in seconds (default 1)",
        None,
        Some(|f, v, c, _| { c.sc.retry_after_s = parse_int_bytes(f, v, 0, i32::MAX as i64)? as i32; Ok(()) }),
        Some(|c| format!("{} s", c.sc.retry_after_s).into_bytes())
    ),
    opt_def!(
        "--no-cors",
        None,
        "send no CORS headers, so a page on another origin cannot read the API",
        None,
        Some(|_, _, c, _| { c.sc.cors = false; Ok(()) }),
        Some(|c| if c.sc.cors { b"not given: CORS headers sent".to_vec() } else { b"no CORS headers".to_vec() })
    ),
    opt_def!(
        "--image-min-pixels",
        "N",
        "an image is resized to at least N pixels (default: the container's)",
        None,
        Some(|f, v, c, _| {
            c.sc.image_min_pixels = parse_int_bytes(f, v, 1, i64::MAX)?;
            c.sc.has_image_min_pixels = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_image_min_pixels { num_s(c.sc.image_min_pixels) } else { b"the container's".to_vec() })
    ),
    opt_def!(
        "--image-max-pixels",
        "N",
        "and to at most N; one encoder pass (--mm-max-patches) still bounds it",
        None,
        Some(|f, v, c, _| {
            c.sc.image_max_pixels = parse_int_bytes(f, v, 1, i64::MAX)?;
            c.sc.has_image_max_pixels = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_image_max_pixels { num_s(c.sc.image_max_pixels) } else { b"the container's".to_vec() })
    ),
    opt_def!(
        "--video-min-pixels",
        "N",
        "a video's sampled frames together resize to at least N pixels",
        None,
        Some(|f, v, c, _| {
            c.sc.video_min_pixels = parse_int_bytes(f, v, 1, i64::MAX)?;
            c.sc.has_video_min_pixels = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_video_min_pixels { num_s(c.sc.video_min_pixels) } else { b"the container's".to_vec() })
    ),
    opt_def!(
        "--video-max-pixels",
        "N",
        "and to at most N",
        None,
        Some(|f, v, c, _| {
            c.sc.video_max_pixels = parse_int_bytes(f, v, 1, i64::MAX)?;
            c.sc.has_video_max_pixels = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_video_max_pixels { num_s(c.sc.video_max_pixels) } else { b"the container's".to_vec() })
    ),
    opt_def!(
        "--video-fps",
        "F",
        "frames sampled per second of video",
        None,
        Some(|f, v, c, _| {
            let d = parse_num_bytes(f, v)?;
            if !(d > 0.0) {
                return Err(format!("--video-fps must be > 0, not '{}'", String::from_utf8_lossy(v)));
            }
            c.sc.video_fps = d;
            c.sc.has_video_fps = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_video_fps { fmt_g(c.sc.video_fps, 6).into_bytes() } else { b"the container's".to_vec() })
    ),
    opt_def!(
        "--video-min-frames",
        "N",
        "the fewest frames sampled from a video",
        None,
        Some(|f, v, c, _| {
            c.sc.video_min_frames = parse_int_bytes(f, v, 1, i32::MAX as i64)? as i32;
            c.sc.has_video_min_frames = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_video_min_frames { num_s(c.sc.video_min_frames as i64) } else { b"the container's".to_vec() })
    ),
    opt_def!(
        "--video-max-frames",
        "N",
        "the most frames sampled from a video",
        None,
        Some(|f, v, c, _| {
            c.sc.video_max_frames = parse_int_bytes(f, v, 1, i32::MAX as i64)? as i32;
            c.sc.has_video_max_frames = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_video_max_frames { num_s(c.sc.video_max_frames as i64) } else { b"the container's".to_vec() })
    ),
    opt_def!(
        "--video-max-frame-tokens",
        "N",
        "the most prompt tokens one video frame may become; 0 is no cap (a token\n                                    budget processor -- Gemma 4's -- takes 70, 140, 280, 560 or 1120)",
        None,
        Some(|f, v, c, _| {
            c.sc.video_max_frame_tokens = parse_int_bytes(f, v, 0, i32::MAX as i64)? as i32;
            c.sc.has_video_max_frame_tokens = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_video_max_frame_tokens { num_s(c.sc.video_max_frame_tokens as i64) } else { b"the container's".to_vec() })
    ),
    opt_def!(
        "--image-tokens",
        "N",
        "a token-budget processor's image budget (Gemma 4: 70, 140, 280, 560, 1120,\n                                    which a request's `image_tokens` overrides; GLM-5.3: the most tokens an\n                                    image becomes, at most --mm-max-patches / 4; default the container's)",
        None,
        Some(|f, v, c, _| {
            c.sc.image_tokens = parse_int_bytes(f, v, 1, i32::MAX as i64)? as i32;
            c.sc.has_image_tokens = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_image_tokens { num_s(c.sc.image_tokens as i64) } else { b"the container's".to_vec() })
    ),
    opt_def!(
        "--max-source-pixels",
        "N",
        "the largest image or video frame the decoder accepts, before any resize\n                                    (default 67108864). The media flags above default to what the container\n                                    states, and do nothing for a model that takes no media",
        None,
        Some(|f, v, c, _| {
            c.sc.max_source_pixels = parse_int_bytes(f, v, 1, i64::MAX)?;
            c.sc.has_max_source_pixels = true;
            Ok(())
        }),
        Some(|c| if c.sc.has_max_source_pixels { num_s(c.sc.max_source_pixels) } else { b"67108864".to_vec() })
    ),
    opt_def!(
        "--kld-record",
        "DIR",
        "instead of serving, run --kld-corpus through prefill and write this\n                                    model's log-probabilities at every scored position to DIR: the\n                                    reference a quantised model is measured against",
        None,
        Some(|_, v, c, _| { c.kld_record = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.kld_record, "none"))
    ),
    opt_def!(
        "--kld-ref",
        "DIR",
        "instead of serving, score this model against the reference in DIR:\n                                    mean, median, 99/99.9/99.99th percentile KL divergence and top-1\n                                    agreement, over the positions and tokens DIR was recorded at",
        None,
        Some(|_, v, c, _| { c.kld_ref = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.kld_ref, "none"))
    ),
    opt_def!(
        "--kld-corpus",
        "FILE",
        "JSONL, one {\"prompt\", \"score_from\"?, \"source\"?} a line; --kld-record only",
        None,
        Some(|_, v, c, _| { c.kld_corpus = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.kld_corpus, "none"))
    ),
    opt_def!(
        "--calib-corpus",
        "FILE",
        "instead of serving, run a JSONL corpus ({\"prompt\"} a line) through\n                                    prefill once, every token, and record the calibration statistics\n                                    the model keeps (each linear's input Gram, GPTQ's Hessian)",
        None,
        Some(|_, v, c, _| { c.calib_corpus = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.calib_corpus, "none"))
    ),
    opt_def!(
        "--calib-dir",
        "DIR",
        "where --calib-corpus writes the statistics; beside --kld-record, the\n                                    reference's run records them over the KL corpus too",
        None,
        Some(|_, v, c, _| { c.calib_dir = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.calib_dir, "none"))
    ),
    opt_def!(
        "--calib-layers",
        "RANGE",
        "LO:HI, record layers LO..HI-1 only (default every layer), for a model\n                                    whose statistics do not fit in memory in one run",
        None,
        Some(|_, v, c, _| {
            let vs = String::from_utf8_lossy(v);
            let parsed = std::str::from_utf8(v).ok().and_then(|s| {
                let s_trim = s.trim_start_matches(|ch: char| ch.is_ascii_whitespace());
                let (a, b) = s_trim.split_once(':')?;
                let lo: i32 = a.parse().ok()?;
                let hi: i32 = b.trim_start_matches(|ch: char| ch.is_ascii_whitespace()).parse().ok()?;
                if lo >= 0 && hi > lo { Some((lo, hi)) } else { None }
            });
            let Some((lo, hi)) = parsed else {
                return Err(format!("--calib-layers takes LO:HI with 0 <= LO < HI, not '{vs}'"));
            };
            c.sc.calib_layer_lo = lo;
            c.sc.calib_layer_hi = hi;
            Ok(())
        }),
        Some(|c| if c.sc.calib_layer_hi != 0 {
            format!("{}:{}", c.sc.calib_layer_lo, c.sc.calib_layer_hi).into_bytes()
        } else {
            b"every layer".to_vec()
        })
    ),
    opt_def!(
        "--kld-top",
        "N",
        "--kld-record keeps each position's N most likely tokens exactly and the\n                                    mass of the rest, not the whole vocabulary (a corpus too large for\n                                    full rows); 0 (default) keeps the whole vocabulary",
        None,
        Some(|f, v, c, _| { c.sc.kld_top = parse_int_bytes(f, v, 0, K_KLD_TOP_MAX)? as i32; Ok(()) }),
        Some(|c| if c.sc.kld_top > 0 { num_s(c.sc.kld_top as i64) } else { b"0 (the whole vocabulary)".to_vec() })
    ),
    opt_def!(
        "--kld-out",
        "FILE",
        "the --kld-ref report as JSON, and every position's numbers in FILE.rows",
        None,
        Some(|_, v, c, _| { c.kld_out = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.kld_out, "none"))
    ),
    opt_def!(
        "--kld-lora",
        "NAME",
        "run --kld-record / --kld-ref through the --lora adapter NAME",
        None,
        Some(|_, v, c, _| { c.kld_lora = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.kld_lora, "none (the base)"))
    ),
    opt_def!(
        "--kld-lora-sources",
        "PREFIX",
        "--kld-lora only for documents whose source starts with PREFIX; the\n                                    rest run as the base, in the same steps (a mixed batch)",
        None,
        Some(|_, v, c, _| { c.kld_lora_sources = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.kld_lora_sources, "every document"))
    ),
    opt_def!(
        "--diagnose",
        "DIR",
        "instead of serving, run a fixed workload on this engine and write\n                                    diagnose.json and diagnose.md to DIR: decode by prompt category,\n                                    a concurrency sweep, a prefill sweep with decode at each depth and\n                                    a prompt arriving into running streams -- step times, tokens a\n                                    step, draft acceptance, TTFT, emission intervals, jitter. Prompts\n                                    are salted so the prefix cache serves none of them",
        None,
        Some(|_, v, c, _| { c.diagnose = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.diagnose, "off (serve)"))
    ),
    opt_def!(
        "--diagnose-tokens",
        "N",
        "tokens a --diagnose decode stream generates (default 256)",
        None,
        Some(|f, v, c, _| { c.sc.diagnose_tokens = parse_int_bytes(f, v, 2, 1i64 << 20)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.diagnose_tokens as i64))
    ),
    opt_def!(
        "--diagnose-runs",
        "N",
        "measured runs of every --diagnose point, after one unmeasured (default 3)",
        None,
        Some(|f, v, c, _| { c.sc.diagnose_runs = parse_int_bytes(f, v, 1, 100)? as i32; Ok(()) }),
        Some(|c| num_s(c.sc.diagnose_runs as i64))
    ),
    opt_def!(
        "--diagnose-concurrency",
        "LIST",
        "stream counts of the concurrency sweep, comma-separated (default\n                                    1,2,4,8; counts above --max-num-seqs are skipped and reported)",
        None,
        Some(|f, v, c, _| { c.diagnose_concurrency = parse_int_list_bytes(f, v, 1, 4096)?; Ok(()) }),
        Some(|c| joined_ints(&c.diagnose_concurrency))
    ),
    opt_def!(
        "--diagnose-prefill",
        "LIST",
        "prompt lengths of the prefill sweep in tokens, comma-separated\n                                    (default 1024,4096,16384,65536; lengths the context cannot hold\n                                    are skipped and reported)",
        None,
        Some(|f, v, c, _| { c.diagnose_prefill = parse_int_list_bytes(f, v, 16, 1i64 << 24)?; Ok(()) }),
        Some(|c| joined_ints(&c.diagnose_prefill))
    ),
    opt_def!(
        "--diagnose-corpus",
        "FILE",
        "JSONL of category prompts, one {\"category\", \"messages\" or \"prompt\",\n                                    \"max_tokens\"?} a line; default: a built-in set of code, reasoning,\n                                    prose, json, file_edit and summarization prompts",
        None,
        Some(|_, v, c, _| { c.diagnose_corpus = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.diagnose_corpus, "the built-in set"))
    ),
    opt_def!(
        "--diagnose-baseline",
        "FILE",
        "an earlier diagnose.json of the same workload: compare every request's\n                                    tokens with it and fail the run on any difference (parity)",
        None,
        Some(|_, v, c, _| { c.diagnose_baseline = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.diagnose_baseline, "none"))
    ),
    opt_def!(
        "--autodiagnose",
        None,
        "run automated correctness checks (greedy determinism, op-repeat, op-oracle\n                                    against libref, prefix-cache consistency) and exit",
        None,
        Some(|_, _, c, _| { c.sc.autodiagnose = true; Ok(()) }),
        Some(|c| onoff(c.sc.autodiagnose))
    ),
    opt_def!(
        "--debug-graph",
        None,
        "print the entire declared graph and exit-quality detail",
        None,
        Some(|_, _, c, _| { c.sc.debug_graph = true; c.sc.debug_selection = true; Ok(()) }),
        Some(|c| onoff(c.sc.debug_graph))
    ),
    opt_def!(
        "--debug-selection",
        None,
        "print the selection table",
        None,
        Some(|_, _, c, _| { c.sc.debug_selection = true; Ok(()) }),
        Some(|c| onoff(c.sc.debug_selection))
    ),
    opt_def!(
        "--debug-placement",
        None,
        "print the placement plan",
        None,
        Some(|_, _, c, _| { c.sc.debug_placement = true; Ok(()) }),
        Some(|c| onoff(c.sc.debug_placement))
    ),
    opt_def!(
        "--debug-draft-oracle",
        "FILE",
        "a verify-path test, not a drafter: with --spec-ngram, prompt\n                                    lookup proposes from the token ids in FILE (a plain greedy\n                                    run's continuation of the one prompt the test sends), 30% of\n                                    the drafts corrupted; the text must stay the plain run's",
        None,
        Some(|_, v, c, _| { c.debug_draft_oracle = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.debug_draft_oracle, "none"))
    ),
    opt_def!(
        "--debug-accept-reference-kernels",
        None,
        "serve even when ops resolve only to a reference library. NOT a production configuration: the reference\n                              implementation is an oracle and a last resort, and falling back\n                              to it is orders of magnitude of speed with nothing to say so.",
        None,
        Some(|_, _, c, _| { c.sc.accept_reference_kernels = true; Ok(()) }),
        Some(|c| onoff(c.sc.accept_reference_kernels))
    ),
    opt_def!(
        "--proceed-with-incompatible-configuration",
        None,
        "start on a machine configuration radiance refuses (amdgpu CWSR off where cards serve).\n                              UNSUPPORTED: all guarantees are off, and the log and the startup\n                              report say so.",
        None,
        Some(|_, _, c, _| { c.sc.proceed_incompatible = true; Ok(()) }),
        Some(|c| onoff(c.sc.proceed_incompatible))
    ),
    opt_def!(
        "--profile-ops",
        None,
        "per-op device timing (see the caveat it prints)",
        None,
        Some(|_, _, c, _| { c.sc.profile_ops = true; Ok(()) }),
        Some(|c| onoff(c.sc.profile_ops))
    ),
    opt_def!(
        "--expert-stats",
        "FILE",
        "count the routed experts every layer selects, apart for prefill, decode,\n                                    mixed steps and draft-head passes, and write the counts to FILE as\n                                    JSON every 30 s and at shutdown. From the routing histograms the core\n                                    already copies back: no device work, no synchronisation",
        None,
        Some(|_, v, c, _| { c.expert_stats = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.expert_stats, "off"))
    ),
    opt_def!(
        "--expert-split",
        "LIST",
        "the routed experts a layer each rank holds, comma-separated in\nrank order, even counts summing to the model's (deepseek41,\nglm5next). A rank given few enough to hold them all in VRAM\nstreams none over its link. Empty (default): the even split",
        None,
        Some(|_, v, c, _| { c.expert_split = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.expert_split, "even"))
    ),
    opt_def!(
        "--weight-sidecar",
        "FILE",
        "a second container whose entries replace the model container's\nof the same name and logical shape, in another encoding\n(rad-sidecar writes one). Empty (default): none",
        None,
        Some(|_, v, c, _| { c.weight_sidecar = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.weight_sidecar, "none"))
    ),
    opt_def!(
        "--expert-profile",
        "FILE",
        "rank the expert plane by this radiance-expert-stats JSON's `decode`\n                                    counts instead of the container's activation profile, which is\n                                    prefill-heavy: decode-hot experts differ. The planner keeps the\n                                    hottest resident; --expert-pin-top makes a chosen slice unmovable",
        None,
        Some(|_, v, c, _| { c.expert_profile = v.to_vec(); Ok(()) }),
        Some(|c| or_none(&c.expert_profile, "off"))
    ),
    opt_def!(
        "--expert-pin-top",
        "F",
        "pin the hottest fraction F of the routed experts (0 < F <= 1) by\n                                    --expert-profile's share: heat never demotes them, so the decode-hot\n                                    set stays resident while the rest streams. 0 is off",
        None,
        Some(|f, v, c, _| {
            let d = parse_num_bytes(f, v).ok().filter(|&d| (0.0..=1.0).contains(&d));
            let Some(d) = d else {
                return Err(format!("{f} takes a fraction in [0, 1], not '{}'", String::from_utf8_lossy(v)));
            };
            c.sc.expert_pin_top = d as f32;
            Ok(())
        }),
        Some(|c| fmt_g(c.sc.expert_pin_top as f64, 4).into_bytes())
    ),
    opt_def!(
        "--draft-expert-placement",
        "PLACEMENT",
        "where a draft head's (MTP/DSpark) routed experts live.\n                                    `host` pins them in the host pool before any strategy runs, read in\n                                    place like a pooled expert: the drafter's experts fit beside a trunk\n                                    that already fills the card, instead of the strategy having to make\n                                    room on the card. `balanced` ranks draft routed experts against trunk\n                                    experts by depth-weighted profile share when spill stays in RAM (no\n                                    disk tier), keeping hot draft experts in VRAM while spilling cold ones\n                                    to the host pool. `auto` (the default) leaves them to the strategy",
        None,
        Some(|f, v, c, _| {
            if matches!(v, b"auto" | b"host" | b"balanced") {
                c.draft_expert_placement = v.to_vec();
                c.sc.draft_expert_placement_given = true;
                Ok(())
            } else {
                Err(format!("{f} takes auto, host or balanced, not '{}'", String::from_utf8_lossy(v)))
            }
        }),
        Some(|c| c.draft_expert_placement.clone())
    ),
    opt_def!(
        "--live",
        None,
        "the live view: cards, throughput, draft acceptance, the expert plane.\n                                    Redirected it prints one greppable key=value line instead",
        None,
        Some(|_, _, c, _| { c.sc.live_view = true; Ok(()) }),
        Some(|c| onoff(c.sc.live_view))
    ),
    opt_def!(
        "-v",
        None,
        "verbose",
        None,
        Some(|_, _, _, ctx| { ctx.log_level = 1; Ok(()) }),
        Some(|c| onoff(c.given.contains_key(&b"-v"[..])))
    ),
    opt_def!(
        "-vv",
        None,
        "very verbose",
        None,
        Some(|_, _, _, ctx| { ctx.log_level = 2; Ok(()) }),
        Some(|c| onoff(c.given.contains_key(&b"-vv"[..])))
    ),
    opt_def!("--help", None, "this", None, None, None),
];

static C_FLAGS: LazyLock<Vec<RadRustConfigFlag>> = LazyLock::new(|| {
    K_OPTS
        .iter()
        .map(|o| RadRustConfigFlag {
            name: o.name_c.as_ptr(),
            arg: o.arg_c.map_or(std::ptr::null(), |a| a.as_ptr()),
            help: o.help_c.as_ptr(),
        })
        .collect()
});

fn find_opt(name: &str) -> Option<&'static OptDef> {
    K_OPTS
        .iter()
        .find(|o| o.name == name || o.alias == Some(name))
}

fn diagnose_removed_flag(a: &str) -> Option<String> {
    if a == "--vram-weights-mib" || a == "--vram-kv-mib" {
        return Some(format!(
            "{a} was removed: the card is split between the weights and the cache from what the model needs. --gpu-headroom-mib or --gpu-memory-mib take card space away, --max-model-len and --max-num-seqs bound the cache, and --host-pool-mib decides which experts stay on the card"
        ));
    }
    if a == "--prefix-cache-host-mib" {
        return Some("--prefix-cache-host-mib was renamed: use --prefix-cache-mib".to_string());
    }
    if a == "--prefix-cache-dir" || a == "--prefix-cache-disk-mib" {
        return Some(format!(
            "{a} was removed: the prefix cache is kept in VRAM and host memory only (--prefix-cache-mib), and --prefix-cache-ttl says how long"
        ));
    }
    None
}

pub fn format_usage(argv0: &str) -> String {
    use std::fmt::Write;
    let mut out = format!("usage: {argv0} --model FILE [options]\n\n");
    for f in K_OPTS {
        let left = match f.arg {
            Some(a) => format!("{} {a}", f.name),
            None => f.name.to_string(),
        };
        let mut help = String::new();
        let bytes = f.help.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            help.push(b as char);
            i += 1;
            if b == b'\n' {
                for _ in 0..35 {
                    help.push(' ');
                }
                while i < bytes.len() && bytes[i] == b' ' {
                    i += 1;
                }
            }
        }
        let _ = writeln!(out, "  {left:<32} {help}");
    }
    out.push_str(
        "\nEvery pool is budgeted explicitly: the split between KV blocks and resident weights\nis the operator's to set.\n",
    );
    out
}

fn read_env_bytes(name: &CStr) -> Option<Vec<u8>> {
    // SAFETY: `name` is static CStr; `getenv` returns null or NUL-terminated pointer.
    unsafe {
        let p = libc::getenv(name.as_ptr());
        if p.is_null() {
            return None;
        }
        let b = CStr::from_ptr(p).to_bytes();
        if b.is_empty() {
            None
        } else {
            Some(b.to_vec())
        }
    }
}

fn is_dir_bytes(path: &[u8]) -> bool {
    let Ok(cp) = CString::new(path) else {
        return false;
    };
    // SAFETY: `cp` is NUL-terminated and `sb` is zero-initialized `libc::stat`.
    unsafe {
        let mut sb: libc::stat = std::mem::zeroed();
        libc::stat(cp.as_ptr(), &mut sb) == 0 && (sb.st_mode & libc::S_IFMT) == libc::S_IFDIR
    }
}

pub fn config_parse_rust(
    args: &[&[u8]],
    c: &mut Config,
    default_home: &[u8],
    sampler_ok: Option<SamplerOkFn>,
    cidr_ok: Option<CidrOkFn>,
) -> Result<i32, String> {
    let mut ctx = ParseCtx {
        pool_all: false,
        log_level: -1,
        sampler_ok,
        cidr_ok,
        _marker: std::marker::PhantomData,
    };

    for &arg in args.iter().skip(1) {
        if arg == b"--help" || arg == b"-h" {
            return Ok(1);
        }
    }

    let mut i = 1usize;
    while i < args.len() {
        let a_bytes = args[i];
        let a_lossy = String::from_utf8_lossy(a_bytes);
        let Some(o) = find_opt(a_lossy.as_ref()).filter(|o| o.parse.is_some()) else {
            return Err(diagnose_removed_flag(&a_lossy)
                .unwrap_or_else(|| format!("unknown option '{a_lossy}'")));
        };
        let mut v: &[u8] = &[];
        if o.arg.is_some() {
            if i + 1 >= args.len() {
                return Err(format!("{a_lossy} needs an argument"));
            }
            i += 1;
            v = args[i];
        }
        (o.parse.unwrap())(a_lossy.as_ref(), v, c, &mut ctx)?;
        c.given
            .insert(o.name.as_bytes().to_vec(), b"command line".to_vec());
        i += 1;
    }

    if c.radiance_home.is_empty() {
        if let Some(h) = read_env_bytes(c"RADIANCE_HOME") {
            c.radiance_home = h;
            c.given.insert(
                b"--radiance-home".to_vec(),
                b"environment (RADIANCE_HOME)".to_vec(),
            );
        } else {
            c.radiance_home = default_home.to_vec();
        }
    }
    if c.kernel_hierarchy.is_empty() {
        if let Some(e) = read_env_bytes(c"RADIANCE_KERNELS") {
            c.kernel_hierarchy = split_kernel_list(&e);
            c.given.insert(
                b"--kernels".to_vec(),
                b"environment (RADIANCE_KERNELS)".to_vec(),
            );
        }
    }
    if c.model.is_empty() {
        return Err("--model is required".to_string());
    }

    if c.given.contains_key(&b"--gpu-memory-mib"[..])
        && c.given.contains_key(&b"--gpu-headroom-mib"[..])
    {
        return Err(
            "--gpu-memory-mib claims the card and --gpu-headroom-mib leaves it unclaimed; give one"
                .to_string(),
        );
    }

    if c.sc.keyless_remote_access && !c.api_key.is_empty() {
        return Err(format!(
            "{K_KEYLESS_REMOTE_FLAG} and --api-key (server.api-key / server.api-key-env) are both set: the first opens every keyless loopback-only route to remote clients and only makes sense with no API key; remove one of them"
        ));
    }

    if c.sc.spec_ngram_min > c.sc.spec_ngram_max {
        return Err(format!(
            "--spec-ngram-min {} is longer than --spec-ngram-max {}",
            c.sc.spec_ngram_min, c.sc.spec_ngram_max
        ));
    }
    if c.sc.spec_ngram > 0 {
        if c.given.contains_key(&b"--num-speculative-tokens"[..]) && c.sc.n_spec != c.sc.spec_ngram
        {
            let asked = if c.sc.n_spec < 0 {
                "auto".to_string()
            } else {
                c.sc.n_spec.to_string()
            };
            return Err(format!(
                "--spec-ngram {} sets the speculative window to {}, and --num-speculative-tokens asks for {}; give one",
                c.sc.spec_ngram, c.sc.spec_ngram, asked
            ));
        }
        c.sc.n_spec = c.sc.spec_ngram;
    }

    if !c.kld_record.is_empty() && !c.kld_ref.is_empty() {
        return Err("--kld-record writes a reference and --kld-ref scores against one; give one".to_string());
    }
    if !c.kld_record.is_empty() && c.kld_corpus.is_empty() {
        return Err("--kld-record needs --kld-corpus: the reference is recorded over a corpus".to_string());
    }
    if !c.kld_ref.is_empty() && !c.kld_corpus.is_empty() {
        return Err("--kld-ref reads its tokens from the reference, which recorded them; drop --kld-corpus".to_string());
    }
    if c.calib() && c.calib_dir.is_empty() {
        return Err("--calib-corpus records into --calib-dir; give one".to_string());
    }
    if c.sc.control_vector_slots > 0 && c.control_vector == b"disabled" {
        if c.sc.control_vector_given {
            return Err(format!(
                "--control-vector-slots {} with --control-vector disabled: disabled loads nothing, so there would be no slots; say off or on, or leave the flag out",
                c.sc.control_vector_slots
            ));
        }
        c.control_vector = b"off".to_vec();
    }
    if !c.control_vector_variant.is_empty() {
        if c.control_vector == b"disabled" {
            return Err(format!(
                "--control-vector-variant needs --control-vector off or on: with no vector loaded, '{}' would have nothing to switch on",
                String::from_utf8_lossy(&c.control_vector_variant)
            ));
        }
        for (name, _) in &c.lora_adapters {
            if name == &c.control_vector_variant {
                return Err(format!(
                    "--control-vector-variant '{}' is also a --lora adapter's name, so a request naming it could mean either; rename one",
                    String::from_utf8_lossy(name)
                ));
            }
        }
    }
    if (!c.calib_dir.is_empty() || c.sc.calib_layer_hi != 0) && !c.calib() && c.kld_record.is_empty() {
        return Err("--calib-dir and --calib-layers belong to a --calib-corpus or --kld-record run".to_string());
    }
    if c.sc.calib_layer_hi != 0 && c.calib_dir.is_empty() {
        return Err("--calib-layers chooses what --calib-dir records; give one".to_string());
    }
    if c.calib() && c.kld() {
        return Err("--calib-corpus and the KL mode each replace the server; give one".to_string());
    }
    if c.sc.kld_top != 0 && c.kld_record.is_empty() {
        return Err("--kld-top is how --kld-record stores a reference; --kld-ref reads the form from it".to_string());
    }
    if !c.kld_out.is_empty() && c.kld_ref.is_empty() {
        return Err("--kld-out is the --kld-ref report".to_string());
    }

    if !c.diagnose_mode() && (!c.diagnose_corpus.is_empty() || !c.diagnose_baseline.is_empty()) {
        return Err("--diagnose-corpus and --diagnose-baseline belong to the --diagnose workload; give --diagnose DIR as well".to_string());
    }
    if c.diagnose_mode() && (c.kld() || c.calib() || c.sc.debug_graph || c.autodiagnose_mode()) {
        return Err("--diagnose runs its own workload; it cannot be combined with --autodiagnose, --kld-record, --kld-ref, --calib-corpus or --debug-graph".to_string());
    }
    if c.autodiagnose_mode() && (c.kld() || c.calib() || c.sc.debug_graph) {
        return Err("--autodiagnose runs its own checks; it cannot be combined with --kld-record, --kld-ref, --calib-corpus or --debug-graph".to_string());
    }

    {
        let mut names = BTreeSet::new();
        for (name, _) in &c.lora_adapters {
            if !names.insert(name.as_slice()) {
                return Err(format!(
                    "--lora names the adapter '{}' twice",
                    String::from_utf8_lossy(name)
                ));
            }
        }
        let rank_given = c.given.contains_key(&b"--max-lora-rank"[..]);
        if !c.lora_enabled() && (rank_given || !c.lora_targets.is_empty()) {
            let which = if rank_given {
                "--max-lora-rank"
            } else {
                "--lora-target-modules"
            };
            return Err(format!(
                "{which} sizes runtime LoRA slots, and there are none: give --lora or --max-loras"
            ));
        }
        if !c.lora_dir.is_empty() && !is_dir_bytes(&c.lora_dir) {
            return Err(format!(
                "--lora-dir '{}' is not a directory",
                String::from_utf8_lossy(&c.lora_dir)
            ));
        }
        if !c.kld_lora.is_empty() && !c.kld() {
            return Err("--kld-lora scores through an adapter in KL mode; give --kld-record or --kld-ref".to_string());
        }
        if !c.kld_lora.is_empty() && !names.contains(c.kld_lora.as_slice()) {
            return Err(format!(
                "--kld-lora '{}' is not one of the adapters --lora names",
                String::from_utf8_lossy(&c.kld_lora)
            ));
        }
        if !c.kld_lora_sources.is_empty() && c.kld_lora.is_empty() {
            return Err("--kld-lora-sources picks the documents that run through --kld-lora's adapter; give --kld-lora".to_string());
        }
    }

    if !c.reasoning_effort.is_empty()
        && (c.chat_template_kwargs.contains_key(&b"reasoning_effort"[..])
            || c.chat_template_kwargs.contains_key(&b"enable_thinking"[..]))
    {
        return Err("--reasoning-effort and a reasoning_effort or enable_thinking key in --chat-template-kwargs both set the default for thinking; give one".to_string());
    }
    if c.sc.default_max_tokens > 0
        && c.sc.max_tokens_cap > 0
        && c.sc.default_max_tokens > c.sc.max_tokens_cap
    {
        return Err(format!(
            "--default-max-tokens {} is above --max-tokens-cap {}, so no request could be served at the default",
            c.sc.default_max_tokens, c.sc.max_tokens_cap
        ));
    }
    if c.sc.max_n > 0 || c.sc.max_queued_requests > 0 {
        let n = if c.sc.max_n > 0 { c.sc.max_n } else { 8.max(c.sc.max_seqs) };
        let q = if c.sc.max_queued_requests > 0 {
            c.sc.max_queued_requests
        } else {
            c.sc.max_seqs * 8
        };
        if n > q {
            return Err(format!(
                "--max-n {n} is above the {q} requests the queue admits (--max-queued-requests), so a request asking for it could never be admitted"
            ));
        }
    }
    if c.sc.has_image_min_pixels
        && c.sc.has_image_max_pixels
        && c.sc.image_min_pixels > c.sc.image_max_pixels
    {
        return Err("--image-min-pixels is above --image-max-pixels".to_string());
    }
    if c.sc.has_video_min_pixels
        && c.sc.has_video_max_pixels
        && c.sc.video_min_pixels > c.sc.video_max_pixels
    {
        return Err("--video-min-pixels is above --video-max-pixels".to_string());
    }
    if c.sc.has_video_min_frames
        && c.sc.has_video_max_frames
        && c.sc.video_min_frames > c.sc.video_max_frames
    {
        return Err("--video-min-frames is above --video-max-frames".to_string());
    }
    if c.sc.prefill_span_step && c.sc.prefill_span <= 1 {
        return Err("--prefill-span-pass step is the routed pass of a spanned step and needs --prefill-span above 1".to_string());
    }
    if c.sc.prefill_span_min >= 0 && c.sc.prefill_span <= 1 {
        return Err("--prefill-span-min is the shortest prompt a span is taken for and needs --prefill-span above 1".to_string());
    }
    if c.sc.draft_depth_adaptive {
        if c.given.contains_key(&b"--draft-coupling"[..]) && !c.sc.draft_coupling {
            return Err("--draft-depth adaptive needs the coupled drafting (--draft-coupling on): the stop rule reads the law each draft was drawn from".to_string());
        }
        if c.sc.draft_window == DW_ADAPTIVE {
            return Err("--draft-depth adaptive and --draft-window adaptive both choose the chain's depth; serve one of them".to_string());
        }
        if c.sc.draft_verify_block {
            return Err("--draft-depth adaptive is verified token by token or by traversal (--draft-verify token | traversal), not as a fixed block".to_string());
        }
        if c.sc.draft_depth_min > 1
            && c.sc.draft_depth_max > 0
            && c.sc.draft_depth_min > c.sc.draft_depth_max
        {
            return Err("--draft-depth-min is above --draft-depth-max".to_string());
        }
        c.sc.draft_coupling = true;
    }
    if c.sc.draft_depth_load {
        if !c.sc.draft_depth_adaptive {
            return Err("--draft-depth-load on needs --draft-depth adaptive: it decides the adaptive chain's rounds for a step of several sequences".to_string());
        }
        if c.sc.draft_depth_stat != 0 {
            return Err("--draft-depth-load on needs --draft-depth-stat top: its tables and the late choice of the verify's rows read each round's largest probability".to_string());
        }
    }
    if c.sc.draft_verify_block {
        if c.given.contains_key(&b"--draft-coupling"[..]) && !c.sc.draft_coupling {
            return Err("--draft-verify block needs the coupled drafting (--draft-coupling on); --draft-coupling off contradicts it".to_string());
        }
        c.sc.draft_coupling = true;
    }
    if c.sc.draft_verify_traversal && !c.sc.draft_coupling {
        return Err("--draft-verify traversal requires --draft-coupling on: the walk needs the draft's law Q, which only a coupled draft carries".to_string());
    }
    if ctx.pool_all {
        c.sc.host_pool_mib /= c.sc.tp.max(1) as i64;
    }
    Ok(if ctx.log_level >= 0 { -100 - ctx.log_level } else { RAD_OK })
}

// ================================================================== C FFI exports

#[no_mangle]
pub unsafe extern "C" fn rad_rust_config_flags(n: *mut usize) -> *const RadRustConfigFlag {
    if !n.is_null() {
        *n = C_FLAGS.len();
    }
    C_FLAGS.as_ptr()
}

/// # Safety
/// `argv0` must be null or a valid NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_config_usage(
    argv0: *const c_char,
    cb: Option<RadRustConfigBytesCb>,
    ctx: *mut c_void,
) {
    let a0 = if argv0.is_null() {
        "radiance".to_string()
    } else {
        CStr::from_ptr(argv0).to_string_lossy().into_owned()
    };
    let text = format_usage(&a0);
    if let Some(f) = cb {
        f(ctx, text.as_ptr(), text.len());
    }
}

/// # Safety
/// `cb` will be called synchronously with static option names.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_config_option_names(
    cb: Option<RadRustConfigBytesCb>,
    ctx: *mut c_void,
) {
    let Some(f) = cb else { return };
    for o in K_OPTS {
        if o.name == "--help" {
            continue;
        }
        f(ctx, o.name.as_ptr(), o.name.len());
    }
}

/// # Safety
/// `view` must point to a valid `RadRustConfigView` for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_config_rows(
    view: *const RadRustConfigView,
    cb: Option<RadRustConfigRowCb>,
    ctx: *mut c_void,
) {
    if view.is_null() {
        return;
    }
    let Some(f) = cb else { return };
    let c = Config::from_view(&*view);
    for o in K_OPTS {
        if o.name == "--help" {
            continue;
        }
        let val = match o.show {
            Some(show_fn) => show_fn(&c),
            None => b"(not shown)".to_vec(),
        };
        let src = c
            .given
            .get(o.name.as_bytes())
            .map_or(&b"default"[..], |s| s.as_slice());
        f(
            ctx,
            o.name.as_ptr(),
            o.name.len(),
            val.as_ptr(),
            val.len(),
            src.as_ptr(),
            src.len(),
        );
    }
}

fn write_back_config(
    c: &Config,
    out_scalars: &mut RadRustConfigScalars,
    cbs: &RadRustConfigCallbacks,
    ctx: *mut c_void,
) {
    *out_scalars = c.sc;
    let set_s = |field: StrField, v: &[u8]| {
        (cbs.set_str)(ctx, field as u32, v.as_ptr(), v.len());
    };
    set_s(StrField::Model, &c.model);
    set_s(StrField::DownloadDir, &c.download_dir);
    set_s(StrField::ModelRevision, &c.model_revision);
    set_s(StrField::RadianceHome, &c.radiance_home);
    set_s(StrField::RopeScaling, &c.rope_scaling);
    set_s(StrField::KvCacheDtype, &c.kv_cache_dtype);
    set_s(StrField::StateCacheDtype, &c.state_cache_dtype);
    set_s(StrField::Placement, &c.placement);
    set_s(StrField::NgramShareDir, &c.ngram_share_dir);
    set_s(StrField::NgramDiskDir, &c.ngram_disk_dir);
    set_s(StrField::ControlVector, &c.control_vector);
    set_s(StrField::ControlVectorVariant, &c.control_vector_variant);
    set_s(StrField::CheckpointDir, &c.checkpoint_dir);
    set_s(StrField::CheckpointIo, &c.checkpoint_io);
    set_s(StrField::CheckpointDtype, &c.checkpoint_dtype);
    set_s(StrField::CheckpointPolicy, &c.checkpoint_policy);
    set_s(StrField::PrefixCacheSave, &c.prefix_cache_save);
    set_s(StrField::PrefillModel, &c.prefill_model);
    set_s(StrField::DraftDepthLoadTokMs, &c.draft_depth_load_tok_ms);
    set_s(StrField::DraftDepthLoadRowMs, &c.draft_depth_load_row_ms);
    set_s(StrField::DraftDepthLoadRoundMs, &c.draft_depth_load_round_ms);
    set_s(StrField::DraftDepthLoadJumpMs, &c.draft_depth_load_jump_ms);
    set_s(StrField::KldRecord, &c.kld_record);
    set_s(StrField::KldRef, &c.kld_ref);
    set_s(StrField::KldLora, &c.kld_lora);
    set_s(StrField::KldLoraSources, &c.kld_lora_sources);
    set_s(StrField::KldCorpus, &c.kld_corpus);
    set_s(StrField::CalibCorpus, &c.calib_corpus);
    set_s(StrField::CalibDir, &c.calib_dir);
    set_s(StrField::KldOut, &c.kld_out);
    set_s(StrField::Diagnose, &c.diagnose);
    set_s(StrField::DiagnoseCorpus, &c.diagnose_corpus);
    set_s(StrField::DiagnoseBaseline, &c.diagnose_baseline);
    set_s(StrField::Host, &c.host);
    set_s(StrField::ReasoningEffort, &c.reasoning_effort);
    set_s(StrField::ApiKey, &c.api_key);
    set_s(StrField::ApiKeyEnv, &c.api_key_env);
    set_s(StrField::ServedModelName, &c.served_model_name);
    set_s(StrField::ReasoningFormat, &c.reasoning_format);
    set_s(StrField::GenerationConfig, &c.generation_config);
    set_s(StrField::OverrideChatTemplate, &c.override_chat_template);
    set_s(StrField::DebugDraftOracle, &c.debug_draft_oracle);
    set_s(StrField::ExpertStats, &c.expert_stats);
    set_s(StrField::ExpertProfile, &c.expert_profile);
    set_s(StrField::ExpertSplit, &c.expert_split);
    set_s(StrField::WeightSidecar, &c.weight_sidecar);
    set_s(StrField::DraftExpertPlacement, &c.draft_expert_placement);
    set_s(StrField::LoraDir, &c.lora_dir);

    let set_sv = |field: StrVecField, items: &[Vec<u8>]| {
        (cbs.clear_str_vec)(ctx, field as u32);
        for item in items {
            (cbs.push_str_vec)(ctx, field as u32, item.as_ptr(), item.len());
        }
    };
    set_sv(StrVecField::KernelHierarchy, &c.kernel_hierarchy);
    set_sv(StrVecField::AllowHosts, &c.allow_hosts);
    set_sv(StrVecField::TrustedProxies, &c.trusted_proxies);
    set_sv(StrVecField::LoraTargets, &c.lora_targets);
    if let Some(ref breakers) = c.dry_seq_breakers {
        (cbs.set_dry_breakers_present)(ctx, true);
        set_sv(StrVecField::DrySeqBreakers, breakers);
    } else {
        (cbs.set_dry_breakers_present)(ctx, false);
    }

    (cbs.clear_int_vec)(ctx, IntVecField::DiagnoseConcurrency as u32);
    for &n in &c.diagnose_concurrency {
        (cbs.push_int_vec)(ctx, IntVecField::DiagnoseConcurrency as u32, n);
    }
    (cbs.clear_int_vec)(ctx, IntVecField::DiagnosePrefill as u32);
    for &n in &c.diagnose_prefill {
        (cbs.push_int_vec)(ctx, IntVecField::DiagnosePrefill as u32, n);
    }

    (cbs.clear_pairs)(ctx, PairMapField::LoraAdapters as u32);
    for (k, v) in &c.lora_adapters {
        (cbs.push_pair)(
            ctx,
            PairMapField::LoraAdapters as u32,
            k.as_ptr(),
            k.len(),
            v.as_ptr(),
            v.len(),
        );
    }
    (cbs.clear_pairs)(ctx, PairMapField::ReasoningEffortMap as u32);
    for (k, v) in &c.reasoning_effort_map {
        (cbs.push_pair)(
            ctx,
            PairMapField::ReasoningEffortMap as u32,
            k.as_ptr(),
            k.len(),
            v.as_ptr(),
            v.len(),
        );
    }
    (cbs.clear_pairs)(ctx, PairMapField::ChatTemplateKwargs as u32);
    for (k, v) in &c.chat_template_kwargs {
        (cbs.push_pair)(
            ctx,
            PairMapField::ChatTemplateKwargs as u32,
            k.as_ptr(),
            k.len(),
            v.as_ptr(),
            v.len(),
        );
    }
    (cbs.clear_pairs)(ctx, PairMapField::Given as u32);
    for (k, v) in &c.given {
        (cbs.push_pair)(
            ctx,
            PairMapField::Given as u32,
            k.as_ptr(),
            k.len(),
            v.as_ptr(),
            v.len(),
        );
    }
}

/// # Safety
/// `argv` (when `argc > 0`), `init`, `out_scalars`, and `cbs` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_config_parse(
    argc: i32,
    argv: *const *const c_char,
    init: *const RadRustConfigView,
    out_scalars: *mut RadRustConfigScalars,
    cbs: *const RadRustConfigCallbacks,
    ctx: *mut c_void,
) -> i32 {
    if init.is_null() || out_scalars.is_null() || cbs.is_null() {
        return RAD_E_INVAL;
    }
    let view = &*init;
    let callbacks = &*cbs;
    let mut c = Config::from_view(view);
    let default_home = view.strs.rad_default_home.to_vec();

    let mut arg_slices: Vec<&[u8]> = Vec::with_capacity(argc.max(0) as usize);
    if argc > 0 && !argv.is_null() {
        for i in 0..argc as usize {
            let p = *argv.add(i);
            arg_slices.push(if p.is_null() {
                &[]
            } else {
                CStr::from_ptr(p).to_bytes()
            });
        }
    }

    match config_parse_rust(
        &arg_slices,
        &mut c,
        &default_home,
        callbacks.sampler_ok,
        callbacks.cidr_ok,
    ) {
        Ok(1) => 1,
        Ok(code) => {
            if code <= -100 {
                (callbacks.set_log_level)(ctx, -(code + 100));
            }
            write_back_config(&c, &mut *out_scalars, callbacks, ctx);
            RAD_OK
        }
        Err(msg) => {
            write_back_config(&c, &mut *out_scalars, callbacks, ctx);
            (callbacks.on_err)(ctx, msg.as_ptr(), msg.len());
            RAD_E_INVAL
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_and_refuses_invalid_flags() {
        let mut c = Config::default();
        let args: &[&[u8]] = &[
            b"radiance",
            b"--model",
            b"/m/x.rad",
            b"--tp",
            b"2",
            b"--host-pool-mib",
            b"12288",
            b"--kv-cache-dtype",
            b"i8",
            b"--gpu-headroom",
            b"128",
        ];
        let rc = config_parse_rust(args, &mut c, b"/usr/local/share/radiance", None, None).unwrap();
        assert_eq!(rc, RAD_OK);
        assert_eq!(c.sc.tp, 2);
        assert_eq!(c.sc.host_pool_mib, 6144);
        assert_eq!(c.kv_cache_dtype, b"i8");
        assert_eq!(c.sc.gpu_headroom_mib, 128);
        assert_eq!(
            c.given.get(&b"--gpu-headroom-mib"[..]).unwrap(),
            b"command line"
        );

        let mut bad = Config::default();
        let err = config_parse_rust(
            &[b"radiance", b"--model", b"/m/x.rad", b"--tp", b"0"],
            &mut bad,
            b"/usr/local/share/radiance",
            None,
            None,
        )
        .unwrap_err();
        assert!(err.contains("--tp must be >= 1"), "err={err}");
    }

    #[test]
    fn help_wins_and_usage_includes_flags() {
        let mut c = Config::default();
        let rc = config_parse_rust(
            &[b"radiance", b"--tp", b"0", b"--help"],
            &mut c,
            b"/usr/local/share/radiance",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rc, 1);

        let usage = format_usage("radiance");
        assert!(usage.contains("--model PATH"));
        assert!(usage.contains("Default fixed"));
        assert!(usage.contains(K_KEYLESS_REMOTE_FLAG));
    }

    #[test]
    fn json_flags_and_non_utf8_model() {
        let mut c = Config::default();
        let rc = config_parse_rust(
            &[
                b"radiance",
                b"--model",
                b"/m/caf\xe9.rad",
                b"--chat-template-kwargs",
                br#"{"enable_thinking": false, "custom": "a"}"#,
                b"--dry-sequence-breakers",
                br#"["\n", ":"]"#,
            ],
            &mut c,
            b"/usr/local/share/radiance",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rc, RAD_OK);
        assert_eq!(c.model, b"/m/caf\xe9.rad");
        assert_eq!(
            c.chat_template_kwargs.get(&b"enable_thinking"[..]).unwrap(),
            b"false"
        );
        assert_eq!(
            c.chat_template_kwargs.get(&b"custom"[..]).unwrap(),
            b"\"a\""
        );
        assert_eq!(
            c.dry_seq_breakers.as_ref().unwrap(),
            &vec![b"\n".to_vec(), b":".to_vec()]
        );

        let err = config_parse_rust(
            &[
                b"radiance",
                b"--model",
                b"/m/x.rad",
                b"--chat-template-kwargs",
                br#"{"messages": []}"#,
            ],
            &mut Config::default(),
            b"/usr/local/share/radiance",
            None,
            None,
        )
        .unwrap_err();
        assert!(err.contains("set by the server"), "err={err}");
    }

    #[test]
    fn fmt_g_matches_c_printf() {
        assert_eq!(fmt_g(0.0, 6), "0");
        assert_eq!(fmt_g(0.2f32 as f64, 4), "0.2");
        assert_eq!(fmt_g(0.7f32 as f64, 6), "0.7");
        assert_eq!(fmt_g(0.85, 6), "0.85");
        assert_eq!(fmt_g(1.75f32 as f64, 6), "1.75");
        assert_eq!(fmt_g(-2.0, 6), "-2");
        assert_eq!(fmt_g(16.0, 6), "16");
    }

    #[test]
    fn draft_expert_placement_accepts_balanced() {
        let mut c = Config::default();
        let rc = config_parse_rust(
            &[
                b"radiance",
                b"--model",
                b"/m/x.rad",
                b"--draft-expert-placement",
                b"balanced",
            ],
            &mut c,
            b"/usr/local/share/radiance",
            None,
            None,
        )
        .unwrap();
        assert_eq!(rc, RAD_OK);
        assert_eq!(c.draft_expert_placement, b"balanced");
        assert!(c.sc.draft_expert_placement_given);

        let err = config_parse_rust(
            &[
                b"radiance",
                b"--model",
                b"/m/x.rad",
                b"--draft-expert-placement",
                b"bogus",
            ],
            &mut Config::default(),
            b"/usr/local/share/radiance",
            None,
            None,
        )
        .unwrap_err();
        assert!(err.contains("balanced"), "err={err}");
    }
}
