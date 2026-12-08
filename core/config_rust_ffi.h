#pragma once
/* FFI boundary between core/config.cpp and crates/rad-core/src/config.rs.
 * C structs and function declarations match #[repr(C)] types in config.rs verbatim. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char* name;
    const char* arg;
    const char* help;
} RadRustConfigFlag;

typedef struct {
    const uint8_t* ptr;
    size_t         len;
} RadRustConfigStr;

typedef struct {
    RadRustConfigStr key;
    RadRustConfigStr val;
} RadRustConfigPair;

typedef struct {
    int32_t tp;
    int32_t tp_wire_exact;
    int32_t shard_trunk;
    int32_t shard_attn;
    int32_t tp_attn_rows;
    bool    weight_prefetch;
    bool    row_prefetch;
    int64_t tp_wire_min_kb;
    int32_t p2p;
    int64_t max_tok;
    int64_t busy_prefill_chunk;
    double  prefill_interleave_share;
    bool    prefill_interleave_set;
    int64_t long_prefill_token_threshold;
    int64_t prefill_interleave;
    int64_t mixed_step_target_ms;
    bool    prefill_room_gate;
    int64_t preempt_wait_ms;
    uint8_t sched_policy;
    int64_t sched_max_wait_ms;
    int64_t max_seqs;
    int64_t max_ctx;
    int64_t gpu_headroom_mib;
    int64_t gpu_memory_mib;
    int64_t kv_resident;
    int64_t kv_host_tokens;
    int64_t host_pool_mib;
    int64_t host_headroom_mib;
    bool    weights_disk_tier;
    bool    copyless_residents;
    int32_t embedding_placement;
    bool    embedding_placement_given;
    int32_t ngram_placement;
    int32_t tower_placement;
    bool    deterministic;
    bool    control_vector_given;
    int32_t control_vector_slots;
    int64_t checkpoint_interval;
    int64_t prefill_span;
    bool    prefill_span_step;
    int64_t prefill_span_min;
    bool    prefill_tail_snapshot;
    bool    prefill_span_first;
    int64_t checkpoint_slots;
    bool    prefix_cache;
    bool    prefix_exact;
    bool    checkpoint_draft_window;
    int64_t prefix_cache_mib;
    int64_t prefix_cache_ttl;
    int64_t handoff_pool_mib;
    int64_t handoff_p2p_mib;
    int64_t handoff_min_tokens;
    bool    handoff_mixed_quant;
    int32_t n_spec;
    int32_t spec_ngram;
    int32_t spec_ngram_min;
    int32_t spec_ngram_max;
    int32_t draft_window;
    int64_t draft_short_from;
    int64_t draft_max_lanes;
    double  draft_min_accept;
    bool    draft_depth0;
    int32_t draft_probe;
    int32_t draft_probe_backoff;
    bool    draft_hybrid;
    int32_t draft_hybrid_match;
    bool    dspark_walk;
    bool    draft_coupling;
    bool    draft_verify_block;
    bool    draft_verify_traversal;
    bool    draft_depth_adaptive;
    int32_t draft_depth_max;
    int32_t draft_depth_min;
    int32_t draft_depth_lag;
    int32_t draft_depth_stat;
    double  draft_depth_stop;
    bool    draft_depth_load;
    int32_t draft_depth_load_from;
    int32_t draft_depth_load_min;
    bool    draft_depth_load_late;
    bool    draft_depth_load_online;
    bool    draft_suffix;
    int32_t draft_suffix_min_match;
    int32_t draft_suffix_max;
    float   draft_suffix_min_score;
    int32_t kld_top;
    int32_t calib_layer_lo;
    int32_t calib_layer_hi;
    int32_t diagnose_tokens;
    int32_t diagnose_runs;
    bool    autodiagnose;
    int64_t mm_max_patches;
    int64_t image_gen_max_pixels;
    int64_t image_gen_max_refs;
    int64_t thinking_token_budget;
    int32_t port;
    bool    keyless_remote_access;
    float   sample_temp;
    int32_t sample_top_k;
    float   sample_top_p;
    float   sample_min_p;

    bool    has_sample_typical_p;
    float   sample_typical_p;
    bool    has_sample_rep_penalty;
    float   sample_rep_penalty;
    bool    has_sample_pres_penalty;
    float   sample_pres_penalty;
    bool    has_sample_freq_penalty;
    float   sample_freq_penalty;
    bool    has_sample_dry_multiplier;
    float   sample_dry_multiplier;
    bool    has_sample_dry_base;
    float   sample_dry_base;
    bool    has_sample_xtc_probability;
    float   sample_xtc_probability;
    bool    has_sample_xtc_threshold;
    float   sample_xtc_threshold;
    bool    has_sample_penalty_last_n;
    int32_t sample_penalty_last_n;
    bool    has_sample_dry_allowed_length;
    int32_t sample_dry_allowed_length;
    bool    has_sample_dry_penalty_last_n;
    int32_t sample_dry_penalty_last_n;

    int64_t default_max_tokens;
    int64_t max_tokens_cap;
    int64_t max_n;
    int64_t max_queued_requests;
    int64_t max_stop_strings;
    int64_t max_stop_bytes;
    int32_t http_threads;
    int32_t http_read_timeout_s;
    int32_t http_write_timeout_s;
    int32_t http_keep_alive_timeout_s;
    int64_t http_max_body_mib;
    int32_t retry_after_s;
    bool    cors;

    bool    has_image_min_pixels;
    int64_t image_min_pixels;
    bool    has_image_max_pixels;
    int64_t image_max_pixels;
    bool    has_video_min_pixels;
    int64_t video_min_pixels;
    bool    has_video_max_pixels;
    int64_t video_max_pixels;
    bool    has_video_fps;
    double  video_fps;
    bool    has_video_min_frames;
    int32_t video_min_frames;
    bool    has_video_max_frames;
    int32_t video_max_frames;
    bool    has_video_max_frame_tokens;
    int32_t video_max_frame_tokens;
    bool    has_max_source_pixels;
    int64_t max_source_pixels;
    bool    has_image_tokens;
    int32_t image_tokens;

    bool    debug_graph;
    bool    debug_selection;
    bool    debug_placement;
    bool    profile_ops;
    float   expert_pin_top;
    bool    draft_expert_placement_given;
    bool    live_view;
    bool    accept_reference_kernels;
    bool    proceed_incompatible;

    int32_t lora_max_loras;
    int32_t lora_max_rank;
} RadRustConfigScalars;

typedef struct {
    RadRustConfigStr model;
    RadRustConfigStr download_dir;
    RadRustConfigStr model_revision;
    RadRustConfigStr radiance_home;
    RadRustConfigStr rope_scaling;
    RadRustConfigStr kv_cache_dtype;
    RadRustConfigStr state_cache_dtype;
    RadRustConfigStr placement;
    RadRustConfigStr ngram_share_dir;
    RadRustConfigStr ngram_disk_dir;
    RadRustConfigStr control_vector;
    RadRustConfigStr control_vector_variant;
    RadRustConfigStr checkpoint_dir;
    RadRustConfigStr checkpoint_io;
    RadRustConfigStr checkpoint_dtype;
    RadRustConfigStr checkpoint_policy;
    RadRustConfigStr prefix_cache_save;
    RadRustConfigStr prefill_model;
    RadRustConfigStr draft_depth_load_tok_ms;
    RadRustConfigStr draft_depth_load_row_ms;
    RadRustConfigStr draft_depth_load_round_ms;
    RadRustConfigStr draft_depth_load_jump_ms;
    RadRustConfigStr kld_record;
    RadRustConfigStr kld_ref;
    RadRustConfigStr kld_lora;
    RadRustConfigStr kld_lora_sources;
    RadRustConfigStr kld_corpus;
    RadRustConfigStr calib_corpus;
    RadRustConfigStr calib_dir;
    RadRustConfigStr kld_out;
    RadRustConfigStr diagnose;
    RadRustConfigStr diagnose_corpus;
    RadRustConfigStr diagnose_baseline;
    RadRustConfigStr host;
    RadRustConfigStr reasoning_effort;
    RadRustConfigStr api_key;
    RadRustConfigStr api_key_env;
    RadRustConfigStr served_model_name;
    RadRustConfigStr reasoning_format;
    RadRustConfigStr generation_config;
    RadRustConfigStr override_chat_template;
    RadRustConfigStr debug_draft_oracle;
    RadRustConfigStr expert_stats;
    RadRustConfigStr expert_profile;
    RadRustConfigStr expert_split;
    RadRustConfigStr weight_sidecar;
    RadRustConfigStr draft_expert_placement;
    RadRustConfigStr lora_dir;
    RadRustConfigStr rad_default_home;
} RadRustConfigStrings;

typedef struct {
    RadRustConfigScalars     scalars;
    RadRustConfigStrings     strs;
    const RadRustConfigStr*  kernel_hierarchy;
    size_t                   kernel_hierarchy_n;
    const RadRustConfigStr*  allow_hosts;
    size_t                   allow_hosts_n;
    const RadRustConfigStr*  trusted_proxies;
    size_t                   trusted_proxies_n;
    const int32_t*           diagnose_concurrency;
    size_t                   diagnose_concurrency_n;
    const int32_t*           diagnose_prefill;
    size_t                   diagnose_prefill_n;
    const RadRustConfigPair* lora_adapters;
    size_t                   lora_adapters_n;
    const RadRustConfigStr*  lora_targets;
    size_t                   lora_targets_n;
    bool                     has_dry_seq_breakers;
    const RadRustConfigStr*  dry_seq_breakers;
    size_t                   dry_seq_breakers_n;
    const RadRustConfigPair* reasoning_effort_map;
    size_t                   reasoning_effort_map_n;
    const RadRustConfigPair* chat_template_kwargs;
    size_t                   chat_template_kwargs_n;
    const RadRustConfigPair* given;
    size_t                   given_n;
} RadRustConfigView;

typedef void (*RadRustConfigBytesCb)(void* ctx, const uint8_t* ptr, size_t len);
typedef void (*RadRustConfigRowCb)(
    void* ctx,
    const uint8_t* flag_ptr, size_t flag_len,
    const uint8_t* val_ptr, size_t val_len,
    const uint8_t* src_ptr, size_t src_len);

typedef struct {
    void (*set_str)(void* ctx, uint32_t field, const uint8_t* ptr, size_t len);
    void (*clear_str_vec)(void* ctx, uint32_t field);
    void (*push_str_vec)(void* ctx, uint32_t field, const uint8_t* ptr, size_t len);
    void (*clear_int_vec)(void* ctx, uint32_t field);
    void (*push_int_vec)(void* ctx, uint32_t field, int32_t val);
    void (*clear_pairs)(void* ctx, uint32_t field);
    void (*push_pair)(
        void* ctx, uint32_t field,
        const uint8_t* k_ptr, size_t k_len,
        const uint8_t* v_ptr, size_t v_len);
    void (*set_dry_breakers_present)(void* ctx, bool present);
    void (*set_log_level)(void* ctx, int32_t level);
    void (*on_err)(void* ctx, const uint8_t* ptr, size_t len);
    bool (*sampler_ok)(
        const char* field, double v,
        void (*why_cb)(void*, const uint8_t*, size_t), void* why_ctx);
    bool (*cidr_ok)(const uint8_t* ptr, size_t len);
} RadRustConfigCallbacks;

const RadRustConfigFlag* rad_rust_config_flags(size_t* n);
void rad_rust_config_usage(const char* argv0, RadRustConfigBytesCb cb, void* ctx);
void rad_rust_config_option_names(RadRustConfigBytesCb cb, void* ctx);
void rad_rust_config_rows(const RadRustConfigView* view, RadRustConfigRowCb cb, void* ctx);
int32_t rad_rust_config_parse(
    int32_t argc,
    const char* const* argv,
    const RadRustConfigView* init,
    RadRustConfigScalars* out_scalars,
    const RadRustConfigCallbacks* cbs,
    void* ctx);

#ifdef __cplusplus
}
#endif
