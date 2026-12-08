/* config.cpp -- thin FFI shim over crates/rad-core/src/config.rs.
 * Option table, CLI parsing, validation, usage formatting, and diag rows live in Rust.
 */
#include "rad_core.h"
#include "config_rust_ffi.h"
#include "diag/diag.h"
#include "rad_internal.h"
#include "server/http.h"
#include "server/oai.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifndef RAD_DEFAULT_HOME
#define RAD_DEFAULT_HOME "/usr/local/share/radiance"
#endif

namespace rad {

namespace {

inline RadRustConfigStr to_rs_str(const std::string& s) {
    return RadRustConfigStr{
        s.empty() ? nullptr : reinterpret_cast<const uint8_t*>(s.data()),
        s.size(),
    };
}

inline RadRustConfigStr to_rs_cstr(const char* s) {
    if (!s || !*s) return RadRustConfigStr{nullptr, 0};
    return RadRustConfigStr{reinterpret_cast<const uint8_t*>(s), std::strlen(s)};
}

struct ConfigViewOwner {
    std::vector<RadRustConfigStr>  kernel_hierarchy;
    std::vector<RadRustConfigStr>  allow_hosts;
    std::vector<RadRustConfigStr>  trusted_proxies;
    std::vector<int32_t>           diagnose_concurrency;
    std::vector<int32_t>           diagnose_prefill;
    std::vector<RadRustConfigPair> lora_adapters;
    std::vector<RadRustConfigStr>  lora_targets;
    std::vector<RadRustConfigStr>  dry_seq_breakers;
    std::vector<RadRustConfigPair> reasoning_effort_map;
    std::vector<RadRustConfigPair> chat_template_kwargs;
    std::vector<RadRustConfigPair> given;
    RadRustConfigView              view{};

    explicit ConfigViewOwner(const Config& c) {
        auto& s = view.scalars;
        s.tp                           = c.tp;
        s.tp_wire_exact                = c.tp_wire_exact;
        s.shard_trunk                  = c.shard_trunk;
        s.shard_attn                   = c.shard_attn;
        s.tp_attn_rows                 = c.tp_attn_rows;
        s.weight_prefetch              = c.weight_prefetch;
        s.row_prefetch                 = c.row_prefetch;
        s.tp_wire_min_kb               = c.tp_wire_min_kb;
        s.p2p                          = c.p2p;
        s.max_tok                      = c.max_tok;
        s.busy_prefill_chunk           = c.busy_prefill_chunk;
        s.prefill_interleave_share     = c.prefill_interleave_share;
        s.prefill_interleave_set       = c.prefill_interleave_set;
        s.long_prefill_token_threshold = c.long_prefill_token_threshold;
        s.prefill_interleave           = c.prefill_interleave;
        s.mixed_step_target_ms         = c.mixed_step_target_ms;
        s.prefill_room_gate            = c.prefill_room_gate;
        s.preempt_wait_ms              = c.preempt_wait_ms;
        s.sched_policy                 = static_cast<uint8_t>(c.sched_policy);
        s.sched_max_wait_ms            = c.sched_max_wait_ms;
        s.max_seqs                     = c.max_seqs;
        s.max_ctx                      = c.max_ctx;
        s.gpu_headroom_mib             = c.gpu_headroom_mib;
        s.gpu_memory_mib               = c.gpu_memory_mib;
        s.kv_resident                  = c.kv_resident;
        s.kv_host_tokens               = c.kv_host_tokens;
        s.host_pool_mib                = c.host_pool_mib;
        s.host_headroom_mib            = c.host_headroom_mib;
        s.weights_disk_tier            = c.weights_disk_tier;
        s.copyless_residents           = c.copyless_residents;
        s.embedding_placement          = static_cast<int32_t>(c.embedding_placement);
        s.embedding_placement_given    = c.embedding_placement_given;
        s.ngram_placement              = static_cast<int32_t>(c.ngram_placement);
        s.tower_placement              = static_cast<int32_t>(c.tower_placement);
        s.deterministic                = c.deterministic;
        s.control_vector_given         = c.control_vector_given;
        s.control_vector_slots         = c.control_vector_slots;
        s.checkpoint_interval          = c.checkpoint_interval;
        s.prefill_span                 = c.prefill_span;
        s.prefill_span_step            = c.prefill_span_step;
        s.prefill_span_min             = c.prefill_span_min;
        s.prefill_tail_snapshot        = c.prefill_tail_snapshot;
        s.prefill_span_first           = c.prefill_span_first;
        s.checkpoint_slots             = c.checkpoint_slots;
        s.prefix_cache                 = c.prefix_cache;
        s.prefix_exact                 = c.prefix_exact;
        s.checkpoint_draft_window      = c.checkpoint_draft_window;
        s.prefix_cache_mib             = c.prefix_cache_mib;
        s.prefix_cache_ttl             = c.prefix_cache_ttl;
        s.handoff_pool_mib             = c.handoff_pool_mib;
        s.handoff_p2p_mib              = c.handoff_p2p_mib;
        s.handoff_min_tokens           = c.handoff_min_tokens;
        s.handoff_mixed_quant          = c.handoff_mixed_quant;
        s.n_spec                       = c.n_spec;
        s.spec_ngram                   = c.spec_ngram;
        s.spec_ngram_min               = c.spec_ngram_min;
        s.spec_ngram_max               = c.spec_ngram_max;
        s.draft_window                 = static_cast<int32_t>(c.draft_window);
        s.draft_short_from             = c.draft_short_from;
        s.draft_max_lanes              = c.draft_max_lanes;
        s.draft_min_accept             = c.draft_min_accept;
        s.draft_depth0                 = c.draft_depth0;
        s.draft_probe                  = c.draft_probe;
        s.draft_probe_backoff          = c.draft_probe_backoff;
        s.draft_hybrid                 = c.draft_hybrid;
        s.draft_hybrid_match           = c.draft_hybrid_match;
        s.dspark_walk                  = c.dspark_walk;
        s.draft_coupling               = c.draft_coupling;
        s.draft_verify_block           = c.draft_verify_block;
        s.draft_verify_traversal       = c.draft_verify_traversal;
        s.draft_depth_adaptive         = c.draft_depth_adaptive;
        s.draft_depth_max              = c.draft_depth_max;
        s.draft_depth_min              = c.draft_depth_min;
        s.draft_depth_lag              = c.draft_depth_lag;
        s.draft_depth_stat             = c.draft_depth_stat;
        s.draft_depth_stop             = c.draft_depth_stop;
        s.draft_depth_load             = c.draft_depth_load;
        s.draft_depth_load_from        = c.draft_depth_load_from;
        s.draft_depth_load_min         = c.draft_depth_load_min;
        s.draft_depth_load_late        = c.draft_depth_load_late;
        s.draft_depth_load_online      = c.draft_depth_load_online;
        s.draft_suffix                 = c.draft_suffix;
        s.draft_suffix_min_match       = c.draft_suffix_min_match;
        s.draft_suffix_max             = c.draft_suffix_max;
        s.draft_suffix_min_score       = c.draft_suffix_min_score;
        s.kld_top                      = c.kld_top;
        s.calib_layer_lo               = c.calib_layer_lo;
        s.calib_layer_hi               = c.calib_layer_hi;
        s.diagnose_tokens              = c.diagnose_tokens;
        s.diagnose_runs                = c.diagnose_runs;
        s.autodiagnose                 = c.autodiagnose;
        s.mm_max_patches               = c.mm_max_patches;
        s.image_gen_max_pixels         = c.image_gen_max_pixels;
        s.image_gen_max_refs           = c.image_gen_max_refs;
        s.thinking_token_budget        = c.thinking_token_budget;
        s.port                         = c.port;
        s.keyless_remote_access        = c.keyless_remote_access;
        s.sample_temp                  = c.sample_temp;
        s.sample_top_k                 = c.sample_top_k;
        s.sample_top_p                 = c.sample_top_p;
        s.sample_min_p                 = c.sample_min_p;

        s.has_sample_typical_p         = c.sample_typical_p.has_value();
        s.sample_typical_p             = c.sample_typical_p.value_or(0.0f);
        s.has_sample_rep_penalty       = c.sample_rep_penalty.has_value();
        s.sample_rep_penalty           = c.sample_rep_penalty.value_or(0.0f);
        s.has_sample_pres_penalty      = c.sample_pres_penalty.has_value();
        s.sample_pres_penalty          = c.sample_pres_penalty.value_or(0.0f);
        s.has_sample_freq_penalty      = c.sample_freq_penalty.has_value();
        s.sample_freq_penalty          = c.sample_freq_penalty.value_or(0.0f);
        s.has_sample_dry_multiplier    = c.sample_dry_multiplier.has_value();
        s.sample_dry_multiplier        = c.sample_dry_multiplier.value_or(0.0f);
        s.has_sample_dry_base          = c.sample_dry_base.has_value();
        s.sample_dry_base              = c.sample_dry_base.value_or(0.0f);
        s.has_sample_xtc_probability   = c.sample_xtc_probability.has_value();
        s.sample_xtc_probability       = c.sample_xtc_probability.value_or(0.0f);
        s.has_sample_xtc_threshold     = c.sample_xtc_threshold.has_value();
        s.sample_xtc_threshold         = c.sample_xtc_threshold.value_or(0.0f);
        s.has_sample_penalty_last_n    = c.sample_penalty_last_n.has_value();
        s.sample_penalty_last_n        = c.sample_penalty_last_n.value_or(0);
        s.has_sample_dry_allowed_length = c.sample_dry_allowed_length.has_value();
        s.sample_dry_allowed_length    = c.sample_dry_allowed_length.value_or(0);
        s.has_sample_dry_penalty_last_n = c.sample_dry_penalty_last_n.has_value();
        s.sample_dry_penalty_last_n    = c.sample_dry_penalty_last_n.value_or(0);

        s.default_max_tokens           = c.default_max_tokens;
        s.max_tokens_cap               = c.max_tokens_cap;
        s.max_n                        = c.max_n;
        s.max_queued_requests          = c.max_queued_requests;
        s.max_stop_strings             = c.max_stop_strings;
        s.max_stop_bytes               = c.max_stop_bytes;
        s.http_threads                 = c.http_threads;
        s.http_read_timeout_s          = c.http_read_timeout_s;
        s.http_write_timeout_s         = c.http_write_timeout_s;
        s.http_keep_alive_timeout_s    = c.http_keep_alive_timeout_s;
        s.http_max_body_mib            = c.http_max_body_mib;
        s.retry_after_s                = c.retry_after_s;
        s.cors                         = c.cors;

        s.has_image_min_pixels         = c.image_min_pixels.has_value();
        s.image_min_pixels             = c.image_min_pixels.value_or(0);
        s.has_image_max_pixels         = c.image_max_pixels.has_value();
        s.image_max_pixels             = c.image_max_pixels.value_or(0);
        s.has_video_min_pixels         = c.video_min_pixels.has_value();
        s.video_min_pixels             = c.video_min_pixels.value_or(0);
        s.has_video_max_pixels         = c.video_max_pixels.has_value();
        s.video_max_pixels             = c.video_max_pixels.value_or(0);
        s.has_video_fps                = c.video_fps.has_value();
        s.video_fps                    = c.video_fps.value_or(0.0);
        s.has_video_min_frames         = c.video_min_frames.has_value();
        s.video_min_frames             = c.video_min_frames.value_or(0);
        s.has_video_max_frames         = c.video_max_frames.has_value();
        s.video_max_frames             = c.video_max_frames.value_or(0);
        s.has_video_max_frame_tokens   = c.video_max_frame_tokens.has_value();
        s.video_max_frame_tokens       = c.video_max_frame_tokens.value_or(0);
        s.has_max_source_pixels        = c.max_source_pixels.has_value();
        s.max_source_pixels            = c.max_source_pixels.value_or(0);
        s.has_image_tokens             = c.image_tokens.has_value();
        s.image_tokens                 = c.image_tokens.value_or(0);

        s.debug_graph                  = c.debug_graph;
        s.debug_selection              = c.debug_selection;
        s.debug_placement              = c.debug_placement;
        s.profile_ops                  = c.profile_ops;
        s.expert_pin_top               = c.expert_pin_top;
        s.draft_expert_placement_given = c.draft_expert_placement_given;
        s.live_view                    = c.live_view;
        s.accept_reference_kernels     = c.accept_reference_kernels;
        s.proceed_incompatible         = c.proceed_incompatible;
        s.lora_max_loras               = c.lora.max_loras;
        s.lora_max_rank                = c.lora.max_rank;

        auto& st = view.strs;
        st.model                       = to_rs_str(c.model);
        st.download_dir                = to_rs_str(c.download_dir);
        st.model_revision              = to_rs_str(c.model_revision);
        st.radiance_home               = to_rs_str(c.radiance_home);
        st.rope_scaling                = to_rs_str(c.rope_scaling);
        st.kv_cache_dtype              = to_rs_str(c.kv_cache_dtype);
        st.state_cache_dtype           = to_rs_str(c.state_cache_dtype);
        st.placement                   = to_rs_str(c.placement);
        st.ngram_share_dir             = to_rs_str(c.ngram_share_dir);
        st.ngram_disk_dir              = to_rs_str(c.ngram_disk_dir);
        st.control_vector              = to_rs_str(c.control_vector);
        st.control_vector_variant      = to_rs_str(c.control_vector_variant);
        st.checkpoint_dir              = to_rs_str(c.checkpoint_dir);
        st.checkpoint_io               = to_rs_str(c.checkpoint_io);
        st.checkpoint_dtype            = to_rs_str(c.checkpoint_dtype);
        st.checkpoint_policy           = to_rs_str(c.checkpoint_policy);
        st.prefix_cache_save           = to_rs_str(c.prefix_cache_save);
        st.prefill_model               = to_rs_str(c.prefill_model);
        st.draft_depth_load_tok_ms     = to_rs_str(c.draft_depth_load_tok_ms);
        st.draft_depth_load_row_ms     = to_rs_str(c.draft_depth_load_row_ms);
        st.draft_depth_load_round_ms   = to_rs_str(c.draft_depth_load_round_ms);
        st.draft_depth_load_jump_ms    = to_rs_str(c.draft_depth_load_jump_ms);
        st.kld_record                  = to_rs_str(c.kld_record);
        st.kld_ref                     = to_rs_str(c.kld_ref);
        st.kld_lora                    = to_rs_str(c.kld_lora);
        st.kld_lora_sources            = to_rs_str(c.kld_lora_sources);
        st.kld_corpus                  = to_rs_str(c.kld_corpus);
        st.calib_corpus                = to_rs_str(c.calib_corpus);
        st.calib_dir                   = to_rs_str(c.calib_dir);
        st.kld_out                     = to_rs_str(c.kld_out);
        st.diagnose                    = to_rs_str(c.diagnose);
        st.diagnose_corpus             = to_rs_str(c.diagnose_corpus);
        st.diagnose_baseline           = to_rs_str(c.diagnose_baseline);
        st.host                        = to_rs_str(c.host);
        st.reasoning_effort            = to_rs_str(c.reasoning_effort);
        st.api_key                     = to_rs_str(c.api_key);
        st.api_key_env                 = to_rs_str(c.api_key_env);
        st.served_model_name           = to_rs_str(c.served_model_name);
        st.reasoning_format            = to_rs_str(c.reasoning_format);
        st.generation_config           = to_rs_str(c.generation_config);
        st.override_chat_template      = to_rs_str(c.override_chat_template);
        st.debug_draft_oracle          = to_rs_str(c.debug_draft_oracle);
        st.expert_stats                = to_rs_str(c.expert_stats);
        st.expert_profile              = to_rs_str(c.expert_profile);
        st.expert_split                = to_rs_str(c.expert_split);
        st.weight_sidecar              = to_rs_str(c.weight_sidecar);
        st.draft_expert_placement      = to_rs_str(c.draft_expert_placement);
        st.lora_dir                    = to_rs_str(c.lora.dir);
        st.rad_default_home            = to_rs_cstr(RAD_DEFAULT_HOME);

        kernel_hierarchy.reserve(c.kernel_hierarchy.size());
        for (const auto& v : c.kernel_hierarchy) kernel_hierarchy.push_back(to_rs_str(v));
        view.kernel_hierarchy   = kernel_hierarchy.data();
        view.kernel_hierarchy_n = kernel_hierarchy.size();

        allow_hosts.reserve(c.allow_hosts.size());
        for (const auto& v : c.allow_hosts) allow_hosts.push_back(to_rs_str(v));
        view.allow_hosts   = allow_hosts.data();
        view.allow_hosts_n = allow_hosts.size();

        trusted_proxies.reserve(c.trusted_proxies.size());
        for (const auto& v : c.trusted_proxies) trusted_proxies.push_back(to_rs_str(v));
        view.trusted_proxies   = trusted_proxies.data();
        view.trusted_proxies_n = trusted_proxies.size();

        diagnose_concurrency.assign(c.diagnose_concurrency.begin(), c.diagnose_concurrency.end());
        view.diagnose_concurrency   = diagnose_concurrency.data();
        view.diagnose_concurrency_n = diagnose_concurrency.size();

        diagnose_prefill.assign(c.diagnose_prefill.begin(), c.diagnose_prefill.end());
        view.diagnose_prefill   = diagnose_prefill.data();
        view.diagnose_prefill_n = diagnose_prefill.size();

        lora_adapters.reserve(c.lora.adapters.size());
        for (const auto& kv : c.lora.adapters) {
            lora_adapters.push_back(RadRustConfigPair{to_rs_str(kv.first), to_rs_str(kv.second)});
        }
        view.lora_adapters   = lora_adapters.data();
        view.lora_adapters_n = lora_adapters.size();

        lora_targets.reserve(c.lora.targets.size());
        for (const auto& v : c.lora.targets) lora_targets.push_back(to_rs_str(v));
        view.lora_targets   = lora_targets.data();
        view.lora_targets_n = lora_targets.size();

        view.has_dry_seq_breakers = c.sample_dry_seq_breakers.has_value();
        if (c.sample_dry_seq_breakers) {
            dry_seq_breakers.reserve(c.sample_dry_seq_breakers->size());
            for (const auto& v : *c.sample_dry_seq_breakers) {
                dry_seq_breakers.push_back(to_rs_str(v));
            }
        }
        view.dry_seq_breakers   = dry_seq_breakers.data();
        view.dry_seq_breakers_n = dry_seq_breakers.size();

        reasoning_effort_map.reserve(c.reasoning_effort_map.size());
        for (const auto& kv : c.reasoning_effort_map) {
            reasoning_effort_map.push_back(RadRustConfigPair{to_rs_str(kv.first), to_rs_str(kv.second)});
        }
        view.reasoning_effort_map   = reasoning_effort_map.data();
        view.reasoning_effort_map_n = reasoning_effort_map.size();

        chat_template_kwargs.reserve(c.chat_template_kwargs.size());
        for (const auto& kv : c.chat_template_kwargs) {
            chat_template_kwargs.push_back(RadRustConfigPair{to_rs_str(kv.first), to_rs_str(kv.second)});
        }
        view.chat_template_kwargs   = chat_template_kwargs.data();
        view.chat_template_kwargs_n = chat_template_kwargs.size();

        given.reserve(c.given.size());
        for (const auto& kv : c.given) {
            given.push_back(RadRustConfigPair{to_rs_str(kv.first), to_rs_str(kv.second)});
        }
        view.given   = given.data();
        view.given_n = given.size();
    }
};

std::string* str_field_ptr(Config* c, uint32_t field) {
    switch (field) {
        case 0:  return &c->model;
        case 1:  return &c->download_dir;
        case 2:  return &c->model_revision;
        case 3:  return &c->radiance_home;
        case 4:  return &c->rope_scaling;
        case 5:  return &c->kv_cache_dtype;
        case 6:  return &c->state_cache_dtype;
        case 7:  return &c->placement;
        case 8:  return &c->ngram_share_dir;
        case 9:  return &c->ngram_disk_dir;
        case 10: return &c->control_vector;
        case 11: return &c->control_vector_variant;
        case 12: return &c->checkpoint_dir;
        case 13: return &c->checkpoint_io;
        case 14: return &c->checkpoint_dtype;
        case 15: return &c->checkpoint_policy;
        case 16: return &c->prefix_cache_save;
        case 17: return &c->prefill_model;
        case 18: return &c->draft_depth_load_tok_ms;
        case 19: return &c->draft_depth_load_row_ms;
        case 20: return &c->draft_depth_load_round_ms;
        case 21: return &c->draft_depth_load_jump_ms;
        case 22: return &c->kld_record;
        case 23: return &c->kld_ref;
        case 24: return &c->kld_lora;
        case 25: return &c->kld_lora_sources;
        case 26: return &c->kld_corpus;
        case 27: return &c->calib_corpus;
        case 28: return &c->calib_dir;
        case 29: return &c->kld_out;
        case 30: return &c->diagnose;
        case 31: return &c->diagnose_corpus;
        case 32: return &c->diagnose_baseline;
        case 33: return &c->host;
        case 34: return &c->reasoning_effort;
        case 35: return &c->api_key;
        case 36: return &c->api_key_env;
        case 37: return &c->served_model_name;
        case 38: return &c->reasoning_format;
        case 39: return &c->generation_config;
        case 40: return &c->override_chat_template;
        case 41: return &c->debug_draft_oracle;
        case 42: return &c->expert_stats;
        case 43: return &c->expert_profile;
        case 44: return &c->expert_split;
        case 45: return &c->weight_sidecar;
        case 46: return &c->draft_expert_placement;
        case 47: return &c->lora.dir;
        default: return nullptr;
    }
}

void apply_scalars(Config* c, const RadRustConfigScalars& s) {
    c->tp                           = s.tp;
    c->tp_wire_exact                = s.tp_wire_exact;
    c->shard_trunk                  = s.shard_trunk;
    c->shard_attn                   = s.shard_attn;
    c->tp_attn_rows                 = s.tp_attn_rows;
    c->weight_prefetch              = s.weight_prefetch;
    c->row_prefetch                 = s.row_prefetch;
    c->tp_wire_min_kb               = s.tp_wire_min_kb;
    c->p2p                          = s.p2p;
    c->max_tok                      = s.max_tok;
    c->busy_prefill_chunk           = s.busy_prefill_chunk;
    c->prefill_interleave_share     = s.prefill_interleave_share;
    c->prefill_interleave_set       = s.prefill_interleave_set;
    c->long_prefill_token_threshold = s.long_prefill_token_threshold;
    c->prefill_interleave           = s.prefill_interleave;
    c->mixed_step_target_ms         = s.mixed_step_target_ms;
    c->prefill_room_gate            = s.prefill_room_gate;
    c->preempt_wait_ms              = s.preempt_wait_ms;
    c->sched_policy                 = static_cast<Config::SchedPolicy>(s.sched_policy);
    c->sched_max_wait_ms            = s.sched_max_wait_ms;
    c->max_seqs                     = s.max_seqs;
    c->max_ctx                      = s.max_ctx;
    c->gpu_headroom_mib             = s.gpu_headroom_mib;
    c->gpu_memory_mib               = s.gpu_memory_mib;
    c->kv_resident                  = s.kv_resident;
    c->kv_host_tokens               = s.kv_host_tokens;
    c->host_pool_mib                = s.host_pool_mib;
    c->host_headroom_mib            = s.host_headroom_mib;
    c->weights_disk_tier            = s.weights_disk_tier;
    c->copyless_residents           = s.copyless_residents;
    c->embedding_placement          = static_cast<TablePlacement>(s.embedding_placement);
    c->embedding_placement_given    = s.embedding_placement_given;
    c->ngram_placement              = static_cast<TablePlacement>(s.ngram_placement);
    c->tower_placement              = static_cast<TablePlacement>(s.tower_placement);
    c->deterministic                = s.deterministic;
    c->control_vector_given         = s.control_vector_given;
    c->control_vector_slots         = s.control_vector_slots;
    c->checkpoint_interval          = s.checkpoint_interval;
    c->prefill_span                 = s.prefill_span;
    c->prefill_span_step            = s.prefill_span_step;
    c->prefill_span_min             = s.prefill_span_min;
    c->prefill_tail_snapshot        = s.prefill_tail_snapshot;
    c->prefill_span_first           = s.prefill_span_first;
    c->checkpoint_slots             = s.checkpoint_slots;
    c->prefix_cache                 = s.prefix_cache;
    c->prefix_exact                 = s.prefix_exact;
    c->checkpoint_draft_window      = s.checkpoint_draft_window;
    c->prefix_cache_mib             = s.prefix_cache_mib;
    c->prefix_cache_ttl             = s.prefix_cache_ttl;
    c->handoff_pool_mib             = s.handoff_pool_mib;
    c->handoff_p2p_mib              = s.handoff_p2p_mib;
    c->handoff_min_tokens           = s.handoff_min_tokens;
    c->handoff_mixed_quant          = s.handoff_mixed_quant;
    c->n_spec                       = s.n_spec;
    c->spec_ngram                   = s.spec_ngram;
    c->spec_ngram_min               = s.spec_ngram_min;
    c->spec_ngram_max               = s.spec_ngram_max;
    c->draft_window                 = static_cast<DraftWindow>(s.draft_window);
    c->draft_short_from             = s.draft_short_from;
    c->draft_max_lanes              = s.draft_max_lanes;
    c->draft_min_accept             = s.draft_min_accept;
    c->draft_depth0                 = s.draft_depth0;
    c->draft_probe                  = s.draft_probe;
    c->draft_probe_backoff          = s.draft_probe_backoff;
    c->draft_hybrid                 = s.draft_hybrid;
    c->draft_hybrid_match           = s.draft_hybrid_match;
    c->dspark_walk                  = s.dspark_walk;
    c->draft_coupling               = s.draft_coupling;
    c->draft_verify_block           = s.draft_verify_block;
    c->draft_verify_traversal       = s.draft_verify_traversal;
    c->draft_depth_adaptive         = s.draft_depth_adaptive;
    c->draft_depth_max              = s.draft_depth_max;
    c->draft_depth_min              = s.draft_depth_min;
    c->draft_depth_lag              = s.draft_depth_lag;
    c->draft_depth_stat             = s.draft_depth_stat;
    c->draft_depth_stop             = s.draft_depth_stop;
    c->draft_depth_load             = s.draft_depth_load;
    c->draft_depth_load_from        = s.draft_depth_load_from;
    c->draft_depth_load_min         = s.draft_depth_load_min;
    c->draft_depth_load_late        = s.draft_depth_load_late;
    c->draft_depth_load_online      = s.draft_depth_load_online;
    c->draft_suffix                 = s.draft_suffix;
    c->draft_suffix_min_match       = s.draft_suffix_min_match;
    c->draft_suffix_max             = s.draft_suffix_max;
    c->draft_suffix_min_score       = s.draft_suffix_min_score;
    c->kld_top                      = s.kld_top;
    c->calib_layer_lo               = s.calib_layer_lo;
    c->calib_layer_hi               = s.calib_layer_hi;
    c->diagnose_tokens              = s.diagnose_tokens;
    c->diagnose_runs                = s.diagnose_runs;
    c->autodiagnose                 = s.autodiagnose;
    c->mm_max_patches               = s.mm_max_patches;
    c->image_gen_max_pixels         = s.image_gen_max_pixels;
    c->image_gen_max_refs           = s.image_gen_max_refs;
    c->thinking_token_budget        = s.thinking_token_budget;
    c->port                         = s.port;
    c->keyless_remote_access        = s.keyless_remote_access;
    c->sample_temp                  = s.sample_temp;
    c->sample_top_k                 = s.sample_top_k;
    c->sample_top_p                 = s.sample_top_p;
    c->sample_min_p                 = s.sample_min_p;

    auto set_opt = [](auto& dst, bool has, auto v) {
        if (has) dst = v;
        else dst.reset();
    };
    set_opt(c->sample_typical_p,          s.has_sample_typical_p,          s.sample_typical_p);
    set_opt(c->sample_rep_penalty,        s.has_sample_rep_penalty,        s.sample_rep_penalty);
    set_opt(c->sample_pres_penalty,       s.has_sample_pres_penalty,       s.sample_pres_penalty);
    set_opt(c->sample_freq_penalty,       s.has_sample_freq_penalty,       s.sample_freq_penalty);
    set_opt(c->sample_dry_multiplier,     s.has_sample_dry_multiplier,     s.sample_dry_multiplier);
    set_opt(c->sample_dry_base,           s.has_sample_dry_base,           s.sample_dry_base);
    set_opt(c->sample_xtc_probability,    s.has_sample_xtc_probability,    s.sample_xtc_probability);
    set_opt(c->sample_xtc_threshold,      s.has_sample_xtc_threshold,      s.sample_xtc_threshold);
    set_opt(c->sample_penalty_last_n,     s.has_sample_penalty_last_n,     s.sample_penalty_last_n);
    set_opt(c->sample_dry_allowed_length, s.has_sample_dry_allowed_length, s.sample_dry_allowed_length);
    set_opt(c->sample_dry_penalty_last_n, s.has_sample_dry_penalty_last_n, s.sample_dry_penalty_last_n);

    c->default_max_tokens           = s.default_max_tokens;
    c->max_tokens_cap               = s.max_tokens_cap;
    c->max_n                        = s.max_n;
    c->max_queued_requests          = s.max_queued_requests;
    c->max_stop_strings             = s.max_stop_strings;
    c->max_stop_bytes               = s.max_stop_bytes;
    c->http_threads                 = s.http_threads;
    c->http_read_timeout_s          = s.http_read_timeout_s;
    c->http_write_timeout_s         = s.http_write_timeout_s;
    c->http_keep_alive_timeout_s    = s.http_keep_alive_timeout_s;
    c->http_max_body_mib            = s.http_max_body_mib;
    c->retry_after_s                = s.retry_after_s;
    c->cors                         = s.cors;

    set_opt(c->image_min_pixels,       s.has_image_min_pixels,       s.image_min_pixels);
    set_opt(c->image_max_pixels,       s.has_image_max_pixels,       s.image_max_pixels);
    set_opt(c->video_min_pixels,       s.has_video_min_pixels,       s.video_min_pixels);
    set_opt(c->video_max_pixels,       s.has_video_max_pixels,       s.video_max_pixels);
    set_opt(c->video_fps,              s.has_video_fps,              s.video_fps);
    set_opt(c->video_min_frames,       s.has_video_min_frames,       s.video_min_frames);
    set_opt(c->video_max_frames,       s.has_video_max_frames,       s.video_max_frames);
    set_opt(c->video_max_frame_tokens, s.has_video_max_frame_tokens, s.video_max_frame_tokens);
    set_opt(c->max_source_pixels,      s.has_max_source_pixels,      s.max_source_pixels);
    set_opt(c->image_tokens,           s.has_image_tokens,           s.image_tokens);

    c->debug_graph                  = s.debug_graph;
    c->debug_selection              = s.debug_selection;
    c->debug_placement              = s.debug_placement;
    c->profile_ops                  = s.profile_ops;
    c->expert_pin_top               = s.expert_pin_top;
    c->draft_expert_placement_given = s.draft_expert_placement_given;
    c->live_view                    = s.live_view;
    c->accept_reference_kernels     = s.accept_reference_kernels;
    c->proceed_incompatible         = s.proceed_incompatible;
    c->lora.max_loras               = s.lora_max_loras;
    c->lora.max_rank                = s.lora_max_rank;
}

void cb_set_str(void* ctx, uint32_t field, const uint8_t* ptr, size_t len) {
    auto* c = static_cast<Config*>(ctx);
    if (std::string* dst = str_field_ptr(c, field)) {
        dst->assign(ptr ? reinterpret_cast<const char*>(ptr) : "", ptr ? len : 0);
    }
}

void cb_clear_str_vec(void* ctx, uint32_t field) {
    auto* c = static_cast<Config*>(ctx);
    switch (field) {
        case 0: c->kernel_hierarchy.clear(); break;
        case 1: c->allow_hosts.clear(); break;
        case 2: c->trusted_proxies.clear(); break;
        case 3: c->lora.targets.clear(); break;
        case 4:
            if (c->sample_dry_seq_breakers) c->sample_dry_seq_breakers->clear();
            break;
    }
}

void cb_push_str_vec(void* ctx, uint32_t field, const uint8_t* ptr, size_t len) {
    auto* c = static_cast<Config*>(ctx);
    std::string val(ptr ? reinterpret_cast<const char*>(ptr) : "", ptr ? len : 0);
    switch (field) {
        case 0: c->kernel_hierarchy.push_back(std::move(val)); break;
        case 1: c->allow_hosts.push_back(std::move(val)); break;
        case 2: c->trusted_proxies.push_back(std::move(val)); break;
        case 3: c->lora.targets.push_back(std::move(val)); break;
        case 4:
            if (!c->sample_dry_seq_breakers) c->sample_dry_seq_breakers.emplace();
            c->sample_dry_seq_breakers->push_back(std::move(val));
            break;
    }
}

void cb_clear_int_vec(void* ctx, uint32_t field) {
    auto* c = static_cast<Config*>(ctx);
    switch (field) {
        case 0: c->diagnose_concurrency.clear(); break;
        case 1: c->diagnose_prefill.clear(); break;
    }
}

void cb_push_int_vec(void* ctx, uint32_t field, int32_t val) {
    auto* c = static_cast<Config*>(ctx);
    switch (field) {
        case 0: c->diagnose_concurrency.push_back(val); break;
        case 1: c->diagnose_prefill.push_back(val); break;
    }
}

void cb_clear_pairs(void* ctx, uint32_t field) {
    auto* c = static_cast<Config*>(ctx);
    switch (field) {
        case 0: c->lora.adapters.clear(); break;
        case 1: c->reasoning_effort_map.clear(); break;
        case 2: c->chat_template_kwargs.clear(); break;
        case 3: c->given.clear(); break;
    }
}

void cb_push_pair(void* ctx, uint32_t field,
                  const uint8_t* k_ptr, size_t k_len,
                  const uint8_t* v_ptr, size_t v_len) {
    auto* c = static_cast<Config*>(ctx);
    std::string k(k_ptr ? reinterpret_cast<const char*>(k_ptr) : "", k_ptr ? k_len : 0);
    std::string v(v_ptr ? reinterpret_cast<const char*>(v_ptr) : "", v_ptr ? v_len : 0);
    switch (field) {
        case 0: c->lora.adapters.emplace_back(std::move(k), std::move(v)); break;
        case 1: c->reasoning_effort_map[std::move(k)] = std::move(v); break;
        case 2: c->chat_template_kwargs[std::move(k)] = std::move(v); break;
        case 3: c->given[std::move(k)] = std::move(v); break;
    }
}

void cb_set_dry_breakers_present(void* ctx, bool present) {
    auto* c = static_cast<Config*>(ctx);
    if (present) {
        if (!c->sample_dry_seq_breakers) c->sample_dry_seq_breakers.emplace();
    } else {
        c->sample_dry_seq_breakers.reset();
    }
}

void cb_set_log_level(void* /*ctx*/, int32_t level) {
    if (level == 1) log_set_level(Log::Debug);
    else if (level >= 2) log_set_level(Log::Trace);
}

void cb_on_err(void* /*ctx*/, const uint8_t* ptr, size_t len) {
    std::string msg(ptr ? reinterpret_cast<const char*>(ptr) : "", ptr ? len : 0);
    RAD_ERR("%s", msg.c_str());
}

bool cb_sampler_ok(const char* field, double v,
                   void (*why_cb)(void*, const uint8_t*, size_t), void* why_ctx) {
    std::string why;
    if (server::sampler_value_ok(field, v, &why)) return true;
    if (why_cb && !why.empty()) {
        why_cb(why_ctx, reinterpret_cast<const uint8_t*>(why.data()), why.size());
    }
    return false;
}

bool cb_cidr_ok(const uint8_t* ptr, size_t len) {
    std::string s(ptr ? reinterpret_cast<const char*>(ptr) : "", ptr ? len : 0);
    return server::cidr_valid(s);
}

void cb_write_stderr(void* /*ctx*/, const uint8_t* ptr, size_t len) {
    if (ptr && len > 0) std::fwrite(ptr, 1, len, stderr);
}

}  /* namespace */

const ConfigFlag* config_flags(size_t* n) {
    static const std::vector<ConfigFlag> kFlags = [] {
        size_t cnt = 0;
        const RadRustConfigFlag* raw = rad_rust_config_flags(&cnt);
        std::vector<ConfigFlag> out;
        out.reserve(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            out.push_back(ConfigFlag{raw[i].name, raw[i].arg, raw[i].help});
        }
        return out;
    }();
    if (n) *n = kFlags.size();
    return kFlags.data();
}

void config_usage(const char* argv0) {
    rad_rust_config_usage(argv0, cb_write_stderr, nullptr);
}

int config_parse(int argc, char** argv, Config* c) {
    if (!c) return RAD_E_INVAL;
    ConfigViewOwner init(*c);
    RadRustConfigScalars out_scalars = init.view.scalars;
    static constexpr RadRustConfigCallbacks kCbs = {
        cb_set_str,
        cb_clear_str_vec,
        cb_push_str_vec,
        cb_clear_int_vec,
        cb_push_int_vec,
        cb_clear_pairs,
        cb_push_pair,
        cb_set_dry_breakers_present,
        cb_set_log_level,
        cb_on_err,
        cb_sampler_ok,
        cb_cidr_ok,
    };
    const int32_t rc = rad_rust_config_parse(
        argc, argv, &init.view, &out_scalars, &kCbs, c);
    if (rc == 1) return 1;
    apply_scalars(c, out_scalars);
    return rc;
}

namespace diag {

std::vector<ConfigRow> config_rows(const Config& c) {
    ConfigViewOwner view(c);
    std::vector<ConfigRow> out;
    auto cb = [](void* ctx,
                 const uint8_t* flag_p, size_t flag_n,
                 const uint8_t* val_p,  size_t val_n,
                 const uint8_t* src_p,  size_t src_n) {
        auto* rows = static_cast<std::vector<ConfigRow>*>(ctx);
        rows->push_back(ConfigRow{
            std::string(flag_p ? reinterpret_cast<const char*>(flag_p) : "", flag_p ? flag_n : 0),
            std::string(val_p  ? reinterpret_cast<const char*>(val_p)  : "", val_p  ? val_n  : 0),
            std::string(src_p  ? reinterpret_cast<const char*>(src_p)  : "", src_p  ? src_n  : 0),
            "",
        });
    };
    rad_rust_config_rows(&view.view, cb, &out);
    return out;
}

std::vector<std::string> config_option_names() {
    std::vector<std::string> out;
    auto cb = [](void* ctx, const uint8_t* p, size_t n) {
        auto* names = static_cast<std::vector<std::string>*>(ctx);
        names->emplace_back(p ? reinterpret_cast<const char*>(p) : "", p ? n : 0);
    };
    rad_rust_config_option_names(cb, &out);
    return out;
}

}  /* namespace diag */

}  /* namespace rad */
