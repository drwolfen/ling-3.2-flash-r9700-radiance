#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RadRustGbnfSharedVocab RadRustGbnfSharedVocab;
typedef struct RadRustGbnfMaskPlan RadRustGbnfMaskPlan;

typedef struct RadRustGbnfVocabInfo {
    double   build_ms;
    size_t   bytes;
    int32_t  n_tokens;
    size_t   trie_nodes;
    uint32_t trie_depth;
    size_t   resume_counts[3];
} RadRustGbnfVocabInfo;

typedef struct RadRustGbnfPlanStats {
    double   ms;
    uint64_t work;
    size_t   classes;
    size_t   keys;
    size_t   max_depth;
    size_t   dense;
    size_t   rem_nodes;
    size_t   max_rem;
    size_t   bytes;
} RadRustGbnfPlanStats;

typedef struct RadRustGbnfPlanState {
    uint64_t gen;
    int32_t  id;
} RadRustGbnfPlanState;

typedef struct RadRustGbnfPartialUtf8 {
    uint32_t value;
    int32_t  n_remain;
} RadRustGbnfPartialUtf8;

typedef struct RadRustGbnfElement {
    uint32_t type;
    uint32_t value;
} RadRustGbnfElement;

int32_t rad_rust_decode_utf8(const uint8_t* src, size_t len,
                             RadRustGbnfPartialUtf8 partial_start,
                             uint32_t* out_cps, size_t out_cap,
                             size_t* out_len, RadRustGbnfPartialUtf8* out_partial);

int32_t rad_rust_decode_utf8_one(const char* src, uint32_t* out_cp, size_t* out_used,
                                 uint8_t* err_buf, size_t err_cap);

RadRustGbnfSharedVocab* rad_rust_gbnf_shared_vocab_build(int32_t n_tokens,
                                                         const uint8_t* const* pieces,
                                                         const size_t* piece_lens,
                                                         const uint8_t* is_eog);
void                    rad_rust_gbnf_shared_vocab_free(RadRustGbnfSharedVocab* vx);
int32_t                 rad_rust_gbnf_shared_vocab_info(const RadRustGbnfSharedVocab* vx,
                                                        RadRustGbnfVocabInfo* out);

int32_t rad_rust_gbnf_plan_build(const RadRustGbnfElement* elems, size_t n_elems,
                                 const uint32_t* rule_starts, size_t n_rules,
                                 uint32_t root, const RadRustGbnfSharedVocab* vx,
                                 const uint8_t* const* rule_names, const size_t* rule_name_lens,
                                 size_t n_rule_names, RadRustGbnfMaskPlan** out_plan,
                                 RadRustGbnfPlanStats* out_stats, uint8_t* err_buf, size_t err_cap);
void    rad_rust_gbnf_plan_free(RadRustGbnfMaskPlan* plan);

int32_t rad_rust_gbnf_plan_fill(const RadRustGbnfMaskPlan* plan,
                                const uint32_t* stack_lens, const uint32_t* stack_elems,
                                size_t n_stacks, RadRustGbnfPartialUtf8 partial,
                                bool allow_eog, uint32_t* bitmask, int64_t n_words,
                                uint8_t* err_buf, size_t err_cap);

typedef void (*RadRustGbnfFetchStacksFn)(void* ctx, const uint32_t** out_lens,
                                         const uint32_t** out_elems);
typedef void (*RadRustGbnfOutStacksFn)(void* ctx, const uint32_t* lens, size_t n_stacks,
                                       const uint32_t* elems);

int32_t rad_rust_gbnf_plan_step(const RadRustGbnfMaskPlan* plan, size_t n_stacks,
                                RadRustGbnfFetchStacksFn fetch_cb,
                                RadRustGbnfOutStacksFn out_cb, void* ctx,
                                RadRustGbnfPlanState* at, const uint32_t* cps, size_t n_cps,
                                uint64_t* work_used, uint64_t work_limit, bool* out_same,
                                uint8_t* err_buf, size_t err_cap);

int64_t rad_rust_gbnf_find_left_recursion(const RadRustGbnfElement* elems, size_t n_elems,
                                          const uint32_t* rule_starts, size_t n_rules);

typedef int32_t (*RadRustGbnfTokenizeFn)(void* ctx, const uint8_t* text, size_t text_len,
                                         int32_t* out_id);
typedef void (*RadRustGbnfSymFn)(void* ctx, const uint8_t* name, size_t name_len, uint32_t id);
typedef void (*RadRustGbnfRuleFn)(void* ctx, uint32_t rule_id, const RadRustGbnfElement* elems,
                                  size_t n_elems);

int32_t rad_rust_gbnf_parse(const char* src, RadRustGbnfTokenizeFn tokenize_cb,
                            RadRustGbnfSymFn sym_cb, RadRustGbnfRuleFn rule_cb, void* ctx,
                            uint8_t* err_buf, size_t err_cap);

typedef struct RadRustSampleParams {
    uint64_t seed;
    uint64_t pos;
    float    temp;
    float    top_p;
    float    min_p;
    float    typical_p;
    float    rep_penalty;
    float    freq_penalty;
    float    pres_penalty;
    float    xtc_probability;
    float    xtc_threshold;
    float    dry_multiplier;
    float    dry_base;
    int32_t  top_k;
    int32_t  penalty_last_n;
    int32_t  dry_allowed_length;
    int32_t  dry_penalty_last_n;
    int32_t  hist_off;
    int32_t  hist_len;
    int32_t  mask_row;
    int32_t  flags;
    int32_t  dry_rep_limit;
} RadRustSampleParams;

typedef struct RadRustMtpCoupleDraw {
    uint64_t seed, base, seq;
    int32_t  card;
    uint32_t mode;
} RadRustMtpCoupleDraw;

typedef struct RadRustMtpCoupleState {
    RadRustMtpCoupleDraw draw;
    uint64_t             pos;
    int32_t              status, round, x, count;
    int32_t              ids[8];
    double               q[8];
    int32_t              nkids;
    int32_t              scheme;
    int32_t              blk;
    int32_t              pad_;
} RadRustMtpCoupleState;

typedef struct RadRustSamplerTrigger {
    int32_t        trigger_type;
    const uint8_t* value;
    size_t         value_len;
} RadRustSamplerTrigger;

typedef struct RadRustSamplerAdmitSpec {
    float                        temp;
    float                        top_p;
    float                        min_p;
    float                        typical_p;
    float                        rep_penalty;
    float                        freq_penalty;
    float                        pres_penalty;
    float                        xtc_probability;
    float                        xtc_threshold;
    float                        dry_multiplier;
    float                        dry_base;
    int32_t                      top_k;
    int32_t                      penalty_last_n;
    int32_t                      dry_allowed_length;
    int32_t                      dry_penalty_last_n;
    int32_t                      ngram_ban_n;
    int32_t                      ngram_window;
    int32_t                      n_probs;
    int32_t                      thinking_budget;
    size_t                       dry_breakers_count;
    bool                         has_grammar;
    bool                         grammar_lazy;
    bool                         temp_last;
    int64_t                      max_candidates;
    bool                         vocab_parallel;
    bool                         has_vocab;
    bool                         has_op_logprobs;
    bool                         has_op_argmax;
    bool                         has_op_temp;
    bool                         has_op_pick;
    bool                         has_op_topk;
    bool                         has_op_topp;
    bool                         has_op_minp;
    bool                         has_op_typical;
    bool                         has_op_xtc;
    bool                         has_op_temp_late;
    bool                         has_op_dry;
    bool                         has_op_ngram_ban;
    bool                         has_op_mask;
    bool                         has_op_penalties;
    const RadRustSamplerTrigger* triggers;
    size_t                       n_triggers;
} RadRustSamplerAdmitSpec;

typedef struct RadRustSamplerRunFlags {
    bool any_mask;
    bool any_greedy;
    bool any_chain;
    bool any_penalty;
    bool any_dry;
    bool any_xtc;
    bool any_topp;
    bool any_minp;
    bool any_typ;
    bool any_temp;
} RadRustSamplerRunFlags;

typedef struct RadRustTokenLogprobs {
    int32_t token;
    float   logprob;
    int32_t n_top;
    int32_t top_id[20];
    float   top_lp[20];
} RadRustTokenLogprobs;

typedef int32_t (*RadRustSamplerTokenizeFn)(void* ctx, const uint8_t* text, size_t len,
                                            size_t* out_n, int32_t* out_first);
typedef void (*RadRustSamplerEmitWordFn)(void* ctx, const uint8_t* ptr, size_t len);
typedef void (*RadRustSamplerEmitTokFn)(void* ctx, int32_t tok);
typedef int32_t (*RadRustSamplerDryRepLimitFn)(const void* ctx, const int32_t* window, int32_t n);
typedef bool (*RadRustSamplerDryIsSingleFn)(const void* ctx, int32_t tok);

typedef struct RadRustSamplerStageRowIn {
    int64_t                     row;
    uint64_t                    seed;
    int64_t                     n_out;
    int32_t                     dk;
    int64_t                     vocab_off;
    int64_t                     n_vocab_local;
    int64_t                     max_hist;
    int64_t                     mask_words;
    bool                        vocab_parallel;
    float                       temp;
    float                       top_p;
    float                       min_p;
    float                       typical_p;
    float                       rep_penalty;
    float                       freq_penalty;
    float                       pres_penalty;
    float                       xtc_probability;
    float                       xtc_threshold;
    float                       dry_multiplier;
    float                       dry_base;
    int32_t                     top_k;
    int32_t                     penalty_last_n;
    int32_t                     dry_allowed_length;
    int32_t                     dry_penalty_last_n;
    int32_t                     ngram_ban_n;
    int32_t                     ngram_window;
    int32_t                     n_probs;
    bool                        greedy;
    bool                        temp_last;
    bool                        pen;
    bool                        dry;
    bool                        ngram;
    const int32_t*              prompt;
    int64_t                     n_prompt;
    const int32_t*              output;
    const int32_t*              anc;
    const int32_t*              ngram_whitelist;
    size_t                      ngram_wl_len;
    const void*                 brk_ctx;
    const uint32_t*             brk_singles;
    size_t                      brk_singles_len;
    RadRustSamplerDryRepLimitFn rep_limit_cb;
    RadRustSamplerDryIsSingleFn is_single_cb;
    int64_t                     dry_floor;
} RadRustSamplerStageRowIn;

typedef struct RadRustSamplerStageRowOut {
    bool  any_brk;
    bool  any_late;
    bool  any_ngram;
    bool  any_ngram_wl;
    float lp_temp;
} RadRustSamplerStageRowOut;

int64_t rad_rust_sampler_rows_for(int64_t max_seqs, int32_t max_spec, int64_t max_tok);
bool    rad_rust_sampler_penalties_on(int32_t penalty_last_n, float rep, float freq, float pres);
bool    rad_rust_sampler_dry_on(float multiplier, float base, int32_t penalty_last_n);
bool    rad_rust_sampler_dry_gen_only(void);
bool    rad_rust_sampler_dry_reset_on_think_close(void);
bool    rad_rust_sampler_dry_skip_constrained(void);
bool    rad_rust_sampler_dry_skip_think(void);
bool    rad_rust_sampler_pen_skip_think(void);
bool    rad_rust_sampler_think_freeze(const int32_t* toks, int64_t n);
float   rad_rust_sampler_think_soft_close_frac(void);
bool    rad_rust_sampler_is_think_boundary_piece(const uint8_t* ptr, size_t len);
bool    rad_rust_sampler_ngram_ban_on(int32_t ngram_ban_n);
void    rad_rust_sampler_shard_mask(const uint32_t* mask_full, size_t full_words, int64_t vocab_off,
                                    int64_t n_vocab, int64_t n_vocab_local, uint32_t* dst,
                                    int64_t mask_words);
int32_t rad_rust_sampler_resolve_triggers(const RadRustSamplerTrigger* triggers, size_t n_triggers,
                                          RadRustSamplerTokenizeFn tokenize_cb, void* tokenize_ctx,
                                          RadRustSamplerEmitWordFn emit_word,
                                          RadRustSamplerEmitTokFn emit_tok, void* emit_ctx,
                                          uint8_t* err_buf, size_t err_cap);
int32_t rad_rust_sampler_check_request(const RadRustSamplerAdmitSpec* spec,
                                       RadRustSamplerTokenizeFn tokenize_cb, void* tokenize_ctx,
                                       uint8_t* err_buf, size_t err_cap);
void    rad_rust_sampler_init_greedy_stage(RadRustSampleParams* out_params, int64_t cap,
                                           bool vocab_parallel);
void    rad_rust_sampler_scan_run_flags(const RadRustSampleParams* params, int64_t n_seq,
                                        RadRustSamplerRunFlags* out);
void    rad_rust_sampler_force_close(RadRustSampleParams* p, int64_t row, int32_t close,
                                     int64_t vocab_off, int64_t n_vocab_local, bool vocab_parallel,
                                     const uint32_t* mask_full, size_t mask_full_words,
                                     uint32_t* dst, int64_t mask_words);
void    rad_rust_sampler_suppress(RadRustSampleParams* p, int64_t row, const int32_t* ids,
                                  size_t n_ids, int64_t vocab_off, int64_t n_vocab_local,
                                  uint32_t* dst, int64_t mask_words);
void    rad_rust_sampler_build_ancestors(int32_t k, const int32_t* draft, const int32_t* tpar,
                                         int32_t* anc_out, int32_t* dk_out, int32_t* trav_row,
                                         int64_t row);
bool    rad_rust_sampler_couple_bind(const RadRustMtpCoupleState* c, uint64_t seq, uint64_t seed,
                                     uint64_t n_out, int32_t k, int32_t draft_x, int64_t vocab);
void    rad_rust_sampler_stage_row(const RadRustSamplerStageRowIn* inp,
                                   RadRustSampleParams* p_out, RadRustSampleParams* late_out,
                                   int32_t* ngram_out, uint32_t* ngram_wl_out, int32_t* hist_out,
                                   uint8_t* brk_out, RadRustSamplerStageRowOut* flags_out);
int32_t rad_rust_sampler_merge_logprob_rows(const float* st, int32_t w_ranks, int32_t k,
                                            double* log_z, int32_t* ids, float* vals, int32_t cap);
float   rad_rust_sampler_raw_logit(const RadRustSampleParams* p, float temp, const int32_t* hist,
                                   int64_t hist_len, const void* brk_ctx,
                                   RadRustSamplerDryRepLimitFn rep_limit_cb,
                                   RadRustSamplerDryIsSingleFn is_single_cb, int32_t token,
                                   float v);
int32_t rad_rust_sampler_logprobs_for(const float* lp_host_row, int32_t w_ranks, int32_t lp_k,
                                      int32_t n_top_req, int32_t token,
                                      const RadRustSampleParams* p, float temp, const int32_t* hist,
                                      int64_t hist_len, const void* brk_ctx,
                                      RadRustSamplerDryRepLimitFn rep_limit_cb,
                                      RadRustSamplerDryIsSingleFn is_single_cb, const int32_t* ci,
                                      const float* cv, int64_t n_cand, RadRustTokenLogprobs* out,
                                      int32_t* warn_code);

#ifdef __cplusplus
}
#endif
