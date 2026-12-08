#pragma once

#include "rad_rust_ffi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* rad-server: text_split */
typedef struct RadRustTextSplitter RadRustTextSplitter;
RadRustTextSplitter* rad_rust_text_splitter_new(int32_t mode);
void                 rad_rust_text_splitter_free(RadRustTextSplitter* s);
void                 rad_rust_text_splitter_reset(RadRustTextSplitter* s, int32_t mode);
size_t               rad_rust_text_splitter_pending_len(const RadRustTextSplitter* s);
size_t               rad_rust_text_splitter_push(RadRustTextSplitter* s, const uint8_t* ptr,
                                                 size_t len, bool is_final,
                                                 void (*cb)(void*, const uint8_t*, size_t),
                                                 void* ctx);
size_t               rad_rust_text_split_take(const uint8_t* ptr, size_t len, int32_t mode,
                                              bool is_final,
                                              void (*cb)(void*, const uint8_t*, size_t),
                                              void* ctx);

/* rad-server: json_partial */
bool rad_rust_json_quote_append(const uint8_t* ptr, size_t len,
                                void (*cb)(void*, const uint8_t*, size_t), void* ctx);

/* rad-server: metrics */
RadRustHistogram* rad_rust_hist_new_ttft(void);
RadRustHistogram* rad_rust_hist_new_tpot(void);
RadRustHistogram* rad_rust_hist_new_latency(void);
RadRustHistogram* rad_rust_hist_new_1_2_5(int64_t max_value);
size_t            rad_rust_hist_len(const RadRustHistogram* h);
size_t            rad_rust_hist_snapshot(const RadRustHistogram* h, uint64_t* out_buckets,
                                         size_t n_buckets, uint64_t* out_count, double* out_sum);
size_t            rad_rust_buckets_ttft(double* out, size_t cap);
size_t            rad_rust_buckets_tpot(double* out, size_t cap);
size_t            rad_rust_buckets_latency(double* out, size_t cap);
size_t            rad_rust_buckets_1_2_5(int64_t max_value, double* out, size_t cap);
void              rad_rust_esc_label(const uint8_t* ptr, size_t len,
                                     void (*cb)(void*, const uint8_t*, size_t), void* ctx);
size_t            rad_rust_fmt_prom_num(double v, char* out, size_t cap);

/* rad-server: history */
typedef struct RadRustRingF64 RadRustRingF64;
typedef struct RadRustTsRing RadRustTsRing;
typedef struct RadRustSeriesStats {
    size_t count;
    double min;
    double max;
    double mean;
    double last;
} RadRustSeriesStats;

RadRustRingF64* rad_rust_ring_f64_new(size_t cap);
void            rad_rust_ring_f64_free(RadRustRingF64* r);
void            rad_rust_ring_f64_push(RadRustRingF64* r, double val);
size_t          rad_rust_ring_f64_len(const RadRustRingF64* r);
size_t          rad_rust_ring_f64_cap(const RadRustRingF64* r);
void            rad_rust_ring_f64_clear(RadRustRingF64* r);
double          rad_rust_ring_f64_get(const RadRustRingF64* r, size_t idx);

RadRustTsRing* rad_rust_ts_ring_new(size_t cap);
void           rad_rust_ts_ring_free(RadRustTsRing* r);
void           rad_rust_ts_ring_push(RadRustTsRing* r, double t, double v);
size_t         rad_rust_ts_ring_len(const RadRustTsRing* r);
size_t         rad_rust_ts_ring_stats(const RadRustTsRing* r, double since,
                                      RadRustSeriesStats* out);
size_t         rad_rust_ts_ring_downsample(const RadRustTsRing* r, double since, size_t max_points,
                                           double* out_ts, double* out_ys);
size_t         rad_rust_series_stats(const double* values, size_t n, RadRustSeriesStats* out);
size_t         rad_rust_series_downsample(const double* ts, const double* ys, size_t n,
                                          size_t max_points, double* out_ts, double* out_ys);

double rad_rust_history_round4(double v);
double rad_rust_series_round_ms(double at);
size_t rad_rust_series_select_window(const double* t_ptr, size_t t_len, size_t head, size_t len,
                                     size_t keep_s, double since, size_t* out_idx, double* out_t,
                                     size_t out_cap);
bool   rad_rust_series_extract_col(const float* col_ptr, size_t col_len, const size_t* idx_ptr,
                                   size_t idx_len, double* out_vals);

/* rad-server: oai */
#ifndef RAD_RUST_STR_SLICE_DEFINED
#define RAD_RUST_STR_SLICE_DEFINED
typedef struct RadRustStrSlice {
    const uint8_t* ptr;
    size_t         len;
} RadRustStrSlice;
#endif

typedef struct RadRustKvSlice {
    RadRustStrSlice key;
    RadRustStrSlice val;
} RadRustKvSlice;

typedef struct RadRustOaiSampling {
    float    temp;
    int32_t  top_k;
    float    top_p;
    float    min_p;
    float    typical_p;
    float    rep_penalty;
    float    freq_penalty;
    float    pres_penalty;
    int32_t  penalty_last_n;
    float    dry_multiplier;
    float    dry_base;
    int32_t  dry_allowed_length;
    int32_t  dry_penalty_last_n;
    float    xtc_probability;
    float    xtc_threshold;
    bool     temp_last;
    int32_t  n_probs;
    uint64_t seed;
    int32_t  ngram_ban_n;
    int32_t  ngram_window;
} RadRustOaiSampling;

typedef struct RadRustOaiLimits {
    RadRustStrSlice        model_id;
    RadRustStrSlice        version;
    int64_t                max_ctx;
    int64_t                default_max_tokens;
    int64_t                max_tokens_cap;
    int32_t                max_n;
    int64_t                max_stops;
    int64_t                max_stop_bytes;
    bool                   allow_image;
    bool                   allow_video;
    bool                   allow_audio;
    bool                   supports_logprobs;
    bool                   control_vector_names;
    RadRustStrSlice        default_reasoning_effort;
    const RadRustStrSlice* reasoning_efforts;
    size_t                 reasoning_efforts_n;
    const RadRustStrSlice* template_off_efforts;
    size_t                 template_off_efforts_n;
    const RadRustKvSlice*  reasoning_effort_map;
    size_t                 reasoning_effort_map_n;
    bool                   probe;
    int64_t                default_thinking_budget;
    RadRustOaiSampling     default_sampling;
    const RadRustStrSlice* default_dry_breakers;
    size_t                 default_dry_breakers_n;
    bool                   default_dry_breakers_set;
    const RadRustKvSlice*  default_template_kwargs;
    size_t                 default_template_kwargs_n;
    RadRustStrSlice        reasoning_format;
} RadRustOaiLimits;

typedef struct RadRustOaiTimings {
    bool    valid;
    int64_t prompt_n;
    int64_t cache_n;
    double  prompt_ms;
    int64_t predicted_n;
    int64_t decode_n;
    double  predicted_ms;
    double  preempted_ms;
    int64_t draft_n;
    int64_t draft_n_accepted;
    double  ttft_ms;
    double  total_ms;
} RadRustOaiTimings;

typedef struct RadRustOaiUsage {
    int64_t prompt;
    int64_t completion;
    int64_t cached;
    int64_t reasoning;
} RadRustOaiUsage;

typedef struct RadRustOaiLogprobAlt {
    int32_t         token;
    RadRustStrSlice text;
    RadRustStrSlice bytes;
    float           logprob;
} RadRustOaiLogprobAlt;

typedef struct RadRustOaiLogprobEntry {
    int32_t                     token;
    RadRustStrSlice             text;
    RadRustStrSlice             bytes;
    float                       logprob;
    const RadRustOaiLogprobAlt* top;
    size_t                      top_n;
    size_t                      end;
} RadRustOaiLogprobEntry;

typedef struct RadRustOaiToolCall {
    RadRustStrSlice id;
    RadRustStrSlice name;
    RadRustStrSlice arguments;
} RadRustOaiToolCall;

typedef struct RadRustOaiChoice {
    int32_t                       index;
    RadRustStrSlice               text;
    RadRustStrSlice               content;
    RadRustStrSlice               reasoning;
    const RadRustOaiToolCall*     tool_calls;
    size_t                        tool_calls_n;
    int32_t                       finish;
    const RadRustOaiLogprobEntry* logprobs;
    size_t                        logprobs_n;
    const int32_t*                tokens;
    size_t                        tokens_n;
} RadRustOaiChoice;

typedef struct RadRustOaiModelCard {
    RadRustStrSlice id;
    int64_t         created;
    int64_t         max_model_len;
    RadRustStrSlice root;
    RadRustStrSlice capabilities;
    RadRustStrSlice parent;
} RadRustOaiModelCard;

typedef struct RadRustOaiParsedBase {
    RadRustOaiSampling sampling;
    int64_t            created;
    int32_t            n;
    int32_t            control_vector;
    int32_t            max_tokens;
    int32_t            priority;
    int32_t            image_mode;
    int32_t            image_base_size;
    int32_t            image_size;
    int32_t            n_logprobs;
    bool               stream;
    bool               include_usage;
    bool               timings_per_token;
    bool               return_progress;
    bool               ignore_eos;
    bool               return_tokens;
    bool               want_logprobs;
} RadRustOaiParsedBase;

typedef struct RadRustOaiChatPreOut {
    RadRustOaiParsedBase base;
    int32_t              n_messages;
    int32_t              n_tools;
    bool                 tools_present;
    bool                 legacy_functions;
    bool                 parallel_tool_calls;
    bool                 add_generation_prompt;
    bool                 enable_thinking;
    int64_t              thinking_budget;
} RadRustOaiChatPreOut;

typedef struct RadRustOaiCompletionPreOut {
    RadRustOaiParsedBase base;
    bool                 echo;
} RadRustOaiCompletionPreOut;

typedef struct RadRustOaiEmbedPreOut {
    int64_t created;
    int64_t dimensions;
    int32_t image_tokens;
    bool    base64_embeddings;
    bool    is_messages;
} RadRustOaiEmbedPreOut;

typedef struct RadRustOaiRerankPreOut {
    int64_t created;
    int64_t top_n;
    bool    return_documents;
} RadRustOaiRerankPreOut;

typedef struct RadRustOaiClassifyPreOut {
    int64_t created;
    bool    use_activation;
} RadRustOaiClassifyPreOut;

typedef void (*RadRustBytesCb)(void*, const uint8_t*, size_t);
typedef void (*RadRustOaiErrorCb)(void*, int32_t, const uint8_t*, size_t, const uint8_t*, size_t,
                                  const uint8_t*, size_t, const uint8_t*, size_t,
                                  const uint8_t* const*, const size_t*, size_t, int64_t, int64_t);
typedef void (*RadRustOaiStrCb)(void*, int32_t, const uint8_t*, size_t);
typedef void (*RadRustOaiKvCb)(void*, const uint8_t*, size_t, const uint8_t*, size_t);
typedef void (*RadRustOaiMediaCb)(void*, int32_t, const uint8_t*, size_t);
typedef void (*RadRustOaiPromptItemCb)(void*, int32_t, const uint8_t*, size_t, const int32_t*, size_t);
typedef bool (*RadRustOaiPromptLookupCb)(void*, const uint8_t*, size_t, RadRustBytesCb, void*);

typedef struct RadRustChatDeltaState RadRustChatDeltaState;

int64_t rad_rust_oai_unix_now(void);
size_t  rad_rust_oai_random_id(const char* prefix, uint8_t* out, size_t cap);
void    rad_rust_oai_replace_all(const uint8_t* s_p, size_t s_n, const uint8_t* from_p,
                                 size_t from_n, const uint8_t* to_p, size_t to_n,
                                 RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_base64_encode(const uint8_t* data, size_t len, RadRustBytesCb cb, void* ctx);
bool    rad_rust_oai_base64_decode(const uint8_t* data, size_t len, RadRustBytesCb cb, void* ctx);
int64_t rad_rust_oai_json_value_budget(int64_t max_ctx);
int32_t rad_rust_oai_json_text_depth(const uint8_t* ptr, size_t len);
bool    rad_rust_oai_json_text_too_deep(const uint8_t* ptr, size_t len, int32_t max_depth);
int32_t rad_rust_oai_decode_base64_or_data_url(const uint8_t* s_p, size_t s_n,
                                               const uint8_t* field_p, size_t field_n,
                                               bool require_data_url, RadRustBytesCb out_cb,
                                               void* out_ctx, RadRustOaiErrorCb err_cb,
                                               void* err_ctx);
void    rad_rust_oai_api_error_dump(int32_t status, const uint8_t* type_p, size_t type_n,
                                    const uint8_t* msg_p, size_t msg_n, const uint8_t* param_p,
                                    size_t param_n, const uint8_t* code_p, size_t code_n,
                                    const RadRustStrSlice* sup_p, size_t sup_n,
                                    int64_t n_prompt_tokens, int64_t n_ctx, RadRustBytesCb cb,
                                    void* ctx);
void    rad_rust_oai_request_key_policy(RadRustOaiStrCb cb, void* ctx);
bool    rad_rust_oai_sampler_value_ok(const uint8_t* field_p, size_t field_n, double v,
                                      RadRustBytesCb why_cb, void* why_ctx);
void    rad_rust_oai_dry_breakers(bool set, const RadRustStrSlice* dep, size_t dep_n,
                                  RadRustOaiStrCb cb, void* ctx);
void    rad_rust_oai_request_thinking(const uint8_t* json_p, size_t json_n, bool* out_thinking,
                                      bool* out_effort);
void    rad_rust_oai_apply_off_effort(const RadRustStrSlice* off_p, size_t off_n,
                                      const uint8_t* word_p, size_t word_n, bool replace,
                                      bool* io_enable_thinking, const uint8_t* cur_re_p,
                                      size_t cur_re_n, bool has_cur_re, RadRustBytesCb set_re_cb,
                                      void* set_re_ctx);
void    rad_rust_oai_off_efforts_note(const RadRustStrSlice* off_p, size_t off_n,
                                      RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_apply_template_defaults(const uint8_t* body_json_p, size_t body_json_n,
                                             const RadRustOaiLimits* lim_raw,
                                             bool* io_enable_thinking, RadRustOaiKvCb kv_cb,
                                             void* kv_ctx, RadRustBytesCb rfmt_cb, void* rfmt_ctx);
void    rad_rust_oai_map_reasoning_effort(const RadRustOaiLimits* lim_raw, bool* io_enable_thinking,
                                          const uint8_t* cur_re_p, size_t cur_re_n, bool has_cur_re,
                                          bool* out_erase, RadRustBytesCb set_re_cb,
                                          void* set_re_ctx);
void    rad_rust_oai_template_refusal(const uint8_t* re_kwarg_p, size_t re_kwarg_n,
                                      bool has_re_kwarg, const RadRustOaiLimits* lim_raw,
                                      int32_t rs, const uint8_t* why_p, size_t why_n,
                                      RadRustOaiErrorCb err_cb, void* err_ctx);
int32_t rad_rust_oai_precheck_request(const uint8_t* body_p, size_t body_n, int32_t ep, bool native,
                                      bool control_vector_names, RadRustOaiErrorCb err_cb,
                                      void* err_ctx, RadRustBytesCb dbg_cb, void* dbg_ctx);
int32_t rad_rust_oai_parse_chat_pre(const uint8_t* body_p, size_t body_n,
                                    const RadRustOaiLimits* lim_raw, bool has_chat, bool allow_img,
                                    bool allow_vid, bool allow_aud, RadRustOaiChatPreOut* out_meta,
                                    RadRustOaiStrCb str_cb, void* str_ctx, RadRustOaiKvCb kw_cb,
                                    void* kw_ctx, RadRustOaiMediaCb media_cb, void* media_ctx,
                                    void (*wl_cb)(void*, const int32_t*, size_t), void* wl_ctx,
                                    RadRustOaiErrorCb err_cb, void* err_ctx);
int32_t rad_rust_oai_clamp_max_tokens(size_t n_prompt, const RadRustOaiLimits* lim_raw,
                                      const uint8_t* field_p, size_t field_n,
                                      int32_t* io_max_tokens, RadRustOaiErrorCb err_cb,
                                      void* err_ctx, RadRustBytesCb dbg_cb, void* dbg_ctx);
int32_t rad_rust_oai_parse_completion_pre(const uint8_t* body_p, size_t body_n,
                                          const RadRustOaiLimits* lim_raw, bool native,
                                          RadRustOaiCompletionPreOut* out_meta,
                                          RadRustOaiStrCb str_cb, void* str_ctx,
                                          RadRustOaiPromptItemCb prompt_cb, void* prompt_ctx,
                                          void (*wl_cb)(void*, const int32_t*, size_t),
                                          void* wl_ctx, RadRustOaiErrorCb err_cb, void* err_ctx);
int32_t rad_rust_oai_parse_embeddings_pre(
    const uint8_t* body_p, size_t body_n, const RadRustOaiLimits* lim_raw,
    const uint8_t* default_prompt_p, size_t default_prompt_n, bool has_embed, bool has_msg_tpl,
    bool nemotron35, bool allow_img, bool allow_vid, bool allow_aud,
    RadRustOaiPromptLookupCb lookup_cb, void* lookup_ctx, RadRustOaiEmbedPreOut* out_meta,
    RadRustOaiStrCb str_cb, void* str_ctx, RadRustOaiPromptItemCb item_cb, void* item_ctx,
    RadRustOaiErrorCb err_cb, void* err_ctx);
int32_t rad_rust_oai_parse_rerank_pre(const uint8_t* body_p, size_t body_n,
                                      const RadRustOaiLimits* lim_raw, bool qwen3,
                                      RadRustOaiRerankPreOut* out_meta, RadRustOaiStrCb str_cb,
                                      void* str_ctx, RadRustOaiStrCb doc_cb, void* doc_ctx,
                                      RadRustOaiErrorCb err_cb, void* err_ctx);
int32_t rad_rust_oai_parse_classify_pre(const uint8_t* body_p, size_t body_n,
                                        const RadRustOaiLimits* lim_raw, int64_t n_vocab,
                                        RadRustOaiClassifyPreOut* out_meta, RadRustOaiStrCb str_cb,
                                        void* str_ctx, RadRustOaiPromptItemCb item_cb,
                                        void* item_ctx, RadRustOaiErrorCb err_cb, void* err_ctx);
void    rad_rust_oai_classify_probs(const uint8_t* problem_type_p, size_t problem_type_n,
                                    bool use_activation, float* ptr, size_t len);
bool    rad_rust_oai_calls_complete(bool open_call, const RadRustStrSlice* names,
                                    const RadRustStrSlice* args, size_t count);
int32_t rad_rust_oai_adjusted_finish(int32_t finish, bool open_call, const RadRustStrSlice* names,
                                     const RadRustStrSlice* args, size_t count);
void    rad_rust_oai_timings_json(const RadRustOaiTimings* t, RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_logprobs_content(const RadRustOaiLogprobEntry* e, size_t n, RadRustBytesCb cb,
                                      void* ctx);
void    rad_rust_oai_logprobs_legacy(const RadRustOaiLogprobEntry* e, size_t n, size_t offset,
                                     RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_chat_completion_body(RadRustStrSlice id, int64_t created,
                                          RadRustStrSlice model, RadRustStrSlice fp,
                                          bool legacy_functions, bool want_logprobs,
                                          bool return_tokens, const RadRustOaiChoice* choices,
                                          size_t choices_n, const RadRustOaiUsage* usage,
                                          const RadRustOaiTimings* timings, RadRustBytesCb cb,
                                          void* ctx);
void    rad_rust_oai_text_completion_body(RadRustStrSlice id, int64_t created,
                                          RadRustStrSlice model, RadRustStrSlice fp,
                                          bool want_logprobs, bool return_tokens,
                                          const RadRustOaiChoice* choices, size_t choices_n,
                                          const RadRustOaiUsage* usage,
                                          const RadRustOaiTimings* timings, RadRustBytesCb cb,
                                          void* ctx);
void    rad_rust_oai_embeddings_body(RadRustStrSlice model, bool base64_embeddings,
                                     const float* const* vec_ptrs, const size_t* vec_lens,
                                     size_t n_vecs, int64_t prompt_tokens, RadRustBytesCb cb,
                                     void* ctx);
void    rad_rust_oai_classify_body(RadRustStrSlice id, int64_t created, RadRustStrSlice model,
                                   const RadRustStrSlice* labels, size_t n_labels,
                                   const float* const* prob_ptrs, const size_t* prob_lens,
                                   size_t n_probs, int64_t prompt_tokens, RadRustBytesCb cb,
                                   void* ctx);
void    rad_rust_oai_rerank_body(RadRustStrSlice id, RadRustStrSlice model, int64_t top_n,
                                 bool return_documents, const RadRustStrSlice* docs_json,
                                 size_t n_docs, const float* scores, size_t n_scores,
                                 int64_t prompt_tokens, RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_models_body(const RadRustOaiModelCard* cards, size_t n_cards,
                                 bool single_object, RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_usage_chunk(RadRustStrSlice id, int64_t created, RadRustStrSlice model,
                                 RadRustStrSlice fp, RadRustStrSlice object,
                                 const RadRustOaiUsage* usage, const RadRustOaiTimings* timings,
                                 RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_sse_event(const uint8_t* json_p, size_t json_n, RadRustBytesCb cb, void* ctx);
RadRustChatDeltaState* rad_rust_oai_chat_delta_new(RadRustStrSlice id, RadRustStrSlice model,
                                                   RadRustStrSlice fp, int64_t created,
                                                   int32_t index, bool legacy);
void    rad_rust_oai_chat_delta_free(RadRustChatDeltaState* st);
void    rad_rust_oai_chat_delta_started(RadRustChatDeltaState* st, RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_chat_delta_set_timings(RadRustChatDeltaState* st,
                                            const RadRustOaiTimings* t);
void    rad_rust_oai_chat_delta_add_logprobs(RadRustChatDeltaState* st, const uint8_t* p, size_t n);
void    rad_rust_oai_chat_delta_add_token_ids(RadRustChatDeltaState* st, const int32_t* ids,
                                              size_t n);
void    rad_rust_oai_chat_delta_emit_one(RadRustChatDeltaState* st, uint8_t kind, uint32_t call_idx,
                                         RadRustStrSlice text, RadRustStrSlice call_id,
                                         RadRustStrSlice call_name, size_t n_calls_before_if_begin,
                                         RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_chat_delta_final(RadRustChatDeltaState* st, RadRustStrSlice finish_reason,
                                      const RadRustOaiTimings* t, RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_chat_delta_started_stateless(RadRustStrSlice id, RadRustStrSlice model,
                                                  RadRustStrSlice fp, int64_t created,
                                                  int32_t index, bool* io_role_sent,
                                                  RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_chat_delta_emit_stateless(RadRustStrSlice id, RadRustStrSlice model,
                                               RadRustStrSlice fp, int64_t created, int32_t index,
                                               bool legacy, bool* io_role_sent,
                                               RadRustStrSlice timings_json_s,
                                               RadRustStrSlice lp_s, RadRustStrSlice ids_s,
                                               bool* out_clear_lp_ids, uint8_t kind,
                                               uint32_t call_idx, RadRustStrSlice text,
                                               RadRustStrSlice call_id, RadRustStrSlice call_name,
                                               size_t n_calls_before_if_begin, RadRustBytesCb cb,
                                               void* ctx);
void    rad_rust_oai_chat_delta_final_stateless(RadRustStrSlice id, RadRustStrSlice model,
                                                RadRustStrSlice fp, int64_t created, int32_t index,
                                                bool* io_role_sent, RadRustStrSlice lp_s,
                                                RadRustStrSlice ids_s,
                                                RadRustStrSlice finish_reason,
                                                const RadRustOaiTimings* t, RadRustBytesCb cb,
                                                void* ctx);
void    rad_rust_oai_chat_delta_head(RadRustStrSlice id, RadRustStrSlice model,
                                     RadRustStrSlice fp, int64_t created, int32_t index,
                                     RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_chat_delta_started_with_head(RadRustStrSlice head, bool* io_role_sent,
                                                   RadRustBytesCb cb, void* ctx);
void    rad_rust_oai_chat_delta_emit_with_head(RadRustStrSlice head, bool legacy,
                                                bool* io_role_sent, RadRustStrSlice timings_json_s,
                                                RadRustStrSlice lp_s, RadRustStrSlice ids_s,
                                                bool* out_clear_lp_ids, uint8_t kind,
                                                uint32_t call_idx, RadRustStrSlice text,
                                                RadRustStrSlice call_id, RadRustStrSlice call_name,
                                                size_t n_calls_before_if_begin, RadRustBytesCb cb,
                                                void* ctx);
void    rad_rust_oai_chat_delta_final_with_head(RadRustStrSlice head, bool* io_role_sent,
                                                 RadRustStrSlice lp_s, RadRustStrSlice ids_s,
                                                 RadRustStrSlice finish_reason,
                                                 const RadRustOaiTimings* t, RadRustBytesCb cb,
                                                 void* ctx);
int32_t rad_rust_oai_lora_acquire_status(int32_t status);

#ifdef __cplusplus
}
#endif
