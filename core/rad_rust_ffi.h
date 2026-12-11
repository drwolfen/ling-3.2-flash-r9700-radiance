#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Workspace ABI */
uint32_t rad_rust_abi_version(void);

/* rad-simd */
int32_t rad_rust_simd_detect_level(void);
int32_t rad_rust_simd_level(void);
int32_t rad_rust_simd_force_level(int32_t lvl);

/* rad-core: rowpool & stallwatch */
void    rad_rust_row_pool_run(int64_t rows, int32_t width, int64_t min_rows,
                              void (*cb)(void*, int64_t), void* ctx);
int32_t rad_rust_row_pool_workers(void);

size_t rad_rust_stall_decode_syscall(const char* line, char* out, size_t cap);
size_t rad_rust_stall_describe_thread(int32_t tid, int32_t stack, char* out, size_t cap);

/* rad-io: directio, table_copy, table_share, machine_key */
typedef struct RadRustDirectFile RadRustDirectFile;
uint64_t           rad_rust_dio_progress(void);
RadRustDirectFile* rad_rust_dio_open(const char* path, int32_t flags, int32_t* out_err);
RadRustDirectFile* rad_rust_dio_open_named(const char* path, int32_t flags, int32_t* out_err);
void               rad_rust_dio_close(RadRustDirectFile* f);
int64_t            rad_rust_dio_size(const RadRustDirectFile* f);
int32_t            rad_rust_dio_direct(const RadRustDirectFile* f);
int32_t            rad_rust_dio_fd(const RadRustDirectFile* f);
int32_t            rad_rust_dio_read_at(RadRustDirectFile* f, void* dst, int64_t off, int64_t bytes);
int32_t            rad_rust_dio_read_covering(RadRustDirectFile* f, void* dst, int64_t off,
                                              int64_t bytes, int64_t need);
int32_t            rad_rust_dio_write_at(RadRustDirectFile* f, const void* src, int64_t off,
                                         int64_t bytes);

typedef struct RadRustTableCopy {
    void*  base;
    size_t bytes;
} RadRustTableCopy;

int32_t rad_rust_table_copy_check(const uint8_t* src, int64_t n, const uint8_t* buf,
                                  char* why, size_t why_cap);
int32_t rad_rust_table_copy_fill(const char* file_path, int32_t mmap_fd_fallback,
                                 const uint8_t* src, int64_t n, int64_t foff,
                                 uint8_t* dst, char* why, size_t why_cap);
int32_t rad_rust_table_copy_make(const char* file_path, int32_t mmap_fd_fallback,
                                 const uint8_t* src, int64_t n, int64_t foff,
                                 RadRustTableCopy* out, char* why, size_t why_cap);
void    rad_rust_table_copy_free(RadRustTableCopy* c);
int32_t rad_rust_table_file_open(const char* file_path, int32_t mmap_fd_fallback,
                                 const uint8_t* src, int64_t n, int64_t foff,
                                 const char* out_path, RadRustTableCopy* out,
                                 bool* filled, char* why, size_t why_cap);

typedef struct RadRustTableShare RadRustTableShare;
int64_t rad_rust_table_share_file_bytes(int64_t n);
int32_t rad_rust_table_share_id(const char* container_path, int64_t foff, int64_t n,
                                char* out, size_t cap);
int32_t rad_rust_table_share_open(const char* dir, const char* id, int64_t n,
                                  RadRustTableShare** out, char* why, size_t why_cap);
int32_t rad_rust_table_share_mark_ready(RadRustTableShare* s, int64_t n, const char* id,
                                        char* why, size_t why_cap);
void    rad_rust_table_share_close(RadRustTableShare* s);
bool    rad_rust_table_share_is_ready(const char* dir, const char* id, int64_t n);
int32_t rad_rust_table_share_fd(const RadRustTableShare* s);
bool    rad_rust_table_share_ready(const RadRustTableShare* s);
bool    rad_rust_table_share_filler(const RadRustTableShare* s);

int32_t rad_rust_machine_key_of(int32_t n, const char* arch, const char* name,
                                char* out, size_t cap);

/* rad-format: recipe, encoding */
bool rad_rust_recipe_glob(const char* pattern, const char* name);
void rad_rust_fwht_inplace_f32(float* v, int64_t n);

/* rad-text: bpe, norm, grapheme, gguf */
typedef struct RadRustTokTable RadRustTokTable;
typedef struct RadRustMergeTable RadRustMergeTable;
typedef struct RadRustBpeScratch RadRustBpeScratch;
typedef struct RadRustBpeSym {
    uint32_t start;
    uint32_t len;
    int32_t  id;
} RadRustBpeSym;

RadRustTokTable* rad_rust_tok_table_new(void);
void             rad_rust_tok_table_free(RadRustTokTable* t);
void             rad_rust_tok_table_reserve(RadRustTokTable* t, size_t n);
bool             rad_rust_tok_table_insert(RadRustTokTable* t, const uint8_t* key, size_t len,
                                           int32_t id);
int32_t          rad_rust_tok_table_find(const RadRustTokTable* t, const uint8_t* key, size_t len);

RadRustMergeTable* rad_rust_merge_table_new(void);
void               rad_rust_merge_table_free(RadRustMergeTable* m);
void               rad_rust_merge_table_reserve(RadRustMergeTable* m, size_t n);
bool               rad_rust_merge_table_insert(RadRustMergeTable* m, int32_t l, int32_t r,
                                             uint32_t rank, int32_t merged);
uint32_t           rad_rust_merge_table_find(const RadRustMergeTable* m, int32_t l, int32_t r,
                                           int32_t* merged);

RadRustBpeScratch* rad_rust_bpe_scratch_new(void);
void               rad_rust_bpe_scratch_free(RadRustBpeScratch* s);
size_t             rad_rust_bpe_merge(RadRustBpeSym* syms, size_t n,
                                      const RadRustMergeTable* merges,
                                      RadRustBpeScratch* scratch, bool force_heap);

typedef struct RadRustNormTablesRef {
    const uint32_t* decomp_pool;
    size_t          decomp_pool_n;
    const void*     decomp_rows;
    size_t          decomp_rows_n;
    const void*     compose;
    size_t          compose_n;
    const void*     ccc;
    size_t          ccc_n;
} RadRustNormTablesRef;

typedef struct RadRustNfcQuick RadRustNfcQuick;
uint32_t rad_rust_unorm_ccc(const void* ccc, size_t ccc_n, uint32_t cpt);
size_t   rad_rust_unorm_decompose(const RadRustNormTablesRef* tables, const uint32_t* cpts,
                                  size_t n, bool compat, uint32_t* out_cpts, size_t out_cap);
size_t   rad_rust_unorm_compose(const RadRustNormTablesRef* tables, uint32_t* cpts, size_t n);
int32_t  rad_rust_unorm_utf8(const RadRustNormTablesRef* tables, const uint8_t* input, size_t len,
                             bool compat, bool compose,
                             void (*cb)(const uint8_t*, size_t, void*), void* ctx);
RadRustNfcQuick* rad_rust_nfc_quick_new(const RadRustNormTablesRef* tables);
void             rad_rust_nfc_quick_free(RadRustNfcQuick* q);
int32_t          rad_rust_nfc_quick_apply(const RadRustNfcQuick* q, const uint8_t* input,
                                          size_t len, void (*cb)(const uint8_t*, size_t, void*),
                                          void* ctx);

typedef struct RadRustPrecompiledMap RadRustPrecompiledMap;
RadRustPrecompiledMap* rad_rust_precompiled_new(void);
void                   rad_rust_precompiled_free(RadRustPrecompiledMap* pm);
int32_t                rad_rust_precompiled_load(RadRustPrecompiledMap* pm, const uint8_t* b64,
                                                 size_t len);
bool                   rad_rust_precompiled_ready(const RadRustPrecompiledMap* pm);
size_t                 rad_rust_precompiled_normalize(const RadRustPrecompiledMap* pm,
                                                      const uint8_t* text, size_t len,
                                                      uint8_t* out, size_t out_cap);

uint32_t rad_rust_gguf_to_rad_dtype(uint32_t ggml_type);

/* rad-sched: ngram, suffix, step_cost, derive */
typedef struct RadRustNgramIndex RadRustNgramIndex;
RadRustNgramIndex* rad_rust_ngram_new(void);
void               rad_rust_ngram_free(RadRustNgramIndex* ix);
void               rad_rust_ngram_reset(RadRustNgramIndex* ix, uint64_t owner);
uint64_t           rad_rust_ngram_owner(const RadRustNgramIndex* ix);
int64_t            rad_rust_ngram_indexed(const RadRustNgramIndex* ix);
int64_t            rad_rust_ngram_entries(const RadRustNgramIndex* ix);
size_t             rad_rust_ngram_bytes(const RadRustNgramIndex* ix);
int64_t            rad_rust_ngram_find_suffix(const RadRustNgramIndex* ix,
                                              const int32_t* a, int64_t na,
                                              const int32_t* b, int64_t nb, int32_t n);
int32_t            rad_rust_ngram_propose(RadRustNgramIndex* ix,
                                          const int32_t* a, int64_t na,
                                          const int32_t* b, int64_t nb,
                                          int32_t nmin, int32_t nmax, int32_t depth,
                                          int32_t* out, int32_t* match_out, int32_t match_cap);

typedef struct RadRustSuffixIndex RadRustSuffixIndex;
typedef struct RadRustSuffixOut {
    int32_t n;
    int32_t match_len;
    float   score;
    float   expect;
} RadRustSuffixOut;

RadRustSuffixIndex* rad_rust_suffix_new(void);
void                rad_rust_suffix_free(RadRustSuffixIndex* s);
void                rad_rust_suffix_reset(RadRustSuffixIndex* s, uint64_t owner);
uint64_t            rad_rust_suffix_owner(const RadRustSuffixIndex* s);
int64_t             rad_rust_suffix_indexed(const RadRustSuffixIndex* s);
size_t              rad_rust_suffix_bytes(const RadRustSuffixIndex* s);
RadRustSuffixOut    rad_rust_suffix_propose(RadRustSuffixIndex* s,
                                            const int32_t* a, int64_t na,
                                            const int32_t* b, int64_t nb,
                                            uint64_t owner, int32_t min_match,
                                            int32_t max_rows, float min_score, int32_t* out);
bool                rad_rust_suffix_gate_should_preempt(RadRustSuffixIndex* s, int32_t prop_len,
                                                        int32_t match_len, float expect,
                                                        int32_t min_match, float min_expect,
                                                        bool head_active, float head_exp_acc,
                                                        float head_cost_ms, float sfx_cost_ms,
                                                        float min_gain);
void                rad_rust_suffix_gate_observe(RadRustSuffixIndex* s, int32_t drafted,
                                                 int32_t accepted);
void                rad_rust_suffix_gate_observe_head(RadRustSuffixIndex* s);
int32_t             rad_rust_suffix_gate_burst_max(const RadRustSuffixIndex* s);
bool                rad_rust_suffix_gate_cooling(const RadRustSuffixIndex* s);

int32_t rad_rust_derive_seq_start_index(const int32_t* cu_seqlens, int64_t n_seq,
                                        int32_t* out, int64_t cap, int64_t* n_out);
int32_t rad_rust_derive_conv_state_index(int64_t n_seq, const int32_t* conv_slot,
                                         const int32_t* conv_cursor, int32_t conv_window,
                                         int32_t* out, int64_t cap, int64_t* n_out);
int32_t rad_rust_derive_chunk_walk_bounds(const int32_t* cu_seqlens, const int32_t* positions,
                                          int64_t n_seq, int64_t n_tok, int64_t state_chunk,
                                          int32_t* out, int64_t cap, int64_t* n_out);
int32_t rad_rust_derive_chunk_walk_seq(const int32_t* cu_seqlens, const int32_t* positions,
                                       int64_t n_seq, int64_t n_tok, int64_t state_chunk,
                                       int32_t* out, int64_t cap, int64_t* n_out);

/* rad-sample: accept, word_scan, gbnf_trie */
int32_t rad_rust_accept_greedy(const int32_t* draft, int32_t n_draft, const int32_t* target,
                               int32_t* out, int32_t* n_accepted);
int32_t rad_rust_accept_tree(const int32_t* draft, const int32_t* parent, int32_t n_draft,
                             const int32_t* target, int32_t* out, int32_t* path,
                             int32_t* n_accepted);

typedef struct RadRustWordScanner RadRustWordScanner;
typedef struct RadRustWordScannerState {
    uint32_t s;
    uint64_t off;
} RadRustWordScannerState;

RadRustWordScanner* rad_rust_word_scanner_new(void);
void                rad_rust_word_scanner_free(RadRustWordScanner* ws);
int32_t             rad_rust_word_scanner_build(RadRustWordScanner* ws, const uint8_t* const* words,
                                                const size_t* lens, size_t n_words,
                                                uint8_t* err_buf, size_t err_cap);
uint64_t            rad_rust_word_scanner_feed(const RadRustWordScanner* ws,
                                               RadRustWordScannerState* st,
                                               const uint8_t* data, size_t len);
uint32_t            rad_rust_word_scanner_max_len(const RadRustWordScanner* ws);
bool                rad_rust_word_scanner_empty(const RadRustWordScanner* ws);

typedef struct RadRustTokenTrie RadRustTokenTrie;
typedef struct RadRustGbnfVocabIndex RadRustGbnfVocabIndex;
typedef struct RadRustTrieView {
    const void*    node;
    size_t         node_len;
    const int32_t* tid;
    size_t         tid_len;
    const void*    ttail;
    const uint32_t* lo;
    const uint32_t* hi;
    const int32_t* lex;
    size_t         lex_len;
    const uint32_t* pos;
    size_t         pos_len;
    uint32_t       depth;
} RadRustTrieView;

typedef struct RadRustResumeView {
    const uint32_t* cps;
    size_t          cps_len;
    RadRustTrieView trie;
    const void*     shorts;
    size_t          shorts_len;
} RadRustResumeView;

typedef struct RadRustGbnfVocabView {
    int32_t           n_tokens;
    const int32_t*    eog;
    size_t            eog_len;
    const uint32_t*   cps;
    size_t            cps_len;
    const uint32_t*   off;
    const void*       tail;
    const int32_t*    blank;
    size_t            blank_len;
    RadRustTrieView   trie;
    RadRustResumeView resume[3];
} RadRustGbnfVocabView;

RadRustGbnfVocabIndex* rad_rust_gbnf_vocab_new(void);
void                   rad_rust_gbnf_vocab_free(RadRustGbnfVocabIndex* vx);
int32_t                rad_rust_gbnf_vocab_build(RadRustGbnfVocabIndex* vx, int32_t n_tokens,
                                                 const uint8_t* const* pieces,
                                                 const size_t* piece_lens, const uint8_t* is_eog);
int32_t                rad_rust_gbnf_vocab_view(const RadRustGbnfVocabIndex* vx,
                                                RadRustGbnfVocabView* out);

RadRustTokenTrie* rad_rust_trie_new(void);
void              rad_rust_trie_free(RadRustTokenTrie* t);
int32_t           rad_rust_trie_build(RadRustTokenTrie* t, const uint32_t* cps, size_t n_cps,
                                      void* ents, size_t n_ents, int32_t unique_over);
int32_t           rad_rust_trie_view(const RadRustTokenTrie* t, RadRustTrieView* out);

/* ---- rad-mem ------------------------------------------------------------------------------ */
typedef struct RadRustVramFacts {
    int64_t capacity;
    int64_t free;
    int64_t arena;
    int64_t staging;
    int32_t n_queues;
    int64_t queue_bytes;
    int64_t queue_scratch;
    int64_t prefetch;
    int64_t kv_ceiling;
    int64_t kv_fixed;
    int64_t statics;
    int64_t experts;
    int64_t expert_layer_max;
    int64_t expert_floor;
    int64_t kv_one;
    bool    lends;
    int64_t held_out;
    int64_t host_reserve;
    bool    unified;
    int64_t host_pinned;
} RadRustVramFacts;

typedef struct RadRustRankSplit {
    int64_t weights_mib;
    int64_t kv_mib;
    int64_t unusable_mib;
    bool    resplit;
} RadRustRankSplit;

typedef struct RadRustRankStage {
    int64_t stage;
    int64_t weights_mib;
    int64_t pool_mib;
    int64_t off_card;
    bool    no_room;
} RadRustRankStage;

RadRustRankSplit rad_rust_vram_budget_rank_split(int64_t common_weights_mib, int64_t common_kv_mib,
                                                 int64_t need_kv_mib, int64_t weights_cap_bytes);
RadRustRankStage rad_rust_vram_budget_rank_stage(int64_t weights_mib, int64_t statics,
                                                 int64_t experts, int64_t layer_max,
                                                 int64_t pool_room_mib);
int64_t          rad_rust_vram_budget_stage_buffer(int64_t off, int64_t experts, int64_t layer_max);
void             rad_rust_vram_budget_need(const RadRustVramFacts* per_rank, size_t n_ranks,
                                           int64_t* need_out, int64_t* want_out);

typedef struct RadRustHostArenaBitmap RadRustHostArenaBitmap;
RadRustHostArenaBitmap* rad_rust_host_arena_bitmap_new(int64_t cap_slots);
void                    rad_rust_host_arena_bitmap_free(RadRustHostArenaBitmap* bm);
int32_t                 rad_rust_host_arena_bitmap_alloc_run(RadRustHostArenaBitmap* bm,
                                                             int32_t want, int32_t* got_out);
void                    rad_rust_host_arena_bitmap_free_slot(RadRustHostArenaBitmap* bm,
                                                             int32_t slot);
int32_t                 rad_rust_host_arena_bitmap_is_used(const RadRustHostArenaBitmap* bm,
                                                           int64_t slot);
int64_t                 rad_rust_host_arena_bitmap_used(const RadRustHostArenaBitmap* bm);
int64_t                 rad_rust_host_arena_bitmap_cap_slots(const RadRustHostArenaBitmap* bm);
bool                    rad_rust_host_arena_bitmap_full(const RadRustHostArenaBitmap* bm);

typedef struct RadRustParcelSliceSpan {
    int32_t pre_rank;
    int64_t pre_off;
    int64_t dec_off;
    int64_t len;
} RadRustParcelSliceSpan;

bool rad_rust_parcel_intersect_intervals(const int64_t* pre_off, const int64_t* pre_len,
                                         int32_t n_pre, int64_t d_lo, int64_t d_len,
                                         RadRustParcelSliceSpan* out_spans, int32_t max_out,
                                         int32_t* out_count);

typedef struct RadRustBlockHash {
    uint64_t hi;
    uint64_t lo;
} RadRustBlockHash;

typedef struct RadRustMMContentKey {
    int32_t  tok_begin;
    int32_t  tok_end;
    uint64_t hash;
} RadRustMMContentKey;

void   rad_rust_chain_block_hash(const RadRustBlockHash* parent, const int32_t* toks, int32_t n,
                                 const RadRustMMContentKey* mm, int32_t n_mm, int64_t block_begin,
                                 RadRustBlockHash* out);
size_t rad_rust_ckpt_policy_select(int32_t kind, int64_t interval_or_floor,
                                   const int64_t* positions, size_t n_pos, int64_t* keep_out,
                                   size_t max_keep);
int64_t rad_rust_ckpt_policy_held(int32_t kind, int64_t interval_or_floor, int64_t ctx,
                                  int64_t interval);
uint64_t rad_rust_pcache_sum64(uint64_t h, const uint8_t* p, size_t n);

/* ---- rad-place ---------------------------------------------------------------------------- */
int32_t rad_rust_xs_trunk_kind(int64_t n_seq, int64_t n_seq_decode);
void*   rad_rust_xs_map_new(void);
void    rad_rust_xs_map_free(void* m);
int32_t rad_rust_xs_map_build(void* out, const int32_t* ids_flat, const size_t* rank_layer_lens,
                              size_t n_rank, size_t n_layer, const int32_t* n_model,
                              size_t n_model_len, int32_t n_trunk);
int32_t rad_rust_xs_map_n_layer(const void* m);
int32_t rad_rust_xs_map_n_expert(const void* m, int32_t layer);
int32_t rad_rust_xs_map_gid(const void* m, int32_t rank, int32_t layer, int32_t local);
int32_t rad_rust_xs_write_atomic(const char* path, const char* text, size_t len);

/* ---- rad-server --------------------------------------------------------------------------- */
bool   rad_rust_json_complete(const uint8_t* ptr, size_t len);
size_t rad_rust_utf8_trunc(const uint8_t* ptr, size_t len);
size_t rad_rust_json_stable_prefix(const uint8_t* ptr, size_t len);

typedef struct RadRustHistogram RadRustHistogram;
RadRustHistogram* rad_rust_hist_new(const double* bounds, size_t n_bounds);
void              rad_rust_hist_free(RadRustHistogram* h);
void              rad_rust_hist_observe(const RadRustHistogram* h, double v);
uint64_t          rad_rust_hist_bucket(const RadRustHistogram* h, size_t idx);
uint64_t          rad_rust_hist_count(const RadRustHistogram* h);
double            rad_rust_hist_sum(const RadRustHistogram* h);

/* ---- rad-mm ------------------------------------------------------------------------------- */
typedef struct RadRustResampler RadRustResampler;
RadRustResampler* rad_rust_resampler_new(int32_t from, int32_t to);
void              rad_rust_resampler_free(RadRustResampler* r);
void              rad_rust_resampler_reset(RadRustResampler* r);
size_t            rad_rust_resampler_push(RadRustResampler* r, const float* input, size_t n,
                                          float* out, size_t out_cap);
size_t            rad_rust_resampler_flush(RadRustResampler* r, float* out, size_t out_cap);
void              rad_rust_resize_rgba(const uint8_t* src, int32_t iw, int32_t ih, int32_t w,
                                       int32_t h, bool bilinear, uint8_t* out);

/* ---- rad-kld ------------------------------------------------------------------------------ */
typedef struct RadRustKldRowSums {
    double  s;
    double  t;
    double  rest;
    int64_t eq;
} RadRustKldRowSums;

typedef struct RadRustKldSummary {
    int64_t n;
    double  mean;
    double  median;
    double  p90;
    double  p95;
    double  p99;
    double  p999;
    double  p9999;
    double  max;
    double  top1;
    double  ppl_q;
    double  ppl_p;
} RadRustKldSummary;

RadRustKldRowSums rad_rust_kld_row_sums(const float* logits, int64_t n, float max_v, float thr,
                                        const uint8_t* mark);
RadRustKldSummary rad_rust_kld_summarise(const float* kl, int64_t n, int64_t top1, double nll_q,
                                         double nll_p);
uint64_t          rad_rust_kld_fnv1a(const void* p, size_t n, uint64_t seed);

/* ---- rad-diag ----------------------------------------------------------------------------- */
double rad_rust_diag_link_gts(const char* speed);
size_t rad_rust_diag_dpm_range(const char* path, char* out, size_t cap);

#ifdef __cplusplus
}
#endif
