#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rad_abi.h"
#include "rad_encoding.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*RadRustToolBytesCb)(void* ctx, const uint8_t* ptr, size_t len);

/* ---- opshapes ------------------------------------------------------------------------------ */
typedef struct RadRustOpdShape {
    uint32_t dtype;
    uint32_t rank;
    int64_t  shape[RAD_MAX_RANK];
    bool     is_index;
    int64_t  idx_max;
    int64_t  idx_const;
    bool     idx_unique;
    bool     idx_cu;
    bool     idx_prefix;
    bool     idx_history;
    int32_t  fill;
    int64_t  fill_chunk;
    bool     absent;
} RadRustOpdShape;

typedef void (*RadRustOpdShapeCb)(void* ctx, const RadRustOpdShape* shape);

int32_t  rad_rust_opd_desc_convert(const RadOpdDesc* d, RadRustOpdShape* out);
int32_t  rad_rust_operand_shapes(const uint8_t* op, size_t op_len, const RadParam* params,
                                 int32_t n_params, int32_t n_opd, int64_t m,
                                 RadRustOpdShapeCb on_shape, void* ctx);
void     rad_rust_widen(const void* src, uint32_t dtype, int64_t n, float* out);
void     rad_rust_narrow(const float* src, uint32_t dtype, int64_t n, void* dst);
uint64_t rad_rust_case_seed(uint64_t base, const uint8_t* op, size_t op_len, int32_t band,
                            int32_t domain, int32_t operand);
void     rad_rust_fill_normal_block(float* p, int64_t n, uint64_t seed, int64_t block, float sigma);
void     rad_rust_fill_normal(float* p, int64_t n, uint64_t seed, float sigma);
void     rad_rust_for_blocks(int64_t nb, void (*cb)(void*, int64_t), void* ctx);

/* ---- kfixture ------------------------------------------------------------------------------ */
typedef struct RadRustKfParamView {
    const uint8_t* key;
    size_t         key_len;
    int32_t        kind;
    int64_t        i;
    double         d;
    const uint8_t* s;
    size_t         s_len;
} RadRustKfParamView;

typedef struct RadRustKfOperandView {
    int32_t        role;
    uint32_t       dtype;
    const int64_t* shape;
    size_t         rank;
    bool           absent;
    int32_t        fill;
    bool           is_index;
    bool           idx_unique;
    bool           idx_cu;
    bool           idx_prefix;
    bool           idx_history;
    int64_t        idx_max;
    int64_t        idx_const;
    int64_t        fill_chunk;
    bool           undrawn;
    bool           has_enc;
    RadEncoding    enc;
    const int32_t* sel;
    const int64_t* sel_rows;
    const int64_t* sel_cols;
    size_t         n_sel;
    bool           have_ref;
    int64_t        ref_n;
    double         ref_sumsq;
    int64_t        ref_nonfinite;
    const float*   sample;
    size_t         n_sample;
    const double*  sketch;
    size_t         n_sketch;
} RadRustKfOperandView;

typedef struct RadRustKfCaseView {
    const uint8_t*              op;
    size_t                      op_len;
    const RadRustKfParamView*   params;
    size_t                      n_params;
    const RadRustKfOperandView* opd;
    size_t                      n_opd;
    uint64_t                    seed;
    int64_t                     m;
    const uint8_t*              band;
    size_t                      band_len;
} RadRustKfCaseView;

typedef struct RadRustKfFileView {
    uint32_t                 version;
    const uint8_t*           source;
    size_t                   source_len;
    const uint8_t*           oracle;
    size_t                   oracle_len;
    const uint8_t*           recorded;
    size_t                   recorded_len;
    const RadRustKfCaseView* cases;
    size_t                   n_cases;
} RadRustKfFileView;

typedef void (*RadRustKfLoadMetaCb)(void* ctx, uint32_t version,
                                    const uint8_t* source, size_t source_len,
                                    const uint8_t* oracle, size_t oracle_len,
                                    const uint8_t* recorded, size_t recorded_len,
                                    size_t n_cases);
typedef void* (*RadRustKfLoadCaseCb)(void* ctx, const uint8_t* op, size_t op_len,
                                     uint64_t seed, int64_t m,
                                     const uint8_t* band, size_t band_len,
                                     size_t n_params, size_t n_opd);
typedef void (*RadRustKfLoadParamCb)(void* case_ctx, const uint8_t* key, size_t key_len,
                                     int32_t kind, int64_t i, double d,
                                     const uint8_t* s, size_t s_len);
typedef void (*RadRustKfLoadOpdCb)(void* case_ctx, const RadRustKfOperandView* opd);
typedef int32_t (*RadRustKfPlanesLogicalFn)(void* ctx, const RadEncoding* enc,
                                            const int32_t* sel, int32_t n_sel,
                                            const int64_t* rows, const int64_t* cols,
                                            const uint8_t* const* data, uint32_t dt, int64_t n,
                                            uint8_t* out, uint8_t* why, size_t why_cap);

uint64_t rad_rust_kf_operand_seed(uint64_t case_seed, int32_t k);
void     rad_rust_kf_sample_positions(uint64_t seed, int64_t n,
                                      void (*on_pos)(void*, const int64_t*, size_t), void* ctx);
void     rad_rust_kf_reduce(const float* v, int64_t n, uint64_t seed,
                            double* out_sumsq, int64_t* out_nonfinite,
                            void (*on_sample)(void*, const float*, size_t), void* ctx);
void     rad_rust_kf_sketch(const float* v, int64_t n, uint64_t seed,
                            void (*on_sketch)(void*, const double*, size_t), void* ctx);
int32_t  rad_rust_kf_save(const char* path, const RadRustKfFileView* file);
int32_t  rad_rust_kf_load(const char* path, RadRustKfLoadMetaCb on_meta,
                          RadRustKfLoadCaseCb on_case, RadRustKfLoadParamCb on_param,
                          RadRustKfLoadOpdCb on_opd, void* ctx);
uint64_t rad_rust_kf_weight_seed(const RadRustKfOperandView* opd, size_t k);
int64_t  rad_rust_kf_vocab_rows(const RadRustKfOperandView* opd, size_t n_opd);
void     rad_rust_kf_draw_planes(const RadRustKfOperandView* opd, uint64_t seed,
                                   void (*on_plane)(void*, size_t, const uint8_t*, size_t),
                                   void* ctx);
void     rad_rust_kf_draw_entry_planes(const RadRustKfOperandView* opd, size_t k, int64_t e,
                                         void (*on_plane)(void*, size_t, const uint8_t*, size_t),
                                         void* ctx);
int32_t  rad_rust_kf_draw_table(const RadRustKfOperandView* opd, size_t k,
                                RadRustKfPlanesLogicalFn logical_fn, void* logical_ctx,
                                RadRustToolBytesCb on_bytes, void* out_ctx,
                                uint8_t* why, size_t why_cap);
void     rad_rust_kf_draw(const RadRustKfOperandView* opd, size_t n_opd, size_t k, int64_t m,
                          int64_t vocab_rows, uint64_t seed,
                          RadRustKfPlanesLogicalFn logical_fn, void* logical_ctx,
                          RadRustToolBytesCb on_bytes, void* out_ctx);

/* ---- kbench_core --------------------------------------------------------------------------- */
typedef struct RadRustKbErr {
    double  max_abs;
    double  max_rel;
    double  rel_l2;
    int64_t n_nonfinite_mismatch;
    int64_t n;
} RadRustKbErr;

typedef struct RadRustTolRow {
    const char* op;
    const char* dtype;
    double      rel_l2;
} RadRustTolRow;

typedef struct RadRustTolPick {
    double               rel_l2;
    const RadRustTolRow* row;
    bool                 catch_all;
} RadRustTolPick;

typedef struct RadRustTieRule {
    const char* op;
    const char* output;
    const char* input;
    int32_t     lane_stride;
} RadRustTieRule;

typedef struct RadRustTieView {
    const void* input;
    uint32_t    in_dtype;
    int64_t     in_rows;
    int64_t     in_width;
    int64_t     out_width;
    int32_t     lane_stride;
    int64_t     id_base;
} RadRustTieView;

typedef struct RadRustDigestView {
    int64_t       n;
    double        sumsq;
    int64_t       nonfinite;
    const float*  sample;
    size_t        n_sample;
    const double* sketch;
    size_t        n_sketch;
} RadRustDigestView;

typedef struct RadRustOpdVerdict {
    double  rel;
    double  sample_rel;
    double  norm_rel;
    double  sketch_rel;
    double  max_abs;
    double  max_rel;
    int64_t nonfinite_gap;
    bool    index;
    int64_t index_mismatch;
    int64_t ties;
    bool    vacuous;
    bool    bad;
} RadRustOpdVerdict;

typedef struct RadRustOverrun {
    int64_t before;
    int64_t after;
} RadRustOverrun;

typedef struct RadRustKbStats {
    int32_t checked;
    int32_t passed;
    int32_t failed;
    int32_t skipped;
    int32_t capped;
    int32_t diverged;
    int32_t overrun;
    int32_t guarded;
    int32_t timed;
    int32_t fuse_failed;
    int32_t input_written;
    int32_t vacuous;
    int32_t stale;
    int32_t unserved;
    int32_t cached;
    double  worst;
} RadRustKbStats;

typedef struct RadRustTimeStats {
    int32_t n;
    double  median;
    double  min;
    double  max;
    double  p90;
    double  ci_lo;
    double  ci_hi;
    double  ci_pct;
} RadRustTimeStats;

typedef struct RadRustGpuMetrics {
    int32_t  format;
    int32_t  content;
    double   gfxclk_mhz;
    double   gfxclk_now_mhz;
    double   hotspot_c;
    double   power_w;
    double   gfx_busy_pct;
    uint64_t throttle;
} RadRustGpuMetrics;

typedef struct RadRustBwProbe {
    int64_t bytes;
    double  warm_gbs;
    double  cold_gbs;
} RadRustBwProbe;

RadRustKbErr          rad_rust_kb_compare(const float* got, const float* ref, int64_t n);
bool                  rad_rust_kb_takes_worst(double rel, bool bad, double worst_rel, bool worst_bad);
double                rad_rust_kb_worst_of(double a, double b);
RadRustTolPick        rad_rust_kb_tolerance_for(const uint8_t* op, size_t op_len,
                                                const RadParam* params, int32_t n_params,
                                                const char* operand);
bool                  rad_rust_kb_is_index_dtype(uint32_t dt);
const RadRustTieRule* rad_rust_kb_tie_rule(const uint8_t* op, size_t op_len, const char* output);
bool                  rad_rust_kb_index_matches(const RadRustTieView* tie, int64_t pos,
                                                int64_t got, int64_t want);
void                  rad_rust_kb_digest_of(const float* v, int64_t n, uint64_t seed,
                                            bool do_sketch, double* out_sumsq,
                                            int64_t* out_nonfinite,
                                            void (*on_sample)(void*, const float*, size_t),
                                            void (*on_sketch)(void*, const double*, size_t),
                                            void* ctx);
RadRustOpdVerdict     rad_rust_kb_judge_operand(const RadRustKfOperandView* rec,
                                                const RadRustDigestView* mine, uint64_t pos_seed,
                                                double tol, bool exact, const RadRustTieView* tie);
void                  rad_rust_kb_cap_key(const uint8_t* op, size_t op_len,
                                          const uint8_t* kernel, size_t kernel_len,
                                          const uint8_t* lib, size_t lib_len, int32_t dom,
                                          const uint8_t* g_str, size_t g_str_len,
                                          const RadRustKfOperandView* opd, size_t n_opd,
                                          RadRustToolBytesCb on_bytes, void* ctx);
uint64_t              rad_rust_kb_host_weight_key(const RadRustKfOperandView* opd, size_t k);
void                  rad_rust_kb_device_weight_key(const uint8_t* lib, size_t lib_len,
                                                    const uint8_t* kernel, size_t kernel_len,
                                                    const RadRustKfOperandView* opd, size_t k,
                                                    size_t bytes, RadRustToolBytesCb on_bytes,
                                                    void* ctx);
int64_t               rad_rust_kb_case_bytes(const RadRustKfOperandView* opd, size_t n_opd);
int64_t               rad_rust_kb_default_case_budget(const uint8_t* meminfo, size_t meminfo_len,
                                                      int64_t* avail);
RadRustOverrun        rad_rust_kb_scan_margins(const uint8_t* lo, const uint8_t* hi,
                                               int64_t red_bytes, uint8_t fill);
int32_t               rad_rust_kb_exit_code(const RadRustKbStats* st, bool strict);
void                  rad_rust_kb_phase_line(const double* phases, size_t n_phases,
                                             const uint8_t* const* lib_names,
                                             const size_t* lib_lens, const double* lib_times,
                                             size_t n_libs, double wall_s,
                                             RadRustToolBytesCb on_bytes, void* ctx);
RadRustTimeStats      rad_rust_kb_time_stats(const double* v, size_t n);
bool                  rad_rust_kb_timing_done(const double* v, size_t n, int32_t min_n,
                                              int32_t max_n, double ci_pct);
double                rad_rust_kb_batch_target_us(double floor_us);
void                  rad_rust_kb_timing_caveat(double median_us, double floor_us,
                                                double restore_pct,
                                                RadRustToolBytesCb on_bytes, void* ctx);
int64_t               rad_rust_kb_batch_launches(double est_us, double target_us, int64_t room,
                                                 int64_t fixed);
int64_t               rad_rust_kb_rotation_stride(int64_t bytes);
int64_t               rad_rust_kb_rotation_copies(int64_t per_launch, int64_t footprint);
int64_t               rad_rust_kb_default_footprint(int64_t cache_bytes);
bool                  rad_rust_kb_rotated(int32_t role, int64_t bytes, int64_t big_input);
void                  rad_rust_kb_table_permutation(int64_t n, uint64_t seed, int64_t l,
                                                    void (*on_i64)(void*, const int64_t*, size_t),
                                                    void* ctx);
int64_t               rad_rust_kb_table_count(int64_t copies);
void                  rad_rust_kb_table_pointers(const uint64_t* bases, size_t n_bases, int64_t n,
                                                 int64_t entry, uint64_t seed, int64_t l,
                                                 void (*on_u64)(void*, const uint64_t*, size_t),
                                                 void* ctx);
void                  rad_rust_kb_skewed_counts(int64_t buckets, int64_t total, int64_t cap,
                                                uint64_t seed,
                                                void (*on_i64)(void*, const int64_t*, size_t),
                                                void* ctx);
bool                  rad_rust_kb_timing_input(const RadRustKfOperandView* opd,
                                               const RadParam* params, int32_t n_params,
                                               uint64_t seed, RadRustToolBytesCb on_bytes,
                                               void* ctx);
bool                  rad_rust_kb_parse_gpu_metrics(const uint8_t* p, size_t n,
                                                    RadRustGpuMetrics* out);
void                  rad_rust_kb_throttle_names(uint64_t bits, RadRustToolBytesCb on_bytes,
                                                 void* ctx);
void                  rad_rust_kb_bandwidth_refusal(const RadRustBwProbe* probes, size_t n,
                                                    RadRustToolBytesCb on_bytes, void* ctx);
uint64_t              rad_rust_kb_hash64(const void* data, size_t len, uint64_t seed);
uint64_t              rad_rust_kb_hash_combine(uint64_t h, uint64_t v);
uint64_t              rad_rust_kb_fingerprint(const void* p, size_t n);
void                  rad_rust_kb_build_id_of(const uint8_t* path, size_t path_len,
                                              RadRustToolBytesCb on_bytes, void* ctx);
uint64_t              rad_rust_kb_code_identity(const uint8_t* lib_path, size_t lib_len,
                                                const uint8_t* const* ex_ptrs,
                                                const size_t* ex_lens, size_t n_ex);
bool                  rad_rust_kb_ref_cache_open(const uint8_t* dir, size_t dir_len,
                                                 uint64_t identity, RadRustToolBytesCb on_dir,
                                                 void* ctx, uint8_t* err, size_t err_cap);
bool                  rad_rust_kb_ref_cache_get(const uint8_t* dir, size_t dir_len, uint64_t key,
                                                void (*on_digest)(void*, const RadRustDigestView*),
                                                void* ctx);
bool                  rad_rust_kb_ref_cache_put(const uint8_t* dir, size_t dir_len, uint64_t key,
                                                const RadRustDigestView* digests, size_t n_digests,
                                                uint8_t* err, size_t err_cap);
uint64_t              rad_rust_kb_ref_cache_key(uint64_t identity, const uint8_t* kernel,
                                                size_t kernel_len, const uint8_t* op, size_t op_len,
                                                uint64_t seed, int64_t m, const RadParam* params,
                                                int32_t n_params, const RadRustKfOperandView* opd,
                                                size_t n_opd, uint64_t input_hash);
void                  rad_rust_kb_read_rows_file(const uint8_t* path, size_t path_len,
                                                 bool* exists, RadRustToolBytesCb on_row,
                                                 void* ctx);
int32_t               rad_rust_kb_write_rows_file(const uint8_t* path, size_t path_len,
                                                  const uint8_t* const* row_ptrs,
                                                  const size_t* row_lens, size_t n_rows);
void                  rad_rust_kb_ratchet(const uint8_t* const* listed_ptrs,
                                          const size_t* listed_lens, size_t n_listed,
                                          const uint8_t* const* reached_ptrs,
                                          const size_t* reached_lens, size_t n_reached,
                                          const uint8_t* const* unknown_ptrs,
                                          const size_t* unknown_lens, size_t n_unknown,
                                          RadRustToolBytesCb on_lost, RadRustToolBytesCb on_gained,
                                          void* ctx);
void                  rad_rust_kb_rows_file_name(const uint8_t* fixture_path, size_t fixture_len,
                                                 const uint8_t* lib, size_t lib_len,
                                                 RadRustToolBytesCb on_bytes, void* ctx);
bool                  rad_rust_kb_satisfy_constraints(const RadConstraint* constraints,
                                                      int32_t n_constraints,
                                                      const RadParam* params, int32_t n_params,
                                                      void (*on_set_i)(void*, const uint8_t*,
                                                                       size_t, int64_t),
                                                      void (*on_set_s)(void*, const uint8_t*,
                                                                       size_t, const uint8_t*,
                                                                       size_t),
                                                      void* ctx);
int32_t               rad_rust_kb_write_skeleton(const uint8_t* src, size_t src_len,
                                                 const uint8_t* dst, size_t dst_len,
                                                 uint8_t* err, size_t err_cap);

/* ---- rad_info ------------------------------------------------------------------------------ */
int rad_rust_info_main(int argc, const char* const* argv, const char* default_home,
                       int (*plugins_cb)(const char*, void*),
                       void (*err_cb)(const char*, void*), void* ctx);

/* ---- rad_tokcheck -------------------------------------------------------------------------- */
void    rad_rust_tokcheck_usage(void);
int     rad_rust_tokcheck_parse_args(int argc, const char* const* argv,
                                     bool* out_ref, bool* out_parse_special,
                                     int32_t* out_turns, int32_t* out_repeat, int32_t* out_ctx,
                                     RadRustToolBytesCb on_hf_dir, RadRustToolBytesCb on_arg,
                                     void* ctx);
void    rad_rust_tokcheck_basename(const uint8_t* path, size_t path_len,
                                   RadRustToolBytesCb on_bytes, void* ctx);
bool    rad_rust_tokcheck_report_diff(const char* what, const int32_t* a, size_t na,
                                      const int32_t* b, size_t nb, const uint8_t* text,
                                      size_t text_len, int32_t ctx_n,
                                      void (*piece_cb)(void*, int32_t, RadRustToolBytesCb, void*),
                                      void* piece_ctx);
void    rad_rust_tokcheck_conversation(bool chatml, const uint8_t* text, size_t text_len,
                                       int32_t n, RadRustToolBytesCb on_prompt, void* ctx);

/* ---- rad_gbnf_check ------------------------------------------------------------------------ */
void     rad_rust_gbnf_usage(void);
void     rad_rust_gbnf_tools_json(RadRustToolBytesCb on_bytes, void* ctx);
double   rad_rust_gbnf_rss_mib(void);
uint64_t rad_rust_gbnf_xorshift(uint64_t* s);
void     rad_rust_gbnf_fresh(const uint8_t* text, size_t text_len,
                             RadRustToolBytesCb on_bytes, void* ctx);
void     rad_rust_gbnf_dist_stats(const double* v, size_t n, double* out_mean, double* out_p50,
                                  double* out_p99, double* out_max,
                                  RadRustToolBytesCb on_line, void* ctx);
void     rad_rust_gbnf_report_mismatch(int32_t n_tokens, const uint32_t* m, size_t n_words,
                                       int32_t st, const uint32_t* ref_m, int32_t rs,
                                       size_t n_stacks, uint32_t partial_val,
                                       int32_t partial_remain, const char* where_s,
                                       void (*piece_cb)(void*, int32_t, RadRustToolBytesCb, void*),
                                       void* piece_ctx);
void     rad_rust_gbnf_tool_call_texts(RadRustToolBytesCb on_text, void* ctx);
void     rad_rust_gbnf_schema_cases(
             void (*cb)(void*, const uint8_t*, size_t, const uint8_t*, size_t,
                        const uint8_t* const*, const size_t*, size_t),
             void* ctx);
void     rad_rust_gbnf_builtin_cases(
             void (*cb)(void*, const uint8_t*, size_t, const uint8_t*, size_t,
                        const uint8_t* const*, const size_t*, size_t),
             void* ctx);

/* ---- rad_chatparse ------------------------------------------------------------------------- */
int    rad_rust_chatparse_parse_args(int argc, const char* const* argv,
                                     int* out_fuzz, int* out_reps,
                                     void (*on_model)(void*, const uint8_t*, size_t,
                                                      const uint8_t*, size_t),
                                     void (*on_old_sizes)(void*, const size_t*, size_t),
                                     void (*on_new_sizes)(void*, const size_t*, size_t),
                                     void* ctx);
double rad_rust_chatparse_median(const double* v, size_t n);
void   rad_rust_chatparse_per(const double* secs, size_t n, size_t units,
                              RadRustToolBytesCb on_bytes, void* ctx);
bool   rad_rust_chatparse_check_lost_marker(const uint8_t* written, size_t written_len,
                                            const uint8_t* text, size_t text_len,
                                            const uint8_t* const* term_ptrs,
                                            const size_t* term_lens, size_t n_terms,
                                            const uint8_t* const* pres_ptrs,
                                            const size_t* pres_lens, size_t n_pres,
                                            RadRustToolBytesCb on_lost, void* ctx);
size_t rad_rust_chatparse_sse_not_canonical(const uint8_t* out, size_t out_len, size_t* events,
                                            bool (*is_canon_cb)(void*, const uint8_t*, size_t),
                                            void* cb_ctx);

/* ---- rad_yaml ------------------------------------------------------------------------------ */
int rad_rust_yaml_main(int argc, const char* const* argv,
                       int (*parse_flags_cb)(void*, int, const char* const*),
                       void (*yaml_from_args_cb)(void*, int, const char* const*,
                                                 RadRustToolBytesCb, void*),
                       int (*fleet_parse_cb)(void*, const uint8_t*, size_t), void* ctx);

/* ---- rad_schemas --------------------------------------------------------------------------- */
int rad_rust_schemas_main(int argc, const char* const* argv, uint32_t abi_version,
                          uint64_t abi_layout);

/* ---- rad_sidecar --------------------------------------------------------------------------- */
typedef struct RadRustSidecarJobSortKey {
    size_t         idx;
    int32_t        layer;
    const uint8_t* name;
    size_t         name_len;
} RadRustSidecarJobSortKey;

int     rad_rust_sidecar_parse_args(int argc, const char* const* argv, const char* default_home,
                                    bool* out_plan_only, bool* out_verbose,
                                    RadRustToolBytesCb on_in, RadRustToolBytesCb on_out,
                                    RadRustToolBytesCb on_home, RadRustToolBytesCb on_recipe,
                                    RadRustToolBytesCb on_quant, void* ctx);
bool    rad_rust_sidecar_validate_entry(const uint8_t* origin, size_t origin_len,
                                        const uint8_t* pattern, size_t pattern_len,
                                        const uint8_t* name, size_t name_len, int32_t expert,
                                        const RadEncoding* se, uint32_t rank, const int64_t* shape,
                                        int64_t* out_rows, int64_t* out_cols,
                                        uint8_t* err, size_t err_cap);
void    rad_rust_sidecar_sort_jobs(const RadRustSidecarJobSortKey* keys, size_t n,
                                   size_t* out_order);
int64_t rad_rust_sidecar_plan_bytes(const RadEncoding* enc, int64_t rows, int64_t cols);
void    rad_rust_sidecar_enc_text(const RadEncoding* enc, RadRustToolBytesCb on_bytes, void* ctx);
void    rad_rust_sidecar_basename(const uint8_t* path, size_t path_len,
                                  RadRustToolBytesCb on_bytes, void* ctx);

/* ---- rad_add_vision ------------------------------------------------------------------------ */
typedef struct RadRustVisionSortKey {
    size_t         idx;
    int32_t        layer;
    int32_t        expert;
    int32_t        slot;
    const uint8_t* name;
    size_t         name_len;
} RadRustVisionSortKey;

bool    rad_rust_vision_is_metadata(const uint8_t* key, size_t key_len);
bool    rad_rust_vision_output_available(const char* out_path);
int32_t rad_rust_vision_validate_base(const uint8_t* arch, size_t arch_len,
                                      const uint8_t* quant, size_t quant_len,
                                      const uint8_t* enc_meta, size_t enc_meta_len,
                                      bool has_vocab, uint8_t* err, size_t err_cap);
int32_t rad_rust_vision_validate_source(const uint8_t* arch, size_t arch_len, bool is_gguf,
                                        const uint8_t* source_arch, size_t source_arch_len,
                                        const uint8_t* source_quant, size_t source_quant_len,
                                        int64_t source_n_expert,
                                        const uint8_t* vision_model_type,
                                        size_t vision_model_type_len,
                                        uint8_t* err, size_t err_cap);
int32_t rad_rust_vision_check_dims(const char* const* keys, const bool* base_ok,
                                   const int64_t* base_vals, const int64_t* src_vals, size_t n,
                                   uint8_t* err, size_t err_cap);
void    rad_rust_vision_sort_jobs(const RadRustVisionSortKey* keys, size_t n, size_t* out_order);

/* ---- gen_tokenizer_ucd --------------------------------------------------------------------- */
typedef bool (*RadRustUcdMatchCb)(void* ctx, const char* pat, const uint8_t* utf8,
                                  size_t utf8_len);
typedef void (*RadRustUcdCaseFoldItemCb)(void* emit_ctx, int32_t byte_len, int32_t code_len,
                                         uint32_t first_code);
typedef void (*RadRustUcdCaseFoldCb)(void* ctx, const uint8_t* utf8, size_t utf8_len,
                                     RadRustUcdCaseFoldItemCb on_item, void* emit_ctx);

int32_t rad_rust_gen_tokenizer_ucd_emit(int32_t onig_major, int32_t onig_minor,
                                        int32_t onig_teeny, RadRustUcdMatchCb match_cb,
                                        RadRustUcdCaseFoldCb fold_cb, void* cb_ctx,
                                        RadRustToolBytesCb on_out, RadRustToolBytesCb on_err,
                                        void* out_ctx);

/* ---- rad_tune ------------------------------------------------------------------------------ */
typedef struct RadRustTuneOpts {
    int32_t reps;
    int32_t iters;
    int64_t max_tok;
    int64_t max_seqs;
    int64_t max_ctx;
    int32_t tp;
    int32_t spec;
    int32_t kv_dtype;
    int32_t wire_lossy;
    int64_t wire_min_kb;
    bool    dry;
    bool    verbose;
    bool    has_kernels;
} RadRustTuneOpts;

typedef struct RadRustTuneStats {
    int32_t n;
    double  median_us;
    double  spread_pct;
    double  min_us;
    double  max_us;
} RadRustTuneStats;

typedef void (*RadRustTuneCandCb)(void* ctx, const int64_t* vals, size_t n_vals);

int32_t          rad_rust_tune_parse_args(int argc, const char* const* argv,
                                          const char* default_home, RadRustTuneOpts* out_opts,
                                          RadRustToolBytesCb on_model, RadRustToolBytesCb on_home,
                                          RadRustToolBytesCb on_kernel, RadRustToolBytesCb on_op,
                                          RadRustToolBytesCb on_machine, void* ctx);
int32_t          rad_rust_tune_enumerate(const RadTunable* tunables, int32_t n_tunables,
                                         const RadParam* geom_params, int32_t n_geom_params,
                                         RadTuneValidFn tune_valid, int64_t* out_space_size,
                                         bool* out_has_defaults, RadRustTuneCandCb on_cand,
                                         void* ctx);
RadRustTuneStats rad_rust_tune_stats(const double* us, size_t n);

#ifdef __cplusplus
}
#endif
