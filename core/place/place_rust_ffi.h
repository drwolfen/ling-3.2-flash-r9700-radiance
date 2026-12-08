#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- rad-place: xstats -------------------------------------------------------------------- */
int32_t rad_rust_xs_map_n_rank(const void* m);
int32_t rad_rust_xs_map_n_trunk(const void* m);
size_t  rad_rust_xs_map_how(const void* m, int32_t layer, char* out, size_t cap);

void*   rad_rust_xs_tally_new(const void* map, int32_t rank);
void    rad_rust_xs_tally_free(void* t);
void    rad_rust_xs_tally_init(const void* t, const void* map, int32_t rank);
void    rad_rust_xs_tally_issued(void* t, int32_t step, int32_t draft_pass, int64_t n_seq,
                                 int64_t n_seq_decode, int64_t n_tok, int64_t n_tok_decode);
void    rad_rust_xs_tally_credit(void* t, int32_t layer, int32_t step, const int32_t* counts,
                                 int64_t n, int32_t reports, int64_t top_k);
uint64_t rad_rust_xs_tally_credited(const void* t);
void    rad_rust_xs_tally_note_dropped(const void* t, uint64_t n);

void*   rad_rust_xs_stats_new(const char* path, const void* map, const char* model,
                              const char* arch, const char* container, double interval_s,
                              int32_t* out_err);
void    rad_rust_xs_stats_free(void* xs);
const void* rad_rust_xs_stats_tally(const void* xs, int32_t rank);
void    rad_rust_xs_stats_issued(const void* xs, int32_t rank, int32_t step, int32_t draft_pass,
                                 int64_t n_seq, int64_t n_seq_decode, int64_t n_tok,
                                 int64_t n_tok_decode);
void    rad_rust_xs_stats_credit(const void* xs, int32_t rank, int32_t layer, int32_t step,
                                 const int32_t* counts, int64_t n, int32_t reports, int64_t top_k);
int32_t rad_rust_xs_stats_write(const void* xs, bool final_);
int32_t rad_rust_xs_stats_json(const void* xs, bool final_, char* out_buf, size_t cap,
                               size_t* out_len);

typedef struct RadRustXsSnapWire {
    const char*        model;
    const char*        arch;
    const char*        container;
    int32_t            tp;
    int32_t            n_layer;
    int32_t            n_trunk;
    int32_t            n_expert;
    const int32_t*     layer_experts;
    const int32_t*     top_k;
    const char* const* how;
    uint64_t           steps[4];
    uint64_t           tokens[4];
    uint64_t           mixed_decode_tokens;
    uint64_t           draft_passes;
    uint64_t           draft_rows;
    const uint64_t*    histograms;
    const uint64_t*    passes;
    const uint64_t*    obs_tokens;
    const uint64_t*    selections;
    const uint64_t*    counts_flat;
    size_t             counts_flat_len;
    const uint64_t*    rank_credited;
    const uint64_t*    rank_unmapped;
    const uint64_t*    rank_unclassified;
    const uint64_t*    rank_dropped;
    double             uptime_s;
    int64_t            written_unix;
    bool               final_;
} RadRustXsSnapWire;

void rad_rust_xs_json_from_wire(const RadRustXsSnapWire* w,
                                void (*cb)(void*, const uint8_t*, size_t), void* ctx);
void rad_rust_xs_stats_snapshot_wire(const void* xs,
                                     void (*cb)(void*, const RadRustXsSnapWire*), void* ctx);
void rad_rust_xs_tally_snapshot_into_wire(const void* t, const RadRustXsSnapWire* w,
                                          const int32_t* token_rank, size_t n_token_rank,
                                          bool issued,
                                          void (*cb)(void*, const RadRustXsSnapWire*), void* ctx);

/* ---- rad-place: heat ---------------------------------------------------------------------- */
typedef struct RadRustMoveUnitInfo {
    int32_t layer;
    int32_t expert;
    int32_t slab_class;
    int64_t bytes;
    int32_t tier;
    bool    movable;
    bool    pinned;
} RadRustMoveUnitInfo;

typedef struct RadRustHeatParams {
    float   decay;
    float   hysteresis;
    float   min_gain;
    float   layer_floor_frac;
    int32_t moves_per_step;
    float   credit_cap;
    int32_t warmup_dispatches;
    float   admit_heat;
} RadRustHeatParams;

typedef struct RadRustHeatSwap {
    int32_t promote;
    int32_t demote;
} RadRustHeatSwap;

typedef struct RadRustHeatStats {
    uint64_t dispatches;
    uint64_t proposed;
    uint64_t promotions;
    uint64_t demotions;
    uint64_t refused;
    uint64_t no_candidate;
    uint64_t distinct_promoted;
    uint64_t readmits;
    uint64_t routed;
    uint64_t routed_resident;
    uint64_t stream_bytes;
} RadRustHeatStats;

void*   rad_rust_heat_new(void);
void    rad_rust_heat_free(void* h);
void*   rad_rust_heat_clone(const void* h);
int32_t rad_rust_heat_init(void* h, bool dynamic, const RadRustMoveUnitInfo* units,
                           size_t n_units, const RadRustHeatParams* params);
bool    rad_rust_heat_enabled(const void* h);
void    rad_rust_heat_observe(void* h, int32_t layer, const int32_t* counts, int32_t n_expert,
                              float weight);
void    rad_rust_heat_observe_ids(void* h, int32_t layer, const int32_t* experts,
                                  const int32_t* counts, int32_t n);
void    rad_rust_heat_set_tier(void* h, int32_t unit, int32_t tier);
void    rad_rust_heat_set_busy(void* h, int32_t unit, bool busy);
void    rad_rust_heat_set_evictable(void* h, int32_t unit, bool evictable);
void    rad_rust_heat_set_movable(void* h, int32_t unit, bool movable);
int32_t rad_rust_heat_tier(const void* h, int32_t unit);
int32_t rad_rust_heat_tier_published(const void* h, int32_t unit);
bool    rad_rust_heat_busy(const void* h, int32_t unit);
bool    rad_rust_heat_evictable(const void* h, int32_t unit);
bool    rad_rust_heat_admit_hot(const void* h, int32_t unit);
float   rad_rust_heat_heat(const void* h, int32_t unit);
int32_t rad_rust_heat_layer_residents(const void* h, int32_t unit);
int32_t rad_rust_heat_stats(const void* h, RadRustHeatStats* out);
void    rad_rust_heat_abandon(void* h, int32_t promote, int32_t demote);
bool    rad_rust_heat_pick(const void* h, RadRustHeatSwap* out);
int32_t rad_rust_heat_step(void* h, RadRustHeatSwap* out_swaps, size_t cap, size_t* out_len);
int32_t rad_rust_heat_step_cb(void* h, void (*cb)(void*, const RadRustHeatSwap*, size_t),
                              void* ctx);
void    rad_rust_heat_report(const void* h, void (*cb)(void*, const uint8_t*, size_t), void* ctx);

#ifdef __cplusplus
}
#endif
