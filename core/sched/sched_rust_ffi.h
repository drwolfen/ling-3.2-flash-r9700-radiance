#pragma once

#include "rad_rust_ffi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- rad-sched: step_cost ----------------------------------------------------------------- */
typedef struct RadRustStepCost RadRustStepCost;
RadRustStepCost* rad_rust_step_cost_new(double row_cost);
void             rad_rust_step_cost_free(RadRustStepCost* sc);
RadRustStepCost* rad_rust_step_cost_clone(const RadRustStepCost* sc);
void             rad_rust_step_cost_reset(RadRustStepCost* sc, double row_cost);
void             rad_rust_step_cost_sample(RadRustStepCost* sc, int64_t rows, double ms);
double           rad_rust_step_cost_cost(const RadRustStepCost* sc, int64_t rows);
int64_t          rad_rust_step_cost_samples(const RadRustStepCost* sc, int64_t rows);

/* ---- rad-sched: draft --------------------------------------------------------------------- */
typedef struct RadRustDraftController RadRustDraftController;

typedef struct RadRustDraftAdapt {
    int32_t  depth;
    int32_t  held;
    float    a[64];
    uint16_t n[64];
} RadRustDraftAdapt;

typedef struct RadRustDraftParams {
    int32_t max_depth;
    int32_t head_depth;
    bool    adapt;
    bool    depth0;
    int32_t probe_every;
    int32_t backoff;
} RadRustDraftParams;

RadRustDraftController* rad_rust_draft_new(void);
void                    rad_rust_draft_free(RadRustDraftController* dc);
RadRustDraftController* rad_rust_draft_clone(const RadRustDraftController* dc);
int32_t                 rad_rust_draft_configure(RadRustDraftController* dc,
                                                 const RadRustDraftParams* p);
void                    rad_rust_draft_params(const RadRustDraftController* dc,
                                              RadRustDraftParams* out);
int32_t                 rad_rust_draft_next_depth(const RadRustDraftController* dc);
bool                    rad_rust_draft_adaptive(const RadRustDraftController* dc);
bool                    rad_rust_draft_depth0(const RadRustDraftController* dc);
void                    rad_rust_draft_set_depth0(RadRustDraftController* dc, bool on);
int32_t                 rad_rust_draft_probe_every(const RadRustDraftController* dc);
void                    rad_rust_draft_set_probe_every(RadRustDraftController* dc, int32_t n);
int32_t                 rad_rust_draft_backoff(const RadRustDraftController* dc);
void                    rad_rust_draft_set_backoff(RadRustDraftController* dc, int32_t n);
int32_t                 rad_rust_draft_backoff_k(const RadRustDraftController* dc);
int32_t                 rad_rust_draft_probe_interval(const RadRustDraftController* dc);
bool                    rad_rust_draft_head_runs(const RadRustDraftController* dc);
int64_t                 rad_rust_draft_zero_cycles(const RadRustDraftController* dc);
int64_t                 rad_rust_draft_probe_cycles(const RadRustDraftController* dc);
int64_t                 rad_rust_draft_zero_moves(const RadRustDraftController* dc);
int32_t                 rad_rust_draft_window_for(const RadRustDraftController* dc,
                                                  RadRustDraftAdapt* s);
int32_t                 rad_rust_draft_window_for_ctx(const RadRustDraftController* dc,
                                                      RadRustDraftAdapt* s, size_t ctx_len);
int32_t                 rad_rust_draft_window_of(const RadRustDraftController* dc,
                                                 const RadRustDraftAdapt* s);
int32_t                 rad_rust_draft_adapt_observe(const RadRustDraftController* dc,
                                                     RadRustDraftAdapt* s, int32_t drafted,
                                                     int32_t accepted);
void                    rad_rust_draft_adapt_retire(RadRustDraftController* dc,
                                                    const RadRustDraftAdapt* s);
double                  rad_rust_draft_prior_at(const RadRustDraftController* dc, int32_t j);
size_t                  rad_rust_draft_ctx_bucket(size_t ctx_len);
double                  rad_rust_draft_prior_at_ctx(const RadRustDraftController* dc, int32_t j,
                                                    size_t ctx_len);
void                    rad_rust_draft_adapt_retire_ctx(RadRustDraftController* dc,
                                                        const RadRustDraftAdapt* s,
                                                        size_t ctx_len);
int32_t                 rad_rust_draft_plan_step(RadRustDraftController* dc,
                                                 RadRustDraftAdapt* const* seq, int32_t n_seq,
                                                 int32_t n_rows);
int32_t                 rad_rust_draft_step_depth(const RadRustDraftController* dc);
int32_t                 rad_rust_draft_step_window(const RadRustDraftController* dc);
void                    rad_rust_draft_step_time(RadRustDraftController* dc, int32_t q_rows,
                                                 double ms, int32_t n_rows, double tokens);
void                    rad_rust_draft_plain_time(RadRustDraftController* dc, int32_t n_rows,
                                                  double ms);
int64_t                 rad_rust_draft_plain_samples(const RadRustDraftController* dc,
                                                     int32_t n_rows);
double                  rad_rust_draft_step_cost(const RadRustDraftController* dc, int32_t q_rows);
int64_t                 rad_rust_draft_cost_samples(const RadRustDraftController* dc,
                                                    int32_t q_rows);
double                  rad_rust_draft_yield(const RadRustDraftController* dc,
                                             const RadRustDraftAdapt* s, int32_t d);
int64_t                 rad_rust_draft_verified_at(const RadRustDraftController* dc, int32_t d);
void                    rad_rust_draft_observe(RadRustDraftController* dc, int32_t drafted,
                                               int32_t accepted);
int64_t                 rad_rust_draft_drafted(const RadRustDraftController* dc);
int64_t                 rad_rust_draft_accepted(const RadRustDraftController* dc);
float                   rad_rust_draft_acceptance(const RadRustDraftController* dc);
int64_t                 rad_rust_draft_reached(const RadRustDraftController* dc, int32_t j);
int64_t                 rad_rust_draft_hits(const RadRustDraftController* dc, int32_t j);
int32_t                 rad_rust_draft_depth_seen(const RadRustDraftController* dc);

/* ---- rad-sched: lookup -------------------------------------------------------------------- */
typedef struct RadRustLookupGate RadRustLookupGate;

typedef struct RadRustLookupSeq {
    bool     started;
    float    s[2][64];
    uint16_t n[2];
    int64_t  pend_pos;
    int32_t  pend_len;
    int32_t  pend_done;
    int32_t  pend_cls;
    bool     pend_held;
    bool     last_taken;
    int32_t  pend[64];
    int64_t  proposed;
    int64_t  held;
    int64_t  held_drafts;
    int64_t  held_hits;
} RadRustLookupSeq;

RadRustLookupGate* rad_rust_lookup_new(void);
void               rad_rust_lookup_free(RadRustLookupGate* g);
RadRustLookupGate* rad_rust_lookup_clone(const RadRustLookupGate* g);
void               rad_rust_lookup_configure(RadRustLookupGate* g, int32_t max_depth);
int32_t            rad_rust_lookup_max_depth(const RadRustLookupGate* g);
double             rad_rust_lookup_expect(const RadRustLookupGate* g, RadRustLookupSeq* q,
                                          int32_t cls, int32_t k);
void               rad_rust_lookup_offer(const RadRustLookupGate* g, RadRustLookupSeq* q,
                                         int64_t pos, const int32_t* prop, int32_t n,
                                         int32_t match_len);
void               rad_rust_lookup_held(const RadRustLookupGate* g, RadRustLookupSeq* q, int32_t n);
void               rad_rust_lookup_advance(const RadRustLookupGate* g, RadRustLookupSeq* q,
                                           const int32_t* a, int64_t na, const int32_t* b,
                                           int64_t nb);
bool               rad_rust_lookup_pays(const RadRustLookupGate* g, double gain, int32_t k,
                                        int64_t rows, double tokens);
void               rad_rust_lookup_step_time(RadRustLookupGate* g, int64_t rows, double ms);
double             rad_rust_lookup_step_cost(const RadRustLookupGate* g, int64_t rows);
int64_t            rad_rust_lookup_cost_samples(const RadRustLookupGate* g, int64_t rows);
int64_t            rad_rust_lookup_proposed(const RadRustLookupGate* g);
int64_t            rad_rust_lookup_held_count(const RadRustLookupGate* g);
int64_t            rad_rust_lookup_held_drafts(const RadRustLookupGate* g);
int64_t            rad_rust_lookup_held_hits(const RadRustLookupGate* g);

#ifdef __cplusplus
}
#endif
