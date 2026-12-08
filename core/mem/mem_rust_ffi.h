#pragma once

#include "rad_rust_ffi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- rad-mem: parcel ---------------------------------------------------------------------- */
typedef struct RadRustParcelSnapSpan {
    int32_t pre_rank;
    int32_t dec_rank;
    int64_t pre_off;
    int64_t dec_off;
    int64_t len;
} RadRustParcelSnapSpan;

typedef struct RadRustSnapGroupRef {
    int32_t       kind;
    int32_t       group_idx;
    int64_t       n_layers;
    int64_t       conv_width;
    int64_t       conv_slots;
    int64_t       elem_bytes;
    int64_t       window_blocks;
    int64_t       total_layer_bytes;
    bool          replicated;
    bool          drafter;
    const int64_t* conv_parts;
    size_t        conv_parts_len;
    const int64_t* rank_conv_parts_flat;
    const size_t* rank_conv_parts_lens;
    size_t        rank_conv_parts_ranks;
    const int64_t* rank_off;
    size_t        rank_off_len;
    const int64_t* rank_layer_off;
    size_t        rank_layer_off_len;
    const int64_t* rank_layer_bytes;
    size_t        rank_layer_bytes_len;
} RadRustSnapGroupRef;

bool rad_rust_parcel_snap_effective_offs(const RadRustSnapGroupRef* g, int32_t tp_n,
                                         int64_t* out_offs, size_t cap, size_t* out_len);
bool rad_rust_parcel_conv_effective_parts(
    const RadRustSnapGroupRef* g, int32_t tp_n,
    void (*cb)(void*, const int64_t*, const size_t*, size_t, const int64_t*, size_t), void* ctx);
bool rad_rust_parcel_conv_align_parts(
    const RadRustSnapGroupRef* pg, int32_t pre_tp, const RadRustSnapGroupRef* dg, int32_t dec_tp,
    void (*cb)(void*, const int64_t*, const size_t*, size_t, const int64_t*, const size_t*,
               size_t, const int64_t*, size_t),
    void* ctx);
bool rad_rust_parcel_conv_slice_spans(const RadRustSnapGroupRef* pg, int32_t pre_tp,
                                      const RadRustSnapGroupRef* dg, int32_t dec_tp,
                                      void (*cb)(void*, const RadRustParcelSnapSpan*, size_t),
                                      void* ctx);
bool rad_rust_parcel_snap_slice_spans(const RadRustSnapGroupRef* pg, int32_t pre_tp,
                                      const RadRustSnapGroupRef* dg, int32_t dec_tp,
                                      void (*cb)(void*, const RadRustParcelSnapSpan*, size_t),
                                      void* ctx);

/* ---- rad-mem: pools ----------------------------------------------------------------------- */
typedef struct RadRustPoolTracker RadRustPoolTracker;
RadRustPoolTracker* rad_rust_pool_tracker_new(const char* name, int64_t bytes);
void                rad_rust_pool_tracker_free(RadRustPoolTracker* t);
int32_t             rad_rust_pool_tracker_reserve(RadRustPoolTracker* t, const char* what,
                                                  int64_t bytes, int64_t align, int64_t* off_out);
int64_t             rad_rust_pool_tracker_used(const RadRustPoolTracker* t);
int64_t             rad_rust_pool_tracker_avail(const RadRustPoolTracker* t);
int64_t             rad_rust_pool_tracker_bytes(const RadRustPoolTracker* t);
bool                rad_rust_pool_tracker_ok(const RadRustPoolTracker* t);
void                rad_rust_pool_tracker_reset(RadRustPoolTracker* t, const char* name,
                                                int64_t bytes);
void                rad_rust_pool_tracker_record_refusal(RadRustPoolTracker* t, const char* what,
                                                         int64_t wanted, const char* refused);
bool                rad_rust_pool_tracker_last_shortfall(const RadRustPoolTracker* t,
                                                         int64_t* out_wanted, int64_t* out_avail);
void                rad_rust_pool_tracker_report(const RadRustPoolTracker* t,
                                                 void (*cb)(void*, const uint8_t*, size_t),
                                                 void* ctx);
void                rad_rust_shortfall_str(const char* pool, const char* what, int64_t wanted,
                                           int64_t available, const char* refused,
                                           void (*cb)(void*, const uint8_t*, size_t), void* ctx);

/* ---- rad-mem: prefix ---------------------------------------------------------------------- */
int64_t rad_rust_ckpt_policy_held_sim_cb(int64_t ctx, int64_t interval,
                                         size_t (*select_cb)(void*, const int64_t*, size_t,
                                                             int64_t*, size_t),
                                         void* user_ctx);

/* ---- rad-mem: prefix_file ----------------------------------------------------------------- */
uint64_t rad_rust_pcache_age_of(uint64_t now, uint64_t t);
uint64_t rad_rust_pcache_stamp_of(uint64_t now, uint64_t age);

typedef struct RadRustPcacheEntryRef {
    RadRustBlockHash key;
    uint64_t         age_ns;
    int64_t          depth;
    uint8_t          n_children;
    const int32_t*   tokens;
    const uint8_t*   slot_data;
} RadRustPcacheEntryRef;

typedef struct RadRustPcacheSnapRef {
    RadRustBlockHash prefix;
    uint64_t         session;
    int64_t          pos;
    uint64_t         age_ns;
    const uint8_t*   ck_data;
} RadRustPcacheSnapRef;

typedef struct RadRustPcacheSessionRef {
    uint64_t                id;
    int64_t                 n_tokens;
    uint64_t                first_seen_age_ns;
    uint64_t                last_used_age_ns;
    const uint8_t*          label;
    size_t                  label_len;
    const RadRustBlockHash* chain;
    size_t                  chain_len;
} RadRustPcacheSessionRef;

int32_t rad_rust_pcache_write_file(const char* path, const char* identity, int64_t slot_bytes,
                                   int64_t ck_bytes, int64_t block_size,
                                   const RadRustPcacheEntryRef* entries, size_t n_entries,
                                   const RadRustPcacheSnapRef* snaps, size_t n_snaps,
                                   const RadRustPcacheSessionRef* sessions, size_t n_sessions,
                                   int64_t* out_bytes);

typedef struct RadRustPcacheReadCallbacks {
    void*    ctx;
    uint8_t* (*entry_alloc)(void*, const RadRustBlockHash*, int32_t*);
    void     (*entry_abort)(void*, int32_t);
    void     (*entry_commit)(void*, const RadRustBlockHash*, uint64_t, int64_t, uint8_t,
                             const int32_t*, int32_t);
    uint8_t* (*snap_alloc)(void*, const RadRustBlockHash*, int64_t, int32_t*);
    void     (*snap_abort)(void*, int32_t);
    void     (*snap_commit)(void*, const RadRustBlockHash*, uint64_t, int64_t, uint64_t, int32_t);
    void     (*on_session)(void*, uint64_t, int64_t, uint64_t, uint64_t, const uint8_t*, size_t,
                           const RadRustBlockHash*, size_t);
    void     (*on_cold_reason)(void*, const uint8_t*, size_t);
} RadRustPcacheReadCallbacks;

int32_t rad_rust_pcache_read_file(const char* path, const char* identity, bool ready,
                                  int64_t slot_bytes, int64_t ck_bytes, int64_t block_size,
                                  const RadRustPcacheReadCallbacks* cb, int64_t* out_bytes);

/* ---- rad-mem: vram_budget ----------------------------------------------------------------- */
typedef struct RadRustVramBudgetConfigWire {
    int64_t        gpu_headroom_mib;
    int64_t        gpu_memory_mib;
    int64_t        vram_claim;
    const char*    placement;
    int64_t        host_pool_mib;
    int64_t        max_ctx;
    int64_t        max_seqs;
    bool           kv_streams;
    int64_t        kv_host_tokens;
    const int32_t* devices;
    size_t         n_devices;
    const int32_t* card_headroom_keys;
    const int64_t* card_headroom_vals;
    size_t         n_card_headroom;
    bool           kld;
    int64_t        vram_weights_mib;
    int64_t        vram_kv_mib;
} RadRustVramBudgetConfigWire;

typedef struct RadRustVramBudgetOut {
    int64_t capacity;
    int64_t already_held;
    int64_t headroom;
    int64_t arena;
    int64_t staging;
    int64_t drift;
    int64_t queues;
    int64_t prefetch;
    int32_t n_queues;
    int64_t queue_bytes;
    int64_t claimable;
    int64_t statics;
    int64_t elastic;
    int64_t expert_floor;
    bool    lends;
    int64_t kv_ceiling;
    int64_t expert_ceiling;
    int64_t kv_fixed;
    int64_t experts;
    int64_t kv;
    int64_t unusable;
    int64_t stage;
    bool    stage_per_rank;
    int64_t weights;
    bool    unified;
    int64_t host_pinned;
} RadRustVramBudgetOut;

int64_t rad_rust_vram_budget_headroom_mib(const RadRustVramBudgetConfigWire* cfg, size_t rank);
int64_t rad_rust_vram_budget_rank_spare_mib(const RadRustVramBudgetConfigWire* cfg,
                                            const RadRustVramFacts* per_rank, size_t n_ranks,
                                            size_t rank);
int32_t rad_rust_vram_budget_resolve(RadRustVramBudgetConfigWire* cfg,
                                     const RadRustVramFacts* per_rank, size_t n_ranks, bool log,
                                     RadRustVramBudgetOut* out_budget, bool* out_derived_headroom,
                                     void (*report_cb)(void*, const uint8_t*, size_t),
                                     void* report_ctx,
                                     void (*log_cb)(void*, int32_t, const uint8_t*, size_t),
                                     void* log_ctx);
bool    rad_rust_vram_budget_host_pool_split(const int64_t* overflow_mib, size_t n,
                                             int64_t total_host_mib, int64_t* out_mib);
int64_t rad_rust_vram_budget_host_pool_headroom(const int64_t* overflow_mib,
                                                const int64_t* donor_cap_mib, size_t n,
                                                int64_t total_host_mib, int64_t* host_mib);

#ifdef __cplusplus
}
#endif
