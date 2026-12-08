#pragma once

#include "rad_rust_ffi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef RAD_RUST_STR_SLICE_DEFINED
#define RAD_RUST_STR_SLICE_DEFINED
typedef struct RadRustStrSlice {
    const uint8_t* ptr;
    size_t         len;
} RadRustStrSlice;
#endif

typedef struct RadRustFleetCardRoom {
    int32_t card;
    int64_t free;
} RadRustFleetCardRoom;

typedef struct RadRustFleetResident {
    size_t         id;
    const int32_t* cards;
    const int64_t* charges;
    size_t         n_cards;
    const size_t*  members;
    size_t         n_members;
    int64_t        charge;
    int32_t        priority;
    bool           pin;
    bool           keep;
    bool           busy;
    bool           parked;
    double         idle_s;
    double         restore_s;
} RadRustFleetResident;

typedef struct RadRustFleetModelStartCfg {
    RadRustStrSlice name;
    const int32_t*  cards;
    size_t          n_cards;
    int32_t         tp;
    double          flex_kv_weight;
    int32_t         park_vram;
} RadRustFleetModelStartCfg;

typedef struct RadRustFleetArchCard {
    int32_t         card;
    RadRustStrSlice arch;
} RadRustFleetArchCard;

typedef struct RadRustFleetPassSnap {
    bool           is_self;
    int32_t        op;
    bool           starting;
    bool           waiting;
    bool           swap_held;
    const int32_t* cards;
    size_t         n_cards;
} RadRustFleetPassSnap;

typedef struct RadRustFleetResvSnap {
    bool           is_self;
    int64_t        claim;
    bool           starting;
    const int32_t* cards;
    size_t         n_cards;
} RadRustFleetResvSnap;

typedef struct RadRustFleetDescribeSnap {
    int32_t         priority;
    bool            pinned;
    int32_t         tp;
    bool            resident;
    bool            parked;
    bool            has_engine;
    bool            in_place;
    const int32_t*  cards;
    size_t          n_cards;
    int64_t         charge;
    int64_t         most_out;
    int64_t         flex_bytes;
    int64_t         expert_flex_bytes;
    const int32_t*  by_card_ids;
    const int64_t*  by_card_bytes;
    size_t          n_by_card;
    int64_t         parks;
    int64_t         restores;
    double          park_s;
    double          restore_s;
    int64_t         loads;
    int64_t         unloads;
    double          load_s;
    int64_t         ttl_ms;
    RadRustStrSlice error;
} RadRustFleetDescribeSnap;

typedef struct RadRustFleetPlacementSnap {
    RadRustStrSlice        file;
    const RadRustStrSlice* aliases;
    size_t                 n_aliases;
    int32_t                op;
    bool                   waiting;
    bool                   waiting_host;
    bool                   in_place;
    bool                   warm;
    int64_t                charge;
    bool                   has_engine;
    int64_t                host_bytes;
    int64_t                host_pinned_bytes;
    int64_t                max_in_flight;
    int64_t                max_num_seqs;
    bool                   parked;
    int64_t                drive_bytes;
    int32_t                park_ram;
    int32_t                park_restore;
    int32_t                park_vram;
} RadRustFleetPlacementSnap;

typedef struct RadRustFleetWaitAct {
    RadRustStrSlice name;
    const uint64_t* wait_le;
    size_t          n_wait_le;
    uint64_t        waits;
    double          wait_s;
} RadRustFleetWaitAct;

typedef struct RadRustFleetModelMetric {
    RadRustStrSlice name;
    bool            resident;
    bool            parked;
    double          restore_s;
    int64_t         loads;
    int64_t         unloads;
    int64_t         parks;
    int64_t         failures;
    double          load_s;
    int64_t         charge;
    int64_t         most_out;
} RadRustFleetModelMetric;

typedef struct RadRustFleetStatusModel {
    RadRustStrSlice           id;
    RadRustStrSlice           state;
    int64_t                   in_flight;
    int64_t                   waiting;
    RadRustStrSlice           capabilities;
    RadRustFleetDescribeSnap  describe;
    RadRustFleetPlacementSnap placement;
    const RadRustStrSlice*    adapters;
    const int64_t*            adapter_leases;
    size_t                    n_adapters;
} RadRustFleetStatusModel;

typedef struct RadRustFleetStatusCard {
    int32_t         card;
    bool            known;
    int64_t         vram_free;
    int64_t         vram_bytes;
    RadRustStrSlice name;
    int32_t         queues_open;
    int32_t         queues_idle;
    RadRustStrSlice bdf;
} RadRustFleetStatusCard;

typedef struct RadRustFleetStatusGroup {
    RadRustStrSlice        name;
    bool                   is_together;
    const RadRustStrSlice* members;
    size_t                 n_members;
} RadRustFleetStatusGroup;

typedef void (*RadRustFleetBytesCb)(void*, const uint8_t*, size_t);

void    rad_rust_fleet_card_telemetry_json(const uint8_t* bdf_p, size_t bdf_n,
                                           RadRustFleetBytesCb cb, void* ctx);
void    rad_rust_fleet_meminfo(int64_t* mem_total, int64_t* mem_avail);
int64_t rad_rust_fleet_host_available(int64_t cgroup_least_room);
int64_t rad_rust_fleet_host_budget(int64_t explicit_mib, int64_t phys_bytes,
                                   int64_t cgroup_least_room);
int64_t rad_rust_fleet_source_bytes(const uint8_t* path_p, size_t path_n);
int64_t rad_rust_fleet_first_guess(int64_t last_claim, bool has_gpu_mem_mib, int64_t gpu_mem_mib,
                                   const uint8_t* model_path_p, size_t model_path_n, int32_t tp);
void    rad_rust_fleet_sweep_stale_files(const RadRustStrSlice* dirs, size_t n_dirs);
void    rad_rust_fleet_unsupported(const RadRustFleetModelStartCfg* models, size_t n_models,
                                   RadRustFleetBytesCb cb, void* ctx);
size_t  rad_rust_fleet_startup_queue_cards(const int32_t* all_cards, size_t n_all,
                                           const int32_t* auto_cards, size_t n_auto,
                                           const int32_t* pinned_cards, size_t n_pinned,
                                           int32_t* out_cards, size_t out_cap);
void    rad_rust_fleet_group_by_arch(const int32_t* cards, size_t n_cards,
                                     const RadRustFleetArchCard* arches, size_t n_arches,
                                     void (*cb)(void*, const int32_t*, size_t), void* ctx);
int32_t rad_rust_fleet_validate_models_cards(const int32_t* cards, size_t n_cards,
                                             const int32_t* default_cards, size_t n_default,
                                             const RadRustFleetArchCard* arches, size_t n_arches,
                                             const int32_t* headroom_cards, size_t n_headroom,
                                             const RadRustFleetModelStartCfg* models,
                                             size_t n_models, bool is_reload,
                                             RadRustFleetBytesCb err_cb, void* err_ctx);
int32_t rad_rust_fleet_reopen_queues_count(int32_t queue_reserve, int32_t open, int32_t idle,
                                           int64_t room);
bool    rad_rust_fleet_in_quantum(bool parked, bool resident, bool has_engine, bool pinned,
                                  int64_t bg_jobs, int64_t leases, int64_t waiting,
                                  double restore_s, double load_s, uint64_t on_ns, uint64_t now);
bool    rad_rust_fleet_swap_held(bool in_q, int64_t swap_hold_ms, bool has_waiter, bool parked,
                                 bool resident, bool has_engine, bool pinned, int64_t leases,
                                 int64_t waiting, uint64_t wait_since_ns, uint64_t now);
int32_t rad_rust_fleet_passing_on(const RadRustFleetPassSnap* models, size_t n_models,
                                  const RadRustFleetResvSnap* resvs, size_t n_resvs,
                                  const int32_t* need_cards, size_t n_need);
int64_t rad_rust_fleet_headroom_on(bool has_override, int64_t override_mib, int64_t base_headroom,
                                   bool integrated, int64_t mem_total);
int64_t rad_rust_fleet_host_room(int64_t host_budget, int64_t host_held, int64_t host_avail,
                                 int64_t host_reserve);
int64_t rad_rust_fleet_flex_room(int32_t loads_in_flight, bool any_waiting,
                                 const int64_t* avail_per_card, size_t n_cards);
bool    rad_rust_fleet_park_should_unload(int64_t asked, int64_t uncopied, int64_t dev_b,
                                          int64_t host_room, bool has_disk_tier, double load_s,
                                          double trip_s, int64_t whole, bool want_empty,
                                          int64_t* out_copy, int64_t* out_to_disk,
                                          RadRustFleetBytesCb why_cb, void* why_ctx);
bool    rad_rust_fleet_choose_cards(const int32_t* may_cards, size_t n_may,
                                    const RadRustFleetArchCard* arches, size_t n_arches, int32_t tp,
                                    bool use_broker, const RadRustFleetCardRoom* rooms,
                                    size_t n_rooms, const RadRustFleetResident* residents,
                                    size_t n_res, const size_t* forced, size_t n_forced,
                                    const int32_t* last_cards, size_t n_last, int64_t guess,
                                    int32_t priority, int32_t* out_cards, size_t out_cap,
                                    size_t* out_len, RadRustFleetBytesCb why_cb, void* why_ctx);
size_t  rad_rust_fleet_warm_order(const int32_t* priorities, const bool* eligible, size_t n,
                                  size_t* out_indices, size_t out_cap);
ptrdiff_t rad_rust_fleet_pick_fill(const bool* eligible, const int32_t* priorities,
                                   const uint64_t* last_used_ns, size_t n);
ptrdiff_t rad_rust_fleet_pick_xflex_victim(const bool* eligible, const double* idle_s,
                                           const double* back_s, size_t n);
void    rad_rust_fleet_sort_host_cands(size_t* indices, const int64_t* pinned,
                                       const uint64_t* last_used_ns, size_t n);
void    rad_rust_fleet_sort_reclaim_flex(size_t* indices, const int32_t* priorities,
                                         const int32_t* leases, size_t n);
void    rad_rust_fleet_describe_json(const RadRustFleetDescribeSnap* snap, bool found,
                                     RadRustFleetBytesCb cb, void* ctx);
void    rad_rust_fleet_placement_json(const RadRustFleetPlacementSnap* snap, bool found,
                                      RadRustFleetBytesCb cb, void* ctx);
void    rad_rust_fleet_status_json(RadRustStrSlice version, double uptime_s,
                                   const RadRustFleetStatusModel* models, size_t n_models,
                                   const RadRustFleetStatusCard* cards, size_t n_cards,
                                   const RadRustFleetStatusGroup* groups, size_t n_groups,
                                   int64_t host_budget, int64_t copies_bytes, int64_t held_bytes,
                                   RadRustStrSlice disk_tier, size_t warm_queued,
                                   RadRustStrSlice warm_loading, int64_t drive_only_bytes,
                                   RadRustFleetBytesCb cb, void* ctx);
void    rad_rust_fleet_metrics_prom(const RadRustFleetWaitAct* acts, size_t n_acts,
                                    const double* wait_le, size_t n_wait_le,
                                    const RadRustFleetModelMetric* models, size_t n_models,
                                    RadRustFleetBytesCb cb, void* ctx);
int32_t rad_rust_fleet_parse_max_in_flight(const uint8_t* body_p, size_t body_n, int64_t ceiling,
                                           int64_t* out_want, RadRustFleetBytesCb err_cb,
                                           void* err_ctx);

#ifdef __cplusplus
}
#endif
