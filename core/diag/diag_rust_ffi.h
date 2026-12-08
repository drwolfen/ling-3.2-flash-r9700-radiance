#pragma once

#include "rad_rust_ffi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RadRustDiagStr {
    const uint8_t* ptr;
    size_t         len;
} RadRustDiagStr;

typedef struct RadRustDiagPciHop {
    RadRustDiagStr bdf;
    RadRustDiagStr cur_speed;
    RadRustDiagStr max_speed;
    int32_t        cur_width;
    int32_t        max_width;
} RadRustDiagPciHop;

typedef struct RadRustDiagCardFacts {
    RadRustDiagStr           bdf;
    RadRustDiagStr           vendor;
    RadRustDiagStr           pci_device;
    RadRustDiagStr           driver;
    RadRustDiagStr           drm;
    RadRustDiagStr           gfx;
    int32_t                  simd;
    int32_t                  numa_node;
    int64_t                  vram_total;
    int64_t                  vram_visible;
    int32_t                  busy_percent;
    RadRustDiagStr           runtime_status;
    RadRustDiagStr           runtime_control;
    RadRustDiagStr           iommu_type;
    const RadRustDiagPciHop* chain;
    size_t                   chain_len;
    const RadRustDiagStr*    dpm_pcie;
    size_t                   dpm_pcie_len;
    int32_t                  dpm_pcie_cur;
    RadRustDiagStr           sclk;
    RadRustDiagStr           mclk;
    int64_t                  power_cap_uw;
    int64_t                  power_cap_default_uw;
    int64_t                  power_cap_max_uw;
    RadRustDiagStr           vddgfx_offset;
    bool                     integrated;
    RadRustDiagStr           name;
    int32_t                  rank;
    int32_t                  device;
    RadRustDiagStr           dma;
} RadRustDiagCardFacts;

typedef struct RadRustDiagHostFacts {
    RadRustDiagStr cpu_model;
    int32_t        cores;
    int32_t        threads;
    int64_t        mem_total;
    int64_t        mem_available;
    int64_t        swap_total;
    int64_t        swap_free;
    RadRustDiagStr kernel;
    RadRustDiagStr distro;
    RadRustDiagStr container;
    int64_t        cgroup_mem_limit;
    int64_t        memlock_soft;
    RadRustDiagStr thp_enabled;
    RadRustDiagStr thp_defrag;
    RadRustDiagStr thp_shmem;
    RadRustDiagStr iommu;
    RadRustDiagStr iommu_why;
    RadRustDiagStr cmdline;
    int64_t        ttm_pages_limit;
    int64_t        page_size;
    int32_t        cwsr_enable;
    RadRustDiagStr io_uring;
    RadRustDiagStr cpu_governor;
    RadRustDiagStr cpu_epp;
    RadRustDiagStr cpu_driver;
    RadRustDiagStr runtime;
    RadRustDiagStr media;
} RadRustDiagHostFacts;

typedef struct RadRustDiagFacts {
    RadRustDiagHostFacts        host;
    const RadRustDiagCardFacts* cards;
    size_t                      cards_len;
} RadRustDiagFacts;

typedef struct RadRustDiagCardSample {
    RadRustDiagStr bdf;
    int64_t        edge_mc;
    int64_t        junction_mc;
    int64_t        mem_mc;
    int64_t        power_uw;
    RadRustDiagStr perf_level;
    RadRustDiagStr sclk_cur;
    RadRustDiagStr mclk_cur;
    int32_t        busy_percent;
} RadRustDiagCardSample;

typedef struct RadRustDiagRunFacts {
    RadRustDiagStr        version;
    bool                  device_build;
    int32_t               tp;
    bool                  host_backend;
    bool                  failed;
    int32_t               p2p;
    bool                  p2p_forced_off;
    RadRustDiagStr        p2p_blocked;
    const RadRustDiagStr* ignored;
    size_t                ignored_len;
    bool                  tp_wire_lossy;
    int64_t               tp_wire_min_kb;
    bool                  prefix_cache;
    RadRustDiagStr        prefix_cache_off_why;
    int64_t               host_pool_mib;
    int64_t               pinned_bytes;
    int64_t               host_weight_bytes;
    int64_t               file_weight_bytes;
    int64_t               locked_bytes;
    RadRustDiagStr        ngram_placement;
    bool                  reference_kernels;
    bool                  profile_ops;
    bool                  deterministic;
    bool                  unsupported;
    bool                  all_options;
    const RadRustDiagStr* environment;
    size_t                environment_len;
} RadRustDiagRunFacts;

typedef struct RadRustDiagFinding {
    int32_t        level;
    RadRustDiagStr id;
    RadRustDiagStr what;
    RadRustDiagStr why;
    RadRustDiagStr fix;
} RadRustDiagFinding;

/* rad-diag: sysinfo */
size_t rad_rust_diag_collect_json(const char* root, char* out, size_t cap);
size_t rad_rust_diag_link_text(RadRustDiagStr speed, int32_t width, char* out, size_t cap);
size_t rad_rust_diag_watts_text(int64_t uw, char* out, size_t cap);
void   rad_rust_diag_collect(RadRustDiagStr root, const RadRustDiagStr* managed,
                             ptrdiff_t managed_len,
                             void (*cb)(void*, const RadRustDiagFacts*), void* ctx);
void   rad_rust_diag_sample_cards(RadRustDiagStr root, const RadRustDiagStr* bdfs,
                                  size_t bdfs_len,
                                  void (*cb)(void*, const RadRustDiagCardSample*, size_t),
                                  void* ctx);
void   rad_rust_diag_probe_process(void (*cb)(void*, int64_t, RadRustDiagStr), void* ctx);

/* rad-diag: checks */
void rad_rust_diag_incompatible(const RadRustDiagFacts* facts,
                                void (*cb)(void*, const RadRustDiagFinding*, size_t), void* ctx);
void rad_rust_diag_check(const RadRustDiagFacts* facts, const RadRustDiagRunFacts* run,
                         void (*cb)(void*, const RadRustDiagFinding*, size_t), void* ctx);
void rad_rust_diag_unsupported_banner(void (*cb)(void*, const RadRustDiagStr*, size_t), void* ctx);

/* rad-diag: diagnose */
typedef struct RadRustDiagStepRecord {
    int64_t step;
    int32_t phase;
    int32_t n_seq;
    int32_t prefill_tok;
    int32_t decode_tok;
    int64_t ns;
    int64_t end_ns;
} RadRustDiagStepRecord;

typedef struct RadRustDiagQuantiles {
    int64_t n;
    double  min, p50, p90, p99, max, mean;
} RadRustDiagQuantiles;

typedef struct RadRustDiagSchedCounters {
    int64_t steps;
    int64_t steps_decode;
    int64_t steps_prefill;
    int64_t steps_mixed;
    int64_t steps_ahead;
    int64_t decode_rows_unspeculated;
    int64_t preemptions;
    int64_t prefill_tokens;
    int64_t decode_tokens;
    int64_t step_ns_decode;
    int64_t draft_tokens;
    int64_t draft_accepted;
    int32_t draft_depth_seen;
    int32_t pad_;
    int64_t draft_pos_reached[64];
    int64_t draft_pos_accepted[64];
} RadRustDiagSchedCounters;

typedef struct RadRustDiagRequestTiming {
    int64_t        start_ns;
    int64_t        admitted_ns;
    int64_t        first_ns;
    int64_t        last_ns;
    int64_t        tokens;
    int32_t        prompt;
    int32_t        cached;
    int64_t        drafted;
    int64_t        accepted;
    bool           ok;
    bool           stopped;
    const int32_t* output;
    size_t         output_len;
} RadRustDiagRequestTiming;

typedef struct RadRustDiagPhaseInput {
    RadRustDiagStr                  name;
    int32_t                         kind;
    int32_t                         streams;
    int64_t                         wall_ns;
    RadRustDiagSchedCounters        before;
    RadRustDiagSchedCounters        after;
    const RadRustDiagStepRecord*    steps;
    size_t                          steps_len;
    uint64_t                        steps_lost;
    const RadRustDiagRequestTiming* requests;
    size_t                          requests_len;
    RadRustDiagStr                  cards_json;
} RadRustDiagPhaseInput;

typedef void (*RadRustDiagBytesCb)(void*, const uint8_t*, size_t);
typedef void (*RadRustDiagCorpusCb)(void*, const uint8_t*, size_t, const uint8_t*, size_t, int32_t);

uint64_t rad_rust_diag_step_ring_copy_since(const RadRustDiagStepRecord* buf, size_t cap,
                                            uint64_t total_pushed, uint64_t from,
                                            void (*cb)(void*, const RadRustDiagStepRecord*, size_t),
                                            void* ctx);
void   rad_rust_diag_quantiles(const double* v, size_t len, RadRustDiagQuantiles* out);
void   rad_rust_diag_quantiles_json(const RadRustDiagQuantiles* q, RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_slow_steps(const RadRustDiagStepRecord* steps, size_t len, int32_t phase,
                                RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_pool_draft_positions(const RadRustDiagStr* runs_json, size_t len,
                                          RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_phase_report(const RadRustDiagPhaseInput* inp, RadRustDiagBytesCb cb,
                                  void* ctx);
void   rad_rust_diag_summarize_runs(const RadRustDiagStr* runs_json, size_t len,
                                    RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_summarize_paths(const RadRustDiagStr* runs_json, size_t runs_len,
                                     const RadRustDiagStr* paths, size_t paths_len,
                                     RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_interference_report(const RadRustDiagStepRecord* steps, size_t len,
                                         int64_t from_ns, int64_t to_ns, RadRustDiagBytesCb cb,
                                         void* ctx);
size_t rad_rust_diag_workload_fingerprint(RadRustDiagStr dumped, char* out, size_t cap);
void   rad_rust_diag_card_samples_json(const RadRustDiagCardSample* samples, size_t len,
                                       RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_conditions_report(const RadRustDiagFacts* facts,
                                       const RadRustDiagRunFacts* run,
                                       const RadRustDiagFinding* findings, size_t findings_len,
                                       RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_conditions_differences(RadRustDiagStr now_json, RadRustDiagStr base_json,
                                            RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_stability_report(RadRustDiagStr rep_json, double max_spread_pct,
                                        RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_thermal_report(RadRustDiagStr rep_json, RadRustDiagBytesCb cb, void* ctx);
int32_t rad_rust_diag_compare_outputs(RadRustDiagStr now_json, RadRustDiagStr base_json,
                                      RadRustDiagBytesCb out_cb, RadRustDiagBytesCb why_cb,
                                      void* ctx);
void   rad_rust_diag_synthetic_document(int64_t chars, uint32_t salt, RadRustDiagBytesCb cb,
                                        void* ctx);
void   rad_rust_diag_decode_prompt(int32_t stream, RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_builtin_corpus(RadRustDiagCorpusCb cb, void* ctx);
int32_t rad_rust_diag_load_corpus(RadRustDiagStr path, RadRustDiagCorpusCb entry_cb,
                                  RadRustDiagBytesCb why_cb, void* ctx);
void   rad_rust_diag_salt_messages(RadRustDiagStr messages_json, RadRustDiagStr tag,
                                   RadRustDiagBytesCb cb, void* ctx);
void   rad_rust_diag_env_allowlist(const char* const* env,
                                   void (*cb)(void*, const RadRustDiagStr*, size_t), void* ctx);
void   rad_rust_diag_engine_report(RadRustDiagStr server_info_json, RadRustDiagBytesCb cb,
                                   void* ctx);
void   rad_rust_diag_render_markdown(RadRustDiagStr rep_json, RadRustDiagBytesCb cb, void* ctx);

#ifdef __cplusplus
}
#endif
