//! rad-diag crate: `/proc` and `/sys` hardware/host fact collection and diagnostic checks.
#![allow(non_camel_case_types)]

pub mod checks;
pub mod diagnose;
pub mod sysinfo;

pub use checks::{
    check, check_facts, incompatible, rad_rust_diag_check, rad_rust_diag_incompatible,
    rad_rust_diag_unsupported_banner, unsupported_banner, Finding, FindingLevel,
    RadRustDiagFinding, RadRustDiagRunFacts, RunFacts,
};
pub use diagnose::{
    builtin_corpus, card_samples_json, compare_outputs, conditions_differences, conditions_report,
    decode_prompt, engine_report, env_allowlist_from_iter, interference_report, load_corpus,
    phase_report, pool_draft_positions, quantiles, quantiles_to_json,
    rad_rust_diag_builtin_corpus, rad_rust_diag_card_samples_json, rad_rust_diag_compare_outputs,
    rad_rust_diag_conditions_differences, rad_rust_diag_conditions_report,
    rad_rust_diag_decode_prompt, rad_rust_diag_engine_report, rad_rust_diag_env_allowlist,
    rad_rust_diag_interference_report, rad_rust_diag_load_corpus, rad_rust_diag_phase_report,
    rad_rust_diag_pool_draft_positions, rad_rust_diag_quantiles, rad_rust_diag_quantiles_json,
    rad_rust_diag_render_markdown, rad_rust_diag_salt_messages, rad_rust_diag_slow_steps,
    rad_rust_diag_stability_report, rad_rust_diag_step_ring_copy_since,
    rad_rust_diag_summarize_paths, rad_rust_diag_summarize_runs, rad_rust_diag_synthetic_document,
    rad_rust_diag_thermal_report, rad_rust_diag_workload_fingerprint, render_markdown,
    salt_messages, slow_steps, stability_report, step_ring_copy_since, summarize_paths,
    summarize_runs, synthetic_document, thermal_report, workload_fingerprint,
    workload_fingerprint_bytes, CorpusEntry, JsonParseErr, JsonVal, PhaseInput,
    RadRustDiagBytesCb, RadRustDiagCorpusCb, RadRustDiagPhaseInput, RadRustDiagQuantiles,
    RadRustDiagRequestTiming, RadRustDiagSchedCounters, RadRustDiagStepRecord, RequestTiming,
    K_MAX_SPREAD_PCT, K_MAX_START_TEMP_SPREAD_C, RAD_METRICS_MAX_SPEC, RAD_PHASE_DECODE,
    RAD_PHASE_MIXED, RAD_PHASE_PREFILL,
};
pub use sysinfo::{
    collect, dpm_range, facts_to_json, is_bdf, link_gts, link_text, probe_process,
    rad_rust_diag_collect, rad_rust_diag_collect_json, rad_rust_diag_dpm_range,
    rad_rust_diag_link_gts, rad_rust_diag_link_text, rad_rust_diag_probe_process,
    rad_rust_diag_sample_cards, rad_rust_diag_watts_text, sample_cards, watts_text, CardFacts,
    CardSample, Facts, HostFacts, PciHop, RadRustDiagCardFacts, RadRustDiagCardSample,
    RadRustDiagFacts, RadRustDiagHostFacts, RadRustDiagPciHop, RadRustDiagStr, K_BUSY_PERCENT,
};
