//! rad-diag crate: `/proc` and `/sys` hardware/host fact collection and diagnostic checks.
#![allow(non_camel_case_types)]

pub mod checks;
pub mod sysinfo;

pub use checks::{check, check_facts, incompatible, unsupported_banner, Finding, FindingLevel, RunFacts};
pub use sysinfo::{
    collect, dpm_range, facts_to_json, is_bdf, link_gts, link_text, probe_process,
    rad_rust_diag_collect_json, rad_rust_diag_dpm_range, rad_rust_diag_link_gts, sample_cards,
    watts_text, CardFacts, CardSample, Facts, HostFacts, PciHop, K_BUSY_PERCENT,
};
