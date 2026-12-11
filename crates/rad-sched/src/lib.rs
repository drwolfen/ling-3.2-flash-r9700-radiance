//! rad-sched crate: scheduler speculative drafting, n-gram/suffix indexing, step cost modeling,
//! lookup verification gating, and per-step metadata derivation.
#![allow(non_camel_case_types)]

pub mod derive;
pub mod draft;
pub mod lookup;
pub mod ngram;
pub mod step_cost;
pub mod suffix;

pub use derive::{
    chunk_walk_bounds, chunk_walk_seq, conv_state_index, rad_rust_derive_chunk_walk_bounds,
    rad_rust_derive_chunk_walk_seq, rad_rust_derive_conv_state_index,
    rad_rust_derive_seq_start_index, seq_start_index,
};
pub use draft::{DraftAdapt, DraftController, DraftParams, RAD_SCHED_MAX_SPEC};
pub use lookup::{LookupGate, LookupSeq};
pub use ngram::{
    rad_rust_ngram_bytes, rad_rust_ngram_entries, rad_rust_ngram_find_suffix,
    rad_rust_ngram_free, rad_rust_ngram_indexed, rad_rust_ngram_new, rad_rust_ngram_owner,
    rad_rust_ngram_propose, rad_rust_ngram_reset, NgramIndex, TokenSeq,
};
pub use step_cost::{
    rad_rust_step_cost_cost, rad_rust_step_cost_free, rad_rust_step_cost_new,
    rad_rust_step_cost_reset, rad_rust_step_cost_sample, rad_rust_step_cost_samples, StepCost,
};
pub use suffix::{
    rad_rust_suffix_bytes, rad_rust_suffix_free, rad_rust_suffix_gate_burst_max,
    rad_rust_suffix_gate_cooling, rad_rust_suffix_gate_observe,
    rad_rust_suffix_gate_observe_head, rad_rust_suffix_gate_should_preempt, rad_rust_suffix_indexed,
    rad_rust_suffix_new, rad_rust_suffix_owner, rad_rust_suffix_propose, rad_rust_suffix_reset,
    SuffixGate, SuffixIndex, SuffixOut,
};
