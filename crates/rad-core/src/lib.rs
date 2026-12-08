//! rad-core crate: foundational error codes, CPU ISA dispatch, NUMA memory/affinity,
//! persistent row worker pool, stall diagnostics, and core utilities.
#![allow(non_camel_case_types)]

pub mod config;
pub mod error;
pub mod isa;
pub mod numa;
pub mod rowpool;
pub mod stallwatch;
pub mod util;

pub use error::*;
pub use isa::{active_level, detect_level, force_level, level_name, CpuLevel};
pub use numa::{
    env_numa_node, mmap_huge_locked, munmap_huge_locked, pin_thread_numa_node,
    ple_numa_thp_enabled,
};
pub use rowpool::{
    rad_rust_row_pool_run, rad_rust_row_pool_workers, row_pool_run, row_pool_workers,
};
pub use stallwatch::{
    kfd_ioctl_name, rad_rust_stall_decode_syscall, rad_rust_stall_describe_thread,
    stall_decode_syscall, stall_describe_thread, stall_module_offset,
};
pub use util::{ascii_lower, fnv1a64, fnv1a64_cont, humanb, log_sanitize, mono_ns};
