//! rad-mem crate: VRAM budget arithmetic, host slot bitmap allocator, pool reservation
//! tracker, parcel interval slicing, prefix block hashing, checkpoint retention policies,
//! and pcache wire format.
#![allow(non_camel_case_types)]

pub mod hostarena;
pub mod parcel;
pub mod pools;
pub mod prefix;
pub mod prefix_file;
pub mod vram_budget;

pub use hostarena::{
    rad_rust_host_arena_bitmap_alloc_run, rad_rust_host_arena_bitmap_cap_slots,
    rad_rust_host_arena_bitmap_free, rad_rust_host_arena_bitmap_free_slot,
    rad_rust_host_arena_bitmap_full, rad_rust_host_arena_bitmap_is_used,
    rad_rust_host_arena_bitmap_new, rad_rust_host_arena_bitmap_used, HostArenaBitmap,
};
pub use parcel::{
    conv_align_parts, conv_effective_parts, conv_slice_spans, parcel_intersect_intervals,
    rad_rust_parcel_intersect_intervals, snap_effective_offs, snap_slice_spans, ParcelSliceSpan,
    ParcelSnapSpan, SnapGroup, RAD_KV_CONV, RAD_KV_FULL, RAD_KV_LINEAR, RAD_KV_RING,
    RAD_KV_WINDOW,
};
pub use pools::{
    align_up, rad_rust_pool_tracker_avail, rad_rust_pool_tracker_bytes,
    rad_rust_pool_tracker_free, rad_rust_pool_tracker_new, rad_rust_pool_tracker_ok,
    rad_rust_pool_tracker_reserve, rad_rust_pool_tracker_used, PoolAllocatorTracker, Reservation,
    Shortfall,
};
pub use prefix::{
    chain_block_hash, checkpoint_policy_held, checkpoint_policy_held_sim,
    rad_rust_chain_block_hash, rad_rust_ckpt_policy_held, rad_rust_ckpt_policy_select, BlockHash,
    CheckpointPolicy, GeometricBackoff, KeepAll, KeepTipOnly, MMContentKey,
    RAD_CKPT_POLICY_GEOMETRIC_BACKOFF, RAD_CKPT_POLICY_KEEP_ALL, RAD_CKPT_POLICY_TIP_ONLY,
};
pub use prefix_file::{
    age_of, decode_pcache, encode_pcache, pcache_file_id, rad_rust_pcache_sum64,
    read_pcache_file, stamp_of, sum64, write_pcache_file, PcacheEntry, PcacheFile,
    PcacheFileStats, PcacheSession, PcacheSnapshot, K_RESTORED_ID, PCACHE_SUM_PRIME,
    PCACHE_SUM_SEED,
};
pub use vram_budget::{
    paged_share, rad_rust_vram_budget_need, rad_rust_vram_budget_rank_split,
    rad_rust_vram_budget_rank_stage, rad_rust_vram_budget_stage_buffer, resolve, stage_buffer,
    to_mib, to_mib_up, vram_budget_headroom_mib, vram_budget_host_pool_headroom,
    vram_budget_host_pool_split, vram_budget_need, vram_budget_rank_spare_mib,
    vram_budget_rank_split, vram_budget_rank_stage, vram_budget_resolve, vram_budget_trial,
    RankSplit, RankStage, VramBudget, VramBudgetConfig, VramFacts, DRIVER_DRIFT, MIB,
    RAD_ALIGN_UNIT,
};
