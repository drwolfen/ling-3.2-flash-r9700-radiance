//! VRAM budget arithmetic matching `core/mem/vram_budget.h` and `vram_budget.cpp`.

use std::collections::BTreeMap;

use rad_core::{humanb, RAD_E_INVAL, RAD_E_NOMEM, RAD_OK};

pub const MIB: i64 = 1024 * 1024;
/// Driver holding drift (`kDriverDrift` in `vram_budget.cpp`).
pub const DRIVER_DRIFT: i64 = 16 * MIB;
/// Staging buffer alignment (`RAD_ALIGN_UNIT` in `abi/rad_format.h`).
pub const RAD_ALIGN_UNIT: i64 = 4096;

/// Rounds down to whole MiB.
#[inline]
pub fn to_mib(bytes: i64) -> i64 {
    if bytes > 0 {
        bytes / MIB
    } else {
        0
    }
}

/// Rounds up to whole MiB.
#[inline]
pub fn to_mib_up(bytes: i64) -> i64 {
    if bytes > 0 {
        (bytes + MIB - 1) / MIB
    } else {
        0
    }
}

/// One rank's card and program measurements (`rad::VramFacts`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramFacts {
    pub capacity: i64,
    pub free: i64,
    pub arena: i64,
    pub staging: i64,
    pub n_queues: i32,
    pub queue_bytes: i64,
    pub queue_scratch: i64,
    pub prefetch: i64,
    pub kv_ceiling: i64,
    pub kv_fixed: i64,
    pub statics: i64,
    pub experts: i64,
    pub expert_layer_max: i64,
    pub expert_floor: i64,
    pub kv_one: i64,
    pub lends: bool,
    pub held_out: i64,
    pub host_reserve: i64,
    pub unified: bool,
    pub host_pinned: i64,
}

/// Resolved VRAM split in bytes (`rad::VramBudget`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VramBudget {
    pub capacity: i64,
    pub already_held: i64,
    pub headroom: i64,
    pub arena: i64,
    pub staging: i64,
    pub drift: i64,
    pub queues: i64,
    pub prefetch: i64,
    pub n_queues: i32,
    pub queue_bytes: i64,
    pub claimable: i64,
    pub statics: i64,
    pub elastic: i64,
    pub expert_floor: i64,
    pub lends: bool,
    pub kv_ceiling: i64,
    pub expert_ceiling: i64,
    pub kv_fixed: i64,
    pub experts: i64,
    pub kv: i64,
    pub unusable: i64,
    pub stage: i64,
    pub stage_per_rank: bool,
    pub weights: i64,
    pub unified: bool,
    pub host_pinned: i64,
    pub report: String,
}

/// Configuration inputs and outputs for `vram_budget_resolve`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VramBudgetConfig {
    pub gpu_headroom_mib: i64,
    pub gpu_memory_mib: i64,
    pub vram_claim: i64,
    pub placement: String,
    pub host_pool_mib: i64,
    pub max_ctx: i64,
    pub max_seqs: i64,
    pub kv_streams: bool,
    pub kv_host_tokens: i64,
    pub devices: Vec<i32>,
    pub card_headroom_mib: BTreeMap<i32, i64>,
    pub kld: bool,
    pub vram_weights_mib: i64,
    pub vram_kv_mib: i64,
}

/// Re-split result for an uneven world's cheaper rank (`rad::RankSplit`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankSplit {
    pub weights_mib: i64,
    pub kv_mib: i64,
    pub unusable_mib: i64,
    pub resplit: bool,
}

/// Per-rank prefill staging ring result (`rad::RankStage`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankStage {
    pub stage: i64,
    pub weights_mib: i64,
    pub pool_mib: i64,
    pub off_card: i64,
    pub no_room: bool,
}

/// One buffer of the prefill staging ring, `RAD_ALIGN_UNIT`-aligned.
pub fn stage_buffer(off: i64, experts: i64, layer_max: i64) -> i64 {
    if off <= 0 || experts <= 0 || layer_max <= 0 {
        return 0;
    }
    let f = (off as f64) / (experts as f64);
    let raw = (f * (layer_max as f64)).ceil() as i64;
    (raw + RAD_ALIGN_UNIT - 1) / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT
}

/// Fraction of the paged (context) part of the KV ceiling backed by the cache.
pub fn paged_share(b: &VramBudget) -> f64 {
    let ctx = (b.kv_ceiling - b.kv_fixed) as f64;
    if ctx > 0.0 {
        ((b.kv - b.kv_fixed).max(0) as f64) / ctx
    } else {
        0.0
    }
}

/// Reserve in MiB for `rank`, falling back to `cfg.gpu_headroom_mib`.
pub fn vram_budget_headroom_mib(cfg: &VramBudgetConfig, rank: usize) -> i64 {
    if rank < cfg.devices.len() {
        if let Some(&v) = cfg.card_headroom_mib.get(&cfg.devices[rank]) {
            return v.max(0);
        }
    }
    cfg.gpu_headroom_mib.max(0)
}

fn rank_room(cfg: &VramBudgetConfig, f: &VramFacts, rank: usize) -> i64 {
    let configured = vram_budget_headroom_mib(cfg, rank) * MIB;
    f.free - configured.max(f.host_reserve)
}

/// Extra MiB a rank can give its expert weights while preserving reserves and common KV split.
pub fn vram_budget_rank_spare_mib(
    cfg: &VramBudgetConfig,
    per_rank: &[VramFacts],
    rank: usize,
) -> i64 {
    if cfg.vram_claim > 0 || rank >= per_rank.len() {
        return 0;
    }
    let mut named = false;
    for i in 0..per_rank.len().min(cfg.devices.len()) {
        if cfg.card_headroom_mib.contains_key(&cfg.devices[i]) {
            named = true;
            break;
        }
    }
    if !named {
        return 0;
    }
    let mut least = i64::MAX;
    for (i, f) in per_rank.iter().enumerate() {
        least = least.min(rank_room(cfg, f, i));
    }
    ((rank_room(cfg, &per_rank[rank], rank) - least) / MIB).max(0)
}

fn ceiling_budgeted(cfg: &VramBudgetConfig) -> bool {
    cfg.kv_streams
        && cfg.kv_host_tokens > 0
        && cfg.max_ctx > 0
        && cfg.kv_host_tokens < cfg.max_seqs.saturating_mul(cfg.max_ctx)
}

fn ceiling_case(cfg: &VramBudgetConfig) -> String {
    if ceiling_budgeted(cfg) {
        format!(
            "--kv-host-tokens {} shared by {} sequences of up to {} tokens",
            cfg.kv_host_tokens, cfg.max_seqs, cfg.max_ctx
        )
    } else {
        format!(
            "{} sequences all at {} tokens",
            cfg.max_seqs, cfg.max_ctx
        )
    }
}

fn ceiling_sessions(cfg: &VramBudgetConfig) -> f64 {
    if ceiling_budgeted(cfg) {
        (cfg.kv_host_tokens as f64) / (cfg.max_ctx as f64)
    } else {
        cfg.max_seqs as f64
    }
}

/// Core VRAM budget resolution arithmetic matching `resolve()` in `vram_budget.cpp`.
pub fn resolve(
    cfg: &mut VramBudgetConfig,
    per_rank: &[VramFacts],
    out: Option<&mut VramBudget>,
    log: bool,
) -> i32 {
    let mut b = VramBudget::default();
    if per_rank.is_empty() {
        if let Some(o) = out {
            *o = b;
        }
        return RAD_OK;
    }

    b.capacity = per_rank[0].capacity;
    let mut freeb = per_rank[0].free;
    let mut layer_max = 0i64;
    let mut kv_one = 0i64;

    for f in per_rank {
        b.capacity = b.capacity.min(f.capacity);
        freeb = freeb.min(f.free);
        b.arena = b.arena.max(f.arena);
        b.staging = b.staging.max(f.staging);
        b.prefetch = b.prefetch.max(f.prefetch);
        let q_bytes = (f.n_queues as i64) * f.queue_bytes + f.queue_scratch;
        if q_bytes > b.queues {
            b.queues = q_bytes;
            b.n_queues = f.n_queues;
            b.queue_bytes = f.queue_bytes;
        }
        b.kv_ceiling = b.kv_ceiling.max(f.kv_ceiling);
        b.kv_fixed = b.kv_fixed.max(f.kv_fixed);
        b.statics = b.statics.max(f.statics);
        b.expert_ceiling = b.expert_ceiling.max(f.experts);
        layer_max = layer_max.max(f.expert_layer_max);
        b.expert_floor = b.expert_floor.max(f.expert_floor);
        kv_one = kv_one.max(f.kv_one);
    }

    b.lends = per_rank.iter().all(|f| f.lends);

    let g = &per_rank[0];
    let uneven = per_rank.iter().any(|f| {
        f.experts != g.experts
            || f.expert_layer_max != g.expert_layer_max
            || f.expert_floor != g.expert_floor
            || f.statics != g.statics
            || f.kv_ceiling != g.kv_ceiling
            || f.arena != g.arena
    });

    b.unified = per_rank.iter().all(|f| f.unified);
    if b.unified {
        for f in per_rank {
            b.host_pinned = b.host_pinned.max(f.host_pinned);
        }
    } else {
        b.host_pinned = 0;
    }

    let phys_cap = b.capacity;
    let claimed = b.capacity > 0 && cfg.vram_claim > 0;
    if claimed {
        if cfg.vram_claim > freeb {
            b.report = format!(
                "the fleet granted {} of the card, but only {} is free",
                humanb(cfg.vram_claim),
                humanb(freeb)
            );
            if let Some(o) = out {
                *o = b;
            }
            return RAD_E_NOMEM;
        }
        b.capacity = cfg.vram_claim;
        freeb = cfg.vram_claim;
    }

    if !claimed && b.capacity > 0 && cfg.gpu_memory_mib > 0 {
        let cap_mib = b.capacity / MIB;
        if cfg.gpu_memory_mib > cap_mib {
            b.report = format!(
                "--gpu-memory-mib {} is above this card's {} MiB",
                cfg.gpu_memory_mib, cap_mib
            );
            if let Some(o) = out {
                *o = b;
            }
            return RAD_E_INVAL;
        }
        cfg.gpu_headroom_mib = cap_mib - cfg.gpu_memory_mib;
    }

    b.headroom = 0;
    let mut shared = false;
    if !claimed {
        let mut least_room = i64::MAX;
        for (i, f) in per_rank.iter().enumerate() {
            let configured = vram_budget_headroom_mib(cfg, i) * MIB;
            shared = shared || f.host_reserve > configured;
            b.headroom = b.headroom.max(configured.max(f.host_reserve));
            least_room = least_room.min(rank_room(cfg, f, i));
        }
        freeb = least_room + b.headroom;
    }

    if b.capacity <= 0 {
        b.weights = (b.statics + b.expert_ceiling).max(MIB);
        b.kv = b.kv_ceiling.max(MIB);
        cfg.vram_weights_mib = to_mib_up(b.weights);
        cfg.vram_kv_mib = to_mib_up(b.kv);
        if log {
            b.report = format!(
                "the device reports no capacity: weights pool {} (what the planner copies out of \
                 the container), cache {} (every sequence at the full context)",
                humanb(cfg.vram_weights_mib * MIB),
                humanb(cfg.vram_kv_mib * MIB)
            );
        }
        if let Some(o) = out {
            *o = b;
        }
        return RAD_OK;
    }

    let held_out = per_rank.iter().map(|f| f.held_out).max().unwrap_or(0);
    b.already_held = (b.capacity - freeb - held_out).max(0);
    b.drift = DRIVER_DRIFT;
    b.claimable = b.capacity
        - (b.already_held
            + b.drift
            + b.headroom
            + b.arena
            + b.staging
            + b.queues
            + b.prefetch
            + b.host_pinned);

    if b.claimable < 0 {
        let how = if cfg.gpu_memory_mib > 0 {
            "Raise --gpu-memory-mib, lower --max-num-batched-tokens (the arena scales with it), or free the card.\n"
        } else {
            "Lower --gpu-headroom-mib, lower --max-num-batched-tokens (the arena scales with it), or free the card.\n"
        };
        let kld_hint = if cfg.kld {
            "KL mode holds a full-vocabulary logits row for every scored token and lends no pool \
             back: pass --gpu-headroom-mib and --host-pool-mib explicitly, and lower \
             --max-num-batched-tokens (the logits rows scale with it).\n"
        } else {
            ""
        };
        b.report = format!(
            "VRAM does not cover the fixed costs before a single pool is sized:\n\
             \x20 card total         {:>10}\n\
             \x20 already held       {:>10}   (driver context, code objects, anything else on the card)\n\
             \x20 driver drift       {:>10}   (what that moves by after it is read)\n\
             \x20 --gpu-headroom-mib {:>10}\n\
             \x20 activation arena   {:>10}   (buffer plan + kernel scratch)\n\
             \x20 step staging       {:>10}   (block tables, media and KV tier staging)\n\
             \x20 hardware queues    {:>10}   ({} at {} each, measured, + resident queue scratch)\n\
             \x20 expert prefetch    {:>10}   (its ring of expert units and buffers)\n\
             \x20 ------------------------------\n\
             \x20 short by           {:>10}\n\
             {}{}",
            humanb(b.capacity),
            humanb(b.already_held),
            humanb(b.drift),
            humanb(b.headroom),
            humanb(b.arena),
            humanb(b.staging),
            humanb(b.queues),
            b.n_queues,
            humanb(b.queue_bytes),
            humanb(b.prefetch),
            humanb(-b.claimable),
            how,
            kld_hint
        );
        if let Some(o) = out {
            *o = b;
        }
        return RAD_E_NOMEM;
    }

    // ---- static weights come off the top, as a floor ----
    b.statics = b.statics.min(b.claimable);
    if cfg.placement == "layer_offload" && kv_one > 0 && b.claimable - b.statics < kv_one {
        let spilled = b.statics - (b.claimable - kv_one).max(0);
        b.statics -= spilled;
    }
    b.elastic = (b.claimable - b.statics).max(0);

    // ---- divide elastic between experts and KV cache ----
    {
        let kv_cap = if b.kv_ceiling > 0 {
            b.kv_ceiling
        } else {
            b.elastic
        };
        let (mut kv, mut exp);
        if kv_cap + b.expert_ceiling <= b.elastic {
            kv = kv_cap;
            exp = b.expert_ceiling;
        } else if b.lends {
            exp = b.expert_floor.min(b.elastic);
            kv = kv_cap.min((b.elastic - exp).max(kv_one));
            exp = b
                .expert_ceiling
                .max(b.expert_floor)
                .min(b.elastic - kv);
        } else {
            kv = kv_cap.min((b.elastic - b.expert_ceiling).max(kv_one));
            exp = b.expert_ceiling.min(b.elastic - kv);
        }
        if kv > b.elastic {
            kv = b.elastic;
        }
        if exp < 0 {
            exp = 0;
        }
        b.experts = exp;
        b.kv = kv;
        b.weights = b.statics + exp;
        b.unusable = (b.elastic - kv - exp).max(0);
    }
    b.weights = b.weights.max(MIB);

    // ---- prefill staging region ----
    let mut stage_from_experts = false;
    let off_card = layer_max > 0 && b.expert_ceiling > b.experts;
    let one = if off_card {
        stage_buffer(b.expert_ceiling - b.experts, b.expert_ceiling, layer_max)
    } else {
        0
    };

    let per_rank_refuses = || -> bool {
        let w_mib = to_mib_up(b.statics + b.experts);
        let mut room = cfg.host_pool_mib * (per_rank.len() as i64);
        for f in per_rank {
            room -= to_mib_up((f.statics + f.experts - w_mib * MIB).max(0));
        }
        for f in per_rank {
            let st = vram_budget_rank_stage(
                w_mib,
                f.statics,
                f.experts,
                f.expert_layer_max,
                room.max(0),
            );
            if st.no_room {
                return true;
            }
            room -= st.pool_mib;
        }
        false
    };

    let cache_pays_common = off_card
        && b.lends
        && b.experts - 2 * one < b.expert_floor
        && b.kv - 2 * one >= kv_one
        && per_rank_refuses();

    if off_card && cfg.placement == "expert_tiered" && uneven && !cache_pays_common {
        b.stage_per_rank = true;
    } else if off_card && cfg.placement != "all_vram" && cfg.placement != "layer_offload" {
        if b.lends {
            if b.experts - 2 * one >= b.expert_floor {
                b.stage = 2 * one;
                b.experts -= b.stage;
                stage_from_experts = true;
                b.weights = b.statics + b.experts;
            } else if b.kv - 2 * one >= kv_one {
                b.stage = 2 * one;
                b.kv -= b.stage;
            }
        } else if 2 * one < b.experts {
            b.stage = 2 * one;
            b.experts -= b.stage;
            stage_from_experts = true;
            b.weights = b.statics + b.experts;
        }
    }

    cfg.vram_weights_mib = to_mib_up(b.weights);
    let w_over = cfg.vram_weights_mib * MIB - b.weights;
    cfg.vram_kv_mib = to_mib((b.kv - w_over).max(0));

    if kv_one > 0 && b.kv >= kv_one && cfg.vram_kv_mib * MIB < kv_one {
        cfg.vram_kv_mib = to_mib_up(kv_one);
    }
    if b.kv_ceiling > 0 && b.kv >= b.kv_ceiling && cfg.vram_kv_mib * MIB < b.kv_ceiling {
        cfg.vram_kv_mib = to_mib_up(b.kv_ceiling);
    }
    if kv_one == 0 && b.kv_ceiling == 0 && cfg.vram_kv_mib <= 0 {
        cfg.vram_kv_mib = 1;
    }

    let granted = cfg.vram_weights_mib * MIB + cfg.vram_kv_mib * MIB;
    let unclaimed = b.capacity
        - b.already_held
        - b.drift
        - b.arena
        - b.staging
        - b.queues
        - b.prefetch
        - b.host_pinned
        - b.stage
        - granted;
    let ela = if b.elastic > 0 { b.elastic as f64 } else { 1.0 };

    let cap_line = if claimed {
        format!(
            "  fleet claim        {:>10}   (of {} card total; flex grows into free VRAM)\n",
            humanb(b.capacity),
            humanb(phys_cap)
        )
    } else {
        format!("  card total         {:>10}\n", humanb(b.capacity))
    };

    let reserve_label = if shared {
        "left to the host"
    } else if cfg.card_headroom_mib.is_empty() {
        "--gpu-headroom-mib"
    } else {
        "card headroom (maximum)"
    };
    let reserve_note = if shared {
        "integrated graphics: this memory is the host's"
    } else {
        "left unclaimed on purpose"
    };
    let elastic_note = if b.lends {
        "the experts keep what the host pool cannot hold; the cache takes the rest\n\
         \x20                                 and lends what no live request holds to the expert slab"
    } else {
        "no lender: the experts first, the cache at least one full-length sequence"
    };
    let exp_note = if b.expert_ceiling == 0 {
        " -- a dense model, so there is no expert plane for this share to fill and the\n\
         \x20                                 cache took everything it could address"
    } else if b.experts >= b.expert_ceiling {
        " -- the whole expert plane is resident, so more would do nothing"
    } else {
        ""
    };
    let kv_note = if b.kv_ceiling > 0 && b.kv >= b.kv_ceiling {
        format!(
            " -- backs {} at once, which is the worst case and\n\
             \x20                                 more would be unusable",
            ceiling_case(cfg)
        )
    } else if b.kv_ceiling > 0 {
        format!(
            " -- {:.0}% backing of the worst case ({}): {:.1} full-length\n\
             \x20                                 sessions. With prefix caching a finished sequence's blocks stay held\n\
             \x20                                 for reuse, so the demand is live sessions, not running requests",
            100.0 * paged_share(&b),
            ceiling_case(cfg),
            ceiling_sessions(cfg) * paged_share(&b)
        )
    } else {
        String::new()
    };
    let unusable_line = if b.unusable > 0 {
        format!(
            "    unusable         {:>10}   neither side could take it: both are at their ceiling\n",
            humanb(b.unusable)
        )
    } else {
        String::new()
    };
    let stage_line = if b.stage > 0 {
        format!(
            "    prefill staging  {:>10}   out of the {}: two buffers of one layer's non-resident experts,\n\
             \x20                                 at the arena's top and lent back to the slab while steps are small\n",
            humanb(b.stage),
            if stage_from_experts { "experts" } else { "cache" }
        )
    } else if b.stage_per_rank {
        "    prefill staging    per rank   the ranks differ: each sizes its own ring out of its own experts\n\
         \x20                                 once its pools are final (the `prefill ring:` lines)\n"
            .to_string()
    } else {
        String::new()
    };

    b.report = format!(
        "VRAM budget, per card:\n\
         {}\
         \x20 already held       {:>10}   measured: driver context, code objects, anything else resident\n\
         \x20 driver drift       {:>10}   what that moves by after it is read: kept free\n\
         \x20 activation arena   {:>10}   computed from the buffer plan\n\
         \x20 step staging       {:>10}   the step batch's block tables and media staging, and the\n\
         \x20                                 KV tiers' copy staging\n\
         \x20 hardware queues    {:>10}   {} a card at {} each, measured: the engine's streams\n\
         \x20 expert prefetch    {:>10}   the next-layer prefetch's ring of expert units and buffers\n\
         \x20 {:<18} {:>10}   {}\n\
         \x20 ------------------------------\n\
         \x20 claimable          {:>10}\n\
         \x20 static weights     {:>10}   off the top: every rank's own shard, and not a share of anything\n\
         \x20 ------------------------------\n\
         \x20 elastic            {:>10}   {}\n\
         \x20   experts          {:>10}   {:.0}% of it{}\n\
         \x20   kv cache         {:>10}   {:.0}% of it{}\n\
         {}{}\
         \x20 ==============================\n\
         \x20 vram_weights       {:>10}   static + experts\n\
         \x20 vram_kv            {:>10}   the cache's share\n\
         \x20 unclaimed          {:>10}   the headroom, the unusable above, and what MiB rounding\n\
         \x20                                 could not place\n",
        cap_line,
        humanb(b.already_held),
        humanb(b.drift),
        humanb(b.arena),
        humanb(b.staging),
        humanb(b.queues),
        b.n_queues,
        humanb(b.queue_bytes),
        humanb(b.prefetch),
        reserve_label,
        humanb(b.headroom),
        reserve_note,
        humanb(b.claimable),
        humanb(b.statics),
        humanb(b.elastic),
        elastic_note,
        humanb(b.experts),
        100.0 * (b.experts as f64) / ela,
        exp_note,
        humanb(b.kv),
        100.0 * (b.kv as f64) / ela,
        kv_note,
        unusable_line,
        stage_line,
        humanb(cfg.vram_weights_mib * MIB),
        humanb(cfg.vram_kv_mib * MIB),
        humanb(unclaimed)
    );
    if b.unified {
        b.report.push_str(&format!(
            "  unified memory: the pinned host pools ({}) are charged above, in \"claimable\", against this same ledger\n",
            humanb(b.host_pinned)
        ));
    }
    if !claimed && !cfg.card_headroom_mib.is_empty() {
        for i in 0..per_rank.len().min(cfg.devices.len()) {
            let src = if cfg.card_headroom_mib.contains_key(&cfg.devices[i]) {
                "memory.card-headroom-mib"
            } else {
                "--gpu-headroom-mib"
            };
            b.report.push_str(&format!(
                "  card {} reserve: {} ({})\n",
                cfg.devices[i],
                humanb(vram_budget_headroom_mib(cfg, i) * MIB),
                src
            ));
        }
    }

    if cfg.vram_kv_mib <= 0 && (kv_one > 0 || (b.kv_ceiling > 0 && b.statics >= b.claimable)) {
        b.report.push_str(&format!(
            "The KV cache gets nothing: the static weights take all {} the card can give after the \
             activation arena ({}) and the fixed costs. Keep fewer weights on the card (--placement \
             layer_offload, the towers in host memory), shrink the arena (--max-num-batched-tokens; \
             an image generator's --image-gen-max-pixels and --image-gen-max-refs), or use another card.\n",
            humanb(b.claimable),
            humanb(b.arena)
        ));
        if let Some(o) = out {
            *o = b;
        }
        return RAD_E_NOMEM;
    }

    if let Some(o) = out {
        *o = b;
    }
    RAD_OK
}

/// Resolves the VRAM budget and updates `cfg.vram_weights_mib` / `cfg.vram_kv_mib`.
pub fn vram_budget_resolve(
    cfg: &mut VramBudgetConfig,
    per_rank: &[VramFacts],
    out: Option<&mut VramBudget>,
) -> i32 {
    resolve(cfg, per_rank, out, true)
}

/// Trial budget resolution on a cloned configuration without side effects on the caller's config.
pub fn vram_budget_trial(
    cfg: &VramBudgetConfig,
    per_rank: &[VramFacts],
    out: Option<&mut VramBudget>,
) -> i32 {
    let mut c = cfg.clone();
    resolve(&mut c, per_rank, out, false)
}

/// Re-split for an uneven world's cheaper rank (`vram_budget_rank_split` in `vram_budget.cpp`).
pub fn vram_budget_rank_split(
    common_weights_mib: i64,
    common_kv_mib: i64,
    need_kv_mib: i64,
    weights_cap_bytes: i64,
) -> RankSplit {
    let mut s = RankSplit {
        weights_mib: common_weights_mib,
        kv_mib: common_kv_mib,
        unusable_mib: 0,
        resplit: false,
    };
    if need_kv_mib < 0 || need_kv_mib >= common_kv_mib {
        return s;
    }
    let saved = common_kv_mib - need_kv_mib;
    let cap = common_weights_mib.max(to_mib_up(weights_cap_bytes));
    let grown = (common_weights_mib + saved).min(cap);
    s.kv_mib = need_kv_mib;
    s.weights_mib = grown;
    s.unusable_mib = saved - (grown - common_weights_mib);
    s.resplit = true;
    s
}

/// Per-rank prefill staging ring calculation (`vram_budget_rank_stage` in `vram_budget.cpp`).
pub fn vram_budget_rank_stage(
    weights_mib: i64,
    statics: i64,
    experts: i64,
    layer_max: i64,
    pool_room_mib: i64,
) -> RankStage {
    let mut st = RankStage {
        stage: 0,
        weights_mib,
        pool_mib: 0,
        off_card: 0,
        no_room: false,
    };
    if experts <= 0 || layer_max <= 0 {
        return st;
    }
    let on_card = (weights_mib * MIB - statics).max(0);
    st.off_card = (experts - on_card).max(0);
    if st.off_card <= 0 {
        return st;
    }
    let ring = 2 * stage_buffer(st.off_card, experts, layer_max);
    let cut = (ring + MIB - 1) / MIB;
    if cut > pool_room_mib || cut * MIB >= on_card {
        st.no_room = true;
        return st;
    }
    st.stage = ring;
    st.weights_mib = weights_mib - cut;
    st.pool_mib = cut;
    st
}

/// Computes `(need, want)` bytes for a fleet claim (`vram_budget_need` in `vram_budget.cpp`).
pub fn vram_budget_need(per_rank: &[VramFacts]) -> (i64, i64) {
    let mut arena = 0i64;
    let mut staging = 0i64;
    let mut prefetch = 0i64;
    let mut queues = 0i64;
    let mut statics = 0i64;
    let mut floor = 0i64;
    let mut kv_one = 0i64;
    let mut experts = 0i64;
    let mut kv_ceiling = 0i64;
    let mut host_pinned = 0i64;
    for f in per_rank {
        arena = arena.max(f.arena);
        staging = staging.max(f.staging);
        prefetch = prefetch.max(f.prefetch);
        queues = queues.max((f.n_queues as i64) * f.queue_bytes + f.queue_scratch);
        statics = statics.max(f.statics);
        floor = floor.max(f.expert_floor);
        kv_one = kv_one.max(f.kv_one);
        experts = experts.max(f.experts);
        kv_ceiling = kv_ceiling.max(f.kv_ceiling);
        if f.unified {
            host_pinned = host_pinned.max(f.host_pinned);
        }
    }
    let fixed = DRIVER_DRIFT + arena + staging + prefetch + queues + host_pinned + statics;
    let need = fixed + floor.min(experts) + kv_one + 2 * MIB;
    let want = fixed + experts + kv_ceiling.max(kv_one) + 2 * MIB;
    (need, want)
}

/// Splits the pinned host pool across ranks proportionally to overflow.
pub fn vram_budget_host_pool_split(
    overflow_mib: &[i64],
    total_host_mib: i64,
) -> Option<Vec<i64>> {
    if overflow_mib.len() <= 1 || total_host_mib <= 0 {
        return None;
    }
    let n = overflow_mib.len();
    let mut over = Vec::with_capacity(n);
    let mut sum = 0i64;
    let mut same = true;
    for (i, &v) in overflow_mib.iter().enumerate() {
        let clamped = v.max(0);
        over.push(clamped);
        sum += clamped;
        if i > 0 && clamped != over[0] {
            same = false;
        }
    }
    if same || sum == 0 {
        return None;
    }
    if sum <= total_host_mib {
        return Some(over);
    }
    let mut out = vec![0i64; n];
    let mut used = 0i64;
    for i in 0..n {
        let share = ((total_host_mib as i128 * over[i] as i128) / sum as i128) as i64;
        out[i] = over[i].min(share);
        used += out[i];
    }
    let mut rem = total_host_mib - used;
    while rem > 0 {
        let mut progressed = false;
        for i in 0..n {
            if rem == 0 {
                break;
            }
            if out[i] < over[i] {
                out[i] += 1;
                rem -= 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    Some(out)
}

/// Distributes unused host-pool budget across overflowing ranks up to `donor_cap_mib`.
pub fn vram_budget_host_pool_headroom(
    overflow_mib: &[i64],
    donor_cap_mib: &[i64],
    total_host_mib: i64,
    host_mib: &mut [i64],
) -> i64 {
    if host_mib.len() != overflow_mib.len()
        || donor_cap_mib.len() != overflow_mib.len()
        || total_host_mib <= 0
    {
        return 0;
    }
    let n = overflow_mib.len();
    let mut sum = 0i64;
    let mut over_sum = 0i64;
    let mut cap_sum = 0i64;
    let mut cap = vec![0i64; n];
    for i in 0..n {
        sum += host_mib[i].max(0);
        if overflow_mib[i] > 0 && donor_cap_mib[i] > 0 {
            cap[i] = donor_cap_mib[i];
            over_sum += overflow_mib[i];
            cap_sum += cap[i];
        }
    }
    let spare = (total_host_mib - sum).min(cap_sum);
    if spare <= 0 || over_sum <= 0 {
        return 0;
    }

    let mut given = 0i64;
    for i in 0..n {
        if cap[i] <= 0 {
            continue;
        }
        let share = ((spare as i128 * overflow_mib[i] as i128) / over_sum as i128) as i64;
        let add = cap[i].min(share);
        host_mib[i] += add;
        cap[i] -= add;
        given += add;
    }
    let mut rem = spare - given;
    while rem > 0 {
        let mut progressed = false;
        for i in 0..n {
            if rem == 0 {
                break;
            }
            if cap[i] > 0 {
                host_mib[i] += 1;
                cap[i] -= 1;
                given += 1;
                rem -= 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    given
}

// ------------------------------------------------------------------ C ABI

#[no_mangle]
pub extern "C" fn rad_rust_vram_budget_rank_split(
    common_weights_mib: i64,
    common_kv_mib: i64,
    need_kv_mib: i64,
    weights_cap_bytes: i64,
) -> RankSplit {
    vram_budget_rank_split(
        common_weights_mib,
        common_kv_mib,
        need_kv_mib,
        weights_cap_bytes,
    )
}

#[no_mangle]
pub extern "C" fn rad_rust_vram_budget_rank_stage(
    weights_mib: i64,
    statics: i64,
    experts: i64,
    layer_max: i64,
    pool_room_mib: i64,
) -> RankStage {
    vram_budget_rank_stage(weights_mib, statics, experts, layer_max, pool_room_mib)
}

#[no_mangle]
pub extern "C" fn rad_rust_vram_budget_stage_buffer(
    off: i64,
    experts: i64,
    layer_max: i64,
) -> i64 {
    stage_buffer(off, experts, layer_max)
}

/// # Safety
/// If `n_ranks > 0`, `per_rank` must point to `n_ranks` valid `VramFacts` elements.
/// `need_out` and `want_out` may be null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_vram_budget_need(
    per_rank: *const VramFacts,
    n_ranks: usize,
    need_out: *mut i64,
    want_out: *mut i64,
) {
    let slice = if n_ranks == 0 || per_rank.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(per_rank, n_ranks)
    };
    let (need, want) = vram_budget_need(slice);
    if !need_out.is_null() {
        *need_out = need;
    }
    if !want_out.is_null() {
        *want_out = want;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_split_no_change_when_need_not_below_common() {
        let s = vram_budget_rank_split(1000, 500, 500, 2000 * MIB);
        assert_eq!(
            s,
            RankSplit {
                weights_mib: 1000,
                kv_mib: 500,
                unusable_mib: 0,
                resplit: false,
            }
        );
        let s_neg = vram_budget_rank_split(1000, 500, -1, 2000 * MIB);
        assert!(!s_neg.resplit);
        assert_eq!(s_neg.kv_mib, 500);
    }

    #[test]
    fn rank_split_moves_saved_kv_to_weights_up_to_cap() {
        // Saved = 300 MiB, cap = ceil(1200.5 MiB) = 1201 MiB -> grows by 201, unusable = 99
        let s = vram_budget_rank_split(1000, 500, 200, 1200 * MIB + 512);
        assert_eq!(
            s,
            RankSplit {
                weights_mib: 1201,
                kv_mib: 200,
                unusable_mib: 99,
                resplit: true,
            }
        );
        // C ABI matches identically
        assert_eq!(
            rad_rust_vram_budget_rank_split(1000, 500, 200, 1200 * MIB + 512),
            s
        );
    }

    #[test]
    fn stage_buffer_and_paged_share_math() {
        // 1/4 of experts off card, layer_max = 10000 -> ceil(2500) = 2500 -> aligned to 4096
        assert_eq!(stage_buffer(250, 1000, 10000), 4096);
        assert_eq!(stage_buffer(500, 1000, 16384), 8192);
        assert_eq!(
            rad_rust_vram_budget_stage_buffer(500, 1000, 16384),
            8192
        );

        let b = VramBudget {
            kv_ceiling: 1000,
            kv_fixed: 200,
            kv: 600,
            ..Default::default()
        };
        assert!((paged_share(&b) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn resolve_core_arithmetic_matches_cpp() {
        let mut cfg = VramBudgetConfig {
            gpu_headroom_mib: 96,
            max_ctx: 4096,
            max_seqs: 4,
            placement: "expert_tiered".to_string(),
            host_pool_mib: 4096,
            ..Default::default()
        };
        let facts = vec![VramFacts {
            capacity: 24 * 1024 * MIB, // 24 GiB
            free: 23 * 1024 * MIB,     // 23 GiB (1 GiB already held)
            arena: 512 * MIB,
            staging: 64 * MIB,
            n_queues: 2,
            queue_bytes: 32 * MIB,
            queue_scratch: 16 * MIB,
            prefetch: 32 * MIB,
            kv_ceiling: 8192 * MIB,
            kv_fixed: 512 * MIB,
            statics: 4096 * MIB,
            experts: 16384 * MIB,
            expert_layer_max: 256 * MIB,
            expert_floor: 4096 * MIB,
            kv_one: 1024 * MIB,
            lends: true,
            ..Default::default()
        }];
        let mut out = VramBudget::default();
        let rc = vram_budget_resolve(&mut cfg, &facts, Some(&mut out));
        assert_eq!(rc, RAD_OK);
        assert_eq!(out.already_held, 1024 * MIB);
        assert_eq!(out.drift, DRIVER_DRIFT);
        assert_eq!(out.headroom, 96 * MIB);
        assert_eq!(out.queues, 80 * MIB);
        let expected_claimable = 24 * 1024 * MIB
            - (1024 * MIB + DRIVER_DRIFT + 96 * MIB + 512 * MIB + 64 * MIB + 80 * MIB + 32 * MIB);
        assert_eq!(out.claimable, expected_claimable);
        assert_eq!(out.elastic, expected_claimable - 4096 * MIB);
        assert!(cfg.vram_weights_mib > 0);
        assert!(cfg.vram_kv_mib > 0);
        assert!(out.stage > 0);
        assert!(!out.stage_per_rank);
    }

    #[test]
    fn resolve_no_capacity_and_shortfall() {
        let mut cfg = VramBudgetConfig {
            gpu_headroom_mib: 96,
            ..Default::default()
        };
        let nocap = vec![VramFacts {
            capacity: 0,
            statics: 100 * MIB + 1,
            experts: 200 * MIB,
            kv_ceiling: 300 * MIB,
            ..Default::default()
        }];
        assert_eq!(vram_budget_resolve(&mut cfg, &nocap, None), RAD_OK);
        assert_eq!(cfg.vram_weights_mib, 301);
        assert_eq!(cfg.vram_kv_mib, 300);

        // Shortfall when fixed terms exceed capacity
        let tiny = vec![VramFacts {
            capacity: 128 * MIB,
            free: 128 * MIB,
            arena: 64 * MIB,
            ..Default::default()
        }];
        let mut out = VramBudget::default();
        assert_eq!(
            vram_budget_resolve(&mut cfg, &tiny, Some(&mut out)),
            RAD_E_NOMEM
        );
        assert!(out.claimable < 0);
    }

    #[test]
    fn host_pool_split_and_headroom() {
        let split = vram_budget_host_pool_split(&[100, 300], 200).unwrap();
        assert_eq!(split, vec![50, 150]);

        let mut host = vec![50, 150];
        let added = vram_budget_host_pool_headroom(&[100, 300], &[40, 40], 250, &mut host);
        assert_eq!(added, 50);
        assert_eq!(host.iter().sum::<i64>(), 250);
    }
}
