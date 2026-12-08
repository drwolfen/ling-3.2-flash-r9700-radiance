/* vram_budget.cpp -- the budget arithmetic and its printed report, backed by rad-mem.
 * See vram_budget.h for why a derived budget does not violate §6. */
#include "mem/mem_rust_ffi.h"
#include "mem/vram_budget.h"

#include <cstddef>
#include <cstring>

namespace rad {

namespace {

struct CfgWirePack {
    std::vector<int32_t>        keys;
    std::vector<int64_t>        vals;
    RadRustVramBudgetConfigWire wire{};
};

void pack_cfg(const Config& cfg, CfgWirePack* p) {
    p->keys.reserve(cfg.card_headroom_mib.size());
    p->vals.reserve(cfg.card_headroom_mib.size());
    for (const auto& [k, v] : cfg.card_headroom_mib) {
        p->keys.push_back(k);
        p->vals.push_back(v);
    }
    p->wire = RadRustVramBudgetConfigWire{
        cfg.gpu_headroom_mib,
        cfg.gpu_memory_mib,
        cfg.vram_claim,
        cfg.placement.c_str(),
        cfg.host_pool_mib,
        cfg.max_ctx,
        cfg.max_seqs,
        cfg.kv_streams,
        cfg.kv_host_tokens,
        cfg.devices.data(),
        cfg.devices.size(),
        p->keys.data(),
        p->vals.data(),
        p->keys.size(),
        cfg.kld(),
        cfg.vram_weights_mib,
        cfg.vram_kv_mib,
    };
}

int resolve_via_rust(Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out,
                     bool log) {
    static_assert(sizeof(VramFacts) == sizeof(RadRustVramFacts), "VramFacts layout mismatch");
    static_assert(offsetof(VramFacts, host_pinned) == offsetof(RadRustVramFacts, host_pinned),
                  "VramFacts field offset mismatch");

    CfgWirePack pack;
    pack_cfg(cfg, &pack);

    RadRustVramBudgetOut bo{};
    bool derived_headroom = false;
    std::string report;
    auto report_cb = [](void* ctx, const uint8_t* ptr, size_t n) {
        static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), n);
    };
    auto log_cb = [](void*, int32_t lvl, const uint8_t* ptr, size_t n) {
        const std::string msg(reinterpret_cast<const char*>(ptr), n);
        if (lvl == 0) RAD_ERR("%s", msg.c_str());
        else if (lvl == 1) RAD_WARN("%s", msg.c_str());
        else RAD_INFO("%s", msg.c_str());
    };

    const int rc = rad_rust_vram_budget_resolve(
        &pack.wire, reinterpret_cast<const RadRustVramFacts*>(per_rank.data()), per_rank.size(),
        log, out ? &bo : nullptr, &derived_headroom, out ? +report_cb : nullptr, &report,
        log ? +log_cb : nullptr, nullptr);

    cfg.gpu_headroom_mib = pack.wire.gpu_headroom_mib;
    cfg.vram_weights_mib = pack.wire.vram_weights_mib;
    cfg.vram_kv_mib      = pack.wire.vram_kv_mib;
    if (derived_headroom)
        cfg.given["--gpu-headroom-mib"] = "derived from --gpu-memory-mib";

    if (out) {
        VramBudget b;
        b.capacity       = bo.capacity;
        b.already_held   = bo.already_held;
        b.headroom       = bo.headroom;
        b.arena          = bo.arena;
        b.staging        = bo.staging;
        b.drift          = bo.drift;
        b.queues         = bo.queues;
        b.prefetch       = bo.prefetch;
        b.n_queues       = bo.n_queues;
        b.queue_bytes    = bo.queue_bytes;
        b.claimable      = bo.claimable;
        b.statics        = bo.statics;
        b.elastic        = bo.elastic;
        b.expert_floor   = bo.expert_floor;
        b.lends          = bo.lends;
        b.kv_ceiling     = bo.kv_ceiling;
        b.expert_ceiling = bo.expert_ceiling;
        b.kv_fixed       = bo.kv_fixed;
        b.experts        = bo.experts;
        b.kv             = bo.kv;
        b.unusable       = bo.unusable;
        b.stage          = bo.stage;
        b.stage_per_rank = bo.stage_per_rank;
        b.weights        = bo.weights;
        b.unified        = bo.unified;
        b.host_pinned    = bo.host_pinned;
        b.report         = std::move(report);
        *out = std::move(b);
    }
    return rc;
}

}  /* namespace */

int64_t vram_budget_headroom_mib(const Config& cfg, size_t rank) {
    CfgWirePack pack;
    pack_cfg(cfg, &pack);
    return rad_rust_vram_budget_headroom_mib(&pack.wire, rank);
}

int64_t vram_budget_rank_spare_mib(const Config& cfg, const std::vector<VramFacts>& per_rank,
                                   size_t rank) {
    static_assert(sizeof(VramFacts) == sizeof(RadRustVramFacts), "VramFacts layout mismatch");
    CfgWirePack pack;
    pack_cfg(cfg, &pack);
    return rad_rust_vram_budget_rank_spare_mib(
        &pack.wire, reinterpret_cast<const RadRustVramFacts*>(per_rank.data()), per_rank.size(),
        rank);
}

int vram_budget_resolve(Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out) {
    return resolve_via_rust(cfg, per_rank, out, true);
}

int vram_budget_trial(const Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out) {
    Config c = cfg;
    return resolve_via_rust(c, per_rank, out, false);
}

RankSplit vram_budget_rank_split(int64_t common_weights_mib, int64_t common_kv_mib,
                                 int64_t need_kv_mib, int64_t weights_cap_bytes) {
    const RadRustRankSplit r = rad_rust_vram_budget_rank_split(
        common_weights_mib, common_kv_mib, need_kv_mib, weights_cap_bytes);
    RankSplit s;
    s.weights_mib  = r.weights_mib;
    s.kv_mib       = r.kv_mib;
    s.unusable_mib = r.unusable_mib;
    s.resplit      = r.resplit;
    return s;
}

RankStage vram_budget_rank_stage(int64_t weights_mib, int64_t statics, int64_t experts,
                                 int64_t layer_max, int64_t pool_room_mib) {
    const RadRustRankStage r = rad_rust_vram_budget_rank_stage(
        weights_mib, statics, experts, layer_max, pool_room_mib);
    RankStage st;
    st.stage       = r.stage;
    st.weights_mib = r.weights_mib;
    st.pool_mib    = r.pool_mib;
    st.off_card    = r.off_card;
    st.no_room     = r.no_room;
    return st;
}

void vram_budget_need(const std::vector<VramFacts>& per_rank, int64_t* need, int64_t* want) {
    static_assert(sizeof(VramFacts) == sizeof(RadRustVramFacts), "VramFacts layout mismatch");
    static_assert(offsetof(VramFacts, host_pinned) == offsetof(RadRustVramFacts, host_pinned),
                  "VramFacts field offset mismatch");
    rad_rust_vram_budget_need(reinterpret_cast<const RadRustVramFacts*>(per_rank.data()),
                              per_rank.size(), need, want);
}

bool vram_budget_host_pool_split(const std::vector<int64_t>& overflow_mib, int64_t total_host_mib,
                                 std::vector<int64_t>* out_mib) {
    if (!out_mib || overflow_mib.size() <= 1 || total_host_mib <= 0) return false;
    out_mib->assign(overflow_mib.size(), 0);
    if (!rad_rust_vram_budget_host_pool_split(overflow_mib.data(), overflow_mib.size(),
                                              total_host_mib, out_mib->data())) {
        out_mib->clear();
        return false;
    }
    return true;
}

int64_t vram_budget_host_pool_headroom(const std::vector<int64_t>& overflow_mib,
                                       const std::vector<int64_t>& donor_cap_mib,
                                       int64_t total_host_mib, std::vector<int64_t>* host_mib) {
    if (!host_mib || host_mib->size() != overflow_mib.size() ||
        donor_cap_mib.size() != overflow_mib.size() || total_host_mib <= 0)
        return 0;
    return rad_rust_vram_budget_host_pool_headroom(overflow_mib.data(), donor_cap_mib.data(),
                                                   overflow_mib.size(), total_host_mib,
                                                   host_mib->data());
}

}  /* namespace rad */
