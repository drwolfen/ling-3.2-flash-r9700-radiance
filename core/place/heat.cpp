/* heat.cpp -- the heat engine's mechanics, backed by rad-place. See heat.h. */
#include "heat.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

extern "C" {
void rad_rust_heat_observe_ex(void* h, int32_t layer, const int32_t* counts, int32_t n_expert,
                              float weight, bool prefill);
bool rad_rust_heat_can_demote_unit(const void* h, int32_t unit);
}

namespace rad {

namespace {

void apply_heat_env_overrides(HeatParams* p) {
    auto parse_f = [](const char* name, float min_v, float max_v, float* out) {
        const char* s = std::getenv(name);
        if (!s || !s[0]) return;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || *end != '\0' || !std::isfinite(v) || v < min_v || v > max_v) return;
        *out = v;
    };
    parse_f("RADIANCE_HEAT_HYSTERESIS", 1.0f, 1e9f, &p->hysteresis);
    parse_f("RADIANCE_HEAT_MIN_GAIN", 0.0f, 1e9f, &p->min_gain);
    parse_f("RADIANCE_HEAT_LAYER_FLOOR_FRAC", 0.0f, 1.0f, &p->layer_floor_frac);
}

}  // namespace

int HeatEngine::init(const Plan& plan, const HeatParams& params) {
    HeatParams eff = params;
    apply_heat_env_overrides(&eff);
    if (!rust_) rust_ = rad_rust_heat_new();
    std::vector<RadRustMoveUnitInfo> units;
    units.reserve(plan.units.size());
    int64_t movable = 0;
    for (const MoveUnit& mu : plan.units) {
        if (mu.movable) ++movable;
        units.push_back(RadRustMoveUnitInfo{
            mu.layer,
            mu.expert,
            mu.slab_class,
            mu.bytes,
            (int32_t)mu.tier,
            mu.movable,
            mu.pinned,
        });
    }
    static_assert(sizeof(HeatParams) == sizeof(RadRustHeatParams), "HeatParams layout mismatch");
    const int rc = rad_rust_heat_init(rust_, plan.dynamic, units.data(), units.size(),
                                      reinterpret_cast<const RadRustHeatParams*>(&eff));
    if (rc != RAD_OK) return rc;

    if (!plan.dynamic) {
        RAD_INFO("placement is static (--deterministic): residency and summation order are "
                 "fixed for the run");
    } else if (movable == 0) {
        RAD_DEBUG("heat engine: nothing movable in this plan; every weight is statically placed");
    } else {
        RAD_INFO("heat engine: %lld movable units, %d move%s a step, "
                 "decay %.3f hysteresis %.2f min-gain %.2f layer-floor %.2f credit cap %.0f admit-heat %.1f",
                 (long long)movable, eff.moves_per_step,
                 eff.moves_per_step == 1 ? "" : "s",
                 (double)eff.decay, (double)eff.hysteresis, (double)eff.min_gain,
                 (double)eff.layer_floor_frac, (double)eff.credit_cap,
                 (double)eff.admit_heat);
    }
    return RAD_OK;
}

void HeatEngine::observe_ids(int32_t layer, const int32_t* experts, const int32_t* counts,
                             int32_t n) {
    if (rust_) rad_rust_heat_observe_ids(rust_, layer, experts, counts, n);
}

void HeatEngine::observe(int32_t layer, const int32_t* counts, int32_t n_expert, float weight,
                         bool prefill) {
    if (!rust_ || !counts || n_expert < 0) return;
    prefetch(counts, n_expert);
    rad_rust_heat_observe_ex(rust_, layer, counts, n_expert, weight, prefill);
}

bool HeatEngine::can_demote_unit(int32_t unit) const {
    return rust_ && rad_rust_heat_can_demote_unit(rust_, unit);
}

void HeatEngine::set_tier(int32_t unit, Tier t) {
    if (rust_) rad_rust_heat_set_tier(rust_, unit, (int32_t)t);
}

void HeatEngine::set_busy(int32_t unit, bool busy) {
    if (rust_) rad_rust_heat_set_busy(rust_, unit, busy);
}

void HeatEngine::set_evictable(int32_t unit, bool evictable) {
    if (rust_) rad_rust_heat_set_evictable(rust_, unit, evictable);
}

void HeatEngine::set_movable(int32_t unit, bool movable) {
    if (rust_) rad_rust_heat_set_movable(rust_, unit, movable);
}

void HeatEngine::abandon(const Swap& s) {
    if (rust_) rad_rust_heat_abandon(rust_, s.promote, s.demote);
}

bool HeatEngine::pick(Swap* out) const {
    if (!rust_ || !out) return false;
    static_assert(sizeof(Swap) == sizeof(RadRustHeatSwap), "Swap layout mismatch");
    return rad_rust_heat_pick(rust_, reinterpret_cast<RadRustHeatSwap*>(out));
}

int HeatEngine::step(std::vector<Swap>* out) {
    if (!out) return RAD_E_INVAL;
    out->clear();
    if (!rust_) return RAD_OK;
    static_assert(sizeof(Swap) == sizeof(RadRustHeatSwap), "Swap layout mismatch");
    auto cb = [](void* ctx, const RadRustHeatSwap* ptr, size_t n) {
        if (n == 0 || !ptr) return;
        auto* dst = static_cast<std::vector<Swap>*>(ctx);
        dst->resize(n);
        std::memcpy(static_cast<void*>(dst->data()), ptr, n * sizeof(Swap));
    };
    return rad_rust_heat_step_cb(rust_, cb, out);
}

std::string HeatEngine::report() const {
    std::string out;
    auto cb = [](void* ctx, const uint8_t* ptr, size_t n) {
        static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), n);
    };
    rad_rust_heat_report(rust_, cb, &out);
    return out;
}

}  /* namespace rad */
