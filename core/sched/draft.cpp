/* draft.cpp -- the static draft-depth policy and the adaptive one (`--draft-window adaptive`),
 * backed by crates/rad-sched/src/draft.rs. See draft.h.
 */
#include "draft.h"

#include <algorithm>
#include <cstddef>

namespace rad {

int DraftController::configure(const Params& p) {
    static_assert(sizeof(Params) == sizeof(RadRustDraftParams), "DraftParams layout mismatch");
    static_assert(sizeof(DraftAdapt) == sizeof(RadRustDraftAdapt), "DraftAdapt layout mismatch");
    if (p.max_depth < 0 || p.max_depth > RAD_SCHED_MAX_SPEC) {
        RAD_ERR("draft depth %d is outside 0..%d -- the verify kernel band is %d query rows",
                p.max_depth, RAD_SCHED_MAX_SPEC, RAD_SCHED_MAX_SPEC);
        return RAD_E_INVAL;
    }
    if (!rust_) rust_ = rad_rust_draft_new();
    const int rc = rad_rust_draft_configure(rust_, reinterpret_cast<const RadRustDraftParams*>(&p));
    if (rc != RAD_OK) return rc;
    p_ = p;
    const bool adapt = rad_rust_draft_adaptive(rust_);
    const bool d0 = rad_rust_draft_depth0(rust_);
    const int pe = rad_rust_draft_probe_every(rust_);
    const int bm = rad_rust_draft_backoff(rust_);
    if (adapt)
        RAD_INFO("draft depth: adaptive, %d..%d; a sequence stops at the first draft emitted less "
                 "than %.0f%% of the time, and the depth moves at +%.0f%% at most every %d steps",
                 d0 ? 0 : kMinDepth, p_.max_depth, 100.0 * kDraftMinChance, 100.0 * kHyst,
                 kHold);
    if (adapt && d0)
        RAD_INFO("draft depth 0: a step drafts nothing and verifies nothing where a plain step, "
                 "measured, emits %.0f%% more tokens a millisecond than the window; at 0, %d "
                 "cycles of the drafting depth every %d keep its estimates measured",
                 100.0 * kHyst, kProbeSteps, pe);
    if (adapt && d0 && bm > 0)
        RAD_INFO("draft probe back-off: each probe that leaves depth 0 in place doubles the "
                 "interval to the next, up to %d cycles; a move between 0 and drafting starts it "
                 "over", (int)std::min<int64_t>((int64_t)pe << bm, 4096));
    return RAD_OK;
}

void DraftController::observe(int drafted, int accepted) {
    if (rust_) rad_rust_draft_observe(rust_, drafted, accepted);
}

void DraftController::step_time(int q_rows, double ms, int n_rows, double tokens) {
    if (rust_) rad_rust_draft_step_time(rust_, q_rows, ms, n_rows, tokens);
}

void DraftController::plain_time(int n_rows, double ms) {
    if (rust_) rad_rust_draft_plain_time(rust_, n_rows, ms);
}

int64_t DraftController::cost_samples(int q_rows) const {
    return rad_rust_draft_cost_samples(rust_, q_rows);
}

double DraftController::step_cost(int q_rows) const {
    return rad_rust_draft_step_cost(rust_, q_rows);
}

double DraftController::prior_at(int j) const {
    return rad_rust_draft_prior_at(rust_, j);
}

double DraftController::prior_at_ctx(int j, int64_t ctx_len) const {
    return rad_rust_draft_prior_at_ctx(rust_, j, (size_t)std::max<int64_t>(0, ctx_len));
}

int DraftController::ctx_bucket(int64_t ctx_len) {
    return (int)rad_rust_draft_ctx_bucket((size_t)std::max<int64_t>(0, ctx_len));
}

void DraftController::adapt_retire(const DraftAdapt& s) {
    if (rust_)
        rad_rust_draft_adapt_retire(rust_, reinterpret_cast<const RadRustDraftAdapt*>(&s));
}

void DraftController::adapt_retire_ctx(const DraftAdapt& s, int64_t ctx_len) {
    if (rust_)
        rad_rust_draft_adapt_retire_ctx(rust_, reinterpret_cast<const RadRustDraftAdapt*>(&s),
                                        (size_t)std::max<int64_t>(0, ctx_len));
}

double DraftController::yield(const DraftAdapt& s, int d) const {
    return rad_rust_draft_yield(rust_, reinterpret_cast<const RadRustDraftAdapt*>(&s), d);
}

int DraftController::window_of(const DraftAdapt& s) const {
    return rad_rust_draft_window_of(rust_, reinterpret_cast<const RadRustDraftAdapt*>(&s));
}

int DraftController::window_for(DraftAdapt& s) const {
    return rad_rust_draft_window_for(rust_, reinterpret_cast<RadRustDraftAdapt*>(&s));
}

int DraftController::window_for_ctx(DraftAdapt& s, int64_t ctx_len) const {
    return rad_rust_draft_window_for_ctx(rust_, reinterpret_cast<RadRustDraftAdapt*>(&s),
                                         (size_t)std::max<int64_t>(0, ctx_len));
}

int DraftController::adapt_observe(DraftAdapt& s, int drafted, int accepted) const {
    return rad_rust_draft_adapt_observe(rust_, reinterpret_cast<RadRustDraftAdapt*>(&s), drafted,
                                        accepted);
}

int DraftController::plan_step(DraftAdapt* const* seq, int n_seq, int n_rows) {
    return rad_rust_draft_plan_step(rust_, reinterpret_cast<RadRustDraftAdapt* const*>(seq),
                                    n_seq, n_rows);
}

}  /* namespace rad */
