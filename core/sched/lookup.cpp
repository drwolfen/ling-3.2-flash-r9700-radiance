/* lookup.cpp -- the prompt-lookup verify gate, backed by crates/rad-sched/src/lookup.rs.
 * See lookup.h.
 */
#include "lookup.h"

#include <cstddef>

namespace rad {

static_assert(sizeof(LookupSeq) == sizeof(RadRustLookupSeq), "LookupSeq size mismatch");
static_assert(offsetof(LookupSeq, held_hits) == offsetof(RadRustLookupSeq, held_hits),
              "LookupSeq layout mismatch");

void LookupGate::configure(int max_depth) {
    if (!rust_) rust_ = rad_rust_lookup_new();
    rad_rust_lookup_configure(rust_, max_depth);
}

double LookupGate::expect(LookupSeq& q, int cls, int k) const {
    return rad_rust_lookup_expect(rust_, reinterpret_cast<RadRustLookupSeq*>(&q), cls, k);
}

void LookupGate::offer(LookupSeq& q, int64_t pos, const int32_t* prop, int n, int match) const {
    rad_rust_lookup_offer(rust_, reinterpret_cast<RadRustLookupSeq*>(&q), pos, prop, n, match);
}

void LookupGate::held(LookupSeq& q, int n) const {
    rad_rust_lookup_held(rust_, reinterpret_cast<RadRustLookupSeq*>(&q), n);
}

void LookupGate::advance(LookupSeq& q, const TokenSeq& seq) const {
    rad_rust_lookup_advance(rust_, reinterpret_cast<RadRustLookupSeq*>(&q),
                            seq.a, seq.na, seq.b, seq.nb);
}

bool LookupGate::pays(double gain, int k, int64_t rows, double tokens) const {
    return rad_rust_lookup_pays(rust_, gain, k, rows, tokens);
}

void LookupGate::step_time(int64_t rows, double ms) {
    if (rust_) rad_rust_lookup_step_time(rust_, rows, ms);
}

int64_t LookupGate::cost_samples(int64_t rows) const {
    return rad_rust_lookup_cost_samples(rust_, rows);
}

double LookupGate::step_cost(int64_t rows) const {
    return rad_rust_lookup_step_cost(rust_, rows);
}

}  /* namespace rad */
