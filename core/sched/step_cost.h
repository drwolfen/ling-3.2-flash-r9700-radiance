/* step_cost.h -- a decode step's wall time as a function of its query rows, measured online.
 *
 * Backed by crates/rad-sched/src/step_cost.rs.
 */
#pragma once
#include "sched_rust_ffi.h"

#include <cstdint>

namespace rad {

class StepCost {
public:
    /* A running mean for the first samples, then a moving average with a half-life of 32 steps:
     * long enough to average out one-off costs (a tier copy, a recording, a prefix-cache trim),
     * short enough to follow a context growing by a few thousand tokens over a reply. */
    static constexpr double kHalfLife = 32.0;
    /* Once a key has 4 samples one step counts for at most 4x its mean: a step that waited on a
     * recording or a host stall says nothing about its row count. Below 4 samples the mean is not
     * a trustworthy reference to clip against. */
    static constexpr double kOutlier = 4.0;
    static constexpr int64_t kClipAfter = 4;
    /* Row counts are kept exactly up to 128, then in bands of 32. */
    enum { kExact = 128, kBand = 32, kKeys = 160 };

    /* `row_cost` is the prior shape's slope: the share of a one-row step each further row adds. */
    explicit StepCost(double row_cost = 0.0) : rust_(rad_rust_step_cost_new(row_cost)) {}
    ~StepCost() {
        if (rust_) rad_rust_step_cost_free(rust_);
    }
    StepCost(const StepCost& o) : rust_(o.rust_ ? rad_rust_step_cost_clone(o.rust_) : nullptr) {}
    StepCost& operator=(const StepCost& o) {
        if (this != &o) {
            RadRustStepCost* next = o.rust_ ? rad_rust_step_cost_clone(o.rust_) : nullptr;
            if (rust_) rad_rust_step_cost_free(rust_);
            rust_ = next;
        }
        return *this;
    }
    StepCost(StepCost&& o) noexcept : rust_(o.rust_) { o.rust_ = nullptr; }
    StepCost& operator=(StepCost&& o) noexcept {
        if (this != &o) {
            if (rust_) rad_rust_step_cost_free(rust_);
            rust_ = o.rust_;
            o.rust_ = nullptr;
        }
        return *this;
    }

    /* Forgets every sample and takes a slope. */
    void reset(double row_cost) {
        if (!rust_) rust_ = rad_rust_step_cost_new(row_cost);
        else rad_rust_step_cost_reset(rust_, row_cost);
    }

    /* A step of `rows` query rows took `ms`. Nonsense is not a sample. */
    void sample(int64_t rows, double ms) {
        if (rust_) rad_rust_step_cost_sample(rust_, rows, ms);
    }

    /* The expected wall time of a step of `rows` rows: ms once anything is timed, else the
     * unitless prior. */
    double cost(int64_t rows) const { return rust_ ? rad_rust_step_cost_cost(rust_, rows) : 0.0; }

    /* Samples behind a row count's key: for tests and logs. */
    int64_t samples(int64_t rows) const {
        return rust_ ? rad_rust_step_cost_samples(rust_, rows) : 0;
    }

private:
    RadRustStepCost* rust_ = nullptr;
};

}  /* namespace rad */
