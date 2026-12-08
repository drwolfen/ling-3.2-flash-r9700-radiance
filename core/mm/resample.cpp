#include "mm/resample.h"
#include "mm/mm_rust_ffi.h"

namespace rad {
namespace mm {

bool Resampler::takes(int32_t rate) {
    return rad_rust_resampler_takes(rate);
}

std::string Resampler::rates() {
    char buf[128];
    const size_t n = rad_rust_resampler_rates(buf, sizeof buf);
    if (n < sizeof buf) return std::string(buf, n);
    std::string out(n, '\0');
    rad_rust_resampler_rates(out.data(), out.size() + 1);
    return out;
}

Resampler::Resampler(int32_t from, int32_t to) : r_(rad_rust_resampler_new(from, to)) {}

Resampler::~Resampler() {
    if (r_) {
        rad_rust_resampler_free(r_);
        r_ = nullptr;
    }
}

void Resampler::reset() {
    if (r_) rad_rust_resampler_reset(r_);
}

void Resampler::push(const float* in, size_t n, std::vector<float>* out) {
    if (!r_ || !out || n == 0 || !in) return;
    const size_t cap = n * 6 + 256;
    std::vector<float> tmp(cap);
    const size_t got = rad_rust_resampler_push(r_, in, n, tmp.data(), cap);
    out->insert(out->end(), tmp.begin(), tmp.begin() + (std::ptrdiff_t)got);
}

void Resampler::flush(std::vector<float>* out) {
    if (!r_ || !out) return;
    constexpr size_t kFlushCap = 4096;
    std::vector<float> tmp(kFlushCap);
    const size_t got = rad_rust_resampler_flush(r_, tmp.data(), kFlushCap);
    out->insert(out->end(), tmp.begin(), tmp.begin() + (std::ptrdiff_t)got);
}

}  /* namespace mm */
}  /* namespace rad */
