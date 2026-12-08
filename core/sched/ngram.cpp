/* ngram.cpp -- the prompt-lookup drafter's index. See ngram.h. */
#include "ngram.h"

#include <algorithm>

namespace rad {

NgramIndex::~NgramIndex() {
    if (rust_) rad_rust_ngram_free(rust_);
}

NgramIndex& NgramIndex::operator=(NgramIndex&& o) noexcept {
    if (this != &o) {
        if (rust_) rad_rust_ngram_free(rust_);
        rust_ = o.rust_;
        o.rust_ = nullptr;
    }
    return *this;
}

void NgramIndex::reset(uint64_t owner) {
    if (!rust_ && owner != 0) rust_ = rad_rust_ngram_new();
    if (rust_) rad_rust_ngram_reset(rust_, owner);
}

uint64_t NgramIndex::owner() const { return rust_ ? rad_rust_ngram_owner(rust_) : 0; }
int64_t  NgramIndex::indexed() const { return rust_ ? rad_rust_ngram_indexed(rust_) : 0; }
int64_t  NgramIndex::entries() const { return rust_ ? rad_rust_ngram_entries(rust_) : 0; }
size_t   NgramIndex::bytes() const { return rust_ ? rad_rust_ngram_bytes(rust_) : 0; }

int64_t NgramIndex::find_suffix(const TokenSeq& s, int n) const {
    if (!rust_) return -1;
    return rad_rust_ngram_find_suffix(rust_, s.a, s.na, s.b, s.nb, n);
}

int NgramIndex::propose(const TokenSeq& seq, int nmin, int nmax, int depth, int32_t* out,
                        int* match, int match_cap) {
    if (depth <= 0 || seq.size() < 2) return 0;
    if (!rust_) rust_ = rad_rust_ngram_new();
    int32_t m = 0;
    const int n = rad_rust_ngram_propose(rust_, seq.a, seq.na, seq.b, seq.nb, nmin, nmax, depth,
                                         out, match ? &m : nullptr, match_cap);
    if (n > 0 && match) *match = m;
    return n;
}

}  /* namespace rad */
