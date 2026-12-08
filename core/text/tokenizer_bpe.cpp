#include "text/tokenizer_bpe.h"

#include <algorithm>

namespace rad {

static_assert(sizeof(BpeSym) == sizeof(RadRustBpeSym), "BpeSym layout mismatch");

TokTable::~TokTable() {
    if (rust_) rad_rust_tok_table_free(rust_);
}

TokTable& TokTable::operator=(TokTable&& o) noexcept {
    if (this != &o) {
        if (rust_) rad_rust_tok_table_free(rust_);
        rust_ = o.rust_;
        n_ = o.n_;
        o.rust_ = nullptr;
        o.n_ = 0;
    }
    return *this;
}

void TokTable::reserve(size_t n) {
    if (!rust_) rust_ = rad_rust_tok_table_new();
    rad_rust_tok_table_reserve(rust_, n);
}

bool TokTable::insert(std::string_view key, int32_t id) {
    if (!rust_) rust_ = rad_rust_tok_table_new();
    const bool ok = rad_rust_tok_table_insert(
        rust_, reinterpret_cast<const uint8_t*>(key.data()), key.size(), id);
    if (ok) ++n_;
    return ok;
}

int32_t TokTable::find(std::string_view key) const {
    if (!rust_) return -1;
    return rad_rust_tok_table_find(
        rust_, reinterpret_cast<const uint8_t*>(key.data()), key.size());
}

MergeTable::~MergeTable() {
    if (rust_) rad_rust_merge_table_free(rust_);
}

MergeTable& MergeTable::operator=(MergeTable&& o) noexcept {
    if (this != &o) {
        if (rust_) rad_rust_merge_table_free(rust_);
        rust_ = o.rust_;
        n_ = o.n_;
        o.rust_ = nullptr;
        o.n_ = 0;
    }
    return *this;
}

void MergeTable::reserve(size_t n) {
    if (!rust_) rust_ = rad_rust_merge_table_new();
    rad_rust_merge_table_reserve(rust_, n);
}

bool MergeTable::insert(int32_t l, int32_t r, uint32_t rank, int32_t merged) {
    if (l < 0 || r < 0) return false;
    if (!rust_) rust_ = rad_rust_merge_table_new();
    const bool ok = rad_rust_merge_table_insert(rust_, l, r, rank, merged);
    if (ok) ++n_;
    return ok;
}

uint32_t MergeTable::find(int32_t l, int32_t r, int32_t* merged) const {
    if (!rust_ || l < 0 || r < 0) return UINT32_MAX;
    return rad_rust_merge_table_find(rust_, l, r, merged);
}

BpeMergeScratch::~BpeMergeScratch() {
    if (rust) rad_rust_bpe_scratch_free(rust);
}

BpeMergeScratch& BpeMergeScratch::operator=(BpeMergeScratch&& o) noexcept {
    if (this != &o) {
        if (rust) rad_rust_bpe_scratch_free(rust);
        rust = o.rust;
        o.rust = nullptr;
    }
    return *this;
}

void bpe_merge(std::vector<BpeSym>& syms, const MergeTable& merges, BpeMergeScratch& scratch,
               bool force_heap) {
    if (syms.size() < 2 || !merges.rust_) return;
    if (!scratch.rust) scratch.rust = rad_rust_bpe_scratch_new();
    const size_t new_n = rad_rust_bpe_merge(
        reinterpret_cast<RadRustBpeSym*>(syms.data()), syms.size(),
        merges.rust_, scratch.rust, force_heap);
    syms.resize(new_n);
}

void bpe_merge(std::vector<BpeSym>& syms, const MergeTable& merges, bool force_heap) {
    BpeMergeScratch scratch;
    bpe_merge(syms, merges, scratch, force_heap);
}

}  /* namespace rad */
