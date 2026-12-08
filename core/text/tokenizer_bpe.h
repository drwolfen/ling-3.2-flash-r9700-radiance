/* tokenizer_bpe.h -- the tables and the merge loop under Tokenizer's BPE.
 *
 * The merge is the textbook one every reference implements: repeatedly merge the adjacent pair
 * with the lowest merge rank, leftmost on a tie, until no adjacent pair has a rank. Linear-time
 * encoders (GitHub's `bpe` crate) are exact only for vocabularies whose every token re-encodes to
 * itself, which is not checked; this loop is exact for all of them.
 *
 * Symbols are token ids, and a rank lookup is one probe of an open-addressed table keyed by the
 * id pair. Words of up to kBpeLinearMax symbols are merged by scanning a small array, several
 * times cheaper than a heap for the 4-8 symbol words of real text; longer words use the heap.
 * Both pick the same pair at every step (lowest rank, then lowest position), so they produce the
 * same merges.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include "rad_rust_ffi.h"

namespace rad {

/* 64-bit hash of a byte string: eight bytes a round, a multiply-xorshift finish. */
inline uint64_t tok_hash(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (n * 0xC2B2AE3D27D4EB4Full);
    while (n >= 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        h = (h ^ w) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
        p += 8;
        n -= 8;
    }
    if (n) {
        uint64_t w = 0;
        std::memcpy(&w, p, n);
        h = (h ^ w) * 0xC4CEB9FE1A85EC53ull;
    }
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}
inline uint64_t tok_hash(std::string_view s) { return tok_hash(s.data(), s.size()); }

/* Byte string -> id, open-addressed, keys packed in one buffer. First insert wins, as for every
 * lookup in the tokeniser: when two ids spell the same text, the merge table and every published
 * count refer to the lower one. */
class TokTable {
public:
    TokTable() = default;
    ~TokTable();
    TokTable(const TokTable&) = delete;
    TokTable& operator=(const TokTable&) = delete;
    TokTable(TokTable&& o) noexcept : rust_(o.rust_), n_(o.n_) { o.rust_ = nullptr; o.n_ = 0; }
    TokTable& operator=(TokTable&& o) noexcept;
    void    reserve(size_t n);
    bool    insert(std::string_view key, int32_t id);     /* false when the key was present */
    int32_t find(std::string_view key) const;
    size_t  size() const { return n_; }

private:
    RadRustTokTable* rust_ = nullptr;
    size_t           n_ = 0;
};

/* (left id, right id) -> (rank, id of the merged text or -1). First insert wins here too: a
 * duplicated merge keeps its lowest rank. */
class MergeTable {
public:
    MergeTable() = default;
    ~MergeTable();
    MergeTable(const MergeTable&) = delete;
    MergeTable& operator=(const MergeTable&) = delete;
    MergeTable(MergeTable&& o) noexcept : rust_(o.rust_), n_(o.n_) { o.rust_ = nullptr; o.n_ = 0; }
    MergeTable& operator=(MergeTable&& o) noexcept;
    void reserve(size_t n);
    bool insert(int32_t l, int32_t r, uint32_t rank, int32_t merged);
    /* rank, or UINT32_MAX when the pair does not merge. */
    uint32_t find(int32_t l, int32_t r, int32_t* merged) const
    ;
    size_t size() const { return n_; }

private:
    friend void bpe_merge(std::vector<struct BpeSym>&, const MergeTable&, struct BpeMergeScratch&, bool);
    RadRustMergeTable* rust_ = nullptr;
    size_t             n_ = 0;
};

/* One symbol of a word being merged: a byte span of the word and the id its text spells, or -1
 * when it spells no token (it then merges with nothing). */
struct BpeSym { uint32_t start, len; int32_t id; };

/* Words up to this many symbols are merged by linear scan; longer ones by heap. */
constexpr size_t kBpeLinearMax = 64;

/* Reusable storage for the heap merge's linked symbols and candidates. Long pre-tokens (URLs,
 * base64 and other unbroken runs) would otherwise allocate both arrays for every word in a call. */
struct BpeMergeScratch {
    RadRustBpeScratch* rust = nullptr;
    BpeMergeScratch() = default;
    ~BpeMergeScratch();
    BpeMergeScratch(const BpeMergeScratch&) = delete;
    BpeMergeScratch& operator=(const BpeMergeScratch&) = delete;
    BpeMergeScratch(BpeMergeScratch&& o) noexcept : rust(o.rust) { o.rust = nullptr; }
    BpeMergeScratch& operator=(BpeMergeScratch&& o) noexcept;
};

/* Merge `syms` in place until no adjacent pair has a rank. `force_heap` lets a test check that
 * both strategies agree. */
void bpe_merge(std::vector<BpeSym>& syms, const MergeTable& merges, BpeMergeScratch& scratch,
               bool force_heap = false);
void bpe_merge(std::vector<BpeSym>& syms, const MergeTable& merges, bool force_heap = false);

}  /* namespace rad */
