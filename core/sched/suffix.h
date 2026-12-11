/* suffix.h -- SuffixDecoding's proposal for a hybrid step selector (--draft-suffix, docs/GUIDE.md).
 *
 * SuffixDecoding (Oliaro et al., arXiv 2411.04975) drafts from a suffix tree of earlier text: for
 * the longest suffix of the current context that occurred before, it expands the tokens that
 * followed, each node scored by the product of its followers' frequencies (D, the expected number of
 * accepted tokens along its path). Here the tree is the per-request one (prompt ++ output of this
 * request; no tree over other requests), reduced to what a chain needs:
 *
 *   - the earlier occurrence comes from the existing NgramIndex (the --spec-ngram matcher): the
 *     latest earlier occurrence of the longest recurring suffix of `min_match..min_match+3` tokens;
 *   - the frequency rule comes from two count tables over `min_match`-token contexts: how often a
 *     context was followed by anything, and by each token. A proposal token at depth j has
 *     C_j = count(context_j + token_j) / count(context_j) with context_j the last `min_match`
 *     tokens of the sequence extended by the proposal so far, and the chain is cut where its path
 *     score D_j = prod C_i falls under `min_score`.
 *
 * It is a heuristic and only that: every proposed token is verified (the sampler's own draw must
 * equal it), so a collision in the tables, a stale count or a wrong match changes how many tokens a
 * step lands, never which tokens come out. The tables key on 64-bit hashes and store 32 bits of the
 * key; a clash merges two contexts' counts.
 *
 * The index is incremental: each call indexes the tokens committed since the last one, prompt
 * included at the first, so a sequence is indexed once over its lifetime. Memory is about 8 bytes a
 * token per table and per NgramIndex pattern length (4 lengths).
 */
#pragma once
#include "ngram.h"

#include <cstdint>
#include <vector>

namespace rad {

class SuffixIndex {
public:
    /* NgramIndex tries pattern lengths min_match .. min_match + kExtra, longest first: the proposal
     * follows the latest occurrence of the longest recurring suffix in that range. */
    enum { kExtra = 3, kMaxK = 12 };

    struct Out {
        int   n = 0;          /* tokens proposed */
        int   match = 0;      /* how far the match behind the proposal runs back (>= min_match) */
        float score = 0.0f;   /* D of the last proposed node: the chance the whole chain is taken */
        float expect = 0.0f;  /* sum of D along the chain: expected accepted tokens */
    };

    SuffixIndex() = default;
    ~SuffixIndex() { if (rust_) rad_rust_suffix_free(rust_); }
    SuffixIndex(const SuffixIndex&) = delete;
    SuffixIndex& operator=(const SuffixIndex&) = delete;
    SuffixIndex(SuffixIndex&& o) noexcept : rust_(o.rust_) { o.rust_ = nullptr; }
    SuffixIndex& operator=(SuffixIndex&& o) noexcept {
        if (this != &o) {
            if (rust_) rad_rust_suffix_free(rust_);
            rust_ = o.rust_;
            o.rust_ = nullptr;
        }
        return *this;
    }

    void reset(uint64_t owner = 0) {
        if (!rust_ && owner != 0) rust_ = rad_rust_suffix_new();
        if (rust_) rad_rust_suffix_reset(rust_, owner);
    }
    uint64_t owner() const { return rust_ ? rad_rust_suffix_owner(rust_) : 0; }

    Out propose(const TokenSeq& seq, uint64_t owner, int min_match, int max_rows, float min_score,
                int32_t* out) {
        Out r;
        if (min_match < 1 || min_match > kMaxK || max_rows < 1 || seq.size() <= min_match) return r;
        if (!rust_) rust_ = rad_rust_suffix_new();
        const RadRustSuffixOut ro = rad_rust_suffix_propose(
            rust_, seq.a, seq.na, seq.b, seq.nb, owner, min_match, max_rows, min_score, out);
        r.n = ro.n;
        r.match = ro.match_len;
        r.score = ro.score;
        r.expect = ro.expect;
        return r;
    }

    int64_t indexed() const { return rust_ ? rad_rust_suffix_indexed(rust_) : 0; }
    size_t  bytes() const { return rust_ ? rad_rust_suffix_bytes(rust_) : 0; }

    bool gate_should_preempt(int prop_len, int match_len, float expect, int min_match,
                             float min_expect, bool head_active, float head_exp_acc,
                             float head_cost_ms, float sfx_cost_ms, float min_gain = 1.0f) {
        if (!rust_) rust_ = rad_rust_suffix_new();
        return rad_rust_suffix_gate_should_preempt(
            rust_, prop_len, match_len, expect, min_match, min_expect, head_active, head_exp_acc,
            head_cost_ms, sfx_cost_ms, min_gain);
    }
    void gate_observe(int drafted, int accepted) {
        if (rust_) rad_rust_suffix_gate_observe(rust_, drafted, accepted);
    }
    void gate_observe_head() {
        if (rust_) rad_rust_suffix_gate_observe_head(rust_);
    }
    int burst_max() const {
        return rust_ ? rad_rust_suffix_gate_burst_max(rust_) : 12;
    }
    bool gate_cooling() const {
        return rust_ ? rad_rust_suffix_gate_cooling(rust_) : false;
    }

private:
    RadRustSuffixIndex* rust_ = nullptr;
};

}  /* namespace rad */
