/* gbnf_mask.cpp -- thin C++ bridge to the Rust GBNF mask engine (crates/rad-sample/src/gbnf.rs). */
#include "gbnf_internal.h"
#include "sample_rust_ffi.h"

#include <chrono>
#include <cstring>
#include <new>

namespace rad {
namespace gbnf {

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
        .count();
}

/* ============================================================ the vocabulary index */

struct VocabIndex {
    RadRustGbnfSharedVocab* rust = nullptr;

    ~VocabIndex() {
        if (rust) rad_rust_gbnf_shared_vocab_free(rust);
    }
};

size_t vocab_index_bytes(const VocabIndex& x) {
    if (!x.rust) return 0;
    RadRustGbnfVocabInfo info{};
    rad_rust_gbnf_shared_vocab_info(x.rust, &info);
    return info.bytes;
}

std::shared_ptr<const VocabIndex> vocab_index_build(const VocabView& v) {
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t n = v.n_tokens() > 0 ? v.n_tokens() : 0;
    std::vector<const uint8_t*> ptrs((size_t)n);
    std::vector<size_t>         lens((size_t)n);
    std::vector<uint8_t>        eog((size_t)n);
    for (int32_t id = 0; id < n; ++id) {
        eog[(size_t)id] = v.is_eog(id) ? 1u : 0u;
        const std::string& p = v.token_piece(id);
        ptrs[(size_t)id] = reinterpret_cast<const uint8_t*>(p.data());
        lens[(size_t)id] = p.size();
    }

    auto x = std::make_shared<VocabIndex>();
    x->rust = rad_rust_gbnf_shared_vocab_build(n, ptrs.data(), lens.data(), eog.data());
    if (!x->rust) throw std::bad_alloc();

    RadRustGbnfVocabInfo info{};
    rad_rust_gbnf_shared_vocab_info(x->rust, &info);
    RAD_DEBUG("gbnf: vocabulary index over %d tokens: trie of %zu nodes, depth %u; %zu/%zu/%zu "
              "pieces resume a split character; %.1f MiB, built in %.0f ms", info.n_tokens,
              info.trie_nodes, info.trie_depth, info.resume_counts[0],
              info.resume_counts[1], info.resume_counts[2],
              (double)info.bytes / (1024.0 * 1024.0), ms_since(t0));
    return x;
}

/* ============================================================ the mask plan */

struct MaskPlan {
    const GbnfRuleSet*   rules = nullptr;
    RadRustGbnfMaskPlan* rust  = nullptr;

    ~MaskPlan() {
        if (rust) rad_rust_gbnf_plan_free(rust);
    }
};

void MaskPlanDeleter::operator()(MaskPlan* p) const { delete p; }

int plan_build(const GbnfRuleSet& R, uint32_t root, const std::shared_ptr<const VocabIndex>& vxp,
               const std::vector<std::string>* rule_names, MaskPlanPtr* out, PlanStats* stats,
               std::string* err) {
    static_assert(sizeof(GbnfElement) == sizeof(RadRustGbnfElement) &&
                  alignof(GbnfElement) == alignof(RadRustGbnfElement),
                  "GbnfElement layout mismatch");

    std::vector<const uint8_t*> name_ptrs;
    std::vector<size_t>         name_lens;
    if (rule_names) {
        name_ptrs.reserve(rule_names->size());
        name_lens.reserve(rule_names->size());
        for (const std::string& s : *rule_names) {
            name_ptrs.push_back(reinterpret_cast<const uint8_t*>(s.data()));
            name_lens.push_back(s.size());
        }
    }

    RadRustGbnfMaskPlan* rplan = nullptr;
    RadRustGbnfPlanStats rstats{};
    char err_buf[512] = "";
    const int32_t rc = rad_rust_gbnf_plan_build(
        reinterpret_cast<const RadRustGbnfElement*>(R.elems.data()), R.elems.size(),
        R.start.data(), R.start.size(),
        root, vxp ? vxp->rust : nullptr,
        rule_names ? name_ptrs.data() : nullptr,
        rule_names ? name_lens.data() : nullptr,
        rule_names ? rule_names->size() : 0,
        &rplan, &rstats,
        reinterpret_cast<uint8_t*>(err_buf), sizeof(err_buf));
    if (rc == RAD_E_FULL) throw GbnfLimit(err_buf[0] ? err_buf : "gbnf plan limit exceeded");
    if (rc < 0) {
        if (err && err_buf[0]) *err = err_buf;
        return (int)rc;
    }

    MaskPlanPtr pp(new MaskPlan());
    pp->rules = &R;
    pp->rust  = rplan;
    if (stats) {
        stats->ms        = rstats.ms;
        stats->work      = rstats.work;
        stats->classes   = rstats.classes;
        stats->keys      = rstats.keys;
        stats->max_depth = rstats.max_depth;
        stats->dense     = rstats.dense;
        stats->rem_nodes = rstats.rem_nodes;
        stats->max_rem   = rstats.max_rem;
        stats->bytes     = rstats.bytes;
    }
    *out = std::move(pp);
    return RAD_OK;
}

bool plan_step(const MaskPlan& P, const std::vector<const GbnfStack*>& stacks, PlanState* at,
               const uint32_t* cps, size_t n, GbnfStacks* out, OpWork& work) {
    struct Ctx {
        const GbnfRuleSet*                   rules;
        const std::vector<const GbnfStack*>* stacks;
        GbnfStacks*                          out;
    } ctx{ P.rules, &stacks, out };

    auto fetch_cb = +[](void* raw, const uint32_t** out_lens, const uint32_t** out_elems) {
        auto* c = static_cast<Ctx*>(raw);
        thread_local std::vector<uint32_t> tl_lens;
        thread_local std::vector<uint32_t> tl_elems;
        tl_lens.clear();
        tl_elems.clear();
        tl_lens.reserve(c->stacks->size());
        for (const GbnfStack* s : *c->stacks) {
            tl_lens.push_back((uint32_t)s->size());
            for (const GbnfElement* e : *s) tl_elems.push_back(c->rules->index(e));
        }
        *out_lens  = tl_lens.data();
        *out_elems = tl_elems.data();
    };

    auto out_cb = +[](void* raw, const uint32_t* lens, size_t n_stacks, const uint32_t* elems) {
        auto* c = static_cast<Ctx*>(raw);
        c->out->resize(n_stacks);
        const GbnfElement* base = c->rules->elems.data();
        size_t off = 0;
        for (size_t i = 0; i < n_stacks; ++i) {
            const uint32_t len = lens[i];
            (*c->out)[i].resize(len);
            for (uint32_t j = 0; j < len; ++j) (*c->out)[i][j] = base + elems[off + j];
            off += len;
        }
    };

    RadRustGbnfPlanState rat{ at->gen, at->id };
    bool same = false;
    char err_buf[512] = "";
    const int32_t rc = rad_rust_gbnf_plan_step(
        P.rust, stacks.size(), fetch_cb, out_cb, &ctx, &rat, cps, n,
        &work.used, work.limit, &same,
        reinterpret_cast<uint8_t*>(err_buf), sizeof(err_buf));
    at->gen = rat.gen;
    at->id  = rat.id;
    if (rc < 0) throw GbnfLimit(err_buf[0] ? err_buf : "gbnf step limit exceeded");
    return same;
}

int plan_fill(const MaskPlan& P, const GbnfStacks& stacks, PartialUtf8 partial, bool allow_eog,
              uint32_t* bitmask, int64_t n_words) {
    thread_local std::vector<uint32_t> tl_lens;
    thread_local std::vector<uint32_t> tl_elems;
    tl_lens.clear();
    tl_elems.clear();
    tl_lens.reserve(stacks.size());
    for (const GbnfStack& s : stacks) {
        tl_lens.push_back((uint32_t)s.size());
        for (const GbnfElement* e : s) tl_elems.push_back(P.rules->index(e));
    }
    RadRustGbnfPartialUtf8 rp{ partial.value, partial.n_remain };
    char err_buf[512] = "";
    const int32_t rc = rad_rust_gbnf_plan_fill(
        P.rust, tl_lens.data(), tl_elems.data(), stacks.size(),
        rp, allow_eog, bitmask, n_words,
        reinterpret_cast<uint8_t*>(err_buf), sizeof(err_buf));
    if (rc == RAD_E_FULL) throw GbnfLimit(err_buf[0] ? err_buf : "gbnf fill limit exceeded");
    return (int)rc;
}

}  /* namespace gbnf */
}  /* namespace rad */
