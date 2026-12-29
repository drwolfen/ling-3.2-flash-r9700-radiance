/* sampler.cpp -- the sampler driver: declare the sampler ops, build the per-sequence parameter
 * array once per step, issue the chain. No sampler is implemented here; see sampler.h.
 */
#include "sampler.h"
#include "gbnf.h"
#include "sample_rust_ffi.h"
#include "../sched/draft.h"   /* RAD_SCHED_MAX_SPEC */

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace rad {

static_assert(sizeof(DeviceSampleParams) == sizeof(RadRustSampleParams) &&
              alignof(DeviceSampleParams) == alignof(RadRustSampleParams),
              "RadRustSampleParams layout mismatch");
static_assert(sizeof(RadMtpCoupleState) == sizeof(RadRustMtpCoupleState) &&
              alignof(RadMtpCoupleState) == alignof(RadRustMtpCoupleState),
              "RadRustMtpCoupleState layout mismatch");
static_assert(sizeof(TokenLogprobs) == sizeof(RadRustTokenLogprobs) &&
              alignof(TokenLogprobs) == alignof(RadRustTokenLogprobs),
              "RadRustTokenLogprobs layout mismatch");

/* ================================================================== Rust FFI callbacks */

static int32_t cb_tokenize_special(void* ctx, const uint8_t* text, size_t len,
                                   size_t* out_n, int32_t* out_first) {
    const auto* vocab = static_cast<const VocabView*>(ctx);
    std::vector<int32_t> ids;
    const int st = vocab->tokenize_special(
        std::string(reinterpret_cast<const char*>(text), len), &ids);
    if (st < 0) return st;
    *out_n = ids.size();
    *out_first = ids.empty() ? 0 : ids[0];
    return RAD_OK;
}

static int32_t cb_dry_rep_limit(const void* ctx, const int32_t* window, int32_t n) {
    return (int32_t)dry_rep_limit(*static_cast<const DryBreakers*>(ctx), window, (int)n);
}

static bool cb_dry_is_single(const void* ctx, int32_t tok) {
    return static_cast<const DryBreakers*>(ctx)->is_single(tok);
}

static int resolve_triggers(const VocabView& vocab,
                            const std::vector<SamplingParams::GrammarTrigger>& triggers,
                            std::vector<std::string>* words, std::vector<int32_t>* tokens,
                            std::string* err) {
    words->clear();
    tokens->clear();
    std::vector<RadRustSamplerTrigger> rtrig;
    rtrig.reserve(triggers.size());
    for (const auto& t : triggers) {
        rtrig.push_back({ (int32_t)t.type,
                          reinterpret_cast<const uint8_t*>(t.value.data()),
                          t.value.size() });
    }
    struct EmitCtx {
        std::vector<std::string>* words;
        std::vector<int32_t>*     tokens;
    } ectx{ words, tokens };
    auto emit_w = +[](void* ctx, const uint8_t* ptr, size_t len) {
        static_cast<EmitCtx*>(ctx)->words->emplace_back(reinterpret_cast<const char*>(ptr), len);
    };
    auto emit_t = +[](void* ctx, int32_t tok) {
        static_cast<EmitCtx*>(ctx)->tokens->push_back(tok);
    };
    char err_buf[512] = "";
    const int32_t rc = rad_rust_sampler_resolve_triggers(
        rtrig.data(), rtrig.size(), cb_tokenize_special, const_cast<VocabView*>(&vocab),
        emit_w, emit_t, &ectx, reinterpret_cast<uint8_t*>(err_buf), sizeof(err_buf));
    if (rc < 0 && err && err_buf[0]) *err = err_buf;
    return (int)rc;
}

/* ================================================================== small helpers */

void Sampler::shard_mask(uint32_t* dst) const {
    rad_rust_sampler_shard_mask(mask_full_.data(), mask_full_.size(), cfg_.vocab_off,
                                cfg_.n_vocab, cfg_.n_vocab_local, dst, mask_words_);
}

/* rad_runtime.h's RAD_B / RAD_W macros are C compound literals, legal C++ only as an extension,
 * and core code builds -Wall -Wextra clean, so operands are built the ordinary way. */
static RadOperand opd_rows(rad_buf h, int64_t rows) {
    RadOperand o{};
    o.kind = RAD_OPK_BUF;
    o.handle = h;
    o.rows = rows;
    return o;
}

static RadOperand opd_none() {
    RadOperand o{};
    o.kind = RAD_OPK_NONE;
    return o;
}

static int64_t rows_for(const SamplerConfig& c) {
    return rad_rust_sampler_rows_for(c.max_seqs, c.max_spec, c.max_tok);
}

void Sampler::attach_vocab(const VocabView* v) {
    vocab_ = v;
    think_boundary_.clear();
    if (!v) return;
    const int32_t nv = v->n_tokens();
    if (nv <= 0) return;
    think_boundary_.resize((size_t)nv, 0);
    for (int32_t id = 0; id < nv; ++id) {
        const std::string& p = v->token_piece(id);
        if (!p.empty() &&
            rad_rust_sampler_is_think_boundary_piece(
                reinterpret_cast<const uint8_t*>(p.data()), p.size()))
            think_boundary_[(size_t)id] = 1;
    }
}

/* ================================================================== declare */

int Sampler::declare(RadBuilder* b, const SamplerConfig& cfg) {
    if (!b) return RAD_E_INVAL;
    if (cfg.n_vocab <= 0 || cfg.max_seqs <= 0) {
        RAD_ERR("sampler: n_vocab=%lld max_seqs=%lld is not a configuration",
                (long long)cfg.n_vocab, (long long)cfg.max_seqs);
        return RAD_E_INVAL;
    }

    cfg_ = cfg;
    couple_ = cfg.draft_coupling;
    trav_ = cfg.draft_coupling && cfg.draft_verify_traversal;
    if (cfg_.n_vocab_local <= 0) cfg_.n_vocab_local = cfg_.n_vocab / cfg_.world_size;

    /* The staged mask covers this rank's shard; the grammar's covers the whole vocabulary.
     * `sample_mask` indexes its bitmask from bit zero over `n_vocab_local`, so handing rank 1 the
     * full mask would apply rank 0's token admissibility to it. The grammar therefore fills
     * `mask_full_` (where the "nothing admissible anywhere" check belongs) and only this rank's
     * window is staged. */
    mask_words_ = grammar_mask_words(cfg_.n_vocab_local);
    mask_full_.assign((size_t)grammar_mask_words(cfg_.n_vocab), 0u);

    const int64_t rows = rows_for(cfg_);
    const int64_t nv   = cfg_.n_vocab_local;
    if (vocab_parallel() && cfg_.max_candidates * cfg_.world_size > kSampleMergeCandidates) {
        const int64_t cap = kSampleMergeCandidates / cfg_.world_size;
        RAD_INFO("sampler: candidate width %lld a rank -> %lld: the merge of %d ranks' candidate "
                 "sets holds %lld pairs at most (top_k above %lld is refused per request)",
                 (long long)cfg_.max_candidates, (long long)cap, cfg_.world_size,
                 (long long)kSampleMergeCandidates, (long long)cap);
        cfg_.max_candidates = cap;
    }
    const int64_t ncand = cfg_.max_candidates;

    /* ---------------------------------------------------------- buffers */
    /* The staging planes are PERSIST: they are filled by an upload before any op is issued, which
     * the planner's liveness over the op list cannot see, so as TRANSIENT they would be
     * overwritten. */
    auto decl = [&](const char* name, uint32_t dt, int64_t d0, int64_t d1, int kind) -> rad_buf {
        RadBufDecl d{};
        d.dtype = dt;
        d.rank  = 2;
        d.shape[0] = d0;
        d.shape[1] = d1;
        d.kind = kind;
        d.domain = RAD_DOMAIN_DEVICE;
        return rad_decl_buffer(b, name, &d);
    };

    buf_params_ = decl("sampler.params", RAD_U32, rows,
                       (int64_t)(sizeof(DeviceSampleParams) / 4), RAD_BUF_PERSIST);
    buf_params_late_ = decl("sampler.params_late", RAD_U32, rows,
                            (int64_t)(sizeof(DeviceSampleParams) / 4), RAD_BUF_PERSIST);
    buf_hist_   = decl("sampler.history", RAD_I32, rows, cfg_.max_hist, RAD_BUF_PERSIST);
    /* One byte per history token, nonzero where the token is a whole DRY sequence breaker (never
     * penalised). Resolved on the host, which has the vocabulary. */
    buf_brk_    = decl("sampler.dry_breakers", RAD_U8, rows, cfg_.max_hist, RAD_BUF_PERSIST);
    /* The n-gram ban's per-row {n-gram length, window}. Its own tiny plane because the params row
     * is the fixed RadSampleParams wire format every sampler op shares. */
    buf_ngram_  = decl("sampler.ngram", RAD_I32, rows, 2, RAD_BUF_PERSIST);
    /* The ban's whitelist bitmask, this rank's shard, shaped like the mask plane: a SET bit
     * exempts that column. The ban op indexes it by the sampled row, not by mask_row. */
    buf_ngram_wl_ = decl("sampler.ngram_wl", RAD_U32, rows, mask_words_, RAD_BUF_PERSIST);
    buf_mask_   = decl("sampler.mask", RAD_U32, rows, mask_words_, RAD_BUF_PERSIST);
    /* The coupled state plane, one row per sampled position, PERSIST because an upload fills it
     * before the run phase issues anything. A round's state belongs to the verify row that
     * follows it, so it rides the sampler's row array. */
    if (couple_) {
        buf_couple_ = decl("sampler.mtp_couple", RAD_U32, rows, RAD_MTP_COUPLE_STATE_WORDS,
                           RAD_BUF_PERSIST);
        if (!buf_couple_) return RAD_E_NOMEM;
        if (trav_) {
            buf_trav_ = decl("sampler.mtp_trav", RAD_I32, rows, 2, RAD_BUF_PERSIST);
            if (!buf_trav_) return RAD_E_NOMEM;
        }
    }
    buf_cand_i_ = decl("sampler.cand_idx", RAD_I32, rows, ncand, RAD_BUF_TRANSIENT);
    buf_cand_v_ = decl("sampler.cand_val", RAD_F32, rows, ncand, RAD_BUF_TRANSIENT);
    if (vocab_parallel()) {
        /* sample_topk packs this rank's candidates into `pairs` as (u32 global id, f32 logit);
         * the all-gather lays every rank's pairs for a row side by side, so the merge reads one
         * row at a single stride. */
        buf_pairs_  = decl("sampler.cand_pairs", RAD_U32, rows, ncand * 2, RAD_BUF_TRANSIENT);
        buf_gather_ = decl("sampler.cand_gathered", RAD_U32, rows,
                           ncand * cfg_.world_size * 2, RAD_BUF_TRANSIENT);
    }

    /* The logprobs summary is PERSIST too: no declared op reads it (rank 0 copies it to the host
     * behind the pick), so liveness would let the candidate planes reuse its bytes. */
    buf_lp_ = decl("sampler.logprobs", RAD_F32, rows, lp_width(), RAD_BUF_PERSIST);
    if (vocab_parallel())
        buf_lp_g_ = decl("sampler.logprobs_gathered", RAD_F32, rows,
                         lp_width() * cfg_.world_size, RAD_BUF_PERSIST);

    if (!buf_params_ || !buf_params_late_ || !buf_hist_ || !buf_brk_ || !buf_ngram_ ||
        !buf_ngram_wl_ || !buf_mask_ ||
        !buf_cand_i_ || !buf_cand_v_ || !buf_lp_ ||
        (vocab_parallel() && (!buf_pairs_ || !buf_gather_ || !buf_lp_g_))) {
        RAD_ERR("sampler: a staging buffer failed to declare");
        return RAD_E_NOMEM;
    }

    /* ---------------------------------------------------------- ops */
    /* Every op is declared unconditionally and may fail to resolve; check_request refuses the
     * requests that need a missing one. `M` is ranged over sampled positions, so a kernel may
     * specialise for one row versus a batch of 256 (spec §2.2). */
    auto op_vocab = [&](const char* name) -> rad_op {
        RadParam p[2] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)nv, 0, nullptr },
        };
        return rad_decl_op(b, name, p, 2, nullptr, 0);
    };
    /* `vocab_off` for the three stages that map between token ids and this rank's columns:
     * top-k (column to id), penalties and DRY (history id to column). Declared only when the
     * vocabulary is sharded. */
    auto op_vocab_off = [&](const char* name) -> rad_op {
        if (!vocab_parallel())
            return op_vocab(name);
        RadParam p[3] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)nv, 0, nullptr },
            RadParam{ "vocab_off", RAD_P_INT, (long long)cfg_.vocab_off, 0, nullptr },
        };
        return rad_decl_op(b, name, p, 3, nullptr, 0);
    };
    /* Stages after top-k work on the candidate set, so their geometry is the candidate width. */
    auto op_cand = [&](const char* name) -> rad_op {
        RadParam p[2] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_cand", RAD_P_INT, (long long)ncand, 0, nullptr },
        };
        return rad_decl_op(b, name, p, 2, nullptr, 0);
    };

    op_penalties_ = op_vocab_off("sample_penalties");
    op_dry_       = op_vocab_off("sample_dry");
    op_ngram_ban_ = op_vocab_off("sample_ngram_ban");
    op_temp_      = op_vocab("sample_temp");
    op_mask_      = op_vocab("sample_mask");
    op_topk_      = op_vocab_off("sample_topk");
    op_argmax_    = op_vocab("sample_argmax");

    op_topp_      = op_cand("sample_topp");
    op_minp_      = op_cand("sample_minp");
    op_typical_   = op_cand("sample_typical");
    op_xtc_       = op_cand("sample_xtc");
    op_pick_      = op_cand("sample_pick");
    /* The coupled verify, over the candidate plane the pick read. A row with no bound state keeps
     * the pick's token; a step with no bound row does not issue it. */
    if (couple_) {
        RadParam pc[3] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_cand", RAD_P_INT, (long long)ncand, 0, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)cfg_.n_vocab, 0, nullptr },
        };
        if (trav_) {
            op_trav_ = rad_decl_op(b, "mtp_trav_verify", pc, 3, nullptr, 0);
            if (!op_trav_) return RAD_E_NOKERNEL;
        } else {
            op_couple_ = rad_decl_op(b, "mtp_couple_verify", pc, 3, nullptr, 0);
            if (!op_couple_) return RAD_E_NOKERNEL;
        }
        /* No rad_op_reads: the other sampler ops declare no lists, and a list on this op alone
         * would narrow the candidate planes' lifetime to it and refuse the first sample_topk. */
    }
    /* The temperature kernel again, over the candidate plane: `n_vocab` is only a row length to
     * it, so the candidate width works. */
    {
        RadParam p[2] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)ncand, 0, nullptr },
        };
        op_temp_late_ = rad_decl_op(b, "sample_temp", p, 2, nullptr, 0);
    }

    if (vocab_parallel()) {
        /* Each rank reduces its own shard and only the candidate sets are gathered: 2 KiB at
         * k=64 and world_size=4, versus ~148 MiB for full logits (spec §9). */
        RadParam ag[4] = {
            RadParam{ "world_size", RAD_P_INT, (long long)cfg_.world_size, 0, nullptr },
            RadParam{ "numel", RAD_P_INT, (long long)(rows * ncand * 2), 0, nullptr },
            RadParam{ "dtype", RAD_P_STR, 0, 0, "f32" },
            /* Row-interleaved, so each position's pairs from every rank are adjacent. */
            RadParam{ "row", RAD_P_INT, (long long)(ncand * 2), 0, nullptr },
        };
        op_allgather_ = rad_decl_op(b, "all_gather", ag, 4, nullptr, 0);
        op_merge_     = op_cand("sample_merge_topk");
    }

    /* The raw-distribution summary, at a width that fits every request's top_logprobs. If it
     * does not resolve, check_request refuses only requests that ask for logprobs. */
    {
        RadParam p[4] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)nv, 0, nullptr },
            RadParam{ "k", RAD_P_INT, (long long)kLpK, 0, nullptr },
            RadParam{ "vocab_off", RAD_P_INT, (long long)cfg_.vocab_off, 0, nullptr },
        };
        op_logprobs_ = rad_decl_op(b, "sample_logprobs", p, vocab_parallel() ? 4 : 3, nullptr, 0);
    }
    if (vocab_parallel()) {
        /* Each rank summarises its own shard; rank 0 merges them on the host. Laid out side by
         * side, like the candidate pairs. */
        RadParam ag[4] = {
            RadParam{ "world_size", RAD_P_INT, (long long)cfg_.world_size, 0, nullptr },
            RadParam{ "numel", RAD_P_INT, (long long)(rows * lp_width()), 0, nullptr },
            RadParam{ "dtype", RAD_P_STR, 0, 0, "f32" },
            RadParam{ "row", RAD_P_INT, (long long)lp_width(), 0, nullptr },
        };
        op_lp_gather_ = rad_decl_op(b, "all_gather", ag, 4, nullptr, 0);
        if (!op_lp_gather_) op_logprobs_ = RAD_NULL_HANDLE;
    }

    RAD_TRY(stage_alloc());
    declared_ = true;

    RAD_INFO("sampler: %lld-token vocabulary (%lld this rank), %lld rows%s, %lld mask words "
             "(%s per row)", (long long)cfg_.n_vocab, (long long)nv, (long long)rows,
             rows < cfg_.max_seqs * (int64_t)(cfg_.max_spec + 1) ? " (the step's token bound)" : "",
             (long long)mask_words_, humanb(mask_words_ * 4).c_str());
    return RAD_OK;
}

int Sampler::stage_alloc() {
    const int64_t rows = rows_for(cfg_);
    /* At most one entry per request; reserved here so a coupled step never allocates. */
    couple_build_.seqs.reserve((size_t)cfg_.max_seqs);

    /* Pinned: uploaded every step, and a pageable source turns the async copy into a staged one
     * with a host bounce (spec §8). */
    params_stage_ = (DeviceSampleParams*)rad_dev_alloc(
        rows * (int64_t)sizeof(DeviceSampleParams), RAD_MEM_HOST_PINNED);
    greedy_stage_ = (DeviceSampleParams*)rad_dev_alloc(
        rows * (int64_t)sizeof(DeviceSampleParams), RAD_MEM_HOST_PINNED);
    late_stage_   = (DeviceSampleParams*)rad_dev_alloc(
        rows * (int64_t)sizeof(DeviceSampleParams), RAD_MEM_HOST_PINNED);
    greedy_ready_ = false;
    hist_stage_   = (int32_t*)rad_dev_alloc(rows * cfg_.max_hist * 4, RAD_MEM_HOST_PINNED);
    brk_stage_    = (uint8_t*)rad_dev_alloc(rows * cfg_.max_hist, RAD_MEM_HOST_PINNED);
    ngram_stage_  = (int32_t*)rad_dev_alloc(rows * 2 * 4, RAD_MEM_HOST_PINNED);
    ngram_wl_stage_ = (uint32_t*)rad_dev_alloc(rows * mask_words_ * 4, RAD_MEM_HOST_PINNED);
    mask_stage_   = (uint32_t*)rad_dev_alloc(rows * mask_words_ * 4, RAD_MEM_HOST_PINNED);
    /* The coupled rows, pinned: uploaded every coupled step, and a pageable source would turn the
     * async copy into a staged one with a host bounce (spec §8). */
    if (couple_)
        couple_stage_ = (RadMtpCoupleState*)rad_dev_alloc(
            rows * (int64_t)sizeof(RadMtpCoupleState), RAD_MEM_HOST_PINNED);
    if (trav_)
        trav_stage_ = (int32_t*)rad_dev_alloc(rows * 2 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);

    /* Logprobs readback; only rank 0 reads it. */
    if (cfg_.rank == 0) {
        const int64_t w = lp_width() * (vocab_parallel() ? cfg_.world_size : 1);
        lp_host_    = (float*)rad_dev_alloc(rows * w * 4, RAD_MEM_HOST_PINNED);
        lp_ci_host_ = (int32_t*)rad_dev_alloc(rows * cfg_.max_candidates * 4, RAD_MEM_HOST_PINNED);
        lp_cv_host_ = (float*)rad_dev_alloc(rows * cfg_.max_candidates * 4, RAD_MEM_HOST_PINNED);
        if (!lp_host_ || !lp_ci_host_ || !lp_cv_host_) {
            RAD_ERR("sampler: could not pin %s for the logprobs readback",
                    humanb(rows * (w + 2 * cfg_.max_candidates) * 4).c_str());
            stage_free();
            return RAD_E_NOMEM;
        }
    }

    if (!params_stage_ || !greedy_stage_ || !late_stage_ || !hist_stage_ || !brk_stage_ ||
        !ngram_stage_ || !ngram_wl_stage_ || !mask_stage_ || (couple_ && !couple_stage_) ||
        (trav_ && !trav_stage_)) {
        RAD_ERR("sampler: could not pin %s of staging",
                humanb(rows * (3 * (int64_t)sizeof(DeviceSampleParams) + cfg_.max_hist * 5 +
                               mask_words_ * 8 + 8)).c_str());
        stage_free();
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

void Sampler::stage_free() {
    if (params_stage_) rad_dev_free(params_stage_, RAD_MEM_HOST_PINNED);
    if (greedy_stage_) rad_dev_free(greedy_stage_, RAD_MEM_HOST_PINNED);
    if (late_stage_)   rad_dev_free(late_stage_,   RAD_MEM_HOST_PINNED);
    if (hist_stage_)   rad_dev_free(hist_stage_,   RAD_MEM_HOST_PINNED);
    if (brk_stage_)    rad_dev_free(brk_stage_,    RAD_MEM_HOST_PINNED);
    if (ngram_stage_)    rad_dev_free(ngram_stage_,    RAD_MEM_HOST_PINNED);
    if (ngram_wl_stage_) rad_dev_free(ngram_wl_stage_, RAD_MEM_HOST_PINNED);
    if (mask_stage_)   rad_dev_free(mask_stage_,   RAD_MEM_HOST_PINNED);
    if (couple_stage_) rad_dev_free(couple_stage_, RAD_MEM_HOST_PINNED);
    couple_stage_ = nullptr;
    if (trav_stage_) rad_dev_free(trav_stage_, RAD_MEM_HOST_PINNED);
    trav_stage_ = nullptr;
    if (lp_host_)      rad_dev_free(lp_host_,      RAD_MEM_HOST_PINNED);
    if (lp_ci_host_)   rad_dev_free(lp_ci_host_,   RAD_MEM_HOST_PINNED);
    if (lp_cv_host_)   rad_dev_free(lp_cv_host_,   RAD_MEM_HOST_PINNED);
    lp_host_      = nullptr;
    lp_ci_host_   = nullptr;
    lp_cv_host_   = nullptr;
    params_stage_ = nullptr;
    greedy_stage_ = nullptr;
    late_stage_   = nullptr;
    cur_stage_    = nullptr;
    hist_stage_   = nullptr;
    brk_stage_    = nullptr;
    ngram_stage_    = nullptr;
    ngram_wl_stage_ = nullptr;
    mask_stage_   = nullptr;
}

Sampler::~Sampler() { stage_free(); }

/* ================================================================== admission */

static bool penalties_on(const SamplingParams& sp) {
    return rad_rust_sampler_penalties_on(sp.penalty_last_n, sp.rep_penalty,
                                         sp.freq_penalty, sp.pres_penalty);
}

static bool dry_on(const SamplingParams& sp) {
    return rad_rust_sampler_dry_on(sp.dry_multiplier, sp.dry_base, sp.dry_penalty_last_n);
}

static bool ngram_ban_on(const SamplingParams& sp) {
    return rad_rust_sampler_ngram_ban_on(sp.ngram_ban_n);
}

int Sampler::check_request(const SamplingParams& sp, std::string* why) const {
    std::vector<RadRustSamplerTrigger> rtrig;
    rtrig.reserve(sp.grammar_triggers.size());
    for (const auto& t : sp.grammar_triggers) {
        rtrig.push_back({ (int32_t)t.type,
                          reinterpret_cast<const uint8_t*>(t.value.data()),
                          t.value.size() });
    }
    RadRustSamplerAdmitSpec spec{};
    spec.temp               = sp.temp;
    spec.top_p              = sp.top_p;
    spec.min_p              = sp.min_p;
    spec.typical_p          = sp.typical_p;
    spec.rep_penalty        = sp.rep_penalty;
    spec.freq_penalty       = sp.freq_penalty;
    spec.pres_penalty       = sp.pres_penalty;
    spec.xtc_probability    = sp.xtc_probability;
    spec.xtc_threshold      = sp.xtc_threshold;
    spec.dry_multiplier     = sp.dry_multiplier;
    spec.dry_base           = sp.dry_base;
    spec.top_k              = sp.top_k;
    spec.penalty_last_n     = sp.penalty_last_n;
    spec.dry_allowed_length = sp.dry_allowed_length;
    spec.dry_penalty_last_n = sp.dry_penalty_last_n;
    spec.ngram_ban_n        = sp.ngram_ban_n;
    spec.ngram_window       = sp.ngram_window;
    spec.n_probs            = sp.n_probs;
    spec.thinking_budget    = sp.thinking_budget;
    spec.dry_breakers_count = sp.dry_seq_breakers.size();
    spec.has_grammar        = !sp.grammar.empty();
    spec.grammar_lazy       = sp.grammar_lazy;
    spec.temp_last          = sp.temp_last;
    spec.max_candidates     = cfg_.max_candidates;
    spec.vocab_parallel     = vocab_parallel();
    spec.has_vocab          = vocab_ != nullptr;
    spec.has_op_logprobs    = op_logprobs_ != RAD_NULL_HANDLE;
    spec.has_op_argmax      = op_argmax_ != RAD_NULL_HANDLE;
    spec.has_op_temp        = op_temp_ != RAD_NULL_HANDLE;
    spec.has_op_pick        = op_pick_ != RAD_NULL_HANDLE;
    spec.has_op_topk        = op_topk_ != RAD_NULL_HANDLE;
    spec.has_op_topp        = op_topp_ != RAD_NULL_HANDLE;
    spec.has_op_minp        = op_minp_ != RAD_NULL_HANDLE;
    spec.has_op_typical     = op_typical_ != RAD_NULL_HANDLE;
    spec.has_op_xtc         = op_xtc_ != RAD_NULL_HANDLE;
    spec.has_op_temp_late   = op_temp_late_ != RAD_NULL_HANDLE;
    spec.has_op_dry         = op_dry_ != RAD_NULL_HANDLE;
    spec.has_op_ngram_ban   = op_ngram_ban_ != RAD_NULL_HANDLE;
    spec.has_op_mask        = op_mask_ != RAD_NULL_HANDLE;
    spec.has_op_penalties   = op_penalties_ != RAD_NULL_HANDLE;
    spec.triggers           = rtrig.data();
    spec.n_triggers         = rtrig.size();

    char err_buf[512] = "";
    const int32_t rc = rad_rust_sampler_check_request(
        &spec, cb_tokenize_special, const_cast<VocabView*>(vocab_),
        reinterpret_cast<uint8_t*>(err_buf), sizeof(err_buf));
    if (rc < 0 && why && err_buf[0]) *why = err_buf;
    return (int)rc;
}

int Sampler::begin_request(uint64_t req_id, const SamplingParams& sp, std::string* err) {
    SeqState st;

    if (!sp.grammar.empty()) {
        if (!vocab_) {
            if (err) *err = "no vocabulary attached";
            return RAD_E_STATE;
        }
        GrammarSpec spec;
        spec.kind = GrammarKind::Gbnf;
        spec.text = sp.grammar;
        spec.root = "root";
        spec.lazy = sp.grammar_lazy;
        /* Only an eager grammar replays the generation prompt prefix: its root describes the
         * whole assistant turn, which opens with text already in the prompt. A lazy grammar's
         * root starts at its trigger (e.g. `<tool_call>`) and would fail on that prefix. */
        spec.prefix = sp.grammar_lazy ? std::string() : sp.grammar_prefix;
        RAD_TRY(resolve_triggers(*vocab_, sp.grammar_triggers, &spec.trigger_words,
                                 &spec.trigger_tokens, err));
        RAD_TRY(grammar_create(spec, *vocab_, &st.grammar, err));
    }

    /* Breakers are optional; DRY runs without them, as llama.cpp's does. They only cap how far
     * back a repeat is counted and exempt whole-breaker tokens. */
    if (dry_on(sp) && !sp.dry_seq_breakers.empty()) {
        if (!vocab_) {
            if (err) *err = "DRY needs a vocabulary to resolve its sequence breakers";
            return RAD_E_STATE;
        }
        /* Once per request: a full vocabulary scan per breaker costs milliseconds at a 151K
         * vocab. */
        const int s = dry_prepare_breakers(*vocab_, sp.dry_seq_breakers, &st.dry,
                                           kDryBreakerMaxTail);
        if (s < 0) {
            if (err) *err = "a DRY sequence breaker could not be resolved against the vocabulary";
            return s;
        }
    }

    st.think.start(sp.reasoning);
    st.think_start_out = sp.reasoning.starts_open ? 0 : -1;
    st.dry_floor = 0;
    st.track_think = sp.reasoning.known();
    st.reasoning = sp.reasoning;
    st.accept_think.start(sp.reasoning);
    seqs_[req_id] = std::move(st);
    return RAD_OK;
}

void Sampler::end_request(uint64_t req_id) { seqs_.erase(req_id); }
bool Sampler::has_request(uint64_t req_id) const { return seqs_.find(req_id) != seqs_.end(); }

std::vector<uint64_t> Sampler::take_failed() {
    std::vector<uint64_t> v;
    v.swap(failed_);
    return v;
}

int Sampler::accept_token(uint64_t req_id, int32_t token) {
    auto it = seqs_.find(req_id);
    if (it == seqs_.end()) return RAD_OK;      /* no grammar, nothing to advance */
    bool allow_trigger = true;
    if (it->second.track_think) {
        allow_trigger = !it->second.accept_think.inside();
        it->second.accept_think.push(it->second.reasoning, token);
    }
    if (!it->second.grammar) return RAD_OK;
    /* Timed at Debug, like build_step: runs once per accepted token per rank on the step thread,
     * so it is wall time on every constrained token. */
    if ((int)log_level() < (int)Log::Debug)
        return it->second.grammar->accept_token(token, allow_trigger);
    const auto t0 = std::chrono::steady_clock::now();
    const int s = it->second.grammar->accept_token(token, allow_trigger);
    accept_us_ += std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - t0).count();
    if (++accept_n_ == 256) {
        RAD_DEBUG("sampler: grammar accept_token %.3f ms mean over 256", accept_us_ / 256000.0);
        accept_us_ = 0; accept_n_ = 0;
    }
    return s;
}

/* A constraining grammar does not rule out speculation: build_step masks draft position i
 * against the state after drafts 0..i-1 (on a tree, after row i's ancestors) and then rewinds.
 * Only a backend that cannot rewind is refused. */
bool Sampler::allows_speculation(uint64_t req_id) const {
    auto it = seqs_.find(req_id);
    if (it == seqs_.end() || !it->second.grammar) return true;
    return !it->second.grammar->constrains() || it->second.grammar->can_speculate();
}

bool Sampler::speculation_fixed(uint64_t req_id) const {
    auto it = seqs_.find(req_id);
    return it != seqs_.end() && (!it->second.grammar || it->second.grammar->can_speculate());
}

/* ================================================================== the step path */

/* Every state must name this request and its own round: one from another request or round would
 * couple against a Q this step never drew. */
int Sampler::set_mtp_couple(uint64_t req_id, const RadMtpCoupleState* states, int n) {
    if (!couple_ || n < 0 || n > RAD_MTP_COUPLE_MAX_ROUNDS || (n && !states)) return RAD_E_STATE;
    const auto it = seqs_.find(req_id);
    if (it == seqs_.end()) return RAD_E_NOTFOUND;
    for (int i = 0; i < n; ++i)
        if (states[i].draw.seq != req_id || states[i].round != i + 1) return RAD_E_STATE;
    SeqState& s = it->second;
    for (int i = 0; i < n; ++i) s.couple[i] = states[i];
    s.couple_n = n;
    return RAD_OK;
}

static float read_think_max_frac() {
    const char* ev = std::getenv("RADIANCE_THINK_MAX_FRAC");
    if (!ev || !*ev) return 0.0f;
    char* endp = nullptr;
    const float v = std::strtof(ev, &endp);
    return (endp != ev && v > 0.0f) ? v : 0.0f;
}

int Sampler::build_step(const std::vector<Request*>& reqs, int64_t step) {
    if (!declared_) return RAD_E_STATE;

    const auto t_build = std::chrono::steady_clock::now();
    const int64_t cap = rows_for(cfg_);
    const float think_max_frac = read_think_max_frac();
    n_seq_ = 0;
    any_brk_ = false;
    any_late_ = false;
    any_ngram_ = false;
    any_ngram_wl_ = false;
    any_couple_ = false;
    cur_stage_ = params_stage_;
    lp_rows_.clear();
    /* The evidence snapshot this build owns; build_greedy never touches it. */
    couple_build_.step = step;
    couple_build_.rows = 0;
    couple_build_.seqs.clear();

    for (Request* r : reqs) {
        if (!r) continue;
        const SamplingParams& sp = r->sp;
        const int n_pos = r->n_draft + 1;

        if (n_pos > 1 && !allows_speculation(r->id)) {
            RAD_ERR("sampler: request %llu has %d draft tokens and a constraining grammar that "
                    "cannot snapshot its state; the scheduler must decode it a token at a time "
                    "(allows_speculation)", (unsigned long long)r->id, r->n_draft);
            return RAD_E_UNSUPPORTED;
        }

        if (n_seq_ + n_pos > cap) {
            RAD_ERR("sampler: %lld sampled positions exceeds the %lld the arena was sized for",
                    (long long)(n_seq_ + n_pos), (long long)cap);
            return RAD_E_FULL;
        }

        const int64_t n_prompt = (int64_t)r->prompt.size();
        const int64_t n_out    = (int64_t)r->output.size();
        const bool    pen      = penalties_on(sp);
        const bool    dry      = dry_on(sp);
        const bool    ngram    = ngram_ban_on(sp);

        auto it = seqs_.find(r->id);
        SeqState* st = it == seqs_.end() ? nullptr : &it->second;
        const DryBreakers* brk = st && !st->dry.empty() ? &st->dry : nullptr;

        /* The window is walked, then rewound: position k is masked against the state after
         * accepting drafts 0..k-1. The push happens even when the grammar is not yet
         * constraining, because a draft can fire a lazy grammar's trigger mid-window.
         *
         * `dead` is not a failure: a draft the grammar forbids will be rejected at verification
         * and every later position discarded, so masking stops for the rest of the window. */
        GrammarBackend* gr = st && st->grammar ? st->grammar.get() : nullptr;
        /* A tree (rad_drafter_tree) is walked per row instead: row k's prefix is its ancestors,
         * not drafts 0..k-1, so each row pushes the committed state, advances over its own path,
         * is masked, and rolls back. A refused ancestor kills that row only: verification never
         * reaches it, while a sibling's path may still be admissible. */
        const int32_t* tpar = r->draft_parent;
        const bool walk = gr && n_pos > 1 && !tpar;
        const bool walk_tree = gr && n_pos > 1 && tpar;
        if (walk) gr->push_state();
        bool dead = false;

        /* The reasoning budget is walked over the window like the grammar: position k is
         * judged by the committed reply plus drafts 0..k-1. */
        const int32_t eff_think_budget =
            effective_thinking_budget(sp.thinking_budget, r->max_tokens, think_max_frac);
        const bool budget = st && eff_think_budget >= 0 && sp.reasoning.known();
        const bool track_think = st && sp.reasoning.known();
        const bool dry_gen_only         = rad_rust_sampler_dry_gen_only();
        const bool dry_reset_think      = rad_rust_sampler_dry_reset_on_think_close();
        const bool dry_skip_constrained = rad_rust_sampler_dry_skip_constrained();
        const bool dry_skip_think       = rad_rust_sampler_dry_skip_think();
        const bool pen_skip_think       = rad_rust_sampler_pen_skip_think();
        ReasoningCount think;
        if (track_think) {
            if (st->think_seen > (size_t)n_out) {
                st->think.start(sp.reasoning);
                st->think_seen = 0;
                st->think_start_out = sp.reasoning.starts_open ? 0 : -1;
                st->dry_floor = 0;
            }
            for (; st->think_seen < (size_t)n_out; ++st->think_seen) {
                const auto prev_st = st->think.st;
                st->think.push(sp.reasoning, r->output[st->think_seen]);
                if (prev_st == ReasoningCount::Lead && st->think.st == ReasoningCount::Think) {
                    st->think_start_out = (int64_t)st->think_seen + 1;
                } else if (prev_st == ReasoningCount::Think &&
                           st->think.st == ReasoningCount::Done && dry_reset_think) {
                    st->dry_floor = n_prompt + (int64_t)st->think_seen + 1;
                }
            }
            think = st->think;
        }
        const bool think_frozen =
            track_think && think.inside() && st->think_start_out >= 0 && n_out > st->think_start_out &&
            rad_rust_sampler_think_freeze(r->output.data() + st->think_start_out,
                                          n_out - st->think_start_out);
        const bool walk_think =
            budget || think_frozen || ((dry_skip_think || pen_skip_think || gr) && track_think);
        const ReasoningCount think0 = think;
        /* --draft-verify block: the chain rows bound from round 1 on, consecutively, are one block
         * (abi/rad_mtp_block.h); each carries the block's length in `blk` so the verify's round-1
         * row decides them together. */
        int64_t blk_row0 = -1;
        int     blk_len = 0;

        for (int k = 0; k < n_pos; ++k) {
            int32_t anc[RAD_SCHED_MAX_SPEC];
            int32_t dk = 0;
            const int64_t row = n_seq_++;
            rad_rust_sampler_build_ancestors(
                k, r->draft, tpar, anc, &dk, trav_ ? (trav_stage_ + 2 * row) : nullptr, row);
            const ReasoningCount think_prev = think;
            if (walk && k > 0 && !dead) {
                const bool allow_trig = !track_think || !think_prev.inside();
                if (gr->accept_token(r->draft[k - 1], allow_trig) < 0) dead = true;
            }
            bool row_dead = false;   /* a tree row whose path the grammar refuses */
            bool pushed   = false;
            if (walk_tree && dk > 0) {
                RAD_TRY(gr->push_state());
                pushed = true;
                ReasoningCount tt = think0;
                for (int32_t t = 0; t < dk && !row_dead; ++t) {
                    const bool allow_trig = !track_think || !tt.inside();
                    if (walk_think) tt.push(sp.reasoning, anc[t]);
                    row_dead = gr->accept_token(anc[t], allow_trig) < 0;
                }
            }
            if (walk_think && tpar) {
                think = think0;
                for (int32_t t = 0; t < dk; ++t) think.push(sp.reasoning, anc[t]);
            } else if (walk_think && k > 0) {
                think.push(sp.reasoning, r->draft[k - 1]);
            }
            if (couple_) {
                couple_stage_[row] = RadMtpCoupleState{};
                const auto sit = seqs_.find(r->id);
                if (sit != seqs_.end() && !sp.greedy() && r->draft && !r->draft_suffix &&
                    k + 1 < n_pos && k < sit->second.couple_n) {
                    const RadMtpCoupleState& c = sit->second.couple[k];
                    if (rad_rust_sampler_couple_bind(
                            reinterpret_cast<const RadRustMtpCoupleState*>(&c), r->id, sp.seed,
                            (uint64_t)n_out, k, r->draft[k], cfg_.n_vocab)) {
                        couple_stage_[row] = c;
                        if (cfg_.draft_verify_block && !tpar) {
                            if (k == 0) { blk_row0 = row; blk_len = 0; }
                            if (blk_row0 >= 0 && k == blk_len) {
                                ++blk_len;
                                for (int64_t j = blk_row0; j <= row; ++j) couple_stage_[j].blk = blk_len;
                            }
                        }
                        any_couple_ = true;
                        ++couple_build_.rows;
                        auto& q = couple_build_.seqs;
                        size_t j = 0;
                        while (j < q.size() && q[j].first != r->id) ++j;
                        if (j == q.size()) q.emplace_back(r->id, 1);
                        else               ++q[j].second;
                    }
                }
            }

            const bool constrained_row   = gr && !dead && !row_dead && gr->constrains();
            const bool clean_constrained = constrained_row && dry_skip_constrained;
            const bool skip_dry_think    = dry_skip_think && track_think && think.inside();
            const bool skip_pen_think    = pen_skip_think && track_think && think.inside();

            DeviceSampleParams& p = params_stage_[row];
            RadRustSamplerStageRowIn sr{};
            sr.row                = row;
            sr.seed               = sp.seed;
            sr.n_out              = n_out;
            sr.dk                 = dk;
            sr.vocab_off          = cfg_.vocab_off;
            sr.n_vocab_local      = cfg_.n_vocab_local;
            sr.max_hist           = cfg_.max_hist;
            sr.mask_words         = mask_words_;
            sr.vocab_parallel     = vocab_parallel();
            sr.temp               = sp.temp;
            sr.top_p              = sp.top_p;
            sr.min_p              = sp.min_p;
            sr.typical_p          = sp.typical_p;
            sr.rep_penalty        = sp.rep_penalty;
            sr.freq_penalty       = sp.freq_penalty;
            sr.pres_penalty       = sp.pres_penalty;
            sr.xtc_probability    = sp.xtc_probability;
            sr.xtc_threshold      = sp.xtc_threshold;
            sr.dry_multiplier     = sp.dry_multiplier;
            sr.dry_base           = sp.dry_base;
            sr.top_k              = sp.top_k;
            sr.penalty_last_n     = sp.penalty_last_n;
            sr.dry_allowed_length = sp.dry_allowed_length;
            sr.dry_penalty_last_n = sp.dry_penalty_last_n;
            sr.ngram_ban_n        = (int32_t)sp.ngram_ban_n;
            sr.ngram_window       = (int32_t)sp.ngram_window;
            sr.n_probs            = sp.n_probs;
            sr.greedy             = sp.greedy();
            sr.temp_last          = sp.temp_last;
            sr.pen                = pen && !clean_constrained && !skip_pen_think;
            sr.dry                = dry && !clean_constrained && !skip_dry_think;
            sr.ngram              = ngram;
            sr.prompt             = r->prompt.data();
            sr.n_prompt           = n_prompt;
            sr.output             = r->output.data();
            sr.anc                = anc;
            sr.ngram_whitelist    = sp.ngram_whitelist.data();
            sr.ngram_wl_len       = sp.ngram_whitelist.size();
            sr.brk_ctx            = brk;
            sr.brk_singles        = brk ? brk->singles.data() : nullptr;
            sr.brk_singles_len    = brk ? brk->singles.size() : 0;
            sr.rep_limit_cb       = cb_dry_rep_limit;
            sr.is_single_cb       = cb_dry_is_single;
            sr.dry_floor          = std::max<int64_t>(dry_gen_only ? n_prompt : 0, st ? st->dry_floor : 0);

            RadRustSamplerStageRowOut sro{};
            rad_rust_sampler_stage_row(
                &sr,
                reinterpret_cast<RadRustSampleParams*>(&p),
                reinterpret_cast<RadRustSampleParams*>(&late_stage_[row]),
                ngram_stage_ + 2 * row,
                ngram_wl_stage_ + row * mask_words_,
                hist_stage_ + row * cfg_.max_hist,
                brk_stage_ + row * cfg_.max_hist,
                &sro);
            any_brk_      |= sro.any_brk;
            any_late_     |= sro.any_late;
            any_ngram_    |= sro.any_ngram;
            any_ngram_wl_ |= sro.any_ngram_wl;
            const bool want_lp = sp.n_probs >= 0;

            if (constrained_row) {
                uint32_t* dst = mask_stage_ + row * mask_words_;
                int s;
                /* Mask cost, reported at Debug per 256 masks (mean and worst). It runs on the
                 * scheduler thread while the rank threads wait at the barrier. */
                const bool   inst = (int)log_level() >= (int)Log::Debug;
                const auto   t0   = std::chrono::steady_clock::now();
                /* Memo hits and computed masks are told apart by the grammar's walk counter, not
                 * by duration: a computed mask can be as fast as a memo hit on a large
                 * vocabulary. */
                const uint64_t w0 = inst ? st->grammar->masks_walked() : 0;
                if (!vocab_parallel()) {
                    s = st->grammar->fill_mask(dst, mask_words_);
                } else {
                    s = st->grammar->fill_mask(mask_full_.data(), (int64_t)mask_full_.size());
                    if (s >= 0) shard_mask(dst);
                }
                if (inst) {
                    const double us = std::chrono::duration<double, std::micro>(
                                          std::chrono::steady_clock::now() - t0).count();
                    mask_us_ += us;
                    mask_worst_us_ = std::max(mask_worst_us_, us);
                    if (st->grammar->masks_walked() != w0) { ++mask_slow_; mask_walk_us_ += us; }
                    else                                     ++mask_fast_;
                    if (++mask_us_n_ == 256) {
                        /* Mean per computed mask is what a new state costs; the overall mean
                         * is dominated by memo hits. */
                        RAD_DEBUG("sampler: grammar mask %.2f ms mean, %.2f ms worst over 256; "
                                  "%lld memo hits, %lld computed at %.2f ms mean (%lld vocab, "
                                  "%lld words)",
                                  mask_us_ / 256000.0, mask_worst_us_ / 1000.0,
                                  (long long)mask_fast_, (long long)mask_slow_,
                                  mask_slow_ ? mask_walk_us_ / (1000.0 * (double)mask_slow_) : 0.0,
                                  (long long)cfg_.n_vocab, (long long)mask_words_);
                        mask_us_ = 0; mask_us_n_ = 0; mask_worst_us_ = 0;
                        mask_fast_ = 0; mask_slow_ = 0; mask_walk_us_ = 0.0;
                    }
                }
                if (s < 0 && k > 0) {
                    /* At a draft position this only means a draft is wrong; verification
                     * rejects at or before here, so stop masking the rest of the window. On a
                     * tree only this row's path is wrong; its siblings are masked on. */
                    if (!tpar) dead = true;
                } else if (s < 0) {
                    /* A dead grammar fails its request, not the step: an error status would stop
                     * the step loop for every client. The row stays unmasked and the engine
                     * cancels the request. */
                    RAD_WARN("sampler: request %llu has no admissible token under its grammar; "
                             "failing that request", (unsigned long long)r->id);
                    failed_.push_back(r->id);
                } else {
                    p.mask_row = (int32_t)row;
                    p.flags |= RAD_SP_MASK;
                    if ((int)log_level() >= (int)Log::Trace) {
                        /* Tokens the grammar allows on this rank. Zero is legal under sharding,
                         * when the admissible set lives on another rank. */
                        int64_t bits = 0;
                        for (int64_t w = 0; w < mask_words_; ++w)
                            bits += __builtin_popcount(dst[w]);
                        RAD_TRACE("sampler: req %llu row %lld mask allows %lld of %lld local "
                                  "tokens (vocab_off %lld)", (unsigned long long)r->id,
                                  (long long)row, (long long)bits,
                                  (long long)cfg_.n_vocab_local, (long long)cfg_.vocab_off);
                    }
                }
            }
            if (pushed) RAD_TRY(gr->rollback());   /* back to the committed state for the next row */

            const int32_t prev_tok =
                k == 0 ? (n_out > 0 ? r->output[(size_t)(n_out - 1)] : -1)
                       : (tpar ? (dk > 0 ? anc[dk - 1] : -1) : r->draft[k - 1]);
            const float soft_frac = rad_rust_sampler_think_soft_close_frac();
            const bool soft_close =
                budget && think.inside() && soft_frac > 0.0f && eff_think_budget > 0 &&
                think.body >= (int64_t)((double)eff_think_budget * (double)soft_frac) &&
                prev_tok >= 0 && (size_t)prev_tok < think_boundary_.size() &&
                think_boundary_[(size_t)prev_tok] != 0;
            if (((budget && think.inside() && think.body >= eff_think_budget) ||
                 soft_close || (think_frozen && think.inside())) &&
                sp.reasoning.close >= 0)
                force_close(p, row, sp.reasoning.close);
            if (!sp.suppress_tokens.empty()) suppress(p, row, sp.suppress_tokens);

            if (want_lp) {
                LpRow L;
                L.row   = row;
                L.n_top = sp.n_probs;
                L.temp  = sro.lp_temp;
                L.p     = p;
                if (p.hist_len > 0) {
                    const int32_t* h = hist_stage_ + row * cfg_.max_hist;
                    L.hist.assign(h, h + p.hist_len);
                }
                L.dry = brk;
                lp_rows_.push_back(std::move(L));
            }
        }

        /* Rewind the walk; accepted tokens are applied by accept_token after verification. */
        if (walk) RAD_TRY(gr->rollback());
    }

    /* Whole build time, which is what the rank threads wait for at the barrier. */
    if ((int)log_level() >= (int)Log::Debug) {
        build_us_ += std::chrono::duration<double, std::micro>(
                         std::chrono::steady_clock::now() - t_build).count();
        if (++build_n_ == 256) {
            RAD_DEBUG("sampler: build_step %.3f ms mean over 256 (%lld rows)",
                      build_us_ / 256000.0, (long long)n_seq_);
            build_us_ = 0; build_n_ = 0;
        }
    }
    return RAD_OK;
}

void Sampler::force_close(DeviceSampleParams& p, int64_t row, int32_t close) {
    rad_rust_sampler_force_close(
        reinterpret_cast<RadRustSampleParams*>(&p), row, close, cfg_.vocab_off,
        cfg_.n_vocab_local, vocab_parallel(), mask_full_.data(), mask_full_.size(),
        mask_stage_ + row * mask_words_, mask_words_);
}

void Sampler::suppress(DeviceSampleParams& p, int64_t row, const std::vector<int32_t>& ids) {
    rad_rust_sampler_suppress(
        reinterpret_cast<RadRustSampleParams*>(&p), row, ids.data(), ids.size(), cfg_.vocab_off,
        cfg_.n_vocab_local, mask_stage_ + row * mask_words_, mask_words_);
}

int Sampler::build_greedy(int64_t n) {
    if (!declared_) return RAD_E_STATE;
    if (n < 0) return RAD_E_INVAL;
    const int64_t cap = rows_for(cfg_);
    if (n > cap) {
        RAD_ERR("sampler: %lld greedy rows exceeds the %lld the arena was sized for",
                (long long)n, (long long)cap);
        return RAD_E_FULL;
    }
    n_seq_ = n;
    any_brk_ = false;
    any_late_ = false;
    any_ngram_ = false;
    any_ngram_wl_ = false;
    any_couple_ = false;
    cur_stage_ = greedy_stage_;
    if (greedy_ready_) return RAD_OK;
    rad_rust_sampler_init_greedy_stage(
        reinterpret_cast<RadRustSampleParams*>(greedy_stage_), cap, vocab_parallel());
    greedy_ready_ = true;
    return RAD_OK;
}

int Sampler::run(RadCtx* c, rad_buf logits, rad_buf out_tokens) {
    if (!declared_) return RAD_E_STATE;
    if (!c || !logits || !out_tokens) return RAD_E_INVAL;
    if (n_seq_ == 0) return RAD_OK;

    const RadStream s = rad_stream(c);

    RadRustSamplerRunFlags rf{};
    rad_rust_sampler_scan_run_flags(
        reinterpret_cast<const RadRustSampleParams*>(cur_stage_), n_seq_, &rf);
    const bool any_mask    = rf.any_mask;
    const bool any_greedy  = rf.any_greedy;
    const bool any_chain   = rf.any_chain;
    const bool any_penalty = rf.any_penalty;
    const bool any_dry     = rf.any_dry;
    const bool any_xtc     = rf.any_xtc;
    const bool any_topp    = rf.any_topp;
    const bool any_minp    = rf.any_minp;
    const bool any_typ     = rf.any_typ;
    const bool any_temp    = rf.any_temp;

    /* A greedy-flagged row under a split vocabulary is a staging bug (the argmax would return a
     * shard column), so it is refused. */
    if (any_greedy && vocab_parallel()) {
        RAD_ERR("sampler: a greedy-flagged row reached a split vocabulary, where the argmax "
                "returns a column of this rank's shard rather than a token id");
        return RAD_E_STATE;
    }

    /* The ban runs only for a build_step build in which some row's staged history holds a whole
     * n-gram (any_ngram_; build_greedy clears it). A shorter one bans nothing, however the op is
     * implemented, so neither the op nor its planes are issued for it. The pair plane is not
     * scanned for a row with a positive n: a drafter's greedy build leaves it as the step staged
     * it (see build_greedy). */
    const bool any_ngram = any_ngram_;

    /* Async copies on the compute stream, only of what some row reads. The mask is 19 KiB per
     * constrained sequence at a 151K vocab, which keeps a host-side grammar affordable
     * (spec §13). */
    RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_params_), cur_stage_,
                             n_seq_ * (int64_t)sizeof(DeviceSampleParams), s));
    /* Late rows only for a build_step build; build_greedy clears any_late_. */
    const bool late = any_late_;
    if (late)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_params_late_), late_stage_,
                                 n_seq_ * (int64_t)sizeof(DeviceSampleParams), s));
    if (any_penalty || any_dry || any_ngram)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_hist_), hist_stage_,
                                 n_seq_ * cfg_.max_hist * 4, s));
    const bool pass_brk = any_dry && any_brk_;
    if (pass_brk)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_brk_), brk_stage_,
                                 n_seq_ * cfg_.max_hist, s));
    /* The ban's whitelist rides with the ban, and only a row that runs the ban reads it. */
    const bool pass_wl = any_ngram && any_ngram_wl_;
    if (any_ngram)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_ngram_), ngram_stage_,
                                 n_seq_ * 2 * (int64_t)sizeof(int32_t), s));
    if (pass_wl)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_ngram_wl_), ngram_wl_stage_,
                                 n_seq_ * mask_words_ * 4, s));
    if (any_mask)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_mask_), mask_stage_,
                                 n_seq_ * mask_words_ * 4, s));
    if (any_couple_)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_couple_), couple_stage_,
                                 n_seq_ * (int64_t)sizeof(RadMtpCoupleState), s));
    if (any_couple_ && trav_)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_trav_), trav_stage_,
                                 n_seq_ * 2 * (int64_t)sizeof(int32_t), s));

    const RadOperand o_logits = opd_rows(logits, n_seq_);
    const RadOperand o_params = opd_rows(buf_params_, n_seq_);
    const RadOperand o_hist = opd_rows(buf_hist_, n_seq_);
    const RadOperand o_brk = opd_rows(buf_brk_, n_seq_);
    const RadOperand o_ngram = opd_rows(buf_ngram_, n_seq_);
    const RadOperand o_ngram_wl = opd_rows(buf_ngram_wl_, n_seq_);
    const RadOperand o_mask = opd_rows(buf_mask_, n_seq_);
    const RadOperand o_ci = opd_rows(buf_cand_i_, n_seq_);
    const RadOperand o_cv = opd_rows(buf_cand_v_, n_seq_);
    const RadOperand o_tok = opd_rows(out_tokens, n_seq_);

    auto issue = [&](rad_op op, std::initializer_list<RadOperand> ops) -> int {
        /* On the stack, not in a vector: this runs for every sampler stage of every step and a
         * heap allocation each was pure overhead beside the launch. Sixteen covers every call
         * below (the widest is five operands); a wider one is refused, never truncated --
         * operands are positional, so dropping one would be silent numerical garbage. */
        if (ops.size() > 16) return RAD_E_INVAL;
        RadOperand v[16];
        std::memcpy(v, ops.begin(), ops.size() * sizeof(RadOperand));
        return rad_issue(c, op, v, (int)ops.size(), n_seq_);
    };

    /* The logprobs summary reads the raw logits, before any stage writes them in place. Only for
     * a build_step build with logprobs rows: a draft pass must not overwrite the summary rank 0
     * is about to copy back. */
    const bool lp = !lp_rows_.empty() && cur_stage_ == params_stage_ && op_logprobs_;
    const RadOperand o_lp = opd_rows(buf_lp_, n_seq_);
    if (lp) {
        RAD_TRY(issue(op_logprobs_, { o_logits, o_params, o_lp }));
        if (vocab_parallel())
            RAD_TRY(issue(op_lp_gather_, { o_lp, opd_rows(buf_lp_g_, n_seq_) }));
    }

    /* Penalties act on raw logits. DRY gets the breaker marks only when some row has breakers;
     * absent means no token is exempt. */
    if (any_penalty) RAD_TRY(issue(op_penalties_, { o_logits, o_params, o_hist }));
    if (any_dry)
        RAD_TRY(issue(op_dry_, { o_logits, o_params, o_hist, pass_brk ? o_brk : opd_none() }));

    /* The windowed no-repeat-ngram ban (Unlimited-OCR's SlidingWindowNoRepeatNgramProcessor),
     * after the penalties and before every cut: a banned logit is -infinity for the greedy argmax
     * below as well as for the chain, which is the reference processor's effect on the
     * distribution. Off (the default) the op is not issued at all, so a request without it
     * samples exactly as before. */
    /* The whitelist operand is passed only when some staged row carries exemptions; absent
     * means nothing is exempt, the reference's empty whitelist and the bit-identical default. */
    if (any_ngram)
        RAD_TRY(issue(op_ngram_ban_, { o_logits, o_params, o_hist, o_ngram,
                                       pass_wl ? o_ngram_wl : opd_none() }));

    /* Greedy rows take the argmax after penalties and the mask. In a mixed batch both the argmax
     * and the chain run over the whole batch: the argmax writes every row, then the candidate
     * stages skip RAD_SP_GREEDY rows so the pick overwrites only chain rows. One extra logits
     * pass (~148 MiB at batch 256) beats up to 256 launches, one per parameter set. Under vocab
     * parallelism no row is flagged greedy (see build_step). */
    if (any_greedy) {
        if (any_mask) RAD_TRY(issue(op_mask_, { o_logits, o_params, o_mask }));
        RAD_TRY(issue(op_argmax_, { o_logits, o_params, o_tok }));
    }

    if (!any_chain) return RAD_OK;

    /* Only where some row is scaled: a greedy request under a split vocabulary (temperature 0)
     * and a plain T=1 one are left alone, and the launch over the whole vocabulary still costs
     * ~10 us a step (4x R9700). */
    if (any_temp) RAD_TRY(issue(op_temp_, { o_logits, o_params }));
    if (any_mask && !any_greedy)
        RAD_TRY(issue(op_mask_, { o_logits, o_params, o_mask }));

    /* Top-k reduces the vocabulary to the candidate set the rest works on; under tensor parallel
     * it is per shard and the sets are merged below (spec §9). Always issued when the chain runs:
     * top_k = 0 means the full candidate width, and the transient candidate planes hold stale
     * bytes otherwise. */
    if (vocab_parallel()) {
        /* The fifth operand is the pair plane (global ids), which is what is gathered.
         * cand_idx/cand_val come back local and the merge overwrites both. */
        const RadOperand o_p = opd_rows(buf_pairs_, n_seq_);
        const RadOperand o_g = opd_rows(buf_gather_, n_seq_);
        RAD_TRY(issue(op_topk_,      { o_logits, o_params, o_ci, o_cv, o_p }));
        RAD_TRY(issue(op_allgather_, { o_p, o_g }));
        RAD_TRY(issue(op_merge_,     { o_g, o_params, o_ci, o_cv }));
    } else {
        /* No pair plane; passed as absent because the schema has five operands. */
        RAD_TRY(issue(op_topk_, { o_logits, o_params, o_ci, o_cv, opd_none() }));
    }

    if (any_topp) RAD_TRY(issue(op_topp_,    { o_ci, o_cv, o_params }));
    if (any_minp) RAD_TRY(issue(op_minp_,    { o_ci, o_cv, o_params }));
    if (any_typ)  RAD_TRY(issue(op_typical_, { o_ci, o_cv, o_params }));
    if (any_xtc)  RAD_TRY(issue(op_xtc_,     { o_ci, o_cv, o_params }));
    if (late)
        RAD_TRY(issue(op_temp_late_, { o_cv, opd_rows(buf_params_late_, n_seq_) }));

    RAD_TRY(issue(op_pick_, { o_ci, o_cv, o_params, o_tok }));
    /* After the pick, over the same plane: a coupled row replaces the pick's token and an unbound
     * row keeps it. The issued step is recorded for the evidence line. */
    if (any_couple_) {
        if (trav_)
            RAD_TRY(issue(op_trav_, { o_ci, o_cv, o_params, opd_rows(buf_couple_, n_seq_), o_tok,
                                      opd_rows(buf_trav_, n_seq_) }));
        else
            RAD_TRY(issue(op_couple_, { o_ci, o_cv, o_params, opd_rows(buf_couple_, n_seq_), o_tok }));
        couple_issued_step_ = couple_build_.step;
    }

    /* Copy the logprobs rows to the host behind the pick, on rank 0 only (collect_step asks
     * it): the summary and the candidate planes, which logprobs_for reads when the summary lacks
     * the token. Only rows from the first to the last that asked. */
    if (lp && cfg_.rank == 0) {
        lp_lo_ = lp_rows_.front().row;
        lp_hi_ = lp_rows_.back().row + 1;
        const int64_t w = lp_width() * (vocab_parallel() ? cfg_.world_size : 1);
        const int64_t nc = cfg_.max_candidates, n = lp_hi_ - lp_lo_;
        const char* sp = (const char*)rad_buf_ptr(c, vocab_parallel() ? buf_lp_g_ : buf_lp_);
        const char* ci = (const char*)rad_buf_ptr(c, buf_cand_i_);
        const char* cv = (const char*)rad_buf_ptr(c, buf_cand_v_);
        if (!sp || !ci || !cv) return RAD_E_STATE;
        RAD_TRY(rad_memcpy_async(lp_host_ + lp_lo_ * w, sp + lp_lo_ * w * 4, n * w * 4, s));
        RAD_TRY(rad_memcpy_async(lp_ci_host_ + lp_lo_ * nc, ci + lp_lo_ * nc * 4, n * nc * 4, s));
        RAD_TRY(rad_memcpy_async(lp_cv_host_ + lp_lo_ * nc, cv + lp_lo_ * nc * 4, n * nc * 4, s));
    }
    return RAD_OK;
}

/* ================================================================== logprobs */

float Sampler::raw_logit(const LpRow& L, int32_t token, float v) const {
    return rad_rust_sampler_raw_logit(
        reinterpret_cast<const RadRustSampleParams*>(&L.p), L.temp, L.hist.data(),
        (int64_t)L.hist.size(), L.dry, cb_dry_rep_limit, cb_dry_is_single, token, v);
}

int merge_logprob_rows(const float* st, int W, int k, double* log_z, int32_t* ids, float* vals,
                       int cap) {
    return (int)rad_rust_sampler_merge_logprob_rows(st, (int32_t)W, (int32_t)k, log_z, ids, vals,
                                                    (int32_t)cap);
}

int Sampler::logprobs_for(int64_t row, int32_t token, TokenLogprobs* out) const {
    if (!out || !lp_host_ || row < lp_lo_ || row >= lp_hi_) return RAD_E_STATE;
    const LpRow* L = nullptr;
    for (const LpRow& x : lp_rows_)
        if (x.row == row) { L = &x; break; }
    if (!L) return RAD_E_STATE;

    const int W = vocab_parallel() ? cfg_.world_size : 1;
    const int64_t nc = cfg_.max_candidates;
    int32_t warn_code = 0;
    const int rc = (int)rad_rust_sampler_logprobs_for(
        lp_host_ + row * W * lp_width(), (int32_t)W, (int32_t)kLpK, L->n_top, token,
        reinterpret_cast<const RadRustSampleParams*>(&L->p), L->temp, L->hist.data(),
        (int64_t)L->hist.size(), L->dry, cb_dry_rep_limit, cb_dry_is_single,
        lp_ci_host_ + row * nc, lp_cv_host_ + row * nc, nc,
        reinterpret_cast<RadRustTokenLogprobs*>(out), &warn_code);
    if (warn_code == 1)
        RAD_WARN("sampler: row %lld has no finite logit; its logprobs cannot be computed",
                 (long long)row);
    else if (warn_code == 2)
        RAD_WARN("sampler: row %lld sampled token %d, which has no finite logit on the candidate "
                 "plane it was drawn from; its logprobs cannot be computed", (long long)row, token);
    return rc;
}

}  /* namespace rad */
