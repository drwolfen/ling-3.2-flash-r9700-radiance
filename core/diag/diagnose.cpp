/* diagnose.cpp -- thin C++ bridge to rad-diag's diagnose module (diag/diagnose.h). */
#include "diagnose.h"

#include "diag/diag.h"
#include "diag/diag_rust_ffi.h"

#include <cstring>

namespace rad {
namespace diag {

static_assert(sizeof(StepRecord) == sizeof(RadRustDiagStepRecord) &&
              alignof(StepRecord) == alignof(RadRustDiagStepRecord),
              "StepRecord layout mismatch");
static_assert(sizeof(Quantiles) == sizeof(RadRustDiagQuantiles) &&
              alignof(Quantiles) == alignof(RadRustDiagQuantiles),
              "Quantiles layout mismatch");

namespace {

RadRustDiagStr to_rstr(const std::string& s) {
    return { reinterpret_cast<const uint8_t*>(s.data()), s.size() };
}

void emit_str(void* ctx, const uint8_t* ptr, size_t len) {
    auto* out = static_cast<std::string*>(ctx);
    out->assign(reinterpret_cast<const char*>(ptr), len);
}

json parse_emit(const std::string& s) {
    return s.empty() ? json() : json::parse(s);
}

RadRustDiagSchedCounters marshal_counters(const SchedMetrics& m) {
    RadRustDiagSchedCounters c{};
    c.steps                    = m.steps;
    c.steps_decode             = m.steps_decode;
    c.steps_prefill            = m.steps_prefill;
    c.steps_mixed              = m.steps_mixed;
    c.steps_ahead              = m.steps_ahead;
    c.decode_rows_unspeculated = m.decode_rows_unspeculated;
    c.preemptions              = m.preemptions;
    c.prefill_tokens           = m.prefill_tokens;
    c.decode_tokens            = m.decode_tokens;
    c.step_ns_decode           = m.step_ns_decode;
    c.draft_tokens             = m.draft_tokens;
    c.draft_accepted           = m.draft_accepted;
    c.draft_depth_seen         = m.draft_depth_seen;
    static_assert(SchedMetrics::RAD_METRICS_MAX_SPEC == 64, "draft array length mismatch");
    std::memcpy(c.draft_pos_reached, m.draft_pos_reached, sizeof(c.draft_pos_reached));
    std::memcpy(c.draft_pos_accepted, m.draft_pos_accepted, sizeof(c.draft_pos_accepted));
    return c;
}

void push_corpus_entry(void* ctx, const uint8_t* cat_p, size_t cat_n, const uint8_t* msg_p,
                       size_t msg_n, int32_t max_tokens) {
    auto* out = static_cast<std::vector<CorpusEntry>*>(ctx);
    CorpusEntry e;
    e.category   = std::string(reinterpret_cast<const char*>(cat_p), cat_n);
    e.messages   = json::parse(std::string_view(reinterpret_cast<const char*>(msg_p), msg_n));
    e.max_tokens = (int)max_tokens;
    out->push_back(std::move(e));
}

struct FactsC {
    std::vector<std::vector<RadRustDiagPciHop>> hops;
    std::vector<std::vector<RadRustDiagStr>>    dpms;
    std::vector<RadRustDiagCardFacts>           cards;
    RadRustDiagFacts                            view{};
};

FactsC marshal_facts(const Facts& f) {
    FactsC out;
    out.hops.resize(f.cards.size());
    out.dpms.resize(f.cards.size());
    out.cards.reserve(f.cards.size());
    for (size_t i = 0; i < f.cards.size(); ++i) {
        const CardFacts& c = f.cards[i];
        out.hops[i].reserve(c.chain.size());
        for (const PciHop& h : c.chain) {
            out.hops[i].push_back({
                to_rstr(h.bdf), to_rstr(h.cur_speed), to_rstr(h.max_speed),
                h.cur_width, h.max_width });
        }
        out.dpms[i].reserve(c.dpm_pcie.size());
        for (const std::string& s : c.dpm_pcie) out.dpms[i].push_back(to_rstr(s));
        out.cards.push_back({
            to_rstr(c.bdf), to_rstr(c.vendor), to_rstr(c.pci_device), to_rstr(c.driver),
            to_rstr(c.drm), to_rstr(c.gfx), c.simd, c.numa_node, c.vram_total, c.vram_visible,
            c.busy_percent, to_rstr(c.runtime_status), to_rstr(c.runtime_control),
            to_rstr(c.iommu_type), out.hops[i].data(), out.hops[i].size(),
            out.dpms[i].data(), out.dpms[i].size(), c.dpm_pcie_cur, to_rstr(c.sclk),
            to_rstr(c.mclk), c.power_cap_uw, c.power_cap_default_uw, c.power_cap_max_uw,
            to_rstr(c.vddgfx_offset), c.integrated, to_rstr(c.name), c.rank, c.device,
            to_rstr(c.dma) });
    }
    const HostFacts& h = f.host;
    out.view.host = {
        to_rstr(h.cpu_model), h.cores, h.threads, h.mem_total, h.mem_available, h.swap_total,
        h.swap_free, to_rstr(h.kernel), to_rstr(h.distro), to_rstr(h.container),
        h.cgroup_mem_limit, h.memlock_soft, to_rstr(h.thp_enabled), to_rstr(h.thp_defrag),
        to_rstr(h.thp_shmem), to_rstr(h.iommu), to_rstr(h.iommu_why), to_rstr(h.cmdline),
        h.ttm_pages_limit, h.page_size, h.cwsr_enable, to_rstr(h.io_uring),
        to_rstr(h.cpu_governor), to_rstr(h.cpu_epp), to_rstr(h.cpu_driver),
        to_rstr(h.runtime), to_rstr(h.media) };
    out.view.cards = out.cards.data();
    out.view.cards_len = out.cards.size();
    return out;
}

}  /* namespace */

/* ================================================================== the ring */

void StepRing::reset(size_t capacity) {
    buf_.assign(capacity, StepRecord{});
    n_ = 0;
}

void StepRing::push(const StepRecord& r) noexcept {
    if (buf_.empty()) return;
    buf_[(size_t)(n_ % buf_.size())] = r;
    ++n_;
}

uint64_t StepRing::copy_since(uint64_t from, std::vector<StepRecord>* out) const {
    auto cb = +[](void* ctx, const RadRustDiagStepRecord* ptr, size_t len) {
        auto* dst = static_cast<std::vector<StepRecord>*>(ctx);
        const auto* recs = reinterpret_cast<const StepRecord*>(ptr);
        dst->insert(dst->end(), recs, recs + len);
    };
    return rad_rust_diag_step_ring_copy_since(
        reinterpret_cast<const RadRustDiagStepRecord*>(buf_.data()), buf_.size(), n_, from, cb, out);
}

/* ================================================================== statistics */

Quantiles quantiles(std::vector<double> v) {
    Quantiles q;
    rad_rust_diag_quantiles(v.data(), v.size(), reinterpret_cast<RadRustDiagQuantiles*>(&q));
    return q;
}

json to_json(const Quantiles& q) {
    std::string s;
    rad_rust_diag_quantiles_json(reinterpret_cast<const RadRustDiagQuantiles*>(&q), emit_str, &s);
    return parse_emit(s);
}

json slow_steps(const std::vector<StepRecord>& steps, int phase) {
    std::string s;
    rad_rust_diag_slow_steps(reinterpret_cast<const RadRustDiagStepRecord*>(steps.data()),
                             steps.size(), (int32_t)phase, emit_str, &s);
    return parse_emit(s);
}

json pool_draft_positions(const std::vector<json>& runs) {
    std::vector<std::string> dumped;
    std::vector<RadRustDiagStr> strs;
    dumped.reserve(runs.size());
    strs.reserve(runs.size());
    for (const json& r : runs) {
        dumped.push_back(r.dump());
        strs.push_back(to_rstr(dumped.back()));
    }
    std::string s;
    rad_rust_diag_pool_draft_positions(strs.data(), strs.size(), emit_str, &s);
    return parse_emit(s);
}

json phase_report(const PhaseInput& in) {
    std::vector<RadRustDiagRequestTiming> reqs;
    reqs.reserve(in.requests.size());
    for (const RequestTiming& r : in.requests) {
        reqs.push_back({ r.start_ns, r.admitted_ns, r.first_ns, r.last_ns, r.tokens, r.prompt,
                         r.cached, r.drafted, r.accepted, r.ok, r.stopped, r.output.data(),
                         r.output.size() });
    }
    const std::string cards_s = in.cards.is_null() ? std::string() : in.cards.dump();
    RadRustDiagPhaseInput pi{};
    pi.name         = to_rstr(in.name);
    pi.kind         = in.kind == PhaseKind::Decode ? 0 : 1;
    pi.streams      = (int32_t)in.streams;
    pi.wall_ns      = in.wall_ns;
    pi.before       = marshal_counters(in.before);
    pi.after        = marshal_counters(in.after);
    pi.steps        = reinterpret_cast<const RadRustDiagStepRecord*>(in.steps.data());
    pi.steps_len    = in.steps.size();
    pi.steps_lost   = in.steps_lost;
    pi.requests     = reqs.data();
    pi.requests_len = reqs.size();
    pi.cards_json   = to_rstr(cards_s);
    std::string s;
    rad_rust_diag_phase_report(&pi, emit_str, &s);
    return parse_emit(s);
}

json summarize_runs(const std::vector<json>& runs) {
    std::vector<std::string> dumped;
    std::vector<RadRustDiagStr> strs;
    dumped.reserve(runs.size());
    strs.reserve(runs.size());
    for (const json& r : runs) {
        dumped.push_back(r.dump());
        strs.push_back(to_rstr(dumped.back()));
    }
    std::string s;
    rad_rust_diag_summarize_runs(strs.data(), strs.size(), emit_str, &s);
    return parse_emit(s);
}

json summarize_paths(const std::vector<json>& runs, const std::vector<std::string>& paths) {
    std::vector<std::string> dumped;
    std::vector<RadRustDiagStr> rstrs, pstrs;
    dumped.reserve(runs.size());
    rstrs.reserve(runs.size());
    for (const json& r : runs) {
        dumped.push_back(r.dump());
        rstrs.push_back(to_rstr(dumped.back()));
    }
    pstrs.reserve(paths.size());
    for (const std::string& p : paths) pstrs.push_back(to_rstr(p));
    std::string s;
    rad_rust_diag_summarize_paths(rstrs.data(), rstrs.size(), pstrs.data(), pstrs.size(), emit_str,
                                  &s);
    return parse_emit(s);
}

json interference_report(const std::vector<StepRecord>& steps, int64_t from_ns, int64_t to_ns) {
    std::string s;
    rad_rust_diag_interference_report(
        reinterpret_cast<const RadRustDiagStepRecord*>(steps.data()), steps.size(), from_ns, to_ns,
        emit_str, &s);
    return parse_emit(s);
}

/* ================================================================== parity */

std::string workload_fingerprint(const json& p) {
    const std::string d = p.dump();
    char b[24] = "";
    const size_t n = rad_rust_diag_workload_fingerprint(to_rstr(d), b, sizeof b);
    return std::string(b, n);
}

/* ================================================================== reproducibility */

json card_samples_json(const std::vector<CardSample>& samples) {
    std::vector<RadRustDiagCardSample> cs;
    cs.reserve(samples.size());
    for (const CardSample& c : samples) {
        cs.push_back({ to_rstr(c.bdf), c.edge_mc, c.junction_mc, c.mem_mc, c.power_uw,
                       to_rstr(c.perf_level), to_rstr(c.sclk_cur), to_rstr(c.mclk_cur),
                       c.busy_percent });
    }
    std::string s;
    rad_rust_diag_card_samples_json(cs.data(), cs.size(), emit_str, &s);
    return parse_emit(s);
}

json conditions_report(const Facts& f, const RunFacts& r, const std::vector<Finding>& findings) {
    const FactsC fc = marshal_facts(f);
    std::vector<RadRustDiagStr> ignored;
    ignored.reserve(r.ignored.size());
    for (const std::string& x : r.ignored) ignored.push_back(to_rstr(x));
    std::vector<RadRustDiagStr> env;
    env.reserve(r.environment.size());
    for (const std::string& x : r.environment) env.push_back(to_rstr(x));
    const RadRustDiagRunFacts rc = {
        to_rstr(r.version), r.device_build, r.tp, r.host_backend, r.failed, r.p2p,
        r.p2p_forced_off, to_rstr(r.p2p_blocked), ignored.data(), ignored.size(),
        r.tp_wire_lossy, r.tp_wire_min_kb, r.prefix_cache, to_rstr(r.prefix_cache_off_why),
        r.host_pool_mib, r.pinned_bytes, r.host_weight_bytes, r.file_weight_bytes,
        r.locked_bytes, to_rstr(r.ngram_placement), r.reference_kernels, r.profile_ops,
        r.deterministic, r.unsupported, r.all_options, env.data(), env.size() };
    std::vector<RadRustDiagFinding> fs;
    fs.reserve(findings.size());
    for (const Finding& x : findings) {
        fs.push_back({ (int32_t)x.level, to_rstr(x.id), to_rstr(x.what), to_rstr(x.why),
                       to_rstr(x.fix) });
    }
    std::string s;
    rad_rust_diag_conditions_report(&fc.view, &rc, fs.data(), fs.size(), emit_str, &s);
    return parse_emit(s);
}

json conditions_differences(const json& now, const json& base) {
    const std::string a = now.dump();
    const std::string b = base.dump();
    std::string s;
    rad_rust_diag_conditions_differences(to_rstr(a), to_rstr(b), emit_str, &s);
    return parse_emit(s);
}

json stability_report(const json& rep, double max_spread_pct) {
    const std::string r = rep.dump();
    std::string s;
    rad_rust_diag_stability_report(to_rstr(r), max_spread_pct, emit_str, &s);
    return parse_emit(s);
}

json thermal_report(const json& rep) {
    const std::string r = rep.dump();
    std::string s;
    rad_rust_diag_thermal_report(to_rstr(r), emit_str, &s);
    return parse_emit(s);
}

int compare_outputs(const json& now, const json& base, json* out, std::string* why) {
    const std::string a = now.dump();
    const std::string b = base.dump();
    struct Ctx {
        std::string out_s;
        std::string why_s;
    } ctx;
    auto on_out = +[](void* p, const uint8_t* ptr, size_t len) {
        static_cast<Ctx*>(p)->out_s.assign(reinterpret_cast<const char*>(ptr), len);
    };
    auto on_why = +[](void* p, const uint8_t* ptr, size_t len) {
        static_cast<Ctx*>(p)->why_s.assign(reinterpret_cast<const char*>(ptr), len);
    };
    const int32_t rc =
        rad_rust_diag_compare_outputs(to_rstr(a), to_rstr(b), on_out, on_why, &ctx);
    if (rc == RAD_OK && out) *out = parse_emit(ctx.out_s);
    if (rc != RAD_OK && why) *why = ctx.why_s;
    return (int)rc;
}

/* ================================================================== workload */

std::string synthetic_document(int64_t chars, uint32_t salt) {
    std::string s;
    rad_rust_diag_synthetic_document(chars, salt, emit_str, &s);
    return s;
}

std::string decode_prompt(int stream) {
    std::string s;
    rad_rust_diag_decode_prompt((int32_t)stream, emit_str, &s);
    return s;
}

std::vector<CorpusEntry> builtin_corpus() {
    std::vector<CorpusEntry> out;
    rad_rust_diag_builtin_corpus(push_corpus_entry, &out);
    return out;
}

int load_corpus(const std::string& path, std::vector<CorpusEntry>* out, std::string* why) {
    struct Ctx {
        std::vector<CorpusEntry> entries;
        std::string              why;
    } ctx;
    auto on_entry = +[](void* p, const uint8_t* cp, size_t cn, const uint8_t* mp, size_t mn,
                        int32_t mt) {
        push_corpus_entry(&static_cast<Ctx*>(p)->entries, cp, cn, mp, mn, mt);
    };
    auto on_why = +[](void* p, const uint8_t* ptr, size_t len) {
        static_cast<Ctx*>(p)->why.assign(reinterpret_cast<const char*>(ptr), len);
    };
    const int32_t rc = rad_rust_diag_load_corpus(to_rstr(path), on_entry, on_why, &ctx);
    if (rc == RAD_OK && out) *out = std::move(ctx.entries);
    if (rc != RAD_OK && why) *why = std::move(ctx.why);
    return (int)rc;
}

json salt_messages(const json& messages, const std::string& tag) {
    const std::string m = messages.dump();
    std::string s;
    rad_rust_diag_salt_messages(to_rstr(m), to_rstr(tag), emit_str, &s);
    return parse_emit(s);
}

/* ================================================================== report */

std::vector<std::string> env_allowlist(char* const* env) {
    std::vector<std::string> out;
    auto cb = +[](void* ctx, const RadRustDiagStr* strs, size_t len) {
        auto* dst = static_cast<std::vector<std::string>*>(ctx);
        dst->reserve(len);
        for (size_t i = 0; i < len; ++i)
            dst->emplace_back(reinterpret_cast<const char*>(strs[i].ptr), strs[i].len);
    };
    rad_rust_diag_env_allowlist(const_cast<const char* const*>(env), cb, &out);
    return out;
}

json engine_report(const json& server_info) {
    const std::string info = server_info.dump();
    std::string s;
    rad_rust_diag_engine_report(to_rstr(info), emit_str, &s);
    return parse_emit(s);
}

std::string render_markdown(const json& rep) {
    const std::string r = rep.dump();
    std::string s;
    rad_rust_diag_render_markdown(to_rstr(r), emit_str, &s);
    return s;
}

}  /* namespace diag */
}  /* namespace rad */
