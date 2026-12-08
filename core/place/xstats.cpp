/* xstats.cpp -- the --expert-stats tally, its merge across ranks and its file. See xstats.h. */
#include "xstats.h"

#include "place_rust_ffi.h"
#include "util/json.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <set>
#include <unistd.h>
#include <unordered_map>

namespace rad {

/* ------------------------------------------------------------------ Rust handle bridge */

namespace {

struct TallyReg {
    void* ptr = nullptr;
    bool  owned = false;
};

std::mutex g_xs_mu;
std::unordered_map<const ExpertStats*, void*> g_stats_rust;
std::unordered_map<const XsTally*, TallyReg>  g_tally_rust;

void* make_rust_map(const XsMap& m) {
    const size_t R = (size_t)std::max(m.n_rank, 0);
    const size_t L = (size_t)std::max(m.n_layer, 0);
    std::vector<size_t> lens(R * L, 0);
    std::vector<int32_t> flat;
    for (size_t r = 0; r < R; ++r) {
        for (size_t l = 0; l < L; ++l) {
            if (r < m.gid.size() && l < m.gid[r].size()) {
                const auto& v = m.gid[r][l];
                lens[r * L + l] = v.size();
                flat.insert(flat.end(), v.begin(), v.end());
            }
        }
    }
    void* rmap = rad_rust_xs_map_new();
    rad_rust_xs_map_build(rmap, flat.data(), lens.data(), R, L,
                          m.n_expert.data(), m.n_expert.size(), m.n_trunk);
    return rmap;
}

void* lookup_tally_rust(const XsTally* t) {
    std::lock_guard<std::mutex> lk(g_xs_mu);
    auto it = g_tally_rust.find(t);
    return it != g_tally_rust.end() ? it->second.ptr : nullptr;
}

struct WirePack {
    std::vector<const char*> how_ptrs;
    std::vector<uint64_t>    hist, pass, obs, sel, counts_flat;
    RadRustXsSnapWire        wire{};
};

void pack_wire(const XsSnapshot& s, WirePack* p) {
    const size_t nl = (size_t)std::max(s.n_layer, 0);
    p->how_ptrs.resize(nl, "");
    for (size_t l = 0; l < nl && l < s.how.size(); ++l) p->how_ptrs[l] = s.how[l].c_str();

    auto flatten = [&](const std::vector<uint64_t>* arr, std::vector<uint64_t>& dst) {
        dst.assign(kXsKinds * nl, 0);
        for (int k = 0; k < kXsKinds; ++k)
            for (size_t l = 0; l < nl && l < arr[k].size(); ++l)
                dst[(size_t)k * nl + l] = arr[k][l];
    };
    flatten(s.histograms, p->hist);
    flatten(s.passes, p->pass);
    flatten(s.obs_tokens, p->obs);
    flatten(s.selections, p->sel);

    p->counts_flat.clear();
    for (int k = 0; k < kXsKinds; ++k) {
        for (size_t l = 0; l < nl; ++l) {
            const size_t need = l < s.layer_experts.size() ? (size_t)std::max(s.layer_experts[l], 0) : 0;
            if (l < s.counts[k].size()) {
                const auto& row = s.counts[k][l];
                const size_t copy_n = std::min(need, row.size());
                p->counts_flat.insert(p->counts_flat.end(), row.begin(), row.begin() + (ptrdiff_t)copy_n);
                if (copy_n < need) p->counts_flat.resize(p->counts_flat.size() + (need - copy_n), 0);
            } else {
                p->counts_flat.resize(p->counts_flat.size() + need, 0);
            }
        }
    }

    RadRustXsSnapWire& w = p->wire;
    w.model = s.model.c_str();
    w.arch = s.arch.c_str();
    w.container = s.container.c_str();
    w.tp = s.tp;
    w.n_layer = s.n_layer;
    w.n_trunk = s.n_trunk;
    w.n_expert = s.n_expert;
    w.layer_experts = s.layer_experts.data();
    w.top_k = s.top_k.data();
    w.how = p->how_ptrs.data();
    for (int k = 0; k < kXsKinds; ++k) {
        w.steps[k] = s.steps[k];
        w.tokens[k] = s.tokens[k];
    }
    w.mixed_decode_tokens = s.mixed_decode_tokens;
    w.draft_passes = s.draft_passes;
    w.draft_rows = s.draft_rows;
    w.histograms = p->hist.data();
    w.passes = p->pass.data();
    w.obs_tokens = p->obs.data();
    w.selections = p->sel.data();
    w.counts_flat = p->counts_flat.data();
    w.counts_flat_len = p->counts_flat.size();
    w.rank_credited = s.rank_credited.data();
    w.rank_unmapped = s.rank_unmapped.data();
    w.rank_unclassified = s.rank_unclassified.data();
    w.rank_dropped = s.rank_dropped.data();
    w.uptime_s = s.uptime_s;
    w.written_unix = s.written_unix;
    w.final_ = s.final_;
}

void unpack_wire(const RadRustXsSnapWire* w, XsSnapshot* s) {
    s->model = w->model ? w->model : "";
    s->arch = w->arch ? w->arch : "";
    s->container = w->container ? w->container : "";
    s->tp = w->tp;
    s->n_layer = w->n_layer;
    s->n_trunk = w->n_trunk;
    s->n_expert = w->n_expert;
    const size_t nl = (size_t)std::max(w->n_layer, 0);
    const size_t nr = (size_t)std::max(w->tp, 0);
    s->layer_experts.assign(w->layer_experts, w->layer_experts + nl);
    s->top_k.assign(w->top_k, w->top_k + nl);
    s->how.resize(nl);
    for (size_t l = 0; l < nl; ++l) s->how[l] = (w->how && w->how[l]) ? w->how[l] : "";
    for (int k = 0; k < kXsKinds; ++k) {
        s->steps[k] = w->steps[k];
        s->tokens[k] = w->tokens[k];
        s->histograms[k].assign(w->histograms + (size_t)k * nl, w->histograms + (size_t)(k + 1) * nl);
        s->passes[k].assign(w->passes + (size_t)k * nl, w->passes + (size_t)(k + 1) * nl);
        s->obs_tokens[k].assign(w->obs_tokens + (size_t)k * nl, w->obs_tokens + (size_t)(k + 1) * nl);
        s->selections[k].assign(w->selections + (size_t)k * nl, w->selections + (size_t)(k + 1) * nl);
    }
    s->mixed_decode_tokens = w->mixed_decode_tokens;
    s->draft_passes = w->draft_passes;
    s->draft_rows = w->draft_rows;
    size_t cur = 0;
    for (int k = 0; k < kXsKinds; ++k) {
        s->counts[k].resize(nl);
        for (size_t l = 0; l < nl; ++l) {
            const size_t len = (size_t)std::max(s->layer_experts[l], 0);
            if (cur + len <= w->counts_flat_len)
                s->counts[k][l].assign(w->counts_flat + cur, w->counts_flat + cur + len);
            else
                s->counts[k][l].assign(len, 0);
            cur += len;
        }
    }
    s->rank_credited.assign(w->rank_credited, w->rank_credited + nr);
    s->rank_unmapped.assign(w->rank_unmapped, w->rank_unmapped + nr);
    s->rank_unclassified.assign(w->rank_unclassified, w->rank_unclassified + nr);
    s->rank_dropped.assign(w->rank_dropped, w->rank_dropped + nr);
    s->uptime_s = w->uptime_s;
    s->written_unix = w->written_unix;
    s->final_ = w->final_;
}

}  /* namespace */

/* ------------------------------------------------------------------ the map */

int xs_map_build(const std::vector<std::vector<std::vector<int32_t>>>& ids,
                 const std::vector<int32_t>& n_model, int32_t n_trunk, XsMap* out) {
    if (!out || ids.empty()) return RAD_E_INVAL;
    const size_t R = ids.size();
    size_t L = 0;
    for (const auto& r : ids) L = std::max(L, r.size());
    std::vector<size_t> lens(R * L, 0);
    std::vector<int32_t> flat;
    for (size_t r = 0; r < R; ++r) {
        for (size_t l = 0; l < L; ++l) {
            if (l < ids[r].size()) {
                lens[r * L + l] = ids[r][l].size();
                flat.insert(flat.end(), ids[r][l].begin(), ids[r][l].end());
            }
        }
    }
    void* m = rad_rust_xs_map_new();
    const int rc = rad_rust_xs_map_build(m, flat.data(), lens.data(), R, L,
                                         n_model.data(), n_model.size(), n_trunk);
    if (rc != RAD_OK) {
        rad_rust_xs_map_free(m);
        return rc;
    }
    out->n_rank = rad_rust_xs_map_n_rank(m);
    out->n_layer = rad_rust_xs_map_n_layer(m);
    out->n_trunk = rad_rust_xs_map_n_trunk(m);
    out->n_expert.resize(L);
    out->how.resize(L);
    out->gid.assign(R, std::vector<std::vector<int32_t>>(L));
    char hbuf[32];
    for (size_t l = 0; l < L; ++l) {
        out->n_expert[l] = rad_rust_xs_map_n_expert(m, (int32_t)l);
        const size_t hlen = rad_rust_xs_map_how(m, (int32_t)l, hbuf, sizeof hbuf);
        out->how[l].assign(hbuf, std::min(hlen, sizeof hbuf - 1));
        for (size_t r = 0; r < R; ++r) {
            const size_t n = lens[r * L + l];
            out->gid[r][l].resize(n);
            for (size_t e = 0; e < n; ++e)
                out->gid[r][l][e] = rad_rust_xs_map_gid(m, (int32_t)r, (int32_t)l, (int32_t)e);
        }
        const int64_t nm = l < n_model.size() ? n_model[l] : 0;
        if (out->how[l] == "rank order" && nm > 0 && out->n_expert[l] != nm)
            RAD_WARN("--expert-stats: layer %d's ranks hold %lld experts between them, the model "
                     "%lld; its counts are numbered in rank order regardless",
                     (int)l, (long long)out->n_expert[l], (long long)nm);
    }
    rad_rust_xs_map_free(m);
    return RAD_OK;
}

/* ------------------------------------------------------------------ one rank's tally */

void XsTally::init(const XsMap* map, int rank) {
    map_ = map;
    rank_ = rank;
    credited_ = dropped_ = 0;
    if (!map) return;
    void* rmap = make_rust_map(*map);
    std::lock_guard<std::mutex> lk(g_xs_mu);
    auto& reg = g_tally_rust[this];
    if (!reg.ptr) {
        reg.ptr = rad_rust_xs_tally_new(rmap, rank);
        reg.owned = true;
    } else if (reg.owned) {
        rad_rust_xs_tally_init(reg.ptr, rmap, rank);
    }
    rad_rust_xs_map_free(rmap);
}

void XsTally::issued(const RadBatch& b) {
    issued(b.step, b.draft_pass, b.n_seq, b.n_seq_decode, b.n_tok, b.n_tok_decode);
}

void XsTally::issued(int step, int draft_pass, int64_t n_seq, int64_t n_seq_decode, int64_t n_tok,
                     int64_t n_tok_decode) {
    if (void* rt = lookup_tally_rust(this))
        rad_rust_xs_tally_issued(rt, step, draft_pass, n_seq, n_seq_decode, n_tok, n_tok_decode);
}

void XsTally::credit(int layer, int step, const int32_t* counts, int64_t n, int reports,
                     int64_t top_k) {
    if (void* rt = lookup_tally_rust(this)) {
        rad_rust_xs_tally_credit(rt, layer, step, counts, n, reports, top_k);
        credited_ = rad_rust_xs_tally_credited(rt);
    }
}

void XsTally::snapshot_into(XsSnapshot* s, const std::vector<int32_t>& token_rank, bool issued) {
    if (!s) return;
    if (void* rt = lookup_tally_rust(this)) {
        std::lock_guard<std::mutex> lk(mu_);
        rad_rust_xs_tally_note_dropped(rt, dropped_);
        if (s->n_layer < 0) return;
        WirePack pack;
        pack_wire(*s, &pack);
        auto cb = [](void* ctx, const RadRustXsSnapWire* out_w) {
            unpack_wire(out_w, static_cast<XsSnapshot*>(ctx));
        };
        rad_rust_xs_tally_snapshot_into_wire(rt, &pack.wire, token_rank.data(),
                                             token_rank.size(), issued, cb, s);
    }
}

/* ------------------------------------------------------------------ the file */

std::string xs_json(const XsSnapshot& s) {
    WirePack pack;
    pack_wire(s, &pack);
    std::string out;
    auto cb = [](void* ctx, const uint8_t* ptr, size_t len) {
        static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), len);
    };
    rad_rust_xs_json_from_wire(&pack.wire, cb, &out);
    return out;
}

int xs_write_atomic(const std::string& path, const std::string& text) {
    return rad_rust_xs_write_atomic(path.c_str(), text.data(), text.size());
}

/* ------------------------------------------------------------------ the engine's side */

int ExpertStats::init(const std::string& path, const XsMap& map, XsSnapshot info,
                      double interval_s) {
    if (path.empty() || map.n_rank <= 0) return RAD_E_INVAL;
    stop();
    {
        std::lock_guard<std::mutex> lk(g_xs_mu);
        for (const auto& t : tallies_) {
            auto it = g_tally_rust.find(t.get());
            if (it != g_tally_rust.end()) {
                if (it->second.owned && it->second.ptr) rad_rust_xs_tally_free(it->second.ptr);
                g_tally_rust.erase(it);
            }
        }
        auto it = g_stats_rust.find(this);
        if (it != g_stats_rust.end()) {
            if (it->second) rad_rust_xs_stats_free(it->second);
            g_stats_rust.erase(it);
        }
    }
    path_ = path;
    map_ = map;
    info_ = std::move(info);
    interval_s_ = interval_s > 0.0 ? interval_s : 30.0;

    void* rmap = make_rust_map(map_);
    int32_t err = RAD_OK;
    void* rxs = rad_rust_xs_stats_new(path_.c_str(), rmap, info_.model.c_str(),
                                      info_.arch.c_str(), info_.container.c_str(),
                                      interval_s_, &err);
    rad_rust_xs_map_free(rmap);
    if (!rxs) return err;

    const size_t R = (size_t)map_.n_rank;
    tallies_.clear();
    counts_on_.assign(R, 0);
    {
        std::lock_guard<std::mutex> lk(g_xs_mu);
        g_stats_rust[this] = rxs;
        for (size_t r = 0; r < R; ++r) {
            tallies_.push_back(std::make_unique<XsTally>());
            const void* rt = rad_rust_xs_stats_tally(rxs, (int32_t)r);
            if (rt) {
                counts_on_[r] = 1;
                g_tally_rust[tallies_.back().get()] = TallyReg{ const_cast<void*>(rt), false };
            }
        }
    }
    return RAD_OK;
}

XsSnapshot ExpertStats::snapshot() {
    XsSnapshot s = info_;
    void* rxs = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_xs_mu);
        auto it = g_stats_rust.find(this);
        if (it != g_stats_rust.end()) rxs = it->second;
    }
    if (!rxs) return s;
    for (size_t r = 0; r < tallies_.size(); ++r) {
        if (counts_on_[r]) {
            XsSnapshot sync;
            sync.n_layer = -1;
            tallies_[r]->snapshot_into(&sync, {}, false);
        }
    }
    auto cb = [](void* ctx, const RadRustXsSnapWire* w) {
        unpack_wire(w, static_cast<XsSnapshot*>(ctx));
    };
    rad_rust_xs_stats_snapshot_wire(rxs, cb, &s);
    return s;
}

int ExpertStats::write(bool final_) {
    std::lock_guard<std::mutex> lk(file_mu_);
    XsSnapshot s = snapshot();
    s.final_ = final_;
    const int st = xs_write_atomic(path_, xs_json(s));
    if (final_ && st >= 0) {
        uint64_t hist = 0, sel = 0;
        for (uint64_t v : s.rank_credited) hist += v;
        for (int k = 0; k < kXsKinds; ++k)
            for (uint64_t v : s.selections[k]) sel += v;
        RAD_INFO("expert stats: %llu layer histograms, %llu selections (prefill %llu, decode %llu, "
                 "mixed %llu tokens; %llu draft passes) written to %s",
                 (unsigned long long)hist, (unsigned long long)sel,
                 (unsigned long long)s.tokens[kXsPrefill], (unsigned long long)s.tokens[kXsDecode],
                 (unsigned long long)s.tokens[kXsMixed], (unsigned long long)s.draft_passes,
                 path_.c_str());
    }
    return st;
}

void ExpertStats::start() {
    if (writer_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(wmu_);
        wstop_ = false;
    }
    writer_ = std::thread([this] {
        const auto every = std::chrono::duration<double>(interval_s_);
        for (;;) {
            std::unique_lock<std::mutex> lk(wmu_);
            if (wcv_.wait_for(lk, every, [this] { return wstop_; })) break;
            lk.unlock();
            (void)write(false);
        }
    });
}

void ExpertStats::stop() {
    {
        std::lock_guard<std::mutex> lk(wmu_);
        wstop_ = true;
    }
    wcv_.notify_all();
    if (writer_.joinable()) writer_.join();
}

ExpertStats::~ExpertStats() {
    stop();
    std::lock_guard<std::mutex> lk(g_xs_mu);
    for (const auto& t : tallies_) {
        auto it = g_tally_rust.find(t.get());
        if (it != g_tally_rust.end()) {
            if (it->second.owned && it->second.ptr) rad_rust_xs_tally_free(it->second.ptr);
            g_tally_rust.erase(it);
        }
    }
    auto it = g_stats_rust.find(this);
    if (it != g_stats_rust.end()) {
        if (it->second) rad_rust_xs_stats_free(it->second);
        g_stats_rust.erase(it);
    }
}

/* ------------------------------------------------------------------ --expert-profile */

int xs_profile_load(const std::string& path, std::vector<RadFileProfile>* out, int32_t* n_trunk) {
    if (!out) return RAD_E_INVAL;
    out->clear();
    if (n_trunk) *n_trunk = -1;
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) {
        RAD_ERR("--expert-profile: cannot read %s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    std::string text;
    char buf[1 << 16];
    /* Capped while reading, so memory never grows with whatever file the path names. A profile
     * is a handful of integers per layer and expert even for the largest MoE; anything far past
     * that is not a profile. */
    static const size_t kMaxProfileBytes = 64u << 20;
    bool too_big = false;
    while (const size_t n = std::fread(buf, 1, sizeof buf, f)) {
        text.append(buf, n);
        if (text.size() > kMaxProfileBytes) { too_big = true; break; }
    }
    const bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (too_big) {
        RAD_ERR("--expert-profile: %s is past %zu MiB; an expert profile is a handful of "
                "integers per layer and expert, and this is not one",
                path.c_str(), (size_t)(kMaxProfileBytes >> 20));
        return RAD_E_INVAL;
    }
    if (bad) {
        RAD_ERR("--expert-profile: reading %s failed", path.c_str());
        return RAD_E_IO;
    }
    /* A file like any other the container or a colleague supplies: bounded read, so a hostile
     * one is refused during the read instead of grown into a tree. */
    bool over = false, deep = false;
    Json j = Json::parse_container(text, &over, &deep);
    if (over || deep || j.is_discarded()) {
        RAD_ERR("--expert-profile: %s %s", path.c_str(), Json::bound_why(over, deep));
        return RAD_E_INVAL;
    }
    if (!j.is_object() || j.value("format", "") != "radiance-expert-stats/1" ||
        !j.contains("counts") || !j["counts"].contains("decode") ||
        !j["counts"]["decode"].is_array()) {
        RAD_ERR("--expert-profile: %s is not a radiance-expert-stats/1 file with decode counts",
                path.c_str());
        return RAD_E_INVAL;
    }
    if (n_trunk && j.contains("n_trunk_layers") && j["n_trunk_layers"].is_number_integer()) {
        /* int64, range-checked: read through int32, a value that wraps past 2^32 can land on
         * exactly the layer count the "this profile is another model" refusal compares
         * against -- the check the file would be escaping. */
        const int64_t t = j["n_trunk_layers"].get<int64_t>();
        if (t < 0 || t > INT32_MAX) {
            RAD_ERR("--expert-profile: %s carries n_trunk_layers %lld, outside 0..%d",
                    path.c_str(), (long long)t, (int)INT32_MAX);
            return RAD_E_INVAL;
        }
        *n_trunk = (int32_t)t;
    }
    const auto& rows = j["counts"]["decode"];
    /* A draft head's layers (past the trunk's) run in draft passes only, so their decode counts
     * are zero and would leave them ranked by the container's prefill-heavy profile, cold, while
     * every drafting step routes through them. Such a layer ranks by its draft-pass counts. */
    const int64_t trunk = j.contains("n_trunk_layers") && j["n_trunk_layers"].is_number_integer()
                              ? j["n_trunk_layers"].get<int64_t>()
                              : -1;
    const Json* draft = j["counts"].contains("draft") && j["counts"]["draft"].is_array()
                            ? &j["counts"]["draft"]
                            : nullptr;
    int64_t kept = 0, from_draft = 0;
    /* One layer's shares: false when the layer has no selections in `row`. */
    auto layer = [&](const Json& row, const char* kind, size_t l, int* rc) {
        /* Counts are unsigned. The arithmetic read casts: a negative read as uint64_t wraps to
         * nearly 2^64, and a wrapped count reads as a share near 100%, steering the planner's
         * pinning at whatever the file's author named. The file is refused by name instead. */
        for (size_t e = 0; e < row.size(); ++e)
            if (!row[e].is_number_unsigned()) {
                RAD_ERR("--expert-profile: %s carries a negative or fractional count at %s "
                        "layer %zu expert %zu; the format's counts are unsigned",
                        path.c_str(), kind, l, e);
                *rc = RAD_E_INVAL;
                return false;
            }
        uint64_t sum = 0;
        for (const auto& c : row) sum += c.get<uint64_t>();
        if (sum == 0) return false;
        for (size_t e = 0; e < row.size(); ++e) {
            const uint64_t n = row[e].get<uint64_t>();
            if (n == 0) continue;
            RadFileProfile p{};
            p.layer = (int32_t)l;
            p.expert = (int32_t)e;
            p.share = (float)((double)n / (double)sum);
            out->push_back(p);
            ++kept;
        }
        return true;
    };
    for (size_t l = 0; l < rows.size(); ++l) {
        int rc = RAD_OK;
        const bool got = rows[l].is_array() && layer(rows[l], "decode", l, &rc);
        if (rc != RAD_OK) return rc;
        if (got || trunk < 0 || (int64_t)l < trunk || !draft || l >= draft->size() ||
            !(*draft)[l].is_array())
            continue;
        if (layer((*draft)[l], "draft", l, &rc)) ++from_draft;
        if (rc != RAD_OK) return rc;
    }
    if (from_draft > 0)
        RAD_INFO("--expert-profile: %lld draft-head layer(s) ranked by their draft-pass counts",
                 (long long)from_draft);
    if (kept == 0)
        RAD_WARN("--expert-profile: %s has no decode selections; the planner ranks from the "
                 "container's profile", path.c_str());
    else
        RAD_INFO("--expert-profile: %lld decode-hot entries over %zu layers from %s",
                 (long long)kept, rows.size(), path.c_str());
    return RAD_OK;
}

}  /* namespace rad */
