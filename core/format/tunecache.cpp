/* tunecache.cpp -- read and write the tuning cache. tunecache.h's format description is the
 * specification.
 */
#include "tunecache.h"
#include "format_rust_ffi.h"

#include <algorithm>
#include <cstring>

namespace rad {

namespace {

void collect_bytes(void* ctx, const uint8_t* ptr, size_t len) {
    static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), len);
}

void collect_pair(void* ctx, const uint8_t* key, size_t key_len, int64_t val) {
    static_cast<std::vector<std::pair<std::string, int64_t>>*>(ctx)->emplace_back(
        std::string(reinterpret_cast<const char*>(key), key_len), val);
}

void collect_row(void* ctx, const RadRustTuneRow* row) {
    auto* tc = static_cast<TuneCache*>(ctx);
    TuneRow r;
    r.kernel.assign(reinterpret_cast<const char*>(row->kernel), row->kernel_len);
    r.plugin.assign(reinterpret_cast<const char*>(row->plugin), row->plugin_len);
    r.choice.assign(reinterpret_cast<const char*>(row->choice), row->choice_len);
    r.geom.assign(reinterpret_cast<const char*>(row->geom), row->geom_len);
    r.us = row->us;
    r.measured.assign(reinterpret_cast<const char*>(row->measured), row->measured_len);
    tc->put(r);
}

}  /* namespace */

std::string TuneCache::rel_path(const std::string& machine) {
    std::string out;
    rad_rust_tunecache_rel_path(reinterpret_cast<const uint8_t*>(machine.data()), machine.size(),
                                collect_bytes, &out);
    return out;
}

std::string TuneCache::path_for(const std::string& home, const std::string& machine) {
    std::string out;
    rad_rust_tunecache_path_for(reinterpret_cast<const uint8_t*>(home.data()), home.size(),
                                reinterpret_cast<const uint8_t*>(machine.data()), machine.size(),
                                collect_bytes, &out);
    return out;
}

std::string TuneCache::now_iso8601() {
    uint8_t buf[32] = {0};
    const size_t n = rad_rust_tunecache_now_iso8601(buf, sizeof buf);
    return std::string(reinterpret_cast<const char*>(buf), n);
}

std::string TuneCache::canon_geometry(const Geometry& g) {
    /* Sorted by key, so the spelling is independent of parameter order (unlike Geometry::str()). */
    std::vector<std::string> kv;
    const RadParam* p = g.params();
    for (int i = 0; i < g.n_params(); ++i) {
        if (p[i].kind == RAD_P_STR)
            kv.push_back(fmt("%s=%s", p[i].key, p[i].sval ? p[i].sval : ""));
        else if (p[i].kind == RAD_P_F64)
            /* %.17g round-trips a double exactly, so keys differing only in eps or rope theta
             * stay distinct. */
            kv.push_back(fmt("%s=%.17g", p[i].key, p[i].dval));
        else
            kv.push_back(fmt("%s=%lld", p[i].key, p[i].ival));
    }
    std::sort(kv.begin(), kv.end());
    std::string out;
    for (auto& s : kv) { if (!out.empty()) out += ' '; out += s; }
    return out;
}

std::string TuneCache::canon_choice(const std::vector<std::pair<std::string, int64_t>>& c) {
    std::vector<const uint8_t*> ks;
    std::vector<size_t> kls;
    std::vector<int64_t> vs;
    ks.reserve(c.size());
    kls.reserve(c.size());
    vs.reserve(c.size());
    for (const auto& e : c) {
        ks.push_back(reinterpret_cast<const uint8_t*>(e.first.data()));
        kls.push_back(e.first.size());
        vs.push_back(e.second);
    }
    std::string out;
    rad_rust_tunecache_canon_choice(ks.data(), kls.data(), vs.data(), c.size(),
                                    collect_bytes, &out);
    return out;
}

std::vector<std::pair<std::string, int64_t>> TuneCache::parse_choice(std::string_view s) {
    std::vector<std::pair<std::string, int64_t>> out;
    rad_rust_tunecache_parse_choice(reinterpret_cast<const uint8_t*>(s.data()), s.size(),
                                    collect_pair, &out);
    return out;
}

std::string TuneCache::index_key(std::string_view k, std::string_view p, std::string_view g) {
    std::string s;
    s.reserve(k.size() + p.size() + g.size() + 2);
    s.append(k); s.push_back('\x1f');
    s.append(p); s.push_back('\x1f');
    s.append(g);
    return s;
}

const TuneRow* TuneCache::find(std::string_view k, std::string_view p, std::string_view g) const {
    auto it = index_.find(index_key(k, p, g));
    return it == index_.end() ? nullptr : &rows_[it->second];
}

void TuneCache::put(const TuneRow& r) {
    std::string key = index_key(r.kernel, r.plugin, r.geom);
    auto it = index_.find(key);
    if (it != index_.end()) { rows_[it->second] = r; return; }
    index_.emplace(std::move(key), rows_.size());
    rows_.push_back(r);
}

int TuneCache::load(const std::string& home, const std::string& machine) {
    rows_.clear();
    index_.clear();
    machine_ = machine;

    const std::string path = path_for(home, machine);
    size_t bad = 0;
    uint8_t err[1024] = {0};
    const int32_t rc = rad_rust_tunecache_load(
        reinterpret_cast<const uint8_t*>(home.data()), home.size(),
        reinterpret_cast<const uint8_t*>(machine.data()), machine.size(),
        collect_row, this, &bad, err, sizeof err);
    if (rc != RAD_OK) {
        if (err[0]) RAD_WARN("%s", reinterpret_cast<const char*>(err));
        return (int)rc;
    }
    if (bad > 0)
        RAD_WARN("%s: %zu malformed row(s) ignored. A cache is an optimisation; a typo in it must "
                 "not stop a server.", path.c_str(), bad);
    RAD_DEBUG("tune cache %s: %zu row(s)", path.c_str(), rows_.size());
    return RAD_OK;
}

int TuneCache::save(const std::string& home) const {
    std::vector<RadRustTuneRow> r_rows;
    r_rows.reserve(rows_.size());
    for (const TuneRow& r : rows_) {
        if (r.kernel.find(' ') != std::string::npos ||
            r.plugin.find(' ') != std::string::npos ||
            r.choice.find(' ') != std::string::npos) {
            RAD_WARN("tune cache: skipping '%s' -- a name with a space in it cannot be written "
                     "to a whitespace-delimited row", r.kernel.c_str());
            continue;
        }
        r_rows.push_back(RadRustTuneRow{
            reinterpret_cast<const uint8_t*>(r.kernel.data()), r.kernel.size(),
            reinterpret_cast<const uint8_t*>(r.plugin.data()), r.plugin.size(),
            reinterpret_cast<const uint8_t*>(r.choice.data()), r.choice.size(),
            reinterpret_cast<const uint8_t*>(r.geom.data()), r.geom.size(),
            r.us,
            reinterpret_cast<const uint8_t*>(r.measured.data()), r.measured.size(),
        });
    }
    uint8_t err[1024] = {0};
    const int32_t rc = rad_rust_tunecache_save(
        reinterpret_cast<const uint8_t*>(home.data()), home.size(),
        reinterpret_cast<const uint8_t*>(machine_.data()), machine_.size(),
        r_rows.data(), r_rows.size(), err, sizeof err);
    if (rc != RAD_OK && err[0]) RAD_ERR("%s", reinterpret_cast<const char*>(err));
    return (int)rc;
}

}  /* namespace rad */
