/* rad-sidecar -- a weight sidecar: some of a container's plain weights, quantised, in a small
 * container of their own. */
#include "iface.h"
#include "tools_rust_ffi.h"
#include "format/encoding.h"
#include "format/quantise.h"
#include "format/recipe.h"
#include "plugin/registry.h"
#include "rad_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <vector>

using namespace rad;

namespace {

struct SidecarArgs {
    std::string in, out, home;
    std::vector<std::string> recipe_files, quant_flags;
};

void on_in_cb(void* ctx, const uint8_t* p, size_t n) {
    static_cast<SidecarArgs*>(ctx)->in.assign(reinterpret_cast<const char*>(p), n);
}
void on_out_cb(void* ctx, const uint8_t* p, size_t n) {
    static_cast<SidecarArgs*>(ctx)->out.assign(reinterpret_cast<const char*>(p), n);
}
void on_home_cb(void* ctx, const uint8_t* p, size_t n) {
    static_cast<SidecarArgs*>(ctx)->home.assign(reinterpret_cast<const char*>(p), n);
}
void on_recipe_cb(void* ctx, const uint8_t* p, size_t n) {
    static_cast<SidecarArgs*>(ctx)->recipe_files.emplace_back(reinterpret_cast<const char*>(p), n);
}
void on_quant_cb(void* ctx, const uint8_t* p, size_t n) {
    static_cast<SidecarArgs*>(ctx)->quant_flags.emplace_back(reinterpret_cast<const char*>(p), n);
}

void collect_str(void* ctx, const uint8_t* p, size_t n) {
    static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(p), n);
}

std::string basename_of(const std::string& p) {
    std::string out;
    rad_rust_sidecar_basename(reinterpret_cast<const uint8_t*>(p.data()), p.size(),
                              collect_str, &out);
    return out;
}

std::string enc_text(const RadEncoding& e) {
    std::string out;
    rad_rust_sidecar_enc_text(&e, collect_str, &out);
    return out;
}

struct Job {
    const RadFileEntry* e = nullptr;
    std::string         name;
    const CompiledRule* rule = nullptr;
    RadQuantWeight      qw{};
    RadEncoding         enc{};
    int64_t             idx = -1;
    int64_t             bytes = 0;
    double              err = -1;
};

}  /* namespace */

int main(int argc, char** argv) {
    SidecarArgs args;
    const std::string def_home = rad_home();
    bool plan_only = false, verbose = false;
    const int prc = rad_rust_sidecar_parse_args(
        argc, argv, def_home.c_str(), &plan_only, &verbose,
        on_in_cb, on_out_cb, on_home_cb, on_recipe_cb, on_quant_cb, &args);
    if (prc == 1) return 0;
    if (prc != 0) return prc;
    if (verbose) log_set_level(Log::Debug);

    const std::string& in = args.in;
    const std::string& out = args.out;
    const std::string& home = args.home;

    Recipe recipe;
    for (const std::string& q : args.quant_flags) {
        std::string why;
        if (recipe.add_flag(q, &why) < 0) {
            RAD_ERR("--quant %s: %s", q.c_str(), why.c_str());
            return 2;
        }
    }
    for (const std::string& f : args.recipe_files) {
        std::string text, why;
        if (!read_file_bytes(f, &text)) {
            RAD_ERR("--recipe %s cannot be read", f.c_str());
            return 2;
        }
        if (recipe.add_text(text, f, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
    }
    Registry& reg = rad_tools_registry();
    if (rad_load_quantizers(reg, home) < 0) return 1;
    std::deque<CompiledRule> compiled;
    std::map<const RecipeRule*, const CompiledRule*> by_rule;
    for (const RecipeRule& r : recipe.rules()) {
        compiled.emplace_back();
        std::string why;
        if (compiled.back().build(r, reg, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
        by_rule[&r] = &compiled.back();
    }

    RadFile f;
    RAD_TRY(f.open(in.c_str()));
    std::vector<Job> jobs;
    int64_t src_bytes = 0, declined = 0;
    for (int64_t i = 0; i < f.entry_count(); ++i) {
        const RadFileEntry& e = f.entry(i);
        const std::string name = f.str(e.name);
        const RecipeRule* r = recipe.match(name);
        if (!r) continue;
        const RadEncoding& se = f.encoding(e);
        int64_t rows = 1, cols = 1;
        uint8_t err[1024] = {0};
        if (!rad_rust_sidecar_validate_entry(
                reinterpret_cast<const uint8_t*>(r->origin.data()), r->origin.size(),
                reinterpret_cast<const uint8_t*>(r->pattern.data()), r->pattern.size(),
                reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                e.expert, &se, e.rank, e.shape, &rows, &cols, err, sizeof err)) {
            RAD_ERR("%s", reinterpret_cast<const char*>(err));
            return 2;
        }
        Job j;
        j.e = &e;
        j.name = name;
        j.rule = by_rule[r];
        j.qw.name = nullptr;
        j.qw.rank = e.rank;
        for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) j.qw.shape[k] = e.shape[k];
        j.qw.rows = rows;
        j.qw.cols = cols;
        j.qw.layer = e.layer;
        j.qw.expert = -1;
        j.qw.importance = nullptr;
        jobs.push_back(std::move(j));
    }
    for (Job& j : jobs) j.qw.name = j.name.c_str();
    std::vector<Job> keep;
    for (Job& j : jobs) {
        const CompiledRule& c = *j.rule;
        const int st = c.q->encoding(c.params.data(), (int)c.params.size(), &j.qw, &j.enc);
        if (st == RAD_E_UNSUPPORTED) {
            ++declined;
            if (verbose)
                RAD_DEBUG("  %-52s declined by %s: stays in the container", j.name.c_str(),
                          c.q->name);
            continue;
        }
        if (st != RAD_OK || !rad_enc_valid(&j.enc)) {
            RAD_ERR("%s (%s) refuses '%s': %s", c.rule->origin.c_str(), c.rule->quantizer.c_str(),
                    j.name.c_str(), st != RAD_OK ? rad_strerror(st) : "a malformed encoding");
            return 2;
        }
        keep.push_back(std::move(j));
    }
    jobs.swap(keep);
    if (jobs.empty()) {
        RAD_ERR("no entry of %s is matched by a rule its quantiser takes (%lld declined): "
                "nothing to write", in.c_str(), (long long)declined);
        return 2;
    }
    {
        std::vector<RadRustSidecarJobSortKey> keys(jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i) {
            keys[i] = { i, jobs[i].e->layer,
                        reinterpret_cast<const uint8_t*>(jobs[i].name.data()), jobs[i].name.size() };
        }
        std::vector<size_t> order(jobs.size());
        rad_rust_sidecar_sort_jobs(keys.data(), keys.size(), order.data());
        std::vector<Job> sorted;
        sorted.reserve(jobs.size());
        for (size_t idx : order) sorted.push_back(std::move(jobs[idx]));
        jobs.swap(sorted);
    }
    for (Job& j : jobs) j.qw.name = j.name.c_str();
    for (const Job& j : jobs) src_bytes += (int64_t)j.e->bytes;
    if (plan_only) {
        int64_t nb = 0;
        for (const Job& j : jobs) {
            const int64_t b = rad_rust_sidecar_plan_bytes(&j.enc, j.qw.rows, j.qw.cols);
            nb += b;
            std::printf("%-52s %-24s -> %-48s %12lld -> %12lld bytes (%s)\n", j.name.c_str(),
                        enc_text(f.encoding(*j.e)).c_str(), enc_text(j.enc).c_str(),
                        (long long)j.e->bytes, (long long)b, j.rule->q->name);
        }
        std::printf("plan: %zu entries, %lld -> %lld bytes (%.3f); %lld declined\n", jobs.size(),
                    (long long)src_bytes, (long long)nb,
                    src_bytes ? (double)nb / (double)src_bytes : 0.0, (long long)declined);
        return 0;
    }

    RadWriter w;
    RAD_TRY(w.begin(out.c_str()));
    w.set_arch(f.str(f.header().arch_id));
    w.set_model_name(std::string(f.str(f.header().model_name)) + " (weight sidecar)");
    w.set_quant("sidecar");
    w.set_recipe(recipe.text());
    w.set_created_by("rad-sidecar");
    w.meta_i("sidecar.container_bytes", f.size());
    w.meta_i("sidecar.container_entries", f.entry_count());
    w.meta_s("sidecar.container", basename_of(in));
    for (Job& j : jobs) {
        RadWriter::Weight ww;
        ww.name = j.name;
        ww.quantizer = j.rule->rule->quantizer;
        ww.options = j.rule->rule->options_text();
        ww.enc = j.enc;
        ww.rank = j.e->rank;
        for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) ww.shape[k] = j.e->shape[k];
        ww.layer = j.e->layer;
        ww.expert = -1;
        ww.slot = 0;
        j.idx = w.add_weight(ww);
        if (j.idx < 0) { w.abort(); return 1; }
    }
    if (w.seal() < 0) { w.abort(); return 1; }
    int64_t written = 0;
    for (Job& j : jobs) {
        const CompiledRule& c = *j.rule;
        const RadEncoding& se = f.encoding(*j.e);
        const RadFilePlane& sp = f.plane(*j.e, 0);
        const void* sd = f.data(sp);
        EncodedView sv;
        enc_view(se, j.qw.rows, j.qw.cols, &sd, &sv);
        const int64_t C = j.qw.cols;
        double num = 0, den = 0;
        bool decodes = true;
        std::vector<float> dec;
        QuantIo io;
        io.read = [&](int64_t r0, int64_t n, float* o, std::string* why) {
            return enc_decode_rows(sv, r0, n, o, why);
        };
        io.write = [&](int k, int64_t off, const void* data, int64_t bytes) {
            return w.write_plane(j.idx, k, off, data, bytes);
        };
        io.band = [&](int64_t, int64_t n, const float* ref, const void* const* pd) {
            if (!decodes) return;
            EncodedView v;
            std::string why;
            enc_view(j.enc, n, C, pd, &v);
            dec.resize((size_t)(n * C));
            if (enc_decode_rows(v, 0, n, dec.data(), &why) != RAD_OK) {
                RAD_WARN("'%s': nothing decodes what %s wrote (%s); its error is not reported",
                         j.name.c_str(), c.q->name, why.c_str());
                decodes = false;
                return;
            }
            for (int64_t i = 0; i < n * C; ++i) {
                const double d = (double)ref[(size_t)i] - dec[(size_t)i], x = ref[(size_t)i];
                num += d * d;
                den += x * x;
            }
        };
        std::string why;
        const int st = quantise_weight(*c.q, c.params.data(), (int)c.params.size(), j.qw, j.enc,
                                       kQuantBandBytes, io, &why);
        if (st != RAD_OK) {
            RAD_ERR("'%s': %s", j.name.c_str(), why.c_str());
            w.abort();
            return 1;
        }
        j.err = decodes && den > 0 ? std::sqrt(num / den) : -1;
        j.bytes = 0;
        for (int k = 0; k < j.enc.n_planes; ++k) j.bytes += w.plane_bytes(j.idx, k);
        written += j.bytes;
        std::printf("  %-52s %-22s -> %-40s %11lld -> %11lld bytes  rel %.3e  (%s)\n",
                    j.name.c_str(), enc_text(se).c_str(), enc_text(j.enc).c_str(),
                    (long long)j.e->bytes, (long long)j.bytes, j.err, c.q->name);
    }
    if (w.finish() < 0) return 1;
    double worst = 0;
    for (const Job& j : jobs) worst = std::max(worst, j.err);
    std::printf("rad-sidecar: %s: %zu entries of %s, %lld -> %lld bytes of planes (%.3f), worst "
                "rel error %.3e; %lld declined (left in the container)\n", out.c_str(),
                jobs.size(), basename_of(in).c_str(), (long long)src_bytes, (long long)written,
                src_bytes ? (double)written / (double)src_bytes : 0.0, worst, (long long)declined);
    return 0;
}
