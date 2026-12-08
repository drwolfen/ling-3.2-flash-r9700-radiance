/* kbench_core.cpp -- rad-kbench's rules (kbench_core.h). */
#include "kbench_core.h"
#include "tools_rust_ffi.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace rad {
namespace kb {

namespace {

RadRustKfOperandView to_opd_view(const KfOperand& o) {
    RadRustKfOperandView v{};
    v.role          = o.role;
    v.dtype         = o.dtype;
    v.shape         = o.shape.data();
    v.rank          = o.shape.size();
    v.absent        = o.absent;
    v.fill          = o.fill;
    v.is_index      = o.is_index;
    v.idx_unique    = o.idx_unique;
    v.idx_cu        = o.idx_cu;
    v.idx_prefix    = o.idx_prefix;
    v.idx_history   = o.idx_history;
    v.idx_max       = o.idx_max;
    v.idx_const     = o.idx_const;
    v.fill_chunk    = o.fill_chunk;
    v.undrawn       = o.undrawn;
    v.has_enc       = o.has_enc;
    v.enc           = o.enc;
    v.sel           = o.sel.data();
    v.sel_rows      = o.sel_rows.data();
    v.sel_cols      = o.sel_cols.data();
    v.n_sel         = o.sel.size();
    v.have_ref      = o.have_ref;
    v.ref_n         = o.ref_n;
    v.ref_sumsq     = o.ref_sumsq;
    v.ref_nonfinite = o.ref_nonfinite;
    v.sample        = o.sample.data();
    v.n_sample      = o.sample.size();
    v.sketch        = o.sketch.data();
    v.n_sketch      = o.sketch.size();
    return v;
}

void collect_str(void* ctx, const uint8_t* ptr, size_t n) {
    static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), n);
}

void collect_bytes(void* ctx, const uint8_t* ptr, size_t n) {
    static_cast<std::vector<uint8_t>*>(ctx)->assign(ptr, ptr + n);
}

void collect_f32(void* ctx, const float* ptr, size_t n) {
    static_cast<Digest*>(ctx)->sample.assign(ptr, ptr + n);
}

void collect_f64(void* ctx, const double* ptr, size_t n) {
    static_cast<Digest*>(ctx)->sketch.assign(ptr, ptr + n);
}

void collect_i64(void* ctx, const int64_t* ptr, size_t n) {
    static_cast<std::vector<int64_t>*>(ctx)->assign(ptr, ptr + n);
}

void collect_u64_append(void* ctx, const uint64_t* ptr, size_t n) {
    auto* v = static_cast<std::vector<uint64_t>*>(ctx);
    v->insert(v->end(), ptr, ptr + n);
}

void collect_set_str(void* ctx, const uint8_t* ptr, size_t n) {
    static_cast<std::set<std::string>*>(ctx)->insert(
        std::string(reinterpret_cast<const char*>(ptr), n));
}

void collect_digest(void* ctx, const RadRustDigestView* dv) {
    auto* v = static_cast<std::vector<Digest>*>(ctx);
    Digest d;
    d.n         = dv->n;
    d.sumsq     = dv->sumsq;
    d.nonfinite = dv->nonfinite;
    if (dv->sample && dv->n_sample) d.sample.assign(dv->sample, dv->sample + dv->n_sample);
    if (dv->sketch && dv->n_sketch) d.sketch.assign(dv->sketch, dv->sketch + dv->n_sketch);
    v->push_back(std::move(d));
}

struct RatchetCtx {
    Ratchet* r;
};

void collect_lost(void* ctx, const uint8_t* ptr, size_t n) {
    static_cast<RatchetCtx*>(ctx)->r->lost.emplace_back(reinterpret_cast<const char*>(ptr), n);
}

void collect_gained(void* ctx, const uint8_t* ptr, size_t n) {
    static_cast<RatchetCtx*>(ctx)->r->gained.emplace_back(reinterpret_cast<const char*>(ptr), n);
}

void on_geom_set_i(void* ctx, const uint8_t* k, size_t kl, int64_t v) {
    static_cast<Geometry*>(ctx)->set_i(std::string(reinterpret_cast<const char*>(k), kl), v);
}

void on_geom_set_s(void* ctx, const uint8_t* k, size_t kl, const uint8_t* s, size_t sl) {
    static_cast<Geometry*>(ctx)->set_s(std::string(reinterpret_cast<const char*>(k), kl),
                                       std::string(reinterpret_cast<const char*>(s), sl));
}

const TolRow* intern_tol_row(const RadRustTolRow* r) {
    if (!r) return nullptr;
    static std::mutex mu;
    static std::unordered_map<const RadRustTolRow*, TolRow> map;
    std::lock_guard<std::mutex> lk(mu);
    auto [it, inserted] = map.emplace(r, TolRow{ r->op, r->dtype, r->rel_l2 });
    return &it->second;
}

const TieRule* intern_tie_rule(const RadRustTieRule* r) {
    if (!r) return nullptr;
    static std::mutex mu;
    static std::unordered_map<const RadRustTieRule*, TieRule> map;
    std::lock_guard<std::mutex> lk(mu);
    auto [it, inserted] = map.emplace(r, TieRule{ r->op, r->output, r->input, r->lane_stride });
    return &it->second;
}

}  /* namespace */

/* ================================================================== elementwise comparison */
Err compare(const float* got, const float* ref, int64_t n) {
    const RadRustKbErr r = rad_rust_kb_compare(got, ref, n);
    return Err{ r.max_abs, r.max_rel, r.rel_l2, r.n_nonfinite_mismatch, r.n };
}

bool takes_worst(double rel, bool bad, double worst_rel, bool worst_bad) {
    return rad_rust_kb_takes_worst(rel, bad, worst_rel, worst_bad);
}

double worst_of(double a, double b) {
    return rad_rust_kb_worst_of(a, b);
}

/* ================================================================== tolerances */
TolPick tolerance_for(const std::string& op, const Geometry& g, const char* operand) {
    const RadRustTolPick r = rad_rust_kb_tolerance_for(
        reinterpret_cast<const uint8_t*>(op.data()), op.size(), g.params(), g.n_params(), operand);
    return TolPick{ r.rel_l2, intern_tol_row(r.row), r.catch_all };
}

/* ================================================================== index outputs */
bool is_index_dtype(uint32_t dt) {
    return rad_rust_kb_is_index_dtype(dt);
}

const TieRule* tie_rule(const std::string& op, const char* output) {
    return intern_tie_rule(
        rad_rust_kb_tie_rule(reinterpret_cast<const uint8_t*>(op.data()), op.size(), output));
}

bool index_matches(const TieView* tie, int64_t pos, int64_t got, int64_t want) {
    RadRustTieView tv{};
    const RadRustTieView* p = nullptr;
    if (tie) {
        tv.input       = tie->in;
        tv.in_dtype    = tie->in_dtype;
        tv.in_rows     = tie->in_rows;
        tv.in_width    = tie->in_width;
        tv.out_width   = tie->out_width;
        tv.lane_stride = tie->lane_stride;
        tv.id_base     = tie->id_base;
        p = &tv;
    }
    return rad_rust_kb_index_matches(p, pos, got, want);
}

/* ================================================================== the replay's verdict */
void digest_of(const float* v, int64_t n, uint64_t seed, bool sketch, Digest* out) {
    out->n = n;
    out->sample.clear();
    out->sketch.clear();
    rad_rust_kb_digest_of(v, n, seed, sketch, &out->sumsq, &out->nonfinite, collect_f32,
                          collect_f64, out);
}

Digest digest_of(const KfOperand& rec) {
    Digest d;
    d.n = rec.ref_n;
    d.sumsq = rec.ref_sumsq;
    d.nonfinite = rec.ref_nonfinite;
    d.sample = rec.sample;
    d.sketch = rec.sketch;
    return d;
}

OpdVerdict judge_operand(const KfOperand& rec, const Digest& mine, uint64_t pos_seed, double tol,
                         bool exact, const TieView* tie) {
    const RadRustKfOperandView rv = to_opd_view(rec);
    RadRustDigestView mv{};
    mv.n         = mine.n;
    mv.sumsq     = mine.sumsq;
    mv.nonfinite = mine.nonfinite;
    mv.sample    = mine.sample.data();
    mv.n_sample  = mine.sample.size();
    mv.sketch    = mine.sketch.data();
    mv.n_sketch  = mine.sketch.size();
    RadRustTieView tv{};
    const RadRustTieView* tp = nullptr;
    if (tie) {
        tv.input       = tie->in;
        tv.in_dtype    = tie->in_dtype;
        tv.in_rows     = tie->in_rows;
        tv.in_width    = tie->in_width;
        tv.out_width   = tie->out_width;
        tv.lane_stride = tie->lane_stride;
        tv.id_base     = tie->id_base;
        tp = &tv;
    }
    const RadRustOpdVerdict r =
        rad_rust_kb_judge_operand(&rv, &mv, pos_seed, tol, exact, tp);
    return OpdVerdict{ r.rel,           r.sample_rel, r.norm_rel, r.sketch_rel,
                       r.max_abs,       r.max_rel,    r.nonfinite_gap, r.index,
                       r.index_mismatch, r.ties,      r.vacuous,  r.bad };
}

/* ================================================================== keys */
std::string cap_key(const KfCase& c, const std::string& kernel, const std::string& lib, int dom,
                    const Geometry& g) {
    const std::string gs = g.str();
    std::vector<RadRustKfOperandView> opds;
    opds.reserve(c.opd.size());
    for (const KfOperand& o : c.opd) opds.push_back(to_opd_view(o));
    std::string out;
    rad_rust_kb_cap_key(reinterpret_cast<const uint8_t*>(c.op.data()), c.op.size(),
                        reinterpret_cast<const uint8_t*>(kernel.data()), kernel.size(),
                        reinterpret_cast<const uint8_t*>(lib.data()), lib.size(), dom,
                        reinterpret_cast<const uint8_t*>(gs.data()), gs.size(),
                        opds.data(), opds.size(), collect_str, &out);
    return out;
}

uint64_t host_weight_key(const KfOperand& d, size_t k) {
    const RadRustKfOperandView ov = to_opd_view(d);
    return rad_rust_kb_host_weight_key(&ov, k);
}

std::string device_weight_key(const std::string& lib, const std::string& kernel,
                              const KfOperand& d, size_t k, size_t bytes) {
    const RadRustKfOperandView ov = to_opd_view(d);
    std::string out;
    rad_rust_kb_device_weight_key(reinterpret_cast<const uint8_t*>(lib.data()), lib.size(),
                                  reinterpret_cast<const uint8_t*>(kernel.data()), kernel.size(),
                                  &ov, k, bytes, collect_str, &out);
    return out;
}

/* ================================================================== memory */
int64_t case_bytes(const std::vector<KfOperand>& opd) {
    std::vector<RadRustKfOperandView> opds;
    opds.reserve(opd.size());
    for (const KfOperand& o : opd) opds.push_back(to_opd_view(o));
    return rad_rust_kb_case_bytes(opds.data(), opds.size());
}

int64_t default_case_budget(const std::string& meminfo, int64_t* avail) {
    return rad_rust_kb_default_case_budget(reinterpret_cast<const uint8_t*>(meminfo.data()),
                                           meminfo.size(), avail);
}

/* ================================================================== red zones */
Overrun scan_margins(const uint8_t* lo, const uint8_t* hi, int64_t red_bytes, uint8_t fill) {
    const RadRustOverrun r = rad_rust_kb_scan_margins(lo, hi, red_bytes, fill);
    return Overrun{ r.before, r.after };
}

/* ================================================================== what a run found */
int exit_code(const Stats& st, bool strict) {
    RadRustKbStats r{};
    r.checked       = st.checked;
    r.passed        = st.passed;
    r.failed        = st.failed;
    r.skipped       = st.skipped;
    r.capped        = st.capped;
    r.diverged      = st.diverged;
    r.overrun       = st.overrun;
    r.guarded       = st.guarded;
    r.timed         = st.timed;
    r.fuse_failed   = st.fuse_failed;
    r.input_written = st.input_written;
    r.vacuous       = st.vacuous;
    r.stale         = st.stale;
    r.unserved      = st.unserved;
    r.cached        = st.cached;
    r.worst         = st.worst;
    return (int)rad_rust_kb_exit_code(&r, strict);
}

/* ================================================================== where the time went */
double PhaseTimer::stop() {
    if (done_) return 0;
    done_ = true;
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    if (ph_) ph_->add(p_, s);
    return s;
}

std::string phase_line(const Phases& ph, double wall_s) {
    std::vector<const uint8_t*> names;
    std::vector<size_t> lens;
    std::vector<double> times;
    for (const auto& [lib, t] : ph.launch_by_lib) {
        names.push_back(reinterpret_cast<const uint8_t*>(lib.data()));
        lens.push_back(lib.size());
        times.push_back(t);
    }
    std::string out;
    rad_rust_kb_phase_line(ph.s, PH_N, names.data(), lens.data(), times.data(), names.size(),
                           wall_s, collect_str, &out);
    return out;
}

/* ================================================================== timing */
TimeStats time_stats(std::vector<double> v) {
    const RadRustTimeStats r = rad_rust_kb_time_stats(v.data(), v.size());
    return TimeStats{ r.n, r.median, r.min, r.max, r.p90, r.ci_lo, r.ci_hi, r.ci_pct };
}

bool timing_done(const std::vector<double>& v, int min_n, int max_n, double ci_pct) {
    return rad_rust_kb_timing_done(v.data(), v.size(), min_n, max_n, ci_pct);
}

double batch_target_us(double floor_us) {
    return rad_rust_kb_batch_target_us(floor_us);
}

std::string timing_caveat(double median_us, double floor_us, double restore_pct) {
    std::string out;
    rad_rust_kb_timing_caveat(median_us, floor_us, restore_pct, collect_str, &out);
    return out;
}

int64_t batch_launches(double est_us, double target_us, int64_t room, int64_t fixed) {
    return rad_rust_kb_batch_launches(est_us, target_us, room, fixed);
}

int64_t rotation_stride(int64_t bytes) {
    return rad_rust_kb_rotation_stride(bytes);
}

int64_t rotation_copies(int64_t per_launch, int64_t footprint) {
    return rad_rust_kb_rotation_copies(per_launch, footprint);
}

int64_t default_footprint(int64_t cache_bytes) {
    return rad_rust_kb_default_footprint(cache_bytes);
}

bool rotated(int role, int64_t bytes, int64_t big_input) {
    return rad_rust_kb_rotated(role, bytes, big_input);
}

void table_permutation(int64_t n, uint64_t seed, int64_t l, std::vector<int64_t>* out) {
    out->clear();
    rad_rust_kb_table_permutation(n, seed, l, collect_i64, out);
}

int64_t table_count(int64_t copies) {
    return rad_rust_kb_table_count(copies);
}

void table_pointers(const std::vector<uint64_t>& bases, int64_t n, int64_t entry, uint64_t seed,
                    int64_t l, std::vector<uint64_t>* out) {
    rad_rust_kb_table_pointers(bases.data(), bases.size(), n, entry, seed, l, collect_u64_append,
                               out);
}

std::vector<int64_t> skewed_counts(int64_t buckets, int64_t total, int64_t cap, uint64_t seed) {
    std::vector<int64_t> out;
    rad_rust_kb_skewed_counts(buckets, total, cap, seed, collect_i64, &out);
    return out;
}

bool timing_input(const KfOperand& d, const Geometry& g, uint64_t seed, std::vector<uint8_t>* out) {
    const RadRustKfOperandView ov = to_opd_view(d);
    std::vector<uint8_t> tmp;
    if (!rad_rust_kb_timing_input(&ov, g.params(), g.n_params(), seed, collect_bytes, &tmp))
        return false;
    *out = std::move(tmp);
    return true;
}

bool parse_gpu_metrics(const uint8_t* p, size_t n, GpuMetrics* out) {
    RadRustGpuMetrics m{};
    const bool ok = rad_rust_kb_parse_gpu_metrics(p, n, &m);
    *out = GpuMetrics{ m.format,       m.content, m.gfxclk_mhz, m.gfxclk_now_mhz,
                       m.hotspot_c,    m.power_w, m.gfx_busy_pct, m.throttle };
    return ok;
}

std::string throttle_names(uint64_t bits) {
    std::string out;
    rad_rust_kb_throttle_names(bits, collect_str, &out);
    return out;
}

std::string bandwidth_refusal(const std::vector<BwProbe>& probes) {
    std::vector<RadRustBwProbe> ps;
    ps.reserve(probes.size());
    for (const BwProbe& p : probes) ps.push_back({ p.bytes, p.warm_gbs, p.cold_gbs });
    std::string out;
    rad_rust_kb_bandwidth_refusal(ps.data(), ps.size(), collect_str, &out);
    return out;
}

/* ================================================================== hashing */
uint64_t hash64(const void* data, size_t len, uint64_t seed) {
    return rad_rust_kb_hash64(data, len, seed);
}

uint64_t hash_combine(uint64_t h, uint64_t v) {
    return rad_rust_kb_hash_combine(h, v);
}

uint64_t fingerprint(const void* p, size_t n) {
    return rad_rust_kb_fingerprint(p, n);
}

std::string build_id_of(const std::string& path) {
    std::string out;
    rad_rust_kb_build_id_of(reinterpret_cast<const uint8_t*>(path.data()), path.size(),
                            collect_str, &out);
    return out;
}

uint64_t code_identity(const std::string& lib_path, const std::vector<std::string>& exclude) {
    std::vector<const uint8_t*> ptrs;
    std::vector<size_t> lens;
    ptrs.reserve(exclude.size());
    lens.reserve(exclude.size());
    for (const std::string& s : exclude) {
        ptrs.push_back(reinterpret_cast<const uint8_t*>(s.data()));
        lens.push_back(s.size());
    }
    return rad_rust_kb_code_identity(reinterpret_cast<const uint8_t*>(lib_path.data()),
                                     lib_path.size(), ptrs.data(), lens.data(), ptrs.size());
}

/* ================================================================== the reference cache */
void RefCache::open(const std::string& dir, uint64_t identity) {
    on_ = false;
    id_ = identity;
    dir_.clear();
    if (dir.empty() || identity == 0) return;
    uint8_t err[512] = {0};
    std::string sub;
    if (!rad_rust_kb_ref_cache_open(reinterpret_cast<const uint8_t*>(dir.data()), dir.size(),
                                    identity, collect_str, &sub, err, sizeof err)) {
        RAD_WARN("rad-kbench: cannot create the reference cache under %s (%s); running without it",
                 dir.c_str(), reinterpret_cast<const char*>(err));
        return;
    }
    dir_ = std::move(sub);
    on_ = true;
}

std::string RefCache::path_of(uint64_t key) const {
    return dir_ + fmt("/%016llx.rkc", (unsigned long long)key);
}

bool RefCache::get(uint64_t key, std::vector<Digest>* outs) const {
    if (!on_) return false;
    std::vector<Digest> v;
    if (!rad_rust_kb_ref_cache_get(reinterpret_cast<const uint8_t*>(dir_.data()), dir_.size(),
                                   key, collect_digest, &v))
        return false;
    *outs = std::move(v);
    ++hits_;
    return true;
}

void RefCache::put(uint64_t key, const std::vector<Digest>& outs) {
    if (!on_) return;
    std::vector<RadRustDigestView> dvs;
    dvs.reserve(outs.size());
    for (const Digest& d : outs) {
        RadRustDigestView dv{};
        dv.n         = d.n;
        dv.sumsq     = d.sumsq;
        dv.nonfinite = d.nonfinite;
        dv.sample    = d.sample.data();
        dv.n_sample  = d.sample.size();
        dv.sketch    = d.sketch.data();
        dv.n_sketch  = d.sketch.size();
        dvs.push_back(dv);
    }
    uint8_t err[512] = {0};
    if (!rad_rust_kb_ref_cache_put(reinterpret_cast<const uint8_t*>(dir_.data()), dir_.size(),
                                   key, dvs.data(), dvs.size(), err, sizeof err)) {
        if (!warned_) {
            RAD_WARN("rad-kbench: cannot write the reference cache at %s (%s)", dir_.c_str(),
                     reinterpret_cast<const char*>(err));
            warned_ = true;
        }
        return;
    }
    ++writes_;
}

uint64_t ref_cache_key(uint64_t identity, const std::string& kernel, const KfCase& c,
                       const Geometry& g, uint64_t input_hash) {
    std::vector<RadRustKfOperandView> opds;
    opds.reserve(c.opd.size());
    for (const KfOperand& o : c.opd) opds.push_back(to_opd_view(o));
    return rad_rust_kb_ref_cache_key(identity,
                                     reinterpret_cast<const uint8_t*>(kernel.data()), kernel.size(),
                                     reinterpret_cast<const uint8_t*>(c.op.data()), c.op.size(),
                                     c.seed, c.m, g.params(), g.n_params(),
                                     opds.data(), opds.size(), input_hash);
}

/* ================================================================== row coverage ratchet */
std::set<std::string> read_rows_file(const std::string& path, bool* exists) {
    std::set<std::string> rows;
    rad_rust_kb_read_rows_file(reinterpret_cast<const uint8_t*>(path.data()), path.size(),
                               exists, collect_set_str, &rows);
    return rows;
}

int write_rows_file(const std::string& path, const std::set<std::string>& rows) {
    std::vector<const uint8_t*> ptrs;
    std::vector<size_t> lens;
    ptrs.reserve(rows.size());
    lens.reserve(rows.size());
    for (const std::string& r : rows) {
        ptrs.push_back(reinterpret_cast<const uint8_t*>(r.data()));
        lens.push_back(r.size());
    }
    return (int)rad_rust_kb_write_rows_file(reinterpret_cast<const uint8_t*>(path.data()),
                                             path.size(), ptrs.data(), lens.data(), ptrs.size());
}

Ratchet ratchet(const std::set<std::string>& listed, const std::set<std::string>& reached,
                const std::set<std::string>& unknown) {
    auto pack = [](const std::set<std::string>& s, std::vector<const uint8_t*>& ps,
                   std::vector<size_t>& ls) {
        ps.reserve(s.size());
        ls.reserve(s.size());
        for (const std::string& x : s) {
            ps.push_back(reinterpret_cast<const uint8_t*>(x.data()));
            ls.push_back(x.size());
        }
    };
    std::vector<const uint8_t*> lp, rp, up;
    std::vector<size_t> ll, rl, ul;
    pack(listed, lp, ll);
    pack(reached, rp, rl);
    pack(unknown, up, ul);
    Ratchet r;
    RatchetCtx ctx{ &r };
    rad_rust_kb_ratchet(lp.data(), ll.data(), lp.size(), rp.data(), rl.data(), rp.size(),
                        up.data(), ul.data(), up.size(), collect_lost, collect_gained, &ctx);
    return r;
}

std::string rows_file_name(const std::string& fixture_path, const std::string& lib) {
    std::string out;
    rad_rust_kb_rows_file_name(reinterpret_cast<const uint8_t*>(fixture_path.data()),
                               fixture_path.size(),
                               reinterpret_cast<const uint8_t*>(lib.data()), lib.size(),
                               collect_str, &out);
    return out;
}

/* ================================================================== synthetic geometry */
bool satisfy_constraints(const RadKernelInfo* ki, Geometry* g) {
    if (!ki) return false;
    return rad_rust_kb_satisfy_constraints(ki->constraints, ki->n_constraints,
                                           g->params(), g->n_params(),
                                           on_geom_set_i, on_geom_set_s, g);
}

/* ================================================================== skeleton containers */
int write_skeleton(const std::string& src, const std::string& dst, std::string* err) {
    uint8_t buf[1024] = {0};
    const int32_t rc = rad_rust_kb_write_skeleton(
        reinterpret_cast<const uint8_t*>(src.data()), src.size(),
        reinterpret_cast<const uint8_t*>(dst.data()), dst.size(), buf, sizeof buf);
    if (rc != RAD_OK && err && buf[0]) *err = reinterpret_cast<const char*>(buf);
    return (int)rc;
}

}  /* namespace kb */
}  /* namespace rad */
