/* kfixture.cpp -- reading and writing the recorded reference (see kfixture.h). */
#include "kfixture.h"
#include "opshapes.h"
#include "tools_rust_ffi.h"
#include "format/encoding.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cstring>

namespace rad {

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

KfOperand from_opd_view(const RadRustKfOperandView* v) {
    KfOperand o;
    o.role          = v->role;
    o.dtype         = v->dtype;
    if (v->shape && v->rank) o.shape.assign(v->shape, v->shape + v->rank);
    o.absent        = v->absent;
    o.fill          = v->fill;
    o.is_index      = v->is_index;
    o.idx_unique    = v->idx_unique;
    o.idx_cu        = v->idx_cu;
    o.idx_prefix    = v->idx_prefix;
    o.idx_history   = v->idx_history;
    o.idx_max       = v->idx_max;
    o.idx_const     = v->idx_const;
    o.fill_chunk    = v->fill_chunk;
    o.undrawn       = v->undrawn;
    o.has_enc       = v->has_enc;
    o.enc           = v->enc;
    if (v->n_sel) {
        o.sel.assign(v->sel, v->sel + v->n_sel);
        o.sel_rows.assign(v->sel_rows, v->sel_rows + v->n_sel);
        o.sel_cols.assign(v->sel_cols, v->sel_cols + v->n_sel);
    }
    o.have_ref      = v->have_ref;
    o.ref_n         = v->ref_n;
    o.ref_sumsq     = v->ref_sumsq;
    o.ref_nonfinite = v->ref_nonfinite;
    if (v->sample && v->n_sample) o.sample.assign(v->sample, v->sample + v->n_sample);
    if (v->sketch && v->n_sketch) o.sketch.assign(v->sketch, v->sketch + v->n_sketch);
    return o;
}

void collect_i64(void* ctx, const int64_t* ptr, size_t n) {
    static_cast<std::vector<int64_t>*>(ctx)->assign(ptr, ptr + n);
}

void collect_f32(void* ctx, const float* ptr, size_t n) {
    static_cast<std::vector<float>*>(ctx)->assign(ptr, ptr + n);
}

void collect_f64(void* ctx, const double* ptr, size_t n) {
    static_cast<std::vector<double>*>(ctx)->assign(ptr, ptr + n);
}

void collect_bytes(void* ctx, const uint8_t* ptr, size_t n) {
    static_cast<std::vector<uint8_t>*>(ctx)->assign(ptr, ptr + n);
}

void collect_plane(void* ctx, size_t idx, const uint8_t* ptr, size_t n) {
    auto* out = static_cast<std::vector<std::vector<uint8_t>>*>(ctx);
    if (idx >= out->size()) out->resize(idx + 1);
    (*out)[idx].assign(ptr, ptr + n);
}

int32_t planes_logical_cb(void*, const RadEncoding* enc, const int32_t* sel, int32_t n_sel,
                          const int64_t* rows, const int64_t* cols, const uint8_t* const* data,
                          uint32_t dt, int64_t n, uint8_t* out, uint8_t* why, size_t why_cap) {
    const void* ptrs[RAD_ENC_MAX_PLANES] = {};
    for (int i = 0; i < n_sel && i < RAD_ENC_MAX_PLANES; ++i) ptrs[i] = data[i];
    std::string w;
    const int rc = enc_selection_logical(*enc, sel, n_sel, rows, cols, ptrs, dt, n, out, &w);
    if (rc != RAD_OK && why && why_cap > 0) {
        const size_t cp = std::min(w.size(), why_cap - 1);
        std::memcpy(why, w.data(), cp);
        why[cp] = 0;
    }
    return (int32_t)rc;
}

void on_kf_meta(void* ctx, uint32_t version, const uint8_t* source, size_t source_len,
                const uint8_t* oracle, size_t oracle_len, const uint8_t* recorded,
                size_t recorded_len, size_t n_cases) {
    auto* kf = static_cast<Kfixture*>(ctx);
    kf->version = version;
    kf->source.assign(reinterpret_cast<const char*>(source), source_len);
    kf->oracle.assign(reinterpret_cast<const char*>(oracle), oracle_len);
    kf->recorded.assign(reinterpret_cast<const char*>(recorded), recorded_len);
    kf->cases.clear();
    kf->cases.reserve(n_cases);
}

void* on_kf_case(void* ctx, const uint8_t* op, size_t op_len, uint64_t seed, int64_t m,
                 const uint8_t* band, size_t band_len, size_t n_params, size_t n_opd) {
    auto* kf = static_cast<Kfixture*>(ctx);
    kf->cases.emplace_back();
    KfCase& c = kf->cases.back();
    c.op.assign(reinterpret_cast<const char*>(op), op_len);
    c.seed = seed;
    c.m    = m;
    c.band.assign(reinterpret_cast<const char*>(band), band_len);
    c.params.reserve(n_params);
    c.opd.reserve(n_opd);
    return &c;
}

void on_kf_param(void* case_ctx, const uint8_t* key, size_t key_len, int32_t kind, int64_t i,
                 double d, const uint8_t* s, size_t s_len) {
    auto* c = static_cast<KfCase*>(case_ctx);
    KfParam p;
    p.key.assign(reinterpret_cast<const char*>(key), key_len);
    p.kind = kind;
    p.i    = i;
    p.d    = d;
    p.s.assign(reinterpret_cast<const char*>(s), s_len);
    c->params.push_back(std::move(p));
}

void on_kf_opd(void* case_ctx, const RadRustKfOperandView* opd) {
    static_cast<KfCase*>(case_ctx)->opd.push_back(from_opd_view(opd));
}

KfOperand kf_table_entry(const KfOperand& d) {
    KfOperand one = d;
    one.role = RAD_OPD_WEIGHT;
    if (!d.shape.empty()) one.shape.assign(d.shape.begin() + 1, d.shape.end());
    return one;
}

}  /* namespace */

uint64_t kf_operand_seed(uint64_t case_seed, int k) {
    return rad_rust_kf_operand_seed(case_seed, k);
}

void kf_sample_positions(uint64_t seed, int64_t n, std::vector<int64_t>* out) {
    out->clear();
    rad_rust_kf_sample_positions(seed, n, collect_i64, out);
}

int Kfixture::save(const std::string& path) const {
    std::vector<RadRustKfCaseView> cviews(cases.size());
    std::vector<std::vector<RadRustKfParamView>> pviews(cases.size());
    std::vector<std::vector<RadRustKfOperandView>> oviews(cases.size());
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const KfCase& c = cases[ci];
        pviews[ci].reserve(c.params.size());
        for (const KfParam& p : c.params) {
            RadRustKfParamView pv{};
            pv.key     = reinterpret_cast<const uint8_t*>(p.key.data());
            pv.key_len = p.key.size();
            pv.kind    = p.kind;
            pv.i       = p.i;
            pv.d       = p.d;
            pv.s       = reinterpret_cast<const uint8_t*>(p.s.data());
            pv.s_len   = p.s.size();
            pviews[ci].push_back(pv);
        }
        oviews[ci].reserve(c.opd.size());
        for (const KfOperand& o : c.opd) oviews[ci].push_back(to_opd_view(o));

        RadRustKfCaseView& cv = cviews[ci];
        cv.op       = reinterpret_cast<const uint8_t*>(c.op.data());
        cv.op_len   = c.op.size();
        cv.params   = pviews[ci].data();
        cv.n_params = pviews[ci].size();
        cv.opd      = oviews[ci].data();
        cv.n_opd    = oviews[ci].size();
        cv.seed     = c.seed;
        cv.m        = c.m;
        cv.band     = reinterpret_cast<const uint8_t*>(c.band.data());
        cv.band_len = c.band.size();
    }
    RadRustKfFileView fv{};
    fv.version      = version;
    fv.source       = reinterpret_cast<const uint8_t*>(source.data());
    fv.source_len   = source.size();
    fv.oracle       = reinterpret_cast<const uint8_t*>(oracle.data());
    fv.oracle_len   = oracle.size();
    fv.recorded     = reinterpret_cast<const uint8_t*>(recorded.data());
    fv.recorded_len = recorded.size();
    fv.cases        = cviews.data();
    fv.n_cases      = cviews.size();
    return (int)rad_rust_kf_save(path.c_str(), &fv);
}

int Kfixture::load(const std::string& path) {
    return (int)rad_rust_kf_load(path.c_str(), on_kf_meta, on_kf_case, on_kf_param, on_kf_opd,
                                 this);
}

void kf_reduce(const float* v, int64_t n, uint64_t seed, double* sumsq, int64_t* nonfinite,
               std::vector<float>* sample) {
    sample->clear();
    rad_rust_kf_reduce(v, n, seed, sumsq, nonfinite, collect_f32, sample);
}

void kf_sketch(const float* v, int64_t n, uint64_t seed, std::vector<double>* out) {
    out->clear();
    rad_rust_kf_sketch(v, n, seed, collect_f64, out);
}

void kf_draw(const std::vector<KfOperand>& opd, size_t k, int64_t M, int64_t vocab_rows,
             uint64_t seed, std::vector<uint8_t>* out) {
    std::vector<RadRustKfOperandView> views;
    views.reserve(opd.size());
    for (const KfOperand& o : opd) views.push_back(to_opd_view(o));
    out->clear();
    rad_rust_kf_draw(views.data(), views.size(), k, M, vocab_rows, seed, planes_logical_cb,
                     nullptr, collect_bytes, out);
}

uint64_t kf_weight_seed(const KfOperand& d, size_t k) {
    const RadRustKfOperandView ov = to_opd_view(d);
    return rad_rust_kf_weight_seed(&ov, k);
}

void kf_draw_entry_planes(const KfOperand& d, size_t k, int64_t e,
                          std::vector<std::vector<uint8_t>>* out) {
    out->assign(d.sel.size(), {});
    const RadRustKfOperandView ov = to_opd_view(d);
    rad_rust_kf_draw_entry_planes(&ov, k, e, collect_plane, out);
}

int kf_draw_table(const KfOperand& d, size_t k, std::vector<uint8_t>* out, std::string* why) {
    out->clear();
    const RadRustKfOperandView ov = to_opd_view(d);
    uint8_t err[512] = {0};
    const int32_t rc = rad_rust_kf_draw_table(&ov, k, planes_logical_cb, nullptr, collect_bytes,
                                              out, err, sizeof err);
    if (rc != RAD_OK && why && err[0]) *why = reinterpret_cast<const char*>(err);
    return (int)rc;
}

int kf_lay_table(const RadKernelInfo* info, const RadParam* p, int n_p, int operand,
                 const KfOperand& d, const KfEntryPlanes& planes, RadLayout* lay,
                 std::vector<uint8_t>* out) {
    out->clear();
    if (!info || !info->layout || !d.has_enc) return RAD_E_UNSUPPORTED;
    if (d.shape.size() < 2 || d.shape[0] <= 0) return RAD_E_SHAPE;
    const KfOperand one = kf_table_entry(d);
    std::vector<std::vector<uint8_t>> pl;
    std::vector<uint8_t> laid;
    for (int64_t e = 0; e < d.shape[0]; ++e) {
        int rc = planes(e, &pl);
        if (rc != RAD_OK) return rc;
        RadLayout le{};
        rc = kf_lay_weight(info, p, n_p, operand, one, pl, &le, &laid);
        if (rc != RAD_OK) return rc;
        if (e == 0) {
            const int64_t declared = rad_dtype_bytes(le.dtype, rad_numel(one.shape));
            if (declared > 0 && declared != le.bytes) return RAD_E_SHAPE;
            *lay = le;
            out->reserve((size_t)(le.bytes * d.shape[0]));
        } else if (le.bytes != lay->bytes || le.dtype != lay->dtype) {
            return RAD_E_SHAPE;
        }
        out->insert(out->end(), laid.begin(), laid.end());
    }
    return RAD_OK;
}

void kf_operand_enc(const WeightInfo& w, KfOperand* d) {
    d->has_enc = true;
    d->enc = w.enc;
    d->sel.assign(w.sel, w.sel + w.n_sel);
    d->sel_rows.assign(w.sel_rows, w.sel_rows + w.n_sel);
    d->sel_cols.assign(w.sel_cols, w.sel_cols + w.n_sel);
}

void kf_draw_planes(const KfOperand& d, uint64_t seed, std::vector<std::vector<uint8_t>>* out) {
    out->assign(d.sel.size(), {});
    const RadRustKfOperandView ov = to_opd_view(d);
    rad_rust_kf_draw_planes(&ov, seed, collect_plane, out);
}

int kf_planes_logical(const KfOperand& d, const std::vector<std::vector<uint8_t>>& planes,
                      std::vector<uint8_t>* out, std::string* why) {
    const int64_t n = rad_numel(d.shape);
    out->assign((size_t)rad_dtype_bytes(d.dtype, n), 0);
    const void* data[RAD_ENC_MAX_PLANES] = {};
    for (size_t k = 0; k < planes.size() && k < RAD_ENC_MAX_PLANES; ++k)
        data[k] = planes[k].data();
    return enc_selection_logical(d.enc, d.sel.data(), (int)d.sel.size(), d.sel_rows.data(),
                                 d.sel_cols.data(), data, d.dtype, n, out->data(), why);
}

int kf_lay_weight(const RadKernelInfo* info, const RadParam* p, int n_p, int operand,
                  const KfOperand& d, const std::vector<std::vector<uint8_t>>& planes,
                  RadLayout* lay, std::vector<uint8_t>* out) {
    if (!info || !info->layout || !d.has_enc) return RAD_E_UNSUPPORTED;
    RadTensor pt[RAD_ENC_MAX_PLANES];
    const int n = (int)d.sel.size();
    for (int k = 0; k < n; ++k) {
        pt[k] = RadTensor{};
        pt[k].data  = const_cast<uint8_t*>(planes[(size_t)k].data());
        pt[k].dtype = d.enc.plane[d.sel[(size_t)k]].dtype;
        pt[k].rank  = 2;
        pt[k].shape[0] = d.sel_rows[(size_t)k];
        pt[k].shape[1] = d.sel_cols[(size_t)k];
        rad_tensor_pack(&pt[k]);
    }
    *lay = RadLayout{};
    const int rc = info->layout(p, n_p, operand, &d.enc, d.sel.data(), pt, n, lay);
    if (rc != RAD_OK) return rc;
    if (lay->bytes <= 0 || !info->relayout) return RAD_E_STATE;
    out->assign((size_t)lay->bytes, 0);
    return info->relayout(p, n_p, operand, &d.enc, d.sel.data(), pt, n, out->data(), lay->bytes);
}

int64_t kf_vocab_rows(const std::vector<KfOperand>& opd) {
    std::vector<RadRustKfOperandView> views;
    views.reserve(opd.size());
    for (const KfOperand& o : opd) views.push_back(to_opd_view(o));
    return rad_rust_kf_vocab_rows(views.data(), views.size());
}

void kf_describe_laid(const KfOperand& d, const RadLayout& lay, void* data, RadTensor* out) {
    *out = RadTensor{};
    out->data  = data;
    out->dtype = lay.dtype;
    out->rank  = (uint32_t)d.shape.size();
    for (size_t i = 0; i < d.shape.size() && i < RAD_MAX_RANK; ++i)
        out->shape[i] = d.shape[i];
    rad_tensor_pack(out);
}

}  /* namespace rad */
