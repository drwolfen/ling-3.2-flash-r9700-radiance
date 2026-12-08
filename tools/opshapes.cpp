/* opshapes.cpp -- operand shapes, dtype widening and the seeded fill (opshapes.h).
 *
 * Shared by rad-kbench and rad-tune so the tuner and the checker generate identical bytes.
 */
#include "opshapes.h"
#include "tools_rust_ffi.h"

namespace rad {

namespace {

OpdShape from_rust_shape(const RadRustOpdShape& r) {
    OpdShape o;
    o.dtype       = r.dtype;
    o.shape.assign(r.shape, r.shape + (r.rank <= RAD_MAX_RANK ? r.rank : 0));
    o.is_index    = r.is_index;
    o.idx_max     = r.idx_max;
    o.idx_const   = r.idx_const;
    o.idx_unique  = r.idx_unique;
    o.idx_cu      = r.idx_cu;
    o.idx_prefix  = r.idx_prefix;
    o.idx_history = r.idx_history;
    o.fill        = r.fill;
    o.fill_chunk  = r.fill_chunk;
    o.absent      = r.absent;
    return o;
}

void push_rust_shape(void* ctx, const RadRustOpdShape* s) {
    static_cast<std::vector<OpdShape>*>(ctx)->push_back(from_rust_shape(*s));
}

void run_block_cb(void* ctx, int64_t b) {
    (*static_cast<const std::function<void(int64_t)>*>(ctx))(b);
}

}  /* namespace */

int rad_operand_shapes_hook(const RadKernelInfo* k, const Geometry& g, int n_opd,
                            std::vector<OpdShape>* out) {
    if (!k || !k->opd_shape || n_opd <= 0) return RAD_E_UNSUPPORTED;
    out->assign((size_t)n_opd, OpdShape{});
    for (int i = 0; i < n_opd; ++i) {
        RadOpdDesc d{};
        d.idx_const = -1;   /* the ABI's "draw" default */
        const int st = k->opd_shape(g.params(), g.n_params(), i, &d);
        if (st < 0) return st;
        RadRustOpdShape rs{};
        const int rc = rad_rust_opd_desc_convert(&d, &rs);
        if (rc < 0) return rc;
        (*out)[(size_t)i] = from_rust_shape(rs);
    }
    return RAD_OK;
}

int rad_operand_shapes(const std::string& op, const Geometry& g, int n_opd, int64_t M,
                       std::vector<OpdShape>* out, const ShapeCtx* ctx) {
    (void)ctx;
    out->clear();
    return rad_rust_operand_shapes(reinterpret_cast<const uint8_t*>(op.data()), op.size(),
                                   g.params(), g.n_params(), n_opd, M, push_rust_shape, out);
}

void rad_widen(const void* src, uint32_t dtype, int64_t n, std::vector<float>* out) {
    out->assign((size_t)n, 0.0f);
    rad_rust_widen(src, dtype, n, out->data());
}

void rad_narrow(const float* src, uint32_t dtype, int64_t n, void* dst) {
    rad_rust_narrow(src, dtype, n, dst);
}

uint64_t rad_case_seed(uint64_t base, std::string_view op, int band, int domain, int operand) {
    return rad_rust_case_seed(base, reinterpret_cast<const uint8_t*>(op.data()), op.size(),
                              band, domain, operand);
}

const int64_t RAD_FILL_BLOCK = 1 << 16;

void rad_fill_normal_block(float* p, int64_t n, uint64_t seed, int64_t block, float sigma) {
    rad_rust_fill_normal_block(p, n, seed, block, sigma);
}

void rad_fill_normal(float* p, int64_t n, uint64_t seed, float sigma) {
    rad_rust_fill_normal(p, n, seed, sigma);
}

void rad_for_blocks(int64_t nb, const std::function<void(int64_t)>& fn) {
    rad_rust_for_blocks(nb, run_block_cb, const_cast<std::function<void(int64_t)>*>(&fn));
}

}  /* namespace rad */
