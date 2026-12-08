#include "text/unicode_norm.h"
#include "llama/src/unicode.h"
#include "rad_rust_ffi.h"

#include <algorithm>

namespace rad {

static const RadRustNormTablesRef& rust_norm_tables() {
    static const RadRustNormTablesRef t{
        k_decomp_pool, k_decomp_pool_n,
        k_decomp_rows, k_decomp_rows_n,
        k_compose,     k_compose_n,
        k_ccc,         k_ccc_n,
    };
    return t;
}

uint32_t unorm_ccc(uint32_t cpt) {
    return rad_rust_unorm_ccc(k_ccc, k_ccc_n, cpt);
}

void unorm_decompose(std::vector<uint32_t>& cpts, bool compat) {
    if (cpts.empty()) return;
    std::vector<uint32_t> out(cpts.size() * 4 + 16);
    size_t need = rad_rust_unorm_decompose(&rust_norm_tables(), cpts.data(), cpts.size(), compat,
                                           out.data(), out.size());
    if (need > out.size()) {
        out.resize(need);
        need = rad_rust_unorm_decompose(&rust_norm_tables(), cpts.data(), cpts.size(), compat,
                                        out.data(), out.size());
    }
    out.resize(need);
    cpts.swap(out);
}

void unorm_compose(std::vector<uint32_t>& cpts) {
    if (cpts.empty()) return;
    const size_t n = rad_rust_unorm_compose(&rust_norm_tables(), cpts.data(), cpts.size());
    cpts.resize(n);
}

std::string unorm_utf8(const std::string& in, bool compat, bool compose) {
    if (in.empty()) return in;
    std::string out;
    auto cb = +[](const uint8_t* p, size_t n, void* ctx) {
        static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(p), n);
    };
    rad_rust_unorm_utf8(&rust_norm_tables(), reinterpret_cast<const uint8_t*>(in.data()),
                        in.size(), compat, compose, cb, &out);
    return out;
}

}  /* namespace rad */
