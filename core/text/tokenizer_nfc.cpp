#include "text/tokenizer_nfc.h"
#include "text/unicode_norm.h"
#include "util/simd.h"
#include "rad_rust_ffi.h"

#include <algorithm>
#include <vector>

namespace rad {

namespace {
struct NfcQuickHolder {
    RadRustNfcQuick* q = nullptr;
    NfcQuickHolder() {
        const RadRustNormTablesRef tbl{
            k_decomp_pool, k_decomp_pool_n,
            k_decomp_rows, k_decomp_rows_n,
            k_compose,     k_compose_n,
            k_ccc,         k_ccc_n,
        };
        q = rad_rust_nfc_quick_new(&tbl);
    }
    ~NfcQuickHolder() { rad_rust_nfc_quick_free(q); }
};
}  /* namespace */

bool tok_nfc(std::string& text) {
    if (text.empty()) return false;
    static const NfcQuickHolder h;
    auto cb = +[](const uint8_t* p, size_t n, void* ctx) {
        static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(p), n);
    };
    const int32_t rc = rad_rust_nfc_quick_apply(
        h.q, reinterpret_cast<const uint8_t*>(text.data()), text.size(), cb, &text);
    return rc > 0;
}

}  /* namespace rad */
