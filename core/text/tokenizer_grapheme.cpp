/* tokenizer_grapheme.cpp -- extended grapheme clusters and the precompiled normaliser
 * (tokenizer_grapheme.h). */
#include "text/tokenizer_grapheme.h"
#include "text/text_rust_ffi.h"
#include "rad_internal.h"

namespace rad {

size_t grapheme_end(const uint32_t* cps, size_t n, size_t i) {
    return rad_rust_grapheme_end(cps, n, i);
}

/* ================================================================== the precompiled map */
PrecompiledMap::~PrecompiledMap() {
    if (rust_) rad_rust_precompiled_free(rust_);
}

PrecompiledMap& PrecompiledMap::operator=(PrecompiledMap&& o) noexcept {
    if (this != &o) {
        if (rust_) rad_rust_precompiled_free(rust_);
        rust_ = o.rust_;
        ready_ = o.ready_;
        o.rust_ = nullptr;
        o.ready_ = false;
    }
    return *this;
}

int PrecompiledMap::load(std::string_view b64, std::string* why) {
    if (!rust_) rust_ = rad_rust_precompiled_new();
    ready_ = false;
    const int32_t rc = rad_rust_precompiled_load(
        rust_, reinterpret_cast<const uint8_t*>(b64.data()), b64.size());
    if (rc != RAD_OK) {
        if (why) *why = "the precompiled charsmap is invalid";
        return (int)rc;
    }
    ready_ = rad_rust_precompiled_ready(rust_);
    return RAD_OK;
}

std::string PrecompiledMap::normalize(std::string_view text) const {
    if (!rust_ || !ready_ || text.empty()) return std::string(text);
    std::string out(text.size() * 4 + 64, '\0');
    size_t need = rad_rust_precompiled_normalize(
        rust_, reinterpret_cast<const uint8_t*>(text.data()), text.size(),
        reinterpret_cast<uint8_t*>(out.data()), out.size());
    if (need > out.size()) {
        out.resize(need);
        need = rad_rust_precompiled_normalize(
            rust_, reinterpret_cast<const uint8_t*>(text.data()), text.size(),
            reinterpret_cast<uint8_t*>(out.data()), out.size());
    }
    out.resize(need);
    return out;
}

}  /* namespace rad */
