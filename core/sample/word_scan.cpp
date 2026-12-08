/* word_scan.cpp -- the Aho-Corasick build behind word_scan.h. */
#include "word_scan.h"

#include <algorithm>

namespace rad {

WordScanner::~WordScanner() {
    if (rust_) rad_rust_word_scanner_free(rust_);
}

WordScanner& WordScanner::operator=(WordScanner&& o) noexcept {
    if (this != &o) {
        if (rust_) rad_rust_word_scanner_free(rust_);
        rust_ = o.rust_;
        max_len_ = o.max_len_;
        o.rust_ = nullptr;
        o.max_len_ = 0;
    }
    return *this;
}

int WordScanner::build(const std::vector<std::string>& words, std::string* err) {
    if (!rust_) rust_ = rad_rust_word_scanner_new();
    std::vector<const uint8_t*> ptrs;
    std::vector<size_t> lens;
    ptrs.reserve(words.size());
    lens.reserve(words.size());
    for (const std::string& w : words) {
        ptrs.push_back(reinterpret_cast<const uint8_t*>(w.data()));
        lens.push_back(w.size());
    }
    char err_buf[256] = "";
    const int32_t rc = rad_rust_word_scanner_build(
        rust_, ptrs.data(), lens.data(), words.size(),
        reinterpret_cast<uint8_t*>(err_buf), sizeof err_buf);
    if (rc != RAD_OK) {
        if (err && err_buf[0]) *err = err_buf;
        return (int)rc;
    }
    max_len_ = rad_rust_word_scanner_max_len(rust_);
    return RAD_OK;
}

}  /* namespace rad */
