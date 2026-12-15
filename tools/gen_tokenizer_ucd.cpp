/* gen_tokenizer_ucd -- writes core/text/tokenizer_ucd.cpp, the Unicode tables the pre-tokeniser
 * regex compiler reads.
 *
 * The tables are read out of Oniguruma rather than derived from the UCD files: HuggingFace
 * `tokenizers` runs every Split pattern through Oniguruma, so its answer for `\p{L}`, `\s`, `\w`
 * or `(?i:s)` defines what a pattern means, Unicode version and property quirks included. Each
 * table is `onig_match` per codepoint; the case-folding orbits are Oniguruma's own enumeration.
 *
 * Not built by CMake, since nothing else links the system Oniguruma:
 *
 *   g++ -O2 -std=c++20 -Itools -Iabi tools/gen_tokenizer_ucd.cpp build/librad_rust.a -lonig -ldl -lpthread -lm -o gen_tokenizer_ucd
 *   ./gen_tokenizer_ucd > core/text/tokenizer_ucd.cpp
 *
 * The output records the Oniguruma version. Regenerate when the reference moves to a later
 * Unicode version; tokenizer_regex_test's property and (?i) cases and tokenizer_test's
 * Unicode-version case show what changed.
 */
#include "tools_rust_ffi.h"

#include <oniguruma.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>

namespace {

struct Re {
    regex_t* reg = nullptr;
    OnigRegion* region = nullptr;
    explicit Re(const std::string& pat) {
        OnigErrorInfo einfo;
        const OnigUChar* p = reinterpret_cast<const OnigUChar*>(pat.data());
        const int r = onig_new(&reg, p, p + pat.size(), ONIG_OPTION_NONE, ONIG_ENCODING_UTF8,
                               ONIG_SYNTAX_RUBY, &einfo);
        if (r != ONIG_NORMAL) {
            std::fprintf(stderr, "onig_new(%s) failed: %d\n", pat.c_str(), r);
            std::exit(1);
        }
        region = onig_region_new();
    }
    ~Re() {
        if (region) onig_region_free(region, 1);
        if (reg) onig_free(reg);
    }
    Re(const Re&) = delete;
    Re& operator=(const Re&) = delete;

    bool matches_whole(const uint8_t* utf8, size_t utf8_len) const {
        const OnigUChar* b = reinterpret_cast<const OnigUChar*>(utf8);
        const OnigUChar* e = b + utf8_len;
        return onig_match(reg, b, e, b, region, ONIG_OPTION_NONE) == static_cast<int>(utf8_len);
    }
};

struct OnigCtx {
    std::unordered_map<std::string, std::unique_ptr<Re>> cache;
};

bool onig_match_cb(void* ctx, const char* pat, const uint8_t* utf8, size_t utf8_len) {
    auto* oc = static_cast<OnigCtx*>(ctx);
    auto& slot = oc->cache[pat];
    if (!slot) slot = std::make_unique<Re>(pat);
    return slot->matches_whole(utf8, utf8_len);
}

void onig_casefold_cb(void*, const uint8_t* utf8, size_t utf8_len,
                      RadRustUcdCaseFoldItemCb on_item, void* emit_ctx) {
    OnigCaseFoldCodeItem items[ONIGENC_GET_CASE_FOLD_CODES_MAX_NUM];
    const OnigUChar* b = reinterpret_cast<const OnigUChar*>(utf8);
    const int k = ONIGENC_GET_CASE_FOLD_CODES_BY_STR(
        ONIG_ENCODING_UTF8, ONIGENC_CASE_FOLD_DEFAULT, b, b + utf8_len, items);
    for (int i = 0; i < k; ++i) {
        on_item(emit_ctx, items[i].byte_len, items[i].code_len, items[i].code[0]);
    }
}

}  /* namespace */

int main() {
    OnigEncoding encs[] = { ONIG_ENCODING_UTF8 };
    onig_initialize(encs, 1);

    OnigCtx ctx;
    const int rc = rad_rust_gen_tokenizer_ucd_emit(
        ONIGURUMA_VERSION_MAJOR, ONIGURUMA_VERSION_MINOR, ONIGURUMA_VERSION_TEENY,
        onig_match_cb, onig_casefold_cb, &ctx, nullptr, nullptr, nullptr);
    onig_end();
    return rc;
}
