#include "text/tokenizer_regex.h"
#include "text/tokenizer_ucd.h"
#include "text/text_rust_ffi.h"
#include "rad_internal.h"

namespace rad {

static_assert(sizeof(TokSpan) == sizeof(RadRustTokSpan), "TokSpan layout mismatch");
static_assert(sizeof(ucd::GcRun) == sizeof(RadRustTokGcRun), "GcRun layout mismatch");
static_assert(sizeof(ucd::CpRange) == sizeof(RadRustTokCpRange), "CpRange layout mismatch");
static_assert(sizeof(ucd::ScriptTable) == sizeof(RadRustTokScript), "ScriptTable layout mismatch");

namespace {

const RadRustTokUcdRef& tok_ucd_ref() {
    static const RadRustTokUcdRef r{
        reinterpret_cast<const RadRustTokGcRun*>(ucd::k_gc_runs),
        ucd::k_gc_runs_n,
        reinterpret_cast<const RadRustTokCpRange*>(ucd::k_white_space),
        ucd::k_white_space_n,
        reinterpret_cast<const RadRustTokCpRange*>(ucd::k_digit),
        ucd::k_digit_n,
        reinterpret_cast<const RadRustTokCpRange*>(ucd::k_word),
        ucd::k_word_n,
        reinterpret_cast<const RadRustTokCpRange*>(ucd::k_word_class),
        ucd::k_word_class_n,
        reinterpret_cast<const RadRustTokScript*>(ucd::k_scripts),
        ucd::k_scripts_n,
        ucd::k_case_orbits,
        ucd::k_case_orbits_n,
        ucd::k_case_multi,
        ucd::k_case_multi_n,
    };
    return r;
}

void append_spans(void* ctx, const RadRustTokSpan* ptr, size_t len) {
    if (!ctx || !ptr || len == 0) return;
    auto* out = static_cast<std::vector<TokSpan>*>(ctx);
    const auto* spans = reinterpret_cast<const TokSpan*>(ptr);
    out->insert(out->end(), spans, spans + len);
}

void assign_str(void* ctx, const uint8_t* ptr, size_t len) {
    if (!ctx || !ptr || len == 0) return;
    static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), len);
}

void append_str(void* ctx, const uint8_t* ptr, size_t len) {
    if (!ctx || !ptr || len == 0) return;
    static_cast<std::string*>(ctx)->append(reinterpret_cast<const char*>(ptr), len);
}

}  /* namespace */

struct TokRegex::Dfa {
    RadRustTokRegex* rust = nullptr;
    ~Dfa() {
        if (rust) rad_rust_tok_regex_free(rust);
    }
};

TokRegex::~TokRegex() = default;
size_t TokRegex::n_states() const { return dfa_ ? rad_rust_tok_regex_n_states(dfa_->rust) : 0; }
size_t TokRegex::n_classes() const { return dfa_ ? rad_rust_tok_regex_n_classes(dfa_->rust) : 0; }

int TokRegex::compile(std::string_view pattern, std::unique_ptr<TokRegex>* out, std::string* why) {
    RadRustTokRegex* raw = nullptr;
    std::string err;
    const int32_t rc = rad_rust_tok_regex_compile(
        &tok_ucd_ref(), reinterpret_cast<const uint8_t*>(pattern.data()), pattern.size(), &raw,
        why ? assign_str : nullptr, &err);
    if (rc != RAD_OK) {
        if (why) *why = std::move(err);
        return (int)rc;
    }
    std::unique_ptr<TokRegex> re(new TokRegex());
    re->pattern_ = std::string(pattern);
    re->dfa_ = std::make_unique<Dfa>();
    re->dfa_->rust = raw;
    *out = std::move(re);
    return RAD_OK;
}

int64_t TokRegex::match_at(std::string_view text, size_t pos) const {
    return dfa_ ? rad_rust_tok_regex_match_at(
                      dfa_->rust, reinterpret_cast<const uint8_t*>(text.data()), text.size(), pos)
                : -1;
}

void TokRegex::find_iter(std::string_view text, std::vector<TokSpan>& out) const {
    if (!dfa_) return;
    rad_rust_tok_regex_find_iter(
        dfa_->rust, reinterpret_cast<const uint8_t*>(text.data()), text.size(), append_spans, &out);
}

void tok_split(const TokRegex& re, std::string_view text, int behavior, bool invert,
               std::vector<TokSpan>& out, std::vector<TokSpan>& scratch) {
    scratch.clear();
    re.find_iter(text, scratch);
    rad_rust_tok_split_matches(
        text.size(), reinterpret_cast<const RadRustTokSpan*>(scratch.data()), scratch.size(),
        behavior, invert, append_spans, &out);
}

void tok_replace(const TokRegex& re, std::string_view text, std::string_view content,
                 std::string& out) {
    static thread_local std::vector<TokSpan> matches;
    matches.clear();
    re.find_iter(text, matches);
    rad_rust_tok_replace_matches(
        reinterpret_cast<const uint8_t*>(text.data()), text.size(),
        reinterpret_cast<const RadRustTokSpan*>(matches.data()), matches.size(),
        reinterpret_cast<const uint8_t*>(content.data()), content.size(), append_str, &out);
}

bool utf8_is_canonical(std::string_view str) {
    return rad_rust_utf8_is_canonical(reinterpret_cast<const uint8_t*>(str.data()), str.size());
}

void utf8_canonicalize(std::string_view str, std::string& out) {
    rad_rust_utf8_canonicalize(
        reinterpret_cast<const uint8_t*>(str.data()), str.size(), append_str, &out);
}

}  /* namespace rad */
