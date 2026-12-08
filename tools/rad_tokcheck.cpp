/* rad-tokcheck -- checks the tokeniser against its references over real text, and times it. */
#include "text/tokenizer.h"
#include "tokref.h"
#include "iface.h"
#include "tools_rust_ffi.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace rad;

namespace {

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

struct TokCheckArgs {
    std::string hf_dir;
    std::vector<std::string> args;
};

void collect_hf_dir(void* ctx, const uint8_t* ptr, size_t len) {
    static_cast<TokCheckArgs*>(ctx)->hf_dir.assign(reinterpret_cast<const char*>(ptr), len);
}

void collect_arg(void* ctx, const uint8_t* ptr, size_t len) {
    static_cast<TokCheckArgs*>(ctx)->args.emplace_back(reinterpret_cast<const char*>(ptr), len);
}

void collect_str(void* ctx, const uint8_t* ptr, size_t len) {
    static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), len);
}

void collect_prompt(void* ctx, const uint8_t* ptr, size_t len) {
    static_cast<std::vector<std::string>*>(ctx)->emplace_back(
        reinterpret_cast<const char*>(ptr), len);
}

void tok_piece_cb(void* ctx, int32_t id, RadRustToolBytesCb on_bytes, void* out_ctx) {
    const std::string p = static_cast<const Tokenizer*>(ctx)->piece(id, true);
    on_bytes(out_ctx, reinterpret_cast<const uint8_t*>(p.data()), p.size());
}

std::string basename_of(const std::string& p) {
    std::string out;
    rad_rust_tokcheck_basename(reinterpret_cast<const uint8_t*>(p.data()), p.size(),
                               collect_str, &out);
    return out;
}

bool report_diff(const Tokenizer& tok, const char* what, const std::vector<int32_t>& a,
                 const std::vector<int32_t>& b, const std::string& text, int ctx) {
    return rad_rust_tokcheck_report_diff(
        what, a.data(), a.size(), b.data(), b.size(),
        reinterpret_cast<const uint8_t*>(text.data()), text.size(), ctx,
        tok_piece_cb, const_cast<Tokenizer*>(&tok));
}

std::vector<std::string> conversation(const Vocab& v, const std::string& text, int n) {
    const bool chatml = v.find("<|im_start|>") >= 0 && v.find("<|im_end|>") >= 0;
    std::vector<std::string> prompts;
    rad_rust_tokcheck_conversation(chatml, reinterpret_cast<const uint8_t*>(text.data()),
                                   text.size(), n, collect_prompt, &prompts);
    return prompts;
}

}  /* namespace */

int main(int argc, char** argv) {
    TokCheckArgs parsed;
    bool ref = true, parse_special = true;
    int turns = 40, repeat = 3, ctx = 6;
    const int rc = rad_rust_tokcheck_parse_args(
        argc, argv, &ref, &parse_special, &turns, &repeat, &ctx,
        collect_hf_dir, collect_arg, &parsed);
    if (rc == 1) return 0;
    if (rc != 0) return rc;
    const std::string& hf_dir = parsed.hf_dir;
    const std::vector<std::string>& args = parsed.args;

    log_set_level(Log::Warn);
    VocabBuild vb;
    if (parse_tokenizer_json(args[0].c_str(), vb) < 0) return 1;
    auto vocab = std::make_shared<Vocab>();
    const auto l0 = Clock::now();
    if (vocab->load(std::move(vb)) < 0) return 1;
    const double load_s = secs(l0);
    Tokenizer tok;
    if (tok.init(vocab) < 0) return 1;
    tok.set_segment_cache(false);
    std::printf("%s: %d tokens, vocab load %.1f ms\n", args[0].c_str(), vocab->n_tokens(),
                load_s * 1e3);

    int bad = 0;
    size_t total_bytes = 0;
    double total_new = 0, total_ref = 0;
    size_t total_ids = 0, hf_checked = 0;
    for (size_t f = 1; f < args.size(); ++f) {
        std::string text;
        if (!read_file_bytes(args[f], &text)) {
            std::printf("  %s: cannot read\n", args[f].c_str());
            ++bad;
            continue;
        }
        std::printf("  %s: %zu bytes\n", args[f].c_str(), text.size());

        std::vector<int32_t> ids;
        double best = 1e30, first = 0;
        for (int r = 0; r < repeat; ++r) {
            ids.clear();
            const auto t0 = Clock::now();
            if (tok.encode(text, ids, false, parse_special) < 0) {
                std::printf("    encode failed\n");
                ++bad;
                break;
            }
            const double t = secs(t0);
            if (r == 0) first = t;
            best = std::min(best, t);
        }
        std::printf("    tokenizer  %8zu ids  %8.2f ms  %7.1f MB/s  (first encode %.2f ms, "
                    "%.1f MB/s)\n",
                    ids.size(), best * 1e3, text.size() / best / 1e6, first * 1e3,
                    text.size() / first / 1e6);
        total_bytes += text.size();
        total_new += best;
        total_ids += ids.size();

        if (ref) {
            std::vector<int32_t> rids;
            const auto t0 = Clock::now();
            const int st = tokref::encode(*vocab, text, rids, false, parse_special);
            const double rs = secs(t0);
            if (st < 0) {
                std::printf("    reference  failed (%d)\n", st);
            } else {
                std::printf("    reference  %8zu ids  %8.2f ms  %7.1f MB/s\n", rids.size(),
                            rs * 1e3, text.size() / rs / 1e6);
                total_ref += rs;
                if (report_diff(tok, "reference", ids, rids, text, ctx)) ++bad;
                else std::printf("    reference  identical\n");
            }
        }

        if (!hf_dir.empty()) {
            std::string raw;
            const std::string path = hf_dir + "/" + basename_of(args[f]) + ".ids";
            if (!read_file_bytes(path, &raw)) {
                std::printf("    huggingface: no %s\n", path.c_str());
            } else {
                std::vector<int32_t> hids(raw.size() / 4);
                std::memcpy(hids.data(), raw.data(), hids.size() * 4);
                ++hf_checked;
                if (report_diff(tok, "hf", ids, hids, text, ctx)) ++bad;
                else std::printf("    huggingface identical (%zu ids)\n", hids.size());
            }
        }

        if (turns > 0) {
            const std::vector<std::string> prompts = conversation(*vocab, text, turns);
            Tokenizer cached;
            if (cached.init(vocab) < 0) {
                std::printf("    multi-turn: init failed\n");
                ++bad;
                continue;
            }
            cached.clear_cache();
            double cold = 0, warm = 0, cold_last = 0, warm_last = 0, rtot = 0, rlast = 0;
            size_t prompt_bytes = 0;
            bool same = true;
            for (size_t k = 0; k < prompts.size(); ++k) {
                std::vector<int32_t> a, b, r;
                auto t0 = Clock::now();
                const int sa = tok.encode(prompts[k], a, false, true);
                const double c = secs(t0);
                t0 = Clock::now();
                const int sb = cached.encode(prompts[k], b, false, true);
                const double w = secs(t0);
                if (sa < 0 || sb < 0) {
                    std::printf("    turn %zu: encode failed\n", k);
                    same = false;
                    continue;
                }
                cold += c;
                warm += w;
                cold_last = c;
                warm_last = w;
                prompt_bytes += prompts[k].size();
                if (a != b) {
                    same = false;
                    report_diff(tok, "cached", a, b, prompts[k], ctx);
                }
                if (ref) {
                    t0 = Clock::now();
                    tokref::encode(*vocab, prompts[k], r, false, true);
                    rlast = secs(t0);
                    rtot += rlast;
                }
            }
            const Tokenizer::CacheStats cs = cached.cache_stats();
            std::printf("    %zu turns, %.1f MB re-sent (last prompt %zu bytes): %s\n",
                        prompts.size(), prompt_bytes / 1e6,
                        prompts.empty() ? 0 : prompts.back().size(),
                        same ? "cached ids identical to uncached on every turn"
                             : "cached ids differ");
            std::printf("      uncached   %9.1f ms total, last turn %8.2f ms\n", cold * 1e3,
                        cold_last * 1e3);
            std::printf("      cached     %9.1f ms total, last turn %8.2f ms  "
                        "(%llu hits, %zu entries, %.1f MB)\n", warm * 1e3, warm_last * 1e3,
                        (unsigned long long)cs.hits, cs.entries, cs.bytes / 1e6);
            if (ref)
                std::printf("      reference  %9.1f ms total, last turn %8.2f ms\n", rtot * 1e3,
                            rlast * 1e3);
            if (!same) ++bad;
        }
    }
    std::printf("total: %.1f MB, %zu ids; tokenizer %.1f MB/s", total_bytes / 1e6, total_ids,
                total_bytes / total_new / 1e6);
    if (ref && total_ref > 0) std::printf(", reference %.1f MB/s", total_bytes / total_ref / 1e6);
    if (!hf_dir.empty()) std::printf("; %zu file(s) checked against huggingface", hf_checked);
    std::printf("; %d difference(s)\n", bad);
    return bad ? 1 : 0;
}
