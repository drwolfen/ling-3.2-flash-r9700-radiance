/* rad_gbnf_check.cpp -- the GBNF mask engine's acceptance run, on a real vocabulary. */
#include "gbnf_oracle.h"
#include "iface.h"
#include "tools_rust_ffi.h"

#include "rad_internal.h"
#include "sample/gbnf.h"
#include "sample/grammar.h"
#include "sample/vocab_view.h"
#include "text/chat.h"
#include "text/token_view.h"
#include "text/tokenizer.h"

#include "util/json.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace rad;
using ojson = Json;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void collect_str(void* ctx, const uint8_t* ptr, size_t len) {
    static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), len);
}

void collect_vec_str(void* ctx, const uint8_t* ptr, size_t len) {
    static_cast<std::vector<std::string>*>(ctx)->emplace_back(
        reinterpret_cast<const char*>(ptr), len);
}

void token_piece_cb(void* ctx, int32_t t, RadRustToolBytesCb on_bytes, void* out_ctx) {
    const std::string& p = static_cast<const TokenView*>(ctx)->token_piece(t);
    on_bytes(out_ctx, reinterpret_cast<const uint8_t*>(p.data()), p.size());
}

struct Dist {
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    void merge(const Dist& o) { v.insert(v.end(), o.v.begin(), o.v.end()); }
    double max() const {
        double m = 0.0;
        rad_rust_gbnf_dist_stats(v.data(), v.size(), nullptr, nullptr, nullptr, &m, nullptr,
                                 nullptr);
        return m;
    }
    double mean() const {
        double m = 0.0;
        rad_rust_gbnf_dist_stats(v.data(), v.size(), &m, nullptr, nullptr, nullptr, nullptr,
                                 nullptr);
        return m;
    }
    std::string line() {
        std::string s;
        rad_rust_gbnf_dist_stats(v.data(), v.size(), nullptr, nullptr, nullptr, nullptr,
                                 collect_str, &s);
        return s;
    }
};

enum class OracleMode { Off, Cold, All };

struct Run {
    const TokenView* view = nullptr;
    OracleMode       oracle = OracleMode::Cold;
    int64_t          n_words = 0;
    Dist             cold, cold_split, warm;
    int64_t          compared = 0, mismatches = 0;
    std::vector<int32_t> structural;

    int mask(const GbnfGrammar& g, uint32_t* m, const char* where, double* engine_ms = nullptr) {
        const uint64_t w0 = g.masks_walked();
        const bool     split = g.partial().n_remain > 0;
        const auto     t0 = Clock::now();
        const int      st = g.fill_mask(m, n_words);
        const double   ms = ms_since(t0);
        if (engine_ms) *engine_ms = ms;
        const bool     computed = g.masks_walked() != w0;
        if (oracle == OracleMode::Off) (computed ? (split ? cold_split : cold) : warm).add(ms);
        if (oracle == OracleMode::All || (oracle == OracleMode::Cold && computed)) {
            std::vector<uint32_t> ref((size_t)n_words);
            const int rs = gbnf_oracle_mask(g, ref.data(), n_words);
            if (rs != RAD_E_FULL && rs != RAD_E_NOMEM) {
                ++compared;
                const bool same = rs == st &&
                    (st < 0 || std::memcmp(ref.data(), m, (size_t)n_words * 4) == 0);
                if (!same) {
                    ++mismatches;
                    if (mismatches <= 8) {
                        rad_rust_gbnf_report_mismatch(
                            view->n_tokens(), m, (size_t)n_words, st, ref.data(), rs,
                            g.stacks().size(), g.partial().value, g.partial().n_remain, where,
                            token_piece_cb, const_cast<TokenView*>(view));
                    }
                }
            }
        }
        return st;
    }
};

struct SchemaCase { std::string name, schema; std::vector<std::string> docs; };

void collect_case(void* ctx, const uint8_t* name, size_t name_len, const uint8_t* text,
                  size_t text_len, const uint8_t* const* docs, const size_t* doc_lens,
                  size_t n_docs) {
    auto* out = static_cast<std::vector<SchemaCase>*>(ctx);
    SchemaCase sc;
    sc.name.assign(reinterpret_cast<const char*>(name), name_len);
    sc.schema.assign(reinterpret_cast<const char*>(text), text_len);
    for (size_t i = 0; i < n_docs; ++i)
        sc.docs.emplace_back(reinterpret_cast<const char*>(docs[i]), doc_lens[i]);
    out->push_back(std::move(sc));
}

std::vector<int32_t> admitted(const uint32_t* m, int32_t n_tok, bool with_eog, const VocabView& v) {
    std::vector<int32_t> ids;
    for (int32_t t = 0; t < n_tok; ++t)
        if ((m[t >> 5] >> (t & 31)) & 1u)
            if (with_eog || !v.is_eog(t)) ids.push_back(t);
    return ids;
}

bool has(const uint32_t* m, int32_t t) { return (m[t >> 5] >> (t & 31)) & 1u; }

std::string fresh(const std::string& text) {
    std::string out;
    rad_rust_gbnf_fresh(reinterpret_cast<const uint8_t*>(text.data()), text.size(),
                        collect_str, &out);
    return out;
}

struct Replay {
    std::vector<double> step_ms;
    uint64_t            walks = 0;
    int                 refused = 0;
};

Replay replay(Run& run, GbnfGrammar& g, const std::vector<int32_t>& toks, const char* where) {
    Replay r;
    std::vector<uint32_t> m((size_t)run.n_words);
    const uint64_t w0 = g.masks_walked();
    size_t i = 0;
    while (i < toks.size()) {
        const int n_pos = (int)std::min<size_t>(4, toks.size() - i);
        double ms = 0.0;
        auto timed = [&ms](auto&& f) {
            const auto t0 = Clock::now();
            auto x = f();
            ms += ms_since(t0);
            return x;
        };
        const bool walk = n_pos > 1;
        if (walk) timed([&] { g.push_state(); return 0; });
        bool dead = false;
        for (int k = 0; k < n_pos && !dead; ++k) {
            if (walk && k > 0 && timed([&] { return g.accept_token(toks[i + k - 1]); }) < 0) {
                dead = true;
                break;
            }
            double mask_ms = 0.0;
            const int st = run.mask(g, m.data(), where, &mask_ms);
            ms += mask_ms;
            if (st < 0) { dead = true; break; }
            if (!has(m.data(), toks[i + k])) ++r.refused;
        }
        if (walk) timed([&] { return g.rollback(); });
        const int n_acc = (int)std::min<size_t>(3, toks.size() - i);
        for (int k = 0; k < n_acc; ++k)
            if (timed([&] { return g.accept_token(toks[i + k]); }) < 0) {
                ++r.refused;
                r.walks = g.masks_walked() - w0;
                return r;
            }
        r.step_ms.push_back(ms);
        i += (size_t)n_acc;
    }
    r.walks = g.masks_walked() - w0;
    return r;
}

int64_t walks(Run& run, const std::string& text, int n_walks, int n_steps, uint64_t seed,
              const char* where) {
    const TokenView& v = *run.view;
    const int32_t n_tok = v.n_tokens();
    int64_t masks = 0;
    for (int w = 0; w < n_walks; ++w) {
        std::unique_ptr<GbnfGrammar> g;
        std::string err;
        if (GbnfGrammar::create(text, "root", &v, false, {}, {}, &g, &err) < 0) return masks;
        uint64_t rng = (seed + 1) * 0x9e3779b97f4a7c15ull + (uint64_t)w * 0x632be59bd9b4e019ull;
        std::vector<std::vector<uint32_t>> m(4, std::vector<uint32_t>((size_t)run.n_words));
        auto pick = [&](const uint32_t* mask, bool admissible) -> int32_t {
            if (!admissible) return (int32_t)(rad_rust_gbnf_xorshift(&rng) % (uint64_t)n_tok);
            if (rad_rust_gbnf_xorshift(&rng) % 100 < 35) {
                std::vector<int32_t> s;
                for (int32_t t : run.structural) if (has(mask, t)) s.push_back(t);
                if (!s.empty()) return s[rad_rust_gbnf_xorshift(&rng) % s.size()];
            }
            const auto ids = admitted(mask, n_tok, false, v);
            if (ids.empty()) return -1;
            return ids[rad_rust_gbnf_xorshift(&rng) % ids.size()];
        };
        for (int step = 0; step < n_steps; ++step) {
            const int n_pos = 1 + (int)(rad_rust_gbnf_xorshift(&rng) % 4);
            std::vector<int32_t> d;
            g->push_state();
            int live = 0;
            for (int k = 0; k < n_pos; ++k) {
                if (k > 0 && g->accept_token(d[(size_t)k - 1]) < 0) break;
                if (run.mask(*g, m[(size_t)k].data(), where) < 0) break;
                ++masks;
                ++live;
                if (k + 1 < n_pos)
                    d.push_back(pick(m[(size_t)k].data(),
                                     rad_rust_gbnf_xorshift(&rng) % 100 < 85));
                if (!d.empty() && d.back() < 0) break;
            }
            g->rollback();
            if (live == 0) break;
            size_t j = 0;
            while ((int)j + 1 < live && j < d.size() && d[j] >= 0 && has(m[j].data(), d[j])) ++j;
            bool ok = true;
            for (size_t k = 0; k < j && ok; ++k) ok = g->accept_token(d[k]) >= 0;
            if (!ok) break;
            const int32_t bonus = pick(m[j].data(), true);
            if (bonus < 0) break;
            if (g->accept_token(bonus) < 0) break;
        }
    }
    return masks;
}

struct Totals {
    int64_t compared = 0, mismatches = 0;
    Dist    cold, cold_split, warm, first_steps;
};

void run_grammar(Run& base, Totals& tot, const std::string& label, const std::string& text,
                 const std::vector<std::string>& docs, int passes, int n_walks, int n_steps,
                 uint64_t seed) {
    const TokenView& v = *base.view;
    std::printf("\n== %s: %zu bytes of GBNF\n", label.c_str(), text.size());

    const std::string fresh_text = fresh(text);
    const double rss0 = rad_rust_gbnf_rss_mib();
    const auto t0 = Clock::now();
    std::shared_ptr<const GbnfProgram> prog;
    std::string err;
    const int cs = gbnf_compile(fresh_text, "root", &v, &prog, &err);
    const double compile_ms = ms_since(t0);
    if (cs < 0) {
        std::printf("  REFUSED in %.1f ms: %s\n", compile_ms, err.c_str());
        return;
    }
    const GbnfProgramInfo info = gbnf_program_info(*prog);
    std::printf("  compile %.1f ms (mask plan %.1f ms, %.0fM units): %zu rules, %zu mask keys "
                "(%zu dense, %zu deep at most), %zu remainder nodes (largest %zu); plan %.2f MiB, "
                "resident set +%.1f MiB\n",
                compile_ms, info.plan_ms, (double)info.plan_work / 1e6, info.rules, info.keys,
                info.dense_masks, info.max_key_depth, info.rem_nodes, info.max_rem_nodes,
                (double)info.bytes / (1024.0 * 1024.0), rad_rust_gbnf_rss_mib() - rss0);

    std::vector<std::vector<int32_t>> texts;
    for (const std::string& d : docs) {
        std::vector<int32_t> toks;
        v.tok().encode(d, toks, false, true);
        std::unique_ptr<GbnfGrammar> probe;
        if (GbnfGrammar::create(fresh_text, "root", &v, false, {}, {}, &probe, &err) < 0) break;
        bool is_admitted = true;
        for (int32_t t : toks) {
            if (probe->accept_token(t) < 0) { is_admitted = false; break; }
        }
        if (!is_admitted) {
            std::printf("  (a replay text is not admitted by this grammar; walks only)\n");
            continue;
        }
        texts.push_back(std::move(toks));
    }

    Run run;
    run.view = base.view;
    run.oracle = OracleMode::Off;
    run.n_words = base.n_words;
    run.structural = base.structural;
    for (int pass = 0; pass < passes && !texts.empty(); ++pass) {
        Dist steps;
        std::string per;
        uint64_t walks_n = 0;
        int refused = 0;
        for (size_t c = 0; c < texts.size(); ++c) {
            std::unique_ptr<GbnfGrammar> g;
            if (GbnfGrammar::create(fresh_text, "root", &v, false, {}, {}, &g, &err) < 0) break;
            const std::string where = label + " replay " + std::to_string(c);
            Replay r = replay(run, *g, texts[c], where.c_str());
            Dist d;
            for (double x : r.step_ms) { d.add(x); steps.add(x); }
            if (pass == 0) for (double x : r.step_ms) tot.first_steps.add(x);
            char b[200];
            std::snprintf(b, sizeof b, "\n    text %zu: %zu tokens, %zu steps, %.3f ms/step mean, "
                          "max %.3f, %llu masks computed", c, texts[c].size(), r.step_ms.size(),
                          d.mean(), d.max(), (unsigned long long)r.walks);
            per += b;
            walks_n += r.walks;
            refused += r.refused;
        }
        std::printf("  replay pass %d (%s): %.3f ms/step mean, %s, %llu masks computed%s%s\n",
                    pass, pass == 0 ? "cold program" : "warm", steps.mean(), steps.line().c_str(),
                    (unsigned long long)walks_n, refused ? ", TEXT TOKENS REFUSED" : "",
                    per.c_str());
    }
    const std::string walk_label = label + " walk";
    const int64_t n_masks = walks(run, fresh_text, n_walks, n_steps, seed, walk_label.c_str());
    std::printf("  walks: %d x %d steps, %lld masks\n", n_walks, n_steps, (long long)n_masks);
    std::printf("  masks computed:     %s\n", run.cold.line().c_str());
    if (!run.cold_split.v.empty())
        std::printf("  ... at a split character: %s\n", run.cold_split.line().c_str());
    std::printf("  masks from cache:   %s\n", run.warm.line().c_str());
    tot.cold.merge(run.cold);
    tot.cold_split.merge(run.cold_split);
    tot.warm.merge(run.warm);

    if (base.oracle == OracleMode::Off) return;
    const std::string oracle_text = fresh(text);
    Run orc;
    orc.view = base.view;
    orc.oracle = base.oracle;
    orc.n_words = base.n_words;
    orc.structural = base.structural;
    for (size_t c = 0; c < texts.size(); ++c) {
        std::unique_ptr<GbnfGrammar> g;
        if (GbnfGrammar::create(oracle_text, "root", &v, false, {}, {}, &g, &err) < 0) break;
        replay(orc, *g, texts[c], (label + " replay " + std::to_string(c)).c_str());
    }
    walks(orc, oracle_text, n_walks, n_steps, seed, (label + " walk").c_str());
    std::printf("  oracle: %lld states compared, %lld mismatches\n", (long long)orc.compared,
                (long long)orc.mismatches);
    tot.compared += orc.compared;
    tot.mismatches += orc.mismatches;
}

}  /* namespace */

int main(int argc, char** argv) {
    std::string tok_path, tpl_path, cfg_path;
    std::vector<std::string> schema_files, gbnf_files;
    int n_walks = 6, n_steps = 60, passes = 2;
    uint64_t seed = 1;
    OracleMode oracle = OracleMode::Cold;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { rad_rust_gbnf_usage(); std::exit(2); }
            return argv[++i];
        };
        auto num = [&](const char* flag, int64_t lo, int64_t hi) {
            return rad_flag_int("rad-gbnf-check", flag, next().c_str(), lo, hi);
        };
        if (a == "--tokenizer") tok_path = next();
        else if (a == "--template") tpl_path = next();
        else if (a == "--tokenizer-config") cfg_path = next();
        else if (a == "--schema") schema_files.push_back(next());
        else if (a == "--gbnf") gbnf_files.push_back(next());
        else if (a == "--walks") n_walks = (int)num(a.c_str(), 0, INT32_MAX);
        else if (a == "--walk-steps") n_steps = (int)num(a.c_str(), 0, INT32_MAX);
        else if (a == "--passes") passes = (int)num(a.c_str(), 0, INT32_MAX);
        else if (a == "--seed") seed = (uint64_t)num(a.c_str(), 0, INT64_MAX);
        else if (a == "--oracle") {
            const std::string m = next();
            if (m == "all") oracle = OracleMode::All;
            else if (m == "off") oracle = OracleMode::Off;
            else if (m == "cold") oracle = OracleMode::Cold;
            else {
                std::fprintf(stderr, "rad-gbnf-check: --oracle takes cold, all or off, not '%s'\n",
                             m.c_str());
                return 2;
            }
        } else { rad_rust_gbnf_usage(); return 2; }
    }
    if (tok_path.empty() || tpl_path.empty()) { rad_rust_gbnf_usage(); return 2; }
    if (cfg_path.empty()) {
        const size_t slash = tok_path.find_last_of('/');
        cfg_path = (slash == std::string::npos ? std::string() : tok_path.substr(0, slash + 1)) +
                   "tokenizer_config.json";
    }

    rad::log_set_level(rad::Log::Warn);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);

    VocabBuild vb;
    if (parse_tokenizer_json(tok_path.c_str(), vb) < 0) {
        std::fprintf(stderr, "rad-gbnf-check: cannot read %s\n", tok_path.c_str());
        return 2;
    }
    auto vocab = std::make_shared<Vocab>();
    if (vocab->load(std::move(vb)) < 0) return 2;
    TokenView view;
    if (view.init(vocab) < 0) return 2;
    const double rss_vocab = rad_rust_gbnf_rss_mib();

    GbnfVocabInfo vi;
    if (gbnf_prepare_vocab(&view, &vi) < 0) return 2;
    std::printf("vocabulary: %d tokens, %zu end-of-generation; index built in %.0f ms, %.1f MiB "
                "(resident set +%.1f MiB)\n", view.n_tokens(), vocab->eog().size(), vi.build_ms,
                (double)vi.bytes / (1024.0 * 1024.0), rad_rust_gbnf_rss_mib() - rss_vocab);

    Run base;
    base.view = &view;
    base.oracle = oracle;
    base.n_words = bitmask_words(view.n_tokens());
    for (int32_t t = 0; t < view.n_tokens(); ++t) {
        const std::string& p = view.token_piece(t);
        if (!p.empty() && p.find_first_of("\"<>{}[],:\n") != std::string::npos)
            base.structural.push_back(t);
    }

    std::string tpl;
    if (!read_file_bytes(tpl_path, &tpl)) {
        std::fprintf(stderr, "rad-gbnf-check: cannot read %s\n", tpl_path.c_str());
        return 2;
    }
    std::string bos, eos;
    {
        std::string cfg;
        if (read_file_bytes(cfg_path, &cfg)) {
            try {
                const ojson c = ojson::parse(cfg);
                auto tokstr = [&](const char* k) -> std::string {
                    if (!c.contains(k) || c[k].is_null()) return "";
                    return c[k].is_string() ? c[k].get<std::string>() : c[k].value("content", "");
                };
                bos = tokstr("bos_token");
                eos = tokstr("eos_token");
            } catch (const std::exception&) {}
        }
    }
    ChatTemplate ct;
    if (ct.load(tpl, bos, eos) < 0) {
        std::fprintf(stderr, "rad-gbnf-check: the template does not load\n");
        return 2;
    }

    std::string tools_json;
    rad_rust_gbnf_tools_json(collect_str, &tools_json);
    Totals tot;
    const ojson messages = ojson::array({
        ojson{ { "role", "system" }, { "content", "You are a coding agent." } },
        ojson{ { "role", "user" }, { "content", "Add sharding to the cache." } } });
    std::vector<std::string> tc_texts;
    rad_rust_gbnf_tool_call_texts(collect_vec_str, &tc_texts);
    for (int par = 0; par < 2; ++par) {
        std::string grammar;
        for (const char* choice : { "auto", "required" }) {
            ChatOptions opt;
            opt.parallel_tool_calls = par != 0;
            opt.tool_choice = choice;
            ChatPrompt cp;
            if (ct.apply(messages, ojson::parse(tools_json), opt, &cp) < 0) continue;
            if (cp.grammar.empty()) continue;
            grammar = cp.grammar;
            break;
        }
        const std::string label =
            std::string("tool calls, parallel_tool_calls=") + (par ? "true" : "false");
        if (grammar.empty()) {
            std::printf("\n== %s: the template produces no tool-call grammar\n", label.c_str());
            continue;
        }
        run_grammar(base, tot, label, grammar, tc_texts, passes, n_walks, n_steps, seed);
    }

    auto run_schema = [&](const std::string& label, const std::string& schema,
                          const std::vector<std::string>& docs) {
        std::string gbnf, err;
        if (grammar_from_json_schema(schema, "root", &gbnf, &err) < 0) {
            std::printf("\n== %s: the schema does not convert: %s\n", label.c_str(), err.c_str());
            return;
        }
        run_grammar(base, tot, label, gbnf, docs, passes, n_walks, n_steps, seed);
    };
    std::vector<SchemaCase> schemas;
    rad_rust_gbnf_schema_cases(collect_case, &schemas);
    for (const SchemaCase& sc : schemas)
        run_schema("json schema " + sc.name, sc.schema, sc.docs);
    for (const std::string& f : schema_files) {
        std::string s;
        if (read_file_bytes(f, &s)) run_schema("json schema " + f, s, {});
    }

    std::vector<SchemaCase> builtins;
    rad_rust_gbnf_builtin_cases(collect_case, &builtins);
    for (const SchemaCase& gc : builtins)
        run_grammar(base, tot, "gbnf " + gc.name, gc.schema, gc.docs, passes, n_walks, n_steps,
                    seed);
    for (const std::string& f : gbnf_files) {
        std::string s;
        if (read_file_bytes(f, &s))
            run_grammar(base, tot, "gbnf " + f, s, {}, passes, n_walks, n_steps, seed);
    }

    std::printf("\n== all grammars\n");
    std::printf("  masks computed:     %s\n", tot.cold.line().c_str());
    if (!tot.cold_split.v.empty())
        std::printf("  ... at a split character: %s\n", tot.cold_split.line().c_str());
    std::printf("  masks from cache:   %s\n", tot.warm.line().c_str());
    std::printf("  replay steps, cold program: %.3f ms mean, %s\n", tot.first_steps.mean(),
                tot.first_steps.line().c_str());
    if (oracle != OracleMode::Off)
        std::printf("  oracle: %lld states compared, %lld mismatches\n", (long long)tot.compared,
                    (long long)tot.mismatches);
    std::printf("  resident set %.1f MiB\n", rad_rust_gbnf_rss_mib());
    return tot.mismatches ? 1 : 0;
}
