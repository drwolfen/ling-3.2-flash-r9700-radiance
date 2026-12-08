/* rad-chatparse -- the reply parser's acceptance run, against a checkpoint's real tokenizer and
 * chat template. */
#include "chatdiff.h"
#include "iface.h"
#include "tools_rust_ffi.h"
#include "sample/grammar.h"
#include "sample/vocab_view.h"
#include "server/adapters.h"
#include "server/json_partial.h"
#include "server/oai.h"
#include "text/chatfmt.h"
#include "text/token_view.h"
#include "text/tokenizer.h"

#include "util/json.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::chatdiff;
using clk = std::chrono::steady_clock;

namespace {

double since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

void collect_str(void* ctx, const uint8_t* ptr, size_t len) {
    static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), len);
}

struct ParsedArgs {
    std::vector<std::pair<std::string, std::string>> want;
    std::vector<size_t> old_sizes, new_sizes;
};

void on_model_cb(void* ctx, const uint8_t* name, size_t name_len, const uint8_t* dir,
                 size_t dir_len) {
    static_cast<ParsedArgs*>(ctx)->want.emplace_back(
        std::string(reinterpret_cast<const char*>(name), name_len),
        std::string(reinterpret_cast<const char*>(dir), dir_len));
}

void on_old_sizes_cb(void* ctx, const size_t* p, size_t n) {
    static_cast<ParsedArgs*>(ctx)->old_sizes.assign(p, p + n);
}

void on_new_sizes_cb(void* ctx, const size_t* p, size_t n) {
    static_cast<ParsedArgs*>(ctx)->new_sizes.assign(p, p + n);
}

bool is_canon_json_cb(void*, const uint8_t* ptr, size_t len) {
    const std::string payload(reinterpret_cast<const char*>(ptr), len);
    const ojson j = ojson::parse(payload, nullptr, false);
    return !j.is_discarded() && j.dump() == payload;
}

struct Tok {
    std::shared_ptr<Vocab> vocab;
    Tokenizer tok;

    int load(const std::string& dir, std::string* why) {
        VocabBuild vb;
        if (parse_tokenizer_json((dir + "/tokenizer.json").c_str(), vb) < 0) {
            *why = "tokenizer.json did not load";
            return RAD_E_FORMAT;
        }
        vocab = std::make_shared<Vocab>();
        if (vocab->load(std::move(vb)) < 0) {
            *why = "the vocabulary did not load";
            return RAD_E_FORMAT;
        }
        return tok.init(vocab);
    }

    std::vector<std::string> pieces(const std::string& text,
                                    const std::vector<std::string>& preserved) const {
        std::vector<int32_t> ids;
        tok.encode(text, ids, /*add_special=*/false, /*parse_special=*/true);
        Detokenizer d(vocab, {}, /*render_special=*/false, preserved);
        std::vector<std::string> out;
        for (int32_t id : ids) {
            std::string p = d.push(id);
            if (!p.empty()) out.push_back(std::move(p));
        }
        std::string tail = d.flush();
        if (!tail.empty()) out.push_back(std::move(tail));
        return out;
    }
};

struct Tally {
    int replies = 0, same = 0, recovered = 0, bare_lift = 0, violations = 0;
    int decoder_changed = 0;
    int old_stream_disagrees = 0;
    int shown = 0, markers_lost = 0;
    size_t tokens = 0, bytes = 0;
    double t_new = 0, t_old = 0;
};

bool old_stream_agrees(const Bench& b, const std::vector<std::string>& pieces, double* secs) {
    legacy::LegacyDeltaStream s(b.old_parser(), b.request().tools, b.model().terminators);
    std::string acc;
    const auto t0 = clk::now();
    for (size_t i = 0; i < pieces.size(); ++i) {
        acc += pieces[i];
        s.push(acc, false);
    }
    s.push(acc, true);
    *secs += since(t0);
    const legacy::Answer a = b.old_parse(acc);
    if (s.content() != a.content || s.reasoning() != a.reasoning ||
        s.names().size() != a.calls.size())
        return false;
    for (size_t i = 0; i < a.calls.size(); ++i)
        if (s.names()[i] != a.calls[i].name || s.arguments()[i] != a.calls[i].arguments)
            return false;
    return true;
}

void check_reply(const Bench& b, const Tok& t, const std::string& written, const char* what,
                 Tally* ty) {
    const std::vector<std::string> pieces = t.pieces(written, b.prompt().preserved_tokens);
    std::string text;
    std::vector<size_t> cuts;
    for (const std::string& p : pieces) {
        text += p;
        cuts.push_back(text.size());
    }
    ++ty->replies;
    ty->tokens += pieces.size();
    ty->bytes += text.size();
    if (text != written) {
        ++ty->decoder_changed;
        std::vector<const uint8_t*> tp, pp;
        std::vector<size_t> tl, pl;
        for (const std::string& s : b.model().terminators) {
            tp.push_back(reinterpret_cast<const uint8_t*>(s.data()));
            tl.push_back(s.size());
        }
        for (const std::string& s : b.prompt().preserved_tokens) {
            pp.push_back(reinterpret_cast<const uint8_t*>(s.data()));
            pl.push_back(s.size());
        }
        std::string lost;
        if (rad_rust_chatparse_check_lost_marker(
                reinterpret_cast<const uint8_t*>(written.data()), written.size(),
                reinterpret_cast<const uint8_t*>(text.data()), text.size(),
                tp.data(), tl.data(), tp.size(), pp.data(), pl.data(), pp.size(),
                collect_str, &lost)) {
            ++ty->markers_lost;
            if (ty->shown++ < 5)
                std::fprintf(stderr, "  the decoder lost the marker %s:\n    written: %s\n",
                             Json(lost).dump().c_str(),
                             Json(written).dump(-1, ' ', false,
                                                          Json::error_handler_t::replace).c_str());
        }
    }

    const Verdict v = compare(b, text);
    const std::string j = judge(v);
    if (!j.empty()) {
        ++ty->violations;
        std::fprintf(stderr, "  VIOLATION %s [%s, %s]: %s\n  reply: %s\n%s\n", what,
                     b.model().name.c_str(), describe(b.request()).c_str(), j.c_str(),
                     Json(text).dump(-1, ' ', false,
                                               Json::error_handler_t::replace).c_str(),
                     v.detail.c_str());
    }
    if (v.same) ++ty->same;
    else if (v.bare_lift) ++ty->bare_lift;
    else ++ty->recovered;

    const ReplyMessage expect = reply_parse(b.parser(), text);
    const auto t0 = clk::now();
    const std::string s = check_stream(b.parser(), text, cuts, expect);
    ty->t_new += since(t0);
    if (!s.empty()) {
        ++ty->violations;
        std::fprintf(stderr, "  STREAM %s [%s, %s]: %s\n", what, b.model().name.c_str(),
                     describe(b.request()).c_str(), s.c_str());
    }
    if (!old_stream_agrees(b, pieces, &ty->t_old)) ++ty->old_stream_disagrees;
}

struct Timing { double sse = 0, parser = 0; };

Timing time_new(const Bench& b, const std::vector<std::string>& pieces, int reps) {
    Timing best{ 1e30, 1e30 };
    server::ReplyParserBridge bridge(b.parser_ptr());
    for (int r = 0; r < reps; ++r) {
        server::OaiRequest req;
        req.id = "chatcmpl-acceptance";
        req.model = b.model().name;
        req.parse_tools = true;
        auto t0 = clk::now();
        {
            server::ChatDeltaStream st(req, 0, &bridge);
            size_t n = st.first_chunk().size();
            for (const std::string& p : pieces) n += st.push(p, false).size();
            n += st.final_chunk(server::Finish::Stop, server::TimingsOut(), server::UsageOut())
                     .size();
            if (n == 0) std::fprintf(stderr, "no output\n");
        }
        best.sse = std::min(best.sse, since(t0));
        t0 = clk::now();
        std::unique_ptr<ReplyStream> s = b.parser().open();
        std::vector<ReplyEvent> ev;
        for (const std::string& p : pieces) {
            s->feed(p, &ev);
            ev.clear();
        }
        s->finish(&ev);
        best.parser = std::min(best.parser, since(t0));
    }
    return best;
}

Timing time_old(const Bench& b, const std::vector<std::string>& pieces) {
    Timing t;
    auto t0 = clk::now();
    {
        legacy::LegacyDeltaStream s(b.old_parser(), true, b.model().terminators);
        std::string acc;
        for (const std::string& p : pieces) {
            acc += p;
            s.push(acc, false);
        }
        s.push(acc, true);
    }
    t.sse = since(t0);
    t0 = clk::now();
    std::string acc;
    for (const std::string& p : pieces) {
        acc += p;
        (void)b.old_parse(acc, true);
    }
    (void)b.old_parse(acc, false);
    t.parser = since(t0);
    return t;
}

double median(const std::vector<double>& v) {
    return rad_rust_chatparse_median(v.data(), v.size());
}

std::string per(const std::vector<double>& secs, size_t units) {
    std::string out;
    rad_rust_chatparse_per(secs.data(), secs.size(), units, collect_str, &out);
    return out;
}

size_t sse_not_canonical(const std::string& out, size_t* events) {
    return rad_rust_chatparse_sse_not_canonical(
        reinterpret_cast<const uint8_t*>(out.data()), out.size(), events, is_canon_json_cb,
        nullptr);
}

int breakdown(const Bench& b, const Tok& tk, const TokenView& view, int reps) {
    const Model& m = b.model();
    std::string text = long_reply(m, 262144);
    const std::string vfirst = "    x = compute(a, b)";
    const size_t v0 = text.find(vfirst);
    const size_t v1 = text.rfind(" \n") + 2;
    std::string typed;
    for (int i = 0; i < 40; ++i)
        typed += C(m, "bash", { { "command", "grep -rn TODO src | head -" + std::to_string(i) },
                                { "timeout", std::to_string(1000 * i) } }) + "\n" +
                 C(m, "configure", { { "verbose", i % 2 ? "true" : "false" },
                                     { "level", std::to_string(i) } }) + "\n";
    const size_t t0 = text.size();
    text += "\n" + typed;

    std::vector<int32_t> ids;
    tk.tok.encode(text, ids, false, true);
    std::vector<std::string> pieces;
    std::vector<size_t> start;
    {
        Detokenizer d(tk.vocab, {}, false, b.prompt().preserved_tokens);
        size_t at = 0;
        for (int32_t id : ids) {
            start.push_back(at);
            std::string p = d.push(id);
            at += p.size();
            pieces.push_back(std::move(p));
        }
        pieces.push_back(d.flush());
    }
    const size_t n = ids.size();
    std::printf("   per-token breakdown: %zu bytes, %zu tokens, %d runs, ns/token median "
                "(min..max)\n", text.size(), n, reps);

    std::vector<double> t_detok, t_text, t_parse, t_reader, t_stream;
    size_t events = 0, bad = 0;
    for (int r = 0; r < reps; ++r) {
        auto c0 = clk::now();
        {
            Detokenizer d(tk.vocab, {}, false, b.prompt().preserved_tokens);
            size_t bytes = 0;
            for (int32_t id : ids) bytes += d.push(id).size();
            bytes += d.flush().size();
            if (bytes != text.size()) std::fprintf(stderr, "  the decoder changed the reply\n");
        }
        t_detok.push_back(since(c0));

        c0 = clk::now();
        {
            std::string acc;
            size_t emitted = 0, sent = 0;
            for (const std::string& p : pieces) {
                acc += p;
                const size_t safe = server::json_stable_prefix(acc);
                if (safe <= emitted) continue;
                sent += std::string_view(acc).substr(emitted, safe - emitted).size();
                emitted = safe;
            }
            if (sent > acc.size()) std::fprintf(stderr, "  impossible\n");
        }
        t_text.push_back(since(c0));

        c0 = clk::now();
        {
            std::unique_ptr<ReplyStream> s = b.parser().open();
            std::vector<ReplyEvent> ev;
            for (const std::string& p : pieces) {
                s->feed(p, &ev);
                ev.clear();
            }
            s->finish(&ev);
        }
        t_parse.push_back(since(c0));

        server::ReplyParserBridge bridge(b.parser_ptr());
        c0 = clk::now();
        {
            std::unique_ptr<server::IReplyReader> rd = bridge.open();
            std::vector<server::ReplyDelta> ev;
            for (const std::string& p : pieces) {
                rd->feed(p, &ev);
                ev.clear();
            }
            rd->finish(&ev);
        }
        t_reader.push_back(since(c0));

        server::OaiRequest req;
        req.id = "chatcmpl-breakdown";
        req.model = m.name;
        req.created = 1759700000;
        req.parse_tools = true;
        std::string all;
        c0 = clk::now();
        {
            server::ChatDeltaStream st(req, 0, &bridge);
            std::string o = st.first_chunk();
            for (const std::string& p : pieces) {
                std::string c = st.push(p, false);
                if (r == 0) all += c;
            }
            o += st.final_chunk(server::Finish::Stop, server::TimingsOut(), server::UsageOut());
            if (r == 0) all += o;
        }
        t_stream.push_back(since(c0));
        if (r == 0) bad += sse_not_canonical(all, &events);
    }
    std::printf("     detokenize                %s\n", per(t_detok, n).c_str());
    std::printf("     server text + stable cut  %s\n", per(t_text, n).c_str());
    std::printf("     parser feed               %s\n", per(t_parse, n).c_str());
    std::printf("     reader bridge (w/ parser) %s\n", per(t_reader, n).c_str());
    std::printf("     ChatDeltaStream::push     %s   (chunk JSON + SSE: %.1f ns)\n",
                per(t_stream, n).c_str(), (median(t_stream) - median(t_reader)) / (double)n * 1e9);
    std::printf("     %zu SSE events, %zu not canonical\n", events, bad);
    int violations = (int)bad;

    ChatGrammarRequest gq;
    gq.tools = &agent_tools();
    gq.generation_prompt = b.prompt().generation_prompt;
    gq.parallel_tool_calls = b.request().parallel;
    gq.extract_reasoning = b.request().reasoning;
    ChatGrammar cg;
    std::string why;
    if (chat_format_grammar(b.format(), gq, &cg, &why) < 0 || cg.text.empty()) {
        std::printf("     grammar: none (%s)\n", why.c_str());
        return violations;
    }
    GrammarSpec spec;
    spec.text = cg.text;
    spec.lazy = cg.lazy;
    for (const std::string& w : cg.trigger_words) {
        std::vector<int32_t> t;
        view.tokenize_special(w, &t);
        if (t.size() == 1) spec.trigger_tokens.push_back(t[0]);
        else spec.trigger_words.push_back(w);
    }
    const int64_t words = grammar_mask_words(view.n_tokens());
    std::vector<uint32_t> mask((size_t)words);
    enum { Lazy, Structure, Value, Typed, NReg };
    const char* reg_name[NReg] = { "untriggered (prose)", "call structure", "string value",
                                   "typed calls" };
    std::vector<double> acc_s[NReg], mask_s[NReg];
    size_t cnt[NReg] = {}, masks[NReg] = {};
    for (int r = 0; r <= reps; ++r) {
        std::unique_ptr<GrammarBackend> g;
        if (grammar_create(spec, view, &g, &why) < 0) {
            std::printf("     grammar: refused (%s)\n", why.c_str());
            return violations + 1;
        }
        double a[NReg] = {}, k[NReg] = {};
        size_t c[NReg] = {}, mk[NReg] = {};
        for (size_t i = 0; i < n; ++i) {
            const int reg = !g->constrains() ? Lazy
                            : start[i] >= t0 ? Typed
                            : start[i] >= v0 && start[i] < v1 ? Value : Structure;
            ++c[reg];
            if (g->constrains()) {
                const auto q0 = clk::now();
                const int s = g->fill_mask(mask.data(), words);
                k[reg] += since(q0);
                ++mk[reg];
                if (s < 0 || !((mask[(size_t)ids[i] >> 5] >> (ids[i] & 31)) & 1u)) {
                    std::printf("     grammar: token %zu refused by the mask\n", i);
                    return violations + 1;
                }
            }
            const auto q0 = clk::now();
            const int s = g->accept_token(ids[i]);
            a[reg] += since(q0);
            if (s < 0) {
                std::printf("     grammar: token %zu not accepted\n", i);
                return violations + 1;
            }
        }
        if (r == 0) continue;
        for (int x = 0; x < NReg; ++x) {
            acc_s[x].push_back(a[x]);
            mask_s[x].push_back(k[x]);
            cnt[x] = c[x];
            masks[x] = mk[x];
        }
    }
    for (int x = 0; x < NReg; ++x) {
        if (!cnt[x]) continue;
        std::printf("     grammar %-20s %6zu tokens: accept %s", reg_name[x], cnt[x],
                    per(acc_s[x], cnt[x]).c_str());
        if (masks[x]) std::printf(", mask %s", per(mask_s[x], masks[x]).c_str());
        std::printf("\n");
    }
    return violations;
}

}  /* namespace */

int serve_main(int argc, char** argv);   /* chatparse_serve.cpp */

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--request") || !std::strcmp(argv[i], "--render-raw"))
            return serve_main(argc, argv);

    ParsedArgs parsed;
    int fuzz = 300, reps = 5;
    const int rc = rad_rust_chatparse_parse_args(argc, argv, &fuzz, &reps, on_model_cb,
                                                 on_old_sizes_cb, on_new_sizes_cb, &parsed);
    if (rc != 0) return rc;
    log_set_level(Log::Warn);

    int violations = 0;
    for (const auto& [name, dir] : parsed.want) {
        const Model* m = nullptr;
        for (const Model& k : models()) if (k.name == name) m = &k;
        if (!m) { std::fprintf(stderr, "unknown model '%s'\n", name.c_str()); return 2; }
        std::printf("== %s (%s)\n", m->name.c_str(), dir.c_str());

        Tok tk;
        std::string why;
        if (tk.load(dir, &why) < 0) { std::fprintf(stderr, "  %s\n", why.c_str()); return 1; }
        std::string jinja;
        read_file_bytes(dir + "/chat_template.jinja", &jinja);
        std::printf("   tokenizer: %d tokens; template: %zu bytes\n", tk.vocab->n_tokens(),
                    jinja.size());

        const std::vector<ChatRequest> reqs = [] {
            std::vector<ChatRequest> v(4);
            v[1].thinking = false;
            v[2].parallel = false;
            v[3].reasoning = false;
            return v;
        }();
        Tally ty;
        std::mt19937 rng(20260924);
        const std::vector<std::string> frag = fragments(*m);
        for (const ChatRequest& rq : reqs) {
            Bench b;
            if (b.load(*m, jinja, &why) < 0 || b.bind(rq, agent_tools(), &why) < 0) {
                std::fprintf(stderr, "  %s: %s\n", describe(rq).c_str(), why.c_str());
                return 1;
            }
            std::vector<std::string> seeds;
            for (const ojson& msg : rendered_corpus()) {
                const std::string r = b.render_reply(msg);
                if (r.empty()) continue;
                seeds.push_back(r);
                check_reply(b, tk, r, "rendered", &ty);
            }
            for (const Adversarial& a : adversarial(*m)) {
                seeds.push_back(a.text);
                check_reply(b, tk, a.text, a.name.c_str(), &ty);
            }
            for (int i = 0; i < fuzz && !seeds.empty(); ++i) {
                std::string text;
                if (i % 2 == 0) {
                    const int n = (int)(rng() % 24);
                    for (int k = 0; k < n; ++k) text += frag[rng() % frag.size()];
                } else {
                    text = mutate(rng, seeds[rng() % seeds.size()], frag);
                }
                check_reply(b, tk, sanitize(text), "fuzz", &ty);
            }
        }
        violations += ty.violations;
        std::printf("   %d replies, %zu tokens, %zu bytes: %d identical to the old path, %d "
                    "recovered where the old grammar failed, %d bare calls the old lifter took "
                    "from content; %d contract violations\n",
                    ty.replies, ty.tokens, ty.bytes, ty.same, ty.recovered, ty.bare_lift,
                    ty.violations);
        std::printf("   the decoder dropped a control token outside the format from %d replies and "
                    "a format marker from %d; the OLD path's own stream disagreed with its "
                    "buffered answer on %d\n",
                    ty.decoder_changed - ty.markers_lost, ty.markers_lost, ty.old_stream_disagrees);
        violations += ty.markers_lost;
        std::printf("   corpus fed token by token: new %.1f ms, old %.1f ms\n", ty.t_new * 1e3,
                    ty.t_old * 1e3);

        Bench b;
        if (b.load(*m, jinja, &why) < 0 || b.bind(ChatRequest{}, agent_tools(), &why) < 0) return 1;
        std::printf("   %9s %8s | %12s %12s %9s | %12s %12s\n", "bytes", "tokens", "old SSE ms",
                    "new SSE ms", "speedup", "old parse ms", "new parse ms");
        for (size_t n : parsed.old_sizes) {
            const std::string text = long_reply(*m, n);
            const std::vector<std::string> p = tk.pieces(text, b.prompt().preserved_tokens);
            const Timing o = time_old(b, p);
            const Timing nw = time_new(b, p, 5);
            std::printf("   %9zu %8zu | %12.2f %12.3f %8.0fx | %12.2f %12.3f\n", text.size(),
                        p.size(), o.sse * 1e3, nw.sse * 1e3, o.sse / nw.sse, o.parser * 1e3,
                        nw.parser * 1e3);
        }
        for (size_t n : parsed.new_sizes) {
            const std::string text = long_reply(*m, n);
            const std::vector<std::string> p = tk.pieces(text, b.prompt().preserved_tokens);
            const Timing nw = time_new(b, p, 3);
            std::printf("   %9zu %8zu | %12s %12.3f %9s | %12s %12.3f   "
                        "(%.1f ns/byte, %.2f us/token)\n",
                        text.size(), p.size(), "-", nw.sse * 1e3, "", "-", nw.parser * 1e3,
                        nw.parser / text.size() * 1e9, nw.parser / p.size() * 1e6);
        }

        TokenView view;
        if (view.init(tk.vocab) < 0) return 1;
        violations += breakdown(b, tk, view, reps);
    }
    std::printf("%s\n", violations ? "FAILED" : "ok");
    return violations ? 1 : 0;
}
