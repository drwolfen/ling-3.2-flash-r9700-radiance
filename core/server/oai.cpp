#include "oai_priv.h"
#include "http.h"
#include "json_partial.h"
#include "rad_internal.h"
#include "mm/processor.h"
#include "server/nemotron35.h"
#include "server/server_rust_ffi.h"

#include "util/json.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace rad {
namespace server {

const char* const SSE_DONE = "data: [DONE]\n\n";

namespace {

inline RadRustStrSlice sl(std::string_view sv) {
    return RadRustStrSlice{ reinterpret_cast<const uint8_t*>(sv.data()), sv.size() };
}

void append_str_cb(void* ctx, const uint8_t* p, size_t n) {
    static_cast<std::string*>(ctx)->append(reinterpret_cast<const char*>(p), n);
}

void append_bytes_cb(void* ctx, const uint8_t* p, size_t n) {
    auto* v = static_cast<std::vector<uint8_t>*>(ctx);
    v->insert(v->end(), p, p + n);
}

void dbg_log_cb(void*, const uint8_t* p, size_t n) {
    std::string msg(reinterpret_cast<const char*>(p), n);
    RAD_DEBUG("%s", msg.c_str());
}

void fill_api_error_cb(void* ctx, int32_t status, const uint8_t* tp, size_t tn,
                       const uint8_t* mp, size_t mn, const uint8_t* pp, size_t pn,
                       const uint8_t* cp, size_t cn, const uint8_t* const* sp,
                       const size_t* sn, size_t sc, int64_t n_prompt, int64_t n_ctx) {
    auto* e = static_cast<ApiError*>(ctx);
    if (!e) return;
    e->status = status;
    e->type.assign(reinterpret_cast<const char*>(tp), tn);
    e->message.assign(reinterpret_cast<const char*>(mp), mn);
    e->param.assign(reinterpret_cast<const char*>(pp), pn);
    e->code.assign(reinterpret_cast<const char*>(cp), cn);
    e->supported.clear();
    for (size_t i = 0; i < sc; ++i)
        e->supported.emplace_back(reinterpret_cast<const char*>(sp[i]), sn[i]);
    e->n_prompt_tokens = n_prompt;
    e->n_ctx = n_ctx;
}

RadRustOaiSampling to_rust_sampling(const SamplingParams& sp) {
    RadRustOaiSampling s{};
    s.temp = sp.temp;
    s.top_k = sp.top_k;
    s.top_p = sp.top_p;
    s.min_p = sp.min_p;
    s.typical_p = sp.typical_p;
    s.rep_penalty = sp.rep_penalty;
    s.freq_penalty = sp.freq_penalty;
    s.pres_penalty = sp.pres_penalty;
    s.penalty_last_n = sp.penalty_last_n;
    s.dry_multiplier = sp.dry_multiplier;
    s.dry_base = sp.dry_base;
    s.dry_allowed_length = sp.dry_allowed_length;
    s.dry_penalty_last_n = sp.dry_penalty_last_n;
    s.xtc_probability = sp.xtc_probability;
    s.xtc_threshold = sp.xtc_threshold;
    s.temp_last = sp.temp_last;
    s.n_probs = sp.n_probs;
    s.seed = sp.seed;
    s.ngram_ban_n = sp.ngram_ban_n;
    s.ngram_window = sp.ngram_window;
    return s;
}

void from_rust_sampling(const RadRustOaiSampling& s, SamplingParams* sp) {
    sp->temp = s.temp;
    sp->top_k = s.top_k;
    sp->top_p = s.top_p;
    sp->min_p = s.min_p;
    sp->typical_p = s.typical_p;
    sp->rep_penalty = s.rep_penalty;
    sp->freq_penalty = s.freq_penalty;
    sp->pres_penalty = s.pres_penalty;
    sp->penalty_last_n = s.penalty_last_n;
    sp->dry_multiplier = s.dry_multiplier;
    sp->dry_base = s.dry_base;
    sp->dry_allowed_length = s.dry_allowed_length;
    sp->dry_penalty_last_n = s.dry_penalty_last_n;
    sp->xtc_probability = s.xtc_probability;
    sp->xtc_threshold = s.xtc_threshold;
    sp->temp_last = s.temp_last;
    sp->n_probs = s.n_probs;
    sp->seed = s.seed;
    sp->ngram_ban_n = s.ngram_ban_n;
    sp->ngram_window = s.ngram_window;
}

void apply_parsed_base(const RadRustOaiParsedBase& b, OaiRequest* out) {
    from_rust_sampling(b.sampling, &out->sp);
    out->created = b.created;
    out->n = b.n;
    out->control_vector = b.control_vector;
    out->max_tokens = b.max_tokens;
    out->priority = b.priority;
    out->image_mode = b.image_mode;
    out->image_base_size = b.image_base_size;
    out->image_size = b.image_size;
    out->n_logprobs = b.n_logprobs;
    out->stream = b.stream;
    out->include_usage = b.include_usage;
    out->timings_per_token = b.timings_per_token;
    out->return_progress = b.return_progress;
    out->ignore_eos = b.ignore_eos;
    out->return_tokens = b.return_tokens;
    out->want_logprobs = b.want_logprobs;
}

struct LimitsView {
    std::vector<RadRustStrSlice> efforts;
    std::vector<RadRustStrSlice> off_efforts;
    std::vector<RadRustKvSlice>  effort_map;
    std::vector<RadRustStrSlice> dry_breakers;
    std::vector<RadRustKvSlice>  template_kwargs;
    RadRustOaiLimits             raw{};

    explicit LimitsView(const OaiLimits& lim) {
        for (const auto& s : lim.reasoning_efforts) efforts.push_back(sl(s));
        for (const auto& s : lim.template_off_efforts) off_efforts.push_back(sl(s));
        for (const auto& [k, v] : lim.reasoning_effort_map) effort_map.push_back({ sl(k), sl(v) });
        for (const auto& s : lim.default_sampling.dry_seq_breakers) dry_breakers.push_back(sl(s));
        for (const auto& [k, v] : lim.default_template_kwargs)
            template_kwargs.push_back({ sl(k), sl(v) });

        raw.model_id = sl(lim.model_id);
        raw.version = sl(lim.version);
        raw.max_ctx = lim.max_ctx;
        raw.default_max_tokens = lim.default_max_tokens;
        raw.max_tokens_cap = lim.max_tokens_cap;
        raw.max_n = lim.max_n;
        raw.max_stops = lim.max_stops;
        raw.max_stop_bytes = lim.max_stop_bytes;
        raw.allow_image = lim.allow_image;
        raw.allow_video = lim.allow_video;
        raw.allow_audio = lim.allow_audio;
        raw.supports_logprobs = lim.supports_logprobs;
        raw.control_vector_names = lim.control_vector_names;
        raw.default_reasoning_effort = sl(lim.default_reasoning_effort);
        raw.reasoning_efforts = efforts.empty() ? nullptr : efforts.data();
        raw.reasoning_efforts_n = efforts.size();
        raw.template_off_efforts = off_efforts.empty() ? nullptr : off_efforts.data();
        raw.template_off_efforts_n = off_efforts.size();
        raw.reasoning_effort_map = effort_map.empty() ? nullptr : effort_map.data();
        raw.reasoning_effort_map_n = effort_map.size();
        raw.probe = lim.probe;
        raw.default_thinking_budget = lim.default_thinking_budget;
        raw.default_sampling = to_rust_sampling(lim.default_sampling);
        raw.default_dry_breakers = dry_breakers.empty() ? nullptr : dry_breakers.data();
        raw.default_dry_breakers_n = dry_breakers.size();
        raw.default_dry_breakers_set = lim.default_dry_breakers_set;
        raw.default_template_kwargs = template_kwargs.empty() ? nullptr : template_kwargs.data();
        raw.default_template_kwargs_n = template_kwargs.size();
        raw.reasoning_format = sl(lim.reasoning_format);
    }
};

RadRustOaiTimings to_rust_timings(const TimingsOut& t) {
    return RadRustOaiTimings{
        t.valid,       t.prompt_n,         t.cache_n,    t.prompt_ms,
        t.predicted_n, t.decode_n,         t.predicted_ms, t.preempted_ms,
        t.draft_n,     t.draft_n_accepted, t.ttft_ms,    t.total_ms,
    };
}

RadRustOaiUsage to_rust_usage(const UsageOut& u) {
    return RadRustOaiUsage{ u.prompt, u.completion, u.cached, u.reasoning };
}

struct LogprobStorage {
    std::vector<RadRustOaiLogprobAlt>   alts;
    std::vector<RadRustOaiLogprobEntry> entries;
    std::pair<const RadRustOaiLogprobEntry*, size_t> build(const LogprobEntry* e, size_t n) {
        size_t total_alts = 0;
        for (size_t i = 0; i < n; ++i) total_alts += e[i].top.size();
        alts.reserve(total_alts);
        entries.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t base = alts.size();
            for (const LogprobAlt& a : e[i].top)
                alts.push_back(RadRustOaiLogprobAlt{ a.token, sl(a.text), sl(a.bytes), a.logprob });
            entries.push_back(RadRustOaiLogprobEntry{
                e[i].token,
                sl(e[i].text),
                sl(e[i].bytes),
                e[i].logprob,
                e[i].top.empty() ? nullptr : alts.data() + base,
                e[i].top.size(),
                e[i].end,
            });
        }
        return { entries.empty() ? nullptr : entries.data(), entries.size() };
    }
};

int clamp_max_tokens(size_t n_prompt, const OaiLimits& lim, const char* field,
                     OaiRequest* out, ApiError* err) {
    const LimitsView lv(lim);
    int32_t mt = out->max_tokens;
    const int rc = rad_rust_oai_clamp_max_tokens(
        n_prompt, &lv.raw, reinterpret_cast<const uint8_t*>(field), std::strlen(field),
        &mt, fill_api_error_cb, err, dbg_log_cb, nullptr);
    if (rc >= 0) out->max_tokens = mt;
    return rc;
}

int compile_grammar(const OaiDeps& d, OaiRequest* r, const char* param, ApiError* err) {
    if (r->sp.grammar.empty() || !d.grammar) return RAD_OK;
    std::string why;
    if (d.grammar->compile(r->sp.grammar, &r->sp.grammar_program, why) >= 0) return RAD_OK;
    *err = err_bad(param, "the grammar this request implies cannot be run: " + why);
    return RAD_E_INVAL;
}

std::vector<std::pair<size_t, size_t>> slice_spans(
    const std::vector<std::pair<size_t, size_t>>& spans, size_t lo, size_t hi) {
    std::vector<std::pair<size_t, size_t>> out;
    for (const auto& s : spans) {
        if (s.second <= lo) continue;
        if (s.first >= hi) break;
        out.emplace_back(s.first > lo ? s.first - lo : 0, std::min(s.second, hi) - lo);
    }
    return out;
}

int token_ids(const json& arr, const char* param, std::vector<int32_t>* out, ApiError* err) {
    for (const auto& v : arr) {
        int32_t id = 0;
        if (!v.is_number_integer()) {
            *err = err_bad(param, "token arrays must contain integers only");
            return RAD_E_INVAL;
        }
        if (!token_id(v, &id)) {
            *err = err_bad(param, "a token id must be in [0, 2147483647], got " + v.dump());
            return RAD_E_INVAL;
        }
        out->push_back(id);
    }
    return RAD_OK;
}

/* Media helper used only by nemotron35_embedding_input, which passes already-parsed Json objects. */
int read_media_part_json(const json& part, const std::string& type, const std::string& field,
                         const OaiDeps& d, const OaiLimits& lim, MediaKind* kind,
                         std::vector<uint8_t>* bytes, ApiError* err) {
    auto from_url = [&](const char* key) -> int {
        const std::string fld = field + "." + key;
        auto it = part.find(key);
        std::string url;
        if (it != part.end() && it->is_object() && it->contains("url") && it->at("url").is_string())
            url = it->at("url").get<std::string>();
        else if (it != part.end() && it->is_string())
            url = it->get<std::string>();
        else {
            *err = err_bad(fld, "expected {\"url\": ...}");
            return RAD_E_INVAL;
        }
        RAD_TRY(decode_media_url(url, fld + ".url", bytes, err));
        return 1;
    };
    const bool is_image = type == "image_url" || type == "input_image";
    const bool is_video = type == "video_url" || type == "input_video";
    if (is_image || is_video) {
        *kind = is_image ? MediaKind::Image : MediaKind::Video;
        const char* what = is_image ? "image" : "video";
        const bool allowed = is_image ? lim.allow_image : lim.allow_video;
        if (!allowed || !d.mm || !d.mm->accepts(*kind)) {
            *err = err_not_implemented(
                std::string(what) + " input requires a vision encoder; this "
                "model was loaded without one");
            return RAD_E_UNSUPPORTED;
        }
        return from_url(is_image ? "image_url" : "video_url");
    }
    return 0;
}

int finish_thinking_budget(const OaiDeps& d, const OaiLimits& lim, const ChatRender& render,
                           int64_t budget, const std::string& named, SamplingParams* sp,
                           ApiError* err) {
    ReasoningSpan span;
    size_t n_close = 0, n_open = 0;
    if (!render.think_close.empty() && d.tok) {
        const std::vector<int32_t> c = d.tok->encode(render.think_close, false, true);
        std::vector<int32_t> o;
        if (!render.think_open.empty()) o = d.tok->encode(render.think_open, false, true);
        n_close = c.size();
        n_open = o.size();
        bool open_first = o.size() > 1 && d.tok->reply_bytes(o[0]).empty() &&
                          !d.tok->token_bytes(o[0]).empty();
        for (size_t i = 1; open_first && i < o.size(); ++i)
            if (d.tok->reply_bytes(o[i]).empty()) open_first = false;
        if (c.size() == 1 && (render.think_starts_open || o.size() == 1 || open_first)) {
            span.close = c[0];
            span.open = (o.size() == 1 || open_first) ? o[0] : -1;
            span.starts_open = render.think_starts_open;
            if (span.open >= 0 && !render.think_frame.empty()) {
                const std::vector<int32_t> f = d.tok->encode(render.think_frame, false, true);
                if (f.size() == 1 && f[0] != span.open && f[0] != span.close) span.frame = f[0];
            }
        }
    }
    sp->reasoning = span;
    if (named.empty()) {
        if (span.known())
            sp->thinking_budget = (int32_t)(budget >= 0 ? budget : lim.default_thinking_budget);
        return RAD_OK;
    }
    if (budget < 0) return RAD_OK;
    if (!span.known()) {
        std::string why;
        if (render.think_close.empty())
            why = "this model's chat template has no reasoning block to hold a budget on";
        else if (n_close != 1)
            why = "this model's reasoning block ends in `" + render.think_close + "`, which is " +
                  std::to_string(n_close) + " tokens, and a budget is held by forcing that end "
                  "as one token";
        else
            why = "this reply has to open its own reasoning block, and the opener `" +
                  render.think_open + "` is " + std::to_string(n_open) + " tokens and does not "
                  "start with a lone control token, so the block cannot be found by token";
        *err = err_unsupported(named, why);
        return RAD_E_UNSUPPORTED;
    }
    sp->thinking_budget = (int32_t)budget;
    return RAD_OK;
}

int nemotron35_embedding_input(const json& messages, const OaiDeps& d, const OaiLimits& lim,
                               int32_t image_tokens, const char* field, OaiRequest* out,
                               ApiError* err, bool rerank = false) {
    std::vector<Nemotron35Piece> pieces;
    std::string why;
    const int formatted = rerank ? nemotron35_rerank_format(messages, &pieces, &why)
                                 : nemotron35_format(messages, &pieces, &why);
    if (formatted < 0) {
        *err = err_bad(field, why);
        return RAD_E_INVAL;
    }
    size_t n_images = 0;
    for (const auto& piece : pieces)
        n_images += piece.image ? 1 : 0;
    PromptInput p;
    auto media = std::make_shared<mm::PromptMedia>();
    for (const auto& piece : pieces) {
        if (!piece.image) {
            p.text += piece.text;
            const auto ids = d.tok->encode(piece.text, false, /*parse_special=*/true);
            p.tokens.insert(p.tokens.end(), ids.begin(), ids.end());
            continue;
        }
        MediaKind kind;
        std::vector<uint8_t> bytes;
        std::string type = piece.content["type"].get<std::string>();
        if (type == "image") type = "image_url";
        const char* part_field = rerank                            ? "documents[].content[]"
                                 : !std::strcmp(field, "messages") ? "messages[].content[]"
                                                                   : "input[]";
        const int rc = read_media_part_json(piece.content, type, part_field, d, lim, &kind, &bytes, err);
        if (rc < 0) return rc;
        if (rc == 0 || kind != MediaKind::Image) {
            *err = err_bad(part_field,
                           "Nemotron retrieval inputs support only text and image data URLs");
            return RAD_E_INVAL;
        }
        MediaOpts opts;
        opts.image_tokens = image_tokens;
        opts.several_pictures = n_images > 1;
        std::shared_ptr<mm::Item> item;
        const int status = d.mm->prepare(kind, bytes, opts, &item, &why);
        if (status < 0 || !item) {
            *err = err_bad(part_field, "the image could not be used: " +
                                           (why.empty() ? std::string(rad_strerror(status)) : why));
            return status < 0 ? status : RAD_E_INVAL;
        }
        p.text += "[IMG]";
        mm::Placed pl;
        pl.item = std::move(item);
        pl.tok = (int32_t)p.tokens.size();
        p.tokens.insert(p.tokens.end(), pl.item->expand.begin(), pl.item->expand.end());
        media->items.push_back(std::move(pl));
    }
    if (!media->items.empty()) {
        media->layout();
        p.media = std::move(media);
    }
    out->prompts.push_back(std::move(p));
    return RAD_OK;
}

int embedding_input(const std::string& text,
                    std::vector<std::pair<MediaKind, std::vector<uint8_t>>>& media,
                    const OaiDeps& d, int32_t image_tokens, OaiRequest* out, ApiError* err) {
    PromptInput p;
    if (media.empty()) {
        p.text = text;
        p.tokens = d.tok->encode(text, true, /*parse_special=*/true);
    } else {
        MediaOpts mo;
        mo.image_tokens = image_tokens;
        RAD_TRY(tokenize_with_media(text, d, media, mo, &p, err));
        const ITokenizer::VocabInfo vi = d.tok->vocab_info();
        if (vi.add_bos && vi.bos >= 0) {
            p.tokens.insert(p.tokens.begin(), vi.bos);
            for (auto& pl : p.media->items) pl.tok += 1;
            p.media->layout();
        }
        if (vi.add_eos && vi.eos >= 0) p.tokens.push_back(vi.eos);
    }
    out->prompts.push_back(std::move(p));
    return RAD_OK;
}

std::vector<std::string> classifier_labels(const RadModelMeta* meta) {
    std::vector<std::string> out;
    if (!meta) return out;
    for (int64_t i = 0;; ++i) {
        const std::string k = "id2label." + std::to_string(i);
        const char* v = rad_meta_gets(meta, k.c_str(), nullptr);
        if (!v) break;
        out.emplace_back(v);
    }
    return out;
}

bool qwen3_rerank_meta(const RadModelMeta* meta) {
    return meta && meta->arch_id && !std::strcmp(meta->arch_id, "qwen3") &&
           !std::strcmp(rad_meta_gets(meta, "retrieval.type", ""), "rerank");
}

}  /* namespace */

/* ================================================================== small helpers */

int64_t unix_now() { return rad_rust_oai_unix_now(); }

std::string json_dump(const json& j) { return j.dump(); }

std::string random_id(const char* prefix) {
    char buf[128];
    const size_t pfx_len = prefix ? std::strlen(prefix) : 0;
    if (pfx_len + 24 <= sizeof(buf)) {
        const size_t n = rad_rust_oai_random_id(prefix ? prefix : "",
                                                reinterpret_cast<uint8_t*>(buf), sizeof(buf));
        return std::string(buf, std::min(n, sizeof(buf)));
    }
    std::string s(pfx_len + 24, '\0');
    rad_rust_oai_random_id(prefix ? prefix : "", reinterpret_cast<uint8_t*>(s.data()), s.size());
    return s;
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    std::string out;
    rad_rust_oai_replace_all(
        reinterpret_cast<const uint8_t*>(s.data()), s.size(),
        reinterpret_cast<const uint8_t*>(from.data()), from.size(),
        reinterpret_cast<const uint8_t*>(to.data()), to.size(),
        append_str_cb, &out);
    return out;
}

std::string base64_encode(const void* data, size_t len) {
    std::string out;
    out.reserve((len + 2) / 3 * 4);
    rad_rust_oai_base64_encode(static_cast<const uint8_t*>(data), len, append_str_cb, &out);
    return out;
}

bool base64_decode(const std::string& in, std::vector<uint8_t>* out) {
    out->clear();
    out->reserve(in.size() * 3 / 4 + 3);
    const bool ok = rad_rust_oai_base64_decode(
        reinterpret_cast<const uint8_t*>(in.data()), in.size(), append_bytes_cb, out);
    if (!ok) out->clear();
    return ok;
}

int64_t json_value_budget(int64_t max_ctx) {
    return rad_rust_oai_json_value_budget(max_ctx);
}

json parse_json_bounded(const std::string& body, int64_t max_ctx, bool* over, bool* deep) {
    return Json::parse_bounded(body, json_value_budget(max_ctx), kJsonMaxDepth, over, deep);
}

bool token_id(const json& v, int32_t* out) {
    if (v.is_number_unsigned()) {
        if (v.get<uint64_t>() > (uint64_t)INT32_MAX) return false;
    } else if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() > INT32_MAX) {
        return false;
    }
    *out = (int32_t)v.get<int64_t>();
    return true;
}

std::string str_or(const json& o, const char* k, const std::string& def) {
    auto it = o.find(k);
    return it != o.end() && it->is_string() ? it->get<std::string>() : def;
}

bool names_loaded_model(const json& b, const std::string& model_id, ApiError* err) {
    auto it = b.find("model");
    if (it == b.end() || (it->is_string() && it->get<std::string>() == model_id)) return true;
    *err = err_bad("model", "must name the loaded model, " + model_id);
    return false;
}

/* ================================================================== errors */

std::string ApiError::dump() const {
    std::vector<RadRustStrSlice> sup;
    sup.reserve(supported.size());
    for (const auto& s : supported) sup.push_back(sl(s));
    std::string out;
    rad_rust_oai_api_error_dump(
        status,
        reinterpret_cast<const uint8_t*>(type.data()), type.size(),
        reinterpret_cast<const uint8_t*>(message.data()), message.size(),
        reinterpret_cast<const uint8_t*>(param.data()), param.size(),
        reinterpret_cast<const uint8_t*>(code.data()), code.size(),
        sup.empty() ? nullptr : sup.data(), sup.size(),
        n_prompt_tokens, n_ctx, append_str_cb, &out);
    return out;
}

ApiError err_bad(const std::string& param, const std::string& why) {
    ApiError e;
    e.status = 400;
    e.param = param;
    e.message = param.empty() ? why : (param + ": " + why);
    return e;
}

ApiError err_unsupported(const std::string& param, const std::string& why) {
    ApiError e = err_bad(param, why);
    e.code = "unsupported_parameter";
    return e;
}

ApiError err_not_found(const std::string& param, const std::string& msg) {
    ApiError e;
    e.status = 404;
    e.type = "not_found_error";
    e.param = param;
    e.message = msg;
    return e;
}

ApiError err_forbidden(const std::string& why) {
    ApiError e;
    e.status = 403;
    e.type = "permission_error";
    e.message = why;
    return e;
}

ApiError err_not_implemented(const std::string& what) {
    ApiError e;
    e.status = 501;
    e.type = "not_implemented_error";
    e.message = what;
    return e;
}

ApiError err_overloaded(const std::string& why) {
    ApiError e;
    e.status = 429;
    e.type = "rate_limit_error";
    e.code = "server_overloaded";
    e.message = why;
    return e;
}

std::vector<std::string> dry_breakers(const std::vector<std::string>& deployment, bool set) {
    std::vector<RadRustStrSlice> dep;
    dep.reserve(deployment.size());
    for (const auto& s : deployment) dep.push_back(sl(s));
    std::vector<std::string> out;
    auto cb = [](void* ctx, int32_t, const uint8_t* p, size_t n) {
        static_cast<std::vector<std::string>*>(ctx)->emplace_back(
            reinterpret_cast<const char*>(p), n);
    };
    rad_rust_oai_dry_breakers(set, dep.empty() ? nullptr : dep.data(), dep.size(), cb, &out);
    return out;
}

ApiError err_lora_acquire(int status, const std::string& why) {
    ApiError e = err_bad("loras", why);
    const int32_t http_status = rad_rust_oai_lora_acquire_status(status);
    e.status = http_status;
    if (http_status == 404) e.type = "not_found_error";
    else if (http_status == 503) e.type = "server_error";
    return e;
}

ApiError err_internal(const std::string& why) {
    ApiError e;
    e.status = 500;
    e.type = "internal_server_error";
    e.message = why;
    return e;
}

/* ================================================================== key & request policy */

KeyPolicy request_key_policy() {
    KeyPolicy p;
    auto cb = [](void* ctx, int32_t kind, const uint8_t* ptr, size_t n) {
        auto* pol = static_cast<KeyPolicy*>(ctx);
        std::string s(reinterpret_cast<const char*>(ptr), n);
        switch (kind) {
            case 0: pol->common.push_back(std::move(s)); break;
            case 1: pol->chat.push_back(std::move(s)); break;
            case 2: pol->completion.push_back(std::move(s)); break;
            case 3: pol->embedding.push_back(std::move(s)); break;
            case 4: pol->inert.push_back(std::move(s)); break;
            case 5: pol->inert_prefixes.push_back(std::move(s)); break;
            case 6: pol->guarded.push_back(std::move(s)); break;
            default: break;
        }
    };
    rad_rust_oai_request_key_policy(cb, &p);
    return p;
}

int parse_request_object(const std::string& body, const OaiLimits& lim, json* b, ApiError* err) {
    bool over = false, deep = false;
    *b = parse_json_bounded(body, lim.max_ctx, &over, &deep);
    if (deep) {
        *err = err_bad("", "the request body nests more than " + std::to_string(kJsonMaxDepth) +
                               " levels deep");
        return RAD_E_INVAL;
    }
    if (over) {
        char msg[160];
        snprintf(msg, sizeof msg,
                 "the request body holds more than %lld JSON values, which no request this "
                 "server can serve needs", (long long)json_value_budget(lim.max_ctx));
        *err = err_bad("", msg);
        return RAD_E_INVAL;
    }
    if (b->is_discarded() || !b->is_object()) {
        *err = err_bad("", "request body is not a JSON object");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

bool sampler_value_ok(const char* field, double v, std::string* why) {
    std::string msg;
    const std::string_view fld = field ? std::string_view(field) : std::string_view();
    const bool ok = rad_rust_oai_sampler_value_ok(
        reinterpret_cast<const uint8_t*>(fld.data()), fld.size(), v,
        why ? append_str_cb : nullptr, &msg);
    if (!ok && why) *why = std::move(msg);
    return ok;
}

/* ================================================================== thinking */

RequestThinking request_thinking(const json& b) {
    const std::string dumped = b.dump();
    RequestThinking t;
    rad_rust_oai_request_thinking(
        reinterpret_cast<const uint8_t*>(dumped.data()), dumped.size(),
        &t.thinking, &t.effort);
    return t;
}

void apply_template_defaults(const json& b, const OaiLimits& lim, ChatRenderOptions* opt) {
    const std::string dumped = b.dump();
    const LimitsView lv(lim);
    auto kv_cb = [](void* ctx, const uint8_t* kp, size_t kn, const uint8_t* vp, size_t vn) {
        auto* o = static_cast<ChatRenderOptions*>(ctx);
        o->template_kwargs[std::string(reinterpret_cast<const char*>(kp), kn)] =
            std::string(reinterpret_cast<const char*>(vp), vn);
    };
    opt->reasoning_format.clear();
    rad_rust_oai_apply_template_defaults(
        reinterpret_cast<const uint8_t*>(dumped.data()), dumped.size(), &lv.raw,
        &opt->enable_thinking, kv_cb, opt, append_str_cb, &opt->reasoning_format);
}

void map_reasoning_effort(const OaiLimits& lim, ChatRenderOptions* opt) {
    auto it = opt->template_kwargs.find("reasoning_effort");
    if (it == opt->template_kwargs.end()) return;
    const LimitsView lv(lim);
    bool erase = false;
    std::string updated;
    rad_rust_oai_map_reasoning_effort(
        &lv.raw, &opt->enable_thinking,
        reinterpret_cast<const uint8_t*>(it->second.data()), it->second.size(), true,
        &erase, append_str_cb, &updated);
    if (erase) opt->template_kwargs.erase(it);
    else if (!updated.empty()) it->second = std::move(updated);
}

std::vector<std::string> probe_off_efforts(const IChatTemplate& chat) {
    const json messages = json::array({ json{ { "role", "user" }, { "content", "Hello" } } });
    auto render = [&](bool think, const char* effort, ChatRender* out) {
        ChatRenderOptions opt;
        opt.quiet = true;
        opt.enable_thinking = think;
        if (effort) opt.template_kwargs["reasoning_effort"] = json(effort).dump();
        std::string why;
        return chat.apply(messages, json::array(), opt, out, &why) >= 0;
    };
    auto same = [](const ChatRender& a, const ChatRender& b) {
        return a.prompt == b.prompt && a.think_starts_open == b.think_starts_open &&
               a.think_open == b.think_open && a.think_close == b.think_close;
    };
    ChatRender plain, off;
    if (!render(true, nullptr, &plain) || !render(false, nullptr, &off) || !same(plain, off))
        return {};
    std::vector<std::string> out;
    for (const char* w : { "none", "minimal" }) {
        ChatRender r;
        if (render(true, w, &r) && r.prompt != plain.prompt) out.push_back(w);
    }
    return out;
}

void apply_off_effort(const std::vector<std::string>& template_off, const std::string& word,
                      bool replace, ChatRenderOptions* opt) {
    std::vector<RadRustStrSlice> off;
    off.reserve(template_off.size());
    for (const auto& s : template_off) off.push_back(sl(s));
    auto it = opt->template_kwargs.find("reasoning_effort");
    const bool has_cur = it != opt->template_kwargs.end();
    std::string next_val;
    rad_rust_oai_apply_off_effort(
        off.empty() ? nullptr : off.data(), off.size(),
        reinterpret_cast<const uint8_t*>(word.data()), word.size(),
        replace, &opt->enable_thinking,
        has_cur ? reinterpret_cast<const uint8_t*>(it->second.data()) : nullptr,
        has_cur ? it->second.size() : 0, has_cur,
        append_str_cb, &next_val);
    if (!next_val.empty()) opt->template_kwargs["reasoning_effort"] = std::move(next_val);
}

std::string off_efforts_note(const std::vector<std::string>& template_off) {
    std::vector<RadRustStrSlice> off;
    off.reserve(template_off.size());
    for (const auto& s : template_off) off.push_back(sl(s));
    std::string out;
    rad_rust_oai_off_efforts_note(
        off.empty() ? nullptr : off.data(), off.size(), append_str_cb, &out);
    return out;
}

ApiError template_refusal(const ChatRenderOptions& opt, const OaiLimits& lim, int rs,
                          const std::string& why) {
    const LimitsView lv(lim);
    auto it = opt.template_kwargs.find("reasoning_effort");
    const bool has_re = it != opt.template_kwargs.end();
    ApiError e;
    rad_rust_oai_template_refusal(
        has_re ? reinterpret_cast<const uint8_t*>(it->second.data()) : nullptr,
        has_re ? it->second.size() : 0, has_re,
        &lv.raw, rs,
        reinterpret_cast<const uint8_t*>(why.data()), why.size(),
        fill_api_error_cb, &e);
    return e;
}

/* ================================================================== media URLs & tokenization */

int decode_base64_or_data_url(const std::string& s, const std::string& field,
                              std::vector<uint8_t>* out, ApiError* err,
                              bool require_data_url) {
    out->clear();
    return rad_rust_oai_decode_base64_or_data_url(
        reinterpret_cast<const uint8_t*>(s.data()), s.size(),
        reinterpret_cast<const uint8_t*>(field.data()), field.size(),
        require_data_url, append_bytes_cb, out, fill_api_error_cb, err);
}

int decode_media_url(const std::string& url, const std::string& field,
                     std::vector<uint8_t>* out, ApiError* err) {
    return decode_base64_or_data_url(url, field, out, err, true);
}

int tokenize_with_media(const std::string& rendered, const OaiDeps& d,
                        std::vector<std::pair<MediaKind, std::vector<uint8_t>>>& media,
                        const MediaOpts& opts, PromptInput* out, ApiError* err,
                        const std::vector<std::pair<size_t, size_t>>* input_spans) {
    out->text = rendered;
    auto pm = std::make_shared<mm::PromptMedia>();
    const std::string marker = RAD_MEDIA_MARKER;
    size_t n_images = 0;
    for (const auto& m : media) n_images += m.first == MediaKind::Image ? 1 : 0;
    auto opts_for = [&](MediaKind k) {
        MediaOpts mo = opts;
        if (k == MediaKind::Image) mo.several_pictures = n_images > 1;
        return mo;
    };
    size_t pos = 0, mi = 0;
    for (;;) {
        size_t at = rendered.find(marker, pos);
        std::string seg = rendered.substr(pos, at == std::string::npos ? std::string::npos : at - pos);
        if (!seg.empty()) {
            auto ids = input_spans && !input_spans->empty()
                ? d.tok->encode_no_special_spans(seg, false,
                                                 slice_spans(*input_spans, pos, pos + seg.size()))
                : d.tok->encode(seg, false, /*parse_special=*/true);
            out->tokens.insert(out->tokens.end(), ids.begin(), ids.end());
        }
        if (at == std::string::npos) break;
        if (mi >= media.size()) {
            *err = err_bad("messages",
                           "the chat template rendered more media markers than the request had "
                           "media parts");
            return RAD_E_INVAL;
        }
        std::shared_ptr<mm::Item> item;
        std::string why;
        const int s = d.mm->prepare(media[mi].first, media[mi].second, opts_for(media[mi].first),
                                    &item, &why);
        if (s < 0 || !item) {
            *err = err_bad("messages[].content[]", "the media could not be used: " +
                                                       (why.empty() ? std::string(rad_strerror(s))
                                                                    : why));
            return s < 0 ? s : RAD_E_INVAL;
        }
        media[mi].second.clear();
        media[mi].second.shrink_to_fit();
        mm::Placed pl;
        pl.item = item;
        pl.tok = (int32_t)out->tokens.size();
        out->tokens.insert(out->tokens.end(), item->expand.begin(), item->expand.end());
        pm->items.push_back(std::move(pl));
        ++mi;
        pos = at + marker.size();
    }
    if (mi != media.size()) {
        *err = err_bad("messages",
                       "the chat template dropped a media part: the request carried more media "
                       "than the rendered prompt has markers for");
        return RAD_E_INVAL;
    }
    pm->layout();
    out->media = std::move(pm);
    return RAD_OK;
}

/* ================================================================== request parsers */

int precheck_request(const std::string& body, Endpoint ep, bool native, ApiError* err,
                     bool control_vector_names) {
    return rad_rust_oai_precheck_request(
        reinterpret_cast<const uint8_t*>(body.data()), body.size(),
        static_cast<int32_t>(ep), native, control_vector_names,
        fill_api_error_cb, err, dbg_log_cb, nullptr);
}

int64_t chat_history_end(const ITokenizer& tok, const std::string& rendered,
                         const std::string& generation_prompt, const std::vector<int32_t>& tokens,
                         int64_t lead,
                         const std::vector<std::pair<size_t, size_t>>* input_spans) {
    if (generation_prompt.empty() || generation_prompt.size() >= rendered.size() ||
        !rendered.ends_with(generation_prompt) || lead < 0 || lead > (int64_t)tokens.size())
        return 0;
    const size_t n = rendered.size() - generation_prompt.size();
    const std::string prefix = rendered.substr(0, n);
    const std::vector<int32_t> h = input_spans && !input_spans->empty()
        ? tok.encode_no_special_spans(prefix, false, slice_spans(*input_spans, 0, n))
        : tok.encode(prefix, false, /*parse_special=*/true);
    const int64_t end = lead + (int64_t)h.size();
    if (h.empty() || end >= (int64_t)tokens.size() ||
        !std::equal(h.begin(), h.end(), tokens.begin() + lead))
        return 0;
    return end;
}

int parse_chat_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                       OaiRequest* out, ApiError* err) {
    struct ChatAccum {
        OaiRequest* out;
        ChatRenderOptions opt;
        std::string schema_json;
        std::string messages_json;
        std::string tools_json;
        std::string thinking_budget_named;
        std::vector<std::pair<MediaKind, std::vector<uint8_t>>> media;
    } acc{ out, {}, {}, {}, {}, {}, {} };

    const LimitsView lv(lim);
    RadRustOaiChatPreOut meta{};

    auto str_cb = [](void* ctx, int32_t tag, const uint8_t* p, size_t n) {
        auto* a = static_cast<ChatAccum*>(ctx);
        std::string s(reinterpret_cast<const char*>(p), n);
        switch (tag) {
            case 0: a->out->id = std::move(s); break;
            case 1: a->out->model = std::move(s); break;
            case 2: a->out->system_fingerprint = std::move(s); break;
            case 3: a->out->session_label = std::move(s); break;
            case 4: a->out->sp.grammar = std::move(s); break;
            case 5: a->schema_json = std::move(s); break;
            case 6: a->out->sp.dry_seq_breakers.push_back(std::move(s)); break;
            case 7: a->out->stop.push_back(std::move(s)); break;
            case 8: a->out->control_vector_name = std::move(s); break;
            case 9: a->out->control_vector_name2 = std::move(s); break;
            case 10: a->out->continued = std::move(s); break;
            case 11: a->out->last_user = std::move(s); break;
            case 12: a->messages_json = std::move(s); break;
            case 13: a->tools_json = std::move(s); break;
            case 14: a->opt.tool_choice = std::move(s); break;
            case 15: a->opt.tool_name = std::move(s); break;
            case 16: a->opt.continue_final = std::move(s); break;
            case 17: a->opt.reasoning_format = std::move(s); break;
            case 18: a->thinking_budget_named = std::move(s); break;
            case 19: RAD_DEBUG("%s", s.c_str()); break;
            default: break;
        }
    };
    auto kw_cb = [](void* ctx, const uint8_t* kp, size_t kn, const uint8_t* vp, size_t vn) {
        auto* a = static_cast<ChatAccum*>(ctx);
        a->opt.template_kwargs[std::string(reinterpret_cast<const char*>(kp), kn)] =
            std::string(reinterpret_cast<const char*>(vp), vn);
    };
    auto media_cb = [](void* ctx, int32_t k, const uint8_t* p, size_t n) {
        auto* a = static_cast<ChatAccum*>(ctx);
        const MediaKind mk = k == 0 ? MediaKind::Image : k == 1 ? MediaKind::Video : MediaKind::Audio;
        a->media.emplace_back(mk, std::vector<uint8_t>(p, p + n));
    };
    auto wl_cb = [](void* ctx, const int32_t* p, size_t n) {
        auto* a = static_cast<ChatAccum*>(ctx);
        a->out->sp.ngram_whitelist.assign(p, p + n);
    };

    const bool allow_img = d.mm && d.mm->accepts(MediaKind::Image);
    const bool allow_vid = d.mm && d.mm->accepts(MediaKind::Video);
    const bool allow_aud = d.mm && d.mm->accepts(MediaKind::Audio);

    const int rc = rad_rust_oai_parse_chat_pre(
        reinterpret_cast<const uint8_t*>(body.data()), body.size(),
        &lv.raw, d.chat != nullptr, allow_img, allow_vid, allow_aud,
        &meta, str_cb, &acc, kw_cb, &acc, media_cb, &acc, wl_cb, &acc,
        fill_api_error_cb, err);
    if (rc < 0) return rc;

    out->endpoint = Endpoint::Chat;
    apply_parsed_base(meta.base, out);
    out->n_messages = meta.n_messages;
    out->n_tools = meta.n_tools;
    out->tools_present = meta.tools_present;
    out->legacy_functions = meta.legacy_functions;

    acc.opt.quiet = lim.probe;
    acc.opt.parallel_tool_calls = meta.parallel_tool_calls;
    acc.opt.add_generation_prompt = meta.add_generation_prompt;
    acc.opt.enable_thinking = meta.enable_thinking;
    acc.opt.grammar = out->sp.grammar;
    acc.opt.json_schema = acc.schema_json;

    const json messages = json::parse(acc.messages_json);
    const json tools = json::parse(acc.tools_json);

    if (!tools.empty() && !d.chat->supports_tools()) {
        const std::string probe = d.chat->tools_probe_error();
        *err = err_unsupported("tools",
                               probe.empty()
                                   ? "this model's chat template does not declare tool support"
                                   : "this model's chat template failed the tool capability "
                                     "probe: " + probe);
        return RAD_E_UNSUPPORTED;
    }
    if (!tools.empty()) {
        const std::string why = d.chat->tool_refusal();
        if (!why.empty()) {
            *err = err_unsupported("tools", "this model's tool calls cannot be read back: " + why);
            return RAD_E_UNSUPPORTED;
        }
    }

    ChatRender render;
    std::string why;
    const int rs = d.chat->apply(messages, tools, acc.opt, &render, &why);
    if (rs < 0) {
        *err = template_refusal(acc.opt, lim, rs, why);
        return rs;
    }
    if (render.prompt.empty()) {
        *err = err_bad("messages", "the chat template rendered an empty prompt");
        return RAD_E_INVAL;
    }
    if (render.grammar.empty() && !(acc.opt.grammar.empty() && acc.opt.json_schema.empty())) {
        *err = err_unsupported(acc.opt.json_schema.empty() ? "grammar" : "response_format",
                               "this model's chat template produced no grammar for it, so the "
                               "constraint could not be enforced");
        return RAD_E_UNSUPPORTED;
    }

    out->sp.grammar = render.grammar;
    out->sp.grammar_lazy = render.grammar_lazy;
    out->sp.grammar_triggers = render.grammar_triggers;
    out->sp.grammar_prefix = render.generation_prompt;
    out->reply_parser = render.parser;
    out->preserved_tokens = render.preserved_tokens;
    out->parse_tools = out->tools_present && render.parser != nullptr;

    RAD_TRY(finish_thinking_budget(d, lim, render, meta.thinking_budget, acc.thinking_budget_named,
                                   &out->sp, err));

    out->n_client_stops = out->stop.size();
    for (const auto& s : render.additional_stops)
        if (std::find(out->stop.begin(), out->stop.end(), s) == out->stop.end())
            out->stop.push_back(s);

    if (render.think_starts_open && !render.think_close.empty())
        out->stops_after = render.think_close;

    RAD_TRY(compile_grammar(d, out, out->tools_present ? "tools" : "grammar", err));

    const std::string& rendered = render.prompt;
    PromptInput p;
    if (acc.media.empty()) {
        p.tokens = d.tok->encode_no_special_spans(rendered, false, render.input_spans);
        p.text = rendered;
    } else {
        MediaOpts mo;
        mo.image_mode = out->image_mode;
        mo.image_base_size = out->image_base_size;
        mo.image_size = out->image_size;
        RAD_TRY(tokenize_with_media(rendered, d, acc.media, mo, &p, err, &render.input_spans));
    }

    int64_t lead = 0;
    {
        const ITokenizer::VocabInfo vi = d.tok->vocab_info();
        if (vi.add_bos && vi.bos >= 0 && (p.tokens.empty() || p.tokens.front() != vi.bos)) {
            p.tokens.insert(p.tokens.begin(), vi.bos);
            lead = 1;
            if (p.media) {
                for (auto& pl : p.media->items) pl.tok += 1;
                p.media->layout();
            }
        }
    }
    if (p.tokens.empty()) {
        *err = err_bad("messages", "the rendered prompt tokenised to nothing");
        return RAD_E_INVAL;
    }
    if (acc.media.empty() && acc.opt.add_generation_prompt) {
        p.history_end = chat_history_end(*d.tok, rendered, render.generation_prompt, p.tokens, lead,
                                         &render.input_spans);
        RAD_DEBUG("chat: generation prompt of %zu bytes; the history ends at token %lld of %zu",
                  render.generation_prompt.size(), (long long)p.history_end, p.tokens.size());
    }
    RAD_TRY(clamp_max_tokens(p.tokens.size(), lim, "messages", out, err));
    out->prompts.push_back(std::move(p));
    return RAD_OK;
}

int parse_completion_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                             OaiRequest* out, ApiError* err, bool native) {
    struct CmplAccum {
        OaiRequest* out;
        const OaiDeps* d;
        std::string schema_json;
        std::string grammar_param;
        PromptInput mixed;
        bool mixed_first = true;
    } acc{ out, &d, {}, {}, {}, true };

    const LimitsView lv(lim);
    RadRustOaiCompletionPreOut meta{};

    auto str_cb = [](void* ctx, int32_t tag, const uint8_t* p, size_t n) {
        auto* a = static_cast<CmplAccum*>(ctx);
        std::string s(reinterpret_cast<const char*>(p), n);
        switch (tag) {
            case 0: a->out->id = std::move(s); break;
            case 1: a->out->model = std::move(s); break;
            case 2: a->out->system_fingerprint = std::move(s); break;
            case 3: a->out->session_label = std::move(s); break;
            case 4: a->out->sp.grammar = std::move(s); break;
            case 5: a->schema_json = std::move(s); break;
            case 6: a->out->sp.dry_seq_breakers.push_back(std::move(s)); break;
            case 7: a->out->stop.push_back(std::move(s)); break;
            case 8: a->out->control_vector_name = std::move(s); break;
            case 9: a->out->control_vector_name2 = std::move(s); break;
            case 18: a->grammar_param = std::move(s); break;
            case 19: RAD_DEBUG("%s", s.c_str()); break;
            case 20: a->out->preserved_tokens.push_back(std::move(s)); break;
            default: break;
        }
    };
    auto prompt_cb = [](void* ctx, int32_t tag, const uint8_t* p, size_t n,
                        const int32_t* ids, size_t id_n) {
        auto* a = static_cast<CmplAccum*>(ctx);
        if (tag == 0) {
            PromptInput pi;
            pi.text.assign(reinterpret_cast<const char*>(p), n);
            pi.tokens = a->d->tok->encode(pi.text, true, /*parse_special=*/true);
            a->out->prompts.push_back(std::move(pi));
        } else if (tag == 1) {
            PromptInput pi;
            pi.tokens.assign(ids, ids + id_n);
            pi.text = a->d->tok->decode(pi.tokens);
            a->out->prompts.push_back(std::move(pi));
        } else if (tag == 2) {
            std::string seg(reinterpret_cast<const char*>(p), n);
            const auto enc = a->d->tok->encode(seg, a->mixed_first, true);
            a->mixed.tokens.insert(a->mixed.tokens.end(), enc.begin(), enc.end());
            a->mixed_first = false;
        } else if (tag == 3) {
            if (id_n > 0) a->mixed.tokens.push_back(ids[0]);
            a->mixed_first = false;
        } else if (tag == 4) {
            a->mixed.text = a->d->tok->decode(a->mixed.tokens);
            a->out->prompts.push_back(std::move(a->mixed));
            a->mixed = PromptInput{};
            a->mixed_first = true;
        }
    };
    auto wl_cb = [](void* ctx, const int32_t* p, size_t n) {
        static_cast<CmplAccum*>(ctx)->out->sp.ngram_whitelist.assign(p, p + n);
    };

    const int rc = rad_rust_oai_parse_completion_pre(
        reinterpret_cast<const uint8_t*>(body.data()), body.size(),
        &lv.raw, native, &meta, str_cb, &acc, prompt_cb, &acc, wl_cb, &acc,
        fill_api_error_cb, err);
    if (rc < 0) return rc;

    out->endpoint = Endpoint::Completion;
    apply_parsed_base(meta.base, out);
    out->echo = meta.echo;

    if (!acc.schema_json.empty()) {
        if (!d.grammar) {
            *err = err_not_implemented(acc.grammar_param +
                                       " requires the JSON-schema to GBNF compiler, which this "
                                       "build was wired without");
            return RAD_E_UNSUPPORTED;
        }
        std::string gram_out, why;
        const json schema = json::parse(acc.schema_json);
        const int st = d.grammar->from_json_schema(schema, gram_out, why);
        if (st < 0) {
            *err = err_bad(acc.grammar_param, "the schema could not be compiled to a grammar: " + why);
            return st;
        }
        out->sp.grammar = std::move(gram_out);
    }

    RAD_TRY(compile_grammar(d, out, acc.grammar_param.c_str(), err));

    size_t longest = 0;
    for (const auto& p : out->prompts) {
        if (p.tokens.empty()) { *err = err_bad("prompt", "tokenised to nothing"); return RAD_E_INVAL; }
        if (p.tokens.size() > longest) longest = p.tokens.size();
    }
    RAD_TRY(clamp_max_tokens(longest, lim, "prompt", out, err));
    return RAD_OK;
}

int check_embedding_template(const IEmbedder* embed, bool overridden, std::string* why) {
    if (overridden && embed &&
        (nemotron35_retrieval_meta(embed->metadata()) || is_reranker(embed))) {
        if (why)
            *why = "This model uses its reference retrieval formatter; "
                   "--override-chat-template is not supported for this model. "
                   "Use a system prefix or prompt_name.";
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

int parse_embeddings_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                             OaiRequest* out, ApiError* err) {
    if (is_reranker(d.embed)) {
        *err = err_unsupported("model", "this is a reranker; use /rerank with query and documents");
        return RAD_E_UNSUPPORTED;
    }
    const bool nemotron35 = d.embed && nemotron35_retrieval_meta(d.embed->metadata());
    const std::string def_prompt = d.embed ? d.embed->default_prompt() : std::string();
    IChatTemplate* msg_tpl = d.embed ? d.embed->message_template() : nullptr;
    const bool allow_img = d.mm && d.mm->accepts(MediaKind::Image);
    const bool allow_vid = d.mm && d.mm->accepts(MediaKind::Video);
    const bool allow_aud = d.mm && d.mm->accepts(MediaKind::Audio);

    struct EmbAccum {
        OaiRequest* out;
        const OaiDeps* d;
        const OaiLimits* lim;
        int32_t image_tokens = 0;
        std::string pending_text;
        bool pending_chat_tpl = false;
        std::vector<std::pair<MediaKind, std::vector<uint8_t>>> pending_media;
        int rc = RAD_OK;
        ApiError* err = nullptr;
    } acc{ out, &d, &lim, 0, {}, false, {}, RAD_OK, err };

    auto lookup_cb = [](void* ctx, const uint8_t* np, size_t nn,
                        RadRustBytesCb cb, void* cb_ctx) -> bool {
        const auto* embed = static_cast<const IEmbedder*>(ctx);
        if (!embed) return false;
        std::string pname(reinterpret_cast<const char*>(np), nn);
        std::string prefix;
        if (!embed->prompt(pname, &prefix)) return false;
        if (cb && !prefix.empty())
            cb(cb_ctx, reinterpret_cast<const uint8_t*>(prefix.data()), prefix.size());
        return true;
    };
    auto str_cb = [](void* ctx, int32_t tag, const uint8_t* p, size_t n) {
        auto* a = static_cast<EmbAccum*>(ctx);
        std::string s(reinterpret_cast<const char*>(p), n);
        if (tag == 0) a->out->id = std::move(s);
        else if (tag == 1) a->out->model = std::move(s);
        else if (tag == 19) RAD_DEBUG("%s", s.c_str());
    };
    auto item_cb = [](void* ctx, int32_t tag, const uint8_t* p, size_t n,
                      const int32_t* ids, size_t id_n) {
        auto* a = static_cast<EmbAccum*>(ctx);
        if (a->rc < 0) return;
        if (tag == 0) {
            std::vector<std::pair<MediaKind, std::vector<uint8_t>>> none;
            a->rc = embedding_input(std::string(reinterpret_cast<const char*>(p), n),
                                    none, *a->d, a->image_tokens, a->out, a->err);
        } else if (tag == 1) {
            PromptInput pi;
            pi.tokens.assign(ids, ids + id_n);
            a->out->prompts.push_back(std::move(pi));
        } else if (tag == 2) {
            a->pending_text.assign(reinterpret_cast<const char*>(p), n);
            a->pending_chat_tpl = false;
            a->pending_media.clear();
        } else if (tag == 6) {
            a->pending_text.assign(reinterpret_cast<const char*>(p), n);
            a->pending_chat_tpl = true;
            a->pending_media.clear();
        } else if (tag == 3) {
            const int32_t k = id_n > 0 ? ids[0] : 0;
            const MediaKind mk = k == 0 ? MediaKind::Image : k == 1 ? MediaKind::Video : MediaKind::Audio;
            a->pending_media.emplace_back(mk, std::vector<uint8_t>(p, p + n));
        } else if (tag == 4) {
            if (a->pending_chat_tpl) {
                IChatTemplate* tpl = a->d->embed ? a->d->embed->message_template() : nullptr;
                const json messages = json::parse(a->pending_text);
                ChatRenderOptions opt;
                opt.add_generation_prompt = false;
                ChatRender render;
                std::string why;
                if (!tpl || tpl->apply(messages, json::array(), opt, &render, &why) < 0 ||
                    render.prompt.empty()) {
                    *a->err = err_bad("messages", "the chat template did not render the messages" +
                                                      (why.empty() ? std::string() : ": " + why));
                    a->rc = RAD_E_INVAL;
                    return;
                }
                a->rc = embedding_input(render.prompt, a->pending_media, *a->d,
                                        a->image_tokens, a->out, a->err);
            } else {
                a->rc = embedding_input(a->pending_text, a->pending_media, *a->d,
                                        a->image_tokens, a->out, a->err);
            }
        } else if (tag == 5) {
            const json messages = json::parse(std::string(reinterpret_cast<const char*>(p), n));
            const char* fld = a->out->prompts.empty() ? "input" : "input";
            (void)fld;
            a->rc = nemotron35_embedding_input(messages, *a->d, *a->lim, a->image_tokens,
                                               "input", a->out, a->err);
        }
    };

    const LimitsView lv(lim);
    RadRustOaiEmbedPreOut meta{};
    const int rc = rad_rust_oai_parse_embeddings_pre(
        reinterpret_cast<const uint8_t*>(body.data()), body.size(),
        &lv.raw,
        reinterpret_cast<const uint8_t*>(def_prompt.data()), def_prompt.size(),
        d.embed != nullptr, msg_tpl != nullptr, nemotron35,
        allow_img, allow_vid, allow_aud,
        lookup_cb, const_cast<IEmbedder*>(d.embed),
        &meta, str_cb, &acc, item_cb, &acc,
        fill_api_error_cb, err);
    if (rc < 0) return rc;

    out->endpoint = Endpoint::Embedding;
    out->created = meta.created;
    out->base64_embeddings = meta.base64_embeddings;
    out->dimensions = meta.dimensions;
    out->image_tokens = meta.image_tokens;
    acc.image_tokens = meta.image_tokens;
    if (acc.rc < 0) return acc.rc;

    if (meta.is_messages && !nemotron35) return RAD_OK;

    int64_t cap = lim.max_ctx;
    if (nemotron35) {
        cap = cap > 0 ? std::min<int64_t>(cap, 32768) : 32768;
        if (d.embed->max_input() > 0) cap = std::min(cap, d.embed->max_input());
    }
    for (size_t i = 0; i < out->prompts.size(); ++i) {
        const int64_t n = (int64_t)out->prompts[i].tokens.size();
        if (n == 0) {
            *err = err_bad("input", "tokenised to nothing");
            return RAD_E_INVAL;
        }
        if (cap > 0 && n > cap) {
            *err = err_bad("input",
                           "input " + std::to_string(i) + " is " + std::to_string(n) +
                               (nemotron35 ? " tokens, more than the embedding input limit of "
                                           : " tokens, more than the model context of ") +
                               std::to_string(cap));
            err->code = "context_length_exceeded";
            err->n_prompt_tokens = n;
            err->n_ctx = cap;
            return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

bool is_reranker(const IEmbedder* embed) {
    return embed && (nemotron35_rerank_meta(embed->metadata()) ||
                     qwen3_rerank_meta(embed->metadata()));
}

int parse_rerank_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                         OaiRequest* out, ApiError* err) {
    if (!is_reranker(d.embed) || d.embed->dim() != 1) {
        *err = err_unsupported("model", "/rerank requires a reranking model");
        return RAD_E_UNSUPPORTED;
    }
    const bool qwen3 = qwen3_rerank_meta(d.embed->metadata());
    struct RerankAccum {
        OaiRequest* out;
        std::vector<std::string> echos;
        std::vector<std::pair<bool, std::string>> inputs;
    } acc{ out, {}, {} };

    auto str_cb = [](void* ctx, int32_t tag, const uint8_t* p, size_t n) {
        auto* a = static_cast<RerankAccum*>(ctx);
        std::string s(reinterpret_cast<const char*>(p), n);
        if (tag == 0) a->out->id = std::move(s);
        else if (tag == 1) a->out->model = std::move(s);
    };
    auto doc_cb = [](void* ctx, int32_t tag, const uint8_t* p, size_t n) {
        auto* a = static_cast<RerankAccum*>(ctx);
        std::string s(reinterpret_cast<const char*>(p), n);
        if (tag == 0) a->echos.push_back(std::move(s));
        else a->inputs.emplace_back(tag == 1, std::move(s));
    };

    const LimitsView lv(lim);
    RadRustOaiRerankPreOut meta{};
    const int rc = rad_rust_oai_parse_rerank_pre(
        reinterpret_cast<const uint8_t*>(body.data()), body.size(),
        &lv.raw, qwen3, &meta, str_cb, &acc, doc_cb, &acc, fill_api_error_cb, err);
    if (rc < 0) return rc;

    out->endpoint = Endpoint::Rerank;
    out->created = meta.created;
    out->top_n = meta.top_n;
    out->return_documents = meta.return_documents;

    const int64_t model_cap = qwen3 ? d.embed->metadata()->n_ctx_train : 32768;
    int64_t cap = lim.max_ctx > 0 ? std::min<int64_t>(lim.max_ctx, model_cap) : model_cap;
    if (d.embed->max_input() > 0) cap = std::min(cap, d.embed->max_input());

    for (size_t i = 0; i < acc.inputs.size(); ++i) {
        if (acc.inputs[i].first) {
            if (!d.tok) return RAD_E_INVAL;
            PromptInput p;
            p.text = std::move(acc.inputs[i].second);
            p.tokens = d.tok->encode(p.text, false, /*parse_special=*/true);
            out->prompts.push_back(std::move(p));
        } else {
            const json messages = json::parse(acc.inputs[i].second);
            RAD_TRY(nemotron35_embedding_input(messages, d, lim, 0, "documents", out, err, true));
        }
        const int64_t n = (int64_t)out->prompts.back().tokens.size();
        if (n <= 0 || n > cap) {
            *err = err_bad("documents",
                           "query/document pair " + std::to_string(out->prompts.size() - 1) +
                               " has " + std::to_string(n) +
                               " tokens; this deployment accepts 1 through " + std::to_string(cap));
            err->code = "context_length_exceeded";
            err->n_prompt_tokens = n;
            err->n_ctx = cap;
            return RAD_E_INVAL;
        }
        out->rerank_documents.push_back(json::parse(acc.echos[i]));
    }
    return RAD_OK;
}

bool is_classifier(const IEmbedder* embed) {
    if (!embed || is_reranker(embed)) return false;
    const RadModelMeta* meta = embed->metadata();
    if (!meta) return false;
    if (!std::strstr(rad_meta_gets(meta, "architectures", ""), "ForSequenceClassification"))
        return false;
    const int64_t n = (int64_t)classifier_labels(meta).size();
    return n >= 1 && n == embed->dim();
}

void classify_probs(const IEmbedder* embed, bool use_activation, std::vector<float>* v) {
    if (!v || v->empty()) return;
    const char* pt = embed && embed->metadata()
                         ? rad_meta_gets(embed->metadata(), "problem_type", "") : "";
    rad_rust_oai_classify_probs(
        reinterpret_cast<const uint8_t*>(pt), std::strlen(pt),
        use_activation, v->data(), v->size());
}

int parse_classify_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                           OaiRequest* out, ApiError* err) {
    if (!is_classifier(d.embed)) {
        *err = err_unsupported("model", "/classify requires a sequence classification model");
        return RAD_E_UNSUPPORTED;
    }
    struct ClsAccum {
        OaiRequest* out;
        const OaiDeps* d;
    } acc{ out, &d };

    auto str_cb = [](void* ctx, int32_t tag, const uint8_t* p, size_t n) {
        auto* a = static_cast<ClsAccum*>(ctx);
        std::string s(reinterpret_cast<const char*>(p), n);
        if (tag == 0) a->out->id = std::move(s);
        else if (tag == 1) a->out->model = std::move(s);
    };
    auto item_cb = [](void* ctx, int32_t tag, const uint8_t* p, size_t n,
                      const int32_t* ids, size_t id_n) {
        auto* a = static_cast<ClsAccum*>(ctx);
        PromptInput pi;
        if (tag == 0) {
            pi.text.assign(reinterpret_cast<const char*>(p), n);
            pi.tokens = a->d->tok->encode(pi.text, true, /*parse_special=*/true);
        } else {
            pi.tokens.assign(ids, ids + id_n);
        }
        a->out->prompts.push_back(std::move(pi));
    };

    const RadModelMeta* meta_model = d.embed->metadata();
    const LimitsView lv(lim);
    RadRustOaiClassifyPreOut meta{};
    const int rc = rad_rust_oai_parse_classify_pre(
        reinterpret_cast<const uint8_t*>(body.data()), body.size(),
        &lv.raw, meta_model->n_vocab, &meta, str_cb, &acc, item_cb, &acc,
        fill_api_error_cb, err);
    if (rc < 0) return rc;

    out->endpoint = Endpoint::Classify;
    out->created = meta.created;
    out->use_activation = meta.use_activation;

    int64_t cap = meta_model->n_ctx_train;
    if (lim.max_ctx > 0 && (cap <= 0 || lim.max_ctx < cap)) cap = lim.max_ctx;
    for (size_t i = 0; i < out->prompts.size(); ++i) {
        const int64_t n = (int64_t)out->prompts[i].tokens.size();
        if (n == 0) {
            *err = err_bad("input", "input " + std::to_string(i) + " tokenised to nothing");
            return RAD_E_INVAL;
        }
        if (cap > 0 && n > cap) {
            *err = err_bad("input", "This model's maximum context length is " +
                                        std::to_string(cap) + " tokens. However, input " +
                                        std::to_string(i) + " contains " + std::to_string(n) +
                                        " tokens. Please reduce the length of the input; it is "
                                        "not truncated.");
            err->code = "context_length_exceeded";
            err->n_prompt_tokens = n;
            err->n_ctx = cap;
            return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

/* ================================================================== responses */

json timings_json(const TimingsOut& t) {
    const RadRustOaiTimings rt = to_rust_timings(t);
    std::string out;
    rad_rust_oai_timings_json(&rt, append_str_cb, &out);
    return json::parse(out);
}

std::string logprobs_content(const LogprobEntry* e, size_t n) {
    LogprobStorage ls;
    auto [ptr, cnt] = ls.build(e, n);
    std::string out;
    rad_rust_oai_logprobs_content(ptr, cnt, append_str_cb, &out);
    return out;
}

std::string logprobs_legacy(const LogprobEntry* e, size_t n, size_t offset) {
    LogprobStorage ls;
    auto [ptr, cnt] = ls.build(e, n);
    std::string out;
    rad_rust_oai_logprobs_legacy(ptr, cnt, offset, append_str_cb, &out);
    return out;
}

std::string text_usage_chunk(const OaiRequest& r, const UsageOut& u, const TimingsOut& t) {
    const RadRustOaiUsage ru = to_rust_usage(u);
    const RadRustOaiTimings rt = to_rust_timings(t);
    std::string out;
    rad_rust_oai_usage_chunk(sl(r.id), r.created, sl(r.model), sl(r.system_fingerprint),
                             sl("text_completion"), &ru, &rt, append_str_cb, &out);
    return out;
}

std::string chat_usage_chunk(const OaiRequest& r, const UsageOut& u, const TimingsOut& t) {
    const RadRustOaiUsage ru = to_rust_usage(u);
    const RadRustOaiTimings rt = to_rust_timings(t);
    std::string out;
    rad_rust_oai_usage_chunk(sl(r.id), r.created, sl(r.model), sl(r.system_fingerprint),
                             sl("chat.completion.chunk"), &ru, &rt, append_str_cb, &out);
    return out;
}

std::string chat_completion_body(const OaiRequest& r, const std::vector<ChoiceOut>& choices,
                                 const UsageOut& u, const TimingsOut& t) {
    std::vector<LogprobStorage> lp_storages(choices.size());
    std::vector<RadRustOaiToolCall> tcs;
    size_t total_tcs = 0;
    for (const auto& c : choices) total_tcs += c.msg.tool_calls.size();
    tcs.reserve(total_tcs);
    std::vector<RadRustOaiChoice> rch;
    rch.reserve(choices.size());
    for (size_t i = 0; i < choices.size(); ++i) {
        const auto& c = choices[i];
        const size_t tc_base = tcs.size();
        for (const auto& tc : c.msg.tool_calls)
            tcs.push_back(RadRustOaiToolCall{ sl(tc.id), sl(tc.name), sl(tc.arguments) });
        auto [lpp, lpn] = lp_storages[i].build(c.logprobs.data(), c.logprobs.size());
        rch.push_back(RadRustOaiChoice{
            c.index, sl(c.text), sl(c.msg.content), sl(c.msg.reasoning),
            c.msg.tool_calls.empty() ? nullptr : tcs.data() + tc_base, c.msg.tool_calls.size(),
            static_cast<int32_t>(c.finish), lpp, lpn,
            c.tokens.empty() ? nullptr : c.tokens.data(), c.tokens.size(),
        });
    }
    const RadRustOaiUsage ru = to_rust_usage(u);
    const RadRustOaiTimings rt = to_rust_timings(t);
    std::string out;
    rad_rust_oai_chat_completion_body(
        sl(r.id), r.created, sl(r.model), sl(r.system_fingerprint),
        r.legacy_functions, r.want_logprobs, r.return_tokens,
        rch.empty() ? nullptr : rch.data(), rch.size(), &ru, &rt, append_str_cb, &out);
    return out;
}

std::string text_completion_body(const OaiRequest& r, const std::vector<ChoiceOut>& choices,
                                 const UsageOut& u, const TimingsOut& t) {
    std::vector<LogprobStorage> lp_storages(choices.size());
    std::vector<RadRustOaiChoice> rch;
    rch.reserve(choices.size());
    for (size_t i = 0; i < choices.size(); ++i) {
        const auto& c = choices[i];
        auto [lpp, lpn] = lp_storages[i].build(c.logprobs.data(), c.logprobs.size());
        rch.push_back(RadRustOaiChoice{
            c.index, sl(c.text), sl(""), sl(""),
            nullptr, 0,
            static_cast<int32_t>(c.finish), lpp, lpn,
            c.tokens.empty() ? nullptr : c.tokens.data(), c.tokens.size(),
        });
    }
    const RadRustOaiUsage ru = to_rust_usage(u);
    const RadRustOaiTimings rt = to_rust_timings(t);
    std::string out;
    rad_rust_oai_text_completion_body(
        sl(r.id), r.created, sl(r.model), sl(r.system_fingerprint),
        r.want_logprobs, r.return_tokens,
        rch.empty() ? nullptr : rch.data(), rch.size(), &ru, &rt, append_str_cb, &out);
    return out;
}

std::string embeddings_body(const OaiRequest& r, const std::vector<std::vector<float>>& vecs,
                            const UsageOut& u) {
    std::vector<const float*> ptrs;
    std::vector<size_t> lens;
    ptrs.reserve(vecs.size());
    lens.reserve(vecs.size());
    for (const auto& v : vecs) {
        ptrs.push_back(v.empty() ? nullptr : v.data());
        lens.push_back(v.size());
    }
    std::string out;
    rad_rust_oai_embeddings_body(
        sl(r.model), r.base64_embeddings,
        ptrs.empty() ? nullptr : ptrs.data(),
        lens.empty() ? nullptr : lens.data(),
        vecs.size(), u.prompt, append_str_cb, &out);
    return out;
}

std::string classify_body(const OaiRequest& r, const IEmbedder* embed,
                          const std::vector<std::vector<float>>& probs, const UsageOut& u) {
    const std::vector<std::string> labels = classifier_labels(embed ? embed->metadata() : nullptr);
    std::vector<RadRustStrSlice> lbl_slices;
    lbl_slices.reserve(labels.size());
    for (const auto& l : labels) lbl_slices.push_back(sl(l));
    std::vector<const float*> ptrs;
    std::vector<size_t> lens;
    ptrs.reserve(probs.size());
    lens.reserve(probs.size());
    for (const auto& p : probs) {
        ptrs.push_back(p.empty() ? nullptr : p.data());
        lens.push_back(p.size());
    }
    std::string out;
    rad_rust_oai_classify_body(
        sl(r.id), r.created, sl(r.model),
        lbl_slices.empty() ? nullptr : lbl_slices.data(), lbl_slices.size(),
        ptrs.empty() ? nullptr : ptrs.data(), lens.empty() ? nullptr : lens.data(),
        probs.size(), u.prompt, append_str_cb, &out);
    return out;
}

std::string rerank_body(const OaiRequest& r, const std::vector<std::vector<float>>& scores,
                        const UsageOut& u) {
    std::vector<std::string> docs_dumped;
    std::vector<RadRustStrSlice> docs_slices;
    docs_dumped.reserve(r.rerank_documents.size());
    docs_slices.reserve(r.rerank_documents.size());
    for (const auto& d : r.rerank_documents) {
        docs_dumped.push_back(d.dump());
        docs_slices.push_back(sl(docs_dumped.back()));
    }
    std::vector<float> flat;
    flat.reserve(scores.size());
    for (const auto& s : scores) flat.push_back(s.empty() ? 0.0f : s[0]);
    std::string out;
    rad_rust_oai_rerank_body(
        sl(r.id), sl(r.model), r.top_n, r.return_documents,
        docs_slices.empty() ? nullptr : docs_slices.data(), docs_slices.size(),
        flat.empty() ? nullptr : flat.data(), flat.size(), u.prompt, append_str_cb, &out);
    return out;
}

std::string models_body(const ModelCard& c) {
    return models_body(std::vector<ModelCard>{ c });
}

std::string models_body(const std::vector<ModelCard>& cards) {
    std::vector<RadRustOaiModelCard> rc;
    rc.reserve(cards.size());
    for (const auto& c : cards) {
        rc.push_back(RadRustOaiModelCard{
            sl(c.id), c.created, c.max_model_len, sl(c.root), sl(c.capabilities), sl(c.parent),
        });
    }
    std::string out;
    rad_rust_oai_models_body(rc.empty() ? nullptr : rc.data(), rc.size(), false, append_str_cb, &out);
    return out;
}

std::string model_body(const ModelCard& c) {
    const RadRustOaiModelCard rc{
        sl(c.id), c.created, c.max_model_len, sl(c.root), sl(c.capabilities), sl(c.parent),
    };
    std::string out;
    rad_rust_oai_models_body(&rc, 1, true, append_str_cb, &out);
    return out;
}

/* ================================================================== SSE & streaming */

std::string sse_event(const std::string& json_text) {
    std::string out;
    rad_rust_oai_sse_event(
        reinterpret_cast<const uint8_t*>(json_text.data()), json_text.size(),
        append_str_cb, &out);
    return out;
}

std::string sse_error(const ApiError& e) {
    return sse_event(e.dump());
}

ReplyStream::ReplyStream(const OaiRequest& r, int index, const IReplyParser* parser)
    : reader_(parser ? parser->open() : nullptr), id_(r.id), model_(r.model),
      fingerprint_(r.system_fingerprint), created_(r.created), index_(index) {}

bool ReplyStream::absorb(const ReplyDelta& d) {
    switch (d.kind) {
    case ReplyDelta::Reasoning:
        if (d.text.empty()) return false;
        last_.reasoning += d.text;
        return true;
    case ReplyDelta::Content:
        if (d.text.empty()) return false;
        last_.content += d.text;
        return true;
    case ReplyDelta::CallBegin: {
        ToolCall tc;
        tc.id   = random_id("call_");
        tc.name = d.text;
        last_.tool_calls.push_back(std::move(tc));
        return true;
    }
    case ReplyDelta::CallArgs:
        if (d.text.empty() || d.call >= last_.tool_calls.size()) return false;
        last_.tool_calls[d.call].arguments += d.text;
        return true;
    case ReplyDelta::CallEnd:
        return true;
    }
    return false;
}

std::string ReplyStream::push(std::string_view appended, bool is_final) {
    if (finished_) return std::string();
    std::string out;
    if (!reader_) {
        if (!appended.empty()) {
            ev_.clear();
            ReplyDelta d;
            d.kind = ReplyDelta::Content;
            d.text = std::string(appended);
            ev_.push_back(std::move(d));
            out = emit(ev_);
        }
        finished_ = is_final;
        return out;
    }
    ev_.clear();
    if (!appended.empty()) reader_->feed(appended, &ev_);
    if (is_final) reader_->finish(&ev_);
    out = emit(ev_);
    if (is_final) {
        finished_ = true;
        ParsedMessage m = reader_->message();
        for (size_t i = 0; i < m.tool_calls.size() && i < last_.tool_calls.size(); ++i)
            m.tool_calls[i].id = last_.tool_calls[i].id;
        last_ = std::move(m);
    }
    return out;
}

std::string ReplyStream::error_chunk(const ApiError& e, const TimingsOut& t, const UsageOut& u) {
    return final_chunk(Finish::Error, t, u) + sse_error(e);
}

bool calls_complete(const ParsedMessage& m) {
    std::vector<RadRustStrSlice> names, args;
    names.reserve(m.tool_calls.size());
    args.reserve(m.tool_calls.size());
    for (const auto& tc : m.tool_calls) {
        names.push_back(sl(tc.name));
        args.push_back(sl(tc.arguments));
    }
    return rad_rust_oai_calls_complete(
        m.open_call, names.empty() ? nullptr : names.data(),
        args.empty() ? nullptr : args.data(), m.tool_calls.size());
}

Finish ReplyStream::adjusted_finish(Finish f) const {
    std::vector<RadRustStrSlice> names, args;
    names.reserve(last_.tool_calls.size());
    args.reserve(last_.tool_calls.size());
    for (const auto& tc : last_.tool_calls) {
        names.push_back(sl(tc.name));
        args.push_back(sl(tc.arguments));
    }
    return static_cast<Finish>(rad_rust_oai_adjusted_finish(
        static_cast<int32_t>(f), last_.open_call,
        names.empty() ? nullptr : names.data(),
        args.empty() ? nullptr : args.data(), last_.tool_calls.size()));
}

void ReplyStream::quote(std::string& out, std::string_view s) {
    if (!json_quote_append(out, s)) out += json(std::string(s)).dump();
}

/* ------------------------------------------------------------------ OpenAI's chunks */

void ChatDeltaStream::add_logprobs(const std::string& elems) {
    if (elems.empty()) return;
    if (!lp_.empty()) lp_ += ',';
    lp_ += elems;
}

void ChatDeltaStream::add_token_ids(const int32_t* ids, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!ids_.empty()) ids_ += ',';
        ids_ += std::to_string(ids[i]);
    }
}

void ChatDeltaStream::set_timings(const TimingsOut& t) {
    timings_.clear();
    if (t.valid) timings_ = "\"timings\":" + timings_json(t).dump();
}

std::string ChatDeltaStream::first_chunk() { return std::string(); }

std::string ChatDeltaStream::started() {
    if (head_.empty()) {
        rad_rust_oai_chat_delta_head(sl(id_), sl(model_), sl(fingerprint_), created_, index_,
                                     append_str_cb, &head_);
    }
    std::string out;
    rad_rust_oai_chat_delta_started_with_head(sl(head_), &role_sent_, append_str_cb, &out);
    return out;
}

std::string ChatDeltaStream::emit(const std::vector<ReplyDelta>& ev) {
    if (ev.empty()) return std::string();
    if (head_.empty()) {
        rad_rust_oai_chat_delta_head(sl(id_), sl(model_), sl(fingerprint_), created_, index_,
                                     append_str_cb, &head_);
    }
    std::string out;
    out.reserve(ev.size() * (head_.size() + 128));
    for (const ReplyDelta& d : ev) {
        const size_t n_before = last_.tool_calls.size();
        if (!absorb(d) || d.kind == ReplyDelta::CallEnd) continue;
        const ToolCall* tc = (d.kind == ReplyDelta::CallBegin && !last_.tool_calls.empty())
                                 ? &last_.tool_calls.back()
                                 : nullptr;
        bool clear_lp_ids = false;
        rad_rust_oai_chat_delta_emit_with_head(
            sl(head_), legacy_, &role_sent_, sl(timings_), sl(lp_), sl(ids_), &clear_lp_ids,
            static_cast<uint8_t>(d.kind), d.call, sl(d.text),
            tc ? sl(tc->id) : sl(""), tc ? sl(tc->name) : sl(""),
            n_before, append_str_cb, &out);
        if (clear_lp_ids) {
            lp_.clear();
            ids_.clear();
        }
    }
    return out;
}

std::string ChatDeltaStream::final_chunk(Finish f, const TimingsOut& t, const UsageOut&) {
    std::string out = push(std::string_view(), true);
    if (head_.empty()) {
        rad_rust_oai_chat_delta_head(sl(id_), sl(model_), sl(fingerprint_), created_, index_,
                                     append_str_cb, &head_);
    }
    const Finish a = adjusted_finish(f);
    const char* fr = legacy_ && a == Finish::ToolCalls ? "function_call" : finish_reason_oai(a);
    const RadRustOaiTimings rt = to_rust_timings(t);
    rad_rust_oai_chat_delta_final_with_head(
        sl(head_), &role_sent_, sl(lp_), sl(ids_), sl(fr ? fr : ""), &rt, append_str_cb, &out);
    lp_.clear();
    ids_.clear();
    return out;
}

}  /* namespace server */
}  /* namespace rad */
