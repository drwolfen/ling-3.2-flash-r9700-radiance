#include "text/chatparse.h"
#include "text/chatfmt.h"
#include "text/text_rust_ffi.h"

/* Bind time only: the schema resolution that decides which arguments are strings. The grammar
 * generator uses the same function, so parser and grammar agree on every type. Nothing from
 * vendor/ runs while a reply is read. */
#include "llama/common/json-schema-to-grammar.h"

#include "util/json.h"

#include <set>
#include <string>
#include <vector>

namespace rad {

static_assert(sizeof(ReplyHeld) == sizeof(RadRustReplyHeld), "ReplyHeld layout mismatch");

namespace {

inline RadRustStr to_rstr(std::string_view s) {
    return { reinterpret_cast<const uint8_t*>(s.data()), s.size() };
}

inline std::string from_rstr(RadRustStr s) {
    return (s.ptr && s.len) ? std::string(reinterpret_cast<const char*>(s.ptr), s.len)
                            : std::string();
}

void assign_err_str(void* ctx, const uint8_t* ptr, size_t len) {
    if (ctx && ptr && len) {
        static_cast<std::string*>(ctx)->assign(reinterpret_cast<const char*>(ptr), len);
    }
}

void emit_reply_event(void* ctx, uint8_t kind, uint32_t call, const uint8_t* ptr, size_t len) {
    auto* out = static_cast<std::vector<ReplyEvent>*>(ctx);
    if (!out) return;
    const auto k = static_cast<ReplyEvent::Kind>(kind);
    const std::string_view sv(reinterpret_cast<const char*>(ptr), len);
    if ((k == ReplyEvent::Reasoning || k == ReplyEvent::Content || k == ReplyEvent::CallArgs) &&
        !out->empty() && out->back().kind == k && out->back().call == call) {
        out->back().text.append(sv);
        return;
    }
    ReplyEvent e;
    e.kind = k;
    e.call = call;
    e.text.assign(sv);
    out->push_back(std::move(e));
}

bool json_accept_cb(const uint8_t* ptr, size_t len) {
    return Json::accept(std::string_view(reinterpret_cast<const char*>(ptr), len));
}

struct ToolStorage {
    struct OwnedTool {
        std::string name;
        std::vector<std::string> param_names;
        std::vector<bool>        param_typed;
        std::vector<std::string> arms;
        std::vector<RadRustChatParam> c_params;
        std::vector<RadRustStr>       c_arms;
        bool has_props = false;
        bool has_required = false;
    };
    std::vector<OwnedTool> owned;
    std::vector<RadRustChatTool> c_tools;

    void finalize() {
        c_tools.clear();
        c_tools.reserve(owned.size());
        for (OwnedTool& t : owned) {
            t.c_params.clear();
            t.c_params.reserve(t.param_names.size());
            for (size_t i = 0; i < t.param_names.size(); ++i) {
                t.c_params.push_back({ to_rstr(t.param_names[i]), t.param_typed[i] });
            }
            t.c_arms.clear();
            t.c_arms.reserve(t.arms.size());
            for (const std::string& a : t.arms) {
                t.c_arms.push_back(to_rstr(a));
            }
            c_tools.push_back({
                to_rstr(t.name),
                t.c_params.empty() ? nullptr : t.c_params.data(),
                t.c_params.size(),
                t.c_arms.empty() ? nullptr : t.c_arms.data(),
                t.c_arms.size(),
                t.has_props,
                t.has_required,
            });
        }
    }
};

}  /* namespace */

/* ================================================================== ReplyFormat */

struct ReplyFormat::Impl {
    ChatFormat          f;
    RadRustReplyFormat* rust = nullptr;
    ~Impl() {
        if (rust) rad_rust_reply_format_free(rust);
    }
};

ReplyFormat::ReplyFormat() : impl_(std::make_unique<Impl>()) {}
ReplyFormat::~ReplyFormat() = default;
const ChatFormat& ReplyFormat::format() const { return impl_->f; }

int ReplyFormat::compile(const ChatFormat& f, std::shared_ptr<const ReplyFormat>* out,
                         std::string* why) {
    const int st = chat_format_check(f, why);
    if (st < 0) return st;

    std::vector<RadRustStr> breaks;
    breaks.reserve(f.reasoning_breaks.size());
    for (const std::string& s : f.reasoning_breaks) breaks.push_back(to_rstr(s));

    const RadRustChatFormat rf{
        to_rstr(f.reasoning_open),
        to_rstr(f.reasoning_close),
        breaks.empty() ? nullptr : breaks.data(),
        breaks.size(),
        static_cast<uint32_t>(f.reasoning_in_prompt),
        f.reasoning_anywhere,
        to_rstr(f.content_open),
        to_rstr(f.content_close),
        to_rstr(f.message_open),
        to_rstr(f.section_open),
        to_rstr(f.section_close),
        to_rstr(f.call_separator),
        to_rstr(f.call_open),
        to_rstr(f.call_close),
        to_rstr(f.name_prefix),
        to_rstr(f.name_suffix),
        to_rstr(f.call_end),
        static_cast<uint32_t>(f.args_form),
        to_rstr(f.object_string_open),
        to_rstr(f.object_string_close),
        f.object_bare_keys,
        to_rstr(f.object_args_key),
        to_rstr(f.arg_prefix),
        to_rstr(f.arg_name_suffix),
        to_rstr(f.arg_value_prefix),
        to_rstr(f.arg_json_value_prefix),
        to_rstr(f.arg_value_suffix),
        static_cast<uint32_t>(f.string_value),
        static_cast<uint32_t>(f.other_value),
        f.value_newlines,
    };

    std::shared_ptr<ReplyFormat> r(new ReplyFormat());
    r->impl_->f = f;
    r->impl_->rust = rad_rust_reply_format_compile(&rf);
    *out = std::move(r);
    return RAD_OK;
}

/* ================================================================== ReplyParser */

struct ReplyParser::Impl {
    std::shared_ptr<const ReplyFormat> fmt;
    RadRustReplyParser*                rust = nullptr;
    ~Impl() {
        if (rust) rad_rust_reply_parser_free(rust);
    }
};

ReplyParser::ReplyParser() : impl_(std::make_unique<Impl>()) {}
ReplyParser::~ReplyParser() = default;
const ChatFormat& ReplyParser::format() const { return impl_->fmt->format(); }

size_t ReplyParser::hold_bound() const {
    return rad_rust_reply_parser_hold_bound(impl_->rust);
}

ReasoningMarkers ReplyParser::reasoning() const {
    const RadRustReasoningMarkers rm = rad_rust_reply_parser_reasoning(impl_->rust);
    ReasoningMarkers out;
    out.open = from_rstr(rm.open);
    out.close = from_rstr(rm.close);
    out.frame = from_rstr(rm.frame);
    out.starts_open = rm.starts_open;
    return out;
}

int ReplyParser::create(std::shared_ptr<const ReplyFormat> fmt, const ReplyOptions& opt,
                        std::shared_ptr<const ReplyParser>* out, std::string* why) {
    std::string dummy;
    if (!why) why = &dummy;
    if (!fmt) {
        *why = "no reply format";
        return RAD_E_INVAL;
    }

    const ChatFormat& f = fmt->format();
    const bool want_calls = opt.tools && opt.tools->is_array() && !opt.tools->empty();
    if (want_calls && !f.has_tools()) {
        *why = "this model's reply format has no tool calls";
        return RAD_E_UNSUPPORTED;
    }

    ToolStorage ts;
    if (want_calls) {
        for (const auto& tool : *opt.tools) {
            if (!chat_function_tool(tool)) continue;
            try {
                const auto& func = tool.at("function");
                ToolStorage::OwnedTool t;
                t.name = func.at("name").get<std::string>();
                if (!f.harmony()) {
                    auto params = func.contains("parameters") ? func.at("parameters") : Json::object();
                    const auto properties = params.contains("properties") ? params.at("properties")
                                                                         : Json::object();
                    std::set<std::string> required;
                    if (params.contains("required")) params.at("required").get_to(required);
                    common_schema_info info;
                    info.resolve_refs(params);
                    std::vector<std::string> optional;
                    for (const auto& [pname, pschema] : properties.items()) {
                        if (!required.count(pname) && info.unsatisfiable(pschema)) continue;
                        const bool typed = f.other_value == ChatValue::Json &&
                                           !info.resolves_to_string(pschema);
                        t.has_props = true;
                        if (required.count(pname)) {
                            t.has_required = true;
                            t.arms.push_back(pname);
                        } else {
                            optional.push_back(pname);
                        }
                        t.param_names.push_back(pname);
                        t.param_typed.push_back(typed);
                    }
                    t.arms.insert(t.arms.end(), optional.begin(), optional.end());
                }
                ts.owned.push_back(std::move(t));
            } catch (const std::exception& e) {
                *why = std::string("a tool definition could not be read: ") + e.what();
                return RAD_E_INVAL;
            }
        }
        ts.finalize();
    }

    std::vector<RadRustStr> terms;
    for (const std::string& t : opt.terminators) {
        if (!t.empty()) terms.push_back(to_rstr(t));
    }

    const RadRustReplyOptions ro{
        to_rstr(opt.generation_prompt),
        opt.extract_reasoning,
        want_calls,
        opt.parallel_tool_calls,
        opt.response_format,
        terms.empty() ? nullptr : terms.data(),
        terms.size(),
        ts.c_tools.empty() ? nullptr : ts.c_tools.data(),
        ts.c_tools.size(),
        json_accept_cb,
    };

    RadRustReplyParser* raw = nullptr;
    std::string err;
    const int32_t rc = rad_rust_reply_parser_create(
        fmt->impl().rust, &ro, &raw, assign_err_str, &err);
    if (rc != RAD_OK) {
        *why = std::move(err);
        return (int)rc;
    }

    std::shared_ptr<ReplyParser> r(new ReplyParser());
    r->impl_->fmt = std::move(fmt);
    r->impl_->rust = raw;
    *out = std::move(r);
    return RAD_OK;
}

/* ================================================================== ReplyStream */

struct ReplyStream::Impl {
    RadRustReplyStream*  rust = nullptr;
    mutable ReplyMessage msg_cache;
    mutable bool         msg_dirty = true;
    ~Impl() {
        if (rust) rad_rust_reply_stream_free(rust);
    }

    void sync_msg() const {
        if (!msg_dirty) return;
        msg_cache.content = from_rstr(rad_rust_reply_stream_message_content(rust));
        msg_cache.reasoning = from_rstr(rad_rust_reply_stream_message_reasoning(rust));
        const size_t n = rad_rust_reply_stream_call_count(rust);
        msg_cache.calls.resize(n);
        for (size_t i = 0; i < n; ++i) {
            RadRustStr nm{}, args{}, ch{};
            bool closed = false;
            size_t at = 0, cat = 0;
            rad_rust_reply_stream_call_at(rust, i, &nm, &args, &closed, &at, &cat, &ch);
            msg_cache.calls[i].name = from_rstr(nm);
            msg_cache.calls[i].arguments = from_rstr(args);
            msg_cache.calls[i].closed = closed;
            msg_cache.calls[i].at = at;
            msg_cache.calls[i].content_at = cat;
            msg_cache.calls[i].content_held = from_rstr(ch);
        }
        msg_dirty = false;
    }
};

ReplyStream::ReplyStream() = default;
ReplyStream::~ReplyStream() = default;

std::unique_ptr<ReplyStream> ReplyParser::open() const {
    std::unique_ptr<ReplyStream> s(new ReplyStream());
    s->impl_ = std::make_unique<ReplyStream::Impl>();
    s->impl_->rust = rad_rust_reply_stream_open(impl_->rust);
    return s;
}

void ReplyStream::feed(std::string_view bytes, std::vector<ReplyEvent>* out) {
    impl_->msg_dirty = true;
    rad_rust_reply_stream_feed(
        impl_->rust, reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(),
        out ? emit_reply_event : nullptr, out);
}

void ReplyStream::finish(std::vector<ReplyEvent>* out) {
    impl_->msg_dirty = true;
    rad_rust_reply_stream_finish(impl_->rust, out ? emit_reply_event : nullptr, out);
}

const ReplyMessage& ReplyStream::message() const {
    impl_->sync_msg();
    return impl_->msg_cache;
}

std::string ReplyStream::content_with_open_call(std::string_view reply) const {
    std::string out;
    rad_rust_reply_stream_content_with_open_call(
        impl_->rust, reinterpret_cast<const uint8_t*>(reply.data()), reply.size(),
        assign_err_str, &out);
    return out;
}

bool ReplyStream::strict() const {
    return rad_rust_reply_stream_strict(impl_->rust);
}

size_t ReplyStream::reread() const {
    return rad_rust_reply_stream_reread(impl_->rust);
}

ReplyHeld ReplyStream::held() const {
    const RadRustReplyHeld h = rad_rust_reply_stream_held(impl_->rust);
    return { h.delimiter, h.space, h.structure };
}

ReplyMessage reply_parse(const ReplyParser& p, std::string_view text, bool* strict) {
    std::unique_ptr<ReplyStream> s = p.open();
    s->feed(text, nullptr);
    s->finish(nullptr);
    if (strict) *strict = s->strict();
    return s->message();
}

}  /* namespace rad */
