#pragma once
#include "vision_tag.h"
#include "server/http.h"
#include "server/oai.h"
#include "util/json.h"
#include <cstdint>
#include <cstring>
#include <optional>
#ifdef RAD_HAVE_OPENSSL_CRYPTO
#include <openssl/sha.h>
#endif
#include <string>

namespace rad::ds41vision {
// Self-contained FIPS 180-4 SHA-256 used directly in tests and as fallback when OpenSSL::Crypto is absent.
inline void sha256_bytes(const uint8_t* data, size_t len, uint8_t out[32]) noexcept {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    auto ror = [](uint32_t x, unsigned n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto compress = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    uint8_t tail[64];
    size_t pos = 0;
    while (len - pos >= 64) {
        compress(data + pos);
        pos += 64;
    }
    const size_t rem = len - pos;
    std::memset(tail, 0, sizeof(tail));
    if (rem > 0) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    if (rem >= 56) {
        compress(tail);
        std::memset(tail, 0, sizeof(tail));
    }
    const uint64_t bits = static_cast<uint64_t>(len) * 8ull;
    for (int i = 0; i < 8; ++i) tail[56 + i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xffu);
    compress(tail);
    for (int i = 0; i < 8; ++i) {
        out[i * 4]     = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xffu);
    }
}

// A tool conversation normally echoes the server's random call ID in
// both the assistant call and the following tool result. Keep the first
// completed exchange stable as more turns are appended. Never use a short
// sequential id (such as call_0), prompt similarity or an IP alone.
inline std::string conversation(const Json& body) {
    auto messages = body.find("messages");
    if (messages == body.end() || !messages->is_array()) return {};
    auto str = [](const Json& obj, const char* field) -> std::string {
        if (!obj.is_object()) return {};
        auto i = obj.find(field);
        if (i == obj.end() || !i->is_string()) return {};
        return i->get<std::string>();
    };
    std::string id, call;
    auto inspect = [&](const Json& j) {
        auto v = str(j, "id");
        auto prefix = v.starts_with("call_") ? 5u : v.starts_with("toolu_") ? 6u : 0u;
        if (!prefix || v.size() < prefix + 24 || v.size() > 160) return;
        if (v.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-", prefix)
            != std::string::npos) return;
        id = std::move(v);
        call = j.dump();
    };
    for (const auto& msg : *messages) {
        if (!msg.is_object()) continue;
        const auto role = str(msg, "role");
        if (!id.empty() && role == "tool" && str(msg, "tool_call_id") == id) return call;
        auto calls = msg.find("tool_calls");
        if (role == "assistant" && calls != msg.end() && calls->is_array())
            for (const auto& j : *calls) if (id.empty()) inspect(j);
        auto blocks = msg.find("content");
        if (blocks == msg.end() || !blocks->is_array()) continue;
        for (const auto& j : *blocks) {
            if (id.empty() && role == "assistant" && str(j, "type") == "tool_use") inspect(j);
            if (!id.empty() && role == "user" && str(j, "type") == "tool_result" &&
                str(j, "tool_use_id") == id) return call;
        }
    }
    return {};
}

inline std::optional<Scope> identity(const server::HttpRequest& req) noexcept {
    if (req.raw_peer.empty() || req.peer.empty() || req.body.empty()) return {};
    try {
        // Use original, untruncated identity fields. Log labels are sanitized and can collide.
        bool over = false, deep = false;
        const Json body = server::parse_json_bounded(req.body, 0, &over, &deep);
        if (over || deep || !body.is_object()) return {};
        std::string input;
        auto put = [&](const std::string& value) {
            const uint64_t n = value.size();
            input.append(reinterpret_cast<const char*>(&n), sizeof(n));
            input += value;
        };
        auto field = [&](const Json& obj, const char* key) -> bool {
            auto it = obj.find(key);
            put(it == obj.end() ? "" : it->dump());
            return it != obj.end() && it->is_string() && !it->get<std::string>().empty();
        };
        put(req.raw_peer.substr(0, req.raw_peer.rfind(':')));
        put(req.peer.substr(0, req.peer.rfind(':')));
        put(req.path);
        for (const char* key : {"Host", "Origin", "Authorization", "X-Api-Key", "Cookie",
                                "X-Forwarded-For", "X-Real-IP", "X-Forwarded-User", "X-User-Id",
                                "X-Auth-Request-User", "OpenAI-Organization", "OpenAI-Project",
                                "X-Tenant-Id", "User-Agent"}) {
            const auto it = req.headers.find(key);
            put(it == req.headers.end() ? "" : it->second);
        }
        field(body, "model");
        field(body, "user");
        field(body, "safety_identifier");
        const bool session = field(body, "session_id");
        auto meta = body.find("metadata");
        bool user_session = false;
        if (meta != body.end() && meta->is_object()) user_session = field(*meta, "user_id");
        else put("");
        bool labeled = session || user_session;
        if (meta != body.end() && meta->is_object()) labeled |= field(*meta, "session_id");
        else put("");
        for (const char* name : {"X-Session-Id", "X-Conversation-Id", "X-Claude-Code-Session-Id"}) {
            const auto h = req.headers.find(name);
            put(h == req.headers.end() ? "" : h->second);
            labeled |= h != req.headers.end() && !h->second.empty();
        }
        if (labeled) {
            put("session");
        } else if (auto call = conversation(body); !call.empty()) {
            put("tool-history");
            put(call);
        } else {
            if (!socket_id) return {};
            put("connection");
            put(std::to_string(socket_id));
        }
#ifdef RAD_HAVE_VISION_DIGEST
        Scope digest{};
#ifdef RAD_HAVE_OPENSSL_CRYPTO
        if (!SHA256(reinterpret_cast<const unsigned char*>(input.data()), input.size(),
                    digest.data())) return {};
#else
        sha256_bytes(reinterpret_cast<const uint8_t*>(input.data()), input.size(), digest.data());
#endif
        return digest;
#else
        return {};
#endif
    } catch (...) { return {}; }
}

// Tag only media submitted by the HTTP handler. No request reference or raw
// authorization field travels to the engine.
inline void mark(mm::PromptMedia& media, const server::HttpRequest& req) noexcept {
    if (!budget() || media.items.empty()) return;
    bool reusable = false;
    for (const auto& p : media.items) {
        if (!p.item || p.item->kind != mm::Kind::Image) continue;
        if ((!p.item->types.empty() && p.item->patch_dim == 592) ||
            (p.item->types.empty() && p.item->n_seg == 1 && p.item->patch_dim > 0)) {
            reusable = true;
            break;
        }
    }
    if (!reusable) return;
    if (auto s = identity(req)) {
        try {
            for (auto& p : media.items) attach(p.item, *s);
        } catch (...) { /* Optional reuse never blocks ordinary admission. */ }
    }
}
}
