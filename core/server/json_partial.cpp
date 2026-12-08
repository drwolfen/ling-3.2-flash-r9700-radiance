#include "json_partial.h"
#include "server/server_rust_ffi.h"

namespace rad {
namespace server {


bool json_complete(std::string_view s) {
    return rad_rust_json_complete(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

size_t utf8_trunc(std::string_view s) {
    return rad_rust_utf8_trunc(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

size_t json_stable_prefix(std::string_view s) {
    return rad_rust_json_stable_prefix(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

bool json_quote_append(std::string& out, std::string_view s) {
    auto cb = [](void* ctx, const uint8_t* p, size_t n) {
        static_cast<std::string*>(ctx)->append(reinterpret_cast<const char*>(p), n);
    };
    return rad_rust_json_quote_append(
        reinterpret_cast<const uint8_t*>(s.data()), s.size(), cb, &out);
}

}  /* namespace server */
}  /* namespace rad */
