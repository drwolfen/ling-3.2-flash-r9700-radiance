/* text_split.cpp -- sentence and clause units of text that arrives in pieces (text_split.h). */
#include "text_split.h"
#include "server/server_rust_ffi.h"

namespace rad {
namespace server {

std::vector<std::string> take_text_units(std::string* pending, TextSplit mode, bool final) {
    std::vector<std::string> out;
    if (!pending) return out;
    auto cb = [](void* ctx, const uint8_t* p, size_t n) {
        static_cast<std::vector<std::string>*>(ctx)->emplace_back(
            reinterpret_cast<const char*>(p), n);
    };
    const size_t consumed = rad_rust_text_split_take(
        reinterpret_cast<const uint8_t*>(pending->data()),
        pending->size(),
        static_cast<int32_t>(mode),
        final,
        cb,
        &out);
    if (consumed >= pending->size()) {
        pending->clear();
    } else if (consumed > 0) {
        pending->erase(0, consumed);
    }
    return out;
}

}  /* namespace server */
}  /* namespace rad */
