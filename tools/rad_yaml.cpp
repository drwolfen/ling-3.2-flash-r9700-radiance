/* rad-yaml -- a radiance command line written as the YAML file `radiance --config` reads. */
#include "rad_core.h"
#include "fleet/config.h"
#include "tools_rust_ffi.h"

#include <string>

namespace {

struct YamlCtx {
    rad::Config flags;
    rad::fleet::FleetConfig fc;
};

int parse_flags_cb(void* ctx, int argc, const char* const* argv) {
    auto* c = static_cast<YamlCtx*>(ctx);
    return rad::config_parse(argc, const_cast<char**>(argv), &c->flags);
}

void yaml_from_args_cb(void*, int argc, const char* const* argv, RadRustToolBytesCb on_bytes,
                       void* out_ctx) {
    const std::string y = rad::fleet::yaml_from_args(argc, const_cast<char**>(argv));
    on_bytes(out_ctx, reinterpret_cast<const uint8_t*>(y.data()), y.size());
}

int fleet_parse_cb(void* ctx, const uint8_t* ptr, size_t len) {
    auto* c = static_cast<YamlCtx*>(ctx);
    const std::string y(reinterpret_cast<const char*>(ptr), len);
    return rad::fleet::parse(y, "rad-yaml output", &c->fc);
}

}  /* namespace */

int main(int argc, char** argv) {
    YamlCtx ctx;
    return rad_rust_yaml_main(argc, argv, parse_flags_cb, yaml_from_args_cb, fleet_parse_cb, &ctx);
}
