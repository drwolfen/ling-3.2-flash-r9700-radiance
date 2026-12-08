/* rad-info -- print what a .rad contains.
 *
 * Container inspection and formatting live in `crates/rad-tools/src/rad_info.rs`; `--plugins`
 * uses the engine's plugin loader here.
 */
#include "iface.h"
#include "tools_rust_ffi.h"

#include <cstdio>
#include <string>

using namespace rad;

namespace {

int print_plugins_cb(const char* home, void*) {
    LoadedPlugins lp;
    if (rad_tools_load_plugins(home ? home : "", rad_hierarchy_from_env(), "", "", &lp) < 0)
        return 1;
    const Registry& reg = rad_tools_registry();
    std::printf("plugins on %s\n", home ? home : "");
    for (const Plugin& p : reg.plugins()) {
        std::string what;
        if (p.kind == RAD_PLUGIN_KERNEL) {
            what = fmt("kernels       %4d kernel(s), %3d schema(s), built for %s%s%s", p.n_kernels,
                       p.n_schemas, p.build_target.empty() ? "anything" : p.build_target.c_str(),
                       p.reference ? ", a reference implementation" : "",
                       p.device_code_absent ? ", no device code for this card" : "");
        } else if (p.kind == RAD_PLUGIN_ARCH) {
            std::string claims;
            for (const Plugin::ArchClaim& c : p.arch_claims) {
                if (!claims.empty()) claims += ", ";
                claims += c.arch_id + " @ " + (c.quant.empty() ? "(unquantised)" : c.quant);
            }
            what = "architecture  " + claims;
        } else {
            std::string names;
            for (const auto& q : reg.quantizers())
                if (q.plugin == p.name && q.info)
                    names += (names.empty() ? "" : " ") + std::string(q.info->name);
            what = "quantizers    " + names;
        }
        std::printf("  %2d %-16s %-8s %s\n     %s\n", p.order, p.name.c_str(), p.version.c_str(),
                    what.c_str(), p.path.c_str());
    }
    return 0;
}

void err_log_cb(const char* msg, void*) {
    if (msg && msg[0]) RAD_ERR("%s", msg);
}

}  /* namespace */

int main(int argc, char** argv) {
    const std::string home = rad_home();
    return rad_rust_info_main(argc, argv, home.c_str(), print_plugins_cb, err_log_cb, nullptr);
}
