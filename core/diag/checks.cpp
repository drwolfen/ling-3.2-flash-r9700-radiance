/* checks.cpp -- diagnostic checks and text helpers backed by rad-diag (diag.h). */
#include "diag/diag.h"
#include "diag/diag_rust_ffi.h"

namespace rad {
namespace diag {

namespace {

RadRustDiagStr to_rstr(const std::string& s) {
    return { reinterpret_cast<const uint8_t*>(s.data()), s.size() };
}

std::string from_rstr(RadRustDiagStr s) {
    return (s.ptr && s.len) ? std::string(reinterpret_cast<const char*>(s.ptr), s.len)
                            : std::string();
}

struct FactsC {
    std::vector<std::vector<RadRustDiagPciHop>> hops;
    std::vector<std::vector<RadRustDiagStr>>    dpms;
    std::vector<RadRustDiagCardFacts>           cards;
    RadRustDiagFacts                            view{};
};

FactsC marshal_facts(const Facts& f) {
    FactsC out;
    out.hops.resize(f.cards.size());
    out.dpms.resize(f.cards.size());
    out.cards.reserve(f.cards.size());
    for (size_t i = 0; i < f.cards.size(); ++i) {
        const CardFacts& c = f.cards[i];
        out.hops[i].reserve(c.chain.size());
        for (const PciHop& h : c.chain) {
            out.hops[i].push_back({
                to_rstr(h.bdf), to_rstr(h.cur_speed), to_rstr(h.max_speed),
                h.cur_width, h.max_width });
        }
        out.dpms[i].reserve(c.dpm_pcie.size());
        for (const std::string& s : c.dpm_pcie) out.dpms[i].push_back(to_rstr(s));
        out.cards.push_back({
            to_rstr(c.bdf), to_rstr(c.vendor), to_rstr(c.pci_device), to_rstr(c.driver),
            to_rstr(c.drm), to_rstr(c.gfx), c.simd, c.numa_node, c.vram_total, c.vram_visible,
            c.busy_percent, to_rstr(c.runtime_status), to_rstr(c.runtime_control),
            to_rstr(c.iommu_type), out.hops[i].data(), out.hops[i].size(),
            out.dpms[i].data(), out.dpms[i].size(), c.dpm_pcie_cur, to_rstr(c.sclk),
            to_rstr(c.mclk), c.power_cap_uw, c.power_cap_default_uw, c.power_cap_max_uw,
            to_rstr(c.vddgfx_offset), c.integrated, to_rstr(c.name), c.rank, c.device,
            to_rstr(c.dma) });
    }
    const HostFacts& h = f.host;
    out.view.host = {
        to_rstr(h.cpu_model), h.cores, h.threads, h.mem_total, h.mem_available, h.swap_total,
        h.swap_free, to_rstr(h.kernel), to_rstr(h.distro), to_rstr(h.container),
        h.cgroup_mem_limit, h.memlock_soft, to_rstr(h.thp_enabled), to_rstr(h.thp_defrag),
        to_rstr(h.thp_shmem), to_rstr(h.iommu), to_rstr(h.iommu_why), to_rstr(h.cmdline),
        h.ttm_pages_limit, h.page_size, h.cwsr_enable, to_rstr(h.io_uring),
        to_rstr(h.cpu_governor), to_rstr(h.cpu_epp), to_rstr(h.cpu_driver),
        to_rstr(h.runtime), to_rstr(h.media) };
    out.view.cards = out.cards.data();
    out.view.cards_len = out.cards.size();
    return out;
}

void collect_findings(void* ctx, const RadRustDiagFinding* ptr, size_t len) {
    auto* out = static_cast<std::vector<Finding>*>(ctx);
    out->reserve(len);
    for (size_t i = 0; i < len; ++i) {
        Finding x;
        x.level = static_cast<Finding::Level>(ptr[i].level);
        x.id    = from_rstr(ptr[i].id);
        x.what  = from_rstr(ptr[i].what);
        x.why   = from_rstr(ptr[i].why);
        x.fix   = from_rstr(ptr[i].fix);
        out->push_back(std::move(x));
    }
}

template <typename Fn>
std::string fetch_c_text(Fn&& fn) {
    char buf[128];
    const size_t n = fn(buf, sizeof buf);
    if (n < sizeof buf) return std::string(buf, n);
    std::string out(n, '\0');
    fn(out.data(), out.size() + 1);
    return out;
}

}  /* namespace */

std::vector<Finding> incompatible(const Facts& f) {
    const FactsC fc = marshal_facts(f);
    std::vector<Finding> out;
    rad_rust_diag_incompatible(&fc.view, collect_findings, &out);
    return out;
}

std::vector<std::string> unsupported_banner() {
    std::vector<std::string> out;
    auto cb = [](void* ctx, const RadRustDiagStr* lines, size_t len) {
        auto* dst = static_cast<std::vector<std::string>*>(ctx);
        dst->reserve(len);
        for (size_t i = 0; i < len; ++i) dst->push_back(from_rstr(lines[i]));
    };
    rad_rust_diag_unsupported_banner(cb, &out);
    return out;
}

std::vector<Finding> check(const Facts& f, const RunFacts& r) {
    const FactsC fc = marshal_facts(f);
    std::vector<RadRustDiagStr> ignored;
    ignored.reserve(r.ignored.size());
    for (const std::string& s : r.ignored) ignored.push_back(to_rstr(s));
    std::vector<RadRustDiagStr> env;
    env.reserve(r.environment.size());
    for (const std::string& s : r.environment) env.push_back(to_rstr(s));
    const RadRustDiagRunFacts rc = {
        to_rstr(r.version), r.device_build, r.tp, r.host_backend, r.failed, r.p2p,
        r.p2p_forced_off, to_rstr(r.p2p_blocked), ignored.data(), ignored.size(),
        r.tp_wire_lossy, r.tp_wire_min_kb, r.prefix_cache, to_rstr(r.prefix_cache_off_why),
        r.host_pool_mib, r.pinned_bytes, r.host_weight_bytes, r.file_weight_bytes,
        r.locked_bytes, to_rstr(r.ngram_placement), r.reference_kernels, r.profile_ops,
        r.deterministic, r.unsupported, r.all_options, env.data(), env.size() };
    std::vector<Finding> out;
    rad_rust_diag_check(&fc.view, &rc, collect_findings, &out);
    return out;
}

std::string link_text(const std::string& speed, int width) {
    return fetch_c_text([&](char* buf, size_t cap) {
        return rad_rust_diag_link_text(to_rstr(speed), width, buf, cap);
    });
}

std::string watts_text(int64_t uw) {
    return fetch_c_text([&](char* buf, size_t cap) {
        return rad_rust_diag_watts_text(uw, buf, cap);
    });
}

double link_gts(const std::string& speed) {
    return rad_rust_diag_link_gts(speed.c_str());
}

}  /* namespace diag */
}  /* namespace rad */
