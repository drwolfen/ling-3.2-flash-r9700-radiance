/* sysinfo.cpp -- the machine, as /proc and /sys describe it, backed by rad-diag (diag.h). */
#include "diag/diag.h"
#include "diag/diag_rust_ffi.h"

#include <algorithm>
#include <cstring>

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

void fill_facts(void* ctx, const RadRustDiagFacts* src) {
    Facts* f = static_cast<Facts*>(ctx);
    const RadRustDiagHostFacts& h = src->host;
    f->host.cpu_model        = from_rstr(h.cpu_model);
    f->host.cores            = h.cores;
    f->host.threads          = h.threads;
    f->host.mem_total        = h.mem_total;
    f->host.mem_available    = h.mem_available;
    f->host.swap_total       = h.swap_total;
    f->host.swap_free        = h.swap_free;
    f->host.kernel           = from_rstr(h.kernel);
    f->host.distro           = from_rstr(h.distro);
    f->host.container        = from_rstr(h.container);
    f->host.cgroup_mem_limit = h.cgroup_mem_limit;
    f->host.memlock_soft     = h.memlock_soft;
    f->host.thp_enabled      = from_rstr(h.thp_enabled);
    f->host.thp_defrag       = from_rstr(h.thp_defrag);
    f->host.thp_shmem        = from_rstr(h.thp_shmem);
    f->host.iommu            = from_rstr(h.iommu);
    f->host.iommu_why        = from_rstr(h.iommu_why);
    f->host.cmdline          = from_rstr(h.cmdline);
    f->host.ttm_pages_limit  = h.ttm_pages_limit;
    f->host.page_size        = h.page_size;
    f->host.cwsr_enable      = h.cwsr_enable;
    f->host.io_uring         = from_rstr(h.io_uring);
    f->host.cpu_governor     = from_rstr(h.cpu_governor);
    f->host.cpu_epp          = from_rstr(h.cpu_epp);
    f->host.cpu_driver       = from_rstr(h.cpu_driver);
    f->host.runtime          = from_rstr(h.runtime);
    f->host.media            = from_rstr(h.media);

    f->cards.reserve(src->cards_len);
    for (size_t i = 0; i < src->cards_len; ++i) {
        const RadRustDiagCardFacts& c = src->cards[i];
        CardFacts dst;
        dst.bdf                  = from_rstr(c.bdf);
        dst.vendor               = from_rstr(c.vendor);
        dst.pci_device           = from_rstr(c.pci_device);
        dst.driver               = from_rstr(c.driver);
        dst.drm                  = from_rstr(c.drm);
        dst.gfx                  = from_rstr(c.gfx);
        dst.simd                 = c.simd;
        dst.numa_node            = c.numa_node;
        dst.vram_total           = c.vram_total;
        dst.vram_visible         = c.vram_visible;
        dst.busy_percent         = c.busy_percent;
        dst.runtime_status       = from_rstr(c.runtime_status);
        dst.runtime_control      = from_rstr(c.runtime_control);
        dst.iommu_type           = from_rstr(c.iommu_type);
        dst.chain.reserve(c.chain_len);
        for (size_t j = 0; j < c.chain_len; ++j) {
            dst.chain.push_back({
                from_rstr(c.chain[j].bdf), from_rstr(c.chain[j].cur_speed),
                from_rstr(c.chain[j].max_speed), c.chain[j].cur_width, c.chain[j].max_width });
        }
        dst.dpm_pcie.reserve(c.dpm_pcie_len);
        for (size_t j = 0; j < c.dpm_pcie_len; ++j) dst.dpm_pcie.push_back(from_rstr(c.dpm_pcie[j]));
        dst.dpm_pcie_cur         = c.dpm_pcie_cur;
        dst.sclk                 = from_rstr(c.sclk);
        dst.mclk                 = from_rstr(c.mclk);
        dst.power_cap_uw         = c.power_cap_uw;
        dst.power_cap_default_uw = c.power_cap_default_uw;
        dst.power_cap_max_uw     = c.power_cap_max_uw;
        dst.vddgfx_offset        = from_rstr(c.vddgfx_offset);
        dst.integrated           = c.integrated;
        dst.name                 = from_rstr(c.name);
        dst.rank                 = c.rank;
        dst.device               = c.device;
        dst.dma                  = from_rstr(c.dma);
        f->cards.push_back(std::move(dst));
    }
}

}  /* namespace */

Facts collect(const std::string& root, const std::vector<std::string>* managed) {
    Facts f;
    std::vector<RadRustDiagStr> mstrs;
    ptrdiff_t mlen = -1;
    if (managed) {
        mstrs.reserve(managed->size());
        for (const std::string& s : *managed) mstrs.push_back(to_rstr(s));
        mlen = static_cast<ptrdiff_t>(mstrs.size());
    }
    rad_rust_diag_collect(to_rstr(root), mstrs.data(), mlen, fill_facts, &f);
    return f;
}

std::vector<CardSample> sample_cards(const std::string& root, const std::vector<std::string>& bdfs) {
    std::vector<RadRustDiagStr> r_bdfs;
    r_bdfs.reserve(bdfs.size());
    for (const std::string& b : bdfs) r_bdfs.push_back(to_rstr(b));
    std::vector<CardSample> out;
    auto cb = [](void* ctx, const RadRustDiagCardSample* ptr, size_t len) {
        auto* dst = static_cast<std::vector<CardSample>*>(ctx);
        dst->reserve(len);
        for (size_t i = 0; i < len; ++i) {
            CardSample c;
            c.bdf          = from_rstr(ptr[i].bdf);
            c.edge_mc      = ptr[i].edge_mc;
            c.junction_mc  = ptr[i].junction_mc;
            c.mem_mc       = ptr[i].mem_mc;
            c.power_uw     = ptr[i].power_uw;
            c.perf_level   = from_rstr(ptr[i].perf_level);
            c.sclk_cur     = from_rstr(ptr[i].sclk_cur);
            c.mclk_cur     = from_rstr(ptr[i].mclk_cur);
            c.busy_percent = ptr[i].busy_percent;
            dst->push_back(std::move(c));
        }
    };
    rad_rust_diag_sample_cards(to_rstr(root), r_bdfs.data(), r_bdfs.size(), cb, &out);
    return out;
}

void probe_process(HostFacts* h) {
    if (!h) return;
    auto cb = [](void* ctx, int64_t memlock_soft, RadRustDiagStr io_uring) {
        HostFacts* dst = static_cast<HostFacts*>(ctx);
        if (memlock_soft != -1) dst->memlock_soft = memlock_soft;
        if (io_uring.ptr && io_uring.len) dst->io_uring = from_rstr(io_uring);
    };
    rad_rust_diag_probe_process(cb, h);
}

std::vector<std::string> env_names(char* const* env, const char* prefix) {
    std::vector<std::string> out;
    const size_t n = std::strlen(prefix);
    for (char* const* e = env; e && *e; ++e) {
        if (std::strncmp(*e, prefix, n) != 0) continue;
        const char* eq = std::strchr(*e, '=');
        out.emplace_back(*e, eq ? (size_t)(eq - *e) : std::strlen(*e));
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  /* namespace diag */
}  /* namespace rad */
