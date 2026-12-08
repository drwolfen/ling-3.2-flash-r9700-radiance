/* parcel.cpp -- see parcel.h. */
#include "mem/parcel.h"

#include "device/device.h"
#include "mem/mem_rust_ffi.h"
#include "rad_device.h"
#include "rad_internal.h"

#include <cstring>

namespace rad {

namespace {

struct SnapGroupPack {
    std::vector<size_t>  rcp_lens;
    std::vector<int64_t> rcp_flat;
    RadRustSnapGroupRef  ref{};
};

void pack_snap_group(const ParcelLayout::SnapGroup& g, SnapGroupPack* p) {
    p->rcp_lens.resize(g.rank_conv_parts.size());
    for (size_t r = 0; r < g.rank_conv_parts.size(); ++r) {
        p->rcp_lens[r] = g.rank_conv_parts[r].size();
        p->rcp_flat.insert(p->rcp_flat.end(), g.rank_conv_parts[r].begin(),
                           g.rank_conv_parts[r].end());
    }
    p->ref = RadRustSnapGroupRef{
        g.kind,
        g.group_idx,
        g.n_layers,
        g.conv_width,
        g.conv_slots,
        g.elem_bytes,
        g.window_blocks,
        g.total_layer_bytes,
        g.replicated,
        g.drafter,
        g.conv_parts.data(),
        g.conv_parts.size(),
        p->rcp_flat.data(),
        p->rcp_lens.data(),
        p->rcp_lens.size(),
        g.rank_off.data(),
        g.rank_off.size(),
        g.rank_layer_off.data(),
        g.rank_layer_off.size(),
        g.rank_layer_bytes.data(),
        g.rank_layer_bytes.size(),
    };
}

}  /* namespace */

bool parcel_intersect_intervals(const std::vector<int64_t>& pre_off,
                                const std::vector<int64_t>& pre_len,
                                int64_t d_lo, int64_t d_len,
                                std::vector<ParcelSliceSpan>* out) {
    if (out) out->clear();
    if (d_len <= 0) return true;
    if (d_lo < 0 || pre_off.size() != pre_len.size() || pre_off.empty()) return false;
    static_assert(sizeof(ParcelSliceSpan) == sizeof(RadRustParcelSliceSpan),
                  "ParcelSliceSpan layout mismatch");
    int32_t n_spans = 0;
    if (!rad_rust_parcel_intersect_intervals(pre_off.data(), pre_len.data(),
                                             (int32_t)pre_off.size(), d_lo, d_len, nullptr, 0,
                                             &n_spans)) {
        return false;
    }
    if (out && n_spans > 0) {
        out->resize((size_t)n_spans);
        int32_t got = 0;
        if (!rad_rust_parcel_intersect_intervals(
                pre_off.data(), pre_len.data(), (int32_t)pre_off.size(), d_lo, d_len,
                reinterpret_cast<RadRustParcelSliceSpan*>(out->data()), n_spans, &got)) {
            out->clear();
            return false;
        }
        out->resize((size_t)got);
    }
    return true;
}

bool ParcelLayout::snap_effective_offs(const SnapGroup& g, int32_t tp_n,
                                       std::vector<int64_t>* offs) {
    if (!offs || tp_n <= 0) {
        if (offs) offs->clear();
        return false;
    }
    SnapGroupPack pack;
    pack_snap_group(g, &pack);
    offs->assign((size_t)tp_n, 0);
    size_t out_len = 0;
    const bool ok = rad_rust_parcel_snap_effective_offs(&pack.ref, tp_n, offs->data(), offs->size(),
                                                         &out_len);
    if (ok) offs->resize(out_len);
    return ok;
}

bool ParcelLayout::conv_effective_parts(const SnapGroup& g, int32_t tp_n,
                                        std::vector<std::vector<int64_t>>* out,
                                        std::vector<int64_t>* part_totals) {
    out->clear();
    part_totals->clear();
    SnapGroupPack pack;
    pack_snap_group(g, &pack);
    struct Dst {
        std::vector<std::vector<int64_t>>* out;
        std::vector<int64_t>*              tot;
    } dst{ out, part_totals };
    auto cb = [](void* ctx, const int64_t* flat, const size_t* lens, size_t n_ranks,
                 const int64_t* tot, size_t n_parts) {
        auto* d = static_cast<Dst*>(ctx);
        d->out->resize(n_ranks);
        size_t cur = 0;
        for (size_t r = 0; r < n_ranks; ++r) {
            (*d->out)[r].assign(flat + cur, flat + cur + lens[r]);
            cur += lens[r];
        }
        d->tot->assign(tot, tot + n_parts);
    };
    return rad_rust_parcel_conv_effective_parts(&pack.ref, tp_n, cb, &dst);
}

bool ParcelLayout::conv_align_parts(const SnapGroup& pg, int32_t pre_tp,
                                    const SnapGroup& dg, int32_t dec_tp,
                                    std::vector<std::vector<int64_t>>* pp,
                                    std::vector<std::vector<int64_t>>* dp,
                                    std::vector<int64_t>* tot) {
    SnapGroupPack ppack, dpack;
    pack_snap_group(pg, &ppack);
    pack_snap_group(dg, &dpack);
    struct Dst {
        std::vector<std::vector<int64_t>>* pp;
        std::vector<std::vector<int64_t>>* dp;
        std::vector<int64_t>*              tot;
    } dst{ pp, dp, tot };
    auto cb = [](void* ctx, const int64_t* pflat, const size_t* plens, size_t np,
                 const int64_t* dflat, const size_t* dlens, size_t nd,
                 const int64_t* t, size_t nt) {
        auto* d = static_cast<Dst*>(ctx);
        auto unpack = [](const int64_t* flat, const size_t* lens, size_t n,
                         std::vector<std::vector<int64_t>>* dst_v) {
            dst_v->resize(n);
            size_t cur = 0;
            for (size_t r = 0; r < n; ++r) {
                (*dst_v)[r].assign(flat + cur, flat + cur + lens[r]);
                cur += lens[r];
            }
        };
        if (d->pp) unpack(pflat, plens, np, d->pp);
        if (d->dp) unpack(dflat, dlens, nd, d->dp);
        if (d->tot) d->tot->assign(t, t + nt);
    };
    return rad_rust_parcel_conv_align_parts(&ppack.ref, pre_tp, &dpack.ref, dec_tp, cb, &dst);
}

bool ParcelLayout::conv_slice_spans(const SnapGroup& pg, int32_t pre_tp,
                                    const SnapGroup& dg, int32_t dec_tp,
                                    std::vector<ParcelSnapSpan>* out) {
    if (out) out->clear();
    SnapGroupPack ppack, dpack;
    pack_snap_group(pg, &ppack);
    pack_snap_group(dg, &dpack);
    static_assert(sizeof(ParcelSnapSpan) == sizeof(RadRustParcelSnapSpan),
                  "ParcelSnapSpan layout mismatch");
    auto cb = [](void* ctx, const RadRustParcelSnapSpan* ptr, size_t n) {
        auto* v = static_cast<std::vector<ParcelSnapSpan>*>(ctx);
        v->resize(n);
        if (n > 0) std::memcpy(static_cast<void*>(v->data()), ptr, n * sizeof(ParcelSnapSpan));
    };
    return rad_rust_parcel_conv_slice_spans(&ppack.ref, pre_tp, &dpack.ref, dec_tp,
                                            out ? +cb : nullptr, out);
}

bool ParcelLayout::snap_slice_spans(const SnapGroup& pg, int32_t pre_tp,
                                    const SnapGroup& dg, int32_t dec_tp,
                                    std::vector<ParcelSnapSpan>* out) {
    if (out) out->clear();
    SnapGroupPack ppack, dpack;
    pack_snap_group(pg, &ppack);
    pack_snap_group(dg, &dpack);
    static_assert(sizeof(ParcelSnapSpan) == sizeof(RadRustParcelSnapSpan),
                  "ParcelSnapSpan layout mismatch");
    auto cb = [](void* ctx, const RadRustParcelSnapSpan* ptr, size_t n) {
        auto* v = static_cast<std::vector<ParcelSnapSpan>*>(ctx);
        v->resize(n);
        if (n > 0) std::memcpy(static_cast<void*>(v->data()), ptr, n * sizeof(ParcelSnapSpan));
    };
    return rad_rust_parcel_snap_slice_spans(&ppack.ref, pre_tp, &dpack.ref, dec_tp,
                                            out ? +cb : nullptr, out);
}

bool ParcelLayout::paged_exact_match(const ParcelLayout& dec) const {
    if (tp != dec.tp || paged_groups.size() != dec.paged_groups.size()) return false;
    for (size_t gi = 0; gi < dec.paged_groups.size(); ++gi) {
        const PagedGroup& pg = paged_groups[gi];
        const PagedGroup& dg = dec.paged_groups[gi];
        if (pg.replicated != dg.replicated || pg.rank_layer_off != dg.rank_layer_off ||
            pg.rank_layer_bytes != dg.rank_layer_bytes)
            return false;
    }
    return true;
}

bool ParcelLayout::can_slice_to(const ParcelLayout& dec) const {
    if (!valid() || !dec.valid()) return false;
    if (base_sig == 0 || base_sig != dec.base_sig || block_tokens != dec.block_tokens) return false;
    if (tp <= 0 || dec.tp <= 0) return false;
    if ((int32_t)rank_ck_off.size() != tp || (int32_t)rank_ck_bytes.size() != tp ||
        (int32_t)dec.rank_ck_off.size() != dec.tp || (int32_t)dec.rank_ck_bytes.size() != dec.tp)
        return false;
    if (paged_groups.size() != dec.paged_groups.size() ||
        snap_groups.size() != dec.snap_groups.size())
        return false;
    for (size_t i = 0; i < paged_groups.size(); ++i) {
        const PagedGroup& pg = paged_groups[i];
        const PagedGroup& dg = dec.paged_groups[i];
        if (pg.n_layers != dg.n_layers || pg.block_size != dg.block_size ||
            pg.per_head_bytes <= 0 || pg.per_head_bytes != dg.per_head_bytes ||
            pg.total_layer_bytes <= 0 || pg.total_layer_bytes != dg.total_layer_bytes)
            return false;
        if ((int32_t)pg.rank_layer_off.size() != tp || (int32_t)pg.rank_layer_bytes.size() != tp ||
            (int32_t)dg.rank_layer_off.size() != dec.tp ||
            (int32_t)dg.rank_layer_bytes.size() != dec.tp)
            return false;
        for (int32_t r = 0; r < tp; ++r) {
            const int64_t rb = pg.rank_layer_bytes[(size_t)r], ro = pg.rank_layer_off[(size_t)r];
            if (rb < 0 || ro < 0 || rb % pg.per_head_bytes != 0 ||
                ro % pg.per_head_bytes != 0 || ro + rb > pg.total_layer_bytes)
                return false;
        }
        for (int32_t r = 0; r < dec.tp; ++r) {
            const int64_t rb = dg.rank_layer_bytes[(size_t)r], ro = dg.rank_layer_off[(size_t)r];
            if (rb < 0 || ro < 0 || rb % pg.per_head_bytes != 0 ||
                ro % pg.per_head_bytes != 0 || ro + rb > pg.total_layer_bytes)
                return false;
            if (dg.replicated && (rb != pg.total_layer_bytes || ro != 0)) return false;
            if (!parcel_intersect_intervals(pg.rank_layer_off, pg.rank_layer_bytes, ro, rb))
                return false;
        }
    }
    for (size_t i = 0; i < snap_groups.size(); ++i) {
        const SnapGroup& pg = snap_groups[i];
        const SnapGroup& dg = dec.snap_groups[i];
        if (pg.kind != dg.kind || pg.n_layers != dg.n_layers ||
            pg.drafter != dg.drafter || pg.window_blocks != dg.window_blocks)
            return false;
        if ((int32_t)pg.rank_off.size() != tp || (int32_t)pg.rank_layer_bytes.size() != tp ||
            (int32_t)dg.rank_off.size() != dec.tp || (int32_t)dg.rank_layer_bytes.size() != dec.tp)
            return false;
        if (pg.kind == RAD_KV_CONV) {
            if (pg.conv_width != dg.conv_width || pg.elem_bytes <= 0 ||
                pg.elem_bytes != dg.elem_bytes || pg.conv_slots <= 0 ||
                dg.conv_slots < pg.conv_slots)
                return false;
            if (!conv_slice_spans(pg, tp, dg, dec.tp)) return false;
        } else {
            if (pg.total_layer_bytes <= 0 || pg.total_layer_bytes != dg.total_layer_bytes)
                return false;
            if (!snap_slice_spans(pg, tp, dg, dec.tp)) return false;
        }
    }
    return true;
}

void slice_parcel_snapshot(void* dst, const ParcelLayout& dec,
                           const void* src, const ParcelLayout& pre) {
    if (!dst || !src) return;
    if (pre.geom_matches(dec)) {
        std::memcpy(dst, src, (size_t)dec.snap_bytes);
        return;
    }
    const char* sbase = static_cast<const char*>(src);
    char* dbase = static_cast<char*>(dst);
    std::vector<ParcelSnapSpan> spans;

    for (size_t gi = 0; gi < dec.snap_groups.size(); ++gi) {
        const ParcelLayout::SnapGroup& pg = pre.snap_groups[gi];
        const ParcelLayout::SnapGroup& dg = dec.snap_groups[gi];
        const int64_t nl = dg.n_layers;

        if (dg.kind == RAD_KV_CONV) {
            const int64_t pre_cb = pg.conv_slots * pg.elem_bytes;
            const int64_t dec_cb = dg.conv_slots * dg.elem_bytes;
            const int64_t pad_cb = dec_cb - pre_cb;
            if (!ParcelLayout::conv_slice_spans(pg, pre.tp, dg, dec.tp, &spans)) continue;
            for (const ParcelSnapSpan& sp : spans) {
                char* dg_p = dbase + dec.rank_ck_off[(size_t)sp.dec_rank] +
                             dg.rank_off[(size_t)sp.dec_rank];
                const char* sg_p = sbase + pre.rank_ck_off[(size_t)sp.pre_rank] +
                                   pg.rank_off[(size_t)sp.pre_rank];
                const int64_t db = dg.rank_layer_bytes[(size_t)sp.dec_rank];
                const int64_t pb = pg.rank_layer_bytes[(size_t)sp.pre_rank];
                for (int64_t l = 0; l < nl; ++l) {
                    char* d = dg_p + l * db + sp.dec_off * dec_cb;
                    const char* s = sg_p + l * pb + sp.pre_off * pre_cb;
                    if (pad_cb == 0) {
                        std::memcpy(d, s, (size_t)(sp.len * dec_cb));
                    } else {
                        for (int64_t c = 0; c < sp.len; ++c) {
                            std::memcpy(d + c * dec_cb, s + c * pre_cb, (size_t)pre_cb);
                            std::memset(d + c * dec_cb + pre_cb, 0, (size_t)pad_cb);
                        }
                    }
                }
            }
        } else {
            const int64_t n_units = (dg.kind == RAD_KV_WINDOW ? dg.window_blocks : 1) * nl;
            if (!ParcelLayout::snap_slice_spans(pg, pre.tp, dg, dec.tp, &spans)) continue;
            for (const ParcelSnapSpan& sp : spans) {
                char* dg_p = dbase + dec.rank_ck_off[(size_t)sp.dec_rank] +
                             dg.rank_off[(size_t)sp.dec_rank];
                const char* sg_p = sbase + pre.rank_ck_off[(size_t)sp.pre_rank] +
                                   pg.rank_off[(size_t)sp.pre_rank];
                const int64_t db = dg.rank_layer_bytes[(size_t)sp.dec_rank];
                const int64_t pb = pg.rank_layer_bytes[(size_t)sp.pre_rank];
                for (int64_t u = 0; u < n_units; ++u)
                    std::memcpy(dg_p + u * db + sp.dec_off, sg_p + u * pb + sp.pre_off,
                                (size_t)sp.len);
            }
        }
    }
}

void P2PParcelArena::free_slabs(std::vector<RankSlab>& slabs, bool* switched) {
    for (RankSlab& rk : slabs) {
        if (!rk.base) continue;
        (void)rad_dev_set(rk.device);
        if (switched) *switched = true;
        rad_dev_free(rk.base, RAD_MEM_DEVICE);
        rk.base = nullptr;
    }
    slabs.clear();
}

void P2PParcelArena::notify_wakes() {
    std::lock_guard<std::mutex> wlk(wake_mu_);
    for (auto& kv : wakes_)
        if (kv.second) kv.second();
}

int P2PParcelArena::open(const std::vector<int>& devices,
                         const std::vector<int64_t>& rank_entry_bytes,
                         int64_t bytes_per_card) {
    std::lock_guard<std::mutex> lk(mu_);
    close_locked();
    if (devices.empty() || devices.size() != rank_entry_bytes.size() || bytes_per_card <= 0)
        return RAD_E_INVAL;
    int64_t max_eb = 0;
    for (int64_t eb : rank_entry_bytes) {
        if (eb < 0) return RAD_E_INVAL;
        if (eb > max_eb) max_eb = eb;
    }
    if (max_eb <= 0) return RAD_E_INVAL;
    const int64_t cap = bytes_per_card / max_eb;
    if (cap <= 0) return RAD_E_INVAL;

    const int prev_dev = dev_current();
    ranks_.resize(devices.size());
    int st = RAD_OK;
    {
        /* Owner 0 keeps shared P2P staging out of single-engine VMem paging so peer GPUs enabled
         * via rad_dev_enable_peer can write to it directly via PCIe P2P. */
        EngineScope unpaged(0, "");
        for (size_t r = 0; r < devices.size(); ++r) {
            ranks_[r].device = devices[r];
            ranks_[r].entry_bytes = rank_entry_bytes[r];
            if (rank_entry_bytes[r] <= 0) continue;
            if (rad_dev_set(devices[r]) != RAD_OK) { st = RAD_E_DEVICE; break; }
            ranks_[r].base = rad_dev_alloc(cap * rank_entry_bytes[r], RAD_MEM_DEVICE);
            if (!ranks_[r].base) { st = RAD_E_NOMEM; break; }
        }
    }
    if (st != RAD_OK) {
        free_slabs(ranks_);
        if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
        return st;
    }
    if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
    cap_slots_ = cap;
    free_count_ = cap;
    cursor_ = 0;
    cap_bytes_per_card_ = cap * max_eb;
    used_.assign((size_t)cap, 0);
    return RAD_OK;
}

int P2PParcelArena::open_snaps(const std::vector<int64_t>& rank_snap_bytes, int64_t max_snaps,
                               const std::vector<RadStream>& streams) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ranks_.empty() || rank_snap_bytes.size() != ranks_.size() || max_snaps <= 0)
        return RAD_E_INVAL;
    if (!streams.empty() && streams.size() != ranks_.size()) return RAD_E_INVAL;
    int64_t max_sb = 0;
    for (int64_t sb : rank_snap_bytes) {
        if (sb < 0) return RAD_E_INVAL;
        if (sb > max_sb) max_sb = sb;
    }
    if (max_sb <= 0) return RAD_E_INVAL;

    const int prev_dev = dev_current();
    free_slabs(snap_ranks_);
    snap_ranks_.assign(ranks_.size(), RankSlab{});
    int st = RAD_OK;
    {
        EngineScope unpaged(0, "");
        for (size_t r = 0; r < ranks_.size(); ++r) {
            snap_ranks_[r].device = ranks_[r].device;
            snap_ranks_[r].entry_bytes = rank_snap_bytes[r];
            if (rank_snap_bytes[r] <= 0) continue;
            if (rad_dev_set(ranks_[r].device) != RAD_OK) { st = RAD_E_DEVICE; break; }
            const int64_t bytes = max_snaps * rank_snap_bytes[r];
            snap_ranks_[r].base = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
            if (!snap_ranks_[r].base) { st = RAD_E_NOMEM; break; }
            if (!streams.empty() && streams[r]) {
                if (rad_memset_async(snap_ranks_[r].base, 0, bytes, streams[r]) != RAD_OK ||
                    rad_stream_sync(streams[r]) != RAD_OK) {
                    st = RAD_E_DEVICE;
                    break;
                }
            }
        }
    }
    if (st != RAD_OK) {
        free_slabs(snap_ranks_);
        snap_used_.clear();
        cap_snaps_ = snap_free_count_ = snap_cursor_ = snap_bytes_per_card_ = 0;
        if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
        return st;
    }
    if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
    cap_snaps_ = max_snaps;
    snap_free_count_ = max_snaps;
    snap_cursor_ = 0;
    snap_bytes_per_card_ = max_snaps * max_sb;
    snap_used_.assign((size_t)max_snaps, 0);
    return RAD_OK;
}

void P2PParcelArena::close() {
    std::lock_guard<std::mutex> lk(mu_);
    close_locked();
}

void P2PParcelArena::close_locked() {
    const int prev_dev = dev_current();
    bool switched = false;
    free_slabs(snap_ranks_, &switched);
    free_slabs(ranks_, &switched);
    if (switched && prev_dev >= 0) (void)rad_dev_set(prev_dev);
    snap_used_.clear();
    cap_snaps_ = snap_free_count_ = snap_cursor_ = snap_bytes_per_card_ = 0;
    used_.clear();
    cap_slots_ = free_count_ = cursor_ = cap_bytes_per_card_ = 0;
}

int32_t P2PParcelArena::alloc_snap() {
    std::lock_guard<std::mutex> lk(mu_);
    if (cap_snaps_ <= 0 || snap_free_count_ <= 0) return -1;
    for (int64_t i = 0; i < cap_snaps_; ++i) {
        const int64_t pos = (snap_cursor_ + i) % cap_snaps_;
        if (!snap_used_[(size_t)pos]) {
            snap_used_[(size_t)pos] = 1;
            --snap_free_count_;
            snap_cursor_ = (pos + 1) % cap_snaps_;
            return (int32_t)pos;
        }
    }
    return -1;
}

void P2PParcelArena::free_snap(int32_t slot) {
    bool freed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= 0 && slot < cap_snaps_ && snap_used_[(size_t)slot]) {
            snap_used_[(size_t)slot] = 0;
            ++snap_free_count_;
            freed = true;
        }
    }
    if (freed) notify_wakes();
}

int64_t P2PParcelArena::free_snaps_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return snap_free_count_;
}

bool P2PParcelArena::alloc_runs(int64_t n, std::vector<int32_t>* out) {
    out->clear();
    if (n <= 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    if (cap_slots_ <= 0 || n > free_count_) return false;
    out->reserve((size_t)n);
    int64_t pos = cursor_;
    int64_t scanned = 0;
    while ((int64_t)out->size() < n && scanned < cap_slots_) {
        if (!used_[(size_t)pos]) {
            used_[(size_t)pos] = 1;
            out->push_back((int32_t)pos);
        }
        ++pos;
        if (pos == cap_slots_) pos = 0;
        ++scanned;
    }
    if ((int64_t)out->size() < n) {
        for (int32_t id : *out) used_[(size_t)id] = 0;
        out->clear();
        return false;
    }
    free_count_ -= n;
    cursor_ = pos;
    return true;
}

void P2PParcelArena::free_slots(const std::vector<int32_t>& ids) {
    if (ids.empty()) return;
    bool freed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int32_t id : ids) {
            if (id >= 0 && id < cap_slots_ && used_[(size_t)id]) {
                used_[(size_t)id] = 0;
                ++free_count_;
                freed = true;
            }
        }
    }
    if (freed) notify_wakes();
}

uint64_t P2PParcelArena::add_wake(std::function<void()> fn) {
    if (!fn) return 0;
    std::lock_guard<std::mutex> wlk(wake_mu_);
    const uint64_t id = next_wake_id_++;
    wakes_.emplace_back(id, std::move(fn));
    return id;
}

void P2PParcelArena::remove_wake(uint64_t id) {
    if (id == 0) return;
    std::lock_guard<std::mutex> wlk(wake_mu_);
    wakes_.erase(std::remove_if(wakes_.begin(), wakes_.end(),
                                [id](const auto& kv) { return kv.first == id; }),
                 wakes_.end());
}

int64_t P2PParcelArena::free_slots_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return free_count_;
}

bool P2PStreamSink::push(P2PStreamChunk&& c) {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) {
        if (c.parcel && c.parcel->p2p_arena && !c.slots.empty())
            c.parcel->p2p_arena->free_slots(c.slots);
        c.slots.clear();
        return false;
    }
    queue_.push_back(std::move(c));
    pending_.store((int64_t)queue_.size(), std::memory_order_release);
    /* Invoke wake_ under mu_ so close() clearing wake_ under mu_ guarantees no concurrent call
     * can outlive Engine::~Engine() / Scheduler destruction. */
    if (wake_) wake_();
    return true;
}

void P2PStreamSink::take_all(std::vector<P2PStreamChunk>* out) {
    if (!out) return;
    out->clear();
    std::lock_guard<std::mutex> lk(mu_);
    out->swap(queue_);
    pending_.store(0, std::memory_order_release);
}

void P2PStreamSink::close() {
    std::vector<P2PStreamChunk> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        wake_ = nullptr;
        dropped.swap(queue_);
        pending_.store(0, std::memory_order_release);
    }
    for (P2PStreamChunk& c : dropped) {
        if (c.parcel && c.parcel->p2p_arena && !c.slots.empty())
            c.parcel->p2p_arena->free_slots(c.slots);
        c.slots.clear();
    }
}

KVParcel::~KVParcel() {
    release_p2p_snap();
    if (pool_) pool_->give_back(*this);
}

HostArena* KVParcel::arena() const { return (pool_ && !p2p_arena) ? &pool_->blocks() : nullptr; }

void* KVParcel::snapshot() const {
    return pool_ && snap_slot >= 0 ? pool_->snaps().at(snap_slot) : nullptr;
}

int ParcelPool::open(const ParcelLayout& layout, int64_t cap_bytes, int64_t max_parcels) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!layout.valid() || cap_bytes < layout.slot_bytes || max_parcels <= 0) return RAD_E_INVAL;
    RAD_TRY(blocks_.open(layout.slot_bytes, cap_bytes));
    if (layout.snap_bytes > 0) {
        const int st = snaps_.open(layout.snap_bytes, layout.snap_bytes * max_parcels);
        if (st != RAD_OK) { blocks_.close(); return st; }
    }
    layout_ = layout;
    st_ = Stats{};
    st_.cap_bytes = blocks_.cap_bytes() + (snaps_.enabled() ? snaps_.cap_bytes() : 0);
    return RAD_OK;
}

bool ParcelPool::validate_take_locked(int64_t first_token, int64_t n_tokens,
                                      int64_t* n_out, bool* snap_out) const {
    const int64_t bt = layout_.block_tokens;
    if (!blocks_.enabled() || n_tokens <= 0 || first_token < 0 || first_token > n_tokens ||
        n_tokens % bt != 0 || first_token % bt != 0)
        return false;
    const int64_t n = (n_tokens - first_token) / bt;
    const bool snap = layout_.snap_bytes > 0;
    if (n == 0 && !snap) return false;
    *n_out = n;
    *snap_out = snap;
    return true;
}

void ParcelPool::commit_take_locked(const std::shared_ptr<KVParcel>& p) {
    p->pool_ = shared_from_this();
    ++st_.taken;
    ++st_.parcels;
    st_.in_use_bytes += p->host_bytes();
}

std::shared_ptr<KVParcel> ParcelPool::take(int64_t first_token, int64_t n_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    bool snap = false;
    if (!validate_take_locked(first_token, n_tokens, &n, &snap)) return nullptr;
    if (n > blocks_.free_slots() || (snap && snaps_.full())) { ++st_.refused; return nullptr; }

    auto p = std::make_shared<KVParcel>();
    p->layout = layout_;
    p->first_token = first_token;
    p->n_tokens = n_tokens;
    p->tail_first_entry = first_token / layout_.block_tokens;
    p->slots.reserve((size_t)n);
    while ((int64_t)p->slots.size() < n) {
        int32_t got = 0;
        const int64_t want = std::min<int64_t>(n - (int64_t)p->slots.size(), INT32_MAX);
        const int32_t s = blocks_.alloc_run((int32_t)want, &got);
        if (s < 0 || got <= 0) break;
        for (int32_t i = 0; i < got; ++i) p->slots.push_back(s + i);
    }
    if (snap) p->snap_slot = snaps_.alloc();
    if ((int64_t)p->slots.size() < n || (snap && p->snap_slot < 0)) {
        /* Counted free above under this lock, so only a broken arena comes here. */
        for (int32_t s : p->slots) blocks_.free(s);
        if (p->snap_slot >= 0) snaps_.free(p->snap_slot);
        p->slots.clear();
        p->snap_slot = -1;
        ++st_.refused;
        return nullptr;
    }
    commit_take_locked(p);
    return p;
}

std::shared_ptr<KVParcel> ParcelPool::take_p2p(const ParcelLayout& want, int64_t first_token,
                                               int64_t n_tokens) {
    if (!want.p2p_arena || !want.p2p_arena->enabled()) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    bool snap = false;
    if (!validate_take_locked(first_token, n_tokens, &n, &snap)) return nullptr;
    if (snap && snaps_.full()) return nullptr;

    const bool streaming = want.p2p_stream_sink && want.p2p_arena->capacity_slots() >= 2;
    std::vector<int32_t> p2p_slots;
    if (!streaming && n > 0 && !want.p2p_arena->alloc_runs(n, &p2p_slots)) return nullptr;

    auto p = std::make_shared<KVParcel>();
    p->layout = layout_;
    p->p2p_arena = want.p2p_arena;
    p->p2p_stream_sink = want.p2p_stream_sink;
    p->p2p_target_layout = want;
    p->p2p_target_layout.p2p_arena.reset();       /* avoid self-cycle / extra ref */
    p->p2p_target_layout.p2p_stream_sink.reset();
    p->p2p_streaming = streaming;
    p->first_token = first_token;
    p->n_tokens = n_tokens;
    p->tail_first_entry = first_token / layout_.block_tokens;
    p->slots = std::move(p2p_slots);
    if (snap) {
        p->snap_slot = snaps_.alloc();
        if (p->snap_slot < 0) {
            p->p2p_arena->free_slots(p->slots);
            p->slots.clear();
            return nullptr;
        }
    }
    commit_take_locked(p);
    return p;
}

void ParcelPool::give_back(KVParcel& p) {
    std::lock_guard<std::mutex> lk(mu_);
    st_.in_use_bytes -= p.host_bytes();
    --st_.parcels;
    if (p.p2p_arena) {
        p.p2p_arena->free_slots(p.slots);
        p.p2p_arena.reset();
    } else {
        for (int32_t s : p.slots) blocks_.free(s);
    }
    if (p.snap_slot >= 0) snaps_.free(p.snap_slot);
    p.slots.clear();
    p.snap_slot = -1;
}

ParcelPool::Stats ParcelPool::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

}  /* namespace rad */
