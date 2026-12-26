/* prefix_file.cpp -- the prefix cache across a restart (--prefix-cache-save); see prefix.h.
 *
 * Wire format, atomic write, ownership/mode checks, and sum64 verification live in
 * crates/rad-mem/src/prefix_file.rs.
 */
#include "mem/kvtier.h"
#include "mem/mem_rust_ffi.h"
#include "mem/prefix.h"

#include "rad_internal.h"

#include <algorithm>
#include <cstring>
#include <unordered_set>

#include <sys/stat.h>

namespace rad {

namespace {

int64_t slot_bytes_of(const HostArena* a) { return a && a->enabled() ? a->slot_bytes() : 0; }

bool existing_nonempty_file(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 1024;
}

}  // namespace

int PrefixCache::save(const std::string& path, const std::string& identity,
                      const HostArena* ck_store, FileStats* out) const {
    *out = FileStats{};
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    static_assert(sizeof(BlockHash) == sizeof(RadRustBlockHash), "BlockHash layout mismatch");
    IdleTiers& T = *tiers_;
    std::lock_guard lk(T.mu_);
    const uint64_t now = rad_mono_ns();

    /* Rows, minus the adapter ones: an adapter's load uid is in every block's key, and the next
     * process loads it under a new one. Their blocks and snapshots stay out with them. */
    struct Row { uint64_t id; const IdleTiers::Session* s; };
    std::vector<Row> rows;
    std::unordered_set<BlockHash, BlockHashHash> want;
    for (const auto& [id, s] : T.sessions_) {
        if (s.last_lora_slot >= 0 || s.chain.empty()) continue;
        rows.push_back({ id, &s });
        want.insert(s.chain.begin(), s.chain.end());
    }

    struct Ent { const BlockHash* key; const Entry* e; const IdleTiers::Rec* r; };
    std::vector<Ent> ents;
    for (const BlockHash& h : want) {
        auto e = map_.find(h);
        auto r = T.recs_.find(h);
        if (e == map_.end() || r == T.recs_.end()) continue;
        const IdleTiers::Rec& rec = r->second;
        if (rec.host_slot < 0 || rec.pending || rec.doomed) continue;
        ents.push_back({ &e->first, &e->second, &rec });
    }
    std::sort(ents.begin(), ents.end(), [](const Ent& a, const Ent& b) {
        return a.e->used_ns != b.e->used_ns ? a.e->used_ns > b.e->used_ns : a.r->depth < b.r->depth;
    });

    std::vector<const Ckpt*> cks;
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    if (ck_bytes > 0)
        for (const auto& [h, c] : ck_by_prefix_)
            if (c.valid && c.slot >= 0 && want.count(h)) cks.push_back(&c);

    std::vector<RadRustPcacheEntryRef> w_ents;
    w_ents.reserve(ents.size());
    for (const Ent& x : ents) {
        RadRustPcacheEntryRef er{};
        std::memcpy(&er.key, x.key, sizeof(BlockHash));
        er.age_ns = rad_rust_pcache_age_of(now, x.e->used_ns);
        er.depth = x.r->depth;
        er.n_children = x.e->n_children;
        er.tokens = x.e->tokens.data();
        er.slot_data = static_cast<const uint8_t*>(T.arena_.at(x.r->host_slot));
        w_ents.push_back(er);
    }

    std::vector<RadRustPcacheSnapRef> w_snaps;
    w_snaps.reserve(cks.size());
    for (const Ckpt* c : cks) {
        RadRustPcacheSnapRef sr{};
        std::memcpy(&sr.prefix, &c->prefix, sizeof(BlockHash));
        sr.session = c->session;
        sr.pos = c->pos;
        sr.age_ns = rad_rust_pcache_age_of(now, c->used_ns);
        sr.ck_data = static_cast<const uint8_t*>(ck_store->at(c->slot));
        w_snaps.push_back(sr);
    }

    std::vector<RadRustPcacheSessionRef> w_rows;
    w_rows.reserve(rows.size());
    for (const Row& r : rows) {
        const IdleTiers::Session& s = *r.s;
        RadRustPcacheSessionRef sr{};
        sr.id = r.id;
        sr.n_tokens = s.n_tokens;
        sr.first_seen_age_ns = rad_rust_pcache_age_of(now, s.first_seen_ns);
        sr.last_used_age_ns = rad_rust_pcache_age_of(now, s.last_used_ns);
        sr.label = reinterpret_cast<const uint8_t*>(s.label.data());
        sr.label_len = s.label.size();
        sr.chain = reinterpret_cast<const RadRustBlockHash*>(s.chain.data());
        sr.chain_len = s.chain.size();
        w_rows.push_back(sr);
    }

    if (w_ents.empty() && w_snaps.empty() && w_rows.empty() &&
        (existing_nonempty_file(path) || existing_nonempty_file(path + ".bak"))) {
        RAD_INFO("prefix cache: skipping empty save to preserve existing %s", path.c_str());
        return RAD_OK;
    }

    const int64_t slot_bytes = T.arena_.slot_bytes();
    int64_t bytes_written = 0;
    const int rc = rad_rust_pcache_write_file(
        path.c_str(), identity.c_str(), slot_bytes, ck_bytes, block_size_,
        w_ents.data(), w_ents.size(), w_snaps.data(), w_snaps.size(),
        w_rows.data(), w_rows.size(), &bytes_written);
    if (rc != RAD_OK) {
        RAD_WARN("prefix cache: writing %s failed", path.c_str());
        return rc;
    }
    out->bytes = bytes_written;
    out->entries = (int64_t)ents.size();
    out->snapshots = (int64_t)cks.size();
    out->sessions = (int64_t)rows.size();
    return RAD_OK;
}

int PrefixCache::load(const std::string& path, const std::string& identity, HostArena* ck_store,
                      FileStats* out) {
    *out = FileStats{};
    static_assert(sizeof(BlockHash) == sizeof(RadRustBlockHash), "BlockHash layout mismatch");
    const bool ready = enabled_ && tiers_ && tiers_->host_on() && demotable_;
    const int64_t slot_bytes = (tiers_ && tiers_->host_on()) ? tiers_->arena_.slot_bytes() : 0;
    const int64_t ck_bytes = slot_bytes_of(ck_store);

    struct LoadCtx {
        PrefixCache* self;
        IdleTiers*   tiers;
        HostArena*   ck_store;
        FileStats*   out;
        uint64_t     now;
        std::string  cold_why;
    } lctx{ this, tiers_, ck_store, out, rad_mono_ns(), {} };

    RadRustPcacheReadCallbacks cbs{};
    cbs.ctx = &lctx;
    cbs.entry_alloc = [](void* ctx, const RadRustBlockHash* key, int32_t* slot_out) -> uint8_t* {
        auto* c = static_cast<LoadCtx*>(ctx);
        BlockHash h;
        std::memcpy(static_cast<void*>(&h), key, sizeof(BlockHash));
        std::lock_guard lk(c->tiers->mu_);
        const int32_t slot = !c->self->map_.count(h) ? c->tiers->arena_.alloc() : -1;
        *slot_out = slot;
        return slot >= 0 ? static_cast<uint8_t*>(c->tiers->arena_.at(slot)) : nullptr;
    };
    cbs.entry_abort = [](void* ctx, int32_t slot) {
        auto* c = static_cast<LoadCtx*>(ctx);
        std::lock_guard lk(c->tiers->mu_);
        if (slot >= 0) c->tiers->arena_.free(slot);
    };
    cbs.entry_commit = [](void* ctx, const RadRustBlockHash* key, uint64_t age_ns, int64_t depth,
                          uint8_t n_children, const int32_t* toks, int32_t slot) {
        auto* c = static_cast<LoadCtx*>(ctx);
        BlockHash h;
        std::memcpy(static_cast<void*>(&h), key, sizeof(BlockHash));
        const uint64_t used = rad_rust_pcache_stamp_of(c->now, age_ns);
        Entry e;
        e.tokens.assign(toks, toks + (size_t)c->self->block_size_);
        e.n_children = n_children;
        e.used_ns = used;
        std::lock_guard lk(c->tiers->mu_);
        c->self->map_.emplace(h, std::move(e));
        IdleTiers::Rec& r = c->tiers->recs_[h];
        r.tier = KVTier::Host;
        r.host_slot = slot;
        r.used_ns = used;
        r.depth = depth;
        c->tiers->relist(h, r);
        ++c->out->entries;
    };
    cbs.snap_alloc = [](void* ctx, const RadRustBlockHash* prefix, int64_t pos,
                         int32_t* slot_out) -> uint8_t* {
        auto* c = static_cast<LoadCtx*>(ctx);
        BlockHash p;
        std::memcpy(static_cast<void*>(&p), prefix, sizeof(BlockHash));
        int32_t slot = -1;
        const bool fits = !c->self->ck_by_prefix_.count(p) && pos > 0 &&
                          pos % c->self->block_size_ == 0;
        if (fits && c->self->kv_->alloc_checkpoint(&slot) < 0) slot = -1;
        *slot_out = slot;
        return slot >= 0 ? static_cast<uint8_t*>(c->ck_store->at(slot)) : nullptr;
    };
    cbs.snap_abort = [](void* ctx, int32_t slot) {
        auto* c = static_cast<LoadCtx*>(ctx);
        if (slot >= 0) c->self->kv_->free_checkpoint(slot);
    };
    cbs.snap_commit = [](void* ctx, const RadRustBlockHash* prefix, uint64_t session, int64_t pos,
                         uint64_t age_ns, int32_t slot) {
        auto* c = static_cast<LoadCtx*>(ctx);
        Ckpt ck;
        std::memcpy(static_cast<void*>(&ck.prefix), prefix, sizeof(BlockHash));
        ck.session = session;
        ck.pos = pos;
        ck.slot = slot;
        ck.valid = true;
        ck.used = ck.made = ++c->self->clock_;
        ck.used_ns = rad_rust_pcache_stamp_of(c->now, age_ns);
        c->self->ck_by_prefix_.emplace(ck.prefix, ck);
        ++c->self->ck_positions_[ck.pos];
        c->self->ck_by_session_[ck.session].push_back(ck.prefix);
        c->tiers->note_snapshot(ck.prefix, slot, ck.pos);
        ++c->out->snapshots;
    };
    cbs.on_session = [](void* ctx, uint64_t sid, int64_t n_tokens, uint64_t first, uint64_t last,
                        const uint8_t* label, size_t label_len, const RadRustBlockHash* chain,
                        size_t chain_len) {
        auto* c = static_cast<LoadCtx*>(ctx);
        std::lock_guard lk(c->tiers->mu_);
        if (chain_len == 0 || c->tiers->sessions_.count(sid)) return;
        IdleTiers::Session s;
        s.n_tokens = n_tokens;
        s.label.assign(reinterpret_cast<const char*>(label), label_len);
        s.chain.resize(chain_len);
        std::memcpy(static_cast<void*>(s.chain.data()), chain, chain_len * sizeof(BlockHash));
        s.first_seen_ns = rad_rust_pcache_stamp_of(c->now, first);
        s.last_used_ns = rad_rust_pcache_stamp_of(c->now, last);
        c->tiers->roots_[s.chain[0]].push_back(sid);
        c->tiers->sessions_.emplace(sid, std::move(s));
        ++c->out->sessions;
    };
    cbs.on_cold_reason = [](void* ctx, const uint8_t* ptr, size_t len) {
        static_cast<LoadCtx*>(ctx)->cold_why.assign(reinterpret_cast<const char*>(ptr), len);
    };

    auto clear_partial = [&]() {
        if (ready && tiers_) {
            clear();
            std::lock_guard lk(tiers_->mu_);
            tiers_->sessions_.clear();
            tiers_->roots_.clear();
        }
        *out = FileStats{};
    };

    int64_t bytes_read = 0;
    int rc = rad_rust_pcache_read_file(path.c_str(), identity.c_str(), ready, slot_bytes,
                                       ck_bytes, block_size_, &cbs, &bytes_read);
    if (rc != RAD_OK) {
        const bool had_partial =
            out->entries > 0 || out->snapshots > 0 || out->sessions > 0;
        clear_partial();
        /* If primary committed partial records before failing mid-stream, Rust could not safely
         * mix .bak records into the dirty arena; now that the arena is cleared, try .bak once. */
        if (had_partial) {
            const std::string bak = path + ".bak";
            struct stat st{};
            if (::lstat(bak.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                RAD_WARN("prefix cache: %s failed mid-read (%s); trying %s",
                         path.c_str(), lctx.cold_why.c_str(), bak.c_str());
                lctx.cold_why.clear();
                bytes_read = 0;
                rc = rad_rust_pcache_read_file(bak.c_str(), identity.c_str(), ready, slot_bytes,
                                               ck_bytes, block_size_, &cbs, &bytes_read);
                if (rc != RAD_OK) clear_partial();
            }
        }
    }
    if (rc != RAD_OK) {
        if (rc == RAD_E_FORMAT) {
            RAD_WARN("prefix cache: %s is not used (%s); starting cold",
                     path.c_str(), lctx.cold_why.c_str());
        }
        return rc;
    }
    out->bytes = bytes_read;
    /* Rows whose chain lost a block that was not saved (no host copy) are cut at the next step. */
    dead_pending_ = true;
    return RAD_OK;
}

}  /* namespace rad */
