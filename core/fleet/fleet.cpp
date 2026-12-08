/* fleet/fleet.cpp -- the models of one configuration, served by one process (fleet/fleet.h). */
#include "fleet/fleet.h"
#include "fleet/broker.h"
#include "fleet/fleet_rust_ffi.h"
#include "fleet/policy.h"
#include "engine.h"
#include "engine_hostmem.h"
#include "hf_model.h"
#include "rad_internal.h"
#include "server/front.h"
#include "server/history.h"
#include "server/metrics.h"
#include "util/stallwatch.h"

#include "rad_device.h"
#include "device/device.h"

#include "util/json.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <pthread.h>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

#include <sys/statvfs.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace rad::fleet {

namespace {

/* Returns idle pinned staging pools (sweep rings/windows and paging scratch) and unused glibc
 * arena pages to the OS so an idle fleet or tight host-pin check does not lose GiBs to
 * process-lifetime caches (#718). */
void trim_host_caches(bool drop_pinned_pools) {
    if (drop_pinned_pools) {
        sweep_buffers_trim();
        (void)dev_page_trim_scratch();
    }
#ifdef __GLIBC__
    (void)::malloc_trim(0);
#endif
}

using json = rad::Json;
constexpr int64_t kMiB = (int64_t)1 << 20;

/* SIGINT and SIGTERM are handled so every `~Engine` runs: --profile-ops prints its table, the
 * placement summary prints, and in-flight requests drain instead of being cut. SIGHUP re-reads the
 * file. The handler only stores to lock-free atomics and the scheduler thread does the work,
 * because stopping takes locks and joins threads, which is not async-signal-safe. A second SIGINT
 * or SIGTERM gets the default disposition, so the operator can still force an immediate kill. */
std::atomic<bool> g_stop{false};
std::atomic<bool> g_hup{false};
void on_stop(int) { g_stop.store(true, std::memory_order_relaxed); }
void on_hup(int) { g_hup.store(true, std::memory_order_relaxed); }

/* The listener's settings. Every model carries the same server keys (the loader writes them into
 * each model's options), so the first model's are the process's. Worker threads cover every
 * model's admission ceiling, as one server's cover its own, plus the requests that wait for a
 * model to load. */
server::TransportOptions transport_options(const FleetConfig& fc) {
    const Config& c = fc.models.front().cfg;
    server::TransportOptions t;
    t.host = c.host;
    t.port = c.port;
    t.n_threads = server::idle_workers(c.http_threads);
    t.api_key = c.api_key;
    t.cors = c.cors;
    t.keyless_remote_access = c.keyless_remote_access;
    t.read_timeout_s = c.http_read_timeout_s;
    t.write_timeout_s = c.http_write_timeout_s;
    t.keep_alive_timeout_s = c.http_keep_alive_timeout_s;
    t.max_body_bytes = (size_t)c.http_max_body_mib << 20;
    t.trusted_proxies = c.trusted_proxies;
    const int64_t spare = 64;
    int64_t depth = 0;
    for (const ModelEntry& m : fc.models)
        depth += m.cfg.max_queued_requests > 0 ? m.cfg.max_queued_requests : m.cfg.max_seqs * 8;
    t.max_threads = depth + spare;
    t.max_queued = spare;
    return t;
}

inline RadRustStrSlice fsl(std::string_view sv) {
    return RadRustStrSlice{ reinterpret_cast<const uint8_t*>(sv.data()), sv.size() };
}

void fleet_append_str_cb(void* ctx, const uint8_t* p, size_t n) {
    static_cast<std::string*>(ctx)->append(reinterpret_cast<const char*>(p), n);
}

/* The bytes a model is first planned to take on each card: its last claim, the claim its
 * configuration fixes, or for a model never loaded before its share of what it reads from disk
 * and a GiB. */
int64_t first_guess(int64_t last_claim, const Config& cfg) {
    return rad_rust_fleet_first_guess(
        last_claim, cfg.given.count("--gpu-memory-mib") > 0, cfg.gpu_memory_mib,
        reinterpret_cast<const uint8_t*>(cfg.model.data()), cfg.model.size(), cfg.tp);
}

std::string cards_str(const std::vector<int>& v) {
    std::string s;
    for (int c : v) s += (s.empty() ? "" : ",") + std::to_string(c);
    return s;
}

double secs_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

/* Whether any of `cards` is a card of `need`. */
bool touches(const std::vector<int>& cards, const std::map<int, int64_t>& need) {
    for (int c : cards)
        if (need.count(c)) return true;
    return false;
}

/* The models a Resident stands for: its together group's members, or itself alone. */
std::vector<size_t> unit_ids(const Resident& r) {
    return r.members.empty() ? std::vector<size_t>{ r.id } : r.members;
}

/* The least VRAM of any of `cards`, INT64_MAX when none reports it. */
int64_t smallest_card(const std::vector<int>& cards) {
    int64_t n = INT64_MAX;
    for (int c : cards) {
        RadDeviceProps p{};
        if (rad_dev_props(c, &p) == RAD_OK && p.vram_bytes > 0) n = std::min(n, p.vram_bytes);
    }
    return n;
}

/* A fleet's hardware queues are opened while their card has room, never on a full one.
 *
 * A new queue's context save area is a range of shared virtual memory that the driver prefetches
 * into VRAM while it holds the process's memory map lock. On a full card that prefetch evicts
 * another such range and waits for the eviction, whose worker needs the same lock: with any other
 * thread waiting to change the map, neither moves until a kernel timeout, minutes later. A fleet's
 * cards fill up, and its restores open streams, so a queue opened late is opened on a full card.
 *
 * Closing a drained stream keeps its queue for the card's next stream, so a stream opens a queue
 * only when none is kept. A card therefore holds kReserveQueues kept ones whenever room was to be
 * had: at the start, and again before every load, when the room made for the model is still free
 * (Fleet::reopen_queues). The model's own streams take from them as it starts (two a rank, a
 * third where it runs a second lane), and what is left serves the streams of a restore and its
 * fills, which live for seconds. Each queue takes about 41 MiB of VRAM for as long as it is open
 * (24 of them 0.99 GiB of a card, measured), so no more are opened ahead once a card has
 * kMaxQueuesAhead: a file with that many streams at once opens the rest as its streams ask.
 * One model never parks, so its cards see no restores and it opens what it uses.
 *
 * A model that leaves a card quiet closes them back to what the fleet keeps at its tightest, on a
 * park as on an unload, so the reserve is never the reason the next entry cannot land: an entry
 * that claims a whole card (`gpu-memory-mib`) is short of exactly the reserve's bytes on its way
 * back on, and the card is emptiest, and so the safest moment to open late, the moment it is left.
 * The next bring-up opens what its own reservation leaves room for (Fleet::reopen_queues clips on
 * it).
 *
 * `memory.queue-reserve` sets this reserve from the file (Fleet::queue_reserve_), for a fleet whose
 * entries claim whole cards; the tightest value stays 1, since a card with nothing ready opens its
 * next stream's queue on whatever the resident model has left of the card, which is the case this
 * reserve exists to avoid. */
constexpr int64_t kQueueBytes     = 41 * kMiB;
constexpr int     kReserveQueues  = 8;
constexpr int     kMaxQueuesAhead = 24;
/* What a model that needs nearly all of its cards leaves kept (Fleet::close_idle_queues), and what
 * a model leaves on the cards it goes away from; the fleet clamps it to its own reserve. */
constexpr int     kKeepQueues     = 4;
static_assert(kMaxQueuesAhead == 24, "config.cpp bounds memory.queue-reserve at 24, this ceiling");

/* `more` queues opened on card `c` beside the `idle` it keeps; how many were. A stream takes a
 * kept queue before it opens one, so the kept ones are held while the new ones are opened. */
int open_queues(int c, int more, int idle) {
    const int was = dev_current();
    if (more <= 0 || rad_dev_set(c) < 0) return 0;
    std::vector<RadStream> st((size_t)(more + idle), nullptr);
    size_t made = 0;
    while (made < st.size() && rad_stream_create(&st[made], 0) == RAD_OK) ++made;
    const int opened = std::max((int)made - idle, 0);
    if (made < st.size())
        RAD_WARN("fleet: card %d opened %d of %d queues ahead of its streams (%s)", c, opened, more,
                 rad_dev_last_error());
    for (size_t k = 0; k < made; ++k) rad_stream_destroy(st[k]);
    if (was >= 0) (void)rad_dev_set(was);
    return opened;
}

/* A flag raised for the life of a scope. */
struct Raised {
    std::atomic<bool>& f;
    explicit Raised(std::atomic<bool>& x) : f(x) { f.store(true); }
    ~Raised() { f.store(false); }
};

/* A count of work in flight, held for the life of a scope. */
struct InFlight {
    std::atomic<int>& n;
    explicit InFlight(std::atomic<int>& x) : n(x) { n.fetch_add(1); }
    ~InFlight() { n.fetch_sub(1); }
};

/* Set when a background write's thread returns, whichever way it returns. */
struct SetOnExit {
    std::atomic<bool>& e;
    ~SetOnExit() { e.store(true, std::memory_order_release); }
};

/* Re-entrant clock for swap-hold: the outermost wait starts it and clears it on exit. */
struct WaitClock {
    std::atomic<uint64_t>& t;
    bool mine = false;
    explicit WaitClock(std::atomic<uint64_t>& at) : t(at) {
        uint64_t zero = 0;
        mine = t.compare_exchange_strong(zero, rad_mono_ns());
    }
    ~WaitClock() { if (mine) t.store(0); }
};

}  // namespace

std::string unsupported(const FleetConfig& fc) {
    std::vector<RadRustFleetModelStartCfg> ms;
    ms.reserve(fc.models.size());
    for (const ModelEntry& m : fc.models) {
        ms.push_back(RadRustFleetModelStartCfg{
            fsl(m.name), nullptr, 0, m.cfg.tp, m.flex.kv_weight, static_cast<int32_t>(m.park.vram),
        });
    }
    std::string out;
    rad_rust_fleet_unsupported(ms.empty() ? nullptr : ms.data(), ms.size(),
                               fleet_append_str_cb, &out);
    return out;
}

namespace {

int64_t host_available() {
    return rad_rust_fleet_host_available(cgroup_least_room());
}
constexpr int64_t kHostFloor = (int64_t)8 << 30;
/* Host room a fill from the drive leaves for the next load's pools and staging. */
constexpr int64_t kFillSlack = (int64_t)2 << 30;
/* dev_page_promote's unit: the paging chunk. */
constexpr int64_t kPromoteChunk = (int64_t)64 << 20;

class Fleet final {
public:
    explicit Fleet(FleetConfig fc);
    int run();

private:
    friend struct FleetHostFillTestAccess;
    friend struct FleetMemoryTestAccess;
    friend struct FleetSwapHoldTestAccess;
    struct Model;

    /* The broker one load hands its engine: the fleet's grant, for that model. */
    struct LoadBroker final : VramBroker {
        Fleet* f = nullptr;
        Model* m = nullptr;
        int grant(const VramAsk& ask, int64_t* g, std::string* why) override { return f->grant(*m, ask, g, why); }
        bool host_room(int64_t bytes) override {
            return f->load_host_room(*m, bytes, 0, /*reserve=*/true);
        }
        bool host_pools_room() override {
            const int64_t own = m->pools_held.load();
            return f->load_host_room(*m, own, own);
        }
        int64_t host_margin() override {
            return kHostFloor + std::max<int64_t>(f->host_reserve_.load() - m->pools_held.load(), 0);
        }
        int64_t flex_kv_max_tokens() override {
            return m->entry.flex.kv_max_tokens >= 0 ? m->entry.flex.kv_max_tokens : -1;
        }
        bool    flex_grow(const std::vector<int>& c, int64_t b) override { return f->flex_grow(c, b); }
        void    flex_done() override { f->flex_done(); }
        int64_t flex_room(const std::vector<int>& c) override { return f->flex_room(c); }
        int64_t flex_experts_max_bytes() override {
            return m->entry.flex.experts_max_mib >= 0 ? m->entry.flex.experts_max_mib * kMiB : -1;
        }
    };

    /* What a model is doing, at most one thing at a time, so no other work on it starts meanwhile.
     * kEvict: it leaves or gives room (its ttl ran out, an admin park, or another worker taking
     * room from it). */
    enum Op { kIdle = 0, kLoad, kRestore, kEvict, kUnload, kFill, kYield };

    struct Model {
        ModelEntry entry;
        std::shared_ptr<Engine>            engine;
        std::unique_ptr<LoadBroker>        broker;
        std::thread                        serve;
        std::shared_ptr<std::atomic<bool>> ended;
        std::atomic<int>                   op{ kIdle };
        std::atomic<bool>                  waiting{ false };   /* in make_room_waiting */
        std::atomic<bool>                  waiting_host{ false };   /* in load_host_room's wait */
        /* When this model began waiting for room (VRAM or host), 0 while it is not waiting. */
        std::atomic<uint64_t>              wait_since_ns{ 0 };
        /* Loaded by the warm-up and named by no request since (§8.6): its load takes room only
         * from free memory and other such models, and gives up quietly where there is none. */
        std::atomic<bool>                  warm{ false };
        uint64_t                           warm_uses = 0;      /* its uses (leases) when the warm-up began it */
        /* Between its engine's creation and its grant: a load waiting for the bring-up lock that
         * a granting load holds, so never something that grant may wait for. */
        std::atomic<bool>                  starting{ false };
        /* What host_reserve_ counts for this model's load in flight. */
        std::atomic<int64_t>               pools_held{ 0 };
        /* Its grant found the room held by loads still waiting for the bring-up lock it held:
         * the start ends, and the load is asked for again once they are in. */
        std::atomic<bool>                  room_retry{ false };
        int                                room_retries = 0;
        std::thread                        worker;
        uint64_t                           seq = 0;
        /* Under mu_ (HTTP threads read them). */
        std::vector<int> cards, last_cards;
        int64_t     charge = 0;          /* bytes it holds on each card when wholly on the cards */
        int64_t     claim = 0;           /* its grant, or the guess before one */
        /* A one-step model serving with weights read in place from host memory because its cards
         * had no room for them (§7.5): they are not room owed to its cards, and they move on only
         * into free memory. */
        bool        in_place = false;
        double      load_s = 0, park_s = 0, restore_s = 0;
        int64_t     filled = 0;          /* bytes read into host memory from the disk tier, this park */
        int64_t     max_in_flight_override = 0; /* set via POST /admin/models/<name>/max-in-flight */
        uint64_t    promote_ns = 0;      /* when a pass last tried to move its live rest onto the cards */
        double      fill_s = 0;
        /* kYield: what to free on each card, and for whose experts (Fleet::xflex_tick). */
        std::map<int, int64_t> yield_want;
        std::string yield_for;
        uint64_t    yield_ns = 0;         /* when it was last asked to yield */
        int64_t     loads = 0, unloads = 0, failures = 0, parks = 0, restores = 0;
        std::string error;
        bool        resident = false;    /* serving */
        bool        parked = false;      /* held, with part or all of it off the cards */
        std::map<int, int64_t> out;      /* parked: bytes off each card */
        uint64_t    parked_ns = 0;
        uint64_t    on_ns = 0;            /* when it last came onto its cards (load or restore) */
        /* Seconds its last page-in took: with what a park would write, a model whose way out and
         * back costs more than loading it again unloads instead of parking (Fleet::park). */
        double      trip_s = 0;
        /* memory.disk-tier: the background write of its parked host copies (dev_page_spill). */
        std::thread spill;
        std::shared_ptr<std::atomic<bool>> spill_abort, spill_done;
        std::shared_ptr<std::atomic<bool>> spill_end;   /* its thread has returned, done or not */

        /* Fresh flags for a new background write. */
        void new_spill_flags() {
            spill_abort = std::make_shared<std::atomic<bool>>(false);
            spill_done = std::make_shared<std::atomic<bool>>(false);
            spill_end = std::make_shared<std::atomic<bool>>(false);
        }
        /* Its background work (a spill, or a live restore's rest moving on) is still running. */
        bool spilling() const {
            return spill.joinable() && spill_end && !spill_end->load(std::memory_order_acquire);
        }
        /* The most of it parked off any one card. */
        int64_t most_out() const {
            int64_t o = 0;
            for (auto& [c, n] : out) o = std::max(o, n);
            return o;
        }
    };

    /* A load in flight: its claim on each card until its start returns, less what its engine has
     * allocated so far (dev_owner_bytes), so other loads and restores do not plan into it. */
    struct Reservation { const Model* m = nullptr; int owner = 0; std::vector<int> cards; int64_t claim = 0; };

    void   loop();
    Model* find(const std::string& name);
    void   demand(const std::string& name);
    void   post(std::function<void()> f);
    bool   start_op(Model& m, int op);
    void   load_op(Model& m);
    void   restore_op(Model& m);
    void   park_op(Model& m, const std::string& why);
    void   fill_op(Model& m);
    bool   quiet();
    void   warm_tick();
    void   fill_tick();
    void   promote_tick();
    /* An idle model makes way for a busy tiered model's experts (§6.7). */
    void   xflex_tick();
    void   yield_op(Model& m);
    int    grant(Model& m, const VramAsk& ask, int64_t* grant, std::string* why);
    bool   flex_grow(const std::vector<int>& cards, int64_t bytes);
    void   flex_done() { flex_landing_.fetch_sub(1, std::memory_order_acq_rel); }
    void   settle_flex();
    int64_t flex_room(const std::vector<int>& cards);

    /* Room decisions; under room_mu_. */
    int    make_room(Model& m, const std::map<int, int64_t>& need, std::string* why);
    /* make_room, retried while what stands in the way is passing (another model loading,
     * restoring or leaving on those cards, or its reserved room), up to the load timeout (or
     * `max_ms`, when shorter). Called without room_mu_ held. `commit` runs under the room lock in
     * the same hold as the make_room that found the room, so no other load can take that room
     * before the caller's reservation says it is taken. */
    int    make_room_waiting(Model& m, const std::map<int, int64_t>& need, std::string* why,
                             const std::function<void()>& commit = {}, int64_t max_ms = -1);
    /* 2: something on those cards is passing (a load, restore or park in flight, reserved room, a
     * model inside its quantum); 1: only other models waiting for room are; 0: nothing. */
    int    passing_on(const Model& m, const std::map<int, int64_t>& need);
    /* Whether `m`, on its cards and serving, is inside its quantum: the time it keeps its cards
     * against other models' demands once it came on, so a model under load serves a batch
     * instead of giving its cards back for each request of another (ping-pong). Four times what
     * coming back costs it, within [5 s, 30 s]. */
    bool   in_quantum(const Model& m, const server::Front::Activity& a, uint64_t now) const;
    /* in_quantum, or swap-hold: `m` is busy and `waiter` has waited less than swap-hold. */
    bool   swap_held(const Model& m, const server::Front::Activity& a, const Model* waiter, uint64_t now) const;
    bool   take_from(Model& victim, const std::map<int, int64_t>& want, const std::string& why);
    bool   unload(Model& m, int64_t drain_ms, const std::string& why);
    /* 1 when `want` left, 0 when less could leave (nothing more to page out), -1 when the model
     * should unload instead (a park would cost more than its reload) or the park failed. */
    int    park(Model& m, const std::map<int, int64_t>& want, const std::string& why);
    void   reclaim_flex(const Model& m, const std::map<int, int64_t>& need);
    /* Host room for `need` bytes: kept copies go, then parked copies already on disk. With `force`
     * (a load about to pin its pools), parked copies not yet on disk are written there at once,
     * or their models unload without a disk tier. */
    /* `own` is what `need` may draw on of the reservation that counts it already. */
    bool   make_host_room(int64_t need, const Model* keep, bool force = false, bool unload_parked = false,
                          bool take_busy = false, int64_t own = 0, bool evict = true);
    /* Parked models give back their snapshot stores, in `parked` order, until `need` is free. */
    bool   release_spares(const std::vector<Model*>& parked, int64_t need);
    bool   load_host_room(Model& m, int64_t need, int64_t own = 0, bool reserve = false);
    bool   loading_beside(const Model& m);
    bool   alone_on_host(const Model& m);
    int64_t host_held();
    int64_t host_room();
    void   join_spill(Model& m);
    void   start_spill(Model& m);
    /* The chunks a live restore left in host memory move onto the cards, in the background. */
    void   start_promote(Model& m);
    void   refresh_out(Model& m);
    void   wait_pages(const std::map<int, int64_t>& before, const std::map<int, int64_t>& expect);
    void   trim_spares(const std::vector<int>& cards);
    bool   card_quiet(int card, const Model* but);
    /* Whether an op can put work on a card the model is not already on. */
    static bool op_may_place(int op);
    int    close_idle_queues(const Model& m, const std::map<int, int64_t>& need);
    void   reopen_queues(const std::vector<int>& cards);
    /* A model that leaves cards quiet closes their kept queues back to `keep`; the number closed. */
    int    trim_quiet_queues(Model& m, const std::vector<int>& cards, int keep, const char* why);

    void   fail(Model& m, const std::string& why);
    bool   choose_cards(Model& m, const Config& cfg, std::vector<int>* out, std::string* why);
    /* The cards `m` may be placed on: its own list (models.NAME.cards), else the fleet's
     * auto-placement pool (discrete cards when discrete cards exist, so an iGPU is never auto-
     * chosen beside a dGPU unless a model explicitly pins it). */
    const std::vector<int>& default_cards() const {
        return auto_cards_.empty() ? cards_ : auto_cards_;
    }
    const std::vector<int>& cards_of(const Model& m) const {
        return m.entry.cards.empty() ? default_cards() : m.entry.cards;
    }
    std::vector<int> startup_queue_cards() const {
        std::vector<int> pinned;
        for (const ModelEntry& e : fc_.models)
            pinned.insert(pinned.end(), e.cards.begin(), e.cards.end());
        const size_t n = rad_rust_fleet_startup_queue_cards(
            cards_.empty() ? nullptr : cards_.data(), cards_.size(),
            auto_cards_.empty() ? nullptr : auto_cards_.data(), auto_cards_.size(),
            pinned.empty() ? nullptr : pinned.data(), pinned.size(),
            nullptr, 0);
        std::vector<int> out(n);
        if (n > 0) {
            rad_rust_fleet_startup_queue_cards(
                cards_.empty() ? nullptr : cards_.data(), cards_.size(),
                auto_cards_.empty() ? nullptr : auto_cards_.data(), auto_cards_.size(),
                pinned.empty() ? nullptr : pinned.data(), pinned.size(),
                out.data(), out.size());
        }
        return out;
    }
    std::string arch_of(int card) const {
        auto it = card_arch_.find(card);
        return it == card_arch_.end() ? std::string() : it->second;
    }
    std::vector<std::vector<int>> group_by_arch(const std::vector<int>& cards) const {
        std::vector<RadRustFleetArchCard> arches;
        arches.reserve(card_arch_.size());
        for (const auto& [c, a] : card_arch_) arches.push_back(RadRustFleetArchCard{ c, fsl(a) });
        std::vector<std::vector<int>> groups;
        auto cb = [](void* ctx, const int32_t* p, size_t n) {
            static_cast<std::vector<std::vector<int>>*>(ctx)->emplace_back(p, p + n);
        };
        rad_rust_fleet_group_by_arch(
            cards.empty() ? nullptr : cards.data(), cards.size(),
            arches.empty() ? nullptr : arches.data(), arches.size(),
            cb, &groups);
        return groups;
    }
    std::vector<CardRoom> rooms();
    /* The bytes a model may still claim on `card`: free past the headroom and what is pending. */
    int64_t room_on(int card);
    int64_t headroom_on(int card) const;
    int64_t pending_on(int card);
    /* rooms() covers `need` on every card in it, without anything leaving. */
    bool   fits_free(const std::map<int, int64_t>& need);
    /* The least room on any of `cards`. */
    int64_t free_room(const std::vector<int>& cards);
    std::vector<Resident> residents(const Model* except);
    void   reap();
    void   ttl_tick();
    std::string reload();
    void   stop_all();
    void   add_routes();
    /* Whether `q`'s caller may reach the fleet's admin routes: everyone who pays the api key, or
     * -- keyless -- the local operator on the three-leg rule (loopback, no foreign Origin, pinned
     * Host). One predicate, read by add_routes' guard and the front's operator rule alike. */
    bool   operator_ok(const server::HttpRequest& q) const;
    json   status();
    void   history_loop();
    json   placement(const std::string& name);
    std::string describe(const std::string& name);
    /* Adapters a resident model serves from memory: the names /v1/models lists as its cards. */
    std::vector<std::string> adapters_of(const std::string& name);
    std::string metrics();
    std::vector<std::string> group_partners(const std::string& name, Group::Kind kind) const;
    void   keep_partners(const Model& m, std::vector<Resident>* res) const;
    std::vector<size_t> exclusive_victims(const Model& m);
    int64_t free_on(int card) const;
    bool   use_broker() const { return models_.size() > 1; }

    /* The configuration, read and replaced by the scheduler thread (and the load workers it joins
     * before a reload swaps it). Other threads read only `view_` and `op_`. */
    FleetConfig       fc_;
    /* What the HTTP threads read of fc_. `op_` never changes (reload refuses a server: change), so
     * the per-request operator rule reads it without a lock; `view_` changes on reload. */
    struct OperatorView {
        std::string              host, api_key;
        std::vector<std::string> allow_hosts;
        bool                     keyless_remote_access = false;
    };
    struct View {
        std::vector<Group> groups;
        std::string        disk_tier, path;
        int64_t            load_timeout_ms = 0;
    };
    const OperatorView op_;
    mutable std::mutex view_mu_;
    View               view_;
    View   view() const { std::lock_guard<std::mutex> lk(view_mu_); return view_; }
    void   publish_view();
    /* The dashboard's hour of history (server/history.h), sampled by history_loop(). */
    server::History   history_;
    const std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now();
    server::Front     front_;
    std::vector<int>  cards_;                /* all usable cards in the fleet (incl. iGPU for pinning) */
    std::vector<int>  auto_cards_;           /* default pool for unpinned models (discrete-only when any dGPU exists) */
    std::map<int, std::string> card_arch_;   /* card ordinal -> RadDeviceProps::arch */
    int64_t           headroom_ = 96 * kMiB;
    /* memory.queue-reserve: what each card holds ready, and the most an offload or a last-resort
     * trim leaves behind (never more than the reserve, so a small reserve means small standing
     * holdings rather than a reserve the trims overshoot). */
    int               queue_reserve_ = kReserveQueues;
    int               queue_keep_    = kKeepQueues;
    /* §8.6: the models still to warm, in order (under mu_; the scheduler thread changes it). */
    std::deque<std::string> warm_;
    std::string             warming_;     /* the one loading now, under mu_ */
    std::atomic<uint64_t>   fill_wait_ns_{ 0 };   /* no host fill before this (rad_mono_ns) */
    uint64_t                xflex_ns_ = 0;        /* xflex_tick's last pass */
    int64_t                 warm_unloads_ = -1;   /* unloads when the warm-up began */
    int64_t           host_budget_ = 0;    /* memory.host-mib, or 75% of the host: all pinned memory */
    std::atomic<int64_t> host_reserve_{0}; /* host memory loads in flight will pin */
    std::atomic<int>  loads_in_flight_{0};
    std::atomic<uint64_t> seq_{0};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::recursive_mutex room_mu_;
    std::mutex          flex_mu_;
    std::atomic<int>    flex_landing_{0};   /* flex_grow grants not yet backed (flex_done) */
    std::vector<std::unique_ptr<Model>> models_;
    std::vector<std::string>            demands_;
    std::deque<std::function<void()>>   cmds_;
    std::vector<Reservation>            reserved_;   /* under mu_ */
};

Fleet::Fleet(FleetConfig fc)
    : fc_(std::move(fc)),
      op_{ fc_.models.front().cfg.host, fc_.models.front().cfg.api_key,
           fc_.models.front().cfg.allow_hosts, fc_.models.front().cfg.keyless_remote_access },
      front_(transport_options(fc_), fc_.keepalive_ms) {
    publish_view();
    dev_stuck_exit_ms.store(fc_.stuck_exit_ms, std::memory_order_relaxed);
    dev_pinned_numa_node.store(fc_.pinned_numa_node, std::memory_order_relaxed);
    if (fc_.pinned_numa_node >= 0)
        RAD_INFO("memory: pinned host memory prefers NUMA node %d (memory.pinned-numa-node), "
                 "not the node nearest each card", fc_.pinned_numa_node);
    bool any = false;
    int64_t head = 0;
    for (const ModelEntry& e : fc_.models) {
        models_.push_back(std::make_unique<Model>());
        models_.back()->entry = e;
        if (!e.cfg.given.count("--gpu-memory-mib")) {
            head = std::max(head, e.cfg.gpu_headroom_mib * kMiB);
            any = true;
        }
    }
    if (any) headroom_ = head;
    if (fc_.queue_reserve > 0) {
        queue_reserve_ = (int)std::min<int64_t>(fc_.queue_reserve, kMaxQueuesAhead);
        queue_keep_ = std::min(kKeepQueues, queue_reserve_);
    }
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    const int64_t phys = pages > 0 && page > 0 ? (int64_t)pages * page : 0;
    host_budget_ = rad_rust_fleet_host_budget(fc_.host_mib, phys, cgroup_least_room());
}

void Fleet::publish_view() {
    View v{ fc_.groups, fc_.disk_tier, fc_.path, fc_.load_timeout_ms };
    std::lock_guard<std::mutex> lk(view_mu_);
    view_ = std::move(v);
}

Fleet::Model* Fleet::find(const std::string& name) {
    for (auto& m : models_)
        if (m->entry.name == name) return m.get();
    return nullptr;
}

void Fleet::demand(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    if (std::find(demands_.begin(), demands_.end(), name) == demands_.end()) demands_.push_back(name);
    cv_.notify_all();
}

void Fleet::post(std::function<void()> f) {
    std::lock_guard<std::mutex> lk(mu_);
    cmds_.push_back(std::move(f));
    cv_.notify_all();
}

int64_t Fleet::free_on(int card) const {
    RadDeviceProps p{};
    if (rad_dev_props(card, &p) < 0) return 0;
    return p.vram_free;
}

int64_t Fleet::pending_on(int card) {
    int64_t n = 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const Reservation& r : reserved_)
        if (std::find(r.cards.begin(), r.cards.end(), card) != r.cards.end())
            n += std::max<int64_t>(r.claim - (r.owner ? dev_owner_bytes(r.owner, card) : 0), 0);
    /* A serving model's chunks still read from host memory are on their way back to this card,
     * unless they stay there until free memory takes them (in place, §7.5). */
    for (const auto& m : models_)
        if (m->engine && m->resident && !m->parked && !m->in_place)
            n += dev_page_live_bytes(m->engine->owner(), card);
    return n;
}

int64_t fleet_mem_total_bytes() {
    static const int64_t cached = []() -> int64_t {
        int64_t tot = -1;
        rad_rust_fleet_meminfo(&tot, nullptr);
        return tot;
    }();
    return cached;
}

int64_t Fleet::headroom_on(int card) const {
    const auto it = fc_.card_headroom_mib.find(card);
    const bool has_ov = it != fc_.card_headroom_mib.end();
    const bool integ = dev_integrated(card);
    return rad_rust_fleet_headroom_on(has_ov, has_ov ? it->second : 0, headroom_, integ,
                                      integ ? fleet_mem_total_bytes() : -1);
}

int64_t Fleet::room_on(int card) {
    return std::max<int64_t>(free_on(card) - headroom_on(card) - pending_on(card), 0);
}

std::vector<CardRoom> Fleet::rooms() {
    std::vector<CardRoom> v;
    for (int c : cards_) v.push_back({ c, room_on(c) });
    return v;
}

bool Fleet::fits_free(const std::map<int, int64_t>& need) {
    for (const CardRoom& r : rooms())
        if (const auto it = need.find(r.card); it != need.end() && it->second > r.free) return false;
    return true;
}

int64_t Fleet::free_room(const std::vector<int>& cards) {
    int64_t n = INT64_MAX;
    for (const CardRoom& r : rooms())
        if (std::find(cards.begin(), cards.end(), r.card) != cards.end()) n = std::min(n, r.free);
    return n == INT64_MAX ? 0 : n;
}

std::vector<Resident> Fleet::residents(const Model* except) {
    std::vector<Resident> v;
    const uint64_t now = rad_mono_ns();
    /* The Front's activity is read without mu_ held: the Front calls demand() under its own lock,
     * so taking the two the other way round could deadlock. */
    std::vector<server::Front::Activity> act(models_.size());
    for (size_t i = 0; i < models_.size(); ++i) act[i] = front_.activity(models_[i]->entry.name);
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < models_.size(); ++i) {
        const Model& m = *models_[i];
        if (&m == except || !m.engine || (!m.resident && !m.parked)) continue;
        if (m.op.load() != kIdle) continue;   /* busy with work of its own */
        const server::Front::Activity& a = act[i];
        Resident r;
        r.id = i;
        r.cards = m.cards;
        /* A parked model gives only what of it is still pageable on each card: the rest is small
         * allocations that leave only with the whole model (make_room's last resort). */
        const std::map<int, int64_t> mapped =
            m.parked ? dev_page_mapped_bytes(m.engine->owner()) : std::map<int, int64_t>{};
        for (int c : m.cards) {
            const auto it = mapped.find(c);
            /* Weights read in place are not on the card, and not owed to it. */
            const int64_t away = m.in_place ? dev_page_live_bytes(m.engine->owner(), c) : 0;
            r.charges.push_back(m.parked ? (it == mapped.end() ? 0 : it->second)
                                         : m.charge + m.engine->flex_bytes() - away);
        }
        r.charge = r.charges.empty() ? 0 : r.charges[0];
        r.parked = m.parked;
        r.priority = m.entry.priority;
        r.pin = m.entry.pin;
        r.busy = a.leases > 0 || a.waiting > 0;
        r.keep = swap_held(m, a, except, now);
        r.idle_s = a.last_used_ns && now > a.last_used_ns ? (double)(now - a.last_used_ns) * 1e-9 : 0;
        r.restore_s = m.parked ? std::max(m.restore_s, 0.1) : (m.load_s > 0 ? m.load_s : 5.0);
        v.push_back(r);
    }
    /* A together group leaves as one (docs/MULTIMODEL.md §8.5). */
    for (const Group& g : fc_.groups) {
        if (g.kind != Group::Kind::Together) continue;
        std::vector<size_t> at;
        for (size_t i = 0; i < v.size(); ++i)
            if (std::find(g.members.begin(), g.members.end(), models_[v[i].id]->entry.name) !=
                g.members.end())
                at.push_back(i);
        if (at.size() < 2) continue;
        Resident u = v[at[0]];
        u.members.clear();
        u.charges.clear();
        u.cards.clear();
        std::map<int, int64_t> per;
        for (size_t i : at) {
            const Resident& r = v[i];
            const std::vector<size_t> ids = unit_ids(r);
            u.members.insert(u.members.end(), ids.begin(), ids.end());
            for (int c : r.cards) per[c] += r.gives(c);
            u.priority = std::max(u.priority, r.priority);
            u.pin = u.pin || r.pin;
            u.busy = u.busy || r.busy;
            u.parked = u.parked && r.parked;
            u.idle_s = std::min(u.idle_s, r.idle_s);
            if (i != at[0]) u.restore_s += r.restore_s;
        }
        for (auto& [c, b] : per) { u.cards.push_back(c); u.charges.push_back(b); }
        for (size_t k = at.size(); k-- > 0;) v.erase(v.begin() + (long)at[k]);
        v.push_back(u);
    }
    return v;
}

void Fleet::keep_partners(const Model& m, std::vector<Resident>* res) const {
    const std::vector<std::string> partners = group_partners(m.entry.name, Group::Kind::Together);
    for (Resident& r : *res) {
        for (size_t id : unit_ids(r))
            if (std::find(partners.begin(), partners.end(), models_[id]->entry.name) != partners.end())
                r.keep = true;
    }
}

std::vector<std::string> Fleet::group_partners(const std::string& name, Group::Kind kind) const {
    std::vector<std::string> out;
    for (const Group& g : fc_.groups) {
        if (g.kind != kind) continue;
        if (std::find(g.members.begin(), g.members.end(), name) == g.members.end()) continue;
        for (const std::string& o : g.members)
            if (o != name && std::find(out.begin(), out.end(), o) == out.end()) out.push_back(o);
    }
    return out;
}

std::vector<size_t> Fleet::exclusive_victims(const Model& m) {
    std::vector<size_t> forced;
    std::lock_guard<std::mutex> lk(mu_);
    for (const std::string& p : group_partners(m.entry.name, Group::Kind::Exclusive))
        for (size_t i = 0; i < models_.size(); ++i)
            if (models_[i]->entry.name == p && models_[i]->engine && !models_[i]->parked)
                forced.push_back(i);
    return forced;
}

bool Fleet::choose_cards(Model& m, const Config& cfg, std::vector<int>* out, std::string* why) {
    const std::vector<int>& may = cards_of(m);
    std::vector<RadRustFleetArchCard> arches;
    arches.reserve(card_arch_.size());
    for (const auto& [c, a] : card_arch_) arches.push_back(RadRustFleetArchCard{ c, fsl(a) });

    std::vector<CardRoom> all_rooms;
    std::vector<RadRustFleetCardRoom> rrooms;
    std::vector<Resident> res;
    std::vector<RadRustFleetResident> rres;
    std::vector<std::vector<int64_t>> res_charges;
    std::vector<size_t> forced;
    int64_t guess = 0;
    if (use_broker()) {
        all_rooms = rooms();
        for (const CardRoom& c : all_rooms) rrooms.push_back(RadRustFleetCardRoom{ c.card, c.free });
        guess = first_guess(m.claim, cfg);
        res = residents(&m);
        keep_partners(m, &res);
        forced = exclusive_victims(m);
        res_charges.resize(res.size());
        rres.reserve(res.size());
        for (size_t i = 0; i < res.size(); ++i) {
            const Resident& r = res[i];
            res_charges[i].reserve(r.cards.size());
            for (int c : r.cards) res_charges[i].push_back(r.gives(c));
            rres.push_back(RadRustFleetResident{
                r.id,
                r.cards.empty() ? nullptr : r.cards.data(),
                res_charges[i].empty() ? nullptr : res_charges[i].data(),
                r.cards.size(),
                r.members.empty() ? nullptr : r.members.data(),
                r.members.size(),
                r.charge, r.priority, r.pin, r.keep, r.busy, r.parked, r.idle_s, r.restore_s,
            });
        }
    }

    const int tp = std::max(cfg.tp, 1);
    std::vector<int32_t> chosen((size_t)tp);
    size_t chosen_len = 0;
    std::string err_why;
    const bool ok = rad_rust_fleet_choose_cards(
        may.empty() ? nullptr : may.data(), may.size(),
        arches.empty() ? nullptr : arches.data(), arches.size(),
        cfg.tp, use_broker(),
        rrooms.empty() ? nullptr : rrooms.data(), rrooms.size(),
        rres.empty() ? nullptr : rres.data(), rres.size(),
        forced.empty() ? nullptr : forced.data(), forced.size(),
        m.last_cards.empty() ? nullptr : m.last_cards.data(), m.last_cards.size(),
        guess, m.entry.priority,
        chosen.data(), chosen.size(), &chosen_len,
        fleet_append_str_cb, &err_why);
    if (!ok) {
        if (why) *why = std::move(err_why);
        return false;
    }
    out->assign(chosen.begin(), chosen.begin() + (long)chosen_len);
    return true;
}

int64_t Fleet::flex_room(const std::vector<int>& cards) {
    bool any_waiting = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& m : models_)
            if (m->waiting.load(std::memory_order_acquire)) { any_waiting = true; break; }
    }
    std::vector<int64_t> avail;
    avail.reserve(cards.size());
    for (int c : cards) avail.push_back(free_on(c) - (headroom_on(c) + 512 * kMiB) - pending_on(c));
    return rad_rust_fleet_flex_room(loads_in_flight_.load(std::memory_order_acquire), any_waiting,
                                    avail.empty() ? nullptr : avail.data(), avail.size());
}

bool Fleet::flex_grow(const std::vector<int>& cards, int64_t bytes) {
    std::lock_guard<std::mutex> lk(flex_mu_);
    if (bytes <= 0 || flex_room(cards) < bytes) return false;
    flex_landing_.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

/* A load or restore, its in-flight count raised (flex_room refuses from then on): growth granted
 * before that is still being backed, and the free memory the room plan reads does not show it yet.
 * The lock orders this after any grant under way; a grant after it sees the count and refuses. */
void Fleet::settle_flex() {
    { std::lock_guard<std::mutex> lk(flex_mu_); }
    const auto t0 = std::chrono::steady_clock::now();
    while (flex_landing_.load(std::memory_order_acquire) > 0 && secs_since(t0) < 2.0)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

/* ------------------------------------------------------------------ room */

void Fleet::wait_pages(const std::map<int, int64_t>& before, const std::map<int, int64_t>& expect) {
    /* The driver returns a freed buffer's pages once its fences have signalled, on a worker of
     * its own, so the card's free figure trails the frees by up to a second or so. The next
     * decision reads that figure, so wait for nine tenths of what each card gave (at most two
     * seconds). Only cards that gave a paging chunk or more are waited on: another model's
     * allocation lowers the free figure of a card this one gave nothing on, and that never comes
     * back, and the few MiB a fully parked model still held (16 MiB of Hunyuan3D-2's 5 GiB) are
     * within what the others move the figure by, so waiting for them ran out the two seconds. */
    constexpr int64_t kWorthWaiting = (int64_t)64 << 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        bool back = true;
        for (auto& [c, e] : expect) {
            const auto it = before.find(c);
            if (e >= kWorthWaiting && it != before.end() && free_on(c) < it->second + e * 9 / 10)
                back = false;
        }
        if (back || secs_since(t0) > 2.0) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

/* The spare device memory the backend kept from parks on `cards` (it counts as free) back to the
 * driver, and the free figure waited for as after a park. Before a fresh load, whose runtime
 * allocates outside the elastic calls, and after a page-in, which took what it could use. */
void Fleet::trim_spares(const std::vector<int>& cards) {
    std::map<int, int64_t> before, gave;
    for (int c : cards) {
        const int64_t f = free_on(c);
        const int64_t g = dev_vmem_trim(c);
        if (g > 0) { before[c] = f - g; gave[c] = g; }
    }
    if (!gave.empty()) wait_pages(before, gave);
}

/* Card `c` holds the fleet's queue reserve again, as far as its free room goes; under room_mu_.
 * Before a load, whose room is made and not yet taken, and at the start. */
void Fleet::reopen_queues(const std::vector<int>& cards) {
    if (fc_.models.size() < 2) return;
    for (int c : cards) {
        int open = 0, idle = 0;
        dev_stream_counts(c, &open, &idle);
        const int more = rad_rust_fleet_reopen_queues_count(queue_reserve_, open, idle, room_on(c));
        if (more <= 0) continue;
        const int n = open_queues(c, more, idle);
        if (n > 0)
            RAD_INFO("fleet: card %d: %d queue(s) opened ahead of its next streams (%d open now)",
                     c, n, open + n);
    }
}

/* Whether an op of a model's can put work on a card it is not already on. Only a load or a
 * restore chooses cards, and while either is in flight the cards it chose are not yet known, so
 * both answer for every card. A park, an unload, a yield, a fill or a promote works on the cards
 * the model already holds. */
bool Fleet::op_may_place(int op) {
    return op == kLoad || op == kRestore;
}

/* Whether a queue of card `c` may be destroyed now, model `but` (null: no model) aside: which is
 * what the two queue trims ask, and nothing else. Under room_mu_, which a load or a return needs
 * before it takes room.
 *
 * Deliberately narrow: an op on another card (a park, unload, yield or fill elsewhere) must not
 * hold this card's kept queues closed, or a full-card claim loses its queue reserve. A parked
 * model does not answer either: it holds no streams, and no trim goes below kKeepQueues, which is
 * more than its restore's streams take.
 *
 * What does answer for the card: a model in bring-up, which opens its streams there now; a load or
 * a restore in flight, whose cards are not yet known; and a resident engine with a rank there. The
 * device answers for the rest - a_stream_trim destroys nothing while any queue of the card holds a
 * packet (core/device/aql.cpp). */
bool Fleet::card_quiet(int c, const Model* but) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& o : models_) {
        if (o.get() == but) continue;
        if (o->starting.load()) return false;
        const bool near = o->cards.empty() ||
                          std::find(o->cards.begin(), o->cards.end(), c) != o->cards.end();
        if (const int op = o->op.load(); op != kIdle && (op_may_place(op) || near)) return false;
        if (o->engine && !o->parked && near) return false;
    }
    return true;
}

/* The last thing `m` can be given on the cards it is short on: their kept queues, closed down to
 * kKeepQueues; the number closed. MiniMax-H3 takes 29.2 GiB of a 31.9 GiB card and its plugin
 * 1.4 GiB more, so with eight kept queues on the card and what earlier models left behind there
 * it was refused although every other model had unloaded for it. Closing a queue beside a busy
 * one can reset the card (core/device/aql.cpp, g_spare), so only where `m` is the one model that
 * could launch there, and it is stopped at its grant; the device refuses while any queue of the
 * card holds a packet. The next load opens them again (reopen_queues). */
int Fleet::close_idle_queues(const Model& m, const std::map<int, int64_t>& need) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    int n = 0;
    std::vector<int> closed;
    for (auto& [c, bytes] : need) {
        if (room_on(c) >= bytes || !card_quiet(c, &m)) continue;
        if (const int k = dev_stream_trim(c, queue_keep_); k > 0) {
            n += k;
            closed.push_back(c);
        }
    }
    if (n > 0)
        RAD_INFO("model %s: %d kept queue(s) closed on card(s) %s for the room they held (%s)",
                 m.entry.name.c_str(), n, cards_str(closed).c_str(),
                 humanb((int64_t)n * kQueueBytes).c_str());
    return n;
}

/* Card `c`'s kept queues, closed down to `keep` while nothing can launch on it; the number
 * closed, over `cards`. `m` is the model that just left (it answers for nothing on them). */
int Fleet::trim_quiet_queues(Model& m, const std::vector<int>& cards, int keep, const char* why) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    int n = 0;
    std::vector<int> closed;
    for (int c : cards)
        if (card_quiet(c, &m)) {
            const int k = dev_stream_trim(c, keep);
            if (k > 0) {
                n += k;
                closed.push_back(c);
            }
        }
    if (n > 0)
        RAD_INFO("model %s: %s, %d kept queue(s) closed on card(s) %s (%s of the cards left free, "
                 "%d kept for the next streams)",
                 m.entry.name.c_str(), why, n, cards_str(closed).c_str(),
                 humanb((int64_t)n * kQueueBytes).c_str(), keep);
    return n;
}

void Fleet::refresh_out(Model& m) {
    std::map<int, int64_t> out = m.engine ? dev_page_out_bytes(m.engine->owner()) : std::map<int, int64_t>{};
    std::lock_guard<std::mutex> lk(mu_);
    m.out = out;
}

/* Two passes. The experts' flex of any model goes first, whatever its priority: it grew into
 * memory nobody held, and giving it back is an address change for each unit (§6.7). Then the
 * caches' flex of models of no higher priority, as §6.4 orders it. */
void Fleet::reclaim_flex(const Model& m, const std::map<int, int64_t>& need) {
    auto short_by = [&] {
        int64_t sh = 0;
        for (auto& [c, n] : need) sh = std::max(sh, n - room_on(c));
        return sh;
    };
    int64_t sh = short_by();
    for (int pass = 0; pass < 2 && sh > 0; ++pass) {
        const bool experts = pass == 0;
        std::vector<size_t> idxs;
        std::vector<int32_t> prios, leases;
        for (size_t i = 0; i < models_.size(); ++i) {
            Model& o = *models_[i];
            if (&o == &m || !o.engine || o.parked || !o.resident || o.op.load() != kIdle) continue;
            if (experts ? o.engine->expert_flex_bytes() <= 0
                        : o.entry.priority > m.entry.priority || o.engine->flex_bytes() <= 0)
                continue;
            if (touches(o.cards, need)) {
                idxs.push_back(i);
                prios.push_back(o.entry.priority);
                leases.push_back((int32_t)front_.activity(o.entry.name).leases);
            }
        }
        rad_rust_fleet_sort_reclaim_flex(idxs.data(), prios.data(), leases.data(), idxs.size());
        for (size_t idx : idxs) {
            Model* o = models_[idx].get();
            if (sh <= 0) break;
            const bool preempt = !experts && o->entry.priority < m.entry.priority;
            const int64_t got = o->engine->flex_release(sh, preempt, 10000, /*kv=*/!experts);
            if (got < 0) {
                RAD_WARN("model %s: flex recall failed; no released memory is credited: %s",
                         o->entry.name.c_str(), rad_strerror((int)got));
                continue;
            }
            if (got > 0)
                RAD_INFO("model %s: gave back %s of its %s flex for %s", o->entry.name.c_str(),
                         humanb(got).c_str(), experts ? "experts'" : "cache's", m.entry.name.c_str());
            for (int i = 0; i < 100 && short_by() > sh - got * 9 / 10; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            sh = short_by();
        }
    }
}

/* `need` bytes free on each card of the map for `m`: flex first, then the policy's models leave,
 * each only as much as is still missing (docs/MULTIMODEL.md §7: partial parking). */
int Fleet::make_room(Model& m, const std::map<int, int64_t>& need, std::string* why) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    reclaim_flex(m, need);
    std::vector<int> cards;
    int64_t worst = 0;
    for (auto& [c, n] : need) { cards.push_back(c); worst = std::max(worst, n); }
    auto shortfall = [&] {
        std::map<int, int64_t> sh;
        for (const CardRoom& r : rooms())
            if (need.count(r.card)) {
                const int64_t s = need.at(r.card) - r.free;
                if (s > 0) sh[r.card] = s;
            }
        return sh;
    };
    std::vector<size_t> forced = exclusive_victims(m);
    /* A warm load (§8.6) displaces only other warm models: a model a request has used stays. */
    const bool warm = m.warm.load();
    if (warm)
        for (size_t v : forced)
            if (!models_[v]->warm.load()) {
                *why = models_[v]->entry.name + " is in use and shares an exclusive group with it";
                return RAD_E_NOMEM;
            }
    bool emptying = false;
    for (int attempt = 0; attempt < 6; ++attempt) {
        std::map<int, int64_t> sh = shortfall();
        if (sh.empty() && forced.empty()) return RAD_OK;
        std::vector<Resident> res = residents(&m);
        keep_partners(m, &res);
        if (warm)
            for (Resident& r : res)
                for (size_t id : unit_ids(r))
                    if (!models_[id]->warm.load()) r.keep = true;
        RoomPlan plan;
        std::string w;
        if (!plan_room(rooms(), res, (int)cards.size(), worst, m.entry.priority, forced, {}, &cards,
                       &plan, &w, &need)) {
            std::string staying;
            for (const Resident& r : res)
                if (r.pin || r.keep || r.priority > m.entry.priority)
                    staying += (staying.empty() ? "" : ", ") + models_[r.id]->entry.name;
            *why = "it needs " + std::to_string((worst + kMiB - 1) / kMiB) + " MiB on card(s) " +
                   cards_str(cards) + " and that much cannot be made free there" +
                   (staying.empty() ? std::string() : "; staying: " + staying);
            /* By the ledger the models that may leave do not hold enough. A model also holds
             * memory the ledger does not give it back for (what a park leaves of it on the card,
             * its plugin's own buffers), which comes free only when it unloads: a model that
             * needs nearly all of its cards, MiniMax-H3's 29.2 GiB of 31.9, was refused beside
             * ten parked models that held under a GiB each. With nothing staying, every model on
             * these cards parks and the last resort below unloads them before the demand fails.
             * For a warm load nothing stays only when every model here is itself warm (the rest
             * are kept above), so it takes the same step over them. */
            if (!staying.empty()) return RAD_E_NOMEM;
            for (const Resident& r : res)
                for (size_t id : unit_ids(r)) {
                    Model& victim = *models_[id];
                    if (!victim.engine || victim.parked || !touches(victim.cards, need)) continue;
                    int expect = kIdle;
                    if (!victim.op.compare_exchange_strong(expect, kEvict)) continue;
                    (void)take_from(victim, {}, "making room for " + m.entry.name);
                    victim.op.store(kIdle);
                }
            emptying = true;
            break;
        }
        bool moved = false;
        for (size_t v : plan.victims) {
            Model& victim = *models_[v];
            const bool must = std::find(forced.begin(), forced.end(), v) != forced.end();
            sh = shortfall();
            if (sh.empty() && !must) break;
            /* What it gives: the shortfall on its cards, a little over so the next decision is not
             * a granule short; all of it when an exclusive group sends it away. */
            std::map<int, int64_t> want;
            if (!must)
                for (int c : victim.cards)
                    if (sh.count(c)) want[c] = sh[c] + 256 * kMiB;
            int expect = kIdle;
            if (!victim.op.compare_exchange_strong(expect, kEvict)) continue;
            std::string why_evict = "making room for " + m.entry.name;
            if (must) {
                for (const Group& g : view().groups) {
                    if (g.kind != Group::Kind::Exclusive) continue;
                    const bool has_m = std::find(g.members.begin(), g.members.end(), m.entry.name) != g.members.end();
                    const bool has_v = std::find(g.members.begin(), g.members.end(), victim.entry.name) != g.members.end();
                    if (has_m && has_v) {
                        why_evict = "exclusive group '" + g.name + "' with " + m.entry.name;
                        break;
                    }
                }
            }
            moved = take_from(victim, want, why_evict) || moved;
            victim.op.store(kIdle);
        }
        forced.clear();
        if (!moved) break;   /* nobody could give more: the last resort below */
    }
    /* Last resort: parked models on these cards unload (what stays of them on the card is all that
     * is left to free), longest parked first. */
    std::vector<Model*> parked;
    for (auto& mp : models_) {
        Model& o = *mp;
        if (&o == &m || !o.engine || !o.parked || o.op.load() != kIdle ||
            o.entry.priority > m.entry.priority)
            continue;
        if (touches(o.cards, need)) parked.push_back(&o);
    }
    /* A warm load unloads only parked models the warm-up brought in and no request has named:
     * one loaded later in the file, parked in part to make room for this one, would otherwise
     * leave the first model of the file cold. */
    if (warm)
        parked.erase(std::remove_if(parked.begin(), parked.end(),
                                    [](Model* o) { return !o->warm.load(); }),
                     parked.end());
    std::sort(parked.begin(), parked.end(), [](Model* a, Model* b) { return a->parked_ns < b->parked_ns; });
    /* Only if what they still hold closes the gap: unloading them for less loses their copies
     * and frees nothing that matters (another model's room is what is missing). When the cards
     * are being emptied the ledger has already said it cannot tell. */
    if (!emptying) {
        const std::map<int, int64_t> sh = shortfall();
        for (auto& [c, n] : sh) {
            int64_t gives = 0;
            for (Model* o : parked) {
                if (std::find(o->cards.begin(), o->cards.end(), c) == o->cards.end()) continue;
                const auto it = o->out.find(c);
                gives += std::max<int64_t>(o->charge - (it == o->out.end() ? 0 : it->second), 0);
            }
            if (gives < n) parked.clear();
        }
    }
    for (Model* o : parked) {
        if (shortfall().empty()) break;
        int expect = kIdle;
        if (!o->op.compare_exchange_strong(expect, kUnload)) continue;
        unload(*o, 0, "making room for " + m.entry.name);
        o->op.store(kIdle);
    }
    if (shortfall().empty()) return RAD_OK;
    *why = "the models that may leave did not free enough on card(s) " + cards_str(cards);
    return RAD_E_NOMEM;
}

bool Fleet::in_quantum(const Model& m, const server::Front::Activity& a, uint64_t now) const {
    return rad_rust_fleet_in_quantum(
        m.parked, m.resident, m.engine != nullptr, m.entry.pin,
        m.engine ? m.engine->background_jobs() : 0,
        a.leases, a.waiting, m.restore_s, m.load_s, m.on_ns, now);
}

bool Fleet::swap_held(const Model& m, const server::Front::Activity& a, const Model* waiter, uint64_t now) const {
    const uint64_t since = waiter ? waiter->wait_since_ns.load(std::memory_order_relaxed) : 0;
    return rad_rust_fleet_swap_held(
        in_quantum(m, a, now), fc_.swap_hold_ms, waiter != nullptr,
        m.parked, m.resident, m.engine != nullptr, m.entry.pin,
        a.leases, a.waiting, since, now);
}

int Fleet::passing_on(const Model& m, const std::map<int, int64_t>& need) {
    const uint64_t now = rad_mono_ns();
    std::vector<server::Front::Activity> act(models_.size());
    for (size_t i = 0; i < models_.size(); ++i) act[i] = front_.activity(models_[i]->entry.name);
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<RadRustFleetPassSnap> ps;
    ps.reserve(models_.size());
    for (size_t i = 0; i < models_.size(); ++i) {
        const Model& o = *models_[i];
        ps.push_back(RadRustFleetPassSnap{
            &o == &m, o.op.load(), o.starting.load(), o.waiting.load(),
            &o != &m && swap_held(o, act[i], &m, now),
            o.cards.empty() ? nullptr : o.cards.data(), o.cards.size(),
        });
    }
    std::vector<RadRustFleetResvSnap> rs;
    rs.reserve(reserved_.size());
    for (const Reservation& r : reserved_) {
        rs.push_back(RadRustFleetResvSnap{
            r.m == &m, r.claim, r.m->starting.load(),
            r.cards.empty() ? nullptr : r.cards.data(), r.cards.size(),
        });
    }
    std::vector<int32_t> ncards;
    ncards.reserve(need.size());
    for (const auto& [c, _] : need) ncards.push_back(c);
    return rad_rust_fleet_passing_on(
        ps.empty() ? nullptr : ps.data(), ps.size(),
        rs.empty() ? nullptr : rs.data(), rs.size(),
        ncards.empty() ? nullptr : ncards.data(), ncards.size());
}

int Fleet::make_room_waiting(Model& m, const std::map<int, int64_t>& need, std::string* why,
                             const std::function<void()>& commit, int64_t max_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto until = t0 + std::chrono::milliseconds(
        max_ms >= 0 ? std::min<int64_t>(max_ms, fc_.load_timeout_ms) : fc_.load_timeout_ms);
    auto still_since = t0;
    bool said = false, closed_queues = false;
    const Raised flag(m.waiting);
    const WaitClock wait_clock(m.wait_since_ns);
    /* The cards' free figures at the last look. Memory a model gave back is counted free only as
     * the driver's wipe reaches it, some GiB a second: after the tens of GiB a large model's
     * room takes (every other model unloaded for MiniMax-H3) the figure rises for longer than
     * the three seconds below, and a demand that gave up then was refused room that was on its
     * way. A figure still rising is something passing. */
    std::map<int, int64_t> free_was;
    for (auto& [c, n] : need) free_was[c] = free_on(c);
    for (;;) {
        int rc;
        {
            std::lock_guard<std::recursive_mutex> room(room_mu_);
            rc = make_room(m, need, why);
            if (rc >= 0 && commit) commit();
        }
        if (rc >= 0 || g_stop.load() || std::chrono::steady_clock::now() > until) return rc;
        for (auto& [c, was] : free_was) {
            const int64_t f = free_on(c);
            if (f > was + 16 * kMiB) still_since = std::chrono::steady_clock::now();
            was = f;
        }
        /* Nothing passing there: the residents cannot give it room. The fleet changes from one
         * moment to the next under load (a request ends, a quantum runs out), so that has to hold
         * for a few seconds before the demand fails. Only other models waiting for room: they may
         * be waiting on this one, and one of them gets room as the others' work ends, so that is
         * given a while to sort itself out, not the whole timeout. */
        const int p = passing_on(m, need);
        const auto now = std::chrono::steady_clock::now();
        if (p != 0) still_since = now;
        /* Nothing passing and the figures still for half a second: the kept queues of the cards
         * it has to itself go, once, before the wait for others that are not there. */
        if (!closed_queues && p == 0 && now - still_since > std::chrono::milliseconds(500) &&
            close_idle_queues(m, need) > 0) {
            closed_queues = true;
            still_since = now;
            continue;
        }
        if ((p == 0 && now - still_since > std::chrono::seconds(3)) ||
            (p == 1 && now - t0 > std::chrono::seconds(20)))
            return rc;
        if (!said) {
            std::vector<int> cards;
            for (auto& [c, n] : need) cards.push_back(c);
            RAD_INFO("model %s: waiting for room on card(s) %s while other models come and go (%s)",
                     m.entry.name.c_str(), cards_str(cards).c_str(), why->c_str());
            said = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

/* `victim` gives `want` (empty: all of it) by parking that much where it can, else by unloading. */
bool Fleet::take_from(Model& victim, const std::map<int, int64_t>& want, const std::string& why) {
    const int r = victim.entry.park.ram != ParkSpec::Ram::Never ? park(victim, want, why) : -1;
    if (r > 0) return true;
    /* Short: what is left of it on the card is not pageable; make_room unloads a parked model
     * only as the last resort, so it keeps its copy. */
    if (r == 0) return false;
    return unload(victim, fc_.drain_timeout_ms, why);
}

int Fleet::park(Model& m, const std::map<int, int64_t>& want, const std::string& why) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    if (!m.engine) return -1;
    join_spill(m);
    int64_t dev_b = 0, host_b = 0;
    dev_page_stats(m.engine->owner(), &dev_b, &host_b);
    int64_t asked = 0;
    for (auto& [c, n] : want) asked += n;
    if (want.empty()) asked = dev_b;
    const int64_t uncopied = dev_page_uncopied(m.engine->owner());
    const int64_t copy_probe = std::min(uncopied, std::max<int64_t>(asked - (dev_b - uncopied), 0));
    (void)make_host_room(copy_probe, &m, false, false, false, 0, /*evict=*/false);
    const int64_t whole = m.charge * (int64_t)std::max<size_t>(m.cards.size(), 1);
    std::string unload_why;
    if (rad_rust_fleet_park_should_unload(
            asked, uncopied, dev_b, host_room(), !fc_.disk_tier.empty(),
            m.load_s, m.trip_s, whole, want.empty(),
            nullptr, nullptr, fleet_append_str_cb, &unload_why)) {
        RAD_INFO("model %s: %s", m.entry.name.c_str(), unload_why.c_str());
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::map<int, int64_t> before;
    for (int c : m.cards) before[c] = free_on(c);
    PageOut req;
    req.want = want;
    req.host_budget = host_room();
    req.dir = fc_.disk_tier;
    PageResult got;
    std::string w;
    if (const int rc = m.engine->park(fc_.drain_timeout_ms, req, &got, &w); rc < 0) {
        RAD_WARN("model %s: could not park (%s)", m.entry.name.c_str(), w.c_str());
        return -1;
    }
    const auto t_freed = std::chrono::steady_clock::now();
    wait_pages(before, got.freed);
    const double settle_s = secs_since(t_freed);
    refresh_out(m);
    /* Short: some card freed more than 512 MiB less than it was asked for. make_room's asks carry
     * 256 MiB of slack, so a card short by up to as much again still counts as done. */
    bool short_of = false;
    for (auto& [c, n] : want) {
        const auto it = got.freed.find(c);
        if ((it == got.freed.end() ? 0 : it->second) + 512 * kMiB < n) short_of = true;
    }
    const bool was = m.parked;
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.parked = true;
        m.resident = false;
        m.park_s = secs_since(t0);
        m.parked_ns = rad_mono_ns();
        ++m.parks;
        if (!was) { m.filled = 0; m.fill_s = 0; }
    }
    front_.set_parked(m.entry.name, true);
    int64_t out_total = 0;
    for (auto& [c, n] : m.out) out_total += n;
    RAD_INFO("model %s: %s in %.2f s (%s): %s off its cards; this time %s dropped, %s against "
             "earlier copies, %s against its container, %s copied to host memory, %s to disk "
             "(rest %.2f s, slab %.2f s, page-out %.2f s, the cards' free figure %.2f s); the fleet "
             "pins %s of %s",
             m.entry.name.c_str(), was ? "parked further" : want.empty() ? "parked" : "parked in part",
             m.park_s, why.c_str(), humanb(out_total).c_str(), humanb(got.dropped).c_str(),
             humanb(got.reused).c_str(), humanb(got.file).c_str(), humanb(got.host).c_str(),
             humanb(got.disk).c_str(),
             got.quiet_s, got.slab_s, got.out_s, settle_s, humanb(host_held()).c_str(),
             humanb(host_budget_).c_str());
    /* Its queues go with it: a parked model holds none, and the card is empty of work, which is
     * the one moment a queue may be destroyed without risk. Four are left for its restore's own
     * streams (two a rank, a third where it runs a second lane). */
    (void)trim_quiet_queues(m, m.cards, queue_keep_, "parked");
    if (got.host > 0) start_spill(m);
    return short_of ? 0 : 1;
}

bool Fleet::unload(Model& m, int64_t drain_ms, const std::string& why) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    join_spill(m);
    if (!m.engine) return true;
    if (m.engine->memory_fence_status() < 0 && !m.engine->stopping() &&
        m.engine->retry_memory_fence() < 0) {
        RAD_ERR("model %s: unload refused: a failed device fence still protects its memory",
                m.entry.name.c_str());
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    RAD_INFO("model %s: unloading: %s", m.entry.name.c_str(), why.c_str());
    std::map<int, int64_t> before;
    for (int c : m.cards) before[c] = free_on(c);
    /* What the engine holds on each card is at most its charge less what a park took off, and
     * at most what it has backed: a cache that grows (flex) holds less than its claim, and waiting
     * for the claim to come back ran out the two seconds wait_pages allows on every such unload. */
    std::map<int, int64_t> expect;
    const int owner = m.engine->owner();
    for (int c : m.cards) {
        const auto it = m.out.find(c);
        const int64_t out = m.parked && it != m.out.end() ? it->second : 0;
        expect[c] = std::min(std::max<int64_t>(m.charge - out, 0), dev_owner_bytes(owner, c));
    }
    m.engine->request_stop(drain_ms);
    if (m.serve.joinable()) m.serve.join();
    if (m.engine->prepare_unload() < 0) {
        /* All producers are joined, but the device can still read the allocations. Keeping
         * this process serving other engines would conceal a terminal device failure. */
        front_.fail(m.entry.name, "device streams did not drain during unload", 15000);
        fatal("model %s: refusing unsafe unload after producer shutdown; exiting for restart",
              m.entry.name.c_str());
    }
    std::shared_ptr<Engine> gone;
    {
        std::lock_guard<std::mutex> lk(mu_);
        gone = std::move(m.engine);
    }
    gone.reset();
    front_.detach(m.entry.name, 0);
    front_.set_parked(m.entry.name, false);
    wait_pages(before, expect);
    const std::vector<int> was_on = m.cards;
    bool any_engine = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.resident = false;
        m.parked = false;
        m.out.clear();
        m.cards.clear();
        ++m.unloads;
        for (const auto& o : models_)
            if (o->engine) { any_engine = true; break; }
    }
    trim_host_caches(/*drop_pinned_pools=*/!any_engine);
    /* A card it leaves empty keeps what its restore-class streams need and no more: the queues its
     * streams held, and those of the models before it, are closed while nothing can launch there;
     * a fixed reserve of eight queues (328 MiB) would exceed what an entry claiming a whole card
     * can pay when it comes back. */
    (void)trim_quiet_queues(m, was_on, queue_keep_, "unloaded");
    RAD_INFO("model %s: unloaded in %.2f s", m.entry.name.c_str(), secs_since(t0));
    return true;
}

void Fleet::join_spill(Model& m) {
    if (!m.spill.joinable()) return;
    if (m.spill_abort) m.spill_abort->store(true);
    m.spill.join();
}

/* After a park whose copies went to host memory: they are written to the disk tier in the
 * background (paused while a model loads, since its container reads share the drive), so a later
 * squeeze on host memory lets them go instead of the model. */
void Fleet::start_spill(Model& m) {
    if (fc_.disk_tier.empty() || !m.engine) return;
    struct statvfs st {};
    if (statvfs(fc_.disk_tier.c_str(), &st) != 0) return;
    if ((int64_t)st.f_bavail * (int64_t)st.f_frsize < ((int64_t)24 << 30)) return;
    join_spill(m);
    const int owner = m.engine->owner();
    const std::string dir = fc_.disk_tier, name = m.entry.name;
    std::atomic<int>* loading = &loads_in_flight_;
    m.new_spill_flags();
    m.spill = std::thread([owner, dir, name, loading, abort = m.spill_abort, done = m.spill_done,
                           end = m.spill_end] {
        const SetOnExit ended{ *end };
        const int64_t n = dev_page_spill(owner, dir, [loading, abort] {
            return abort->load() ? -1 : loading->load(std::memory_order_acquire) > 0 ? 1 : 0;
        });
        done->store(n >= 0);
        if (n < 0 && !abort->load())
            RAD_WARN("model %s: writing its parked copy to %s failed: %s", name.c_str(), dir.c_str(),
                     rad_dev_last_error());
    });
}

/* After a live restore, in the background: its rest moves onto the cards. */
void Fleet::start_promote(Model& m) {
    if (!m.engine) return;
    join_spill(m);
    const int owner = m.engine->owner();
    const std::string name = m.entry.name;
    Engine* const eng = m.engine.get();   /* park and unload join this thread first */
    /* Weights read in place move on only into free memory, never into room another model is
     * owed; unbounded otherwise (the restore's room holds them). */
    std::function<int64_t()> cap = [] { return INT64_MAX; };
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (m.in_place) cap = [this, cards = m.cards] { return free_room(cards); };
    }
    const bool capped = cap() != INT64_MAX;
    m.new_spill_flags();
    m.spill = std::thread([this, owner, name, eng, cap, capped, abort = m.spill_abort, done = m.spill_done,
                           end = m.spill_end] {
        const SetOnExit ended{ *end };
        /* A GiB at a time, each batch swapped in between two steps. One that finds no device
         * memory leaves the rest in host memory for now: the model serves on, slower, and the
         * next restore or a later pass moves it. */
        const auto t0 = std::chrono::steady_clock::now();
        int64_t moved = 0;
        int fails = 0;
        while (!abort->load()) {
            /* A capped pass runs under the room lock. A load or restore frees room and backs it
             * under that lock, and a restore holds no reservation: free memory read beside it is
             * the room it just made, and a pass there left it short of its own commit. While
             * another holds the lock the pass waits; a try, since park and unload join this
             * thread with the lock held. */
            std::unique_lock<std::recursive_mutex> held(room_mu_, std::defer_lock);
            if (capped && !held.try_lock()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            /* A pass may take one 64 MiB chunk past what it is given. */
            const int64_t room = cap();
            if (room < kPromoteChunk) break;
            const int64_t n = dev_page_promote(owner, room == INT64_MAX ? room : room - kPromoteChunk,
                                               [eng](const std::function<int()>& fn) { return eng->run_quiet(fn); });
            if (n == 0) break;
            if (n < 0) {
                if (++fails > 50) break;
                if (held.owns_lock()) held.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                continue;
            }
            moved += n;
        }
        const int64_t rest = dev_page_live_bytes(owner);
        if (moved > 0 || !capped)
            RAD_INFO("model %s: %s moved onto its cards in %.1f s while it served%s", name.c_str(),
                     humanb(moved).c_str(), secs_since(t0),
                     rest > 0 ? (", " + humanb(rest) + " still read from host memory").c_str() : "");
        done->store(!abort->load());
    });
}

/* All the pinned host memory the process holds (§6.5): its allocations, the host copies of parked
 * and kept chunks (host-backed mappings, not allocations), and what loads in flight will pin. */
int64_t Fleet::host_held() {
    int64_t pinned = 0, mapped = 0, n = 0;
    rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &pinned, &n);
    rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, &n);
    return pinned + mapped + dev_page_host_bytes() + host_reserve_.load();
}

int64_t Fleet::host_room() {
    return rad_rust_fleet_host_room(host_budget_, host_held(), host_available(), host_reserve_.load());
}

bool Fleet::release_spares(const std::vector<Model*>& parked, int64_t need) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    for (Model* m : parked) {
        if (host_room() >= need) return true;
        const int64_t n = m->engine->release_host_spare();
        if (n > 0)
            RAD_INFO("model %s: its snapshot store's %s of pinned host memory released while it is "
                     "parked", m->entry.name.c_str(), humanb(n).c_str());
    }
    return host_room() >= need;
}

/* Another model's load or return is in flight: its host pins are counted twice until it ends (its
 * reservation and what it has pinned so far), so host room read beside it is short of the truth. */
bool Fleet::loading_beside(const Model& m) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    for (auto& o : models_) {
        const int op = o->op.load();
        if (o.get() != &m && (op == kLoad || op == kRestore)) return true;
    }
    return false;
}

/* No other model holds an engine and none is coming or going: nothing is left that could give host
 * memory back. */
bool Fleet::alone_on_host(const Model& m) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    for (auto& o : models_)
        if (o.get() != &m && (o->engine || o->op.load() != kIdle)) return false;
    return true;
}

/* Room to pin `need` during a load. As in the load's first wait, beside another load in flight
 * parked and idle models go only after ten seconds, once a load counted twice has passed. */
bool Fleet::load_host_room(Model& m, int64_t need, int64_t own, bool reserve) {
    // A new pool must reserve the room in the same critical section that found it. A check
    // of already reserved pools (own) does not count them a second time.
    auto commit_reservation = [&] {
        if (!reserve) return;
        m.pools_held.fetch_add(need);
        host_reserve_.fetch_add(need);
    };
    {
        /* There already: a warm-up needs no budget for a pin that leaves the host its floor. */
        std::lock_guard<std::recursive_mutex> room(room_mu_);
        if (host_available() - host_reserve_.load() + own - kHostFloor >= need) {
            commit_reservation();
            return true;
        }
    }
    /* Before its grant a load holds a guess of VRAM, which what pins this memory may be waiting
     * for (a parked model coming back): they would wait for each other. The guess goes while it
     * waits; the grant makes room for the exact claim. */
    if (own == 0) {
        std::lock_guard<std::mutex> lk(mu_);
        for (Reservation& r : reserved_)
            if (r.m == &m) r.claim = 0;
    }
    const bool warm = m.warm.load();
    Engine* const eng = m.engine.get();
    if (eng) eng->bringup_pause();
    bool ok = false;
    /* Holding no VRAM it can wait as long as for VRAM. Past its grant, a minute at most: it holds its
     * VRAM here, which what pins the memory may be waiting for, and the failed start lets go of it. */
    const int64_t tries = warm ? 1 : own == 0 ? std::max<int64_t>(fc_.load_timeout_ms / 200, 300) : 300;
    const Raised flag(m.waiting_host);
    const WaitClock wait_clock(m.wait_since_ns);
    for (int64_t i = 0; i < tries && !ok && !g_stop.load(); ++i) {
        /* As in load_op: without a load in flight beside this one the figure is exact, and parked
         * and idle models give their host memory at once. */
        const bool exact = !warm && !loading_beside(m);
        {
            std::lock_guard<std::recursive_mutex> room(room_mu_);
            ok = make_host_room(need, &m, !warm, !warm && (exact || i >= 50),
                                !warm && (i >= 150 || (exact && i >= 10)), own);
            if (ok) commit_reservation();
        }
        if (ok || i + 1 >= tries) break;
        if (i == 0)
            RAD_INFO("model %s: waiting for %s of host memory to pin (%s available, %s of it kept "
                     "free)", m.entry.name.c_str(), humanb(need).c_str(),
                     humanb(host_available()).c_str(), humanb(kHostFloor).c_str());
        /* A host that every other model has left has no more to give, and the rest of the load
         * timeout would pass with nothing changing. */
        if ((i >= 150 || (exact && i >= 10)) && alone_on_host(m)) {
            RAD_INFO("model %s: %s of host memory to pin is not there with every other model "
                     "unloaded (%s available, %s of it kept free)", m.entry.name.c_str(),
                     humanb(need).c_str(), humanb(host_available()).c_str(),
                     humanb(kHostFloor).c_str());
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (eng) eng->bringup_resume();
    return ok;
}

bool Fleet::make_host_room(int64_t need, const Model* keep, bool force, bool unload_parked, bool take_busy,
                           int64_t own, bool evict) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    /* A load is held to the host's floor alone; the budget (--host-mib) is what parks' copies may
     * fill, and pinned tables past it are no reason to clear out the other models. */
    auto fits = [&] {
        return force ? host_available() - host_reserve_.load() + own - kHostFloor >= need
                     : host_room() >= need;
    };
    if (fits()) return true;
    /* Idle staging pools (sweep rings/windows, paging scratch) and glibc arenas first: they belong
     * to no model and returning them costs no eviction (#718). */
    trim_host_caches(/*drop_pinned_pools=*/true);
    if (fits()) return true;
    /* Kept copies first: they cost the next park a copy, nothing more. */
    for (auto& m : models_) {
        if (m.get() == keep || !m->engine || m->parked || m->op.load() != kIdle) continue;
        dev_page_drop_copies(m->engine->owner());
        if (fits()) return true;
    }
    std::vector<Model*> parked;
    for (auto& m : models_)
        if (m.get() != keep && m->engine && m->parked && m->op.load() == kIdle) parked.push_back(m.get());
    std::sort(parked.begin(), parked.end(), [](Model* a, Model* b) { return a->parked_ns < b->parked_ns; });
    /* Parked models' snapshot stores next: pinning one again costs its restore a fraction of a
     * second (Engine::release_host_spare). */
    (void)release_spares(parked, need);
    if (fits()) return true;
    /* Parked host copies with another copy (on the drive, or the container a weights pool is
     * refilled from) let their host memory go, longest parked first. */
    for (Model* m : parked) {
        dev_page_drop_host(m->engine->owner());
        if (fits()) return true;
    }
    /* Without a disk tier the longest-parked models unload. With one, a park that finds no host
     * room writes straight to disk instead. Not for a park's own copy (`evict` false): the model
     * being parked unloads when its copy has no room, which costs one model its place where this
     * cost every parked one theirs. */
    if ((fc_.disk_tier.empty() || force) && evict)
        for (Model* m : parked) {
            int expect = kIdle;
            if (!m->op.compare_exchange_strong(expect, kUnload)) continue;
            if (!fc_.disk_tier.empty()) {
                /* The background spill pauses while a model loads, so it is done here. */
                join_spill(*m);
                const auto t0 = std::chrono::steady_clock::now();
                const int64_t n = dev_page_spill(m->engine->owner(), fc_.disk_tier);
                if (n >= 0) {
                    dev_page_drop_host(m->engine->owner());
                    if (n > 0)
                        RAD_INFO("model %s: %s of its parked copies written to disk in %.1f s for host room",
                                 m->entry.name.c_str(), humanb(n).c_str(), secs_since(t0));
                } else {
                    unload(*m, 0, "its host memory is wanted and its copies could not go to disk");
                }
            } else {
                unload(*m, 0, "its host memory is wanted for another park");
            }
            m->op.store(kIdle);
            if (fits()) return true;
        }
    /* Last, what parked models still pin (an expert pool, a KV tier's arena): a parked model comes
     * back by loading, and the load asking for this could not start at all otherwise. */
    if (unload_parked)
        for (Model* m : parked) {
            int expect = kIdle;
            if (!m->op.compare_exchange_strong(expect, kUnload)) continue;
            join_spill(*m);
            unload(*m, 0, "a load needs the host memory it pins");
            m->op.store(kIdle);
            if (fits()) return true;
        }
    /* And a resident model with nothing to do, least recently used first, unless it outranks the
     * model loading. With `take_busy`, also one at work whose quantum has run out, as for VRAM: two
     * models that cannot share the host would otherwise never take turns. */
    if (unload_parked) {
        const uint64_t now = rad_mono_ns();
        std::vector<Model*> idle, busy;
        for (auto& m : models_) {
            if (m.get() == keep || !m->engine || m->parked || !m->resident || m->entry.pin ||
                m->op.load() != kIdle || (keep && m->entry.priority > keep->entry.priority))
                continue;
            const auto a = front_.activity(m->entry.name);
            if (a.leases == 0 && a.waiting == 0 && m->engine->background_jobs() == 0) {
                /* Just arrived and not yet used: the requests it came for are on their way. One
                 * that has answered since it came on is idle. */
                if (a.last_used_ns >= m->on_ns || now - m->on_ns > 10000000000ull)
                    idle.push_back(m.get());
            } else if (take_busy && !swap_held(*m, a, keep, now)) {
                /* `keep` is the waiting model whose wait_since_ns bounds swap-hold. */
                busy.push_back(m.get());
            }
        }
        struct HostCand { Model* m; bool busy; };
        std::vector<HostCand> all_cands;
        auto push_sorted = [&](const std::vector<Model*>& src, bool is_busy) {
            std::vector<size_t> idx(src.size());
            std::vector<int64_t> pinned(src.size());
            std::vector<uint64_t> last_used(src.size());
            for (size_t i = 0; i < src.size(); ++i) {
                idx[i] = i;
                pinned[i] = src[i]->engine ? src[i]->engine->host_pinned_bytes() : 0;
                last_used[i] = front_.activity(src[i]->entry.name).last_used_ns;
            }
            rad_rust_fleet_sort_host_cands(idx.data(), pinned.data(), last_used.data(), idx.size());
            for (size_t k : idx) all_cands.push_back(HostCand{ src[k], is_busy });
        };
        push_sorted(idle, false);
        push_sorted(busy, true);
        for (const HostCand& hc : all_cands) {
            Model* m = hc.m;
            const bool at_work = hc.busy;
            int expect = kIdle;
            if (!m->op.compare_exchange_strong(expect, kUnload)) continue;
            join_spill(*m);
            unload(*m, at_work ? fc_.drain_timeout_ms : 0, "a load needs the host memory it pins");
            m->op.store(kIdle);
            if (fits()) return true;
        }
    }
    return fits();
}

/* ------------------------------------------------------------------ work */

int Fleet::grant(Model& m, const VramAsk& ask, int64_t* grant, std::string* why) {
    const Config& cfg = m.entry.cfg;
    int64_t claim = 0;
    if (cfg.given.count("--gpu-memory-mib")) {
        claim = cfg.gpu_memory_mib * kMiB;
        if (claim < ask.need) {
            *why = "gpu-memory-mib " + std::to_string(cfg.gpu_memory_mib) + " is below the " +
                   std::to_string((ask.need + kMiB - 1) / kMiB) + " MiB it needs";
            return RAD_E_NOMEM;
        }
    } else {
        claim = flex_claim(ask.need, ask.want, ask.kv_fixed, ask.kv_ceiling, ask.kv_one,
                           ask.max_tokens, ask.experts, ask.expert_floor, m.entry.flex.kv_min_tokens,
                           m.entry.flex.experts_min_mib);
    }
    /* The model now holds the lock itself, so it stops counting as a bring-up in progress and
     * its provisional reservation is dropped while it plans the exact claim. */
    m.starting.store(false);
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (Reservation& r : reserved_)
            if (r.m == &m) r.claim = 0;
    }
    /* What the engine has allocated before its grant counts against its own claim already. */
    std::map<int, int64_t> need;
    for (int c : ask.cards)
        need[c] = std::max<int64_t>(claim - dev_owner_bytes(m.engine ? m.engine->owner() : 0, c), 0);
    /* Waiting for room, the engine lets other engines' bring-ups go on (it takes the lock back
     * before it carries on). */
    Engine* const eng = m.engine.get();
    if (eng) eng->bringup_pause();
    const int wrc = make_room_waiting(m, need, why, [&] {
        std::lock_guard<std::mutex> lk(mu_);
        m.claim = claim;
        for (Reservation& r : reserved_)
            if (r.m == &m) {
                r.owner = m.engine ? m.engine->owner() : 0;
                r.cards = ask.cards;
                r.claim = claim;
            }
    }, m.warm.load() ? 0 : -1);
    if (eng) eng->bringup_resume();
    if (wrc < 0) {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Reservation& r : reserved_)
            if (r.m != &m && r.claim > 0 && r.m->starting.load() && touches(r.cards, need))
                m.room_retry.store(true);
        return wrc;
    }
    *grant = claim;
    return RAD_OK;
}

void Fleet::fail(Model& m, const std::string& why) {
    /* A warm load that finds no room is not a failure: nobody asked for the model yet. */
    if (m.warm.exchange(false)) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            m.resident = false;
            m.cards.clear();
        }
        RAD_INFO("warm-up: %s stays cold: %s", m.entry.name.c_str(), why.c_str());
        front_.abandon(m.entry.name);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.error = why;
        ++m.failures;
        m.resident = false;
        m.cards.clear();
    }
    RAD_ERR("model %s: not loaded: %s", m.entry.name.c_str(), why.c_str());
    front_.fail(m.entry.name, why, 15000);
}

bool Fleet::start_op(Model& m, int op) {
    int expect = kIdle;
    if (!m.op.compare_exchange_strong(expect, op)) return false;
    if (m.worker.joinable()) m.worker.join();
    m.worker = std::thread([this, &m, op] {
        if (op == kLoad) load_op(m);
        else if (op == kRestore) restore_op(m);
        else if (op == kEvict) park_op(m, "idle for its ttl");
        else if (op == kFill) fill_op(m);
        else if (op == kYield) yield_op(m);
        m.op.store(kIdle);
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    });
    return true;
}

void Fleet::park_op(Model& m, const std::string& why) {
    if (!m.engine || m.parked) return;
    if (m.entry.park.ram == ParkSpec::Ram::Never || park(m, {}, why) < 0) unload(m, fc_.drain_timeout_ms, why);
}

/* A parked model's chunks whose only copy is on the drive come into host memory a batch at a
 * time while the fleet is quiet (§8.6), so its next restore copies over the link. They are
 * copies of copies: make_host_room lets them go first. */
void Fleet::fill_op(Model& m) {
    if (!m.engine || !m.parked) return;
    // Size and reserve the fill together with parks and load reservations. The transfer itself
    // runs without room_mu_: a slow drive must not hold up another model's room decision.
    std::unique_lock<std::recursive_mutex> room_lock(room_mu_);
    /* A GiB at a time: a restore asked for meanwhile waits for one batch at most. */
    constexpr int64_t kBatch = (int64_t)1 << 30;
    if (host_room() - kFillSlack - Engine::kRefillHost < kBatch) {
        /* Snapshot stores of parked models are worth less than weights on the drive: pinning one
         * again takes a fraction of a second, reading a GiB back from the drive far longer. */
        std::vector<Model*> parked;
        for (auto& o : models_)
            if (o->engine && o->parked && (o.get() == &m || o->op.load() == kIdle)) parked.push_back(o.get());
        (void)release_spares(parked, kBatch + kFillSlack + Engine::kRefillHost);
    }
    /* The fill's own refill holds up to Engine::kRefillHost while it runs. */
    const int64_t room = host_room() - kFillSlack - Engine::kRefillHost;
    /* No room: asked again after a while, not every scheduler round. */
    if (room < kBatch / 4) {
        fill_wait_ns_.store(rad_mono_ns() + 5000000000ull);
        return;
    }
    const int64_t budget = std::min(room, kBatch);
    const int64_t reserved = budget + Engine::kRefillHost;
    host_reserve_.fetch_add(reserved);
    room_lock.unlock();
    const auto t0 = std::chrono::steady_clock::now();
    int64_t n;
    {
        struct FillReservation {
            std::atomic<int64_t>& total;
            int64_t bytes;
            ~FillReservation() { total.fetch_sub(bytes); }
        } hold{ host_reserve_, reserved };
        n = m.engine->fill_host(budget);
    }
    if (n < 0) {
        RAD_WARN("model %s: reading its parked copy into host memory failed: %s", m.entry.name.c_str(),
                 rad_dev_last_error());
        std::lock_guard<std::mutex> lk(mu_);
        m.filled = -1;   /* not tried again this park */
        return;
    }
    /* Every chunk filled has its drive copy, so the host copies may go whenever host memory is
     * wanted. */
    if (!m.spill.joinable() || (m.spill_end && m.spill_end->load())) {
        join_spill(m);
        m.spill_done = std::make_shared<std::atomic<bool>>(true);
    }
    const int64_t rest = dev_page_fillable(m.engine->owner());
    std::lock_guard<std::mutex> lk(mu_);
    m.filled += n;
    m.fill_s += secs_since(t0);
    if (rest == 0 || host_room() - kFillSlack < kBatch / 4)
        RAD_INFO("model %s: %s of its parked copy read into host memory in %.1f s%s", m.entry.name.c_str(),
                 humanb(m.filled).c_str(), m.fill_s,
                 rest > 0 ? (", " + humanb(rest) + " left on the drive (host memory is full)").c_str() : "");
}

void Fleet::restore_op(Model& m) {
    if (!m.engine) {
        load_op(m);
        return;
    }
    if (!m.parked) return;
    const auto t0 = std::chrono::steady_clock::now();
    front_.loading(m.entry.name);
    const InFlight in_flight(loads_in_flight_);
    settle_flex();
    join_spill(m);
    std::map<int, int64_t> need = dev_page_out_bytes(m.engine->owner());
    /* A one-step model (§7.5) whose cards lack the room for all of it right now serves at once,
     * its weights parked in host memory read in place, rather than wait for room or move another
     * model for it: each of its requests reads them over the link once, as the restore would. */
    bool in_place = false;
    if (m.engine->one_step() && m.entry.park.restore == ParkSpec::Restore::Auto) {
        const std::map<int, int64_t> part = dev_page_out_bytes(m.engine->owner(), true);
        in_place = part != need && !fits_free(need);
        if (in_place) need = part;
    }
    std::string why;
    /* A parked model comes back on its own cards. A fresh load could pick others, but needs as
     * much room; it is worth it only where other homogeneous card choices exist, and only after a
     * while. */
    size_t eligible = 0;
    for (const auto& grp : group_by_arch(cards_of(m)))
        if (grp.size() >= m.cards.size()) eligible += grp.size();
    const bool elsewhere = eligible > m.cards.size();
    std::unique_lock<std::recursive_mutex> room(room_mu_, std::defer_lock);
    int rrc = RAD_OK;
    bool yielded = false;
    /* Held across restore_op (including any fallback into load_op) so one request's total wait
     * never gets a second swap-hold window. */
    const WaitClock wait_clock(m.wait_since_ns);
    for (;;) {
        /* Until it has given way, it waits a short while at a time, so the check below runs. */
        (void)make_room_waiting(m, need, &why, {}, yielded ? -1 : 2000);
        room.lock();
        rrc = make_room(m, need, &why);
        if (rrc >= 0 || g_stop.load()) break;
        const double waited = secs_since(t0);
        if ((elsewhere && waited > 20.0) || waited * 1000.0 > (double)fc_.load_timeout_ms) break;
        /* Two returning models can each hold what is left of them where the other needs room,
         * and neither leaves while it waits: this one gives all of its part on the cards up and
         * waits on. If both do, whichever asks next has the room. */
        if (!yielded && waited > 2.0) {
            yielded = true;
            RAD_INFO("model %s: waiting to come back beside another model that waits; it parks "
                     "the rest of itself meanwhile", m.entry.name.c_str());
            (void)park(m, {}, "giving way to another model's return");
            need = dev_page_out_bytes(m.engine->owner(), in_place);
        }
        room.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    /* Stopping: it stays parked, rather than start a fresh load the shutdown would wait for. */
    if (rrc < 0 && g_stop.load()) {
        room.unlock();
        return;
    }
    if (rrc < 0) {
        RAD_INFO("model %s: no room to come back on card(s) %s (%s); it loads fresh",
                 m.entry.name.c_str(), cards_str(m.cards).c_str(), why.c_str());
        if (!unload(m, 0, "it could not come back on its cards")) {
            front_.fail(m.entry.name, "device fence prevents restore reload", 15000);
            return;
        }
        room.unlock();
        load_op(m);
        return;
    }
    const double room_s = secs_since(t0);
    std::string w;
    /* Its snapshot store, if a squeeze on host memory released it, is pinned again first. */
    if (const int64_t pin = m.engine->host_spare_released(); pin > 0) (void)make_host_room(pin, &m);
    /* park.restore live, or a one-step model read in place: it serves at once, what is parked in
     * host memory read in place until it is moved. */
    int64_t live = 0;
    /* Room for the refill of its weights from the container while it runs, held against other
     * pins meanwhile. */
    (void)make_host_room(Engine::kRefillHost, &m);
    host_reserve_.fetch_add(Engine::kRefillHost);
    const int urc = m.entry.park.restore == ParkSpec::Restore::Live || in_place
                        ? m.engine->unpark_live(&w, &live)
                        : m.engine->unpark(&w);
    host_reserve_.fetch_sub(Engine::kRefillHost);
    if (urc < 0) {
        RAD_ERR("model %s: could not come back: %s", m.entry.name.c_str(), w.c_str());
        if (!unload(m, 0, "it could not come back")) {
            front_.fail(m.entry.name, "device fence prevents restore reload", 15000);
            return;
        }
        room.unlock();
        load_op(m);
        return;
    }
    /* What came back onto the cards: in place, `need` already left out what stays in host memory. */
    int64_t back = in_place ? 0 : -live;
    for (auto& [c, n] : need) back += n;
    const double took = secs_since(t0);
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.parked = false;
        m.resident = true;
        m.out.clear();
        m.in_place = in_place && live > 0;
        m.restore_s = took;
        m.on_ns = rad_mono_ns();
        m.trip_s = took - room_s + (double)live / 25e9;   /* and the move behind it, over the link */
        ++m.restores;
        m.seq = ++seq_;
    }
    trim_spares(m.cards);
    room.unlock();
    RAD_INFO("model %s: back on card(s) %s in %.2f s (%s moved back; room %.2f s, page-in %.2f s)%s",
             m.entry.name.c_str(), cards_str(m.cards).c_str(), took, humanb(back).c_str(), room_s,
             took - room_s,
             live <= 0  ? ""
             : in_place ? ("; serving, " + humanb(live) + " read in place from host memory (no room for it "
                           "on its cards)").c_str()
                        : ("; serving, " + humanb(live) + " read from host memory until it is moved").c_str());
    if (live > 0) start_promote(m);
    for (const std::string& p : group_partners(m.entry.name, Group::Kind::Together)) demand(p);
}

void Fleet::load_op(Model& m) {
    const std::string name = m.entry.name;
    const auto t0 = std::chrono::steady_clock::now();
    front_.loading(name);
    Config cfg = m.entry.cfg;
    cfg.card_headroom_mib = fc_.card_headroom_mib;
    if (cfg.proceed_incompatible) Engine::print_unsupported_banner();
    if (!resolve_hf_model(cfg)) {
        fail(m, "its repository could not be fetched (see the log)");
        return;
    }
    const InFlight in_flight(loads_in_flight_);
    settle_flex();
    { std::lock_guard<std::mutex> lk(flex_mu_); }   /* a growth already decided lands first */
    std::vector<int> chosen;
    std::string why;
    /* Its room on `chosen` until its start returns (Reservation); one per model. */
    auto reserve = [&](int64_t claim) {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Reservation& r : reserved_)
            if (r.m == &m) return;
        Reservation r;
        r.m = &m;
        r.cards = chosen;
        r.claim = claim;
        reserved_.push_back(r);
    };
    auto drop_reservation = [&] {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < reserved_.size(); ++i)
            if (reserved_[i].m == &m) { reserved_.erase(reserved_.begin() + (long)i); break; }
    };
    /* Its host pools, and a GiB for the load's staging windows and the small pinned buffers of
     * bring-up. */
    const int64_t pools = cfg.host_pool_mib * kMiB * std::max(cfg.tp, 1) + ((int64_t)1 << 30);
    struct Unreserve {
        std::atomic<int64_t>* r;
        std::atomic<int64_t>* mine;
        ~Unreserve() { r->fetch_sub(mine->exchange(0)); }
    } unreserve{ &host_reserve_, &m.pools_held };
    /* One WaitClock spans the entire load_op after choose_cards (host-pool wait, VRAM-guess wait,
     * and grant/host waits during engine bring-up) so sequential waits share one swap-hold bound. */
    std::optional<WaitClock> wait_clock;
    {
        std::unique_lock<std::recursive_mutex> room(room_mu_);
        if (!choose_cards(m, cfg, &chosen, &why)) {
            fail(m, why);
            return;
        }
        wait_clock.emplace(m.wait_since_ns);
        if (use_broker()) {
            /* The engine pins its own host pools at bring-up (an expert host pool on every rank,
             * a checkpoint store): parked copies make way first, so the host keeps its floor. A
             * load that cannot have that room does not start: pinning past the floor gets the
             * process killed by the kernel. The budget is what parks' copies may fill; a load is
             * held to the floor alone. A load in flight counts twice until it ends (its
             * reservation and the pools it has already pinned), so the room is waited for, for as
             * long as VRAM's: a model at work holds its memory until its work ends. This comes before
             * any VRAM is reserved: a load holding VRAM while it waits for host memory, and a parked
             * model pinning that memory while it waits for that VRAM, would wait for each other. */
            int64_t free_host = 0;
            const bool warm = m.warm.load();
            const int64_t host_tries = warm ? 1 : std::max<int64_t>(fc_.load_timeout_ms / 200, 1);
            for (int64_t i = 0; i < host_tries; ++i) {
                /* A load in flight counts twice, so beside one parked models go only once that
                 * has had time to pass. With none in flight the figure is exact and they go at
                 * once: a load does not wait ten seconds for memory an idle model pins. */
                const bool exact = !loading_beside(m);
                (void)make_host_room(pools, &m, !warm, !warm && (exact || i >= 50),
                                     !warm && (i >= 150 || (exact && i >= 10)));
                free_host = host_available() - host_reserve_.load() - kHostFloor;
                if (free_host >= pools || g_stop.load() || warm) break;
                /* Every other model is unloaded: the host has no more to give. */
                if (exact && i >= 10 && alone_on_host(m)) break;
                room.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                room.lock();
            }
            if (free_host < pools) {
                const std::string w = "it pins " + humanb(pools) + " of host memory and only " +
                                      humanb(std::max<int64_t>(free_host, 0)) +
                                      " can be made free above the host's floor";
                room.unlock();
                fail(m, w);
                return;
            }
            m.pools_held.store(pools);
            host_reserve_.fetch_add(pools);
        }
        /* Room for the guess before the start: kernels allocate while the model declares (a
         * collective's buffers), before the grant could make room for the exact claim. Room
         * another model's load or park holds for the moment is waited for, not failed on. */
        if (use_broker()) {
            int64_t guess = first_guess(m.claim, cfg);
            /* A tiered plan keeps most of a large container in host memory, so the container is
             * no guess of its share of a card: never more than nine tenths of the smallest card. */
            if (const int64_t smallest = smallest_card(chosen); smallest != INT64_MAX)
                guess = std::min(guess, smallest / 10 * 9);
            std::map<int, int64_t> need;
            for (int c : chosen) need[c] = guess;
            std::string w;
            room.unlock();
            /* Its guess is reserved as soon as the room is found, so a load starting beside it
             * does not choose the same room; the grant replaces it with the exact claim. */
            const int grc = make_room_waiting(m, need, &w, [&] { reserve(guess); },
                                              m.warm.load() ? 0 : -1);
            room.lock();
            if (grc < 0 && m.warm.load()) {
                room.unlock();
                fail(m, w);
                return;
            }
            /* No room found: reserved all the same, since it starts anyway. */
            reserve(guess);
        }
    }
    cfg.devices = chosen;
    cfg.report_once = m.loads > 0;
    trim_spares(chosen);
    reopen_queues(chosen);
    RAD_INFO("model %s: loading on card(s) %s", name.c_str(), cards_str(chosen).c_str());
    auto e = std::make_shared<Engine>(cfg);
    if (use_broker()) {
        m.broker = std::make_unique<LoadBroker>();
        m.broker->f = this;
        m.broker->m = &m;
        e->set_broker(m.broker.get());
    }
    e->set_front(&front_, m.entry.aliases);
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.engine = e;   /* the grant reads its owner id */
    }
    const Raised starting(m.starting);
    std::map<int, int64_t> start_free;
    for (int c : chosen) start_free[c] = free_on(c);
    auto watch = std::make_unique<StallWatch>("startup", 120000);
    m.room_retry.store(false);
    const int s = e->start();
    if (s < 0) {
        watch.reset();
        /* Out of memory while other loads were starting beside it: the room it was granted was
         * someone's in flight, so it starts again rather than fail what is queued for it. */
        const bool beside = s == RAD_E_NOMEM && loads_in_flight_.load() > 1;
        const bool retry = (m.room_retry.exchange(false) || beside) && m.room_retries < 20 && !m.warm.load();
        if (!retry && !m.warm.load()) e->print_startup_report(s);
        drop_reservation();
        std::map<int, int64_t> held;
        for (int c : chosen) held[c] = dev_owner_bytes(e->owner(), c);
        bool any_engine = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            m.engine.reset();
            for (const auto& o : models_)
                if (o->engine) { any_engine = true; break; }
        }
        e.reset();
        wait_pages(start_free, held);
        trim_host_caches(/*drop_pinned_pools=*/!any_engine);
        if (retry) {
            ++m.room_retries;
            RAD_INFO("model %s: its room is held by loads that start after it; it starts again once "
                     "they are in", name.c_str());
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            demand(name);
            return;
        }
        fail(m, std::string("startup failed with ") + rad_strerror(s) + " (see the log)");
        return;
    }
    m.room_retries = 0;
    {
        int64_t cap = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cap = m.max_in_flight_override > 0 ? m.max_in_flight_override : fc_.max_in_flight;
        }
        if (cap > 0 && e->max_seqs() > 0)
            (void)e->set_max_in_flight(std::min<int64_t>(cap, e->max_seqs()));
    }
    Engine* raw = e.get();
    m.ended = std::make_shared<std::atomic<bool>>(false);
    m.serve = std::thread([raw, done = m.ended, w = std::move(watch)]() mutable {
        const int rc = raw->serve(std::move(w));
        if (rc < 0 && !raw->startup_report_printed()) raw->print_startup_report(rc);
        done->store(true);
    });
    while (!raw->serving() && !m.ended->load() && !g_stop.load())
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    drop_reservation();
    if (!raw->serving()) {
        e->request_stop(0);
        if (m.serve.joinable()) m.serve.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            m.engine.reset();
        }
        e.reset();
        front_.detach(name, 0);
        fail(m, "it stopped before it served (see the log)");
        return;
    }
    /* What it holds on each card: everything its engine allocated, never below the grant. */
    int64_t charge = 0;
    for (int c : chosen) charge = std::max(charge, dev_owner_bytes(raw->owner(), c));
    const double took = secs_since(t0);
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.cards = chosen;
        m.last_cards = chosen;
        m.charge = std::max<int64_t>(charge, m.broker ? m.claim : 0);
        m.load_s = took;
        m.on_ns = rad_mono_ns();
        ++m.loads;
        m.error.clear();
        m.resident = true;
        m.parked = false;
        m.out.clear();
        m.seq = ++seq_;
    }
    RAD_INFO("model %s: loaded on card(s) %s in %.1f s, holding %s a card (paging owner %d)", name.c_str(),
             cards_str(chosen).c_str(), took, humanb(m.charge).c_str(), m.engine ? m.engine->owner() : 0);
    for (const std::string& p : group_partners(name, Group::Kind::Together)) demand(p);
}

/* Nothing waits and nothing moves: no request queued for a model, no load, restore or park
 * running, no background write. */
bool Fleet::quiet() {
    if (loads_in_flight_.load() > 0) return false;
    for (auto& mp : models_) {
        const Model& m = *mp;
        if (m.op.load() != kIdle) return false;
        if (m.spilling()) return false;
        const server::Front::Activity a = front_.activity(m.entry.name);
        if (a.waiting > 0) return false;
    }
    return true;
}

/* §8.6: the next model of the warm-up loads while the fleet is quiet. It stops for good once a
 * load would have nowhere to put what it displaces, or once a warm load made something unload. */
void Fleet::warm_tick() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!warming_.empty()) {
            Model* w = find(warming_);
            if (w && w->op.load() != kIdle) return;
            warming_.clear();
        }
        if (warm_.empty()) return;
    }
    int64_t unloads = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& mp : models_) unloads += mp->unloads;
    }
    auto stop = [&](const std::string& why) {
        RAD_INFO("warm-up: stops: %s", why.c_str());
        std::lock_guard<std::mutex> lk(mu_);
        warm_.clear();
    };
    if (warm_unloads_ >= 0 && unloads > warm_unloads_) return stop("a warm load made another model unload");
    if (!quiet()) return;
    for (;;) {
        std::string name;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (warm_.empty()) break;
            name = warm_.front();
            warm_.pop_front();
        }
        Model* m = find(name);
        if (!m || m->engine || m->entry.pin) continue;
        /* What it displaces needs no room elsewhere: a parked model's weights leave by an
         * unmap and come back from their container (dev_page_refilled), and its KV cache and
         * transients are dropped. A warm load that still made something unload ends the warm-up
         * above. */
        if (warm_unloads_ < 0) warm_unloads_ = unloads;
        m->warm_uses = front_.activity(name).uses;
        m->warm.store(true);
        size_t left;
        {
            std::lock_guard<std::mutex> lk(mu_);
            left = warm_.size();
        }
        RAD_INFO("warm-up: loading %s (%zu more after it)", name.c_str(), left);
        if (!start_op(*m, kLoad)) {
            m->warm.store(false);
            continue;
        }
        std::lock_guard<std::mutex> lk(mu_);
        warming_ = name;
        return;
    }
    RAD_INFO("warm-up: every model has been loaded once");
}

/* §8.6: a parked model with copies only on the drive gets host memory while the fleet is quiet,
 * the highest priority first, then the most recently used. */
void Fleet::fill_tick() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!warm_.empty() || !warming_.empty()) return;
    }
    if (rad_mono_ns() < fill_wait_ns_.load() || !quiet()) return;
    const size_t n = models_.size();
    std::vector<uint8_t> eligible(n, 0);
    std::vector<int32_t> prios(n, 0);
    std::vector<uint64_t> used(n, 0);
    for (size_t i = 0; i < n; ++i) {
        Model& m = *models_[i];
        if (!m.engine || !m.parked || m.filled < 0 || m.op.load() != kIdle) continue;
        if (m.spilling()) continue;
        if (dev_page_fillable(m.engine->owner()) <= 0) continue;
        eligible[i] = 1;
        prios[i] = m.entry.priority;
        used[i] = front_.activity(m.entry.name).last_used_ns;
    }
    const ptrdiff_t pick = rad_rust_fleet_pick_fill(
        reinterpret_cast<const bool*>(eligible.data()), prios.data(), used.data(), n);
    if (pick >= 0) {
        for (const auto& model : models_)
            if (front_.activity(model->entry.name).leases > 0) return;
        (void)start_op(*models_[(size_t)pick], kFill);
    }
}

/* A live restore's rest that found no device memory (an allocation of another model's took it
 * meanwhile) is tried again every few seconds, while the model serves from host memory. */
void Fleet::promote_tick() {
    const uint64_t now = rad_mono_ns();
    for (auto& mp : models_) {
        std::lock_guard<std::recursive_mutex> room(room_mu_);
        Model& m = *mp;
        if (!m.engine || !m.resident || m.parked || m.op.load() != kIdle) continue;
        if (now - m.promote_ns < 5000000000ull) continue;
        if (m.spilling()) continue;
        if (dev_page_live_bytes(m.engine->owner()) <= 0) continue;
        bool in_place;
        std::vector<int> cards;
        {
            std::lock_guard<std::mutex> lk(mu_);
            in_place = m.in_place;
            cards = m.cards;
        }
        if (in_place && free_room(cards) < kPromoteChunk) continue;
        m.promote_ns = now;
        start_promote(m);
    }
}

/* Once a second. A busy model whose expert slab could grow and finds no free memory on its cards
 * (Engine::expert_flex_wanted) takes room from a neighbour that has been idle a long time: one
 * that may park to host memory, of no higher priority, outside its together group, with no
 * request for at least 30 s and thirty times what its way back costs. A park of only what the
 * slab wants, so the neighbour's next request pays a short restore and takes the room back first
 * (reclaim_flex). A grown slab speeds a tiered model's decode by up to a tenth (two R9700 cards),
 * so the bar is set where the neighbour's restore is rare against that. One neighbour at a time,
 * each asked at most once a minute. */
void Fleet::xflex_tick() {
    const uint64_t now = rad_mono_ns();
    if (now - xflex_ns_ < 1000000000ull) return;
    xflex_ns_ = now;
    if (loads_in_flight_.load() > 0) return;
    for (auto& mp : models_)
        if (mp->op.load() == kYield) return;
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    const size_t n = models_.size();
    for (size_t mi = 0; mi < n; ++mi) {
        Model& m = *models_[mi];
        if (!m.engine || m.parked || !m.resident || m.op.load() != kIdle) continue;
        const int64_t w = m.engine->expert_flex_wanted();
        if (w <= 0) continue;
        if (front_.activity(m.entry.name).leases <= 0) continue;
        const std::vector<std::string> partners = group_partners(m.entry.name, Group::Kind::Together);
        std::vector<std::vector<int>> cards(n);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < n; ++i) cards[i] = models_[i]->cards;
        }
        const std::vector<int>& mine = cards[mi];
        std::vector<uint8_t> eligible(n, 0);
        std::vector<double> idle_s(n, 0.0), back_s(n, 0.0);
        for (size_t oi = 0; oi < n; ++oi) {
            Model& o = *models_[oi];
            if (oi == mi || !o.engine || o.parked || !o.resident || o.op.load() != kIdle) continue;
            if (o.entry.pin || o.entry.priority > m.entry.priority) continue;
            if (o.entry.park.ram == ParkSpec::Ram::Never) continue;
            if (std::find(partners.begin(), partners.end(), o.entry.name) != partners.end()) continue;
            if (o.yield_ns && now - o.yield_ns < 60000000000ull) continue;
            bool shared = false;
            for (int c : cards[oi])
                shared = shared || std::find(mine.begin(), mine.end(), c) != mine.end();
            if (!shared) continue;
            const server::Front::Activity a = front_.activity(o.entry.name);
            if (a.leases > 0 || a.waiting > 0) continue;
            const uint64_t since = std::max(a.last_used_ns, o.on_ns);
            eligible[oi] = 1;
            idle_s[oi] = since && now > since ? (double)(now - since) * 1e-9 : 0.0;
            back_s[oi] = std::max(o.restore_s, o.trip_s);
        }
        const ptrdiff_t pick_idx = rad_rust_fleet_pick_xflex_victim(
            reinterpret_cast<const bool*>(eligible.data()), idle_s.data(), back_s.data(), n);
        if (pick_idx < 0) continue;
        Model* pick = models_[(size_t)pick_idx].get();
        {
            std::lock_guard<std::mutex> lk(mu_);
            pick->yield_want.clear();
            for (int c : pick->cards)
                if (std::find(mine.begin(), mine.end(), c) != mine.end()) pick->yield_want[c] = w;
            pick->yield_for = m.entry.name;
            pick->yield_ns = now;
        }
        if (start_op(*pick, kYield)) return;
    }
}

void Fleet::yield_op(Model& m) {
    std::map<int, int64_t> want;
    std::string who;
    {
        std::lock_guard<std::mutex> lk(mu_);
        want = m.yield_want;
        who = m.yield_for;
    }
    if (!m.engine || m.parked || want.empty()) return;
    /* A park that would cost more than reloading it is not worth a faster slab: it stays. */
    (void)park(m, want, "idle while " + who + "'s experts can use its room");
}

void Fleet::reap() {
    for (auto& mp : models_) {
        Model& m = *mp;
        if (m.op.load() != kIdle) continue;
        std::lock_guard<std::recursive_mutex> room(room_mu_);
        if (!m.engine || !m.ended || !m.ended->load()) continue;
        int idle = kIdle;
        if (!m.op.compare_exchange_strong(idle, kUnload)) continue;
        if (m.engine && m.ended && m.ended->load()) {
            if (m.serve.joinable()) m.serve.join();
            join_spill(m);   /* the background copy thread holds the engine */
            {
                std::lock_guard<std::mutex> lk(mu_);
                m.engine.reset();
            }
            front_.detach(m.entry.name, 0);
            fail(m, "it stopped while serving (see the log)");
        }
        m.op.store(kIdle);
    }
}

void Fleet::ttl_tick() {
    const uint64_t now = rad_mono_ns();
    for (auto& mp : models_) {
        std::lock_guard<std::recursive_mutex> room(room_mu_);
        Model& m = *mp;
        if (!m.engine || m.parked || m.entry.pin || m.entry.ttl_ms <= 0 || m.op.load() != kIdle) continue;
        const server::Front::Activity a = front_.activity(m.entry.name);
        if (a.leases > 0 || a.waiting > 0 || !a.last_used_ns ||
            (m.engine && m.engine->background_jobs() > 0)) continue;
        if (now - a.last_used_ns < (uint64_t)m.entry.ttl_ms * 1000000ull) continue;
        start_op(m, kEvict);
    }
}

std::string Fleet::reload() {
    FleetConfig nf;
    if (fleet::load(fc_.path, &nf) != RAD_OK) return "the file does not load (see the log)";
    if (const std::string u = unsupported(nf); !u.empty())
        return "this build does not act on " + u + " yet";
    const Config& a = fc_.models.front().cfg;
    const Config& b = nf.models.front().cfg;
    if (a.host != b.host || a.port != b.port || a.api_key != b.api_key ||
        a.http_threads != b.http_threads || a.cors != b.cors || a.allow_hosts != b.allow_hosts ||
        a.keyless_remote_access != b.keyless_remote_access ||
        nf.cards != fc_.cards)
        return "server: and cards: changes need a restart";
    /* A loaded single-model engine has already split its pools against these reserves. */
    if (nf.card_headroom_mib != fc_.card_headroom_mib)
        return "memory.card-headroom-mib changes need a restart";
    {
        std::vector<RadRustFleetArchCard> arches;
        for (const auto& [c, a] : card_arch_) arches.push_back(RadRustFleetArchCard{ c, fsl(a) });
        std::vector<int32_t> hcards;
        for (const auto& [c, _] : nf.card_headroom_mib) hcards.push_back(c);
        std::vector<RadRustFleetModelStartCfg> mcfgs;
        mcfgs.reserve(nf.models.size());
        for (const ModelEntry& e : nf.models) {
            mcfgs.push_back(RadRustFleetModelStartCfg{
                fsl(e.name), e.cards.empty() ? nullptr : e.cards.data(), e.cards.size(),
                e.cfg.tp, e.flex.kv_weight, static_cast<int32_t>(e.park.vram),
            });
        }
        const auto& dflt = default_cards();
        std::string err_msg;
        if (rad_rust_fleet_validate_models_cards(
                cards_.empty() ? nullptr : cards_.data(), cards_.size(),
                dflt.empty() ? nullptr : dflt.data(), dflt.size(),
                arches.empty() ? nullptr : arches.data(), arches.size(),
                hcards.empty() ? nullptr : hcards.data(), hcards.size(),
                mcfgs.empty() ? nullptr : mcfgs.data(), mcfgs.size(),
                true, fleet_append_str_cb, &err_msg) != RAD_OK)
            return err_msg;
    }
    if (nf.log_set) log_set_level(nf.log);
    /* Work in flight finishes first. */
    for (auto& m : models_) {
        while (m->op.load() != kIdle) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (m->worker.joinable()) m->worker.join();
    }
    std::vector<std::string> keep;
    for (const ModelEntry& e : nf.models) keep.push_back(e.name);
    for (size_t i = 0; i < models_.size();) {
        Model& m = *models_[i];
        if (std::find(keep.begin(), keep.end(), m.entry.name) != keep.end()) { ++i; continue; }
        if (!unload(m, fc_.drain_timeout_ms, "removed from the file"))
            return "model " + m.entry.name + ": device fence prevents removal";
        front_.remove(m.entry.name);
        history_.forget(m.entry.name);
        RAD_INFO("model %s: removed", m.entry.name.c_str());
        std::lock_guard<std::mutex> lk(mu_);
        models_.erase(models_.begin() + (long)i);
    }
    for (const ModelEntry& e : nf.models) {
        Model* m = find(e.name);
        const bool required = e.pin || nf.models.size() == 1;
        if (!m) {
            auto nm = std::make_unique<Model>();
            nm->entry = e;
            {
                std::lock_guard<std::mutex> lk(mu_);
                models_.push_back(std::move(nm));
            }
            /* Empty members: a name a reload turned back into a model loses its routing in the
             * same lock hold that registers it -- no request can see it registered but unrouted. */
            front_.add(e.name, e.aliases, nf.load_timeout_ms, required, {},
                       e.cfg.control_vector_slots > 0);
            RAD_INFO("model %s: added", e.name.c_str());
            continue;
        }
        if (m->entry.args != e.args || m->entry.cards != e.cards) {
            if (!unload(*m, fc_.drain_timeout_ms, "its configuration changed"))
                return "model " + m->entry.name + ": device fence prevents reconfiguration";
            RAD_INFO("model %s: reconfigured", e.name.c_str());
            std::lock_guard<std::mutex> lk(mu_);
            m->claim = 0;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            m->entry = e;
        }
        front_.update(e.name, e.aliases, nf.load_timeout_ms, required,
                      e.cfg.control_vector_slots > 0);
    }
    /* Virtual ids follow the file: (re)register the ones it names, drop the ones it does not. */
    for (const VirtualEntry& v : nf.virtuals)
        front_.add(v.name, v.aliases, nf.load_timeout_ms, false, v.members);
    for (const VirtualEntry& v : fc_.virtuals)
        if (!std::any_of(nf.virtuals.begin(), nf.virtuals.end(),
                         [&](const VirtualEntry& w) { return w.name == v.name; }) &&
            /* A name the new file turned back into a model keeps its entry: the model loop
             * above re-registered it and cleared its routing. Removing it here would 404 the
             * model the file just described. */
            !std::any_of(nf.models.begin(), nf.models.end(),
                         [&](const ModelEntry& m) { return m.name == v.name; })) {
            front_.remove(v.name);
            RAD_INFO("virtual id %s: removed", v.name.c_str());
        }
    fc_ = std::move(nf);
    publish_view();
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& mp : models_) {
            if (!mp->engine || mp->max_in_flight_override > 0 || mp->engine->max_seqs() <= 0)
                continue;
            const int64_t target = fc_.max_in_flight > 0
                ? std::min<int64_t>(fc_.max_in_flight, mp->engine->max_seqs())
                : mp->engine->max_seqs();
            (void)mp->engine->set_max_in_flight(target);
        }
    }
    dev_stuck_exit_ms.store(fc_.stuck_exit_ms, std::memory_order_relaxed);
    dev_pinned_numa_node.store(fc_.pinned_numa_node, std::memory_order_relaxed);
    for (const ModelEntry& e : fc_.models)
        if (e.pin) demand(e.name);
    RAD_INFO("reload: %s applied, %zu model(s)", fc_.path.c_str(), fc_.models.size());
    return "";
}

std::string Fleet::describe(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& mp : models_) {
        const Model& m = *mp;
        if (m.entry.name != name) continue;
        std::vector<int32_t> by_ids;
        std::vector<int64_t> by_bytes;
        if (m.engine) {
            const int owner = m.engine->owner();
            if (m.resident || m.parked) {
                for (int c : m.cards) {
                    int64_t n = 0;
                    if (m.parked) {
                        const auto it = m.out.find(c);
                        n = m.charge - (it == m.out.end() ? 0 : it->second);
                    } else {
                        n = m.charge + m.engine->flex_bytes() -
                            (m.in_place ? dev_page_live_bytes(owner, c) : 0);
                    }
                    by_ids.push_back(c);
                    by_bytes.push_back(std::max<int64_t>(n, 0));
                }
            } else {
                for (int c : cards_)
                    if (const int64_t n = dev_owner_bytes(owner, c); n > 0) {
                        by_ids.push_back(c);
                        by_bytes.push_back(n);
                    }
            }
        }
        const RadRustFleetDescribeSnap snap{
            m.entry.priority, m.entry.pin, m.entry.cfg.tp, m.resident, m.parked,
            m.engine != nullptr, m.in_place,
            m.cards.empty() ? nullptr : m.cards.data(), m.cards.size(),
            m.charge, m.most_out(),
            m.engine && m.resident ? m.engine->flex_bytes() : 0,
            m.engine && m.resident ? m.engine->expert_flex_bytes() : 0,
            by_ids.empty() ? nullptr : by_ids.data(),
            by_bytes.empty() ? nullptr : by_bytes.data(),
            by_ids.size(),
            m.parks, m.restores, m.park_s, m.restore_s, m.loads, m.unloads, m.load_s,
            m.entry.ttl_ms, fsl(m.error),
        };
        std::string out;
        rad_rust_fleet_describe_json(&snap, true, fleet_append_str_cb, &out);
        return out;
    }
    return "{}";
}

std::vector<std::string> Fleet::adapters_of(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& mp : models_)
        if (mp->entry.name == name && mp->resident && mp->engine) return mp->engine->lora_names();
    return {};
}

json Fleet::placement(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    Model* m = find(name);
    if (!m) return json::object();
    const ModelEntry& e = m->entry;
    const std::string file = std::filesystem::path(e.cfg.model).filename().string();
    std::vector<RadRustStrSlice> aliases;
    aliases.reserve(e.aliases.size());
    for (const auto& a : e.aliases) aliases.push_back(fsl(a));
    int64_t dev = 0, host = 0, host_pinned = 0, max_in_flight = 0, max_num_seqs = 0, drive = 0;
    if (m->engine) {
        dev_page_stats(m->engine->owner(), &dev, &host);
        host_pinned = m->engine->host_pinned_bytes();
        if (m->engine->max_seqs() > 0) {
            max_in_flight = m->engine->max_in_flight();
            max_num_seqs = m->engine->max_seqs();
        }
        if (m->parked) drive = dev_page_fillable(m->engine->owner());
    } else if (e.cfg.max_seqs > 0) {
        const int64_t cap = m->max_in_flight_override > 0 ? m->max_in_flight_override : fc_.max_in_flight;
        max_in_flight = cap > 0 ? std::min<int64_t>(cap, e.cfg.max_seqs) : e.cfg.max_seqs;
        max_num_seqs = e.cfg.max_seqs;
    }
    const RadRustFleetPlacementSnap snap{
        fsl(file), aliases.empty() ? nullptr : aliases.data(), aliases.size(),
        m->op.load(), m->waiting.load(), m->waiting_host.load(), m->in_place, m->warm.load(),
        m->charge, m->engine != nullptr, host, host_pinned, max_in_flight, max_num_seqs,
        m->parked, drive,
        static_cast<int32_t>(e.park.ram), static_cast<int32_t>(e.park.restore),
        static_cast<int32_t>(e.park.vram),
    };
    std::string out;
    rad_rust_fleet_placement_json(&snap, true, fleet_append_str_cb, &out);
    return json::parse(out);
}

std::string Fleet::metrics() {
    std::vector<std::pair<std::string, server::Front::Activity>> act;
    for (const std::string& name : front_.names()) act.emplace_back(name, front_.activity(name));
    std::vector<RadRustFleetWaitAct> ract;
    ract.reserve(act.size());
    for (const auto& [name, a] : act) {
        ract.push_back(RadRustFleetWaitAct{
            fsl(name), a.wait_le.data(), a.wait_le.size(), a.waits, a.wait_s,
        });
    }
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<RadRustFleetModelMetric> rms;
    rms.reserve(models_.size());
    for (const auto& m : models_) {
        rms.push_back(RadRustFleetModelMetric{
            fsl(m->entry.name), m->resident, m->parked, m->restore_s,
            m->loads, m->unloads, m->parks, m->failures, m->load_s,
            m->charge, m->most_out(),
        });
    }
    std::string o;
    rad_rust_fleet_metrics_prom(
        ract.empty() ? nullptr : ract.data(), ract.size(),
        server::Front::kWaitLe.data(), server::Front::kWaitLe.size(),
        rms.empty() ? nullptr : rms.data(), rms.size(),
        fleet_append_str_cb, &o);
    return o;
}

/* The history's sampler (server/history.h): once a second the fleet's status and the /stats of
 * every open model, read in-process as a dashboard read, which is not a use of the model. On its
 * own thread, so a load or a restore the scheduler is busy with leaves no hole in the charts.
 * While a page is being watched (it asked within the last three seconds) the same two are read
 * and kept five times a second, so its charts move as its tables do; unwatched, a row a second.
 * A model seen open for the first time since it closed gets a row at once, so one that came,
 * answered and left between two seconds still has its figures. */
void Fleet::history_loop() {
    /* At the ordinary priority, although about a millisecond of work a second would not be missed
     * at the lowest: a sample holds the front's lock for an instant, and a thread the kernel may
     * leave waiting for a core while it holds that lock would hold up every request's admission. */
    (void)pthread_setname_np(pthread_self(), "rad-history");
    using clock = std::chrono::steady_clock;
    auto next_row = clock::now();
    std::set<std::string> open;   /* the models that had a row since they last opened */
    /* The adapter children sampled under each model's name, so that their series close with the
     * model and a child no longer served is dropped. */
    std::map<std::string, std::set<std::string>> kids;
    while (!g_stop.load() && !front_.stopping()) {
        const double t = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        const bool watched = history_.watched(3.0);
        const bool due = clock::now() >= next_row;
        const bool row = due || watched;
        if (row) {
            const json f = status();
            history_.fleet_sample(f, t, f.dump());
        }
        for (const std::string& n : front_.names()) {
            /* A virtual id owns no engine and no stats: its member is sampled under its own
             * name already, and a second copy of those numbers would only double the charts. */
            if (front_.is_virtual(n)) continue;
            const bool is_open = front_.activity(n).state == server::Front::State::Open;
            if (!is_open) {
                if (open.erase(n) || row) {
                    history_.model_closed(n);
                    for (const std::string& c : kids[n]) history_.model_closed(c);
                }
                continue;
            }
            const bool first = !open.count(n);
            if (!row && !first) continue;
            std::string body = front_.peek(n, "/stats");
            if (body.empty()) continue;
            const json s = json::parse(body, nullptr, false);
            if (!s.is_object()) continue;
            /* status() lists each adapter of this model as a child; a child owns no engine, and
             * the parent's stats are exactly what a request to the child runs on -- the same
             * tokens, the same queue, the same seconds. Sample the child under its own name with
             * the parent's body so the child's charts draw what its name actually drives. */
            std::set<std::string> now;
            for (const std::string& a : adapters_of(n)) now.insert(n + ":" + a);
            for (const std::string& c : kids[n])
                if (!now.count(c)) history_.forget(c);
            for (const std::string& c : now) history_.model_sample(c, s, t, body);
            kids[n] = std::move(now);
            history_.model_sample(n, s, t, std::move(body));
            open.insert(n);
        }
        if (due) {
            next_row += std::chrono::seconds(1);
            /* After a stall the next row is a second from now, not a burst to catch up. */
            if (clock::now() > next_row) next_row = clock::now() + std::chrono::seconds(1);
        }
        const auto tick = clock::now() + std::chrono::milliseconds(200);
        while (clock::now() < std::min(tick, next_row) && !g_stop.load() && !front_.stopping())
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

/* What /admin/fleet answers: every model with its state, bytes and policy, every card with its
 * telemetry, the groups, the host budget and the warm-up queue. */
json Fleet::status() {
    struct StatusModelBuf {
        std::string                  id;
        std::string                  state;
        std::string                  caps;
        std::string                  file;
        std::string                  err;
        std::vector<int32_t>         cards;
        std::vector<int32_t>         by_ids;
        std::vector<int64_t>         by_bytes;
        std::vector<std::string>     alias_strs;
        std::vector<RadRustStrSlice> alias_slices;
        std::vector<std::string>     adapter_strs;
        std::vector<RadRustStrSlice> adapter_slices;
        std::vector<int64_t>         adapter_leases;
        RadRustFleetStatusModel      sm{};
    };
    const std::vector<std::string> names = front_.names();
    std::vector<StatusModelBuf> mbufs(names.size());
    std::vector<RadRustFleetStatusModel> rmodels;
    rmodels.reserve(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        StatusModelBuf& b = mbufs[i];
        b.id = names[i];
        const server::Front::Activity a = front_.activity(b.id);
        b.state = server::Front::state_name(a.state);
        b.caps = front_.capabilities(b.id);
        b.sm.id = fsl(b.id);
        b.sm.state = fsl(b.state);
        b.sm.in_flight = a.leases;
        b.sm.waiting = a.waiting;
        b.sm.capabilities = fsl(b.caps);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (Model* mp = find(b.id)) {
                const Model& m = *mp;
                if (m.engine) {
                    const int owner = m.engine->owner();
                    if (m.resident || m.parked) {
                        for (int c : m.cards) {
                            int64_t n = 0;
                            if (m.parked) {
                                const auto it = m.out.find(c);
                                n = m.charge - (it == m.out.end() ? 0 : it->second);
                            } else {
                                n = m.charge + m.engine->flex_bytes() -
                                    (m.in_place ? dev_page_live_bytes(owner, c) : 0);
                            }
                            b.by_ids.push_back(c);
                            b.by_bytes.push_back(std::max<int64_t>(n, 0));
                        }
                    } else {
                        for (int c : cards_)
                            if (const int64_t n = dev_owner_bytes(owner, c); n > 0) {
                                b.by_ids.push_back(c);
                                b.by_bytes.push_back(n);
                            }
                    }
                }
                b.cards = m.cards;
                b.err = m.error;
                b.sm.describe = RadRustFleetDescribeSnap{
                    m.entry.priority, m.entry.pin, m.entry.cfg.tp, m.resident, m.parked,
                    m.engine != nullptr, m.in_place,
                    b.cards.empty() ? nullptr : b.cards.data(), b.cards.size(),
                    m.charge, m.most_out(),
                    m.engine && m.resident ? m.engine->flex_bytes() : 0,
                    m.engine && m.resident ? m.engine->expert_flex_bytes() : 0,
                    b.by_ids.empty() ? nullptr : b.by_ids.data(),
                    b.by_bytes.empty() ? nullptr : b.by_bytes.data(),
                    b.by_ids.size(),
                    m.parks, m.restores, m.park_s, m.restore_s, m.loads, m.unloads, m.load_s,
                    m.entry.ttl_ms, fsl(b.err),
                };
                const ModelEntry& e = m.entry;
                b.file = std::filesystem::path(e.cfg.model).filename().string();
                b.alias_strs = e.aliases;
                b.alias_slices.reserve(b.alias_strs.size());
                for (const auto& al : b.alias_strs) b.alias_slices.push_back(fsl(al));
                int64_t dev = 0, host = 0, host_pinned = 0, mif = 0, mns = 0, drive = 0;
                if (m.engine) {
                    dev_page_stats(m.engine->owner(), &dev, &host);
                    host_pinned = m.engine->host_pinned_bytes();
                    if (m.engine->max_seqs() > 0) {
                        mif = m.engine->max_in_flight();
                        mns = m.engine->max_seqs();
                    }
                    if (m.parked) drive = dev_page_fillable(m.engine->owner());
                } else if (e.cfg.max_seqs > 0) {
                    const int64_t cap = m.max_in_flight_override > 0 ? m.max_in_flight_override : fc_.max_in_flight;
                    mif = cap > 0 ? std::min<int64_t>(cap, e.cfg.max_seqs) : e.cfg.max_seqs;
                    mns = e.cfg.max_seqs;
                }
                b.sm.placement = RadRustFleetPlacementSnap{
                    fsl(b.file), b.alias_slices.empty() ? nullptr : b.alias_slices.data(),
                    b.alias_slices.size(),
                    m.op.load(), m.waiting.load(), m.waiting_host.load(), m.in_place, m.warm.load(),
                    m.charge, m.engine != nullptr, host, host_pinned, mif, mns,
                    m.parked, drive,
                    static_cast<int32_t>(e.park.ram), static_cast<int32_t>(e.park.restore),
                    static_cast<int32_t>(e.park.vram),
                };
                if (m.resident && m.engine) b.adapter_strs = m.engine->lora_names();
            }
        }
        b.adapter_slices.reserve(b.adapter_strs.size());
        b.adapter_leases.reserve(b.adapter_strs.size());
        for (const std::string& ad : b.adapter_strs) {
            b.adapter_slices.push_back(fsl(ad));
            b.adapter_leases.push_back(front_.adapter_leases(b.id, ad));
        }
        b.sm.adapters = b.adapter_slices.empty() ? nullptr : b.adapter_slices.data();
        b.sm.adapter_leases = b.adapter_leases.empty() ? nullptr : b.adapter_leases.data();
        b.sm.n_adapters = b.adapter_slices.size();
        rmodels.push_back(b.sm);
    }

    struct StatusCardBuf {
        std::string name;
        std::string bdf;
    };
    std::vector<StatusCardBuf> cbufs(cards_.size());
    std::vector<RadRustFleetStatusCard> rcards(cards_.size());
    for (size_t i = 0; i < cards_.size(); ++i) {
        const int c = cards_[i];
        RadDeviceProps p{};
        const bool known = rad_dev_props(c, &p) == RAD_OK;
        int q_open = 0, q_idle = 0;
        dev_stream_counts(c, &q_open, &q_idle);
        if (known) cbufs[i].name = p.name;
        cbufs[i].bdf = dev_pci_address(c);
        rcards[i] = RadRustFleetStatusCard{
            c, known, known ? p.vram_free : 0, known ? p.vram_bytes : 0,
            fsl(cbufs[i].name), q_open, q_idle, fsl(cbufs[i].bdf),
        };
    }

    const View v = view();
    std::vector<std::vector<RadRustStrSlice>> gmem(v.groups.size());
    std::vector<RadRustFleetStatusGroup> rgroups(v.groups.size());
    for (size_t i = 0; i < v.groups.size(); ++i) {
        const Group& g = v.groups[i];
        gmem[i].reserve(g.members.size());
        for (const auto& mem : g.members) gmem[i].push_back(fsl(mem));
        rgroups[i] = RadRustFleetStatusGroup{
            fsl(g.name), g.kind == Group::Kind::Together,
            gmem[i].empty() ? nullptr : gmem[i].data(), gmem[i].size(),
        };
    }

    size_t warm_queued = 0;
    std::string warm_loading;
    int64_t drive_only_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        warm_queued = warm_.size();
        warm_loading = warming_;
        for (auto& m : models_)
            if (m->engine && m->parked && m->filled >= 0) drive_only_bytes += dev_page_fillable(m->engine->owner());
    }
    std::string out;
    rad_rust_fleet_status_json(
        fsl(RAD_VERSION), secs_since(started_),
        rmodels.empty() ? nullptr : rmodels.data(), rmodels.size(),
        rcards.empty() ? nullptr : rcards.data(), rcards.size(),
        rgroups.empty() ? nullptr : rgroups.data(), rgroups.size(),
        host_budget_, dev_page_host_bytes(), host_held() - host_reserve_.load(),
        fsl(v.disk_tier), warm_queued, fsl(warm_loading), drive_only_bytes,
        fleet_append_str_cb, &out);
    return json::parse(out);
}

bool Fleet::operator_ok(const server::HttpRequest& q) const {
    return op_.api_key.empty()
        ? server::local_operator(q, op_.host, op_.allow_hosts, op_.keyless_remote_access)
        : (q.authenticated || q.raw_peer.empty());
}

void Fleet::add_routes() {
    /* The fleet's own routes. Without a bearer key they answer the local operator only, on the
     * very rule the engine's other admin routes apply: loopback socket, no foreign Origin, and a
     * Host that names this box. The socket alone forges -- a rebinding page or a localhost proxy
     * is loopback for any caller -- so all three legs are read here too (docs/GUIDE.md). */
    auto guard = [this](const server::HttpRequest& q) -> std::optional<server::HttpResponse> {
        if (operator_ok(q))
            return std::nullopt;
        return server::HttpResponse::json_body(
            403, server::error_body(q.path, 403, "permission_error",
                                    "the fleet's admin routes answer the local operator only "
                                    "unless an api key is configured"));
    };
    auto ok = [](json j) { return server::HttpResponse::json_body(200, j.dump()); };
    auto bad = [](const server::HttpRequest& q, int st, const std::string& m) {
        return server::HttpResponse::json_body(st, server::error_body(q.path, st, "invalid_request_error", m));
    };
    front_.route("GET", "/admin/fleet", [this, guard, ok](const server::HttpRequest& q) {
        if (auto g = guard(q)) return *g;
        return ok(status());
    });
    /* The dashboard's history (server/history.h): with `model` the hour of that model's figures,
     * its finished requests and, as `live`, its latest /stats object; without it the fleet's, with
     * /admin/fleet's object as `live`. `since` (unix seconds) asks for what came after. Every byte
     * comes from the sampler's last read, so a page that polls this reads nothing of the engine:
     * it neither brings a model back nor costs a running one anything. A model's history is as
     * open as its /stats, whose figures it repeats, and the fleet's as guarded as /admin/fleet:
     * a browser the fleet view is refused to still draws the server's own model from it. */
    front_.route("GET", "/history", [this, guard, ok](const server::HttpRequest& q) {
        double since = 0;
        if (auto it = q.query.find("since"); it != q.query.end()) since = std::strtod(it->second.c_str(), nullptr);
        if (auto it = q.query.find("model"); it != q.query.end() && !it->second.empty())
            return server::HttpResponse::json_body(200, history_.model_body(it->second, since));
        if (auto g = guard(q)) return *g;
        return server::HttpResponse::json_body(200, history_.fleet_body(since));
    });
    /* A command run by the scheduler thread, its answer awaited. */
    auto run_cmd = [this](std::function<std::string()> f, int64_t wait_ms) -> std::pair<bool, std::string> {
        auto p = std::make_shared<std::promise<std::string>>();
        std::future<std::string> fu = p->get_future();
        post([p, f] { p->set_value(f()); });
        if (fu.wait_for(std::chrono::milliseconds(wait_ms)) != std::future_status::ready)
            return { false, "still running" };
        return { true, fu.get() };
    };
    front_.route("POST", "/admin/models/:name/:action",
                 [this, guard, ok, bad, run_cmd](const server::HttpRequest& q) {
        if (auto g = guard(q)) return *g;
        const std::string name = q.param("name"), action = q.param("action");
        bool known = false;
        for (const std::string& n : front_.names()) known |= n == name;
        if (!known) return bad(q, 404, "no model '" + name + "' is configured");
        if (front_.is_virtual(name)) {
            std::string members;
            for (const std::string& m : front_.virtual_members(name))
                members += (members.empty() ? "" : ", ") + m;
            return bad(q, 409, "'" + name + "' is a virtual id: load, park, unload, pin or unpin "
                                          "one of its members" +
                                          (members.empty() ? "" : " (" + members + ")"));
        }
        if (action == "load") {
            front_.retry(name);
            demand(name);
            /* Waits for the load unless ?wait=0. */
            if (q.query.count("wait") && q.query.at("wait") == "0")
                return server::HttpResponse::json_body(202, json({ { "id", name }, { "state", "loading" } }).dump());
            const auto until = std::chrono::steady_clock::now() +
                               std::chrono::milliseconds(view().load_timeout_ms);
            for (;;) {
                const server::Front::Activity a = front_.activity(name);
                if (a.state == server::Front::State::Open) break;
                if (a.state == server::Front::State::Failed) {
                    std::lock_guard<std::mutex> lk(mu_);
                    Model* m = find(name);
                    return bad(q, 503, "it did not load: " + (m ? m->error : std::string("?")));
                }
                if (std::chrono::steady_clock::now() > until) return bad(q, 503, "it did not load in time");
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            return ok({ { "id", name }, { "state", "resident" } });
        }
        if (action == "unload" || action == "park") {
            const bool unl = action == "unload";
            const auto r = run_cmd([this, name, unl] {
                Model* m = find(name);
                if (!m || !m->engine) return std::string(unl ? "" : "not loaded");
                if (m->entry.pin) return std::string("pinned");
                for (int i = 0; i < 6000 && m->op.load() != kIdle; ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                int expect = kIdle;
                if (!m->op.compare_exchange_strong(expect, unl ? kUnload : kEvict)) return std::string("busy");
                std::string res;
                if (unl) {
                    if (!unload(*m, fc_.drain_timeout_ms, "asked by the admin route"))
                        res = "device fence prevents unload; memory remains owned";
                }
                else if (!m->parked && park(*m, {}, "asked by the admin route") < 0) res = "could not park (see the log)";
                m->op.store(kIdle);
                return res;
            }, fc_.drain_timeout_ms + 120000);
            if (!r.first)
                return server::HttpResponse::json_body(202, json({ { "id", name }, { "state", unl ? "unloading" : "parking" } }).dump());
            if (r.second == "pinned") return bad(q, 409, "model '" + name + "' is pinned; unpin it first");
            if (!r.second.empty()) return bad(q, 409, "model '" + name + "': " + r.second);
            return ok({ { "id", name }, { "state", unl ? "cold" : "parked" } });
        }
        if (action == "pin" || action == "unpin") {
            const bool pin = action == "pin";
            run_cmd([this, name, pin] {
                std::lock_guard<std::mutex> lk(mu_);
                if (Model* m = find(name)) m->entry.pin = pin;
                return std::string();
            }, 600000);
            if (pin) demand(name);
            return ok({ { "id", name }, { "pinned", pin } });
        }
        if (action == "max-in-flight") {
            int64_t want = 0;
            std::string pre_err;
            if (rad_rust_fleet_parse_max_in_flight(
                    reinterpret_cast<const uint8_t*>(q.body.data()), q.body.size(),
                    0, &want, fleet_append_str_cb, &pre_err) == 400)
                return bad(q, 400, pre_err);
            int64_t ceiling = 0;
            std::shared_ptr<Engine> eng;
            {
                std::lock_guard<std::mutex> lk(mu_);
                Model* m = find(name);
                if (!m) return bad(q, 404, "no model '" + name + "' is configured");
                eng = m->engine;
                ceiling = eng ? eng->max_seqs() : m->entry.cfg.max_seqs;
                if (ceiling <= 0)
                    return bad(q, 409, "model '" + name + "' has no resolved max_num_seqs yet; load it first");
                std::string rng_err;
                if (rad_rust_fleet_parse_max_in_flight(
                        reinterpret_cast<const uint8_t*>(q.body.data()), q.body.size(),
                        ceiling, &want, fleet_append_str_cb, &rng_err) != RAD_OK)
                    return bad(q, 400, rng_err);
                m->max_in_flight_override = want;
            }
            if (eng) (void)eng->set_max_in_flight(want);
            const server::Front::Activity act = front_.activity(name);
            return ok({ { "id", name }, { "max_in_flight", want }, { "max_num_seqs", ceiling },
                        { "waiting", act.waiting } });
        }
        return bad(q, 404, "no admin action '" + action + "'; load, park, unload, pin, unpin or max-in-flight");
    });
    front_.route("POST", "/admin/reload", [this, guard, ok, bad, run_cmd](const server::HttpRequest& q) {
        if (auto g = guard(q)) return *g;
        const auto r = run_cmd([this] { return reload(); }, 3600000);
        if (!r.second.empty()) return bad(q, 400, "reload refused: " + r.second);
        return ok({ { "reloaded", view().path } });
    });
}

void Fleet::loop() {
    std::vector<std::string> waiting;   /* demanded while busy: asked again each round */
    while (!g_stop.load() && !front_.stopping()) {
        std::deque<std::function<void()>> cmds;
        std::vector<std::string> want;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(100), [&] {
                return !cmds_.empty() || !demands_.empty() || g_stop.load() || g_hup.load();
            });
            cmds.swap(cmds_);
            want.swap(demands_);
        }
        if (g_hup.exchange(false)) {
            const std::string r = reload();
            if (!r.empty()) RAD_ERR("reload refused: %s", r.c_str());
        }
        for (auto& f : cmds) f();
        for (const std::string& n : waiting)
            if (std::find(want.begin(), want.end(), n) == want.end()) want.push_back(n);
        waiting.clear();
        for (const std::string& n : want) {
            if (g_stop.load()) break;
            Model* m = find(n);
            if (!m) continue;
            bool has_engine = false, is_parked = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                has_engine = m->engine != nullptr;
                is_parked = m->parked;
            }
            if (has_engine && !is_parked) continue;   /* serving already */
            /* Every model's work runs on its own worker: a restore never waits behind a load. */
            if (!start_op(*m, has_engine && is_parked ? kRestore : kLoad)) waiting.push_back(n);
        }
        for (auto& m : models_)
            if (m->op.load() == kIdle && m->worker.joinable()) m->worker.join();
        reap();
        ttl_tick();
        /* A request for a warm model makes it an ordinary one. */
        for (auto& m : models_)
            if (m->warm.load()) {
                const server::Front::Activity a = front_.activity(m->entry.name);
                if (a.leases > 0 || a.waiting > 0 || a.uses != m->warm_uses) m->warm.store(false);
            }
        warm_tick();
        fill_tick();
        promote_tick();
        xflex_tick();
    }
}

void Fleet::stop_all() {
    for (auto& m : models_) {
        while (m->op.load() != kIdle) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (m->worker.joinable()) m->worker.join();
        join_spill(*m);
    }
    for (auto& m : models_)
        if (m->engine) m->engine->request_stop(fc_.drain_timeout_ms);
    for (auto& m : models_)
        if (m->serve.joinable()) m->serve.join();
    front_.stop();
    /* Reverse load order: a later engine may share the plugin set an earlier one loaded. */
    std::vector<Model*> order;
    for (auto& m : models_)
        if (m->engine) order.push_back(m.get());
    std::sort(order.begin(), order.end(), [](Model* a, Model* b) { return a->seq > b->seq; });
    for (Model* m : order) {
        std::lock_guard<std::mutex> lk(mu_);
        m->engine.reset();
    }
    sweep_buffers_keep(false);
}

int Fleet::run() {
    /* A fleet process may span multiple GPU architectures (e.g. RDNA4 for prefill and Vega 20 for
     * decode, or an APU iGPU alongside a dGPU). Each individual engine still enforces a single
     * homogeneous architecture across its own TP ranks (Engine::start and Fleet::choose_cards).
     * Integrated GPUs stay available for explicit `models.NAME.cards` pinning, while unpinned
     * models auto-place only onto discrete cards whenever discrete cards are present. */
    std::vector<int> usable;
    if (Engine::usable_cards(&usable, -1, /*all_arches=*/true) < 0) {
        RAD_ERR("no usable card");
        return 1;
    }
    card_arch_.clear();
    for (int c : usable) {
        RadDeviceProps p{};
        if (rad_dev_props(c, &p) == RAD_OK) card_arch_[c] = p.arch;
    }
    cards_ = usable;
    if (!fc_.cards.empty()) {
        cards_.clear();
        for (int c : fc_.cards) {
            if (std::find(usable.begin(), usable.end(), c) == usable.end()) {
                RAD_ERR("%s: cards lists %d, which is not a usable card here",
                        fc_.path.c_str(), c);
                return 2;
            }
            cards_.push_back(c);
        }
    }
    auto_cards_.clear();
    if (!fc_.cards.empty()) {
        auto_cards_ = cards_;
    } else {
        for (int c : cards_)
            if (!dev_integrated(c)) auto_cards_.push_back(c);
        if (auto_cards_.empty()) auto_cards_ = cards_;
    }
    for (const auto& [c, mib] : fc_.card_headroom_mib) {
        if (std::find(cards_.begin(), cards_.end(), c) == cards_.end()) {
            RAD_ERR("%s: memory.card-headroom-mib names card %d, which is not a card this fleet "
                    "uses", fc_.path.c_str(), c);
            return 2;
        }
        RAD_INFO("fleet: card %d keeps %lld MiB free (memory.card-headroom-mib)", c, (long long)mib);
    }
    {
        std::vector<RadRustFleetArchCard> arches;
        for (const auto& [c, a] : card_arch_) arches.push_back(RadRustFleetArchCard{ c, fsl(a) });
        std::vector<RadRustFleetModelStartCfg> mcfgs;
        mcfgs.reserve(fc_.models.size());
        for (const ModelEntry& e : fc_.models) {
            mcfgs.push_back(RadRustFleetModelStartCfg{
                fsl(e.name), e.cards.empty() ? nullptr : e.cards.data(), e.cards.size(),
                e.cfg.tp, e.flex.kv_weight, static_cast<int32_t>(e.park.vram),
            });
        }
        const auto& dflt = default_cards();
        std::string err_msg;
        if (rad_rust_fleet_validate_models_cards(
                cards_.empty() ? nullptr : cards_.data(), cards_.size(),
                dflt.empty() ? nullptr : dflt.data(), dflt.size(),
                arches.empty() ? nullptr : arches.data(), arches.size(),
                nullptr, 0,
                mcfgs.empty() ? nullptr : mcfgs.data(), mcfgs.size(),
                false, fleet_append_str_cb, &err_msg) != RAD_OK) {
            RAD_ERR("%s", err_msg.c_str());
            return 2;
        }
    }

    /* Park and checkpoint files a process that died left in the disk tier or checkpoint dir:
     * radiance-park-PID-N.bin (pageable chunks), radiance-vmem-PID-N.bin (elastic ranges), and
     * radiance-ckpt-PID-N.bin (checkpoint snapshots) of a PID that no longer runs. */
    {
        std::set<std::string> sweep_dirs;
        if (!fc_.disk_tier.empty()) sweep_dirs.insert(fc_.disk_tier);
        for (const ModelEntry& e : fc_.models)
            if (!e.cfg.checkpoint_dir.empty()) sweep_dirs.insert(e.cfg.checkpoint_dir);
        std::vector<RadRustStrSlice> dirs;
        dirs.reserve(sweep_dirs.size());
        for (const std::string& d : sweep_dirs) dirs.push_back(fsl(d));
        rad_rust_fleet_sweep_stale_files(dirs.empty() ? nullptr : dirs.data(), dirs.size());
    }
    struct sigaction sa {};
    sa.sa_handler = on_stop;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESETHAND;      /* a second one takes the default disposition and kills */
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    struct sigaction sh {};
    sh.sa_handler = on_hup;
    sigemptyset(&sh.sa_mask);
    sigaction(SIGHUP, &sh, nullptr);

    /* Several models share the log: each line carries the model it is about. */
    if (fc_.models.size() > 1) log_model_tags(true);

    /* Pinned models, and the model of a one-model file, load before the listener opens; every
     * other model loads when a request first names it. */
    std::vector<std::string> preload;
    for (const ModelEntry& e : fc_.models) {
        const bool required = e.pin || fc_.models.size() == 1;
        front_.add(e.name, e.aliases, fc_.load_timeout_ms, required, {},
                   e.cfg.control_vector_slots > 0);
        if (required) preload.push_back(e.name);
    }
    /* Virtual ids (docs/MULTIMODEL.md §8.5) join after the models: their members must be entries
     * too, and a virtual name of its own loads nothing until a request routes through it. */
    for (const VirtualEntry& v : fc_.virtuals)
        front_.add(v.name, v.aliases, fc_.load_timeout_ms, false, v.members);
    front_.set_demand([this](const std::string& n) { demand(n); });
    /* The guarded routes wake models only for callers their own handlers would admit: the same
     * operator_ok predicate add_routes' guard reads, keyed deployments always. */
    front_.set_operator_rule([this](const server::HttpRequest& q) { return operator_ok(q); });
    front_.set_describe([this](const std::string& n) { return describe(n); });
    front_.set_metrics([this] { return metrics(); });
    add_routes();
    const std::vector<int> qcards = startup_queue_cards();
    RAD_INFO("fleet: %zu model(s) on card(s) %s; queue-reserve %d hardware queue(s) (%s of a card, "
             "offload leaves %d) on card(s) %s; %s",
             fc_.models.size(), cards_str(cards_).c_str(), queue_reserve_,
             humanb((int64_t)queue_reserve_ * kQueueBytes).c_str(), queue_keep_,
             cards_str(qcards).c_str(),
             preload.empty() ? "each loads when a request first names it"
                             : (std::to_string(preload.size()) + " load now, the rest on demand").c_str());

    {
        std::lock_guard<std::recursive_mutex> room(room_mu_);
        reopen_queues(qcards);
    }
    sweep_buffers_keep(fc_.models.size() > 1);

    size_t up = 0;
    for (const std::string& n : preload) {
        if (g_stop.load()) break;
        Model* m = find(n);
        if (!m) continue;
        m->op.store(kLoad);
        load_op(*m);
        m->op.store(kIdle);
        if (m->engine) ++up;
    }
    if (g_stop.load() || (!preload.empty() && up == 0)) {
        if (!g_stop.load()) RAD_ERR("no model started");
        stop_all();
        return g_stop.load() ? 0 : 1;
    }

    /* §8.6: the rest load in the background, lowest priority first (later in the file first among
     * equals), so the models that matter most are the ones still on the cards at the end. */
    if (fc_.warm_up && models_.size() > 1) {
        const size_t n = models_.size();
        std::vector<int32_t> prios(n);
        std::unique_ptr<bool[]> elig(new bool[n]);
        for (size_t i = 0; i < n; ++i) {
            prios[i] = models_[i]->entry.priority;
            elig[i] = !models_[i]->entry.pin && !models_[i]->engine;
        }
        std::vector<size_t> order(n);
        const size_t k = rad_rust_fleet_warm_order(prios.data(), elig.get(), n, order.data(), n);
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < k; ++i) warm_.push_back(models_[order[i]]->entry.name);
    }

    std::atomic<int> listen_rc{RAD_OK};
    std::thread listener([this, &listen_rc] {
        listen_rc.store(front_.run());
        if (listen_rc.load() < 0) g_stop.store(true);
    });
    std::thread history([this] { history_loop(); });
    loop();
    RAD_INFO("stopping: draining in-flight requests");
    if (history.joinable()) history.join();
    stop_all();
    if (listener.joinable()) listener.join();
    return listen_rc.load() < 0 ? 1 : 0;
}

}  // namespace

int run(FleetConfig& fc) {
    Fleet f(std::move(fc));
    return f.run();
}

}  // namespace rad::fleet
