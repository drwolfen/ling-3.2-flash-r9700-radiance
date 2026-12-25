/* heat.h -- the heat engine: which conditional weights should be in VRAM, decided from the
 * router's observed choices.
 *
 * Layer offload gets an exact prefetch schedule, because declare enumerates the access sequence.
 * Routing (RAD_ACCESS_CONDITIONAL) is data-dependent, so expert offload needs a policy instead.
 * This file is that policy: from a tier and a heat per unit and a dispatch count, it proposes
 * swaps. It is pure host code with no device calls and no knowledge of slabs, streams or events
 * (that is mover.cpp), so the decision half, hysteresis included, is testable without a card.
 *
 * ---- one step behind ---------------------------------------------------------------------------
 *
 * Routing runs on device and never blocks the compute stream. The histogram is copied back
 * asynchronously and consumed on the next step (spec §5.5), so every decision is one step stale.
 * Ranking is unaffected, since a hot expert stays hot across many steps. But an expert that is not
 * resident this step cannot be fetched in time: it is served from where it lies, streamed from the
 * pinned pool or staged off the file tier. A last-moment fetch would have to fit between the
 * router's output and the expert GEMM's first block, which is microseconds. Hit rate is therefore
 * a property of the placement policy, and the run phase has no device round-trip.
 *
 * ---- why LFU with decay ------------------------------------------------------------------------
 *
 * In routing-trace replays, runtime placement beats static profile placement by a wide margin, and
 * the move rate bounds it, not the ranking: at the same swaps a step, an oracle that knows every
 * future routing scores no better (78.0% vs 78.4% at 64 swaps a step, Qwen3.8-Flash-Next TP1, 40%
 * of experts resident). Unrestricted Belady reaches 92% only by admitting every miss at once, which
 * here would copy again bytes the GEMM just streamed. The levers are the move budget
 * (RAD_PLACE_MOVES_PER_STEP), the slots behind it, and keeping a prompt's routing from swamping the
 * answer's (HeatParams::credit_cap), not the decay constant or the guards.
 */
#pragma once
#include "place_rust_ffi.h"
#include "planner.h"

#include <string>
#include <atomic>
#include <memory>
#include <vector>

namespace rad {

struct HeatParams {
    /* Applied to a layer's whole plane each time its histogram is credited. Every layer is
     * credited once a step, so planes decay in lockstep and heats stay comparable across layers,
     * which the global ranking needs. 0.95 is a half-life of about 14 steps; 0.985 is ~46 steps,
     * which cuts ERNIE-5.5 warm decode readmit thrash (67% -> 58%, -33% H2D/D2H) with no warm
     * decode regression while staying responsive across prompts. */
    float decay = 0.985f;

    /* Promote only when the candidate beats the victim by this ratio, so the two ends of the
     * ranking do not trade places on noise. */
    float hysteresis = 1.50f;

    /* The additive half of the guard, in activations. It stops a swap against a zero-heat victim,
     * where any ratio passes; see the U-shaped traffic note: raising this past ~1.5 delays warm
     * promotions and turns async swaps into synchronous streamed misses on decode. */
    float min_gain = 1.50f;

    /* Per-layer minimum residency floor as a fraction of the class's mean resident units per
     * active layer (`layer_floor_frac < 1.0`). Prevents skewed early layers from stripping flatter
     * deep layers down to the point where they overflow the prefill stager's ring. */
    float layer_floor_frac = 0.80f;

    /* Swaps step() may propose per slab class each step, after every layer is credited. The value
     * and its reason are at RAD_PLACE_MOVES_PER_STEP, which also sizes the free slots a swap lands
     * in (shadow and turnover slots); a budget raised here without them is spent on
     * `starved_slab`. Promotions share the link with streamed misses, but each swap saves many
     * times its own bytes in misses.
     *
     * Per class because a rank holding an uneven slice of every expert has two classes of about
     * half an expert each; a shared budget would make residency converge half as fast. */
    int moves_per_step = RAD_PLACE_MOVES_PER_STEP;

    /* The most one histogram credits, in selections; a larger histogram is scaled to this total.
     * Decode routes a few rows a sequence and stays under it. A prefill chunk routes thousands
     * and would otherwise make the resident set the prompt's for dozens of steps, while prefill
     * gains little from residency (a chunk reads nearly every expert; the stager copies the rest).
     * Mixed-workload replay, Qwen3.8-Flash-Next TP1: decode hit rate 77.3% uncapped, 78.9% at
     * 1024, 79.0% at 512 or 256. */
    float credit_cap = 512.0f;

    /* Dispatches to watch before moving anything. 0, because min_gain already requires
     * `hot >= cold*hysteresis + 1.5`, which against a zero-heat victim is two tokens agreeing in
     * one dispatch; a warmup only delays convergence. */
    int warmup_dispatches = 0;

    /* The hot VRAM cache's admission bar: the heat at which the file stager
     * may read a routed expert into a slab slot permanently instead of its per-pass buffer.
     * Absolute, not relative to a victim: admission happens when the unit is read anyway, and the
     * shadow slots are the budget. A value near min_gain (1.5) admits anything routed twice
     * lately and churns; 8 is roughly two consistently-routed steps of the verify union at
     * MTP-d3, well above an occasional expert's credit of one or two. Eviction is free (the
     * container is ground truth), so the cost of an admission mistake is one future re-read. */
    float admit_heat = 8.0f;
};

/* A promotion and its matching demotion. The mover issues two transfers, but they are decided
 * together: a promotion without its demotion would grow the resident set past the slab. */
struct Swap {
    int32_t promote = -1;   /* unit index */
    int32_t demote = -1;
};

/* One movable unit as step() ranks it: its heat, its layer's resident count, its index. */
struct HeatRanked { float h; int32_t rc; int32_t unit; };

struct HeatStats {
    uint64_t dispatches = 0;
    uint64_t proposed = 0, promotions = 0, demotions = 0;
    /* Why a dispatch moved nothing. `refused` is the guard declining, the healthy steady state.
     * `no_candidate` is an empty end of the ranking (everything movable is resident, or nothing
     * is), a budget question rather than a policy one. */
    uint64_t refused = 0, no_candidate = 0;
    /* Progress or thrash. `distinct_promoted` counts first-time promotions (still discovering the
     * working set); `readmits` counts promotions of units demoted earlier, link traffic spent to
     * return to where it started. Readmits say whether the guards are set right. */
    uint64_t distinct_promoted = 0, readmits = 0;
    /* Routed experts and how many were resident, counted on the histogram pass observe() already
     * makes. A miss does not stall: the GEMM reads the expert from its tier, which for a
     * host-pinned unit crosses the link on the step's critical path. `stream_bytes` is that
     * traffic, the cost promotions exist to avoid. Weighted by the histogram's `weight`, since a
     * draft head's histogram stands for several routing passes; the hit rate is unaffected. */
    uint64_t routed = 0, routed_resident = 0, stream_bytes = 0;
};

/* A counter one thread writes while another reads it (the HTTP thread's /stats and LiveView):
 * a relaxed atomic, so the reader sees a whole value from one side of a write or the other.
 * Copyable, a copy taking the current value, so a struct of them copies and resets by
 * assignment. */
template <class T>
class Relaxed {
public:
    Relaxed(T v = 0) : v_(v) {}
    Relaxed(const Relaxed& o) : v_(o.load()) {}
    Relaxed& operator=(const Relaxed& o) {
        v_.store(o.load(), std::memory_order_relaxed);
        return *this;
    }
    operator T() const { return load(); }
    T load() const { return v_.load(std::memory_order_relaxed); }
    Relaxed& operator++() { v_.fetch_add(1, std::memory_order_relaxed); return *this; }
    Relaxed& operator+=(T d) { v_.fetch_add(d, std::memory_order_relaxed); return *this; }

private:
    std::atomic<T> v_;
};

/* HeatStats as the engine counts it, readable from the HTTP thread; snapshot() is the plain copy
 * the readers take. */
struct HeatCounters {
    Relaxed<uint64_t> dispatches, proposed, promotions, demotions, refused, no_candidate,
                      distinct_promoted, readmits, routed, routed_resident, stream_bytes;

    HeatStats snapshot() const {
        HeatStats s;
        s.dispatches        = dispatches;
        s.proposed          = proposed;
        s.promotions        = promotions;
        s.demotions         = demotions;
        s.refused           = refused;
        s.no_candidate      = no_candidate;
        s.distinct_promoted = distinct_promoted;
        s.readmits          = readmits;
        s.routed            = routed;
        s.routed_resident   = routed_resident;
        s.stream_bytes      = stream_bytes;
        return s;
    }
};

/* The per-unit tier mirror HeatEngine keeps for the HTTP thread: one relaxed atomic byte per
 * unit, written by set_tier and read by tier_published. A type of its own because it must be
 * copyable -- HeatEngine is copyable, and a copy takes the tier values into an array of its
 * own -- which a bare unique_ptr of atomics is not. */
struct TierMirror {
    std::unique_ptr<std::atomic<uint8_t>[]> a;
    size_t n = 0;

    void assign(size_t m) {
        n = m;
        a.reset(m ? new std::atomic<uint8_t>[m] : nullptr);
    }
    void set(size_t i, uint8_t v) const { a[i].store(v, std::memory_order_relaxed); }
    uint8_t get(size_t i) const { return a[i].load(std::memory_order_relaxed); }

    TierMirror() = default;
    TierMirror(const TierMirror& o) {
        assign(o.n);
        for (size_t i = 0; i < n; ++i) set(i, o.get(i));
    }
    TierMirror& operator=(const TierMirror& o) {
        if (this == &o) return *this;
        assign(o.n);
        for (size_t i = 0; i < n; ++i) set(i, o.get(i));
        return *this;
    }
};

class HeatEngine {
public:
    HeatEngine() = default;
    ~HeatEngine() { if (rust_) rad_rust_heat_free(rust_); }
    HeatEngine(const HeatEngine& o) : rust_(o.rust_ ? rad_rust_heat_clone(o.rust_) : nullptr) {}
    HeatEngine& operator=(const HeatEngine& o) {
        if (this != &o) {
            void* next = o.rust_ ? rad_rust_heat_clone(o.rust_) : nullptr;
            if (rust_) rad_rust_heat_free(rust_);
            rust_ = next;
        }
        return *this;
    }
    HeatEngine(HeatEngine&& o) noexcept : rust_(o.rust_) { o.rust_ = nullptr; }
    HeatEngine& operator=(HeatEngine&& o) noexcept {
        if (this != &o) {
            if (rust_) rad_rust_heat_free(rust_);
            rust_ = o.rust_;
            o.rust_ = nullptr;
        }
        return *this;
    }

    /* Binds to the plan. A static plan is a mode, not a failure: init returns RAD_OK and
     * enabled() is false. Under Config::deterministic the plan is static and step() proposes
     * nothing for the whole run (spec §17). */
    int init(const Plan& plan, const HeatParams& params);
    bool enabled() const { return rust_ && rad_rust_heat_enabled(rust_); }

    /* ---- input: last step's routing histogram ------------------------------------------------
     *
     * `counts[e]` is how many of the step's tokens routed to expert e of this layer. The credit
     * is the count, not 1: a dispatch reads an expert once however many tokens chose it, but an
     * expert several tokens chose is far likelier to be chosen again soon.
     *
     * `weight` is how many of the layer's routing passes this histogram stands for (see
     * Ctx::last_histogram_reports): 1 for a non-speculative step, n_spec for a draft head. It
     * scales the credit, not the decay, because every layer still decays exactly once a step.
     *
     * When `prefill` is true (a pure prefill pass) and the plan holds SSD/file-tier units, only
     * routing telemetry is updated so bulk NVMe prefills do not wash out the decode hot set. When
     * off-device experts live in host RAM, prefill credits heat normally so long prompts promote
     * their active experts into VRAM. */
    void observe(int32_t layer, const int32_t* counts, int32_t n_expert, float weight = 1.0f,
                 bool prefill = false);
    /* The same, sparse: distinct expert ids and their counts. `counts` may be null for one each. */
    void observe_ids(int32_t layer, const int32_t* experts, const int32_t* counts, int32_t n);
    /* Starts fetching a histogram observe() will read. A row the card copied into host memory
     * misses on every line, so a caller that knows its next rows asks early. */
    static void prefetch(const int32_t* counts, int32_t n_expert) {
        for (int32_t j = 0; j < n_expert; j += 64 / (int32_t)sizeof(int32_t))
            __builtin_prefetch(counts + j);
    }

    /* ---- tier map, written by the mover when a move publishes, not when it is issued ---------
     *
     * Until publish both copies are valid and dispatch reads the old one, so the tier here must
     * match dispatch's view. `set_busy` is what keeps an in-flight unit from being picked again. */
    void set_tier(int32_t unit, Tier t);
    void set_busy(int32_t unit, bool busy);
    Tier tier(int32_t unit) const { return (Tier)rad_rust_heat_tier(rust_, unit); }
    /* The tier as the HTTP thread may safely read it: set_tier mirrors every change into a
     * relaxed atomic, and /stats and LiveView read the mirror. tier_ itself belongs to the
     * dispatch thread; reading it from another thread mid-step is a data race. */
    Tier tier_published(int32_t unit) const {
        return (Tier)rad_rust_heat_tier_published(rust_, unit);
    }
    bool busy(int32_t unit) const { return rad_rust_heat_busy(rust_, unit); }

    /* ---- the hot VRAM cache ----------------------------------------------
     *
     * A unit the file stager admitted keeps heat's history and, while resident, joins the
     * demotion ranking as an evictable victim — but never the promotion ranking: its admission
     * is the stager's own decision (it is read anyway; the slot is the only extra cost), and
     * once evicted it has no address to promote from (the container, read by the stager).
     *
     * set_evictable marks a unit the mover has admitted or may admit. admit_hot is the
     * admission test: heat past the bar and not already in flight. */
    void set_evictable(int32_t unit, bool evictable);
    /* A deposit's plan says Tier::SSD -- non-movable --
     * but its pool slot makes it a PCIe-speed promotion candidate all the same. The deposit
     * flips movability here, keeping the plan's word for everything else. */
    void set_movable(int32_t unit, bool movable);
    bool evictable(int32_t unit) const { return rad_rust_heat_evictable(rust_, unit); }
    bool admit_hot(int32_t unit) const { return rad_rust_heat_admit_hot(rust_, unit); }
    /* True when `unit` is a non-busy, non-pinned VRAM resident whose layer is above
     * `layer_floor_frac` -- used by Mover's near-middle eviction tie-break. */
    bool can_demote_unit(int32_t unit) const;

    /* The best swap available, or false when the guards refuse. */
    bool pick(Swap* out) const;

    /* One step's proposals, at most `moves_per_step` per class.
     *
     * Every unit in the result is marked busy. The caller must either issue the transfer
     * (set_tier() on publish, set_busy(false) after the quarantine) or abandon() the pair. A
     * dropped proposal leaves both units busy forever, with no counter to show it. */
    int step(std::vector<Swap>* out);
    void abandon(const Swap& s);

    float heat(int32_t unit) const { return rad_rust_heat_heat(rust_, unit); }
    /* Resident units in this unit's layer: the tie-break every residency decision needs (see
     * `res_count_`). `pick` uses it on an exact heat tie, and so must anything else that chooses. */
    int32_t layer_residents(int32_t unit) const { return rad_rust_heat_layer_residents(rust_, unit); }
    /* A snapshot by value: the counters are atomics read while the dispatch thread writes them.
     * Engine-internal decisions must use the individual counters (`warm`), not a snapshot. */
    HeatStats stats() const {
        HeatStats s{};
        if (rust_) {
            static_assert(sizeof(HeatStats) == sizeof(RadRustHeatStats), "HeatStats layout mismatch");
            (void)rad_rust_heat_stats(rust_, reinterpret_cast<RadRustHeatStats*>(&s));
        }
        return s;
    }

    /* Exit banner, ending with the per-layer resident counts, which show whether every layer kept
     * its share of slots. */
    std::string report() const;

private:
    void* rust_ = nullptr;
};

}  /* namespace rad */
