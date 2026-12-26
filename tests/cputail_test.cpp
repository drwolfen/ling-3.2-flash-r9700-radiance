/* cputail_test.cpp -- the CPU tail's worker pool (core/runtime/cputail.cpp) on the host: mailboxes
 * laid out as the post kernel writes them, answered by the real workers, every tail row against a
 * scalar reference of the arithmetic (gate_up per 128-block, bf16, silu x up, bf16, FWHT128, int8 a
 * 128-block, down, bf16). The pool sums its blocks in another order, so a bf16 rounding or an int8
 * code can differ at a tie: the rows agree to a relative L2 bound, not bit for bit. */
#include "rad_test.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "../core/runtime/cputail_state.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <linux/futex.h>
#include <memory>
#include <set>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

uint64_t g_seed = 0x2545F4914F6CDD1Dull;
uint32_t rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_seed >> 33);
}
int8_t code() { return (int8_t)((int)(rnd() % 255u) - 127); }
float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

bool have_vnni() { return ct_isa() > 0; }

/* One expert's slice on a rank: gate_up [2 * fc, E] and down [E, fc], int8 codes with a bf16
 * scale per row and 128 of K. */
struct Expert {
    int64_t fc = 0, E = 0;
    std::vector<int8_t>   gu, dn;
    std::vector<uint16_t> gus, dns;
};
Expert make_expert(int64_t fc, int64_t E) {
    Expert x;
    x.fc = fc; x.E = E;
    x.gu.resize((size_t)(2 * fc * E));
    x.dn.resize((size_t)(E * fc));
    x.gus.resize((size_t)(2 * fc * (E / 128)));
    x.dns.resize((size_t)(E * (fc / 128)));
    for (auto& c : x.gu) c = code();
    for (auto& c : x.dn) c = code();
    for (auto& s : x.gus) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    for (auto& s : x.dns) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    return x;
}

/* The tail's arithmetic for one row of activation codes `a` (E int8, scales `as` a group of ag). */
void ref_row(const Expert& x, const int8_t* a, const float* as, int ag, float* out) {
    const int64_t E = x.E, fc = x.fc, nb = E / 128, nbk = fc / 128;
    std::vector<float> g((size_t)(2 * fc));
    for (int64_t n = 0; n < 2 * fc; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nb; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)a[b * 128 + i] * (int32_t)x.gu[(size_t)(n * E + b * 128 + i)];
            acc += (float)s * (as[b * 128 / ag] * rad_bf16_to_f32(x.gus[(size_t)(n * nb + b)]));
        }
        g[(size_t)n] = bfr(acc);
    }
    std::vector<float> v((size_t)fc);
    for (int64_t i = 0; i < fc; ++i) {
        const float gt = g[(size_t)i], up = g[(size_t)(fc + i)];
        v[(size_t)i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
    }
    std::vector<int8_t> q((size_t)fc);
    std::vector<float>  qs((size_t)nbk);
    for (int64_t b = 0; b < nbk; ++b) {
        float* p = v.data() + b * 128;
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float l = p[j], r = p[j + h];
                    p[j] = l + r;
                    p[j + h] = l - r;
                }
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(p[i]));
        const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
        for (int i = 0; i < 128; ++i) {
            const float c = std::min(127.f, std::max(-127.f, p[i] * inv));
            q[(size_t)(b * 128 + i)] = (int8_t)std::nearbyint(c);
        }
        qs[(size_t)b] = sc;
    }
    for (int64_t n = 0; n < E; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nbk; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)q[(size_t)(b * 128 + i)] * (int32_t)x.dn[(size_t)(n * fc + b * 128 + i)];
            acc += (float)s * (qs[(size_t)b] * rad_bf16_to_f32(x.dns[(size_t)(n * nbk + b)]));
        }
        out[n] = bfr(acc);
    }
}

void futex_wake(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* A CtState as Ctx::ct_open lays it out, in ordinary host memory, and its workers. */
struct Pool {
    CtState x;
    std::unique_ptr<CtBox> box{ new CtBox() };
    alignas(64) uint32_t done[16] = {};
    std::vector<uint16_t> plane;
    CtStats st{};

    explicit Pool(int nthr) {
        x.rank = 0;
        x.nthr = nthr;
        x.box = box.get();
        x.done = done;
        plane.assign((size_t)kCtMaxSlots * kCtMaxEmbd, 0xFFFF);
        x.plane = plane.data();
        x.hst = &st;
        x.layers.resize(kCtMaxLayers);
        x.a_q.assign((size_t)kCtMaxRows * kCtMaxEmbd, 0);
        x.a_q_lo.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 2), 0);
        x.a_q_hi.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 2), 0);
        x.a_bias.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 8), 0);
        x.a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 128), 0.f);
        x.gbuf.assign((size_t)kCtMaxSlots * 2 * kCtMaxFf, 0.f);
        x.q_q.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
        x.q_q_lo.assign((size_t)kCtMaxSlots * (kCtMaxFf / 2), 0);
        x.q_q_hi.assign((size_t)kCtMaxSlots * (kCtMaxFf / 2), 0);
        x.q_bias.assign((size_t)kCtMaxSlots * (kCtMaxFf / 8), 0);
        x.q_sc.assign((size_t)kCtMaxSlots * kCtQScStride, 0.f);
        x.last_log_ns = rad_mono_ns();
        x.eng_idle.store(0);   /* as after Ctx::ct_kick: thread 0 polls */
    }
    void start() {
        CtState* xs = &x;
        for (int i = 0; i < x.nthr; ++i) x.thr.emplace_back([xs, i] { ct_worker(*xs, i); });
    }
    void stop() {
        ct_stop_workers(x);
    }
    ~Pool() { stop(); }
    bool wait_done(uint32_t seq, int ms) {
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(done, __ATOMIC_ACQUIRE) != seq)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) return false;
        return true;
    }
};

/* One pass: `rows` tokens of top_k slots, the experts in `ex` taking the listed slots, laid out the
 * way the post kernel lays them out (each job's rows consecutive from row0, `slot` by row). */
struct Pass {
    int rows = 0, top_k = 0, a_group = 128;
    std::vector<int8_t> aq;     /* [rows][E] */
    std::vector<float>  as;     /* [rows][E / a_group] */
    struct Job { int ex; int cls; std::vector<int> slots; };
    std::vector<Job> jobs;
};

/* Posts the pass into the box under `seq`, waits for the pool, and checks every tail row. */
void run_pass(Pool& p, const Pass& ps, const std::vector<Expert>& ex, int layer, uint32_t seq,
              double* rel_out) {
    const int64_t E = ex[0].E;
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = (int32_t)ps.jobs.size();
    for (size_t j = 0; j < ps.jobs.size(); ++j) {
        const Pass::Job& jb = ps.jobs[j];
        const Expert& e = ex[(size_t)jb.ex];
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)e.gu.data();
        o.gus = (uint64_t)(uintptr_t)e.gus.data();
        o.dn = (uint64_t)(uintptr_t)e.dn.data();
        o.dns = (uint64_t)(uintptr_t)e.dns.data();
        o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
        for (int s : jb.slots) b->slot[row++] = s;
    }
    b->rows = ps.rows; b->top_k = ps.top_k; b->layer = layer;
    b->n_embd = (int32_t)E; b->a_group = ps.a_group; b->check = 0;
    b->fmt = kCtFmtI8; b->swiglu_step = 0; b->swiglu_limit = 0.0f;
    std::memcpy(b->aq, ps.aq.data(), ps.aq.size());
    std::memcpy(b->as, ps.as.data(), ps.as.size() * sizeof(float));
    std::fill(p.plane.begin(), p.plane.end(), (uint16_t)0xFFFF);
    __atomic_store_n(&b->seq, seq, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(seq, 5000));

    const int nas = (int)(E / ps.a_group);
    double d2 = 0, r2 = 0;
    std::vector<float> want((size_t)E);
    row = 0;
    for (const Pass::Job& jb : ps.jobs)
        for (int s : jb.slots) {
            const int t = s / ps.top_k;
            ref_row(ex[(size_t)jb.ex], ps.aq.data() + (size_t)t * E, ps.as.data() + (size_t)t * nas,
                    ps.a_group, want.data());
            for (int64_t n = 0; n < E; ++n) {
                const double g = rad_bf16_to_f32(p.plane[(size_t)(row * E + n)]), w = want[(size_t)n];
                d2 += (g - w) * (g - w);
                r2 += w * w;
            }
            ++row;
        }
    /* Rows past the tail's are not written. */
    for (size_t i = (size_t)(row * E); i < (size_t)((row + 1) * E); ++i)
        CHECK_EQ(p.plane[i], (uint16_t)0xFFFF);
    *rel_out = r2 > 0 ? std::sqrt(d2 / r2) : 0.0;
}

Pass make_pass(int rows, int top_k, int64_t E, int a_group, int n_ex) {
    Pass ps;
    ps.rows = rows; ps.top_k = top_k; ps.a_group = a_group;
    ps.aq.resize((size_t)(rows * E));
    for (auto& c : ps.aq) c = code();
    ps.as.resize((size_t)(rows * (E / a_group)));
    for (auto& s : ps.as) s = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
    /* Slot (t, j) to expert (t * 7 + j * 3) % n_ex, every expert that gets a slot one job. */
    std::vector<std::vector<int>> by((size_t)n_ex);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < top_k; ++j) by[(size_t)((t * 7 + j * 3) % n_ex)].push_back(t * top_k + j);
    for (int e = 0; e < n_ex; ++e)
        if (!by[(size_t)e].empty()) ps.jobs.push_back({ e, e & 1, by[(size_t)e] });
    return ps;
}

}  // namespace

TEST(the_pool_answers_every_mailbox_with_the_tails_rows) {
    if (!have_vnni()) SKIP("the host has neither AVX-512 VNNI nor AVX-VNNI");
    /* Two parity classes of different widths (128 and 256 of an expert on this rank), 256 wide,
     * activation scales a group of 128 and of 256, from one token to the 16-token bound. */
    const int64_t E = 256;
    std::vector<Expert> ex;
    for (int e = 0; e < 6; ++e) ex.push_back(make_expert(e & 1 ? 256 : 128, E));
    Pool p(3);
    const int layer = 5;
    p.x.layers[(size_t)layer].wq[0] = 128;
    p.x.layers[(size_t)layer].wq[1] = 256;
    p.x.layers[(size_t)layer].wmax = 256;
    p.start();
    uint32_t seq = 0;
    struct Case { int rows, top_k, a_group; };
    for (const Case cs : { Case{ 1, 4, 128 }, Case{ 4, 4, 256 }, Case{ 16, 2, 128 },
                           Case{ 3, 6, 128 } }) {
        const Pass ps = make_pass(cs.rows, cs.top_k, E, cs.a_group, (int)ex.size());
        double rel = 1;
        run_pass(p, ps, ex, layer, ++seq, &rel);
        std::printf("  %d token(s) x top-%d, a_group %d: %zu jobs, rel l2 %.3e\n", cs.rows, cs.top_k,
                    cs.a_group, ps.jobs.size(), rel);
        CHECK(rel < 1e-2);
    }
    p.stop();   /* joined: thread 0's counters are settled */
    CHECK_EQ(p.x.n_layers, (uint64_t)seq);
}

TEST(an_idle_pool_sleeps_and_a_kick_wakes_it) {
    if (!have_vnni()) SKIP("the host has neither AVX-512 VNNI nor AVX-VNNI");
    const int64_t E = 128;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(2);
    p.x.idle_ns = 2000000ull;   /* 2 ms */
    const int layer = 0;
    p.x.layers[0].wq[0] = p.x.layers[0].wq[1] = p.x.layers[0].wmax = 128;
    p.start();
    const Pass ps = make_pass(2, 2, E, 128, 2);
    double rel = 1;
    run_pass(p, ps, ex, layer, 1, &rel);
    CHECK(rel < 1e-2);
    /* The step loop's idle branch (Ctx::ct_idle): thread 0 blocks on its futex. */
    p.x.idle_since_ns.store(0);
    p.x.eng_idle.store(1);
    const auto t0 = std::chrono::steady_clock::now();
    while (!p.x.t0_sleeping.load() &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(p.x.t0_sleeping.load() == 1);
    /* A step is issued (Ctx::ct_kick), then its mailbox. */
    p.x.eng_idle.store(0);
    p.x.kick.fetch_add(1);
    futex_wake(&p.x.kick);
    const auto t1 = std::chrono::steady_clock::now();
    run_pass(p, ps, ex, layer, 2, &rel);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    p.stop();   /* joined: thread 0's counters are settled */
    std::printf("  woke and answered in %.2f ms after %llu sleep(s)\n", ms,
                (unsigned long long)p.x.t0_sleeps);
    CHECK(rel < 1e-2);
    CHECK(p.x.t0_sleeps >= 1);
    CHECK(ms < 500.0);
}

TEST(ctbox_in_flight_gate_blocks_repost_until_late_worker_finishes) {
    /* Verify the CtCtl::in_flight protocol with a live worker pool (0-job mailboxes need no VNNI,
     * so this regression test runs on every host): after a merge timeout leaves `in_flight = 1`,
     * subsequent posts must be blocked without touching CtBox until the late worker publishes
     * `*done == ctl.ctr`, after which offloading resumes cleanly. */
    CHECK_EQ(ct_ctl_next_seq(0u), 1u);
    CHECK_EQ(ct_ctl_next_seq(0xFFFFFFFFu), 1u);

    Pool p(3);
    p.x.idle_ns = 1000000ull;   /* 1 ms */
    p.x.idle_since_ns.store(0);
    p.x.eng_idle.store(1);
    p.start();

    /* Case A: thread 0 is asleep on `kick` when mailbox 1 is posted and times out. */
    const auto sleep_t0 = std::chrono::steady_clock::now();
    while (!p.x.t0_sleeping.load() &&
           std::chrono::steady_clock::now() - sleep_t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(p.x.t0_sleeping.load() == 1);
    /* Give thread 0 a short margin past `t0_sleeping = 1` to enter `futex_wait`. */
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    CtCtl ctl{};
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CtBox* b = p.box.get();
    b->n_jobs = 0; b->rows = 0; b->top_k = 1; b->layer = 7;
    b->n_embd = 128; b->a_group = 128; b->check = 0;
    const uint32_t s1 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s1;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s1, __ATOMIC_RELEASE);

    /* Simulate a merge timeout before thread 0 wakes: `ctl.in_flight` stays 1. */
    CHECK(!p.wait_done(s1, 10));
    for (int attempt = 0; attempt < 10; ++attempt) {
        CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
        CHECK_EQ(ctl.in_flight, 1u);
        CHECK_EQ(ctl.ctr, s1);
        CHECK_EQ(b->layer, 7);
    }

    /* Wake thread 0: it reads the intact mailbox 1 and publishes `*done = s1`. */
    p.x.eng_idle.store(0);
    p.x.kick.fetch_add(1);
    futex_wake(&p.x.kick);
    REQUIRE(p.wait_done(s1, 5000));

    /* Next post observes `*done == ctl.ctr`, clears `in_flight`, and posts mailbox 2. */
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 0u);
    b->layer = 8;
    const uint32_t s2 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s2;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s2, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(s2, 5000));
    ctl.in_flight = 0u;   /* normal non-timeout merge clears in_flight */

    /* Case B: thread 0 is actively stalled mid-layer (stall_ms = 200) when merge times out. */
    p.x.stall_layer = 9;
    p.x.stall_after = 0;
    p.x.stall_ms = 200;
    p.x.stalled = false;
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    b->layer = 9;
    const uint32_t s3 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s3;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s3, __ATOMIC_RELEASE);

    CHECK(!p.wait_done(s3, 15));
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 1u);
    CHECK_EQ(b->layer, 9);

    REQUIRE(p.wait_done(s3, 5000));
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 0u);
    b->layer = 10;
    const uint32_t s4 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s4;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s4, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(s4, 5000));
    ctl.in_flight = 0u;

    /* Sticky `dead` permanently blocks claims even when `in_flight == 0`. */
    ctl.dead = 1u;
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));

    p.stop();
    CHECK_EQ(p.x.n_layers, 4ull);
}

TEST(timeout_repost_with_vnni_preserves_box_pointers_and_accuracy) {
    if (!have_vnni()) SKIP("the host has neither AVX-512 VNNI nor AVX-VNNI");
    const int64_t E = 128;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(3);
    p.x.layers[0].wq[0] = p.x.layers[0].wq[1] = p.x.layers[0].wmax = 128;
    p.x.stall_layer = 0;
    p.x.stall_after = 0;
    p.x.stall_ms = 200;
    p.start();

    CtCtl ctl{};
    const Pass ps1 = make_pass(2, 2, E, 128, 2);
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = (int32_t)ps1.jobs.size();
    for (size_t j = 0; j < ps1.jobs.size(); ++j) {
        const Pass::Job& jb = ps1.jobs[j];
        const Expert& e = ex[(size_t)jb.ex];
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)e.gu.data();
        o.gus = (uint64_t)(uintptr_t)e.gus.data();
        o.dn = (uint64_t)(uintptr_t)e.dn.data();
        o.dns = (uint64_t)(uintptr_t)e.dns.data();
        o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
        for (int s : jb.slots) b->slot[row++] = s;
    }
    b->rows = ps1.rows; b->top_k = ps1.top_k; b->layer = 0;
    b->n_embd = (int32_t)E; b->a_group = ps1.a_group; b->check = 0;
    std::memcpy(b->aq, ps1.aq.data(), ps1.aq.size());
    std::memcpy(b->as, ps1.as.data(), ps1.as.size() * sizeof(float));
    ctl.ctr = ct_ctl_next_seq(ctl.ctr);
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, ctl.ctr, __ATOMIC_RELEASE);

    /* Timeout while worker is mid-stall: reposts are blocked, keeping weight pointers intact. */
    CHECK(!p.wait_done(ctl.ctr, 15));
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
    REQUIRE(p.wait_done(ctl.ctr, 5000));

    /* Next layer claims cleanly and matches scalar reference. */
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    const Pass ps2 = make_pass(2, 2, E, 128, 2);
    double rel = 1.0;
    run_pass(p, ps2, ex, 0, ct_ctl_next_seq(ctl.ctr), &rel);
    CHECK(rel < 1e-2);
    p.stop();
}

TEST(dead_state_is_isolated_per_engine_group) {
    int eng_a = 0, eng_b = 0;
    CtStats st_a0{}, st_a1{}, st_b0{};
    CtState a0, a1, b0;
    a0.rank = 0; a0.hst = &st_a0; a0.group_key = &eng_a; a0.group_dead = ct_group_dead_acquire(&eng_a);
    a1.rank = 1; a1.hst = &st_a1; a1.group_key = &eng_a; a1.group_dead = ct_group_dead_acquire(&eng_a);
    b0.rank = 0; b0.hst = &st_b0; b0.group_key = &eng_b; b0.group_dead = ct_group_dead_acquire(&eng_b);

    CHECK(a0.group_dead.get() == a1.group_dead.get());
    CHECK(a0.group_dead.get() != b0.group_dead.get());

    /* Rank 0 of engine A dies: rank 1 of engine A follows, while engine B stays alive. */
    st_a0.timeouts = 3;
    st_a0.dead = 1;
    CHECK(!ct_poll_dead(a0));
    CHECK(a0.dead_told);
    CHECK_EQ(a0.group_dead->load(), 1);

    CHECK(ct_poll_dead(a1));
    CHECK(a1.dead_told);
    CHECK(!ct_poll_dead(a1));   /* fires only once */

    CHECK(!ct_poll_dead(b0));
    CHECK(!b0.dead_told);
    CHECK_EQ(b0.group_dead->load(), 0);

    /* After engine A closes all ranks, reusing the same key address starts clean (not poisoned). */
    ct_group_dead_release(a0.group_key, a0.group_dead);
    ct_group_dead_release(a1.group_key, a1.group_dead);
    auto fresh_a = ct_group_dead_acquire(&eng_a);
    CHECK_EQ(fresh_a->load(), 0);
    ct_group_dead_release(&eng_a, fresh_a);
    ct_group_dead_release(b0.group_key, b0.group_dead);

    /* Null key creates strictly private dead flags. */
    auto p0 = ct_group_dead_acquire(nullptr);
    auto p1 = ct_group_dead_acquire(nullptr);
    CHECK(p0.get() != p1.get());
    p0->store(1);
    CHECK_EQ(p1->load(), 0);
}

TEST(worker_cpu_affinity_handles_nthr_over_8_without_negatives_or_collisions) {
    /* Default CCD-top placement preserved for nthr <= 8. */
    for (int id = 0; id < 7; ++id) {
        CHECK_EQ(ct_worker_cpu(0, 7, id, -1, 32), 1 + id);
        CHECK_EQ(ct_worker_cpu(1, 7, id, -1, 32), 9 + id);
    }
    for (int id = 0; id < 8; ++id) {
        CHECK_EQ(ct_worker_cpu(0, 8, id, -1, 32), id);
        CHECK_EQ(ct_worker_cpu(1, 8, id, -1, 32), 8 + id);
    }

    /* nthr > 8: never negative and strictly disjoint across ranks. */
    for (int nthr : { 9, 12, 16, 32 }) {
        std::set<int> seen;
        for (int rank = 0; rank < 4; ++rank) {
            for (int id = 0; id < nthr; ++id) {
                const int cpu = ct_worker_cpu(rank, nthr, id, -1, 256);
                CHECK(cpu >= 0);
                CHECK(cpu < 256);
                CHECK(seen.insert(cpu).second);
            }
        }
    }

    /* Beyond online CPU count: leave unpinned (-1) rather than colliding or passing invalid CPU. */
    CHECK_EQ(ct_worker_cpu(1, 12, 0, -1, 16), 12);
    CHECK_EQ(ct_worker_cpu(1, 12, 3, -1, 16), 15);
    CHECK_EQ(ct_worker_cpu(1, 12, 4, -1, 16), -1);

    /* Explicit RADIANCE_CPU_TAIL_CPU0 base, invalid args, and overflow guard. */
    CHECK_EQ(ct_worker_cpu(0, 12, 0, 4, 64), 4);
    CHECK_EQ(ct_worker_cpu(1, 12, 0, 4, 64), 16);
    CHECK_EQ(ct_worker_cpu(-1, 7, 0, -1, 32), -1);
    CHECK_EQ(ct_worker_cpu(0, 0, 0, -1, 32), -1);
    CHECK_EQ(ct_worker_cpu(0, 7, 7, -1, 32), -1);
    CHECK_EQ(ct_worker_cpu(1, 8, 0, INT_MAX, 32), -1);
}

TEST(cpulist_parses_ranges_and_hybrid_pinning_maps_ranks_in_order) {
    const std::vector<int> e = ct_parse_cpulist("8-23\n");
    CHECK_EQ((int)e.size(), 16);
    CHECK_EQ(e.front(), 8);
    CHECK_EQ(e.back(), 23);
    const std::vector<int> m = ct_parse_cpulist("0-1,4,6-7");
    CHECK_EQ((int)m.size(), 5);
    CHECK_EQ(m[2], 4);
    CHECK_EQ(m[4], 7);
    CHECK(ct_parse_cpulist("").empty());
    CHECK(ct_parse_cpulist("x").empty());
    for (int id = 0; id < 7; ++id) {
        CHECK_EQ(ct_worker_cpu_list(e, 0, 7, id), 8 + id);
        CHECK_EQ(ct_worker_cpu_list(e, 1, 7, id), 15 + id);
    }
    CHECK_EQ(ct_worker_cpu_list(e, 2, 7, 2), -1);   /* past the list: unpinned */
    CHECK_EQ(ct_worker_cpu_list(e, 0, 7, 7), -1);   /* id out of range */
}

TEST(watchdog_ticks_scales_with_device_wall_clock_rate) {
    unsigned long long khz = 0;
    /* 100 MHz (RDNA 3/4): 2000 ms = 200,000,000 ticks. */
    CHECK_EQ(ct_watchdog_ticks(2000, 100000, &khz), 200000000ull);
    CHECK_EQ(khz, 100000ull);
    /* 25 MHz (CDNA / Vega): 2000 ms = 50,000,000 ticks (not 4x too slow). */
    CHECK_EQ(ct_watchdog_ticks(2000, 25000, &khz), 50000000ull);
    CHECK_EQ(khz, 25000ull);
    /* Invalid wall_khz falls back safely to 100000 kHz. */
    CHECK_EQ(ct_watchdog_ticks(1500, 0, &khz), 150000000ull);
    CHECK_EQ(khz, 100000ull);
    CHECK_EQ(ct_watchdog_ticks(1500, -5, &khz), 150000000ull);
    CHECK_EQ(khz, 100000ull);
    /* watchdog_ms clamps to [1, 5000]. */
    CHECK_EQ(ct_watchdog_ticks(0, 25000, &khz), 25000ull);
    CHECK_EQ(ct_watchdog_ticks(99999, 25000, &khz), 125000000ull);
}

TEST(shutdown_wakes_sleeping_helpers_without_one_second_stall) {
    /* Wait until thread 0 and all helper threads are blocked in futex_wait, then verify
     * ct_stop_workers() wakes every thread promptly instead of stalling for the 1 s timeout. */
    for (int iter = 0; iter < 5; ++iter) {
        Pool p(4);
        p.x.idle_ns = 1000000ull;   /* 1 ms */
        p.x.idle_since_ns.store(0);
        p.x.eng_idle.store(1);
        p.start();
        const auto wait_t0 = std::chrono::steady_clock::now();
        while ((p.x.t0_sleeping.load() == 0 || p.x.sleepers.load() < 3) &&
               std::chrono::steady_clock::now() - wait_t0 < std::chrono::seconds(3))
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        REQUIRE(p.x.t0_sleeping.load() == 1);
        REQUIRE(p.x.sleepers.load() == 3);

        const auto stop_t0 = std::chrono::steady_clock::now();
        p.stop();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stop_t0).count();
        CHECK(ms < 200.0);
    }

    /* Rapid shutdowns right across the idle threshold to stress the futex-entry race window. */
    for (int iter = 0; iter < 10; ++iter) {
        Pool p(4);
        p.x.idle_ns = 1000000ull;   /* 1 ms */
        p.x.idle_since_ns.store(0);
        p.x.eng_idle.store(1);
        p.start();
        if (iter & 3) std::this_thread::sleep_for(std::chrono::milliseconds(iter & 3));
        const auto stop_t0 = std::chrono::steady_clock::now();
        p.stop();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stop_t0).count();
        CHECK(ms < 200.0);
    }
}

TEST(shutdown_during_stalled_layer_does_not_deadlock) {
    /* Stop while thread 0 is stalled between reading `box->seq` and publishing `x.go`: helpers
     * must stay alive through the layer's barriers (via `go_stop`, not `stop`) and then exit
     * cleanly once thread 0 completes the layer, never deadlocking at `barrier()`. */
    Pool p(4);
    p.x.stall_layer = 3;
    p.x.stall_after = 0;
    p.x.stall_ms = 120;
    p.start();

    CtBox* b = p.box.get();
    b->n_jobs = 0; b->rows = 0; b->top_k = 1; b->layer = 3;
    b->n_embd = 128; b->a_group = 128; b->check = 0;
    __atomic_store_n(&b->seq, 1u, __ATOMIC_RELEASE);

    /* Wait until thread 0 enters the stall before calling stop(). */
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const auto stop_t0 = std::chrono::steady_clock::now();
    p.stop();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - stop_t0).count();
    CHECK_EQ(__atomic_load_n(p.done, __ATOMIC_ACQUIRE), 1u);
    CHECK_EQ(p.x.n_layers, 1ull);
    CHECK(ms < 2000.0);
}

/* Regression test: weights equal to int8_t(-128) (valid under libquant clamp=full) paired with
 * negative activations must not overflow 8-bit signed negation and flip the product sign. */
TEST(the_pool_handles_int8_min_weights_without_sign_flip) {
    if (!have_vnni()) SKIP("the host has neither AVX-512 VNNI nor AVX-VNNI");
    const int64_t E = 256;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    /* Populate gate_up and down weights heavily with -128 (0x80) and activations with negative codes. */
    for (Expert& e : ex) {
        for (size_t i = 0; i < e.gu.size(); ++i) e.gu[i] = (i % 3 == 0) ? (int8_t)-128 : code();
        for (size_t i = 0; i < e.dn.size(); ++i) e.dn[i] = (i % 3 == 0) ? (int8_t)-128 : code();
    }
    Pool p(2);
    const int layer = 2;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = p.x.layers[(size_t)layer].wmax = 128;
    p.start();
    Pass ps = make_pass(4, 2, E, 128, 2);
    for (size_t i = 0; i < ps.aq.size(); ++i)
        ps.aq[i] = (i % 2 == 0) ? (int8_t)-128 : (int8_t)-64;
    double rel = 1;
    run_pass(p, ps, ex, layer, 1, &rel);
    p.stop();
    std::printf("  int8(-128) weights + negative activations: rel l2 %.3e\n", rel);
    CHECK(rel < 1e-2);
}

TEST(the_pool_computes_w4nl64_ling32_dimensions_and_swiglu_step) {
    if (!have_vnni()) SKIP("the host has no supported CPU-tail ISA");
    /* Exact Ling-3.2 TP=2 dimensions: E=4096, wq={512, 640}, w4nl64 (r4d.moew4nh64.w + fp8_e4m3
     * 1x64 scales), plus swiglu_step=1, limit=10.0 (layers 64..71) and a_group in {128, 256}. */
    static constexpr int8_t kMag[8] = { 6, 17, 29, 42, 58, 74, 95, 116 };
    static constexpr float kUnit = 0x1p-13f * 0.18965f;
    auto w4_val = [&](uint8_t nib) -> int {
        const int m = kMag[nib & 7u];
        return (nib & 8u) ? -m : m;
    };
    struct W4Expert {
        int64_t fc = 0, E = 0;
        std::vector<uint8_t> gu, dn, gus, dns;
    };
    auto make_w4 = [&](int64_t fc, int64_t E) {
        W4Expert x;
        x.fc = fc; x.E = E;
        x.gu.resize((size_t)(2 * fc * (E / 2)));
        x.dn.resize((size_t)(E * (fc / 2)));
        x.gus.resize((size_t)(2 * fc * (E / 64)));
        x.dns.resize((size_t)(E * (fc / 64)));
        for (auto& c : x.gu) c = (uint8_t)(rnd() & 0xFFu);
        for (auto& c : x.dn) c = (uint8_t)(rnd() & 0xFFu);
        /* Positive E4M3 codes in [0x20..0x48] (finite, non-NaN, well-scaled). */
        for (auto& s : x.gus) s = (uint8_t)(0x24u + (rnd() % 24u));
        for (auto& s : x.dns) s = (uint8_t)(0x24u + (rnd() % 24u));
        return x;
    };
    auto ref_w4 = [&](const W4Expert& x, const int8_t* a, const float* as, int ag,
                      int swiglu_step, float swiglu_limit, float* out) {
        const int64_t E = x.E, fc = x.fc;
        std::vector<float> g((size_t)(2 * fc));
        for (int64_t n = 0; n < 2 * fc; ++n) {
            float acc = 0.f;
            for (int64_t g64 = 0; g64 < E / 64; ++g64) {
                int32_t s = 0;
                const uint8_t* wp = x.gu.data() + (size_t)(n * (E / 2) + g64 * 32);
                const int8_t* ap = a + g64 * 64;
                for (int dw = 0; dw < 8; ++dw) {
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t by = wp[dw * 4 + j];
                        s += (int32_t)ap[dw * 8 + j] * w4_val(by & 0xFu);
                        s += (int32_t)ap[dw * 8 + 4 + j] * w4_val(by >> 4);
                    }
                }
                const float ws = rad_fp8e4m3_to_f32(x.gus[(size_t)(n * (E / 64) + g64)]) * kUnit;
                acc += (float)s * (as[(g64 * 64) / ag] * ws);
            }
            g[(size_t)n] = bfr(acc);
        }
        std::vector<float> v((size_t)fc);
        for (int64_t i = 0; i < fc; ++i) {
            const float gt = g[(size_t)i], up = g[(size_t)(fc + i)];
            float gv = gt / (1.0f + std::exp(-gt));
            float uv = up;
            if (swiglu_step && swiglu_limit > 0.f) {
                gv = std::min(gv, swiglu_limit);
                uv = std::clamp(uv, -swiglu_limit, swiglu_limit);
            }
            v[(size_t)i] = bfr(gv * uv);
        }
        std::vector<int8_t> q((size_t)fc);
        std::vector<float> qs((size_t)(fc / 128));
        for (int64_t b = 0; b < fc / 128; ++b) {
            float* p = v.data() + b * 128;
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; i += 2 * h)
                    for (int j = i; j < i + h; ++j) {
                        const float l = p[j], r = p[j + h];
                        p[j] = l + r;
                        p[j + h] = l - r;
                    }
            float amax = 0.f;
            for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
            for (int i = 0; i < 128; ++i) {
                const float c = std::clamp(p[i] * inv, -127.f, 127.f);
                q[(size_t)(b * 128 + i)] = (int8_t)std::nearbyint(c);
            }
            qs[(size_t)b] = sc;
        }
        for (int64_t n = 0; n < E; ++n) {
            float acc = 0.f;
            for (int64_t g64 = 0; g64 < fc / 64; ++g64) {
                int32_t s = 0;
                const uint8_t* wp = x.dn.data() + (size_t)(n * (fc / 2) + g64 * 32);
                const int8_t* qp = q.data() + g64 * 64;
                for (int dw = 0; dw < 8; ++dw) {
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t by = wp[dw * 4 + j];
                        s += (int32_t)qp[dw * 8 + j] * w4_val(by & 0xFu);
                        s += (int32_t)qp[dw * 8 + 4 + j] * w4_val(by >> 4);
                    }
                }
                const float ws = rad_fp8e4m3_to_f32(x.dns[(size_t)(n * (fc / 64) + g64)]) * kUnit;
                acc += (float)s * (qs[(size_t)(g64 / 2)] * ws);
            }
            out[n] = bfr(acc);
        }
    };

    const int64_t E = 4096;
    std::vector<W4Expert> ex = { make_w4(512, E), make_w4(640, E) };
    Pool p(4);
    const int layer = 65;
    p.x.layers[(size_t)layer].wq[0] = 512;
    p.x.layers[(size_t)layer].wq[1] = 640;
    p.x.layers[(size_t)layer].wmax = 640;
    p.x.layers[(size_t)layer].fmt = kCtFmtW4nl64;
    p.start();

    uint32_t seq = 0;
    struct Case { int rows, top_k, a_group, step; float lim; };
    for (const Case cs : { Case{ 1, 2, 128, 0, 0.f }, Case{ 2, 2, 256, 1, 10.f } }) {
        const Pass ps = make_pass(cs.rows, cs.top_k, E, cs.a_group, (int)ex.size());
        CtBox* b = p.box.get();
        int row = 0;
        b->n_jobs = (int32_t)ps.jobs.size();
        for (size_t j = 0; j < ps.jobs.size(); ++j) {
            const Pass::Job& jb = ps.jobs[j];
            const W4Expert& e = ex[(size_t)jb.ex];
            CtJob& o = b->jobs[j];
            o.gu = (uint64_t)(uintptr_t)e.gu.data();
            o.gus = (uint64_t)(uintptr_t)e.gus.data();
            o.dn = (uint64_t)(uintptr_t)e.dn.data();
            o.dns = (uint64_t)(uintptr_t)e.dns.data();
            o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
            for (int s : jb.slots) b->slot[row++] = s;
        }
        b->rows = ps.rows; b->top_k = ps.top_k; b->layer = layer;
        b->n_embd = (int32_t)E; b->a_group = ps.a_group; b->check = 0;
        b->fmt = kCtFmtW4nl64; b->swiglu_step = cs.step; b->swiglu_limit = cs.lim;
        std::memcpy(b->aq, ps.aq.data(), ps.aq.size());
        std::memcpy(b->as, ps.as.data(), ps.as.size() * sizeof(float));
        std::fill(p.plane.begin(), p.plane.end(), (uint16_t)0xFFFF);
        __atomic_store_n(&b->seq, ++seq, __ATOMIC_RELEASE);
        REQUIRE(p.wait_done(seq, 5000));

        const int nas = (int)(E / ps.a_group);
        double d2 = 0, r2 = 0;
        std::vector<float> want((size_t)E);
        row = 0;
        for (const Pass::Job& jb : ps.jobs)
            for (int s : jb.slots) {
                const int t = s / ps.top_k;
                ref_w4(ex[(size_t)jb.ex], ps.aq.data() + (size_t)t * E,
                       ps.as.data() + (size_t)t * nas, ps.a_group, cs.step, cs.lim, want.data());
                for (int64_t n = 0; n < E; ++n) {
                    const double g = rad_bf16_to_f32(p.plane[(size_t)(row * E + n)]), w = want[(size_t)n];
                    d2 += (g - w) * (g - w);
                    r2 += w * w;
                }
                ++row;
            }
        const double rel = r2 > 0 ? std::sqrt(d2 / r2) : 0.0;
        std::printf("  w4nl64 E=4096 wq={512,640} rows=%d ag=%d step=%d: rel l2 %.3e\n",
                    cs.rows, cs.a_group, cs.step, rel);
        CHECK(rel < 1e-2);
    }
    p.stop();
}

TEST(dual_socket_numa_physical_core_pinning_skips_reserved_and_ht_cores) {
    /* Dual Xeon Platinum 8160 topology: node0 = "0-23,48-71", node1 = "24-47,72-95". */
    for (int id = 0; id < 20; ++id) {
        CHECK_EQ(ct_numa_phys_cpu_from_list("0-23,48-71\n", 20, id), 4 + id);
        CHECK_EQ(ct_numa_phys_cpu_from_list("24-47,72-95\n", 20, id), 28 + id);
    }
    /* More threads than physical cores in first range -> -1 (caller falls back). */
    CHECK_EQ(ct_numa_phys_cpu_from_list("0-23,48-71", 25, 0), -1);
    CHECK_EQ(ct_numa_phys_cpu_from_list("", 8, 0), -1);
    CHECK_EQ(ct_numa_phys_cpu_from_list("0-23", 0, 0), -1);
    CHECK_EQ(ct_numa_phys_cpu_from_list("0-23", 8, 8), -1);
}

TEST(dot_2w_w4nl64_matches_scalar_for_nr_1_to_8) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) SKIP("host lacks AVX-512BW");
    static constexpr int8_t kMag[8] = { 6, 17, 29, 42, 58, 74, 95, 116 };
    static constexpr float kUnit = 0x1p-13f * 0.18965f;
    auto w4_val = [&](uint8_t nib) -> int {
        const int m = kMag[nib & 7u];
        return (nib & 8u) ? -m : m;
    };
    const int nb = 32;  /* E = 4096 */
    const int E = nb * 128;
    const int64_t w_stride = E / 2;
    const int64_t s_stride = E / 64;
    std::vector<uint8_t> w((size_t)(2 * w_stride));
    std::vector<uint8_t> ws((size_t)(2 * s_stride));
    for (auto& c : w) c = (uint8_t)(rnd() & 0xFFu);
    for (auto& s : ws) s = (uint8_t)(0x24u + (rnd() % 24u));

    const int max_nr = 8;
    std::vector<std::vector<int8_t>> aq_raw(max_nr, std::vector<int8_t>((size_t)E));
    std::vector<CtAlignedBuf<int8_t>> aq_lo(max_nr), aq_hi(max_nr);
    std::vector<std::vector<float>> asc(max_nr, std::vector<float>((size_t)nb));
    const int8_t* lo_p[max_nr];
    const int8_t* hi_p[max_nr];
    const float* sc_p[max_nr];
    for (int r = 0; r < max_nr; ++r) {
        aq_lo[r].assign((size_t)(E / 2), 0);
        aq_hi[r].assign((size_t)(E / 2), 0);
        for (int i = 0; i < E; ++i) aq_raw[r][(size_t)i] = (int8_t)((int)(rnd() % 256u) - 128);
        for (int g = 0; g < E; g += 8)
            for (int j = 0; j < 4; ++j) {
                const int8_t a0 = aq_raw[r][(size_t)(g + j)];
                const int8_t a1 = aq_raw[r][(size_t)(g + 4 + j)];
                aq_lo[r][(size_t)((g >> 1) + j)] = a0 == (int8_t)-128 ? (int8_t)-127 : a0;
                aq_hi[r][(size_t)((g >> 1) + j)] = a1 == (int8_t)-128 ? (int8_t)-127 : a1;
            }
        for (int b = 0; b < nb; ++b)
            asc[r][(size_t)b] = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
        lo_p[r] = aq_lo[r].data();
        hi_p[r] = aq_hi[r].data();
        sc_p[r] = asc[r].data();
    }

    for (int ash : { 0, 1 }) {
        for (int nr : { 1, 2, 3, 4, 5, 7, 8 }) {
            float got[2 * max_nr] = {};
            REQUIRE(ct_dot_2w_w4nl64_test(w.data(), w_stride, ws.data(), s_stride, nb, lo_p, hi_p,
                                          sc_p, ash, nr, got, max_nr));
            double d2 = 0.0, r2 = 0.0;
            for (int m = 0; m < 2; ++m) {
                for (int r = 0; r < nr; ++r) {
                    float ref = 0.0f;
                    for (int g64 = 0; g64 < E / 64; ++g64) {
                        int32_t s = 0;
                        const uint8_t* wp = w.data() + (size_t)m * w_stride + g64 * 32;
                        for (int dw = 0; dw < 8; ++dw) {
                            for (int j = 0; j < 4; ++j) {
                                const uint8_t by = wp[dw * 4 + j];
                                const int8_t a0 = aq_raw[r][(size_t)(g64 * 64 + dw * 8 + j)];
                                const int8_t a1 = aq_raw[r][(size_t)(g64 * 64 + dw * 8 + 4 + j)];
                                const int c0 = a0 == (int8_t)-128 ? -127 : a0;
                                const int c1 = a1 == (int8_t)-128 ? -127 : a1;
                                s += c0 * w4_val(by & 0xFu) + c1 * w4_val(by >> 4);
                            }
                        }
                        const float wsc =
                            rad_fp8e4m3_to_f32(ws[(size_t)m * s_stride + g64]) * kUnit;
                        ref += (float)s * (asc[r][(size_t)((g64 / 2) >> ash)] * wsc);
                    }
                    const double diff = (double)got[m * max_nr + r] - (double)ref;
                    d2 += diff * diff;
                    r2 += (double)ref * (double)ref;
                }
            }
            const double rel = r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
            CHECK(rel < 1e-6);
        }
    }
}

TEST(expf_avx512f_matches_std_exp_within_1e6) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) SKIP("host lacks AVX-512F");
    const int N = 1001;
    std::vector<float> in((size_t)N), got((size_t)N);
    for (int i = 0; i < N; ++i)
        in[(size_t)i] = -80.0f + 100.0f * (float)i / (float)(N - 1);
    REQUIRE(ct_expf_avx512f_test(in.data(), got.data(), N));
    double max_rel = 0.0;
    for (int i = 0; i < N; ++i) {
        const float want = std::exp(in[(size_t)i]);
        CHECK(std::isfinite(got[(size_t)i]));
        const double rel = std::fabs((double)got[(size_t)i] - (double)want) /
                           std::max(1e-38, std::fabs((double)want));
        if (rel > max_rel) max_rel = rel;
    }
    std::printf("  expf_avx512f [-80, 20]: max rel err %.3e\n", max_rel);
    CHECK(max_rel < 1e-6);

    /* Clamp boundary checks: no NaN/Inf, clean flush to 0 below -88. */
    const float edges[] = { -1000.f, -100.f, -88.5f, -88.0f, -87.0f, 0.f, 87.0f, 88.0f, 88.5f,
                            100.f, 1000.f };
    const int NE = (int)(sizeof(edges) / sizeof(edges[0]));
    float eg[sizeof(edges) / sizeof(edges[0])] = {};
    REQUIRE(ct_expf_avx512f_test(edges, eg, NE));
    for (int i = 0; i < NE; ++i) CHECK(std::isfinite(eg[i]));
    CHECK_EQ(eg[0], 0.0f);
    CHECK_EQ(eg[1], 0.0f);
    CHECK_EQ(eg[2], 0.0f);
    CHECK_EQ(eg[3], 0.0f);
    CHECK(eg[7] > 1e38f);
    CHECK_EQ(eg[9], eg[7]);
    CHECK_EQ(eg[10], eg[7]);
}

TEST(phase_b_block_vectorized_fused_prep_matches_scalar) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) SKIP("host lacks AVX-512BW");
    alignas(64) float gt[128], up[128];
    for (int i = 0; i < 128; ++i) {
        gt[i] = -15.0f + 30.0f * (float)(rnd() % 10000u) / 10000.0f;
        up[i] = -20.0f + 40.0f * (float)(rnd() % 10000u) / 10000.0f;
    }
    struct Mode { int fmt; bool step; float lim; };
    for (const Mode md : { Mode{ kCtFmtW4nl64, false, 0.0f }, Mode{ kCtFmtW4nl64, true, 10.0f },
                           Mode{ kCtFmtW4nl64, false, 7.0f }, Mode{ kCtFmtI8, false, 0.0f },
                           Mode{ kCtFmtI8, true, 10.0f } }) {
        float v_ref[128];
        for (int i = 0; i < 128; ++i) {
            float gv = gt[i] / (1.0f + std::exp(-gt[i]));
            float uv = up[i];
            if (md.step && md.lim > 0.f) {
                gv = std::min(gv, md.lim);
                uv = std::clamp(uv, -md.lim, md.lim);
            } else if (md.lim > 0.f) {
                const float gc = std::min(gt[i], md.lim);
                gv = gc / (1.0f + std::exp(-gc));
                uv = std::clamp(uv, -md.lim, md.lim);
            }
            v_ref[i] = bfr(gv * uv);
        }
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float a = v_ref[j], b = v_ref[j + h];
                    v_ref[j] = a + b;
                    v_ref[j + h] = a - b;
                }
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v_ref[i]));
        const float sc_ref = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f;
        const float inv = 1.0f / sc_ref;
        int8_t q_ref[128];
        for (int i = 0; i < 128; ++i)
            q_ref[i] = (int8_t)std::nearbyint(std::clamp(v_ref[i] * inv, -127.f, 127.f));

        alignas(64) int8_t q_got[128] = {}, lo_got[64] = {}, hi_got[64] = {};
        alignas(64) int32_t bias_got[16] = {};
        float sc_got = 0.f;
        REQUIRE(ct_phase_b_block_test(md.fmt, md.step, md.lim, gt, up, q_got, lo_got, hi_got,
                                      bias_got, &sc_got));
        CHECK(std::fabs(sc_got - sc_ref) <= 1e-5f * std::max(1.0f, sc_ref));
        if (md.fmt == kCtFmtW4nl64) {
            for (int g = 0; g < 128; g += 8)
                for (int j = 0; j < 4; ++j) {
                    const int d0 = std::abs((int)lo_got[(g >> 1) + j] - (int)q_ref[g + j]);
                    const int d1 = std::abs((int)hi_got[(g >> 1) + j] - (int)q_ref[g + 4 + j]);
                    CHECK(d0 <= 1);
                    CHECK(d1 <= 1);
                }
        } else {
            for (int i = 0; i < 128; ++i)
                CHECK(std::abs((int)q_got[i] - (int)q_ref[i]) <= 1);
            if (isa == 2) {
                for (int lane = 0; lane < 16; ++lane) {
                    int32_t ref_b = 0;
                    for (int k = 0; k < 2; ++k)
                        for (int j = 0; j < 4; ++j)
                            ref_b += 128 * (int32_t)q_got[k * 64 + lane * 4 + j];
                    CHECK_EQ(bias_got[lane], ref_b);
                }
            }
        }
    }
}

TEST(static_first_work_split_covers_every_item_exactly_once) {
    for (int n_thr : { 1, 7, 22, 24 }) {
        for (int64_t N : { 0, 1, 3, 7, 21, 22, 42, 87, 100, 320, 540, 855 }) {
            std::vector<int> hits((size_t)N, 0);
            std::atomic<uint64_t> ctr{ 17 };
            const uint64_t base = ctr.load(std::memory_order_relaxed);
            std::vector<std::thread> th;
            std::vector<std::vector<int64_t>> seen((size_t)n_thr);
            for (int id = 0; id < n_thr; ++id) {
                th.emplace_back([&, id] {
                    const CtWorkSplit ws = ct_work_split(N, n_thr, id);
                    for (int64_t k = ws.static_lo; k < ws.static_hi; ++k)
                        seen[(size_t)id].push_back(k);
                    if (ws.steal_start < ws.total) {
                        for (;;) {
                            const int64_t d = (int64_t)(ctr.fetch_add(1, std::memory_order_relaxed) -
                                                        base);
                            const int64_t k = ws.steal_start + d;
                            if (k >= ws.total) break;
                            seen[(size_t)id].push_back(k);
                        }
                    }
                });
            }
            for (auto& t : th) t.join();
            for (int id = 0; id < n_thr; ++id)
                for (int64_t k : seen[(size_t)id]) {
                    REQUIRE(k >= 0 && k < N);
                    hits[(size_t)k]++;
                }
            for (int64_t k = 0; k < N; ++k) CHECK_EQ(hits[(size_t)k], 1);
            if (N < (int64_t)n_thr * 4) CHECK_EQ(ctr.load(), base);
        }
    }
    CHECK_EQ(ct_prefill_max(), 256);
    CHECK_EQ(kCtMaxRows, 4096);
    CHECK_EQ(kCtMaxSlots, 2048);
    CHECK_EQ(kCtMaxPostSlots, 32768);
    CHECK_EQ(kCtMaxJobs, 512);
    CHECK_EQ(kCtMaxPools, 16);
}

TEST(pool_w4nl64_multi_token_exercises_2w_and_phase_b_split) {
    if (!have_vnni()) SKIP("the host has no supported CPU-tail ISA");
    static constexpr int8_t kMag[8] = { 6, 17, 29, 42, 58, 74, 95, 116 };
    static constexpr float kUnit = 0x1p-13f * 0.18965f;
    auto w4_val = [&](uint8_t nib) -> int {
        const int m = kMag[nib & 7u];
        return (nib & 8u) ? -m : m;
    };
    const int64_t E = 256, fc = 256;
    std::vector<uint8_t> gu((size_t)(2 * fc * (E / 2))), dn((size_t)(E * (fc / 2)));
    std::vector<uint8_t> gus((size_t)(2 * fc * (E / 64))), dns((size_t)(E * (fc / 64)));
    for (auto& c : gu) c = (uint8_t)(rnd() & 0xFFu);
    for (auto& c : dn) c = (uint8_t)(rnd() & 0xFFu);
    for (auto& s : gus) s = (uint8_t)(0x24u + (rnd() % 24u));
    for (auto& s : dns) s = (uint8_t)(0x24u + (rnd() % 24u));

    Pool p(7);
    const int layer = 3;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = fc;
    p.x.layers[(size_t)layer].wmax = fc;
    p.x.layers[(size_t)layer].fmt = kCtFmtW4nl64;
    p.start();

    uint32_t seq = 0;
    for (int nr : { 3, 4, 5, 7, 8 }) {
        CtBox* b = p.box.get();
        b->n_jobs = 1;
        b->jobs[0] = { (uint64_t)(uintptr_t)gu.data(), (uint64_t)(uintptr_t)gus.data(),
                       (uint64_t)(uintptr_t)dn.data(), (uint64_t)(uintptr_t)dns.data(),
                       0, 0, nr, 0 };
        for (int r = 0; r < nr; ++r) b->slot[r] = r;
        b->rows = nr; b->top_k = 1; b->layer = layer;
        b->n_embd = (int32_t)E; b->a_group = 128; b->check = 0;
        b->fmt = kCtFmtW4nl64; b->swiglu_step = 0; b->swiglu_limit = 0.0f;
        for (int i = 0; i < nr * (int)E; ++i) b->aq[i] = code();
        for (int i = 0; i < nr * (int)(E / 128); ++i)
            b->as[i] = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
        std::fill(p.plane.begin(), p.plane.end(), (uint16_t)0xFFFF);
        __atomic_store_n(&b->seq, ++seq, __ATOMIC_RELEASE);
        REQUIRE(p.wait_done(seq, 5000));

        double d2 = 0.0, r2 = 0.0;
        for (int r = 0; r < nr; ++r) {
            const int8_t* a = b->aq + (size_t)r * E;
            const float* as = b->as + (size_t)r * (E / 128);
            std::vector<float> g((size_t)(2 * fc)), v((size_t)fc);
            for (int64_t n = 0; n < 2 * fc; ++n) {
                float acc = 0.f;
                for (int64_t g64 = 0; g64 < E / 64; ++g64) {
                    int32_t s = 0;
                    const uint8_t* wp = gu.data() + (size_t)(n * (E / 2) + g64 * 32);
                    for (int dw = 0; dw < 8; ++dw)
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t by = wp[dw * 4 + j];
                            s += (int32_t)a[g64 * 64 + dw * 8 + j] * w4_val(by & 0xFu);
                            s += (int32_t)a[g64 * 64 + dw * 8 + 4 + j] * w4_val(by >> 4);
                        }
                    const float ws = rad_fp8e4m3_to_f32(gus[(size_t)(n * (E / 64) + g64)]) * kUnit;
                    acc += (float)s * (as[g64 / 2] * ws);
                }
                g[(size_t)n] = bfr(acc);
            }
            for (int64_t i = 0; i < fc; ++i)
                v[(size_t)i] = bfr(g[(size_t)i] / (1.0f + std::exp(-g[(size_t)i])) *
                                   g[(size_t)(fc + i)]);
            std::vector<int8_t> q((size_t)fc);
            std::vector<float> qs((size_t)(fc / 128));
            for (int64_t bk = 0; bk < fc / 128; ++bk) {
                float* ptr = v.data() + bk * 128;
                for (int h = 1; h < 128; h <<= 1)
                    for (int i = 0; i < 128; i += 2 * h)
                        for (int j = i; j < i + h; ++j) {
                            const float l = ptr[j], rr = ptr[j + h];
                            ptr[j] = l + rr;
                            ptr[j + h] = l - rr;
                        }
                float amax = 0.f;
                for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(ptr[i]));
                const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
                for (int i = 0; i < 128; ++i)
                    q[(size_t)(bk * 128 + i)] =
                        (int8_t)std::nearbyint(std::clamp(ptr[i] * inv, -127.f, 127.f));
                qs[(size_t)bk] = sc;
            }
            for (int64_t n = 0; n < E; ++n) {
                float acc = 0.f;
                for (int64_t g64 = 0; g64 < fc / 64; ++g64) {
                    int32_t s = 0;
                    const uint8_t* wp = dn.data() + (size_t)(n * (fc / 2) + g64 * 32);
                    for (int dw = 0; dw < 8; ++dw)
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t by = wp[dw * 4 + j];
                            s += (int32_t)q[(size_t)(g64 * 64 + dw * 8 + j)] * w4_val(by & 0xFu);
                            s += (int32_t)q[(size_t)(g64 * 64 + dw * 8 + 4 + j)] * w4_val(by >> 4);
                        }
                    const float ws = rad_fp8e4m3_to_f32(dns[(size_t)(n * (fc / 64) + g64)]) * kUnit;
                    acc += (float)s * (qs[(size_t)(g64 / 2)] * ws);
                }
                const double w = bfr(acc);
                const double gg = rad_bf16_to_f32(p.plane[(size_t)r * E + n]);
                d2 += (gg - w) * (gg - w);
                r2 += w * w;
            }
        }
        const double rel = r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
        CHECK(rel < 1e-2);
    }
    p.stop();
}

TEST(pool_w4nl64_fc384_nembd4096_avx512bw_matches_scalar_all_modes) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) SKIP("host lacks AVX-512BW");
    static constexpr int8_t kMag[8] = { 6, 17, 29, 42, 58, 74, 95, 116 };
    static constexpr float kUnit = 0x1p-13f * 0.18965f;
    auto w4_val = [&](uint8_t nib) -> int {
        const int m = kMag[nib & 7u];
        return (nib & 8u) ? -m : m;
    };
    /* Exact Ling-3.2 TP=2 down width fc = 384 (nb = 3, Phase C row-ahead prefetch path),
     * n_embd = 4096, across nr = {1, 2, 3, 4, 8, 16} and swiglu modes. */
    const int64_t E = 4096, fc = 384;
    const int nb_e = (int)(E / 128), nb_f = (int)(fc / 128);
    std::vector<uint8_t> gu((size_t)(2 * fc * (E / 2))), dn((size_t)(E * (fc / 2)));
    std::vector<uint8_t> gus((size_t)(2 * fc * (E / 64))), dns((size_t)(E * (fc / 64)));
    for (auto& c : gu) c = (uint8_t)(rnd() & 0xFFu);
    for (auto& c : dn) c = (uint8_t)(rnd() & 0xFFu);
    for (auto& s : gus) s = (uint8_t)(0x24u + (rnd() % 24u));
    for (auto& s : dns) s = (uint8_t)(0x24u + (rnd() % 24u));

    /* Pre-allocate 16 distinct token activations so every nr uses fresh rows. */
    std::vector<int8_t> aq_all((size_t)(16 * E));
    std::vector<float> as_all((size_t)(16 * nb_e));
    for (auto& c : aq_all) c = (int8_t)((int)(rnd() % 256u) - 128);
    for (auto& s : as_all) s = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;

    /* Clamp -128 -> -127 to match prep_row_w4_avx512bw. */
    auto ref_dot = [&](const uint8_t* w, const uint8_t* ws, int nb, const int8_t* a,
                       const float* asc, int ash) -> float {
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            for (int h = 0; h < 2; ++h) {
                int32_t s = 0;
                const uint8_t* wp = w + (size_t)b * 64 + h * 32;
                const int8_t* ap = a + (size_t)b * 128 + h * 64;
                for (int dw = 0; dw < 8; ++dw)
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t by = wp[dw * 4 + j];
                        int a0 = ap[dw * 8 + j];
                        int a1 = ap[dw * 8 + 4 + j];
                        if (a0 == -128) a0 = -127;
                        if (a1 == -128) a1 = -127;
                        s += a0 * w4_val(by & 0xFu) + a1 * w4_val(by >> 4);
                    }
                const float wsc = rad_fp8e4m3_to_f32(ws[2 * b + h]) * kUnit;
                acc += (float)s * (asc[b >> ash] * wsc);
            }
        }
        return acc;
    };

    /* Precompute scalar Phase A + Phase B + Phase C references per mode. */
    struct Mode { int step; float lim; };
    const Mode modes[] = { { 0, 0.0f }, { 0, 7.0f }, { 1, 7.0f } };

    Pool p(7);
    const int layer = 4;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = fc;
    p.x.layers[(size_t)layer].wmax = fc;
    p.x.layers[(size_t)layer].fmt = kCtFmtW4nl64;
    p.start();

    uint32_t seq = 0;
    for (const Mode md : modes) {
        std::vector<std::vector<float>> ref_out(16, std::vector<float>((size_t)E));
        for (int r = 0; r < 16; ++r) {
            const int8_t* a = aq_all.data() + (size_t)r * E;
            const float* as = as_all.data() + (size_t)r * nb_e;
            std::vector<float> g((size_t)(2 * fc)), v((size_t)fc);
            for (int64_t n = 0; n < 2 * fc; ++n)
                g[(size_t)n] = bfr(ref_dot(gu.data() + (size_t)n * (E / 2),
                                           gus.data() + (size_t)n * (E / 64), nb_e, a, as, 0));
            for (int64_t i = 0; i < fc; ++i) {
                const float gt = g[(size_t)i], up = g[(size_t)(fc + i)];
                float gv = gt / (1.0f + std::exp(-gt));
                float uv = up;
                if (md.step && md.lim > 0.f) {
                    gv = std::min(gv, md.lim);
                    uv = std::clamp(uv, -md.lim, md.lim);
                } else if (md.lim > 0.f) {
                    const float gc = std::min(gt, md.lim);
                    gv = gc / (1.0f + std::exp(-gc));
                    uv = std::clamp(uv, -md.lim, md.lim);
                }
                v[(size_t)i] = bfr(gv * uv);
            }
            std::vector<int8_t> q((size_t)fc);
            std::vector<float> qs((size_t)nb_f);
            for (int bk = 0; bk < nb_f; ++bk) {
                float* ptr = v.data() + bk * 128;
                for (int h = 1; h < 128; h <<= 1)
                    for (int i = 0; i < 128; i += 2 * h)
                        for (int j = i; j < i + h; ++j) {
                            const float l = ptr[j], rr = ptr[j + h];
                            ptr[j] = l + rr;
                            ptr[j + h] = l - rr;
                        }
                float amax = 0.f;
                for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(ptr[i]));
                const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
                for (int i = 0; i < 128; ++i)
                    q[(size_t)(bk * 128 + i)] =
                        (int8_t)std::nearbyint(std::clamp(ptr[i] * inv, -127.f, 127.f));
                qs[(size_t)bk] = sc;
            }
            for (int64_t n = 0; n < E; ++n)
                ref_out[(size_t)r][(size_t)n] = bfr(ref_dot(dn.data() + (size_t)n * (fc / 2),
                                                             dns.data() + (size_t)n * (fc / 64),
                                                             nb_f, q.data(), qs.data(), 0));
        }

        for (int nr : { 1, 2, 3, 4, 8, 16 }) {
            CtBox* b = p.box.get();
            b->n_jobs = 1;
            b->jobs[0] = { (uint64_t)(uintptr_t)gu.data(), (uint64_t)(uintptr_t)gus.data(),
                           (uint64_t)(uintptr_t)dn.data(), (uint64_t)(uintptr_t)dns.data(),
                           0, 0, nr, 0 };
            for (int r = 0; r < nr; ++r) b->slot[r] = r;
            b->rows = nr; b->top_k = 1; b->layer = layer;
            b->n_embd = (int32_t)E; b->a_group = 128; b->check = 0;
            b->fmt = kCtFmtW4nl64; b->swiglu_step = md.step; b->swiglu_limit = md.lim;
            std::memcpy(b->aq, aq_all.data(), (size_t)(nr * E));
            std::memcpy(b->as, as_all.data(), (size_t)(nr * nb_e) * sizeof(float));
            std::fill(p.plane.begin(), p.plane.end(), (uint16_t)0xFFFF);
            __atomic_store_n(&b->seq, ++seq, __ATOMIC_RELEASE);
            REQUIRE(p.wait_done(seq, 5000));

            /* Stage-isolated < 1e-6 checks: Phase A gbuf (vs bfr(ref_dot)), Phase B q_sc/q_q (from
             * gbuf), and Phase C plane (from q_q/q_sc). End-to-end rel l2 < 1e-3 allows single
             * bf16-midpoint tie-break cascades on q_sc across 128-element FWHT blocks. */
            double pa_d2 = 0.0, pa_r2 = 0.0, pc_d2 = 0.0, pc_r2 = 0.0;
            for (int r = 0; r < nr; ++r) {
                const float* gg_row = p.x.gbuf.data() + (size_t)r * (2 * kCtMaxFf);
                const int8_t* a = aq_all.data() + (size_t)r * E;
                const float* as = as_all.data() + (size_t)r * nb_e;
                for (int64_t n = 0; n < 2 * fc; ++n) {
                    const double w = ref_dot(gu.data() + (size_t)n * (E / 2),
                                             gus.data() + (size_t)n * (E / 64), nb_e, a, as, 0);
                    const int col = (int)((n / fc) * fc + (n % fc));
                    const double gg = gg_row[col];
                    /* gbuf holds bfr(dot); compare bfr-rounded diff against scale. */
                    const double wb = bfr((float)w);
                    pa_d2 += (gg - wb) * (gg - wb);
                    pa_r2 += wb * wb;
                }
                const int8_t* qlo = p.x.q_q_lo.data() + (size_t)r * (kCtMaxFf / 2);
                const int8_t* qhi = p.x.q_q_hi.data() + (size_t)r * (kCtMaxFf / 2);
                const float* qs_g = p.x.q_sc.data() + (size_t)r * kCtQScStride;
                std::vector<int8_t> qlin((size_t)fc);
                for (int bk = 0; bk < nb_f; ++bk)
                    for (int g = 0; g < 128; g += 8)
                        for (int j = 0; j < 4; ++j) {
                            qlin[(size_t)(bk * 128 + g + j)] = qlo[bk * 64 + (g >> 1) + j];
                            qlin[(size_t)(bk * 128 + g + 4 + j)] = qhi[bk * 64 + (g >> 1) + j];
                        }
                for (int64_t n = 0; n < E; ++n) {
                    const double w = bfr(ref_dot(dn.data() + (size_t)n * (fc / 2),
                                                 dns.data() + (size_t)n * (fc / 64),
                                                 nb_f, qlin.data(), qs_g, 0));
                    const double gg = rad_bf16_to_f32(p.plane[(size_t)r * E + n]);
                    pc_d2 += (gg - w) * (gg - w);
                    pc_r2 += w * w;
                }
            }
            const double pa_rel = pa_r2 > 0.0 ? std::sqrt(pa_d2 / pa_r2) : 0.0;
            const double pc_rel = pc_r2 > 0.0 ? std::sqrt(pc_d2 / pc_r2) : 0.0;

            double d2 = 0.0, r2 = 0.0;
            int n_diff = 0;
            for (int r = 0; r < nr; ++r) {
                for (int64_t n = 0; n < E; ++n) {
                    const double w = ref_out[(size_t)r][(size_t)n];
                    const double gg = rad_bf16_to_f32(p.plane[(size_t)r * E + n]);
                    if (gg != w) ++n_diff;
                    d2 += (gg - w) * (gg - w);
                    r2 += w * w;
                }
            }
            const double rel = r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
            std::printf("  w4nl64 fc=384 E=4096 step=%d lim=%.1f nr=%2d: e2e=%.3e (%d bf16 diffs) pa=%.3e pc=%.3e\n",
                        md.step, md.lim, nr, rel, n_diff, pa_rel, pc_rel);
            CHECK(rel < 1e-3);
            CHECK(pa_rel < 5e-4);
            CHECK(pc_rel < 1e-4);
        }
    }
    p.stop();
}

TEST(pool_w4nl64_fc640_nb5_multirow_and_fuse_ab_match_scalar) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) SKIP("host lacks AVX-512BW");
    static constexpr int8_t kMag[8] = { 6, 17, 29, 42, 58, 74, 95, 116 };
    static constexpr float kUnit = 0x1p-13f * 0.18965f;
    auto w4_val = [&](uint8_t nib) -> int {
        const int m = kMag[nib & 7u];
        return (nib & 8u) ? -m : m;
    };
    /* Ling-3.2 TP=2 down width fc=640 (nb=5, w_stride=320 B, s_stride=10 B) exercises the
     * full-row outer prefetch fix (line b=4 + scale row), InnerPf=false, Ash1 hoisting, and
     * dot_1w_rows_w4nl64_avx512bw<5..8> for nr=5..8, plus FUSE_AB=0 vs FUSE_AB=1 parity. */
    const int64_t E = 4096, fc = 640;
    const int nb_e = (int)(E / 128), nb_f = (int)(fc / 128);
    std::vector<uint8_t> gu((size_t)(2 * fc * (E / 2))), dn((size_t)(E * (fc / 2)));
    std::vector<uint8_t> gus((size_t)(2 * fc * (E / 64))), dns((size_t)(E * (fc / 64)));
    for (auto& c : gu) c = (uint8_t)(rnd() & 0xFFu);
    for (auto& c : dn) c = (uint8_t)(rnd() & 0xFFu);
    for (auto& s : gus) s = (uint8_t)(0x24u + (rnd() % 24u));
    for (auto& s : dns) s = (uint8_t)(0x24u + (rnd() % 24u));

    std::vector<int8_t> aq_all((size_t)(8 * E));
    for (auto& c : aq_all) c = (int8_t)((int)(rnd() % 256u) - 128);

    auto ref_dot = [&](const uint8_t* w, const uint8_t* ws, int nb, const int8_t* a,
                       const float* asc, int ash) -> float {
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            for (int h = 0; h < 2; ++h) {
                int32_t s = 0;
                const uint8_t* wp = w + (size_t)b * 64 + h * 32;
                const int8_t* ap = a + (size_t)b * 128 + h * 64;
                for (int dw = 0; dw < 8; ++dw)
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t by = wp[dw * 4 + j];
                        int a0 = ap[dw * 8 + j];
                        int a1 = ap[dw * 8 + 4 + j];
                        if (a0 == -128) a0 = -127;
                        if (a1 == -128) a1 = -127;
                        s += a0 * w4_val(by & 0xFu) + a1 * w4_val(by >> 4);
                    }
                const float wsc = rad_fp8e4m3_to_f32(ws[2 * b + h]) * kUnit;
                acc += (float)s * (asc[b >> ash] * wsc);
            }
        }
        return acc;
    };

    Pool p(7);
    const int layer = 6;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = fc;
    p.x.layers[(size_t)layer].wmax = fc;
    p.x.layers[(size_t)layer].fmt = kCtFmtW4nl64;
    p.start();

    uint32_t seq = 0;
    for (int a_group : { 128, 256 }) {
        const int nas = (int)(E / a_group);
        const int ash = a_group == 256 ? 1 : 0;
        std::vector<float> as_all((size_t)(8 * nas));
        for (auto& s : as_all) s = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;

        std::vector<std::vector<float>> ref_out(8, std::vector<float>((size_t)E));
        for (int r = 0; r < 8; ++r) {
            const int8_t* a = aq_all.data() + (size_t)r * E;
            const float* as = as_all.data() + (size_t)r * nas;
            std::vector<float> g((size_t)(2 * fc)), v((size_t)fc);
            for (int64_t n = 0; n < 2 * fc; ++n)
                g[(size_t)n] = bfr(ref_dot(gu.data() + (size_t)n * (E / 2),
                                           gus.data() + (size_t)n * (E / 64), nb_e, a, as, ash));
            for (int64_t i = 0; i < fc; ++i) {
                const float gt = g[(size_t)i], up = g[(size_t)(fc + i)];
                const float gv = std::min(gt / (1.0f + std::exp(-gt)), 10.0f);
                const float uv = std::clamp(up, -10.0f, 10.0f);
                v[(size_t)i] = bfr(gv * uv);
            }
            std::vector<int8_t> q((size_t)fc);
            std::vector<float> qs((size_t)nb_f);
            for (int bk = 0; bk < nb_f; ++bk) {
                float* ptr = v.data() + bk * 128;
                for (int h = 1; h < 128; h <<= 1)
                    for (int i = 0; i < 128; i += 2 * h)
                        for (int j = i; j < i + h; ++j) {
                            const float l = ptr[j], rr = ptr[j + h];
                            ptr[j] = l + rr;
                            ptr[j + h] = l - rr;
                        }
                float amax = 0.f;
                for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(ptr[i]));
                const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
                for (int i = 0; i < 128; ++i)
                    q[(size_t)(bk * 128 + i)] =
                        (int8_t)std::nearbyint(std::clamp(ptr[i] * inv, -127.f, 127.f));
                qs[(size_t)bk] = sc;
            }
            for (int64_t n = 0; n < E; ++n)
                ref_out[(size_t)r][(size_t)n] = bfr(ref_dot(dn.data() + (size_t)n * (fc / 2),
                                                             dns.data() + (size_t)n * (fc / 64),
                                                             nb_f, q.data(), qs.data(), 0));
        }

        for (int nr = 1; nr <= 8; ++nr) {
            std::vector<uint16_t> plane_unfused((size_t)nr * E);
            for (int fuse : { 0, 1 }) {
                p.x.fuse_ab_mode = (fuse != 0) ? 1 : 0;
                CtBox* b = p.box.get();
                b->n_jobs = 1;
                b->jobs[0] = { (uint64_t)(uintptr_t)gu.data(), (uint64_t)(uintptr_t)gus.data(),
                               (uint64_t)(uintptr_t)dn.data(), (uint64_t)(uintptr_t)dns.data(),
                               0, 0, nr, 0 };
                for (int r = 0; r < nr; ++r) b->slot[r] = r;
                b->rows = nr; b->top_k = 1; b->layer = layer;
                b->n_embd = (int32_t)E; b->a_group = a_group; b->check = 0;
                b->fmt = kCtFmtW4nl64; b->swiglu_step = 1; b->swiglu_limit = 10.0f;
                std::memcpy(b->aq, aq_all.data(), (size_t)(nr * E));
                std::memcpy(b->as, as_all.data(), (size_t)(nr * nas) * sizeof(float));
                std::fill(p.plane.begin(), p.plane.begin() + (size_t)nr * E, (uint16_t)0xFFFF);
                __atomic_store_n(&b->seq, ++seq, __ATOMIC_RELEASE);
                REQUIRE(p.wait_done(seq, 5000));

                double d2 = 0.0, r2 = 0.0;
                for (int r = 0; r < nr; ++r) {
                    for (int64_t n = 0; n < E; ++n) {
                        const double w = ref_out[(size_t)r][(size_t)n];
                        const double gg = rad_bf16_to_f32(p.plane[(size_t)r * E + n]);
                        d2 += (gg - w) * (gg - w);
                        r2 += w * w;
                    }
                }
                const double rel = r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
                CHECK(rel < 1e-3);
                if (fuse == 0) {
                    std::memcpy(plane_unfused.data(), p.plane.data(), (size_t)nr * E * 2);
                } else {
                    CHECK(std::memcmp(plane_unfused.data(), p.plane.data(),
                                      (size_t)nr * E * 2) == 0);
                }
            }
        }
    }
    p.stop();
}

TEST(pool_wide_256_rows_2048_slots_matches_scalar_both_modes) {
    if (!have_vnni()) SKIP("the host has no supported CPU-tail ISA");
    const int64_t E = 128, fc = 128;
    const int n_ex = 16;
    std::vector<Expert> ex;
    for (int e = 0; e < n_ex; ++e) ex.push_back(make_expert(fc, E));

    Pool p(7);
    const int layer = 1;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = fc;
    p.x.layers[(size_t)layer].wmax = fc;
    p.start();

    const Pass ps = make_pass(256, 8, E, 128, n_ex);
    REQUIRE(ps.rows * ps.top_k == kCtMaxSlots);
    uint32_t seq = 0;
    for (int fuse : { 0, 1 }) {
        p.x.fuse_ab_mode = (fuse != 0) ? 1 : 0;
        double rel = 1.0;
        run_pass(p, ps, ex, layer, ++seq, &rel);
        std::printf("  wide 256x8 (2048 slots, %zu jobs) fuse_ab=%d: rel l2 %.3e\n",
                    ps.jobs.size(), fuse, rel);
        CHECK(rel < 1e-2);
    }
    p.stop();
}

TEST(dot_1w_w4nl64_unpacked_reuse_matches_scalar_for_nr_9_to_64) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) SKIP("host lacks AVX-512BW");
    static constexpr int8_t kMag[8] = { 6, 17, 29, 42, 58, 74, 95, 116 };
    static constexpr float kUnit = 0x1p-13f * 0.18965f;
    auto w4_val = [&](uint8_t nib) -> int {
        const int m = kMag[nib & 7u];
        return (nib & 8u) ? -m : m;
    };
    /* Cover nb=5 (Phase C fc=640), nb=32 (Phase A E=4096), and nb=40 (multi-chunk kTileNb=32). */
    for (int nb : { 5, 32, 40 }) {
        const int E = nb * 128;
        const int64_t w_stride = E / 2;
        const int64_t s_stride = E / 64;
        std::vector<uint8_t> w((size_t)w_stride);
        std::vector<uint8_t> ws((size_t)s_stride);
        for (auto& c : w) c = (uint8_t)(rnd() & 0xFFu);
        for (auto& s : ws) s = (uint8_t)(0x24u + (rnd() % 24u));

        const int max_nr = 64;
        std::vector<std::vector<int8_t>> aq_raw(max_nr, std::vector<int8_t>((size_t)E));
        std::vector<CtAlignedBuf<int8_t>> aq_lo(max_nr), aq_hi(max_nr);
        std::vector<std::vector<float>> asc(max_nr, std::vector<float>((size_t)nb));
        const int8_t* lo_p[max_nr];
        const int8_t* hi_p[max_nr];
        const float* sc_p[max_nr];
        for (int r = 0; r < max_nr; ++r) {
            aq_lo[r].assign((size_t)(E / 2), 0);
            aq_hi[r].assign((size_t)(E / 2), 0);
            for (int i = 0; i < E; ++i) aq_raw[r][(size_t)i] = (int8_t)((int)(rnd() % 256u) - 128);
            for (int g = 0; g < E; g += 8)
                for (int j = 0; j < 4; ++j) {
                    const int8_t a0 = aq_raw[r][(size_t)(g + j)];
                    const int8_t a1 = aq_raw[r][(size_t)(g + 4 + j)];
                    aq_lo[r][(size_t)((g >> 1) + j)] = a0 == (int8_t)-128 ? (int8_t)-127 : a0;
                    aq_hi[r][(size_t)((g >> 1) + j)] = a1 == (int8_t)-128 ? (int8_t)-127 : a1;
                }
            for (int b = 0; b < nb; ++b)
                asc[r][(size_t)b] = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
            lo_p[r] = aq_lo[r].data();
            hi_p[r] = aq_hi[r].data();
            sc_p[r] = asc[r].data();
        }
        for (int ash : { 0, 1 }) {
            for (int nr : { 8, 9, 15, 16, 32, 64 }) {
                float got[max_nr] = {};
                REQUIRE(ct_dot_1w_w4nl64_test(w.data(), ws.data(), nb, lo_p, hi_p, sc_p, ash, nr,
                                              got));
                double d2 = 0.0, r2 = 0.0;
                for (int r = 0; r < nr; ++r) {
                    float ref = 0.0f;
                    for (int g64 = 0; g64 < E / 64; ++g64) {
                        int32_t s = 0;
                        const uint8_t* wp = w.data() + g64 * 32;
                        for (int dw = 0; dw < 8; ++dw)
                            for (int j = 0; j < 4; ++j) {
                                const uint8_t by = wp[dw * 4 + j];
                                int c0 = aq_raw[r][(size_t)(g64 * 64 + dw * 8 + j)];
                                int c1 = aq_raw[r][(size_t)(g64 * 64 + dw * 8 + 4 + j)];
                                if (c0 == -128) c0 = -127;
                                if (c1 == -128) c1 = -127;
                                s += c0 * w4_val(by & 0xFu) + c1 * w4_val(by >> 4);
                            }
                        const float wsc = rad_fp8e4m3_to_f32(ws[(size_t)g64]) * kUnit;
                        ref += (float)s * (asc[r][(size_t)((g64 / 2) >> ash)] * wsc);
                    }
                    const double diff = (double)got[r] - (double)ref;
                    d2 += diff * diff;
                    r2 += (double)ref * (double)ref;
                }
                const double rel = r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
                CHECK(rel < 1e-6);
            }
        }
    }
}

TEST(pool_w4nl64_parallel_prep_and_phase_c_pack_match_scalar) {
    if (!have_vnni()) SKIP("the host has no supported CPU-tail ISA");
    static constexpr int8_t kMag[8] = { 6, 17, 29, 42, 58, 74, 95, 116 };
    static constexpr float kUnit = 0x1p-13f * 0.18965f;
    auto w4_val = [&](uint8_t nib) -> int {
        const int m = kMag[nib & 7u];
        return (nib & 8u) ? -m : m;
    };
    /* Exercise parallel prep_w4_sel (rows > 8 && n_thr > 1), unpacked weight reuse (nr >= 9),
     * and Phase C contiguous output packing into x.plane at rows = 16, 64, 256. */
    const int64_t E = 256, fc = 128;
    const int n_ex = 4;
    struct W4Ex { std::vector<uint8_t> gu, dn, gus, dns; };
    std::vector<W4Ex> ex((size_t)n_ex);
    for (int e = 0; e < n_ex; ++e) {
        ex[(size_t)e].gu.resize((size_t)(2 * fc * (E / 2)));
        ex[(size_t)e].dn.resize((size_t)(E * (fc / 2)));
        ex[(size_t)e].gus.resize((size_t)(2 * fc * (E / 64)));
        ex[(size_t)e].dns.resize((size_t)(E * (fc / 64)));
        for (auto& c : ex[(size_t)e].gu) c = (uint8_t)(rnd() & 0xFFu);
        for (auto& c : ex[(size_t)e].dn) c = (uint8_t)(rnd() & 0xFFu);
        for (auto& s : ex[(size_t)e].gus) s = (uint8_t)(0x24u + (rnd() % 24u));
        for (auto& s : ex[(size_t)e].dns) s = (uint8_t)(0x24u + (rnd() % 24u));
    }
    auto ref_dot = [&](const uint8_t* w, const uint8_t* ws, int nb, const int8_t* a,
                       const float* asc) -> float {
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b)
            for (int h = 0; h < 2; ++h) {
                int32_t s = 0;
                const uint8_t* wp = w + (size_t)b * 64 + h * 32;
                const int8_t* ap = a + (size_t)b * 128 + h * 64;
                for (int dw = 0; dw < 8; ++dw)
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t by = wp[dw * 4 + j];
                        int a0 = ap[dw * 8 + j];
                        int a1 = ap[dw * 8 + 4 + j];
                        if (a0 == -128) a0 = -127;
                        if (a1 == -128) a1 = -127;
                        s += a0 * w4_val(by & 0xFu) + a1 * w4_val(by >> 4);
                    }
                acc += (float)s * (asc[b] * (rad_fp8e4m3_to_f32(ws[2 * b + h]) * kUnit));
            }
        return acc;
    };

    Pool p(4);
    const int layer = 8;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = fc;
    p.x.layers[(size_t)layer].wmax = fc;
    p.x.layers[(size_t)layer].fmt = kCtFmtW4nl64;
    p.start();

    uint32_t seq = 0;
    for (int rows : { 16, 64, 256 }) {
        CtBox* b = p.box.get();
        b->n_jobs = n_ex;
        const int per = rows / n_ex;
        int row0 = 0;
        for (int e = 0; e < n_ex; ++e) {
            b->jobs[e] = { (uint64_t)(uintptr_t)ex[(size_t)e].gu.data(),
                           (uint64_t)(uintptr_t)ex[(size_t)e].gus.data(),
                           (uint64_t)(uintptr_t)ex[(size_t)e].dn.data(),
                           (uint64_t)(uintptr_t)ex[(size_t)e].dns.data(),
                           e & 1, row0, per, 0 };
            for (int i = 0; i < per; ++i) b->slot[row0 + i] = e * per + i;
            row0 += per;
        }
        b->rows = rows; b->top_k = 1; b->layer = layer;
        b->n_embd = (int32_t)E; b->a_group = 128; b->check = 0;
        b->fmt = kCtFmtW4nl64; b->swiglu_step = 0; b->swiglu_limit = 0.0f;
        for (int i = 0; i < rows * (int)E; ++i) b->aq[i] = (int8_t)((int)(rnd() % 256u) - 128);
        for (int i = 0; i < rows * (int)(E / 128); ++i)
            b->as[i] = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
        std::fill(p.plane.begin(), p.plane.begin() + (size_t)(rows + 1) * E, (uint16_t)0xFFFF);
        __atomic_store_n(&b->seq, ++seq, __ATOMIC_RELEASE);
        REQUIRE(p.wait_done(seq, 5000));

        double d2 = 0.0, r2 = 0.0;
        for (int e = 0; e < n_ex; ++e) {
            for (int i = 0; i < per; ++i) {
                const int r = e * per + i;
                const int8_t* a = b->aq + (size_t)r * E;
                const float* as = b->as + (size_t)r * (E / 128);
                std::vector<float> g((size_t)(2 * fc)), v((size_t)fc);
                for (int64_t n = 0; n < 2 * fc; ++n)
                    g[(size_t)n] = bfr(ref_dot(ex[(size_t)e].gu.data() + (size_t)n * (E / 2),
                                               ex[(size_t)e].gus.data() + (size_t)n * (E / 64),
                                               (int)(E / 128), a, as));
                for (int64_t j = 0; j < fc; ++j)
                    v[(size_t)j] = bfr(g[(size_t)j] / (1.0f + std::exp(-g[(size_t)j])) *
                                       g[(size_t)(fc + j)]);
                float* ptr = v.data();
                for (int h = 1; h < 128; h <<= 1)
                    for (int ii = 0; ii < 128; ii += 2 * h)
                        for (int jj = ii; jj < ii + h; ++jj) {
                            const float l = ptr[jj], rr = ptr[jj + h];
                            ptr[jj] = l + rr; ptr[jj + h] = l - rr;
                        }
                float amax = 0.f;
                for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(ptr[j]));
                const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
                int8_t q[128];
                for (int j = 0; j < 128; ++j)
                    q[j] = (int8_t)std::nearbyint(std::clamp(ptr[j] * inv, -127.f, 127.f));
                for (int64_t n = 0; n < E; ++n) {
                    const double w = bfr(ref_dot(ex[(size_t)e].dn.data() + (size_t)n * (fc / 2),
                                                 ex[(size_t)e].dns.data() + (size_t)n * (fc / 64),
                                                 1, q, &sc));
                    const double gg = rad_bf16_to_f32(p.plane[(size_t)r * E + n]);
                    d2 += (gg - w) * (gg - w);
                    r2 += w * w;
                }
            }
        }
        for (size_t i = (size_t)rows * E; i < (size_t)(rows + 1) * E; ++i)
            CHECK_EQ(p.plane[i], (uint16_t)0xFFFF);
        const double rel = r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
        std::printf("  w4nl64 par_prep+pack rows=%d: rel l2 %.3e\n", rows, rel);
        CHECK(rel < 1e-2);
    }
    p.stop();
}

TEST(numa_phys_cpu_from_list_handles_comma_separated_ranges) {
    /* Split physical ranges coalesced before separating HT siblings. */
    for (int id = 0; id < 20; ++id)
        CHECK_EQ(ct_numa_phys_cpu_from_list("0-11,12-23,48-71\n", 20, id), 4 + id);
    CHECK_EQ(ct_numa_phys_cpu_from_list("0-11,12-23,48-71", 25, 0), -1);
    /* Out-of-order ranges sorted & coalesced properly. */
    for (int id = 0; id < 8; ++id)
        CHECK_EQ(ct_numa_phys_cpu_from_list("48-71,0-23", 8, id), 16 + id);
    /* Single-CPU comma entries coalesced. */
    for (int id = 0; id < 4; ++id)
        CHECK_EQ(ct_numa_phys_cpu_from_list("0,1,2,3,48,49,50,51", 4, id), id);
    /* Malformed trailing token rejected cleanly. */
    CHECK_EQ(ct_numa_phys_cpu_from_list("0-23,bad", 4, 0), -1);
    CHECK_EQ(ct_numa_phys_cpu_from_list("0-23,", 4, 0), 20);
}

TEST(ct_aligned_buf_alloc_numa_and_deferred_first_touch_in_worker0) {
    CtState x;
    x.rank = 0;
    x.nthr = 2;
    std::unique_ptr<CtBox> box(new CtBox());
    alignas(64) uint32_t done[16] = {};
    x.box = box.get();
    x.done = done;
    x.hst = new CtStats{};
    x.a_q.alloc_numa(4096, 0);
    x.a_q_lo.alloc_numa(2048, 0);
    x.a_q_hi.alloc_numa(2048, 0);
    x.a_bias.alloc_numa(512, 0);
    x.a_sc.alloc_numa(32, 0);
    x.gbuf.alloc_numa(2048, 0);
    x.q_q.alloc_numa(1024, 0);
    x.q_q_lo.alloc_numa(512, 0);
    x.q_q_hi.alloc_numa(512, 0);
    x.q_bias.alloc_numa(128, 0);
    x.q_sc.alloc_numa(64, 0);
    x.defer_scratch_zero = true;
    x.scratch_ready.store(false, std::memory_order_relaxed);
    x.eng_idle.store(0);
    CHECK(((uintptr_t)x.a_q.data() & 63u) == 0u);
    CHECK(((uintptr_t)x.gbuf.data() & 63u) == 0u);
    CtState* xs = &x;
    for (int i = 0; i < x.nthr; ++i) x.thr.emplace_back([xs, i] { ct_worker(*xs, i); });
    const auto t0 = std::chrono::steady_clock::now();
    while (!x.scratch_ready.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(x.scratch_ready.load(std::memory_order_acquire));
    ct_stop_workers(x);
    delete x.hst;
}

TEST(ct_select_host_experts_gpu_share_and_prefill_overflow_guards) {
    /* gpu_share = 0 keeps all eligible host experts. */
    {
        int32_t cnt[6] = { 1, 5, 2, 7, 1, 3 };
        int32_t host[6] = { 1, 1, 1, 1, 1, 1 };
        int slots = 0;
        const int nj = ct_select_host_experts(cnt, 6, 512, 0, 5, 0, host, &slots);
        CHECK_EQ(nj, 6);
        CHECK_EQ(slots, 19);
    }
    /* gpu_share = 2 with min_host = 5 drops top-2 highest-row experts (idx 3 cnt=7, idx 1 cnt=5). */
    {
        int32_t cnt[6] = { 1, 5, 2, 7, 1, 3 };
        int32_t host[6] = { 1, 1, 1, 1, 1, 1 };
        int slots = 0;
        const int nj = ct_select_host_experts(cnt, 6, 512, 2, 5, 0, host, &slots);
        CHECK_EQ(nj, 4);
        CHECK_EQ(slots, 7);
        CHECK_EQ(host[1], 0);
        CHECK_EQ(host[3], 0);
        CHECK_EQ(host[0], 1);
        CHECK_EQ(host[2], 1);
        CHECK_EQ(host[4], 1);
        CHECK_EQ(host[5], 1);
    }
    /* gpu_share skipped when n_host < min_host. */
    {
        int32_t cnt[4] = { 1, 5, 2, 7 };
        int32_t host[4] = { 1, 1, 1, 1 };
        int slots = 0;
        const int nj = ct_select_host_experts(cnt, 4, 512, 2, 5, 0, host, &slots);
        CHECK_EQ(nj, 4);
        CHECK_EQ(slots, 15);
    }
    /* prefill_max_exp_rows = 8 drops experts > 8 before gpu_share runs. */
    {
        int32_t cnt[6] = { 2, 12, 6, 20, 4, 8 };
        int32_t host[6] = { 1, 1, 1, 1, 1, 1 };
        int slots = 0;
        /* Remaining after filter: {2, 6, 4, 8} (n_host=4 < min_host=5 -> gpu_share does not fire). */
        const int nj = ct_select_host_experts(cnt, 6, 512, 1, 5, 8, host, &slots);
        CHECK_EQ(nj, 4);
        CHECK_EQ(slots, 20);
        CHECK_EQ(host[1], 0);
        CHECK_EQ(host[3], 0);
        CHECK_EQ(host[5], 1);
    }
    /* kCtMaxSlots = 2048 overflow cleanly keeps tail experts on GPU without exceeding 2048. */
    {
        std::vector<int32_t> cnt(300, 8);
        std::vector<int32_t> host(300, 1);
        int slots = 0;
        const int nj = ct_select_host_experts(cnt.data(), 300, 512, 0, 5, 8, host.data(), &slots);
        CHECK_EQ(nj, 256);
        CHECK_EQ(slots, kCtMaxSlots);
        CHECK_EQ(host[255], 1);
        CHECK_EQ(host[256], 0);
    }
    /* Mixed slot counts: once slot_pre + cnt[e] > 2048, overflow stops cleanly. */
    {
        std::vector<int32_t> cnt(258, 8);
        cnt[255] = 10; /* 255*8 + 10 = 2050 > 2048 (would exceed if not filtered) */
        cnt[256] = 2;
        cnt[257] = 1;
        std::vector<int32_t> host(258, 1);
        int slots = 0;
        const int nj = ct_select_host_experts(cnt.data(), 258, 512, 0, 5, 0, host.data(), &slots);
        CHECK(slots <= kCtMaxSlots);
        CHECK_EQ(nj, 255);
        CHECK_EQ(slots, 255 * 8);
        CHECK_EQ(host[255], 0);
        CHECK_EQ(host[256], 0);
        CHECK_EQ(host[257], 0);
    }
}

TEST(pool_handles_rows_above_2048_up_to_4096) {
    if (!have_vnni()) SKIP("the host has no supported CPU-tail ISA");
    const int64_t E = 256;
    const int rows = 3500;
    const int top_k = 8;
    std::vector<Expert> ex;
    ex.push_back(make_expert(128, E));
    Pool p(2);
    const int layer = 4;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = p.x.layers[(size_t)layer].wmax = 128;
    p.start();

    /* Exercise ct_select_host_experts with prefill_max_exp_rows = 16 at T=3500*8=28000 slots. */
    {
        std::vector<int32_t> cnt(256, 2);
        cnt[10] = 32; /* exceeds 16 -> kept on GPU */
        std::vector<int32_t> host(256, 1);
        int slots = 0;
        const int nj = ct_select_host_experts(cnt.data(), 256, 512, 0, 5, 16, host.data(), &slots);
        CHECK_EQ(nj, 255);
        CHECK_EQ(host[10], 0);
        CHECK_EQ(slots, 510);
    }

    Pass ps;
    ps.rows = rows;
    ps.top_k = top_k;
    ps.a_group = 128;
    ps.aq.assign((size_t)rows * E, 0);
    ps.as.assign((size_t)rows * (E / 128), 0.0f);
    for (int r : { 0, 2048, 2500, 3499 }) {
        for (int64_t i = 0; i < E; ++i)
            ps.aq[(size_t)r * E + i] = (int8_t)((int)(rnd() % 121u) - 60);
        for (int g = 0; g < E / 128; ++g)
            ps.as[(size_t)r * (E / 128) + g] = 0.01f * (float)(1 + (r % 7));
    }
    /* Slot values reference tokens >= 2048 to prove ti_tok does not clamp at old 2048 cap. */
    ps.jobs.push_back({ 0, 0, { 0 * top_k + 1, 2048 * top_k + 3, 2500 * top_k + 5, 3499 * top_k + 7 } });
    double rel = 1.0;
    run_pass(p, ps, ex, layer, 1, &rel);
    CHECK(rel < 0.02);
}

RAD_TEST_MAIN()
