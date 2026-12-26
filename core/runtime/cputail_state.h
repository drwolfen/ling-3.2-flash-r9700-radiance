/* cputail_state.h -- the CPU tail's host state, held by the Ctx (Ctx::ct_). See cputail.h. */
#pragma once
#include "cputail.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace rad {

/* 64-byte-aligned scratch buffer for AVX-512 loads/stores without cacheline splits.
 * Supports lazy mmap + raw SYS_mbind NUMA placement (zero libnuma dependency) so bring-up
 * never first-touches Rank 1's scratch buffers on NUMA node 0. */
template <class T>
class CtAlignedBuf {
public:
    CtAlignedBuf() = default;
    ~CtAlignedBuf() { release(); }
    CtAlignedBuf(const CtAlignedBuf&) = delete;
    CtAlignedBuf& operator=(const CtAlignedBuf&) = delete;
    CtAlignedBuf(CtAlignedBuf&& o) noexcept
        : ptr_(o.ptr_), len_(o.len_), cap_(o.cap_), mmap_bytes_(o.mmap_bytes_) {
        o.ptr_ = nullptr; o.len_ = 0; o.cap_ = 0; o.mmap_bytes_ = 0;
    }
    CtAlignedBuf& operator=(CtAlignedBuf&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = o.ptr_;
            len_ = o.len_;
            cap_ = o.cap_;
            mmap_bytes_ = o.mmap_bytes_;
            o.ptr_ = nullptr; o.len_ = 0; o.cap_ = 0; o.mmap_bytes_ = 0;
        }
        return *this;
    }
    void assign(size_t n, T val = T{}) {
        if (n > cap_) {
            release();
            if (n > 0) {
                const size_t bytes = ((n * sizeof(T) + 63u) & ~size_t(63u));
                ptr_ = static_cast<T*>(std::aligned_alloc(64u, bytes));
                if (!ptr_) std::abort();
                cap_ = n;
            }
        }
        len_ = n;
        if (val == T{}) {
            zero();
        } else {
            for (size_t i = 0; i < len_; ++i) ptr_[i] = val;
        }
    }
    /* Allocate without touching/zeroing any pages; on Linux uses MAP_PRIVATE|MAP_ANONYMOUS
     * and optionally binds the virtual range to `numa_node` via SYS_mbind (MPOL_BIND, falling
     * back to MPOL_PREFERRED). Call zero() inside the pinned worker thread to first-touch. */
    void alloc_numa(size_t n, int numa_node = -1) {
        release();
        if (n == 0) return;
#ifdef __linux__
        const size_t raw_bytes = n * sizeof(T);
        const size_t page_bytes = (raw_bytes + 4095u) & ~size_t(4095u);
        void* p = ::mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) std::abort();
        ptr_ = static_cast<T*>(p);
        mmap_bytes_ = page_bytes;
        len_ = n;
        cap_ = n;
#ifdef SYS_mbind
        if (numa_node >= 0 && numa_node < 1024) {
            constexpr int kMaxNodes = 1024;
            constexpr int kBits = 8 * (int)sizeof(unsigned long);
            constexpr int kMpolPreferred = 1;
            constexpr int kMpolBind = 2;
            constexpr int kMpolStaticNodes = 1 << 15;
            unsigned long mask[kMaxNodes / kBits] = {};
            mask[numa_node / kBits] |= 1ul << (numa_node % kBits);
            if (::syscall(SYS_mbind, ptr_, (unsigned long)page_bytes,
                          kMpolBind | kMpolStaticNodes, mask,
                          (unsigned long)kMaxNodes + 1, 0u) != 0) {
                (void)::syscall(SYS_mbind, ptr_, (unsigned long)page_bytes,
                                kMpolPreferred | kMpolStaticNodes, mask,
                                (unsigned long)kMaxNodes + 1, 0u);
            }
        }
#else
        (void)numa_node;
#endif
#else
        (void)numa_node;
        const size_t bytes = ((n * sizeof(T) + 63u) & ~size_t(63u));
        ptr_ = static_cast<T*>(std::aligned_alloc(64u, bytes));
        if (!ptr_) std::abort();
        len_ = n;
        cap_ = n;
#endif
    }
    void zero() noexcept {
        if (len_ > 0 && ptr_) std::memset(ptr_, 0, len_ * sizeof(T));
    }
    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return len_; }
    T& operator[](size_t i) noexcept { return ptr_[i]; }
    const T& operator[](size_t i) const noexcept { return ptr_[i]; }

private:
    void release() noexcept {
        if (ptr_) {
#ifdef __linux__
            if (mmap_bytes_ > 0) ::munmap(ptr_, mmap_bytes_);
            else std::free(ptr_);
#else
            std::free(ptr_);
#endif
        }
        ptr_ = nullptr;
        len_ = 0;
        cap_ = 0;
        mmap_bytes_ = 0;
    }
    T*     ptr_ = nullptr;
    size_t len_ = 0;
    size_t cap_ = 0;
    size_t mmap_bytes_ = 0;
};

constexpr size_t kCtQScStride = 16; /* 16 floats = 64 B per row (>= kCtMaxFf / 128 = 8) */

/* A routed layer as the tail knows it: its class widths and whether its map is bound. */
struct CtLayer {
    std::vector<int32_t> slots;       /* the weight tables its four parts live in */
    int64_t wq[2] = { 0, 0 };
    int64_t wmax = 0;
    int     fmt = 0;
    bool    bound = false;
    bool    seen = false;
};

/* One LPT-scheduled fused Phase A+B task: 128 gate + 128 up rows of `job` for block `blk`,
 * immediately followed by swiglu * up -> FWHT128 -> int8 quantize + prep. */
struct CtFuseTask {
    int32_t job = 0;
    int32_t blk = 0;
    int32_t nr  = 0;
};

struct CtState {
    int      rank = 0;
    int      nthr = 0;
    int      cap = kCtMaxJobs;
    int      gpu_share = 0;            /* RADIANCE_CPU_TAIL_GPU_SHARE (0..4) */
    int      gpu_share_min_host = 5;   /* RADIANCE_CPU_TAIL_GPU_SHARE_MIN_HOST (>= 1) */
    int      prefill_max_exp_rows = 0; /* RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS (>= 0) */
    int      check = 0;
    int      fuse_ab_mode = -1;        /* RADIANCE_CPU_TAIL_FUSE_AB (-1 auto, 0 off, 1 on) */
    bool     fuse_ab_now = false;      /* per-layer resolved fused Phase A+B flag */
    bool     par_prep = false;         /* parallelize activation prep across workers when rows > 8 */
    bool     defer_scratch_zero = false; /* first-touch CtAlignedBufs in pinned worker 0 */
    std::atomic<bool> scratch_ready{ false };
    CtPools  pools{};
    /* Pinned host memory (same address on the card). */
    CtBox*    box = nullptr;
    uint32_t* done = nullptr;          /* its own 64-byte line */
    uint16_t* plane = nullptr;         /* [kCtMaxSlots][kCtMaxEmbd] bf16, by edn row */
    void**    maps = nullptr;          /* [kCtMaxLayers][kCtMaxNe][4]: table entry addresses */
    CtStats*  hst = nullptr;
    /* Device. */
    CtCtl*    ctl = nullptr;
    float*    fb = nullptr;            /* the merge fallback's gate_up rows */
    std::vector<CtLayer> layers;

    /* The workers. Thread 0 waits for the mailbox and lays out the work; all of them run it. */
    std::vector<std::thread> thr;
    bool     started = false;          /* workers spawned (at the first bound layer) */
    std::atomic<bool>        stop{ false };
    /* Set only by thread 0 right before bumping `go` on exit so helpers never deadlock at a
     * barrier during an in-flight layer and never sleep for the 1 s futex timeout on shutdown. */
    std::atomic<bool>        go_stop{ false };
    alignas(64) std::atomic<uint32_t> go{ 0 };
    /* Idle blocking: thread 0 polls the mailbox only while steps are being issued (Ctx::ct_kick);
     * past `idle_ns` without a step it sleeps on the `kick` futex, and the helpers past `idle_ns`
     * without work sleep on `go`'s. */
    alignas(64) std::atomic<uint32_t> kick{ 0 };
    std::atomic<int>      t0_sleeping{ 0 };
    /* Set by the step loop's idle branch (Ctx::ct_idle: nothing issued, everything collected, so no
     * mailbox can come), cleared by every step issued (Ctx::ct_kick). Thread 0 sleeps only after
     * the engine has been idle for idle_ns: a time since the last host event is no proof, because
     * the card can run queued work (a long prefill chunk) far past it. */
    std::atomic<int>      eng_idle{ 1 };
    std::atomic<uint64_t> idle_since_ns{ 0 };
    std::atomic<int>      sleepers{ 0 };
    std::atomic<uint64_t> last_go_ns{ 0 };
    uint64_t idle_ns = 50000000ull;
    /* RADIANCE_CPU_TAIL_TEST_STALL: one stall of rank 0's workers on this layer (default 2500 ms). */
    int      stall_layer = -1;
    uint64_t stall_after = 20000;
    int      stall_ms = 2500;
    bool     stalled = false;
    bool     dead_told = false;
    /* Shared per-engine dead flag across TP ranks of the same engine (keyed by Registry*), so one
     * engine's timeout switch-off disables its sibling ranks without poisoning unrelated engines. */
    const void* group_key = nullptr;
    std::shared_ptr<std::atomic<int>> group_dead;
    /* The merge's watchdog (wall-clock ticks) and device wall-clock rate in kHz (ticks per ms);
     * the events before the tail switches off and the events the host has reported. */
    unsigned long long wall_khz = 100000ull;
    unsigned long long limit = 200000000ull;
    int      max_timeouts = 3;
    unsigned long long told_timeouts = 0;
    /* Thread 0's futex sleeps, and those it left with a mailbox already waiting (a late wake). */
    uint64_t t0_sleeps = 0, t0_late = 0;
    alignas(64) std::atomic<uint64_t> bar{ 0 };
    alignas(64) std::atomic<uint64_t> gen{ 0 };
    alignas(64) std::atomic<uint64_t> items[3] = {};
    uint64_t base[3] = { 0, 0, 0 };
    int      n_items[3] = { 0, 0, 0 };
    std::vector<CtFuseTask> fuse_tasks;

    /* The layer being worked (written by thread 0 before `go`). */
    int      n_jobs = 0, rows = 0, top_k = 0, layer = 0, n_embd = 0, a_group = 128;
    int      fmt = 0, swiglu_step = 0;
    float    swiglu_limit = 0.0f;
    int64_t  wq[2] = { 0, 0 }, wmax = 0;
    CtJob    jobs[kCtMaxJobs];
    int32_t  job_ti[kCtMaxJobs + 1];      /* first tail index of each job */
    int32_t  item0[3][kCtMaxJobs + 1];    /* first item of each job, per phase */
    int32_t  ti_tok[kCtMaxSlots], ti_row[kCtMaxSlots], ti_job[kCtMaxSlots];
    int      n_tail = 0;

    /* Scratch: the pass's activation rows prepared for VNNI/AVX-512BW (signed codes + per-lane
     * 128*sum(a) bias, or w4nl64 lo/hi nibble-paired activation halves), gate_up output, and down
     * input. Every buffer and row start is 64-byte aligned for split-free AVX-512 loads/stores. */
    CtAlignedBuf<int8_t>  a_q;         /* [kCtMaxRows][kCtMaxEmbd] */
    CtAlignedBuf<int8_t>  a_q_lo;      /* [kCtMaxRows][kCtMaxEmbd / 2] (w4nl64 even 4-elem groups) */
    CtAlignedBuf<int8_t>  a_q_hi;      /* [kCtMaxRows][kCtMaxEmbd / 2] (w4nl64 odd 4-elem groups) */
    CtAlignedBuf<int32_t> a_bias;      /* [kCtMaxRows][kCtMaxEmbd / 8] (16 lanes per 128-block) */
    CtAlignedBuf<float>   a_sc;        /* [kCtMaxRows][kCtMaxEmbd / 128] */
    CtAlignedBuf<float>   gbuf;        /* [kCtMaxSlots][2 * kCtMaxFf] */
    CtAlignedBuf<int8_t>  q_q;         /* [kCtMaxSlots][kCtMaxFf] */
    CtAlignedBuf<int8_t>  q_q_lo;      /* [kCtMaxSlots][kCtMaxFf / 2] */
    CtAlignedBuf<int8_t>  q_q_hi;      /* [kCtMaxSlots][kCtMaxFf / 2] */
    CtAlignedBuf<int32_t> q_bias;      /* [kCtMaxSlots][kCtMaxFf / 8] */
    CtAlignedBuf<float>   q_sc;        /* [kCtMaxSlots][kCtQScStride] (64B-aligned rows) */

    /* Counters, thread 0's. */
    uint64_t n_layers = 0, n_jobs_tot = 0, n_rows_tot = 0, bytes_tot = 0;
    double   busy_us = 0;
    uint64_t last_log_ns = 0;
};

/* One worker of the pool (cputail.cpp): `id` 0 waits for the mailbox and lays out the layer, all
 * of them compute it; returns once `stop` is set. Ctx::ct_post starts them; tests drive the pool
 * on a state of their own. Needs ct_isa() > 0 for non-empty layers (rows > 0 or n_jobs > 0). */
void ct_worker(CtState& x, int id);

/* Stops and joins all workers in `x`, waking sleeping threads without waiting for idle timeouts. */
void ct_stop_workers(CtState& x);

/* CPU core to pin worker `id` of `rank` (`nthr` workers per rank) to, or -1 to leave unpinned.
 * `base >= 0` reflects RADIANCE_CPU_TAIL_CPU0; `ncpus > 0` is the host's online CPU count. */
int ct_worker_cpu(int rank, int nthr, int id, int base, int ncpus);

/* The kernels the workers run: 2 AVX-512 F/BW/VNNI, 3 AVX-512 F/BW (no VNNI, e.g. Skylake-SP),
 * 1 AVX2 + FMA + AVX-VNNI (256-bit), 0 none (the tail stays off). RADIANCE_CPU_TAIL_ISA=avx2,
 * avx512, or avx512bw asks for one (0 if the host lacks it). */
int ct_isa();

/* "0-3,8,10-11" -> {0,1,2,3,8,10,11}; stops at the first malformed entry. */
std::vector<int> ct_parse_cpulist(const std::string& s);

/* Worker `id` of `rank` on `cpus` (a hybrid host's core list), or -1 past its end. */
int ct_worker_cpu_list(const std::vector<int>& cpus, int rank, int nthr, int id);

/* Extracts the first contiguous range of a NUMA node cpulist (physical cores, e.g. "0-23,48-71"
 * -> 0..23) and maps worker `id` (`0..nthr-1`) to its top `nthr` cores (`len - nthr + id`), or -1
 * if the range has fewer than `nthr` cores or args are invalid. */
int ct_numa_phys_cpu_from_list(const std::string& s, int nthr, int id);

/* Converts watchdog milliseconds (clamped to [1, 5000]) and device wall-clock kHz (fallback 100000
 * when <= 0) into device wall-clock ticks, returning the effective kHz via `*eff_khz` if non-null. */
unsigned long long ct_watchdog_ticks(int watchdog_ms, int wall_khz,
                                     unsigned long long* eff_khz = nullptr);

/* Per-engine shared dead flag lifecycle and poll reconciliation (isolated per `key`, or private
 * when `key == nullptr`). `ct_poll_dead` returns true once when a sibling rank switched off first. */
std::shared_ptr<std::atomic<int>> ct_group_dead_acquire(const void* key);
void ct_group_dead_release(const void* key, std::shared_ptr<std::atomic<int>>& sp);
bool ct_poll_dead(CtState& x);

/* Static-first (~85%) work split with dynamic atomic steal for the tail (~15%).
 * When `N < 4 * n_thr`, assigns 100% statically with zero atomic bus traffic. */
struct CtWorkSplit {
    int64_t static_lo = 0;
    int64_t static_hi = 0;
    int64_t steal_start = 0;
    int64_t total = 0;
};

inline CtWorkSplit ct_work_split(int64_t N, int n_thr, int id) {
    CtWorkSplit w{};
    w.total = N;
    if (N <= 0 || n_thr <= 0 || id < 0 || id >= n_thr) return w;
    const int64_t steal_n = (N >= (int64_t)n_thr * 4) ? ((N * 15) / 100) : 0;
    const int64_t stat_n = N - steal_n;
    const int64_t base_per = stat_n / n_thr;
    const int64_t rem = stat_n % n_thr;
    const int64_t lo = (int64_t)id * base_per + std::min<int64_t>(id, rem);
    const int64_t hi = lo + base_per + (id < rem ? 1 : 0);
    w.static_lo = lo;
    w.static_hi = hi;
    w.steal_start = stat_n;
    return w;
}

/* Host test hooks for AVX-512BW 2-weight-row kernel, 1-weight-row many-rows kernel, fast expf,
 * and fused Phase B block. */
bool ct_dot_2w_w4nl64_test(const uint8_t* w0, int64_t w_stride, const uint8_t* ws0,
                           int64_t s_stride, int nb, const int8_t* const* aq_lo,
                           const int8_t* const* aq_hi, const float* const* asc, int ash, int nr,
                           float* out, int out_stride);
bool ct_dot_1w_w4nl64_test(const uint8_t* w, const uint8_t* ws, int nb,
                           const int8_t* const* aq_lo, const int8_t* const* aq_hi,
                           const float* const* asc, int ash, int nr, float* out);
bool ct_expf_avx512f_test(const float* in, float* out, int n);
bool ct_phase_b_block_test(int fmt, bool swiglu_step, float swiglu_lim, const float* gt_in,
                           const float* up_in, int8_t* q_out, int8_t* q_lo_out, int8_t* q_hi_out,
                           int32_t* q_bias_out, float* sc_out);

}  /* namespace rad */
