/* cputail.hip -- the CPU tail's two kernels (see cputail.h): ct_post after the scatter, ct_merge
 * after the routed down GEMM. Both take only arguments that are the same at every play, so a
 * recorded pass records them like any other dispatch. */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "cputail.h"

namespace {

constexpr int kPostThreads = 512;

/* Exclusive prefix of `v` over the block, every thread calling; `*tot` gets the sum. */
__device__ int ct_scan(int v, int* s_w, int* tot) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    int x = v;
    for (int d = 1; d < warpSize; d <<= 1) {
        const int y = __shfl_up(x, d, warpSize);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == warpSize - 1) s_w[wave] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) { const int t = s_w[w]; s_w[w] = acc; acc += t; }
        s_w[32] = acc;
    }
    __syncthreads();
    const int r = x - v + s_w[wave];
    *tot = s_w[32];
    __syncthreads();
    return r;
}

__device__ bool ct_in_pool(uint64_t p, const rad::CtPools& pl) {
    for (int i = 0; i < pl.n; ++i)
        if (p >= pl.lo[i] && p < pl.hi[i]) return true;
    return false;
}

__global__ __launch_bounds__(kPostThreads) void ct_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int T, int ne, void* const* map,
    rad::CtPools pools, const int8_t* __restrict__ aq, const float* __restrict__ as, int rows,
    int n_embd, int n_as, int top_k, int cap, int gpu_share, int gpu_share_min_host,
    int prefill_max_exp_rows, int check, rad::CtBox* box, const uint32_t* done,
    rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax, int fmt, int swiglu_step,
    float swiglu_limit) {
    __shared__ int s_sorted[rad::kCtMaxSlots];
    __shared__ uint32_t s_is_host[rad::kCtMaxPostSlots / 32];
    __shared__ int s_w[33];
    __shared__ int s_best_cnt[32];
    __shared__ int s_best_id[32];
    __shared__ int s_ok, s_skip, s_wbase;
    const int tid = threadIdx.x;
    /* Skip offloading if the tail is dead or a prior timed-out mailbox is still in flight on the
     * CPU workers; never overwrite `box` until `*done == ctl->ctr` is observed with acquire. */
    if (tid == 0) {
        ctl->layer = layer;
        const int skip = !rad::ct_ctl_try_claim_box(ctl, done);
        s_skip = skip;
        if (skip) ctl->n_list = 0;
    }
    __syncthreads();
    if (s_skip) return;
    if (tid == 0) s_ok = map != nullptr && eoff[ne] == T;
    const int n_words = (T + 31) >> 5;
    for (int i = tid; i < n_words; i += blockDim.x) s_is_host[i] = 0u;
    int c0 = 0, cnt = 0, host = 0;
    uint64_t p[4] = { 0, 0, 0, 0 };
    if (tid < ne) {
        c0 = eoff[tid];
        cnt = eoff[tid + 1] - c0;
        if (cnt > 0 && map) {
            host = 1;
            for (int k = 0; k < 4; ++k) {
                void* const* ent = (void* const*)__hip_atomic_load(
                    (uint64_t*)&map[(size_t)tid * 4 + k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                if (!ent) { host = 0; break; }
                p[k] = (uint64_t)(uintptr_t)*ent;
                if (!ct_in_pool(p[k], pools)) { host = 0; break; }
            }
        }
    }
    __syncthreads();
    if (!s_ok) host = 0;
    /* Opt-in medium-prefill heterogeneous row-split: keep cold experts with more than
     * `prefill_max_exp_rows` rows on GPU zero-copy in parallel with CPU-TAIL. */
    if (prefill_max_exp_rows > 0 && cnt > prefill_max_exp_rows) host = 0;
    int n_host = 0;
    int hpos = ct_scan(host, s_w, &n_host);
    /* Hybrid CPU+GPU host-expert split: when RADIANCE_CPU_TAIL_GPU_SHARE > 0 and enough host
     * experts exist, steer the top-G highest-row-count host experts back to GPU zero-copy over
     * PCIe so GPU HBM/PCIe run concurrently with CPU-TAIL on the remaining low-row experts. */
    if (gpu_share > 0 && n_host >= gpu_share_min_host && n_host > 1) {
        const int g_drop = gpu_share < (n_host - 1) ? gpu_share : (n_host - 1);
        const int lane = tid % warpSize, wave = tid / warpSize;
        const int nw = (blockDim.x + warpSize - 1) / warpSize;
        for (int g = 0; g < g_drop; ++g) {
            int my_c = (tid < ne && host) ? cnt : -1;
            int my_i = (tid < ne && host) ? tid : kPostThreads;
            for (int d = warpSize >> 1; d > 0; d >>= 1) {
                const int oc = __shfl_xor(my_c, d, warpSize);
                const int oi = __shfl_xor(my_i, d, warpSize);
                if (oc > my_c || (oc == my_c && oi < my_i)) { my_c = oc; my_i = oi; }
            }
            if (lane == 0) { s_best_cnt[wave] = my_c; s_best_id[wave] = my_i; }
            __syncthreads();
            if (tid == 0) {
                int bc = -1, bi = kPostThreads;
                for (int w = 0; w < nw; ++w) {
                    if (s_best_cnt[w] > bc || (s_best_cnt[w] == bc && s_best_id[w] < bi)) {
                        bc = s_best_cnt[w];
                        bi = s_best_id[w];
                    }
                }
                s_best_id[0] = bi;
            }
            __syncthreads();
            if (tid == s_best_id[0]) host = 0;
            __syncthreads();
        }
        hpos = ct_scan(host, s_w, &n_host);
    }
    if (hpos >= cap || hpos >= rad::kCtMaxJobs) host = 0;
    /* Bound offloaded tail slots to kCtMaxSlots; overflow experts remain on GPU zero-copy. */
    int n_hslots = 0;
    const int slot_pre = ct_scan(host ? cnt : 0, s_w, &n_hslots);
    const int eff = host && (slot_pre + cnt <= rad::kCtMaxSlots);
    int nj = 0, nl = 0, vt = 0, lpos = 0;
    const int j = ct_scan(eff, s_w, &nj);
    const int vpre = ct_scan(eff ? 0 : cnt, s_w, &vt);
    lpos = ct_scan(eff ? cnt : 0, s_w, &nl);
    if (nj > 0 && eff) {
        /* Decouple compact tail index (`lpos` in [0, nl) for box->slot, plane, gbuf, q_q*) from
         * the `edn` row (`dst_row0` in [0, T), stored in ctl->list for ct_merge_k/fallback). */
        const int dst_row0 = check ? c0 : (vt + lpos);
        box->jobs[j] = { p[0], p[1], p[2], p[3], tid & 1, lpos, cnt, 0 };
        for (int i = 0; i < cnt; ++i) {
            const int sl = sorted[c0 + i];
            box->slot[lpos + i] = sl;
            ctl->list[lpos + i] = dst_row0 + i;
            if (!check) atomicOr(&s_is_host[(c0 + i) >> 5], 1u << ((c0 + i) & 31));
        }
    }
    __syncthreads();
    if (nj > 0 && !check) {
        /* Compact VRAM/GPU-retained slots leftwards in-place using chunked LDS passes of
         * kCtMaxSlots so T up to kCtMaxPostSlots (16384) compacts safely without >8 KiB LDS. */
        if (tid == 0) s_wbase = 0;
        __syncthreads();
        for (int base = 0; base < T; base += rad::kCtMaxSlots) {
            const int clen = (T - base < rad::kCtMaxSlots) ? (T - base) : rad::kCtMaxSlots;
            for (int i = tid; i < clen; i += blockDim.x)
                s_sorted[i] = sorted[base + i];
            __syncthreads();
            int wbase = s_wbase;
            for (int off = 0; off < clen; off += blockDim.x) {
                const int idx = off + tid;
                const int in_b = idx < clen;
                const int gidx = base + idx;
                const int keep = in_b && !((s_is_host[gidx >> 5] >> (gidx & 31)) & 1u);
                int n_keep = 0;
                const int kpos = ct_scan(keep, s_w, &n_keep);
                if (keep) sorted[wbase + kpos] = s_sorted[idx];
                wbase += n_keep;
            }
            __syncthreads();
            if (tid == 0) s_wbase = wbase;
            __syncthreads();
        }
        if (tid < ne) eoff[tid] = vpre;
        if (tid == 0) eoff[ne] = vt;
        if (eff)
            for (int i = 0; i < cnt; ++i) sorted[vt + lpos + i] = box->slot[lpos + i];
    }
    if (tid == 0) ctl->n_list = nj > 0 ? nl : 0;
    if (nj > 0) {
        /* The pass's activation rows: n_embd int8 codes and n_as f32 scales each. */
        const int nq = rows * n_embd / 16;
        for (int i = tid; i < nq; i += blockDim.x)
            ((uint4*)box->aq)[i] = ((const uint4*)aq)[i];
        for (int i = tid; i < rows * n_as; i += blockDim.x) box->as[i] = as[i];
        if (tid == 0) {
            box->n_jobs = nj; box->rows = rows; box->top_k = top_k; box->layer = layer;
            box->n_embd = n_embd; box->a_group = n_embd / n_as; box->check = check;
            box->fmt = fmt; box->wq0 = wq0; box->wq1 = wq1; box->wmax = wmax;
            box->swiglu_step = swiglu_step; box->swiglu_limit = swiglu_limit;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && nj > 0) {
        const uint32_t s = rad::ct_ctl_next_seq(ctl->ctr);
        ctl->ctr = s;
        __hip_atomic_store(&ctl->in_flight, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&box->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

constexpr int kMergeThreads = 256;
constexpr int kMergeBlocks = 16;

__device__ __forceinline__ float ct_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t ct_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ int ct_dot16(uint4 a, uint4 w) {
    const uint32_t av[4] = { a.x, a.y, a.z, a.w }, wv[4] = { w.x, w.y, w.z, w.w };
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k)
            s += (int)(int8_t)(av[i] >> (8 * k)) * (int)(int8_t)(wv[i] >> (8 * k));
    return s;
}

__device__ __forceinline__ float ct_e4m3_to_f32(uint8_t u) {
    const uint32_t s = (u >> 7) & 1u, e = (u >> 3) & 15u, m = u & 7u;
    if (e == 15u && m == 7u) return 0.0f;
    const float mag = e == 0u ? (float)m * (1.0f / 512.0f)
                              : ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    return s ? -mag : mag;
}
__device__ __forceinline__ int ct_w4nl_i8(uint32_t nib) {
    static constexpr int8_t kMag[8] = { 6, 17, 29, 42, 58, 74, 95, 116 };
    const int v = (int)kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}
/* Dot 8 elements (one moew4_permute dword: byte b low=elem b, high=elem b+4) against a[0..7]. */
__device__ __forceinline__ int ct_dot8_w4nl(const int8_t* a, uint32_t dw) {
    int s = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t by = (dw >> (8 * b)) & 0xFFu;
        s += (int)a[b]     * ct_w4nl_i8(by & 15u);
        s += (int)a[b + 4] * ct_w4nl_i8(by >> 4);
    }
    return s;
}

constexpr int kFbMaxRows = 16;

/* The on-card fallback for one job: the CPU's arithmetic (gate_up, bf16, silu x up [+ clip],
 * bf16, FWHT128, int8 per 128, down, bf16) by one block, reading the weights over the link. Only
 * after a timeout. Reads `box->aq` directly from L2, runs Phase B FWHT in-place inside `fb`
 * (freeing 40 KiB of static LDS), and tiles rows by kFbMaxRows (so LDS stays 12.4 KiB even when
 * kCtMaxRows is raised) and inner dot loops by 4 (zero VGPR spills, zero scratch). */
__device__ void ct_fallback_job(const rad::CtBox* box, const rad::CtJob& jb, float* fb,
                                uint16_t* edn, int n_embd, unsigned char* lds,
                                const int32_t* list) {
    constexpr int kFbNbE = rad::kCtFbEmbd / 128;
    constexpr int kFbNbF = rad::kCtFbFf / 128;
    constexpr int kRowTile = 4;
    constexpr float kW4nlUnit = 0x1p-13f * 0.18965f;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int fc = jb.cls & 1 ? box->wq1 : box->wq0, wmax = box->wmax;
    const int total_nr = jb.n, top_k = box->top_k, ag = box->a_group, n_as = n_embd / ag;
    const int ash = ag == 256 ? 1 : 0, nb = n_embd / 128, nbk = fc / 128;
    const int fmt = box->fmt;
    int8_t* s_q   = (int8_t*)lds;                                      /* [16][kCtFbFf] = 10240 B */
    float*  s_as  = (float*)(s_q + kFbMaxRows * rad::kCtFbFf);         /* [16][kFbNbE]  =  2048 B */
    float*  s_qs  = s_as + kFbMaxRows * kFbNbE;                        /* [16][kFbNbF]  =   320 B */
    int*    s_tok = (int*)(s_qs + kFbMaxRows * kFbNbF);                /* [16]          =    64 B */
    for (int r_base = 0; r_base < total_nr; r_base += kFbMaxRows) {
        const int nr = (total_nr - r_base < kFbMaxRows) ? (total_nr - r_base) : kFbMaxRows;
        const int row0 = jb.row0 + r_base;
        if (tid < nr) s_tok[tid] = box->slot[row0 + tid] / top_k;
        __syncthreads();
        for (int r = 0; r < nr; ++r) {
            const int tk = s_tok[r];
            for (int i = tid; i < n_as; i += nt) s_as[r * kFbNbE + i] = box->as[tk * n_as + i];
        }
        __syncthreads();
        if (fmt == rad::kCtFmtW4nl64) {
            const uint8_t* W = (const uint8_t*)(uintptr_t)jb.gu;
            const uint8_t* WS = (const uint8_t*)(uintptr_t)jb.gus;
            const int n_s64 = n_embd / 64;
            for (int r0 = 0; r0 < nr; r0 += kRowTile) {
                const int rcnt = (nr - r0 < kRowTile) ? (nr - r0) : kRowTile;
                int tk_t[kRowTile];
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) tk_t[r] = r < rcnt ? s_tok[r0 + r] : 0;
                for (int o = tid; o < 2 * fc; o += nt) {
                    float acc[kRowTile] = { 0.f, 0.f, 0.f, 0.f };
                    for (int b = 0; b < nb; ++b) {
                        int id0[kRowTile] = { 0, 0, 0, 0 };
                        int id1[kRowTile] = { 0, 0, 0, 0 };
                        const uint32_t* w32 = (const uint32_t*)(W + (size_t)o * (n_embd / 2) + b * 64);
                        for (int g = 0; g < 8; ++g) {
                            const uint32_t d0 = w32[g], d1 = w32[8 + g];
#pragma unroll
                            for (int r = 0; r < kRowTile; ++r)
                                if (r < rcnt) {
                                    const int8_t* ar = box->aq + (size_t)tk_t[r] * n_embd + b * 128;
                                    id0[r] += ct_dot8_w4nl(ar + g * 8, d0);
                                    id1[r] += ct_dot8_w4nl(ar + 64 + g * 8, d1);
                                }
                        }
                        const float ws0 = ct_e4m3_to_f32(WS[(size_t)o * n_s64 + 2 * b + 0]) * kW4nlUnit;
                        const float ws1 = ct_e4m3_to_f32(WS[(size_t)o * n_s64 + 2 * b + 1]) * kW4nlUnit;
#pragma unroll
                        for (int r = 0; r < kRowTile; ++r)
                            if (r < rcnt) {
                                const float as_r = s_as[(r0 + r) * kFbNbE + (b >> ash)];
                                acc[r] += (float)id0[r] * (as_r * ws0) + (float)id1[r] * (as_r * ws1);
                            }
                    }
                    const int col = (o / fc) * wmax + (o % fc);
                    for (int r = 0; r < rcnt; ++r)
                        fb[(size_t)(row0 + r0 + r) * (2 * rad::kCtFbFf) + col] = ct_bf(ct_f2bf(acc[r]));
                }
            }
        } else {
            const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
            const uint16_t* WS = (const uint16_t*)(uintptr_t)jb.gus;
            for (int r0 = 0; r0 < nr; r0 += kRowTile) {
                const int rcnt = (nr - r0 < kRowTile) ? (nr - r0) : kRowTile;
                int tk_t[kRowTile];
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) tk_t[r] = r < rcnt ? s_tok[r0 + r] : 0;
                for (int o = tid; o < 2 * fc; o += nt) {
                    float acc[kRowTile] = { 0.f, 0.f, 0.f, 0.f };
                    for (int b = 0; b < nb; ++b) {
                        int id[kRowTile] = { 0, 0, 0, 0 };
                        for (int c = 0; c < 8; ++c) {
                            const uint4 w16 = *(const uint4*)(W + (size_t)o * n_embd + b * 128 + c * 16);
#pragma unroll
                            for (int r = 0; r < kRowTile; ++r)
                                if (r < rcnt)
                                    id[r] += ct_dot16(*(const uint4*)(box->aq + (size_t)tk_t[r] * n_embd + b * 128 + c * 16), w16);
                        }
                        const float ws = ct_bf(WS[(size_t)o * nb + b]);
#pragma unroll
                        for (int r = 0; r < kRowTile; ++r)
                            if (r < rcnt) acc[r] += (float)id[r] * (s_as[(r0 + r) * kFbNbE + (b >> ash)] * ws);
                    }
                    const int col = (o / fc) * wmax + (o % fc);
                    for (int r = 0; r < rcnt; ++r)
                        fb[(size_t)(row0 + r0 + r) * (2 * rad::kCtFbFf) + col] = ct_bf(ct_f2bf(acc[r]));
                }
            }
        }
        __syncthreads();
        /* silu x up (+ optional swiglu_step/clamped limit), rotation and quantiser in-place in `fb`
         * (disjoint from `up` since b0 + 128 <= fc <= wmax), one thread a (row, 128-block). */
        const float lim = box->swiglu_limit;
        const bool step_clip = box->swiglu_step != 0 && lim > 0.f;
        for (int p = tid; p < nr * nbk; p += nt) {
            const int r = p / nbk, b0 = (p % nbk) * 128;
            float* g = fb + (size_t)(row0 + r) * (2 * rad::kCtFbFf);
            float* v = g + b0;
            for (int i = 0; i < 128; ++i) {
                const float gt = g[b0 + i], up = g[wmax + b0 + i];
                float gv = gt / (1.0f + __expf(-gt));
                float uv = up;
                if (step_clip) {
                    gv = fminf(gv, lim);
                    uv = fminf(fmaxf(uv, -lim), lim);
                } else if (lim > 0.f) {
                    const float gc = fminf(gt, lim);
                    gv = gc / (1.0f + __expf(-gc));
                    uv = fminf(fmaxf(uv, -lim), lim);
                }
                v[i] = ct_bf(ct_f2bf(gv * uv));
            }
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; i += 2 * h)
                    for (int j = i; j < i + h; ++j) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
            float amax = 0.f;
            for (int i = 0; i < 128; ++i) amax = fmaxf(amax, fabsf(v[i]));
            const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
            for (int i = 0; i < 128; ++i) {
                const float c = fminf(fmaxf(v[i] * inv, -127.f), 127.f);
                s_q[r * rad::kCtFbFf + b0 + i] = (int8_t)__float2int_rn(c);
            }
            s_qs[r * kFbNbF + b0 / 128] = sc;
        }
        __syncthreads();
        if (fmt == rad::kCtFmtW4nl64) {
            const uint8_t* D = (const uint8_t*)(uintptr_t)jb.dn;
            const uint8_t* DS = (const uint8_t*)(uintptr_t)jb.dns;
            const int n_s64 = fc / 64;
            for (int r0 = 0; r0 < nr; r0 += kRowTile) {
                const int rcnt = (nr - r0 < kRowTile) ? (nr - r0) : kRowTile;
                for (int o = tid; o < n_embd; o += nt) {
                    float acc[kRowTile] = { 0.f, 0.f, 0.f, 0.f };
                    for (int b = 0; b < nbk; ++b) {
                        int id0[kRowTile] = { 0, 0, 0, 0 };
                        int id1[kRowTile] = { 0, 0, 0, 0 };
                        const uint32_t* w32 = (const uint32_t*)(D + (size_t)o * (fc / 2) + b * 64);
                        for (int g = 0; g < 8; ++g) {
                            const uint32_t d0 = w32[g], d1 = w32[8 + g];
#pragma unroll
                            for (int r = 0; r < kRowTile; ++r)
                                if (r < rcnt) {
                                    const int8_t* qr = s_q + (r0 + r) * rad::kCtFbFf + b * 128;
                                    id0[r] += ct_dot8_w4nl(qr + g * 8, d0);
                                    id1[r] += ct_dot8_w4nl(qr + 64 + g * 8, d1);
                                }
                        }
                        const float ws0 = ct_e4m3_to_f32(DS[(size_t)o * n_s64 + 2 * b + 0]) * kW4nlUnit;
                        const float ws1 = ct_e4m3_to_f32(DS[(size_t)o * n_s64 + 2 * b + 1]) * kW4nlUnit;
#pragma unroll
                        for (int r = 0; r < kRowTile; ++r)
                            if (r < rcnt) {
                                const float qs_r = s_qs[(r0 + r) * kFbNbF + b];
                                acc[r] += (float)id0[r] * (qs_r * ws0) + (float)id1[r] * (qs_r * ws1);
                            }
                    }
                    for (int r = 0; r < rcnt; ++r) edn[(size_t)list[row0 + r0 + r] * n_embd + o] = ct_f2bf(acc[r]);
                }
            }
        } else {
            const int8_t* D = (const int8_t*)(uintptr_t)jb.dn;
            const uint16_t* DS = (const uint16_t*)(uintptr_t)jb.dns;
            for (int r0 = 0; r0 < nr; r0 += kRowTile) {
                const int rcnt = (nr - r0 < kRowTile) ? (nr - r0) : kRowTile;
                for (int o = tid; o < n_embd; o += nt) {
                    float acc[kRowTile] = { 0.f, 0.f, 0.f, 0.f };
                    for (int b = 0; b < nbk; ++b) {
                        int id[kRowTile] = { 0, 0, 0, 0 };
                        for (int c = 0; c < 8; ++c) {
                            const uint4 w16 = *(const uint4*)(D + (size_t)o * fc + b * 128 + c * 16);
#pragma unroll
                            for (int r = 0; r < kRowTile; ++r)
                                if (r < rcnt) id[r] += ct_dot16(*(const uint4*)(s_q + (r0 + r) * rad::kCtFbFf + b * 128 + c * 16), w16);
                        }
                        const float ws = ct_bf(DS[(size_t)o * nbk + b]);
#pragma unroll
                        for (int r = 0; r < kRowTile; ++r)
                            if (r < rcnt) acc[r] += (float)id[r] * (s_qs[(r0 + r) * kFbNbF + b] * ws);
                    }
                    for (int r = 0; r < rcnt; ++r) edn[(size_t)list[row0 + r0 + r] * n_embd + o] = ct_f2bf(acc[r]);
                }
            }
        }
        __syncthreads();
    }
}

constexpr int kFbLds = kFbMaxRows * rad::kCtFbFf +
                       4 * kFbMaxRows * (rad::kCtFbEmbd / 128 + rad::kCtFbFf / 128 + 1);

__global__ __launch_bounds__(kMergeThreads) void ct_merge_k(rad::CtCtl* ctl, const uint32_t* done,
                                                          const uint16_t* plane, uint16_t* edn,
                                                          int n_embd, int check,
                                                          rad::CtStats* host_st,
                                                          const rad::CtBox* box, float* fb,
                                                          unsigned long long limit,
                                                          int max_timeouts) {
    const int n = ctl->n_list;
    if (n <= 0) return;
    const uint32_t want = ctl->ctr;
    __shared__ int s_ok;
    __shared__ double s_d2[kMergeThreads / 32], s_r2[kMergeThreads / 32], s_mx[kMergeThreads / 32];
    __shared__ __attribute__((aligned(16))) unsigned char s_lds[kFbLds];
    if (threadIdx.x == 0) {
        int ok = 1;
        if (blockIdx.x == 0) {
            /* Block 0 waits for the CPU and tells the others, so every block takes the same path. */
            const uint64_t t0 = wall_clock64();
            uint64_t t1 = t0;
            while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                t1 = wall_clock64();
                if (t1 - t0 > limit) { ok = 0; break; }
                __builtin_amdgcn_s_sleep(8);
            }
            if (ok) {
                __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                /* Leave `ctl->in_flight = 1` so subsequent `ct_post_k` calls skip offloading until
                 * late CPU workers finish this mailbox and publish `*done == want`. */
                const unsigned long long t = ++ctl->st.timeouts;
                __hip_atomic_store(&host_st->err_layer, ctl->layer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->fallback_jobs, (uint32_t)box->n_jobs, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->wait_ticks, (unsigned long long)(t1 - t0), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->timeouts, t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (t >= (unsigned long long)max_timeouts) {
                    __hip_atomic_store(&ctl->dead, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            __hip_atomic_store(&ctl->verdict_ok, (uint32_t)ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ctl->verdict_seq, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&ctl->verdict_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want)
                __builtin_amdgcn_s_sleep(1);
            ok = (int)__hip_atomic_load(&ctl->verdict_ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_ok = ok;
    }
    __syncthreads();
    __threadfence_system();
    const int w64 = n_embd / 4;
    if (!s_ok) {
        /* Late CPU: in check mode the card already computed these rows; otherwise compute them. */
        if (check) return;
        const int nj = box->n_jobs;
        for (int j = blockIdx.x; j < nj; j += gridDim.x) {
            const rad::CtJob jb = box->jobs[j];
            ct_fallback_job(box, jb, fb, edn, n_embd, s_lds, ctl->list);
        }
        return;
    }
    if (!check) {
        for (int r = blockIdx.x; r < n; r += gridDim.x) {
            const int row = ctl->list[r];
            const uint64_t* src = (const uint64_t*)(plane + (size_t)r * n_embd);
            uint64_t* dst = (uint64_t*)(edn + (size_t)row * n_embd);
            for (int w = threadIdx.x; w < w64; w += blockDim.x)
                dst[w] = __hip_atomic_load(src + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    /* Check: one block (the launcher's grid), compare the CPU's rows with the card's. */
    double d2 = 0, r2 = 0, mx = 0;
    for (int r = 0; r < n; ++r) {
        const int row = ctl->list[r];
        const uint16_t* src = plane + (size_t)r * n_embd;
        const uint16_t* ref = edn + (size_t)row * n_embd;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const uint16_t a = __hip_atomic_load(src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float fa = __uint_as_float((uint32_t)a << 16);
            const float fb2 = __uint_as_float((uint32_t)ref[i] << 16);
            const double d = (double)fa - (double)fb2;
            d2 += d * d;
            r2 += (double)fb2 * fb2;
            if (fabs(d) > mx) mx = fabs(d);
        }
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) {
        d2 += __shfl_down(d2, o, warpSize);
        r2 += __shfl_down(r2, o, warpSize);
        mx = fmax(mx, __shfl_down(mx, o, warpSize));
    }
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    if (lane == 0) { s_d2[wave] = d2; s_r2[wave] = r2; s_mx[wave] = mx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x / warpSize); ++w) {
            d2 += s_d2[w]; r2 += s_r2[w]; mx = fmax(mx, s_mx[w]);
        }
        rad::CtStats& st = ctl->st;
        st.sum_d2 += d2;
        st.sum_r2 += r2;
        if (mx > st.max_abs) st.max_abs = mx;
        st.checked_rows += (unsigned long long)n;
        __hip_atomic_store(&host_st->sum_d2, st.sum_d2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->sum_r2, st.sum_r2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->max_abs, st.max_abs, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->checked_rows, st.checked_rows, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

}  // namespace

extern "C" int rad_ct_wall_clock_khz(int device) {
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) == hipSuccess &&
        khz > 0)
        return khz;
    return 100000;
}

extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int T, int ne, void* const* map,
                                  rad::CtPools pools, const int8_t* aq, const float* as, int rows,
                                  int n_embd, int n_as, int top_k, int cap, int gpu_share,
                                  int gpu_share_min_host, int prefill_max_exp_rows, int check,
                                  rad::CtBox* box, const uint32_t* done, rad::CtCtl* ctl, int layer,
                                  int wq0, int wq1, int wmax, int fmt, int swiglu_step,
                                  float swiglu_limit, void* stream) {
    if (ne > kPostThreads || T > rad::kCtMaxPostSlots || rows > rad::kCtMaxRows ||
        n_embd > rad::kCtMaxEmbd || n_embd % 16)
        return -1;
    hipLaunchKernelGGL(ct_post_k, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream, eoff, sorted, T,
                       ne, map, pools, aq, as, rows, n_embd, n_as, top_k, cap, gpu_share,
                       gpu_share_min_host, prefill_max_exp_rows, check, box, done, ctl,
                       layer, wq0, wq1, wmax, fmt, swiglu_step, swiglu_limit);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int n_embd, int check, rad::CtStats* host_st,
                                   const rad::CtBox* box, float* fb, unsigned long long limit,
                                   int max_timeouts, void* stream) {
    if (n_embd % 4 || n_embd > rad::kCtFbEmbd) return -1;
    hipLaunchKernelGGL(ct_merge_k, dim3(check ? 1 : kMergeBlocks), dim3(kMergeThreads), 0,
                       (hipStream_t)stream, ctl, done, plane, edn, n_embd, check, host_st, box, fb,
                       limit, max_timeouts);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
