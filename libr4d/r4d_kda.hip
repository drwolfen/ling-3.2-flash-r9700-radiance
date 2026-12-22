/* r4d_kda.hip -- RDNA4 native KDA recurrent update (`kda_update`).
 *
 * Ports libgeneric/gen_kda.hip into libr4d with three gfx1201-specific wins:
 *   1. Wave32 DPP butterfly (`r4d_wave_sum`) instead of `ds_bpermute_b32` inside every token step.
 *   2. Non-temporal loads/stores (`__builtin_nontemporal_load`/`store`) on the 128x128 recurrent
 *      state matrix (`126 MiB` across 63 KDA layers > `64 MiB` MALL) so streaming KDA state
 *      never evicts hot routed experts from MALL; factor scratch `fb` stays temporal.
 *   3. Hardware AQL chaining (`r4dchain` wrapper with `r4d_chain_wait()` / `r4d_chain_done()`
 *      and zero early returns in the `__global__` wrapper) across all 63 KDA decode/verify layers.
 */
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_gdn_wmma.h"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {

struct KdaMeta {
    int row[5], head[5];
    long os0, os1, ss0, ss1, ss2;
    long is0, is1, cs0, as0, hs0;
    int tokens, slots, width, verify, anchor;
    float lower, eps, scale;
};

struct KdaJob : KdaMeta {
    const uint16_t* input[5];
    const float *alog, *bias;
    void* state;
    uint16_t* out;
    const int *idx, *cu, *accepted, *init;
};

/* SDT: state cache element type (0 = f32, 1 = f16); arithmetic stays f32 either way.
 * NT:  non-temporal hint for the 128x128 streaming state matrix (bypasses 64 MiB MALL). */
template <int SDT, bool NT = false>
__device__ __forceinline__ float kda_get(const void* p, long i) {
    if constexpr (SDT) {
        const uint16_t* q = (const uint16_t*)p + i;
#if defined(__HIP_DEVICE_COMPILE__)
        const uint16_t u = NT ? __builtin_nontemporal_load(q) : *q;
#else
        const uint16_t u = *q;
#endif
        return (float)__builtin_bit_cast(_Float16, u);
    } else {
        const float* q = (const float*)p + i;
#if defined(__HIP_DEVICE_COMPILE__)
        return NT ? __builtin_nontemporal_load(q) : *q;
#else
        return *q;
#endif
    }
}

template <int SDT, bool NT = false>
__device__ __forceinline__ void kda_set(void* p, long i, float v) {
    if constexpr (SDT) {
        uint16_t* q = (uint16_t*)p + i;
        const uint16_t u = __builtin_bit_cast(uint16_t, (_Float16)v);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (NT) __builtin_nontemporal_store(u, q);
        else              *q = u;
#else
        *q = u;
#endif
    } else {
        float* q = (float*)p + i;
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (NT) __builtin_nontemporal_store(v, q);
        else              *q = v;
#else
        *q = v;
#endif
    }
}

template <int SDT, bool NT = false>
__device__ __forceinline__ void kda_get4(const void* p, long base, float (&out)[4]) {
    if constexpr (SDT) {
        const uint64_t* q = (const uint64_t*)((const uint16_t*)p + base);
#if defined(__HIP_DEVICE_COMPILE__)
        const uint64_t u = NT ? __builtin_nontemporal_load(q) : *q;
#else
        const uint64_t u = *q;
#endif
        const uint16_t h[4] = { (uint16_t)(u & 0xffffu), (uint16_t)((u >> 16) & 0xffffu),
                                (uint16_t)((u >> 32) & 0xffffu), (uint16_t)(u >> 48) };
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = (float)__builtin_bit_cast(_Float16, h[i]);
    } else {
        const r4d_u32x4* q = (const r4d_u32x4*)((const float*)p + base);
#if defined(__HIP_DEVICE_COMPILE__)
        const r4d_u32x4 u = NT ? __builtin_nontemporal_load(q) : *q;
#else
        const r4d_u32x4 u = *q;
#endif
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = __uint_as_float(u[i]);
    }
}

template <int SDT, bool NT = false>
__device__ __forceinline__ void kda_set4(void* p, long base, const float (&v)[4]) {
    if constexpr (SDT) {
        typedef float    f4 __attribute__((ext_vector_type(4)));
        typedef _Float16 h4 __attribute__((ext_vector_type(4)));
        f4 f;
#pragma unroll
        for (int i = 0; i < 4; ++i) f[i] = v[i];
        const h4 hv = __builtin_convertvector(f, h4);
        const uint64_t u = __builtin_bit_cast(uint64_t, hv);
        uint64_t* q = (uint64_t*)((uint16_t*)p + base);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (NT) __builtin_nontemporal_store(u, q);
        else              *q = u;
#else
        *q = u;
#endif
    } else {
        r4d_u32x4 u;
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = __float_as_uint(v[i]);
        r4d_u32x4* q = (r4d_u32x4*)((float*)p + base);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (NT) __builtin_nontemporal_store(u, q);
        else              *q = u;
#else
        *q = u;
#endif
    }
}

template <int SDT>
__device__ __forceinline__ void kda_set_run4(void* p, long base, const float* v) {
    if constexpr (SDT) {
        typedef float    f4 __attribute__((ext_vector_type(4)));
        typedef _Float16 h4 __attribute__((ext_vector_type(4)));
        f4 f;
#pragma unroll
        for (int r = 0; r < 4; ++r) f[r] = v[r];
        *(h4*)((_Float16*)p + base) = __builtin_convertvector(f, h4);
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) ((float*)p)[base + r] = v[r];
    }
}

__device__ __forceinline__ long factor_offset(long base, int logical, long pitch) {
    return base + (logical / 128) * pitch + (logical % 128);
}

/* Body kept in a __device__ helper so chained wrappers never early-return past r4d_chain_done. */
template <int SDT>
__device__ __forceinline__ void kda_replay_body(void* state, const int* idx, const int* cu,
                                                const int* accepted, const int* init, KdaMeta m) {
    const int lane = threadIdx.x & 31, e = blockIdx.x * 4 + (threadIdx.x >> 5), head = blockIdx.y,
              seq = blockIdx.z;
    if (cu[(long)seq * m.cs0] == cu[(long)(seq + 1) * m.cs0]) return;
    const int anchor = idx[(long)seq * m.is0],
              scratch = idx[(long)seq * m.is0 + (m.width / 2) * m.is1];
    if (anchor < 0 || anchor >= m.slots || scratch < 0 || scratch >= m.slots || anchor == scratch)
        return;
    const long fb = (long)scratch * m.ss0 + (long)head * m.ss1;
    const long sb = (long)anchor * m.ss0 + (long)head * m.ss1 + (long)e * m.ss2;
    const bool vec_s =
        (((uintptr_t)state & (SDT ? 7u : 15u)) == 0u) && ((m.ss0 & 3) == 0) &&
        ((m.ss1 & 3) == 0) && ((m.ss2 & 3) == 0);
    const int c0 = lane * 4;
    if (init && !init[(long)seq * m.hs0]) {
        if (vec_s) {
            const float z4[4] = { 0.f, 0.f, 0.f, 0.f };
            kda_set4<SDT, true>(state, sb + c0, z4);
        } else {
#pragma unroll
            for (int d = 0; d < 4; ++d) kda_set<SDT, true>(state, sb + c0 + d, 0);
        }
        return;
    }
    const float count = kda_get<SDT, false>(state, fb);
    const int na = accepted ? accepted[(long)seq * m.as0] : 1;
    if (!(count >= 0 && count <= 32) || count != floorf(count) || na < 1 || na > 32 ||
        (count > 0 && na > count))
        return;
    float s[4];
    if (vec_s) kda_get4<SDT, true>(state, sb + c0, s);
    else {
#pragma unroll
        for (int d = 0; d < 4; ++d) s[d] = kda_get<SDT, true>(state, sb + c0 + d);
    }
    for (int t = 0; t < (count > 0 ? na : 0); ++t) {
        const int f = 1 + t * 385;
        float k[4], prediction = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int c = c0 + d;
            k[d] = kda_get<SDT, false>(state, factor_offset(fb, f + c, m.ss2));
            s[d] *= kda_get<SDT, false>(state, factor_offset(fb, f + 256 + c, m.ss2));
            prediction += s[d] * k[d];
        }
        const float delta =
            kda_get<SDT, false>(state, factor_offset(fb, f + 384, m.ss2)) *
            (kda_get<SDT, false>(state, factor_offset(fb, f + 128 + e, m.ss2)) -
             r4d_wave_sum(prediction));
#pragma unroll
        for (int d = 0; d < 4; ++d) s[d] += delta * k[d];
    }
    if (vec_s) kda_set4<SDT, true>(state, sb + c0, s);
    else {
#pragma unroll
        for (int d = 0; d < 4; ++d) kda_set<SDT, true>(state, sb + c0 + d, s[d]);
    }
}

__device__ __forceinline__ float kda_fast_expf(float x) {
    const float c = fminf(fmaxf(x, -88.0f), 88.0f);
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(c * 1.4426950408889634074f);
#else
    return expf(c);
#endif
}
__device__ __forceinline__ float kda_fast_rcpf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0f / x;
#endif
}

template <int R, int SDT>
__device__ __forceinline__ void kda_rows_body(const uint16_t* q, const uint16_t* k,
                                              const uint16_t* v, const uint16_t* g,
                                              const uint16_t* beta, const float* alog,
                                              const float* bias, void* state_ptr, uint16_t* out,
                                              const int* idx, const int* cu,
                                              const int* accepted_ptr, const int* init,
                                              KdaMeta meta) {
    static_assert(32 % R == 0, "the 128 value rows split evenly over the waves");
    KdaJob j{};
    static_cast<KdaMeta&>(j) = meta;
    j.input[0] = q;
    j.input[1] = k;
    j.input[2] = v;
    j.input[3] = g;
    j.input[4] = beta;
    j.alog = alog;
    j.bias = bias;
    j.state = state_ptr;
    j.out = out;
    j.idx = idx;
    j.cu = cu;
    j.accepted = accepted_ptr;
    j.init = init;
    const int lane = threadIdx.x & 31, e0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    const int head = blockIdx.y, seq = blockIdx.z;
    const int begin = j.cu[(long)seq * j.cs0], end = j.cu[(long)(seq + 1) * j.cs0];
    const int accepted = j.accepted ? j.accepted[(long)seq * j.as0] : 1;
    if (begin < 0 || end <= begin || end > j.tokens || accepted < 1 ||
        accepted > (j.anchor ? 32 : j.width) ||
        (j.verify && end - begin > (j.anchor ? 32 : j.width)))
        return;
    const int read = j.idx[(long)seq * j.is0 + (j.verify && !j.anchor ? accepted - 1 : 0) * j.is1];
    if (read >= j.slots) return;
    uint16_t* const out_row = j.out + (long)head * j.os1 + e0;
    if (read < 0) {
        if (lane < R)
            for (int t = begin; t < end; ++t) out_row[(long)t * j.os0 + lane] = 0;
        return;
    }
    const bool initialized = !j.init || j.init[(long)seq * j.hs0] != 0;
    const int scratch = j.anchor ? j.idx[(long)seq * j.is0 + (j.width / 2) * j.is1] : 0;
    if (j.anchor && (scratch < 0 || scratch >= j.slots || scratch == read)) return;
    const long fb = (long)scratch * j.ss0 + (long)head * j.ss1;
    const long initial = (long)read * j.ss0 + (long)head * j.ss1 + (long)e0 * j.ss2;
    const bool vec_s =
        (((uintptr_t)j.state & (SDT ? 7u : 15u)) == 0u) && ((j.ss0 & 3) == 0) &&
        ((j.ss1 & 3) == 0) && ((j.ss2 & 3) == 0);
    const int c0 = lane * 4;
    float state[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!initialized) {
#pragma unroll
            for (int d = 0; d < 4; ++d) state[r][d] = 0.0f;
        } else if (vec_s) {
            kda_get4<SDT, true>(j.state, initial + r * j.ss2 + c0, state[r]);
        } else {
#pragma unroll
            for (int d = 0; d < 4; ++d)
                state[r][d] = kda_get<SDT, true>(j.state, initial + r * j.ss2 + c0 + d);
        }
    }
    const float gain = expf(j.alog[head]);
    float shift[4];
    if ((((uintptr_t)(j.bias + head * 128) & 15u) == 0u)) {
        const float4 sv = *(const float4*)(j.bias + head * 128 + c0);
        shift[0] = sv.x; shift[1] = sv.y; shift[2] = sv.z; shift[3] = sv.w;
    } else {
#pragma unroll
        for (int d = 0; d < 4; ++d) shift[d] = j.bias[head * 128 + c0 + d];
    }
    const uint16_t* const qb = j.input[0] + (long)head * j.head[0] + c0;
    const uint16_t* const kb = j.input[1] + (long)head * j.head[1] + c0;
    const uint16_t* const vb = j.input[2] + (long)head * j.head[2] + e0;
    const uint16_t* const gb = j.input[3] + (long)head * j.head[3] + c0;
    const uint16_t* const bb = j.input[4] + (long)head * j.head[4];
    const bool vec_q = (((uintptr_t)qb & 7u) == 0u) && ((j.row[0] & 3) == 0);
    const bool vec_k = (((uintptr_t)kb & 7u) == 0u) && ((j.row[1] & 3) == 0);
    const bool vec_g = (((uintptr_t)gb & 7u) == 0u) && ((j.row[3] & 3) == 0);
    const bool vec_v = (((uintptr_t)vb & (R == 8 ? 15u : 7u)) == 0u) &&
                       ((j.row[2] & (R - 1)) == 0);
    struct Token {
        uint32_t q[4], k[4], g[4], beta, value[R];
    };
    auto ld4_bf16 = [](const uint16_t* p, bool vec, uint32_t (&dst)[4]) {
        if (vec) {
            const uint2 u = *(const uint2*)p;
            dst[0] = u.x & 0xffffu; dst[1] = u.x >> 16;
            dst[2] = u.y & 0xffffu; dst[3] = u.y >> 16;
        } else {
#pragma unroll
            for (int d = 0; d < 4; ++d) dst[d] = ldg_u16(p + d);
        }
    };
    auto fetch = [&](int t, Token& o) {
        ld4_bf16(qb + (long)t * j.row[0], vec_q, o.q);
        ld4_bf16(kb + (long)t * j.row[1], vec_k, o.k);
        ld4_bf16(gb + (long)t * j.row[3], vec_g, o.g);
        o.beta = ldg_u16(bb + (long)t * j.row[4]);
        const uint16_t* const vt = vb + (long)t * j.row[2];
        if (vec_v) {
            if constexpr (R == 8) {
                const uint4 u = *(const uint4*)vt;
                o.value[0] = u.x & 0xffffu; o.value[1] = u.x >> 16;
                o.value[2] = u.y & 0xffffu; o.value[3] = u.y >> 16;
                o.value[4] = u.z & 0xffffu; o.value[5] = u.z >> 16;
                o.value[6] = u.w & 0xffffu; o.value[7] = u.w >> 16;
            } else {
                const uint2 u = *(const uint2*)vt;
                o.value[0] = u.x & 0xffffu; o.value[1] = u.x >> 16;
                o.value[2] = u.y & 0xffffu; o.value[3] = u.y >> 16;
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) o.value[r] = ldg_u16(vt + r);
        }
    };
    Token cur;
    if (begin < end) fetch(begin, cur);
    for (int t = begin; t < end; ++t) {
        Token next;
        fetch(t + 1 < end ? t + 1 : t, next);
        float qv[4], kv[4], decay[4], sq = 0, sk = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            qv[d] = bf16w_lo(cur.q[d]);
            kv[d] = bf16w_lo(cur.k[d]);
            sq += qv[d] * qv[d];
            sk += kv[d] * kv[d];
            const float raw = bf16w_lo(cur.g[d]);
            decay[d] = kda_fast_expf(
                j.lower * kda_fast_rcpf(1.0f + kda_fast_expf(-gain * (raw + shift[d]))));
        }
        const float qi = j.scale * rsqrtf(r4d_wave_sum(sq) + j.eps),
                    ki = rsqrtf(r4d_wave_sum(sk) + j.eps);
        const float b = kda_fast_rcpf(1.0f + kda_fast_expf(-bf16w_lo(cur.beta)));
        float predicted[R];
#pragma unroll
        for (int r = 0; r < R; ++r) predicted[r] = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            qv[d] *= qi;
            kv[d] *= ki;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                state[r][d] *= decay[d];
                predicted[r] += state[r][d] * kv[d];
            }
        }
        float value[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            predicted[r] = r4d_wave_sum(predicted[r]);
            value[r] = bf16w_lo(cur.value[r]);
        }
        if constexpr (R == 4) {
            if (j.anchor && j.verify) {
                const int f = 1 + (t - begin) * 385;
                if (e0 == 0) {
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const int c = c0 + d;
                        kda_set<SDT, false>(j.state, factor_offset(fb, f + c, j.ss2), kv[d]);
                        kda_set<SDT, false>(j.state, factor_offset(fb, f + 256 + c, j.ss2),
                                            decay[d]);
                    }
                    if (!lane) kda_set<SDT, false>(j.state, factor_offset(fb, f + 384, j.ss2), b);
                }
                if (!lane) {
                    static_assert(R == 4, "the packed factor store is the four-row wave's");
                    const int vb0 = f + 128 + e0;
                    const long vbase = factor_offset(fb, vb0, j.ss2);
                    if ((vb0 % 128) + R <= 128 && vbase % 4 == 0)
                        kda_set_run4<SDT>(j.state, vbase, value);
                    else
#pragma unroll
                        for (int r = 0; r < R; ++r)
                            kda_set<SDT, false>(j.state, factor_offset(fb, vb0 + r, j.ss2),
                                                value[r]);
                }
            }
        }
        float result[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float delta = b * (value[r] - predicted[r]);
            result[r] = 0;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                state[r][d] += delta * kv[d];
                result[r] += state[r][d] * qv[d];
            }
        }
        float mine = 0;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            result[r] = r4d_wave_sum(result[r]);
            if (lane == r) mine = result[r];
        }
        if (lane < R) out_row[(long)t * j.os0 + lane] = f32_to_bf16(mine);
        if ((!j.anchor && j.verify) || (!j.verify && t + 1 == end)) {
            const int write = j.idx[(long)seq * j.is0 + (j.verify ? t - begin : 0) * j.is1];
            if (write >= 0 && write < j.slots) {
                const long target = (long)write * j.ss0 + (long)head * j.ss1 + (long)e0 * j.ss2;
                if (vec_s) {
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        kda_set4<SDT, true>(j.state, target + r * j.ss2 + c0, state[r]);
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int d = 0; d < 4; ++d)
                            kda_set<SDT, true>(j.state, target + r * j.ss2 + c0 + d, state[r][d]);
                }
            }
        }
        cur = next;
    }
    if (j.anchor && e0 == 0 && !lane)
        kda_set<SDT, false>(j.state, fb, j.verify ? (float)(end - begin) : 0.0f);
}

template <int SDT, typename Chain>
__global__ __launch_bounds__(128) void kda_replay_kernel(void* state, const int* idx, const int* cu,
                                                         const int* accepted, const int* init,
                                                         KdaMeta m) {
    if constexpr (Chain::on) r4d_chain_wait();
    kda_replay_body<SDT>(state, idx, cu, accepted, init, m);
    if constexpr (Chain::on) r4d_chain_done();
}

template <int R, int SDT, typename Chain>
__global__ __launch_bounds__(128) void kda_rows_kernel(const uint16_t* q, const uint16_t* k,
                                                       const uint16_t* v, const uint16_t* g,
                                                       const uint16_t* beta, const float* alog,
                                                       const float* bias, void* state_ptr,
                                                       uint16_t* out, const int* idx, const int* cu,
                                                       const int* accepted_ptr, const int* init,
                                                       KdaMeta meta) {
    if constexpr (Chain::on) r4d_chain_wait();
    kda_rows_body<R, SDT>(q, k, v, g, beta, alog, bias, state_ptr, out, idx, cu, accepted_ptr, init,
                          meta);
    if constexpr (Chain::on) r4d_chain_done();
}

static bool kda_r8_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("R4D_KDA_R8");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

template <class Pitch>
bool headed(const RadTensor& t, long tokens, long heads, long dim, Pitch* row, Pitch* head) {
    if (!t.data || t.dtype != RAD_BF16 || t.shape[0] != tokens || t.stride[0] > INT_MAX ||
        (t.rank == 3 && t.stride[1] > INT_MAX))
        return false;
    if (t.rank == 3 && t.shape[1] == heads && t.shape[2] == dim && t.stride[2] == 1 &&
        t.stride[1] >= dim && t.stride[0] >= heads * t.stride[1]) {
        *row = t.stride[0];
        *head = t.stride[1];
        return true;
    }
    if (t.rank == 2 && t.shape[1] == heads * dim && t.stride[1] == 1 &&
        t.stride[0] >= heads * dim) {
        *row = t.stride[0];
        *head = dim;
        return true;
    }
    return false;
}

bool vector_t(const RadTensor& t, uint32_t dt, long n) {
    return t.data && t.dtype == dt && t.rank == 1 && t.shape[0] >= n && t.stride[0] == 1;
}

int kda_launch(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 13) return RAD_E_INVAL;
    const long H = (long)r4d_geti_or(a, "heads", 0);
    if (H < 1 || H > 65535 || r4d_geti_or(a, "head_k", 0) != 128 ||
        r4d_geti_or(a, "head_v", 0) != 128)
        return RAD_E_SHAPE;
    KdaJob j{};
    const auto &state = a->t[7], &idx = a->t[8], &cu = a->t[9];
    const long tokens = (long)a->t[0].shape[0];
    if (tokens < 1 || tokens > INT_MAX || state.rank != 4 ||
        (state.dtype != RAD_F32 && state.dtype != RAD_F16) || !state.data ||
        state.shape[0] < 1 || state.shape[0] > INT_MAX || state.shape[1] != H ||
        state.shape[2] != 128 || state.shape[3] != 128 || state.stride[3] != 1 ||
        state.stride[2] < 128 || state.stride[1] < 128 * state.stride[2] ||
        state.stride[0] < H * state.stride[1] || cu.rank != 1 || cu.dtype != RAD_I32 || !cu.data ||
        cu.shape[0] < 2 || cu.shape[0] > 65536 || cu.stride[0] < 1 || idx.rank != 2 ||
        idx.dtype != RAD_I32 || !idx.data || idx.shape[0] < cu.shape[0] - 1 || idx.shape[1] < 1 ||
        idx.shape[1] > INT_MAX || idx.stride[1] < 1 || idx.stride[0] < idx.shape[1] * idx.stride[1])
        return RAD_E_SHAPE;
    for (int i = 0; i < 5; ++i) {
        if (!headed(a->t[i], tokens, H, i == 4 ? 1 : 128, &j.row[i], &j.head[i]))
            return RAD_E_SHAPE;
        j.input[i] = (const uint16_t*)a->t[i].data;
    }
    if (!headed(a->t[12], tokens, H, 128, &j.os0, &j.os1) || !vector_t(a->t[5], RAD_F32, H) ||
        !vector_t(a->t[6], RAD_F32, H * 128))
        return RAD_E_SHAPE;
    const RadTensor *accepted = r4d_opt(a, 10), *init = r4d_opt(a, 11);
    if ((accepted && !vector_t(*accepted, RAD_I32, cu.shape[0] - 1)) ||
        (init && !vector_t(*init, RAD_I32, cu.shape[0] - 1)))
        return RAD_E_SHAPE;
    const char* mode = r4d_gets(a, "mode");
    if (!mode || (std::strcmp(mode, "verify") && std::strcmp(mode, "prefill"))) return RAD_E_INVAL;
    j.verify = !std::strcmp(mode, "verify");
    const char* form = r4d_gets(a, "state_form");
    j.anchor = form && !std::strcmp(form, "anchor");
    if (form && !j.anchor && std::strcmp(form, "per_candidate")) return RAD_E_INVAL;
    if (j.anchor && idx.shape[1] < 2) return RAD_E_SHAPE;
    j.lower = (float)r4d_getf(a, "lower_bound", 0.0);
    j.eps = (float)r4d_getf(a, "l2_eps", 0.0);
    j.scale = (float)r4d_getf(a, "scale", 1.0);
    if (!std::isfinite(j.lower) || j.lower >= 0 || !std::isfinite(j.eps) || j.eps <= 0 ||
        !std::isfinite(j.scale))
        return RAD_E_SHAPE;
    j.tokens = (int)tokens;
    j.slots = (int)state.shape[0];
    j.width = (int)idx.shape[1];
    j.alog = (const float*)a->t[5].data;
    j.bias = (const float*)a->t[6].data;
    j.state = state.data;
    j.out = (uint16_t*)a->t[12].data;
    j.ss0 = (long)state.stride[0];
    j.ss1 = (long)state.stride[1];
    j.ss2 = (long)state.stride[2];
    j.idx = (const int*)idx.data;
    j.is0 = (long)idx.stride[0];
    j.is1 = (long)idx.stride[1];
    j.cu = (const int*)cu.data;
    j.cs0 = (long)cu.stride[0];
    if (accepted) {
        j.accepted = (const int*)accepted->data;
        j.as0 = (long)accepted->stride[0];
    }
    if (init) {
        j.init = (const int*)init->data;
        j.hs0 = (long)init->stride[0];
    }
    const unsigned seqs = (unsigned)(cu.shape[0] - 1);
    const bool fp16 = state.dtype == RAD_F16;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && tokens <= 32;
    auto emit = [&](auto sdt, auto ch) {
        constexpr int SDT = decltype(sdt)::value;
        using Chain = decltype(ch);
        if (j.anchor && j.verify) {
            const int rc = R4D_EMIT(stream, (kda_replay_kernel<SDT, Chain>),
                                    dim3(32, (unsigned)H, seqs), dim3(128), 0, j.state, j.idx,
                                    j.cu, j.accepted, j.init, static_cast<KdaMeta>(j));
            if (rc != RAD_OK) return rc;
        }
        if (!j.verify && j.tokens >= 32 && (unsigned)H * seqs >= 16u && kda_r8_enabled()) {
            constexpr int kRows = 8;
            return R4D_EMIT(stream, (kda_rows_kernel<kRows, SDT, Chain>),
                            dim3(32 / kRows, (unsigned)H, seqs), dim3(128), 0, j.input[0],
                            j.input[1], j.input[2], j.input[3], j.input[4], j.alog, j.bias,
                            j.state, j.out, j.idx, j.cu, j.accepted, j.init,
                            static_cast<KdaMeta>(j));
        }
        constexpr int kRows = 4;
        return R4D_EMIT(stream, (kda_rows_kernel<kRows, SDT, Chain>),
                        dim3(32 / kRows, (unsigned)H, seqs), dim3(128), 0, j.input[0], j.input[1],
                        j.input[2], j.input[3], j.input[4], j.alog, j.bias, j.state, j.out, j.idx,
                        j.cu, j.accepted, j.init, static_cast<KdaMeta>(j));
    };
    if (fp16)
        return chain ? emit(std::integral_constant<int, 1>{}, r4dchain{})
                     : emit(std::integral_constant<int, 1>{}, R4dUnchained{});
    return chain ? emit(std::integral_constant<int, 0>{}, r4dchain{})
                 : emit(std::integral_constant<int, 0>{}, R4dUnchained{});
}

/* ================================================================== native gfx1201 ple_conv (w=4, d=1)
 * Vectorized 8-channel uint4 loads/stores (2 Wave32 waves = 64 threads -> 512 channels/WG),
 * register shift-window over kPcBT=32 tokens, and hardware AQL chaining (r4dchain) at T <= 64.
 * Falls back cleanly to a 1-channel/thread Wave32 kernel when unaligned or n % 8 != 0. */
constexpr uint32_t kR4dPcW4Thr = 64;
constexpr uint32_t kR4dPcScalarThr = 128;
constexpr int32_t  kR4dPcBT = 32;

__device__ __forceinline__ float r4d_pc_silu(float z) { return z / (1.0f + expf(-z)); }
__device__ __forceinline__ float r4d_bf16w_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float r4d_bf16w_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

template <bool HAS_RESID>
__device__ __forceinline__ void r4d_ple_conv_w4_vec8_body(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ cs, const int32_t* __restrict__ cu,
    const uint16_t* __restrict__ resid, const int32_t* __restrict__ sidx,
    const int32_t* __restrict__ hini, const int32_t* __restrict__ nacc,
    uint16_t* __restrict__ y, uint32_t n, uint32_t xld, uint32_t rld, uint32_t yld, uint32_t wld,
    long long cs_slot, long long cs_ch, long long cs_tok, long long state_len) {
    const uint32_t c8 = (blockIdx.x * kR4dPcW4Thr + threadIdx.x) * 8u;
    if (c8 >= n) return;
    const uint32_t s = blockIdx.z;
    const int32_t bos = cu[s];
    const int32_t slen = cu[s + 1] - bos;
    if (slen <= 0) return;
    const int32_t t0 = (int32_t)(blockIdx.y * (uint32_t)kR4dPcBT);
    if (t0 >= slen) return;
    const int32_t t1 = min(t0 + kR4dPcBT, slen);

    const int32_t slot = sidx ? sidx[s] : (int32_t)s;
    if (slot < 0) return;
    const bool warm = cs && (!hini || hini[s] != 0);
    const long long off = nacc ? (long long)nacc[s] - 1 : 0;

    float wt[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint16_t* wp = w + (size_t)(c8 + (uint32_t)k) * wld;
        wt[k][0] = bf16_to_f32(wp[0]);
        wt[k][1] = bf16_to_f32(wp[1]);
        wt[k][2] = bf16_to_f32(wp[2]);
        wt[k][3] = bf16_to_f32(wp[3]);
    }

    const uint16_t* __restrict__ xc = x + (size_t)bos * xld + c8;
    const uint16_t* __restrict__ rc = HAS_RESID ? resid + (size_t)bos * rld + c8 : nullptr;
    uint16_t* __restrict__ dst = cs ? cs + (size_t)slot * cs_slot + (size_t)c8 * cs_ch : nullptr;
    const uint16_t* __restrict__ hc = warm ? dst + off * cs_tok : nullptr;
    uint16_t* __restrict__ yc = y + (size_t)bos * yld + c8;

    const bool cs_vec_ch =
        dst && cs_ch == 1 && (((uintptr_t)dst & 15u) == 0u) && ((cs_tok & 7LL) == 0LL);
    const bool hc_vec_ch =
        hc && cs_ch == 1 && (((uintptr_t)hc & 15u) == 0u) && ((cs_tok & 7LL) == 0LL);
    auto ld_hist = [&](int32_t src) -> uint4 {
        if (src >= 0) return *(const uint4*)(xc + (size_t)src * xld);
        if (!hc) return make_uint4(0u, 0u, 0u, 0u);
        const size_t ho = (size_t)(src + 3) * (size_t)cs_tok;
        if (hc_vec_ch) return *(const uint4*)(hc + ho);
        uint16_t h[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = hc[(size_t)k * (size_t)cs_ch + ho];
        return make_uint4((uint32_t)h[0] | ((uint32_t)h[1] << 16),
                          (uint32_t)h[2] | ((uint32_t)h[3] << 16),
                          (uint32_t)h[4] | ((uint32_t)h[5] << 16),
                          (uint32_t)h[6] | ((uint32_t)h[7] << 16));
    };

    uint4 s0 = ld_hist(t0 - 3);
    uint4 s1 = ld_hist(t0 - 2);
    uint4 s2 = ld_hist(t0 - 1);

    for (int32_t t = t0; t < t1; ++t) {
        const uint4 s3 = *(const uint4*)(xc + (size_t)t * xld);
        const uint32_t p0[4] = { s0.x, s0.y, s0.z, s0.w };
        const uint32_t p1[4] = { s1.x, s1.y, s1.z, s1.w };
        const uint32_t p2[4] = { s2.x, s2.y, s2.z, s2.w };
        const uint32_t p3[4] = { s3.x, s3.y, s3.z, s3.w };
        uint32_t rv_arr[4];
        if constexpr (HAS_RESID) {
            const uint4 rv = *(const uint4*)(rc + (size_t)t * rld);
            rv_arr[0] = rv.x; rv_arr[1] = rv.y; rv_arr[2] = rv.z; rv_arr[3] = rv.w;
        }
        uint32_t out[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = 2 * p, k1 = 2 * p + 1;
            const float a0 = r4d_bf16w_lo(p0[p]) * wt[k0][0] + r4d_bf16w_lo(p1[p]) * wt[k0][1] +
                             r4d_bf16w_lo(p2[p]) * wt[k0][2] + r4d_bf16w_lo(p3[p]) * wt[k0][3];
            const float a1 = r4d_bf16w_hi(p0[p]) * wt[k1][0] + r4d_bf16w_hi(p1[p]) * wt[k1][1] +
                             r4d_bf16w_hi(p2[p]) * wt[k1][2] + r4d_bf16w_hi(p3[p]) * wt[k1][3];
            float y0 = r4d_pc_silu(a0);
            float y1 = r4d_pc_silu(a1);
            if constexpr (HAS_RESID) {
                y0 += r4d_bf16w_lo(rv_arr[p]);
                y1 += r4d_bf16w_hi(rv_arr[p]);
            }
            out[p] = (uint32_t)f32_to_bf16(y0) | ((uint32_t)f32_to_bf16(y1) << 16);
        }
        *(uint4*)(yc + (size_t)t * yld) = make_uint4(out[0], out[1], out[2], out[3]);
        s0 = s1; s1 = s2; s2 = s3;
    }

    if (!dst || blockIdx.y != 0) return;
    const bool cs_vec_tok =
        cs_tok == 1 && (((uintptr_t)dst & 3u) == 0u) && ((cs_ch & 1LL) == 0LL);
    if (nacc) {
        if (cs_vec_ch && (!hc || hc_vec_ch)) {
            const uint4 keep0 = hc ? *(const uint4*)(hc + (size_t)cs_tok)
                                   : make_uint4(0u, 0u, 0u, 0u);
            const uint4 keep1 = hc ? *(const uint4*)(hc + 2u * (size_t)cs_tok)
                                   : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(dst + 0u) = keep0;
            *(uint4*)(dst + (size_t)cs_tok) = keep1;
            for (int32_t t = 0; t < slen && 2LL + t < state_len; ++t)
                *(uint4*)(dst + (size_t)(2 + t) * (size_t)cs_tok) =
                    *(const uint4*)(xc + (size_t)t * xld);
            return;
        }
        uint16_t keep[8][2];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            keep[k][0] = hc ? hc[(size_t)k * (size_t)cs_ch + 1u * (size_t)cs_tok] : (uint16_t)0;
            keep[k][1] = hc ? hc[(size_t)k * (size_t)cs_ch + 2u * (size_t)cs_tok] : (uint16_t)0;
        }
        if (cs_vec_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t pk = (uint32_t)keep[k][0] | ((uint32_t)keep[k][1] << 16);
                *(uint32_t*)(dst + (size_t)k * (size_t)cs_ch) = pk;
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst[(size_t)k * (size_t)cs_ch + 0u] = keep[k][0];
                dst[(size_t)k * (size_t)cs_ch + (size_t)cs_tok] = keep[k][1];
            }
        }
        for (int32_t t = 0; t < slen && 2LL + t < state_len; ++t) {
            const uint4 xv = *(const uint4*)(xc + (size_t)t * xld);
            const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                dst[(size_t)(2 * p) * (size_t)cs_ch + (size_t)(2 + t) * (size_t)cs_tok] =
                    (uint16_t)(xw[p] & 0xffffu);
                dst[(size_t)(2 * p + 1) * (size_t)cs_ch + (size_t)(2 + t) * (size_t)cs_tok] =
                    (uint16_t)(xw[p] >> 16);
            }
        }
        return;
    }
    const uint4 k0v = ld_hist(slen - 3);
    const uint4 k1v = ld_hist(slen - 2);
    const uint4 k2v = ld_hist(slen - 1);
    if (cs_vec_ch) {
        *(uint4*)(dst + 0u * (size_t)cs_tok) = k0v;
        *(uint4*)(dst + 1u * (size_t)cs_tok) = k1v;
        *(uint4*)(dst + 2u * (size_t)cs_tok) = k2v;
        return;
    }
    const uint32_t kv0[4] = { k0v.x, k0v.y, k0v.z, k0v.w };
    const uint32_t kv1[4] = { k1v.x, k1v.y, k1v.z, k1v.w };
    const uint32_t kv2[4] = { k2v.x, k2v.y, k2v.z, k2v.w };
    if (cs_vec_tok) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t a0 = (kv0[p] & 0xffffu) | ((kv1[p] & 0xffffu) << 16);
            const uint32_t a1 = (kv0[p] >> 16) | (kv1[p] & 0xffff0000u);
            *(uint32_t*)(dst + (size_t)(2 * p) * (size_t)cs_ch) = a0;
            *(uint32_t*)(dst + (size_t)(2 * p + 1) * (size_t)cs_ch) = a1;
            dst[(size_t)(2 * p) * (size_t)cs_ch + 2u] = (uint16_t)(kv2[p] & 0xffffu);
            dst[(size_t)(2 * p + 1) * (size_t)cs_ch + 2u] = (uint16_t)(kv2[p] >> 16);
        }
        return;
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        dst[(size_t)(2 * p) * (size_t)cs_ch + 0u * (size_t)cs_tok] = (uint16_t)(kv0[p] & 0xffffu);
        dst[(size_t)(2 * p + 1) * (size_t)cs_ch + 0u * (size_t)cs_tok] = (uint16_t)(kv0[p] >> 16);
        dst[(size_t)(2 * p) * (size_t)cs_ch + 1u * (size_t)cs_tok] = (uint16_t)(kv1[p] & 0xffffu);
        dst[(size_t)(2 * p + 1) * (size_t)cs_ch + 1u * (size_t)cs_tok] = (uint16_t)(kv1[p] >> 16);
        dst[(size_t)(2 * p) * (size_t)cs_ch + 2u * (size_t)cs_tok] = (uint16_t)(kv2[p] & 0xffffu);
        dst[(size_t)(2 * p + 1) * (size_t)cs_ch + 2u * (size_t)cs_tok] = (uint16_t)(kv2[p] >> 16);
    }
}

__device__ __forceinline__ void r4d_ple_conv_w4_scalar_body(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ cs, const int32_t* __restrict__ cu,
    const uint16_t* __restrict__ resid, const int32_t* __restrict__ sidx,
    const int32_t* __restrict__ hini, const int32_t* __restrict__ nacc,
    uint16_t* __restrict__ y, uint32_t n, uint32_t xld, uint32_t rld, uint32_t yld, uint32_t wld,
    long long cs_slot, long long cs_ch, long long cs_tok, long long state_len) {
    const uint32_t c = blockIdx.x * kR4dPcScalarThr + threadIdx.x;
    if (c >= n) return;
    const uint32_t s = blockIdx.z;
    const int32_t bos = cu[s];
    const int32_t slen = cu[s + 1] - bos;
    if (slen <= 0) return;
    const int32_t t0 = (int32_t)(blockIdx.y * (uint32_t)kR4dPcBT);
    if (t0 >= slen) return;
    const int32_t t1 = min(t0 + kR4dPcBT, slen);
    const int32_t slot = sidx ? sidx[s] : (int32_t)s;
    if (slot < 0) return;
    const bool warm = cs && (!hini || hini[s] != 0);
    const long long off = nacc ? (long long)nacc[s] - 1 : 0;

    float wt[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wt[j] = bf16_to_f32(w[(size_t)c * wld + (size_t)j]);
    const uint16_t* __restrict__ xc = x + (size_t)bos * xld + c;
    const uint16_t* __restrict__ rc = resid ? resid + (size_t)bos * rld + c : nullptr;
    uint16_t* __restrict__ dst = cs ? cs + (size_t)slot * cs_slot + (size_t)c * cs_ch : nullptr;
    const uint16_t* __restrict__ hc = warm ? dst + off * cs_tok : nullptr;
    uint16_t* __restrict__ yc = y + (size_t)bos * yld + c;

    for (int32_t t = t0; t < t1; ++t) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int32_t src = t - 3 + j;
            const float v = src >= 0 ? bf16_to_f32(xc[(size_t)src * xld])
                                     : (hc ? bf16_to_f32(hc[(size_t)(src + 3) * (size_t)cs_tok]) : 0.0f);
            acc += v * wt[j];
        }
        const float r = rc ? bf16_to_f32(rc[(size_t)t * rld]) : 0.0f;
        yc[(size_t)t * yld] = f32_to_bf16(r + r4d_pc_silu(acc));
    }
    if (!dst || blockIdx.y != 0) return;
    if (nacc) {
        const uint16_t k0 = hc ? hc[1u * (size_t)cs_tok] : (uint16_t)0;
        const uint16_t k1 = hc ? hc[2u * (size_t)cs_tok] : (uint16_t)0;
        dst[0] = k0;
        dst[(size_t)cs_tok] = k1;
        for (int32_t t = 0; t < slen && 2LL + t < state_len; ++t)
            dst[(size_t)(2 + t) * (size_t)cs_tok] = xc[(size_t)t * xld];
        return;
    }
    uint16_t keep[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int32_t src = slen - 3 + i;
        keep[i] = src >= 0 ? xc[(size_t)src * xld]
                           : (hc ? hc[(size_t)(src + 3) * (size_t)cs_tok] : (uint16_t)0);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) dst[(size_t)i * (size_t)cs_tok] = keep[i];
}

template <bool HAS_RESID, typename Chain>
__global__ __launch_bounds__(kR4dPcW4Thr) void r4d_ple_conv_w4_vec8_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ cs, const int32_t* __restrict__ cu,
    const uint16_t* __restrict__ resid, const int32_t* __restrict__ sidx,
    const int32_t* __restrict__ hini, const int32_t* __restrict__ nacc,
    uint16_t* __restrict__ y, uint32_t n, uint32_t xld, uint32_t rld, uint32_t yld, uint32_t wld,
    long long cs_slot, long long cs_ch, long long cs_tok, long long state_len) {
    if constexpr (Chain::on) r4d_chain_wait();
    r4d_ple_conv_w4_vec8_body<HAS_RESID>(x, w, cs, cu, resid, sidx, hini, nacc, y, n, xld, rld, yld,
                                         wld, cs_slot, cs_ch, cs_tok, state_len);
    if constexpr (Chain::on) r4d_chain_done();
}

template <typename Chain>
__global__ __launch_bounds__(kR4dPcScalarThr) void r4d_ple_conv_w4_scalar_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ cs, const int32_t* __restrict__ cu,
    const uint16_t* __restrict__ resid, const int32_t* __restrict__ sidx,
    const int32_t* __restrict__ hini, const int32_t* __restrict__ nacc,
    uint16_t* __restrict__ y, uint32_t n, uint32_t xld, uint32_t rld, uint32_t yld, uint32_t wld,
    long long cs_slot, long long cs_ch, long long cs_tok, long long state_len) {
    if constexpr (Chain::on) r4d_chain_wait();
    r4d_ple_conv_w4_scalar_body(x, w, cs, cu, resid, sidx, hini, nacc, y, n, xld, rld, yld, wld,
                                cs_slot, cs_ch, cs_tok, state_len);
    if constexpr (Chain::on) r4d_chain_done();
}

/* ================================================================== native gfx1201 gdn_gated_rmsnorm
 * & fused gdn_gated_rmsnorm_had_quant_i8g (channels=128, act=silu|sigmoid, group=128|256, r4dchain). */
constexpr int kR4dGnD = 128;
constexpr int kR4dGnNw = 8;

__device__ __forceinline__ float r4d_gn_act(float z, int kind) {
    const float s = 1.0f / (1.0f + __expf(-z));
    return kind ? s : z * s;
}

template <int ACT, typename Chain>
__global__ __launch_bounds__(kR4dGnNw * 32) void r4d_gdn_gated_rmsnorm_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ z, const float* __restrict__ w,
    uint16_t* __restrict__ o, long rows, long xrow, long zrow, long orow, long zheads, long ztok,
    float eps) {
    if constexpr (Chain::on) r4d_chain_wait_vec();
    const int lane = (int)(threadIdx.x & 31), warp = (int)(threadIdx.x >> 5);
    const long r = (long)blockIdx.x * kR4dGnNw + warp;
    if (r < rows) {
        const int d0 = lane * 4;
        const long zoff = zheads > 0 ? (r / zheads) * ztok + (r % zheads) * zrow : r * zrow;
        const uint2 xv = *(const uint2*)(x + r * xrow + d0);
        const float v[4] = { r4d_bf16w_lo(xv.x), r4d_bf16w_hi(xv.x), r4d_bf16w_lo(xv.y),
                             r4d_bf16w_hi(xv.y) };
        float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        ss = r4d_wave_sum(ss);
        const float scale = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const uint2 zv = *(const uint2*)(z + zoff + d0);
        const float zz[4] = { r4d_bf16w_lo(zv.x), r4d_bf16w_hi(zv.x), r4d_bf16w_lo(zv.y),
                              r4d_bf16w_hi(zv.y) };
        const float4 ww = *(const float4*)(w + d0);
        const uint32_t o0 = (uint32_t)f32_to_bf16(v[0] * scale * ww.x * r4d_gn_act(zz[0], ACT)) |
                            ((uint32_t)f32_to_bf16(v[1] * scale * ww.y * r4d_gn_act(zz[1], ACT)) << 16);
        const uint32_t o1 = (uint32_t)f32_to_bf16(v[2] * scale * ww.z * r4d_gn_act(zz[2], ACT)) |
                            ((uint32_t)f32_to_bf16(v[3] * scale * ww.w * r4d_gn_act(zz[3], ACT)) << 16);
        *(uint2*)(o + r * orow + d0) = make_uint2(o0, o1);
    }
    if constexpr (Chain::on) r4d_chain_done();
}

/* Fused gdn_gated_rmsnorm (channels=128) + had_quant_act_i8g (group=128 or IQ8R group=256).
 * One block per token row; 8 Wave32 waves, each owning SUB (=1 or 2) consecutive 128-ch heads.
 * Rounds gated RMSNorm output to bf16 before FWHT128 so output codes/scales are byte-identical to
 * gdn_gated_rmsnorm followed by had_quant_act_i8g / had_quant_act_iq8r. Zero LDS, zero spills. */
template <int ACT, uint32_t SUB, typename Chain>
__global__ __launch_bounds__(256) void r4d_gdn_gated_rmsnorm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ z, const float* __restrict__ w,
    int8_t* __restrict__ q, float* __restrict__ s, uint32_t K, uint32_t nkb, uint32_t x_ld,
    uint32_t z_ld, uint32_t q_ld, uint32_t s_ld, float eps) {
    if constexpr (Chain::on) r4d_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    const size_t xrow = (size_t)row * x_ld;
    const size_t zrow = (size_t)row * z_ld;
    const size_t qrow = (size_t)row * q_ld;
    const float4 ww = *(const float4*)(w + lane * 4u);
    const float wv[4] = { ww.x, ww.y, ww.z, ww.w };

    for (uint32_t kb = wave; kb < nkb; kb += 8u) {
        float v[SUB][4];
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t c0 = (kb * SUB + h) * 128u + lane * 4u;
            const uint2 xv = *(const uint2*)(x + xrow + c0);
            const uint2 zv = *(const uint2*)(z + zrow + c0);
            float xf[4] = { r4d_bf16w_lo(xv.x), r4d_bf16w_hi(xv.x), r4d_bf16w_lo(xv.y),
                            r4d_bf16w_hi(xv.y) };
            float ss = xf[0] * xf[0] + xf[1] * xf[1] + xf[2] * xf[2] + xf[3] * xf[3];
            ss = r4d_wave_sum(ss);
            const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
            const float zf[4] = { r4d_bf16w_lo(zv.x), r4d_bf16w_hi(zv.x), r4d_bf16w_lo(zv.y),
                                  r4d_bf16w_hi(zv.y) };
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v[h][j] = bf16_to_f32(f32_to_bf16(xf[j] * inv * wv[j] * r4d_gn_act(zf[j], ACT)));
            r4d_fwht_wave<128>(v[h], (int)lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[h][j]));
        }
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0u) s[(size_t)row * s_ld + kb] = sc;
        const float inv_sc = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t c0 = (kb * SUB + h) * 128u + lane * 4u;
            uint32_t b = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = (int)rintf(fminf(fmaxf(v[h][j] * inv_sc, -127.0f), 127.0f));
                b |= ((uint32_t)c & 0xffu) << (8 * j);
            }
            if (c0 < K) *(uint32_t*)(q + qrow + c0) = b;
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
}

static inline long long gn_row_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] == width) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : width;
    }
    return r4d_contig(t) ? width : -1;
}

}  /* namespace */

extern "C" int r4d_rad_kda_update(const RadArgs* a, RadStream stream) {
    return kda_launch(a, stream);
}

extern "C" int r4d_rad_ple_conv_bf16(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* w = r4d_opt(a, 1);
    const RadTensor* cs = r4d_opt(a, 2);
    const RadTensor* cu = r4d_opt(a, 3);
    const RadTensor* resid = r4d_opt(a, 4);
    const RadTensor* cidx = r4d_opt(a, 5);
    const RadTensor* hini = r4d_opt(a, 6);
    const RadTensor* nacc = r4d_opt(a, 7);
    const RadTensor* y = r4d_opt(a, 8);
    if (!x || !w || !cu || !y) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16 ||
        cu->dtype != RAD_I32 || (cs && cs->dtype != RAD_BF16) ||
        (resid && resid->dtype != RAD_BF16) || (cidx && cidx->dtype != RAD_I32) ||
        (hini && hini->dtype != RAD_I32) || (nacc && nacc->dtype != RAD_I32))
        return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", 0);
    const long long wid = r4d_geti_or(a, "width", 0);
    const long long dil = r4d_geti_or(a, "dilation", 1);
    if (n <= 0 || wid != 4 || dil != 1) return RAD_E_UNSUPPORTED;
    long long T = 0, ty = 0, tr = 0, wrows = 0;
    const long long xld = r4d_rows_pitch(x, n, &T);
    const long long yld = r4d_rows_pitch(y, n, &ty);
    const long long rld = resid ? r4d_rows_pitch(resid, n, &tr) : 0;
    const long long wld = r4d_rows_pitch(w, wid, &wrows);
    if (xld < 0 || yld < 0 || wld < 0 || (resid && rld < 0)) return RAD_E_STRIDE;
    if (T <= 0 || ty != T || (resid && tr != T) || wrows < n) return RAD_E_SHAPE;
    const long long N = r4d_numel(cu) - 1;
    if (N <= 0 || !r4d_contig(cu)) return RAD_E_SHAPE;
    long long cs_slot = 0, cs_ch = 0, cs_tok = 0, state_len = 0;
    const bool have_cs = cs && cs->data;
    if (have_cs) {
        if (cs->rank != 3 || cs->shape[1] < n || cs->shape[2] < 3) return RAD_E_SHAPE;
        cs_slot = cs->stride[0];
        cs_ch = cs->stride[1];
        cs_tok = cs->stride[2];
        state_len = cs->shape[2];
    }
    const uint32_t tb = (uint32_t)((T + kR4dPcBT - 1) / kR4dPcBT);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && T <= 64;
    const bool vec8 = (n % 8) == 0 && !((uintptr_t)x->data & 15u) && (xld % 8) == 0 &&
                      !((uintptr_t)y->data & 15u) && (yld % 8) == 0 &&
                      (!resid || (!((uintptr_t)resid->data & 15u) && (rld % 8) == 0));
    const auto* xp = (const uint16_t*)x->data;
    const auto* wp = (const uint16_t*)w->data;
    auto* csp = have_cs ? (uint16_t*)cs->data : nullptr;
    const auto* cup = (const int32_t*)cu->data;
    const auto* rp = resid ? (const uint16_t*)resid->data : nullptr;
    const auto* cidxp = cidx ? (const int32_t*)cidx->data : nullptr;
    const auto* hinip = hini ? (const int32_t*)hini->data : nullptr;
    const auto* naccp = nacc ? (const int32_t*)nacc->data : nullptr;
    auto* yp = (uint16_t*)y->data;
    if (vec8) {
        const uint32_t wcb = (uint32_t)(((n / 8) + kR4dPcW4Thr - 1) / kR4dPcW4Thr);
        auto emit = [&](auto hr, auto ch) {
            return R4D_EMIT(stream, (r4d_ple_conv_w4_vec8_kernel<decltype(hr)::value, decltype(ch)>),
                            dim3(wcb, tb, (uint32_t)N), dim3(kR4dPcW4Thr), 0, xp, wp, csp, cup, rp,
                            cidxp, hinip, naccp, yp, (uint32_t)n, (uint32_t)xld, (uint32_t)rld,
                            (uint32_t)yld, (uint32_t)wld, cs_slot, cs_ch, cs_tok, state_len);
        };
        if (resid)
            return chain ? emit(std::true_type{}, r4dchain{}) : emit(std::true_type{}, R4dUnchained{});
        return chain ? emit(std::false_type{}, r4dchain{}) : emit(std::false_type{}, R4dUnchained{});
    }
    const uint32_t cb = (uint32_t)((n + kR4dPcScalarThr - 1) / kR4dPcScalarThr);
    if (chain)
        return R4D_EMIT(stream, (r4d_ple_conv_w4_scalar_kernel<r4dchain>),
                        dim3(cb, tb, (uint32_t)N), dim3(kR4dPcScalarThr), 0, xp, wp, csp, cup, rp,
                        cidxp, hinip, naccp, yp, (uint32_t)n, (uint32_t)xld, (uint32_t)rld,
                        (uint32_t)yld, (uint32_t)wld, cs_slot, cs_ch, cs_tok, state_len);
    return R4D_EMIT(stream, (r4d_ple_conv_w4_scalar_kernel<R4dUnchained>),
                    dim3(cb, tb, (uint32_t)N), dim3(kR4dPcScalarThr), 0, xp, wp, csp, cup, rp,
                    cidxp, hinip, naccp, yp, (uint32_t)n, (uint32_t)xld, (uint32_t)rld,
                    (uint32_t)yld, (uint32_t)wld, cs_slot, cs_ch, cs_tok, state_len);
}

extern "C" int r4d_rad_gdn_gated_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* z = r4d_opt(a, 1);
    const RadTensor* w = r4d_opt(a, 2);
    const RadTensor* o = r4d_opt(a, 3);
    if (!x || !z || !w || !o) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || z->dtype != RAD_BF16 || o->dtype != RAD_BF16 || w->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (x->rank < 2 || z->rank < 2 || o->rank < 2 || !r4d_contig(w)) return RAD_E_SHAPE;
    const long long width = r4d_geti_or(a, "channels", x->shape[x->rank - 1]);
    if (width != kR4dGnD || r4d_numel(w) != width || r4d_numel(x) % width) return RAD_E_SHAPE;
    const long long rows = r4d_numel(x) / width;
    if (rows <= 0 || r4d_numel(z) < rows * width || r4d_numel(o) < rows * width) return RAD_E_SHAPE;
    const long long xrow = gn_row_pitch(x, width), orow = gn_row_pitch(o, width);
    if (xrow < 0 || orow < 0) return RAD_E_STRIDE;
    long long zrow = gn_row_pitch(z, width), zheads = 0, ztok = 0;
    if (zrow < 0 && z->rank == 2 && z->stride[1] == 1 && z->shape[1] % width == 0) {
        zheads = z->shape[1] / width;
        ztok = z->stride[0];
        zrow = width;
        if (zheads <= 0 || rows % zheads) return RAD_E_SHAPE;
        if (x->rank >= 3 && x->shape[x->rank - 2] != zheads) return RAD_E_SHAPE;
    }
    if (zrow < 0) return RAD_E_STRIDE;
    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    const char* acts = r4d_gets(a, "act");
    const int act = acts && !std::strcmp(acts, "sigmoid") ? 1
                  : acts && !std::strcmp(acts, "silu")    ? 0
                                                          : -1;
    if (act < 0) return RAD_E_INVAL;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && rows <= 1024;
    const dim3 grid((unsigned)((rows + kR4dGnNw - 1) / kR4dGnNw));
    const dim3 blk((unsigned)(kR4dGnNw * 32));
    auto emit = [&](auto act_c, auto ch) {
        return R4D_EMIT(stream, (r4d_gdn_gated_rmsnorm_kernel<decltype(act_c)::value, decltype(ch)>),
                        grid, blk, 0, (const uint16_t*)x->data, (const uint16_t*)z->data,
                        (const float*)w->data, (uint16_t*)o->data, (long)rows, (long)xrow,
                        (long)zrow, (long)orow, (long)zheads, (long)ztok, eps);
    };
    if (act == 1)
        return chain ? emit(std::integral_constant<int, 1>{}, r4dchain{})
                     : emit(std::integral_constant<int, 1>{}, R4dUnchained{});
    return chain ? emit(std::integral_constant<int, 0>{}, r4dchain{})
                 : emit(std::integral_constant<int, 0>{}, R4dUnchained{});
}

extern "C" int r4d_rad_gdn_gated_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* z = r4d_opt(a, 1);
    const RadTensor* w = r4d_opt(a, 2);
    const RadTensor* q = r4d_opt(a, 3);
    const RadTensor* sc = r4d_opt(a, 4);
    if (!x || !z || !w || !q || !sc) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || z->dtype != RAD_BF16 || w->dtype != RAD_F32 ||
        q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return RAD_E_DTYPE;
    const long long ch = r4d_geti_or(a, "channels", kR4dGnD);
    const long long grp = r4d_geti_or(a, "group", 128);
    if (ch != kR4dGnD || (grp != 128 && grp != 256) || !r4d_contig(w) || r4d_numel(w) != ch)
        return RAD_E_SHAPE;
    if (q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    const long long M = q->shape[0], K = q->shape[1];
    if (M <= 0 || K <= 0 || (K % grp) != 0) return RAD_E_SHAPE;
    const long long nkb = K / grp;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    long long mx = 0, mz = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &mx);
    const long long z_ld = r4d_rows_pitch(z, K, &mz);
    if (x_ld < 0 || z_ld < 0 || mx != M || mz != M) return RAD_E_SHAPE;
    if (q->stride[1] != 1 || q->stride[0] < K || sc->stride[1] != 1 || sc->stride[0] < nkb)
        return RAD_E_STRIDE;
    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    const char* acts = r4d_gets(a, "act");
    const int act = acts && !std::strcmp(acts, "sigmoid") ? 1
                  : acts && !std::strcmp(acts, "silu")    ? 0
                                                          : -1;
    if (act < 0) return RAD_E_INVAL;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const dim3 grid((unsigned)M), blk(256u);
    auto emit = [&](auto act_c, auto sub_c, auto ch_t) {
        return R4D_EMIT(stream,
                        (r4d_gdn_gated_rmsnorm_had_quant_i8g_kernel<
                            decltype(act_c)::value, decltype(sub_c)::value, decltype(ch_t)>),
                        grid, blk, 0, (const uint16_t*)x->data, (const uint16_t*)z->data,
                        (const float*)w->data, (int8_t*)q->data, (float*)sc->data, (uint32_t)K,
                        (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)z_ld, (uint32_t)q->stride[0],
                        (uint32_t)sc->stride[0], eps);
    };
    if (grp == 256) {
        if (act == 1)
            return chain ? emit(std::integral_constant<int, 1>{}, std::integral_constant<uint32_t, 2>{}, r4dchain{})
                         : emit(std::integral_constant<int, 1>{}, std::integral_constant<uint32_t, 2>{}, R4dUnchained{});
        return chain ? emit(std::integral_constant<int, 0>{}, std::integral_constant<uint32_t, 2>{}, r4dchain{})
                     : emit(std::integral_constant<int, 0>{}, std::integral_constant<uint32_t, 2>{}, R4dUnchained{});
    }
    if (act == 1)
        return chain ? emit(std::integral_constant<int, 1>{}, std::integral_constant<uint32_t, 1>{}, r4dchain{})
                     : emit(std::integral_constant<int, 1>{}, std::integral_constant<uint32_t, 1>{}, R4dUnchained{});
    return chain ? emit(std::integral_constant<int, 0>{}, std::integral_constant<uint32_t, 1>{}, r4dchain{})
                 : emit(std::integral_constant<int, 0>{}, std::integral_constant<uint32_t, 1>{}, R4dUnchained{});
}
