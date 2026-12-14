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

#include <climits>
#include <cmath>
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
        const uint16_t u = NT ? __builtin_nontemporal_load(q) : *q;
        return (float)__builtin_bit_cast(_Float16, u);
    } else {
        const float* q = (const float*)p + i;
        return NT ? __builtin_nontemporal_load(q) : *q;
    }
}

template <int SDT, bool NT = false>
__device__ __forceinline__ void kda_set(void* p, long i, float v) {
    if constexpr (SDT) {
        uint16_t* q = (uint16_t*)p + i;
        const uint16_t u = __builtin_bit_cast(uint16_t, (_Float16)v);
        if constexpr (NT) __builtin_nontemporal_store(u, q);
        else              *q = u;
    } else {
        float* q = (float*)p + i;
        if constexpr (NT) __builtin_nontemporal_store(v, q);
        else              *q = v;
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
    if (init && !init[(long)seq * m.hs0]) {
#pragma unroll
        for (int d = 0; d < 4; ++d) kda_set<SDT, true>(state, sb + lane + d * 32, 0);
        return;
    }
    const float count = kda_get<SDT, false>(state, fb);
    const int na = accepted ? accepted[(long)seq * m.as0] : 1;
    if (!(count >= 0 && count <= 32) || count != floorf(count) || na < 1 || na > 32 ||
        (count > 0 && na > count))
        return;
    float s[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) s[d] = kda_get<SDT, true>(state, sb + lane + d * 32);
    for (int t = 0; t < (count > 0 ? na : 0); ++t) {
        const int f = 1 + t * 385;
        float k[4], prediction = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int c = lane + d * 32;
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
#pragma unroll
    for (int d = 0; d < 4; ++d) kda_set<SDT, true>(state, sb + lane + d * 32, s[d]);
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
    float state[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int d = 0; d < 4; ++d)
            state[r][d] = initialized
                              ? kda_get<SDT, true>(j.state, initial + r * j.ss2 + lane + 32 * d)
                              : 0;
    const float gain = expf(j.alog[head]);
    float shift[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) shift[d] = j.bias[head * 128 + lane + 32 * d];
    const uint16_t* const qb = j.input[0] + (long)head * j.head[0] + lane;
    const uint16_t* const kb = j.input[1] + (long)head * j.head[1] + lane;
    const uint16_t* const vb = j.input[2] + (long)head * j.head[2] + e0;
    const uint16_t* const gb = j.input[3] + (long)head * j.head[3] + lane;
    const uint16_t* const bb = j.input[4] + (long)head * j.head[4];
    struct Token {
        uint32_t q[4], k[4], g[4], beta, value[R];
    };
    auto fetch = [&](int t, Token& o) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            o.q[d] = ldg_u16(qb + (long)t * j.row[0] + 32 * d);
            o.k[d] = ldg_u16(kb + (long)t * j.row[1] + 32 * d);
            o.g[d] = ldg_u16(gb + (long)t * j.row[3] + 32 * d);
        }
        o.beta = ldg_u16(bb + (long)t * j.row[4]);
#pragma unroll
        for (int r = 0; r < R; ++r) o.value[r] = ldg_u16(vb + (long)t * j.row[2] + r);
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
            decay[d] = expf(j.lower / (1.0f + expf(-gain * (raw + shift[d]))));
        }
        const float qi = j.scale * rsqrtf(r4d_wave_sum(sq) + j.eps),
                    ki = rsqrtf(r4d_wave_sum(sk) + j.eps);
        const float b = 1.0f / (1.0f + expf(-bf16w_lo(cur.beta)));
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
        if (j.anchor && j.verify) {
            const int f = 1 + (t - begin) * 385;
            if (e0 == 0) {
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const int c = lane + 32 * d;
                    kda_set<SDT, false>(j.state, factor_offset(fb, f + c, j.ss2), kv[d]);
                    kda_set<SDT, false>(j.state, factor_offset(fb, f + 256 + c, j.ss2), decay[d]);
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
                        kda_set<SDT, false>(j.state, factor_offset(fb, vb0 + r, j.ss2), value[r]);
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
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int d = 0; d < 4; ++d)
                        kda_set<SDT, true>(j.state, target + r * j.ss2 + lane + 32 * d,
                                           state[r][d]);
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

}  /* namespace */

extern "C" int r4d_rad_kda_update(const RadArgs* a, RadStream stream) {
    return kda_launch(a, stream);
}
