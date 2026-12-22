// r4d_gemm_bf16_nt_m16.hip -- skinny BF16 weight-preload GEMM for M <= 16, N == 512, K % 64 == 0,
// forwarding all other shapes to r4d_rad_gemm_bf16_m64.
//
// Targets the MoE router gate (e.g. Ling-3.2: M=2..16, N=512, K=4096): 32 blocks (one 16-col N tile
// per block), SK = 8/4/2/1 waves per block along K, software-prefetched 64-K (128B cache-line)
// BF16 weight + activation fragments into registers overlapping 4 WMMAs per chunk, zero LDS inside
// the K loop, and a single conflict-free LDS split-K reduction.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <type_traits>

extern "C" int r4d_rad_gemm_bf16_m64(const RadArgs*, RadStream);

namespace {

constexpr int kM16Wave = 32;
typedef __attribute__((address_space(1))) const unsigned long long* r4d_m16_gu2;

__device__ __forceinline__ v8bf m16_fragU(r4d_m16_gu2 p, int u) {
    union { unsigned long long w[2]; v8bf f; } x;
    x.w[0] = p[4 * u];
    x.w[1] = p[4 * u + 2];
    return x.f;
}

template <int SK, class CH, typename CT>
__global__ __launch_bounds__(SK * kM16Wave) void r4d_gemm_bf16_m16_preload_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    CT* __restrict__ C, int M, int K, int LDA, int LDC) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    __shared__ float red[SK > 1 ? SK * 256 : 1];
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n0 = (int)blockIdx.x * 16;
    const int Ks = K / SK;
    const int nchunks = Ks / 64;
    const int kbase = wave * Ks;

    const unsigned woff = rowGo((unsigned)K, n0, 511, lane) + (unsigned)kbase;
    const unsigned aoff = rowGo((unsigned)LDA, 0, M - 1, lane) + (unsigned)kbase;
    r4d_m16_gu2 pw = (r4d_m16_gu2)(const unsigned long long*)(W + woff);
    r4d_m16_gu2 pa = (r4d_m16_gu2)(const unsigned long long*)(A + aoff);

    v8f acc = (v8f)(0.f);
    v8bf b_cur[4], a_cur[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) b_cur[u] = m16_fragU(pw, u);
#pragma unroll
    for (int u = 0; u < 4; ++u) a_cur[u] = m16_fragU(pa, u);

    for (int c = 0; c < nchunks; ++c) {
        v8bf b_nxt[4], a_nxt[4];
        if (c + 1 < nchunks) {
            const r4d_m16_gu2 pw_n = pw + 16;
            const r4d_m16_gu2 pa_n = pa + 16;
#pragma unroll
            for (int u = 0; u < 4; ++u) b_nxt[u] = m16_fragU(pw_n, u);
#pragma unroll
            for (int u = 0; u < 4; ++u) a_nxt[u] = m16_fragU(pa_n, u);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) acc = mma(a_cur[u], b_cur[u], acc);
        if (c + 1 < nchunks) {
            pw += 16;
            pa += 16;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                b_cur[u] = b_nxt[u];
                a_cur[u] = a_nxt[u];
            }
        }
    }

    if constexpr (SK == 1) {
        const int n = n0 + (lane & 15);
        const int mb = 8 * (lane >> 4);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = mb + e;
            if (m < M && n < 512) {
                if constexpr (std::is_same<CT, float>::value) C[(size_t)m * LDC + n] = acc[e];
                else C[(size_t)m * LDC + n] = (__hip_bfloat16)acc[e];
            }
        }
    } else {
        const int slot = wave * 256;
#pragma unroll
        for (int e = 0; e < 8; ++e) red[slot + e * kM16Wave + lane] = acc[e];
        lds_barrier();
        for (int off = tid; off < 256; off += SK * kM16Wave) {
            float v = 0.f;
#pragma unroll
            for (int s = 0; s < SK; ++s) v += red[s * 256 + off];
            const int l = off & 31;
            const int n = n0 + (l & 15);
            const int m = 8 * (l >> 4) + (off >> 5);
            if (m < M && n < 512) {
                if constexpr (std::is_same<CT, float>::value) C[(size_t)m * LDC + n] = v;
                else C[(size_t)m * LDC + n] = (__hip_bfloat16)v;
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

// Skinny BF16->BF16 M<=16 row stays byte-identical to gemm_bf16_nt_m64 (router_gemm_topk_scatter
// asserts byte-identical logits against unfused m64).
extern "C" int r4d_rad_gemm_bf16_m16(const RadArgs* a, RadStream s) {
    return r4d_rad_gemm_bf16_m64(a, s);
}

// Skinny BF16->F32 weight-preload GEMM for gemm_nt_f32 (w_dtype=bf16, 2 <= M <= 16, N == 512,
// K % 64 == 0) targeting MoE router projection (e.g. Ling-3.2 MTP verify T=4).
extern "C" int r4d_rad_gemm_nt_f32_bf16_m16(const RadArgs* a, RadStream s) {
    GemmOps g;
    const int rc = gemm_ops(a, &g, 0, 0, /*pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.a->dtype != RAD_BF16 || g.b->dtype != RAD_BF16 || g.y->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (g.M < 2 || g.M > 16 || g.N != 512 || g.K < 64 || (g.K % 64) != 0 ||
        (long long)g.N * g.K >= (1LL << 32))
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(g.b) || (g.lda % 8) != 0 || g.ldc < g.N || g.ldc > INT32_MAX)
        return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(g.a->data, 16) || !r4d_aligned(g.b->data, 16) || !r4d_aligned(g.y->data, 4))
        return R4D_NO(RAD_E_ALIGN);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const int sk = (g.K % 512 == 0) ? 8 : (g.K % 256 == 0) ? 4 : (g.K % 128 == 0) ? 2 : 1;
    const dim3 grid(32u);
    auto Ap = (const unsigned short*)g.a->data;
    auto Wp = (const unsigned short*)g.b->data;
    auto Cp = (float*)g.y->data;
#define R4D_M16F_L(SK_, CH_)                                                                       \
    return R4D_EMIT(s, (r4d_gemm_bf16_m16_preload_kernel<SK_, CH_, float>), grid,                  \
                    dim3((unsigned)(SK_ * kM16Wave)), 0, Ap, Wp, Cp, (int)g.M, (int)g.K,           \
                    (int)g.lda, (int)g.ldc)
    if (chain) {
        if (sk == 8) R4D_M16F_L(8, r4dchain);
        if (sk == 4) R4D_M16F_L(4, r4dchain);
        if (sk == 2) R4D_M16F_L(2, r4dchain);
        R4D_M16F_L(1, r4dchain);
    }
    if (sk == 8) R4D_M16F_L(8, R4dUnchained);
    if (sk == 4) R4D_M16F_L(4, R4dUnchained);
    if (sk == 2) R4D_M16F_L(2, R4dUnchained);
    R4D_M16F_L(1, R4dUnchained);
#undef R4D_M16F_L
}
