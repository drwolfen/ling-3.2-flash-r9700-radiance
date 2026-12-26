/* cputail.cpp -- the CPU tail's host half: Ctx::ct_* and the worker pool. See cputail.h. */
#include "ctx.h"
#include "cputail_state.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "wtab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cpuid.h>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <x86intrin.h>   /* _mm_monitorx / _mm_mwaitx: clang declares them here, not in immintrin.h */
#include <linux/futex.h>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <unordered_map>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
extern "C" int rad_ct_wall_clock_khz(int) { return 100000; }
extern "C" int rad_ct_post_launch(int32_t*, int32_t*, int, int, void* const*, rad::CtPools,
                                  const int8_t*, const float*, int, int, int, int, int, int, int,
                                  int, int, rad::CtBox*, const uint32_t*, rad::CtCtl*, int, int,
                                  int, int, int, int, float, void*) {
    return -1;
}
extern "C" int rad_ct_merge_launch(rad::CtCtl*, const uint32_t*, const uint16_t*, uint16_t*, int,
                                   int, rad::CtStats*, const rad::CtBox*, float*,
                                   unsigned long long, int, void*) {
    return -1;
}
#endif

extern "C" void rad_dev_set_pinned_numa_override(int node);

namespace rad {

namespace {

constexpr int kGuChunk = 32;     /* gate_up weight rows an item */
constexpr int kDnChunk = 128;    /* down weight rows an item */
constexpr uint32_t kNapCycles = 20000;   /* MWAITX timer, TSC cycles (~4 us) */

int env_int(const char* k, int dflt) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : dflt;
}

/* Software prefetch mode for w4nl64 weight streams (RADIANCE_CPU_TAIL_PF):
 * 0 = off, 1 = NTA, 2 = T0 (default). */
inline int ct_pf_mode() {
    static const int m = env_int("RADIANCE_CPU_TAIL_PF", 2);
    return m;
}
inline void ct_prefetch_line(const void* p, int pf) {
    if (pf == 1) _mm_prefetch(static_cast<const char*>(p), _MM_HINT_NTA);
    else if (pf == 2) _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
}

bool ct_have_mwaitx() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid(0x80000001u, &a, &b, &c, &d) && ((c >> 29) & 1u);
    }();
    return have;
}
__attribute__((target("mwaitx"))) void ct_arm(const volatile void* line) {
    _mm_monitorx(const_cast<void*>(line), 0, 0);
}
__attribute__((target("mwaitx"))) void ct_nap() { _mm_mwaitx(2, 0, kNapCycles); }

/* Intel's form of the same nap (WAITPKG: Tremont, Alder Lake and later): UMONITOR on the line,
 * UMWAIT in C0.2 until a store there or the TSC deadline. */
bool ct_have_waitpkg() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((c >> 5) & 1u);
    }();
    return have;
}
__attribute__((target("waitpkg"))) void ct_arm_u(const volatile void* line) {
    _umonitor(const_cast<void*>(line));
}
__attribute__((target("waitpkg"))) void ct_nap_u() { (void)_umwait(0, __rdtsc() + kNapCycles); }

void futex_wait(std::atomic<uint32_t>* w, uint32_t v, long ms) {
    timespec ts{ ms / 1000, (ms % 1000) * 1000000L };
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAIT_PRIVATE, v, &ts, nullptr, 0);
}
void futex_wake_all(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* Waits until done() or *stop; spins a while, then naps with MWAITX on `line` (a store there wakes
 * it). Every ~1 ms of naps it asks idle(), which may block the thread on a futex (and must return
 * promptly once work can come); the handoff stays a spin while steps are in flight. */
template <class Done, class Idle>
bool ct_wait(const volatile void* line, Done done, Idle idle, const std::atomic<bool>& stop) {
    if (stop.load(std::memory_order_acquire)) return false;
    for (int i = 0; i < 4000; ++i) {
        if (done()) return true;
        _mm_pause();
    }
    if (stop.load(std::memory_order_acquire)) return false;
    const int nap = ct_have_mwaitx() ? 1 : ct_have_waitpkg() ? 2 : 0;
    for (uint32_t k = 1;; ++k) {
        if (nap) {
            if (nap == 1) ct_arm(line); else ct_arm_u(line);
            if (done()) return true;
            if (stop.load(std::memory_order_acquire)) return false;
            if (nap == 1) ct_nap(); else ct_nap_u();
        } else {
            _mm_pause();
        }
        if (done()) return true;
        if (stop.load(std::memory_order_acquire)) return false;
        if ((k & 255u) == 0) {
            idle();
            if (stop.load(std::memory_order_acquire)) return false;
            if (done()) return true;
        }
    }
}

inline float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

__attribute__((target("avx512f"))) void fwht128_quant_avx512f(const float* v_in, int8_t* q_out,
                                                              float* sc_out) {
    __m512 x[8];
    for (int k = 0; k < 8; ++k) x[k] = _mm512_loadu_ps(v_in + k * 16);
    /* Stages h=1, 2, 4, 8 inside each 16-lane ZMM register. */
    for (int k = 0; k < 8; ++k) {
        __m512 s = _mm512_permute_ps(x[k], 0xB1);
        x[k] = _mm512_mask_mov_ps(_mm512_add_ps(x[k], s), (__mmask16)0xAAAAu, _mm512_sub_ps(s, x[k]));
        s = _mm512_permute_ps(x[k], 0x4E);
        x[k] = _mm512_mask_mov_ps(_mm512_add_ps(x[k], s), (__mmask16)0xCCCCu, _mm512_sub_ps(s, x[k]));
        s = _mm512_shuffle_f32x4(x[k], x[k], 0xB1);
        x[k] = _mm512_mask_mov_ps(_mm512_add_ps(x[k], s), (__mmask16)0xF0F0u, _mm512_sub_ps(s, x[k]));
        s = _mm512_shuffle_f32x4(x[k], x[k], 0x4E);
        x[k] = _mm512_mask_mov_ps(_mm512_add_ps(x[k], s), (__mmask16)0xFF00u, _mm512_sub_ps(s, x[k]));
    }
    /* Stage h=16 */
    for (int k = 0; k < 8; k += 2) {
        const __m512 a = x[k], b = x[k + 1];
        x[k] = _mm512_add_ps(a, b);
        x[k + 1] = _mm512_sub_ps(a, b);
    }
    /* Stage h=32 */
    for (int g = 0; g < 8; g += 4) {
        for (int k = 0; k < 2; ++k) {
            const __m512 a = x[g + k], b = x[g + k + 2];
            x[g + k] = _mm512_add_ps(a, b);
            x[g + k + 2] = _mm512_sub_ps(a, b);
        }
    }
    /* Stage h=64 + absmax */
    const __m512i absmask = _mm512_set1_epi32(0x7fffffff);
    __m512 mx = _mm512_setzero_ps();
    for (int k = 0; k < 4; ++k) {
        const __m512 a = x[k], b = x[k + 4];
        x[k] = _mm512_add_ps(a, b);
        x[k + 4] = _mm512_sub_ps(a, b);
        mx = _mm512_max_ps(mx, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x[k]), absmask)));
        mx = _mm512_max_ps(mx, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x[k + 4]), absmask)));
    }
    const float amax = _mm512_reduce_max_ps(mx);
    const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f;
    *sc_out = sc;
    const __m512 inv = _mm512_set1_ps(1.0f / sc);
    const __m512 lo = _mm512_set1_ps(-127.f), hi = _mm512_set1_ps(127.f);
    for (int k = 0; k < 8; ++k) {
        const __m512 c = _mm512_min_ps(hi, _mm512_max_ps(lo, _mm512_mul_ps(x[k], inv)));
        const __m512i qi = _mm512_cvt_roundps_epi32(c, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i*)(q_out + k * 16), _mm512_cvtepi32_epi8(qi));
    }
}

/* Bit-exact match for rad_bf16_to_f32(rad_f32_to_bf16(f)) (round-to-nearest-even, quiet NaN). */
__attribute__((target("avx512f"))) inline __m512 bfr_avx512f(__m512 f) {
    const __m512i u = _mm512_castps_si512(f);
    const __m512i r = _mm512_add_epi32(
        _mm512_add_epi32(u, _mm512_set1_epi32(0x7fff)),
        _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)));
    const __m512i trunc = _mm512_and_si512(r, _mm512_set1_epi32((int)0xffff0000u));
    const __mmask16 is_nan = _mm512_cmpgt_epu32_mask(
        _mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff)),
        _mm512_set1_epi32(0x7f800000));
    const __m512i qnan = _mm512_or_si512(
        _mm512_and_si512(u, _mm512_set1_epi32((int)0xffff0000u)),
        _mm512_set1_epi32(0x00400000));
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(trunc, is_nan, qnan));
}

/* Fast 16-lane AVX-512F exp(x): Cody-Waite range reduction + degree-5 relative-minimax polynomial
 * on [-ln(2)/2, ln(2)/2] (max rel error ~7.5e-8). Lanes below -87.336544f flush to 0.f (normal
 * float32 range starts at 2^-126); lanes above 88.f clamp to 88.f (finite, no Inf/NaN). */
__attribute__((target("avx512f"))) inline __m512 expf_avx512f(__m512 x) {
    const __m512 lo_lim = _mm512_set1_ps(-88.0f);
    const __m512 hi_lim = _mm512_set1_ps(88.0f);
    const __mmask16 zero_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.336544f), _CMP_LT_OQ);
    const __m512 xc = _mm512_min_ps(hi_lim, _mm512_max_ps(lo_lim, x));

    const __m512 inv_ln2 = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi  = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo  = _mm512_set1_ps(1.428606765330187045e-6f);

    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(xc, inv_ln2),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i ki = _mm512_cvtps_epi32(kf);
    __m512 r = _mm512_fnmadd_ps(kf, ln2_hi, xc);
    r = _mm512_fnmadd_ps(kf, ln2_lo, r);

    __m512 p = _mm512_set1_ps(8.2976550803e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1915381992e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6667574729e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.9998894851e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(9.9999969199e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0000000717e+0f));

    const __m512 pow2k = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    return _mm512_maskz_mul_ps((__mmask16)~zero_mask, p, pow2k);
}

__attribute__((target("avx512f"))) inline void swiglu_128_avx512f(
    const float* gt_in, const float* up_in, bool swiglu_step, float swiglu_lim, float* v_out) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i sign_mask = _mm512_set1_epi32((int)0x80000000u);
    const __m512 lim = _mm512_set1_ps(swiglu_lim);
    const __m512 nlim = _mm512_set1_ps(-swiglu_lim);
    const bool clamp_pre = !swiglu_step && swiglu_lim > 0.0f;
    for (int i = 0; i < 128; i += 16) {
        __m512 gt = _mm512_loadu_ps(gt_in + i);
        __m512 uv = _mm512_loadu_ps(up_in + i);
        if (clamp_pre) {
            gt = _mm512_min_ps(gt, lim);
            uv = _mm512_min_ps(lim, _mm512_max_ps(nlim, uv));
        }
        const __m512 neg_gt = _mm512_castsi512_ps(
            _mm512_xor_si512(_mm512_castps_si512(gt), sign_mask));
        __m512 gv = _mm512_div_ps(gt, _mm512_add_ps(one, expf_avx512f(neg_gt)));
        if (swiglu_step) {
            gv = _mm512_min_ps(gv, lim);
            uv = _mm512_min_ps(lim, _mm512_max_ps(nlim, uv));
        }
        _mm512_storeu_ps(v_out + i, bfr_avx512f(_mm512_mul_ps(gv, uv)));
    }
}

/* Signed activation codes and per-lane 128*sum(a) bias for each 128-element block (n % 128 == 0).
 * Biasing weights to unsigned (w ^ 0x80) and subtracting this per-lane bias avoids int8_t(-128)
 * negation overflow when a < 0 and w == -128 (clamp=full). */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void prep_row(const int8_t* q, int n,
                                                                     int8_t* dst_q,
                                                                     int32_t* bias) {
    const __m512i z = _mm512_setzero_si512();
    const __m512i c128 = _mm512_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        const __m512i a0 = _mm512_loadu_si512((const void*)(q + i));
        const __m512i a1 = _mm512_loadu_si512((const void*)(q + i + 64));
        _mm512_storeu_si512((void*)(dst_q + i), a0);
        _mm512_storeu_si512((void*)(dst_q + i + 64), a1);
        __m512i bsum = _mm512_dpbusd_epi32(z, c128, a0);
        bsum = _mm512_dpbusd_epi32(bsum, c128, a1);
        _mm512_storeu_si512((void*)(bias + (i / 128) * 16), bsum);
    }
}

/* out[r] = sum over nb 128-blocks of dot(a_r, w) * asc_r[b >> ash] * wsc[b], for R rows. The int8
 * product uses unsigned-biased weights (w ^ 0x80) against signed a_r (VNNI u8 x s8) minus the
 * precomputed per-lane 128*sum(a_r), exact across the full [-128, 127] x [-128, 127] range. */
template <int R>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void dot_rows(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    const __m512i c80 = _mm512_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        const __m512i w0 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128)), c80);
        const __m512i w1 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128 + 64)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            const __m512i a0 = _mm512_loadu_si512((const void*)(aq[r] + b * 128));
            const __m512i a1 = _mm512_loadu_si512((const void*)(aq[r] + b * 128 + 64));
            const __m512i bs = _mm512_loadu_si512((const void*)(abias[r] + b * 16));
            __m512i acc = _mm512_dpbusd_epi32(z, w0, a0);
            acc = _mm512_dpbusd_epi32(acc, w1, a1);
            acc = _mm512_sub_epi32(acc, bs);
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
}

/* dot_rows over any number of rows, four at a time. */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void dot_any(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The same three on AVX-VNNI (VEX-encoded VPDPBUSD at 256 bits: Intel Alder Lake and later client
 * parts, Arrow Lake, Sierra Forest, and Zen 5 without AVX-512), for hosts without AVX-512 VNNI. A
 * 128-block is four 32-byte loads; its per-lane bias is 8 lanes, kept in the first half of the same
 * 16-lane slot so the buffers keep one layout. The arithmetic is the same exact u8 x s8 trick. */
__attribute__((target("avx2,fma,avxvnni"))) void prep_row_256(const int8_t* q, int n,
                                                              int8_t* dst_q, int32_t* bias) {
    const __m256i c128 = _mm256_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        __m256i bsum = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k) {
            const __m256i a = _mm256_loadu_si256((const __m256i*)(q + i + 32 * k));
            _mm256_storeu_si256((__m256i*)(dst_q + i + 32 * k), a);
            bsum = _mm256_dpbusd_avx_epi32(bsum, c128, a);
        }
        _mm256_storeu_si256((__m256i*)(bias + (i / 128) * 16), bsum);
    }
}

__attribute__((target("avx2,fma"))) inline float hsum_256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int R>
__attribute__((target("avx2,fma,avxvnni"))) inline void dot_rows_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m256 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm256_setzero_ps();
    const __m256i c80 = _mm256_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        __m256i wv[4];
        for (int k = 0; k < 4; ++k)
            wv[k] = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 32 * k)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < 4; ++k)
                acc = _mm256_dpbusd_avx_epi32(
                    acc, wv[k], _mm256_loadu_si256((const __m256i*)(aq[r] + b * 128 + 32 * k)));
            acc = _mm256_sub_epi32(acc, _mm256_loadu_si256((const __m256i*)(abias[r] + b * 16)));
            f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(f[r]);
}

__attribute__((target("avx2,fma,avxvnni"))) void dot_any_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_256<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_256<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows_256<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows_256<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* AVX-512 F/BW without VNNI (e.g. Skylake-SP Xeon Platinum 8160): widens 32 int8 elements to
 * int16 via vpmovsxbw and multiplies/adds pairs to int32 via vpmaddwd. Exact across full
 * [-128, 127] x [-128, 127] with zero int16 saturation and no bias buffer needed. */
__attribute__((target("avx512f,avx512bw"))) void prep_row_avx512bw(const int8_t* q, int n, int8_t* dst_q) {
    std::memcpy(dst_q, q, (size_t)n);
}

template <int R>
__attribute__((target("avx512f,avx512bw"))) inline void dot_rows_avx512bw(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const float* const* asc, int ash, float* out) {
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m512i w0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 0)));
        const __m512i w1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 32)));
        const __m512i w2 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 64)));
        const __m512i w3 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 96)));
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            const int8_t* a = aq[r] + b * 128;
            __m512i acc = _mm512_madd_epi16(w0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(a + 0))));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(w1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(a + 32)))));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(w2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(a + 64)))));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(w3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(a + 96)))));
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(asc[r][b >> ash] * wsc), f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
}

__attribute__((target("avx512f,avx512bw"))) void dot_any_avx512bw(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_avx512bw<4>(w, ws, nb, aq + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_avx512bw<3>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    case 2: dot_rows_avx512bw<2>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    case 1: dot_rows_avx512bw<1>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* w4nl64 (`r4d.moew4nh64.w` + `r4d.moew4nh64.s`): each 4-byte dword stores 8 nibbles where
 * byte b's low nibble is element 8g+b and high nibble is element 8g+b+4. Codes expand to
 * +/-{6, 17, 29, 42, 58, 74, 95, 116} * kW4nlI8Unit under per-64 FP8 E4M3 scales * kW4G64Scale.
 * Pre-splitting activation codes into even 4-element groups (`dst_lo`) and odd 4-element groups
 * (`dst_hi`), clamped to [-127, 127], lets AVX-512BW decode 128 weights per 64-byte load via
 * vpshufb + masked negation + vpmaddubsw (max pair sum 116*127*2 = 29,464 <= 32,767, zero
 * int16 saturation) + vpmaddwd, with low 8 lanes in scale group 2b+0 and high 8 in 2b+1. */
constexpr float kCtW4nlUnit = 0x1p-13f * 0.18965f;

const float* ct_e4m3_w4_lut() {
    static const struct Lut {
        float v[256];
        Lut() {
            for (int i = 0; i < 256; ++i) v[i] = rad_fp8e4m3_to_f32((uint8_t)i) * kCtW4nlUnit;
        }
    } lut;
    return lut.v;
}

void prep_row_w4(const int8_t* q, int n, int8_t* dst_lo, int8_t* dst_hi) {
    for (int g = 0; g < n; g += 8) {
        for (int j = 0; j < 4; ++j) {
            const int8_t a0 = q[g + j];
            const int8_t a1 = q[g + 4 + j];
            dst_lo[(g >> 1) + j] = a0 == (int8_t)-128 ? (int8_t)-127 : a0;
            dst_hi[(g >> 1) + j] = a1 == (int8_t)-128 ? (int8_t)-127 : a1;
        }
    }
}

__attribute__((target("avx512f,avx512bw"))) void prep_row_w4_avx512bw(
    const int8_t* q, int n, int8_t* dst_lo, int8_t* dst_hi) {
    const __m512i m127 = _mm512_set1_epi8((char)-127);
    const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14,
                                               16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15,
                                               17, 19, 21, 23, 25, 27, 29, 31);
    int g = 0;
    for (; g + 128 <= n; g += 128) {
        const __m512i a = _mm512_max_epi8(_mm512_loadu_si512((const void*)(q + g)), m127);
        const __m512i b = _mm512_max_epi8(_mm512_loadu_si512((const void*)(q + g + 64)), m127);
        _mm512_store_si512((void*)(dst_lo + (g >> 1)), _mm512_permutex2var_epi32(a, idx_even, b));
        _mm512_store_si512((void*)(dst_hi + (g >> 1)), _mm512_permutex2var_epi32(a, idx_odd, b));
    }
    if (g < n) prep_row_w4(q + g, n - g, dst_lo + (g >> 1), dst_hi + (g >> 1));
}

inline void prep_w4_sel(int isa, const int8_t* q, int n, int8_t* dst_lo, int8_t* dst_hi) {
    if (isa == 2 || isa == 3) prep_row_w4_avx512bw(q, n, dst_lo, dst_hi);
    else prep_row_w4(q, n, dst_lo, dst_hi);
}

/* 4-weight-row register-blocked AVX-512BW w4nl64 GEMV: loads aq_lo[r] and aq_hi[r] once per
 * 128-element block from L1D and reuses them across 4 weight rows, cutting activation L1D load
 * traffic 4x while keeping all accumulators in ZMM registers (R=1: 4 ZMMs, R=2: 8 ZMMs).
 * `InnerPf` is disabled for nb <= 8 so small-K (Phase C) relies cleanly on full-row outer
 * prefetch with zero inner branch overhead; `Ash1` hoists activation scale broadcast across
 * consecutive b pairs when a_group == 256. */
template <int R, bool InnerPf, bool Ash1>
__attribute__((target("avx512f,avx512bw"))) inline void dot_4w_rows_w4nl64_avx512bw(
    const uint8_t* w0, int64_t w_stride, const uint8_t* ws0, int64_t s_stride, int nb,
    const int8_t* const* aq_lo, const int8_t* const* aq_hi, const float* const* asc,
    float* out, int out_stride, int pf) {
    const float* lut_sc = ct_e4m3_w4_lut();
    __m512 f[4][R];
    for (int m = 0; m < 4; ++m)
        for (int r = 0; r < R; ++r) f[m][r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i sign_bit = _mm512_set1_epi8(0x08);
    const __m512i one16 = _mm512_set1_epi16(1);
    const __m512i lut_mag = _mm512_broadcast_i32x4(
        _mm_setr_epi8(6, 17, 29, 42, 58, 74, 95, 116, 6, 17, 29, 42, 58, 74, 95, 116));
    const uint8_t* wp[4] = { w0, w0 + w_stride, w0 + 2 * w_stride, w0 + 3 * w_stride };
    const uint8_t* sp[4] = { ws0, ws0 + s_stride, ws0 + 2 * s_stride, ws0 + 3 * s_stride };
    __m512 as_v[R]{};
    for (int b = 0; b < nb; ++b) {
        const bool do_pf = InnerPf && b + 4 < nb;
        const bool do_spf = do_pf && ((2 * (b + 4)) & 63) == 0;
        __m512i a0[R], a1[R];
        for (int r = 0; r < R; ++r) {
            a0[r] = _mm512_loadu_si512((const void*)(aq_lo[r] + b * 64));
            a1[r] = _mm512_loadu_si512((const void*)(aq_hi[r] + b * 64));
            if constexpr (Ash1) {
                if ((b & 1) == 0) as_v[r] = _mm512_set1_ps(asc[r][b >> 1]);
            } else {
                as_v[r] = _mm512_set1_ps(asc[r][b]);
            }
        }
        for (int m = 0; m < 4; ++m) {
            if constexpr (InnerPf) {
                if (do_pf) {
                    ct_prefetch_line(wp[m] + (b + 4) * 64, pf);
                    if (do_spf) ct_prefetch_line(sp[m] + 2 * (b + 4), pf);
                }
            }
            const __m512i raw = _mm512_loadu_si512((const void*)(wp[m] + b * 64));
            const __m512i lo = _mm512_and_si512(raw, mask0f);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
            const __m512i mag_lo = _mm512_shuffle_epi8(lut_mag, lo);
            const __m512i mag_hi = _mm512_shuffle_epi8(lut_mag, hi);
            const __mmask64 neg_lo = _mm512_test_epi8_mask(lo, sign_bit);
            const __mmask64 neg_hi = _mm512_test_epi8_mask(hi, sign_bit);
            const float s0 = lut_sc[sp[m][2 * b + 0]];
            const float s1 = lut_sc[sp[m][2 * b + 1]];
            const __m512 wsc_v = _mm512_mask_mov_ps(_mm512_set1_ps(s0), (__mmask16)0xFF00u,
                                                    _mm512_set1_ps(s1));
            for (int r = 0; r < R; ++r) {
                const __m512i sa0 = _mm512_mask_sub_epi8(a0[r], neg_lo, z, a0[r]);
                const __m512i sa1 = _mm512_mask_sub_epi8(a1[r], neg_hi, z, a1[r]);
                const __m512i p0 = _mm512_madd_epi16(_mm512_maddubs_epi16(mag_lo, sa0), one16);
                const __m512i p1 = _mm512_madd_epi16(_mm512_maddubs_epi16(mag_hi, sa1), one16);
                const __m512i acc = _mm512_add_epi32(p0, p1);
                f[m][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(wsc_v, as_v[r]),
                                          f[m][r]);
            }
        }
    }
    for (int m = 0; m < 4; ++m)
        for (int r = 0; r < R; ++r) out[m * out_stride + r] = _mm512_reduce_add_ps(f[m][r]);
}

/* 2-weight-row register-blocked AVX-512BW w4nl64 GEMV for nr = 3, 4 (eliminates double DRAM
 * weight reads during MTP verify T=4). For R=4: f[2][4]=8 ZMMs, a0/a1[4]=8 ZMMs, as_v[4]=4 ZMMs,
 * 5 const ZMMs (=25 live ZMMs; 7 scratch ZMMs free, zero stack spills). */
template <int R, bool InnerPf, bool Ash1>
__attribute__((target("avx512f,avx512bw"))) inline void dot_2w_rows_w4nl64_avx512bw(
    const uint8_t* w0, int64_t w_stride, const uint8_t* ws0, int64_t s_stride, int nb,
    const int8_t* const* aq_lo, const int8_t* const* aq_hi, const float* const* asc,
    float* out, int out_stride, int pf) {
    const float* lut_sc = ct_e4m3_w4_lut();
    __m512 f[2][R];
    for (int m = 0; m < 2; ++m)
        for (int r = 0; r < R; ++r) f[m][r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i sign_bit = _mm512_set1_epi8(0x08);
    const __m512i one16 = _mm512_set1_epi16(1);
    const __m512i lut_mag = _mm512_broadcast_i32x4(
        _mm_setr_epi8(6, 17, 29, 42, 58, 74, 95, 116, 6, 17, 29, 42, 58, 74, 95, 116));
    const uint8_t* wp[2] = { w0, w0 + w_stride };
    const uint8_t* sp[2] = { ws0, ws0 + s_stride };
    __m512 as_v[R]{};
    for (int b = 0; b < nb; ++b) {
        const bool do_pf = InnerPf && b + 4 < nb;
        const bool do_spf = do_pf && ((2 * (b + 4)) & 63) == 0;
        __m512i a0[R], a1[R];
        for (int r = 0; r < R; ++r) {
            a0[r] = _mm512_loadu_si512((const void*)(aq_lo[r] + b * 64));
            a1[r] = _mm512_loadu_si512((const void*)(aq_hi[r] + b * 64));
            if constexpr (Ash1) {
                if ((b & 1) == 0) as_v[r] = _mm512_set1_ps(asc[r][b >> 1]);
            } else {
                as_v[r] = _mm512_set1_ps(asc[r][b]);
            }
        }
        for (int m = 0; m < 2; ++m) {
            if constexpr (InnerPf) {
                if (do_pf) {
                    ct_prefetch_line(wp[m] + (b + 4) * 64, pf);
                    if (do_spf) ct_prefetch_line(sp[m] + 2 * (b + 4), pf);
                }
            }
            const __m512i raw = _mm512_loadu_si512((const void*)(wp[m] + b * 64));
            const __m512i lo = _mm512_and_si512(raw, mask0f);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
            const __m512i mag_lo = _mm512_shuffle_epi8(lut_mag, lo);
            const __m512i mag_hi = _mm512_shuffle_epi8(lut_mag, hi);
            const __mmask64 neg_lo = _mm512_test_epi8_mask(lo, sign_bit);
            const __mmask64 neg_hi = _mm512_test_epi8_mask(hi, sign_bit);
            const float s0 = lut_sc[sp[m][2 * b + 0]];
            const float s1 = lut_sc[sp[m][2 * b + 1]];
            const __m512 wsc_v = _mm512_mask_mov_ps(_mm512_set1_ps(s0), (__mmask16)0xFF00u,
                                                    _mm512_set1_ps(s1));
            for (int r = 0; r < R; ++r) {
                const __m512i sa0 = _mm512_mask_sub_epi8(a0[r], neg_lo, z, a0[r]);
                const __m512i sa1 = _mm512_mask_sub_epi8(a1[r], neg_hi, z, a1[r]);
                const __m512i p0 = _mm512_madd_epi16(_mm512_maddubs_epi16(mag_lo, sa0), one16);
                const __m512i p1 = _mm512_madd_epi16(_mm512_maddubs_epi16(mag_hi, sa1), one16);
                const __m512i acc = _mm512_add_epi32(p0, p1);
                const __m512 sc = _mm512_mul_ps(wsc_v, as_v[r]);
                f[m][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f[m][r]);
            }
        }
    }
    for (int m = 0; m < 2; ++m)
        for (int r = 0; r < R; ++r) out[m * out_stride + r] = _mm512_reduce_add_ps(f[m][r]);
}

template <bool InnerPf, bool Ash1>
__attribute__((target("avx512f,avx512bw"))) inline void dot_any_2w_dispatch(
    const uint8_t* w0, int64_t w_stride, const uint8_t* ws0, int64_t s_stride, int nb,
    const int8_t* const* aq_lo, const int8_t* const* aq_hi, const float* const* asc,
    int nr, float* out, int out_stride, int pf) {
    int r = 0;
    for (; r + 4 <= nr; r += 4)
        dot_2w_rows_w4nl64_avx512bw<4, InnerPf, Ash1>(w0, w_stride, ws0, s_stride, nb, aq_lo + r,
                                                      aq_hi + r, asc + r, out + r, out_stride, pf);
    switch (nr - r) {
    case 3:
        dot_2w_rows_w4nl64_avx512bw<3, InnerPf, Ash1>(w0, w_stride, ws0, s_stride, nb, aq_lo + r,
                                                      aq_hi + r, asc + r, out + r, out_stride, pf);
        break;
    case 2:
        dot_2w_rows_w4nl64_avx512bw<2, InnerPf, Ash1>(w0, w_stride, ws0, s_stride, nb, aq_lo + r,
                                                      aq_hi + r, asc + r, out + r, out_stride, pf);
        break;
    case 1:
        dot_2w_rows_w4nl64_avx512bw<1, InnerPf, Ash1>(w0, w_stride, ws0, s_stride, nb, aq_lo + r,
                                                      aq_hi + r, asc + r, out + r, out_stride, pf);
        break;
    default: break;
    }
}

__attribute__((target("avx512f,avx512bw"))) void dot_any_2w_w4nl64_avx512bw(
    const uint8_t* w0, int64_t w_stride, const uint8_t* ws0, int64_t s_stride, int nb,
    const int8_t* const* aq_lo, const int8_t* const* aq_hi, const float* const* asc, int ash,
    int nr, float* out, int out_stride) {
    const int pf = ct_pf_mode();
    const bool inner_pf = pf != 0 && nb > 8;
    if (inner_pf) {
        if (ash == 1) dot_any_2w_dispatch<true, true>(w0, w_stride, ws0, s_stride, nb, aq_lo, aq_hi, asc, nr, out, out_stride, pf);
        else dot_any_2w_dispatch<true, false>(w0, w_stride, ws0, s_stride, nb, aq_lo, aq_hi, asc, nr, out, out_stride, pf);
    } else {
        if (ash == 1) dot_any_2w_dispatch<false, true>(w0, w_stride, ws0, s_stride, nb, aq_lo, aq_hi, asc, nr, out, out_stride, pf);
        else dot_any_2w_dispatch<false, false>(w0, w_stride, ws0, s_stride, nb, aq_lo, aq_hi, asc, nr, out, out_stride, pf);
    }
}

template <bool InnerPf, bool Ash1>
__attribute__((target("avx512f,avx512bw"))) inline void dot_any_4w_dispatch(
    const uint8_t* w0, int64_t w_stride, const uint8_t* ws0, int64_t s_stride, int nb,
    const int8_t* const* aq_lo, const int8_t* const* aq_hi, const float* const* asc,
    int nr, float* out, int out_stride, int pf) {
    int r = 0;
    for (; r + 2 <= nr; r += 2)
        dot_4w_rows_w4nl64_avx512bw<2, InnerPf, Ash1>(w0, w_stride, ws0, s_stride, nb, aq_lo + r,
                                                      aq_hi + r, asc + r, out + r, out_stride, pf);
    if (r < nr)
        dot_4w_rows_w4nl64_avx512bw<1, InnerPf, Ash1>(w0, w_stride, ws0, s_stride, nb, aq_lo + r,
                                                      aq_hi + r, asc + r, out + r, out_stride, pf);
}

__attribute__((target("avx512f,avx512bw"))) void dot_any_4w_w4nl64_avx512bw(
    const uint8_t* w0, int64_t w_stride, const uint8_t* ws0, int64_t s_stride, int nb,
    const int8_t* const* aq_lo, const int8_t* const* aq_hi, const float* const* asc, int ash,
    int nr, float* out, int out_stride) {
    const int pf = ct_pf_mode();
    const bool inner_pf = pf != 0 && nb > 8;
    if (inner_pf) {
        if (ash == 1) dot_any_4w_dispatch<true, true>(w0, w_stride, ws0, s_stride, nb, aq_lo, aq_hi, asc, nr, out, out_stride, pf);
        else dot_any_4w_dispatch<true, false>(w0, w_stride, ws0, s_stride, nb, aq_lo, aq_hi, asc, nr, out, out_stride, pf);
    } else {
        if (ash == 1) dot_any_4w_dispatch<false, true>(w0, w_stride, ws0, s_stride, nb, aq_lo, aq_hi, asc, nr, out, out_stride, pf);
        else dot_any_4w_dispatch<false, false>(w0, w_stride, ws0, s_stride, nb, aq_lo, aq_hi, asc, nr, out, out_stride, pf);
    }
}

/* 1-weight-row AVX-512BW w4nl64 GEMV for R = 1..8 (including <8> and <6>): loads a0/a1 per row
 * inside the r loop so weight nibble unpack happens ONCE per R rows with zero ZMM spills.
 * Peak ZMM budget for R=8, Ash1=true: 5 const + 8 f + 2 mag + 1 wsc_v + 8 as_v + 3 tmp = 27/32. */
template <int R, bool InnerPf, bool Ash1>
__attribute__((target("avx512f,avx512bw"))) inline void dot_1w_rows_w4nl64_avx512bw(
    const uint8_t* w, const uint8_t* ws, int nb, const int8_t* const* aq_lo,
    const int8_t* const* aq_hi, const float* const* asc, float* out, int pf) {
    const float* lut_sc = ct_e4m3_w4_lut();
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i sign_bit = _mm512_set1_epi8(0x08);
    const __m512i one16 = _mm512_set1_epi16(1);
    const __m512i lut_mag = _mm512_broadcast_i32x4(
        _mm_setr_epi8(6, 17, 29, 42, 58, 74, 95, 116, 6, 17, 29, 42, 58, 74, 95, 116));
    __m512 as_v[Ash1 ? R : 1]{};
    for (int b = 0; b < nb; ++b) {
        if constexpr (InnerPf) {
            if (b + 4 < nb) {
                ct_prefetch_line(w + (b + 4) * 64, pf);
                if (((2 * (b + 4)) & 63) == 0) ct_prefetch_line(ws + 2 * (b + 4), pf);
            }
        }
        if constexpr (Ash1) {
            if ((b & 1) == 0) {
                for (int r = 0; r < R; ++r) as_v[r] = _mm512_set1_ps(asc[r][b >> 1]);
            }
        }
        const __m512i raw = _mm512_loadu_si512((const void*)(w + b * 64));
        const __m512i lo = _mm512_and_si512(raw, mask0f);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
        const __m512i mag_lo = _mm512_shuffle_epi8(lut_mag, lo);
        const __m512i mag_hi = _mm512_shuffle_epi8(lut_mag, hi);
        const __mmask64 neg_lo = _mm512_test_epi8_mask(lo, sign_bit);
        const __mmask64 neg_hi = _mm512_test_epi8_mask(hi, sign_bit);
        const float ws0 = lut_sc[ws[2 * b + 0]];
        const float ws1 = lut_sc[ws[2 * b + 1]];
        const __m512 wsc_v = _mm512_mask_mov_ps(_mm512_set1_ps(ws0), (__mmask16)0xFF00u,
                                                _mm512_set1_ps(ws1));
        for (int r = 0; r < R; ++r) {
            const __m512i a0 = _mm512_loadu_si512((const void*)(aq_lo[r] + b * 64));
            const __m512i a1 = _mm512_loadu_si512((const void*)(aq_hi[r] + b * 64));
            const __m512i sa0 = _mm512_mask_sub_epi8(a0, neg_lo, z, a0);
            const __m512i sa1 = _mm512_mask_sub_epi8(a1, neg_hi, z, a1);
            const __m512i p0 = _mm512_madd_epi16(_mm512_maddubs_epi16(mag_lo, sa0), one16);
            const __m512i p1 = _mm512_madd_epi16(_mm512_maddubs_epi16(mag_hi, sa1), one16);
            const __m512i acc = _mm512_add_epi32(p0, p1);
            const __m512 asr = Ash1 ? as_v[r] : _mm512_set1_ps(asc[r][b]);
            const __m512 sc = _mm512_mul_ps(wsc_v, asr);
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
}

/* Unpacked-weight-reuse 1-weight-row AVX-512BW w4nl64 GEMV for nr >= 9 (medium prefill /
 * batched decode). Decodes each w4nl64 weight row ONCE per K-block tile (up to 32 blocks = 4.8 KiB
 * L1D) and reuses the unpacked magnitude bytes, sign masks, and FP8 scales across all ceil(nr/8)
 * row tiles instead of re-reading and re-unpacking weights per 8-row tile. Bit-exact against
 * dot_1w_rows_w4nl64_avx512bw. */
template <int R, bool Ash1>
__attribute__((target("avx512f,avx512bw"))) inline void dot_1w_unpacked_tile_avx512bw(
    const uint8_t (*mag_lo)[64], const uint8_t (*mag_hi)[64], const uint64_t* neg_lo,
    const uint64_t* neg_hi, const float* wsc0, const float* wsc1, int b0, int nb_t,
    const int8_t* const* aq_lo, const int8_t* const* aq_hi, const float* const* asc,
    bool accum, float* out) {
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    const __m512i one16 = _mm512_set1_epi16(1);
    __m512 as_v[Ash1 ? R : 1]{};
    for (int bt = 0; bt < nb_t; ++bt) {
        const int b = b0 + bt;
        if constexpr (Ash1) {
            if (bt == 0 || (b & 1) == 0) {
                for (int r = 0; r < R; ++r) as_v[r] = _mm512_set1_ps(asc[r][b >> 1]);
            }
        }
        const __m512i mlo = _mm512_load_si512((const void*)mag_lo[bt]);
        const __m512i mhi = _mm512_load_si512((const void*)mag_hi[bt]);
        const __mmask64 nlo = (__mmask64)neg_lo[bt];
        const __mmask64 nhi = (__mmask64)neg_hi[bt];
        const __m512 wsc_v = _mm512_mask_mov_ps(_mm512_set1_ps(wsc0[bt]), (__mmask16)0xFF00u,
                                                _mm512_set1_ps(wsc1[bt]));
        for (int r = 0; r < R; ++r) {
            const __m512i a0 = _mm512_loadu_si512((const void*)(aq_lo[r] + b * 64));
            const __m512i a1 = _mm512_loadu_si512((const void*)(aq_hi[r] + b * 64));
            const __m512i sa0 = _mm512_mask_sub_epi8(a0, nlo, z, a0);
            const __m512i sa1 = _mm512_mask_sub_epi8(a1, nhi, z, a1);
            const __m512i p0 = _mm512_madd_epi16(_mm512_maddubs_epi16(mlo, sa0), one16);
            const __m512i p1 = _mm512_madd_epi16(_mm512_maddubs_epi16(mhi, sa1), one16);
            const __m512i acc = _mm512_add_epi32(p0, p1);
            const __m512 asr = Ash1 ? as_v[r] : _mm512_set1_ps(asc[r][b]);
            const __m512 sc = _mm512_mul_ps(wsc_v, asr);
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f[r]);
        }
    }
    if (accum) {
        for (int r = 0; r < R; ++r) out[r] += _mm512_reduce_add_ps(f[r]);
    } else {
        for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
    }
}

template <bool InnerPf, bool Ash1>
__attribute__((target("avx512f,avx512bw"))) inline void dot_1w_many_rows_w4nl64_avx512bw(
    const uint8_t* w, const uint8_t* ws, int nb, const int8_t* const* aq_lo,
    const int8_t* const* aq_hi, const float* const* asc, int nr, float* out, int pf) {
    constexpr int kTileNb = kCtMaxEmbd / 128; /* 32 blocks = 4.8 KiB unpacked in L1D */
    const float* lut_sc = ct_e4m3_w4_lut();
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i sign_bit = _mm512_set1_epi8(0x08);
    const __m512i lut_mag = _mm512_broadcast_i32x4(
        _mm_setr_epi8(6, 17, 29, 42, 58, 74, 95, 116, 6, 17, 29, 42, 58, 74, 95, 116));
    alignas(64) uint8_t mag_lo[kTileNb][64];
    alignas(64) uint8_t mag_hi[kTileNb][64];
    uint64_t neg_lo[kTileNb];
    uint64_t neg_hi[kTileNb];
    float wsc0[kTileNb];
    float wsc1[kTileNb];

    for (int b0 = 0; b0 < nb; b0 += kTileNb) {
        const int nb_t = (nb - b0 < kTileNb) ? (nb - b0) : kTileNb;
        for (int bt = 0; bt < nb_t; ++bt) {
            const int b = b0 + bt;
            if constexpr (InnerPf) {
                if (b + 4 < nb) {
                    ct_prefetch_line(w + (b + 4) * 64, pf);
                    if (((2 * (b + 4)) & 63) == 0) ct_prefetch_line(ws + 2 * (b + 4), pf);
                }
            }
            const __m512i raw = _mm512_loadu_si512((const void*)(w + b * 64));
            const __m512i lo = _mm512_and_si512(raw, mask0f);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
            _mm512_store_si512((void*)mag_lo[bt], _mm512_shuffle_epi8(lut_mag, lo));
            _mm512_store_si512((void*)mag_hi[bt], _mm512_shuffle_epi8(lut_mag, hi));
            neg_lo[bt] = (uint64_t)_mm512_test_epi8_mask(lo, sign_bit);
            neg_hi[bt] = (uint64_t)_mm512_test_epi8_mask(hi, sign_bit);
            wsc0[bt] = lut_sc[ws[2 * b + 0]];
            wsc1[bt] = lut_sc[ws[2 * b + 1]];
        }
        const bool accum = b0 > 0;
        int r = 0;
        for (; r + 8 <= nr; r += 8)
            dot_1w_unpacked_tile_avx512bw<8, Ash1>(mag_lo, mag_hi, neg_lo, neg_hi, wsc0, wsc1,
                                                   b0, nb_t, aq_lo + r, aq_hi + r, asc + r,
                                                   accum, out + r);
        switch (nr - r) {
        case 7: dot_1w_unpacked_tile_avx512bw<7, Ash1>(mag_lo, mag_hi, neg_lo, neg_hi, wsc0, wsc1, b0, nb_t, aq_lo + r, aq_hi + r, asc + r, accum, out + r); break;
        case 6: dot_1w_unpacked_tile_avx512bw<6, Ash1>(mag_lo, mag_hi, neg_lo, neg_hi, wsc0, wsc1, b0, nb_t, aq_lo + r, aq_hi + r, asc + r, accum, out + r); break;
        case 5: dot_1w_unpacked_tile_avx512bw<5, Ash1>(mag_lo, mag_hi, neg_lo, neg_hi, wsc0, wsc1, b0, nb_t, aq_lo + r, aq_hi + r, asc + r, accum, out + r); break;
        case 4: dot_1w_unpacked_tile_avx512bw<4, Ash1>(mag_lo, mag_hi, neg_lo, neg_hi, wsc0, wsc1, b0, nb_t, aq_lo + r, aq_hi + r, asc + r, accum, out + r); break;
        case 3: dot_1w_unpacked_tile_avx512bw<3, Ash1>(mag_lo, mag_hi, neg_lo, neg_hi, wsc0, wsc1, b0, nb_t, aq_lo + r, aq_hi + r, asc + r, accum, out + r); break;
        case 2: dot_1w_unpacked_tile_avx512bw<2, Ash1>(mag_lo, mag_hi, neg_lo, neg_hi, wsc0, wsc1, b0, nb_t, aq_lo + r, aq_hi + r, asc + r, accum, out + r); break;
        case 1: dot_1w_unpacked_tile_avx512bw<1, Ash1>(mag_lo, mag_hi, neg_lo, neg_hi, wsc0, wsc1, b0, nb_t, aq_lo + r, aq_hi + r, asc + r, accum, out + r); break;
        default: break;
        }
    }
}

template <bool InnerPf, bool Ash1>
__attribute__((target("avx512f,avx512bw"))) inline void dot_any_1w_dispatch(
    const uint8_t* w, const uint8_t* ws, int nb, const int8_t* const* aq_lo,
    const int8_t* const* aq_hi, const float* const* asc, int nr, float* out, int pf) {
    if (nr >= 9) {
        dot_1w_many_rows_w4nl64_avx512bw<InnerPf, Ash1>(w, ws, nb, aq_lo, aq_hi, asc, nr, out, pf);
        return;
    }
    switch (nr) {
    case 8: dot_1w_rows_w4nl64_avx512bw<8, InnerPf, Ash1>(w, ws, nb, aq_lo, aq_hi, asc, out, pf); break;
    case 7: dot_1w_rows_w4nl64_avx512bw<7, InnerPf, Ash1>(w, ws, nb, aq_lo, aq_hi, asc, out, pf); break;
    case 6: dot_1w_rows_w4nl64_avx512bw<6, InnerPf, Ash1>(w, ws, nb, aq_lo, aq_hi, asc, out, pf); break;
    case 5: dot_1w_rows_w4nl64_avx512bw<5, InnerPf, Ash1>(w, ws, nb, aq_lo, aq_hi, asc, out, pf); break;
    case 4: dot_1w_rows_w4nl64_avx512bw<4, InnerPf, Ash1>(w, ws, nb, aq_lo, aq_hi, asc, out, pf); break;
    case 3: dot_1w_rows_w4nl64_avx512bw<3, InnerPf, Ash1>(w, ws, nb, aq_lo, aq_hi, asc, out, pf); break;
    case 2: dot_1w_rows_w4nl64_avx512bw<2, InnerPf, Ash1>(w, ws, nb, aq_lo, aq_hi, asc, out, pf); break;
    case 1: dot_1w_rows_w4nl64_avx512bw<1, InnerPf, Ash1>(w, ws, nb, aq_lo, aq_hi, asc, out, pf); break;
    default: break;
    }
}

__attribute__((target("avx512f,avx512bw"))) void dot_any_w4nl64_avx512bw(
    const uint8_t* w, const uint8_t* ws, int nb, const int8_t* const* aq_lo,
    const int8_t* const* aq_hi, const float* const* asc, int ash, int nr, float* out) {
    const int pf = ct_pf_mode();
    const bool inner_pf = pf != 0 && nb > 8;
    if (inner_pf) {
        if (ash == 1) dot_any_1w_dispatch<true, true>(w, ws, nb, aq_lo, aq_hi, asc, nr, out, pf);
        else dot_any_1w_dispatch<true, false>(w, ws, nb, aq_lo, aq_hi, asc, nr, out, pf);
    } else {
        if (ash == 1) dot_any_1w_dispatch<false, true>(w, ws, nb, aq_lo, aq_hi, asc, nr, out, pf);
        else dot_any_1w_dispatch<false, false>(w, ws, nb, aq_lo, aq_hi, asc, nr, out, pf);
    }
}

template <int R>
__attribute__((target("avx2,fma"))) inline void dot_rows_w4nl64_avx2(
    const uint8_t* w, const uint8_t* ws, int nb, const int8_t* const* aq_lo,
    const int8_t* const* aq_hi, const float* const* asc, int ash, float* out) {
    const float* lut_sc = ct_e4m3_w4_lut();
    __m256 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm256_setzero_ps();
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i one16 = _mm256_set1_epi16(1);
    const __m256i lut_mag = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(6, 17, 29, 42, 58, 74, 95, 116, 6, 17, 29, 42, 58, 74, 95, 116));
    const __m256i lut_sgn = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));
    for (int b = 0; b < nb; ++b) {
        for (int h = 0; h < 2; ++h) {
            const __m256i raw = _mm256_loadu_si256((const __m256i*)(w + b * 64 + h * 32));
            const __m256i lo = _mm256_and_si256(raw, mask0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
            const __m256i mag_lo = _mm256_shuffle_epi8(lut_mag, lo);
            const __m256i mag_hi = _mm256_shuffle_epi8(lut_mag, hi);
            const __m256i sgn_lo = _mm256_shuffle_epi8(lut_sgn, lo);
            const __m256i sgn_hi = _mm256_shuffle_epi8(lut_sgn, hi);
            const float wsc = lut_sc[ws[2 * b + h]];
            for (int r = 0; r < R; ++r) {
                const __m256i a0 = _mm256_sign_epi8(
                    _mm256_loadu_si256((const __m256i*)(aq_lo[r] + b * 64 + h * 32)), sgn_lo);
                const __m256i a1 = _mm256_sign_epi8(
                    _mm256_loadu_si256((const __m256i*)(aq_hi[r] + b * 64 + h * 32)), sgn_hi);
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag_lo, a0), one16);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(mag_hi, a1), one16);
                const __m256i acc = _mm256_add_epi32(p0, p1);
                f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc),
                                       _mm256_set1_ps(asc[r][b >> ash] * wsc), f[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(f[r]);
}

__attribute__((target("avx2,fma"))) void dot_any_w4nl64_avx2(
    const uint8_t* w, const uint8_t* ws, int nb, const int8_t* const* aq_lo,
    const int8_t* const* aq_hi, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4)
        dot_rows_w4nl64_avx2<4>(w, ws, nb, aq_lo + r, aq_hi + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_w4nl64_avx2<3>(w, ws, nb, aq_lo + r, aq_hi + r, asc + r, ash, out + r); break;
    case 2: dot_rows_w4nl64_avx2<2>(w, ws, nb, aq_lo + r, aq_hi + r, asc + r, ash, out + r); break;
    case 1: dot_rows_w4nl64_avx2<1>(w, ws, nb, aq_lo + r, aq_hi + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The kernels the host runs (ct_isa()). */
inline void prep_sel(int isa, const int8_t* q, int n, int8_t* dst_q, int32_t* bias) {
    if (isa == 2) prep_row(q, n, dst_q, bias);
    else if (isa == 3) prep_row_avx512bw(q, n, dst_q);
    else prep_row_256(q, n, dst_q, bias);
}
inline void dot_sel(int isa, const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
                    const int32_t* const* abias, const float* const* asc, int ash, int nr,
                    float* out) {
    if (isa == 2) dot_any(w, ws, nb, aq, abias, asc, ash, nr, out);
    else if (isa == 3) dot_any_avx512bw(w, ws, nb, aq, asc, ash, nr, out);
    else dot_any_256(w, ws, nb, aq, abias, asc, ash, nr, out);
}
inline void dot_w4_sel(int isa, const uint8_t* w, const uint8_t* ws, int nb,
                       const int8_t* const* aq_lo, const int8_t* const* aq_hi,
                       const float* const* asc, int ash, int nr, float* out) {
    if (isa == 2 || isa == 3) dot_any_w4nl64_avx512bw(w, ws, nb, aq_lo, aq_hi, asc, ash, nr, out);
    else dot_any_w4nl64_avx2(w, ws, nb, aq_lo, aq_hi, asc, ash, nr, out);
}

struct CtGroupRegistry {
    std::mutex mu;
    std::unordered_map<const void*, std::weak_ptr<std::atomic<int>>> map;
};
CtGroupRegistry& ct_groups() {
    static auto* reg = new CtGroupRegistry();
    return *reg;
}

}  // namespace

int ct_isa() {
    static const int isa = [] {
        const bool v512_bw = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
        const bool v512 = v512_bw && __builtin_cpu_supports("avx512vnni");
        unsigned a0 = 0, b0 = 0, c0 = 0, d0 = 0;
        const bool has_7_1 = __get_cpuid_count(7, 0, &a0, &b0, &c0, &d0) && a0 >= 1u;
        unsigned a = 0, b = 0, c = 0, d = 0;
        const bool v256 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                          has_7_1 && __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1u);
        const char* want = std::getenv("RADIANCE_CPU_TAIL_ISA");
        if (want && std::strcmp(want, "avx2") == 0) return v256 ? 1 : 0;
        if (want && std::strcmp(want, "avx512") == 0) return v512 ? 2 : 0;
        if (want && std::strcmp(want, "avx512bw") == 0) return v512_bw ? 3 : 0;
        return v512 ? 2 : v512_bw ? 3 : v256 ? 1 : 0;
    }();
    return isa;
}

std::vector<int> ct_parse_cpulist(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') break;
        long lo = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') lo = lo * 10 + (s[i++] - '0');
        long hi = lo;
        if (i < s.size() && s[i] == '-') {
            ++i;
            hi = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') hi = hi * 10 + (s[i++] - '0');
        }
        if (hi < lo || hi >= CPU_SETSIZE) break;
        for (long c = lo; c <= hi; ++c) out.push_back((int)c);
    }
    return out;
}

int ct_worker_cpu_list(const std::vector<int>& cpus, int rank, int nthr, int id) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    const int64_t k = (int64_t)rank * nthr + id;
    return k < (int64_t)cpus.size() ? cpus[(size_t)k] : -1;
}

namespace {
struct CtCpuRange { long lo, hi; };

std::vector<CtCpuRange> ct_parse_cpu_ranges(const std::string& s) {
    std::vector<CtCpuRange> ranges;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n' || s[i] == '\t' ||
                                s[i] == '\r'))
            ++i;
        if (i >= s.size()) break;
        if (s[i] < '0' || s[i] > '9') return {};
        long lo = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') lo = lo * 10 + (s[i++] - '0');
        long hi = lo;
        if (i < s.size() && s[i] == '-') {
            ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return {};
            hi = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') hi = hi * 10 + (s[i++] - '0');
        }
        if (i < s.size() && s[i] != ',' && s[i] != ' ' && s[i] != '\n' && s[i] != '\t' &&
            s[i] != '\r')
            return {};
        if (hi < lo || hi >= CPU_SETSIZE) return {};
        ranges.push_back({ lo, hi });
    }
    if (ranges.empty()) return ranges;
    std::sort(ranges.begin(), ranges.end(), [](const CtCpuRange& a, const CtCpuRange& b) {
        return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi;
    });
    std::vector<CtCpuRange> merged;
    merged.push_back(ranges[0]);
    for (size_t k = 1; k < ranges.size(); ++k) {
        if (ranges[k].lo <= merged.back().hi + 1) {
            if (ranges[k].hi > merged.back().hi) merged.back().hi = ranges[k].hi;
        } else {
            merged.push_back(ranges[k]);
        }
    }
    return merged;
}
}  // namespace

int ct_numa_phys_cpu_from_list(const std::string& s, int nthr, int id) {
    if (nthr <= 0 || id < 0 || id >= nthr) return -1;
    const std::vector<CtCpuRange> merged = ct_parse_cpu_ranges(s);
    if (merged.empty()) return -1;
    /* All comma-separated ranges are parsed, validated, sorted, and coalesced. Pick the first
     * contiguous physical-core range (lower CPU IDs on Linux x86_64 SMT layouts) so HT siblings
     * in higher ranges (e.g. "0-23,48-71") are excluded. */
    const CtCpuRange phys = merged[0];
    const long len = phys.hi - phys.lo + 1;
    if ((long)nthr > len) return -1;
    return (int)(phys.lo + (len - nthr) + id);
}

namespace {
int ct_online_numa_nodes() {
    static const int count = [] {
        int n = 0;
        for (int i = 0; i < 64; ++i) {
            char path[128];
            std::snprintf(path, sizeof path, "/sys/devices/system/node/node%d/cpulist", i);
            std::ifstream f(path);
            std::string s;
            if (!std::getline(f, s) || s.empty()) break;
            ++n;
        }
        return n > 0 ? n : 1;
    }();
    return count;
}

std::string ct_numa_cpulist(int node) {
    char path[128];
    std::snprintf(path, sizeof path, "/sys/devices/system/node/node%d/cpulist", node);
    std::ifstream f(path);
    std::string s;
    std::getline(f, s);
    return s;
}

std::vector<int> ct_numa_phys_cpus(int node) {
    const std::string s = ct_numa_cpulist(node);
    const std::vector<int> all = ct_parse_cpulist(s);
    if (all.empty()) return {};
    /* Prefer exact physical cores via thread_siblings_list (lowest CPU id per SMT core); works
     * across interleaved SMT and non-contiguous physical ranges. */
    std::vector<int> phys;
    bool have_topo = false;
    for (int cpu : all) {
        char path[128];
        std::snprintf(path, sizeof path,
                      "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        std::ifstream f(path);
        std::string ts;
        if (!std::getline(f, ts) || ts.empty()) continue;
        const std::vector<int> sibs = ct_parse_cpulist(ts);
        if (sibs.empty()) continue;
        have_topo = true;
        int min_cpu = sibs[0];
        for (int sc : sibs) if (sc < min_cpu) min_cpu = sc;
        if (cpu == min_cpu) phys.push_back(cpu);
    }
    if (have_topo && !phys.empty()) return phys;
    const std::vector<CtCpuRange> merged = ct_parse_cpu_ranges(s);
    if (merged.empty()) return {};
    for (long c = merged[0].lo; c <= merged[0].hi; ++c) phys.push_back((int)c);
    return phys;
}

int ct_numa_phys_count(int node) {
    return (int)ct_numa_phys_cpus(node).size();
}

/* A hybrid Intel host lists its core types under /sys/devices/cpu_core (P) and cpu_atom (E). The
 * tail's workers go on one type (RADIANCE_CPU_TAIL_CORES=e, the default, or p), the engine's own
 * host threads keep the other; empty on a host with one core type. */
std::vector<int> ct_hybrid_cpus() {
    auto rd = [](const char* p) {
        std::ifstream f(p);
        std::string s;
        std::getline(f, s);
        return ct_parse_cpulist(s);
    };
    const std::vector<int> pc = rd("/sys/devices/cpu_core/cpus");
    const std::vector<int> ec = rd("/sys/devices/cpu_atom/cpus");
    if (pc.empty() || ec.empty()) return {};
    const char* want = std::getenv("RADIANCE_CPU_TAIL_CORES");
    return want && (want[0] == 'p' || want[0] == 'P') ? pc : ec;
}
}  // namespace

int ct_worker_cpu(int rank, int nthr, int id, int base, int ncpus) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    int64_t cpu;
    if (base >= 0) {
        cpu = (int64_t)base + (int64_t)rank * nthr + id;
    } else if (nthr <= 8) {
        /* Rank r's workers on the top cores of CCD r (cpus 8r .. 8r+7), leaving the bottom ones. */
        cpu = (int64_t)rank * 8 + (8 - nthr) + id;
    } else {
        /* Beyond 8 threads per rank, stride by `nthr` so ranks never go negative or overlap. */
        cpu = (int64_t)rank * nthr + id;
    }
    if (cpu < 0 || cpu >= CPU_SETSIZE) return -1;
    if (ncpus > 0 && cpu >= ncpus) return -1;
    return (int)cpu;
}

unsigned long long ct_watchdog_ticks(int watchdog_ms, int wall_khz, unsigned long long* eff_khz) {
    const unsigned long long khz = wall_khz > 0 ? (unsigned long long)wall_khz : 100000ull;
    const unsigned long long ms = (unsigned long long)std::clamp(watchdog_ms, 1, 5000);
    if (eff_khz) *eff_khz = khz;
    return ms * khz;
}

std::shared_ptr<std::atomic<int>> ct_group_dead_acquire(const void* key) {
    if (!key) return std::make_shared<std::atomic<int>>(0);
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    auto& wp = g.map[key];
    if (auto sp = wp.lock()) return sp;
    auto sp = std::make_shared<std::atomic<int>>(0);
    wp = sp;
    return sp;
}

void ct_group_dead_release(const void* key, std::shared_ptr<std::atomic<int>>& sp) {
    if (!key) { sp.reset(); return; }
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    sp.reset();
    auto it = g.map.find(key);
    if (it != g.map.end() && it->second.expired()) g.map.erase(it);
}

void ct_stop_workers(CtState& x) {
    x.stop.store(true, std::memory_order_seq_cst);
    x.kick.fetch_add(1, std::memory_order_seq_cst);
    futex_wake_all(&x.kick);
    /* Thread 0 sets `go_stop`, increments `go`, and wakes helper threads before returning so
     * helpers cannot deadlock at a barrier on an in-flight layer or stall for 1 s in futex_wait. */
    for (auto& t : x.thr)
        if (t.joinable()) t.join();
    x.thr.clear();
}

/* The pool's main loop; `id` 0 waits for the mailbox. */
void ct_worker(CtState& x, int id) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-ct%d.%d", x.rank, id);
    pthread_setname_np(pthread_self(), nm);
    {
        const int base = env_int("RADIANCE_CPU_TAIL_CPU0", -1);
        const long ncpu_l = sysconf(_SC_NPROCESSORS_ONLN);
        const int ncpus = ncpu_l > 0 ? (int)std::min<long>(ncpu_l, INT_MAX) : 0;
        static const std::vector<int> hybrid = ct_hybrid_cpus();
        int cpu = -1;
        if (base < 0 && !hybrid.empty()) {
            cpu = ct_worker_cpu_list(hybrid, x.rank, x.nthr, id);
        } else if (base < 0 && ct_online_numa_nodes() >= 2) {
            const int node = x.rank % ct_online_numa_nodes();
            const std::vector<int> phys = ct_numa_phys_cpus(node);
            if ((int)phys.size() >= x.nthr && id >= 0 && id < x.nthr)
                cpu = phys[phys.size() - (size_t)x.nthr + (size_t)id];
            else
                cpu = ct_numa_phys_cpu_from_list(ct_numa_cpulist(node), x.nthr, id);
            if (cpu < 0) cpu = ct_worker_cpu(x.rank, x.nthr, id, base, ncpus);
        } else {
            cpu = ct_worker_cpu(x.rank, x.nthr, id, base, ncpus);
        }
        if (cpu >= 0) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cpu, &s);
            pthread_setaffinity_np(pthread_self(), sizeof s, &s);
        }
    }
    /* First-touch scratch buffers on this rank's NUMA node AFTER thread pinning (never on the
     * bring-up thread in ct_open()). Thread 0 executes before reading box->seq so helpers never
     * race with zeroing. */
    if (id == 0 && x.defer_scratch_zero) {
        x.a_q.zero();
        x.a_q_lo.zero();
        x.a_q_hi.zero();
        x.a_bias.zero();
        x.a_sc.zero();
        x.gbuf.zero();
        x.q_q.zero();
        x.q_q_lo.zero();
        x.q_q_hi.zero();
        x.q_bias.zero();
        x.q_sc.zero();
        x.defer_scratch_zero = false;
        x.scratch_ready.store(true, std::memory_order_release);
    }
    uint32_t last = 0;
    uint64_t epoch = 0;
    const int n_thr = x.nthr;
    const int isa = ct_isa();
    const int pf = ct_pf_mode();
    auto barrier = [&] {
        const uint64_t g = ++epoch;
        if (x.bar.fetch_add(1, std::memory_order_acq_rel) + 1 == g * (uint64_t)n_thr) {
            x.gen.store(g, std::memory_order_release);
        } else {
            for (int spin = 0; x.gen.load(std::memory_order_acquire) < g; ++spin) {
                _mm_pause();
                if (spin >= 64) {
                    _mm_pause();
                    _mm_pause();
                    _mm_pause();
                }
            }
        }
    };
    auto wake_helpers_stop = [&] {
        x.go_stop.store(true, std::memory_order_release);
        x.go.fetch_add(1, std::memory_order_seq_cst);
        futex_wake_all(&x.go);
    };
    for (;;) {
        uint32_t seq = 0;
        uint64_t t0 = 0;
        if (id == 0) {
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            CtBox* b = x.box;
            auto load_seq = [&] { return __atomic_load_n(&b->seq, __ATOMIC_ACQUIRE); };
            auto idle = [&] {
                if (!x.eng_idle.load(std::memory_order_acquire)) return;
                const uint64_t since = x.idle_since_ns.load(std::memory_order_acquire);
                const uint64_t now = rad_mono_ns();
                if (now < since || now - since < x.idle_ns) return;
                /* Asleep until a step is issued; the 1 s timeout only re-checks the mailbox. */
                x.t0_sleeping.store(1);
                bool slept = false;
                for (;;) {
                    const uint32_t k = x.kick.load();
                    if (!x.eng_idle.load() || load_seq() != last || x.stop.load()) break;
                    slept = true;
                    futex_wait(&x.kick, k, 1000);
                }
                x.t0_sleeping.store(0);
                if (slept) {
                    ++x.t0_sleeps;
                    if (load_seq() != last) ++x.t0_late;
                }
            };
            if (!ct_wait(&b->seq, [&] { return load_seq() != last; }, idle, x.stop)) {
                wake_helpers_stop();
                return;
            }
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            t0 = rad_mono_ns();
            seq = load_seq();
            /* The layer's work. */
            x.n_jobs = std::clamp<int>((int)b->n_jobs, 0, kCtMaxJobs);
            x.rows = std::clamp<int>((int)b->rows, 0, kCtMaxRows);
            x.top_k = b->top_k; x.layer = b->layer;
            x.n_embd = std::clamp<int>((int)b->n_embd, 0, kCtMaxEmbd);
            x.a_group = b->a_group == 256 ? 256 : 128;
            x.fmt = b->fmt;
            x.swiglu_step = b->swiglu_step;
            x.swiglu_limit = b->swiglu_limit;
            const CtLayer& L = x.layers[(size_t)std::clamp(x.layer, 0, kCtMaxLayers - 1)];
            x.wq[0] = L.wq[0]; x.wq[1] = L.wq[1]; x.wmax = L.wmax;
            int ti = 0, ia = 0, ib = 0, ic = 0;
            int total_fuse_tasks = 0;
            x.fuse_tasks.clear();
            for (int j = 0; j < x.n_jobs; ++j) {
                x.jobs[j] = b->jobs[j];
                const CtJob& jb = x.jobs[j];
                const int64_t fc_j = x.wq[jb.cls & 1];
                const int bpr = (int)(fc_j / 128);
                x.job_ti[j] = ti;
                x.item0[0][j] = ia;
                x.item0[1][j] = ib;
                x.item0[2][j] = ic;
                ia += (int)((2 * fc_j + kGuChunk - 1) / kGuChunk);
                ic += (x.n_embd + kDnChunk - 1) / kDnChunk;
                int j_nr = 0;
                for (int i = 0; i < jb.n && ti < kCtMaxSlots; ++i) {
                    const int row = jb.row0 + i;
                    if (row < 0 || row >= kCtMaxSlots) continue;
                    x.ti_row[ti] = row;
                    x.ti_job[ti] = j;
                    x.ti_tok[ti] = std::clamp(b->slot[row] / std::max(1, x.top_k), 0,
                                              std::max(0, x.rows - 1));
                    ++ti;
                    ++j_nr;
                }
                /* Phase B assigned per `ti` (one thread owns all `bpr` blocks of a row) to
                 * eliminate 5-way false sharing on `q_sc[ti * kCtQScStride + 0..bpr-1]`. */
                ib += j_nr;
                if (j_nr > 0) total_fuse_tasks += bpr;
            }
            const bool use_fuse = (x.fuse_ab_mode == 1) ||
                (x.fuse_ab_mode < 0 && x.rows > 16 && total_fuse_tasks >= 4 * n_thr);
            x.fuse_ab_now = use_fuse;
            if (use_fuse) {
                x.job_ti[x.n_jobs] = ti;
                for (int j = 0; j < x.n_jobs; ++j) {
                    const int j_nr = x.job_ti[j + 1] - x.job_ti[j];
                    if (j_nr <= 0) continue;
                    const int bpr = (int)(x.wq[x.jobs[j].cls & 1] / 128);
                    for (int blk = 0; blk < bpr; ++blk) x.fuse_tasks.push_back({ j, blk, j_nr });
                }
                std::sort(x.fuse_tasks.begin(), x.fuse_tasks.end(),
                          [](const CtFuseTask& a, const CtFuseTask& c) {
                              if (a.nr != c.nr) return a.nr > c.nr;
                              if (a.job != c.job) return a.job < c.job;
                              return a.blk < c.blk;
                          });
                ia = (int)x.fuse_tasks.size();
            }
            x.job_ti[x.n_jobs] = ti;
            x.item0[0][x.n_jobs] = ia;
            x.item0[1][x.n_jobs] = ib;
            x.item0[2][x.n_jobs] = ic;
            x.n_tail = ti;
            /* The activation rows, once: signed codes, per-lane bias (or lo/hi halves for w4nl64),
             * and scales. For rows > 8 with multiple workers, parallelize across the pool after
             * publishing `go` instead of running sequentially on thread 0. */
            const bool par_prep = x.rows > 8 && n_thr > 1;
            x.par_prep = par_prep;
            if (!par_prep) {
                const int nas = x.n_embd / x.a_group;
                for (int r = 0; r < x.rows; ++r) {
                    if (x.fmt == kCtFmtW4nl64) {
                        prep_w4_sel(isa, b->aq + (size_t)r * x.n_embd, x.n_embd,
                                    x.a_q_lo.data() + (size_t)r * (kCtMaxEmbd / 2),
                                    x.a_q_hi.data() + (size_t)r * (kCtMaxEmbd / 2));
                    } else {
                        prep_sel(isa, b->aq + (size_t)r * x.n_embd, x.n_embd,
                                 x.a_q.data() + (size_t)r * kCtMaxEmbd,
                                 x.a_bias.data() + (size_t)r * (kCtMaxEmbd / 8));
                    }
                    for (int s = 0; s < nas; ++s)
                        x.a_sc[(size_t)r * (kCtMaxEmbd / 128) + s] = b->as[(size_t)r * nas + s];
                }
            }
            x.n_items[0] = ia; x.n_items[1] = ib; x.n_items[2] = ic;
            for (int p = 0; p < 3; ++p) x.base[p] = x.items[p].load(std::memory_order_relaxed);
            /* The test hook: one late answer, which the merge must survive. */
            if (x.stall_layer >= 0 && !x.stalled && x.rank == 0 && x.layer == x.stall_layer &&
                x.n_layers >= x.stall_after) {
                x.stalled = true;
                RAD_WARN("rank %d: cpu tail TEST STALL (RADIANCE_CPU_TAIL_TEST_STALL): the workers "
                         "sleep %d ms at layer %d, mailbox %u", x.rank, x.stall_ms, x.layer, seq);
                std::this_thread::sleep_for(std::chrono::milliseconds(x.stall_ms));
            }
            x.last_go_ns.store(rad_mono_ns(), std::memory_order_release);
            x.go.store(seq, std::memory_order_seq_cst);
            if (x.sleepers.load(std::memory_order_seq_cst) > 0) futex_wake_all(&x.go);
        } else {
            auto idle = [&] {
                const uint64_t now = rad_mono_ns();
                const uint64_t last_go = x.last_go_ns.load(std::memory_order_acquire);
                if (now < last_go || now - last_go < x.idle_ns) return;
                x.sleepers.fetch_add(1, std::memory_order_seq_cst);
                while (x.go.load(std::memory_order_seq_cst) == last)
                    futex_wait(&x.go, last, 1000);
                x.sleepers.fetch_sub(1, std::memory_order_seq_cst);
            };
            if (!ct_wait(&x.go, [&] { return x.go.load(std::memory_order_acquire) != last; }, idle,
                         x.go_stop))
                return;
            if (x.go_stop.load(std::memory_order_acquire)) return;
            seq = x.go.load(std::memory_order_acquire);
        }
        last = seq;
        const int64_t wmax = x.wmax;
        const int n_embd = x.n_embd;
        const int ash = x.a_group == 256 ? 1 : 0;
        const int fmt = x.fmt;
        const float swiglu_lim = x.swiglu_limit;
        const bool swiglu_step = x.swiglu_step != 0 && swiglu_lim > 0.f;

        if (x.par_prep) {
            const int64_t r_lo = (int64_t)id * x.rows / n_thr;
            const int64_t r_hi = (int64_t)(id + 1) * x.rows / n_thr;
            const int nas = n_embd / x.a_group;
            const CtBox* b = x.box;
            for (int64_t r = r_lo; r < r_hi; ++r) {
                if (fmt == kCtFmtW4nl64) {
                    prep_w4_sel(isa, b->aq + (size_t)r * n_embd, n_embd,
                                x.a_q_lo.data() + (size_t)r * (kCtMaxEmbd / 2),
                                x.a_q_hi.data() + (size_t)r * (kCtMaxEmbd / 2));
                } else {
                    prep_sel(isa, b->aq + (size_t)r * n_embd, n_embd,
                             x.a_q.data() + (size_t)r * kCtMaxEmbd,
                             x.a_bias.data() + (size_t)r * (kCtMaxEmbd / 8));
                }
                for (int s = 0; s < nas; ++s)
                    x.a_sc[(size_t)r * (kCtMaxEmbd / 128) + s] = b->as[(size_t)r * nas + s];
            }
            barrier();
        }

        auto run_phase = [&](int p, auto&& fn) {
            const CtWorkSplit ws = ct_work_split(x.n_items[p], n_thr, id);
            for (int64_t k = ws.static_lo; k < ws.static_hi; ++k) fn(k);
            if (ws.steal_start < ws.total) {
                for (;;) {
                    const int64_t d = (int64_t)(x.items[p].fetch_add(1, std::memory_order_relaxed) -
                                                x.base[p]);
                    const int64_t k = ws.steal_start + d;
                    if (k >= ws.total) break;
                    fn(k);
                }
            }
        };

        constexpr int kNrTile = 64;
        auto run_gate_up_range = [&](int j, int64_t n0, int64_t n1) {
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            const int nb = n_embd / 128;
            for (int r0 = 0; r0 < nr; r0 += kNrTile) {
                const int rcnt = std::min(nr - r0, kNrTile);
                float out[kNrTile];
                if (fmt == kCtFmtW4nl64) {
                    const int8_t* aq_lo[kNrTile];
                    const int8_t* aq_hi[kNrTile];
                    const float* asc[kNrTile];
                    for (int r = 0; r < rcnt; ++r) {
                        const int t = x.ti_tok[x.job_ti[j] + r0 + r];
                        aq_lo[r] = x.a_q_lo.data() + (size_t)t * (kCtMaxEmbd / 2);
                        aq_hi[r] = x.a_q_hi.data() + (size_t)t * (kCtMaxEmbd / 2);
                        asc[r] = x.a_sc.data() + (size_t)t * (kCtMaxEmbd / 128);
                    }
                    const uint8_t* W = (const uint8_t*)(uintptr_t)jb.gu;
                    const uint8_t* S = (const uint8_t*)(uintptr_t)jb.gus;
                    const int64_t w_stride = n_embd / 2;
                    const int64_t s_stride = n_embd / 64;
                    int64_t n = n0;
                    if (isa == 2 || isa == 3) {
                        if (rcnt >= 5) {
                            for (; n < n1; ++n) {
                                if (pf != 0 && nb > 4 && n + 1 < n1) {
                                    const uint8_t* wp = W + (n + 1) * w_stride;
                                    for (int off = 0; off < 256 && off < w_stride; off += 64)
                                        ct_prefetch_line(wp + off, pf);
                                    ct_prefetch_line(S + (n + 1) * s_stride, pf);
                                }
                                dot_any_w4nl64_avx512bw(W + n * w_stride, S + n * s_stride, nb,
                                                        aq_lo, aq_hi, asc, ash, rcnt, out);
                                const int64_t col = (n / fc) * wmax + (n % fc);
                                for (int r = 0; r < rcnt; ++r)
                                    x.gbuf[(size_t)(x.job_ti[j] + r0 + r) * (2 * kCtMaxFf) + col] =
                                        bfr(out[r]);
                            }
                        } else if (rcnt >= 3) {
                            float out2[2 * kNrTile];
                            for (; n + 2 <= n1; n += 2) {
                                if (pf != 0 && nb > 4 && n + 2 < n1) {
                                    for (int m = 0; m < 2 && n + 2 + m < n1; ++m) {
                                        const uint8_t* wp = W + (n + 2 + m) * w_stride;
                                        for (int off = 0; off < 256 && off < w_stride; off += 64)
                                            ct_prefetch_line(wp + off, pf);
                                        ct_prefetch_line(S + (n + 2 + m) * s_stride, pf);
                                    }
                                }
                                dot_any_2w_w4nl64_avx512bw(W + n * w_stride, w_stride,
                                                           S + n * s_stride, s_stride, nb, aq_lo,
                                                           aq_hi, asc, ash, rcnt, out2, kNrTile);
                                for (int m = 0; m < 2; ++m) {
                                    const int64_t nm = n + m;
                                    const int64_t col = (nm / fc) * wmax + (nm % fc);
                                    for (int r = 0; r < rcnt; ++r)
                                        x.gbuf[(size_t)(x.job_ti[j] + r0 + r) * (2 * kCtMaxFf) +
                                               col] = bfr(out2[m * kNrTile + r]);
                                }
                            }
                        } else {
                            float out4[4 * kNrTile];
                            for (; n + 4 <= n1; n += 4) {
                                if (pf != 0 && nb > 4 && n + 4 < n1) {
                                    for (int m = 0; m < 4 && n + 4 + m < n1; ++m) {
                                        const uint8_t* wp = W + (n + 4 + m) * w_stride;
                                        for (int off = 0; off < 256 && off < w_stride; off += 64)
                                            ct_prefetch_line(wp + off, pf);
                                        ct_prefetch_line(S + (n + 4 + m) * s_stride, pf);
                                    }
                                }
                                dot_any_4w_w4nl64_avx512bw(W + n * w_stride, w_stride,
                                                           S + n * s_stride, s_stride, nb, aq_lo,
                                                           aq_hi, asc, ash, rcnt, out4, kNrTile);
                                for (int m = 0; m < 4; ++m) {
                                    const int64_t nm = n + m;
                                    const int64_t col = (nm / fc) * wmax + (nm % fc);
                                    for (int r = 0; r < rcnt; ++r)
                                        x.gbuf[(size_t)(x.job_ti[j] + r0 + r) * (2 * kCtMaxFf) +
                                               col] = bfr(out4[m * kNrTile + r]);
                                }
                            }
                        }
                    }
                    for (; n < n1; ++n) {
                        dot_w4_sel(isa, W + n * w_stride, S + n * s_stride, nb, aq_lo, aq_hi, asc,
                                   ash, rcnt, out);
                        const int64_t col = (n / fc) * wmax + (n % fc);
                        for (int r = 0; r < rcnt; ++r)
                            x.gbuf[(size_t)(x.job_ti[j] + r0 + r) * (2 * kCtMaxFf) + col] =
                                bfr(out[r]);
                    }
                } else {
                    const int8_t* aq[kNrTile];
                    const int32_t* abias[kNrTile];
                    const float* asc[kNrTile];
                    for (int r = 0; r < rcnt; ++r) {
                        const int t = x.ti_tok[x.job_ti[j] + r0 + r];
                        aq[r] = x.a_q.data() + (size_t)t * kCtMaxEmbd;
                        abias[r] = x.a_bias.data() + (size_t)t * (kCtMaxEmbd / 8);
                        asc[r] = x.a_sc.data() + (size_t)t * (kCtMaxEmbd / 128);
                    }
                    const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
                    const uint16_t* S = (const uint16_t*)(uintptr_t)jb.gus;
                    for (int64_t n = n0; n < n1; ++n) {
                        dot_sel(isa, W + n * n_embd, S + n * nb, nb, aq, abias, asc, ash, rcnt,
                                out);
                        const int64_t col = (n / fc) * wmax + (n % fc);
                        for (int r = 0; r < rcnt; ++r)
                            x.gbuf[(size_t)(x.job_ti[j] + r0 + r) * (2 * kCtMaxFf) + col] =
                                bfr(out[r]);
                    }
                }
            }
        };

        auto run_phase_b_block = [&](int ti, int blk) {
            const int64_t b0 = (int64_t)blk * 128;
            const float* g = x.gbuf.data() + (size_t)ti * (2 * kCtMaxFf);
            alignas(64) float v[128];
            alignas(64) int8_t q[128];
            float* sc_slot = &x.q_sc[(size_t)ti * kCtQScStride + (size_t)blk];
            if (isa == 2 || isa == 3) {
                swiglu_128_avx512f(g + b0, g + wmax + b0, swiglu_step, swiglu_lim, v);
                fwht128_quant_avx512f(v, q, sc_slot);
            } else {
                for (int i = 0; i < 128; ++i) {
                    const float gt = g[b0 + i], up = g[wmax + b0 + i];
                    float gv = gt / (1.0f + std::exp(-gt));
                    float uv = up;
                    if (swiglu_step) {
                        if (gv > swiglu_lim) gv = swiglu_lim;
                        uv = std::clamp(uv, -swiglu_lim, swiglu_lim);
                    } else if (swiglu_lim > 0.f) {
                        const float gc = std::min(gt, swiglu_lim);
                        gv = gc / (1.0f + std::exp(-gc));
                        uv = std::clamp(uv, -swiglu_lim, swiglu_lim);
                    }
                    v[i] = bfr(gv * uv);
                }
                fwht128(v);
                float amax = 0.f;
                for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v[i]));
                const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = 1.0f / sc;
                for (int i = 0; i < 128; ++i) {
                    float c = v[i] * inv;
                    c = c > 127.f ? 127.f : (c < -127.f ? -127.f : c);
                    q[i] = (int8_t)std::nearbyint(c);
                }
                *sc_slot = sc;
            }
            if (fmt == kCtFmtW4nl64) {
                prep_w4_sel(isa, q, 128,
                            x.q_q_lo.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk * 64,
                            x.q_q_hi.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk * 64);
            } else {
                prep_sel(isa, q, 128,
                         x.q_q.data() + (size_t)ti * kCtMaxFf + (size_t)blk * 128,
                         x.q_bias.data() + (size_t)ti * (kCtMaxFf / 8) + (size_t)blk * 16);
            }
        };

        if (x.fuse_ab_now) {
            /* Fused Phase A+B (RADIANCE_CPU_TAIL_FUSE_AB=1 or auto when rows>16 and
             * tasks>=4*nthr): dynamic LPT-sorted (job, blk) tasks run 128 gate + 128 up rows
             * and immediately execute silu*up -> FWHT128 -> int8 quant in L1d, removing Phase B
             * and one global barrier. */
            const int64_t total = x.n_items[0];
            for (;;) {
                const int64_t k = (int64_t)(x.items[0].fetch_add(1, std::memory_order_relaxed) -
                                            x.base[0]);
                if (k >= total) break;
                const CtFuseTask task = x.fuse_tasks[(size_t)k];
                const int j = task.job;
                const int64_t fc = x.wq[x.jobs[j].cls & 1];
                const int64_t b0 = (int64_t)task.blk * 128;
                run_gate_up_range(j, b0, b0 + 128);
                run_gate_up_range(j, fc + b0, fc + b0 + 128);
                const int ti0 = x.job_ti[j], ti1 = x.job_ti[j + 1];
                for (int ti = ti0; ti < ti1; ++ti) run_phase_b_block(ti, task.blk);
            }
            barrier();
        } else {
            /* Phase A: gate_up, items of kGuChunk weight rows of one job. */
            run_phase(0, [&](int64_t k) {
                int j = 0;
                while (j + 1 < x.n_jobs && x.item0[0][j + 1] <= k) ++j;
                const int64_t fc = x.wq[x.jobs[j].cls & 1];
                const int64_t n0 = (k - x.item0[0][j]) * kGuChunk;
                const int64_t n1 = std::min<int64_t>(n0 + kGuChunk, 2 * fc);
                run_gate_up_range(j, n0, n1);
            });
            barrier();

            /* Phase B: per tail row `ti`, process all 128-element blocks sequentially on one
             * thread so `q_sc[ti * kCtQScStride + 0..bpr-1]` never suffers 5-way false sharing. */
            run_phase(1, [&](int64_t k) {
                const int ti = (int)k;
                const int j = x.ti_job[ti];
                const int64_t fc = x.wq[x.jobs[j].cls & 1];
                const int bpr = (int)(fc / 128);
                for (int blk = 0; blk < bpr; ++blk) run_phase_b_block(ti, blk);
            });
            barrier();
        }

        /* Phase C: down, items of kDnChunk weight rows of one job, bf16 rows packed into an
         * L1-resident contiguous tile before memcpy to pinned `x.plane`, avoiding 8 KiB-strided
         * 2-byte stores to pinned host RAM. */
        alignas(64) uint16_t pack[kNrTile][kDnChunk];
        run_phase(2, [&](int64_t k) {
            int j = 0;
            while (j + 1 < x.n_jobs && x.item0[2][j + 1] <= k) ++j;
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const int nb = (int)(fc / 128);
            const int64_t n0 = (k - x.item0[2][j]) * kDnChunk;
            const int64_t n1 = std::min<int64_t>(n0 + kDnChunk, n_embd);
            const size_t copy_bytes = (size_t)(n1 - n0) * sizeof(uint16_t);
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            for (int r0 = 0; r0 < nr; r0 += kNrTile) {
                const int rcnt = std::min(nr - r0, kNrTile);
                float out[kNrTile];
                if (fmt == kCtFmtW4nl64) {
                    const int8_t* aq_lo[kNrTile];
                    const int8_t* aq_hi[kNrTile];
                    const float* asc[kNrTile];
                    for (int r = 0; r < rcnt; ++r) {
                        const int ti = x.job_ti[j] + r0 + r;
                        aq_lo[r] = x.q_q_lo.data() + (size_t)ti * (kCtMaxFf / 2);
                        aq_hi[r] = x.q_q_hi.data() + (size_t)ti * (kCtMaxFf / 2);
                        asc[r] = x.q_sc.data() + (size_t)ti * kCtQScStride;
                    }
                    const uint8_t* W = (const uint8_t*)(uintptr_t)jb.dn;
                    const uint8_t* S = (const uint8_t*)(uintptr_t)jb.dns;
                    const int64_t w_stride = fc / 2;
                    const int64_t s_stride = fc / 64;
                    auto prefetch_dn_row = [&](int64_t row_ahead) {
                        const uint8_t* wp = W + row_ahead * w_stride;
                        const uint8_t* sp_ahead = S + row_ahead * s_stride;
                        for (int64_t off = 0; off < w_stride; off += 64)
                            ct_prefetch_line(wp + off, pf);
                        for (int64_t soff = 0; soff < s_stride; soff += 64)
                            ct_prefetch_line(sp_ahead + soff, pf);
                    };
                    int64_t n = n0;
                    if (isa == 2 || isa == 3) {
                        if (rcnt >= 5) {
                            for (; n < n1; ++n) {
                                if (pf != 0 && n + 2 < n1) prefetch_dn_row(n + 2);
                                dot_any_w4nl64_avx512bw(W + n * w_stride, S + n * s_stride, nb,
                                                        aq_lo, aq_hi, asc, 0, rcnt, out);
                                const int64_t col = n - n0;
                                for (int r = 0; r < rcnt; ++r)
                                    pack[r][col] = rad_f32_to_bf16(out[r]);
                            }
                        } else if (rcnt >= 3) {
                            float out2[2 * kNrTile];
                            for (; n + 2 <= n1; n += 2) {
                                if (pf != 0) {
                                    const int64_t ahead = nb <= 4 ? n + 4 : n + 2;
                                    for (int m = 0; m < 2 && ahead + m < n1; ++m)
                                        prefetch_dn_row(ahead + m);
                                }
                                dot_any_2w_w4nl64_avx512bw(W + n * w_stride, w_stride,
                                                           S + n * s_stride, s_stride, nb, aq_lo,
                                                           aq_hi, asc, 0, rcnt, out2, kNrTile);
                                const int64_t col = n - n0;
                                for (int m = 0; m < 2; ++m)
                                    for (int r = 0; r < rcnt; ++r)
                                        pack[r][col + m] = rad_f32_to_bf16(out2[m * kNrTile + r]);
                            }
                        } else {
                            float out4[4 * kNrTile];
                            for (; n + 4 <= n1; n += 4) {
                                if (pf != 0) {
                                    const int64_t ahead = nb <= 4 ? n + 8 : n + 4;
                                    for (int m = 0; m < 4 && ahead + m < n1; ++m)
                                        prefetch_dn_row(ahead + m);
                                }
                                dot_any_4w_w4nl64_avx512bw(W + n * w_stride, w_stride,
                                                           S + n * s_stride, s_stride, nb, aq_lo,
                                                           aq_hi, asc, 0, rcnt, out4, kNrTile);
                                const int64_t col = n - n0;
                                for (int m = 0; m < 4; ++m)
                                    for (int r = 0; r < rcnt; ++r)
                                        pack[r][col + m] = rad_f32_to_bf16(out4[m * kNrTile + r]);
                            }
                        }
                    }
                    for (; n < n1; ++n) {
                        dot_w4_sel(isa, W + n * w_stride, S + n * s_stride, nb, aq_lo, aq_hi, asc,
                                   0, rcnt, out);
                        const int64_t col = n - n0;
                        for (int r = 0; r < rcnt; ++r)
                            pack[r][col] = rad_f32_to_bf16(out[r]);
                    }
                } else {
                    const int8_t* aq[kNrTile];
                    const int32_t* abias[kNrTile];
                    const float* asc[kNrTile];
                    for (int r = 0; r < rcnt; ++r) {
                        const int ti = x.job_ti[j] + r0 + r;
                        aq[r] = x.q_q.data() + (size_t)ti * kCtMaxFf;
                        abias[r] = x.q_bias.data() + (size_t)ti * (kCtMaxFf / 8);
                        asc[r] = x.q_sc.data() + (size_t)ti * kCtQScStride;
                    }
                    const int8_t* W = (const int8_t*)(uintptr_t)jb.dn;
                    const uint16_t* S = (const uint16_t*)(uintptr_t)jb.dns;
                    for (int64_t n = n0; n < n1; ++n) {
                        dot_sel(isa, W + n * fc, S + n * nb, nb, aq, abias, asc, 0, rcnt, out);
                        const int64_t col = n - n0;
                        for (int r = 0; r < rcnt; ++r)
                            pack[r][col] = rad_f32_to_bf16(out[r]);
                    }
                }
                for (int r = 0; r < rcnt; ++r) {
                    uint16_t* dst = x.plane + (size_t)x.ti_row[x.job_ti[j] + r0 + r] * n_embd + n0;
                    std::memcpy(dst, pack[r], copy_bytes);
                }
            }
        });
        barrier();

        if (id == 0) {
            _mm_sfence();
            __atomic_store_n(x.done, seq, __ATOMIC_RELEASE);
            const uint64_t t1 = rad_mono_ns();
            ++x.n_layers;
            x.n_jobs_tot += (uint64_t)x.n_jobs;
            x.n_rows_tot += (uint64_t)x.n_tail;
            for (int j = 0; j < x.n_jobs; ++j) {
                const int64_t fc = x.wq[x.jobs[j].cls & 1];
                const uint64_t elems = (uint64_t)(2 * fc * n_embd + (int64_t)n_embd * fc);
                x.bytes_tot += (fmt == kCtFmtW4nl64) ? (elems * 33 / 64) : (elems * 33 / 32);
            }
            x.busy_us += (double)(t1 - t0) * 1e-3;
            if (t1 - x.last_log_ns > 20000000000ull) {
                x.last_log_ns = t1;
                const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
                RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts and %.2f rows a layer, "
                         "%.1f us a layer, %.1f GB/s; merge timeouts %llu; idle sleeps %llu, "
                         "late wakes %llu%s",
                         x.rank, (unsigned long long)x.n_layers,
                         (double)x.n_jobs_tot / (double)x.n_layers,
                         (double)x.n_rows_tot / (double)x.n_layers, x.busy_us / (double)x.n_layers,
                         x.busy_us > 0 ? (double)x.bytes_tot / (x.busy_us * 1e3) : 0.0,
                         (unsigned long long)x.hst->timeouts, (unsigned long long)x.t0_sleeps,
                         (unsigned long long)x.t0_late, "");
                if (x.check)
                    RAD_INFO("rank %d: cpu tail check: %llu rows against the card, rel l2 %.3e, "
                             "max abs %.3e", x.rank, (unsigned long long)x.hst->checked_rows, rel,
                             x.hst->max_abs);
            }
        }
    }
}

void Ctx::ct_open(const uint64_t* lo, const uint64_t* hi, int n) {
    if (ct_ || device_is_host()) return;
#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
    /* The post/merge kernels are HIP-only. */
    (void)lo; (void)hi; (void)n;
#else
    const int isa = ct_isa();
    if (isa == 0) {
        RAD_WARN("rank %d: cpu tail off: the host has neither AVX-512 nor AVX-VNNI", rank_);
        return;
    }
    RAD_INFO("rank %d: cpu tail: %s kernels", rank_,
             isa == 2 ? "AVX-512 VNNI" : isa == 3 ? "AVX-512 BW" : "AVX-VNNI (256-bit)");
    auto x = std::make_unique<CtState>();
    x->rank = rank_;
    int def_thr = 7;
    if (ct_online_numa_nodes() >= 2) {
        const int phys = ct_numa_phys_count(rank_ % ct_online_numa_nodes());
        if (phys >= 12) def_thr = std::clamp(phys - 4, 7, 24);
    }
    x->nthr = std::clamp(env_int("RADIANCE_CPU_TAIL_THREADS", def_thr), 1, 32);
    x->cap = std::clamp(env_int("RADIANCE_CPU_TAIL_MAX", kCtMaxJobs), 0, kCtMaxJobs);
    x->gpu_share = std::clamp(env_int("RADIANCE_CPU_TAIL_GPU_SHARE", 0), 0, 4);
    x->gpu_share_min_host = std::max(1, env_int("RADIANCE_CPU_TAIL_GPU_SHARE_MIN_HOST", 5));
    x->prefill_max_exp_rows = std::max(0, env_int("RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS", 0));
    x->check = env_int("RADIANCE_CPU_TAIL_CHECK", 0) != 0;
    {
        const char* fab = std::getenv("RADIANCE_CPU_TAIL_FUSE_AB");
        if (!fab || !*fab) x->fuse_ab_mode = -1;
        else if (std::atoi(fab) == 0) x->fuse_ab_mode = 0;
        else x->fuse_ab_mode = 1;
    }
    x->idle_ns = (uint64_t)std::max(1, env_int("RADIANCE_CPU_TAIL_IDLE_MS", 50)) * 1000000ull;
    x->stall_layer = env_int("RADIANCE_CPU_TAIL_TEST_STALL", -1);
    x->stall_after = (uint64_t)std::max(0, env_int("RADIANCE_CPU_TAIL_TEST_STALL_AFTER", 20000));
    const int watchdog_ms = env_int("RADIANCE_CPU_TAIL_WATCHDOG_MS", 2000);
    x->max_timeouts = std::max(1, env_int("RADIANCE_CPU_TAIL_MAX_TIMEOUTS", 3));
    if (n > kCtMaxPools)
        RAD_WARN("rank %d: cpu tail: %d pool extents exceed kCtMaxPools %d; truncating",
                 rank_, n, kCtMaxPools);
    uint64_t pool_tot_b = 0, pool_max_b = 0;
    for (int i = 0; i < n && x->pools.n < kCtMaxPools; ++i) {
        if (hi[i] <= lo[i]) continue;
        const uint64_t sz = hi[i] - lo[i];
        pool_tot_b += sz;
        if (sz > pool_max_b) pool_max_b = sz;
        x->pools.lo[x->pools.n] = lo[i];
        x->pools.hi[x->pools.n] = hi[i];
        ++x->pools.n;
    }
    if (x->pools.n == 0) return;
    RAD_INFO("rank %d: cpu tail: covering %d pool extent(s), total %.2f GiB (largest %.2f GiB)",
             rank_, x->pools.n, (double)pool_tot_b / (1024.0 * 1024.0 * 1024.0),
             (double)pool_max_b / (1024.0 * 1024.0 * 1024.0));
    if (rad_dev_set(device_) < 0) return;
    x->limit = ct_watchdog_ticks(watchdog_ms, rad_ct_wall_clock_khz(device_), &x->wall_khz);
    const int ct_nodes = ct_online_numa_nodes();
    struct PinnedNumaGuard {
        PinnedNumaGuard(int node) { ::rad_dev_set_pinned_numa_override(node); }
        ~PinnedNumaGuard() { ::rad_dev_set_pinned_numa_override(-1); }
    } pin_numa(ct_nodes >= 2 ? (rank_ % ct_nodes) : -1);
    x->box   = (CtBox*)rad_dev_alloc((int64_t)sizeof(CtBox), RAD_MEM_HOST_PINNED);
    x->done  = (uint32_t*)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
    x->plane = (uint16_t*)rad_dev_alloc((int64_t)kCtMaxSlots * kCtMaxEmbd * 2, RAD_MEM_HOST_PINNED);
    x->maps  = (void**)rad_dev_alloc((int64_t)kCtMaxLayers * kCtMaxNe * 4 * 8, RAD_MEM_HOST_PINNED);
    x->hst   = (CtStats*)rad_dev_alloc((int64_t)sizeof(CtStats), RAD_MEM_HOST_PINNED);
    x->ctl   = (CtCtl*)rad_dev_alloc((int64_t)sizeof(CtCtl), RAD_MEM_DEVICE);
    x->fb    = (float*)rad_dev_alloc((int64_t)kCtMaxSlots * 2 * kCtFbFf * 4, RAD_MEM_DEVICE);
    const bool ok = x->box && x->done && x->plane && x->maps && x->hst && x->ctl && x->fb &&
                    rad_dev_device_ptr(x->box) == (void*)x->box &&
                    rad_dev_device_ptr((void*)(uintptr_t)x->pools.lo[0]) ==
                        (void*)(uintptr_t)x->pools.lo[0] &&
                    rad_memset_async(x->ctl, 0, sizeof(CtCtl), stream_) >= 0 &&
                    rad_stream_sync(stream_) >= 0;
    if (!ok) {
        RAD_WARN("rank %d: cpu tail off: no pinned memory for it, or the card does not address "
                 "the host pool at its host address", rank_);
        ct_free(*x);
        return;
    }
    std::memset((void*)x->box, 0, sizeof(CtBox));
    std::memset(x->done, 0, 64);
    std::memset(x->plane, 0, (size_t)kCtMaxSlots * kCtMaxEmbd * 2);
    std::memset((void*)x->maps, 0, (size_t)kCtMaxLayers * kCtMaxNe * 4 * 8);
    std::memset((void*)x->hst, 0, sizeof(CtStats));
    x->layers.resize(kCtMaxLayers);
    /* Allocate scratch without zeroing/first-touching on the bring-up thread. When dual-NUMA is
     * active, bind virtual ranges to `rank % numa_nodes` via raw SYS_mbind, and defer zeroing
     * (first-touch) to ct_worker thread 0 right after pthread_setaffinity_np. */
    const int numa_nodes = ct_online_numa_nodes();
    const int numa_node = numa_nodes >= 2 ? (rank_ % numa_nodes) : -1;
    x->a_q.alloc_numa((size_t)kCtMaxRows * kCtMaxEmbd, numa_node);
    x->a_q_lo.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 2), numa_node);
    x->a_q_hi.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 2), numa_node);
    x->a_bias.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 8), numa_node);
    x->a_sc.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 128), numa_node);
    x->gbuf.alloc_numa((size_t)kCtMaxSlots * 2 * kCtMaxFf, numa_node);
    x->q_q.alloc_numa((size_t)kCtMaxSlots * kCtMaxFf, numa_node);
    x->q_q_lo.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 2), numa_node);
    x->q_q_hi.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 2), numa_node);
    x->q_bias.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 8), numa_node);
    x->q_sc.alloc_numa((size_t)kCtMaxSlots * kCtQScStride, numa_node);
    x->defer_scratch_zero = true;
    x->scratch_ready.store(false, std::memory_order_relaxed);
    x->last_log_ns = rad_mono_ns();
    x->group_key = registry_;
    x->group_dead = ct_group_dead_acquire(x->group_key);
    CtState* xs = x.get();
    RAD_INFO("rank %d: cpu tail armed (int8 / w4nl64 rotated experts): %d workers once a layer binds, at "
             "most %d experts a layer%s, %d pool range(s), gpu_share %d (min_host %d), "
             "prefill_max_exp_rows %d, "
             "workers block after %llu ms idle, watchdog %llu ms (%llu kHz wall clock) then the "
             "card recomputes, off after %d timeouts%s",
             rank_, xs->nthr, xs->cap, xs->check ? ", CHECK mode (the card computes them too)" : "",
             xs->pools.n, xs->gpu_share, xs->gpu_share_min_host, xs->prefill_max_exp_rows,
             (unsigned long long)(xs->idle_ns / 1000000ull),
             xs->limit / xs->wall_khz, xs->wall_khz, xs->max_timeouts,
             xs->stall_layer >= 0 ? fmt(", TEST STALL armed at layer %d after %llu layers",
                                        xs->stall_layer, (unsigned long long)xs->stall_after).c_str()
                                  : "");
    ct_ = std::move(x);
#endif
}

void Ctx::ct_free(CtState& x) {
    for (void* p : { (void*)x.box, (void*)x.done, (void*)x.plane, (void*)x.maps, (void*)x.hst })
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (x.ctl) rad_dev_free(x.ctl, RAD_MEM_DEVICE);
    if (x.fb) rad_dev_free(x.fb, RAD_MEM_DEVICE);
}

void Ctx::ct_close() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (stream_) rad_stream_sync(stream_);
    if (lane1_) rad_stream_sync(lane1_);
    ct_stop_workers(x);
    if (x.n_layers) {
        const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
        RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts a layer, %.1f us a layer, merge "
                 "timeouts %llu; check rows %llu rel l2 %.3e max abs %.3e", x.rank,
                 (unsigned long long)x.n_layers, (double)x.n_jobs_tot / (double)x.n_layers,
                 x.busy_us / (double)x.n_layers, (unsigned long long)x.hst->timeouts,
                 (unsigned long long)x.hst->checked_rows, rel, x.hst->max_abs);
    }
    ct_group_dead_release(x.group_key, x.group_dead);
    ct_free(x);
    ct_.reset();
}

/* The layer's map from expert place to its four table entries; false until every table is bound.
 * Host memory only, so it may run inside a recorded pass. */
bool Ctx::ct_bind(int layer, const RadCpuTail& d) {
    CtState& x = *ct_;
    void** map = x.maps + (size_t)layer * kCtMaxNe * 4;
    bool all = true;
    int64_t n_usable = 0;
    for (int64_t e = 0; e < d.n_reg; ++e) {
        void** ent[4] = {};
        int32_t part_slots[4] = { -1, -1, -1, -1 };
        const int64_t fc = d.wq[e & 1];
        bool usable = fc > 0 && d.n_embd > 0 && program_ != nullptr;
        for (int k = 0; k < 4 && usable; ++k) {
            const rad_weight w = d.parts[e * 4 + k];
            if (!w || (size_t)w >= program_->weights.size()) {
                usable = false;
                break;
            }
            if ((size_t)w >= wmemb_head_.size() || wmemb_head_[w] < 0) {
                all = false;
                usable = false;
                break;
            }
            /* Plain row-major int8 codes + bf16 1x128 scales (fmt == 0), or r4d.moew4nh64.w
             * nibbles + r4d.moew4nh64.s fp8_e4m3 1x64 scales (fmt == 1). */
            const WeightInfo& wi = program_->weights[(size_t)w];
            const int64_t got_b = wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
            if (d.fmt == kCtFmtW4nl64) {
                const int64_t want_b = (k == 0) ? (fc * d.n_embd)
                                     : (k == 1) ? (2 * fc * (d.n_embd / 64))
                                     : (k == 2) ? (d.n_embd * (fc / 2))
                                                : (d.n_embd * (fc / 64));
                const bool ok_part = (k == 0 || k == 2)
                                         ? (wi.layout_tag == "r4d.moew4nh64.w")
                                         : (wi.layout_tag == "r4d.moew4nh64.s" &&
                                            wi.decl.dtype == (uint32_t)RAD_F8E4M3);
                if (!ok_part || got_b != want_b) {
                    usable = false;
                    break;
                }
            } else {
                const uint32_t want_dt = (k == 0 || k == 2) ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16;
                const int64_t want_b = (k == 0) ? (2 * fc * d.n_embd)
                                     : (k == 1) ? (2 * fc * (d.n_embd / 128) * 2)
                                     : (k == 2) ? (d.n_embd * fc)
                                                : (d.n_embd * (fc / 128) * 2);
                if (!wi.layout_tag.empty() || wi.decl.dtype != want_dt || got_b != want_b) {
                    usable = false;
                    break;
                }
            }
            const WMemb& m = wmemb_[(size_t)wmemb_head_[w]];
            if (m.next >= 0) { usable = false; break; }
            const WeightTable& t = wtabs_[(size_t)m.slot];
            if (!t.dev || !t.checked) { all = false; usable = false; break; }
            ent[k] = (void**)t.dev + m.entry;
            part_slots[k] = m.slot;
        }
        if (usable) {
            ++n_usable;
            std::vector<int32_t>& sl = x.layers[(size_t)layer].slots;
            for (int k = 0; k < 4; ++k)
                if (part_slots[k] >= 0 && std::find(sl.begin(), sl.end(), part_slots[k]) == sl.end())
                    sl.push_back(part_slots[k]);
        }
        for (int k = 0; k < 4; ++k)
            __atomic_store_n(&map[e * 4 + k], usable ? (void*)ent[k] : nullptr, __ATOMIC_RELAXED);
    }
    if (all && !x.started)
        RAD_INFO("rank %d: cpu tail: bound layer %d (%lld/%lld experts usable, fmt=%d)",
                 rank_, layer, (long long)n_usable, (long long)d.n_reg, d.fmt);
    return all;
}

/* True when any weight table of `layer` has pending residency changes to refresh ahead of ct_post. */
bool Ctx::ct_layer_dirty(int layer) const {
    if (!ct_ || layer < 0 || (size_t)layer >= ct_->layers.size()) return false;
    for (int32_t s : ct_->layers[(size_t)layer].slots) {
        if (s >= 0 && (size_t)s < wtabs_.size()) {
            const WeightTable& t = wtabs_[(size_t)s];
            if (t.checked && t.dev && (t.full || !t.pend.empty())) return true;
        }
    }
    return false;
}

/* table_refresh's patch walk batched across all weight tables of `layer` for ct_post, which runs
 * ahead of the GEMM that owns them: an entry with no pointer yet (an unstaged file-tier unit) is
 * written null so ct_post leaves that expert on the card instead of failing the step; pending
 * entries stay pending so the GEMM's own refresh after the stager patches them again. */
int Ctx::ct_refresh_layer_live(int layer) {
    if (!ct_ || layer < 0 || (size_t)layer >= ct_->layers.size()) return RAD_OK;
    WtabBatch b;
    for (int32_t s : ct_->layers[(size_t)layer].slots) {
        if (s < 0 || (size_t)s >= wtabs_.size()) continue;
        WeightTable& t = wtabs_[(size_t)s];
        if (!t.checked || !t.dev || (!t.full && t.pend.empty())) continue;
        const size_t slot = (size_t)s;
        auto one = [&](int64_t e) -> int {
            if (e < 0 || e >= t.n) return RAD_OK;
            void* p = resolve_weight((rad_weight)(t.first + e));   /* null: not staged yet */
            for (uint32_t i = 0; i < b.patch.n; ++i)
                if (b.slot[i] == slot && b.ent[i] == e) { b.patch.val[i] = p; return RAD_OK; }
            if (t.cur[(size_t)e] == p) return RAD_OK;
            const uint32_t k = b.patch.n;
            b.patch.dst[k] = static_cast<void**>(t.dev) + e;
            b.patch.val[k] = p;
            b.slot[k] = slot;
            b.ent[k] = e;
            if (++b.patch.n == (uint32_t)kWtabPatch) RAD_TRY(wtab_dispatch(b));
            return RAD_OK;
        };
        if (t.full) {
            for (int64_t e = 0; e < t.n; ++e) RAD_TRY(one(e));
        } else {
            for (int32_t e : t.pend) RAD_TRY(one(e));
        }
    }
    return wtab_dispatch(b);
}

/* All weight tables of `layer` brought up to the mover's residency ahead of the post, recorded on
 * a tape as a single kTapeCtLayerTable step (68 cuts instead of 272, single WtabBatch dispatch). */
int Ctx::ct_refresh_layer(int layer, const std::vector<int32_t>& slots) {
    if (slots.empty()) return RAD_OK;
    if (rec_) {
        tape_cut();
        TapeStep st;
        st.kind = kTapeCtLayerTable;
        st.lane = (uint8_t)lane_;
        st.opd = 0;
        st.a = layer;
        st.b = 0;
        rec_->steps.push_back(st);
        tape_pause(true);
    }
    int rc = RAD_OK;
    if (ct_layer_dirty(layer)) rc = ct_refresh_layer_live(layer);
    if (rec_) tape_pause(false);
    return rc;
}

int Ctx::ct_post(const RadCpuTail* d) {
    if (!ct_ || !d) return 0;
    CtState& x = *ct_;
    const int max_rows = x.prefill_max_exp_rows > 0 ? kCtMaxRows : 256;
    const int max_slots = x.prefill_max_exp_rows > 0 ? kCtMaxPostSlots : kCtMaxSlots;
    if (d->layer < 0 || d->layer >= kCtMaxLayers || d->rows <= 0 || d->rows > max_rows ||
        d->rows * d->top_k > max_slots || d->n_reg <= 0 || d->n_reg > kCtMaxNe ||
        d->n_embd > kCtMaxEmbd || d->n_embd % 128 || (d->a_group != 128 && d->a_group != 256) ||
        d->n_embd % d->a_group || (d->fmt != kCtFmtI8 && d->fmt != kCtFmtW4nl64) ||
        d->wmax > kCtMaxFf || d->wq[0] % 128 || d->wq[1] % 128 || !d->parts ||
        d->n_embd > kCtFbEmbd || d->wmax > kCtFbFf || d->wq[0] > d->wmax || d->wq[1] > d->wmax)
        return 0;   /* outside what the merge's fallback serves: the layer stays on the card */
    CtLayer& L = x.layers[(size_t)d->layer];
    if (!L.seen) {
        L.wq[0] = d->wq[0]; L.wq[1] = d->wq[1]; L.wmax = d->wmax; L.fmt = d->fmt;
        L.seen = true;
    } else if (L.fmt != d->fmt) {
        return 0;
    }
    if (!L.bound) {
        L.slots.clear();
        L.bound = ct_bind(d->layer, *d);
        if (!L.bound) {
            /* Before the GEMMs' first issue: the pass stays on the card, and no recording of it is
             * kept (the next issue refreshes and posts; see ct_unready_). */
            ct_unready_ = true;
            return 0;
        }
        if (!x.started) {
            x.started = true;
            CtState* xs = &x;
            for (int i = 0; i < xs->nthr; ++i) xs->thr.emplace_back([xs, i] { ct_worker(*xs, i); });
            RAD_INFO("rank %d: cpu tail: %d workers started at layer %d", rank_, xs->nthr,
                     d->layer);
        }
    }
    /* The card's entries as the mover has them now, not as the last pass left them (an expert
     * promoted out of the pool since may have its old slot refilled): a table is otherwise
     * refreshed only at its GEMM's issue, after this post. One host step per layer on a tape
     * (kTapeCtLayerTable), batching all 4 tables into a single flush_play() + WtabBatch.
     * A file-tier entry not staged yet reads null: that expert stays on the card. */
    RAD_TRY(ct_refresh_layer(d->layer, L.slots));
    int32_t* eoff = (int32_t*)buf_ptr(d->eoff);
    int32_t* sorted = (int32_t*)buf_ptr(d->sorted);
    const char* aq = (const char*)buf_ptr(d->aq);
    const char* as = (const char*)buf_ptr(d->as);
    if (!eoff || !sorted || !aq || !as) return 0;
    static const int prefill_cap = env_int("RADIANCE_CPU_TAIL_PREFILL_CAP", 0);
    int eff_cap = x.cap;
    if (d->rows > 16 && prefill_cap > 0)
        eff_cap = std::min(eff_cap, std::min(prefill_cap, kCtMaxJobs));
    const int64_t n_as = d->n_embd / d->a_group;
    if (rad_ct_post_launch(eoff, sorted, (int)(d->rows * d->top_k), (int)d->n_reg,
                           (void* const*)(x.maps + (size_t)d->layer * kCtMaxNe * 4), x.pools,
                           (const int8_t*)(aq + d->r0 * d->n_embd),
                           (const float*)(as + d->r0 * n_as * 4), (int)d->rows, (int)d->n_embd,
                           (int)n_as, (int)d->top_k, eff_cap, x.gpu_share, x.gpu_share_min_host,
                           x.prefill_max_exp_rows, x.check, x.box, x.done, x.ctl, d->layer,
                           (int)d->wq[0], (int)d->wq[1], (int)d->wmax, d->fmt, d->swiglu_step,
                           d->swiglu_limit, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return 1;
}

int Ctx::ct_merge(rad_buf edn, int64_t n_embd) {
    if (!ct_) return RAD_OK;
    CtState& x = *ct_;
    uint16_t* y = (uint16_t*)buf_ptr(edn);
    if (!y) return RAD_E_INVAL;
    if (rad_ct_merge_launch(x.ctl, x.done, x.plane, y, (int)n_embd, x.check, x.hst, x.box, x.fb,
                            x.limit, x.max_timeouts, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return RAD_OK;
}

void Ctx::ct_kick() {
    CtState& x = *ct_;
    x.eng_idle.store(0);
    x.kick.fetch_add(1);
    if (x.t0_sleeping.load()) futex_wake_all(&x.kick);
}

void Ctx::ct_idle() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (!x.eng_idle.load()) {
        x.idle_since_ns.store(rad_mono_ns());
        x.eng_idle.store(1);
    }
}

/* Reconciles this rank's `hst->dead` with its engine's shared `group_dead` so sibling TP ranks of
 * the same engine stay on the same path without poisoning unrelated engines in a fleet process.
 * Returns true once when a peer rank switched off first and this rank must write `ctl->dead`. */
bool ct_poll_dead(CtState& x) {
    auto* gdead = x.group_dead.get();
    if (!x.dead_told && __atomic_load_n(&x.hst->dead, __ATOMIC_ACQUIRE)) {
        x.dead_told = true;
        const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_RELAXED);
        RAD_ERR("rank %d: cpu tail: %llu merge timeouts; the tail is off for this engine "
                "(pure GPU path, requests unaffected)", x.rank, t);
        if (gdead) gdead->store(1, std::memory_order_release);
        return false;
    }
    if (!x.dead_told && gdead && gdead->load(std::memory_order_acquire)) {
        x.dead_told = true;
        return true;
    }
    return false;
}

/* After a step's collect: one WARN per merge that ran past the watchdog (the card recomputed its
 * jobs, the output is correct), one ERR when the tail switched itself off. */
void Ctx::ct_poll() {
    if (!ct_) return;
    CtState& x = *ct_;
    /* A step was just collected, so the one issued behind it is starting on the card: keep the
     * mailbox watched (a kick at issue alone can be older than idle_ns when the step ahead of it
     * ran long, e.g. a prefill chunk). */
    ct_kick();
    const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_ACQUIRE);
    if (t != x.told_timeouts) {
        RAD_WARN("rank %d: cpu tail: the merge at layer %d waited %.0f ms for the CPU workers (watchdog "
                 "%llu ms); the card recomputed its %u CPU experts, the step's output is unaffected "
                 "(event %llu of %d before the tail switches off%s)",
                 rank_, x.hst->err_layer, (double)x.hst->wait_ticks / (double)x.wall_khz,
                 x.limit / x.wall_khz,
                 x.hst->fallback_jobs, t, x.max_timeouts,
                 t - x.told_timeouts > 1 ? fmt("; %llu events since the last step",
                                               t - x.told_timeouts).c_str() : "");
        x.told_timeouts = t;
    }
    if (ct_poll_dead(x)) {
        if (rad_memset_async(&x.ctl->dead, 1, sizeof(uint32_t), stream_) < 0)
            RAD_ERR("rank %d: cpu tail: could not switch this rank off with the other (memset failed)", rank_);
        else
            RAD_ERR("rank %d: cpu tail: another rank switched its tail off; this rank is off too for "
                    "this engine (pure GPU path, requests unaffected)", rank_);
    }
}

bool ct_dot_2w_w4nl64_test(const uint8_t* w0, int64_t w_stride, const uint8_t* ws0,
                           int64_t s_stride, int nb, const int8_t* const* aq_lo,
                           const int8_t* const* aq_hi, const float* const* asc, int ash, int nr,
                           float* out, int out_stride) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) return false;
    dot_any_2w_w4nl64_avx512bw(w0, w_stride, ws0, s_stride, nb, aq_lo, aq_hi, asc, ash, nr, out,
                               out_stride);
    return true;
}

bool ct_dot_1w_w4nl64_test(const uint8_t* w, const uint8_t* ws, int nb,
                           const int8_t* const* aq_lo, const int8_t* const* aq_hi,
                           const float* const* asc, int ash, int nr, float* out) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) return false;
    dot_any_w4nl64_avx512bw(w, ws, nb, aq_lo, aq_hi, asc, ash, nr, out);
    return true;
}

__attribute__((target("avx512f"))) static void expf_avx512f_span(const float* in, float* out,
                                                                 int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(out + i, expf_avx512f(_mm512_loadu_ps(in + i)));
    if (i < n) {
        alignas(64) float tmp_in[16] = {};
        alignas(64) float tmp_out[16] = {};
        for (int j = 0; i + j < n; ++j) tmp_in[j] = in[i + j];
        _mm512_storeu_ps(tmp_out, expf_avx512f(_mm512_loadu_ps(tmp_in)));
        for (int j = 0; i + j < n; ++j) out[i + j] = tmp_out[j];
    }
}

bool ct_expf_avx512f_test(const float* in, float* out, int n) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) return false;
    expf_avx512f_span(in, out, n);
    return true;
}

bool ct_phase_b_block_test(int fmt, bool swiglu_step, float swiglu_lim, const float* gt_in,
                           const float* up_in, int8_t* q_out, int8_t* q_lo_out, int8_t* q_hi_out,
                           int32_t* q_bias_out, float* sc_out) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 3) return false;
    alignas(64) float v[128];
    alignas(64) int8_t q[128];
    swiglu_128_avx512f(gt_in, up_in, swiglu_step, swiglu_lim, v);
    fwht128_quant_avx512f(v, q, sc_out);
    if (fmt == kCtFmtW4nl64) {
        prep_w4_sel(isa, q, 128, q_lo_out, q_hi_out);
    } else {
        prep_sel(isa, q, 128, q_out, q_bias_out);
    }
    return true;
}

}  /* namespace rad */
