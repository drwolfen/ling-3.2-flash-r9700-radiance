/* tests/r4d_emu: kda_update (r4d_kda.hip) on the host SIMT emulator, held to libref's kda_update
 * (from $RADIANCE_HOME, which ctest sets) over the output and the whole state buffer, in all four
 * modes: prefill per candidate and anchored, verify per candidate and anchored (after the replay
 * of the accepted prefix). Cold starts, an unseated sequence, an empty sequence and an unwritten
 * slot are mixed in, so a byte the reference leaves alone must stay as it was. The kernel's lane
 * reductions sum in another order than libref's loops: f32 state within 2e-5 + 2e-5 |x|, bf16
 * output within one rounding step. The same cases run with the state at f16 too (the state cache's
 * other width): the kernel is held to libref's f16 within a few f16 ulps, and f16 against f32 is
 * measured as the deployment's loss, never claimed bit-identical. */
#include "rad_abi.h"
#include "gen_plugin.h"
#include "rad_plugin.h"
#if !defined(RAD_EMU_BACKEND_HALO)
#include "r4d_plugin.h"
#endif
#include "emu_backend.h"
#include "emu_test_util.h"
#include "../plugin_loader.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using emu_test::tens;
static uint16_t f2b(float f) { return rad_f32_to_bf16(f); }

/* libref's kda_update, through the plugin's own exports, or null. */
static RadLaunchFn load_libref() {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return nullptr;
    static KernelPlugin plug;
    if (!plug.handle && !plug.open_named("libref", false)) return nullptr;
    auto open = plug.sym<int (*)(void)>("rad_plugin_open"); /* as the loader does */
    if (open && open() < 0) return nullptr;
    const RadKernelInfo* k = plug.find_if([](const RadKernelInfo* r) {
        return r->op && !std::strcmp(r->op, "kda_update");
    });
    return k ? k->launch : nullptr;
}

static float bf16_value(uint16_t b) { return rad_bf16_to_f32(b); }

struct Case {
    const char* name;
    const char* mode;
    bool anchor;
    int64_t width;
    std::vector<int> cu, idx, accepted, init;
    std::vector<std::pair<int64_t, float>> counts;
};

int main() {
    const RadLaunchFn reference = load_libref();
    if (!reference) {
        std::printf("FAIL libref's kda_update not loadable (set RADIANCE_HOME)\n");
        return 1;
    }
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    const int64_t H = 2, D = 128, slots = 16, tokens = 9;
    std::vector<float> state0((size_t)(slots * H * D * D)), alog((size_t)H), bias((size_t)(H * D));
    for (auto& v : state0) v = u(rng);
    for (auto& v : alog) v = 0.5f * u(rng);
    for (auto& v : bias) v = u(rng);
    std::vector<uint16_t> in[5];
    for (int i = 0; i < 5; ++i) {
        in[i].resize((size_t)(tokens * H * (i == 4 ? 1 : D)));
        for (auto& v : in[i]) v = f2b((i >= 3 ? 2.f : 1.f) * u(rng));
    }
    const std::vector<Case> cases = {
        { "prefill, per candidate",
          "prefill",
          false,
          1,
          { 0, 4, 4, 9 },
          { 3, 4, -1 },
          { 1, 1, 1 },
          { 0, 1, 1 },
          {} },
        { "prefill, anchored",
          "prefill",
          true,
          2,
          { 0, 5, 9 },
          { 1, 2, 3, 4 },
          { 1, 1 },
          { 1, 0 },
          {} },
        { "verify, per candidate",
          "verify",
          false,
          4,
          { 0, 4, 7, 9 },
          { 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1 },
          { 3, 2, 1 },
          { 1, 0, 1 },
          {} },
        { "verify, anchored",
          "verify",
          true,
          4,
          { 0, 4, 7, 9 },
          { 1, 9, 5, 9, 2, 9, 6, 9, 3, 9, 7, 9 },
          { 3, 2, 1 },
          { 1, 1, 0 },
          { { 5, 4.f }, { 6, 3.f }, { 7, 0.f } } },
    };
    /* The state cache's width. f32 is the default; f16 is --state-cache-dtype f16, where every
     * store rounds the live state (it is lossy, unlike the f32 default). The kernel is held to
     * libref at the same width, and the two widths are compared to each other so the loss is
     * measured, not assumed. */
    struct Buf {
        uint32_t dt = RAD_F32;
        std::vector<float> f;
        std::vector<uint16_t> h;
        void init(const std::vector<float>& src) {
            if (dt == RAD_F16) {
                h.resize(src.size());
                for (size_t i = 0; i < src.size(); ++i)
                    rad_store_f32(h.data(), RAD_F16, (int64_t)i, src[i]);
            } else {
                f = src;
            }
        }
        void* data() { return dt == RAD_F16 ? (void*)h.data() : (void*)f.data(); }
        size_t size() const { return dt == RAD_F16 ? h.size() : f.size(); }
        float at(size_t i) const {
            return dt == RAD_F16 ? rad_load_f32(h.data(), RAD_F16, (int64_t)i) : f[i];
        }
    };
    int fails = 0, checks = 0;
    for (const Case& c : cases) {
        std::vector<float> start = state0;
        for (const auto& sc : c.counts)
            for (int64_t h = 0; h < H; ++h) start[(size_t)((sc.first * H + h) * D * D)] = sc.second;
        const int64_t seqs = (int64_t)c.cu.size() - 1;
        std::vector<int> idx = c.idx, cu = c.cu, acc = c.accepted, init = c.init;
        auto run = [&](RadLaunchFn launch, uint32_t width, Buf& state,
                       std::vector<uint16_t>& out) {
            out.assign((size_t)(tokens * H * D), 0x7777);
            state.dt = width;
            state.init(start);
            RadTensor t[13] = { tens(in[0].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[1].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[2].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[3].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[4].data(), RAD_BF16, { tokens, H }),
                                tens(alog.data(), RAD_F32, { H }),
                                tens(bias.data(), RAD_F32, { H * D }),
                                tens(state.data(), width, { slots, H, D, D }),
                                tens(idx.data(), RAD_I32, { seqs, c.width }),
                                tens(cu.data(), RAD_I32, { seqs + 1 }),
                                tens(acc.data(), RAD_I32, { seqs }),
                                tens(init.data(), RAD_I32, { seqs }),
                                tens(out.data(), RAD_BF16, { tokens, H, D }) };
            RadParam p[10]{};
            p[0] = { "heads", RAD_P_INT, H };
            p[1] = { "head_k", RAD_P_INT, D };
            p[2] = { "head_v", RAD_P_INT, D };
            p[3].key = "lower_bound";
            p[3].kind = RAD_P_F64;
            p[3].dval = -5;
            p[4].key = "scale";
            p[4].kind = RAD_P_F64;
            p[4].dval = 1.0 / std::sqrt(128.0);
            p[5].key = "l2_eps";
            p[5].kind = RAD_P_F64;
            p[5].dval = 1e-6;
            p[6].key = "mode";
            p[6].kind = RAD_P_STR;
            p[6].sval = c.mode;
            p[7].key = "state_form";
            p[7].kind = RAD_P_STR;
            p[7].sval = c.anchor ? "anchor" : "per_candidate";
            p[8].key = "dtype";
            p[8].kind = RAD_P_STR;
            p[8].sval = "bf16";
            p[9] = { "state_fp16", RAD_P_INT, width == RAD_F16 ? 1 : 0 };
            RadArgs a{};
            a.t = t;
            a.n_t = 13;
            a.p = p;
            a.n_p = 10;
            return launch(&a, nullptr);
        };
        /* One implementation against libref at the same width. The f16 state is rounded by both,
         * so a difference at a rounding boundary is one f16 ulp (~4.9e-4 relative), not the f32
         * path's 2e-5: 3e-3 covers a few boundaries without hiding a real divergence. */
        for (uint32_t width : { (uint32_t)RAD_F32, (uint32_t)RAD_F16 }) {
            ++checks;
            Buf ref(width), got(width);
            std::vector<uint16_t> ref_out, out;
            if (run(reference, width, ref, ref_out) != RAD_OK ||
                run(gen_rad_kda_update, width, got, out) != RAD_OK) {
                std::printf("FAIL %s (%s): refused\n", c.name, width == RAD_F16 ? "f16" : "f32");
                ++fails;
                continue;
            }
            bool written = false;
            for (size_t i = 0; i < ref_out.size(); ++i) written = written || ref_out[i] != 0x7777;
            size_t bad = 0;
            double out_err = 0, state_err = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                if (out[i] == ref_out[i]) continue;
                const float x = bf16_value(out[i]), y = bf16_value(ref_out[i]);
                const double e = std::fabs((double)x - y);
                out_err = std::max(out_err, e);
                /* The state's f16 rounding reaches a near-zero output row as an absolute
                 * difference, not a relative one: allow 2e-3 beside the bf16 step. */
                const double slack = width == RAD_F16 ? 2e-3 : 0.0;
                if (!std::isfinite(x) || ref_out[i] == 0x7777 || out[i] == 0x7777 ||
                    e > slack + 1e-6 + 0.008 * std::fabs(y))
                    ++bad;
            }
            for (size_t i = 0; i < got.size(); ++i) {
                const float x = got.at(i), y = ref.at(i);
                if (x == y) continue;
                const double e = std::fabs((double)x - y);
                state_err = std::max(state_err, e);
                const double tol = width == RAD_F16 ? 2e-5 + 3e-3 * std::fabs(y)
                                                    : 2e-5 + 2e-5 * std::fabs(y);
                if (!std::isfinite(x) || e > tol) ++bad;
            }
            std::printf("%-24s %s output max %.3g, state max %.3g%s\n", c.name,
                        width == RAD_F16 ? "f16" : "f32", out_err, state_err,
                        !written ? "  NO OUTPUT" : bad ? "  FAIL" : "");
            if (!written || bad) ++fails;
        }
        /* f16 against f32, the deployment's loss: the state is rounded every write, so the two
         * agree only to about one f16 ulp per write and the bf16 output to a few of its own. */
        {
            ++checks;
            Buf s32(RAD_F32), s16(RAD_F16);
            std::vector<uint16_t> o32, o16;
            if (run(gen_rad_kda_update, RAD_F32, s32, o32) != RAD_OK ||
                run(gen_rad_kda_update, RAD_F16, s16, o16) != RAD_OK) {
                std::printf("FAIL %s: refused at one width\n", c.name);
                ++fails;
            } else {
                double smax = 0, srms = 0, omax = 0;
                size_t sbad = 0, obad = 0;
                for (size_t i = 0; i < s32.size(); ++i) {
                    const double e = std::fabs((double)s16.at(i) - s32.at(i));
                    smax = std::max(smax, e);
                    srms += e * e;
                    if (!std::isfinite((double)s16.at(i)) ||
                        e > 2e-3 + 1e-2 * std::fabs(s32.at(i)))
                        ++sbad;
                }
                srms = std::sqrt(srms / (double)s32.size());
                for (size_t i = 0; i < o16.size(); ++i) {
                    const double e = (double)std::fabs((double)bf16_value(o16[i]) -
                                                       bf16_value(o32[i]));
                    omax = std::max(omax, e);
                    if (o16[i] == 0x7777 || e > 2e-3 + 0.02 * std::fabs(bf16_value(o32[i])))
                        ++obad;
                }
                /* One f16 ulp is 4.9e-4 relative an element and is laid down at every write, so
                 * the two widths are never bit-identical. Over this fixture the f16 state agrees
                 * with f32 to ~2e-4 rms and ~1.5% on the worst element (the recurrence amplifies a
                 * few ulps across the replay); the gate is 2e-3 + 1% a element and 1e-3 rms. */
                const bool bad = sbad || obad || srms > 1e-3;
                std::printf("%-24s f16 vs f32: state max %.3g rms %.3g, output max %.3g%s\n",
                            c.name, smax, srms, omax, bad ? "  FAIL" : "");
                if (bad) ++fails;
            }
        }
    }
    std::printf("kda_update against libref: %d of %d within bounds\n", checks - fails, checks);

#if !defined(RAD_EMU_BACKEND_HALO)
    /* ---- r4d_kda.hip: r4d_rad_ple_conv_bf16 vs gen_rad_ple_conv (vec8 + scalar, resid, warm, nacc, chain) ---- */
    {
        auto check_ple = [&](const char* label, int64_t M, int64_t n, bool with_resid, bool with_nacc, int chain) {
            ++checks;
            const int64_t W = 4, slots = 2, S = 6;
            const std::vector<int32_t> cu = (M == 1) ? std::vector<int32_t>{ 0, 1 }
                                                     : std::vector<int32_t>{ 0, 2, (int32_t)M };
            const int64_t N = (int64_t)cu.size() - 1;
            std::vector<int32_t> cidx(N), hini(N), nacc_v(N);
            for (int64_t s = 0; s < N; ++s) { cidx[s] = (int32_t)(N - 1 - s); hini[s] = (s == 0 ? 1 : 0); nacc_v[s] = 2; }
            std::vector<uint16_t> x((size_t)(M * n)), w((size_t)(n * W)), resid((size_t)(M * n));
            std::vector<uint16_t> cs_ref((size_t)(slots * n * S)), cs_got;
            for (auto& v : x) v = f2b(u(rng));
            for (auto& v : w) v = f2b(0.5f * u(rng));
            for (auto& v : resid) v = f2b(u(rng));
            for (auto& v : cs_ref) v = f2b(u(rng));
            cs_got = cs_ref;
            std::vector<uint16_t> y_ref((size_t)(M * n), 0x7777), y_got((size_t)(M * n), 0x7777);
            auto run_ple = [&](RadLaunchFn fn, std::vector<uint16_t>& cs, std::vector<uint16_t>& y, int ch) {
                RadTensor t[9] = {
                    tens(x.data(), RAD_BF16, { M, n }),
                    tens(w.data(), RAD_BF16, { n, W }),
                    tens(cs.data(), RAD_BF16, { slots, n, S }),
                    tens(const_cast<int32_t*>(cu.data()), RAD_I32, { N + 1 }),
                    with_resid ? tens(resid.data(), RAD_BF16, { M, n }) : RadTensor{},
                    tens(cidx.data(), RAD_I32, { N }),
                    tens(hini.data(), RAD_I32, { N }),
                    with_nacc ? tens(nacc_v.data(), RAD_I32, { N }) : RadTensor{},
                    tens(y.data(), RAD_BF16, { M, n }),
                };
                emu_test::Params P;
                P.i("M", M); P.i("n", n); P.i("width", W); P.i("dilation", 1); P.str("dtype", "bf16");
                if (ch) P.i("chain", 1);
                RadArgs a{}; a.t = t; a.n_t = 9; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            const int rc0 = run_ple(gen_rad_ple_conv, cs_ref, y_ref, 0);
            const int rc1 = run_ple(r4d_rad_ple_conv_bf16, cs_got, y_got, chain);
            size_t bad = (rc0 != RAD_OK || rc1 != RAD_OK) ? 1 : 0;
            for (size_t i = 0; !bad && i < y_ref.size(); ++i)
                if (y_ref[i] != y_got[i]) ++bad;
            for (size_t i = 0; !bad && i < cs_ref.size(); ++i)
                if (cs_ref[i] != cs_got[i]) ++bad;
            std::printf("ple_conv %-28s bad=%zu %s\n", label, bad, bad ? "FAIL" : "PASS");
            if (bad) ++fails;
        };
        check_ple("vec8 no-resid prefill", 5, 64, false, false, 0);
        check_ple("vec8 resid verify nacc chain", 4, 64, true, true, 1);
        check_ple("vec8 decode M=1 chain", 1, 128, false, false, 1);
        check_ple("scalar unaligned n=12", 5, 12, true, false, 0);
    }

    /* ---- r4d_kda.hip: r4d_rad_gdn_gated_rmsnorm & fused r4d_rad_gdn_gated_rmsnorm_had_quant_i8g ---- */
    {
        auto fwht128_host = [](float* v) {
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; i += 2 * h)
                    for (int j = i; j < i + h; ++j) {
                        const float a = v[j], b = v[j + h];
                        v[j] = a + b;
                        v[j + h] = a - b;
                    }
        };
        for (const char* act : { "silu", "sigmoid" }) {
            for (int64_t grp : { (int64_t)128, (int64_t)256 }) {
                ++checks;
                const int64_t M = 3, K = 512, ch = 128, nkb = K / grp;
                const float eps = 1e-6f;
                std::vector<uint16_t> x((size_t)(M * K)), z((size_t)(M * K)), o((size_t)(M * K), 0x7777);
                std::vector<float> w((size_t)ch);
                for (auto& v : x) v = f2b(u(rng));
                for (auto& v : z) v = f2b(2.0f * u(rng));
                for (auto& v : w) v = 0.5f + 0.5f * u(rng);

                /* 1. Unfused r4d_rad_gdn_gated_rmsnorm */
                RadTensor t0[4] = {
                    tens(x.data(), RAD_BF16, { M, K / ch, ch }),
                    tens(z.data(), RAD_BF16, { M, K / ch, ch }),
                    tens(w.data(), RAD_F32, { ch }),
                    tens(o.data(), RAD_BF16, { M, K / ch, ch }),
                };
                emu_test::Params P0;
                P0.i("M", M * (K / ch)); P0.i("channels", ch); P0.f("eps", eps);
                P0.str("act", act); P0.str("dtype", "bf16"); P0.i("chain", 1);
                RadArgs a0{}; a0.t = t0; a0.n_t = 4; a0.p = P0.p.data(); a0.n_p = (int)P0.p.size();
                const int rc0 = r4d_rad_gdn_gated_rmsnorm(&a0, nullptr);

                /* 2. Reference FWHT128 + per-group int8 quant from bf16 `o` */
                std::vector<int8_t> q_ref((size_t)(M * K), 0), q_got((size_t)(M * K), 0x55);
                std::vector<float> s_ref((size_t)(M * nkb), 0.f), s_got((size_t)(M * nkb), -1.f);
                const bool is_sig = !std::strcmp(act, "sigmoid");
                size_t norm_bad = 0;
                for (int64_t r = 0; r < M; ++r) {
                    for (int64_t h = 0; h < K / ch; ++h) {
                        double ss = 0.0;
                        for (int64_t d = 0; d < ch; ++d) {
                            const double xv = bf16_value(x[(size_t)(r * K + h * ch + d)]);
                            ss += xv * xv;
                        }
                        const double inv = 1.0 / std::sqrt(ss / (double)ch + (double)eps);
                        for (int64_t d = 0; d < ch; ++d) {
                            const double xv = bf16_value(x[(size_t)(r * K + h * ch + d)]);
                            const double zv = bf16_value(z[(size_t)(r * K + h * ch + d)]);
                            const double sig = 1.0 / (1.0 + std::exp(-zv));
                            const double ref_v = xv * inv * (double)w[(size_t)d] * (is_sig ? sig : zv * sig);
                            const double got_v = bf16_value(o[(size_t)(r * K + h * ch + d)]);
                            if (std::fabs(got_v - ref_v) > 2e-3 + 0.01 * std::fabs(ref_v)) ++norm_bad;
                        }
                    }
                    for (int64_t kb = 0; kb < nkb; ++kb) {
                        std::vector<float> buf((size_t)grp);
                        for (int64_t d = 0; d < grp; ++d)
                            buf[(size_t)d] = bf16_value(o[(size_t)(r * K + kb * grp + d)]);
                        for (int64_t off = 0; off < grp; off += 128) fwht128_host(buf.data() + off);
                        float mx = 0.f;
                        for (int64_t d = 0; d < grp; ++d) mx = std::max(mx, std::fabs(buf[(size_t)d]));
                        const float sc = mx > 0.f ? mx * (1.0f / 127.0f) : 1.0f;
                        s_ref[(size_t)(r * nkb + kb)] = sc;
                        const float inv_sc = 1.0f / sc;
                        for (int64_t d = 0; d < grp; ++d) {
                            const float c = std::min(127.f, std::max(-127.f, buf[(size_t)d] * inv_sc));
                            q_ref[(size_t)(r * K + kb * grp + d)] = (int8_t)std::nearbyint(c);
                        }
                    }
                }

                /* 3. Fused r4d_rad_gdn_gated_rmsnorm_had_quant_i8g */
                RadTensor t1[5] = {
                    tens(x.data(), RAD_BF16, { M, K }),
                    tens(z.data(), RAD_BF16, { M, K }),
                    tens(w.data(), RAD_F32, { ch }),
                    tens(q_got.data(), RAD_I8, { M, K }),
                    tens(s_got.data(), RAD_F32, { M, nkb }),
                };
                emu_test::Params P1;
                P1.i("M", M); P1.i("n", K); P1.i("channels", ch); P1.i("group", grp);
                P1.f("eps", eps); P1.str("act", act); P1.str("dtype", "bf16"); P1.i("chain", 1);
                RadArgs a1{}; a1.t = t1; a1.n_t = 5; a1.p = P1.p.data(); a1.n_p = (int)P1.p.size();
                const int rc1 = r4d_rad_gdn_gated_rmsnorm_had_quant_i8g(&a1, nullptr);

                size_t q_bad = 0, s_bad = 0;
                for (size_t i = 0; i < q_ref.size(); ++i)
                    if (std::abs((int)q_got[i] - (int)q_ref[i]) > 0) ++q_bad;
                for (size_t i = 0; i < s_ref.size(); ++i)
                    if (std::fabs(s_got[i] - s_ref[i]) > 1e-6f * (1.f + std::fabs(s_ref[i]))) ++s_bad;
                const bool fail = (rc0 != RAD_OK || rc1 != RAD_OK || norm_bad || q_bad || s_bad);
                std::printf("gdn_gated_rmsnorm_had_quant %-7s g=%lld norm_bad=%zu q_bad=%zu s_bad=%zu %s\n",
                            act, (long long)grp, norm_bad, q_bad, s_bad, fail ? "FAIL" : "PASS");
                if (fail) ++fails;
            }
        }
    }
#endif
    return fails ? 1 : 0;
}
