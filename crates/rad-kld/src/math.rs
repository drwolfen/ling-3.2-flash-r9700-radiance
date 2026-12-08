//! Mathematical primitives for KLD evaluation, matching `core/kld.cpp`.

use std::sync::OnceLock;

/// Result of summing a shard's row of logits relative to the row maximum `max_v`.
///
/// - `s`: `sum exp(l - max_v)`
/// - `t`: `sum exp(l - max_v) * (l - max_v)` (row entropy is `ln(S) - T / S`)
/// - `rest`: portion of `s` from tokens below `thr`, or (when `mark` is provided) from unflagged tokens
/// - `eq`: number of logits in the shard equal to `thr`
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RowSums {
    pub s: f64,
    pub t: f64,
    pub rest: f64,
    pub eq: i64,
}

/// Summary statistics over per-position KL divergence values.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Summary {
    pub n: i64,
    pub mean: f64,
    pub median: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub p999: f64,
    pub p9999: f64,
    pub max: f64,
    pub top1: f64,
    pub ppl_q: f64,
    pub ppl_p: f64,
}

/// Approximates `exp(x)` for `x <= 0` in `f32` within 2 ULP using Cephes's degree-6 polynomial.
///
/// Matches `exp_le0` in `core/kld.cpp:163-177`; inputs below `-87.3` flush to `0.0`.
#[inline]
pub fn exp_le0(x: f32) -> f32 {
    let xc = if x < -87.3f32 { -87.3f32 } else { x };
    let n = (xc * 1.44269504088896341f32 + 0.5f32).floor();
    let r = (xc - n * 0.693359375f32) + n * 2.12194440e-4f32;
    let mut y = 1.9875691500e-4f32;
    y = y * r + 1.3981999507e-3f32;
    y = y * r + 8.3334519073e-3f32;
    y = y * r + 4.1665795894e-2f32;
    y = y * r + 1.6666665459e-1f32;
    y = y * r + 5.0000001201e-1f32;
    y = y * r * r + r + 1.0f32;
    let bits = (((n as i32) + 127) << 23) as u32;
    let scale = f32::from_bits(bits);
    if x < -87.3f32 {
        0.0f32
    } else {
        y * scale
    }
}

/// AVX2 + FMA variant of [`exp_le0`].
///
/// # Safety
/// Caller must ensure the CPU and OS support `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn exp_le0_avx2(x: f32) -> f32 {
    let xc = if x < -87.3f32 { -87.3f32 } else { x };
    let n = (xc * 1.44269504088896341f32 + 0.5f32).floor();
    let r = (xc - n * 0.693359375f32) + n * 2.12194440e-4f32;
    let mut y = 1.9875691500e-4f32;
    y = y * r + 1.3981999507e-3f32;
    y = y * r + 8.3334519073e-3f32;
    y = y * r + 4.1665795894e-2f32;
    y = y * r + 1.6666665459e-1f32;
    y = y * r + 5.0000001201e-1f32;
    y = y * r * r + r + 1.0f32;
    let bits = (((n as i32) + 127) << 23) as u32;
    let scale = f32::from_bits(bits);
    if x < -87.3f32 {
        0.0f32
    } else {
        y * scale
    }
}

macro_rules! rad_kld_row_body {
    ($exp_fn:ident, $logits:expr, $max_v:expr, $thr:expr, $mark:expr) => {{
        const L: usize = 16;
        let n = $logits.len();
        let m = $max_v;
        let thr = $thr;
        let mut s = [0.0f64; L];
        let mut t = [0.0f64; L];
        let mut rest = [0.0f64; L];
        let mut eq = [0i32; L];
        let mut o = RowSums::default();

        match $mark {
            Some(mk_full) => {
                let mk = &mk_full[..n];
                let mut chunks_l = $logits.chunks_exact(L);
                let mut chunks_m = mk.chunks_exact(L);
                for (lc, mc) in (&mut chunks_l).zip(&mut chunks_m) {
                    for k in 0..L {
                        let li = lc[k];
                        let x = li - m;
                        let e = $exp_fn(x);
                        s[k] += e as f64;
                        t[k] += (e * x) as f64;
                        rest[k] += if mc[k] == 0 { e as f64 } else { 0.0 };
                        eq[k] += i32::from(li == thr);
                    }
                }
                for (&li, &mi) in chunks_l.remainder().iter().zip(chunks_m.remainder().iter()) {
                    let x = li - m;
                    let e = $exp_fn(x);
                    o.s += e as f64;
                    o.t += (e * x) as f64;
                    if mi == 0 {
                        o.rest += e as f64;
                    }
                    if li == thr {
                        o.eq += 1;
                    }
                }
            }
            None => {
                let mut chunks_l = $logits.chunks_exact(L);
                for lc in &mut chunks_l {
                    for k in 0..L {
                        let li = lc[k];
                        let x = li - m;
                        let e = $exp_fn(x);
                        s[k] += e as f64;
                        t[k] += (e * x) as f64;
                        rest[k] += if li < thr { e as f64 } else { 0.0 };
                        eq[k] += i32::from(li == thr);
                    }
                }
                for &li in chunks_l.remainder() {
                    let x = li - m;
                    let e = $exp_fn(x);
                    o.s += e as f64;
                    o.t += (e * x) as f64;
                    if li < thr {
                        o.rest += e as f64;
                    }
                    if li == thr {
                        o.eq += 1;
                    }
                }
            }
        }

        for k in 0..L {
            o.s += s[k];
            o.t += t[k];
            o.rest += rest[k];
            o.eq += eq[k] as i64;
        }
        o
    }};
}

/// Scalar baseline row summation using 16 independent accumulators.
pub fn row_sums_base(logits: &[f32], max_v: f32, thr: f32, mark: Option<&[u8]>) -> RowSums {
    rad_kld_row_body!(exp_le0, logits, max_v, thr, mark)
}

/// AVX2 + FMA row summation using 16 independent accumulators so LLVM vectorizes without reassociating.
///
/// # Safety
/// Caller must ensure the CPU and OS support `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn row_sums_avx2(
    logits: &[f32],
    max_v: f32,
    thr: f32,
    mark: Option<&[u8]>,
) -> RowSums {
    rad_kld_row_body!(exp_le0_avx2, logits, max_v, thr, mark)
}

/// Computes [`RowSums`] over `logits`, dispatched at runtime via `rad_core::isa::active_level()`.
pub fn row_sums(logits: &[f32], max_v: f32, thr: f32, mark: Option<&[u8]>) -> RowSums {
    #[cfg(target_arch = "x86_64")]
    {
        match rad_core::isa::active_level() {
            rad_core::isa::CpuLevel::Avx2 | rad_core::isa::CpuLevel::Avx512 => {
                // SAFETY: `active_level()` only returns Avx2/Avx512 when AVX2 and FMA are supported.
                return unsafe { row_sums_avx2(logits, max_v, thr, mark) };
            }
            _ => {}
        }
    }
    row_sums_base(logits, max_v, thr, mark)
}

/// Computes the `q`-quantile by linear interpolation between order statistics (`numpy` default).
pub fn quantile(sorted: &[f32], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let qc = q.clamp(0.0, 1.0);
    let x = qc * ((sorted.len() - 1) as f64);
    let i = x as usize;
    if i + 1 >= sorted.len() {
        return sorted[sorted.len() - 1] as f64;
    }
    let lo = sorted[i] as f64;
    let hi = sorted[i + 1] as f64;
    lo + (x - (i as f64)) * (hi - lo)
}

/// Computes full distribution summary metrics for per-position KL divergences and perplexities.
pub fn summarise(kl: &[f32], top1: i64, nll_q: f64, nll_p: f64) -> Summary {
    let n = kl.len() as i64;
    if n == 0 {
        return Summary::default();
    }
    let mut sorted = kl.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut sum = 0.0f64;
    for &v in &sorted {
        sum += v as f64;
    }
    let nf = n as f64;
    Summary {
        n,
        mean: sum / nf,
        median: quantile(&sorted, 0.5),
        p90: quantile(&sorted, 0.90),
        p95: quantile(&sorted, 0.95),
        p99: quantile(&sorted, 0.99),
        p999: quantile(&sorted, 0.999),
        p9999: quantile(&sorted, 0.9999),
        max: sorted[sorted.len() - 1] as f64,
        top1: (top1 as f64) / nf,
        ppl_q: (nll_q / nf).exp(),
        ppl_p: (nll_p / nf).exp(),
    }
}

/// Converts IEEE 754 binary16 bits to `f32`, matching `rad_f16_to_f32` in `abi/rad_plugin.h`.
#[inline]
pub const fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) >> 15) << 31;
    let e = ((h as u32) >> 10) & 0x1f;
    let mut m = (h as u32) & 0x3ff;
    let u = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut sh = 0i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                sh += 1;
            }
            m &= 0x3ff;
            s | (((127 - 15 - sh + 1) as u32) << 23) | (m << 13)
        }
    } else if e == 0x1f {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e - 15 + 127) << 23) | (m << 13)
    };
    f32::from_bits(u)
}

/// Returns the lazily initialized 65536-entry IEEE 754 binary16-to-`f32` lookup table.
pub fn f16_to_f32_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = Vec::with_capacity(65536);
        for h in 0u32..65536 {
            v.push(f16_to_f32(h as u16));
        }
        v.into_boxed_slice()
            .try_into()
            .expect("LUT length is exactly 65536")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ISA_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn exp_le0_matches_std_and_avx2() {
        let mut xs = vec![0.0f32, -0.0f32, -1e-7, -0.1, -0.5, -1.0, -5.5, -20.0, -87.29, -87.3, -87.31, -120.0, f32::NEG_INFINITY];
        for i in 0..200 {
            xs.push(-(i as f32) * 0.435);
        }
        for &x in &xs {
            let s = exp_le0(x);
            let exact = x.exp();
            if x < -87.3 {
                assert_eq!(s, 0.0);
            } else {
                let rel = ((s as f64) - (exact as f64)).abs() / (exact as f64).max(1e-38);
                assert!(rel < 2e-6, "x={x}: exp_le0={s} exact={exact} rel={rel}");
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                let a = unsafe { exp_le0_avx2(x) };
                if x < -87.3 {
                    assert_eq!(a, 0.0);
                } else {
                    let rel = ((a - s).abs() as f64) / (s as f64).max(1e-38);
                    assert!(rel < 1e-6, "x={x}: scalar={s} avx2={a} rel={rel}");
                }
            }
        }
    }

    #[test]
    fn row_sums_base_vs_avx2_across_lengths() {
        #[cfg(target_arch = "x86_64")]
        let has_avx2 =
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        for n in 0..=300usize {
            let mut logits = Vec::with_capacity(n);
            let mut mark = Vec::with_capacity(n);
            let mut max_v = -10.0f32;
            for i in 0..n {
                // Deterministic pseudo-logits covering near-max, below-thr, equal-thr, and deep tail.
                let v = if i % 29 == 0 {
                    -2.5f32
                } else if i % 17 == 0 {
                    -100.0f32
                } else {
                    -(((i * 37) % 100) as f32) * 0.15
                };
                if v > max_v {
                    max_v = v;
                }
                logits.push(v);
                mark.push(u8::from(i % 11 == 0));
            }
            let thr = -2.5f32;

            let base_thr = row_sums_base(&logits, max_v, thr, None);
            let base_mk = row_sums_base(&logits, max_v, thr, Some(&mark));

            if has_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    let avx_thr = row_sums_avx2(&logits, max_v, thr, None);
                    let avx_mk = row_sums_avx2(&logits, max_v, thr, Some(&mark));
                    assert_eq!(avx_thr.eq, base_thr.eq, "eq mismatch at n={n}");
                    assert_eq!(avx_mk.eq, base_mk.eq, "marked eq mismatch at n={n}");
                    assert!(
                        (avx_thr.s - base_thr.s).abs() <= 1e-5 * base_thr.s.max(1.0),
                        "s mismatch at n={n}: avx={} base={}",
                        avx_thr.s,
                        base_thr.s
                    );
                    assert!(
                        (avx_thr.t - base_thr.t).abs() <= 1e-5 * base_thr.t.abs().max(1.0),
                        "t mismatch at n={n}: avx={} base={}",
                        avx_thr.t,
                        base_thr.t
                    );
                    assert!(
                        (avx_thr.rest - base_thr.rest).abs() <= 1e-5 * base_thr.rest.max(1.0),
                        "rest mismatch at n={n}: avx={} base={}",
                        avx_thr.rest,
                        base_thr.rest
                    );
                    assert!(
                        (avx_mk.rest - base_mk.rest).abs() <= 1e-5 * base_mk.rest.max(1.0),
                        "marked rest mismatch at n={n}: avx={} base={}",
                        avx_mk.rest,
                        base_mk.rest
                    );
                }
            }

            // Also verify runtime-dispatched row_sums under forced Scalar vs detected level.
            if n == 73 || n == 256 {
                let _g = ISA_LOCK.lock().unwrap();
                let top = rad_core::isa::detect_level();
                rad_core::isa::force_level(rad_core::isa::CpuLevel::Scalar as i32);
                assert_eq!(row_sums(&logits, max_v, thr, None), base_thr);
                rad_core::isa::force_level(top as i32);
                let disp = row_sums(&logits, max_v, thr, None);
                assert_eq!(disp.eq, base_thr.eq);
                assert!((disp.s - base_thr.s).abs() <= 1e-5 * base_thr.s.max(1.0));
            }
        }
    }

    #[test]
    fn quantile_and_summarise_exact() {
        assert_eq!(quantile(&[], 0.5), 0.0);
        assert_eq!(quantile(&[3.5], 0.99), 3.5);

        let vals = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        assert!((quantile(&vals, 0.0) - 1.0).abs() < 1e-12);
        assert!((quantile(&vals, 0.25) - 2.0).abs() < 1e-12);
        assert!((quantile(&vals, 0.5) - 3.0).abs() < 1e-12);
        assert!((quantile(&vals, 0.9) - 4.6).abs() < 1e-12);
        assert!((quantile(&vals, 1.0) - 5.0).abs() < 1e-12);

        let unsorted = [4.0f32, 1.0, 5.0, 2.0, 3.0];
        let s = summarise(&unsorted, 3, 5.0 * 2.0f64.ln(), 5.0 * 1.5f64.ln());
        assert_eq!(s.n, 5);
        assert!((s.mean - 3.0).abs() < 1e-12);
        assert!((s.median - 3.0).abs() < 1e-12);
        assert!((s.p90 - 4.6).abs() < 1e-12);
        assert!((s.p95 - 4.8).abs() < 1e-12);
        assert!((s.p99 - 4.96).abs() < 1e-12);
        assert!((s.p999 - 4.996).abs() < 1e-12);
        assert!((s.p9999 - 4.9996).abs() < 1e-12);
        assert!((s.max - 5.0).abs() < 1e-12);
        assert!((s.top1 - 0.6).abs() < 1e-12);
        assert!((s.ppl_q - 2.0).abs() < 1e-12);
        assert!((s.ppl_p - 1.5).abs() < 1e-12);

        let empty = summarise(&[], 0, 0.0, 0.0);
        assert_eq!(empty.n, 0);
    }

    #[test]
    fn f16_lut_spot_checks() {
        let lut = f16_to_f32_lut();
        assert_eq!(lut[0x0000], 0.0f32);
        assert_eq!(lut[0x8000].to_bits(), 0x8000_0000);
        assert_eq!(lut[0x3c00], 1.0f32);
        assert_eq!(lut[0xbc00], -1.0f32);
        assert_eq!(lut[0x7c00], f32::INFINITY);
        assert_eq!(lut[0xfc00], f32::NEG_INFINITY);
        assert!(lut[0x7e00].is_nan());
        // Smallest positive subnormal: 2^-24
        assert_eq!(lut[0x0001], 2.0f32.powi(-24));
        // Largest subnormal: (1023/1024) * 2^-14
        assert_eq!(lut[0x03ff], (1023.0f32 / 1024.0f32) * 2.0f32.powi(-14));
    }
}
