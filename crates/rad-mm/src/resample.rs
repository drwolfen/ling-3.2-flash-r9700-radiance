//! Streaming Kaiser-windowed sinc audio resampler, matching `core/mm/resample.cpp`.

use rad_core::isa::{active_level, CpuLevel};

/// Supported common sample rates in Hz, matching `kRates` in `core/mm/resample.cpp`.
pub const RATES: [i32; 9] = [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000];

const LOBES: f64 = 16.0;
const ROLLOFF: f64 = 0.92;
const BETA: f64 = 8.0;
const DROP_AT: i64 = 8192;

fn gcd(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.abs()
}

/// Zeroth-order modified Bessel function of the first kind `I_0(x)`.
#[inline]
pub fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..64 {
        let factor = x / (2.0 * k as f64);
        term *= factor * factor;
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

#[inline]
fn dot_f32_scalar(x: &[f32], h: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (&xv, &hv) in x.iter().zip(h.iter()) {
        acc += xv * hv;
    }
    acc
}

/// AVX2+FMA `f32` dot product over `len` elements.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported on the CPU and `x` and `h`
/// are valid for `len` contiguous `f32` reads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
pub unsafe fn dot_f32_avx2(x: *const f32, h: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        let vx0 = _mm256_loadu_ps(x.add(i));
        let vh0 = _mm256_loadu_ps(h.add(i));
        acc0 = _mm256_fmadd_ps(vx0, vh0, acc0);
        let vx1 = _mm256_loadu_ps(x.add(i + 8));
        let vh1 = _mm256_loadu_ps(h.add(i + 8));
        acc1 = _mm256_fmadd_ps(vx1, vh1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= len {
        let vx = _mm256_loadu_ps(x.add(i));
        let vh = _mm256_loadu_ps(h.add(i));
        acc0 = _mm256_fmadd_ps(vx, vh, acc0);
        i += 8;
    }
    let hi = _mm256_extractf128_ps::<1>(acc0);
    let lo = _mm256_castps256_ps128(acc0);
    let mut sum128 = _mm_add_ps(lo, hi);
    sum128 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    sum128 = _mm_add_ss(sum128, _mm_shuffle_ps::<0x55>(sum128, sum128));
    let mut acc = _mm_cvtss_f32(sum128);
    while i < len {
        acc += *x.add(i) * *h.add(i);
        i += 1;
    }
    acc
}

/// Streaming polyphase Kaiser-windowed sinc resampler for mono `f32` audio.
#[derive(Debug, Clone)]
pub struct Resampler {
    up: i32,
    down: i32,
    half: i32,
    taps: Vec<f32>,
    in_buf: Vec<f32>,
    base: i64,
    next: i64,
    n_in: i64,
}

impl Resampler {
    /// Returns whether `rate` is one of the standard rates in [`RATES`].
    pub fn takes(rate: i32) -> bool {
        RATES.contains(&rate)
    }

    /// Formats the supported rates as a comma-separated list.
    pub fn rates() -> String {
        RATES
            .iter()
            .map(|r| r.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Builds a resampler converting from `from` Hz to `to` Hz.
    pub fn new(from: i32, to: i32) -> Self {
        assert!(from > 0 && to > 0, "sample rates must be positive");
        let g = gcd(from, to);
        let up = to / g;
        let down = from / g;
        let mut half = 0i32;
        let mut taps = Vec::new();

        if up != down {
            let fc = 0.5 * ROLLOFF * (1.0_f64).min(up as f64 / down as f64);
            half = (LOBES / (2.0 * fc)).ceil() as i32;
            let stride = (2 * half) as usize;
            taps = vec![0.0_f32; up as usize * stride];
            let i0b = bessel_i0(BETA);

            for p in 0..up {
                let frac = p as f64 / up as f64;
                let h = &mut taps[p as usize * stride..(p as usize + 1) * stride];
                let mut sum = 0.0_f64;
                for k in 0..(2 * half) {
                    let t = (k - half + 1) as f64 - frac;
                    let x = 2.0 * fc * t;
                    let sinc = if x == 0.0 {
                        1.0
                    } else {
                        let px = std::f64::consts::PI * x;
                        px.sin() / px
                    };
                    let r = t / half as f64;
                    let w = if r.abs() >= 1.0 {
                        0.0
                    } else {
                        bessel_i0(BETA * (1.0 - r * r).sqrt()) / i0b
                    };
                    let val = (sinc * w) as f32;
                    h[k as usize] = val;
                    sum += val as f64;
                }
                for tap in h.iter_mut() {
                    *tap = (*tap as f64 / sum) as f32;
                }
            }
        }

        let mut r = Self {
            up,
            down,
            half,
            taps,
            in_buf: Vec::new(),
            base: 0,
            next: 0,
            n_in: 0,
        };
        r.reset();
        r
    }

    /// Resets stream history back to initial silence.
    pub fn reset(&mut self) {
        let prefix = (self.half - 1).max(0) as usize;
        self.in_buf.clear();
        self.in_buf.resize(prefix, 0.0_f32);
        self.base = -(prefix as i64);
        self.next = 0;
        self.n_in = 0;
    }

    /// Appends to `out` every output sample determined by `input` so far.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.up == self.down {
            out.extend_from_slice(input);
            return;
        }
        self.in_buf.extend_from_slice(input);
        self.n_in += input.len() as i64;

        let stride = (2 * self.half) as usize;
        let up = self.up as i64;
        let down = self.down as i64;
        let half = self.half as i64;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = active_level() >= CpuLevel::Avx2;

        loop {
            let pos = self.next * down;
            let c = pos / up;
            if c + half >= self.n_in {
                break;
            }
            let phase = (pos % up) as usize;
            let x_off = (c - half + 1 - self.base) as usize;
            let h = &self.taps[phase * stride..(phase + 1) * stride];
            let x = &self.in_buf[x_off..x_off + stride];

            #[cfg(target_arch = "x86_64")]
            let acc = if use_avx2 {
                // SAFETY: `use_avx2` verifies AVX2+FMA support and `x` and `h` both have `stride` elements.
                unsafe { dot_f32_avx2(x.as_ptr(), h.as_ptr(), stride) }
            } else {
                dot_f32_scalar(x, h)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let acc = dot_f32_scalar(x, h);

            out.push(acc);
            self.next += 1;
        }

        let keep = (self.next * down) / up - half + 1;
        if keep - self.base >= DROP_AT {
            let drop_n = (keep - self.base) as usize;
            self.in_buf.drain(..drop_n);
            self.base = keep;
        }
    }

    /// Flushes the remaining output samples against trailing silence and resets state.
    pub fn flush(&mut self, out: &mut Vec<f32>) {
        if self.up != self.down {
            let up = self.up as i64;
            let down = self.down as i64;
            let total = (self.n_in * up + down - 1) / down;
            let silence = vec![0.0_f32; (2 * self.half + self.down) as usize];
            let mut rest = Vec::new();
            self.push(&silence, &mut rest);
            let want = total - (self.next - rest.len() as i64);
            let keep = want.clamp(0, rest.len() as i64) as usize;
            out.extend_from_slice(&rest[..keep]);
        }
        self.reset();
    }
}

/// Allocates a new [`Resampler`] converting from `from` Hz to `to` Hz.
///
/// Returns null if either rate is not positive.
#[no_mangle]
pub extern "C" fn rad_rust_resampler_new(from: i32, to: i32) -> *mut Resampler {
    if from <= 0 || to <= 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(Resampler::new(from, to)))
}

/// Frees a [`Resampler`] previously created by [`rad_rust_resampler_new`].
///
/// # Safety
/// `r` must be null or a pointer returned by [`rad_rust_resampler_new`] not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_resampler_free(r: *mut Resampler) {
    if !r.is_null() {
        drop(Box::from_raw(r));
    }
}

/// Resets a [`Resampler`] to its initial silent history.
///
/// # Safety
/// `r` must be null or a valid pointer to a [`Resampler`].
#[no_mangle]
pub unsafe extern "C" fn rad_rust_resampler_reset(r: *mut Resampler) {
    if let Some(resampler) = r.as_mut() {
        resampler.reset();
    }
}

/// Pushes `n` input samples into `r`, writing up to `out_cap` output samples into `out`.
///
/// Returns the number of samples written to `out`.
///
/// # Safety
/// `r` must be null or valid; `input` must be valid for `n` reads when `n > 0`;
/// `out` must be valid for `out_cap` writes when `out_cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_resampler_push(
    r: *mut Resampler,
    input: *const f32,
    n: usize,
    out: *mut f32,
    out_cap: usize,
) -> usize {
    let Some(resampler) = r.as_mut() else {
        return 0;
    };
    if n > 0 && input.is_null() {
        return 0;
    }
    let in_slice = if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(input, n)
    };
    let mut tmp = Vec::new();
    resampler.push(in_slice, &mut tmp);
    if out.is_null() || out_cap == 0 {
        return 0;
    }
    let count = tmp.len().min(out_cap);
    std::ptr::copy_nonoverlapping(tmp.as_ptr(), out, count);
    count
}

/// Returns whether `rate` is one of the standard rates supported by [`Resampler`].
#[no_mangle]
pub extern "C" fn rad_rust_resampler_takes(rate: i32) -> bool {
    Resampler::takes(rate)
}

/// Formats the comma-separated supported sample rates into `out` (up to `cap - 1` bytes plus NUL)
/// and returns the untruncated byte length.
///
/// # Safety
/// `out` must be null (when `cap == 0`) or writable for `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_resampler_rates(
    out: *mut std::os::raw::c_char,
    cap: usize,
) -> usize {
    let text = Resampler::rates();
    if !out.is_null() && cap > 0 {
        let bytes = text.as_bytes();
        let copy_len = bytes.len().min(cap - 1);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out as *mut u8, copy_len);
        *out.add(copy_len) = 0;
    }
    text.len()
}

/// Flushes remaining output samples from `r` into `out` (up to `out_cap`) and resets `r`.
///
/// Returns the number of samples written to `out`.
///
/// # Safety
/// `r` must be null or valid; `out` must be valid for `out_cap` writes when `out_cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_resampler_flush(
    r: *mut Resampler,
    out: *mut f32,
    out_cap: usize,
) -> usize {
    let Some(resampler) = r.as_mut() else {
        return 0;
    };
    let mut tmp = Vec::new();
    resampler.flush(&mut tmp);
    if out.is_null() || out_cap == 0 {
        return 0;
    }
    let count = tmp.len().min(out_cap);
    std::ptr::copy_nonoverlapping(tmp.as_ptr(), out, count);
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use rad_core::isa::{detect_level, force_level};
    use std::sync::Mutex;

    static ISA_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn supported_rates() {
        for &r in &RATES {
            assert!(Resampler::takes(r));
            assert!(rad_rust_resampler_takes(r));
        }
        assert!(!Resampler::takes(44101));
        assert!(!rad_rust_resampler_takes(44101));
        assert!(Resampler::rates().contains("16000"));
        assert!(Resampler::rates().contains("48000"));
        let mut buf = [0 as std::os::raw::c_char; 128];
        let n = unsafe { rad_rust_resampler_rates(buf.as_mut_ptr(), buf.len()) };
        let cstr = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
        assert_eq!(n, Resampler::rates().len());
        assert_eq!(cstr.to_str().unwrap(), Resampler::rates());
    }

    #[test]
    fn unity_dc_gain() {
        let mut r = Resampler::new(48000, 16000);
        let input = vec![0.75_f32; 4800];
        let mut out = Vec::new();
        r.push(&input, &mut out);
        // Steady-state region away from leading/trailing zero padding must equal DC input.
        assert!(out.len() > 200);
        for &y in &out[100..out.len() - 50] {
            assert!((y - 0.75).abs() < 1e-5, "DC drift: {y}");
        }
    }

    #[test]
    fn downsample_48000_to_16000_length_and_energy() {
        let n_in = 48000usize;
        let freq = 1000.0_f64;
        let input: Vec<f32> = (0..n_in)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / 48000.0).sin() as f32)
            .collect();

        let mut r = Resampler::new(48000, 16000);
        let mut out = Vec::new();
        r.push(&input, &mut out);
        r.flush(&mut out);

        assert_eq!(out.len(), 16000);

        let in_energy: f64 = input[1000..n_in - 1000]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / (n_in - 2000) as f64;
        let out_energy: f64 = out[500..out.len() - 500]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / (out.len() - 1000) as f64;
        assert!(
            (in_energy - out_energy).abs() < 5e-3,
            "energy mismatch: in={in_energy} out={out_energy}"
        );
    }

    #[test]
    fn push_and_flush_chunked_parity() {
        let input: Vec<f32> = (0..12000)
            .map(|i| ((i as f32 * 0.03).sin() + 0.5 * (i as f32 * 0.07).cos()) * 0.5)
            .collect();

        let mut whole_resampler = Resampler::new(44100, 16000);
        let mut whole_out = Vec::new();
        whole_resampler.push(&input, &mut whole_out);
        whole_resampler.flush(&mut whole_out);

        let mut chunk_resampler = Resampler::new(44100, 16000);
        let mut chunk_out = Vec::new();
        for chunk in input.chunks(137) {
            chunk_resampler.push(chunk, &mut chunk_out);
        }
        chunk_resampler.flush(&mut chunk_out);

        assert_eq!(whole_out, chunk_out);

        // Also test passthrough when from == to.
        let mut id = Resampler::new(16000, 16000);
        let mut id_out = Vec::new();
        id.push(&input[..256], &mut id_out);
        id.flush(&mut id_out);
        assert_eq!(id_out, input[..256]);
    }

    #[test]
    fn scalar_and_avx2_match_and_c_abi_works() {
        let _guard = ISA_LOCK.lock().unwrap();
        let top = detect_level();

        let input: Vec<f32> = (0..4800)
            .map(|i| (i as f32 * 0.05).sin() * 0.8)
            .collect();

        force_level(CpuLevel::Scalar as i32);
        let mut r_sc = Resampler::new(48000, 16000);
        let mut out_sc = Vec::new();
        r_sc.push(&input, &mut out_sc);
        r_sc.flush(&mut out_sc);

        force_level(top as i32);
        let mut r_top = Resampler::new(48000, 16000);
        let mut out_top = Vec::new();
        r_top.push(&input, &mut out_top);
        r_top.flush(&mut out_top);

        assert_eq!(out_sc.len(), out_top.len());
        for (&a, &b) in out_sc.iter().zip(out_top.iter()) {
            assert!((a - b).abs() < 1e-5, "scalar={a} top={b}");
        }

        // Exercise C ABI lifecycle.
        assert!(rad_rust_resampler_new(0, 16000).is_null());
        let ptr = rad_rust_resampler_new(48000, 16000);
        assert!(!ptr.is_null());
        let mut c_out = vec![0.0_f32; 4096];
        let mut total = 0usize;
        unsafe {
            let n1 = rad_rust_resampler_push(
                ptr,
                input.as_ptr(),
                input.len(),
                c_out.as_mut_ptr(),
                c_out.len(),
            );
            total += n1;
            let n2 = rad_rust_resampler_flush(
                ptr,
                c_out[total..].as_mut_ptr(),
                c_out.len() - total,
            );
            total += n2;
            rad_rust_resampler_reset(ptr);
            rad_rust_resampler_free(ptr);
        }
        assert_eq!(total, out_top.len());
        assert_eq!(&c_out[..total], &out_top[..]);
    }
}
