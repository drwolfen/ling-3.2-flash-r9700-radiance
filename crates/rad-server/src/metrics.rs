//! Lock-free atomic metrics primitives, vLLM/Radiance bucket layouts, and Prometheus text formatter.

use core::fmt::Write as _;
use core::slice;
use core::sync::atomic::{AtomicU64, Ordering};

/// Atomic floating-point counter using a relaxed CAS loop.
#[derive(Debug)]
pub struct Counter {
    v: AtomicU64,
}

impl Default for Counter {
    fn default() -> Self {
        Self::new()
    }
}

impl Counter {
    pub const fn new() -> Self {
        Self {
            v: AtomicU64::new(0.0f64.to_bits()),
        }
    }

    pub fn inc(&self, delta: f64) {
        let mut cur = self.v.load(Ordering::Relaxed);
        loop {
            let next = (f64::from_bits(cur) + delta).to_bits();
            match self
                .v
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Raises the counter to `total`, a cumulative value kept elsewhere; never lowers it.
    pub fn advance_to(&self, total: f64) {
        let delta = total - self.get();
        if delta > 0.0 {
            self.inc(delta);
        }
    }

    #[inline]
    pub fn get(&self) -> f64 {
        f64::from_bits(self.v.load(Ordering::Relaxed))
    }
}

/// Atomic floating-point gauge.
#[derive(Debug)]
pub struct Gauge {
    v: AtomicU64,
}

impl Default for Gauge {
    fn default() -> Self {
        Self::new()
    }
}

impl Gauge {
    pub const fn new() -> Self {
        Self {
            v: AtomicU64::new(0.0f64.to_bits()),
        }
    }

    #[inline]
    pub fn set(&self, val: f64) {
        self.v.store(val.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn get(&self) -> f64 {
        f64::from_bits(self.v.load(Ordering::Relaxed))
    }
}

/// Lock-free cumulative Prometheus histogram.
///
/// `observe` increments `count` first, then buckets in reverse (widest-first) order with
/// `Ordering::Release`. Readers read buckets in forward (narrowest-first) order and `count` last
/// with `Ordering::Acquire`, guaranteeing `bucket(0) <= bucket(1) <= ... <= count`.
#[derive(Debug)]
pub struct Histogram {
    bounds: Vec<f64>,
    cnt: Box<[AtomicU64]>,
    n: AtomicU64,
    sum: AtomicU64,
}

impl Histogram {
    /// Creates a histogram with ascending cumulative upper bounds.
    pub fn new(bounds: Vec<f64>) -> Self {
        let cnt: Vec<AtomicU64> = (0..bounds.len()).map(|_| AtomicU64::new(0)).collect();
        Self {
            bounds,
            cnt: cnt.into_boxed_slice(),
            n: AtomicU64::new(0),
            sum: AtomicU64::new(0.0f64.to_bits()),
        }
    }

    /// Records a finite observation into all cumulative buckets with `bound >= v`.
    pub fn observe(&self, v: f64) {
        if !v.is_finite() {
            return;
        }
        // Increment total count first, then buckets widest-to-narrowest with Release ordering.
        self.n.fetch_add(1, Ordering::Release);
        for i in (0..self.bounds.len()).rev() {
            if v <= self.bounds[i] {
                self.cnt[i].fetch_add(1, Ordering::Release);
            } else {
                break;
            }
        }
        let mut cur = self.sum.load(Ordering::Relaxed);
        loop {
            let next = (f64::from_bits(cur) + v).to_bits();
            match self
                .sum
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    pub fn bounds(&self) -> &[f64] {
        &self.bounds
    }

    #[inline]
    pub fn bucket(&self, i: usize) -> u64 {
        self.cnt[i].load(Ordering::Acquire)
    }

    #[inline]
    pub fn count(&self) -> u64 {
        self.n.load(Ordering::Acquire)
    }

    #[inline]
    pub fn sum(&self) -> f64 {
        f64::from_bits(self.sum.load(Ordering::Relaxed))
    }

    /// Reads buckets in ascending order with `Acquire`, then `count` with `Acquire`, then `sum`.
    pub fn snapshot(&self) -> (Vec<u64>, u64, f64) {
        let mut buckets = Vec::with_capacity(self.bounds.len());
        for i in 0..self.bounds.len() {
            buckets.push(self.bucket(i));
        }
        let count = self.count();
        let sum = self.sum();
        (buckets, count, sum)
    }
}

/// vLLM time-to-first-token bucket layout (`vllm:time_to_first_token_seconds`).
pub fn buckets_ttft() -> Vec<f64> {
    vec![
        0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5,
        10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
    ]
}

/// vLLM time-per-output-token bucket layout (`vllm:time_per_output_token_seconds`).
pub fn buckets_tpot() -> Vec<f64> {
    vec![
        0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
        20.0, 40.0, 80.0,
    ]
}

/// vLLM request latency bucket layout (`vllm:request_*_seconds`).
pub fn buckets_latency() -> Vec<f64> {
    vec![
        0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0,
        240.0, 480.0, 960.0, 1920.0, 7680.0,
    ]
}

/// vLLM `build_1_2_5_buckets`: mantissas 1, 2, 5 at every decade up to `max_value`.
pub fn buckets_1_2_5(max_value: i64) -> Vec<f64> {
    let max_v = max_value.max(1) as f64;
    let mut out = Vec::new();
    let mant = [1.0, 2.0, 5.0];
    for exp in 0..12 {
        let p10 = 10f64.powi(exp);
        for &m in &mant {
            let v = m * p10;
            if v > max_v {
                return out;
            }
            out.push(v);
        }
    }
    out
}

/// Escapes a Prometheus label value (`\`, `"`, and newline).
pub fn esc_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// Formats a floating-point value for Prometheus text exposition format 0.0.4.
pub fn fmt_prom_num(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "+Inf" } else { "-Inf" }.to_string();
    }
    if v.fract() == 0.0 && v.abs() < 1e15 {
        return format!("{}", v as i64);
    }
    format!("{v}")
}

fn push_prom_num(out: &mut String, v: f64) {
    if v.is_nan() {
        out.push_str("NaN");
    } else if v.is_infinite() {
        out.push_str(if v > 0.0 { "+Inf" } else { "-Inf" });
    } else if v.fract() == 0.0 && v.abs() < 1e15 {
        let _ = write!(out, "{}", v as i64);
    } else {
        let _ = write!(out, "{v}");
    }
}

/// Prometheus text exposition (v0.0.4) builder.
#[derive(Debug, Default)]
pub struct PromWriter {
    out: String,
}

impl PromWriter {
    pub fn new() -> Self {
        Self {
            out: String::with_capacity(4096),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            out: String::with_capacity(cap),
        }
    }

    pub fn help(&mut self, name: &str, doc: &str, kind: &str) {
        self.out.push_str("# HELP ");
        self.out.push_str(name);
        self.out.push(' ');
        self.out.push_str(doc);
        self.out.push('\n');
        self.out.push_str("# TYPE ");
        self.out.push_str(name);
        self.out.push(' ');
        self.out.push_str(kind);
        self.out.push('\n');
    }

    pub fn gauge(&mut self, name: &str, doc: &str, labels: &str, v: f64) {
        self.help(name, doc, "gauge");
        self.out.push_str(name);
        self.out.push_str(labels);
        self.out.push(' ');
        push_prom_num(&mut self.out, v);
        self.out.push('\n');
    }

    pub fn counter(&mut self, name: &str, doc: &str, labels: &str, v: f64) {
        self.help(name, doc, "counter");
        self.out.push_str(name);
        self.out.push_str(labels);
        self.out.push(' ');
        push_prom_num(&mut self.out, v);
        self.out.push('\n');
    }

    /// Formats a cumulative histogram in forward bucket order, followed by `+Inf`, `_sum`, `_count`.
    pub fn histogram(&mut self, name: &str, doc: &str, labels: &str, h: &Histogram) {
        self.help(name, doc, "histogram");
        let (buckets, count, sum) = h.snapshot();
        let has_labels = labels.len() > 2 && labels.starts_with('{') && labels.ends_with('}');
        let prefix = if has_labels {
            &labels[..labels.len() - 1]
        } else {
            ""
        };

        for (i, &bound) in h.bounds().iter().enumerate() {
            self.out.push_str(name);
            self.out.push_str("_bucket");
            if has_labels {
                self.out.push_str(prefix);
                self.out.push_str(",le=\"");
            } else {
                self.out.push_str("{le=\"");
            }
            push_prom_num(&mut self.out, bound);
            self.out.push_str("\"} ");
            push_prom_num(&mut self.out, buckets[i] as f64);
            self.out.push('\n');
        }

        let n_f = count as f64;
        self.out.push_str(name);
        self.out.push_str("_bucket");
        if has_labels {
            self.out.push_str(prefix);
            self.out.push_str(",le=\"+Inf\"} ");
        } else {
            self.out.push_str("{le=\"+Inf\"} ");
        }
        push_prom_num(&mut self.out, n_f);
        self.out.push('\n');

        self.out.push_str(name);
        self.out.push_str("_sum");
        self.out.push_str(labels);
        self.out.push(' ');
        push_prom_num(&mut self.out, sum);
        self.out.push('\n');

        self.out.push_str(name);
        self.out.push_str("_count");
        self.out.push_str(labels);
        self.out.push(' ');
        push_prom_num(&mut self.out, n_f);
        self.out.push('\n');
    }

    pub fn as_str(&self) -> &str {
        &self.out
    }

    pub fn finish(self) -> String {
        self.out
    }
}

/// Creates a new [`Histogram`] with the provided ascending bucket bounds.
///
/// # Safety
/// `bounds` must be null (when `n_bounds == 0`) or readable for `n_bounds` `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_hist_new(bounds: *const f64, n_bounds: usize) -> *mut Histogram {
    let vec = if bounds.is_null() || n_bounds == 0 {
        Vec::new()
    } else {
        slice::from_raw_parts(bounds, n_bounds).to_vec()
    };
    Box::into_raw(Box::new(Histogram::new(vec)))
}

#[no_mangle]
pub extern "C" fn rad_rust_hist_new_ttft() -> *mut Histogram {
    Box::into_raw(Box::new(Histogram::new(buckets_ttft())))
}

#[no_mangle]
pub extern "C" fn rad_rust_hist_new_tpot() -> *mut Histogram {
    Box::into_raw(Box::new(Histogram::new(buckets_tpot())))
}

#[no_mangle]
pub extern "C" fn rad_rust_hist_new_latency() -> *mut Histogram {
    Box::into_raw(Box::new(Histogram::new(buckets_latency())))
}

#[no_mangle]
pub extern "C" fn rad_rust_hist_new_1_2_5(max_value: i64) -> *mut Histogram {
    Box::into_raw(Box::new(Histogram::new(buckets_1_2_5(max_value))))
}

/// Frees a [`Histogram`] allocated by `rad_rust_hist_new*`.
///
/// # Safety
/// `h` must be null or a valid pointer returned by `rad_rust_hist_new*`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_hist_free(h: *mut Histogram) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Observes `v` on `h`.
///
/// # Safety
/// `h` must be null or a valid pointer to [`Histogram`].
#[no_mangle]
pub unsafe extern "C" fn rad_rust_hist_observe(h: *const Histogram, v: f64) {
    if let Some(hist) = h.as_ref() {
        hist.observe(v);
    }
}

/// Returns the number of configured finite upper-bound buckets.
///
/// # Safety
/// `h` must be null or a valid pointer to [`Histogram`].
#[no_mangle]
pub unsafe extern "C" fn rad_rust_hist_len(h: *const Histogram) -> usize {
    match h.as_ref() {
        Some(hist) => hist.bounds().len(),
        None => 0,
    }
}

/// Reads bucket `idx` with `Acquire` ordering (returns 0 if out of range or null).
///
/// # Safety
/// `h` must be null or a valid pointer to [`Histogram`].
#[no_mangle]
pub unsafe extern "C" fn rad_rust_hist_bucket(h: *const Histogram, idx: usize) -> u64 {
    match h.as_ref() {
        Some(hist) if idx < hist.bounds().len() => hist.bucket(idx),
        _ => 0,
    }
}

/// Reads total observation count with `Acquire` ordering.
///
/// # Safety
/// `h` must be null or a valid pointer to [`Histogram`].
#[no_mangle]
pub unsafe extern "C" fn rad_rust_hist_count(h: *const Histogram) -> u64 {
    match h.as_ref() {
        Some(hist) => hist.count(),
        None => 0,
    }
}

/// Reads the cumulative sum of finite observations.
///
/// # Safety
/// `h` must be null or a valid pointer to [`Histogram`].
#[no_mangle]
pub unsafe extern "C" fn rad_rust_hist_sum(h: *const Histogram) -> f64 {
    match h.as_ref() {
        Some(hist) => hist.sum(),
        None => 0.0,
    }
}

/// Takes a monotonic snapshot into caller-provided buffers and returns the number of buckets
/// written.
///
/// # Safety
/// `h` must be null or valid; `out_buckets` must be writable for `n_buckets` `u64`s when non-null;
/// `out_count` and `out_sum` must be writable when non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_hist_snapshot(
    h: *const Histogram,
    out_buckets: *mut u64,
    n_buckets: usize,
    out_count: *mut u64,
    out_sum: *mut f64,
) -> usize {
    let Some(hist) = h.as_ref() else {
        return 0;
    };
    let (buckets, count, sum) = hist.snapshot();
    let copy_n = buckets.len().min(n_buckets);
    if !out_buckets.is_null() && copy_n > 0 {
        let dst = slice::from_raw_parts_mut(out_buckets, copy_n);
        dst.copy_from_slice(&buckets[..copy_n]);
    }
    if !out_count.is_null() {
        *out_count = count;
    }
    if !out_sum.is_null() {
        *out_sum = sum;
    }
    copy_n
}

unsafe fn write_f64_buf(vals: &[f64], out: *mut f64, cap: usize) -> usize {
    if !out.is_null() && cap > 0 {
        let copy_n = vals.len().min(cap);
        slice::from_raw_parts_mut(out, copy_n).copy_from_slice(&vals[..copy_n]);
    }
    vals.len()
}

/// Writes [`buckets_ttft`] into `out` (up to `cap` elements) and returns total length.
///
/// # Safety
/// `out` must be null (when `cap == 0`) or writable for `cap` `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_buckets_ttft(out: *mut f64, cap: usize) -> usize {
    write_f64_buf(&buckets_ttft(), out, cap)
}

/// Writes [`buckets_tpot`] into `out` (up to `cap` elements) and returns total length.
///
/// # Safety
/// `out` must be null (when `cap == 0`) or writable for `cap` `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_buckets_tpot(out: *mut f64, cap: usize) -> usize {
    write_f64_buf(&buckets_tpot(), out, cap)
}

/// Writes [`buckets_latency`] into `out` (up to `cap` elements) and returns total length.
///
/// # Safety
/// `out` must be null (when `cap == 0`) or writable for `cap` `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_buckets_latency(out: *mut f64, cap: usize) -> usize {
    write_f64_buf(&buckets_latency(), out, cap)
}

/// Writes [`buckets_1_2_5`] into `out` (up to `cap` elements) and returns total length.
///
/// # Safety
/// `out` must be null (when `cap == 0`) or writable for `cap` `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_buckets_1_2_5(
    max_value: i64,
    out: *mut f64,
    cap: usize,
) -> usize {
    write_f64_buf(&buckets_1_2_5(max_value), out, cap)
}

/// Escapes Prometheus label bytes `ptr[..len]` and passes the escaped UTF-8 slice to `cb`.
///
/// # Safety
/// `ptr` must be null (when `len == 0`) or readable for `len` bytes; `cb` must be safe to invoke
/// synchronously.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_esc_label(
    ptr: *const u8,
    len: usize,
    cb: Option<extern "C" fn(*mut core::ffi::c_void, *const u8, usize)>,
    ctx: *mut core::ffi::c_void,
) {
    let raw = if ptr.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    };
    let s = String::from_utf8_lossy(raw);
    let escaped = esc_label(&s);
    if let Some(f) = cb {
        f(ctx, escaped.as_ptr(), escaped.len());
    }
}

/// Formats `v` for Prometheus text exposition into `out` (up to `cap - 1` bytes plus NUL),
/// returning the untruncated byte length.
///
/// # Safety
/// `out` must be null (when `cap == 0`) or writable for `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_fmt_prom_num(
    v: f64,
    out: *mut std::os::raw::c_char,
    cap: usize,
) -> usize {
    let mut text = String::with_capacity(32);
    push_prom_num(&mut text, v);
    if !out.is_null() && cap > 0 {
        let bytes = text.as_bytes();
        let copy_len = bytes.len().min(cap - 1);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out as *mut u8, copy_len);
        *out.add(copy_len) = 0;
    }
    text.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn histogram_monotonicity_single_and_concurrent() {
        let h = Arc::new(Histogram::new(vec![0.1, 0.5, 1.0, 5.0, 10.0]));
        h.observe(0.2);
        h.observe(2.0);
        h.observe(100.0);
        h.observe(f64::NAN);
        h.observe(f64::INFINITY);

        let (b, c, s) = h.snapshot();
        assert_eq!(b, vec![0, 1, 1, 2, 2]);
        assert_eq!(c, 3);
        assert!((s - 102.2).abs() < 1e-12);

        // Concurrent writers and readers must always observe non-decreasing buckets <= count.
        let mut writers = Vec::new();
        for t in 0..4 {
            let h2 = Arc::clone(&h);
            writers.push(thread::spawn(move || {
                for i in 0..5_000 {
                    let v = ((i * (t + 1)) % 15) as f64 * 0.8;
                    h2.observe(v);
                }
            }));
        }
        let h_read = Arc::clone(&h);
        let reader = thread::spawn(move || {
            for _ in 0..2_000 {
                let (snap, count, _) = h_read.snapshot();
                for w in snap.windows(2) {
                    assert!(w[0] <= w[1], "bucket inversion: {} > {}", w[0], w[1]);
                }
                assert!(*snap.last().unwrap() <= count);
            }
        });
        for w in writers {
            w.join().unwrap();
        }
        reader.join().unwrap();
        assert_eq!(h.count(), 3 + 4 * 5_000);
    }

    #[test]
    fn bucket_layouts_and_1_2_5() {
        assert_eq!(buckets_ttft().len(), 22);
        assert_eq!(buckets_ttft()[0], 0.001);
        assert_eq!(*buckets_ttft().last().unwrap(), 2560.0);

        assert_eq!(buckets_tpot().len(), 19);
        assert_eq!(buckets_latency().len(), 21);

        assert_eq!(buckets_1_2_5(0), vec![1.0]);
        assert_eq!(buckets_1_2_5(1), vec![1.0]);
        assert_eq!(
            buckets_1_2_5(32768),
            vec![
                1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0,
                10000.0, 20000.0
            ]
        );
        assert_eq!(buckets_1_2_5(100), vec![1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]);
    }

    #[test]
    fn prometheus_formatter_and_c_abi() {
        assert_eq!(esc_label("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");

        let h = rad_rust_hist_new_1_2_5(10);
        unsafe {
            rad_rust_hist_observe(h, 2.0);
            rad_rust_hist_observe(h, 15.0);
            assert_eq!(rad_rust_hist_len(h), 4);
            assert_eq!(rad_rust_hist_count(h), 2);
            assert_eq!(rad_rust_hist_bucket(h, 0), 0);
            assert_eq!(rad_rust_hist_bucket(h, 1), 1);
            assert!((rad_rust_hist_sum(h) - 17.0).abs() < 1e-12);

            let mut out = [0u64; 4];
            let mut cnt = 0u64;
            let mut sum = 0.0f64;
            let n = rad_rust_hist_snapshot(h, out.as_mut_ptr(), 4, &mut cnt, &mut sum);
            assert_eq!(n, 4);
            assert_eq!(out, [0, 1, 1, 1]);
            assert_eq!(cnt, 2);
            assert!((sum - 17.0).abs() < 1e-12);

            let mut pw = PromWriter::new();
            pw.histogram(
                "vllm:request_prompt_tokens",
                "Number of prefill tokens processed.",
                "{model_name=\"qwen\",engine=\"0\"}",
                &*h,
            );
            let txt = pw.finish();
            assert!(txt.contains("# TYPE vllm:request_prompt_tokens histogram\n"));
            assert!(txt.contains("vllm:request_prompt_tokens_bucket{model_name=\"qwen\",engine=\"0\",le=\"2\"} 1\n"));
            assert!(txt.contains("vllm:request_prompt_tokens_bucket{model_name=\"qwen\",engine=\"0\",le=\"+Inf\"} 2\n"));
            assert!(txt.contains("vllm:request_prompt_tokens_sum{model_name=\"qwen\",engine=\"0\"} 17\n"));
            assert!(txt.contains("vllm:request_prompt_tokens_count{model_name=\"qwen\",engine=\"0\"} 2\n"));

            rad_rust_hist_free(h);

            let mut b = [0.0f64; 32];
            assert_eq!(rad_rust_buckets_ttft(b.as_mut_ptr(), 32), 22);
            assert_eq!(rad_rust_buckets_tpot(b.as_mut_ptr(), 32), 19);
            assert_eq!(rad_rust_buckets_latency(b.as_mut_ptr(), 32), 21);
            assert_eq!(rad_rust_buckets_1_2_5(32768, b.as_mut_ptr(), 32), 14);

            extern "C" fn collect_str(ctx: *mut core::ffi::c_void, p: *const u8, n: usize) {
                let s = unsafe { &mut *(ctx as *mut String) };
                s.push_str(unsafe { core::str::from_utf8_unchecked(slice::from_raw_parts(p, n)) });
            }
            let mut lbl = String::new();
            let lraw = b"a\"b\\c\nd";
            rad_rust_esc_label(
                lraw.as_ptr(),
                lraw.len(),
                Some(collect_str),
                (&mut lbl as *mut String) as *mut core::ffi::c_void,
            );
            assert_eq!(lbl, "a\\\"b\\\\c\\nd");

            let mut nbuf = [0 as std::os::raw::c_char; 64];
            let nn = rad_rust_fmt_prom_num(0.014708911, nbuf.as_mut_ptr(), nbuf.len());
            let nc = std::ffi::CStr::from_ptr(nbuf.as_ptr()).to_str().unwrap();
            assert_eq!(nn, nc.len());
            assert_eq!(nc, "0.014708911");
        }
    }
}
