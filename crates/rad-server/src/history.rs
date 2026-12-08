//! Rolling time-series ring buffers, multi-column series windowing, stats, and downsampling.

use core::slice;
use std::collections::BTreeMap;

/// Retention window in seconds (1 hour) matching `History::kKeepS`.
pub const KEEP_SECS: usize = 3600;
/// Default ring capacity at 5 samples/sec (`History::kRows`).
pub const DEFAULT_ROWS: usize = KEEP_SECS * 5;

/// Fixed-capacity circular buffer yielding elements in insertion order (oldest to newest).
#[derive(Clone, Debug)]
pub struct Ring<T> {
    cap: usize,
    buf: Vec<T>,
    head: usize,
}

impl<T> Ring<T> {
    /// Creates an empty ring with maximum capacity `cap`.
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            buf: Vec::with_capacity(cap.min(4096)),
            head: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
    }

    /// Appends `value`, overwriting the oldest element if at capacity.
    pub fn push(&mut self, value: T) {
        if self.cap == 0 {
            return;
        }
        if self.buf.len() < self.cap {
            self.buf.push(value);
        } else {
            self.buf[self.head] = value;
            self.head = (self.head + 1) % self.cap;
        }
    }

    /// Returns the element at logical index `idx` (`0` = oldest, `len - 1` = newest).
    pub fn get(&self, idx: usize) -> Option<&T> {
        let len = self.buf.len();
        if idx >= len {
            return None;
        }
        if len < self.cap {
            Some(&self.buf[idx])
        } else {
            Some(&self.buf[(self.head + idx) % self.cap])
        }
    }

    /// Returns the most recently pushed element.
    pub fn latest(&self) -> Option<&T> {
        if self.buf.is_empty() {
            None
        } else {
            self.get(self.buf.len() - 1)
        }
    }

    /// Returns two contiguous slices `(older, newer)` covering all stored elements in order.
    pub fn as_slices(&self) -> (&[T], &[T]) {
        if self.buf.len() < self.cap || self.head == 0 {
            (&self.buf[..], &[])
        } else {
            (&self.buf[self.head..], &self.buf[..self.head])
        }
    }

    /// Iterates over stored elements from oldest to newest.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        let (a, b) = self.as_slices();
        a.iter().chain(b.iter())
    }
}

/// Timestamped scalar sample for [`Ring<Sample>`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Sample {
    pub t: f64,
    pub v: f64,
}

/// Rounds `v` to 4 significant digits for compact wire/JSON chart output (`history.cpp::round4`).
#[inline]
pub fn round4(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 {
        return v;
    }
    let exp = v.abs().log10().floor();
    let scale = 10f64.powf(3.0 - exp);
    (v * scale).round() / scale
}

/// Result of querying a [`Series`] window after `since`.
#[derive(Clone, Debug, PartialEq)]
pub struct SeriesSlice {
    pub keep_s: usize,
    pub t: Vec<f64>,
    pub cols: BTreeMap<String, Vec<Option<f64>>>,
}

/// Multi-column rolling ring matching `History::Series` in `core/server/history.cpp`.
#[derive(Clone, Debug)]
pub struct Series {
    cap: usize,
    keep_s: usize,
    t: Vec<f64>,
    cols: BTreeMap<String, Vec<f32>>,
    head: usize,
    len: usize,
}

impl Default for Series {
    fn default() -> Self {
        Self::new(DEFAULT_ROWS, KEEP_SECS)
    }
}

impl Series {
    pub fn new(cap: usize, keep_s: usize) -> Self {
        Self {
            cap: cap.max(1),
            keep_s,
            t: Vec::new(),
            cols: BTreeMap::new(),
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Pushes a row at timestamp `at` (rounded to whole milliseconds).
    pub fn push(&mut self, at: f64, row: &[(&str, f64)]) {
        if self.t.is_empty() {
            self.t.resize(self.cap, 0.0);
        }
        let i = self.head;
        self.t[i] = round_ms(at);
        for col in self.cols.values_mut() {
            col[i] = f32::NAN;
        }
        for &(k, v) in row {
            if !v.is_finite() {
                continue;
            }
            if !self.cols.contains_key(k) {
                self.cols.insert(k.to_string(), vec![f32::NAN; self.cap]);
            }
            if let Some(col) = self.cols.get_mut(k) {
                col[i] = v as f32;
            }
        }
        self.head = (self.head + 1) % self.cap;
        if self.len < self.cap {
            self.len += 1;
        }
    }

    /// Queries samples strictly newer than `since` and within `keep_s` of the latest sample.
    pub fn query_since(&self, since: f64) -> SeriesSlice {
        let (indices, times) = select_window(&self.t, self.head, self.len, self.cap, self.keep_s, since);
        let mut cols = BTreeMap::new();
        for (name, col) in &self.cols {
            let Some(vals) = extract_col(col, &indices) else {
                continue;
            };
            cols.insert(name.clone(), vals.into_iter().map(|v| if v.is_finite() { Some(v) } else { None }).collect());
        }
        SeriesSlice {
            keep_s: self.keep_s,
            t: times,
            cols,
        }
    }
}

#[inline]
fn round_ms(at: f64) -> f64 {
    (at * 1000.0).round() / 1000.0
}

fn select_window(
    t: &[f64],
    head: usize,
    len: usize,
    cap: usize,
    keep_s: usize,
    since: f64,
) -> (Vec<usize>, Vec<f64>) {
    let mut times = Vec::new();
    let mut indices = Vec::new();
    if len == 0 || cap == 0 || t.len() < cap {
        return (indices, times);
    }
    let first = (head + cap - len) % cap;
    let newest = t[(head + cap - 1) % cap];
    let oldest = newest - keep_s as f64;
    for k in 0..len {
        let i = (first + k) % cap;
        let ti = t[i];
        if ti > since && ti > oldest {
            indices.push(i);
            times.push(ti);
        }
    }
    (indices, times)
}

fn extract_col(col: &[f32], indices: &[usize]) -> Option<Vec<f64>> {
    let any = indices.iter().any(|&i| i < col.len() && col[i].is_finite());
    if !any {
        return None;
    }
    let vals = indices
        .iter()
        .map(|&i| {
            let v = if i < col.len() { col[i] as f64 } else { f64::NAN };
            if v.is_finite() {
                round4(v)
            } else {
                f64::NAN
            }
        })
        .collect();
    Some(vals)
}

/// Summary statistics over finite samples in a series.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SeriesStats {
    pub count: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub last: f64,
}

impl Default for SeriesStats {
    fn default() -> Self {
        Self {
            count: 0,
            min: f64::NAN,
            max: f64::NAN,
            mean: f64::NAN,
            last: f64::NAN,
        }
    }
}

/// Computes `count`, `min`, `max`, `mean`, and `last` over all finite elements in `values`.
pub fn series_stats(values: &[f64]) -> SeriesStats {
    let mut stats = SeriesStats::default();
    let mut sum = 0.0f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            continue;
        }
        stats.count += 1;
        sum += v;
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        stats.last = v;
    }
    if stats.count > 0 {
        stats.min = min;
        stats.max = max;
        stats.mean = sum / stats.count as f64;
    }
    stats
}

/// Downsamples `(ts, ys)` to at most `max_points` buckets by averaging each bucket.
pub fn downsample_avg(ts: &[f64], ys: &[f64], max_points: usize) -> (Vec<f64>, Vec<f64>) {
    let n = ts.len().min(ys.len());
    if n == 0 || max_points == 0 {
        return (Vec::new(), Vec::new());
    }
    if n <= max_points {
        return (ts[..n].to_vec(), ys[..n].to_vec());
    }
    let mut out_t = Vec::with_capacity(max_points);
    let mut out_y = Vec::with_capacity(max_points);
    for b in 0..max_points {
        let start = b * n / max_points;
        let end = (b + 1) * n / max_points;
        if start >= end {
            continue;
        }
        let mut t_sum = 0.0;
        let mut t_cnt = 0usize;
        let mut y_sum = 0.0;
        let mut y_cnt = 0usize;
        for i in start..end {
            if ts[i].is_finite() {
                t_sum += ts[i];
                t_cnt += 1;
            }
            if ys[i].is_finite() {
                y_sum += ys[i];
                y_cnt += 1;
            }
        }
        let bt = if t_cnt > 0 {
            t_sum / t_cnt as f64
        } else {
            f64::NAN
        };
        let by = if y_cnt > 0 {
            y_sum / y_cnt as f64
        } else {
            f64::NAN
        };
        out_t.push(bt);
        out_y.push(by);
    }
    (out_t, out_y)
}

#[no_mangle]
pub extern "C" fn rad_rust_ring_f64_new(cap: usize) -> *mut Ring<f64> {
    Box::into_raw(Box::new(Ring::new(cap)))
}

/// Frees a [`Ring<f64>`] allocated by [`rad_rust_ring_f64_new`].
///
/// # Safety
/// `r` must be null or a valid pointer from `rad_rust_ring_f64_new`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ring_f64_free(r: *mut Ring<f64>) {
    if !r.is_null() {
        drop(Box::from_raw(r));
    }
}

/// # Safety
/// `r` must be null or a valid mutable pointer to `Ring<f64>`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ring_f64_push(r: *mut Ring<f64>, val: f64) {
    if let Some(ring) = r.as_mut() {
        ring.push(val);
    }
}

/// # Safety
/// `r` must be null or a valid pointer to `Ring<f64>`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ring_f64_len(r: *const Ring<f64>) -> usize {
    match r.as_ref() {
        Some(ring) => ring.len(),
        None => 0,
    }
}

/// # Safety
/// `r` must be null or a valid pointer to `Ring<f64>`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ring_f64_cap(r: *const Ring<f64>) -> usize {
    match r.as_ref() {
        Some(ring) => ring.capacity(),
        None => 0,
    }
}

/// # Safety
/// `r` must be null or a valid mutable pointer to `Ring<f64>`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ring_f64_clear(r: *mut Ring<f64>) {
    if let Some(ring) = r.as_mut() {
        ring.clear();
    }
}

/// # Safety
/// `r` must be null or a valid pointer to `Ring<f64>`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ring_f64_get(r: *const Ring<f64>, idx: usize) -> f64 {
    match r.as_ref().and_then(|ring| ring.get(idx)) {
        Some(&v) => v,
        None => f64::NAN,
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_ts_ring_new(cap: usize) -> *mut Ring<Sample> {
    Box::into_raw(Box::new(Ring::new(cap)))
}

/// # Safety
/// `r` must be null or a valid pointer from `rad_rust_ts_ring_new`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ts_ring_free(r: *mut Ring<Sample>) {
    if !r.is_null() {
        drop(Box::from_raw(r));
    }
}

/// # Safety
/// `r` must be null or a valid mutable pointer to `Ring<Sample>`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ts_ring_push(r: *mut Ring<Sample>, t: f64, v: f64) {
    if let Some(ring) = r.as_mut() {
        ring.push(Sample { t, v });
    }
}

/// # Safety
/// `r` must be null or a valid pointer to `Ring<Sample>`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ts_ring_len(r: *const Ring<Sample>) -> usize {
    match r.as_ref() {
        Some(ring) => ring.len(),
        None => 0,
    }
}

/// Computes summary stats over samples in `r` with `sample.t > since`.
///
/// # Safety
/// `r` must be null or valid; `out` must be writable when non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ts_ring_stats(
    r: *const Ring<Sample>,
    since: f64,
    out: *mut SeriesStats,
) -> usize {
    let Some(ring) = r.as_ref() else {
        return 0;
    };
    let vals: Vec<f64> = ring
        .iter()
        .filter(|s| s.t > since)
        .map(|s| s.v)
        .collect();
    let stats = series_stats(&vals);
    if !out.is_null() {
        *out = stats;
    }
    stats.count
}

/// Downsamples samples in `r` with `sample.t > since` into at most `max_points` buckets.
///
/// # Safety
/// `r` must be null or valid; `out_ts` and `out_ys` must be writable for `max_points` `f64`s
/// when non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_ts_ring_downsample(
    r: *const Ring<Sample>,
    since: f64,
    max_points: usize,
    out_ts: *mut f64,
    out_ys: *mut f64,
) -> usize {
    let Some(ring) = r.as_ref() else {
        return 0;
    };
    let mut ts = Vec::new();
    let mut ys = Vec::new();
    for s in ring.iter() {
        if s.t > since {
            ts.push(s.t);
            ys.push(s.v);
        }
    }
    let (dts, dys) = downsample_avg(&ts, &ys, max_points);
    let m = dts.len();
    if !out_ts.is_null() && m > 0 {
        slice::from_raw_parts_mut(out_ts, m).copy_from_slice(&dts);
    }
    if !out_ys.is_null() && m > 0 {
        slice::from_raw_parts_mut(out_ys, m).copy_from_slice(&dys);
    }
    m
}

/// Rounds `v` to 4 significant digits for compact wire/JSON chart output.
#[no_mangle]
pub extern "C" fn rad_rust_history_round4(v: f64) -> f64 {
    round4(v)
}

/// Rounds `at` to whole milliseconds for [`Series`] timestamp storage.
#[no_mangle]
pub extern "C" fn rad_rust_series_round_ms(at: f64) -> f64 {
    round_ms(at)
}

/// Selects ring indices and timestamps in `t[..t_len]` strictly newer than `since` and within
/// `keep_s` of the latest sample. Writes up to `out_cap` elements into `out_idx`/`out_t` and
/// returns the total selected count.
///
/// # Safety
/// `t_ptr` must be readable for `t_len` `f64`s when `t_len > 0`; `out_idx` and `out_t` must be
/// writable for `out_cap` elements when non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_series_select_window(
    t_ptr: *const f64,
    t_len: usize,
    head: usize,
    len: usize,
    keep_s: usize,
    since: f64,
    out_idx: *mut usize,
    out_t: *mut f64,
    out_cap: usize,
) -> usize {
    let t = if t_ptr.is_null() || t_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(t_ptr, t_len)
    };
    let (indices, times) = select_window(t, head, len, t_len, keep_s, since);
    let copy_n = indices.len().min(out_cap);
    if !out_idx.is_null() && copy_n > 0 {
        slice::from_raw_parts_mut(out_idx, copy_n).copy_from_slice(&indices[..copy_n]);
    }
    if !out_t.is_null() && copy_n > 0 {
        slice::from_raw_parts_mut(out_t, copy_n).copy_from_slice(&times[..copy_n]);
    }
    indices.len()
}

/// Extracts and `round4`-quantizes `col[idx]` for each `idx` in `idx_ptr[..idx_len]`. Returns
/// `false` if no selected element is finite (column omitted); otherwise writes `idx_len` `f64`
/// values (`NaN` for gaps) into `out_vals`.
///
/// # Safety
/// `col_ptr` must be readable for `col_len` `f32`s; `idx_ptr` must be readable for `idx_len`
/// `usize`s; `out_vals` must be writable for `idx_len` `f64`s when non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_series_extract_col(
    col_ptr: *const f32,
    col_len: usize,
    idx_ptr: *const usize,
    idx_len: usize,
    out_vals: *mut f64,
) -> bool {
    if col_ptr.is_null() || col_len == 0 || idx_ptr.is_null() || idx_len == 0 {
        return false;
    }
    let col = slice::from_raw_parts(col_ptr, col_len);
    let indices = slice::from_raw_parts(idx_ptr, idx_len);
    let Some(vals) = extract_col(col, indices) else {
        return false;
    };
    if !out_vals.is_null() {
        slice::from_raw_parts_mut(out_vals, idx_len).copy_from_slice(&vals);
    }
    true
}

/// Computes summary statistics over `n` values from `values`, returning finite count.
///
/// # Safety
/// `values` must be null (when `n == 0`) or readable for `n` `f64`s; `out` must be writable
/// when non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_series_stats(
    values: *const f64,
    n: usize,
    out: *mut SeriesStats,
) -> usize {
    let s = if values.is_null() || n == 0 {
        &[]
    } else {
        slice::from_raw_parts(values, n)
    };
    let stats = series_stats(s);
    if !out.is_null() {
        *out = stats;
    }
    stats.count
}

/// Downsamples `(ts, ys)` of length `n` into at most `max_points` points.
///
/// # Safety
/// `ts` and `ys` must be readable for `n` `f64`s when `n > 0`; `out_ts` and `out_ys` must be
/// writable for `max_points` `f64`s when non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_series_downsample(
    ts: *const f64,
    ys: *const f64,
    n: usize,
    max_points: usize,
    out_ts: *mut f64,
    out_ys: *mut f64,
) -> usize {
    if ts.is_null() || ys.is_null() || n == 0 || max_points == 0 {
        return 0;
    }
    let ts_s = slice::from_raw_parts(ts, n);
    let ys_s = slice::from_raw_parts(ys, n);
    let (dts, dys) = downsample_avg(ts_s, ys_s, max_points);
    let m = dts.len();
    if !out_ts.is_null() && m > 0 {
        slice::from_raw_parts_mut(out_ts, m).copy_from_slice(&dts);
    }
    if !out_ys.is_null() && m > 0 {
        slice::from_raw_parts_mut(out_ys, m).copy_from_slice(&dys);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_wraparound_and_order() {
        let mut r = Ring::new(3);
        assert!(r.is_empty());
        assert_eq!(r.latest(), None);

        r.push(10);
        r.push(20);
        r.push(30);
        r.push(40);
        r.push(50);

        assert_eq!(r.len(), 3);
        assert_eq!(r.get(0), Some(&30));
        assert_eq!(r.get(1), Some(&40));
        assert_eq!(r.get(2), Some(&50));
        assert_eq!(r.get(3), None);
        assert_eq!(r.latest(), Some(&50));
        let collected: Vec<i32> = r.iter().copied().collect();
        assert_eq!(collected, vec![30, 40, 50]);

        r.clear();
        assert!(r.is_empty());
    }

    #[test]
    fn series_push_and_windowing() {
        let mut s = Series::new(4, 10);
        s.push(1.0004, &[("decode", 12.3456), ("busy", 1.0)]);
        s.push(5.0, &[("decode", 20.0)]);
        s.push(12.0, &[("busy", 0.0)]);

        // Latest is 12.0; oldest retained within keep_s=10 is > 2.0, so t=1.0 is outside window.
        let win = s.query_since(0.0);
        assert_eq!(win.keep_s, 10);
        assert_eq!(win.t, vec![5.0, 12.0]);
        assert_eq!(win.cols["decode"], vec![Some(20.0), None]);
        assert_eq!(win.cols["busy"], vec![None, Some(0.0)]);
    }

    #[test]
    fn stats_downsample_and_c_abi() {
        let vals = [1.0, f64::NAN, 3.0, 5.0, 7.0];
        let st = series_stats(&vals);
        assert_eq!(st.count, 4);
        assert_eq!(st.min, 1.0);
        assert_eq!(st.max, 7.0);
        assert_eq!(st.mean, 4.0);
        assert_eq!(st.last, 7.0);

        let ts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let ys = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let (dt, dy) = downsample_avg(&ts, &ys, 3);
        assert_eq!(dt, vec![0.5, 2.5, 4.5]);
        assert_eq!(dy, vec![15.0, 35.0, 55.0]);

        unsafe {
            let r = rad_rust_ring_f64_new(2);
            rad_rust_ring_f64_push(r, 1.5);
            rad_rust_ring_f64_push(r, 2.5);
            rad_rust_ring_f64_push(r, 3.5);
            assert_eq!(rad_rust_ring_f64_len(r), 2);
            assert_eq!(rad_rust_ring_f64_cap(r), 2);
            assert_eq!(rad_rust_ring_f64_get(r, 0), 2.5);
            assert_eq!(rad_rust_ring_f64_get(r, 1), 3.5);
            rad_rust_ring_f64_clear(r);
            assert_eq!(rad_rust_ring_f64_len(r), 0);
            rad_rust_ring_f64_free(r);

            let tsr = rad_rust_ts_ring_new(8);
            for i in 0..6 {
                rad_rust_ts_ring_push(tsr, i as f64, (i + 1) as f64 * 10.0);
            }
            assert_eq!(rad_rust_ts_ring_len(tsr), 6);
            let mut c_st = SeriesStats::default();
            let cnt = rad_rust_ts_ring_stats(tsr, 1.0, &mut c_st);
            assert_eq!(cnt, 4);
            assert_eq!(c_st.min, 30.0);
            assert_eq!(c_st.max, 60.0);
            assert_eq!(c_st.last, 60.0);

            let mut out_t = [0.0f64; 2];
            let mut out_y = [0.0f64; 2];
            let m = rad_rust_ts_ring_downsample(tsr, 1.0, 2, out_t.as_mut_ptr(), out_y.as_mut_ptr());
            assert_eq!(m, 2);
            assert_eq!(out_t, [2.5, 4.5]);
            assert_eq!(out_y, [35.0, 55.0]);
            rad_rust_ts_ring_free(tsr);

            let mut s_st = SeriesStats::default();
            assert_eq!(rad_rust_series_stats(ys.as_ptr(), ys.len(), &mut s_st), 6);
            assert_eq!(s_st.mean, 35.0);
            let mut out_t3 = [0.0f64; 3];
            let mut out_y3 = [0.0f64; 3];
            let m2 = rad_rust_series_downsample(
                ts.as_ptr(),
                ys.as_ptr(),
                ts.len(),
                3,
                out_t3.as_mut_ptr(),
                out_y3.as_mut_ptr(),
            );
            assert_eq!(m2, 3);
            assert_eq!(out_t3, [0.5, 2.5, 4.5]);
            assert_eq!(out_y3, [15.0, 35.0, 55.0]);

            assert_eq!(rad_rust_history_round4(68.4000015), 68.4);
            assert_eq!(rad_rust_series_round_ms(10.0004), 10.0);

            let ring_t = [10.0, 11.0, 12.0, 0.0];
            let mut idx_out = [0usize; 4];
            let mut t_out = [0.0f64; 4];
            let n_sel = rad_rust_series_select_window(
                ring_t.as_ptr(),
                ring_t.len(),
                3,
                3,
                3600,
                10.0,
                idx_out.as_mut_ptr(),
                t_out.as_mut_ptr(),
                4,
            );
            assert_eq!(n_sel, 2);
            assert_eq!(&idx_out[..2], &[1, 2]);
            assert_eq!(&t_out[..2], &[11.0, 12.0]);

            let col = [1.0f32, f32::NAN, 68.4f32, 0.0f32];
            let mut col_out = [0.0f64; 2];
            assert!(rad_rust_series_extract_col(
                col.as_ptr(),
                col.len(),
                idx_out.as_ptr(),
                2,
                col_out.as_mut_ptr(),
            ));
            assert!(col_out[0].is_nan());
            assert_eq!(col_out[1], 68.4);
        }
    }
}
