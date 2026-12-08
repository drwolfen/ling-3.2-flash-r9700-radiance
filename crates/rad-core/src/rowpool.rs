//! Persistent worker pool for independent row loops, mirroring `core/util/rowpool.cpp`.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicI64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

struct Loop {
    invoke: unsafe fn(*const (), i64),
    ctx: *const (),
    rows: i64,
    next: AtomicI64,
    max_help: i32,
    help: i32,
}

// SAFETY: `Loop` is shared only while callers guarantee `invoke` and `ctx` are `Sync`.
unsafe impl Sync for Loop {}

struct PoolState {
    q: VecDeque<*mut Loop>,
    started: i32,
}

// SAFETY: `*mut Loop` entries point to stack-pinned `Loop` values kept alive until `help == 0`.
unsafe impl Send for PoolState {}

struct Pool {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
    cap: AtomicI32,
}

impl Pool {
    fn new() -> Self {
        let hw = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let cap = hw.saturating_sub(1).min(15) as i32;
        Self {
            state: Mutex::new(PoolState {
                q: VecDeque::new(),
                started: 0,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            cap: AtomicI32::new(cap),
        }
    }

    fn cap(&self) -> i32 {
        self.cap.load(Ordering::Relaxed)
    }

    fn start(&self, state: &mut PoolState, want: i32) {
        while state.started < want {
            if std::thread::Builder::new()
                .name("rad-rows".to_string())
                .spawn(|| pool().work())
                .is_err()
            {
                self.cap.store(state.started, Ordering::Relaxed);
                return;
            }
            state.started += 1;
        }
    }

    /// Picks the oldest queued loop that still has unstarted rows and room for helpers.
    ///
    /// # Safety
    /// Caller must hold `self.state`.
    unsafe fn pick(q: &VecDeque<*mut Loop>) -> Option<*mut Loop> {
        for &ptr in q {
            let l = &*ptr;
            if l.help < l.max_help && l.next.load(Ordering::Relaxed) < l.rows {
                return Some(ptr);
            }
        }
        None
    }

    fn work(&self) {
        let mut guard = self.state.lock().unwrap();
        loop {
            let l_ptr = loop {
                // SAFETY: `self.state` is locked, so every pointer in `guard.q` is live.
                if let Some(p) = unsafe { Self::pick(&guard.q) } {
                    break p;
                }
                guard = self.work_cv.wait(guard).unwrap();
            };

            // SAFETY: `l_ptr` remains valid while `help > 0`.
            let (rows, invoke, ctx) = unsafe {
                let l = &mut *l_ptr;
                l.help += 1;
                (l.rows, l.invoke, l.ctx)
            };
            drop(guard);

            let help_guard = HelpGuard {
                pool: self,
                l_ptr,
                released: false,
            };

            // SAFETY: `l_ptr` stays alive until `help_guard` decrements `help`.
            let next_ref = unsafe { &(*l_ptr).next };
            loop {
                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                if i >= rows {
                    break;
                }
                // SAFETY: Caller guaranteed `invoke(ctx, i)` is thread-safe (`Sync`).
                unsafe { invoke(ctx, i) };
            }

            guard = help_guard.finish();
        }
    }

    fn run<F: Fn(i64) + Sync>(&self, rows: i64, width: i32, f: F) {
        unsafe fn trampoline<F: Fn(i64) + Sync>(ctx: *const (), row: i64) {
            let f = &*(ctx as *const F);
            f(row);
        }

        let mut loop_state = Loop {
            invoke: trampoline::<F>,
            ctx: (&raw const f) as *const (),
            rows,
            next: AtomicI64::new(0),
            max_help: 0,
            help: 0,
        };
        let l_ptr = &raw mut loop_state;

        {
            let mut st = self.state.lock().unwrap();
            let want = (width - 1).min(self.cap());
            self.start(&mut st, want);
            let max_help = (width - 1).min(st.started);
            // SAFETY: `loop_state` is local to this frame and not yet shared.
            unsafe {
                (*l_ptr).max_help = max_help;
            }
            if max_help > 0 {
                st.q.push_back(l_ptr);
            }
        }

        // SAFETY: `max_help` is read before workers finish `loop_state` or if `max_help == 0`.
        let max_help = unsafe { (*l_ptr).max_help };
        for _ in 0..max_help {
            self.work_cv.notify_one();
        }

        let _cleanup = RunCleanup {
            pool: self,
            l_ptr,
            active: max_help > 0,
        };

        // SAFETY: `l_ptr` is on our stack and valid for the duration of `run`.
        let next_ref = unsafe { &(*l_ptr).next };
        loop {
            let i = next_ref.fetch_add(1, Ordering::Relaxed);
            if i >= rows {
                break;
            }
            f(i);
        }
    }
}

struct HelpGuard<'a> {
    pool: &'a Pool,
    l_ptr: *mut Loop,
    released: bool,
}

impl<'a> HelpGuard<'a> {
    fn finish(mut self) -> MutexGuard<'a, PoolState> {
        self.released = true;
        let guard = self.pool.state.lock().unwrap();
        // SAFETY: `self.pool.state` is locked and `help > 0` kept `l_ptr` alive.
        unsafe {
            let l = &mut *self.l_ptr;
            l.help -= 1;
            if l.help == 0 {
                self.pool.done_cv.notify_all();
            }
        }
        guard
    }
}

impl Drop for HelpGuard<'_> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        let _guard = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `self.pool.state` is locked and `help > 0` kept `l_ptr` alive.
        unsafe {
            let l = &mut *self.l_ptr;
            l.help -= 1;
            if l.help == 0 {
                self.pool.done_cv.notify_all();
            }
        }
    }
}

struct RunCleanup<'a> {
    pool: &'a Pool,
    l_ptr: *mut Loop,
    active: bool,
}

impl Drop for RunCleanup<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = st.q.iter().position(|&p| p == self.l_ptr) {
            st.q.remove(pos);
        }
        // SAFETY: `st` is locked and `l_ptr` remains alive until this wait finishes.
        while unsafe { (*self.l_ptr).help } > 0 {
            st = self.pool.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(Pool::new)
}

/// Runs `f(i)` for every `i` in `0..rows`, spreading across the calling thread and up to
/// `width - 1` persistent pool workers.
pub fn row_pool_run<F: Fn(i64) + Sync>(rows: i64, width: i32, min_rows: i64, f: F) {
    if rows <= 0 {
        return;
    }
    let p = pool();
    if width <= 1 || rows < min_rows.max(2) || p.cap() == 0 {
        for i in 0..rows {
            f(i);
        }
        return;
    }
    let eff_width = (width as i64).min(rows) as i32;
    p.run(rows, eff_width, f);
}

/// Returns the maximum number of worker threads the pool may start (`min(15, hw - 1)`).
pub fn row_pool_workers() -> i32 {
    pool().cap()
}

#[derive(Clone, Copy)]
struct SendCtx(*mut c_void);
// SAFETY: C callers of `rad_rust_row_pool_run` must pass thread-safe `ctx` when `width > 1`.
unsafe impl Send for SendCtx {}
unsafe impl Sync for SendCtx {}

/// C ABI trampoline for [`row_pool_run`].
///
/// # Safety
/// `cb` must be safe to invoke concurrently with `ctx` and each row index in `0..rows`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_row_pool_run(
    rows: i64,
    width: i32,
    min_rows: i64,
    cb: extern "C" fn(*mut c_void, i64),
    ctx: *mut c_void,
) {
    let send_ctx = SendCtx(ctx);
    row_pool_run(rows, width, min_rows, |row| {
        let c = send_ctx;
        cb(c.0, row);
    });
}

/// C ABI entry point returning [`row_pool_workers`].
#[no_mangle]
pub extern "C" fn rad_rust_row_pool_workers() -> i32 {
    row_pool_workers()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    extern "C" fn c_add_row(ctx: *mut c_void, row: i64) {
        // SAFETY: `ctx` points to a slice of `AtomicI64` of length `rows`.
        let slice = unsafe { &*(ctx as *const Vec<AtomicI64>) };
        slice[row as usize].fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn workers_bound() {
        let hw = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let expected = hw.saturating_sub(1).min(15) as i32;
        assert_eq!(rad_rust_row_pool_workers(), expected);
    }

    #[test]
    fn row_pool_run_exact_coverage_and_c_abi() {
        let n = 10_000i64;
        let hits: Vec<AtomicI64> = (0..n).map(|_| AtomicI64::new(0)).collect();
        let ctx_ptr = (&raw const hits) as *mut c_void;

        // SAFETY: `hits` has `n` entries and `c_add_row` increments each index atomically.
        unsafe {
            rad_rust_row_pool_run(n, 8, 2, c_add_row, ctx_ptr);
        }
        for (i, h) in hits.iter().enumerate() {
            assert_eq!(h.load(Ordering::Relaxed), 1, "row {i} count mismatch");
        }

        // Inline path (width <= 1 and rows < min_rows).
        let inline_sum = AtomicUsize::new(0);
        row_pool_run(5, 8, 10, |i| {
            inline_sum.fetch_add(i as usize + 1, Ordering::Relaxed);
        });
        assert_eq!(inline_sum.load(Ordering::Relaxed), 15);
    }

    #[test]
    fn row_pool_concurrent_callers() {
        let callers = 6usize;
        let rows = 2000i64;
        std::thread::scope(|s| {
            for _ in 0..callers {
                s.spawn(|| {
                    let counts: Vec<AtomicI64> = (0..rows).map(|_| AtomicI64::new(0)).collect();
                    row_pool_run(rows, 4, 2, |r| {
                        counts[r as usize].fetch_add(1, Ordering::Relaxed);
                    });
                    for c in &counts {
                        assert_eq!(c.load(Ordering::Relaxed), 1);
                    }
                });
            }
        });
    }
}
