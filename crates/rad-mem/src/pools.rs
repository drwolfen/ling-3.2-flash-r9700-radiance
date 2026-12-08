//! Explicit pool budget reservation tracker matching `core/mem/pools.h` and `pools.cpp`.

use std::ffi::{c_char, CStr};

use rad_core::{humanb, RAD_E_INVAL, RAD_E_NOMEM, RAD_OK};

/// Aligns `v` up to a multiple of `a` (`align_up` in `core/rad_internal.h`).
#[inline]
pub fn align_up(v: i64, a: i64) -> Option<i64> {
    if a <= 0 {
        return None;
    }
    v.checked_add(a - 1).map(|x| x / a * a)
}

/// One successful carve inside a pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reservation {
    pub what: String,
    pub off: i64,
    pub bytes: i64,
}

/// A named reservation or allocation refusal (`rad::Shortfall` in `pools.h`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Shortfall {
    pub pool: String,
    pub what: String,
    pub wanted: i64,
    pub available: i64,
    pub refused: String,
}

impl Shortfall {
    #[inline]
    pub fn missing(&self) -> i64 {
        self.wanted - self.available
    }

    pub fn format_desc(&self) -> String {
        if !self.refused.is_empty() {
            format!(
                "{}: {} of {} refused: {}",
                self.pool,
                self.what,
                humanb(self.wanted),
                self.refused
            )
        } else {
            format!(
                "{}: {} wanted {}, {} available, short by {}",
                self.pool,
                self.what,
                humanb(self.wanted),
                humanb(self.available),
                humanb(self.missing())
            )
        }
    }
}

/// Tracks reservations, alignment, offsets, and shortfalls for a fixed-budget pool.
#[derive(Debug, Clone)]
pub struct PoolAllocatorTracker {
    name: String,
    bytes: i64,
    used: i64,
    shortfalls: Vec<Shortfall>,
    reservations: Vec<Reservation>,
}

impl PoolAllocatorTracker {
    pub fn new(name: impl Into<String>, bytes: i64) -> Self {
        Self {
            name: name.into(),
            bytes: bytes.max(0),
            used: 0,
            shortfalls: Vec::new(),
            reservations: Vec::new(),
        }
    }

    pub fn reset(&mut self, name: impl Into<String>, bytes: i64) {
        self.name = name.into();
        self.bytes = bytes.max(0);
        self.used = 0;
        self.shortfalls.clear();
        self.reservations.clear();
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn bytes(&self) -> i64 {
        self.bytes
    }

    #[inline]
    pub fn used(&self) -> i64 {
        self.used
    }

    #[inline]
    pub fn avail(&self) -> i64 {
        self.bytes - self.used
    }

    #[inline]
    pub fn ok(&self) -> bool {
        self.shortfalls.is_empty()
    }

    #[inline]
    pub fn shortfalls(&self) -> &[Shortfall] {
        &self.shortfalls
    }

    #[inline]
    pub fn reservations(&self) -> &[Reservation] {
        &self.reservations
    }

    pub fn record_refusal(
        &mut self,
        what: impl Into<String>,
        wanted: i64,
        refused: impl Into<String>,
    ) {
        self.shortfalls.push(Shortfall {
            pool: self.name.clone(),
            what: what.into(),
            wanted,
            available: 0,
            refused: refused.into(),
        });
    }

    /// Carves `bytes` aligned to `align`. Returns the byte offset on success, or `None` and records
    /// a `Shortfall` if it does not fit. Invalid arguments (`bytes < 0 || align <= 0`) return `None`.
    pub fn reserve(&mut self, what: &str, bytes: i64, align: i64) -> Option<i64> {
        if bytes < 0 || align <= 0 {
            return None;
        }
        let off = match align_up(self.used, align) {
            Some(o) => o,
            None => {
                self.shortfalls.push(Shortfall {
                    pool: self.name.clone(),
                    what: what.to_string(),
                    wanted: bytes,
                    available: 0,
                    refused: String::new(),
                });
                return None;
            }
        };
        let end = off.checked_add(bytes);
        if end.is_none() || end.unwrap() > self.bytes {
            self.shortfalls.push(Shortfall {
                pool: self.name.clone(),
                what: what.to_string(),
                wanted: bytes,
                available: self.bytes - off,
                refused: String::new(),
            });
            return None;
        }
        self.used = off + bytes;
        self.reservations.push(Reservation {
            what: what.to_string(),
            off,
            bytes,
        });
        Some(off)
    }

    pub fn report(&self) -> String {
        let mut s = format!(
            "{:<14} {:>10} budget, {:>10} used, {:>10} free\n",
            self.name,
            humanb(self.bytes),
            humanb(self.used),
            humanb(self.avail())
        );
        for r in &self.reservations {
            s.push_str(&format!(
                "    {:<24} {:>10} @ +{}\n",
                r.what,
                humanb(r.bytes),
                r.off
            ));
        }
        for f in &self.shortfalls {
            s.push_str(&format!("    {}\n", f.format_desc()));
        }
        s
    }
}

// ------------------------------------------------------------------ C ABI

/// # Safety
/// `name` must be null or a valid NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_new(
    name: *const c_char,
    bytes: i64,
) -> *mut PoolAllocatorTracker {
    let nm = if name.is_null() {
        ""
    } else {
        CStr::from_ptr(name).to_str().unwrap_or("")
    };
    Box::into_raw(Box::new(PoolAllocatorTracker::new(nm, bytes)))
}

/// # Safety
/// `t` must be null or a pointer returned by `rad_rust_pool_tracker_new` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_free(t: *mut PoolAllocatorTracker) {
    if !t.is_null() {
        drop(Box::from_raw(t));
    }
}

/// # Safety
/// `t` must be a valid `PoolAllocatorTracker` pointer (or null). `what` must be null or a valid
/// NUL-terminated C string. `off_out` may be null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_reserve(
    t: *mut PoolAllocatorTracker,
    what: *const c_char,
    bytes: i64,
    align: i64,
    off_out: *mut i64,
) -> i32 {
    if t.is_null() || bytes < 0 || align <= 0 {
        return RAD_E_INVAL;
    }
    let w = if what.is_null() {
        ""
    } else {
        CStr::from_ptr(what).to_str().unwrap_or("")
    };
    match (*t).reserve(w, bytes, align) {
        Some(off) => {
            if !off_out.is_null() {
                *off_out = off;
            }
            RAD_OK
        }
        None => RAD_E_NOMEM,
    }
}

/// # Safety
/// `t` must be a valid `PoolAllocatorTracker` pointer (or null).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_used(t: *const PoolAllocatorTracker) -> i64 {
    if t.is_null() {
        0
    } else {
        (*t).used()
    }
}

/// # Safety
/// `t` must be a valid `PoolAllocatorTracker` pointer (or null).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_avail(t: *const PoolAllocatorTracker) -> i64 {
    if t.is_null() {
        0
    } else {
        (*t).avail()
    }
}

/// # Safety
/// `t` must be a valid `PoolAllocatorTracker` pointer (or null).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_bytes(t: *const PoolAllocatorTracker) -> i64 {
    if t.is_null() {
        0
    } else {
        (*t).bytes()
    }
}

/// # Safety
/// `t` must be a valid `PoolAllocatorTracker` pointer (or null).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_ok(t: *const PoolAllocatorTracker) -> bool {
    !t.is_null() && (*t).ok()
}

/// Resets an existing `PoolAllocatorTracker` in place.
///
/// # Safety
/// `t` must be null or a valid `PoolAllocatorTracker` pointer; `name` must be null or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_reset(
    t: *mut PoolAllocatorTracker,
    name: *const c_char,
    bytes: i64,
) {
    if t.is_null() {
        return;
    }
    let nm = if name.is_null() {
        ""
    } else {
        CStr::from_ptr(name).to_str().unwrap_or("")
    };
    (*t).reset(nm, bytes);
}

/// Records a backing allocation refusal on `t`.
///
/// # Safety
/// `t` must be null or a valid `PoolAllocatorTracker` pointer; C strings must be null or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_record_refusal(
    t: *mut PoolAllocatorTracker,
    what: *const c_char,
    wanted: i64,
    refused: *const c_char,
) {
    if t.is_null() {
        return;
    }
    let w = if what.is_null() {
        ""
    } else {
        CStr::from_ptr(what).to_str().unwrap_or("")
    };
    let r = if refused.is_null() {
        ""
    } else {
        CStr::from_ptr(refused).to_str().unwrap_or("")
    };
    (*t).record_refusal(w, wanted, r);
}

/// Reads the most recent shortfall's `(wanted, available)` from `t`.
///
/// # Safety
/// `t` must be a valid `PoolAllocatorTracker` pointer; `out_wanted` and `out_avail` may be null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_last_shortfall(
    t: *const PoolAllocatorTracker,
    out_wanted: *mut i64,
    out_avail: *mut i64,
) -> bool {
    if t.is_null() {
        return false;
    }
    if let Some(sf) = (*t).shortfalls().last() {
        if !out_wanted.is_null() {
            *out_wanted = sf.wanted;
        }
        if !out_avail.is_null() {
            *out_avail = sf.available;
        }
        true
    } else {
        false
    }
}

/// Formats `t.report()` and delivers bytes via `cb(ctx, ptr, len)`.
///
/// # Safety
/// `t` must be null or a valid `PoolAllocatorTracker` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pool_tracker_report(
    t: *const PoolAllocatorTracker,
    cb: extern "C" fn(*mut std::ffi::c_void, *const u8, usize),
    ctx: *mut std::ffi::c_void,
) {
    if t.is_null() {
        return;
    }
    let s = (*t).report();
    cb(ctx, s.as_ptr(), s.len());
}

/// Formats a `Shortfall::str()` description and delivers bytes via `cb(ctx, ptr, len)`.
///
/// # Safety
/// `pool`, `what`, and `refused` must be null or valid NUL-terminated C strings.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_shortfall_str(
    pool: *const c_char,
    what: *const c_char,
    wanted: i64,
    available: i64,
    refused: *const c_char,
    cb: extern "C" fn(*mut std::ffi::c_void, *const u8, usize),
    ctx: *mut std::ffi::c_void,
) {
    let p = if pool.is_null() {
        ""
    } else {
        CStr::from_ptr(pool).to_str().unwrap_or("")
    };
    let w = if what.is_null() {
        ""
    } else {
        CStr::from_ptr(what).to_str().unwrap_or("")
    };
    let r = if refused.is_null() {
        ""
    } else {
        CStr::from_ptr(refused).to_str().unwrap_or("")
    };
    let sf = Shortfall {
        pool: p.to_string(),
        what: w.to_string(),
        wanted,
        available,
        refused: r.to_string(),
    };
    let s = sf.format_desc();
    cb(ctx, s.as_ptr(), s.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn reserve_with_alignment_and_shortfall() {
        let mut p = PoolAllocatorTracker::new("vram_weights", 4096);
        assert_eq!(p.reserve("hdr", 100, 16), Some(0));
        assert_eq!(p.used(), 100);
        assert_eq!(p.reserve("blk", 512, 256), Some(256));
        assert_eq!(p.used(), 768);
        assert!(p.ok());

        // Over-budget reservation records shortfall without mutating `used`.
        assert_eq!(p.reserve("big", 4096, 512), None);
        assert_eq!(p.used(), 768);
        assert!(!p.ok());
        assert_eq!(p.shortfalls().len(), 1);
        let sf = &p.shortfalls()[0];
        assert_eq!(sf.pool, "vram_weights");
        assert_eq!(sf.what, "big");
        assert_eq!(sf.wanted, 4096);
        assert_eq!(sf.available, 4096 - 1024);
        assert_eq!(sf.missing(), 1024);

        // C ABI round-trip.
        unsafe {
            let nm = CString::new("vram_kv").unwrap();
            let what = CString::new("slab").unwrap();
            let ptr = rad_rust_pool_tracker_new(nm.as_ptr(), 1024);
            let mut off = -1i64;
            assert_eq!(
                rad_rust_pool_tracker_reserve(ptr, what.as_ptr(), 300, 64, &mut off),
                RAD_OK
            );
            assert_eq!(off, 0);
            assert_eq!(rad_rust_pool_tracker_used(ptr), 300);
            assert_eq!(rad_rust_pool_tracker_avail(ptr), 724);
            assert!(rad_rust_pool_tracker_ok(ptr));
            assert_eq!(
                rad_rust_pool_tracker_reserve(ptr, what.as_ptr(), 800, 64, &mut off),
                RAD_E_NOMEM
            );
            assert!(!rad_rust_pool_tracker_ok(ptr));
            rad_rust_pool_tracker_free(ptr);
        }
    }
}
