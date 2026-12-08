//! Bitmap slot allocator matching `core/mem/hostarena.h` and `hostarena.cpp`.

/// Fixed-capacity bitmap allocator for contiguous slot runs (`HostArena` in `hostarena.cpp`).
#[derive(Debug, Clone)]
pub struct HostArenaBitmap {
    used: i64,
    cap_slots: i64,
    cursor: i64,
    bits: Vec<u64>,
}

impl HostArenaBitmap {
    /// Creates a new bitmap tracking `cap_slots` free slots (0 if `cap_slots <= 0`).
    pub fn new(cap_slots: i64) -> Self {
        let cap = cap_slots.max(0);
        let words = ((cap + 63) / 64) as usize;
        Self {
            used: 0,
            cap_slots: cap,
            cursor: 0,
            bits: vec![0u64; words],
        }
    }

    /// Resets the bitmap to `cap_slots` all-free slots.
    pub fn reset(&mut self, cap_slots: i64) {
        let cap = cap_slots.max(0);
        let words = ((cap + 63) / 64) as usize;
        self.used = 0;
        self.cap_slots = cap;
        self.cursor = 0;
        self.bits.clear();
        self.bits.resize(words, 0u64);
    }

    #[inline]
    pub fn cap_slots(&self) -> i64 {
        self.cap_slots
    }

    #[inline]
    pub fn used(&self) -> i64 {
        self.used
    }

    #[inline]
    pub fn free_slots(&self) -> i64 {
        self.cap_slots - self.used
    }

    #[inline]
    pub fn full(&self) -> bool {
        self.used >= self.cap_slots
    }

    #[inline]
    pub fn cursor(&self) -> i64 {
        self.cursor
    }

    #[inline]
    fn is_used_unchecked(&self, s: i64) -> bool {
        ((self.bits[(s >> 6) as usize] >> (s & 63)) & 1u64) != 0
    }

    /// Returns whether slot `s` is currently allocated (false if out of range).
    #[inline]
    pub fn is_used(&self, s: i64) -> bool {
        s >= 0 && s < self.cap_slots && self.is_used_unchecked(s)
    }

    /// Allocates a single slot, or returns `-1` when full.
    pub fn alloc(&mut self) -> i32 {
        let mut got = 0i32;
        self.alloc_run(1, &mut got)
    }

    /// Allocates up to `want` consecutive free slots starting at or after the cursor (wrapping once).
    /// Sets `*got` to the allocated count and returns the starting slot, or `-1` when full.
    pub fn alloc_run(&mut self, want: i32, got: &mut i32) -> i32 {
        *got = 0;
        if want <= 0 || self.cap_slots <= 0 || self.full() {
            return -1;
        }
        let mut s: i64 = -1;
        for pass in 0..2 {
            if s >= 0 {
                break;
            }
            let (lo, hi) = if pass == 0 {
                (self.cursor, self.cap_slots)
            } else {
                (0, self.cursor)
            };
            let mut i = lo;
            while i < hi {
                let w = self.bits[(i >> 6) as usize];
                if (i & 63) == 0 && w == !0u64 {
                    i += 64;
                    continue;
                }
                if !self.is_used_unchecked(i) {
                    s = i;
                    break;
                }
                i += 1;
            }
        }
        if s < 0 {
            return -1;
        }
        let mut n: i64 = 0;
        let want64 = want as i64;
        while n < want64 && s + n < self.cap_slots && !self.is_used_unchecked(s + n) {
            self.bits[((s + n) >> 6) as usize] |= 1u64 << ((s + n) & 63);
            n += 1;
        }
        self.used += n;
        self.cursor = if s + n >= self.cap_slots { 0 } else { s + n };
        *got = n as i32;
        s as i32
    }

    /// Frees `slot`. Out-of-range slots and double frees are ignored so `used` stays exact.
    pub fn free(&mut self, slot: i32) {
        let s = slot as i64;
        if s < 0 || s >= self.cap_slots {
            return;
        }
        if !self.is_used_unchecked(s) {
            return;
        }
        self.bits[(s >> 6) as usize] &= !(1u64 << (s & 63));
        self.used -= 1;
    }
}

// ------------------------------------------------------------------ C ABI

#[no_mangle]
pub extern "C" fn rad_rust_host_arena_bitmap_new(cap_slots: i64) -> *mut HostArenaBitmap {
    Box::into_raw(Box::new(HostArenaBitmap::new(cap_slots)))
}

/// # Safety
/// `bm` must be null or a pointer returned by `rad_rust_host_arena_bitmap_new` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_host_arena_bitmap_free(bm: *mut HostArenaBitmap) {
    if !bm.is_null() {
        drop(Box::from_raw(bm));
    }
}

/// # Safety
/// `bm` must be a valid pointer to a `HostArenaBitmap` (or null). `got_out` may be null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_host_arena_bitmap_alloc_run(
    bm: *mut HostArenaBitmap,
    want: i32,
    got_out: *mut i32,
) -> i32 {
    if bm.is_null() {
        if !got_out.is_null() {
            *got_out = 0;
        }
        return -1;
    }
    let mut got = 0i32;
    let slot = (*bm).alloc_run(want, &mut got);
    if !got_out.is_null() {
        *got_out = got;
    }
    slot
}

/// # Safety
/// `bm` must be a valid pointer to a `HostArenaBitmap` (or null).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_host_arena_bitmap_free_slot(
    bm: *mut HostArenaBitmap,
    slot: i32,
) {
    if !bm.is_null() {
        (*bm).free(slot);
    }
}

/// Returns `1` if `slot` is allocated, `0` otherwise.
///
/// # Safety
/// `bm` must be a valid pointer to a `HostArenaBitmap` (or null).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_host_arena_bitmap_is_used(
    bm: *const HostArenaBitmap,
    slot: i64,
) -> i32 {
    if !bm.is_null() && (*bm).is_used(slot) {
        1
    } else {
        0
    }
}

/// # Safety
/// `bm` must be a valid pointer to a `HostArenaBitmap` (or null).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_host_arena_bitmap_used(bm: *const HostArenaBitmap) -> i64 {
    if bm.is_null() {
        0
    } else {
        (*bm).used()
    }
}

/// # Safety
/// `bm` must be a valid pointer to a `HostArenaBitmap` (or null).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_host_arena_bitmap_cap_slots(bm: *const HostArenaBitmap) -> i64 {
    if bm.is_null() {
        0
    } else {
        (*bm).cap_slots()
    }
}

/// # Safety
/// `bm` must be a valid pointer to a `HostArenaBitmap` (or null).
#[no_mangle]
pub unsafe extern "C" fn rad_rust_host_arena_bitmap_full(bm: *const HostArenaBitmap) -> bool {
    bm.is_null() || (*bm).full()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_allocation_wrapping_and_double_free_ignore() {
        let mut bm = HostArenaBitmap::new(130);
        assert_eq!(bm.cap_slots(), 130);
        assert_eq!(bm.used(), 0);
        assert!(!bm.full());

        // Allocate first run across word boundary (60 + 10 = 70).
        let mut got = 0;
        let s0 = bm.alloc_run(70, &mut got);
        assert_eq!(s0, 0);
        assert_eq!(got, 70);
        assert_eq!(bm.used(), 70);
        assert!(bm.is_used(0));
        assert!(bm.is_used(69));
        assert!(!bm.is_used(70));

        // Allocate remaining 60 slots -> cursor wraps to 0.
        let s1 = bm.alloc_run(80, &mut got);
        assert_eq!(s1, 70);
        assert_eq!(got, 60);
        assert_eq!(bm.used(), 130);
        assert!(bm.full());

        // Full arena returns -1.
        assert_eq!(bm.alloc_run(1, &mut got), -1);
        assert_eq!(got, 0);

        // Free a hole at [5..8) and [64..66), double-free slot 6 cleanly ignored.
        bm.free(5);
        bm.free(6);
        bm.free(7);
        bm.free(6); // double free
        bm.free(-1);
        bm.free(130);
        assert_eq!(bm.used(), 127);
        assert!(!bm.full());
        assert!(!bm.is_used(6));
        assert!(bm.is_used(4));
        assert!(bm.is_used(8));

        // Next alloc_run picks up [5..8) (only 3 contiguous).
        let s2 = bm.alloc_run(10, &mut got);
        assert_eq!(s2, 5);
        assert_eq!(got, 3);
        assert!(bm.full());

        // C ABI round-trip.
        unsafe {
            let ptr = rad_rust_host_arena_bitmap_new(65);
            assert_eq!(rad_rust_host_arena_bitmap_cap_slots(ptr), 65);
            let mut cgot = 0;
            assert_eq!(rad_rust_host_arena_bitmap_alloc_run(ptr, 64, &mut cgot), 0);
            assert_eq!(cgot, 64);
            assert!(!rad_rust_host_arena_bitmap_full(ptr));
            assert_eq!(rad_rust_host_arena_bitmap_alloc_run(ptr, 4, &mut cgot), 64);
            assert_eq!(cgot, 1);
            assert!(rad_rust_host_arena_bitmap_full(ptr));
            rad_rust_host_arena_bitmap_free_slot(ptr, 0);
            rad_rust_host_arena_bitmap_free_slot(ptr, 0);
            assert_eq!(rad_rust_host_arena_bitmap_used(ptr), 64);
            assert_eq!(rad_rust_host_arena_bitmap_is_used(ptr, 0), 0);
            rad_rust_host_arena_bitmap_free(ptr);
        }
    }

    #[test]
    fn wrap_around_cursor_finds_earlier_free_word() {
        let mut bm = HostArenaBitmap::new(128);
        let mut got = 0;
        assert_eq!(bm.alloc_run(64, &mut got), 0);
        assert_eq!(bm.alloc_run(64, &mut got), 64);
        assert!(bm.full());
        // Free slot 63 (end of word 0) and slot 100 (word 1).
        bm.free(63);
        // Cursor is 0; pass 0 skips word 0? No, word 0 is not ~0u64 because bit 63 is 0.
        assert_eq!(bm.alloc_run(1, &mut got), 63);
        assert_eq!(bm.alloc_run(1, &mut got), -1);

        // Now free bit 5 while cursor is at 64 -> pass 0 scans [64..128) (all ~0u64, skipped in 1 compare),
        // pass 1 wraps to [0..64) and finds 5!
        bm.free(5);
        assert_eq!(bm.alloc_run(2, &mut got), 5);
        assert_eq!(got, 1);
    }
}
