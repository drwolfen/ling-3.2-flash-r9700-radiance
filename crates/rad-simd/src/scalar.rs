//! Scalar (level 0, baseline x86-64 SSE2 / portable) implementations of all 14 SIMD primitives.

use core::ptr;

pub(crate) const STRIPE_PRIME: u64 = 0x9E37_79B1;
pub(crate) const STRIPES_BLOCK: usize = 16;

const fn stripe_key_word(i: usize) -> u64 {
    let mut z = 0x5241_4449_4341_4E45u64
        .wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul((i + 1) as u64));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11ebu64);
    z ^ (z >> 31)
}

#[repr(C, align(64))]
pub(crate) struct AlignedStripeKeys(pub [u64; 24]);

pub(crate) static STRIPE_KEYS: AlignedStripeKeys = AlignedStripeKeys([
    stripe_key_word(0),
    stripe_key_word(1),
    stripe_key_word(2),
    stripe_key_word(3),
    stripe_key_word(4),
    stripe_key_word(5),
    stripe_key_word(6),
    stripe_key_word(7),
    stripe_key_word(8),
    stripe_key_word(9),
    stripe_key_word(10),
    stripe_key_word(11),
    stripe_key_word(12),
    stripe_key_word(13),
    stripe_key_word(14),
    stripe_key_word(15),
    stripe_key_word(16),
    stripe_key_word(17),
    stripe_key_word(18),
    stripe_key_word(19),
    stripe_key_word(20),
    stripe_key_word(21),
    stripe_key_word(22),
    stripe_key_word(23),
]);

#[inline]
pub unsafe fn max_i32(v: *const i32, n: usize) -> i32 {
    let mut m = i32::MIN;
    let mut i = 0;
    while i < n {
        let x = *v.add(i);
        if x > m {
            m = x;
        }
        i += 1;
    }
    m
}

#[inline]
pub unsafe fn count_eq_i32(v: *const i32, n: usize, x: i32) -> usize {
    let mut c = 0usize;
    let mut i = 0;
    while i < n {
        c += (*v.add(i) == x) as usize;
        i += 1;
    }
    c
}

#[inline]
pub unsafe fn find_eq_i64(v: *const i64, n: usize, x: i64) -> i64 {
    let mut i = 0;
    while i < n {
        if *v.add(i) == x {
            return i as i64;
        }
        i += 1;
    }
    -1
}

#[inline]
pub unsafe fn first_non_ascii(p: *const u8, n: usize) -> usize {
    let mut i = 0;
    while i + 8 <= n {
        let w = ptr::read_unaligned(p.add(i) as *const u64);
        if (w & 0x8080_8080_8080_8080u64) != 0 {
            break;
        }
        i += 8;
    }
    while i < n {
        if *p.add(i) >= 0x80 {
            return i;
        }
        i += 1;
    }
    n
}

#[inline]
pub unsafe fn first_json_special(p: *const u8, n: usize) -> usize {
    let mut i = 0;
    while i < n {
        let c = *p.add(i);
        if c < 0x20 || c == b'"' || c == b'\\' || c >= 0x80 {
            return i;
        }
        i += 1;
    }
    n
}

#[inline]
pub unsafe fn bitstream_shr(dst: *mut u32, src: *const u32, n_words: usize, sh: u32) {
    if n_words == 0 {
        return;
    }
    if sh == 0 {
        ptr::copy_nonoverlapping(src, dst, n_words);
        return;
    }
    let lsh = 32 - sh;
    let mut i = 0;
    while i < n_words {
        let hi = if i + 1 < n_words { *src.add(i + 1) } else { 0 };
        *dst.add(i) = (*src.add(i) >> sh) | (hi << lsh);
        i += 1;
    }
}

#[inline]
pub unsafe fn bitmap_marks(
    dst: *mut u8,
    ids: *const i32,
    n: usize,
    bits: *const u32,
    n_words: usize,
) {
    if n_words == 0 {
        ptr::write_bytes(dst, 0, n);
        return;
    }
    let mut i = 0;
    while i < n {
        let id = *ids.add(i);
        *dst.add(i) = if id >= 0 && ((id >> 5) as usize) < n_words {
            ((*bits.add((id >> 5) as usize) >> ((id & 31) as u32)) & 1) as u8
        } else {
            0
        };
        i += 1;
    }
}

#[inline]
pub unsafe fn or3_u8(
    dst: *mut u8,
    a: *const u8,
    b: *const u8,
    c: *const u8,
    n: usize,
) {
    if n == 0 {
        return;
    }
    let b = if b.is_null() { a } else { b };
    let c = if c.is_null() { a } else { c };
    let mut i = 0;
    while i < n {
        *dst.add(i) = *a.add(i) | *b.add(i) | *c.add(i);
        i += 1;
    }
}

#[inline]
pub unsafe fn or_adjacent_u8(dst: *mut u8, s: *const u8, n: usize) {
    if n == 0 {
        return;
    }
    if n == 1 {
        *dst = *s;
        return;
    }
    *dst = *s | *s.add(1);
    let end = n - 1;
    let mut i = 1;
    while i < end {
        *dst.add(i) = *s.add(i - 1) | *s.add(i) | *s.add(i + 1);
        i += 1;
    }
    *dst.add(n - 1) = *s.add(n - 2) | *s.add(n - 1);
}

#[inline]
pub unsafe fn madd_i32_i64(acc: *mut i64, h: *const i32, c: i32, n: usize) {
    let c64 = c as i64;
    let mut i = 0;
    while i < n {
        *acc.add(i) = (*acc.add(i)).wrapping_add((*h.add(i) as i64).wrapping_mul(c64));
        i += 1;
    }
}

#[inline]
pub unsafe fn b64_encode_run(_in_ptr: *const u8, _n: usize, _out_ptr: *mut u8) -> usize {
    0
}

#[inline]
pub unsafe fn b64_decode_run(_in_ptr: *const u8, _n: usize, _out_ptr: *mut u8) -> usize {
    0
}

#[inline]
pub unsafe fn stripe_acc_u64x8(acc: *mut u64, p: *const u8, stripes: usize) {
    let keys = &STRIPE_KEYS.0;
    let mut s = 0;
    while s < stripes {
        let r = s % STRIPES_BLOCK;
        let mut d = [0u64; 8];
        ptr::copy_nonoverlapping(p.add(64 * s), d.as_mut_ptr() as *mut u8, 64);
        let mut j = 0;
        while j < 8 {
            let k = d[j] ^ keys[r + j];
            *acc.add(j) = (*acc.add(j)).wrapping_add((k & 0xffff_ffff).wrapping_mul(k >> 32));
            *acc.add(j ^ 1) = (*acc.add(j ^ 1)).wrapping_add(d[j]);
            j += 1;
        }
        if r == STRIPES_BLOCK - 1 {
            let mut j = 0;
            while j < 8 {
                let a = *acc.add(j);
                let x = a ^ (a >> 47) ^ keys[16 + j];
                *acc.add(j) = (x & 0xffff_ffff)
                    .wrapping_mul(STRIPE_PRIME)
                    .wrapping_add(((x >> 32).wrapping_mul(STRIPE_PRIME)) << 32);
                j += 1;
            }
        }
        s += 1;
    }
}

#[inline]
pub unsafe fn level_bits_f32(
    v: *const f32,
    n: usize,
    lv: f32,
    band: f32,
    gt: *mut u64,
    lt: *mut u64,
    nan: *mut u64,
    near: *mut u64,
) {
    let mut w = 0;
    while w * 64 < n {
        let mut g = 0u64;
        let mut l = 0u64;
        let mut q = 0u64;
        let mut r = 0u64;
        let end = n.min((w + 1) * 64);
        let mut i = w * 64;
        while i < end {
            let x = *v.add(i);
            let b = 1u64 << (i - w * 64);
            if x > lv {
                g |= b;
            }
            if x < lv {
                l |= b;
            }
            if x != x {
                q |= b;
            }
            let mut d = x - lv;
            if d < 0.0f32 {
                d = -d;
            }
            if d < band {
                r |= b;
            }
            i += 1;
        }
        *gt.add(w) = g;
        *lt.add(w) = l;
        *nan.add(w) = q;
        *near.add(w) = r;
        w += 1;
    }
}
