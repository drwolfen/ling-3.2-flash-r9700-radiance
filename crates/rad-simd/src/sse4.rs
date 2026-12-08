//! SSE4.1 + SSE4.2 + POPCNT (level 1, `_s4` / `_sse4`) implementations.

#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;
use core::ptr;

use crate::scalar::{self, STRIPES_BLOCK, STRIPE_KEYS, STRIPE_PRIME};

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn max_i32_sse4(v: *const i32, n: usize) -> i32 {
    let mut a = _mm_set1_epi32(i32::MIN);
    let mut i = 0;
    while i + 4 <= n {
        a = _mm_max_epi32(a, _mm_loadu_si128(v.add(i) as *const __m128i));
        i += 4;
    }
    a = _mm_max_epi32(a, _mm_shuffle_epi32::<0x4e>(a));
    a = _mm_max_epi32(a, _mm_shuffle_epi32::<0xb1>(a));
    let mut m = _mm_cvtsi128_si32(a);
    while i < n {
        let x = *v.add(i);
        if x > m {
            m = x;
        }
        i += 1;
    }
    m
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn count_eq_i32_sse4(v: *const i32, n: usize, x: i32) -> usize {
    let xv = _mm_set1_epi32(x);
    let mut c = 0usize;
    let mut i = 0;
    while i + 4 <= n {
        let eq = _mm_cmpeq_epi32(_mm_loadu_si128(v.add(i) as *const __m128i), xv);
        let mk = _mm_movemask_ps(_mm_castsi128_ps(eq)) as u32;
        c += mk.count_ones() as usize;
        i += 4;
    }
    while i < n {
        c += (*v.add(i) == x) as usize;
        i += 1;
    }
    c
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn find_eq_i64_sse4(v: *const i64, n: usize, x: i64) -> i64 {
    let xv = _mm_set1_epi64x(x);
    let mut i = 0;
    while i + 2 <= n {
        let eq = _mm_cmpeq_epi64(_mm_loadu_si128(v.add(i) as *const __m128i), xv);
        let mk = _mm_movemask_pd(_mm_castsi128_pd(eq)) as u32;
        if mk != 0 {
            return (i + mk.trailing_zeros() as usize) as i64;
        }
        i += 2;
    }
    while i < n {
        if *v.add(i) == x {
            return i as i64;
        }
        i += 1;
    }
    -1
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn first_non_ascii_sse4(p: *const u8, n: usize) -> usize {
    let hi = _mm_set1_epi8(0x80u8 as i8);
    let mut i = 0;
    while i + 16 <= n {
        let v = _mm_loadu_si128(p.add(i) as *const __m128i);
        let mk = _mm_movemask_epi8(_mm_and_si128(v, hi)) as u32;
        if mk != 0 {
            return i + mk.trailing_zeros() as usize;
        }
        i += 16;
    }
    while i < n {
        if *p.add(i) >= 0x80 {
            return i;
        }
        i += 1;
    }
    n
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn first_json_special_sse4(p: *const u8, n: usize) -> usize {
    let sp = _mm_set1_epi8(0x20);
    let qu = _mm_set1_epi8(b'"' as i8);
    let bs = _mm_set1_epi8(b'\\' as i8);
    let mut i = 0;
    while i + 16 <= n {
        let v = _mm_loadu_si128(p.add(i) as *const __m128i);
        let m = _mm_or_si128(
            _mm_cmplt_epi8(v, sp),
            _mm_or_si128(_mm_cmpeq_epi8(v, qu), _mm_cmpeq_epi8(v, bs)),
        );
        let mk = _mm_movemask_epi8(m) as u32;
        if mk != 0 {
            return i + mk.trailing_zeros() as usize;
        }
        i += 16;
    }
    while i < n {
        let c = *p.add(i);
        if c < 0x20 || c == b'"' || c == b'\\' || c >= 0x80 {
            return i;
        }
        i += 1;
    }
    n
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn bitstream_shr_sse4(dst: *mut u32, src: *const u32, n_words: usize, sh: u32) {
    if n_words == 0 {
        return;
    }
    if sh == 0 {
        ptr::copy_nonoverlapping(src, dst, n_words);
        return;
    }
    let lsh = 32 - sh;
    let cs = _mm_set_epi64x(0, sh as i64);
    let cl = _mm_set_epi64x(0, lsh as i64);
    let mut i = 0;
    while i + 5 <= n_words {
        let a = _mm_srl_epi32(_mm_loadu_si128(src.add(i) as *const __m128i), cs);
        let b = _mm_sll_epi32(_mm_loadu_si128(src.add(i + 1) as *const __m128i), cl);
        _mm_storeu_si128(dst.add(i) as *mut __m128i, _mm_or_si128(a, b));
        i += 4;
    }
    while i < n_words {
        let hi = if i + 1 < n_words { *src.add(i + 1) } else { 0 };
        *dst.add(i) = (*src.add(i) >> sh) | (hi << lsh);
        i += 1;
    }
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn bitmap_marks_sse4(
    dst: *mut u8,
    ids: *const i32,
    n: usize,
    bits: *const u32,
    n_words: usize,
) {
    scalar::bitmap_marks(dst, ids, n, bits, n_words);
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn or3_u8_sse4(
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
    while i + 16 <= n {
        let v = _mm_or_si128(
            _mm_or_si128(
                _mm_loadu_si128(a.add(i) as *const __m128i),
                _mm_loadu_si128(b.add(i) as *const __m128i),
            ),
            _mm_loadu_si128(c.add(i) as *const __m128i),
        );
        _mm_storeu_si128(dst.add(i) as *mut __m128i, v);
        i += 16;
    }
    while i < n {
        *dst.add(i) = *a.add(i) | *b.add(i) | *c.add(i);
        i += 1;
    }
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn or_adjacent_u8_sse4(dst: *mut u8, s: *const u8, n: usize) {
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
    while i + 16 <= end {
        let v = _mm_or_si128(
            _mm_or_si128(
                _mm_loadu_si128(s.add(i - 1) as *const __m128i),
                _mm_loadu_si128(s.add(i) as *const __m128i),
            ),
            _mm_loadu_si128(s.add(i + 1) as *const __m128i),
        );
        _mm_storeu_si128(dst.add(i) as *mut __m128i, v);
        i += 16;
    }
    while i < end {
        *dst.add(i) = *s.add(i - 1) | *s.add(i) | *s.add(i + 1);
        i += 1;
    }
    *dst.add(n - 1) = *s.add(n - 2) | *s.add(n - 1);
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn madd_i32_i64_sse4(acc: *mut i64, h: *const i32, c: i32, n: usize) {
    let k = _mm_set1_epi64x(c as i64);
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm_loadu_si128(h.add(i) as *const __m128i);
        let lo = _mm_cvtepi32_epi64(x);
        let hi = _mm_cvtepi32_epi64(_mm_srli_si128::<8>(x));
        _mm_storeu_si128(
            acc.add(i) as *mut __m128i,
            _mm_add_epi64(
                _mm_loadu_si128(acc.add(i) as *const __m128i),
                _mm_mul_epi32(lo, k),
            ),
        );
        _mm_storeu_si128(
            acc.add(i + 2) as *mut __m128i,
            _mm_add_epi64(
                _mm_loadu_si128(acc.add(i + 2) as *const __m128i),
                _mm_mul_epi32(hi, k),
            ),
        );
        i += 4;
    }
    let c64 = c as i64;
    while i < n {
        *acc.add(i) = (*acc.add(i)).wrapping_add((*h.add(i) as i64).wrapping_mul(c64));
        i += 1;
    }
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub(crate) unsafe fn b64_fields_128(in_v: __m128i) -> __m128i {
    let spread = _mm_shuffle_epi8(
        in_v,
        _mm_setr_epi8(1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10),
    );
    let t0 = _mm_and_si128(spread, _mm_set1_epi32(0x0fc0_fc00));
    let t1 = _mm_mulhi_epu16(t0, _mm_set1_epi32(0x0400_0040));
    let t2 = _mm_and_si128(spread, _mm_set1_epi32(0x003f_03f0));
    let t3 = _mm_mullo_epi16(t2, _mm_set1_epi32(0x0100_0010));
    _mm_or_si128(t1, t3)
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub(crate) unsafe fn b64_digits_128(f: __m128i) -> __m128i {
    let mut off = _mm_set1_epi8(65);
    off = _mm_add_epi8(
        off,
        _mm_and_si128(_mm_cmpgt_epi8(f, _mm_set1_epi8(25)), _mm_set1_epi8(6)),
    );
    off = _mm_add_epi8(
        off,
        _mm_and_si128(_mm_cmpgt_epi8(f, _mm_set1_epi8(51)), _mm_set1_epi8(-75)),
    );
    off = _mm_add_epi8(
        off,
        _mm_and_si128(_mm_cmpgt_epi8(f, _mm_set1_epi8(61)), _mm_set1_epi8(-15)),
    );
    off = _mm_add_epi8(
        off,
        _mm_and_si128(_mm_cmpgt_epi8(f, _mm_set1_epi8(62)), _mm_set1_epi8(3)),
    );
    _mm_add_epi8(f, off)
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
unsafe fn in_range_128(c: __m128i, lo: u8, hi: u8) -> __m128i {
    _mm_and_si128(
        _mm_cmpgt_epi8(c, _mm_set1_epi8(lo.wrapping_sub(1) as i8)),
        _mm_cmpgt_epi8(_mm_set1_epi8(hi.wrapping_add(1) as i8), c),
    )
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub(crate) unsafe fn b64_values_128(c: __m128i) -> Option<__m128i> {
    let up = in_range_128(c, b'A', b'Z');
    let lo = in_range_128(c, b'a', b'z');
    let dg = in_range_128(c, b'0', b'9');
    let pl = _mm_cmpeq_epi8(c, _mm_set1_epi8(b'+' as i8));
    let sl = _mm_cmpeq_epi8(c, _mm_set1_epi8(b'/' as i8));
    let ok = _mm_or_si128(_mm_or_si128(_mm_or_si128(up, lo), _mm_or_si128(dg, pl)), sl);
    if _mm_movemask_epi8(ok) != 0xffff {
        return None;
    }
    let mut off = _mm_and_si128(up, _mm_set1_epi8(-65));
    off = _mm_or_si128(off, _mm_and_si128(lo, _mm_set1_epi8(-71)));
    off = _mm_or_si128(off, _mm_and_si128(dg, _mm_set1_epi8(4)));
    off = _mm_or_si128(off, _mm_and_si128(pl, _mm_set1_epi8(19)));
    off = _mm_or_si128(off, _mm_and_si128(sl, _mm_set1_epi8(16)));
    Some(_mm_add_epi8(c, off))
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub(crate) unsafe fn b64_pack_128(v: __m128i) -> __m128i {
    let ab = _mm_maddubs_epi16(v, _mm_set1_epi32(0x0140_0140));
    let abc = _mm_madd_epi16(ab, _mm_set1_epi32(0x0001_1000));
    _mm_shuffle_epi8(
        abc,
        _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1),
    )
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn b64_encode_run_sse4(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    let mut i = 0;
    let mut o = 0;
    while i + 16 <= n {
        let v = _mm_loadu_si128(in_ptr.add(i) as *const __m128i);
        let d = b64_digits_128(b64_fields_128(v));
        _mm_storeu_si128(out_ptr.add(o) as *mut __m128i, d);
        i += 12;
        o += 16;
    }
    i
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn b64_decode_run_sse4(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    #[repr(align(16))]
    struct Tmp([u8; 16]);
    let mut tmp = Tmp([0u8; 16]);
    let mut i = 0;
    let mut o = 0;
    while i + 16 <= n {
        let c = _mm_loadu_si128(in_ptr.add(i) as *const __m128i);
        let Some(v) = b64_values_128(c) else {
            break;
        };
        _mm_store_si128(tmp.0.as_mut_ptr() as *mut __m128i, b64_pack_128(v));
        ptr::copy_nonoverlapping(tmp.0.as_ptr(), out_ptr.add(o), 12);
        i += 16;
        o += 12;
    }
    i
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn stripe_acc_u64x8_sse4(acc: *mut u64, p: *const u8, stripes: usize) {
    let keys = STRIPE_KEYS.0.as_ptr();
    let mut a = [
        _mm_loadu_si128(acc as *const __m128i),
        _mm_loadu_si128(acc.add(2) as *const __m128i),
        _mm_loadu_si128(acc.add(4) as *const __m128i),
        _mm_loadu_si128(acc.add(6) as *const __m128i),
    ];
    let prime = _mm_set1_epi64x(STRIPE_PRIME as i64);
    let mut s = 0;
    while s < stripes {
        let r = s % STRIPES_BLOCK;
        let mut q = 0;
        while q < 4 {
            let d = _mm_loadu_si128(p.add(64 * s + 16 * q) as *const __m128i);
            let k = _mm_xor_si128(d, _mm_loadu_si128(keys.add(r + 2 * q) as *const __m128i));
            a[q] = _mm_add_epi64(a[q], _mm_mul_epu32(k, _mm_srli_epi64::<32>(k)));
            a[q] = _mm_add_epi64(a[q], _mm_shuffle_epi32::<0x4e>(d));
            q += 1;
        }
        if r == STRIPES_BLOCK - 1 {
            let mut q = 0;
            while q < 4 {
                let x = _mm_xor_si128(
                    _mm_xor_si128(a[q], _mm_srli_epi64::<47>(a[q])),
                    _mm_loadu_si128(keys.add(16 + 2 * q) as *const __m128i),
                );
                a[q] = _mm_add_epi64(
                    _mm_mul_epu32(x, prime),
                    _mm_slli_epi64::<32>(_mm_mul_epu32(_mm_srli_epi64::<32>(x), prime)),
                );
                q += 1;
            }
        }
        s += 1;
    }
    _mm_storeu_si128(acc as *mut __m128i, a[0]);
    _mm_storeu_si128(acc.add(2) as *mut __m128i, a[1]);
    _mm_storeu_si128(acc.add(4) as *mut __m128i, a[2]);
    _mm_storeu_si128(acc.add(6) as *mut __m128i, a[3]);
}

#[target_feature(enable = "sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn level_bits_f32_sse4(
    v: *const f32,
    n: usize,
    lv: f32,
    band: f32,
    gt: *mut u64,
    lt: *mut u64,
    nan: *mut u64,
    near: *mut u64,
) {
    let lv_v = _mm_set1_ps(lv);
    let band_v = _mm_set1_ps(band);
    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let mut w = 0;
    while (w + 1) * 64 <= n {
        let mut g = 0u64;
        let mut l = 0u64;
        let mut q = 0u64;
        let mut r = 0u64;
        let mut h = 0;
        while h < 16 {
            let x = _mm_loadu_ps(v.add(w * 64 + h * 4));
            let d = _mm_and_ps(_mm_sub_ps(x, lv_v), abs_mask);
            g |= (_mm_movemask_ps(_mm_cmpgt_ps(x, lv_v)) as u32 as u64) << (4 * h);
            l |= (_mm_movemask_ps(_mm_cmplt_ps(x, lv_v)) as u32 as u64) << (4 * h);
            q |= (_mm_movemask_ps(_mm_cmpunord_ps(x, x)) as u32 as u64) << (4 * h);
            r |= (_mm_movemask_ps(_mm_cmplt_ps(d, band_v)) as u32 as u64) << (4 * h);
            h += 1;
        }
        *gt.add(w) = g;
        *lt.add(w) = l;
        *nan.add(w) = q;
        *near.add(w) = r;
        w += 1;
    }
    if w * 64 < n {
        scalar::level_bits_f32(
            v.add(w * 64),
            n - w * 64,
            lv,
            band,
            gt.add(w),
            lt.add(w),
            nan.add(w),
            near.add(w),
        );
    }
}
