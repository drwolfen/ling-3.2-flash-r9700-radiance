//! AVX (level 2, `_v1` / `_avx1`) implementations.
//!
//! 256-bit float ops (`__m256`) where applicable; 128-bit integer ops (`__m128i`)
//! because AVX1 does not include 256-bit integer operations.

#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;
use core::ptr;

use crate::scalar::{self, STRIPES_BLOCK, STRIPE_KEYS, STRIPE_PRIME};

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn max_i32_avx1(v: *const i32, n: usize) -> i32 {
    let mut a = _mm_set1_epi32(i32::MIN);
    let mut b = _mm_set1_epi32(i32::MIN);
    let mut i = 0;
    while i + 8 <= n {
        a = _mm_max_epi32(a, _mm_loadu_si128(v.add(i) as *const __m128i));
        b = _mm_max_epi32(b, _mm_loadu_si128(v.add(i + 4) as *const __m128i));
        i += 8;
    }
    let mut x = _mm_max_epi32(a, b);
    x = _mm_max_epi32(x, _mm_shuffle_epi32::<0x4e>(x));
    x = _mm_max_epi32(x, _mm_shuffle_epi32::<0xb1>(x));
    let mut m = _mm_cvtsi128_si32(x);
    while i < n {
        let val = *v.add(i);
        if val > m {
            m = val;
        }
        i += 1;
    }
    m
}

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn count_eq_i32_avx1(v: *const i32, n: usize, x: i32) -> usize {
    let xv = _mm_set1_epi32(x);
    let mut c = 0usize;
    let mut i = 0;
    while i + 8 <= n {
        let eq0 = _mm_cmpeq_epi32(_mm_loadu_si128(v.add(i) as *const __m128i), xv);
        let eq1 = _mm_cmpeq_epi32(_mm_loadu_si128(v.add(i + 4) as *const __m128i), xv);
        c += (_mm_movemask_ps(_mm_castsi128_ps(eq0)) as u32).count_ones() as usize;
        c += (_mm_movemask_ps(_mm_castsi128_ps(eq1)) as u32).count_ones() as usize;
        i += 8;
    }
    while i < n {
        c += (*v.add(i) == x) as usize;
        i += 1;
    }
    c
}

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn find_eq_i64_avx1(v: *const i64, n: usize, x: i64) -> i64 {
    let xv = _mm_set1_epi64x(x);
    let mut i = 0;
    while i + 4 <= n {
        let mk0 = _mm_movemask_pd(_mm_castsi128_pd(_mm_cmpeq_epi64(
            _mm_loadu_si128(v.add(i) as *const __m128i),
            xv,
        ))) as u32;
        if mk0 != 0 {
            return (i + mk0.trailing_zeros() as usize) as i64;
        }
        let mk1 = _mm_movemask_pd(_mm_castsi128_pd(_mm_cmpeq_epi64(
            _mm_loadu_si128(v.add(i + 2) as *const __m128i),
            xv,
        ))) as u32;
        if mk1 != 0 {
            return (i + 2 + mk1.trailing_zeros() as usize) as i64;
        }
        i += 4;
    }
    while i < n {
        if *v.add(i) == x {
            return i as i64;
        }
        i += 1;
    }
    -1
}

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn first_non_ascii_avx1(p: *const u8, n: usize) -> usize {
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

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn first_json_special_avx1(p: *const u8, n: usize) -> usize {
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

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn bitstream_shr_avx1(dst: *mut u32, src: *const u32, n_words: usize, sh: u32) {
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

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn bitmap_marks_avx1(
    dst: *mut u8,
    ids: *const i32,
    n: usize,
    bits: *const u32,
    n_words: usize,
) {
    scalar::bitmap_marks(dst, ids, n, bits, n_words);
}

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn or3_u8_avx1(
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
    while i + 32 <= n {
        let v = _mm256_or_ps(
            _mm256_or_ps(
                _mm256_loadu_ps(a.add(i) as *const f32),
                _mm256_loadu_ps(b.add(i) as *const f32),
            ),
            _mm256_loadu_ps(c.add(i) as *const f32),
        );
        _mm256_storeu_ps(dst.add(i) as *mut f32, v);
        i += 32;
    }
    while i < n {
        *dst.add(i) = *a.add(i) | *b.add(i) | *c.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn or_adjacent_u8_avx1(dst: *mut u8, s: *const u8, n: usize) {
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
    while i + 32 <= end {
        let v = _mm256_or_ps(
            _mm256_or_ps(
                _mm256_loadu_ps(s.add(i - 1) as *const f32),
                _mm256_loadu_ps(s.add(i) as *const f32),
            ),
            _mm256_loadu_ps(s.add(i + 1) as *const f32),
        );
        _mm256_storeu_ps(dst.add(i) as *mut f32, v);
        i += 32;
    }
    while i < end {
        *dst.add(i) = *s.add(i - 1) | *s.add(i) | *s.add(i + 1);
        i += 1;
    }
    *dst.add(n - 1) = *s.add(n - 2) | *s.add(n - 1);
}

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn madd_i32_i64_avx1(acc: *mut i64, h: *const i32, c: i32, n: usize) {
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

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn b64_encode_run_avx1(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    let mut i = 0;
    let mut o = 0;
    let shuf = _mm_setr_epi8(1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10);
    while i + 16 <= n {
        let v = _mm_loadu_si128(in_ptr.add(i) as *const __m128i);
        let spread = _mm_shuffle_epi8(v, shuf);
        let t0 = _mm_and_si128(spread, _mm_set1_epi32(0x0fc0_fc00));
        let t1 = _mm_mulhi_epu16(t0, _mm_set1_epi32(0x0400_0040));
        let t2 = _mm_and_si128(spread, _mm_set1_epi32(0x003f_03f0));
        let t3 = _mm_mullo_epi16(t2, _mm_set1_epi32(0x0100_0010));
        let f = _mm_or_si128(t1, t3);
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
        _mm_storeu_si128(out_ptr.add(o) as *mut __m128i, _mm_add_epi8(f, off));
        i += 12;
        o += 16;
    }
    i
}

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
unsafe fn in_range_128_avx1(c: __m128i, lo: u8, hi: u8) -> __m128i {
    _mm_and_si128(
        _mm_cmpgt_epi8(c, _mm_set1_epi8(lo.wrapping_sub(1) as i8)),
        _mm_cmpgt_epi8(_mm_set1_epi8(hi.wrapping_add(1) as i8), c),
    )
}

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn b64_decode_run_avx1(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    #[repr(align(16))]
    struct Tmp([u8; 16]);
    let mut tmp = Tmp([0u8; 16]);
    let mut i = 0;
    let mut o = 0;
    let pack_shuf = _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
    while i + 16 <= n {
        let c = _mm_loadu_si128(in_ptr.add(i) as *const __m128i);
        let up = in_range_128_avx1(c, b'A', b'Z');
        let lo = in_range_128_avx1(c, b'a', b'z');
        let dg = in_range_128_avx1(c, b'0', b'9');
        let pl = _mm_cmpeq_epi8(c, _mm_set1_epi8(b'+' as i8));
        let sl = _mm_cmpeq_epi8(c, _mm_set1_epi8(b'/' as i8));
        let ok = _mm_or_si128(_mm_or_si128(_mm_or_si128(up, lo), _mm_or_si128(dg, pl)), sl);
        if _mm_movemask_epi8(ok) != 0xffff {
            break;
        }
        let mut off = _mm_and_si128(up, _mm_set1_epi8(-65));
        off = _mm_or_si128(off, _mm_and_si128(lo, _mm_set1_epi8(-71)));
        off = _mm_or_si128(off, _mm_and_si128(dg, _mm_set1_epi8(4)));
        off = _mm_or_si128(off, _mm_and_si128(pl, _mm_set1_epi8(19)));
        off = _mm_or_si128(off, _mm_and_si128(sl, _mm_set1_epi8(16)));
        let v = _mm_add_epi8(c, off);
        let ab = _mm_maddubs_epi16(v, _mm_set1_epi32(0x0140_0140));
        let abc = _mm_madd_epi16(ab, _mm_set1_epi32(0x0001_1000));
        let pk = _mm_shuffle_epi8(abc, pack_shuf);
        _mm_store_si128(tmp.0.as_mut_ptr() as *mut __m128i, pk);
        ptr::copy_nonoverlapping(tmp.0.as_ptr(), out_ptr.add(o), 12);
        i += 16;
        o += 12;
    }
    i
}

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn stripe_acc_u64x8_avx1(acc: *mut u64, p: *const u8, stripes: usize) {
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

#[target_feature(enable = "avx,sse4.1,sse4.2,popcnt")]
#[inline]
pub unsafe fn level_bits_f32_avx1(
    v: *const f32,
    n: usize,
    lv: f32,
    band: f32,
    gt: *mut u64,
    lt: *mut u64,
    nan: *mut u64,
    near: *mut u64,
) {
    let lv_v = _mm256_set1_ps(lv);
    let band_v = _mm256_set1_ps(band);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let mut w = 0;
    while (w + 1) * 64 <= n {
        let mut g = 0u64;
        let mut l = 0u64;
        let mut q = 0u64;
        let mut r = 0u64;
        let mut h = 0;
        while h < 8 {
            let x = _mm256_loadu_ps(v.add(w * 64 + h * 8));
            let d = _mm256_and_ps(_mm256_sub_ps(x, lv_v), abs_mask);
            g |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(x, lv_v)) as u32 as u64) << (8 * h);
            l |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(x, lv_v)) as u32 as u64) << (8 * h);
            q |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(x, x)) as u32 as u64) << (8 * h);
            r |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(d, band_v)) as u32 as u64)
                << (8 * h);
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
