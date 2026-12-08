//! AVX2 + FMA + F16C + POPCNT (level 3, `_v2` / `_avx2`) implementations.

#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;
use core::ptr;

use crate::scalar::{self, STRIPES_BLOCK, STRIPE_KEYS, STRIPE_PRIME};

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn max_i32_avx2(v: *const i32, n: usize) -> i32 {
    let mut a = _mm256_set1_epi32(i32::MIN);
    let mut i = 0;
    while i + 8 <= n {
        a = _mm256_max_epi32(a, _mm256_loadu_si256(v.add(i) as *const __m256i));
        i += 8;
    }
    let mut x = _mm_max_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a));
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

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn count_eq_i32_avx2(v: *const i32, n: usize, x: i32) -> usize {
    let xv = _mm256_set1_epi32(x);
    let mut c = 0usize;
    let mut i = 0;
    while i + 8 <= n {
        let eq = _mm256_cmpeq_epi32(_mm256_loadu_si256(v.add(i) as *const __m256i), xv);
        let mk = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
        c += mk.count_ones() as usize;
        i += 8;
    }
    while i < n {
        c += (*v.add(i) == x) as usize;
        i += 1;
    }
    c
}

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn find_eq_i64_avx2(v: *const i64, n: usize, x: i64) -> i64 {
    let xv = _mm256_set1_epi64x(x);
    let mut i = 0;
    while i + 4 <= n {
        let eq = _mm256_cmpeq_epi64(_mm256_loadu_si256(v.add(i) as *const __m256i), xv);
        let mk = _mm256_movemask_pd(_mm256_castsi256_pd(eq)) as u32;
        if mk != 0 {
            return (i + mk.trailing_zeros() as usize) as i64;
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

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn first_non_ascii_avx2(p: *const u8, n: usize) -> usize {
    let hi = _mm256_set1_epi8(0x80u8 as i8);
    let mut i = 0;
    while i + 32 <= n {
        let v = _mm256_loadu_si256(p.add(i) as *const __m256i);
        let mk = _mm256_movemask_epi8(_mm256_and_si256(v, hi)) as u32;
        if mk != 0 {
            return i + mk.trailing_zeros() as usize;
        }
        i += 32;
    }
    while i < n {
        if *p.add(i) >= 0x80 {
            return i;
        }
        i += 1;
    }
    n
}

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn first_json_special_avx2(p: *const u8, n: usize) -> usize {
    let sp = _mm256_set1_epi8(0x20);
    let qu = _mm256_set1_epi8(b'"' as i8);
    let bs = _mm256_set1_epi8(b'\\' as i8);
    let mut i = 0;
    while i + 32 <= n {
        let v = _mm256_loadu_si256(p.add(i) as *const __m256i);
        let m = _mm256_or_si256(
            _mm256_cmpgt_epi8(sp, v),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, qu), _mm256_cmpeq_epi8(v, bs)),
        );
        let mk = _mm256_movemask_epi8(m) as u32;
        if mk != 0 {
            return i + mk.trailing_zeros() as usize;
        }
        i += 32;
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

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn bitstream_shr_avx2(dst: *mut u32, src: *const u32, n_words: usize, sh: u32) {
    if n_words == 0 {
        return;
    }
    if sh == 0 {
        ptr::copy_nonoverlapping(src, dst, n_words);
        return;
    }
    let lsh = 32 - sh;
    let cs = _mm256_set1_epi32(sh as i32);
    let cl = _mm256_set1_epi32(lsh as i32);
    let mut i = 0;
    while i + 9 <= n_words {
        let a = _mm256_srlv_epi32(_mm256_loadu_si256(src.add(i) as *const __m256i), cs);
        let b = _mm256_sllv_epi32(_mm256_loadu_si256(src.add(i + 1) as *const __m256i), cl);
        _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_or_si256(a, b));
        i += 8;
    }
    while i < n_words {
        let hi = if i + 1 < n_words { *src.add(i + 1) } else { 0 };
        *dst.add(i) = (*src.add(i) >> sh) | (hi << lsh);
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn bitmap_marks_avx2(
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
    let huge = n_words > (i32::MAX as usize) / 32;
    let mut i = 0;
    if !huge {
        let lim = n_words as i32;
        let top = _mm256_set1_epi32(lim - 1);
        let nbits = _mm256_set1_epi32(lim * 32);
        let zero = _mm256_setzero_si256();
        let mask31 = _mm256_set1_epi32(31);
        let one = _mm256_set1_epi32(1);
        let neg_one = _mm256_set1_epi32(-1);
        while i + 8 <= n {
            let id = _mm256_loadu_si256(ids.add(i) as *const __m256i);
            let w = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<5>(id), zero), top);
            let g = _mm256_i32gather_epi32::<4>(bits as *const i32, w);
            let s = _mm256_and_si256(_mm256_srlv_epi32(g, _mm256_and_si256(id, mask31)), one);
            let in_range =
                _mm256_and_si256(_mm256_cmpgt_epi32(id, neg_one), _mm256_cmpgt_epi32(nbits, id));
            let s = _mm256_and_si256(s, in_range);
            let mut pk =
                _mm_packus_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
            pk = _mm_packus_epi16(pk, pk);
            _mm_storel_epi64(dst.add(i) as *mut __m128i, pk);
            i += 8;
        }
    }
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

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn or3_u8_avx2(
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
        let v = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_loadu_si256(a.add(i) as *const __m256i),
                _mm256_loadu_si256(b.add(i) as *const __m256i),
            ),
            _mm256_loadu_si256(c.add(i) as *const __m256i),
        );
        _mm256_storeu_si256(dst.add(i) as *mut __m256i, v);
        i += 32;
    }
    while i < n {
        *dst.add(i) = *a.add(i) | *b.add(i) | *c.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn or_adjacent_u8_avx2(dst: *mut u8, s: *const u8, n: usize) {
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
        let v = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_loadu_si256(s.add(i - 1) as *const __m256i),
                _mm256_loadu_si256(s.add(i) as *const __m256i),
            ),
            _mm256_loadu_si256(s.add(i + 1) as *const __m256i),
        );
        _mm256_storeu_si256(dst.add(i) as *mut __m256i, v);
        i += 32;
    }
    while i < end {
        *dst.add(i) = *s.add(i - 1) | *s.add(i) | *s.add(i + 1);
        i += 1;
    }
    *dst.add(n - 1) = *s.add(n - 2) | *s.add(n - 1);
}

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn madd_i32_i64_avx2(acc: *mut i64, h: *const i32, c: i32, n: usize) {
    let k = _mm256_set1_epi64x(c as i64);
    let mut i = 0;
    while i + 4 <= n {
        let x = _mm256_cvtepi32_epi64(_mm_loadu_si128(h.add(i) as *const __m128i));
        _mm256_storeu_si256(
            acc.add(i) as *mut __m256i,
            _mm256_add_epi64(
                _mm256_loadu_si256(acc.add(i) as *const __m256i),
                _mm256_mul_epi32(x, k),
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

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn b64_encode_run_avx2(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    let mut i = 0;
    let mut o = 0;
    let shuf = _mm256_setr_epi8(
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10,
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10,
    );
    while i + 28 <= n {
        let mut x = _mm256_castsi128_si256(_mm_loadu_si128(in_ptr.add(i) as *const __m128i));
        x = _mm256_inserti128_si256::<1>(x, _mm_loadu_si128(in_ptr.add(i + 12) as *const __m128i));
        let sp = _mm256_shuffle_epi8(x, shuf);
        let t1 = _mm256_mulhi_epu16(
            _mm256_and_si256(sp, _mm256_set1_epi32(0x0fc0_fc00)),
            _mm256_set1_epi32(0x0400_0040),
        );
        let t3 = _mm256_mullo_epi16(
            _mm256_and_si256(sp, _mm256_set1_epi32(0x003f_03f0)),
            _mm256_set1_epi32(0x0100_0010),
        );
        let f = _mm256_or_si256(t1, t3);
        let mut off = _mm256_set1_epi8(65);
        off = _mm256_add_epi8(
            off,
            _mm256_and_si256(_mm256_cmpgt_epi8(f, _mm256_set1_epi8(25)), _mm256_set1_epi8(6)),
        );
        off = _mm256_add_epi8(
            off,
            _mm256_and_si256(_mm256_cmpgt_epi8(f, _mm256_set1_epi8(51)), _mm256_set1_epi8(-75)),
        );
        off = _mm256_add_epi8(
            off,
            _mm256_and_si256(_mm256_cmpgt_epi8(f, _mm256_set1_epi8(61)), _mm256_set1_epi8(-15)),
        );
        off = _mm256_add_epi8(
            off,
            _mm256_and_si256(_mm256_cmpgt_epi8(f, _mm256_set1_epi8(62)), _mm256_set1_epi8(3)),
        );
        _mm256_storeu_si256(out_ptr.add(o) as *mut __m256i, _mm256_add_epi8(f, off));
        i += 24;
        o += 32;
    }
    i
}

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
unsafe fn in_range_256(c: __m256i, lo: u8, hi: u8) -> __m256i {
    _mm256_and_si256(
        _mm256_cmpgt_epi8(c, _mm256_set1_epi8(lo.wrapping_sub(1) as i8)),
        _mm256_cmpgt_epi8(_mm256_set1_epi8(hi.wrapping_add(1) as i8), c),
    )
}

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn b64_decode_run_avx2(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    #[repr(align(32))]
    struct Tmp([u8; 32]);
    let mut tmp = Tmp([0u8; 32]);
    let mut i = 0;
    let mut o = 0;
    let pack_shuf = _mm256_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1,
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1,
    );
    while i + 32 <= n {
        let c = _mm256_loadu_si256(in_ptr.add(i) as *const __m256i);
        let up = in_range_256(c, b'A', b'Z');
        let lo = in_range_256(c, b'a', b'z');
        let dg = in_range_256(c, b'0', b'9');
        let pl = _mm256_cmpeq_epi8(c, _mm256_set1_epi8(b'+' as i8));
        let sl = _mm256_cmpeq_epi8(c, _mm256_set1_epi8(b'/' as i8));
        let ok = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(up, lo), _mm256_or_si256(dg, pl)),
            sl,
        );
        if (_mm256_movemask_epi8(ok) as u32) != 0xffff_ffff {
            break;
        }
        let mut off = _mm256_and_si256(up, _mm256_set1_epi8(-65));
        off = _mm256_or_si256(off, _mm256_and_si256(lo, _mm256_set1_epi8(-71)));
        off = _mm256_or_si256(off, _mm256_and_si256(dg, _mm256_set1_epi8(4)));
        off = _mm256_or_si256(off, _mm256_and_si256(pl, _mm256_set1_epi8(19)));
        off = _mm256_or_si256(off, _mm256_and_si256(sl, _mm256_set1_epi8(16)));
        let v = _mm256_add_epi8(c, off);
        let ab = _mm256_maddubs_epi16(v, _mm256_set1_epi32(0x0140_0140));
        let abc = _mm256_madd_epi16(ab, _mm256_set1_epi32(0x0001_1000));
        let pk = _mm256_shuffle_epi8(abc, pack_shuf);
        _mm256_store_si256(tmp.0.as_mut_ptr() as *mut __m256i, pk);
        ptr::copy_nonoverlapping(tmp.0.as_ptr(), out_ptr.add(o), 12);
        ptr::copy_nonoverlapping(tmp.0.as_ptr().add(16), out_ptr.add(o + 12), 12);
        i += 32;
        o += 24;
    }
    i
}

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn stripe_acc_u64x8_avx2(acc: *mut u64, p: *const u8, stripes: usize) {
    let keys = STRIPE_KEYS.0.as_ptr();
    let mut a0 = _mm256_loadu_si256(acc as *const __m256i);
    let mut a1 = _mm256_loadu_si256(acc.add(4) as *const __m256i);
    let prime = _mm256_set1_epi64x(STRIPE_PRIME as i64);

    let mut s = 0;
    while s < stripes {
        let r = s % STRIPES_BLOCK;
        let d0 = _mm256_loadu_si256(p.add(64 * s) as *const __m256i);
        let k0 = _mm256_xor_si256(d0, _mm256_loadu_si256(keys.add(r) as *const __m256i));
        a0 = _mm256_add_epi64(a0, _mm256_mul_epu32(k0, _mm256_srli_epi64::<32>(k0)));
        a0 = _mm256_add_epi64(a0, _mm256_shuffle_epi32::<0x4e>(d0));

        let d1 = _mm256_loadu_si256(p.add(64 * s + 32) as *const __m256i);
        let k1 = _mm256_xor_si256(d1, _mm256_loadu_si256(keys.add(r + 4) as *const __m256i));
        a1 = _mm256_add_epi64(a1, _mm256_mul_epu32(k1, _mm256_srli_epi64::<32>(k1)));
        a1 = _mm256_add_epi64(a1, _mm256_shuffle_epi32::<0x4e>(d1));

        if r == STRIPES_BLOCK - 1 {
            let x0 = _mm256_xor_si256(
                _mm256_xor_si256(a0, _mm256_srli_epi64::<47>(a0)),
                _mm256_loadu_si256(keys.add(16) as *const __m256i),
            );
            a0 = _mm256_add_epi64(
                _mm256_mul_epu32(x0, prime),
                _mm256_slli_epi64::<32>(_mm256_mul_epu32(_mm256_srli_epi64::<32>(x0), prime)),
            );

            let x1 = _mm256_xor_si256(
                _mm256_xor_si256(a1, _mm256_srli_epi64::<47>(a1)),
                _mm256_loadu_si256(keys.add(20) as *const __m256i),
            );
            a1 = _mm256_add_epi64(
                _mm256_mul_epu32(x1, prime),
                _mm256_slli_epi64::<32>(_mm256_mul_epu32(_mm256_srli_epi64::<32>(x1), prime)),
            );
        }
        s += 1;
    }
    _mm256_storeu_si256(acc as *mut __m256i, a0);
    _mm256_storeu_si256(acc.add(4) as *mut __m256i, a1);
}

#[target_feature(enable = "avx2,fma,f16c,popcnt")]
#[inline]
pub unsafe fn level_bits_f32_avx2(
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
