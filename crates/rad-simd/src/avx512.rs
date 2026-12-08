//! AVX-512 F/BW/DQ/VL (level 4, `_v3` / `_avx512`) implementations.

#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;
use core::ptr;

use crate::scalar::{self, STRIPES_BLOCK, STRIPE_KEYS, STRIPE_PRIME};

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn max_i32_avx512(v: *const i32, n: usize) -> i32 {
    let mut a = _mm512_set1_epi32(i32::MIN);
    let mut i = 0;
    while i + 16 <= n {
        a = _mm512_max_epi32(a, _mm512_loadu_si512(v.add(i) as *const _));
        i += 16;
    }
    let mut m = _mm512_reduce_max_epi32(a);
    while i < n {
        let val = *v.add(i);
        if val > m {
            m = val;
        }
        i += 1;
    }
    m
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn count_eq_i32_avx512(v: *const i32, n: usize, x: i32) -> usize {
    let xv = _mm512_set1_epi32(x);
    let mut c = 0usize;
    let mut i = 0;
    while i + 16 <= n {
        let mk = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(v.add(i) as *const _), xv);
        c += mk.count_ones() as usize;
        i += 16;
    }
    while i < n {
        c += (*v.add(i) == x) as usize;
        i += 1;
    }
    c
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn find_eq_i64_avx512(v: *const i64, n: usize, x: i64) -> i64 {
    let xv = _mm512_set1_epi64(x);
    let mut i = 0;
    while i + 8 <= n {
        let mk = _mm512_cmpeq_epi64_mask(_mm512_loadu_si512(v.add(i) as *const _), xv);
        if mk != 0 {
            return (i + mk.trailing_zeros() as usize) as i64;
        }
        i += 8;
    }
    while i < n {
        if *v.add(i) == x {
            return i as i64;
        }
        i += 1;
    }
    -1
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn first_non_ascii_avx512(p: *const u8, n: usize) -> usize {
    let zero = _mm512_setzero_si512();
    let mut i = 0;
    while i + 64 <= n {
        let v = _mm512_loadu_si512(p.add(i) as *const _);
        let mk = _mm512_cmplt_epi8_mask(v, zero);
        if mk != 0 {
            return i + mk.trailing_zeros() as usize;
        }
        i += 64;
    }
    if i < n {
        let tail = (1u64 << (n - i)) - 1;
        let v = _mm512_maskz_loadu_epi8(tail, p.add(i) as *const _);
        let mk = _mm512_mask_cmplt_epi8_mask(tail, v, zero);
        if mk != 0 {
            return i + mk.trailing_zeros() as usize;
        }
    }
    n
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn first_json_special_avx512(p: *const u8, n: usize) -> usize {
    let sp = _mm512_set1_epi8(0x20);
    let qu = _mm512_set1_epi8(b'"' as i8);
    let bs = _mm512_set1_epi8(b'\\' as i8);
    let mut i = 0;
    while i + 64 <= n {
        let v = _mm512_loadu_si512(p.add(i) as *const _);
        let mk = _mm512_cmplt_epi8_mask(v, sp)
            | _mm512_cmpeq_epi8_mask(v, qu)
            | _mm512_cmpeq_epi8_mask(v, bs);
        if mk != 0 {
            return i + mk.trailing_zeros() as usize;
        }
        i += 64;
    }
    if i < n {
        let tail = (1u64 << (n - i)) - 1;
        let v = _mm512_maskz_loadu_epi8(tail, p.add(i) as *const _);
        let mk = _mm512_mask_cmplt_epi8_mask(tail, v, sp)
            | _mm512_mask_cmpeq_epi8_mask(tail, v, qu)
            | _mm512_mask_cmpeq_epi8_mask(tail, v, bs);
        if mk != 0 {
            return i + mk.trailing_zeros() as usize;
        }
    }
    n
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn bitstream_shr_avx512(dst: *mut u32, src: *const u32, n_words: usize, sh: u32) {
    if n_words == 0 {
        return;
    }
    if sh == 0 {
        ptr::copy_nonoverlapping(src, dst, n_words);
        return;
    }
    let lsh = 32 - sh;
    let cs = _mm512_set1_epi32(sh as i32);
    let cl = _mm512_set1_epi32(lsh as i32);
    let mut i = 0;
    while i + 17 <= n_words {
        let a = _mm512_srlv_epi32(_mm512_loadu_si512(src.add(i) as *const _), cs);
        let b = _mm512_sllv_epi32(_mm512_loadu_si512(src.add(i + 1) as *const _), cl);
        _mm512_storeu_si512(dst.add(i) as *mut _, _mm512_or_si512(a, b));
        i += 16;
    }
    while i < n_words {
        let hi = if i + 1 < n_words { *src.add(i + 1) } else { 0 };
        *dst.add(i) = (*src.add(i) >> sh) | (hi << lsh);
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn bitmap_marks_avx512(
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
        let top = _mm512_set1_epi32(lim - 1);
        let nbits = _mm512_set1_epi32(lim * 32);
        let zero = _mm512_setzero_si512();
        let mask31 = _mm512_set1_epi32(31);
        let one = _mm512_set1_epi32(1);
        while i + 16 <= n {
            let id = _mm512_loadu_si512(ids.add(i) as *const _);
            let w = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32::<5>(id), zero), top);
            let g = _mm512_i32gather_epi32::<4>(w, bits as *const _);
            let s = _mm512_and_si512(_mm512_srlv_epi32(g, _mm512_and_si512(id, mask31)), one);
            let in_mask =
                _mm512_cmpge_epi32_mask(id, zero) & _mm512_cmplt_epi32_mask(id, nbits);
            _mm_storeu_si128(
                dst.add(i) as *mut __m128i,
                _mm512_cvtepi32_epi8(_mm512_maskz_mov_epi32(in_mask, s)),
            );
            i += 16;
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

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn or3_u8_avx512(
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
    while i + 64 <= n {
        let v = _mm512_or_si512(
            _mm512_or_si512(
                _mm512_loadu_si512(a.add(i) as *const _),
                _mm512_loadu_si512(b.add(i) as *const _),
            ),
            _mm512_loadu_si512(c.add(i) as *const _),
        );
        _mm512_storeu_si512(dst.add(i) as *mut _, v);
        i += 64;
    }
    while i < n {
        *dst.add(i) = *a.add(i) | *b.add(i) | *c.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn or_adjacent_u8_avx512(dst: *mut u8, s: *const u8, n: usize) {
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
    while i + 64 <= end {
        let v = _mm512_or_si512(
            _mm512_or_si512(
                _mm512_loadu_si512(s.add(i - 1) as *const _),
                _mm512_loadu_si512(s.add(i) as *const _),
            ),
            _mm512_loadu_si512(s.add(i + 1) as *const _),
        );
        _mm512_storeu_si512(dst.add(i) as *mut _, v);
        i += 64;
    }
    while i < end {
        *dst.add(i) = *s.add(i - 1) | *s.add(i) | *s.add(i + 1);
        i += 1;
    }
    *dst.add(n - 1) = *s.add(n - 2) | *s.add(n - 1);
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn madd_i32_i64_avx512(acc: *mut i64, h: *const i32, c: i32, n: usize) {
    let k = _mm512_set1_epi64(c as i64);
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm512_cvtepi32_epi64(_mm256_loadu_si256(h.add(i) as *const __m256i));
        _mm512_storeu_si512(
            acc.add(i) as *mut _,
            _mm512_add_epi64(
                _mm512_loadu_si512(acc.add(i) as *const _),
                _mm512_mul_epi32(x, k),
            ),
        );
        i += 8;
    }
    let c64 = c as i64;
    while i < n {
        *acc.add(i) = (*acc.add(i)).wrapping_add((*h.add(i) as i64).wrapping_mul(c64));
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn b64_encode_run_avx512(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    let mut i = 0;
    let mut o = 0;
    let shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10,
    ));
    let m_hi = _mm512_set1_epi32(0x0fc0_fc00);
    let k_hi = _mm512_set1_epi32(0x0400_0040);
    let m_lo = _mm512_set1_epi32(0x003f_03f0);
    let k_lo = _mm512_set1_epi32(0x0100_0010);
    let c51 = _mm512_set1_epi8(51);
    let c26 = _mm512_set1_epi8(26);
    let c13 = _mm512_set1_epi8(13);
    let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
        71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 65, 0, 0,
    ));

    let encode_block = |src: *const u8| -> __m512i {
        let mut x = _mm512_castsi128_si512(_mm_loadu_si128(src as *const __m128i));
        x = _mm512_inserti32x4::<1>(x, _mm_loadu_si128(src.add(12) as *const __m128i));
        x = _mm512_inserti32x4::<2>(x, _mm_loadu_si128(src.add(24) as *const __m128i));
        x = _mm512_inserti32x4::<3>(x, _mm_loadu_si128(src.add(36) as *const __m128i));
        let sp = _mm512_shuffle_epi8(x, shuf);
        let t1 = _mm512_mulhi_epu16(_mm512_and_si512(sp, m_hi), k_hi);
        let t3 = _mm512_mullo_epi16(_mm512_and_si512(sp, m_lo), k_lo);
        let f = _mm512_or_si512(t1, t3);
        let res = _mm512_subs_epu8(f, c51);
        let less = _mm512_cmpgt_epi8_mask(c26, f);
        let idx = _mm512_mask_mov_epi8(res, less, c13);
        let off = _mm512_shuffle_epi8(lut, idx);
        _mm512_add_epi8(f, off)
    };

    while i + 100 <= n {
        let e0 = encode_block(in_ptr.add(i));
        let e1 = encode_block(in_ptr.add(i + 48));
        _mm512_storeu_si512(out_ptr.add(o) as *mut _, e0);
        _mm512_storeu_si512(out_ptr.add(o + 64) as *mut _, e1);
        i += 96;
        o += 128;
    }
    while i + 52 <= n {
        let e0 = encode_block(in_ptr.add(i));
        _mm512_storeu_si512(out_ptr.add(o) as *mut _, e0);
        i += 48;
        o += 64;
    }
    i
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
unsafe fn in_range_512(c: __m512i, lo: u8, hi: u8) -> u64 {
    _mm512_cmpgt_epi8_mask(c, _mm512_set1_epi8(lo.wrapping_sub(1) as i8))
        & _mm512_cmpgt_epi8_mask(_mm512_set1_epi8(hi.wrapping_add(1) as i8), c)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn b64_decode_run_avx512(in_ptr: *const u8, n: usize, out_ptr: *mut u8) -> usize {
    #[repr(align(64))]
    struct Tmp([u8; 64]);
    let mut tmp = Tmp([0u8; 64]);
    let mut i = 0;
    let mut o = 0;
    let pack_shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1,
    ));
    while i + 64 <= n {
        let c = _mm512_loadu_si512(in_ptr.add(i) as *const _);
        let up = in_range_512(c, b'A', b'Z');
        let lo = in_range_512(c, b'a', b'z');
        let dg = in_range_512(c, b'0', b'9');
        let pl = _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8(b'+' as i8));
        let sl = _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8(b'/' as i8));
        if (up | lo | dg | pl | sl) != u64::MAX {
            break;
        }
        let mut off = _mm512_maskz_mov_epi8(up, _mm512_set1_epi8(-65));
        off = _mm512_mask_mov_epi8(off, lo, _mm512_set1_epi8(-71));
        off = _mm512_mask_mov_epi8(off, dg, _mm512_set1_epi8(4));
        off = _mm512_mask_mov_epi8(off, pl, _mm512_set1_epi8(19));
        off = _mm512_mask_mov_epi8(off, sl, _mm512_set1_epi8(16));
        let v = _mm512_add_epi8(c, off);
        let ab = _mm512_maddubs_epi16(v, _mm512_set1_epi32(0x0140_0140));
        let abc = _mm512_madd_epi16(ab, _mm512_set1_epi32(0x0001_1000));
        let pk = _mm512_shuffle_epi8(abc, pack_shuf);
        _mm512_store_si512(tmp.0.as_mut_ptr() as *mut _, pk);
        for l in 0..4 {
            ptr::copy_nonoverlapping(tmp.0.as_ptr().add(16 * l), out_ptr.add(o + 12 * l), 12);
        }
        i += 64;
        o += 48;
    }
    i
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn stripe_acc_u64x8_avx512(acc: *mut u64, p: *const u8, stripes: usize) {
    let keys = STRIPE_KEYS.0.as_ptr();
    let mut a = _mm512_loadu_si512(acc as *const _);
    let prime = _mm512_set1_epi64(STRIPE_PRIME as i64);
    let mut s = 0;
    while s < stripes {
        let r = s % STRIPES_BLOCK;
        let d = _mm512_loadu_si512(p.add(64 * s) as *const _);
        let k = _mm512_xor_si512(d, _mm512_loadu_si512(keys.add(r) as *const _));
        a = _mm512_add_epi64(a, _mm512_mul_epu32(k, _mm512_srli_epi64::<32>(k)));
        a = _mm512_add_epi64(a, _mm512_shuffle_epi32::<0x4e>(d));
        if r == STRIPES_BLOCK - 1 {
            let x = _mm512_xor_si512(
                _mm512_xor_si512(a, _mm512_srli_epi64::<47>(a)),
                _mm512_loadu_si512(keys.add(16) as *const _),
            );
            a = _mm512_add_epi64(
                _mm512_mul_epu32(x, prime),
                _mm512_slli_epi64::<32>(_mm512_mul_epu32(_mm512_srli_epi64::<32>(x), prime)),
            );
        }
        s += 1;
    }
    _mm512_storeu_si512(acc as *mut _, a);
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt")]
#[inline]
pub unsafe fn level_bits_f32_avx512(
    v: *const f32,
    n: usize,
    lv: f32,
    band: f32,
    gt: *mut u64,
    lt: *mut u64,
    nan: *mut u64,
    near: *mut u64,
) {
    let lv_v = _mm512_set1_ps(lv);
    let band_v = _mm512_set1_ps(band);
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let mut w = 0;
    while (w + 1) * 64 <= n {
        let mut g = 0u64;
        let mut l = 0u64;
        let mut q = 0u64;
        let mut r = 0u64;
        let mut h = 0;
        while h < 4 {
            let x = _mm512_loadu_ps(v.add(w * 64 + h * 16));
            let diff = _mm512_sub_ps(x, lv_v);
            let d = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(diff), abs_mask));
            g |= (_mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, lv_v) as u64) << (16 * h);
            l |= (_mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, lv_v) as u64) << (16 * h);
            q |= (_mm512_cmp_ps_mask::<_CMP_UNORD_Q>(x, x) as u64) << (16 * h);
            r |= (_mm512_cmp_ps_mask::<_CMP_LT_OQ>(d, band_v) as u64) << (16 * h);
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
