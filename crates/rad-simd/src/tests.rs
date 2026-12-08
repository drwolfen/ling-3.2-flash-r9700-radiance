use crate::dispatch::*;
use crate::exports::*;
use crate::*;
use std::sync::Mutex;

static LEVEL_LOCK: Mutex<()> = Mutex::new(());

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

const EDGE_SIZES: &[usize] = &[
    0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 15, 16, 17, 24, 27, 28, 31, 32, 33, 47, 48, 51, 52, 53,
    63, 64, 65, 66, 100, 127, 128, 129, 255, 256, 257, 513, 1000,
];

fn for_each_supported_level(mut f: impl FnMut(i32)) {
    let _guard = LEVEL_LOCK.lock().unwrap();
    let top = detect_level();
    for lvl in 0..=top {
        assert_eq!(force_level(lvl), lvl);
        assert_eq!(level(), lvl);
        f(lvl);
    }
    force_level(top);
}

#[test]
fn test_detect_and_force_level_clamping() {
    let _guard = LEVEL_LOCK.lock().unwrap();
    let top = detect_level();
    assert!((0..=4).contains(&top));
    assert_eq!(rad_rust_simd_detect_level(), top);

    assert_eq!(force_level(-5), 0);
    assert_eq!(rad_rust_simd_level(), 0);
    assert_eq!(rad_rust_simd_force_level(999), top);
    assert_eq!(level(), top);
    assert_eq!(level_name(0), "scalar");
    assert_eq!(level_name(1), "sse4");
    assert_eq!(level_name(2), "avx");
    assert_eq!(level_name(3), "avx2");
    assert_eq!(level_name(4), "avx512");
    assert_eq!(level_name(5), "?");
}

#[test]
fn test_max_i32_all_levels() {
    let mut rng = Rng::new(0x2026_1105_0001);
    for_each_supported_level(|lvl| {
        for &n in EDGE_SIZES {
            let mut v = vec![0i32; n];
            for x in &mut v {
                *x = (rng.next_usize(200_001) as i32) - 100_000;
            }
            if n >= 2 {
                v[0] = i32::MIN;
                v[n - 1] = i32::MAX;
            }
            let want = v.iter().copied().max().unwrap_or(i32::MIN);
            unsafe {
                assert_eq!(max_i32(v.as_ptr(), n), want, "lvl={lvl} n={n}");
                assert_eq!(rad_rust_simd_max_i32(v.as_ptr(), n), want, "ffi lvl={lvl} n={n}");
            }
            // All-negative values
            if n > 0 {
                let neg: Vec<i32> = (0..n).map(|i| -1_000_000 + (i as i32)).collect();
                let want_neg = *neg.iter().max().unwrap();
                unsafe {
                    assert_eq!(max_i32(neg.as_ptr(), n), want_neg);
                }
            }
        }
    });
}

#[test]
fn test_count_eq_i32_all_levels() {
    let mut rng = Rng::new(0x2026_1105_0002);
    for_each_supported_level(|lvl| {
        for &n in EDGE_SIZES {
            let mut v = vec![0i32; n];
            for x in &mut v {
                *x = (rng.next_usize(30) as i32) - 15;
            }
            if n >= 3 {
                v[0] = i32::MIN;
                v[n / 2] = 7;
                v[n - 1] = i32::MAX;
            }
            for probe in [-100_000, -1, 0, 7, i32::MAX, i32::MIN] {
                let want = v.iter().filter(|&&x| x == probe).count();
                unsafe {
                    assert_eq!(
                        count_eq_i32(v.as_ptr(), n, probe),
                        want,
                        "lvl={lvl} n={n} probe={probe}"
                    );
                    assert_eq!(
                        rad_rust_simd_count_eq_i32(v.as_ptr(), n, probe),
                        want,
                        "ffi lvl={lvl} n={n}"
                    );
                }
            }
        }
    });
}

#[test]
fn test_find_eq_i64_all_levels() {
    let mut rng = Rng::new(0x2026_1105_0003);
    for_each_supported_level(|lvl| {
        for &n in EDGE_SIZES {
            let mut w = vec![0i64; n];
            for x in &mut w {
                *x = rng.next_usize(1000) as i64;
            }
            if n >= 2 {
                w[0] = i64::MIN;
                w[n - 1] = i64::MAX;
            }
            for probe in [-1i64, 0, 500, 999, 1_000_000, i64::MIN, i64::MAX] {
                let want = w
                    .iter()
                    .position(|&x| x == probe)
                    .map(|i| i as i64)
                    .unwrap_or(-1);
                unsafe {
                    assert_eq!(find_eq_i64(w.as_ptr(), n, probe), want, "lvl={lvl} n={n}");
                    assert_eq!(
                        rad_rust_simd_find_eq_i64(w.as_ptr(), n, probe),
                        want,
                        "ffi lvl={lvl} n={n}"
                    );
                }
            }
        }
    });
}

#[test]
fn test_first_non_ascii_all_levels() {
    let mut rng = Rng::new(0x2026_1105_0004);
    for_each_supported_level(|lvl| {
        for &n in EDGE_SIZES {
            let plain = vec![b'z'; n];
            unsafe {
                assert_eq!(first_non_ascii(plain.as_ptr(), n), n, "plain lvl={lvl} n={n}");
                assert_eq!(
                    rad_rust_simd_first_non_ascii(plain.as_ptr(), n),
                    n,
                    "ffi plain lvl={lvl} n={n}"
                );
            }
            if n > 0 {
                for &pos in &[0, n / 2, n - 1, rng.next_usize(n)] {
                    let mut s = vec![0x7fu8; n];
                    s[pos] = if (pos & 1) == 0 { 0x80 } else { 0xff };
                    let want = s.iter().position(|&b| b >= 0x80).unwrap_or(n);
                    unsafe {
                        assert_eq!(
                            first_non_ascii(s.as_ptr(), n),
                            want,
                            "lvl={lvl} n={n} pos={pos}"
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn test_first_json_special_all_levels() {
    let mut rng = Rng::new(0x2026_1105_0005);
    let specials = [b'"', b'\\', 0x00, 0x01, 0x1f, 0x80, 0xff];
    for_each_supported_level(|lvl| {
        for &n in EDGE_SIZES {
            let mut plain = vec![b'z'; n];
            if n > 0 {
                plain[n - 1] = 0x20; // 0x20 is space (not special)
                if n > 1 {
                    plain[0] = 0x7f; // 0x7f (DEL) is >= 0x20 and < 0x80
                }
            }
            unsafe {
                assert_eq!(first_json_special(plain.as_ptr(), n), n, "plain lvl={lvl} n={n}");
                assert_eq!(
                    rad_rust_simd_first_json_special(plain.as_ptr(), n),
                    n,
                    "ffi plain lvl={lvl} n={n}"
                );
            }
            if n > 0 {
                for &sp in &specials {
                    let at = rng.next_usize(n);
                    let mut js = plain.clone();
                    js[at] = sp;
                    let want = js
                        .iter()
                        .position(|&c| c < 0x20 || c == b'"' || c == b'\\' || c >= 0x80)
                        .unwrap_or(n);
                    unsafe {
                        assert_eq!(
                            first_json_special(js.as_ptr(), n),
                            want,
                            "lvl={lvl} n={n} sp={sp:#x}"
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn test_bitstream_shr_all_levels() {
    let mut rng = Rng::new(0x2026_1105_0006);
    for_each_supported_level(|lvl| {
        for sh in 1u32..32u32 {
            for &words in &[0usize, 1, 2, 4, 5, 8, 9, 15, 16, 17, 40, 257] {
                let mut src = vec![0u32; words];
                for x in &mut src {
                    *x = rng.next_u32();
                }
                let mut want = vec![0u32; words];
                for i in 0..words {
                    let hi = if i + 1 < words { src[i + 1] } else { 0 };
                    want[i] = (src[i] >> sh) | (hi << (32 - sh));
                }
                let mut got = vec![0xdead_beefu32; words + 1];
                unsafe {
                    bitstream_shr(got.as_mut_ptr(), src.as_ptr(), words, sh);
                }
                assert_eq!(&got[..words], &want[..], "lvl={lvl} sh={sh} words={words}");
                assert_eq!(got[words], 0xdead_beefu32, "oob write lvl={lvl} words={words}");
            }
        }
    });
}

#[test]
fn test_bitmap_marks_all_levels() {
    let mut rng = Rng::new(0x2026_1105_0007);
    for_each_supported_level(|lvl| {
        let mut bits = vec![0u32; 40];
        for x in &mut bits {
            *x = rng.next_u32();
        }
        let mut ids = vec![
            -5,
            -1,
            i32::MIN,
            0,
            1,
            31,
            32,
            33,
            64,
            65,
            100,
            1279,
            1280,
            5000,
            i32::MAX,
        ];
        for _ in 0..200 {
            ids.push((rng.next_usize(1400) as i32) - 50);
        }
        let want: Vec<u8> = ids
            .iter()
            .map(|&id| {
                if id >= 0 && ((id >> 5) as usize) < bits.len() {
                    ((bits[(id >> 5) as usize] >> ((id & 31) as u32)) & 1) as u8
                } else {
                    0
                }
            })
            .collect();
        let mut got = vec![0xeeu8; ids.len() + 1];
        unsafe {
            bitmap_marks(
                got.as_mut_ptr(),
                ids.as_ptr(),
                ids.len(),
                bits.as_ptr(),
                bits.len(),
            );
        }
        assert_eq!(&got[..ids.len()], &want[..], "lvl={lvl}");
        assert_eq!(got[ids.len()], 0xeeu8, "oob write lvl={lvl}");

        // n_words == 0 must zero all dst
        let mut z = vec![0xeeu8; ids.len()];
        unsafe {
            bitmap_marks(z.as_mut_ptr(), ids.as_ptr(), ids.len(), bits.as_ptr(), 0);
        }
        assert!(z.iter().all(|&b| b == 0), "n_words=0 lvl={lvl}");
    });
}

#[test]
fn test_or3_and_or_adjacent_u8_all_levels() {
    let mut rng = Rng::new(0x2026_1105_0008);
    for_each_supported_level(|lvl| {
        for &n in EDGE_SIZES {
            let mut a = vec![0u8; n];
            let mut b = vec![0u8; n];
            let mut c = vec![0u8; n];
            for i in 0..n {
                a[i] = if rng.next_usize(7) == 0 {
                    rng.next_u32() as u8
                } else {
                    0
                };
                b[i] = rng.next_u32() as u8;
                c[i] = 1u8 << (rng.next_u32() & 7);
            }
            let want3: Vec<u8> = (0..n).map(|i| a[i] | b[i] | c[i]).collect();
            let mut got = vec![0xeeu8; n];
            unsafe {
                or3_u8(got.as_mut_ptr(), a.as_ptr(), b.as_ptr(), c.as_ptr(), n);
            }
            assert_eq!(got, want3, "or3 lvl={lvl} n={n}");

            // Null b
            let want_ac: Vec<u8> = (0..n).map(|i| a[i] | c[i]).collect();
            unsafe {
                or3_u8(
                    got.as_mut_ptr(),
                    a.as_ptr(),
                    core::ptr::null(),
                    c.as_ptr(),
                    n,
                );
            }
            assert_eq!(got, want_ac, "or3 null b lvl={lvl} n={n}");

            // In-place with null c
            let mut inplace = a.clone();
            let want_ab: Vec<u8> = (0..n).map(|i| a[i] | b[i]).collect();
            unsafe {
                or3_u8(
                    inplace.as_mut_ptr(),
                    inplace.as_ptr(),
                    b.as_ptr(),
                    core::ptr::null(),
                    n,
                );
            }
            assert_eq!(inplace, want_ab, "or3 inplace lvl={lvl} n={n}");

            // or_adjacent_u8
            let want_adj: Vec<u8> = (0..n)
                .map(|i| {
                    let prev = if i > 0 { a[i - 1] } else { 0 };
                    let next = if i + 1 < n { a[i + 1] } else { 0 };
                    prev | a[i] | next
                })
                .collect();
            got.fill(0xee);
            unsafe {
                or_adjacent_u8(got.as_mut_ptr(), a.as_ptr(), n);
            }
            assert_eq!(got, want_adj, "or_adjacent lvl={lvl} n={n}");
        }
    });
}

#[test]
fn test_madd_i32_i64_all_levels() {
    let mut rng = Rng::new(0x2026_1105_0009);
    for_each_supported_level(|lvl| {
        for &n in &[0usize, 1, 3, 4, 5, 7, 8, 9, 17, 1536, 1539] {
            let mut h = vec![0i32; n];
            for x in &mut h {
                *x = (rng.next_usize(2_000_001) as i32) - 1_000_000;
            }
            if n >= 2 {
                h[0] = i32::MIN;
                h[n - 1] = i32::MAX;
            }
            for &c in &[0i32, 1, -1, 2048, -300, i32::MAX, i32::MIN] {
                let mut acc = vec![0i64; n];
                let mut want = vec![0i64; n];
                for i in 0..n {
                    let init = (rng.next_usize(1000) as i64) - 500;
                    acc[i] = init;
                    want[i] = init.wrapping_add((h[i] as i64).wrapping_mul(c as i64));
                }
                unsafe {
                    madd_i32_i64(acc.as_mut_ptr(), h.as_ptr(), c, n);
                }
                assert_eq!(acc, want, "lvl={lvl} n={n} c={c}");
            }
        }
    });
}

fn b64_val(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

#[test]
fn test_b64_encode_decode_run_all_levels() {
    const ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut rng = Rng::new(0x2026_1105_000a);
    for_each_supported_level(|lvl| {
        for &n in &[0usize, 11, 12, 16, 27, 28, 51, 52, 53, 100, 3000] {
            let mut raw = vec![0u8; n];
            for x in &mut raw {
                *x = rng.next_u32() as u8;
            }
            let mut enc = vec![b'?'; (n / 3) * 4 + 4];
            let used = unsafe { b64_encode_run(raw.as_ptr(), n, enc.as_mut_ptr()) };
            if lvl == 0 {
                assert_eq!(used, 0);
            }
            assert_eq!(used % 3, 0);
            assert!(used <= n);
            for g in 0..(used / 3) {
                let v = ((raw[3 * g] as u32) << 16)
                    | ((raw[3 * g + 1] as u32) << 8)
                    | (raw[3 * g + 2] as u32);
                for k in 0..4 {
                    assert_eq!(
                        enc[4 * g + k],
                        ALPHA[((v >> (18 - 6 * k)) & 63) as usize],
                        "encode mismatch lvl={lvl} n={n} g={g}"
                    );
                }
            }

            // Build full valid base64, then test with invalid bytes injected
            let mut full = Vec::with_capacity((n / 3) * 4);
            for g in (0..n).step_by(3) {
                if g + 3 > n {
                    break;
                }
                let v = ((raw[g] as u32) << 16) | ((raw[g + 1] as u32) << 8) | (raw[g + 2] as u32);
                for k in 0..4 {
                    full.push(ALPHA[((v >> (18 - 6 * k)) & 63) as usize]);
                }
            }
            for &bad in &[None, Some(b'='), Some(b'\n'), Some(b' '), Some(0x80), Some(0xff), Some(b'-'), Some(0x00), Some(b':'), Some(b'@')] {
                let mut t = full.clone();
                if let Some(b) = bad {
                    if !t.is_empty() {
                        let at = rng.next_usize(t.len());
                        t[at] = b;
                    }
                }
                let mut out = vec![0xeeu8; (t.len() / 4) * 3 + 64];
                let took = unsafe { b64_decode_run(t.as_ptr(), t.len(), out.as_mut_ptr()) };
                if lvl == 0 {
                    assert_eq!(took, 0);
                }
                assert_eq!(took % 4, 0);
                assert!(took <= t.len());
                for &ch in &t[..took] {
                    assert!(b64_val(ch).is_some(), "decoded invalid byte {ch:#x}");
                }
                for g in 0..(took / 4) {
                    let mut v = 0u32;
                    for k in 0..4 {
                        v = (v << 6) | (b64_val(t[4 * g + k]).unwrap() as u32);
                    }
                    assert_eq!(out[3 * g], (v >> 16) as u8);
                    assert_eq!(out[3 * g + 1], (v >> 8) as u8);
                    assert_eq!(out[3 * g + 2], v as u8);
                }
            }
        }
    });
}

#[test]
fn test_stripe_acc_u64x8_all_levels() {
    let mut rng = Rng::new(0x2026_1105_000b);
    let mut stripe_counts: Vec<usize> = (0..=64).collect();
    stripe_counts.push(128);
    stripe_counts.push(200);

    for_each_supported_level(|lvl| {
        for &stripes in &stripe_counts {
            let mut buf = vec![0u8; 64 * stripes + 7];
            for x in &mut buf {
                *x = rng.next_u32() as u8;
            }
            let offset = 7 * (stripes & 1);
            let mut got = [0u64; 8];
            let mut want = [0u64; 8];
            for j in 0..8 {
                let init = rng.next_u64();
                got[j] = init;
                want[j] = init;
            }
            unsafe {
                stripe_acc_u64x8(got.as_mut_ptr(), buf.as_ptr().add(offset), stripes);
                scalar::stripe_acc_u64x8(want.as_mut_ptr(), buf.as_ptr().add(offset), stripes);
            }
            assert_eq!(got, want, "lvl={lvl} stripes={stripes}");

            if stripes >= 16 {
                let mut sw = buf.clone();
                let (left, right) = sw.split_at_mut(64 * 5);
                left[64 * 2..64 * 3].swap_with_slice(&mut right[0..64]);
                let mut x = [0u64; 8];
                let mut y = [0u64; 8];
                unsafe {
                    stripe_acc_u64x8(x.as_mut_ptr(), buf.as_ptr(), stripes);
                    stripe_acc_u64x8(y.as_mut_ptr(), sw.as_ptr(), stripes);
                }
                assert_ne!(x, y, "swapped stripes collided lvl={lvl} stripes={stripes}");
            }
        }
    });
}

#[test]
fn test_level_bits_f32_all_levels() {
    let mut rng = Rng::new(0x2026_1105_000c);
    let specials: [f32; 12] = [
        f32::NAN,
        -f32::NAN,
        0.0f32,
        -0.0f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-40f32,
        -1e-40f32,
        0.25f32,
        0.25f32 + 0.95f32,
        0.25f32 - 0.95f32,
        f32::MIN_POSITIVE * 0.5,
    ];
    for_each_supported_level(|lvl| {
        for &n in &[0usize, 1, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 513] {
            let mut v = vec![0.0f32; n];
            for x in &mut v {
                *x = if rng.next_usize(3) == 0 {
                    specials[rng.next_usize(specials.len())]
                } else {
                    ((rng.next_usize(4001) as i32) - 2000) as f32 / 1000.0f32
                };
            }
            let words = (n + 63) / 64;
            let mut gt = vec![u64::MAX; words + 1];
            let mut lt = vec![u64::MAX; words + 1];
            let mut nan = vec![u64::MAX; words + 1];
            let mut near = vec![u64::MAX; words + 1];

            unsafe {
                level_bits_f32(
                    v.as_ptr(),
                    n,
                    0.25f32,
                    0.95f32,
                    gt.as_mut_ptr(),
                    lt.as_mut_ptr(),
                    nan.as_mut_ptr(),
                    near.as_mut_ptr(),
                );
            }

            for w in 0..words {
                let (mut wg, mut wl, mut wq, mut wr) = (0u64, 0u64, 0u64, 0u64);
                for b in 0..64 {
                    if w * 64 + b >= n {
                        break;
                    }
                    let x = v[w * 64 + b];
                    if x > 0.25f32 {
                        wg |= 1u64 << b;
                    }
                    if x < 0.25f32 {
                        wl |= 1u64 << b;
                    }
                    if x.is_nan() {
                        wq |= 1u64 << b;
                    }
                    if (x - 0.25f32).abs() < 0.95f32 {
                        wr |= 1u64 << b;
                    }
                }
                assert_eq!(gt[w], wg, "gt lvl={lvl} n={n} w={w}");
                assert_eq!(lt[w], wl, "lt lvl={lvl} n={n} w={w}");
                assert_eq!(nan[w], wq, "nan lvl={lvl} n={n} w={w}");
                assert_eq!(near[w], wr, "near lvl={lvl} n={n} w={w}");
            }
            assert_eq!(gt[words], u64::MAX, "gt oob lvl={lvl} n={n}");
            assert_eq!(lt[words], u64::MAX, "lt oob lvl={lvl} n={n}");
            assert_eq!(nan[words], u64::MAX, "nan oob lvl={lvl} n={n}");
            assert_eq!(near[words], u64::MAX, "near oob lvl={lvl} n={n}");
        }
    });
}

#[test]
fn test_direct_per_level_c_exports() {
    let top = detect_level();
    let vals = [3i32, -10, 42, 7, 42, 0, -1, 99, 12, 5, 42, 8, 1, 2, 3, 4, 55];
    let vals64 = [10i64, 20, 30, 40, 50, 60, 70, 80, 90];
    let ascii_ok = b"hello world! this is pure ascii 0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut ascii_bad = ascii_ok.to_vec();
    ascii_bad[67] = 0x80;
    let mut json_bad = ascii_ok.to_vec();
    json_bad[45] = b'"';
    let bits = [0xaaaa_5555u32, 0x1234_5678u32, 0xffff_0000u32];
    let ids = [-1i32, 0, 1, 32, 64, 95, 96, 1000];
    let a = [0x01u8; 70];
    let b = [0x02u8; 70];
    let c = [0x04u8; 70];
    let mut shr_dst = [0u32; 3];
    let mut marks_dst = [0u8; 8];
    let mut or3_dst = [0u8; 70];
    let mut adj_dst = [0u8; 70];
    let mut acc_i64 = [10i64; 17];
    let mut b64_enc = [0u8; 128];
    let b64_in = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut b64_dec = [0u8; 128];
    let stripe_buf = [0x5au8; 64 * 17];
    let mut stripe_acc;
    let fvals = [0.0f32, 0.25, 1.0, -2.0, f32::NAN, 0.3];
    let (mut gt, mut lt, mut nan, mut near) = (0u64, 0u64, 0u64, 0u64);

    type FnSet = (
        unsafe extern "C" fn(*const i32, usize) -> i32,
        unsafe extern "C" fn(*const i32, usize, i32) -> usize,
        unsafe extern "C" fn(*const i64, usize, i64) -> i64,
        unsafe extern "C" fn(*const u8, usize) -> usize,
        unsafe extern "C" fn(*const u8, usize) -> usize,
        unsafe extern "C" fn(*mut u32, *const u32, usize, u32),
        unsafe extern "C" fn(*mut u8, *const i32, usize, *const u32, usize),
        unsafe extern "C" fn(*mut u8, *const u8, *const u8, *const u8, usize),
        unsafe extern "C" fn(*mut u8, *const u8, usize),
        unsafe extern "C" fn(*mut i64, *const i32, i32, usize),
        unsafe extern "C" fn(*const u8, usize, *mut u8) -> usize,
        unsafe extern "C" fn(*const u8, usize, *mut u8) -> usize,
        unsafe extern "C" fn(*mut u64, *const u8, usize),
        unsafe extern "C" fn(*const f32, usize, f32, f32, *mut u64, *mut u64, *mut u64, *mut u64),
    );

    let sets: [FnSet; 5] = [
        (
            rad_simd_max_i32_sc,
            rad_simd_count_eq_i32_sc,
            rad_simd_find_eq_i64_sc,
            rad_simd_first_non_ascii_sc,
            rad_simd_first_json_special_sc,
            rad_simd_bitstream_shr_sc,
            rad_simd_bitmap_marks_sc,
            rad_simd_or3_u8_sc,
            rad_simd_or_adjacent_u8_sc,
            rad_simd_madd_i32_i64_sc,
            rad_simd_b64_encode_run_sc,
            rad_simd_b64_decode_run_sc,
            rad_simd_stripe_acc_u64x8_sc,
            rad_simd_level_bits_f32_sc,
        ),
        (
            rad_simd_max_i32_s4,
            rad_simd_count_eq_i32_s4,
            rad_simd_find_eq_i64_s4,
            rad_simd_first_non_ascii_s4,
            rad_simd_first_json_special_s4,
            rad_simd_bitstream_shr_s4,
            rad_simd_bitmap_marks_s4,
            rad_simd_or3_u8_s4,
            rad_simd_or_adjacent_u8_s4,
            rad_simd_madd_i32_i64_s4,
            rad_simd_b64_encode_run_s4,
            rad_simd_b64_decode_run_s4,
            rad_simd_stripe_acc_u64x8_s4,
            rad_simd_level_bits_f32_s4,
        ),
        (
            rad_simd_max_i32_v1,
            rad_simd_count_eq_i32_v1,
            rad_simd_find_eq_i64_v1,
            rad_simd_first_non_ascii_v1,
            rad_simd_first_json_special_v1,
            rad_simd_bitstream_shr_v1,
            rad_simd_bitmap_marks_v1,
            rad_simd_or3_u8_v1,
            rad_simd_or_adjacent_u8_v1,
            rad_simd_madd_i32_i64_v1,
            rad_simd_b64_encode_run_v1,
            rad_simd_b64_decode_run_v1,
            rad_simd_stripe_acc_u64x8_v1,
            rad_simd_level_bits_f32_v1,
        ),
        (
            rad_simd_max_i32_v2,
            rad_simd_count_eq_i32_v2,
            rad_simd_find_eq_i64_v2,
            rad_simd_first_non_ascii_v2,
            rad_simd_first_json_special_v2,
            rad_simd_bitstream_shr_v2,
            rad_simd_bitmap_marks_v2,
            rad_simd_or3_u8_v2,
            rad_simd_or_adjacent_u8_v2,
            rad_simd_madd_i32_i64_v2,
            rad_simd_b64_encode_run_v2,
            rad_simd_b64_decode_run_v2,
            rad_simd_stripe_acc_u64x8_v2,
            rad_simd_level_bits_f32_v2,
        ),
        (
            rad_simd_max_i32_v3,
            rad_simd_count_eq_i32_v3,
            rad_simd_find_eq_i64_v3,
            rad_simd_first_non_ascii_v3,
            rad_simd_first_json_special_v3,
            rad_simd_bitstream_shr_v3,
            rad_simd_bitmap_marks_v3,
            rad_simd_or3_u8_v3,
            rad_simd_or_adjacent_u8_v3,
            rad_simd_madd_i32_i64_v3,
            rad_simd_b64_encode_run_v3,
            rad_simd_b64_decode_run_v3,
            rad_simd_stripe_acc_u64x8_v3,
            rad_simd_level_bits_f32_v3,
        ),
    ];

    for lvl in 0..=(top as usize) {
        let s = sets[lvl];
        unsafe {
            assert_eq!((s.0)(vals.as_ptr(), vals.len()), 99);
            assert_eq!((s.1)(vals.as_ptr(), vals.len(), 42), 3);
            assert_eq!((s.2)(vals64.as_ptr(), vals64.len(), 70), 6);
            assert_eq!((s.3)(ascii_bad.as_ptr(), ascii_bad.len()), 67);
            assert_eq!((s.4)(json_bad.as_ptr(), json_bad.len()), 45);
            (s.5)(shr_dst.as_mut_ptr(), bits.as_ptr(), 3, 4);
            (s.6)(marks_dst.as_mut_ptr(), ids.as_ptr(), ids.len(), bits.as_ptr(), 3);
            (s.7)(or3_dst.as_mut_ptr(), a.as_ptr(), b.as_ptr(), c.as_ptr(), 70);
            assert!(or3_dst.iter().all(|&x| x == 0x07));
            (s.8)(adj_dst.as_mut_ptr(), a.as_ptr(), 70);
            acc_i64.fill(10);
            (s.9)(acc_i64.as_mut_ptr(), vals.as_ptr(), 2, vals.len());
            assert_eq!(acc_i64[7], 10 + 99 * 2);
            let _ = (s.10)(a.as_ptr(), a.len(), b64_enc.as_mut_ptr());
            let _ = (s.11)(b64_in.as_ptr(), b64_in.len(), b64_dec.as_mut_ptr());
            stripe_acc = [1u64; 8];
            (s.12)(stripe_acc.as_mut_ptr(), stripe_buf.as_ptr(), 17);
            (s.13)(
                fvals.as_ptr(),
                fvals.len(),
                0.25,
                0.5,
                &mut gt,
                &mut lt,
                &mut nan,
                &mut near,
            );
            assert_eq!(gt, 0b100100);
            assert_eq!(lt, 0b001001);
            assert_eq!(nan, 0b010000);
            assert_eq!(near, 0b100011);
        }
    }
}
