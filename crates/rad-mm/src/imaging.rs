//! Bit-exact Pillow Lanczos/Bilinear RGBA resize and alpha compositing, matching `core/mm/imaging.cpp`.

use rayon::prelude::*;

const PRECISION: i32 = 32 - 8 - 2;
const PARALLEL_ROW_THRESHOLD: usize = 32;

/// Packed 8-bit RGB image (`[h, w, 3]`), matching `rad::mm::Frame`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Frame {
    pub w: i32,
    pub h: i32,
    pub rgb: Vec<u8>,
}

/// Packed 8-bit RGBA image (`[h, w, 4]`), matching `rad::mm::FrameRGBA`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FrameRGBA {
    pub w: i32,
    pub h: i32,
    pub rgba: Vec<u8>,
}

#[inline]
fn sinc(mut x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    x *= std::f64::consts::PI;
    x.sin() / x
}

#[inline]
fn lanczos(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

#[inline]
fn triangle(mut x: f64) -> f64 {
    if x < 0.0 {
        x = -x;
    }
    if x < 1.0 {
        1.0 - x
    } else {
        0.0
    }
}

/// Fixed-point resample filter coefficients along one axis.
#[derive(Debug, Clone)]
pub struct Axis {
    pub ksize: usize,
    /// `[out_size * 2]` pairs of `(xmin, count)`.
    pub bounds: Vec<i32>,
    /// `[out_size * ksize]` fixed-point coefficients scaled by `1 << PRECISION`.
    pub kk: Vec<i32>,
}

/// Computes Pillow's 22-bit fixed-point resampling coefficients for one axis.
pub fn coeffs(in_size: usize, out_size: usize, bilinear: bool) -> Axis {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = if bilinear { 1.0 } else { 3.0 } * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;

    let mut bounds = vec![0i32; out_size * 2];
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0.0_f64; ksize];
    let ss = 1.0 / filterscale;
    let fp_scale = (1i32 << PRECISION) as f64;

    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut ww = 0.0_f64;

        let mut xmin = (center - support + 0.5) as i32;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i32;
        if xmax > in_size as i32 {
            xmax = in_size as i32;
        }
        let count = (xmax - xmin).max(0);

        for x in 0..count {
            let t = ((x + xmin) as f64 - center + 0.5) * ss;
            let w = if bilinear { triangle(t) } else { lanczos(t) };
            k[x as usize] = w;
            ww += w;
        }
        if ww != 0.0 {
            for w in &mut k[..count as usize] {
                *w /= ww;
            }
        }
        for w in &mut k[count as usize..ksize] {
            *w = 0.0;
        }

        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = count;
        for x in 0..ksize {
            let v = k[x] * fp_scale;
            kk[xx * ksize + x] = if v < 0.0 {
                (-0.5 + v) as i32
            } else {
                (0.5 + v) as i32
            };
        }
    }

    Axis { ksize, bounds, kk }
}

/// Clips a 22-bit fixed-point accumulator to `[0, 255]`.
#[inline]
pub fn clip8(v: i32) -> u8 {
    if v >= (1 << PRECISION << 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PRECISION) as u8
    }
}

/// Computes `(a * b + 128) / 255` using Pillow's shift approximation.
#[inline]
pub fn muldiv255(a: u32, b: u32) -> u32 {
    let t = a * b + 128;
    ((t >> 8) + t) >> 8
}

fn for_each_row_mut<F>(rows: usize, row_bytes: usize, buf: &mut [u8], f: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    debug_assert_eq!(buf.len(), rows * row_bytes);
    if rows >= PARALLEL_ROW_THRESHOLD {
        buf.par_chunks_exact_mut(row_bytes)
            .enumerate()
            .for_each(|(y, row)| f(y, row));
    } else {
        buf.chunks_exact_mut(row_bytes)
            .enumerate()
            .for_each(|(y, row)| f(y, row));
    }
}

/// Resizes packed RGBA bytes from `(iw, ih)` to `(w, h)` into `out`, matching `core/mm/imaging.cpp`.
pub fn resize_rgba_into(
    src: &[u8],
    iw: usize,
    ih: usize,
    w: usize,
    h: usize,
    bilinear: bool,
    out: &mut [u8],
) {
    assert_eq!(src.len(), iw * ih * 4);
    assert_eq!(out.len(), w * h * 4);
    if iw == 0 || ih == 0 || w == 0 || h == 0 {
        return;
    }

    // Same size returns an exact copy without premultiply/unpremultiply rounding loss.
    if w == iw && h == ih {
        out.copy_from_slice(src);
        return;
    }

    // RGBA -> RGBa: premultiply color channels by alpha.
    let mut pre = vec![0u8; iw * ih * 4];
    for_each_row_mut(ih, iw * 4, &mut pre, |y, dst_row| {
        let src_row = &src[y * iw * 4..(y + 1) * iw * 4];
        for (s_px, d_px) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
            let al = s_px[3] as u32;
            for c in 0..3 {
                d_px[c] = muldiv255(s_px[c] as u32, al) as u8;
            }
            d_px[3] = al as u8;
        }
    });

    let horiz = w != iw;
    let vert = h != ih;
    let ax = coeffs(iw, w, bilinear);
    let ay = coeffs(ih, h, bilinear);

    let y_first = ay.bounds[0] as usize;
    let y_last = (ay.bounds[(h - 1) * 2] + ay.bounds[(h - 1) * 2 + 1]) as usize;

    let mut tmp = Vec::new();
    let (rows_ref, rw, row0): (&[u8], usize, usize) = if horiz {
        let th = if vert { y_last - y_first } else { ih };
        let off = if vert { y_first } else { 0 };
        tmp.resize(w * th * 4, 0);
        for_each_row_mut(th, w * 4, &mut tmp, |yy, dst_row| {
            let src_row = &pre[(yy + off) * iw * 4..(yy + off + 1) * iw * 4];
            for xx in 0..w {
                let xmin = ax.bounds[xx * 2] as usize;
                let xn = ax.bounds[xx * 2 + 1] as usize;
                let k = &ax.kk[xx * ax.ksize..xx * ax.ksize + xn];
                let mut s = [1i32 << (PRECISION - 1); 4];
                let p = &src_row[xmin * 4..];
                for x in 0..xn {
                    let kx = k[x];
                    let px = &p[x * 4..x * 4 + 4];
                    for c in 0..4 {
                        s[c] += px[c] as i32 * kx;
                    }
                }
                let out_px = &mut dst_row[xx * 4..xx * 4 + 4];
                for c in 0..4 {
                    out_px[c] = clip8(s[c]);
                }
            }
        });
        (&tmp, w, if vert { y_first } else { 0 })
    } else {
        (&pre, iw, 0)
    };

    let res: Vec<u8> = if vert {
        let mut vres = vec![0u8; rw * h * 4];
        for_each_row_mut(h, rw * 4, &mut vres, |yy, dst_row| {
            let ymin = ay.bounds[yy * 2] as usize - row0;
            let yn = ay.bounds[yy * 2 + 1] as usize;
            let k = &ay.kk[yy * ay.ksize..yy * ay.ksize + yn];
            for xx in 0..rw {
                let mut s = [1i32 << (PRECISION - 1); 4];
                for y in 0..yn {
                    let ky = k[y];
                    let p_off = ((y + ymin) * rw + xx) * 4;
                    let px = &rows_ref[p_off..p_off + 4];
                    for c in 0..4 {
                        s[c] += px[c] as i32 * ky;
                    }
                }
                let out_px = &mut dst_row[xx * 4..xx * 4 + 4];
                for c in 0..4 {
                    out_px[c] = clip8(s[c]);
                }
            }
        });
        vres
    } else {
        let row_count = if horiz { h } else { ih };
        rows_ref[..rw * row_count * 4].to_vec()
    };

    // RGBa -> RGBA: divide premultiplied channels back by alpha.
    for_each_row_mut(h, w * 4, out, |y, dst_row| {
        let res_row = &res[y * w * 4..(y + 1) * w * 4];
        for (r_px, d_px) in res_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
            let al = r_px[3] as u32;
            for c in 0..3 {
                let v = r_px[c] as u32;
                d_px[c] = if al == 255 || al == 0 {
                    v as u8
                } else {
                    ((255 * v) / al).min(255) as u8
                };
            }
            d_px[3] = al as u8;
        }
    });
}

/// Resizes an [`FrameRGBA`] using Pillow's Lanczos (`bilinear = false`) or Bilinear (`bilinear = true`).
pub fn resize_rgba(src: &FrameRGBA, w: i32, h: i32, bilinear: bool) -> FrameRGBA {
    assert!(src.w >= 0 && src.h >= 0 && w >= 0 && h >= 0);
    let mut out = FrameRGBA {
        w,
        h,
        rgba: vec![0u8; w as usize * h as usize * 4],
    };
    if src.w > 0 && src.h > 0 && w > 0 && h > 0 {
        resize_rgba_into(
            &src.rgba,
            src.w as usize,
            src.h as usize,
            w as usize,
            h as usize,
            bilinear,
            &mut out.rgba,
        );
    }
    out
}

/// Resizes `src` to `w x h` with Pillow's Lanczos filter.
pub fn resize_lanczos_rgba(src: &FrameRGBA, w: i32, h: i32) -> FrameRGBA {
    resize_rgba(src, w, h, false)
}

/// Resizes `src` to `w x h` with Pillow's Bilinear filter.
pub fn resize_bilinear_rgba(src: &FrameRGBA, w: i32, h: i32) -> FrameRGBA {
    resize_rgba(src, w, h, true)
}

/// Resizes packed RGB bytes from `(iw, ih)` to `(w, h)` into `out` using Pillow's Lanczos filter.
pub fn resize_lanczos_rgb_into(
    src: &[u8],
    iw: usize,
    ih: usize,
    w: usize,
    h: usize,
    out: &mut [u8],
) {
    assert_eq!(src.len(), iw * ih * 3);
    assert_eq!(out.len(), w * h * 3);
    if iw == 0 || ih == 0 || w == 0 || h == 0 {
        return;
    }
    if w == iw && h == ih {
        out.copy_from_slice(src);
        return;
    }
    let mut pre = vec![0u8; iw * ih * 4];
    for (s_px, d_px) in src.chunks_exact(3).zip(pre.chunks_exact_mut(4)) {
        d_px[0] = s_px[0];
        d_px[1] = s_px[1];
        d_px[2] = s_px[2];
        d_px[3] = 255;
    }
    let mut post = vec![0u8; w * h * 4];
    resize_rgba_into(&pre, iw, ih, w, h, false, &mut post);
    for (s_px, d_px) in post.chunks_exact(4).zip(out.chunks_exact_mut(3)) {
        d_px[0] = s_px[0];
        d_px[1] = s_px[1];
        d_px[2] = s_px[2];
    }
}

/// Resizes an RGB [`Frame`] to `w x h` with Pillow's Lanczos filter.
pub fn resize_lanczos_rgb(src: &Frame, w: i32, h: i32) -> Frame {
    assert!(src.w >= 0 && src.h >= 0 && w >= 0 && h >= 0);
    let mut rgb = vec![0u8; w as usize * h as usize * 3];
    resize_lanczos_rgb_into(
        &src.rgb,
        src.w as usize,
        src.h as usize,
        w as usize,
        h as usize,
        &mut rgb,
    );
    Frame { w, h, rgb }
}

/// Composites `w x h` packed RGBA bytes over an opaque white background into packed RGB `out`.
pub fn composite_white_into(src: &[u8], w: usize, h: usize, out: &mut [u8]) {
    assert_eq!(src.len(), w * h * 4);
    assert_eq!(out.len(), w * h * 3);
    for (s_px, d_px) in src.chunks_exact(4).zip(out.chunks_exact_mut(3)) {
        let a = s_px[3] as u32;
        for c in 0..3 {
            let t = s_px[c] as u32 * a + 255 * (255 - a) + 128;
            d_px[c] = (((t >> 8) + t) >> 8) as u8;
        }
    }
}

/// Composites `src` over an opaque white background, matching Pillow's `Image.paste(..., mask=alpha)`.
pub fn composite_white(src: &FrameRGBA) -> Frame {
    assert!(src.w >= 0 && src.h >= 0);
    let mut rgb = vec![0u8; src.w as usize * src.h as usize * 3];
    composite_white_into(&src.rgba, src.w as usize, src.h as usize, &mut rgb);
    Frame {
        w: src.w,
        h: src.h,
        rgb,
    }
}

/// Composites `w x h` packed RGBA bytes over an 8-pixel checkerboard of 204 and 153 into packed RGB `out`.
pub fn composite_checkerboard_into(src: &[u8], w: usize, h: usize, out: &mut [u8]) {
    assert_eq!(src.len(), w * h * 4);
    assert_eq!(out.len(), w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let a = src[i * 4 + 3] as i32;
            let bg = if ((y / 8 + x / 8) % 2) == 0 {
                204
            } else {
                153
            };
            for c in 0..3 {
                let v = (src[i * 4 + c] as i32 * a + bg * (255 - a) + 127) / 255;
                out[i * 3 + c] = v as u8;
            }
        }
    }
}

/// Composites `src` over an 8-pixel checkerboard of 204 and 153, matching `core/mm/imaging.cpp`.
pub fn composite_checkerboard(src: &FrameRGBA) -> Frame {
    assert!(src.w >= 0 && src.h >= 0);
    let mut rgb = vec![0u8; src.w as usize * src.h as usize * 3];
    composite_checkerboard_into(&src.rgba, src.w as usize, src.h as usize, &mut rgb);
    Frame {
        w: src.w,
        h: src.h,
        rgb,
    }
}

/// C ABI wrapper for Pillow-exact RGBA resize (`Lanczos` when `bilinear == false`, `Bilinear` when `true`).
///
/// # Safety
/// `src` must point to `iw * ih * 4` readable bytes and `out` must point to `w * h * 4` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_resize_rgba(
    src: *const u8,
    iw: i32,
    ih: i32,
    w: i32,
    h: i32,
    bilinear: bool,
    out: *mut u8,
) {
    if src.is_null() || out.is_null() || iw <= 0 || ih <= 0 || w <= 0 || h <= 0 {
        return;
    }
    let Some(src_len) = (iw as usize)
        .checked_mul(ih as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return;
    };
    let Some(out_len) = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return;
    };
    let src_slice = std::slice::from_raw_parts(src, src_len);
    let out_slice = std::slice::from_raw_parts_mut(out, out_len);
    resize_rgba_into(
        src_slice,
        iw as usize,
        ih as usize,
        w as usize,
        h as usize,
        bilinear,
        out_slice,
    );
}

/// C ABI wrapper for Pillow-exact Lanczos RGB resize.
///
/// # Safety
/// `src` must point to `iw * ih * 3` readable bytes and `out` must point to `w * h * 3` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_resize_lanczos_rgb(
    src: *const u8,
    iw: i32,
    ih: i32,
    w: i32,
    h: i32,
    out: *mut u8,
) {
    if src.is_null() || out.is_null() || iw <= 0 || ih <= 0 || w <= 0 || h <= 0 {
        return;
    }
    let Some(src_len) = (iw as usize)
        .checked_mul(ih as usize)
        .and_then(|px| px.checked_mul(3))
    else {
        return;
    };
    let Some(out_len) = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(3))
    else {
        return;
    };
    let src_slice = std::slice::from_raw_parts(src, src_len);
    let out_slice = std::slice::from_raw_parts_mut(out, out_len);
    resize_lanczos_rgb_into(src_slice, iw as usize, ih as usize, w as usize, h as usize, out_slice);
}

/// C ABI wrapper for compositing RGBA onto white (`Frame`).
///
/// # Safety
/// `src` must point to `w * h * 4` readable bytes and `out` must point to `w * h * 3` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_composite_white(
    src: *const u8,
    w: i32,
    h: i32,
    out: *mut u8,
) {
    if src.is_null() || out.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let Some(px) = (w as usize).checked_mul(h as usize) else {
        return;
    };
    let (Some(src_len), Some(out_len)) = (px.checked_mul(4), px.checked_mul(3)) else {
        return;
    };
    let src_slice = std::slice::from_raw_parts(src, src_len);
    let out_slice = std::slice::from_raw_parts_mut(out, out_len);
    composite_white_into(src_slice, w as usize, h as usize, out_slice);
}

/// C ABI wrapper for compositing RGBA onto an 8-pixel checkerboard (`Frame`).
///
/// # Safety
/// `src` must point to `w * h * 4` readable bytes and `out` must point to `w * h * 3` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_composite_checkerboard(
    src: *const u8,
    w: i32,
    h: i32,
    out: *mut u8,
) {
    if src.is_null() || out.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let Some(px) = (w as usize).checked_mul(h as usize) else {
        return;
    };
    let (Some(src_len), Some(out_len)) = (px.checked_mul(4), px.checked_mul(3)) else {
        return;
    };
    let src_slice = std::slice::from_raw_parts(src, src_len);
    let out_slice = std::slice::from_raw_parts_mut(out, out_len);
    composite_checkerboard_into(src_slice, w as usize, h as usize, out_slice);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pattern_rgba(w: i32, h: i32) -> FrameRGBA {
        let mut rgba = Vec::with_capacity(w as usize * h as usize * 4);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 37 + y * 13) & 0xff) as u8;
                let g = ((x * 19 + y * 53) & 0xff) as u8;
                let b = ((x * 7 + y * 97) & 0xff) as u8;
                let a = if (x + y) % 5 == 0 { 128 } else { 255 };
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
        FrameRGBA { w, h, rgba }
    }

    #[test]
    fn same_size_passthrough() {
        let src = make_pattern_rgba(17, 13);
        let out_lanczos = resize_lanczos_rgba(&src, 17, 13);
        let out_bilinear = resize_bilinear_rgba(&src, 17, 13);
        assert_eq!(out_lanczos, src);
        assert_eq!(out_bilinear, src);
    }

    #[test]
    fn fixed_point_primitives_match_reference() {
        assert_eq!(muldiv255(255, 255), 255);
        assert_eq!(muldiv255(200, 0), 0);
        assert_eq!(muldiv255(100, 128), 50);

        assert_eq!(clip8(-100), 0);
        assert_eq!(clip8(0), 0);
        assert_eq!(clip8(1 << PRECISION), 1);
        assert_eq!(clip8((255 << PRECISION) + (1 << (PRECISION - 1))), 255);
        assert_eq!(clip8(1 << PRECISION << 8), 255);
    }

    #[test]
    fn bilinear_and_lanczos_downscale_upscale_deterministic() {
        // Exercises both serial (<32 rows) and rayon-parallel (>=32 rows) paths.
        let src = make_pattern_rgba(96, 80);

        let down_lan_1 = resize_lanczos_rgba(&src, 48, 40);
        let down_lan_2 = resize_lanczos_rgba(&src, 48, 40);
        assert_eq!(down_lan_1, down_lan_2);
        assert_eq!(down_lan_1.w, 48);
        assert_eq!(down_lan_1.h, 40);
        assert_eq!(down_lan_1.rgba.len(), 48 * 40 * 4);

        let down_bil_1 = resize_bilinear_rgba(&src, 48, 40);
        let down_bil_2 = resize_bilinear_rgba(&src, 48, 40);
        assert_eq!(down_bil_1, down_bil_2);
        assert_ne!(down_lan_1.rgba, down_bil_1.rgba);

        let up_lan = resize_lanczos_rgba(&src, 140, 120);
        let up_bil = resize_bilinear_rgba(&src, 140, 120);
        assert_eq!(up_lan.rgba.len(), 140 * 120 * 4);
        assert_eq!(up_bil.rgba.len(), 140 * 120 * 4);
        assert_ne!(up_lan.rgba, up_bil.rgba);

        // Verify C ABI output is bit-identical to Rust API.
        let mut c_out = vec![0u8; 48 * 40 * 4];
        unsafe {
            rad_rust_resize_rgba(
                src.rgba.as_ptr(),
                src.w,
                src.h,
                48,
                40,
                false,
                c_out.as_mut_ptr(),
            );
        }
        assert_eq!(c_out, down_lan_1.rgba);

        unsafe {
            rad_rust_resize_rgba(
                src.rgba.as_ptr(),
                src.w,
                src.h,
                48,
                40,
                true,
                c_out.as_mut_ptr(),
            );
        }
        assert_eq!(c_out, down_bil_1.rgba);
    }

    #[test]
    fn bilinear_solid_and_2x2_exact() {
        // Solid opaque image stays exact under both filters at any size.
        let solid = FrameRGBA {
            w: 4,
            h: 4,
            rgba: [42u8, 128, 210, 255].repeat(16),
        };
        let bil = resize_bilinear_rgba(&solid, 7, 5);
        assert_eq!(bil.rgba, [42u8, 128, 210, 255].repeat(35));
        let lan = resize_lanczos_rgba(&solid, 7, 5);
        assert_eq!(lan.rgba, [42u8, 128, 210, 255].repeat(35));

        // 2x1 -> 1x1 bilinear averages two opaque pixels: (0 + 200)/2 = 100.
        let pair = FrameRGBA {
            w: 2,
            h: 1,
            rgba: vec![0, 50, 100, 255, 200, 150, 200, 255],
        };
        let avg = resize_bilinear_rgba(&pair, 1, 1);
        assert_eq!(avg.rgba, vec![100, 100, 150, 255]);
    }

    #[test]
    fn alpha_composite_white_and_checkerboard() {
        let img = FrameRGBA {
            w: 16,
            h: 1,
            rgba: (0..16)
                .flat_map(|x| {
                    let a = if x < 8 { 0 } else { 128 };
                    [0u8, 0, 0, a]
                })
                .collect(),
        };
        let white = composite_white(&img);
        assert_eq!(&white.rgb[0..3], &[255, 255, 255]);
        // At alpha=128 over 255: (0*128 + 255*127 + 128) => muldiv255(255, 127) = 127.
        assert_eq!(&white.rgb[8 * 3..8 * 3 + 3], &[127, 127, 127]);

        let cb = composite_checkerboard(&img);
        // x=0 -> block 0 -> bg=204; x=8 -> block 1 -> bg=153.
        assert_eq!(&cb.rgb[0..3], &[204, 204, 204]);
        // (0*128 + 153*127 + 127) / 255 = (19431 + 127) / 255 = 19558 / 255 = 76.
        assert_eq!(&cb.rgb[8 * 3..8 * 3 + 3], &[76, 76, 76]);

        // Verify C ABI wrappers match Rust APIs bit-for-bit.
        let mut c_white = vec![0u8; 16 * 3];
        let mut c_cb = vec![0u8; 16 * 3];
        unsafe {
            rad_rust_composite_white(img.rgba.as_ptr(), img.w, img.h, c_white.as_mut_ptr());
            rad_rust_composite_checkerboard(img.rgba.as_ptr(), img.w, img.h, c_cb.as_mut_ptr());
        }
        assert_eq!(c_white, white.rgb);
        assert_eq!(c_cb, cb.rgb);

        let rgb_src = Frame {
            w: 16,
            h: 2,
            rgb: (0..96).map(|i| (i * 7) as u8).collect(),
        };
        let rgb_resized = resize_lanczos_rgb(&rgb_src, 8, 2);
        let mut c_rgb = vec![0u8; 8 * 2 * 3];
        unsafe {
            rad_rust_resize_lanczos_rgb(
                rgb_src.rgb.as_ptr(),
                rgb_src.w,
                rgb_src.h,
                8,
                2,
                c_rgb.as_mut_ptr(),
            );
        }
        assert_eq!(c_rgb, rgb_resized.rgb);
    }
}
