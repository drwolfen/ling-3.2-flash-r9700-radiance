/* imaging.cpp -- PIL's Lanczos resize and alpha paste (imaging.h). The constants and the order of
 * every operation are Pillow's (src/libImaging/Resample.c, Convert.c, Paste.c). */
#include "mm/imaging.h"
#include "mm/mm_rust_ffi.h"
#include "rad_rust_ffi.h"

namespace rad {
namespace mm {


static void resize_rgba(const FrameRGBA& src, int32_t w, int32_t h, bool bilinear, FrameRGBA* out);

void resize_lanczos_rgba(const FrameRGBA& src, int32_t w, int32_t h, FrameRGBA* out) {
    resize_rgba(src, w, h, false, out);
}

void resize_bilinear_rgba(const FrameRGBA& src, int32_t w, int32_t h, FrameRGBA* out) {
    resize_rgba(src, w, h, true, out);
}

static void resize_rgba(const FrameRGBA& src, int32_t w, int32_t h, bool bilinear, FrameRGBA* out) {
    const int iw = src.w, ih = src.h;
    /* Image.resize returns a copy at the same size. The premultiplied round trip below is not
     * lossless where alpha is below 255. */
    if (w == iw && h == ih) {
        *out = src;
        return;
    }
    out->w = w;
    out->h = h;
    out->rgba.resize((size_t)w * (size_t)h * 4);
    rad_rust_resize_rgba(src.rgba.data(), iw, ih, w, h, bilinear, out->rgba.data());
}

void resize_lanczos_rgb(const Frame& src, int32_t w, int32_t h, Frame* out) {
    out->w = w;
    out->h = h;
    out->rgb.resize((size_t)w * (size_t)h * 3);
    rad_rust_resize_lanczos_rgb(src.rgb.data(), src.w, src.h, w, h, out->rgb.data());
}

void composite_white(const FrameRGBA& src, Frame* out) {
    out->w = src.w;
    out->h = src.h;
    out->rgb.resize((size_t)src.w * (size_t)src.h * 3);
    rad_rust_composite_white(src.rgba.data(), src.w, src.h, out->rgb.data());
}

void composite_checkerboard(const FrameRGBA& src, Frame* out) {
    out->w = src.w;
    out->h = src.h;
    out->rgb.resize((size_t)src.w * (size_t)src.h * 3);
    rad_rust_composite_checkerboard(src.rgba.data(), src.w, src.h, out->rgb.data());
}

}  /* namespace mm */
}  /* namespace rad */
