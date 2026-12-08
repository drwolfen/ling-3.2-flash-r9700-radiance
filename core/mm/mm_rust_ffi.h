#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void rad_rust_resize_lanczos_rgb(const uint8_t* src, int32_t iw, int32_t ih, int32_t w,
                                 int32_t h, uint8_t* out);
void rad_rust_composite_white(const uint8_t* src, int32_t w, int32_t h, uint8_t* out);
void rad_rust_composite_checkerboard(const uint8_t* src, int32_t w, int32_t h, uint8_t* out);

bool   rad_rust_resampler_takes(int32_t rate);
size_t rad_rust_resampler_rates(char* out, size_t cap);

#ifdef __cplusplus
}
#endif
