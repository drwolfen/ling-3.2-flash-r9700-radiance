//! Multimedia utilities (`rad-mm`): Kaiser-sinc audio resampler and Pillow-exact RGBA resize/compositing.
#![allow(non_camel_case_types)]

pub mod imaging;
pub mod resample;

pub use imaging::{
    composite_checkerboard, composite_white, rad_rust_composite_checkerboard,
    rad_rust_composite_white, rad_rust_resize_lanczos_rgb, rad_rust_resize_rgba,
    resize_bilinear_rgba, resize_lanczos_rgb, resize_lanczos_rgba, resize_rgba, Frame, FrameRGBA,
};
pub use resample::{
    rad_rust_resampler_flush, rad_rust_resampler_free, rad_rust_resampler_new,
    rad_rust_resampler_push, rad_rust_resampler_rates, rad_rust_resampler_reset,
    rad_rust_resampler_takes, Resampler, RATES,
};
