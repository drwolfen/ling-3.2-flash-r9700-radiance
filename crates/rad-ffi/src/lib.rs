//! C ABI bridge exporting `librad_rust.a`.
#![allow(non_camel_case_types)]

pub use rad_core;
pub use rad_simd;
pub use rad_io;
pub use rad_format;
pub use rad_text;
pub use rad_sample;
pub use rad_sched;
pub use rad_mem;
pub use rad_place;
pub use rad_server;
pub use rad_mm;
pub use rad_kld;
pub use rad_diag;
pub use rad_tools;
pub use rad_tools::rad_schemas::rad_rust_schemas_main;

#[no_mangle]
pub extern "C" fn rad_rust_abi_version() -> u32 {
    200
}
