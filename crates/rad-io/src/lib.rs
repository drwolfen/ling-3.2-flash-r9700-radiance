//! rad-io crate: Direct I/O, parallel table loading, shared tmpfs tables, and machine keys.
#![allow(non_camel_case_types)]

pub mod directio;
pub mod machine_key;
pub mod table_copy;
pub mod table_share;

use std::ffi::CStr;
use std::os::raw::c_char;

/* Status codes matching abi/rad_types.h */
pub const RAD_OK: i32 = 0;
pub const RAD_E_SHAPE: i32 = -1;
pub const RAD_E_DTYPE: i32 = -2;
pub const RAD_E_ALIGN: i32 = -3;
pub const RAD_E_STRIDE: i32 = -4;
pub const RAD_E_SCRATCH: i32 = -5;
pub const RAD_E_NOMEM: i32 = -6;
pub const RAD_E_NOKERNEL: i32 = -7;
pub const RAD_E_NOSCHEMA: i32 = -8;
pub const RAD_E_SCHEMA: i32 = -9;
pub const RAD_E_ABI: i32 = -10;
pub const RAD_E_DUPLICATE: i32 = -11;
pub const RAD_E_INVAL: i32 = -12;
pub const RAD_E_IO: i32 = -13;
pub const RAD_E_FORMAT: i32 = -14;
pub const RAD_E_DEVICE: i32 = -15;
pub const RAD_E_STATE: i32 = -16;
pub const RAD_E_NOTFOUND: i32 = -17;
pub const RAD_E_UNSUPPORTED: i32 = -18;
pub const RAD_E_FULL: i32 = -19;
pub const RAD_E_CANCELLED: i32 = -20;

pub fn rad_strerror(status: i32) -> &'static str {
    match status {
        RAD_OK => "ok",
        RAD_E_SHAPE => "shape this kernel does not serve",
        RAD_E_DTYPE => "dtype this kernel does not serve",
        RAD_E_ALIGN => "alignment the kernel requires was not met",
        RAD_E_STRIDE => "non-contiguous operand where contiguity is required",
        RAD_E_SCRATCH => "scratch buffer absent or too small",
        RAD_E_NOMEM => "out of memory",
        RAD_E_NOKERNEL => "no kernel resolved",
        RAD_E_NOSCHEMA => "op has no declared schema",
        RAD_E_SCHEMA => "parameters do not satisfy the op schema",
        RAD_E_ABI => "plugin ABI version mismatch",
        RAD_E_DUPLICATE => "duplicate registration",
        RAD_E_INVAL => "invalid argument",
        RAD_E_IO => "io error",
        RAD_E_FORMAT => "container format error",
        RAD_E_DEVICE => "device error",
        RAD_E_STATE => "called in the wrong phase",
        RAD_E_NOTFOUND => "not found",
        RAD_E_UNSUPPORTED => "unsupported",
        RAD_E_FULL => "pool or table exhausted",
        RAD_E_CANCELLED => "cancelled",
        _ => "unknown error",
    }
}

pub(crate) fn humanb(bytes: i64) -> String {
    let abs = bytes.unsigned_abs();
    if abs >= (1u64 << 30) {
        format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
    } else if abs >= (1u64 << 20) {
        format!("{:.2} MiB", bytes as f64 / (1u64 << 20) as f64)
    } else if abs >= (1u64 << 10) {
        format!("{:.2} KiB", bytes as f64 / (1u64 << 10) as f64)
    } else {
        format!("{bytes} B")
    }
}

pub(crate) fn last_errno() -> i32 {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EIO)
}

#[inline]
pub(crate) unsafe fn set_errno(err: i32) {
    *libc::__errno_location() = err;
}

pub(crate) fn errno_text(err: i32) -> String {
    std::io::Error::from_raw_os_error(err).to_string()
}

pub(crate) unsafe fn cstr_opt<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok()
}

pub(crate) unsafe fn write_why(msg: &str, why: *mut c_char, cap: usize) {
    if why.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), why as *mut u8, n);
    *why.add(n) = 0;
}

pub(crate) unsafe fn write_cstr_out(msg: &str, out: *mut c_char, cap: usize) -> i32 {
    if out.is_null() || cap == 0 {
        return RAD_E_INVAL;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out as *mut u8, n);
    *out.add(n) = 0;
    if bytes.len() >= cap {
        RAD_E_INVAL
    } else {
        bytes.len() as i32
    }
}
