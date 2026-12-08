//! Radiance status codes and error strings matching `abi/rad_types.h`.

pub const RAD_OK: i32 = 0;
/// Geometry this instantiation does not serve.
pub const RAD_E_SHAPE: i32 = -1;
pub const RAD_E_DTYPE: i32 = -2;
/// Pointer or stride alignment the kernel requires.
pub const RAD_E_ALIGN: i32 = -3;
/// Non-contiguous where contiguity is required.
pub const RAD_E_STRIDE: i32 = -4;
/// Scratch buffer absent or too small.
pub const RAD_E_SCRATCH: i32 = -5;
pub const RAD_E_NOMEM: i32 = -6;
/// Nothing in the hierarchy resolved.
pub const RAD_E_NOKERNEL: i32 = -7;
/// Op name has no declared schema.
pub const RAD_E_NOSCHEMA: i32 = -8;
/// Params do not satisfy the op's schema.
pub const RAD_E_SCHEMA: i32 = -9;
/// Plugin ABI version mismatch.
pub const RAD_E_ABI: i32 = -10;
/// Two plugins claim the same architecture id or op schema.
pub const RAD_E_DUPLICATE: i32 = -11;
pub const RAD_E_INVAL: i32 = -12;
pub const RAD_E_IO: i32 = -13;
/// Container is not a `.rad`, or is a version we do not read.
pub const RAD_E_FORMAT: i32 = -14;
/// The device layer refused or faulted.
pub const RAD_E_DEVICE: i32 = -15;
/// Called in the wrong phase.
pub const RAD_E_STATE: i32 = -16;
pub const RAD_E_NOTFOUND: i32 = -17;
pub const RAD_E_UNSUPPORTED: i32 = -18;
/// A pool, arena or table is exhausted.
pub const RAD_E_FULL: i32 = -19;
pub const RAD_E_CANCELLED: i32 = -20;

/// Returns the static human-readable description for a Radiance status code.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_codes_and_messages() {
        let cases = [
            (RAD_OK, 0, "ok"),
            (RAD_E_SHAPE, -1, "shape this kernel does not serve"),
            (RAD_E_DTYPE, -2, "dtype this kernel does not serve"),
            (RAD_E_ALIGN, -3, "alignment the kernel requires was not met"),
            (RAD_E_STRIDE, -4, "non-contiguous operand where contiguity is required"),
            (RAD_E_SCRATCH, -5, "scratch buffer absent or too small"),
            (RAD_E_NOMEM, -6, "out of memory"),
            (RAD_E_NOKERNEL, -7, "no kernel resolved"),
            (RAD_E_NOSCHEMA, -8, "op has no declared schema"),
            (RAD_E_SCHEMA, -9, "parameters do not satisfy the op schema"),
            (RAD_E_ABI, -10, "plugin ABI version mismatch"),
            (RAD_E_DUPLICATE, -11, "duplicate registration"),
            (RAD_E_INVAL, -12, "invalid argument"),
            (RAD_E_IO, -13, "io error"),
            (RAD_E_FORMAT, -14, "container format error"),
            (RAD_E_DEVICE, -15, "device error"),
            (RAD_E_STATE, -16, "called in the wrong phase"),
            (RAD_E_NOTFOUND, -17, "not found"),
            (RAD_E_UNSUPPORTED, -18, "unsupported"),
            (RAD_E_FULL, -19, "pool or table exhausted"),
            (RAD_E_CANCELLED, -20, "cancelled"),
        ];
        for (code, expected_val, expected_msg) in cases {
            assert_eq!(code, expected_val);
            assert_eq!(rad_strerror(code), expected_msg);
        }
        assert_eq!(rad_strerror(-21), "unknown error");
        assert_eq!(rad_strerror(1), "unknown error");
    }
}
