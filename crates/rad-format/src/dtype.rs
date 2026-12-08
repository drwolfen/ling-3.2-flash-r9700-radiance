//! Core dtype definitions, sizing, and f32 load/conversion helpers matching `abi/rad_types.h`
//! and `abi/rad_plugin.h`.

pub const RAD_MAX_RANK: usize = 6;

pub const RAD_DT_INVALID: u32 = 0;
pub const RAD_F32: u32 = 1;
pub const RAD_F16: u32 = 2;
pub const RAD_BF16: u32 = 3;
pub const RAD_F8E4M3: u32 = 4;
pub const RAD_F8E5M2: u32 = 5;

pub const RAD_I8: u32 = 8;
pub const RAD_U8: u32 = 9;
pub const RAD_I16: u32 = 10;
pub const RAD_I32: u32 = 11;
pub const RAD_I64: u32 = 12;
pub const RAD_U32: u32 = 13;
pub const RAD_BOOL: u32 = 14;

pub const RAD_I4: u32 = 16;
pub const RAD_I2: u32 = 17;
pub const RAD_FP4E2M1: u32 = 18;
pub const RAD_U4: u32 = 19;
pub const RAD_U2: u32 = 20;
pub const RAD_E8M0: u32 = 21;
pub const RAD_U1: u32 = 22;
pub const RAD_I3: u32 = 23;
pub const RAD_U3: u32 = 24;
pub const RAD_I5: u32 = 25;
pub const RAD_U5: u32 = 26;
pub const RAD_I6: u32 = 27;
pub const RAD_U6: u32 = 28;
pub const RAD_I7: u32 = 29;
pub const RAD_U7: u32 = 30;
pub const RAD_U9: u32 = 31;
pub const RAD_U10: u32 = 32;
pub const RAD_U11: u32 = 33;
pub const RAD_U12: u32 = 34;
pub const RAD_FP6E2M3: u32 = 35;
pub const RAD_FP6E3M2: u32 = 36;
pub const RAD_U16: u32 = 37;
pub const RAD_I4R: u32 = 38;
pub const RAD_I6R: u32 = 39;

pub const RAD_DT_PLUGIN_BASE: u32 = 256;

pub const RAD_P_INT: u32 = 1;
pub const RAD_P_STR: u32 = 2;
pub const RAD_P_RANGE: u32 = 3;
pub const RAD_P_F64: u32 = 4;
pub const RAD_KV_F64: u32 = 100;

struct RadDtRow {
    dt: u32,
    name: &'static str,
    bits: i32,
}

const RAD_DT_TABLE: &[RadDtRow] = &[
    RadDtRow { dt: RAD_F32, name: "f32", bits: 32 },
    RadDtRow { dt: RAD_F16, name: "f16", bits: 16 },
    RadDtRow { dt: RAD_BF16, name: "bf16", bits: 16 },
    RadDtRow { dt: RAD_F8E4M3, name: "fp8_e4m3", bits: 8 },
    RadDtRow { dt: RAD_F8E5M2, name: "fp8_e5m2", bits: 8 },
    RadDtRow { dt: RAD_I8, name: "i8", bits: 8 },
    RadDtRow { dt: RAD_U8, name: "u8", bits: 8 },
    RadDtRow { dt: RAD_I16, name: "i16", bits: 16 },
    RadDtRow { dt: RAD_I32, name: "i32", bits: 32 },
    RadDtRow { dt: RAD_I64, name: "i64", bits: 64 },
    RadDtRow { dt: RAD_U32, name: "u32", bits: 32 },
    RadDtRow { dt: RAD_BOOL, name: "bool", bits: 8 },
    RadDtRow { dt: RAD_I4, name: "i4", bits: 4 },
    RadDtRow { dt: RAD_I2, name: "i2", bits: 2 },
    RadDtRow { dt: RAD_FP4E2M1, name: "fp4_e2m1", bits: 4 },
    RadDtRow { dt: RAD_U4, name: "u4", bits: 4 },
    RadDtRow { dt: RAD_U2, name: "u2", bits: 2 },
    RadDtRow { dt: RAD_E8M0, name: "e8m0", bits: 8 },
    RadDtRow { dt: RAD_U1, name: "u1", bits: 1 },
    RadDtRow { dt: RAD_I3, name: "i3", bits: 3 },
    RadDtRow { dt: RAD_U3, name: "u3", bits: 3 },
    RadDtRow { dt: RAD_I5, name: "i5", bits: 5 },
    RadDtRow { dt: RAD_U5, name: "u5", bits: 5 },
    RadDtRow { dt: RAD_I6, name: "i6", bits: 6 },
    RadDtRow { dt: RAD_U6, name: "u6", bits: 6 },
    RadDtRow { dt: RAD_I7, name: "i7", bits: 7 },
    RadDtRow { dt: RAD_U7, name: "u7", bits: 7 },
    RadDtRow { dt: RAD_U9, name: "u9", bits: 9 },
    RadDtRow { dt: RAD_U10, name: "u10", bits: 10 },
    RadDtRow { dt: RAD_U11, name: "u11", bits: 11 },
    RadDtRow { dt: RAD_U12, name: "u12", bits: 12 },
    RadDtRow { dt: RAD_FP6E2M3, name: "fp6_e2m3", bits: 6 },
    RadDtRow { dt: RAD_FP6E3M2, name: "fp6_e3m2", bits: 6 },
    RadDtRow { dt: RAD_U16, name: "u16", bits: 16 },
    RadDtRow { dt: RAD_I4R, name: "i4r", bits: 8 },
    RadDtRow { dt: RAD_I6R, name: "i6r", bits: 8 },
];

/// Bits per logical element, or 0 for unknown / plugin-private dtypes.
#[inline]
pub fn rad_dtype_bits(dtype: u32) -> i32 {
    for row in RAD_DT_TABLE {
        if row.dt == dtype {
            return row.bits;
        }
    }
    0
}

/// Canonical dtype name.
#[inline]
pub fn rad_dtype_name(dtype: u32) -> &'static str {
    for row in RAD_DT_TABLE {
        if row.dt == dtype {
            return row.name;
        }
    }
    if dtype >= RAD_DT_PLUGIN_BASE {
        "plugin-private"
    } else {
        "invalid"
    }
}

/// Byte size of `n` elements rounded up, or 0 if `dtype` is unknown / plugin-private.
/// Returns `-1` on signed multiplication/addition overflow.
#[inline]
pub fn rad_dtype_bytes(dtype: u32, n: i64) -> i64 {
    let bits = rad_dtype_bits(dtype);
    if bits == 0 || n < 0 {
        return 0;
    }
    let total_bits = match (bits as i64).checked_mul(n) {
        Some(v) => v,
        None => return -1,
    };
    match total_bits.checked_add(7) {
        Some(v) => v / 8,
        None => -1,
    }
}

/// Decodes IEEE-754 half precision (`f16`) to `f32`.
#[inline]
pub fn rad_f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) >> 15) << 31;
    let e = ((h as u32) >> 10) & 0x1f;
    let mut m = (h as u32) & 0x3ff;
    let u = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut sh = 0u32;
            while (m & 0x400) == 0 {
                m <<= 1;
                sh += 1;
            }
            m &= 0x3ff;
            s | ((127 - 15 - sh + 1) << 23) | (m << 13)
        }
    } else if e == 0x1f {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e - 15 + 127) << 23) | (m << 13)
    };
    f32::from_bits(u)
}

/// Decodes bfloat16 (`bf16`) to `f32`.
#[inline]
pub fn rad_bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Decodes OCP FP8 E4M3 (`e4m3fn`, `S1111111` NaN, no infinity) to `f32`.
#[inline]
pub fn rad_fp8e4m3_to_f32(b: u8) -> f32 {
    let s = ((b as u32) >> 7) << 31;
    let e = ((b as u32) >> 3) & 0xf;
    let mut m = (b as u32) & 0x7;
    let u = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut sh = 0u32;
            while (m & 0x8) == 0 {
                m <<= 1;
                sh += 1;
            }
            m &= 0x7;
            s | ((127 - 6 - sh) << 23) | (m << 20)
        }
    } else if e == 0xf && m == 0x7 {
        s | 0x7fc0_0000
    } else {
        s | ((e - 7 + 127) << 23) | (m << 20)
    };
    f32::from_bits(u)
}

/// Decodes FP8 E5M2 to `f32`.
#[inline]
pub fn rad_fp8e5m2_to_f32(b: u8) -> f32 {
    rad_f16_to_f32((b as u16) << 8)
}

/// Decodes OCP FP4 E2M1 nibble to `f32`.
#[inline]
pub fn rad_fp4e2m1_to_f32(nib: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nib & 7) as usize];
    if (nib & 8) != 0 { -v } else { v }
}

/// Decodes OCP FP6 (`ebits == 2` -> E2M3, `ebits == 3` -> E3M2) to `f32`.
#[inline]
pub fn rad_fp6_to_f32(c: u8, ebits: i32) -> f32 {
    let mbits = 5 - ebits;
    let bias = if ebits == 2 { 1 } else { 3 };
    let e = ((c as i32) >> mbits) & ((1 << ebits) - 1);
    let m = (c as i32) & ((1 << mbits) - 1);
    let frac = (m as f32) / ((1 << mbits) as f32);
    let pow2 = if e >= bias {
        (1 << (e - bias)) as f32
    } else {
        1.0f32 / ((1 << (bias - e)) as f32)
    };
    let mag = if e == 0 {
        frac / ((1 << (bias - 1)) as f32)
    } else {
        (1.0 + frac) * pow2
    };
    if (c & 0x20) != 0 { -mag } else { mag }
}

/// Decodes OCP E8M0 biased exponent to `f32`.
#[inline]
pub fn rad_e8m0_to_f32(e: u8) -> f32 {
    let u = if e == 0xff {
        0x7fc0_0000u32
    } else if e == 0 {
        0x0040_0000u32
    } else {
        (e as u32) << 23
    };
    f32::from_bits(u)
}

/// Loads `bits`-wide packed value at element index `i` (LSB-first bit stream within a row).
#[inline]
pub fn rad_load_bits(row: &[u8], bits: usize, i: usize) -> u32 {
    let o = i * bits;
    let byte = o >> 3;
    let sh = o & 7;
    let mut w = row[byte] as u32;
    if sh + bits > 8 {
        w |= (row[byte + 1] as u32) << 8;
    }
    if sh + bits > 16 {
        w |= (row[byte + 2] as u32) << 16;
    }
    (w >> sh) & ((1u32 << bits) - 1)
}

/// Returns `(bit_width, is_signed)` for packed integer dtypes, or `(0, false)` otherwise.
#[inline]
pub fn rad_dtype_packed_int(dtype: u32) -> (usize, bool) {
    match dtype {
        RAD_I2 | RAD_I3 | RAD_I4 | RAD_I5 | RAD_I6 | RAD_I7 => {
            (rad_dtype_bits(dtype) as usize, true)
        }
        RAD_U1 | RAD_U2 | RAD_U3 | RAD_U4 | RAD_U5 | RAD_U6 | RAD_U7 | RAD_U9 | RAD_U10
        | RAD_U11 | RAD_U12 => (rad_dtype_bits(dtype) as usize, false),
        _ => (0, false),
    }
}

#[inline]
fn read_u16_le(row: &[u8], i: usize) -> u16 {
    let off = i * 2;
    u16::from_le_bytes([row[off], row[off + 1]])
}

#[inline]
fn read_i16_le(row: &[u8], i: usize) -> i16 {
    let off = i * 2;
    i16::from_le_bytes([row[off], row[off + 1]])
}

#[inline]
fn read_u32_le(row: &[u8], i: usize) -> u32 {
    let off = i * 4;
    u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]])
}

#[inline]
fn read_i32_le(row: &[u8], i: usize) -> i32 {
    let off = i * 4;
    i32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]])
}

#[inline]
fn read_i64_le(row: &[u8], i: usize) -> i64 {
    let off = i * 8;
    i64::from_le_bytes([
        row[off],
        row[off + 1],
        row[off + 2],
        row[off + 3],
        row[off + 4],
        row[off + 5],
        row[off + 6],
        row[off + 7],
    ])
}

/// Loads element `i` from a row-major little-endian plane row as `f32`.
#[inline]
pub fn rad_load_f32(row: &[u8], dtype: u32, i: usize) -> f32 {
    let (pb, is_signed) = rad_dtype_packed_int(dtype);
    if pb != 0 {
        let c = rad_load_bits(row, pb, i);
        if is_signed {
            let half = 1u32 << (pb - 1);
            return ((c ^ half) as i32 - half as i32) as f32;
        }
        return c as f32;
    }
    match dtype {
        RAD_FP4E2M1 => rad_fp4e2m1_to_f32(rad_load_bits(row, 4, i) as u8),
        RAD_FP6E2M3 => rad_fp6_to_f32(rad_load_bits(row, 6, i) as u8, 2),
        RAD_FP6E3M2 => rad_fp6_to_f32(rad_load_bits(row, 6, i) as u8, 3),
        RAD_E8M0 => rad_e8m0_to_f32(row[i]),
        RAD_U16 => read_u16_le(row, i) as f32,
        RAD_F32 => f32::from_bits(read_u32_le(row, i)),
        RAD_F16 => rad_f16_to_f32(read_u16_le(row, i)),
        RAD_BF16 => rad_bf16_to_f32(read_u16_le(row, i)),
        RAD_F8E4M3 => rad_fp8e4m3_to_f32(row[i]),
        RAD_F8E5M2 => rad_fp8e5m2_to_f32(row[i]),
        RAD_I8 | RAD_I4R | RAD_I6R => {
            if dtype == RAD_I8 {
                (row[i] as i8) as f32
            } else {
                row[i] as f32
            }
        }
        RAD_U8 => row[i] as f32,
        RAD_I16 => read_i16_le(row, i) as f32,
        RAD_I32 => read_i32_le(row, i) as f32,
        RAD_U32 => read_u32_le(row, i) as f32,
        RAD_I64 => read_i64_le(row, i) as f32,
        RAD_BOOL => {
            if row[i] != 0 {
                1.0
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}
