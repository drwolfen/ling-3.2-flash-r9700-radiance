//! Per-step metadata derivation helpers mirroring `core/sched/derive.cpp`.

use std::slice;

use rad_core::{RAD_E_FULL, RAD_E_INVAL, RAD_E_STATE, RAD_OK};

/// Copies `[n_seq + 1]` cumulative sequence start indices into `out`.
pub fn seq_start_index(
    cu_seqlens: &[i32],
    n_seq: usize,
    out: &mut [i32],
) -> Result<usize, i32> {
    let n = n_seq + 1;
    if n > out.len() {
        return Err(RAD_E_FULL);
    }
    if cu_seqlens.len() < n {
        return Err(RAD_E_INVAL);
    }
    out[..n].copy_from_slice(&cu_seqlens[..n]);
    Ok(n)
}

/// Computes `[n_seq]` rolling conv-state read indices (`slot * W + (cursor % W)`, or `-1`).
pub fn conv_state_index(
    conv_slot: &[i32],
    conv_cursor: &[i32],
    conv_window: i32,
    out: &mut [i32],
) -> Result<usize, i32> {
    let n_seq = conv_slot.len();
    if n_seq > out.len() {
        return Err(RAD_E_FULL);
    }
    if conv_cursor.len() < n_seq {
        return Err(RAD_E_INVAL);
    }
    let w = if conv_window > 0 { conv_window } else { 1 };
    for i in 0..n_seq {
        let slot = conv_slot[i];
        out[i] = if slot < 0 {
            -1
        } else {
            slot * w + (conv_cursor[i] % w)
        };
    }
    Ok(n_seq)
}

fn chunk_walk(
    want_seq: bool,
    cu_seqlens: &[i32],
    positions: &[i32],
    n_seq: usize,
    state_chunk: i64,
    out: &mut [i32],
) -> Result<usize, i32> {
    if cu_seqlens.len() < n_seq + 1 {
        return Err(RAD_E_INVAL);
    }
    let c = if state_chunk > 0 { state_chunk } else { 1 };
    let cap = out.len();
    let mut k = 0usize;

    if !want_seq {
        if cap < 1 {
            return Err(RAD_E_FULL);
        }
        out[k] = 0;
        k += 1;
    }

    for i in 0..n_seq {
        let b = cu_seqlens[i] as i64;
        let e = cu_seqlens[i + 1] as i64;
        if e <= b {
            continue;
        }
        if b < 0 || (b as usize) >= positions.len() {
            return Err(RAD_E_INVAL);
        }
        let p0 = positions[b as usize] as i64;
        let next = ((p0 / c) + 1) * c;
        let mut abs = next;
        while abs < p0 + (e - b) {
            if k >= cap {
                return Err(RAD_E_FULL);
            }
            out[k] = if want_seq {
                i as i32
            } else {
                (b + (abs - p0)) as i32
            };
            k += 1;
            abs += c;
        }
        if k >= cap {
            return Err(RAD_E_FULL);
        }
        out[k] = if want_seq { i as i32 } else { e as i32 };
        k += 1;
    }

    Ok(k)
}

/// Computes `[n_chunks + 1]` linear-state chunk token boundaries (never crossing a sequence).
pub fn chunk_walk_bounds(
    cu_seqlens: &[i32],
    positions: &[i32],
    n_seq: usize,
    state_chunk: i64,
    out: &mut [i32],
) -> Result<usize, i32> {
    chunk_walk(false, cu_seqlens, positions, n_seq, state_chunk, out)
}

/// Computes `[n_chunks]` owning sequence index for each linear-state chunk.
pub fn chunk_walk_seq(
    cu_seqlens: &[i32],
    positions: &[i32],
    n_seq: usize,
    state_chunk: i64,
    out: &mut [i32],
) -> Result<usize, i32> {
    chunk_walk(true, cu_seqlens, positions, n_seq, state_chunk, out)
}

/// # Safety
/// `cu_seqlens` (`n_seq + 1` elements), `out` (`cap` elements), and `n_out` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_derive_seq_start_index(
    cu_seqlens: *const i32,
    n_seq: i64,
    out: *mut i32,
    cap: i64,
    n_out: *mut i64,
) -> i32 {
    if n_seq < 0 || cap < 0 || n_out.is_null() {
        return RAD_E_INVAL;
    }
    let n = (n_seq + 1) as usize;
    if n > cap as usize {
        return RAD_E_FULL;
    }
    if cu_seqlens.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    let src = slice::from_raw_parts(cu_seqlens, n);
    let dst = slice::from_raw_parts_mut(out, cap as usize);
    match seq_start_index(src, n_seq as usize, dst) {
        Ok(written) => {
            *n_out = written as i64;
            RAD_OK
        }
        Err(e) => e,
    }
}

/// # Safety
/// `conv_slot` (`n_seq` elements), `conv_cursor` (`n_seq` elements), `out` (`cap` elements),
/// and `n_out` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_derive_conv_state_index(
    n_seq: i64,
    conv_slot: *const i32,
    conv_cursor: *const i32,
    conv_window: i32,
    out: *mut i32,
    cap: i64,
    n_out: *mut i64,
) -> i32 {
    if n_seq < 0 || cap < 0 || n_out.is_null() {
        return RAD_E_INVAL;
    }
    if n_seq > cap {
        return RAD_E_FULL;
    }
    if conv_slot.is_null() {
        return RAD_E_STATE;
    }
    let n = n_seq as usize;
    let slots = if n == 0 {
        &[]
    } else {
        slice::from_raw_parts(conv_slot, n)
    };
    let cursors = if n == 0 {
        &[]
    } else if conv_cursor.is_null() {
        return RAD_E_INVAL;
    } else {
        slice::from_raw_parts(conv_cursor, n)
    };
    let dst = if cap == 0 {
        &mut []
    } else if out.is_null() {
        return RAD_E_INVAL;
    } else {
        slice::from_raw_parts_mut(out, cap as usize)
    };
    match conv_state_index(slots, cursors, conv_window, dst) {
        Ok(written) => {
            *n_out = written as i64;
            RAD_OK
        }
        Err(e) => e,
    }
}

unsafe fn derive_chunk_walk_c(
    want_seq: bool,
    cu_seqlens: *const i32,
    positions: *const i32,
    n_seq: i64,
    n_tok: i64,
    state_chunk: i64,
    out: *mut i32,
    cap: i64,
    n_out: *mut i64,
) -> i32 {
    if n_seq < 0 || n_tok < 0 || cap < 0 || n_out.is_null() {
        return RAD_E_INVAL;
    }
    if cu_seqlens.is_null() {
        return RAD_E_INVAL;
    }
    let cu = slice::from_raw_parts(cu_seqlens, (n_seq + 1) as usize);
    let pos = if n_tok == 0 {
        &[]
    } else if positions.is_null() {
        return RAD_E_INVAL;
    } else {
        slice::from_raw_parts(positions, n_tok as usize)
    };
    let dst = if cap == 0 {
        &mut []
    } else if out.is_null() {
        return RAD_E_INVAL;
    } else {
        slice::from_raw_parts_mut(out, cap as usize)
    };
    match chunk_walk(want_seq, cu, pos, n_seq as usize, state_chunk, dst) {
        Ok(written) => {
            *n_out = written as i64;
            RAD_OK
        }
        Err(e) => e,
    }
}

/// # Safety
/// `cu_seqlens` (`n_seq + 1` elements), `positions` (`n_tok` elements), `out` (`cap` elements),
/// and `n_out` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_derive_chunk_walk_bounds(
    cu_seqlens: *const i32,
    positions: *const i32,
    n_seq: i64,
    n_tok: i64,
    state_chunk: i64,
    out: *mut i32,
    cap: i64,
    n_out: *mut i64,
) -> i32 {
    derive_chunk_walk_c(
        false,
        cu_seqlens,
        positions,
        n_seq,
        n_tok,
        state_chunk,
        out,
        cap,
        n_out,
    )
}

/// # Safety
/// `cu_seqlens` (`n_seq + 1` elements), `positions` (`n_tok` elements), `out` (`cap` elements),
/// and `n_out` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_derive_chunk_walk_seq(
    cu_seqlens: *const i32,
    positions: *const i32,
    n_seq: i64,
    n_tok: i64,
    state_chunk: i64,
    out: *mut i32,
    cap: i64,
    n_out: *mut i64,
) -> i32 {
    derive_chunk_walk_c(
        true,
        cu_seqlens,
        positions,
        n_seq,
        n_tok,
        state_chunk,
        out,
        cap,
        n_out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seq_start_and_conv_state_indices() {
        let cu = [0, 3, 7];
        let mut out = [0i32; 3];
        assert_eq!(seq_start_index(&cu, 2, &mut out[..2]), Err(RAD_E_FULL));
        assert_eq!(seq_start_index(&cu, 2, &mut out), Ok(3));
        assert_eq!(out, [0, 3, 7]);

        let slots = [2, -1, 5];
        let cursors = [7, 3, 4];
        let mut cout = [0i32; 3];
        // W = 4 -> slot 2: 2*4 + (7%4) = 11; slot -1 -> -1; slot 5: 5*4 + (4%4) = 20
        assert_eq!(conv_state_index(&slots, &cursors, 4, &mut cout), Ok(3));
        assert_eq!(cout, [11, -1, 20]);
    }

    #[test]
    fn chunk_walk_splits_at_absolute_chunk_multiples() {
        // Seq 0: [0..5) starting at pos 2, state_chunk = 4 -> positions 2,3 | 4,5,6 -> split at tok 2
        // Seq 1: [5..5) empty -> skipped
        // Seq 2: [5..11) starting at pos 7 -> pos 7 | 8,9,10,11 | 12 -> split at tok 6, 10
        let cu = [0, 5, 5, 11];
        let positions = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut bounds = [0i32; 16];
        let mut seqs = [0i32; 16];

        let nb = chunk_walk_bounds(&cu, &positions, 3, 4, &mut bounds).unwrap();
        let ns = chunk_walk_seq(&cu, &positions, 3, 4, &mut seqs).unwrap();
        assert_eq!(nb, 6);
        assert_eq!(ns, 5);
        assert_eq!(&bounds[..nb], &[0, 2, 5, 6, 10, 11]);
        assert_eq!(&seqs[..ns], &[0, 0, 2, 2, 2]);
    }

    #[test]
    fn c_abi_derive_exports() {
        unsafe {
            let cu = [0, 5, 8];
            let positions = [2, 3, 4, 5, 6, 0, 1, 2];
            let mut out = [0i32; 8];
            let mut n_out = 0i64;

            assert_eq!(
                rad_rust_derive_seq_start_index(cu.as_ptr(), 2, out.as_mut_ptr(), 8, &mut n_out),
                RAD_OK
            );
            assert_eq!(n_out, 3);
            assert_eq!(&out[..3], &[0, 5, 8]);

            let slots = [1, 3];
            let cursors = [5, 2];
            assert_eq!(
                rad_rust_derive_conv_state_index(
                    2,
                    slots.as_ptr(),
                    cursors.as_ptr(),
                    4,
                    out.as_mut_ptr(),
                    8,
                    &mut n_out
                ),
                RAD_OK
            );
            assert_eq!(n_out, 2);
            assert_eq!(&out[..2], &[5, 14]);
            assert_eq!(
                rad_rust_derive_conv_state_index(
                    2,
                    std::ptr::null(),
                    cursors.as_ptr(),
                    4,
                    out.as_mut_ptr(),
                    8,
                    &mut n_out
                ),
                RAD_E_STATE
            );

            assert_eq!(
                rad_rust_derive_chunk_walk_bounds(
                    cu.as_ptr(),
                    positions.as_ptr(),
                    2,
                    8,
                    4,
                    out.as_mut_ptr(),
                    8,
                    &mut n_out
                ),
                RAD_OK
            );
            assert_eq!(n_out, 4);
            assert_eq!(&out[..4], &[0, 2, 5, 8]);

            assert_eq!(
                rad_rust_derive_chunk_walk_seq(
                    cu.as_ptr(),
                    positions.as_ptr(),
                    2,
                    8,
                    4,
                    out.as_mut_ptr(),
                    8,
                    &mut n_out
                ),
                RAD_OK
            );
            assert_eq!(n_out, 3);
            assert_eq!(&out[..3], &[0, 0, 1]);
        }
    }
}
