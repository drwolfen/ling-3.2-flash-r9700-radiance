//! Unicode normalisation (NFC / NFD / NFKC / NFKD) and NFC quick-check
//! (`unicode_norm.h` / `unicode_norm.cpp` / `tokenizer_nfc.cpp`).

use std::ffi::c_void;

use rad_core::{RAD_E_INVAL, RAD_OK};
use rad_simd::first_non_ascii;

/// Hangul syllable constants (UAX #15 algorithmic decomposition/composition).
pub const K_S_BASE: u32 = 0xAC00;
pub const K_L_BASE: u32 = 0x1100;
pub const K_V_BASE: u32 = 0x1161;
pub const K_T_BASE: u32 = 0x11A7;
pub const K_L_COUNT: u32 = 19;
pub const K_V_COUNT: u32 = 21;
pub const K_T_COUNT: u32 = 28;
pub const K_N_COUNT: u32 = K_V_COUNT * K_T_COUNT; // 588
pub const K_S_COUNT: u32 = K_L_COUNT * K_N_COUNT; // 11172

/// One codepoint's canonical/compatibility decomposition row.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DecompRow {
    pub cpt: u32,
    pub off_c: u32,
    pub len_c: u32,
    pub off_k: u32,
    pub len_k: u32,
}

/// One canonical composition pair `(a, b) -> c`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ComposeRow {
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

/// Run-length encoded Canonical Combining Class range `[first, last] -> ccc`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CccRange {
    pub first: u32,
    pub last: u32,
    pub ccc: u32,
}

/// Borrowed UCD table slices so tables are shared without duplication.
#[derive(Copy, Clone, Debug, Default)]
pub struct NormTables<'a> {
    pub decomp_pool: &'a [u32],
    pub decomp_rows: &'a [DecompRow],
    pub compose: &'a [ComposeRow],
    pub ccc: &'a [CccRange],
}

impl<'a> NormTables<'a> {
    pub const fn empty() -> Self {
        Self {
            decomp_pool: &[],
            decomp_rows: &[],
            compose: &[],
            ccc: &[],
        }
    }
}

/// Binary search `ccc` ranges for `cpt`'s canonical combining class (0 if absent).
#[inline]
pub fn unorm_ccc(ccc: &[CccRange], cpt: u32) -> u32 {
    let mut lo = 0usize;
    let mut hi = ccc.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let r = &ccc[mid];
        if cpt < r.first {
            hi = mid;
        } else if cpt > r.last {
            lo = mid + 1;
        } else {
            return r.ccc;
        }
    }
    0
}

#[inline]
fn decomp_row(rows: &[DecompRow], cpt: u32) -> Option<&DecompRow> {
    let idx = rows.binary_search_by_key(&cpt, |r| r.cpt).ok()?;
    Some(&rows[idx])
}

/// Canonical ordering: stable insertion sort of non-starters by combining class.
pub fn canonical_order(cpts: &mut [u32], ccc_table: &[CccRange]) {
    for i in 1..cpts.len() {
        let ccc_i = unorm_ccc(ccc_table, cpts[i]);
        if ccc_i == 0 {
            continue;
        }
        let mut j = i;
        while j > 0 {
            let ccc_p = unorm_ccc(ccc_table, cpts[j - 1]);
            if ccc_p == 0 || ccc_p <= ccc_i {
                break;
            }
            cpts.swap(j, j - 1);
            j -= 1;
        }
    }
}

/// Decompose `cpts` in place (`compat` selects compatibility decomposition).
pub fn unorm_decompose(tables: &NormTables<'_>, cpts: &mut Vec<u32>, compat: bool) {
    let mut out = Vec::with_capacity(cpts.len() + cpts.len() / 4);
    for &c in cpts.iter() {
        if c.wrapping_sub(K_S_BASE) < K_S_COUNT {
            let s = c - K_S_BASE;
            out.push(K_L_BASE + s / K_N_COUNT);
            out.push(K_V_BASE + (s % K_N_COUNT) / K_T_COUNT);
            let t = s % K_T_COUNT;
            if t != 0 {
                out.push(K_T_BASE + t);
            }
            continue;
        }
        let (off, len) = match decomp_row(tables.decomp_rows, c) {
            Some(r) if compat && r.len_k != 0 => (r.off_k as usize, r.len_k as usize),
            Some(r) => (r.off_c as usize, r.len_c as usize),
            None => (0, 0),
        };
        if len == 0 {
            out.push(c);
            continue;
        }
        if let Some(end) = off.checked_add(len) {
            if end <= tables.decomp_pool.len() {
                out.extend_from_slice(&tables.decomp_pool[off..end]);
                continue;
            }
        }
        out.push(c);
    }
    canonical_order(&mut out, tables.ccc);
    *cpts = out;
}

#[inline]
fn compose_pair(compose: &[ComposeRow], a: u32, b: u32) -> Option<u32> {
    if a.wrapping_sub(K_L_BASE) < K_L_COUNT && b.wrapping_sub(K_V_BASE) < K_V_COUNT {
        return Some(K_S_BASE + ((a - K_L_BASE) * K_V_COUNT + (b - K_V_BASE)) * K_T_COUNT);
    }
    if a.wrapping_sub(K_S_BASE) < K_S_COUNT
        && (a - K_S_BASE) % K_T_COUNT == 0
        && b.wrapping_sub(K_T_BASE) < K_T_COUNT
        && b != K_T_BASE
    {
        return Some(a + (b - K_T_BASE));
    }
    let idx = compose.binary_search_by(|r| (r.a, r.b).cmp(&(a, b))).ok()?;
    Some(compose[idx].c)
}

/// Canonical composition (UAX #15 D117). Input must already be in NFD/NFKD order.
pub fn unorm_compose(tables: &NormTables<'_>, cpts: &mut Vec<u32>) {
    if cpts.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(cpts.len());
    out.push(cpts[0]);
    let mut starter = 0usize;
    let mut last_ccc = unorm_ccc(tables.ccc, cpts[0]);
    let mut have_starter = last_ccc == 0;

    for &c in &cpts[1..] {
        let ccc = unorm_ccc(tables.ccc, c);
        let blocked = (last_ccc != 0 && last_ccc >= ccc) || (ccc == 0 && last_ccc != 0);
        if have_starter && !blocked {
            if let Some(composed) = compose_pair(tables.compose, out[starter], c) {
                out[starter] = composed;
                continue;
            }
        }
        out.push(c);
        if ccc == 0 {
            starter = out.len() - 1;
            have_starter = true;
        }
        last_ccc = ccc;
    }
    *cpts = out;
}

/// Decode UTF-8 byte-by-byte, turning any ill-formed byte into U+FFFD (matching C++ `unicode_cpts_from_utf8`).
fn utf8_to_cpts(input: &[u8]) -> Vec<u32> {
    let mut cpts = Vec::with_capacity(input.len());
    let n = input.len();
    let mut i = 0usize;
    while i < n {
        let b = input[i] as u32;
        if b < 0x80 {
            cpts.push(b);
            i += 1;
            continue;
        }
        let cont = |k: usize| i + k < n && (input[i + k] & 0xC0) == 0x80;
        if (0xC2..0xE0).contains(&b) && cont(1) {
            cpts.push(((b & 0x1F) << 6) | ((input[i + 1] & 0x3F) as u32));
            i += 2;
        } else if (0xE0..0xF0).contains(&b) && cont(1) && cont(2) {
            let c = ((b & 0x0F) << 12)
                | (((input[i + 1] & 0x3F) as u32) << 6)
                | ((input[i + 2] & 0x3F) as u32);
            if c < 0x800 || (0xD800..=0xDFFF).contains(&c) {
                cpts.push(0xFFFD);
                i += 1;
            } else {
                cpts.push(c);
                i += 3;
            }
        } else if (0xF0..0xF5).contains(&b) && cont(1) && cont(2) && cont(3) {
            let c = ((b & 0x07) << 18)
                | (((input[i + 1] & 0x3F) as u32) << 12)
                | (((input[i + 2] & 0x3F) as u32) << 6)
                | ((input[i + 3] & 0x3F) as u32);
            if !(0x10000..=0x10FFFF).contains(&c) {
                cpts.push(0xFFFD);
                i += 1;
            } else {
                cpts.push(c);
                i += 4;
            }
        } else {
            cpts.push(0xFFFD);
            i += 1;
        }
    }
    cpts
}

fn cpts_to_utf8(cpts: &[u32], cap_hint: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(cap_hint);
    let mut buf = [0u8; 4];
    for &c in cpts {
        let ch = char::from_u32(c).unwrap_or('\u{FFFD}');
        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
    }
    out
}

/// UTF-8 in/out normalisation. Pure ASCII skips decode/normalise/encode via `rad_simd::first_non_ascii`.
pub fn unorm_utf8(tables: &NormTables<'_>, input: &[u8], compat: bool, compose: bool) -> Vec<u8> {
    // SAFETY: `input.as_ptr()` is valid for `input.len()` bytes.
    let first = unsafe { first_non_ascii(input.as_ptr(), input.len()) };
    if first == input.len() {
        return input.to_vec();
    }
    let mut cpts = utf8_to_cpts(input);
    unorm_decompose(tables, &mut cpts, compat);
    if compose {
        unorm_compose(tables, &mut cpts);
    }
    cpts_to_utf8(&cpts, input.len())
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Class {
    Boundary,
    Keep,
    Change,
}

/// NFC quick-check tables derived from `NormTables`, skipping ASCII with SIMD and only
/// normalising stretches around non-boundary codepoints (`tokenizer_nfc.cpp`).
pub struct NfcQuick {
    not_yes: Vec<u64>,
    marked: Vec<u64>,
}

impl NfcQuick {
    const K_WORDS: usize = (0x110000 + 63) / 64;
    const K_INVALID_LEN: usize = usize::MAX;

    #[inline]
    fn set(b: &mut [u64], c: u32) {
        let idx = (c >> 6) as usize;
        if idx < b.len() {
            b[idx] |= 1u64 << (c & 63);
        }
    }

    #[inline]
    fn get(b: &[u64], c: u32) -> bool {
        let idx = (c >> 6) as usize;
        idx < b.len() && ((b[idx] >> (c & 63)) & 1) != 0
    }

    pub fn new(tables: &NormTables<'_>) -> Self {
        let mut not_yes = vec![0u64; Self::K_WORDS];
        let mut marked = vec![0u64; Self::K_WORDS];

        for r in tables.decomp_rows {
            if r.len_c == 0 {
                continue;
            }
            let mut v = vec![r.cpt];
            unorm_decompose(tables, &mut v, false);
            unorm_compose(tables, &mut v);
            if v.as_slice() != [r.cpt] {
                Self::set(&mut not_yes, r.cpt);
            }
        }
        for r in tables.compose {
            Self::set(&mut not_yes, r.b);
        }
        for c in 0x1161..=0x1175 {
            Self::set(&mut not_yes, c);
        }
        for c in 0x11A8..=0x11C2 {
            Self::set(&mut not_yes, c);
        }
        for r in tables.ccc {
            let end = r.last.min(0x10FFFF);
            for c in r.first..=end {
                Self::set(&mut marked, c);
            }
        }

        Self { not_yes, marked }
    }

    fn classify(&self, tables: &NormTables<'_>, p: &[u8]) -> (Class, usize, u32) {
        let b = p[0] as u32;
        if b < 0x80 {
            return (Class::Boundary, 1, 0);
        }
        let n = p.len();
        let cont = |k: usize| k < n && (p[k] & 0xC0) == 0x80;
        let (c, len) = if (0xC2..0xE0).contains(&b) && cont(1) {
            (((b & 0x1F) << 6) | ((p[1] & 0x3F) as u32), 2usize)
        } else if (0xE0..0xF0).contains(&b) && cont(1) && cont(2) {
            let c = ((b & 0x0F) << 12)
                | (((p[1] & 0x3F) as u32) << 6)
                | ((p[2] & 0x3F) as u32);
            if c < 0x800 || (0xD800..=0xDFFF).contains(&c) {
                return (Class::Change, 1, u32::MAX);
            }
            (c, 3usize)
        } else if (0xF0..0xF5).contains(&b) && cont(1) && cont(2) && cont(3) {
            let c = ((b & 0x07) << 18)
                | (((p[1] & 0x3F) as u32) << 12)
                | (((p[2] & 0x3F) as u32) << 6)
                | ((p[3] & 0x3F) as u32);
            if !(0x10000..=0x10FFFF).contains(&c) {
                return (Class::Change, 1, u32::MAX);
            }
            (c, 4usize)
        } else {
            return (Class::Change, 1, u32::MAX);
        };

        let _ = Self::K_INVALID_LEN;
        if Self::get(&self.not_yes, c) {
            let ccc = if Self::get(&self.marked, c) {
                unorm_ccc(tables.ccc, c)
            } else {
                0
            };
            return (Class::Change, len, ccc);
        }
        if !Self::get(&self.marked, c) {
            return (Class::Boundary, len, 0);
        }
        let ccc = unorm_ccc(tables.ccc, c);
        if ccc != 0 {
            (Class::Keep, len, ccc)
        } else {
            (Class::Boundary, len, 0)
        }
    }

    /// Normalise `text` into a new `Vec<u8>` only if changes are required.
    /// Returns `None` when `text` is already NFC and needs no allocation.
    pub fn apply_slice(&self, tables: &NormTables<'_>, text: &[u8]) -> Option<Vec<u8>> {
        let n = text.len();
        let mut out = Vec::new();
        let mut copied = 0usize;
        let mut boundary = 0usize;
        let mut last = 0u32;
        let mut i = 0usize;
        while i < n {
            // SAFETY: `text[i..]` is valid for `n - i` bytes.
            let run = unsafe { first_non_ascii(text.as_ptr().add(i), n - i) };
            if run > 0 {
                last = 0;
                boundary = i + run - 1;
                i += run;
                continue;
            }
            let (k, len, ccc) = self.classify(tables, &text[i..]);
            if k == Class::Boundary {
                last = 0;
                boundary = i;
                i += len;
                continue;
            }
            if k == Class::Keep && !(ccc != 0 && last > ccc) {
                last = ccc;
                i += len;
                continue;
            }
            let mut end = i + len;
            while end < n {
                let (k2, l2, _) = self.classify(tables, &text[end..]);
                if k2 == Class::Boundary {
                    break;
                }
                end += l2;
            }
            let start = boundary.max(copied);
            out.extend_from_slice(&text[copied..start]);
            out.extend_from_slice(&unorm_utf8(tables, &text[start..end], false, true));
            copied = end;
            boundary = end;
            last = 0;
            i = end;
        }
        if copied == 0 {
            return None;
        }
        out.extend_from_slice(&text[copied..]);
        Some(out)
    }

    /// Normalise `text` in place. Returns `false` when already NFC and untouched.
    pub fn apply(&self, tables: &NormTables<'_>, text: &mut Vec<u8>) -> bool {
        if let Some(out) = self.apply_slice(tables, text.as_slice()) {
            *text = out;
            true
        } else {
            false
        }
    }
}

// ================================================================== C ABI

/// C ABI descriptor pointing to caller-owned UCD normalisation tables.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RadNormTablesRef {
    pub decomp_pool: *const u32,
    pub decomp_pool_n: usize,
    pub decomp_rows: *const DecompRow,
    pub decomp_rows_n: usize,
    pub compose: *const ComposeRow,
    pub compose_n: usize,
    pub ccc: *const CccRange,
    pub ccc_n: usize,
}

impl RadNormTablesRef {
    /// # Safety
    /// All non-zero-length table pointers must be valid for their declared element counts.
    unsafe fn as_tables(&self) -> NormTables<'_> {
        let decomp_pool = if self.decomp_pool.is_null() || self.decomp_pool_n == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.decomp_pool, self.decomp_pool_n)
        };
        let decomp_rows = if self.decomp_rows.is_null() || self.decomp_rows_n == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.decomp_rows, self.decomp_rows_n)
        };
        let compose = if self.compose.is_null() || self.compose_n == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.compose, self.compose_n)
        };
        let ccc = if self.ccc.is_null() || self.ccc_n == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.ccc, self.ccc_n)
        };
        NormTables {
            decomp_pool,
            decomp_rows,
            compose,
            ccc,
        }
    }
}

/// Opaque C ABI handle pairing `NfcQuick` bitsets with its `RadNormTablesRef`.
pub struct NfcQuickHandle {
    tables: RadNormTablesRef,
    quick: NfcQuick,
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_unorm_ccc(
    ccc: *const CccRange,
    ccc_n: usize,
    cpt: u32,
) -> u32 {
    let slice = if ccc.is_null() || ccc_n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ccc, ccc_n)
    };
    unorm_ccc(slice, cpt)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_unorm_decompose(
    tables: *const RadNormTablesRef,
    cpts: *const u32,
    n: usize,
    compat: bool,
    out_cpts: *mut u32,
    out_cap: usize,
) -> usize {
    let tbl = if tables.is_null() {
        NormTables::empty()
    } else {
        (*tables).as_tables()
    };
    let in_slice = if cpts.is_null() || n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(cpts, n)
    };
    let mut vec = in_slice.to_vec();
    unorm_decompose(&tbl, &mut vec, compat);
    if !out_cpts.is_null() && out_cap > 0 {
        let copy_n = vec.len().min(out_cap);
        std::ptr::copy_nonoverlapping(vec.as_ptr(), out_cpts, copy_n);
    }
    vec.len()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_unorm_compose(
    tables: *const RadNormTablesRef,
    cpts: *mut u32,
    n: usize,
) -> usize {
    if cpts.is_null() || n == 0 {
        return 0;
    }
    let tbl = if tables.is_null() {
        NormTables::empty()
    } else {
        (*tables).as_tables()
    };
    let slice = std::slice::from_raw_parts_mut(cpts, n);
    let mut vec = slice.to_vec();
    unorm_compose(&tbl, &mut vec);
    let out_n = vec.len().min(n);
    std::ptr::copy_nonoverlapping(vec.as_ptr(), cpts, out_n);
    out_n
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_unorm_utf8(
    tables: *const RadNormTablesRef,
    input: *const u8,
    len: usize,
    compat: bool,
    compose: bool,
    cb: Option<unsafe extern "C" fn(*const u8, usize, *mut c_void)>,
    ctx: *mut c_void,
) -> i32 {
    if (input.is_null() && len > 0) || cb.is_none() {
        return RAD_E_INVAL;
    }
    let tbl = if tables.is_null() {
        NormTables::empty()
    } else {
        (*tables).as_tables()
    };
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(input, len)
    };
    let out = unorm_utf8(&tbl, slice, compat, compose);
    if let Some(f) = cb {
        f(out.as_ptr(), out.len(), ctx);
    }
    RAD_OK
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_nfc_quick_new(
    tables: *const RadNormTablesRef,
) -> *mut NfcQuickHandle {
    let tbl_ref = if tables.is_null() {
        RadNormTablesRef {
            decomp_pool: std::ptr::null(),
            decomp_pool_n: 0,
            decomp_rows: std::ptr::null(),
            decomp_rows_n: 0,
            compose: std::ptr::null(),
            compose_n: 0,
            ccc: std::ptr::null(),
            ccc_n: 0,
        }
    } else {
        *tables
    };
    let tbl = tbl_ref.as_tables();
    let quick = NfcQuick::new(&tbl);
    Box::into_raw(Box::new(NfcQuickHandle {
        tables: tbl_ref,
        quick,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_nfc_quick_free(q: *mut NfcQuickHandle) {
    if !q.is_null() {
        drop(Box::from_raw(q));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_nfc_quick_apply(
    q: *const NfcQuickHandle,
    input: *const u8,
    len: usize,
    cb: Option<unsafe extern "C" fn(*const u8, usize, *mut c_void)>,
    ctx: *mut c_void,
) -> i32 {
    if q.is_null() || (input.is_null() && len > 0) {
        return RAD_E_INVAL;
    }
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(input, len)
    };
    let tbl = (*q).tables.as_tables();
    if let Some(buf) = (*q).quick.apply_slice(&tbl, slice) {
        if let Some(f) = cb {
            f(buf.as_ptr(), buf.len(), ctx);
        }
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hangul_nfd_and_nfc_roundtrip() {
        let tbl = NormTables::empty();

        // U+AC00 (가) -> U+1100, U+1161
        let mut cpts = vec![0xAC00];
        unorm_decompose(&tbl, &mut cpts, false);
        assert_eq!(cpts, vec![0x1100, 0x1161]);
        unorm_compose(&tbl, &mut cpts);
        assert_eq!(cpts, vec![0xAC00]);

        // U+D7A3 (힣) -> U+1112, U+1175, U+11C2
        let mut cpts2 = vec![0xD7A3];
        unorm_decompose(&tbl, &mut cpts2, false);
        assert_eq!(cpts2, vec![0x1112, 0x1175, 0x11C2]);
        unorm_compose(&tbl, &mut cpts2);
        assert_eq!(cpts2, vec![0xD7A3]);

        // U+D55C (한) -> U+1112, U+1161, U+11AB
        let mut cpts3 = vec![0xD55C];
        unorm_decompose(&tbl, &mut cpts3, false);
        assert_eq!(cpts3, vec![0x1112, 0x1161, 0x11AB]);
        unorm_compose(&tbl, &mut cpts3);
        assert_eq!(cpts3, vec![0xD55C]);

        // Full UTF-8 Hangul NFD -> NFC via NfcQuick + SIMD ASCII skip
        let mut s = format!("{}한글{}", "ascii_prefix_0123456789_0123456789_", "\u{1100}\u{1161}\u{11A8}")
            .into_bytes();
        let q = NfcQuick::new(&tbl);
        assert!(q.apply(&tbl, &mut s));
        assert_eq!(
            std::str::from_utf8(&s).unwrap(),
            "ascii_prefix_0123456789_0123456789_한글각"
        );
        // Second pass should report unchanged (already NFC).
        assert!(!q.apply(&tbl, &mut s));
    }

    #[test]
    fn canonical_ordering_and_table_compose() {
        // Mini UCD tables covering:
        // e (0x65) + combining acute (0x0301, ccc=230) -> é (0xE9)
        // combining dot below (0x0323, ccc=220)
        // compatibility: ﬁ (0xFB01) -> "fi"
        let decomp_pool = [0x65u32, 0x0301, 0x66, 0x69];
        let decomp_rows = [
            DecompRow {
                cpt: 0x00E9,
                off_c: 0,
                len_c: 2,
                off_k: 0,
                len_k: 2,
            },
            DecompRow {
                cpt: 0xFB01,
                off_c: 0,
                len_c: 0,
                off_k: 2,
                len_k: 2,
            },
        ];
        let compose = [ComposeRow {
            a: 0x65,
            b: 0x0301,
            c: 0x00E9,
        }];
        let ccc = [
            CccRange {
                first: 0x0301,
                last: 0x0302,
                ccc: 230,
            },
            CccRange {
                first: 0x0323,
                last: 0x0323,
                ccc: 220,
            },
        ];
        let tbl = NormTables {
            decomp_pool: &decomp_pool,
            decomp_rows: &decomp_rows,
            compose: &compose,
            ccc: &ccc,
        };

        assert_eq!(unorm_ccc(tbl.ccc, 0x0323), 220);
        assert_eq!(unorm_ccc(tbl.ccc, 0x65), 0);

        // Out-of-order marks: 'e' + 0x0301 (230) + 0x0323 (220) -> reordered to 0x0323 then 0x0301.
        // Because 220 < 230, 0x0301 is NOT blocked and composes with 'e' -> é + 0x0323.
        let mut cpts = vec![0x65, 0x0301, 0x0323];
        unorm_decompose(&tbl, &mut cpts, false);
        assert_eq!(cpts, vec![0x65, 0x0323, 0x0301]);
        unorm_compose(&tbl, &mut cpts);
        assert_eq!(cpts, vec![0x00E9, 0x0323]);

        // Equal CCC mark blocks composition: 'e' + 0x0302 (230) + 0x0301 (230) stays uncomposed.
        let mut blocked_cpts = vec![0x65, 0x0302, 0x0301];
        unorm_compose(&tbl, &mut blocked_cpts);
        assert_eq!(blocked_cpts, vec![0x65, 0x0302, 0x0301]);

        // NfcQuick on long ASCII + decomposed é
        let q = NfcQuick::new(&tbl);
        let mut text = format!(
            "{}e\u{0301}_trailing_ascii_0123456789_0123456789",
            "0123456789_0123456789_0123456789_0123456789_"
        )
        .into_bytes();
        assert!(q.apply(&tbl, &mut text));
        assert_eq!(
            std::str::from_utf8(&text).unwrap(),
            "0123456789_0123456789_0123456789_0123456789_é_trailing_ascii_0123456789_0123456789"
        );
        assert!(!q.apply(&tbl, &mut text));

        // NFKD compatibility decomposition
        assert_eq!(unorm_utf8(&tbl, "ﬁ".as_bytes(), true, false), b"fi");
        assert_eq!(unorm_utf8(&tbl, "ﬁ".as_bytes(), false, false), "ﬁ".as_bytes());
    }

    #[test]
    fn norm_c_abi_roundtrip() {
        let tbl_ref = RadNormTablesRef {
            decomp_pool: std::ptr::null(),
            decomp_pool_n: 0,
            decomp_rows: std::ptr::null(),
            decomp_rows_n: 0,
            compose: std::ptr::null(),
            compose_n: 0,
            ccc: std::ptr::null(),
            ccc_n: 0,
        };
        unsafe {
            assert_eq!(rad_rust_unorm_ccc(std::ptr::null(), 0, 0x41), 0);
            let mut out = [0u32; 4];
            let inp = [0xAC00u32];
            let n = rad_rust_unorm_decompose(&tbl_ref, inp.as_ptr(), 1, false, out.as_mut_ptr(), 4);
            assert_eq!(n, 2);
            assert_eq!(&out[..2], &[0x1100, 0x1161]);
            let cn = rad_rust_unorm_compose(&tbl_ref, out.as_mut_ptr(), n);
            assert_eq!(cn, 1);
            assert_eq!(out[0], 0xAC00);

            let q = rad_rust_nfc_quick_new(&tbl_ref);
            let mut got = Vec::<u8>::new();
            unsafe extern "C" fn cap(p: *const u8, len: usize, ctx: *mut c_void) {
                let v = &mut *(ctx as *mut Vec<u8>);
                v.extend_from_slice(std::slice::from_raw_parts(p, len));
            }
            let src = "\u{1100}\u{1161}".as_bytes();
            let rc = rad_rust_nfc_quick_apply(
                q,
                src.as_ptr(),
                src.len(),
                Some(cap),
                (&mut got as *mut Vec<u8>).cast(),
            );
            assert_eq!(rc, 1);
            assert_eq!(got, "가".as_bytes());
            rad_rust_nfc_quick_free(q);
        }
    }
}
