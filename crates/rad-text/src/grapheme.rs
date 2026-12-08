//! Extended grapheme clusters (UAX #29 GB3..GB13) and SentencePiece's precompiled
//! normaliser (`tokenizer_grapheme.h` / `tokenizer_grapheme.cpp`).

use rad_core::{RAD_E_FORMAT, RAD_E_INVAL, RAD_OK};

use crate::grapheme_ucd::{K_EXT_PICT, K_GCB, K_INCB};

/// A run of codepoints `[first, last]` holding one property value `v`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GbRange {
    pub first: u32,
    pub last: u32,
    pub v: u32,
}

/// Borrowed UAX #29 property range tables.
#[derive(Copy, Clone, Debug)]
pub struct GraphemeUcd<'a> {
    pub gcb: &'a [GbRange],
    pub ext_pict: &'a [GbRange],
    pub incb: &'a [GbRange],
}

pub const DEFAULT_UCD: GraphemeUcd<'static> = GraphemeUcd {
    gcb: &K_GCB,
    ext_pict: &K_EXT_PICT,
    incb: &K_INCB,
};

const GCB_CR: u32 = 1;
const GCB_LF: u32 = 2;
const GCB_CONTROL: u32 = 3;
const GCB_EXTEND: u32 = 4;
const GCB_ZWJ: u32 = 5;
const GCB_RI: u32 = 6;
const GCB_PREPEND: u32 = 7;
const GCB_SPACING_MARK: u32 = 8;
const GCB_L: u32 = 9;
const GCB_V: u32 = 10;
const GCB_T: u32 = 11;
const GCB_LV: u32 = 12;
const GCB_LVT: u32 = 13;

const INCB_LINKER: u32 = 1;
const INCB_CONSONANT: u32 = 2;
const INCB_EXTEND: u32 = 3;

#[inline]
fn lookup_range(r: &[GbRange], c: u32) -> u32 {
    let idx = r.partition_point(|x| x.last < c);
    if idx < r.len() && r[idx].first <= c {
        r[idx].v
    } else {
        0
    }
}

/// End of the extended grapheme cluster starting at `cps[i]`, using the built-in Unicode 16.0.0 UCD.
#[inline]
pub fn grapheme_end(cps: &[u32], i: usize) -> usize {
    grapheme_end_with(&DEFAULT_UCD, cps, i)
}

/// End of the extended grapheme cluster starting at `cps[i]` using custom UCD range tables.
pub fn grapheme_end_with(ucd: &GraphemeUcd<'_>, cps: &[u32], i: usize) -> usize {
    let n = cps.len();
    if i >= n {
        return n;
    }
    let gcb = |c| lookup_range(ucd.gcb, c);
    let pict = |c| lookup_range(ucd.ext_pict, c) != 0;
    let incb = |c| lookup_range(ucd.incb, c);

    let mut prev = gcb(cps[i]);
    let mut ep = pict(cps[i]);
    let mut ep_before = false;
    let mut ri: usize = if prev == GCB_RI { 1 } else { 0 };
    let mut conj: u8 = if incb(cps[i]) == INCB_CONSONANT { 1 } else { 0 };

    let mut j = i + 1;
    while j < n {
        let c = cps[j];
        let cur = gcb(c);
        let join = if prev == GCB_CR && cur == GCB_LF {
            true // GB3
        } else if prev == GCB_CONTROL || prev == GCB_CR || prev == GCB_LF {
            false // GB4
        } else if cur == GCB_CONTROL || cur == GCB_CR || cur == GCB_LF {
            false // GB5
        } else if prev == GCB_L && matches!(cur, GCB_L | GCB_V | GCB_LV | GCB_LVT) {
            true // GB6
        } else if matches!(prev, GCB_LV | GCB_V) && matches!(cur, GCB_V | GCB_T) {
            true // GB7
        } else if matches!(prev, GCB_LVT | GCB_T) && cur == GCB_T {
            true // GB8
        } else if cur == GCB_EXTEND || cur == GCB_ZWJ {
            true // GB9
        } else if cur == GCB_SPACING_MARK {
            true // GB9a
        } else if prev == GCB_PREPEND {
            true // GB9b
        } else if conj == 2 && incb(c) == INCB_CONSONANT {
            true // GB9c
        } else if prev == GCB_ZWJ && ep_before && pict(c) {
            true // GB11
        } else {
            prev == GCB_RI && cur == GCB_RI && (ri & 1) != 0 // GB12/13
        };
        if !join {
            break;
        }
        ep_before = ep;
        ep = pict(c) || (ep && cur == GCB_EXTEND);
        ri = if cur == GCB_RI { ri + 1 } else { 0 };
        match incb(c) {
            INCB_CONSONANT => conj = 1,
            INCB_LINKER if conj >= 1 => conj = 2,
            INCB_EXTEND if conj >= 1 => {}
            _ => conj = 0,
        }
        prev = cur;
        j += 1;
    }
    j
}

#[inline]
fn utf8_at(p: &[u8]) -> (u32, usize) {
    let b = p[0] as u32;
    if b < 0x80 {
        return (b, 1);
    }
    let left = p.len();
    let cont = |k: usize| k < left && (p[k] & 0xC0) == 0x80;
    if (b & 0xE0) == 0xC0 && cont(1) {
        return (((b & 0x1F) << 6) | ((p[1] & 0x3F) as u32), 2);
    }
    if (b & 0xF0) == 0xE0 && cont(1) && cont(2) {
        let cp = ((b & 0x0F) << 12) | (((p[1] & 0x3F) as u32) << 6) | ((p[2] & 0x3F) as u32);
        return (cp, 3);
    }
    if (b & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3) {
        let cp = ((b & 0x07) << 18)
            | (((p[1] & 0x3F) as u32) << 12)
            | (((p[2] & 0x3F) as u32) << 6)
            | ((p[3] & 0x3F) as u32);
        return (cp, 4);
    }
    (0xFFFD, 1)
}

#[inline]
fn b64_value(c: u8) -> i32 {
    match c {
        b'A'..=b'Z' => (c - b'A') as i32,
        b'a'..=b'z' => (c - b'a' + 26) as i32,
        b'0'..=b'9' => (c - b'0' + 52) as i32,
        b'+' => 62,
        b'/' => 63,
        _ => -1,
    }
}

/// SentencePiece's precompiled character map: a Darts double-array trie over UTF-8 source strings
/// paired with NUL-terminated replacement strings in a blob.
#[derive(Clone, Debug, Default)]
pub struct PrecompiledMap {
    trie: Vec<u32>,
    blob: Vec<u8>,
}

impl PrecompiledMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ready(&self) -> bool {
        !self.trie.is_empty()
    }

    /// Decode base64 `charsmap_b64` (`precompiled_charsmap` from `tokenizer.json`).
    pub fn load(&mut self, charsmap_b64: &str) -> Result<(), &'static str> {
        self.load_bytes(charsmap_b64.as_bytes())
    }

    /// Decode base64 byte slice `charsmap_b64`.
    pub fn load_bytes(&mut self, charsmap_b64: &[u8]) -> Result<(), &'static str> {
        self.trie.clear();
        self.blob.clear();
        let mut raw = Vec::with_capacity((charsmap_b64.len() / 4) * 3);
        let mut acc = 0u32;
        let mut bits = 0i32;
        for &ch in charsmap_b64 {
            if ch == b'=' {
                break;
            }
            let v = b64_value(ch);
            if v < 0 {
                return Err("the precompiled charsmap is not base64");
            }
            acc = (acc << 6) | (v as u32);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                raw.push(((acc >> bits) & 0xFF) as u8);
            }
        }
        if raw.len() < 4 {
            return Err("the precompiled charsmap is shorter than its header");
        }
        let tbytes = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if tbytes == 0 || tbytes % 4 != 0 || tbytes > raw.len() - 4 {
            return Err("the precompiled charsmap's trie does not fit it");
        }
        self.trie.reserve(tbytes / 4);
        for chunk in raw[4..4 + tbytes].chunks_exact(4) {
            self.trie
                .push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        self.blob.extend_from_slice(&raw[4 + tbytes..]);
        Ok(())
    }

    #[inline]
    fn offset(u: u32) -> usize {
        ((u >> 10) << ((u & (1u32 << 9)) >> 6)) as usize
    }

    #[inline]
    fn label(u: u32) -> u32 {
        u & ((1u32 << 31) | 0xFF)
    }

    #[inline]
    fn leaf(u: u32) -> bool {
        ((u >> 8) & 1) != 0
    }

    #[inline]
    fn value(u: u32) -> usize {
        (u & ((1u32 << 31) - 1)) as usize
    }

    /// Replacement of the shortest mapped prefix of `s`, or `None` when no prefix is mapped.
    pub fn transform(&self, s: &[u8]) -> Option<&[u8]> {
        if self.trie.is_empty() {
            return None;
        }
        let mut pos: usize = 0;
        let mut unit = self.trie[0];
        pos ^= Self::offset(unit);
        for &c in s {
            if c == 0 {
                break;
            }
            pos ^= c as usize;
            if pos >= self.trie.len() {
                return None;
            }
            unit = self.trie[pos];
            if Self::label(unit) != c as u32 {
                return None;
            }
            pos ^= Self::offset(unit);
            if pos >= self.trie.len() {
                return None;
            }
            if Self::leaf(unit) {
                let at = Self::value(self.trie[pos]);
                if at >= self.blob.len() {
                    return None;
                }
                let end = self.blob[at..]
                    .iter()
                    .position(|&b| b == 0)
                    .map_or(self.blob.len(), |d| at + d);
                return Some(&self.blob[at..end]);
            }
        }
        None
    }

    /// Normalise `text` matching HuggingFace's `Precompiled::normalize` (<6-byte cluster rule).
    pub fn normalize(&self, text: &[u8]) -> Vec<u8> {
        self.normalize_with(&DEFAULT_UCD, text)
    }

    /// Normalise UTF-8 string `text`.
    pub fn normalize_str(&self, text: &str) -> String {
        String::from_utf8_lossy(&self.normalize(text.as_bytes())).into_owned()
    }

    /// Normalise `text` using custom UCD grapheme tables.
    pub fn normalize_with(&self, ucd: &GraphemeUcd<'_>, text: &[u8]) -> Vec<u8> {
        let mut cps = Vec::with_capacity(text.len());
        let mut at = Vec::with_capacity(text.len() + 1);
        let mut k = 0usize;
        while k < text.len() {
            let (cp, len) = utf8_at(&text[k..]);
            cps.push(cp);
            at.push(k);
            k += len;
        }
        at.push(text.len());

        let mut out = Vec::with_capacity(text.len());
        let mut i = 0usize;
        while i < cps.len() {
            let e = grapheme_end_with(ucd, &cps, i);
            let g = &text[at[i]..at[e]];
            if g.len() < 6 {
                if let Some(rep) = self.transform(g) {
                    out.extend_from_slice(rep);
                    i = e;
                    continue;
                }
            }
            for k in i..e {
                let ch = &text[at[k]..at[k + 1]];
                if let Some(rep) = self.transform(ch) {
                    out.extend_from_slice(rep);
                } else {
                    out.extend_from_slice(ch);
                }
            }
            i = e;
        }
        out
    }
}

// ================================================================== C ABI

#[no_mangle]
pub unsafe extern "C" fn rad_rust_grapheme_end(
    cps: *const u32,
    n: usize,
    i: usize,
) -> usize {
    if cps.is_null() || i >= n {
        return n;
    }
    let slice = std::slice::from_raw_parts(cps, n);
    grapheme_end(slice, i)
}

#[no_mangle]
pub extern "C" fn rad_rust_precompiled_new() -> *mut PrecompiledMap {
    Box::into_raw(Box::new(PrecompiledMap::new()))
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_precompiled_free(pm: *mut PrecompiledMap) {
    if !pm.is_null() {
        drop(Box::from_raw(pm));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_precompiled_load(
    pm: *mut PrecompiledMap,
    b64: *const u8,
    len: usize,
) -> i32 {
    if pm.is_null() || (b64.is_null() && len > 0) {
        return RAD_E_INVAL;
    }
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(b64, len)
    };
    match (*pm).load_bytes(slice) {
        Ok(()) => RAD_OK,
        Err(_) => RAD_E_FORMAT,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_precompiled_ready(pm: *const PrecompiledMap) -> bool {
    if pm.is_null() {
        return false;
    }
    (*pm).ready()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_precompiled_normalize(
    pm: *const PrecompiledMap,
    text: *const u8,
    len: usize,
    out: *mut u8,
    out_cap: usize,
) -> usize {
    if pm.is_null() || (text.is_null() && len > 0) {
        return 0;
    }
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(text, len)
    };
    let res = (*pm).normalize(slice);
    if !out.is_null() && out_cap > 0 {
        let copy_n = res.len().min(out_cap);
        std::ptr::copy_nonoverlapping(res.as_ptr(), out, copy_n);
    }
    res.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN_CHARSMAP: &str = concat!(
        "AAQAAAAsAAAKDQAAAAAAgAYAAIDMAAIAgQ0AAAgAAICFvAIAoAUAAAQAAIC8nAIAvRACAKEFAAACAACAgTUAAA4AAAARAAAA",
        "EAAAABMAAAASAAAAFQAAABQAAAAXAAAAFgAAABkAAAAYAAAAGwAAABoAAAAdAAAAHAAAAB8AAAAeAAAAIQAAACAAAAAjAAAA",
        "IgAAACUAAAAkAAAAJwAAACYAAAApAAAAKAAAACsAAAAqAAAALQAAACwAAAAvAAAALgAAADEAAAAwAAAAMwAAADIAAAA1AAAA",
        "NAAAADcAAAA2AAAAOQAAADgAAAA7AAAAOgAAAD0AAAA8AAAAPwAAAD4AAABBAAAAQAAAAEMAAABCAAAARQAAAEQAAABHAAAA",
        "RgAAAEkAAABIAAAAQSUBAEoAAABNAAAATAAAAE8AAABOAAAAUQAAAFAAAABTAAAAUgAAAFUAAABUAAAAVwAAAFYAAABZAAAA",
        "WAAAAFsAAABaAAAAXQAAAFwAAABfAAAAXgAAAGEAAABgAAAAYwAAAGIAAABlAAAAZAAAAGcAAABmAAAAaQAAAGgAAABrAAAA",
        "agAAAG0AAABsAAAAZZgCAG4AAABxAAAAcAAAAHMAAAByAAAAdQAAAHQAAAB3AAAAdgAAAHkAAAB4AAAAewAAAHoAAAB9AAAA",
        "fAAAAH8AAAB+AAAAgQAAAIAAAACDAAAAggAAAIUAAACEAAAAhwAAAIYAAACJAAAAiAAAAIsAAACKAAAAjQAAAIwAAACPAAAA",
        "jgAAAJEAAACQAAAAkwAAAJIAAACVAAAAlAAAAJcAAACWAAAAmQAAAJgAAACbAAAAmgAAAJ0AAACcAAAAnwAAAJ4AAAChAAAA",
        "oAAAAKMAAACiAAAApQAAAKQAAACnAAAApgAAAKkAAACoAAAAqwAAAKoAAACtAAAArAAAAK8AAACuAAAAsQAAALAAAACzAAAA",
        "sgAAALUAAAC0AAAAtwAAALYAAAC5AAAAuAAAALsAAAC6AAAAvQAAALwAAAC/AAAAvgAAAMEAAADAAAAAwwAAAMIAAADFAAAA",
        "xAAAAMcAAADGAAAAyQAAAMgAAADLAAAAygAAAM0AAADMAAAAzwAAAM4AAADRAAAA0AAAANMAAADSAAAA1QAAANQAAADXAAAA",
        "1gAAANkAAADYAAAA2wAAANoAAADdAAAA3AAAAN8AAADeAAAA4QAAAOAAAADjAAAA4gAAAO9IAQDkAAAA5wAAAOYAAADpAAAA",
        "4qwBAOsAAADqAAAA7QAAAOwAAADvAAAA7gAAAPEAAADwAAAA8wAAAPIAAAD1AAAA9AAAAPcAAAD2AAAA+QAAAPgAAAD7AAAA",
        "+gAAAP0AAAD8AAAA/wAAAP4AAAAgAEEASQBhAMOpAA=="
    );

    fn split_clusters(s: &str) -> Vec<String> {
        let cps: Vec<u32> = s.chars().map(|c| c as u32).collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < cps.len() {
            let e = grapheme_end(&cps, i);
            let cluster: String = cps[i..e]
                .iter()
                .map(|&c| char::from_u32(c).unwrap())
                .collect();
            out.push(cluster);
            i = e;
        }
        out
    }

    #[test]
    fn grapheme_uax29_rules() {
        // GB3: CR+LF stays together, separate from following
        assert_eq!(split_clusters("\r\na"), vec!["\r\n", "a"]);
        // GB6/7/8: Hangul L + V + T
        assert_eq!(split_clusters("\u{1100}\u{1161}\u{11A8}x"), vec!["\u{1100}\u{1161}\u{11A8}", "x"]);
        // GB9c: Devanagari conjunct Ka + Virama + Ssa
        assert_eq!(
            split_clusters("\u{0915}\u{094D}\u{0937}x"),
            vec!["\u{0915}\u{094D}\u{0937}", "x"]
        );
        // GB11: Emoji ZWJ sequence
        assert_eq!(
            split_clusters("\u{1F469}\u{200D}\u{1F4BB}!"),
            vec!["\u{1F469}\u{200D}\u{1F4BB}", "!"]
        );
        // GB12/13: Regional indicator pairs (JP + US-first half)
        assert_eq!(
            split_clusters("\u{1F1EF}\u{1F1F5}\u{1F1FA}"),
            vec!["\u{1F1EF}\u{1F1F5}", "\u{1F1FA}"]
        );
        unsafe {
            let cps = ['\r' as u32, '\n' as u32, 'a' as u32];
            assert_eq!(rad_rust_grapheme_end(cps.as_ptr(), cps.len(), 0), 2);
            assert_eq!(rad_rust_grapheme_end(cps.as_ptr(), cps.len(), 2), 3);
        }
    }

    #[test]
    fn precompiled_map_matches_golden_cases() {
        let mut pm = PrecompiledMap::new();
        assert!(!pm.ready());
        pm.load(GOLDEN_CHARSMAP).unwrap();
        assert!(pm.ready());

        let cases: &[(&str, &str)] = &[
            ("", ""),
            ("plain ascii", "plain ascii"),
            ("A big Apple", "a big apple"),
            ("\u{FF21}\u{FF42}\u{FF43} \u{FF41}", "A\u{FF42}\u{FF43} a"),
            ("line one\nline two\n", "line one line two "),
            ("cafe\u{0301}", "caf\u{00E9}"),
            ("e\u{0301}e\u{0301}", "\u{00E9}\u{00E9}"),
            // Cluster < 6 bytes: fullwidth A (3 bytes) + acute (2 bytes) = 5 bytes -> mapped to "A"
            ("\u{FF21}\u{0301}x", "Ax"),
            ("A\u{0301}", "a"),
            ("\u{2160} \u{2160}\u{0301}", "I I"),
            // Cluster >= 6 bytes: fullwidth A (3) + diaeresis (2) + diaeresis (2) = 7 bytes -> per-char
            ("\u{FF21}\u{0308}\u{0308}", "A\u{0308}\u{0308}"),
            ("x\u{0308}\u{0308}\u{0308}\u{0308}", "x\u{0308}\u{0308}\u{0308}\u{0308}"),
        ];
        for &(inp, want) in cases {
            assert_eq!(pm.normalize_str(inp), want, "input={inp:?}");
        }
    }

    #[test]
    fn precompiled_map_rejects_invalid_and_c_abi_works() {
        let mut pm = PrecompiledMap::new();
        assert!(pm.load("not base64!").is_err());
        assert!(!pm.ready());
        assert!(pm.load("AAA=").is_err());
        assert!(!pm.ready());
        // Trie byte count past map end
        assert!(pm.load("AAEAAA==").is_err());
        assert!(!pm.ready());

        unsafe {
            let p = rad_rust_precompiled_new();
            assert!(!rad_rust_precompiled_ready(p));
            assert_eq!(rad_rust_precompiled_load(p, b"bad!".as_ptr(), 4), RAD_E_FORMAT);
            assert!(!rad_rust_precompiled_ready(p));

            assert_eq!(
                rad_rust_precompiled_load(p, GOLDEN_CHARSMAP.as_ptr(), GOLDEN_CHARSMAP.len()),
                RAD_OK
            );
            assert!(rad_rust_precompiled_ready(p));

            let inp = "\u{FF21}\u{0301}x".as_bytes();
            let mut buf = [0u8; 16];
            let n = rad_rust_precompiled_normalize(p, inp.as_ptr(), inp.len(), buf.as_mut_ptr(), buf.len());
            assert_eq!(&buf[..n], b"Ax");
            rad_rust_precompiled_free(p);
        }
    }
}
