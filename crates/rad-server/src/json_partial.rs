//! Streaming JSON completion check, UTF-8 / escape boundary scanning, and SIMD-accelerated escaping.

use core::slice;

const MAX_DEPTH: i32 = 256;
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

struct Scanner<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Scanner<'a> {
    fn new(s: &'a [u8]) -> Self {
        Self { s, i: 0 }
    }

    #[inline]
    fn ws(&mut self) {
        while self.i < self.s.len() {
            match self.s[self.i] {
                b' ' | b'\t' | b'\n' | b'\r' => self.i += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn eof(&self) -> bool {
        self.i >= self.s.len()
    }

    #[inline]
    fn peek(&self) -> u8 {
        self.s[self.i]
    }

    fn lit(&mut self, w: &[u8]) -> bool {
        if self.s.len() - self.i < w.len() {
            return false;
        }
        if &self.s[self.i..self.i + w.len()] != w {
            return false;
        }
        self.i += w.len();
        true
    }

    fn str_lit(&mut self) -> bool {
        if self.eof() || self.s[self.i] != b'"' {
            return false;
        }
        self.i += 1;
        while !self.eof() {
            let c = self.s[self.i];
            if c == b'\\' {
                if self.i + 1 >= self.s.len() {
                    return false;
                }
                if self.s[self.i + 1] == b'u' {
                    if self.i + 5 >= self.s.len() {
                        return false;
                    }
                    self.i += 6;
                } else {
                    self.i += 2;
                }
                continue;
            }
            if c == b'"' {
                self.i += 1;
                return true;
            }
            self.i += 1;
        }
        false
    }

    fn num(&mut self) -> bool {
        let start = self.i;
        if !self.eof() && self.s[self.i] == b'-' {
            self.i += 1;
        }
        let d0 = self.i;
        while !self.eof() && self.s[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.i == d0 {
            self.i = start;
            return false;
        }
        if !self.eof() && self.s[self.i] == b'.' {
            self.i += 1;
            let d1 = self.i;
            while !self.eof() && self.s[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == d1 {
                self.i = start;
                return false;
            }
        }
        if !self.eof() && (self.s[self.i] == b'e' || self.s[self.i] == b'E') {
            self.i += 1;
            if !self.eof() && (self.s[self.i] == b'+' || self.s[self.i] == b'-') {
                self.i += 1;
            }
            let d2 = self.i;
            while !self.eof() && self.s[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == d2 {
                self.i = start;
                return false;
            }
        }
        true
    }

    fn value(&mut self, depth: i32) -> bool {
        // Depth cap prevents stack overflow on pathological model outputs like "[[[[...".
        if depth > MAX_DEPTH {
            return false;
        }
        self.ws();
        if self.eof() {
            return false;
        }
        match self.peek() {
            b'"' => self.str_lit(),
            b'{' => self.obj(depth + 1),
            b'[' => self.arr(depth + 1),
            b't' => self.lit(b"true"),
            b'f' => self.lit(b"false"),
            b'n' => self.lit(b"null"),
            _ => self.num(),
        }
    }

    fn obj(&mut self, depth: i32) -> bool {
        self.i += 1; // '{'
        self.ws();
        if self.eof() {
            return false;
        }
        if self.peek() == b'}' {
            self.i += 1;
            return true;
        }
        loop {
            self.ws();
            if !self.str_lit() {
                return false;
            }
            self.ws();
            if self.eof() || self.peek() != b':' {
                return false;
            }
            self.i += 1;
            if !self.value(depth) {
                return false;
            }
            self.ws();
            if self.eof() {
                return false;
            }
            match self.peek() {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    return true;
                }
                _ => return false,
            }
        }
    }

    fn arr(&mut self, depth: i32) -> bool {
        self.i += 1; // '['
        self.ws();
        if self.eof() {
            return false;
        }
        if self.peek() == b']' {
            self.i += 1;
            return true;
        }
        loop {
            if !self.value(depth) {
                return false;
            }
            self.ws();
            if self.eof() {
                return false;
            }
            match self.peek() {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return true;
                }
                _ => return false,
            }
        }
    }
}

/// Returns `true` if `s` parses as exactly one complete JSON value with only whitespace after it.
pub fn json_complete_bytes(s: &[u8]) -> bool {
    let mut sc = Scanner::new(s);
    if !sc.value(0) {
        return false;
    }
    sc.ws();
    sc.eof()
}

/// Returns `true` if `s` parses as exactly one complete JSON value with only whitespace after it.
pub fn json_complete(s: &str) -> bool {
    json_complete_bytes(s.as_bytes())
}

/// Returns the largest `n <= s.len()` such that `s[..n]` does not split a trailing UTF-8 sequence.
/// Invalid UTF-8 bytes are left intact rather than validated.
pub fn utf8_trunc(s: &[u8]) -> usize {
    let n = s.len();
    if n == 0 {
        return 0;
    }
    let mut k = n;
    let mut back = 0usize;
    while k > 0 && back < 4 {
        let c = s[k - 1];
        if (c & 0xC0) == 0x80 {
            k -= 1;
            back += 1;
            continue;
        }
        let need = if (c & 0x80) == 0x00 {
            1
        } else if (c & 0xE0) == 0xC0 {
            2
        } else if (c & 0xF0) == 0xE0 {
            3
        } else if (c & 0xF8) == 0xF0 {
            4
        } else {
            return n;
        };
        let have = n - (k - 1);
        return if have >= need { n } else { k - 1 };
    }
    n
}

/// Returns the largest prefix length of `s` safe to emit as a streaming fragment:
/// ends on a UTF-8 code-point boundary, backs off an odd trailing backslash run,
/// and holds incomplete `\uXXXX` escapes.
pub fn json_stable_prefix(s: &[u8]) -> usize {
    let n = utf8_trunc(s);
    if n == 0 {
        return 0;
    }

    let mut bs = 0usize;
    while bs < n && s[n - 1 - bs] == b'\\' {
        bs += 1;
    }
    if bs % 2 == 1 {
        return n - 1;
    }

    let mut k = 0usize;
    while k <= 4 && n >= k + 2 {
        if s[n - 1 - k] != b'u' {
            k += 1;
            continue;
        }
        if s[n - 2 - k] != b'\\' {
            break;
        }
        let mut bs2 = 0usize;
        let mut j = n - 2 - k;
        while j > 0 && s[j - 1] == b'\\' {
            bs2 += 1;
            j -= 1;
        }
        if bs2 % 2 == 1 {
            break;
        }
        if k < 4 {
            return n - 2 - k;
        }
        break;
    }
    n
}

#[inline]
fn push_escaped_byte(out: &mut String, c: u8) {
    match c {
        b'"' => out.push_str("\\\""),
        b'\\' => out.push_str("\\\\"),
        b'\x08' => out.push_str("\\b"),
        b'\t' => out.push_str("\\t"),
        b'\n' => out.push_str("\\n"),
        b'\x0c' => out.push_str("\\f"),
        b'\r' => out.push_str("\\r"),
        _ => {
            let u = [
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX_LOWER[(c >> 4) as usize],
                HEX_LOWER[(c & 15) as usize],
            ];
            // SAFETY: `u` contains only ASCII bytes.
            out.push_str(unsafe { core::str::from_utf8_unchecked(&u) });
        }
    }
}

/// Appends the JSON-escaped content of `s` (without surrounding quotes) into `out`,
/// using `rad_simd::first_json_special` to skip runs of unescaped ASCII bytes.
pub fn json_escape_into(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let n = bytes.len();
    out.reserve(n);
    let mut run = 0usize;
    let mut p = 0usize;
    while p < n {
        // SAFETY: `bytes.as_ptr().add(p)` is valid for `n - p` bytes.
        p += unsafe { rad_simd::first_json_special(bytes.as_ptr().add(p), n - p) };
        if p >= n {
            break;
        }
        let c = bytes[p];
        if c >= 0x80 {
            // `s` is valid UTF-8, so skip the multi-byte sequence without flushing `run..p`.
            let clen = if c < 0xE0 {
                2
            } else if c < 0xF0 {
                3
            } else {
                4
            };
            p += clen.min(n - p);
            continue;
        }
        if c >= 0x20 && c != b'"' && c != b'\\' {
            p += 1;
            continue;
        }
        out.push_str(&s[run..p]);
        push_escaped_byte(out, c);
        p += 1;
        run = p;
    }
    out.push_str(&s[run..n]);
}

/// Escapes `s` for inclusion inside a JSON string literal (without surrounding quotes),
/// accelerated with `rad_simd::first_json_special`.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    json_escape_into(&mut out, s);
    out
}

/// Appends `s` to `out` as a quoted JSON string literal, validating UTF-8 byte-for-byte.
/// Returns `false` with `out` restored if `s` is not well-formed UTF-8.
pub fn json_quote_append(out: &mut String, s: &[u8]) -> bool {
    let mark = out.len();
    out.reserve(s.len() + 2);
    out.push('"');
    let mut run = 0usize;
    let mut p = 0usize;
    let n = s.len();
    while p < n {
        // SAFETY: `s.as_ptr().add(p)` is valid for `n - p` bytes.
        p += unsafe { rad_simd::first_json_special(s.as_ptr().add(p), n - p) };
        if p >= n {
            break;
        }
        let c = s[p];
        if c >= 0x80 {
            let (len, lo, hi) = if (0xC2..=0xDF).contains(&c) {
                (2usize, 0x80u8, 0xBFu8)
            } else if c == 0xE0 {
                (3, 0xA0, 0xBF)
            } else if (0xE1..=0xEC).contains(&c) {
                (3, 0x80, 0xBF)
            } else if c == 0xED {
                (3, 0x80, 0x9F)
            } else if (0xEE..=0xEF).contains(&c) {
                (3, 0x80, 0xBF)
            } else if c == 0xF0 {
                (4, 0x90, 0xBF)
            } else if (0xF1..=0xF3).contains(&c) {
                (4, 0x80, 0xBF)
            } else if c == 0xF4 {
                (4, 0x80, 0x8F)
            } else {
                (0, 0x80, 0xBF)
            };
            let mut ok = len != 0 && n - p >= len && s[p + 1] >= lo && s[p + 1] <= hi;
            let mut k = 2usize;
            while ok && k < len {
                ok = (0x80..=0xBF).contains(&s[p + k]);
                k += 1;
            }
            if !ok {
                out.truncate(mark);
                return false;
            }
            p += len;
            continue;
        }
        if c >= 0x20 && c != b'"' && c != b'\\' {
            p += 1;
            continue;
        }
        // SAFETY: `[run..p)` was validated as ASCII (< 0x80) or valid UTF-8 above.
        out.push_str(unsafe { core::str::from_utf8_unchecked(&s[run..p]) });
        push_escaped_byte(out, c);
        p += 1;
        run = p;
    }
    // SAFETY: `[run..p)` was validated as ASCII or valid UTF-8 above.
    out.push_str(unsafe { core::str::from_utf8_unchecked(&s[run..p]) });
    out.push('"');
    true
}

#[inline]
unsafe fn raw_slice<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    }
}

/// C ABI wrapper for [`json_complete_bytes`].
///
/// # Safety
/// `ptr` must be null (when `len == 0`) or readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_json_complete(ptr: *const u8, len: usize) -> bool {
    json_complete_bytes(raw_slice(ptr, len))
}

/// C ABI wrapper for [`utf8_trunc`].
///
/// # Safety
/// `ptr` must be null (when `len == 0`) or readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_utf8_trunc(ptr: *const u8, len: usize) -> usize {
    utf8_trunc(raw_slice(ptr, len))
}

/// C ABI wrapper for [`json_stable_prefix`].
///
/// # Safety
/// `ptr` must be null (when `len == 0`) or readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_json_stable_prefix(ptr: *const u8, len: usize) -> usize {
    json_stable_prefix(raw_slice(ptr, len))
}

/// C ABI wrapper for [`json_quote_append`], invoking `cb(ctx, quoted_ptr, quoted_len)` on
/// valid UTF-8 and returning `false` without invoking `cb` on invalid UTF-8.
///
/// # Safety
/// `ptr` must be null (when `len == 0`) or readable for `len` bytes; `cb` must be safe to invoke
/// synchronously.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_json_quote_append(
    ptr: *const u8,
    len: usize,
    cb: Option<extern "C" fn(*mut core::ffi::c_void, *const u8, usize)>,
    ctx: *mut core::ffi::c_void,
) -> bool {
    let mut buf = String::new();
    if !json_quote_append(&mut buf, raw_slice(ptr, len)) {
        return false;
    }
    if let Some(f) = cb {
        f(ctx, buf.as_ptr(), buf.len());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_complete_valid_and_invalid() {
        assert!(json_complete(r#"{"a": 1, "b": [true, false, null, -3.14e+2]}"#));
        assert!(json_complete("  42 \t\n "));
        assert!(json_complete(r#""hello\n\u1234\"\\""#));
        assert!(json_complete("{}"));
        assert!(json_complete("[]"));

        assert!(!json_complete(""));
        assert!(!json_complete("   "));
        assert!(!json_complete(r#"{"a": 1"#));
        assert!(!json_complete(r#"{"a": 1} {"b": 2}"#));
        assert!(!json_complete(r#""unterminated"#));
        assert!(!json_complete(r#""bad\u12""#));
        assert!(!json_complete(r#""bad\"#));
        assert!(!json_complete("1."));
        assert!(!json_complete("1e"));
        assert!(!json_complete("1e+"));
        assert!(!json_complete("tru"));
        assert!(!json_complete(r#"{"a":}"#));
        assert!(!json_complete("[1,]"));
    }

    #[test]
    fn json_complete_depth_cap() {
        // 256 nested arrays containing an empty array stays within depth <= 256.
        let ok = format!("{}[]{}", "[".repeat(255), "]".repeat(255));
        assert!(json_complete(&ok));

        // 257 nested arrays containing a scalar exceeds depth 256.
        let deep = format!("{}0{}", "[".repeat(257), "]".repeat(257));
        assert!(!json_complete(&deep));
    }

    #[test]
    fn utf8_trunc_boundaries() {
        assert_eq!(utf8_trunc(b""), 0);
        assert_eq!(utf8_trunc(b"abc"), 3);

        let s = "hi😀";
        let b = s.as_bytes();
        assert_eq!(b.len(), 6);
        assert_eq!(utf8_trunc(&b[..6]), 6);
        assert_eq!(utf8_trunc(&b[..5]), 2);
        assert_eq!(utf8_trunc(&b[..4]), 2);
        assert_eq!(utf8_trunc(&b[..3]), 2);
        assert_eq!(utf8_trunc(&b[..2]), 2);

        // 3-byte UTF-8 sequence split mid-way.
        let cjk = "a中";
        assert_eq!(utf8_trunc(&cjk.as_bytes()[..3]), 1);
        assert_eq!(utf8_trunc(&cjk.as_bytes()[..4]), 4);

        // Stray continuation byte (>4) or invalid lead byte left alone.
        assert_eq!(utf8_trunc(b"\x80\x80\x80\x80"), 4);
        assert_eq!(utf8_trunc(b"a\xff"), 2);
    }

    #[test]
    fn json_stable_prefix_escapes_and_utf8() {
        assert_eq!(json_stable_prefix(b""), 0);
        assert_eq!(json_stable_prefix(b"hello"), 5);

        // Odd trailing backslashes hold the opening escape.
        assert_eq!(json_stable_prefix(br#"abc\"#), 3);
        assert_eq!(json_stable_prefix(br#"abc\\"#), 5);
        assert_eq!(json_stable_prefix(br#"abc\\\"#), 5);

        // Incomplete \uXXXX holds until all 4 digits arrive.
        assert_eq!(json_stable_prefix(br#"x\u"#), 1);
        assert_eq!(json_stable_prefix(br#"x\u1"#), 1);
        assert_eq!(json_stable_prefix(br#"x\u12"#), 1);
        assert_eq!(json_stable_prefix(br#"x\u123"#), 1);
        assert_eq!(json_stable_prefix(br#"x\u1234"#), 7);

        // Escaped backslash before 'u' is not a unicode escape.
        assert_eq!(json_stable_prefix(br#"x\\u12"#), 6);

        // Split UTF-8 followed by no escape cuts before partial UTF-8.
        let s = "abc😀".as_bytes();
        assert_eq!(json_stable_prefix(&s[..5]), 3);
    }

    #[test]
    fn json_escape_edge_cases() {
        assert_eq!(json_escape(""), "");
        assert_eq!(json_escape("plain ascii 123"), "plain ascii 123");
        assert_eq!(
            json_escape("\"\\\x08\x0c\n\r\t\x00\x1f\x7f"),
            "\\\"\\\\\\b\\f\\n\\r\\t\\u0000\\u001f\x7f"
        );
        assert_eq!(json_escape("a😀中\n\"b\"\\c"), "a😀中\\n\\\"b\\\"\\\\c");

        // Long string crossing multiple SIMD vector widths (>= 64 bytes).
        let long = format!(
            "{}\n{}\"{}",
            "a".repeat(70),
            "b".repeat(45),
            "c".repeat(33)
        );
        let expected = format!(
            "{}\\n{}\\\"{}",
            "a".repeat(70),
            "b".repeat(45),
            "c".repeat(33)
        );
        assert_eq!(json_escape(&long), expected);
    }

    #[test]
    fn json_quote_append_validation() {
        let mut out = String::from("pre:");
        assert!(json_quote_append(&mut out, "hi\n\"😀\"".as_bytes()));
        assert_eq!(out, "pre:\"hi\\n\\\"😀\\\"\"");

        let mark = out.len();
        assert!(!json_quote_append(&mut out, b"bad\x80"));
        assert_eq!(out.len(), mark);
        assert!(!json_quote_append(&mut out, b"\xed\xa0\x80")); // UTF-16 surrogate
        assert!(!json_quote_append(&mut out, b"\xc0\xaf")); // overlong
        assert!(!json_quote_append(&mut out, b"\xf4\x90\x80\x80")); // > U+10FFFF
    }

    #[test]
    fn c_abi_json_partial_wrappers() {
        let j = br#"{"x":1}"#;
        let bad = br#"{"x":1"#;
        unsafe {
            assert!(rad_rust_json_complete(j.as_ptr(), j.len()));
            assert!(!rad_rust_json_complete(bad.as_ptr(), bad.len()));
            assert!(!rad_rust_json_complete(core::ptr::null(), 0));

            let s = "hi😀".as_bytes();
            assert_eq!(rad_rust_utf8_trunc(s.as_ptr(), 4), 2);
            let esc = br#"abc\u12"#;
            assert_eq!(rad_rust_json_stable_prefix(esc.as_ptr(), esc.len()), 3);

            extern "C" fn append_cb(ctx: *mut core::ffi::c_void, p: *const u8, n: usize) {
                let out = unsafe { &mut *(ctx as *mut String) };
                let s = unsafe { core::str::from_utf8_unchecked(slice::from_raw_parts(p, n)) };
                out.push_str(s);
            }
            let mut quoted = String::new();
            let qctx = (&mut quoted as *mut String) as *mut core::ffi::c_void;
            assert!(rad_rust_json_quote_append(b"hi\n\"".as_ptr(), 4, Some(append_cb), qctx));
            assert_eq!(quoted, "\"hi\\n\\\"\"");
            assert!(!rad_rust_json_quote_append(b"\x80".as_ptr(), 1, Some(append_cb), qctx));
            assert_eq!(quoted, "\"hi\\n\\\"\"");
        }
    }
}
