//! Incremental sentence and clause splitter for streaming TTS/text pipelines.

use core::ffi::c_void;
use core::slice;

/// Splitting granularity for [`TextSplitter`] and [`take_text_units`].
#[repr(i32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TextSplit {
    /// No cutting: the entire input is emitted as a single unit on finish.
    None = 0,
    /// Cut after `.`, `!`, `?` and their CJK, Devanagari, and Arabic equivalents.
    Sentence = 1,
    /// Also cut after `,`, `;` and their full-width and Arabic equivalents.
    Clause = 2,
}

impl TextSplit {
    #[inline]
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::None,
            2 => Self::Clause,
            _ => Self::Sentence,
        }
    }
}

const K_ABBREV: &[&[u8]] = &[
    b"mr.", b"mrs.", b"ms.", b"dr.", b"prof.", b"sr.", b"jr.", b"st.", b"mt.", b"vs.", b"etc.",
    b"e.g.", b"i.e.", b"inc.", b"ltd.", b"co.", b"no.", b"fig.", b"approx.", b"dept.", b"est.",
];

/// Decodes the UTF-8 code point at `i` and its byte length; malformed bytes yield 1 byte.
#[inline]
fn cp_at(s: &[u8], i: usize) -> (u32, usize) {
    let c = s[i];
    if c < 0x80 {
        return (c as u32, 1);
    }
    let cont = |k: usize| i + k < s.len() && (s[i + k] & 0xC0) == 0x80;
    if (c & 0xE0) == 0xC0 && cont(1) {
        let cp = (((c & 0x1F) as u32) << 6) | ((s[i + 1] & 0x3F) as u32);
        return (cp, 2);
    }
    if (c & 0xF0) == 0xE0 && cont(1) && cont(2) {
        let cp = (((c & 0x0F) as u32) << 12)
            | (((s[i + 1] & 0x3F) as u32) << 6)
            | ((s[i + 2] & 0x3F) as u32);
        return (cp, 3);
    }
    if (c & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3) {
        let cp = (((c & 0x07) as u32) << 18)
            | (((s[i + 1] & 0x3F) as u32) << 12)
            | (((s[i + 2] & 0x3F) as u32) << 6)
            | ((s[i + 3] & 0x3F) as u32);
        return (cp, 4);
    }
    (c as u32, 1)
}

#[inline]
fn ends_sentence(c: u32) -> bool {
    matches!(
        c,
        0x002E // '.'
        | 0x0021 // '!'
        | 0x003F // '?'
        | 0x3002 // '。'
        | 0xFF01 // '！'
        | 0xFF1F // '？'
        | 0xFF0E // '．'
        | 0x2026 // '…'
        | 0x0964 // '।'
        | 0x0965 // '॥'
        | 0x061F // '؟'
    )
}

#[inline]
fn ends_clause(c: u32) -> bool {
    matches!(
        c,
        0x002C // ','
        | 0x003B // ';'
        | 0xFF0C // '，'
        | 0xFF1B // '；'
        | 0x060C // '،'
        | 0x061B // '؛'
    )
}

#[inline]
fn closes(c: u32) -> bool {
    matches!(
        c,
        0x0029 // ')'
        | 0x005D // ']'
        | 0x007D // '}'
        | 0x0022 // '"'
        | 0x0027 // '\''
        | 0x201D // '”'
        | 0x2019 // '’'
        | 0x00BB // '»'
        | 0x300D // '」'
        | 0x300F // '』'
        | 0xFF09 // '）'
        | 0x3011 // '】'
        | 0x300B // '》'
        | 0x3009 // '〉'
        | 0x3015 // '〕'
        | 0xFF3D // '］'
        | 0xFF5D // '｝'
    )
}

#[inline]
fn space_cp(c: u32) -> bool {
    matches!(c, 0x20 | 0x09 | 0x0A | 0x0D | 0x0C | 0x0B | 0x00A0 | 0x3000)
}

#[inline]
fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C | 0x0B)
}

fn no_stop(mut word: &[u8]) -> bool {
    while let Some(&first) = word.first() {
        if matches!(first, b'(' | b'"' | b'\'' | b'[') {
            word = &word[1..];
        } else {
            break;
        }
    }
    let low: Vec<u8> = word.iter().map(|b| b.to_ascii_lowercase()).collect();
    if K_ABBREV.iter().any(|&a| low.as_slice() == a) {
        return true;
    }
    // Initials such as "J." or "J.R.": pairs of ASCII letter + '.'.
    if word.len() >= 2 && word.len() % 2 == 0 && word[0].is_ascii_uppercase() {
        let mut initials = true;
        let mut k = 0usize;
        while k < word.len() {
            if !(word[k].is_ascii_alphabetic() && word[k + 1] == b'.') {
                initials = false;
                break;
            }
            k += 2;
        }
        if initials {
            return true;
        }
    }
    false
}

fn trim_slice(s: &[u8], mut a: usize, mut b: usize) -> &[u8] {
    while a < b {
        let (c, n) = cp_at(s, a);
        if !space_cp(c) {
            break;
        }
        a += n;
    }
    while b > a && is_c_space(s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

fn says_something(u: &[u8]) -> bool {
    let mut i = 0usize;
    while i < u.len() {
        let (c, n) = cp_at(u, i);
        i += n;
        if space_cp(c) || ends_sentence(c) || ends_clause(c) || closes(c) {
            continue;
        }
        if c < 0x80 && (c as u8).is_ascii_punctuation() {
            continue;
        }
        return true;
    }
    false
}

fn scan_units<'a>(s: &'a [u8], mode: TextSplit, is_final: bool) -> (Vec<&'a [u8]>, usize) {
    let mut out = Vec::new();
    let mut start = 0usize;

    if mode != TextSplit::None {
        let mut i = 0usize;
        while i < s.len() {
            let (c, n) = cp_at(s, i);
            let term = ends_sentence(c) || (mode == TextSplit::Clause && ends_clause(c));
            if !term {
                i += n;
                continue;
            }
            let mut j = i + n;
            while j < s.len() {
                let (d, m) = cp_at(s, j);
                if !(ends_sentence(d) || ends_clause(d) || closes(d)) {
                    break;
                }
                j += m;
            }
            if j == s.len() {
                if !is_final {
                    break;
                }
                i = j;
                continue;
            }
            let (next, _) = cp_at(s, j);
            let ascii = c < 0x80;
            let mut boundary = if ascii { space_cp(next) } else { true };
            if boundary && c == b'.' as u32 {
                let mut w = i;
                while w > start && !is_c_space(s[w - 1]) {
                    w -= 1;
                }
                boundary = !no_stop(&s[w..=i]);
            }
            if !boundary {
                i = j;
                continue;
            }
            let trimmed = trim_slice(s, start, j);
            if says_something(trimmed) {
                out.push(trimmed);
            }
            while j < s.len() {
                let (sp, k) = cp_at(s, j);
                if !space_cp(sp) {
                    break;
                }
                j += k;
            }
            start = j;
            i = j;
        }
    }

    if is_final {
        let trimmed = trim_slice(s, start, s.len());
        if says_something(trimmed) {
            out.push(trimmed);
        }
        (out, s.len())
    } else {
        (out, start)
    }
}

/// Extracts all complete trimmed units from the front of `pending`, leaving the remainder.
/// When `is_final` is `true`, flushes the trailing unit as well and clears `pending`.
pub fn take_text_units(pending: &mut String, mode: TextSplit, is_final: bool) -> Vec<String> {
    let (units, consumed) = scan_units(pending.as_bytes(), mode, is_final);
    let out: Vec<String> = units
        .into_iter()
        .map(|u| String::from_utf8_lossy(u).into_owned())
        .collect();
    if consumed >= pending.len() {
        pending.clear();
    } else if consumed > 0 {
        pending.drain(..consumed);
    }
    out
}

/// Incremental text splitter holding pending bytes across streaming chunks.
pub struct TextSplitter {
    pending: Vec<u8>,
    mode: TextSplit,
}

impl TextSplitter {
    /// Creates a new `TextSplitter` with the given split mode.
    pub fn new(mode: TextSplit) -> Self {
        Self {
            pending: Vec::new(),
            mode,
        }
    }

    #[inline]
    pub fn mode(&self) -> TextSplit {
        self.mode
    }

    #[inline]
    pub fn set_mode(&mut self, mode: TextSplit) {
        self.mode = mode;
    }

    #[inline]
    pub fn pending_bytes(&self) -> &[u8] {
        &self.pending
    }

    #[inline]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn clear(&mut self) {
        self.pending.clear();
    }

    /// Appends `chunk` and returns all newly completed units (without flushing the tail).
    pub fn push(&mut self, chunk: &str) -> Vec<String> {
        self.push_bytes(chunk.as_bytes(), false)
            .into_iter()
            .map(|u| String::from_utf8_lossy(&u).into_owned())
            .collect()
    }

    /// Appends `chunk` (when `is_final` is `true`, flushes the remaining text too).
    pub fn push_with_final(&mut self, chunk: &str, is_final: bool) -> Vec<String> {
        self.push_bytes(chunk.as_bytes(), is_final)
            .into_iter()
            .map(|u| String::from_utf8_lossy(&u).into_owned())
            .collect()
    }

    /// Flushes any remaining pending text as the final unit.
    pub fn finish(&mut self) -> Vec<String> {
        self.push_with_final("", true)
    }

    /// Byte-oriented incremental push used by both the Rust API and C ABI.
    pub fn push_bytes(&mut self, chunk: &[u8], is_final: bool) -> Vec<Vec<u8>> {
        if !chunk.is_empty() {
            self.pending.extend_from_slice(chunk);
        }
        let (units, consumed) = scan_units(&self.pending, self.mode, is_final);
        let out: Vec<Vec<u8>> = units.into_iter().map(|u| u.to_vec()).collect();
        if consumed >= self.pending.len() {
            self.pending.clear();
        } else if consumed > 0 {
            self.pending.drain(..consumed);
        }
        out
    }
}

/// Allocates a new [`TextSplitter`] for C ABI callers.
#[no_mangle]
pub extern "C" fn rad_rust_text_splitter_new(mode: i32) -> *mut TextSplitter {
    Box::into_raw(Box::new(TextSplitter::new(TextSplit::from_i32(mode))))
}

/// Frees a [`TextSplitter`] allocated by [`rad_rust_text_splitter_new`].
///
/// # Safety
/// `s` must be null or a valid pointer from `rad_rust_text_splitter_new`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_text_splitter_free(s: *mut TextSplitter) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

/// Clears pending text and sets `mode` on a [`TextSplitter`].
///
/// # Safety
/// `s` must be null or a valid mutable pointer to `TextSplitter`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_text_splitter_reset(s: *mut TextSplitter, mode: i32) {
    if let Some(sp) = s.as_mut() {
        sp.clear();
        sp.set_mode(TextSplit::from_i32(mode));
    }
}

/// Returns the number of buffered pending bytes in `s`.
///
/// # Safety
/// `s` must be null or a valid pointer to `TextSplitter`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_text_splitter_pending_len(s: *const TextSplitter) -> usize {
    match s.as_ref() {
        Some(sp) => sp.pending_len(),
        None => 0,
    }
}

/// Feeds `len` bytes from `ptr` into `s`, invoking `cb(ctx, unit_ptr, unit_len)` for each
/// completed unit, and returns the number of emitted units.
///
/// # Safety
/// `s` must be a valid `TextSplitter` pointer; `ptr` must be readable for `len` bytes when
/// `len > 0`; `cb` must be safe to invoke synchronously with each unit slice.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_text_splitter_push(
    s: *mut TextSplitter,
    ptr: *const u8,
    len: usize,
    is_final: bool,
    cb: Option<extern "C" fn(*mut c_void, *const u8, usize)>,
    ctx: *mut c_void,
) -> usize {
    let Some(sp) = s.as_mut() else {
        return 0;
    };
    let chunk = if ptr.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    };
    let units = sp.push_bytes(chunk, is_final);
    if let Some(f) = cb {
        for u in &units {
            f(ctx, u.as_ptr(), u.len());
        }
    }
    units.len()
}

/// Scans `ptr[..len]` without persistent splitter state, invoking `cb(ctx, unit_ptr, unit_len)`
/// for each completed unit, and returns the number of leading bytes consumed.
///
/// # Safety
/// `ptr` must be null (when `len == 0`) or readable for `len` bytes; `cb` must be safe to invoke
/// synchronously with each unit slice.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_text_split_take(
    ptr: *const u8,
    len: usize,
    mode: i32,
    is_final: bool,
    cb: Option<extern "C" fn(*mut c_void, *const u8, usize)>,
    ctx: *mut c_void,
) -> usize {
    let input = if ptr.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    };
    let (units, consumed) = scan_units(input, TextSplit::from_i32(mode), is_final);
    if let Some(f) = cb {
        for u in units {
            f(ctx, u.as_ptr(), u.len());
        }
    }
    consumed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_splitting_english_and_abbreviations() {
        let mut sp = TextSplitter::new(TextSplit::Sentence);
        assert!(sp.push("Hello Dr. ").is_empty());
        assert_eq!(sp.push("Smith. How "), vec!["Hello Dr. Smith."]);
        let u = sp.push("are you?! Great");
        assert_eq!(u, vec!["How are you?!"]);
        assert_eq!(sp.finish(), vec!["Great"]);
    }

    #[test]
    fn all_abbreviations_and_initials_suppressed() {
        let abbrevs = [
            "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "St.", "Mt.", "Vs.", "Etc.",
            "E.g.", "I.e.", "Inc.", "Ltd.", "Co.", "No.", "Fig.", "Approx.", "Dept.", "Est.",
        ];
        for a in abbrevs {
            let mut s = format!("See {a} next.");
            let units = take_text_units(&mut s, TextSplit::Sentence, true);
            assert_eq!(units, vec![format!("See {a} next.")], "failed on {a}");
        }

        let mut init = String::from("Ask J.R. Ewing today. Done");
        assert_eq!(
            take_text_units(&mut init, TextSplit::Sentence, true),
            vec!["Ask J.R. Ewing today.", "Done"]
        );

        let mut quoted_abbr = String::from("(e.g. apples). Next");
        assert_eq!(
            take_text_units(&mut quoted_abbr, TextSplit::Sentence, true),
            vec!["(e.g. apples).", "Next"]
        );
    }

    #[test]
    fn numbers_and_closing_quotes_brackets() {
        let mut s = String::from("Pi is 3.14 and \"Hello world.” Next (wait!) ok.");
        let units = take_text_units(&mut s, TextSplit::Sentence, true);
        assert_eq!(
            units,
            vec!["Pi is 3.14 and \"Hello world.”", "Next (wait!)", "ok."]
        );
    }

    #[test]
    fn cjk_devanagari_arabic_and_clause_mode() {
        // CJK needs no trailing whitespace after sentence punctuation; closing brackets stay attached.
        let mut cjk = String::from("你好。世界！再见。」下一个");
        assert_eq!(
            take_text_units(&mut cjk, TextSplit::Sentence, true),
            vec!["你好。", "世界！", "再见。」", "下一个"]
        );

        // Devanagari danda and double danda.
        let mut hi = String::from("नमस्ते।आप कैसे हैं॥ठीक");
        assert_eq!(
            take_text_units(&mut hi, TextSplit::Sentence, true),
            vec!["नमस्ते।", "आप कैसे हैं॥", "ठीक"]
        );

        // Arabic question mark, comma, semicolon.
        let mut ar = String::from("مرحبا،كيف حالك؟جيد؛شكرا");
        assert_eq!(
            take_text_units(&mut ar, TextSplit::Clause, true),
            vec!["مرحبا،", "كيف حالك؟", "جيد؛", "شكرا"]
        );

        // Punctuation-only units are dropped.
        let mut punct = String::from("... !!! Hello.");
        assert_eq!(
            take_text_units(&mut punct, TextSplit::Sentence, true),
            vec!["Hello."]
        );
    }

    #[test]
    fn none_mode_and_c_abi() {
        extern "C" fn collect(ctx: *mut c_void, ptr: *const u8, len: usize) {
            let vec = unsafe { &mut *(ctx as *mut Vec<String>) };
            let slice = unsafe { slice::from_raw_parts(ptr, len) };
            vec.push(String::from_utf8_lossy(slice).into_owned());
        }

        let mut none = String::from("One. Two! Three?");
        assert!(take_text_units(&mut none, TextSplit::None, false).is_empty());
        assert_eq!(
            take_text_units(&mut none, TextSplit::None, true),
            vec!["One. Two! Three?"]
        );

        unsafe {
            let sp = rad_rust_text_splitter_new(TextSplit::Clause as i32);
            let mut got: Vec<String> = Vec::new();
            let ctx = (&mut got as *mut Vec<String>) as *mut c_void;
            let p1 = b"First, second";
            let n1 = rad_rust_text_splitter_push(
                sp,
                p1.as_ptr(),
                p1.len(),
                false,
                Some(collect),
                ctx,
            );
            assert_eq!(n1, 1);
            assert!(rad_rust_text_splitter_pending_len(sp) > 0);
            let n2 = rad_rust_text_splitter_push(
                sp,
                core::ptr::null(),
                0,
                true,
                Some(collect),
                ctx,
            );
            assert_eq!(n2, 1);
            assert_eq!(rad_rust_text_splitter_pending_len(sp), 0);
            assert_eq!(got, vec!["First,", "second"]);
            rad_rust_text_splitter_reset(sp, TextSplit::Sentence as i32);
            rad_rust_text_splitter_free(sp);

            let mut stateless: Vec<String> = Vec::new();
            let sctx = (&mut stateless as *mut Vec<String>) as *mut c_void;
            let raw = b"Hello world. How are";
            let consumed = rad_rust_text_split_take(
                raw.as_ptr(),
                raw.len(),
                TextSplit::Sentence as i32,
                false,
                Some(collect),
                sctx,
            );
            assert_eq!(stateless, vec!["Hello world."]);
            assert_eq!(&raw[consumed..], b"How are");
        }
    }
}
