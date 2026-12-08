//! L1-resident byte-class Aho-Corasick DFA for streaming trigger-word scanning,
//! mirroring `core/sample/word_scan.h` and `core/sample/word_scan.cpp`.

use std::ffi::CStr;
use std::os::raw::c_char;

use rad_core::{RAD_E_INVAL, RAD_OK};

/// Sentinel stream offset returned when no trigger word completed in a chunk.
pub const WORD_SCANNER_NPOS: u64 = u64::MAX;

/// Automaton state and total bytes fed so far. Plain data so speculative windows
/// can copy and restore it cheaply.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WordScannerState {
    pub s: u32,
    pub off: u64,
}

/// Compiled Aho-Corasick DFA over dense byte classes.
#[derive(Clone, Debug)]
pub struct WordScanner {
    cls: [u8; 256],
    ncls: u32,
    max_len: u32,
    next: Vec<u32>,
    out_len: Vec<u32>,
}

impl Default for WordScanner {
    fn default() -> Self {
        Self::new()
    }
}

impl WordScanner {
    /// Creates an empty scanner that never matches.
    pub fn new() -> Self {
        Self {
            cls: [0u8; 256],
            ncls: 1,
            max_len: 0,
            next: vec![0u32],
            out_len: vec![0u32],
        }
    }

    /// Compiles `words` into a flat L1-resident DFA over byte classes.
    ///
    /// Every word must be non-empty (`RAD_E_INVAL` names the first empty word).
    /// An empty word slice builds a scanner that never matches.
    pub fn build<S: AsRef<[u8]>>(&mut self, words: &[S]) -> Result<(), (i32, String)> {
        for (i, w) in words.iter().enumerate() {
            if w.as_ref().is_empty() {
                return Err((RAD_E_INVAL, format!("trigger word {i} is empty")));
            }
        }

        self.cls.fill(0);
        self.ncls = 1;
        for w in words {
            for &c in w.as_ref() {
                if self.cls[c as usize] == 0 {
                    if self.ncls == 256 {
                        return Err((
                            RAD_E_INVAL,
                            "the trigger words use more distinct bytes than a class holds"
                                .to_string(),
                        ));
                    }
                    self.cls[c as usize] = self.ncls as u8;
                    self.ncls += 1;
                }
            }
        }

        const K_UNSET: u32 = u32::MAX;
        let ncls = self.ncls as usize;
        self.next.clear();
        self.next.resize(ncls, K_UNSET);
        self.out_len.clear();
        self.out_len.push(0);
        self.max_len = 0;

        for w in words {
            let wb = w.as_ref();
            let mut s = 0usize;
            for &c in wb {
                let idx = s * ncls + self.cls[c as usize] as usize;
                if self.next[idx] == K_UNSET {
                    let new_state = self.out_len.len() as u32;
                    self.out_len.push(0);
                    self.next.resize(self.next.len() + ncls, K_UNSET);
                    self.next[idx] = new_state;
                }
                s = self.next[idx] as usize;
            }
            self.out_len[s] = wb.len() as u32;
            self.max_len = self.max_len.max(wb.len() as u32);
        }

        let n_states = self.out_len.len();
        let mut fail = vec![0u32; n_states];
        let mut queue = Vec::with_capacity(n_states);

        for c in 0..ncls {
            let e = self.next[c];
            if e == K_UNSET {
                self.next[c] = 0;
            } else {
                fail[e as usize] = 0;
                queue.push(e);
            }
        }

        let mut qi = 0;
        while qi < queue.len() {
            let s = queue[qi] as usize;
            qi += 1;
            let f = fail[s] as usize;
            if self.out_len[s] == 0 {
                self.out_len[s] = self.out_len[f];
            }
            for c in 0..ncls {
                let idx = s * ncls + c;
                let e = self.next[idx];
                let via_fail = self.next[f * ncls + c];
                if e == K_UNSET {
                    self.next[idx] = via_fail;
                } else {
                    fail[e as usize] = via_fail;
                    queue.push(e);
                }
            }
        }

        Ok(())
    }

    pub fn empty(&self) -> bool {
        self.max_len == 0
    }

    pub fn max_len(&self) -> u32 {
        self.max_len
    }

    /// Advances over `bytes`. Returns the stream offset at which the leftmost
    /// occurrence that completes within `bytes` begins, or `WORD_SCANNER_NPOS`
    /// (`u64::MAX`) when none completes.
    #[inline]
    pub fn feed(&self, st: &mut WordScannerState, bytes: &[u8]) -> u64 {
        let mut best = WORD_SCANNER_NPOS;
        let mut s = st.s;
        let mut off = st.off;
        let ncls = self.ncls as usize;

        for &b in bytes {
            s = self.next[s as usize * ncls + self.cls[b as usize] as usize];
            off += 1;
            let len = self.out_len[s as usize];
            if len != 0 {
                let start = off - len as u64;
                if start < best {
                    best = start;
                }
            }
        }

        st.s = s;
        st.off = off;
        best
    }
}

unsafe fn write_err(err_buf: *mut u8, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min(err_cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf, copy_len);
    *err_buf.add(copy_len) = 0;
}

/// Allocates a new empty [`WordScanner`] on the heap.
#[no_mangle]
pub extern "C" fn rad_rust_word_scanner_new() -> *mut WordScanner {
    Box::into_raw(Box::new(WordScanner::new()))
}

/// Frees a [`WordScanner`] allocated by [`rad_rust_word_scanner_new`].
///
/// # Safety
/// `ws` must be null or a valid pointer returned by [`rad_rust_word_scanner_new`]
/// that has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_word_scanner_free(ws: *mut WordScanner) {
    if !ws.is_null() {
        drop(Box::from_raw(ws));
    }
}

/// Compiles `n_words` words into `ws`.
///
/// If `lens` is null, each `words[i]` is treated as a NUL-terminated C string.
/// On error, writes a NUL-terminated message into `err_buf` if provided.
///
/// # Safety
/// - `ws` must be a valid pointer to [`WordScanner`].
/// - If `n_words > 0`, `words` must be valid for `n_words` pointers, and each
///   `words[i]` must be valid for `lens[i]` bytes (or NUL-terminated if `lens` is null).
/// - If `err_buf` is non-null, it must be writable for `err_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_word_scanner_build(
    ws: *mut WordScanner,
    words: *const *const u8,
    lens: *const usize,
    n_words: usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> i32 {
    if ws.is_null() || (n_words > 0 && words.is_null()) {
        write_err(err_buf, err_cap, "invalid argument");
        return RAD_E_INVAL;
    }

    let mut word_slices = Vec::with_capacity(n_words);
    for i in 0..n_words {
        let ptr = *words.add(i);
        if ptr.is_null() {
            write_err(err_buf, err_cap, "null word pointer");
            return RAD_E_INVAL;
        }
        let slice = if lens.is_null() {
            CStr::from_ptr(ptr as *const c_char).to_bytes()
        } else {
            let len = *lens.add(i);
            if len == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(ptr, len)
            }
        };
        word_slices.push(slice);
    }

    match (*ws).build(&word_slices) {
        Ok(()) => RAD_OK,
        Err((rc, msg)) => {
            write_err(err_buf, err_cap, &msg);
            rc
        }
    }
}

/// Feeds `len` bytes from `data` through `ws`, updating `st`.
///
/// # Safety
/// - `ws` and `st` must be valid pointers.
/// - If `len > 0`, `data` must be valid for `len` byte reads.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_word_scanner_feed(
    ws: *const WordScanner,
    st: *mut WordScannerState,
    data: *const u8,
    len: usize,
) -> u64 {
    if ws.is_null() || st.is_null() || (len > 0 && data.is_null()) {
        return WORD_SCANNER_NPOS;
    }
    let bytes = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(data, len)
    };
    (*ws).feed(&mut *st, bytes)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_word_scanner_max_len(ws: *const WordScanner) -> u32 {
    if ws.is_null() {
        return 0;
    }
    (*ws).max_len()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_word_scanner_empty(ws: *const WordScanner) -> bool {
    if ws.is_null() {
        return true;
    }
    (*ws).empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_call_partial_chunks_and_state_restore() {
        let mut scanner = WordScanner::new();
        scanner.build(&["<tool_call>\n"]).unwrap();
        assert!(!scanner.empty());
        assert_eq!(scanner.max_len(), 12);

        let mut st = WordScannerState::default();
        assert_eq!(scanner.feed(&mut st, b"thinking... <tool_"), WORD_SCANNER_NPOS);
        assert_eq!(st.off, 18);

        let saved = st;
        // Wrong branch: speculate, then restore.
        assert_eq!(scanner.feed(&mut st, b"nope>"), WORD_SCANNER_NPOS);
        st = saved;

        // Correct completion across small chunks: match begins at byte offset 12.
        assert_eq!(scanner.feed(&mut st, b"cal"), WORD_SCANNER_NPOS);
        assert_eq!(scanner.feed(&mut st, b"l>\n{\"x\":1}"), 12);
        assert_eq!(st.off, 31);
    }

    #[test]
    fn leftmost_earliest_and_overlapping_words() {
        let mut scanner = WordScanner::new();
        scanner.build(&["abcd", "bc", "cd"]).unwrap();

        // In "xabcd", "bc" completes first (offset 2), "abcd" completes at d (offset 1).
        // Within one fed piece, leftmost start among occurrences completing inside it is offset 1 ("abcd").
        let mut st = WordScannerState::default();
        assert_eq!(scanner.feed(&mut st, b"xabcd"), 1);

        // If split byte by byte, "bc" completes before "abcd" arrives.
        let mut st2 = WordScannerState::default();
        assert_eq!(scanner.feed(&mut st2, b"xab"), WORD_SCANNER_NPOS);
        assert_eq!(scanner.feed(&mut st2, b"c"), 2);
    }

    #[test]
    fn empty_word_error_and_empty_set() {
        let mut scanner = WordScanner::new();
        let err = scanner.build(&["abc", ""]).unwrap_err();
        assert_eq!(err.0, RAD_E_INVAL);
        assert!(err.1.contains("trigger word 1 is empty"));

        scanner.build::<&[u8]>(&[]).unwrap();
        assert!(scanner.empty());
        assert_eq!(scanner.max_len(), 0);
        let mut st = WordScannerState::default();
        assert_eq!(scanner.feed(&mut st, b"<tool_call>\n"), WORD_SCANNER_NPOS);
        assert_eq!(st.off, 12);
    }

    #[test]
    fn too_many_distinct_bytes_error() {
        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        let mut scanner = WordScanner::new();
        let err = scanner.build(&[&all_bytes[..]]).unwrap_err();
        assert_eq!(err.0, RAD_E_INVAL);
    }

    #[test]
    fn differential_against_aho_corasick_crate() {
        let patterns = ["<tool_call>\n", "<|call|>", "call:", "function"];
        let mut scanner = WordScanner::new();
        scanner.build(&patterns).unwrap();

        let ac = aho_corasick::AhoCorasick::new(patterns).unwrap();
        let inputs = [
            b"plain text with no trigger".as_slice(),
            b"prefix <tool_call>\n{\"a\":1}".as_slice(),
            b"call:foo <|call|> function".as_slice(),
            b"partial <tool_call> without newline".as_slice(),
        ];
        for input in inputs {
            let mut st = WordScannerState::default();
            let got = scanner.feed(&mut st, input);
            let want = ac
                .find_overlapping_iter(input)
                .map(|m| m.start() as u64)
                .min()
                .unwrap_or(WORD_SCANNER_NPOS);
            assert_eq!(got, want);
        }
    }

    #[test]
    fn c_abi_roundtrip() {
        unsafe {
            let ws = rad_rust_word_scanner_new();
            assert!(!ws.is_null());

            let w0 = b"<tool_call>\n";
            let w1 = b"call:";
            let ptrs = [w0.as_ptr(), w1.as_ptr()];
            let lens = [w0.len(), w1.len()];
            let mut err = [0u8; 128];

            let rc = rad_rust_word_scanner_build(
                ws,
                ptrs.as_ptr(),
                lens.as_ptr(),
                ptrs.len(),
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc, RAD_OK);
            assert!(!rad_rust_word_scanner_empty(ws));
            assert_eq!(rad_rust_word_scanner_max_len(ws), 12);

            let mut st = WordScannerState::default();
            assert_eq!(
                rad_rust_word_scanner_feed(ws, &mut st, b"hello ".as_ptr(), 6),
                WORD_SCANNER_NPOS
            );
            assert_eq!(
                rad_rust_word_scanner_feed(ws, &mut st, b"<tool_call>\n".as_ptr(), 12),
                6
            );

            // Empty word triggers error message in err_buf.
            let empty_w = b"";
            let bad_ptrs = [empty_w.as_ptr()];
            let bad_lens = [0usize];
            let rc2 = rad_rust_word_scanner_build(
                ws,
                bad_ptrs.as_ptr(),
                bad_lens.as_ptr(),
                1,
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc2, RAD_E_INVAL);
            let err_cstr = CStr::from_ptr(err.as_ptr() as *const c_char)
                .to_str()
                .unwrap();
            assert!(err_cstr.contains("empty"));

            rad_rust_word_scanner_free(ws);
        }
    }
}
