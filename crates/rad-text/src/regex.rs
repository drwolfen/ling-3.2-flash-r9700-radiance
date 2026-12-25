//! Pre-tokeniser Oniguruma-subset regex compiler and DFA matcher
//! (`tokenizer_regex.h` / `tokenizer_regex.cpp`).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void, CStr};
use std::sync::OnceLock;

use rad_core::{RAD_E_UNSUPPORTED, RAD_OK};
use rad_simd::first_non_ascii;

const K_MAX_CP: u32 = 0x10_FFFF;
const K_MAX_PARSE_DEPTH: i32 = 128;
const K_MAX_NFA_STATES: usize = 200_000;
const K_MAX_DFA_STATES: usize = 20_000;
const K_ASCII_ROWS_MAX: usize = 512;
const K_MATCH: u32 = 0x8000_0000;

/// `[begin, end)` in bytes. Matches `rad::TokSpan` layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RadRustTokSpan {
    pub begin: u32,
    pub end: u32,
}

/// SplitDelimiterBehavior matching `TokSplitBehavior`.
pub const TOK_SPLIT_REMOVED: i32 = 0;
pub const TOK_SPLIT_ISOLATED: i32 = 1;
pub const TOK_SPLIT_MERGED_PREV: i32 = 2;
pub const TOK_SPLIT_MERGED_NEXT: i32 = 3;
pub const TOK_SPLIT_CONTIGUOUS: i32 = 4;

// ================================================================== UCD FFI & tables

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RadRustTokGcRun {
    pub first: u32,
    pub gc: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RadRustTokCpRange {
    pub first: u32,
    pub last: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RadRustTokScript {
    pub name: *const c_char,
    pub ranges: *const RadRustTokCpRange,
    pub n: usize,
}

#[repr(C)]
pub struct RadRustTokUcdRef {
    pub gc_runs: *const RadRustTokGcRun,
    pub gc_runs_n: usize,
    pub white_space: *const RadRustTokCpRange,
    pub white_space_n: usize,
    pub digit: *const RadRustTokCpRange,
    pub digit_n: usize,
    pub word: *const RadRustTokCpRange,
    pub word_n: usize,
    pub word_class: *const RadRustTokCpRange,
    pub word_class_n: usize,
    pub scripts: *const RadRustTokScript,
    pub scripts_n: usize,
    pub case_orbits: *const u32,
    pub case_orbits_n: usize,
    pub case_multi: *const u32,
    pub case_multi_n: usize,
}

type CpSet = Vec<(u32, u32)>;

fn set_normalize(s: &mut CpSet) {
    s.sort_unstable();
    let mut out: CpSet = Vec::with_capacity(s.len());
    for &(first, last) in s.iter() {
        if let Some(back) = out.last_mut() {
            if first <= back.1 + 1 {
                if last > back.1 {
                    back.1 = last;
                }
                continue;
            }
        }
        out.push((first, last));
    }
    *s = out;
}

fn set_union(a: &[(u32, u32)], b: &[(u32, u32)]) -> CpSet {
    let mut r = Vec::with_capacity(a.len() + b.len());
    r.extend_from_slice(a);
    r.extend_from_slice(b);
    set_normalize(&mut r);
    r
}

fn set_complement(a: &[(u32, u32)]) -> CpSet {
    let mut r = Vec::new();
    let mut next = 0u32;
    for &(first, last) in a {
        if first > next {
            r.push((next, first - 1));
        }
        next = last + 1;
    }
    if next <= K_MAX_CP {
        r.push((next, K_MAX_CP));
    }
    r
}

fn set_intersect(a: &[(u32, u32)], b: &[(u32, u32)]) -> CpSet {
    let mut r = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo <= hi {
            r.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    r
}

fn set_has(s: &[(u32, u32)], c: u32) -> bool {
    let idx = s.partition_point(|r| r.0 <= c);
    idx > 0 && c <= s[idx - 1].1
}

fn set_from_ranges(r: &[(u32, u32)]) -> CpSet {
    let mut s = r.to_vec();
    set_normalize(&mut s);
    s
}

const K_GC_COUNT: usize = 30;

// General category bit indices matching ucd::Gc enum order.
mod gc {
    pub const LU: u32 = 0;
    pub const LL: u32 = 1;
    pub const LT: u32 = 2;
    pub const LM: u32 = 3;
    pub const LO: u32 = 4;
    pub const MN: u32 = 5;
    pub const MC: u32 = 6;
    pub const ME: u32 = 7;
    pub const ND: u32 = 8;
    pub const NL: u32 = 9;
    pub const NO: u32 = 10;
    pub const PC: u32 = 11;
    pub const PD: u32 = 12;
    pub const PS: u32 = 13;
    pub const PE: u32 = 14;
    pub const PI: u32 = 15;
    pub const PF: u32 = 16;
    pub const PO: u32 = 17;
    pub const SM: u32 = 18;
    pub const SC: u32 = 19;
    pub const SK: u32 = 20;
    pub const SO: u32 = 21;
    pub const ZS: u32 = 22;
    pub const ZL: u32 = 23;
    pub const ZP: u32 = 24;
    pub const CC: u32 = 25;
    pub const CF: u32 = 26;
    pub const CS: u32 = 27;
    pub const CO: u32 = 28;
    pub const CN: u32 = 29;
}

const fn bit(g: u32) -> u32 {
    1u32 << g
}

const K_L: u32 = bit(gc::LU) | bit(gc::LL) | bit(gc::LT) | bit(gc::LM) | bit(gc::LO);
const K_M: u32 = bit(gc::MN) | bit(gc::MC) | bit(gc::ME);
const K_N: u32 = bit(gc::ND) | bit(gc::NL) | bit(gc::NO);
const K_P: u32 = bit(gc::PC)
    | bit(gc::PD)
    | bit(gc::PS)
    | bit(gc::PE)
    | bit(gc::PI)
    | bit(gc::PF)
    | bit(gc::PO);
const K_S: u32 = bit(gc::SM) | bit(gc::SC) | bit(gc::SK) | bit(gc::SO);
const K_Z: u32 = bit(gc::ZS) | bit(gc::ZL) | bit(gc::ZP);
const K_C: u32 = bit(gc::CC) | bit(gc::CF) | bit(gc::CS) | bit(gc::CO) | bit(gc::CN);

const K_GC_NAMES: &[(&str, u32)] = &[
    ("l", K_L),
    ("letter", K_L),
    ("lu", bit(gc::LU)),
    ("uppercaseletter", bit(gc::LU)),
    ("ll", bit(gc::LL)),
    ("lowercaseletter", bit(gc::LL)),
    ("lt", bit(gc::LT)),
    ("titlecaseletter", bit(gc::LT)),
    ("lm", bit(gc::LM)),
    ("modifierletter", bit(gc::LM)),
    ("lo", bit(gc::LO)),
    ("otherletter", bit(gc::LO)),
    ("m", K_M),
    ("mark", K_M),
    ("combiningmark", K_M),
    ("mn", bit(gc::MN)),
    ("nonspacingmark", bit(gc::MN)),
    ("mc", bit(gc::MC)),
    ("spacingmark", bit(gc::MC)),
    ("me", bit(gc::ME)),
    ("enclosingmark", bit(gc::ME)),
    ("n", K_N),
    ("number", K_N),
    ("nd", bit(gc::ND)),
    ("decimalnumber", bit(gc::ND)),
    ("digit", bit(gc::ND)),
    ("nl", bit(gc::NL)),
    ("letternumber", bit(gc::NL)),
    ("no", bit(gc::NO)),
    ("othernumber", bit(gc::NO)),
    ("p", K_P),
    ("punctuation", K_P),
    ("punct", K_P),
    ("pc", bit(gc::PC)),
    ("connectorpunctuation", bit(gc::PC)),
    ("pd", bit(gc::PD)),
    ("dashpunctuation", bit(gc::PD)),
    ("ps", bit(gc::PS)),
    ("openpunctuation", bit(gc::PS)),
    ("pe", bit(gc::PE)),
    ("closepunctuation", bit(gc::PE)),
    ("pi", bit(gc::PI)),
    ("initialpunctuation", bit(gc::PI)),
    ("pf", bit(gc::PF)),
    ("finalpunctuation", bit(gc::PF)),
    ("po", bit(gc::PO)),
    ("otherpunctuation", bit(gc::PO)),
    ("s", K_S),
    ("symbol", K_S),
    ("sm", bit(gc::SM)),
    ("mathsymbol", bit(gc::SM)),
    ("sc", bit(gc::SC)),
    ("currencysymbol", bit(gc::SC)),
    ("sk", bit(gc::SK)),
    ("modifiersymbol", bit(gc::SK)),
    ("so", bit(gc::SO)),
    ("othersymbol", bit(gc::SO)),
    ("z", K_Z),
    ("separator", K_Z),
    ("zs", bit(gc::ZS)),
    ("spaceseparator", bit(gc::ZS)),
    ("zl", bit(gc::ZL)),
    ("lineseparator", bit(gc::ZL)),
    ("zp", bit(gc::ZP)),
    ("paragraphseparator", bit(gc::ZP)),
    ("c", K_C),
    ("other", K_C),
    ("cc", bit(gc::CC)),
    ("control", bit(gc::CC)),
    ("cntrl", bit(gc::CC)),
    ("cf", bit(gc::CF)),
    ("format", bit(gc::CF)),
    ("cs", bit(gc::CS)),
    ("surrogate", bit(gc::CS)),
    ("co", bit(gc::CO)),
    ("privateuse", bit(gc::CO)),
    ("cn", bit(gc::CN)),
    ("unassigned", bit(gc::CN)),
];

fn prop_key(raw: &str) -> String {
    let mut k = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b == b' ' || b == b'_' || b == b'-' {
            continue;
        }
        k.push((if b.is_ascii_uppercase() { b - b'A' + b'a' } else { b }) as char);
    }
    k
}

/// Owned Unicode property tables used by the regex compiler.
#[derive(Clone, Debug)]
pub struct TokUcd {
    gc_sets: Vec<CpSet>,
    white_space: CpSet,
    digit: CpSet,
    word: CpSet,
    word_class: CpSet,
    hex: CpSet,
    scripts: Vec<(String, CpSet)>,
    orbits: Vec<Vec<u32>>,
    case_multi: CpSet,
}

impl TokUcd {
    /// Builds `TokUcd` from raw slices (for pure-Rust unit tests).
    pub fn from_parts(
        gc_runs: &[(u32, u32)],
        white_space: &[(u32, u32)],
        digit: &[(u32, u32)],
        word: &[(u32, u32)],
        word_class: &[(u32, u32)],
        scripts: &[(&str, &[(u32, u32)])],
        orbits: &[&[u32]],
        case_multi: &[u32],
    ) -> Self {
        let mut gc_sets = vec![CpSet::new(); K_GC_COUNT];
        for i in 0..gc_runs.len() {
            let first = gc_runs[i].0;
            let last = if i + 1 < gc_runs.len() {
                gc_runs[i + 1].0 - 1
            } else {
                K_MAX_CP
            };
            let g = gc_runs[i].1 as usize;
            if g < K_GC_COUNT {
                gc_sets[g].push((first, last));
            }
        }
        for s in &mut gc_sets {
            set_normalize(s);
        }
        let mut multi: CpSet = case_multi.iter().map(|&c| (c, c)).collect();
        set_normalize(&mut multi);
        Self {
            gc_sets,
            white_space: set_from_ranges(white_space),
            digit: set_from_ranges(digit),
            word: set_from_ranges(word),
            word_class: set_from_ranges(word_class),
            hex: vec![(b'0' as u32, b'9' as u32), (b'A' as u32, b'F' as u32), (b'a' as u32, b'f' as u32)],
            scripts: scripts
                .iter()
                .map(|&(name, r)| (prop_key(name), set_from_ranges(r)))
                .collect(),
            orbits: orbits.iter().map(|o| o.to_vec()).collect(),
            case_multi: multi,
        }
    }

    /// # Safety
    /// All pointers inside `r` must be valid for the respective counts.
    unsafe fn from_ffi(r: &RadRustTokUcdRef) -> Self {
        let gc_runs = if r.gc_runs.is_null() || r.gc_runs_n == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(r.gc_runs, r.gc_runs_n)
        };
        let mut gc_sets = vec![CpSet::new(); K_GC_COUNT];
        for i in 0..gc_runs.len() {
            let first = gc_runs[i].first;
            let last = if i + 1 < gc_runs.len() {
                gc_runs[i + 1].first - 1
            } else {
                K_MAX_CP
            };
            let g = gc_runs[i].gc as usize;
            if g < K_GC_COUNT {
                gc_sets[g].push((first, last));
            }
        }
        for s in &mut gc_sets {
            set_normalize(s);
        }

        let to_set = |ptr: *const RadRustTokCpRange, n: usize| -> CpSet {
            if ptr.is_null() || n == 0 {
                return CpSet::new();
            }
            let slice = std::slice::from_raw_parts(ptr, n);
            let mut s: CpSet = slice.iter().map(|x| (x.first, x.last)).collect();
            set_normalize(&mut s);
            s
        };

        let scripts_slice = if r.scripts.is_null() || r.scripts_n == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(r.scripts, r.scripts_n)
        };
        let mut scripts = Vec::with_capacity(scripts_slice.len());
        for sc in scripts_slice {
            let name = if sc.name.is_null() {
                String::new()
            } else {
                prop_key(&CStr::from_ptr(sc.name).to_string_lossy())
            };
            scripts.push((name, to_set(sc.ranges, sc.n)));
        }

        let orbits_slice = if r.case_orbits.is_null() || r.case_orbits_n == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(r.case_orbits, r.case_orbits_n)
        };
        let mut orbits = Vec::new();
        let mut i = 0usize;
        while i < orbits_slice.len() {
            let n = orbits_slice[i] as usize;
            i += 1;
            let end = (i + n).min(orbits_slice.len());
            orbits.push(orbits_slice[i..end].to_vec());
            i = end;
        }

        let multi_slice = if r.case_multi.is_null() || r.case_multi_n == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(r.case_multi, r.case_multi_n)
        };
        let mut case_multi: CpSet = multi_slice.iter().map(|&c| (c, c)).collect();
        set_normalize(&mut case_multi);

        Self {
            gc_sets,
            white_space: to_set(r.white_space, r.white_space_n),
            digit: to_set(r.digit, r.digit_n),
            word: to_set(r.word, r.word_n),
            word_class: to_set(r.word_class, r.word_class_n),
            hex: vec![
                (b'0' as u32, b'9' as u32),
                (b'A' as u32, b'F' as u32),
                (b'a' as u32, b'f' as u32),
            ],
            scripts,
            orbits,
            case_multi,
        }
    }

    fn gc_mask_set(&self, mask: u32) -> CpSet {
        let mut s = CpSet::new();
        for g in 0..K_GC_COUNT {
            if (mask & (1u32 << g)) != 0 {
                s.extend_from_slice(&self.gc_sets[g]);
            }
        }
        set_normalize(&mut s);
        s
    }

    fn case_close(&self, s: &[(u32, u32)]) -> CpSet {
        let mut add = CpSet::new();
        for o in &self.orbits {
            if o.iter().any(|&m| set_has(s, m)) {
                for &m in o {
                    add.push((m, m));
                }
            }
        }
        if add.is_empty() {
            s.to_vec()
        } else {
            set_union(s, &add)
        }
    }

    fn property_set(&self, name: &str) -> Option<CpSet> {
        let k = prop_key(name);
        for &(gn, mask) in K_GC_NAMES {
            if k == gn {
                return Some(self.gc_mask_set(mask));
            }
        }
        for (sn, sset) in &self.scripts {
            if k == *sn {
                return Some(sset.clone());
            }
        }
        None
    }
}

static GLOBAL_UCD: OnceLock<TokUcd> = OnceLock::new();

// ================================================================== Parser

#[repr(u8)]
#[derive(Copy, Clone, Eq, PartialEq)]
enum AssertKind {
    LineStart = 0,
    LineEnd = 1,
    TextStart = 2,
    TextEnd = 3,
    WordB = 4,
    NotWordB = 5,
    Ahead = 6,
    AheadNot = 7,
    Behind = 8,
    BehindNot = 9,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum NodeKind {
    Empty,
    Set,
    Cat,
    Alt,
    Rep,
    Assert,
}

#[derive(Clone)]
struct Node {
    kind: NodeKind,
    assert_kind: AssertKind,
    greedy: bool,
    min: i32,
    max: i32,
    set: i32,
    kids: Vec<usize>,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            kind: NodeKind::Empty,
            assert_kind: AssertKind::LineStart,
            greedy: true,
            min: 0,
            max: 0,
            set: -1,
            kids: Vec::new(),
        }
    }
}

#[derive(Copy, Clone, Default)]
struct Flags {
    i: bool,
    m: bool,
    x: bool,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum EscKind {
    Char,
    Set,
    Assert,
}

struct Esc {
    kind: EscKind,
    ch: u32,
    set: CpSet,
    assert_kind: AssertKind,
    prop: bool,
}

impl Default for Esc {
    fn default() -> Self {
        Self {
            kind: EscKind::Char,
            ch: 0,
            set: CpSet::new(),
            assert_kind: AssertKind::LineStart,
            prop: false,
        }
    }
}

struct Parser<'a> {
    pat: &'a [u8],
    ucd: &'a TokUcd,
    cp: Vec<u32>,
    off: Vec<usize>,
    i: usize,
    start: usize,
    depth: i32,
    possessive: Vec<usize>,
    err: String,
    nodes: Vec<Node>,
    sets: Vec<CpSet>,
}

impl<'a> Parser<'a> {
    fn new(pat: &'a [u8], ucd: &'a TokUcd) -> Self {
        Self {
            pat,
            ucd,
            cp: Vec::new(),
            off: Vec::new(),
            i: 0,
            start: 0,
            depth: 0,
            possessive: Vec::new(),
            err: String::new(),
            nodes: Vec::new(),
            sets: Vec::new(),
        }
    }

    fn parse(&mut self) -> Result<usize, ()> {
        self.decode_pattern()?;
        let f = Flags::default();
        let r = self.parse_alt(f)?;
        if self.i < self.cp.len() {
            return self.fail("an unmatched ')'");
        }
        Ok(r)
    }

    fn decode_pattern(&mut self) -> Result<(), ()> {
        let p = self.pat;
        let n = p.len();
        let mut i = 0usize;
        while i < n {
            let mut c = p[i] as u32;
            let mut len = 1usize;
            if c >= 0x80 {
                if (0xC2..0xE0).contains(&c) {
                    len = 2;
                    c &= 0x1F;
                } else if (0xE0..0xF0).contains(&c) {
                    len = 3;
                    c &= 0x0F;
                } else if (0xF0..0xF5).contains(&c) {
                    len = 4;
                    c &= 0x07;
                } else {
                    self.err = format!("the pattern is not UTF-8 (byte {i})");
                    return Err(());
                }
                if i + len > n {
                    self.err = format!("the pattern is not UTF-8 (byte {i})");
                    return Err(());
                }
                for k in 1..len {
                    if (p[i + k] & 0xC0) != 0x80 {
                        self.err = format!("the pattern is not UTF-8 (byte {i})");
                        return Err(());
                    }
                    c = (c << 6) | (p[i + k] & 0x3F) as u32;
                }
                if c > K_MAX_CP || (len == 3 && c < 0x800) || (len == 4 && c < 0x10000) {
                    self.err = format!("the pattern is not UTF-8 (byte {i})");
                    return Err(());
                }
            }
            self.cp.push(c);
            self.off.push(i);
            i += len;
        }
        self.off.push(n);
        Ok(())
    }

    fn fail<T>(&mut self, what: &str) -> Result<T, ()> {
        if self.err.is_empty() {
            let last_idx = self.off.len().saturating_sub(1);
            let at = if self.off.is_empty() {
                0
            } else {
                self.off[self.start.min(last_idx)]
            };
            let end = if self.off.is_empty() {
                0
            } else {
                self.off[self.i.min(last_idx)]
            };
            let mut stop = end.max(at + 1);
            let cap = (self.start + 40).min(last_idx);
            if !self.off.is_empty() && stop > self.off[cap] {
                stop = self.off[cap];
            }
            stop = stop.min(self.pat.len());
            let mut frag = String::from_utf8_lossy(&self.pat[at..stop]).into_owned();
            if stop < end {
                frag.push_str("...");
            }
            self.err = format!("{what} at byte {at} ('{frag}')");
        }
        Err(())
    }

    #[inline]
    fn at_end(&self) -> bool {
        self.i >= self.cp.len()
    }

    #[inline]
    fn peek(&self, k: usize) -> u32 {
        if self.i + k < self.cp.len() {
            self.cp[self.i + k]
        } else {
            u32::MAX
        }
    }

    fn add(&mut self, n: Node) -> usize {
        self.nodes.push(n);
        self.nodes.len() - 1
    }

    fn add_set(&mut self, s: CpSet) -> i32 {
        self.sets.push(s);
        (self.sets.len() - 1) as i32
    }

    fn mk_set(&mut self, s: CpSet) -> usize {
        let set = self.add_set(s);
        self.add(Node {
            kind: NodeKind::Set,
            set,
            ..Node::default()
        })
    }

    fn mk_assert(&mut self, kind: AssertKind, set: i32) -> usize {
        self.add(Node {
            kind: NodeKind::Assert,
            assert_kind: kind,
            set,
            ..Node::default()
        })
    }

    fn skip_extended(&mut self, f: Flags) {
        if !f.x {
            return;
        }
        while !self.at_end() {
            let c = self.peek(0);
            if matches!(c, 0x20 | 0x09 | 0x0A | 0x0D | 0x0C | 0x0B) {
                self.i += 1;
                continue;
            }
            if c == b'#' as u32 {
                while !self.at_end() && self.peek(0) != b'\n' as u32 {
                    self.i += 1;
                }
                continue;
            }
            break;
        }
    }

    fn parse_alt(&mut self, f: Flags) -> Result<usize, ()> {
        let mut alts = Vec::new();
        loop {
            let c = self.parse_concat(f)?;
            alts.push(c);
            if !self.at_end() && self.peek(0) == b'|' as u32 {
                self.i += 1;
                continue;
            }
            break;
        }
        if alts.len() == 1 {
            return Ok(alts[0]);
        }
        Ok(self.add(Node {
            kind: NodeKind::Alt,
            kids: alts,
            ..Node::default()
        }))
    }

    fn try_inline_flags(&mut self, f: Flags) -> Option<Flags> {
        if self.peek(0) != b'(' as u32 || self.peek(1) != b'?' as u32 {
            return None;
        }
        let mut k = 2usize;
        let mut on = true;
        let mut any = false;
        let mut g = f;
        loop {
            let c = self.peek(k);
            if c == b'-' as u32 {
                on = false;
                k += 1;
                continue;
            }
            if c == b'i' as u32 {
                g.i = on;
                any = true;
                k += 1;
                continue;
            }
            if c == b'm' as u32 {
                g.m = on;
                any = true;
                k += 1;
                continue;
            }
            if c == b'x' as u32 {
                g.x = on;
                any = true;
                k += 1;
                continue;
            }
            if c == b')' as u32 && any {
                self.i += k + 1;
                return Some(g);
            }
            return None;
        }
    }

    fn parse_concat(&mut self, f: Flags) -> Result<usize, ()> {
        let mut items = Vec::new();
        loop {
            self.skip_extended(f);
            if self.at_end() || self.peek(0) == b'|' as u32 || self.peek(0) == b')' as u32 {
                break;
            }
            if let Some(g) = self.try_inline_flags(f) {
                if self.depth >= K_MAX_PARSE_DEPTH {
                    return self.fail("nesting too deep");
                }
                self.depth += 1;
                let rest = self.parse_alt(g);
                self.depth -= 1;
                items.push(rest?);
                break;
            }
            self.start = self.i;
            let a = self.parse_atom(f)?;
            let a = self.parse_quant(a, f)?;
            items.push(a);
        }
        self.possessive_tails_ok(&items)?;
        if items.is_empty() {
            return Ok(self.add(Node::default()));
        }
        if items.len() == 1 {
            return Ok(items[0]);
        }
        Ok(self.add(Node {
            kind: NodeKind::Cat,
            kids: items,
            ..Node::default()
        }))
    }

    #[inline]
    fn is_digit(c: u32) -> bool {
        (b'0' as u32..=b'9' as u32).contains(&c)
    }

    fn interval_at(&self, at: usize) -> Option<(i32, i32, usize)> {
        if at >= self.cp.len() || self.cp[at] != b'{' as u32 {
            return None;
        }
        let mut k = at + 1;
        let read_num = |k: &mut usize| -> Option<i64> {
            if *k >= self.cp.len() || !Self::is_digit(self.cp[*k]) {
                return None;
            }
            let mut x = 0i64;
            while *k < self.cp.len() && Self::is_digit(self.cp[*k]) {
                x = (x * 10 + (self.cp[*k] - b'0' as u32) as i64).min(100_000);
                *k += 1;
            }
            Some(x)
        };
        let a = read_num(&mut k);
        let mut comma = false;
        let mut b = None;
        if k < self.cp.len() && self.cp[k] == b',' as u32 {
            comma = true;
            k += 1;
            b = read_num(&mut k);
        }
        if k >= self.cp.len() || self.cp[k] != b'}' as u32 {
            return None;
        }
        if a.is_none() && (!comma || b.is_none()) {
            return None;
        }
        let mn = a.unwrap_or(0) as i32;
        let mx = if comma {
            b.map(|v| v as i32).unwrap_or(-1)
        } else {
            mn
        };
        Some((mn, mx, k + 1 - at))
    }

    fn is_quantifier_at(&self, at: usize) -> bool {
        if at >= self.cp.len() {
            return false;
        }
        let c = self.cp[at];
        if c == b'?' as u32 || c == b'*' as u32 || c == b'+' as u32 {
            return true;
        }
        self.interval_at(at).is_some()
    }

    fn nullable(nodes: &[Node], id: usize) -> bool {
        let n = &nodes[id];
        match n.kind {
            NodeKind::Empty | NodeKind::Assert => true,
            NodeKind::Set => false,
            NodeKind::Cat => n.kids.iter().all(|&k| Self::nullable(nodes, k)),
            NodeKind::Alt => n.kids.iter().any(|&k| Self::nullable(nodes, k)),
            NodeKind::Rep => n.min == 0 || Self::nullable(nodes, n.kids[0]),
        }
    }

    fn parse_quant(&mut self, atom: usize, f: Flags) -> Result<usize, ()> {
        self.skip_extended(f);
        if self.at_end() {
            return Ok(atom);
        }
        let c = self.peek(0);
        let (mn, mx, len) = if c == b'?' as u32 {
            (0, 1, 1)
        } else if c == b'*' as u32 {
            (0, -1, 1)
        } else if c == b'+' as u32 {
            (1, -1, 1)
        } else if let Some(iv) = self.interval_at(self.i) {
            iv
        } else {
            return Ok(atom);
        };
        let brace = c == b'{' as u32;
        self.i += len;
        let mut greedy = true;
        let mut possessive = false;
        if !self.at_end() && self.peek(0) == b'?' as u32 {
            greedy = false;
            self.i += 1;
        } else if !self.at_end() && self.peek(0) == b'+' as u32 {
            if brace {
                return self.fail(
                    "a quantifier applied to a quantifier (Ruby reads '{n,m}+' as nested repetition)",
                );
            }
            if self.depth > 0 || self.nodes[atom].kind != NodeKind::Set {
                return self.fail("a possessive quantifier");
            }
            possessive = true;
            self.i += 1;
        }
        if self.is_quantifier_at(self.i) {
            return self.fail("a quantifier applied to a quantifier");
        }
        if self.nodes[atom].kind == NodeKind::Assert {
            return self.fail("a quantifier on an assertion");
        }
        if mx >= 0 && mn > mx {
            return self.fail("a repetition whose minimum exceeds its maximum");
        }
        if mn > 1000 || mx > 1000 {
            return self.fail("a counted repetition above 1000");
        }
        if mx < 0 && Self::nullable(&self.nodes, atom) {
            return self.fail("unbounded repetition of an expression that can match empty");
        }
        let r = self.add(Node {
            kind: NodeKind::Rep,
            min: mn,
            max: mx,
            greedy,
            kids: vec![atom],
            ..Node::default()
        });
        if possessive {
            self.possessive.push(r);
        }
        Ok(r)
    }

    fn possessive_tails_ok(&mut self, items: &[usize]) -> Result<(), ()> {
        for k in 0..items.len() {
            if !self.possessive.contains(&items[k]) {
                continue;
            }
            let own_set_idx = self.nodes[self.nodes[items[k]].kids[0]].set as usize;
            let mut tail = CpSet::new();
            for &item in &items[k + 1..] {
                let n = &self.nodes[item];
                let m = if n.kind == NodeKind::Rep {
                    &self.nodes[n.kids[0]]
                } else {
                    n
                };
                if m.kind != NodeKind::Set {
                    return self.fail(
                        "a possessive quantifier followed by something other than classes",
                    );
                }
                tail = set_union(&tail, &self.sets[m.set as usize]);
            }
            if !set_intersect(&self.sets[own_set_idx], &tail).is_empty() {
                return self.fail(
                    "a possessive quantifier whose class the rest of the match can take",
                );
            }
        }
        Ok(())
    }

    fn literal(&mut self, c: u32, f: Flags) -> Result<usize, ()> {
        if f.i {
            if set_has(&self.ucd.case_multi, c) {
                return self.fail(
                    "a case-insensitive character that also matches a multi-codepoint sequence",
                );
            }
            let closed = self.ucd.case_close(&[(c, c)]);
            return Ok(self.mk_set(closed));
        }
        Ok(self.mk_set(vec![(c, c)]))
    }

    fn single_cp_set(&self, id: usize) -> Option<CpSet> {
        let n = &self.nodes[id];
        match n.kind {
            NodeKind::Set => Some(self.sets[n.set as usize].clone()),
            NodeKind::Cat if n.kids.len() == 1 => self.single_cp_set(n.kids[0]),
            NodeKind::Alt => {
                let mut u = CpSet::new();
                for &k in &n.kids {
                    let s = self.single_cp_set(k)?;
                    u = set_union(&u, &s);
                }
                Some(u)
            }
            _ => None,
        }
    }

    fn parse_group(&mut self, outer: Flags) -> Result<usize, ()> {
        if self.depth >= K_MAX_PARSE_DEPTH {
            return self.fail("nesting too deep");
        }
        self.depth += 1;
        let res = self.parse_group_inner(outer);
        self.depth -= 1;
        res
    }

    fn parse_group_inner(&mut self, outer: Flags) -> Result<usize, ()> {
        let mut f = outer;
        if self.peek(0) != b'?' as u32 {
            let r = self.parse_alt(f)?;
            if self.peek(0) != b')' as u32 {
                return self.fail("an unterminated group");
            }
            self.i += 1;
            return Ok(r);
        }
        self.i += 1;
        let c = self.peek(0);
        self.i += 1;

        let body = |this: &mut Self, g: Flags| -> Result<usize, ()> {
            let r = this.parse_alt(g)?;
            if this.peek(0) != b')' as u32 {
                return this.fail("an unterminated group");
            }
            this.i += 1;
            Ok(r)
        };
        let lookaround = |this: &mut Self, kind: AssertKind, g: Flags| -> Result<usize, ()> {
            let at = this.start;
            let r = body(this, g)?;
            let Some(s) = this.single_cp_set(r) else {
                this.start = at;
                return this.fail("a lookaround wider than one codepoint");
            };
            let set_id = this.add_set(s);
            Ok(this.mk_assert(kind, set_id))
        };

        if c == b':' as u32 {
            return body(self, f);
        } else if c == b'=' as u32 {
            return lookaround(self, AssertKind::Ahead, f);
        } else if c == b'!' as u32 {
            return lookaround(self, AssertKind::AheadNot, f);
        } else if c == b'>' as u32 {
            return self.fail("an atomic group");
        } else if c == b'~' as u32 {
            return self.fail("an absent operator");
        } else if c == b'#' as u32 {
            while !self.at_end() && self.peek(0) != b')' as u32 {
                self.i += 1;
            }
            if self.at_end() {
                return self.fail("an unterminated comment");
            }
            self.i += 1;
            return Ok(self.add(Node::default()));
        } else if c == b'<' as u32 {
            if self.peek(0) == b'=' as u32 {
                self.i += 1;
                return lookaround(self, AssertKind::Behind, f);
            }
            if self.peek(0) == b'!' as u32 {
                self.i += 1;
                return lookaround(self, AssertKind::BehindNot, f);
            }
            while !self.at_end() && self.peek(0) != b'>' as u32 {
                self.i += 1;
            }
            if self.at_end() {
                return self.fail("an unterminated group name");
            }
            self.i += 1;
            return body(self, f);
        } else if c == b'\'' as u32 {
            while !self.at_end() && self.peek(0) != b'\'' as u32 {
                self.i += 1;
            }
            if self.at_end() {
                return self.fail("an unterminated group name");
            }
            self.i += 1;
            return body(self, f);
        }

        // `(?imx-imx:...)`
        self.i -= 1;
        let mut on = true;
        let mut any = false;
        loop {
            let k = self.peek(0);
            if k == b'-' as u32 {
                on = false;
                self.i += 1;
                continue;
            }
            if k == b'i' as u32 {
                f.i = on;
                any = true;
                self.i += 1;
                continue;
            }
            if k == b'm' as u32 {
                f.m = on;
                any = true;
                self.i += 1;
                continue;
            }
            if k == b'x' as u32 {
                f.x = on;
                any = true;
                self.i += 1;
                continue;
            }
            if k == b':' as u32 && any {
                self.i += 1;
                return body(self, f);
            }
            return self.fail("an unknown group option");
        }
    }

    fn parse_atom(&mut self, f: Flags) -> Result<usize, ()> {
        let c = self.peek(0);
        self.i += 1;
        if c == b'(' as u32 {
            self.parse_group(f)
        } else if c == b'[' as u32 {
            let s = self.parse_class(f)?;
            Ok(self.mk_set(s))
        } else if c == b'.' as u32 {
            let s = if !f.m {
                vec![(0, b'\n' as u32 - 1), (b'\n' as u32 + 1, K_MAX_CP)]
            } else {
                vec![(0, K_MAX_CP)]
            };
            Ok(self.mk_set(s))
        } else if c == b'^' as u32 {
            Ok(self.mk_assert(AssertKind::LineStart, -1))
        } else if c == b'$' as u32 {
            Ok(self.mk_assert(AssertKind::LineEnd, -1))
        } else if c == b'\\' as u32 {
            self.parse_escape_atom(f)
        } else if c == b'?' as u32 || c == b'*' as u32 || c == b'+' as u32 {
            self.fail("a quantifier with nothing to repeat")
        } else if c == b'{' as u32 {
            if self.interval_at(self.i - 1).is_some() {
                return self.fail("a quantifier with nothing to repeat");
            }
            self.literal(c, f)
        } else {
            self.literal(c, f)
        }
    }

    #[inline]
    fn hexval(c: u32) -> i32 {
        if (b'0' as u32..=b'9' as u32).contains(&c) {
            (c - b'0' as u32) as i32
        } else if (b'a' as u32..=b'f' as u32).contains(&c) {
            (c - b'a' as u32 + 10) as i32
        } else if (b'A' as u32..=b'F' as u32).contains(&c) {
            (c - b'A' as u32 + 10) as i32
        } else {
            -1
        }
    }

    fn parse_escape(&mut self, in_class: bool) -> Result<Esc, ()> {
        if self.at_end() {
            return self.fail("a trailing backslash");
        }
        let c = self.peek(0);
        self.i += 1;
        let mut e = Esc::default();
        match c as u8 {
            b't' => {
                e.ch = 9;
                return Ok(e);
            }
            b'n' => {
                e.ch = 10;
                return Ok(e);
            }
            b'r' => {
                e.ch = 13;
                return Ok(e);
            }
            b'f' => {
                e.ch = 12;
                return Ok(e);
            }
            b'v' => {
                e.ch = 11;
                return Ok(e);
            }
            b'a' => {
                e.ch = 7;
                return Ok(e);
            }
            b'e' => {
                e.ch = 27;
                return Ok(e);
            }
            b'0' => {
                let mut v = 0u32;
                for _ in 0..2 {
                    let d = self.peek(0);
                    if !(b'0' as u32..=b'7' as u32).contains(&d) {
                        break;
                    }
                    v = v * 8 + (d - b'0' as u32);
                    self.i += 1;
                }
                e.ch = v;
                return Ok(e);
            }
            b'x' => {
                let mut v = 0u32;
                if self.peek(0) == b'{' as u32 {
                    self.i += 1;
                    let mut nd = 0;
                    while Self::hexval(self.peek(0)) >= 0 && nd < 8 {
                        v = v * 16 + Self::hexval(self.peek(0)) as u32;
                        self.i += 1;
                        nd += 1;
                    }
                    if nd == 0 || self.peek(0) != b'}' as u32 {
                        return self.fail("a malformed \\x{...} escape");
                    }
                    self.i += 1;
                } else {
                    let mut nd = 0;
                    while Self::hexval(self.peek(0)) >= 0 && nd < 2 {
                        v = v * 16 + Self::hexval(self.peek(0)) as u32;
                        self.i += 1;
                        nd += 1;
                    }
                    if nd == 0 {
                        return self.fail("a malformed \\x escape");
                    }
                }
                if v > K_MAX_CP {
                    return self.fail("a codepoint above U+10FFFF");
                }
                e.ch = v;
                return Ok(e);
            }
            b'u' => {
                let mut v = 0u32;
                for _ in 0..4 {
                    let hv = Self::hexval(self.peek(0));
                    if hv < 0 {
                        return self.fail("a malformed \\u escape");
                    }
                    v = v * 16 + hv as u32;
                    self.i += 1;
                }
                e.ch = v;
                return Ok(e);
            }
            b'c' => {
                if self.at_end() {
                    return self.fail("a malformed \\c escape");
                }
                e.ch = self.peek(0) & 0x1F;
                self.i += 1;
                return Ok(e);
            }
            b'd' => {
                e.kind = EscKind::Set;
                e.set = self.ucd.digit.clone();
                return Ok(e);
            }
            b'D' => {
                e.kind = EscKind::Set;
                e.set = set_complement(&self.ucd.digit);
                return Ok(e);
            }
            b's' => {
                e.kind = EscKind::Set;
                e.set = self.ucd.white_space.clone();
                return Ok(e);
            }
            b'S' => {
                e.kind = EscKind::Set;
                e.set = set_complement(&self.ucd.white_space);
                return Ok(e);
            }
            b'w' | b'W' => {
                let w = if in_class {
                    &self.ucd.word_class
                } else {
                    &self.ucd.word
                };
                e.kind = EscKind::Set;
                e.set = if c == b'w' as u32 {
                    w.clone()
                } else {
                    set_complement(w)
                };
                return Ok(e);
            }
            b'h' => {
                e.kind = EscKind::Set;
                e.set = self.ucd.hex.clone();
                return Ok(e);
            }
            b'H' => {
                e.kind = EscKind::Set;
                e.set = set_complement(&self.ucd.hex);
                return Ok(e);
            }
            b'p' | b'P' => {
                if self.peek(0) != b'{' as u32 {
                    return self.fail("a property escape without braces");
                }
                self.i += 1;
                let mut neg = c == b'P' as u32;
                if self.peek(0) == b'^' as u32 {
                    neg = !neg;
                    self.i += 1;
                }
                let mut name = String::new();
                while !self.at_end() && self.peek(0) != b'}' as u32 {
                    let ch = self.peek(0);
                    if ch >= 0x80 {
                        return self.fail("an unknown property");
                    }
                    name.push(ch as u8 as char);
                    self.i += 1;
                }
                if self.at_end() {
                    return self.fail("an unterminated property escape");
                }
                self.i += 1;
                let Some(s) = self.ucd.property_set(&name) else {
                    return self.fail("a property the tables do not carry");
                };
                e.kind = EscKind::Set;
                e.prop = true;
                e.set = if neg { set_complement(&s) } else { s };
                return Ok(e);
            }
            b'b' => {
                if in_class {
                    e.ch = 8;
                    return Ok(e);
                }
                e.kind = EscKind::Assert;
                e.assert_kind = AssertKind::WordB;
                return Ok(e);
            }
            b'B' | b'A' | b'z' => {
                if in_class {
                    return self.fail("an assertion inside a character class");
                }
                e.kind = EscKind::Assert;
                e.assert_kind = if c == b'B' as u32 {
                    AssertKind::NotWordB
                } else if c == b'A' as u32 {
                    AssertKind::TextStart
                } else {
                    AssertKind::TextEnd
                };
                return Ok(e);
            }
            b'Z' => return self.fail("\\Z (end of text or before a final newline)"),
            b'G' => return self.fail("\\G"),
            b'R' => return self.fail("\\R (an atomic linebreak)"),
            b'X' => return self.fail("\\X (a grapheme cluster)"),
            b'K' => return self.fail("\\K"),
            b'Q' => return self.fail("\\Q...\\E quoting"),
            b'k' | b'g' => return self.fail("a backreference or subexpression call"),
            _ => {}
        }
        if (b'1' as u32..=b'9' as u32).contains(&c) {
            return self.fail("a backreference");
        }
        if (b'a' as u32..=b'z' as u32).contains(&c) || (b'A' as u32..=b'Z' as u32).contains(&c) {
            return self.fail("an unknown escape");
        }
        e.ch = c;
        Ok(e)
    }

    fn parse_escape_atom(&mut self, f: Flags) -> Result<usize, ()> {
        let e = self.parse_escape(false)?;
        match e.kind {
            EscKind::Assert => Ok(self.mk_assert(e.assert_kind, -1)),
            EscKind::Set => Ok(self.mk_set(e.set)),
            EscKind::Char => self.literal(e.ch, f),
        }
    }

    fn parse_class(&mut self, f: Flags) -> Result<CpSet, ()> {
        if self.depth >= K_MAX_PARSE_DEPTH {
            return self.fail("nesting too deep");
        }
        self.depth += 1;
        let res = self.parse_class_inner(f);
        self.depth -= 1;
        res
    }

    fn parse_class_inner(&mut self, f: Flags) -> Result<CpSet, ()> {
        let at = self.start;
        let neg = self.peek(0) == b'^' as u32;
        if neg {
            self.i += 1;
        }
        let mut acc = CpSet::new();
        let mut cur = CpSet::new();
        let mut have_acc = false;
        let mut first = true;
        let mut used_prop = false;
        let mut nested = false;

        loop {
            if self.at_end() {
                self.start = at;
                return self.fail("an unterminated character class");
            }
            let c = self.peek(0);
            if c == b']' as u32 && !first {
                self.i += 1;
                break;
            }
            if c == b'&' as u32 && self.peek(1) == b'&' as u32 {
                self.i += 2;
                acc = if have_acc {
                    set_intersect(&acc, &cur)
                } else {
                    cur
                };
                have_acc = true;
                cur = CpSet::new();
                first = false;
                continue;
            }
            if c == b'[' as u32 {
                if self.peek(1) == b':' as u32 {
                    return self.fail("a POSIX bracket expression");
                }
                self.i += 1;
                let inner = self.parse_class(f)?;
                cur = set_union(&cur, &inner);
                nested = true;
                first = false;
                continue;
            }
            let lo;
            if c == b'\\' as u32 {
                self.i += 1;
                let e = self.parse_escape(true)?;
                if e.kind == EscKind::Set {
                    used_prop = used_prop || e.prop;
                    cur = set_union(&cur, &e.set);
                    first = false;
                    continue;
                }
                lo = e.ch;
            } else {
                lo = c;
                self.i += 1;
            }
            first = false;
            if self.peek(0) == b'-' as u32 && self.peek(1) != b']' as u32 && self.peek(1) != u32::MAX
            {
                self.i += 1;
                let hi;
                if self.peek(0) == b'\\' as u32 {
                    self.i += 1;
                    let e = self.parse_escape(true)?;
                    if e.kind != EscKind::Char {
                        return self.fail("a class range whose end is not a character");
                    }
                    hi = e.ch;
                } else if self.peek(0) == b'[' as u32 {
                    return self.fail("a class range whose end is not a character");
                } else {
                    hi = self.peek(0);
                    self.i += 1;
                }
                if hi < lo {
                    return self.fail("a class range out of order");
                }
                cur = set_union(&cur, &[(lo, hi)]);
            } else {
                cur = set_union(&cur, &[(lo, lo)]);
            }
        }
        let mut s = if have_acc {
            set_intersect(&acc, &cur)
        } else {
            cur
        };
        if f.i {
            self.start = at;
            if have_acc {
                return self.fail("a class intersection under (?i)");
            }
            if used_prop {
                return self.fail("a property inside a class under (?i)");
            }
            if nested {
                return self.fail("a nested class under (?i)");
            }
            if !set_intersect(&s, &self.ucd.case_multi).is_empty() {
                return self.fail(
                    "a case-insensitive class holding a character that also matches a multi-codepoint sequence",
                );
            }
            s = self.ucd.case_close(&s);
        }
        Ok(if neg { set_complement(&s) } else { s })
    }
}

// ================================================================== NFA

#[derive(Copy, Clone, Eq, PartialEq)]
enum NOp {
    Char,
    Split,
    Eps,
    Assert,
    Match,
}

#[derive(Copy, Clone)]
struct NState {
    op: NOp,
    out: i32,
    out1: i32,
    arg: i32,
}

struct Frag {
    start: i32,
    outs: Vec<(usize, u8)>,
}

struct NfaBuilder<'a> {
    nodes: &'a [Node],
    st: Vec<NState>,
    too_big: bool,
}

impl<'a> NfaBuilder<'a> {
    fn new(nodes: &'a [Node]) -> Self {
        Self {
            nodes,
            st: Vec::new(),
            too_big: false,
        }
    }

    fn add(&mut self, op: NOp, arg: i32) -> usize {
        if self.st.len() >= K_MAX_NFA_STATES {
            self.too_big = true;
        }
        self.st.push(NState {
            op,
            out: -1,
            out1: -1,
            arg,
        });
        self.st.len() - 1
    }

    fn patch(&mut self, outs: &[(usize, u8)], to: i32) {
        for &(s, slot) in outs {
            if slot != 0 {
                self.st[s].out1 = to;
            } else {
                self.st[s].out = to;
            }
        }
    }

    fn build(&mut self, root: usize) -> i32 {
        let f = self.frag(root);
        let m = self.add(NOp::Match, -1) as i32;
        self.patch(&f.outs, m);
        f.start
    }

    fn frag(&mut self, id: usize) -> Frag {
        if self.too_big {
            let s = self.add(NOp::Eps, -1);
            return Frag {
                start: s as i32,
                outs: vec![(s, 0)],
            };
        }
        let n = &self.nodes[id];
        match n.kind {
            NodeKind::Empty => {
                let s = self.add(NOp::Eps, -1);
                Frag {
                    start: s as i32,
                    outs: vec![(s, 0)],
                }
            }
            NodeKind::Set => {
                let s = self.add(NOp::Char, n.set);
                Frag {
                    start: s as i32,
                    outs: vec![(s, 0)],
                }
            }
            NodeKind::Assert => {
                let s = self.add(NOp::Assert, id as i32);
                Frag {
                    start: s as i32,
                    outs: vec![(s, 0)],
                }
            }
            NodeKind::Cat => {
                let mut a = self.frag(n.kids[0]);
                for &kid in &n.kids[1..] {
                    let b = self.frag(kid);
                    self.patch(&a.outs, b.start);
                    a.outs = b.outs;
                }
                a
            }
            NodeKind::Alt => {
                let last = self.frag(*n.kids.last().unwrap());
                let mut start = last.start;
                let mut outs = last.outs;
                for &kid in n.kids[..n.kids.len() - 1].iter().rev() {
                    let a = self.frag(kid);
                    let s = self.add(NOp::Split, -1);
                    self.st[s].out = a.start;
                    self.st[s].out1 = start;
                    outs.extend_from_slice(&a.outs);
                    start = s as i32;
                }
                Frag { start, outs }
            }
            NodeKind::Rep => {
                let kid = n.kids[0];
                let mut acc: Option<Frag> = None;
                let append = |this: &mut Self, acc: &mut Option<Frag>, f: Frag| {
                    if let Some(prev) = acc {
                        this.patch(&prev.outs, f.start);
                        prev.outs = f.outs;
                    } else {
                        *acc = Some(f);
                    }
                };
                for _ in 0..n.min {
                    let f = self.frag(kid);
                    append(self, &mut acc, f);
                }
                if n.max < 0 {
                    let s = self.add(NOp::Split, -1);
                    let body = self.frag(kid);
                    self.patch(&body.outs, s as i32);
                    let outs = if n.greedy {
                        self.st[s].out = body.start;
                        vec![(s, 1)]
                    } else {
                        self.st[s].out1 = body.start;
                        vec![(s, 0)]
                    };
                    append(
                        self,
                        &mut acc,
                        Frag {
                            start: s as i32,
                            outs,
                        },
                    );
                } else if n.max > n.min {
                    let mut exits = Vec::new();
                    let mut first: i32 = -1;
                    let mut pending = Vec::new();
                    for _ in n.min..n.max {
                        let s = self.add(NOp::Split, -1);
                        let body = self.frag(kid);
                        if n.greedy {
                            self.st[s].out = body.start;
                            exits.push((s, 1));
                        } else {
                            self.st[s].out1 = body.start;
                            exits.push((s, 0));
                        }
                        if first < 0 {
                            first = s as i32;
                        } else {
                            self.patch(&pending, s as i32);
                        }
                        pending = body.outs;
                    }
                    exits.extend_from_slice(&pending);
                    append(self, &mut acc, Frag { start: first, outs: exits });
                }
                acc.unwrap_or_else(|| {
                    let s = self.add(NOp::Eps, -1);
                    Frag {
                        start: s as i32,
                        outs: vec![(s, 0)],
                    }
                })
            }
        }
    }
}

// ================================================================== DFA & Matcher

#[inline]
fn decode_canon(p: &[u8]) -> (u32, usize) {
    let b = p[0] as u32;
    if b < 0x80 {
        return (b, 1);
    }
    if b < 0xE0 {
        return (((b & 0x1F) << 6) | (p[1] as u32 & 0x3F), 2);
    }
    if b < 0xF0 {
        return (
            ((b & 0x0F) << 12) | ((p[1] as u32 & 0x3F) << 6) | (p[2] as u32 & 0x3F),
            3,
        );
    }
    (
        ((b & 0x07) << 18)
            | ((p[1] as u32 & 0x3F) << 12)
            | ((p[2] as u32 & 0x3F) << 6)
            | (p[3] as u32 & 0x3F),
        4,
    )
}

#[derive(Clone)]
struct Dfa {
    ncls: u32,
    trans: Vec<u32>,
    eoi_match: Vec<u8>,
    start_text: u32,
    start_after: Vec<u32>,
    uses_behind: bool,

    trans_ascii: Vec<u32>,
    trans_cls: Vec<u32>,
    start_text_a: u32,
    start_after_a: Vec<u32>,

    ascii: [u8; 128],
    stage1: Vec<u16>,
    stage2: Vec<u8>,
}

impl Dfa {
    #[inline]
    fn cls_of(&self, cp: u32) -> u32 {
        if cp < 128 {
            self.ascii[cp as usize] as u32
        } else {
            let blk = self.stage1[(cp >> 8) as usize] as usize;
            self.stage2[(blk << 8) | (cp as usize & 0xFF)] as u32
        }
    }

    #[inline]
    fn prev_class(&self, s: &[u8], pos: usize) -> u32 {
        let mut b = pos - 1;
        while b > 0 && (s[b] & 0xC0) == 0x80 && pos - b < 4 {
            b -= 1;
        }
        let (cp, _) = decode_canon(&s[b..]);
        self.cls_of(cp)
    }
}

/// Compiled pre-tokeniser DFA regex (`TokRegex` in C++).
pub struct TokRegex {
    pattern: String,
    dfa: Dfa,
}

impl TokRegex {
    /// Compiles `pattern` using `ucd`.
    pub fn compile_with_ucd(pattern: &str, ucd: &TokUcd) -> Result<Self, String> {
        let mut p = Parser::new(pattern.as_bytes(), ucd);
        let root = match p.parse() {
            Ok(r) => r,
            Err(()) => return Err(p.err),
        };

        let mut nb = NfaBuilder::new(&p.nodes);
        let start = nb.build(root);
        if nb.too_big {
            return Err(format!(
                "the pattern expands to more than {K_MAX_NFA_STATES} NFA states"
            ));
        }
        let nfa = nb.st;

        let mut sets = p.sets;
        let nl_set = sets.len();
        sets.push(vec![(b'\n' as u32, b'\n' as u32)]);
        let word_set_idx = sets.len();
        sets.push(ucd.word.clone());

        let mut behind: Vec<usize> = Vec::new();
        let mut behind_bit = |set: usize| -> u32 {
            for (k, &b) in behind.iter().enumerate() {
                if b == set {
                    return 1u32 << (k + 1);
                }
            }
            behind.push(set);
            1u32 << behind.len()
        };

        #[derive(Copy, Clone)]
        struct Look {
            kind: AssertKind,
            set: i32,
            bbit: u32,
        }
        let mut looks: HashMap<usize, Look> = HashMap::new();
        let mut uses_behind = false;
        let mut set_used = vec![false; sets.len()];

        for (s, ns) in nfa.iter().enumerate() {
            if ns.op == NOp::Char {
                set_used[ns.arg as usize] = true;
            }
            if ns.op != NOp::Assert {
                continue;
            }
            let a = &p.nodes[ns.arg as usize];
            let mut l = Look {
                kind: a.assert_kind,
                set: a.set,
                bbit: 0,
            };
            match a.assert_kind {
                AssertKind::LineStart => {
                    l.set = nl_set as i32;
                    l.bbit = behind_bit(nl_set);
                    uses_behind = true;
                }
                AssertKind::LineEnd => {
                    l.set = nl_set as i32;
                }
                AssertKind::TextStart => {
                    uses_behind = true;
                }
                AssertKind::TextEnd => {}
                AssertKind::WordB | AssertKind::NotWordB => {
                    l.set = word_set_idx as i32;
                    l.bbit = behind_bit(word_set_idx);
                    uses_behind = true;
                }
                AssertKind::Behind | AssertKind::BehindNot => {
                    l.bbit = behind_bit(a.set as usize);
                    uses_behind = true;
                }
                AssertKind::Ahead | AssertKind::AheadNot => {}
            }
            if l.set >= 0 {
                set_used[l.set as usize] = true;
            }
            looks.insert(s, l);
        }
        if behind.len() > 30 {
            return Err("more than 30 distinct lookbehind sets".to_string());
        }

        // Alphabet partition
        let used: Vec<usize> = (0..sets.len()).filter(|&k| set_used[k]).collect();
        let mut bounds = Vec::with_capacity(2 + used.len() * 2);
        bounds.push(0u32);
        bounds.push(K_MAX_CP + 1);
        for &k in &used {
            for &(lo, hi) in &sets[k] {
                bounds.push(lo);
                bounds.push(hi + 1);
            }
        }
        bounds.sort_unstable();
        bounds.dedup();

        let mut cls_full = vec![0u8; (K_MAX_CP + 1) as usize];
        let mut sig_to_cls: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut in_set: Vec<Vec<u8>> = Vec::new();
        for w in bounds.windows(2) {
            let (lo, hi) = (w[0], w[1]);
            let mut sig = vec![0u8; used.len()];
            for (k, &set_idx) in used.iter().enumerate() {
                if set_has(&sets[set_idx], lo) {
                    sig[k] = 1;
                }
            }
            let c = if let Some(&existing) = sig_to_cls.get(&sig) {
                existing
            } else {
                let c = in_set.len() as u32;
                if c >= 256 {
                    return Err("the pattern needs more than 256 codepoint classes".to_string());
                }
                sig_to_cls.insert(sig.clone(), c);
                let mut m = vec![0u8; sets.len()];
                for (k, &set_idx) in used.iter().enumerate() {
                    m[set_idx] = sig[k];
                }
                in_set.push(m);
                c
            };
            cls_full[lo as usize..hi as usize].fill(c as u8);
        }

        let ncls = in_set.len() as u32;
        let mut ascii = [0u8; 128];
        ascii.copy_from_slice(&cls_full[..128]);

        let n_blocks = ((K_MAX_CP + 1) >> 8) as usize;
        let mut stage1 = vec![0u16; n_blocks];
        let mut stage2 = Vec::new();
        let mut blocks: HashMap<&[u8], u16> = HashMap::new();
        for blk in 0..n_blocks {
            let slice = &cls_full[blk * 256..(blk + 1) * 256];
            if let Some(&id) = blocks.get(slice) {
                stage1[blk] = id;
            } else {
                let id = blocks.len() as u16;
                blocks.insert(slice, id);
                stage2.extend_from_slice(slice);
                stage1[blk] = id;
            }
        }

        let mut lb_after = vec![0u32; ncls as usize];
        for c in 0..ncls as usize {
            for (k, &bset) in behind.iter().enumerate() {
                if in_set[c][bset] != 0 {
                    lb_after[c] |= 1u32 << (k + 1);
                }
            }
        }

        let holds = |l: Look, lb: u32, next: i32| -> bool {
            let at_start = (lb & 1) != 0;
            let in_next = |set: i32| next >= 0 && in_set[next as usize][set as usize] != 0;
            match l.kind {
                AssertKind::LineStart => at_start || (lb & l.bbit) != 0,
                AssertKind::LineEnd => next < 0 || in_next(l.set),
                AssertKind::TextStart => at_start,
                AssertKind::TextEnd => next < 0,
                AssertKind::WordB => (!at_start && (lb & l.bbit) != 0) != in_next(l.set),
                AssertKind::NotWordB => (!at_start && (lb & l.bbit) != 0) == in_next(l.set),
                AssertKind::Ahead => in_next(l.set),
                AssertKind::AheadNot => !in_next(l.set),
                AssertKind::Behind => !at_start && (lb & l.bbit) != 0,
                AssertKind::BehindNot => at_start || (lb & l.bbit) == 0,
            }
        };

        let mut mark = vec![0u32; nfa.len()];
        let mut mark2 = vec![0u32; nfa.len()];
        let mut stamp = 0u32;
        let mut stamp2 = 0u32;
        let mut stack: Vec<i32> = Vec::new();
        let mut chars: Vec<usize> = Vec::new();
        let mut next_kernel: Vec<i32> = Vec::new();

        let mut closure = |kernel: &[i32], lb: u32, next: i32, next_out: Option<&mut Vec<i32>>| -> bool {
            stamp += 1;
            chars.clear();
            let mut matched = false;
            for &k0 in kernel {
                stack.clear();
                stack.push(k0);
                while let Some(s) = stack.pop() {
                    if matched {
                        break;
                    }
                    if s < 0 {
                        continue;
                    }
                    let su = s as usize;
                    if mark[su] == stamp {
                        continue;
                    }
                    mark[su] = stamp;
                    let ns = nfa[su];
                    match ns.op {
                        NOp::Char => chars.push(su),
                        NOp::Eps => stack.push(ns.out),
                        NOp::Split => {
                            stack.push(ns.out1);
                            stack.push(ns.out);
                        }
                        NOp::Assert => {
                            if holds(looks[&su], lb, next) {
                                stack.push(ns.out);
                            }
                        }
                        NOp::Match => matched = true,
                    }
                }
                if matched {
                    break;
                }
            }
            if let Some(out) = next_out {
                out.clear();
                if next >= 0 {
                    stamp2 += 1;
                    let nu = next as usize;
                    for &s in &chars {
                        if in_set[nu][nfa[s].arg as usize] == 0 {
                            continue;
                        }
                        let t = nfa[s].out;
                        let tu = t as usize;
                        if mark2[tu] == stamp2 {
                            continue;
                        }
                        mark2[tu] = stamp2;
                        out.push(t);
                    }
                }
            }
            matched
        };

        let mut ids: HashMap<(Vec<i32>, u32), u32> = HashMap::new();
        let mut kernels: Vec<Vec<i32>> = vec![Vec::new()];
        let mut lbs: Vec<u32> = vec![0];

        fn intern_state(
            ids: &mut HashMap<(Vec<i32>, u32), u32>,
            kernels: &mut Vec<Vec<i32>>,
            lbs: &mut Vec<u32>,
            k: &[i32],
            lb: u32,
        ) -> u32 {
            if k.is_empty() {
                return 0;
            }
            let key = (k.to_vec(), lb);
            if let Some(&id) = ids.get(&key) {
                return id;
            }
            let id = kernels.len() as u32;
            ids.insert(key, id);
            kernels.push(k.to_vec());
            lbs.push(lb);
            id
        }

        let start_text = intern_state(&mut ids, &mut kernels, &mut lbs, &[start], if uses_behind { 1 } else { 0 });
        let mut start_after = vec![start_text; ncls as usize];
        if uses_behind {
            for c in 0..ncls as usize {
                start_after[c] = intern_state(&mut ids, &mut kernels, &mut lbs, &[start], lb_after[c]);
            }
        }

        let mut trans: Vec<u32> = Vec::new();
        let mut eoi_match: Vec<u8> = Vec::new();
        let mut s = 0usize;
        while s < kernels.len() {
            if kernels.len() > K_MAX_DFA_STATES {
                return Err(format!(
                    "the pattern determinises to more than {K_MAX_DFA_STATES} states"
                ));
            }
            trans.resize(kernels.len() * ncls as usize, 0);
            eoi_match.resize(kernels.len(), 0);
            if s == 0 {
                s += 1;
                continue;
            }
            let kernel = kernels[s].clone();
            let lb = lbs[s];
            for c in 0..ncls {
                let m = closure(&kernel, lb, c as i32, Some(&mut next_kernel));
                let t = intern_state(
                    &mut ids,
                    &mut kernels,
                    &mut lbs,
                    &next_kernel,
                    if uses_behind { lb_after[c as usize] } else { 0 },
                );
                trans[s * ncls as usize + c as usize] = t | if m { K_MATCH } else { 0 };
            }
            eoi_match[s] = if closure(&kernel, lb, -1, None) { 1 } else { 0 };
            s += 1;
        }
        trans.resize(kernels.len() * ncls as usize, 0);
        eoi_match.resize(kernels.len(), 0);
        for t in &mut trans {
            *t = ((*t & !K_MATCH) * ncls) | (*t & K_MATCH);
        }
        let start_text_scaled = start_text * ncls;
        for t in &mut start_after {
            *t *= ncls;
        }

        let mut trans_cls = Vec::new();
        let mut trans_ascii = Vec::new();
        let mut start_text_a = 0u32;
        let mut start_after_a = Vec::new();
        if kernels.len() <= K_ASCII_ROWS_MAX {
            let ns = kernels.len() as u32;
            let nc = ncls;
            trans_cls.resize((ns * nc) as usize, 0);
            for s_idx in 0..ns {
                for c in 0..nc {
                    let t = trans[(s_idx * nc + c) as usize];
                    trans_cls[(s_idx * nc + c) as usize] =
                        ((t & !K_MATCH) / nc) * 128 | (t & K_MATCH);
                }
            }
            trans_ascii.resize((ns * 128) as usize, 0);
            for s_idx in 0..ns {
                for b in 0..128usize {
                    trans_ascii[(s_idx as usize) * 128 + b] =
                        trans_cls[(s_idx * nc) as usize + ascii[b] as usize];
                }
            }
            start_text_a = (start_text_scaled / nc) * 128;
            start_after_a = start_after.iter().map(|&t| (t / nc) * 128).collect();
        }

        Ok(Self {
            pattern: pattern.to_string(),
            dfa: Dfa {
                ncls,
                trans,
                eoi_match,
                start_text: start_text_scaled,
                start_after,
                uses_behind,
                trans_ascii,
                trans_cls,
                start_text_a,
                start_after_a,
                ascii,
                stage1,
                stage2,
            },
        })
    }

    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    pub fn n_states(&self) -> usize {
        self.dfa.eoi_match.len()
    }

    pub fn n_classes(&self) -> usize {
        self.dfa.ncls as usize
    }

    pub fn match_at(&self, text: &[u8], pos: usize) -> i64 {
        let d = &self.dfa;
        let n = text.len();
        let mut best = -1i64;
        let mut q = pos;
        if !d.trans_ascii.is_empty() {
            let mut state = if pos == 0 || !d.uses_behind {
                d.start_text_a
            } else {
                d.start_after_a[d.prev_class(text, pos) as usize]
            };
            while q < n {
                let b = text[q];
                let (t, len) = if b < 0x80 {
                    (d.trans_ascii[state as usize + b as usize], 1usize)
                } else {
                    let (cp, l) = decode_canon(&text[q..]);
                    let cls = d.cls_of(cp);
                    (
                        d.trans_cls[((state >> 7) * d.ncls + cls) as usize],
                        l,
                    )
                };
                if (t & K_MATCH) != 0 {
                    best = q as i64;
                }
                state = t & !K_MATCH;
                if state == 0 {
                    return best;
                }
                q += len;
            }
            if d.eoi_match[(state >> 7) as usize] != 0 {
                best = n as i64;
            }
            return best;
        }
        let mut state = if pos == 0 || !d.uses_behind {
            d.start_text
        } else {
            d.start_after[d.prev_class(text, pos) as usize]
        };
        while q < n {
            let b = text[q];
            let (cls, len) = if b < 0x80 {
                (d.ascii[b as usize] as u32, 1usize)
            } else {
                let (cp, l) = decode_canon(&text[q..]);
                (d.cls_of(cp), l)
            };
            let t = d.trans[state as usize + cls as usize];
            if (t & K_MATCH) != 0 {
                best = q as i64;
            }
            state = t & !K_MATCH;
            if state == 0 {
                return best;
            }
            q += len;
        }
        if d.eoi_match[(state / d.ncls) as usize] != 0 {
            best = n as i64;
        }
        best
    }

    pub fn find_iter(&self, text: &[u8], out: &mut Vec<RadRustTokSpan>) {
        let d = &self.dfa;
        let n = text.len();
        if !d.uses_behind {
            if !d.trans_ascii.is_empty() {
                self.find_iter_fused::<true>(text, n, out);
            } else {
                self.find_iter_fused::<false>(text, n, out);
            }
            return;
        }
        let can_memo = n < (1usize << 32);
        let mut walk_log: Vec<(usize, u32)> = Vec::new();
        let mut dead_states: HashSet<u64> = HashSet::new();
        let dead_key = |bp: usize, st: u32| -> u64 { ((bp as u64) << 32) | (st as u64) };
        let ascii = !d.trans_ascii.is_empty();
        let ta = if ascii { &d.trans_ascii } else { &d.trans };
        let tc = &d.trans_cls;
        let mut pos = 0usize;
        let mut have_prev = false;
        let mut prev_end = 0usize;
        while pos <= n {
            let mut state = if ascii {
                if pos == 0 {
                    d.start_text_a
                } else {
                    d.start_after_a[d.prev_class(text, pos) as usize]
                }
            } else if pos == 0 {
                d.start_text
            } else {
                d.start_after[d.prev_class(text, pos) as usize]
            };
            let mut q = pos;
            let mut best = -1i64;
            let mut walk_steps = 0usize;
            walk_log.clear();
            while q < n {
                if can_memo
                    && best < 0
                    && !dead_states.is_empty()
                    && q > pos
                    && dead_states.contains(&dead_key(q, state))
                {
                    best = -1;
                    state = 0;
                    break;
                }
                if can_memo && best < 0 && q > pos {
                    walk_steps += 1;
                    if walk_steps >= 64 || !dead_states.is_empty() {
                        walk_log.push((q, state));
                    }
                }
                let b = text[q];
                let (t, len) = if b < 0x80 {
                    let t = if ascii {
                        ta[state as usize + b as usize]
                    } else {
                        ta[state as usize + d.ascii[b as usize] as usize]
                    };
                    (t, 1usize)
                } else {
                    let (cp, l) = decode_canon(&text[q..]);
                    let cls = d.cls_of(cp);
                    let t = if ascii {
                        tc[((state >> 7) * d.ncls + cls) as usize]
                    } else {
                        ta[state as usize + cls as usize]
                    };
                    (t, l)
                };
                if (t & K_MATCH) != 0 {
                    best = q as i64;
                    walk_log.clear();
                }
                state = t & !K_MATCH;
                if state == 0 {
                    break;
                }
                q += len;
            }
            if q == n && state != 0 {
                let sid = if ascii {
                    state >> 7
                } else {
                    state / d.ncls
                };
                if d.eoi_match[sid as usize] != 0 {
                    best = n as i64;
                }
            }
            let e = best;
            if e < 0 && !walk_log.is_empty() {
                for &(bp, st) in &walk_log {
                    dead_states.insert(dead_key(bp, st));
                }
            }
            if e >= 0 && !((e as usize) == pos && have_prev && prev_end == pos) {
                let eu = e as usize;
                out.push(RadRustTokSpan {
                    begin: pos as u32,
                    end: eu as u32,
                });
                have_prev = true;
                prev_end = eu;
                if eu > pos {
                    pos = eu;
                    continue;
                }
            }
            if pos >= n {
                break;
            }
            let (_, len) = decode_canon(&text[pos..]);
            if len == 0 {
                break;
            }
            pos += len;
        }
    }

    fn find_iter_fused<const ASCII: bool>(
        &self,
        text: &[u8],
        n: usize,
        out: &mut Vec<RadRustTokSpan>,
    ) {
        let d = &self.dfa;
        let ta = if ASCII { &d.trans_ascii } else { &d.trans };
        let start = if ASCII { d.start_text_a } else { d.start_text };
        let can_memo = n < (1usize << 32);
        let mut walk_log: Vec<(usize, u32)> = Vec::new();
        let mut dead_states: HashSet<u64> = HashSet::new();
        let dead_key = |bp: usize, st: u32| -> u64 { ((bp as u64) << 32) | (st as u64) };
        let mut walk_steps = 0usize;
        let mut pos = 0usize;
        let mut have_prev = false;
        let mut prev_end = 0usize;
        let mut state = start;
        let mut best = -1i64;
        let mut q = 0usize;
        loop {
            let e: i64;
            if q < n {
                if can_memo
                    && best < 0
                    && !dead_states.is_empty()
                    && q > pos
                    && dead_states.contains(&dead_key(q, state))
                {
                    e = -1;
                } else {
                    if can_memo && best < 0 && q > pos {
                        walk_steps += 1;
                        if walk_steps >= 64 || !dead_states.is_empty() {
                            walk_log.push((q, state));
                        }
                    }
                    let b = text[q];
                    let (t, len) = if b < 0x80 {
                        let t = if ASCII {
                            ta[state as usize + b as usize]
                        } else {
                            ta[state as usize + d.ascii[b as usize] as usize]
                        };
                        (t, 1usize)
                    } else {
                        let (cp, l) = decode_canon(&text[q..]);
                        let cls = d.cls_of(cp);
                        let t = if ASCII {
                            d.trans_cls[((state >> 7) * d.ncls + cls) as usize]
                        } else {
                            ta[state as usize + cls as usize]
                        };
                        (t, l)
                    };
                    if (t & K_MATCH) != 0 {
                        best = q as i64;
                        walk_log.clear();
                    }
                    state = t & !K_MATCH;
                    if state != 0 {
                        q += len;
                        continue;
                    }
                    e = best;
                }
            } else {
                let sid = if ASCII {
                    state >> 7
                } else {
                    state / d.ncls
                };
                e = if d.eoi_match[sid as usize] != 0 {
                    n as i64
                } else {
                    best
                };
            }
            if e < 0 && !walk_log.is_empty() {
                for &(bp, st) in &walk_log {
                    dead_states.insert(dead_key(bp, st));
                }
            }
            walk_log.clear();
            walk_steps = 0;
            if e >= 0 && !((e as usize) == pos && have_prev && prev_end == pos) {
                let eu = e as usize;
                out.push(RadRustTokSpan {
                    begin: pos as u32,
                    end: eu as u32,
                });
                have_prev = true;
                prev_end = eu;
                if eu > pos {
                    pos = eu;
                    q = pos;
                    state = start;
                    best = -1;
                    continue;
                }
            }
            if pos >= n {
                break;
            }
            let (_, len) = decode_canon(&text[pos..]);
            if len == 0 {
                break;
            }
            pos += len;
            q = pos;
            state = start;
            best = -1;
        }
    }
}

pub fn tok_split_with_scratch(
    re: &TokRegex,
    text: &[u8],
    behavior: i32,
    invert: bool,
    out: &mut Vec<RadRustTokSpan>,
    matches: &mut Vec<RadRustTokSpan>,
) {
    matches.clear();
    re.find_iter(text, matches);
    tok_split_matches_into(text.len(), matches, behavior, invert, out);
}

pub fn tok_split_matches_into(
    text_len: usize,
    matches: &[RadRustTokSpan],
    behavior: i32,
    invert: bool,
    out: &mut Vec<RadRustTokSpan>,
) {
    let n = text_len as u32;

    if behavior == TOK_SPLIT_ISOLATED {
        let mut prev = 0u32;
        for &x in matches.iter() {
            if x.begin > prev {
                out.push(RadRustTokSpan {
                    begin: prev,
                    end: x.begin,
                });
            }
            if x.end > x.begin {
                out.push(x);
            }
            prev = x.end;
        }
        if prev < n {
            out.push(RadRustTokSpan { begin: prev, end: n });
        }
        return;
    }

    #[derive(Copy, Clone)]
    struct Part {
        b: u32,
        e: u32,
        is_match: bool,
    }
    let mut parts = Vec::with_capacity(matches.len() * 2 + 1);
    let mut prev = 0u32;
    for &x in matches.iter() {
        if x.begin != prev {
            parts.push(Part {
                b: prev,
                e: x.begin,
                is_match: false,
            });
        }
        parts.push(Part {
            b: x.begin,
            e: x.end,
            is_match: true,
        });
        prev = x.end;
    }
    if prev != n {
        parts.push(Part {
            b: prev,
            e: n,
            is_match: false,
        });
    }
    if invert {
        for p in &mut parts {
            p.is_match = !p.is_match;
        }
    }

    #[derive(Copy, Clone)]
    struct Keep {
        b: u32,
        e: u32,
        remove: bool,
    }
    let mut keep: Vec<Keep> = Vec::with_capacity(parts.len());
    match behavior {
        TOK_SPLIT_REMOVED => {
            for &p in &parts {
                keep.push(Keep {
                    b: p.b,
                    e: p.e,
                    remove: p.is_match,
                });
            }
        }
        TOK_SPLIT_CONTIGUOUS => {
            let mut prev_match = false;
            for &p in &parts {
                if p.is_match == prev_match && !keep.is_empty() {
                    keep.last_mut().unwrap().e = p.e;
                } else {
                    keep.push(Keep {
                        b: p.b,
                        e: p.e,
                        remove: false,
                    });
                }
                prev_match = p.is_match;
            }
        }
        TOK_SPLIT_MERGED_PREV => {
            let mut prev_match = false;
            for &p in &parts {
                if p.is_match && !prev_match && !keep.is_empty() {
                    keep.last_mut().unwrap().e = p.e;
                } else {
                    keep.push(Keep {
                        b: p.b,
                        e: p.e,
                        remove: false,
                    });
                }
                prev_match = p.is_match;
            }
        }
        TOK_SPLIT_MERGED_NEXT => {
            let mut prev_match = false;
            for &p in parts.iter().rev() {
                if p.is_match && !prev_match && !keep.is_empty() {
                    keep.last_mut().unwrap().b = p.b;
                } else {
                    keep.push(Keep {
                        b: p.b,
                        e: p.e,
                        remove: false,
                    });
                }
                prev_match = p.is_match;
            }
            keep.reverse();
        }
        _ => {
            for &p in &parts {
                keep.push(Keep {
                    b: p.b,
                    e: p.e,
                    remove: false,
                });
            }
        }
    }
    for k in keep {
        if !k.remove && k.e > k.b {
            out.push(RadRustTokSpan {
                begin: k.b,
                end: k.e,
            });
        }
    }
}

pub fn tok_replace_into(re: &TokRegex, text: &[u8], content: &[u8], out: &mut Vec<u8>) {
    let mut m = Vec::new();
    re.find_iter(text, &mut m);
    tok_replace_matches_into(text, &m, content, out);
}

pub fn tok_replace_matches_into(
    text: &[u8],
    matches: &[RadRustTokSpan],
    content: &[u8],
    out: &mut Vec<u8>,
) {
    let mut prev = 0usize;
    for &x in matches {
        let b = x.begin as usize;
        let e = x.end as usize;
        out.extend_from_slice(&text[prev..b]);
        out.extend_from_slice(content);
        prev = e;
    }
    out.extend_from_slice(&text[prev..]);
}

pub fn utf8_is_canonical(s: &[u8]) -> bool {
    let n = s.len();
    let mut i = 0usize;
    while i < n {
        // SAFETY: `s[i..]` has at least `n - i` readable bytes.
        i += unsafe { first_non_ascii(s[i..].as_ptr(), n - i) };
        if i >= n {
            break;
        }
        let b = s[i];
        if b < 0xC2 {
            return false;
        }
        if b < 0xE0 {
            if i + 1 >= n || (s[i + 1] & 0xC0) != 0x80 {
                return false;
            }
            i += 2;
            continue;
        }
        if b < 0xF0 {
            if i + 2 >= n || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80 {
                return false;
            }
            if b == 0xE0 && s[i + 1] < 0xA0 {
                return false;
            }
            i += 3;
            continue;
        }
        if b < 0xF5 {
            if i + 3 >= n
                || (s[i + 1] & 0xC0) != 0x80
                || (s[i + 2] & 0xC0) != 0x80
                || (s[i + 3] & 0xC0) != 0x80
            {
                return false;
            }
            if b == 0xF0 && s[i + 1] < 0x90 {
                return false;
            }
            if b == 0xF4 && s[i + 1] > 0x8F {
                return false;
            }
            i += 4;
            continue;
        }
        return false;
    }
    true
}

pub fn utf8_canonicalize(s: &[u8], out: &mut Vec<u8>) {
    let n = s.len();
    let cont = |k: usize| k < n && (s[k] & 0xC0) == 0x80;
    let put = |out: &mut Vec<u8>, c: u32| {
        if c < 0x80 {
            out.push(c as u8);
        } else if c < 0x800 {
            out.push((0xC0 | (c >> 6)) as u8);
            out.push((0x80 | (c & 0x3F)) as u8);
        } else if c < 0x10000 {
            out.push((0xE0 | (c >> 12)) as u8);
            out.push((0x80 | ((c >> 6) & 0x3F)) as u8);
            out.push((0x80 | (c & 0x3F)) as u8);
        } else {
            out.push((0xF0 | (c >> 18)) as u8);
            out.push((0x80 | ((c >> 12) & 0x3F)) as u8);
            out.push((0x80 | ((c >> 6) & 0x3F)) as u8);
            out.push((0x80 | (c & 0x3F)) as u8);
        }
    };
    let mut i = 0usize;
    while i < n {
        let b = s[i];
        if b < 0x80 {
            out.push(b);
            i += 1;
            continue;
        }
        if (b & 0x40) == 0 {
            put(out, 0xFFFD);
            i += 1;
            continue;
        }
        if (b & 0x20) == 0 {
            if !cont(i + 1) {
                put(out, 0xFFFD);
                i += 1;
                continue;
            }
            put(
                out,
                (((b & 0x1F) as u32) << 6) | ((s[i + 1] & 0x3F) as u32),
            );
            i += 2;
            continue;
        }
        if (b & 0x10) == 0 {
            if !cont(i + 1) || !cont(i + 2) {
                put(out, 0xFFFD);
                i += 1;
                continue;
            }
            put(
                out,
                (((b & 0x0F) as u32) << 12)
                    | (((s[i + 1] & 0x3F) as u32) << 6)
                    | ((s[i + 2] & 0x3F) as u32),
            );
            i += 3;
            continue;
        }
        if (b & 0x08) == 0 {
            if !cont(i + 1) || !cont(i + 2) || !cont(i + 3) {
                put(out, 0xFFFD);
                i += 1;
                continue;
            }
            let c = (((b & 0x07) as u32) << 18)
                | (((s[i + 1] & 0x3F) as u32) << 12)
                | (((s[i + 2] & 0x3F) as u32) << 6)
                | ((s[i + 3] & 0x3F) as u32);
            if c > K_MAX_CP {
                put(out, 0xFFFD);
                i += 1;
                continue;
            }
            put(out, c);
            i += 4;
            continue;
        }
        put(out, 0xFFFD);
        i += 1;
    }
}

// ================================================================== C FFI

thread_local! {
    static SPLIT_SCRATCH: RefCell<(Vec<RadRustTokSpan>, Vec<RadRustTokSpan>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
    static REPLACE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

pub type RadRustBytesCb = extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize);
pub type RadRustSpansCb = extern "C" fn(ctx: *mut c_void, ptr: *const RadRustTokSpan, len: usize);

/// # Safety
/// `ucd` must point to a valid `RadRustTokUcdRef` whose static tables outlive the process.
/// `pat` must be valid for `pat_len` bytes when `pat_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_regex_compile(
    ucd: *const RadRustTokUcdRef,
    pat: *const u8,
    pat_len: usize,
    out: *mut *mut TokRegex,
    err_cb: Option<RadRustBytesCb>,
    err_ctx: *mut c_void,
) -> i32 {
    if ucd.is_null() || out.is_null() {
        return RAD_E_UNSUPPORTED;
    }
    *out = std::ptr::null_mut();
    let tbl = GLOBAL_UCD.get_or_init(|| TokUcd::from_ffi(&*ucd));
    let pat_bytes = if pat.is_null() || pat_len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(pat, pat_len)
    };
    let pat_str = match std::str::from_utf8(pat_bytes) {
        Ok(s) => s,
        Err(_) => {
            // Let `Parser::decode_pattern` produce the exact byte-offset error message.
            let mut p = Parser::new(pat_bytes, tbl);
            let _ = p.parse();
            if let Some(cb) = err_cb {
                cb(err_ctx, p.err.as_ptr(), p.err.len());
            }
            return RAD_E_UNSUPPORTED;
        }
    };
    match TokRegex::compile_with_ucd(pat_str, tbl) {
        Ok(re) => {
            *out = Box::into_raw(Box::new(re));
            RAD_OK
        }
        Err(why) => {
            if let Some(cb) = err_cb {
                cb(err_ctx, why.as_ptr(), why.len());
            }
            RAD_E_UNSUPPORTED
        }
    }
}

/// # Safety
/// `re` must be null or a pointer returned by `rad_rust_tok_regex_compile`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_regex_free(re: *mut TokRegex) {
    if !re.is_null() {
        drop(Box::from_raw(re));
    }
}

/// # Safety
/// `re` must be null or a valid `TokRegex` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_regex_n_states(re: *const TokRegex) -> usize {
    if re.is_null() {
        0
    } else {
        (*re).n_states()
    }
}

/// # Safety
/// `re` must be null or a valid `TokRegex` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_regex_n_classes(re: *const TokRegex) -> usize {
    if re.is_null() {
        0
    } else {
        (*re).n_classes()
    }
}

/// # Safety
/// `re` must be valid, and `text` valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_regex_match_at(
    re: *const TokRegex,
    text: *const u8,
    len: usize,
    pos: usize,
) -> i64 {
    if re.is_null() {
        return -1;
    }
    let slice = if text.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(text, len)
    };
    (*re).match_at(slice, pos)
}

/// # Safety
/// `re` must be valid, and `text` valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_regex_find_iter(
    re: *const TokRegex,
    text: *const u8,
    len: usize,
    cb: Option<RadRustSpansCb>,
    ctx: *mut c_void,
) {
    if re.is_null() {
        return;
    }
    let slice = if text.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(text, len)
    };
    SPLIT_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let out = &mut buf.0;
        out.clear();
        (*re).find_iter(slice, out);
        if let Some(f) = cb {
            f(ctx, out.as_ptr(), out.len());
        }
    });
}

/// # Safety
/// `re` must be valid, and `text` valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_split(
    re: *const TokRegex,
    text: *const u8,
    len: usize,
    behavior: i32,
    invert: bool,
    cb: Option<RadRustSpansCb>,
    ctx: *mut c_void,
) {
    if re.is_null() {
        return;
    }
    let slice = if text.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(text, len)
    };
    SPLIT_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let (ref mut out, ref mut scratch) = *buf;
        out.clear();
        tok_split_with_scratch(&*re, slice, behavior, invert, out, scratch);
        if let Some(f) = cb {
            f(ctx, out.as_ptr(), out.len());
        }
    });
}

/// # Safety
/// `re` must be valid; `text` and `content` valid for their respective lengths.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_replace(
    re: *const TokRegex,
    text: *const u8,
    text_len: usize,
    content: *const u8,
    content_len: usize,
    cb: Option<RadRustBytesCb>,
    ctx: *mut c_void,
) {
    if re.is_null() {
        return;
    }
    let t = if text.is_null() || text_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(text, text_len)
    };
    let c = if content.is_null() || content_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(content, content_len)
    };
    REPLACE_SCRATCH.with(|cell| {
        let mut out = cell.borrow_mut();
        out.clear();
        tok_replace_into(&*re, t, c, &mut out);
        if let Some(f) = cb {
            f(ctx, out.as_ptr(), out.len());
        }
    });
}

/// # Safety
/// `matches` must be valid for `n_matches` spans when `n_matches > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_split_matches(
    text_len: usize,
    matches: *const RadRustTokSpan,
    n_matches: usize,
    behavior: i32,
    invert: bool,
    cb: Option<RadRustSpansCb>,
    ctx: *mut c_void,
) {
    let ms = if matches.is_null() || n_matches == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(matches, n_matches)
    };
    SPLIT_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let (ref mut out, _) = *buf;
        out.clear();
        tok_split_matches_into(text_len, ms, behavior, invert, out);
        if let Some(f) = cb {
            f(ctx, out.as_ptr(), out.len());
        }
    });
}

/// # Safety
/// `text`, `matches`, and `content` must be valid for their respective lengths when non-empty.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tok_replace_matches(
    text: *const u8,
    text_len: usize,
    matches: *const RadRustTokSpan,
    n_matches: usize,
    content: *const u8,
    content_len: usize,
    cb: Option<RadRustBytesCb>,
    ctx: *mut c_void,
) {
    let t = if text.is_null() || text_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(text, text_len)
    };
    let ms = if matches.is_null() || n_matches == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(matches, n_matches)
    };
    let c = if content.is_null() || content_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(content, content_len)
    };
    REPLACE_SCRATCH.with(|cell| {
        let mut out = cell.borrow_mut();
        out.clear();
        tok_replace_matches_into(t, ms, c, &mut out);
        if let Some(f) = cb {
            f(ctx, out.as_ptr(), out.len());
        }
    });
}

/// # Safety
/// `s` must be valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_utf8_is_canonical(s: *const u8, len: usize) -> bool {
    let slice = if s.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(s, len)
    };
    utf8_is_canonical(slice)
}

/// # Safety
/// `s` must be valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_utf8_canonicalize(
    s: *const u8,
    len: usize,
    cb: Option<RadRustBytesCb>,
    ctx: *mut c_void,
) {
    let slice = if s.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(s, len)
    };
    REPLACE_SCRATCH.with(|cell| {
        let mut out = cell.borrow_mut();
        out.clear();
        utf8_canonicalize(slice, &mut out);
        if let Some(f) = cb {
            f(ctx, out.as_ptr(), out.len());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ucd() -> TokUcd {
        // Minimal UCD covering ASCII letters, digits, whitespace, and punctuation for unit tests.
        let gc_runs = &[
            (0x00, gc::CC),
            (0x20, gc::ZS),
            (0x21, gc::PO),
            (0x24, gc::SC),
            (0x30, gc::ND),
            (0x3A, gc::PO),
            (0x41, gc::LU),
            (0x5B, gc::PS),
            (0x61, gc::LL),
            (0x7B, gc::PS),
            (0x7F, gc::CC),
            (0x80, gc::CN),
        ];
        let ws = &[(0x09, 0x0D), (0x20, 0x20)];
        let digit = &[(0x30, 0x39)];
        let word = &[
            (0x30, 0x39),
            (0x41, 0x5A),
            (0x5F, 0x5F),
            (0x61, 0x7A),
        ];
        let orbits: &[&[u32]] = &[
            &[b's' as u32, b'S' as u32, 0x017F],
            &[b't' as u32, b'T' as u32],
            &[b'a' as u32, b'A' as u32],
        ];
        TokUcd::from_parts(gc_runs, ws, digit, word, word, &[], orbits, &[0x00DF])
    }

    #[test]
    fn compile_and_split_basic() {
        let ucd = test_ucd();
        let re = TokRegex::compile_with_ucd(
            r"(?i:'s|'t)| ?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
            &ucd,
        )
        .unwrap();
        let text = b"Hello'S world1234  \nx  \n";
        let mut out = Vec::new();
        let mut sc = Vec::new();
        tok_split_with_scratch(&re, text, TOK_SPLIT_ISOLATED, false, &mut out, &mut sc);
        let pieces: Vec<&str> = out
            .iter()
            .map(|s| std::str::from_utf8(&text[s.begin as usize..s.end as usize]).unwrap())
            .collect();
        assert_eq!(pieces, vec!["Hello", "'S", " world", "123", "4", "  ", "\n", "x", "  \n"]);
    }

    #[test]
    fn lookbehind_and_refusals() {
        let ucd = test_ucd();
        let re = TokRegex::compile_with_ucd(r"(?<=a)b+", &ucd).unwrap();
        assert_eq!(re.match_at(b"abb", 1), 3);
        assert_eq!(re.match_at(b"xbb", 1), -1);

        let err = TokRegex::compile_with_ucd(r"\d{1,3}(?=(?:\d{3})*\b)", &ucd)
            .err()
            .unwrap();
        assert!(err.contains("lookaround"), "err={err}");

        let err2 = TokRegex::compile_with_ucd(r"(?i:ß)", &ucd).err().unwrap();
        assert!(err2.contains("multi-codepoint"), "err2={err2}");
    }

    #[test]
    fn canonical_utf8_roundtrip() {
        assert!(utf8_is_canonical(b"hello \xE2\x82\xAC"));
        assert!(!utf8_is_canonical(b"\xC0\xAF"));
        assert!(!utf8_is_canonical(b"\xFF"));
        let mut out = Vec::new();
        utf8_canonicalize(b"a\xFF\xC0\xAFb", &mut out);
        assert_eq!(out, b"a\xEF\xBF\xBD\x2Fb");
    }

    #[test]
    fn split_behaviors_and_replace() {
        let ucd = test_ucd();
        let re = TokRegex::compile_with_ucd(r"\s+", &ucd).unwrap();
        let text = b"a  b ";
        let mut out = Vec::new();
        let mut sc = Vec::new();
        tok_split_with_scratch(&re, text, TOK_SPLIT_REMOVED, false, &mut out, &mut sc);
        assert_eq!(
            out,
            vec![
                RadRustTokSpan { begin: 0, end: 1 },
                RadRustTokSpan { begin: 3, end: 4 }
            ]
        );
        out.clear();
        tok_split_with_scratch(&re, text, TOK_SPLIT_MERGED_PREV, false, &mut out, &mut sc);
        assert_eq!(
            out,
            vec![
                RadRustTokSpan { begin: 0, end: 3 },
                RadRustTokSpan { begin: 3, end: 5 }
            ]
        );
        let mut rep = Vec::new();
        tok_replace_into(&re, text, b"_", &mut rep);
        assert_eq!(rep, b"a_b_");
    }
}
