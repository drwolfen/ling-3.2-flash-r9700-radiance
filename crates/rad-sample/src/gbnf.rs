//! GBNF grammar element parser, epsilon closure, left-recursion check,
//! stack-set automaton, precomputed mask plan, and stateful grammar machine,
//! mirroring `core/sample/gbnf.h`, `core/sample/gbnf_internal.h`,
//! `core/sample/gbnf.cpp`, and `core/sample/gbnf_mask.cpp`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{c_char, c_void, CStr};
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rad_core::{
    RAD_E_FORMAT, RAD_E_FULL, RAD_E_INVAL, RAD_E_NOTFOUND, RAD_E_SHAPE, RAD_E_STATE,
    RAD_E_UNSUPPORTED, RAD_OK,
};

use crate::gbnf_trie::{
    build_vocab_index_raw, decode_utf8, decode_utf8_one, GbnfVocabIndex, PartialUtf8,
    RadRustGbnfVocabInfo, TokenTrie, TrieEntry, TrieNode, TRIE_NONE,
};
use crate::word_scan::{WordScanner, WordScannerState, WORD_SCANNER_NPOS};

// ============================================================================
// Bounds ("what a grammar may cost", gbnf_internal.h)
// ============================================================================

pub const K_MAX_COMPILE_BYTES: u64 = 32 << 20;
pub const K_MAX_NESTING: u32 = 256;
pub const K_MAX_STACKS: usize = 1 << 14;
pub const K_MAX_SET_ELEMS: usize = 1 << 18;
pub const K_MAX_CLOSURE_WORK: usize = 1 << 20;
pub const K_STACK_COST: u64 = 64;
pub const K_MAX_OP_WORK: u64 = 1 << 29;
pub const K_MAX_COMPILE_WORK: u64 = 1 << 32;
pub const K_MAX_PLAN_BYTES: usize = 64 << 20;
pub const K_MAX_PINNED_BYTES: usize = 256 << 20;
pub const K_MAX_DFA_ELEMS: usize = 1 << 22;
pub const K_MAX_DFA_WALK_ELEMS: usize = 1 << 23;

const K_NONE: u32 = u32::MAX;
const K_UNBUILT: i32 = -2;
const K_MAX_REM_ENTRIES: usize = 1 << 13;
const K_MAX_REM_NODES: usize = 1 << 13;
const K_ABORT_REM_TOKENS: u64 = 1 << 15;
const K_MAX_KEY_DEPTH: u16 = 12;

/// Returns the number of `u32` bitmask words needed for `n_vocab` tokens.
#[inline]
pub fn bitmask_words(n_vocab: i64) -> i64 {
    (n_vocab + 31) / 32
}

// ============================================================================
// Grammar elements
// ============================================================================

/// Grammar element opcode matching `rad::GreType` in `core/sample/gbnf.h`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GreType {
    GreEnd = 0,
    GreAlt = 1,
    GreRuleRef = 2,
    GreChar = 3,
    GreCharNot = 4,
    GreCharRngUpper = 5,
    GreCharAlt = 6,
    GreCharAny = 7,
    GreToken = 8,
    GreTokenNot = 9,
}

pub use GreType::{
    GreAlt as GRE_ALT, GreChar as GRE_CHAR, GreCharAlt as GRE_CHAR_ALT, GreCharAny as GRE_CHAR_ANY,
    GreCharNot as GRE_CHAR_NOT, GreCharRngUpper as GRE_CHAR_RNG_UPPER, GreEnd as GRE_END,
    GreRuleRef as GRE_RULE_REF, GreToken as GRE_TOKEN, GreTokenNot as GRE_TOKEN_NOT,
};

/// Single compiled grammar element matching `rad::GbnfElement`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GbnfElement {
    pub elem_type: GreType,
    pub value: u32,
}

pub type GbnfRule = Vec<GbnfElement>;
pub type GbnfRules = Vec<GbnfRule>;
/// Stack of element indices into `GbnfRuleSet::elems`.
pub type GbnfStack = Vec<u32>;
pub type GbnfStacks = Vec<GbnfStack>;

/// Contiguous rule arena. Stacks hold `u32` element indices into `elems`.
#[derive(Clone, Debug, Default)]
pub struct GbnfRuleSet {
    pub elems: Vec<GbnfElement>,
    pub start: Vec<u32>,
}

impl GbnfRuleSet {
    pub fn from_rules(rules: &[GbnfRule]) -> Self {
        let mut set = Self::default();
        for r in rules {
            set.start.push(set.elems.len() as u32);
            set.elems.extend_from_slice(r);
        }
        set
    }

    #[inline]
    pub fn rule_start(&self, id: usize) -> u32 {
        self.start[id]
    }

    #[inline]
    pub fn rule_end(&self, id: usize) -> u32 {
        if id + 1 < self.start.len() {
            self.start[id + 1]
        } else {
            self.elems.len() as u32
        }
    }

    #[inline]
    pub fn n_rules(&self) -> usize {
        self.start.len()
    }
}

#[inline]
pub fn is_end_of_sequence(elems: &[GbnfElement], pos: u32) -> bool {
    matches!(
        elems[pos as usize].elem_type,
        GreType::GreEnd | GreType::GreAlt
    )
}

#[inline]
pub fn is_char_elem(e: &GbnfElement) -> bool {
    matches!(
        e.elem_type,
        GreType::GreChar | GreType::GreCharNot | GreType::GreCharAny
    )
}

#[inline]
pub fn is_token_elem(e: &GbnfElement) -> bool {
    matches!(e.elem_type, GreType::GreToken | GreType::GreTokenNot)
}

#[inline]
pub fn match_char(elems: &[GbnfElement], mut pos: u32, chr: u32) -> (bool, u32) {
    let mut found = false;
    let is_positive = matches!(
        elems[pos as usize].elem_type,
        GreType::GreChar | GreType::GreCharAny
    );
    loop {
        let i = pos as usize;
        if elems[i + 1].elem_type == GreType::GreCharRngUpper {
            found = found || (elems[i].value <= chr && chr <= elems[i + 1].value);
            pos += 2;
        } else if elems[i].elem_type == GreType::GreCharAny {
            found = true;
            pos += 1;
        } else {
            found = found || elems[i].value == chr;
            pos += 1;
        }
        if elems[pos as usize].elem_type != GreType::GreCharAlt {
            break;
        }
    }
    (found == is_positive, pos)
}

#[inline]
pub fn match_partial_char(elems: &[GbnfElement], mut pos: u32, partial: PartialUtf8) -> bool {
    let is_positive = matches!(
        elems[pos as usize].elem_type,
        GreType::GreChar | GreType::GreCharAny
    );
    let partial_value = partial.value;
    let n_remain = partial.n_remain;
    if n_remain < 0 || (n_remain == 1 && partial_value < 2) {
        return false;
    }

    let shift = (n_remain * 6) as u32;
    let mut low = partial_value << shift;
    let mut high = low | ((1u32 << shift) - 1);
    if low == 0 {
        if n_remain == 2 {
            low = 1 << 11;
        } else if n_remain == 3 {
            low = 1 << 16;
        }
    }
    if n_remain == 2 && partial_value == 0xD {
        high = 0xD7FF;
    }
    if high > 0x10FFFF {
        high = 0x10FFFF;
    }
    if low > high || (low >= 0xD800 && high <= 0xDFFF) {
        return false;
    }

    if is_positive {
        loop {
            let i = pos as usize;
            if elems[i + 1].elem_type == GreType::GreCharRngUpper {
                if elems[i].value <= elems[i + 1].value && elems[i].value <= high && low <= elems[i + 1].value {
                    return true;
                }
                pos += 2;
            } else if elems[i].elem_type == GreType::GreCharAny {
                return true;
            } else {
                if low <= elems[i].value && elems[i].value <= high {
                    return true;
                }
                pos += 1;
            }
            if elems[pos as usize].elem_type != GreType::GreCharAlt {
                break;
            }
        }
        return false;
    }

    // Negated class (GRE_CHAR_NOT): admissible iff at least one valid scalar code point in
    // [low, high] (excluding UTF-16 surrogates 0xD800..=0xDFFF) is NOT covered by excluded intervals.
    let mut excl: Vec<(u32, u32)> = Vec::new();
    loop {
        let i = pos as usize;
        let (a, b) = if elems[i + 1].elem_type == GreType::GreCharRngUpper {
            pos += 2;
            (elems[i].value, elems[i + 1].value)
        } else if elems[i].elem_type == GreType::GreCharAny {
            return false;
        } else {
            pos += 1;
            (elems[i].value, elems[i].value)
        };
        if a <= b && a <= high && low <= b {
            excl.push((a.max(low), b.min(high)));
        }
        if elems[pos as usize].elem_type != GreType::GreCharAlt {
            break;
        }
    }
    if excl.is_empty() {
        return true;
    }
    if low <= 0xDFFF && 0xD800 <= high {
        excl.push((low.max(0xD800), high.min(0xDFFF)));
    }
    excl.sort_unstable();
    let mut cur = low;
    for (a, b) in excl {
        if a > cur {
            return true;
        }
        if b >= high {
            return false;
        }
        if b + 1 > cur {
            cur = b + 1;
        }
    }
    true
}

#[inline]
pub fn char_range_len(elems: &[GbnfElement], pos: u32) -> usize {
    (match_char(elems, pos, 0).1 - pos) as usize
}

#[inline]
pub fn match_token(e: &GbnfElement, token: i32) -> bool {
    match e.elem_type {
        GreType::GreToken => e.value == token as u32,
        GreType::GreTokenNot => e.value != token as u32,
        _ => false,
    }
}

// ============================================================================
// Bounds & Stack closure machinery
// ============================================================================

#[derive(Clone, Debug)]
pub struct GbnfLimit {
    pub msg: String,
    pub status: i32,
}

impl GbnfLimit {
    fn limit(msg: impl Into<String>) -> Self {
        Self {
            msg: msg.into(),
            status: RAD_E_FULL,
        }
    }
}

fn set_limit_err() -> GbnfLimit {
    GbnfLimit::limit(format!(
        "the grammar's parse forks into more than {K_MAX_STACKS} stacks or {K_MAX_SET_ELEMS} stack elements at one position"
    ))
}

#[derive(Clone, Debug)]
pub struct OpWork {
    pub used: u64,
    pub limit: u64,
}

impl Default for OpWork {
    fn default() -> Self {
        Self {
            used: 0,
            limit: K_MAX_OP_WORK,
        }
    }
}

impl OpWork {
    pub fn with_limit(limit: u64) -> Self {
        Self { used: 0, limit }
    }

    #[inline]
    pub fn add(&mut self, n: u64) -> Result<(), GbnfLimit> {
        self.used = self.used.saturating_add(n);
        if self.used > self.limit {
            return Err(GbnfLimit::limit(format!(
                "the grammar needs more than {} units of stack work at one position",
                self.limit
            )));
        }
        Ok(())
    }
}

#[inline]
pub fn stack_hash(s: &[u32]) -> u64 {
    let mut h = 1469598103934665603u64;
    for &e in s {
        h ^= e as u64;
        h = h.wrapping_mul(1099511628211u64);
    }
    h ^ (s.len() as u64)
}

pub struct SetBuild<'a> {
    pub work: &'a mut OpWork,
    pub stacks: usize,
    pub elems: usize,
    pub seen: HashSet<GbnfStack>,
    pub seen_elems: usize,
    index: HashMap<u64, Vec<usize>>,
}

impl<'a> SetBuild<'a> {
    const K_INDEX_FROM: usize = 16;

    pub fn new(work: &'a mut OpWork) -> Self {
        Self {
            work,
            stacks: 0,
            elems: 0,
            seen: HashSet::new(),
            seen_elems: 0,
            index: HashMap::new(),
        }
    }

    fn add(&mut self, stack_size: usize) -> Result<(), GbnfLimit> {
        self.stacks += 1;
        self.elems += stack_size + 1;
        if self.stacks > K_MAX_STACKS || self.elems > K_MAX_SET_ELEMS {
            return Err(set_limit_err());
        }
        Ok(())
    }

    pub fn insert(&mut self, out: &mut GbnfStacks, s: GbnfStack) -> Result<(), GbnfLimit> {
        self.work.add((s.len() as u64) + K_STACK_COST / 4)?;
        if self.index.is_empty() && out.len() < Self::K_INDEX_FROM {
            if out.iter().any(|existing| *existing == s) {
                return Ok(());
            }
        } else {
            if self.index.is_empty() {
                for (i, st) in out.iter().enumerate() {
                    self.index.entry(stack_hash(st)).or_default().push(i);
                }
            }
            let h = stack_hash(&s);
            if let Some(bucket) = self.index.get(&h) {
                for &idx in bucket {
                    if out[idx] == s {
                        return Ok(());
                    }
                }
            }
            self.index.entry(h).or_default().push(out.len());
        }
        self.add(s.len())?;
        out.push(s);
        Ok(())
    }
}

/// Epsilon closure: expands `stack` until every top element is a terminal or
/// the stack is empty.
pub fn advance_stack(
    rules: &GbnfRuleSet,
    stack: GbnfStack,
    out: &mut GbnfStacks,
    build: &mut SetBuild<'_>,
) -> Result<(), GbnfLimit> {
    let too_wide = || {
        GbnfLimit::limit(format!(
            "the grammar's rule references expand past {K_MAX_CLOSURE_WORK} stack elements at one position"
        ))
    };

    let mut todo = vec![stack];
    let mut pushed = todo[0].len() + 1;
    build.work.add((todo[0].len() as u64) + K_STACK_COST)?;

    while let Some(curr) = todo.pop() {
        if !build.seen.insert(curr.clone()) {
            continue;
        }
        build.seen_elems += curr.len() + 1;
        if build.seen_elems > K_MAX_CLOSURE_WORK {
            return Err(too_wide());
        }

        if curr.is_empty() {
            build.insert(out, curr)?;
            continue;
        }

        let pos = *curr.last().unwrap();
        let el = rules.elems[pos as usize];
        match el.elem_type {
            GreType::GreRuleRef => {
                let mut subpos = rules.rule_start(el.value as usize);
                loop {
                    pushed += curr.len() + 1;
                    if pushed > K_MAX_CLOSURE_WORK {
                        return Err(too_wide());
                    }
                    build.work.add((curr.len() as u64) + K_STACK_COST)?;
                    let mut next = curr[..curr.len() - 1].to_vec();
                    if !is_end_of_sequence(&rules.elems, pos + 1) {
                        next.push(pos + 1);
                    }
                    if !is_end_of_sequence(&rules.elems, subpos) {
                        next.push(subpos);
                    }
                    todo.push(next);

                    while !is_end_of_sequence(&rules.elems, subpos) {
                        subpos += 1;
                    }
                    if rules.elems[subpos as usize].elem_type == GreType::GreAlt {
                        subpos += 1;
                    } else {
                        break;
                    }
                }
            }
            GreType::GreChar
            | GreType::GreCharNot
            | GreType::GreCharAny
            | GreType::GreToken
            | GreType::GreTokenNot => {
                build.insert(out, curr)?;
            }
            other => {
                return Err(GbnfLimit {
                    msg: format!(
                        "gbnf: stack left on element type {}, which cannot be a stack top",
                        other as u32
                    ),
                    status: RAD_E_STATE,
                });
            }
        }
    }
    Ok(())
}

/// Detects left recursion using a fixed-point nullability pass + iterative
/// Tarjan SCC over the left-corner graph.
pub fn find_left_recursion(rules: &[GbnfRule]) -> Option<usize> {
    let n = rules.len();
    let mut nullable = vec![false; n];
    let mut alt_owner = Vec::<u32>::new();
    let mut alt_pending = Vec::<u32>::new();
    let mut work = Vec::<u32>::new();
    let mut waiting = vec![Vec::<u32>::new(); n];

    for (r, rule) in rules.iter().enumerate() {
        let mut i = 0usize;
        while i < rule.len() {
            let mut terminal = false;
            let mut refs = 0u32;
            let mut j = i;
            while !matches!(rule[j].elem_type, GreType::GreEnd | GreType::GreAlt) {
                if rule[j].elem_type == GreType::GreRuleRef {
                    refs += 1;
                } else {
                    terminal = true;
                }
                j += 1;
            }
            if !terminal {
                if refs == 0 {
                    if !nullable[r] {
                        nullable[r] = true;
                        work.push(r as u32);
                    }
                } else {
                    let a = alt_owner.len() as u32;
                    alt_owner.push(r as u32);
                    alt_pending.push(refs);
                    for elem in &rule[i..j] {
                        waiting[elem.value as usize].push(a);
                    }
                }
            }
            i = j + 1;
            if rule[j].elem_type == GreType::GreEnd {
                break;
            }
        }
    }

    while let Some(s) = work.pop() {
        for &a in &waiting[s as usize] {
            alt_pending[a as usize] -= 1;
            if alt_pending[a as usize] != 0 {
                continue;
            }
            let r = alt_owner[a as usize];
            if !nullable[r as usize] {
                nullable[r as usize] = true;
                work.push(r);
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Edge {
        to: u32,
        grows: bool,
    }
    let mut edge_off = vec![0usize; n + 1];
    let mut edges = Vec::<Edge>::new();

    for (r, rule) in rules.iter().enumerate() {
        let mut open = true;
        for (i, e) in rule.iter().enumerate() {
            if matches!(e.elem_type, GreType::GreEnd | GreType::GreAlt) {
                open = true;
                continue;
            }
            if !open {
                continue;
            }
            if e.elem_type != GreType::GreRuleRef {
                open = false;
                continue;
            }
            let grows = !matches!(rule[i + 1].elem_type, GreType::GreEnd | GreType::GreAlt);
            edges.push(Edge { to: e.value, grows });
            if !nullable[e.value as usize] {
                open = false;
            }
        }
        edge_off[r + 1] = edges.len();
    }

    let mut idx = vec![-1i32; n];
    let mut low = vec![0i32; n];
    let mut comp = vec![-1i32; n];
    let mut on_stack = vec![false; n];
    let mut scc = Vec::<u32>::new();
    struct Frame {
        v: u32,
        e: usize,
    }
    let mut call = Vec::<Frame>::new();
    let mut counter = 0i32;
    let mut n_comp = 0i32;

    for root in 0..n {
        if idx[root] >= 0 {
            continue;
        }
        idx[root] = counter;
        low[root] = counter;
        counter += 1;
        scc.push(root as u32);
        on_stack[root] = true;
        call.push(Frame {
            v: root as u32,
            e: edge_off[root],
        });

        while let Some(top) = call.last_mut() {
            let v = top.v;
            if top.e < edge_off[v as usize + 1] {
                let w = edges[top.e].to;
                top.e += 1;
                if idx[w as usize] < 0 {
                    idx[w as usize] = counter;
                    low[w as usize] = counter;
                    counter += 1;
                    scc.push(w);
                    on_stack[w as usize] = true;
                    call.push(Frame {
                        v: w,
                        e: edge_off[w as usize],
                    });
                } else if on_stack[w as usize] {
                    low[v as usize] = low[v as usize].min(idx[w as usize]);
                }
                continue;
            }
            call.pop();
            if let Some(parent) = call.last() {
                low[parent.v as usize] = low[parent.v as usize].min(low[v as usize]);
            }
            if low[v as usize] == idx[v as usize] {
                loop {
                    let w = scc.pop().unwrap();
                    on_stack[w as usize] = false;
                    comp[w as usize] = n_comp;
                    if w == v {
                        break;
                    }
                }
                n_comp += 1;
            }
        }
    }

    for r in 0..n {
        for edge in &edges[edge_off[r]..edge_off[r + 1]] {
            if edge.grows && comp[edge.to as usize] == comp[r] {
                return Some(r);
            }
        }
    }
    None
}

// ============================================================================
// GBNF Parser
// ============================================================================

/// Optional tokenizer interface for `<token>` literals inside GBNF rules.
pub trait VocabTokenizer {
    fn tokenize(&self, text: &str, out: &mut Vec<i32>) -> i32;
}

impl VocabTokenizer for crate::gbnf_trie::OwnedVocab {
    fn tokenize(&self, text: &str, out: &mut Vec<i32>) -> i32 {
        use crate::gbnf_trie::VocabSource;
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let mut best: i32 = -1;
            let mut best_len = 0usize;
            for id in 0..self.n_tokens() {
                let p = self.token_piece(id);
                if p.is_empty() || p.len() <= best_len {
                    continue;
                }
                if bytes[pos..].starts_with(p) {
                    best = id;
                    best_len = p.len();
                }
            }
            if best < 0 {
                return RAD_E_NOTFOUND;
            }
            out.push(best);
            pos += best_len;
        }
        RAD_OK
    }
}

const K_SYMBOL_OVERHEAD: u64 = 64 + size_of::<GbnfRule>() as u64;

fn where_snippet(src: &[u8], pos: usize) -> String {
    let mut n = 0usize;
    while pos + n < src.len() && src[pos + n] != b'\n' && src[pos + n] != b'\r' && n < 40 {
        n += 1;
    }
    let cut = pos + n < src.len() && src[pos + n] != b'\n' && src[pos + n] != b'\r';
    if cut {
        while n > 0 && (src[pos + n] & 0xC0) == 0x80 {
            n -= 1;
        }
    }
    let mut s = String::from_utf8_lossy(&src[pos..pos + n]).into_owned();
    if cut {
        s.push_str("...");
    }
    s
}

#[inline]
fn is_digit_byte(b: u8) -> bool {
    b.is_ascii_digit()
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-'
}

fn parse_hex(src: &[u8], pos: usize, size: usize) -> Result<(u32, usize), String> {
    let mut cur = pos;
    let end = (pos + size).min(src.len());
    let mut value = 0u32;
    while cur < end {
        let c = src[cur];
        let digit = match c {
            b'a'..=b'f' => (c - b'a' + 10) as u32,
            b'A'..=b'F' => (c - b'A' + 10) as u32,
            b'0'..=b'9' => (c - b'0') as u32,
            _ => break,
        };
        value = (value << 4) + digit;
        cur += 1;
    }
    if cur != pos + size {
        return Err(format!(
            "expecting {size} hex chars at {}",
            where_snippet(src, pos)
        ));
    }
    Ok((value, cur))
}

fn parse_space(src: &[u8], mut pos: usize, newline_ok: bool) -> usize {
    while pos < src.len() {
        let b = src[pos];
        if b == b' ' || b == b'\t' || (newline_ok && (b == b'\r' || b == b'\n')) {
            pos += 1;
        } else if b == b'#' {
            while pos < src.len() && src[pos] != b'\r' && src[pos] != b'\n' {
                pos += 1;
            }
        } else {
            break;
        }
    }
    pos
}

fn parse_name(src: &[u8], pos: usize) -> Result<usize, String> {
    let mut cur = pos;
    while cur < src.len() && is_word_byte(src[cur]) {
        cur += 1;
    }
    if cur == pos {
        return Err(format!("expecting name at {}", where_snippet(src, pos)));
    }
    Ok(cur)
}

fn parse_int(src: &[u8], pos: usize) -> Result<usize, String> {
    let mut cur = pos;
    while cur < src.len() && is_digit_byte(src[cur]) {
        cur += 1;
    }
    if cur == pos {
        return Err(format!("expecting integer at {}", where_snippet(src, pos)));
    }
    Ok(cur)
}

fn parse_count(src: &[u8], start: usize, end: usize) -> Result<u64, String> {
    let mut v = 0u64;
    for &b in &src[start..end] {
        v = v
            .checked_mul(10)
            .and_then(|x| x.checked_add((b - b'0') as u64))
            .filter(|&x| x != u64::MAX)
            .ok_or_else(|| {
                format!(
                    "repetition count {} is past what any grammar can expand to",
                    String::from_utf8_lossy(&src[start..end])
                )
            })?;
    }
    Ok(v)
}

fn parse_char(src: &[u8], pos: usize) -> Result<(u32, usize), String> {
    if pos >= src.len() {
        return Err("unexpected end of input".to_string());
    }
    if src[pos] == b'\\' {
        let esc = src.get(pos + 1).copied().unwrap_or(0);
        match esc {
            b'x' => parse_hex(src, pos + 2, 2),
            b'u' => parse_hex(src, pos + 2, 4),
            b'U' => parse_hex(src, pos + 2, 8),
            b't' => Ok((b'\t' as u32, pos + 2)),
            b'r' => Ok((b'\r' as u32, pos + 2)),
            b'n' => Ok((b'\n' as u32, pos + 2)),
            b'\\' | b'"' | b'[' | b']' => Ok((esc as u32, pos + 2)),
            _ => Err(format!("unknown escape at {}", where_snippet(src, pos))),
        }
    } else {
        let (cp, used) = decode_utf8_one(&src[pos..])?;
        Ok((cp, pos + used))
    }
}

fn parse_token(
    vocab: Option<&dyn VocabTokenizer>,
    src: &[u8],
    pos: usize,
) -> Result<(u32, usize), String> {
    let mut cur = pos;
    if src.get(cur) != Some(&b'<') {
        return Err(format!("expecting '<' at {}", where_snippet(src, cur)));
    }
    cur += 1;

    if src.get(cur) == Some(&b'[') {
        cur += 1;
        let int_end = parse_int(src, cur)?;
        let id_str = std::str::from_utf8(&src[cur..int_end]).map_err(|_| "invalid token id")?;
        let id: u32 = id_str
            .parse()
            .map_err(|_| format!("token id out of range at {}", where_snippet(src, cur)))?;
        cur = int_end;
        if src.get(cur) != Some(&b']') {
            return Err(format!("expecting ']' at {}", where_snippet(src, cur)));
        }
        cur += 1;
        if src.get(cur) != Some(&b'>') {
            return Err(format!("expecting '>' at {}", where_snippet(src, cur)));
        }
        cur += 1;
        return Ok((id, cur));
    }

    let Some(vocab) = vocab else {
        return Err(format!(
            "no vocabulary to parse token at {}",
            where_snippet(src, pos)
        ));
    };

    while cur < src.len() && src[cur] != b'>' {
        cur += 1;
    }
    if src.get(cur) != Some(&b'>') {
        return Err(format!("expecting '>' at {}", where_snippet(src, cur)));
    }
    cur += 1;

    let text = std::str::from_utf8(&src[pos..cur])
        .map_err(|_| "invalid UTF-8 in token literal".to_string())?;
    let mut toks = Vec::new();
    if vocab.tokenize(text, &mut toks) < 0 || toks.len() != 1 {
        return Err(format!(
            "invalid token '{text}' (must be exactly one token)"
        ));
    }
    Ok((toks[0] as u32, cur))
}

/// Recursive-descent GBNF grammar parser with bounded expansion and shared
/// bounded-repetition rule chains.
#[derive(Default)]
pub struct GbnfParser {
    symbol_ids: BTreeMap<String, u32>,
    rules: GbnfRules,
    budget_used: u64,
    depth: u32,
    rep_links: BTreeMap<Vec<(u32, u32)>, Vec<u32>>,
}

impl GbnfParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn symbol_ids(&self) -> &BTreeMap<String, u32> {
        &self.symbol_ids
    }

    pub fn rules(&self) -> &GbnfRules {
        &self.rules
    }

    fn charge(&mut self, bytes: u64) -> Result<(), String> {
        if bytes > K_MAX_COMPILE_BYTES - self.budget_used {
            return Err(format!(
                "the grammar expands past {} MiB when compiled; reduce its repetition counts or the size of what they repeat",
                K_MAX_COMPILE_BYTES >> 20
            ));
        }
        self.budget_used += bytes;
        Ok(())
    }

    fn get_symbol_id(&mut self, name: &str) -> Result<u32, String> {
        if let Some(&id) = self.symbol_ids.get(name) {
            return Ok(id);
        }
        let next_id = self.symbol_ids.len() as u32;
        self.charge(name.len() as u64 + K_SYMBOL_OVERHEAD)?;
        self.symbol_ids.insert(name.to_string(), next_id);
        Ok(next_id)
    }

    fn generate_symbol_id(&mut self, base: &str) -> Result<u32, String> {
        self.charge(base.len() as u64 + 12 + K_SYMBOL_OVERHEAD)?;
        let next_id = self.symbol_ids.len() as u32;
        self.symbol_ids.insert(format!("{base}_{next_id}"), next_id);
        Ok(next_id)
    }

    fn add_rule(&mut self, id: u32, rule: GbnfRule) {
        let uid = id as usize;
        if self.rules.len() <= uid {
            self.rules.resize_with(uid + 1, Vec::new);
        }
        self.rules[uid] = rule;
    }

    pub fn parse(
        &mut self,
        src: &str,
        vocab: Option<&dyn VocabTokenizer>,
    ) -> Result<(), (i32, String)> {
        self.symbol_ids.clear();
        self.rules.clear();
        self.budget_used = 0;
        self.rep_links.clear();
        self.depth = 0;

        let bytes = src.as_bytes();
        let mut run = || -> Result<(), String> {
            let mut pos = parse_space(bytes, 0, true);
            while pos < bytes.len() {
                pos = self.parse_rule(bytes, pos, vocab)?;
            }

            for rule in &self.rules {
                if rule.is_empty() {
                    return Err("undefined rule".to_string());
                }
                for e in rule {
                    if e.elem_type != GreType::GreRuleRef {
                        continue;
                    }
                    let uid = e.value as usize;
                    if uid < self.rules.len() && !self.rules[uid].is_empty() {
                        continue;
                    }
                    for (name, &id) in &self.symbol_ids {
                        if id == e.value {
                            return Err(format!("undefined rule identifier '{name}'"));
                        }
                    }
                    return Err(format!("undefined rule {}", e.value));
                }
            }
            Ok(())
        };

        if let Err(msg) = run() {
            self.rules.clear();
            return Err((RAD_E_FORMAT, msg));
        }
        Ok(())
    }

    fn parse_rule(
        &mut self,
        src: &[u8],
        pos: usize,
        vocab: Option<&dyn VocabTokenizer>,
    ) -> Result<usize, String> {
        let name_end = parse_name(src, pos)?;
        let mut cur = parse_space(src, name_end, false);
        let name = std::str::from_utf8(&src[pos..name_end])
            .map_err(|_| "invalid UTF-8 in rule name".to_string())?;
        let rule_id = self.get_symbol_id(name)?;

        if src.get(cur..cur + 3) != Some(b"::=") {
            return Err(format!("expecting ::= at {}", where_snippet(src, cur)));
        }
        cur = parse_space(src, cur + 3, true);
        cur = self
            .parse_alternates(src, cur, name, rule_id, false, vocab)
            .map_err(|msg| format!("rule '{name}': {msg}"))?;

        if src.get(cur) == Some(&b'\r') {
            cur += if src.get(cur + 1) == Some(&b'\n') {
                2
            } else {
                1
            };
        } else if src.get(cur) == Some(&b'\n') {
            cur += 1;
        } else if cur < src.len() {
            return Err(format!(
                "expecting newline or end at {}",
                where_snippet(src, cur)
            ));
        }
        Ok(parse_space(src, cur, true))
    }

    fn parse_alternates(
        &mut self,
        src: &[u8],
        pos: usize,
        rule_name: &str,
        rule_id: u32,
        is_nested: bool,
        vocab: Option<&dyn VocabTokenizer>,
    ) -> Result<usize, String> {
        let mut rule = Vec::new();
        let mut cur = self.parse_sequence(src, pos, rule_name, &mut rule, is_nested, vocab)?;
        while src.get(cur) == Some(&b'|') {
            rule.push(GbnfElement {
                elem_type: GreType::GreAlt,
                value: 0,
            });
            cur = parse_space(src, cur + 1, true);
            cur = self.parse_sequence(src, cur, rule_name, &mut rule, is_nested, vocab)?;
        }
        rule.push(GbnfElement {
            elem_type: GreType::GreEnd,
            value: 0,
        });
        self.add_rule(rule_id, rule);
        Ok(cur)
    }

    fn handle_repetitions(
        &mut self,
        src: &[u8],
        pos: usize,
        rule_name: &str,
        rule: &mut GbnfRule,
        last_sym_start: usize,
        min_times: u64,
        max_times: u64,
    ) -> Result<(), String> {
        let no_max = max_times == u64::MAX;
        if last_sym_start == rule.len() {
            return Err(format!(
                "expecting preceding item to */+/?/{{ at {}",
                where_snippet(src, pos)
            ));
        }
        if !no_max && max_times < min_times {
            return Err(format!(
                "repetition {{{min_times},{max_times}}} has its minimum above its maximum"
            ));
        }

        let prev_rule: GbnfRule = rule[last_sym_start..].to_vec();
        let rep_wrap = |err: String| {
            let max_s = if no_max {
                String::new()
            } else {
                max_times.to_string()
            };
            format!("the repetition {{{min_times},{max_s}}}: {err}")
        };

        let n_opt = if no_max { 1 } else { max_times - min_times };
        let key = if !no_max && n_opt > 0 {
            Some(
                prev_rule
                    .iter()
                    .map(|e| (e.elem_type as u32, e.value))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };

        let existing_len = key
            .as_ref()
            .and_then(|k| self.rep_links.get(k))
            .map(Vec::len)
            .unwrap_or(0) as u64;
        let n_new = n_opt.saturating_sub(existing_len);

        let w = prev_rule.len() as u64;
        let bytes = min_times
            .saturating_sub(1)
            .checked_mul(w)
            .and_then(|req| {
                n_new
                    .checked_mul(w + 3)
                    .and_then(|opt| req.checked_add(opt))
            })
            .and_then(|copies| copies.checked_mul(size_of::<GbnfElement>() as u64))
            .unwrap_or(u64::MAX);
        self.charge(bytes).map_err(rep_wrap)?;

        if min_times == 0 {
            rule.truncate(last_sym_start);
        } else {
            for _ in 1..min_times {
                rule.extend_from_slice(&prev_rule);
            }
        }

        if no_max {
            let rec_rule_id = self.generate_symbol_id(rule_name).map_err(rep_wrap)?;
            let mut rec_rule = prev_rule;
            rec_rule.push(GbnfElement {
                elem_type: GreType::GreRuleRef,
                value: rec_rule_id,
            });
            rec_rule.push(GbnfElement {
                elem_type: GreType::GreAlt,
                value: 0,
            });
            rec_rule.push(GbnfElement {
                elem_type: GreType::GreEnd,
                value: 0,
            });
            self.add_rule(rec_rule_id, rec_rule);
            rule.push(GbnfElement {
                elem_type: GreType::GreRuleRef,
                value: rec_rule_id,
            });
        } else if n_opt > 0 {
            let k = key.unwrap();
            let mut links = self.rep_links.remove(&k).unwrap_or_default();
            while (links.len() as u64) < n_opt {
                let rec_rule_id = self.generate_symbol_id(rule_name).map_err(&rep_wrap)?;
                let mut rec_rule = prev_rule.clone();
                if let Some(&prev_link) = links.last() {
                    rec_rule.push(GbnfElement {
                        elem_type: GreType::GreRuleRef,
                        value: prev_link,
                    });
                }
                rec_rule.push(GbnfElement {
                    elem_type: GreType::GreAlt,
                    value: 0,
                });
                rec_rule.push(GbnfElement {
                    elem_type: GreType::GreEnd,
                    value: 0,
                });
                self.add_rule(rec_rule_id, rec_rule);
                links.push(rec_rule_id);
            }
            let target_id = links[(n_opt - 1) as usize];
            self.rep_links.insert(k, links);
            rule.push(GbnfElement {
                elem_type: GreType::GreRuleRef,
                value: target_id,
            });
        }

        Ok(())
    }

    fn parse_sequence(
        &mut self,
        src: &[u8],
        mut pos: usize,
        rule_name: &str,
        rule: &mut GbnfRule,
        is_nested: bool,
        vocab: Option<&dyn VocabTokenizer>,
    ) -> Result<usize, String> {
        let mut last_sym_start = rule.len();

        while pos < src.len() {
            match src[pos] {
                b'"' => {
                    pos += 1;
                    last_sym_start = rule.len();
                    while pos < src.len() && src[pos] != b'"' {
                        let (cp, next_pos) = parse_char(src, pos)?;
                        pos = next_pos;
                        rule.push(GbnfElement {
                            elem_type: GreType::GreChar,
                            value: cp,
                        });
                    }
                    if pos >= src.len() {
                        return Err("unexpected end of input".to_string());
                    }
                    pos = parse_space(src, pos + 1, is_nested);
                }
                b'[' => {
                    pos += 1;
                    let mut start_type = GreType::GreChar;
                    if src.get(pos) == Some(&b'^') {
                        pos += 1;
                        start_type = GreType::GreCharNot;
                    }
                    last_sym_start = rule.len();
                    while pos < src.len() && src[pos] != b']' {
                        let (cp, next_pos) = parse_char(src, pos)?;
                        pos = next_pos;
                        let elem_type = if last_sym_start < rule.len() {
                            GreType::GreCharAlt
                        } else {
                            start_type
                        };
                        rule.push(GbnfElement {
                            elem_type,
                            value: cp,
                        });
                        if src.get(pos) == Some(&b'-') && src.get(pos + 1) != Some(&b']') {
                            if pos + 1 >= src.len() {
                                return Err("unexpected end of input".to_string());
                            }
                            let (hi, hi_pos) = parse_char(src, pos + 1)?;
                            pos = hi_pos;
                            rule.push(GbnfElement {
                                elem_type: GreType::GreCharRngUpper,
                                value: hi,
                            });
                        }
                    }
                    if pos >= src.len() {
                        return Err("unexpected end of input".to_string());
                    }
                    pos = parse_space(src, pos + 1, is_nested);
                }
                b'<' | b'!' => {
                    let elem_type = if src[pos] == b'!' {
                        pos += 1;
                        GreType::GreTokenNot
                    } else {
                        GreType::GreToken
                    };
                    let (tok_id, next_pos) = parse_token(vocab, src, pos)?;
                    last_sym_start = rule.len();
                    rule.push(GbnfElement {
                        elem_type,
                        value: tok_id,
                    });
                    pos = parse_space(src, next_pos, is_nested);
                }
                b if is_word_byte(b) => {
                    let name_end = parse_name(src, pos)?;
                    let name = std::str::from_utf8(&src[pos..name_end])
                        .map_err(|_| "invalid UTF-8 in symbol name".to_string())?;
                    let sym_ref = self.get_symbol_id(name)?;
                    pos = parse_space(src, name_end, is_nested);
                    last_sym_start = rule.len();
                    rule.push(GbnfElement {
                        elem_type: GreType::GreRuleRef,
                        value: sym_ref,
                    });
                }
                b'(' => {
                    self.depth += 1;
                    if self.depth > K_MAX_NESTING {
                        return Err(format!("parentheses nest more than {K_MAX_NESTING} deep"));
                    }
                    pos = parse_space(src, pos + 1, true);
                    let sub_rule_id = self.generate_symbol_id(rule_name)?;
                    pos =
                        self.parse_alternates(src, pos, rule_name, sub_rule_id, true, vocab)?;
                    self.depth -= 1;
                    last_sym_start = rule.len();
                    rule.push(GbnfElement {
                        elem_type: GreType::GreRuleRef,
                        value: sub_rule_id,
                    });
                    if src.get(pos) != Some(&b')') {
                        return Err(format!("expecting ')' at {}", where_snippet(src, pos)));
                    }
                    pos = parse_space(src, pos + 1, is_nested);
                }
                b'.' => {
                    last_sym_start = rule.len();
                    rule.push(GbnfElement {
                        elem_type: GreType::GreCharAny,
                        value: 0,
                    });
                    pos = parse_space(src, pos + 1, is_nested);
                }
                b'*' => {
                    pos = parse_space(src, pos + 1, is_nested);
                    self.handle_repetitions(
                        src,
                        pos,
                        rule_name,
                        rule,
                        last_sym_start,
                        0,
                        u64::MAX,
                    )?;
                }
                b'+' => {
                    pos = parse_space(src, pos + 1, is_nested);
                    self.handle_repetitions(
                        src,
                        pos,
                        rule_name,
                        rule,
                        last_sym_start,
                        1,
                        u64::MAX,
                    )?;
                }
                b'?' => {
                    pos = parse_space(src, pos + 1, is_nested);
                    self.handle_repetitions(src, pos, rule_name, rule, last_sym_start, 0, 1)?;
                }
                b'{' => {
                    pos = parse_space(src, pos + 1, is_nested);
                    if pos >= src.len() || !is_digit_byte(src[pos]) {
                        return Err(format!(
                            "expecting an int at {}",
                            where_snippet(src, pos)
                        ));
                    }
                    let int_end = parse_int(src, pos)?;
                    let min_times = parse_count(src, pos, int_end)?;
                    pos = parse_space(src, int_end, is_nested);

                    let mut max_times = u64::MAX;
                    if src.get(pos) == Some(&b'}') {
                        max_times = min_times;
                        pos = parse_space(src, pos + 1, is_nested);
                    } else if src.get(pos) == Some(&b',') {
                        pos = parse_space(src, pos + 1, is_nested);
                        if pos < src.len() && is_digit_byte(src[pos]) {
                            let e = parse_int(src, pos)?;
                            max_times = parse_count(src, pos, e)?;
                            pos = parse_space(src, e, is_nested);
                        }
                        if src.get(pos) != Some(&b'}') {
                            return Err(format!("expecting '}}' at {}", where_snippet(src, pos)));
                        }
                        pos = parse_space(src, pos + 1, is_nested);
                    } else {
                        return Err(format!("expecting ',' at {}", where_snippet(src, pos)));
                    }
                    self.handle_repetitions(
                        src,
                        pos,
                        rule_name,
                        rule,
                        last_sym_start,
                        min_times,
                        max_times,
                    )?;
                }
                _ => break,
            }
        }

        Ok(pos)
    }
}

// ============================================================================
// Stack-set automaton (`SetDfa`) and trie walk (`Walk`)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct DfaState {
    pub stacks: GbnfStacks,
    pub ctop: Vec<u32>,
    pub cstk: Vec<u32>,
    pub ttop: Vec<u32>,
    pub has_empty: bool,
    pub elems: usize,
    pub match_cost: u64,

    pub parted: bool,
    pub lo: Vec<u32>,
    pub next: Vec<i32>,
    pub succ: Vec<i32>,
    pub fired: Vec<(u64, i32)>,
}

pub struct SetDfa {
    rules: GbnfRuleSet,
    st: Vec<DfaState>,
    ids: HashMap<u64, Vec<i32>>,
    closure_ids: HashMap<GbnfStack, i32>,
    unions: HashMap<Vec<i32>, i32>,
    bounds: Vec<u32>,
    elems: usize,
    walk_base: usize,
}

impl SetDfa {
    pub fn new(rules: GbnfRuleSet) -> Self {
        Self {
            rules,
            st: Vec::new(),
            ids: HashMap::new(),
            closure_ids: HashMap::new(),
            unions: HashMap::new(),
            bounds: Vec::new(),
            elems: 0,
            walk_base: 0,
        }
    }

    pub fn begin(&mut self) {
        self.walk_base = self.elems;
    }

    pub fn elems(&self) -> usize {
        self.elems
    }

    pub fn n_states(&self) -> usize {
        self.st.len()
    }

    pub fn st(&self, sid: i32) -> &DfaState {
        &self.st[sid as usize]
    }

    pub fn intern(&mut self, mut s: GbnfStacks, work: &mut OpWork) -> Result<i32, GbnfLimit> {
        if s.is_empty() {
            return Ok(-1);
        }
        let mut elems = 0usize;
        let mut sorted = true;
        for (i, st) in s.iter().enumerate() {
            elems += st.len() + 1;
            if sorted && i > 0 && st < &s[i - 1] {
                sorted = false;
            }
        }
        let mult = if sorted {
            1
        } else {
            1 + (usize::BITS - s.len().leading_zeros()) as u64
        };
        work.add(elems as u64 * mult)?;
        if !sorted {
            s.sort();
        }
        s.dedup();
        self.intern_sorted(s, work)
    }

    pub fn intern_sorted(&mut self, s: GbnfStacks, work: &mut OpWork) -> Result<i32, GbnfLimit> {
        if s.is_empty() {
            return Ok(-1);
        }
        let mut h = 1469598103934665603u64;
        let mut elems = 0usize;
        for k in &s {
            h ^= stack_hash(k);
            h = h.wrapping_mul(1099511628211u64);
            elems += k.len() + 1;
        }
        work.add(elems as u64)?;
        if let Some(bucket) = self.ids.get(&h) {
            for &sid in bucket {
                let have = &self.st[sid as usize].stacks;
                work.add(elems as u64)?;
                if have == &s {
                    return Ok(sid);
                }
            }
        }

        if s.len() > K_MAX_STACKS || elems > K_MAX_SET_ELEMS {
            return Err(set_limit_err());
        }
        work.add(elems as u64 + s.len() as u64 * K_STACK_COST)?;
        self.elems += elems;
        if self.elems - self.walk_base > K_MAX_DFA_WALK_ELEMS {
            return Err(GbnfLimit::limit(format!(
                "one operation on this grammar discovers more than {K_MAX_DFA_WALK_ELEMS} stack elements of new states"
            )));
        }

        let id = self.st.len() as i32;
        let mut n = DfaState {
            elems,
            ..Default::default()
        };
        for (i, stk) in s.iter().enumerate() {
            if let Some(&top) = stk.last() {
                let el = &self.rules.elems[top as usize];
                if is_token_elem(el) {
                    n.ttop.push(top);
                } else {
                    n.ctop.push(top);
                    n.cstk.push(i as u32);
                    n.match_cost += char_range_len(&self.rules.elems, top) as u64;
                }
            } else {
                n.has_empty = true;
            }
        }
        n.stacks = s;
        self.st.push(n);
        self.ids.entry(h).or_default().push(id);
        Ok(id)
    }

    pub fn intern_ptrs(
        &mut self,
        ps: &[&GbnfStack],
        work: &mut OpWork,
    ) -> Result<i32, GbnfLimit> {
        if ps.is_empty() {
            return Ok(-1);
        }
        let mut h = 1469598103934665603u64;
        let mut elems = 0usize;
        for k in ps {
            h ^= stack_hash(k);
            h = h.wrapping_mul(1099511628211u64);
            elems += k.len() + 1;
        }
        work.add(elems as u64)?;
        if let Some(bucket) = self.ids.get(&h) {
            for &sid in bucket {
                let have = &self.st[sid as usize].stacks;
                work.add(elems as u64)?;
                if have.len() == ps.len() && have.iter().zip(ps.iter()).all(|(a, b)| a == *b) {
                    return Ok(sid);
                }
            }
        }
        let owned: GbnfStacks = ps.iter().map(|&k| k.clone()).collect();
        self.intern_sorted(owned, work)
    }

    pub fn closure(&mut self, s: &GbnfStack, work: &mut OpWork) -> Result<i32, GbnfLimit> {
        if let Some(&id) = self.closure_ids.get(s) {
            return Ok(id);
        }
        let mut out = Vec::new();
        {
            let mut b = SetBuild::new(work);
            advance_stack(&self.rules, s.clone(), &mut out, &mut b)?;
        }
        let r = self.intern(out, work)?;
        self.elems += s.len() + 1;
        self.closure_ids.insert(s.clone(), r);
        Ok(r)
    }

    pub fn unite(&mut self, ids: &mut Vec<i32>, work: &mut OpWork) -> Result<i32, GbnfLimit> {
        ids.sort_unstable();
        ids.dedup();
        ids.retain(|&id| id >= 0);
        if ids.is_empty() {
            return Ok(-1);
        }
        if ids.len() == 1 {
            return Ok(ids[0]);
        }

        work.add((ids.len() * 2) as u64)?;
        if let Some(&hit) = self.unions.get(ids) {
            return Ok(hit);
        }

        let mut parts: Vec<GbnfStacks> = Vec::with_capacity(ids.len());
        for &id in ids.iter() {
            let st_stacks = &self.st[id as usize].stacks;
            work.add(st_stacks.len() as u64)?;
            parts.push(st_stacks.clone());
        }

        while parts.len() > 1 {
            let mut next = Vec::with_capacity(parts.len().div_ceil(2));
            let mut it = parts.into_iter();
            while let Some(a) = it.next() {
                let Some(b) = it.next() else {
                    next.push(a);
                    break;
                };
                let elems: usize = a.iter().chain(b.iter()).map(|s| s.len() + 1).sum();
                work.add(elems as u64)?;

                let mut m = Vec::with_capacity(a.len() + b.len());
                let (mut ia, mut ib) = (0usize, 0usize);
                while ia < a.len() && ib < b.len() {
                    match a[ia].cmp(&b[ib]) {
                        std::cmp::Ordering::Less => {
                            m.push(a[ia].clone());
                            ia += 1;
                        }
                        std::cmp::Ordering::Greater => {
                            m.push(b[ib].clone());
                            ib += 1;
                        }
                        std::cmp::Ordering::Equal => {
                            m.push(a[ia].clone());
                            ia += 1;
                            ib += 1;
                        }
                    }
                }
                if ia < a.len() {
                    m.extend(a[ia..].iter().cloned());
                }
                if ib < b.len() {
                    m.extend(b[ib..].iter().cloned());
                }
                if m.len() > K_MAX_STACKS {
                    return Err(set_limit_err());
                }
                next.push(m);
            }
            parts = next;
        }

        let r = self.intern_sorted(parts.pop().unwrap(), work)?;
        self.elems += ids.len() + 1;
        self.unions.insert(ids.clone(), r);
        Ok(r)
    }

    pub fn parted(&mut self, sid: i32, work: &mut OpWork) -> Result<(), GbnfLimit> {
        let u = sid as usize;
        if self.st[u].parted {
            return Ok(());
        }
        self.bounds.clear();
        self.bounds.push(0);
        for &ctop in &self.st[u].ctop {
            let mut pos = ctop as usize;
            loop {
                if self.rules.elems[pos + 1].elem_type == GreType::GreCharRngUpper {
                    self.bounds.push(self.rules.elems[pos].value);
                    let hi = self.rules.elems[pos + 1].value;
                    if hi != K_NONE {
                        self.bounds.push(hi + 1);
                    }
                    pos += 2;
                } else if self.rules.elems[pos].elem_type == GreType::GreCharAny {
                    pos += 1;
                } else {
                    let v = self.rules.elems[pos].value;
                    self.bounds.push(v);
                    if v != K_NONE {
                        self.bounds.push(v + 1);
                    }
                    pos += 1;
                }
                if self.rules.elems[pos].elem_type != GreType::GreCharAlt {
                    break;
                }
            }
        }
        let match_cost = self.st[u].match_cost;
        work.add(self.bounds.len() as u64 * 4 + match_cost)?;
        self.bounds.sort_unstable();
        self.bounds.dedup();
        let n_intervals = self.bounds.len();
        let n_ctop = self.st[u].ctop.len();
        self.st[u].lo = self.bounds.clone();
        self.st[u].next = vec![K_UNBUILT; n_intervals];
        self.st[u].succ = vec![K_UNBUILT; n_ctop];
        self.st[u].parted = true;
        Ok(())
    }

    fn succ_of(&mut self, sid: i32, j: usize, work: &mut OpWork) -> Result<i32, GbnfLimit> {
        let existing = self.st[sid as usize].succ[j];
        if existing != K_UNBUILT {
            return Ok(existing);
        }
        let sa = {
            let st = &self.st[sid as usize];
            let s = &st.stacks[st.cstk[j] as usize];
            let top = *s.last().unwrap();
            let after = match_char(&self.rules.elems, top, 0).1;
            let mut next = s[..s.len() - 1].to_vec();
            if !is_end_of_sequence(&self.rules.elems, after) {
                next.push(after);
            }
            next
        };
        let r = self.closure(&sa, work)?;
        self.st[sid as usize].succ[j] = r;
        Ok(r)
    }

    pub fn next_interval(
        &mut self,
        sid: i32,
        i: usize,
        work: &mut OpWork,
    ) -> Result<i32, GbnfLimit> {
        let existing = self.st[sid as usize].next[i];
        if existing != K_UNBUILT {
            return Ok(existing);
        }
        let cp = self.st[sid as usize].lo[i];
        let match_cost = self.st[sid as usize].match_cost;
        let n_ctop = self.st[sid as usize].ctop.len();
        work.add(match_cost + 4)?;

        let r = if n_ctop <= 64 {
            let mut fire = 0u64;
            for j in 0..n_ctop {
                let top = self.st[sid as usize].ctop[j];
                if match_char(&self.rules.elems, top, cp).0 {
                    fire |= 1u64 << j;
                }
            }
            let mut found = fire == 0;
            let mut res = -1i32;
            for &(f, target) in &self.st[sid as usize].fired {
                if f == fire {
                    res = target;
                    found = true;
                    break;
                }
            }
            if !found {
                let mut ids = Vec::new();
                let mut m = fire;
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    ids.push(self.succ_of(sid, j, work)?);
                }
                res = self.unite(&mut ids, work)?;
                self.st[sid as usize].fired.push((fire, res));
            }
            res
        } else {
            let mut ids = Vec::new();
            for j in 0..n_ctop {
                let top = self.st[sid as usize].ctop[j];
                if match_char(&self.rules.elems, top, cp).0 {
                    ids.push(self.succ_of(sid, j, work)?);
                }
            }
            self.unite(&mut ids, work)?
        };

        self.st[sid as usize].next[i] = r;
        Ok(r)
    }
}

#[inline]
fn set_bit(bits: &mut [u32], id: i32) {
    let u = id as u32;
    bits[(u >> 5) as usize] |= 1u32 << (u & 31);
}

#[inline]
fn test_bit(bits: &[u32], id: i32) -> bool {
    let u = id as u32;
    ((bits[(u >> 5) as usize] >> (u & 31)) & 1) != 0
}

struct Walk<'a> {
    trie: &'a TokenTrie,
    bits: &'a mut [u32],
    resume: bool,
    root_base: u32,
    root_c0: u32,
    root_c1: u32,
    exits: bool,
    frontier: Option<&'a mut Vec<(u32, u32)>>,
    frontier_tokens: u64,
    frontier_limit: u64,
    aborted: bool,
    list: Option<&'a mut Vec<i32>>,
    list_cap: usize,
    list_full: bool,
}

#[derive(Clone, Copy)]
struct Live {
    n: u32,
    s: i32,
}

#[derive(Default)]
struct WalkScratch {
    cur: Vec<Live>,
    nxt: Vec<Live>,
}

#[derive(Clone, Copy)]
struct VisitState {
    expand: bool,
    tokens: bool,
    exit: bool,
}

#[inline]
fn visit_state(dfa: &SetDfa, w: &Walk<'_>, s: i32) -> VisitState {
    let st = dfa.st(s);
    VisitState {
        expand: !st.ctop.is_empty(),
        tokens: !st.ttop.is_empty(),
        exit: w.exits && st.has_empty,
    }
}

#[inline]
fn admit(w: &mut Walk<'_>, id: i32) {
    let u = id as u32;
    let word = (u >> 5) as usize;
    let bit = 1u32 << (u & 31);
    if (w.bits[word] & bit) != 0 {
        return;
    }
    w.bits[word] |= bit;
    if let Some(list) = w.list.as_deref_mut() {
        if !w.list_full {
            if list.len() < w.list_cap {
                list.push(id);
            } else {
                w.list_full = true;
            }
        }
    }
}

fn visit_terminals(
    dfa: &SetDfa,
    w: &mut Walk<'_>,
    work: &mut OpWork,
    s: i32,
    t0: u32,
    t1: u32,
) -> Result<(), GbnfLimit> {
    work.add((t1 - t0) as u64)?;
    let st = dfa.st(s);
    for k in t0..t1 {
        let tail = w.trie.ttail[k as usize];
        let mut ok = tail.n_remain == 0;
        if !ok {
            work.add(st.match_cost)?;
            for &top in &st.ctop {
                if match_partial_char(&dfa.rules.elems, top, tail) {
                    ok = true;
                    break;
                }
            }
        }
        if ok {
            admit(w, w.trie.tid[k as usize]);
        }
    }
    Ok(())
}

fn visit_token_tops(
    dfa: &SetDfa,
    w: &mut Walk<'_>,
    work: &mut OpWork,
    s: i32,
    n: u32,
    n_end: u32,
) -> Result<(), GbnfLimit> {
    let t = w.trie;
    let mut a = t.lo[n as usize] + n_end;
    let mut b = t.hi[n as usize];
    if n == 0 && w.resume {
        if w.root_c0 >= w.root_c1 {
            return Ok(());
        }
        a = t.lo[w.root_c0 as usize];
        b = t.hi[(w.root_c1 - 1) as usize];
    }
    if a >= b {
        return Ok(());
    }
    let st = dfa.st(s);
    for &top in &st.ttop {
        let el = &dfa.rules.elems[top as usize];
        let v = el.value;
        if el.elem_type == GreType::GreToken {
            if !t.pos.is_empty() {
                if (v as usize) < t.pos.len() {
                    let p = t.pos[v as usize];
                    if p != TRIE_NONE && p >= a && p < b {
                        admit(w, v as i32);
                    }
                }
            } else {
                work.add((b - a) as u64)?;
                for i in a..b {
                    if t.lex[i as usize] as u32 == v {
                        admit(w, v as i32);
                        break;
                    }
                }
            }
        } else {
            work.add((b - a) as u64)?;
            for i in a..b {
                let tid = t.lex[i as usize];
                if tid as u32 != v {
                    admit(w, tid);
                }
            }
        }
    }
    Ok(())
}

fn walk_visit(
    dfa: &SetDfa,
    w: &mut Walk<'_>,
    work: &mut OpWork,
    n: u32,
    s: i32,
    vs: VisitState,
    depth: u32,
) -> Result<bool, GbnfLimit> {
    let nd = &w.trie.node;
    let t0 = nd[n as usize].tbeg;
    let t1 = nd[n as usize + 1].tbeg;
    if t0 != t1 {
        visit_terminals(dfa, w, work, s, t0, t1)?;
    }
    if vs.tokens {
        visit_token_tops(dfa, w, work, s, n, t1 - t0)?;
    }
    if vs.exit {
        let hi_lo = (w.trie.hi[n as usize] - w.trie.lo[n as usize]) as u64;
        if let Some(frontier) = w.frontier.as_deref_mut() {
            frontier.push((n, depth));
        }
        w.frontier_tokens += hi_lo;
        if w.frontier_tokens > w.frontier_limit {
            w.aborted = true;
            return Ok(false);
        }
    }
    Ok(vs.expand && nd[n as usize].n_child != 0)
}

fn walk(
    dfa: &mut SetDfa,
    start: i32,
    w: &mut Walk<'_>,
    work: &mut OpWork,
    sc: &mut WalkScratch,
) -> Result<(), GbnfLimit> {
    if start < 0 {
        return Ok(());
    }
    sc.cur.clear();
    {
        let vs = visit_state(dfa, w, start);
        if walk_visit(dfa, w, work, 0, start, vs, 0)? {
            sc.cur.push(Live { n: 0, s: start });
        }
        if w.aborted {
            return Ok(());
        }
    }

    let nd = &w.trie.node;
    let mut depth = 1u32;
    while !sc.cur.is_empty() {
        sc.nxt.clear();
        let remap = w.resume && depth == 1;
        let base = w.root_base;
        let cp_of = |c: u32| -> u64 {
            if remap {
                (base | (nd[c as usize].cp - 1)) as u64
            } else {
                nd[c as usize].cp as u64
            }
        };

        for idx in 0..sc.cur.len() {
            let live = sc.cur[idx];
            if !dfa.st(live.s).parted {
                dfa.parted(live.s, work)?;
            }
            let mut c = if depth == 1 && w.resume {
                w.root_c0
            } else {
                nd[live.n as usize].first
            };
            let c1 = if depth == 1 && w.resume {
                w.root_c1
            } else {
                nd[live.n as usize].first + nd[live.n as usize].n_child
            };
            let m = dfa.st(live.s).lo.len();
            let mut i = 0usize;

            while c < c1 {
                let cp = cp_of(c);
                if m <= 16 {
                    let lo = &dfa.st(live.s).lo;
                    while i + 1 < m && (lo[i + 1] as u64) <= cp {
                        i += 1;
                    }
                } else {
                    let lo = &dfa.st(live.s).lo;
                    i = i + lo[i..m].partition_point(|&y| (y as u64) <= cp) - 1;
                }
                let hi = {
                    let lo = &dfa.st(live.s).lo;
                    if i + 1 < m {
                        lo[i + 1] as u64
                    } else {
                        1u64 << 33
                    }
                };
                let mut ns = dfa.st(live.s).next[i];
                if ns == K_UNBUILT {
                    ns = dfa.next_interval(live.s, i, work)?;
                }
                if ns < 0 {
                    let mut a = c;
                    let mut b = c1;
                    while a < b {
                        let mid = a + (b - a) / 2;
                        if cp_of(mid) < hi {
                            a = mid + 1;
                        } else {
                            b = mid;
                        }
                    }
                    work.add(8)?;
                    c = a;
                    continue;
                }
                let vs = visit_state(dfa, w, ns);
                let c0 = c;
                while c < c1 && cp_of(c) < hi {
                    if walk_visit(dfa, w, work, c, ns, vs, depth)? {
                        sc.nxt.push(Live { n: c, s: ns });
                    }
                    c += 1;
                }
                work.add(8 + (c - c0) as u64)?;
                if w.aborted {
                    return Ok(());
                }
            }
        }
        std::mem::swap(&mut sc.cur, &mut sc.nxt);
        depth += 1;
    }
    Ok(())
}

// ============================================================================
// Mask plan
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct PlanStats {
    pub ms: f64,
    pub work: u64,
    pub classes: usize,
    pub keys: usize,
    pub max_depth: usize,
    pub dense: usize,
    pub rem_nodes: usize,
    pub max_rem: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug, Default)]
pub struct GbnfProgramInfo {
    pub compile_ms: f64,
    pub plan_ms: f64,
    pub plan_work: u64,
    pub rules: usize,
    pub elements: usize,
    pub keys: usize,
    pub dense_masks: usize,
    pub max_key_depth: usize,
    pub rem_nodes: usize,
    pub max_rem_nodes: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug)]
struct KeyNode {
    cls: u32,
    up: i32,
    depth: u16,
    extended: bool,
    can_end: bool,
    mask: i32,
    rem: i32,
    kids: Vec<(u32, i32)>,
}

impl Default for KeyNode {
    fn default() -> Self {
        Self {
            cls: 0,
            up: -1,
            depth: 1,
            extended: false,
            can_end: false,
            mask: -1,
            rem: -1,
            kids: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct KeyMask {
    dense: bool,
    v: Vec<u32>,
}

struct PlanRuntime {
    dfa: Option<SetDfa>,
    ws: WalkScratch,
    mark: Vec<u32>,
    epoch: u32,
    slot: Vec<i32>,
    groups: Vec<(i32, Vec<i32>)>,
    ctx: GbnfStack,
    dfa_gen: u64,
}

pub struct MaskPlan {
    rules: GbnfRuleSet,
    vx: Arc<GbnfVocabIndex>,
    cls: Vec<u32>,
    top_key: Vec<i32>,
    keys: Vec<KeyNode>,
    masks: Vec<KeyMask>,
    rems: Vec<TokenTrie>,
    pub stats: PlanStats,
    rt: Mutex<PlanRuntime>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PlanState {
    pub gen: u64,
    pub id: i32,
}

struct GrammarAnalysis<'a> {
    r: &'a GbnfRuleSet,
    root: u32,
    erule: Vec<u32>,
    reach: Vec<bool>,
    bottom_ok: Vec<bool>,
    rev_tail: Vec<Vec<u32>>,
    refs_to: Vec<Vec<u32>>,
    rep: Vec<u32>,
    tops: Vec<Vec<u32>>,
    below: Vec<Vec<u32>>,
    below_done: Vec<bool>,
    stamp: Vec<u32>,
    stamp_now: u32,
}

impl<'a> GrammarAnalysis<'a> {
    fn new(r: &'a GbnfRuleSet, root: u32) -> Self {
        Self {
            r,
            root,
            erule: Vec::new(),
            reach: Vec::new(),
            bottom_ok: Vec::new(),
            rev_tail: Vec::new(),
            refs_to: Vec::new(),
            rep: Vec::new(),
            tops: Vec::new(),
            below: Vec::new(),
            below_done: Vec::new(),
            stamp: Vec::new(),
            stamp_now: 0,
        }
    }

    fn next_unit(&self, idx: u32) -> u32 {
        let e = &self.r.elems[idx as usize];
        if is_char_elem(e) {
            match_char(&self.r.elems, idx, 0).1
        } else {
            idx + 1
        }
    }
}

fn push_sig_elem(out: &mut Vec<u8>, el: GbnfElement, v: u32) {
    out.push(el.elem_type as u8);
    out.extend_from_slice(&v.to_ne_bytes());
}

fn canonical_rules(
    g: &GrammarAnalysis<'_>,
    nullable: &[bool],
    max_cps: u32,
    work: &mut OpWork,
) -> Result<Vec<u32>, GbnfLimit> {
    let rset = g.r;
    let nr = rset.n_rules();
    let ne = rset.elems.len();

    let mut idx = vec![-1i32; nr];
    let mut low = vec![0i32; nr];
    let mut on = vec![false; nr];
    let mut stk = Vec::<u32>::new();
    let mut comps = Vec::<Vec<u32>>::new();
    struct Frame {
        r: u32,
        e: u32,
    }
    let mut call = Vec::<Frame>::new();
    let mut counter = 0i32;

    for root in 0..nr {
        if idx[root] >= 0 {
            continue;
        }
        idx[root] = counter;
        low[root] = counter;
        counter += 1;
        stk.push(root as u32);
        on[root] = true;
        call.push(Frame {
            r: root as u32,
            e: rset.start[root],
        });

        while let Some(f) = call.last_mut() {
            let v = f.r;
            if f.e < rset.rule_end(v as usize) {
                let el = rset.elems[f.e as usize];
                f.e += 1;
                if el.elem_type != GreType::GreRuleRef {
                    continue;
                }
                let w = el.value;
                if idx[w as usize] < 0 {
                    idx[w as usize] = counter;
                    low[w as usize] = counter;
                    counter += 1;
                    stk.push(w);
                    on[w as usize] = true;
                    call.push(Frame {
                        r: w,
                        e: rset.start[w as usize],
                    });
                } else if on[w as usize] {
                    low[v as usize] = low[v as usize].min(idx[w as usize]);
                }
                continue;
            }
            call.pop();
            if let Some(parent) = call.last() {
                low[parent.r as usize] = low[parent.r as usize].min(low[v as usize]);
            }
            if low[v as usize] == idx[v as usize] {
                let mut c = Vec::new();
                loop {
                    let w = stk.pop().unwrap();
                    on[w as usize] = false;
                    c.push(w);
                    if w == v {
                        break;
                    }
                }
                comps.push(c);
            }
        }
    }
    work.add((ne + nr) as u64)?;

    const K_SELF: u32 = 0xFFFF_FFFE;
    let mut canon = vec![K_NONE; nr];
    let mut ids = HashMap::<Vec<u8>, u32>::new();
    let mut sig = Vec::<u8>::new();
    let mut unique = 0x8000_0000u32;

    let mut depth = vec![0u32; nr];
    let mut operand = vec![Vec::<u8>::new(); nr];

    let consumes = |a: u32, e: u32| -> bool {
        let mut i = a;
        while i < e {
            let el = &rset.elems[i as usize];
            if is_char_elem(el) {
                return true;
            }
            if el.elem_type == GreType::GreRuleRef && !nullable[el.value as usize] {
                return true;
            }
            i = g.next_unit(i);
        }
        false
    };
    let has_token_elem = |a: u32, e: u32| -> bool {
        (a..e).any(|i| is_token_elem(&rset.elems[i as usize]))
    };

    for c in comps {
        if c.len() > 1 {
            for r in c {
                canon[r as usize] = unique;
                unique += 1;
            }
            continue;
        }
        let r = c[0];
        sig.clear();
        for i in rset.start[r as usize]..rset.rule_end(r as usize) {
            let el = rset.elems[i as usize];
            let v = if el.elem_type != GreType::GreRuleRef {
                el.value
            } else if el.value == r {
                K_SELF
            } else {
                canon[el.value as usize]
            };
            push_sig_elem(&mut sig, el, v);
        }
        work.add(sig.len() as u64)?;

        let a = rset.start[r as usize];
        let mut alt_end = a;
        while !is_end_of_sequence(&rset.elems, alt_end) {
            alt_end += 1;
        }
        let two_alts = rset.elems[alt_end as usize].elem_type == GreType::GreAlt
            && rset.elems[alt_end as usize + 1].elem_type == GreType::GreEnd;
        let self_ref = alt_end > a
            && rset.elems[alt_end as usize - 1].elem_type == GreType::GreRuleRef
            && rset.elems[alt_end as usize - 1].value == r;
        if two_alts && alt_end > a && !self_ref && !has_token_elem(a, alt_end) {
            let last = rset.elems[alt_end as usize - 1];
            let mut op_end = alt_end;
            let mut below = K_NONE;
            if last.elem_type == GreType::GreRuleRef && depth[last.value as usize] > 0 {
                op_end = alt_end - 1;
                below = last.value;
            }
            let mut op = Vec::new();
            for i in a..op_end {
                let el = rset.elems[i as usize];
                let v = if el.elem_type == GreType::GreRuleRef {
                    canon[el.value as usize]
                } else {
                    el.value
                };
                push_sig_elem(&mut op, el, v);
            }
            if op_end > a
                && consumes(a, op_end)
                && (below == K_NONE || operand[below as usize] == op)
            {
                depth[r as usize] = if below == K_NONE {
                    1
                } else {
                    depth[below as usize] + 1
                };
                operand[r as usize] = op;
                if depth[r as usize] > max_cps {
                    let mut star = operand[r as usize].clone();
                    push_sig_elem(
                        &mut star,
                        GbnfElement {
                            elem_type: GreType::GreRuleRef,
                            value: 0,
                        },
                        K_SELF,
                    );
                    push_sig_elem(
                        &mut star,
                        GbnfElement {
                            elem_type: GreType::GreAlt,
                            value: 0,
                        },
                        0,
                    );
                    push_sig_elem(
                        &mut star,
                        GbnfElement {
                            elem_type: GreType::GreEnd,
                            value: 0,
                        },
                        0,
                    );
                    sig = star;
                }
            }
        }
        let next_id = ids.len() as u32;
        let cid = *ids.entry(sig.clone()).or_insert(next_id);
        canon[r as usize] = cid;
    }

    Ok(canon)
}

fn nullable_rules(rset: &GbnfRuleSet, work: &mut OpWork) -> Result<Vec<bool>, GbnfLimit> {
    let nr = rset.n_rules();
    let ne = rset.elems.len();
    let mut nullable = vec![false; nr];
    let mut alt_owner = Vec::new();
    let mut alt_pending = Vec::new();
    let mut todo = Vec::new();
    let mut waiting = vec![Vec::<u32>::new(); nr];

    for r in 0..nr {
        let mut i = rset.start[r];
        loop {
            let mut terminal = false;
            let mut refs = 0u32;
            let mut j = i;
            while !is_end_of_sequence(&rset.elems, j) {
                if rset.elems[j as usize].elem_type == GreType::GreRuleRef {
                    refs += 1;
                } else {
                    terminal = true;
                }
                j += 1;
            }
            if !terminal {
                if refs == 0 {
                    if !nullable[r] {
                        nullable[r] = true;
                        todo.push(r as u32);
                    }
                } else {
                    let alt = alt_owner.len() as u32;
                    alt_owner.push(r as u32);
                    alt_pending.push(refs);
                    for k in i..j {
                        waiting[rset.elems[k as usize].value as usize].push(alt);
                    }
                }
            }
            if rset.elems[j as usize].elem_type == GreType::GreEnd {
                break;
            }
            i = j + 1;
        }
    }

    while let Some(x) = todo.pop() {
        for &alt in &waiting[x as usize] {
            alt_pending[alt as usize] -= 1;
            if alt_pending[alt as usize] != 0 {
                continue;
            }
            let r = alt_owner[alt as usize];
            if !nullable[r as usize] {
                nullable[r as usize] = true;
                todo.push(r);
            }
        }
    }
    work.add((ne * 2 + nr) as u64)?;
    Ok(nullable)
}

fn compute_classes(
    g: &mut GrammarAnalysis<'_>,
    cls_out: &mut Vec<u32>,
    nullable: &[bool],
    max_cps: u32,
    work: &mut OpWork,
) -> Result<(), GbnfLimit> {
    let rset = g.r;
    let ne = rset.elems.len();
    let canon = canonical_rules(g, nullable, max_cps, work)?;
    cls_out.clear();
    cls_out.resize(ne, 0);
    g.rep = vec![0];
    let mut ids = HashMap::<Vec<u8>, u32>::new();
    let mut lead = vec![Vec::<u8>::new()];
    let mut run = vec![0u32];
    let mut key = Vec::<u8>::new();
    let mut unit = Vec::<u8>::new();
    let mut units = Vec::<u32>::new();

    for r in 0..rset.n_rules() {
        let mut idx = rset.start[r];
        loop {
            units.clear();
            while !is_end_of_sequence(&rset.elems, idx) {
                units.push(idx);
                idx = g.next_unit(idx);
            }
            let mut nextc = 0u32;
            for &u_idx in units.iter().rev() {
                unit.clear();
                let end = g.next_unit(u_idx);
                for e in u_idx..end {
                    let el = rset.elems[e as usize];
                    let v = if el.elem_type == GreType::GreRuleRef {
                        canon[el.value as usize]
                    } else {
                        el.value
                    };
                    unit.push(el.elem_type as u8);
                    unit.extend_from_slice(&v.to_ne_bytes());
                }
                let ue = rset.elems[u_idx as usize];
                let consumes = is_char_elem(&ue)
                    || (ue.elem_type == GreType::GreRuleRef && !nullable[ue.value as usize]);
                if consumes
                    && nextc != 0
                    && run[nextc as usize] > max_cps
                    && lead[nextc as usize] == unit
                {
                    cls_out[u_idx as usize] = nextc;
                    continue;
                }
                key.clear();
                key.extend_from_slice(&unit);
                key.extend_from_slice(&nextc.to_ne_bytes());
                work.add(key.len() as u64)?;
                let c = if let Some(&existing) = ids.get(&key) {
                    existing
                } else {
                    let new_c = g.rep.len() as u32;
                    ids.insert(key.clone(), new_c);
                    g.rep.push(u_idx);
                    let r_len = if consumes && nextc != 0 && lead[nextc as usize] == unit {
                        run[nextc as usize] + 1
                    } else if consumes {
                        1
                    } else {
                        0
                    };
                    lead.push(unit.clone());
                    run.push(r_len);
                    new_c
                };
                cls_out[u_idx as usize] = c;
                nextc = c;
            }
            if rset.elems[idx as usize].elem_type == GreType::GreEnd {
                break;
            }
            idx += 1;
        }
    }
    Ok(())
}

fn blind_rule(
    g: &GrammarAnalysis<'_>,
    nullable: &[bool],
    work: &mut OpWork,
) -> Result<u32, GbnfLimit> {
    let rset = g.r;
    let nr = rset.n_rules();
    let mut yields = vec![false; nr];
    let mut waits = vec![Vec::<u32>::new(); nr];
    let mut todo = Vec::<u32>::new();

    for r in 0..nr {
        let mut idx = rset.start[r];
        loop {
            let mut open = true;
            while !is_end_of_sequence(&rset.elems, idx) {
                if open {
                    let e = rset.elems[idx as usize];
                    if e.elem_type == GreType::GreRuleRef {
                        waits[e.value as usize].push(r as u32);
                        open = nullable[e.value as usize];
                    } else {
                        if !yields[r] {
                            yields[r] = true;
                            todo.push(r as u32);
                        }
                        open = false;
                    }
                }
                idx = g.next_unit(idx);
            }
            if rset.elems[idx as usize].elem_type == GreType::GreEnd {
                break;
            }
            idx += 1;
        }
    }

    while let Some(t) = todo.pop() {
        for &r in &waits[t as usize] {
            if !yields[r as usize] {
                yields[r as usize] = true;
                todo.push(r);
            }
        }
    }

    work.add((rset.elems.len() * 2 + nr) as u64)?;
    for r in 0..nr {
        if g.reach[r] && !yields[r] && !nullable[r] {
            return Ok(r as u32);
        }
    }
    Ok(K_NONE)
}

fn analyse(
    g: &mut GrammarAnalysis<'_>,
    cls: &[u32],
    work: &mut OpWork,
) -> Result<(), GbnfLimit> {
    let rset = g.r;
    let ne = rset.elems.len();
    let nr = rset.n_rules();

    g.erule = vec![0; ne];
    for r in 0..nr {
        let end = rset.rule_end(r) as usize;
        for i in (rset.start[r] as usize)..end {
            g.erule[i] = r as u32;
        }
    }
    work.add(ne as u64)?;

    g.reach = vec![false; nr];
    let mut todo = vec![g.root];
    g.reach[g.root as usize] = true;
    while let Some(r) = todo.pop() {
        let end = rset.rule_end(r as usize) as usize;
        for i in (rset.start[r as usize] as usize)..end {
            let e = rset.elems[i];
            if e.elem_type == GreType::GreRuleRef && !g.reach[e.value as usize] {
                g.reach[e.value as usize] = true;
                todo.push(e.value);
            }
        }
    }

    g.rev_tail = vec![Vec::new(); nr];
    g.refs_to = vec![Vec::new(); nr];
    let mut tail_to = vec![Vec::<u32>::new(); nr];
    for r in 0..nr {
        if !g.reach[r] {
            continue;
        }
        let mut idx = rset.start[r];
        loop {
            let mut last = K_NONE;
            while !is_end_of_sequence(&rset.elems, idx) {
                if rset.elems[idx as usize].elem_type == GreType::GreRuleRef {
                    g.refs_to[rset.elems[idx as usize].value as usize].push(idx);
                }
                last = idx;
                idx = g.next_unit(idx);
            }
            if last != K_NONE && rset.elems[last as usize].elem_type == GreType::GreRuleRef {
                let target = rset.elems[last as usize].value;
                tail_to[r].push(target);
                g.rev_tail[target as usize].push(r as u32);
            }
            if rset.elems[idx as usize].elem_type == GreType::GreEnd {
                break;
            }
            idx += 1;
        }
    }

    g.bottom_ok = vec![false; nr];
    todo = vec![g.root];
    g.bottom_ok[g.root as usize] = true;
    while let Some(r) = todo.pop() {
        for &t in &tail_to[r as usize] {
            if !g.bottom_ok[t as usize] {
                g.bottom_ok[t as usize] = true;
                todo.push(t);
            }
        }
    }

    g.tops = vec![Vec::new(); g.rep.len()];
    for r in 0..nr {
        if !g.reach[r] {
            continue;
        }
        let mut idx = rset.start[r];
        loop {
            while !is_end_of_sequence(&rset.elems, idx) {
                let e = &rset.elems[idx as usize];
                if is_char_elem(e) || is_token_elem(e) {
                    g.tops[cls[idx as usize] as usize].push(idx);
                }
                idx = g.next_unit(idx);
            }
            if rset.elems[idx as usize].elem_type == GreType::GreEnd {
                break;
            }
            idx += 1;
        }
    }
    work.add((ne * 4) as u64)?;

    g.below = vec![Vec::new(); nr];
    g.below_done = vec![false; nr];
    g.stamp = vec![0; nr];
    Ok(())
}

fn below_of<'a>(
    g: &'a mut GrammarAnalysis<'_>,
    r: u32,
    work: &mut OpWork,
) -> Result<&'a [u32], GbnfLimit> {
    if g.below_done[r as usize] {
        return Ok(&g.below[r as usize]);
    }
    let mut out = Vec::new();
    let mut todo = vec![r];
    g.stamp_now += 1;
    let mark = g.stamp_now;
    g.stamp[r as usize] = mark;
    while let Some(b) = todo.pop() {
        for &q in &g.refs_to[b as usize] {
            let u = q + 1;
            if !is_end_of_sequence(&g.r.elems, u) {
                out.push(u);
            }
        }
        for &t in &g.rev_tail[b as usize] {
            if g.stamp[t as usize] != mark {
                g.stamp[t as usize] = mark;
                todo.push(t);
            }
        }
        work.add((g.refs_to[b as usize].len() + g.rev_tail[b as usize].len() + 1) as u64)?;
    }
    out.sort_unstable();
    out.dedup();
    g.below[r as usize] = out;
    g.below_done[r as usize] = true;
    Ok(&g.below[r as usize])
}

fn preds_of(
    g: &mut GrammarAnalysis<'_>,
    cls: &[u32],
    pos: &[u32],
    out: &mut Vec<(u32, u32)>,
    work: &mut OpWork,
) -> Result<(), GbnfLimit> {
    out.clear();
    let first = pos.first().map(|&p| g.erule[p as usize]).unwrap_or(K_NONE);
    let one_rule = pos.iter().all(|&p| g.erule[p as usize] == first);
    if one_rule {
        if first != K_NONE {
            let below = below_of(g, first, work)?;
            for &u in below {
                out.push((cls[u as usize], u));
            }
        }
    } else {
        g.stamp_now += 1;
        let mark = g.stamp_now;
        let mut todo = Vec::new();
        for &p in pos {
            let r = g.erule[p as usize];
            if g.stamp[r as usize] != mark {
                g.stamp[r as usize] = mark;
                todo.push(r);
            }
        }
        work.add(pos.len() as u64)?;
        while let Some(b) = todo.pop() {
            if g.below_done[b as usize] {
                for &u in &g.below[b as usize] {
                    out.push((cls[u as usize], u));
                }
                work.add((g.below[b as usize].len() + 1) as u64)?;
                continue;
            }
            for &q in &g.refs_to[b as usize] {
                let u = q + 1;
                if !is_end_of_sequence(&g.r.elems, u) {
                    out.push((cls[u as usize], u));
                }
            }
            for &t in &g.rev_tail[b as usize] {
                if g.stamp[t as usize] != mark {
                    g.stamp[t as usize] = mark;
                    todo.push(t);
                }
            }
            work.add((g.refs_to[b as usize].len() + g.rev_tail[b as usize].len() + 1) as u64)?;
        }
    }
    out.sort_unstable();
    out.dedup();
    work.add((out.len() + 1) as u64)?;
    Ok(())
}

fn can_end(g: &GrammarAnalysis<'_>, pos: &[u32]) -> bool {
    pos.iter().any(|&p| g.bottom_ok[g.erule[p as usize] as usize])
}

fn rule_name_of(names: Option<&[String]>, r: u32) -> String {
    if let Some(names) = names {
        if let Some(name) = names.get(r as usize) {
            if !name.is_empty() {
                return format!("'{name}'");
            }
        }
    }
    format!("#{r}")
}

struct Outcome {
    final_: bool,
    mask: i32,
    rem: i32,
}

struct KeyBuilder<'a> {
    vx: &'a GbnfVocabIndex,
    masks: &'a mut Vec<KeyMask>,
    rems: &'a mut Vec<TokenTrie>,
    stats: &'a mut PlanStats,
    n_words: usize,
    bits: Vec<u32>,
    list: Vec<i32>,
    frontier: Vec<(u32, u32)>,
    rents: Vec<TrieEntry>,
    ws: WalkScratch,
}

impl<'a> KeyBuilder<'a> {
    fn new(
        vx: &'a GbnfVocabIndex,
        masks: &'a mut Vec<KeyMask>,
        rems: &'a mut Vec<TokenTrie>,
        stats: &'a mut PlanStats,
    ) -> Self {
        let n_words = ((vx.n_tokens + 31) / 32) as usize;
        Self {
            vx,
            masks,
            rems,
            stats,
            n_words,
            bits: vec![0u32; n_words],
            list: Vec::new(),
            frontier: Vec::new(),
            rents: Vec::new(),
            ws: WalkScratch::default(),
        }
    }

    fn run_walk(
        &mut self,
        dfa: &mut SetDfa,
        s0: i32,
        exits: bool,
        work: &mut OpWork,
    ) -> Result<(bool, bool), GbnfLimit> {
        self.list.clear();
        self.frontier.clear();
        let mut w = Walk {
            trie: &self.vx.trie,
            bits: &mut self.bits,
            resume: false,
            root_base: 0,
            root_c0: 0,
            root_c1: 0,
            exits,
            frontier: Some(&mut self.frontier),
            frontier_tokens: 0,
            frontier_limit: K_ABORT_REM_TOKENS,
            aborted: false,
            list: Some(&mut self.list),
            list_cap: self.n_words,
            list_full: false,
        };
        walk(dfa, s0, &mut w, work, &mut self.ws)?;
        Ok((w.aborted, w.list_full))
    }

    fn store(&mut self, list_full: bool) -> i32 {
        let m = if !list_full {
            let mut v = self.list.clone();
            v.sort_unstable();
            for &id in &v {
                let u = id as u32;
                self.bits[(u >> 5) as usize] &= !(1u32 << (u & 31));
            }
            KeyMask {
                dense: false,
                v: v.into_iter().map(|id| id as u32).collect(),
            }
        } else {
            let v = self.bits.clone();
            self.bits.fill(0);
            self.stats.dense += 1;
            KeyMask { dense: true, v }
        };
        self.stats.bytes += m.v.len() * 4 + size_of::<KeyMask>();
        self.masks.push(m);
        (self.masks.len() - 1) as i32
    }

    fn clear_bits(&mut self, list_full: bool) {
        if !list_full {
            for &id in &self.list {
                let u = id as u32;
                self.bits[(u >> 5) as usize] &= !(1u32 << (u & 31));
            }
        } else {
            self.bits.fill(0);
        }
    }

    fn decide(
        &mut self,
        exits: bool,
        aborted: bool,
        list_full: bool,
        work: &mut OpWork,
    ) -> Result<Option<Outcome>, GbnfLimit> {
        if !exits {
            let mask = self.store(list_full);
            return Ok(Some(Outcome {
                final_: true,
                mask,
                rem: -1,
            }));
        }
        if !aborted {
            self.rents.clear();
            let mut too_many = false;
            for &(n, d) in &self.frontier {
                let a = self.vx.trie.lo[n as usize];
                let b = self.vx.trie.hi[n as usize];
                let tend = self.vx.trie.node[n as usize + 1].tbeg
                    - self.vx.trie.node[n as usize].tbeg;
                work.add((b - a) as u64)?;
                for i in a..b {
                    let id = self.vx.trie.lex[i as usize];
                    if test_bit(&self.bits, id) {
                        continue;
                    }
                    let tail = self.vx.tail[id as usize];
                    if i < a + tend && tail.n_remain == 0 {
                        continue;
                    }
                    self.rents.push(TrieEntry {
                        off: self.vx.off[id as usize] + d,
                        tail,
                        id,
                    });
                }
                if self.rents.len() > K_MAX_REM_ENTRIES {
                    too_many = true;
                    break;
                }
            }
            if !too_many && self.rents.is_empty() {
                let mask = self.store(list_full);
                return Ok(Some(Outcome {
                    final_: true,
                    mask,
                    rem: -1,
                }));
            }
            if !too_many {
                let t = TokenTrie::build(&self.vx.cps, &mut self.rents, 0);
                work.add((self.rents.len() * 16 + t.n_nodes() * 4) as u64)?;
                if t.n_nodes() <= K_MAX_REM_NODES {
                    self.stats.rem_nodes += t.n_nodes();
                    self.stats.max_rem = self.stats.max_rem.max(t.n_nodes());
                    self.stats.bytes += t.bytes();
                    self.rems.push(t);
                    let rem = (self.rems.len() - 1) as i32;
                    let mask = self.store(list_full);
                    return Ok(Some(Outcome {
                        final_: true,
                        mask,
                        rem,
                    }));
                }
            }
        }
        Ok(None)
    }

    fn outcome(
        &mut self,
        dfa: &mut SetDfa,
        s0: i32,
        exits: bool,
        ends: bool,
        work: &mut OpWork,
    ) -> Result<Outcome, GbnfLimit> {
        let (aborted, list_full) = self.run_walk(dfa, s0, exits, work)?;
        if let Some(o) = self.decide(exits, aborted, list_full, work)? {
            return Ok(o);
        }
        let mask = if !ends {
            self.clear_bits(list_full);
            -1
        } else if !aborted {
            self.store(list_full)
        } else {
            self.clear_bits(list_full);
            let (_, whole_full) = self.run_walk(dfa, s0, false, work)?;
            self.store(whole_full)
        };
        Ok(Outcome {
            final_: false,
            mask,
            rem: -1,
        })
    }
}

pub fn plan_build(
    rules: &GbnfRuleSet,
    root: u32,
    vx: Arc<GbnfVocabIndex>,
    rule_names: Option<&[String]>,
) -> Result<MaskPlan, (i32, String)> {
    let t0 = Instant::now();
    let mut work = OpWork::with_limit(K_MAX_COMPILE_WORK);
    let mut cls = Vec::new();
    let mut keys = Vec::<KeyNode>::new();
    let mut masks = Vec::<KeyMask>::new();
    let mut rems = Vec::<TokenTrie>::new();
    let mut stats = PlanStats::default();
    let mut top_key = Vec::new();

    let res: Result<(), (i32, String)> = (|| {
        let mut g = GrammarAnalysis::new(rules, root);
        let max_cps = if vx.trie.depth > 0 {
            vx.trie.depth - 1
        } else {
            0
        };
        let nullable = nullable_rules(rules, &mut work).map_err(|e| (e.status, e.msg))?;
        compute_classes(&mut g, &mut cls, &nullable, max_cps, &mut work)
            .map_err(|e| (e.status, e.msg))?;
        analyse(&mut g, &cls, &mut work).map_err(|e| (e.status, e.msg))?;
        stats.classes = g.rep.len().saturating_sub(1);

        let blind = blind_rule(&g, &nullable, &mut work).map_err(|e| (e.status, e.msg))?;
        if blind != K_NONE {
            return Err((
                RAD_E_UNSUPPORTED,
                format!(
                    "rule {} can never match anything: every way into it leads back into it before any character or its own end",
                    rule_name_of(rule_names, blind)
                ),
            ));
        }

        let mut dfa = SetDfa::new(rules.clone());
        dfa.begin();

        let mut kpos = Vec::<Vec<u32>>::new();
        let mut preds = Vec::<(u32, u32)>::new();
        top_key = vec![-1; g.rep.len()];
        let mut todo = Vec::<i32>::new();
        for c in 1..g.rep.len() {
            if g.tops[c].is_empty() {
                continue;
            }
            keys.push(KeyNode {
                cls: c as u32,
                ..Default::default()
            });
            kpos.push(std::mem::take(&mut g.tops[c]));
            let id = (keys.len() - 1) as i32;
            top_key[c] = id;
            todo.push(id);
        }

        let mut kb = KeyBuilder::new(&vx, &mut masks, &mut rems, &mut stats);
        let mut local = Vec::<u32>::new();
        let mut qi = 0usize;
        while qi < todo.len() {
            let ki = todo[qi];
            qi += 1;

            if dfa.elems() > K_MAX_DFA_ELEMS {
                dfa = SetDfa::new(rules.clone());
            }
            dfa.begin();

            local.clear();
            let mut k = ki;
            while k >= 0 {
                local.push(g.rep[keys[k as usize].cls as usize]);
                k = keys[k as usize].up;
            }

            preds_of(&mut g, &cls, &kpos[ki as usize], &mut preds, &mut work)
                .map_err(|e| (e.status, e.msg))?;
            let ends = can_end(&g, &kpos[ki as usize]);
            keys[ki as usize].can_end = ends;
            kb.stats.max_depth = kb.stats.max_depth.max(keys[ki as usize].depth as usize);

            let s0 = dfa
                .intern(vec![local.clone()], &mut work)
                .map_err(|e| (e.status, e.msg))?;
            let o = kb
                .outcome(&mut dfa, s0, !preds.is_empty(), ends, &mut work)
                .map_err(|e| (e.status, e.msg))?;
            if o.final_ {
                keys[ki as usize].mask = o.mask;
                keys[ki as usize].rem = o.rem;
            } else {
                if keys[ki as usize].depth >= K_MAX_KEY_DEPTH {
                    let top_rule = g.erule[*local.last().unwrap() as usize];
                    return Err((
                        RAD_E_UNSUPPORTED,
                        format!(
                            "the tokens admissible inside rule {} depend on more than {K_MAX_KEY_DEPTH} levels of the parse stack at one position, so its masks cannot be precomputed; restructure it so that what can follow it is decided closer to it",
                            rule_name_of(rule_names, top_rule)
                        ),
                    ));
                }
                keys[ki as usize].extended = true;
                keys[ki as usize].mask = o.mask;
                let depth = keys[ki as usize].depth;
                let mut i = 0usize;
                while i < preds.len() {
                    let c = preds[i].0;
                    let mut at = Vec::new();
                    while i < preds.len() && preds[i].0 == c {
                        at.push(preds[i].1);
                        i += 1;
                    }
                    keys.push(KeyNode {
                        cls: c,
                        up: ki,
                        depth: depth + 1,
                        ..Default::default()
                    });
                    kpos.push(at);
                    let id = (keys.len() - 1) as i32;
                    keys[ki as usize].kids.push((c, id));
                    todo.push(id);
                }
            }
            kpos[ki as usize].clear();
            kb.stats.bytes += size_of::<KeyNode>();
            if kb.stats.bytes > K_MAX_PLAN_BYTES {
                return Err((
                    RAD_E_UNSUPPORTED,
                    format!(
                        "the grammar's precomputed masks need more than {} MiB",
                        K_MAX_PLAN_BYTES >> 20
                    ),
                ));
            }
        }
        Ok(())
    })();

    res?;

    stats.keys = keys.len();
    stats.bytes += cls.len() * 4 + top_key.len() * 4;
    stats.work = work.used;
    stats.ms = t0.elapsed().as_secs_f64() * 1000.0;

    let n_keys = keys.len();
    Ok(MaskPlan {
        rules: rules.clone(),
        vx,
        cls,
        top_key,
        keys,
        masks,
        rems,
        stats,
        rt: Mutex::new(PlanRuntime {
            dfa: None,
            ws: WalkScratch::default(),
            mark: vec![0u32; n_keys],
            epoch: 0,
            slot: vec![-1i32; n_keys],
            groups: Vec::new(),
            ctx: Vec::new(),
            dfa_gen: 0,
        }),
    })
}

fn ensure_dfa<'a>(rt: &'a mut PlanRuntime, rules: &GbnfRuleSet) -> &'a mut SetDfa {
    let rebuild = match &rt.dfa {
        None => true,
        Some(dfa) => dfa.elems() > K_MAX_DFA_ELEMS,
    };
    if rebuild {
        rt.dfa = Some(SetDfa::new(rules.clone()));
        rt.dfa_gen += 1;
    }
    let dfa = rt.dfa.as_mut().unwrap();
    dfa.begin();
    dfa
}

fn key_of(plan: &MaskPlan, s: &[u32], work: &mut OpWork) -> Result<(i32, usize), GbnfLimit> {
    let c0 = plan.cls[*s.last().unwrap() as usize];
    let mut k = if (c0 as usize) < plan.top_key.len() {
        plan.top_key[c0 as usize]
    } else {
        -1
    };
    let mut d = 1usize;
    while k >= 0 && plan.keys[k as usize].extended && d < s.len() {
        let c = plan.cls[s[s.len() - 1 - d] as usize];
        let kids = &plan.keys[k as usize].kids;
        k = kids
            .binary_search_by_key(&c, |&(kc, _)| kc)
            .ok()
            .map(|idx| kids[idx].1)
            .unwrap_or(-1);
        d += 1;
        work.add(8)?;
    }
    if k >= 0 && plan.keys[k as usize].mask < 0 {
        k = -1;
    }
    Ok((k, d))
}

fn or_mask(m: &KeyMask, bits: &mut [u32], work: &mut OpWork) -> Result<(), GbnfLimit> {
    let div = if m.dense { 8 } else { 1 };
    work.add((m.v.len() / div + 1) as u64)?;
    if m.dense {
        for (dst, &src) in bits.iter_mut().zip(m.v.iter()) {
            *dst |= src;
        }
    } else {
        for &id in &m.v {
            bits[(id >> 5) as usize] |= 1u32 << (id & 31);
        }
    }
    Ok(())
}

fn fill_keys(
    plan: &MaskPlan,
    rt: &mut PlanRuntime,
    stacks: &[GbnfStack],
    bits: &mut [u32],
    work: &mut OpWork,
) -> Result<i32, GbnfLimit> {
    rt.epoch = rt.epoch.wrapping_add(1);
    if rt.epoch == 0 {
        rt.mark.fill(0);
        rt.epoch = 1;
    }
    rt.groups.clear();
    let mut completed = false;

    for s in stacks {
        if s.is_empty() {
            completed = true;
            continue;
        }
        let (k, d) = key_of(plan, s, work)?;
        if k < 0 {
            return Ok(RAD_E_STATE);
        }
        let kn = &plan.keys[k as usize];
        if rt.mark[k as usize] != rt.epoch {
            rt.mark[k as usize] = rt.epoch;
            rt.slot[k as usize] = -1;
            or_mask(&plan.masks[kn.mask as usize], bits, work)?;
        }
        if kn.rem < 0 || d >= s.len() {
            continue;
        }
        rt.ctx.clear();
        rt.ctx.extend_from_slice(&s[..s.len() - d]);
        work.add((rt.ctx.len() + 8) as u64)?;
        let c = rt.dfa.as_mut().unwrap().closure(&rt.ctx, work)?;
        if rt.slot[k as usize] < 0 {
            rt.slot[k as usize] = rt.groups.len() as i32;
            rt.groups.push((k, Vec::new()));
        }
        let slot = rt.slot[k as usize] as usize;
        rt.groups[slot].1.push(c);
    }

    if completed {
        work.add((plan.vx.blank.len() + 1) as u64)?;
        for &id in &plan.vx.blank {
            set_bit(bits, id);
        }
    }

    let groups = std::mem::take(&mut rt.groups);
    for (key, mut ctx) in groups {
        let rem_idx = plan.keys[key as usize].rem as usize;
        let x = rt.dfa.as_mut().unwrap().unite(&mut ctx, work)?;
        let mut w = Walk {
            trie: &plan.rems[rem_idx],
            bits,
            resume: false,
            root_base: 0,
            root_c0: 0,
            root_c1: 0,
            exits: false,
            frontier: None,
            frontier_tokens: 0,
            frontier_limit: u64::MAX,
            aborted: false,
            list: None,
            list_cap: 0,
            list_full: false,
        };
        walk(rt.dfa.as_mut().unwrap(), x, &mut w, work, &mut rt.ws)?;
    }

    Ok(RAD_OK)
}

fn fill_resume(
    plan: &MaskPlan,
    rt: &mut PlanRuntime,
    stacks: &[GbnfStack],
    partial: PartialUtf8,
    bits: &mut [u32],
    work: &mut OpWork,
) -> Result<(), GbnfLimit> {
    let r = partial.n_remain as u32;
    let rs = &plan.vx.resume[(r - 1) as usize];
    let s0 = rt
        .dfa
        .as_mut()
        .unwrap()
        .intern(stacks.to_vec(), work)?;
    if s0 < 0 {
        return Ok(());
    }

    let base = partial.value << (6 * r);
    let mut cp_lo = base;
    let mut cp_hi = base | ((1u32 << (6 * r)) - 1);
    if r == 2 {
        if partial.value == 0 {
            cp_lo = 0x0800;
        }
        if partial.value == 0xD {
            cp_hi = 0xD7FF;
        }
    } else if r == 3 {
        if partial.value == 0 {
            cp_lo = 0x10000;
        }
        if cp_hi > 0x10FFFF {
            cp_hi = 0x10FFFF;
        }
    }

    let nd: &[TrieNode] = &rs.trie.node;
    let f0 = nd[0].first;
    let f1 = f0 + nd[0].n_child;
    let (c0, c1) = if cp_lo > cp_hi || cp_hi < base {
        (f0, f0)
    } else {
        let min_edge = cp_lo.saturating_sub(base) + 1;
        let max_edge = (cp_hi - base) + 1;
        let c0 = f0 + nd[f0 as usize..f1 as usize].partition_point(|x| x.cp < min_edge) as u32;
        let c1 = c0 + nd[c0 as usize..f1 as usize].partition_point(|x| x.cp <= max_edge) as u32;
        (c0, c1)
    };

    {
        let mut w = Walk {
            trie: &rs.trie,
            bits,
            resume: true,
            root_base: base,
            root_c0: c0,
            root_c1: c1,
            exits: false,
            frontier: None,
            frontier_tokens: 0,
            frontier_limit: u64::MAX,
            aborted: false,
            list: None,
            list_cap: 0,
            list_full: false,
        };
        walk(rt.dfa.as_mut().unwrap(), s0, &mut w, work, &mut rt.ws)?;
    }

    let dfa = rt.dfa.as_ref().unwrap();
    let st = dfa.st(s0);
    work.add(rs.shorts.len() as u64 * (st.match_cost + 1))?;
    for sh in &rs.shorts {
        let nv = (partial.value << (6 * sh.k as u32)) | sh.bits;
        let rem = (r as i32) - sh.k;
        let lo = nv << (6 * rem as u32);
        if lo < cp_lo || lo > cp_hi {
            continue;
        }
        let tail = PartialUtf8 {
            value: nv,
            n_remain: rem,
        };
        for &top in &st.ctop {
            if match_partial_char(&plan.rules.elems, top, tail) {
                set_bit(bits, sh.id);
                break;
            }
        }
    }

    Ok(())
}

fn plan_step_core<F, O>(
    plan: &MaskPlan,
    n_stacks: usize,
    build_s0: F,
    emit_out: O,
    at: &mut PlanState,
    cps: &[u32],
    work: &mut OpWork,
) -> Result<bool, GbnfLimit>
where
    F: FnOnce(&mut SetDfa, &mut OpWork) -> Result<i32, GbnfLimit>,
    O: FnOnce(&[GbnfStack]),
{
    let mut rt = plan.rt.lock().unwrap();
    let cur_gen = {
        let _ = ensure_dfa(&mut rt, &plan.rules);
        rt.dfa_gen
    };

    let named = at.id >= 0 && at.gen == cur_gen;
    let s0 = if named {
        work.add((n_stacks + 1) as u64)?;
        at.id
    } else {
        build_s0(rt.dfa.as_mut().unwrap(), work)?
    };

    let mut s = s0;
    for &cp in cps {
        if s < 0 {
            break;
        }
        let dfa = rt.dfa.as_mut().unwrap();
        dfa.parted(s, work)?;
        let i = {
            let lo = &dfa.st(s).lo;
            lo.partition_point(|&x| x <= cp) - 1
        };
        work.add(8)?;
        s = dfa.next_interval(s, i, work)?;
    }

    if named && s == s0 {
        return Ok(true);
    }

    at.gen = rt.dfa_gen;
    if s < 0 {
        at.id = -1;
        emit_out(&[]);
        return Ok(false);
    }
    let st = rt.dfa.as_ref().unwrap().st(s);
    at.id = if st.has_empty || !st.ttop.is_empty() {
        -1
    } else {
        s
    };
    emit_out(&st.stacks);
    Ok(false)
}

pub fn plan_step(
    plan: &MaskPlan,
    stacks: &[&GbnfStack],
    at: &mut PlanState,
    cps: &[u32],
    out: &mut GbnfStacks,
    work: &mut OpWork,
) -> Result<bool, GbnfLimit> {
    plan_step_core(
        plan,
        stacks.len(),
        |dfa, w| {
            let mut ps: Vec<&GbnfStack> = Vec::with_capacity(stacks.len());
            let mut elems = 0usize;
            let mut sorted = true;
            for &k in stacks {
                if sorted && !ps.is_empty() && k < *ps.last().unwrap() {
                    sorted = false;
                }
                ps.push(k);
                elems += k.len() + 1;
            }
            let mult = if sorted {
                1
            } else {
                1 + (usize::BITS - ps.len().leading_zeros()) as u64
            };
            w.add(elems as u64 * mult)?;
            if !sorted {
                ps.sort();
            }
            ps.dedup();
            dfa.intern_ptrs(&ps, w)
        },
        |res| {
            out.resize_with(res.len(), Vec::new);
            for (d, s) in out.iter_mut().zip(res.iter()) {
                d.clone_from(s);
            }
        },
        at,
        cps,
        work,
    )
}

pub fn plan_fill(
    plan: &MaskPlan,
    stacks: &[GbnfStack],
    partial: PartialUtf8,
    allow_eog: bool,
    bitmask: &mut [u32],
) -> Result<i32, GbnfLimit> {
    bitmask.fill(0);
    let mut rt = plan.rt.lock().unwrap();
    let _ = ensure_dfa(&mut rt, &plan.rules);
    let mut work = OpWork::default();

    if allow_eog {
        for &id in &plan.vx.eog {
            set_bit(bitmask, id);
        }
    }

    if partial.n_remain < 0 {
        // Invalid carried prefix admits only EOG tokens.
    } else if partial.n_remain > 0 {
        fill_resume(plan, &mut rt, stacks, partial, bitmask, &mut work)?;
    } else {
        let rc = fill_keys(plan, &mut rt, stacks, bitmask, &mut work)?;
        if rc < 0 {
            return Ok(rc);
        }
    }

    if bitmask.iter().any(|&w| w != 0) {
        Ok(RAD_OK)
    } else {
        Ok(RAD_E_STATE)
    }
}

// ============================================================================
// Compiled Program & Runtime State Machine (`GbnfProgram` / `GbnfGrammar`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct GbnfStateKey {
    stacks: GbnfStacks,
    partial: PartialUtf8,
    allow_eog: bool,
    words: usize,
}

struct MaskCache {
    entries: HashMap<GbnfStateKey, (Vec<u32>, u64)>,
    clock: u64,
}

impl MaskCache {
    const K_MAX_MASKS: usize = 512;

    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            clock: 0,
        }
    }

    fn lookup(&mut self, key: &GbnfStateKey, dst: &mut [u32]) -> bool {
        if let Some((mask, used)) = self.entries.get_mut(key) {
            self.clock += 1;
            *used = self.clock;
            dst.copy_from_slice(&mask[..dst.len()]);
            return true;
        }
        false
    }

    fn store(&mut self, key: GbnfStateKey, src: &[u32]) {
        if self.entries.len() >= Self::K_MAX_MASKS && !self.entries.contains_key(&key) {
            if let Some(victim) = self
                .entries
                .iter()
                .min_by_key(|(_, (_, u))| *u)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&victim);
            }
        }
        self.clock += 1;
        self.entries.insert(key, (src.to_vec(), self.clock));
    }
}

pub struct GbnfProgram {
    pub rules: GbnfRuleSet,
    pub start: GbnfStacks,
    pub plan: MaskPlan,
    pub info: GbnfProgramInfo,
    computed: AtomicU64,
    masks: Mutex<MaskCache>,
}

impl GbnfProgram {
    pub fn compile(
        text: &str,
        root: &str,
        vx: Arc<GbnfVocabIndex>,
        tokenizer: Option<&dyn VocabTokenizer>,
    ) -> Result<Arc<Self>, (i32, String)> {
        let t0 = Instant::now();
        let mut parser = GbnfParser::new();
        parser
            .parse(text, tokenizer)
            .map_err(|(rc, msg)| (rc, format!("grammar parse failed: {msg}")))?;
        if parser.rules().is_empty() {
            return Err((RAD_E_FORMAT, "grammar is empty".to_string()));
        }
        let Some(&root_id) = parser.symbol_ids().get(root) else {
            return Err((
                RAD_E_NOTFOUND,
                format!("grammar does not contain a '{root}' symbol"),
            ));
        };

        let mut names = vec![String::new(); parser.rules().len()];
        for (name, &id) in parser.symbol_ids() {
            if (id as usize) < names.len() {
                names[id as usize] = name.clone();
            }
        }

        if let Some(lr) = find_left_recursion(parser.rules()) {
            let name = if names[lr].is_empty() {
                format!("#{lr}")
            } else {
                format!("'{}'", names[lr])
            };
            return Err((
                RAD_E_UNSUPPORTED,
                format!(
                    "left recursion through rule {name}; this state machine is a pushdown automaton and cannot run one"
                ),
            ));
        }

        let rules = GbnfRuleSet::from_rules(parser.rules());
        let mut start = Vec::new();
        {
            let mut work = OpWork::default();
            let mut set = SetBuild::new(&mut work);
            let mut pos = rules.rule_start(root_id as usize);
            loop {
                let mut stack = Vec::new();
                if !is_end_of_sequence(&rules.elems, pos) {
                    stack.push(pos);
                }
                advance_stack(&rules, stack, &mut start, &mut set)
                    .map_err(|e| (RAD_E_UNSUPPORTED, format!("the grammar cannot be run within its bounds: {}", e.msg)))?;
                while !is_end_of_sequence(&rules.elems, pos) {
                    pos += 1;
                }
                if rules.elems[pos as usize].elem_type == GreType::GreAlt {
                    pos += 1;
                } else {
                    break;
                }
            }
        }

        let plan = plan_build(&rules, root_id, vx, Some(&names)).map_err(|(rc, msg)| {
            if rc == RAD_E_FULL {
                (
                    RAD_E_UNSUPPORTED,
                    format!("the grammar cannot be run within its bounds: {msg}"),
                )
            } else {
                (rc, msg)
            }
        })?;

        let info = GbnfProgramInfo {
            rules: rules.n_rules(),
            elements: rules.elems.len(),
            plan_ms: plan.stats.ms,
            plan_work: plan.stats.work,
            keys: plan.stats.keys,
            dense_masks: plan.stats.dense,
            max_key_depth: plan.stats.max_depth,
            rem_nodes: plan.stats.rem_nodes,
            max_rem_nodes: plan.stats.max_rem,
            bytes: plan.stats.bytes + rules.elems.len() * size_of::<GbnfElement>(),
            compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };

        Ok(Arc::new(Self {
            rules,
            start,
            plan,
            info,
            computed: AtomicU64::new(0),
            masks: Mutex::new(MaskCache::new()),
        }))
    }
}

#[derive(Clone, Copy)]
struct Recent {
    token: i32,
    start: u64,
}

#[derive(Clone)]
struct Snapshot {
    stacks: GbnfStacks,
    partial: PartialUtf8,
    awaiting_trigger: bool,
    scan: WordScannerState,
    recent: Vec<Recent>,
    at: PlanState,
}

/// Stateful GBNF grammar recognizer supporting lazy triggers, speculative
/// `push_state` / `rollback`, `accept_token`, `accept_str`, and `fill_mask`.
pub struct GbnfGrammar {
    vocab: Arc<crate::gbnf_trie::OwnedVocab>,
    prog: Arc<GbnfProgram>,
    stacks: GbnfStacks,
    partial_utf8: PartialUtf8,
    at: PlanState,
    saved: Vec<Snapshot>,
    awaiting_trigger: bool,
    trigger_tokens: Vec<i32>,
    scanner: Option<WordScanner>,
    scan: WordScannerState,
    recent: Vec<Recent>,
    cps: Vec<u32>,
    spare: GbnfStacks,
}

impl GbnfGrammar {
    pub fn create(
        text: &str,
        root: &str,
        vocab: Arc<crate::gbnf_trie::OwnedVocab>,
        vx: Arc<GbnfVocabIndex>,
        lazy: bool,
        trigger_words: &[&str],
        trigger_tokens: &[i32],
    ) -> Result<Self, (i32, String)> {
        if lazy && trigger_words.is_empty() && trigger_tokens.is_empty() {
            return Err((
                RAD_E_INVAL,
                "a lazy grammar needs at least one word or token trigger; without one it never constrains"
                    .to_string(),
            ));
        }

        let prog = GbnfProgram::compile(text, root, vx, Some(vocab.as_ref()))?;
        let scanner = if !trigger_words.is_empty() {
            let mut sc = WordScanner::new();
            sc.build(trigger_words)?;
            Some(sc)
        } else {
            None
        };

        let stacks = prog.start.clone();
        Ok(Self {
            vocab,
            prog,
            stacks,
            partial_utf8: PartialUtf8::default(),
            at: PlanState::default(),
            saved: Vec::new(),
            awaiting_trigger: lazy,
            trigger_tokens: trigger_tokens.to_vec(),
            scanner,
            scan: WordScannerState::default(),
            recent: Vec::new(),
            cps: Vec::new(),
            spare: Vec::new(),
        })
    }

    pub fn complete(&self) -> bool {
        self.stacks.iter().any(Vec::is_empty)
    }

    pub fn masks_walked(&self) -> u64 {
        self.prog.computed.load(Ordering::Relaxed)
    }

    pub fn awaiting_trigger(&self) -> bool {
        self.awaiting_trigger
    }

    pub fn stacks(&self) -> &GbnfStacks {
        &self.stacks
    }

    pub fn partial(&self) -> PartialUtf8 {
        self.partial_utf8
    }

    pub fn program_info(&self) -> &GbnfProgramInfo {
        &self.prog.info
    }

    pub fn push_state(&mut self) {
        self.saved.push(Snapshot {
            stacks: self.stacks.clone(),
            partial: self.partial_utf8,
            awaiting_trigger: self.awaiting_trigger,
            scan: self.scan,
            recent: self.recent.clone(),
            at: self.at,
        });
    }

    pub fn rollback(&mut self) -> i32 {
        let Some(s) = self.saved.pop() else {
            return RAD_E_STATE;
        };
        self.stacks = s.stacks;
        self.partial_utf8 = s.partial;
        self.awaiting_trigger = s.awaiting_trigger;
        self.scan = s.scan;
        self.recent = s.recent;
        self.at = s.at;
        RAD_OK
    }

    fn accept_token_piece(&mut self, token: i32, piece: &[u8]) -> i32 {
        match self.accept_token_piece_impl(token, piece) {
            Ok(rc) => rc,
            Err(_) => {
                self.stacks.clear();
                self.at = PlanState::default();
                RAD_E_FULL
            }
        }
    }

    fn accept_token_piece_impl(&mut self, token: i32, piece: &[u8]) -> Result<i32, GbnfLimit> {
        let partial = decode_utf8(piece, self.partial_utf8, &mut self.cps);
        let n_cps = self.cps.len() - 1;
        let mut work = OpWork::default();
        let mut new_stacks = Vec::new();
        let mut current: Vec<&GbnfStack> = Vec::with_capacity(self.stacks.len());

        {
            let mut new_set = SetBuild::new(&mut work);
            for stack in &self.stacks {
                let Some(&pos) = stack.last() else {
                    continue;
                };
                let el = &self.prog.rules.elems[pos as usize];
                if is_token_elem(el) {
                    if !match_token(el, token) {
                        continue;
                    }
                    let mut next = stack[..stack.len() - 1].to_vec();
                    if !is_end_of_sequence(&self.prog.rules.elems, pos + 1) {
                        next.push(pos + 1);
                    }
                    advance_stack(&self.prog.rules, next, &mut new_stacks, &mut new_set)?;
                } else {
                    current.push(stack);
                }
            }
        }

        let mut out = std::mem::take(&mut self.spare);
        if partial.n_remain < 0 {
            out.clear();
            self.at = PlanState::default();
        } else if n_cps > 0 && !current.is_empty() {
            let mut at = self.at;
            let same = plan_step(
                &self.prog.plan,
                &current,
                &mut at,
                &self.cps[..n_cps],
                &mut out,
                &mut work,
            )?;
            self.at = at;
            if same {
                self.spare = out;
                self.partial_utf8 = partial;
                return Ok(RAD_OK);
            }
        } else {
            out.clear();
            out.extend(current.iter().map(|&s| s.clone()));
            self.at = PlanState::default();
        }

        if !new_stacks.is_empty() {
            let mut new_set = SetBuild::new(&mut work);
            for s in out {
                new_set.insert(&mut new_stacks, s)?;
            }
            out = new_stacks;
            self.at = PlanState::default();
        }

        self.spare = std::mem::replace(&mut self.stacks, out);
        self.partial_utf8 = partial;
        if self.stacks.is_empty() {
            Ok(RAD_E_STATE)
        } else {
            Ok(RAD_OK)
        }
    }

    pub fn accept_token(&mut self, token: i32) -> i32 {
        use crate::gbnf_trie::VocabSource;
        let piece = self.vocab.token_piece(token).to_vec();

        if self.awaiting_trigger {
            if self.trigger_tokens.contains(&token) {
                self.awaiting_trigger = false;
                self.recent.clear();
                return self.accept_token_piece(token, &piece);
            }
            let Some(scanner) = &self.scanner else {
                return RAD_OK;
            };
            self.recent.push(Recent {
                token,
                start: self.scan.off,
            });
            let start = scanner.feed(&mut self.scan, &piece);
            if start == WORD_SCANNER_NPOS {
                let reach = (scanner.max_len() as u64).saturating_sub(1);
                let keep = self.scan.off.saturating_sub(reach);
                let mut drop_cnt = 0usize;
                while drop_cnt < self.recent.len() {
                    let end = if drop_cnt + 1 < self.recent.len() {
                        self.recent[drop_cnt + 1].start
                    } else {
                        self.scan.off
                    };
                    if end > keep {
                        break;
                    }
                    drop_cnt += 1;
                }
                if drop_cnt > 0 {
                    self.recent.drain(..drop_cnt);
                }
                return RAD_OK;
            }

            self.awaiting_trigger = false;
            let replay = std::mem::take(&mut self.recent);
            for (i, r) in replay.iter().enumerate() {
                let ts = r.start;
                let te = if i + 1 < replay.len() {
                    replay[i + 1].start
                } else {
                    self.scan.off
                };
                if te <= start {
                    continue;
                }
                let pc = self.vocab.token_piece(r.token).to_vec();
                let rc = if ts >= start {
                    self.accept_token_piece(r.token, &pc)
                } else {
                    self.accept_token_piece(r.token, &pc[(start - ts) as usize..])
                };
                if rc < 0 {
                    return rc;
                }
            }
            return RAD_OK;
        }

        if self.vocab.is_eog(token) {
            return if self.complete() { RAD_OK } else { RAD_E_STATE };
        }

        self.accept_token_piece(token, &piece)
    }

    pub fn accept_str(&mut self, piece: &str) -> i32 {
        let mut cps = Vec::new();
        let partial = decode_utf8(piece.as_bytes(), self.partial_utf8, &mut cps);
        if partial.n_remain < 0 {
            self.stacks.clear();
            return RAD_E_STATE;
        }
        self.at = PlanState::default();
        let mut work = OpWork::default();

        for &chr in &cps[..cps.len() - 1] {
            let mut next = Vec::new();
            let mut next_set = SetBuild::new(&mut work);
            for s in &self.stacks {
                let Some(&pos) = s.last() else {
                    continue;
                };
                let el = &self.prog.rules.elems[pos as usize];
                if is_token_elem(el) {
                    continue;
                }
                let (matched, after) = match_char(&self.prog.rules.elems, pos, chr);
                if next_set.work.add((after - pos) as u64).is_err() {
                    self.stacks.clear();
                    return RAD_E_FULL;
                }
                if !matched {
                    continue;
                }
                let mut nxt = s[..s.len() - 1].to_vec();
                if !is_end_of_sequence(&self.prog.rules.elems, after) {
                    nxt.push(after);
                }
                if advance_stack(&self.prog.rules, nxt, &mut next, &mut next_set).is_err() {
                    self.stacks.clear();
                    return RAD_E_FULL;
                }
            }
            self.stacks = next;
            if self.stacks.is_empty() {
                return RAD_E_STATE;
            }
        }
        self.partial_utf8 = partial;
        RAD_OK
    }

    pub fn fill_mask(&self, bitmask: &mut [u32]) -> i32 {
        use crate::gbnf_trie::VocabSource;
        let n_tok = self.vocab.n_tokens() as i64;
        let need_words = bitmask_words(n_tok) as usize;
        if bitmask.len() < need_words {
            return RAD_E_SHAPE;
        }
        if self.awaiting_trigger {
            bitmask.fill(u32::MAX);
            return RAD_OK;
        }

        let mut sorted = self.stacks.clone();
        sorted.sort();
        let key = GbnfStateKey {
            stacks: sorted,
            partial: self.partial_utf8,
            allow_eog: self.complete(),
            words: bitmask.len(),
        };
        if self.prog.masks.lock().unwrap().lookup(&key, bitmask) {
            return RAD_OK;
        }

        self.prog.computed.fetch_add(1, Ordering::Relaxed);
        if self.stacks.is_empty() {
            bitmask.fill(0);
            return RAD_E_STATE;
        }
        match plan_fill(
            &self.prog.plan,
            &self.stacks,
            self.partial_utf8,
            self.complete(),
            bitmask,
        ) {
            Ok(RAD_OK) => {
                self.prog.masks.lock().unwrap().store(key, bitmask);
                RAD_OK
            }
            Ok(rc) => rc,
            Err(e) => e.status,
        }
    }
}

// ============================================================================
// C ABI exports for `GbnfVocabIndex` (shared), `MaskPlan`, `GbnfParser`,
// and `find_left_recursion`
// ============================================================================

/// Shared handle holding `Arc<GbnfVocabIndex>` so `VocabIndex` and `MaskPlan`
/// share one vocabulary index without cloning.
pub struct SharedVocabIndex(pub Arc<GbnfVocabIndex>);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RadRustGbnfPlanStats {
    pub ms: f64,
    pub work: u64,
    pub classes: usize,
    pub keys: usize,
    pub max_depth: usize,
    pub dense: usize,
    pub rem_nodes: usize,
    pub max_rem: usize,
    pub bytes: usize,
}

pub type RadRustGbnfFetchStacksFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    out_lens: *mut *const u32,
    out_elems: *mut *const u32,
);

pub type RadRustGbnfOutStacksFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    lens: *const u32,
    n_stacks: usize,
    elems: *const u32,
);

pub type RadRustGbnfTokenizeFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    text: *const u8,
    text_len: usize,
    out_id: *mut i32,
) -> i32;

pub type RadRustGbnfSymFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    name: *const u8,
    name_len: usize,
    id: u32,
);

pub type RadRustGbnfRuleFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    rule_id: u32,
    elems: *const GbnfElement,
    n_elems: usize,
);

unsafe fn write_err(buf: *mut u8, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, n);
    *buf.add(n) = 0;
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_shared_vocab_build(
    n_tokens: i32,
    pieces: *const *const u8,
    piece_lens: *const usize,
    is_eog: *const u8,
) -> *mut SharedVocabIndex {
    match build_vocab_index_raw(n_tokens, pieces, piece_lens, is_eog) {
        Ok(idx) => Box::into_raw(Box::new(SharedVocabIndex(Arc::new(idx)))),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_shared_vocab_free(vx: *mut SharedVocabIndex) {
    if !vx.is_null() {
        drop(Box::from_raw(vx));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_shared_vocab_info(
    vx: *const SharedVocabIndex,
    out: *mut RadRustGbnfVocabInfo,
) -> i32 {
    if vx.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    let idx = &(*vx).0;
    *out = RadRustGbnfVocabInfo {
        build_ms: idx.build_ms,
        bytes: idx.bytes(),
        n_tokens: idx.n_tokens,
        trie_nodes: idx.trie.n_nodes(),
        trie_depth: idx.trie.depth,
        resume_counts: [
            idx.resume[0].trie.lex.len(),
            idx.resume[1].trie.lex.len(),
            idx.resume[2].trie.lex.len(),
        ],
    };
    RAD_OK
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_plan_build(
    elems: *const GbnfElement,
    n_elems: usize,
    rule_starts: *const u32,
    n_rules: usize,
    root: u32,
    vx: *const SharedVocabIndex,
    rule_names: *const *const u8,
    rule_name_lens: *const usize,
    n_rule_names: usize,
    out_plan: *mut *mut MaskPlan,
    out_stats: *mut RadRustGbnfPlanStats,
    err_buf: *mut u8,
    err_cap: usize,
) -> i32 {
    if vx.is_null()
        || out_plan.is_null()
        || (n_elems > 0 && elems.is_null())
        || (n_rules > 0 && rule_starts.is_null())
        || (n_rule_names > 0 && (rule_names.is_null() || rule_name_lens.is_null()))
    {
        return RAD_E_INVAL;
    }
    *out_plan = std::ptr::null_mut();

    let rules = GbnfRuleSet {
        elems: if n_elems == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(elems, n_elems).to_vec()
        },
        start: if n_rules == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(rule_starts, n_rules).to_vec()
        },
    };

    let names = if n_rule_names > 0 {
        let mut v = Vec::with_capacity(n_rule_names);
        for i in 0..n_rule_names {
            let p = *rule_names.add(i);
            let len = *rule_name_lens.add(i);
            if p.is_null() || len == 0 {
                v.push(String::new());
            } else {
                let s = std::slice::from_raw_parts(p, len);
                v.push(String::from_utf8_lossy(s).into_owned());
            }
        }
        Some(v)
    } else {
        None
    };

    match plan_build(&rules, root, (*vx).0.clone(), names.as_deref()) {
        Ok(plan) => {
            if !out_stats.is_null() {
                *out_stats = RadRustGbnfPlanStats {
                    ms: plan.stats.ms,
                    work: plan.stats.work,
                    classes: plan.stats.classes,
                    keys: plan.stats.keys,
                    max_depth: plan.stats.max_depth,
                    dense: plan.stats.dense,
                    rem_nodes: plan.stats.rem_nodes,
                    max_rem: plan.stats.max_rem,
                    bytes: plan.stats.bytes,
                };
            }
            *out_plan = Box::into_raw(Box::new(plan));
            RAD_OK
        }
        Err((rc, msg)) => {
            write_err(err_buf, err_cap, &msg);
            rc
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_plan_free(plan: *mut MaskPlan) {
    if !plan.is_null() {
        drop(Box::from_raw(plan));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_plan_fill(
    plan: *const MaskPlan,
    stack_lens: *const u32,
    stack_elems: *const u32,
    n_stacks: usize,
    partial: PartialUtf8,
    allow_eog: bool,
    bitmask: *mut u32,
    n_words: i64,
    err_buf: *mut u8,
    err_cap: usize,
) -> i32 {
    if plan.is_null() || bitmask.is_null() || n_words < 0 || (n_stacks > 0 && stack_lens.is_null()) {
        return RAD_E_INVAL;
    }
    let plan = &*plan;
    if n_words < bitmask_words(plan.vx.n_tokens as i64) {
        return RAD_E_SHAPE;
    }
    let mut stacks = Vec::with_capacity(n_stacks);
    if n_stacks > 0 {
        let lens = std::slice::from_raw_parts(stack_lens, n_stacks);
        let total: usize = lens.iter().map(|&l| l as usize).sum();
        if total > 0 && stack_elems.is_null() {
            return RAD_E_INVAL;
        }
        let elems = if total == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(stack_elems, total)
        };
        let mut off = 0usize;
        for &l in lens {
            let lu = l as usize;
            stacks.push(elems[off..off + lu].to_vec());
            off += lu;
        }
    }
    let bm = std::slice::from_raw_parts_mut(bitmask, n_words as usize);
    match plan_fill(plan, &stacks, partial, allow_eog, bm) {
        Ok(rc) => rc,
        Err(limit) => {
            write_err(err_buf, err_cap, &limit.msg);
            limit.status
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_plan_step(
    plan: *const MaskPlan,
    n_stacks: usize,
    fetch_cb: Option<RadRustGbnfFetchStacksFn>,
    out_cb: Option<RadRustGbnfOutStacksFn>,
    ctx: *mut c_void,
    at: *mut PlanState,
    cps: *const u32,
    n_cps: usize,
    work_used: *mut u64,
    work_limit: u64,
    out_same: *mut bool,
    err_buf: *mut u8,
    err_cap: usize,
) -> i32 {
    if plan.is_null() || at.is_null() || out_same.is_null() || (n_cps > 0 && cps.is_null()) {
        return RAD_E_INVAL;
    }
    let plan = &*plan;
    let cps_slice = if n_cps == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(cps, n_cps)
    };
    let mut work = OpWork {
        used: if work_used.is_null() { 0 } else { *work_used },
        limit: work_limit,
    };

    let build_s0 = |dfa: &mut SetDfa, w: &mut OpWork| -> Result<i32, GbnfLimit> {
        if n_stacks == 0 {
            return Ok(-1);
        }
        let Some(fetch) = fetch_cb else {
            return Ok(-1);
        };
        let mut lens_ptr: *const u32 = std::ptr::null();
        let mut elems_ptr: *const u32 = std::ptr::null();
        fetch(ctx, &mut lens_ptr, &mut elems_ptr);
        if lens_ptr.is_null() {
            return Ok(-1);
        }
        let lens = std::slice::from_raw_parts(lens_ptr, n_stacks);
        let total: usize = lens.iter().map(|&l| l as usize).sum();
        let elems = if total == 0 || elems_ptr.is_null() {
            &[][..]
        } else {
            std::slice::from_raw_parts(elems_ptr, total)
        };
        let mut owned = Vec::with_capacity(n_stacks);
        let mut off = 0usize;
        for &l in lens {
            let lu = l as usize;
            owned.push(elems[off..off + lu].to_vec());
            off += lu;
        }
        dfa.intern(owned, w)
    };

    let emit_out = |res: &[GbnfStack]| {
        let Some(cb) = out_cb else {
            return;
        };
        if res.is_empty() {
            cb(ctx, std::ptr::null(), 0, std::ptr::null());
            return;
        }
        let mut lens = Vec::with_capacity(res.len());
        let total: usize = res.iter().map(Vec::len).sum();
        let mut flat = Vec::with_capacity(total);
        for s in res {
            lens.push(s.len() as u32);
            flat.extend_from_slice(s);
        }
        cb(ctx, lens.as_ptr(), lens.len(), flat.as_ptr());
    };

    let res = plan_step_core(plan, n_stacks, build_s0, emit_out, &mut *at, cps_slice, &mut work);
    if !work_used.is_null() {
        *work_used = work.used;
    }
    match res {
        Ok(same) => {
            *out_same = same;
            RAD_OK
        }
        Err(limit) => {
            write_err(err_buf, err_cap, &limit.msg);
            limit.status
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_find_left_recursion(
    elems: *const GbnfElement,
    n_elems: usize,
    rule_starts: *const u32,
    n_rules: usize,
) -> i64 {
    if n_rules == 0 {
        return -1;
    }
    if elems.is_null() || rule_starts.is_null() {
        return -1;
    }
    let all = std::slice::from_raw_parts(elems, n_elems);
    let starts = std::slice::from_raw_parts(rule_starts, n_rules);
    let mut rules = Vec::with_capacity(n_rules);
    for i in 0..n_rules {
        let s = starts[i] as usize;
        let e = if i + 1 < n_rules {
            starts[i + 1] as usize
        } else {
            n_elems
        };
        rules.push(all[s..e].to_vec());
    }
    find_left_recursion(&rules).map(|r| r as i64).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_parse(
    src: *const c_char,
    tokenize_cb: Option<RadRustGbnfTokenizeFn>,
    sym_cb: Option<RadRustGbnfSymFn>,
    rule_cb: Option<RadRustGbnfRuleFn>,
    ctx: *mut c_void,
    err_buf: *mut u8,
    err_cap: usize,
) -> i32 {
    if src.is_null() {
        return RAD_E_INVAL;
    }
    let Ok(src_str) = CStr::from_ptr(src).to_str() else {
        write_err(err_buf, err_cap, "invalid UTF-8 in grammar");
        return RAD_E_FORMAT;
    };
    struct CTokenizer {
        cb: RadRustGbnfTokenizeFn,
        ctx: *mut c_void,
    }
    impl VocabTokenizer for CTokenizer {
        fn tokenize(&self, text: &str, out: &mut Vec<i32>) -> i32 {
            let mut id = -1i32;
            let rc = unsafe { (self.cb)(self.ctx, text.as_ptr(), text.len(), &mut id) };
            if rc < 0 {
                return rc;
            }
            out.push(id);
            RAD_OK
        }
    }
    let tok = tokenize_cb.map(|cb| CTokenizer { cb, ctx });
    let tok_ref: Option<&dyn VocabTokenizer> = tok.as_ref().map(|t| t as &dyn VocabTokenizer);
    let mut parser = GbnfParser::new();
    match parser.parse(src_str, tok_ref) {
        Ok(()) => {
            if let Some(scb) = sym_cb {
                for (name, &id) in parser.symbol_ids() {
                    scb(ctx, name.as_ptr(), name.len(), id);
                }
            }
            if let Some(rcb) = rule_cb {
                for (idx, rule) in parser.rules().iter().enumerate() {
                    rcb(ctx, idx as u32, rule.as_ptr(), rule.len());
                }
            }
            RAD_OK
        }
        Err((rc, msg)) => {
            write_err(err_buf, err_cap, &msg);
            rc
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gbnf_trie::{OwnedVocab, VocabSource};

    fn test_vocab() -> (Arc<OwnedVocab>, Arc<GbnfVocabIndex>) {
        let mut v = OwnedVocab::new();
        for b in 1u8..=127u8 {
            v.add([b], false);
        }
        let pieces: [&[u8]; 8] = [
            b"true",
            b"false",
            b"null",
            b"{\"a\":",
            b"\"ok\"",
            "日".as_bytes(),
            b"\xe6\x97",
            b"\xa5",
        ];
        for s in pieces {
            v.add(s, false);
        }
        v.add("<|end|>", true);
        let vx = Arc::new(GbnfVocabIndex::build(&v));
        (Arc::new(v), vx)
    }

    #[test]
    fn parser_closure_and_left_recursion() {
        let mut p = GbnfParser::new();
        p.parse("root ::= \"a\" [b-d]+ (\"x\" | \"y\")?\n", None)
            .unwrap();
        let rset = GbnfRuleSet::from_rules(p.rules());
        assert!(rset.n_rules() >= 3);
        assert_eq!(find_left_recursion(p.rules()), None);

        // Indirect left recursion through nullable prefix must be detected.
        let mut p2 = GbnfParser::new();
        p2.parse("e ::= \"x\" | \"\"\nroot ::= e root \"c\" | \"a\"\n", None)
            .unwrap();
        assert!(find_left_recursion(p2.rules()).is_some());

        // Empty alternative at EOF and leading `|`.
        let mut p_empty = GbnfParser::new();
        p_empty
            .parse("root ::= \"a\" x \"b\"\nx ::= | \"c\" | y\ny ::= \"d\" |\n", None)
            .unwrap();
        assert_eq!(find_left_recursion(p_empty.rules()), None);

        // Right recursion / nullable star is NOT left recursion.
        let mut p3 = GbnfParser::new();
        p3.parse("root ::= (\"a\"?)*\n", None).unwrap();
        assert_eq!(find_left_recursion(p3.rules()), None);
    }

    #[test]
    fn json_grammar_mask_accept_and_rollback() {
        let (v, vx) = test_vocab();
        let grammar = r#"
root ::= "{" ws "\"a\":" ws value ws "}"
value ::= "true" | "false" | "null"
ws ::= [ \t\n]*
"#;
        let mut g = GbnfGrammar::create(grammar, "root", v.clone(), vx, false, &[], &[]).unwrap();
        let words = bitmask_words(v.n_tokens() as i64) as usize;
        let mut mask = vec![0u32; words];

        assert_eq!(g.fill_mask(&mut mask), RAD_OK);
        let id_lbrace = (0..v.n_tokens())
            .find(|&id| v.token_piece(id) == b"{")
            .unwrap();
        let id_eog = (0..v.n_tokens()).find(|&id| v.is_eog(id)).unwrap();
        assert_ne!(mask[id_lbrace as usize / 32] & (1 << (id_lbrace % 32)), 0);
        assert_eq!(mask[id_eog as usize / 32] & (1 << (id_eog % 32)), 0);

        g.push_state();
        assert_eq!(g.accept_str("{\"a\":false}"), RAD_OK);
        assert!(g.complete());
        assert_eq!(g.fill_mask(&mut mask), RAD_OK);
        assert_ne!(mask[id_eog as usize / 32] & (1 << (id_eog % 32)), 0);

        assert_eq!(g.rollback(), RAD_OK);
        assert!(!g.complete());
        assert_eq!(g.accept_str("{\"a\": true}"), RAD_OK);
        assert!(g.complete());
        assert_eq!(g.accept_token(id_eog), RAD_OK);
    }

    #[test]
    fn lazy_trigger_replay_and_token_terminal() {
        let (v, vx) = test_vocab();
        let grammar = r#"root ::= "<tool>" "ok""#;
        let mut g = GbnfGrammar::create(
            grammar,
            "root",
            v.clone(),
            vx,
            true,
            &["<tool>"],
            &[],
        )
        .unwrap();
        assert!(g.awaiting_trigger());

        let words = bitmask_words(v.n_tokens() as i64) as usize;
        let mut mask = vec![0u32; words];
        assert_eq!(g.fill_mask(&mut mask), RAD_OK);
        assert!(mask.iter().all(|&w| w == u32::MAX));

        for &b in b"hello <too" {
            let tok = (0..v.n_tokens()).find(|&id| v.token_piece(id) == [b]).unwrap();
            assert_eq!(g.accept_token(tok), RAD_OK);
            assert!(g.awaiting_trigger());
        }
        let tok_l = (0..v.n_tokens()).find(|&id| v.token_piece(id) == b"l").unwrap();
        let tok_gt = (0..v.n_tokens()).find(|&id| v.token_piece(id) == b">").unwrap();
        assert_eq!(g.accept_token(tok_l), RAD_OK);
        assert!(g.awaiting_trigger());
        assert_eq!(g.accept_token(tok_gt), RAD_OK);
        assert!(!g.awaiting_trigger());

        let tok_ok = (0..v.n_tokens()).find(|&id| v.token_piece(id) == b"\"ok\"").unwrap();
        let tok_o = (0..v.n_tokens()).find(|&id| v.token_piece(id) == b"o").unwrap();
        let tok_k = (0..v.n_tokens()).find(|&id| v.token_piece(id) == b"k").unwrap();
        assert_eq!(g.fill_mask(&mut mask), RAD_OK);
        assert_eq!(mask[tok_ok as usize / 32] & (1 << (tok_ok % 32)), 0);
        assert_ne!(mask[tok_o as usize / 32] & (1 << (tok_o % 32)), 0);
        assert_eq!(g.accept_token(tok_o), RAD_OK);
        assert_eq!(g.accept_token(tok_k), RAD_OK);
        assert!(g.complete());
    }

    #[test]
    fn split_utf8_resume_mask_and_token_negation() {
        let (v, vx) = test_vocab();
        let mut g = GbnfGrammar::create(
            "root ::= \"日\" \"!\"",
            "root",
            v.clone(),
            vx.clone(),
            false,
            &[],
            &[],
        )
        .unwrap();

        let id_head = (0..v.n_tokens())
            .find(|&id| v.token_piece(id) == b"\xe6\x97")
            .unwrap();
        let id_tail = (0..v.n_tokens())
            .find(|&id| v.token_piece(id) == b"\xa5")
            .unwrap();
        let id_bang = (0..v.n_tokens())
            .find(|&id| v.token_piece(id) == b"!")
            .unwrap();
        let id_a = (0..v.n_tokens())
            .find(|&id| v.token_piece(id) == b"a")
            .unwrap();

        let words = bitmask_words(v.n_tokens() as i64) as usize;
        let mut mask = vec![0u32; words];

        assert_eq!(g.fill_mask(&mut mask), RAD_OK);
        assert_ne!(mask[id_head as usize / 32] & (1 << (id_head % 32)), 0);

        // Step across the split UTF-8 boundary: \xe6\x97 leaves n_remain == 1.
        assert_eq!(g.accept_token(id_head), RAD_OK);
        assert_eq!(g.partial().n_remain, 1);

        // Resume mask must admit `\xa5` and forbid ASCII `a` or `!`.
        assert_eq!(g.fill_mask(&mut mask), RAD_OK);
        assert_ne!(mask[id_tail as usize / 32] & (1 << (id_tail % 32)), 0);
        assert_eq!(mask[id_a as usize / 32] & (1 << (id_a % 32)), 0);
        assert_eq!(mask[id_bang as usize / 32] & (1 << (id_bang % 32)), 0);

        assert_eq!(g.accept_token(id_tail), RAD_OK);
        assert_eq!(g.partial().n_remain, 0);
        assert_eq!(g.accept_token(id_bang), RAD_OK);
        assert!(g.complete());

        // Also test `<[id]>` and `!<[id]>` token terminals.
        let tok_grammar = format!("root ::= \"a\" !<[{id_a}]>");
        let mut g2 =
            GbnfGrammar::create(&tok_grammar, "root", v.clone(), vx, false, &[], &[]).unwrap();
        assert_eq!(g2.accept_token(id_a), RAD_OK);
        assert_eq!(g2.fill_mask(&mut mask), RAD_OK);
        assert_eq!(mask[id_a as usize / 32] & (1 << (id_a % 32)), 0);
        assert_ne!(mask[id_bang as usize / 32] & (1 << (id_bang % 32)), 0);
        assert_eq!(g2.accept_token(id_bang), RAD_OK);
        assert!(g2.complete());
    }

    #[test]
    fn c_abi_shared_vocab_plan_parse_and_left_recursion() {
        use std::ffi::CString;

        let (v, _) = test_vocab();
        let n = v.n_tokens() as usize;
        let ptrs: Vec<*const u8> = (0..n).map(|i| v.token_piece(i as i32).as_ptr()).collect();
        let lens: Vec<usize> = (0..n).map(|i| v.token_piece(i as i32).len()).collect();
        let eogs: Vec<u8> = (0..n)
            .map(|i| if v.is_eog(i as i32) { 1 } else { 0 })
            .collect();

        unsafe {
            let svx = rad_rust_gbnf_shared_vocab_build(
                n as i32,
                ptrs.as_ptr(),
                lens.as_ptr(),
                eogs.as_ptr(),
            );
            assert!(!svx.is_null());
            let mut vinfo = RadRustGbnfVocabInfo::default();
            assert_eq!(rad_rust_gbnf_shared_vocab_info(svx, &mut vinfo), RAD_OK);
            assert_eq!(vinfo.n_tokens, n as i32);

            let csrc = CString::new("root ::= \"true\" | \"false\"\n").unwrap();
            struct Parsed {
                syms: BTreeMap<String, u32>,
                rules: GbnfRules,
            }
            let mut parsed = Parsed {
                syms: BTreeMap::new(),
                rules: Vec::new(),
            };
            unsafe extern "C" fn on_sym(
                ctx: *mut c_void,
                name: *const u8,
                name_len: usize,
                id: u32,
            ) {
                let p = &mut *(ctx as *mut Parsed);
                let s = std::str::from_utf8(std::slice::from_raw_parts(name, name_len))
                    .unwrap()
                    .to_string();
                p.syms.insert(s, id);
            }
            unsafe extern "C" fn on_rule(
                ctx: *mut c_void,
                rule_id: u32,
                elems: *const GbnfElement,
                n_elems: usize,
            ) {
                let p = &mut *(ctx as *mut Parsed);
                let uid = rule_id as usize;
                if p.rules.len() <= uid {
                    p.rules.resize_with(uid + 1, Vec::new);
                }
                p.rules[uid] = std::slice::from_raw_parts(elems, n_elems).to_vec();
            }

            let mut err_buf = [0u8; 256];
            assert_eq!(
                rad_rust_gbnf_parse(
                    csrc.as_ptr(),
                    None,
                    Some(on_sym),
                    Some(on_rule),
                    (&mut parsed as *mut Parsed).cast(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                ),
                RAD_OK
            );
            let rset = GbnfRuleSet::from_rules(&parsed.rules);
            assert_eq!(
                rad_rust_gbnf_find_left_recursion(
                    rset.elems.as_ptr(),
                    rset.elems.len(),
                    rset.start.as_ptr(),
                    rset.start.len(),
                ),
                -1
            );

            let mut plan: *mut MaskPlan = std::ptr::null_mut();
            let mut stats = RadRustGbnfPlanStats::default();
            assert_eq!(
                rad_rust_gbnf_plan_build(
                    rset.elems.as_ptr(),
                    rset.elems.len(),
                    rset.start.as_ptr(),
                    rset.start.len(),
                    parsed.syms["root"],
                    svx,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    &mut plan,
                    &mut stats,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                ),
                RAD_OK
            );
            assert!(!plan.is_null());

            let words = bitmask_words(n as i64) as usize;
            let mut bm = vec![0u32; words];
            let slens = [1u32, 1u32];
            let selems = [0u32, 5u32];
            assert_eq!(
                rad_rust_gbnf_plan_fill(
                    plan,
                    slens.as_ptr(),
                    selems.as_ptr(),
                    2,
                    PartialUtf8::default(),
                    false,
                    bm.as_mut_ptr(),
                    words as i64,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                ),
                RAD_OK
            );
            let id_true = (0..n as i32)
                .find(|&id| v.token_piece(id) == b"true")
                .unwrap() as usize;
            assert_ne!(bm[id_true / 32] & (1 << (id_true % 32)), 0);

            rad_rust_gbnf_plan_free(plan);
            rad_rust_gbnf_shared_vocab_free(svx);
        }
    }
}
