//! UTF-8 partial/complete decoder, lexicographic `TokenTrie`, and parallel
//! `GbnfVocabIndex` builder (Opt 4), mirroring `core/sample/gbnf.h`,
//! `core/sample/gbnf.cpp`, and `core/sample/gbnf_mask.cpp`.

use std::ffi::CStr;
use std::mem::size_of;
use std::os::raw::c_char;
use std::sync::OnceLock;
use std::time::Instant;

use rad_core::{RAD_E_INVAL, RAD_E_SHAPE, RAD_OK};
use rayon::prelude::*;

pub const TRIE_NONE: u32 = u32::MAX;
const PAR_SORT_THRESHOLD: usize = 65536;
const PAR_DECODE_CHUNK: usize = 16384;

fn gbnf_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4);
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()
    })
    .as_ref()
}

/// A UTF-8 sequence split across token boundaries.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PartialUtf8 {
    /// Accumulated payload bits so far, unshifted.
    pub value: u32,
    /// Continuation bytes still needed; `-1` marks an invalid sequence.
    pub n_remain: i32,
}

#[inline]
fn utf8_step_ok(value: u32, n_remain_after: i32) -> bool {
    if n_remain_after == 2 {
        return (0x10..=0x10F).contains(&value);
    }
    if n_remain_after == 1 {
        return value >= 0x20 && !(0x360..=0x37F).contains(&value);
    }
    true
}

/// Decodes one complete UTF-8 code point from the start of `src`, returning
/// `(code_point, bytes_consumed)`. Used by the GBNF grammar parser.
pub fn decode_utf8_one(src: &[u8]) -> Result<(u32, usize), String> {
    let Some(&first_byte) = src.first() else {
        return Err("unexpected end of input".to_string());
    };
    if first_byte < 0x80 {
        return Ok((first_byte as u32, 1));
    }

    let (mut n_remain, mut value) = if (0xC2..=0xDF).contains(&first_byte) {
        (1i32, (first_byte & 0x1F) as u32)
    } else if (0xE0..=0xEF).contains(&first_byte) {
        (2i32, (first_byte & 0x0F) as u32)
    } else if (0xF0..=0xF4).contains(&first_byte) {
        (3i32, (first_byte & 0x07) as u32)
    } else {
        return Err("invalid UTF-8 lead byte in grammar".to_string());
    };

    let mut pos = 1usize;
    while n_remain > 0 {
        let Some(&next_byte) = src.get(pos) else {
            return Err("invalid UTF-8 continuation byte in grammar".to_string());
        };
        if (next_byte >> 6) != 2 {
            return Err("invalid UTF-8 continuation byte in grammar".to_string());
        }
        value = (value << 6) + (next_byte & 0x3F) as u32;
        pos += 1;
        n_remain -= 1;
        if !utf8_step_ok(value, n_remain) {
            return Err("invalid UTF-8 code point in grammar".to_string());
        }
    }
    Ok((value, pos))
}

/// Decodes `src` up to the first NUL byte (`0x00`), carrying an incomplete
/// UTF-8 sequence in from `partial_start` and out to the return value.
///
/// Writes the decoded code points followed by a terminating `0` into `out`
/// (clearing `out` first). An invalid sequence clears `out` to `[0]` and
/// returns `PartialUtf8 { value: 0, n_remain: -1 }`.
pub fn decode_utf8(src: &[u8], partial_start: PartialUtf8, out: &mut Vec<u32>) -> PartialUtf8 {
    let end = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    let bytes = &src[..end];

    out.clear();
    out.reserve(bytes.len() + 1);

    let mut value = partial_start.value;
    let mut n_remain = partial_start.n_remain;

    if n_remain < 0 {
        out.push(0);
        return PartialUtf8 {
            value: 0,
            n_remain: -1,
        };
    }

    let mut pos = 0usize;
    if n_remain == 0 {
        let mut ascii_end = 0usize;
        while ascii_end < bytes.len() && bytes[ascii_end] < 0x80 {
            out.push(bytes[ascii_end] as u32);
            ascii_end += 1;
        }
        if ascii_end > 0 {
            value = bytes[ascii_end - 1] as u32;
        }
        if ascii_end == bytes.len() {
            out.push(0);
            return PartialUtf8 { value, n_remain: 0 };
        }
        pos = ascii_end;
    } else {
        while pos < bytes.len() && n_remain > 0 {
            let next_byte = bytes[pos];
            if (next_byte >> 6) != 2 {
                out.push(0);
                return PartialUtf8 {
                    value: 0,
                    n_remain: -1,
                };
            }
            value = (value << 6) + (next_byte & 0x3F) as u32;
            pos += 1;
            n_remain -= 1;
            if !utf8_step_ok(value, n_remain) {
                out.push(0);
                return PartialUtf8 {
                    value: 0,
                    n_remain: -1,
                };
            }
        }
        if n_remain == 0 {
            out.push(value);
        }
    }

    while pos < bytes.len() {
        let first_byte = bytes[pos];
        if first_byte < 0x80 {
            n_remain = 0;
            value = first_byte as u32;
        } else if (0xC2..=0xDF).contains(&first_byte) {
            n_remain = 1;
            value = (first_byte & 0x1F) as u32;
        } else if (0xE0..=0xEF).contains(&first_byte) {
            n_remain = 2;
            value = (first_byte & 0x0F) as u32;
        } else if (0xF0..=0xF4).contains(&first_byte) {
            n_remain = 3;
            value = (first_byte & 0x07) as u32;
        } else {
            out.clear();
            out.push(0);
            return PartialUtf8 {
                value: 0,
                n_remain: -1,
            };
        }
        pos += 1;

        while pos < bytes.len() && n_remain > 0 {
            let next_byte = bytes[pos];
            if (next_byte >> 6) != 2 {
                out.clear();
                out.push(0);
                return PartialUtf8 {
                    value: 0,
                    n_remain: -1,
                };
            }
            value = (value << 6) + (next_byte & 0x3F) as u32;
            pos += 1;
            n_remain -= 1;
            if !utf8_step_ok(value, n_remain) {
                out.clear();
                out.push(0);
                return PartialUtf8 {
                    value: 0,
                    n_remain: -1,
                };
            }
        }
        if n_remain == 0 {
            out.push(value);
        }
    }

    out.push(0);
    PartialUtf8 { value, n_remain }
}

/// Convenience wrapper returning `(cps_with_trailing_zero, carried_partial)`.
pub fn decode_utf8_vec(src: &[u8], partial_start: PartialUtf8) -> (Vec<u32>, PartialUtf8) {
    let mut cps = Vec::new();
    let p = decode_utf8(src, partial_start, &mut cps);
    (cps, p)
}

/// Breadth-first trie node matching `rad::gbnf::TrieNode` in `gbnf_mask.cpp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrieNode {
    pub cp: u32,
    pub first: u32,
    pub n_child: u32,
    pub tbeg: u32,
}

/// Entry passed into [`TokenTrie::build`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrieEntry {
    pub off: u32,
    pub tail: PartialUtf8,
    pub id: i32,
}

/// Breadth-first code-point trie over token sequences.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TokenTrie {
    /// Real nodes followed by one sentinel node (`node[i + 1].tbeg` is always valid).
    pub node: Vec<TrieNode>,
    /// Token ids terminating at each node, in node order.
    pub tid: Vec<i32>,
    /// Incomplete UTF-8 state left behind by each terminal.
    pub ttail: Vec<PartialUtf8>,
    /// Inclusive start in `lex` of each node's subtree.
    pub lo: Vec<u32>,
    /// Exclusive end in `lex` of each node's subtree.
    pub hi: Vec<u32>,
    /// Token ids sorted lexicographically by their code-point sequences.
    pub lex: Vec<i32>,
    /// Token id -> index in `lex` when built with `unique_over > 0`.
    pub pos: Vec<u32>,
    pub depth: u32,
}

impl TokenTrie {
    pub fn n_nodes(&self) -> usize {
        self.node.len().saturating_sub(1)
    }

    pub fn bytes(&self) -> usize {
        self.node.len() * size_of::<TrieNode>()
            + self.tid.len() * 4
            + self.ttail.len() * size_of::<PartialUtf8>()
            + (self.lo.len() + self.hi.len() + self.lex.len() + self.pos.len()) * 4
    }

    /// Builds a breadth-first [`TokenTrie`] over 0-terminated sequences in `cps`.
    ///
    /// Sorts `ents` lexicographically using a 3-code-point 21-bit packed key
    /// via `rayon::slice::ParallelSliceMut::par_sort_unstable_by` (Opt 4), with
    /// deterministic tie-breaking on `id`.
    pub fn build(cps: &[u32], ents: &mut [TrieEntry], unique_over: i32) -> Self {
        let n = ents.len();

        #[derive(Clone, Copy)]
        struct Keyed {
            key: u64,
            e: TrieEntry,
        }

        let cmp_keyed = |a: &Keyed, b: &Keyed| {
            a.key.cmp(&b.key).then_with(|| {
                let mut pa = a.e.off as usize;
                let mut pb = b.e.off as usize;
                while cps[pa] != 0 && cps[pa] == cps[pb] {
                    pa += 1;
                    pb += 1;
                }
                cps[pa].cmp(&cps[pb]).then_with(|| a.e.id.cmp(&b.e.id))
            })
        };

        let keyed: Vec<Keyed> = if n >= PAR_SORT_THRESHOLD {
            let build_par = || {
                let mut v: Vec<Keyed> = ents
                    .par_iter()
                    .map(|&e| {
                        let off = e.off as usize;
                        let p0 = cps[off];
                        let p1 = if p0 != 0 { cps[off + 1] } else { 0 };
                        let p2 = if p0 != 0 && p1 != 0 { cps[off + 2] } else { 0 };
                        let key = ((p0 as u64) << 42) | ((p1 as u64) << 21) | (p2 as u64);
                        Keyed { key, e }
                    })
                    .collect();
                v.par_sort_unstable_by(cmp_keyed);
                v
            };
            if let Some(pool) = gbnf_pool() {
                pool.install(build_par)
            } else {
                build_par()
            }
        } else {
            let mut v: Vec<Keyed> = ents
                .iter()
                .map(|&e| {
                    let off = e.off as usize;
                    let p0 = cps[off];
                    let p1 = if p0 != 0 { cps[off + 1] } else { 0 };
                    let p2 = if p0 != 0 && p1 != 0 { cps[off + 2] } else { 0 };
                    let key = ((p0 as u64) << 42) | ((p1 as u64) << 21) | (p2 as u64);
                    Keyed { key, e }
                })
                .collect();
            v.sort_unstable_by(cmp_keyed);
            v
        };

        for (dst, src) in ents.iter_mut().zip(keyed.iter()) {
            *dst = src.e;
        }

        let mut t = TokenTrie {
            lex: ents.iter().map(|e| e.id).collect(),
            tid: Vec::with_capacity(n),
            ttail: Vec::with_capacity(n),
            ..Default::default()
        };

        #[derive(Clone, Copy)]
        struct Range {
            lo: u32,
            hi: u32,
        }

        let n_u32 = n as u32;
        t.node.push(TrieNode::default());
        t.lo.push(0);
        t.hi.push(n_u32);

        let mut cur = vec![Range { lo: 0, hi: n_u32 }];
        let mut nxt = Vec::new();
        let mut level_lo = 0u32;
        let mut d = 0usize;

        while !cur.is_empty() {
            nxt.clear();
            let next_lo = t.node.len() as u32;
            for (ni, &r) in cur.iter().enumerate() {
                let node_idx = (level_lo + ni as u32) as usize;
                t.node[node_idx].tbeg = t.tid.len() as u32;

                let mut i = r.lo;
                while i < r.hi && cps[ents[i as usize].off as usize + d] == 0 {
                    t.tid.push(ents[i as usize].id);
                    t.ttail.push(ents[i as usize].tail);
                    i += 1;
                }

                let base = t.node.len() as u32;
                t.node[node_idx].first = base;
                while i < r.hi {
                    let c = cps[ents[i as usize].off as usize + d];
                    let mut j = i + 1;
                    while j < r.hi && cps[ents[j as usize].off as usize + d] == c {
                        j += 1;
                    }
                    t.node.push(TrieNode {
                        cp: c,
                        first: 0,
                        n_child: 0,
                        tbeg: 0,
                    });
                    t.lo.push(i);
                    t.hi.push(j);
                    nxt.push(Range { lo: i, hi: j });
                    i = j;
                }
                t.node[node_idx].n_child = t.node.len() as u32 - base;
            }
            level_lo = next_lo;
            std::mem::swap(&mut cur, &mut nxt);
            d += 1;
            t.depth = d as u32;
        }

        // Sentinel node so `node[i + 1].tbeg` is always in bounds.
        t.node.push(TrieNode {
            cp: 0,
            first: 0,
            n_child: 0,
            tbeg: t.tid.len() as u32,
        });

        if unique_over > 0 {
            t.pos.resize(unique_over as usize, TRIE_NONE);
            for (i, &id) in t.lex.iter().enumerate() {
                if id >= 0 && (id as usize) < t.pos.len() {
                    t.pos[id as usize] = i as u32;
                }
            }
        }

        t
    }
}

/// Short continuation-only piece for a split UTF-8 character (`k < n_remain`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResumeShort {
    pub bits: u32,
    pub k: i32,
    pub id: i32,
}

/// Pieces resuming a split UTF-8 character with `r` bytes missing (`r = 1, 2, 3`,
/// i.e. `trunc_1`, `trunc_2`, `trunc_3`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResumeTrie {
    pub cps: Vec<u32>,
    pub trie: TokenTrie,
    pub shorts: Vec<ResumeShort>,
}

impl ResumeTrie {
    pub fn bytes(&self) -> usize {
        self.cps.len() * 4 + self.trie.bytes() + self.shorts.len() * size_of::<ResumeShort>()
    }
}

/// Vocabulary abstraction consumed by [`GbnfVocabIndex::build`].
pub trait VocabSource {
    fn n_tokens(&self) -> i32;
    fn token_piece(&self, id: i32) -> &[u8];
    fn is_eog(&self, id: i32) -> bool;
}

/// Simple owned vocabulary for Rust callers and unit tests.
#[derive(Clone, Debug, Default)]
pub struct OwnedVocab {
    pieces: Vec<Vec<u8>>,
    eog: Vec<bool>,
}

impl OwnedVocab {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, piece: impl AsRef<[u8]>, is_eog: bool) -> i32 {
        let id = self.pieces.len() as i32;
        self.pieces.push(piece.as_ref().to_vec());
        self.eog.push(is_eog);
        id
    }
}

impl VocabSource for OwnedVocab {
    fn n_tokens(&self) -> i32 {
        self.pieces.len() as i32
    }

    fn token_piece(&self, id: i32) -> &[u8] {
        self.pieces.get(id as usize).map(Vec::as_slice).unwrap_or(&[])
    }

    fn is_eog(&self, id: i32) -> bool {
        self.eog.get(id as usize).copied().unwrap_or(false)
    }
}

struct BorrowedVocab<'a> {
    pieces: &'a [&'a [u8]],
    eog: &'a [u8],
}

impl<'a> VocabSource for BorrowedVocab<'a> {
    fn n_tokens(&self) -> i32 {
        self.pieces.len() as i32
    }

    fn token_piece(&self, id: i32) -> &[u8] {
        self.pieces.get(id as usize).copied().unwrap_or(&[])
    }

    fn is_eog(&self, id: i32) -> bool {
        self.eog.get(id as usize).copied().unwrap_or(0) != 0
    }
}

/// Precomputed vocabulary index: decoded code points, whole-vocab [`TokenTrie`],
/// blank tokens, EOG tokens, and split-UTF-8 resume tries (`trunc_1/2/3`).
#[derive(Clone, Debug, Default)]
pub struct GbnfVocabIndex {
    pub n_tokens: i32,
    pub eog: Vec<i32>,
    pub cps: Vec<u32>,
    pub off: Vec<u32>,
    pub tail: Vec<PartialUtf8>,
    pub trie: TokenTrie,
    pub blank: Vec<i32>,
    /// Split-UTF-8 resume tries indexed by `(n_remain - 1)` for 1, 2, 3 bytes.
    pub resume: [ResumeTrie; 3],
    pub build_ms: f64,
}

impl GbnfVocabIndex {
    pub fn trunc_1(&self) -> &ResumeTrie {
        &self.resume[0]
    }

    pub fn trunc_2(&self) -> &ResumeTrie {
        &self.resume[1]
    }

    pub fn trunc_3(&self) -> &ResumeTrie {
        &self.resume[2]
    }

    pub fn bytes(&self) -> usize {
        self.cps.len() * 4
            + self.off.len() * 4
            + self.tail.len() * size_of::<PartialUtf8>()
            + (self.eog.len() + self.blank.len()) * 4
            + self.trie.bytes()
            + self.resume.iter().map(ResumeTrie::bytes).sum::<usize>()
    }

    /// Builds the complete vocabulary index in parallel using Rayon (Opt 4).
    ///
    /// Chunked decoding + `par_sort_unstable_by` preserve deterministic
    /// left-to-right token order bit-for-bit relative to sequential builds.
    pub fn build<V: VocabSource + Sync>(vocab: &V) -> Self {
        let t0 = Instant::now();
        let raw_n = vocab.n_tokens();
        let n_tokens = if raw_n > 0 { raw_n } else { 0 };
        let n = n_tokens as usize;

        let mut x = GbnfVocabIndex {
            n_tokens,
            off: vec![TRIE_NONE; n],
            tail: vec![PartialUtf8::default(); n],
            cps: vec![0u32],
            resume: [
                ResumeTrie {
                    cps: vec![0u32],
                    ..Default::default()
                },
                ResumeTrie {
                    cps: vec![0u32],
                    ..Default::default()
                },
                ResumeTrie {
                    cps: vec![0u32],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        struct ChunkOut {
            eog: Vec<i32>,
            cps: Vec<u32>,
            ents: Vec<TrieEntry>,
            rcps: [Vec<u32>; 3],
            rents: [Vec<TrieEntry>; 3],
            shorts: [Vec<ResumeShort>; 3],
        }

        let decode_range = |start: usize, end: usize| -> ChunkOut {
            let mut out = ChunkOut {
                eog: Vec::new(),
                cps: Vec::new(),
                ents: Vec::with_capacity(end - start),
                rcps: [Vec::new(), Vec::new(), Vec::new()],
                rents: [Vec::new(), Vec::new(), Vec::new()],
                shorts: [Vec::new(), Vec::new(), Vec::new()],
            };
            let mut tmp_cps = Vec::new();
            let mut rest_cps = Vec::new();

            for id in start..end {
                let id_i32 = id as i32;
                if vocab.is_eog(id_i32) {
                    out.eog.push(id_i32);
                    continue;
                }
                let piece = vocab.token_piece(id_i32);
                if piece.is_empty() || piece[0] == 0 {
                    continue;
                }

                let tail = decode_utf8(piece, PartialUtf8::default(), &mut tmp_cps);
                let local_off = out.cps.len() as u32;
                out.cps.extend_from_slice(&tmp_cps);
                out.ents.push(TrieEntry {
                    off: local_off,
                    tail,
                    id: id_i32,
                });

                let len = piece.iter().position(|&b| b == 0).unwrap_or(piece.len());
                let mut k = 0usize;
                let mut bits = 0u32;
                while k < len && (piece[k] >> 6) == 2 && k < 3 {
                    bits = (bits << 6) | (piece[k] & 0x3F) as u32;
                    k += 1;
                }
                if k == 0 {
                    continue;
                }
                let more_cont = k < len && (piece[k] >> 6) == 2;
                for r in 1..=3usize {
                    if k == r && !more_cont {
                        let rest_tail =
                            decode_utf8(&piece[r..len], PartialUtf8::default(), &mut rest_cps);
                        if rest_tail.n_remain < 0 {
                            continue;
                        }
                        let roff = out.rcps[r - 1].len() as u32;
                        out.rcps[r - 1].push(bits + 1);
                        out.rcps[r - 1].extend_from_slice(&rest_cps);
                        out.rents[r - 1].push(TrieEntry {
                            off: roff,
                            tail: rest_tail,
                            id: id_i32,
                        });
                    } else if k < r && k == len {
                        out.shorts[r - 1].push(ResumeShort {
                            bits,
                            k: k as i32,
                            id: id_i32,
                        });
                    }
                }
            }
            out
        };

        let chunks: Vec<ChunkOut> = if n >= 65536 {
            let n_chunks = n.div_ceil(PAR_DECODE_CHUNK);
            let run_chunks = || {
                (0..n_chunks)
                    .into_par_iter()
                    .map(|c| {
                        let s = c * PAR_DECODE_CHUNK;
                        let e = (s + PAR_DECODE_CHUNK).min(n);
                        decode_range(s, e)
                    })
                    .collect()
            };
            if let Some(pool) = gbnf_pool() {
                pool.install(run_chunks)
            } else {
                run_chunks()
            }
        } else {
            vec![decode_range(0, n)]
        };

        let total_ents: usize = chunks.iter().map(|c| c.ents.len()).sum();
        let total_cps: usize = chunks.iter().map(|c| c.cps.len()).sum();
        x.cps.reserve(total_cps);

        let mut ents = Vec::with_capacity(total_ents);
        let mut rents = [Vec::new(), Vec::new(), Vec::new()];

        for mut c in chunks {
            x.eog.extend(c.eog);
            let base_off = x.cps.len() as u32;
            x.cps.extend(c.cps);
            for mut e in c.ents {
                e.off += base_off;
                let uid = e.id as usize;
                x.off[uid] = e.off;
                x.tail[uid] = e.tail;
                ents.push(e);
            }

            for r in 0..3 {
                let rbase = x.resume[r].cps.len() as u32;
                x.resume[r].cps.extend(&c.rcps[r]);
                for mut re in std::mem::take(&mut c.rents[r]) {
                    re.off += rbase;
                    rents[r].push(re);
                }
                x.resume[r].shorts.extend(&c.shorts[r]);
            }
        }

        x.trie = TokenTrie::build(&x.cps, &mut ents, x.n_tokens);
        for k in x.trie.node[0].tbeg..x.trie.node[1].tbeg {
            if x.trie.ttail[k as usize].n_remain == 0 {
                x.blank.push(x.trie.tid[k as usize]);
            }
        }

        for r in 0..3 {
            x.resume[r].trie = TokenTrie::build(&x.resume[r].cps, &mut rents[r], x.n_tokens);
        }

        x.build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        x
    }
}

// ============================================================================
// C ABI exports for `GbnfVocabIndex` & `TokenTrie`
// ============================================================================

/// Summary statistics for a built [`GbnfVocabIndex`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RadRustGbnfVocabInfo {
    pub build_ms: f64,
    pub bytes: usize,
    pub n_tokens: i32,
    pub trie_nodes: usize,
    pub trie_depth: u32,
    pub resume_counts: [usize; 3],
}

/// Zero-copy read-only C view over a [`TokenTrie`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadRustTrieView {
    pub node: *const TrieNode,
    pub node_len: usize,
    pub tid: *const i32,
    pub tid_len: usize,
    pub ttail: *const PartialUtf8,
    pub lo: *const u32,
    pub hi: *const u32,
    pub lex: *const i32,
    pub lex_len: usize,
    pub pos: *const u32,
    pub pos_len: usize,
    pub depth: u32,
}

impl RadRustTrieView {
    fn from_trie(t: &TokenTrie) -> Self {
        Self {
            node: t.node.as_ptr(),
            node_len: t.node.len(),
            tid: t.tid.as_ptr(),
            tid_len: t.tid.len(),
            ttail: t.ttail.as_ptr(),
            lo: t.lo.as_ptr(),
            hi: t.hi.as_ptr(),
            lex: t.lex.as_ptr(),
            lex_len: t.lex.len(),
            pos: t.pos.as_ptr(),
            pos_len: t.pos.len(),
            depth: t.depth,
        }
    }
}

/// Zero-copy read-only C view over one [`ResumeTrie`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadRustResumeView {
    pub cps: *const u32,
    pub cps_len: usize,
    pub trie: RadRustTrieView,
    pub shorts: *const ResumeShort,
    pub shorts_len: usize,
}

/// Zero-copy read-only C view over [`GbnfVocabIndex`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RadRustGbnfVocabView {
    pub n_tokens: i32,
    pub eog: *const i32,
    pub eog_len: usize,
    pub cps: *const u32,
    pub cps_len: usize,
    pub off: *const u32,
    pub tail: *const PartialUtf8,
    pub blank: *const i32,
    pub blank_len: usize,
    pub trie: RadRustTrieView,
    pub resume: [RadRustResumeView; 3],
}

/// Allocates an empty [`GbnfVocabIndex`].
#[no_mangle]
pub extern "C" fn rad_rust_gbnf_vocab_new() -> *mut GbnfVocabIndex {
    Box::into_raw(Box::new(GbnfVocabIndex::default()))
}

/// Frees a [`GbnfVocabIndex`] allocated by [`rad_rust_gbnf_vocab_new`].
///
/// # Safety
/// `vx` must be null or a valid pointer returned by [`rad_rust_gbnf_vocab_new`].
#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_vocab_free(vx: *mut GbnfVocabIndex) {
    if !vx.is_null() {
        drop(Box::from_raw(vx));
    }
}

/// Builds a [`GbnfVocabIndex`] from C arrays of token pieces and EOG flags.
///
/// - If `piece_lens` is null, each `pieces[i]` is read as a NUL-terminated C string.
/// - If `is_eog` is null, no tokens are treated as EOG.
///
/// # Safety
/// - `vx` must be a valid mutable pointer to [`GbnfVocabIndex`].
/// - If `n_tokens > 0`, `pieces` must be valid for `n_tokens` pointers, and each
///   `pieces[i]` valid for `piece_lens[i]` bytes (or NUL-terminated if `piece_lens` is null).
pub(crate) unsafe fn build_vocab_index_raw(
    n_tokens: i32,
    pieces: *const *const u8,
    piece_lens: *const usize,
    is_eog: *const u8,
) -> Result<GbnfVocabIndex, i32> {
    if n_tokens < 0 || (n_tokens > 0 && pieces.is_null()) {
        return Err(RAD_E_INVAL);
    }
    let n = n_tokens as usize;
    let mut slices: Vec<&[u8]> = Vec::with_capacity(n);
    for i in 0..n {
        let p = *pieces.add(i);
        if p.is_null() {
            slices.push(&[]);
        } else if piece_lens.is_null() {
            slices.push(CStr::from_ptr(p as *const c_char).to_bytes());
        } else {
            let len = *piece_lens.add(i);
            slices.push(if len == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(p, len)
            });
        }
    }
    let eog_slice: Vec<u8> = if is_eog.is_null() || n == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(is_eog, n).to_vec()
    };

    let vocab = BorrowedVocab {
        pieces: &slices,
        eog: &eog_slice,
    };
    Ok(GbnfVocabIndex::build(&vocab))
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_vocab_build(
    vx: *mut GbnfVocabIndex,
    n_tokens: i32,
    pieces: *const *const u8,
    piece_lens: *const usize,
    is_eog: *const u8,
) -> i32 {
    if vx.is_null() {
        return RAD_E_INVAL;
    }
    match build_vocab_index_raw(n_tokens, pieces, piece_lens, is_eog) {
        Ok(built) => {
            *vx = built;
            RAD_OK
        }
        Err(rc) => rc,
    }
}

/// Populates `out` with build timing and size stats for `vx`.
///
/// # Safety
/// `vx` and `out` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_vocab_info(
    vx: *const GbnfVocabIndex,
    out: *mut RadRustGbnfVocabInfo,
) -> i32 {
    if vx.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    let idx = &*vx;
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

/// Populates `out` with zero-copy slice pointers into `vx`.
///
/// # Safety
/// `vx` and `out` must be valid pointers; pointers inside `out` remain valid
/// only while `vx` is unmodified and alive.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_gbnf_vocab_view(
    vx: *const GbnfVocabIndex,
    out: *mut RadRustGbnfVocabView,
) -> i32 {
    if vx.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    let idx = &*vx;
    let rv = |r: &ResumeTrie| RadRustResumeView {
        cps: r.cps.as_ptr(),
        cps_len: r.cps.len(),
        trie: RadRustTrieView::from_trie(&r.trie),
        shorts: r.shorts.as_ptr(),
        shorts_len: r.shorts.len(),
    };
    *out = RadRustGbnfVocabView {
        n_tokens: idx.n_tokens,
        eog: idx.eog.as_ptr(),
        eog_len: idx.eog.len(),
        cps: idx.cps.as_ptr(),
        cps_len: idx.cps.len(),
        off: idx.off.as_ptr(),
        tail: idx.tail.as_ptr(),
        blank: idx.blank.as_ptr(),
        blank_len: idx.blank.len(),
        trie: RadRustTrieView::from_trie(&idx.trie),
        resume: [rv(&idx.resume[0]), rv(&idx.resume[1]), rv(&idx.resume[2])],
    };
    RAD_OK
}

/// Standalone C ABI helper for [`decode_utf8`].
///
/// Writes decoded code points plus trailing `0` into `out_cps` if capacity
/// suffices, returning `RAD_E_SHAPE` when `out_cap` is too small.
///
/// # Safety
/// - `src` may be null only when `len == 0`.
/// - `out_cps` must be writable for `out_cap` elements.
/// - `out_len` and `out_partial` must be valid writable pointers if non-null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_decode_utf8(
    src: *const u8,
    len: usize,
    partial_start: PartialUtf8,
    out_cps: *mut u32,
    out_cap: usize,
    out_len: *mut usize,
    out_partial: *mut PartialUtf8,
) -> i32 {
    if len > 0 && src.is_null() {
        return RAD_E_INVAL;
    }
    let bytes = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(src, len)
    };
    let (cps, partial) = decode_utf8_vec(bytes, partial_start);
    if !out_len.is_null() {
        *out_len = cps.len();
    }
    if !out_partial.is_null() {
        *out_partial = partial;
    }
    if cps.len() > out_cap || (out_cps.is_null() && !cps.is_empty()) {
        return RAD_E_SHAPE;
    }
    if !cps.is_empty() {
        std::ptr::copy_nonoverlapping(cps.as_ptr(), out_cps, cps.len());
    }
    RAD_OK
}

/// Decodes one UTF-8 code point from NUL-terminated `src`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_decode_utf8_one(
    src: *const c_char,
    out_cp: *mut u32,
    out_used: *mut usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> i32 {
    if src.is_null() {
        return RAD_E_INVAL;
    }
    let bytes = CStr::from_ptr(src).to_bytes();
    match decode_utf8_one(bytes) {
        Ok((cp, used)) => {
            if !out_cp.is_null() {
                *out_cp = cp;
            }
            if !out_used.is_null() {
                *out_used = used;
            }
            RAD_OK
        }
        Err(msg) => {
            if !err_buf.is_null() && err_cap > 0 {
                let b = msg.as_bytes();
                let n = b.len().min(err_cap - 1);
                std::ptr::copy_nonoverlapping(b.as_ptr(), err_buf, n);
                *err_buf.add(n) = 0;
            }
            rad_core::RAD_E_FORMAT
        }
    }
}

/// Allocates a standalone [`TokenTrie`].
#[no_mangle]
pub extern "C" fn rad_rust_trie_new() -> *mut TokenTrie {
    Box::into_raw(Box::new(TokenTrie::default()))
}

/// Frees a [`TokenTrie`] allocated by [`rad_rust_trie_new`].
///
/// # Safety
/// `t` must be null or a valid pointer returned by [`rad_rust_trie_new`].
#[no_mangle]
pub unsafe extern "C" fn rad_rust_trie_free(t: *mut TokenTrie) {
    if !t.is_null() {
        drop(Box::from_raw(t));
    }
}

/// Builds a [`TokenTrie`] in place from `cps[..n_cps]` and `ents[..n_ents]`.
///
/// # Safety
/// - `t` must be a valid mutable pointer.
/// - `cps` must be valid for `n_cps` reads when `n_cps > 0`.
/// - `ents` must be valid for `n_ents` reads/writes when `n_ents > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_trie_build(
    t: *mut TokenTrie,
    cps: *const u32,
    n_cps: usize,
    ents: *mut TrieEntry,
    n_ents: usize,
    unique_over: i32,
) -> i32 {
    if t.is_null() || (n_cps > 0 && cps.is_null()) || (n_ents > 0 && ents.is_null()) {
        return RAD_E_INVAL;
    }
    let cps_slice = if n_cps == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(cps, n_cps)
    };
    let ents_slice = if n_ents == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(ents, n_ents)
    };
    *t = TokenTrie::build(cps_slice, ents_slice, unique_over);
    RAD_OK
}

/// Populates `out` with zero-copy pointers into `t`.
///
/// # Safety
/// `t` and `out` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_trie_view(
    t: *const TokenTrie,
    out: *mut RadRustTrieView,
) -> i32 {
    if t.is_null() || out.is_null() {
        return RAD_E_INVAL;
    }
    *out = RadRustTrieView::from_trie(&*t);
    RAD_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_utf8_split_nul_and_invalid() {
        let mut cps = Vec::new();
        // Split 3-byte kanji "日" (\xe6\x97\xa5) across 3 tokens.
        let p1 = decode_utf8(b"\xe6", PartialUtf8::default(), &mut cps);
        assert_eq!(cps, vec![0]);
        assert_eq!(p1, PartialUtf8 { value: 0x06, n_remain: 2 });

        let p2 = decode_utf8(b"\x97", p1, &mut cps);
        assert_eq!(cps, vec![0]);
        assert_eq!(p2.n_remain, 1);

        let p3 = decode_utf8(b"\xa5!", p2, &mut cps);
        assert_eq!(cps, vec![0x65E5, b'!' as u32, 0]);
        assert_eq!(p3.n_remain, 0);

        // Interior NUL stops decoding cleanly like C-string in gbnf.cpp.
        let p_nul = decode_utf8(b"a\0b", PartialUtf8::default(), &mut cps);
        assert_eq!(cps, vec![b'a' as u32, 0]);
        assert_eq!(p_nul.n_remain, 0);

        // Overlong / surrogate rejection.
        let p_overlong = decode_utf8(b"\xc0\x80", PartialUtf8::default(), &mut cps);
        assert_eq!(cps, vec![0]);
        assert_eq!(p_overlong.n_remain, -1);

        let p_surr = decode_utf8(b"\xed\xa0\x80", PartialUtf8::default(), &mut cps);
        assert_eq!(cps, vec![0]);
        assert_eq!(p_surr.n_remain, -1);
    }

    #[test]
    fn vocab_index_split_utf8_blank_and_eog() {
        let mut v = OwnedVocab::new();
        let id_eog = v.add("<|im_end|>", true);
        let _id_empty = v.add("", false);
        let id_nul_head = v.add(b"\0x", false);
        let id_overlong_head = v.add(b"\xe6\0z", false);
        let id_split_1 = v.add(b"\xa5", false); // 1 continuation byte
        let id_split_2 = v.add(b"\x97\xa5", false); // 2 continuation bytes
        let id_split_2_plus = v.add(b"\x97\xa5ok", false); // 2 continuation bytes + ASCII
        let id_full = v.add("日", false);
        let id_ascii = v.add("hello", false);

        let idx = GbnfVocabIndex::build(&v);
        assert_eq!(idx.eog, vec![id_eog]);
        assert_eq!(idx.off[id_nul_head as usize], TRIE_NONE);
        // "\xe6\0z" decodes to cps = [0] with n_remain = 2, so it is NOT in `blank`.
        assert!(idx.blank.is_empty());
        assert_eq!(idx.off[id_overlong_head as usize] != TRIE_NONE, true);

        // Check trunc_1 / trunc_2 / trunc_3
        assert!(idx.trunc_1().trie.lex.contains(&id_split_1));
        assert!(idx.trunc_2().trie.lex.contains(&id_split_2));
        assert!(idx.trunc_2().trie.lex.contains(&id_split_2_plus));
        assert!(idx.trunc_2().shorts.iter().any(|s| s.id == id_split_1 && s.k == 1));
        assert!(idx.trunc_3().shorts.iter().any(|s| s.id == id_split_1 && s.k == 1));
        assert!(idx.trunc_3().shorts.iter().any(|s| s.id == id_split_2 && s.k == 2));

        assert_ne!(idx.trie.pos[id_full as usize], TRIE_NONE);
        assert_ne!(idx.trie.pos[id_ascii as usize], TRIE_NONE);
    }

    #[test]
    fn parallel_248k_vocab_index_fast_and_deterministic() {
        // Construct a realistic 248,320-token synthetic vocabulary (Qwen3-248K scale).
        const N: usize = 248_320;
        let mut vocab = OwnedVocab::with_capacity(N);
        let frags: [&[u8]; 20] = [
            b"the", b" ", b"\n", b"{", b"}", b"\"", b":", b",", b"true", b"false", b"null", b"0", b"1",
            b"function", b"parameter", b"return", b"value", b"\xc3\xa9", b"\xe6\x97\xa5", b"\xf0\x9f\x9a\x80",
        ];
        for i in 0..N {
            if i == N - 1 {
                vocab.add("<|endoftext|>", true);
            } else if i < 256 {
                vocab.add([i as u8], false);
            } else {
                let a = frags[i % frags.len()];
                let b = frags[(i / 7) % frags.len()];
                let mut s = Vec::with_capacity(a.len() + b.len() + 12);
                s.extend_from_slice(a);
                s.extend_from_slice(b);
                s.extend_from_slice(format!("_{i}").as_bytes());
                vocab.add(s, false);
            }
        }

        let t0 = Instant::now();
        let idx1 = GbnfVocabIndex::build(&vocab);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let idx2 = GbnfVocabIndex::build(&vocab);

        assert_eq!(idx1.n_tokens, N as i32);
        assert_eq!(idx1.trie, idx2.trie);
        assert_eq!(idx1.cps, idx2.cps);
        assert_eq!(idx1.off, idx2.off);
        assert_eq!(idx1.tail, idx2.tail);
        assert_eq!(idx1.eog, idx2.eog);
        assert_eq!(idx1.blank, idx2.blank);
        assert_eq!(idx1.resume[0], idx2.resume[0]);
        assert_eq!(idx1.resume[1], idx2.resume[1]);
        assert_eq!(idx1.resume[2], idx2.resume[2]);
        assert!(
            elapsed_ms < 5000.0,
            "248K vocab index took {elapsed_ms:.1} ms (expected fast parallel build)"
        );
    }

    #[test]
    fn c_abi_vocab_build_and_view() {
        let p0 = b"hello\0";
        let p1 = b"world";
        let p2 = b"<|end|>";
        let ptrs = [p0.as_ptr(), p1.as_ptr(), p2.as_ptr()];
        let lens = [5usize, 5, 7];
        let eog = [0u8, 0u8, 1u8];

        unsafe {
            let vx = rad_rust_gbnf_vocab_new();
            assert!(!vx.is_null());
            assert_eq!(
                rad_rust_gbnf_vocab_build(vx, 3, ptrs.as_ptr(), lens.as_ptr(), eog.as_ptr()),
                RAD_OK
            );

            let mut info = RadRustGbnfVocabInfo::default();
            assert_eq!(rad_rust_gbnf_vocab_info(vx, &mut info), RAD_OK);
            assert_eq!(info.n_tokens, 3);
            assert!(info.trie_nodes > 0);
            assert!(info.bytes > 0);

            let mut view = std::mem::MaybeUninit::<RadRustGbnfVocabView>::uninit();
            assert_eq!(rad_rust_gbnf_vocab_view(vx, view.as_mut_ptr()), RAD_OK);
            let view = view.assume_init();
            assert_eq!(view.eog_len, 1);
            assert_eq!(*view.eog, 2);

            rad_rust_gbnf_vocab_free(vx);
        }
    }
}

impl OwnedVocab {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            pieces: Vec::with_capacity(cap),
            eog: Vec::with_capacity(cap),
        }
    }
}
