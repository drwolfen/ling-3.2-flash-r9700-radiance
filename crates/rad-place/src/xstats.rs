//! `--expert-stats` routing tally, cross-rank merge, JSON formatting, and atomic write
//! (`core/place/xstats.h`, `xstats.cpp`).

use std::collections::HashSet;
use std::ffi::{c_char, c_void, CStr};
use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rad_core::{mono_ns, RAD_E_INVAL, RAD_E_IO, RAD_E_SCRATCH, RAD_OK};

/// Routing step category (`XsKind`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XsKind {
    Prefill = 0,
    Decode = 1,
    Mixed = 2,
    Draft = 3,
}

/// Number of `XsKind` categories.
pub const XS_KINDS: usize = 4;

fn xs_kind_name(kind: usize) -> &'static str {
    match kind {
        0 => "prefill",
        1 => "decode",
        2 => "mixed",
        3 => "draft",
        _ => "?",
    }
}

/// Classifies a trunk pass from its batch sequence counts (`xs_trunk_kind`).
#[inline]
pub fn xs_trunk_kind(n_seq: i64, n_seq_decode: i64) -> XsKind {
    if n_seq_decode <= 0 {
        XsKind::Prefill
    } else if n_seq_decode >= n_seq {
        XsKind::Decode
    } else {
        XsKind::Mixed
    }
}

/// Maps each rank's local expert indices to model-wide expert IDs (`XsMap`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct XsMap {
    pub n_rank: i32,
    pub n_layer: i32,
    pub n_trunk: i32,
    pub n_expert: Vec<i32>,
    pub gid: Vec<Vec<Vec<i32>>>, // [rank][layer][local]
    pub how: Vec<String>,
}

impl XsMap {
    /// A lower rank holds and counts this expert.
    pub const ELSEWHERE: i32 = -1;
    /// No model-wide expert ID: counted as unmapped.
    pub const UNKNOWN: i32 = -2;
}

/// Builds an `XsMap` from per-rank, per-layer container expert IDs (`xs_map_build`).
pub fn xs_map_build(
    ids: &[Vec<Vec<i32>>],
    n_model: &[i32],
    n_trunk: i32,
    out: &mut XsMap,
) -> i32 {
    if ids.is_empty() {
        return RAD_E_INVAL;
    }
    let r_count = ids.len();
    let l_count = ids.iter().map(|r| r.len()).max().unwrap_or(0);
    out.n_rank = r_count as i32;
    out.n_layer = l_count as i32;
    out.n_trunk = n_trunk.clamp(0, l_count as i32);
    out.n_expert = vec![0; l_count];
    out.how = vec!["none".to_string(); l_count];
    out.gid = vec![vec![Vec::new(); l_count]; r_count];
    const MAX_ID: i32 = 1 << 20;

    for l in 0..l_count {
        let mut n = vec![0usize; r_count];
        let mut any = false;
        for r in 0..r_count {
            n[r] = ids[r].get(l).map_or(0, Vec::len);
            if n[r] > 0 {
                any = true;
            }
        }
        if !any {
            continue;
        }
        for r in 0..r_count {
            out.gid[r][l] = vec![XsMap::UNKNOWN; n[r]];
        }

        let mut ok = true;
        let mut mx = -1i32;
        for r in 0..r_count {
            if !ok {
                break;
            }
            let mut seen = HashSet::with_capacity(n[r]);
            for e in 0..n[r] {
                let g = ids[r][l][e];
                if !(0..MAX_ID).contains(&g) || !seen.insert(g) {
                    ok = false;
                    break;
                }
                if g > mx {
                    mx = g;
                }
            }
        }

        if ok {
            let mut owned = vec![0u8; (mx + 1) as usize];
            for r in 0..r_count {
                for e in 0..n[r] {
                    let g = ids[r][l][e];
                    if owned[g as usize] != 0 {
                        out.gid[r][l][e] = XsMap::ELSEWHERE;
                    } else {
                        owned[g as usize] = 1;
                        out.gid[r][l][e] = g;
                    }
                }
            }
            out.n_expert[l] = mx + 1;
            out.how[l] = "container".to_string();
            continue;
        }

        let same = (1..r_count).all(|r| n[r] == n[0]);
        let nm = n_model.get(l).copied().unwrap_or(0) as i64;
        if r_count == 1 || (same && nm > 0 && (n[0] as i64) == nm) {
            for r in 0..r_count {
                for e in 0..n[r] {
                    out.gid[r][l][e] = if r == 0 {
                        e as i32
                    } else {
                        XsMap::ELSEWHERE
                    };
                }
            }
            out.n_expert[l] = n[0] as i32;
            out.how[l] = if r_count == 1 {
                "index".to_string()
            } else {
                "replicated".to_string()
            };
        } else {
            let mut base = 0i64;
            for r in 0..r_count {
                for e in 0..n[r] {
                    out.gid[r][l][e] = (base + e as i64) as i32;
                }
                base += n[r] as i64;
            }
            out.n_expert[l] = base as i32;
            out.how[l] = "rank order".to_string();
        }
    }
    RAD_OK
}

/// Merged cross-rank routing tally rendered to JSON (`XsSnapshot`).
#[derive(Clone, Debug)]
pub struct XsSnapshot {
    pub model: String,
    pub arch: String,
    pub container: String,
    pub tp: i32,
    pub n_layer: i32,
    pub n_trunk: i32,
    pub n_expert: i32,
    pub layer_experts: Vec<i32>,
    pub top_k: Vec<i32>,
    pub how: Vec<String>,
    pub steps: [u64; XS_KINDS],
    pub tokens: [u64; XS_KINDS],
    pub mixed_decode_tokens: u64,
    pub draft_passes: u64,
    pub draft_rows: u64,
    pub histograms: [Vec<u64>; XS_KINDS],
    pub passes: [Vec<u64>; XS_KINDS],
    pub obs_tokens: [Vec<u64>; XS_KINDS],
    pub selections: [Vec<u64>; XS_KINDS],
    pub counts: [Vec<Vec<u64>>; XS_KINDS],
    pub rank_credited: Vec<u64>,
    pub rank_unmapped: Vec<u64>,
    pub rank_unclassified: Vec<u64>,
    pub rank_dropped: Vec<u64>,
    pub uptime_s: f64,
    pub written_unix: i64,
    pub final_: bool,
}

impl Default for XsSnapshot {
    fn default() -> Self {
        Self {
            model: String::new(),
            arch: String::new(),
            container: String::new(),
            tp: 1,
            n_layer: 0,
            n_trunk: 0,
            n_expert: 0,
            layer_experts: Vec::new(),
            top_k: Vec::new(),
            how: Vec::new(),
            steps: [0; XS_KINDS],
            tokens: [0; XS_KINDS],
            mixed_decode_tokens: 0,
            draft_passes: 0,
            draft_rows: 0,
            histograms: std::array::from_fn(|_| Vec::new()),
            passes: std::array::from_fn(|_| Vec::new()),
            obs_tokens: std::array::from_fn(|_| Vec::new()),
            selections: std::array::from_fn(|_| Vec::new()),
            counts: std::array::from_fn(|_| Vec::new()),
            rank_credited: Vec::new(),
            rank_unmapped: Vec::new(),
            rank_unclassified: Vec::new(),
            rank_dropped: Vec::new(),
            uptime_s: 0.0,
            written_unix: 0,
            final_: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Rec {
    step: i32,
    kind: u8,
    trunk: bool,
    n_tok: i64,
    draft_rows: i64,
}

impl Default for Rec {
    fn default() -> Self {
        Self {
            step: -1,
            kind: 0,
            trunk: false,
            n_tok: 0,
            draft_rows: 0,
        }
    }
}

const K_RING: usize = 256;

#[derive(Debug)]
struct XsTallyInner {
    map: XsMap,
    rank: usize,
    ring: Vec<Rec>,
    off: Vec<usize>,
    counts: [Vec<u64>; XS_KINDS],
    hist: [Vec<u64>; XS_KINDS],
    passes: [Vec<u64>; XS_KINDS],
    tok: [Vec<u64>; XS_KINDS],
    sel: [Vec<u64>; XS_KINDS],
    top_k: Vec<i32>,
    steps: [u64; XS_KINDS],
    tokens: [u64; XS_KINDS],
    mixed_decode: u64,
    draft_passes: u64,
    draft_rows: u64,
    credited: u64,
    unmapped: u64,
    unclassified: u64,
    dropped: u64,
}

impl XsTallyInner {
    fn new(map: XsMap, rank: usize) -> Self {
        let l_count = map.n_layer.max(0) as usize;
        let mut off = vec![0usize; l_count + 1];
        for l in 0..l_count {
            off[l + 1] = off[l] + map.n_expert[l].max(0) as usize;
        }
        let plane_len = off[l_count];
        Self {
            map,
            rank,
            ring: vec![Rec::default(); K_RING],
            off,
            counts: std::array::from_fn(|_| vec![0u64; plane_len]),
            hist: std::array::from_fn(|_| vec![0u64; l_count]),
            passes: std::array::from_fn(|_| vec![0u64; l_count]),
            tok: std::array::from_fn(|_| vec![0u64; l_count]),
            sel: std::array::from_fn(|_| vec![0u64; l_count]),
            top_k: vec![0i32; l_count],
            steps: [0; XS_KINDS],
            tokens: [0; XS_KINDS],
            mixed_decode: 0,
            draft_passes: 0,
            draft_rows: 0,
            credited: 0,
            unmapped: 0,
            unclassified: 0,
            dropped: 0,
        }
    }
}

/// Per-rank routing tally (`XsTally`).
#[derive(Debug)]
pub struct XsTally {
    inner: Mutex<XsTallyInner>,
    credited_atomic: AtomicU64,
}

impl XsTally {
    /// Creates and initializes a rank tally bound to `map` for `rank`.
    pub fn new(map: &XsMap, rank: usize) -> Self {
        Self {
            inner: Mutex::new(XsTallyInner::new(map.clone(), rank)),
            credited_atomic: AtomicU64::new(0),
        }
    }

    /// Re-initializes the tally in place.
    pub fn init(&self, map: &XsMap, rank: usize) {
        let mut g = self.inner.lock().unwrap();
        *g = XsTallyInner::new(map.clone(), rank);
        self.credited_atomic.store(0, Ordering::Relaxed);
    }

    /// Records an issued trunk or draft pass before execution.
    pub fn issued(
        &self,
        step: i32,
        draft_pass: i32,
        n_seq: i64,
        n_seq_decode: i64,
        n_tok: i64,
        n_tok_decode: i64,
    ) {
        if step < 0 {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        let slot = (step as usize) % K_RING;
        if inner.ring[slot].step != step {
            inner.ring[slot] = Rec {
                step,
                ..Rec::default()
            };
        }
        if draft_pass == 0 {
            let k = xs_trunk_kind(n_seq, n_seq_decode) as usize;
            inner.ring[slot].kind = k as u8;
            inner.ring[slot].trunk = true;
            inner.ring[slot].n_tok = n_tok;
            inner.steps[k] += 1;
            inner.tokens[k] += n_tok.max(0) as u64;
            if k == XsKind::Mixed as usize {
                inner.mixed_decode += n_tok_decode.max(0) as u64;
            }
        } else {
            inner.ring[slot].draft_rows = n_tok;
            inner.draft_passes += 1;
            inner.draft_rows += n_tok.max(0) as u64;
        }
    }

    /// Credits one landed histogram of `layer` from `step`.
    pub fn credit(&self, layer: i32, step: i32, counts: &[i32], reports: i32, top_k: i64) {
        let mut inner = self.inner.lock().unwrap();
        if layer < 0 || layer >= inner.map.n_layer || step < 0 {
            return;
        }
        let lu = layer as usize;
        let slot = (step as usize) % K_RING;
        let rec = inner.ring[slot];
        let known = rec.step == step;
        let kind: usize;
        let mut toks = 0i64;
        if layer >= inner.map.n_trunk {
            kind = XsKind::Draft as usize;
            if known {
                toks = rec.draft_rows;
            } else {
                inner.unclassified += 1;
            }
        } else if known && rec.trunk {
            kind = rec.kind as usize;
            toks = rec.n_tok;
        } else {
            kind = XsKind::Mixed as usize;
            inner.unclassified += 1;
        }

        let rank = inner.rank;
        let off = inner.off[lu];
        let g_len = inner.map.gid[rank][lu].len();
        let m = counts.len().min(g_len);
        let mut sel = 0u64;
        let mut unmapped_add = 0u64;

        for (e, &c) in counts[..m].iter().enumerate() {
            if c <= 0 {
                continue;
            }
            let gi = inner.map.gid[rank][lu][e];
            if gi >= 0 {
                inner.counts[kind][off + gi as usize] += c as u64;
                sel += c as u64;
            } else if gi == XsMap::UNKNOWN {
                unmapped_add += c as u64;
            }
        }
        for &c in &counts[m..] {
            if c > 0 {
                unmapped_add += c as u64;
            }
        }

        inner.unmapped += unmapped_add;
        inner.hist[kind][lu] += 1;
        inner.passes[kind][lu] += reports.max(1) as u64;
        inner.tok[kind][lu] += toks.max(0) as u64;
        inner.sel[kind][lu] += sel;
        if (top_k as i32) > inner.top_k[lu] {
            inner.top_k[lu] = top_k as i32;
        }
        inner.credited += 1;
        self.credited_atomic.store(inner.credited, Ordering::Relaxed);
    }

    /// Notes cumulative route ring drops for this rank.
    pub fn note_dropped(&self, n: u64) {
        let mut inner = self.inner.lock().unwrap();
        inner.dropped = n;
    }

    /// Merges this rank's tally into `s`.
    pub fn snapshot_into(&self, s: &mut XsSnapshot, token_rank: &[i32], issued: bool) {
        let inner = self.inner.lock().unwrap();
        let l_count = inner.map.n_layer.max(0) as usize;
        let rank = inner.rank;
        for k in 0..XS_KINDS {
            for l in 0..l_count {
                let off = inner.off[l];
                let row = &mut s.counts[k][l];
                let src = &inner.counts[k][off..off + row.len()];
                for (dst, &v) in row.iter_mut().zip(src.iter()) {
                    *dst += v;
                }
                s.selections[k][l] += inner.sel[k][l];
                if l < token_rank.len() && token_rank[l] == rank as i32 {
                    s.histograms[k][l] = inner.hist[k][l];
                    s.passes[k][l] = inner.passes[k][l];
                    s.obs_tokens[k][l] = inner.tok[k][l];
                }
            }
            if issued {
                s.steps[k] = inner.steps[k];
                s.tokens[k] = inner.tokens[k];
            }
        }
        if issued {
            s.mixed_decode_tokens = inner.mixed_decode;
            s.draft_passes = inner.draft_passes;
            s.draft_rows = inner.draft_rows;
        }
        for l in 0..l_count {
            s.top_k[l] = s.top_k[l].max(inner.top_k[l]);
        }
        s.rank_credited[rank] = inner.credited;
        s.rank_unmapped[rank] = inner.unmapped;
        s.rank_unclassified[rank] = inner.unclassified;
        s.rank_dropped[rank] = inner.dropped;
    }

    /// Total histograms credited to this rank so far.
    pub fn credited(&self) -> u64 {
        self.credited_atomic.load(Ordering::Relaxed)
    }
}

fn push_jstr(o: &mut String, s: &str) {
    o.push('"');
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\u{08}' => o.push_str("\\b"),
            '\u{0C}' => o.push_str("\\f"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
}

fn put_u64s(o: &mut String, v: &[u64]) {
    o.push('[');
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "{x}");
    }
    o.push(']');
}

fn put_i32s(o: &mut String, v: &[i32]) {
    o.push('[');
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "{x}");
    }
    o.push(']');
}

fn put_kinds<F>(o: &mut String, mut f: F)
where
    F: FnMut(&mut String, usize),
{
    o.push('{');
    for k in 0..XS_KINDS {
        if k > 0 {
            o.push_str(", ");
        }
        push_jstr(o, xs_kind_name(k));
        o.push_str(": ");
        f(o, k);
    }
    o.push('}');
}

/// Renders an `XsSnapshot` as `radiance-expert-stats/1` JSON (`xs_json`).
pub fn xs_json(s: &XsSnapshot) -> String {
    let cap = 4096
        + (s.n_layer.max(0) as usize) * (s.n_expert.max(1) as usize) * XS_KINDS * 4;
    let mut o = String::with_capacity(cap);
    o.push_str("{\n");
    o.push_str("  \"format\": \"radiance-expert-stats/1\",\n");
    o.push_str("  \"model\": ");
    push_jstr(&mut o, &s.model);
    o.push_str(",\n  \"arch\": ");
    push_jstr(&mut o, &s.arch);
    o.push_str(",\n  \"container\": ");
    push_jstr(&mut o, &s.container);
    let _ = write!(o, ",\n  \"tp\": {}", s.tp);
    let _ = write!(
        o,
        ",\n  \"final\": {}",
        if s.final_ { "true" } else { "false" }
    );
    let _ = write!(o, ",\n  \"written_unix\": {}", s.written_unix);
    let _ = write!(o, ",\n  \"uptime_s\": {:.1}", s.uptime_s);
    let _ = write!(o, ",\n  \"n_layers\": {}", s.n_layer);
    let _ = write!(o, ",\n  \"n_trunk_layers\": {}", s.n_trunk);
    let _ = write!(o, ",\n  \"n_experts\": {}", s.n_expert);
    o.push_str(",\n  \"layer_experts\": ");
    put_i32s(&mut o, &s.layer_experts);
    o.push_str(",\n  \"top_k\": ");
    put_i32s(&mut o, &s.top_k);
    o.push_str(",\n  \"map\": [");
    for (l, h) in s.how.iter().enumerate() {
        if l > 0 {
            o.push(',');
        }
        push_jstr(&mut o, h);
    }
    o.push_str("],\n  \"kinds\": [");
    for k in 0..XS_KINDS {
        if k > 0 {
            o.push(',');
        }
        push_jstr(&mut o, xs_kind_name(k));
    }
    o.push_str("],\n  \"steps\": ");
    put_kinds(&mut o, |x, k| {
        let v = if k == XsKind::Draft as usize {
            s.draft_passes
        } else {
            s.steps[k]
        };
        let _ = write!(x, "{v}");
    });
    o.push_str(",\n  \"tokens\": ");
    put_kinds(&mut o, |x, k| {
        let v = if k == XsKind::Draft as usize {
            s.draft_rows
        } else {
            s.tokens[k]
        };
        let _ = write!(x, "{v}");
    });
    let _ = write!(o, ",\n  \"mixed_decode_tokens\": {}", s.mixed_decode_tokens);

    let per_layer = |o: &mut String, name: &str, v: &[Vec<u64>; XS_KINDS]| {
        let _ = write!(o, ",\n  \"{name}\": ");
        put_kinds(o, |x, k| put_u64s(x, &v[k]));
    };
    per_layer(&mut o, "histograms", &s.histograms);
    per_layer(&mut o, "passes", &s.passes);
    per_layer(&mut o, "observed_tokens", &s.obs_tokens);
    per_layer(&mut o, "selections", &s.selections);

    o.push_str(",\n  \"ranks\": {\"credited\": ");
    put_u64s(&mut o, &s.rank_credited);
    o.push_str(", \"unmapped\": ");
    put_u64s(&mut o, &s.rank_unmapped);
    o.push_str(", \"unclassified\": ");
    put_u64s(&mut o, &s.rank_unclassified);
    o.push_str(", \"dropped\": ");
    put_u64s(&mut o, &s.rank_dropped);
    o.push_str("},\n  \"counts\": {");
    for k in 0..XS_KINDS {
        o.push_str(if k > 0 { ",\n    " } else { "\n    " });
        push_jstr(&mut o, xs_kind_name(k));
        o.push_str(": [");
        for (l, row) in s.counts[k].iter().enumerate() {
            o.push_str(if l > 0 { ",\n      " } else { "\n      " });
            put_u64s(&mut o, row);
        }
        o.push_str("\n    ]");
    }
    o.push_str("\n  }\n}\n");
    o
}

/// Writes `text` to `path` via an exclusive `{path}.tmp.{pid}` file, fsync, and atomic rename.
pub fn xs_write_atomic(path: &str, text: &str) -> i32 {
    if path.is_empty() {
        return RAD_E_INVAL;
    }
    let tmp = format!("{path}.tmp.{}", std::process::id());
    let open_excl = || {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            opts.mode(0o666);
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            opts.custom_flags(0o400000);
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            opts.custom_flags(0o100000);
        }
        opts.open(&tmp)
    };

    let mut file = match open_excl() {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let _ = std::fs::remove_file(&tmp);
            match open_excl() {
                Ok(f) => f,
                Err(_) => return RAD_E_IO,
            }
        }
        Err(_) => return RAD_E_IO,
    };

    let wrote = file.write_all(text.as_bytes()).is_ok()
        && file.flush().is_ok()
        && file.sync_all().is_ok();
    drop(file);
    if !wrote {
        let _ = std::fs::remove_file(&tmp);
        return RAD_E_IO;
    }
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return RAD_E_IO;
    }
    RAD_OK
}

/// Coordinator owning per-rank `XsTally` instances and periodic atomic JSON writes.
pub struct ExpertStats {
    path: String,
    map: XsMap,
    info: XsSnapshot,
    interval_s: f64,
    tallies: Vec<Arc<XsTally>>,
    counts_on: Vec<bool>,
    token_rank: Vec<i32>,
    issued_rank: i32,
    t0_ns: u64,

    writer: Option<JoinHandle<()>>,
    stop_state: Arc<(Mutex<bool>, Condvar)>,
    file_mu: Mutex<()>,
}

impl ExpertStats {
    /// Creates an empty `ExpertStats` instance. Call `init` before use.
    pub fn new() -> Self {
        Self {
            path: String::new(),
            map: XsMap::default(),
            info: XsSnapshot::default(),
            interval_s: 30.0,
            tallies: Vec::new(),
            counts_on: Vec::new(),
            token_rank: Vec::new(),
            issued_rank: -1,
            t0_ns: 0,
            writer: None,
            stop_state: Arc::new((Mutex::new(false), Condvar::new())),
            file_mu: Mutex::new(()),
        }
    }

    /// Initializes the stats coordinator and performs an initial empty write to verify the path.
    pub fn init(
        &mut self,
        path: &str,
        map: XsMap,
        info: XsSnapshot,
        interval_s: f64,
    ) -> i32 {
        if path.is_empty() || map.n_rank <= 0 {
            return RAD_E_INVAL;
        }
        self.stop();
        self.path = path.to_string();
        self.map = map;
        self.info = info;
        self.interval_s = if interval_s > 0.0 { interval_s } else { 30.0 };
        self.t0_ns = mono_ns();

        let r_count = self.map.n_rank as usize;
        let l_count = self.map.n_layer.max(0) as usize;
        self.tallies.clear();
        self.counts_on = vec![false; r_count];
        self.token_rank = vec![-1; l_count];

        for r in 0..r_count {
            self.tallies.push(Arc::new(XsTally::new(&self.map, r)));
            for l in 0..l_count {
                if self.map.gid[r][l].iter().any(|&g| g != XsMap::ELSEWHERE) {
                    self.counts_on[r] = true;
                    if self.token_rank[l] < 0 {
                        self.token_rank[l] = r as i32;
                    }
                }
            }
        }
        self.issued_rank = self
            .counts_on
            .iter()
            .position(|&on| on)
            .map_or(-1, |idx| idx as i32);
        self.write(false)
    }

    /// Returns the tally for `rank`, or `None` if `rank` counts no experts.
    pub fn tally(&self, rank: usize) -> Option<&Arc<XsTally>> {
        if rank < self.tallies.len() && self.counts_on[rank] {
            Some(&self.tallies[rank])
        } else {
            None
        }
    }

    pub fn map(&self) -> &XsMap {
        &self.map
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    /// Merges all active rank tallies into an `XsSnapshot`.
    pub fn snapshot(&self) -> XsSnapshot {
        let mut s = self.info.clone();
        let r_count = self.map.n_rank.max(0) as usize;
        let l_count = self.map.n_layer.max(0) as usize;
        s.tp = self.map.n_rank;
        s.n_layer = self.map.n_layer;
        s.n_trunk = self.map.n_trunk;
        s.n_expert = self.map.n_expert.iter().copied().max().unwrap_or(0);
        s.layer_experts = self.map.n_expert.clone();
        s.how = self.map.how.clone();
        s.top_k = vec![0; l_count];
        for k in 0..XS_KINDS {
            s.histograms[k] = vec![0; l_count];
            s.passes[k] = vec![0; l_count];
            s.obs_tokens[k] = vec![0; l_count];
            s.selections[k] = vec![0; l_count];
            s.counts[k] = (0..l_count)
                .map(|l| vec![0u64; self.map.n_expert[l].max(0) as usize])
                .collect();
        }
        s.rank_credited = vec![0; r_count];
        s.rank_unmapped = vec![0; r_count];
        s.rank_unclassified = vec![0; r_count];
        s.rank_dropped = vec![0; r_count];

        for r in 0..r_count {
            if self.counts_on[r] {
                self.tallies[r].snapshot_into(
                    &mut s,
                    &self.token_rank,
                    r as i32 == self.issued_rank,
                );
            }
        }
        s.uptime_s = (mono_ns().saturating_sub(self.t0_ns) as f64) * 1e-9;
        s.written_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64);
        s
    }

    /// Snapshots and atomically writes the JSON stats file.
    pub fn write(&self, final_: bool) -> i32 {
        let _lk = self.file_mu.lock().unwrap();
        let mut s = self.snapshot();
        s.final_ = final_;
        xs_write_atomic(&self.path, &xs_json(&s))
    }

    /// Starts the background periodic writer thread.
    pub fn start(&mut self) {
        if self.writer.is_some() {
            return;
        }
        {
            let (mu, _) = &*self.stop_state;
            *mu.lock().unwrap() = false;
        }
        let stop_state = Arc::clone(&self.stop_state);
        let interval = Duration::from_secs_f64(self.interval_s);
        let path = self.path.clone();
        let map = self.map.clone();
        let info = self.info.clone();
        let tallies = self.tallies.clone();
        let counts_on = self.counts_on.clone();
        let token_rank = self.token_rank.clone();
        let issued_rank = self.issued_rank;
        let t0_ns = self.t0_ns;

        self.writer = Some(thread::spawn(move || {
            let (mu, cv) = &*stop_state;
            loop {
                let guard = mu.lock().unwrap();
                let (guard, _) = cv
                    .wait_timeout_while(guard, interval, |stopped| !*stopped)
                    .unwrap();
                if *guard {
                    break;
                }
                drop(guard);

                let s = build_snapshot(
                    &map,
                    &info,
                    &tallies,
                    &counts_on,
                    &token_rank,
                    issued_rank,
                    t0_ns,
                    false,
                );
                let _ = xs_write_atomic(&path, &xs_json(&s));
            }
        }));
    }

    /// Stops and joins the background writer thread if running.
    pub fn stop(&mut self) {
        {
            let (mu, cv) = &*self.stop_state;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        if let Some(h) = self.writer.take() {
            let _ = h.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_snapshot(
    map: &XsMap,
    info: &XsSnapshot,
    tallies: &[Arc<XsTally>],
    counts_on: &[bool],
    token_rank: &[i32],
    issued_rank: i32,
    t0_ns: u64,
    final_: bool,
) -> XsSnapshot {
    let mut s = info.clone();
    let r_count = map.n_rank.max(0) as usize;
    let l_count = map.n_layer.max(0) as usize;
    s.tp = map.n_rank;
    s.n_layer = map.n_layer;
    s.n_trunk = map.n_trunk;
    s.n_expert = map.n_expert.iter().copied().max().unwrap_or(0);
    s.layer_experts = map.n_expert.clone();
    s.how = map.how.clone();
    s.top_k = vec![0; l_count];
    for k in 0..XS_KINDS {
        s.histograms[k] = vec![0; l_count];
        s.passes[k] = vec![0; l_count];
        s.obs_tokens[k] = vec![0; l_count];
        s.selections[k] = vec![0; l_count];
        s.counts[k] = (0..l_count)
            .map(|l| vec![0u64; map.n_expert[l].max(0) as usize])
            .collect();
    }
    s.rank_credited = vec![0; r_count];
    s.rank_unmapped = vec![0; r_count];
    s.rank_unclassified = vec![0; r_count];
    s.rank_dropped = vec![0; r_count];

    for r in 0..r_count {
        if counts_on[r] {
            tallies[r].snapshot_into(&mut s, token_rank, r as i32 == issued_rank);
        }
    }
    s.uptime_s = (mono_ns().saturating_sub(t0_ns) as f64) * 1e-9;
    s.written_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    s.final_ = final_;
    s
}

impl Default for ExpertStats {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ExpertStats {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// Opaque-handle C ABI (`rad_rust_xs_*`)
// ---------------------------------------------------------------------------

unsafe fn cstr_to_string(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Classifies a trunk pass kind (`0=prefill, 1=decode, 2=mixed`).
#[no_mangle]
pub extern "C" fn rad_rust_xs_trunk_kind(n_seq: i64, n_seq_decode: i64) -> i32 {
    xs_trunk_kind(n_seq, n_seq_decode) as i32
}

/// Allocates a new opaque `XsMap` handle.
#[no_mangle]
pub extern "C" fn rad_rust_xs_map_new() -> *mut c_void {
    Box::into_raw(Box::new(XsMap::default())).cast::<c_void>()
}

/// Frees an opaque `XsMap` handle.
///
/// # Safety
/// `m` must be null or returned by `rad_rust_xs_map_new` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_map_free(m: *mut c_void) {
    if !m.is_null() {
        drop(unsafe { Box::from_raw(m.cast::<XsMap>()) });
    }
}

/// Builds `XsMap` from flattened row-major `(rank, layer)` slices.
///
/// `rank_layer_lens` holds `n_rank * n_layer` lengths; `ids_flat` is the concatenation of all
/// `(rank, layer)` slices in `(r, l)` order.
///
/// # Safety
/// All non-empty array pointers must remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_map_build(
    out: *mut c_void,
    ids_flat: *const i32,
    rank_layer_lens: *const usize,
    n_rank: usize,
    n_layer: usize,
    n_model: *const i32,
    n_model_len: usize,
    n_trunk: i32,
) -> i32 {
    if out.is_null() || n_rank == 0 || (n_layer > 0 && rank_layer_lens.is_null()) {
        return RAD_E_INVAL;
    }
    let lens = if n_layer == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(rank_layer_lens, n_rank * n_layer) }
    };
    let total_ids: usize = lens.iter().sum();
    if total_ids > 0 && ids_flat.is_null() {
        return RAD_E_INVAL;
    }
    let flat = if total_ids == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ids_flat, total_ids) }
    };
    let mut ids = vec![vec![Vec::new(); n_layer]; n_rank];
    let mut cursor = 0usize;
    for (r, rank_vec) in ids.iter_mut().enumerate() {
        for (l, layer_vec) in rank_vec.iter_mut().enumerate() {
            let len = lens[r * n_layer + l];
            *layer_vec = flat[cursor..cursor + len].to_vec();
            cursor += len;
        }
    }
    let nm = if n_model_len == 0 || n_model.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(n_model, n_model_len) }
    };
    let map = unsafe { &mut *out.cast::<XsMap>() };
    xs_map_build(&ids, nm, n_trunk, map)
}

/// Returns mapped rank count.
///
/// # Safety
/// `m` must be null or a valid `XsMap` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_map_n_rank(m: *const c_void) -> i32 {
    if m.is_null() {
        return 0;
    }
    unsafe { &*m.cast::<XsMap>() }.n_rank
}

/// Returns mapped trunk layer count.
///
/// # Safety
/// `m` must be null or a valid `XsMap` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_map_n_trunk(m: *const c_void) -> i32 {
    if m.is_null() {
        return 0;
    }
    unsafe { &*m.cast::<XsMap>() }.n_trunk
}

/// Returns mapped layer count.
///
/// # Safety
/// `m` must be null or a valid `XsMap` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_map_n_layer(m: *const c_void) -> i32 {
    if m.is_null() {
        return 0;
    }
    unsafe { &*m.cast::<XsMap>() }.n_layer
}

/// Copies the mapping strategy string for `layer` into `out` (NUL-terminated) and returns its
/// full byte length (excluding NUL).
///
/// # Safety
/// `m` must be null or a valid `XsMap` pointer; `out` must be valid for `cap` bytes when `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_map_how(
    m: *const c_void,
    layer: i32,
    out: *mut c_char,
    cap: usize,
) -> usize {
    if m.is_null() || layer < 0 {
        if !out.is_null() && cap > 0 {
            unsafe { *out = 0 };
        }
        return 0;
    }
    let map = unsafe { &*m.cast::<XsMap>() };
    let s = map.how.get(layer as usize).map(String::as_str).unwrap_or("");
    let bytes = s.as_bytes();
    if !out.is_null() && cap > 0 {
        let copy_len = bytes.len().min(cap - 1);
        let dst = unsafe { std::slice::from_raw_parts_mut(out.cast::<u8>(), cap) };
        dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
        dst[copy_len] = 0;
    }
    bytes.len()
}

/// Returns mapped expert count for `layer`.
///
/// # Safety
/// `m` must be null or a valid `XsMap` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_map_n_expert(m: *const c_void, layer: i32) -> i32 {
    if m.is_null() || layer < 0 {
        return 0;
    }
    let map = unsafe { &*m.cast::<XsMap>() };
    map.n_expert.get(layer as usize).copied().unwrap_or(0)
}

/// Returns model-wide expert ID for `(rank, layer, local)`, or `XsMap::UNKNOWN` if out of range.
///
/// # Safety
/// `m` must be null or a valid `XsMap` pointer.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_map_gid(
    m: *const c_void,
    rank: i32,
    layer: i32,
    local: i32,
) -> i32 {
    if m.is_null() || rank < 0 || layer < 0 || local < 0 {
        return XsMap::UNKNOWN;
    }
    let map = unsafe { &*m.cast::<XsMap>() };
    map.gid
        .get(rank as usize)
        .and_then(|r| r.get(layer as usize))
        .and_then(|l| l.get(local as usize))
        .copied()
        .unwrap_or(XsMap::UNKNOWN)
}

/// Allocates a standalone opaque `XsTally` bound to `map` and `rank`.
///
/// # Safety
/// `map` must be a valid `XsMap` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_tally_new(map: *const c_void, rank: i32) -> *mut c_void {
    if map.is_null() || rank < 0 {
        return std::ptr::null_mut();
    }
    let m = unsafe { &*map.cast::<XsMap>() };
    Box::into_raw(Box::new(XsTally::new(m, rank as usize))).cast::<c_void>()
}

/// Frees a standalone `XsTally` created by `rad_rust_xs_tally_new`.
///
/// # Safety
/// `t` must be null or returned by `rad_rust_xs_tally_new` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_tally_free(t: *mut c_void) {
    if !t.is_null() {
        drop(unsafe { Box::from_raw(t.cast::<XsTally>()) });
    }
}

/// Records an issued pass on an `XsTally` handle.
///
/// # Safety
/// `t` must be a valid `XsTally` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_tally_issued(
    t: *mut c_void,
    step: i32,
    draft_pass: i32,
    n_seq: i64,
    n_seq_decode: i64,
    n_tok: i64,
    n_tok_decode: i64,
) {
    if t.is_null() {
        return;
    }
    unsafe { &*t.cast::<XsTally>() }.issued(
        step,
        draft_pass,
        n_seq,
        n_seq_decode,
        n_tok,
        n_tok_decode,
    );
}

/// Credits a landed histogram on an `XsTally` handle.
///
/// # Safety
/// `t` must be valid; `counts` must be valid for `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_tally_credit(
    t: *mut c_void,
    layer: i32,
    step: i32,
    counts: *const i32,
    n: i64,
    reports: i32,
    top_k: i64,
) {
    if t.is_null() || counts.is_null() || n < 0 {
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(counts, n as usize) };
    unsafe { &*t.cast::<XsTally>() }.credit(layer, step, slice, reports, top_k);
}

/// Returns credited histogram count on an `XsTally` handle.
///
/// # Safety
/// `t` must be null or a valid `XsTally` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_tally_credited(t: *const c_void) -> u64 {
    if t.is_null() {
        return 0;
    }
    unsafe { &*t.cast::<XsTally>() }.credited()
}

/// Atomically writes `len` bytes from `text` to NUL-terminated `path`.
///
/// # Safety
/// `path` must be a valid NUL-terminated C string; `text` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_write_atomic(
    path: *const c_char,
    text: *const c_char,
    len: usize,
) -> i32 {
    if path.is_null() || (len > 0 && text.is_null()) {
        return RAD_E_INVAL;
    }
    let path_str = unsafe { CStr::from_ptr(path) }.to_string_lossy();
    let bytes = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(text.cast::<u8>(), len) }
    };
    let text_str = std::str::from_utf8(bytes);
    let Ok(s) = text_str else {
        return RAD_E_INVAL;
    };
    xs_write_atomic(&path_str, s)
}

/// Allocates and initializes an `ExpertStats` coordinator handle.
///
/// # Safety
/// `path` and `map` must be valid; `model`, `arch`, `container`, and `out_err` may be null.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_stats_new(
    path: *const c_char,
    map: *const c_void,
    model: *const c_char,
    arch: *const c_char,
    container: *const c_char,
    interval_s: f64,
    out_err: *mut i32,
) -> *mut c_void {
    if path.is_null() || map.is_null() {
        if !out_err.is_null() {
            unsafe { *out_err = RAD_E_INVAL };
        }
        return std::ptr::null_mut();
    }
    let mut xs = Box::new(ExpertStats::new());
    let path_s = unsafe { cstr_to_string(path) };
    let map_ref = unsafe { &*map.cast::<XsMap>() };
    let info = XsSnapshot {
        model: unsafe { cstr_to_string(model) },
        arch: unsafe { cstr_to_string(arch) },
        container: unsafe { cstr_to_string(container) },
        ..XsSnapshot::default()
    };
    let rc = xs.init(&path_s, map_ref.clone(), info, interval_s);
    if !out_err.is_null() {
        unsafe { *out_err = rc };
    }
    if rc != RAD_OK {
        return std::ptr::null_mut();
    }
    Box::into_raw(xs).cast::<c_void>()
}

/// Frees an `ExpertStats` handle (stopping its writer thread if running).
///
/// # Safety
/// `xs` must be null or returned by `rad_rust_xs_stats_new` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_stats_free(xs: *mut c_void) {
    if !xs.is_null() {
        drop(unsafe { Box::from_raw(xs.cast::<ExpertStats>()) });
    }
}

/// Records an issued pass on `rank` inside `ExpertStats`.
///
/// # Safety
/// `xs` must be a valid `ExpertStats` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_stats_issued(
    xs: *const c_void,
    rank: i32,
    step: i32,
    draft_pass: i32,
    n_seq: i64,
    n_seq_decode: i64,
    n_tok: i64,
    n_tok_decode: i64,
) {
    if xs.is_null() || rank < 0 {
        return;
    }
    if let Some(t) = unsafe { &*xs.cast::<ExpertStats>() }.tally(rank as usize) {
        t.issued(step, draft_pass, n_seq, n_seq_decode, n_tok, n_tok_decode);
    }
}

/// Credits a histogram on `rank` inside `ExpertStats`.
///
/// # Safety
/// `xs` must be valid; `counts` must be valid for `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_stats_credit(
    xs: *const c_void,
    rank: i32,
    layer: i32,
    step: i32,
    counts: *const i32,
    n: i64,
    reports: i32,
    top_k: i64,
) {
    if xs.is_null() || rank < 0 || counts.is_null() || n < 0 {
        return;
    }
    if let Some(t) = unsafe { &*xs.cast::<ExpertStats>() }.tally(rank as usize) {
        let slice = unsafe { std::slice::from_raw_parts(counts, n as usize) };
        t.credit(layer, step, slice, reports, top_k);
    }
}

/// Snapshots `ExpertStats` and writes its JSON file atomically.
///
/// # Safety
/// `xs` must be a valid `ExpertStats` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_stats_write(xs: *const c_void, final_: bool) -> i32 {
    if xs.is_null() {
        return RAD_E_INVAL;
    }
    unsafe { &*xs.cast::<ExpertStats>() }.write(final_)
}

/// Renders an `ExpertStats` snapshot to JSON into `out_buf`, NUL-terminated.
///
/// Writes full byte length (excluding NUL) to `*out_len`. Returns `RAD_E_SCRATCH` if
/// `cap <= json.len()` (still writing truncated NUL-terminated output when `cap > 0`).
///
/// # Safety
/// `xs`, `out_len`, and `out_buf` (when `cap > 0`) must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_stats_json(
    xs: *const c_void,
    final_: bool,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    if xs.is_null() || out_len.is_null() || (cap > 0 && out_buf.is_null()) {
        return RAD_E_INVAL;
    }
    let mut snap = unsafe { &*xs.cast::<ExpertStats>() }.snapshot();
    snap.final_ = final_;
    let json = xs_json(&snap);
    let bytes = json.as_bytes();
    unsafe { *out_len = bytes.len() };
    if cap == 0 {
        return RAD_E_SCRATCH;
    }
    let copy_len = bytes.len().min(cap - 1);
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf.cast::<u8>(), cap) };
    dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
    dst[copy_len] = 0;
    if bytes.len() >= cap {
        RAD_E_SCRATCH
    } else {
        RAD_OK
    }
}

/// Re-initializes an existing `XsTally` handle in place.
///
/// # Safety
/// `t` must be a valid `XsTally` handle and `map` a valid `XsMap` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_tally_init(t: *const c_void, map: *const c_void, rank: i32) {
    if t.is_null() || map.is_null() || rank < 0 {
        return;
    }
    let m = unsafe { &*map.cast::<XsMap>() };
    unsafe { &*t.cast::<XsTally>() }.init(m, rank as usize);
}

/// Records cumulative route ring drops on an `XsTally` handle.
///
/// # Safety
/// `t` must be a valid `XsTally` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_tally_note_dropped(t: *const c_void, n: u64) {
    if t.is_null() {
        return;
    }
    unsafe { &*t.cast::<XsTally>() }.note_dropped(n);
}

/// Returns a borrowed `XsTally` pointer for `rank` from `ExpertStats`, or null if `rank`
/// counts no experts. The pointer remains valid while `xs` is alive and not re-initialized.
///
/// # Safety
/// `xs` must be a valid `ExpertStats` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_stats_tally(xs: *const c_void, rank: i32) -> *const c_void {
    if xs.is_null() || rank < 0 {
        return std::ptr::null();
    }
    unsafe { &*xs.cast::<ExpertStats>() }
        .tally(rank as usize)
        .map_or(std::ptr::null(), |arc| {
            std::sync::Arc::as_ptr(arc).cast::<c_void>()
        })
}

/// C-ABI flat wire view of `XsSnapshot`.
#[repr(C)]
pub struct RadRustXsSnapWire {
    pub model: *const c_char,
    pub arch: *const c_char,
    pub container: *const c_char,
    pub tp: i32,
    pub n_layer: i32,
    pub n_trunk: i32,
    pub n_expert: i32,
    pub layer_experts: *const i32,
    pub top_k: *const i32,
    pub how: *const *const c_char,
    pub steps: [u64; XS_KINDS],
    pub tokens: [u64; XS_KINDS],
    pub mixed_decode_tokens: u64,
    pub draft_passes: u64,
    pub draft_rows: u64,
    pub histograms: *const u64,
    pub passes: *const u64,
    pub obs_tokens: *const u64,
    pub selections: *const u64,
    pub counts_flat: *const u64,
    pub counts_flat_len: usize,
    pub rank_credited: *const u64,
    pub rank_unmapped: *const u64,
    pub rank_unclassified: *const u64,
    pub rank_dropped: *const u64,
    pub uptime_s: f64,
    pub written_unix: i64,
    pub final_: bool,
}

unsafe fn wire_to_snapshot(w: &RadRustXsSnapWire) -> XsSnapshot {
    let mut s = XsSnapshot {
        model: unsafe { cstr_to_string(w.model) },
        arch: unsafe { cstr_to_string(w.arch) },
        container: unsafe { cstr_to_string(w.container) },
        tp: w.tp,
        n_layer: w.n_layer,
        n_trunk: w.n_trunk,
        n_expert: w.n_expert,
        steps: w.steps,
        tokens: w.tokens,
        mixed_decode_tokens: w.mixed_decode_tokens,
        draft_passes: w.draft_passes,
        draft_rows: w.draft_rows,
        uptime_s: w.uptime_s,
        written_unix: w.written_unix,
        final_: w.final_,
        ..XsSnapshot::default()
    };
    let nl = w.n_layer.max(0) as usize;
    let nr = w.tp.max(0) as usize;
    s.layer_experts = if nl > 0 && !w.layer_experts.is_null() {
        unsafe { std::slice::from_raw_parts(w.layer_experts, nl) }.to_vec()
    } else {
        vec![0; nl]
    };
    s.top_k = if nl > 0 && !w.top_k.is_null() {
        unsafe { std::slice::from_raw_parts(w.top_k, nl) }.to_vec()
    } else {
        vec![0; nl]
    };
    s.how = if nl > 0 && !w.how.is_null() {
        let ptrs = unsafe { std::slice::from_raw_parts(w.how, nl) };
        ptrs.iter().map(|&p| unsafe { cstr_to_string(p) }).collect()
    } else {
        vec![String::new(); nl]
    };
    let read_per_layer = |ptr: *const u64| -> [Vec<u64>; XS_KINDS] {
        if nl == 0 || ptr.is_null() {
            return std::array::from_fn(|_| vec![0; nl]);
        }
        let all = unsafe { std::slice::from_raw_parts(ptr, XS_KINDS * nl) };
        std::array::from_fn(|k| all[k * nl..(k + 1) * nl].to_vec())
    };
    s.histograms = read_per_layer(w.histograms);
    s.passes = read_per_layer(w.passes);
    s.obs_tokens = read_per_layer(w.obs_tokens);
    s.selections = read_per_layer(w.selections);

    let flat = if w.counts_flat_len > 0 && !w.counts_flat.is_null() {
        unsafe { std::slice::from_raw_parts(w.counts_flat, w.counts_flat_len) }
    } else {
        &[]
    };
    let mut cur = 0usize;
    for k in 0..XS_KINDS {
        s.counts[k] = Vec::with_capacity(nl);
        for l in 0..nl {
            let len = s.layer_experts[l].max(0) as usize;
            let end = cur.saturating_add(len);
            if end <= flat.len() {
                s.counts[k].push(flat[cur..end].to_vec());
            } else {
                s.counts[k].push(vec![0; len]);
            }
            cur = end;
        }
    }

    let read_rank = |ptr: *const u64| -> Vec<u64> {
        if nr > 0 && !ptr.is_null() {
            unsafe { std::slice::from_raw_parts(ptr, nr) }.to_vec()
        } else {
            vec![0; nr]
        }
    };
    s.rank_credited = read_rank(w.rank_credited);
    s.rank_unmapped = read_rank(w.rank_unmapped);
    s.rank_unclassified = read_rank(w.rank_unclassified);
    s.rank_dropped = read_rank(w.rank_dropped);
    s
}

unsafe fn export_snapshot_wire(
    s: &XsSnapshot,
    cb: extern "C" fn(*mut c_void, *const RadRustXsSnapWire),
    ctx: *mut c_void,
) {
    let nl = s.n_layer.max(0) as usize;
    let nr = s.tp.max(0) as usize;
    let c_model = std::ffi::CString::new(s.model.as_str()).unwrap_or_default();
    let c_arch = std::ffi::CString::new(s.arch.as_str()).unwrap_or_default();
    let c_cont = std::ffi::CString::new(s.container.as_str()).unwrap_or_default();
    let c_how: Vec<std::ffi::CString> = s
        .how
        .iter()
        .map(|h| std::ffi::CString::new(h.as_str()).unwrap_or_default())
        .collect();
    let c_how_ptrs: Vec<*const c_char> = c_how.iter().map(|c| c.as_ptr()).collect();

    let flatten_per_layer = |arr: &[Vec<u64>; XS_KINDS]| -> Vec<u64> {
        let mut out = Vec::with_capacity(XS_KINDS * nl);
        for v in arr {
            for l in 0..nl {
                out.push(v.get(l).copied().unwrap_or(0));
            }
        }
        out
    };
    let hist = flatten_per_layer(&s.histograms);
    let pass = flatten_per_layer(&s.passes);
    let obs = flatten_per_layer(&s.obs_tokens);
    let sel = flatten_per_layer(&s.selections);

    let mut counts_flat = Vec::new();
    for k in 0..XS_KINDS {
        for l in 0..nl {
            let need = s.layer_experts.get(l).copied().unwrap_or(0).max(0) as usize;
            if let Some(row) = s.counts[k].get(l) {
                let copy_n = row.len().min(need);
                counts_flat.extend_from_slice(&row[..copy_n]);
                if copy_n < need {
                    counts_flat.resize(counts_flat.len() + (need - copy_n), 0);
                }
            } else {
                counts_flat.resize(counts_flat.len() + need, 0);
            }
        }
    }

    let mut layer_experts = s.layer_experts.clone();
    layer_experts.resize(nl, 0);
    let mut top_k = s.top_k.clone();
    top_k.resize(nl, 0);
    let mut rank_credited = s.rank_credited.clone();
    rank_credited.resize(nr, 0);
    let mut rank_unmapped = s.rank_unmapped.clone();
    rank_unmapped.resize(nr, 0);
    let mut rank_unclassified = s.rank_unclassified.clone();
    rank_unclassified.resize(nr, 0);
    let mut rank_dropped = s.rank_dropped.clone();
    rank_dropped.resize(nr, 0);

    let wire = RadRustXsSnapWire {
        model: c_model.as_ptr(),
        arch: c_arch.as_ptr(),
        container: c_cont.as_ptr(),
        tp: s.tp,
        n_layer: s.n_layer,
        n_trunk: s.n_trunk,
        n_expert: s.n_expert,
        layer_experts: layer_experts.as_ptr(),
        top_k: top_k.as_ptr(),
        how: c_how_ptrs.as_ptr(),
        steps: s.steps,
        tokens: s.tokens,
        mixed_decode_tokens: s.mixed_decode_tokens,
        draft_passes: s.draft_passes,
        draft_rows: s.draft_rows,
        histograms: hist.as_ptr(),
        passes: pass.as_ptr(),
        obs_tokens: obs.as_ptr(),
        selections: sel.as_ptr(),
        counts_flat: counts_flat.as_ptr(),
        counts_flat_len: counts_flat.len(),
        rank_credited: rank_credited.as_ptr(),
        rank_unmapped: rank_unmapped.as_ptr(),
        rank_unclassified: rank_unclassified.as_ptr(),
        rank_dropped: rank_dropped.as_ptr(),
        uptime_s: s.uptime_s,
        written_unix: s.written_unix,
        final_: s.final_,
    };
    cb(ctx, &wire);
}

/// Renders JSON from a C++ `RadRustXsSnapWire` via `cb(ctx, ptr, len)`.
///
/// # Safety
/// `w` must point to a valid `RadRustXsSnapWire`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_json_from_wire(
    w: *const RadRustXsSnapWire,
    cb: extern "C" fn(*mut c_void, *const u8, usize),
    ctx: *mut c_void,
) {
    if w.is_null() {
        return;
    }
    let snap = unsafe { wire_to_snapshot(&*w) };
    let json = xs_json(&snap);
    cb(ctx, json.as_ptr(), json.len());
}

/// Snapshots an `ExpertStats` handle and exports the result via `cb(ctx, wire)`.
///
/// # Safety
/// `xs` must be a valid `ExpertStats` handle.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_stats_snapshot_wire(
    xs: *const c_void,
    cb: extern "C" fn(*mut c_void, *const RadRustXsSnapWire),
    ctx: *mut c_void,
) {
    if xs.is_null() {
        return;
    }
    let snap = unsafe { &*xs.cast::<ExpertStats>() }.snapshot();
    unsafe { export_snapshot_wire(&snap, cb, ctx) };
}

/// Merges a standalone `XsTally` into a `RadRustXsSnapWire` and returns the updated wire via `cb`.
///
/// # Safety
/// `t` and `w` must be valid; `token_rank` must point to `n_token_rank` elements when non-zero.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_xs_tally_snapshot_into_wire(
    t: *const c_void,
    w: *const RadRustXsSnapWire,
    token_rank: *const i32,
    n_token_rank: usize,
    issued: bool,
    cb: extern "C" fn(*mut c_void, *const RadRustXsSnapWire),
    ctx: *mut c_void,
) {
    if t.is_null() || w.is_null() {
        return;
    }
    let mut snap = unsafe { wire_to_snapshot(&*w) };
    let tr = if n_token_rank > 0 && !token_rank.is_null() {
        unsafe { std::slice::from_raw_parts(token_rank, n_token_rank) }
    } else {
        &[]
    };
    unsafe { &*t.cast::<XsTally>() }.snapshot_into(&mut snap, tr, issued);
    unsafe { export_snapshot_wire(&snap, cb, ctx) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tmp_file(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rad_place_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        dir.join(name)
    }

    #[test]
    fn xs_map_build_handles_container_replicated_rank_order_and_fallback() {
        // Container IDs: replicated across 3 ranks -> rank 0 owns, others ELSEWHERE.
        let ids = vec![vec![vec![0, 1, 2, 3]]; 3];
        let mut m = XsMap::default();
        assert_eq!(xs_map_build(&ids, &[4], 1, &mut m), RAD_OK);
        assert_eq!(m.how[0], "container");
        assert_eq!(m.n_expert[0], 4);
        assert_eq!(m.gid[0][0], vec![0, 1, 2, 3]);
        assert_eq!(m.gid[1][0], vec![XsMap::ELSEWHERE; 4]);
        assert_eq!(m.gid[2][0], vec![XsMap::ELSEWHERE; 4]);

        // Interleaved expert-parallel assignment.
        let odd = vec![vec![vec![1, 3, 5]], vec![vec![0, 2, 4]]];
        assert_eq!(xs_map_build(&odd, &[6], 1, &mut m), RAD_OK);
        assert_eq!(m.how[0], "container");
        assert_eq!(m.n_expert[0], 6);
        assert_eq!(m.gid[0][0], vec![1, 3, 5]);
        assert_eq!(m.gid[1][0], vec![0, 2, 4]);

        // Single rank without IDs -> index.
        assert_eq!(xs_map_build(&[vec![vec![-1; 5]]], &[5], 1, &mut m), RAD_OK);
        assert_eq!(m.how[0], "index");
        assert_eq!(m.gid[0][0], vec![0, 1, 2, 3, 4]);

        // Multi-rank without IDs matching n_model -> replicated.
        assert_eq!(
            xs_map_build(&[vec![vec![-1; 4]], vec![vec![-1; 4]]], &[4], 1, &mut m),
            RAD_OK
        );
        assert_eq!(m.how[0], "replicated");
        assert_eq!(m.gid[1][0], vec![XsMap::ELSEWHERE; 4]);

        // Duplicate ID within a rank -> fallback to rank order.
        assert_eq!(
            xs_map_build(&[vec![vec![0, 1]], vec![vec![2, 2]]], &[4], 1, &mut m),
            RAD_OK
        );
        assert_eq!(m.how[0], "rank order");
        assert_eq!(m.gid[0][0], vec![0, 1]);
        assert_eq!(m.gid[1][0], vec![2, 3]);
    }

    #[test]
    fn tally_merges_ranks_by_kind_and_tracks_unmapped_unclassified() {
        let ids = vec![
            vec![vec![0, 1], vec![0]],
            vec![vec![2, 3], vec![1]],
        ];
        let mut m = XsMap::default();
        assert_eq!(xs_map_build(&ids, &[4, 0], 1, &mut m), RAD_OK);

        let path = tmp_file("merge_stats.json");
        let path_str = path.to_str().unwrap();
        let mut xs = ExpertStats::new();
        let info = XsSnapshot {
            model: "tiny".to_string(),
            ..XsSnapshot::default()
        };
        assert_eq!(xs.init(path_str, m, info, 30.0), RAD_OK);

        // Step 0: prefill 3 tokens, top-2.
        for r in 0..2 {
            xs.tally(r).unwrap().issued(0, 0, 1, 0, 3, 0);
        }
        xs.tally(0).unwrap().credit(0, 0, &[3, 1], 1, 2);
        xs.tally(1).unwrap().credit(0, 0, &[2, 0], 1, 2);

        // Step 1: decode 2 seqs + two draft passes.
        for r in 0..2 {
            let t = xs.tally(r).unwrap();
            t.issued(1, 0, 2, 2, 2, 2);
            t.issued(1, 1, 2, 2, 2, 0);
            t.issued(1, 2, 2, 2, 2, 0);
        }
        xs.tally(0).unwrap().credit(0, 1, &[0, 2], 1, 2);
        xs.tally(1).unwrap().credit(0, 1, &[1, 1], 1, 2);
        xs.tally(0).unwrap().credit(1, 1, &[3], 2, 2);
        xs.tally(1).unwrap().credit(1, 1, &[1], 2, 2);

        // Step 2: mixed (1 decode seq out of 2, 5 tokens).
        for r in 0..2 {
            xs.tally(r).unwrap().issued(2, 0, 2, 1, 5, 1);
        }
        xs.tally(0).unwrap().credit(0, 2, &[4, 2], 1, 2);
        xs.tally(1).unwrap().credit(0, 2, &[3, 1], 1, 2);

        // Unclassified step 7 + stray out-of-range expert count on rank 0.
        xs.tally(0).unwrap().credit(0, 7, &[1, 1, 7], 1, 2);
        xs.tally(1).unwrap().credit(0, 7, &[0, 0], 1, 2);

        let s = xs.snapshot();
        assert_eq!(s.counts[XsKind::Prefill as usize][0], vec![3, 1, 2, 0]);
        assert_eq!(s.counts[XsKind::Decode as usize][0], vec![0, 2, 1, 1]);
        assert_eq!(s.counts[XsKind::Mixed as usize][0], vec![5, 3, 3, 1]);
        assert_eq!(s.counts[XsKind::Draft as usize][1], vec![3, 1]);
        assert_eq!(s.obs_tokens[XsKind::Prefill as usize][0], 3);
        assert_eq!(s.obs_tokens[XsKind::Decode as usize][0], 2);
        assert_eq!(s.obs_tokens[XsKind::Mixed as usize][0], 5);
        assert_eq!(s.selections[XsKind::Mixed as usize][0], 12);
        assert_eq!(s.passes[XsKind::Draft as usize][1], 2);
        assert_eq!(s.draft_passes, 2);
        assert_eq!(s.draft_rows, 4);
        assert_eq!(s.mixed_decode_tokens, 1);
        assert_eq!(s.rank_unclassified, vec![1, 1]);
        assert_eq!(s.rank_unmapped, vec![7, 0]);
        assert_eq!(s.rank_credited, vec![5, 5]);
        assert_eq!(s.top_k[0], 2);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn json_format_and_atomic_write_roundtrip() {
        let ids = vec![vec![vec![0, 1]], vec![vec![2, 3]]];
        let mut m = XsMap::default();
        assert_eq!(xs_map_build(&ids, &[4], 1, &mut m), RAD_OK);

        let path = tmp_file("atomic_stats.json");
        let path_str = path.to_str().unwrap();
        let mut xs = ExpertStats::new();
        let info = XsSnapshot {
            model: "a \"quoted\"\nname\\x".to_string(),
            arch: "deepseek41".to_string(),
            container: "model.rad".to_string(),
            ..XsSnapshot::default()
        };
        assert_eq!(xs.init(path_str, m, info, 0.05), RAD_OK);

        for r in 0..2 {
            xs.tally(r).unwrap().issued(0, 0, 1, 1, 1, 1);
        }
        xs.tally(0).unwrap().credit(0, 0, &[0, 1], 1, 2);
        xs.tally(1).unwrap().credit(0, 0, &[1, 0], 1, 2);

        assert_eq!(xs.write(true), RAD_OK);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"format\": \"radiance-expert-stats/1\""));
        assert!(text.contains("\"model\": \"a \\\"quoted\\\"\\nname\\\\x\""));
        assert!(text.contains("\"final\": true"));
        assert!(text.contains("\"decode\": [\n      [0,1,1,0]\n    ]"));
        assert!(text.contains("\"selections\": {\"prefill\": [0], \"decode\": [2],"));

        // Verify no leftover temp file remains.
        let tmp_name = format!("{path_str}.tmp.{}", std::process::id());
        assert!(!std::path::Path::new(&tmp_name).exists());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn c_abi_xs_map_tally_and_stats_json() {
        let path = tmp_file("c_abi_xs.json");
        let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        let c_model = std::ffi::CString::new("m").unwrap();
        let c_arch = std::ffi::CString::new("qwen").unwrap();
        let c_cont = std::ffi::CString::new("c.rad").unwrap();

        unsafe {
            assert_eq!(rad_rust_xs_trunk_kind(4, 0), XsKind::Prefill as i32);
            assert_eq!(rad_rust_xs_trunk_kind(4, 4), XsKind::Decode as i32);
            assert_eq!(rad_rust_xs_trunk_kind(4, 2), XsKind::Mixed as i32);

            let map = rad_rust_xs_map_new();
            assert!(!map.is_null());
            let ids = [0i32, 1, 2, 3];
            let lens = [2usize, 2];
            let n_model = [4i32];
            assert_eq!(
                rad_rust_xs_map_build(
                    map,
                    ids.as_ptr(),
                    lens.as_ptr(),
                    2,
                    1,
                    n_model.as_ptr(),
                    1,
                    1
                ),
                RAD_OK
            );
            assert_eq!(rad_rust_xs_map_n_layer(map), 1);
            assert_eq!(rad_rust_xs_map_n_expert(map, 0), 4);
            assert_eq!(rad_rust_xs_map_gid(map, 1, 0, 1), 3);

            let mut err = 0;
            let xs = rad_rust_xs_stats_new(
                c_path.as_ptr(),
                map,
                c_model.as_ptr(),
                c_arch.as_ptr(),
                c_cont.as_ptr(),
                30.0,
                &mut err,
            );
            assert!(!xs.is_null());
            assert_eq!(err, RAD_OK);

            rad_rust_xs_stats_issued(xs, 0, 0, 0, 1, 1, 1, 1);
            rad_rust_xs_stats_issued(xs, 1, 0, 0, 1, 1, 1, 1);
            let c0 = [2i32, 0];
            let c1 = [0i32, 3];
            rad_rust_xs_stats_credit(xs, 0, 0, 0, c0.as_ptr(), 2, 1, 2);
            rad_rust_xs_stats_credit(xs, 1, 0, 0, c1.as_ptr(), 2, 1, 2);
            assert_eq!(rad_rust_xs_stats_write(xs, true), RAD_OK);

            let mut buf = vec![0u8; 4096];
            let mut out_len = 0usize;
            assert_eq!(
                rad_rust_xs_stats_json(
                    xs,
                    true,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                    &mut out_len
                ),
                RAD_OK
            );
            let json = std::str::from_utf8(&buf[..out_len]).unwrap();
            assert!(json.contains("[2,0,0,3]"));

            rad_rust_xs_stats_free(xs);
            rad_rust_xs_map_free(map);
        }
        let _ = std::fs::remove_file(&path);
    }
}
