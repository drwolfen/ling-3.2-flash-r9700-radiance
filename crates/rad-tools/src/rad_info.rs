//! `rad-info` container inspection and formatting (`tools/rad_info.cpp`).

use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::io::{self, Write};
use std::path::Path;

use rad_core::humanb;
use rad_format::{
    enc_name, rad_dtype_name, recipe_glob, RadEncoding, RadFileEntry, RadFileHeader, RadFileKV,
    RadFileProfile, RadFileReader, RadVocabStep, RAD_ALIGN_SUB, RAD_ALIGN_UNIT, RAD_KV_F64,
    RAD_P_INT, RAD_P_STR,
};

use crate::abi::{
    cstr_to_str, RAD_DEC_BYTELEVEL, RAD_DEC_BYTE_FALLBACK, RAD_DEC_FUSE, RAD_DEC_METASPACE,
    RAD_DEC_REPLACE, RAD_DEC_STRIP, RAD_NORM_LOWERCASE, RAD_NORM_NFC, RAD_NORM_NFD, RAD_NORM_NFKC,
    RAD_NORM_NFKD, RAD_NORM_PREPEND, RAD_NORM_REPLACE, RAD_NORM_STRIP, RAD_PRE_ADDED_NORMALIZED,
    RAD_PRE_BYTELEVEL, RAD_PRE_BYTE_FALLBACK, RAD_PRE_DIGITS, RAD_PRE_END_OF_WORD,
    RAD_PRE_METASPACE, RAD_PRE_PUNCTUATION, RAD_PRE_SPLIT, RAD_PRE_WHITESPACE, RAD_TOK_BPE,
    RAD_TOK_RWKV, RAD_TOK_UNIGRAM, RAD_TOK_WORDPIECE, RAD_TT_BYTE, RAD_TT_CONTROL, RAD_TT_NORMAL,
    RAD_TT_UNKNOWN, RAD_TT_USER_DEFINED,
};

pub const RAD_INFO_USAGE: &str = "\
rad-info -- print what a .rad container holds

usage: rad-info [options] <model.rad>
       rad-info --plugins [--home DIRS]

  -v, --verbose      list every tensor, not just the per-unit summary
      --meta         print the metadata table and stop
      --vocab        print the vocab summary and its normaliser chain, and stop
      --profile N    print the top N entries of the expert profile (default 20, 0 = all)
      --recipe       print the recipe the container was converted with, and stop
      --unreferenced [N]  print the byte ranges of at least N bytes (default 1048576)
                     that no table and no plane names, one `offset bytes` a line, and
                     stop: what `rad-convert --in-place --replace` left behind. Nothing
                     reads them, so `fallocate --punch-hole` gives their disk back.
      --planes GLOB  print the planes of every weight whose name the glob matches, one
                     `offset bytes name` a line, and stop
      --plugins      print every plugin the $RADIANCE_HOME search path offers, as the
                     engine loads it, and stop
      --home DIRS    the search path for --plugins (default $RADIANCE_HOME)
  -h, --help
";

pub fn shape_str(shape: &[i64], rank: u32) -> String {
    if rank == 0 {
        return "-".to_owned();
    }
    let mut s = String::new();
    for i in 0..(rank as usize).min(shape.len()) {
        if i > 0 {
            s.push('x');
        }
        s.push_str(&shape[i].to_string());
    }
    s
}

pub fn step_name(k: u32) -> &'static str {
    match k {
        RAD_NORM_NFC => "norm.NFC",
        RAD_NORM_NFKC => "norm.NFKC",
        RAD_NORM_NFD => "norm.NFD",
        RAD_NORM_NFKD => "norm.NFKD",
        RAD_NORM_LOWERCASE => "norm.Lowercase",
        RAD_NORM_STRIP => "norm.Strip",
        RAD_NORM_REPLACE => "norm.Replace",
        RAD_NORM_PREPEND => "norm.Prepend",
        RAD_PRE_BYTELEVEL => "pre.ByteLevel",
        RAD_PRE_SPLIT => "pre.Split",
        RAD_PRE_METASPACE => "pre.Metaspace",
        RAD_PRE_WHITESPACE => "pre.Whitespace",
        RAD_PRE_PUNCTUATION => "pre.Punctuation",
        RAD_PRE_DIGITS => "pre.Digits",
        RAD_PRE_BYTE_FALLBACK => "pre.ByteFallback",
        RAD_PRE_END_OF_WORD => "pre.EndOfWordSuffix",
        RAD_PRE_ADDED_NORMALIZED => "pre.AddedNormalized",
        RAD_DEC_BYTELEVEL => "dec.ByteLevel",
        RAD_DEC_METASPACE => "dec.Metaspace",
        RAD_DEC_REPLACE => "dec.Replace",
        RAD_DEC_STRIP => "dec.Strip",
        RAD_DEC_FUSE => "dec.Fuse",
        RAD_DEC_BYTE_FALLBACK => "dec.ByteFallback",
        _ => "?",
    }
}

pub fn tok_kind(k: u32) -> &'static str {
    match k {
        RAD_TOK_BPE => "bpe",
        RAD_TOK_UNIGRAM => "unigram",
        RAD_TOK_WORDPIECE => "wordpiece",
        RAD_TOK_RWKV => "rwkv",
        _ => "?",
    }
}

pub fn vis(s: &str, cap: usize) -> String {
    let mut out = String::new();
    for &c in s.as_bytes() {
        if out.len() >= cap {
            break;
        }
        if c == b'\n' {
            out.push_str("\\n");
        } else if c == b'\t' {
            out.push_str("\\t");
        } else if c < 0x20 {
            out.push_str(&format!("\\x{c:02x}"));
        } else {
            out.push(c as char);
        }
    }
    if out.len() >= cap {
        out.push_str("...");
    }
    out
}

fn unit_name(layer: i32, expert: i32) -> String {
    if layer < 0 {
        "model".to_owned()
    } else if expert < 0 {
        format!("layer {layer}")
    } else {
        format!("layer {layer} expert {expert}")
    }
}

fn fmt_g(v: f64) -> String {
    let mut buf = [0u8; 64];
    // SAFETY: Fixed-size stack buffer; `%g` writes at most ~16 bytes + NUL.
    let n = unsafe {
        libc::snprintf(
            buf.as_mut_ptr() as *mut c_char,
            buf.len(),
            b"%g\0".as_ptr() as *const c_char,
            v,
        )
    };
    if n <= 0 {
        return format!("{v}");
    }
    let len = (n as usize).min(buf.len() - 1);
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

fn provenance(f: &RadFileReader, e: &RadFileEntry) -> String {
    let q = f.str_at(e.quantizer);
    if q.is_empty() {
        return "checkpoint".to_owned();
    }
    let o = f.str_at(e.options);
    if o.is_empty() {
        q.to_owned()
    } else {
        format!("{q} {o}")
    }
}

pub fn format_header(f: &RadFileReader) -> String {
    let h = f.header();
    let mut out = String::new();
    out.push_str(&format!("{}\n", f.path()));
    out.push_str(&format!(
        "  format        RAD{}, {}, little-endian\n",
        h.version,
        humanb(h.file_bytes as i64)
    ));
    out.push_str(&format!("  architecture  {}\n", f.str_at(h.arch_id)));
    out.push_str(&format!("  model         {}\n", f.str_at(h.model_name)));
    let quant = f.str_at(h.quant);
    out.push_str(&format!(
        "  source quant  {}\n",
        if quant.is_empty() { "(none)" } else { quant }
    ));
    let r = f.str_at(h.recipe);
    let mut lines = r.bytes().filter(|&b| b == b'\n').count();
    if !r.is_empty() && !r.ends_with('\n') {
        lines += 1;
    }
    let recipe_str = if r.is_empty() {
        "(none: every weight is the checkpoint's own)".to_owned()
    } else {
        format!("{lines} line(s) -- --recipe prints it")
    };
    out.push_str(&format!("  recipe        {recipe_str}\n"));
    out.push_str(&format!("  created by    {}\n", f.str_at(h.created_by)));

    out.push_str("\n  section          offset        bytes    count\n");
    let mut row = |n: &str, off: u64, bytes: u64, count: &str| {
        out.push_str(&format!(
            "  {n:<12} {off:>9} {:>12} {count:>8}\n",
            humanb(bytes as i64)
        ));
    };
    row("strings", h.str_off, h.str_bytes, "-");
    row(
        "metadata",
        h.meta_off,
        h.meta_count * (RadFileKV::SIZE as u64),
        &h.meta_count.to_string(),
    );
    row(
        "directory",
        h.dir_off,
        h.dir_count * (RadFileEntry::SIZE as u64),
        &h.dir_count.to_string(),
    );
    row(
        "planes",
        h.plane_off,
        h.plane_count * (rad_format::RadFilePlane::SIZE as u64),
        &h.plane_count.to_string(),
    );
    row(
        "encodings",
        h.enc_off,
        h.enc_count * (std::mem::size_of::<RadEncoding>() as u64),
        &h.enc_count.to_string(),
    );
    row("vocab", h.vocab_off, h.vocab_bytes, "-");
    row(
        "profile",
        h.prof_off,
        h.prof_count * (RadFileProfile::SIZE as u64),
        &h.prof_count.to_string(),
    );
    row("data", h.data_off, h.data_bytes, &h.dir_count.to_string());
    out
}

pub fn format_meta(f: &RadFileReader) -> String {
    let meta = f.meta();
    if meta.is_empty() {
        return "\nmetadata: none\n".to_owned();
    }
    let mut out = format!("\nmetadata ({})\n", meta.len());
    let mut w = 4usize;
    for kv in meta {
        w = w.max(f.str_at(kv.key).len());
    }
    w = w.min(44);
    for kv in meta {
        out.push_str(&format!("  {:<w$}  ", f.str_at(kv.key)));
        match kv.kv_type {
            RAD_P_INT => out.push_str(&format!("{}\n", kv.as_i64())),
            RAD_KV_F64 => out.push_str(&format!("{}\n", fmt_g(kv.as_f64()))),
            RAD_P_STR => out.push_str(&format!("{}\n", vis(f.str_at(kv.as_stroff()), 120))),
            other => out.push_str(&format!("(type {other})\n")),
        }
    }
    out
}

fn push_tensor_row(f: &RadFileReader, e: &RadFileEntry, indent: &str, out: &mut String) {
    let enc = f.encoding(e);
    out.push_str(&format!(
        "{indent}{:<44} {:<30} {:<16} {:>12}  @{:<12} {}\n",
        f.str_at(e.name),
        enc_name(enc),
        shape_str(&e.shape, e.rank),
        humanb(e.bytes as i64),
        e.offset,
        provenance(f, e)
    ));
    if e.n_planes > 1 {
        for k in 0..e.n_planes as usize {
            let p = f.plane(e, k);
            out.push_str(&format!(
                "{indent}    plane {:<12} {:<9} {:>12}  @{}\n",
                enc.plane[k].role_str(),
                rad_dtype_name(enc.plane[k].dtype),
                humanb(p.bytes as i64),
                p.offset
            ));
        }
    }
}

pub fn format_directory(f: &RadFileReader, verbose: bool) -> String {
    let entries = f.entries();
    let mut out = format!(
        "\nweight directory ({} entries, grouped by layer and movement unit)\n",
        entries.len()
    );
    if entries.is_empty() {
        return out;
    }
    let mut total_payload = 0i64;
    let mut by_enc: BTreeMap<String, (i64, i64)> = BTreeMap::new();
    let mut by_prov: BTreeMap<String, (i64, i64)> = BTreeMap::new();
    for e in entries {
        for p in 0..e.n_planes as usize {
            total_payload += f.plane(e, p).bytes as i64;
        }
        let enc_entry = by_enc.entry(enc_name(f.encoding(e))).or_insert((0, 0));
        enc_entry.0 += 1;
        enc_entry.1 += e.bytes as i64;
        let prov_entry = by_prov.entry(provenance(f, e)).or_insert((0, 0));
        prov_entry.0 += 1;
        prov_entry.1 += e.bytes as i64;
    }

    let mut i = 0usize;
    while i < entries.len() {
        let layer = entries[i].layer;
        let mut j = i;
        let mut unit_bytes = 0i64;
        let mut n = 0i64;
        while j < entries.len() && entries[j].layer == layer && entries[j].expert < 0 {
            unit_bytes += entries[j].bytes as i64;
            j += 1;
            n += 1;
        }
        if n != 0 {
            out.push_str(&format!(
                "\n  {:<20} {n:>3} tensor(s) {:>14}   unit: one tensor\n",
                unit_name(layer, -1),
                humanb(unit_bytes)
            ));
            if verbose {
                for e in &entries[i..j] {
                    push_tensor_row(f, e, "      ", &mut out);
                }
            }
        }
        i = j;
        if i >= entries.len() || entries[i].layer != layer || entries[i].expert < 0 {
            continue;
        }
        let Some(g) = f.group_for_layer(layer) else {
            i += 1;
            continue;
        };
        out.push_str(&format!(
            "\n  layer {:<14} {:>3} expert(s) x {} slot(s) {:>11}   unit: one expert\n",
            layer,
            g.n_expert,
            g.n_slot,
            humanb((g.stride as i64) * (g.n_expert as i64))
        ));
        out.push_str(&format!(
            "      addressing  base {} + id * {}  (payload {}, {} of it padding)\n",
            g.base,
            g.stride,
            humanb(g.unit_bytes as i64),
            humanb((g.stride - g.unit_bytes) as i64)
        ));
        for s in 0..g.n_slot {
            let idx = g.first_index + (s as usize);
            let e = &entries[idx];
            out.push_str(&format!(
                "      slot {s}  +{:<10} {:<40} {:<30} {:<16} {:>10}\n",
                g.slot_off[s as usize],
                f.str_at(e.name),
                enc_name(f.encoding(e)),
                shape_str(&e.shape, e.rank),
                humanb(e.bytes as i64)
            ));
        }
        if verbose {
            for e_id in 0..g.n_expert {
                for s in 0..g.n_slot {
                    let idx = g.first_index + ((e_id * g.n_slot + s) as usize);
                    push_tensor_row(f, &entries[idx], "      ", &mut out);
                }
            }
        }
        i = g.first_index + ((g.n_expert * g.n_slot) as usize);
    }

    let blob = f.header().data_bytes as i64;
    out.push_str("\n  pool totals\n");
    out.push_str(&format!(
        "      planes         {:>14}\n",
        humanb(total_payload)
    ));
    out.push_str(&format!(
        "      alignment pad  {:>14}   ({RAD_ALIGN_UNIT} B per entry, {RAD_ALIGN_SUB} B per plane; the movement unit\n                                      never straddles a page needlessly)\n",
        humanb(blob - total_payload)
    ));
    out.push_str(&format!("      data blob      {:>14}\n", humanb(blob)));

    let mut push_table = |title: &str, m: BTreeMap<String, (i64, i64)>| {
        out.push_str(&format!("\n  {title}\n"));
        let mut v: Vec<(String, (i64, i64))> = m.into_iter().collect();
        v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
        for (k, c) in v {
            let pct = if blob != 0 {
                100.0 * (c.1 as f64) / (blob as f64)
            } else {
                0.0
            };
            out.push_str(&format!(
                "      {k:<40} {:>7} {:>14}   {pct:>5.1}%\n",
                c.0,
                humanb(c.1)
            ));
        }
    };
    push_table("by encoding", by_enc);
    push_table("by what made it", by_prov);
    out
}

fn rd_u64_le(raw: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(raw[off..off + 8].try_into().unwrap())
}

fn rd_u32_le(raw: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(raw[off..off + 4].try_into().unwrap())
}

fn rd_i64_le(raw: &[u8], off: usize) -> i64 {
    i64::from_le_bytes(raw[off..off + 8].try_into().unwrap())
}

pub fn format_vocab(f: &RadFileReader) -> String {
    let Some(v) = f.vocab() else {
        return "\nvocab: none baked into this container\n".to_owned();
    };
    let raw = f.bytes();
    let mut out = String::from("\nvocab\n");
    out.push_str(&format!("  kind          {}\n", tok_kind(v.kind)));
    out.push_str(&format!("  tokens        {}\n", v.n_tokens));
    out.push_str(&format!("  merges        {}\n", v.n_merges));
    out.push_str(&format!(
        "  specials      bos={} eos={} eot={} pad={} unk={} sep={}  add_bos={} add_eos={}\n",
        v.bos, v.eos, v.eot, v.pad_id, v.unk, v.sep, v.add_bos, v.add_eos
    ));
    let ct = f.str_at(v.chat_template);
    let ct_desc = if ct.is_empty() {
        "none".to_owned()
    } else {
        format!("{} bytes", ct.len())
    };
    out.push_str(&format!("  chat template {ct_desc}\n"));

    if v.n_steps != 0 {
        out.push_str(&format!("  chain ({} steps, in order)\n", v.n_steps));
        for i in 0..v.n_steps as usize {
            let base = v.step_off as usize + i * RadVocabStep::SIZE;
            let kind = rd_u32_le(raw, base);
            let flags = rd_u32_le(raw, base + 4);
            let arg0 = rd_u64_le(raw, base + 8);
            let arg1 = rd_u64_le(raw, base + 16);
            let iarg = rd_i64_le(raw, base + 24);
            out.push_str(&format!(
                "      {i:>2}  {:<20} flags=0x{flags:x}",
                step_name(kind)
            ));
            let s0 = f.str_at(arg0);
            if !s0.is_empty() {
                out.push_str(&format!("  arg0=\"{}\"", vis(s0, 60)));
            }
            let s1 = f.str_at(arg1);
            if !s1.is_empty() {
                out.push_str(&format!("  arg1=\"{}\"", vis(s1, 60)));
            }
            if iarg != 0 {
                out.push_str(&format!("  i={iarg}"));
            }
            out.push('\n');
        }
    } else {
        out.push_str(
            "  chain         EMPTY -- nothing will split the input. If this came from a\n\
             \x20               tokenizer.json the converter did not interpret it.\n",
        );
    }

    if v.tok_type_off != 0 {
        let mut n = [0i64; 8];
        let base = v.tok_type_off as usize;
        for i in 0..v.n_tokens as usize {
            let tt = raw[base + i];
            n[if tt < 8 { tt as usize } else { 0 }] += 1;
        }
        out.push_str(&format!(
            "  token types   normal={} unknown={} control={} user={} byte={}\n",
            n[RAD_TT_NORMAL as usize],
            n[RAD_TT_UNKNOWN as usize],
            n[RAD_TT_CONTROL as usize],
            n[RAD_TT_USER_DEFINED as usize],
            n[RAD_TT_BYTE as usize]
        ));
    }

    if v.tok_type_off != 0 && v.tok_text_off != 0 {
        out.push_str("  control/user  (the tokens a turn can end on; eos/eot marked)\n");
        let type_base = v.tok_type_off as usize;
        let text_base = v.tok_text_off as usize;
        for i in 0..v.n_tokens as usize {
            let tt = raw[type_base + i];
            if tt != RAD_TT_CONTROL && tt != RAD_TT_USER_DEFINED {
                continue;
            }
            let mark = if (i as i32) == v.eos {
                " <- eos"
            } else if (i as i32) == v.eot {
                " <- eot"
            } else {
                ""
            };
            let t_off = rd_u64_le(raw, text_base + i * 8);
            let label = if tt == RAD_TT_CONTROL {
                "control"
            } else {
                "user"
            };
            out.push_str(&format!(
                "      {i:<8} {label:<8} \"{}\"{mark}\n",
                vis(f.str_at(t_off), 40)
            ));
        }
    }

    let show = (v.n_tokens as usize).min(8);
    if show != 0 && v.tok_text_off != 0 {
        out.push_str(&format!("  first {show}       "));
        let text_base = v.tok_text_off as usize;
        for i in 0..show {
            let t_off = rd_u64_le(raw, text_base + i * 8);
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&format!("\"{}\"", vis(f.str_at(t_off), 16)));
        }
        out.push('\n');
    }
    out
}

pub fn format_profile(f: &RadFileReader, top: i32) -> String {
    let prof = f.profile();
    if prof.is_empty() {
        return "\nexpert profile: none. The placement planner will start cold and the heat\n\
                engine will rank from real routing within a few dispatches (spec §5.3).\n"
            .to_owned();
    }
    let mut out = format!(
        "\nexpert profile ({} entries, from the imatrix's activation counts)\n",
        prof.len()
    );
    out.push_str(
        "  This is a WARM START, not a policy: imatrix popularity is calibration-set\n\
         \x20 popularity, not decode popularity, and the heat engine replaces it within a\n\
         \x20 few hundred steps. What it buys is the first few hundred.\n",
    );
    let mut v: Vec<&RadFileProfile> = prof.iter().collect();
    v.sort_by(|a, b| b.share.total_cmp(&a.share));
    let n = if top <= 0 {
        v.len()
    } else {
        (top as usize).min(v.len())
    };
    out.push_str("\n  rank  layer  expert     share\n");
    for (i, p) in v.iter().take(n).enumerate() {
        out.push_str(&format!(
            "  {:>4}  {:>5}  {:>6}  {:>7.4}%\n",
            i + 1,
            p.layer,
            p.expert,
            100.0 * (p.share as f64)
        ));
    }
    if n < v.len() {
        out.push_str(&format!(
            "  ... {} more (--profile 0 for all)\n",
            v.len() - n
        ));
    }
    out
}

pub fn format_unreferenced(f: &RadFileReader, min_bytes: i64) -> (String, String) {
    let h = f.header();
    let mut live: Vec<(u64, u64)> = Vec::new();
    let mut add = |off: u64, bytes: u64| {
        if bytes != 0 {
            live.push((off, off + bytes));
        }
    };
    add(0, RadFileHeader::SIZE as u64);
    add(h.str_off, h.str_bytes);
    add(h.meta_off, h.meta_count * (RadFileKV::SIZE as u64));
    add(h.dir_off, h.dir_count * (RadFileEntry::SIZE as u64));
    add(
        h.plane_off,
        h.plane_count * (rad_format::RadFilePlane::SIZE as u64),
    );
    add(
        h.enc_off,
        h.enc_count * (std::mem::size_of::<RadEncoding>() as u64),
    );
    add(h.vocab_off, h.vocab_bytes);
    add(h.prof_off, h.prof_count * (RadFileProfile::SIZE as u64));
    add(h.aux_vocab_off, h.aux_vocab_bytes);
    for e in f.entries() {
        for k in 0..e.n_planes as usize {
            let p = f.plane(e, k);
            add(p.offset, p.bytes);
        }
    }
    live.sort();
    let end = f.size() as u64;
    let mut at = 0u64;
    let mut total = 0u64;
    let mut listed = 0u64;
    let mut n = 0i64;
    let mut out = String::new();
    let mut gap = |a: u64, b: u64| {
        if b <= a {
            return;
        }
        total += b - a;
        if ((b - a) as i64) < min_bytes {
            return;
        }
        out.push_str(&format!("{a} {}\n", b - a));
        listed += b - a;
        n += 1;
    };
    for (r0, r1) in live {
        gap(at, r0.min(end));
        if r1 > at {
            at = r1;
        }
    }
    gap(at, end);
    let err = format!(
        "rad-info: {} of {} is in no table and no plane; {n} range(s) of at least {} hold {}\n",
        humanb(total as i64),
        humanb(end as i64),
        humanb(min_bytes),
        humanb(listed as i64)
    );
    (out, err)
}

pub fn format_planes(f: &RadFileReader, glob: &str) -> String {
    let mut out = String::new();
    for e in f.entries() {
        let name = f.str_at(e.name);
        if !recipe_glob(glob, name) {
            continue;
        }
        for k in 0..e.n_planes as usize {
            let p = f.plane(e, k);
            out.push_str(&format!("{} {} {name}\n", p.offset, p.bytes));
        }
    }
    out
}

fn parse_flag_int(tool: &str, flag: &str, text: &str, lo: i64, hi: i64) -> Result<i64, i32> {
    match text.parse::<i64>() {
        Ok(v) if v >= lo && v <= hi => Ok(v),
        Ok(v) => {
            if hi == i64::MAX {
                eprintln!("{tool}: {flag} must be >= {lo}, not {v}");
            } else {
                eprintln!("{tool}: {flag} must be in [{lo}, {hi}], not {v}");
            }
            Err(2)
        }
        Err(_) => {
            eprintln!("{tool}: {flag} takes a whole number, not '{text}'");
            Err(2)
        }
    }
}

pub type PluginsCb = Option<extern "C" fn(*const c_char, *mut c_void) -> c_int>;
pub type ErrLogCb = Option<extern "C" fn(*const c_char, *mut c_void)>;

#[no_mangle]
pub extern "C" fn rad_rust_info_main(
    argc: c_int,
    argv: *const *const c_char,
    default_home: *const c_char,
    plugins_cb: PluginsCb,
    err_cb: ErrLogCb,
    ctx: *mut c_void,
) -> c_int {
    let mut args = Vec::with_capacity(argc.max(0) as usize);
    if !argv.is_null() && argc > 0 {
        // SAFETY: `argv` has `argc` C string pointers.
        let raw = unsafe { std::slice::from_raw_parts(argv, argc as usize) };
        for &p in raw {
            args.push(cstr_to_str(p).to_owned());
        }
    }
    let mut path = String::new();
    let mut verbose = false;
    let mut only_meta = false;
    let mut only_vocab = false;
    let mut only_recipe = false;
    let mut plugins = false;
    let mut home = cstr_to_str(default_home).to_owned();
    let mut top = 20i32;
    let mut unref_min = -1i64;
    let mut planes_glob = String::new();

    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        let next = |i: &mut usize, what: &str| -> Result<String, i32> {
            if *i + 1 >= args.len() {
                eprintln!("rad-info: {what} needs a value");
                return Err(2);
            }
            *i += 1;
            Ok(args[*i].clone())
        };
        if a == "-h" || a == "--help" {
            print!("{RAD_INFO_USAGE}");
            return 0;
        } else if a == "-v" || a == "--verbose" {
            verbose = true;
        } else if a == "--meta" {
            only_meta = true;
        } else if a == "--vocab" {
            only_vocab = true;
        } else if a == "--profile" {
            let val = match next(&mut i, "--profile") {
                Ok(v) => v,
                Err(rc) => return rc,
            };
            top = match parse_flag_int("rad-info", "--profile", &val, 0, i32::MAX as i64) {
                Ok(v) => v as i32,
                Err(rc) => return rc,
            };
        } else if a == "--recipe" {
            only_recipe = true;
        } else if a == "--unreferenced" {
            unref_min = 1 << 20;
            if i + 1 < args.len() {
                let nxt = args[i + 1].as_bytes();
                if !nxt.is_empty() && nxt[0].is_ascii_digit() {
                    i += 1;
                    unref_min = match parse_flag_int(
                        "rad-info",
                        "--unreferenced",
                        &args[i],
                        1,
                        i64::MAX,
                    ) {
                        Ok(v) => v,
                        Err(rc) => return rc,
                    };
                }
            }
        } else if a == "--planes" {
            planes_glob = match next(&mut i, "--planes") {
                Ok(v) => v,
                Err(rc) => return rc,
            };
        } else if a == "--plugins" {
            plugins = true;
        } else if a == "--home" {
            home = match next(&mut i, "--home") {
                Ok(v) => v,
                Err(rc) => return rc,
            };
        } else if a.starts_with('-') {
            eprintln!("rad-info: unrecognised argument '{a}'. Try --help.");
            return 2;
        } else if path.is_empty() {
            path = a.clone();
        } else {
            eprintln!("rad-info: more than one model given");
            return 2;
        }
        i += 1;
    }

    if plugins {
        if let Some(cb) = plugins_cb {
            let c_home = CString::new(home).unwrap_or_default();
            return cb(c_home.as_ptr(), ctx);
        }
        return 1;
    }
    if path.is_empty() {
        print!("{RAD_INFO_USAGE}");
        return 2;
    }

    let f = match RadFileReader::open(Path::new(&path)) {
        Ok(f) => f,
        Err((_, msg)) => {
            if let Some(cb) = err_cb {
                let c_msg = CString::new(msg).unwrap_or_default();
                cb(c_msg.as_ptr(), ctx);
            } else {
                eprintln!("{msg}");
            }
            return 1;
        }
    };

    if only_recipe {
        let r = f.str_at(f.header().recipe);
        if r.is_empty() {
            print!("# no recipe: every weight is the checkpoint's own\n");
        } else {
            print!("{r}");
        }
        let _ = io::stdout().flush();
        return 0;
    }
    if unref_min >= 0 {
        let (out, err) = format_unreferenced(&f, unref_min);
        print!("{out}");
        eprint!("{err}");
        return 0;
    }
    if !planes_glob.is_empty() {
        print!("{}", format_planes(&f, &planes_glob));
        return 0;
    }
    if only_meta {
        print!("{}", format_meta(&f));
        return 0;
    }
    if only_vocab {
        print!("{}", format_vocab(&f));
        return 0;
    }

    print!("{}", format_header(&f));
    print!("{}", format_meta(&f));
    print!("{}", format_directory(&f, verbose));
    print!("{}", format_vocab(&f));
    print!("{}", format_profile(&f, top));
    let _ = io::stdout().flush();
    0
}
