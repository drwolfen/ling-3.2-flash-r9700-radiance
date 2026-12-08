//! Unit tests for `rad-tools` pure-host tooling modules.

use std::collections::BTreeSet;
use std::ffi::CString;
use std::fs;
use std::io::Write;
use std::path::PathBuf;

use rad_core::{RAD_E_FORMAT, RAD_E_NOTFOUND, RAD_E_UNSUPPORTED, RAD_OK};
use rad_format::{
    copy_enc_str, rad_dtype_bytes, RadEncPlane, RadEncoding, RadFileHeader, RadFileReader,
    RAD_BF16, RAD_BOOL, RAD_E8M0, RAD_F16, RAD_F32, RAD_F8E4M3, RAD_F8E5M2, RAD_I16, RAD_I32,
    RAD_I64, RAD_I8, RAD_MAGIC, RAD_PLANE_TILED, RAD_P_INT, RAD_P_STR, RAD_U32,
    RAD_U8,
};

use crate::abi::{
    RadConstraint, RadOpdDesc, RadParam, RadSampleParams, RAD_C_DIV, RAD_C_IN,
    RAD_FILL_INDEX, RAD_NORM_NFC, RAD_OPD_F_ABSENT, RAD_OPD_IN, RAD_OPD_OUT, RAD_OPD_WEIGHT,
    RAD_TOK_BPE,
};
use crate::kbench_core::{
    bandwidth_refusal, batch_launches, batch_target_us, cap_key, case_bytes, compare,
    default_case_budget, default_footprint, device_weight_key, exit_code, fingerprint, hash64,
    hash_combine, host_weight_key, index_matches, is_index_dtype, judge_operand, parse_gpu_metrics,
    phase_line, read_rows_file, ref_cache_get, ref_cache_key, ref_cache_open, ref_cache_put,
    rotated, rotation_copies, rotation_stride, rows_file_name, satisfy_constraints_list,
    scan_margins, skewed_counts, table_count, table_permutation, table_pointers, takes_worst,
    throttle_names, tie_rule, time_stats, timing_caveat, timing_done, timing_input,
    tolerance_for, worst_of, write_rows_file, write_skeleton, Digest, RadRustBwProbe,
    RadRustKbStats, RadRustTieView,
};
use crate::kfixture::{
    draw_plain_operand, draw_planes, operand_seed, reduce, sample_positions, sketch, weight_seed,
    KfCase, KfOperand, KfParam, Kfixture, KF_FILL_GATE_CUMSUM, KF_FILL_NORMAL,
    KF_FILL_SAMPLE_PARAMS, KF_FILL_SIGMOID, KF_FILL_TRI_LOWER, KF_FILL_UNIT_ROW, KF_SAMPLES,
    KF_SKETCH, KF_VERSION,
};
use crate::opshapes::{
    case_seed, convert_opd_desc, fill_normal, fill_normal_block, narrow, operand_shapes, widen,
    RAD_FILL_BLOCK,
};
use crate::rad_add_vision::{is_vision_metadata, validate_base_container, validate_vision_source};
use crate::rad_chatparse::{find_lost_marker, format_per, median, parse_sizes, sse_not_canonical};
use crate::rad_gbnf_check::{
    escape_piece, format_mismatch, fresh_grammar, gbnf_cases, go_file, schema_cases,
    tool_call_texts, Dist,
};
use crate::rad_info::{format_header, format_meta, format_unreferenced, shape_str, step_name, tok_kind, vis};
use crate::rad_sidecar::{basename_of as sidecar_basename, plan_entry_bytes, validate_plain_entry};
use crate::rad_tokcheck::{basename_of as tok_basename, build_conversation, format_diff, printable};
use crate::rad_yaml::yaml_run;

struct TmpDir(PathBuf);
impl TmpDir {
    fn new(tag: &str) -> Self {
        let pid = unsafe { libc::getpid() };
        let nanos = rad_core::mono_ns();
        let p = std::env::temp_dir().join(format!("rad_tools_test_{tag}_{pid}_{nanos}"));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn opshapes_roundtrip_and_recipes() {
    let k_n = CString::new("N").unwrap();
    let k_k = CString::new("K").unwrap();
    let k_g = CString::new("group").unwrap();
    let k_dt = CString::new("dtype").unwrap();
    let v_dt = CString::new("mxfp4a8").unwrap();
    let params = [
        RadParam { key: k_n.as_ptr(), kind: RAD_P_INT as i32, ival: 64, ihi: 0, sval: std::ptr::null(), dval: 0.0 },
        RadParam { key: k_k.as_ptr(), kind: RAD_P_INT as i32, ival: 256, ihi: 0, sval: std::ptr::null(), dval: 0.0 },
        RadParam { key: k_g.as_ptr(), kind: RAD_P_INT as i32, ival: 32, ihi: 0, sval: std::ptr::null(), dval: 0.0 },
        RadParam { key: k_dt.as_ptr(), kind: RAD_P_STR as i32, ival: 0, ihi: 0, sval: v_dt.as_ptr(), dval: 0.0 },
    ];
    let shapes = operand_shapes("gemm_nt_q", &params, 7, 8).unwrap();
    assert_eq!(shapes.len(), 7);
    assert_eq!(shapes[0].dtype, RAD_F8E4M3);
    assert_eq!(shapes[0].shape, vec![8, 256]);
    assert!(shapes[5].absent);
    assert_eq!(operand_shapes("unknown_op", &params, 3, 1), Err(RAD_E_UNSUPPORTED));

    let desc = RadOpdDesc {
        dtype: RAD_I32,
        rank: 2,
        shape: [4, 8, 0, 0, 0, 0],
        fill: RAD_FILL_INDEX,
        fill_chunk: 0,
        idx_max: 100,
        idx_const: -1,
        flags: 0,
    };
    let conv = convert_opd_desc(&desc).unwrap();
    assert!(conv.is_index);
    assert_eq!(conv.shape, vec![4, 8]);

    let bad_desc = RadOpdDesc { rank: 0, flags: 0, ..RadOpdDesc::default() };
    assert!(convert_opd_desc(&bad_desc).is_err());
    let abs_desc = RadOpdDesc { rank: 0, flags: RAD_OPD_F_ABSENT, ..RadOpdDesc::default() };
    assert!(convert_opd_desc(&abs_desc).unwrap().absent);

    // Narrow & widen across all supported dtypes
    let src = [0.0f32, 1.0, -1.5, 2.0, -3.0, 4.0, 0.5, -0.25];
    for dt in [
        RAD_F32, RAD_BF16, RAD_F16, RAD_F8E4M3, RAD_F8E5M2, RAD_I8, RAD_U8, RAD_I16, RAD_I32,
        RAD_I64, RAD_U32, RAD_BOOL,
    ] {
        let mut packed = vec![0u8; rad_dtype_bytes(dt, src.len() as i64) as usize];
        narrow(&src, dt, src.len(), &mut packed);
        let mut back = vec![0.0f32; src.len()];
        widen(&packed, dt, src.len(), &mut back);
        assert!(back.iter().any(|&x| x != 0.0), "dtype {dt} zeroed");
    }

    // Blocked normal fill matches single-block fill
    let s = case_seed(42, b"gemm_nt", 0, 0, 1);
    let mut full = vec![0.0f32; (RAD_FILL_BLOCK as usize) + 37];
    fill_normal(&mut full, s, 1.0);
    let mut b0 = vec![0.0f32; RAD_FILL_BLOCK as usize];
    let mut b1 = vec![0.0f32; 37];
    fill_normal_block(&mut b0, s, 0, 1.0);
    fill_normal_block(&mut b1, s, 1, 1.0);
    assert_eq!(&full[..RAD_FILL_BLOCK as usize], &b0[..]);
    assert_eq!(&full[RAD_FILL_BLOCK as usize..], &b1[..]);
}

#[test]
fn kfixture_io_draw_and_reduce() {
    let dir = TmpDir::new("kf");
    let path = dir.0.join("test.rkb");

    let mut v = vec![0.0f32; 4096];
    fill_normal(&mut v, 1234, 1.0);
    let pos_seed = operand_seed(99, 0x5000);
    let (sumsq, nf, sample) = reduce(&v, pos_seed);
    let sk = sketch(&v, pos_seed);
    assert_eq!(sample.len(), KF_SAMPLES);
    assert_eq!(sk.len(), KF_SKETCH);
    assert_eq!(nf, 0);
    assert!(sumsq > 100.0);

    let mut enc = RadEncoding::default();
    copy_enc_str(&mut enc.scheme, "affine");
    enc.n_planes = 2;
    copy_enc_str(&mut enc.plane[0].role, "codes");
    enc.plane[0].dtype = RAD_F8E4M3;
    enc.plane[0].kind = RAD_PLANE_TILED;
    enc.plane[0].block = [1, 1];
    copy_enc_str(&mut enc.plane[1].role, "scale");
    enc.plane[1].dtype = RAD_E8M0;
    enc.plane[1].kind = RAD_PLANE_TILED;
    enc.plane[1].block = [1, 32];

    let kf = Kfixture {
        version: KF_VERSION,
        source: "model.rad".into(),
        oracle: "libref 1.0".into(),
        recorded: "2026-12-08".into(),
        cases: vec![KfCase {
            op: "rmsnorm".into(),
            params: vec![KfParam { key: "M".into(), kind: RAD_P_INT as i32, i: 4, d: 0.0, s: String::new() }],
            opd: vec![
                KfOperand {
                    role: RAD_OPD_IN,
                    dtype: RAD_F32,
                    shape: vec![4, 1024],
                    fill: KF_FILL_NORMAL,
                    idx_const: -1,
                    ..KfOperand::default()
                },
                KfOperand {
                    role: RAD_OPD_WEIGHT,
                    dtype: RAD_F32,
                    shape: vec![16, 64],
                    has_enc: true,
                    enc,
                    sel: vec![0, 1],
                    sel_rows: vec![16, 16],
                    sel_cols: vec![64, 2],
                    idx_const: -1,
                    ..KfOperand::default()
                },
                KfOperand {
                    role: RAD_OPD_OUT,
                    dtype: RAD_F32,
                    shape: vec![4096],
                    have_ref: true,
                    ref_n: 4096,
                    ref_sumsq: sumsq,
                    ref_nonfinite: nf,
                    sample: sample.clone(),
                    sketch: sk.clone(),
                    idx_const: -1,
                    ..KfOperand::default()
                },
            ],
            seed: 99,
            m: 4,
            band: "M<=16".into(),
        }],
    };
    assert_eq!(kf.save(&path), RAD_OK);

    let mut loaded = Kfixture::default();
    assert_eq!(loaded.load(&path), RAD_OK);
    assert_eq!(loaded.cases.len(), 1);
    assert_eq!(loaded.cases[0].op, "rmsnorm");
    assert_eq!(loaded.cases[0].opd[2].sketch, sk);

    // Corrupt magic must fail with RAD_E_FORMAT
    let mut raw = fs::read(&path).unwrap();
    raw[0] = b'X';
    fs::write(&path, &raw).unwrap();
    let mut bad = Kfixture::default();
    assert_eq!(bad.load(&path), RAD_E_FORMAT);
    assert_eq!(bad.load(&dir.0.join("missing.rkb")), RAD_E_NOTFOUND);

    // Draw planes and sample_params / history / sigmoid / gate_cumsum / tri_lower / unit_row
    let planes = draw_planes(&kf.cases[0].opd[1], weight_seed(&kf.cases[0].opd[1], 1));
    assert_eq!(planes.len(), 2);
    assert!(planes[1].iter().all(|&e| (123..132).contains(&e)));

    let sp_opd = vec![KfOperand {
        role: RAD_OPD_IN,
        dtype: RAD_U32,
        shape: vec![4, 24],
        fill: KF_FILL_SAMPLE_PARAMS,
        fill_chunk: 64,
        idx_max: 2,
        idx_const: -1,
        ..KfOperand::default()
    }];
    let mut sp_bytes = Vec::new();
    draw_plain_operand(&sp_opd, 0, 4, 32000, 777, &mut sp_bytes);
    assert_eq!(sp_bytes.len(), 4 * std::mem::size_of::<RadSampleParams>());

    let pos = sample_positions(123, 200);
    assert_eq!(pos.len(), 200);
    for (fill, shape) in [
        (KF_FILL_SIGMOID, vec![16]),
        (KF_FILL_GATE_CUMSUM, vec![8, 4]),
        (KF_FILL_TRI_LOWER, vec![4, 2, 4]),
        (KF_FILL_UNIT_ROW, vec![4, 16]),
    ] {
        let opd = vec![KfOperand {
            role: RAD_OPD_IN,
            dtype: RAD_F32,
            shape,
            fill,
            fill_chunk: 4,
            idx_const: -1,
            ..KfOperand::default()
        }];
        let mut bytes = Vec::new();
        draw_plain_operand(&opd, 0, 4, 32000, 555, &mut bytes);
        assert!(!bytes.is_empty());
    }
    let idx_opd = vec![KfOperand {
        role: RAD_OPD_IN,
        dtype: RAD_I32,
        shape: vec![2, 64],
        is_index: true,
        idx_history: true,
        idx_max: 500,
        idx_const: -1,
        ..KfOperand::default()
    }];
    let mut idx_bytes = Vec::new();
    draw_plain_operand(&idx_opd, 0, 2, 32000, 888, &mut idx_bytes);
    assert_eq!(idx_bytes.len(), 2 * 64 * 4);
}

#[test]
fn kbench_core_rules_and_cache() {
    let got = [1.0f32, f32::NAN, 3.0, 4.0];
    let r = [1.0f32, 2.0, 3.0, 4.0];
    let e = compare(&got, &r);
    assert_eq!(e.n_nonfinite_mismatch, 1);
    assert_eq!(e.rel_l2, 0.0);
    assert!(worst_of(1.0, f64::NAN).is_nan());
    assert!(takes_worst(1e-9, true, 0.5, false));
    assert!(!takes_worst(0.9, false, 1e-3, true));

    let k_dt = CString::new("dtype").unwrap();
    let v_bf16 = CString::new("bf16").unwrap();
    let p_bf16 = [RadParam {
        key: k_dt.as_ptr(),
        kind: RAD_P_STR as i32,
        ival: 0,
        ihi: 0,
        sval: v_bf16.as_ptr(),
        dval: 0.0,
    }];
    let tol = tolerance_for("gemm_nt", &p_bf16, Some("y"));
    assert_eq!(tol.rel_l2, 8e-3);
    assert!(!tol.catch_all);
    assert!(tolerance_for("zz_unknown", &[], None).catch_all);

    assert!(is_index_dtype(RAD_I32));
    assert!(!is_index_dtype(RAD_I8));
    assert_eq!(tie_rule("sample_topk", "pairs").unwrap().lane_stride, 2);
    assert!(tie_rule("row_topk", "idx").is_none());

    let logits = [1.0f32, 5.0, 5.0, 2.0];
    let tv = RadRustTieView {
        input: logits.as_ptr() as *const _,
        in_dtype: RAD_F32,
        in_rows: 1,
        in_width: 4,
        out_width: 1,
        lane_stride: 1,
        id_base: 0,
    };
    assert!(index_matches(Some(&tv), 0, 1, 2));
    assert!(!index_matches(Some(&tv), 0, 0, 2));

    // Judge operand
    let rec = KfOperand {
        role: RAD_OPD_OUT,
        dtype: RAD_F32,
        shape: vec![4],
        have_ref: true,
        ref_n: 4,
        ref_sumsq: 30.0,
        ref_nonfinite: 0,
        sample: vec![1.0, 2.0, 3.0, 4.0],
        sketch: vec![0.0; KF_SKETCH],
        ..KfOperand::default()
    };
    let mine = Digest {
        n: 4,
        sumsq: 30.0,
        nonfinite: 0,
        sample: vec![1.0, 2.0, 3.0, 4.0],
        sketch: vec![0.0; KF_SKETCH],
    };
    let v = judge_operand(&rec, &mine, 1, 1e-5, false, None);
    assert!(!v.bad);

    assert_eq!(
        default_case_budget("MemTotal: 16000000 kB\nMemAvailable: 4194304 kB\n"),
        (2i64 << 30, 4i64 << 30)
    );
    let lo = [0xAAu8, 0xAA, 0x00, 0xAA];
    let hi = [0xAAu8, 0x55, 0xAA, 0xAA];
    let ov = scan_margins(&lo, &hi, 4, 0xAA);
    assert_eq!((ov.before, ov.after), (2, 2));

    let mut st = RadRustKbStats::default();
    assert_eq!(exit_code(&st, false), 0);
    st.stale = 1;
    assert_eq!(exit_code(&st, false), 0);
    assert_eq!(exit_code(&st, true), 1);

    let ph = phase_line(&[0.0, 1.2, 0.0, 0.0, 0.0, 4.0], &[("libref", 4.0)], 6.0);
    assert!(ph.contains("launch 4.00 s (libref 4.00 s)"));

    let ts = time_stats(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    assert_eq!(ts.median, 35.0);
    assert_eq!(ts.p90, 60.0);
    assert!(timing_done(&[10.0; 10], 5, 20, 1.0));
    assert_eq!(batch_target_us(10.0), 1000.0);
    assert!(timing_caveat(5.0, 10.0, 0.0).contains("launch floor"));
    assert_eq!(batch_launches(100.0, 1000.0, 5, 0), 5);
    assert_eq!(rotation_stride(257), 512);
    assert_eq!(rotation_copies(64 << 20, 256 << 20), 5);
    assert_eq!(default_footprint(72 << 20), 256 << 20);
    assert!(rotated(RAD_OPD_WEIGHT, 100, 1024));
    assert_eq!(table_permutation(8, 1, 0).len(), 8);
    assert_eq!(table_count(5), 65);
    let mut ptrs = Vec::new();
    table_pointers(&[0x1000], 4, 64, 1, 0, &mut ptrs);
    assert_eq!(ptrs.len(), 4);

    let sc = skewed_counts(4, 10, 4, 1);
    assert_eq!(sc.iter().sum::<i64>(), 10);
    assert!(sc.iter().all(|&x| x <= 4));

    let ti_opd = KfOperand {
        role: RAD_OPD_IN,
        dtype: RAD_I32,
        shape: vec![5],
        is_index: true,
        idx_prefix: true,
        idx_max: 11,
        idx_const: -1,
        ..KfOperand::default()
    };
    let ti = timing_input(&ti_opd, &[], 42).unwrap();
    assert_eq!(ti.len(), 20);

    // GPU metrics v1.3 (120 bytes)
    let mut gm = [0u8; 120];
    gm[0..2].copy_from_slice(&120u16.to_le_bytes());
    gm[2] = 1;
    gm[3] = 3;
    gm[6..8].copy_from_slice(&75u16.to_le_bytes());
    gm[16..18].copy_from_slice(&90u16.to_le_bytes());
    gm[22..24].copy_from_slice(&250u16.to_le_bytes());
    gm[40..42].copy_from_slice(&2400u16.to_le_bytes());
    gm[54..56].copy_from_slice(&0xFFFFu16.to_le_bytes());
    gm[112..120].copy_from_slice(&((1u64 << 0) | (1u64 << 36)).to_le_bytes());
    let (ok, m) = parse_gpu_metrics(&gm);
    assert!(ok);
    assert_eq!(m.hotspot_c, 75.0);
    assert_eq!(m.gfxclk_now_mhz, -1.0);
    assert_eq!(throttle_names(m.throttle), "PPT0+TEMP_HOTSPOT");

    assert!(bandwidth_refusal(&[
        RadRustBwProbe { bytes: 1 << 20, warm_gbs: 500.0, cold_gbs: 500.0 },
        RadRustBwProbe { bytes: 256 << 20, warm_gbs: 500.0, cold_gbs: 500.0 },
    ])
    .is_empty());

    // Hash & cache
    let data = b"radiance-kbench-test-payload";
    assert_eq!(hash64(data, 0), hash64(data, 0));
    assert_ne!(hash_combine(1, 2), hash_combine(1, 3));
    assert_eq!(fingerprint(data), fingerprint(data));

    let dir = TmpDir::new("kc");
    let sub = ref_cache_open(dir.0.to_str().unwrap(), 0x1234).unwrap();
    let ck = ref_cache_key(0x1234, "k", "op", 1, 4, &[], &[rec.clone()], 999);
    ref_cache_put(&sub, ck, &[mine.clone()]).unwrap();
    let got_d = ref_cache_get(&sub, ck).unwrap();
    assert_eq!(got_d[0].sumsq, 30.0);

    let rf = dir.0.join(rows_file_name("/a/b/fix.rkb", "libr4d"));
    let mut set = BTreeSet::new();
    set.insert("row_a".into());
    assert_eq!(write_rows_file(&rf, &set), RAD_OK);
    let (exists, read_back) = read_rows_file(&rf);
    assert!(exists);
    assert!(read_back.contains("row_a"));

    // Satisfy constraints
    let c_key = CString::new("M").unwrap();
    let c_in_key = CString::new("dtype").unwrap();
    let c_in_val = CString::new("bf16 f16").unwrap();
    let cs = [
        RadConstraint { key: c_key.as_ptr(), op: RAD_C_DIV, ival: 16, sval: std::ptr::null() },
        RadConstraint { key: c_in_key.as_ptr(), op: RAD_C_IN, ival: 0, sval: c_in_val.as_ptr() },
    ];
    let p_m = CString::new("M").unwrap();
    let pin = [RadParam {
        key: p_m.as_ptr(),
        kind: RAD_P_INT as i32,
        ival: 17,
        ihi: 0,
        sval: std::ptr::null(),
        dval: 0.0,
    }];
    let upd = satisfy_constraints_list(&cs, &pin).unwrap();
    assert!(upd.iter().any(|(k, iv, _)| k == "M" && *iv == Some(32)));
    assert!(upd.iter().any(|(k, _, sv)| k == "dtype" && sv.as_deref() == Some("bf16")));

    // Skeleton container
    let src_rad = dir.0.join("src.rad");
    let dst_rad = dir.0.join("dst.rad");
    let mut hdr = vec![0u8; 4096];
    hdr[0..4].copy_from_slice(&RAD_MAGIC.to_le_bytes());
    hdr[4..8].copy_from_slice(&2u32.to_le_bytes());
    hdr[8..16].copy_from_slice(&4096u64.to_le_bytes());
    fs::write(&src_rad, &hdr).unwrap();
    assert!(write_skeleton(&src_rad, &dst_rad).is_ok());
    assert_eq!(fs::metadata(&dst_rad).unwrap().len(), 4096);

    assert!(!cap_key("op", "k", "lib", 0, "M=4", &[rec.clone()]).is_empty());
    assert_eq!(case_bytes(&[rec.clone()]), 3 * 4 * 4);
    assert_ne!(host_weight_key(&rec, 0), 0);
    assert!(!device_weight_key("lib", "k", &rec, 0, 16).is_empty());
}

#[test]
fn rad_info_formatting_and_reader() {
    assert_eq!(shape_str(&[4, 8], 2), "4x8");
    assert_eq!(shape_str(&[], 0), "-");
    assert_eq!(step_name(RAD_NORM_NFC), "norm.NFC");
    assert_eq!(tok_kind(RAD_TOK_BPE), "bpe");
    assert_eq!(vis("a\nb\x01c", 40), "a\\nb\\x01c");

    // Minimal valid RAD1 v2 container
    let dir = TmpDir::new("info");
    let p = dir.0.join("mini.rad");
    let mut buf = vec![0u8; 2 * 1024 * 1024];
    // Strings at offset 256: "\0qwen3\0mini\0"
    let str_off = 256u64;
    let strs = b"\0qwen3\0mini\0";
    buf[str_off as usize..str_off as usize + strs.len()].copy_from_slice(strs);
    let data_off = 2u64 * 1024 * 1024;
    let mut h = [0u8; RadFileHeader::SIZE];
    h[0..4].copy_from_slice(&RAD_MAGIC.to_le_bytes());
    h[4..8].copy_from_slice(&2u32.to_le_bytes());
    h[8..16].copy_from_slice(&(buf.len() as u64).to_le_bytes());
    h[16..24].copy_from_slice(&1u64.to_le_bytes()); // arch_id -> "qwen3"
    h[24..32].copy_from_slice(&7u64.to_le_bytes()); // model_name -> "mini"
    h[56..64].copy_from_slice(&str_off.to_le_bytes());
    h[64..72].copy_from_slice(&(strs.len() as u64).to_le_bytes());
    h[168..176].copy_from_slice(&data_off.to_le_bytes());
    buf[..RadFileHeader::SIZE].copy_from_slice(&h);
    let mut f = fs::File::create(&p).unwrap();
    f.write_all(&buf).unwrap();
    drop(f);

    let rdr = RadFileReader::open(&p).unwrap();
    let hdr_txt = format_header(&rdr);
    assert!(hdr_txt.contains("RAD2"));
    assert!(hdr_txt.contains("qwen3"));
    assert_eq!(format_meta(&rdr), "\nmetadata: none\n");
    let (unref, err) = format_unreferenced(&rdr, 1024);
    assert!(!unref.is_empty());
    assert!(err.contains("rad-info:"));
}

#[test]
fn cli_helpers_for_remaining_tools() {
    // rad_tokcheck
    assert_eq!(tok_basename("/a/b/c.txt"), "c.txt");
    assert_eq!(printable(b"a\n\t\x01"), "a\\n\\t\\x01");
    let diff = format_diff("ref", &[1, 2, 3], &[1, 9, 3], b"hello world", 2, |id| {
        format!("t{id}").into_bytes()
    })
    .unwrap();
    assert!(diff.contains("DIFFERENT from ref at id 1"));
    let conv = build_conversation(true, "line1\nline2\n", 2);
    assert!(!conv.is_empty());
    assert!(conv[0].contains("<|im_start|>user"));

    // rad_gbnf_check
    let mut dist = Dist { v: vec![1.0, 2.0, 3.0, 4.0] };
    assert!(dist.line().contains("n=4 p50 3.000"));
    assert_eq!(escape_piece(b"a'b\n"), "a\\x27b\\n");
    assert!(go_file().contains("Shard0"));
    assert_eq!(tool_call_texts().len(), 4);
    assert_eq!(schema_cases().len(), 4);
    assert_eq!(gbnf_cases().len(), 3);
    assert_ne!(fresh_grammar("root ::= \"a\""), fresh_grammar("root ::= \"a\""));
    let mm = format_mismatch(
        2,
        &[0b01],
        0,
        &[0b10],
        0,
        1,
        0,
        0,
        "test",
        |t| format!("p{t}").into_bytes(),
    );
    assert!(mm.contains("MISMATCH in test"));

    // rad_chatparse
    assert_eq!(parse_sizes("--long", "4,8,16").unwrap(), vec![4, 8, 16]);
    assert!(parse_sizes("--long", "0").is_err());
    assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
    assert!(format_per(&[1e-6, 2e-6], 10).contains("ns"));
    assert_eq!(
        find_lost_marker("hi <call> x", "hi  x", &["<|im_end|>"], &["<call>"]),
        Some("<call>")
    );
    let mut ev = 0usize;
    assert_eq!(sse_not_canonical("data: {\"a\":1}\n\n", &mut ev, |_| true), 0);
    assert_eq!(ev, 1);

    // rad_yaml
    let (code, _, err) = yaml_run(1, || 0, || String::new(), |_| 0);
    assert_eq!(code, 2);
    assert!(err.contains("usage: rad-yaml"));
    let (code, out, _) = yaml_run(3, || 0, || "port: 8000\n".into(), |_| 0);
    assert_eq!(code, 0);
    assert_eq!(out, "port: 8000\n");

    // rad_sidecar
    assert_eq!(sidecar_basename("/models/q.rad"), "q.rad");
    let mut plain_bf16 = RadEncoding::default();
    copy_enc_str(&mut plain_bf16.scheme, "plain");
    plain_bf16.n_planes = 1;
    plain_bf16.plane[0] = RadEncPlane {
        dtype: RAD_BF16,
        kind: RAD_PLANE_TILED,
        block: [1, 1],
        ..RadEncPlane::default()
    };
    copy_enc_str(&mut plain_bf16.plane[0].role, "codes");
    assert_eq!(
        validate_plain_entry("r", "*", "w", -1, &plain_bf16, 2, &[4, 8]).unwrap(),
        (4, 8)
    );
    assert!(validate_plain_entry("r", "*", "w", 0, &plain_bf16, 2, &[4, 8]).is_err());
    assert_eq!(plan_entry_bytes(&plain_bf16, 4, 8), 64);

    // rad_add_vision
    assert!(is_vision_metadata("vision_config.hidden_size"));
    assert!(!is_vision_metadata("vision_config._name_or_path"));
    assert_eq!(
        validate_base_container("gemma4", "", "", true).unwrap(),
        "gemma4_vision"
    );
    assert!(validate_base_container("llama", "", "", true).is_err());
    assert!(validate_vision_source(
        "inkling2",
        "inkling2_vision",
        false,
        "inkling2",
        "nvfp4",
        128,
        "inkling2_vision"
    )
    .is_ok());
}
