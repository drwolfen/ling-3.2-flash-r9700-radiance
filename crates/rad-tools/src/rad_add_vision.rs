//! `--add-vision` container validation, metadata merging, and job sorting helpers
//! (`tools/rad_add_vision.cpp`).

use std::ffi::c_char;
use std::fs;
use std::path::Path;

use rad_core::{RAD_E_INVAL, RAD_E_UNSUPPORTED, RAD_OK};

use crate::abi::{bytes_to_str, cstr_to_str, write_err};

pub fn is_vision_metadata(k: &str) -> bool {
    (k.starts_with("vision_config.") && k != "vision_config._name_or_path")
        || k.starts_with("processor.image_processor.")
        || k.starts_with("processor.video_processor.")
        || k == "vision_soft_tokens_per_image"
        || k == "image_token_id"
        || k == "video_token_id"
        || k == "boi_token_id"
        || k == "eoi_token_id"
        || k == "text_config.use_bidirectional_attention"
        || k == "use_bidirectional_attention"
}

pub fn validate_base_container(
    arch: &str,
    quant: &str,
    enc_meta: &str,
    has_vocab: bool,
) -> Result<&'static str, (i32, String)> {
    let inkling = arch == "inkling2";
    let tower = if inkling {
        "inkling2_vision"
    } else {
        "gemma4_vision"
    };
    if (arch != "gemma4" && !inkling) || !quant.is_empty() || !enc_meta.is_empty() || !has_vocab {
        return Err((
            RAD_E_UNSUPPORTED,
            "--add-vision requires a text-only gemma4 MoE or inkling2 container with its original vocab"
                .to_owned(),
        ));
    }
    Ok(tower)
}

pub fn validate_vision_source(
    arch: &str,
    tower: &str,
    is_gguf: bool,
    source_arch: &str,
    source_quant: &str,
    source_n_expert: i64,
    vision_model_type: &str,
) -> Result<(), (i32, String)> {
    let inkling = arch == "inkling2";
    if is_gguf
        || source_arch != arch
        || (!source_quant.is_empty() && !inkling)
        || source_n_expert <= 0
        || vision_model_type != tower
    {
        return Err((
            RAD_E_UNSUPPORTED,
            format!(
                "--add-vision requires a {} safetensors source with {tower} config",
                if inkling { "Inkling 2" } else { "Gemma 4 MoE" }
            ),
        ));
    }
    Ok(())
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadRustVisionSortKey {
    pub idx: usize,
    pub layer: i32,
    pub expert: i32,
    pub slot: i32,
    pub name: *const u8,
    pub name_len: usize,
}

#[no_mangle]
pub extern "C" fn rad_rust_vision_is_metadata(key: *const u8, key_len: usize) -> bool {
    is_vision_metadata(bytes_to_str(key, key_len))
}

#[no_mangle]
pub extern "C" fn rad_rust_vision_output_available(out_path: *const c_char) -> bool {
    if out_path.is_null() {
        return false;
    }
    let p = Path::new(cstr_to_str(out_path));
    match fs::symlink_metadata(p) {
        Ok(_) => false,
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_vision_validate_base(
    arch: *const u8,
    arch_len: usize,
    quant: *const u8,
    quant_len: usize,
    enc_meta: *const u8,
    enc_meta_len: usize,
    has_vocab: bool,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    match validate_base_container(
        bytes_to_str(arch, arch_len),
        bytes_to_str(quant, quant_len),
        bytes_to_str(enc_meta, enc_meta_len),
        has_vocab,
    ) {
        Ok(_) => RAD_OK,
        Err((rc, why)) => {
            write_err(err, err_cap, &why);
            rc
        }
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_vision_validate_source(
    arch: *const u8,
    arch_len: usize,
    is_gguf: bool,
    source_arch: *const u8,
    source_arch_len: usize,
    source_quant: *const u8,
    source_quant_len: usize,
    source_n_expert: i64,
    vision_model_type: *const u8,
    vision_model_type_len: usize,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    let arch_s = bytes_to_str(arch, arch_len);
    let tower = if arch_s == "inkling2" {
        "inkling2_vision"
    } else {
        "gemma4_vision"
    };
    match validate_vision_source(
        arch_s,
        tower,
        is_gguf,
        bytes_to_str(source_arch, source_arch_len),
        bytes_to_str(source_quant, source_quant_len),
        source_n_expert,
        bytes_to_str(vision_model_type, vision_model_type_len),
    ) {
        Ok(()) => RAD_OK,
        Err((rc, why)) => {
            write_err(err, err_cap, &why);
            rc
        }
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_vision_check_dims(
    keys: *const *const c_char,
    base_ok: *const bool,
    base_vals: *const i64,
    src_vals: *const i64,
    n: usize,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    if keys.is_null() || base_ok.is_null() || base_vals.is_null() || src_vals.is_null() {
        return RAD_E_INVAL;
    }
    // SAFETY: Caller guarantees `n` valid entries in all arrays.
    unsafe {
        let ks = std::slice::from_raw_parts(keys, n);
        let ok = std::slice::from_raw_parts(base_ok, n);
        let bv = std::slice::from_raw_parts(base_vals, n);
        let sv = std::slice::from_raw_parts(src_vals, n);
        for i in 0..n {
            if !ok[i] || bv[i] <= 0 || bv[i] != sv[i] {
                let k = cstr_to_str(ks[i]);
                write_err(
                    err,
                    err_cap,
                    &format!("--add-vision: base and source have different or missing '{k}'"),
                );
                return RAD_E_INVAL;
            }
        }
    }
    RAD_OK
}

#[no_mangle]
pub extern "C" fn rad_rust_vision_sort_jobs(
    keys: *const RadRustVisionSortKey,
    n: usize,
    out_order: *mut usize,
) {
    if keys.is_null() || out_order.is_null() || n == 0 {
        return;
    }
    // SAFETY: `n` valid entries.
    let ks = unsafe { std::slice::from_raw_parts(keys, n) };
    let mut items: Vec<(i32, i32, i32, &str, usize)> = ks
        .iter()
        .map(|k| {
            (
                k.layer,
                k.expert,
                k.slot,
                bytes_to_str(k.name, k.name_len),
                k.idx,
            )
        })
        .collect();
    items.sort_by(|a, b| (a.0, a.1, a.2, a.3).cmp(&(b.0, b.1, b.2, b.3)));
    // SAFETY: `out_order` has `n` writable slots.
    let out = unsafe { std::slice::from_raw_parts_mut(out_order, n) };
    for (pos, item) in items.into_iter().enumerate() {
        out[pos] = item.4;
    }
}
