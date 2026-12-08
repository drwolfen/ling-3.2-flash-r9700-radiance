//! `rad-format` crate: `.rad` container reader/validator, safetensors, PyTorch zip/pickle,
//! imatrix, recipe globs, tuning cache, and weight encoding/FWHT decoders.
#![allow(non_camel_case_types)]

pub mod dtype;
pub mod encoding;
pub mod imatrix;
pub mod radfile;
pub mod recipe;
pub mod safetensors;
pub mod torch_zip;
pub mod tunecache;

pub use dtype::*;
pub use encoding::{
    codes_row, copy_enc_str, enc_name, fwht_inplace, fwht_inplace_scalar, rad_enc_plane_bytes,
    rad_enc_plane_dims, rad_enc_view, rad_rust_codes_row, rad_rust_fwht_inplace_f32,
    role_in_chain, RadEncPlane, RadEncoding, RAD_ENC_MAX_PLANES, RAD_ENC_STR, RAD_PLANE_TABLE,
    RAD_PLANE_TILED,
};
pub use imatrix::{
    rad_rust_imatrix_chunk_count, rad_rust_imatrix_chunk_size, rad_rust_imatrix_close,
    rad_rust_imatrix_count, rad_rust_imatrix_dataset, rad_rust_imatrix_entry_count,
    rad_rust_imatrix_entry_get, rad_rust_imatrix_importance, rad_rust_imatrix_importance_for,
    rad_rust_imatrix_is_gguf, rad_rust_imatrix_open, Cursor, ImatrixEntry, ImatrixFile,
    RadRustImatrixEntry, RadRustImatrixFloatsCb,
};
pub use radfile::{
    rad_blob_range, rad_keep_complement, rad_open, rad_rust_rad_blob_range,
    rad_rust_rad_keep_complement, rad_rust_radfile_base, rad_rust_radfile_close,
    rad_rust_radfile_drop_blob_cache, rad_rust_radfile_drop_range, rad_rust_radfile_fd,
    rad_rust_radfile_get_f, rad_rust_radfile_get_i, rad_rust_radfile_get_s,
    rad_rust_radfile_group_count, rad_rust_radfile_group_get, rad_rust_radfile_keep_cached,
    rad_rust_radfile_open, rad_rust_radfile_size, ExpertGroup, RadFileEntry, RadFileHeader,
    RadFileKV, RadFilePlane, RadFileProfile, RadFileReader, RadRustExpertGroup,
    RadRustKeepRangeCb, RadVocabHeader, RadVocabStep, RAD_ALIGN_POOL, RAD_ALIGN_SUB,
    RAD_ALIGN_UNIT, RAD_FORMAT_VER, RAD_MAGIC,
};
pub use recipe::{
    rad_rust_recipe_format_text, rad_rust_recipe_glob, rad_rust_recipe_options_text,
    rad_rust_recipe_parse_flag, rad_rust_recipe_parse_text, recipe_glob, recipe_glob_bytes,
    RadRustRecipeBytesCb, RadRustRecipeRuleCb, Recipe, RecipeRule,
};
pub use safetensors::{
    rad_rust_read_file_revision, rad_rust_st_close, rad_rust_st_find, rad_rust_st_load_index,
    rad_rust_st_metadata, rad_rust_st_open, rad_rust_st_open_detail, rad_rust_st_open_snapshot,
    rad_rust_st_size_bytes, rad_rust_st_tensor_count, rad_rust_st_tensor_get, read_file_revision,
    st_dtype, st_load_index, st_parse_index_bytes, FileRevision, RadRustFileRevision,
    RadRustStIndexCb, RadRustStTensor, SafeTensorsFile, SafeTensorsIndex, StTensor,
};
pub use torch_zip::{
    rad_rust_torch_zip_close, rad_rust_torch_zip_open, rad_rust_torch_zip_parse_bytes,
    rad_rust_torch_zip_tensor_count, rad_rust_torch_zip_tensor_get, RadRustTorchParsedCb,
    RadRustTorchTensor, TorchTensor, TorchZipFile,
};
pub use tunecache::{
    rad_rust_tunecache_canon_choice, rad_rust_tunecache_load, rad_rust_tunecache_now_iso8601,
    rad_rust_tunecache_parse_choice, rad_rust_tunecache_path_for, rad_rust_tunecache_rel_path,
    rad_rust_tunecache_save, RadRustTuneBytesCb, RadRustTuneChoicePairCb, RadRustTuneRow,
    RadRustTuneRowCb, TuneCache, TuneRow,
};
