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
    rad_enc_plane_dims, rad_enc_view, rad_rust_fwht_inplace_f32, role_in_chain, RadEncPlane,
    RadEncoding, RAD_ENC_MAX_PLANES, RAD_ENC_STR, RAD_PLANE_TABLE, RAD_PLANE_TILED,
};
pub use imatrix::{Cursor, ImatrixEntry, ImatrixFile};
pub use radfile::{
    rad_blob_range, rad_keep_complement, rad_open, ExpertGroup, RadFileEntry, RadFileHeader,
    RadFileKV, RadFilePlane, RadFileProfile, RadFileReader, RadVocabHeader, RadVocabStep,
    RAD_ALIGN_POOL, RAD_ALIGN_SUB, RAD_ALIGN_UNIT, RAD_FORMAT_VER, RAD_MAGIC,
};
pub use recipe::{rad_rust_recipe_glob, recipe_glob, recipe_glob_bytes, Recipe, RecipeRule};
pub use safetensors::{
    rad_rust_st_close, rad_rust_st_find, rad_rust_st_open, rad_rust_st_tensor_count,
    read_file_revision, st_dtype, st_load_index, st_parse_index_bytes, FileRevision,
    SafeTensorsFile, SafeTensorsIndex, StTensor,
};
pub use torch_zip::{TorchTensor, TorchZipFile};
pub use tunecache::{TuneCache, TuneRow};
