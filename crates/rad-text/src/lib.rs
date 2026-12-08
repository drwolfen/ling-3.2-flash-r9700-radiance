//! Radiance text processing: BPE tables/merge, Unicode normalisation & NFC quick-check,
//! UAX #29 grapheme clustering & SentencePiece precompiled normaliser, and GGUF reader.
#![allow(non_camel_case_types)]

pub mod bpe;
pub mod chatparse;
pub mod gguf;
pub mod grapheme;
mod grapheme_ucd;
pub mod norm;
pub mod regex;

pub use bpe::{
    bpe_merge, bpe_merge_simple, bpe_merge_slice, tok_hash, BpeMergeScratch, BpeSym, MergeTable,
    TokTable, K_BPE_LINEAR_MAX,
};
pub use gguf::{
    gguf_dtype, gguf_to_rad_dtype, GgufDtype, GgufFile, GgufKV, GgufTensor, K_DTYPES,
};
pub use grapheme::{
    grapheme_end, grapheme_end_with, GbRange, GraphemeUcd, PrecompiledMap, DEFAULT_UCD,
};
pub use norm::{
    canonical_order, unorm_ccc, unorm_compose, unorm_decompose, unorm_utf8, CccRange, ComposeRow,
    DecompRow, NfcQuick, NormTables, RadNormTablesRef,
};
