//! Pure-host CLI logic and tooling utilities for Radiance binaries.
#![allow(non_camel_case_types)]

pub mod abi;
pub mod gen_tokenizer_ucd;
pub mod kbench_core;
pub mod kfixture;
pub mod opshapes;
pub mod rad_add_vision;
pub mod rad_chatparse;
pub mod rad_gbnf_check;
pub mod rad_info;
pub mod rad_schemas;
pub mod rad_sidecar;
pub mod rad_tokcheck;
pub mod rad_tune;
pub mod rad_yaml;

#[cfg(test)]
mod tests;
