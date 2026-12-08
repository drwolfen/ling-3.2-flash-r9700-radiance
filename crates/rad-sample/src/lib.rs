//! Speculative acceptance, Aho-Corasick trigger-word scanner, parallel GBNF
//! vocabulary trie (Opt 4), and GBNF grammar state machine / mask engine.
#![allow(non_camel_case_types)]

pub mod accept;
pub mod gbnf;
pub mod gbnf_trie;
pub mod word_scan;

pub use accept::{
    accept_cut_at_eog, accept_greedy, accept_tree, rad_rust_accept_greedy, rad_rust_accept_tree,
};
pub use gbnf::{
    advance_stack, bitmask_words, char_range_len, find_left_recursion, is_char_elem,
    is_end_of_sequence, is_token_elem, match_char, match_partial_char, match_token, plan_build,
    plan_fill, plan_step, stack_hash, GbnfElement, GbnfGrammar, GbnfLimit, GbnfParser, GbnfProgram,
    GbnfProgramInfo, GbnfRule, GbnfRuleSet, GbnfRules, GbnfStack, GbnfStacks, GreType, MaskPlan,
    OpWork, PlanState, PlanStats, SetBuild, SetDfa, VocabTokenizer, GRE_ALT, GRE_CHAR,
    GRE_CHAR_ALT, GRE_CHAR_ANY, GRE_CHAR_NOT, GRE_CHAR_RNG_UPPER, GRE_END, GRE_RULE_REF,
    GRE_TOKEN, GRE_TOKEN_NOT, K_MAX_CLOSURE_WORK, K_MAX_COMPILE_BYTES, K_MAX_COMPILE_WORK,
    K_MAX_DFA_ELEMS, K_MAX_DFA_WALK_ELEMS, K_MAX_NESTING, K_MAX_OP_WORK, K_MAX_PINNED_BYTES,
    K_MAX_PLAN_BYTES, K_MAX_SET_ELEMS, K_MAX_STACKS, K_STACK_COST,
};
pub use gbnf_trie::{
    decode_utf8, decode_utf8_one, decode_utf8_vec, rad_rust_decode_utf8,
    rad_rust_gbnf_vocab_build, rad_rust_gbnf_vocab_free, rad_rust_gbnf_vocab_info,
    rad_rust_gbnf_vocab_new, rad_rust_gbnf_vocab_view, rad_rust_trie_build, rad_rust_trie_free,
    rad_rust_trie_new, rad_rust_trie_view, GbnfVocabIndex, OwnedVocab, PartialUtf8,
    RadRustGbnfVocabInfo, RadRustGbnfVocabView, RadRustResumeView, RadRustTrieView, ResumeShort,
    ResumeTrie, TokenTrie, TrieEntry, TrieNode, VocabSource, TRIE_NONE,
};
pub use word_scan::{
    rad_rust_word_scanner_build, rad_rust_word_scanner_empty, rad_rust_word_scanner_feed,
    rad_rust_word_scanner_free, rad_rust_word_scanner_max_len, rad_rust_word_scanner_new,
    WordScanner, WordScannerState, WORD_SCANNER_NPOS,
};
