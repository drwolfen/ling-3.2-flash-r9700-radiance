//! Speculative acceptance, Aho-Corasick trigger-word scanner, parallel GBNF
//! vocabulary trie (Opt 4), and GBNF grammar state machine / mask engine.
#![allow(non_camel_case_types)]

pub mod accept;
pub mod gbnf;
pub mod gbnf_trie;
pub mod sampler;
pub mod word_scan;

pub use accept::{
    accept_cut_at_eog, accept_greedy, accept_tree, cactus_accept_prob, cactus_threshold,
    rad_rust_accept_greedy, rad_rust_accept_tree, CactusParams,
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
pub use sampler::{
    check_request, dry_delta_for_token, dry_on, force_close, host_argmax, host_dry, host_mask,
    host_min_p, host_ngram_ban, host_penalties, host_pick, host_softmax, host_temp, host_top_k,
    host_top_p, host_typical, host_xtc, init_greedy_stage, merge_logprob_rows, mtp_couple_binds,
    mtp_couple_state_valid, ngram_ban_on, penalties_on, rad_rust_sampler_build_ancestors,
    rad_rust_sampler_check_request, rad_rust_sampler_couple_bind, rad_rust_sampler_dry_gen_only,
    rad_rust_sampler_dry_on, rad_rust_sampler_dry_reset_on_think_close,
    rad_rust_sampler_dry_skip_constrained, rad_rust_sampler_dry_skip_think,
    rad_rust_sampler_force_close, rad_rust_sampler_init_greedy_stage,
    rad_rust_sampler_is_think_boundary_piece, rad_rust_sampler_logprobs_for,
    rad_rust_sampler_merge_logprob_rows, rad_rust_sampler_ngram_ban_on,
    rad_rust_sampler_penalties_on, rad_rust_sampler_raw_logit, rad_rust_sampler_resolve_triggers,
    rad_rust_sampler_rows_for, rad_rust_sampler_scan_run_flags, rad_rust_sampler_shard_mask,
    rad_rust_sampler_stage_row, rad_rust_sampler_suppress, rad_rust_sampler_think_freeze,
    rad_rust_sampler_think_soft_close_frac, is_think_boundary_piece,
    parse_think_soft_close_frac, raw_logit, resolve_triggers, rng_uniform, rows_for,
    scan_run_flags, shard_mask, splitmix64, suppress, think_freeze_tripped, uniform01, Candidate,
    CandidateSet, RadRustMtpCoupleDraw, RadRustMtpCoupleState, RadRustSampleParams,
    RadRustSamplerAdmitSpec, RadRustSamplerRunFlags, RadRustSamplerStageRowIn,
    RadRustSamplerStageRowOut, RadRustSamplerTrigger, RadRustTokenLogprobs, ThinkFreezeParams,
    K_DRY_MAX_BREAKERS, K_LP_K, RAD_MAX_LOGPROBS, RAD_MTP_COUPLE_MAX_RHEO_M,
    RAD_MTP_COUPLE_MAX_ROUNDS, RAD_RNG_PICK, RAD_RNG_XTC, RAD_SAMPLE_KEY_PICK, RAD_SAMPLE_KEY_XTC,
    RAD_SCHED_MAX_SPEC, RAD_SP_DRY, RAD_SP_GREEDY, RAD_SP_LOGPROBS, RAD_SP_MASK, RAD_SP_PENALTY,
    RAD_SP_XTC,
};
pub use word_scan::{
    rad_rust_word_scanner_build, rad_rust_word_scanner_empty, rad_rust_word_scanner_feed,
    rad_rust_word_scanner_free, rad_rust_word_scanner_max_len, rad_rust_word_scanner_new,
    WordScanner, WordScannerState, WORD_SCANNER_NPOS,
};
