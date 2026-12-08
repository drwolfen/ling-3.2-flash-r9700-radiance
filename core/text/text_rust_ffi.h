#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* rad-text: grapheme */
size_t rad_rust_grapheme_end(const uint32_t* cps, size_t n, size_t i);

/* rad-text: gguf */
typedef struct RadRustGgufFile RadRustGgufFile;

size_t          rad_rust_gguf_dtype_count(void);
bool            rad_rust_gguf_dtype_cinfo(uint32_t ggml_type, int32_t* out_blck,
                                          size_t* out_block_bytes, const char** out_name);

RadRustGgufFile* rad_rust_gguf_open(const char* path, int32_t* out_err);
RadRustGgufFile* rad_rust_gguf_open_bytes(const uint8_t* bytes, size_t len, const char* label,
                                          bool require_tensor_alignment, int32_t* out_err);
void             rad_rust_gguf_close(RadRustGgufFile* g);
uint32_t         rad_rust_gguf_version(const RadRustGgufFile* g);
uint64_t         rad_rust_gguf_alignment(const RadRustGgufFile* g);
uint64_t         rad_rust_gguf_data_off(const RadRustGgufFile* g);
uint64_t         rad_rust_gguf_file_bytes(const RadRustGgufFile* g);
const uint8_t*   rad_rust_gguf_base(const RadRustGgufFile* g);
size_t           rad_rust_gguf_kv_count(const RadRustGgufFile* g);
size_t           rad_rust_gguf_tensor_count(const RadRustGgufFile* g);
bool             rad_rust_gguf_kv_at(const RadRustGgufFile* g, size_t idx,
                                     const uint8_t** out_key, size_t* out_key_len,
                                     uint32_t* out_type, bool* out_is_array,
                                     const int64_t** out_i, size_t* out_i_len,
                                     const double** out_f, size_t* out_f_len,
                                     size_t* out_s_len);
bool             rad_rust_gguf_kv_str_at(const RadRustGgufFile* g, size_t kv_idx, size_t str_idx,
                                         const uint8_t** out_ptr, size_t* out_len);
bool             rad_rust_gguf_tensor_at(const RadRustGgufFile* g, size_t idx,
                                         const uint8_t** out_name, size_t* out_name_len,
                                         uint32_t* out_type, uint32_t* out_n_dims,
                                         int64_t* out_ne, uint64_t* out_offset,
                                         uint64_t* out_bytes);

/* rad-text: tokenizer_regex */
typedef struct RadRustTokRegex RadRustTokRegex;

typedef struct RadRustTokSpan {
    uint32_t begin;
    uint32_t end;
} RadRustTokSpan;

typedef struct RadRustTokGcRun {
    uint32_t first;
    uint32_t gc;
} RadRustTokGcRun;

typedef struct RadRustTokCpRange {
    uint32_t first;
    uint32_t last;
} RadRustTokCpRange;

typedef struct RadRustTokScript {
    const char*              name;
    const RadRustTokCpRange* ranges;
    size_t                   n;
} RadRustTokScript;

typedef struct RadRustTokUcdRef {
    const RadRustTokGcRun*   gc_runs;
    size_t                   gc_runs_n;
    const RadRustTokCpRange* white_space;
    size_t                   white_space_n;
    const RadRustTokCpRange* digit;
    size_t                   digit_n;
    const RadRustTokCpRange* word;
    size_t                   word_n;
    const RadRustTokCpRange* word_class;
    size_t                   word_class_n;
    const RadRustTokScript*  scripts;
    size_t                   scripts_n;
    const uint32_t*          case_orbits;
    size_t                   case_orbits_n;
    const uint32_t*          case_multi;
    size_t                   case_multi_n;
} RadRustTokUcdRef;

typedef void (*RadRustBytesCb)(void* ctx, const uint8_t* ptr, size_t len);
typedef void (*RadRustSpansCb)(void* ctx, const RadRustTokSpan* ptr, size_t len);

int32_t rad_rust_tok_regex_compile(const RadRustTokUcdRef* ucd, const uint8_t* pat, size_t pat_len,
                                   RadRustTokRegex** out, RadRustBytesCb err_cb, void* err_ctx);
void    rad_rust_tok_regex_free(RadRustTokRegex* re);
size_t  rad_rust_tok_regex_n_states(const RadRustTokRegex* re);
size_t  rad_rust_tok_regex_n_classes(const RadRustTokRegex* re);
int64_t rad_rust_tok_regex_match_at(const RadRustTokRegex* re, const uint8_t* text, size_t len,
                                    size_t pos);
void    rad_rust_tok_regex_find_iter(const RadRustTokRegex* re, const uint8_t* text, size_t len,
                                     RadRustSpansCb cb, void* ctx);
void    rad_rust_tok_split(const RadRustTokRegex* re, const uint8_t* text, size_t len,
                           int32_t behavior, bool invert, RadRustSpansCb cb, void* ctx);
void    rad_rust_tok_split_matches(size_t text_len, const RadRustTokSpan* matches,
                                   size_t n_matches, int32_t behavior, bool invert,
                                   RadRustSpansCb cb, void* ctx);
void    rad_rust_tok_replace(const RadRustTokRegex* re, const uint8_t* text, size_t text_len,
                             const uint8_t* content, size_t content_len, RadRustBytesCb cb,
                             void* ctx);
void    rad_rust_tok_replace_matches(const uint8_t* text, size_t text_len,
                                     const RadRustTokSpan* matches, size_t n_matches,
                                     const uint8_t* content, size_t content_len,
                                     RadRustBytesCb cb, void* ctx);
bool    rad_rust_utf8_is_canonical(const uint8_t* s, size_t len);
void    rad_rust_utf8_canonicalize(const uint8_t* s, size_t len, RadRustBytesCb cb, void* ctx);

/* rad-text: chatparse */
typedef struct RadRustReplyFormat RadRustReplyFormat;
typedef struct RadRustReplyParser RadRustReplyParser;
typedef struct RadRustReplyStream RadRustReplyStream;

typedef struct RadRustStr {
    const uint8_t* ptr;
    size_t         len;
} RadRustStr;

typedef struct RadRustChatFormat {
    RadRustStr        reasoning_open;
    RadRustStr        reasoning_close;
    const RadRustStr* reasoning_breaks;
    size_t            reasoning_breaks_n;
    uint32_t          reasoning_in_prompt;
    bool              reasoning_anywhere;
    RadRustStr        content_open;
    RadRustStr        content_close;
    RadRustStr        message_open;

    RadRustStr section_open;
    RadRustStr section_close;
    RadRustStr call_separator;
    RadRustStr call_open;
    RadRustStr call_close;
    RadRustStr name_prefix;
    RadRustStr name_suffix;
    RadRustStr call_end;

    uint32_t   args_form;
    RadRustStr object_string_open;
    RadRustStr object_string_close;
    bool       object_bare_keys;
    RadRustStr object_args_key;

    RadRustStr arg_prefix;
    RadRustStr arg_name_suffix;
    RadRustStr arg_value_prefix;
    RadRustStr arg_json_value_prefix;
    RadRustStr arg_value_suffix;

    uint32_t string_value;
    uint32_t other_value;
    bool     value_newlines;
} RadRustChatFormat;

typedef struct RadRustChatParam {
    RadRustStr name;
    bool       typed;
} RadRustChatParam;

typedef struct RadRustChatTool {
    RadRustStr              name;
    const RadRustChatParam* params;
    size_t                  params_n;
    const RadRustStr*       arms;
    size_t                  arms_n;
    bool                    has_props;
    bool                    has_required;
} RadRustChatTool;

typedef bool (*RadRustJsonAcceptFn)(const uint8_t* ptr, size_t len);
typedef void (*RadRustReplyEventCb)(void* ctx, uint8_t kind, uint32_t call,
                                    const uint8_t* ptr, size_t len);

typedef struct RadRustReplyOptions {
    RadRustStr             generation_prompt;
    bool                   extract_reasoning;
    bool                   want_calls;
    bool                   parallel_tool_calls;
    bool                   response_format;
    const RadRustStr*      terminators;
    size_t                 terminators_n;
    const RadRustChatTool* tools;
    size_t                 tools_n;
    RadRustJsonAcceptFn    json_accept;
} RadRustReplyOptions;

typedef struct RadRustReplyHeld {
    size_t delimiter;
    size_t space;
    size_t structure;
} RadRustReplyHeld;

typedef struct RadRustReasoningMarkers {
    RadRustStr open;
    RadRustStr close;
    RadRustStr frame;
    bool       starts_open;
} RadRustReasoningMarkers;

RadRustReplyFormat* rad_rust_reply_format_compile(const RadRustChatFormat* f);
void                rad_rust_reply_format_free(RadRustReplyFormat* f);

int32_t                 rad_rust_reply_parser_create(const RadRustReplyFormat* fmt,
                                                     const RadRustReplyOptions* opt,
                                                     RadRustReplyParser** out,
                                                     RadRustBytesCb err_cb, void* err_ctx);
void                    rad_rust_reply_parser_free(RadRustReplyParser* p);
size_t                  rad_rust_reply_parser_hold_bound(const RadRustReplyParser* p);
RadRustReasoningMarkers rad_rust_reply_parser_reasoning(const RadRustReplyParser* p);

RadRustReplyStream* rad_rust_reply_stream_open(const RadRustReplyParser* p);
void                rad_rust_reply_stream_free(RadRustReplyStream* s);
void                rad_rust_reply_stream_feed(RadRustReplyStream* s, const uint8_t* bytes,
                                               size_t len, RadRustReplyEventCb cb, void* ctx);
void                rad_rust_reply_stream_finish(RadRustReplyStream* s, RadRustReplyEventCb cb,
                                                 void* ctx);
bool                rad_rust_reply_stream_strict(const RadRustReplyStream* s);
size_t              rad_rust_reply_stream_reread(const RadRustReplyStream* s);
RadRustReplyHeld    rad_rust_reply_stream_held(const RadRustReplyStream* s);
void                rad_rust_reply_stream_content_with_open_call(const RadRustReplyStream* s,
                                                                 const uint8_t* reply,
                                                                 size_t reply_len,
                                                                 RadRustBytesCb cb, void* ctx);
RadRustStr          rad_rust_reply_stream_message_content(const RadRustReplyStream* s);
RadRustStr          rad_rust_reply_stream_message_reasoning(const RadRustReplyStream* s);
size_t              rad_rust_reply_stream_call_count(const RadRustReplyStream* s);
bool                rad_rust_reply_stream_call_at(const RadRustReplyStream* s, size_t idx,
                                                  RadRustStr* out_name, RadRustStr* out_args,
                                                  bool* out_closed, size_t* out_at,
                                                  size_t* out_content_at,
                                                  RadRustStr* out_content_held);

#ifdef __cplusplus
}
#endif
