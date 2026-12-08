#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- encoding ------------------------------------------------------------------------------ */
void rad_rust_codes_row(const uint8_t* row, size_t row_bytes, uint32_t dtype, size_t n,
                        float* out);

/* ---- recipe -------------------------------------------------------------------------------- */
typedef void (*RadRustRecipeRuleCb)(void* ctx,
                                    const uint8_t* pattern, size_t pattern_len,
                                    const uint8_t* quantizer, size_t quantizer_len,
                                    const uint8_t* origin, size_t origin_len,
                                    const uint8_t* const* opt_keys, const size_t* opt_key_lens,
                                    const uint8_t* const* opt_vals, const size_t* opt_val_lens,
                                    size_t n_opts);
typedef void (*RadRustRecipeBytesCb)(void* ctx, const uint8_t* ptr, size_t len);

int32_t rad_rust_recipe_parse_text(const uint8_t* text, size_t text_len,
                                   const uint8_t* origin, size_t origin_len,
                                   RadRustRecipeRuleCb on_rule, void* ctx,
                                   uint8_t* err, size_t err_cap);
int32_t rad_rust_recipe_parse_flag(const uint8_t* spec, size_t spec_len,
                                   RadRustRecipeRuleCb on_rule, void* ctx,
                                   uint8_t* err, size_t err_cap);
void    rad_rust_recipe_options_text(const uint8_t* const* opt_keys, const size_t* opt_key_lens,
                                     const uint8_t* const* opt_vals, const size_t* opt_val_lens,
                                     size_t n_opts, RadRustRecipeBytesCb on_bytes, void* ctx);
void    rad_rust_recipe_format_text(const uint8_t* const* patterns, const size_t* pattern_lens,
                                    const uint8_t* const* quants, const size_t* quant_lens,
                                    const size_t* opt_counts,
                                    const uint8_t* const* opt_keys, const size_t* opt_key_lens,
                                    const uint8_t* const* opt_vals, const size_t* opt_val_lens,
                                    size_t n_rules, RadRustRecipeBytesCb on_bytes, void* ctx);

/* ---- tunecache ----------------------------------------------------------------------------- */
typedef struct RadRustTuneRow {
    const uint8_t* kernel;
    size_t         kernel_len;
    const uint8_t* plugin;
    size_t         plugin_len;
    const uint8_t* choice;
    size_t         choice_len;
    const uint8_t* geom;
    size_t         geom_len;
    double         us;
    const uint8_t* measured;
    size_t         measured_len;
} RadRustTuneRow;

typedef void (*RadRustTuneBytesCb)(void* ctx, const uint8_t* ptr, size_t len);
typedef void (*RadRustTuneChoicePairCb)(void* ctx, const uint8_t* key, size_t key_len, int64_t val);
typedef void (*RadRustTuneRowCb)(void* ctx, const RadRustTuneRow* row);

void    rad_rust_tunecache_rel_path(const uint8_t* machine, size_t machine_len,
                                    RadRustTuneBytesCb on_bytes, void* ctx);
void    rad_rust_tunecache_path_for(const uint8_t* home, size_t home_len,
                                    const uint8_t* machine, size_t machine_len,
                                    RadRustTuneBytesCb on_bytes, void* ctx);
size_t  rad_rust_tunecache_now_iso8601(uint8_t* out, size_t cap);
void    rad_rust_tunecache_canon_choice(const uint8_t* const* keys, const size_t* key_lens,
                                        const int64_t* vals, size_t n,
                                        RadRustTuneBytesCb on_bytes, void* ctx);
void    rad_rust_tunecache_parse_choice(const uint8_t* s, size_t s_len,
                                        RadRustTuneChoicePairCb on_pair, void* ctx);
int32_t rad_rust_tunecache_load(const uint8_t* home, size_t home_len,
                                const uint8_t* machine, size_t machine_len,
                                RadRustTuneRowCb on_row, void* ctx, size_t* out_bad,
                                uint8_t* err, size_t err_cap);
int32_t rad_rust_tunecache_save(const uint8_t* home, size_t home_len,
                                const uint8_t* machine, size_t machine_len,
                                const RadRustTuneRow* rows, size_t n_rows,
                                uint8_t* err, size_t err_cap);

/* ---- imatrix ------------------------------------------------------------------------------- */
typedef struct RadRustImatrixFile RadRustImatrixFile;
typedef struct RadRustImatrixEntry {
    const uint8_t* name;
    size_t         name_len;
    const float*   sum2;
    const float*   counts;
    int64_t        cols;
    int64_t        n_expert;
    int64_t        ncall;
} RadRustImatrixEntry;

typedef void (*RadRustImatrixFloatsCb)(void* ctx, const float* ptr, size_t len);

int32_t        rad_rust_imatrix_open(const char* path, RadRustImatrixFile** out,
                                     uint8_t* err, size_t err_cap);
void           rad_rust_imatrix_close(RadRustImatrixFile* im);
bool           rad_rust_imatrix_is_gguf(const RadRustImatrixFile* im);
int64_t        rad_rust_imatrix_chunk_count(const RadRustImatrixFile* im);
int64_t        rad_rust_imatrix_chunk_size(const RadRustImatrixFile* im);
const uint8_t* rad_rust_imatrix_dataset(const RadRustImatrixFile* im, size_t* out_len);
size_t         rad_rust_imatrix_entry_count(const RadRustImatrixFile* im);
bool           rad_rust_imatrix_entry_get(const RadRustImatrixFile* im, size_t idx,
                                          RadRustImatrixEntry* out);
bool           rad_rust_imatrix_importance(const RadRustImatrixFile* im, const uint8_t* name,
                                           size_t name_len, int64_t expert,
                                           RadRustImatrixFloatsCb on_floats, void* ctx);
bool           rad_rust_imatrix_importance_for(const RadRustImatrixFile* im, const uint8_t* weight,
                                               size_t weight_len, int64_t cols,
                                               RadRustImatrixFloatsCb on_floats, void* ctx);
double         rad_rust_imatrix_count(const RadRustImatrixFile* im, const uint8_t* name,
                                      size_t name_len, int64_t expert);

/* ---- safetensors --------------------------------------------------------------------------- */
typedef struct RadRustSafeTensorsFile RadRustSafeTensorsFile;
typedef struct RadRustFileRevision {
    uint64_t device;
    uint64_t inode;
    uint64_t bytes;
    int64_t  modified_seconds;
    int64_t  changed_seconds;
    int32_t  modified_nanoseconds;
    int32_t  changed_nanoseconds;
} RadRustFileRevision;

typedef struct RadRustStTensor {
    const uint8_t* name;
    size_t         name_len;
    uint32_t       dtype;
    uint32_t       _pad;
    const uint8_t* dtype_str;
    size_t         dtype_str_len;
    const int64_t* shape;
    size_t         shape_len;
    uint64_t       offset;
    uint64_t       bytes;
    const uint8_t* data;
} RadRustStTensor;

typedef void (*RadRustStIndexCb)(void* ctx, const uint8_t* key, size_t key_len,
                                 const uint8_t* val, size_t val_len);

int32_t        rad_rust_read_file_revision(const char* path, RadRustFileRevision* out);
int32_t        rad_rust_st_open_detail(const char* path, RadRustSafeTensorsFile** out,
                                       uint8_t* err, size_t err_cap);
int32_t        rad_rust_st_open_snapshot(const char* path, uint64_t max_bytes,
                                         const RadRustFileRevision* expected,
                                         RadRustSafeTensorsFile** out,
                                         RadRustFileRevision* out_rev,
                                         uint8_t* err, size_t err_cap);
void           rad_rust_st_close(RadRustSafeTensorsFile* st);
uint64_t       rad_rust_st_size_bytes(const RadRustSafeTensorsFile* st);
const uint8_t* rad_rust_st_metadata(const RadRustSafeTensorsFile* st, size_t* out_len);
size_t         rad_rust_st_tensor_count(const RadRustSafeTensorsFile* st);
bool           rad_rust_st_tensor_get(const RadRustSafeTensorsFile* st, size_t idx,
                                      RadRustStTensor* out);
int32_t        rad_rust_st_load_index(const char* path, RadRustStIndexCb on_entry, void* ctx,
                                      uint8_t* err, size_t err_cap);

/* ---- torch_zip ----------------------------------------------------------------------------- */
typedef struct RadRustTorchZipFile RadRustTorchZipFile;
typedef struct RadRustTorchTensor {
    const uint8_t* name;
    size_t         name_len;
    uint32_t       dtype;
    uint32_t       _pad;
    const uint8_t* storage;
    size_t         storage_len;
    const int64_t* shape;
    size_t         shape_len;
    const uint8_t* data;
    uint64_t       bytes;
} RadRustTorchTensor;

typedef void (*RadRustTorchParsedCb)(void* ctx,
                                     const uint8_t* name, size_t name_len,
                                     uint32_t dtype,
                                     const uint8_t* storage, size_t storage_len,
                                     const int64_t* shape, size_t shape_len,
                                     size_t data_off, uint64_t bytes);

int32_t rad_rust_torch_zip_open(const char* path, RadRustTorchZipFile** out,
                                uint8_t* why, size_t why_cap);
void    rad_rust_torch_zip_close(RadRustTorchZipFile* tz);
size_t  rad_rust_torch_zip_tensor_count(const RadRustTorchZipFile* tz);
bool    rad_rust_torch_zip_tensor_get(const RadRustTorchZipFile* tz, size_t idx,
                                      RadRustTorchTensor* out);
int32_t rad_rust_torch_zip_parse_bytes(const uint8_t* data, uint64_t bytes,
                                       RadRustTorchParsedCb on_tensor, void* ctx,
                                       uint8_t* why, size_t why_cap);

/* ---- radfile ------------------------------------------------------------------------------- */
typedef struct RadRustRadFileReader RadRustRadFileReader;
typedef struct RadRustExpertGroup {
    int32_t  layer;
    int32_t  n_expert;
    int32_t  n_slot;
    int32_t  _pad;
    int64_t  first_index;
    uint64_t base;
    uint64_t stride;
    uint64_t unit_bytes;
    uint64_t slot_off[8];
    uint64_t slot_bytes[8];
} RadRustExpertGroup;

typedef void (*RadRustKeepRangeCb)(void* ctx, int64_t off, int64_t len);

bool           rad_rust_rad_blob_range(const uint8_t* base, int64_t size, const void* p, int64_t n,
                                       int64_t* out_off, int64_t* out_len);
void           rad_rust_rad_keep_complement(int64_t tables, int64_t size,
                                            const int64_t* keep_offs, const int64_t* keep_lens,
                                            size_t n_keep, RadRustKeepRangeCb on_range, void* ctx);
int32_t        rad_rust_radfile_open(const char* path, RadRustRadFileReader** out,
                                     uint8_t* err, size_t err_cap);
void           rad_rust_radfile_close(RadRustRadFileReader* rf);
const uint8_t* rad_rust_radfile_base(const RadRustRadFileReader* rf);
int64_t        rad_rust_radfile_size(const RadRustRadFileReader* rf);
int32_t        rad_rust_radfile_fd(const RadRustRadFileReader* rf);
size_t         rad_rust_radfile_group_count(const RadRustRadFileReader* rf);
bool           rad_rust_radfile_group_get(const RadRustRadFileReader* rf, size_t idx,
                                          RadRustExpertGroup* out);
int64_t        rad_rust_radfile_keep_cached(RadRustRadFileReader* rf, const void* p, int64_t n);
void           rad_rust_radfile_drop_blob_cache(const RadRustRadFileReader* rf);
void           rad_rust_radfile_drop_range(const RadRustRadFileReader* rf, int64_t off,
                                           int64_t bytes);
bool           rad_rust_radfile_get_i(const RadRustRadFileReader* rf, const char* key,
                                      int64_t* out);
bool           rad_rust_radfile_get_f(const RadRustRadFileReader* rf, const char* key,
                                      double* out);
const char*    rad_rust_radfile_get_s(const RadRustRadFileReader* rf, const char* key);

#ifdef __cplusplus
}
#endif
