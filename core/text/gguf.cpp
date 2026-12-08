#include "text/gguf.h"
#include "rad_rust_ffi.h"

#include <cstring>
#include <mutex>

namespace rad {

/* ------------------------------------------------------------------ dtype geometry */
const GgufDtype* gguf_dtype(uint32_t t) {
    static std::vector<GgufDtype> table;
    static std::once_flag once;
    std::call_once(once, [] {
        const size_t n = rad_rust_gguf_dtype_count();
        table.resize(n);
        for (size_t i = 0; i < n; ++i) {
            int32_t blck = 0;
            size_t block_bytes = 0;
            const char* name = nullptr;
            if (rad_rust_gguf_dtype_cinfo((uint32_t)i, &blck, &block_bytes, &name)) {
                table[i] = GgufDtype{ (int)blck, block_bytes, name };
            } else {
                table[i] = GgufDtype{ 0, 0, nullptr };
            }
        }
    });
    if (t >= table.size() || table[t].blck == 0) return nullptr;
    return &table[t];
}

uint32_t gguf_to_rad_dtype(uint32_t t) {
    return rad_rust_gguf_to_rad_dtype(t);
}

/* ------------------------------------------------------------------ open */
GgufFile::~GgufFile() { close(); }

void GgufFile::close() {
    if (rust_) {
        rad_rust_gguf_close(rust_);
        rust_ = nullptr;
    }
    base_ = nullptr;
    kv_.clear();
    tensors_.clear();
    kv_index_.clear();
    tensor_index_.clear();
    file_bytes_ = 0;
    data_off_ = 0;
    version_ = 0;
    alignment_ = 32;
    path_.clear();
}

int GgufFile::open(const char* path) {
    close();
    path_ = path ? path : "";

    int32_t err = RAD_OK;
    rust_ = rad_rust_gguf_open(path_.c_str(), &err);
    if (!rust_) {
        RAD_ERR("gguf: open %s failed (status %d)", path_.c_str(), (int)err);
        return (int)err;
    }
    return populate_from_rust();
}

int GgufFile::open_memory(std::vector<uint8_t> bytes, const std::string& label,
                          bool require_tensor_alignment) {
    close();
    path_ = label;
    if (bytes.empty()) {
        RAD_ERR("gguf: %s is empty", path_.c_str());
        return RAD_E_IO;
    }
    int32_t err = RAD_OK;
    rust_ = rad_rust_gguf_open_bytes(bytes.data(), bytes.size(), path_.c_str(),
                                     require_tensor_alignment, &err);
    if (!rust_) {
        RAD_ERR("gguf: parse %s failed (status %d)", path_.c_str(), (int)err);
        return (int)err;
    }
    return populate_from_rust();
}

int GgufFile::populate_from_rust() {
    version_    = rad_rust_gguf_version(rust_);
    alignment_  = rad_rust_gguf_alignment(rust_);
    data_off_   = rad_rust_gguf_data_off(rust_);
    file_bytes_ = rad_rust_gguf_file_bytes(rust_);
    base_       = rad_rust_gguf_base(rust_);

    const size_t n_kv = rad_rust_gguf_kv_count(rust_);
    kv_.reserve(n_kv);
    for (size_t k = 0; k < n_kv; ++k) {
        const uint8_t* key_p = nullptr;
        size_t key_n = 0, i_n = 0, f_n = 0, s_n = 0;
        uint32_t type = 0;
        bool is_array = false;
        const int64_t* i_p = nullptr;
        const double* f_p = nullptr;
        if (!rad_rust_gguf_kv_at(rust_, k, &key_p, &key_n, &type, &is_array,
                                 &i_p, &i_n, &f_p, &f_n, &s_n)) {
            close();
            return RAD_E_FORMAT;
        }
        GgufKV e;
        e.key.assign(reinterpret_cast<const char*>(key_p), key_n);
        e.type = type;
        e.is_array = is_array;
        if (i_n > 0) e.i.assign(i_p, i_p + i_n);
        if (f_n > 0) e.f.assign(f_p, f_p + f_n);
        if (s_n > 0) {
            e.s.reserve(s_n);
            for (size_t si = 0; si < s_n; ++si) {
                const uint8_t* sp = nullptr;
                size_t sn = 0;
                rad_rust_gguf_kv_str_at(rust_, k, si, &sp, &sn);
                e.s.emplace_back(reinterpret_cast<const char*>(sp), sn);
            }
        }
        if (!kv_index_.count(e.key)) kv_index_[e.key] = kv_.size();
        kv_.push_back(std::move(e));
    }

    const size_t n_tensors = rad_rust_gguf_tensor_count(rust_);
    tensors_.reserve(n_tensors);
    for (size_t t = 0; t < n_tensors; ++t) {
        const uint8_t* name_p = nullptr;
        size_t name_n = 0;
        GgufTensor ti;
        if (!rad_rust_gguf_tensor_at(rust_, t, &name_p, &name_n, &ti.ggml_type,
                                     &ti.n_dims, ti.ne, &ti.offset, &ti.bytes)) {
            close();
            return RAD_E_FORMAT;
        }
        ti.name.assign(reinterpret_cast<const char*>(name_p), name_n);
        tensor_index_[ti.name] = tensors_.size();
        tensors_.push_back(std::move(ti));
    }

    RAD_DEBUG("gguf: %s v%u, %zu KVs, %zu tensors, data at +%llu, align %llu",
              path_.c_str(), version_, kv_.size(), tensors_.size(),
              (unsigned long long)data_off_, (unsigned long long)alignment_);
    return RAD_OK;
}

/* ------------------------------------------------------------------ lookup */
const GgufKV* GgufFile::find(std::string_view key) const {
    auto it = kv_index_.find(std::string(key));
    return it == kv_index_.end() ? nullptr : &kv_[it->second];
}

const GgufTensor* GgufFile::tensor(std::string_view name) const {
    auto it = tensor_index_.find(std::string(name));
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

bool GgufFile::get_i64(std::string_view key, int64_t* out) const {
    const GgufKV* e = find(key);
    if (!e || e->i.empty()) return false;
    *out = e->i[0];
    return true;
}

bool GgufFile::get_f64(std::string_view key, double* out) const {
    const GgufKV* e = find(key);
    if (!e || e->f.empty()) return false;
    *out = e->f[0];
    return true;
}

bool GgufFile::get_str(std::string_view key, std::string* out) const {
    const GgufKV* e = find(key);
    if (!e || e->s.empty()) return false;
    *out = e->s[0];
    return true;
}

bool GgufFile::get_strs(std::string_view key, std::vector<std::string>* out) const {
    const GgufKV* e = find(key);
    if (!e || e->type != GGUF_STR) return false;
    *out = e->s;
    return true;
}

bool GgufFile::get_i64s(std::string_view key, std::vector<int64_t>* out) const {
    const GgufKV* e = find(key);
    if (!e || e->i.empty()) return false;
    *out = e->i;
    return true;
}

bool GgufFile::get_f32s(std::string_view key, std::vector<float>* out) const {
    const GgufKV* e = find(key);
    if (!e || e->f.empty()) return false;
    out->assign(e->f.begin(), e->f.end());
    return true;
}

const void* GgufFile::tensor_data(const GgufTensor& t) const {
    if (!base_) return nullptr;
    if (t.offset > file_bytes_ - data_off_ || t.bytes > file_bytes_ - data_off_ - t.offset)
        return nullptr;
    return base_ + data_off_ + t.offset;
}

}  /* namespace rad */
