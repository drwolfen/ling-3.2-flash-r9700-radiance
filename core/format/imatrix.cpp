/* imatrix.cpp -- the two llama.cpp imatrix formats, backed by rad-format. */
#include "imatrix.h"
#include "format_rust_ffi.h"

namespace rad {
namespace {

void copy_floats(void* ctx, const float* ptr, size_t len) {
    auto* out = static_cast<std::vector<float>*>(ctx);
    out->assign(ptr, ptr + len);
}

RadRustImatrixFile* rust_handle(uint8_t* map) {
    return reinterpret_cast<RadRustImatrixFile*>(map);
}

}  /* namespace */

ImatrixFile::~ImatrixFile() { close(); }

void ImatrixFile::close() {
    if (map_) rad_rust_imatrix_close(rust_handle(map_));
    map_ = nullptr; map_bytes_ = 0; fd_ = -1;
    gguf_ = false;
    entries_.clear(); index_.clear(); owned_.clear();
    dataset_.clear(); path_.clear();
    chunk_count_ = chunk_size_ = 0;
}

int ImatrixFile::open(const std::string& path) {
    close();
    path_ = path;

    RadRustImatrixFile* handle = nullptr;
    uint8_t err[1024] = {0};
    const int32_t rc = rad_rust_imatrix_open(path.c_str(), &handle, err, sizeof err);
    if (rc < 0) {
        if (err[0]) RAD_ERR("%s", reinterpret_cast<const char*>(err));
        close();
        return (int)rc;
    }
    map_ = reinterpret_cast<uint8_t*>(handle);
    gguf_ = rad_rust_imatrix_is_gguf(handle);
    chunk_count_ = rad_rust_imatrix_chunk_count(handle);
    chunk_size_ = rad_rust_imatrix_chunk_size(handle);
    size_t ds_len = 0;
    const uint8_t* ds = rad_rust_imatrix_dataset(handle, &ds_len);
    if (ds && ds_len) dataset_.assign(reinterpret_cast<const char*>(ds), ds_len);

    const size_t n = rad_rust_imatrix_entry_count(handle);
    entries_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        RadRustImatrixEntry re{};
        if (!rad_rust_imatrix_entry_get(handle, i, &re)) continue;
        ImatrixEntry e;
        e.name.assign(reinterpret_cast<const char*>(re.name), re.name_len);
        e.sum2     = re.sum2;
        e.counts   = re.counts;
        e.cols     = re.cols;
        e.n_expert = re.n_expert;
        e.ncall    = re.ncall;
        index_.emplace(e.name, entries_.size());
        entries_.push_back(std::move(e));
    }

    if (!gguf_) {
        RAD_WARN("%s is the legacy imatrix format: it has no per-expert dimension, so every expert in "
                 "a layer will be weighted by the layer's aggregate activations. Re-collect with a "
                 "current llama.cpp for per-expert importance.", path.c_str());
    }
    RAD_INFO("imatrix %s: %s, %zu tensor(s)%s", path.c_str(), gguf_ ? "gguf" : "legacy",
             entries_.size(),
             chunk_count_ ? fmt(", %lld chunks of %lld", (long long)chunk_count_,
                                (long long)chunk_size_).c_str() : "");
    return RAD_OK;
}

/* ------------------------------------------------------------------ queries */
const ImatrixEntry* ImatrixFile::find(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &entries_[it->second];
}

bool ImatrixFile::importance(const std::string& name, int64_t expert,
                             std::vector<float>* out) const {
    const RadRustImatrixFile* h = rust_handle(map_);
    if (!h) return false;
    return rad_rust_imatrix_importance(
        h, reinterpret_cast<const uint8_t*>(name.data()), name.size(), expert,
        out ? copy_floats : nullptr, out);
}

bool ImatrixFile::importance_for(const std::string& weight, int64_t cols,
                                 std::vector<float>* out) const {
    const RadRustImatrixFile* h = rust_handle(map_);
    if (!h) return false;
    return rad_rust_imatrix_importance_for(
        h, reinterpret_cast<const uint8_t*>(weight.data()), weight.size(), cols,
        out ? copy_floats : nullptr, out);
}

double ImatrixFile::count(const std::string& name, int64_t expert) const {
    const RadRustImatrixFile* h = rust_handle(map_);
    if (!h) return 0.0;
    return rad_rust_imatrix_count(
        h, reinterpret_cast<const uint8_t*>(name.data()), name.size(), expert);
}

}  /* namespace rad */
