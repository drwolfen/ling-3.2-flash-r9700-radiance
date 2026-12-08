/* safetensors.cpp -- zero-copy safetensors reader and index loader, backed by rad-format. */
#include "safetensors.h"
#include "format_rust_ffi.h"

namespace rad {
namespace {

RadRustSafeTensorsFile* rust_handle(uint8_t* map) {
    return reinterpret_cast<RadRustSafeTensorsFile*>(map);
}

void collect_index_entry(void* ctx, const uint8_t* k, size_t kl, const uint8_t* v, size_t vl) {
    auto* out = static_cast<std::unordered_map<std::string, std::string>*>(ctx);
    out->emplace(std::string(reinterpret_cast<const char*>(k), kl),
                 std::string(reinterpret_cast<const char*>(v), vl));
}

}  /* namespace */

int read_file_revision(const std::string& path, FileRevision* revision) {
    if (!revision) return RAD_E_INVAL;
    RadRustFileRevision r{};
    const int32_t rc = rad_rust_read_file_revision(path.c_str(), &r);
    if (rc != RAD_OK) return (int)rc;
    revision->device = r.device;
    revision->inode = r.inode;
    revision->bytes = r.bytes;
    revision->modified_seconds = r.modified_seconds;
    revision->changed_seconds = r.changed_seconds;
    revision->modified_nanoseconds = r.modified_nanoseconds;
    revision->changed_nanoseconds = r.changed_nanoseconds;
    return RAD_OK;
}

SafeTensorsFile::~SafeTensorsFile() { close(); }

void SafeTensorsFile::close() {
    if (map_) rad_rust_st_close(rust_handle(map_));
    map_ = nullptr; map_bytes_ = 0; fd_ = -1;
    snapshot_revision_ = {};
    tensors_.clear(); index_.clear(); metadata_.clear(); path_.clear();
}

int SafeTensorsFile::open(const std::string& path) {
    return open_file(path, nullptr);
}

int SafeTensorsFile::open_snapshot(const std::string& path, uint64_t max_bytes,
                                    const FileRevision* expected) {
    return open_file(path, &max_bytes, expected);
}

int SafeTensorsFile::open_file(const std::string& path, const uint64_t* snapshot_limit,
                                const FileRevision* expected) {
    close();
    path_ = path;

    RadRustSafeTensorsFile* handle = nullptr;
    uint8_t err[1024] = {0};
    int32_t rc = RAD_OK;
    RadRustFileRevision snap_rev{};
    if (snapshot_limit) {
        RadRustFileRevision exp{};
        if (expected) {
            exp.device = expected->device;
            exp.inode = expected->inode;
            exp.bytes = expected->bytes;
            exp.modified_seconds = expected->modified_seconds;
            exp.changed_seconds = expected->changed_seconds;
            exp.modified_nanoseconds = expected->modified_nanoseconds;
            exp.changed_nanoseconds = expected->changed_nanoseconds;
        }
        rc = rad_rust_st_open_snapshot(path.c_str(), *snapshot_limit,
                                       expected ? &exp : nullptr,
                                       &handle, &snap_rev, err, sizeof err);
    } else {
        rc = rad_rust_st_open_detail(path.c_str(), &handle, err, sizeof err);
    }
    if (rc < 0) {
        if (err[0]) RAD_ERR("%s", reinterpret_cast<const char*>(err));
        close();
        return (int)rc;
    }

    map_ = reinterpret_cast<uint8_t*>(handle);
    map_bytes_ = rad_rust_st_size_bytes(handle);
    if (snapshot_limit) {
        snapshot_revision_.device = snap_rev.device;
        snapshot_revision_.inode = snap_rev.inode;
        snapshot_revision_.bytes = snap_rev.bytes;
        snapshot_revision_.modified_seconds = snap_rev.modified_seconds;
        snapshot_revision_.changed_seconds = snap_rev.changed_seconds;
        snapshot_revision_.modified_nanoseconds = snap_rev.modified_nanoseconds;
        snapshot_revision_.changed_nanoseconds = snap_rev.changed_nanoseconds;
    }

    size_t meta_len = 0;
    const uint8_t* meta = rad_rust_st_metadata(handle, &meta_len);
    if (meta && meta_len) metadata_.assign(reinterpret_cast<const char*>(meta), meta_len);

    const size_t n = rad_rust_st_tensor_count(handle);
    tensors_.reserve(n);
    index_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        RadRustStTensor rt{};
        if (!rad_rust_st_tensor_get(handle, i, &rt)) continue;
        StTensor t;
        t.name.assign(reinterpret_cast<const char*>(rt.name), rt.name_len);
        t.dtype = rt.dtype;
        t.dtype_str.assign(reinterpret_cast<const char*>(rt.dtype_str), rt.dtype_str_len);
        if (rt.shape && rt.shape_len) t.shape.assign(rt.shape, rt.shape + rt.shape_len);
        t.offset = rt.offset;
        t.bytes = rt.bytes;
        t.data = rt.data;
        index_.emplace(t.name, tensors_.size());
        tensors_.push_back(std::move(t));
    }

    RAD_DEBUG("%s: %zu tensor(s), %s of data", path.c_str(), tensors_.size(),
              humanb((int64_t)map_bytes_).c_str());
    return RAD_OK;
}

const StTensor* SafeTensorsFile::find(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

int st_load_index(const std::string& path, std::unordered_map<std::string, std::string>* out) {
    if (!out) return RAD_E_INVAL;
    out->clear();
    uint8_t err[1024] = {0};
    const int32_t rc = rad_rust_st_load_index(path.c_str(), collect_index_entry, out,
                                              err, sizeof err);
    if (rc != RAD_OK) {
        if (rc != RAD_E_NOTFOUND && err[0]) RAD_ERR("%s", reinterpret_cast<const char*>(err));
        return (int)rc;
    }
    RAD_DEBUG("%s: %zu tensor(s) across the shards", path.c_str(), out->size());
    return RAD_OK;
}

}  /* namespace rad */
