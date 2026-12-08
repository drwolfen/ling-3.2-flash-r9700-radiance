/* torch_zip.cpp -- the zip directory and weights-only pickle machine, backed by rad-format. */
#include "torch_zip.h"
#include "format_rust_ffi.h"

namespace rad {
namespace {

struct ParsedCtx {
    const uint8_t*            base;
    std::vector<TorchTensor>* tensors;
};

void collect_parsed_tensor(void* ctx,
                           const uint8_t* name, size_t name_len,
                           uint32_t dtype,
                           const uint8_t* storage, size_t storage_len,
                           const int64_t* shape, size_t shape_len,
                           size_t data_off, uint64_t bytes) {
    auto* c = static_cast<ParsedCtx*>(ctx);
    TorchTensor tt;
    tt.name.assign(reinterpret_cast<const char*>(name), name_len);
    tt.dtype = dtype;
    tt.storage.assign(reinterpret_cast<const char*>(storage), storage_len);
    if (shape && shape_len) tt.shape.assign(shape, shape + shape_len);
    tt.data = c->base + data_off;
    tt.bytes = bytes;
    c->tensors->push_back(std::move(tt));
}

}  /* namespace */

TorchZipFile::~TorchZipFile() { close(); }

void TorchZipFile::close() {
    if (map_) rad_rust_torch_zip_close(reinterpret_cast<RadRustTorchZipFile*>(map_));
    map_ = nullptr;
    base_ = nullptr;
    bytes_ = 0;
    fd_ = -1;
    tensors_.clear();
}

int TorchZipFile::open(const std::string& path, std::string* why) {
    close();
    path_ = path;
    RadRustTorchZipFile* handle = nullptr;
    uint8_t wbuf[1024] = {0};
    const int32_t rc = rad_rust_torch_zip_open(path.c_str(), &handle, wbuf, sizeof wbuf);
    if (rc < 0) {
        if (why && wbuf[0]) *why = reinterpret_cast<const char*>(wbuf);
        close();
        return (int)rc;
    }
    map_ = reinterpret_cast<uint8_t*>(handle);
    const size_t n = rad_rust_torch_zip_tensor_count(handle);
    tensors_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        RadRustTorchTensor rt{};
        if (!rad_rust_torch_zip_tensor_get(handle, i, &rt)) continue;
        TorchTensor tt;
        tt.name.assign(reinterpret_cast<const char*>(rt.name), rt.name_len);
        tt.dtype = rt.dtype;
        tt.storage.assign(reinterpret_cast<const char*>(rt.storage), rt.storage_len);
        if (rt.shape && rt.shape_len) tt.shape.assign(rt.shape, rt.shape + rt.shape_len);
        tt.data = rt.data;
        tt.bytes = rt.bytes;
        tensors_.push_back(std::move(tt));
    }
    return RAD_OK;
}

int TorchZipFile::open_bytes(const uint8_t* data, uint64_t bytes, std::string* why) {
    close();
    path_ = "(memory)";
    base_ = data;
    bytes_ = bytes;
    ParsedCtx ctx{ data, &tensors_ };
    uint8_t wbuf[1024] = {0};
    const int32_t rc = rad_rust_torch_zip_parse_bytes(
        data, bytes, collect_parsed_tensor, &ctx, wbuf, sizeof wbuf);
    if (rc < 0) {
        if (why && wbuf[0]) *why = reinterpret_cast<const char*>(wbuf);
        close();
        return (int)rc;
    }
    return RAD_OK;
}

}  /* namespace rad */
