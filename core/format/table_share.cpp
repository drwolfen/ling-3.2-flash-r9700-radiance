/* table_share.cpp -- see table_share.h. */
#include "table_share.h"

#include "../rad_internal.h"
#include "rad_rust_ffi.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace {


std::string file_path(const std::string& dir, const std::string& id) {
    const bool slash = !dir.empty() && dir.back() == '/';
    return dir + (slash ? "" : "/") + "ngram-" + id + ".tab";
}


}  /* namespace */

int64_t table_share_file_bytes(int64_t n) {
    return rad_rust_table_share_file_bytes(n);
}

std::string table_share_id(const std::string& container_path, int64_t foff, int64_t n) {
    char buf[64] = "";
    const int32_t got = rad_rust_table_share_id(container_path.c_str(), foff, n, buf, sizeof buf);
    if (got <= 0) return std::string();
    return std::string(buf, (size_t)got);
}

int table_share_open(const std::string& dir, const std::string& id, int64_t n, TableShare* out,
                     std::string* why) {
    if (!out || !why || dir.empty() || id.empty() || n <= 0) return RAD_E_INVAL;
    *out = TableShare{};
    out->path = file_path(dir, id);
    out->lock_path = out->path + ".lock";
    RadRustTableShare* rs = nullptr;
    char wbuf[512] = "";
    const int32_t rc = rad_rust_table_share_open(dir.c_str(), id.c_str(), n, &rs, wbuf, sizeof wbuf);
    if (rc != RAD_OK) {
        if (wbuf[0]) *why = wbuf;
        *out = TableShare{};
        return (int)rc;
    }
    out->rust_ = rs;
    out->fd = rad_rust_table_share_fd(rs);
    out->ready = rad_rust_table_share_ready(rs);
    out->filler = rad_rust_table_share_filler(rs);
    return RAD_OK;
}

int table_share_mark_ready(TableShare* s, int64_t n, const std::string& id, std::string* why) {
    if (!s || !why || !s->rust_ || s->fd < 0 || !s->filler) return RAD_E_INVAL;
    char wbuf[512] = "";
    const int32_t rc = rad_rust_table_share_mark_ready(s->rust_, n, id.c_str(), wbuf, sizeof wbuf);
    if (rc != RAD_OK) {
        if (wbuf[0]) *why = wbuf;
        return (int)rc;
    }
    s->ready = rad_rust_table_share_ready(s->rust_);
    return RAD_OK;
}

void table_share_close(TableShare* s) {
    if (!s) return;
    if (s->rust_) rad_rust_table_share_close(s->rust_);
    *s = TableShare{};
}

bool table_share_is_ready(const std::string& dir, const std::string& id, int64_t n) {
    if (dir.empty() || id.empty() || n <= 0) return false;
    return rad_rust_table_share_is_ready(dir.c_str(), id.c_str(), n);
}

}  /* namespace rad */
