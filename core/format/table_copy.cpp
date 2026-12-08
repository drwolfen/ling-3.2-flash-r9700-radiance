/* table_copy.cpp -- see table_copy.h. */
#include "table_copy.h"

#include "../rad_internal.h"
#include "rad_rust_ffi.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace rad {

int table_copy_check(const uint8_t* src, int64_t n, const uint8_t* buf, std::string* why) {
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    char wbuf[512] = "";
    const int32_t rc = rad_rust_table_copy_check(src, n, buf, wbuf, sizeof wbuf);
    if (rc != RAD_OK && wbuf[0]) *why = wbuf;
    return (int)rc;
}

int table_copy_fill(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    uint8_t* buf, std::string* why) {
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    char wbuf[512] = "";
    const int32_t rc = rad_rust_table_copy_fill(file.path(), file.fd(), src, n, foff, buf,
                                                wbuf, sizeof wbuf);
    if (rc != RAD_OK && wbuf[0]) *why = wbuf;
    return (int)rc;
}

int table_copy_make(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    TableCopy* out, std::string* why) {
    if (!out || !why || !src || n <= 0) return RAD_E_INVAL;
    *out = TableCopy{};
    RadRustTableCopy rc_out{};
    char wbuf[512] = "";
    const int32_t rc = rad_rust_table_copy_make(file.path(), file.fd(), src, n, foff, &rc_out,
                                                wbuf, sizeof wbuf);
    if (rc == RAD_OK) {
        out->base = rc_out.base;
        out->bytes = rc_out.bytes;
    } else if (wbuf[0]) {
        *why = wbuf;
    }
    return (int)rc;
}

int table_file_open(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    const std::string& path, TableCopy* out, bool* filled, std::string* why) {
    if (!out || !filled || !why || !src || n <= 0 || path.empty()) return RAD_E_INVAL;
    *out = TableCopy{};
    *filled = false;
    RadRustTableCopy rc_out{};
    bool f = false;
    char wbuf[512] = "";
    const int32_t rc = rad_rust_table_file_open(file.path(), file.fd(), src, n, foff,
                                                path.c_str(), &rc_out, &f, wbuf, sizeof wbuf);
    if (rc == RAD_OK) {
        out->base = rc_out.base;
        out->bytes = rc_out.bytes;
        *filled = f;
    } else if (wbuf[0]) {
        *why = wbuf;
    }
    return (int)rc;
}

void table_copy_free(TableCopy* c) {
    if (!c || !c->base) return;
    RadRustTableCopy rc{ c->base, c->bytes };
    rad_rust_table_copy_free(&rc);
    *c = TableCopy{};
}

}  /* namespace rad */
