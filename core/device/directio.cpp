/* directio.cpp -- see directio.h for why the page cache is not wanted here. */
#include "directio.h"
#include "../rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace rad {

DirectFile::~DirectFile() { close(); }


bool DirectFile::is_open() const { return rust_ != nullptr; }
bool DirectFile::direct() const  { return rust_ && rad_rust_dio_direct(rust_) != 0; }
int  DirectFile::fd() const      { return rust_ ? (int)rad_rust_dio_fd(rust_) : -1; }

int DirectFile::open(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
    close();
    int32_t err = RAD_OK;
    rust_ = rad_rust_dio_open(path, flags, &err);
    if (!rust_) {
        const int saved = errno;
        if (err == RAD_E_IO) {
            if ((flags & RAD_DIO_ALLOW_BUFFERED) == 0 && (flags & RAD_DIO_BUFFERED) == 0 &&
                (saved == EINVAL || saved == ENOTSUP || saved == EOPNOTSUPP)) {
                RAD_ERR("directio: cannot open %s with O_DIRECT: %s. The tier directory must be on a "
                        "filesystem that supports it.", path, std::strerror(saved));
            } else {
                RAD_ERR("directio: cannot open %s: %s", path, std::strerror(saved));
            }
        }
        errno = saved;
        return (int)err;
    }
    if ((flags & RAD_DIO_BUFFERED) == 0 && (flags & RAD_DIO_ALLOW_BUFFERED) != 0 && !direct()) {
        RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Reads will go "
                 "through the page cache, which is a second copy of every byte and evicts "
                 "the weight pool's own pages.", path);
    }
    return RAD_OK;
}

int DirectFile::open_named(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
    close();
    int32_t err = RAD_OK;
    rust_ = rad_rust_dio_open_named(path, flags, &err);
    if (!rust_) {
        const int saved = errno;
        if (saved != EEXIST) {
            if ((flags & RAD_DIO_ALLOW_BUFFERED) == 0 && (flags & RAD_DIO_BUFFERED) == 0 &&
                (saved == EINVAL || saved == ENOTSUP || saved == EOPNOTSUPP)) {
                RAD_ERR("directio: cannot create %s with O_DIRECT: %s. The checkpoint directory must "
                        "be on a filesystem that supports it.", path, std::strerror(saved));
            } else {
                RAD_ERR("directio: cannot create %s: %s", path, std::strerror(saved));
            }
        }
        errno = saved;
        return (int)err;
    }
    if ((flags & RAD_DIO_BUFFERED) == 0 && (flags & RAD_DIO_ALLOW_BUFFERED) != 0 && !direct()) {
        RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Checkpoint I/O "
                 "will go through the page cache.", path);
    }
    return RAD_OK;
}

void DirectFile::close() {
    if (rust_) {
        rad_rust_dio_close(rust_);
        rust_ = nullptr;
    }
}

int64_t DirectFile::size() const {
    return rust_ ? rad_rust_dio_size(rust_) : -1;
}

int DirectFile::bounce_ready() { return RAD_OK; }

int DirectFile::read_at(void* dst, int64_t off, int64_t bytes) {
    return rust_ ? (int)rad_rust_dio_read_at(rust_, dst, off, bytes) : RAD_E_STATE;
}

int DirectFile::read_covering(void* dst, int64_t off, int64_t bytes, int64_t need) {
    return rust_ ? (int)rad_rust_dio_read_covering(rust_, dst, off, bytes, need) : RAD_E_STATE;
}

int DirectFile::write_at(const void* src, int64_t off, int64_t bytes) {
    return rust_ ? (int)rad_rust_dio_write_at(rust_, src, off, bytes) : RAD_E_STATE;
}


}  /* namespace rad */
