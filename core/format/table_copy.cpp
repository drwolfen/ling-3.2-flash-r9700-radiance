/* table_copy.cpp -- see table_copy.h. */
#include "table_copy.h"

#include "../rad_internal.h"
#ifdef RAD_WITH_RUST
#include "rad_rust_ffi.h"
#endif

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
#ifdef RAD_WITH_RUST
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    char wbuf[512] = "";
    const int32_t rc = rad_rust_table_copy_check(src, n, buf, wbuf, sizeof wbuf);
    if (rc != RAD_OK && wbuf[0]) *why = wbuf;
    return (int)rc;
#else
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    const int64_t probe = std::min<int64_t>(n, 4096);
    bool same = std::memcmp(buf, src, (size_t)probe) == 0 &&
                std::memcmp(buf + n - probe, src + n - probe, (size_t)probe) == 0;
    for (int64_t o = 0; same && o + 4096 <= n; o += std::max<int64_t>(n / 64, 4096))
        same = std::memcmp(buf + o, src + o, 4096) == 0;
    if (!same) {
        *why = "the copy does not match the container's mapping";
        return RAD_E_IO;
    }
    return RAD_OK;
#endif
}

int table_copy_fill(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    uint8_t* buf, std::string* why) {
#ifdef RAD_WITH_RUST
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    char wbuf[512] = "";
    const int32_t rc = rad_rust_table_copy_fill(file.path(), file.fd(), src, n, foff, buf,
                                                wbuf, sizeof wbuf);
    if (rc != RAD_OK && wbuf[0]) *why = wbuf;
    return (int)rc;
#else
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    const int64_t huge = (int64_t)2 << 20;

    /* One reader per hardware thread up to 24 (16 when RADIANCE_PLE_NUMA_THP=0), each reading
     * its own contiguous span in 64 MiB pieces. */
    static const bool thp_opt = [] {
        const char* e = std::getenv("RADIANCE_PLE_NUMA_THP");
        return !e || std::strcmp(e, "0") != 0;
    }();
    const unsigned max_nt = (thp_opt && n >= ((int64_t)1 << 30)) ? 24u : 16u;
    const int nt = (int)std::max(1u, std::min(max_nt, std::thread::hardware_concurrency()));
    const int64_t piece = (int64_t)64 << 20;
    const int64_t span = ((n + nt - 1) / nt + huge - 1) & ~(huge - 1);
    std::atomic<int> err{RAD_OK};
    std::vector<std::thread> rd;
    for (int i = 0; i < nt; ++i) {
        const int64_t lo = (int64_t)i * span, hi = std::min(n, lo + span);
        if (lo >= hi) break;
        rd.emplace_back([&, lo, hi] {
            for (int64_t o = lo; o < hi && err.load() == RAD_OK; o += piece) {
                const int64_t b = std::min(piece, hi - o);
                const int rc = file.read_at(buf + o, b, foff + o);
                if (rc < 0) { err.store(rc); return; }
                file.drop_range(foff + o, b);
            }
        });
    }
    for (std::thread& t : rd) t.join();

    if (err.load() != RAD_OK) {
        *why = fmt("reading the container failed (%s)", rad_strerror(err.load()));
        return RAD_E_IO;
    }
    return table_copy_check(src, n, buf, why);
#endif
}

int table_copy_make(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    TableCopy* out, std::string* why) {
#ifdef RAD_WITH_RUST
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
#else
    if (!out || !why || !src || n <= 0) return RAD_E_INVAL;
    *out = TableCopy{};
    const size_t huge = (size_t)2 << 20;
    const size_t sz = ((size_t)n + huge - 1) & ~(huge - 1);
    static const bool thp_opt = [] {
        const char* e = std::getenv("RADIANCE_PLE_NUMA_THP");
        return !e || std::strcmp(e, "0") != 0;
    }();
    void* m = nullptr;
    if (thp_opt) {
        void* raw = ::mmap(nullptr, sz + huge, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) {
            *why = fmt("mmap of %s: %s", humanb((int64_t)sz).c_str(), std::strerror(errno));
            return RAD_E_NOMEM;
        }
        const uintptr_t lo = (uintptr_t)raw;
        const uintptr_t at = (lo + huge - 1) & ~(huge - 1);
        if (at > lo) ::munmap(raw, at - lo);
        if (lo + huge > at) ::munmap((void*)(at + sz), lo + huge - at);
        m = (void*)at;
        int node = 0;
        if (const char* e = std::getenv("RADIANCE_PINNED_NUMA_NODE"); e && *e) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (*end == '\0' && v >= 0 && v < 1024) node = (int)v;
        }
        constexpr int kMaxNodes = 1024;
        constexpr int kBits = 8 * (int)sizeof(unsigned long);
        unsigned long mask[kMaxNodes / kBits] = {};
        mask[node / kBits] |= 1ul << (node % kBits);
        constexpr int kMpolPreferred = 1, kMpolBind = 2, kMpolStaticNodes = 1 << 15;
        if (::syscall(SYS_mbind, m, (unsigned long)sz, kMpolBind | kMpolStaticNodes, mask,
                      (unsigned long)kMaxNodes + 1, 0u) != 0) {
            (void)::syscall(SYS_mbind, m, (unsigned long)sz, kMpolPreferred | kMpolStaticNodes, mask,
                            (unsigned long)kMaxNodes + 1, 0u);
        }
    } else {
        m = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                   -1, 0);
        if (m == MAP_FAILED) {
            *why = fmt("mmap of %s: %s", humanb((int64_t)sz).c_str(), std::strerror(errno));
            return RAD_E_NOMEM;
        }
    }
    (void)::madvise(m, sz, MADV_HUGEPAGE);
    if (::mlock2(m, sz, MLOCK_ONFAULT) != 0) {
        *why = fmt("mlock2 of %s: %s", humanb((int64_t)sz).c_str(), std::strerror(errno));
        ::munmap(m, sz);
        return RAD_E_NOMEM;
    }
    const int rc = table_copy_fill(file, src, n, foff, static_cast<uint8_t*>(m), why);
    if (rc != RAD_OK) {
        ::munlock(m, sz);
        ::munmap(m, sz);
        return rc;
    }
    out->base = m;
    out->bytes = sz;
    return RAD_OK;
#endif
}

int table_file_open(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    const std::string& path, TableCopy* out, bool* filled, std::string* why) {
#ifdef RAD_WITH_RUST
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
#else
    if (!out || !filled || !why || !src || n <= 0 || path.empty()) return RAD_E_INVAL;
    *out = TableCopy{};
    *filled = false;
    struct stat st;
    if (::stat(path.c_str(), &st) != 0 || st.st_size != n) {
        const std::string tmp = path + ".part";
        const int fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) {
            *why = fmt("creating %s: %s", tmp.c_str(), std::strerror(errno));
            return RAD_E_IO;
        }
        void* m = MAP_FAILED;
        if (::ftruncate(fd, (off_t)n) == 0)
            m = ::mmap(nullptr, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) {
            *why = fmt("sizing %s to %s: %s", tmp.c_str(), humanb(n).c_str(), std::strerror(errno));
            ::close(fd);
            ::unlink(tmp.c_str());
            return RAD_E_IO;
        }
        int rc = table_copy_fill(file, src, n, foff, static_cast<uint8_t*>(m), why);
        if (rc == RAD_OK && (::msync(m, (size_t)n, MS_SYNC) != 0 || ::fsync(fd) != 0)) {
            *why = fmt("writing %s: %s", tmp.c_str(), std::strerror(errno));
            rc = RAD_E_IO;
        }
        ::munmap(m, (size_t)n);
        ::close(fd);
        if (rc == RAD_OK && ::rename(tmp.c_str(), path.c_str()) != 0) {
            *why = fmt("renaming %s: %s", tmp.c_str(), std::strerror(errno));
            rc = RAD_E_IO;
        }
        if (rc != RAD_OK) {
            ::unlink(tmp.c_str());
            return rc;
        }
        *filled = true;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        *why = fmt("opening %s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    void* m = ::mmap(nullptr, (size_t)n, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) {
        *why = fmt("mapping %s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    if (!*filled) {
        const int rc = table_copy_check(src, n, static_cast<const uint8_t*>(m), why);
        if (rc != RAD_OK) {
            ::munmap(m, (size_t)n);
            *why = fmt("%s does not match the container (%s); remove it and it is filled again",
                       path.c_str(), why->c_str());
            return rc;
        }
    }
    *out = TableCopy{ m, (size_t)n };
    return RAD_OK;
#endif
}

void table_copy_free(TableCopy* c) {
#ifdef RAD_WITH_RUST
    if (!c || !c->base) return;
    RadRustTableCopy rc{ c->base, c->bytes };
    rad_rust_table_copy_free(&rc);
    *c = TableCopy{};
#else
    if (!c || !c->base) return;
    ::munlock(c->base, c->bytes);
    ::munmap(c->base, c->bytes);
    *c = TableCopy{};
#endif
}

}  /* namespace rad */
