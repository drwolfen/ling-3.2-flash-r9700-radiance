//! Parallel container table copy, NUMA/THP locked copy, and disk table cache (table_copy.*).

use std::ffi::CString;
use std::os::raw::{c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use crate::{
    cstr_opt, errno_text, humanb, last_errno, rad_strerror, write_why, RAD_E_INVAL, RAD_E_IO,
    RAD_E_NOMEM, RAD_OK,
};

const K_HUGE: usize = 2 << 20;
const K_PIECE: i64 = 64 << 20;
const K_DIRECT_ALIGN: i64 = 4096;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct TableCopy {
    pub base: *mut c_void,
    pub bytes: usize,
}

#[derive(Clone, Copy)]
struct SendPtr(usize);

impl SendPtr {
    #[inline]
    unsafe fn add_ptr(self, offset: usize) -> *mut u8 {
        (self.0 as *mut u8).add(offset)
    }
}

#[inline]
fn thp_enabled() -> bool {
    std::env::var("RADIANCE_PLE_NUMA_THP")
        .map(|v| v != "0")
        .unwrap_or(true)
}

#[inline]
fn table_direct_enabled() -> bool {
    std::env::var("RADIANCE_TABLE_DIRECT")
        .map(|v| v != "0")
        .unwrap_or(true)
}

#[inline]
fn is_direct_unsupported(err: i32) -> bool {
    err == libc::EINVAL || err == libc::ENOTSUP || err == libc::EOPNOTSUPP
}

fn worker_count(n: i64) -> usize {
    let max_nt = if thp_enabled() && n >= (1i64 << 30) {
        44usize
    } else {
        16usize
    };
    let avail = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    avail.min(max_nt).max(1)
}

unsafe fn pread_buffered_exact(fd: i32, mut dst: *mut u8, mut bytes: i64, mut off: i64) -> i32 {
    while bytes > 0 {
        let r = libc::pread(
            fd,
            dst as *mut c_void,
            bytes as libc::size_t,
            off as libc::off_t,
        );
        if r < 0 {
            if last_errno() == libc::EINTR {
                continue;
            }
            return RAD_E_IO;
        }
        if r == 0 {
            return RAD_E_IO;
        }
        dst = dst.add(r as usize);
        off += r as i64;
        bytes -= r as i64;
    }
    RAD_OK
}

enum DirectReadErr {
    Fallback,
    Io,
}

unsafe fn pread_direct_exact(
    fd: i32,
    mut dst: *mut u8,
    mut bytes: i64,
    mut off: i64,
) -> Result<(), DirectReadErr> {
    while bytes > 0 {
        let r = libc::pread(
            fd,
            dst as *mut c_void,
            bytes as libc::size_t,
            off as libc::off_t,
        );
        if r < 0 {
            let err = last_errno();
            if err == libc::EINTR {
                continue;
            }
            if is_direct_unsupported(err) {
                return Err(DirectReadErr::Fallback);
            }
            return Err(DirectReadErr::Io);
        }
        if r == 0 {
            return Err(DirectReadErr::Io);
        }
        let got = r as i64;
        if got < bytes && (got % K_DIRECT_ALIGN) != 0 {
            // Short unaligned O_DIRECT transfer cannot advance on an aligned boundary.
            return Err(DirectReadErr::Io);
        }
        dst = dst.add(got as usize);
        off += got;
        bytes -= got;
    }
    Ok(())
}

/// Sample check: first 4 KiB, last 4 KiB, and 64 evenly spaced 4 KiB probes.
///
/// # Safety
/// `src` and `buf` must be readable for `n` bytes.
pub unsafe fn table_copy_check(
    src: *const u8,
    n: i64,
    buf: *const u8,
) -> Result<(), (i32, String)> {
    if src.is_null() || buf.is_null() || n <= 0 {
        return Err((RAD_E_INVAL, "invalid argument".to_string()));
    }
    let n_usize = n as usize;
    let probe = n.min(4096) as usize;
    let src_s = std::slice::from_raw_parts(src, n_usize);
    let buf_s = std::slice::from_raw_parts(buf, n_usize);

    let mut same =
        buf_s[..probe] == src_s[..probe] && buf_s[n_usize - probe..] == src_s[n_usize - probe..];

    let step = (n / 64).max(4096) as usize;
    let mut o = 0usize;
    while same && o + 4096 <= n_usize {
        same = buf_s[o..o + 4096] == src_s[o..o + 4096];
        o += step;
    }
    if !same {
        return Err((
            RAD_E_IO,
            "the copy does not match the container's mapping".to_string(),
        ));
    }
    Ok(())
}

unsafe fn parallel_buffered_fill(
    fd: i32,
    dst: *mut u8,
    n: i64,
    foff: i64,
    nt: usize,
) -> Result<(), (i32, String)> {
    let huge = K_HUGE as i64;
    let span = ((n + nt as i64 - 1) / nt as i64 + huge - 1) & !(huge - 1);
    let err = AtomicI32::new(RAD_OK);
    let dst_ptr = SendPtr(dst as usize);

    std::thread::scope(|s| {
        for i in 0..nt {
            let lo = (i as i64) * span;
            let hi = n.min(lo + span);
            if lo >= hi {
                break;
            }
            let err_ref = &err;
            s.spawn(move || {
                let mut o = lo;
                while o < hi && err_ref.load(Ordering::Relaxed) == RAD_OK {
                    let b = K_PIECE.min(hi - o);
                    let rc = pread_buffered_exact(fd, dst_ptr.add_ptr(o as usize), b, foff + o);
                    if rc < 0 {
                        err_ref.store(rc, Ordering::Relaxed);
                        return;
                    }
                    let _ = libc::posix_fadvise(
                        fd,
                        (foff + o) as libc::off_t,
                        b as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                    o += K_PIECE;
                }
            });
        }
    });

    let code = err.load(Ordering::Relaxed);
    if code != RAD_OK {
        return Err((
            RAD_E_IO,
            format!("reading the container failed ({})", rad_strerror(code)),
        ));
    }
    Ok(())
}

/// Fill `[dst, dst + n)` from `file_path` (or `mmap_fd_fallback`) at `foff`, then verify via
/// `table_copy_check`.
///
/// Uses `O_DIRECT` parallel `pread` straight into `dst` when `n >= 1 MiB`, `foff` and `dst` are
/// 4096-byte aligned, and `RADIANCE_TABLE_DIRECT != "0"`. Falls back cleanly to buffered `pread`
/// + `POSIX_FADV_DONTNEED` if `O_DIRECT` is unsupported.
///
/// # Safety
/// `src` must be readable for `n` bytes and `dst` writable for `n` bytes.
pub unsafe fn table_copy_fill(
    file_path: Option<&str>,
    mmap_fd_fallback: i32,
    src: *const u8,
    n: i64,
    foff: i64,
    dst: *mut u8,
) -> Result<(), (i32, String)> {
    if src.is_null() || dst.is_null() || n <= 0 || foff < 0 {
        return Err((RAD_E_INVAL, "invalid argument".to_string()));
    }
    let has_path = file_path.is_some_and(|p| !p.is_empty());
    if !has_path && mmap_fd_fallback < 0 {
        return Err((RAD_E_INVAL, "no source file path or fd provided".to_string()));
    }

    let nt = worker_count(n);
    let can_direct = table_direct_enabled()
        && has_path
        && n >= (1 << 20)
        && (foff % K_DIRECT_ALIGN) == 0
        && ((dst as usize) % (K_DIRECT_ALIGN as usize)) == 0;

    let mut direct_done = false;
    if can_direct {
        let path_str = file_path.unwrap();
        let cpath = CString::new(path_str)
            .map_err(|_| (RAD_E_INVAL, "invalid path containing NUL".to_string()))?;
        let dio_fd = libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC);
        if dio_fd >= 0 {
            let aligned_n = n & !(K_DIRECT_ALIGN - 1);
            let tail = n - aligned_n;
            let huge = K_HUGE as i64;
            let span = ((aligned_n + nt as i64 - 1) / nt as i64 + huge - 1) & !(huge - 1);
            let err = AtomicI32::new(RAD_OK);
            let fallback = AtomicBool::new(false);
            let dst_ptr = SendPtr(dst as usize);

            std::thread::scope(|s| {
                for i in 0..nt {
                    let lo = (i as i64) * span;
                    let hi = aligned_n.min(lo + span);
                    if lo >= hi {
                        break;
                    }
                    let err_ref = &err;
                    let fb_ref = &fallback;
                    s.spawn(move || {
                        let mut o = lo;
                        while o < hi
                            && err_ref.load(Ordering::Relaxed) == RAD_OK
                            && !fb_ref.load(Ordering::Relaxed)
                        {
                            let b = K_PIECE.min(hi - o);
                            match pread_direct_exact(
                                dio_fd,
                                dst_ptr.add_ptr(o as usize),
                                b,
                                foff + o,
                            ) {
                                Ok(()) => {}
                                Err(DirectReadErr::Fallback) => {
                                    fb_ref.store(true, Ordering::Relaxed);
                                    return;
                                }
                                Err(DirectReadErr::Io) => {
                                    err_ref.store(RAD_E_IO, Ordering::Relaxed);
                                    return;
                                }
                            }
                            o += K_PIECE;
                        }
                    });
                }
            });
            libc::close(dio_fd);

            if !fallback.load(Ordering::Relaxed) {
                let code = err.load(Ordering::Relaxed);
                if code != RAD_OK {
                    return Err((
                        RAD_E_IO,
                        format!("reading the container failed ({})", rad_strerror(code)),
                    ));
                }
                if tail > 0 {
                    let (buf_fd, own_fd) = if mmap_fd_fallback >= 0 {
                        (mmap_fd_fallback, false)
                    } else {
                        let fd = libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
                        if fd < 0 {
                            return Err((
                                RAD_E_IO,
                                format!("opening {path_str}: {}", errno_text(last_errno())),
                            ));
                        }
                        (fd, true)
                    };
                    let rc = pread_buffered_exact(
                        buf_fd,
                        dst.add(aligned_n as usize),
                        tail,
                        foff + aligned_n,
                    );
                    let _ = libc::posix_fadvise(
                        buf_fd,
                        (foff + aligned_n) as libc::off_t,
                        tail as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                    if own_fd {
                        libc::close(buf_fd);
                    }
                    if rc < 0 {
                        return Err((
                            RAD_E_IO,
                            format!("reading container tail failed ({})", rad_strerror(rc)),
                        ));
                    }
                }
                direct_done = true;
            }
        } else {
            let e = last_errno();
            if !is_direct_unsupported(e) && mmap_fd_fallback < 0 {
                return Err((
                    RAD_E_IO,
                    format!("opening {path_str}: {}", errno_text(e)),
                ));
            }
        }
    }

    if !direct_done {
        let (buf_fd, own_fd) = if has_path {
            let path_str = file_path.unwrap();
            let cpath = CString::new(path_str)
                .map_err(|_| (RAD_E_INVAL, "invalid path containing NUL".to_string()))?;
            let fd = libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
            if fd >= 0 {
                (fd, true)
            } else if mmap_fd_fallback >= 0 {
                (mmap_fd_fallback, false)
            } else {
                return Err((
                    RAD_E_IO,
                    format!("opening {path_str}: {}", errno_text(last_errno())),
                ));
            }
        } else {
            (mmap_fd_fallback, false)
        };

        let res = parallel_buffered_fill(buf_fd, dst, n, foff, nt);
        if own_fd {
            libc::close(buf_fd);
        }
        res?;
    }

    table_copy_check(src, n, dst)
}

unsafe fn bind_numa_node(m: *mut c_void, sz: usize) {
    let mut node: usize = 0;
    if let Ok(val) = std::env::var("RADIANCE_PINNED_NUMA_NODE") {
        if let Ok(v) = val.parse::<usize>() {
            if v < 1024 {
                node = v;
            }
        }
    }
    const K_MAX_NODES: usize = 1024;
    const K_BITS: usize = 8 * std::mem::size_of::<libc::c_ulong>();
    let mut mask = [0 as libc::c_ulong; K_MAX_NODES / K_BITS];
    mask[node / K_BITS] |= (1 as libc::c_ulong) << (node % K_BITS);
    const K_MPOL_PREFERRED: libc::c_int = 1;
    const K_MPOL_BIND: libc::c_int = 2;
    const K_MPOL_STATIC_NODES: libc::c_int = 1 << 15;

    let rc = libc::syscall(
        libc::SYS_mbind,
        m,
        sz as libc::c_ulong,
        (K_MPOL_BIND | K_MPOL_STATIC_NODES) as libc::c_ulong,
        mask.as_ptr(),
        (K_MAX_NODES + 1) as libc::c_ulong,
        0 as libc::c_ulong,
    );
    if rc != 0 {
        let _ = libc::syscall(
            libc::SYS_mbind,
            m,
            sz as libc::c_ulong,
            (K_MPOL_PREFERRED | K_MPOL_STATIC_NODES) as libc::c_ulong,
            mask.as_ptr(),
            (K_MAX_NODES + 1) as libc::c_ulong,
            0 as libc::c_ulong,
        );
    }
}

/// Allocate a 2 MiB-aligned locked region, bind NUMA node, enable THP, fill and check.
///
/// # Safety
/// `src` must be readable for `n` bytes.
pub unsafe fn table_copy_make(
    file_path: Option<&str>,
    mmap_fd_fallback: i32,
    src: *const u8,
    n: i64,
    foff: i64,
) -> Result<TableCopy, (i32, String)> {
    if src.is_null() || n <= 0 || foff < 0 {
        return Err((RAD_E_INVAL, "invalid argument".to_string()));
    }
    let sz = ((n as usize) + K_HUGE - 1) & !(K_HUGE - 1);
    let thp = thp_enabled();

    let m = if thp {
        let raw = libc::mmap(
            ptr::null_mut(),
            sz + K_HUGE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );
        if raw == libc::MAP_FAILED {
            return Err((
                RAD_E_NOMEM,
                format!("mmap of {}: {}", humanb(sz as i64), errno_text(last_errno())),
            ));
        }
        let lo = raw as usize;
        let at = (lo + K_HUGE - 1) & !(K_HUGE - 1);
        if at > lo {
            libc::munmap(raw, at - lo);
        }
        if lo + K_HUGE > at {
            libc::munmap((at + sz) as *mut c_void, lo + K_HUGE - at);
        }
        let aligned = at as *mut c_void;
        bind_numa_node(aligned, sz);
        aligned
    } else {
        // Always 2 MiB-align the virtual base via over-alloc + munmap trim so head/tail
        // THP PMDs are never shattered into 4 KiB PTEs.
        let over_len = sz + K_HUGE;
        let raw = libc::mmap(
            ptr::null_mut(),
            over_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );
        if raw == libc::MAP_FAILED {
            return Err((
                RAD_E_NOMEM,
                format!("mmap of {}: {}", humanb(sz as i64), errno_text(last_errno())),
            ));
        }
        let lo = raw as usize;
        let at = (lo + K_HUGE - 1) & !(K_HUGE - 1);
        if at > lo {
            libc::munmap(raw, at - lo);
        }
        if lo + K_HUGE > at {
            libc::munmap((at + sz) as *mut c_void, lo + K_HUGE - at);
        }
        at as *mut c_void
    };

    let _ = libc::madvise(m, sz, libc::MADV_HUGEPAGE);
    if libc::mlock2(m, sz, libc::MLOCK_ONFAULT) != 0 {
        let err = last_errno();
        libc::munmap(m, sz);
        return Err((
            RAD_E_NOMEM,
            format!("mlock2 of {}: {}", humanb(sz as i64), errno_text(err)),
        ));
    }

    if let Err(e) = table_copy_fill(file_path, mmap_fd_fallback, src, n, foff, m as *mut u8) {
        libc::munlock(m, sz);
        libc::munmap(m, sz);
        return Err(e);
    }

    Ok(TableCopy { base: m, bytes: sz })
}

/// Open or materialize an extracted disk table file and map it `MAP_SHARED`.
///
/// # Safety
/// `src` must be readable for `n` bytes.
pub unsafe fn table_file_open(
    file_path: Option<&str>,
    mmap_fd_fallback: i32,
    src: *const u8,
    n: i64,
    foff: i64,
    out_path: &str,
) -> Result<(TableCopy, bool), (i32, String)> {
    if src.is_null() || n <= 0 || foff < 0 || out_path.is_empty() {
        return Err((RAD_E_INVAL, "invalid argument".to_string()));
    }
    let c_out = CString::new(out_path)
        .map_err(|_| (RAD_E_INVAL, "invalid output path".to_string()))?;

    let mut st: libc::stat = std::mem::zeroed();
    let mut filled = false;
    if libc::stat(c_out.as_ptr(), &mut st) != 0 || st.st_size != n {
        let tmp = format!("{out_path}.part");
        let c_tmp = CString::new(tmp.as_str())
            .map_err(|_| (RAD_E_INVAL, "invalid temp path".to_string()))?;
        let fd = libc::open(
            c_tmp.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC,
            0o644,
        );
        if fd < 0 {
            return Err((
                RAD_E_IO,
                format!("creating {tmp}: {}", errno_text(last_errno())),
            ));
        }

        let m = if libc::ftruncate(fd, n as libc::off_t) == 0 {
            libc::mmap(
                ptr::null_mut(),
                n as libc::size_t,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        } else {
            libc::MAP_FAILED
        };
        if m == libc::MAP_FAILED {
            let err = last_errno();
            libc::close(fd);
            libc::unlink(c_tmp.as_ptr());
            return Err((
                RAD_E_IO,
                format!("sizing {tmp} to {}: {}", humanb(n), errno_text(err)),
            ));
        }

        let mut res = table_copy_fill(file_path, mmap_fd_fallback, src, n, foff, m as *mut u8);
        if res.is_ok()
            && (libc::msync(m, n as libc::size_t, libc::MS_SYNC) != 0 || libc::fsync(fd) != 0)
        {
            res = Err((
                RAD_E_IO,
                format!("writing {tmp}: {}", errno_text(last_errno())),
            ));
        }
        libc::munmap(m, n as libc::size_t);
        libc::close(fd);
        if res.is_ok() && libc::rename(c_tmp.as_ptr(), c_out.as_ptr()) != 0 {
            res = Err((
                RAD_E_IO,
                format!("renaming {tmp}: {}", errno_text(last_errno())),
            ));
        }
        if let Err(e) = res {
            libc::unlink(c_tmp.as_ptr());
            return Err(e);
        }
        filled = true;
    }

    let fd = libc::open(c_out.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
    if fd < 0 {
        return Err((
            RAD_E_IO,
            format!("opening {out_path}: {}", errno_text(last_errno())),
        ));
    }
    let m = libc::mmap(
        ptr::null_mut(),
        n as libc::size_t,
        libc::PROT_READ,
        libc::MAP_SHARED,
        fd,
        0,
    );
    let err = last_errno();
    libc::close(fd);
    if m == libc::MAP_FAILED {
        return Err((
            RAD_E_IO,
            format!("mapping {out_path}: {}", errno_text(err)),
        ));
    }

    if !filled {
        if let Err((code, msg)) = table_copy_check(src, n, m as *const u8) {
            libc::munmap(m, n as libc::size_t);
            return Err((
                code,
                format!(
                    "{out_path} does not match the container ({msg}); remove it and it is filled again"
                ),
            ));
        }
    }

    Ok((
        TableCopy {
            base: m,
            bytes: n as usize,
        },
        filled,
    ))
}

pub unsafe fn table_copy_free(c: &mut TableCopy) {
    if c.base.is_null() {
        return;
    }
    libc::munlock(c.base, c.bytes);
    libc::munmap(c.base, c.bytes);
    *c = TableCopy::default();
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_copy_check(
    src: *const u8,
    n: i64,
    buf: *const u8,
    why: *mut c_char,
    why_cap: usize,
) -> i32 {
    match table_copy_check(src, n, buf) {
        Ok(()) => RAD_OK,
        Err((code, msg)) => {
            write_why(&msg, why, why_cap);
            code
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_copy_fill(
    file_path: *const c_char,
    mmap_fd_fallback: i32,
    src: *const u8,
    n: i64,
    foff: i64,
    dst: *mut u8,
    why: *mut c_char,
    why_cap: usize,
) -> i32 {
    match table_copy_fill(cstr_opt(file_path), mmap_fd_fallback, src, n, foff, dst) {
        Ok(()) => RAD_OK,
        Err((code, msg)) => {
            write_why(&msg, why, why_cap);
            code
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_copy_make(
    file_path: *const c_char,
    mmap_fd_fallback: i32,
    src: *const u8,
    n: i64,
    foff: i64,
    out: *mut TableCopy,
    why: *mut c_char,
    why_cap: usize,
) -> i32 {
    if out.is_null() {
        write_why("null out pointer", why, why_cap);
        return RAD_E_INVAL;
    }
    *out = TableCopy::default();
    match table_copy_make(cstr_opt(file_path), mmap_fd_fallback, src, n, foff) {
        Ok(tc) => {
            *out = tc;
            RAD_OK
        }
        Err((code, msg)) => {
            write_why(&msg, why, why_cap);
            code
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_copy_free(c: *mut TableCopy) {
    if !c.is_null() {
        table_copy_free(&mut *c);
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_file_open(
    file_path: *const c_char,
    mmap_fd_fallback: i32,
    src: *const u8,
    n: i64,
    foff: i64,
    out_path: *const c_char,
    out: *mut TableCopy,
    filled: *mut bool,
    why: *mut c_char,
    why_cap: usize,
) -> i32 {
    if out.is_null() || filled.is_null() {
        write_why("null output pointer", why, why_cap);
        return RAD_E_INVAL;
    }
    *out = TableCopy::default();
    *filled = false;
    let Some(out_str) = cstr_opt(out_path) else {
        write_why("invalid output path", why, why_cap);
        return RAD_E_INVAL;
    };
    match table_file_open(
        cstr_opt(file_path),
        mmap_fd_fallback,
        src,
        n,
        foff,
        out_str,
    ) {
        Ok((tc, was_filled)) => {
            *out = tc;
            *filled = was_filled;
            RAD_OK
        }
        Err((code, msg)) => {
            write_why(&msg, why, why_cap);
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicU64;

    fn temp_path(tag: &str) -> std::path::PathBuf {
        let pid = std::process::id();
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("rad_io_tcopy_{tag}_{pid}_{id}.bin"))
    }

    fn make_pattern(len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        for (i, b) in v.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 8)) & 0xff) as u8;
        }
        v
    }

    #[test]
    fn table_copy_fill_unaligned_tail_and_check() {
        let container_path = temp_path("src_tail");
        let foff = 4096i64;
        let n = 4096 * 3 + 17;
        let payload = make_pattern(n as usize);
        {
            let mut f = std::fs::File::create(&container_path).unwrap();
            f.write_all(&vec![0xaau8; foff as usize]).unwrap();
            f.write_all(&payload).unwrap();
        }

        // Aligned destination buffer, unaligned tail size.
        let mut dst = vec![0u8; n as usize];
        unsafe {
            table_copy_fill(
                Some(container_path.to_str().unwrap()),
                -1,
                payload.as_ptr(),
                n,
                foff,
                dst.as_mut_ptr(),
            )
            .unwrap();
        }
        assert_eq!(dst, payload);

        // Corrupt a middle sample probe and verify table_copy_check catches it.
        dst[4096] ^= 0x01;
        let err = unsafe { table_copy_check(payload.as_ptr(), n, dst.as_ptr()) }.unwrap_err();
        assert_eq!(err.0, RAD_E_IO);

        let _ = std::fs::remove_file(&container_path);
    }

    #[test]
    fn table_copy_fill_opt1_direct_and_tail() {
        // Test >= 1 MiB + unaligned tail to exercise Opt 1 O_DIRECT + buffered tail (or buffered fallback on tmpfs).
        let container_path = temp_path("src_large");
        let foff = 4096i64;
        let n = (1 << 20) + 4096 * 3 + 17;
        let payload = make_pattern(n as usize);
        {
            let mut f = std::fs::File::create(&container_path).unwrap();
            f.write_all(&vec![0x11u8; foff as usize]).unwrap();
            f.write_all(&payload).unwrap();
        }

        let mut dst_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { libc::posix_memalign(&mut dst_ptr, 4096, n as usize) },
            0
        );
        let dst = dst_ptr as *mut u8;
        unsafe {
            ptr::write_bytes(dst, 0, n as usize);
            table_copy_fill(
                Some(container_path.to_str().unwrap()),
                -1,
                payload.as_ptr(),
                n,
                foff,
                dst,
            )
            .unwrap();
            let got = std::slice::from_raw_parts(dst, n as usize);
            assert_eq!(got, payload.as_slice());
            libc::free(dst_ptr);
        }

        let _ = std::fs::remove_file(&container_path);
    }

    #[test]
    fn table_copy_make_and_file_open_roundtrip() {
        let container_path = temp_path("src_make");
        let cache_path = temp_path("disk_tab");
        let foff = 4096i64;
        let n = 4096 * 3 + 17;
        let payload = make_pattern(n as usize);
        {
            let mut f = std::fs::File::create(&container_path).unwrap();
            f.write_all(&vec![0x22u8; foff as usize]).unwrap();
            f.write_all(&payload).unwrap();
        }

        unsafe {
            let mut tc = table_copy_make(
                Some(container_path.to_str().unwrap()),
                -1,
                payload.as_ptr(),
                n,
                foff,
            )
            .unwrap();
            assert_eq!((tc.base as usize) % K_HUGE, 0);
            assert_eq!(tc.bytes, K_HUGE);
            let copied = std::slice::from_raw_parts(tc.base as *const u8, n as usize);
            assert_eq!(copied, payload.as_slice());
            table_copy_free(&mut tc);
            assert!(tc.base.is_null());

            // table_file_open: first call fills, second call reuses existing.
            let (tf1, filled1) = table_file_open(
                Some(container_path.to_str().unwrap()),
                -1,
                payload.as_ptr(),
                n,
                foff,
                cache_path.to_str().unwrap(),
            )
            .unwrap();
            assert!(filled1);
            assert_eq!(
                std::slice::from_raw_parts(tf1.base as *const u8, n as usize),
                payload.as_slice()
            );
            libc::munmap(tf1.base, tf1.bytes);

            let (tf2, filled2) = table_file_open(
                Some(container_path.to_str().unwrap()),
                -1,
                payload.as_ptr(),
                n,
                foff,
                cache_path.to_str().unwrap(),
            )
            .unwrap();
            assert!(!filled2);
            assert_eq!(
                std::slice::from_raw_parts(tf2.base as *const u8, n as usize),
                payload.as_slice()
            );
            libc::munmap(tf2.base, tf2.bytes);
        }

        let _ = std::fs::remove_file(&container_path);
        let _ = std::fs::remove_file(&cache_path);
    }

    #[test]
    fn table_copy_c_abi_and_fd_fallback() {
        let container_path = temp_path("cabi_src");
        let cache_path = temp_path("cabi_tab");
        let foff = 123i64; // unaligned offset forces buffered fallback
        let n = (1 << 20) + 17;
        let payload = make_pattern(n as usize);
        {
            let mut f = std::fs::File::create(&container_path).unwrap();
            f.write_all(&vec![0x33u8; foff as usize]).unwrap();
            f.write_all(&payload).unwrap();
        }

        let c_src = CString::new(container_path.to_str().unwrap()).unwrap();
        let c_out = CString::new(cache_path.to_str().unwrap()).unwrap();
        let mut why = [0 as c_char; 256];

        unsafe {
            // Test mmap_fd_fallback with null file_path.
            let fd = libc::open(c_src.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
            assert!(fd >= 0);
            let mut tc = TableCopy::default();
            let rc = rad_rust_table_copy_make(
                ptr::null(),
                fd,
                payload.as_ptr(),
                n,
                foff,
                &mut tc,
                why.as_mut_ptr(),
                why.len(),
            );
            libc::close(fd);
            assert_eq!(rc, RAD_OK);
            assert_eq!(
                std::slice::from_raw_parts(tc.base as *const u8, n as usize),
                payload.as_slice()
            );
            rad_rust_table_copy_free(&mut tc);

            // Test rad_rust_table_file_open.
            let mut tf = TableCopy::default();
            let mut filled = false;
            let rc2 = rad_rust_table_file_open(
                c_src.as_ptr(),
                -1,
                payload.as_ptr(),
                n,
                foff,
                c_out.as_ptr(),
                &mut tf,
                &mut filled,
                why.as_mut_ptr(),
                why.len(),
            );
            assert_eq!(rc2, RAD_OK);
            assert!(filled);
            assert_eq!(
                std::slice::from_raw_parts(tf.base as *const u8, n as usize),
                payload.as_slice()
            );
            libc::munmap(tf.base, tf.bytes);
        }

        let _ = std::fs::remove_file(&container_path);
        let _ = std::fs::remove_file(&cache_path);
    }
}
