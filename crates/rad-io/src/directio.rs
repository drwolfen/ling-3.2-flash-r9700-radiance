//! O_DIRECT file reader/writer with aligned bounce fallback (matching core/device/directio.*).

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{last_errno, set_errno, RAD_E_INVAL, RAD_E_IO, RAD_E_NOMEM, RAD_E_STATE, RAD_OK};

pub const RAD_DIO_READ: i32 = 1;
pub const RAD_DIO_WRITE: i32 = 2;
pub const RAD_DIO_CREATE: i32 = 4;
pub const RAD_DIO_TRUNC: i32 = 8;
pub const RAD_DIO_ALLOW_BUFFERED: i32 = 16;
pub const RAD_DIO_BUFFERED: i32 = 32;

const K_BOUNCE_BYTES: i64 = 1 << 20;

/// Monotonic count of bytes read via the aligned `O_DIRECT` fast path.
pub static DIO_PROGRESS: AtomicU64 = AtomicU64::new(0);

#[no_mangle]
pub extern "C" fn rad_rust_dio_progress() -> u64 {
    DIO_PROGRESS.load(Ordering::Relaxed)
}

#[inline]
fn align_down(v: i64, a: i64) -> i64 {
    (v / a) * a
}

#[inline]
fn align_up(v: i64, a: i64) -> i64 {
    ((v + a - 1) / a) * a
}

#[inline]
fn is_direct_unsupported(err: i32) -> bool {
    err == libc::EINVAL || err == libc::ENOTSUP || err == libc::EOPNOTSUPP
}

unsafe fn pread_some(fd: i32, dst: *mut u8, bytes: i64, off: i64) -> i64 {
    let mut done: i64 = 0;
    while done < bytes {
        let r = libc::pread(
            fd,
            dst.add(done as usize) as *mut c_void,
            (bytes - done) as libc::size_t,
            (off + done) as libc::off_t,
        );
        if r < 0 {
            if last_errno() == libc::EINTR {
                continue;
            }
            return RAD_E_IO as i64;
        }
        if r == 0 {
            break;
        }
        done += r as i64;
    }
    done
}

unsafe fn pread_exact(fd: i32, dst: *mut u8, bytes: i64, off: i64) -> i32 {
    let got = pread_some(fd, dst, bytes, off);
    if got < 0 {
        return got as i32;
    }
    if got != bytes {
        return RAD_E_IO;
    }
    DIO_PROGRESS.fetch_add(bytes as u64, Ordering::Relaxed);
    RAD_OK
}

unsafe fn pwrite_exact(fd: i32, src: *const u8, bytes: i64, off: i64) -> i32 {
    let mut done: i64 = 0;
    while done < bytes {
        let w = libc::pwrite(
            fd,
            src.add(done as usize) as *const c_void,
            (bytes - done) as libc::size_t,
            (off + done) as libc::off_t,
        );
        if w <= 0 {
            if w < 0 && last_errno() == libc::EINTR {
                continue;
            }
            return RAD_E_IO;
        }
        done += w as i64;
    }
    RAD_OK
}

/// Direct I/O file handle with lazy 4096-byte aligned bounce buffer for unaligned tail/header ops.
pub struct DirectFile {
    fd: i32,
    direct: bool,
    bounce: *mut u8,
    bounce_bytes: i64,
}

unsafe impl Send for DirectFile {}

impl Default for DirectFile {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DirectFile {
    fn drop(&mut self) {
        self.close();
    }
}

impl DirectFile {
    pub const fn new() -> Self {
        Self {
            fd: -1,
            direct: false,
            bounce: ptr::null_mut(),
            bounce_bytes: 0,
        }
    }

    pub const fn alignment() -> i64 {
        4096
    }

    pub fn is_open(&self) -> bool {
        self.fd >= 0
    }

    pub fn direct(&self) -> bool {
        self.direct
    }

    pub fn fd(&self) -> i32 {
        self.fd
    }

    pub fn size(&self) -> i64 {
        if self.fd < 0 {
            return -1;
        }
        unsafe {
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(self.fd, &mut st) != 0 {
                return -1;
            }
            st.st_size as i64
        }
    }

    pub fn open(&mut self, path: &str, flags: i32) -> i32 {
        let Ok(cpath) = CString::new(path) else {
            return RAD_E_INVAL;
        };
        unsafe { self.open_cstr(&cpath, flags) }
    }

    pub unsafe fn open_cstr(&mut self, path: &CStr, flags: i32) -> i32 {
        if path.to_bytes().is_empty() {
            return RAD_E_INVAL;
        }
        self.close();

        let want_write = (flags & RAD_DIO_WRITE) != 0;
        let mut oflags = if want_write {
            libc::O_RDWR
        } else {
            libc::O_RDONLY
        };
        if (flags & RAD_DIO_CREATE) != 0 {
            oflags |= libc::O_CREAT;
        }
        if (flags & RAD_DIO_TRUNC) != 0 {
            oflags |= libc::O_TRUNC;
        }

        let want_direct = (flags & RAD_DIO_BUFFERED) == 0;
        let mut fd = libc::open(
            path.as_ptr(),
            if want_direct {
                oflags | libc::O_DIRECT
            } else {
                oflags
            },
            0o600,
        );
        let mut direct = want_direct && fd >= 0;

        if want_direct && fd < 0 {
            let err = last_errno();
            if is_direct_unsupported(err) {
                if (flags & RAD_DIO_ALLOW_BUFFERED) != 0 {
                    fd = libc::open(path.as_ptr(), oflags, 0o600);
                    direct = false;
                } else {
                    set_errno(err);
                    return RAD_E_IO;
                }
            }
        }
        if fd < 0 {
            return RAD_E_IO;
        }

        self.fd = fd;
        self.direct = direct;
        RAD_OK
    }

    pub fn open_named(&mut self, path: &str, flags: i32) -> i32 {
        let Ok(cpath) = CString::new(path) else {
            return RAD_E_INVAL;
        };
        unsafe { self.open_named_cstr(&cpath, flags) }
    }

    pub unsafe fn open_named_cstr(&mut self, path: &CStr, flags: i32) -> i32 {
        if path.to_bytes().is_empty() {
            return RAD_E_INVAL;
        }
        self.close();

        let base = libc::O_CREAT | libc::O_EXCL | libc::O_RDWR;
        let want_direct = (flags & RAD_DIO_BUFFERED) == 0;
        let mut fd = libc::open(
            path.as_ptr(),
            if want_direct {
                base | libc::O_DIRECT
            } else {
                base
            },
            0o600,
        );
        let direct = want_direct && fd >= 0;

        if want_direct && fd < 0 {
            let err = last_errno();
            if is_direct_unsupported(err) {
                // Some filesystems (e.g. tmpfs) create the inode before rejecting O_DIRECT.
                libc::unlink(path.as_ptr());
                if (flags & RAD_DIO_ALLOW_BUFFERED) != 0 {
                    fd = libc::open(path.as_ptr(), base, 0o600);
                } else {
                    set_errno(err);
                    return RAD_E_IO;
                }
            }
        }
        if fd < 0 {
            return RAD_E_IO;
        }

        self.fd = fd;
        self.direct = direct;
        RAD_OK
    }

    pub fn close(&mut self) {
        unsafe {
            if self.fd >= 0 {
                libc::close(self.fd);
            }
            if !self.bounce.is_null() {
                libc::free(self.bounce as *mut c_void);
            }
        }
        self.fd = -1;
        self.direct = false;
        self.bounce = ptr::null_mut();
        self.bounce_bytes = 0;
    }

    fn bounce_ready(&mut self) -> i32 {
        if !self.bounce.is_null() {
            return RAD_OK;
        }
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            libc::posix_memalign(
                &mut p,
                Self::alignment() as libc::size_t,
                K_BOUNCE_BYTES as libc::size_t,
            )
        };
        if rc != 0 || p.is_null() {
            return RAD_E_NOMEM;
        }
        self.bounce = p as *mut u8;
        self.bounce_bytes = K_BOUNCE_BYTES;
        RAD_OK
    }

    #[inline]
    fn is_aligned(addr: usize, off: i64, bytes: i64) -> bool {
        let a = Self::alignment();
        (off % a) == 0 && (bytes % a) == 0 && (addr % (a as usize)) == 0
    }

    pub unsafe fn read_at(&mut self, dst: *mut u8, off: i64, bytes: i64) -> i32 {
        if self.fd < 0 {
            return RAD_E_STATE;
        }
        if dst.is_null() || off < 0 || bytes < 0 {
            return RAD_E_INVAL;
        }
        if bytes == 0 {
            return RAD_OK;
        }

        if Self::is_aligned(dst as usize, off, bytes) {
            return pread_exact(self.fd, dst, bytes, off);
        }

        let rc = self.bounce_ready();
        if rc < 0 {
            return rc;
        }

        let a = Self::alignment();
        let lo = align_down(off, a);
        let hi = align_up(off + bytes, a);
        let mut base = lo;
        while base < hi {
            let span = self.bounce_bytes.min(hi - base);
            let s = off.max(base);
            let e = (off + bytes).min(base + span);
            if e > s {
                let got = pread_some(self.fd, self.bounce, span, base);
                if got < 0 {
                    return got as i32;
                }
                if got < e - base {
                    return RAD_E_IO;
                }
                ptr::copy_nonoverlapping(
                    self.bounce.add((s - base) as usize),
                    dst.add((s - off) as usize),
                    (e - s) as usize,
                );
            }
            base += self.bounce_bytes;
        }
        RAD_OK
    }

    pub unsafe fn read_covering(&mut self, dst: *mut u8, off: i64, bytes: i64, need: i64) -> i32 {
        if self.fd < 0 {
            return RAD_E_STATE;
        }
        if dst.is_null() || off < 0 || bytes < 0 || need < 0 || need > bytes {
            return RAD_E_INVAL;
        }
        if !Self::is_aligned(dst as usize, off, bytes) {
            return self.read_at(dst, off, need);
        }
        let got = pread_some(self.fd, dst, bytes, off);
        if got < 0 {
            return got as i32;
        }
        if got >= need {
            RAD_OK
        } else {
            RAD_E_IO
        }
    }

    pub unsafe fn write_at(&mut self, src: *const u8, off: i64, bytes: i64) -> i32 {
        if self.fd < 0 {
            return RAD_E_STATE;
        }
        if src.is_null() || off < 0 || bytes < 0 {
            return RAD_E_INVAL;
        }
        if bytes == 0 {
            return RAD_OK;
        }

        if Self::is_aligned(src as usize, off, bytes) {
            return pwrite_exact(self.fd, src, bytes, off);
        }

        let rc = self.bounce_ready();
        if rc < 0 {
            return rc;
        }
        let old_size = self.size();
        if old_size < 0 {
            return RAD_E_IO;
        }

        let a = Self::alignment();
        let lo = align_down(off, a);
        let hi = align_up(off + bytes, a);
        let mut base = lo;
        while base < hi {
            let span = self.bounce_bytes.min(hi - base);
            let got = pread_some(self.fd, self.bounce, span, base);
            if got < 0 {
                return got as i32;
            }
            if got < span {
                ptr::write_bytes(self.bounce.add(got as usize), 0, (span - got) as usize);
            }

            let s = off.max(base);
            let e = (off + bytes).min(base + span);
            if e > s {
                ptr::copy_nonoverlapping(
                    src.add((s - off) as usize),
                    self.bounce.add((s - base) as usize),
                    (e - s) as usize,
                );
            }
            let wrc = pwrite_exact(self.fd, self.bounce, span, base);
            if wrc < 0 {
                return wrc;
            }
            base += self.bounce_bytes;
        }

        let want = old_size.max(off + bytes);
        if self.size() > want && libc::ftruncate(self.fd, want as libc::off_t) != 0 {
            return RAD_E_IO;
        }
        RAD_OK
    }
}

unsafe fn open_c_helper(
    path: *const c_char,
    flags: i32,
    out_err: *mut i32,
    named: bool,
) -> *mut DirectFile {
    if path.is_null() {
        if !out_err.is_null() {
            *out_err = RAD_E_INVAL;
        }
        return ptr::null_mut();
    }
    let cstr = CStr::from_ptr(path);
    let mut df = Box::new(DirectFile::new());
    let rc = if named {
        df.open_named_cstr(cstr, flags)
    } else {
        df.open_cstr(cstr, flags)
    };
    if !out_err.is_null() {
        *out_err = rc;
    }
    if rc != RAD_OK {
        let saved = last_errno();
        drop(df);
        set_errno(saved);
        return ptr::null_mut();
    }
    Box::into_raw(df)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_dio_open(
    path: *const c_char,
    flags: i32,
    out_err: *mut i32,
) -> *mut DirectFile {
    open_c_helper(path, flags, out_err, false)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_dio_open_named(
    path: *const c_char,
    flags: i32,
    out_err: *mut i32,
) -> *mut DirectFile {
    open_c_helper(path, flags, out_err, true)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_dio_close(f: *mut DirectFile) {
    if !f.is_null() {
        drop(Box::from_raw(f));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_dio_size(f: *const DirectFile) -> i64 {
    if f.is_null() {
        return -1;
    }
    (*f).size()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_dio_direct(f: *const DirectFile) -> i32 {
    if f.is_null() {
        return 0;
    }
    i32::from((*f).direct())
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_dio_fd(f: *const DirectFile) -> i32 {
    if f.is_null() {
        return -1;
    }
    (*f).fd()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_dio_read_at(
    f: *mut DirectFile,
    dst: *mut c_void,
    off: i64,
    bytes: i64,
) -> i32 {
    if f.is_null() {
        return RAD_E_STATE;
    }
    (*f).read_at(dst as *mut u8, off, bytes)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_dio_read_covering(
    f: *mut DirectFile,
    dst: *mut c_void,
    off: i64,
    bytes: i64,
    need: i64,
) -> i32 {
    if f.is_null() {
        return RAD_E_STATE;
    }
    (*f).read_covering(dst as *mut u8, off, bytes, need)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_dio_write_at(
    f: *mut DirectFile,
    src: *const c_void,
    off: i64,
    bytes: i64,
) -> i32 {
    if f.is_null() {
        return RAD_E_STATE;
    }
    (*f).write_at(src as *const u8, off, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    struct AlignBuf {
        ptr: *mut u8,
        len: usize,
    }

    impl AlignBuf {
        fn new(len: usize) -> Self {
            let mut p: *mut c_void = ptr::null_mut();
            let rc = unsafe { libc::posix_memalign(&mut p, 4096, len) };
            assert_eq!(rc, 0);
            assert!(!p.is_null());
            unsafe { ptr::write_bytes(p as *mut u8, 0, len) };
            Self {
                ptr: p as *mut u8,
                len,
            }
        }

        fn as_slice_mut(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }

        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for AlignBuf {
        fn drop(&mut self) {
            unsafe { libc::free(self.ptr as *mut c_void) };
        }
    }

    fn temp_path(tag: &str) -> std::path::PathBuf {
        let pid = std::process::id();
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("rad_io_dio_{tag}_{pid}_{id}.bin"))
    }

    #[test]
    fn direct_file_aligned_and_unaligned_rw() {
        let path = temp_path("rw");
        let path_str = path.to_str().unwrap();

        let mut f = DirectFile::new();
        let rc = f.open(
            path_str,
            RAD_DIO_WRITE | RAD_DIO_CREATE | RAD_DIO_TRUNC | RAD_DIO_ALLOW_BUFFERED,
        );
        assert_eq!(rc, RAD_OK);
        assert!(f.is_open());

        // Aligned write 8192 bytes, aligned read back + progress check.
        let mut wbuf = AlignBuf::new(8192);
        for (i, b) in wbuf.as_slice_mut().iter_mut().enumerate() {
            *b = ((i * 7 + 13) & 0xff) as u8;
        }
        assert_eq!(unsafe { f.write_at(wbuf.ptr, 0, 8192) }, RAD_OK);
        assert_eq!(f.size(), 8192);

        let before = rad_rust_dio_progress();
        let rbuf = AlignBuf::new(8192);
        assert_eq!(unsafe { f.read_at(rbuf.ptr, 0, 8192) }, RAD_OK);
        assert_eq!(rbuf.as_slice(), wbuf.as_slice());
        assert!(rad_rust_dio_progress() >= before + 8192);

        // Unaligned write extending past EOF (RMW + ftruncate to real tail).
        let tail = b"unaligned-tail-payload";
        assert_eq!(
            unsafe { f.write_at(tail.as_ptr(), 8195, tail.len() as i64) },
            RAD_OK
        );
        assert_eq!(f.size(), 8195 + tail.len() as i64);

        // Unaligned read covering boundary.
        let mut unaligned_out = vec![0u8; 64];
        assert_eq!(
            unsafe { f.read_at(unaligned_out.as_mut_ptr(), 8180, 15 + tail.len() as i64) },
            RAD_OK
        );
        assert_eq!(&unaligned_out[0..12], &wbuf.as_slice()[8180..8192]);
        assert_eq!(&unaligned_out[12..15], &[0u8; 3]);
        assert_eq!(&unaligned_out[15..15 + tail.len()], tail);

        // read_covering across EOF on aligned buffer.
        let cov = AlignBuf::new(4096);
        assert_eq!(
            unsafe { f.read_covering(cov.ptr, 8192, 4096, 3 + tail.len() as i64) },
            RAD_OK
        );
        assert_eq!(&cov.as_slice()[3..3 + tail.len()], tail);
        // Demanding more bytes than exist must fail.
        assert_eq!(
            unsafe { f.read_covering(cov.ptr, 8192, 4096, 4096) },
            RAD_E_IO
        );

        f.close();
        assert!(!f.is_open());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn direct_file_open_named_and_c_abi() {
        let path = temp_path("named");
        let cpath = CString::new(path.to_str().unwrap()).unwrap();
        let mut err = 0i32;
        let ptr = unsafe {
            rad_rust_dio_open_named(cpath.as_ptr(), RAD_DIO_ALLOW_BUFFERED, &mut err)
        };
        assert!(!ptr.is_null());
        assert_eq!(err, RAD_OK);

        // Second open_named on same path must fail with EEXIST.
        let mut err2 = 0i32;
        let ptr2 = unsafe {
            rad_rust_dio_open_named(cpath.as_ptr(), RAD_DIO_ALLOW_BUFFERED, &mut err2)
        };
        assert!(ptr2.is_null());
        assert_eq!(err2, RAD_E_IO);
        assert_eq!(last_errno(), libc::EEXIST);

        let mut payload = AlignBuf::new(4096);
        payload.as_slice_mut().fill(0x5a);
        assert_eq!(
            unsafe { rad_rust_dio_write_at(ptr, payload.ptr as *const c_void, 0, 4096) },
            RAD_OK
        );
        assert_eq!(unsafe { rad_rust_dio_size(ptr) }, 4096);
        let _ = unsafe { rad_rust_dio_direct(ptr) };

        let out = AlignBuf::new(4096);
        assert_eq!(
            unsafe { rad_rust_dio_read_at(ptr, out.ptr as *mut c_void, 0, 4096) },
            RAD_OK
        );
        assert_eq!(out.as_slice(), payload.as_slice());

        unsafe { rad_rust_dio_close(ptr) };
        let _ = std::fs::remove_file(&path);
    }
}
