//! Shared tmpfs n-gram table coordination protocol (matching core/format/table_share.*).

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;
use std::time::Duration;

use crate::{
    cstr_opt, errno_text, humanb, last_errno, write_cstr_out, write_why, RAD_E_INVAL, RAD_E_IO,
    RAD_E_NOMEM, RAD_OK,
};

pub const K_TABLE_SHARE_HEADER: i64 = 2 << 20;
pub const K_TABLE_SHARE_MIN: i64 = 16 * K_TABLE_SHARE_HEADER;

const K_MAGIC: [u8; 8] = *b"RADNGRM1";
const K_VERSION: u32 = 1;
const K_HUGE: i64 = 2 << 20;
const K_LEAVE_TRIES: usize = 10;
const K_LEAVE_WAIT_US: u64 = 100 * 1000;

#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    magic: [u8; 8],
    version: u32,
    ready: u32,
    bytes: u64,
    filler_pid: u64,
    id: [u8; 24],
}

const _: () = assert!(std::mem::size_of::<Header>() <= 4096);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Seen {
    Fresh,
    Partial,
    Ready,
    Foreign,
}

pub struct TableShare {
    pub fd: i32,
    pub lock_fd: i32,
    pub path: String,
    pub lock_path: String,
    pub ready: bool,
    pub filler: bool,
}

impl Default for TableShare {
    fn default() -> Self {
        Self {
            fd: -1,
            lock_fd: -1,
            path: String::new(),
            lock_path: String::new(),
            ready: false,
            filler: false,
        }
    }
}

impl Drop for TableShare {
    fn drop(&mut self) {
        if self.fd >= 0 || self.lock_fd >= 0 {
            table_share_close(self);
        }
    }
}

pub const fn table_share_file_bytes(n: i64) -> i64 {
    K_TABLE_SHARE_HEADER + ((n + K_HUGE - 1) & !(K_HUGE - 1))
}

fn file_path(dir: &str, id: &str) -> String {
    let slash = dir.ends_with('/');
    format!("{dir}{}ngram-{id}.tab", if slash { "" } else { "/" })
}

unsafe fn classify(fd: i32, id: &str, n: i64, why: &mut String) -> Seen {
    let mut st: libc::stat = std::mem::zeroed();
    if libc::fstat(fd, &mut st) != 0 {
        *why = format!("fstat: {}", errno_text(last_errno()));
        return Seen::Foreign;
    }
    if st.st_size == 0 {
        return Seen::Fresh;
    }
    let mut h: Header = std::mem::zeroed();
    let got = libc::pread(
        fd,
        (&mut h as *mut Header) as *mut libc::c_void,
        std::mem::size_of::<Header>(),
        0,
    );
    if got != std::mem::size_of::<Header>() as isize {
        let short = std::mem::size_of::<Header>() as isize - got.max(0);
        *why = format!("its header is {short} bytes short");
        return Seen::Foreign;
    }

    let h_bytes = std::slice::from_raw_parts(
        (&h as *const Header) as *const u8,
        std::mem::size_of::<Header>(),
    );
    if h_bytes.iter().all(|&b| b == 0) {
        return Seen::Partial;
    }
    if h.magic != K_MAGIC || h.version != K_VERSION {
        *why = "it is not a table file of this version".to_string();
        return Seen::Foreign;
    }

    let hid_len = h.id.iter().position(|&b| b == 0).unwrap_or(h.id.len());
    let hid = std::str::from_utf8(&h.id[..hid_len]).unwrap_or("");
    if h.bytes != n as u64 || hid != id {
        *why = format!(
            "it holds {} of table '{:.16}', not {} of '{id}'",
            humanb(h.bytes as i64),
            hid,
            humanb(n)
        );
        return Seen::Foreign;
    }
    if h.ready == 0 {
        return Seen::Partial;
    }
    let expected = table_share_file_bytes(n);
    if st.st_size != expected {
        *why = format!(
            "it is marked ready but is {} bytes long, not {expected}",
            st.st_size
        );
        return Seen::Foreign;
    }
    Seen::Ready
}

/// FNV-1a 64-bit id over realpath, size, mtime (sec, nsec), `foff`, and `n`.
/// Empty string if the container cannot be stat'ed.
pub fn table_share_id(container_path: &str, foff: i64, n: i64) -> String {
    let Ok(c_in) = CString::new(container_path) else {
        return String::new();
    };
    unsafe {
        let mut real_buf = [0u8; libc::PATH_MAX as usize];
        let real_ptr = libc::realpath(c_in.as_ptr(), real_buf.as_mut_ptr() as *mut c_char);
        let path_bytes: Vec<u8> = if !real_ptr.is_null() {
            CStr::from_ptr(real_ptr).to_bytes().to_vec()
        } else {
            container_path.as_bytes().to_vec()
        };
        let Ok(c_path) = CString::new(path_bytes.clone()) else {
            return String::new();
        };
        let mut st: libc::stat = std::mem::zeroed();
        if libc::stat(c_path.as_ptr(), &mut st) != 0 {
            return String::new();
        }

        // Exact initial seed matching core/format/table_share.cpp.
        let mut h: u64 = 1_469_598_103_934_665_603u64;
        let mut feed = |bytes: &[u8]| {
            for &b in bytes {
                h = (h ^ b as u64).wrapping_mul(1_099_511_628_211u64);
            }
        };
        feed(&path_bytes);
        let parts = [
            st.st_size as i64,
            st.st_mtime as i64,
            st.st_mtime_nsec as i64,
            foff,
            n,
        ];
        for p in parts {
            feed(&p.to_ne_bytes());
        }
        format!("{h:016x}")
    }
}

fn close_fds_fail(s: &mut TableShare) {
    unsafe {
        if s.lock_fd >= 0 {
            libc::close(s.lock_fd);
        }
        if s.fd >= 0 {
            libc::close(s.fd);
        }
    }
    s.fd = -1;
    s.lock_fd = -1;
    s.ready = false;
    s.filler = false;
}

pub fn table_share_open(dir: &str, id: &str, n: i64) -> Result<TableShare, (i32, String)> {
    if dir.is_empty() || id.is_empty() || n <= 0 {
        return Err((RAD_E_INVAL, "invalid argument".to_string()));
    }
    let mut out = TableShare::default();
    out.path = file_path(dir, id);
    out.lock_path = format!("{}.lock", out.path);

    let c_path = CString::new(out.path.as_str())
        .map_err(|_| (RAD_E_INVAL, "invalid share path".to_string()))?;
    let c_lock = CString::new(out.lock_path.as_str())
        .map_err(|_| (RAD_E_INVAL, "invalid lock path".to_string()))?;

    unsafe {
        loop {
            out.fd = libc::open(
                c_path.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_CLOEXEC,
                0o644,
            );
            if out.fd < 0 {
                let err = last_errno();
                out.fd = -1;
                return Err((RAD_E_IO, format!("opening {}: {}", out.path, errno_text(err))));
            }
            if libc::flock(out.fd, libc::LOCK_SH) != 0 {
                let err = last_errno();
                close_fds_fail(&mut out);
                return Err((RAD_E_IO, format!("locking {}: {}", out.path, errno_text(err))));
            }
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(out.fd, &mut st) != 0 {
                let err = last_errno();
                close_fds_fail(&mut out);
                return Err((RAD_E_IO, format!("fstat {}: {}", out.path, errno_text(err))));
            }
            if st.st_nlink > 0 {
                break;
            }
            libc::close(out.fd);
            out.fd = -1;
        }

        let mut seen_why = String::new();
        let mut seen = classify(out.fd, id, n, &mut seen_why);
        if seen == Seen::Foreign {
            let msg = format!("{} exists, and {seen_why}", out.path);
            close_fds_fail(&mut out);
            return Err((RAD_E_INVAL, msg));
        }
        if seen == Seen::Ready {
            out.ready = true;
            return Ok(out);
        }

        out.lock_fd = libc::open(
            c_lock.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_CLOEXEC,
            0o644,
        );
        if out.lock_fd < 0 {
            let err = last_errno();
            close_fds_fail(&mut out);
            return Err((
                RAD_E_IO,
                format!("opening {}: {}", out.lock_path, errno_text(err)),
            ));
        }
        if libc::flock(out.lock_fd, libc::LOCK_EX) != 0 {
            let err = last_errno();
            close_fds_fail(&mut out);
            return Err((
                RAD_E_IO,
                format!("locking {}: {}", out.lock_path, errno_text(err)),
            ));
        }

        seen = classify(out.fd, id, n, &mut seen_why);
        if seen == Seen::Foreign {
            let msg = format!("{} exists, and {seen_why}", out.path);
            close_fds_fail(&mut out);
            return Err((RAD_E_INVAL, msg));
        }
        if seen == Seen::Ready {
            libc::close(out.lock_fd);
            out.lock_fd = -1;
            out.ready = true;
            return Ok(out);
        }

        let target_len = table_share_file_bytes(n);
        if libc::ftruncate(out.fd, target_len as libc::off_t) != 0 {
            let err = last_errno();
            close_fds_fail(&mut out);
            return Err((
                RAD_E_NOMEM,
                format!(
                    "sizing {} to {}: {}",
                    out.path,
                    humanb(target_len),
                    errno_text(err)
                ),
            ));
        }
        out.filler = true;
        Ok(out)
    }
}

pub fn table_share_mark_ready(s: &mut TableShare, n: i64, id: &str) -> Result<(), (i32, String)> {
    if s.fd < 0 || !s.filler || id.len() >= 24 {
        return Err((RAD_E_INVAL, "invalid share state or id".to_string()));
    }
    let mut h = Header {
        magic: K_MAGIC,
        version: K_VERSION,
        ready: 1,
        bytes: n as u64,
        filler_pid: unsafe { libc::getpid() as u64 },
        id: [0u8; 24],
    };
    h.id[..id.len()].copy_from_slice(id.as_bytes());

    unsafe {
        let written = libc::pwrite(
            s.fd,
            (&h as *const Header) as *const libc::c_void,
            std::mem::size_of::<Header>(),
            0,
        );
        if written != std::mem::size_of::<Header>() as isize {
            return Err((
                RAD_E_IO,
                format!(
                    "writing the header of {}: {}",
                    s.path,
                    errno_text(last_errno())
                ),
            ));
        }
        if s.lock_fd >= 0 {
            libc::close(s.lock_fd);
            s.lock_fd = -1;
        }
    }
    s.ready = true;
    Ok(())
}

pub fn table_share_close(s: &mut TableShare) {
    unsafe {
        if s.lock_fd >= 0 {
            libc::close(s.lock_fd);
            s.lock_fd = -1;
        }
        if s.fd >= 0 {
            let _ = libc::flock(s.fd, libc::LOCK_UN);
            let c_path = CString::new(s.path.as_str()).ok();
            let c_lock = CString::new(s.lock_path.as_str()).ok();

            for i in 0..K_LEAVE_TRIES {
                if libc::flock(s.fd, libc::LOCK_EX | libc::LOCK_NB) == 0 {
                    if let (Some(cp), Some(cl)) = (&c_path, &c_lock) {
                        let mut mine: libc::stat = std::mem::zeroed();
                        let mut named: libc::stat = std::mem::zeroed();
                        if libc::fstat(s.fd, &mut mine) == 0
                            && libc::stat(cp.as_ptr(), &mut named) == 0
                            && mine.st_dev == named.st_dev
                            && mine.st_ino == named.st_ino
                        {
                            libc::unlink(cl.as_ptr());
                            libc::unlink(cp.as_ptr());
                        }
                    }
                    break;
                }
                let err = last_errno();
                if err != libc::EWOULDBLOCK && err != libc::EINTR {
                    break;
                }
                if i + 1 < K_LEAVE_TRIES {
                    std::thread::sleep(Duration::from_micros(K_LEAVE_WAIT_US));
                }
            }
            libc::close(s.fd);
            s.fd = -1;
        }
    }
    s.path.clear();
    s.lock_path.clear();
    s.ready = false;
    s.filler = false;
}

pub fn table_share_is_ready(dir: &str, id: &str, n: i64) -> bool {
    if dir.is_empty() || id.is_empty() || n <= 0 {
        return false;
    }
    let Ok(c_path) = CString::new(file_path(dir, id)) else {
        return false;
    };
    unsafe {
        let fd = libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
        if fd < 0 {
            return false;
        }
        let mut why = String::new();
        let ready = classify(fd, id, n, &mut why) == Seen::Ready;
        libc::close(fd);
        ready
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_table_share_file_bytes(n: i64) -> i64 {
    table_share_file_bytes(n)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_share_id(
    container_path: *const c_char,
    foff: i64,
    n: i64,
    out: *mut c_char,
    cap: usize,
) -> i32 {
    let Some(path) = cstr_opt(container_path) else {
        return RAD_E_INVAL;
    };
    let id = table_share_id(path, foff, n);
    write_cstr_out(&id, out, cap)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_share_open(
    dir: *const c_char,
    id: *const c_char,
    n: i64,
    out: *mut *mut TableShare,
    why: *mut c_char,
    why_cap: usize,
) -> i32 {
    if out.is_null() {
        write_why("null out pointer", why, why_cap);
        return RAD_E_INVAL;
    }
    *out = ptr::null_mut();
    let (Some(d), Some(id_s)) = (cstr_opt(dir), cstr_opt(id)) else {
        write_why("invalid dir or id", why, why_cap);
        return RAD_E_INVAL;
    };
    match table_share_open(d, id_s, n) {
        Ok(share) => {
            *out = Box::into_raw(Box::new(share));
            RAD_OK
        }
        Err((code, msg)) => {
            write_why(&msg, why, why_cap);
            code
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_share_mark_ready(
    s: *mut TableShare,
    n: i64,
    id: *const c_char,
    why: *mut c_char,
    why_cap: usize,
) -> i32 {
    if s.is_null() {
        write_why("null TableShare", why, why_cap);
        return RAD_E_INVAL;
    }
    let Some(id_s) = cstr_opt(id) else {
        write_why("invalid id", why, why_cap);
        return RAD_E_INVAL;
    };
    match table_share_mark_ready(&mut *s, n, id_s) {
        Ok(()) => RAD_OK,
        Err((code, msg)) => {
            write_why(&msg, why, why_cap);
            code
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_share_close(s: *mut TableShare) {
    if !s.is_null() {
        let mut boxed = Box::from_raw(s);
        table_share_close(&mut boxed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_share_is_ready(
    dir: *const c_char,
    id: *const c_char,
    n: i64,
) -> bool {
    let (Some(d), Some(id_s)) = (cstr_opt(dir), cstr_opt(id)) else {
        return false;
    };
    table_share_is_ready(d, id_s, n)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_share_fd(s: *const TableShare) -> i32 {
    if s.is_null() {
        -1
    } else {
        (*s).fd
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_share_ready(s: *const TableShare) -> bool {
    !s.is_null() && (*s).ready
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_table_share_filler(s: *const TableShare) -> bool {
    !s.is_null() && (*s).filler
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let pid = std::process::id();
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("rad_io_tshare_{tag}_{pid}_{id}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn table_share_open_ready_close_cycle() {
        let dir = temp_dir("cycle");
        let container = dir.join("model.rad");
        {
            let mut f = std::fs::File::create(&container).unwrap();
            f.write_all(&[0x42u8; 8192]).unwrap();
        }

        let id = table_share_id(container.to_str().unwrap(), 4096, 4096);
        assert_eq!(id.len(), 16);
        assert!(!table_share_is_ready(dir.to_str().unwrap(), &id, 4096));

        let mut s1 = table_share_open(dir.to_str().unwrap(), &id, 4096).unwrap();
        assert!(s1.filler);
        assert!(!s1.ready);
        assert!(!table_share_is_ready(dir.to_str().unwrap(), &id, 4096));

        let tab_path = std::path::PathBuf::from(&s1.path);
        let lock_path = std::path::PathBuf::from(&s1.lock_path);
        assert!(tab_path.exists());
        assert!(lock_path.exists());

        table_share_mark_ready(&mut s1, 4096, &id).unwrap();
        assert!(s1.ready);
        assert!(table_share_is_ready(dir.to_str().unwrap(), &id, 4096));

        // Second opener sees ready=true immediately without becoming filler.
        let mut s2 = table_share_open(dir.to_str().unwrap(), &id, 4096).unwrap();
        assert!(s2.ready);
        assert!(!s2.filler);

        // Wrong n is rejected as Foreign (RAD_E_INVAL).
        let err = table_share_open(dir.to_str().unwrap(), &id, 8192)
            .err()
            .unwrap();
        assert_eq!(err.0, RAD_E_INVAL);

        // Close first holder while second still holds LOCK_SH; file must remain.
        // Wait: K_LEAVE_WAIT_US * 10 is ~0.9s; spawn thread or close s2 first for fast test,
        // or verify file stays when s1 closes? Let's test both!
        // Close s2 in a separate thread after 50ms so s1 waits briefly and s2 unlinks, OR close s1 while s2 open:
        // Wait: if s2 closes first, s1 gets LOCK_EX immediately (0ms wait) and unlinks!
        table_share_close(&mut s2);
        assert!(tab_path.exists());
        table_share_close(&mut s1);
        assert!(!tab_path.exists());
        assert!(!lock_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn table_share_c_abi_id() {
        let dir = temp_dir("cabi");
        let container = dir.join("c.rad");
        std::fs::write(&container, b"12345").unwrap();
        let c_cont = CString::new(container.to_str().unwrap()).unwrap();
        let mut out = [0 as c_char; 32];
        let rc = unsafe { rad_rust_table_share_id(c_cont.as_ptr(), 0, 5, out.as_mut_ptr(), 32) };
        assert_eq!(rc, 16);
        let c_id = unsafe { CStr::from_ptr(out.as_ptr()) }.to_str().unwrap();
        assert_eq!(c_id, table_share_id(container.to_str().unwrap(), 0, 5));

        let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
        let c_id_s = CString::new(c_id).unwrap();
        let mut share: *mut TableShare = ptr::null_mut();
        let mut why = [0 as c_char; 256];
        let rc_open = unsafe {
            rad_rust_table_share_open(
                c_dir.as_ptr(),
                c_id_s.as_ptr(),
                4096,
                &mut share,
                why.as_mut_ptr(),
                why.len(),
            )
        };
        assert_eq!(rc_open, RAD_OK);
        assert!(!share.is_null());
        unsafe {
            assert!(rad_rust_table_share_fd(share) >= 0);
            assert!(rad_rust_table_share_filler(share));
            assert!(!rad_rust_table_share_ready(share));
            assert_eq!(
                rad_rust_table_share_mark_ready(
                    share,
                    4096,
                    c_id_s.as_ptr(),
                    why.as_mut_ptr(),
                    why.len()
                ),
                RAD_OK
            );
            assert!(rad_rust_table_share_ready(share));
            assert!(rad_rust_table_share_is_ready(
                c_dir.as_ptr(),
                c_id_s.as_ptr(),
                4096
            ));
            rad_rust_table_share_close(share);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
