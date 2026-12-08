//! Thread stall inspection via `/proc/self/task/<tid>/{stat,wchan,syscall}` and KFD ioctl decoding,
//! matching `core/util/stallwatch.cpp`.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, Once};

const KFD_IOCTLS: [&str; 41] = [
    "",
    "GET_VERSION",
    "CREATE_QUEUE",
    "DESTROY_QUEUE",
    "SET_MEMORY_POLICY",
    "GET_CLOCK_COUNTERS",
    "GET_PROCESS_APERTURES",
    "UPDATE_QUEUE",
    "CREATE_EVENT",
    "DESTROY_EVENT",
    "SET_EVENT",
    "RESET_EVENT",
    "WAIT_EVENTS",
    "DBG_REGISTER",
    "DBG_UNREGISTER",
    "DBG_ADDRESS_WATCH",
    "DBG_WAVE_CONTROL",
    "SET_SCRATCH_BACKING_VA",
    "GET_TILE_CONFIG",
    "SET_TRAP_HANDLER",
    "GET_PROCESS_APERTURES_NEW",
    "ACQUIRE_VM",
    "ALLOC_MEMORY_OF_GPU",
    "FREE_MEMORY_OF_GPU",
    "MAP_MEMORY_TO_GPU",
    "UNMAP_MEMORY_FROM_GPU",
    "SET_CU_MASK",
    "GET_QUEUE_WAVE_STATE",
    "GET_DMABUF_INFO",
    "IMPORT_DMABUF",
    "ALLOC_QUEUE_GWS",
    "SMI_EVENTS",
    "SVM",
    "SET_XNACK_MODE",
    "CRIU_OP",
    "AVAILABLE_MEMORY",
    "EXPORT_DMABUF",
    "RUNTIME_ENABLE",
    "DBG_TRAP",
    "CREATE_PROCESS",
    "PROFILER",
];

/// Returns the `AMDKFD_IOC_*` suffix for KFD ioctl number `nr` (type `'K'`).
pub fn kfd_ioctl_name(nr: u32) -> Option<&'static str> {
    let idx = nr as usize;
    if idx == 0 || idx >= KFD_IOCTLS.len() {
        None
    } else {
        Some(KFD_IOCTLS[idx])
    }
}

fn syscall_name(nr: i64) -> Option<&'static str> {
    #[cfg(target_arch = "x86_64")]
    {
        match nr {
            0 => Some("read"),
            1 => Some("write"),
            2 => Some("open"),
            3 => Some("close"),
            4 => Some("stat"),
            7 => Some("poll"),
            9 => Some("mmap"),
            10 => Some("mprotect"),
            11 => Some("munmap"),
            16 => Some("ioctl"),
            17 => Some("pread64"),
            18 => Some("pwrite64"),
            23 => Some("select"),
            28 => Some("madvise"),
            35 => Some("nanosleep"),
            61 => Some("wait4"),
            149 => Some("mlock"),
            202 => Some("futex"),
            230 => Some("clock_nanosleep"),
            232 => Some("epoll_wait"),
            237 => Some("mbind"),
            257 => Some("openat"),
            262 => Some("newfstatat"),
            270 => Some("pselect6"),
            271 => Some("ppoll"),
            281 => Some("epoll_pwait"),
            332 => Some("statx"),
            426 => Some("io_uring_enter"),
            437 => Some("openat2"),
            _ => None,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = nr;
        None
    }
}

fn read_first_line(path: &str) -> String {
    let Ok(file) = File::open(path) else {
        return String::new();
    };
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    if reader.read_line(&mut line).is_ok() {
        while line.ends_with(['\n', '\r']) {
            line.pop();
        }
        line
    } else {
        String::new()
    }
}

struct ProcMap {
    lo: usize,
    hi: usize,
    off: usize,
    path: String,
}

fn read_self_maps() -> Vec<ProcMap> {
    let Ok(file) = File::open("/proc/self/maps") else {
        return Vec::new();
    };
    let reader = BufReader::new(file);
    let mut maps = Vec::new();
    for line in reader.lines().map_while(Result::ok) {
        let mut it = line.split_whitespace();
        let Some(range) = it.next() else { continue };
        let Some((lo_s, hi_s)) = range.split_once('-') else {
            continue;
        };
        let Ok(lo) = usize::from_str_radix(lo_s, 16) else {
            continue;
        };
        let Ok(hi) = usize::from_str_radix(hi_s, 16) else {
            continue;
        };
        let Some(_perms) = it.next() else { continue };
        let Some(off_s) = it.next() else { continue };
        let Ok(off) = usize::from_str_radix(off_s, 16) else {
            continue;
        };
        let _dev = it.next();
        let _inode = it.next();
        let path = it.next().unwrap_or("").to_string();
        maps.push(ProcMap { lo, hi, off, path });
    }
    maps
}

/// Formats `addr` as `<module>+0x<offset>` relative to its lowest file-backed mapping base, or
/// `0x<addr>` if not mapped to a file.
pub fn stall_module_offset(addr: usize) -> String {
    let maps = read_self_maps();
    for m in &maps {
        if addr < m.lo || addr >= m.hi {
            continue;
        }
        if !m.path.starts_with('/') {
            return format!("0x{addr:x}");
        }
        let mut base = m.lo.saturating_sub(m.off);
        for o in &maps {
            if o.path == m.path {
                base = base.min(o.lo.saturating_sub(o.off));
            }
        }
        let name = m.path.rsplit('/').next().unwrap_or(&m.path);
        return format!("{name}+0x{:x}", addr.saturating_sub(base));
    }
    format!("0x{addr:x}")
}

fn parse_hex_u64(s: &str) -> u64 {
    let hex = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    u64::from_str_radix(hex, 16).unwrap_or(0)
}

/// Decodes one line from `/proc/self/task/<tid>/syscall` into human-readable text.
pub fn stall_decode_syscall(line: &str) -> String {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return "unknown".to_string();
    }
    if trimmed == "running" {
        return "running".to_string();
    }

    let mut tokens = trimmed.split_whitespace();
    let Some(nr_tok) = tokens.next() else {
        return "unknown".to_string();
    };
    let Ok(nr) = nr_tok.parse::<i64>() else {
        return "unknown".to_string();
    };
    if nr < 0 {
        return "not in a system call".to_string();
    }

    let args: Vec<u64> = tokens.map(parse_hex_u64).collect();
    let pc = if args.len() >= 8 { args[7] as usize } else { 0 };

    let mut out = if nr == libc::SYS_ioctl as i64 && args.len() >= 2 {
        let fd = args[0] as i64;
        let req = args[1];
        let target = std::fs::read_link(format!("/proc/self/fd/{fd}"))
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| format!("fd {fd}"));
        let req_type = ((req >> 8) & 0xff) as u8;
        let req_num = (req & 0xff) as u32;
        if req_type == b'K' {
            if let Some(kfd) = kfd_ioctl_name(req_num) {
                format!("ioctl({target}, AMDKFD_IOC_{kfd})")
            } else {
                format!(
                    "ioctl({target}, request 0x{req:x}: type 'K' number 0x{req_num:x})"
                )
            }
        } else {
            let ch = if (0x20..0x7f).contains(&req_type) {
                req_type as char
            } else {
                '?'
            };
            format!(
                "ioctl({target}, request 0x{req:x}: type '{ch}' number 0x{req_num:x})"
            )
        }
    } else if let Some(name) = syscall_name(nr) {
        name.to_string()
    } else {
        format!("system call {nr}")
    };

    if pc != 0 {
        out.push_str(", called from ");
        out.push_str(&stall_module_offset(pc));
    }
    out
}

#[cfg(target_os = "linux")]
mod stack_capture {
    use super::*;

    const MAX_FRAMES: usize = 48;

    extern "C" {
        fn backtrace(buffer: *mut *mut c_void, size: c_int) -> c_int;
        fn __libc_current_sigrtmin() -> c_int;
    }

    struct SyncCell<T>(std::cell::UnsafeCell<T>);
    // SAFETY: Access is serialized by `STACK_MU` and `HAVE_STACK` release/acquire ordering.
    unsafe impl<T> Sync for SyncCell<T> {}

    static STACK_MU: Mutex<()> = Mutex::new(());
    static INSTALL_ONCE: Once = Once::new();
    static WANT_TID: AtomicI32 = AtomicI32::new(0);
    static HAVE_STACK: AtomicI32 = AtomicI32::new(0);
    static FRAMES: SyncCell<[*mut c_void; MAX_FRAMES]> =
        SyncCell(std::cell::UnsafeCell::new([std::ptr::null_mut(); MAX_FRAMES]));
    static N_FRAMES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn stack_signal() -> c_int {
        // SAFETY: glibc exposes `__libc_current_sigrtmin`.
        unsafe { __libc_current_sigrtmin() + 7 }
    }

    extern "C" fn on_stack_signal(_sig: c_int) {
        // SAFETY: `syscall(SYS_gettid)` is async-signal-safe; `FRAMES` and `N_FRAMES` are only
        // read by `stack_of` after `HAVE_STACK` release store.
        unsafe {
            let tid = libc::syscall(libc::SYS_gettid) as i32;
            if tid != WANT_TID.load(Ordering::Acquire) {
                return;
            }
            let buf = (*FRAMES.0.get()).as_mut_ptr();
            let n = backtrace(buf, MAX_FRAMES as c_int);
            N_FRAMES.store(if n > 0 { n as usize } else { 0 }, Ordering::Relaxed);
            HAVE_STACK.store(1, Ordering::Release);
        }
    }

    fn install_handler() {
        INSTALL_ONCE.call_once(|| {
            // SAFETY: Prime unwinder outside signal handler and install SA_RESTART handler.
            unsafe {
                let mut prime = [std::ptr::null_mut::<c_void>(); 2];
                let _ = backtrace(prime.as_mut_ptr(), 2);
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = on_stack_signal as *const () as usize;
                libc::sigemptyset(&mut sa.sa_mask);
                sa.sa_flags = libc::SA_RESTART;
                libc::sigaction(stack_signal(), &sa, std::ptr::null_mut());
            }
        });
    }

    pub fn stack_of(tid: i32) -> String {
        let _lock = STACK_MU.lock().unwrap_or_else(|e| e.into_inner());
        install_handler();
        HAVE_STACK.store(0, Ordering::Relaxed);
        WANT_TID.store(tid, Ordering::Release);

        // SAFETY: `tgkill` targets a thread in the current process with `stack_signal()`.
        let rc = unsafe {
            libc::syscall(libc::SYS_tgkill, libc::getpid(), tid, stack_signal())
        };
        if rc != 0 {
            WANT_TID.store(0, Ordering::Release);
            return "the thread could not be signalled".to_string();
        }

        for _ in 0..200 {
            if HAVE_STACK.load(Ordering::Acquire) != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        WANT_TID.store(0, Ordering::Release);

        if HAVE_STACK.load(Ordering::Acquire) == 0 {
            return "no stack: the thread did not take the signal within 2 s".to_string();
        }

        // SAFETY: `HAVE_STACK` is 1 and `_lock` prevents concurrent writes to `FRAMES`.
        let addrs: Vec<usize> = unsafe {
            let n = N_FRAMES.load(Ordering::Acquire).min(MAX_FRAMES);
            let frames = &*FRAMES.0.get();
            (2..n).map(|i| frames[i] as usize).collect()
        };
        let mut out = String::new();
        for addr in addrs {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&stall_module_offset(addr));
        }
        out
    }
}

/// Describes thread `tid` of the current process: state, kernel wait channel, active syscall,
/// and optionally user-space stack frames when not blocked in an ioctl or `'D'` state.
pub fn stall_describe_thread(tid: i32, stack: bool) -> String {
    let dir = format!("/proc/self/task/{tid}/");
    let stat = read_first_line(&format!("{dir}stat"));
    let state = stat
        .rfind(')')
        .and_then(|rp| stat.as_bytes().get(rp + 2))
        .map(|&b| b as char)
        .unwrap_or('?');
    let wchan = read_first_line(&format!("{dir}wchan"));
    let sc = read_first_line(&format!("{dir}syscall"));
    let comm = read_first_line(&format!("{dir}comm"));

    let mut s = format!("tid {tid} ({comm}), state {state}");
    if !wchan.is_empty() && wchan != "0" {
        s.push_str(", waiting in the kernel at ");
        s.push_str(&wchan);
    }
    s.push_str(", ");
    s.push_str(&stall_decode_syscall(&sc));

    let nr = sc
        .split_whitespace()
        .next()
        .and_then(|t| t.parse::<i64>().ok())
        .unwrap_or(-1);

    if stack && nr != libc::SYS_ioctl as i64 && state != 'D' {
        #[cfg(target_os = "linux")]
        {
            s.push_str("\n    stack: ");
            s.push_str(&stack_capture::stack_of(tid));
        }
    }
    s
}

unsafe fn write_c_buf(text: &str, out: *mut c_char, cap: usize) -> usize {
    if !out.is_null() && cap > 0 {
        let bytes = text.as_bytes();
        let copy_len = bytes.len().min(cap - 1);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out as *mut u8, copy_len);
        *out.add(copy_len) = 0;
    }
    text.len()
}

/// C ABI wrapper for [`stall_decode_syscall`]. Writes up to `cap - 1` bytes plus NUL to `out`
/// and returns the full untruncated byte length.
///
/// # Safety
/// `line` must be null or point to a valid NUL-terminated C string; `out` must be writable for
/// `cap` bytes if non-null and `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_stall_decode_syscall(
    line: *const c_char,
    out: *mut c_char,
    cap: usize,
) -> usize {
    let s = if line.is_null() {
        ""
    } else {
        CStr::from_ptr(line).to_str().unwrap_or("")
    };
    let decoded = stall_decode_syscall(s);
    write_c_buf(&decoded, out, cap)
}

/// C ABI wrapper for [`stall_describe_thread`]. Writes up to `cap - 1` bytes plus NUL to `out`
/// and returns the full untruncated byte length.
///
/// # Safety
/// `out` must be writable for `cap` bytes if non-null and `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_stall_describe_thread(
    tid: i32,
    stack: i32,
    out: *mut c_char,
    cap: usize,
) -> usize {
    let desc = stall_describe_thread(tid, stack != 0);
    write_c_buf(&desc, out, cap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn decode_basic_syscalls() {
        assert_eq!(stall_decode_syscall(""), "unknown");
        assert_eq!(stall_decode_syscall("running\n"), "running");
        assert_eq!(stall_decode_syscall("-1 0x0"), "not in a system call");
        assert_eq!(stall_decode_syscall("202 0x1 0x2"), "futex");
        assert_eq!(stall_decode_syscall("237 0x1 0x2"), "mbind");
        assert_eq!(stall_decode_syscall("999999 0x1"), "system call 999999");
    }

    #[test]
    fn decode_kfd_and_generic_ioctls() {
        // 'K' = 0x4b, nr = 0x0c (12 -> WAIT_EVENTS)
        let kfd_line = "16 0x3e7 0xc0184b0c 0x0 0x0 0x0 0x0 0x0 0x0";
        let decoded = stall_decode_syscall(kfd_line);
        assert!(
            decoded.contains("AMDKFD_IOC_WAIT_EVENTS"),
            "unexpected kfd decode: {decoded}"
        );

        // 'K' unknown number 0xff
        let kfd_unknown = "16 0x3e7 0x4bff 0x0";
        let decoded_unk = stall_decode_syscall(kfd_unknown);
        assert!(
            decoded_unk.contains("type 'K' number 0xff"),
            "unexpected unknown kfd decode: {decoded_unk}"
        );

        // Generic ioctl type 'T' (0x54) number 0x01
        let tty_line = "16 0x3e7 0x5401 0x0";
        let decoded_tty = stall_decode_syscall(tty_line);
        assert!(
            decoded_tty.contains("type 'T' number 0x1"),
            "unexpected tty decode: {decoded_tty}"
        );
    }

    #[test]
    fn c_abi_wrappers_and_self_thread_describe() {
        let input = CString::new("202 0x0 0x0").unwrap();
        let mut buf = [0i8; 32];
        // SAFETY: `input` and `buf` are valid buffers.
        let len = unsafe { rad_rust_stall_decode_syscall(input.as_ptr(), buf.as_mut_ptr(), buf.len()) };
        assert_eq!(len, "futex".len());
        // SAFETY: `buf` is NUL-terminated by `rad_rust_stall_decode_syscall`.
        let out_str = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert_eq!(out_str, "futex");

        // Describe current thread without signal-based stack trace.
        // SAFETY: `SYS_gettid` returns the calling thread id.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) as i32 };
        let mut desc_buf = [0i8; 512];
        // SAFETY: `desc_buf` has 512 bytes.
        let desc_len = unsafe {
            rad_rust_stall_describe_thread(tid, 0, desc_buf.as_mut_ptr(), desc_buf.len())
        };
        assert!(desc_len > 0);
        // SAFETY: `desc_buf` is NUL-terminated.
        let desc = unsafe { CStr::from_ptr(desc_buf.as_ptr()) }.to_str().unwrap();
        assert!(desc.contains(&format!("tid {tid}")), "desc={desc}");
    }
}
