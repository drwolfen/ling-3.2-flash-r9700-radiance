//! NUMA-aware 2 MiB-aligned huge-page-advised locked memory and CPU affinity helpers.

use crate::error::{RAD_E_INVAL, RAD_E_NOMEM};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::null_mut;

const HUGE_PAGE_SIZE: usize = 2 << 20;
const MAX_NUMA_NODES: usize = 1024;
const MPOL_PREFERRED: libc::c_int = 1;
const MPOL_BIND: libc::c_int = 2;
const MPOL_F_STATIC_NODES: libc::c_int = 1 << 15;
const MLOCK_ONFAULT_FLAG: libc::c_int = 1;

/// Returns `RADIANCE_PINNED_NUMA_NODE` if set to a valid NUMA node index `< 1024`.
pub fn env_numa_node() -> Option<usize> {
    let val = std::env::var("RADIANCE_PINNED_NUMA_NODE").ok()?;
    if val.is_empty() {
        return None;
    }
    let node: usize = val.parse().ok()?;
    (node < MAX_NUMA_NODES).then_some(node)
}

/// Returns `true` unless `RADIANCE_PLE_NUMA_THP` is explicitly `"0"`.
pub fn ple_numa_thp_enabled() -> bool {
    match std::env::var("RADIANCE_PLE_NUMA_THP") {
        Ok(v) => v != "0",
        Err(_) => true,
    }
}

fn bind_numa_region(ptr: *mut u8, len: usize, node: usize) {
    if node >= MAX_NUMA_NODES {
        return;
    }
    const BITS: usize = 8 * size_of::<libc::c_ulong>();
    let mut mask = [0 as libc::c_ulong; MAX_NUMA_NODES / BITS];
    mask[node / BITS] |= (1 as libc::c_ulong) << (node % BITS);

    // SAFETY: `ptr` and `len` identify a mapped region, and `mask` is a 1024-bit nodemask.
    unsafe {
        if libc::syscall(
            libc::SYS_mbind,
            ptr as *mut c_void,
            len as libc::c_ulong,
            MPOL_BIND | MPOL_F_STATIC_NODES,
            mask.as_ptr(),
            (MAX_NUMA_NODES + 1) as libc::c_ulong,
            0 as libc::c_uint,
        ) != 0
        {
            let _ = libc::syscall(
                libc::SYS_mbind,
                ptr as *mut c_void,
                len as libc::c_ulong,
                MPOL_PREFERRED | MPOL_F_STATIC_NODES,
                mask.as_ptr(),
                (MAX_NUMA_NODES + 1) as libc::c_ulong,
                0 as libc::c_uint,
            );
        }
    }
}

/// Allocates an anonymous mapping rounded up to 2 MiB, strictly 2 MiB-aligned in virtual
/// address space, bound to `numa_node` (if provided), advised `MADV_HUGEPAGE`, and locked via
/// `mlock2(MLOCK_ONFAULT)`.
///
/// Returns `Ok((aligned_ptr, aligned_size))` or `Err(RAD_E_*)`.
pub fn mmap_huge_locked(size: usize, numa_node: Option<i32>) -> Result<(*mut u8, usize), i32> {
    if size == 0 {
        return Err(RAD_E_INVAL);
    }
    let aligned_sz = size
        .checked_add(HUGE_PAGE_SIZE - 1)
        .ok_or(RAD_E_INVAL)?
        & !(HUGE_PAGE_SIZE - 1);
    let over_len = aligned_sz.checked_add(HUGE_PAGE_SIZE).ok_or(RAD_E_NOMEM)?;

    // SAFETY: Anonymous private mapping with valid size and flags.
    let raw = unsafe {
        libc::mmap(
            null_mut(),
            over_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return Err(RAD_E_NOMEM);
    }

    let lo = raw as usize;
    let at = (lo + HUGE_PAGE_SIZE - 1) & !(HUGE_PAGE_SIZE - 1);
    // SAFETY: Prefix `[lo, at)` and suffix `[at + aligned_sz, lo + over_len)` lie inside `raw`.
    unsafe {
        if at > lo {
            libc::munmap(raw, at - lo);
        }
        if lo + HUGE_PAGE_SIZE > at {
            libc::munmap((at + aligned_sz) as *mut c_void, lo + HUGE_PAGE_SIZE - at);
        }
    }

    let ptr = at as *mut u8;
    if let Some(node) = numa_node {
        if node >= 0 {
            bind_numa_region(ptr, aligned_sz, node as usize);
        }
    }

    // SAFETY: `[ptr, ptr + aligned_sz)` is a valid 2 MiB-aligned anonymous mapping.
    unsafe {
        let _ = libc::madvise(ptr as *mut c_void, aligned_sz, libc::MADV_HUGEPAGE);
        if libc::syscall(
            libc::SYS_mlock2,
            ptr as *const c_void,
            aligned_sz,
            MLOCK_ONFAULT_FLAG,
        ) != 0
        {
            libc::munmap(ptr as *mut c_void, aligned_sz);
            return Err(RAD_E_NOMEM);
        }
    }

    Ok((ptr, aligned_sz))
}

/// Unlocks and unmaps a region returned by [`mmap_huge_locked`].
///
/// # Safety
/// `ptr` and `size` must correspond to a live mapping from [`mmap_huge_locked`], or `ptr` may be
/// null (no-op).
pub unsafe fn munmap_huge_locked(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    let aligned_sz = size
        .checked_add(HUGE_PAGE_SIZE - 1)
        .map(|v| v & !(HUGE_PAGE_SIZE - 1))
        .unwrap_or(size);
    let _ = libc::munlock(ptr as *const c_void, aligned_sz);
    let _ = libc::munmap(ptr as *mut c_void, aligned_sz);
}

fn parse_cpulist(text: &str) -> Option<libc::cpu_set_t> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    // SAFETY: `cpu_set_t` is plain old data; zeroed and initialized with `CPU_ZERO`.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    unsafe { libc::CPU_ZERO(&mut set) };

    let mut count = 0usize;
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = tok.split_once('-') {
            let lo: usize = lo_s.trim().parse().ok()?;
            let hi: usize = hi_s.trim().parse().ok()?;
            if lo > hi {
                return None;
            }
            for cpu in lo..=hi {
                if cpu < libc::CPU_SETSIZE as usize {
                    // SAFETY: `cpu < CPU_SETSIZE` and `set` is initialized.
                    unsafe { libc::CPU_SET(cpu, &mut set) };
                    count += 1;
                }
            }
        } else {
            let cpu: usize = tok.parse().ok()?;
            if cpu < libc::CPU_SETSIZE as usize {
                // SAFETY: `cpu < CPU_SETSIZE` and `set` is initialized.
                unsafe { libc::CPU_SET(cpu, &mut set) };
                count += 1;
            }
        }
    }

    (count > 0).then_some(set)
}

/// Returns the number of online NUMA nodes under `/sys/devices/system/node/node*` (at least 1).
pub fn online_numa_nodes() -> usize {
    let mut n = 0usize;
    for i in 0..64 {
        let p = format!("/sys/devices/system/node/node{i}/cpulist");
        if let Ok(s) = std::fs::read_to_string(&p) {
            if !s.trim().is_empty() {
                n += 1;
            }
        } else {
            break;
        }
    }
    n.max(1)
}

/// Widens the calling thread's CPU affinity to all online CPUs so `mbind(NUMA-1)` or
/// cross-socket worker pinning is not blocked by an inherited single-node cpuset.
pub fn unpin_thread_cpuset() -> bool {
    let Ok(contents) = std::fs::read_to_string("/sys/devices/system/cpu/online") else {
        return false;
    };
    let Some(set) = parse_cpulist(&contents) else {
        return false;
    };
    // SAFETY: `tid = 0` targets the calling thread with a valid `cpu_set_t`.
    unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) == 0 }
}

/// Pins the calling thread to the CPUs listed in `/sys/devices/system/node/node{node}/cpulist`.
pub fn pin_thread_numa_node(node: usize) -> bool {
    let path = format!("/sys/devices/system/node/node{node}/cpulist");
    let Ok(contents) = std::fs::read_to_string(path) else {
        return false;
    };
    let Some(set) = parse_cpulist(&contents) else {
        return false;
    };
    // SAFETY: `tid = 0` targets the calling thread with a valid `cpu_set_t`.
    if unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) == 0 } {
        return true;
    }
    let _ = unpin_thread_cpuset();
    // SAFETY: Retry after widening inherited cpuset.
    unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) == 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmap_huge_locked_alignment_and_rw() {
        let (ptr, sz) = mmap_huge_locked(4096, Some(0)).expect("mmap_huge_locked failed");
        assert!(!ptr.is_null());
        assert_eq!(sz, 2 << 20);
        assert_eq!(ptr as usize % (2 << 20), 0);

        // SAFETY: `[ptr, ptr + sz)` is mapped read/write.
        unsafe {
            std::ptr::write_volatile(ptr, 0xA5);
            std::ptr::write_volatile(ptr.add(sz - 1), 0x5A);
            assert_eq!(std::ptr::read_volatile(ptr), 0xA5);
            assert_eq!(std::ptr::read_volatile(ptr.add(sz - 1)), 0x5A);
            munmap_huge_locked(ptr, sz);
        }
    }

    #[test]
    fn mmap_huge_locked_invalid_zero_size() {
        assert_eq!(mmap_huge_locked(0, None), Err(RAD_E_INVAL));
    }

    #[test]
    fn parse_cpulist_ranges() {
        assert!(parse_cpulist("0-3,8,10-11\n").is_some());
        assert!(parse_cpulist("").is_none());
        assert!(parse_cpulist("5-2").is_none());
        assert!(parse_cpulist("abc").is_none());
    }

    #[test]
    fn pin_node0_if_present() {
        if std::path::Path::new("/sys/devices/system/node/node0/cpulist").exists() {
            // Save current affinity and restore it after testing pin_thread_numa_node(0).
            // SAFETY: Valid cpu_set_t buffer passed to sched_getaffinity/sched_setaffinity.
            unsafe {
                let mut orig: libc::cpu_set_t = std::mem::zeroed();
                let got = libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut orig);
                assert!(pin_thread_numa_node(0));
                if got == 0 {
                    let _ = libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &orig);
                }
            }
        }
    }
}
