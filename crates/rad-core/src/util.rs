//! Monotonic clock, byte formatting, FNV-1a hashing, and string helpers.

/// Radiance's 64-bit FNV-1a offset basis matching `core/kld.cpp` and `core/runtime/tierexec.cpp`.
pub const FNV1A64_OFFSET: u64 = 1_469_598_103_934_665_603;
/// Standard 64-bit FNV-1a offset basis (`0xcbf29ce484222325`).
pub const FNV1A64_STD_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// 64-bit FNV-1a prime.
pub const FNV1A64_PRIME: u64 = 1_099_511_628_211;

/// Returns monotonic clock nanoseconds (`CLOCK_MONOTONIC`).
pub fn mono_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid mutable stack `timespec` pointer.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 {
        return 0;
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

/// Formats a byte count using binary IEC units (`B`, `KiB`, `MiB`, `GiB`, `TiB`).
pub fn humanb(bytes: i64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut i = 0usize;
    while v >= 1024.0 && i < 4 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.2} {}", UNITS[i])
    }
}

/// Continues a 64-bit FNV-1a hash from an existing state `h`.
pub fn fnv1a64_cont(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A64_PRIME);
    }
    h
}

/// Computes Radiance's 64-bit FNV-1a hash over `data`.
pub fn fnv1a64(data: &[u8]) -> u64 {
    fnv1a64_cont(FNV1A64_OFFSET, data)
}

/// Lowers ASCII `A..=Z` bytes while preserving all other bytes/characters.
pub fn ascii_lower(s: &str) -> String {
    s.to_ascii_lowercase()
}

/// Replaces control characters (`< 0x20` except `\t`, and `0x7f`) with `'?'`.
pub fn log_sanitize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let code = c as u32;
        if (code < 0x20 && c != '\t') || code == 0x7f {
            out.push('?');
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_ns_is_monotonic() {
        let t0 = mono_ns();
        let t1 = mono_ns();
        assert!(t0 > 0);
        assert!(t1 >= t0);
    }

    #[test]
    fn humanb_formatting() {
        assert_eq!(humanb(0), "0 B");
        assert_eq!(humanb(512), "512 B");
        assert_eq!(humanb(1023), "1023 B");
        assert_eq!(humanb(1024), "1.00 KiB");
        assert_eq!(humanb(1536), "1.50 KiB");
        assert_eq!(humanb(1024 * 1024), "1.00 MiB");
        assert_eq!(humanb(2 << 20), "2.00 MiB");
        assert_eq!(humanb(3i64 << 30), "3.00 GiB");
        assert_eq!(humanb(5i64 << 40), "5.00 TiB");
        assert_eq!(humanb(-42), "-42 B");
    }

    #[test]
    fn fnv1a64_and_continuation() {
        assert_eq!(fnv1a64(b""), FNV1A64_OFFSET);
        let full = fnv1a64(b"hello world");
        let part1 = fnv1a64(b"hello ");
        let part2 = fnv1a64_cont(part1, b"world");
        assert_eq!(full, part2);
        assert_ne!(full, fnv1a64(b"hello worle"));

        // Verify exact byte-by-byte match against C++ `kld.cpp` / `tierexec.cpp` formula.
        let mut expected = 1469598103934665603u64;
        for &b in b"radiance" {
            expected ^= b as u64;
            expected = expected.wrapping_mul(1099511628211u64);
        }
        assert_eq!(fnv1a64(b"radiance"), expected);
    }

    #[test]
    fn ascii_lower_and_log_sanitize() {
        assert_eq!(ascii_lower("HeLLo-123_Ü"), "hello-123_Ü");
        assert_eq!(log_sanitize("ok\tline\n\r\x1b\x7f!"), "ok\tline????!");
    }
}
