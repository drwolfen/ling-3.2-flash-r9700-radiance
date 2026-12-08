//! Runtime x86-64 CPU ISA detection, matching `core/util/simd.cpp`.
//!
//! Compiled at baseline without target-specific AVX/AVX2/AVX-512 flags so detection
//! never executes instructions unsupported on the host CPU or disabled by the OS.

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::OnceLock;

/// Supported CPU ISA dispatch levels, ordered from baseline scalar to AVX-512.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuLevel {
    Scalar = 0,
    Sse4 = 1,
    Avx = 2,
    Avx2 = 3,
    Avx512 = 4,
}

impl CpuLevel {
    fn from_clamped(v: i32, max: CpuLevel) -> Self {
        let clamped = v.clamp(0, max as i32);
        match clamped {
            1 => CpuLevel::Sse4,
            2 => CpuLevel::Avx,
            3 => CpuLevel::Avx2,
            4 => CpuLevel::Avx512,
            _ => CpuLevel::Scalar,
        }
    }
}

static DETECTED: OnceLock<CpuLevel> = OnceLock::new();
static ACTIVE_LEVEL: AtomicI32 = AtomicI32::new(-1);

#[cfg(target_arch = "x86_64")]
fn detect_x86_64() -> CpuLevel {
    if !std::arch::is_x86_feature_detected!("popcnt") {
        return CpuLevel::Scalar;
    }
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx2")
    {
        return CpuLevel::Avx512;
    }
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        return CpuLevel::Avx2;
    }
    if std::arch::is_x86_feature_detected!("avx")
        && std::arch::is_x86_feature_detected!("sse4.2")
        && std::arch::is_x86_feature_detected!("sse4.1")
    {
        return CpuLevel::Avx;
    }
    if std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("sse4.2")
    {
        return CpuLevel::Sse4;
    }
    CpuLevel::Scalar
}

/// Returns the highest CPU ISA level supported by both the processor and the OS.
pub fn detect_level() -> CpuLevel {
    *DETECTED.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            detect_x86_64()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            CpuLevel::Scalar
        }
    })
}

/// Returns the currently active CPU ISA level (detected unless overridden via [`force_level`]).
pub fn active_level() -> CpuLevel {
    let raw = ACTIVE_LEVEL.load(Ordering::Relaxed);
    if raw >= 0 {
        CpuLevel::from_clamped(raw, CpuLevel::Avx512)
    } else {
        let lvl = detect_level();
        let _ = ACTIVE_LEVEL.compare_exchange(-1, lvl as i32, Ordering::Relaxed, Ordering::Relaxed);
        let cur = ACTIVE_LEVEL.load(Ordering::Relaxed);
        CpuLevel::from_clamped(if cur >= 0 { cur } else { lvl as i32 }, CpuLevel::Avx512)
    }
}

/// Forces the active CPU ISA level, clamped to `[0, detect_level()]`, returning the new level.
pub fn force_level(lvl: i32) -> CpuLevel {
    let top = detect_level();
    let clamped = CpuLevel::from_clamped(lvl, top);
    ACTIVE_LEVEL.store(clamped as i32, Ordering::Relaxed);
    clamped
}

/// Returns the canonical lowercase name for a [`CpuLevel`].
pub fn level_name(lvl: CpuLevel) -> &'static str {
    match lvl {
        CpuLevel::Scalar => "scalar",
        CpuLevel::Sse4 => "sse4",
        CpuLevel::Avx => "avx",
        CpuLevel::Avx2 => "avx2",
        CpuLevel::Avx512 => "avx512",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn detect_and_force_clamping() {
        let _guard = TEST_LOCK.lock().unwrap();
        let top = detect_level();

        assert_eq!(force_level(-5), CpuLevel::Scalar);
        assert_eq!(active_level(), CpuLevel::Scalar);

        assert_eq!(force_level(999), top);
        assert_eq!(active_level(), top);

        for raw in 0..=(top as i32) {
            let forced = force_level(raw);
            assert_eq!(forced as i32, raw);
            assert_eq!(active_level(), forced);
        }

        // Restore detected level after test.
        assert_eq!(force_level(top as i32), top);
    }

    #[test]
    fn level_names() {
        assert_eq!(level_name(CpuLevel::Scalar), "scalar");
        assert_eq!(level_name(CpuLevel::Sse4), "sse4");
        assert_eq!(level_name(CpuLevel::Avx), "avx");
        assert_eq!(level_name(CpuLevel::Avx2), "avx2");
        assert_eq!(level_name(CpuLevel::Avx512), "avx512");
    }
}
