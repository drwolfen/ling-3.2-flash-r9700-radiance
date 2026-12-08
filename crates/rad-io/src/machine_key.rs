//! Machine half of the tuning cache key (matching core/format/machine_key.cpp).

use std::os::raw::c_char;

use crate::{cstr_opt, write_cstr_out};

pub fn machine_key_of(n: i32, arch: Option<&str>, name: Option<&str>) -> String {
    if n <= 0 || (arch.is_none() && name.is_none()) {
        #[cfg(target_arch = "x86_64")]
        return "host-x86_64".to_string();
        #[cfg(target_arch = "aarch64")]
        return "host-aarch64".to_string();
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        return "host-unknown".to_string();
    }

    let mut clean: String = name
        .unwrap_or("")
        .bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() {
                b as char
            } else {
                '_'
            }
        })
        .collect();
    while clean.len() > 1 && clean.ends_with('_') {
        clean.pop();
    }
    if clean.is_empty() {
        clean = "unknown".to_string();
    }

    let arch_s = match arch {
        Some(a) if !a.is_empty() => a,
        _ => "host",
    };
    format!("{arch_s}-x{n}-{clean}")
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_machine_key_of(
    n: i32,
    arch: *const c_char,
    name: *const c_char,
    out: *mut c_char,
    cap: usize,
) -> i32 {
    let key = machine_key_of(n, cstr_opt(arch), cstr_opt(name));
    write_cstr_out(&key, out, cap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};

    #[test]
    fn machine_key_matches_cpp_rules() {
        #[cfg(target_arch = "x86_64")]
        let expected_host = "host-x86_64";
        #[cfg(target_arch = "aarch64")]
        let expected_host = "host-aarch64";
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let expected_host = "host-unknown";

        assert_eq!(machine_key_of(0, None, None), expected_host);
        assert_eq!(machine_key_of(1, None, None), expected_host);
        assert_eq!(
            machine_key_of(4, Some("gfx942"), Some("AMD Instinct MI300X  ")),
            "gfx942-x4-AMD_Instinct_MI300X"
        );
        assert_eq!(
            machine_key_of(1, Some(""), Some("AMD EPYC 9654 96-Core")),
            "host-x1-AMD_EPYC_9654_96_Core"
        );
        assert_eq!(machine_key_of(2, Some("gfx1100"), Some("")), "gfx1100-x2-unknown");

        let arch = CString::new("gfx942").unwrap();
        let name = CString::new("MI300X!").unwrap();
        let mut buf = [0 as c_char; 64];
        let len = unsafe {
            rad_rust_machine_key_of(8, arch.as_ptr(), name.as_ptr(), buf.as_mut_ptr(), buf.len())
        };
        assert_eq!(len, "gfx942-x8-MI300X".len() as i32);
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert_eq!(s, "gfx942-x8-MI300X");
    }
}
