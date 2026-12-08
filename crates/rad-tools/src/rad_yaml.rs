//! `rad-yaml` CLI entry orchestration and output validation (`tools/rad_yaml.cpp`).

use std::ffi::{c_char, c_int, c_void};

use crate::abi::BytesCb;

pub const RAD_YAML_USAGE: &str =
    "usage: rad-yaml FLAGS...   print the YAML file these radiance flags configure\n";

pub type ConfigParseFn = Option<extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int>;
pub type YamlFromArgsFn =
    Option<extern "C" fn(*mut c_void, c_int, *const *const c_char, BytesCb, *mut c_void)>;
pub type FleetParseFn = Option<extern "C" fn(*mut c_void, *const u8, usize) -> c_int>;

pub fn yaml_run<P, Y, F>(
    argc: i32,
    mut parse_flags: P,
    mut yaml_from_args: Y,
    mut fleet_parse: F,
) -> (i32, String, String)
where
    P: FnMut() -> i32,
    Y: FnMut() -> String,
    F: FnMut(&str) -> i32,
{
    if argc < 2 {
        return (2, String::new(), RAD_YAML_USAGE.to_owned());
    }
    let s = parse_flags();
    if s == 1 {
        return (0, String::new(), RAD_YAML_USAGE.to_owned());
    }
    if s < 0 {
        return (2, String::new(), String::new());
    }
    let y = yaml_from_args();
    if fleet_parse(&y) != 0 {
        return (
            1,
            String::new(),
            format!(
                "rad-yaml: the file below does not load; please report this command line\n{y}"
            ),
        );
    }
    (0, y, String::new())
}

#[no_mangle]
pub extern "C" fn rad_rust_yaml_main(
    argc: c_int,
    argv: *const *const c_char,
    parse_flags_cb: ConfigParseFn,
    yaml_from_args_cb: YamlFromArgsFn,
    fleet_parse_cb: FleetParseFn,
    ctx: *mut c_void,
) -> c_int {
    extern "C" fn collect_yaml(dst: *mut c_void, ptr: *const u8, len: usize) {
        if dst.is_null() || ptr.is_null() || len == 0 {
            return;
        }
        // SAFETY: `dst` points to `String` on stack below.
        let s = unsafe { &mut *(dst as *mut String) };
        // SAFETY: `ptr..ptr+len` valid.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        s.push_str(&String::from_utf8_lossy(bytes));
    }

    let (code, out, err) = yaml_run(
        argc,
        || parse_flags_cb.map(|f| f(ctx, argc, argv)).unwrap_or(-1),
        || {
            let mut y = String::new();
            if let Some(f) = yaml_from_args_cb {
                f(
                    ctx,
                    argc,
                    argv,
                    Some(collect_yaml),
                    (&mut y as *mut String) as *mut c_void,
                );
            }
            y
        },
        |y| fleet_parse_cb.map(|f| f(ctx, y.as_ptr(), y.len())).unwrap_or(-1),
    );
    if !err.is_empty() {
        eprint!("{err}");
    }
    if !out.is_empty() {
        print!("{out}");
    }
    code
}
