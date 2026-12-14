//! `rad-schemas` kernel plugin schema listing and hierarchy diffing (`tools/rad_schemas.cpp`).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, CString};

use rad_format::{RAD_P_F64, RAD_P_INT, RAD_P_STR};

use crate::abi::{cstr_to_str, RAD_OPD_IN, RAD_OPD_INOUT, RAD_OPD_OUT, RAD_OPD_WTAB};

pub const RAD_OPTIONAL: c_int = 0;
pub const RAD_REQUIRED: c_int = 1;
pub const RAD_DERIVED: c_int = 2;

pub const RAD_SCHEMAS_USAGE: &str = "\
usage: rad-schemas <plugin.so> [more.so ...]

One plugin prints its vocabulary. Two or more are diffed in hierarchy order:
the first to declare an op fixes its schema, and the loader refuses any plugin
that disagrees (spec §2.3).
";

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadPluginInfo {
    pub kind: u32,
    pub name: *const c_char,
    pub version: *const c_char,
    pub description: *const c_char,
    pub build_target: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadParamSchema {
    pub key: *const c_char,
    pub param_type: c_int,
    pub required: c_int,
    pub role: c_int,
}

pub type RadParamSpec = RadParamSchema;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadOpdSchema {
    pub name: *const c_char,
    pub role: c_int,
    pub optional: c_int,
}

pub type RadOperandSpec = RadOpdSchema;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadOpSchema {
    pub op: *const c_char,
    pub params: *const RadParamSchema,
    pub n_params: c_int,
    pub operands: *const RadOpdSchema,
    pub n_operands: c_int,
    pub doc: *const c_char,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<RadPluginInfo>() == 40);
    assert!(std::mem::size_of::<RadParamSchema>() == 24);
    assert!(std::mem::size_of::<RadOpdSchema>() == 16);
    assert!(std::mem::size_of::<RadOpSchema>() == 48);
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpDesc {
    pub params: String,
    pub operands: String,
}

#[derive(Debug, Clone)]
pub struct LoadedPlugin {
    pub name: String,
    pub path: String,
    pub ops: BTreeMap<String, OpDesc>,
}

pub fn ptype(t: c_int) -> &'static str {
    if t == RAD_P_INT as c_int {
        "int"
    } else if t == RAD_P_STR as c_int {
        "str"
    } else if t == RAD_P_F64 as c_int {
        "f64"
    } else {
        "?"
    }
}

pub fn preq(r: c_int) -> &'static str {
    if r == RAD_REQUIRED {
        "required"
    } else if r == RAD_DERIVED {
        "derived"
    } else {
        "optional"
    }
}

pub fn orole(r: c_int) -> &'static str {
    if r == RAD_OPD_IN {
        "in"
    } else if r == RAD_OPD_OUT {
        "out"
    } else if r == RAD_OPD_INOUT {
        "inout"
    } else if r == RAD_OPD_WTAB {
        "wtab"
    } else {
        "weight"
    }
}

/// Format the parameter signature of a C `RadOpSchema`.
pub fn params_of(s: &RadOpSchema) -> String {
    let mut o = String::new();
    if s.n_params <= 0 || s.params.is_null() {
        return o;
    }
    // SAFETY: Caller guarantees `s.params` points to at least `s.n_params` valid `RadParamSchema` elements.
    let params = unsafe { std::slice::from_raw_parts(s.params, s.n_params as usize) };
    for (i, p) in params.iter().enumerate() {
        if i > 0 {
            o.push(' ');
        }
        o.push_str(cstr_to_str(p.key));
        o.push(':');
        o.push_str(ptype(p.param_type));
        if p.required != RAD_REQUIRED {
            o.push('/');
            o.push_str(preq(p.required));
        }
    }
    o
}

/// Format the operand signature of a C `RadOpSchema`.
pub fn operands_of(s: &RadOpSchema) -> String {
    let mut o = String::new();
    if s.n_operands <= 0 || s.operands.is_null() {
        return o;
    }
    // SAFETY: Caller guarantees `s.operands` points to at least `s.n_operands` valid `RadOpdSchema` elements.
    let operands = unsafe { std::slice::from_raw_parts(s.operands, s.n_operands as usize) };
    for (i, opd) in operands.iter().enumerate() {
        if i > 0 {
            o.push(' ');
        }
        o.push_str(cstr_to_str(opd.name));
        o.push(':');
        o.push_str(orole(opd.role));
        if opd.optional != 0 {
            o.push('?');
        }
    }
    o
}

pub fn format_single_plugin(pl: &LoadedPlugin) -> String {
    let mut out = format!("{} -- {} ops\n\n", pl.name, pl.ops.len());
    for (op, desc) in &pl.ops {
        out.push_str(&format!("  {op}\n"));
        out.push_str(&format!("      params   {}\n", desc.params));
        out.push_str(&format!("      operands {}\n", desc.operands));
    }
    out
}

/// Diff two or more loaded plugins' op schemas in hierarchy order.
/// Returns `(exit_code, formatted_stdout)`.
pub fn diff_plugins(pl: &[LoadedPlugin]) -> (i32, String) {
    let mut all = BTreeSet::new();
    for p in pl {
        for op in p.ops.keys() {
            all.insert(op.as_str());
        }
    }

    let mut out = String::new();
    let mut conflicts = 0i32;
    let mut shared = 0i32;

    for op in all {
        let have: Vec<&LoadedPlugin> = pl.iter().filter(|p| p.ops.contains_key(op)).collect();
        if have.len() < 2 {
            continue;
        }
        shared += 1;

        let desc: Vec<&OpDesc> = have.iter().map(|p| &p.ops[op]).collect();
        let differs = desc.iter().any(|d| *d != desc[0]);
        if !differs {
            continue;
        }

        conflicts += 1;
        out.push_str(&format!("{op}\n"));
        for (i, p) in have.iter().enumerate() {
            let mark = if desc[i] == desc[0] { " " } else { "!" };
            out.push_str(&format!(
                "  {:<16} {mark} params   {}\n",
                p.name, desc[i].params
            ));
            out.push_str(&format!(
                "  {:<16} {mark} operands {}\n",
                "", desc[i].operands
            ));
        }
        out.push('\n');
    }

    out.push_str(&format!(
        "{shared} op(s) declared by more than one plugin, {conflicts} disagree.\n"
    ));
    if conflicts > 0 {
        out.push_str(
            "The loader refuses the whole plugin on any one of these, so none of its rows\n\
             is reachable until they agree. docs/OPS.md is the contract.\n",
        );
    }
    (if conflicts > 0 { 1 } else { 0 }, out)
}

pub fn schemas_run<L>(args: &[String], mut load_fn: L) -> (i32, String, String)
where
    L: FnMut(&str) -> Result<LoadedPlugin, String>,
{
    if args.len() == 2 && (args[1] == "-h" || args[1] == "--help") {
        return (0, RAD_SCHEMAS_USAGE.to_owned(), String::new());
    }
    if args.len() < 2 {
        return (2, String::new(), RAD_SCHEMAS_USAGE.to_owned());
    }

    let mut pl = Vec::with_capacity(args.len() - 1);
    for path in &args[1..] {
        match load_fn(path) {
            Ok(loaded) => pl.push(loaded),
            Err(err) => return (1, String::new(), err),
        }
    }

    if pl.len() == 1 {
        return (0, format_single_plugin(&pl[0]), String::new());
    }
    let (code, out) = diff_plugins(&pl);
    (code, out, String::new())
}

/// Opens a kernel plugin without calling `dlclose` on return: ROCm HIP plugins (`libr4d.so`,
/// `libr3d.so`, `libhalo.so`, `glm.so`, `spechub.so`) register fat binaries with `libamdhip64`,
/// and unloading/reloading `libamdhip64` across successive `dlopen`/`dlclose` pairs in a GPU-less
/// process segfaults inside ROCm CLR. Keeping handles open until process exit matches the original
/// C++ `tools/rad_schemas.cpp`.
unsafe fn load_plugin(path: &str, abi_version: u32, abi_layout: u64) -> Result<LoadedPlugin, String> {
    let c_path = CString::new(path).map_err(|_| format!("{path}: invalid path\n"))?;
    let handle = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
    if handle.is_null() {
        let err = cstr_to_str(libc::dlerror());
        return Err(format!("dlopen({path}): {err}\n"));
    }

    let sym = |name: &[u8]| libc::dlsym(handle, name.as_ptr() as *const c_char);

    let abi_ptr = sym(b"rad_plugin_abi_version\0");
    let inf_ptr = sym(b"rad_plugin_info\0");
    let cnt_ptr = sym(b"rad_kernel_schema_count\0");
    let at_ptr = sym(b"rad_kernel_schema_at\0");
    if abi_ptr.is_null() || cnt_ptr.is_null() || at_ptr.is_null() {
        return Err(format!("{path}: not a kernel plugin\n"));
    }

    let abi_fn: unsafe extern "C" fn() -> u32 = std::mem::transmute(abi_ptr);
    let cnt_fn: unsafe extern "C" fn() -> c_int = std::mem::transmute(cnt_ptr);
    let at_fn: unsafe extern "C" fn(c_int) -> *const RadOpSchema = std::mem::transmute(at_ptr);

    let got_abi = abi_fn();
    if got_abi != abi_version {
        return Err(format!("{path}: ABI {got_abi}, this build is {abi_version}\n"));
    }

    // One version can name two layouts; refuse a mismatched fingerprint just like the engine.
    let layout_ptr = sym(b"rad_plugin_abi_layout\0");
    let layout_ok = if layout_ptr.is_null() {
        false
    } else {
        let layout_fn: unsafe extern "C" fn() -> u64 = std::mem::transmute(layout_ptr);
        layout_fn() == abi_layout
    };
    if !layout_ok {
        return Err(format!(
            "{path}: built against another layout of ABI {abi_version}, or exports no rad_plugin_abi_layout\n"
        ));
    }

    let name = if !inf_ptr.is_null() {
        let inf_fn: unsafe extern "C" fn() -> *const RadPluginInfo = std::mem::transmute(inf_ptr);
        let info = inf_fn();
        if !info.is_null() && !(*info).name.is_null() {
            cstr_to_str((*info).name).to_owned()
        } else {
            path.to_owned()
        }
    } else {
        path.to_owned()
    };

    let mut ops = BTreeMap::new();
    let n = cnt_fn();
    for i in 0..n {
        let s = at_fn(i);
        if !s.is_null() && !(*s).op.is_null() {
            let op = cstr_to_str((*s).op).to_owned();
            ops.insert(
                op,
                OpDesc {
                    params: params_of(&*s),
                    operands: operands_of(&*s),
                },
            );
        }
    }

    Ok(LoadedPlugin {
        name,
        path: path.to_owned(),
        ops,
    })
}

/// C ABI entry point for `rad-schemas`.
///
/// # Safety
/// `argv` must point to `argc` valid NUL-terminated C strings when `argc > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_schemas_main(
    argc: c_int,
    argv: *const *const c_char,
    abi_version: u32,
    abi_layout: u64,
) -> c_int {
    let mut args = Vec::with_capacity(argc.max(0) as usize);
    if !argv.is_null() && argc > 0 {
        // SAFETY: Caller guarantees `argv` has `argc` valid C string pointers.
        let raw = std::slice::from_raw_parts(argv, argc as usize);
        for &p in raw {
            args.push(cstr_to_str(p).to_owned());
        }
    }
    let (code, out, err) = schemas_run(&args, |path| load_plugin(path, abi_version, abi_layout));
    if !err.is_empty() {
        eprint!("{err}");
    }
    if !out.is_empty() {
        print!("{out}");
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::RAD_OPD_WEIGHT;

    #[test]
    fn params_of_and_operands_of_format_correctly() {
        let op_name = CString::new("gemm_nt").unwrap();
        let k_n = CString::new("N").unwrap();
        let k_k = CString::new("K").unwrap();
        let k_dt = CString::new("dtype").unwrap();
        let k_bs = CString::new("block_size").unwrap();
        let k_unk = CString::new("scale").unwrap();

        let params = [
            RadParamSchema {
                key: k_n.as_ptr(),
                param_type: RAD_P_INT as c_int,
                required: RAD_REQUIRED,
                role: 0,
            },
            RadParamSchema {
                key: k_k.as_ptr(),
                param_type: RAD_P_INT as c_int,
                required: RAD_OPTIONAL,
                role: 0,
            },
            RadParamSchema {
                key: k_dt.as_ptr(),
                param_type: RAD_P_STR as c_int,
                required: RAD_REQUIRED,
                role: 0,
            },
            RadParamSchema {
                key: k_bs.as_ptr(),
                param_type: RAD_P_INT as c_int,
                required: RAD_DERIVED,
                role: 0,
            },
            RadParamSchema {
                key: k_unk.as_ptr(),
                param_type: RAD_P_F64 as c_int,
                required: RAD_OPTIONAL,
                role: 0,
            },
        ];

        let o_x = CString::new("x").unwrap();
        let o_w = CString::new("w").unwrap();
        let o_acc = CString::new("acc").unwrap();
        let o_exp = CString::new("experts").unwrap();
        let o_out = CString::new("out").unwrap();

        let operands = [
            RadOpdSchema {
                name: o_x.as_ptr(),
                role: RAD_OPD_IN,
                optional: 0,
            },
            RadOpdSchema {
                name: o_w.as_ptr(),
                role: RAD_OPD_WEIGHT,
                optional: 0,
            },
            RadOpdSchema {
                name: o_acc.as_ptr(),
                role: RAD_OPD_INOUT,
                optional: 1,
            },
            RadOpdSchema {
                name: o_exp.as_ptr(),
                role: RAD_OPD_WTAB,
                optional: 0,
            },
            RadOpdSchema {
                name: o_out.as_ptr(),
                role: RAD_OPD_OUT,
                optional: 0,
            },
        ];

        let schema = RadOpSchema {
            op: op_name.as_ptr(),
            params: params.as_ptr(),
            n_params: params.len() as c_int,
            operands: operands.as_ptr(),
            n_operands: operands.len() as c_int,
            doc: std::ptr::null(),
        };

        assert_eq!(
            params_of(&schema),
            "N:int K:int/optional dtype:str block_size:int/derived scale:f64/optional"
        );
        assert_eq!(
            operands_of(&schema),
            "x:in w:weight acc:inout? experts:wtab out:out"
        );

        let empty = RadOpSchema {
            op: op_name.as_ptr(),
            params: std::ptr::null(),
            n_params: 0,
            operands: std::ptr::null(),
            n_operands: 0,
            doc: std::ptr::null(),
        };
        assert_eq!(params_of(&empty), "");
        assert_eq!(operands_of(&empty), "");
    }

    #[test]
    fn cli_usage_and_single_plugin_listing() {
        let (code, out, err) = schemas_run(&["rad-schemas".to_owned()], |_| unreachable!());
        assert_eq!(code, 2);
        assert_eq!(out, "");
        assert_eq!(err, RAD_SCHEMAS_USAGE);

        let (code, out, err) =
            schemas_run(&["rad-schemas".to_owned(), "--help".to_owned()], |_| unreachable!());
        assert_eq!(code, 0);
        assert_eq!(out, RAD_SCHEMAS_USAGE);
        assert_eq!(err, "");

        let (code, out, err) = schemas_run(&["rad-schemas".to_owned(), "libref.so".to_owned()], |p| {
            let mut ops = BTreeMap::new();
            ops.insert(
                "rmsnorm".to_owned(),
                OpDesc {
                    params: "N:int eps:f64".to_owned(),
                    operands: "x:in w:weight out:out".to_owned(),
                },
            );
            ops.insert(
                "add".to_owned(),
                OpDesc {
                    params: "N:int".to_owned(),
                    operands: "a:in b:in out:out".to_owned(),
                },
            );
            Ok(LoadedPlugin {
                name: "libref".to_owned(),
                path: p.to_owned(),
                ops,
            })
        });
        assert_eq!(code, 0);
        assert_eq!(err, "");
        assert_eq!(
            out,
            "libref -- 2 ops\n\n  add\n      params   N:int\n      operands a:in b:in out:out\n  rmsnorm\n      params   N:int eps:f64\n      operands x:in w:weight out:out\n"
        );
    }

    #[test]
    fn multi_plugin_diff_agreement_and_conflict_detection() {
        let mut ops_a = BTreeMap::new();
        ops_a.insert(
            "add".to_owned(),
            OpDesc {
                params: "N:int".to_owned(),
                operands: "a:in b:in out:out".to_owned(),
            },
        );
        ops_a.insert(
            "gemm".to_owned(),
            OpDesc {
                params: "N:int K:int".to_owned(),
                operands: "x:in w:weight out:out".to_owned(),
            },
        );
        ops_a.insert(
            "only_a".to_owned(),
            OpDesc {
                params: "".to_owned(),
                operands: "x:in".to_owned(),
            },
        );

        let mut ops_b = BTreeMap::new();
        ops_b.insert(
            "add".to_owned(),
            OpDesc {
                params: "N:int".to_owned(),
                operands: "a:in b:in out:out".to_owned(),
            },
        );
        ops_b.insert(
            "gemm".to_owned(),
            OpDesc {
                params: "N:int K:int".to_owned(),
                operands: "x:in w:weight out:out".to_owned(),
            },
        );

        let pl_agree = vec![
            LoadedPlugin {
                name: "libr4d".to_owned(),
                path: "libr4d.so".to_owned(),
                ops: ops_a.clone(),
            },
            LoadedPlugin {
                name: "libref".to_owned(),
                path: "libref.so".to_owned(),
                ops: ops_b.clone(),
            },
        ];
        let (code, out) = diff_plugins(&pl_agree);
        assert_eq!(code, 0);
        assert_eq!(out, "2 op(s) declared by more than one plugin, 0 disagree.\n");

        // Introduce disagreement on `gemm` in the second plugin and check hierarchy order + `!` marker.
        ops_b.insert(
            "gemm".to_owned(),
            OpDesc {
                params: "N:int K:int beta:f64/optional".to_owned(),
                operands: "x:in w:weight out:out".to_owned(),
            },
        );
        let pl_conflict = vec![
            LoadedPlugin {
                name: "libr4d".to_owned(),
                path: "libr4d.so".to_owned(),
                ops: ops_a,
            },
            LoadedPlugin {
                name: "libref".to_owned(),
                path: "libref.so".to_owned(),
                ops: ops_b,
            },
        ];
        let (code, out) = diff_plugins(&pl_conflict);
        assert_eq!(code, 1);
        assert_eq!(
            out,
            "gemm\n\
             \x20 libr4d             params   N:int K:int\n\
             \x20                    operands x:in w:weight out:out\n\
             \x20 libref           ! params   N:int K:int beta:f64/optional\n\
             \x20                  ! operands x:in w:weight out:out\n\n\
             2 op(s) declared by more than one plugin, 1 disagree.\n\
             The loader refuses the whole plugin on any one of these, so none of its rows\n\
             is reachable until they agree. docs/OPS.md is the contract.\n"
        );
    }

    #[test]
    fn load_error_propagates_with_exit_code_1() {
        let (code, out, err) = schemas_run(
            &["rad-schemas".to_owned(), "missing.so".to_owned()],
            |p| Err(format!("dlopen({p}): cannot open shared object file\n")),
        );
        assert_eq!(code, 1);
        assert_eq!(out, "");
        assert_eq!(err, "dlopen(missing.so): cannot open shared object file\n");
    }
}
