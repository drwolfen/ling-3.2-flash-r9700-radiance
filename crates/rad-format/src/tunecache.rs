//! Tuning cache parser and writer (`core/format/tunecache.{h,cpp}`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use rad_core::{RAD_E_FORMAT, RAD_E_INVAL, RAD_E_IO, RAD_OK};

/// One tuned kernel measurement row.
#[derive(Debug, Clone, PartialEq)]
pub struct TuneRow {
    pub kernel: String,
    pub plugin: String,
    pub choice: String,
    pub geom: String,
    pub us: f64,
    pub measured: String,
}

/// Machine-specific kernel tuning cache stored under `$RADIANCE_HOME/tune/<machine>.tune`.
#[derive(Debug, Clone, Default)]
pub struct TuneCache {
    machine: String,
    rows: Vec<TuneRow>,
    index: HashMap<String, usize>,
}

fn split_ws_only(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        while i < b.len() && (b[i] == b' ' || b[i] == b'\t') {
            i += 1;
        }
        let j = i;
        while i < b.len() && b[i] != b' ' && b[i] != b'\t' {
            i += 1;
        }
        if i > j {
            out.push(&s[j..i]);
        }
    }
    out
}

impl TuneCache {
    pub fn new(machine: impl Into<String>) -> Self {
        Self {
            machine: machine.into(),
            rows: Vec::new(),
            index: HashMap::new(),
        }
    }

    pub fn machine(&self) -> &str {
        &self.machine
    }

    pub fn set_machine(&mut self, machine: impl Into<String>) {
        self.machine = machine.into();
    }

    pub fn rows(&self) -> &[TuneRow] {
        &self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn rel_path(machine: &str) -> String {
        format!("tune/{machine}.tune")
    }

    pub fn path_for(radiance_home: &Path, machine: &str) -> PathBuf {
        radiance_home.join(Self::rel_path(machine))
    }

    /// Formats current UTC timestamp as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
    pub fn now_iso8601() -> String {
        let mut t: libc::time_t = 0;
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        let mut buf = [0u8; 32];
        // SAFETY: Valid stack pointers; format string is NUL-terminated ASCII.
        unsafe {
            libc::time(&mut t);
            libc::gmtime_r(&t, &mut tm);
            let n = libc::strftime(
                buf.as_mut_ptr() as *mut libc::c_char,
                buf.len(),
                c"%Y-%m-%dT%H:%M:%SZ".as_ptr(),
                &tm,
            );
            String::from_utf8_lossy(&buf[..n]).into_owned()
        }
    }

    /// Canonicalizes `(axis, value)` pairs into `key=value` comma-separated, sorted by string.
    pub fn canon_choice(c: &[(String, i64)]) -> String {
        let mut kv: Vec<String> = c.iter().map(|(k, v)| format!("{k}={v}")).collect();
        kv.sort();
        kv.join(",")
    }

    /// Parses a canonical `choice` string (`-` -> empty). Unparseable pairs are dropped.
    pub fn parse_choice(s: &str) -> Vec<(String, i64)> {
        let mut out = Vec::new();
        if s == "-" || s.is_empty() {
            return out;
        }
        for tok in s.split(',') {
            if let Some(eq) = tok.find('=') {
                if eq > 0 {
                    let key = &tok[..eq];
                    let val_s = &tok[eq + 1..];
                    if !val_s.is_empty() {
                        if let Ok(v) = val_s.parse::<i64>() {
                            out.push((key.to_string(), v));
                        }
                    }
                }
            }
        }
        out
    }

    /// Builds the composite lookup key using ASCII unit separator (`0x1f`).
    pub fn index_key(kernel: &str, plugin: &str, geom: &str) -> String {
        let mut s = String::with_capacity(kernel.len() + plugin.len() + geom.len() + 2);
        s.push_str(kernel);
        s.push('\x1f');
        s.push_str(plugin);
        s.push('\x1f');
        s.push_str(geom);
        s
    }

    pub fn find(&self, kernel: &str, plugin: &str, geom: &str) -> Option<&TuneRow> {
        let key = Self::index_key(kernel, plugin, geom);
        self.index.get(&key).map(|&idx| &self.rows[idx])
    }

    pub fn put(&mut self, row: TuneRow) {
        let key = Self::index_key(&row.kernel, &row.plugin, &row.geom);
        if let Some(&idx) = self.index.get(&key) {
            self.rows[idx] = row;
            return;
        }
        let idx = self.rows.len();
        self.index.insert(key, idx);
        self.rows.push(row);
    }

    /// Loads `$RADIANCE_HOME/tune/<machine>.tune`. Missing file returns `Ok(())` with empty rows.
    pub fn load(&mut self, radiance_home: &Path, machine: &str) -> Result<(), (i32, String)> {
        self.load_with_stats(radiance_home, machine).map(|_| ())
    }

    /// Like [`Self::load`], also returning the count of malformed rows skipped.
    pub fn load_with_stats(
        &mut self,
        radiance_home: &Path,
        machine: &str,
    ) -> Result<usize, (i32, String)> {
        self.rows.clear();
        self.index.clear();
        self.machine = machine.to_string();

        let path = Self::path_for(radiance_home, machine);
        let text = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err((RAD_E_IO, format!("{}: {e}", path.display()))),
        };
        self.load_text_stats(&text, machine, &path.display().to_string())
    }

    /// Parses tune cache contents from `text`.
    pub fn load_text(
        &mut self,
        text: &str,
        machine: &str,
        label: &str,
    ) -> Result<(), (i32, String)> {
        self.load_text_stats(text, machine, label).map(|_| ())
    }

    /// Like [`Self::load_text`], returning the count of malformed rows skipped.
    pub fn load_text_stats(
        &mut self,
        text: &str,
        machine: &str,
        label: &str,
    ) -> Result<usize, (i32, String)> {
        self.rows.clear();
        self.index.clear();
        self.machine = machine.to_string();

        let mut saw_magic = false;
        let mut bad = 0usize;
        for (idx, raw) in text.lines().enumerate() {
            let lineno = idx + 1;
            let s = raw.trim_end_matches(['\r', '\n']);
            if s.is_empty() || s.starts_with('#') {
                continue;
            }
            let tok = split_ws_only(s);
            if tok.is_empty() {
                continue;
            }
            if !saw_magic {
                if tok.len() != 2 || tok[0] != "radtune" {
                    return Err((
                        RAD_E_FORMAT,
                        format!("{label}:{lineno}: not a rad-tune cache (expected 'radtune 2')"),
                    ));
                }
                if tok[1] != "2" {
                    return Err((
                        RAD_E_FORMAT,
                        format!("{label}: cache format version {}, expected 2", tok[1]),
                    ));
                }
                saw_magic = true;
                continue;
            }
            if tok[0] == "machine" {
                if tok.len() >= 2 && tok[1] != machine {
                    return Err((
                        RAD_E_FORMAT,
                        format!(
                            "{label}: measured on '{}' but this machine is '{machine}'",
                            tok[1]
                        ),
                    ));
                }
                continue;
            }
            if tok.len() < 5 {
                bad += 1;
                continue;
            }
            let Ok(us) = tok[3].parse::<f64>() else {
                bad += 1;
                continue;
            };
            if !(us > 0.0) || !us.is_finite() {
                bad += 1;
                continue;
            }
            let choice = if tok[2] == "-" {
                String::new()
            } else {
                tok[2].to_string()
            };
            let measured = if tok[4] == "-" {
                String::new()
            } else {
                tok[4].to_string()
            };
            let geom = if tok.len() > 5 {
                tok[5..].join(" ")
            } else {
                String::new()
            };
            self.put(TuneRow {
                kernel: tok[0].to_string(),
                plugin: tok[1].to_string(),
                choice,
                geom,
                us,
                measured,
            });
        }

        if !saw_magic {
            return Err((
                RAD_E_FORMAT,
                format!("{label}: empty or missing the 'radtune 2' line"),
            ));
        }
        Ok(bad)
    }

    /// Atomically writes the cache to `$RADIANCE_HOME/tune/<machine>.tune` via `.tmp` + rename.
    pub fn save(&self, radiance_home: &Path) -> Result<(), (i32, String)> {
        let dir = radiance_home.join("tune");
        fs::create_dir_all(&dir).map_err(|e| (RAD_E_IO, format!("{}: {e}", dir.display())))?;

        let path = Self::path_for(radiance_home, &self.machine);
        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
        {
            let file =
                File::create(&tmp).map_err(|e| (RAD_E_IO, format!("{}: {e}", tmp.display())))?;
            let mut w = BufWriter::new(file);
            self.write_to(&mut w)
                .map_err(|e| (RAD_E_IO, format!("{}: {e}", tmp.display())))?;
            w.flush()
                .map_err(|e| (RAD_E_IO, format!("{}: {e}", tmp.display())))?;
        }
        fs::rename(&tmp, &path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            (
                RAD_E_IO,
                format!("{} -> {}: {e}", tmp.display(), path.display()),
            )
        })?;
        Ok(())
    }

    fn write_to<W: Write>(&self, w: &mut W) -> std::io::Result<()> {
        writeln!(w, "radtune 2")?;
        writeln!(w, "machine {}", self.machine)?;
        writeln!(w, "# kernel plugin choice us measured geometry")?;

        let mut sorted: Vec<&TuneRow> = self.rows.iter().collect();
        sorted.sort_by(|a, b| {
            a.kernel
                .cmp(&b.kernel)
                .then_with(|| a.plugin.cmp(&b.plugin))
                .then_with(|| a.geom.cmp(&b.geom))
        });

        for r in sorted {
            if r.kernel.contains(' ') || r.plugin.contains(' ') || r.choice.contains(' ') {
                continue;
            }
            let ch = if r.choice.is_empty() { "-" } else { &r.choice };
            let ms = if r.measured.is_empty() {
                "-"
            } else {
                &r.measured
            };
            writeln!(w, "{} {} {} {:.6} {} {}", r.kernel, r.plugin, ch, r.us, ms, r.geom)?;
        }
        Ok(())
    }
}

/// C ABI borrowed view of a [`TuneRow`].
#[repr(C)]
pub struct RadRustTuneRow {
    pub kernel: *const u8,
    pub kernel_len: usize,
    pub plugin: *const u8,
    pub plugin_len: usize,
    pub choice: *const u8,
    pub choice_len: usize,
    pub geom: *const u8,
    pub geom_len: usize,
    pub us: f64,
    pub measured: *const u8,
    pub measured_len: usize,
}

pub type RadRustTuneBytesCb = unsafe extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize);
pub type RadRustTuneChoicePairCb =
    unsafe extern "C" fn(ctx: *mut c_void, key: *const u8, key_len: usize, val: i64);
pub type RadRustTuneRowCb = unsafe extern "C" fn(ctx: *mut c_void, row: *const RadRustTuneRow);

unsafe fn write_err_buf(err: *mut u8, cap: usize, msg: &str) {
    if err.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), err, n);
    *err.add(n) = 0;
}

unsafe fn slice_utf8(ptr: *const u8, len: usize) -> std::borrow::Cow<'static, str> {
    if len == 0 || ptr.is_null() {
        return std::borrow::Cow::Borrowed("");
    }
    let bytes = std::slice::from_raw_parts(ptr, len);
    std::borrow::Cow::Owned(String::from_utf8_lossy(bytes).into_owned())
}

/// C ABI wrapper for [`TuneCache::rel_path`].
///
/// # Safety
/// `machine` must be valid for `machine_len` bytes when `machine_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tunecache_rel_path(
    machine: *const u8,
    machine_len: usize,
    on_bytes: Option<RadRustTuneBytesCb>,
    ctx: *mut c_void,
) {
    let Some(cb) = on_bytes else {
        return;
    };
    let m = slice_utf8(machine, machine_len);
    let s = TuneCache::rel_path(&m);
    cb(ctx, s.as_ptr(), s.len());
}

/// C ABI wrapper for [`TuneCache::path_for`].
///
/// # Safety
/// `home` and `machine` must be valid for their given byte lengths.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tunecache_path_for(
    home: *const u8,
    home_len: usize,
    machine: *const u8,
    machine_len: usize,
    on_bytes: Option<RadRustTuneBytesCb>,
    ctx: *mut c_void,
) {
    let Some(cb) = on_bytes else {
        return;
    };
    let h = slice_utf8(home, home_len);
    let m = slice_utf8(machine, machine_len);
    let p = format!("{h}/{}", TuneCache::rel_path(&m));
    cb(ctx, p.as_ptr(), p.len());
}

/// C ABI wrapper for [`TuneCache::now_iso8601`]. Writes NUL-terminated string to `out` and returns
/// byte length excluding NUL.
///
/// # Safety
/// `out` must be writable for `cap` bytes when `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tunecache_now_iso8601(out: *mut u8, cap: usize) -> usize {
    if out.is_null() || cap == 0 {
        return 0;
    }
    let s = TuneCache::now_iso8601();
    let n = s.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(s.as_bytes().as_ptr(), out, n);
    *out.add(n) = 0;
    n
}

/// C ABI wrapper for [`TuneCache::canon_choice`].
///
/// # Safety
/// `keys`, `key_lens`, `vals` must each hold `n` valid entries when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tunecache_canon_choice(
    keys: *const *const u8,
    key_lens: *const usize,
    vals: *const i64,
    n: usize,
    on_bytes: Option<RadRustTuneBytesCb>,
    ctx: *mut c_void,
) {
    let Some(cb) = on_bytes else {
        return;
    };
    let mut pairs = Vec::with_capacity(n);
    if n > 0 && !keys.is_null() && !key_lens.is_null() && !vals.is_null() {
        let ks = std::slice::from_raw_parts(keys, n);
        let kls = std::slice::from_raw_parts(key_lens, n);
        let vs = std::slice::from_raw_parts(vals, n);
        for i in 0..n {
            pairs.push((slice_utf8(ks[i], kls[i]).into_owned(), vs[i]));
        }
    }
    let s = TuneCache::canon_choice(&pairs);
    cb(ctx, s.as_ptr(), s.len());
}

/// C ABI wrapper for [`TuneCache::parse_choice`].
///
/// # Safety
/// `s` must be valid for `s_len` bytes when `s_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tunecache_parse_choice(
    s: *const u8,
    s_len: usize,
    on_pair: Option<RadRustTuneChoicePairCb>,
    ctx: *mut c_void,
) {
    let Some(cb) = on_pair else {
        return;
    };
    let txt = slice_utf8(s, s_len);
    for (k, v) in TuneCache::parse_choice(&txt) {
        cb(ctx, k.as_ptr(), k.len(), v);
    }
}

/// C ABI wrapper for [`TuneCache::load_with_stats`].
///
/// # Safety
/// `home`, `machine` must be valid for their byte lengths; `on_row` must be valid.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tunecache_load(
    home: *const u8,
    home_len: usize,
    machine: *const u8,
    machine_len: usize,
    on_row: Option<RadRustTuneRowCb>,
    ctx: *mut c_void,
    out_bad: *mut usize,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    if !out_bad.is_null() {
        *out_bad = 0;
    }
    let Some(cb) = on_row else {
        return RAD_E_INVAL;
    };
    let h = slice_utf8(home, home_len);
    let m = slice_utf8(machine, machine_len);
    let mut tc = TuneCache::default();
    match tc.load_with_stats(Path::new(&*h), &m) {
        Ok(bad) => {
            if !out_bad.is_null() {
                *out_bad = bad;
            }
            for r in tc.rows() {
                let cr = RadRustTuneRow {
                    kernel: r.kernel.as_ptr(),
                    kernel_len: r.kernel.len(),
                    plugin: r.plugin.as_ptr(),
                    plugin_len: r.plugin.len(),
                    choice: r.choice.as_ptr(),
                    choice_len: r.choice.len(),
                    geom: r.geom.as_ptr(),
                    geom_len: r.geom.len(),
                    us: r.us,
                    measured: r.measured.as_ptr(),
                    measured_len: r.measured.len(),
                };
                cb(ctx, &cr);
            }
            RAD_OK
        }
        Err((code, msg)) => {
            write_err_buf(err, err_cap, &msg);
            code
        }
    }
}

/// C ABI wrapper for [`TuneCache::save`].
///
/// # Safety
/// `rows` must point to `n_rows` valid [`RadRustTuneRow`] items when `n_rows > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_tunecache_save(
    home: *const u8,
    home_len: usize,
    machine: *const u8,
    machine_len: usize,
    rows: *const RadRustTuneRow,
    n_rows: usize,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    if n_rows > 0 && rows.is_null() {
        return RAD_E_INVAL;
    }
    let h = slice_utf8(home, home_len);
    let m = slice_utf8(machine, machine_len);
    let mut tc = TuneCache::new(m.into_owned());
    if n_rows > 0 {
        for r in std::slice::from_raw_parts(rows, n_rows) {
            tc.put(TuneRow {
                kernel: slice_utf8(r.kernel, r.kernel_len).into_owned(),
                plugin: slice_utf8(r.plugin, r.plugin_len).into_owned(),
                choice: slice_utf8(r.choice, r.choice_len).into_owned(),
                geom: slice_utf8(r.geom, r.geom_len).into_owned(),
                us: r.us,
                measured: slice_utf8(r.measured, r.measured_len).into_owned(),
            });
        }
    }
    match tc.save(Path::new(&*h)) {
        Ok(()) => RAD_OK,
        Err((code, msg)) => {
            write_err_buf(err, err_cap, &msg);
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_canon_and_parse_roundtrip() {
        let pairs = vec![
            ("sk".to_string(), 8),
            ("mb".to_string(), 3),
            ("npw".to_string(), 4),
        ];
        let s = TuneCache::canon_choice(&pairs);
        assert_eq!(s, "mb=3,npw=4,sk=8");
        let parsed = TuneCache::parse_choice(&s);
        assert_eq!(
            parsed,
            vec![
                ("mb".to_string(), 3),
                ("npw".to_string(), 4),
                ("sk".to_string(), 8),
            ]
        );
        // Unparseable pairs dropped silently.
        assert_eq!(
            TuneCache::parse_choice("a=1,bad,b=notnum,c=2"),
            vec![("a".to_string(), 1), ("c".to_string(), 2)]
        );
        assert!(TuneCache::parse_choice("-").is_empty());
    }

    #[test]
    fn save_and_load_roundtrip() {
        let dir = PathBuf::from(format!("/tmp/rad_tune_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let mut tc = TuneCache::new("gfx942-x1-MI300X");
        tc.put(TuneRow {
            kernel: "gemm_f16".to_string(),
            plugin: "rocblas".to_string(),
            choice: "mb=2,sk=4".to_string(),
            geom: "K=4096 M=16 N=4096".to_string(),
            us: 12.345678,
            measured: "2026-12-08T09:00:00Z".to_string(),
        });
        tc.put(TuneRow {
            kernel: "rmsnorm".to_string(),
            plugin: "builtin".to_string(),
            choice: String::new(),
            geom: "K=4096 M=1".to_string(),
            us: 3.5,
            measured: String::new(),
        });
        tc.save(&dir).unwrap();

        let mut loaded = TuneCache::default();
        loaded.load(&dir, "gfx942-x1-MI300X").unwrap();
        assert_eq!(loaded.rows().len(), 2);

        let r1 = loaded
            .find("gemm_f16", "rocblas", "K=4096 M=16 N=4096")
            .unwrap();
        assert_eq!(r1.choice, "mb=2,sk=4");
        assert!((r1.us - 12.345678).abs() < 1e-6);
        assert_eq!(r1.measured, "2026-12-08T09:00:00Z");

        let r2 = loaded.find("rmsnorm", "builtin", "K=4096 M=1").unwrap();
        assert_eq!(r2.choice, "");
        assert_eq!(r2.measured, "");

        // Wrong machine rejected.
        let mut wrong = TuneCache::default();
        let err = wrong.load(&dir, "other-machine").err();
        // Missing file for other-machine returns Ok(()) empty; test load_text for mismatch:
        assert!(err.is_none());
        let txt = fs::read_to_string(TuneCache::path_for(&dir, "gfx942-x1-MI300X")).unwrap();
        let err2 = wrong.load_text(&txt, "other-machine", "mismatch").unwrap_err();
        assert_eq!(err2.0, RAD_E_FORMAT);

        let _ = fs::remove_dir_all(&dir);
    }
}
