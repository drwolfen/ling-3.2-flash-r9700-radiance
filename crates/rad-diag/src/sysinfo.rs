//! Pure Rust `/proc` and `/sys` hardware/host fact collector under an arbitrary root path.
//!
//! Mirrors `core/diag/sysinfo.cpp` so both live Linux systems (`root = ""`) and mock directory
//! trees in tests are parsed identically without shelling out to external tools.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_void, CStr};
use std::fs;
use std::os::raw::c_char;
use std::path::{Component, Path};

/// Busy percentage above which a link below its maximum is not idle parking.
pub const K_BUSY_PERCENT: i32 = 30;

/// One PCIe link between the root port and a card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PciHop {
    pub bdf: String,
    pub cur_speed: String,
    pub max_speed: String,
    pub cur_width: i32,
    pub max_width: i32,
}

impl Default for PciHop {
    fn default() -> Self {
        Self {
            bdf: String::new(),
            cur_speed: String::new(),
            max_speed: String::new(),
            cur_width: -1,
            max_width: -1,
        }
    }
}

/// Hardware and driver facts for a single display-class PCI device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardFacts {
    pub bdf: String,
    pub vendor: String,
    pub pci_device: String,
    pub driver: String,
    pub drm: String,
    pub gfx: String,
    pub simd: i32,
    pub numa_node: i32,
    pub vram_total: i64,
    pub vram_visible: i64,
    pub busy_percent: i32,
    pub runtime_status: String,
    pub runtime_control: String,
    pub iommu_type: String,
    pub chain: Vec<PciHop>,
    pub dpm_pcie: Vec<String>,
    pub dpm_pcie_cur: i32,
    pub sclk: String,
    pub mclk: String,
    pub power_cap_uw: i64,
    pub power_cap_default_uw: i64,
    pub power_cap_max_uw: i64,
    pub vddgfx_offset: String,
    pub integrated: bool,
    pub name: String,
    pub rank: i32,
    pub device: i32,
    pub dma: String,
}

impl Default for CardFacts {
    fn default() -> Self {
        Self {
            bdf: String::new(),
            vendor: String::new(),
            pci_device: String::new(),
            driver: String::new(),
            drm: String::new(),
            gfx: String::new(),
            simd: -1,
            numa_node: -1,
            vram_total: -1,
            vram_visible: -1,
            busy_percent: -1,
            runtime_status: String::new(),
            runtime_control: String::new(),
            iommu_type: String::new(),
            chain: Vec::new(),
            dpm_pcie: Vec::new(),
            dpm_pcie_cur: -1,
            sclk: String::new(),
            mclk: String::new(),
            power_cap_uw: -1,
            power_cap_default_uw: -1,
            power_cap_max_uw: -1,
            vddgfx_offset: String::new(),
            integrated: false,
            name: String::new(),
            rank: -1,
            device: -1,
            dma: String::new(),
        }
    }
}

/// Host OS, CPU, memory, kernel parameter, and cgroup facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostFacts {
    pub cpu_model: String,
    pub cores: i32,
    pub threads: i32,
    pub mem_total: i64,
    pub mem_available: i64,
    pub swap_total: i64,
    pub swap_free: i64,
    pub kernel: String,
    pub distro: String,
    pub container: String,
    pub cgroup_mem_limit: i64,
    pub memlock_soft: i64,
    pub thp_enabled: String,
    pub thp_defrag: String,
    pub thp_shmem: String,
    pub iommu: String,
    pub iommu_why: String,
    pub cmdline: String,
    pub ttm_pages_limit: i64,
    pub page_size: i64,
    pub cwsr_enable: i32,
    pub io_uring: String,
    pub cpu_governor: String,
    pub cpu_epp: String,
    pub cpu_driver: String,
    pub runtime: String,
    pub media: String,
}

impl Default for HostFacts {
    fn default() -> Self {
        Self {
            cpu_model: String::new(),
            cores: -1,
            threads: -1,
            mem_total: -1,
            mem_available: -1,
            swap_total: -1,
            swap_free: -1,
            kernel: String::new(),
            distro: String::new(),
            container: String::new(),
            cgroup_mem_limit: -1,
            memlock_soft: -1,
            thp_enabled: String::new(),
            thp_defrag: String::new(),
            thp_shmem: String::new(),
            iommu: String::new(),
            iommu_why: String::new(),
            cmdline: String::new(),
            ttm_pages_limit: -1,
            page_size: 4096,
            cwsr_enable: -1,
            io_uring: String::new(),
            cpu_governor: String::new(),
            cpu_epp: String::new(),
            cpu_driver: String::new(),
            runtime: String::new(),
            media: String::new(),
        }
    }
}

/// Point-in-time telemetry sample for a card between runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardSample {
    pub bdf: String,
    pub edge_mc: i64,
    pub junction_mc: i64,
    pub mem_mc: i64,
    pub power_uw: i64,
    pub perf_level: String,
    pub sclk_cur: String,
    pub mclk_cur: String,
    pub busy_percent: i32,
}

impl Default for CardSample {
    fn default() -> Self {
        Self {
            bdf: String::new(),
            edge_mc: -1,
            junction_mc: -1,
            mem_mc: -1,
            power_uw: -1,
            perf_level: String::new(),
            sclk_cur: String::new(),
            mclk_cur: String::new(),
            busy_percent: -1,
        }
    }
}

/// Collected machine facts: host plus every visible display-class PCI device.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Facts {
    pub host: HostFacts,
    pub cards: Vec<CardFacts>,
}

fn slurp(path: &Path) -> String {
    match fs::read(path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(_) => String::new(),
    }
}

fn trim_ws(s: &str) -> &str {
    s.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r'))
}

fn line(path: &Path) -> String {
    let s = slurp(path);
    let first = s.split('\n').next().unwrap_or("");
    trim_ws(first).to_string()
}

/// Parses a signed 64-bit integer with C `strtoll(..., 0)` base semantics.
fn parse_c_int(s: &str) -> Option<i64> {
    let s = trim_ws(s);
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let (radix, digits_src) = if let Some(r) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        (16u32, r)
    } else if let Some(r) = rest.strip_prefix('0') {
        if r.bytes().next().is_some_and(|b| matches!(b, b'0'..=b'7')) {
            (8u32, rest)
        } else {
            (10u32, rest)
        }
    } else {
        (10u32, rest)
    };
    let end = digits_src
        .find(|c: char| !c.is_digit(radix))
        .unwrap_or(digits_src.len());
    if end == 0 {
        return None;
    }
    let mag = i64::from_str_radix(&digits_src[..end], radix).ok()?;
    Some(if neg { mag.wrapping_neg() } else { mag })
}

fn num(path: &Path, dflt: i64) -> i64 {
    let s = line(path);
    parse_c_int(&s).unwrap_or(dflt)
}

/// Extracts the `[selected]` token from a sysfs choice attribute (e.g. `"always [madvise] never"`).
fn selected(path: &Path) -> String {
    let s = line(path);
    if let (Some(a), Some(b)) = (s.find('['), s.find(']')) {
        if b >= a {
            return s[a + 1..b].to_string();
        }
    }
    s
}

fn list_dir(dir: &Path) -> Vec<String> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        if let Some(name) = entry.file_name().to_str() {
            out.push(name.to_string());
        }
    }
    out.sort();
    out
}

fn join_root(root: &str, rel: &str) -> std::path::PathBuf {
    let trimmed = root.trim_end_matches('/');
    let mut full = String::with_capacity(trimmed.len() + rel.len());
    full.push_str(trimmed);
    full.push_str(rel);
    std::path::PathBuf::from(full)
}

/// Returns `true` when `s` is a canonical 12-character PCI bus/device/function (`0000:03:00.0`).
pub fn is_bdf(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 12 {
        return false;
    }
    b[4] == b':'
        && b[7] == b':'
        && b[10] == b'.'
        && b[0..4].iter().all(u8::is_ascii_hexdigit)
        && b[5..7].iter().all(u8::is_ascii_hexdigit)
        && b[8..10].iter().all(u8::is_ascii_hexdigit)
        && b[11].is_ascii_hexdigit()
}

/// Parses a sysfs PCIe speed string (e.g. `"32.0 GT/s PCIe"`) into GT/s; returns `0.0` if invalid.
pub fn link_gts(speed: &str) -> f64 {
    let s = speed.trim_start();
    if s.is_empty() {
        return 0.0;
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let mut saw_digit = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        saw_digit = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
    }
    if !saw_digit {
        return 0.0;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let exp_start = i;
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let digit_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == digit_start {
            i = exp_start;
        }
    }
    s[..i].parse::<f64>().unwrap_or(0.0)
}

/// Formats a sysfs link speed and lane width into `"32.0 GT/s x16"`; `"?"` when speed is unknown.
pub fn link_text(speed: &str, width: i32) -> String {
    let mut s = match speed.find(" PCIe") {
        Some(p) => &speed[..p],
        None => speed,
    };
    if s.is_empty() {
        s = "?";
    }
    if width > 0 {
        format!("{s} x{width}")
    } else {
        s.to_string()
    }
}

/// Formats microwatts as `"300 W"`, or `"unknown"` when negative.
pub fn watts_text(uw: i64) -> String {
    if uw < 0 {
        "unknown".to_string()
    } else {
        format!("{} W", uw / 1_000_000)
    }
}

/// Parses `pp_dpm_*` file contents into `"lo-hi MHz"` (e.g. `"500-2350 MHz"`), or `""` if empty.
pub(crate) fn parse_dpm_range(content: &str) -> String {
    let mut lo: Option<i64> = None;
    let mut hi: i64 = -1;
    for l in content.lines() {
        let after = match l.find(':') {
            Some(c) => &l[c + 1..],
            None => l,
        };
        let Some(v) = parse_leading_base10(after) else {
            continue;
        };
        if v <= 0 {
            continue;
        }
        lo = Some(lo.map_or(v, |cur| cur.min(v)));
        if v > hi {
            hi = v;
        }
    }
    match lo {
        Some(l) => format!("{l}-{hi} MHz"),
        None => String::new(),
    }
}

fn parse_leading_base10(s: &str) -> Option<i64> {
    let s = s.trim_start();
    let bytes = s.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let start_digits = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == start_digits {
        return None;
    }
    s[..i].parse::<i64>().ok()
}

/// Reads a `pp_dpm_*` sysfs file and returns `"lo-hi MHz"`, or `""` when absent or empty.
pub fn dpm_range(path: impl AsRef<Path>) -> String {
    parse_dpm_range(&slurp(path.as_ref()))
}

fn read_card(root: &str, bdf: &str, pm: bool) -> CardFacts {
    let mut c = CardFacts {
        bdf: bdf.to_string(),
        ..CardFacts::default()
    };
    let dev = join_root(root, &format!("/sys/bus/pci/devices/{bdf}"));
    c.vendor = line(&dev.join("vendor"));
    c.pci_device = line(&dev.join("device"));
    if let Ok(drv) = fs::read_link(dev.join("driver")) {
        if let Some(name) = drv.file_name().and_then(|n| n.to_str()) {
            c.driver = name.to_string();
        }
    }
    c.numa_node = num(&dev.join("numa_node"), -1) as i32;
    c.runtime_status = line(&dev.join("power/runtime_status"));
    c.runtime_control = line(&dev.join("power/control"));
    c.iommu_type = line(&dev.join("iommu_group/type"));
    for d in list_dir(&dev.join("drm")) {
        if let Some(rest) = d.strip_prefix("card") {
            if rest.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
                c.drm = d;
            }
        }
    }

    let make_hop = |at: &Path, hop_bdf: &str| PciHop {
        bdf: hop_bdf.to_string(),
        cur_speed: line(&at.join("current_link_speed")),
        max_speed: line(&at.join("max_link_speed")),
        cur_width: num(&at.join("current_link_width"), -1) as i32,
        max_width: num(&at.join("max_link_width"), -1) as i32,
    };

    if let Ok(real) = fs::canonicalize(&dev) {
        for comp in real.components() {
            if let Component::Normal(os) = comp {
                if let Some(p) = os.to_str() {
                    if is_bdf(p) {
                        let hop_path = join_root(root, &format!("/sys/bus/pci/devices/{p}"));
                        c.chain.push(make_hop(&hop_path, p));
                    }
                }
            }
        }
    }
    if c.chain.is_empty() {
        c.chain.push(make_hop(&dev, bdf));
    }

    c.vram_total = num(&dev.join("mem_info_vram_total"), -1);
    c.vram_visible = num(&dev.join("mem_info_vis_vram_total"), -1);
    if !pm {
        return c;
    }

    c.busy_percent = num(&dev.join("gpu_busy_percent"), -1) as i32;
    for raw in slurp(&dev.join("pp_dpm_pcie")).lines() {
        let trimmed = trim_ws(raw);
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains('*') {
            c.dpm_pcie_cur = c.dpm_pcie.len() as i32;
        }
        let cleaned: String = trimmed.chars().filter(|&ch| ch != '*').collect();
        c.dpm_pcie.push(trim_ws(&cleaned).to_string());
    }
    c.sclk = dpm_range(dev.join("pp_dpm_sclk"));
    c.mclk = dpm_range(dev.join("pp_dpm_mclk"));

    for h in list_dir(&dev.join("hwmon")) {
        let hp = dev.join("hwmon").join(h);
        if !hp.join("power1_cap").exists() {
            continue;
        }
        c.power_cap_uw = num(&hp.join("power1_cap"), -1);
        c.power_cap_default_uw = num(&hp.join("power1_cap_default"), -1);
        c.power_cap_max_uw = num(&hp.join("power1_cap_max"), -1);
        break;
    }

    let od = slurp(&dev.join("pp_od_clk_voltage"));
    const OD_KEY: &str = "OD_VDDGFX_OFFSET:";
    if let Some(at) = od.find(OD_KEY) {
        if let Some(v) = parse_leading_base10(&od[at + OD_KEY.len()..]) {
            c.vddgfx_offset = format!("{v} mV");
        }
    }

    c
}

fn read_kfd(root: &str, cards: &mut [CardFacts]) {
    let nodes = join_root(root, "/sys/class/kfd/kfd/topology/nodes");
    for n in list_dir(&nodes) {
        let mut loc: i64 = -1;
        let mut dom: i64 = 0;
        let mut gfx: i64 = 0;
        let mut simd: i64 = -1;
        for l in slurp(&nodes.join(n).join("properties")).lines() {
            let Some(sp) = l.find([' ', '\t']) else {
                continue;
            };
            let k = &l[..sp];
            let target = match k {
                "location_id" => &mut loc,
                "domain" => &mut dom,
                "gfx_target_version" => &mut gfx,
                "simd_count" => &mut simd,
                _ => continue,
            };
            if let Ok(v) = l[sp + 1..].trim().parse::<i64>() {
                *target = v;
            }
        }
        if gfx <= 0 || loc < 0 {
            continue;
        }
        let bdf = format!(
            "{:04x}:{:02x}:{:02x}.{:x}",
            dom,
            (loc >> 8) & 0xff,
            (loc >> 3) & 0x1f,
            loc & 7
        );
        let gfx_str = format!("gfx{}{:x}{:x}", gfx / 10000, (gfx / 100) % 100, gfx % 100);
        for c in cards.iter_mut() {
            if c.bdf == bdf {
                c.gfx = gfx_str.clone();
                c.simd = simd as i32;
            }
        }
    }
}

fn tighter(a: i64, b: i64) -> i64 {
    if a >= 0 && b >= 0 {
        a.min(b)
    } else if a >= 0 || b >= 0 {
        a.max(b)
    } else if a == -2 || b == -2 {
        -2
    } else {
        -1
    }
}

fn cgroup_limit(mount: &Path, mut rel: &str, file: &str) -> i64 {
    let mut lim = -1i64;
    rel = rel.trim_end_matches('/');
    loop {
        let path = if rel.is_empty() {
            mount.join(file)
        } else {
            let sub = rel.trim_start_matches('/');
            mount.join(sub).join(file)
        };
        let v = line(&path);
        if v == "max" {
            lim = tighter(lim, -2);
        } else if !v.is_empty() {
            if let Ok(n) = v.parse::<i64>() {
                if n >= 0 {
                    let val = if n >= (1i64 << 62) { -2 } else { n };
                    lim = tighter(lim, val);
                }
            }
        }
        if rel.is_empty() {
            break;
        }
        match rel.rfind('/') {
            Some(up) => rel = &rel[..up],
            None => rel = "",
        }
    }
    lim
}

fn read_host(root: &str, h: &mut HostFacts) {
    let mut cores = BTreeSet::new();
    let mut phys = String::new();
    let mut threads = 0i32;
    for l in slurp(&join_root(root, "/proc/cpuinfo")).lines() {
        let Some(c) = l.find(':') else {
            continue;
        };
        let k = trim_ws(&l[..c]);
        let v = trim_ws(&l[c + 1..]);
        match k {
            "processor" => threads += 1,
            "model name" if h.cpu_model.is_empty() => h.cpu_model = v.to_string(),
            "physical id" => phys = v.to_string(),
            "core id" => {
                cores.insert((phys.clone(), v.to_string()));
            }
            _ => {}
        }
    }
    if threads > 0 {
        h.threads = threads;
    }
    if !cores.is_empty() {
        h.cores = cores.len() as i32;
    }

    for l in slurp(&join_root(root, "/proc/meminfo")).lines() {
        let mut it = l.split_whitespace();
        let (Some(k), Some(v_str)) = (it.next(), it.next()) else {
            continue;
        };
        let Ok(v) = v_str.parse::<i64>() else {
            continue;
        };
        let b = v.saturating_mul(1024);
        match k {
            "MemTotal:" => h.mem_total = b,
            "MemAvailable:" => h.mem_available = b,
            "SwapTotal:" => h.swap_total = b,
            "SwapFree:" => h.swap_free = b,
            _ => {}
        }
    }

    h.kernel = line(&join_root(root, "/proc/sys/kernel/osrelease"));
    for l in slurp(&join_root(root, "/etc/os-release")).lines() {
        if let Some(rest) = l.strip_prefix("PRETTY_NAME=") {
            let trimmed = rest.trim();
            h.distro = if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
                trimmed[1..trimmed.len() - 1].to_string()
            } else {
                trimmed.to_string()
            };
        }
    }

    if join_root(root, "/.dockerenv").exists() {
        h.container = "docker".to_string();
    } else if join_root(root, "/run/.containerenv").exists() {
        h.container = "podman".to_string();
    } else {
        let cg = slurp(&join_root(root, "/proc/1/cgroup"));
        if cg.contains("docker") {
            h.container = "docker".to_string();
        } else if cg.contains("kubepods") {
            h.container = "kubernetes".to_string();
        } else if cg.contains("containerd") {
            h.container = "containerd".to_string();
        }
    }

    let mut cg_lim = -1i64;
    for l in slurp(&join_root(root, "/proc/self/cgroup")).lines() {
        let v = if let Some(rel) = l.strip_prefix("0::") {
            cgroup_limit(&join_root(root, "/sys/fs/cgroup"), rel, "memory.max")
        } else if let Some(idx) = l.find(":memory:") {
            cgroup_limit(
                &join_root(root, "/sys/fs/cgroup/memory"),
                &l[idx + 8..],
                "memory.limit_in_bytes",
            )
        } else {
            -1
        };
        cg_lim = tighter(cg_lim, v);
    }
    h.cgroup_mem_limit = cg_lim;

    let thp = join_root(root, "/sys/kernel/mm/transparent_hugepage");
    h.thp_enabled = selected(&thp.join("enabled"));
    h.thp_defrag = selected(&thp.join("defrag"));
    h.thp_shmem = selected(&thp.join("shmem_enabled"));

    const KEEP_CMDLINE: [&str; 10] = [
        "iommu",
        "amd_iommu",
        "intel_iommu",
        "amdgpu.",
        "ttm.",
        "transparent_hugepage",
        "hugepages",
        "pcie_aspm",
        "pci=",
        "default_hugepagesz",
    ];
    let cmdline_raw = line(&join_root(root, "/proc/cmdline"));
    let kept: Vec<&str> = cmdline_raw
        .split_whitespace()
        .filter(|t| KEEP_CMDLINE.iter().any(|k| t.starts_with(k)))
        .collect();
    h.cmdline = kept.join(" ");

    let any_iommu = !list_dir(&join_root(root, "/sys/class/iommu")).is_empty();
    let groups = !list_dir(&join_root(root, "/sys/kernel/iommu_groups")).is_empty();
    let cl = format!(" {} ", h.cmdline);
    if !any_iommu && !groups {
        h.iommu = "off".to_string();
        h.iommu_why = "no IOMMU is registered (/sys/class/iommu is empty)".to_string();
    } else if cl.contains(" iommu=pt ")
        || cl.contains(" amd_iommu=pt ")
        || cl.contains(" intel_iommu=pt ")
    {
        h.iommu = "passthrough".to_string();
        h.iommu_why = "iommu=pt on the kernel command line".to_string();
    } else if cl.contains("iommu=off") {
        h.iommu = "off".to_string();
        h.iommu_why = "the kernel command line turns it off".to_string();
    } else {
        h.iommu = "unknown".to_string();
        h.iommu_why =
            "an IOMMU is present; its mode is read from the cards' groups below".to_string();
    }

    let mut ttm_lim = num(&join_root(root, "/sys/module/ttm/parameters/pages_limit"), -1);
    if ttm_lim == 0 && h.mem_total > 0 {
        ttm_lim = h.mem_total / 2 / h.page_size;
    }
    h.ttm_pages_limit = ttm_lim;

    h.cwsr_enable = num(
        &join_root(root, "/sys/module/amdgpu/parameters/cwsr_enable"),
        -1,
    ) as i32;

    h.io_uring = match num(&join_root(root, "/proc/sys/kernel/io_uring_disabled"), -1) {
        0 => "available",
        1 => "restricted to a group (io_uring_disabled 1)",
        2 => "refused (io_uring_disabled 2)",
        _ => "unknown",
    }
    .to_string();

    let cpu = join_root(root, "/sys/devices/system/cpu/cpu0/cpufreq");
    h.cpu_governor = line(&cpu.join("scaling_governor"));
    h.cpu_epp = line(&cpu.join("energy_performance_preference"));
    h.cpu_driver = line(&cpu.join("scaling_driver"));
}

/// Reads `/proc` and `/sys` under `root` (`""` is the live system).
///
/// Unreadable or missing fields are left at their unknown defaults (`""` or `-1`). When
/// `managed` is `Some(list)`, power-management attributes (which wake suspended GPUs via SMU)
/// are only read for BDFs in `list`; `None` reads them for every card.
pub fn collect(root: &str, managed: Option<&[&str]>) -> Facts {
    let mut f = Facts::default();
    if root.is_empty() {
        // SAFETY: `sysconf(_SC_PAGE_SIZE)` is thread-safe and takes no pointers.
        let ps = unsafe { libc::sysconf(libc::_SC_PAGE_SIZE) };
        if ps > 0 {
            f.host.page_size = ps as i64;
        }
    }
    read_host(root, &mut f.host);

    let pci_dir = join_root(root, "/sys/bus/pci/devices");
    for d in list_dir(&pci_dir) {
        let cls = line(&pci_dir.join(&d).join("class"));
        if !cls.starts_with("0x03") {
            continue;
        }
        let pm = match managed {
            None => true,
            Some(list) => list.iter().any(|&m| m == d),
        };
        f.cards.push(read_card(root, &d, pm));
    }

    read_kfd(root, &mut f.cards);

    let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for c in &f.cards {
        if !c.iommu_type.is_empty() {
            by.entry(c.iommu_type.clone())
                .or_default()
                .push(c.bdf.clone());
        }
    }
    if by.len() == 1 {
        let (t, _) = by.iter().next().expect("checked len == 1");
        f.host.iommu = if t == "identity" {
            "passthrough"
        } else {
            "translated"
        }
        .to_string();
        f.host.iommu_why = format!("the display devices' IOMMU groups are of type {t}");
    } else if by.len() > 1 {
        f.host.iommu = "mixed".to_string();
        f.host.iommu_why = by
            .iter()
            .map(|(t, bdfs)| format!("{t} for {}", bdfs.join(", ")))
            .collect::<Vec<_>>()
            .join("; ");
    }

    f
}

/// Samples point-in-time temperatures, power draw, clocks, and busy percent for `bdfs` under `root`.
pub fn sample_cards(root: &str, bdfs: &[&str]) -> Vec<CardSample> {
    let current_dpm = |path: &Path| -> String {
        for l in slurp(path).lines() {
            if !l.contains('*') {
                continue;
            }
            let cleaned: String = l.chars().filter(|&ch| ch != '*').collect();
            let after = match cleaned.find(':') {
                Some(colon) => &cleaned[colon + 1..],
                None => &cleaned,
            };
            return trim_ws(after).to_string();
        }
        String::new()
    };

    let mut out = Vec::with_capacity(bdfs.len());
    for &bdf in bdfs {
        let dev = join_root(root, &format!("/sys/bus/pci/devices/{bdf}"));
        let mut s = CardSample {
            bdf: bdf.to_string(),
            perf_level: line(&dev.join("power_dpm_force_performance_level")),
            sclk_cur: current_dpm(&dev.join("pp_dpm_sclk")),
            mclk_cur: current_dpm(&dev.join("pp_dpm_mclk")),
            busy_percent: num(&dev.join("gpu_busy_percent"), -1) as i32,
            ..CardSample::default()
        };

        for h in list_dir(&dev.join("hwmon")) {
            let hp = dev.join("hwmon").join(h);
            for t in 1..=8 {
                let v = num(&hp.join(format!("temp{t}_input")), -1);
                if v < 0 {
                    continue;
                }
                let label = line(&hp.join(format!("temp{t}_label")));
                if label == "edge" || (label.is_empty() && t == 1) {
                    s.edge_mc = v;
                } else if label == "junction" {
                    s.junction_mc = v;
                } else if label == "mem" {
                    s.mem_mc = v;
                }
            }
            if s.power_uw < 0 {
                s.power_uw = num(&hp.join("power1_average"), -1);
            }
            if s.power_uw < 0 {
                s.power_uw = num(&hp.join("power1_input"), -1);
            }
        }
        out.push(s);
    }
    out
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: [u64; 5],
    cq_off: [u64; 5],
}

/// Probes live-process capabilities that cannot be read from `/proc` or `/sys`:
/// `RLIMIT_MEMLOCK` and whether the `io_uring_setup` syscall is permitted.
pub fn probe_process(h: &mut HostFacts) {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `rl` is a valid mutable stack `rlimit`.
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) } == 0 {
        h.memlock_soft = if rl.rlim_cur == libc::RLIM_INFINITY {
            -2
        } else {
            rl.rlim_cur as i64
        };
    }

    #[cfg(target_os = "linux")]
    {
        const _: () = assert!(std::mem::size_of::<IoUringParams>() == 120);
        let mut params = IoUringParams::default();
        // SAFETY: `params` is a zeroed 120-byte `io_uring_params` struct passed to `io_uring_setup`.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_io_uring_setup,
                1 as libc::c_long,
                &mut params as *mut IoUringParams,
            )
        };
        if fd >= 0 {
            // SAFETY: `fd` is a newly opened file descriptor returned by `io_uring_setup`.
            unsafe {
                libc::close(fd as libc::c_int);
            }
            h.io_uring = "available".to_string();
        } else {
            let err = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EPERM);
            let msg = errno_cstr(err);
            h.io_uring = format!("refused ({msg})");
        }
    }
}

#[cfg(target_os = "linux")]
fn errno_cstr(err: i32) -> String {
    let mut buf = [0 as c_char; 128];
    // SAFETY: `buf` is valid for `buf.len()` bytes; GNU/XSI `strerror_r` writes a NUL-terminated string.
    let rc = unsafe { libc::strerror_r(err, buf.as_mut_ptr(), buf.len()) };
    if rc == 0 {
        // SAFETY: `strerror_r` returned 0, so `buf` contains a NUL-terminated string.
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_str()
            .unwrap_or("");
        if !s.is_empty() {
            return s.to_string();
        }
    }
    format!("errno {err}")
}

/// Serializes `Facts` (`host` and `cards`) to JSON matching `core/diag/report.cpp`'s schema.
pub fn facts_to_json(f: &Facts) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("{\"host\":");
    write_host_json(&mut out, &f.host);
    out.push_str(",\"cards\":[");
    for (idx, c) in f.cards.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_card_json(&mut out, c);
    }
    out.push_str("]}");
    out
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_host_json(out: &mut String, h: &HostFacts) {
    use std::fmt::Write;
    out.push('{');
    out.push_str("\"cpu\":");
    push_json_str(out, &h.cpu_model);
    let _ = write!(
        out,
        ",\"cores\":{},\"threads\":{},\"mem_total\":{},\"mem_available\":{},\"swap_total\":{},\"swap_free\":{}",
        h.cores, h.threads, h.mem_total, h.mem_available, h.swap_total, h.swap_free
    );
    out.push_str(",\"kernel\":");
    push_json_str(out, &h.kernel);
    out.push_str(",\"distro\":");
    push_json_str(out, &h.distro);
    out.push_str(",\"container\":");
    push_json_str(out, &h.container);
    let _ = write!(
        out,
        ",\"cgroup_mem_limit\":{},\"memlock\":{}",
        h.cgroup_mem_limit, h.memlock_soft
    );
    out.push_str(",\"thp\":{\"enabled\":");
    push_json_str(out, &h.thp_enabled);
    out.push_str(",\"defrag\":");
    push_json_str(out, &h.thp_defrag);
    out.push_str(",\"shmem_enabled\":");
    push_json_str(out, &h.thp_shmem);
    out.push_str("},\"iommu\":{\"mode\":");
    push_json_str(out, &h.iommu);
    out.push_str(",\"why\":");
    push_json_str(out, &h.iommu_why);
    out.push_str("},\"boot_parameters\":");
    push_json_str(out, &h.cmdline);
    let _ = write!(
        out,
        ",\"ttm_pages_limit\":{},\"page_size\":{},\"cwsr_enable\":{}",
        h.ttm_pages_limit, h.page_size, h.cwsr_enable
    );
    out.push_str(",\"io_uring\":");
    push_json_str(out, &h.io_uring);
    out.push_str(",\"cpu_governor\":");
    push_json_str(out, &h.cpu_governor);
    out.push_str(",\"cpu_epp\":");
    push_json_str(out, &h.cpu_epp);
    out.push_str(",\"cpu_driver\":");
    push_json_str(out, &h.cpu_driver);
    out.push_str(",\"runtime\":");
    push_json_str(out, &h.runtime);
    out.push_str(",\"media\":");
    push_json_str(out, &h.media);
    out.push('}');
}

fn write_card_json(out: &mut String, c: &CardFacts) {
    use std::fmt::Write;
    out.push_str("{\"bdf\":");
    push_json_str(out, &c.bdf);
    let _ = write!(out, ",\"rank\":{},\"device\":{}", c.rank, c.device);
    out.push_str(",\"name\":");
    push_json_str(out, &c.name);
    out.push_str(",\"vendor\":");
    push_json_str(out, &c.vendor);
    out.push_str(",\"pci_device\":");
    push_json_str(out, &c.pci_device);
    out.push_str(",\"gfx\":");
    push_json_str(out, &c.gfx);
    let _ = write!(out, ",\"simd\":{}", c.simd);
    out.push_str(",\"driver\":");
    push_json_str(out, &c.driver);
    out.push_str(",\"drm\":");
    push_json_str(out, &c.drm);
    let _ = write!(
        out,
        ",\"numa_node\":{},\"vram_total\":{},\"vram_visible\":{},\"busy_percent\":{}",
        c.numa_node, c.vram_total, c.vram_visible, c.busy_percent
    );
    out.push_str(",\"runtime_status\":");
    push_json_str(out, &c.runtime_status);
    out.push_str(",\"runtime_control\":");
    push_json_str(out, &c.runtime_control);
    out.push_str(",\"iommu_group_type\":");
    push_json_str(out, &c.iommu_type);
    out.push_str(",\"dma\":");
    push_json_str(out, &c.dma);
    out.push_str(",\"link_chain\":[");
    for (idx, hp) in c.chain.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"bdf\":");
        push_json_str(out, &hp.bdf);
        out.push_str(",\"speed\":");
        push_json_str(out, &hp.cur_speed);
        let _ = write!(out, ",\"width\":{}", hp.cur_width);
        out.push_str(",\"max_speed\":");
        push_json_str(out, &hp.max_speed);
        let _ = write!(out, ",\"max_width\":{}}}", hp.max_width);
    }
    out.push_str("],\"pcie_dpm\":[");
    for (idx, lvl) in c.dpm_pcie.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_str(out, lvl);
    }
    let _ = write!(out, "],\"pcie_dpm_current\":{}", c.dpm_pcie_cur);
    out.push_str(",\"sclk\":");
    push_json_str(out, &c.sclk);
    out.push_str(",\"mclk\":");
    push_json_str(out, &c.mclk);
    let _ = write!(
        out,
        ",\"power_cap_uw\":{},\"power_cap_default_uw\":{},\"power_cap_max_uw\":{}",
        c.power_cap_uw, c.power_cap_default_uw, c.power_cap_max_uw
    );
    out.push_str(",\"vddgfx_offset\":");
    push_json_str(out, &c.vddgfx_offset);
    out.push('}');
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

/// C ABI wrapper for [`link_gts`]. Returns `0.0` when `speed` is null or unparseable.
///
/// # Safety
/// `speed` must be null or a valid NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_link_gts(speed: *const c_char) -> f64 {
    if speed.is_null() {
        return 0.0;
    }
    let s = CStr::from_ptr(speed).to_str().unwrap_or("");
    link_gts(s)
}

/// C ABI wrapper for [`dpm_range`]. Reads the `pp_dpm_*` file at `path`, writes `"lo-hi MHz"`
/// (up to `cap - 1` bytes plus NUL) into `out`, and returns the untruncated byte length.
///
/// # Safety
/// `path` must be null or a valid NUL-terminated C string; `out` must be writable for `cap` bytes
/// when non-null and `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_dpm_range(
    path: *const c_char,
    out: *mut c_char,
    cap: usize,
) -> usize {
    let range = if path.is_null() {
        String::new()
    } else {
        let p = CStr::from_ptr(path).to_str().unwrap_or("");
        if p.is_empty() {
            String::new()
        } else {
            dpm_range(p)
        }
    };
    write_c_buf(&range, out, cap)
}

/// Collects hardware and host facts under `root` (null or `""` for the live OS) and writes the
/// JSON summary into `out` (up to `cap - 1` bytes plus NUL), returning the untruncated byte length.
///
/// # Safety
/// `root` must be null or a valid NUL-terminated C string; `out` must be writable for `cap` bytes
/// when non-null and `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_collect_json(
    root: *const c_char,
    out: *mut c_char,
    cap: usize,
) -> usize {
    let root_str = if root.is_null() {
        ""
    } else {
        CStr::from_ptr(root).to_str().unwrap_or("")
    };
    let facts = collect(root_str, None);
    let json = facts_to_json(&facts);
    write_c_buf(&json, out, cap)
}

/// Borrowed UTF-8 byte slice for C ABI marshaling (not necessarily NUL-terminated).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RadRustDiagStr {
    pub ptr: *const u8,
    pub len: usize,
}

impl RadRustDiagStr {
    #[inline]
    pub fn from_str(s: &str) -> Self {
        Self {
            ptr: s.as_ptr(),
            len: s.len(),
        }
    }

    #[inline]
    pub unsafe fn to_string_lossy(self) -> String {
        if self.ptr.is_null() || self.len == 0 {
            return String::new();
        }
        let bytes = std::slice::from_raw_parts(self.ptr, self.len);
        String::from_utf8_lossy(bytes).into_owned()
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RadRustDiagPciHop {
    pub bdf: RadRustDiagStr,
    pub cur_speed: RadRustDiagStr,
    pub max_speed: RadRustDiagStr,
    pub cur_width: i32,
    pub max_width: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RadRustDiagCardFacts {
    pub bdf: RadRustDiagStr,
    pub vendor: RadRustDiagStr,
    pub pci_device: RadRustDiagStr,
    pub driver: RadRustDiagStr,
    pub drm: RadRustDiagStr,
    pub gfx: RadRustDiagStr,
    pub simd: i32,
    pub numa_node: i32,
    pub vram_total: i64,
    pub vram_visible: i64,
    pub busy_percent: i32,
    pub runtime_status: RadRustDiagStr,
    pub runtime_control: RadRustDiagStr,
    pub iommu_type: RadRustDiagStr,
    pub chain: *const RadRustDiagPciHop,
    pub chain_len: usize,
    pub dpm_pcie: *const RadRustDiagStr,
    pub dpm_pcie_len: usize,
    pub dpm_pcie_cur: i32,
    pub sclk: RadRustDiagStr,
    pub mclk: RadRustDiagStr,
    pub power_cap_uw: i64,
    pub power_cap_default_uw: i64,
    pub power_cap_max_uw: i64,
    pub vddgfx_offset: RadRustDiagStr,
    pub integrated: bool,
    pub name: RadRustDiagStr,
    pub rank: i32,
    pub device: i32,
    pub dma: RadRustDiagStr,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RadRustDiagHostFacts {
    pub cpu_model: RadRustDiagStr,
    pub cores: i32,
    pub threads: i32,
    pub mem_total: i64,
    pub mem_available: i64,
    pub swap_total: i64,
    pub swap_free: i64,
    pub kernel: RadRustDiagStr,
    pub distro: RadRustDiagStr,
    pub container: RadRustDiagStr,
    pub cgroup_mem_limit: i64,
    pub memlock_soft: i64,
    pub thp_enabled: RadRustDiagStr,
    pub thp_defrag: RadRustDiagStr,
    pub thp_shmem: RadRustDiagStr,
    pub iommu: RadRustDiagStr,
    pub iommu_why: RadRustDiagStr,
    pub cmdline: RadRustDiagStr,
    pub ttm_pages_limit: i64,
    pub page_size: i64,
    pub cwsr_enable: i32,
    pub io_uring: RadRustDiagStr,
    pub cpu_governor: RadRustDiagStr,
    pub cpu_epp: RadRustDiagStr,
    pub cpu_driver: RadRustDiagStr,
    pub runtime: RadRustDiagStr,
    pub media: RadRustDiagStr,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RadRustDiagFacts {
    pub host: RadRustDiagHostFacts,
    pub cards: *const RadRustDiagCardFacts,
    pub cards_len: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RadRustDiagCardSample {
    pub bdf: RadRustDiagStr,
    pub edge_mc: i64,
    pub junction_mc: i64,
    pub mem_mc: i64,
    pub power_uw: i64,
    pub perf_level: RadRustDiagStr,
    pub sclk_cur: RadRustDiagStr,
    pub mclk_cur: RadRustDiagStr,
    pub busy_percent: i32,
}

pub(crate) unsafe fn facts_from_c(f: &RadRustDiagFacts) -> Facts {
    let h = &f.host;
    let host = HostFacts {
        cpu_model: h.cpu_model.to_string_lossy(),
        cores: h.cores,
        threads: h.threads,
        mem_total: h.mem_total,
        mem_available: h.mem_available,
        swap_total: h.swap_total,
        swap_free: h.swap_free,
        kernel: h.kernel.to_string_lossy(),
        distro: h.distro.to_string_lossy(),
        container: h.container.to_string_lossy(),
        cgroup_mem_limit: h.cgroup_mem_limit,
        memlock_soft: h.memlock_soft,
        thp_enabled: h.thp_enabled.to_string_lossy(),
        thp_defrag: h.thp_defrag.to_string_lossy(),
        thp_shmem: h.thp_shmem.to_string_lossy(),
        iommu: h.iommu.to_string_lossy(),
        iommu_why: h.iommu_why.to_string_lossy(),
        cmdline: h.cmdline.to_string_lossy(),
        ttm_pages_limit: h.ttm_pages_limit,
        page_size: h.page_size,
        cwsr_enable: h.cwsr_enable,
        io_uring: h.io_uring.to_string_lossy(),
        cpu_governor: h.cpu_governor.to_string_lossy(),
        cpu_epp: h.cpu_epp.to_string_lossy(),
        cpu_driver: h.cpu_driver.to_string_lossy(),
        runtime: h.runtime.to_string_lossy(),
        media: h.media.to_string_lossy(),
    };
    let card_views = if f.cards.is_null() || f.cards_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(f.cards, f.cards_len)
    };
    let mut cards = Vec::with_capacity(card_views.len());
    for c in card_views {
        let hops = if c.chain.is_null() || c.chain_len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(c.chain, c.chain_len)
        };
        let chain = hops
            .iter()
            .map(|hp| PciHop {
                bdf: hp.bdf.to_string_lossy(),
                cur_speed: hp.cur_speed.to_string_lossy(),
                max_speed: hp.max_speed.to_string_lossy(),
                cur_width: hp.cur_width,
                max_width: hp.max_width,
            })
            .collect();
        let dpm_slice = if c.dpm_pcie.is_null() || c.dpm_pcie_len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(c.dpm_pcie, c.dpm_pcie_len)
        };
        let dpm_pcie = dpm_slice.iter().map(|s| s.to_string_lossy()).collect();
        cards.push(CardFacts {
            bdf: c.bdf.to_string_lossy(),
            vendor: c.vendor.to_string_lossy(),
            pci_device: c.pci_device.to_string_lossy(),
            driver: c.driver.to_string_lossy(),
            drm: c.drm.to_string_lossy(),
            gfx: c.gfx.to_string_lossy(),
            simd: c.simd,
            numa_node: c.numa_node,
            vram_total: c.vram_total,
            vram_visible: c.vram_visible,
            busy_percent: c.busy_percent,
            runtime_status: c.runtime_status.to_string_lossy(),
            runtime_control: c.runtime_control.to_string_lossy(),
            iommu_type: c.iommu_type.to_string_lossy(),
            chain,
            dpm_pcie,
            dpm_pcie_cur: c.dpm_pcie_cur,
            sclk: c.sclk.to_string_lossy(),
            mclk: c.mclk.to_string_lossy(),
            power_cap_uw: c.power_cap_uw,
            power_cap_default_uw: c.power_cap_default_uw,
            power_cap_max_uw: c.power_cap_max_uw,
            vddgfx_offset: c.vddgfx_offset.to_string_lossy(),
            integrated: c.integrated,
            name: c.name.to_string_lossy(),
            rank: c.rank,
            device: c.device,
            dma: c.dma.to_string_lossy(),
        });
    }
    Facts { host, cards }
}

/// C ABI wrapper for [`link_text`], writing into `out` (up to `cap - 1` bytes plus NUL) and
/// returning the untruncated byte length.
///
/// # Safety
/// `speed.ptr` must be valid for `speed.len` reads when non-null; `out` must be writable for
/// `cap` bytes when non-null and `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_link_text(
    speed: RadRustDiagStr,
    width: i32,
    out: *mut c_char,
    cap: usize,
) -> usize {
    let s = speed.to_string_lossy();
    let text = link_text(&s, width);
    write_c_buf(&text, out, cap)
}

/// C ABI wrapper for [`watts_text`], writing into `out` (up to `cap - 1` bytes plus NUL) and
/// returning the untruncated byte length.
///
/// # Safety
/// `out` must be writable for `cap` bytes when non-null and `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_watts_text(
    uw: i64,
    out: *mut c_char,
    cap: usize,
) -> usize {
    write_c_buf(&watts_text(uw), out, cap)
}

/// Collects hardware and host facts under `root` (`managed_len < 0` reads PM for all cards;
/// `managed_len >= 0` reads PM only for `managed[..managed_len]`) and passes a borrowed
/// [`RadRustDiagFacts`] view synchronously to `cb(ctx, facts)`.
///
/// # Safety
/// `root.ptr` and `managed` entries must be valid for their declared byte lengths; `cb` must not
/// retain pointers from `facts` past return.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_collect(
    root: RadRustDiagStr,
    managed: *const RadRustDiagStr,
    managed_len: isize,
    cb: Option<extern "C" fn(*mut c_void, *const RadRustDiagFacts)>,
    ctx: *mut c_void,
) {
    let root_str = root.to_string_lossy();
    let managed_owned: Vec<String>;
    let managed_refs: Vec<&str>;
    let managed_arg = if managed_len < 0 {
        None
    } else if managed.is_null() || managed_len == 0 {
        Some(&[][..])
    } else {
        let s = std::slice::from_raw_parts(managed, managed_len as usize);
        managed_owned = s.iter().map(|m| m.to_string_lossy()).collect();
        managed_refs = managed_owned.iter().map(String::as_str).collect();
        Some(managed_refs.as_slice())
    };
    let facts = collect(&root_str, managed_arg);
    let Some(f) = cb else {
        return;
    };

    let hops_vecs: Vec<Vec<RadRustDiagPciHop>> = facts
        .cards
        .iter()
        .map(|c| {
            c.chain
                .iter()
                .map(|hp| RadRustDiagPciHop {
                    bdf: RadRustDiagStr::from_str(&hp.bdf),
                    cur_speed: RadRustDiagStr::from_str(&hp.cur_speed),
                    max_speed: RadRustDiagStr::from_str(&hp.max_speed),
                    cur_width: hp.cur_width,
                    max_width: hp.max_width,
                })
                .collect()
        })
        .collect();
    let dpm_vecs: Vec<Vec<RadRustDiagStr>> = facts
        .cards
        .iter()
        .map(|c| {
            c.dpm_pcie
                .iter()
                .map(|s| RadRustDiagStr::from_str(s))
                .collect()
        })
        .collect();
    let card_views: Vec<RadRustDiagCardFacts> = facts
        .cards
        .iter()
        .enumerate()
        .map(|(idx, c)| RadRustDiagCardFacts {
            bdf: RadRustDiagStr::from_str(&c.bdf),
            vendor: RadRustDiagStr::from_str(&c.vendor),
            pci_device: RadRustDiagStr::from_str(&c.pci_device),
            driver: RadRustDiagStr::from_str(&c.driver),
            drm: RadRustDiagStr::from_str(&c.drm),
            gfx: RadRustDiagStr::from_str(&c.gfx),
            simd: c.simd,
            numa_node: c.numa_node,
            vram_total: c.vram_total,
            vram_visible: c.vram_visible,
            busy_percent: c.busy_percent,
            runtime_status: RadRustDiagStr::from_str(&c.runtime_status),
            runtime_control: RadRustDiagStr::from_str(&c.runtime_control),
            iommu_type: RadRustDiagStr::from_str(&c.iommu_type),
            chain: hops_vecs[idx].as_ptr(),
            chain_len: hops_vecs[idx].len(),
            dpm_pcie: dpm_vecs[idx].as_ptr(),
            dpm_pcie_len: dpm_vecs[idx].len(),
            dpm_pcie_cur: c.dpm_pcie_cur,
            sclk: RadRustDiagStr::from_str(&c.sclk),
            mclk: RadRustDiagStr::from_str(&c.mclk),
            power_cap_uw: c.power_cap_uw,
            power_cap_default_uw: c.power_cap_default_uw,
            power_cap_max_uw: c.power_cap_max_uw,
            vddgfx_offset: RadRustDiagStr::from_str(&c.vddgfx_offset),
            integrated: c.integrated,
            name: RadRustDiagStr::from_str(&c.name),
            rank: c.rank,
            device: c.device,
            dma: RadRustDiagStr::from_str(&c.dma),
        })
        .collect();
    let h = &facts.host;
    let view = RadRustDiagFacts {
        host: RadRustDiagHostFacts {
            cpu_model: RadRustDiagStr::from_str(&h.cpu_model),
            cores: h.cores,
            threads: h.threads,
            mem_total: h.mem_total,
            mem_available: h.mem_available,
            swap_total: h.swap_total,
            swap_free: h.swap_free,
            kernel: RadRustDiagStr::from_str(&h.kernel),
            distro: RadRustDiagStr::from_str(&h.distro),
            container: RadRustDiagStr::from_str(&h.container),
            cgroup_mem_limit: h.cgroup_mem_limit,
            memlock_soft: h.memlock_soft,
            thp_enabled: RadRustDiagStr::from_str(&h.thp_enabled),
            thp_defrag: RadRustDiagStr::from_str(&h.thp_defrag),
            thp_shmem: RadRustDiagStr::from_str(&h.thp_shmem),
            iommu: RadRustDiagStr::from_str(&h.iommu),
            iommu_why: RadRustDiagStr::from_str(&h.iommu_why),
            cmdline: RadRustDiagStr::from_str(&h.cmdline),
            ttm_pages_limit: h.ttm_pages_limit,
            page_size: h.page_size,
            cwsr_enable: h.cwsr_enable,
            io_uring: RadRustDiagStr::from_str(&h.io_uring),
            cpu_governor: RadRustDiagStr::from_str(&h.cpu_governor),
            cpu_epp: RadRustDiagStr::from_str(&h.cpu_epp),
            cpu_driver: RadRustDiagStr::from_str(&h.cpu_driver),
            runtime: RadRustDiagStr::from_str(&h.runtime),
            media: RadRustDiagStr::from_str(&h.media),
        },
        cards: card_views.as_ptr(),
        cards_len: card_views.len(),
    };
    f(ctx, &view);
}

/// Samples point-in-time telemetry for `bdfs[..bdfs_len]` under `root` and passes the slice of
/// [`RadRustDiagCardSample`] synchronously to `cb(ctx, samples, len)`.
///
/// # Safety
/// `root` and `bdfs` entries must be valid for their declared byte lengths; `cb` must not retain
/// pointers from `samples` past return.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_sample_cards(
    root: RadRustDiagStr,
    bdfs: *const RadRustDiagStr,
    bdfs_len: usize,
    cb: Option<extern "C" fn(*mut c_void, *const RadRustDiagCardSample, usize)>,
    ctx: *mut c_void,
) {
    let root_str = root.to_string_lossy();
    let bdf_owned: Vec<String> = if bdfs.is_null() || bdfs_len == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(bdfs, bdfs_len)
            .iter()
            .map(|b| b.to_string_lossy())
            .collect()
    };
    let bdf_refs: Vec<&str> = bdf_owned.iter().map(String::as_str).collect();
    let samples = sample_cards(&root_str, &bdf_refs);
    let Some(f) = cb else {
        return;
    };
    let views: Vec<RadRustDiagCardSample> = samples
        .iter()
        .map(|s| RadRustDiagCardSample {
            bdf: RadRustDiagStr::from_str(&s.bdf),
            edge_mc: s.edge_mc,
            junction_mc: s.junction_mc,
            mem_mc: s.mem_mc,
            power_uw: s.power_uw,
            perf_level: RadRustDiagStr::from_str(&s.perf_level),
            sclk_cur: RadRustDiagStr::from_str(&s.sclk_cur),
            mclk_cur: RadRustDiagStr::from_str(&s.mclk_cur),
            busy_percent: s.busy_percent,
        })
        .collect();
    f(ctx, views.as_ptr(), views.len());
}

/// Probes process memlock limit and `io_uring_setup` availability, passing
/// `(memlock_soft, io_uring)` synchronously to `cb`.
///
/// # Safety
/// `cb` must not retain the `io_uring` slice past return.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_probe_process(
    cb: Option<extern "C" fn(*mut c_void, i64, RadRustDiagStr)>,
    ctx: *mut c_void,
) {
    let mut h = HostFacts::default();
    probe_process(&mut h);
    if let Some(f) = cb {
        f(ctx, h.memlock_soft, RadRustDiagStr::from_str(&h.io_uring));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::ffi::CString;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    pub(crate) struct MockRoot {
        pub dir: PathBuf,
    }

    impl MockRoot {
        pub fn new(tag: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rad_diag_test_{tag}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self { dir }
        }

        pub fn root_str(&self) -> String {
            self.dir.to_string_lossy().into_owned()
        }

        pub fn put(&self, rel: &str, text: &str) {
            let p = self.dir.join(rel.trim_start_matches('/'));
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(p, text).unwrap();
        }

        pub fn mkdir(&self, rel: &str) {
            fs::create_dir_all(self.dir.join(rel.trim_start_matches('/'))).unwrap();
        }

        pub fn link(&self, rel: &str, target: &str) {
            let p = self.dir.join(rel.trim_start_matches('/'));
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            symlink(target, p).unwrap();
        }
    }

    impl Drop for MockRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn add_pci(
        r: &MockRoot,
        path: &str,
        cls: &str,
        cur: &str,
        curw: i32,
        max: &str,
        maxw: i32,
    ) {
        let bdf = path.rsplit('/').next().unwrap();
        let d = format!("/sys/devices/{path}");
        r.put(&format!("{d}/class"), &format!("{cls}\n"));
        r.put(&format!("{d}/current_link_speed"), &format!("{cur}\n"));
        r.put(&format!("{d}/current_link_width"), &format!("{curw}\n"));
        r.put(&format!("{d}/max_link_speed"), &format!("{max}\n"));
        r.put(&format!("{d}/max_link_width"), &format!("{maxw}\n"));
        r.link(
            &format!("/sys/bus/pci/devices/{bdf}"),
            &format!("../../../devices/{path}"),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn add_r9700(
        r: &MockRoot,
        rp: &str,
        up: &str,
        down: &str,
        bdf: &str,
        rp_cur: &str,
        busy: i32,
        cap_uw: i64,
        drm: &str,
        dpm_cur: i32,
        kfd_loc: i64,
        node: i32,
    ) {
        let base = format!("pci0000:00/0000:00:{rp}");
        add_pci(r, &base, "0x060400", rp_cur, 8, "32.0 GT/s PCIe", 8);
        add_pci(
            r,
            &format!("{base}/{up}"),
            "0x060400",
            "32.0 GT/s PCIe",
            16,
            "32.0 GT/s PCIe",
            16,
        );
        add_pci(
            r,
            &format!("{base}/{up}/{down}"),
            "0x060400",
            "32.0 GT/s PCIe",
            16,
            "32.0 GT/s PCIe",
            16,
        );
        let path = format!("{base}/{up}/{down}/{bdf}");
        add_pci(
            r,
            &path,
            "0x030000",
            "32.0 GT/s PCIe",
            16,
            "32.0 GT/s PCIe",
            16,
        );
        let d = format!("/sys/devices/{path}");
        r.put(&format!("{d}/vendor"), "0x1002\n");
        r.put(&format!("{d}/device"), "0x7551\n");
        r.mkdir("/sys/bus/pci/drivers/amdgpu");
        r.link(
            &format!("{d}/driver"),
            "../../../../../../../bus/pci/drivers/amdgpu",
        );
        r.put(&format!("{d}/numa_node"), "-1\n");
        r.put(&format!("{d}/power/runtime_status"), "active\n");
        r.put(&format!("{d}/power/control"), "auto\n");
        r.put(&format!("{d}/iommu_group/type"), "identity\n");
        r.mkdir(&format!("{d}/drm/{drm}"));
        r.put(&format!("{d}/mem_info_vram_total"), "34208743424\n");
        r.put(&format!("{d}/mem_info_vis_vram_total"), "34208743424\n");
        r.put(&format!("{d}/gpu_busy_percent"), &format!("{busy}\n"));
        let lv = [
            "0: 2.5GT/s, x8 250Mhz",
            "1: 16.0GT/s, x8 616Mhz",
            "2: 32.0GT/s, x8 1143Mhz",
        ];
        let mut pcie = String::new();
        for (i, line_str) in lv.iter().enumerate() {
            pcie.push_str(line_str);
            if i as i32 == dpm_cur {
                pcie.push_str(" *");
            }
            pcie.push('\n');
        }
        r.put(&format!("{d}/pp_dpm_pcie"), &pcie);
        r.put(
            &format!("{d}/pp_dpm_sclk"),
            "0: 500Mhz \n1: 1768Mhz *\n2: 2350Mhz \n",
        );
        r.put(
            &format!("{d}/pp_dpm_mclk"),
            "0: 96Mhz \n1: 456Mhz \n2: 772Mhz \n3: 875Mhz *\n4: 1124Mhz \n5: 1258Mhz \n",
        );
        r.put(&format!("{d}/hwmon/hwmon2/name"), "amdgpu\n");
        r.put(
            &format!("{d}/hwmon/hwmon2/power1_cap"),
            &format!("{cap_uw}\n"),
        );
        r.put(&format!("{d}/hwmon/hwmon2/power1_cap_default"), "300000000\n");
        r.put(&format!("{d}/hwmon/hwmon2/power1_cap_max"), "330000000\n");
        r.put(
            &format!("{d}/pp_od_clk_voltage"),
            "OD_SCLK_OFFSET:\n0Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1259MHz\nOD_RANGE:\n\
             SCLK_OFFSET:    -500Mhz       1000Mhz\nVDDGFX_OFFSET:    -200mv          0mv\n\
             OD_VDDGFX_OFFSET:\n-75mV\n",
        );
        r.put(
            &format!("/sys/class/kfd/kfd/topology/nodes/{node}/properties"),
            &format!(
                "cpu_cores_count 0\nsimd_count 128\nlocation_id {kfd_loc}\n\
                 domain 0\ngfx_target_version 120001\n"
            ),
        );
    }

    pub(crate) fn build_mock_machine() -> MockRoot {
        let r = MockRoot::new("machine");
        let mut cpu = String::new();
        for i in 0..4 {
            cpu.push_str(&format!(
                "processor\t: {i}\nmodel name\t: AMD Ryzen 9 7950X3D 16-Core Processor\n\
                 physical id\t: 0\ncore id\t\t: {}\n\n",
                i / 2
            ));
        }
        r.put("/proc/cpuinfo", &cpu);
        r.put(
            "/proc/meminfo",
            "MemTotal:       64669548 kB\nMemFree:        14000000 kB\n\
             MemAvailable:   53000000 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\n",
        );
        r.put("/proc/sys/kernel/osrelease", "7.2.7-arch1-1\n");
        r.put(
            "/etc/os-release",
            "NAME=\"Arch Linux\"\nPRETTY_NAME=\"Arch Linux\"\nID=arch\n",
        );
        r.put(
            "/proc/cmdline",
            "initrd=\\initramfs-linux.img root=PARTUUID=x rw iommu=pt amdgpu.ppfeaturemask=0xfff7ffff\n",
        );
        r.put("/proc/self/cgroup", "0::/user.slice\n");
        r.put("/sys/fs/cgroup/user.slice/memory.max", "max\n");
        r.put(
            "/sys/kernel/mm/transparent_hugepage/enabled",
            "[always] madvise never\n",
        );
        r.put(
            "/sys/kernel/mm/transparent_hugepage/defrag",
            "always defer defer+madvise [madvise] never\n",
        );
        r.put(
            "/sys/kernel/mm/transparent_hugepage/shmem_enabled",
            "always within_size [advise] never deny force\n",
        );
        r.put("/sys/module/ttm/parameters/pages_limit", "8083693\n");
        r.put("/sys/module/amdgpu/parameters/cwsr_enable", "1\n");
        r.put("/proc/sys/kernel/io_uring_disabled", "0\n");
        r.put(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
            "powersave\n",
        );
        r.put(
            "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference",
            "balance_performance\n",
        );
        r.put(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver",
            "amd-pstate-epp\n",
        );
        r.mkdir("/sys/class/iommu/ivhd0");
        r.mkdir("/sys/kernel/iommu_groups/0");

        add_r9700(
            &r,
            "01.1",
            "0000:01:00.0",
            "0000:02:00.0",
            "0000:03:00.0",
            "32.0 GT/s PCIe",
            3,
            300_000_000,
            "card0",
            2,
            768,
            1,
        );
        add_r9700(
            &r,
            "01.3",
            "0000:05:00.0",
            "0000:06:00.0",
            "0000:07:00.0",
            "16.0 GT/s PCIe",
            90,
            280_000_000,
            "card1",
            1,
            1792,
            2,
        );

        add_pci(
            &r,
            "pci0000:00/0000:00:08.1/0000:1b:00.0",
            "0x030000",
            "16.0 GT/s PCIe",
            16,
            "16.0 GT/s PCIe",
            16,
        );
        r.put(
            "/sys/devices/pci0000:00/0000:00:08.1/0000:1b:00.0/vendor",
            "0x1002\n",
        );
        r.put(
            "/sys/devices/pci0000:00/0000:00:08.1/0000:1b:00.0/device",
            "0x13c0\n",
        );
        r.put(
            "/sys/class/kfd/kfd/topology/nodes/3/properties",
            "simd_count 4\nlocation_id 6912\ndomain 0\ngfx_target_version 100306\n",
        );
        r.put(
            "/sys/class/kfd/kfd/topology/nodes/0/properties",
            "cpu_cores_count 32\nsimd_count 0\nlocation_id 0\ndomain 0\ngfx_target_version 0\n",
        );
        r
    }

    #[test]
    fn helpers_bdf_link_dpm() {
        assert!(is_bdf("0000:03:00.0"));
        assert!(is_bdf("abcd:1f:0a.7"));
        assert!(!is_bdf("0000:03:00.00"));
        assert!(!is_bdf("0000:03:00"));
        assert!(!is_bdf("0000-03-00.0"));
        assert!(!is_bdf("zzzz:03:00.0"));

        assert_eq!(link_gts("32.0 GT/s PCIe"), 32.0);
        assert_eq!(link_gts("2.5 GT/s PCIe"), 2.5);
        assert_eq!(link_gts(""), 0.0);
        assert_eq!(link_gts("Unknown"), 0.0);

        assert_eq!(link_text("32.0 GT/s PCIe", 16), "32.0 GT/s x16");
        assert_eq!(link_text("16.0 GT/s PCIe", -1), "16.0 GT/s");
        assert_eq!(link_text("", -1), "?");
        assert_eq!(link_text("", 8), "? x8");

        assert_eq!(
            parse_dpm_range("0: 500Mhz \n1: 1768Mhz *\n2: 2350Mhz \n"),
            "500-2350 MHz"
        );
        assert_eq!(parse_dpm_range(""), "");
    }

    #[test]
    fn collect_host_cards_pcie_chain_and_kfd() {
        let r = build_mock_machine();
        let f = collect(&r.root_str(), None);
        let h = &f.host;
        assert_eq!(h.cpu_model, "AMD Ryzen 9 7950X3D 16-Core Processor");
        assert_eq!(h.threads, 4);
        assert_eq!(h.cores, 2);
        assert_eq!(h.mem_total, 64669548 * 1024);
        assert_eq!(h.mem_available, 53000000 * 1024);
        assert_eq!(h.swap_total, 0);
        assert_eq!(h.kernel, "7.2.7-arch1-1");
        assert_eq!(h.distro, "Arch Linux");
        assert_eq!(h.cgroup_mem_limit, -2);
        assert_eq!(h.thp_enabled, "always");
        assert_eq!(h.thp_defrag, "madvise");
        assert_eq!(h.thp_shmem, "advise");
        assert_eq!(h.iommu, "passthrough");
        assert_eq!(h.cmdline, "iommu=pt amdgpu.ppfeaturemask=0xfff7ffff");
        assert_eq!(h.ttm_pages_limit, 8083693);
        assert_eq!(h.cwsr_enable, 1);
        assert_eq!(h.io_uring, "available");
        assert_eq!(h.cpu_governor, "powersave");
        assert_eq!(h.cpu_epp, "balance_performance");
        assert_eq!(h.cpu_driver, "amd-pstate-epp");

        assert_eq!(f.cards.len(), 3);
        let a = f.cards.iter().find(|c| c.bdf == "0000:03:00.0").unwrap();
        let b = f.cards.iter().find(|c| c.bdf == "0000:07:00.0").unwrap();
        let i = f.cards.iter().find(|c| c.bdf == "0000:1b:00.0").unwrap();
        assert_eq!(a.gfx, "gfx1201");
        assert_eq!(a.simd, 128);
        assert_eq!(i.gfx, "gfx1036");
        assert_eq!(a.vendor, "0x1002");
        assert_eq!(a.pci_device, "0x7551");
        assert_eq!(a.driver, "amdgpu");
        assert_eq!(a.drm, "card0");
        assert_eq!(a.iommu_type, "identity");
        assert_eq!(a.vram_total, 34208743424);
        assert_eq!(a.busy_percent, 3);
        assert_eq!(a.sclk, "500-2350 MHz");
        assert_eq!(a.mclk, "96-1258 MHz");
        assert_eq!(a.power_cap_uw, 300_000_000);
        assert_eq!(a.power_cap_default_uw, 300_000_000);
        assert_eq!(a.power_cap_max_uw, 330_000_000);
        assert_eq!(a.vddgfx_offset, "-75 mV");
        assert_eq!(a.dpm_pcie.len(), 3);
        assert_eq!(a.dpm_pcie_cur, 2);
        assert_eq!(a.dpm_pcie[1], "1: 16.0GT/s, x8 616Mhz");

        assert_eq!(b.chain.len(), 4);
        assert_eq!(b.chain[0].bdf, "0000:00:01.3");
        assert_eq!(b.chain[0].cur_speed, "16.0 GT/s PCIe");
        assert_eq!(b.chain[0].max_speed, "32.0 GT/s PCIe");
        assert_eq!(b.chain[0].max_width, 8);
        assert_eq!(b.chain[3].bdf, "0000:07:00.0");
        assert_eq!(b.chain[3].cur_width, 16);
    }

    #[test]
    fn kfd_overflow_unique_id_and_cgroup_hierarchy_and_managed() {
        let r = build_mock_machine();
        r.put(
            "/sys/class/kfd/kfd/topology/nodes/1/properties",
            "cpu_cores_count 0\nunique_id 17293822569102704640\nsimd_count 128\nlocation_id 768\n\
             domain 0\ngfx_target_version 120001\n",
        );
        r.put(
            "/proc/self/cgroup",
            "0::/system.slice/radiance.slice/radiance.service\n",
        );
        r.put(
            "/sys/fs/cgroup/system.slice/radiance.slice/radiance.service/memory.max",
            "max\n",
        );
        r.put(
            "/sys/fs/cgroup/system.slice/radiance.slice/memory.max",
            "8589934592\n",
        );
        r.put(
            "/sys/fs/cgroup/system.slice/memory.max",
            "17179869184\n",
        );

        let f = collect(&r.root_str(), Some(&["0000:03:00.0"]));
        assert_eq!(f.host.cgroup_mem_limit, 8i64 << 30);
        let a = f.cards.iter().find(|c| c.bdf == "0000:03:00.0").unwrap();
        let b = f.cards.iter().find(|c| c.bdf == "0000:07:00.0").unwrap();
        assert_eq!(a.gfx, "gfx1201");
        assert_eq!(a.simd, 128);
        assert_eq!(a.busy_percent, 3);
        assert_eq!(a.power_cap_uw, 300_000_000);
        assert_eq!(b.busy_percent, -1);
        assert_eq!(b.power_cap_uw, -1);
        assert!(b.dpm_pcie.is_empty());
        assert!(b.sclk.is_empty());
        assert!(b.vddgfx_offset.is_empty());
        assert_eq!(b.vram_total, 34208743424);
    }

    #[test]
    fn empty_root_and_sample_cards_and_probe() {
        let empty = MockRoot::new("empty");
        let f = collect(&empty.root_str(), None);
        assert!(f.cards.is_empty());
        assert!(f.host.cpu_model.is_empty());
        assert_eq!(f.host.mem_total, -1);
        assert_eq!(f.host.iommu, "off");

        let d = "/sys/bus/pci/devices/0000:03:00.0";
        empty.put(&format!("{d}/power_dpm_force_performance_level"), "auto\n");
        empty.put(
            &format!("{d}/pp_dpm_sclk"),
            "0: 500Mhz\n1: 1800Mhz *\n2: 2350Mhz\n",
        );
        empty.put(&format!("{d}/pp_dpm_mclk"), "0: 96Mhz\n1: 1258Mhz *\n");
        empty.put(&format!("{d}/gpu_busy_percent"), "0\n");
        empty.put(&format!("{d}/hwmon/hwmon3/temp1_input"), "45000\n");
        empty.put(&format!("{d}/hwmon/hwmon3/temp1_label"), "edge\n");
        empty.put(&format!("{d}/hwmon/hwmon3/temp2_input"), "61000\n");
        empty.put(&format!("{d}/hwmon/hwmon3/temp2_label"), "junction\n");
        empty.put(&format!("{d}/hwmon/hwmon3/temp3_input"), "52000\n");
        empty.put(&format!("{d}/hwmon/hwmon3/temp3_label"), "mem\n");
        empty.put(&format!("{d}/hwmon/hwmon3/power1_input"), "31000000\n");

        let e = "/sys/bus/pci/devices/0000:07:00.0";
        empty.put(&format!("{e}/hwmon/hwmon5/temp1_input"), "38000\n");
        empty.put(&format!("{e}/hwmon/hwmon5/power1_average"), "12000000\n");
        empty.put(&format!("{e}/hwmon/hwmon5/power1_input"), "99000000\n");

        let s = sample_cards(
            &empty.root_str(),
            &["0000:03:00.0", "0000:07:00.0", "0000:0b:00.0"],
        );
        assert_eq!(s.len(), 3);
        assert_eq!(s[0].perf_level, "auto");
        assert_eq!(s[0].sclk_cur, "1800Mhz");
        assert_eq!(s[0].mclk_cur, "1258Mhz");
        assert_eq!(s[0].busy_percent, 0);
        assert_eq!(s[0].edge_mc, 45000);
        assert_eq!(s[0].junction_mc, 61000);
        assert_eq!(s[0].mem_mc, 52000);
        assert_eq!(s[0].power_uw, 31_000_000);
        assert_eq!(s[1].edge_mc, 38000);
        assert_eq!(s[1].junction_mc, -1);
        assert_eq!(s[1].power_uw, 12_000_000);
        assert_eq!(s[2].edge_mc, -1);

        let mut host = HostFacts::default();
        probe_process(&mut host);
        assert!(host.memlock_soft == -2 || host.memlock_soft >= 0);
        assert!(!host.io_uring.is_empty());
    }

    #[test]
    fn ffi_helpers_work() {
        let speed = CString::new("32.0 GT/s PCIe").unwrap();
        let gts = unsafe { rad_rust_diag_link_gts(speed.as_ptr()) };
        assert_eq!(gts, 32.0);
        assert_eq!(unsafe { rad_rust_diag_link_gts(std::ptr::null()) }, 0.0);

        let r = build_mock_machine();
        let sclk_path = CString::new(format!(
            "{}/sys/bus/pci/devices/0000:03:00.0/pp_dpm_sclk",
            r.root_str()
        ))
        .unwrap();
        let mut buf = [0 as c_char; 64];
        let n = unsafe { rad_rust_diag_dpm_range(sclk_path.as_ptr(), buf.as_mut_ptr(), buf.len()) };
        let range_str = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert_eq!(range_str, "500-2350 MHz");
        assert_eq!(n, range_str.len());

        let c_root = CString::new(r.root_str()).unwrap();
        let total = unsafe { rad_rust_diag_collect_json(c_root.as_ptr(), std::ptr::null_mut(), 0) };
        assert!(total > 100);
        let mut jbuf = vec![0 as c_char; total + 1];
        let written =
            unsafe { rad_rust_diag_collect_json(c_root.as_ptr(), jbuf.as_mut_ptr(), jbuf.len()) };
        assert_eq!(written, total);
        let json = unsafe { CStr::from_ptr(jbuf.as_ptr()) }.to_str().unwrap();
        assert!(json.starts_with("{\"host\":{"));
        assert!(json.contains("\"bdf\":\"0000:03:00.0\""));
        assert!(json.contains("\"gfx\":\"gfx1201\""));
        assert!(json.contains("\"thp\":{\"enabled\":\"always\""));

        let mut lt_buf = [0 as c_char; 64];
        let lt_n = unsafe {
            rad_rust_diag_link_text(
                RadRustDiagStr::from_str("32.0 GT/s PCIe"),
                16,
                lt_buf.as_mut_ptr(),
                lt_buf.len(),
            )
        };
        assert_eq!(lt_n, "32.0 GT/s x16".len());
        assert_eq!(
            unsafe { CStr::from_ptr(lt_buf.as_ptr()) }.to_str().unwrap(),
            "32.0 GT/s x16"
        );

        let mut wt_buf = [0 as c_char; 32];
        let wt_n = unsafe { rad_rust_diag_watts_text(300_000_000, wt_buf.as_mut_ptr(), wt_buf.len()) };
        assert_eq!(wt_n, "300 W".len());
        assert_eq!(
            unsafe { CStr::from_ptr(wt_buf.as_ptr()) }.to_str().unwrap(),
            "300 W"
        );

        extern "C" fn collect_cb(ctx: *mut c_void, f: *const RadRustDiagFacts) {
            let out = unsafe { &mut *(ctx as *mut Option<Facts>) };
            *out = Some(unsafe { facts_from_c(&*f) });
        }
        let mut collected: Option<Facts> = None;
        let root_str = r.root_str();
        unsafe {
            rad_rust_diag_collect(
                RadRustDiagStr::from_str(&root_str),
                std::ptr::null(),
                -1,
                Some(collect_cb),
                (&mut collected as *mut Option<Facts>) as *mut c_void,
            );
        }
        let f_c = collected.unwrap();
        assert_eq!(f_c, collect(&root_str, None));

        extern "C" fn probe_cb(ctx: *mut c_void, memlock: i64, io_uring: RadRustDiagStr) {
            let out = unsafe { &mut *(ctx as *mut (i64, String)) };
            out.0 = memlock;
            out.1 = unsafe { io_uring.to_string_lossy() };
        }
        let mut probed = (-1i64, String::new());
        unsafe {
            rad_rust_diag_probe_process(
                Some(probe_cb),
                (&mut probed as *mut (i64, String)) as *mut c_void,
            );
        }
        assert!(probed.0 == -2 || probed.0 >= 0);
        assert!(!probed.1.is_empty());
    }
}
