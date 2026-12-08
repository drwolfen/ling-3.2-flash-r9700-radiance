//! Pure Rust diagnostic checks over collected [`Facts`] and [`RunFacts`].
//!
//! Mirrors `core/diag/checks.cpp` conditions, severities, and finding IDs.

use std::collections::BTreeMap;
use std::ffi::c_void;

use rad_core::humanb;

use crate::sysinfo::{
    facts_from_c, link_gts, link_text, watts_text, CardFacts, Facts, PciHop, RadRustDiagFacts,
    RadRustDiagStr, K_BUSY_PERCENT,
};

const K_GIB: i64 = 1i64 << 30;
const K_MIB: i64 = 1i64 << 20;

/// Engine configuration and runtime summary passed to [`check`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunFacts {
    pub version: String,
    pub device_build: bool,
    pub tp: i32,
    pub host_backend: bool,
    pub failed: bool,
    pub p2p: i32,
    pub p2p_forced_off: bool,
    pub p2p_blocked: String,
    pub ignored: Vec<String>,
    pub tp_wire_lossy: bool,
    pub tp_wire_min_kb: i64,
    pub prefix_cache: bool,
    pub prefix_cache_off_why: String,
    pub host_pool_mib: i64,
    pub pinned_bytes: i64,
    pub host_weight_bytes: i64,
    pub file_weight_bytes: i64,
    pub locked_bytes: i64,
    pub ngram_placement: String,
    pub reference_kernels: bool,
    pub profile_ops: bool,
    pub deterministic: bool,
    pub unsupported: bool,
    pub all_options: bool,
    pub environment: Vec<String>,
}

impl Default for RunFacts {
    fn default() -> Self {
        Self {
            version: String::new(),
            device_build: true,
            tp: 1,
            host_backend: false,
            failed: false,
            p2p: -1,
            p2p_forced_off: false,
            p2p_blocked: String::new(),
            ignored: Vec::new(),
            tp_wire_lossy: false,
            tp_wire_min_kb: 0,
            prefix_cache: true,
            prefix_cache_off_why: String::new(),
            host_pool_mib: 0,
            pinned_bytes: -1,
            host_weight_bytes: 0,
            file_weight_bytes: 0,
            locked_bytes: 0,
            ngram_placement: String::new(),
            reference_kernels: false,
            profile_ops: false,
            deterministic: false,
            unsupported: false,
            all_options: false,
            environment: Vec::new(),
        }
    }
}

/// Severity of a diagnostic [`Finding`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FindingLevel {
    Note = 0,
    Warn = 1,
    Incompatible = 2,
}

/// One diagnostic observation with numbers, impact, and remediation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub level: FindingLevel,
    pub id: String,
    pub what: String,
    pub why: String,
    pub fix: String,
}

fn push_finding(
    out: &mut Vec<Finding>,
    level: FindingLevel,
    id: &str,
    what: impl Into<String>,
    why: impl Into<String>,
    fix: impl Into<String>,
) {
    out.push(Finding {
        level,
        id: id.to_string(),
        what: what.into(),
        why: why.into(),
        fix: fix.into(),
    });
}

fn served(f: &Facts) -> Vec<&CardFacts> {
    let mut out: Vec<&CardFacts> = f.cards.iter().filter(|c| c.rank >= 0).collect();
    out.sort_by_key(|c| c.rank);
    out
}

fn translated(f: &Facts) -> bool {
    let mut any = false;
    let mut dma = false;
    for c in served(f) {
        if c.iommu_type.is_empty() {
            continue;
        }
        any = true;
        if c.iommu_type != "identity" {
            dma = true;
        }
    }
    if any {
        dma
    } else {
        f.host.iommu == "translated"
    }
}

fn servable_gpu(c: &CardFacts) -> bool {
    c.vendor == "0x1002" && c.driver == "amdgpu" && c.vram_total >= (4i64 << 30)
}

fn card_name(c: &CardFacts) -> String {
    if c.rank >= 0 {
        format!("card {} (rank {})", c.bdf, c.rank)
    } else {
        format!("card {}", c.bdf)
    }
}

fn hop_link(h: &PciHop, cur: bool) -> String {
    if cur {
        link_text(&h.cur_speed, h.cur_width)
    } else {
        link_text(&h.max_speed, h.max_width)
    }
}

fn check_link_under_load(f: &Facts, out: &mut Vec<Finding>) {
    for c in served(f) {
        if c.busy_percent < K_BUSY_PERCENT {
            continue;
        }
        for h in &c.chain {
            let cur = link_gts(&h.cur_speed);
            let mx = link_gts(&h.max_speed);
            let slow = cur > 0.0 && mx > 0.0 && cur < mx;
            let narrow = h.cur_width > 0 && h.max_width > 0 && h.cur_width < h.max_width;
            if !slow && !narrow {
                continue;
            }
            push_finding(
                out,
                FindingLevel::Warn,
                "link-below-max",
                format!(
                    "{}: the PCIe link at {} runs {} of its {} while the card is {}% busy",
                    card_name(c),
                    h.bdf,
                    hop_link(h, true),
                    hop_link(h, false),
                    c.busy_percent
                ),
                "every copy between host memory and the card -- experts streamed from the host \
                 pool, the all-reduce through host memory, the embedding read in place -- and \
                 every kernel launch's packet fetch cross this link, so the card serves at the \
                 slower link's rate and a tensor-parallel step waits for it",
                "a link stuck one level down after long uptime has been cleared by a reboot; \
                 check that it recovers under load (GET /diagnostics during a long prefill), and \
                 reseat or move the card if it trains narrow",
            );
            break;
        }
        if c.dpm_pcie_cur >= 0 && ((c.dpm_pcie_cur as usize) + 1) < c.dpm_pcie.len() {
            let cur_lvl = &c.dpm_pcie[c.dpm_pcie_cur as usize];
            let top_lvl = c.dpm_pcie.last().map(String::as_str).unwrap_or("");
            push_finding(
                out,
                FindingLevel::Warn,
                "link-dpm-below-top",
                format!(
                    "{}: the card's PCIe power level is {}, not its top level {}, while it is {}% busy",
                    card_name(c),
                    cur_lvl,
                    top_lvl,
                    c.busy_percent
                ),
                "the SMU picks the link's speed from this table; a level below the top under load \
                 is half the host bandwidth or less",
                "a reboot has cleared a level stuck after long uptime; pp_dpm_pcie can pin a level \
                 (echo 2 | sudo tee /sys/class/drm/CARD/device/pp_dpm_pcie with \
                 power_dpm_force_performance_level manual), with the server stopped",
            );
        }
    }
}

fn check_link_capped(f: &Facts, out: &mut Vec<Finding>) {
    for c in served(f) {
        if c.chain.len() < 2 {
            continue;
        }
        let ep = &c.chain[c.chain.len() - 1];
        let card = link_gts(&ep.max_speed);
        for h in &c.chain[..c.chain.len() - 1] {
            let mx = link_gts(&h.max_speed);
            let slower = mx > 0.0 && card > 0.0 && mx < card;
            let narrower = h.max_width > 0 && ep.max_width > 0 && h.max_width < ep.max_width;
            if !slower && !narrower {
                continue;
            }
            push_finding(
                out,
                FindingLevel::Note,
                "link-capped",
                format!(
                    "{}: the card's link is {} at most, and {} above it is {} at most",
                    card_name(c),
                    hop_link(ep, false),
                    h.bdf,
                    hop_link(h, false)
                ),
                "the host side of the link bounds what the card can move to and from host memory: \
                 streamed experts, the host pool and the all-reduce when it goes through host memory",
                "a slot with the card's full width and speed (the board manual says which slots \
                 share lanes), or no riser; nothing to do if the board has no faster slot",
            );
            break;
        }
    }
}

fn check_cards_differ(f: &Facts, out: &mut Vec<Finding>) {
    let cs = served(f);
    if cs.len() < 2 {
        return;
    }
    let mut diffs: Vec<String> = Vec::new();
    let or_unknown = |s: &str| {
        if s.is_empty() {
            "unknown".to_string()
        } else {
            s.to_string()
        }
    };

    let mut check_field = |label: &str, extract: &dyn Fn(&CardFacts) -> String| {
        let mut by: BTreeMap<String, Vec<&str>> = BTreeMap::new();
        for c in &cs {
            by.entry(extract(c)).or_default().push(&c.bdf);
        }
        if by.len() < 2 {
            return;
        }
        let mut d = format!("{label}:");
        for (v, bdfs) in by {
            d.push(' ');
            d.push_str(&v);
            d.push_str(" on");
            for b in bdfs {
                d.push(' ');
                d.push_str(b);
            }
            d.push(';');
        }
        d.pop();
        diffs.push(d);
    };

    check_field("root port link", &|c| {
        if let Some(first) = c.chain.first() {
            or_unknown(&hop_link(first, false))
        } else {
            "unknown".to_string()
        }
    });
    check_field("power cap", &|c| watts_text(c.power_cap_uw));
    check_field("voltage offset", &|c| or_unknown(&c.vddgfx_offset));
    check_field("top PCIe power level", &|c| {
        or_unknown(c.dpm_pcie.last().map(String::as_str).unwrap_or(""))
    });
    check_field("runtime power management", &|c| {
        or_unknown(&c.runtime_control)
    });
    check_field("target", &|c| or_unknown(&c.gfx));

    if diffs.is_empty() {
        return;
    }
    let what = format!(
        "the cards serving this model are not set up alike -- {}",
        diffs.join("; ")
    );
    push_finding(
        out,
        FindingLevel::Warn,
        "cards-differ",
        what,
        "a tensor-parallel step waits for its slowest rank in every all-reduce, so the whole \
         server runs at the pace of the card with the lower limit or the slower link",
        "make the settings match (the power cap and voltage offset are per card under \
         /sys/class/drm/cardN/device; set them with the server stopped)",
    );
}

fn check_power_cap(f: &Facts, out: &mut Vec<Finding>) {
    for c in served(f) {
        if c.power_cap_uw <= 0 || c.power_cap_default_uw <= 0 {
            continue;
        }
        if c.power_cap_uw >= c.power_cap_default_uw {
            continue;
        }
        let drm = if c.drm.is_empty() { "cardN" } else { &c.drm };
        push_finding(
            out,
            FindingLevel::Note,
            "power-cap-below-default",
            format!(
                "{}: the power cap is {} W, below the card's default of {} W",
                card_name(c),
                c.power_cap_uw / 1_000_000,
                c.power_cap_default_uw / 1_000_000
            ),
            "under a sustained load the power cap is what sets the clock on these cards \
             (scripts/cardclock.py shows which limit binds)",
            format!(
                "echo {} | sudo tee /sys/class/drm/{}/device/hwmon/hwmon*/power1_cap restores \
                 the default, with the server stopped; nothing to do if the cap was lowered on \
                 purpose",
                c.power_cap_default_uw, drm
            ),
        );
    }
}

fn check_small_bar(f: &Facts, out: &mut Vec<Finding>) {
    for c in served(f) {
        if c.vram_visible <= 0 || c.vram_total <= 0 {
            continue;
        }
        if (c.vram_visible as i128) * 10 >= (c.vram_total as i128) * 9 {
            continue;
        }
        push_finding(
            out,
            FindingLevel::Warn,
            "small-bar",
            format!(
                "{}: the host and the other cards see {} of its {} of VRAM",
                card_name(c),
                humanb(c.vram_visible),
                humanb(c.vram_total)
            ),
            "without Resizable BAR a peer can address only a window of the card's memory, which \
             limits peer-to-peer collectives and copies into VRAM from the host; the engine also \
             keeps that card's kernel arguments in pinned host memory, and every dispatch reads \
             them across the link",
            "enable Resizable BAR (\"Re-Size BAR Support\" and \"Above 4G Decoding\") in the \
             firmware setup",
        );
    }
}

fn check_od_runtime_pm(f: &Facts, out: &mut Vec<Finding>) {
    for c in served(f) {
        if c.vddgfx_offset.is_empty() || c.vddgfx_offset == "0 mV" {
            continue;
        }
        if c.runtime_control != "auto" {
            continue;
        }
        push_finding(
            out,
            FindingLevel::Note,
            "od-runtime-suspend",
            format!(
                "{}: a voltage offset of {} is set and the card runtime-suspends when idle \
                 (power/control auto)",
                card_name(c),
                c.vddgfx_offset
            ),
            "the driver re-uploads overdrive settings on every resume and can fail to (\"Failed \
             to upload customized OD settings\" in the kernel log); a card that resumed without \
             its offset clocks lower at the same power cap, and in a tensor-parallel world sets \
             the pace for every card",
            format!(
                "echo on | sudo tee /sys/bus/pci/devices/{}/power/control keeps it resumed; check \
                 `journalctl -k | grep -i overdrive` for failed uploads",
                c.bdf
            ),
        );
    }
}

fn check_cwsr(f: &Facts, out: &mut Vec<Finding>) {
    if f.host.cwsr_enable != 0 {
        return;
    }
    let lv = if served(f).is_empty() {
        FindingLevel::Warn
    } else {
        FindingLevel::Incompatible
    };
    push_finding(
        out,
        lv,
        "cwsr-off",
        "amdgpu cwsr_enable is 0",
        "the driver cannot preempt a running queue: any queue eviction (host memory the card maps, \
         moved under memory pressure) waits for a queue a serve never lets drain, and ends in a \
         GPU hang and reset",
        "amdgpu.cwsr_enable=1 as a module option, then rebuild the initramfs and reboot",
    );
}

fn check_huge_pages(f: &Facts, r: &RunFacts, out: &mut Vec<Finding>) {
    if f.host.thp_enabled != "never" {
        return;
    }
    if r.host_pool_mib <= 0 && r.pinned_bytes < K_GIB {
        return;
    }
    let tr = translated(f);
    push_finding(
        out,
        if tr { FindingLevel::Warn } else { FindingLevel::Note },
        "thp-never",
        "transparent huge pages are off (/sys/kernel/mm/transparent_hugepage/enabled is never), so \
         every pinned range is 4 KiB pages",
        if tr {
            "with an IOMMU translating the cards' reads each page is a translation of its own; a \
             host pool streamed at 4 KiB pages measured 10-21% slower prefill"
        } else {
            "with the IOMMU in passthrough the page size has not measured slower; it matters as \
             soon as the IOMMU translates"
        },
        "echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled (or \
         transparent_hugepage=madvise on the kernel command line)",
    );
}

fn check_iommu(f: &Facts, r: &RunFacts, out: &mut Vec<Finding>) {
    if !translated(f) {
        return;
    }
    if r.host_weight_bytes <= 0 && r.host_pool_mib <= 0 && r.tp < 2 {
        return;
    }
    let mut groups = String::new();
    for c in served(f) {
        if !c.iommu_type.is_empty() {
            if !groups.is_empty() {
                groups.push_str(", ");
            }
            groups.push_str(&c.bdf);
            groups.push(' ');
            groups.push_str(&c.iommu_type);
        }
    }
    let detail = if groups.is_empty() {
        f.host.iommu_why.as_str()
    } else {
        groups.as_str()
    };
    let mut fix = String::from(
        "iommu=pt on the kernel command line (amd_iommu=pt / intel_iommu=pt), if \
         nothing on the machine needs DMA isolation; otherwise keep transparent huge \
         pages at madvise or always",
    );
    if r.tp > 1 {
        fix.push_str(
            "; with more than one card, check that peer access survives the change \
             (--p2p on refuses to start without it): iommu=pt removed it on an Intel \
             VT-d host (GUIDE §7.2)",
        );
    }
    push_finding(
        out,
        FindingLevel::Note,
        "iommu-translated",
        format!("the IOMMU translates the cards' DMA ({detail})"),
        "every read a card makes of host memory -- the host pool, the embedding in RAM, the \
         all-reduce through host memory -- goes through an IOMMU translation; with huge pages that \
         is cheap, at 4 KiB pages it measured 10-21% prefill",
        fix,
    );
}

fn check_memory(f: &Facts, r: &RunFacts, out: &mut Vec<Finding>) {
    let h = &f.host;
    if h.mem_available >= 0
        && h.mem_total > 0
        && (h.mem_available < 2 * K_GIB || (h.mem_available as i128) * 20 < h.mem_total as i128)
    {
        push_finding(
            out,
            FindingLevel::Warn,
            "memory-low",
            format!(
                "{} of {} of RAM is available after startup",
                humanb(h.mem_available),
                humanb(h.mem_total)
            ),
            "the page cache is what a container read in place and the n-gram rows read from disk \
             come through; with it starved every step waits on the drive, and the kernel starts \
             reclaiming and swapping",
            "lower --host-pool-mib or --prefix-cache-mib, or stop what else holds memory",
        );
    }
    if h.swap_total > 0 && h.swap_free >= 0 && h.swap_total - h.swap_free > 256 * K_MIB {
        push_finding(
            out,
            FindingLevel::Note,
            "swap-in-use",
            format!("{} of swap is in use", humanb(h.swap_total - h.swap_free)),
            "a host thread that faults on a swapped page stalls the step it is part of",
            "free memory, or turn swap off on a machine that only serves",
        );
    }
    if h.cgroup_mem_limit > 0
        && h.mem_total > 0
        && h.cgroup_mem_limit < h.mem_total
        && r.pinned_bytes > 0
        && (r.pinned_bytes as i128) * 10 > (h.cgroup_mem_limit as i128) * 8
    {
        push_finding(
            out,
            FindingLevel::Warn,
            "cgroup-limit",
            format!(
                "the container's memory limit is {} and the process pins {}",
                humanb(h.cgroup_mem_limit),
                humanb(r.pinned_bytes)
            ),
            "pinned memory counts against the limit and cannot be reclaimed; what is left is all \
             the page cache and the process's own allocations get before the OOM killer",
            "raise the container's memory limit or lower the pools",
        );
    }
}

fn check_memlock(f: &Facts, r: &RunFacts, out: &mut Vec<Finding>) {
    if f.host.memlock_soft == -2 || f.host.memlock_soft < 0 {
        return;
    }
    if r.locked_bytes > 0 || r.ngram_placement != "disk" {
        return;
    }
    push_finding(
        out,
        FindingLevel::Note,
        "memlock-limited",
        format!(
            "RLIMIT_MEMLOCK is {} and the n-gram table is read from the container on disk",
            humanb(f.host.memlock_soft)
        ),
        "a locked copy of the table in RAM is one of the faster tiers, and the memlock limit is \
         one of the things that keeps --ngram-placement auto off it",
        "Docker: ulimits memlock -1 (--ulimit memlock=-1); systemd: LimitMEMLOCK=infinity",
    );
}

fn check_cpu(f: &Facts, out: &mut Vec<Finding>) {
    let h = &f.host;
    if h.cpu_governor.is_empty() || h.cpu_governor == "performance" {
        return;
    }
    if h.cpu_governor == "powersave" && h.cpu_epp == "performance" {
        return;
    }
    if h.cpu_governor == "schedutil" {
        return;
    }
    let epp = if h.cpu_epp.is_empty() {
        String::new()
    } else {
        format!(" with energy preference {}", h.cpu_epp)
    };
    push_finding(
        out,
        FindingLevel::Note,
        "cpu-governor",
        format!("the CPU governor is {}{}", h.cpu_governor, epp),
        "the host side of a step -- scheduling, sampling, the n-gram gather, launch bookkeeping -- \
         is single-threaded per rank, and a core that ramps slowly shows as host gap between steps",
        "cpupower frequency-set -g performance, or echo performance | sudo tee \
         /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference",
    );
}

fn check_engine(f: &Facts, r: &RunFacts, out: &mut Vec<Finding>) {
    let mut gpus = String::new();
    for c in &f.cards {
        if servable_gpu(c) {
            if !gpus.is_empty() {
                gpus.push_str(", ");
            }
            gpus.push_str(&c.bdf);
            if !c.gfx.is_empty() {
                gpus.push(' ');
                gpus.push_str(&c.gfx);
            }
        }
    }
    if r.host_backend && !gpus.is_empty() {
        push_finding(
            out,
            FindingLevel::Warn,
            "host-backend",
            format!("the engine serves on the CPU although this machine has an AMD GPU ({gpus})"),
            if r.device_build {
                "the device runtime found no card it could use, so every op runs on the host"
            } else {
                "this build has no device runtime (built without HIP), so every op runs on the host"
            },
            if r.device_build {
                "the device lines at the top of the log say why: /dev/kfd and /dev/dri must be \
                 passed to a container with the render and video groups, ROCm must support the \
                 card, and HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES must not hide it"
            } else {
                "build with ROCm (RAD_WITH_HIP=ON, hipcc on the PATH), or run the image"
            },
        );
    }
    for why in &r.ignored {
        push_finding(
            out,
            FindingLevel::Note,
            "device-ignored",
            format!("a device was left out: {why}"),
            "a rank placed on a slower or different card would set the pace of every step",
            "ROCR_VISIBLE_DEVICES names the cards to use explicitly",
        );
    }
    if r.tp > 1 && r.p2p == 0 && !r.p2p_forced_off {
        let blocked = if r.p2p_blocked.is_empty() {
            String::new()
        } else {
            format!(" ({})", r.p2p_blocked)
        };
        push_finding(
            out,
            FindingLevel::Note,
            "p2p-off",
            format!("the cards cannot reach each other's memory directly{blocked}"),
            "the collectives exchange through pinned host memory, which crosses each card's link twice",
            "peer access needs Resizable BAR and the cards under one root complex; whether the \
             IOMMU's mode allows it depends on the platform -- iommu=pt removed it on an Intel \
             VT-d host (GUIDE §7.2) -- so check `--p2p on`, which refuses to start without it, \
             before and after changing the mode",
        );
    }
    if r.tp > 1 && r.tp_wire_lossy {
        push_finding(
            out,
            FindingLevel::Note,
            "tp-wire-lossy",
            format!(
                "--tp-wire wht6: all-reduce messages from {} KiB up carry a quantised payload",
                r.tp_wire_min_kb
            ),
            "faster prefill, but the model does not compute the exact function; two runs on \
             different world sizes are not comparable token for token",
            "--tp-wire exact when exactness matters more than prefill speed",
        );
    }
    if !r.prefix_cache && r.prefix_cache_off_why.is_empty() {
        push_finding(
            out,
            FindingLevel::Note,
            "prefix-cache-off",
            "prefix caching is off (--no-prefix-cache)",
            "every request prefills its whole prompt, including the conversation it shares with \
             the turn before",
            "drop --no-prefix-cache",
        );
    }
    if r.host_weight_bytes > 0 {
        push_finding(
            out,
            FindingLevel::Note,
            "experts-from-host",
            format!(
                "{} of weights a rank live in the pinned host pool and cross PCIe when they are used",
                humanb(r.host_weight_bytes)
            ),
            "a prefill step streams every routed layer's pooled experts onto the card, so its speed \
             is bounded by the link; decode reads the ones it routes to",
            "more VRAM for the experts: a shorter --max-model-len or fewer --max-num-seqs, \
             --embedding-placement ram, --kv-cache-dtype i8, or more cards (--tp)",
        );
    }
    if r.file_weight_bytes > 0 {
        push_finding(
            out,
            FindingLevel::Warn,
            "weights-from-disk",
            format!(
                "{} of weights a rank are read from the container on disk as they are needed",
                humanb(r.file_weight_bytes)
            ),
            "a step that needs them is paced by the drive",
            "a larger --host-pool-mib (if RAM allows) or more VRAM for the weights",
        );
    }
    if r.reference_kernels {
        push_finding(
            out,
            FindingLevel::Warn,
            "reference-kernels",
            "--debug-accept-reference-kernels: ops may run on the reference implementation",
            "the reference library is an oracle, orders of magnitude slower than a device kernel",
            "install a kernel library for this card and drop the flag",
        );
    }
    if r.profile_ops {
        push_finding(
            out,
            FindingLevel::Warn,
            "profile-ops",
            "--profile-ops times every op, which restores synchronisations",
            "the run is slower and its numbers are not comparable against an unprofiled one",
            "drop --profile-ops for anything measured",
        );
    }
}

/// Returns only the machine-level incompatible findings (sorted highest severity first).
pub fn incompatible(f: &Facts) -> Vec<Finding> {
    let mut out = Vec::new();
    check_cwsr(f, &mut out);
    out.sort_by(|a, b| b.level.cmp(&a.level));
    out
}

/// Runs all diagnostic checks over `f` and `r`, sorted stably from `Incompatible` to `Note`.
pub fn check(f: &Facts, r: &RunFacts) -> Vec<Finding> {
    let mut out = incompatible(f);
    check_engine(f, r, &mut out);
    check_link_under_load(f, &mut out);
    check_cards_differ(f, &mut out);
    check_link_capped(f, &mut out);
    check_small_bar(f, &mut out);
    check_power_cap(f, &mut out);
    check_od_runtime_pm(f, &mut out);
    check_memory(f, r, &mut out);
    check_huge_pages(f, r, &mut out);
    check_iommu(f, r, &mut out);
    check_memlock(f, r, &mut out);
    check_cpu(f, &mut out);
    out.sort_by(|a, b| b.level.cmp(&a.level));
    out
}

/// Runs all diagnostic checks over `f` using default [`RunFacts`].
pub fn check_facts(f: &Facts) -> Vec<Finding> {
    check(f, &RunFacts::default())
}

/// Returns the banner lines displayed when starting with `--proceed-with-incompatible-configuration`.
pub fn unsupported_banner() -> Vec<String> {
    const TEXT: [&str; 5] = [
        "UNSUPPORTED CONFIGURATION -- started with --proceed-with-incompatible-configuration.",
        "This machine is set up in a way radiance refuses to run on, and it was started anyway.",
        "ALL GUARANTEES ARE OFF: correctness, speed and stability are not tested here, and",
        "problems seen on this configuration are not supported. The startup report lists what",
        "is incompatible and how to fix it.",
    ];
    let w = TEXT.iter().map(|s| s.len()).max().unwrap_or(0);
    let bar = "!".repeat(w + 8);
    let mut out = Vec::with_capacity(TEXT.len() + 2);
    out.push(bar.clone());
    for t in TEXT {
        out.push(format!("!!  {t}{}  !!", " ".repeat(w - t.len())));
    }
    out.push(bar);
    out
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RadRustDiagRunFacts {
    pub version: RadRustDiagStr,
    pub device_build: bool,
    pub tp: i32,
    pub host_backend: bool,
    pub failed: bool,
    pub p2p: i32,
    pub p2p_forced_off: bool,
    pub p2p_blocked: RadRustDiagStr,
    pub ignored: *const RadRustDiagStr,
    pub ignored_len: usize,
    pub tp_wire_lossy: bool,
    pub tp_wire_min_kb: i64,
    pub prefix_cache: bool,
    pub prefix_cache_off_why: RadRustDiagStr,
    pub host_pool_mib: i64,
    pub pinned_bytes: i64,
    pub host_weight_bytes: i64,
    pub file_weight_bytes: i64,
    pub locked_bytes: i64,
    pub ngram_placement: RadRustDiagStr,
    pub reference_kernels: bool,
    pub profile_ops: bool,
    pub deterministic: bool,
    pub unsupported: bool,
    pub all_options: bool,
    pub environment: *const RadRustDiagStr,
    pub environment_len: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RadRustDiagFinding {
    pub level: i32,
    pub id: RadRustDiagStr,
    pub what: RadRustDiagStr,
    pub why: RadRustDiagStr,
    pub fix: RadRustDiagStr,
}

unsafe fn run_facts_from_c(r: &RadRustDiagRunFacts) -> RunFacts {
    let ignored_slice = if r.ignored.is_null() || r.ignored_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(r.ignored, r.ignored_len)
    };
    let env_slice = if r.environment.is_null() || r.environment_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(r.environment, r.environment_len)
    };
    RunFacts {
        version: r.version.to_string_lossy(),
        device_build: r.device_build,
        tp: r.tp,
        host_backend: r.host_backend,
        failed: r.failed,
        p2p: r.p2p,
        p2p_forced_off: r.p2p_forced_off,
        p2p_blocked: r.p2p_blocked.to_string_lossy(),
        ignored: ignored_slice.iter().map(|s| s.to_string_lossy()).collect(),
        tp_wire_lossy: r.tp_wire_lossy,
        tp_wire_min_kb: r.tp_wire_min_kb,
        prefix_cache: r.prefix_cache,
        prefix_cache_off_why: r.prefix_cache_off_why.to_string_lossy(),
        host_pool_mib: r.host_pool_mib,
        pinned_bytes: r.pinned_bytes,
        host_weight_bytes: r.host_weight_bytes,
        file_weight_bytes: r.file_weight_bytes,
        locked_bytes: r.locked_bytes,
        ngram_placement: r.ngram_placement.to_string_lossy(),
        reference_kernels: r.reference_kernels,
        profile_ops: r.profile_ops,
        deterministic: r.deterministic,
        unsupported: r.unsupported,
        all_options: r.all_options,
        environment: env_slice.iter().map(|s| s.to_string_lossy()).collect(),
    }
}

fn emit_findings_c(
    findings: &[Finding],
    cb: Option<extern "C" fn(*mut c_void, *const RadRustDiagFinding, usize)>,
    ctx: *mut c_void,
) {
    let Some(f) = cb else {
        return;
    };
    let views: Vec<RadRustDiagFinding> = findings
        .iter()
        .map(|x| RadRustDiagFinding {
            level: x.level as i32,
            id: RadRustDiagStr::from_str(&x.id),
            what: RadRustDiagStr::from_str(&x.what),
            why: RadRustDiagStr::from_str(&x.why),
            fix: RadRustDiagStr::from_str(&x.fix),
        })
        .collect();
    f(ctx, views.as_ptr(), views.len());
}

/// C ABI wrapper for [`incompatible`], passing the findings slice synchronously to `cb`.
///
/// # Safety
/// `facts` and all borrowed string/slice pointers inside it must be valid; `cb` must not retain
/// pointers from `findings` past return.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_incompatible(
    facts: *const RadRustDiagFacts,
    cb: Option<extern "C" fn(*mut c_void, *const RadRustDiagFinding, usize)>,
    ctx: *mut c_void,
) {
    let f = match facts.as_ref() {
        Some(ptr) => facts_from_c(ptr),
        None => Facts::default(),
    };
    let out = incompatible(&f);
    emit_findings_c(&out, cb, ctx);
}

/// C ABI wrapper for [`check`], passing the findings slice synchronously to `cb`.
///
/// # Safety
/// `facts` and `run` (and all borrowed pointers inside them) must be valid; `cb` must not retain
/// pointers from `findings` past return.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_diag_check(
    facts: *const RadRustDiagFacts,
    run: *const RadRustDiagRunFacts,
    cb: Option<extern "C" fn(*mut c_void, *const RadRustDiagFinding, usize)>,
    ctx: *mut c_void,
) {
    let f = match facts.as_ref() {
        Some(ptr) => facts_from_c(ptr),
        None => Facts::default(),
    };
    let r = match run.as_ref() {
        Some(ptr) => run_facts_from_c(ptr),
        None => RunFacts::default(),
    };
    let out = check(&f, &r);
    emit_findings_c(&out, cb, ctx);
}

/// C ABI wrapper for [`unsupported_banner`], passing the banner lines synchronously to `cb`.
///
/// # Safety
/// `cb` must not retain pointers from `lines` past return.
#[no_mangle]
pub extern "C" fn rad_rust_diag_unsupported_banner(
    cb: Option<extern "C" fn(*mut c_void, *const RadRustDiagStr, usize)>,
    ctx: *mut c_void,
) {
    let Some(f) = cb else {
        return;
    };
    let lines = unsupported_banner();
    let views: Vec<RadRustDiagStr> = lines.iter().map(|s| RadRustDiagStr::from_str(s)).collect();
    f(ctx, views.as_ptr(), views.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::collect;
    use crate::sysinfo::tests::build_mock_machine;

    fn served_machine() -> Facts {
        let r = build_mock_machine();
        let mut f = collect(&r.root_str(), None);
        for c in &mut f.cards {
            if c.bdf == "0000:03:00.0" {
                c.rank = 0;
                c.device = 0;
            }
            if c.bdf == "0000:07:00.0" {
                c.rank = 1;
                c.device = 1;
            }
        }
        f
    }

    fn has(v: &[Finding], id: &str, lv: FindingLevel) -> bool {
        v.iter().any(|x| x.id == id && x.level == lv)
    }

    fn has_id(v: &[Finding], id: &str) -> bool {
        v.iter().any(|x| x.id == id)
    }

    #[test]
    fn link_warnings_under_load_and_quiet_when_idle() {
        let mut f = served_machine();
        let found = check_facts(&f);
        assert!(has(&found, "link-below-max", FindingLevel::Warn));
        assert!(has(&found, "link-dpm-below-top", FindingLevel::Warn));
        let lbm = found.iter().find(|x| x.id == "link-below-max").unwrap();
        assert!(lbm.what.contains("0000:00:01.3"));
        assert!(lbm.what.contains("0000:07:00.0"));

        for c in &mut f.cards {
            c.busy_percent = 0;
        }
        let idle = check_facts(&f);
        assert!(!has_id(&idle, "link-below-max"));
        assert!(!has_id(&idle, "link-dpm-below-top"));
    }

    #[test]
    fn card_settings_and_unserved_igpu_ignored() {
        let f = served_machine();
        let found = check_facts(&f);
        assert!(has(&found, "cards-differ", FindingLevel::Warn));
        let diff = found.iter().find(|x| x.id == "cards-differ").unwrap();
        assert!(diff.what.contains("power cap"));
        assert!(diff.what.contains("280 W"));
        assert!(has(&found, "power-cap-below-default", FindingLevel::Note));
        assert!(has(&found, "od-runtime-suspend", FindingLevel::Note));
        assert!(has(&found, "cpu-governor", FindingLevel::Note));
        assert!(has(&found, "link-capped", FindingLevel::Note));
        for x in &found {
            assert!(!x.what.contains("1b:00.0"));
        }

        let mut alike = served_machine();
        for c in &mut alike.cards {
            c.power_cap_uw = c.power_cap_max_uw;
            c.runtime_control = "on".to_string();
            c.busy_percent = 0;
            if let Some(first) = c.chain.first_mut() {
                first.max_width = 8;
            }
        }
        let alike_found = check_facts(&alike);
        assert!(!has_id(&alike_found, "cards-differ"));
        assert!(!has_id(&alike_found, "power-cap-below-default"));
        assert!(!has_id(&alike_found, "od-runtime-suspend"));
    }

    #[test]
    fn host_and_incompatible_and_memlock_and_bar_findings() {
        let mut f = served_machine();
        let mut run = RunFacts::default();
        assert!(!has_id(&check(&f, &run), "cwsr-off"));

        f.host.cwsr_enable = 0;
        f.host.thp_enabled = "never".to_string();
        f.host.memlock_soft = 65536;
        for c in &mut f.cards {
            c.iommu_type = "DMA-FQ".to_string();
            if c.rank == 0 {
                c.vram_visible = 256 << 20;
            }
        }
        f.host.mem_available = 1i64 << 30;
        f.host.swap_total = 8i64 << 30;
        f.host.swap_free = 6i64 << 30;
        f.host.cgroup_mem_limit = 16i64 << 30;
        run.host_pool_mib = 12288;
        run.pinned_bytes = 15i64 << 30;
        run.ngram_placement = "disk".to_string();

        let found = check(&f, &run);
        assert!(has(&found, "cwsr-off", FindingLevel::Incompatible));
        assert!(has(&found, "thp-never", FindingLevel::Warn));
        assert!(has(&found, "iommu-translated", FindingLevel::Note));
        assert!(has(&found, "memory-low", FindingLevel::Warn));
        assert!(has(&found, "swap-in-use", FindingLevel::Note));
        assert!(has(&found, "cgroup-limit", FindingLevel::Warn));
        assert!(has(&found, "memlock-limited", FindingLevel::Note));
        assert!(has(&found, "small-bar", FindingLevel::Warn));

        for w in found.windows(2) {
            assert!(w[0].level >= w[1].level);
        }

        for c in &mut f.cards {
            c.iommu_type = "identity".to_string();
        }
        assert!(has(&check(&f, &run), "thp-never", FindingLevel::Note));

        let bad = incompatible(&f);
        assert_eq!(bad.len(), 1);
        assert!(has(&bad, "cwsr-off", FindingLevel::Incompatible));

        for c in &mut f.cards {
            c.rank = -1;
        }
        assert!(has(&incompatible(&f), "cwsr-off", FindingLevel::Warn));
    }

    #[test]
    fn engine_findings_and_banner() {
        let mut f = served_machine();
        let mut run = RunFacts {
            tp: 2,
            tp_wire_lossy: true,
            tp_wire_min_kb: 128,
            prefix_cache: false,
            host_weight_bytes: 20i64 << 30,
            file_weight_bytes: 4i64 << 30,
            p2p: 0,
            p2p_blocked: "0->1".to_string(),
            ignored: vec!["ignored 2:gfx1036".to_string()],
            reference_kernels: true,
            profile_ops: true,
            ..RunFacts::default()
        };
        let found = check(&f, &run);
        assert!(has(&found, "tp-wire-lossy", FindingLevel::Note));
        assert!(has(&found, "prefix-cache-off", FindingLevel::Note));
        assert!(has(&found, "experts-from-host", FindingLevel::Note));
        assert!(has(&found, "weights-from-disk", FindingLevel::Warn));
        assert!(has(&found, "p2p-off", FindingLevel::Note));
        assert!(has(&found, "device-ignored", FindingLevel::Note));
        assert!(has(&found, "reference-kernels", FindingLevel::Warn));
        assert!(has(&found, "profile-ops", FindingLevel::Warn));
        assert!(!has_id(&found, "host-backend"));

        for c in &mut f.cards {
            c.rank = -1;
        }
        run.host_backend = true;
        assert!(has(&check(&f, &run), "host-backend", FindingLevel::Warn));

        let banner = unsupported_banner();
        assert_eq!(banner.len(), 7);
        assert!(banner[1].contains("UNSUPPORTED CONFIGURATION"));

        extern "C" fn banner_cb(ctx: *mut c_void, lines: *const RadRustDiagStr, len: usize) {
            let out = unsafe { &mut *(ctx as *mut Vec<String>) };
            let slice = unsafe { std::slice::from_raw_parts(lines, len) };
            for s in slice {
                out.push(unsafe { s.to_string_lossy() });
            }
        }
        let mut c_banner = Vec::new();
        rad_rust_diag_unsupported_banner(
            Some(banner_cb),
            (&mut c_banner as *mut Vec<String>) as *mut c_void,
        );
        assert_eq!(c_banner, banner);

        extern "C" fn findings_cb(ctx: *mut c_void, ptr: *const RadRustDiagFinding, len: usize) {
            let out = unsafe { &mut *(ctx as *mut Vec<(i32, String)>) };
            let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
            for f in slice {
                out.push((f.level, unsafe { f.id.to_string_lossy() }));
            }
        }
        let mut c_incompat = Vec::new();
        let mut f_bad = served_machine();
        f_bad.host.cwsr_enable = 0;
        let host_c = crate::sysinfo::RadRustDiagHostFacts {
            cpu_model: RadRustDiagStr::from_str(&f_bad.host.cpu_model),
            cores: f_bad.host.cores,
            threads: f_bad.host.threads,
            mem_total: f_bad.host.mem_total,
            mem_available: f_bad.host.mem_available,
            swap_total: f_bad.host.swap_total,
            swap_free: f_bad.host.swap_free,
            kernel: RadRustDiagStr::from_str(&f_bad.host.kernel),
            distro: RadRustDiagStr::from_str(&f_bad.host.distro),
            container: RadRustDiagStr::from_str(&f_bad.host.container),
            cgroup_mem_limit: f_bad.host.cgroup_mem_limit,
            memlock_soft: f_bad.host.memlock_soft,
            thp_enabled: RadRustDiagStr::from_str(&f_bad.host.thp_enabled),
            thp_defrag: RadRustDiagStr::from_str(&f_bad.host.thp_defrag),
            thp_shmem: RadRustDiagStr::from_str(&f_bad.host.thp_shmem),
            iommu: RadRustDiagStr::from_str(&f_bad.host.iommu),
            iommu_why: RadRustDiagStr::from_str(&f_bad.host.iommu_why),
            cmdline: RadRustDiagStr::from_str(&f_bad.host.cmdline),
            ttm_pages_limit: f_bad.host.ttm_pages_limit,
            page_size: f_bad.host.page_size,
            cwsr_enable: f_bad.host.cwsr_enable,
            io_uring: RadRustDiagStr::from_str(&f_bad.host.io_uring),
            cpu_governor: RadRustDiagStr::from_str(&f_bad.host.cpu_governor),
            cpu_epp: RadRustDiagStr::from_str(&f_bad.host.cpu_epp),
            cpu_driver: RadRustDiagStr::from_str(&f_bad.host.cpu_driver),
            runtime: RadRustDiagStr::from_str(&f_bad.host.runtime),
            media: RadRustDiagStr::from_str(&f_bad.host.media),
        };
        let facts_c = RadRustDiagFacts {
            host: host_c,
            cards: std::ptr::null(),
            cards_len: 0,
        };
        unsafe {
            rad_rust_diag_incompatible(
                &facts_c,
                Some(findings_cb),
                (&mut c_incompat as *mut Vec<(i32, String)>) as *mut c_void,
            );
        }
        assert_eq!(c_incompat, vec![(FindingLevel::Warn as i32, "cwsr-off".to_string())]);
    }
}
