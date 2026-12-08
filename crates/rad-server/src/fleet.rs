//! Pure-host fleet routing, scheduling, room planning, quantum/swap-hold,
//! sysfs/procfs health telemetry, status/placement JSON, and Prometheus metrics.

use core::ffi::c_void;
use core::fmt::Write as _;
use core::slice;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use rad_core::{humanb, RAD_OK};

use crate::json_partial::{json_escape_into, json_quote_append};
use crate::metrics::esc_label;
use crate::oai::{append_shortest_f64, parse_json_bounded, BytesCb, RadRustStrSlice};

extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}
const LINUX_ESRCH: i32 = 3;

pub const K_MIB: i64 = 1 << 20;
pub const K_QUEUE_BYTES: i64 = 41 * K_MIB;
pub const K_RESERVE_QUEUES: i32 = 8;
pub const K_MAX_QUEUES_AHEAD: i32 = 24;
pub const K_KEEP_QUEUES: i32 = 4;
pub const K_HOST_FLOOR: i64 = 8 << 30;
pub const K_FILL_SLACK: i64 = 2 << 30;
pub const K_PROMOTE_CHUNK: i64 = 64 << 20;

#[inline]
unsafe fn slice_from_raw<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

#[inline]
unsafe fn str_from_raw<'a>(ptr: *const u8, len: usize) -> &'a str {
    let b = unsafe { slice_from_raw(ptr, len) };
    core::str::from_utf8(b).unwrap_or("")
}

#[inline]
fn emit_bytes(cb: Option<BytesCb>, ctx: *mut c_void, b: &[u8]) {
    if let Some(f) = cb {
        if !b.is_empty() {
            f(ctx, b.as_ptr(), b.len());
        }
    }
}

fn append_json_str(out: &mut String, s: &str) {
    if !json_quote_append(out, s.as_bytes()) {
        out.push('"');
        json_escape_into(out, s);
        out.push('"');
    }
}

pub fn cards_str(cards: &[i32]) -> String {
    let mut s = String::new();
    for &c in cards {
        if !s.is_empty() {
            s.push(',');
        }
        let _ = write!(s, "{c}");
    }
    s
}

/* ================================================================== sysfs / procfs / fs */

fn sysfs_number(path: &Path) -> Option<f64> {
    let s = fs::read_to_string(path).ok()?;
    let tok = s.split_whitespace().next()?;
    tok.parse::<f64>().ok()
}

fn card_temp_mc(hwmon: &Path) -> Option<f64> {
    for i in 1..=8 {
        let label_p = hwmon.join(format!("temp{i}_label"));
        if let Ok(lbl) = fs::read_to_string(&label_p) {
            if lbl.split_whitespace().next() == Some("junction") {
                if let Some(mc) = sysfs_number(&hwmon.join(format!("temp{i}_input"))) {
                    if mc >= 0.0 {
                        return Some(mc);
                    }
                }
                break;
            }
        }
    }
    sysfs_number(&hwmon.join("temp1_input")).filter(|&v| v >= 0.0)
}

fn hwmon_labelled(hwmon: &Path, kind: &str, label: &str) -> Option<f64> {
    for i in 1..=8 {
        let label_p = hwmon.join(format!("{kind}{i}_label"));
        if let Ok(lbl) = fs::read_to_string(&label_p) {
            if lbl.split_whitespace().next() == Some(label) {
                return sysfs_number(&hwmon.join(format!("{kind}{i}_input"))).filter(|&v| v >= 0.0);
            }
        }
    }
    None
}

pub fn dpm_current_mhz_str(contents: &str) -> Option<f64> {
    for line in contents.lines() {
        if !line.contains('*') {
            continue;
        }
        let colon = line.find(':')?;
        let rest = line[colon + 1..].trim_start();
        let end = rest
            .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != '+')
            .unwrap_or(rest.len());
        if end == 0 {
            return None;
        }
        return rest[..end].parse::<f64>().ok();
    }
    None
}

fn dpm_current_mhz(path: &Path) -> Option<f64> {
    let s = fs::read_to_string(path).ok()?;
    dpm_current_mhz_str(&s)
}

/// Appends card telemetry fields (leading comma per field) for `/sys/bus/pci/devices/<bdf>`.
pub fn append_card_telemetry_fields(out: &mut String, bdf: &str) {
    if bdf.is_empty() {
        return;
    }
    let dev = Path::new("/sys/bus/pci/devices").join(bdf);
    if let Some(busy) = sysfs_number(&dev.join("gpu_busy_percent")).filter(|&v| v >= 0.0) {
        out.push_str(",\"busy\":");
        append_shortest_f64(out, busy / 100.0);
    }
    if let Some(busy) = sysfs_number(&dev.join("mem_busy_percent")).filter(|&v| v >= 0.0) {
        out.push_str(",\"mem_busy\":");
        append_shortest_f64(out, busy / 100.0);
    }
    let mut sclk_hz: Option<f64> = None;
    let mut mclk_hz: Option<f64> = None;
    if let Ok(entries) = fs::read_dir(dev.join("hwmon")) {
        if let Some(entry) = entries.flatten().next() {
            let hp = entry.path();
            let uw = sysfs_number(&hp.join("power1_average"))
                .filter(|&v| v >= 0.0)
                .or_else(|| sysfs_number(&hp.join("power1_input")).filter(|&v| v >= 0.0));
            if let Some(v) = uw {
                out.push_str(",\"power_w\":");
                append_shortest_f64(out, v / 1e6);
            }
            if let Some(mc) = card_temp_mc(&hp) {
                out.push_str(",\"temp_c\":");
                append_shortest_f64(out, mc / 1000.0);
            }
            if let Some(mc) = hwmon_labelled(&hp, "temp", "mem") {
                out.push_str(",\"temp_mem_c\":");
                append_shortest_f64(out, mc / 1000.0);
            }
            sclk_hz = hwmon_labelled(&hp, "freq", "sclk");
            mclk_hz = hwmon_labelled(&hp, "freq", "mclk");
            let pwm = sysfs_number(&hp.join("pwm1")).filter(|&v| v >= 0.0);
            let pwm_max = sysfs_number(&hp.join("pwm1_max")).filter(|&v| v > 0.0);
            if let (Some(p), Some(pm)) = (pwm, pwm_max) {
                out.push_str(",\"fan_pct\":");
                append_shortest_f64(out, (p / pm * 100.0).min(100.0));
            } else if let Some(rpm) = sysfs_number(&hp.join("fan1_input")).filter(|&v| v >= 0.0) {
                out.push_str(",\"fan_rpm\":");
                append_shortest_f64(out, rpm);
            }
        }
    }
    let sclk = sclk_hz
        .map(|hz| hz / 1e6)
        .or_else(|| dpm_current_mhz(&dev.join("pp_dpm_sclk")));
    let mclk = mclk_hz
        .map(|hz| hz / 1e6)
        .or_else(|| dpm_current_mhz(&dev.join("pp_dpm_mclk")));
    if let Some(v) = sclk.filter(|&x| x >= 0.0) {
        out.push_str(",\"sclk_mhz\":");
        append_shortest_f64(out, v);
    }
    if let Some(v) = mclk.filter(|&x| x >= 0.0) {
        out.push_str(",\"mclk_mhz\":");
        append_shortest_f64(out, v);
    }
}

pub fn parse_meminfo_str(s: &str) -> (i64, i64) {
    let mut total = -1i64;
    let mut avail = -1i64;
    for line in s.lines() {
        if total < 0 {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|t| t.parse::<i64>().ok())
                {
                    if kb > 0 {
                        total = kb * 1024;
                    }
                }
            }
        }
        if avail < 0 {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|t| t.parse::<i64>().ok())
                {
                    avail = kb * 1024;
                }
            }
        }
        if total >= 0 && avail >= 0 {
            break;
        }
    }
    (total, avail)
}

pub fn host_available(cgroup_least_room: i64) -> i64 {
    let avail = fs::read_to_string("/proc/meminfo")
        .map(|s| parse_meminfo_str(&s).1)
        .unwrap_or(-1);
    let mem = if avail < 0 { i64::MAX } else { avail };
    mem.min(cgroup_least_room)
}

pub fn mem_total_bytes() -> i64 {
    fs::read_to_string("/proc/meminfo")
        .map(|s| parse_meminfo_str(&s).0)
        .unwrap_or(-1)
}

pub fn host_budget(explicit_mib: i64, phys_bytes: i64, cgroup_least_room: i64) -> i64 {
    if explicit_mib > 0 {
        return explicit_mib * K_MIB;
    }
    phys_bytes.min(cgroup_least_room) / 4 * 3
}

pub fn source_bytes(path: &Path) -> i64 {
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len() as i64;
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0i64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file() {
                if let Ok(m) = entry.metadata() {
                    total = total.saturating_add(m.len() as i64);
                }
            }
        }
    }
    total
}

pub fn first_guess(
    last_claim: i64,
    has_gpu_mem_mib: bool,
    gpu_mem_mib: i64,
    model_path: &str,
    tp: i32,
) -> i64 {
    let mut guess = last_claim;
    if has_gpu_mem_mib {
        guess = gpu_mem_mib * K_MIB;
    }
    if guess <= 0 {
        guess = source_bytes(Path::new(model_path)) / tp.max(1) as i64 + 1024 * K_MIB;
    }
    guess
}

pub fn parse_stale_pid(filename: &str) -> Option<i64> {
    let rest = filename
        .strip_prefix("radiance-park-")
        .or_else(|| filename.strip_prefix("radiance-vmem-"))
        .or_else(|| filename.strip_prefix("radiance-ckpt-"))?;
    let dash = rest.find('-')?;
    let pid = rest[..dash].parse::<i64>().ok()?;
    (pid > 0).then_some(pid)
}

pub fn sweep_stale_files(dirs: &[&str]) {
    let mut seen = BTreeSet::new();
    for &dir in dirs {
        if dir.is_empty() || !seen.insert(dir) {
            continue;
        }
        let Ok(rd) = fs::read_dir(dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Some(pid) = parse_stale_pid(name_str) else {
                continue;
            };
            let alive = unsafe { kill(pid as i32, 0) } == 0
                || std::io::Error::last_os_error().raw_os_error() != Some(LINUX_ESRCH);
            if !alive {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/* ================================================================== routing & policy */

pub fn group_by_arch(cards: &[i32], arch_of: &BTreeMap<i32, String>) -> Vec<Vec<i32>> {
    let mut keys: Vec<String> = Vec::new();
    let mut groups: Vec<Vec<i32>> = Vec::new();
    for &c in cards {
        let a = arch_of.get(&c).map(|s| s.as_str()).unwrap_or("");
        if let Some(pos) = keys.iter().position(|k| k == a) {
            groups[pos].push(c);
        } else {
            keys.push(a.to_string());
            groups.push(vec![c]);
        }
    }
    groups
}

#[derive(Debug, Clone)]
pub struct CardRoom {
    pub card: i32,
    pub free: i64,
}

#[derive(Debug, Clone)]
pub struct Resident {
    pub id: usize,
    pub cards: Vec<i32>,
    pub charges: Vec<i64>,
    pub members: Vec<usize>,
    pub charge: i64,
    pub priority: i32,
    pub pin: bool,
    pub keep: bool,
    pub busy: bool,
    pub parked: bool,
    pub idle_s: f64,
    pub restore_s: f64,
}

impl Resident {
    pub fn gives(&self, card: i32) -> i64 {
        for (i, &c) in self.cards.iter().enumerate() {
            if c == card {
                return self.charges.get(i).copied().unwrap_or(self.charge);
            }
        }
        0
    }
}

pub fn leaves_before(a: &Resident, b: &Resident) -> bool {
    if a.parked != b.parked {
        return !a.parked;
    }
    if a.priority != b.priority {
        return a.priority < b.priority;
    }
    if a.busy != b.busy {
        return !a.busy;
    }
    let sa = a.idle_s / a.restore_s.max(0.05);
    let sb = b.idle_s / b.restore_s.max(0.05);
    if sa != sb {
        return sa > sb;
    }
    a.id < b.id
}

#[derive(Debug, Clone)]
pub struct RoomPlan {
    pub cards: Vec<i32>,
    pub victims: Vec<usize>,
    pub displaced: i64,
}

fn gen_subsets(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if k == 0 || k > n {
        return out;
    }
    let mut pick: Vec<usize> = (0..k).collect();
    loop {
        out.push(pick.clone());
        let mut i = k as isize - 1;
        while i >= 0 && pick[i as usize] == n - k + i as usize {
            i -= 1;
        }
        if i < 0 {
            break;
        }
        let iu = i as usize;
        pick[iu] += 1;
        for j in (iu + 1)..k {
            pick[j] = pick[j - 1] + 1;
        }
    }
    out
}

pub fn plan_room(
    cards: &[CardRoom],
    residents: &[Resident],
    tp: usize,
    need: i64,
    priority: i32,
    forced: &[usize],
    prefer: &[i32],
    fixed: Option<&[i32]>,
    need_on: Option<&BTreeMap<i32, i64>>,
) -> Result<RoomPlan, String> {
    let need_of = |card: i32| -> i64 {
        need_on
            .and_then(|m| m.get(&card).copied())
            .unwrap_or(need)
    };
    if tp == 0 || tp > cards.len() {
        return Err(format!(
            "it needs {tp} cards and {} are available",
            cards.len()
        ));
    }

    let mut order: Vec<usize> = (0..residents.len())
        .filter(|&i| {
            let r = &residents[i];
            !r.pin && !r.keep && r.priority <= priority
        })
        .collect();
    order.sort_by(|&ai, &bi| {
        if leaves_before(&residents[ai], &residents[bi]) {
            core::cmp::Ordering::Less
        } else if leaves_before(&residents[bi], &residents[ai]) {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Equal
        }
    });

    let is_forced = |r: &Resident| -> bool {
        if r.members.is_empty() {
            forced.contains(&r.id)
        } else {
            r.members.iter().any(|id| forced.contains(id))
        }
    };

    let sets: Vec<Vec<usize>> = if let Some(fx) = fixed {
        let mut idx = Vec::new();
        for &c in fx {
            for (i, cr) in cards.iter().enumerate() {
                if cr.card == c {
                    idx.push(i);
                }
            }
        }
        if idx.len() != tp {
            return Err("its cards are not all available".to_string());
        }
        idx.sort_unstable();
        vec![idx]
    } else {
        gen_subsets(cards.len(), tp)
    };

    let mut found = false;
    let mut best_key = (i64::MAX, i32::MAX, i32::MAX, usize::MAX);
    let mut best_plan = RoomPlan {
        cards: Vec::new(),
        victims: Vec::new(),
        displaced: 0,
    };
    let mut short_best = i64::MAX;

    for (si, set) in sets.iter().enumerate() {
        let mut room: BTreeMap<i32, i64> = BTreeMap::new();
        for &i in set {
            room.insert(cards[i].card, cards[i].free);
        }
        let mut gone: Vec<usize> = Vec::new();
        let take = |ri: usize, gone: &mut Vec<usize>, room: &mut BTreeMap<i32, i64>| {
            gone.push(ri);
            let r = &residents[ri];
            for &c in &r.cards {
                if let Some(slot) = room.get_mut(&c) {
                    *slot += r.gives(c);
                }
            }
        };
        for (ri, r) in residents.iter().enumerate() {
            if is_forced(r) {
                take(ri, &mut gone, &mut room);
            }
        }
        let shortfall = |room: &BTreeMap<i32, i64>| -> i64 {
            room.iter()
                .map(|(&c, &f)| (need_of(c) - f).max(0))
                .sum()
        };
        for &ri in &order {
            if shortfall(&room) == 0 {
                break;
            }
            if gone.contains(&ri) {
                continue;
            }
            let r = &residents[ri];
            let helps = r
                .cards
                .iter()
                .any(|&c| room.get(&c).is_some_and(|&f| f < need_of(c)));
            if helps {
                take(ri, &mut gone, &mut room);
            }
        }
        let sf = shortfall(&room);
        if sf > 0 {
            short_best = short_best.min(sf);
            continue;
        }
        let mut displaced = 0i64;
        for &ri in &gone {
            let r = &residents[ri];
            for &c in &r.cards {
                displaced += r.gives(c);
            }
        }
        let mut not_preferred = 0i32;
        for &i in set {
            if !prefer.contains(&cards[i].card) {
                not_preferred += 1;
            }
        }
        let mut crowd = 0i32;
        for (ri, r) in residents.iter().enumerate() {
            if gone.contains(&ri) {
                continue;
            }
            for &i in set {
                if r.cards.contains(&cards[i].card) {
                    crowd += 1;
                }
            }
        }
        let key = (displaced, crowd, not_preferred, si);
        if !found || key < best_key {
            found = true;
            best_key = key;
            best_plan.cards = set.iter().map(|&i| cards[i].card).collect();
            best_plan.victims.clear();
            for &ri in &gone {
                let r = &residents[ri];
                if r.members.is_empty() {
                    best_plan.victims.push(r.id);
                } else {
                    best_plan.victims.extend_from_slice(&r.members);
                }
            }
            best_plan.displaced = displaced;
        }
    }

    if found {
        return Ok(best_plan);
    }

    let mut blocking = String::new();
    for r in residents {
        if r.pin || r.keep || r.priority > priority {
            if !blocking.is_empty() {
                blocking.push_str(", ");
            }
            let _ = write!(blocking, "{}", r.id);
        }
    }
    let mut why = format!(
        "short by {} bytes even after every model allowed to leave has left",
        if short_best == i64::MAX { need } else { short_best }
    );
    if !blocking.is_empty() {
        let _ = write!(why, "; staying: #{blocking}");
    }
    Err(why)
}

pub fn choose_cards(
    may: &[i32],
    arch_of: &BTreeMap<i32, String>,
    tp_raw: i32,
    use_broker: bool,
    all_rooms: &[CardRoom],
    res: &[Resident],
    forced: &[usize],
    last_cards: &[i32],
    guess: i64,
    priority: i32,
) -> Result<Vec<i32>, String> {
    let tp = tp_raw.max(1) as usize;
    if tp > may.len() {
        return Err(format!(
            "tp {tp} needs {tp} cards; {} are available",
            may.len()
        ));
    }
    let mut groups = group_by_arch(may, arch_of);
    groups.retain(|g| g.len() >= tp);
    if groups.is_empty() {
        return Err(format!(
            "tp {tp} needs {tp} cards of one architecture; no available architecture group has enough"
        ));
    }
    if !use_broker {
        return Ok(groups[0][..tp].to_vec());
    }

    let mut best_plan: Option<RoomPlan> = None;
    let mut best_hits = -1i32;
    for grp in &groups {
        let open: Vec<CardRoom> = all_rooms
            .iter()
            .filter(|c| grp.contains(&c.card))
            .cloned()
            .collect();
        if open.len() < tp {
            continue;
        }
        let Ok(plan) = plan_room(
            &open,
            res,
            tp,
            guess,
            priority,
            forced,
            last_cards,
            None,
            None,
        ) else {
            continue;
        };
        let hits = plan
            .cards
            .iter()
            .filter(|c| last_cards.contains(c))
            .count() as i32;
        let better = match &best_plan {
            None => true,
            Some(bp) => {
                plan.displaced < bp.displaced
                    || (plan.displaced == bp.displaced
                        && (hits > best_hits || (hits == best_hits && plan.cards < bp.cards)))
            }
        };
        if better {
            best_plan = Some(plan);
            best_hits = hits;
        }
    }
    if let Some(bp) = best_plan {
        return Ok(bp.cards);
    }

    let mut best_fallback: Option<(i64, Vec<i32>)> = None;
    for grp in &groups {
        let mut by: Vec<(i64, i32)> = Vec::new();
        for c in all_rooms {
            if !grp.contains(&c.card) {
                continue;
            }
            let mut room = c.free;
            for r in res {
                if !r.pin && !r.keep && r.priority <= priority {
                    room += r.gives(c.card);
                }
            }
            by.push((-room, c.card));
        }
        if by.len() < tp {
            continue;
        }
        by.sort_unstable();
        let bottleneck = -by[tp - 1].0;
        let mut cand: Vec<i32> = by[..tp].iter().map(|x| x.1).collect();
        cand.sort_unstable();
        let better = match &best_fallback {
            None => true,
            Some((bb, bc)) => bottleneck > *bb || (bottleneck == *bb && cand < *bc),
        };
        if better {
            best_fallback = Some((bottleneck, cand));
        }
    }
    best_fallback
        .map(|(_, c)| c)
        .ok_or_else(|| format!("no homogeneous card group has {tp} cards"))
}

pub fn in_quantum(
    parked: bool,
    resident: bool,
    has_engine: bool,
    pinned: bool,
    bg_jobs: i64,
    leases: i64,
    waiting: i64,
    restore_s: f64,
    load_s: f64,
    on_ns: u64,
    now: u64,
) -> bool {
    if parked || !resident || !has_engine || pinned {
        return false;
    }
    if bg_jobs > 0 {
        return true;
    }
    if leases <= 0 && waiting <= 0 {
        return false;
    }
    let back = if restore_s > 0.0 {
        restore_s
    } else if load_s > 0.0 {
        load_s
    } else {
        5.0
    };
    let q = (4.0 * back).clamp(5.0, 30.0);
    now > on_ns && ((now - on_ns) as f64) * 1e-9 < q
}

pub fn swap_held(
    in_q: bool,
    swap_hold_ms: i64,
    has_waiter: bool,
    parked: bool,
    resident: bool,
    has_engine: bool,
    pinned: bool,
    leases: i64,
    waiting: i64,
    wait_since_ns: u64,
    now: u64,
) -> bool {
    if in_q {
        return true;
    }
    if swap_hold_ms <= 0 || !has_waiter || parked || !resident || !has_engine || pinned {
        return false;
    }
    if leases <= 0 && waiting <= 0 {
        return false;
    }
    wait_since_ns == 0 || wait_since_ns > now || (now - wait_since_ns) / 1_000_000 < swap_hold_ms as u64
}

pub fn headroom_on(
    has_override: bool,
    override_mib: i64,
    base_headroom: i64,
    integrated: bool,
    mem_total: i64,
) -> i64 {
    if has_override {
        return override_mib * K_MIB;
    }
    let mut h = base_headroom;
    if integrated && mem_total > 0 {
        h = h.max(mem_total / 8);
    }
    h
}

pub fn park_cost_decision(
    asked: i64,
    uncopied: i64,
    dev_b: i64,
    host_room: i64,
    has_disk_tier: bool,
    load_s: f64,
    trip_s: f64,
    whole: i64,
    want_empty: bool,
) -> Result<(i64, i64), String> {
    let copy = uncopied.min((asked - (dev_b - uncopied)).max(0));
    let to_disk = (copy - host_room).max(0);
    const DISK_WRITE: f64 = 1.5e9;
    const DISK_READ: f64 = 6.5e9;
    if to_disk > 0
        && (!has_disk_tier
            || (to_disk as f64) / DISK_WRITE + (to_disk as f64) / DISK_READ > load_s.max(1.0))
    {
        return Err(format!(
            "parking would write {} to disk and read it back, longer than its {load_s:.1} s load; it unloads",
            humanb(to_disk)
        ));
    }
    let trip = trip_s + (to_disk as f64) / DISK_WRITE;
    if trip > 1.2 * load_s && load_s > 0.0 && (want_empty || asked * 4 >= whole) {
        return Err(format!(
            "its return would take {trip:.1} s (its last page-in and what this park writes), its load {load_s:.1} s; it unloads"
        ));
    }
    Ok((copy, to_disk))
}

/* ================================================================== C ABI structs & exports */

#[repr(C)]
pub struct RadRustFleetCardRoom {
    pub card: i32,
    pub free: i64,
}

#[repr(C)]
pub struct RadRustFleetResident {
    pub id: usize,
    pub cards: *const i32,
    pub charges: *const i64,
    pub n_cards: usize,
    pub members: *const usize,
    pub n_members: usize,
    pub charge: i64,
    pub priority: i32,
    pub pin: bool,
    pub keep: bool,
    pub busy: bool,
    pub parked: bool,
    pub idle_s: f64,
    pub restore_s: f64,
}

#[repr(C)]
pub struct RadRustFleetModelStartCfg {
    pub name: RadRustStrSlice,
    pub cards: *const i32,
    pub n_cards: usize,
    pub tp: i32,
    pub flex_kv_weight: f64,
    pub park_vram: i32,
}

#[repr(C)]
pub struct RadRustFleetArchCard {
    pub card: i32,
    pub arch: RadRustStrSlice,
}

#[repr(C)]
pub struct RadRustFleetPassSnap {
    pub is_self: bool,
    pub op: i32,
    pub starting: bool,
    pub waiting: bool,
    pub swap_held: bool,
    pub cards: *const i32,
    pub n_cards: usize,
}

#[repr(C)]
pub struct RadRustFleetResvSnap {
    pub is_self: bool,
    pub claim: i64,
    pub starting: bool,
    pub cards: *const i32,
    pub n_cards: usize,
}

#[repr(C)]
pub struct RadRustFleetDescribeSnap {
    pub priority: i32,
    pub pinned: bool,
    pub tp: i32,
    pub resident: bool,
    pub parked: bool,
    pub has_engine: bool,
    pub in_place: bool,
    pub cards: *const i32,
    pub n_cards: usize,
    pub charge: i64,
    pub most_out: i64,
    pub flex_bytes: i64,
    pub expert_flex_bytes: i64,
    pub by_card_ids: *const i32,
    pub by_card_bytes: *const i64,
    pub n_by_card: usize,
    pub parks: i64,
    pub restores: i64,
    pub park_s: f64,
    pub restore_s: f64,
    pub loads: i64,
    pub unloads: i64,
    pub load_s: f64,
    pub ttl_ms: i64,
    pub error: RadRustStrSlice,
}

#[repr(C)]
pub struct RadRustFleetPlacementSnap {
    pub file: RadRustStrSlice,
    pub aliases: *const RadRustStrSlice,
    pub n_aliases: usize,
    pub op: i32,
    pub waiting: bool,
    pub waiting_host: bool,
    pub in_place: bool,
    pub warm: bool,
    pub charge: i64,
    pub has_engine: bool,
    pub host_bytes: i64,
    pub host_pinned_bytes: i64,
    pub max_in_flight: i64,
    pub max_num_seqs: i64,
    pub parked: bool,
    pub drive_bytes: i64,
    pub park_ram: i32,
    pub park_restore: i32,
    pub park_vram: i32,
}

#[repr(C)]
pub struct RadRustFleetWaitAct {
    pub name: RadRustStrSlice,
    pub wait_le: *const u64,
    pub n_wait_le: usize,
    pub waits: u64,
    pub wait_s: f64,
}

#[repr(C)]
pub struct RadRustFleetModelMetric {
    pub name: RadRustStrSlice,
    pub resident: bool,
    pub parked: bool,
    pub restore_s: f64,
    pub loads: i64,
    pub unloads: i64,
    pub parks: i64,
    pub failures: i64,
    pub load_s: f64,
    pub charge: i64,
    pub most_out: i64,
}

#[repr(C)]
pub struct RadRustFleetStatusModel {
    pub id: RadRustStrSlice,
    pub state: RadRustStrSlice,
    pub in_flight: i64,
    pub waiting: i64,
    pub capabilities: RadRustStrSlice,
    pub describe: RadRustFleetDescribeSnap,
    pub placement: RadRustFleetPlacementSnap,
    pub adapters: *const RadRustStrSlice,
    pub adapter_leases: *const i64,
    pub n_adapters: usize,
}

#[repr(C)]
pub struct RadRustFleetStatusCard {
    pub card: i32,
    pub known: bool,
    pub vram_free: i64,
    pub vram_bytes: i64,
    pub name: RadRustStrSlice,
    pub queues_open: i32,
    pub queues_idle: i32,
    pub bdf: RadRustStrSlice,
}

#[repr(C)]
pub struct RadRustFleetStatusGroup {
    pub name: RadRustStrSlice,
    pub is_together: bool,
    pub members: *const RadRustStrSlice,
    pub n_members: usize,
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_card_telemetry_json(
    bdf_p: *const u8,
    bdf_n: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let bdf = unsafe { str_from_raw(bdf_p, bdf_n) };
    let mut out = String::from("{");
    append_card_telemetry_fields(&mut out, bdf);
    if out.len() > 1 {
        // strip leading comma after '{'
        out.remove(1);
    }
    out.push('}');
    emit_bytes(cb, ctx, out.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_meminfo(mem_total: *mut i64, mem_avail: *mut i64) {
    let (t, a) = fs::read_to_string("/proc/meminfo")
        .map(|s| parse_meminfo_str(&s))
        .unwrap_or((-1, -1));
    if !mem_total.is_null() {
        unsafe { *mem_total = t };
    }
    if !mem_avail.is_null() {
        unsafe { *mem_avail = a };
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_fleet_host_available(cgroup_least_room: i64) -> i64 {
    host_available(cgroup_least_room)
}

#[no_mangle]
pub extern "C" fn rad_rust_fleet_host_budget(
    explicit_mib: i64,
    phys_bytes: i64,
    cgroup_least_room: i64,
) -> i64 {
    host_budget(explicit_mib, phys_bytes, cgroup_least_room)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_source_bytes(path_p: *const u8, path_n: usize) -> i64 {
    let path = unsafe { str_from_raw(path_p, path_n) };
    source_bytes(Path::new(path))
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_first_guess(
    last_claim: i64,
    has_gpu_mem_mib: bool,
    gpu_mem_mib: i64,
    model_path_p: *const u8,
    model_path_n: usize,
    tp: i32,
) -> i64 {
    let path = unsafe { str_from_raw(model_path_p, model_path_n) };
    first_guess(last_claim, has_gpu_mem_mib, gpu_mem_mib, path, tp)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_sweep_stale_files(
    dirs: *const RadRustStrSlice,
    n_dirs: usize,
) {
    if dirs.is_null() || n_dirs == 0 {
        return;
    }
    let list: Vec<&str> = unsafe { slice::from_raw_parts(dirs, n_dirs) }
        .iter()
        .map(|s| unsafe { str_from_raw(s.ptr, s.len) })
        .collect();
    sweep_stale_files(&list);
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_unsupported(
    models: *const RadRustFleetModelStartCfg,
    n_models: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    if models.is_null() || n_models == 0 {
        return;
    }
    let mut out = String::new();
    let mut add = |k: String| {
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str(&k);
    };
    for m in unsafe { slice::from_raw_parts(models, n_models) } {
        let name = unsafe { str_from_raw(m.name.ptr, m.name.len) };
        if m.flex_kv_weight != 1.0 {
            add(format!("models.{name}.flex.kv.weight"));
        }
        if m.park_vram != 0 {
            add(format!("models.{name}.park.vram"));
        }
    }
    emit_bytes(cb, ctx, out.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_startup_queue_cards(
    all_cards: *const i32,
    n_all: usize,
    auto_cards: *const i32,
    n_auto: usize,
    pinned_cards: *const i32,
    n_pinned: usize,
    out_cards: *mut i32,
    out_cap: usize,
) -> usize {
    let all = if all_cards.is_null() || n_all == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(all_cards, n_all) }
    };
    let auto = if auto_cards.is_null() || n_auto == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(auto_cards, n_auto) }
    };
    let pinned = if pinned_cards.is_null() || n_pinned == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(pinned_cards, n_pinned) }
    };
    let mut count = 0usize;
    for &c in all {
        if auto.contains(&c) || pinned.contains(&c) {
            if !out_cards.is_null() && count < out_cap {
                unsafe { *out_cards.add(count) = c };
            }
            count += 1;
        }
    }
    count
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_group_by_arch(
    cards: *const i32,
    n_cards: usize,
    arches: *const RadRustFleetArchCard,
    n_arches: usize,
    cb: Option<extern "C" fn(*mut c_void, *const i32, usize)>,
    ctx: *mut c_void,
) {
    let cs = if cards.is_null() || n_cards == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(cards, n_cards) }
    };
    let mut arch_of = BTreeMap::new();
    if !arches.is_null() && n_arches > 0 {
        for a in unsafe { slice::from_raw_parts(arches, n_arches) } {
            arch_of.insert(
                a.card,
                unsafe { str_from_raw(a.arch.ptr, a.arch.len) }.to_string(),
            );
        }
    }
    let groups = group_by_arch(cs, &arch_of);
    if let Some(f) = cb {
        for g in groups {
            f(ctx, g.as_ptr(), g.len());
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_validate_models_cards(
    cards: *const i32,
    n_cards: usize,
    default_cards: *const i32,
    n_default: usize,
    arches: *const RadRustFleetArchCard,
    n_arches: usize,
    headroom_cards: *const i32,
    n_headroom: usize,
    models: *const RadRustFleetModelStartCfg,
    n_models: usize,
    is_reload: bool,
    err_cb: Option<BytesCb>,
    err_ctx: *mut c_void,
) -> i32 {
    let fleet_cards = if cards.is_null() || n_cards == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(cards, n_cards) }
    };
    let dflt = if default_cards.is_null() || n_default == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(default_cards, n_default) }
    };
    let mut arch_of = BTreeMap::new();
    if !arches.is_null() && n_arches > 0 {
        for a in unsafe { slice::from_raw_parts(arches, n_arches) } {
            arch_of.insert(
                a.card,
                unsafe { str_from_raw(a.arch.ptr, a.arch.len) }.to_string(),
            );
        }
    }
    let ms = if models.is_null() || n_models == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(models, n_models) }
    };

    for m in ms {
        let name = unsafe { str_from_raw(m.name.ptr, m.name.len) };
        let mcards = if m.cards.is_null() || m.n_cards == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(m.cards, m.n_cards) }
        };
        for &c in mcards {
            if !fleet_cards.contains(&c) {
                let msg = format!("models.{name}: cards lists {c}, which is not a usable card here");
                emit_bytes(err_cb, err_ctx, msg.as_bytes());
                return 2;
            }
        }
        let avail = if mcards.is_empty() { dflt } else { mcards };
        if !avail.is_empty() || !is_reload {
            let max_same_arch = group_by_arch(avail, &arch_of)
                .iter()
                .map(|g| g.len())
                .max()
                .unwrap_or(0);
            let tp = m.tp.max(1) as usize;
            if tp > max_same_arch {
                let msg = if tp <= avail.len() {
                    if is_reload {
                        format!(
                            "models.{name}: tp {tp} needs {tp} cards of one architecture; at most {max_same_arch} share an architecture among {}",
                            cards_str(avail)
                        )
                    } else {
                        format!(
                            "models.{name}: tp {} needs {tp} cards of one architecture; at most {max_same_arch} share an architecture among {}",
                            m.tp,
                            cards_str(avail)
                        )
                    }
                } else {
                    format!(
                        "models.{name}: tp {} needs {tp} cards; {} are available",
                        if is_reload { tp as i32 } else { m.tp },
                        avail.len()
                    )
                };
                emit_bytes(err_cb, err_ctx, msg.as_bytes());
                return 2;
            }
        }
    }

    if is_reload && !headroom_cards.is_null() && n_headroom > 0 {
        for &c in unsafe { slice::from_raw_parts(headroom_cards, n_headroom) } {
            if !fleet_cards.contains(&c) {
                let msg = format!(
                    "memory.card-headroom-mib names card {c}, which is not a card this fleet uses"
                );
                emit_bytes(err_cb, err_ctx, msg.as_bytes());
                return 2;
            }
        }
    }

    RAD_OK
}

#[no_mangle]
pub extern "C" fn rad_rust_fleet_reopen_queues_count(
    queue_reserve: i32,
    open: i32,
    idle: i32,
    room: i64,
) -> i32 {
    let mut more = (queue_reserve - idle).min(K_MAX_QUEUES_AHEAD - open);
    more = (more as i64).min(room / K_QUEUE_BYTES) as i32;
    more.max(0)
}

#[no_mangle]
pub extern "C" fn rad_rust_fleet_in_quantum(
    parked: bool,
    resident: bool,
    has_engine: bool,
    pinned: bool,
    bg_jobs: i64,
    leases: i64,
    waiting: i64,
    restore_s: f64,
    load_s: f64,
    on_ns: u64,
    now: u64,
) -> bool {
    in_quantum(
        parked, resident, has_engine, pinned, bg_jobs, leases, waiting, restore_s, load_s, on_ns,
        now,
    )
}

#[no_mangle]
pub extern "C" fn rad_rust_fleet_swap_held(
    in_q: bool,
    swap_hold_ms: i64,
    has_waiter: bool,
    parked: bool,
    resident: bool,
    has_engine: bool,
    pinned: bool,
    leases: i64,
    waiting: i64,
    wait_since_ns: u64,
    now: u64,
) -> bool {
    swap_held(
        in_q,
        swap_hold_ms,
        has_waiter,
        parked,
        resident,
        has_engine,
        pinned,
        leases,
        waiting,
        wait_since_ns,
        now,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_passing_on(
    models: *const RadRustFleetPassSnap,
    n_models: usize,
    resvs: *const RadRustFleetResvSnap,
    n_resvs: usize,
    need_cards: *const i32,
    n_need: usize,
) -> i32 {
    let nc = if need_cards.is_null() || n_need == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(need_cards, n_need) }
    };
    let near = |cards: &[i32]| -> bool { cards.is_empty() || cards.iter().any(|c| nc.contains(c)) };
    let mut waiters = false;
    if !models.is_null() && n_models > 0 {
        let ms = unsafe { slice::from_raw_parts(models, n_models) };
        for o in ms {
            if o.is_self {
                continue;
            }
            let ocards = if o.cards.is_null() || o.n_cards == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(o.cards, o.n_cards) }
            };
            if o.op != 0 && !o.starting && near(ocards) {
                if o.waiting {
                    waiters = true;
                } else {
                    return 2;
                }
            }
        }
        for o in ms {
            if o.is_self {
                continue;
            }
            let ocards = if o.cards.is_null() || o.n_cards == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(o.cards, o.n_cards) }
            };
            if near(ocards) && o.swap_held {
                return 2;
            }
        }
    }
    if !resvs.is_null() && n_resvs > 0 {
        for r in unsafe { slice::from_raw_parts(resvs, n_resvs) } {
            let rcards = if r.cards.is_null() || r.n_cards == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(r.cards, r.n_cards) }
            };
            if !r.is_self && r.claim > 0 && !r.starting && near(rcards) {
                return 2;
            }
        }
    }
    if waiters {
        1
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn rad_rust_fleet_headroom_on(
    has_override: bool,
    override_mib: i64,
    base_headroom: i64,
    integrated: bool,
    mem_total: i64,
) -> i64 {
    headroom_on(has_override, override_mib, base_headroom, integrated, mem_total)
}

#[no_mangle]
pub extern "C" fn rad_rust_fleet_host_room(
    host_budget: i64,
    host_held: i64,
    host_avail: i64,
    host_reserve: i64,
) -> i64 {
    (host_budget - host_held)
        .min(host_avail - host_reserve - K_HOST_FLOOR)
        .max(0)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_flex_room(
    loads_in_flight: i32,
    any_waiting: bool,
    avail_per_card: *const i64,
    n_cards: usize,
) -> i64 {
    if loads_in_flight > 0 || any_waiting || avail_per_card.is_null() || n_cards == 0 {
        return 0;
    }
    let sl = unsafe { slice::from_raw_parts(avail_per_card, n_cards) };
    let mut room = i64::MAX;
    for &x in sl {
        room = room.min(x);
    }
    if room == i64::MAX {
        0
    } else {
        room.max(0)
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_park_should_unload(
    asked: i64,
    uncopied: i64,
    dev_b: i64,
    host_room: i64,
    has_disk_tier: bool,
    load_s: f64,
    trip_s: f64,
    whole: i64,
    want_empty: bool,
    out_copy: *mut i64,
    out_to_disk: *mut i64,
    why_cb: Option<BytesCb>,
    why_ctx: *mut c_void,
) -> bool {
    match park_cost_decision(
        asked,
        uncopied,
        dev_b,
        host_room,
        has_disk_tier,
        load_s,
        trip_s,
        whole,
        want_empty,
    ) {
        Ok((copy, to_disk)) => {
            if !out_copy.is_null() {
                unsafe { *out_copy = copy };
            }
            if !out_to_disk.is_null() {
                unsafe { *out_to_disk = to_disk };
            }
            false
        }
        Err(why) => {
            emit_bytes(why_cb, why_ctx, why.as_bytes());
            true
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_choose_cards(
    may_cards: *const i32,
    n_may: usize,
    arches: *const RadRustFleetArchCard,
    n_arches: usize,
    tp: i32,
    use_broker: bool,
    rooms: *const RadRustFleetCardRoom,
    n_rooms: usize,
    residents: *const RadRustFleetResident,
    n_res: usize,
    forced: *const usize,
    n_forced: usize,
    last_cards: *const i32,
    n_last: usize,
    guess: i64,
    priority: i32,
    out_cards: *mut i32,
    out_cap: usize,
    out_len: *mut usize,
    why_cb: Option<BytesCb>,
    why_ctx: *mut c_void,
) -> bool {
    let may = if may_cards.is_null() || n_may == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(may_cards, n_may) }
    };
    let mut arch_of = BTreeMap::new();
    if !arches.is_null() && n_arches > 0 {
        for a in unsafe { slice::from_raw_parts(arches, n_arches) } {
            arch_of.insert(
                a.card,
                unsafe { str_from_raw(a.arch.ptr, a.arch.len) }.to_string(),
            );
        }
    }
    let all_rooms: Vec<CardRoom> = if rooms.is_null() || n_rooms == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(rooms, n_rooms) }
            .iter()
            .map(|r| CardRoom {
                card: r.card,
                free: r.free,
            })
            .collect()
    };
    let res: Vec<Resident> = if residents.is_null() || n_res == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(residents, n_res) }
            .iter()
            .map(|r| Resident {
                id: r.id,
                cards: if r.cards.is_null() || r.n_cards == 0 {
                    Vec::new()
                } else {
                    unsafe { slice::from_raw_parts(r.cards, r.n_cards) }.to_vec()
                },
                charges: if r.charges.is_null() || r.n_cards == 0 {
                    Vec::new()
                } else {
                    unsafe { slice::from_raw_parts(r.charges, r.n_cards) }.to_vec()
                },
                members: if r.members.is_null() || r.n_members == 0 {
                    Vec::new()
                } else {
                    unsafe { slice::from_raw_parts(r.members, r.n_members) }.to_vec()
                },
                charge: r.charge,
                priority: r.priority,
                pin: r.pin,
                keep: r.keep,
                busy: r.busy,
                parked: r.parked,
                idle_s: r.idle_s,
                restore_s: r.restore_s,
            })
            .collect()
    };
    let frc = if forced.is_null() || n_forced == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(forced, n_forced) }
    };
    let lc = if last_cards.is_null() || n_last == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(last_cards, n_last) }
    };

    match choose_cards(
        may,
        &arch_of,
        tp,
        use_broker,
        &all_rooms,
        &res,
        frc,
        lc,
        guess,
        priority,
    ) {
        Ok(chosen) => {
            let n = chosen.len().min(out_cap);
            if !out_cards.is_null() && n > 0 {
                unsafe { core::ptr::copy_nonoverlapping(chosen.as_ptr(), out_cards, n) };
            }
            if !out_len.is_null() {
                unsafe { *out_len = chosen.len() };
            }
            true
        }
        Err(why) => {
            emit_bytes(why_cb, why_ctx, why.as_bytes());
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_warm_order(
    priorities: *const i32,
    eligible: *const bool,
    n: usize,
    out_indices: *mut usize,
    out_cap: usize,
) -> usize {
    if priorities.is_null() || eligible.is_null() || n == 0 {
        return 0;
    }
    let ps = unsafe { slice::from_raw_parts(priorities, n) };
    let el = unsafe { slice::from_raw_parts(eligible, n) };
    let mut order: Vec<usize> = (0..n).filter(|&i| el[i]).collect();
    order.sort_by(|&a, &b| {
        let pa = ps[a];
        let pb = ps[b];
        if pa != pb {
            pa.cmp(&pb)
        } else {
            b.cmp(&a)
        }
    });
    let cnt = order.len().min(out_cap);
    if !out_indices.is_null() && cnt > 0 {
        unsafe { core::ptr::copy_nonoverlapping(order.as_ptr(), out_indices, cnt) };
    }
    order.len()
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_pick_fill(
    eligible: *const bool,
    priorities: *const i32,
    last_used_ns: *const u64,
    n: usize,
) -> isize {
    if eligible.is_null() || priorities.is_null() || last_used_ns.is_null() || n == 0 {
        return -1;
    }
    let el = unsafe { slice::from_raw_parts(eligible, n) };
    let pr = unsafe { slice::from_raw_parts(priorities, n) };
    let lu = unsafe { slice::from_raw_parts(last_used_ns, n) };
    let mut best: Option<usize> = None;
    for i in 0..n {
        if !el[i] {
            continue;
        }
        let better = match best {
            None => true,
            Some(bi) => pr[i] > pr[bi] || (pr[i] == pr[bi] && lu[i] > lu[bi]),
        };
        if better {
            best = Some(i);
        }
    }
    best.map(|i| i as isize).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_pick_xflex_victim(
    eligible: *const bool,
    idle_s: *const f64,
    back_s: *const f64,
    n: usize,
) -> isize {
    if eligible.is_null() || idle_s.is_null() || back_s.is_null() || n == 0 {
        return -1;
    }
    let el = unsafe { slice::from_raw_parts(eligible, n) };
    let idles = unsafe { slice::from_raw_parts(idle_s, n) };
    let backs = unsafe { slice::from_raw_parts(back_s, n) };
    let mut pick: Option<(usize, f64)> = None;
    for i in 0..n {
        if !el[i] {
            continue;
        }
        let threshold = 30.0f64.max(30.0 * backs[i]);
        if idles[i] < threshold {
            continue;
        }
        if pick.is_none_or(|(_, pi)| idles[i] > pi) {
            pick = Some((i, idles[i]));
        }
    }
    pick.map(|(i, _)| i as isize).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_sort_host_cands(
    indices: *mut usize,
    pinned: *const i64,
    last_used_ns: *const u64,
    n: usize,
) {
    if indices.is_null() || pinned.is_null() || last_used_ns.is_null() || n <= 1 {
        return;
    }
    let idx = unsafe { slice::from_raw_parts_mut(indices, n) };
    let pin = unsafe { slice::from_raw_parts(pinned, n) };
    let lu = unsafe { slice::from_raw_parts(last_used_ns, n) };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        if pin[a] != pin[b] {
            pin[b].cmp(&pin[a])
        } else {
            lu[a].cmp(&lu[b])
        }
    });
    let orig = idx.to_vec();
    for (pos, &oi) in order.iter().enumerate() {
        idx[pos] = orig[oi];
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_sort_reclaim_flex(
    indices: *mut usize,
    priorities: *const i32,
    leases: *const i32,
    n: usize,
) {
    if indices.is_null() || priorities.is_null() || leases.is_null() || n <= 1 {
        return;
    }
    let idx = unsafe { slice::from_raw_parts_mut(indices, n) };
    let pr = unsafe { slice::from_raw_parts(priorities, n) };
    let le = unsafe { slice::from_raw_parts(leases, n) };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        if pr[a] != pr[b] {
            pr[a].cmp(&pr[b])
        } else {
            le[a].cmp(&le[b])
        }
    });
    let orig = idx.to_vec();
    for (pos, &oi) in order.iter().enumerate() {
        idx[pos] = orig[oi];
    }
}

fn append_describe_fields(out: &mut String, m: &RadRustFleetDescribeSnap) {
    let _ = write!(
        out,
        "\"priority\":{},\"pinned\":{},\"tp\":{}",
        m.priority, m.pinned, m.tp
    );
    if m.resident || m.parked {
        let cards = if m.cards.is_null() || m.n_cards == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(m.cards, m.n_cards) }
        };
        out.push_str(",\"cards\":[");
        for (i, &c) in cards.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{c}");
        }
        let vram_pc = (m.charge - m.most_out).max(0);
        let _ = write!(out, "],\"vram_bytes_per_card\":{vram_pc}");
        if m.parked {
            let _ = write!(out, ",\"parked_bytes_per_card\":{}", m.most_out);
        }
        if m.has_engine && m.resident {
            let _ = write!(
                out,
                ",\"flex_bytes_per_card\":{},\"expert_flex_bytes_per_card\":{}",
                m.flex_bytes, m.expert_flex_bytes
            );
        }
    }
    if m.has_engine && m.n_by_card > 0 && !m.by_card_ids.is_null() && !m.by_card_bytes.is_null() {
        let ids = unsafe { slice::from_raw_parts(m.by_card_ids, m.n_by_card) };
        let bytes = unsafe { slice::from_raw_parts(m.by_card_bytes, m.n_by_card) };
        let mut wrote_any = false;
        for (&cid, &b) in ids.iter().zip(bytes.iter()) {
            if !wrote_any {
                out.push_str(",\"vram_bytes_by_card\":{");
                wrote_any = true;
            } else {
                out.push(',');
            }
            let _ = write!(out, "\"{cid}\":{}", b.max(0));
        }
        if wrote_any {
            out.push('}');
        }
    }
    let _ = write!(out, ",\"parks\":{},\"restores\":{}", m.parks, m.restores);
    if m.park_s > 0.0 {
        out.push_str(",\"park_seconds\":");
        append_shortest_f64(out, m.park_s);
    }
    if m.restore_s > 0.0 {
        out.push_str(",\"restore_seconds\":");
        append_shortest_f64(out, m.restore_s);
    }
    let _ = write!(out, ",\"loads\":{},\"unloads\":{}", m.loads, m.unloads);
    if m.load_s > 0.0 {
        out.push_str(",\"load_seconds\":");
        append_shortest_f64(out, m.load_s);
    }
    if m.ttl_ms > 0 {
        out.push_str(",\"ttl_seconds\":");
        append_shortest_f64(out, (m.ttl_ms as f64) / 1000.0);
    }
    let err = unsafe { str_from_raw(m.error.ptr, m.error.len) };
    if !err.is_empty() {
        out.push_str(",\"error\":");
        append_json_str(out, err);
    }
}

fn append_placement_fields(out: &mut String, p: &RadRustFleetPlacementSnap, comma_before: bool) {
    const OPS: [&str; 7] = [
        "",
        "loading",
        "restoring",
        "leaving",
        "unloading",
        "filling",
        "yielding",
    ];
    if comma_before {
        out.push(',');
    }
    out.push_str("\"file\":");
    append_json_str(out, unsafe { str_from_raw(p.file.ptr, p.file.len) });
    if !p.aliases.is_null() && p.n_aliases > 0 {
        out.push_str(",\"aliases\":[");
        for (i, a) in unsafe { slice::from_raw_parts(p.aliases, p.n_aliases) }
            .iter()
            .enumerate()
        {
            if i > 0 {
                out.push(',');
            }
            append_json_str(out, unsafe { str_from_raw(a.ptr, a.len) });
        }
        out.push(']');
    }
    if p.op > 0 && (p.op as usize) < OPS.len() {
        out.push_str(",\"doing\":");
        append_json_str(out, OPS[p.op as usize]);
    }
    if p.waiting {
        out.push_str(",\"waiting_for\":\"accelerator\"");
    } else if p.waiting_host {
        out.push_str(",\"waiting_for\":\"host memory\"");
    }
    if p.in_place {
        out.push_str(",\"in_place\":true");
    }
    if p.warm {
        out.push_str(",\"warm\":true");
    }
    if p.charge > 0 {
        let _ = write!(out, ",\"charge_bytes_per_card\":{}", p.charge);
    }
    if p.has_engine {
        let _ = write!(
            out,
            ",\"host_bytes\":{},\"host_pinned_bytes\":{}",
            p.host_bytes, p.host_pinned_bytes
        );
        if p.max_num_seqs > 0 {
            let _ = write!(
                out,
                ",\"max_in_flight\":{},\"max_num_seqs\":{}",
                p.max_in_flight, p.max_num_seqs
            );
        }
        if p.parked {
            let _ = write!(out, ",\"drive_bytes\":{}", p.drive_bytes);
        }
    } else if p.max_num_seqs > 0 {
        let _ = write!(
            out,
            ",\"max_in_flight\":{},\"max_num_seqs\":{}",
            p.max_in_flight, p.max_num_seqs
        );
    }
    let ram = match p.park_ram {
        1 => "required",
        2 => "never",
        _ => "allowed",
    };
    let restore = match p.park_restore {
        1 => "full",
        2 => "live",
        _ => "auto",
    };
    let vram = match p.park_vram {
        1 => "statics",
        2 => "mib",
        _ => "none",
    };
    let _ = write!(
        out,
        ",\"park\":{{\"ram\":\"{ram}\",\"restore\":\"{restore}\",\"vram\":\"{vram}\"}}"
    );
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_describe_json(
    snap: *const RadRustFleetDescribeSnap,
    found: bool,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    if !found || snap.is_null() {
        emit_bytes(cb, ctx, b"{}");
        return;
    }
    let mut out = String::from("{");
    append_describe_fields(&mut out, unsafe { &*snap });
    out.push('}');
    emit_bytes(cb, ctx, out.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_placement_json(
    snap: *const RadRustFleetPlacementSnap,
    found: bool,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    if !found || snap.is_null() {
        emit_bytes(cb, ctx, b"{}");
        return;
    }
    let mut out = String::from("{");
    append_placement_fields(&mut out, unsafe { &*snap }, false);
    out.push('}');
    emit_bytes(cb, ctx, out.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_status_json(
    version: RadRustStrSlice,
    uptime_s: f64,
    models: *const RadRustFleetStatusModel,
    n_models: usize,
    cards: *const RadRustFleetStatusCard,
    n_cards: usize,
    groups: *const RadRustFleetStatusGroup,
    n_groups: usize,
    host_budget: i64,
    copies_bytes: i64,
    held_bytes: i64,
    disk_tier: RadRustStrSlice,
    warm_queued: usize,
    warm_loading: RadRustStrSlice,
    drive_only_bytes: i64,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut out = String::with_capacity(1024);
    out.push_str("{\"version\":");
    append_json_str(&mut out, unsafe { str_from_raw(version.ptr, version.len) });
    out.push_str(",\"uptime_s\":");
    append_shortest_f64(&mut out, uptime_s);
    out.push_str(",\"models\":[");

    let ms = if models.is_null() || n_models == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(models, n_models) }
    };
    let mut first_model = true;
    for m in ms {
        if !first_model {
            out.push(',');
        }
        first_model = false;
        let id = unsafe { str_from_raw(m.id.ptr, m.id.len) };
        let raw_state = unsafe { str_from_raw(m.state.ptr, m.state.len) };
        let eff_state =
            if (m.placement.waiting || m.placement.waiting_host) && raw_state != "open" {
                "waiting"
            } else {
                raw_state
            };

        out.push('{');
        let has_desc = m.describe.tp > 0 || m.describe.resident || m.describe.parked || m.describe.loads > 0 || m.describe.unloads > 0 || m.describe.parks > 0 || m.describe.restores > 0 || m.describe.error.len > 0;
        let _ = has_desc;
        // describe() always returns an object for configured models; check if file is non-empty for configured vs virtual
        let is_configured = m.placement.file.len > 0 || m.describe.tp > 0;
        if is_configured {
            append_describe_fields(&mut out, &m.describe);
            out.push(',');
        }
        out.push_str("\"id\":");
        append_json_str(&mut out, id);
        out.push_str(",\"state\":");
        append_json_str(&mut out, eff_state);
        let _ = write!(
            out,
            ",\"in_flight\":{},\"waiting\":{}",
            m.in_flight, m.waiting
        );
        if m.placement.file.len > 0 {
            append_placement_fields(&mut out, &m.placement, true);
        }
        let caps_s = unsafe { str_from_raw(m.capabilities.ptr, m.capabilities.len) };
        if !caps_s.is_empty() {
            if let Ok(parsed) = parse_json_bounded(caps_s.as_bytes(), 0) {
                out.push_str(",\"capabilities\":");
                parsed.dump_into(&mut out);
            }
        }
        out.push('}');

        if !m.adapters.is_null() && !m.adapter_leases.is_null() && m.n_adapters > 0 {
            let ads = unsafe { slice::from_raw_parts(m.adapters, m.n_adapters) };
            let leases = unsafe { slice::from_raw_parts(m.adapter_leases, m.n_adapters) };
            for (ad, &al) in ads.iter().zip(leases.iter()) {
                let ad_name = unsafe { str_from_raw(ad.ptr, ad.len) };
                out.push_str(",{\"id\":");
                append_json_str(&mut out, &format!("{id}:{ad_name}"));
                out.push_str(",\"parent\":");
                append_json_str(&mut out, id);
                out.push_str(",\"adapter\":true,\"state\":");
                append_json_str(&mut out, eff_state);
                let _ = write!(out, ",\"in_flight\":{al},\"waiting\":{}", m.waiting);
                out.push('}');
            }
        }
    }

    out.push_str("],\"cards\":[");
    if !cards.is_null() && n_cards > 0 {
        for (i, c) in unsafe { slice::from_raw_parts(cards, n_cards) }
            .iter()
            .enumerate()
        {
            if i > 0 {
                out.push(',');
            }
            let free_bytes = if c.known { c.vram_free } else { 0 };
            let _ = write!(out, "{{\"card\":{},\"free_bytes\":{free_bytes}", c.card);
            if c.known {
                let _ = write!(out, ",\"vram_bytes\":{},\"name\":", c.vram_bytes);
                append_json_str(&mut out, unsafe { str_from_raw(c.name.ptr, c.name.len) });
            }
            let _ = write!(
                out,
                ",\"queues\":{},\"queues_idle\":{},\"queue_bytes\":{}",
                c.queues_open,
                c.queues_idle,
                (c.queues_open as i64) * K_QUEUE_BYTES
            );
            append_card_telemetry_fields(&mut out, unsafe { str_from_raw(c.bdf.ptr, c.bdf.len) });
            out.push('}');
        }
    }

    out.push_str("],\"groups\":[");
    if !groups.is_null() && n_groups > 0 {
        for (i, g) in unsafe { slice::from_raw_parts(groups, n_groups) }
            .iter()
            .enumerate()
        {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            append_json_str(&mut out, unsafe { str_from_raw(g.name.ptr, g.name.len) });
            out.push_str(",\"kind\":");
            out.push_str(if g.is_together {
                "\"together\""
            } else {
                "\"exclusive\""
            });
            out.push_str(",\"members\":[");
            if !g.members.is_null() && g.n_members > 0 {
                for (j, mb) in unsafe { slice::from_raw_parts(g.members, g.n_members) }
                    .iter()
                    .enumerate()
                {
                    if j > 0 {
                        out.push(',');
                    }
                    append_json_str(&mut out, unsafe { str_from_raw(mb.ptr, mb.len) });
                }
            }
            out.push_str("]}");
        }
    }

    let _ = write!(
        out,
        "],\"host\":{{\"budget_bytes\":{host_budget},\"copies_bytes\":{copies_bytes},\"held_bytes\":{held_bytes}"
    );
    let dt = unsafe { str_from_raw(disk_tier.ptr, disk_tier.len) };
    if !dt.is_empty() {
        out.push_str(",\"disk_tier\":");
        append_json_str(&mut out, dt);
    }
    let _ = write!(out, "}},\"warm_up\":{{\"queued\":{warm_queued},\"loading\":");
    let wl = unsafe { str_from_raw(warm_loading.ptr, warm_loading.len) };
    if wl.is_empty() {
        out.push_str("null");
    } else {
        append_json_str(&mut out, wl);
    }
    let _ = write!(out, ",\"drive_only_bytes\":{drive_only_bytes}}}}}");
    emit_bytes(cb, ctx, out.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_metrics_prom(
    acts: *const RadRustFleetWaitAct,
    n_acts: usize,
    wait_le: *const f64,
    n_wait_le: usize,
    models: *const RadRustFleetModelMetric,
    n_models: usize,
    cb: Option<BytesCb>,
    ctx: *mut c_void,
) {
    let mut o = String::with_capacity(1024);
    o.push_str(
        "# HELP radiance_fleet_wait_seconds How long requests waited for their model to open (a load or a restore; 0 when it was open).\n# TYPE radiance_fleet_wait_seconds histogram\n",
    );
    let le_bounds = if wait_le.is_null() || n_wait_le == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(wait_le, n_wait_le) }
    };
    if !acts.is_null() && n_acts > 0 {
        for a in unsafe { slice::from_raw_parts(acts, n_acts) } {
            let name = unsafe { str_from_raw(a.name.ptr, a.name.len) };
            let lbl = format!("model=\"{}\"", esc_label(name));
            let counts = if a.wait_le.is_null() || a.n_wait_le == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(a.wait_le, a.n_wait_le) }
            };
            for (k, &bound) in le_bounds.iter().enumerate() {
                let cnt = counts.get(k).copied().unwrap_or(0);
                let _ = writeln!(
                    o,
                    "radiance_fleet_wait_seconds_bucket{{{lbl},le=\"{bound}\"}} {cnt}"
                );
            }
            let _ = writeln!(
                o,
                "radiance_fleet_wait_seconds_bucket{{{lbl},le=\"+Inf\"}} {}",
                a.waits
            );
            let _ = writeln!(o, "radiance_fleet_wait_seconds_sum{{{lbl}}} {:.3}", a.wait_s);
            let _ = writeln!(o, "radiance_fleet_wait_seconds_count{{{lbl}}} {}", a.waits);
        }
    }

    let ms = if models.is_null() || n_models == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(models, n_models) }
    };
    let mut family = |name: &str, typ: &str, help: &str, f: &dyn Fn(&RadRustFleetModelMetric) -> String| {
        let _ = writeln!(o, "# HELP {name} {help}\n# TYPE {name} {typ}");
        for m in ms {
            let mname = unsafe { str_from_raw(m.name.ptr, m.name.len) };
            let _ = writeln!(o, "{name}{{model=\"{}\"}} {}", esc_label(mname), f(m));
        }
    };
    family(
        "radiance_fleet_model_resident",
        "gauge",
        "Whether the model is serving (1) or not (0).",
        &|m| if m.resident { "1" } else { "0" }.to_string(),
    );
    family(
        "radiance_fleet_model_parked",
        "gauge",
        "Whether the model is parked, in part or whole (1) or not (0).",
        &|m| if m.parked { "1" } else { "0" }.to_string(),
    );
    family(
        "radiance_fleet_restore_seconds",
        "gauge",
        "How long the model's last return from parking took.",
        &|m| format!("{:.6}", m.restore_s),
    );
    family(
        "radiance_fleet_loads_total",
        "counter",
        "Loads of the model since the process started.",
        &|m| m.loads.to_string(),
    );
    family(
        "radiance_fleet_unloads_total",
        "counter",
        "Unloads of the model since the process started.",
        &|m| m.unloads.to_string(),
    );
    family(
        "radiance_fleet_parks_total",
        "counter",
        "Parks of the model, in part or whole.",
        &|m| m.parks.to_string(),
    );
    family(
        "radiance_fleet_load_failures_total",
        "counter",
        "Failed loads of the model.",
        &|m| m.failures.to_string(),
    );
    family(
        "radiance_fleet_load_seconds",
        "gauge",
        "How long the model's last load took.",
        &|m| format!("{:.6}", m.load_s),
    );
    family(
        "radiance_fleet_vram_bytes",
        "gauge",
        "VRAM the model holds on each of its cards.",
        &|m| {
            if !m.resident && !m.parked {
                "0".to_string()
            } else {
                (m.charge - m.most_out).max(0).to_string()
            }
        },
    );
    emit_bytes(cb, ctx, o.as_bytes());
}

#[no_mangle]
pub unsafe extern "C" fn rad_rust_fleet_parse_max_in_flight(
    body_p: *const u8,
    body_n: usize,
    ceiling: i64,
    out_want: *mut i64,
    err_cb: Option<BytesCb>,
    err_ctx: *mut c_void,
) -> i32 {
    if body_n > 4096 {
        emit_bytes(err_cb, err_ctx, b"request body too large");
        return 400;
    }
    let body = unsafe { slice_from_raw(body_p, body_n) };
    let Ok(v) = parse_json_bounded(body, 0) else {
        emit_bytes(
            err_cb,
            err_ctx,
            b"body must be a JSON object with an integer `max_in_flight`",
        );
        return 400;
    };
    let Some(val) = v.get("max_in_flight").filter(|x| x.is_integer()) else {
        emit_bytes(
            err_cb,
            err_ctx,
            b"body must be a JSON object with an integer `max_in_flight`",
        );
        return 400;
    };
    let want = val.as_i64_raw().unwrap();
    if ceiling <= 0 {
        return 409;
    }
    if want < 1 || want > ceiling {
        let msg = format!("max_in_flight must be between 1 and max_num_seqs ({ceiling})");
        emit_bytes(err_cb, err_ctx, msg.as_bytes());
        return 400;
    }
    if !out_want.is_null() {
        unsafe { *out_want = want };
    }
    0
}

/* ================================================================== tests */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sysfs_and_meminfo_parsers() {
        let dpm = "0: 300Mhz \n1: 2683Mhz *\n2: 2900Mhz \n";
        assert_eq!(dpm_current_mhz_str(dpm), Some(2683.0));
        assert_eq!(dpm_current_mhz_str("0: 300Mhz\n"), None);

        let meminfo = "MemTotal:       65536000 kB\nMemFree:        1234 kB\nMemAvailable:   32768000 kB\n";
        assert_eq!(
            parse_meminfo_str(meminfo),
            (65536000 * 1024, 32768000 * 1024)
        );
        assert_eq!(parse_stale_pid("radiance-park-12345-0.bin"), Some(12345));
        assert_eq!(parse_stale_pid("radiance-vmem-99-1.bin"), Some(99));
        assert_eq!(parse_stale_pid("radiance-ckpt-7-2.bin"), Some(7));
        assert_eq!(parse_stale_pid("other-123-0.bin"), None);
    }

    #[test]
    fn arch_grouping_and_choose_cards() {
        let mut arches = BTreeMap::new();
        arches.insert(0, "gfx1201".to_string());
        arches.insert(1, "gfx1201".to_string());
        arches.insert(2, "gfx906".to_string());

        let groups = group_by_arch(&[0, 1, 2], &arches);
        assert_eq!(groups, vec![vec![0, 1], vec![2]]);

        let rooms = vec![
            CardRoom { card: 0, free: 10 << 30 },
            CardRoom { card: 1, free: 20 << 30 },
            CardRoom { card: 2, free: 30 << 30 },
        ];
        let res = vec![Resident {
            id: 0,
            cards: vec![0],
            charges: vec![8 << 30],
            members: Vec::new(),
            charge: 8 << 30,
            priority: 0,
            pin: false,
            keep: false,
            busy: false,
            parked: false,
            idle_s: 10.0,
            restore_s: 1.0,
        }];
        let chosen = choose_cards(
            &[0, 1, 2],
            &arches,
            1,
            true,
            &rooms,
            &res,
            &[],
            &[],
            12 << 30,
            0,
        )
        .unwrap();
        // Card 2 has 30 GiB free and displaces 0 bytes (beats card 1 which has 20 GiB free, wait: card 1 and card 2 both displace 0 bytes and crowd 0; card 1 comes first in `groups`? Wait: groups order is [0,1] then [2], card 1 has 0 displaced and 0 crowd, comes before card 2!).
        assert_eq!(chosen, vec![1]);

        let tp2 = choose_cards(
            &[0, 1, 2],
            &arches,
            2,
            true,
            &rooms,
            &res,
            &[],
            &[],
            15 << 30,
            0,
        )
        .unwrap();
        assert_eq!(tp2, vec![0, 1]);
    }

    #[test]
    fn quantum_swap_hold_and_park_cost() {
        let now = 100_000_000_000u64;
        assert!(in_quantum(false, true, true, false, 0, 1, 0, 2.0, 2.0, now - 4_000_000_000, now));
        assert!(!in_quantum(false, true, true, false, 0, 1, 0, 2.0, 2.0, now - 9_000_000_000, now));
        assert!(swap_held(false, 5000, true, false, true, true, false, 1, 0, now - 4_000_000_000, now));
        assert!(!swap_held(false, 5000, true, false, true, true, false, 1, 0, now - 5_000_000_000, now));

        assert!(park_cost_decision(10 << 30, 10 << 30, 10 << 30, 2 << 30, false, 3.0, 0.0, 10 << 30, true).is_err());
        assert_eq!(
            park_cost_decision(4 << 30, 4 << 30, 4 << 30, 8 << 30, false, 3.0, 0.0, 4 << 30, true).unwrap(),
            (4 << 30, 0)
        );
    }

    #[test]
    fn metrics_and_max_in_flight() {
        let mut want = 0i64;
        let rc = unsafe {
            rad_rust_fleet_parse_max_in_flight(
                br#"{"max_in_flight":4}"#.as_ptr(),
                19,
                8,
                &mut want,
                None,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(want, 4);

        let rc_bad = unsafe {
            rad_rust_fleet_parse_max_in_flight(
                br#"{"max_in_flight":9}"#.as_ptr(),
                19,
                8,
                &mut want,
                None,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc_bad, 400);

        let mname = "qwen";
        let model = RadRustFleetModelMetric {
            name: RadRustStrSlice {
                ptr: mname.as_ptr(),
                len: mname.len(),
            },
            resident: true,
            parked: false,
            restore_s: 0.5,
            loads: 1,
            unloads: 0,
            parks: 0,
            failures: 0,
            load_s: 2.0,
            charge: 4096,
            most_out: 0,
        };
        extern "C" fn collect(ctx: *mut c_void, p: *const u8, n: usize) {
            let s = unsafe { &mut *(ctx as *mut String) };
            s.push_str(unsafe { str_from_raw(p, n) });
        }
        let mut prom = String::new();
        unsafe {
            rad_rust_fleet_metrics_prom(
                core::ptr::null(),
                0,
                core::ptr::null(),
                0,
                &model,
                1,
                Some(collect),
                (&mut prom as *mut String) as *mut c_void,
            );
        }
        assert!(prom.contains("radiance_fleet_model_resident{model=\"qwen\"} 1"));
        assert!(prom.contains("radiance_fleet_vram_bytes{model=\"qwen\"} 4096"));
    }
}
