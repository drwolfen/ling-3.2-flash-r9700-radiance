# Pass 10 & Pass 11 Retrospective — `ling-3.2-flash-r9700-radiance v3.5.0`

Engineering retrospective covering mistakes, wrong assumptions, root-cause fixes, and empirically rejected ideas across Pass 1 (`7c172df0..c118766b`, Window 1) and Pass 2 (`1174844b..f5ff3015`, Windows 2A & 2B).

---

## 1. Mistakes Found & Fixed

### 1.1 `prefault()` `mmap_lock` Convoy (Boot Regression `97 s`)
- **Assumption:** Launching one prefault worker per logical CPU thread over the dual-NUMA pinned host pool would saturate DDR4 fault bandwidth.
- **What actually happened:** Uncoordinated concurrent faults serialized on the kernel `mmap_lock`, slowing dual-NUMA host pool init to `35 s` and total cold boot to `97 s`.
- **Fix (`c118766b`):** Capped workers to `min(16, hw/nodes/2)`, added a synchronized `go` start gate, and chunked `MADV_POPULATE_WRITE` in `64 MiB` slices.
- **Verified:** Dual-NUMA pool init dropped **`35 s → 10 s`** and total cold boot dropped **`97 s → 66–72 s`**.

### 1.2 `r4d_gemm_8a8_prefill.h` `RB=0` VGPR Spill Regression
- **Assumption:** Porting the `RB=0` prefill GEMM template would remain spill-free on `gfx1201`.
- **What actually happened:** Initial port introduced new/increased VGPR spills across `libr4d.so`.
- **Fix (`afb600c2`):** Tightened register pressure in the `RB=0` path.
- **Verified:** Global ELF spill audit vs `v3.4.0` across `8,993` `libr4d.so` kernels: **`0` new/increased spills, `13` reduced/eliminated**.

### 1.3 Sibling Workload Contamination During Window 1 (`master_r2.log`)
- **What happened:** Early `base_p1` trials showed a false `-19.6%` decode regression when a sibling build launched `ctest -j8` (`32` AVX threads) and `chain_scalar_audit` (`24× clang++`) during the exact second trial 1 started.
- **Fix:** Hardened `gpu_window_guard.sh` with advisory `flock /tmp/srv02-radiance-gpu.lock`, `pgrep` sibling-build detection, `vmstat 1 2` `cpu_idle >= 75%` check (replacing noisy `loadavg <= 4.0` that false-triggered on 1 s healthchecks), and `<= 50°C` junction cooldown between A/B cells.
- **Verified:** Clean `master_r3.log` proved `base_p1` was actually **`-10.0% / -7.9%` faster on CPU-TAIL** (`413.8/437.6 us/L` vs `459.8/475.3 us/L`), `+10.4%` on `c=2`, and `+4.6%` on post-prefill decode.

### 1.4 Uncoupled `GlmMtp` Blocked Adaptive Depth & Hybrid Suffix
- **Mistake in Pass 1 plan:** Window 1 attempted `draft-coupling: "on"`, `draft-depth: adaptive`, `draft-depth-lag: 0`, and `draft-suffix: "on"` without verifying `GlmMtp` declared coupled planes.
- **Exact failures:**
  - `dd_lag0_suf`: `--draft-coupling on, but the architecture declared no coupled MTP planes`
  - `dd_lag0_blk`: `--draft-depth adaptive` incompatible with `--draft-verify block`
  - `sfx_v2_1` / `sfx_v2_0`: `--draft-suffix on` requires `--draft-window fixed`
  - `spec_ngram4`: `--spec-ngram` refused on models with an `mtp` head
- **Fix (`1174844b`):** Wired opt-in `bool coupled = false;` into `arch/common/rad_block_glm_mtp.h` using `DraftTopK::declare_merge` (`R=8`, `f32`, TP-sharded `all_gather`/`row_topk_merge`, `mtp_couple_draws`/`mtp_couple_state`/`didx`, `op_couple[0..max_spec-1]`, `dd.proposal = didx`, `dd.proposal_pitch = 8`, `hidden` liveness) and enabled `mt.coupled = ctx->draft_coupling != 0;` in `arch/bailing_hybrid/bailing_hybrid.cpp`.
- **Verified:** Window 2A & 2B unlocked `p2_coupled_lag0_suf` (`draft-window: fixed` + `draft-coupling: on` + `draft-depth: adaptive` + `lag: 0` + `draft-hybrid: on` + `draft-suffix: on`): **MTP accept `51.72% → 64.06%` (`+12.34 pp`)**, sampled `c=1` **`46.38 tok/s`**, agentic wall **`112.30 → 91.67 s` (`-18.4%`)**, warm agentic TTFT **`7.66 → 3.96 s` (`1.94×`)**, `0` merge timeouts.

### 1.5 Pure-Greedy (`temperature=0.0`) Benchmark Blind Spot
- **Wrong assumption:** `bench_std_baseline.py` measured `decode_c1` solely at `temperature=0.0`.
- **Why it misled us:** Under greedy decoding, `Engine::issue_serial_drafter` marks rows `lawless`, bypassing stochastic maximal coupling and adaptive early-stop completely — hiding the real production benefit at `temp: 1.0, top-p: 0.95, top-k: 20, min-p: 0.01`.
- **Fix:** Added `--sampled-trials 5` (`temp=1.0, top_p=0.95, top_k=20, min_p=0.01`) to `bench_std_baseline.py`, keeping greedy `c=1` alongside sampled `c=1` for honest apples-to-apples comparisons.

### 1.6 `2049..4096` Warm-Prefill Dead Zone
- **Gap spotted after Window 1:** `prefill-stage-min-rows` is `4097`, while `kCtMaxRows` was `2048`. Common `2049..4096`-token Hermes turns fell through both CPU-TAIL single-pass and the prefill stager.
- **Fix (`1174844b`):** Raised `kCtMaxRows 2048 → 4096` and `kCtMaxPostSlots 16384 → 32768` (`ct_post_k` LDS `12,688 B` `<= 65.5 KiB`, `0` VGPR spills) plus `rad_block_moe_q.h` bounds and `ct_prefill_max()` clamp.
- **Verified:** `CPU_TAIL_CHECK=1` at `T=1725 & 3156` (`50,938 / 50,920` rows, `rel l2 3.22e-4`, `0` timeouts); `3.2K` (`3,229` tok) prefill jumped to **`851.0 tok/s` (`3.79 s`)** — **`2.0×` faster** than `4.2K` (`429.2 tok/s`, `9.95 s`).

### 1.7 4-Gram Hesitation Detector Missing Min-Token Floor
- **Mistake in Pass 1 (`7c172df0`):** Rule 4 (`hesitation_max_4gram_repeat`) in `crates/rad-sample/src/sampler.rs` triggered at `n >= 4` with no minimum reasoning-length floor.
- **What happened in Window 2A:** Every `hes=3` combination (`soft_close 0.65/0.70/0.75`, `pen_skip_think 0/1`) scored **`9/10` IQ**, cutting off `math_modular` at identical `comp=56, reas=53, cont=3` during modular exponentiation notation repeats.
- **Fix (`f5ff3015`):** Added `RADIANCE_THINK_HESITATION_MIN_TOK` (default **`384`**, ~20% headroom above `math_modular`'s 316-token proof) gating Rule 4, plus unit tests verifying short-body immunity and long-body tripping.
- **Verified:** Final `:v3.5.0` scored **`10/10` IQ** (`math_modular ok=True` `72` tok, total `3,018` tok = **`-30.9%`** vs `v3.4.0` `4,369`) while slashing decisiveness reasoning tokens **`-50.1% to -58.9%`** and wall time **`-26.8% to -45.3%`**.

---

## 2. Wrong Assumptions & Empirically Rejected Experiments

| Experiment | Hypothesis | Measured Outcome | Decision |
|---|---|---|---|
| `RADIANCE_CPU_TAIL_GPU_SHARE=1/2` | Steer largest host experts back to GPU zero-copy (helped NemoChonk) | Ling-3.2 `c1_med` dipped `46.26 → 43.31` (`=1`) and `34.90` (`=2`) | **Rejected** (keep `0`) |
| `ling32-expert-profile-v35-cand.json` (`413K`) | `6×` richer capture (`13,089` decode / `30,515` draft steps) should improve residency | Regressed `c1_g` (`43.99 → 41.45`), `c2` (`48.57 → 44.39`), `ag_wall` (`91.8 → 112.8 s`), `w_dec` (`54.5 → 31.0`) | **Rejected** (kept original profile) |
| `draft-verify: traversal` | Tree/leaf traversal verify for hybrid suffix chains | Regressed `c1_g` (`43.99 → 40.96`), `c2` (`48.57 → 43.07`), `w_dec` (`54.5 → 35.8`) vs `token` | **Rejected** (keep `token`) |
| `RADIANCE_ARENA_HOLD_MS=2000` | Longer arena hold reduces `d2h` traffic | Neutral (`d2h` identical to non-agentic cells; `+21 GiB d2h` vs `v3.4.0` came from `+879` permanent VRAM slots) | **Rejected** (keep `50 ms`) |
| `RADIANCE_STAGER_MAX_FRAC=85`, `HEAT_MIN_GAIN=2.5`, `SPEC_MONO_SURV=1` | More aggressive staging / heat hysteresis / monotone survival | Neutral or wider spread (`c2=50.87`, `heat_mg25` `43.95` / `48.1%` spread) | **Rejected** (keep defaults) |
| `spec-ngram` | N-gram drafting alongside MTP | Refused on models declaring an `mtp` head | **Rejected** (use `draft-suffix` + `draft-hybrid`) |

---

## 3. Structural Findings Carried Forward
- **Prefix cache loss (`481 B`):** Fixed permanently by skipping empty saves, atomic temp-file writes, `.bak` rotation, and corrupt-primary fallback (verified across W1 Cycles 1–4 and W2B zero-request restart retaining `9.37 GiB` / `25,617` entries).
- **Platform ceilings remain unchanged:** Xeon 8160 DDR4 (~155 GB/s aggregate host BW) caps CPU-TAIL decode; PCIe 3.0 x16 (8.0 GT/s) caps prefill streaming (`wait us = 5,180 us` in `moe_gemm_q`). Any further major multiplier requires PCIe 5.0 / DDR5 hardware or higher VRAM per card without further quantization.
- **No-op checks confirmed:** `R4D_KDA_R8` is already ON by default; `r4d_moe.hip` already applies `r4d_cliff_rows`; `bailing_hybrid` has no `vision_cache` / `RAD_HAVE_VISION_DIGEST`.
