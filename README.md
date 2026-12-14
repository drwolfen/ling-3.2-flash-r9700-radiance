# ling-3.2-flash-r9700-radiance

[![Version](https://img.shields.io/badge/release-v3.0.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.0.0)
[![Docker](https://img.shields.io/badge/ghcr.io-ling--3.2--flash--r9700--radiance:v3.0.0-blue.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

> [!IMPORTANT]
> **Project Milestone Reached (Dual-NUMA DDR4 & Dual-PCIe 3.0 x16 Ceilings — Investigation Paused):** Release **`v3.0.0`** (`sha256:462a18f8bcc6abf27d4dcc5a924f09fd7fe9868062e3c45d3cf1a448a7b6ecd1`) has pushed **OpenUncensored/Ling-3.2-flash-Uncensored** (`284.84 GiB`) to the physical hardware limits of this dual-R9700 + dual-Xeon host:
> - **Decode ceiling (`36.20 tok/s` median, `39.99 tok/s` peak, `3.47x` vs `v2.1.0`):** Dual-NUMA AVX-512BW `CPU-TAIL` (`22` workers/rank) sustains **`136.4–138.8 GB/s`** across 12 DDR4-2666 channels (**`~89.5%`** of the `~155 GB/s` practical ceiling).
> - **Cold prefill ceiling (`698.4 tok/s` @ `19.6K`, `659.2 tok/s` @ `33.9K`, `609.0 tok/s` @ `67.7K`, `472.1 tok/s` @ `130.1K`, `~2.0x–2.45x` true 0%-cached vs `v2.1.0`):** Each `8,192`-token chunk streams `~118–124 GiB/card` of non-resident experts at the physical Socket-0 **PCIe 3.0 x16** DMA floor (`~12.4 GB/s`/card ≈ `10.0 s`/chunk).
> - **Intelligence & Agentic Verification:** **`10/10`** IQ (`31.34 tok/s`, `39.55` peak), **`12/12` (100%)** true 0%-cached cold & warm NIAH through `130,106` tokens (**`8.29 tok/s`** 130.1K decode, **`11.05x`**), and **`8/13` (`61.54%`)** on Terminal-Bench Core (`write-compressor` flipped `FAIL -> PASS`, tying `Qwen3.8-Next` `8/13` and beating `DeepSeek-V4.1-Flash-1017` `5/13`).
> - **Further optimization is paused for now** (`< 2–3%` remaining headroom without PCIe 4.0/5.0 hardware, chunked `> 8192` decompressed MLA prefill, or multi-hour offline Hessian-calibrated `IQR-V4`).

A production inference engine for serving **[OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored)** (`bailing_moe_v3_vl`: `73` layers [`63` KDA linear + `9` trunk MLA + `1` Layer-72 `GlmMtp` MLA; `4` dense + `69` MoE], `512` routed + `1` shared expert, native `qwen3_moe_vit` PNG/SVG vision) on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 x 31.86 GiB` VRAM, `64 MiB` MALL/card, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW)**.

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0` base + `v2.7–v2.9` upstream ports & `qwen38-radiance v3.0.0` Rust/`gfx1201` stack) and hardened with compatible ports from [`drwolfen/deepseek-v4.1-flash-r9700-affinity`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity) (`v1.0.0–v6.10.0`) and three full hardware/cache optimization passes (`v1.0.0` → `v1.1.0` → `v2.0.0` → `v2.1.0` → **`v3.0.0`**).

---

### Model Weights, Releases, Tags & Documentation Links

- **Uncensored Source Checkpoint:** [huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) (base architecture: [inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash))
- **Production `.rad` Container:** `ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad` (`284.84 GiB`, built via [`data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe`](data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe))
- **Container Registry (GHCR):** [`ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance) — tags: `:v3.0.0` (`:latest`) · `:v2.1.0` · `:v2.0.0` · `:v1.1.0` · `:v1.0.0`
- **Documentation & Releases:** [**`CHANGELOG.md`**](CHANGELOG.md) | **Releases & Git Tags:** [**`v3.0.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.0.0) (Latest) · [**`v2.1.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.1.0) · [**`v2.0.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.0.0) · [**`v1.1.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.1.0) · [**`v1.0.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.0.0) | **Benchmark, Retrospective & Audit Reports:** [**`v3.0.0 Benchmarks`**](docs/benchmarks-v3.0.0.md) · [**`Pass 3 Holistic Retrospective`**](docs/pass3-holistic-retrospective-v3.md) · [**`v2.1.0 Benchmarks`**](docs/benchmarks-v2.1.0.md) · [**`Pass 2 Retrospective (v2)`**](docs/pass2-retrospective-v2.md) · [**`v2.0.0 Benchmarks`**](docs/benchmarks-v2.0.0.md) · [**`v1.1.0 Benchmarks`**](docs/benchmarks-v1.1.0.md) · [**`Pass 2 Retrospective (v1)`**](docs/pass2-retrospective.md) · [**`v1.0.0 Benchmarks`**](docs/benchmarks-v1.0.0.md) · [**`rc1 Baseline`**](docs/benchmarks-baseline-rc1.md) · [**`Affinity Patch Audit`**](docs/affinity-patch-audit.md) · [**`Related Engines Audit`**](docs/related-engines-audit.md) · [**`Ling-3.2 Spec`**](docs/ling32-spec/SPEC.md)

---

## Table of Contents

1. [Measured Performance Progression (`rc1` → `v3.0.0`)](#measured-performance-progression-rc1--v300)
   - [Chart 1: Decode Throughput Progression (`v1.1.0` → `v3.0.0`)](#1-decode-throughput-progression-v110--v300--higher-is-better-)
   - [Chart 2: True 0%-Cached Cold Prefill & Prefix-Cache Scaling](#2-true-0-cached-cold-prefill--prefix-cache-scaling--higher-is-better-)
   - [Chart 3: VRAM Expert Residency, 130.1K Decode & Cold Boot History](#3-vram-expert-residency-1301k-decode--cold-boot-history-v100--v300)
   - [Chart 4: 10-Task Verbosity & Intelligence Benchmark History](#4-10-task-verbosity--intelligence-benchmark-history-v110--v300)
   - [Chart 5: Terminal-Bench Core 0.1.1 (13 Tasks) Comparison](#5-terminal-bench-core-011-13-tasks-comparison)
   - [Master Release Progression Table](#master-release-progression-table)
2. [Complete Patch Catalog (`v1.0.0` → `v3.0.0`)](#complete-patch-catalog-v100--v300)
   - [`v3.0.0`: Holistic R9700, Dual-NUMA AVX-512BW, Native KDA & Zero-Spill MLA (`P3-1`–`P3-8`)](#v300-holistic-r9700-dual-numa-avx-512bw-native-kda--zero-spill-mla-p3-1p3-8)
   - [`v2.1.0`: Lossless Per-Row Scaled `i8` MLA KV & Tile Vectorization (`P2.1-1`–`P2.1-3`)](#v210-lossless-per-row-scaled-i8-mla-kv--tile-vectorization-p21-1p21-3)
   - [`v2.0.0`: `IQ8R` KDA, Layer-72 MTP Pinning & Verbosity Controls (`P2.0-1`–`P2.0-6`)](#v200-iq8r-kda-layer-72-mtp-pinning--verbosity-controls-p20-1p20-6)
   - [`v1.1.0`: Unclosed-`<think>` JSON Recovery & 4096-Token Prefill (`P1.1-1`–`P1.1-3`)](#v110-unclosed-think-json-recovery--4096-token-prefill-p11-1p11-3)
   - [`v1.0.0`: Ling-3.2 Enablement, `gfx1201` Kernels & Wave C Rust Ports (`P1.0-1`–`P1.0-4`)](#v100-ling-32-enablement-gfx1201-kernels--wave-c-rust-ports-p10-1p10-4)
   - [Empirically Rejected Experiments](#empirically-rejected-experiments)
3. [Hardware Cache-Hierarchy Map & Op/ELF Verification](#hardware-cache-hierarchy-map--opelf-verification)
4. [Quickstart: Docker, `radiance.yaml`, Systemd & Build from Source](#quickstart-docker-radianceyaml-systemd--build-from-source)
5. [Credits](#credits)

---

## Measured Performance Progression (`rc1` → `v3.0.0`)

> **Reading direction across charts:** Throughput (**`tok/s`**), resident/lent expert slots, and Terminal-Bench pass counts are **higher is better (`↑`)**. Cold boot time (**`s`**), warm TTFT (**`s`**), and redundant reasoning tokens are **lower is better (`↓`)**.

### 1. Decode Throughput Progression (`v1.1.0` → `v3.0.0` — Higher Is Better `↑`)

![Ling-3.2-Flash v3.0.0 Decode Progression](docs/charts/v3_decode_progression.svg)

> Single-stream decode climbed **`3.47x`** median (**`8.81 → 10.44 → 32.03 → 35.85 → 36.20 tok/s`**) and **`3.68x`** peak (**`39.99 tok/s`** under Pass-2 `RADIANCE_CPU_TAIL_THREADS=22`), shattering the `20.0 tok/s` target while maintaining **`10/10`** IQ and **`29.33 tok/s`** `c=2` aggregate throughput.

### 2. True 0%-Cached Cold Prefill & Prefix-Cache Scaling (Higher Is Better `↑`)

![Ling-3.2-Flash Context Scaling and Prefix Cache](docs/charts/prefill_context_scaling.svg)

> Unclamping `checkpoint-interval: 8192` + `prefill-tail-snapshot: off` + `tp-wire: wht6` (`exact_rows = 15`, keeping decode bit-exact `bf16` while compressing prefill TP2 reductions `2.67x`) lifted verified **`cold_cached_tokens == 0`** prefill by **`1.9x–2.45x`** across `19.6K–130.1K` tokens (**`698.4 / 659.2 / 609.0 / 472.1 tok/s`**), with **`4.33–5.12 s`** Turn-2 warm TTFT (**`11.9x–21.7x`** speedup) and **`12/12` (100%)** cold & warm NIAH recall at `<= 58°C` junction.

### 3. VRAM Expert Residency, `130.1K` Decode & Cold Boot History (`v1.0.0` → `v3.0.0`)

![VRAM Expert Residency, 130.1K Decode and Cold Boot History](docs/charts/vram_experts_longctx_history.svg)

> Compressing KDA (`v2.0.0`) + lossless per-row scaled `i8` MLA KV (`v2.1.0`) + the `32`-token decode arena probe (`v3.0.0`, `739.02 → 138.94 MiB/card`) grew per-card decode expert slots **`~12x`** (`~450 → 5,365`). Zero-spill LDS `r4d_mla.hip` (`146` VGPRs, `0 B` spills) + `128`-bit coalesced `9,280 B` `i8` pages + `CPU-TAIL` boosted **`130.1K` long-context decode `11.05x` (`0.75 → 8.29 tok/s`)**, while Dual-NUMA `2 MiB` THP + `32 GiB` KFD lock cut cold boot **`3.5x` (`310s → 88s`)**.

### 4. 10-Task Verbosity & Intelligence Benchmark History (`v1.1.0` → `v3.0.0`)

![10-Task Verbosity and Intelligence Benchmark History](docs/charts/v2_decode_verbosity.svg)

> `reasoning_effort=low` + `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75` cut redundant reasoning chatter by **`~39–42%`** (`7,735 → 4,491–4,683` tok) while raising IQ pass rate **`9/10 → 10/10`** (`math`, `logic`, `DP`, `JSON`, `Linux`, `CUDA race`, `SVG vision`) and accelerating average IQ generation **`3.49x`** (`8.98 → 31.34 tok/s`, peak **`39.55 tok/s`** on `logic_knights`).

### 5. Terminal-Bench Core 0.1.1 (13 Tasks) Comparison

![Terminal-Bench 13-Task Comparison](docs/charts/tb13_comparison.svg)

> In a single full 13-task `terminus-2` (`1800s` cap) run, **`v3.0.0` resolved `8 / 13` (`61.54%`) in `2h 20m`** (down `-31%` from `v2.1.0`'s `3h 22m`), flipping **`write-compressor` (`3/3` assertions) from FAIL → PASS** for the first time on Ling-3.2 thanks to `21–36.7 tok/s` live multi-turn decode — **tying `Qwen3.8-Next` (`8/13`)** and outperforming **`DeepSeek-V4.1-Flash-1017` (`5/13`, `+23.08 pp`)**.
> - **Resolved (`8/13`):** `crack-7z-hash` *(beats DS4.1)*, `csv-to-parquet`, `fix-permissions`, `heterogeneous-dates` *(beats DS4.1)*, `password-recovery` *(beats DS4.1)*, `simple-web-scraper`, `sqlite-db-truncate`, **`write-compressor`** *(NEW WIN in `v3.0.0`, beats DS4.1 & `v2.1.0`)*.

### Master Release Progression Table

| Release | Git Tag / Head | Cold Boot (`↓`) | Decode Expert Slots/Card (`↑`) | `c=1` Decode Median / Peak (`↑`) | `c=2` Agg (`↑`) | 10-Task IQ (`low`) | 34K / 130.1K Cold Prefill | `130.1K` Decode (`↑`) | Terminal-Bench (`TB13`) |
|---|:---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| **`v1.0.0-rc1`** | baseline | `~310 s` | `~450` (`1.7 GiB`) | `~8.4 tok/s` | — | — | `187.6` / — tok/s | — | — |
| **[`v1.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.0.0)** | `11611449` | `~310 s` | `~450` (`1.7 GiB`) | `~8.8 / 9.59 tok/s` | `9.02 tok/s` | — | `510.7 / 468.5`\* tok/s | — | `6/13` (`46.15%`) |
| **[`v1.1.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.1.0)** | `de7c6ce5` | `146.5 s` | `~450` (`1.7 GiB`) | `8.81 / 9.60 tok/s` | `9.17 tok/s` | `9/10` (`7,735` tok, `8.98`) | `741.6 / 619.9`\* tok/s | — | `7/13` comb. (`53.85%`) |
| **[`v2.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.0.0)** | `12242da3` | `~145 s` | `2,007` (`7.72 GiB`) | `10.36 / 10.69 tok/s` | `10.40 tok/s` | `10/10` (`4,530` tok, `10.55`) | `788.6 / 619.1`\* tok/s | — | `7/13` (`53.85%`, `2` TO) |
| **[`v2.1.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.1.0)** | `a6ddcfb7` | `143.0 s` | `2,768` (`10.45 GiB`) | `10.44 / 10.86 tok/s` | `11.35 tok/s` | `10/10` (`4,491` tok, `10.86`) | `~309 / ~193` true uncached\* | `0.75` (`1.31` vec) | `7/13` (`53.85%`, `3h22m`) |
| **[`v3.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.0.0)** | `e65d7cd7` | **`88–96 s`** | **`5,365`** (`2,763`+`1,862`+`740`) | **`36.20 / 39.99 tok/s`** | **`29.33 tok/s`** | **`10/10`** (`4,683` tok, **`31.34`**, `39.55` pk) | **`659.2 / 472.1`** (`0%` cached) | **`8.29 tok/s` (`11.05x`)** | **`8/13` (`61.54%`, `2h20m`)** |

*\*Methodology note: Pre-`v3.0.0` `make_haystack` placed `filler * half` before the unique tag, allowing `/models/pcache-ling32-w4nl64.bin` and earlier cells to pre-cache up to ~50% of cold prompts (`v2.1.0`'s uncached deltas were `34.9K` in `113.0s` = `~309 tok/s` and `64.5K` in `334.7s` = `~193 tok/s`). `v3.0.0` enforces a byte-0 `[BENCH_HEADER_{tag}]\n` nonce and verifies `cold_cached_tokens == 0` on every context cell (`698.4 tok/s` @ `19.6K`, `659.2` @ `33.9K`, `609.0` @ `67.7K`, `472.1` @ `130.1K`).*

---

## Complete Patch Catalog (`v1.0.0` → `v3.0.0`)

### `v3.0.0`: Holistic R9700, Dual-NUMA AVX-512BW, Native KDA & Zero-Spill MLA (`P3-1`–`P3-8`)

| Patch ID | Commit | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P3-1`** | `8ae55d8b` + Pass-2 | `core/device/aql.cpp`, `core/runtime/cputail.{cpp,h,hip}`, `core/place/mover.h`, `crates/rad-core/src/numa.rs`, `crates/rad-io/src/table_copy.rs`, `tests/cputail_test.cpp` | **Dual-NUMA Host Pool + `2 MiB` THP + `32 GiB` KFD Lock + AVX-512BW `CPU-TAIL`:** Splits host expert pools across NUMA 0 & NUMA 1 (`RADIANCE_DUAL_NUMA_POOL=1`) with `MADV_HUGEPAGE`, adds adaptive `32 GiB` KFD lock window (fixing the `36 GiB` KFD lock cliff and cutting boot `143s → 88–96s`), implements Skylake-SP `AVX-512BW` (no VNNI required) `w4nl64`/`i8` `CPU-TAIL` kernels (`RADIANCE_CPU_TAIL=1`) + `Mover::host_pool_ranges()` fix, and tunes `RADIANCE_CPU_TAIL_THREADS=22` (`44` physical workers -> **`136.4–138.8 GB/s`** DDR4, `469–493 us/layer`, `0` merge timeouts, `13/13` `cputail_test`). Lifted decode **`10.44 → 32.03 tok/s`** in Step 1 and **`39.99 tok/s`** peak after Pass-2. |
| **`P3-2`** | `ec58f84b` | `arch/bailing_hybrid/bailing_hybrid.cpp`, `arch/common/rad_linear.h`, `arch/common/rad_block_moe_q.h`, `libr4d/r4d_fused_quant.hip`, `libref/ref_quant.cpp`, `tests/bailing_hybrid_arch_test.cpp` | **Trunk Graph Fusion (`LayerFold` + Native `silu_step` + `NormQuantPair` + External `shared_one` + `RAD_CHAIN_ALWAYS`):** Added native `act="silu_step"` (`ACT == 4`) to `gated_had_quant_i8g` (`-72` launches/pass), folded TP2 `all_reduce + residual add + rmsnorm + Hadamard i8 quant` into `ar_rmsnorm_had_quant_i8g` across all 72 trunk layers (`add` ops cut `146 → 3`), fused MLA `q_a_norm` via `NormQuantPair`, hoisted `shared_one` into a single `fill` per pass (`69 → 1`), and enabled `RAD_CHAIN_ALWAYS`. Lifted decode **`32.03 → 35.85 tok/s`** (`+11.9%`). |
| **`P3-3`** | `ec58f84b` | `core/engine_bringup.cpp`, `arch/bailing_hybrid/bailing_hybrid.cpp` | **`32`-Token Decode Arena Probe & `shrink_decomp`:** Probed activation arena at `T = 32` and shrunk unreachable decompressed MLA scratch (`shape[0] = 1` when `max_tok < 64`), cutting decode arena **`739.02 → 138.94 MiB/card`** and lending **`7.03 GiB` (`1,862` slots/card)** + **`2.79 GiB` KV (`740` slots/card)** -> **`5,365` resident expert slots/card** during decode. |
| **`P3-4`** | `2e697683` | `libr4d/r4d_kda.hip` *(new)*, `libr4d/r4d_gemm_i8a8.hip`, `libr4d/r4d_rows.cpp`, `libr4d/r4d_shapes.cpp`, `libr4d/r4d_plugin.h`, `libr4d/CMakeLists.txt`, `arch/bailing_hybrid/bailing_hybrid.cpp` | **Native RDNA4 KDA Kernel & Multi-Output IQ8R GEMM (`gemm_iq8r_multi_m16`):** Implemented native `r4d_kda.hip` (`kda_update_k128_v128_bf16`) with Wave32 DPP `r4d_wave_sum`, non-temporal `128x128` state loads/stores (preserving `64 MiB` MALL for active VRAM experts), and `r4dchain` AQL chaining (**`46–95` VGPRs, `0 B` LDS, `0 B` scratch spills**), promoting all `126` KDA bands out of `libgeneric`. Added `gemm_iq8r_multi_m16` (`group=256`) fusing `LingKda::op_qfg` (`{qkv, forget, gate}`) & `LingMla::op_qb` (`{q_rope, q_nope}`) at `T <= 16` (`-136` GEMM launches/pass; total trunk decode dispatches `~2,191 → 1,762`, `-19.6%`). Lifted median decode to **`36.20 tok/s`**. |
| **`P3-5`** | `1ead013b` | `libr4d/r4d_mla.hip`, `libgeneric/gen_model_kv_rope.hip` | **Zero-Spill LDS `r4d_mla.hip` & Zero-ABI-Break `128`-Bit Coalesced `i8` Page Path:** Replaced `attend_paged_tile`'s register-heavy `uint16_t held[64]` (`256` VGPRs, `116 B` scratch spill) with `16 KiB` LDS `keys_t[512*16]` (`57.2 KiB < 64 KiB` total LDS -> **`146` VGPRs, `0 B` spills**), packed `(ks, vs)` into a single aligned `uint32_t` (`f16_scale_pair` & `kv_i8_put`), and staged contiguous `9,280 B` (`16 x 580 B = 580 x uint4`, `64 B`-aligned) `i8` pages via `128`-bit coalesced loads with zero ABI break for `ERNIE`/`GLM`/`DS4.1`. Verified bit-exact by `r4d_emu_mla`; lifted **`130.1K` decode `11.05x` (`0.75 → 8.29 tok/s`)**. |
| **`P3-6`** | `1ead013b` + `radiance.yaml` | `/models/radiance.yaml`, `scratch/bench_ling32.py`, `scratch/ab_decode.py` | **Unclamped `8,192`-Token Prefill + `tp-wire: wht6` + Honest `0%`-Cached Prefill Harness:** Set `checkpoint-interval: 8192`, `prefill-tail-snapshot: off`, and `tp-wire: wht6` (`tp_wire_min_kb: 128`, `exact_rows = 15`: decode `1..8` rows stays 100% bit-exact `bf16`, prefill TP2 reductions compress `2.67x` over PCIe 3.0). Fixed `make_haystack` prefix contamination with byte-0 nonce; measured **`698.4 / 659.2 / 609.0 / 472.1 tok/s`** true 0%-cached cold prefill (`19.6K–130.1K`) and **`4.33 s`** (`11.9x`) 34K warm TTFT. |
| **`P3-7`** | `1ead013b`, `9146052f` | `libquant/lq_tcq_gpu.hip`, `libquant/lq_ggml_gpu.hip`, `libr4d/r4d_gemm_iqr.hip`, `libr4d/r4d_gemm_mxfp4a8_tiled.hip`, `libr4d/r4d_gemm_w4a8_prefill.hip` | **Upstream Radiance `v2.7–v2.9` GPU Ports:** Ported `hip_submit_mu()` serialization (fixing ROCm 7 multi-GPU trellis deadlock in `libquant.so`), `r4d_gemm_iqr.hip` `chain` flag fix, and 64-bit `size_t` byte offsets in `r4d_gemm_mxfp4a8_tiled.hip` and `r4d_gemm_w4a8_prefill.hip`. |
| **`P3-8`** | `9146052f`, `e65d7cd7` | `crates/rad-tools/src/rad_schemas.rs` *(new)*, `tools/rad_schemas.cpp`, `tools/CMakeLists.txt`, `crates/rad-sched/src/suffix.rs`, `core/server/adapters.h`, `core/runtime/issue.cpp`, `scripts/bench_verbosity_iq.py`, `scripts/expert_stats_report.py`, `Dockerfile` | **Rust `rad-schemas` Port, Multi-Threaded Host Caches & Python Concurrency:** Ported the final pure-C++ CLI checker (`tools/rad_schemas.cpp`) into Rust (`rad_schemas.rs`, linked via `rad_simd` without `rad_core`; kept `dlopen` handles open until exit to avoid ROCm CLR unload/reload segfaults in GPU-less CTest `kernel_schema_sync`). Added `DigitVocabTable` + stride-1 progression (`RADIANCE_SAM_PROGRESSION=1`) in `suffix.rs`, multi-threaded `TokenizerBridge::prewarm_token_caches()` (`O(1)` lock-free SSE lookup), `sync_residency` `t.pend` back-dedup, thread-local keep-alive `http.client` + `--concurrency` in `bench_verbosity_iq.py`, and single-sort `analyze_counts` + `ThreadPoolExecutor` in `expert_stats_report.py`. Baked all `v3.0.0` ENVs into `Dockerfile`. |

---

### `v2.1.0`: Lossless Per-Row Scaled `i8` MLA KV & Tile Vectorization (`P2.1-1`–`P2.1-3`)

- **`P2.1-1` Lossless per-row scaled `i8` MLA KV cache (`kv-cache-dtype: i8`):** Added `r4d_rad_mla_attn_paged_i8kv`, `r4d_rad_mla_attn_paged_tile_i8kv`, and `r4d_rad_mla_expand_paged_i8kv` (`libr4d/r4d_mla.hip`, `libr4d/r4d_{plugin.h,rows.cpp,shapes.cpp}`, `kernelcommon/rad_gpu_shapes.h`, `libref/ref_{mla,shapes}.cpp`, `arch/bailing_hybrid/bailing_hybrid.cpp`) matching `gen_rad_kv_store_i8` (`580 B/row` = `[0..287]` scaled by `ks`, `[288..575]` scaled by `vs`). Cut 524,336-token KV pool **`6.13 → 3.34 GiB/card` (`5.66 KiB/tok`)** and raised permanent VRAM expert slab **`7.72 → 10.45 GiB/card` (`2,007 → 2,768` slots)** while restoring **`10/10` IQ** where unscaled `fp8` KV failed `linux_cmd`.
- **`P2.1-2` Coalesced 32-bit `i8` tile loads (`libr4d/r4d_mla.hip`):** Replaced scalar byte loads with 4-byte aligned `uint32_t` loads + `bf16x2_rne` packing inside `attend_paged_tile<false, int8_t>`, lifting `130.1K` decode `+75%` (`0.75 → 1.31 tok/s`) and cold prefill `+49%` (`388.6 → 579.5 tok/s`) before `v3.0.0`'s 128-bit LDS upgrade.
- **`P2.1-3` R9700 runtime ENVs baked into `Dockerfile`:** Baked `GPU_MAX_HW_QUEUES=1`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, and `RADIANCE_KFD_PREFLIGHT=1` into `FROM scratch` defaults so bare `docker run` matches systemd (`143s` boot / `10.44 tok/s` vs `327s` / `8.98 tok/s`).

### `v2.0.0`: `IQ8R` KDA, Layer-72 MTP Pinning & Verbosity Controls (`P2.0-1`–`P2.0-6`)

- **`P2.0-1` `IQ8R` KDA projections (`data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe`):** Quantized `attn_{qkv,forget,gate,output}` across all 63 KDA layers from `bf16` to `IQ8R`, cutting per-card static weights **`14.22 → 8.36 GiB`** and lifting resident routed experts **`1.7 → 7.72 GiB/card` (`2,007` slots)**.
- **`P2.0-2` MTP Layer-72 VRAM pinning (`core/place/planner.cpp`):** Ranked `blk.72.*` (`layer >= meta.n_layers` with declared drafter) ahead of trunk experts so speculative draft steps never stall on host PCIe.
- **`P2.0-3` Reasoning budget & soft-close verbosity control (`crates/rad-server/src/oai.rs`, `core/sample/sampler.cpp`, `crates/rad-sample`):** Mapped `reasoning_effort` (`low`/`medium`/`high`/`xhigh` → `1024`/`2048`/`4096`/`8192`) and added `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75` to close `<think>` cleanly at the next newline past 75% of budget, cutting chatter **`-41.9%`** while lifting IQ `9/10 → 10/10`.
- **`P2.0-4` Opt-in FP8 E4M3 MLA KV & `f16` KDA state:** Added `kv-cache-dtype: fp8` kernels and `state-cache-dtype: f16` + optional `kv_dtype` op schema (`abi/rad_op_schemas.h`, `docs/OPS.md`); kept opt-in because unscaled `fp8` KV degrades reasoning (`linux_cmd` fail).
- **`P2.0-5` TP2 weight prefetch beside all-reduce (`arch/bailing_hybrid/bailing_hybrid.cpp`):** Prefetched next sublayer weights (`8 MiB`) concurrently with TP2 reductions.
- **`P2.0-6` `--profile-ops` audit:** Established `v2.0.0` decode time breakdown (`moe_gemm_q` `89.91%`, `gemm_nt_q` `3.68%`, `kda_update` `1.61%`, `all_reduce` `1.21%`, `logits_gemm` `0.49%`), proving `lm_head` quantization was unnecessary (`< 0.5%`) and directing `v3.0.0` directly at routed MoE + KDA + MLA.

### `v1.1.0`: Unclosed-`<think>` JSON Recovery & 4096-Token Prefill (`P1.1-1`–`P1.1-3`)

- **`P1.1-1` Unclosed-`<think>` standalone JSON recovery (`crates/rad-text/src/chatparse.rs`):** Added `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1` (`is_balanced_json_object` / `promote_unclosed_think_json`) so balanced `{...}` JSON objects stranded inside an unclosed `<think>` promote cleanly to `content`, flipping `password-recovery` from `agent_timeout → PASS` (`7/13` combined TB13).
- **`P1.1-2` Unblocked `4096`-token prefill chunks (`radiance.yaml`):** Raised `checkpoint-interval` `2048 → 4096`, boosting cold prefill `+32–45%` across `4.2K–130.1K` vs `v1.0.0`.
- **`P1.1-3` Agent turn timeout guard (`radiance.yaml`):** Lowered `thinking-token-budget` `24576 → 4096` (later `2048` in `v2.0.0`) to keep multi-turn agent calls safely inside LiteLLM's `600s` HTTP client ceiling.

### `v1.0.0`: Ling-3.2 Enablement, `gfx1201` Kernels & Wave C Rust Ports (`P1.0-1`–`P1.0-4`)

- **`P1.0-1` `bailing_moe_v3_vl` multimodal & MTP enablement:** Enabled `OpenUncensored/Ling-3.2-flash-Uncensored` (`72` trunk + Layer-72 `GlmMtp` + `qwen3_moe_vit` PNG/SVG vision) with conversion recipes (`ling-3.2-flash-iq8r-w4nl64.recipe`, `ling-3.2-flash-iq8r-iqr-v4.recipe`) and audited Affinity `v1.0.0–v6.10.0` & peer engines (`docs/affinity-patch-audit.md`, `docs/related-engines-audit.md`).
- **`P1.0-2` Core runtime & upstream `v2.7–v2.9` fixes:** 44-thread NUMA-0 pinned pool copy (`aql.cpp`, `rad-io/table_copy.rs`), `mover`/`stage`/`ckpt_store`/`paging`/`hostarena`/`kvtier` livelock fixes, `rad-place/heat.rs` `find_next_cold`, and `bailing_hybrid` `yarn_from`.
- **`P1.0-3` RDNA 4 (`gfx1201`) HIP kernels (`libr4d`):** Zero-spill `expand_kv_wmma` / `expand_rows_wmma`, `amdgpu_waves_per_eu(8, 16)` on `attend`/`merge` (`45–64` VGPRs, `0` spills), and `NARROW_TOK` (`32` VGPRs, `0` spills) in `r4d_fused_quant.hip`.
- **`P1.0-4` Wave C Rust scheduler, sampler & parser ports:** `StepCost` `RADIANCE_SPEC_RECOVERY_V2=1` + `RADIANCE_SPEC_QUAD_PRIOR=1` (`rad-sched/src/step_cost.rs`), `SuffixGate` V2 (`RADIANCE_SUFFIX_GATE_V2=1`, `rad-sched/src/suffix.rs`), Ling-3 `<tool_call>` `split_thinking_fallback` (`rad-text/src/chatparse.rs`), and `ThinkFreezeParams` (`RADIANCE_THINK_FREEZE_BREAKER=1`) + `RADIANCE_DRY_GEN_ONLY=1` + `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1` (`rad-sample`).

### Empirically Rejected Experiments

| Experiment | Measured Outcome | Decision |
|---|---|---|
| `RADIANCE_MOE_NT_LOAD=1` (`v2.0.0`) | Halved decode (`5.59` vs `10.69 tok/s`) by bypassing `64 MiB` MALL on active VRAM experts | **Rejected** (kept `0`; temporal `RT` loads retained) |
| `kv-cache-dtype: fp8` default (`v2.0.0`) | Failed `linux_cmd` IQ task (`9/10` vs `10/10` scaled `i8`) | **Kept opt-in only** (default `kv-cache-dtype: i8`) |
| `max-num-batched-tokens: 16384` (`v3.0.0`) | Exceeded `LingMla::kScratchRows=8192`, disabling decompressed MLA prefill (`394.7` vs `659.2 tok/s`) | **Rejected** (kept `8192` + `checkpoint-interval: 8192`) |
| `num-speculative-tokens: 4` / `5` (`v2.1.0`) | `9.42` / `9.66 tok/s` vs `10.36 tok/s` at depth `3` (extra serial MTP passes) | **Kept `num-speculative-tokens: 3`** (`draft-window: adaptive`) |
| Online `IQR-V4` trellis conversion (`v3.0.0`) | `35,328` trellis weights + Hessian calibration exceed 45m budget even after fixing `lq_tcq_gpu.hip` deadlock | **Deferred to offline** (fixed `libquant.so` shipped; `w4nl64` retained) |
| `RADIANCE_LOGITS_NT_LOAD`, `state-cache-dtype: f16` (`v2.0.0`) | Within noise (`< 0.5%` step share) | **Skipped** (kept `state-cache-dtype: f32`) |

---

## Hardware Cache-Hierarchy Map & Op/ELF Verification

| Memory / Compute Tier | Capacity / Bandwidth | `v3.0.0` Measured State |
|---|---|---|
| **RDNA 4 VGPR / Scratch** | `256` VGPRs / Wave32 | **`0 B` scratch spills** on `r4d_kda.hip.o` (`46–95` VGPRs) & `r4d_mla.hip.o` (`attend_paged_tile<false, int8_t>` **`146` VGPRs**, down from `256` VGPRs / `116 B` spill) |
| **RDNA 4 LDS** | `64 KiB` / CU | `57.2 KiB` in `attend_paged_tile` (`16 KiB` `keys_t` staging enables `128`-bit coalesced `9,280 B` `i8` page loads); `0 B` in `r4d_kda.hip` |
| **RDNA 4 MALL (L3)** | `64 MiB` / card | Preserved for VRAM-resident MoE weights via non-temporal KDA state loads/stores (`__builtin_nontemporal_load/store`) + temporal `moe_gemm_q` loads |
| **GDDR6 VRAM** | `31.86 GiB` / card | `8.36 GiB` static + `3.34 GiB` `i8` KV (`524,336` tok, `2.79 GiB` lent) + `138.94 MiB` `32`-tok decode arena (`7.03 GiB` lent) -> **`5,365` expert slots/card** during decode |
| **Socket-0 PCIe 3.0 x16** | `~12.4 GB/s` / card | Bypassed during decode (`CPU-TAIL`); prefill uses `8,192`-tok chunks + `2.67x` `wht6` TP2 all-reduce (`<= 15` decode rows stay 100% bit-exact `bf16`) |
| **Dual-NUMA DDR4** | `754.5 GiB` (`12` ch) | `2 MiB` THP + `32 GiB` KFD lock + `22` AVX-512BW workers/rank sustaining **`136.4–138.8 GB/s`** (`~89.5%` hardware efficiency) |
| **Graph / Kernel Coverage** | `--debug-graph` | `libr4d` bands `3,776 → 3,849`, `libgeneric` cut `568 → 425` (`-25.2%`), trunk decode pass dispatches cut `~2,191 → 1,762` (`-19.6%`, `293` AQL-chained) |
| **Verification Gates** | Automated CI/Docker | **`249/249`** Docker CTest (incl. `r4d_emu_mla`, `kernel_schema_sync`, `engine_e2e_test`, `kbench_ref`, `chain_scalar_audit`), **`15/15`** Rust crates (`-D warnings`), **`0`** `audit_cpu_isa.py` violations, **`9/9`** GPU checks |

---

## Quickstart: Docker, `radiance.yaml`, Systemd & Build from Source

### 1. Docker Quickstart (`v3.0.0`)

```bash
docker pull ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v3.0.0

docker run -d --name ling32-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -p 8000:8000 \
  -v /path/to/Ling-3.2-flash-Uncensored-rad:/models \
  ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v3.0.0 \
  --config /models/radiance.yaml
```

### 2. Recommended `/models/radiance.yaml` (`v3.0.0`)

```yaml
server:
  host: 0.0.0.0
  port: 8000
  max-body-mib: 512
cards: [0, 1]
memory:
  gpu-headroom-mib: 128
  pinned-numa-node: 0
  queue-reserve: 4
models:
  ling-3.2-flash-uncensored:
    model: /models/ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad
    tp: 2
    tp-wire: wht6
    thinking-token-budget: 2048
    temp: 1.0
    top-p: 0.95
    top-k: 20
    min-p: 0.01
    max-model-len: 262144
    max-num-seqs: 2
    max-num-batched-tokens: 8192
    kv-cache-dtype: i8
    state-cache-dtype: f32
    placement: expert_tiered
    host-pool-mib: 286720
    embedding-placement: ram
    vision-tower-placement: ram
    draft-expert-placement: auto
    prefix-cache-mib: 12288
    checkpoint-slots: 32
    checkpoint-interval: 8192
    prefill-tail-snapshot: off
    prefix-cache-save: /models/pcache-ling32-w4nl64.bin
    num-speculative-tokens: 3
    draft-window: adaptive
    draft-coupling: off
```

### 3. Built-in Image `ENV` Defaults ([Dockerfile](Dockerfile))

| Variable | Default | Role |
|---|---|---|
| `GPU_MAX_ALLOC_PERCENT` / `GPU_MAX_HEAP_SIZE` / `GPU_MAX_HW_QUEUES` | `100` / `100` / `1` | Allow full `31.86 GiB` slab allocations & single-queue deterministic AQL dispatch on R9700 |
| `RADIANCE_DUAL_NUMA_POOL` / `RADIANCE_PLE_NUMA_THP` | `1` / `1` | Dual-NUMA host pool + `2 MiB` THP + adaptive `32 GiB` KFD lock (`88s` boot) |
| `RADIANCE_CPU_TAIL` / `RADIANCE_CPU_TAIL_THREADS` | `1` / `22` | Dual-NUMA Skylake-SP `AVX-512BW` `w4nl64`/`i8` routed-expert tail (`138.8 GB/s` DDR4) |
| `RADIANCE_HOST_WAIT_SPIN_US` / `RADIANCE_KFD_PREFLIGHT` | `150` / `1` | `cwsr_enable=0` low-latency spin drain & KFD preflight guard |
| `RADIANCE_SPEC_RECOVERY_V2` / `RADIANCE_SPEC_QUAD_PRIOR` / `RADIANCE_ADAPTIVE_COST_RESCALE` | `1` / `1` / `1` | Fast speculative step-cost calibration & quadratic draft prior |
| `RADIANCE_SUFFIX_GATE_V2` / `RADIANCE_SAM_PROGRESSION` | `1` / `1` | Adaptive suffix preemption gate + stride-1 `DigitVocabTable` progression |
| `RADIANCE_DRY_GEN_ONLY` / `RADIANCE_DRY_RESET_ON_THINK_CLOSE` / `RADIANCE_THINK_FREEZE_BREAKER` | `1` / `1` / `1` | DRY penalty isolation & thinking repetition loop breaker |
| `RADIANCE_THINK_SOFT_CLOSE_FRAC` / `RADIANCE_RECOVER_UNCLOSED_THINK_JSON` | `0.75` / `1` | Clean `<think>` soft-close & stranded JSON recovery |

### 4. Building from Source

```bash
bash docker/build.sh -t 'gfx1201;gfx12-generic;gfx11-generic;gfx1151' -J 16 -B 10 -E 'dashboard_page|trigger_test|hostbench_test_perf'
```

See [docs/GUIDE.md](docs/GUIDE.md), [docs/DOCKER.md](docs/DOCKER.md), [docs/benchmarks-v3.0.0.md](docs/benchmarks-v3.0.0.md), [docs/pass3-holistic-retrospective-v3.md](docs/pass3-holistic-retrospective-v3.md), and [CHANGELOG.md](CHANGELOG.md).

---

## Credits

### Upstream Engine, Kernels & Copied / Adapted Code
- **Yoshi Exeler / StillDeadcode** — Upstream [**`StillDeadcode/radiance`**](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0; core C++/Rust/AQL inference engine, `.rad` container format, `bailing_hybrid` architecture plugin, `libr4d`/`libgeneric`/`libref`/`libquant`, `CPU-TAIL` framework, and `v2.6.0–v2.9` upstream fixes) and [**`StillDeadcode/affinity`**](https://codeberg.org/StillDeadcode/affinity) (MIT; foundational dual-R9700 optimization insights).
- **`drwolfen/deepseek-v4.1-flash-r9700-affinity`** ([GitHub](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity)) — Source of compatible Wave C & Pass 1–3 ports (`StepCost` `SPEC_RECOVERY_V2`/`SPEC_QUAD_PRIOR`, `SuffixGate` V2, `SAM_PROGRESSION`, `ThinkFreezeParams`, `DRY_GEN_ONLY`, `DRY_RESET_ON_THINK_CLOSE`, `RADIANCE_THINK_SOFT_CLOSE_FRAC`, `RADIANCE_RECOVER_UNCLOSED_THINK_JSON`, `32`-token decode arena lending, Dual-NUMA `2 MiB` THP + KFD lock budgeting, and `RenderTokenCache` / `TokenizerBridge` prewarming).
- **`drwolfen/qwen3.8-flash-next-r9700-radiance` & `drwolfen/qwen4-35b-a3b-r9700-radiance`** — Shared `gfx1201` RDNA 4 Rust/HIP toolchain, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, and `audit_cpu_isa.py` portable-host verification gates.
- **`ik_llama.cpp` (Iwan Kawrakow)** ([`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp), MIT) — Nonlinear 4-bit quantization (`w4nl64`) & trellis quantization concepts.
- **`llama.cpp` / `ggml`** ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), MIT) — GGUF/tokenizer compatibility, OpenAI-compatible sampling, and DRY repetition-penalty mechanics.
- **Lucebox AI** ([`Luce-Org/lucebox`](https://github.com/Luce-Org/lucebox)) — `amdkfd` sysfs topology/BDF preflight (`RADIANCE_KFD_PREFLIGHT`), `cwsr_enable=0` host-spin drain discipline, and memory lock safety bounds.
- **`machddev/radiance-r9700-qwen4`** ([GitHub](https://github.com/machddev/radiance-r9700-qwen4)) — Walsh-Hadamard 6-bit TP=2 AllReduce (`tp-wire: wht6`) validation on dual R9700.
- **Paiton vLLM Plugin** ([`Eliovp-BV/paiton-vllm-plugin`](https://github.com/Eliovp-BV/paiton-vllm-plugin)) — Inspiration for precomputed `O(1)` token rendering caches on the SSE hot path.
- **SuffixDecoding** (Oliaro et al., [`arXiv:2411.04975`](https://arxiv.org/abs/2411.04975)) — Suffix Automaton speculative drafting and frequency-scored continuation gating (`crates/rad-sched/src/suffix.rs`).
- **Strata** ([`Niko1221/Strata`](https://github.com/Niko1221/Strata)), **SGLang**, and **vLLM** — Cross-engine RDNA 4 / MoE / hybrid linear-attention design references audited in [`docs/related-engines-audit.md`](docs/related-engines-audit.md).

### Models, Benchmarks, Hardware & Engineering
- **Ant Group / inclusionAI Ling Team** — For the open-weights **[`inclusionAI/Ling-3.2-flash`](https://huggingface.co/inclusionAI/Ling-3.2-flash)** (`bailing_moe_v3_vl`) hybrid KDA+MLA+ViT+MTP model architecture.
- **OpenUncensored** — For publishing **[`OpenUncensored/Ling-3.2-flash-Uncensored`](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored)** FP8 weights.
- **Terminal-Bench** ([`terminal-bench-core==0.1.1`](https://www.tbench.ai/)) — End-to-end 13-task agentic coding & systems benchmark suite (`terminus-2`).
- **AMD ROCm / RDNA 4 (`gfx1201`)** — Open-source HIP / LLVM / AQL compiler and runtime stack powering dual Radeon AI PRO R9700 cards.
- Holistic optimization, kernel engineering, benchmarking, and documentation across `v1.0.0–v3.0.0` were executed with Antigravity & Gemini.
