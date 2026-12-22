# ling-3.2-flash-r9700-radiance

[![Version](https://img.shields.io/badge/release-v3.3.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.3.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Ling--3.2--Flash--UD--IQ6KDA-yellow.svg)](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA)
[![Docker](https://img.shields.io/badge/ghcr.io-ling--3.2--flash--r9700--radiance:v3.3.0-blue.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/LICENSE)

> [!IMPORTANT]
> **Release `v3.3.0` — Gap-Closure Release: `2.04×–2.33×` Cold Prefill (`1,734 tok/s`), `44.46 tok/s` Peak Decode, `44.43 tok/s` `c=2`, `20.09 tok/s` @ `130.1K` & `0` Stalls:**
> - **32K Tiled Prefill + `prefill-span: 4` + `span-first` (`2.04×–2.33×` Faster Cold Prefill):** Conditional `b_tile_i32` + `core/runtime/ctx.cpp:1072` tape-guard fix (`if (b->n_tok > 8192) return 0;`) pushed verified `0%`-cached cold prefill to **`1,638.7 tok/s`** (`19.6K`), **`1,734.0 tok/s`** (`33.9K`), **`1,721.1 tok/s`** (`67.7K`), and **`1,529.4 tok/s`** (`130.1K`, **`85.07 s`**, `-88.6 s` vs `v3.2.0`); `46.3K` agentic cold TTFT fell **`62.12 → 27.55 s` (`2.25×`)**.
> - **`CPU-TAIL` AVX-512BW `T0` + `t23` + Phase C Row-Ahead Prefetch (`70.2 GB/s` Peak):** Switching `RADIANCE_CPU_TAIL_PF` `1 (NTA) → 2 (T0)` and `THREADS=23`, fixing Phase C zero-prefetch for `fc=384, nb=3`, and bumping `kDnChunk` `64 → 128` lifted live `CPU-TAIL` to **`68.9–70.2 GB/s` / `462–488 us/layer`**, `c=1` warm decode to **`33.98–35.28 tok/s`**, `c=2` aggregate **`44.43 tok/s` (`+51.5%`)**, peak agentic decode **`44.46 tok/s` (`+14.9%`)**, and clean 100%-cached `130.1K` decode **`20.09 tok/s` (`+71.0%` vs `v3.2.0`, `MR=0`)**.
> - **Multi-Level `PrefillStager` (`stage_min_env = 4097`, `60%` Ring Guard) & KDA `R=8` Fast-Math:** Gating staging rings at `>= 4097` eliminated warm-turn eviction storms (`mover` h2d **`1,805 → 576.54 GiB`**, `-68.1%`; warm median TTFT **`7.577 s`**; `<= 4096` loan **`8.30 GiB`**). Replacing `BT=16` chunkwise KDA with `kda_fast_expf`/`kda_fast_rcpf` + `R=8` (`0` spills, `92–97` VGPRs) delivered **`1.71×`** speedup on `H=32, T=8192` anchored prefill.
> - **100% Quality & Safety Gates:** **`10/10` IQ** (`35.63 tok/s`, peak `46.05`), **`12/12` NIAH** through `130,106` tok (warm **`0.29 s`**), **`9/9`** GPU checks (**`61.74%` MTP accept**), **`3/3` + `3/3`** Hermes path/register stress, **`0`** GPU stalls, **`253/253`** CTests, **`0`** ISA violations, **`0`** spills across all modified/new kernels.

A production inference engine for serving **[OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored)** (`bailing_moe_v3_vl`: `73` layers [`63` KDA linear + `9` trunk MLA + `1` Layer-72 `GlmMtp` MLA; `4` dense + `69` MoE], `512` routed + `1` shared expert, native `qwen3_moe_vit` PNG/SVG vision) on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 × 31.86 GiB` VRAM, `64 MiB` MALL/card, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW)**.

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0` base + `v2.7–v2.9` upstream ports & `qwen38-radiance v3.0.0` Rust/`gfx1201` stack) and hardened with compatible ports from [`drwolfen/deepseek-v4.1-flash-r9700-affinity`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity) (`v1.0.0–v6.10.0`) and five full hardware/cache optimization passes (`v1.0.0` → `v1.1.0` → `v2.0.0` → `v2.1.0` → `v3.0.0` → **`v3.2.0`**).

---

### Model Weights, Releases, Tags & Documentation Links

- **Pre-Converted `RAD2` Model Weights (Hugging Face):** [**`Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA`**](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA) (`ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad`, `281.99 GiB` weights / `282.28 GiB` file across `8` split parts + `SHA256SUMS` + `radiance.yaml` + `ling32-expert-profile.json`, built via [`data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe); `v3.0.0` fallback [`ling-3.2-flash-iq8rkda-w4nl64.recipe`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe) remains fully compatible)
- **Uncensored Source Checkpoint:** [huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) (base architecture: [inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash))
- **Container Registry (GHCR):** [`ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance) — tags: `:v3.3.0` (`:latest`) · `:v3.2.0` · `:v3.0.0` · `:v2.1.0` · `:v2.0.0` · `:v1.1.0` · `:v1.0.0`
- **Documentation & Releases:** [**`CHANGELOG.md`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/CHANGELOG.md) | **Releases & Git Tags:** [**`v3.3.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.3.0) (Latest, [`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.2.0...v3.3.0)) · [**`v3.2.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.2.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.0.0...v3.2.0)) · [**`v3.0.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.0.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v2.1.0...v3.0.0)) · [**`v2.1.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.1.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v2.0.0...v2.1.0)) · [**`v2.0.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.0.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v1.1.0...v2.0.0)) · [**`v1.1.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.1.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v1.0.0...v1.1.0)) · [**`v1.0.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.0.0)
- **Benchmark, Retrospective & Audit Reports:** [**`v3.3.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v3.3.0.md) · [**`Pass 6 & 7 Retrospective`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/pass6-pass7-retrospective-v3.3.md) · [**`v3.2.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v3.2.0.md) · [**`Pass 4 & 5 Holistic Retrospective`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/pass4-pass5-holistic-retrospective-v3.2.md) · [**`v3.0.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v3.0.0.md) · [**`Pass 3 Holistic Retrospective`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/pass3-holistic-retrospective-v3.md) · [**`v2.1.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v2.1.0.md) · [**`Pass 2 Retrospective (v2)`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/pass2-retrospective-v2.md) · [**`v2.0.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v2.0.0.md) · [**`v1.1.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v1.1.0.md) · [**`Pass 2 Retrospective (v1)`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/pass2-retrospective.md) · [**`v1.0.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v1.0.0.md) · [**`rc1 Baseline`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-baseline-rc1.md) · [**`Affinity Patch Audit`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/affinity-patch-audit.md) · [**`Related Engines Audit`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/related-engines-audit.md) · [**`Ling-3.2 Spec`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/ling32-spec/SPEC.md)

---

## Table of Contents

1. [Measured Performance Progression (`rc1` → `v3.2.0`)](#measured-performance-progression-rc1--v320)
   - [Chart 1: Decode Throughput Progression (`v1.1.0` → `v3.2.0`)](#1-decode-throughput-progression-v110--v320--higher-is-better-)
   - [Chart 2: True 0%-Cached Cold Prefill & Prefix-Cache Scaling](#2-true-0-cached-cold-prefill--prefix-cache-scaling--higher-is-better-)
   - [Chart 3: VRAM Trunk Expert Residency, 130.1K Decode & Warm TTFT History](#3-vram-trunk-expert-residency-1301k-decode--warm-ttft-history-v100--v320)
   - [Chart 4: 10-Task Verbosity & Intelligence Benchmark History](#4-10-task-verbosity--intelligence-benchmark-history-v110--v320)
   - [Chart 5: Terminal-Bench Core 0.1.1 (13 Tasks) Comparison](#5-terminal-bench-core-011-13-tasks-comparison)
   - [Master Release Progression Table](#master-release-progression-table)
2. [Complete Patch Catalog (`v1.0.0` → `v3.2.0`)](#complete-patch-catalog-v100--v320)
   - [`v3.2.0`: Pass 4 & Pass 5 Holistic `gfx1201`, VRAM Residency & Hermes Guards (`P3.2-1`–`P3.2-9`)](#v320-pass-4--pass-5-holistic-gfx1201-vram-residency--hermes-guards-p32-1p32-9)
   - [`v3.0.0`: Holistic R9700, Dual-NUMA AVX-512BW, Native KDA & Zero-Spill MLA (`P3-1`–`P3-8`)](#v300-holistic-r9700-dual-numa-avx-512bw-native-kda--zero-spill-mla-p3-1p3-8)
   - [`v2.1.0`: Lossless Per-Row Scaled `i8` MLA KV & Tile Vectorization (`P2.1-1`–`P2.1-3`)](#v210-lossless-per-row-scaled-i8-mla-kv--tile-vectorization-p21-1p21-3)
   - [`v2.0.0`: `IQ8R` KDA, Layer-72 MTP Pinning & Verbosity Controls (`P2.0-1`–`P2.0-6`)](#v200-iq8r-kda-layer-72-mtp-pinning--verbosity-controls-p20-1p20-6)
   - [`v1.1.0`: Unclosed-`<think>` JSON Recovery & 4096-Token Prefill (`P1.1-1`–`P1.1-3`)](#v110-unclosed-think-json-recovery--4096-token-prefill-p11-1p11-3)
   - [`v1.0.0`: Ling-3.2 Enablement, `gfx1201` Kernels & Wave C Rust Ports (`P1.0-1`–`P1.0-4`)](#v100-ling-32-enablement-gfx1201-kernels--wave-c-rust-ports-p10-1p10-4)
   - [Empirically Rejected Experiments](#empirically-rejected-experiments)
3. [Hardware Cache-Hierarchy Map & Op/ELF Verification](#hardware-cache-hierarchy-map--opelf-verification)
4. [Quickstart: Download Weights, Docker, `radiance.yaml` & Build from Source](#quickstart-download-weights-docker-radianceyaml--build-from-source)
5. [Credits](#credits)

---

## Measured Performance Progression (`rc1` → `v3.2.0`)

> **Reading direction across charts:** Throughput (**`tok/s`**), resident/lent expert slots, and Terminal-Bench pass counts are **higher is better (`↑`)**. Warm TTFT (**`s`**), 10-task completion wall time (**`s`**), and redundant reasoning tokens are **lower is better (`↓`)**.

### 1. Decode Throughput Progression (`v1.1.0` → `v3.2.0` — Higher Is Better `↑`)

![Ling-3.2-Flash v3.2.0 Decode Progression](docs/charts/v3_decode_progression.svg)

> Single-stream decode rose from **`8.81 → 10.44 → 36.20 → 36.41 tok/s`** median (`37.87 tok/s` median / **`38.70 tok/s`** peak across live 45K–57K multi-turn Hermes agentic turns, **`+18.4%`** over Pass-1 `31.98 tok/s`), while MTP draft acceptance jumped to **`60.05%` (`77.12%` `pos0`)** with **`10/10` IQ** on `RADIANCE_CPU_TAIL=1`.

### 2. True 0%-Cached Cold Prefill & Prefix-Cache Scaling (Higher Is Better `↑`)

![Ling-3.2-Flash Context Scaling and Prefix Cache](docs/charts/prefill_context_scaling.svg)

> MTP `blk.72` `kv_only` + `prefill_decomp` + 16-head WMMA `i8` MLA + `+365` permanent VRAM expert slots flattened verified `cold_cached_tokens == 0` prefill to **`740.6 / 743.3 / 769.1 / 749.0 tok/s`** from `19.6K` through `130.1K` (**`+58.7%`** at `130.1K`, cutting cold TTFT by **`101.9 s`**). Pairing `prefill-tail-snapshot: on` with **`prefix-resume: nearest`** slashed `130.1K` warm TTFT **`59.7×`** (`27.44 s → 0.46 s`, **`376.4×`** vs cold) with **`12/12` (100%)** NIAH recall.

### 3. VRAM Trunk Expert Residency, `130.1K` Decode & Warm TTFT History (`v1.0.0` → `v3.2.0`)

![VRAM Trunk Expert Residency, 130.1K Decode and Warm TTFT History](docs/charts/vram_experts_longctx_history.svg)

> `ud-iq6kda-w4nl64.rad` (`8.36 → 6.78 GiB/card` static weights) + `queue-reserve: 1` + `--draft-expert-placement balanced` (`L72` `512 → 49` slots) + Zipfian `--expert-profile` expanded trunk decode residency **`12.6×`** since `v1.x` (**`~450 → 4,853 → 5,671` trunk slots/card**, `+818` vs `v3.0.0`). Native fused KDA tail + zero-spill `cputail.hip` + 16-head WMMA MLA boosted **`130.1K` decode `15.7×` vs `v2.1.0` (`0.75 → 8.29 → 11.75 tok/s`, `+41.7%` vs `v3.0.0`)** while eliminating all `43+` production GPU queue stalls (**`0` stalls**).

### 4. 10-Task Verbosity & Intelligence Benchmark History (`v1.1.0` → `v3.2.0`)

![10-Task Verbosity and Intelligence Benchmark History](docs/charts/v2_decode_verbosity.svg)

> `ud-iq6kda-w4nl64.rad` + `reasoning_effort=low` + `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75` cut total output chatter **`-54.0%`** vs `v1.1.0` (`7,735 → 3,558` tokens, **`-24.0%`** vs `v3.0.0`) and completed all **`10/10` IQ** tasks (`CPU-TAIL=1`) in **`122.3 s`** (**`7.0×`** faster end-to-end than `v1.1.0`'s `861 s`, peak `36.19 tok/s` on `code_race`).

### 5. Terminal-Bench Core 0.1.1 (13 Tasks) Comparison

![Terminal-Bench 13-Task Comparison](docs/charts/tb13_comparison.svg)

> In a single full 13-task `terminus-2` (`1800s` cap) run, `v3.0.0` resolved **`8 / 13` (`61.54%`) in `2h 20m`** (flipping `write-compressor` `FAIL → PASS`, tying `Qwen3.8-Next` `8/13` and beating `DeepSeek-V4.1-Flash-1017` `5/13` by `+23.08 pp`). `v3.2.0` preserves full `10/10` IQ & `12/12` NIAH while adding `0` long-context GPU stalls, `-31.2%` warm agentic TTFT (`96.73%` cache hit), `+18.4%` agentic decode, and Hermes path/register DRY guards.

### Master Release Progression Table

| Release | Git Tag / Head | Compare | Trunk / Total Decode Slots/Card (`↑`) | `c=1` Decode Median / Peak (`↑`) | `c=2` Agg (`↑`) | 10-Task IQ (`low`) | `33.9K` / `130.1K` Cold Prefill (`↑`) | `130.1K` Decode (`↑`) | `130.1K` Warm TTFT (`↓`) | Report |
|---|:---:|:---:|---:|---:|---:|:---:|---:|---:|---:|:---:|
| **`v1.0.0-rc1`** | baseline | — | `~450` | `~8.4 tok/s` | — | — | `187.6` / — | — | — | [`rc1`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-baseline-rc1.md) |
| **[`v1.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.0.0)** | [`d9b94879`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/d9b94879) | — | `~450` | `~8.8 / 9.59` | `9.02` | — | `510.7 / 468.5`\* | — | `5.30 s`\* | [`v1.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v1.0.0.md) |
| **[`v1.1.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.1.0)** | [`3639ce5b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/3639ce5b) | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v1.0.0...v1.1.0) | `~450` | `8.81 / 9.60` | `9.17` | `9/10` (`7,735` tok) | `741.6 / 619.9`\* | — | `5.3 s`\* | [`v1.1.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v1.1.0.md) |
| **[`v2.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.0.0)** | [`12242da3`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/12242da3) | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v1.1.0...v2.0.0) | `1,495 / 2,007` | `10.36 / 10.69` | `10.40` | `10/10` (`4,530` tok) | `788.6 / 619.1`\* | — | — | [`v2.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v2.0.0.md) |
| **[`v2.1.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.1.0)** | [`a6ddcfb7`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/a6ddcfb7) | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v2.0.0...v2.1.0) | `2,256 / 2,768` | `10.44 / 10.86` | `11.35` | `10/10` (`4,491` tok) | `~309 / ~193`\* | `0.75` (`1.31` vec) | — | [`v2.1.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v2.1.0.md) |
| **[`v3.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.0.0)** | [`bbb4c8ef`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/bbb4c8ef) | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v2.1.0...v3.0.0) | `4,853 / 5,365` | `36.20 / 39.99` | `29.33` | `10/10` (`4,683`, `149s`) | `659.2 / 472.1` (`0%`) | `8.29 tok/s` | `27.44 s` | [`v3.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v3.0.0.md) |
| **[`v3.2.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.2.0)** | [`b957efb8`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/b957efb8) | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.0.0...v3.2.0) | `5,671 / 5,720` | `36.41 / 38.70` *(agent `37.87`)* | `29.33` | `10/10` (`3,558`, `122s`) | `743.3 / 749.0` (`0%`) | `11.75 tok/s` (`15.7×`) | `0.46 s` (`59.7×`) | [`v3.2.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v3.2.0.md) |
| **[`v3.3.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.3.0)** | `HEAD` | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.2.0...v3.3.0) | **`5,732` tot** (`32K` cfg) | **`35.28 / 44.46`** *(peak)* | **`44.43` (`+51.5%`)** | **`10/10` (`35.63`, pk `46.05`)** | **`1,734.0 / 1,529.4`** (`2.04–2.33×`) | **`20.09 tok/s` (`MR=0`)** | **`0.29 s` (`294.6×`)** | [`v3.3.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v3.3.0.md) |

*\*Methodology note: Pre-`v3.0.0` `make_haystack` allowed ~50% prefix overlap; `v3.0.0`+ enforces a byte-0 nonce and verifies `cold_cached_tokens == 0` on every cell.*

---

## Complete Patch Catalog (`v1.0.0` → `v3.3.0`)

### `v3.3.0`: Gap-Closure — `32K` Tiled Prefill, `CPU-TAIL` `T0`/Phase-C Prefetch, KDA `R=8` Fast-Math & Affinity `v6.16.0` Ports (`P3.3-1`–`P3.3-6`) ([`compare v3.2.0...v3.3.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.2.0...v3.3.0) · [`Benchmarks`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/benchmarks-v3.3.0.md) · [`Retrospective`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/docs/pass6-pass7-retrospective-v3.3.md))

| Patch ID | Commit | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P3.3-1`** | [`5f7ce947`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/5f7ce947) | [`arch/bailing_hybrid/bailing_hybrid.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/arch/bailing_hybrid/bailing_hybrid.cpp), [`core/runtime/ctx.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/core/runtime/ctx.cpp) | **32K Tiled Prefill (`span4first`) & `draft_pass == -1` Tape Fix:** Conditional `b_tile_i32` gated on `real_tok > LingMla::kScratchRows` + `if (b->n_tok > 8192) return 0;` in `Ctx::pass_key`. Cold prefill **`2.04×–2.33×`** (`1,734.0 tok/s` @ `33.9K`, `1,721.1` @ `67.7K`, `1,529.4` @ `130.1K`), `0` crashes on `33K → 130K`. |
| **`P3.3-2`** | [`5f7ce947`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/5f7ce947) | [`core/place/stager.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/core/place/stager.cpp), [`core/engine_bringup.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/core/engine_bringup.cpp) | **Multi-Level `PrefillStager` (`stage_min_env = 4097`, `60%` Guard):** Stops warm-turn eviction storm (`mover` h2d **`1,805 → 576.54 GiB`**, `-68.1%`; warm median TTFT **`10.38 → 7.577 s`**; `<= 4096` loan **`8.30 GiB`**; `<= 32` loan **`10.33 GiB`**). |
| **`P3.3-3`** | [`1aeff57c`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/1aeff57c) | [`core/runtime/cputail.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/core/runtime/cputail.cpp), [`Dockerfile`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/Dockerfile) | **`CPU-TAIL` AVX-512BW `T0`, `t23` & Phase C Row-Ahead Prefetch:** Default `PF=2` (`_MM_HINT_T0`), `THREADS=23`, `kDnChunk=128`, AVX-512F `expf`/`bfr`/`swiglu_128`, fused Phase B, outer row-ahead prefetch for `nb <= 4`. Live peak **`68.9–70.2 GB/s` / `462–488 us/layer`**, `0` timeouts. |
| **`P3.3-4`** | [`a83c744c`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/a83c744c) | [`libr4d/r4d_kda.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/libr4d/r4d_kda.hip) | **KDA `R=8` + Hardware Fast-Math:** Replaced `BT=16` chunkwise (`0.99×`, skipped `state_form=anchor`) with `kda_fast_expf` / `kda_fast_rcpf` + `R=8` (`0` spills, `92–97` VGPRs, `0 B` LDS). **`1.71×`** vs stock `R=4` at `H=32, T=8192` anchored (`7,593.3 us`, `st_rel = 2.16e-9`). |
| **`P3.3-5`** | [`7cf6e526`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7cf6e526) | [`libr4d/r4d_gemm_bf16_nt_tiled.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/libr4d/r4d_gemm_bf16_nt_tiled.hip), [`libr4d/r4d_moe_iqr.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/libr4d/r4d_moe_iqr.hip), [`libr4d/r4d_mla.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/libr4d/r4d_mla.hip) | **`gemm_nt_f32_bf16_wmma`, Zero-Spill `moe_iqr` & `mla_attn_paged_i8kv MR`:** `gemm_nt_f32_bf16_wmma` `5/5` (`106.69 TF/s` @ `M=8192`), `moe_iqr` **`6 → 0` VGPR spills**, `mla_attn_paged_i8kv MR` `8/8` selftest PASS (`MR=0` won clean `130.1K` decode **`20.09 tok/s`**, baked into `Dockerfile`). |
| **`P3.3-6`** | [`7cf6e526`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7cf6e526) | [`libr4d/r4d_ar_oneshot_2rank_wht6.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/libr4d/r4d_ar_oneshot_2rank_wht6.h), [`libr4d/r4d_ar_oneshot_2rank_exact.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/libr4d/r4d_ar_oneshot_2rank_exact.hip), [`libgeneric/gen_router.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/libgeneric/gen_router.hip), [`core/mem/prefix.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.3.0/core/mem/prefix.cpp) | **Affinity `v6.16.0` & Upstream `v2.12.0` Ports:** Coalesced `uint64_t` P2P `wht6`, `exact_reg`, fused `router_sigmoid_group_topk_scatter`, safety/prefix/copyless loan refill. |

---

### `v3.2.0`: Pass 4 & Pass 5 Holistic `gfx1201`, VRAM Residency & Hermes Guards (`P3.2-1`–`P3.2-9`) ([`compare v3.0.0...v3.2.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.0.0...v3.2.0) · [`Benchmarks`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v3.2.0.md) · [`Retrospective`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/pass4-pass5-holistic-retrospective-v3.2.md))

| Patch ID | Commit | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P3.2-1`** | [`32e65d0b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/32e65d0b) | [`core/device/aql.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/device/aql.cpp) | **Upstream `v2.9.0` AQL Queue & Fault Safety:** Ported `kChainUnbarredMax = 64`, `kReserveMargin = 66`, `Stream::unbarred`, `!(fence & kFenceReleaseSystem)`, `has_ride`, `last_sys_acq`, `dump_queues`, `stream_drain`, `Sig::host_waiters` + `a_event_query` fault check, `a_tape_end` zeroing, and `a_memcpy_list_async` rollback while preserving Dual-NUMA `32 GiB` KFD lock & spin-wait. |
| **`P3.2-2`** | [`32e65d0b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/32e65d0b) | [`arch/bailing_hybrid/bailing_hybrid.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/bailing_hybrid/bailing_hybrid.cpp), [`libr4d/r4d_mla.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_mla.hip), [`tests/r4d_emu/test_mla.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/tests/r4d_emu/test_mla.cpp) | **MTP `blk.72` `kv_only`/`prefill_decomp` & 16-Head WMMA `i8` MLA:** Skipped discarded attention on non-final MTP history chunks, enabled `prefill_decomp` on final single-seq MTP chunk, parallelized `Q*K^T` across all 4 waves, and added 16-head WMMA `attend_paged_matrix_i8<NT>` (`144` VGPRs, `0` spills, `56,896 B` LDS). Eliminated all `43+` production GPU queue stalls (`count=0`), lifted `130.1K` cold prefill **`+58.7%`** (`472.1 → 749.0 tok/s`) and `130.1K` decode **`+41.7%`** (`8.29 → 11.75 tok/s`). |
| **`P3.2-3`** | [`32e65d0b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/32e65d0b) | [`arch/bailing_hybrid/bailing_hybrid.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/bailing_hybrid/bailing_hybrid.cpp), [`arch/common/rad_block_glm_kda.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/common/rad_block_glm_kda.h), [`core/mem/kv.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/mem/kv.cpp), [`core/sched/scheduler.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/sched/scheduler.h), [`core/sched/scheduler.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/sched/scheduler.cpp) | **In-Step `history_end` KDA+Conv Checkpointing + `--prefix-resume nearest`:** Enabled `ckpt_snap_ok = 1`, `ck_split`, `prefill_span >= 1`, `lone_prefill_now_` (`sched_test` `561,369/561,369` PASS) paired with `prefill-tail-snapshot: on` + `prefix-resume: nearest` + `checkpoint-slots: 64`. Lifted warm Hermes cache hit `87.6% → 96.73%`, cut warm agentic TTFT **`-31.2%`** (`11.05 → 7.61 s`), and cut `130.1K` warm TTFT **`59.7×`** (`27.44 → 0.46 s`). |
| **`P3.2-4`** | [`0e94a178`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/0e94a178), [`78f9df84`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/78f9df84) | [`abi/rad_op_schemas.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/abi/rad_op_schemas.h), [`libr4d/r4d_kda.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_kda.hip), [`libr4d/r4d_plugin.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_plugin.h), [`libr4d/r4d_rows.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_rows.cpp), [`libr4d/r4d_shapes.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_shapes.cpp), [`tests/r4d_emu/test_kda.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/tests/r4d_emu/test_kda.cpp) | **Native AQL-Chained `ple_conv` & Fused `gdn_gated_rmsnorm_had_quant_i8g`:** Implemented `r4d_rad_ple_conv_bf16`, `r4d_rad_gdn_gated_rmsnorm`, and fused `r4d_rad_gdn_gated_rmsnorm_had_quant_i8g` (all `26` `r4d_kda.hip.o` kernels `<= 121` VGPRs, `0` spills, `0 B` LDS, `0 B` scratch; `chain_scalar_audit.py` `RC: 0`), removing `63` kernel launches, `63` `[T, 4096]` BF16 GDDR6/MALL trips, and `126` AQL chain breaks/step. |
| **`P3.2-5`** | [`0e94a178`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/0e94a178) | [`core/runtime/cputail.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/runtime/cputail.hip), [`core/runtime/cputail.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/runtime/cputail.cpp), [`core/runtime/cputail_state.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/runtime/cputail_state.h), [`tests/cputail_test.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/tests/cputail_test.cpp) | **Zero-Spill `cputail.hip` & 4-Row Register-Blocked AVX-512BW `CPU-TAIL`:** Cut `ct_merge_k` from `256` VGPRs / `13` spills / `1,024 B` scratch / `53,768 B` LDS → **`181` VGPRs / `0` spills / `0 B` scratch / `12,872 B` LDS**; added `64 B`-aligned `CtAlignedBuf`, AVX-512F `fwht128_quant_avx512f`, and 4-weight-row blocked `dot_4w_rows_w4nl64_avx512bw<1/2>` tailored to `1.16` rows/expert live Hermes geometry (`2,740/2,740` checks, `CPU_TAIL_CHECK` `rel l2 = 9.736e-05`, `0` merge timeouts). |
| **`P3.2-6`** | [`7905225f`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7905225f) | [`crates/rad-sample/src/sampler.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-sample/src/sampler.rs), [`crates/rad-sample/src/lib.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-sample/src/lib.rs), [`core/sample/sampler.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/sample/sampler.cpp), [`core/sample/sample_rust_ffi.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/sample/sample_rust_ffi.h), [`Dockerfile`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/Dockerfile) | **Hermes Live-Session Sampler Guards (`RADIANCE_DRY_SKIP_CONSTRAINED=1` & `RADIANCE_DRY_SKIP_THINK=1`):** Skips DRY & presence/frequency penalties inside GBNF-constrained tool JSON (fixing `"eating paths"` / elision) and skips DRY inside `<think>` blocks (fixing `"miscounting the 35c register"`). Verified `3/3` verbatim paths + `3/3` exact `[2, 1, 5, 0, 0]` counts under `dry_multiplier=0.5, presence_penalty=0.35`. |
| **`P3.2-7`** | [`f0f86f0d`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/f0f86f0d), [`d042eb38`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/d042eb38), [`2438e4a1`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/2438e4a1) | [`arch/bailing_hybrid/bailing_hybrid.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/bailing_hybrid/bailing_hybrid.cpp), [`arch/common/rad_block_glm_router.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/common/rad_block_glm_router.h), [`arch/common/rad_glm_tp.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/common/rad_glm_tp.h), [`core/place/planner.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/place/planner.cpp), [`core/rad_core.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/rad_core.h), [`crates/rad-core/src/config.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-core/src/config.rs), [`tests/place_test.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/tests/place_test.cpp), [`tests/bailing_hybrid_arch_test.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/tests/bailing_hybrid_arch_test.cpp) | **Dynamic VRAM Residency Engine (`i8` `lm_head`, Native `BF16` Router & `--draft-expert-placement balanced`):** Enabled `logits_gemm_i8` (prio 60) on both trunk & MTP heads, native `RAD_BF16` `glm_router.weight` (`w_dtype="bf16"` on `gemm_nt_f32`, `0.000e+00` quant error), and depth-weighted `balanced` MTP `L72` expert placement (`512 → 49` hot slots, freeing `+463` trunk slots/card). |
| **`P3.2-8`** | `v3.2.0` | [`data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe), [`scripts/audit_ling32_model_formats.py`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/scripts/audit_ling32_model_formats.py) | **Unsloth-Style `ud-iq6kda-w4nl64` Tiered Container (`281.99 GiB`):** Protects all 4 dense stem layers (`blk.0..3`), all 69 shared experts (`ffn_{gate_up,down}_shexp`), all 10 MLA layers, all 63 `attn_forget`, and `blk.68..72` at 8-bit `i8`; mid-layer KDA at 6-bit `IQ6R` (`0` 5-bit tensors); `100%` `4096 B` / `256 B` aligned. Cut static VRAM `8.36 → 6.78 GiB/card`, growing trunk decode slots **`4,853 → 5,671` (`+818`)** with **`10/10` IQ (`CPU-TAIL=1`)** and **`60.05%` MTP accept**. |
| **`P3.2-9`** | [`0e94a178`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/0e94a178), [`da72e681`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/da72e681) | [`core/engine_bringup.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/engine_bringup.cpp), [`crates/rad-tools/src/gen_tokenizer_ucd.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-tools/src/gen_tokenizer_ucd.rs), [`crates/rad-tools/src/rad_tune.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-tools/src/rad_tune.rs), [`tools/gen_tokenizer_ucd.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/tools/gen_tokenizer_ucd.cpp), [`tools/rad_tune.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/tools/rad_tune.cpp), [`core/server/dashboard_page.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/server/dashboard_page.h), [`scripts/bench_hermes_agentic.py`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/scripts/bench_hermes_agentic.py) | **32-Worker RelayoutPool, Rust CLI Ports, Agentic Bench & Dashboard Sync:** Raised `RelayoutPool` cap to `32` (`60.8 s` full load), ported `gen_tokenizer_ucd` & `rad_tune` to Rust (`235/235` tests `-D warnings`, `0` `audit_cpu_isa.py` violations), added multi-turn 23-tool Hermes replay harness, and resynced `dashboard_page.h` + `tests/ARTIFACTS`. |

---

### `v3.0.0`: Holistic R9700, Dual-NUMA AVX-512BW, Native KDA & Zero-Spill MLA (`P3-1`–`P3-8`) ([`compare v2.1.0...v3.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v2.1.0...v3.0.0) · [`Benchmarks`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v3.0.0.md) · [`Retrospective`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/pass3-holistic-retrospective-v3.md))

| Patch ID | Commit | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P3-1`** | [`8ae55d8b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/8ae55d8b) | [`core/device/aql.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/device/aql.cpp), [`core/runtime/cputail.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/runtime/cputail.cpp), [`core/place/mover.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/place/mover.h), [`crates/rad-core/src/numa.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-core/src/numa.rs), [`crates/rad-io/src/table_copy.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-io/src/table_copy.rs), [`tests/cputail_test.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/tests/cputail_test.cpp) | **Dual-NUMA Host Pool + `2 MiB` THP + `32 GiB` KFD Lock + AVX-512BW `CPU-TAIL`:** Splits host expert pools across NUMA 0 & NUMA 1 (`RADIANCE_DUAL_NUMA_POOL=1`) with `MADV_HUGEPAGE`, adds adaptive `32 GiB` KFD lock window (boot `143s → 88–96s`), implements Skylake-SP `AVX-512BW` `w4nl64`/`i8` `CPU-TAIL` (`22` workers/rank → `136.4–138.8 GB/s` DDR4), lifting decode **`10.44 → 32.03 tok/s`** (`39.99` peak). |
| **`P3-2`** | [`ec58f84b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/ec58f84b) | [`arch/bailing_hybrid/bailing_hybrid.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/bailing_hybrid/bailing_hybrid.cpp), [`arch/common/rad_linear.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/common/rad_linear.h), [`libr4d/r4d_fused_quant.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_fused_quant.hip), [`libref/ref_quant.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libref/ref_quant.cpp) | **Trunk Graph Fusion (`LayerFold` + Native `silu_step` + `NormQuantPair` + External `shared_one` + `RAD_CHAIN_ALWAYS`):** Added `act="silu_step"` (`-72` launches), folded TP2 `all_reduce + residual + rmsnorm + Hadamard i8 quant` (`add` ops `146 → 3`), hoisted `shared_one` (`69 → 1`). Lifted decode **`32.03 → 35.85 tok/s`**. |
| **`P3-3`** | [`ec58f84b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/ec58f84b) | [`core/engine_bringup.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/engine_bringup.cpp), [`arch/bailing_hybrid/bailing_hybrid.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/bailing_hybrid/bailing_hybrid.cpp) | **`32`-Token Decode Arena Probe & `shrink_decomp`:** Cut decode arena `739.02 → 138.94 MiB/card`, lending `7.03 GiB` (`1,862` slots/card) + `2.79 GiB` KV (`740` slots/card) → `5,365` decode slots/card. |
| **`P3-4`** | [`2e697683`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/2e697683) | [`libr4d/r4d_kda.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_kda.hip), [`libr4d/r4d_gemm_i8a8.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_gemm_i8a8.hip), [`libr4d/r4d_rows.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_rows.cpp), [`libr4d/r4d_shapes.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_shapes.cpp), [`libr4d/r4d_plugin.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_plugin.h), [`libr4d/CMakeLists.txt`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/CMakeLists.txt) | **Native RDNA4 KDA Kernel & Multi-Output IQ8R GEMM (`gemm_iq8r_multi_m16`):** Promoted all `126` `kda_update` bands out of `libgeneric` with non-temporal state loads/stores (preserving `64 MiB` MALL) and fused `op_qfg` / `op_qb` (`-136` GEMM launches/pass; total decode dispatches `~2,191 → 1,762`). |
| **`P3-5`** | [`1ead013b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/1ead013b) | [`libr4d/r4d_mla.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_mla.hip), [`libgeneric/gen_model_kv_rope.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libgeneric/gen_model_kv_rope.hip) | **Zero-Spill LDS `r4d_mla.hip` & `128`-Bit Coalesced `i8` Page Path:** Cut `attend_paged_tile<false, int8_t>` from `256` VGPRs / `116 B` spill → **`146` VGPRs / `0 B` spills** via `16 KiB` LDS `keys_t` + `580 × uint4` `9,280 B` coalesced loads → `130.1K` decode **`0.75 → 8.29 tok/s` (`11.05×`)**. |
| **`P3-6`** | [`1ead013b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/1ead013b), [`bbb4c8ef`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/bbb4c8ef) | [`docs/benchmarks-v3.0.0.md`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v3.0.0.md) | **Unclamped `8,192`-Token Prefill + `tp-wire: wht6` + Byte-0 Nonce Harness:** `checkpoint-interval: 8192` + `wht6` (`exact_rows = 15`: decode bit-exact `bf16`, prefill `2.67×` compressed) lifted `0%`-cached cold prefill `1.9×–2.45×`. |
| **`P3-7`** | [`1ead013b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/1ead013b), [`9146052f`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/9146052f) | [`libquant/lq_tcq_gpu.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libquant/lq_tcq_gpu.hip), [`libquant/lq_ggml_gpu.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libquant/lq_ggml_gpu.hip), [`libr4d/r4d_gemm_iqr.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_gemm_iqr.hip), [`libr4d/r4d_gemm_mxfp4a8_tiled.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_gemm_mxfp4a8_tiled.hip), [`libr4d/r4d_gemm_w4a8_prefill.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_gemm_w4a8_prefill.hip) | **Upstream Radiance `v2.7–v2.9` GPU Ports:** `hip_submit_mu()` serialization (ROCm 7 multi-GPU trellis deadlock fix), `r4d_gemm_iqr.hip` `chain` flag fix, and 64-bit `size_t` byte offsets. |
| **`P3-8`** | [`9146052f`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/9146052f), [`e65d7cd7`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/e65d7cd7) | [`crates/rad-tools/src/rad_schemas.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-tools/src/rad_schemas.rs), [`tools/rad_schemas.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/tools/rad_schemas.cpp), [`crates/rad-sched/src/suffix.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-sched/src/suffix.rs), [`core/server/adapters.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/server/adapters.h), [`core/runtime/issue.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/runtime/issue.cpp), [`scripts/bench_verbosity_iq.py`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/scripts/bench_verbosity_iq.py), [`scripts/expert_stats_report.py`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/scripts/expert_stats_report.py) | **Rust `rad-schemas` Port, Multi-Threaded Host Caches & Python Concurrency:** Ported `rad_schemas` to Rust (keeping `dlopen` handles open until exit), added `DigitVocabTable` + stride-1 progression (`RADIANCE_SAM_PROGRESSION=1`), parallel `TokenizerBridge::prewarm_token_caches()`, `t.pend` back-dedup, and keep-alive/MT Python benchmarks. |

---

### `v2.1.0`: Lossless Per-Row Scaled `i8` MLA KV & Tile Vectorization (`P2.1-1`–`P2.1-3`) ([`compare v2.0.0...v2.1.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v2.0.0...v2.1.0) · [`b82222e7`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/b82222e7) · [`a6ddcfb7`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/a6ddcfb7) · [`Benchmarks`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v2.1.0.md))

- **`P2.1-1` Lossless per-row scaled `i8` MLA KV cache (`kv-cache-dtype: i8`):** Added `r4d_rad_mla_attn_paged_i8kv`, `r4d_rad_mla_attn_paged_tile_i8kv`, and `r4d_rad_mla_expand_paged_i8kv` ([`libr4d/r4d_mla.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_mla.hip), [`kernelcommon/rad_gpu_shapes.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/kernelcommon/rad_gpu_shapes.h), [`libref/ref_mla.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libref/ref_mla.cpp), [`libref/ref_shapes.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libref/ref_shapes.cpp), [`arch/bailing_hybrid/bailing_hybrid.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/bailing_hybrid/bailing_hybrid.cpp)). Cut 524K-token KV pool `6.13 → 3.34 GiB/card` (`5.66 KiB/tok`), raised permanent slab `2,007 → 2,768` slots, and restored `10/10` IQ where unscaled `fp8` KV failed `linux_cmd`.
- **`P2.1-2` Coalesced 32-bit `i8` tile loads ([`libr4d/r4d_mla.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_mla.hip)):** Replaced scalar byte loads with 4-byte aligned `uint32_t` loads + `bf16x2_rne` packing (`130.1K` decode `0.75 → 1.31 tok/s`, cold prefill `+49%`).
- **`P2.1-3` R9700 runtime ENVs baked into [`Dockerfile`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/Dockerfile):** `GPU_MAX_HW_QUEUES=1`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, `RADIANCE_KFD_PREFLIGHT=1`.

### `v2.0.0`: `IQ8R` KDA, Layer-72 MTP Pinning & Verbosity Controls (`P2.0-1`–`P2.0-6`) ([`compare v1.1.0...v2.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v1.1.0...v2.0.0) · [`abadf377`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/abadf377) · [`4b7a3301`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/4b7a3301) · [`12242da3`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/12242da3) · [`Benchmarks`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v2.0.0.md))

- **`P2.0-1` `IQ8R` KDA projections ([`data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe)):** Cut per-card static weights `14.22 → 8.36 GiB` and lifted resident routed experts `~450 → 2,007` slots/card.
- **`P2.0-2` MTP Layer-72 VRAM pinning ([`core/place/planner.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/place/planner.cpp)):** Ranked `blk.72.*` ahead of trunk experts (refined in `v3.2.0` to `--draft-expert-placement balanced`).
- **`P2.0-3` Reasoning budget & soft-close verbosity control ([`crates/rad-server/src/oai.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-server/src/oai.rs), [`core/sample/sampler.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/sample/sampler.cpp), [`crates/rad-sample/src/sampler.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-sample/src/sampler.rs)):** Mapped `reasoning_effort` (`1024/2048/4096/8192`) + `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`, cutting chatter `-41.9%` and lifting IQ `9/10 → 10/10`.
- **`P2.0-4` Opt-in FP8 E4M3 MLA KV & `f16` KDA state ([`abi/rad_op_schemas.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/abi/rad_op_schemas.h), [`docs/OPS.md`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/OPS.md)):** Kept opt-in (`kv-cache-dtype: i8` default).
- **`P2.0-5` TP2 weight prefetch beside all-reduce ([`arch/bailing_hybrid/bailing_hybrid.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/arch/bailing_hybrid/bailing_hybrid.cpp)):** Concurrent `8 MiB` weight prefetch alongside TP2 reductions.
- **`P2.0-6` `--profile-ops` audit:** Established `v2.0.0` decode share (`moe_gemm_q` `89.91%`, `gemm_nt_q` `3.68%`, `kda_update` `1.61%`, `all_reduce` `1.21%`, `logits_gemm` `0.49%`).

### `v1.1.0`: Unclosed-`<think>` JSON Recovery & 4096-Token Prefill (`P1.1-1`–`P1.1-3`) ([`compare v1.0.0...v1.1.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v1.0.0...v1.1.0) · [`de7c6ce5`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/de7c6ce5) · [`3639ce5b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/3639ce5b) · [`Benchmarks`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v1.1.0.md))

- **`P1.1-1` Unclosed-`<think>` standalone JSON recovery ([`crates/rad-text/src/chatparse.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-text/src/chatparse.rs)):** `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1` promotes balanced `{...}` JSON objects stranded inside unclosed `<think>` to `content`, flipping `password-recovery` `agent_timeout → PASS`.
- **`P1.1-2` Unblocked `4096`-token prefill chunks:** Raised `checkpoint-interval` `2048 → 4096`, boosting cold prefill `+32–45%` vs `v1.0.0`.
- **`P1.1-3` Agent turn timeout guard:** Lowered `thinking-token-budget` `24576 → 4096` to keep multi-turn agent calls inside HTTP client ceilings.

### `v1.0.0`: Ling-3.2 Enablement, `gfx1201` Kernels & Wave C Rust Ports (`P1.0-1`–`P1.0-4`) ([`11611449`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/11611449) · [`d9b94879`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/d9b94879) · [`Benchmarks`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v1.0.0.md))

- **`P1.0-1` `bailing_moe_v3_vl` multimodal & MTP enablement:** Enabled `OpenUncensored/Ling-3.2-flash-Uncensored` (`72` trunk + Layer-72 `GlmMtp` + `qwen3_moe_vit` PNG/SVG vision) with [`ling-3.2-flash-iq8r-w4nl64.recipe`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/data/recipes/ling-3.2-flash-iq8r-w4nl64.recipe) and [`ling-3.2-flash-iq8r-iqr-v4.recipe`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/data/recipes/ling-3.2-flash-iq8r-iqr-v4.recipe).
- **`P1.0-2` Core runtime & upstream `v2.7–v2.9` fixes:** 44-thread NUMA-0 pinned pool copy ([`core/device/aql.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/core/device/aql.cpp), [`crates/rad-io/src/table_copy.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-io/src/table_copy.rs)), `mover`/`stage`/`ckpt_store`/`paging`/`hostarena`/`kvtier` livelock fixes, and [`crates/rad-place/src/heat.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-place/src/heat.rs) `find_next_cold`.
- **`P1.0-3` RDNA 4 (`gfx1201`) HIP kernels (`libr4d`):** Zero-spill `expand_kv_wmma` / `expand_rows_wmma`, `amdgpu_waves_per_eu(8, 16)` on `attend`/`merge` ([`libr4d/r4d_mla.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_mla.hip)), and `NARROW_TOK` (`32` VGPRs, `0` spills) in [`libr4d/r4d_fused_quant.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/libr4d/r4d_fused_quant.hip).
- **`P1.0-4` Wave C Rust scheduler, sampler & parser ports:** `StepCost` `RADIANCE_SPEC_RECOVERY_V2=1` + `RADIANCE_SPEC_QUAD_PRIOR=1` ([`crates/rad-sched/src/step_cost.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-sched/src/step_cost.rs)), `SuffixGate` V2 ([`crates/rad-sched/src/suffix.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-sched/src/suffix.rs)), Ling-3 `<tool_call>` `split_thinking_fallback` ([`crates/rad-text/src/chatparse.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-text/src/chatparse.rs)), and `ThinkFreezeParams` + `RADIANCE_DRY_GEN_ONLY=1` + `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1` ([`crates/rad-sample/src/sampler.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/crates/rad-sample/src/sampler.rs)).

### Empirically Rejected Experiments

| Experiment | Measured Outcome | Decision |
|---|---|---|
| 5-bit `ud-iq5kda-w4nl64.rad` (`v3.2.0`) | Saved `-2.26 GiB/card` (`38.18` med / `41.41` peak, `10/10` GPU-only) but dropped `linux_cmd` to `--plain` (`9/10`) under `RADIANCE_CPU_TAIL=1` | **Upgraded to `ud-iq6kda-w4nl64.rad`** (`0` 5-bit tensors, **`10/10` IQ on `CPU-TAIL=1`**, `60.05%` MTP accept) |
| `RADIANCE_MOE_NT_LOAD=1` (`v2.0.0`) | Halved decode (`5.59` vs `10.69 tok/s`) by bypassing `64 MiB` MALL on active VRAM experts | **Rejected** (kept `0`; temporal `RT` loads retained) |
| `kv-cache-dtype: fp8` default (`v2.0.0`) | Failed `linux_cmd` IQ task (`9/10` vs `10/10` scaled `i8`) | **Kept opt-in only** (default `kv-cache-dtype: i8`) |
| `max-num-batched-tokens: 16384` (`v3.0.0`) | Exceeded `LingMla::kScratchRows=8192`, disabling decompressed MLA prefill (`394.7` vs `659.2 tok/s`) | **Rejected** (kept `8192` + `checkpoint-interval: 8192`) |
| `num-speculative-tokens: 4` / `5` (`v2.1.0`) | `9.42` / `9.66 tok/s` vs `10.36 tok/s` at depth `3` (extra serial MTP passes) | **Kept `num-speculative-tokens: 3`** (`draft-window: adaptive`) |
| Padding `HostArena::slot_bytes_` to `64 B` (`v3.2.0`) | Ling-3.2 slots are already `64 B`-aligned; mutating breaks `ckpt_store_test` & `TierExec` invariants | **Rejected** before editing |

---

## Hardware Cache-Hierarchy Map & Op/ELF Verification

| Memory / Compute Tier | Capacity / Bandwidth | `v3.2.0` Measured State |
|---|---|---|
| **RDNA 4 VGPR / Scratch** | `256` VGPRs / Wave32 | **`0 B` scratch spills** across all `26` `r4d_kda.hip.o` kernels (`<= 121` VGPRs), `r4d_mla.hip.o` (`attend_paged_matrix_i8<NT>` `144` VGPRs), and `cputail.hip.o` (`ct_merge_k` `256 → 181` VGPRs, `13 → 0` spills) |
| **RDNA 4 LDS** | `64 KiB` / CU | `56.9 KiB` in `attend_paged_matrix_i8<NT>`, `12.9 KiB` in `ct_merge_k` (down from `53.8 KiB`), `0 B` in `r4d_kda.hip` |
| **RDNA 4 MALL (L3)** | `64 MiB` / card | Preserved for VRAM-resident MoE weights via non-temporal KDA state loads/stores + fused `gdn_gated_rmsnorm_had_quant_i8g` (eliminating `63` `[T, 4096]` BF16 round-trips/step) |
| **GDDR6 VRAM** | `31.86 GiB` / card | **`6.78 GiB`** static (`ud-iq6kda`) + `3.34 GiB` `i8` KV (`524,352` tok, `2.79 GiB` lent) + `138.94 MiB` `32`-tok decode arena (`6.99 GiB` lent) + `queue-reserve: 1` (`41 MiB`) + `balanced` `L72` (`49` slots) → **`5,671` trunk / `5,720` total decode expert slots/card** (`127.43 MiB` unclaimed) |
| **Socket-0 PCIe 3.0 x16** | `~12.4 GB/s` / card | Bypassed during decode (`CPU-TAIL`); prefill streams fewer experts via `3,128` permanent slab slots + `2.67×` `wht6` TP2 all-reduce → **`741–769 tok/s`** flat through `130.1K` |
| **Dual-NUMA DDR4** | `754.5 GiB` (`12` ch) | `2 MiB` THP + `32 GiB` KFD lock + `22` AVX-512BW 4-row-blocked workers/rank (`8.22` misses/layer, `517/556 us/layer`, `0` merge timeouts, `rel l2 = 9.736e-05`) |
| **Verification Gates** | Automated CI/GPU | **`252+`** Docker CTests, **`235/235`** Rust tests (`-D warnings`), **`0`** `audit_cpu_isa.py` violations, **`0`** `r4d_selftest` failures, **`9/9`** GPU checks, **`10/10`** IQ (`CPU-TAIL=1`), **`12/12`** NIAH (`130.1K`), **`0`** agentic GPU stalls |

---

## Quickstart: Download Weights, Docker, `radiance.yaml` & Build from Source

### 1. Download & Reassemble Pre-Converted Weights (Hugging Face)

Pull [`Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA) (`ud-iq6kda-w4nl64.rad` split parts, `radiance.yaml`, `ling32-expert-profile.json`, recipe, and SHA-256 checksums):

```bash
hf download Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA \
  --local-dir /path/to/Ling-3.2-flash-Uncensored-rad

cd /path/to/Ling-3.2-flash-Uncensored-rad
sha256sum -c SHA256SUMS.parts
cat ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad.part-* > ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad
sha256sum -c SHA256SUMS
rm -f ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad.part-*
```

### 2. Docker Quickstart (`v3.2.0`)

```bash
docker pull ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v3.2.0

docker run -d --name ling32-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -p 8000:8000 \
  -v /path/to/Ling-3.2-flash-Uncensored-rad:/models \
  ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v3.2.0 \
  --config /models/radiance.yaml
```

### 3. Recommended `/models/radiance.yaml` (`v3.2.0`)

```yaml
server:
  host: 0.0.0.0
  port: 8000
  max-body-mib: 512
cards: [0, 1]
memory:
  gpu-headroom-mib: 128
  pinned-numa-node: 0
  queue-reserve: 1
models:
  ling-3.2-flash-uncensored:
    model: /models/ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad
    tp: 2
    tp-wire: wht6
    thinking-token-budget: 4096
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
    draft-expert-placement: balanced
    expert-profile: /models/ling32-expert-profile.json
    prefix-cache-mib: 12288
    checkpoint-slots: 64
    checkpoint-interval: 8192
    prefill-tail-snapshot: on
    prefix-resume: nearest
    prefix-cache-save: /models/pcache-ling32-udiq6kda.bin
    num-speculative-tokens: 3
    draft-window: adaptive
    draft-coupling: off
```

### 4. Built-in Image `ENV` Defaults ([`Dockerfile`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/Dockerfile))

| Variable | Default | Role |
|---|---|---|
| `GPU_MAX_ALLOC_PERCENT` / `GPU_MAX_HEAP_SIZE` / `GPU_MAX_HW_QUEUES` | `100` / `100` / `1` | Allow full `31.86 GiB` slab allocations & single-queue deterministic AQL dispatch on R9700 |
| `RADIANCE_DUAL_NUMA_POOL` / `RADIANCE_PLE_NUMA_THP` | `1` / `1` | Dual-NUMA host pool + `2 MiB` THP + adaptive `32 GiB` KFD lock |
| `RADIANCE_CPU_TAIL` / `RADIANCE_CPU_TAIL_THREADS` | `1` / `22` | Dual-NUMA Skylake-SP `AVX-512BW` 4-row-blocked `w4nl64`/`i8` routed-expert tail |
| `RADIANCE_HOST_WAIT_SPIN_US` / `RADIANCE_KFD_PREFLIGHT` | `150` / `1` | `cwsr_enable=0` low-latency spin drain & KFD preflight guard |
| `RADIANCE_SPEC_RECOVERY_V2` / `RADIANCE_SPEC_QUAD_PRIOR` / `RADIANCE_ADAPTIVE_COST_RESCALE` | `1` / `1` / `1` | Fast speculative step-cost calibration & quadratic draft prior |
| `RADIANCE_SUFFIX_GATE_V2` / `RADIANCE_SAM_PROGRESSION` | `1` / `1` | Adaptive suffix preemption gate + stride-1 `DigitVocabTable` progression |
| `RADIANCE_DRY_GEN_ONLY` / `RADIANCE_DRY_RESET_ON_THINK_CLOSE` / `RADIANCE_DRY_SKIP_CONSTRAINED` / `RADIANCE_DRY_SKIP_THINK` | `1` / `1` / `1` / `1` | DRY isolation + Hermes path-elision & `<think>` register-counting guards |
| `RADIANCE_THINK_FREEZE_BREAKER` / `RADIANCE_THINK_SOFT_CLOSE_FRAC` / `RADIANCE_RECOVER_UNCLOSED_THINK_JSON` | `1` / `0.75` / `1` | Thinking loop breaker, clean `<think>` soft-close & stranded JSON recovery |

### 5. Building from Source

```bash
bash docker/build.sh -t 'gfx1201;gfx12-generic;gfx11-generic;gfx1151' -j 32 -J 8 -B 6
```

See [`docs/GUIDE.md`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/GUIDE.md), [`docs/DOCKER.md`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/DOCKER.md), [`docs/benchmarks-v3.2.0.md`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/benchmarks-v3.2.0.md), [`docs/pass4-pass5-holistic-retrospective-v3.2.md`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/pass4-pass5-holistic-retrospective-v3.2.md), and [`CHANGELOG.md`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/CHANGELOG.md).

---

## Credits

### Upstream Engine, Kernels & Copied / Adapted Code
- **Yoshi Exeler / StillDeadcode** — Upstream [**`StillDeadcode/radiance`**](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0; core C++/Rust/AQL inference engine, `.rad` container format, `bailing_hybrid` architecture plugin, `libr4d`/`libgeneric`/`libref`/`libquant`, `CPU-TAIL` framework, and `v2.6.0–v2.9` upstream fixes) and [**`StillDeadcode/affinity`**](https://codeberg.org/StillDeadcode/affinity) (MIT; foundational dual-R9700 optimization insights).
- **`drwolfen/deepseek-v4.1-flash-r9700-affinity`** ([GitHub](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity)) — Source of compatible Wave C & Pass 1–5 ports (`StepCost` `SPEC_RECOVERY_V2`/`SPEC_QUAD_PRIOR`, `SuffixGate` V2, `SAM_PROGRESSION`, `ThinkFreezeParams`, `DRY_GEN_ONLY`, `DRY_RESET_ON_THINK_CLOSE`, `RADIANCE_THINK_SOFT_CLOSE_FRAC`, `RADIANCE_RECOVER_UNCLOSED_THINK_JSON`, `32`-token decode arena lending, Dual-NUMA `2 MiB` THP + KFD lock budgeting, and `RenderTokenCache` / `TokenizerBridge` prewarming).
- **`drwolfen/qwen3.8-flash-next-r9700-radiance` & `drwolfen/qwen4-35b-a3b-r9700-radiance`** — Shared `gfx1201` RDNA 4 Rust/HIP toolchain, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, and `audit_cpu_isa.py` portable-host verification gates.
- **Unsloth AI** ([`unslothai/unsloth`](https://github.com/unslothai/unsloth)) — Inspiration for Dynamic 2.0 layer-sensitivity quantization tiering (`data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe`: protecting early dense stem, shared experts, MLA, routers, and `lm_head` while compressing mid-layer KDA).
- **`ik_llama.cpp` (Iwan Kawrakow)** ([`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp), MIT) — Nonlinear 4-bit quantization (`w4nl64`) & trellis quantization concepts.
- **`llama.cpp` / `ggml`** ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), MIT) — GGUF/tokenizer compatibility, OpenAI-compatible sampling, and DRY repetition-penalty mechanics.
- **Lucebox AI** ([`Luce-Org/lucebox`](https://github.com/Luce-Org/lucebox)) — `amdkfd` sysfs topology/BDF preflight (`RADIANCE_KFD_PREFLIGHT`), `cwsr_enable=0` host-spin drain discipline, and memory lock safety bounds.
- **`machddev/radiance-r9700-qwen4`** ([GitHub](https://github.com/machddev/radiance-r9700-qwen4)) — Walsh-Hadamard 6-bit TP=2 AllReduce (`tp-wire: wht6`) validation on dual R9700.
- **Paiton vLLM Plugin** ([`Eliovp-BV/paiton-vllm-plugin`](https://github.com/Eliovp-BV/paiton-vllm-plugin)) — Inspiration for precomputed `O(1)` token rendering caches on the SSE hot path.
- **SuffixDecoding** (Oliaro et al., [`arXiv:2411.04975`](https://arxiv.org/abs/2411.04975)) — Suffix Automaton speculative drafting and frequency-scored continuation gating (`crates/rad-sched/src/suffix.rs`).
- **Strata** ([`Niko1221/Strata`](https://github.com/Niko1221/Strata)), **SGLang**, and **vLLM** — Cross-engine RDNA 4 / MoE / hybrid linear-attention design references audited in [`docs/related-engines-audit.md`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/docs/related-engines-audit.md).

### Models, Benchmarks, Hardware & Engineering
- **Ant Group / inclusionAI Ling Team** — For the open-weights **[`inclusionAI/Ling-3.2-flash`](https://huggingface.co/inclusionAI/Ling-3.2-flash)** (`bailing_moe_v3_vl`) hybrid KDA+MLA+ViT+MTP model architecture.
- **OpenUncensored** — For publishing **[`OpenUncensored/Ling-3.2-flash-Uncensored`](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored)** FP8 weights.
- **Terminal-Bench** ([`terminal-bench-core==0.1.1`](https://www.tbench.ai/)) — End-to-end 13-task agentic coding & systems benchmark suite (`terminus-2`).
- **AMD ROCm / RDNA 4 (`gfx1201`)** — Open-source HIP / LLVM / AQL compiler and runtime stack powering dual Radeon AI PRO R9700 cards.
- Holistic optimization, kernel engineering, benchmarking, and documentation across `v1.0.0–v3.2.0` were executed with Antigravity & Gemini.
