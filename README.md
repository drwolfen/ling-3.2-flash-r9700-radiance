# ling-3.2-flash-r9700-radiance

[![Release](https://img.shields.io/badge/release-v3.6.0-brightgreen.svg)](CHANGELOG.md#v360---2026-12-29)
[![Verified GPU](https://img.shields.io/badge/verified%20GPU-v3.6.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.6.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Ling--3.2--Flash--UD--IQ6KDA-yellow.svg)](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA)
[![Docker](https://img.shields.io/badge/ghcr.io-ling--3.2--flash--r9700--radiance:v3.6.0-blue.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/LICENSE)

> [!IMPORTANT]
> **`v3.6.0` (Branch `feat/v3.6.0-ling33-backports`, [`99973b8c`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/99973b8c), [`cb65f942`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/cb65f942), [`86b98361`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/86b98361), `.dockerignore` [`6b4649e5`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/6b4649e5) — Track-4 Dual-R9700 GPU Verified):**
> - **Ling-3.3 / Cross-Engine Backports (`P3.6-1`):** Adds proportional thinking cap `RADIANCE_THINK_MAX_FRAC=0.75` (`effective_thinking_budget` reserving reply room when `max_tokens >= 128`) + `think_frozen` draft-window walk, `allow_trigger` lazy grammar trigger deferral inside `<think>`, `GbnfProgram::kMaxMasks=4096`, O(1) LRU `SchemaCache` (`kMaxEntries=256`, `64 MiB`), `!staging_` guard on `Ctx::ct_on()`, generalized scoped SHA-256 `VisionCache` (`RAD_HAVE_VISION_DIGEST=1` with FIPS 180-4 fallback) + `YUVJ*` mapping + `DecodeCache` (`RADIANCE_MEDIA_DECODE_CACHE=1`), `M-RoPE CSA T<=512` & `[3, T]` `s.h_rope` stride fix ([`86b98361`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/86b98361)), and `Dockerfile` updates (`RADIANCE_ARENA_MIN_LEVEL=32`, `RADIANCE_MLA_PAGED_MR=1`, `CPU_TAIL_BALANCE=1` / `GPU_SHARE=1` / `GPU_MIN_HOST=5`).
> - **Offline & Host Test Suite:** `vision_cache_test` **`8/8`**, `sample_test` **`134/134`**, `server_test` **`221/221`**, `gbnf_test` **`34/34`**, `bailing_hybrid_arch_test` **`21/21` (`11,840` checks in `23.60 s`)**, `hostbench_test_perf` **`1/1` (`2.42 s`)**, `mm_test`, `nemotron35_test`, `runtime_test`, and **`244/244`** Rust tests passed.
> - **Track-4 Live Dual-R9700 GPU Verified (`v3.6.0`):** Boot `71.3 s` (`30.09 GiB`/card, `3,167` slab / `35,365` pinned slots, `524,400` KV tok; starts cold when migrating pcache from `MR=0` to `MR=1`), `c=1` median **`42.73 tok/s`** (`43.57` pk), **`c=2` agg `58.08 tok/s` (`+25.3%` vs `v3.5.0` `46.34`, `65.26 tok/s` sum stream)**, `30.6K` cold prefill **`2,038.8 tok/s` (`0.682 s` warm, needle PASS)**, Vision `1.64 / 1.62 s` (`I vision cache reused 2 image(s), 3933904 bytes retained`, **`0` `swscaler`**), `THINK_MAX_FRAC=0.75` (`136/256` tok, `410` content chars), and `KFD=0`.

> [!NOTE]
> **Verified GPU Baseline `v3.5.0` ([`77656230`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/77656230)) — Coupled `GlmMtp` (`64.06%` Accept), `4096`-Row `CPU-TAIL` (`2.0×` @ `3.2K`), `91.67 s` Agentic Wall, Atomic Prefix Cache, `-30.9%` IQ Chatter & `66–72 s` Boot (Zero Further Quantization):**
> - **Coupled `GlmMtp` + Adaptive Depth (`lag=0`) + Hybrid Suffix:** Opt-in `draft-coupling: "on"` over `f32` TP-sharded `row_topk` + `mtp_couple_propose` lifted **MTP acceptance `51.72% → 64.06%` (`+12.34 pp`)**, sampled `c=1` **`46.38 tok/s`** (`10.8%` spread), agentic wall **`112.30 → 91.67 s` (`-18.4%`)**, warm agentic TTFT **`7.66 → 3.96 s` (`1.94×`)**, and Vision PNG/SVG **`1.34 / 1.91 s`**.
> - **`4096`-Row `CPU-TAIL` Prefill Split (`PM=16`, `PREFILL_MAX=4096`) & `RB=0` Spill Fix:** Raised `kCtMaxRows 2048 → 4096` / `kCtMaxPostSlots 16384 → 32768` (`0` spills, `12.4 KiB` LDS), boosting **`1.1K` `505.8 tok/s` (`2.62×`)**, **`1.7K` `638.1` (`2.25×`)**, **`3.2K` `851.0` (`2.0×` vs `4.2K`)**, **`33.9K` `1,943.8` (`+17.0%`)**, **`67.7K` `1,793.3` (`+8.0%`)**, **`130.1K` `1,514.5` (`+2.7%`)**.
> - **Atomic Prefix Cache, `prefault()` Fix & VRAM Reclaim:** Eliminated `481 B` empty-save cache wipe (retains **`9.37 GiB` / `25,617` entries** across zero-request restart with `.bak` fallback); fixed `mmap_lock` convoy (**`97 s → 66–72 s` boot**, pool init `35 s → 10 s`); reclaimed activation arena (**`2,223 → 3,097–3,102` perm slots/card, `5,832` total decode slots**).
> - **Decisiveness & Anti-Chatter (`sc=0.65`, `hes=3@384`, `ps=1`):** Kept **`10/10` IQ** with **`-30.9%` fewer tokens (`4,369 → 3,018`, `math_modular ok=True`)** and cut decisiveness reasoning **`-50% to -59%`** / wall **`-27% to -45%`** (`high_b4096_pp0`: `5/8 → 7/8`, hesitations `43 → 5`).
> - **100% Quality & Audit Gates:** **`253/253`** CTests (zero `TEST_EXCLUDE`), `cargo test -D warnings`, `llvm-check.sh`, `0` ISA violations, **`0` new/increased VGPR spills (`13` reduced in `libr4d.so`)**, **`9/9`** GPU checks, **`3/3 + 3/3`** Hermes stress, **`12/12`** NIAH, **`0`** merge timeouts (`870,263` layers), **`0`** DMA fallbacks.

A production inference engine for serving **[OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored)** (`bailing_moe_v3_vl`: `73` layers [`63` KDA linear + `9` trunk MLA + `1` Layer-72 `GlmMtp` MLA; `4` dense + `69` MoE], `512` routed + `1` shared expert, native `qwen3_moe_vit` PNG/SVG vision) on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 × 31.86 GiB` VRAM, `64 MiB` MALL/card, `235 W / -70 mV`, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `750 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512F/BW, no VNNI/BF16)**.

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0` base + `v2.7–v2.12` upstream ports & `qwen38-radiance v3.0.0` Rust/`gfx1201` stack) and hardened with compatible ports from [`drwolfen/deepseek-v4.1-flash-r9700-affinity`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity) (`v1.0.0–v6.16.0`) and eleven optimization passes (`v1.0.0` → `v1.1.0` → `v2.0.0` → `v2.1.0` → `v3.0.0` → `v3.2.0` → `v3.3.0` → `v3.4.0` → `v3.5.0` → **`v3.6.0`**).

---

### Model Weights, Releases, Tags & Documentation Links

- **Pre-Converted `RAD2` Model Weights (Hugging Face):** [**`Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA`**](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA) (`ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad`, `281.99 GiB` weights / `282.28 GiB` file across `8` split parts + `SHA256SUMS` + `radiance.yaml` + `ling32-expert-profile.json`, built via [`data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe); `v3.0.0` fallback [`ling-3.2-flash-iq8rkda-w4nl64.recipe`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.2.0/data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe) remains fully compatible)
- **Uncensored Source Checkpoint:** [huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) (base architecture: [inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash))
- **Container Registry (GHCR):** [`ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance) — tags: `:v3.6.0` (`:latest`) · `:v3.5.0` · `:v3.4.0` · `:v3.3.0` · `:v3.2.0` · `:v3.0.0` · `:v2.1.0` · `:v2.0.0` · `:v1.1.0` · `:v1.0.0`
- **Documentation & Releases:** [**`CHANGELOG.md`**](CHANGELOG.md) | **Releases & Git Tags:** [**`v3.6.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.6.0) *(Latest Verified GPU, [`86b98361`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/86b98361), [`CHANGELOG`](CHANGELOG.md#v360---2026-12-29))* · [**`v3.5.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.5.0) ([`77656230`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/77656230), [`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.4.0...v3.5.0)) · [**`v3.4.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.4.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.3.0...v3.4.0)) · [**`v3.3.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.3.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.2.0...v3.3.0)) · [**`v3.2.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.2.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.0.0...v3.2.0)) · [**`v3.0.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.0.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v2.1.0...v3.0.0)) · [**`v2.1.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.1.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v2.0.0...v2.1.0)) · [**`v2.0.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.0.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v1.1.0...v2.0.0)) · [**`v1.1.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.1.0) ([`compare`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v1.0.0...v1.1.0)) · [**`v1.0.0`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.0.0)
- **Benchmark, Retrospective & Audit Reports:** [**`v3.5.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v3.5.0.md) · [**`Pass 10 & 11 Retrospective`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/pass10-pass11-retrospective-v3.5.md) · [**`v3.4.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v3.4.0.md) · [**`Pass 8 & 9 Retrospective`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/pass8-pass9-retrospective-v3.4.md) · [**`v3.3.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v3.3.0.md) · [**`Pass 6 & 7 Retrospective`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/pass6-pass7-retrospective-v3.3.md) · [**`v3.2.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v3.2.0.md) · [**`Pass 4 & 5 Holistic Retrospective`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/pass4-pass5-holistic-retrospective-v3.2.md) · [**`v3.0.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v3.0.0.md) · [**`Pass 3 Holistic Retrospective`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/pass3-holistic-retrospective-v3.md) · [**`v2.1.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v2.1.0.md) · [**`Pass 2 Retrospective (v2)`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/pass2-retrospective-v2.md) · [**`v2.0.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v2.0.0.md) · [**`v1.1.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v1.1.0.md) · [**`Pass 2 Retrospective (v1)`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/pass2-retrospective.md) · [**`v1.0.0 Benchmarks`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v1.0.0.md) · [**`rc1 Baseline`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-baseline-rc1.md) · [**`Affinity Patch Audit`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/affinity-patch-audit.md) · [**`Related Engines Audit`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/related-engines-audit.md) · [**`Ling-3.2 Spec`**](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/ling32-spec/SPEC.md)

---

## Table of Contents

1. [Measured Performance Progression (`rc1` → `v3.6.0`)](#measured-performance-progression-rc1--v360)
   - [Chart 1: Decode Throughput Progression (`v1.1.0` → `v3.5.0`)](#1-decode-throughput-progression-v110--v350--higher-is-better-)
   - [Chart 2: True 0%-Cached Cold Prefill & Prefix-Cache Scaling](#2-true-0-cached-cold-prefill--prefix-cache-scaling--higher-is-better-)
   - [Chart 3: `130K+` Long-Context Decode & Warm TTFT History](#3-130k-long-context-decode--warm-ttft-history-v210--v350)
   - [Chart 4: 10-Task Verbosity & Intelligence Benchmark History](#4-10-task-verbosity--intelligence-benchmark-history-v110--v350)
   - [Chart 5: Terminal-Bench Core 0.1.1 (13 Tasks) Comparison](#5-terminal-bench-core-011-13-tasks-comparison)
   - [Master Release Progression Table](#master-release-progression-table)
2. [Complete Patch Catalog (v1.0.0 -> v3.6.0)](#complete-patch-catalog-v100---v360)
   - [`v3.6.0`: Ling-3.3 Backports, Grammar/SchemaCache, SHA-256 `VisionCache` & `Dockerfile` Defaults (`P3.6-1`)](#v360-ling-33-backports-grammarschemacache-sha-256-visioncache--dockerfile-defaults-p36-1)
   - [`v3.5.0`: Pass 10 & Pass 11 — Coupled `GlmMtp`, `4096`-Row `CPU-TAIL`, Atomic Prefix Cache, `prefault()` Fix & Decisiveness (`P3.5-1`–`P3.5-5`)](#v350-pass-10--pass-11--coupled-glmmtp-4096-row-cpu-tail-atomic-prefix-cache-prefault-fix--decisiveness-p35-1p35-5)
   - [`v3.4.0`: Pass 8 & Pass 9 Gap-Closure — Shared-Expert Overlap, Sharded MTP, Wave32 Router, `CPU-TAIL` Auto Fused A+B & Zero-Fallback DMA (`P3.4-1`–`P3.4-4`)](#v340-pass-8--pass-9-gap-closure--shared-expert-overlap-sharded-mtp-wave32-router-cpu-tail-auto-fused-ab--zero-fallback-dma-p34-1p34-4)
   - [`v3.3.0`: Gap-Closure — `32K` Tiled Prefill, `CPU-TAIL` `T0`/Phase-C Prefetch, KDA `R=8` Fast-Math & Affinity `v6.16.0` Ports (`P3.3-1`–`P3.3-6`)](#v330-gap-closure--32k-tiled-prefill-cpu-tail-t0phase-c-prefetch-kda-r8-fast-math--affinity-v6160-ports-p33-1p33-6)
   - [`v3.2.0`: Pass 4 & Pass 5 Holistic `gfx1201`, VRAM Residency & Hermes Guards (`P3.2-1`–`P3.2-9`)](#v320-pass-4--pass-5-holistic-gfx1201-vram-residency--hermes-guards-p32-1p32-9)
   - [`v3.0.0`: Holistic R9700, Dual-NUMA AVX-512BW, Native KDA & Zero-Spill MLA (`P3-1`–`P3-8`)](#v300-holistic-r9700-dual-numa-avx-512bw-native-kda--zero-spill-mla-p3-1p3-8)
   - [`v2.1.0`: Lossless Per-Row Scaled `i8` MLA KV & Tile Vectorization (`P2.1-1`–`P2.1-3`)](#v210-lossless-per-row-scaled-i8-mla-kv--tile-vectorization-p21-1p21-3)
   - [`v2.0.0`: `IQ8R` KDA, Layer-72 MTP Pinning & Verbosity Controls (`P2.0-1`–`P2.0-6`)](#v200-iq8r-kda-layer-72-mtp-pinning--verbosity-controls-p20-1p20-6)
   - [`v1.1.0`: Unclosed-`<think>` JSON Recovery & 4096-Token Prefill (`P1.1-1`–`P1.1-3`)](#v110-unclosed-think-json-recovery--4096-token-prefill-p11-1p11-3)
   - [`v1.0.0`: Ling-3.2 Enablement, `gfx1201` Kernels & Wave C Rust Ports (`P1.0-1`–`P1.0-4`)](#v100-ling-32-enablement-gfx1201-kernels--wave-c-rust-ports-p10-1p10-4)
   - [Empirically Rejected Experiments](#empirically-rejected-experiments)
3. [Hardware & Software Requirements (`srv02` Reference & `CpuLevel` Dispatch)](#hardware--software-requirements)
4. [Usage, Docker Run, OpenAI API & Agent Harness / Hermes Switching](#quickstart-download-weights-docker-radianceyaml--build-from-source)
5. [Credits](#credits)

---

## Measured Performance Progression (`rc1` → `v3.6.0`)

> **Reading direction across charts:** Throughput (**`tok/s`**), resident/lent expert slots, and Terminal-Bench pass counts are **higher is better (`↑`)**. Warm TTFT (**`s`**), 10-task completion wall time (**`s`**), and redundant reasoning tokens are **lower is better (`↓`)**. **`v3.6.0`** (`86b98361`) incorporates Track-4 Dual-R9700 GPU verification (`c=1` `42.73`, `c=2` **`58.08 tok/s`**, `30.6K` prefill **`2,038.8 tok/s`**, VisionCache `3.93 MB` reused, `0` `swscaler`, `KFD=0`).

### 1. Decode Throughput Progression (`v1.1.0` → `v3.5.0` — Higher Is Better `↑`)

![Ling-3.2-Flash Decode Throughput Progression](docs/charts/v3_decode_progression.svg)

> Single-stream decode rose from **`8.81 → 10.44 → 36.20 → 36.41 → 35.28 → 36.54 → 46.38 tok/s`** (`temp=1.0` sampled prod; greedy `43.76 tok/s`), `c=2` aggregate reached **`50.81 tok/s`** in `v3.4.0` (`46.34 tok/s` in `v3.5.0`), and live 8-turn Hermes agentic replay completed in **`91.67 s` (`-18.4%` vs `v3.4.0`, warm TTFT `3.96 s`, peak `49.85 tok/s` / W2A `54.50 tok/s` med)** with **`64.06%` MTP acceptance** and **`10/10` IQ**.

### 2. True 0%-Cached Cold Prefill & Prefix-Cache Scaling (Higher Is Better `↑`)

![Ling-3.2-Flash Context Scaling and Prefix Cache](docs/charts/prefill_context_scaling.svg)

> `4096`-row `CPU-TAIL` (`PM=16`, `PREFILL_MAX=4096`) + `RB=0` spill fix lifted true `cold_cached_tokens == 0` prefill to **`505.8 tok/s` (`1.1K`, `2.62×`)**, **`851.0 tok/s` (`3.2K`, `2.0×` vs `4.2K`)**, **`819.1 tok/s` (`8.4K`)**, **`1,672.1 tok/s` (`19.6K`)**, **`1,943.8 tok/s` (`33.9K`, `+17.0%`)**, **`1,793.3 tok/s` (`67.7K`, `+8.0%`)**, and **`1,514.5 tok/s` (`130.1K`)**, with **`12/12` NIAH PASS** and **`0.29–0.37 s` warm TTFT** (`232.2×` vs cold at `130.1K`).

### 3. `130K+` Long-Context Decode & Warm TTFT History (`v2.1.0` → `v3.5.0`)

![130K+ Long-Context Decode and Warm TTFT History](docs/charts/vram_experts_longctx_history.svg)

> Reclaiming activation arena (`7.37 → 4.15 GiB/card`) expanded the permanent VRAM expert slab from **`2,223 → 3,097–3,102` slots/card (`11.72 GiB`, `5,832` total decode slots/card)**. `130K–135K` decode progressed **`0.75 → 8.29 → 11.75 → 20.09 → 23.68 → 26.21 tok/s` (`34.9×` vs `v2.1.0`)**, while `130.1K` warm TTFT dropped **`27.44 → 0.37 s` (`232.2×` vs cold)** and prefix cache (`9.37 GiB` / `25,617` entries) survives zero-request restart.

### 4. 10-Task Verbosity & Intelligence Benchmark History (`v1.1.0` → `v3.5.0`)

![10-Task Verbosity and Intelligence Benchmark History](docs/charts/v2_decode_verbosity.svg)

> `v3.5.0` (`sc=0.65`, `hes=3@384`, `ps=1`) cut total output chatter **`-30.9%` vs `v3.4.0`** (`4,369 → 3,018` tokens, **`-61.0%` vs `v1.1.0`**'s `7,735`) while keeping **`10/10` IQ** (`math_modular ok=True`, **`37.39 tok/s`** overall) and cutting decisiveness reasoning **`-50.1% to -58.9%`** / wall time **`-26.8% to -45.3%`**.

### 5. Terminal-Bench Core 0.1.1 (13 Tasks) Comparison

![Terminal-Bench 13-Task Comparison](docs/charts/tb13_comparison.svg)

> In a single full 13-task `terminus-2` (`1800s` cap) run, `v3.0.0` resolved **`8 / 13` (`61.54%`) in `2h 20m`** (flipping `write-compressor` `FAIL → PASS`, tying `Qwen3.8-Next` `8/13` and beating `DeepSeek-V4.1-Flash-1017` `5/13` by `+23.08 pp`). `v3.5.0` was not re-run on TB13; live 8-turn Hermes agentic replay improved **`112.30 → 91.67 s` wall (`-18.4%`)**, warm TTFT **`7.66 → 3.96 s` (`1.94×`)**, MTP accept **`64.06%`**, with **`0` stalls** and **`0` DMA fallbacks**.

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
| **[`v3.3.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.3.0)** | [`ffab73d2`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/ffab73d2) | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.2.0...v3.3.0) | `5,732` tot (`32K` cfg) | `35.28 / 44.46` *(peak)* | `44.43` (`+51.5%`) | `10/10` (`35.63`, pk `46.05`) | `1,734.0 / 1,529.4` (`2.04–2.33×`) | `20.09 tok/s` (`MR=0`) | `0.29 s` (`294.6×`) | [`v3.3.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/docs/benchmarks-v3.3.0.md) |
| **[`v3.4.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.4.0)** | [`b27cce4a`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/b27cce4a) | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.3.0...v3.4.0) | `5,734` tot (`2,223` perm) | `36.54 / 57.29` *(agent med `47.16`)* | `50.81` (`+14.4%`) | `10/10` (`4,369`, `41.42`) | `1,661.9 / 1,474.5` (`8.4K`: `817.6`) | `23.68 tok/s` (`135.1K`) | `0.38 s` (`8.4K`: `0.30 s`) | [`v3.4.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v3.4.0.md) |
| **[`v3.5.0`](CHANGELOG.md#v350---2026-12-26)** | [`77656230`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/77656230) / [`f5ff3015`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/f5ff3015) | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.4.0...v3.5.0) | **`5,832` tot (`3,097` perm)** | **`46.38` (`t=1.0`) / `49.85`** *(W2A `54.5`)* | `46.34` *(W2A `48.6`)* | **`10/10` (`3,018`, `-31%`)** | **`1,943.8 / 1,514.5`** (`3.2K`: `851`) | **`26.21 tok/s` (`130.1K`)** | **`0.37 s` (`8.4K`: `0.29 s`)** | [`v3.5.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v3.5.0.md) |
| **[`v3.6.0`](CHANGELOG.md#v360---2026-12-29)** *(Track-4 Verified)* | [`86b98361`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/86b98361) | [`diff`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.5.0...v3.6.0) | `3,167` slab (`30.09 GiB`) | **`42.73` / `43.57`** | **`58.08`** (`65.26 sum`) | `THINK_MAX_FRAC=0.75` (`136/256`) | **`2,038.8` @ `30.6K`** (`needle OK`) | `v3.5.0` base (`130K`) | **`0.682 s` @ `30.6K`** (`MR=1`) | [`CHANGELOG`](CHANGELOG.md#v360---2026-12-29) |

*\*Methodology note: Pre-`v3.0.0` `make_haystack` allowed ~50% prefix overlap; `v3.0.0`+ enforces a byte-0 nonce and verifies `cold_cached_tokens == 0` on every cell. `v3.6.0` (`86b98361`) adds Track-4 Dual-R9700 verification; note `RADIANCE_MLA_PAGED_MR=1` switches KV page layout so existing `MR=0` pcache files regenerate cleanly on first boot.*

---

## Complete Patch Catalog (v1.0.0 -> v3.6.0)

### `v3.6.0`: Ling-3.3 Backports, M-RoPE CSA Fix, Grammar/`SchemaCache` & SHA-256 `VisionCache` (`P3.6-1`–`P3.6-2`) ([`compare v3.5.0...86b98361`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.5.0...86b98361) · [`CHANGELOG`](CHANGELOG.md#v360---2026-12-29))

> **Status:** Verified on Dual R9700 `gfx1201` (`vision_cache_test` **`8/8`**, `sample_test` **`134/134`**, `server_test` **`221/221`**, `gbnf_test` **`34/34`**, `bailing_hybrid_arch_test` **`21/21` (`11,840` checks)**, `hostbench_test_perf` **`1/1` (`2.42 s`)**, **`244/244`** Rust tests, and Track-4 GPU suite **`c=2 58.08 tok/s`**, `30.6K` **`2,038.8` / `0.682 s` warm**, Vision `1.64/1.62 s` `0` `swscaler`, `KFD=0`).

| Patch ID | Commit | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P3.6-2`** | [`86b98361`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/86b98361) | `arch/bailing_hybrid/bailing_hybrid.cpp` (`mla_tile_pos`, `prepare_tile_plan`) | **M-RoPE CSA `T <= 512` & `[3, T]` Stride Fix:** Backported Ling-3.3 `mla_tile_pos` + `prepare_tile_plan` fix so sparse CSA passes with `T <= 512` or non-mixed post-image `[3, T]` `s.h_rope` stride never hit missing `mrope_i32` buffers. **Verified: `21/21` `bailing_hybrid_arch_test` (`11,840` checks in `23.60 s`).** |
| **`P3.6-1`** | [`99973b8c`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/99973b8c) · [`cb65f942`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/cb65f942) | `core/sample/sampler.{h,cpp}`, `core/sample/gbnf.{h,cpp}`, `core/sample/grammar.{h,cpp}`, `core/runtime/ctx.h`, `core/engine_bringup.cpp`, `core/vision_cache.h`, `core/vision_tag.h`, `core/transport_scope.h`, `core/server/request_scope.h`, `core/engine.{h,cpp}`, `core/engine_mm.cpp`, `core/mm/{media,processor}.cpp`, `core/server/{http,server}.{h,cpp}`, `core/CMakeLists.txt`, `Dockerfile`, `tests/{gbnf,sample,vision_cache}_test.cpp` | **Ling-3.3 / Cross-Engine Backports:** (1) `effective_thinking_budget()` + `read_think_max_frac()` (`RADIANCE_THINK_MAX_FRAC=0.75`, clamped `<= 0.95`, `max_tokens >= 128`) & `think_frozen` draft-window `walk_think` fix; (2) `allow_trigger = true` grammar trigger deferral inside `<think>...</think>`, `GbnfProgram::kMaxMasks` `512 → 4096`; (3) O(1) LRU `SchemaCache` (`256` entries / `64 MiB`); (4) `!staging_` guard on `Ctx::ct_on()`; (5) scoped SHA-256 `rad::ds41vision::Cache` (`RAD_HAVE_VISION_DIGEST=1`, `256 MiB`, `128` entries, FIPS 180-4 fallback, Pixtral/QwenVL `seg_at[0]` in `{0, 1}`) + `YUVJ*→YUV*` mapping + `DecodeCache` (`RADIANCE_MEDIA_DECODE_CACHE=1`); (6) `RADIANCE_ARENA_MIN_LEVEL` runtime reader in `Engine::probe_arena_levels()` (`cb65f942`, default `32`) + `Dockerfile` ENVs `RADIANCE_ARENA_MIN_LEVEL=32`, `RADIANCE_MLA_PAGED_MR=1`, `CPU_TAIL_BALANCE=1`, `CPU_TAIL_GPU_SHARE=1`, `CPU_TAIL_GPU_MIN_HOST=5`. **Verified Track-4 GPU: `c=1` `42.73`, `c=2` `58.08` (`+25.3%` vs `v3.5.0`), `30.6K` `2,038.8` (`0.682 s` warm, needle OK), Vision `1.64/1.62 s` (`3.93 MB` reused, `0` `swscaler`), `136/256` `THINK_MAX_FRAC=0.75`, `KFD=0`.** |
| **`P3.6-D`** | [`6b4649e5`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/6b4649e5) | `.dockerignore` | **Build-Context Hygiene:** Excludes root `README.md`, `CHANGELOG.md`, `docs/charts`, `docs/assets`, `docs/benchmarks*`, `scratch`, and `scripts/gen_*.py` from Docker build contexts. |

---

### `v3.5.0`: Pass 10 & Pass 11 — Coupled `GlmMtp`, `4096`-Row `CPU-TAIL`, Atomic Prefix Cache, `prefault()` Fix & Decisiveness (`P3.5-1`–`P3.5-5`) ([`merge 77656230`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/77656230) · [`docs 8ec91869`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/8ec91869) · [`compare v3.4.0...v3.5.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.4.0...v3.5.0) · [`Benchmarks`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/benchmarks-v3.5.0.md) · [`Retrospective`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.5.0/docs/pass10-pass11-retrospective-v3.5.md))

| Patch ID | Commit | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P3.5-1`** | [`7c172df0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7c172df0), [`d139a59d`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/d139a59d) | `core/engine.cpp`, `core/mem/prefix_file.cpp`, `tests/mem_test.cpp` | **Prefix Cache Safety:** Skips empty saves, stops unlink-on-load, atomic temp-file writes + `.bak` rotation & corrupt-primary fallback; `docker stop -t 90` / `TimeoutStopSec=120`. Retains `9.37 GiB` (`25,617` entries) across zero-request restart. |
| **`P3.5-2`** | [`c118766b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/c118766b), [`7c172df0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7c172df0) | `core/device/aql.cpp`, `arch/bailing_hybrid/bailing_hybrid.cpp` | **`prefault()` Convoy Fix & VRAM Reclaim:** `min(16, hw/nodes/2)` workers, `go` gate, `64 MiB` `MADV_POPULATE_WRITE` (`35 s → 10 s` pool init, **`97 s → 66–72 s` boot**). Activation arena `7.37 → 4.15 GiB/card`, perm slab **`2,223 → 3,097–3,102` slots/card (`5,832` total decode)**. |
| **`P3.5-3`** | [`1174844b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/1174844b) | `arch/common/rad_block_glm_mtp.h`, `arch/bailing_hybrid/bailing_hybrid.cpp`, `tests/bailing_hybrid_arch_test.cpp` | **Opt-In Coupled `GlmMtp` Drafting:** `DraftTopK::declare_merge` (`R=8` `f32`, TP-sharded merge), `mtp_couple_propose`, `proposal_pitch=8`. Unlocks `draft-depth: adaptive` + `lag=0` + `draft-suffix: on`: **MTP accept `51.72% → 64.06%`**, sampled `c=1` **`46.38 tok/s`**, agentic wall **`91.67 s` (`-18.4%`)**, warm TTFT **`3.96 s` (`1.94×`)**. |
| **`P3.5-4`** | [`afb600c2`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/afb600c2), [`1174844b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/1174844b) | `core/runtime/cputail.{h,hip}`, `arch/common/rad_block_moe_q.h`, `libr4d/r4d_gemm_8a8_prefill.h`, `tests/cputail_test.cpp` | **`4096`-Row `CPU-TAIL` Split (`PM=16`, `PREFILL_MAX=4096`) & `RB=0` Spill Fix:** Closes `2049..4096` dead zone (`12.4 KiB` LDS, `0` spills); **`1.1K` `505.8` (`2.62×`)**, **`1.7K` `638.1` (`2.25×`)**, **`3.2K` `851.0` (`2.0×` vs `4.2K`)**, **`33.9K` `1,943.8` (`+17.0%`)**, **`130.1K` `1,514.5`**. **`0` new/increased VGPR spills (`13` reduced in `libr4d.so`)**. |
| **`P3.5-5`** | [`7c172df0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7c172df0), [`f5ff3015`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/f5ff3015) | `crates/rad-sample/src/sampler.rs`, `Dockerfile`, `scripts/bench_ling32_decisiveness.py` | **Decisiveness Guards + Min-Token Floor:** `SOFT_CLOSE_FRAC=0.65`, `HESITATION_MAX_NGRAM_REPEAT=3`, `HESITATION_MIN_TOK=384`, `PEN_SKIP_THINK=1`. **`10/10` IQ with `-30.9%` chatter (`3,018` tok)** and **`-50% to -59%`** decisiveness reasoning tokens (`high_b4096_pp0`: `5/8 → 7/8`, hesitations `43 → 5`). |

---

### `v3.4.0`: Pass 8 & Pass 9 Gap-Closure — Shared-Expert Overlap, Sharded MTP, Wave32 Router, `CPU-TAIL` Auto Fused A+B & Zero-Fallback DMA (`P3.4-1`–`P3.4-4`) ([`compare v3.3.0...v3.4.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.3.0...v3.4.0) · [`Benchmarks`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/docs/benchmarks-v3.4.0.md) · [`Retrospective`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/docs/pass8-pass9-retrospective-v3.4.md))

| Patch ID | Commit | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P3.4-1`** | [`9ea4cbc6`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/9ea4cbc6) | [`core/device/aql.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/core/device/aql.cpp), [`libr4d/r4d_chain.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/libr4d/r4d_chain.h), [`libr4d/r4d_gemm_i8a8.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/libr4d/r4d_gemm_i8a8.hip), [`core/engine_draft.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/core/engine_draft.cpp), [`core/server/http.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/core/server/http.cpp), [`core/server/server.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/core/server/server.cpp) | **Upstream `v2.12.0` + PR `#1617`/`#1624` Ports:** Unified spare AQL queue pool (`hsa_amd_queue_set_priority`), `queue_kargs`, unconditional `!s->peer_inflight` barrier safety, `r4d_chain_ctr_checked`, `lds_barrier`, system-scope `depth_ev_`/`step_end_`/`tok_end_`, `SO_REUSEADDR`, and SSE `[DONE]` suppression on `Finish::Error`. |
| **`P3.4-2`** | [`5a9bf315`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/5a9bf315) | [`core/runtime/cputail.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/core/runtime/cputail.cpp), [`core/runtime/ctx.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/core/runtime/ctx.cpp), [`core/place/mover.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/core/place/mover.cpp), [`core/engine.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/core/engine.cpp), [`crates/rad-place/src/heat.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/crates/rad-place/src/heat.rs) | **`CPU-TAIL` AVX-512BW, Auto Fused A+B, 68-Cut Refresh & DMA Pacing:** Phase C `nb=5` outer + scale prefetch, `dot_1w_rows_w4nl64_avx512bw<5..8>`, per-`ti` Phase B, `kCtMaxRows=256/kCtMaxSlots=2048/kCtMaxJobs=512`, auto `FUSE_AB` (`rows>16 && tasks>=4*nthr`), batched `kTapeCtLayerTable` (`272 → 68` cuts), `MOVER_SKIP_STAGED`, DMA headroom pacing in `fill()`/`reclaim()`/`drop_slab()`/`drain_dma()`. **`DMA_FALLBACK_COUNT = 0`**, `72.0 GB/s` peak `CPU-TAIL`, `0` timeouts. |
| **`P3.4-3`** | [`2a5bf18b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/2a5bf18b) | [`libr4d/r4d_router_sigmoid.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/libr4d/r4d_router_sigmoid.hip), [`libr4d/r4d_gemm_bf16_nt_m16.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/libr4d/r4d_gemm_bf16_nt_m16.hip), [`libr4d/r4d_rows.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/libr4d/r4d_rows.cpp), [`libr4d/r4d_fused_quant.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/libr4d/r4d_fused_quant.hip), [`libr4d/r4d_moe.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/libr4d/r4d_moe.hip), [`libr4d/r4d_kda.hip`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/libr4d/r4d_kda.hip) | **Wave32 Group Router & Chained `m16` BF16 Router GEMM:** Native `router_sigmoid_group_topk_f32` + scatter (`512/8/4/8` + `16T` prefill, `<=26 KiB` LDS), chained `gemm_nt_f32_bf16_m16` (`class CH` `r4dchain`/`R4dUnchained` + `R4D_EMIT`, fixing Pass 1 chain corruption), and `gfx1201` opts. **`0` new/increased VGPR spills vs `v3.3.0`**, **`0` `chain_scalar_audit` violations** (`3,327` chained kernels). |
| **`P3.4-4`** | [`414e2386`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/414e2386) | [`arch/bailing_hybrid/bailing_hybrid.cpp`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/arch/bailing_hybrid/bailing_hybrid.cpp), [`arch/common/rad_block_glm_mtp.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/arch/common/rad_block_glm_mtp.h), [`arch/common/rad_block_moe_q.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/arch/common/rad_block_moe_q.h), [`crates/rad-sched/src/draft.rs`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/crates/rad-sched/src/draft.rs), [`core/sched/scheduler.h`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/core/sched/scheduler.h), [`Dockerfile`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/blob/v3.4.0/Dockerfile) | **Shared-Expert Overlap, Sharded MTP, Context Draft Buckets & ISA Gate:** `RADIANCE_LING_SHEXP_OVERLAP=1` (`+4.42 tok/s`), `RADIANCE_MTP_EH_SHARD=1` (`+2.63 tok/s`), folded `L72` MoE AR, wired `window_for_ctx()` for 4 context-length EMA draft buckets, unstripped `audit_cpu_isa.py --mode portable /build` gate in `Dockerfile`, `RADIANCE_CPU_TAIL_PREFILL_MAX=256`. |

---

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

## Hardware & Software Requirements

### Reference Machine Specification (`srv02`)

| Component | Specification |
|---|---|
| **GPUs** | **2 × AMD Radeon AI PRO R9700**, `gfx1201` (RDNA 4, Wave32, TP=2), **`31.86 GiB` VRAM & `64 MiB` MALL/card**, **`235 W / -70 mV`** |
| **CPU** | **2 × Intel Xeon Platinum 8160** (Skylake-SP), **`48C/96T`**, `2` NUMA nodes, **`AVX-512F/BW`**, **no VNNI/BF16** (`--cpuset-cpus=0-95`) |
| **Host RAM** | **`750 GiB` DDR4** across `2` NUMA nodes (`2 MiB` THP) |
| **Host OS & Stack** | **Ubuntu Linux host**, `amdgpu.cwsr_enable=0`, **ROCm `10.1.0`** (`10.1.0-full` in `Dockerfile`), **FFmpeg `8.1.3`** |
| **Docker Flags** | `--device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 992 --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined` + `GPU_MAX_HW_QUEUES=1` |

### Minimum & Recommended Requirements

- **GPUs:** **2 × `32 GiB` `gfx1201` (RDNA 4) GPUs** (TP=2) for `262,144`-token context (`kv-cache-dtype: i8`, `max-num-seqs: 2`).
- **Host RAM:** **`>= 320 GiB`** minimum for the `282.28 GiB` `ud-iq6kda-w4nl64.rad` file plus OS overhead; **`>= 512–750 GiB` Dual-NUMA ECC RAM** recommended for `host-pool-mib: 286720` (`280 GiB` pinned expert pool) + `prefix-cache-mib: 12288` (`12 GiB`) + `64` checkpoint slots.
- **Storage:** **`>= 300 GiB` fast NVMe** for serving (`~600 GiB` temporarily during split-part download and reassembly).
- **Linux / ROCm Runtime:** `amdgpu.cwsr_enable=0`, `2 MiB` Transparent HugePages (`THP`) enabled, `memlock=-1`, `--ipc=host`, `--security-opt seccomp=unconfined`, `GPU_MAX_HW_QUEUES=1`, and `--group-add 44 --group-add 992` (matching host `video`/`render` GIDs).

#### Minimum CPU Floor & Runtime `CpuLevel` Multi-ISA Dispatch (`crates/rad-core/src/isa.rs`)

Release binaries compile baseline C++ and Rust (`librad_rust.a`) in portable mode (verified via `scripts/audit_cpu_isa.py --mode portable`: **`0` violations**) and dispatch at runtime using `CpuLevel`:

| `CpuLevel` Variant | `level_name` | Required x86-64 Features | Compatible Intel Families | Compatible AMD Families |
|---|---|---|---|---|
| **`CpuLevel::Scalar` (`0`)** | `scalar` | Baseline `x86-64` (no `popcnt`) | Pre-Nehalem / fallback | Older x86-64 fallback |
| **`CpuLevel::Sse4` (`1`)** | `sse4` | `SSE4.1`, `SSE4.2`, `POPCNT` | Nehalem, Westmere, Sandy/Ivy Bridge | Bulldozer / Jaguar |
| **`CpuLevel::Avx` (`2`)** | `avx` | `AVX`, `SSE4.1`, `SSE4.2` | Sandy Bridge, Ivy Bridge | Bulldozer / Piledriver |
| **`CpuLevel::Avx2` (`3`)** | `avx2` | `AVX2`, `FMA`, `F16C` | Haswell–Comet Lake, Alder–Arrow Lake | Zen 1–3 (`Ryzen 1000–5000`, `EPYC 7001–7003`) |
| **`CpuLevel::Avx512` (`4`, Tested)** | `avx512` | `AVX-512F/BW/DQ/VL`, `AVX2` | **Skylake-SP (Xeon Platinum 8160, no VNNI/BF16)**, Cascade/Cooper Lake, Ice Lake–Granite Rapids | Zen 4 / Zen 5 (`Ryzen 7000–9000`, `EPYC 9004/9005`) |

> **`CPU-TAIL` note:** `core/runtime/cputail.cpp` ships dedicated `avx512f,avx512bw` kernels so Skylake-SP (`Xeon Platinum 8160`) runs full-width 512-bit `w4nl64`/`i8` routed-expert tails without requiring `AVX-512 VNNI` or `AVX-512 BF16`.

### Hardware Cache-Hierarchy Map & Op/ELF Verification (`v3.5.0` Verified Baseline)

| Memory / Compute Tier | Capacity / Bandwidth | `v3.5.0` Measured State |
|---|---|---|
| **RDNA 4 VGPR / Scratch** | `256` VGPRs / Wave32 | **`0` new/increased VGPR spills** vs `v3.4.0` (**`13` reduced/eliminated** in `libr4d.so`, `8,993` kernels); `ct_post_k` `60` VGPRs / `0` spill; `ct_merge_k` `112` VGPRs / `0` spill |
| **RDNA 4 LDS** | `64 KiB` / CU | `12,688 B` in `ct_post_k`, `12,872 B` in `ct_merge_k`, `0 B` in `r4d_kda.hip` |
| **RDNA 4 MALL (L3)** | `64 MiB` / card | Preserved for VRAM-resident MoE weights via non-temporal KDA state loads/stores + fused `gdn_gated_rmsnorm_had_quant_i8g` |
| **GDDR6 VRAM** | `31.86 GiB` / card | Activation arena `7.37 → 4.15 GiB/card` (`fixed` `512 MiB → 305.75 KiB`); perm slab **`3,097–3,102` slots/card (`11.72 GiB`)**, **`5,832` total decode slots/card** |
| **PCIe Interconnect** | PCIe 3.0 x16 cap | Bypassed during decode (`CPU-TAIL`); `4096`-row `CPU-TAIL` (`PM=16`) + `wht6` TP2 AR lifts `1.1K` `505.8`, `3.2K` `851.0`, `33.9K` `1,943.8`, `130.1K` `1,514.5 tok/s` |
| **Dual-NUMA DDR4** | `750 GiB` (2 NUMA nodes) | `2 MiB` THP + chunked `prefault()` (`35 s → 10 s` pool init, **`66–72 s` boot**) + `23` `AVX-512BW` `T0` workers/rank (**`0` merge timeouts across `870,263` layers**) |
| **Verification Gates** | `v3.6.0` verified | **`v3.6.0` (`86b98361`):** `vision_cache_test` `8/8`, `sample_test` `134/134`, `server_test` `221/221`, `gbnf_test` `34/34`, `bailing_hybrid_arch_test` `21/21` (`11,840` checks), `hostbench_test_perf` `1/1` (`2.42 s`), `244/244` Rust, Track-4 `c=1 42.73 / c=2 58.08`, `30.6K` `2,038.8` (`0.682 s` warm), Vision `1.64/1.62 s` (`0` `swscaler`), `KFD=0` |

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

### 2. Docker Quickstart (`v3.5.0`)

```bash
docker pull ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v3.5.0

docker run -d --name ling32-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -p 8000:8000 \
  -v /path/to/Ling-3.2-flash-Uncensored-rad:/models \
  ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v3.5.0 \
  --config /models/radiance.yaml
```

### 3. Recommended `/models/radiance.yaml` (`v3.5.0`)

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
    max-num-batched-tokens: 32768
    prefill-span: 4
    prefill-span-min: 8192
    prefill-span-first: on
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
    draft-window: fixed
    draft-coupling: "on"
    draft-depth: adaptive
    draft-depth-stop: 0.85
    draft-depth-lag: 0
    draft-hybrid: "on"
    draft-suffix: "on"
```

### 4. Built-in Image `ENV` Defaults ([`Dockerfile`](Dockerfile))

| Variable | Default | Role |
|---|---|---|
| `GPU_MAX_ALLOC_PERCENT` / `GPU_MAX_HEAP_SIZE` / `GPU_MAX_HW_QUEUES` | `100` / `100` / `1` | Allow full `31.86 GiB` slab allocations & single-queue deterministic AQL dispatch on R9700 |
| `RADIANCE_DUAL_NUMA_POOL` / `RADIANCE_PLE_NUMA_THP` | `1` / `1` | Dual-NUMA host pool + `2 MiB` THP + chunked `prefault()` (`66–72 s` boot) |
| `RADIANCE_CPU_TAIL` / `RADIANCE_CPU_TAIL_THREADS` / `RADIANCE_CPU_TAIL_PF` | `1` / `23` / `2` | Dual-NUMA Skylake-SP `AVX-512BW` `T0` routed-expert tail (`w4nl64`/`i8`) |
| `RADIANCE_CPU_TAIL_PREFILL_MAX` / `RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS` | `4096` / `16` | Heterogeneous CPU+GPU prefill split closing the `2049..4096` dead zone |
| `RADIANCE_ARENA_MIN_LEVEL` / `RADIANCE_MLA_PAGED_MR` | `32` / `1` | **`v3.6.0`:** `Engine::probe_arena_levels()` minimum decode arena level (`decode_lo`) + `MLA_PAGED_MR=1` (Track-4 verified) |
| `RADIANCE_MEDIA_DECODE_CACHE` | `1` | **`v3.6.0`:** LRU image decode cache (`32` entries / `64 MiB`, `8 MiB` raw cap, `0` `swscaler` warnings) |
| `RADIANCE_HOST_WAIT_SPIN_US` / `RADIANCE_KFD_PREFLIGHT` | `150` / `1` | `cwsr_enable=0` low-latency spin drain & KFD preflight guard |
| `RADIANCE_SPEC_RECOVERY_V2` / `RADIANCE_SPEC_QUAD_PRIOR` / `RADIANCE_ADAPTIVE_COST_RESCALE` | `1` / `1` / `1` | Fast speculative step-cost calibration & quadratic draft prior |
| `RADIANCE_SUFFIX_GATE_V2` / `RADIANCE_SAM_PROGRESSION` | `1` / `1` | Adaptive suffix preemption gate + stride-1 `DigitVocabTable` progression |
| `RADIANCE_DRY_GEN_ONLY` / `RADIANCE_DRY_RESET_ON_THINK_CLOSE` / `RADIANCE_DRY_SKIP_CONSTRAINED` / `RADIANCE_DRY_SKIP_THINK` / `RADIANCE_PEN_SKIP_THINK` | `1` / `1` / `1` / `1` / `1` | DRY & penalty isolation + Hermes path-elision & `<think>` register-counting guards |
| `RADIANCE_THINK_FREEZE_BREAKER` / `RADIANCE_THINK_SOFT_CLOSE_FRAC` / `RADIANCE_THINK_MAX_FRAC` / `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT` / `RADIANCE_THINK_HESITATION_MIN_TOK` / `RADIANCE_RECOVER_UNCLOSED_THINK_JSON` | `1` / `0.65` / `0.75` / `3` / `384` / `1` | Decisiveness guards, **`v3.6.0` proportional `max_tokens` thinking cap (`0.75`)**, min-token-gated hesitation loop breaker & clean JSON recovery |

> **Optional VisionCache Sizing:** `RADIANCE_DS41_VISION_MIB` defaults to `256` MiB (`1..1024` MiB valid; `0`/invalid disables) when built with `RAD_HAVE_VISION_DIGEST=1` (enabled in `core/CMakeLists.txt`).

### 5. OpenAI API Usage, Thinking Controls & Hermes / Agent Harness Notes

#### OpenAI-Compatible Request Example (`:8000`)

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ling-3.2-flash-uncensored",
    "messages": [{"role": "user", "content": "Explain why Skylake-SP uses AVX-512BW without VNNI."}],
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.01,
    "max_tokens": 4096,
    "reasoning_effort": "low"
  }'
```

#### Thinking Budget & Effort Controls

When a chat template has no native effort switch, `crates/rad-server/src/oai.rs` maps `reasoning_effort` (`low` / `medium` / `high` / `xhigh`) to `thinking_token_budget` (`1024` / `2048` / `4096` / `8192`). On `v3.6.0*` (`99973b8c`), `effective_thinking_budget()` further caps the effective budget at `floor(max_tokens * 0.75)` when `max_tokens >= 128` (`RADIANCE_THINK_MAX_FRAC=0.75`), leaving room for the visible reply after `</think>`, and `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.65` closes cleanly at the next newline past 65% of that effective budget.

#### Hermes Agent / `switch-heavy-engine.sh` Note

On the `srv02` host, **`ling32` was replaced by `ling33` in `~/.local/bin/switch-heavy-engine.sh`** (available targets are `{status|ling33|qwen38|qwen4|affinity|nemochonk}` — there is no `switch-heavy-engine.sh ling32` alias). To run `ling32-radiance` directly on `:8000`, stop any active heavy unit first so `/sys/class/kfd/kfd/proc/` is empty, then launch the `ling32-radiance` Docker container shown in Section 2 (`docker stop -t 90 ling32-radiance` on shutdown so `prefix-cache-save` flushes cleanly). Example OpenAI-compatible provider entry for agent harnesses (Hermes, OpenCode, LangGraph, custom tool loops):

```yaml
providers:
  local-heavy:
    api_base: http://127.0.0.1:8000/v1
    model: ling-3.2-flash-uncensored
    context_length: 262144
    extra_body:
      reasoning_effort: low
      thinking_token_budget: 4096
      top_k: 20
      min_p: 0.01
```

### 6. Building from Source

```bash
bash docker/build.sh -t 'gfx1201;gfx12-generic;gfx11-generic;gfx1151' -j 32 -J 8 -B 6
```

See [`docs/GUIDE.md`](docs/GUIDE.md), [`docs/DOCKER.md`](docs/DOCKER.md), [`docs/benchmarks-v3.5.0.md`](docs/benchmarks-v3.5.0.md), [`docs/pass10-pass11-retrospective-v3.5.md`](docs/pass10-pass11-retrospective-v3.5.md), and [`CHANGELOG.md`](CHANGELOG.md).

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
- Holistic optimization, kernel engineering, benchmarking, and documentation across `v1.0.0–v3.6.0` were executed with Antigravity & Gemini.
