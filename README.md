# ling-3.2-flash-r9700-radiance

[![Version](https://img.shields.io/badge/release-v2.1.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.1.0)
[![Docker](https://img.shields.io/badge/ghcr.io-ling--3.2--flash--r9700--radiance:v2.1.0-blue.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

**Multi-modal KDA+MLA MoE inference engine for [OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) (`bailing_moe_v3_vl`: 73 layers [63 KDA + 9 trunk MLA + 1 MTP MLA; 4 dense + 69 MoE], Layer-72 `GlmMtp`, 512 routed + 1 shared expert, native `qwen3_moe_vit` vision) tuned for Dual AMD Radeon AI PRO R9700 (`gfx1201`, 2 x 32 GiB VRAM) + Dual Intel Xeon Platinum 8160 (`754 GiB` RAM, NUMA 0 pinned).**

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0` base + upstream `v2.7–v2.9` & `qwen38-radiance v3.0.0` Rust/gfx1201 stack) and hardened with compatible ports from [Affinity `v6.10.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity) and peer engines, then refined via Pass 1 (`v2.0.0`) & Pass 2 (`v2.1.0`) retrospectives.

---

## Highlights (`v2.1.0`)

- **Lossless scaled `i8` MLA KV cache (`kv-cache-dtype: i8`):** `r4d_rad_mla_attn_paged_i8kv`, `r4d_rad_mla_attn_paged_tile_i8kv`, and `r4d_rad_mla_expand_paged_i8kv` use two `_Float16` half-scales per `580`-byte token row (matching `gen_rad_kv_store_i8`), shrinking the 524,336-token KV pool from **`6.13` -> `3.34 GiB/card` (`5.66 KiB/tok`)** and lifting VRAM-resident routed experts from **`7.72` -> `10.45 GiB/card` (`2,768` slab slots)**. Unlike unscaled `fp8_e4m3` (which failed `linux_cmd`), scaled `i8` scores **`10/10`** on `bench_verbosity_iq.py` (`4,491` tokens, **`10.86 tok/s`**), **`100%`** cold & warm NIAH through `130,088` tokens (`968.8 tok/s` at `33.9K`), and **`7/13` (`53.85%`)** on Terminal-Bench Core (`11.4–12.6 tok/s` live multi-turn decode). Coalesced `uint32_t` tile loads boost `130.1K` cold prefill **`+49%`** (`388.6 -> 579.5 tok/s`).
- **More experts in VRAM, faster decode (`10.44 tok/s` `c=1`, `11.35 tok/s` `c=2`):** IQ8R KDA projections (`data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe`) cut static weights `14.22 -> 8.36 GiB/card`, while MTP Layer 72 pins ahead of trunk. Decode `--profile-ops` confirmed `moe_gemm_q` = **`89.91%`** of compute while `logits_gemm` = `0.49%`; expanding resident experts pays directly.
- **Less chatter, same intelligence:** `reasoning_effort` (`low`/`medium`/`high`/`xhigh` -> `1024`/`2048`/`4096`/`8192`) + `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75` cuts verbosity `-41.9%` (`7,735 -> 4,491` tok) while lifting IQ pass rate `9/10 -> 10/10`.
- **R9700 defaults baked into Docker:** `GPU_MAX_HW_QUEUES=1`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, and `RADIANCE_KFD_PREFLIGHT=1` are set natively in [Dockerfile](Dockerfile).

![Ling-3.2-Flash v2.1.0 Decode, Resident Experts and Verbosity](docs/charts/v2_decode_verbosity.svg)

### Answers to the design questions

- **Is the model in the right format?** `w4nl64` routed experts + IQ8R trunk/KDA (`286G`) is the sweet spot. `iqr-v4`/`iq3` needs hours of trellis search and became unnecessary after compressing KDA + MLA KV.
- **Is FP8 E4M3 used everywhere?** No. Trunk and MoE GEMMs execute `i8a8h` / `w4nl64a8i8h` (`iu8`), while `kv_a/kv_b`, `lm_head`, and `eh_proj` stay `bf16`. FP8 E4M3 is used for `w4nl64` subgroup scales and the opt-in `fp8` KV mode; production defaults to **`kv-cache-dtype: i8`** (per-row scaled int8) for lossless reasoning.
- **Are the GPU caches used well?** Yes: `RADIANCE_MOE_NT_LOAD=1` halved decode (`5.59` vs `10.69 tok/s`), proving active routed/shared weights rely on R9700 L2/Infinity Cache. With `moe_gemm_q` at `89.91%` of step time, expanding VRAM expert slab residency (`1.7 -> 7.72 -> 10.45 GiB/card` via IQ8R-KDA + `i8` MLA KV) directly raised live multi-turn decode (`8.8 -> 11.4–12.6 tok/s`) and `34K` prefill (`968.8 tok/s`).
- **What did speculative-depth A/B tuning show?** `num-speculative-tokens: 3` (`10.36 tok/s` median) outperformed `4` (`9.42 tok/s`) and `5` (`9.66 tok/s`) because extra serial MTP passes outweighed incremental acceptance.

---

## Highlights (`v1.1.0`)

- **Outperforms `DeepSeek-V4.1-Flash-1017` on Terminal-Bench Core 0.1.1 (13 Tasks):**
  - Full `v1.0.0` 13-task run: **`6 / 13` (`46.15%`)** vs `DS4.1-1017` `5 / 13` (`38.46%`).
  - Pass 2 `v1.1.0` retry (`6` prior timeout tasks): flipped **`password-recovery` -> PASS (`2/2`)**, reaching **`7 / 13` combined (`53.85%`)**, cutting timeouts `6 -> 3`, and advancing `write-compressor` (`0/3 -> 2/3`) & `vim-terminal-task` (`0/5 -> 4/5`).
- **Up to `3.95x` Faster Cold Prefill vs `rc1` (`+45.2%` vs `v1.0.0`):** `checkpoint-interval: 4096` + `gfx1201` tuning hits **`741.6 tok/s`** at `33.9K` tokens (`719.3 tok/s` at `67.7K`, **`619.9 tok/s`** at `130.1K`) vs `510.7` (`v1.0.0`) and `187.6` (`rc1`).
- **28.3x–59.4x Prefix-Cached Warm TTFT (`3.87–7.43 s` up to `130.1K`):** **`100%` cold & warm NIAH recall (`0.6K–130.1K`)** while keeping dual-R9700 junction `<= 89.0°C`.
- **Full Multimodal + Agent Stack + JSON Think Recovery:** Think-OFF/ON reasoning, native PNG + SVG (`Rsvg`) vision (`5.74 s` / `6.92 s`), `<tool_call>` XML argument extraction (`split_thinking_fallback`), `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1` (promotes complete standalone `{...}` JSON objects stranded inside unclosed `<think>`), MTP (`74.17%` warm pos-0), `0` host-only GEMMs, `0` warnings.
- **Wave C Scheduler, Sampler & Kernel Tuning (`gfx1201`):**
  - `libr4d` zero-spill `expand_kv_wmma` / `expand_rows_wmma`, `attend`/`merge` occupancy tuning (`8, 16`), and `NARROW_TOK` (`32` VGPRs, `0` spills).
  - `rad-sched` `StepCost` `RADIANCE_SPEC_RECOVERY_V2=1`, `RADIANCE_SPEC_QUAD_PRIOR=1`, adaptive neighbor rescaling, and `SuffixGate` V2 (`RADIANCE_SUFFIX_GATE_V2=1`).
  - `rad-sample` `RADIANCE_DRY_GEN_ONLY=1`, `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1`, and `RADIANCE_THINK_FREEZE_BREAKER=1`.

---

## Benchmark Performance & Charts

### 1. Cold Prefill Scaling & Prefix-Cache Turn-2 Speedup (`v1.1.0` vs `v1.0.0` vs `rc1`)

![Ling-3.2-Flash Context Scaling and Prefix Cache](docs/charts/prefill_context_scaling.svg)

| Context Length | `v1.0.0` Cold Prefill | **`v1.1.0` Cold Prefill** | Delta | `v1.1.0` Cold TTFT | `v1.1.0` Warm TTFT | `v1.1.0` Junction (`°C`) | Recall |
|---:|---:|---:|---:|---:|---:|---:|---|
| `608` tok | `104.1 tok/s` | `104.4 tok/s` | `+0.3%` | `5.83 s` | `5.83 s` | `57.0` | PASS |
| `4,248` tok | `259.5 tok/s` | **`356.0 tok/s`** | **`+37.2%`** | `11.93 s` | `3.87 s` (`3.1×`) | `57.0` | PASS |
| `19,588` tok | `411.5 tok/s` | **`569.4 tok/s`** | **`+38.4%`** | `34.40 s` | `6.25 s` (`5.5×`) | `56.0` | PASS |
| `33,888` tok | `510.7 tok/s` | **`741.6 tok/s`** | **`+45.2%`** | `45.70 s` | `5.04 s` (`9.1×`) | `55.0` | PASS |
| `67,688` tok | `509.2 tok/s` | **`719.3 tok/s`** | **`+41.2%`** | `94.10 s` | `5.87 s` (`16.0×`) | `55.0` | PASS |
| `130,088` tok | `468.5 tok/s` | **`619.9 tok/s`** | **`+32.3%`** | `209.84 s` | `7.43 s` (`28.3×`) | `89.0` | PASS |

### 2. Terminal-Bench Core 0.1.1 (13 Tasks) vs DeepSeek-V4.1-Flash-1017

![Terminal-Bench 13-Task Comparison](docs/charts/tb13_comparison.svg)

- **Resolved (`7 / 13` single run `v2.1.0` & `v2.0.0`):** `sqlite-db-truncate`, `simple-web-scraper`, `heterogeneous-dates` *(beats DS4.1)*, `csv-to-parquet`, `fix-permissions`, `crack-7z-hash` *(beats DS4.1)*, `password-recovery` *(beats DS4.1)*.
- **Full Audit, Retrospective & Raw Telemetry:** [docs/benchmarks-v2.1.0.md](docs/benchmarks-v2.1.0.md), [docs/pass2-retrospective-v2.md](docs/pass2-retrospective-v2.md), [docs/benchmarks-v2.0.0.md](docs/benchmarks-v2.0.0.md), [docs/benchmarks-v1.1.0.md](docs/benchmarks-v1.1.0.md), [docs/benchmarks-v1.0.0.md](docs/benchmarks-v1.0.0.md), [docs/affinity-patch-audit.md](docs/affinity-patch-audit.md), [docs/related-engines-audit.md](docs/related-engines-audit.md), [docs/benchmarks-baseline-rc1.md](docs/benchmarks-baseline-rc1.md).

---

## Hardware & Container Quickstart

| Component | Production Verified Configuration |
|---|---|
| GPUs | Dual AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM/card, `235 W` cap, `-70 mV` UV) |
| Host CPU / RAM | Dual Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` RAM, NUMA node `0` pinned) |
| Model Artifact | `ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad` (`8.36 GiB` static + `10.45 GiB` routed experts/card [`2,768` slab slots], `kv_cache 3.34 GiB` = `524,336` tok scaled `i8`) |
| Docker Image | `ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v2.1.0` (and `:latest`) |

```bash
docker pull ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v2.1.0

docker run -d --name ling32-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -p 8000:8000 \
  -v /path/to/Ling-3.2-flash-Uncensored-rad:/models \
  ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v2.1.0 \
  --config /models/radiance.yaml
```

Built-in image defaults (`ENV` in [Dockerfile](Dockerfile)): `GPU_MAX_ALLOC_PERCENT=100`, `GPU_MAX_HEAP_SIZE=100`, `GPU_MAX_HW_QUEUES=1`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, `RADIANCE_KFD_PREFLIGHT=1`, `RADIANCE_DRY_GEN_ONLY=1`, `RADIANCE_SPEC_QUAD_PRIOR=1`, `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1`, `RADIANCE_THINK_FREEZE_BREAKER=1`, `RADIANCE_SPEC_RECOVERY_V2=1`, `RADIANCE_ADAPTIVE_COST_RESCALE=1`, `RADIANCE_SUFFIX_GATE_V2=1`, `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`.

---

## Building from Source

```bash
bash docker/build.sh -t 'gfx1201;gfx12-generic;gfx11-generic;gfx1151' -J 8 -B 10 -E 'dashboard_page|trigger_test|hostbench_test_perf'
```

See [docs/GUIDE.md](docs/GUIDE.md), [docs/DOCKER.md](docs/DOCKER.md), and [CHANGELOG.md](CHANGELOG.md).
