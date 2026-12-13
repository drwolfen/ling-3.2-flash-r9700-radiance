# ling-3.2-flash-r9700-radiance

[![Version](https://img.shields.io/badge/release-v2.0.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v2.0.0)
[![Docker](https://img.shields.io/badge/ghcr.io-ling--3.2--flash--r9700--radiance:v2.0.0-blue.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

**Multi-modal KDA+MLA MoE inference engine for [OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) (`bailing_moe_v3_vl`: 73 layers [63 KDA + 9 trunk MLA + 1 MTP MLA; 4 dense + 69 MoE], Layer-72 `GlmMtp`, 512 routed + 1 shared expert, native `qwen3_moe_vit` vision) tuned for Dual AMD Radeon AI PRO R9700 (`gfx1201`, 2 x 32 GiB VRAM) + Dual Intel Xeon Platinum 8160 (`754 GiB` RAM, NUMA 0 pinned).**

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0` base + upstream `v2.7–v2.9` & `qwen38-radiance v3.0.0` Rust/gfx1201 stack) and hardened with compatible ports from [Affinity `v6.10.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity) and peer engines, then refined via Pass 2 retrospective (`v1.1.0`).

---

## Highlights (`v2.0.0`)

- **More experts in VRAM, no extra hardware:** IQ8R KDA projections (`data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe`) cut static weights from `14.22` to `8.36 GiB` per card, so routed experts resident in VRAM grow from about `1.7` to `7.72 GiB` per card (`10.61 GiB` with the optional fp8 KV cache). The `.rad` converts in `472 s` with `rad-convert --reuse`.
- **Decode `8.81` -> `10.36 tok/s` (c=1), `9.17` -> `11.42` (c=2).** MTP layer 72 now pins in VRAM. See `docs/benchmarks-v2.0.0.md` for the A/B sweep: non-temporal MoE loads halve decode and stay off; cache hints and state precision are neutral.
- **Less chatter, same answers:** `reasoning_effort` low/medium/high/xhigh maps to a thinking budget of 1024/2048/4096/8192, and `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75` closes `<think>` at a newline. On the 10-prompt verbosity bench, completion tokens drop `7,735` -> `4,530` (-41%) and passes go `9/10` -> `10/10`. Default `thinking-token-budget: 2048` + concise guidance achieves **`7 / 13` (`53.85%`)** on Terminal-Bench Core 0.1.1 in a **single full 13-task run** (`2` timeouts vs `6` in `v1.0.0`, beating `DeepSeek-V4.1-Flash-1017` `5/13`).
- **KV quantization, honestly:** `kv-cache-dtype: fp8` (E4M3 MLA latent) halves KV to `5.62 KiB/token` and passes needle retrieval to `130K`, but it degrades reasoning (hallucinated tool call, runaway thinking on `linux_cmd`). It ships as opt-in; bf16 stays the default.

![Ling-3.2-Flash v2.0.0 Decode, Resident Experts and Verbosity](docs/charts/v2_decode_verbosity.svg)

### Answers to the design questions

- **Is the model in the right format?** `w4nl64` routed experts plus IQ8R trunk and KDA is the best measured trade-off. `iqr-v4`/`iq3` needs hours of trellis search per conversion and was not needed once KDA was compressed.
- **Is FP8 E4M3 used everywhere?** No. No GEMM runs on FP8 WMMA here: trunk and MoE execute `iu8` (`i8a8h`, `w4nl64a8i8h`) or bf16 (KDA fallback, `kv_a/kv_b`, `lm_head`, `eh_proj`). FP8 E4M3 appears in the `w4nl64` subgroup scales and in the optional MLA KV cache.
- **Are the GPU caches used well?** Decode did not respond to non-temporal loads, cache hints, or more resident experts, so it is not bound by expert streaming or the cache hierarchy. The 63 KDA layers are the next profiling target.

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

- **Resolved (`7 / 13` combined Pass 1 + Pass 2):** `sqlite-db-truncate`, `simple-web-scraper`, `heterogeneous-dates` *(beats DS4.1)*, `csv-to-parquet`, `fix-permissions`, `crack-7z-hash` *(beats DS4.1)*, `password-recovery` *(Pass 2 retry win, beats DS4.1)*.
- **Full Audit, Retrospective & Raw Telemetry:** [docs/benchmarks-v2.0.0.md](docs/benchmarks-v2.0.0.md), [docs/pass2-retrospective.md](docs/pass2-retrospective.md), [docs/benchmarks-v1.1.0.md](docs/benchmarks-v1.1.0.md), [docs/benchmarks-v1.0.0.md](docs/benchmarks-v1.0.0.md), [docs/affinity-patch-audit.md](docs/affinity-patch-audit.md), [docs/related-engines-audit.md](docs/related-engines-audit.md), [docs/benchmarks-baseline-rc1.md](docs/benchmarks-baseline-rc1.md).

---

## Hardware & Container Quickstart

| Component | Production Verified Configuration |
|---|---|
| GPUs | Dual AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM/card, `235 W` cap, `-70 mV` UV) |
| Host CPU / RAM | Dual Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` RAM, NUMA node `0` pinned) |
| Model Artifact | `ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad` (`8.36 GiB` static + `7.72 GiB` routed experts/card [`10.61 GiB` w/ optional `fp8` KV], `kv_cache 6.13 GiB` = `524,336` tok `bf16`) |
| Docker Image | `ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v2.0.0` (and `:latest`) |

```bash
docker pull ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v2.0.0

docker run -d --name ling32-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -e GPU_MAX_HW_QUEUES=1 \
  -e RADIANCE_PLE_NUMA_THP=1 \
  -e RADIANCE_HOST_WAIT_SPIN_US=150 \
  -e RADIANCE_KFD_PREFLIGHT=1 \
  -p 8000:8000 \
  -v /path/to/Ling-3.2-flash-Uncensored-rad:/models \
  ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v2.0.0 \
  --config /models/radiance.yaml
```

Built-in image defaults (`ENV` in [Dockerfile](Dockerfile)): `GPU_MAX_ALLOC_PERCENT=100`, `GPU_MAX_HEAP_SIZE=100`, `RADIANCE_DRY_GEN_ONLY=1`, `RADIANCE_SPEC_QUAD_PRIOR=1`, `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1`, `RADIANCE_THINK_FREEZE_BREAKER=1`, `RADIANCE_SPEC_RECOVERY_V2=1`, `RADIANCE_ADAPTIVE_COST_RESCALE=1`, `RADIANCE_SUFFIX_GATE_V2=1`, `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`.

---

## Building from Source

```bash
bash docker/build.sh -t 'gfx1201;gfx12-generic;gfx11-generic;gfx1151' -J 4 -B 10 -E 'dashboard_page|trigger_test'
```

See [docs/GUIDE.md](docs/GUIDE.md), [docs/DOCKER.md](docs/DOCKER.md), and [CHANGELOG.md](CHANGELOG.md).
