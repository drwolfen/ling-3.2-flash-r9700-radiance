# ling-3.2-flash-r9700-radiance

[![Version](https://img.shields.io/badge/release-v1.0.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v1.0.0)
[![Docker](https://img.shields.io/badge/ghcr.io-ling--3.2--flash--r9700--radiance:v1.0.0-blue.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

**Multi-modal KDA+MLA MoE inference engine for [OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) (`bailing_moe_v3_vl`: 72 layers [60 KDA + 12 MLA], Layer-72 `GlmMtp`, 512 routed + 1 shared expert, native `qwen3_moe_vit` vision) tuned for Dual AMD Radeon AI PRO R9700 (`gfx1201`, 2 x 32 GiB VRAM) + Dual Intel Xeon Platinum 8160 (`754 GiB` RAM, NUMA 0 pinned).**

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0` base + upstream `v2.7–v2.9` & `qwen38-radiance v3.0.0` Rust/gfx1201 stack) and hardened with compatible ports from [Affinity `v6.10.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity) and peer engines.

---

## Highlights (`v1.0.0`)

- **Outperforms `DeepSeek-V4.1-Flash-1017` on Terminal-Bench Core 0.1.1 (13 Tasks):** **`6 / 13` (`46.15%`)** vs `DS4.1-1017` `5 / 13` (`38.46%`) under identical `terminus-2` `1800s` long-budget runs (`--n-concurrent 1`).
- **2.72x Faster Cold Prefill vs Fork Baseline (`rc1`):** Peaks at **`510.7 tok/s`** at `33.9K` tokens (`509.2 tok/s` at `67.7K`, **`468.5 tok/s`** at `130.1K`) vs `187.6 tok/s` on `rc1`.
- **59.4x Prefix-Cached Warm TTFT (`130.1K` Tokens):** Drops Turn-2 TTFT from `277.65 s` cold to **`4.67 s`** (`129,024` cached tokens) with **`100%` NIAH recall (`0.6K–130.1K`)**.
- **Full Multimodal + Agent Stack Verified:** Think-OFF/ON reasoning, native PNG + Rsvg `.svg` vision, `<tool_call>` XML argument extraction (`split_thinking_fallback`), speculative MTP decoding (**`72.88%` warm pos-0 acceptance**, **`9.59 tok/s`** warm decode), `0` host-only GEMMs, `0` warnings.
- **Wave C Scheduler, Sampler & Kernel Tuning (`gfx1201`):**
  - `libr4d` zero-spill `expand_kv_wmma` / `expand_rows_wmma`, `attend`/`merge` occupancy tuning (`8, 16`), and `NARROW_TOK` (`32` VGPRs, `0` spills).
  - `rad-sched` `StepCost` `RADIANCE_SPEC_RECOVERY_V2=1`, `RADIANCE_SPEC_QUAD_PRIOR=1`, adaptive neighbor rescaling, and `SuffixGate` V2 (`RADIANCE_SUFFIX_GATE_V2=1`).
  - `rad-sample` `RADIANCE_DRY_GEN_ONLY=1`, `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1`, and `RADIANCE_THINK_FREEZE_BREAKER=1`.

---

## Benchmark Performance & Charts

### 1. Cold Prefill Scaling & Prefix-Cache Turn-2 Speedup (`v1.0.0` vs `rc1`)

![Ling-3.2-Flash Context Scaling and Prefix Cache](docs/charts/prefill_context_scaling.svg)

| Context Length | Cold Prefill (`tok/s`) | Cold TTFT (`s`) | Warm Cached TTFT (`s`) | Speedup | Junction (`°C`) | NIAH Recall |
|---:|---:|---:|---:|---:|---:|---|
| `608` tok | `104.1` | `5.84` | `6.20` (`<2048` ckpt) | `0.9×` | `57.0` | PASS |
| `4,248` tok | `259.5` | `16.37` | `3.90` (`4,096` cached) | `4.2×` | `58.0` | PASS |
| `19,588` tok | **`411.5`** | `47.61` | `5.30` (`18,432` cached) | `9.0×` | `57.0` | PASS |
| `33,888` tok | **`510.7`** | `66.36` | `4.99` (`32,768` cached) | `13.3×` | `57.0` | PASS |
| `67,688` tok | **`509.2`** | `132.93` | `3.57` (`67,584` cached) | `37.3×` | `58.0` | PASS |
| `130,086` tok | **`468.5`** | `277.65` | **`4.67`** (`129,024` cached) | **`59.4×`** | `85.0` | PASS |

### 2. Terminal-Bench Core 0.1.1 (13 Tasks) vs DeepSeek-V4.1-Flash-1017

![Terminal-Bench 13-Task Comparison](docs/charts/tb13_comparison.svg)

- **Resolved (`6 / 13`):** `sqlite-db-truncate`, `simple-web-scraper`, `heterogeneous-dates` *(beats DS4.1)*, `csv-to-parquet`, `fix-permissions`, `crack-7z-hash` *(beats DS4.1)*.
- **Full Breakdown & Raw Data:** [docs/benchmarks-v1.0.0.md](docs/benchmarks-v1.0.0.md), [docs/affinity-patch-audit.md](docs/affinity-patch-audit.md), [docs/related-engines-audit.md](docs/related-engines-audit.md), [docs/benchmarks-baseline-rc1.md](docs/benchmarks-baseline-rc1.md).

---

## Hardware & Container Quickstart

| Component | Production Verified Configuration |
|---|---|
| GPUs | Dual AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM/card, `235 W` cap, `-70 mV` UV) |
| Host CPU / RAM | Dual Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` RAM, NUMA node `0` pinned) |
| Model Artifact | `ling-3.2-flash-uncensored-w4nl64.rad` (`VRAM 15.91 GiB/card`, `host_pool 133.16 GiB`, `kv_cache 6.13 GiB` = `524,304` tok `bf16`) |
| Docker Image | `ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v1.0.0` (and `:latest`) |

```bash
docker pull ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v1.0.0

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
  ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v1.0.0 \
  --config /models/radiance.yaml
```

Built-in image defaults (`ENV` in [Dockerfile](Dockerfile)): `GPU_MAX_ALLOC_PERCENT=100`, `GPU_MAX_HEAP_SIZE=100`, `RADIANCE_DRY_GEN_ONLY=1`, `RADIANCE_SPEC_QUAD_PRIOR=1`, `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1`, `RADIANCE_THINK_FREEZE_BREAKER=1`, `RADIANCE_SPEC_RECOVERY_V2=1`, `RADIANCE_ADAPTIVE_COST_RESCALE=1`, `RADIANCE_SUFFIX_GATE_V2=1`.

---

## Building from Source

```bash
bash docker/build.sh -t 'gfx1201;gfx12-generic;gfx11-generic;gfx1151' -J 16 -B 5 -E dashboard_page
```

See [docs/GUIDE.md](docs/GUIDE.md), [docs/DOCKER.md](docs/DOCKER.md), and [CHANGELOG.md](CHANGELOG.md).
