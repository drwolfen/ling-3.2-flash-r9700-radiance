# ling-3.2-flash-r9700-radiance

[![Version](https://img.shields.io/badge/release-v3.0.0-brightgreen.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/releases/tag/v3.0.0)
[![Docker](https://img.shields.io/badge/ghcr.io-ling--3.2--flash--r9700--radiance:v3.0.0-blue.svg)](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/pkgs/container/ling-3.2-flash-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

**Holistically optimized multimodal KDA+MLA MoE inference engine for [OpenUncensored/Ling-3.2-flash-Uncensored](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) (`bailing_moe_v3_vl`: 73 layers [63 KDA + 9 trunk MLA + 1 MTP MLA; 4 dense + 69 MoE], Layer-72 `GlmMtp`, 512 routed + 1 shared expert, native `qwen3_moe_vit` vision) tuned for Dual AMD Radeon AI PRO R9700 (`gfx1201`, 2 x 31.86 GiB VRAM, 64 MiB MALL) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4 across NUMA 0 & NUMA 1, AVX-512BW).**

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0` base + upstream `v2.7–v2.9` & `qwen38-radiance v3.0.0` Rust/gfx1201 stack) and engineered with compatible ports from [Affinity `v6.10.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity) and three full hardware/cache optimization passes (`v1.0.0` -> `v2.1.0` -> **`v3.0.0`**).

---

## Highlights (`v3.0.0`)

- **`3.47x` Faster Decode (`10.44 -> 36.20 tok/s` median, `39.99 tok/s` peak) with `10/10` IQ Preserved:**
  - Dual-NUMA host pool (`RADIANCE_DUAL_NUMA_POOL=1`) + `2 MiB` THP + adaptive `32 GiB` KFD lock + **`AVX-512BW` (no VNNI required) `w4nl64`/`i8` `CPU-TAIL`** (`RADIANCE_CPU_TAIL=1`, Pass-2 tuned `RADIANCE_CPU_TAIL_THREADS=22`) sustains **`136.4–138.8 GB/s`** across 12 DDR4 channels (`469–493 us/layer`, `0` merge timeouts), completely bypassing Socket-0 PCIe 3.0 x16 for non-resident routed experts during decode and cutting cold boot from **`143s -> 88–96s`**.
  - Concurrent `c=2` aggregate decode jumped **`2.73x`** (`10.73 -> 29.33 tok/s`), and `bench_verbosity_iq.py --reasoning-effort low` scores **`10/10` at `30.84–31.34 tok/s`** (`39.55 tok/s` peak, `2.88x` vs `v2.1.0`).
- **GPU Graph Fusion, Native RDNA4 KDA & `+1.20 GiB` Decode VRAM Reclaimed (`-19.6%` GPU Dispatches):**
  - Added native `libr4d/r4d_kda.hip` (Wave32 DPP reductions, non-temporal `128x128` state loads/stores preserving `64 MiB` MALL, `r4dchain` AQL chaining, **`0` scratch spills, `0 B` LDS**), `gemm_iq8r_multi_m16` fusing KDA `{qkv, forget, gate}` & MLA `{q_rope, q_nope}` (`-136` GEMM launches/pass), native `act="silu_step"` (`ACT == 4`) in `gated_had_quant_i8g`, `LayerFold` (`ar_rmsnorm_had_quant_i8g`, `add` ops `146 -> 3`), external `shared_one` (`fill` `69 -> 1`), and `RAD_CHAIN_ALWAYS`.
  - Added a `32`-token decode arena probe + `shrink_decomp`, shrinking the decode activation arena **`739.02 -> 138.94 MiB/card`** and lending **`7.03 GiB` (`1,862` slots/card)** + **`2.79 GiB` KV (`740` slots/card)** -> **`5,365` resident expert slots/card** during decode.
- **Zero-Spill `r4d_mla.hip`, `11.05x` Long-Context Decode & `2.0x–2.45x` True 0%-Cached Cold Prefill:**
  - Eliminated `attend_paged_tile<false, int8_t>`'s `uint16_t held[64]` register spill (**`256` VGPRs / `116 B` spill -> `146` VGPRs / `0 B` spill**) via `16 KiB` LDS `keys_t`, single `32`-bit aligned `f16_scale_pair` `(ks, vs)` loads/stores, and a zero-ABI-break `128`-bit coalesced `9,280 B` (`580 x uint4`, `64 B`-aligned) page fast path -> **`130.1K` long-context decode jumped `11.05x` (`0.75 -> 8.29 tok/s`)**!
  - Unclamped `8,192`-token prefill chunks (`checkpoint-interval: 8192`, `prefill-tail-snapshot: off`) + `tp-wire: wht6` (`exact_rows = 15` keeps decode bit-exact `bf16` while compressing prefill TP2 reductions `2.67x`) deliver **`698.4 tok/s`** (`19.6K`), **`659.2 tok/s`** (`33.9K`), **`609.0 tok/s`** (`67.7K`), and **`472.1 tok/s`** (`130.1K`) with verified `cold_cached_tokens == 0` and **`12/12` (100%) cold & warm NIAH** (`4.33–5.12 s` warm TTFT, max `58°C` junction).
- **Rust CLI Coverage, Multi-Threaded Host Caches & Upstream `v2.9` Ports:**
  - Ported `tools/rad_schemas.cpp` into Rust (`crates/rad-tools/src/rad_schemas.rs`), added `DigitVocabTable` + stride-1 progression (`RADIANCE_SAM_PROGRESSION=1`) in `crates/rad-sched/src/suffix.rs`, multi-threaded `TokenizerBridge::prewarm_token_caches()` (`O(1)` lock-free SSE detokenization), `sync_residency` `t.pend` dedup, keep-alive/parallel Python benchmarks, and upstream `v2.7–v2.9` GPU fixes (`hip_submit_mu()` in `lq_tcq_gpu.hip`/`lq_ggml_gpu.hip`, `r4d_gemm_iqr.hip` chain flag, 64-bit offsets in `r4d_gemm_mxfp4a8_tiled.hip` & `r4d_gemm_w4a8_prefill.hip`).

![Ling-3.2-Flash v3.0.0 Decode Progression](docs/charts/v3_decode_progression.svg)

---

## Benchmark Performance & Charts

### 1. True 0%-Cached Cold Prefill & Prefix-Cache Scaling (`v3.0.0`)

![Ling-3.2-Flash Context Scaling and Prefix Cache](docs/charts/prefill_context_scaling.svg)

| Context Length | `cold_cached` | `v3.0.0` Cold Prefill | `v3.0.0` Cold TTFT | `v3.0.0` Long-Ctx Decode | `v3.0.0` Warm TTFT | Warm Speedup | NIAH Recall |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| `626` tok | `0` | `112.5 tok/s` | `5.57 s` | `28.66 tok/s` | `5.54 s` | `1.0x` | PASS / PASS |
| `4,266` tok | `0` | `420.2 tok/s` | `10.15 s` | `12.07 tok/s` | `10.14 s` | `1.0x` | PASS / PASS |
| `19,606` tok | `0` | **`698.4 tok/s`** | `28.07 s` | `7.27 tok/s` | `5.68 s` | `4.9x` | PASS / PASS |
| `33,906` tok | `0` | **`659.2 tok/s`** | `51.44 s` | `8.39 tok/s` | **`4.33 s`** | **`11.9x`** | PASS / PASS |
| `67,706` tok | `0` | **`609.0 tok/s`** | `111.17 s` | `4.39 tok/s` | **`5.12 s`** | **`21.7x`** | PASS / PASS |
| `130,106` tok | `0` | **`472.1 tok/s`** | `275.58 s` | **`8.29 tok/s` (`11.05x`)** | **`27.44 s`** | **`10.0x`** | PASS / PASS |

### 2. Terminal-Bench Core 0.1.1 (13 Tasks) vs DeepSeek-V4.1-Flash-1017 & Qwen3.8-Next

![Terminal-Bench 13-Task Comparison](docs/charts/tb13_comparison.svg)

- **Resolved (`8 / 13` [`61.54%`] single run `v3.0.0`, `2h 20m` wall time, `21–36.7 tok/s` live turns):** `crack-7z-hash` *(beats DS4.1)*, `csv-to-parquet`, `fix-permissions`, `heterogeneous-dates` *(beats DS4.1)*, `password-recovery` *(beats DS4.1)*, `simple-web-scraper`, `sqlite-db-truncate`, **`write-compressor`** *(NEW WIN in `v3.0.0`, beats DS4.1 & `v2.1.0`; ties `Qwen3.8-Next` `8/13`!)*.
- **Benchmark & Retrospective Reports:** [docs/benchmarks-v3.0.0.md](docs/benchmarks-v3.0.0.md), [docs/pass3-holistic-retrospective-v3.md](docs/pass3-holistic-retrospective-v3.md), [docs/benchmarks-v2.1.0.md](docs/benchmarks-v2.1.0.md), [docs/pass2-retrospective-v2.md](docs/pass2-retrospective-v2.md), [docs/benchmarks-v2.0.0.md](docs/benchmarks-v2.0.0.md), [docs/benchmarks-v1.1.0.md](docs/benchmarks-v1.1.0.md), [docs/benchmarks-v1.0.0.md](docs/benchmarks-v1.0.0.md), [docs/affinity-patch-audit.md](docs/affinity-patch-audit.md), [docs/related-engines-audit.md](docs/related-engines-audit.md).

---

## Hardware & Container Quickstart

| Component | Production Verified Configuration (`v3.0.0`) |
|---|---|
| GPUs | Dual AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM & `64 MiB` MALL/card, `235 W` cap, `-70 mV` UV) |
| Host CPU / RAM | Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW `CPU-TAIL` `22` workers/rank) |
| Model Artifact | `ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad` (`284.84 GiB`; `8.36 GiB` static + `5,365` decode resident expert slots/card [`2,763` slab + `1,862` arena loan + `740` KV loan], `kv_cache 3.34 GiB` = `524,336` tok scaled `i8`) |
| Runtime Config | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: i8`, `state-cache-dtype: f32`, `max-num-batched-tokens: 8192`, `checkpoint-interval: 8192`, `prefill-tail-snapshot: off`, `num-speculative-tokens: 3`, `draft-window: adaptive`, `thinking-token-budget: 2048` |
| Docker Image | `ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v3.0.0` (and `:latest`) |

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

Built-in image defaults (`ENV` in [Dockerfile](Dockerfile)): `GPU_MAX_ALLOC_PERCENT=100`, `GPU_MAX_HEAP_SIZE=100`, `GPU_MAX_HW_QUEUES=1`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_CPU_TAIL=1`, `RADIANCE_CPU_TAIL_THREADS=22`, `RADIANCE_HOST_WAIT_SPIN_US=150`, `RADIANCE_KFD_PREFLIGHT=1`, `RADIANCE_DRY_GEN_ONLY=1`, `RADIANCE_SPEC_QUAD_PRIOR=1`, `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1`, `RADIANCE_THINK_FREEZE_BREAKER=1`, `RADIANCE_SPEC_RECOVERY_V2=1`, `RADIANCE_ADAPTIVE_COST_RESCALE=1`, `RADIANCE_SUFFIX_GATE_V2=1`, `RADIANCE_SAM_PROGRESSION=1`, `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`.

---

## Building from Source

```bash
bash docker/build.sh -t 'gfx1201;gfx12-generic;gfx11-generic;gfx1151' -J 8 -B 10 -E 'dashboard_page|trigger_test|hostbench_test_perf'
```

See [docs/GUIDE.md](docs/GUIDE.md), [docs/DOCKER.md](docs/DOCKER.md), and [CHANGELOG.md](CHANGELOG.md).
