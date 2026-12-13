# Benchmarks — `ling-3.2-flash-r9700-radiance v2.1.0`

- **Build:** Branch `feat/v2.1.0-pass2` (`OpenUncensored/Ling-3.2-flash-Uncensored`, container `ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad`, 286G)
- **Hardware:** 2x AMD Radeon AI PRO R9700 (`gfx1201`, 31.86 GiB VRAM/card) + Dual Intel Xeon Platinum 8160 (`754 GiB` RAM, NUMA 0 pinned)
- **Config:** `kv-cache-dtype: i8`, `state-cache-dtype: f32`, `num-speculative-tokens: 3`, `thinking-token-budget: 2048`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`, `max-num-batched-tokens: 8192`

---

## 1. Per-Card VRAM Layout Evolution

| Metric (per card) | `v1.1.0` (`w4nl64`, `bf16` KV) | `v2.0.0` (`iq8rkda`, `bf16` KV) | `v2.1.0` (`iq8rkda`, `i8` KV) |
|---|---:|---:|---:|
| Static weights | 14.22 GiB | 8.36 GiB | **8.36 GiB** |
| MLA + KDA KV cache (`524,336` tok pool) | 6.13 GiB | 6.13 GiB | **3.34 GiB (`5.66 KiB/tok`)** |
| Resident routed experts (`mover` slab) | 1.7 GiB | 7.72 GiB (`2007` slots) | **10.45 GiB (`2768` slots, +761)** |

---

## 2. Quality & Conciseness (`bench_verbosity_iq.py`, `verify_ling32_gpu.py`)

| Run | KV Dtype | Prompt Reasoning Effort | IQ Pass | Total Completion | Reasoning | Content | Decode |
|---|---|---|---:|---:|---:|---:|---:|
| `v1.1.0` (`verbosity_v110.json`) | `bf16` | default | `9/10` (`code_race` timeout) | 7,735 tok | 6,988 | 747 | 8.98 tok/s |
| `v2.0.0` (`fp8 low`) | `fp8_e4m3` | `low` (`SOFT_CLOSE=0.75`) | `9/10` (`linux_cmd` `<tool_call>` fail) | 3,900 tok | — | — | — |
| `v2.0.0` (`verbosity_v200_kvbf16_low.json`) | `bf16` | `low` (`SOFT_CLOSE=0.75`) | **`10/10`** | 4,530 tok | 3,433 | 1,097 | 10.55 tok/s |
| **`v2.1.0` (`verbosity_v210.json`)** | **`i8`** | **`low` (`SOFT_CLOSE=0.75`)** | **`10/10`** (`linux_cmd` PASS) | **4,491 tok (-41.9%)** | **3,596** | **895** | **10.86 tok/s** |

- `verify_ling32_gpu.py`: **9/9 PASS** (think-off `391`, think-on `502`, PNG+SVG vision, JSON weather tool call, uncensored x86 stack overflow).

---

## 3. Decode Throughput & Long-Context NIAH Scaling (`bench_v210.json`, `bench_v210_longctx.json`)

- **`ab_decode.py kvi8` (4-prompt median, `thinking=False`):** **`10.44 tok/s`** (`[10.08, 10.38, 10.50, 10.59]`) vs `10.36 tok/s` (`kvbf16`) and `8.81 tok/s` (`v1.1.0` baseline).
- **Speculative depth A/B sweep (`bf16` KV):** depth `3` = **`10.36 tok/s`**, depth `4` = `9.42 tok/s`, depth `5` = `9.66 tok/s` (kept `num-speculative-tokens: 3`).
- **`bench_ling32.py` concurrency & vision (`v2.1.0` post-vectorize):**
  - `c=2` aggregate decode: **`11.35 tok/s`** (`[6.84, 6.51]`), `c=2` pre-vectorize: `10.73 tok/s`.
  - Vision PNG: `5.20–5.41s` (`"A green square."`); Vision SVG: `6.97–6.99s` (`"red square rotated 45 degrees"`).
  - Live TB13 multi-turn decode (`5K–14.2K` context): **`11.4–12.6 tok/s`**.

| Context (tokens) | Cold NIAH | Warm NIAH | Cold Prefill (`v2.0.0` `fp8`) | Cold Prefill (`v2.1.0` `i8`) | Warm TTFT | Speedup |
|---:|:---:|:---:|---:|---:|---:|---:|
| 608 | PASS | PASS | 111.6 tok/s | 110.9 tok/s | 5.80s | 0.9x |
| 4,248 | PASS | PASS | 380.7 tok/s | 378.7 tok/s | 3.53s | 3.2x |
| 19,588 | PASS | PASS | 610.8 tok/s | **965.9 tok/s (+58%)** | 6.14s | 3.3x |
| 33,888 | PASS | PASS | 788.6 tok/s | **968.8 tok/s (+23%)** | 4.69s | 7.5x |
| 67,688 | PASS | PASS | 760.9 tok/s | **599.0** (`562.4` post-vec) tok/s | 5.47–5.71s | 20.6–21.1x |
| 130,088 | PASS | PASS | 619.1 tok/s | `388.6` -> **579.5 tok/s*** | 6.91–6.98s | 32.1–48.4x |

\*Vectorizing `attend_paged_tile<false, int8_t>` with 4-byte aligned `uint32_t` loads in `libr4d/r4d_mla.hip` raised `130.1K` cold prefill from `388.6` -> **`579.5 tok/s`** (`+49%`, TTFT `334.74s -> 224.47s`) and decode from `0.75` -> **`1.31 tok/s`**, eliminating repeated 5s stall warnings (`bench_v210_longctx.json`). Max thermal across all runs stayed `<= 97°C` junction (`< 106°C` limit).

---

## 4. Terminal-Bench Core (`ling32_tb13_v210`, `terminus-2`)

**Result:** **`7 / 13` (`53.85%`)** — exact parity with `v2.0.0` (`bf16` KV) and **`+4` tasks over `v1.0.0` (`3/13`)**:
- **Resolved (7):** `password-recovery`, `crack-7z-hash`, `heterogeneous-dates`, `fix-permissions`, `sqlite-db-truncate`, `simple-web-scraper`, `csv-to-parquet`
- **Unresolved (`unset`, 4):** `git-multibranch`, `nginx-request-logging`, `path-tracing`, `vim-terminal-task`
- **Timed out (`agent_timeout`, 2):** `write-compressor`, `polyglot-c-py`

---

## 5. Verification Gates

- `cargo test --offline --workspace`: **0 warnings, 0 failures** (`24` `rad_server`, `5` `rad_tools`).
- `build-hip` full CTest: **`249/249` passed** (`-LE "gpu|oot|parity" -E "dashboard_page|trigger_test|hostbench_test_perf"`; `8` device-only targets skipped) + standalone **`trigger_test` (`0.31s`)** and **`hostbench_test_perf` (`2.55s`)** passed.
- `r4d_emu_mla` & `bailing_hybrid_arch_test`: **`i8kv` (`pow2` & `scaled` decode/tile, `expand` pitch `580`) PASS**, `0` differ on `pow2`/`expand`.
- `r4d_selftest`: **`537 rows` (`0` failures, `279` skipped)**.
- `audit_hip_spills.py`: **`0` spills** on all new `int8_t` kernels in `r4d_mla.hip.o`.
- `audit_cpu_isa.py`: **`0 violation(s)`** across all 7 portable binaries.
