# Benchmarks — `ling-3.2-flash-r9700-radiance v3.0.0`

- **Build:** `v3.0.0` (`feat/v3.0.0-holistic-r9700`, `OpenUncensored/Ling-3.2-flash-Uncensored`, container `ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad`, `284.84 GiB`)
- **Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM & `64 MiB` MALL per card, Socket-0 PCIe 3.0 x16) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4 across NUMA 0 & NUMA 1, AVX-512BW)
- **Production Config:** `tp: 2`, `tp-wire: wht6` (decode `<= 15` rows bit-exact `bf16`, prefill `2.67x` compressed), `kv-cache-dtype: i8`, `state-cache-dtype: f32`, `max-num-batched-tokens: 8192`, `checkpoint-interval: 8192`, `prefill-tail-snapshot: off`, `num-speculative-tokens: 3`, `draft-window: adaptive`, `thinking-token-budget: 2048`
- **Runtime ENVs (baked into `Dockerfile`):** `RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_CPU_TAIL=1`, `RADIANCE_CPU_TAIL_THREADS=22`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_SAM_PROGRESSION=1`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`, `RADIANCE_HOST_WAIT_SPIN_US=150`, `RADIANCE_KFD_PREFLIGHT=1`, `GPU_MAX_HW_QUEUES=1`

---

## 1. Release Progression Summary (`v1.0.0` -> `v3.0.0`)

| Metric | `v1.0.0` | `v1.1.0` | `v2.0.0` | `v2.1.0` | **`v3.0.0`** | Gain vs `v2.1.0` |
|---|---:|---:|---:|---:|---:|---:|
| Cold boot time | `~310 s` | `146.5 s` | `~145 s` | `143 s` | **`88–96 s`** | **`-33%` to `-38%`** |
| Decode arena (`T <= 32`) | `739 MiB` | `739 MiB` | `739 MiB` | `739 MiB` | **`138.94 MiB`** | **`-600 MiB/card` (`+1.20 GiB` lent)** |
| Decode resident expert slots/card | `~450` | `~450` | `2,007` | `2,768` | **`5,365`** (`2,763` slab + `1,862` arena + `740` KV) | **`+93.8%`** |
| Single-stream decode median (`ab_decode`) | `~8.8 tok/s` | `8.81 tok/s` | `10.36 tok/s` | `10.44 tok/s` | **`36.20 tok/s`** (`35.24` cold-start) | **`3.47x`** |
| Single-stream decode peak | `9.59 tok/s` | `9.6 tok/s` | `10.69 tok/s` | `10.86 tok/s` | **`39.99 tok/s`** | **`3.68x`** |
| Warm `c=1` decode (`bench_ling32`) | `9.59 tok/s` | `9.59 tok/s` | `~10.3 tok/s` | `9.84 tok/s` | **`32.51 tok/s`** | **`3.30x`** |
| Concurrent `c=2` aggregate decode | `9.02 tok/s` | `9.17 tok/s` | `10.4 tok/s` | `10.73–11.35 tok/s` | **`29.33 tok/s`** (`[18.81, 24.94]`) | **`2.58x–2.73x`** |
| 10-task IQ (`--reasoning-effort low`) | — | `9/10` (`8.98 tok/s`) | `10/10` (`10.55 tok/s`) | `10/10` (`10.86 tok/s`) | **`10/10` (`30.84–31.34 tok/s`, `39.55` peak)** | **`2.88x` speed, `10/10` parity** |
| True 0%-cached 34K cold prefill\* | — | — | — | `~309–365 tok/s`\* | **`659.2 tok/s`** (`51.44 s`) | **`~1.8x–2.1x`** |
| True 0%-cached 67.7K cold prefill\* | — | — | — | `~309 tok/s`\* | **`609.0 tok/s`** (`111.17 s`) | **`~1.97x`** |
| True 0%-cached 130.1K cold prefill\* | — | — | — | `~193 tok/s`\* (`224.5s` half-cached) | **`472.1 tok/s`** (`275.58 s` full 0%-cached) | **`~2.45x`** |
| **130.1K long-context decode** | — | — | — | `0.75 tok/s` (`1.31` post-vec) | **`8.29 tok/s`** | **`11.05x`** (`6.33x` vs post-vec) |
| Vision PNG / SVG end-to-end | `5.69 / 7.23 s` | `5.74 / 6.92 s` | `5.2 / 7.0 s` | `5.20 / 6.97 s` | **`4.65 / 5.01 s`** | **`-11% / -28%`** |
| Terminal-Bench Core (`TB13`) | `6/13` (`46.15%`) | `7/13` comb. | `7/13` (`53.85%`) | `7/13` (`53.85%`) | **`8/13` (`61.54%`)** | **`+1` task (`write-compressor` PASS; ties Qwen3.8-Next, `-31%` wall time)** |

*\*Benchmark integrity note: Prior `bench_v210.json` runs placed `filler * half` before `[SECRET_{tag}]`, allowing `/models/pcache-ling32-w4nl64.bin` and earlier context cells to pre-cache up to ~50% of cold prompts (`34.9K` uncached took `113.0s` = `~309 tok/s`; `64.5K` uncached took `334.7s` = `~193 tok/s`). `v3.0.0` enforces a byte-0 `[BENCH_HEADER_{tag}]\n` nonce and verifies `cold_cached_tokens == 0` on every cell.*

---

## 2. True 0%-Cached Long-Context & NIAH Scaling (`scratch/bench_step3a.json`)

Every cell verified `cold_cached_tokens == 0`, **`12/12` (100%) cold & warm NIAH pass**, and dual-R9700 junction **`51–58°C`** (well below `106°C` thermal gate):

| Context (tokens) | `cold_cached` | Cold TTFT | **Cold Prefill** | **Long-Ctx Decode** | Warm TTFT | `warm_cached` | Warm Speedup | NIAH (Cold/Warm) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `626` | `0` | `5.57 s` | `112.5 tok/s` | `28.66 tok/s` | `5.54 s` | `0` | `1.0x` | PASS / PASS |
| `4,266` | `0` | `10.15 s` | `420.2 tok/s` | `12.07 tok/s` | `10.14 s` | `0` | `1.0x` | PASS / PASS |
| `19,606` | `0` | `28.07 s` | **`698.4 tok/s`** | `7.27 tok/s` | `5.68 s` | `16,384` | `4.9x` | PASS / PASS |
| `33,906` | `0` | `51.44 s` | **`659.2 tok/s`** | `8.39 tok/s` | **`4.33 s`** | `32,768` | **`11.9x`** | PASS / PASS |
| `67,706` | `0` | `111.17 s` | **`609.0 tok/s`** | `4.39 tok/s` | **`5.12 s`** | `65,536` | **`21.7x`** | PASS / PASS |
| `130,106` | `0` | `275.58 s` | **`472.1 tok/s`** | **`8.29 tok/s`** | **`27.44 s`** | `122,880` | **`10.0x`** | PASS / PASS |

---

## 3. Op Call-Count & Kernel Selection Comparison (`--debug-graph` & Recorded Pass)

Comparing `v2.1.0`-equivalent graph (`RADIANCE_LING_FOLD=0 RADIANCE_LING_MULTI=0 RADIANCE_LING_CHAIN=0`) vs `v3.0.0` default (`tp=2`, `tp-wire: wht6`, `kv-cache-dtype: i8`, `n_spec=3`):

| Metric / Op Category | `v2.1.0` | `v3.0.0` | Delta | Effect |
|---|---:|---:|---:|---|
| Native `libr4d` device bands | `3,776` | **`3,849`** | **`+73`** | Promoted all `126` `kda_update` bands + `73` multi-output GEMMs to native RDNA4 |
| Fallback `libgeneric` device bands | `568` | **`425`** | **`-143` (`-25.2%`)** | Eliminated generic KDA + folded residual adds |
| Residual `add` ops | `146` | **`3`** | **`-143`** | Folded into `ar_rmsnorm_had_quant_i8g` across all 72 trunk layers |
| Fused `ar_rmsnorm_had_quant_i8g` bands | `0` | **`287`** (`143` exact + `144` wht6) | **`+287`** | Single fused TP2 all-reduce + residual + RMSNorm + Hadamard int8 quant |
| Multi-output `gemm_nt_q_multi` (`T <= 16`) | `0` | **`73`** (`63` KDA `qfg` + `10` MLA `qb`) | **`+73`** | **`-136` GEMM launches/pass** |
| External `shared_one` `fill` launches/pass | `69` | **`1`** | **`-68`** | Single buffer fill shared across all 69 routed layers |
| `silu_step` + quant launches/pass | `144` | **`72`** | **`-72`** | Native `ACT == 4` inside `gated_had_quant_i8g` |
| **Recorded trunk decode pass dispatches (`T=4`)** | `~2,191` | **`1,762`** (`293` unordered/chained) | **`-429` (`-19.6%`)** | Lower AQL submit overhead + `r4dchain` packet pipelining |

---

## 4. RDNA4 (`gfx1201`) ELF Register & Scratch Spill Audit (`llvm-readelf --notes`)

| Kernel Object / Symbol | Prior (`v2.1.0`) | **`v3.0.0`** | LDS | Scratch Spill |
|---|---|---|---:|---:|
| `r4d_kda.hip.o` (`kda_update_k128_v128_bf16`, all variants) | *(was `libgeneric`)* | **`46–95` VGPRs** | `0 B` | **`0 B`** |
| `r4d_mla.hip.o` `attend_paged_tile<false, int8_t>` | `256` VGPRs, `116 B` spill | **`146` VGPRs (`-110`)** | `57,224 B` | **`0 B`** |
| `r4d_mla.hip.o` `attend_paged_tile<true/false, bf16/fp8>` | `182–256` VGPRs | **`68–182` VGPRs** | `57,096 B` | **`0 B`** |
| `r4d_mla.hip.o` `attend<paged, bf16/fp8/i8>` | `64–100` VGPRs | **`64–100` VGPRs** | `0 B` | **`0 B`** |
| `r4d_mla.hip.o` `expand_kv_wmma<bf16/fp8/i8>` | `96–183` VGPRs | **`96–183` VGPRs** | `4.5–18.0 KiB` | **`0 B`** |

---

## 5. Step-by-Step Optimization & Pass-2 A/B Log (`scratch/ab_results.jsonl`)

| Stage / Experiment | Median Decode (`ab_decode`) | Peak Decode | True 0%-Cached 34K Cold Prefill | Notes |
|---|---:|---:|---:|---|
| `v2.1.0` baseline (`baseline_v210_cardclock.json`) | `10.44 tok/s` | `10.86 tok/s` | `~309–365 tok/s`\* | `566.78 ms/step`, GPU PCIe-bound MoE |
| Step 1 (`8ae55d8b`): Dual-NUMA + THP + AVX-512BW `CPU-TAIL` | `32.03 tok/s` | `33.2 tok/s` | `~365 tok/s` | `3.07x` decode jump, `13/13` `cputail_test` |
| Step 2A (`ec58f84b`): `silu_step` + `LayerFold` + `32`-tok arena | `35.85 tok/s` | `37.34 tok/s` | `~365 tok/s` | `+11.9%` vs Step 1, `+1.20 GiB` VRAM lent |
| Step 2B (`2e697683`): `r4d_kda.hip` + multi-output GEMM + `n_spec=3` | **`36.20 tok/s`** | `39.16 tok/s` | `~365 tok/s` | `10/10` IQ (`30.97 tok/s`), `98s` boot |
| Step 3A (`1ead013b`): `r4d_mla.hip` 0-spill + `8K ckpt` + `tp-wire: wht6` | `35.52 tok/s` | `39.55 tok/s` | **`659.2 tok/s`** | `10/10` IQ (`31.34 tok/s`), `130.1K` decode `8.29 tok/s` |
| Step 3A reject: `max-num-batched-tokens: 16384` | `34.36 tok/s` | `38.41 tok/s` | `394.7 tok/s` | Exceeded `kScratchRows=8192`, disabled decomp MLA |
| Step 4 (`9146052f`): Rust `rad-schemas` + `TokenizerBridge` cache + SAM | `34.11 tok/s` (cold) | `38.98 tok/s` | `656.6 tok/s` | `10/10` IQ (`30.84 tok/s`), `draft_accept 0.480` |
| **Pass-2 Win: `RADIANCE_CPU_TAIL_THREADS=22`** | **`35.24 tok/s`** (cold) / **`36.2+`** warm | **`39.99 tok/s`** | **`656.5 tok/s`** | `CPU-TAIL` `543/577 -> 469/493 us/layer`, **`136.4–138.8 GB/s`** DDR4 |

---

## 6. Verification Gates

- `cargo test --offline --workspace`: **100% PASS** (`0` failures across all 15 workspace crates, including `rad_schemas` and `digit_vocab_table_and_stride1_progression`).
- `scripts/audit_cpu_isa.py build-hip`: **`0 violation(s)`** across all 7 portable binaries + `librad_rust.a`.
- `ctest` unit gates: `cputail_test` (`13/13` PASS), `ops_doc` PASS, `bailing_hybrid_arch_test` (`15/15` cases, `9,741` checks `ok`).
- Rust `rad-schemas` live CLI: `./build-hip/bin/rad-schemas libr4d.so libgeneric.so` -> `12 op(s) declared by more than one plugin, 0 disagree.`
- `verify_ling32_gpu.py`: **`9/9` PASS** (Think-OFF `391`, Think-ON `502`, PNG+SVG Vision, tool call, uncensored stack overflow, `draft_acceptance_ratio = 0.480`).
- `bench_verbosity_iq.py --reasoning-effort low`: **`10/10` PASS** (`4,683` tok, `30.84–31.34 tok/s`, peak `39.55 tok/s`).
- **Terminal-Bench Core 0.1.1 (`ling32_tb13_v300`, `terminus-2`, `1800s` budget):** **`8 / 13` (`61.54%`)** in `2h 20m` (vs `3h 22m` in `v2.1.0`), live multi-turn decode `21–36.7 tok/s`:
  - **Resolved (`8`):** `crack-7z-hash` (`2/2`), `csv-to-parquet` (`2/2`), `fix-permissions` (`1/1`), `heterogeneous-dates` (`3/3`), `password-recovery` (`2/2`), `simple-web-scraper` (`5/5`), `sqlite-db-truncate` (`1/1`), **`write-compressor` (`3/3`, NEW WIN — previously failed in `v1.0.0–v2.1.0`)**.
  - **Unresolved (`unset`, `4`):** `git-multibranch` (`0/1`), `nginx-request-logging` (`5/8`), `path-tracing` (`3/4`), `vim-terminal-task` (`4/5`).
  - **Timed out (`1`):** `polyglot-c-py` (`0/1`).
