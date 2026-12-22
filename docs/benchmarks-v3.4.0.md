# Benchmarks — `ling-3.2-flash-r9700-radiance v3.4.0`

- **Build:** `v3.4.0` (`feat/v3.4.0-gap-closure`, Pass 8 + Pass 9 gap-closure release against DeepSeek-V4.1-Flash-1214 Affinity `v6.17.0`)
- **Commits:** [`9ea4cbc6`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/9ea4cbc6) (upstream `v2.12.0` + PR `#1617`/`#1624`), [`5a9bf315`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/5a9bf315) (`CPU-TAIL` AVX-512BW + auto fused A+B + DMA pacing + 68-cut refresh), [`2a5bf18b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/2a5bf18b) (`libr4d` wave32 router + chained `m16` BF16 GEMM + `gfx1201` opts), [`414e2386`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/414e2386) (`bailing_hybrid` shared-expert overlap + sharded MTP + `window_for_ctx()` + Dockerfile ISA gate)
- **Model:** [`OpenUncensored/Ling-3.2-flash-Uncensored`](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) — pre-converted `RAD2` container [`Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA) (`ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad`, `281.99 GiB` weights / `282.28 GiB` file)
- **Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `31.86 GiB` VRAM & `64 MiB` MALL per card, `235 W` / `-70 mV`) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4 across NUMA 0 & NUMA 1, AVX-512BW)
- **Production Config (`radiance.yaml`):** `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: i8`, `state-cache-dtype: f32`, `max-num-batched-tokens: 32768`, `prefill-span: 4`, **`prefill-span-min: 8192`** (changed from `16384`), `prefill-span-first: on`, `checkpoint-interval: 8192`, `checkpoint-slots: 64`, `prefill-tail-snapshot: on`, `prefix-resume: nearest`, `memory.queue-reserve: 1`, `draft-expert-placement: balanced`, `expert-profile: /models/ling32-expert-profile.json`, `num-speculative-tokens: 3`, `draft-window: adaptive`
- **Runtime ENVs (baked into `Dockerfile` / systemd unit):** `RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_CPU_TAIL=1`, `RADIANCE_CPU_TAIL_THREADS=23`, `RADIANCE_CPU_TAIL_PF=2`, **`RADIANCE_CPU_TAIL_PREFILL_MAX=256`** (raised from `64`), `RADIANCE_MLA_PAGED_MR=0`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_SAM_PROGRESSION=1`, `RADIANCE_DRY_SKIP_CONSTRAINED=1`, `RADIANCE_DRY_SKIP_THINK=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, `RADIANCE_KFD_PREFLIGHT=1`, `GPU_MAX_HW_QUEUES=1`
- **New Default Engine Knobs:** `RADIANCE_LING_SHEXP_OVERLAP=1`, `RADIANCE_MTP_EH_SHARD=1`, `RADIANCE_MOVER_DEFER_BUSY=1`, `RADIANCE_MOVER_SKIP_STAGED=1`, `RADIANCE_CPU_TAIL_FUSE_AB` auto (`-1`: enables when `rows > 16 && tasks >= 4 * nthr`), `RADIANCE_DRAFT_RESIDENCY_MULT=3.0`

---

## 1. Release Progression (`v3.0.0` → `v3.4.0`) & Gap vs Affinity `v6.17.0`

| Metric | `v3.0.0` | `v3.2.0` | `v3.3.0` | **`v3.4.0` (Shipped)** | Delta (`v3.4.0` vs `v3.3.0`) | DeepSeek-V4.1 Affinity `v6.17.0` (Ref) |
|---|---:|---:|---:|---:|---:|---:|
| `c=1` Warm decode (`bench_ling32`) | `~29` | `29.66 tok/s` | `33.98–35.28` | **`36.54 tok/s`** *(A/B `44.6–46.0`)* | **`+3.6%` to `+7.5%`** | `59.7–67.3 tok/s` |
| Hermes agentic warm median decode | `—` | `37.87 tok/s` | `32.37 tok/s` | **`47.16 tok/s`** | **`+45.7%`** | `—` |
| Hermes agentic peak decode (`54.9K` ctx) | `—` | `38.70 tok/s` | `44.46 tok/s` | **`57.29 tok/s`** | **`+28.9%`** | `—` |
| Hermes agentic 8-turn total wall | `—` | `~189 s` | `138.31 s` | **`112.30 s`** | **`-18.8%`** | `—` |
| Concurrent `c=2` aggregate (`bench_ling32`) | `29.33` | `29.33` | `44.43 tok/s` | **`50.81 tok/s`** *(A/B `63.33`)* | **`+14.4%`** | `—` |
| 10-Task IQ (`--reasoning-effort low`) | `10/10` (`31.3`) | `10/10` (`29.1`) | `10/10` (`35.63`) | **`10/10` (`41.42 tok/s`, pk `49.33`)** | **`+16.3%`** | `10/10` |
| Vision PNG / SVG latency | `—` | `—` | `5.05 / 5.28 s` | **`2.16 / 3.02 s`** | **`2.3× / 1.75×` faster** | `—` |
| `8.4K` cold TTFT / prefill | `—` | `—` | `14.24 s / 591.8` | **`10.31 s / 817.6 tok/s`** | **`-27.6%` TTFT (`+38.2%`)** | `—` |
| `8.4K` warm TTFT (`nearest`) | `—` | `—` | `3.53 s` | **`0.30 s`** (`34.6×` vs cold) | **`11.8×` faster** | `—` |
| `19.6K` cold prefill (`0%`-cached) | `698.4` | `740.6` | `1,638.7 tok/s` | **`1,631.4 tok/s`** (`12.02 s`) | parity (`-0.4%`) | `—` |
| `33.9K` cold prefill (`0%`-cached) | `659.2` | `743.3` | `1,734.0 tok/s` | **`1,661.9 tok/s`** (`20.40 s`) | `-4.2%` | `—` |
| `67.7K` cold prefill (`0%`-cached) | `609.0` | `769.1` | `1,721.1 tok/s` | **`1,660.2 tok/s`** (`40.78 s`) | `-3.5%` | `2,920–2,934 tok/s` (`64K`) |
| `130.1K` cold prefill (`0%`-cached) | `472.1` | `749.0` | `1,529.4 tok/s` | **`1,474.5 tok/s`** (`88.24 s`) | `-3.6%` | `—` |
| **`130.1K` cold 32-tok decode** | `—` | `—` | `9.68 tok/s` | **`30.62 tok/s`** | **`3.16×`** | `—` |
| **Clean 100%-cached `135.1K` 256-tok decode** | `8.29` | `11.75` | `20.09` (`130.1K`) | **`23.68 tok/s`** (`0.308 s` TTFT) | **`+17.9%`** | `—` |
| `CPU-TAIL` peak BW / decode latency | `—` | `517/556 us` | `68.9–70.2 GB/s` | **`72.0 GB/s` / `384–393 us`** | **`-17%` decode lat** | `—` |
| GPU Queue Stalls / DMA Fallback Warnings | `43+` prod | `0` | `0` | **`0` / `0`** | clean | `0` |

---

## 2. True 0%-Cached Long-Context & NIAH Scaling (`bench_ling32.py`)

Measured via `run_bench_ling32.py` (sysfs `temp2_input` wrapper, **never** `rocm-smi`/`radeontop`) with `--repeats 40,320,750,1300,2600,5000 --cooldown 5` on `v3.4.0-rc2` (`prefill-span-min: 8192`). **`12/12` (100%) cold & warm NIAH PASS**, `cold_cached_tokens == 0` on all 6 cold cells, junction temps `77.0/90.0°C` start → `51–62°C` during cells → `85.0/100.0°C` end:

| Context (tokens) | `cold_cached` | Cold TTFT | **Cold Prefill** | **Cold Decode (32 tok)** | Warm TTFT | `warm_cached` | Warm Speedup | NIAH (Cold/Warm) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1,146` | `0` | `5.94 s` | `193.1 tok/s` | `30.86 tok/s` | `5.93 s` | `0` | `1.0×` | PASS / PASS |
| `8,426` | `0` | **`10.31 s`** | **`817.6 tok/s`** | **`29.95 tok/s`** | **`0.30 s`** | `8,416` | **`34.6×`** | PASS / PASS |
| `19,606` | `0` | `12.02 s` | **`1,631.4 tok/s`** | `25.23 tok/s` | `0.43 s` | `19,584` | `28.2×` | PASS / PASS |
| `33,906` | `0` | `20.40 s` | **`1,661.9 tok/s`** | **`31.62 tok/s`** | `0.39 s` | `33,888` | `52.1×` | PASS / PASS |
| `67,706` | `0` | `40.78 s` | **`1,660.2 tok/s`** | `25.81 tok/s` | **`0.31 s`** | `67,696` | **`132.0×`** | PASS / PASS |
| `130,106` | `0` | `88.24 s` | **`1,474.5 tok/s`** | **`30.62 tok/s`** | `0.38 s` | `130,096` | **`229.8×`** | PASS / PASS |

- **Additional `bench_ling32` cells:** Warm `c=1` **`36.54 tok/s`** (`mtp_pos0 = 68.5%`, `87/127`, `ttft = 0.783 s`), `c=2` aggregate **`50.81 tok/s`** (`[27.88, 30.19]`, `wall = 7.87 s`), Vision PNG **`2.16 s`** (`"A green square."`), Vision SVG **`3.02 s`** (`"The diagram features a red square rotated 45 degrees to form a diamond shape."`).
- **Clean 100%-cached `135.1K` 256-tok decode:** **`23.68 tok/s`** (`cached_tokens = 135,056 / 135,064`, `warm_ttft = 0.308 s`, `wall = 11.076 s`; cold `135,064`-tok pass `95.328 s` / `1,416.8 tok/s`).

---

## 3. Hermes Multi-Turn Agentic Replay (`scripts/bench_hermes_agentic.py`, 8 Turns, 23 Tools, `44.7K → 56.6K`)

| Turn | Prompt Tok | Cached (`%`) | Uncached | Comp | TTFT | Decode | Tool Call |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `T00` (cold) | `44,662` | `0` (`0.0%`) | `44,662` | `169` | `28.051 s` | `26.93 tok/s` | yes |
| `T01` (warm) | `46,379` | `44,640` (`96.3%`) | `1,739` | `230` | `7.675 s` | `36.72 tok/s` | yes |
| `T02` (warm) | `48,070` | `46,368` (`96.5%`) | `1,702` | `134` | `7.585 s` | `39.27 tok/s` | yes |
| `T03` (warm) | `49,799` | `48,048` (`96.5%`) | `1,751` | `19` | `12.843 s` | **`57.15 tok/s`** | yes |
| `T04` (warm) | `51,512` | `49,792` (`96.7%`) | `1,720` | `123` | `7.370 s` | `44.08 tok/s` | yes |
| `T05` (warm) | `53,198` | `51,504` (`96.8%`) | `1,694` | `139` | `7.660 s` | `47.70 tok/s` | yes |
| `T06` (warm) | `54,896` | `53,184` (`96.9%`) | `1,712` | `25` | `7.790 s` | **`57.29 tok/s`** | yes |
| `T07` (warm) | `56,624` | `54,880` (`96.9%`) | `1,744` | `166` | **`7.368 s`** | `47.16 tok/s` | yes |
| **Warm (`T1..T7`)** | — | **`96.7%` avg** | — | — | **`7.660 s` med** (`8.327 s` mean) | **`47.16 tok/s` med** (`47.05` mean) | **`0` stalls** |

- Total 8-turn wall time: **`112.30 s`** (vs `138.31 s` in `v3.3.0`, **`-18.8%`**). All 8 turns emitted valid tool calls (`tc=1`).

---

## 4. Pass 1 (`v3.4.0-p1`) & Pass 2 (`v3.4.0-rc2`) A/B Matrix

| Case | `c1` warm (`tok/s`) | `c2` agg (`tok/s`) | `tail ~4.4K` TTFT (`s`) | `cold 9.6K` TTFT / `tok/s` | `cold 38.5K` `tok/s` | `cold 76.9K` `tok/s` | `dmaFB` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p1_base` (`spanmin=16384`) | `46.00` | `61.09` | `9.97` | `14.20 s / 680.0` | `1,493.7` | `1,621.6` | `0` |
| `fuse_ab_1` | `35.64` | `57.61` | `9.98` | `14.23 s / 678.2` | `—` | `—` | `0` |
| `pmax_64` | `46.77` | `54.85` | `10.01` | `14.25 s / 677.4` | `—` | `—` | `0` |
| `pmax_256_cap256` | `43.21` | `60.56` | `9.88` | `14.25 s / 677.9` | `—` | `—` | `1` |
| `pmax_512` | `46.73` | `56.79` | `9.98` | `14.31 s / 674.6` | `—` | `—` | `1` |
| `pmax_1024_cap256` | `43.76` | `61.15` | `10.01` | `14.66 s / 659.1` | `—` | `—` | `1` |
| `moe_nt_1` | `44.79` | `58.01` | `10.04` | `14.28 s / 675.9` | `—` | `—` | `0` |
| `shexp_ov_0` (`overlap` off) | `41.58` | `60.97` | `9.96` | `14.32 s / 674.5` | `—` | `—` | `0` |
| `eh_shard_0` (`eh_proj` off) | `43.37` | `59.90` | `9.98` | `14.23 s / 678.7` | `—` | `—` | `0` |
| `draft_ms128` | `43.76` | `60.72` | `10.02` | `14.31 s / 674.6` | `—` | `—` | `0` |
| `draft_ms192` | `47.66` | `57.99` | `9.89` | `14.28 s / 676.2` | `—` | `—` | `0` |
| `draft_ms256` | `43.47` | `58.05` | `9.92` | `14.25 s / 677.7` | `—` | `—` | `0` |
| `ckpt_32k` (`2` ring levels) | `50.29` | `62.56` | `10.05` | `10.62 s / 909.6` | `1,457.8` | `1,570.9` | `1` |
| **`spanmin_8192` (`rc2`, `3` rings)** | **`44.61`** | **`63.33`** | `10.02` | **`10.43 s / 925.9`** | **`1,510.1`** | **`1,641.1`** | **`0`** |

- **`RADIANCE_LING_SHEXP_OVERLAP=1`:** `+4.42 tok/s` `c=1` (`46.00` vs `41.58`).
- **`RADIANCE_MTP_EH_SHARD=1`:** `+2.63 tok/s` `c=1` (`46.00` vs `43.37`).
- **`prefill-span-min: 8192` (Pass 2 winner):** cut `9.6K` cold TTFT `-26.6%` (`14.20s → 10.43s`) while preserving all `3` staging ring levels, hitting `63.33 tok/s` `c=2`, and beating `p1_base` on `38.5K`/`76.9K` (`1,510/1,641` vs `1,494/1,622`) with `dmaFB = 0`.

---

## 5. Hard Ship Gates & Audits (`v3.4.0-rc2`)

- **10-Task IQ (`bench_verbosity_iq.py --reasoning-effort low`):** **`10/10` PASS** (`4,369` comp tok, `3,446` reas / `923` cont, **`41.42 tok/s`** overall, peak **`math_system 49.33`**, `logic_knights 49.25`, `linux_cmd 46.84`, `code_race 42.98`).
- **GPU Smoke (`verify_ling32_gpu.py`):** **`9/9` PASS** (`33.33 tok/s` e2e, `51.72%` MTP accept `301/582`).
- **Hermes 3× Sampler Stress:** **`path=3/3 reg35c=3/3` PASS** (zero path elision, exact `0x35c` = index `215`, `3` registers between `0x34c` and `0x35c`).
- **`r4d_selftest` (7 targeted Pass 2 cases):** **`7/7` PASS** (`0` fail/err/diff): `router_sigmoid_group_topk_f32`, `router_sigmoid_group_topk_scatter_f32`, `gemm_nt_f32_bf16_m16`, `moe_gemm_w4a8i8`, `ar_rmsnorm_had_quant_i8g`, `kda_update_k128_v128_bf16`, `mla_attn_paged_i8kv`.
- **`RADIANCE_CPU_TAIL_CHECK=1` (auto `FUSE_AB=-1`):** Rank 0 `33,492` rows, **`rel l2 = 1.277e-04`, `max abs = 7.812e-03`**; Rank 1 `33,529` rows, **`rel l2 = 1.159e-04`, `max abs = 3.125e-02`** (`<= 0.032` PASS), `0` timeouts, `0` DMA fallbacks.
- **Release Server Log Gates:** **`DMA_FALLBACK_COUNT = 0`**, **`STALL_COUNT = 0`**, `merge timeouts 0` across **`198,811` layers** (`69.8–72.0 GB/s` peak `CPU-TAIL`).
- **Host Build & Audit Gates:** **`253/253` CTests PASS** (`TEST_JOBS=8`, `TEST_CPU_BUDGET_SCALE=3`, **no `TEST_EXCLUDE`** — includes `chain_scalar_audit` and `hostbench_test_perf`), `cargo test --offline --workspace --release` (`-D warnings`) PASS, `llvm-check.sh` PASS, unstripped **`audit_cpu_isa.py --mode portable /build` = `0` violations**, **`chain_scalar_audit` = `0` BAD** (`3,327` chained kernels: `2,185` keep `s_dcache_inv`, `1,142` skip), **global ELF VGPR spill diff vs `v3.3.0`: `88 ELFs / 8,993 kernels / 467 spilling` → `0` new/increased spills**, `artifact_sums.sh` PASS, `839M /rootfs` (`1.21 GB` image).
