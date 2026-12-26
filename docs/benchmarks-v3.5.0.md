# Benchmarks — `ling-3.2-flash-r9700-radiance v3.5.0`

- **Build:** `v3.5.0` (`feat/v3.5.0-pass10-opt`, Pass 10 & Pass 11 optimization release — **no further quantizations**)
- **Code Commit:** [`f5ff3015`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/f5ff3015) (Pass 1–2 commits: `7c172df0`, `83b0ef93`, `d139a59d`, `afb600c2`, `c118766b`, `1174844b`, `f5ff3015`)
- **Image:** `ling-3.2-flash-r9700-radiance:v3.5.0` / `ghcr.io/drwolfen/ling-3.2-flash-r9700-radiance:v3.5.0` (`6e981e0b6a1e`, `840M /rootfs`, `1.21 GB` disk / `326 MB` compressed)
- **Model:** [`OpenUncensored/Ling-3.2-flash-Uncensored`](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) — pre-converted `RAD2` container [`Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA) (`ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad`, `281.99 GiB` weights / `282.28 GiB` file)
- **Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `31.86 GiB` VRAM & `64 MiB` MALL per card, `235 W` / `-70 mV`, PCIe 3.0 x16 root-port cap) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4 across NUMA 0 & NUMA 1, AVX-512BW)
- **Production Config (`radiance.yaml`):** `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: i8`, `state-cache-dtype: f32`, `max-num-batched-tokens: 32768`, `prefill-span: 4`, `prefill-span-min: 8192`, `prefill-span-first: on`, `checkpoint-interval: 8192`, `checkpoint-slots: 64`, `prefill-tail-snapshot: on`, `prefix-resume: nearest`, `prefix-cache-save: /models/pcache-ling32-udiq6kda.bin`, `memory.queue-reserve: 1`, `draft-expert-placement: balanced`, `expert-profile: /models/ling32-expert-profile.json`, `num-speculative-tokens: 3`, **`draft-window: fixed`**, **`draft-coupling: "on"`**, **`draft-depth: adaptive`**, **`draft-depth-stop: 0.85`**, **`draft-depth-lag: 0`**, **`draft-hybrid: "on"`**, **`draft-suffix: "on"`**
- **Baked-in Runtime ENVs (`Dockerfile`):** `RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_CPU_TAIL=1`, `RADIANCE_CPU_TAIL_THREADS=23`, `RADIANCE_CPU_TAIL_PF=2`, **`RADIANCE_CPU_TAIL_PREFILL_MAX=4096`** (raised from `256`), **`RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16`**, `RADIANCE_MLA_PAGED_MR=0`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_SAM_PROGRESSION=1`, `RADIANCE_DRY_SKIP_CONSTRAINED=1`, `RADIANCE_DRY_SKIP_THINK=1`, **`RADIANCE_PEN_SKIP_THINK=1`**, `RADIANCE_HOST_WAIT_SPIN_US=150`, `RADIANCE_KFD_PREFLIGHT=1`, `GPU_MAX_HW_QUEUES=1`, **`RADIANCE_THINK_SOFT_CLOSE_FRAC=0.65`** (was `0.75`), **`RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3`**, **`RADIANCE_THINK_HESITATION_MIN_TOK=384`**

---

## 1. Release Progression (`v3.0.0` → `v3.5.0`)

| Metric | `v3.0.0` | `v3.2.0` | `v3.3.0` | `v3.4.0` | **`v3.5.0` (Shipped)** | Delta (`v3.5.0` vs `v3.4.0`) |
|---|---:|---:|---:|---:|---:|---:|
| Cold boot (dual-NUMA `prefault`) | `88–96 s` | `60.8 s` | `~97 s` | `97 s` | **`66–72 s`** (`pool 10 s`) | **`-26% to -32%`** |
| Permanent VRAM expert slab/card | `~2,200` | `3,128` | `2,223` | `2,223` | **`3,097–3,102`** (`11.72 GiB`) | **`+874–879 slots`** |
| Total decode expert slots/card | `5,365` | `5,720` | `5,732` | `5,699` | **`5,832`** | **`+133 slots`** |
| `c=1` Sampled decode (`temp=1.0`, prod) | `—` | `—` | `—` | `—` | **`46.38 tok/s`** (`10.8%` spread) | new canonical |
| `c=1` Greedy decode (`std` 5-trial med) | `36.20` | `36.41` | `35.28` | `36.54` *(W1 `47.35`)* | `43.76 tok/s` *(W2A `45.54`)* | coupled overhead on greedy |
| Post-prefill immediate decode | `—` | `—` | `—` | `33.65` *(W1)* | **`35.90 tok/s`** | **`+6.7%`** |
| Concurrent `c=2` aggregate | `29.33` | `29.33` | `44.43` | `50.81` *(W1 `51.86`)* | `46.34 tok/s` *(W2A `48.57`)* | `-8.8%` vs `50.81` |
| **MTP Draft Acceptance** (`verify_gpu`) | `—` | `60.05%` | `61.74%` | `51.72%` | **`64.06%`** (`13,330/20,808`) | **`+12.34 pp`** |
| **Hermes Agentic 8-turn wall** | `—` | `~189 s` | `138.31 s` | `112.30 s` *(W1 `119.2`)* | **`91.67 s`** | **`-18.4%`** *(vs W1 `-23.1%`)* |
| **Hermes Agentic warm median TTFT** | `—` | `7.61 s` | `7.58 s` | `7.66 s` | **`3.958 s`** (`96.7%` hit) | **`1.94×` faster** |
| Hermes Agentic warm median / peak dec | `—` | `37.87 / 38.70` | `32.37 / 44.46` | `47.16 / 57.29` *(W1 `38.0`)* | `42.47 / 49.85` *(W2A `54.50` med)* | **`+11.8%` vs W1 `38.0`** |
| **Vision PNG / SVG latency** | `—` | `—` | `5.05 / 5.28 s` | `2.16 / 3.02 s` | **`1.34 s / 1.91 s`** | **`1.61× / 1.58×` faster** |
| **`1.1K` cold prefill (`0%`-cached)** | `—` | `—` | `—` | `193.1 tok/s` | **`505.8 tok/s`** (`2.27 s`) | **`2.62×`** |
| **`1.7K` cold prefill (`std`)** | `—` | `—` | `—` | `283.5` *(W1)* | **`638.1 tok/s`** (`2.82 s`) | **`2.25×`** |
| **`3.2K` cold prefill (`2049..4096` fix)** | `—` | `—` | `—` | `~430` *(stager)* | **`851.0 tok/s`** (`3.79 s`) | **`2.0×` vs `4.2K`** |
| `8.4K` cold prefill / warm TTFT | `—` | `—` | `591.8 / 3.53 s` | `817.6 / 0.30 s` | **`819.1 / 0.29 s`** (`35.5×`) | parity (`-0.01 s`) |
| `19.6K` cold prefill (`0%`-cached) | `698.4` | `740.6` | `1,638.7` | `1,631.4` | **`1,672.1 tok/s`** (`11.73 s`) | **`+2.5%`** |
| **`33.9K` cold prefill (`0%`-cached)** | `659.2` | `743.3` | `1,734.0` | `1,661.9` | **`1,943.8 tok/s`** (`17.44 s`) | **`+17.0%`** |
| **`67.7K` cold prefill (`0%`-cached)** | `609.0` | `769.1` | `1,721.1` | `1,660.2` | **`1,793.3 tok/s`** (`37.76 s`) | **`+8.0%`** |
| `130.1K` cold prefill (`0%`-cached) | `472.1` | `749.0` | `1,529.4` | `1,474.5` | **`1,514.5 tok/s`** (`85.91 s`) | **`+2.7%`** |
| `130.1K` cold 32-tok decode / warm TTFT | `8.29 / 27.44 s` | `11.75 / 0.46 s` | `9.68 / 0.29 s` | `30.62 / 0.38 s` | `26.21 tok/s /` **`0.37 s`** (`232.2×`) | warm `-0.01 s` |
| **10-Task IQ (`--reasoning-effort low`)** | `10/10` (`4,683`) | `10/10` (`3,558`) | `10/10` (`35.63`) | `10/10` (`4,369`, `41.42`) | **`10/10` (`3,018` tok, `37.39`)** | **`-30.9%` chatter** |
| Prefix cache zero-request shutdown | lost (`481 B`) | — | — | lost (`481 B`) | **retained `9.37 GiB` (`25,617` ent)** | **fixed** |
| Merge timeouts / DMA fallbacks | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | **`0` (`870,263` layers) / `0`** | clean |

---

## 2. True 0%-Cached Long-Context & NIAH Scaling (`bench_ling32.py`)

Measured via `run_bench_ling32_sysfs.py` (sysfs `temp2_input` only, **never** `rocm-smi`/`radeontop`) with `--repeats 40,320,750,1300,2600,5000 --cooldown 5` on final `v3.5.0` image (zero `-e` overrides). **`12/12` (100%) cold & warm NIAH PASS**, `cold_cached_tokens == 0` on all 6 cold cells, junction temps `76.0/87.0°C` start → `51–59°C` during cells → `86.0/100.0°C` end:

| Context (tokens) | `cold_cached` | Cold TTFT | **Cold Prefill** | Cold Decode (32 tok) | Warm TTFT | `warm_cached` | Warm Speedup | NIAH (Cold/Warm) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1,146` | `0` | **`2.27 s`** | **`505.8 tok/s`** | `22.66 tok/s` | `2.16 s` | `0` | `1.0×` | PASS / PASS |
| `8,426` | `0` | **`10.29 s`** | **`819.1 tok/s`** | `21.14 tok/s` | **`0.29 s`** | `8,416` | **`35.5×`** | PASS / PASS |
| `19,606` | `0` | **`11.73 s`** | **`1,672.1 tok/s`** | `21.34 tok/s` | **`0.33 s`** | `19,584` | **`35.0×`** | PASS / PASS |
| `33,906` | `0` | **`17.44 s`** | **`1,943.8 tok/s`** | **`29.80 tok/s`** | **`0.32 s`** | `33,888` | **`53.7×`** | PASS / PASS |
| `67,706` | `0` | **`37.76 s`** | **`1,793.3 tok/s`** | `27.86 tok/s` | **`0.29 s`** | `67,696` | **`128.5×`** | PASS / PASS |
| `130,106` | `0` | **`85.91 s`** | **`1,514.5 tok/s`** | `26.21 tok/s` | **`0.37 s`** | `130,096` | **`232.2×`** | PASS / PASS |

- **Additional `bench_ling32` cells:** `warm_decode` `31.6 tok/s` (`mtp_pos0=70.43%`, `81/115`, `ttft=1.063 s`), `c=2` aggregate `42.33 tok/s` (`[22.49, 24.32]`, `wall=9.45 s`), Vision PNG **`1.34 s`** (`"A green square."`), Vision SVG **`1.91 s`** (`"The image displays a red square rotated 45 degrees to form a diamond shape."`).
- **Adaptive draft depth (`v350_suite` final):** `12,527` drafting steps, `2.168` drafts/row, `2.156` rounds/step, depth shares `[1:0.274 2:0.284 3:0.442]`; by drafts made: `1: 42.5 ms (0.543 acc)`, `2: 55.3 ms (1.291 acc)`, `3: 67.1 ms (2.142 acc)`.

---

## 3. Hermes Multi-Turn Agentic Replay (`scripts/bench_hermes_agentic.py`, 8 Turns, `45.7K → 57.8K`)

| Turn | Prompt Tok | Cached (`%`) | Uncached | Comp | TTFT | Decode |
|---|---:|---:|---:|---:|---:|---:|
| `T00` (cold) | `45,750` | `0` (`0.0%`) | `45,750` | `256` | `27.685 s` | `26.81 tok/s` |
| `T01` (warm) | `47,511` | `45,728` (`96.2%`) | `1,783` | `158` | **`3.705 s`** | `28.78 tok/s` |
| `T02` (warm) | `49,219` | `47,504` (`96.5%`) | `1,715` | `145` | `4.546 s` | `38.59 tok/s` |
| `T03` (warm) | `50,947` | `49,200` (`96.6%`) | `1,747` | `37` | `3.962 s` | **`49.06 tok/s`** |
| `T04` (warm) | `52,718` | `50,928` (`96.6%`) | `1,790` | `220` | `3.958 s` | `35.40 tok/s` |
| `T05` (warm) | `54,345` | `52,704` (`97.0%`) | `1,641` | `161` | **`3.621 s`** | **`49.85 tok/s`** |
| `T06` (warm) | `56,037` | `54,336` (`97.0%`) | `1,701` | `63` | `3.818 s` | `42.47 tok/s` |
| `T07` (warm) | `57,796` | `56,016` (`96.9%`) | `1,780` | `211` | `4.967 s` | `42.85 tok/s` |
| **Warm (`T1..T7`)** | — | **`96.7%` weighted** | — | `995` | **`3.958 s` med** (`4.083 s` mean) | **`42.47 tok/s` med** (`41.00` mean) |

- Total 8-turn wall time: **`91.674 s`** (vs `112.30 s` in `v3.4.0`, **`-18.4%`**; vs `138.31 s` in `v3.3.0`, **`-33.7%`**).

---

## 4. Decisiveness & 10-Task IQ Results (`v3.5.0` vs Window 1 Baseline)

Baked-in defaults: `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.65`, `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3`, `RADIANCE_THINK_HESITATION_MIN_TOK=384`, `RADIANCE_PEN_SKIP_THINK=1`.

| Decisiveness Config (8 Tasks) | Base Pass | **`v3.5.0` Pass** | Base Wall | **`v3.5.0` Wall** | Base Reas Tok | **`v3.5.0` Reas Tok** | Base Hes | **`v3.5.0` Hes** | `v3.5.0` Avg Decode |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `high_b4096_pp0` | `5/8` | **`7/8`** | `163.6 s` | **`95.8 s` (`-41.4%`)** | `5,755` | **`2,368` (`-58.9%`)** | `43` | **`5` (`-88.4%`)** | `42.34 tok/s` |
| `high_b2048_pp0` | `7/8` | **`7/8`** | `165.9 s` | **`90.8 s` (`-45.3%`)** | `4,925` | **`2,116` (`-57.0%`)** | `36` | **`11` (`-69.4%`)** | `40.68 tok/s` |
| `high_b2048_pp01` | `6/8` | **`7/8`** | `148.9 s` | **`98.2 s` (`-34.1%`)** | `4,540` | **`2,175` (`-52.1%`)** | `31` | **`10` (`-67.7%`)** | `41.49 tok/s` |
| `low_b2048_pp0` | `6/8` | **`7/8`** | `151.7 s` | **`107.1 s` (`-29.4%`)** | `4,682` | **`2,335` (`-50.1%`)** | `25` | **`13` (`-48.0%`)** | `40.83 tok/s` |
| `med_b1536_t04` | `7/8` | **`7/8`** | `137.1 s` | **`100.3 s` (`-26.8%`)** | `4,313` | **`2,113` (`-51.0%`)** | `26` | **`8` (`-69.2%`)** | `41.40 tok/s` |

- **10-Task IQ (`--reasoning-effort low`):** **`10/10` PASS** (`3,018` comp = `2,294` reas + `724` cont, `37.39 tok/s`, **`-30.9%` total tokens** vs `v3.4.0` `4,369`): `math_modular` `ok=True` (`72` tok), `math_system` `345` (`48.67 tok/s`), `logic_knights` `606` (`43.62`), `bug_python` `382` (`35.32`), `algo_dp` `230` (`33.69`), `trick_bat_ball` `64` (`28.54`), `json_strict` `55` (`32.95`), `linux_cmd` `392` (`-54.6%` vs `w1` `863`), `code_race` `631` (`-43.1%` vs `w1` `1,109`, `43.60 tok/s`), `vision_svg` `241` (`31.39`).

---

## 5. Pass 1 (W1) & Pass 2 (W2A) A/B Matrices + Pure-Phase Profiling

### Window 1 Clean Matrix (`master_r3.log`, `0` merge timeouts)

| Cell | `c1_med` | `c2` | `pp_dec` | `1.7K` | `4.2K` | `8.4K` | `33.9K` | `ag_wall` | `w_ttft` | `CPU-TAIL us/L` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_v340` | `47.35` | `51.86` | `33.65` | `283.5` | `430.4` | `811.8` | `1,673.5` | `119.2 s` | `7.57 s` | `459.8 / 475.3` |
| `base_p1` | `46.26` | **`57.25`** | `35.19` | `284.7` | `429.1` | `817.1` | `1,694.5` | `133.8 s` | `7.96 s` | **`413.8 / 437.6`** |
| **`pm_exp16`** | **`48.01`** | `56.50` | `—` | **`644.3`** | `430.2` | `818.8` | **`1,941.2`** | **`81.3 s`** | **`3.57 s`** | `—` |
| `pm_exp12` | `—` | `—` | `39.36` | `584.2` | `—` | `—` | `1,930.8` | `85.6 s` | `—` | `—` |
| `pm_exp8` | `—` | `59.53` | `—` | `517.5` | `—` | `—` | `—` | `92.6 s` | `—` | `—` |
| `hold_2000` | `46.96` | `—` | `38.49` | `—` | `—` | `—` | `—` | `—` | `—` | `409.1 / 394.8` |
| `gpu_share1` *(rej)* | `43.31` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `393.9 / 388.9` |
| `gpu_share2` *(rej)* | `34.90` | `46.26` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` |
| `spec_k2` | `47.18` | `56.14` | `39.25` | `—` | `—` | `—` | `—` | `—` | `—` | `398.4 / 392.5` |
| `spec_k4` | `46.20` | `—` | `41.51` | `—` | `—` | `—` | `—` | `—` | `—` | `—` |
| `heat_fl05` | `47.12` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `404.1 / 401.8` |
| `heat_mg25` *(rej)* | `43.95` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` |

### Pure-Phase `profile-ops` (Rank 0, Window 1)
- **Decode (`18,049 ms`):** `moe_gemm_q` `31.36%`, `gemm_nt_q` `25.36%`, `ar_rmsnorm_had_quant_i8g` `11.49%`, `kda_update` `5.80%`, `logits_gemm` `4.18%`.
- **Prefill (`24,621 ms`):** `moe_gemm_q` `36.55%` (`wait us = 5,180 us` PCIe stager wall), `kda_update` `17.08%`, `gemm_nt_q` `14.02%`, `ar_rmsnorm_had_quant_i8g` `12.49%`, `attn_partial` `7.46%`.

### Window 2A Matrix (`:v3.5.0-pass2`, `1174844b`, `PM=16`, `PREFILL_MAX=4096`, `0` merge timeouts)

| Cell | `c1_g` | `c1_s` (`t=1.0`) | `c2` | `pp_dec` | `1.7K` | `3.2K` | `4.2K` | `8.4K` | `33.9K` | `ag_s` | `w_ttft` | `w_dec` | `ct_us` | `depth_shares` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `p2_pm16_base` | `45.54` | `44.48` | `50.46` | `35.66` | `643.5` | **`869.6`** | `430.3` | `818.4` | `1,952.3` | `96.3` | `3.72` | `38.1` | `497.7` | `—` |
| `p2_coupled_lag0` | `42.86` | `45.17` | `45.99` | `39.12` | `630.8` | `851.7` | `428.4` | `815.4` | `1,940.4` | `96.2` | `3.85` | `37.5` | `589.9` | `1:0.196 2:0.098 3:0.706` |
| **`p2_coupled_lag0_suf`** | `43.99` | **`45.64`** | `48.57` | `36.22` | `636.3` | `850.4` | `428.7` | `815.8` | `1,950.4` | **`91.8`** | **`3.71`** | **`54.5`** | `570.9` | `1:0.213 2:0.108 3:0.678` |
| `p2_coupled_lag0_suf_trav` | `40.96` | `45.11` | `43.07` | `35.29` | `634.9` | `850.7` | `428.9` | `815.2` | `1,933.4` | `91.4` | `3.75` | `35.8` | `593.5` | `1:0.189 2:0.111 3:0.700` |
| `p2_fixed_suf` | `41.78` | `37.75` | `47.01` | `40.75` | `639.7` | `854.7` | `429.4` | `817.5` | `1,934.6` | `97.6` | `4.00` | `35.0` | `583.6` | `—` |
| `p2_eprof_v35` (`413K` cand, rej) | `41.45` | `45.98` | `44.39` | `35.79` | `632.7` | `851.2` | `427.5` | `816.9` | `1,946.4` | `112.8` | `4.00` | `31.0` | `572.2` | `1:0.169 2:0.097 3:0.733` |

---

## 6. Hard Ship Gates & Audits (`v3.5.0`)

- **Host Build & CTest:** **`253/253` CTests PASS** (`TEST_JOBS=6`, `TEST_CPU_BUDGET_SCALE=5`, **zero `TEST_EXCLUDE`** — incl. `chain_scalar_audit`, `bailing_hybrid_arch_test`, `cputail_test`, `gbnf_test_shard0..3`), `cargo test --offline --workspace --release` (`-D warnings`) PASS, `llvm-check.sh` PASS, `audit_cpu_isa.py --mode portable /build` = **`0` violations**.
- **Global ELF VGPR Spill Audit vs `v3.4.0`:** **`0` new/increased spills**, **`13` reduced/eliminated** in `libr4d.so` (`8,993` kernels), `libgeneric.so` (`1,121` kernels `0` new), `spechub.so` (`10` kernels `0` new), `radiance` (`34` kernels: `ct_post_k` `60` VGPRs / `0` spill / `0` scratch / `12,688 B` LDS; `ct_merge_k` `112` VGPRs / `0` VGPR spill / `0` scratch / `12,872 B` LDS).
- **GPU Correctness:** `r4d_selftest` PASS (`0` failures, incl. KDA `H=32/64`), `CPU_TAIL_CHECK=1` (`T=1725 & 3156`, `PM=16`, `PREFILL_MAX=4096`): Rank 0 `50,938` rows `rel l2 3.218e-04`, Rank 1 `50,920` rows `rel l2 3.224e-04`, `max abs 7.812e-03`, `0` timeouts.
- **Live Server Gates (baked-in `Dockerfile` defaults, zero `-e` overrides):**
  - `bench_verbosity_iq.py --reasoning-effort low`: **`10/10` PASS** (`3,018` comp tok, `37.39 tok/s`).
  - `verify_ling32_gpu.py`: **`9/9` PASS** (`64.06%` MTP accept `13,330/20,808`).
  - Hermes `3×` sampler stress (`dry=0.5, presence=0.35`): **`path=3/3 reg35c=3/3` PASS** (`'215, 3'` exact).
  - `bench_ling32.py`: **`12/12` NIAH PASS** (`0` cached cold).
  - Prefix cache persistence: Cycle 1 saved `25,617` entries (`409,872` tokens, `26` snapshots, `97` sessions, `9.37 GiB`) in `8.8 s`; zero-request restart loaded `25,617` entries in `6.6 s` and re-saved `9.37 GiB` intact in `8.4 s` (W1 Cycles 1–4 also verified `.bak` recovery from corrupt primary).
  - Runtime stability: **`0` merge timeouts** across `870,263` layers, **`0` DMA fallbacks**, **`0` GPU stalls**.
