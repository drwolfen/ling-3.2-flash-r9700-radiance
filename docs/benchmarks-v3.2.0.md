# Benchmarks — `ling-3.2-flash-r9700-radiance v3.2.0`

- **Build:** `v3.2.0` (`feat/v3.2.0-two-pass-gfx1201`, Pass 4 `32e65d0b` + Pass 5 `0e94a178..2438e4a1` + `ud-iq6kda` recipe)
- **Model:** [`OpenUncensored/Ling-3.2-flash-Uncensored`](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) — pre-converted `RAD2` container [`Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA) (`ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad`, `281.99 GiB` weights / `282.28 GiB` file, `-2.85 GiB` vs `v3.0.0`'s `iq8rkda-w4nl64.rad`, built via `data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe`; `0` 5-bit tensors, `100%` `4096 B` entry / `256 B` plane aligned)
- **Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `31.86 GiB` VRAM & `64 MiB` MALL per card, Socket-0 PCIe 3.0 x16, `235 W` / `-70 mV`) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4 across NUMA 0 & NUMA 1, AVX-512BW)
- **Production Config (`radiance.yaml`):** `tp: 2`, `tp-wire: wht6` (decode `<= 15` rows bit-exact `bf16`, prefill `2.67x` compressed), `kv-cache-dtype: i8`, `state-cache-dtype: f32`, `max-num-batched-tokens: 8192`, `checkpoint-interval: 8192`, `checkpoint-slots: 64`, `prefill-tail-snapshot: on`, `prefix-resume: nearest`, `memory.queue-reserve: 1`, `draft-expert-placement: balanced`, `expert-profile: /models/ling32-expert-profile.json`, `num-speculative-tokens: 3`, `draft-window: adaptive`
- **Runtime ENVs (baked into `Dockerfile`):** `RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_CPU_TAIL=1`, `RADIANCE_CPU_TAIL_THREADS=22`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_SAM_PROGRESSION=1`, `RADIANCE_DRY_SKIP_CONSTRAINED=1`, `RADIANCE_DRY_SKIP_THINK=1`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`, `RADIANCE_HOST_WAIT_SPIN_US=150`, `RADIANCE_KFD_PREFLIGHT=1`, `GPU_MAX_HW_QUEUES=1`

---

## 1. Release Progression Summary (`v1.0.0` → `v3.2.0`)

| Metric | `v1.0.0` | `v1.1.0` | `v2.0.0` | `v2.1.0` | `v3.0.0` | **`v3.2.0` (`ud-iq6kda`)** | Gain (`v3.2.0` vs `v3.0.0`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static weights / card | `14.22 GiB` | `14.22 GiB` | `8.36 GiB` | `8.36 GiB` | `8.36 GiB` | **`6.78 GiB`** | **`-1.58 GiB/card`** (`-3.16 GiB` total) |
| Permanent expert slab / card | `~450` | `~450` | `2,007` | `2,768` | `2,763` | **`3,128`** (`11.82 GiB`) | **`+365` permanent slots/card** |
| Total / Trunk decode expert slots / card | `~450` | `~450` | `2,007` | `2,768` | `5,365` / `4,853` | **`5,720` / `5,671`** (`L72: 49`) | **`+818` trunk slots/card (`+16.9%`)** |
| `c=1` Decode median / peak (`ab_decode` / live) | `~8.8 / 9.59` | `8.81 / 9.60` | `10.36 / 10.69` | `10.44 / 10.86` | `36.20 / 39.99` | **`36.41 / 38.70 tok/s`** *(agentic)* | **`+0.6%` median, `+18.4%` agentic** |
| MTP draft acceptance (`verify_ling32_gpu` / `pos0`) | `72.88%` pos0 | `74.17%` pos0 | — | — | `48.0%` overall | **`60.05%` overall (`77.12%` pos0)** | **`+12.05 pp` draft accept** |
| Concurrent `c=2` aggregate decode | `9.02 tok/s` | `9.17 tok/s` | `10.40 tok/s` | `11.35 tok/s` | `29.33 tok/s` | **`29.33 tok/s`** (`[24.61, 18.66]`) | parity |
| 10-task IQ (`--reasoning-effort low`, `CPU-TAIL=1`) | — | `9/10` (`7,735` tok) | `10/10` (`4,530`) | `10/10` (`4,491`) | `10/10` (`4,683`, `149.4 s`) | **`10/10` (`3,558` tok, `122.3 s`)** | **`-24.0%` tokens, `-18.1%` wall time** |
| True 0%-cached `19.6K` cold prefill | — | — | — | — | `698.4 tok/s` | **`740.6 tok/s`** | **`+6.0%`** |
| True 0%-cached `33.9K` cold prefill | — | — | — | `~309 tok/s`\* | `659.2 tok/s` | **`743.3 tok/s`** | **`+12.8%`** |
| True 0%-cached `67.7K` cold prefill | — | — | — | `~309 tok/s`\* | `609.0 tok/s` | **`769.1 tok/s`** | **`+26.3%`** |
| **True 0%-cached `130.1K` cold prefill** | — | — | — | `~193 tok/s`\* | `472.1 tok/s` (`275.6 s`) | **`749.0 tok/s` (`173.7 s`)** | **`+58.7%` (`-101.9 s` TTFT!)** |
| **`130.1K` Warm TTFT (`prefix-resume: nearest`)** | — | — | — | — | `27.44 s` (`10.0x`) | **`0.46 s` (`376.4x`)** | **`59.7x` faster warm TTFT** |
| **`130.1K` Long-context decode** | — | — | — | `0.75` (`1.31` vec) | `8.29 tok/s` | **`11.75 tok/s`** | **`+41.7%` (`15.7x` vs `v2.1.0`)** |
| Hermes Agentic (`45K–57K`, 8 turns) GPU Stalls | — | — | — | — | `43+` prod stalls | **`0` stalls** | **100% eliminated** |
| Hermes Agentic Warm Cache Hit / Median TTFT / Decode | — | — | — | — | `~87%` / `11.05 s`\* / `31.98`\* | **`96.73%` / `7.61 s` / `37.87 tok/s`** | **`+9.1 pp` hit / `-31.2%` TTFT / `+18.4%` dec** |

*\*Pre-`v3.0.0` `make_haystack` allowed ~50% prefix overlap; `v3.0.0`+ enforces byte-0 nonces (`cold_cached_tokens == 0`). Agentic baseline values (`11.05 s` TTFT / `31.98 tok/s` / `87.6%` hit) are measured directly on Pass-1 (`:v3.1.0-pass1`, `prefix-resume: exact`) using the identical 8-turn harness.*

---

## 2. VRAM Budget & Zipfian Expert Residency (`ud-iq6kda-w4nl64.rad`)

Per-card Dual-R9700 (`31.86 GiB` VRAM) allocation logged by `ling-3.2-flash-r9700-radiance:v3.2.0`:

| Pool / Region | `v3.0.0` (`iq8rkda`) | **`v3.2.0` (`ud-iq6kda`)** | Delta |
|---|---:|---:|---:|
| Static weights / card | `8.36 GiB` | **`6.78 GiB`** | **`-1.58 GiB/card`** (`-3.16 GiB` total) |
| Hardware queue reserve (`memory.queue-reserve`) | `4` (`164.0 MiB`) | **`1` (`41.0 MiB`)** | **`-123.0 MiB/card`** |
| Permanent VRAM expert slab | `10.37 GiB` (`2,763` slots) | **`11.82 GiB` (`3,128` slots)** | **`+1.45 GiB` (`+365` permanent slots/card)** |
| Decode arena loan (`T <= 32`, `138.94 MiB` used) | `7.03 GiB` (`1,862` slots) | **`6.99 GiB` (`1,852` slots)** | `-10` slots |
| Idle `i8` KV cache loan (`3.34 GiB` / `524,352` tok) | `2.79 GiB` (`740` slots) | **`2.79 GiB` (`740` slots)** | parity |
| Unclaimed VRAM | `~128 MiB` | **`127.43 MiB`** (`128 MiB` headroom) | `0 B` wasted |
| **Total decode expert slots / card** | `5,365` | **`5,720`** | **`+355` slots/card** |
| **MTP `L72` slots (`balanced` vs `auto` pin-all)** | `512` (100% pinned) | **`49`** (hot draft profile) | **`+463` slots freed for trunk** |
| **Effective trunk decode expert slots / card** | **`4,853`** | **`5,671`** (`65–101` / layer) | **`+818` trunk slots/card (`+16.9%`)** |

- **Live `--expert-profile` Zipfian Skew (`/models/ling32-expert-profile.json`):** Measured over `5,476,448` trunk selections (`68` routed layers) via `scripts/expert_stats_report.py` — verdict **`SKEWED`** (mean Gini **`0.521`**, top 10% experts capture **`37.5%`**, top 20% capture **`55.0%`** overall / **`57.2%`** decode / **`64.6%`** prefill; `678` experts never selected; MTP head `H72` top 20% capture **`56.1%`**). Boot loads `34,347` decode-hot entries across `73` layers directly into the `3,128`-slot permanent slab instead of blind indices `0..39`.
- **Fast Load (`RelayoutPool` `32` workers):** `282.26 GiB` container read & rearranged in **`60.8 s`** (`6.4 GB/s` disk, `5.7 GB/s` net).

---

## 3. Pass 4 vs Pass 5 A/B Matrix & Precision Gate (`RADIANCE_CPU_TAIL=1`, Uncontended)

| Configuration | Container | Draft Placement / Profile / Resume | `ab_decode` Med / Peak | `33.9K` Cold Prefill | `33.9K` Warm TTFT | `CPU-TAIL` Misses / Layer | `10`-Task IQ (`CPU-TAIL=1`) |
|---|---|---|---:|---:|---:|---:|:---:|
| Pass 4 (`:v3.1.0-pass1`) | `iq8rkda` (`285 GiB`) | `auto` / none / `exact` | `33.43 / 35.61 tok/s` | `734.2 tok/s` | `4.41 s` (`10.5x`) | `9.45` (`558/599 us`) | — |
| Pass 5 Config 3 (`:v3.2.0`) | `iq8rkda` (`285 GiB`) | `auto` / none / `nearest` | `33.89 / 35.53 tok/s` | `732.0 tok/s` | **`0.31 s`** (`149.2x`) | `8.57` (`546/575 us`) | — |
| Pass 5 Config 2 (`:v3.2.0`) | `ud-iq5kda` (`281 GiB`) | `host` / profile / `nearest` | `36.12 / 38.89 tok/s` | `749.8 tok/s` | `0.60 s` (`75.3x`) | `7.98` (`520/542 us`) | — |
| Pass 5 Config 1 (`:v3.2.0`, rejected IQ) | `ud-iq5kda` (`281 GiB`) | `balanced` / profile / `nearest` | `36.95` cold / `38.18` warm (`41.41` pk) | `749.9 tok/s` | `0.29 s` (`155.8x`) | `8.23` (`529/542 us`) | `9/10` (`linux_cmd` `--plain`\*; `10/10` GPU-only) |
| **Pass 5 Final (`:v3.2.0` SHIPPED)** | **`ud-iq6kda` (`282 GiB`)** | **`balanced` / profile / `nearest`** | **`36.41 / 38.70 tok/s`** *(agentic)* | **`743.3 tok/s`** | **`0.27–1.22 s`** | **`8.22` (`517/556 us`)** | **`10/10` PASS (`3,558` tok, `122.3 s`)** |

*\*Why `ud-iq5kda` was rejected in favor of `ud-iq6kda`:* Under greedy `temperature=0.0` with `RADIANCE_CPU_TAIL=1`, `ud-iq5kda`'s 184 5-bit `IQR-V1` tensors (`4.56e-2` rel err) narrowed the logit margin on `linux_cmd` enough that `CPU-TAIL`'s `~9.5e-5` FP accumulation difference flipped `` `--no-pager` `` to `` `--plain` ``. Protecting all 4 dense stem layers (`blk.0..3`) and all 69 shared experts (`ffn_{gate_up,down}_shexp`) at 8-bit `i8` (`6.34e-3`) and upgrading the `112` remaining mid-layer KDA projections to 6-bit `IQ6R` (`2.38e-2`, half the error, `0` 5-bit tensors) restored **`10/10` IQ** on `RADIANCE_CPU_TAIL=1` AND raised MTP draft acceptance to **`60.05%`** (`77.12%` `pos0`).

---

## 4. Official True 0%-Cached Long-Context & NIAH Scaling (`ud-iq6kda-w4nl64.rad`)

Measured via `scratch/bench_ling32.py --repeats 40,320,750,1300,2600,5000 --cooldown 5` (`/tmp/bench_v320_iq6.json`): **`12/12` (100%) cold & warm NIAH PASS**, `cold_cached_tokens == 0` on every cell, `0` merge timeouts across `249,604` CPU-TAIL layers, junction temps within safe limits (`<= 99°C` peak, `81/97°C` end):

| Context (tokens) | `cold_cached` | Cold TTFT | **Cold Prefill** | **Long-Ctx Decode** | Warm TTFT (`nearest`) | `warm_cached` | Warm Speedup | NIAH (Cold/Warm) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1,146` | `0` | `6.04 s` | `189.9 tok/s` | `23.77 tok/s` | `6.06 s` | `0` | `1.0x` | PASS / PASS |
| `8,426` | `0` | `14.30 s` | `589.3 tok/s` | `13.52 tok/s` | **`0.26 s`** | `8,416` | **`54.7x`** | PASS / PASS |
| `19,606` | `0` | `26.47 s` | **`740.6 tok/s`** (`+6.0%`) | **`12.88 tok/s`** | **`1.43 s`** | `19,584` | **`18.5x`** | PASS / PASS |
| `33,906` | `0` | `45.62 s` | **`743.3 tok/s`** (`+12.8%`) | **`13.27 tok/s`** | **`1.22 s`** | `33,888` | **`37.4x`** | PASS / PASS |
| `67,706` | `0` | `88.04 s` | **`769.1 tok/s`** (`+26.3%`) | **`11.95 tok/s`** | **`0.27 s`** | `67,696` | **`321.8x`** | PASS / PASS |
| `130,106` | `0` | **`173.70 s`** (`-101.9 s`!) | **`749.0 tok/s`** (**`+58.7%`**) | **`11.75 tok/s`** (**`+41.7%`**) | **`0.46 s`** | `130,096` | **`376.4x`** | PASS / PASS |

- **Additional `bench_ling32` cells:** Warm `c=1` `29.66 tok/s` (`mtp_pos0 = 77.12%`, `91/118`), `c=2` aggregate **`29.33 tok/s`** (`[24.61, 18.66]`), Vision PNG **`4.70 s`** (`"A green square."`), Vision SVG **`4.98 s`** (`"The diagram features a red square rotated 45 degrees to form a diamond shape."`).

---

## 5. Hermes Multi-Turn Agentic Replay (`scripts/bench_hermes_agentic.py`, 8 Turns, 23 Tools, `45.2K → 57.0K`)

| Turn | Prompt Tok | Cached (`%`) | Uncached | Comp | TTFT | Decode | Tool Call |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `T00` (cold) | `45,206` | `0` (`0.0%`) | `45,206` | `161` | `62.115 s` | `21.96 tok/s` | yes |
| `T01` (warm) | `46,943` | `45,184` (`96.25%`) | `1,759` | `215` | `7.608 s` | `27.53 tok/s` | yes |
| `T02` (warm) | `48,671` | `46,928` (`96.42%`) | `1,743` | `73` | `7.766 s` | **`38.70 tok/s`** | yes |
| `T03` (warm) | `50,414` | `48,656` (`96.51%`) | `1,758` | `60` | `12.560 s` | `31.55 tok/s` | yes |
| `T04` (warm) | `52,127` | `50,400` (`96.69%`) | `1,727` | `256` | `7.602 s` | `33.72 tok/s` | yes |
| `T05` (warm) | `53,742` | `52,112` (`96.97%`) | `1,630` | `256` | **`7.455 s`** | `37.93 tok/s` | yes |
| `T06` (warm) | `55,362` | `53,728` (`97.05%`) | `1,634` | `256` | `7.632 s` | `37.87 tok/s` | yes |
| `T07` (warm) | `56,990` | `55,344` (`97.11%`) | `1,646` | `253` | `7.521 s` | **`38.12 tok/s`** | yes |
| **Warm (`T1..T7`)** | `364,249` | **`352,352` (`96.73%`)** | `11,897` | `1,369` | **`7.608 s` med** (`8.306 s` mean) | **`37.87 tok/s` med** (`35.06` mean) | **`7/7` (`0` stalls)** |

---

## 6. Hermes Live-Session Regression Fixes & All Verification Gates

- **Hermes Live-Session Sampler Stress (`RADIANCE_DRY_SKIP_CONSTRAINED=1` + `RADIANCE_DRY_SKIP_THINK=1` under `dry_multiplier=0.5, presence_penalty=0.35`):**
  - Path-elision / `"eating paths"` (`6` repeated long paths inside tool JSON): **`3/3` PASS** (`6/6` paths verbatim, `bad=[]`).
  - `"I keep miscounting the 35c register"` (`enable_thinking=True`): **`3/3` PASS** (exact `[2, 1, 5, 0, 0]` on all 3 runs).
- **Kernel ELF & Unit / GPU Gates:**
  - `r4d_mla.hip.o` (`attend_paged_matrix_i8<NT>`): `144` VGPRs, `74` SGPRs, **`0` spills**, `56,896 B` LDS, `0 B` scratch.
  - `r4d_kda.hip.o` (all `26` kernels incl. `r4d_rad_ple_conv_bf16`, `r4d_rad_gdn_gated_rmsnorm`, fused `r4d_rad_gdn_gated_rmsnorm_had_quant_i8g`): **`<= 121` VGPRs, `0` spills, `0 B` LDS, `0 B` scratch**, `chain_scalar_audit.py --check` `RC: 0`.
  - `cputail.hip.o` (`ct_merge_k`): `256 -> 181` VGPRs, **`13 -> 0` VGPR spills**, `1,024 -> 0 B` scratch, `53,768 -> 12,872 B` LDS.
  - Dual-R9700 `r4d_selftest`: **`0` failures** across `gdn_gated_rmsnorm_h128_bf16`, `kda_update_k128_v128_bf16`, `logits_gemm_i8`, `gemm_iqr_*`, `perff32` (`22.6 us`, `371.4 GB/s`).
  - `RADIANCE_CPU_TAIL_CHECK=1`: Rank 0 `23,298` rows **`rel l2 = 9.736e-05`**, Rank 1 `23,246` rows **`rel l2 = 9.222e-05`** (`0` merge timeouts).
  - Host CTests (`252+` incl. `cputail_test` `2,740/2,740`, `bailing_hybrid_arch_test` `16/16` / `10,047` checks, `glm5next_test` `28,700` checks, `place_test`, `sample_test`, `sched_test` `561,369/561,369`), Rust workspace (`235/235` tests `-D warnings`), `audit_cpu_isa.py` (`0` violations), and `artifact_sums.sh` (`RC: 0`) all PASS.
