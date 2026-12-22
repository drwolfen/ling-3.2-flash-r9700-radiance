# Benchmarks — `ling-3.2-flash-r9700-radiance v3.3.0`

- **Build:** `v3.3.0` (`feat/v3.3.0-gap-closure`, Pass 6 + Pass 7 gap-closure release against DeepSeek-V4.1-Flash-1214 Affinity `v6.16.0`)
- **Model:** [`OpenUncensored/Ling-3.2-flash-Uncensored`](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) — pre-converted `RAD2` container [`Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA) (`ling-3.2-flash-uncensored-ud-iq6kda-w4nl64.rad`, `281.99 GiB` weights / `282.28 GiB` file)
- **Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `31.86 GiB` VRAM & `64 MiB` MALL per card, `235 W` / `-70 mV`) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4 across NUMA 0 & NUMA 1, AVX-512BW)
- **Production Config (`radiance.yaml`):** `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: i8`, `state-cache-dtype: f32`, **`max-num-batched-tokens: 32768`**, **`prefill-span: 4`**, **`prefill-span-min: 16384`**, **`prefill-span-first: on`**, `checkpoint-interval: 8192`, `checkpoint-slots: 64`, `prefill-tail-snapshot: on`, `prefix-resume: nearest`, `memory.queue-reserve: 1`, `draft-expert-placement: balanced`, `expert-profile: /models/ling32-expert-profile.json`, `num-speculative-tokens: 3`, `draft-window: adaptive`
- **Runtime ENVs (baked into `Dockerfile` / systemd unit):** `RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_CPU_TAIL=1`, **`RADIANCE_CPU_TAIL_THREADS=23`**, **`RADIANCE_CPU_TAIL_PF=2`** (`_MM_HINT_T0`), **`RADIANCE_CPU_TAIL_PREFILL_MAX=64`**, **`RADIANCE_MLA_PAGED_MR=0`**, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_SAM_PROGRESSION=1`, `RADIANCE_DRY_SKIP_CONSTRAINED=1`, `RADIANCE_DRY_SKIP_THINK=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, `RADIANCE_KFD_PREFLIGHT=1`, `GPU_MAX_HW_QUEUES=1`

---

## 1. Release Progression (`v1.0.0` → `v3.3.0`) & Gap vs Affinity `v6.16.0`

| Metric | `v3.0.0` | `v3.2.0` | **`v3.3.0` (Shipped)** | Gain (`v3.3.0` vs `v3.2.0`) | DeepSeek-V4.1 Affinity `v6.16.0` (Ref) |
|---|---:|---:|---:|---:|---:|
| `c=1` Warm decode (`bench_ling32`) | `~29` | `29.66 tok/s` | **`33.98–35.28 tok/s`** | **`+14.6%` to `+19.0%`** | `58.5–67.0 tok/s` |
| Hermes agentic peak decode (`56.8K` ctx) | `—` | `38.70 tok/s` | **`44.46 tok/s`** | **`+14.9%`** | `—` |
| Concurrent `c=2` aggregate decode | `29.33 tok/s` | `29.33 tok/s` | **`44.43 tok/s`** (`[24.87, 27.80]`) | **`+51.5%`** | `—` |
| MTP draft acceptance (`verify_ling32_gpu`) | `48.0%` | `60.05%` | **`61.74%`** (`3,115 / 5,045`) | **`+1.69 pp`** | `—` |
| True 0%-cached `19.6K` cold prefill | `698.4 tok/s` | `740.6 tok/s` | **`1,638.7 tok/s`** (`11.96 s`) | **`2.21×` (`+121.3%`)** | `—` |
| True 0%-cached `33.9K` cold prefill | `659.2 tok/s` | `743.3 tok/s` | **`1,734.0 tok/s`** (`19.55 s`) | **`2.33×` (`+133.3%`)** | `—` |
| True 0%-cached `67.7K` cold prefill | `609.0 tok/s` | `769.1 tok/s` | **`1,721.1 tok/s`** (`39.34 s`) | **`2.24×` (`+123.8%`)** | `2,717 tok/s` (`64K`) |
| **True 0%-cached `130.1K` cold prefill** | `472.1 tok/s` (`275.6 s`) | `749.0 tok/s` (`173.7 s`) | **`1,529.4 tok/s` (`85.07 s`)** | **`2.04×` (`-88.6 s` TTFT!)** | `—` |
| **`130.1K` Warm TTFT (`nearest`)** | `27.44 s` | `0.46 s` | **`0.29 s`** (`294.6×`) | **`-37.0%`** | `0.12–0.14 s` |
| **`130.1K` 100%-cached 256-tok decode** | `8.29 tok/s` | `11.75 tok/s` | **`20.09 tok/s`** (`MR=0`)\* | **`+71.0%`** | `—` |
| Hermes Agentic `46.3K` cold TTFT | `—` | `62.12 s` | **`27.55 s`** (`1,680 tok/s`) | **`2.25×` faster** | `—` |
| Hermes Agentic warm median TTFT | `11.05 s` | `7.61 s` | **`7.58 s`** (`96.7%` hit) | **`-0.4%` (`-31.4%` vs `v3.0`)** | `—` |
| Hermes Agentic 8-turn total wall | `—` | `~189 s` (`8k`) | **`138.31 s`** | **`-27.1%`** | `—` |
| `CPU-TAIL` peak BW / latency | `—` | `517/556 us` | **`68.9–70.2 GB/s` / `462–488 us`** | **`-11%` latency** | `—` |
| `10`-Task IQ (`--reasoning-effort low`) | `10/10` (`4,683` tok) | `10/10` (`3,558` tok) | **`10/10` (`4,689` tok, `35.63 tok/s`)** | **`+10%` tok/s, peak `46.05`** | `10/10` |
| GPU Queue Stalls (all suites) | `43+` prod | `0` | **`0`** | parity | `0` |

*\*Clean 100%-cached `130.1K` 256-token decode (`P2-C`, `warm_cached=130,080` of `130,089`, `warm_ttft=0.312 s`).*

---

## 2. True 0%-Cached Long-Context & NIAH Scaling (`bench_ling32.py`)

Measured via `scratch/bench_ling32.py --repeats 40,320,750,1300,2600,5000 --cooldown 5` on `v3.3.0-rc2` (`radiance-rc2-32k.yaml`, `RADIANCE_MLA_PAGED_MR=0`). **`12/12` (100%) cold & warm NIAH PASS**, `cold_cached_tokens == 0` on every cell, junction temps `47.0/51.0°C` start → `59.0°C` during cells → `83.0/93.0°C` end:

| Context (tokens) | `cold_cached` | Cold TTFT | **Cold Prefill** | Cold Decode (32 tok) | Warm TTFT | `warm_cached` | Warm Speedup | NIAH (Cold/Warm) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1,146` | `0` | `5.97 s` | `192.1 tok/s` | `26.93 tok/s` | `5.95 s` | `0` | `1.0×` | PASS / PASS |
| `8,426` | `0` | `14.24 s` | `591.8 tok/s` | `11.57 tok/s` | `3.53 s` | `8,192` | `4.0×` | PASS / PASS |
| `19,606` | `0` | `11.96 s` | **`1,638.7 tok/s`** | `10.35 tok/s` | **`0.34 s`** | `19,584` | **`34.8×`** | PASS / PASS |
| `33,906` | `0` | `19.55 s` | **`1,734.0 tok/s`** | `10.57 tok/s` | **`0.37 s`** | `33,888` | **`53.2×`** | PASS / PASS |
| `67,706` | `0` | `39.34 s` | **`1,721.1 tok/s`** | `10.24 tok/s` | **`0.31 s`** | `67,696` | **`127.0×`** | PASS / PASS |
| `130,106` | `0` | **`85.07 s`** | **`1,529.4 tok/s`** | `9.68 tok/s` | **`0.29 s`** | `130,096` | **`294.6×`** | PASS / PASS |

- **Additional `bench_ling32` cells:** Warm `c=1` `33.98 tok/s` (`35.28` first run, `mtp_pos0 = 70.59%`, `84/119`), `c=2` aggregate **`44.43 tok/s`** (`[24.87, 27.80]`), Vision PNG `5.05 s` (`"A green square."`), Vision SVG `5.28 s` (`"The image features a red square rotated 45 degrees to form a diamond shape."`).
- **Clean 100%-cached `130.1K` 256-tok decode (`P2-C`):** `MR=0` **`20.09 tok/s`** (`warm_ttft=0.312 s`, `cold=1,564.0 tok/s` / `83.18 s`) vs `MR=1` `19.65 tok/s` (`warm_ttft=0.391 s`, `cold=1,537.4 tok/s` / `84.61 s`).

---

## 3. Hermes Multi-Turn Agentic Replay (`scripts/bench_hermes_agentic.py`, 8 Turns, 23 Tools, `46.3K → 58.6K`)

| Turn | Prompt Tok | Cached (`%`) | Uncached | Comp | TTFT | Decode | Tool Call |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `T00` (cold) | `46,294` | `0` (`0.0%`) | `46,294` | `85` | **`27.553 s`** | `22.65 tok/s` | yes |
| `T01` (warm) | `48,075` | `46,272` (`96.2%`) | `1,803` | `245` | `7.541 s` | `32.37 tok/s` | yes |
| `T02` (warm) | `49,821` | `48,064` (`96.5%`) | `1,757` | `74` | `12.768 s` | `39.18 tok/s` | yes |
| `T03` (warm) | `51,530` | `49,808` (`96.7%`) | `1,722` | `256` | **`7.279 s`** | `29.10 tok/s` | yes |
| `T04` (warm) | `53,310` | `51,520` (`96.6%`) | `1,790` | `256` | `7.367 s` | `27.26 tok/s` | no |
| `T05` (warm) | `55,070` | `53,296` (`96.8%`) | `1,774` | `189` | `7.577 s` | `33.61 tok/s` | yes |
| `T06` (warm) | `56,793` | `55,056` (`96.9%`) | `1,737` | `37` | `7.950 s` | **`44.46 tok/s`** | yes |
| `T07` (warm) | `58,576` | `56,784` (`96.9%`) | `1,792` | `256` | `12.296 s` | `25.30 tok/s` | no |
| **Warm (`T1..T7`)** | — | **`96.7%` avg** | — | — | **`7.577 s` med** (`8.968 s` mean) | **`32.37 tok/s` med** (`33.04` mean) | **`0` stalls** |

- Total 8-turn wall time: **`138.31 s`** (down from `189.61 s` on `8192` and `158.75 s` on `rc1` `stage_min_env=257`).
- `mover` h2d across the entire IQ + verify + agentic + stress session: **`576.54 GiB`** (vs `1,805.34 GiB` on `rc1` `stage_min_env=257`, **`-68.1%`**).
- `CPU-TAIL`: `233,655` layers, `8.34` experts/layer, **`519.5 / 488.3 us/layer`**, peak **`64.6 / 69.0 GB/s`**, **`0` merge timeouts**.

---

## 4. `v3.3.0` Pass 1 → Pass 2 Ablation Matrix

| Experiment | Config | `33.9K` Cold | `130.1K` Cold | Warm Agentic TTFT | `CPU-TAIL` (R0 / R1) | Notes |
|---|---|---:|---:|---:|---:|---|
| Pass 1 `A1` `PF=1` (`NTA`) | `8192` | — | — | — | `819 / 811 us` (`44.2 GB/s`) | Regressed decode to `32.14 tok/s` |
| Pass 1 `A1` `PF=0` | `8192` | — | — | — | `708 / 717 us` (`51.7 GB/s`) | `33.65 tok/s` |
| **Pass 1 `A1` `PF=2` (`T0`) + `t23`** | `8192` | — | — | — | **`606 / 609 us` (`58.5 GB/s`)** | **`39.30` med / `42.57` peak** |
| Pass 1 `A2` `hwq=2` vs `hwq=1` | `8192` | — | — | — | — | `hwq=1` (`38.68`) beat `hwq=2` (`35.84`, `+7.9%`) |
| Pass 1 `A3b` (`span4`) | `32768 + span4` | `1,480.5` (`22.89 s`) | `1,342.2` (`96.92 s`) | — | — | `130K` 256-tok dec `18.79 tok/s` |
| Pass 1 `A3c` (`span4first`) | `32768 + span4first` | `1,603.5` (`21.13 s`) | HTTP `503`\* | — | — | Caught & fixed in `ctx.cpp:1072` |
| Pass 2 `rc1` `P2A1` (`stage_min=257`) | `8192` | — | — | `10.277 s` | `564.8 / 588.8 us` (`68.8 GB/s`) | Warm eviction storm (`1,805 GiB` h2d) |
| Pass 2 `rc1` `P2A2` (`stage_min=257`) | `32768 + span4first` | `1,288.9` (`26.29 s`) | HTTP `503`\* | `10.383 s` | `506.8 / 484.9 us` (`67.8 GB/s`) | Warm eviction storm (`1,372 GiB` h2d) |
| Pass 2 `rc1` `P2B` alone | `32768 + span4first` | — | `1,471.8` (`88.39 s`) | — | — | `+7.9%` vs `span4_off` (`1,363.7`) |
| **Pass 2 `rc2` (`stage_min=4097` + `KDA R=8`)** | **`32768 + span4first`** | **`1,734.0–1,763.5`** | **`1,529.4–1,567.8`** | **`7.577 s`** | **`462–488 us` (`70.2 GB/s` pk)** | **SHIPPED (`0` errors, `12/12` NIAH)** |

*\*`33K -> 130K` HTTP `503` caused by `core/runtime/ctx.cpp:1072` allowing `draft_pass == -1` (`phase == RAD_PHASE_DECODE`, `n_tok == 32768`) into the tape recorder; fixed to `if (b->n_tok > 8192) return 0;`.*

---

## 5. Kernel, Accuracy & Hard Ship Gates (`v3.3.0-rc2`)

- **10-Task IQ (`bench_verbosity_iq.py --reasoning-effort low`):** **`10/10` PASS** (`4,689` comp tok, `3,705` reas / `984` cont, `131.59 s`, **`35.63 tok/s` overall**, peak `logic_knights` **`46.05 tok/s`**, `math_system` `43.76`, `code_race` `40.65`, `linux_cmd` `39.39`).
- **GPU Smoke (`verify_ling32_gpu.py`):** **`9/9` PASS** (`61.74%` MTP accept ratio, `33.65 tok/s` e2e `[8]`).
- **Hermes 3× Sampler Stress:** **`path=3/3 reg35c=3/3` PASS** (zero path elision, exact `0x35c` = index `215`, `3` registers between `0x34c` and `0x35c`).
- **`r4d_kda.hip` (`R=8` + `kda_fast_expf`/`kda_fast_rcpf`):**
  - `H=32, T=8192, f32` anchored: `9,763.0 us` (`R=4` fast-math) → **`7,593.3 us` (`R=8` fast-math, `1.29×` over `R=4` fast-math, `1.71×` over stock `R=4`)**.
  - `H=32, T=8192, f16` anchored: `10,016.1 us` → **`7,918.8 us` (`1.26×`)**.
  - `M=8192, H=8` 3-seq anchored (`--perfkda 8192 5`): `2,589.6 us` (stock) → `1,941.8 us` (`R=4` fast-math) → **`1,713.7 us` (`R=8` fast-math, `1.51×`)**.
  - Accuracy: `0 outside` on every `kda_update` test; `kda_anchor H=32` `out_rel = 1.51e-5..3.97e-5`, `st_rel = 2.16e-9..3.25e-9` (`f32`) / `1.51e-7..2.09e-7` (`f16`).
  - `gfx1201` ELF: ALL 12 KDA kernels **`0` VGPR spills, `0` SGPR spills, `0 B` scratch, `0 B` LDS** (`R=8`: `92–97` VGPRs, `R=4`: `91–96` VGPRs).
- **`gemm_nt_f32_bf16_wmma` (`libr4d`):** `5/5` PASS (`rel_l2 ~6.0e-7`; `M=65: 30.3 us / 9.01 TF/s`, `M=256: 30.8 us / 34.90 TF/s`, `M=1024: 56.5 us / 75.98 TF/s`, `M=4096: 171.9 us / 99.95 TF/s`, `M=8192: 322.1 us / 106.69 TF/s`).
- **`mla_attn_paged_i8kv MR`:** `8/8` PASS (`max_err = 0.00189..0.00363`).
- **`r4d_moe_iqr.hip`:** **`0` VGPR spills** (eliminated all 6 pre-existing spills).
- **`RADIANCE_CPU_TAIL_CHECK=1`:**
  - `pmax=0`: Rank 0 `996` layers `rel l2 = 3.370e-04`, `max abs = 7.812e-03`, `0` timeouts; Rank 1 `rel l2 = 4.202e-04`, `max abs = 1.562e-02`, `0` timeouts.
  - `pmax=64`: Rank 0 `1,267` layers `rel l2 = 3.297e-04`, `max abs = 7.812e-03`, `0` timeouts; Rank 1 `rel l2 = 3.250e-04`, `max abs = 7.812e-03`, `0` timeouts.
- **Host Build & Audit Gates:** `253/253` CTests PASS (`TEST_JOBS=8`, 8 standard host-skipped), `cargo test --offline --workspace --release` (`-D warnings`) PASS, `scripts/audit_cpu_isa.py --mode portable /build` **`0` violations**, `tests/artifact_sums.sh /src` **`1 artifact(s), every hash matches`**, `837M` clean rootfs.
