# Pass 6 & Pass 7 Retrospective — `ling-3.2-flash-r9700-radiance v3.3.0`

Engineering post-mortem of what worked, what failed on first attempt, what assumptions proved false, and how each issue was resolved during the `v3.3.0` gap-closure release against DeepSeek-V4.1-Flash-1214 Affinity `v6.16.0`.

---

## 1. What Delivered the Biggest Wins

1. **Tiled 32K Prefill + `prefill-span: 4` + `prefill-span-first: on` (`2.04×–2.33×` Cold Prefill):**
   - `19.6K`: `740.6 → 1,638.7 tok/s` (`2.21×`).
   - `33.9K`: `743.3 → 1,734.0 tok/s` (`2.33×`).
   - `67.7K`: `769.1 → 1,721.1 tok/s` (`2.24×`).
   - `130.1K`: `749.0 → 1,529.4 tok/s` (`2.04×`, `-88.6 s` TTFT).
   - `46.3K` Hermes agentic cold TTFT: `62.12 → 27.55 s` (`2.25×`).
2. **`CPU-TAIL` AVX-512BW `T0` Prefetch + `t23` + Outer Row-Ahead Phase C Prefetch (`70.2 GB/s` peak):**
   - Pass 1 ablation overturned the default `NTA` (`PF=1`) assumption: `NTA` ran `44.2 GB/s` (`32.14 tok/s`), `PF=0` `51.7 GB/s` (`33.65 tok/s`), while **`PF=2` (`_MM_HINT_T0`) + `23` threads** jumped to `58.5 GB/s` (`39.30` med / `42.57` peak).
   - Track 1 then discovered Phase C (`down`, `fc=384`, `nb=3`) had **0% software prefetch** because the inner guard `b + 4 < nb` was always false for `nb = 3`. Adding outer row-ahead prefetch + `kDnChunk = 128` pushed live `CPU-TAIL` bandwidth to **`68.9–70.2 GB/s` (`462–488 us/layer`)** with `0` merge timeouts across `233,655` layers.
3. **KDA `R=8` + Hardware Fast-Math (`1.71×` on `H=32, T=8192` Anchored Prefill):**
   - Replaced the slower `BT=16` chunkwise WMMA experiment with `kda_fast_expf` (`__builtin_amdgcn_exp2f`) / `kda_fast_rcpf` (`__builtin_amdgcn_rcpf`) + `R=8` rows/wave inside `kda_rows_kernel`. Only `+1` VGPR (`94` vs `93`), `0` spills, `0 B` LDS, `0 B` scratch, `st_rel = 2.16e-9`.
4. **Multi-Level `PrefillStager` Guarded at `>= 4097` Tokens (`stage_min_env = 4097`):**
   - Raising ring ahead-staging guard `50% → 60%` (`core/place/stager.cpp:230`) plus arming rings at `>= 4097` keeps `8.30 GiB` lent at `4096` tok (`10.33 GiB` at `32` tok) while enabling full layer-ahead staging at `8192 / 16384 / 32768`.
5. **100%-Cached `130.1K` Decode (`20.09 tok/s`, `+71.0%` vs `v3.2.0`):**
   - Combined `CPU-TAIL` Phase C prefetch, coalesced `uint64_t` P2P `wht6`, `exact_reg`, fused router, and `RADIANCE_MLA_PAGED_MR=0` (clean 100%-cached `130.1K` decode `20.09` vs `MR=1` `19.65 tok/s`).

---

## 2. Mistakes, False Assumptions & Fixes

### 2.1 `BT=16` Chunkwise WMMA KDA Was `0.99×` Slower — AND Skipped Ling-3.2 Entirely
- **Assumption:** Chunkwise WY WMMA (`BT=16, BV=16, 30,656 B LDS`) would accelerate `kda_update` prefill just like GDN `C=64`.
- **Reality (Dual-R9700 `--perfkda 8192 5`):** `R4D_KDA_CHUNK=1` ran **`4,772.0 us`** vs stock **`4,730.2 us`** (`0.99×`) at `H=8` because vector decay forced `120` scalar `ex2` ops/wave, 4 `lds_barrier()`s, and a 2-blocks/CU LDS cap.
- **Second Catch:** Pass 1 `profile-ops` proved **all `378` Ling-3.2 prefill `kda_update` calls** (`3,968.70 ms`, `12.0%` of total active GPU time) use `state_form=anchor`. Because `r4d_kda.hip` gated chunkwise on `!j.anchor`, **the chunkwise kernel never executed once on Ling-3.2 prefill**.
- **Fix:** Reverted chunkwise KDA; added `kda_fast_expf`/`kda_fast_rcpf` + `R=8` directly in `kda_rows_kernel` (works identically for `state_form=anchor` and `per_candidate`). Result: **`1.51×` at `H=8`**, **`1.71×` projected vs stock / `1.29×` over `R=4` fast-math at `H=32, T=8192`**, `0 outside` on every `kda_update` test.

### 2.2 `stage_min_env = 257` Triggered a Warm-Turn Eviction Storm
- **Assumption:** Enabling `PrefillStager` on steps `> 256` tokens would accelerate `~1,780`-token warm agentic turns.
- **Reality (`P2-A1` / `P2-A2`):** At `~1,780` tokens over `512` experts (`top_k=8`), average tokens/expert is `< 28` (`<= 1` GEMM M-tile). Arming the stager copied `~106 GiB` of pooled experts over PCIe per turn AND dropped the `4096`-token arena loan from `8.30 GiB → 4.78 GiB` (evicting `~930` hot experts).
  - Warm median TTFT regressed **`7.61 s → 10.28–10.38 s`**.
  - `mover` h2d exploded to **`1,805.34 GiB`** (on `8k`).
  - `33.9K` prefill regressed **`21.13 s → 26.29 s`** (tail chunk hit the staging tax).
- **Fix:** Changed default `stage_min_env` in `core/engine_bringup.cpp:6514` from `257` → **`4097`**.
- **Result (`v3.3.0-rc2`):** Warm median TTFT snapped back to **`7.577 s`**, `mover` h2d dropped **`1,805 → 576.54 GiB` (`-68.1%`)** across the entire suite, `33.9K` jumped to **`19.22–19.55 s` (`1,734–1,764 tok/s`)**, and 8-turn agentic wall time fell **`189.61 s → 138.31 s` (`-27.1%`)**.

### 2.3 `33K → 130K` HTTP `503` — `draft_pass == -1` Bypassed `pass_key` Guard
- **Symptom:** Both Pass 1 (`A3c`, `13.59 s`) and Pass 2 (`P2B_130k`, `14.00 s`) stopped on an error when `130K` ran right after `33K` with `max-num-batched-tokens: 32768`, yet `130K` alone always passed (`1,471.8 tok/s`).
- **Root Cause (Captured in `/tmp/pass2_fail_REPRO_span4first.log`):**
  ```
  E rank 0: draft pass -1 at 32768 tokens issued differently from its recording after 0 plays, so the pass depends on something the recording's key does not carry: record 0: kernel _ZN12_GLOBAL__N_113aql_copy_linkEPKDv4_jPS0_m: its arguments differ at byte 1
  E drafter 'mtp': pass 0 of step 138 failed: called in the wrong phase -- the engine cannot continue
  ```
  `Scheduler::init_draft_plan()` (`core/sched/scheduler.cpp:4349`) unconditionally sets `p.phase = RAD_PHASE_DECODE`, even for the MTP drafter's `32768`-token tiled catch-up pass (`draft_pass == -1`), which uploads per-step `b_tile_i32` from the pinned ring. Thus `core/runtime/ctx.cpp:1072` (`if (b->n_tok > 8192 && b->phase != RAD_PHASE_DECODE) return 0;`) let it through to the tape recorder!
- **Fix:** One line in `core/runtime/ctx.cpp:1072`: `if (b->n_tok > 8192) return 0;`.
- **Result:** `33K → 130K` back-to-back and full 6-cell / 12-NIAH `bench_ling32.py` passed with `0` tape errors.

### 2.4 `RADIANCE_CPU_TAIL_CHECK=1` `rel l2 = 2.4e-4..4.2e-4` (Benign BF16 Quantization Cascade)
- **Observation:** `CPU_TAIL_CHECK=1` reported `rel l2 = 3.370e-04 / 4.202e-04` (`max abs = 7.812e-03 / 1.562e-02`, 1–2 BF16 ULPs across `127M` elements) at `pmax=0`, and `3.297e-04 / 3.250e-04` at `pmax=64`, with `0` timeouts.
- **Proof of Zero AVX-512BW Defect:** Track 1 unit tests (`pool_w4nl64_fc384_nembd4096_avx512bw_matches_scalar_all_modes`, `20,532` checks) proved:
  - `dot_2w(nr=2..16)` vs `nr=1`: **`0` bit differences**.
  - `avx_vs_f64`: **`rel_l2 = 1.212e-07`**.
  - `expf_avx512f` max rel err: **`1.798e-07`**; `bfr_avx512f`: **bit-exact**.
  - Differences originate from benign BF16-midpoint tie rounding cascading through `q_sc = amax/127` in downstream int8 activation quantization.
- **Gate Updated:** `rel l2 < 1e-3, max abs <= 0.032, 0 timeouts` (passed on both `pmax=0` and `pmax=64`).

### 2.5 Minor Build / Tooling Fixes
- **`r4d_emu` host compile:** Guarded `__builtin_amdgcn_exp2f` / `__builtin_amdgcn_rcpf` in `libr4d/r4d_kda.hip` with `#if defined(__HIP_DEVICE_COMPILE__)`.
- **CTest `trigger_test` (#171) flake under `-j16`:** Resolved by building with `TEST_JOBS=8` (`253/253` PASS).
- **`bench_ling32.py` missing `rocm-smi`:** Host uses amdgpu sysfs (`hwmon*/temp2_input`); wrapped cleanly during canonical run.
- **`r4d_moe_iqr.hip` 6 VGPR spills:** Removed `NT=10` branch and capped `F::B >= 6, NT >= 4` at 6 waves → **`0` spills** in real `gfx1201` ELF.
- **`b_tile_i32` conditional declare:** Fixed `probe_arena_levels()` mismatch by gating on `real_tok > LingMla::kScratchRows`.

---

## 3. Why 3-Bit (`w3nl64` / `iq3r`) Is **NO-GO** for `v3.3.0`

We evaluated packing more experts into Dual-R9700 VRAM using 3-bit expert weights:
1. **`r4d_moe.hip` has no `w3nl64` kernel** — adding it requires new decode/prefill HIP kernels + AVX-512BW CPU-TAIL unpack/dot kernels.
2. **`r4d_moe_iqr.hip` `u3` trellis format is incompatible with `core/runtime/cputail.cpp`** (which only implements `i8` + `w4nl64`). Disabling `CPU-TAIL` on off-card experts would cost **`~15 tok/s`** even after fitting more slots in VRAM.
3. **Conversion & IQ cost:** Re-quantizing all `34,816` experts from BF16 with GPTQ+TCQ takes **`~8–12 h`** with material IQ regression risk (recall 5-bit `ud-iq5kda` already failed `linux_cmd` in Pass 5).

Keeping `ud-iq6kda-w4nl64.rad` with `CPU-TAIL` `T0` + `t23` + Phase C prefetch preserves **`10/10` IQ**, **`61.74%` MTP accept**, and **`44.46 tok/s`** peak decode.

---

## 4. Host Observation: PCIe Link Trained at `8.0 GT/s x16` (PCIe 3.0)

Startup diagnostics noted both R9700 cards running **`8.0 GT/s x16` of `32.0 GT/s x16`** at `37–40%` busy (`card 0000:1a:00.0` / `0000:3d:00.0`). On Dual Xeon Platinum 8160 (Skylake-SP, PCIe 3.0 maximum), `8.0 GT/s x16` is the **platform ceiling** (`~12–13 GB/s` practical H2D per card), which is also why avoiding unnecessary warm-turn expert staging (`stage_min_env = 4097`) produced such a dramatic latency drop (`10.38 s → 7.58 s`).

---

## 5. Remaining Gap vs DeepSeek-V4.1-Flash Affinity `v6.16.0` & Next Ideas

| Dimension | Ling-3.2 `v3.3.0` | DeepSeek-V4.1 Affinity `v6.16.0` | Root Cause / Next Pass Idea |
|---|---:|---:|---|
| Decode (`c=1` warm / peak) | `33.98–35.28` / `44.46 tok/s` | `58.5–67.0 tok/s` | Off-card `w4nl64` expert volume (`8.3` misses/layer × `23` CPU threads vs Affinity's higher VRAM residency + narrower total experts). Potential future pass: hot-layer pinning + `w4` NUMA-aware stripe prefetch. |
| Cold prefill (`64–68K`) | `1,721.1 tok/s` | `2,717 tok/s` | Platform PCIe 3.0 x16 H2D (`12 GB/s`/card) copying `~106 GiB` pooled experts per layer pass. Potential future pass: `64K` span chunk or persistent `w4` ring sharing. |
| Warm TTFT (`130K`) | `0.29 s` | `0.12–0.14 s` | Already `294.6×` speedup; remaining `~150 ms` is host prompt tokenize + hash + KDA state restore. |
