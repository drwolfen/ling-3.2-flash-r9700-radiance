# Pass 3 Holistic Retrospective & Hardware Analysis — `v3.0.0`

This document records the holistic end-to-end architectural analysis, cache-hierarchy mapping, eight identified engine bottlenecks, Pass-2 mistake/assumption audit, and hardware stall-point analysis for **OpenUncensored/Ling-3.2-flash-Uncensored** (`bailing_moe_v3_vl`) running on **Dual AMD Radeon AI PRO R9700 (`gfx1201`) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4)**.

---

## 1. Holistic Dataflow & Cache-Hierarchy Mapping

Ling-3.2-Flash differs structurally from DeepSeek-V4.1-Flash (`deepseek41`):
- **Hybrid 7:1 KDA + MLA Trunk:** `63` KDA linear-attention layers (`128x128` `f32` recurrent state, `bf16` / `IQ8R` projections) interleaved with `9` trunk MLA layers (`512` latent + `64` RoPE, `580`-byte per-row scaled `i8` KV rows) + `1` MTP MLA draft layer (`blk.72`).
- **Extreme Expert Sparsity (`512` routed experts, `284.84 GiB` container):** `68` trunk routed layers + `1` MTP routed layer hold `35,328` `w4nl64` expert weight pairs (`~142.4 GiB/rank`), far exceeding `31.86 GiB/card` GDDR6.

Mapping every byte across the physical memory hierarchy revealed the true bottlenecks:

| Hierarchy Layer | Capacity / Bandwidth | `v2.1.0` Utilization | `v3.0.0` Utilization |
|---|---|---|---|
| **RDNA4 VGPR / Scratch** | `256` VGPRs / Wave32 | `attend_paged_tile<false, int8_t>` spilled **`116 B`** to scratch (`256` VGPRs) via `uint16_t held[64]` | **`0 B` scratch spills** across all `r4d_mla.hip` paged/expand kernels (`146` VGPRs) and `r4d_kda.hip` (`46–95` VGPRs) |
| **RDNA4 LDS** | `64 KiB` / CU | `41 KiB` used in `attend_paged_tile` (`23 KiB` idle) | `57.2 KiB` (`keys_t[512*16]` staging eliminates `held[64]` and enables `128`-bit coalesced `9,280 B` `i8` page loads) |
| **RDNA4 MALL (L3)** | `64 MiB` / card | `kda_update` ran in `libgeneric` with temporal loads evicting active experts from MALL | Native `r4d_kda.hip` uses non-temporal `128x128` state loads/stores (`__builtin_nontemporal_load/store`), keeping MALL warm for VRAM-resident MoE weights (`moe_gemm_q` keeps temporal `RT` loads) |
| **GDDR6 VRAM** | `31.86 GiB` / card (`640 GB/s`) | Decode arena held `739.02 MiB/card`; KV `i8` `3.34 GiB`; static `8.36 GiB`; `2,768` slab slots | `32`-token decode arena probe shrinks decode arena **`739.02 -> 138.94 MiB/card`**, lending **`7.03 GiB` (`1,862` slots/card)** from arena + **`2.79 GiB` (`740` slots/card)** from KV -> **`5,365` total expert slots/card** during decode |
| **Socket-0 PCIe 3.0 x16** | `~12.4 GB/s` / card | Every decode step stalled on PCIe 3.0 expert streaming (`moe_gemm_q = 89.91%` of `566.8 ms` step); prefill clamped to `4,096`-tok chunks (`checkpoint-interval: 4096`) and uncompressed `bf16` TP2 wire | Decode bypasses PCIe completely for non-resident experts via `AVX-512BW` `CPU-TAIL`; prefill doubles chunk size (`8,192` tok, `checkpoint-interval: 8192`) and compresses TP2 all-reduce `2.67x` via `tp-wire: wht6` (`<= 15` decode rows stay 100% bit-exact `bf16`) |
| **Dual-NUMA DDR4** | `754.5 GiB`, `12` channels (`~155 GB/s` practical) | Single-NUMA pinned pool on Socket 0 (`~65 GB/s`), `4 KiB` pages, `36 GiB` KFD lock cliff | Dual-NUMA (`RADIANCE_DUAL_NUMA_POOL=1`) + `2 MiB` THP + adaptive `32 GiB` KFD lock + `22` AVX-512BW workers/rank (`44` physical cores) achieving **`136.4–138.8 GB/s`** sustained (`469–493 us/layer`, `0` timeouts) |

---

## 2. Eight Unoptimized Engine Components Identified & Solved

1. **PCIe-Bound Non-Resident Expert Decode (`core/device/aql.cpp`, `core/runtime/cputail.cpp`, `core/place/mover.cpp`):**
   - `v2.1.0` ran `100%` of `w4nl64` routed experts on GPU, streaming ~90% of active experts across PCIe 3.0 x16 (`12.4 GB/s`) at `10.44 tok/s`.
   - **Fix:** Enabled Dual-NUMA host pool + `2 MiB` THP + adaptive `32 GiB` KFD lock + `AVX-512BW` (no VNNI required on Skylake-SP) `w4nl64`/`i8` `CPU-TAIL` (`RADIANCE_CPU_TAIL=1`, `RADIANCE_CPU_TAIL_THREADS=22`) + `Mover::host_pool_ranges()` fix -> **`10.44 -> 32.03 tok/s`** (`3.07x`) in Step 1 alone, climbing to **`36.20 tok/s` median / `39.99 tok/s` peak** after GPU & Pass-2 tuning.
2. **Unfused Residual + TP2 All-Reduce + RMSNorm + Quantization (`arch/bailing_hybrid/bailing_hybrid.cpp`):**
   - `v2.1.0` emitted separate `all_reduce`, `add` (`146` ops), `rmsnorm`, and `had_quant_i8g` launches per sublayer.
   - **Fix:** Enabled `LayerFold` + `ar_rmsnorm_had_quant_i8g`, fused `LingMla` `q_a_norm` via `NormQuantPair`, added native `act="silu_step"` (`ACT == 4`) to `libr4d/r4d_fused_quant.hip`, hoisted `shared_one` into a single `fill` per pass (`69 -> 1`), and enabled `RAD_CHAIN_ALWAYS`.
3. **Oversized Decode Activation Arena (`core/engine_bringup.cpp`, `arch/bailing_hybrid/bailing_hybrid.cpp`):**
   - `v2.1.0` probed the lowest arena level at `256` tokens (`739.02 MiB/card`) and kept `558 MiB/card` of decompressed MLA prefill buffers live during decode.
   - **Fix:** Added a `32`-token decode arena probe + `shrink_decomp` (`shape[0] = 1` when `max_tok < 64`), cutting decode arena **`739.02 -> 138.94 MiB/card` (`+1.20 GiB` total VRAM lent to experts)**.
4. **Generic `libgeneric` KDA Recurrence & Unfused Multi-Output Projections (`libr4d/r4d_kda.hip`, `libr4d/r4d_gemm_i8a8.hip`):**
   - All `63` KDA layers (`126` bands) fell back to `libgeneric` with temporal state loads; `qkv/forget/gate` and `q_rope/q_nope` launched `209` separate `gemm_nt_q` kernels per pass.
   - **Fix:** Implemented native `libr4d/r4d_kda.hip` (Wave32 DPP reductions, non-temporal state loads/stores, `r4dchain` AQL chaining, `0` scratch spills, `0 B` LDS) and `gemm_iq8r_multi_m16` (`group=256`) fusing `LingKda::op_qfg` and `LingMla::op_qb` (`-136` GEMM launches/pass).
5. **`r4d_mla.hip` Register Spill (`116 B`) & Byte-Wide `i8` KV Loads (`libr4d/r4d_mla.hip`, `libgeneric/gen_model_kv_rope.hip`):**
   - `attend_paged_tile<false, int8_t>` held `uint16_t held[64]` in registers (`256` VGPRs, `116 B` scratch spill) and performed 4 byte loads for `(ks, vs)` scales.
   - **Fix:** Moved `keys_t` into `16 KiB` of unused LDS (`total 57.2 KiB < 64 KiB`), packed `(ks, vs)` into a single aligned `uint32_t` load/store (`f16_scale_pair`), and added a **zero-ABI-break `128`-bit coalesced `9,280 B` (`580 x uint4`, `64 B`-aligned) contiguous `i8` page fast path** -> **`146` VGPRs (`-110`), `0 B` scratch spills**, lifting `130.1K` decode **`11.05x`** (`0.75 -> 8.29 tok/s`)!
6. **Prefill Chunk Clamping & Uncompressed Prefill TP2 Wire (`radiance.yaml`):**
   - `checkpoint-interval: 4096` silently clamped `max-num-batched-tokens: 8192` to `4,096`-token chunks (streaming `123.6 GiB/card` across PCIe 3.0 twice as often), while `tp-wire: exact` sent `9.2 GiB` of `bf16` reductions per 8K chunk.
   - **Fix:** Set `checkpoint-interval: 8192`, `prefill-tail-snapshot: off`, and `tp-wire: wht6` (`exact_rows = 15`, keeping decode `100%` bit-exact `bf16` while compressing prefill TP2 reductions `2.67x`) -> **`2.0x–2.45x` faster true 0%-cached cold prefill** (`659.2 tok/s` at 34K, `609.0 tok/s` at 67.7K, `472.1 tok/s` at 130.1K) and **`11.9x`–`21.7x`** warm TTFT (`4.33–5.12 s`).
7. **Remaining C++ Tooling & Uncached Per-Token SSE Detokenization (`crates/rad-tools/src/rad_schemas.rs`, `core/server/adapters.h`, `crates/rad-sched/src/suffix.rs`, `core/runtime/issue.cpp`):**
   - `tools/rad_schemas.cpp` was the last pure-C++ CLI checker; `TokenizerBridge::{piece,token_bytes,reply_bytes}` allocated `std::vector<int32_t>{id}` and ran `tok_.decode()` per streamed token; `SuffixIndex` lacked stride-1 arithmetic progression prediction; `sync_residency` could push duplicate `t.pend` entries.
   - **Fix:** Ported `rad-schemas` to Rust (`crates/rad-tools/src/rad_schemas.rs`), added parallel `TokenizerBridge::prewarm_token_caches()` (`O(1)` lock-free SSE lookup), added `DigitVocabTable` + `RADIANCE_SAM_PROGRESSION=1`, and deduplicated `t.pend`.
8. **Single-Threaded & Non-Keep-Alive Python Benchmarks (`scripts/bench_verbosity_iq.py`, `scripts/expert_stats_report.py`, `scratch/bench_ling32.py`):**
   - **Fix:** Switched `bench_verbosity_iq.py` to thread-local persistent `http.client` keep-alive + `--concurrency N`; collapsed 4 redundant sorts/layer into single-sort `analyze_counts` + `ThreadPoolExecutor` in `expert_stats_report.py`; fixed prefix-cache contamination in `bench_ling32.py` `make_haystack` (`cold_cached_tokens == 0` enforced).

---

## 3. Mistakes & Invalidated Assumptions (Pass 1..Pass 3 Audit)

| # | Initial Mistake / Wrong Assumption | Root Cause Discovered | Resolution / Pass-2 Re-Iteration |
|---|---|---|---|
| 1 | Assumed `bench_v210.json`'s `968.8 tok/s` (34K) and `599.0 tok/s` (67.7K) were 0%-cached cold prefill | `make_haystack` placed `filler * half` *before* `[SECRET_{tag}]`, so prior cells and `/models/pcache-ling32-w4nl64.bin` pre-populated up to ~50% of every prompt (`34.9K` uncached took `113s` = `~309 tok/s`, `64.5K` uncached took `334.7s` = `~193 tok/s`) | Added byte-0 `[BENCH_HEADER_{tag}]\n` and explicit `cold_cached_tokens == 0` reporting in `scratch/bench_ling32.py` and `ab_decode.py`; verified honest `659.2 / 609.0 / 472.1 tok/s` true 0%-cached cold prefill |
| 2 | Assumed `max-num-batched-tokens: 16384` would double prefill speed over `8192` | `16384 > LingMla::kScratchRows (8192)` disabled decompressed MLA prefill (`can_decomp = false`) and fell back to quadratically slower absorbed `mla_attn_paged` (`394.7` vs `659.2 tok/s`) | Reverted to `max-num-batched-tokens: 8192` + `checkpoint-interval: 8192` + `prefill-tail-snapshot: off` + `tp-wire: wht6` |
| 3 | Assumed `prefill-span: 2` + `checkpoint-interval: 4096` spanned from token 0 | Scheduler kept chunk 1 at `4,096` (`28,672` warm cache on 34K = `11.86 s` warm TTFT, `592.4 tok/s` cold) | Switching to `checkpoint-interval: 8192` lifted 34K cold prefill `+11.0%` (`592.4 -> 659.2 tok/s`) and cut warm TTFT `11.86s -> 4.33s` (`32,768` cached) |
| 4 | Assumed breaking `kv_store_i8` `580 B` AoS layout into SoA was needed for 128-bit loads | `ERNIE-5.5` / `GLM-5` / `DeepSeek-V4.1` DSA & `libavx` share `kv_store_i8` `580 B` AoS ABI; AND `16 x 580 = 9,280 B = 580 x 16 B` is *already* `64 B`- and `16 B`-aligned | Built zero-ABI-break `128`-bit coalesced `uint4` staging into LDS `keys_t` inside `r4d_mla.hip`, preserving full cross-arch compatibility with `0` spills |
| 5 | Assumed `lq_tcq_gpu.hip` upstream checkout compiled standalone without `lq_tcq.h` | Upstream added `o.b0 = b0;` to `lq::Scales`; also `rad-convert` wasn't linking newly built `libquant.so` until `--target libquant` was built | Removed stale `o.b0 = b0;` line while keeping `hip_submit_mu()`, `max_grid_rows`, and `merge_mu`; verified `libquant.so` builds cleanly; confirmed full 35,328-weight trellis + Hessian calibration exceeds 45-min cap -> kept `w4nl64` |
| 6 | Assumed `CPU-TAIL` default `20` workers/rank was already optimal on 48C Xeon 8160 | **Pass-2 Iteration:** Tested `RADIANCE_CPU_TAIL_THREADS=22` (`44` physical workers, leaving `4` cores for rank/HTTP/KFD) | **WIN:** Per-layer CPU-TAIL latency dropped **`-14.1%`** (`543.5/577.5 -> 469.0/493.4 us`), DDR4 bandwidth hit **`136.4–138.8 GB/s`**, cold-boot median rose **`+3.3%` (`34.11 -> 35.24 tok/s`)**, and peak single-stream decode hit **`39.99 tok/s`**! Promoted to `Dockerfile` & systemd |

---

## 4. Hardware Stall-Point Analysis & Next-Pass Roadmap

With `v3.0.0`, further software-only gains on this hardware hit two hard physical walls (`< 2–3%` remaining headroom):
1. **Decode Wall (`~36–40 tok/s`):** Dual-NUMA DDR4 `CPU-TAIL` now sustains **`136.4–138.8 GB/s`** out of the `~155 GB/s` practical 12-channel DDR4-2666 ceiling (`89.5%` hardware efficiency!), while GPU-side trunk dispatches are already down `-19.6%` (`2,191 -> 1,762`) with `0` spills and `293` AQL-chained dispatches.
2. **Cold Prefill Wall (`~659–698 tok/s` at 19.6K–34K, `472 tok/s` at 130.1K):** Each `8,192`-token chunk must stream `~117.7–123.6 GiB/card` of non-resident `w4nl64` experts over Socket-0 PCIe 3.0 x16 (`~12.4 GB/s`/card = **`~10.0 s` pure DMA physics floor per chunk**).

### Recommended Pause & Future Work (Beyond `v3.0.0`)
Pausing optimization at `v3.0.0` is recommended; crossing the next 2x step requires one of two major offline/architectural projects:
1. **Chunked `> 8192` Decompressed MLA Prefill:** Allow `LingMla::step` to tile `op_expand_rows` / `attn_partial` in `8,192`-row stripes when `max-num-batched-tokens: 16384`, keeping decompressed MLA active while halving `123.6 GiB/card` PCIe expert passes (`~659 -> ~1,150+ tok/s` true cold prefill).
2. **Offline Hessian-Calibrated `IQR-V4` + `AVX-512BW` `TrellisMad` (`fmt == 2`):** Dedicated multi-hour offline conversion using the now-fixed `libquant.so` (`hip_submit_mu()`) to shrink expert footprints ~15–20% if quality matches `w4nl64`'s `10/10` IQ.
