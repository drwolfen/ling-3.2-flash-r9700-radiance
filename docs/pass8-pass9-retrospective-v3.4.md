# Pass 8 & Pass 9 Retrospective — `ling-3.2-flash-r9700-radiance v3.4.0`

## Summary

Pass 1 (`v3.4.0-p1`) ported upstream Radiance `v2.12.0` + PR `#1617`/`#1624`, overhauled `CPU-TAIL` AVX-512BW micro-kernels and batched `kTapeCtLayerTable` refreshes, added native wave32 `gfx1201` group-router and skinny `m16` BF16 router GEMM kernels, and enabled `bailing_hybrid` shared-expert overlap and sharded `L72` MTP projections. Pass 2 (`v3.4.0-rc2`) audited every Pass 1 mistake, false assumption, and log anomaly, fixed all of them cleanly, validated `253/253` CTests + unstripped `audit_cpu_isa.py` + `chain_scalar_audit` + global ELF VGPR spill diff (`0` new/increased spills), and shipped **`v3.4.0`** with **`47.16 tok/s`** warm agentic median decode (**`57.29 tok/s` peak**), **`50.81 tok/s`** `c=2` aggregate, **`41.42 tok/s`** `10/10` IQ, **`12/12`** NIAH, **`0`** GPU stalls, and **`0`** DMA fallback warnings.

---

## Mistakes & False Assumptions Caught and Fixed

### 1. Catastrophic AQL Chain Corruption in `r4d_gemm_bf16_nt_m16.hip` (`rel l2 1.10–2.76`)
- **What went wrong:** The initial `r4d_gemm_bf16_m16_preload_kernel<int SK, bool CHAIN, typename CT>` template used `bool CHAIN` and `hipLaunchKernelGGL` instead of Radiance's `class CH` (`r4dchain`/`R4dUnchained`) convention and `R4D_EMIT`.
- **Root cause:** `core/device/aql.cpp` detects chained kernels by checking for `"r4dchain"` in the mangled ELF symbol name. Because `...ILi8ELb1EfE...` lacked `"r4dchain"`, `aql.cpp` treated the kernel as unchained (neither clearing stale `R4dChainRec`s nor advancing `s->chain_issued` by 32), while `kChained[]` still passed `chain=1` so `r4d_chain_done()` blindly added `+32` rogue increments to `s->chain_ctr` (`+2,176/step` on `M=4` verify). Every downstream chained kernel bypassed its wait and race-corrupted `w.edn`.
- **Fix (commit `2a5bf18b`):** Converted to `template <int SK, class CH, typename CT>` (`r4dchain`/`R4dUnchained`) + `R4D_EMIT`. Verified `8r4dchain`/`12R4dUnchained` symbols, `0` new VGPR spills, `gemm_nt_f32_bf16_m16` selftest PASS, and live `CPU_TAIL_CHECK` `rel l2 = 1.159e-04..1.277e-04`.

### 2. `router_sigmoid_group_topk_scatter_f32` Reference Mismatch (`M=4..128`)
- **What went wrong:** Selftest compared the new wave32 scatter kernel byte-for-byte against `router_sigmoid_group_topk_f32`, which fell back to `libgeneric/gen_router.hip` (`1/(1+expf)` + sequential sum vs `libr4d`'s `r4d_fast_sigmoid` + butterfly `r4d_wave_sum`).
- **Fix (commit `2a5bf18b`):** Implemented and registered native `router_sigmoid_group_topk_f32` (`router_sigmoid_group512_wave_kernel` and `router_sigmoid_group_wave_kernel`, 4-wave 2 KiB LDS bias staging, `vspill=0`) in `libr4d/r4d_router_sigmoid.hip` + `libr4d/r4d_rows.cpp` (`kChained[]`). Both `router_sigmoid_group_topk_f32` and `router_sigmoid_group_topk_scatter_f32` pass with bit-exact parity.

### 3. Remaining `dmaFB=1` Warnings in `core/place/mover.cpp`
- **Pass 1 mistake:** Guarding `refuse()` behind `!(g_mover_defer_ok && mover_defer_busy())` eliminated `dmaFB` on `p1_base` and 9/13 A/B runs, but `4/13` runs (`pmax_256_cap256`, `pmax_512`, `pmax_1024_cap256`, `ckpt_32k`) still logged `"a DMA batch went to the compute stream instead (the DMA queue is too far behind)"`.
- **Root cause:** After a large prefill released its 2,732-slot arena loan, `Mover::fill()` queued > 512 speculative promotions into `move_segs_`. When the next prefill triggered `Mover::reclaim()` (`DeferGuard force(false)`), `rad_xp_behind(device_) + k > kDmaBehindMax` overflowed.
- **Pass 2 fix (commit `5a9bf315`):** Paced `Mover::fill()` to available DMA headroom (`kDmaBehindMax - kWtabPatch - (rad_xp_behind + move_segs_.size())`) and drained the DMA queue + compute stream before forced `flush_moves()` in `reclaim()`, `drop_slab()`, and `drain_dma()`.
- **Verified result:** `DMA_FALLBACK_COUNT = 0` across every Pass 2 run (`spanmin_8192`, `CPU_TAIL_CHECK`, and the entire 6-suite release run).

### 4. Unwired `window_for_ctx()` for 4 Context-Length EMA Draft Buckets
- **Pass 1 mistake:** Track 4 implemented 4 context-length buckets (`<8K, 8-32K, 32-128K, >=128K`) in `crates/rad-sched/src/draft.rs` and wired `adapt_retire_ctx()`, but `Scheduler::draft_cap()` still called `draft_.window_for(s.adapt)` (global prior only), never invoking `start_for_ctx()`.
- **Pass 2 fix (commit `414e2386`):** Added `window_for_ctx()` across Rust (`draft.rs`), FFI (`sched_rust_ffi.h`), C++ wrapper (`draft.h`/`draft.cpp`), and `Scheduler::draft_cap()` (`scheduler.h`), plus unit test coverage.

### 5. Unconditional `RADIANCE_CPU_TAIL_FUSE_AB=1` Regressed `c=1` Decode
- **Observed in Pass 1 A/B:** `FUSE_AB=1` cut `CPU_TAIL_CHECK` medium-tail latency `-21%` (`1812.6 -> 1433.8 us/layer`), yet regressed `c=1` warm decode from `46.00 -> 35.64 tok/s` (`CPU-TAIL` `434.8 -> 465.5–494.3 us/layer`).
- **Root cause:** With small decode `n_jobs` (`~8` experts × `5` blocks = `40` coarse tasks across `23` threads), fused dynamic scheduling suffered severe tail load imbalance.
- **Pass 2 fix (commit `5a9bf315`):** Replaced boolean `fuse_ab` with tri-state `fuse_ab_mode` (`-1` auto default, `0` off, `1` on). Auto mode enables fused Phase A+B strictly when `x.rows > 16 && total_fuse_tasks >= 4 * n_thr`.

### 6. `checkpoint-interval: 32768` vs `prefill-span-min: 8192`
- **Observed in Pass 1 A/B:** `ckpt_32k` cut `9.6K` cold TTFT `-25.2%` (`14.20s -> 10.62s`), yet dropped prefill staging from `3` ring levels to `2` and dipped `38.5K`/`76.9K` prefill (`1,494/1,622 -> 1,458/1,571 tok/s`).
- **Pass 2 fix:** Kept `checkpoint-interval: 8192` (preserving all `3` staging ring levels) and tested `prefill-span-min: 8192` in Step 3B. Result: **`cold8k_ttft` dropped `14.20s -> 10.43s` (`-26.6%`)** while preserving `3` ring levels, `c2_agg_tps = 63.33`, `cold34k_tps = 1,510.1`, `cold68k_tps = 1,641.1`, and `dma_fallback = 0`. On canonical `bench_ling32`, `8.4K` cold TTFT dropped `14.24s -> 10.31s` (`-27.6%`) and `8.4K` warm TTFT plunged **`3.53s -> 0.30s` (`11.8×`)**.

### 7. Stripped Binaries in `audit_cpu_isa.py` & `RAD_TEST_CPU_BUDGET` on Xeon 8160
- **Mistakes caught:**
  - Running `audit_cpu_isa.py` against the stripped runtime container caused false-positive symbol attribution (`nm: no symbols`). Added `python3 /src/scripts/audit_cpu_isa.py --mode portable /build` directly inside the `Dockerfile` `test` stage (commit `414e2386`), proving `0` violations across all 7 unstripped binaries on every build.
  - On dual Xeon Platinum 8160 (Skylake-SP), 8 host tests exceeded default `RAD_TEST_CPU_BUDGET` (`11–57s` vs `10–40s`) with zero functional failures. Re-running with the Dockerfile's supported `--build-arg TEST_CPU_BUDGET_SCALE=3` and **no `TEST_EXCLUDE`** passed **`253/253`** CTests including `chain_scalar_audit` and `hostbench_test_perf`.

### 8. Operational Pitfalls Resolved
- `deepseek-affinity` is managed by enabled systemd user unit `deepseek-v41-affinity.service`; bare `docker stop` triggers auto-restart. All GPU windows now exclusively use `systemctl --user stop/start deepseek-v41-affinity.service` behind a 10s idle gate and `EXIT` trap.
- `scratch/bench_ling32.py` calls `rocm-smi --showtemp`; wrapped via `run_bench_ling32.py` monkeypatching `get_temps()` to sysfs `/sys/class/drm/card*/device/hwmon/hwmon*/temp2_input`.
- `profile-ops: true` is a YAML key, not a CLI flag.
- Startup log line `watchdog 2000 ms` tripped naive regex `watchdog` in Pass 1's A/B script (real stalls = `0`).

---

## Remaining Bottlenecks for Future Work
- `profile-ops` (`mixed decode + 8K prefill`): `moe_gemm_q` (`52.8%/51.6%`, wait on `N=1280 K=4096`), `gemm_nt_q` (`15.0%/14.7%`), `ar_rmsnorm_had_quant_i8g` (`8.3%/10.1%`, `wire=6` on prefill), `kda_update` (`8.8%/8.6%` on prefill).
- Host PCIe 3.0 x16 (`8.0 GT/s`) remains the primary physical ceiling between Ling-3.2's `282 GiB` weights and DeepSeek-V4.1's `191 GiB` `q2p875q4` footprint.
- Sustained `130K` cold prefill pushed card 2 junction temperature to `109°C` peak at `235 W / -70 mV`; monitor cooling/airflow before scheduling back-to-back `130K` cold prefills.
