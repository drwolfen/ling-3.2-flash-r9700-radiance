# Holistic Two-Pass Optimization Retrospective (`Pass 4 / v3.1.0-pass1` & `Pass 5 / v3.2.0`)

This report documents the fourth and fifth full optimization passes over `ling-3.2-flash-r9700-radiance` (`OpenUncensored/Ling-3.2-flash-Uncensored`, `bailing_moe_v3_vl`) on Dual AMD Radeon AI PRO R9700 (`gfx1201`, `2 × 31.86 GiB` VRAM, `64 MiB` MALL/card) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, AVX-512BW), including live Hermes production profiling, VRAM expert-residency expansion, kernel/ISA verification, and honest mistakes caught and corrected along the way.

---

## 1. Live Production Behavior Observed (`v3.0.0` + Hermes Agent)

Monitoring a multi-hour production `hermes-gateway.service` APK reversing/patching workload against `ling32-radiance:v3.0.0` (`28,651,938` prompt tokens, `179,964` generated tokens, `336` messages reaching `226,634 / 262,144` context tokens) uncovered five production bottlenecks invisible in short synthetic tests:

1. **MTP Layer-72 (`blk.72`) Long-Context Prefill Stalls (`43+` occurrences):**
   - `docker logs ling32-radiance` logged **`43+`** `E device: nothing has advanced in the 5 s since` GPU queue-stall warnings during `75K–226.6K` Hermes turns.
   - Root cause: `Scheduler::init_draft_plan` set `phase = RAD_PHASE_DECODE` and `n_spec = 3` for the Layer-72 `GlmMtp` drafter. Every `8,192`-token MTP history chunk therefore bypassed `LingMla`'s decompressed WMMA prefill path and ran scalar `attend_paged_tile<false, int8_t>` across all `8,192` tokens (even on non-final history chunks whose attention outputs are discarded!).
2. **Agentic Turn-to-Turn Re-Prefill Waste (`prefill-tail-snapshot: off` & `--prefix-resume exact`):**
   - With `checkpoint-interval: 8192` and `prefill-tail-snapshot: off` (or `--prefix-resume exact`), every Hermes tool-call turn re-prefilled up to `8,191` unaligned tail tokens (`11–32 s` TTFT despite `96–99%` prefix overlap).
3. **Production `CPU-TAIL` Batch Geometry (`1.16` Rows per Expert):**
   - Across **`5,276,380` CPU-TAIL layers**, live Hermes traffic averaged **`7.28` experts and `8.43` rows per layer (`1.16` rows/expert → ~85% `nr=1`, ~15% `nr=2`)** at `537.4–557.8 us/layer` (`52.9–54.9 GB/s` per rank), plus `1` merge timeout at `226K` context.
   - `core/runtime/cputail.hip`'s `ct_merge_k` suffered `13` VGPR spills (`1,024 B` scratch, `53,768 B` LDS), while host `cputail.cpp` processed one weight row at a time instead of register-blocking 4 weight rows for `nr=1`/`nr=2` and using AVX-512F FWHT quantization.
4. **Remaining `libgeneric` KDA Tail Ops (`126` Chain Breaks/Step):**
   - `r4d_kda.hip` (`v3.0.0`) promoted `kda_update`, but `rad_ple_conv` (`63` layers) and `gdn_gated_rmsnorm` + `had_quant_act_i8g` (`63` layers) still fell back to `libgeneric`, breaking AQL chains `126` times per pass and writing `63` `[T, 4096]` BF16 intermediate tensors to GDDR6/MALL.
5. **Hermes Live-Session Repetition-Penalty Regressions ("eating paths", "elision pitfall", "miscounting the `35c` register"):**
   - Under Hermes's `dry_multiplier=0.5, presence_penalty=0.35`, DRY and presence penalties penalized repeated long file paths inside GBNF-constrained tool JSON (triggering path elision/truncation) and penalized repeated register/token tokens inside `<think>` arithmetic blocks (causing miscounts on register `0x35c`).

---

## 2. Model Container Format, VRAM Residency & Alignment Audit (`ud-iq6kda-w4nl64.rad`)

Audited via `scripts/audit_ling32_model_formats.py` (`/tmp/ling32_ud_iq6kda_audit.json`):

- **Container:** `RAD2`, `arch_id = bailinghybrid`, `actual_file_bytes = 303,095,820,288` (`282.28 GiB`, **`-2.85 GiB`** vs `iq8rkda-w4nl64.rad`), `data_off = 23,068,672` (`2 MiB`-aligned).
- **Totals:** `72,083` weights (`70,656` routed expert + `1,427` non-expert), `284,658` planes, `6` distinct encodings, `281.99 GiB` plane bytes.
- **Alignment:** **`100%`** of `72,083` entries are `4,096 B`-aligned; **`100%`** of `284,658` planes are `256 B`-aligned (`214,002` also `4,096 B`-aligned). Zero misaligned entries or planes exist.

| Encoding Family | Weights | Bytes (`%`) | Planes / Dtypes | `gfx1201` / Host Execution Path |
|---|---:|---:|---|---|
| **`w4nl64` (`fwht128`)** | `70,656` | `266.86 GiB` (`94.63%`) | `u4` codes + **`fp8_e4m3 [1×64]` scales** + `f32` `scale.1` + `f32{1×16}` LUT | Resident: `libr4d::moe_gemm_w4a8` / `w4a8i8` (Wave32 WMMA + LDS LUT + `FP8 E4M3` 1×64 scales); spilled: Dual-NUMA AVX-512BW `CPU-TAIL` (`4`-row blocked `nr=1/2`) |
| **`IQ6R` (`u6`, `zero=u6`, `bf16 [1×128]`, `fwht128`)** | `168` | `6.75 GiB` (`2.39%`) | `u6` codes + `bf16` scale + `u6` zero | Mid-layer KDA (`blk.4..67` non-MLA `attn_{qkv,gate,output}`), `2.38e-02` rel error (`2×` tighter than 5-bit `IQR-V1`), native `libr4d::gemm_iqr` |
| **Protected `i8` (`fwht128`, `bf16 [1×128]`)** | `270` | `5.17 GiB` (`1.83%`) | `i8` codes + `bf16` scale | **All 4 dense stem layers (`blk.0..3`)**, **all 69 shared experts**, **all 10 MLA layers**, **all 63 `attn_forget`**, and **`blk.68..72`** (`6.34e-03` rel error, Wave32 INT8 WMMA `gemm_iq8r`) |
| **`BF16`** | `560` | `2.62 GiB` (`0.93%`) | `bf16` | Native `gfx1201` BF16 (`token_embd`, ViT, MLA `kv_{a,b}`/`head_gate`, and **`69` bit-exact `glm_router.weight` via `gemm_nt_f32` `w_dtype="bf16"`, `0.000e+00` error**) |
| **Output Head `i8` (`bf16 [1×128]`)** | `1` | `623.59 MiB` (`0.22%`) | `i8` + `bf16` | `output.weight` (`lm_head`), AQL-chained `libr4d::logits_gemm_i8` (prio 60) on both trunk & MTP heads (`-312 MiB/card`) |
| **`F32`** | `428` | `4.57 MiB` (`0.00%`) | `f32` | Native `gfx1201` FP32 VALU / DPP (`rmsnorm`, `gdn_*`, KDA decay, router correction) |

- **VRAM Residency Expansion Result:** Static VRAM dropped **`8.36 → 6.78 GiB/card` (`-1.58 GiB/card`)**, `queue-reserve: 4 → 1` saved `123 MiB/card`, permanent slab grew **`2,763 → 3,128` slots/card (`+365`)**, total decode slots grew **`5,365 → 5,720`**, and `--draft-expert-placement balanced` + `--expert-profile` trimmed `L72` from `512 → 49` hot experts (**`+463` trunk slots/card**) → **`5,671` trunk decode slots/card (`+818` vs `v3.0.0`, `+16.9%`)** with `127.43 MiB` unclaimed (`128 MiB` headroom only).

---

## 3. Pass 4 (`v3.1.0-pass1`) & Pass 5 (`v3.2.0`) Engineering Summary

### Pass 4 (`32e65d0b` — AQL Safety, MTP Prefill Stall Elimination, WMMA `i8` Attention & In-Step Checkpointing)
1. **Upstream `v2.9.0` AQL Queue & Fault Safety (`core/device/aql.cpp`):** Ported `kChainUnbarredMax = 64`, `kReserveMargin = 66`, `Stream::unbarred`, `!(fence & kFenceReleaseSystem)`, `has_ride`, `last_sys_acq`, `dump_queues`, `stream_drain`, `Sig::host_waiters` + `a_event_query` fault check, `a_tape_end` zeroing, and `a_memcpy_list_async` rollback.
2. **MTP `blk.72` Prefill Fast Path & 16-Head WMMA `i8` MLA (`arch/bailing_hybrid/bailing_hybrid.cpp`, `libr4d/r4d_mla.hip`):** Added `kv_only` skip on non-final MTP history chunks (`draft_pass < 0 && n_draft_out <= 0`), enabled `prefill_decomp` on final single-seq MTP chunk (`draft_pass < 0 && n_draft_out == 1 && S == 1 && T >= 64`), parallelized `Q*K^T` across all 4 waves in `attend_paged_tile`, and added 16-head WMMA `attend_paged_matrix_i8<NT>` (`144` VGPRs, `0` spills, `56,896 B` LDS). Result: **`0` stalls** (eliminated `43+` production stalls) and **`+58.7%` `130.1K` cold prefill** (`472.1 → 749.0 tok/s`).
3. **In-Step `history_end` KDA + Conv Checkpointing + `--prefix-resume nearest` (`arch/bailing_hybrid/bailing_hybrid.cpp`, `arch/common/rad_block_glm_kda.h`, `core/mem/kv.cpp`, `core/sched/scheduler.{h,cpp}`, `radiance.yaml`):** Enabled `ckpt_snap_ok = 1`, `ck_split`, `prefill_span >= 1`, `lone_prefill_now_` (`sched_test` `561,369/561,369` PASS) + `prefill-tail-snapshot: on` + `prefix-resume: nearest` → agentic warm cache hit rose `87.6% → 96.73%` and `130.1K` warm TTFT fell **`27.44 s → 0.46 s` (`59.7×`)**.
4. **Hermes Agentic Replay Harness (`scripts/bench_hermes_agentic.py`):** Multi-turn keep-alive 23-tool replay harness with `--check-docker-stalls`, truncated-JSON tool-call sanitization, and `--json-out`.

### Pass 5 (`0e94a178..2438e4a1` — Native `gfx1201` KDA Tail Fusion, Zero-Spill `cputail.hip`, AVX-512BW 4-Row Blocking, Hermes Sampler Guards & Dynamic VRAM Residency)
1. **Native AQL-Chained `ple_conv` & Fused `gdn_gated_rmsnorm_had_quant_i8g` (`abi/rad_op_schemas.h`, `libr4d/r4d_kda.hip`, `libr4d/r4d_{plugin.h,shapes.cpp,rows.cpp}`, `arch/common/rad_block_glm_kda.h`, `arch/bailing_hybrid/bailing_hybrid.cpp`):** Eliminated `63` kernel launches, `63` `[T, 4096]` BF16 GDDR6/MALL round-trips, and `126` AQL chain breaks/step. All `26` `r4d_kda.hip.o` kernels: `<= 121` VGPRs, `0` spills, `0 B` LDS, `0 B` scratch; `r4d_emu_kda` byte-exact; `chain_scalar_audit.py --check` `RC: 0`.
2. **Zero-Spill `cputail.hip` & AVX-512BW 4-Row Register-Blocked `CPU-TAIL` (`core/runtime/cputail.{hip,cpp}`, `core/runtime/cputail_state.h`, `tests/cputail_test.cpp`):** Cut `ct_merge_k` from `256` VGPRs / `13` spills / `1,024 B` scratch / `53,768 B` LDS → **`181` VGPRs / `0` spills / `0 B` scratch / `12,872 B` LDS**; added `64 B`-aligned `CtAlignedBuf`, AVX-512F `fwht128_quant_avx512f`, and 4-weight-row register-blocked `dot_4w_rows_w4nl64_avx512bw<1/2>` (`2,740/2,740` `cputail_test`; live `CPU_TAIL_CHECK` `rel l2 = 9.736e-05 / 9.222e-05`).
3. **Hermes Sampler Guards (`crates/rad-sample/src/{sampler,lib}.rs`, `core/sample/sampler.cpp`, `core/sample/sample_rust_ffi.h`, `Dockerfile`):** Added `RADIANCE_DRY_SKIP_CONSTRAINED=1` (skips DRY & presence/frequency penalties inside GBNF-constrained tool spans) and `RADIANCE_DRY_SKIP_THINK=1` (skips DRY inside `<think>`), passing `3/3` path-elision and `3/3` `0x35c` register-counting stress tests under `dry_multiplier=0.5, presence_penalty=0.35`.
4. **Dynamic VRAM Residency Stack (`arch/bailing_hybrid/bailing_hybrid.cpp`, `arch/common/rad_block_glm_router.h`, `arch/common/rad_glm_tp.h`, `core/place/planner.cpp`, `core/rad_core.h`, `crates/rad-core/src/config.rs`, `data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe`):** Wired `i8` `output.weight` (`logits_gemm_i8` prio 60), native `BF16` `glm_router.weight` (`w_dtype="bf16"` on `gemm_nt_f32`), `--draft-expert-placement balanced`, Zipfian `--expert-profile`, and `ud-iq6kda-w4nl64.recipe`.
5. **Startup Relayout Threading, Format Audit, Dashboard Sync & Rust CLI Ports (`core/engine_bringup.cpp`, `scripts/audit_ling32_model_formats.py`, `crates/rad-tools/src/{gen_tokenizer_ucd,rad_tune}.rs`, `core/server/dashboard_page.h`):** Raised `RelayoutPool` cap to `32` workers (`60.8 s` full load), ported `gen_tokenizer_ucd` & `rad_tune` to Rust (`235/235` tests `-D warnings`, `0` `audit_cpu_isa.py` violations), and synced `dashboard_page.h` + `tests/ARTIFACTS`.

---

## 4. Honest Mistakes, Caught Failures & Corrected Assumptions (Pass 4 → Pass 5)

1. **Rejected — 5-bit `ud-iq5kda-w4nl64.rad` Caught by `CPU-TAIL=1` `10/10` IQ Canary (`linux_cmd`):**
   - *What happened:* `ud-iq5kda` (`184` mid-layer tensors at 5-bit `IQR-V1`, `4.56e-2` rel error) saved `-2.26 GiB/card` (`38.18 tok/s` warm / `41.41` peak) and passed `10/10` IQ on `RADIANCE_CPU_TAIL=0` (`/tmp/iq_v320.json`) and `12/12` NIAH. However, on `RADIANCE_CPU_TAIL=1` (`temperature=0.0`), the canary task `linux_cmd` flipped from `` `--no-pager` `` to `` `--plain` `` (`9/10`) because 5-bit KDA/dense/shared-expert error narrowed the greedy margin below `CPU-TAIL`'s `~9.5e-5` FP accumulation difference.
   - *Fix:* Refused to ship `< 10/10`. Upgraded to `ud-iq6kda-w4nl64.recipe` (protecting all 4 dense stem layers `blk.0..3` + all 69 shared experts at 8-bit `i8` `6.34e-3`, and mid-layer KDA at 6-bit `IQ6R` `2.38e-2`, zero 5-bit tensors). Restored **`10/10` IQ on `RADIANCE_CPU_TAIL=1`** (`3,558` tokens, `122.3 s`), raised MTP draft acceptance to **`60.05%`**, and retained **`+818` trunk expert slots/card** (`5,671` vs `4,853`).
2. **Caught Early — `TP=2` `ffn_down_shexp` (`K=640`) 2-Plane Join Layout Incompatibility:**
   - *What happened:* `rad-convert` runs `declare` at `world=1`, so 5-bit `ffn_down_shexp` passed conversion but failed startup at `TP=2` (`K=640`, `avx_gemm_nt_q` has no 2-plane join layout for odd group count `5`).
   - *Fix:* Kept all `69` `ffn_down_shexp` (and in `ud-iq6kda`, all `69` `ffn_gate_up_shexp`) at `i8 group=128 fwht128`.
3. **Caught Early — `gemm_nt_f32` Required Explicit `w_dtype="bf16"` for `RAD_BF16` Routers (`2438e4a1`):**
   - *What happened:* `libgeneric/gen_glm.hip:111` supports `WBF16=true` BF16 weights on `gemm_nt_f32` only when `RAD_STR("w_dtype", "bf16")` is declared; omitting it caused step-0 `RAD_E_DTYPE` on live GPU execution.
   - *Fix:* Passed `w_dtype="bf16"` in `arch/common/rad_block_glm_router.h` & `arch/common/rad_glm_tp.h` (omitted for `F32` routers), verified via `bailing_hybrid_arch_test` (`16/16`, `10,047` checks), `glm5next_test` (`28,700` checks), and live `RADIANCE_CPU_TAIL_CHECK=1`.
4. **Caught Early — `--prefix-resume exact` Masked `prefill-tail-snapshot: on` Gains:**
   - *What happened:* Boot logs revealed `--prefix-resume` defaults to `exact`, clamping `prefill-tail-snapshot: on` back to `8,192`-token chunk boundaries (so `78,106` resumed at `73,728` and Pass-1 agentic warm cache hit stalled at `87.6%`).
   - *Fix:* Added `prefix-resume: nearest` in `radiance.yaml`, jumping warm agentic cache hit to **`96.73%`** and cutting `130.1K` warm TTFT **`27.44 s → 0.46 s`**.
5. **Caught Early — `NI=19` 88-Thread Background Process Still Starves 44-Core `CPU-TAIL` Over SMT + DDR4:**
   - *What happened:* Even at `NI=19` + idle I/O, an 88-thread `aff-quantize` job ran on the 52 logical CPUs (including all 44 SMT siblings) left unused by `CPU-TAIL`'s 44 physical workers, saturating shared AVX-512 ports and 12 DDR4 channels (`138 → 2 GB/s`).
   - *Fix:* Split validation into `RADIANCE_CPU_TAIL=0` functional/quality gates during host contention, and waited for an idle host before recording any official `RADIANCE_CPU_TAIL=1` speed benchmarks.
6. **Assumptions Rejected Before Editing (Pass 4):**
   - *Padding `HostArena::slot_bytes_` to `64 B`:* Ling-3.2 slots are already `64 B`-aligned (`92,800 B` & `282,820,608 B`), and mutating `slot_bytes_` breaks `ckpt_store_test` and `TierExec` invariants. Kept untouched.
   - *Merging `sweep_container`'s `8 × 64 MiB` ring:* Disk read already hits the `6.4–6.6 GB/s` NVMe ceiling (`47 s`); the rest of boot is KFD `mmap_lock` pinning, not disk I/O. Kept untouched.
   - *`r4d_emu`/`halo_emu` portability & `dashboard_page` drift:* Replaced `ushort4`/`__frsqrt_rn` with `uint2`/`rsqrtf`, guarded `r4d_plugin.h` under `RAD_EMU_BACKEND_HALO`, and synced `dashboard_page.h` + `tests/ARTIFACTS` (`da72e681`).
