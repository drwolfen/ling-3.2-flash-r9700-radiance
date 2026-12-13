# Pass 2 Retrospective — `ling-3.2-flash-r9700-radiance` `v2.1.0`

**Model:** `OpenUncensored/Ling-3.2-flash-Uncensored` (`ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad`, 286G)  
**Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, 31.86 GiB VRAM/card) + Dual Intel Xeon Platinum 8160 (`754 GiB` RAM, NUMA 0 pinned)

This retrospective reviews the mistakes and unverified assumptions from Pass 1 (`v2.0.0`), the profiling and sweep evidence gathered in Pass 2, and the fixes landed in `v2.1.0`.

---

## 1. Mistakes & Incorrect Assumptions in Pass 1 (`v2.0.0`)

### Mistake 1 — Unscaled FP8 E4M3 MLA KV Degraded Reasoning Quality
- **Assumption:** Unscaled `fp8_e4m3` (descaled at `1.0`) was sufficient for MLA latent+rope cache compression because needle-in-a-haystack (`NIAH`) retrieval passed `100%` up to `130,088` tokens (`bench_v200_rc1.json`).
- **What actually failed:** On `scripts/bench_verbosity_iq.py`, both `fp8 low` (`3900` tok) and `fp8 med` (`5263` tok) scored `9/10` because `linux_cmd` hallucinated a fake `<tool_call>` block / looped `3500+` reasoning tokens. A/B isolation across the `bf16` and `iq8rkda` `.rad` containers proved the failure followed `fp8` KV (`bf16` KV scored `10/10`). E4M3 allocates 4 exponent bits and only **3 mantissa bits**, losing critical precision on subtle instruction-following and rotated key dimensions even though exact needle tokens still matched.
- **Pass 2 Fix (`v2.1.0`):** Implemented **per-row two-half scaled `int8` (`i8`) MLA KV** across `libr4d/r4d_mla.hip`, `libr4d/r4d_plugin.h`, `libr4d/r4d_rows.cpp`, `libr4d/r4d_shapes.cpp`, `kernelcommon/rad_gpu_shapes.h`, `libref/ref_mla.cpp`, `libref/ref_shapes.cpp`, and `arch/bailing_hybrid/bailing_hybrid.cpp`.
  - Layout matches `libgeneric/gen_model_kv_rope.hip` (`gen_rad_kv_store_i8`, `head_dim=288`): bytes `[0..287]` use `_Float16 ks` at `+576` (`18` warp lanes x `16` or `36` 8-elem WMMA tiles — exact boundary!), bytes `[288..575]` (`latent[288..511]` + `rope[512..575]`) use `_Float16 vs` at `+578` (`580` bytes/token row).
  - **Result:** Reclaimed the same KV VRAM (`6.13 -> 3.34 GiB/card`, expanding resident experts from `7.72 -> 10.45 GiB/card` / `2007 -> 2768` slab slots) while restoring **`10/10` on `bench_verbosity_iq.py`** (including `linux_cmd` PASS in `878` tokens), **`100%` NIAH through `130.1K`**, and **`7/13` on Terminal-Bench Core (`ling32_tb13_v210`)**.

### Mistake 2 — Scalar Byte Loop in `attend_paged_tile<false, int8_t>` Stalled Long Context Prefill
- **Assumption:** Falling back to the scalar element loop (`WIDE = false`) for `580`-byte `i8` rows (which are 4-byte aligned, not 8-byte aligned) would only add minor prefill overhead.
- **What actually happened:** On initial `v2.1.0` live testing (`bench_v210.json`), `130,088`-token cold prefill dropped to `388.6 tok/s` (`334.74s` TTFT) and emitted `E device: nothing has advanced in the 5 s` stall diagnostics inside `attend_paged_tile<false, int8_t>`, because each thread executed `72` scalar byte loads and `72` scalar `f32_to_bf16` conversions per 16-token chunk.
- **Pass 2 Fix:** Added a 4-byte-aligned coalesced `uint32_t` fast path (`!((uintptr_t)kv & 3u) && !(m.kp & 3) && !(m.kt & 3)`, always satisfied by pitch `580`) with `bf16x2_rne` packing (`18` 32-bit loads per thread instead of `72` byte loads).
- **Result (`bench_v210_longctx.json`):** `130,088`-token cold prefill jumped **`+49%`** (`388.6 -> 579.5 tok/s`, TTFT `334.74s -> 224.47s`), `130.1K` decode jumped **`+75%`** (`0.75 -> 1.31 tok/s`), `100%` cold & warm NIAH maintained, and stall warnings dropped cleanly (`1` transient >5s notice vs `<< 60s` stuck limit).

### Mistake 3 — Missing R9700 Runtime ENVs in Container `Dockerfile`
- **Discovery during Wave 2 Step 1:** Launching `ling-3.2-flash-r9700-radiance:v2.0.0` directly via `docker run` without the systemd wrapper's four extra ENVs produced `W preflight: gfx12xx device active with GPU_MAX_HW_QUEUES=unset`, stretched container boot to `327.0s`, and regressed warm decode from `10.36` to `8.98 tok/s`.
- **Pass 2 Fix (`Dockerfile`):** Baked `GPU_MAX_HW_QUEUES=1`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, and `RADIANCE_KFD_PREFLIGHT=1` directly into the `FROM scratch` `ENV` block so bare `docker run` matches systemd performance out of the box.

### Mistake 4 — Empirical Rejections Confirmed in Pass 1 & Pass 2
- **`RADIANCE_MOE_NT_LOAD=1`:** Halved `c=1` decode (`5.59` vs `10.69 tok/s`) because repeated active/draft tokens hit R9700 L2 / Infinity Cache across adjacent speculative steps.
- **`max-num-batched-tokens: 4096`:** Reduced `34K` prefill by `40%` (`354.1` vs `590.8 tok/s`). Kept `8192`.
- **`num-speculative-tokens: 4 / 5` (Pass 2 sweep):** Both degraded median `c=1` decode vs depth `3` (`9.42 tok/s` at depth `4`, `9.66 tok/s` at depth `5` vs `10.36 tok/s` at depth `3` on `bf16` KV) because extra serial MTP passes and larger verify batches outweighed incremental acceptance. Kept `num-speculative-tokens: 3`.

---

## 2. Decode Profiling Findings (`--profile-ops`, `v2.0.0`)

Captured over `128` decode tokens (`RADIANCE_PROFILE_EVERY=20`) with `profile-ops: true`:

| Op | Calls | Total ms | Share | Takeaway |
|---|---:|---:|---:|---|
| `moe_gemm_q` | 8,798 | 382,532.58 | **89.91%** | Dominated by PCIe host-backed expert slab fetches; expanding VRAM expert slab via `i8` KV is highest-leverage win |
| `gemm_nt_q` | 27,882 | 15,645.06 | 3.68% | Already IQ8R/i8a8h |
| `kda_update` | 3,906 | 6,868.19 | 1.61% | 63 linear KDA layers |
| `all_reduce` | 9,539 | 5,154.90 | 1.21% | P2P TP2 all-reduce |
| `logits_gemm` | 245 | 2,095.70 | **0.49%** | Below 5% threshold; skipped risky `lm_head` quantization |
| `mla_attn_paged` | 741 | 210.93 | 0.05% | Negligible decode cost |

Because `moe_gemm_q` accounted for `89.91%` of cumulative op time while `logits_gemm` was `0.49%`, reclaiming `+2.73 GiB/card` (`+761` expert slab slots) via `i8` MLA KV yielded faster real-world multi-turn TB13 decode (`11.4–12.6 tok/s` up to `14.2K` context) and `+63%` faster mid-context prefill (`968.8 tok/s` at `33.9K` tokens).
