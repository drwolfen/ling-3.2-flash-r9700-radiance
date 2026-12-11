# Related Inference Engines Audit for `ling32-radiance` (`bailing_moe_v3_vl` on Dual R9700 `gfx1201`)

Target baseline: **Dual AMD Radeon AI PRO R9700 (`gfx1201`, 2x 32 GiB VRAM = 64 GiB aggregate)** + **2x Intel Xeon Platinum 8160 (AVX-512 VNNI)** + **754 GiB RAM**, running **`ling32-radiance`** (`HEAD` = `4c451940` on `feat/v1.0.0-ling32-flash`, forked from `StillDeadcode/radiance` `v2.6.0` / `9daa52a9` with `r9700-v3.0.0` Rust host rewrite and `gfx1201` optimizations).

---

## 0. Current `ling32-radiance` Baseline & Gaps for `bailing_moe_v3_vl` (`Ling-3.2-flash`)

While `HEAD` already includes the `v3.0.0` Rust rewrite (15 crates under `crates/`) and RDNA4 `gfx1201` tuning (`RADIANCE_MOE_NT_LOAD=0`, `RADIANCE_LOGITS_NT_LOAD=0`, `RADIANCE_GDN_RU_NT_MB=16`, `dmt=4` 64-row MoE tile, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, `RADIANCE_KFD_PREFLIGHT=1`), **`arch/bailing_hybrid/bailing_hybrid.cpp` is still at upstream `v2.6.0`** and has four hard blockers for serving `Ling-3.2-flash` (`BailingMoeV3VLForConditionalGeneration`):

1. **Text-only graph**: `bailing_hybrid.cpp:1309` rejects `batch->enc` (`"bailing_hybrid serves text"`). No ViT vision encoder (`Qwen3VLMoeVisionConfig` + `merger.norm` + `linear_proj` MLP) is wired.
2. **No M-RoPE / negative media coordinates**: `LingMla::declare` (`bailing_hybrid.cpp:330-332`) uses 1D `"gptj"` RoPE only (enforcing `rope_interleave != 0` at line 705).
3. **YaRN / `rope_scaling` refused**: `read_shape` (`bailing_hybrid.cpp:719-720`) explicitly rejects any `rope_scaling.type` or `rope_scaling.rope_type`.
4. **64 GiB aggregate VRAM vs model footprint**: `Ling-3.2-flash` (72 layers, 512 routed experts, ~575 GB FP8) exceeds 64 GiB VRAM at higher bitwidths and relies heavily on `expert_tiered` + `cputail` (or mixed-rate quant recipes) and elastic KV lending.

---

## 1. Upstream `StillDeadcode/radiance` (`v2.6.0..upstream/main`: `v2.7.0`, `v2.8.0`, `v2.9.0`)

`git log v2.6.0..upstream/main` comprises three squashed release commits (`d6be929d` `v2.7.0`, `ac71a053` `v2.8.0`, `acd90986` `v2.9.0`) that are **unmerged** in `ling32-radiance`.

### 1.1 `arch/bailing_hybrid` & `arch/common`

| Area | Upstream Reference | What Changed | Compatibility with Dual R9700 `ling32-radiance` |
|---|---|---|---|
| **MLA prefill sizing probe & persistent expert counts** | `ac71a053` (`v2.8.0`), `arch/bailing_hybrid/bailing_hybrid.cpp:242,388-395,846,1151-1154,1223-1227` (also archived in `docs/ling32-spec/upstream_bailing_hybrid_2.9.0.cpp`) | Adds `decomp_max_tok` to `LingMla::declare` so `shape_probe` checks `real_tok` from `g_model[slot].g.max_tok` instead of probe's `max_tok`; marks `mw.ecnt` (`expert_counts`) with `RAD_BUF_PERSIST`. | **Direct drop-in.** Fixes mis-sized `prefill_decomp` buffers during sizing probes and protects `expert_counts` from buffer aliasing. |
| **Multi-rate MoE cohorts** | `acd90986` (`v2.9.0`), `arch/common/rad_block_moe_q.h:662-730` | Adds `MoeQ::Cohort` (`kMaxCohorts = 8`), `rate_groups()`, `cohort_of()`, `efmt_of()` so a single MoE layer can serve mixed quantization bitwidths/formats across contiguous expert label runs. | **High value, compatible.** Enables hybrid bitwidth recipes (e.g., hot experts in IQ8R/IQ4, cold experts in IQ2/IQ3) to squeeze `Ling-3.2-flash` into 2x 32 GiB R9700 + host RAM. |
| **DFlash2 & `gemm_nt_q_multi` / conv fusion** | `d6be929d`–`acd90986`, `arch/common/rad_block_dflash2.h:290-350,670-1050` | Adds `RAD_OP_OPT` probes for `rmsnorm_had_quant_i8g`, `gemm_nt_q_multi` (fuses Q/K/V or K/V `i8a8h` at `M <= 16`), `dflash_conv_had_quant_i8g`, `dflash_conv_add_rmsnorm`. | **Optional / reference.** Useful if adding a DFlash2 drafter or adapting `gemm_nt_q_multi` for `LingMla` / `LingKda` `i8a8h` decode projections. |
| **Note on `rad_block_hc.h` / `rad_block_readout.h`** | `d6be929d`–`acd90986`, `arch/common/rad_block_hc.h`, `rad_block_readout.h` | `rad_block_mtp_hc.h` and `rad_qsa.h` were refactored/removed in `v2.8.0`; `rad_block_readout.h` added. | **No impact on `bailing_hybrid`** (Ling-3.2 uses single residual stream + `GlmMtp`, not HC/QSA). |

### 1.2 `libr4d` & `libquant`

| Area | Upstream Reference | What Changed | Compatibility with Dual R9700 `ling32-radiance` |
|---|---|---|---|
| **Decompressed MLA `gfx12` BF16 WMMA expansion** | `acd90986` (`v2.9.0`), `libr4d/r4d_mla.hip:670-1180` | Rewrites `expand_kv` + `expand_fill` and `expand_rows_kv` + `expand_rows_fill` into single-launch `expand_kv_wmma` and `expand_rows_wmma` using 256-thread (8-wave32) `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` (`MB=4` / 64-row tile when aligned and `rows >= 48`, XOR-swizzled LDS X staging, fused RoPE copy + zero-pad). | **Directly targets `gfx1201` & `LingMla` prefill.** Eliminates two-kernel expand+fill overhead on `mla_expand_rows` and `mla_expand_paged` during prefill (`M >= 64`). |
| **Fused MLA KV projection & gated expand** | `ac71a053`–`acd90986`, `libr4d/r4d_mla_kv_bf16.hip`, `libr4d/r4d_mla_sink.hip` | Adds `mla_project_kv`, `mla_expand_gate`, `mla_expand_gate_had_quant_i8g`, and `mla_kv_split` (LDS-staged `gfx12` WMMA). | **High value for `bailing_hybrid`.** `mla_expand_gate_had_quant_i8g` can fuse `kv_b` value expansion + head-wise sigmoid gate + `had_quant_act_i8g` on IQ8R trunks (currently 2–3 separate ops in `LingMla`). |
| **`IQR` MoE prefix-cache bit-exactness** | `acd90986` (`v2.9.0`), `libr4d/r4d_moe_iqr.hip:361-375,622-670` | Forces tile path (`dot = !MAP && nrows <= kDotRows`) across all prefill run-map entries and removes `dr`/`dr2` special remainder splits in `moe_iqr_packmap_kernel` so packed-map and run-map outputs match bit-for-bit regardless of batch co-routing. | **Critical for prefix caching.** Must port if serving Ling-3.2 with `IQR` experts + `--prefix-cache-mib`. |
| **MoE cohort offset guard** | `acd90986`, `libr4d/r4d_moe.hip:1044-1051` | Adds `else if constexpr (!AL)` guard (`rs = max(off[0], r0)`) so trailing cohort calls skip rows already written by earlier cohorts. | **Required** if adopting `MoeQ::Cohort` mixed-rate experts. |
| **`ggml` IQ2 WMMA & pass-list optimization** | `acd90986`, `libr4d/r4d_ggml_wmma.hip:137-570` | Adds constexpr `gw_sign_word` (1 fewer constant load), `iq2w_moe_sa_kernel` (LDS pass list lowers VGPRs from 175 so 10 vs 8 waves/SIMD fit), `iq2w_moe_dx_kernel` (`9..14` 256-K blocks), and dropped/EP slot zeroing. | **Compatible.** Valuable if serving GGUF/IQ2-level quants of `Ling-3.2-flash`. |
| **ViT / bias GEMM epilogues** | `acd90986`, `libr4d/r4d_gemm_bf16_nt_m64.hip`, `r4d_vit_bf16.hip`, `r4d_bias_epi.h` | Adds `M64Bias` decode-height epilogue to `gemm_bf16_nt_m64` and extra activations (`lrelu`, `mish`, `sigmoid`, `lrelu001`) to `vit_gemm_kernel`. | **Compatible.** Supports Ling-3.2-VL vision tower (`Qwen3VL`-style ViT + GELU `linear_proj`). |
| **ROCm 7 `libquant` deadlock & tail-block fixes** | `d6be929d`–`acd90986`, `libquant/lq_ggml_gpu.hip:490-570`, `lq_awq.cpp`, `lq_common.h`, `lq_gptq.cpp` | Serializes `hipSetDevice`/`hipStreamCreate`/submit with `hip_submit_mu` (avoiding ROCm lazy-load lock-order deadlock across cards); adds `round_nz` non-zero scale clamp; fixes `K % 128 != 0` in `gptq_tcq_colf`. | **Compatible.** Important for multi-GPU offline `.rad` conversion/quantization on Dual R9700. |

### 1.3 `core/` (`place`, `mem`, `kvstream`, `runtime`, `device`, `mm`) & `tools/`

> **Rust Rewrite Reconciliation Note:** `ling32-radiance` `HEAD` (`v3.0.0`) rewrote `core/place/heat.cpp`, `core/mem/vram_budget.cpp`, `core/mem/parcel.cpp`, `core/mem/prefix.cpp`, `core/mem/prefix_file.cpp`, `core/mm/imaging.cpp`, and `core/mm/resample.cpp` into Rust crates (`crates/rad-place`, `crates/rad-mem`, `crates/rad-mm`, etc.). Upstream C++ fixes in those files **cannot be cherry-picked directly** and must be ported into the corresponding Rust modules.

| Area | Upstream Reference | What Changed | Compatibility & Action |
|---|---|---|---|
| **Mover DMA queue & single compute stream** | `d6be929d`–`acd90986`, `core/place/mover.cpp:516-556,718-785` | When `rad_xp_supported(device)` is true (R9700), `Mover::bind_compute_stream` drops the second compute queue, shares `compute_`, sends stage/swap copies over `dma_copy` (`mover_dma_`), keeps a dedicated `stage_stream_` for bulk prefill/file staging, and adds `wb_` system-scope L2 flush event + `RAD_EVENT_ACQUIRE_SYSTEM`. Eliminates CP-pipe barrier stalls that cause reload-dependent decode drops. | **Very high value on Dual R9700.** Directly addresses reload-dependent slowdowns under `expert_tiered`. |
| **Heat engine floor & busy-count fix** | `d6be929d`–`acd90986`, `core/place/heat.cpp:59-61,291-325,589-645` | Tracks `cls_layer_busy_res_` and adds `find_next_cold` fallback in `HeatEngine::step` when `layer_floor_frac` skips cold units in top-k list (prevents swap starvation). | **Port logic to `crates/rad-place`**. Essential if `Ling-3.2-flash` runs in `expert_tiered`. |
| **KV tiering / checkpoint store deadlock & race fixes** | `d6be929d`–`acd90986`, `core/mem/kvtier.cpp:344-490`, `core/mem/ckpt_store.cpp:120-435`, `core/kvstream/stage.cpp:68-150` | Fixes `IdleTiers::plan_writeback` `wb_stuck_` / `saw_pinned` livelock when prefix-cache saves pin host slots; fixes `CheckpointStore` `save_building` doom race and duplicate event leaks; moves `kvstream/stage.cpp` state from `thread_local` to `Ctx*`-keyed `g_stages` for safe cross-thread shutdown. | **Direct C++ port** (`kvtier.cpp`, `ckpt_store.cpp`, `kvstream/stage.cpp` remain C++ in `HEAD`). |
| **AVX-512 VNNI `cputail` overflow fix & multi-rank watchdog** | `d6be929d`–`acd90986`, `core/runtime/cputail_state.h:58-133`, `core/runtime/cputail.cpp` | Replaces `uint8_t a_abs` + `a_neg` with signed `int8_t a_q` + per-lane `a_bias` (`128*sum(a)`) so `w ^ 0x80` unsigned-biased VNNI never overflows `int8_t(-128)`; adds shared `group_dead` across TP ranks, `ct_stop_workers`, `ct_worker_cpu`, and dynamic `wall_khz` watchdog. | **High value for Dual Xeon 8160 + TP2.** Prevents VNNI saturation/precision bugs and clean TP2 watchdog behavior. |
| **AQL per-engine stall tracking & unbarred cap** | `acd90986` (`v2.9.0`), `core/device/aql.cpp:249-1190` | Per-engine `Stall` (`owner_progress`), `n_cu` query, `in_spare`/`drain_refs` stream drain guards, `kChainUnbarredMax`, `link_hold` tracking. | **Compatible, safe robustness upgrade.** |
| **Multimodal (`mm`) processor config** | `ac71a053`–`acd90986`, `core/mm/processor.cpp`, `core/mm/media.cpp` | Adds `hy_from_meta` video/image metadata parsing (`spatial_merge_size`, `video_frame_max_pixels`, `min_frames`/`max_frames`, `mp4`/`aac`). | **Template for `bailing_moe_v3_vl`.** Provides the exact config/media scaffolding pattern needed to load `Ling-3.2-flash` VL processor metadata. |
| **Elastic KV warning** | `ac71a053`, `core/engine_kv.cpp` | Logs explicit warning when `!r->pools.kv().elastic()` (KV lending disabled). | **Compatible.** Useful diagnostic on Dual R9700. |
| **`tools/` (`rad_convert.cpp`, `rad_info.cpp`)** | `d6be929d`–`acd90986`, `tools/rad_convert.cpp`, `tools/rad_info.cpp:243-280` | Adds mixed-rate expert directory support (`g->uniform()`, `g->expert_unit`) and `--plugins` option printing. | **Required** if adopting mixed-rate `MoeQ::Cohort` containers. |

---

## 2. `ggml-org/llama.cpp` (Local `/home/ydj/llama.cpp` & Upstream GitHub)

### 2.1 `bailingmoe3` Architecture & Graph Optimizations
- **Local `/home/ydj/llama.cpp` commits**:
  - `373336672` (`#26608`): `src/models/bailingmoe3.cpp`, `conversion/bailingmoe3.py` — full `BailingMoeV3ForCausalLM` graph (KDA + MLA + Q-LoRA + group-limited sigmoid MoE + shared expert + trained SwiGLU clamps + NextN/MTP).
  - `2115b73d8` (`#27508`): DSpark support for `bailingmoe3`.
  - `f830688e9` (`#29151`): `tools/mtmd/models/ling3vl.cpp` + `conversion/bailingmoe3.py:198-303` — `BailingMoeV3VLForConditionalGeneration` vision tower (`Qwen3VLMoeVisionModel` base with `disable_merger_proj=True`, `merger.norm` LayerNorm before 2x2 merge, top-level `linear_proj.0`/`linear_proj.2` GELU MLP, `mrope_section` `[t, h, w]`).
- **PR `#33081` (`bailingmoe3 : fuse ssm_conv + silu and remove redundant copies`)**:
  - Moves `ggml_silu` before `ggml_reshape_2d` on `ggml_ssm_conv` (54 fused `SSM_CONV_SILU` ops/tok) and eliminates 42 redundant `ggml_cont` calls (`+1.73%` to `+2.68%` `tg64`).
  - **Radiance compatibility**: `arch/common/rad_block_glm_kda.h:2-3,76-82` (`KdaState`) **already fuses** causal depthwise conv1d + SiLU in `ple_conv`, and `bailing_hybrid.cpp` does not emit redundant contiguous copies around `KdaState`. **Already matched.**

### 2.2 `#33079` & `#33360`: `BailingMoE3` VL RoPE Interleave Bug (CRITICAL)
- **Issue `#33079` (open)** & **PR `#33360` (open)**:
  - `modeling_bailing_moe_v3_vl.py:1042` uses `rope_interleave=True` (adjacent pairs `(2i, 2i+1)`). When `llama.cpp` enabled `use_mrope()` for `LLM_ARCH_BAILINGMOE3`, `LLAMA_ROPE_TYPE_MROPE` rotated half-split NeoX pairs `(i, i + n_rot/2)`, causing **repetition loops at 5K–15K context** (`pos=0` exact, error grows with distance).
  - PR `#33360` permutes `q_proj`, `q_b_proj`, and `kv_a_proj_with_mqa` trailing `qk_rope_head_dim` weights to NeoX at GGUF conversion time for text tokens, while noting that image/video `apply_video_rope` (`modeling_bailing_moe_v3_vl.py:257`) interleaves `[T, H, W]` frequency pairs rather than contiguous sections.
- **Compatibility with `ling32-radiance`**:
  - **Crucial advantage:** `bailing_hybrid.cpp:330-332` currently uses `"gptj"` mode (`(2i, 2i+1)` interleaved pairs), which **already matches** `rope_interleave=True` for 1D text!
  - **Trap to avoid:** When implementing 3D M-RoPE for `bailing_moe_v3_vl` in `libr4d/r4d_rope.h` / `r4d_qk_norm_rope_gate.hip`, **do not** reuse Qwen-VL NeoX M-RoPE without either (a) implementing an interleaved (`gptj`-pair) M-RoPE variant with `apply_video_rope` section interleaving, or (b) permuting MLA Q/K weights to NeoX at `.rad` conversion and matching `apply_video_rope` section layout.

### 2.3 `--moe-cache-mib` (`#29887` / `#30966` / `#30112`) & `#29949` (GPU-Resident LRU MoE Cache)
- **`#29887` (`d6cf9acb`), `#30112` (`c811cb8f`), `#30966` (`e95426f1`)**:
  - Adds host-managed `llama_moe_cache` (`--moe-cache-mib N`, multi-GPU support, CPU execution of missed experts via `--moe-cache-cpu-share` + `scripts/moe-cache-tune.py`). Up to `1.85x` decode speedup on 2x RTX 4090 (layer split) on Qwen3.8-Flash-Next.
- **`#29949` (`c81901a57`, `ggml+llama : GPU-resident MoE expert LRU cache (HIP/CUDA)`)**:
  - Adds `ggml_lru_decide` (`k_lru_decide`) and `ggml_lru_fill` (`k_lru_fill`) inside the compute graph (`--moe-lru-slots N`), avoiding per-step host/GPU sync and expert-ID readbacks (measured `9.7 -> 37-50 tok/s` on 24 GB RX 7900 XTX, HIP + CUDA, compatible with MTP + dual-GPU).
- **Compatibility with `ling32-radiance`**:
  - Radiance's `expert_tiered` (`core/place/`, `core/runtime/tierexec.cpp`, `core/runtime/cputail.cpp`) is **architecturally ahead** of `--moe-cache-mib`: it already performs GPU-side routing, async slab swapping, elastic KV lending, and AVX-512 VNNI CPU-tail execution.
  - However, `#30966`'s `moe-cache-tune.py` empirical calibration of CPU-tail vs GPU-pool split and `#29949`'s strictly zero-readback GPU LRU slot update (`ggml_lru_decide` / `k_lru_fill`) are valuable checks against `ling32-radiance`'s `tierexec` / `cputail` path when running `Ling-3.2-flash` spilled across 64 GiB VRAM + 754 GiB RAM.

### 2.4 `#33745` (`2a35d5fce`, Fused MoE Expert Kernels)
- Fuses `(1) gate+up + GLU` and `(2) down + weighted sum` (+ scale/bias) for MoE token gen (`+5.6%` geomean across 8 MoE models in Vulkan).
- **Compatibility with `ling32-radiance`**:
  - On `Ling-3.2-flash` (72 layers, `top_k=8`), launch overhead is high. In `arch/common/rad_block_moe_q.h`, `MoeQ` still issues separate activation/clamping launches when `swiglu_limit > 0` unless `swiglu_quant = 1` is enabled (and `bailing_hybrid.cpp` leaves `swiglu_quant = 0`, adding 1 extra launch per layer on clamped layers per `bailing_hybrid.cpp:45-46`). Enabling `swiglu_quant` for clamped layers and evaluating decode-only (`M <= 8`) `gate+up+SwiGLU` / `down+gather` fusion in `libr4d/r4d_moe.hip` / `r4d_moe_iqr.hip` directly targets 72-layer decode latency.

---

## 3. `Niko1221/Strata` (AMD HIP RDNA4 `gfx1201` & `engine/src/ling32/`)

`Niko1221/Strata` includes a dedicated `engine/src/ling32/` backend alongside `q4lite`, with extensive empirical `gfx1201` (R9700 / RX 9070 XT) measurements.

| Optimization / Finding | Strata Reference | Details | Compatibility with Dual R9700 `ling32-radiance` |
|---|---|---|---|
| **FP16/WMMA prefill & `gfx12` chunk ceiling `32768`** | `engine/src/ling32/ling32_wmma2.inc`, `ling32_kernels.cu:527-531`, `include/strata/core/gfx12_chunk.hpp`, `gfx12_extra.hpp`, `gfx12_platform_defaults.hpp` | `ling32_wmma2.inc` decodes quantized weights in registers and splits FP32 activations into `hi/(mid)/lo` FP16 64-groups feeding `wmma 16x16x16` (no LDS/barriers, 32 rows x 64 tokens/wave). `gfx12_chunk.hpp` raises `gfx12` prefill chunk ceiling from `16384` to `32768` (`+12.1%` at 20K, `+26%` on UD-Q4_K_XL) and halves the RAM-loan estimate (`extra_mib / 2`) for mmap'd experts. | **Mixed.** Radiance `libr4d` already has native `gfx12` BF16/INT8 WMMA (`r4d_gemm_bf16_nt_m64.hip`, `r4d_gemm_iqr.hip`, `dmt=4`), so `ling32_wmma2.inc` isn't needed directly. However, `bailing_hybrid.cpp:238` caps decompressed MLA prefill at `kScratchRows = 8192`; testing a `16384`–`32768` chunk ceiling on `gfx1201` (bounded by scratch VRAM) is a clear prefill win. |
| **Expanded-form FP16 WMMA MLA prefill (`mla_exph_prefill`)** | `engine/src/ling32/ling32_mla_exp_hip.cu`, `ling32_engine.cu:590-603,854-856` | Pre-converts BF16 `wk_b`/`wv_b` to `fp16 * 256` and runs slab-by-slab `16x16x16` `f16` WMMA expansion + transposed-V attention (`[H][S][192]` K, `[H][128][S]` V), cutting FLOPs from `2*(576+512)` to `2*(192+128)` per `(q, k, head)` — including the MTP layer (`il <= c.n_layers`). | **Converges with Radiance `v2.9.0` `r4d_mla.hip` (`expand_kv_wmma` / `expand_rows_wmma`).** Porting `v2.9.0` `r4d_mla.hip` gives `ling32-radiance` this exact speedup natively in BF16 without `wk_b`/`wv_b` FP16 weight duplication. |
| **KDA fused decode vs chunk-parallel prefill & state snapshots** | `engine/src/ling32/ling32_engine.cu:99,178,814-839` | Splits KDA into `kda_step_fused` (decode/verify `N <= kda_seq_max_n`, fusing conv + beta + state update + norm/gate) and `kda_prep` + `kda_step(..., kda_chunked=true, kscr)` for prefill; keeps per-token `snapS`/`snapH` snapshots for speculative rollback. | **Already matched** by `KdaState` (`arch/common/rad_block_glm_kda.h`), though `bailing_hybrid.cpp:915` caps verify at `max_spec <= 31`. |
| **Draft / lookahead side stream vs dual-stream `hipGraph` on R9700** | `ling32_engine.cu:46-57,129-138`; `badbb4de` (`engine/src/q4lite/q4_engine.cu:1337`) | On HIP, running the lookahead predictor on a second stream with cross-stream events cost **+11 ms/token**, so `la_inline()` defaults to `true` (compute stream writing device-visible `hp_dev`). Conversely, on **R9700 ROCm 7.10 (`gfx1201`)**, `badbb4de` found **dual-stream `hipGraph`** overlapping the shared expert (`fork/join` events) was **`+7.5%` faster (`82.6 vs 76.9 tok/s`)** than single-stream `hipGraph`. | **Actionable caution for R9700.** Never offload small host/lookahead tasks to a secondary compute stream with polling events (aligns with `v2.9.0` `mover.cpp` dropping the second compute stream in favor of `dma_copy`). Only overlap *heavy GPU branches* (e.g. shared expert vs routed MoE in `MoeQ` on `Ling-3.2-flash`) if proven beneficial on ROCm 10.1. |
| **HIP R9700 elastic KV `pool_grow` page-fault fix (`5173db09`)** | `5173db09` (`engine/src/core/layer.cpp:668-719`) | On R9700 (`gfx1201`), zeroing an elastic KV chunk right after `hipMemMap` before mapping the adjacent array chunk caused `amdgpu` shader-write page faults in ~50% of starts (18/18 traced). **Fix:** map ALL arrays' chunks of a pool before zeroing any of them. | **High-priority safety audit.** Verify `core/mem/pools.cpp` (`init_elastic`) and `core/device/paging.cpp` in `ling32-radiance` map all chunks before zeroing. |
| **Lend coverage, mid-coverage HIP `adapt` regression, & prefill yield** | `ling32_tier_store.cu:1102-1166`; `adapt_coverage_rules.hpp`; `89fb25d6` (`prefill_yield.hpp`) | `ExpertStore::release_bytes` / `grow_bytes` dynamically lends/reclaims tail chunks of small dynamic expert slots (keeping `>= 32` slots) for KV/scratch growth. `adapt_coverage_rules.hpp` documents that aggressive mid-coverage (`15%..65%` VRAM) adaptation regressed **10 of 13 HIP cells (`-0.2%` to `-7.8%`)**, so HIP keeps conservative `4 / 96 / 0.70`. `89fb25d6` adds `STRATA_PREFILL_YIELD_TOKENS` sub-chunk yield to prevent decode starvation. | **High value for `Ling-3.2-flash` (`expert_tiered`).** If `Ling-3.2-flash` sits in mid-coverage (`15%–65%`) across Dual R9700 VRAM, keep conservative swap cadence (`crates/rad-place` / `HeatEngine`) and validate KV lend floor + sub-chunk decode interleaving (`kv_init` / `release_bytes`). |

---

## 4. `millaguie/radiance-hy4flash` and `sgl-project/sglang`

### 4.1 `millaguie/radiance-hy4flash` (`d0c91dd2` & `docs/DESIGN.md`)
- **Wide MLA projection (`mla_proj2_k`) & 2048-row piece cap**: Switched `hy4_mla_project` to a row-major Direct-B `f16` WMMA grid and splits `mla_project` into 2048-row pieces when `T > 2048` (`d0c91dd2`).
- **Chained plugin launches (`rad_kernel_chain = 2`)**: Uses `r4d_chain.h` (`r4dchain`/`Unchained` template variants) across ~400 launches/step, removing inter-kernel barrier stalls and eliminating the need for `RADIANCE_AQL_CHAIN_FENCE=1` under 8-client load.
- **65,536 expert-slot row cap (`pass_cap`)**: `arch/hyv4flash/hyv4flash.cpp:2038-2049` caps a routed pass at `65536 / top_k` tokens because an 8192-token (`131,072` slot-row) pass hung in `libr4d`'s chained `moe_down_dec_kernel`.
- **Compatibility**: On `Ling-3.2-flash` (`top_k = 8`), `65536 / 8 = 8192` tokens per routed pass matches `LingMla::kScratchRows = 8192` — **do not** raise routed `MoeQ` pass size above `8192` tokens (`65536` slot rows) without testing `moe_down_dec_kernel` against hangs.

### 4.2 `sgl-project/sglang` (`Ling-3.2-flash` cookbook `4c7038ea`, Ling-3.2 VLM `3051a62e`, `ling3` parser `d89ff3cc`, `7df0542f`)
- **Model spec (`docs/cookbook/autoregressive/InclusionAI/Ling-3.2-flash.mdx`, `python/sglang/srt/configs/bailing_hybrid.py`)**:
  - **72 layers** (`KDA + MLA` hybrid via `layer_group_size`), **512 routed experts + 1 shared expert**, **1 native MTP layer** (plus optional 3-layer BF16 `Ling-3.2-flash-dspark` draft), FP8 E4M3 128x128 weights (~575 GB), **27-layer BF16 vision encoder** (`patch_size=16`, `2x2` spatial merge, `disable_merger_proj=True`, `merger.norm` LayerNorm + `linear_proj` MLP), native context **262,144** (`rope_theta=600000.0`, `rope_interleave=True`, `mrope_section=[8, 12, 12]` or `[12, 10, 10]`, `video_rope=True`).
  - Defaults: `temperature=1.0`, `top_p=0.95`, `top_k=20`, thinking ON by default.
- **YaRN (512K / 1M) + M-RoPE implementation (`3051a62e`, `bailing_mrope.py`, `bailing_moe_v3.py`)**:
  - **Negative centered coordinates**: For `video_rope=True`, `BailingMRotaryEmbedding` anchors the cos/sin table at `position_start = -max_position_embeddings` and allocates `cache_length = max_position_embeddings + max(max_position_embeddings, ceil(orig_max_pos * scaling_factor))` so negative centered H/W vision positions stay valid even when YaRN extends text positions to 512K–1M.
  - **YaRN scaling + `mscale`**: Applies `yarn_get_mscale_simple(scaling_factor) * attn_factor` (`0.1 * ln(scale) + 1.0`, or `mscale_all_dim` per `modeling_bailing_moe_v3_vl.py:1004-1008`) and `yarn_find_correction_range` / `yarn_linear_ramp_mask` only to the non-negative/YaRN frequency blend; `isolate_bailing_video_rope` strips YaRN keys if `rope_type == "default"`.
  - **MTP `g_proj` TP constraint (`3051a62e`)**: `quantize_output_gate=True` forces `ReplicatedLinear` on the 32-head MTP `g_proj` because 32 rows cannot be TP-sharded across 128-row FP8/group-128 scale blocks! (Must check `g_proj` quantization in `bailing_hybrid.cpp` under TP2 — keep `g_proj` BF16 as `bailing_hybrid.cpp:44` already notes, or replicate).
  - **No fused 1D MLA RoPE (`_fuse_rope_for_trtllm_mla = False`)**: Fused 1D RoPE kernels cannot handle 3D `mrope_section` or negative centered origins.
- **`ling3` streaming parser (`d89ff3cc`, `python/sglang/srt/function_call/ling3_detector.py`)**:
  - Preserves wire order of text and `<tool_call>name\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` (plus zero-arg `<tool_call>name</tool_call>`), buffers `_pending_whitespace` so framing newlines before `<tool_call>` never leak into `normal_text`, strips `eot_token`, and handles partial opener prefixes cleanly at EOF (`finish()`).
  - **Radiance check**: `core/text/chatfmt.cpp:260` already supports `<tool_call>NAME\n<arg_key>`; audit `crates/rad-text` / `core/text/chatparse.cpp` against `d89ff3cc` edge cases (trailing whitespace before `<tool_call>` and partial opener EOF).

---

## 5. Prioritized Recommendations for `ling32-radiance` (Dual R9700 `gfx1201`)

| Priority | Item | Source(s) | Effort | Impact & Rationale |
|---|---|---|---|---|
| **P0** | **Port `v2.8.0` `bailing_hybrid.cpp` fixes + `v2.9.0` `r4d_mla.hip` (`expand_kv_wmma` / `expand_rows_wmma`) + `r4d_moe_iqr.hip` prefix-cache exactness** | Upstream `ac71a053`, `acd90986` | Low–Med | Fixes `prefill_decomp` sizing-probe bug (`decomp_max_tok`), enables `RAD_BUF_PERSIST` on `ecnt`, upgrades MLA prefill expansion to native `gfx12` BF16 WMMA, and ensures bit-exact prefix caching with `IQR` experts. |
| **P0** | **Implement `bailing_moe_v3_vl` M-RoPE (interleaved `gptj` pairs + negative centered media coords) & YaRN scaling (`512K`/`1M`) in `bailing_hybrid` + `libr4d`** | `llama.cpp #33079`/`#33360`, `sglang 3051a62e`, `modeling_bailing_moe_v3_vl.py` | Med–High | Mandatory correctness & capability blocker: removes `no rope scaling` refusal (`bailing_hybrid.cpp:719`), preserves `rope_interleave=True` (`#33079` loop avoidance), and supports 3-axis `[t, h, w]` M-RoPE with centered media positions and YaRN `mscale`. |
| **P0** | **Audit HIP elastic KV `pool_grow` map-before-zero (`core/mem/pools.cpp` / `core/device/paging.cpp`)** | `Strata 5173db09` | Low | Prevents intermittent (~50% on R9700) `amdgpu` shader-write page faults when elastic KV + `expert_tiered` lend/regrow adjacent chunks. |
| **P1** | **Port `core/place/mover.cpp` `mover_dma_` (single compute stream + DMA copy queue) & `crates/rad-place` `heat.cpp` floor/busy fixes** | Upstream `v2.7.0`–`v2.9.0`, `Strata ling32_engine.cu` | Med | Eliminates CP-pipe secondary-stream barrier stalls on R9700 under `expert_tiered` reloads and prevents swap starvation (`find_next_cold`). |
| **P1** | **Port `core/mem/kvtier.cpp`, `ckpt_store.cpp`, `kvstream/stage.cpp`, & `core/runtime/cputail*` (signed VNNI + `group_dead`)** | Upstream `v2.7.0`–`v2.9.0` | Low–Med | Fixes prefix-save/tiering deadlocks (`wb_stuck_`), cross-thread `kvstream` shutdown races, and AVX-512 VNNI `int8_t(-128)` overflow on Dual Xeon 8160 CPU-tail. |
| **P1** | **Wire `Ling-3.2-flash` vision tower (`Qwen3VLMoeVisionConfig` + `merger.norm` + `linear_proj`) & `core/mm/processor.cpp` metadata** | `llama.cpp f830688e9` (`ling3vl.cpp`), `sglang 3051a62e`, Upstream `v2.9.0` | High | Unblocks multimodal (`bailing_moe_v3_vl`) serving; keep `RAD_BUF` / vision tower offloadable to host RAM (`--vision-tower-placement ram`) to preserve VRAM for experts & KV. |
| **P1** | **Enable mixed-rate `MoeQ::Cohort` (`rad_block_moe_q.h`) + `r4d_moe.hip` cohort guard + `tools/` support** | Upstream `acd90986` (`v2.9.0`) | Med | Allows `Ling-3.2-flash` (512 experts x 70 MoE layers) to keep hot experts in higher precision and cold experts at lower bitwidth inside 64 GiB Dual R9700 VRAM + host RAM. |
| **P2** | **Fused `mla_expand_gate_had_quant_i8g` (`r4d_mla_kv_bf16.hip`) + `swiglu_quant` / decode MoE fusion (`#33745` pattern)** | Upstream `acd90986`, `llama.cpp #33745`, `rad_block_moe_q.h` | Med | Cuts per-layer launch count across 72 layers (`bailing_hybrid.cpp:45` clamp+quant extra launch and MLA expand+gate+quant). |
| **P2** | **Tune `expert_tiered` / KV lending / prefill chunking for `gfx1201` (`adapt` conservative cadence, `pass_cap <= 65536` slot rows, `16K–32K` chunk ceiling, `prefill_yield`)** | `Strata adapt_coverage_rules.hpp`, `gfx12_chunk.hpp`, `89fb25d6`, `hy4flash d0c91dd2`, `llama.cpp #30966` | Low–Med | Avoids HIP mid-coverage swap thrash (`-0.2%` to `-7.8%` in Strata), avoids chained `moe_down_dec_kernel` hangs above 65,536 slot-rows, and prevents long prefill from starving decode. |
| **P3** | **Audit `ling3` streaming tool parser whitespace/EOF handling & benchmark dual-stream `hipGraph` for `shared_expert` overlap** | `sglang d89ff3cc`, `Strata badbb4de` | Low | Ensures clean `<tool_call>` streaming parity with `sglang` and tests whether `+7.5%` shared-expert `hipGraph` overlap holds on ROCm 10.1 (`gfx1201`). |
