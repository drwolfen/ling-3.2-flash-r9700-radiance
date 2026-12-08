# Peer Qwen4-35B-A3B Inference Engine Optimizations Audit

Target deployment baseline: **Dual AMD Radeon AI PRO R9700 (`gfx1201`, 2x 32 GiB VRAM, dual PCIe 3.0 x16 root ports) + 2x Intel Xeon Platinum 8160 (AVX-512) + 754 GiB system RAM**, running **`StillDeadcode/radiance`** (`v2.6.0`, `arch/qwen4exp_fp8`, `libr4d`, `libavx`).

On 2x R9700 (64 GiB aggregate VRAM), `Qwen4-35B-A3B` quantized at `IQ8R` (~35.5 GiB total across 64 GiB) or `IQR-V4` (~16.25 GiB routed experts + trunk + MTP/DFlash2) fits **entirely in VRAM** without expert spilling, leaving only the **PLE n-gram table** (~19.07 GiB E4M3 / 11.5–40.96 GiB depending on format) and ultra-long KV overflow (if any) on the host—where **754 GiB RAM** removes any need to stream PLE from NVMe.

---

## 1. Radiance Current Baseline (Already Implemented)

Before adopting peer optimizations, note what `StillDeadcode/radiance` already implements for `qwen4exp`:

- **HC write+read & width-2048 decode fusion (`libr4d/r4d_hc_bf16.hip`)**: `hc_read_fused_kernel` supports `n == 2048` (`PER = 8`) with fused `hc_write_read` (`WR = true`) for E4M3 HC weights up to `rows <= 8`, and two-launch forms G (`rows <= 8`) / S (`9..=16`) at `lr == 256` (`hc_read_g_down_kernel` / `hc_read_s_down_kernel`).
- **Router + scatter fusion (`libr4d/r4d_moe.hip`)**: `router_topk_scatter_kernel` fuses top-k selection and small-batch scatter in one 256-thread workgroup via LDS.
- **MTP hidden normalization (`arch/common/rad_block_mtp_hc.h`, `r4d_hc_bf16.hip`)**: Already normalizes over the flat `hc * n_embd` width (`flat = 1` in `mtp_prefill_scale_kernel`).
- **DFlash2 + coupled sampling (`arch/common/rad_block_dflash2.h`)**: Supports RadixArk DFlash2, `dflash_src` mixed-read capture, and `--draft-coupling` (`dflash_couple_propose`).
- **PLE host gather (`libavx/avx_ngram.cpp`, `core/runtime/rowprefetch.cpp`)**: Uses `io_uring` `O_DIRECT` + 80 MiB `RowCache` over mmap + `madvise(MADV_WILLNEED)` for disk mode, and `table_copy_make` for `ram` mode.
- **TP2 parity-alternating MoE & uneven GDN (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp`)**: Splits 5x 128-col expert blocks 3/2 alternating by expert parity to avoid all-to-all and load skew; CPU-tail (`core/runtime/cputail.h`, `RADIANCE_CPU_TAIL=1`) runs host-pooled `i8a8h` experts on AVX-512 VNNI concurrently with GPU VRAM experts.

---

## 2. `warpfront/hipfire` (`beta` Branch & Local `/home/ydj/.hipfire/src`)

### 2.1 Commits Audited

| Commit | Summary | Mechanism |
|---|---|---|
| `efe220ad` | Fuse 35B HC write, read norm, gate quarters & clear at hidden 2048 | Exports `hyper_norm_gate_k4_outputs_h2048_f32` (decode + 2..8-row verify, eliminating 160 launches/tok) and `hyper_write_norm_h2048_f32` (`HW_NPT=2048/256=8` cols/thread, folds write + next read norm + next k4 gate quarters + absorbed `zero_f32` clear) on exact `gfx1201`. Bit-identical to unfused chain. |
| `be61fb05` | Fuse 35B decode & verify BF16 round-trip producers | Eliminates 7 `bf16_round_trip_f32` launches/layer (**280 launches/tok**) on `gfx1201` via macro-gated `_bf16rt` twins: `moe_router_softmax_topk_k8_wave64_bf16rt`, `moe_router_softmax_topk_k8_wave_bf16rt`, `moe_route_scatter_k8_wave_bf16rt`, and `gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt`. |
| `c01ac9c0` | Fold verify window scatter into router launch | `moe_route_scatter_k8_wave` on `gfx1201` for `1..=8`-row verify windows: runs wave-per-row E256/top-8 router, `__syncthreads()`, then ordered single-workgroup scatter (ascending slot order per bucket, no atomic nondeterminism). Saves 40 launches/window; zero cross-workgroup state. |
| `4688a269` | Stream-order MTP decode-fill token upload | Replaces blocking null-stream `memcpy_htod_auto` in `Qwen4MtpGpu::append_rows` (`DecodeFill`) with `Gpu::htod_stream_ordered`. |
| `c6f3ee26` | Stream-order decode top-1 and draft readbacks | Replaces blocking `hip.memcpy_dtoh` + `take_device_wait_error` in `LocalLaneRank` (`verify_device`, `draft_step`) with `gpu.dtoh_stream_ordered`. **Root cause on RDNA4**: a blocking null-stream `memcpy_dtoh` parks a wait packet on the null-stream HW queue; AMD MES can time-slice that pipe against compute (~2x sticky slowdown). |
| `2bd04e77` | Lane-batched PLE wait (#1180) | Guards `GroupedDepthwiseOp::lane_states` via `ple_batch_inputs_ready` so lane-batched PLE conv/gate never runs before all lanes reach the PLE layer. |
| `24ae8c36` | Qwen4-35B-A3B DFlash2 on legacy loop (#1296) | Adds `causal` flag to `attention_dflash_sliding_f32` (`is_causal: true`) and `Qwen4Profile::dflash2_mixed_read` (captures `hc_mixed` before mixer `L+1`). |

### 2.2 Local `/home/ydj/.hipfire/src` Architectural Notes

- **Fenced async PLE upload (`crates/hipfire-arch-qwen4/src/ple_stage.rs`)**: `PleHostStage` owns a reusable host staging buffer + completion `Event` fence so mid-program PLE uploads do not stall earlier enqueued GPU layers.
- **Prefill chunk sizing on `gfx1201` (`gpu_forward.rs:83-88`)**: `qwen4_prefill_chunk_default("gfx1201") = 4096` (vs `8192` on `gfx1151`).
- **Falsified / ceiling results**:
  - *WMMA 16-token padding pathology*: Sending verify widths `B=1..8` through 16-row WMMA tiles wastes occupancy; batched GEMVs cut constant window overhead up to the `B=16` crossover.
  - *Verify-kernel ceiling*: On BW-saturated verify GEMMs, int8-compute and LDS-tiling on gate/up give minimal gain vs launch-bound AR decode.

---

## 3. `Niko1221/Strata` (`q4_lite` & Docs)

- **`EXPERTDEC.md` (`STRATA_EXPDEC`, ON by default on `gfx1200`/`gfx1201`)**: Stages verify-window routed expert activations (`q8`) in bank-conflict-free LDS planes + pre-unpacked scale floats so multi-row verify windows avoid scattered global reads.
- **`q4_gdn_wmma_g12.inc` (RDNA4 chunked GDN)**: Uses `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` with 16-token chunks, fused norm, and LDS-only barriers (`LB`) inside tile loops.
- **`q4_qsa_two_pass.cuh` (Two-pass QSA selection)**: Coarse super-block scoring followed by fine block scoring over top candidate super-blocks for 256K–1M context.
- **`AMD_HIP_PERFORMANCE.md` / `QWEN4_35B.md`**: `--spec 3` + `STRATA_SPEC_COST=1` (+0.5% to +4.9% on R9700); `int8` KV fastest in prefill and lowest KL (`0.0070`) among compressed KV types. Sub-chunk decode interleaving prevents 45K prefill readers from starving concurrent decode writers.

---

## 4. `ggml-org/llama.cpp` Recent `qwen4exp` Commits

- **`74e7f446` (`#33626`)**: `tokenizer-compat/tokenizer.json` fallback + tiktoken `ignore_merges` + compact `<think>...</think>` parser.
- **`0a069810` (`#33778`)**: Normalizes MTP hidden input over full `hc * n_embd` width before reshaping (already matched in Radiance `rad_block_mtp_hc.h:194`, `flat=1`).
- **`3cf03257` (`#28770`)**: Sparse FA union index list + live count per `(sequence, ncols1 query tile)` so prefill/verify share KV block loads across adjacent query rows.

---

## 5. `vLLM`, `SGLang`, and `ik_llama.cpp` Optimizations

- **vLLM (`69e53731` `--monokernel`)**: Collapses consecutive GDN + QSA post-attention + MoE layers into 11–12 persistent launches/step (256 CTAs x 512 threads) for <= 16 rows.
- **SGLang (`84d6cf2b`, `f29cc397`, `5f9e4bb6`)**: Folds `(1+w)` RMSNorm into `down`/`inject` weights; pins offloaded PLE table at exact byte size (`f29cc397`) or host-gathers into contiguous staging before H2D (`5f9e4bb6`).
- **ik_llama.cpp (`839f8cdb`, `4c44dea7`, `c1ff7dc1`)**: Fuses HC `down + inject` GEMV at `N=1`; async pre-copy overlap between CPU/GPU MoE splits; DFlash2 `is_causal` + attention-input tap.

---

## 6. Prioritized Recommendations for `StillDeadcode/radiance` on Dual R9700 + Xeon AVX-512 + 754 GiB RAM

1. **RAM-Resident NUMA-Pinned 2 MiB THP PLE Table (with async overlap / zero-copy GPU lookup)**
2. **Audit All Speculative Readbacks & PLE Uploads for Stream Ordering / Null-Stream Avoidance**
3. **Verify-Window (`rows = 9..16`) & BF16 HC Fusion (`r4d_hc_bf16.hip`) + `RADIANCE_HC_QUANT_E4M3=1`**
4. **LDS Activation Staging (`STRATA_EXPDEC`-style) or Decode-Only Fused Gate+Up+SwiGLU+FWHT128 for MoE**
5. **Query-Tile Union Sparse Index Lists (`llama.cpp #28770`) & Two-Pass QSA Scoring (`Strata`)**
6. **Cost-Aware Speculative Depth + DFlash2 vs MTP A/B on TP=2**
7. **GDN WMMA Micro-Optimizations & Sub-Chunk Decode Interleaving**
