# Legacy vLLM / R9V Repositories Technical Audit vs. Radiance v3.0.0

Audit of [`drwolfen/radiance-vllm-r9700`](https://github.com/drwolfen/radiance-vllm-r9700) (`v0.11.0`) and [`drwolfen/radiance-vllm-qwen4exp`](https://github.com/drwolfen/radiance-vllm-qwen4exp) (`R9V v0.4.4-radiance.1`) against **Radiance `v3.0.0`** serving `qwen3.8-next-flash-uncensored-iqr-v4.rad` (`qwen4exp`, `48` layers, `512` routed experts top-10 + `1` shared, `IQR-V4`, QSA `head_dim=256 gqa=12`, GDN, PLE, MTP-3 + vision tower, dual AMD R9700 `gfx1201`, PCIe 3.0 x16, TP=2, `expert_tiered`).

---

## 1. Executive Summary

- **Most optimizations in both legacy repos are already implemented natively or surpassed in Radiance `v3.0.0`**, including direct HSA AQL dispatch + user-mode KFD SDMA, native `libr4d` `IQR-V4` trellis decode/WMMA prefill (`r4d_moe_iqr.hip`), inline `gdn_conv_recurrent_update[_had]`, `r4d_attn_paged_h256_gqa12` + `usel`, `DraftHeadQ2` + `logit_rerank`, `DraftDepthCfg` adaptive/load/late, `--vision-tower-placement ram`, `--copyless-residents`, and `--expert-pin-top` / `--expert-stats` / `--expert-profile`.
- **1 High-Value Code Bug / Gap Identified (`R9V v0.4.1 254b88c`):** Host expert copy deduplication for `--expert-pin-top` + `--copyless-residents` (`core/place/planner.cpp`, `core/engine_bringup.cpp`).
- **1 Conditional Code Optimization (`radiance-vllm-r9700` `radiance_verifyhead.py`):** Gated 2-bit coarse + exact rerank target verify `lm_head`.
- **Zero-Code Deployment & Configuration Findings:** Validated directly for `qwen3.8-next-flash-uncensored-iqr-v4.rad` on Dual R9700 over PCIe 3.0 x16.
- **1 Research-Only Lossy Prefill Concept (`R9V CED`):** Context Embedding Distillation projector (requires model-specific offline training).

---

## 2. Optimizations Already Present or Surpassed in Radiance `v3.0.0`

| Legacy Source & Technique | Radiance `v3.0.0` Native Status |
|---|---|
| `radiance-vllm-r9700`: Fused GDN conv + recurrent decode (`r4d_gdn_fused_update_w4k128v128.hip`) | **Surpassed:** `gdn_conv_recurrent_update[_had][_tree]_k128_v128_bf16` (`libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`) runs inline without grid-wide spin barriers and fuses FWHT128+i8 quant. |
| `radiance-vllm-r9700`: Fused AR + residual + RMSNorm + quant (`radiance_arnq.py`) | **Surpassed:** `libr4d/r4d_ar_ln_had_quant_i8.hip`, `r4d_ar_hc_write_reg_kernel`, `RADIANCE_HC_WRITE_READ=1`. |
| `radiance-vllm-r9700`: 2-bit MTP draft head + exact rerank + local argmax | **Built-in:** `arch/common/rad_draft_head.h` (`DraftHeadQ2`, `DraftTopK`) + `logit_rerank_i8`/`iqr`. |
| `radiance-vllm-r9700`: Dynamic MTP depth + n-gram tails + verify width | **Surpassed:** `core/sched/draft_depth.h` (`--draft-depth adaptive/load/late`), `SuffixIndex`, `RADIANCE_SPEC_RECOVERY_V2=1`. |
| `radiance-vllm-r9700`: GDN `in_proj` merge & composite top-k/top-p | **Built-in:** `arch/common/rad_block_gdn_q.h` merges `ssm_inz` and `ssm_ab`; native `rowtopk_bf16` + `sample_chain`. |
| `radiance-vllm-r9700`: Escha/AutoRound/ParoQuant ISA lessons | **Applied in IQR-V4:** `r4d_iqr_dec.h` (`v_perm_b32` `0..7`), `r4d_moe_iqr.hip` `dot_run` + `moe_iqr_packmap_kernel`. |
| `radiance-vllm-qwen4exp`: Vision/CED shared VRAM & `64 MiB` pinned slabs | **Surpassed:** `--vision-tower-placement ram` + `pin_pieces()` (`core/device/aql.cpp`) using 2 MiB-aligned THP `mmap` + `mbind` without PyTorch allocator waste. |
| `radiance-vllm-qwen4exp`: On-GPU mutable expert cache & WMMA MoE prefill | **Surpassed:** Asynchronous `HeatEngine` + `Mover` (`core/place/mover.cpp`) over KFD SDMA (`28.7 GB/s`) with `zero-copy` miss fallthrough + `moe_iqr_packmap_kernel` WMMA prefill. |
| `radiance-vllm-qwen4exp`: Hot expert pinning & measured routing catalog | **Built-in:** `--expert-stats`, `--expert-profile`, `--expert-pin-top`. |
| `radiance-vllm-qwen4exp`: QSA strided scoring & PLE host offload | **Surpassed:** Zero-LDS 16×16 BF16 WMMA `r4d_qsa_score_bf16.hip` + `r4d_attn_paged_h256_gqa12.hip` + `usel` + NUMA-0 2 MiB THP `--ngram-placement ram`. |

---

## 3. Actionable Code Findings for Future Radiance Patches

### 3.1 [High Value] Host Expert Copy Deduplication for `--expert-pin-top` + `--copyless-residents`
*Origin: `drwolfen/radiance-vllm-qwen4exp` (`254b88c`, R9V v0.4.1 — saved `15.1 GiB` host RAM by omitting pinned VRAM experts from host RAM).*

- **Radiance `v3.0.0` Gap:**
  1. In `core/place/planner.cpp:1310-1315`, `assign(out)` runs `assign_expert_tiered(out)` **before** `pin_hot(cfg, out)`.
  2. Under `--copyless-residents`, `fill()` (`planner.cpp:749-775`) iterates hot-first and sets `mu.copy = true; fall.host_used += mu.slot_bytes` on the hottest residents — the exact experts `pin_hot()` (`planner.cpp:1212-1240`) immediately marks `mu.pinned = true; mu.movable = false`.
  3. Although `Planner::finish()` (`planner.cpp:975-979`) clears `mu.slab_slot = -1` so `Mover::init()` skips allocating slots for them, `fall.host_budget` was already decremented, starving movable residents or risking spurious SSD spill / `RAD_E_NOMEM`.
  4. `core/engine_bringup.cpp:2692-2695` sizes `host_need = wfs[i].experts` (100% of the expert plane) even when `expert_pin_top` is non-zero, over-reserving pinned host RAM.
- **Fix Path:** Pre-mark or identify the `expert_pin_top` threshold prior to `fill()` in `core/place/planner.cpp`, clear `mu.copy = false` in `pin_hot()` as defense-in-depth, and deduct the pinned share in `core/engine_bringup.cpp`.

### 3.2 [Conditional / Medium Value] Gated 2-bit Coarse + Exact Rerank Target Verify `lm_head`
*Origin: `drwolfen/radiance-vllm-r9700` (`radiance_verifyhead.py`, `patch_verify_head.py`).*

- Reuses the resident `u2` `mtp.draft_head.weight` (`132.6 MiB`) + top-`R` exact rerank (`64..128`) for target verification in `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1806-1812`, active **only** when every active request is greedy (`temp == 0`) or (`top_k <= R/4` with `min_p == 0`, no logprobs, no GBNF grammar).
- **Applicability note:** Falls back to full `lm_head` under sampled Smart DRY (`min_p: 0.01`) and adds minor gain if `output.weight` is already 4-bit IQR vs BF16/i8.

---

## 4. Zero-Code Deployment & Configuration Practices Applied

1. **Offload Vision Tower, Embeddings, and PLE N-Grams to Host RAM:**
   `embedding-placement: ram`, `vision-tower-placement: ram`, and `ngram-placement: ram` (backed by NUMA Node 0 2 MiB THP via `RADIANCE_PLE_NUMA_THP=1`) keep GPU VRAM focused on hot routed experts and KV cache.
2. **Low `max-num-seqs` (`2`) Under `expert_tiered`:**
   Matches R9V `v0.4.4` (`36a379c`) empirical finding: under tiered host-streamed MoE experts, higher batch concurrency multiplies unique cold experts per decode step across PCIe 3.0 x16, reducing aggregate throughput and blowing up TPOT. Setting `max-num-seqs: 2` expands usable per-session `i8` KV cache to `2.0 × 524,288` (`512K` YaRN-2x) with `7.36 GiB/card` lendable VRAM for experts while idle.
3. **Host OS Kernel Parameters (`radiance-vllm-r9700`):**
   `intel_iommu=on iommu=pt numa_balancing=disable pcie_aspm=off` with Above 4G Decoding + Resizable BAR enabled in firmware for stable dual-R9700 PCIe 3.0 x16 DMA.
