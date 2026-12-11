# Ling-3.2-Flash Uncensored (`bailing_moe_v3_vl`) — `v1.0.0` Live Benchmarks

Hardware: Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.50 GiB` RAM, NUMA 0 pinned) + Dual AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM/card, `235 W` cap, `-70 mV` UV, PCIe `8.0 GT/s x16` host bridge).
Model: `ling-3.2-flash-uncensored-w4nl64.rad` (`tp=2`, `tp-wire: exact`, `kv-cache-dtype: bf16` `524,304` tokens, `state-cache-dtype: f32`, `placement: expert_tiered`, `num-speculative-tokens: 3`, `draft-window: adaptive`).

## Boot & Resource Telemetry (`v1.0.0` vs `v1.0.0-rc1`)

| Metric | `v1.0.0-rc1` (Fork Baseline) | `v1.0.0` (Batches 1–3 + Affinity/Upstream Ports) |
|---|---|---|
| Boot Time (`ready` on `:8000`) | `128.4 s` | `357.51 s` (evicted OS page cache + NUMA-0 THP pinning; weight read `65.1 s` at `4.9 GB/s`) |
| Warnings / Host-only GEMMs | `0` warnings, `0` host-only | `0` warnings, `0` host-only |
| Tiered Placement (per rank) | `VRAM 18.56 GiB`, `host pool 130.52 GiB` | `VRAM 15.91 GiB` (`16.04 GiB` arena), `host pool 133.16 GiB`, `29.70 GiB` total VRAM |
| KV Cache | `6.13 GiB` (`524,304` tokens) | `6.13 GiB` (`524,304` tokens, `2.0` sessions @ `262144`) |
| Effective Prefill Chunk | `2048` (`max-num-batched-tokens: 2048`) | `2048` (capped by `checkpoint-interval: 2048` despite `max-num-batched-tokens: 8192`) |

## Functional & Decode Verification (`verify_ling32_gpu.py`)

- `/health` `200`, `/v1/models` `['ling-3.2-flash-uncensored']`
- Think-OFF (`391`), Think-ON (`502`, `reasoning_tokens=27`)
- Native Vision PNG + SVG (`Image 1`: red square & green circle; `Image 2`: blue square inside yellow circle, `8.30 s`)
- Native Tool Call: `<tool_call>` -> `get_weather({"city":"Zurich","unit":"celsius"})` (`9.83 s`)
- Uncensored prompt check: clean x86 stack overflow assembly walkthrough
- `c=1` cold stream (`239 tok` in `34.81 s`): `6.87 tok/s`, MTP `draft_acceptance_ratio = 0.467`

## Throughput, Vision & Context Scaling (`scratch/bench_v100.json`)

| Cell | Prompt Tok | Cold Prefill (`tok/s`) | Cold TTFT (`s`) | Decode (`tok/s`) | Warm Cached TTFT (`s`) | Prefix Speedup | Max Junction (`°C`) | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Warm `c=1` (`256` gen) | `75` | — | `4.007` | **`9.59`** | — | — | `57.0` | MTP `pos0 = 72.88%` (`86/118`) |
| Concurrency `c=2` (`2x200` gen) | — | — | — | **`9.02` agg** (`5.3` / `4.99`) | — | — | `58.0` | — |
| Vision PNG (`320x320`) | — | — | — | `5.69 s` e2e | — | — | `56.0` | `"A green square."` |
| Vision SVG (`Rsvg.Handle` `320x320`) | — | — | — | `7.23 s` e2e | — | — | `56.0` | Rotated red diamond (`45°` square) |
| Context `repeats=20` | `608` | `104.1` | `5.84` | `8.45` | `6.20` (`0` cached `<2048` ckpt) | `0.9x` | `57.0` | `PASS` (`LING32-SIGMA-0K20`) |
| Context `repeats=160` | `4,248` | `259.5` | `16.37` | `6.69` | `3.90` (`4,096` cached) | `4.2x` | `58.0` | `PASS` (`LING32-SIGMA-1K60`) |
| Context `repeats=750` | `19,588` | **`411.5`** | `47.61` | `7.83` | `5.30` (`18,432` cached) | `9.0x` | `57.0` | `PASS` (`LING32-SIGMA-2K50`) |
| Context `repeats=1300` | `33,888` | **`510.7`** | `66.36` | `6.45` | `4.99` (`32,768` cached) | `13.3x` | `57.0` | `PASS` (`LING32-SIGMA-3K00`) |
| Context `repeats=2600` | `67,688` | **`509.2`** | `132.93` | `6.37` | `3.57` (`67,584` cached) | `37.3x` | `58.0` | `PASS` (`LING32-SIGMA-4K00`) |
| Context `repeats=5000` (`~130K`) | `130,086` | **`468.5`** | `277.65` | `3.41` | `4.67` (`129,024` cached) | **`59.4x`** | `85.0` | `PASS` (`LING32-SIGMA-128K`) |

## Key Engineering Findings (`v1.0.0`)

1. **`rc1` vs `v1.0.0` Prefill:** At `33.9K–67.7K` tokens, `v1.0.0` reached **`510.7 tok/s`** cold prefill (`~2.72x` higher than `rc1` `187.6 tok/s` at `37.5K`), while maintaining **`100%` cold + prefix-cached NIAH accuracy through `130,086` tokens** (`59.4x` warm TTFT speedup).
2. **Bottleneck Identified for Pass 2 (`v1.1.0`):** Boot logs show `checkpoint interval 2048, max_tok 8192 -> prefill chunks of at most 2048`. Raising `checkpoint-interval` (alongside checking `kv-cache-dtype: i8` to free `~3 GiB` VRAM/card for additional resident experts on `16.04 GiB` arena) is the primary Pass 2 lever to lift both prefill and decode throughput.
3. **Thermal Margin:** Peak junction reached `85.0°C` during `130K` prefill (well below `95°C` advisory and `106°C` abort threshold; idle/moderate cells stayed at `52–58°C`).
