# Ling-3.2-Flash Uncensored (`bailing_moe_v3_vl`) — `v1.1.0` Pass 2 Benchmarks

Hardware: Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.50 GiB` RAM, NUMA 0 pinned) + Dual AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM/card, `235 W` cap, `-70 mV` UV).

## Pass 2 Changes (`v1.1.0` vs `v1.0.0`)

1. **`checkpoint-interval: 4096` (`radiance.yaml`):** Unblocked `max_tok` chunking from `2048` -> `4096` (`I chunk geometry: quantum 16, checkpoint interval 4096, max_tok 8192 -> prefill chunks of at most 4096`), cutting host-expert streaming passes in half.
2. **`thinking-token-budget: 4096` (`radiance.yaml`):** Prevents `4,800–5,650`-token unprompted think marathons from hitting LiteLLM's `600s` HTTP client timeout on multi-turn agent loops.
3. **`RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1` (`crates/rad-text/src/chatparse.rs` + `Dockerfile`):** Promotes complete balanced JSON objects (`{...}`) stranded inside unclosed `<think>` to `content` when `content` & `tool_calls` are empty on non-streaming replies.

## Boot & Resource Telemetry (`v1.1.0` vs `v1.0.0` vs `rc1`)

| Metric | `rc1` | `v1.0.0` | `v1.1.0` (`Boot 3`, `ling32-radiance.service`) |
|---|---:|---:|---:|
| Cold/Warm OS Cache Boot | `128.4 s` | `357.51 s` | **`146.52 s`** (`143.9 s` load, `0` warnings, `0` host-only) |
| VRAM Split (per card) | `18.56 GiB` + `6.13` KV | `15.91 GiB` + `6.13` KV | `15.85 GiB` (`15.97` budget) + `6.13 GiB` KV (`29.63 GiB` total) |
| Effective Prefill Chunk | `2048` | `2048` | **`4096`** (`checkpoint-interval: 4096`) |

## Context Scaling & Throughput (`scratch/bench_v110.json` vs `bench_v100.json`)

| Cell | Prompt Tok | `v1.0.0` Cold Prefill | **`v1.1.0` Cold Prefill** | Delta vs `v1.0.0` | `v1.1.0` Cold TTFT | `v1.1.0` Warm TTFT | `v1.1.0` Junction (`°C`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warm `c=1` (`256` gen) | `75` | — (`9.59` dec) | — (`8.81` dec, `74.17%` MTP pos0) | — | `3.954 s` | — | `55.0` |
| `c=2` (`2x200` gen) | — | — (`9.02` agg) | — (**`9.17` agg**, `5.28`/`5.41`) | **`+1.7%` agg** | — | — | `57.0` |
| Vision PNG / SVG | — | `5.69 s` / `7.23 s` | `5.74 s` / **`6.92 s`** | `-4.3%` SVG | — | — | `54.0` |
| Context `repeats=20` | `608` | `104.1 tok/s` | `104.4 tok/s` | `+0.3%` | `5.83 s` | `5.83 s` | `57.0` |
| Context `repeats=160` | `4,248` | `259.5 tok/s` | **`356.0 tok/s`** | **`+37.2%`** | `11.93 s` (`-27.1%`) | `3.87 s` (`3.1×`) | `57.0` |
| Context `repeats=750` | `19,588` | `411.5 tok/s` | **`569.4 tok/s`** | **`+38.4%`** | `34.40 s` (`-27.7%`) | `6.25 s` (`5.5×`) | `56.0` |
| Context `repeats=1300` | `33,888` | `510.7 tok/s` | **`741.6 tok/s`** | **`+45.2%`** (**`3.95×` vs `rc1`**) | `45.70 s` (`-31.1%`) | `5.04 s` (`9.1×`) | `55.0` |
| Context `repeats=2600` | `67,688` | `509.2 tok/s` | **`719.3 tok/s`** | **`+41.2%`** | `94.10 s` (`-29.2%`) | `5.87 s` (`16.0×`) | `55.0` |
| Context `repeats=5000` | `130,088` | `468.5 tok/s` | **`619.9 tok/s`** | **`+32.3%`** | `209.84 s` (`-24.4%`) | `7.43 s` (`28.3×`) | `89.0` |

- `verify_ling32_gpu.py`: `9/9` PASS (`MTP 0.468` cold -> `74.17%` warm pos0).
- `100%` cold & prefix-cached NIAH accuracy across all `6` context lengths (`608` through `130,088` tokens).
- Peak junction temperature `89.0°C` at `130K` (`<= 57.0°C` up through `67.7K`), well below `95.0°C` advisory and `106.0°C` hard gate.
