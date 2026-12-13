# Ling-3.2-Flash Uncensored (`bailing_moe_v3_vl`) — `v2.0.0` Benchmarks

Hardware: dual Intel Xeon Platinum 8160 (754.5 GiB RAM, NUMA 0 pinned) + dual AMD Radeon AI PRO R9700 (`gfx1201`, 31.86 GiB each, 235 W cap, -70 mV).

Release configuration (`radiance-v200.yaml`): `ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad`, `kv-cache-dtype: bf16`, `state-cache-dtype: f32`, `thinking-token-budget: 2048`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`, MTP depth 3.

## What changed versus v1.1.0

| Change | Result |
|---|---|
| KDA projections `attn_qkv/forget/gate/output` re-quantised from BF16 to IQ8R (`data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe`, converted with `rad-convert --reuse` in 472 s) | Static weights 14.22 -> 8.36 GiB per card; routed experts resident in VRAM 1.7 -> 7.72 GiB per card |
| MTP layer 72 (`blk.72.*`) now pinned in VRAM ahead of trunk experts (`core/place/planner.cpp`) | The drafter no longer reads its experts over PCIe |
| `reasoning_effort` low/medium/high/xhigh mapped to a thinking budget of 1024/2048/4096/8192 when the template has no effort control (`crates/rad-server/src/oai.rs`) | Per-request control of reasoning length |
| `RADIANCE_THINK_SOFT_CLOSE_FRAC` closes `<think>` at the next newline once the budget fraction is spent (`core/sample/sampler.cpp`) | Avoids cutting a thought mid-sentence |
| Optional FP8 E4M3 MLA latent cache (`kv-cache-dtype: fp8`) and optional f16 KDA state (`state-cache-dtype: f16`) | See "FP8 KV finding" below |

## Boot layout per card (`ling-3.2-flash-r9700-radiance` v2 build)

| | v1.1.0 | v2 bf16 KV (release) | v2 fp8 KV (optional) |
|---|---:|---:|---:|
| Static weights | 14.22 GiB | 8.36 GiB | 8.36 GiB |
| Routed experts in VRAM | about 1.7 GiB | 7.72 GiB | 10.61 GiB |
| KV cache | 6.13 GiB | 6.13 GiB | 3.32 GiB |
| KV per token | 11.25 KiB | 11.25 KiB | 5.62 KiB |

## Throughput (`scratch/bench_v200_rc1.json`, fp8 KV; `scratch/ab_results.jsonl`)

| Metric | v1.1.0 | v2 |
|---|---:|---:|
| Warm decode c=1 (median of 4 runs) | 8.81 tok/s | 10.36 tok/s (bf16 KV), 10.69 tok/s (fp8 KV) |
| c=2 aggregate decode | 9.17 tok/s | 11.42 tok/s (fp8 KV) |
| MTP position-0 acceptance | 74.17% | 74.59% |
| Cold prefill 33.9K tokens | 741.6 tok/s | 788.6 tok/s (fp8 KV run) |
| Cold prefill 130.1K tokens | 619.9 tok/s | 619.1 tok/s |
| Peak junction temperature | 89 C | 56 C |

Needle retrieval was correct, cold and prefix-cached, at 608, 4,248, 19,588, 33,888, 67,688 and 130,088 tokens with the fp8 KV cache.

## A/B sweep (fp8 KV build; median decode tok/s / 33.9K prefill tok/s)

| Setting | Decode | Prefill | Verdict |
|---|---:|---:|---|
| baseline | 10.69 | 591 | reference |
| `RADIANCE_MOE_NT_LOAD=1` | 5.59 | 583 | rejected: halves decode |
| `RADIANCE_LOGITS_NT_LOAD=1` | 10.79 | 583 | within noise |
| `RADIANCE_GDN_RU_NT_MB=16` | 10.45 | 589 | within noise |
| `state-cache-dtype: f16` | 10.76 | 588 | within noise, saves about 250 MiB per card |
| `max-num-batched-tokens: 4096` | 10.08 | 354 | rejected: prefill -40% |

Decode did not respond to more resident experts, cache hints, or state precision, so it is not bound by expert streaming. Profiling the 63 KDA layers is the next lead.

## Verbosity (`scripts/bench_verbosity_iq.py`, 10 deterministic prompts, temperature 0)

| Run | Passed | Completion tokens | Reasoning tokens |
|---|---:|---:|---:|
| v1.1.0, default budget 4096 | 9/10 | 7,735 | 6,988 |
| v2 fp8 KV, effort `low` | 9/10 | 3,900 | 2,902 |
| v2 fp8 KV, effort `medium` | 9/10 | 5,263 | 4,389 |
| v2 bf16 KV, effort `low` (release) | **10/10** | **4,530** | 3,433 |

## FP8 KV finding

The fp8 E4M3 latent cache passes needle retrieval but degrades reasoning. On `linux_cmd` (temperature 0):

| Weights | KV | Result |
|---|---|---|
| new | bf16 | correct answer after 1,064 reasoning tokens |
| new | fp8 | hallucinated `<tool_call>` after the thinking cut |
| old `w4nl64` | fp8 | 3,500 reasoning tokens, no answer |

fp8 KV therefore ships as an opt-in flag, not the default. Pass 2 targets it (rope dimensions kept in bf16, or an int8 cache with a per-row scale).

## Terminal-Bench Core 0.1.1 (13 tasks)

Run ID: `ling32_tb13_v200` (`terminal-bench-core==0.1.1`, `terminus-2`, `--global-agent-timeout-sec 1800`, `--n-concurrent 1`).

- **Resolved in single complete 13-task run:** **`7 / 13` (`53.85%`)** (matching `v1.1.0` combined two-pass score in one pass; beats `DeepSeek-V4.1-Flash-1017` `5 / 13` `38.46%`).
- **Timeouts cut `6 -> 2` vs `v1.0.0`:** only `write-compressor` and `polyglot-c-py` hit `agent_timeout`.
- **PASS (7):** `sqlite-db-truncate`, `fix-permissions`, `password-recovery`, `csv-to-parquet`, `crack-7z-hash`, `simple-web-scraper`, `heterogeneous-dates`.
- **FAIL (6):** `git-multibranch` (`unset`), `nginx-request-logging` (`5/8`, `unset`), `path-tracing` (`3/4`, `unset`), `vim-terminal-task` (`4/5`, `unset`), `write-compressor` (`agent_timeout`), `polyglot-c-py` (`agent_timeout`).
