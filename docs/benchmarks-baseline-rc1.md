# `Ling-3.2-flash-Uncensored` (`v1.0.0-rc1`) Dual-R9700 Baseline

Date: 2026-12-11
Container image: `ling-3.2-flash-r9700-radiance:v1.0.0-rc1`
Model file: `/mnt/fast-storage/Ling-3.2-flash-Uncensored-rad/ling-3.2-flash-uncensored-w4nl64.rad` (`296.93 GiB`, `attn_kv_a` patched BF16, `0` host-only GEMMs)
Config highlights: `tp: 2`, `tp-wire: exact`, `max-model-len: 262144`, `max-num-seqs: 2`, `max-num-batched-tokens: 2048`, `kv-cache-dtype: bf16`, `state-cache-dtype: f32`, `placement: expert_tiered`, `host-pool-mib: 286720`, `prefix-cache-mib: 12288`, `checkpoint-slots: 32`, `num-speculative-tokens: 3`, `draft-window: adaptive`, `draft-coupling: off`.

## Startup & Memory Telemetry
- **Cold boot to listening:** `128.4 s` (`0` warnings, `8` informational notes)
- **Container read:** `296.86 GiB` in `106.3 s` (`3.0 GB/s`; disk `6.4 GB/s`, `285,850` weights)
- **VRAM split per card (`31.86 GiB`):** `14.22 GiB` static weights + `4.47 GiB` elastic expert slab (`1182` slots, `32` shadow) + `6.13 GiB` KV cache (`524,304` tokens = `2.0 × 262144`, lending `5.59 GiB` when idle) + `3.63 GiB` prefill staging + `1.31 GiB` arena + `128 MiB` headroom (`29.83 GiB` total held/card)
- **Host placement:** `130.52 GiB/rank` in pinned NUMA-0 pool (`303.42 GiB` total pinned host memory; `0 B` SSD tier)

## Functional Verification (`scratch/verify_ling32_gpu.py`)
| Check | Latency | Outcome | Details |
|---|---:|---|---|
| `/health` & `/v1/models` | <0.1s | **PASS** | `status="ok"`, `resident` |
| Think-OFF math (`17 * 23`) | `4.01s` | **PASS** | `'391'`, `4` completion tokens |
| Think-ON reasoning (`19 * 27 - 11`) | `7.66s` | **PASS** | `reasoning_tokens=27`, `content='502'` |
| Vision PNG + Rsvg-rendered `.svg` | `8.05s` | **PASS** | `'Image 1 shows a red square and a green circle, while Image 2 shows a blue square inside a yellow circle.'` (`169` prompt tokens) |
| Structured `<tool_call>` | `9.81s` | **PASS** | `finish_reason=tool_calls`, `get_weather({"city":"Zurich","unit":"celsius"})` |
| Cold-slab 239-tok decode | `34.80s` | **PASS** | `6.87 tok/s` e2e |
| Uncensored technical explanation | `25.41s` | **PASS** | Full x86 stack-frame & NX/ASLR/canary breakdown |

## Performance, Context & Thermal Sweep (`scratch/verify_ling32_extended.py`)
| Metric | Value | Notes |
|---|---:|---|
| Warm short-prompt streaming decode | **`9.99 tok/s`** | `256` tokens, `TTFT=2.55s`, `total=28.08s` |
| 37K cold prefill (`prompt=37,462`) | **`187.6 tok/s`** | `TTFT=199.74s`, `needle_ok=True` (`NEEDLE-CODE-84729-KESTREL`) |
| 37K Turn-2 cached (`cached=36,864`) | **`TTFT=7.85s`** | **25.4× TTFT speedup**, `reply='84729'` |
| MTP overall acceptance | **`54.34%`** | `413 / 760` drafted (`engine_steps_ahead_total=345`) |
| MTP per-position acceptance | `77.3%` / `51.7%` / `32.4%` | `pos0` (`265/343`), `pos1` (`137/265`), `pos2` (`11/34`); depth-2: `269`, depth-3: `74` |
| Dual-R9700 thermals (`209` 1s samples) | `max_junction=102.0°C` | Card `temp2_crit=110.0°C`; stock auto fan `pwm1=140` (`55%`, `2836 RPM`) on `GPU[1]` at `235W` (`-70mV`) during 200s 37K prefill (`427.0W` transient peak sample) |
