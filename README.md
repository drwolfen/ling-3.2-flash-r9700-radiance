# qwen3.8-flash-next-r9700-radiance (v3.0.0)

Custom fork of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0`) tuned for **Qwen3.8-Flash-Next Uncensored (`IQR-V4`)** ([`StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4), abliterated [`orcarouter/Qwen3.8-Flash-Next-Uncensored`](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)) on **dual AMD Radeon AI PRO R9700 (`gfx1201`, 64 GiB VRAM)** + dual Xeon AVX-512 hosts over PCIe 3.0 x16, with **host CPU & CLI tool subsystems rewritten in Rust (`crates/`, 14 domain crates + `rad-ffi`: `90,925` LOC / `2.94 MB` = `25.5%` of authored host bytes / `34.0%` of host LOC)** while keeping RDNA4 HIP device kernels tuned for `gfx1201` (`libr4d.so`).

- **Pre-built model weights (Hugging Face):** [`StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4) ([`qwen3.8-next-flash-uncensored-iqr-v4.rad`](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4/resolve/main/qwen3.8-next-flash-uncensored-iqr-v4.rad), `113.32 GiB` `RAD2`, `48` layers, `512` experts top-10 + `1` shared, protected BF16 outliers, native MTP-3 + vision tower, `262,144` trained context extended to **`524,288` (`512K`)** at load time via `rope-scaling: yarn:2`)
- **Pre-built Docker image (GHCR):** `ghcr.io/drwolfen/qwen3.8-flash-next-r9700-radiance:v3.0.0` (`:latest`)
- **Production config & systemd unit:** [`deploy/qwen38-radiance/radiance.yaml`](deploy/qwen38-radiance/radiance.yaml) · [`deploy/qwen38-radiance/qwen38-radiance.service`](deploy/qwen38-radiance/qwen38-radiance.service)
- **Quantization recipe:** [`data/recipes/qwen4exp-iqr-v4.recipe`](data/recipes/qwen4exp-iqr-v4.recipe)
- **Release changelog & audits:** [`CHANGELOG.md`](CHANGELOG.md) · [`docs/LEGACY_REPOS_AUDIT.md`](docs/LEGACY_REPOS_AUDIT.md) · [`docs/AFFINITY_PORT_AUDIT.md`](docs/AFFINITY_PORT_AUDIT.md) · [`docs/PEER_ENGINES_AUDIT.md`](docs/PEER_ENGINES_AUDIT.md)

### Rust Rewrite & `gfx1201` Kernel Optimizations (`v3.0.0`)

- **Host & CLI Rust Rewrite (`crates/`, `90,925` LOC / `2.94 MB`):** 14 Rust domain crates + `rad-ffi` (`rad-format`, `rad-sample`, `rad-text`, `rad-kld`, `rad-place`, `rad-mem`, `rad-sched`, `rad-diag`, `rad-server`, `rad-mm`, `rad-tools`, etc.) with `0` dead `RAD_WITH_RUST` C++ fallbacks, zero-alloc NFC quick-check, bounds-free prefix chain hashing, Muła `VPSHUFB` base64 encoding, and bounded GBNF trie thread pools. Remaining device code in `libr4d`/`arch` stays C++20/HIP for `gfx1201` RDNA4 Wave32 execution.
- **`gfx1201` (RDNA4 / Infinity Cache / Wave32) Optimizations:**
  1. **L2 / 64 MB Infinity Cache retention:** Locked `RADIANCE_MOE_NT_LOAD=0` & `RADIANCE_LOGITS_NT_LOAD=0` (`r4d_moe.hip`, `r4d_logits_gemm_i8.hip`), selective `RADIANCE_GDN_RU_NT_MB=16`, optimal `r4d_lm_row.h` stride, and cached `p[i]` prefetch in `r4d_prefetch.hip`.
  2. **Dead HC allocation elimination & `fmaf` accumulators:** Removed unused `.plain.q8`/`.plain.s8` buffers in `rad_block_hc.h`, `r4d_hc_bf16.hip`, and `halo_hc_read.hip`.
  3. **Wave32 coalesced RoPE/norm & attention:** `gen_lds_barrier()`, hoisted `inv_k`/`inv_v`, coalesced `uint32_t` stores in `gen_qk_norm_rope_gate.hip`, plus `ldg_u16`/`GPREV4` decode paths.
  4. **PLE zero-bounce `b_embd` & vectorized embed gather:** `embed_lookup_q_bf16` (`V=16`) and `RAD_BUF_PERSIST` on `b_ids_dev`/`b_embd` (`rad_block_ple.h`), paired with NUMA-0 2 MiB THP host staging (`RADIANCE_PLE_NUMA_THP=1`), bounded pre-futex AQL wakeup spin (`RADIANCE_HOST_WAIT_SPIN_US=150`), and KFD preflight (`RADIANCE_KFD_PREFLIGHT=1`).
  5. **Prefill MoE 64-row down-projection tile:** Enabled `dmt=4` 64-row tile for `i8a8h` (`r4d_moe.hip`).

### Dual R9700 (`gfx1201`) + Host RAM Memory Placement (`512K` YaRN-2x Profile)

Because Qwen3.8-Flash-Next's `113.32 GiB` container exceeds 64 GiB aggregate VRAM, [`deploy/qwen38-radiance/radiance.yaml`](deploy/qwen38-radiance/radiance.yaml) uses **`expert_tiered`** placement with **RAM-offloaded dense host tables** on NUMA Node 0:

| Tier / Subsystem | Live Footprint (`2 × 32 GiB` R9700 + Host RAM) | Details |
|---|---|---|
| **GPU Claimable / Elastic VRAM** | `28.35 GiB/card` (`25.99 GiB` elastic) | Total `vram_weights` rank 0: `20.77 GiB` (`20.14 GiB` VRAM tier, `47.68 GiB` mapped) |
| **VRAM Routed Experts (Elastic)** | `18.41 GiB/card` (`71%` base) + up to `7.36 GiB/card` lent | Hottest `IQR-V4` experts stay GPU-resident; cold misses read zero-copy (`host-pool-mib: 65536`) |
| **QSA Paged KV Cache (`i8`)** | `7.58 GiB/card` (`29%`) | **`1,048,604` KV tokens** = **`2.0` full `524,288`-token (`512K`) sessions** (`max-num-seqs: 2`, lends `7.36 GiB` idle) |
| **GDN Recurrent State (`f32`)** | `220.78 MiB/card` | Exact `f32` recurrent state (`state-cache-dtype: f32`) |
| **Host RAM Tiers** | `12.73 GiB` active pool (`1.43 GiB` fixed + `10.73–11.31 GiB` experts) | `embedding-placement: ram`, `vision-tower-placement: ram`, `ngram-placement: ram` (NUMA-0 2 MiB THP) |
| **Host RAM Prefix & Checkpoints** | `32.00 GiB` prefix cache + `7.05 GiB` checkpoints | `569,624` prefix entries (`2,278,496` tokens = `~4.35` full `512K` sessions) + `64` checkpoint slots (`112.73 MiB` each), persisted to `/models/pcache-qwen38.bin` |

> **Why `kv-cache-dtype: i8` (and not `fp8`) for Qwen3.8-Flash-Next:** Verified in `libr4d/r4d_rows.cpp`, `fp8` KV cache is only served for MLA models (e.g., GLM-5.3 / DeepSeek-V4.1). Qwen3.8-Flash-Next uses paged QSA (`attn_paged`, `head_dim=256`, `gqa=12`, `block_size=4`), which has GPU kernels exclusively for `bf16`, `i8`, `i6r`, and `i4r` — zero GPU `attn_paged` kernels exist for `fp8_e4m3`. Radiance's symmetric per-(token, head) `i8` (`7`-bit mantissa + `f16` scale) also provides higher precision than 3-bit-mantissa `fp8_e4m3`.

### Smartest, 512K Context & Anti-Repetition Configuration (`radiance.yaml`)

- **Bit-exact TP wire:** `tp: 2`, `tp-wire: exact` (removes lossy `wht6` quantization on prefill / large-batch all-reduces).
- **512K Context (`YaRN 2x`):** `rope-scaling: yarn:2` with `max-model-len: 524288` doubles the trained `262,144` RoPE span at runtime with no `.rad` reconversion needed.
- **High Thinking Budget & Tier:** `reasoning-effort-map: high=xhigh` (paired with client `reasoning_effort: xhigh`) + `thinking-token-budget: 24576`.
- **Tiered-Expert Concurrency (`max-num-seqs: 2`):** Matches the empirical [`radiance-vllm-qwen4exp`](docs/LEGACY_REPOS_AUDIT.md) finding — capping active sequences at `2` prevents concurrent decode batches from multiplying cold PCIe 3.0 expert misses while freeing VRAM for full `2 × 512K` `i8` KV slots and extra hot experts.
- **Anti-Loop Sampling Defaults:** `temp: 1.0`, `top-p: 0.95`, `top-k: 20`, `min-p: 0.01`, `presence-penalty: 0.35`, `repeat-last-n: 128`, `dry-multiplier: 0.5`, `dry-base: 1.75`, `dry-allowed-length: 4`, `dry-penalty-last-n: 2048`, `dry-sequence-breakers: ["
",":",""","<",">","="]`.

### Verified Benchmarks & Live Telemetry (Dual R9700 `gfx1201`, 235 W cap)

| Configuration & Workload | Measured Performance | Notes |
|---|---|---|
| **200K / `max-num-seqs: 8` (`i8` KV, `exact`, `f32` state)** | **`c1`: `236.94 tok/s` · `c4`: `459.75 tok/s` agg** (`114.94 tok/s`/stream) | `cardclock`: `215.9 tok/s` eng (`10.81 ms/step`, `0.498` MTP accept, `3101/3105 MHz` @ `235 W`) |
| **200K / `seqs=8` Cold Prefill (`4K / 16K / 64K`)** | **`3,636.3 / 4,122.0 / 4,178.9 tok/s`** | Exact TP all-reduce wire |
| **512K YaRN-2x / `max-num-seqs: 2` Live Multi-Turn (`132K–138K` ctx)** | **`197.1–265.8 tok/s` decode · `1.26–1.92 s` TTFT** (`95.81 s` cold load) | Production Hermes agentic tool + vision sessions (`131K–135K` prefix-cache hit, `0` warnings/errors) |
| **Engine Build & Verification Gates (`v3.0.0`)** | **15/15 Rust crates · `239/239` CPU CTests · `8,644` ELF kernels (`0` spills)** | `audit_cpu_isa.py --mode portable`: `0` violations across 7 targets |

### Quick Start (`v3.0.0`)

#### 1. Download `qwen3.8-next-flash-uncensored-iqr-v4.rad`

```sh
pip install -U huggingface_hub
mkdir -p /mnt/fast-storage/LLM-Models/radiance-qwen38-next-uncensored-iqr-v4
hf download StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4   --local-dir /mnt/fast-storage/LLM-Models/radiance-qwen38-next-uncensored-iqr-v4
cp deploy/qwen38-radiance/radiance.yaml   /mnt/fast-storage/LLM-Models/radiance-qwen38-next-uncensored-iqr-v4/radiance.yaml
```

#### 2. Pull the tuned image & launch on dual R9700 (`gfx1201`) GPUs

Check your `video` and `render` group GIDs (`getent group video render | cut -d: -f3` — `44` and `992` on Ubuntu 24.04) and verify no other container holds `/dev/kfd` (`ls -A /sys/class/kfd/kfd/proc/` should be empty):

```sh
docker pull ghcr.io/drwolfen/qwen3.8-flash-next-r9700-radiance:v3.0.0

docker run -d --name qwen38-radiance   --device=/dev/kfd --device=/dev/dri   --group-add 44 --group-add 992   --ipc=host --ulimit memlock=-1   --security-opt seccomp=unconfined   --cpuset-cpus=0-95   -e GPU_MAX_HW_QUEUES=1   -e RADIANCE_PLE_NUMA_THP=1   -e RADIANCE_HOST_WAIT_SPIN_US=150   -e RADIANCE_SPEC_RECOVERY_V2=1   -e RADIANCE_QSA_SCORE_NT=0   -e RADIANCE_KFD_PREFLIGHT=1   -p 8000:8000   -v /mnt/fast-storage/LLM-Models/radiance-qwen38-next-uncensored-iqr-v4:/models   ghcr.io/drwolfen/qwen3.8-flash-next-r9700-radiance:v3.0.0   --config /models/radiance.yaml
```

#### 3. Verify the live endpoint (`~96 s` cold load)

```sh
curl -sf http://127.0.0.1:8000/v1/models
curl -sf http://127.0.0.1:8000/v1/chat/completions   -H 'Content-Type: application/json'   -d '{"model":"qwen3.8-flash-next-uncensored","messages":[{"role":"user","content":"Compute 17 * 23."}],"max_tokens":128}'
```

---

# radiance

An inference server for AMD GPUs written in C++20 and HIP. It serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video and 3D generation behind one process and one port.

Its HTTP and WebSocket API speaks OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`), Anthropic (`/v1/messages`), vLLM (`/v1/rerank`, `/v1/classify`, `/metrics`, `/tokenize`) and llama-server (`/completion`, `/infill`, `/props`). Architectures, kernel libraries and quantisers are `.so` plugins using a stable C ABI ([`docs/PLUGIN.md`](docs/PLUGIN.md)).

**Hardware support:**
- **AMD RDNA4** (`gfx1200`, `gfx1201`, `gfx12-generic`): `libr4d` and `plugin/glm` (EXL3-V3 plugins are maintained out of tree).
- **AMD RDNA3** (`gfx110x`, `gfx11-generic`): `libr3d`.
- **AMD RDNA3.5** (Strix Halo `gfx1151`, `gfx1152`): `libhalo` (WMMA), with `libr3d` behind it.
- **AMD Vega 20** (`gfx906`, Instinct MI50/MI60, Radeon VII): `libv20`, built with `-DRAD_GPU_TARGETS=gfx906`.
- **AMD CDNA1** (`gfx908`, Instinct MI100): `libcdna`, built with `-DRAD_GPU_TARGETS=gfx908`.
- **Shared GPU fallback**: `libgeneric` supplies hardware-neutral HIP kernels behind every GPU kernel library.
- **CPU (x86-64)**: `libavx` (AVX-512 / AVX2+FMA / AVX / scalar) serves every model without a GPU.

Support development on [Patreon](https://patreon.com/StillDeadCode).

---

## Quick Start (Docker)

The host needs Docker and an `amdgpu` kernel driver supporting ROCm 10.1 (no host ROCm install required). Enable **Above 4G Decoding** and **Resizable BAR** in firmware for full performance.

The [`stilldeadcode/radiance`](https://hub.docker.com/r/stilldeadcode/radiance) image bundles kernels for `gfx1201`, `gfx12-generic`, `gfx11-generic` and `gfx1151`:

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env                 # set RADIANCE_MODELS, RADIANCE_API_KEY, device GIDs
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request or open the web dashboard at `http://localhost:8000/`:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b-iq8r","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+, Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

> Migrating from pre-2.0 CLI flags? Run `rad-yaml --model x.rad --tp 2 > radiance.yaml` to convert them.

---

## Supported Models

Radiance serves self-contained `.rad` containers (weights, tokenizer, chat template, and optional drafter/vision tower) as well as unquantised Hugging Face checkpoints directly. Ready-to-run containers and recipes are listed below; full architecture details live in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

### Text & Multimodal LLMs

| Family | Notable Models & Modalities | Pre-built Containers / Conversion |
|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 / 4** | Qwen4-35B-A3B MoE (vision, DFlash2/MTP), Qwen3.8-27B (vision, DFlash2), Qwen3.6-35B-A3B MoE (MTP), Qwen3.8-Flash-Next MoE (vision, MTP), Qwen3-VL 32B | [Qwen4-35B-A3B IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) · [Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) · [27B IQ8R](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) · [27B IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) · [35B-A3B IQ8R](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) |
| **Gemma 3 & 4** | Gemma 4 12B / 26B-A4B MoE / 31B (vision, audio on E2B/E4B, DFlash2/MTP), TranslateGemma 27B | [31B EXL3-V3](https://huggingface.co/keptn/gemma4-31b-exl3) · [12B EXL3-V3](https://huggingface.co/keptn/gemma4-12b-exl3) · [TranslateGemma 27B](https://huggingface.co/StillDeadcode/translategemma-27b-i8) · [MedGemma 2 26B-A4B i8 TP2](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8) |
| **GLM-5.3 / DeepSeek-V4.1 / ERNIE-5.5** | GLM-5.3-Flash (vision, MTP), DeepSeek-V4.1-Flash (vision, DSpark), ERNIE-5.5-Flash-Preview (DSpark) | [GLM-5.3 IQR-V4](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) · [GLM-5.3 IQR-V4 + MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) · [DeepSeek-V4.1](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) · `rad-convert` |
| **OpenAI GPT-OSS** | GPT-OSS 120B MoE (128E top-4), GPT-OSS 20B MoE (32E top-4), Harmony reasoning & tool calls | [120B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) · [20B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-20b-iq4r-v4) · `tools/gptoss_prep.py` + `rad-convert` |
| **Nemotron / Ling / Inkling / Flint** | Nemotron-3.5-Bolt 74B-A9B & E4B, Ling-3.0-tiny, Inkling 2 Mini (vision, DFlash2), Recursive Flint | [Inkling 2 Mini IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) · [Bolt-E4B EXL3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) · [Flint IQ8R](https://huggingface.co/StillDeadcode/flint-iq8r) · [Ling-3.0-tiny](https://huggingface.co/StillDeadcode/ling-3.0-tiny-iq8r) |
| **MiniCPM / Spark / Muse / LFM / Hy-Memory / Raon** | MiniCPM5-2B (DSpark), Spark X2.6 4B (DSpark), Meta Muse Glimmer 30B (vision/video, DFlash2), LFM2/LFM3, Hy-Memory-30B-A3B, KRAFTON Raon-1 mini 30B-A4B (DFlash2) | [MiniCPM5-2B IQ8R](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) · [Muse Glimmer IQ8R](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) · [Spark X2.6](https://huggingface.co/gostar77/spark-x2.6-4b-radiance) · [Hy-Memory](https://huggingface.co/gostar77/hy-memory-30b-a3b-radiance) · `rad-convert` |
| **OCR & Decision** | Unlimited-OCR, Cloudflare Clef (27B / Flash), Convai Laya, akivet Mica, Liquid AI D1 | [Unlimited-OCR](https://huggingface.co/Aijuus/unlimited-ocr-bf16) · Clef (w8a8) · Laya (bf16) · Mica (w8a8) · D1 (w8a8) · `rad-convert` |

### Image, Video, Audio & 3D Generation

| Modality | Models | Pre-built Containers / Conversion |
|---|---|---|
| **Image** (`/v1/images/*`) | Qwen-Image 2.1 / Turbo, Qwen-Image-Edit-2511, MOSS-Image, Krea 2 Raw / Turbo, FLUX.3 [klein], SDXL & finetunes, Anima | [Qwen-Image 2.1](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) · [Turbo](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-turbo-iq8r) · [Krea 2 Turbo](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) · [FLUX.3](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) |
| **Video** (`/v1/videos`) | MiniMax-H3 / FastH3 (stereo audio), LTX-2.5 (stereo audio), Wan 2.2 TI2V-5B | [MiniMax-H3](https://huggingface.co/StillDeadcode/minimax-h3-i8) · [FastH3](https://huggingface.co/StillDeadcode/fasth3-8-step-v2-i8) · [LTX-2.5 Distilled](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) |
| **Speech & Music** (`/v1/audio/speech`) | Breeze-TTS-2 (streaming + WS), Fish Audio drama-3, MiniMax-Music3 (44.1 kHz stereo) | [Breeze-TTS-2](https://huggingface.co/StillDeadcode/radiance-breeze-tts2-bf16) · [Music3](https://huggingface.co/StillDeadcode/minimax-music3-bf16) · `data/recipes/drama3-i8.recipe` |
| **3D Shape** (`/generate`) | Hunyuan3D-2 | `rad-convert` |

### Embeddings, Rerankers & Speech Recognition

| Task | Models | Source |
|---|---|---|
| **Embeddings** (`/v1/embeddings`) | EmbeddingGemma 2 (text/image/video/audio), Qwen3-Embedding (0.6B/4B/8B), Nemotron-3.5-Embed (1B/8B), nomic-embed-text-v2-moe | Serve HF checkpoints directly or `rad-convert` |
| **Rerankers** (`/v1/rerank`) | Qwen3-Reranker (0.6B/4B/8B), Nemotron-3.5-Rerank 8B | Serve HF checkpoints directly |
| **ASR** (`/v1/audio/transcriptions`, `/v1/realtime`) | Qwen3-ASR 1.7B (30 languages, live WebSocket) | [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) |

> **Format note:** Legacy block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers from 1.x are refused at startup; use BF16, IQ8R, IQR-V4, EXL3-V3 or GGUF containers instead.

---

## Convert a Checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into a `.rad` container using recipes from `data/recipes/` (use `scripts/hfget.sh <org/repo> <dir>` to download):

```sh
# Pack as-is (BF16)
build/bin/rad-convert /srv/models/hf/XHToken-Spark-X2.6-4B -o spark-x2.6-4b-bf16.rad --max-ctx 4096

# Quantise with a recipe and bundle a drafter
build/bin/rad-convert /srv/models/hf/google/gemma-4-31B-it -o gemma4-31b-q8-df.rad \
  --recipe data/recipes/gemma4-31b-dense-bf16-q8-df.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  --draft-model /srv/models/hf/z-lab/gemma-4-31B-it-DFlash

# Inside Docker (recipes live in /opt/radiance/share/radiance/recipes/)
docker run --rm -v /srv/models:/models --entrypoint rad-convert stilldeadcode/radiance ...
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for all `rad-convert`, `rad-sidecar`, `rad-info`, `rad-kbench` and `rad-tune` options.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests (~5 min)
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation tuning, HTTP & WS API reference, operations |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup guide for a multi-GPU AMD Linux host |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml`, etc.) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins (ABI 48) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between arch plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries and running `rad-kbench` verification/benchmarks |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | Built-in `diagnose` self-measurement and `--autodiagnose` verification modes |
| [`docs/DISAGG.md`](docs/DISAGG.md), [`docs/CPU-TAIL.md`](docs/CPU-TAIL.md) | Disaggregated prefill/decode pools and CPU-tail expert execution |
| [`docs/QWEN4-35B.md`](docs/QWEN4-35B.md) | Qwen4-35B-A3B conversion, calibration, DFlash2 and serving guide |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1..V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long-context subsystems (host-streamed KV, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Arbitrary-world-size tensor parallelism (TP3/TP4) and rotated-trunk LoRA |
| [`spec.md`](spec.md) | Engine architecture specification |

---

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights retain their respective upstream licenses. The Docker image includes third-party libraries under their own licenses (listed in `/usr/share/doc/THIRD-PARTY` inside the image).
