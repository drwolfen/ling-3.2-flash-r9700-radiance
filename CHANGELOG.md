# Changelog

All notable changes to `ling-3.2-flash-r9700-radiance` (fork of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) `v2.6.0` + `v2.7–v2.12` upstream ports & [Affinity](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity) optimizations, tuned for dual AMD Radeon AI PRO R9700 `gfx1201` + dual Xeon AVX-512 hosts serving **OpenUncensored/Ling-3.2-flash-Uncensored**).

## [v3.6.0] - 2026-12-29 ([code `86b98361`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/86b98361) · [compare `v3.5.0...86b98361`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.5.0...86b98361))

> **Status: Verified on Dual R9700 `gfx1201` (`KFD=0`).** Offline tests (`vision_cache_test`, `sample_test`, `server_test`, `gbnf_test`, `bailing_hybrid_arch_test` `11,840` checks, `hostbench_test_perf` `2.42 s`, `244/244` Rust) and Track-4 Dual-R9700 GPU verification passed (`c=1` `42.73`, `c=2` **`58.08 tok/s` `+25.3%` vs `v3.5.0`**, `30.6K` **`2,038.8 tok/s` / `0.682 s` warm**, Vision `1.64/1.62 s` `0` `swscaler`).

### M-RoPE CSA Fix & Ling-3.3 / Cross-Engine Backports ([`86b98361`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/86b98361), [`cb65f942`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/cb65f942), [`99973b8c`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/99973b8c), [`6b4649e5`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/6b4649e5))
- **M-RoPE CSA `T <= 512` & `[3, T]` Stride Fix (`86b98361`, `arch/bailing_hybrid/bailing_hybrid.cpp`):**
  - Backported Ling-3.3 `mla_tile_pos` + `prepare_tile_plan` fix so sparse CSA steps with `T <= 512` or non-mixed post-image `[3, T]` `s.h_rope` stride never hit missing `mrope_i32` buffers.
- **Proportional Thinking Budget & `think_frozen` Draft-Window Walk (`core/sample/sampler.{h,cpp}`, `Dockerfile`, `tests/sample_test.cpp`):**
  - Added `effective_thinking_budget(thinking_budget, max_tokens, max_frac)` and `read_think_max_frac()`, clamping `thinking_budget` to `floor(max_tokens * min(max_frac, 0.95))` when `RADIANCE_THINK_MAX_FRAC > 0` and `max_tokens >= 128` to reserve room for visible output after `</think>` (`RADIANCE_THINK_MAX_FRAC=0.75` baked into `Dockerfile`).
  - Added `walk_think` tracking on `think_frozen` with no thinking budget so `draft[0] == </think>` exits `think.inside()` during the draft-window walk and avoids duplicate `force_close` calls on rows `k >= 1`.
- **Lazy Grammar Trigger Deferral & `GbnfProgram::kMaxMasks` (`core/sample/gbnf.{h,cpp}`, `core/sample/grammar.{h,cpp}`, `core/sample/sampler.{h,cpp}`, `tests/gbnf_test.cpp`, `tests/sample_test.cpp`):**
  - Added `allow_trigger = true` to `GbnfGrammar::accept_token` / `GrammarBackend::accept_token` / `GbnfBackend::accept_token`, plus per-request `ReasoningSpan reasoning`, `ReasoningCount accept_think`, and `track_think` in `Sampler`. Mentions of tool triggers inside `<think>...</think>` no longer arm lazy grammars during committed accepts or speculative/tree draft walks.
  - Raised `GbnfProgram::kMaxMasks` from `512` to `4096` to avoid mask-cache thrashing across large multi-tool schemas and speculative rows.
- **O(1) LRU `SchemaCache` (`core/sample/grammar.cpp`, `tests/gbnf_test.cpp`):**
  - Replaced `std::map` linear-scan eviction (`kMaxEntries = 32`) with `std::unordered_map` + `std::list` O(1) LRU (`kMaxEntries = 256`, `kMaxBytes = 64 MiB`) with pre-allocated list nodes for strong exception safety. Verified with `schema_cache_lru_handles_over_256_distinct_schemas_without_error`.
- **Staged Prefill `CPU-TAIL` Guard (`core/runtime/ctx.h`):**
  - Guarded `Ctx::ct_on()` with `ct_ != nullptr && !staging_` so staged prefill passes never engage `CPU-TAIL` concurrently.
- **Generalized Scoped SHA-256 `VisionCache` & Media Decode LRU (`core/vision_cache.h`, `core/vision_tag.h`, `core/transport_scope.h`, `core/server/request_scope.h`, `core/engine.{h,cpp}`, `core/engine_mm.cpp`, `core/mm/{media,processor}.cpp`, `core/server/{http,server}.{h,cpp}`, `core/CMakeLists.txt`, `tests/CMakeLists.txt`, `tests/vision_cache_test.cpp`):**
  - Backported `rad::ds41vision::Cache` (budget via `RADIANCE_DS41_VISION_MIB`, default `256 MiB` when `RAD_HAVE_VISION_DIGEST` is defined; `max_entries = 128`, 30-minute TTL, byte-exact pixel/layout verification) supporting both DS41 typed-span (`span_rows`) and untyped single-segment image paths (`(e.modalities & RAD_MM_IMAGE) != 0`, `seg_at[0]` in `{0, 1}` including Pixtral and QwenVL).
  - Scoped cache keys via `request_scope.h` (connection socket ID, session headers, or first completed tool-call/result exchange) with self-contained FIPS 180-4 `sha256_bytes` fallback when `OpenSSL::Crypto` is absent.
  - Added `YUVJ*` → `YUV*` pixel-format mapping in `core/mm/media.cpp` and LRU `DecodeCache` (`kMaxEntries = 32`, `kMaxBytes = 64 MiB`, `kMaxRawBytes = 8 MiB`, `clone_item_data()`, `hash_decode_cfg()`, gated by `RADIANCE_MEDIA_DECODE_CACHE`, default `1` baked into `Dockerfile`) in `core/mm/processor.cpp`.
- **`Dockerfile`, `Engine::probe_arena_levels()`, & `.dockerignore` Updates ([`99973b8c`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/99973b8c), [`6b4649e5`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/6b4649e5), [`cb65f942`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/cb65f942)):**
  - Wired `RADIANCE_ARENA_MIN_LEVEL` (default `32`, `decode_lo` floor and `span_rows >= decode_lo`) in `core/engine_bringup.cpp::Engine::probe_arena_levels()` matching Ling-3.3 (`190ec35e`).
  - Updated `Dockerfile` runtime `ENV` defaults: `RADIANCE_ARENA_MIN_LEVEL=32`, `RADIANCE_MLA_PAGED_MR=1` (changed from `0`; existing `MR=0` pcache files regenerate on first boot due to KV page layout change), `RADIANCE_MEDIA_DECODE_CACHE=1`, and `RADIANCE_THINK_MAX_FRAC=0.75`.
  - Updated `.dockerignore` to exclude root `README.md`, `CHANGELOG.md`, `docs/charts`, `docs/assets`, `docs/benchmarks*`, `scratch`, and `scripts/gen_*.py` from Docker build contexts.

### Verified (`86b98361` + `cb65f942` + `99973b8c`)
- **Offline & Host Tests:** `vision_cache_test` **`8/8`**, `sample_test` **`134/134`**, `server_test` **`221/221`**, `gbnf_test` **`34/34`**, `bailing_hybrid_arch_test` **`21/21` (`11,840` checks in `23.60 s`)**, `hostbench_test_perf` **`1/1` (`2.42 s`)**, `engine_base_refill_test`, `mem_test`, `mm_test`, `nemotron35_test`, `runtime_test`, and **`244/244`** Rust tests passed.
- **Track-4 Dual-R9700 GPU Verification:** Boot `71.3 s` (`30.09 GiB`/card, `3,167` slab / `35,365` pinned slots, `524,400` KV tok; clean cold pcache migration from `MR=0` to `MR=1`), `c=1` median **`42.73 tok/s`** (`43.57` peak), **`c=2` agg `58.08 tok/s`** (`+25.3%` vs `v3.5.0`, `65.26 tok/s` sum stream), `30.6K` cold prefill **`2,038.8 tok/s`** (`14.994 s` cold, `0.682 s` warm / `30,560` cached, `needle_ok=true`), Vision `1.64 / 1.62 s` (`I vision cache reused 2 image(s), 3933904 bytes retained`, **`0` `swscaler`**), `THINK_MAX_FRAC=0.75` (`136/256` tok, `410` content chars), and `KFD=0`.

---

## [v3.5.0] - 2026-12-26 ([merge `77656230`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/77656230) · [docs `8ec91869`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/8ec91869) · [compare `v3.4.0...v3.5.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.4.0...v3.5.0))

### Pass 10 & Pass 11 Optimization Release: Coupled `GlmMtp` (`64.06%` Accept), `4096`-Row `CPU-TAIL` (`2.0×` @ `3.2K`), `91.67 s` Agentic Wall, Atomic Prefix Cache, `-30.9%` IQ Chatter & `66–72 s` Boot ([`docs/benchmarks-v3.5.0.md`](docs/benchmarks-v3.5.0.md), [`docs/pass10-pass11-retrospective-v3.5.md`](docs/pass10-pass11-retrospective-v3.5.md))
- **Prefix Cache Persistence Fix & Atomic Rotation ([`7c172df0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7c172df0), [`d139a59d`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/d139a59d)):**
  - Skipped empty saves, stopped unlinking on load, added atomic temp-file writes with `.bak` rotation and corrupt-primary fallback, and raised systemd `docker stop -t 90` / `TimeoutStopSec=120`. Verified zero-request restart retains `9.37 GiB` (`25,617` entries, `409,872` tokens) and W1 Cycles 1–4 recover cleanly from corrupt primary via `.bak`.
- **Dual-NUMA `prefault()` Convoy Fix & VRAM Reclaim ([`7c172df0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7c172df0), [`c118766b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/c118766b)):**
  - Gated `prefault()` workers (`min(16, hw/nodes/2)`, `go` start gate, `64 MiB` `MADV_POPULATE_WRITE`), eliminating `mmap_lock` contention: pool init **`35 s → 10 s`**, cold boot **`97 s → 66–72 s`**.
  - Reclaimed activation arena (`7.37 → 4.15 GiB/card`, fixed region `512 MiB → 305.75 KiB`), growing permanent VRAM expert slab **`2,223 → 3,097–3,102` slots/card (`+874–879`, `11.72 GiB`)** and total decode slots **`5,699 → 5,832/card`**.
- **Coupled `GlmMtp` Drafting, Adaptive Depth (`lag=0`) & Hybrid Suffix ([`1174844b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/1174844b)):**
  - Added opt-in `coupled` mode to `arch/common/rad_block_glm_mtp.h` and `arch/bailing_hybrid/bailing_hybrid.cpp` (`DraftTopK::declare_merge` `R=8` `f32`, TP-sharded `all_gather`/`row_topk_merge`, `mtp_couple_propose`, persistent `didx`/`mtp_couple_draws`/`mtp_couple_state`, `proposal_pitch=8`).
  - Unlocking `draft-window: fixed` + `draft-coupling: "on"` + `draft-depth: adaptive` + `draft-depth-lag: 0` + `draft-hybrid: "on"` + `draft-suffix: "on"` lifted **MTP acceptance `51.72% → 64.06%` (`+12.34 pp`)**, sampled `c=1` **`46.38 tok/s`** (`10.8%` spread), agentic wall **`112.30 → 91.67 s` (`-18.4%`)**, warm agentic TTFT **`7.66 → 3.96 s` (`1.94×`)**, and Vision PNG/SVG **`1.34 / 1.91 s`**.
- **`4096`-Row `CPU-TAIL` Prefill Split (`PM=16`, `PREFILL_MAX=4096`) & `RB=0` Spill Fix ([`7c172df0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7c172df0), [`afb600c2`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/afb600c2), [`1174844b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/1174844b)):**
  - Raised `kCtMaxRows 2048 → 4096` and `kCtMaxPostSlots 16384 → 32768` (`ct_post_k` `60` VGPRs / `0` spills / `12,688 B` LDS), closing the `2049..4096` dead zone. Baked `RADIANCE_CPU_TAIL_PREFILL_MAX=4096` and `RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16`: **`1.1K` `505.8 tok/s` (`2.62×`)**, **`1.7K` `638.1` (`2.25×`)**, **`3.2K` `851.0` (`2.0×` vs `4.2K`)**, **`33.9K` `1,943.8` (`+17.0%`)**, **`67.7K` `1,793.3` (`+8.0%`)**, **`130.1K` `1,514.5` (`+2.7%`)**.
  - Fixed `libr4d/r4d_gemm_8a8_prefill.h` `RB=0` VGPR spills (**`0` new/increased spills, `13` reduced/eliminated** across `8,993` `libr4d.so` kernels).
- **Decisiveness & Anti-Chatter Controls with Min-Token Floor ([`7c172df0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7c172df0), [`f5ff3015`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/f5ff3015)):**
  - Added env-tunable `ThinkFreezeParams`, 4-gram hesitation detector gated by `RADIANCE_THINK_HESITATION_MIN_TOK=384` (prevents cutting short derivations like `math_modular`), `RADIANCE_PEN_SKIP_THINK=1`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.65`, and `scripts/bench_ling32_decisiveness.py`.
  - Cut 10-task IQ tokens **`4,369 → 3,018` (`-30.9%`)** while keeping **`10/10` PASS** (`math_modular ok=True`), and slashed decisiveness reasoning tokens **`-50.1% to -58.9%`** / wall time **`-26.8% to -45.3%`** (`high_b4096_pp0`: `5/8 → 7/8`, hesitations `43 → 5`).
- **Build/Test & Stability Cleanups:** Added `RAD_TEST_CPU_BUDGET_bailing_hybrid_arch_test 15` and `RAD_TEST_CPU_BUDGET_gbnf_test 15`, KDA `H=32/64` tests (`83b0ef93`), `gbnf.rs` `dead_states` & `K_MAX_COMPILE_WORK`, `suffix.rs`/`ngram.rs`, and `bench_std_baseline.py --sampled-trials 5`.

### Verified
- **`253/253` CTests PASS** (`TEST_JOBS=6`, `TEST_CPU_BUDGET_SCALE=5`, zero `TEST_EXCLUDE`), `cargo test --offline --workspace --release` (`-D warnings`), `llvm-check.sh`, `audit_cpu_isa.py --mode portable` (`0` violations), **`0` new/increased VGPR spills** (`13` reduced in `libr4d.so`), `840M /rootfs` (`1.21 GB` / `326 MB`).
- **GPU Window 2B (zero `-e` overrides):** **`10/10` IQ** (`3,018` tok, `37.39 tok/s`), **`9/9` GPU smoke** (`64.06%` MTP accept), **`path=3/3 reg35c=3/3`**, **`12/12` NIAH** (`0` cached cold), **`91.67 s` agentic wall** (`3.96 s` warm TTFT), **`1.34 / 1.91 s` Vision**, **`9.37 GiB` prefix cache persisted across zero-request restart**, **`0` merge timeouts** (`870,263` layers), **`0` DMA fallbacks**.

## [v3.4.0] - 2026-12-23 ([compare `v3.3.0...v3.4.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.3.0...v3.4.0))

### Pass 8 & Pass 9 Gap-Closure Release: `47.16 tok/s` Agentic Med / `57.29 tok/s` Peak, `50.81 tok/s` `c=2`, `41.42 tok/s` IQ, `0` DMA Fallbacks ([`docs/benchmarks-v3.4.0.md`](docs/benchmarks-v3.4.0.md), [`docs/pass8-pass9-retrospective-v3.4.md`](docs/pass8-pass9-retrospective-v3.4.md))
- **Upstream Radiance `v2.12.0` + PR `#1617`/`#1624` & AQL Queue Safety ([`9ea4cbc6`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/9ea4cbc6)):**
  - Unified AQL spare queue pool per card (`hsa_amd_queue_set_priority`), added `queue_kargs` fast path, kept barrier bit behind active peer collectives, added `r4d_chain_ctr_checked` and `lds_barrier` in `r4d_gemm_i8a8`, system-scope events for `depth_ev_`/`step_end_`/`tok_end_`, bounded `RAD_MTP_COUPLE_MAX_ROUNDS`, `SO_REUSEADDR` (PR `#1624`), `adapt_retire_ctx` (PR `#1617`), and suppressed SSE `[DONE]` on `Finish::Error`.
- **`CPU-TAIL` AVX-512BW, Auto Fused A+B, 68-Cut Table Refresh & DMA Pacing ([`5a9bf315`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/5a9bf315)):**
  - Added Phase C `nb=5` outer + scale prefetch, templated `<R, InnerPf, Ash1>` + `dot_1w_rows_w4nl64_avx512bw<5..8>`, per-`ti` Phase B eliminating `q_sc` false sharing, cache-line-padded `barrier()`, widened `kCtMaxRows=256 / kCtMaxSlots=2048 / kCtMaxJobs=512`, default `RADIANCE_CPU_TAIL_PREFILL_MAX=256`, and tri-state auto `RADIANCE_CPU_TAIL_FUSE_AB` (activates when `rows > 16 && tasks >= 4 * nthr`, preserving fast decode while cutting medium-tail latency `-21%`).
  - Batched per-layer weight table refreshes into single `kTapeCtLayerTable` steps (`272 → 68` cuts), added `RADIANCE_MOVER_SKIP_STAGED=1` + targeted heat invalidation, and paced `Mover::fill()` to DMA headroom + drained before forced flush in `reclaim()`/`drop_slab()`/`drain_dma()`, eliminating **all** DMA fallback warnings (**`DMA_FALLBACK_COUNT = 0`**).
- **`libr4d` `gfx1201` Kernels: Native Wave32 Group Router & Chained Skinny `m16` BF16 GEMM ([`2a5bf18b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/2a5bf18b)):**
  - Added native wave32 DPP `router_sigmoid_group_topk_f32` and `router_sigmoid_group_topk_scatter_f32` (`512/8/4/8` + `16T` prefill, `<= 26 KiB` LDS), chained `gemm_nt_f32_bf16_m16` weight-preload kernel using `class CH` (`r4dchain`/`R4dUnchained`) + `R4D_EMIT`, and `gfx1201` opts across `r4d_fused_quant`, `r4d_ar_oneshot_2rank_exact`, `r4d_moe`/`r4d_moe_gather`, `r4d_mla`, `r4d_gemm_bf16_nt_tiled`, and `r4d_kda` (**`0` new/increased VGPR spills vs `v3.3.0`**, **`0` `chain_scalar_audit` violations** across `3,327` chained kernels).
- **`bailing_hybrid` Shared-Expert Overlap, Sharded MTP `eh_proj`, Context-Bucketed Drafts & `prefill-span-min: 8192` ([`414e2386`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/414e2386)):**
  - Enabled `RADIANCE_LING_SHEXP_OVERLAP=1` (`+4.42 tok/s` `c=1`), persistent `mw.sgate`, folded `L72` MoE AR into `mt.op_norm`, `RADIANCE_MTP_EH_SHARD=1` (`+2.63 tok/s` `c=1`), folded `ar_rmsnorm` head, `RADIANCE_DRAFT_RESIDENCY_MULT=3.0`, and wired `window_for_ctx()` into `Scheduler::draft_cap()` for all 4 context-length EMA draft buckets.
  - Lowered `radiance.yaml` `prefill-span-min` `16384 → 8192` (keeping `checkpoint-interval: 8192` and `3` staging ring levels): `8.4K` cold TTFT **`14.24 → 10.31 s` (`-27.6%`)** and warm TTFT **`3.53 → 0.30 s` (`11.8×`)**.
  - Added unstripped `audit_cpu_isa.py --mode portable /build` gate to `Dockerfile` `test` stage and raised runtime `RADIANCE_CPU_TAIL_PREFILL_MAX=256`.

### Verified
- **`253/253` CTests PASS** (`TEST_JOBS=8`, `TEST_CPU_BUDGET_SCALE=3`, no `TEST_EXCLUDE`, incl. `chain_scalar_audit` & `hostbench_test_perf`), `cargo test -D warnings`, `llvm-check.sh`, unstripped `audit_cpu_isa.py` (`0` violations), global ELF VGPR spill diff (`0` new/increased vs `v3.3.0`), `7/7` targeted `r4d_selftest`, `CPU_TAIL_CHECK=1` (`rel l2 1.16e-4..1.28e-4`, `0` timeouts).
- **`bench_hermes_agentic.py`:** **`47.16 tok/s`** warm med (`+45.7%`), **`57.29 tok/s`** peak (`+28.9%`), wall **`112.30 s`** (`-18.8%`), **`0` stalls**, **`0` DMA fallbacks**.
- **`bench_verbosity_iq.py --reasoning-effort low`:** **`10/10` PASS (`41.42 tok/s`, peak `49.33`)**.
- **`bench_ling32.py`:** **`12/12` NIAH PASS** (`c=1` `36.54`, `c=2` **`50.81 tok/s`**, Vision PNG/SVG **`2.16 / 3.02 s`**, `8.4K` **`10.31 s` / warm `0.30 s`**, `130.1K` cold decode **`30.62 tok/s`** `3.16×`, clean 100%-cached `135.1K` 256-tok decode **`23.68 tok/s`**).
- **`verify_ling32_gpu.py`:** **`9/9` PASS** (`33.33 tok/s` e2e, `51.72%` MTP accept); Hermes 3× stress: **`path=3/3 reg35c=3/3` PASS**.

## [v3.3.0] - 2026-12-22 ([compare `v3.2.0...v3.3.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.2.0...v3.3.0))

### Pass 6 & Pass 7 Gap-Closure Release: `2.04×–2.33×` Cold Prefill, `44.46 tok/s` Peak Decode, `20.09 tok/s` @ `130.1K` ([`docs/benchmarks-v3.3.0.md`](docs/benchmarks-v3.3.0.md), [`docs/pass6-pass7-retrospective-v3.3.md`](docs/pass6-pass7-retrospective-v3.3.md))
- **32K Tiled Prefill (`TilePlan` + `prefill-span: 4` + `prefill-span-first: on`) & Tape-Guard Fix ([`5f7ce947`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/5f7ce947)):**
  - Enabled safe `32768`-token tiled prefill with `b_tile_i32` conditional declaration gated on `real_tok > LingMla::kScratchRows` (preserving `probe_arena_levels()`).
  - Fixed `33K → 130K` HTTP `503` crash (`core/runtime/ctx.cpp:1072`: `if (b->n_tok > 8192) return 0;`), preventing MTP drafter catch-up passes (`draft_pass == -1`, `phase == RAD_PHASE_DECODE`, `n_tok == 32768`) from entering the tape recorder.
  - Raised cold prefill **`2.04×–2.33×`**: `19.6K` **`1,638.7 tok/s`**, `33.9K` **`1,734.0 tok/s`**, `67.7K` **`1,721.1 tok/s`**, `130.1K` **`1,529.4 tok/s`** (`85.07 s`, `-88.6 s` vs `v3.2.0`); `46.3K` agentic cold TTFT **`27.55 s`** (`2.25×` faster).
- **Multi-Level `PrefillStager` (`stage_min_env = 4097`, `60%` Ring Guard) ([`5f7ce947`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/5f7ce947)):**
  - Raised ahead-staging guard `50% → 60%` and gated per-level staging rings at `>= 4097` tokens (`RADIANCE_PREFILL_STAGE_MIN_ROWS=4097`), eliminating the warm-turn eviction storm (`mover` h2d **`1,805 → 576.54 GiB`**, `-68.1%`; warm median TTFT **`10.38 → 7.577 s`**; `<= 4096` loan `4.78 → 8.30 GiB`; `<= 32` loan `10.33 GiB`).
- **`CPU-TAIL` AVX-512BW `T0` Prefetch, `t23` & Phase C Row-Ahead Prefetch ([`1aeff57c`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/1aeff57c)):**
  - Switched default `RADIANCE_CPU_TAIL_PF` `1 (NTA) → 2 (T0)` and `RADIANCE_CPU_TAIL_THREADS` `22 → 23`; added outer row-ahead prefetch for Phase C (`nb <= 4`, fixing prior 0% prefetch for `fc=384, nb=3`) and Phase A, bumped `kDnChunk` `64 → 128`, added AVX-512F `expf`/`bfr`/`swiglu_128` and fused Phase B.
  - Live `CPU-TAIL` reached **`68.9–70.2 GB/s` / `462–488 us/layer`** (`0` merge timeouts across `233,655` layers).
- **KDA `R=8` + Hardware Fast-Math (`1.71×` on `H=32, T=8192` Anchored Prefill) ([`a83c744c`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/a83c744c)):**
  - Replaced `BT=16` chunkwise WMMA experiment (`0.99×` at `M=8192` and skipped `state_form=anchor`) with `kda_fast_expf` (`__builtin_amdgcn_exp2f`) / `kda_fast_rcpf` (`__builtin_amdgcn_rcpf`) + `R=8` rows/wave (`R4D_KDA_R8` default on). `0` VGPR spills (`92–97` VGPRs), `0 B` LDS, `0 B` scratch, `st_rel = 2.16e-9`.
- **Affinity `v6.16.0` & Upstream `v2.12.0` Ports ([`7cf6e526`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7cf6e526)):**
  - Coalesced `uint64_t` P2P `wht6` all-reduce, `exact_reg`, fused `router_sigmoid_group_topk_scatter`, `gemm_nt_f32_bf16_wmma` (`5/5` PASS, `106.69 TF/s` @ `M=8192`), `r4d_moe_iqr.hip` `6 → 0` VGPR spills, `mla_attn_paged_i8kv MR<2,4>` (`8/8` selftest PASS), safety/prefix/copyless loan refill.

### Verified
- `253/253` CTests (`TEST_JOBS=8`), Rust workspace (`-D warnings`), `audit_cpu_isa.py` (`0` violations), `artifact_sums.sh` (all match), `r4d_selftest` (`0` failures), `CPU_TAIL_CHECK=1` (`rel l2 3.25e-4..4.20e-4`, `0` timeouts).
- `bench_verbosity_iq.py --reasoning-effort low`: **`10/10` PASS (`35.63 tok/s`, peak `46.05`)**.
- `verify_ling32_gpu.py`: **`9/9` PASS (`61.74%` MTP accept)**.
- `bench_ling32.py`: **`12/12` NIAH PASS** (`c=1` `33.98–35.28`, `c=2` **`44.43 tok/s`**, `33.9K` `1,734.0`, `67.7K` `1,721.1`, `130.1K` `1,529.4 tok/s`, warm `0.29 s`, clean 100%-cached `130.1K` decode **`20.09 tok/s`** w/ `MR=0`).
- `bench_hermes_agentic.py`: **`0` stalls** (`46.3K` cold `27.55 s`, warm median TTFT `7.577 s`, peak decode **`44.46 tok/s`**, wall `138.31 s`).
- Hermes 3× sampler stress: **`path=3/3 reg35c=3/3` PASS**.

---

## [v3.2.0] - 2026-12-15 ([compare `v3.0.0...v3.2.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v3.0.0...v3.2.0))

### Pass 4 & Pass 5 Holistic `gfx1201` Optimization, VRAM Residency Expansion & Hermes Live-Session Hardening ([`docs/benchmarks-v3.2.0.md`](docs/benchmarks-v3.2.0.md), [`docs/pass4-pass5-holistic-retrospective-v3.2.md`](docs/pass4-pass5-holistic-retrospective-v3.2.md))
- **Upstream `v2.9.0` AQL Safety, MTP Prefill Stall Elimination & 16-Head WMMA `i8` MLA ([`32e65d0b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/32e65d0b)):**
  - Ported upstream `v2.9.0` AQL queue/fault safety (`kChainUnbarredMax = 64`, `kReserveMargin = 66`, `Stream::unbarred`, `has_ride`, `last_sys_acq`, `dump_queues`, `stream_drain`, `Sig::host_waiters` fault check, `a_tape_end` zeroing, `a_memcpy_list_async` rollback) in [`core/device/aql.cpp`](core/device/aql.cpp).
  - Added MTP `blk.72` `kv_only` fast path on non-final history chunks (`draft_pass < 0 && n_draft_out <= 0`), enabled `prefill_decomp` on final single-seq MTP chunk (`arch/bailing_hybrid/bailing_hybrid.cpp`), parallelized `Q*K^T` across all 4 waves, and implemented 16-head WMMA `attend_paged_matrix_i8<NT>` (`144` VGPRs, `0` spills, `56,896 B` LDS) in [`libr4d/r4d_mla.hip`](libr4d/r4d_mla.hip). Eliminated all `43+` production GPU queue stalls (`count=0`) and boosted `130.1K` true 0%-cached cold prefill **`+58.7%`** (`472.1 -> 749.0 tok/s`, `-101.9 s` TTFT) and `130.1K` decode **`+41.7%`** (`8.29 -> 11.75 tok/s`, `15.7×` vs `v2.1.0`).
- **In-Step `history_end` KDA+Conv Checkpointing + `--prefix-resume nearest` ([`32e65d0b`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/32e65d0b)):**
  - Enabled `ckpt_snap_ok = 1`, `ck_split`, `prefill_span >= 1`, `lone_prefill_now_` across [`arch/bailing_hybrid/bailing_hybrid.cpp`](arch/bailing_hybrid/bailing_hybrid.cpp), [`arch/common/rad_block_glm_kda.h`](arch/common/rad_block_glm_kda.h), [`core/mem/kv.cpp`](core/mem/kv.cpp), and [`core/sched/scheduler.cpp`](core/sched/scheduler.cpp) (`sched_test` `561,369/561,369` PASS). Combined with `prefill-tail-snapshot: on` + `prefix-resume: nearest` + `checkpoint-slots: 64`, warm multi-turn Hermes cache hit rose `87.6% -> 96.73%`, warm TTFT dropped **`-31.2%`** (`11.05 s -> 7.61 s`), and `130.1K` warm TTFT fell **`59.7×`** (`27.44 s -> 0.46 s`).
- **Native AQL-Chained `ple_conv` & Fused `gdn_gated_rmsnorm_had_quant_i8g`, Zero-Spill `cputail.hip` & 4-Row AVX-512BW `CPU-TAIL` ([`0e94a178`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/0e94a178), [`da72e681`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/da72e681), [`78f9df84`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/78f9df84)):**
  - Promoted `r4d_rad_ple_conv_bf16`, `r4d_rad_gdn_gated_rmsnorm`, and fused `r4d_rad_gdn_gated_rmsnorm_had_quant_i8g` into [`libr4d/r4d_kda.hip`](libr4d/r4d_kda.hip) (all `26` kernels `<= 121` VGPRs, `0` spills, `0 B` LDS, `0 B` scratch), eliminating `63` kernel launches, `63` `[T, 4096]` BF16 GDDR6/MALL round-trips, and `126` AQL chain breaks/step.
  - Eliminated `ct_merge_k`'s `13` VGPR spills (`256 -> 181` VGPRs, `1,024 -> 0 B` scratch, `53,768 -> 12,872 B` LDS) in [`core/runtime/cputail.hip`](core/runtime/cputail.hip) and added `64 B`-aligned `CtAlignedBuf`, AVX-512F `fwht128_quant_avx512f`, and 4-weight-row register-blocked `dot_4w_rows_w4nl64_avx512bw<1/2>` in [`core/runtime/cputail.cpp`](core/runtime/cputail.cpp) (`2,740/2,740` `cputail_test`, live `CPU_TAIL_CHECK` `rel l2 = 9.736e-05 / 9.222e-05`, `0` merge timeouts).
  - Raised `RelayoutPool` cap to `32` workers ([`core/engine_bringup.cpp`](core/engine_bringup.cpp), `60.8 s` full load), ported `gen_tokenizer_ucd` & `rad_tune` to Rust ([`crates/rad-tools/src/gen_tokenizer_ucd.rs`](crates/rad-tools/src/gen_tokenizer_ucd.rs), [`crates/rad-tools/src/rad_tune.rs`](crates/rad-tools/src/rad_tune.rs)), added [`scripts/audit_ling32_model_formats.py`](scripts/audit_ling32_model_formats.py) & [`scripts/bench_hermes_agentic.py`](scripts/bench_hermes_agentic.py), and resynced [`core/server/dashboard_page.h`](core/server/dashboard_page.h).
- **Hermes Live-Session Sampler Guards ([`7905225f`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/7905225f)):**
  - Added `RADIANCE_DRY_SKIP_CONSTRAINED=1` (skips DRY + presence/frequency penalties inside GBNF-constrained tool spans, fixing `"eating paths"` / elision) and `RADIANCE_DRY_SKIP_THINK=1` (skips DRY inside `<think>`, fixing `"miscounting the 35c register"`) in [`crates/rad-sample/src/sampler.rs`](crates/rad-sample/src/sampler.rs) & [`core/sample/sampler.cpp`](core/sample/sampler.cpp), baked into [`Dockerfile`](Dockerfile).
- **Dynamic VRAM Residency Expansion (`ud-iq6kda-w4nl64`, `i8` `lm_head`, Native `BF16` Router, `--draft-expert-placement balanced` & Zipfian `--expert-profile`) ([`f0f86f0d`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/f0f86f0d), [`d042eb38`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/d042eb38), [`2438e4a1`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/commit/2438e4a1)):**
  - Enabled AQL-chained `logits_gemm_i8` (`output.weight` `i8 group=128`), native `BF16` `glm_router.weight` (`w_dtype="bf16"` on `gemm_nt_f32`, `0.000e+00` quant error), `--draft-expert-placement balanced` in [`core/place/planner.cpp`](core/place/planner.cpp) & [`crates/rad-core/src/config.rs`](crates/rad-core/src/config.rs), `memory.queue-reserve: 1` (`-123 MiB/card`), Zipfian `--expert-profile` (top-20% experts take `55.0%`, Gini `0.521`), and [`data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe`](data/recipes/ling-3.2-flash-ud-iq6kda-w4nl64.recipe) (protecting all 4 dense stem layers `blk.0..3` + all 69 shared experts + MLA + `attn_forget` at 8-bit `i8`, mid-layer KDA at 6-bit `IQ6R`, zero 5-bit tensors; pre-converted weights published at [`Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA`](https://huggingface.co/Muoniolalusta/Ling-3.2-Flash-Uncensored-Radiance-UD-IQ6KDA)).
  - Cut static weights **`8.36 -> 6.78 GiB/card` (`-1.58 GiB/card`)**, grew permanent expert slab **`2,763 -> 3,128` slots/card (`+365`)**, trimmed `L72` MTP `512 -> 49` hot slots, and expanded trunk decode expert slots **`4,853 -> 5,671` slots/card (`+818`, `+16.9%`)**.

### Verified
- `cargo test --offline --workspace --release` (`235/235` tests `-D warnings`), `audit_cpu_isa.py` (`0` violations), `artifact_sums.sh` (`RC: 0`), `llvm-check.sh` (`0` spills), Dual-R9700 `r4d_selftest` (`0` failures), `RADIANCE_CPU_TAIL_CHECK=1` (`rel l2 = 9.736e-05 / 9.222e-05`, `0` merge timeouts).
- `verify_ling32_gpu.py` **`9/9` PASS (`60.05%` MTP accept)**, `bench_verbosity_iq.py --reasoning-effort low` (`CPU-TAIL=1`) **`10/10` PASS (`3,558` tok, `122.3 s`)**, Hermes 3× sampler stress **`3/3` paths + `3/3` `0x35c`**, `bench_ling32.py` **`12/12` 0%-cached NIAH through `130.1K` (`749.0 tok/s` cold prefill, `11.75 tok/s` decode, `0.46 s` warm TTFT)**, `bench_hermes_agentic.py` **`0` GPU stalls (`96.73%` cache hit, `7.61 s` warm TTFT, `37.87 tok/s` median / `38.70 tok/s` peak)**.

---

## [v3.0.0] - 2026-12-13 ([compare `v2.1.0...v3.0.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance/compare/v2.1.0...v3.0.0))

### Holistic R9700 + Dual-NUMA AVX-512BW Optimization (`docs/pass3-holistic-retrospective-v3.md`, `docs/benchmarks-v3.0.0.md`)
- **Dual-NUMA Host Pool + `2 MiB` THP + AVX-512BW `CPU-TAIL` (`core/device/aql.cpp`, `core/runtime/cputail.cpp`, `core/place/mover.cpp`):**
  - Enabled Dual-NUMA host pool splitting (`RADIANCE_DUAL_NUMA_POOL=1`) with `2 MiB` Transparent HugePages (`MADV_HUGEPAGE`) and adaptive `32 GiB` KFD lock window, eliminating single-socket NUMA-0 saturation and the `36 GiB` KFD lock cliff (cold boot cut `143s -> 88–96s`).
  - Implemented `AVX-512BW` (no AVX-512 VNNI required on Skylake-SP) `w4nl64` and `i8` routed-expert GEMV/GEMM kernels inside `CPU-TAIL` (`RADIANCE_CPU_TAIL=1`, Pass-2 tuned `RADIANCE_CPU_TAIL_THREADS=22` sustaining `136.4–138.8 GB/s` across 12 DDR4 channels at `469–493 us/layer`, `0` merge timeouts) + fixed `Mover::host_pool_ranges()` reporting.
  - Lifted single-stream decode **`3.47x`** (`10.44 -> 36.20 tok/s` median, **`39.99 tok/s`** peak), `c=2` aggregate **`2.73x`** (`10.73 -> 29.33 tok/s`), and `10/10` IQ average **`2.88x`** (`10.86 -> 31.34 tok/s`, `39.55 tok/s` peak).
- **GPU Graph Fusion & `32`-Token Decode Arena Lending (`arch/bailing_hybrid/bailing_hybrid.cpp`, `libr4d/r4d_fused_quant.hip`, `libref/ref_quant.cpp`, `core/engine_bringup.cpp`):**
  - Added native `act="silu_step"` (`ACT == 4`) to `gated_had_quant_i8g`, enabled `LayerFold` + `ar_rmsnorm_had_quant_i8g` across all 72 trunk layers (`add` ops cut `146 -> 3`), fused `LingMla` `q_a_norm` via `NormQuantPair`, hoisted `shared_one` into a single `fill` per pass (`69 -> 1`), and enabled `RAD_CHAIN_ALWAYS`.
  - Added `32`-token decode arena probe + `shrink_decomp` (`shape[0] = 1` when `max_tok < 64`), shrinking decode arena from **`739.02 -> 138.94 MiB/card`** and lending **`7.03 GiB` (`1,862` slots/card)** back to the VRAM expert slab (`5,365` total decode resident slots/card including `740` KV-lent slots).
- **Native RDNA4 KDA Kernel & Multi-Output IQ8R GEMM (`libr4d/r4d_kda.hip`, `libr4d/r4d_gemm_i8a8.hip`, `libr4d/r4d_rows.cpp`):**
  - Implemented native `libr4d/r4d_kda.hip` (`kda_update_k128_v128_bf16`) with Wave32 DPP reductions, non-temporal `128x128` state loads/stores (preserving `64 MiB` MALL for active VRAM experts), and `r4dchain` AQL chaining (`0 B` scratch spills, `0 B` LDS, `46–95` VGPRs), promoting all `126` KDA bands out of `libgeneric` (`libgeneric` cut `568 -> 425`, `-25.2%`).
  - Added `gemm_iq8r_multi_m16` (`group=256`) fusing `LingKda::op_qfg` (`{qkv, forget, gate}`) and `LingMla::op_qb` (`{q_rope, q_nope}`) at `T <= 16` (`-136` GEMM launches/pass; total trunk decode pass dispatches cut `~2,191 -> 1,762`, `-19.6%`).
- **Zero-Spill `r4d_mla.hip`, `128`-Bit Coalesced `i8` Page Path, Prefill Acceleration & Upstream `v2.9` Ports (`libr4d/r4d_mla.hip`, `libgeneric/gen_model_kv_rope.hip`, `libquant/lq_{tcq,ggml}_gpu.hip`, `libr4d/r4d_gemm_{iqr,mxfp4a8_tiled,w4a8_prefill}.hip`):**
  - Eliminated `attend_paged_tile<false, int8_t>`'s `uint16_t held[64]` register spill (`256` VGPRs / `116 B` spill -> **`146` VGPRs / `0 B` spill**) using `16 KiB` LDS `keys_t`, single `32`-bit aligned `f16_scale_pair` `(ks, vs)` load/store, and a zero-ABI-break `128`-bit coalesced `9,280 B` (`580 x uint4`, `64 B`-aligned) page fast path -> **`130.1K` decode jumped `11.05x` (`0.75 -> 8.29 tok/s`)**.
  - Unclamped `8,192`-token prefill chunks (`checkpoint-interval: 8192`, `prefill-tail-snapshot: off`) + `tp-wire: wht6` (`exact_rows = 15` keeps decode bit-exact `bf16` while compressing prefill TP2 all-reduce `2.67x`) -> **`2.0x–2.45x` faster true 0%-cached cold prefill** (`698.4 tok/s` at 19.6K, `659.2 tok/s` at 33.9K, `609.0 tok/s` at 67.7K, `472.1 tok/s` at 130.1K; `12/12` cold & warm NIAH PASS; `4.33–5.12 s` warm TTFT).
  - Ported upstream `v2.7–v2.9` fixes: `hip_submit_mu()` multi-GPU deadlock fix in `lq_tcq_gpu.hip`/`lq_ggml_gpu.hip`, `r4d_gemm_iqr.hip` chain flag, and 64-bit `size_t` byte offsets in `r4d_gemm_mxfp4a8_tiled.hip` & `r4d_gemm_w4a8_prefill.hip`.
- **Rust CLI Port, Multi-Threaded Host Caches & Python Concurrency (`crates/rad-tools/src/rad_schemas.rs`, `crates/rad-sched/src/suffix.rs`, `core/server/adapters.h`, `core/runtime/issue.cpp`, `scripts/`):**
  - Ported the last pure-C++ CLI checker (`tools/rad_schemas.cpp`) into Rust (`crates/rad-tools/src/rad_schemas.rs`, linked via `rad_simd` without `rad_core`, 4 unit tests).
  - Added `DigitVocabTable` + stride-1 arithmetic progression predictor (`RADIANCE_SAM_PROGRESSION=1`) in `crates/rad-sched/src/suffix.rs`, multi-threaded `TokenizerBridge::prewarm_token_caches()` (`O(1)` lock-free SSE detokenization lookup) in `core/server/adapters.h`, and `t.pend` back-dedup in `core/runtime/issue.cpp`.
  - Upgraded `scripts/bench_verbosity_iq.py` (thread-local persistent `http.client` keep-alive + `--concurrency N`) and `scripts/expert_stats_report.py` (single-sort `analyze_counts` + `ThreadPoolExecutor` `--workers`), and fixed `scratch/bench_ling32.py` byte-0 nonce so `cold_cached_tokens == 0` is strictly enforced.
  - Baked `RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_CPU_TAIL=1`, `RADIANCE_CPU_TAIL_THREADS=22`, and `RADIANCE_SAM_PROGRESSION=1` into `Dockerfile` `ENV`.

### Verified
- `cargo test --offline --workspace` (`0` failures across all 15 crates), `audit_cpu_isa.py build-hip` (`0` violations across 7 binaries + `librad_rust.a`), `llvm-readelf --notes` (`0` scratch spills on `r4d_kda.hip.o` & `r4d_mla.hip.o`), `cputail_test` (`13/13`), `ops_doc` PASS, `bailing_hybrid_arch_test` (`15/15`, `9,741` checks), `rad-schemas libr4d.so libgeneric.so` (`12` shared, `0` conflicts).
- `verify_ling32_gpu.py` `9/9`, `bench_verbosity_iq.py --reasoning-effort low` **`10/10` (`30.84–31.34 tok/s`, peak `39.55 tok/s`)**, `ab_decode` **`36.20 tok/s` median / `39.99 tok/s` peak**, `bench_step3a.json` **`12/12` true 0%-cached cold & warm NIAH through `130,106` tok** (`472–698 tok/s` cold prefill, `8.29 tok/s` 130.1K decode, junction `51–58°C`), and **Terminal-Bench Core (`ling32_tb13_v300`): `8/13` (`61.54%`, `write-compressor` flipped `FAIL -> PASS`, tying `Qwen3.8-Next` `8/13` and beating `DeepSeek-V4.1-Flash-1017` `5/13` in `2h20m` at `21–36.7 tok/s` live multi-turn decode)**.

---

## [v2.1.0] - 2026-12-13

### Pass 2 Retrospective & Fixes (`docs/pass2-retrospective-v2.md`)
- **Lossless per-row scaled `i8` MLA KV cache (`kv-cache-dtype: i8`):** Implemented `r4d_rad_mla_attn_paged_i8kv`, `r4d_rad_mla_attn_paged_tile_i8kv`, and `r4d_rad_mla_expand_paged_i8kv` (`libr4d/r4d_mla.hip`, `libr4d/r4d_plugin.h`, `libr4d/r4d_rows.cpp`, `libr4d/r4d_shapes.cpp`, `kernelcommon/rad_gpu_shapes.h`, `libref/ref_mla.cpp`, `libref/ref_shapes.cpp`, `arch/bailing_hybrid/bailing_hybrid.cpp`) matching `gen_rad_kv_store_i8` (`580` bytes/row = `[0..287]` scaled by `ks`, `[288..575]` scaled by `vs`). Cuts KV pool from `6.13 -> 3.34 GiB/card` (`5.66 KiB/tok`) and lifts resident routed experts from `7.72 -> 10.45 GiB/card` (`2007 -> 2768` slab slots) while restoring full reasoning fidelity where unscaled `fp8_e4m3` failed `linux_cmd`.
- **Coalesced 32-bit tile load path (`libr4d/r4d_mla.hip`):** Added 4-byte-aligned `uint32_t` loads + `bf16x2_rne` packing inside `attend_paged_tile<false, int8_t>`, boosting `130,088`-token cold prefill `+49%` (`388.6 -> 579.5 tok/s`, TTFT `334.74s -> 224.47s`) and `130.1K` decode `+75%` (`0.75 -> 1.31 tok/s`).
- **R9700 runtime ENVs baked into `Dockerfile`:** Added `GPU_MAX_HW_QUEUES=1`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_HOST_WAIT_SPIN_US=150`, and `RADIANCE_KFD_PREFLIGHT=1` to `FROM scratch` defaults so bare `docker run` matches systemd (`143s` boot and `10.44 tok/s` decode vs `327s` and `8.98 tok/s`).

### Profiling & Empirical Findings
- **`--profile-ops` breakdown (`v2.0.0`):** `moe_gemm_q` = `89.91%`, `gemm_nt_q` = `3.68%`, `kda_update` = `1.61%`, `all_reduce` = `1.21%`, `logits_gemm` = `0.49%` (skipped `lm_head` quantization as `< 5%`).
- **Speculative depth A/B (`bf16` KV):** Kept `num-speculative-tokens: 3` (`10.36 tok/s` median vs `9.42` at depth `4` and `9.66` at depth `5`).

### Verified
- `cargo test --offline --workspace` (`0` warnings/failures), `build-hip` CTest (`249/249` passed; standalone `hostbench_test_perf` `2.55s` & `trigger_test` `0.31s` passed), `r4d_emu_mla` `i8kv` (`0` diff on `pow2` & `expand`), `bailing_hybrid_arch_test`, `audit_hip_spills` (`0` spills on `int8_t` kernels), `audit_cpu_isa` (`0` violations), and GPU `r4d_selftest` (`537` rows, `0` failures).
- `verify_ling32_gpu.py` `9/9`, `bench_verbosity_iq.py` **`10/10` (`4491` tokens, `10.86 tok/s`, `linux_cmd` PASS)**, `ab_decode.py kvi8` **`10.44 tok/s`**, `bench_ling32.py` **100% cold & warm NIAH through `130,088` tok** (`968.8 tok/s` `33.9K` prefill; `11.35 tok/s` `c=2` agg), and **Terminal-Bench Core (`ling32_tb13_v210`) `7/13` (`53.85%`)** (`11.4–12.6 tok/s` live turns). Details: `docs/benchmarks-v2.1.0.md`.

---

## [v2.0.0] - 2026-12-12

### Added & Changed
- **IQ8R KDA projections** (`data/recipes/ling-3.2-flash-iq8rkda-w4nl64.recipe`): `attn_qkv/forget/gate/output` of the 63 KDA layers move from BF16 to IQ8R. Static weights `14.22` -> `8.36 GiB` per card; resident routed experts `1.7` -> `7.72 GiB`.
- **MTP layer 72 pinned in VRAM** (`core/place/planner.cpp`): `blk.72.*` (layer >= `meta.n_layers` with a declared drafter) is ranked ahead of trunk experts. Test: `draft_layer_past_n_layers_pins_ahead_of_trunk`.
- **Thinking controls:** `reasoning_effort` maps to `thinking_token_budget` (`crates/rad-server/src/oai.rs`); `RADIANCE_THINK_SOFT_CLOSE_FRAC` closes `<think>` at the next newline past a fraction of the budget (`core/sample/sampler.cpp`, `crates/rad-sample`).
- **Optional FP8 E4M3 MLA latent cache** (`kv-cache-dtype: fp8`) with `r4d_rad_mla_attn_paged_fp8kv`, `..._tile_fp8kv`, `r4d_rad_mla_expand_paged_fp8kv`, plus optional f16 KDA state (`state-cache-dtype: f16`). Opt-in: it degrades reasoning quality.
- **TP2 weight prefetch beside the all-reduce** on KDA, MLA and dense layers (`arch/bailing_hybrid/bailing_hybrid.cpp`).
- **Schema:** optional `kv_dtype` declared on `mla_attn_paged` and `mla_expand_paged` (`abi/rad_op_schemas.h`, `docs/OPS.md`).

- **Dockerfile default (`FROM scratch` runtime `ENV`):** Added `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75` (`RADIANCE_MOE_NT_LOAD` stays `0`).

### Rejected after measurement
- `RADIANCE_MOE_NT_LOAD=1` halves decode (`5.59` vs `10.69 tok/s`); `RADIANCE_LOGITS_NT_LOAD`, `RADIANCE_GDN_RU_NT_MB`, `state-cache-dtype f16` are within noise; `max-num-batched-tokens: 4096` cuts 34K prefill by 40%.

### Verified
- Rust workspace `-D warnings`, host and HIP CTest (`251/252`; `trigger_test` passes standalone), `audit_hip_spills` (0 on edited kernels), `audit_cpu_isa` (0), `r4d_selftest` (0 failures).
- `verify_ling32_gpu.py` 9/9, needle retrieval correct to `130.1K`, decode `8.81` -> `10.36 tok/s`, verbosity `9/10` -> `10/10` with `-41%` tokens.
- **Terminal-Bench Core 0.1.1 (`ling32_tb13_v200`):** **`7 / 13` (`53.85%`)** in a single full 13-task run (vs `v1.0.0` `6/13` with `6` timeouts and `DeepSeek-V4.1-Flash-1017` `5/13`), cutting timeouts to `2`. Details: `docs/benchmarks-v2.0.0.md`.

---

## [v1.1.0] - 2026-12-11

### Pass 2 Retrospective & Fixes (`docs/pass2-retrospective.md`)
- **Unclosed-`<think>` Standalone JSON Recovery (`crates/rad-text/src/chatparse.rs`, `Dockerfile`):** Added `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1` (opt-in via env, off in raw ABI unit defaults) + `is_balanced_json_object` / `promote_unclosed_think_json` in `ReplyStream::finish`. When a model omits `</think>` on an implicit open think block and writes a complete balanced `{...}` JSON object inside `reasoning` with empty `content` and `tool_calls`, non-streaming replies promote `reasoning` -> `content` cleanly.
- **Unblocked `4096`-Token Prefill Chunks (`radiance.yaml`):** Raised `checkpoint-interval` from `2048` -> `4096` so `max-num-batched-tokens: 8192` uses `4096`-token prefill chunks instead of silently capping at `2048`. Documented `arch/bailing_hybrid/bailing_hybrid.cpp:923` `bf16`-only KV requirement (`kv-cache-dtype: i8` rejected as `RAD_E_UNSUPPORTED`).
- **Agent Turn Timeout Prevention (`radiance.yaml`):** Lowered default `thinking-token-budget` from `24576` -> `4096` so multi-turn Terminus-2/agent turns stay inside LiteLLM's `600s` HTTP client ceiling without spawning overlapping background retry streams.

### Verified (`v1.1.0` Gates, Live Benchmarks & TB13 Pass 2 Retry)
- **Build & Audit Gates:** `15/15` Rust crates (`RUSTFLAGS="-D warnings"`), `build-host`, `build-hip`, `172/172` CTest (`3` skipped) + `11/11` `RAD_TEST_CPU_BUDGET=0` tests, `audit_cpu_isa.py build-hip` (`0` violations), `verify_ling32_cpu_oracle.py` (`5/5`), and `docker/build.sh -J 8 -B 10 -E dashboard_page` (`0` CTest failures).
- **Live Dual-R9700 Benchmarks (`docs/benchmarks-v1.1.0.md`):**
  - Boot 3 (`ling32-radiance.service`): `146.52 s`, `0` warnings, `0` host-only GEMMs, `chunk geometry ... prefill chunks of at most 4096`.
  - Cold prefill speedup vs `v1.0.0`: **`+37.2%`** @ `4.2K` (`356.0 tok/s`), **`+38.4%`** @ `19.6K` (`569.4 tok/s`), **`+45.2%`** @ `33.9K` (**`741.6 tok/s`**, **`3.95×` vs `rc1`**), **`+41.2%`** @ `67.7K` (`719.3 tok/s`), **`+32.3%`** @ `130.1K` (`619.9 tok/s`), `100%` cold & prefix-cached NIAH recall (`max 89.0°C` junction).
  - `verify_ling32_gpu.py` `9/9` PASS; `c=2` agg `9.17 tok/s`; warm `c=1` MTP `pos0 = 74.17%`; SVG `6.92 s`.
- **Terminal-Bench Pass 2 Retry (`ling32_tb13_v110_retry` across the `6` `v1.0.0` `agent_timeout` tasks):** **`password-recovery` flipped `agent_timeout -> PASS` (`2/2`)** -> combined verified TB13 **`7 / 13` (`53.85%`)** vs `DS4.1-1017` `5/13` (`38.46%`); timeouts cut `6 -> 3`; `write-compressor` jumped `0/3 -> 2/3` and `vim-terminal-task` jumped `0/5 -> 4/5` (`failure_mode=unset`).

---

## [v1.0.0] - 2026-12-11

### Added & Changed (Ling-3.2-Flash Uncensored + Affinity/Upstream Ports + `gfx1201` Tuning)
- **Ling-3.2-Flash (`bailing_moe_v3_vl`) End-to-End Enablement & Recipes:**
  - Configured [`OpenUncensored/Ling-3.2-flash-Uncensored`](https://huggingface.co/OpenUncensored/Ling-3.2-flash-Uncensored) (`72` main layers [`60` KDA linear + `12` MLA] + Layer-`72` `GlmMtp`, `512` routed + `1` shared expert, `qwen3_moe_vit` vision tower + `linear_proj.{0,2}`) via `data/recipes/ling-3.2-flash-iq8r-w4nl64.recipe` and `ling-3.2-flash-iq8r-iqr-v4.recipe`.
  - Audited `docs/ling32-spec/SPEC.md`, `docs/affinity-patch-audit.md`, and `docs/related-engines-audit.md` across Affinity (`v1.0.0–v6.10.0`) and upstream `v2.7–v2.9` / peer engines (`Strata`, `llama.cpp`, `SGLang`, `radiance-hy4flash`).
- **Batch 1 — Core Runtime, Startup & Upstream `v2.7–v2.9` Ports:**
  - `aql.cpp` / `rad-io/table_copy.rs` 44 NUMA-0 threads for faster pinned pool copy & staging; upstream `v2.6.0..upstream/main` fixes across `mover`, `stage`, `ckpt_store`, `paging`, `cputail`, `device` DMA/XP wait, `hostarena` `pin`/`deferred_free`, `kvtier` livelock prevention, `ctx`/`issue` `lane1_slot` & `kvstage_drain`, `engine`/`engine_bringup`, `rad-place/heat.rs` `find_next_cold`, `rad-kld`/`rad-format` debug overflow guards, and `bailing_hybrid` `yarn_from`.
- **Batch 2 — `gfx1201` Kernels (`libr4d`):**
  - `r4d_mla.hip`: `expand_kv_wmma` & `expand_rows_wmma` (`96–128` VGPRs, `0` spills) + `__attribute__((amdgpu_waves_per_eu(8, 16)))` on `attend` (`64` VGPRs, `0` spills) and `merge` (`45` VGPRs, `0` spills).
  - `r4d_moe_iqr.hip`: IQR kernel optimizations (`0` spills on edited kernels).
  - `r4d_fused_quant.hip`: Added `NARROW_TOK` fast dispatch (`M <= 64 && !ch && !wide && nkb >= 2 && M * nkb <= 1024`, `32` VGPRs, `0` spills).
- **Batch 3 — Wave C Rust Crates (`rad-sched`, `rad-sample`, `rad-text`) & Container Defaults (`Dockerfile`):**
  - `rad-sched/src/step_cost.rs`: `RADIANCE_SPEC_RECOVERY_V2=1` (fast downward recovery + neighbor rescaling `|k2 - k| <= 4`, stale wide-`q` `+35.0 ms` ceiling, excluding `< K_CLIP_AFTER` upward clipping so genuine slow transitions calibrate cleanly) and `RADIANCE_SPEC_QUAD_PRIOR=1` (`1.0 + 0.08*q + 0.006*q*q` baked into container ENV).
  - `rad-sched/src/suffix.rs`: `SuffixGate` V2 (`RADIANCE_SUFFIX_GATE_V2=1`) with adaptive match tightening, exponential cooldown (`2,4,8,16`), `proven_verbatim_relock`, and `sfx_burst_max=12`.
  - `rad-text/src/chatparse.rs`: Added `split_thinking_fallback` for Ling-3 `<tool_call>NAME\n<arg_key>...<arg_value>...</arg_value></tool_call>`.
  - `rad-sample/src/{accept,sampler}.rs`: Added `ThinkFreezeParams` (`RADIANCE_THINK_FREEZE_BREAKER=1`, `FREEZE_DISTINCT=56` wired to `force_close`), `RADIANCE_DRY_GEN_ONLY=1` (`Dockerfile` ENV), `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1`, and opt-in `CactusParams`.

### Verified (`v1.0.0` Gates & Live Benchmarks)
- **Build & Test Gates:** All `15` Rust crates pass `RUSTFLAGS="-D warnings" cargo test --offline --workspace --release`; `audit_cpu_isa.py build-hip` reports `0 violation(s)` across `7` targets; `verify_ling32_cpu_oracle.py` `5/5` PASS; `0` HIP register spills on all modified/Ling-3.2 hot kernels; `docker/build.sh -J 16 -B 5 -E dashboard_page` passed cleanly (`0` CTest failures).
- **Live Dual-R9700 (`v1.0.0`, `docs/benchmarks-v1.0.0.md`):**
  - `verify_ling32_gpu.py` `9/9` PASS (`0` warnings, `0` host-only GEMMs, Think-OFF/ON, Vision PNG+SVG, `<tool_call>`, uncensored assembly reply, `524,304` KV tokens).
  - Warm `c=1` decode **`9.59 tok/s`** (`MTP pos0 = 72.88%`); `c=2` **`9.02 tok/s`** agg; Vision PNG **`5.69 s`**, SVG **`7.23 s`**.
  - Context scaling (`100%` cold & warm NIAH recall `0.6K–130K`): up to **`510.7 tok/s`** cold prefill (`33.9K`, **`+2.72×` vs `rc1` `187.6`**) and **`468.5 tok/s`** at `130.1K`, with warm prefix-cached TTFT **`3.57–5.30 s`** (**`59.4×`** speedup at `130.1K`). Peak junction `85.0°C`.
- **Terminal-Bench Core 0.1.1 (13 tasks, `terminus-2`, `1800s` budget):** **`6 / 13` (`46.15%`)**, outperforming `DeepSeek-V4.1-Flash-1017` (`5 / 13`, `38.46%`).

---

## [v3.0.0] - 2026-12-09

### Added & Changed (Qwen3.8-Flash-Next Uncensored IQR-V4 Configuration + Radiance v3.0.0 Engine)
- **Dedicated `qwen3.8-next-flash-uncensored-iqr-v4.rad` Configuration & Deployment (`deploy/qwen38-radiance/`):**
  - Tuned for [`StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4) (`113.32 GiB` `RAD2`, `qwen4exp`, 48 layers, 512 routed experts top-10 + 1 shared, protected BF16 outliers, native MTP-3 + vision tower).
  - **512K Context via YaRN 2x (`rope-scaling: yarn:2`, `max-model-len: 524288`):** Extends native `262,144` context to `524,288` tokens at load time without reconverting `.rad`.
  - **High-Precision `i8` QSA KV Cache (`kv-cache-dtype: i8`, `state-cache-dtype: f32`):** Allocates `7.58 GiB/card` = `1,048,604` KV tokens (`2.0 × 524,288` slots) under `max-num-seqs: 2`, lending up to `7.36 GiB/card` back to routed experts while idle (`18.41 GiB/card` base experts). Confirmed `fp8` KV is unavailable for paged QSA (`head_dim=256, gqa=12`) in `libr4d`, and `i8` (`7`-bit mantissa + per-(token, head) `f16` scale) preserves higher attention accuracy.
  - **Smartest Reasoning & Anti-Repetition Profile:** `tp-wire: exact`, `reasoning-effort-map: high=xhigh`, `thinking-token-budget: 24576`, `presence-penalty: 0.35`, `min-p: 0.01`, and DRY (`0.5@1.75`, `allowed-length: 4`, `penalty-last-n: 2048`, `dry-sequence-breakers: ["\n",":","\"","<",">","="]`).
  - **Host RAM Offload & Prefix Caching:** `host-pool-mib: 65536`, `embedding-placement: ram`, `vision-tower-placement: ram`, `ngram-placement: ram`, `prefix-cache-mib: 32768` (`~2.28M` cached tokens), `checkpoint-slots: 64` (`7.05 GiB`), `prefix-cache-save: /models/pcache-qwen38.bin`, and `data/recipes/qwen4exp-iqr-v4.recipe`.
- **Legacy vLLM / R9V Optimization Audit (`docs/LEGACY_REPOS_AUDIT.md`):**
  - Audited `drwolfen/radiance-vllm-r9700` (`v0.11.0`) and `drwolfen/radiance-vllm-qwen4exp` (`R9V v0.4.4-radiance.1`), documenting already-surpassed optimizations, `max-num-seqs: 2` under `expert_tiered`, and the `planner.cpp` / `engine_bringup.cpp` `--expert-pin-top` + `--copyless-residents` host-copy deduplication finding.
- **Inherited Radiance `v3.0.0` Rust Host/Tools Rewrite & `gfx1201` Kernel Optimizations:**
  - **14 Rust domain crates + `rad-ffi` (`90,925` LOC / `2.94 MB` = `25.5%` authored host bytes / `34.0%` host LOC):** Stripped dead `RAD_WITH_RUST` C++ fallbacks (`-3,089` LOC across 45 `core/` files), wired `rad-tools`, zero-alloc NFC, bounds-free hash, Muła `VPSHUFB` base64, and bounded GBNF thread pool.
  - **RDNA4 (`gfx1201`) Tuning (`libr4d`, `libgeneric`, `libhalo`, `arch/common`):** Locked `RADIANCE_MOE_NT_LOAD=0` & `RADIANCE_LOGITS_NT_LOAD=0` for 64 MB Infinity Cache retention, selective `RADIANCE_GDN_RU_NT_MB=16`, Wave32 coalesced RoPE/attn, dead HC alloc removal + `fmaf`, PLE zero-bounce `b_embd` + vectorized `embed_lookup_q_bf16`, `dmt=4` 64-row MoE prefill tile, NUMA-0 2 MiB THP staging (`RADIANCE_PLE_NUMA_THP=1`), bounded pre-futex AQL wakeup spin (`RADIANCE_HOST_WAIT_SPIN_US=150`), and KFD preflight (`RADIANCE_KFD_PREFLIGHT=1`).
- **Docker Packaging (`Dockerfile`):**
  - Reproducible `FROM scratch` multi-stage build (`ROCm 10.1.0-full`, `FFmpeg 8.1.3`, `Rust 1.99.0`) with `org.opencontainers.image.*` OCI metadata linked to `drwolfen/qwen3.8-flash-next-r9700-radiance`.

### Verified (`v3.0.0` Gates & Live `qwen3.8-flash-next-uncensored`)
- **Engine Gates:** All 15 Rust crates pass `RUSTFLAGS="-D warnings" cargo test --offline --workspace --release`, `audit_cpu_isa.py --mode portable` `0` violations across 7 targets, `239/239` CPU CTests (`0` failures), `8,644` multi-bundle `.hip_fatbin` kernels (`0` normalized spill regressions).
- **200K / `seqs=8` Baseline Suite (`i8` KV, `tp-wire: exact`, `state-cache-dtype: f32`):** Decode `c1` **`236.94 tok/s`**, `c4` **`459.75 tok/s` agg** (`114.94 tok/s` per stream), `cardclock` **`215.9 tok/s` eng** (`10.81 ms/step`, `accept 0.498`), cold prefill `4K / 16K / 64K` **`3,636.3 / 4,122.0 / 4,178.9 tok/s`**.
- **Live 512K YaRN-2x / `seqs=2` Production Verification:** Cold load `95.81 s`, zero warnings/errors, `max_model_len=524288` on `:8000`, smoke check (`YARN512_OK`, `draft_n=6`, `draft_n_accepted=4`), live multi-turn `132K–138K` context agent/tool/vision sessions at **`197.1–265.8 tok/s`** (`TTFT 1.26–1.92 s` on warm prefix cache).
