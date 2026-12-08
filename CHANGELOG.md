# Changelog

All notable changes to `qwen4-35b-a3b-r9700-radiance` (fork of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) `v2.6.0` tuned for dual AMD Radeon AI PRO R9700 `gfx1201` + dual Xeon Platinum 8160 AVX-512 hosts).

## [v3.0.0] - 2026-12-08

### Added & Changed (`gfx1201` Kernel Optimizations + Full Host & Tools Rust Rewrite)
- **Full Host & Tools Rust Rewrite (`crates/`, 14 domain crates + `rad-ffi`: `90,925` LOC / `2.94 MB` = `25.5%` authored host bytes / `34.0%` host LOC, `5.4%` repo-wide / `6.7%` excl. `.hip`):**
  - Stripped `-3,089` lines of dead `RAD_WITH_RUST` C++ fallback code across 45 `core/` files and linked `rad_simd` directly to `rad-avx-check`.
  - Unconditionally wired Phase 3A modules (`rad-format`, `rad-sample`, `rad-text`, `rad-kld`, `rad-place`, `rad-mem`, `rad-sched`, `rad-diag`, `rad-server`, `rad-mm`), deleting >10K duplicated C++ LOC.
  - Completed Phase 3B ports (`config.cpp` -> `rad-core::config`, `tokenizer_regex.cpp`/`chatparse.cpp` -> `rad-text::{regex,chatparse}`, `sampler.cpp` -> `rad-sample::sampler`, `diagnose.cpp` -> `rad-diag::diagnose`, `oai.cpp`/`fleet.cpp` -> `rad-server::{oai,fleet}`) with 200K iterative JSON drop/validate, `CHAT_DELTA_SCRATCH` (`<500 ns/piece`), and `think_only`/`after_no_block` parity fixes.
  - Added `crates/rad-tools` porting pure-host tool implementations (`rad_info`, `rad_gbnf_check`, `rad_chatparse`, `rad_tokcheck`, `rad_sidecar`, `rad_add_vision`, `rad_yaml`, `kbench_core`, `kfixture`, `opshapes`).
- **`gfx1201` Cache, Wave32 & Memory Optimizations (`libr4d`, `libgeneric`, `libhalo`, `arch/common`):**
  - **Batch 2A (L2 / 64 MB Infinity Cache retention):** Locked `RADIANCE_MOE_NT_LOAD=0` (`r4d_moe.hip`), `RADIANCE_LOGITS_NT_LOAD=0` (`r4d_logits_gemm_i8.hip`), `RADIANCE_GDN_RU_NT_MB=16` (`r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`; `-0.16 ms` at `c1` and `-0.22 ms` at `c4` vs `NT_MB=0`), and reverted `r4d_lm_row.h` stride to `(used + 15) & ~(int64_t)15`.
  - **Batch 2B (HC, Wave32 RoPE/Attn, PLE zero-bounce):** Dropped dead `.plain.q8`/`.plain.s8` allocs and global stores in `rad_block_hc.h`, `r4d_hc_bf16.hip`, `halo_hc_read.hip`; added `gen_lds_barrier()`, hoisted `inv_k`/`inv_v`, and coalesced `uint32_t` stores in `gen_qk_norm_rope_gate.hip` + `ldg_u16`/`GPREV4` in `r4d_attn_{decode,prefill}_h256_gqa6.hip`; vectorized `embed_lookup_q_bf16` (`V=16`) and marked `b_ids_dev` + `b_embd` as `RAD_BUF_PERSIST` in `rad_block_ple.h` + `issue.cpp` while keeping `--ngram-placement disk/ram` liveness intact (updating 8 `qwen4exp_fp8` graph hashes in `tests/arch_test.cpp`).
  - **Batch 2C (MoE prefill tile & HC `fmaf`):** Enabled `dmt=4` 64-row down prefill tile for `i8a8h` (`W4==0 && I8`) in `r4d_moe.hip` and converted `r4d_hc_bf16.hip` accumulators to `fmaf`.
  - **Pass 2 Prefetch A/B (`libr4d/r4d_prefetch.hip`):** Evaluated `TH_LOAD_NT_HT` (`global_load_b128 ... th:TH_LOAD_NT_HT` with explicit `"+v"` pointer operands for zero register aliasing); seeded `--seed 42` `cardclock.py` measured `+0.11 ms` slower `c1` step time (`7.89 ms` vs `7.78 ms` in `v2.0.0`), so `r4d_prefetch.hip` retained cached `p[i]` to warm both L0 and Infinity Cache.
- **Release Infrastructure & Charts (`Dockerfile`, `.gitattributes`, `scripts/gen_perf_charts.py`, `docs/assets/*.svg`):** Added OCI source/url labels, marked generated C++ UCD/UI tables with `linguist-generated=true`, annotated the **Reasoning & Anti-Loop Change** transition on SVG progression charts, and archived `v300_*` / `kld_v300_*` benchmark runs in `docs/benchmarks/`.

### Verified (`v3.0.0` Final Gates & Benchmarks)
- **CPU / Build / ELF Gates:** All 15 Rust crates pass `RUSTFLAGS="-D warnings" cargo test --offline --workspace --release`, `audit_cpu_isa.py --mode portable` passes with `0` violations across 7 targets, `239/239` CPU CTests pass (`0` failures; 8 device-only skipped without GPU), `chain_scalar_audit` passes (`1007.73 s`), and multi-bundle `.hip_fatbin` scan across all 8,644 kernels shows `0` normalized spill regressions vs `v2.0.0`.
- **GPU Correctness & Quality:** Targeted `r4d_selftest` suite passes (`8` cases `rc=0`, `moe_gemm_i8a8` expected `rc=2`), `--autodiagnose` `4/4` PASS (`op_oracle 128/128`), and `kld-ref` (`docs/benchmarks/kld_v300_final.json`, 1,157 pos) holds bit-exact BF16 parity (`0.018040` mean KLD / `0.002405` median / `96.456%` top-1 / `3.7042` PPL `x0.9888`).
- **Performance (`docs/benchmarks/v300_final*.json`, Smart `exact` + DRY):** Cold load **`17.4 s`**, 248K GBNF vocab index **`64 ms`** (`-32%` vs `v1.2.0`), seeded `--seed 42` `cardclock c1` beats `v2.0.0` at equal clocks (**`7.70 ms` step / `284` median tok/s** vs `7.78 ms` / `281 tok/s`), `bench c1` **`313.20 tok/s`**, `c4` **`590.44 tok/s`**, `16K / 64K / 250K` cold prefill **`11,275.9 / 11,406.7 / 10,719.5 tok/s`** (`+5.1%` at `250K` vs `v2.0.0` Smart), and `250K` warm TTFT **`0.180 s`** (all needle checks `True`).

## [v2.0.0] - 2026-12-08

### Added (Host C++ -> Rust Rewrite + Pass 2 Optimizations)
- **Rust workspace (`crates/`, 13 domain crates + `rad-ffi`, `176/176` Cargo tests):** Ported host CPU subsystems to safe/runtime-dispatched Rust linked via static `librad_rust.a` and `core/rad_rust_ffi.h`, keeping all GPU/HIP kernels in C++/HIP (`libr4d.so`):
  - `rad-core`: CPU ISA runtime detection (`RAD_CPU_ARCH=portable`), FNV-1a/monotonic utilities, NUMA helpers, row thread pool, stallwatch.
  - `rad-simd`: SSE4/AVX2/AVX-512 SIMD primitives with explicit `#[target_feature(...)]` runtime dispatch (zero global `-C target-cpu=native`), verified `0` violations under `scripts/audit_cpu_isa.py --mode portable`.
  - `rad-io`: `direct_file`, `table_copy`, `table_share`, `machine_key`.
  - `rad-format`: `encoding` + FWHT, `imatrix`, `radfile`, `recipe`, `safetensors`, `torch_zip`, `tunecache`.
  - `rad-text`: `bpe`, `norm` (NFC quick-check & UCD), `regex`, `tokenizer` (segment cache + UTF-8 sanitize), `chat`.
  - `rad-sample`: `sampler`, `mirostat`, `gbnf_trie` (parallel vocab index & trie builder).
  - `rad-sched`, `rad-mem`, `rad-place`, `rad-server`, `rad-mm`, `rad-kld`, `rad-diag`: speculative scheduler/step-cost/replay, host arena/parcel/prefix chain hash, placement xstats, partial JSON & metrics, Lanczos image/audio resampler, KLD scoring, sysinfo/checks.
- **Pass 2 Rust Optimizations (`perf(v2.0.0-p2)`):**
  - `crates/rad-text/src/norm.rs`: added `NfcQuick::apply_slice` zero-allocation fast-path so `rad_rust_nfc_quick_apply` avoids copying already-NFC input buffers (`encode no normaliser` `75.2–77.2 MB/s`, `encode full` `55.0–55.1 MB/s`).
  - `crates/rad-mem/src/prefix.rs`: rewrote `chain_block_hash` main loop with `toks.chunks_exact(8)` to eliminate per-token bounds checks (`0.86 -> 0.38–0.39 ns/tok`, `0.05 ms` per 128K prompt).
  - `crates/rad-simd/src/{avx512,avx2}.rs`: replaced 4 serial threshold comparisons with Muła's `VPSHUFB` LUT + 2x AVX-512 unroll in `b64_encode_run`.
  - `crates/rad-sample/src/gbnf_trie.rs`: added capped `<=8`-thread `OnceLock<ThreadPool>` (`gbnf_pool()`) + `decode_utf8` ASCII fast-path, trimming 248K Qwen4 vocab index startup build from `90–98 ms` (`v1.2.0`) to `78–83 ms`.
- **Reproducible `FROM scratch` Docker Build (`Dockerfile`):** Added `rustup 1.99.0`, offline `cargo fetch --locked`, and `RUSTFLAGS="-D warnings" cargo test --offline --workspace --release` gate before `llvm-check.sh` and `ctest`.
- **Performance Progression Charts (`docs/assets/*.svg`, `scripts/gen_perf_charts.py`):** Added Affinity-style dark-theme SVGs (`perf-decode-progression.svg`, `perf-prefill-startup.svg`, `perf-cpu-rust-rewrite.svg`) backed by archived benchmark JSONs across `v1.0.0` → `v2.0.0`.
- **Smartest & Anti-Repetition Profile (`radiance.yaml`):** Documented `tp-wire: exact`, `reasoning-effort-map: high=xhigh` (paired with Hermes `agent.reasoning_effort: xhigh` so `enable_thinking: false` clients do not hit Jinja HTTP 400), `thinking-token-budget: 12288`, `min-p: 0.01`, `presence-penalty: 0.35`, `repeat-last-n: 128`, and DRY (`dry-multiplier: 0.5`, `dry-base: 1.75`, `dry-allowed-length: 4`, `dry-penalty-last-n: 2048`, `dry-sequence-breakers: ["\n",":","\"","<",">","="]`).

### Verified (Paired `v1.2.0` vs `v2.0.0`)
- **Host & Build Gates:** `176/176` Cargo workspace tests (`0` warnings), `audit_cpu_isa.py --mode portable` `0` violations across 7 targets, `253/253` Docker CTests (`0` failures), `0` nonzero `private_segment_fixed_size` ELF spills in `/opt/radiance/share/radiance/kernels/libr4d.so`, `4/4` `--autodiagnose` PASS (`op_oracle 128/128`).
- **KLD vs BF16 Reference (`docs/benchmarks/kld_v200_final.json`, 1,157 pos):** `0.018040` mean / `0.002405` median / `96.456%` top-1 / `3.7042` PPL (`x0.9888`) — bit-exact with `v1.2.0`.
- **GPU Performance & Startup (`docs/benchmarks/v200_final*.json`):** Cold `load_seconds` `18.651 s -> 18.012 s`; `250K` cold prefill `11,006.2 -> 11,324.3 tok/s` (`0.229 s` warm); `cardclock c1` `269.4 -> 279.7 tok/s`; `c4` `661.61 tok/s` (`14.34 ms/step`, `busy 0.998`, `host gap 0.03 ms`); `5/5` functional checks PASS.
- **Smartest Loop-Free Production Verification (`docs/benchmarks/v200_smart_*.json`):** Cold load `17.9 s`, `0` lossy TP wire steps, `c1` `292.61 tok/s` (`cardclock 282.4` eng / `278.4` win, `accept 0.413`), `c4` `563.43 tok/s` (`cardclock 593.9` eng / `592.4` win, `accept 0.402`), `250K` cold prefill `10,203.0 tok/s` (`0.255 s` warm), `5/5` functional checks PASS, `enable_thinking: false` HTTP 200 PASS, poisoned NYT Frida parallel `<tool_call>` stress test (`reason_len=13863`, `hmm_count=0`, 2 valid `terminal` calls) PASS, and Hermes `--oneshot` text/tool/vision E2E PASS.

## [v1.2.0] - 2026-12-08

### Added
- **DFlash2 adaptive `short_block` support (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp`):** Enabled `dc.short_block = 1` (`dc.short_rows = 4`, kill switch `RADIANCE_DF2_SHORT_BLOCK=0`) and `rad_drafter_short_block(b, m.df.block_lo)`. With `num-speculative-tokens: 7` and `draft-short-from: 2`, concurrency-4 decode recovers from `489.82` to `645.81 tok/s` (`+31.8%`).
- **Benchmark & KLD archive (`docs/benchmarks/`):** Added full `v120_final.json`, `v120_qsa_nt0.json`, `v120_d7_shortblock.json`, `v120_cc{1,4}.json`, `v120_d7_cc{1,4}.json`, and `kld_v120.json`.
- **Production deployment & reversible switcher:** Added systemd user unit (`qwen4-radiance.service`) and profile-backed switcher (`/home/ydj/.local/bin/switch-heavy-engine.sh`) to cleanly swap between `qwen4-radiance.service` and `deepseek-v41-affinity.service`.

### Verified & Tuned
- **Runtime tuning findings (`RADIANCE_QSA_SCORE_NT=0` in `qwen4-radiance.service`):** Disabling non-temporal hints on QSA bf16 scoring improved 250K cold prefill from `11,006.2` to `11,302.7 tok/s` (`+2.7%`) and reached `c1 = 320.06 tok/s`, `c4 = 670.26 tok/s` (`167.57 tok/s` per stream).
- **Draft depth ablation (`d=3` vs `d=7`):** Locked production `radiance.yaml` to `num-speculative-tokens: 3` (`draft-coupling: on`, `tp-wire: wht6`, `tp-wire-min-kb: 256`, `kv-cache-dtype: i8`, `ngram-placement: ram`, `max-model-len: 524288`): deterministic `cardclock c1` is `269 tok/s` (`7.69 ms/step`, `accept 0.362`) vs `218 tok/s` at `d=7` (`10.03 ms/step`, `accept 0.174`), with `c4` reaching `662.08–670.26 tok/s`.
- **Release gates:** `llvm-check.sh` PASS, `253/253` host/emulation CTests passed (`0` failures; 9 non-`gfx1201`/fixture tests skipped), `0` new/increased ELF `.hip_fatbin` spills (`522 -> 522`), `--autodiagnose` `4/4` PASS, `kld-ref` mean `0.018040` / median `0.002405` / top-1 `96.456%`.

## [v1.1.0] - 2026-12-08

### Added (Affinity Port Pass 1)
- **NUMA-bound 2 MiB THP PLE staging (`core/device/aql.cpp`, `core/format/table_copy.cpp`):** `RADIANCE_PLE_NUMA_THP=1` (`madvise(MADV_HUGEPAGE)` + `mbind` on `pinned-numa-node`) for the `19.07 GiB` PLE n-gram table in host RAM.
- **Bounded pre-futex `host_wait` spin (`core/device/aql.cpp`):** `RADIANCE_HOST_WAIT_SPIN_US=150` trims decode tail wakeup jitter (`host gap ms` down to `0.02–0.03 ms`, busy `0.997–0.998`).
- **KFD preflight diagnostics (`core/device/{aql.cpp,device.h,dispatch.cpp}`, `core/engine_bringup.cpp`):** Logs non-fatal warnings at startup when foreign `/dev/kfd` holders or missing GPU driver flags exist (`RADIANCE_KFD_PREFLIGHT=1`).
- **Speculative recovery EMA fast-down decay (`core/sched/step_cost.h`):** `RADIANCE_SPEC_RECOVERY_V2=1` prevents stale draft-cost inflation after one-off stalls.
- **Optional non-temporal QSA store toggle (`libr4d/r4d_qsa_score_bf16.hip`):** `RADIANCE_QSA_SCORE_NT`.

### Verified (Paired A/B)
- `bench_qwen4.py`: `c1` `318.19 -> 341.94 tok/s` (`+7.5%`), `c4` `618.01 -> 630.95 tok/s` (`+2.1%`), `cardclock c4` `589.8 -> 641.4` engine `tok/s` (`+8.7%`).

## [v1.0.0] - 2026-12-08

### Added
- Custom IQ8R-HQ conversion recipe (`data/recipes/qwen4-35b-a3b-uncensored-iq8r-hq.recipe`) preserving `blk.1.ple_ngram.weight` exact E4M3 scale `0x3ba8`, keeping BF16 attention + norms, IQ8R-HQ dense & routed experts, and `lm_head` i8 rows (`54.22 GiB` container with DFlash2 drafter).
- Affinity & peer engine audits (`docs/AFFINITY_PORT_AUDIT.md`, `docs/PEER_ENGINES_AUDIT.md`).
- Baseline `qwen4-radiance:v1.0.0` Docker build (`253/253` CTests) and BF16 KLD reference calibration.
