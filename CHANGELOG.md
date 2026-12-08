# Changelog

All notable changes to `qwen4-35b-a3b-r9700-radiance` (fork of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) `v2.6.0` tuned for dual AMD Radeon AI PRO R9700 `gfx1201` + dual Xeon Platinum 8160 AVX-512 hosts).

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
