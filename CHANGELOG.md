# Changelog

All notable changes to `qwen4-35b-a3b-r9700-radiance` (fork of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) `v2.6.0` tuned for dual AMD Radeon AI PRO R9700 `gfx1201` + dual Xeon Platinum 8160 AVX-512 hosts).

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
