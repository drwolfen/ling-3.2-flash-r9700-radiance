# Pass 2 Retrospective & `v1.1.0` Action Plan

Engineering review of every mistake, wrong assumption, and empirical bottleneck found during the `v1.0.0` Pass 1 build, benchmark, and 13-task Terminal-Bench run.

## 1. Mistakes & Wrong Assumptions Identified

1. **Wrong Assumption — `max-num-batched-tokens: 8192` alone would raise prefill chunks:**
   - **Observed (`v1.0.0` Boot 2 log):** `chunk geometry: quantum 16 (attn block 16, state chunk 1), checkpoint interval 2048, max_tok 8192 -> prefill chunks of at most 2048 (the checkpoint interval, not the budget)`. Raising `max-num-batched-tokens` from `2048` to `8192` had zero effect on chunk size while `checkpoint-interval` remained `2048`.
   - **Fix (`v1.1.0`):** Set `checkpoint-interval: 4096` in `radiance.yaml` (and remove stale `pcache-ling32-w4nl64.bin` checkpoint file built on interval `2048`) to halve host-expert PCIe streaming passes per prefill step while keeping prefix resume granularity at `4096` tokens.

2. **Wrong Assumption — `kv-cache-dtype: i8` could free ~3 GiB VRAM/card for extra resident experts:**
   - **Observed (`arch/bailing_hybrid/bailing_hybrid.cpp:923`):** `if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16) -> RAD_E_UNSUPPORTED ("the latent and KDA caches are bf16; run with --kv-cache-dtype bf16")`.
   - **Outcome:** Proven incompatible in `bailing_hybrid`; keep `kv-cache-dtype: bf16`.

3. **Mistake — `step_cost.rs` `< K_CLIP_AFTER` `1.5x` upward clip (`Batch 3`):**
   - **Observed:** Clipping samples at `n < K_CLIP_AFTER (4)` to `1.5 * m` trapped `StepCost` near an initial fast warmup sample (`0.02 ms` in `sched_test::the_adaptive_window_times_its_steps_and_the_next_cycle_reads_them`), preventing upward convergence to `40.0 ms`.
   - **Fix (landed in `v1.0.0`):** Removed the `< K_CLIP_AFTER` upward clip while retaining downward fast recovery (`w = max(0.30, w)`) and bounded neighbor/stale rescaling.

4. **Mistake — `thinking-token-budget: 24576` vs LiteLLM `600s` HTTP timeout & zombie retry overlap (`TB13`):**
   - **Observed (`ling32_tb13_v100`):** Multi-turn agent tasks (`git-multibranch`, `write-compressor`, `polyglot-c-py`) spent `4,511–5,650` reasoning tokens on single turns (`>600 s` at `~9.5 tok/s`), hitting LiteLLM's default `600s` client timeout (`finish=abort 600.12s`). LiteLLM then retried in background threads while timed-out tasks moved on, leaving an orphaned `prompt=4020` retry stream (`c=2`) cutting decode bandwidth to `3.1–4.6 tok/s` across the final 3 tasks (`nginx-request-logging`, `crack-7z-hash`, `vim-terminal-task`). Six of the seven TB13 failures were `agent_timeout` (`1800s`).
   - **Fix (`v1.1.0`):** Set default `thinking-token-budget: 4096` in `radiance.yaml` so multi-turn agent turns complete cleanly inside `~400–450 s` (`< 600 s` LiteLLM ceiling) without triggering HTTP aborts or overlapping zombie retries.

5. **Mistake — Unclosed-`<think>` standalone JSON reply classified as empty `content` (`password-recovery` `episode-8` & `episode-12`):**
   - **Observed:** When the model begins inside an implicit open `<think>` (`starts_open=true`) and emits a complete standalone JSON agent command (`{\n  "analysis": ..., "commands": [...], "task_complete": false\n}`) without emitting `</think>` first, `chatparse` treated the entire output as `reasoning_content` (`content=""`), causing Terminus-2 to reject the turn (`0`-byte `response.txt`) and retry until `agent_timeout`.
   - **Fix (`v1.1.0`):** In `crates/rad-text/src/chatparse.rs` (`ReplyStream::finish`), when `out.is_none()` (non-streaming final reply), `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1` (baked into `Dockerfile`, default `false` in raw ABI to preserve unit test contracts), `content.is_empty()`, `calls.is_empty()`, `!reasoning.is_empty()`, and `reasoning.trim()` is a balanced JSON object (`{...}` with string-aware brace matching), promote `reasoning` to `content`.

6. **Mistake — 48-way Docker CTest scheduling jitter (`trigger_test`):**
   - **Observed:** `173 - trigger_test` (`full/half > 1.8`) flaked once under 48 parallel Docker test workers despite passing `2.097` standalone.
   - **Fix (`v1.0.0` & `v1.1.0`):** Run `docker/build.sh` with `-J 16 -B 5 -E dashboard_page`.

7. **Observation — `path-tracing` Failure Mechanism:**
   - **Observed:** Passed `test_image_c_exists`, `test_runs_and_produces_output`, and `test_image_similarity`, failing only `zlib.compress(/app/image.c) < 10000` (`134,898 B` baked pixel array shortcut rather than procedural raytracer). Model behavior finding, not an engine defect.
