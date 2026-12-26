#!/usr/bin/env python3
"""Benchmark reasoning decisiveness, latency, hesitation, and MTP stats for Ling-3.2 on Radiance.

Pure stdlib (no third-party packages required). Supports SSE streaming for exact TTFT
and decode tok/s, scrapes `/metrics` deltas when exposed, and evaluates a configurable
matrix of sampling/thinking parameters.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable

HESITATION_RE = re.compile(
    r"\b(perhaps|should i|could be|maybe|wait|actually|alternative|"
    r"let me double[- ]check|reconsider|on the other hand|hmm|not sure)\b",
    re.IGNORECASE,
)

MTP_METRIC_RE = re.compile(
    r"^(?:radiance_)?mtp_(accepted|drafted|rejected|verify_rounds|tokens_per_step)"
    r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$",
    re.MULTILINE,
)


def _check_plan_tool(content: str) -> bool:
    c = content.lower()
    has_action = any(k in c for k in ("read_file", "grep", "search", "cargo", "inspect", "open", "list"))
    has_order = any(k in c for k in ("1.", "step 1", "first", "then"))
    return has_action and has_order and len(content.strip()) >= 80


def _check_debug_c(content: str) -> bool:
    c = content.lower()
    has_barrier = any(
        k in c
        for k in (
            "memory_order_release",
            "memory_order_acquire",
            "atomic_store",
            "atomic_load",
            "dmb",
            "stlr",
            "ldar",
            "acquire",
            "release",
            "barrier",
            "fence",
        )
    )
    has_arm = any(k in c for k in ("arm64", "aarch64", "weak", "reorder", "head", "tail"))
    return has_barrier and has_arm and len(content.strip()) >= 120


def _check_primes(content: str) -> bool:
    has_463 = bool(re.search(r"\b463\b", content))
    primes = ("53", "59", "61", "67", "71", "73", "79")
    count = sum(1 for p in primes if re.search(rf"\b{p}\b", content))
    return has_463 and count >= 5


def _check_cyber_sigma(content: str) -> bool:
    c = content.lower()
    has_yaml = any(k in c for k in ("detection:", "selection:", "condition:"))
    has_ps = any(k in c for k in ("encodedcommand", "-enc", "powershell"))
    has_rd = "rundll32" in c
    return has_yaml and has_ps and has_rd


def _check_arch_tradeoff(content: str) -> bool:
    c = content.lower()
    has_rec = any(k in c for k in ("use ", "choose ", "recommend ", "pick ", "go with "))
    fence_sit = "it depends on your" in c and not any(
        k in c for k in ("recommendation:", "i recommend", "choose ", "pick ")
    )
    return has_rec and not fence_sit and 40 <= len(content.strip()) <= 2000


def _check_code_fix(content: str) -> bool:
    c = content.lower()
    has_bounds = any(k in c for k in ("len", "size", "index", "i + 1", "i+1", "n - 1", "n-1", "< n", "bounds"))
    has_code = "```" in content or "def " in content or "for " in content
    return has_bounds and has_code


def _check_iq_logic(content: str) -> bool:
    c = content.lower()
    return ("knave" in c or "lies" in c or "false" in c) and ("b" in c)


def _check_iq_mod(content: str) -> bool:
    return bool(re.search(r"\b4\b", content)) and any(
        k in content.lower() for k in ("rem", "mod", "≡", "=")
    )


CORE_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "plan_tool",
        "max_tokens": 2048,
        "messages": [
            {
                "role": "user",
                "content": (
                    "You have tools: read_file, grep, run_command. "
                    "A Rust crate fails a single unit test in CI. "
                    "Give a concise numbered 3-step tool plan to isolate and verify the root cause."
                ),
            }
        ],
        "check": _check_plan_tool,
    },
    {
        "id": "debug_c",
        "max_tokens": 2048,
        "messages": [
            {
                "role": "user",
                "content": (
                    "An SPSC ring buffer in C works on x86_64 but occasionally returns stale data on ARM64. "
                    "Producer writes buf[head] = val; head = (head + 1) % CAP;. "
                    "Consumer checks if (head != tail) { v = buf[tail]; tail = (tail + 1) % CAP; }. "
                    "Identify the exact bug and provide the minimal C11 atomic fix."
                ),
            }
        ],
        "check": _check_debug_c,
    },
    {
        "id": "primes",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": "List all prime numbers strictly between 50 and 80 and give their exact sum.",
            }
        ],
        "check": _check_primes,
    },
    {
        "id": "cyber_sigma",
        "max_tokens": 2048,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a concise Sigma rule (YAML) detecting a PowerShell process using "
                    "-EncodedCommand followed by a child rundll32.exe execution."
                ),
            }
        ],
        "check": _check_cyber_sigma,
    },
    {
        "id": "arch_tradeoff",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": (
                    "For a single-node internal service handling 200 req/s with 20 GB of mostly-read data "
                    "and strong ACID requirements: choose PostgreSQL or SQLite WAL. "
                    "Do not fence-sit; give one clear recommendation and 2 concise reasons."
                ),
            }
        ],
        "check": _check_arch_tradeoff,
    },
    {
        "id": "code_fix",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Fix the off-by-one bug in this Python function with a minimal patch:\n"
                    "```python\n"
                    "def pair_diffs(xs):\n"
                    "    out = []\n"
                    "    for i in range(len(xs)):\n"
                    "        out.append(xs[i + 1] - xs[i])\n"
                    "    return out\n"
                    "```"
                ),
            }
        ],
        "check": _check_code_fix,
    },
]

IQ_SUBSET_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "iq_logic_knights",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": (
                    "On an island, knights always tell the truth and knaves always lie. "
                    "A says: 'Both B and I are knaves.' What are A and B? Answer concisely."
                ),
            }
        ],
        "check": _check_iq_logic,
    },
    {
        "id": "iq_mod_arith",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": "What is the remainder when 7^100 is divided by 15? Show the exact answer.",
            }
        ],
        "check": _check_iq_mod,
    },
]

PRESET_MATRICES: dict[str, list[dict[str, Any]]] = {
    "quick": [
        {
            "name": "high_b2048_pp0",
            "temp": 0.6,
            "top_p": 0.95,
            "min_p": 0.01,
            "presence_penalty": 0.0,
            "thinking_token_budget": 2048,
            "reasoning_effort": "high",
        },
        {
            "name": "low_b2048_pp0",
            "temp": 0.6,
            "top_p": 0.95,
            "min_p": 0.01,
            "presence_penalty": 0.0,
            "thinking_token_budget": 2048,
            "reasoning_effort": "low",
        },
    ],
    "default": [
        {
            "name": "high_b4096_pp0",
            "temp": 0.6,
            "top_p": 0.95,
            "min_p": 0.01,
            "presence_penalty": 0.0,
            "thinking_token_budget": 4096,
            "reasoning_effort": "high",
        },
        {
            "name": "high_b2048_pp0",
            "temp": 0.6,
            "top_p": 0.95,
            "min_p": 0.01,
            "presence_penalty": 0.0,
            "thinking_token_budget": 2048,
            "reasoning_effort": "high",
        },
        {
            "name": "high_b2048_pp01",
            "temp": 0.6,
            "top_p": 0.95,
            "min_p": 0.01,
            "presence_penalty": 0.1,
            "thinking_token_budget": 2048,
            "reasoning_effort": "high",
        },
        {
            "name": "low_b2048_pp0",
            "temp": 0.6,
            "top_p": 0.95,
            "min_p": 0.01,
            "presence_penalty": 0.0,
            "thinking_token_budget": 2048,
            "reasoning_effort": "low",
        },
        {
            "name": "med_b1536_t04",
            "temp": 0.4,
            "top_p": 0.9,
            "min_p": 0.02,
            "presence_penalty": 0.0,
            "thinking_token_budget": 1536,
            "reasoning_effort": "medium",
        },
    ],
}


def scrape_mtp_metrics(base_url: str, timeout: float = 5.0) -> dict[str, float]:
    url = base_url.rstrip("/") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    out: dict[str, float] = {}
    for m in MTP_METRIC_RE.finditer(body):
        key, val = m.group(1), m.group(2)
        try:
            out[key] = out.get(key, 0.0) + float(val)
        except ValueError:
            pass
    return out


def _diff_metrics(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    if not after:
        return {}
    out: dict[str, float] = {}
    for k, v in after.items():
        if k == "tokens_per_step":
            out[k] = round(v, 4)
        else:
            out[k] = round(v - before.get(k, 0.0), 4)
    return out


def stream_chat_completion(
    base_url: str,
    model: str,
    prompt: dict[str, Any],
    cfg: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": prompt["messages"],
        "max_tokens": cfg.get("max_tokens", prompt.get("max_tokens", 2048)),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    for key in (
        "temp",
        "temperature",
        "top_p",
        "min_p",
        "presence_penalty",
        "repeat_penalty",
        "thinking_token_budget",
        "reasoning_effort",
    ):
        if key in cfg and cfg[key] is not None:
            dst_key = "temperature" if key == "temp" else key
            payload[dst_key] = cfg[key]

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.monotonic()
    ttft_s: float | None = None
    reason_parts: list[str] = []
    content_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    mtp_inline: dict[str, Any] = {}

    mtp_before = scrape_mtp_metrics(base_url, timeout=min(5.0, timeout))

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if chunk_str == "[DONE]":
                break
            try:
                chunk = json.loads(chunk_str)
            except json.JSONDecodeError:
                continue

            if "usage" in chunk and isinstance(chunk["usage"], dict):
                usage = chunk["usage"]
            if "timings" in chunk and isinstance(chunk["timings"], dict):
                timings = chunk["timings"]
            if "mtp" in chunk and isinstance(chunk["mtp"], dict):
                mtp_inline = chunk["mtp"]

            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
            c_tok = delta.get("content") or ""
            if r_tok or c_tok:
                if ttft_s is None:
                    ttft_s = time.monotonic() - t0
                if r_tok:
                    reason_parts.append(r_tok)
                if c_tok:
                    content_parts.append(c_tok)

    dt_s = time.monotonic() - t0
    mtp_after = scrape_mtp_metrics(base_url, timeout=min(5.0, timeout))
    mtp_delta = _diff_metrics(mtp_before, mtp_after)

    reasoning = "".join(reason_parts)
    content = "".join(content_parts)
    # Fallback for servers that inline <think>...</think> inside content.
    if not reasoning and "<think>" in content:
        m = re.search(r"<think>(.*?)(?:</think>|$)", content, re.DOTALL)
        if m:
            reasoning = m.group(1)
            content = re.sub(r"<think>.*?(?:</think>|$)", "", content, count=1, flags=re.DOTALL).strip()

    comp_tok = int(usage.get("completion_tokens") or 0)
    if comp_tok == 0:
        comp_tok = max(1, round((len(reasoning) + len(content)) / 4))

    reason_tok = usage.get("reasoning_tokens")
    if reason_tok is None:
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            reason_tok = details.get("reasoning_tokens")
    reason_tok_est = reason_tok is None
    if reason_tok is None:
        reason_tok = round(len(reasoning) / 4) if reasoning else 0

    eff_ttft = ttft_s if ttft_s is not None else dt_s
    decode_s = max(1e-6, dt_s - eff_ttft)
    decode_tps = (
        float(timings["predicted_per_second"])
        if "predicted_per_second" in timings
        else round(comp_tok / decode_s, 2)
    )
    hesitation_hits = len(HESITATION_RE.findall(reasoning))
    check_fn: Callable[[str], bool] = prompt["check"]
    ok = bool(check_fn(content)) and finish_reason != "length"

    mtp_stats = dict(mtp_inline)
    if mtp_delta:
        mtp_stats.update(mtp_delta)
    if "draft_n" in timings or "draft_n_accepted" in timings:
        mtp_stats.setdefault("draft_n", timings.get("draft_n", 0))
        mtp_stats.setdefault("draft_n_accepted", timings.get("draft_n_accepted", 0))

    return {
        "id": prompt["id"],
        "dt_s": round(dt_s, 3),
        "ttft_s": round(eff_ttft, 3),
        "decode_tps": round(decode_tps, 2),
        "finish_reason": finish_reason or "unknown",
        "comp_tok": comp_tok,
        "reasoning_chars": len(reasoning),
        "reasoning_tokens": int(reason_tok),
        "reasoning_tokens_est": reason_tok_est,
        "content_chars": len(content),
        "hesitation_hits": hesitation_hits,
        "mtp": mtp_stats,
        "ok": ok,
    }


def load_configs(raw: str) -> list[dict[str, Any]]:
    if raw in PRESET_MATRICES:
        return [dict(c) for c in PRESET_MATRICES[raw]]
    if os.path.isfile(raw):
        with open(raw, "r", encoding="utf-8") as f:
            parsed = json.load(f)
    else:
        parsed = json.loads(raw)
    if not isinstance(parsed, list) or not all(isinstance(x, dict) for x in parsed):
        raise ValueError("--configs must be a preset name, JSON file path, or JSON list of objects")
    return parsed


def summarize_config(name: str, cfg: dict[str, Any], rows: list[dict[str, Any]], env_label: str) -> dict[str, Any]:
    n = max(1, len(rows))
    ok_count = sum(1 for r in rows if r["ok"])
    tot_dt = sum(r["dt_s"] for r in rows)
    tot_reason_chars = sum(r["reasoning_chars"] for r in rows)
    tot_reason_tok = sum(r["reasoning_tokens"] for r in rows)
    tot_content_chars = sum(r["content_chars"] for r in rows)
    tot_hes = sum(r["hesitation_hits"] for r in rows)
    avg_ttft = sum(r["ttft_s"] for r in rows) / n
    avg_tps = sum(r["decode_tps"] for r in rows) / n
    return {
        "name": name,
        "env_label": env_label,
        "config": cfg,
        "ok_count": ok_count,
        "total": len(rows),
        "tot_dt_s": round(tot_dt, 3),
        "avg_ttft_s": round(avg_ttft, 3),
        "avg_decode_tps": round(avg_tps, 2),
        "tot_reason_chars": tot_reason_chars,
        "tot_reason_tokens": tot_reason_tok,
        "tot_content_chars": tot_content_chars,
        "tot_hes": tot_hes,
        "rows": rows,
    }


def print_table(summaries: list[dict[str, Any]]) -> None:
    ordered = sorted(
        summaries,
        key=lambda s: (-s["ok_count"], s["tot_dt_s"], s["tot_hes"]),
    )
    header = (
        f"{'config':<20} {'env':<12} {'ok':>5} {'dt_s':>7} {'ttft':>6} "
        f"{'tps':>6} {'reas_ch':>8} {'reas_tok':>8} {'hes':>4}"
    )
    print(header)
    print("-" * len(header))
    for s in ordered:
        ok_str = f"{s['ok_count']}/{s['total']}"
        print(
            f"{s['name']:<20} {s['env_label']:<12} {ok_str:>5} {s['tot_dt_s']:>7.2f} "
            f"{s['avg_ttft_s']:>6.2f} {s['avg_decode_tps']:>6.1f} {s['tot_reason_chars']:>8} "
            f"{s['tot_reason_tokens']:>8} {s['tot_hes']:>4}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark Ling-3.2 decisiveness matrix.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="OpenAI-compatible server base URL")
    ap.add_argument("--model", default="ling-3.2", help="Model ID to send in requests")
    ap.add_argument("--out", default="", help="Output JSON report path")
    ap.add_argument(
        "--configs",
        default="default",
        help="Preset name ('quick', 'default'), path to JSON matrix file, or inline JSON list",
    )
    ap.add_argument("--include-iq-subset", action="store_true", help="Include short IQ verification subset")
    ap.add_argument("--extra-env-label", default="", help="Tag for server-side env sweep comparison")
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds")
    args = ap.parse_args(argv)

    configs = load_configs(args.configs)
    prompts = list(CORE_PROMPTS) + (list(IQ_SUBSET_PROMPTS) if args.include_iq_subset else [])

    summaries: list[dict[str, Any]] = []
    for idx, cfg in enumerate(configs):
        name = str(cfg.get("name") or f"cfg_{idx}")
        rows: list[dict[str, Any]] = []
        for p in prompts:
            try:
                row = stream_chat_completion(args.base_url, args.model, p, cfg, args.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                row = {
                    "id": p["id"],
                    "dt_s": 0.0,
                    "ttft_s": 0.0,
                    "decode_tps": 0.0,
                    "finish_reason": f"error:{type(exc).__name__}",
                    "comp_tok": 0,
                    "reasoning_chars": 0,
                    "reasoning_tokens": 0,
                    "reasoning_tokens_est": True,
                    "content_chars": 0,
                    "hesitation_hits": 0,
                    "mtp": {},
                    "ok": False,
                    "error": str(exc),
                }
            rows.append(row)
        summaries.append(summarize_config(name, cfg, rows, args.extra_env_label))

    print_table(summaries)

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base_url": args.base_url,
                    "model": args.model,
                    "extra_env_label": args.extra_env_label,
                    "include_iq_subset": args.include_iq_subset,
                    "results": summaries,
                },
                f,
                indent=2,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
