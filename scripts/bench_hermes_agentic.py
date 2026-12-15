#!/usr/bin/env python3
"""Multi-turn Hermes agentic tool-calling & prefix-cache benchmark for Ling-3.2-Flash."""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import http.client
import io
import json
import os
import re
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import uuid

CHARS_PER_TOKEN = 3.6  # Approximate code/JSON/markdown ratio for Qwen/Ling tokenizers.

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL)

_thread_local = threading.local()
_print_lock = threading.Lock()


def _make_tool(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        },
    }


HERMES_TOOLS = [
    _make_tool(
        "terminal",
        "Execute a shell command in the workspace and return stdout, stderr, and exit code.",
        {
            "command": {"type": "string", "description": "Shell command to execute."},
            "workdir": {"type": "string", "description": "Working directory path."},
            "timeout_s": {"type": "integer", "description": "Command timeout in seconds."},
        },
        ["command"],
    ),
    _make_tool(
        "read_file",
        "Read a slice of a file with line numbers.",
        {
            "path": {"type": "string", "description": "File path to read."},
            "offset": {"type": "integer", "description": "1-based start line."},
            "limit": {"type": "integer", "description": "Maximum lines to return."},
        },
        ["path"],
    ),
    _make_tool(
        "write_file",
        "Write or overwrite a file on disk.",
        {
            "path": {"type": "string", "description": "Destination file path."},
            "content": {"type": "string", "description": "Full file content."},
        },
        ["path", "content"],
    ),
    _make_tool(
        "patch_file",
        "Apply a targeted search-and-replace edit to an existing file.",
        {
            "path": {"type": "string", "description": "File path to modify."},
            "old_string": {"type": "string", "description": "Exact target text."},
            "new_string": {"type": "string", "description": "Replacement text."},
        },
        ["path", "old_string", "new_string"],
    ),
    _make_tool(
        "search_files",
        "Find files matching a glob pattern under a root directory.",
        {
            "pattern": {"type": "string", "description": "Glob pattern."},
            "path": {"type": "string", "description": "Root directory."},
        },
        ["pattern"],
    ),
    _make_tool(
        "grep_search",
        "Search file contents using ripgrep regex.",
        {
            "query": {"type": "string", "description": "Regex pattern to search."},
            "path": {"type": "string", "description": "Directory or file path."},
            "glob": {"type": "string", "description": "Optional filename filter."},
        },
        ["query"],
    ),
    _make_tool(
        "list_dir",
        "List files and subdirectories in a directory.",
        {
            "path": {"type": "string", "description": "Directory path."},
            "depth": {"type": "integer", "description": "Traversal depth."},
        },
        ["path"],
    ),
    _make_tool(
        "process_status",
        "Inspect or manage a background process started by terminal.",
        {
            "action": {"type": "string", "enum": ["list", "poll", "kill"], "description": "Process action."},
            "pid": {"type": "integer", "description": "Target process ID."},
        },
        ["action"],
    ),
    _make_tool(
        "web_search",
        "Search the web for documentation, issues, or references.",
        {
            "query": {"type": "string", "description": "Search query string."},
            "limit": {"type": "integer", "description": "Max results."},
        },
        ["query"],
    ),
    _make_tool(
        "web_fetch",
        "Fetch and extract readable markdown from a URL.",
        {
            "url": {"type": "string", "description": "HTTP/HTTPS URL to fetch."},
            "max_chars": {"type": "integer", "description": "Truncate output after N chars."},
        },
        ["url"],
    ),
    _make_tool(
        "browser_navigate",
        "Navigate headless browser to a URL.",
        {"url": {"type": "string", "description": "Target URL."}},
        ["url"],
    ),
    _make_tool(
        "browser_snapshot",
        "Capture interactive DOM elements and accessibility tree from current page.",
        {"include_text": {"type": "boolean", "description": "Include full visible text."}},
    ),
    _make_tool(
        "browser_click",
        "Click an element identified by ref or CSS selector.",
        {"selector": {"type": "string", "description": "Element selector or ref."}},
        ["selector"],
    ),
    _make_tool(
        "browser_type",
        "Type text into an input element.",
        {
            "selector": {"type": "string", "description": "Input selector."},
            "text": {"type": "string", "description": "Text to enter."},
            "submit": {"type": "boolean", "description": "Press Enter after typing."},
        },
        ["selector", "text"],
    ),
    _make_tool(
        "memory_search",
        "Query persistent agent memory entries by keyword or tag.",
        {
            "query": {"type": "string", "description": "Search terms."},
            "top_k": {"type": "integer", "description": "Number of matches."},
        },
        ["query"],
    ),
    _make_tool(
        "memory_save",
        "Store a concise fact or preference in persistent memory.",
        {
            "key": {"type": "string", "description": "Memory key."},
            "value": {"type": "string", "description": "Memory content."},
        },
        ["key", "value"],
    ),
    _make_tool(
        "memory_delete",
        "Delete an obsolete memory entry by key.",
        {"key": {"type": "string", "description": "Memory key to remove."}},
        ["key"],
    ),
    _make_tool(
        "execute_python",
        "Run a short Python snippet in a sandboxed interpreter.",
        {
            "code": {"type": "string", "description": "Python source code."},
            "timeout_s": {"type": "integer", "description": "Execution timeout."},
        },
        ["code"],
    ),
    _make_tool(
        "git_status",
        "Show working tree status and branch info.",
        {"path": {"type": "string", "description": "Repository root path."}},
    ),
    _make_tool(
        "git_diff",
        "Show unified diff for staged or unstaged changes.",
        {
            "path": {"type": "string", "description": "Repository root path."},
            "staged": {"type": "boolean", "description": "Diff staged changes only."},
        },
    ),
    _make_tool(
        "git_log",
        "Inspect recent git commits.",
        {
            "limit": {"type": "integer", "description": "Number of commits."},
            "oneline": {"type": "boolean", "description": "Compact one-line format."},
        },
    ),
    _make_tool(
        "delegate_subagent",
        "Spawn a focused subagent task for parallel investigation.",
        {
            "goal": {"type": "string", "description": "Task objective."},
            "context": {"type": "string", "description": "Relevant background context."},
        },
        ["goal"],
    ),
    _make_tool(
        "todo_update",
        "Update the active multi-step checklist for the current session.",
        {
            "items": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ordered task checklist items.",
            }
        },
        ["items"],
    ),
]
assert len(HERMES_TOOLS) == 23


def _get_conn(scheme: str, netloc: str, timeout: float = 600.0) -> http.client.HTTPConnection:
    conns = getattr(_thread_local, "conns", None)
    if conns is None:
        conns = {}
        _thread_local.conns = conns
    key = (scheme, netloc)
    conn = conns.get(key)
    if conn is None:
        if scheme == "https":
            conn = http.client.HTTPSConnection(netloc, timeout=timeout)
        elif scheme == "http":
            conn = http.client.HTTPConnection(netloc, timeout=timeout)
        else:
            raise ValueError(f"Unsupported URL scheme: {scheme!r}")
        conns[key] = conn
    return conn


def _drop_conn(scheme: str, netloc: str) -> None:
    conns = getattr(_thread_local, "conns", None)
    if not conns:
        return
    conn = conns.pop((scheme, netloc), None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


def strip_think(text: str | None) -> str:
    """Strip <think>...</think> blocks (and unclosed trailing <think>) like Hermes."""
    if not text:
        return ""
    cleaned = _THINK_CLOSED_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def est_tokens(obj) -> int:
    if isinstance(obj, str):
        return max(1, int(len(obj) / CHARS_PER_TOKEN))
    return max(1, int(len(json.dumps(obj)) / CHARS_PER_TOKEN))


def _make_filler_block(seed_tag: str, block_idx: int, target_chars: int) -> str:
    """Deterministic varied repo/log text so every session & turn has distinct content."""
    lines = []
    total = 0
    line_no = 0
    modules = ("prefix_cache", "kv_ring", "hip_attn", "mtp_draft", "scheduler", "linear_ckpt", "tp_allreduce")
    while total < target_chars:
        mod = modules[(block_idx + line_no) % len(modules)]
        line = (
            f"[{seed_tag} b={block_idx:03d} l={line_no:04d}] "
            f"src/core/{mod}.cpp:{100 + (line_no * 17) % 850} "
            f"slot={(block_idx * 31 + line_no) % 256} "
            f"hash=0x{((block_idx + 1) * 2654435761 + line_no * 40503) & 0xFFFFFFFF:08x} "
            f"delta_us={42 + (line_no * 13) % 400} status=OK "
            f"note='verified block alignment and speculative draft cursor state across TP ranks'\n"
        )
        lines.append(line)
        total += len(line)
        line_no += 1
    return "".join(lines)[:target_chars]


def build_initial_messages(nonce: str, base_tokens: int, use_tools: bool) -> list[dict]:
    """Build byte-0 nonce-prefixed system prompt + realistic base context."""
    sys_prompt = (
        f"SESSION_NONCE={nonce}\n"
        "You are Hermes, a concise, accurate systems engineering agent running on a dual-GPU workstation.\n"
        "Use the provided tools when inspecting files, running diagnostics, or verifying state.\n"
        "Keep answers focused, factual, and grounded in observed tool outputs."
    )
    overhead_tokens = est_tokens(sys_prompt) + (est_tokens(HERMES_TOOLS) if use_tools else 0) + 48
    context_tokens = max(128, base_tokens - overhead_tokens)
    target_chars = int(context_tokens * CHARS_PER_TOKEN)

    header = (
        f"Session {nonce}: Below is the captured repository & diagnostic transcript for analysis.\n"
        "Review the logs and call a tool or summarize the next diagnostic step.\n\n"
    )
    body = _make_filler_block(nonce, 0, max(128, target_chars - len(header)))
    user_msg = header + body + "\n\nWhat is the next file or diagnostic check you should run?"
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]


def append_hermes_turn(
    messages: list[dict],
    nonce: str,
    turn_idx: int,
    reply: dict,
    turn_delta_tokens: int,
    use_tools: bool,
) -> None:
    """Append stripped assistant turn + tool/user output (~turn_delta_tokens) without altering prior prefix."""
    clean_content = strip_think(reply.get("content"))
    raw_tool_calls = reply.get("tool_calls") or []

    if use_tools:
        valid_tool_calls = []
        for tc in raw_tool_calls:
            fn = tc.get("function") or {}
            arg_s = fn.get("arguments")
            if isinstance(arg_s, str):
                try:
                    json.loads(arg_s)
                    valid_tool_calls.append(tc)
                except Exception:
                    pass
        if valid_tool_calls:
            tool_calls = valid_tool_calls
            asst_msg = {
                "role": "assistant",
                "content": clean_content if clean_content else None,
                "tool_calls": tool_calls,
            }
        else:
            call_id = f"call_{nonce}_{turn_idx:03d}"
            tool_calls = [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "grep_search",
                        "arguments": json.dumps(
                            {
                                "query": f"prefix_cache_ckpt|kv_ring_{turn_idx}",
                                "path": "core/",
                            }
                        ),
                    },
                }
            ]
            asst_msg = {
                "role": "assistant",
                "content": clean_content if clean_content else None,
                "tool_calls": tool_calls,
            }

        messages.append(asst_msg)
        asst_tokens = est_tokens(asst_msg)
        rem_tokens = max(64, turn_delta_tokens - asst_tokens)
        per_call_tokens = max(64, rem_tokens // len(tool_calls))

        for i, tc in enumerate(tool_calls):
            fn_name = (tc.get("function") or {}).get("name") or "read_file"
            header = f"[tool={fn_name} turn={turn_idx} call={i} nonce={nonce}]\n"
            target_chars = max(128, int(per_call_tokens * CHARS_PER_TOKEN) - len(header))
            out_text = header + _make_filler_block(f"{nonce}-T{turn_idx}-{i}", turn_idx * 10 + i + 1, target_chars)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{nonce}_{turn_idx}_{i}",
                    "name": fn_name,
                    "content": out_text,
                }
            )
    else:
        asst_text = clean_content or f"Completed inspection step {turn_idx} for session {nonce}."
        asst_msg = {"role": "assistant", "content": asst_text}
        messages.append(asst_msg)
        rem_tokens = max(64, turn_delta_tokens - est_tokens(asst_msg))
        header = f"[turn={turn_idx} follow-up nonce={nonce}]\nNew diagnostic log slice:\n"
        target_chars = max(128, int(rem_tokens * CHARS_PER_TOKEN) - len(header))
        user_text = header + _make_filler_block(f"{nonce}-U{turn_idx}", turn_idx + 1, target_chars)
        messages.append({"role": "user", "content": user_text})


def _merge_tool_call_deltas(acc: dict[int, dict], deltas: list[dict]) -> None:
    for d in deltas:
        idx = int(d.get("index", 0))
        entry = acc.setdefault(
            idx,
            {"id": "", "type": d.get("type") or "function", "function": {"name": "", "arguments": ""}},
        )
        if d.get("id"):
            entry["id"] = d["id"]
        if d.get("type"):
            entry["type"] = d["type"]
        fn = d.get("function") or {}
        if fn.get("name"):
            entry["function"]["name"] += fn["name"]
        if fn.get("arguments"):
            entry["function"]["arguments"] += fn["arguments"]


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    tools: list[dict] | None,
    enable_thinking: bool,
    timeout: float,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools:
        payload["tools"] = tools

    parsed = urllib.parse.urlsplit(base_url)
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc
    base_path = parsed.path.rstrip("/")
    path = f"{base_path}/v1/chat/completions"
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    t0 = time.perf_counter()
    first_tok_t = None
    done_t = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    tool_calls_acc: dict[int, dict] = {}
    usage: dict = {}

    for attempt in range(2):
        conn = _get_conn(scheme, netloc, timeout=timeout)
        first_tok_t = None
        done_t = None
        content_chunks = []
        reasoning_chunks = []
        tool_calls_acc = {}
        usage = {}
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            reason = resp.reason
            resp_headers = resp.headers
            will_close = resp.will_close

            if status < 200 or status >= 300:
                raw_err = resp.read()
                if will_close:
                    _drop_conn(scheme, netloc)
                raise urllib.error.HTTPError(url, status, reason, resp_headers, io.BytesIO(raw_err))

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    done_t = time.perf_counter()
                    # Drain any remaining chunk terminator bytes cleanly for keep-alive reuse.
                    if not will_close:
                        resp.read()
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content")
                    cc = delta.get("content")
                    tc = delta.get("tool_calls")
                    if (rc or cc or tc) and first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    if rc:
                        reasoning_chunks.append(rc)
                    if cc:
                        content_chunks.append(cc)
                    if tc:
                        _merge_tool_call_deltas(tool_calls_acc, tc)

            if will_close:
                _drop_conn(scheme, netloc)
            break
        except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
            _drop_conn(scheme, netloc)
            if attempt == 1:
                raise
        except Exception:
            _drop_conn(scheme, netloc)
            raise

    t1 = done_t if done_t is not None else time.perf_counter()
    total_s = t1 - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    gen_s = (t1 - first_tok_t) if first_tok_t is not None else 0.0

    ordered_tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
    for i, tc in enumerate(ordered_tool_calls):
        if not tc.get("id"):
            tc["id"] = f"call_stream_{i}"

    return {
        "total_s": total_s,
        "ttft_s": ttft_s,
        "gen_s": gen_s,
        "content": "".join(content_chunks),
        "reasoning": "".join(reasoning_chunks),
        "tool_calls": ordered_tool_calls,
        "usage": usage,
    }


def run_session(session_idx: int, args) -> dict:
    nonce = f"HERMES-{uuid.uuid4().hex[:12]}-S{session_idx:02d}"
    use_tools = not args.no_tools
    tools = HERMES_TOOLS if use_tools else None
    messages = build_initial_messages(nonce, args.base_tokens, use_tools)

    turn_records = []
    for turn_idx in range(args.turns):
        res = stream_chat(
            base_url=args.base_url,
            model=args.model,
            messages=messages,
            max_tokens=args.max_tokens,
            tools=tools,
            enable_thinking=not args.no_thinking,
            timeout=args.timeout,
        )
        usage = res["usage"]
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        uncached_tokens = max(0, prompt_tokens - cached_tokens)
        completion_tokens = int(usage.get("completion_tokens", 0))
        cache_hit_pct = (100.0 * cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
        decode_tok_s = (completion_tokens / res["gen_s"]) if res["gen_s"] > 0 and completion_tokens > 0 else 0.0

        rec = {
            "session": session_idx,
            "turn": turn_idx,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "uncached_tokens": uncached_tokens,
            "cache_hit_pct": round(cache_hit_pct, 2),
            "completion_tokens": completion_tokens,
            "ttft_s": round(res["ttft_s"], 4),
            "gen_s": round(res["gen_s"], 4),
            "decode_tok_s": round(decode_tok_s, 2),
            "total_s": round(res["total_s"], 4),
            "had_tool_call": bool(res["tool_calls"]),
        }
        turn_records.append(rec)

        with _print_lock:
            print(
                f"[S{session_idx:02d} T{turn_idx:02d}] "
                f"ptok={prompt_tokens:6d} cached={cached_tokens:6d} ({cache_hit_pct:5.1f}%) "
                f"uncached={uncached_tokens:5d} comp={completion_tokens:4d} "
                f"ttft={res['ttft_s']:6.3f}s dec={decode_tok_s:6.2f} tok/s total={res['total_s']:6.3f}s "
                f"tc={int(bool(res['tool_calls']))}",
                flush=True,
            )

        if turn_idx + 1 < args.turns:
            append_hermes_turn(messages, nonce, turn_idx, res, args.turn_delta_tokens, use_tools)

    return {"session": session_idx, "nonce": nonce, "turns": turn_records}


def check_docker_stalls(container: str, since_ts: str) -> dict:
    cmd = ["docker", "logs", "--since", since_ts, container]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception as exc:
        return {"checked": True, "container": container, "since": since_ts, "error": str(exc), "count": -1, "lines": []}

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    matches = [ln for ln in combined.splitlines() if "nothing has advanced" in ln.lower()]
    return {
        "checked": True,
        "container": container,
        "since": since_ts,
        "returncode": proc.returncode,
        "count": len(matches),
        "lines": matches[:20],
    }


def _summarize_turns(records: list[dict]) -> dict:
    if not records:
        return {}
    ttfts = [r["ttft_s"] for r in records]
    decs = [r["decode_tok_s"] for r in records if r["decode_tok_s"] > 0]
    hits = [r["cache_hit_pct"] for r in records]
    tot_p = sum(r["prompt_tokens"] for r in records)
    tot_c = sum(r["cached_tokens"] for r in records)
    tot_u = sum(r["uncached_tokens"] for r in records)
    tot_comp = sum(r["completion_tokens"] for r in records)
    tot_gen = sum(r["gen_s"] for r in records)
    return {
        "count": len(records),
        "total_prompt_tokens": tot_p,
        "total_cached_tokens": tot_c,
        "total_uncached_tokens": tot_u,
        "total_completion_tokens": tot_comp,
        "weighted_cache_hit_pct": round((100.0 * tot_c / tot_p) if tot_p > 0 else 0.0, 2),
        "median_cache_hit_pct": round(statistics.median(hits), 2),
        "mean_cache_hit_pct": round(statistics.mean(hits), 2),
        "median_ttft_s": round(statistics.median(ttfts), 4),
        "mean_ttft_s": round(statistics.mean(ttfts), 4),
        "median_decode_tok_s": round(statistics.median(decs), 2) if decs else 0.0,
        "mean_decode_tok_s": round(statistics.mean(decs), 2) if decs else 0.0,
        "aggregate_decode_tok_s": round((tot_comp / tot_gen) if tot_gen > 0 else 0.0, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Multi-turn Hermes agentic prefix-cache benchmark")
    ap.add_argument("--base-url", "--base", dest="base_url", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL")
    ap.add_argument("--model", default="ling-3.2-flash-uncensored", help="Model ID")
    ap.add_argument("--base-tokens", type=int, default=32000, help="Initial turn-0 prompt size in estimated tokens (default: 32000)")
    ap.add_argument("--turns", type=int, default=8, help="Consecutive turns per session (default: 8)")
    ap.add_argument("--turn-delta-tokens", type=int, default=1200, help="Appended tokens per turn after turn 0 (default: 1200)")
    ap.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens per turn (default: 256)")
    ap.add_argument("--no-tools", action="store_true", help="Omit the 23-tool OpenAI tools schema")
    ap.add_argument("--no-thinking", action="store_true", help="Disable chat_template_kwargs.enable_thinking")
    ap.add_argument("--concurrency", type=int, default=1, help="Number of concurrent agentic sessions (default: 1)")
    ap.add_argument("--timeout", type=float, default=600.0, help="HTTP request timeout in seconds (default: 600)")
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    ap.add_argument("--check-docker-stalls", action="store_true", help="Check `docker logs --since` on ling32-radiance for 'nothing has advanced' errors")
    args = ap.parse_args()

    if args.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if args.turns < 1:
        ap.error("--turns must be >= 1")
    if args.base_tokens < 128:
        ap.error("--base-tokens must be >= 128")
    if args.turn_delta_tokens < 64:
        ap.error("--turn-delta-tokens must be >= 64")

    since_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_wall0 = time.perf_counter()

    sessions = []
    if args.concurrency == 1:
        sessions.append(run_session(0, args))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = [ex.submit(run_session, i, args) for i in range(args.concurrency)]
            for fut in futures:
                sessions.append(fut.result())

    wall_s = time.perf_counter() - t_wall0
    all_turns = [r for s in sessions for r in s["turns"]]
    cold_turns = [r for r in all_turns if r["turn"] == 0]
    warm_turns = [r for r in all_turns if r["turn"] > 0]

    summary_all = _summarize_turns(all_turns)
    summary_cold = _summarize_turns(cold_turns)
    summary_warm = _summarize_turns(warm_turns)

    stall_info = None
    if args.check_docker_stalls:
        stall_info = check_docker_stalls("ling32-radiance", since_ts)

    result = {
        "config": {
            "base_url": args.base_url,
            "model": args.model,
            "base_tokens": args.base_tokens,
            "turns": args.turns,
            "turn_delta_tokens": args.turn_delta_tokens,
            "max_tokens": args.max_tokens,
            "tools_enabled": not args.no_tools,
            "tool_count": 0 if args.no_tools else len(HERMES_TOOLS),
            "enable_thinking": not args.no_thinking,
            "concurrency": args.concurrency,
        },
        "wall_s": round(wall_s, 3),
        "summary_all": summary_all,
        "summary_cold_turn0": summary_cold,
        "summary_warm_turns": summary_warm,
        "docker_stalls": stall_info,
        "sessions": sessions,
    }

    print(
        f"\nSUMMARY (all={summary_all.get('count', 0)}, wall={wall_s:.2f}s): "
        f"median_ttft={summary_all.get('median_ttft_s', 0):.3f}s mean_ttft={summary_all.get('mean_ttft_s', 0):.3f}s | "
        f"cache_hit={summary_all.get('weighted_cache_hit_pct', 0):.1f}% | "
        f"median_dec={summary_all.get('median_decode_tok_s', 0):.2f} tok/s mean_dec={summary_all.get('mean_decode_tok_s', 0):.2f} tok/s",
        flush=True,
    )
    if summary_warm:
        print(
            f"WARM TURNS (T>=1, n={summary_warm['count']}): "
            f"median_ttft={summary_warm['median_ttft_s']:.3f}s mean_ttft={summary_warm['mean_ttft_s']:.3f}s | "
            f"cache_hit={summary_warm['weighted_cache_hit_pct']:.1f}% | "
            f"median_dec={summary_warm['median_decode_tok_s']:.2f} tok/s mean_dec={summary_warm['mean_decode_tok_s']:.2f} tok/s",
            flush=True,
        )
    if stall_info is not None:
        print(
            f"DOCKER STALLS ({stall_info['container']} since {stall_info['since']}): count={stall_info['count']}",
            flush=True,
        )
        for ln in stall_info.get("lines", []):
            print(f"  {ln}", flush=True)

    if args.json_out:
        out_dir = os.path.dirname(args.json_out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Saved JSON to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
