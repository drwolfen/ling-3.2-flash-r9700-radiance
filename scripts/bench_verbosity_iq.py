#!/usr/bin/env python3
"""Deterministic 10-task verbosity & intelligence benchmark for Ling-3.2-Flash."""
import argparse
import base64
import concurrent.futures
import http.client
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse

import gi
gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg
from PIL import Image


def render_svg_png_b64() -> str:
    svg = (
        b'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256">'
        b'<rect width="256" height="256" fill="#101828"/>'
        b'<rect x="24" y="24" width="60" height="60" fill="#ef4444"/>'
        b'<rect x="160" y="30" width="50" height="50" fill="#ef4444"/>'
        b'<circle cx="128" cy="180" r="36" fill="#22c55e"/>'
        b'</svg>'
    )
    pb = Rsvg.Handle.new_from_data(svg).get_pixbuf()
    ok, png = pb.save_to_bufferv("png", [], [])
    assert ok
    img = Image.open(io.BytesIO(png)).convert("RGB")
    out = io.BytesIO()
    img.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def check_num(expected: int):
    def _fn(content: str) -> bool:
        nums = re.findall(r"-?\d+(?:\.\d+)?", content.replace(",", ""))
        return str(expected) in nums
    return _fn


def check_exact_word(word: str):
    def _fn(content: str) -> bool:
        return word.lower() in content.lower()
    return _fn


def check_all(*subs: str):
    def _fn(content: str) -> bool:
        low = content.lower()
        return all(s.lower() in low for s in subs)
    return _fn


def check_json_keys(keys_vals: dict):
    def _fn(content: str) -> bool:
        m = re.search(r"\{.*\}", content, re.S)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return False
        return all(obj.get(k) == v for k, v in keys_vals.items())
    return _fn


def build_tasks():
    img_b64 = render_svg_png_b64()
    return [
        (
            "math_modular",
            [{"role": "user", "content": "Compute (37 * 43 + 19) mod 97. Reply cleanly with the final integer."}],
            check_num((37 * 43 + 19) % 97),  # (1591 + 19) % 97 = 1610 % 97 = 58
        ),
        (
            "math_system",
            [{"role": "user", "content": "Solve: 3x + 2y = 29 and 5x - y = 18. Give x and y."}],
            check_all("5", "7"),  # x=5, y=7 -> 15+14=29, 25-7=18
        ),
        (
            "logic_knights",
            [{"role": "user", "content": "Alice says 'Exactly one of us lies.' Bob says 'Alice tells the truth.' Who tells the truth and who lies?"}],
            check_all("alice", "bob"),  # wait check below: verify specific truth/lie assignment cleanly!
        ),
        (
            "bug_python",
            [{"role": "user", "content": "Why does `def append_item(x, lst=[]): lst.append(x); return lst` share state across calls, and what is the minimal fix? Answer concisely."}],
            check_all("none", "default"),
        ),
        (
            "algo_dp",
            [{"role": "user", "content": "In standard 0/1 knapsack with N=3 items [(w=2,v=3),(w=3,v=4),(w=4,v=5)] and capacity W=5, what is the maximum value?"}],
            check_num(7),
        ),
        (
            "trick_bat_ball",
            [{"role": "user", "content": "A server and a NIC cost $1100 together. The server costs $1000 more than the NIC. How much does the NIC cost in dollars?"}],
            check_num(50),
        ),
        (
            "json_strict",
            [{"role": "user", "content": 'Return ONLY valid JSON with keys "status" ("ok") and "sum" (sum of [11, 22, 33]).'}],
            check_json_keys({"status": "ok", "sum": 66}),
        ),
        (
            "linux_cmd",
            [{"role": "user", "content": "Which single flag to `systemctl` disables ANSI paging and truncation when scripting status checks?"}],
            check_exact_word("--no-pager"),
        ),
        (
            "code_race",
            [{"role": "user", "content": "In C/CUDA/HIP, why can reading warp/wavefront shared memory right after writing it by different threads produce stale data without a barrier, and which intrinsic fixes block-level ordering?"}],
            check_all("syncthreads"),
        ),
        (
            "vision_svg",
            [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at the image. How many red squares and how many green circles are shown? Answer with counts cleanly."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                ],
            }],
            check_all("2", "1"),
        ),
    ]


def check_knights(content: str) -> bool:
    low = content.lower()
    # If Alice tells truth, one lies -> Bob lies, so Alice doesn't tell truth (contradiction).
    # Wait: Alice lies ("exactly one lies" is FALSE -> either 0 or 2 lie).
    # Bob ("Alice tells truth") must lie -> both Alice and Bob lie!
    return ("both" in low and "lie" in low) or ("alice lies" in low and "bob lies" in low) or ("neither" in low)


_thread_local = threading.local()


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


def call_chat(base: str, model: str, messages, system_prompt: str | None, extra: dict):
    msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + messages
    payload = {
        "model": model,
        "messages": msgs,
        "temperature": 0.0,
        "max_tokens": 4096,
        **extra,
    }
    parsed = urllib.parse.urlsplit(base)
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc
    base_path = parsed.path.rstrip("/")
    path = f"{base_path}/v1/chat/completions"
    url = f"{base}/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    t0 = time.monotonic()
    for attempt in range(2):
        conn = _get_conn(scheme, netloc, timeout=600)
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            status = resp.status
            reason = resp.reason
            resp_headers = resp.headers
            will_close = resp.will_close
            break
        except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
            _drop_conn(scheme, netloc)
            if attempt == 1:
                raise
        except Exception:
            _drop_conn(scheme, netloc)
            raise

    if will_close:
        _drop_conn(scheme, netloc)
    if status < 200 or status >= 300:
        raise urllib.error.HTTPError(url, status, reason, resp_headers, io.BytesIO(raw))

    data = json.loads(raw.decode("utf-8"))
    dt = time.monotonic() - t0
    return data, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="ling-3.2-flash-uncensored")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.concurrency < 1:
        ap.error("--concurrency must be >= 1")

    extra = {"chat_template_kwargs": {"enable_thinking": True}}
    if args.reasoning_effort is not None:
        extra["reasoning_effort"] = args.reasoning_effort
    if args.thinking_budget is not None:
        extra["thinking_token_budget"] = args.thinking_budget

    tasks = build_tasks()
    resolved_tasks = [
        (name, messages, check_knights if name == "logic_knights" else verifier)
        for name, messages, verifier in tasks
    ]
    results = []
    tot_comp = 0
    tot_reas = 0
    tot_cont = 0
    tot_dt = 0.0
    passed = 0

    executor = None
    try:
        if args.concurrency == 1:
            pairs = (
                (task, call_chat(args.base, args.model, task[1], args.system, extra))
                for task in resolved_tasks
            )
        else:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency)
            futures = [
                executor.submit(call_chat, args.base, args.model, messages, args.system, extra)
                for _, messages, _ in resolved_tasks
            ]
            pairs = ((task, fut.result()) for task, fut in zip(resolved_tasks, futures))

        for (name, _, verifier), (res, dt) in pairs:
            msg = res["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            usage = res.get("usage") or {}
            comp = int(usage.get("completion_tokens", 0))
            details = usage.get("completion_tokens_details") or {}
            reas = int(details.get("reasoning_tokens", 0))
            if reas == 0 and reasoning:
                reas = max(1, len(reasoning) // 4)
            cont = max(0, comp - reas)
            ok = bool(verifier(content))
            passed += int(ok)
            tot_comp += comp
            tot_reas += reas
            tot_cont += cont
            tot_dt += dt
            tgs = comp / dt if dt > 0 else 0.0
            print(f"[{name:14s}] ok={ok!s:5s} comp={comp:4d} reas={reas:4d} cont={cont:3d} dt={dt:5.2f}s tgs={tgs:5.2f}", flush=True)
            results.append({
                "name": name,
                "ok": ok,
                "completion_tokens": comp,
                "reasoning_tokens": reas,
                "content_tokens": cont,
                "dt_s": round(dt, 3),
                "tg_s": round(tgs, 3),
                "content_preview": content[:240],
            })
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    summary = {
        "passed": passed,
        "total": len(tasks),
        "total_completion_tokens": tot_comp,
        "total_reasoning_tokens": tot_reas,
        "total_content_tokens": tot_cont,
        "mean_completion_tokens": round(tot_comp / len(tasks), 1),
        "total_dt_s": round(tot_dt, 2),
        "overall_tg_s": round(tot_comp / tot_dt, 2) if tot_dt > 0 else 0.0,
        "config": {
            "reasoning_effort": args.reasoning_effort,
            "thinking_budget": args.thinking_budget,
            "system": args.system,
        },
        "tasks": results,
    }
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"SUMMARY: {passed}/{len(tasks)} passed | comp={tot_comp} (reas={tot_reas}, cont={tot_cont}) | {summary['overall_tg_s']} tok/s | saved {args.out}")


if __name__ == "__main__":
    main()
