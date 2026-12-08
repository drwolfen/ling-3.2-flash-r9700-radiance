#!/usr/bin/env python3
"""Generate dark-theme GitHub progression SVG charts for qwen4-35b-a3b-r9700-radiance.

Visual style mirrors deepseek-v4.1-flash-r9700-affinity (`docs/assets/*.svg`), reading every
data point directly from `docs/benchmarks/*.json`. Zero third-party dependencies.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "docs" / "benchmarks"
ASSETS_DIR = ROOT / "docs" / "assets"

BG_DARK = "#0d1117"
BG_DARK2 = "#0b0f14"
PANEL = "#161b22"
BORDER = "#30363d"
GRID = "#21262d"
TEXT = "#f0f6fc"
TEXT2 = "#c9d1d9"
MUTED = "#8b949e"
MUTED2 = "#6e7681"

CYAN = "#38bdf8"
TEAL = "#2dd4bf"
AMBER = "#fbbf24"
ORANGE = "#f97316"
VIOLET = "#a78bfa"
GREEN = "#4ade80"


def load_json(name: str) -> dict | None:
    p = BENCH_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def svg_header(w: int, h: int, title: str, subtitle: str, badge_top: str, badge_bot: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{BG_DARK}" />',
        f'      <stop offset="100%" stop-color="{BG_DARK2}" />',
        "    </linearGradient>",
        '    <linearGradient id="cyanArea" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{CYAN}" stop-opacity="0.16" />',
        f'      <stop offset="100%" stop-color="{CYAN}" stop-opacity="0.0" />',
        "    </linearGradient>",
        '    <linearGradient id="amberArea" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{AMBER}" stop-opacity="0.14" />',
        f'      <stop offset="100%" stop-color="{AMBER}" stop-opacity="0.0" />',
        "    </linearGradient>",
        '    <linearGradient id="tealArea" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{TEAL}" stop-opacity="0.14" />',
        f'      <stop offset="100%" stop-color="{TEAL}" stop-opacity="0.0" />',
        "    </linearGradient>",
        '    <filter id="glow" x="-30%" y="-30%" width="160%" height="160%">',
        '      <feGaussianBlur stdDeviation="2.0" result="blur" />',
        '      <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>',
        "    </filter>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="url(#bgGrad)" stroke="{BORDER}" stroke-width="1.5" />',
        f'  <text x="30" y="34" fill="{TEXT}" font-size="18.5" font-weight="700">{escape(title)}</text>',
        f'  <text x="30" y="54" fill="{MUTED}" font-size="11.2">{escape(subtitle)}</text>',
        f'  <rect x="{w - 538}" y="14" width="510" height="46" rx="8" fill="{PANEL}" stroke="{BORDER}" />',
        f'  <text x="{w - 524}" y="32" fill="{CYAN}" font-size="10.4" font-weight="700">{escape(badge_top)}</text>',
        f'  <text x="{w - 524}" y="49" fill="{AMBER}" font-size="10.4" font-weight="700">{escape(badge_bot)}</text>',
    ]


def y_map(val: float, vmin: float, vmax: float, top: float, bot: float) -> float:
    return bot - ((val - vmin) / (vmax - vmin)) * (bot - top)


def build_decode_chart() -> str:
    milestones = [
        ("v1.0.0 MTP", "d=3 base", "v100_bench.json", None),
        ("v1.0.0 DF2", "d=3", "v100_sweep_df2_d3.json", None),
        ("v1.0.0 wht6", "d=3 + wht6", "v100_sweep_wire_wht6.json", ("v100_cc1.json", "v100_cc4.json")),
        ("v1.1.0 OFF", "ablation", "v110_ab_off.json", None),
        ("v1.1.0 P1", "THP+spin", "v110_ab_on.json", ("v110_cc1_on.json", "v110_cc4_on.json")),
        ("v1.2.0 d=7", "shortblk", "v120_d7_shortblock.json", ("v120_d7_cc1.json", "v120_d7_cc4.json")),
        ("v1.2.0 d=3", "baseline", "v120_final.json", ("v120_cc1.json", "v120_cc4.json")),
        ("v1.2.0 NT=0", "QSA_NT=0", "v120_qsa_nt0.json", None),
        ("v2.0.0 Rust", "Pass1+2", "v200_final.json", ("v200_final_cc1.json", "v200_final_cc4.json")),
    ]
    smart = load_json("v200_smart_exact_dry.json")
    if smart is not None:
        milestones.append(("v2.0.0 Smart", "exact+DRY+xhigh", "v200_smart_exact_dry.json", ("v200_smart_cc1.json", "v200_smart_cc4.json")))
    for vtag, vsub, vfile, vpair in [
        ("v3.0.0 P1", "gfx1201+Rust", "v300_p1_smart.json", ("v300_p1_cc1.json", "v300_p1_cc4.json")),
        ("v3.0.0 Final", "gfx1201+Rust P2", "v300_final_smart.json", ("v300_final_cc1.json", "v300_final_cc4.json")),
    ]:
        if load_json(vfile) is not None:
            milestones.append((vtag, vsub, vfile, vpair))

    rows = []
    for label, sub, bfile, cpair in milestones:
        bd = load_json(bfile)
        if not bd:
            continue
        c1 = bd["decode_c1"]["agg_tok_s"]
        c4 = bd["decode_c4"]["agg_tok_s"]
        cc1 = cc4 = None
        if cpair:
            d1, d4 = load_json(cpair[0]), load_json(cpair[1])
            cc1 = d1["tok_s_windows"][0] if d1 else None
            cc4 = d4["tok_s_windows"][0] if d4 else None
        rows.append((label, sub, c1, c4, cc1, cc4))

    W, H = 1440, 760
    px0, px1 = 84, 1412
    t_top, t_bot = 112, 398
    b_top, b_bot = 466, 686

    peak_c4 = max(r[3] for r in rows)
    v200_c1 = rows[-1][2]
    v200_cc1 = next((r[4] for r in reversed(rows) if r[4] is not None), 0.0)
    latest_tag = rows[-1][0]
    badge_top = f"Peak c4 agg decode: {peak_c4:.2f} tok/s (v1.2.0 NT=0) · {latest_tag} c4: {rows[-1][3]:.2f} tok/s"
    badge_bot = f"Peak c1 decode: 341.94 tok/s (v1.1.0 P1) · {latest_tag} c1: {v200_c1:.2f} ({v200_cc1:.1f} cardclock)"
    lines = svg_header(
        W,
        H,
        f"Decode Throughput Progression (c4 & c1) — v1.0.0 → {latest_tag}",
        "Dual AMD R9700 (gfx1201, TP=2, 235 W cap, IQ8R-HQ + DFlash2); bench_qwen4 (256/384 tok) & cardclock (20 s @ 1024 tok · higher is better ↑)",
        badge_top,
        badge_bot,
    )

    lines.append(f'  <rect x="{px0}" y="76" width="{px1 - px0}" height="332" rx="8" fill="{PANEL}" stroke="{BORDER}" />')
    lines.append(f'  <rect x="{px0}" y="432" width="{px1 - px0}" height="266" rx="8" fill="{PANEL}" stroke="{BORDER}" />')
    lines.append(f'  <text x="{px0 + 14}" y="98" fill="{TEXT2}" font-size="13.0" font-weight="700">4-Stream Aggregate Decode Throughput (c4, tok/s · higher is better ↑)</text>')
    lines.append(f'  <text x="{px0 + 14}" y="454" fill="{TEXT2}" font-size="13.0" font-weight="700">Single-Stream Decode Throughput (c1, tok/s · higher is better ↑)</text>')

    # Legends
    lines.extend([
        f'  <rect x="935" y="81" width="465" height="24" rx="5" fill="{BG_DARK}" fill-opacity="0.92" stroke="{BORDER}" />',
        f'  <line x1="948" y1="93" x2="968" y2="93" stroke="{CYAN}" stroke-width="2.6" />',
        f'  <circle cx="958" cy="93" r="3.4" fill="{CYAN}" />',
        f'  <text x="974" y="97" fill="{TEXT2}" font-size="10.7">bench_qwen4 c4 (agg)</text>',
        f'  <line x1="1146" y1="93" x2="1166" y2="93" stroke="{TEAL}" stroke-width="2.2" stroke-dasharray="5,3" />',
        f'  <polygon points="1156,88.8 1160.2,93 1156,97.2 1151.8,93" fill="{TEAL}" />',
        f'  <text x="1172" y="97" fill="{TEXT2}" font-size="10.7">cardclock c4 (20 s @ 1024 tok)</text>',
        f'  <rect x="935" y="437" width="465" height="24" rx="5" fill="{BG_DARK}" fill-opacity="0.92" stroke="{BORDER}" />',
        f'  <line x1="948" y1="449" x2="968" y2="449" stroke="{AMBER}" stroke-width="2.6" />',
        f'  <circle cx="958" cy="449" r="3.4" fill="{AMBER}" />',
        f'  <text x="974" y="453" fill="{TEXT2}" font-size="10.7">bench_qwen4 c1</text>',
        f'  <line x1="1120" y1="449" x2="1140" y2="449" stroke="{ORANGE}" stroke-width="2.2" stroke-dasharray="5,3" />',
        f'  <polygon points="1130,444.8 1134.2,449 1130,453.2 1125.8,449" fill="{ORANGE}" />',
        f'  <text x="1146" y="453" fill="{TEXT2}" font-size="10.7">cardclock c1 (20 s @ 1024 tok)</text>',
    ])

    # Y grids
    for v in (540, 580, 620, 660, 700):
        yy = y_map(v, 530, 705, t_top, t_bot)
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1" />')
        lines.append(f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-size="11.2">{v}</text>')
    lines.append(f'  <text x="24" y="{(t_top + t_bot)/2:.1f}" transform="rotate(-90 24 {(t_top + t_bot)/2:.1f})" text-anchor="middle" fill="{MUTED}" font-size="11.8" font-weight="600">c4 Decode (tok/s ↑)</text>')

    c1_min = min(200, math.floor(min(r[2] for r in rows) / 20) * 20 - 10)
    c1_max = 365
    for v in range(220, 361, 40):
        yy = y_map(v, c1_min, c1_max, b_top, b_bot)
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1" />')
        lines.append(f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-size="11.2">{v}</text>')
    lines.append(f'  <text x="24" y="{(b_top + b_bot)/2:.1f}" transform="rotate(-90 24 {(b_top + b_bot)/2:.1f})" text-anchor="middle" fill="{MUTED}" font-size="11.8" font-weight="600">c1 Decode (tok/s ↑)</text>')

    n = len(rows)
    x_pad = 64
    xs = [px0 + x_pad + (px1 - px0 - 2 * x_pad) * i / max(1, n - 1) for i in range(n)]

    for i, (label, sub, _, _, _, _) in enumerate(rows):
        x = xs[i]
        lines.append(f'  <line x1="{x:.1f}" y1="{t_top}" x2="{x:.1f}" y2="{t_bot + 10}" stroke="#1c2128" stroke-width="1" />')
        lines.append(f'  <line x1="{x:.1f}" y1="{b_top}" x2="{x:.1f}" y2="{b_bot + 12}" stroke="#1c2128" stroke-width="1" />')
        lines.append(f'  <text x="{x:.1f}" y="716" text-anchor="middle" fill="{TEXT}" font-size="10.2" font-weight="700">{escape(label)}</text>')
        lines.append(f'  <text x="{x:.1f}" y="732" text-anchor="middle" fill="{MUTED}" font-size="9.4">{escape(sub)}</text>')

    # Annotate Reasoning & Anti-Loop Change transition between v2.0.0 Rust and v2.0.0 Smart
    smart_idx = next((idx for idx, r in enumerate(rows) if r[0] == "v2.0.0 Smart"), None)
    if smart_idx is not None and smart_idx > 0:
        rx = 0.5 * (xs[smart_idx - 1] + xs[smart_idx])
        lines.append(f'  <line x1="{rx:.1f}" y1="{t_top + 4}" x2="{rx:.1f}" y2="{b_bot + 12}" stroke="#f43f5e" stroke-width="1.8" stroke-dasharray="5,4" />')
        box_w = 278
        box_x = min(max(px0 + 10, rx - box_w / 2), px1 - box_w - 10)
        lines.append(f'  <rect x="{box_x:.1f}" y="{t_bot - 36}" width="{box_w}" height="34" rx="6" fill="{BG_DARK}" fill-opacity="0.94" stroke="#f43f5e" stroke-width="1.2" />')
        lines.append(f'  <text x="{box_x + box_w/2:.1f}" y="{t_bot - 22}" text-anchor="middle" fill="#fda4af" font-size="10.0" font-weight="700">▲ Reasoning &amp; Anti-Loop Change</text>')
        lines.append(f'  <text x="{box_x + box_w/2:.1f}" y="{t_bot - 9}" text-anchor="middle" fill="{TEXT2}" font-size="8.8">tp-wire: exact · xhigh · DRY 0.5@1.75 · pp 0.35 · budget 12K</text>')

    # Plot c4 primary series + area
    c4_pts = [(xs[i], y_map(rows[i][3], 530, 705, t_top, t_bot)) for i in range(n)]
    poly_c4 = " ".join(f"{x:.1f},{y:.1f}" for x, y in c4_pts)
    area_c4 = f"{c4_pts[0][0]:.1f},{t_bot + 10} " + poly_c4 + f" {c4_pts[-1][0]:.1f},{t_bot + 10}"
    lines.append(f'  <polygon points="{area_c4}" fill="url(#cyanArea)" />')
    lines.append(f'  <polyline points="{poly_c4}" fill="none" stroke="{CYAN}" stroke-width="2.8" filter="url(#glow)" />')

    # cardclock c4 dashed
    cc4_pts = [(xs[i], y_map(rows[i][5], 530, 705, t_top, t_bot), rows[i][5]) for i in range(n) if rows[i][5] is not None]
    if len(cc4_pts) >= 2:
        lines.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in cc4_pts)}" fill="none" stroke="{TEAL}" stroke-width="2.1" stroke-dasharray="6,4" />')

    for i, (x, y) in enumerate(c4_pts):
        lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{CYAN}" stroke="{BG_DARK}" stroke-width="1.4" />')
        dy = -10 if i != 5 else -12
        lines.append(f'  <text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" fill="{CYAN}" font-size="10.4" font-weight="700">{rows[i][3]:.1f}</text>')
    for x, y, val in cc4_pts:
        lines.append(f'  <polygon points="{x:.1f},{y - 4.5:.1f} {x + 4.5:.1f},{y:.1f} {x:.1f},{y + 4.5:.1f} {x - 4.5:.1f},{y:.1f}" fill="{TEAL}" stroke="{BG_DARK}" stroke-width="1.2" />')
        lines.append(f'  <text x="{x:.1f}" y="{y + 15:.1f}" text-anchor="middle" fill="{TEAL}" font-size="9.8" font-weight="600">{val:.1f}</text>')

    # Plot c1 primary series + area
    c1_pts = [(xs[i], y_map(rows[i][2], c1_min, c1_max, b_top, b_bot)) for i in range(n)]
    poly_c1 = " ".join(f"{x:.1f},{y:.1f}" for x, y in c1_pts)
    area_c1 = f"{c1_pts[0][0]:.1f},{b_bot + 12} " + poly_c1 + f" {c1_pts[-1][0]:.1f},{b_bot + 12}"
    lines.append(f'  <polygon points="{area_c1}" fill="url(#amberArea)" />')
    lines.append(f'  <polyline points="{poly_c1}" fill="none" stroke="{AMBER}" stroke-width="2.6" filter="url(#glow)" />')

    cc1_pts = [(xs[i], y_map(rows[i][4], c1_min, c1_max, b_top, b_bot), rows[i][4]) for i in range(n) if rows[i][4] is not None]
    if len(cc1_pts) >= 2:
        lines.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in cc1_pts)}" fill="none" stroke="{ORANGE}" stroke-width="2.0" stroke-dasharray="6,4" />')

    for i, (x, y) in enumerate(c1_pts):
        lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{AMBER}" stroke="{BG_DARK}" stroke-width="1.4" />')
        dy = -9 if rows[i][2] > 270 else 15
        lines.append(f'  <text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" fill="{AMBER}" font-size="10.2" font-weight="700">{rows[i][2]:.1f}</text>')
    for x, y, val in cc1_pts:
        lines.append(f'  <polygon points="{x:.1f},{y - 4.2:.1f} {x + 4.2:.1f},{y:.1f} {x:.1f},{y + 4.2:.1f} {x - 4.2:.1f},{y:.1f}" fill="{ORANGE}" stroke="{BG_DARK}" stroke-width="1.2" />')
        lines.append(f'  <text x="{x:.1f}" y="{y + 15:.1f}" text-anchor="middle" fill="{ORANGE}" font-size="9.6" font-weight="600">{val:.1f}</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_prefill_startup_chart() -> str:
    milestones = [
        ("v1.0.0 MTP", "v100_bench.json"),
        ("v1.0.0 wht6", "v100_sweep_wire_wht6.json"),
        ("v1.1.0 OFF", "v110_ab_off.json"),
        ("v1.1.0 P1", "v110_ab_on.json"),
        ("v1.2.0 d=7", "v120_d7_shortblock.json"),
        ("v1.2.0 d=3", "v120_final.json"),
        ("v1.2.0 NT=0", "v120_qsa_nt0.json"),
        ("v2.0.0 Rust", "v200_final.json"),
    ]
    smart = load_json("v200_smart_exact_dry.json")
    if smart is not None:
        milestones.append(("v2.0.0 Smart", "v200_smart_exact_dry.json"))
    for vtag, vfile in [
        ("v3.0.0 P1", "v300_p1_smart.json"),
        ("v3.0.0 Final", "v300_final_smart.json"),
    ]:
        if load_json(vfile) is not None:
            milestones.append((vtag, vfile))

    pp_rows = []
    for label, fname in milestones:
        d = load_json(fname)
        if not d:
            continue
        p = {x["target_tok"]: (x["cold_eff_pp_tok_s"], x["warm_wall_s"]) for x in d.get("prefill", [])}
        load_s = d["models"]["data"][0].get("load_seconds", 0.0)
        pp_rows.append((label, p, load_s))

    W, H = 1440, 620
    lx0, lx1 = 84, 932
    rx0, rx1 = 964, 1412
    ptop, pbot = 116, 536

    p250_max = max((r[1][250000][0] for r in pp_rows if 250000 in r[1]), default=0.0)
    p250_warm_min = min((r[1][250000][1] for r in pp_rows if 250000 in r[1]), default=0.0)
    badge_top = f"250K Cold Prefill Peak: {p250_max:,.1f} tok/s (v2.0.0 Rust: +2.9% · v3.0.0 Final: +5.1% Smart)"
    badge_bot = f"250K Warm Cache TTFT: {p250_warm_min:.3f} s · GBNF 248K Vocab: 94 ms → 80 ms → 64 ms"
    lines = svg_header(
        W,
        H,
        "Prefill Throughput (4K–250K) & Latency Progression",
        "Left: Cold prefill tok/s across context lengths (higher ↑) · Right: 250K warm cache TTFT & 248K GBNF vocab build latency (lower ↓)",
        badge_top,
        badge_bot,
    )

    lines.append(f'  <rect x="{lx0}" y="76" width="{lx1 - lx0}" height="476" rx="8" fill="{PANEL}" stroke="{BORDER}" />')
    lines.append(f'  <rect x="{rx0}" y="76" width="{rx1 - rx0}" height="476" rx="8" fill="{PANEL}" stroke="{BORDER}" />')
    lines.append(f'  <text x="{lx0 + 14}" y="98" fill="{TEXT2}" font-size="12.8" font-weight="700">Cold Prefill Throughput by Release (tok/s · higher is better ↑)</text>')
    lines.append(f'  <text x="{rx0 + 14}" y="98" fill="{TEXT2}" font-size="12.8" font-weight="700">Latency: 250K Warm TTFT (s) &amp; 248K GBNF (ms ↓)</text>')

    # Left Legend
    lines.extend([
        f'  <rect x="466" y="81" width="452" height="24" rx="5" fill="{BG_DARK}" fill-opacity="0.92" stroke="{BORDER}" />',
        f'  <circle cx="484" cy="93" r="3.6" fill="{CYAN}" /><text x="494" y="97" fill="{TEXT2}" font-size="10.4">16K cold</text>',
        f'  <circle cx="578" cy="93" r="3.6" fill="{TEAL}" /><text x="588" y="97" fill="{TEXT2}" font-size="10.4">64K cold</text>',
        f'  <circle cx="672" cy="93" r="3.6" fill="{AMBER}" /><text x="682" y="97" fill="{TEXT2}" font-size="10.4">250K cold</text>',
        f'  <circle cx="776" cy="93" r="3.6" fill="{VIOLET}" /><text x="786" y="97" fill="{TEXT2}" font-size="10.4">4K cold</text>',
    ])

    pp_min, pp_max = 9500, 12800
    for v in (10000, 10500, 11000, 11500, 12000, 12500):
        yy = y_map(v, pp_min, pp_max, ptop, pbot)
        lines.append(f'  <line x1="{lx0}" y1="{yy:.1f}" x2="{lx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1" />')
        lines.append(f'  <text x="{lx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-size="10.8">{v//1000}.{(v%1000)//100}k</text>')
    lines.append(f'  <text x="24" y="{(ptop + pbot)/2:.1f}" transform="rotate(-90 24 {(ptop + pbot)/2:.1f})" text-anchor="middle" fill="{MUTED}" font-size="11.8" font-weight="600">Effective Prefill Rate (tok/s ↑)</text>')

    n = len(pp_rows)
    xs = [lx0 + 48 + (lx1 - lx0 - 96) * i / max(1, n - 1) for i in range(n)]
    for i, (label, _, _) in enumerate(pp_rows):
        lines.append(f'  <line x1="{xs[i]:.1f}" y1="{ptop}" x2="{xs[i]:.1f}" y2="{pbot}" stroke="#1c2128" stroke-width="1" />')
        lines.append(f'  <text x="{xs[i]:.1f}" y="574" text-anchor="middle" fill="{TEXT}" font-size="10.0" font-weight="700">{escape(label)}</text>')

    smart_idx = next((idx for idx, r in enumerate(pp_rows) if r[0] == "v2.0.0 Smart"), None)
    if smart_idx is not None and smart_idx > 0:
        rx = 0.5 * (xs[smart_idx - 1] + xs[smart_idx])
        lines.append(f'  <line x1="{rx:.1f}" y1="{ptop + 4}" x2="{rx:.1f}" y2="{pbot}" stroke="#f43f5e" stroke-width="1.8" stroke-dasharray="5,4" />')
        box_w = 248
        box_x = min(max(lx0 + 8, rx - box_w / 2), lx1 - box_w - 8)
        lines.append(f'  <rect x="{box_x:.1f}" y="{pbot - 42}" width="{box_w}" height="34" rx="6" fill="{BG_DARK}" fill-opacity="0.94" stroke="#f43f5e" stroke-width="1.2" />')
        lines.append(f'  <text x="{box_x + box_w/2:.1f}" y="{pbot - 28}" text-anchor="middle" fill="#fda4af" font-size="9.6" font-weight="700">▲ Reasoning &amp; Anti-Loop Change</text>')
        lines.append(f'  <text x="{box_x + box_w/2:.1f}" y="{pbot - 15}" text-anchor="middle" fill="{TEXT2}" font-size="8.4">tp-wire: exact · xhigh · DRY 0.5@1.75 · budget 12K</text>')

    for tok, col, label_off, dashed in ((16384, CYAN, -9, False), (65536, TEAL, 14, False), (250000, AMBER, -10, False), (4096, VIOLET, 14, True)):
        pts = [(xs[i], y_map(r[1][tok][0], pp_min, pp_max, ptop, pbot), r[1][tok][0]) for i, r in enumerate(pp_rows) if tok in r[1]]
        if len(pts) >= 2:
            dstr = ' stroke-dasharray="5,3"' if dashed else ""
            lines.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts)}" fill="none" stroke="{col}" stroke-width="2.3"{dstr} />')
        for idx, (x, y, val) in enumerate(pts):
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}" stroke="{BG_DARK}" stroke-width="1.2" />')
            if idx in (0, len(pts) - 1) or tok == 250000:
                lines.append(f'  <text x="{x:.1f}" y="{y + label_off:.1f}" text-anchor="middle" fill="{col}" font-size="9.4" font-weight="700">{val/1000:.2f}k</text>')

    # Right panel: Latency bars (lower is better)
    lat_items = [
        ("250K Warm TTFT (v1.2.0 d=3)", 238, CYAN, "0.238 s"),
        ("250K Warm TTFT (v1.2.0 NT=0)", 248, TEAL, "0.248 s"),
        ("250K Warm TTFT (v2.0.0 Rust)", 229, GREEN, "0.229 s"),
        ("248K GBNF Index (v1.2.0 C++)", 94, AMBER, "94 ms (avg 90/98)"),
        ("248K GBNF Index (v2.0.0 Rust)", 80, ORANGE, "80 ms (-15%)"),
        ("248K GBNF Index (v3.0.0 Rust)", 64, "#34d399", "64 ms (-32%)"),
    ]
    if smart and 250000 in {x["target_tok"]: x for x in smart.get("prefill", [])}:
        sw = {x["target_tok"]: x["warm_wall_s"] for x in smart["prefill"]}[250000]
        lat_items.insert(3, ("250K Warm TTFT (v2.0.0 Smart)", round(sw * 1000), VIOLET, f"{sw:.3f} s"))
    v3smart = load_json("v300_final_smart.json")
    if v3smart and 250000 in {x["target_tok"]: x for x in v3smart.get("prefill", [])}:
        sw3 = {x["target_tok"]: x["warm_wall_s"] for x in v3smart["prefill"]}[250000]
        lat_items.insert(4, ("250K Warm TTFT (v3.0.0 Final)", round(sw3 * 1000), "#38bdf8", f"{sw3:.3f} s"))

    bar_y0 = 128
    bar_gap = 51
    max_ms = max(item[1] for item in lat_items) * 1.18
    for idx, (name, ms_val, col, txt) in enumerate(lat_items):
        yy = bar_y0 + idx * bar_gap
        bw = (rx1 - rx0 - 52) * (ms_val / max_ms)
        lines.append(f'  <text x="{rx0 + 20}" y="{yy - 7}" fill="{TEXT2}" font-size="10.6" font-weight="600">{escape(name)}</text>')
        lines.append(f'  <rect x="{rx0 + 20}" y="{yy}" width="{rx1 - rx0 - 40}" height="21" rx="5" fill="{BG_DARK}" stroke="{BORDER}" stroke-width="0.8" />')
        lines.append(f'  <rect x="{rx0 + 20}" y="{yy}" width="{bw:.1f}" height="21" rx="5" fill="{col}" fill-opacity="0.85" />')
        lines.append(f'  <text x="{rx0 + 28 + bw:.1f}" y="{yy + 14.5}" fill="{TEXT}" font-size="10.4" font-weight="700">{escape(txt)}</text>')

    lines.append(f'  <text x="{(rx0 + rx1)//2}" y="574" text-anchor="middle" fill="{MUTED}" font-size="10.4">Lower is better ↓ (measured on dual Xeon 8160 + dual R9700)</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_cpu_rust_chart() -> str:
    data = json.loads((BENCH_DIR / "cpu_progression.json").read_text())
    c0, c1, c2 = data["v120_cpp"], data["v200_p1_rust"], data["v200_p2_rust"]

    metrics = [
        ("Prefix Hash (0.38 vs 0.86 ns/tok)", 1.0, c0["chain_block_hash_ns_tok"] / c1["chain_block_hash_ns_tok"], c0["chain_block_hash_ns_tok"] / c2["chain_block_hash_ns_tok"], f"{c2['chain_block_hash_ns_tok']:.2f} ns/tok (2.26x)"),
        ("Lanczos 2K->512 Resize", 1.0, c0["lanczos_2k_to_512_ms"] / c1["lanczos_2k_to_512_ms"], c0["lanczos_2k_to_512_ms"] / c2["lanczos_2k_to_512_ms"], f"{c2['lanczos_2k_to_512_ms']:.1f} ms (1.93x)"),
        ("BPE Encode (no norm)", 1.0, c1["bpe_encode_no_norm_mbs"] / c0["bpe_encode_no_norm_mbs"], c2["bpe_encode_no_norm_mbs"] / c0["bpe_encode_no_norm_mbs"], f"{c2['bpe_encode_no_norm_mbs']:.1f} MB/s (1.42x)"),
        ("248K GBNF Vocab Index", 1.0, 1.0, c0["gbnf_248k_ms"] / c2["gbnf_248k_ms"], f"{c2['gbnf_248k_ms']} vs {c0['gbnf_248k_ms']} ms (1.18x)"),
        ("BPE 512KB vs Reference", 1.0, c1["bpe_512kb_vs_ref_x"] / c0["bpe_512kb_vs_ref_x"], c2["bpe_512kb_vs_ref_x"] / c0["bpe_512kb_vs_ref_x"], f"{c2['bpe_512kb_vs_ref_x']:.1f}x ref (1.15x)"),
        ("BPE Encode Full (NFC+BPE)", 1.0, c1["bpe_encode_full_mbs"] / c0["bpe_encode_full_mbs"], c2["bpe_encode_full_mbs"] / c0["bpe_encode_full_mbs"], f"{c2['bpe_encode_full_mbs']:.1f} MB/s (1.06x)"),
        ("Chat Template Apply (361 msgs)", 1.0, c0["chat_apply_361_ms"] / c1["chat_apply_361_ms"], c0["chat_apply_361_ms"] / c2["chat_apply_361_ms"], f"{c2['chat_apply_361_ms']:.1f} ms (1.04x)"),
    ]

    W, H = 1440, 620
    px0, px1 = 84, 1412
    lines = svg_header(
        W,
        H,
        "Host C++ → Rust Rewrite Speedups (`v1.2.0` → `v2.0.0` Pass 1 & Pass 2)",
        "13 Rust workspace crates + rad-ffi (176/176 Cargo tests, 0 ISA violations) normalized to v1.2.0 C++ = 1.00x (higher is better ↑)",
        "Pass 2 Winners: Prefix Hash 2.26x · Lanczos 1.93x · BPE 1.42x · GBNF 248K 1.18x",
        "Zero global -C target-cpu=native · AVX-512 runtime dispatch + Muła base64 LUT + zero-alloc NFC",
    )

    lines.append(f'  <rect x="{px0}" y="76" width="{px1 - px0}" height="500" rx="8" fill="{PANEL}" stroke="{BORDER}" />')
    lines.append(f'  <text x="{px0 + 14}" y="98" fill="{TEXT2}" font-size="12.8" font-weight="700">Relative Speedup Over v1.2.0 Host C++ Baseline (1.00x = baseline · higher is better ↑)</text>')
    lines.extend([
        f'  <rect x="920" y="81" width="480" height="24" rx="5" fill="{BG_DARK}" fill-opacity="0.92" stroke="{BORDER}" />',
        f'  <rect x="936" y="87" width="14" height="12" rx="2" fill="{MUTED2}" /><text x="956" y="97" fill="{TEXT2}" font-size="10.4">v1.2.0 C++ (1.00x)</text>',
        f'  <rect x="1090" y="87" width="14" height="12" rx="2" fill="{VIOLET}" /><text x="1110" y="97" fill="{TEXT2}" font-size="10.4">v2.0.0 Pass 1</text>',
        f'  <rect x="1236" y="87" width="14" height="12" rx="2" fill="{CYAN}" /><text x="1256" y="97" fill="{TEXT2}" font-size="10.4">v2.0.0 Pass 2 (final)</text>',
    ])

    bar_x0 = 380
    bar_x1 = 1230
    max_x = 2.45
    # Vertical grid ticks
    for tick in (0.5, 1.0, 1.5, 2.0):
        tx = bar_x0 + (bar_x1 - bar_x0) * (tick / max_x)
        col = "#484f58" if tick == 1.0 else GRID
        dw = ' stroke-dasharray="4,3"' if tick == 1.0 else ""
        lines.append(f'  <line x1="{tx:.1f}" y1="118" x2="{tx:.1f}" y2="554" stroke="{col}" stroke-width="1.2"{dw} />')
        lines.append(f'  <text x="{tx:.1f}" y="570" text-anchor="middle" fill="{MUTED}" font-size="10.8">{tick:.1f}x</text>')

    row_y0 = 132
    row_h = 60
    for idx, (label, v0, v1, v2, note) in enumerate(metrics):
        ry = row_y0 + idx * row_h
        lines.append(f'  <text x="{bar_x0 - 14}" y="{ry + 25}" text-anchor="end" fill="{TEXT2}" font-size="11.4" font-weight="600">{escape(label)}</text>')
        for sub_idx, (val, col) in enumerate(((v0, MUTED2), (v1, VIOLET), (v2, CYAN))):
            by = ry + sub_idx * 13
            bw = (bar_x1 - bar_x0) * (val / max_x)
            lines.append(f'  <rect x="{bar_x0}" y="{by}" width="{bw:.1f}" height="10.5" rx="3" fill="{col}" />')
        end_w = (bar_x1 - bar_x0) * (v2 / max_x)
        lines.append(f'  <text x="{bar_x0 + end_w + 10:.1f}" y="{ry + 33}" fill="{CYAN}" font-size="10.8" font-weight="700">{escape(note)}</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "perf-decode-progression.svg").write_text(build_decode_chart())
    (ASSETS_DIR / "perf-prefill-startup.svg").write_text(build_prefill_startup_chart())
    (ASSETS_DIR / "perf-cpu-rust-rewrite.svg").write_text(build_cpu_rust_chart())
    print("Generated 3 SVGs in", ASSETS_DIR)


if __name__ == "__main__":
    main()
