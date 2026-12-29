#!/usr/bin/env python3
"""Generate publication-quality dark-theme SVG charts for Ling-3.2-Flash Radiance v3.6.0.

All plotted GPU metrics are verified through v3.5.0 (docs/benchmarks-v*.md).
v3.6.0* (commit 99973b8c) is marked as Track-4 GPU verification pending with zero fabricated tok/s.
"""

from __future__ import annotations

import html
from pathlib import Path
import xml.etree.ElementTree as ET

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#0d1117"
CARD = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#d29922"
PURPLE = "#bc8cff"
RED = "#f85149"
TEAL = "#39c5cf"
GRAY = "#6e7681"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}">',
        f'  <rect width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        f'  <rect x="16" y="16" width="{w - 32}" height="{h - 32}" rx="10" fill="{CARD}" stroke="{GRID}" stroke-width="1"/>',
        f'  <text x="42" y="52" fill="{TEXT}" font-size="20.5" font-weight="700">{html.escape(title)}</text>',
        f'  <text x="42" y="75" fill="{MUTED}" font-size="12.0">{html.escape(subtitle)}</text>',
    ]


def add_vbar(
    lines: list[str],
    x: float,
    baseline_y: float,
    w: float,
    val: float,
    ymax: float,
    plot_h: float,
    fill: str,
    rx: float = 3.5,
    opacity: float = 0.93,
) -> tuple[float, float]:
    bh = (val / ymax) * plot_h
    by = baseline_y - bh
    assert abs((by + bh) - baseline_y) < 1e-6, f"bar geometry mismatch: {by} + {bh} != {baseline_y}"
    assert bh >= 0.0 and w > 0.0
    lines.append(
        f'  <rect x="{x:.1f}" y="{by:.1f}" width="{w:.1f}" height="{bh:.1f}" '
        f'rx="{rx:.1f}" fill="{fill}" opacity="{opacity:.2f}"/>'
    )
    return by, bh


def write_svg(name: str, lines: list[str]) -> Path:
    lines.append("</svg>")
    text = "\n".join(lines) + "\n"
    for bad in ("NaN", "undefined", "null", "5975WX"):
        assert bad not in text, f"Forbidden token {bad!r} found in {name}"
    p = OUT_DIR / name
    p.write_text(text, encoding="utf-8")
    ET.parse(p)
    return p


def fmt_half_up(val: float, decimals: int = 0) -> str:
    factor = 10 ** decimals
    rounded = int(val * factor + 0.5 + 1e-9) / factor
    if decimals == 0:
        return f"{int(rounded):,}"
    return f"{rounded:,.{decimals}f}"


def chart_decode_progression() -> Path:
    w, h = 1120, 558
    s = svg_header(
        w,
        h,
        "Ling-3.2-Flash Decode Throughput Progression (Dual R9700 gfx1201)",
        "v1.1.0 -> v3.5.0 verified | v3.6.0* (99973b8c backports; Track-4 GPU verification pending) | Higher is better ↑",
    )

    stages = [
        ("v1.1.0", "(BF16 KV)"),
        ("v2.1.0", "(i8 KV)"),
        ("v3.0.0", "(AVX-512BW)"),
        ("v3.2.0", "(UD-IQ6KDA)"),
        ("v3.3.0", "(32K tiled)"),
        ("v3.4.0", "(shexp ovlp)"),
        ("v3.5.0", "(coupled)"),
        ("v3.6.0*", "(Track-4)"),
    ]
    series = [
        ("c=1 Decode (t=1.0 in v3.5)", [8.81, 10.44, 36.20, 36.41, 35.28, 36.54, 46.38], BLUE),
        ("c=2 Aggregate", [9.17, 11.35, 29.33, 29.33, 44.43, 50.81, 46.34], GREEN),
        ("Agentic Peak (T1-T7)", [None, None, None, 38.70, 44.46, 57.29, 49.85], PURPLE),
    ]

    x0, y0, pw, ph = 86, 134, 982, 282
    baseline_y = y0 + ph
    ymax = 65.0

    for tick in range(0, 61, 10):
        ty = baseline_y - (tick / ymax) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0 + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0 - 12}" y="{ty + 4:.1f}" fill="{MUTED}" font-size="12" text-anchor="end">{tick}</text>')
    s.append(f'  <line x1="{x0}" y1="{baseline_y:.1f}" x2="{x0 + pw}" y2="{baseline_y:.1f}" stroke="{GRID}" stroke-width="1.2"/>')
    s.append(
        f'  <text x="34" y="{y0 + ph / 2:.1f}" fill="{MUTED}" font-size="12" text-anchor="middle" '
        f'transform="rotate(-90 34 {y0 + ph / 2:.1f})">tok/s</text>'
    )

    # 20.0 tok/s goal floor line
    gy = baseline_y - (20.0 / ymax) * ph
    s.append(f'  <line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="{AMBER}" stroke-width="1.6" stroke-dasharray="7,5"/>')
    s.append(f'  <rect x="{x0 + 8}" y="{gy - 23:.1f}" width="174" height="19" rx="4" fill="{BG}" stroke="{AMBER}" stroke-width="0.9"/>')
    s.append(f'  <text x="{x0 + 16}" y="{gy - 10:.1f}" fill="{AMBER}" font-size="10.8" font-weight="600">Goal Floor: 20.0 tok/s</text>')

    group_w = pw / len(stages)
    bar_w = 24.0
    gap = 4.0

    for gi, (l1, l2) in enumerate(stages):
        cx = x0 + gi * group_w + group_w / 2
        if l1 == "v3.5.0":
            s.append(
                f'  <rect x="{x0 + gi * group_w + 5:.1f}" y="{y0 - 6}" width="{group_w - 10:.1f}" '
                f'height="{ph + 10}" rx="6" fill="#172b20" opacity="0.45"/>'
            )
        elif l1 == "v3.6.0*":
            s.append(
                f'  <rect x="{x0 + gi * group_w + 8:.1f}" y="{y0 + 16}" width="{group_w - 16:.1f}" '
                f'height="{ph - 18}" rx="6" fill="#211d12" stroke="{AMBER}" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.90"/>'
            )
            s.append(f'  <text x="{cx:.1f}" y="{y0 + ph / 2 - 20:.1f}" fill="{AMBER}" font-size="11.0" font-weight="700" text-anchor="middle">Track-4</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0 + ph / 2 - 3:.1f}" fill="{TEXT}" font-size="10.0" font-weight="600" text-anchor="middle">GPU</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0 + ph / 2 + 12:.1f}" fill="{TEXT}" font-size="10.0" font-weight="600" text-anchor="middle">pending</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0 + ph / 2 + 30:.1f}" fill="{MUTED}" font-size="8.8" text-anchor="middle">(no unmeasured</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0 + ph / 2 + 42:.1f}" fill="{MUTED}" font-size="8.8" text-anchor="middle">tok/s)</text>')
            s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 24}" fill="{AMBER}" font-size="11.8" font-weight="700" text-anchor="middle">{html.escape(l1)}</text>')
            s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 40}" fill="{MUTED}" font-size="9.8" text-anchor="middle">{html.escape(l2)}</text>')
            continue

        present = [(si, vals[gi], col) for si, (_, vals, col) in enumerate(series) if vals[gi] is not None]
        tbw = len(present) * bar_w + (len(present) - 1) * gap
        gx = cx - tbw / 2
        for pi, (_, val, color) in enumerate(present):
            bx = gx + pi * (bar_w + gap)
            by, _ = add_vbar(s, bx, baseline_y, bar_w, float(val), ymax, ph, color)
            s.append(
                f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" '
                f'fill="{GREEN if l1 == "v3.5.0" else TEXT}" font-size="9.1" font-weight="600" text-anchor="middle">{fmt_half_up(float(val), 1)}</text>'
            )

        s.append(
            f'  <text x="{cx:.1f}" y="{baseline_y + 24}" fill="{GREEN if l1 == "v3.5.0" else TEXT}" '
            f'font-size="11.8" font-weight="700" text-anchor="middle">{html.escape(l1)}</text>'
        )
        s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 40}" fill="{MUTED}" font-size="9.8" text-anchor="middle">{html.escape(l2)}</text>')

    # Callout badge
    s.append(f'  <rect x="448" y="95" width="620" height="24" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1"/>')
    s.append(
        f'  <text x="758" y="111" fill="{GREEN}" font-size="10.9" font-weight="700" text-anchor="middle">'
        f'v3.5.0 verified: 46.38 c=1s | 64.06% MTP | 91.67s agent wall (-18.4%) | 3.96s warm TTFT'
        f'</text>'
    )

    # Legend
    lx = 86
    for label, _, color in series:
        s.append(f'  <rect x="{lx}" y="471" width="12" height="12" rx="3" fill="{color}"/>')
        s.append(f'  <text x="{lx + 17}" y="481" fill="{TEXT}" font-size="11.0">{html.escape(label)}</text>')
        lx += 210 if "t=1.0" in label else 160
    s.append(f'  <text x="1068" y="481" fill="{MUTED}" font-size="9.8" text-anchor="end">v3.5.0 greedy c=1: 43.76 | W2A agentic med: 54.50 (W2B: 42.47)</text>')
    s.append(
        f'  <text x="86" y="504" fill="{AMBER}" font-size="9.8">'
        f'*v3.6.0 (99973b8c): RADIANCE_ARENA_MIN_LEVEL=32, RADIANCE_MLA_PAGED_MR=1, RADIANCE_THINK_MAX_FRAC=0.75, RADIANCE_MEDIA_DECODE_CACHE=1'
        f'</text>'
    )
    s.append(
        f'  <text x="86" y="520" fill="{AMBER}" font-size="9.8">'
        f'Backports: SHA-256 VisionCache, allow_trigger + kMaxMasks=4096, O(1) SchemaCache, !staging_ ct_on() — Track-4 GPU verification pending.'
        f'</text>'
    )
    return write_svg("v3_decode_progression.svg", s)


def chart_prefill_context_scaling() -> Path:
    w, h = 1120, 514
    s = svg_header(
        w,
        h,
        "True 0%-Cached Cold Prefill Scaling (v3.3.0 -> v3.5.0, v3.6.0* Pending)",
        "Dual R9700 gfx1201 TP=2 | cold_cached_tokens == 0 | PM=16 + kCtMaxRows=4096 + RB=0 Spill Fix | Higher is better ↑",
    )

    ctxs = [
        ("1.1K", "2.62x"),
        ("3.2K*", "2.0x fix"),
        ("8.4K", "10.29s (0.29s)"),
        ("19.6K", "11.73s (0.33s)"),
        ("33.9K", "+17.0% (0.32s)"),
        ("67.7K", "+8.0% (0.29s)"),
        ("130.1K", "85.91s (0.37s)"),
    ]
    series = [
        ("v3.3.0 (32K tiled)", [None, None, 591.8, 1638.7, 1734.0, 1721.1, 1529.4], GRAY),
        ("v3.4.0 (PM=256)", [193.1, 430.4, 817.6, 1631.4, 1661.9, 1660.2, 1474.5], BLUE),
        ("v3.5.0 (PM=16/4096)", [505.8, 851.0, 819.1, 1672.1, 1943.8, 1793.3, 1514.5], GREEN),
    ]

    x0, y0, pw, ph = 86, 134, 982, 260
    baseline_y = y0 + ph
    ymax = 2200.0

    for tick in [0, 500, 1000, 1500, 2000]:
        ty = baseline_y - (tick / ymax) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0 + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0 - 12}" y="{ty + 4:.1f}" fill="{MUTED}" font-size="12" text-anchor="end">{tick}</text>')
    s.append(f'  <line x1="{x0}" y1="{baseline_y:.1f}" x2="{x0 + pw}" y2="{baseline_y:.1f}" stroke="{GRID}" stroke-width="1.2"/>')
    s.append(
        f'  <text x="34" y="{y0 + ph / 2:.1f}" fill="{MUTED}" font-size="12" text-anchor="middle" '
        f'transform="rotate(-90 34 {y0 + ph / 2:.1f})">tok/s</text>'
    )

    gw = pw / len(ctxs)
    bar_w = 27.0
    gap = 4.5
    for gi, (ctx_lbl, note) in enumerate(ctxs):
        cx = x0 + gi * gw + gw / 2
        present = [(si, vals[gi], col) for si, (_, vals, col) in enumerate(series) if vals[gi] is not None]
        tbw = len(present) * bar_w + (len(present) - 1) * gap
        gx = cx - tbw / 2
        for pi, (si, val, color) in enumerate(present):
            bx = gx + pi * (bar_w + gap)
            by, _ = add_vbar(s, bx, baseline_y, bar_w, float(val), ymax, ph, color)
            lbl = f"~{fmt_half_up(float(val), 0)}" if (ctx_lbl == "3.2K*" and si == 1) else fmt_half_up(float(val), 0)
            s.append(
                f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" '
                f'fill="{GREEN if si == 2 else TEXT}" font-size="8.9" font-weight="{"700" if si == 2 else "600"}" text-anchor="middle">{lbl}</text>'
            )
        s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 23}" fill="{TEXT}" font-size="12.2" font-weight="600" text-anchor="middle">{html.escape(ctx_lbl)}</text>')
        s.append(
            f'  <text x="{cx:.1f}" y="{baseline_y + 39}" fill="{GREEN if ("x" in note or "+" in note) else MUTED}" '
            f'font-size="9.4" font-weight="{"600" if ("x" in note or "+" in note) else "400"}" text-anchor="middle">{html.escape(note)}</text>'
        )

    s.append(f'  <rect x="478" y="95" width="590" height="24" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1"/>')
    s.append(
        f'  <text x="773" y="111" fill="{GREEN}" font-size="10.9" font-weight="700" text-anchor="middle">'
        f'12/12 NIAH PASS | 33.9K: 1,943.8 (+17.0%) | 130.1K Warm: 0.37s (232.2x vs cold)'
        f'</text>'
    )

    lx = 86
    for idx, (label, _, color) in enumerate(series):
        s.append(f'  <rect x="{lx}" y="449" width="12" height="12" rx="3" fill="{color}"/>')
        s.append(
            f'  <text x="{lx + 17}" y="459" fill="{GREEN if idx == 2 else TEXT}" font-size="11.2" '
            f'font-weight="{"700" if idx == 2 else "400"}">{html.escape(label)}</text>'
        )
        lx += 195
    s.append(f'  <text x="1068" y="459" fill="{MUTED}" font-size="9.8" text-anchor="end">*v3.4.0 3.2K bar uses 4.2K stager ref (430.4 tok/s); 1.7K v3.5.0 = 638.1 tok/s (2.25x).</text>')
    s.append(
        f'  <text x="86" y="481" fill="{AMBER}" font-size="9.8">'
        f'*v3.6.0 (99973b8c): adds !staging_ guard on Ctx::ct_on(), RADIANCE_ARENA_MIN_LEVEL=32, RADIANCE_MLA_PAGED_MR=1 — v3.5.0 numbers kept unchanged (Track-4 pending).'
        f'</text>'
    )
    return write_svg("prefill_context_scaling.svg", s)


def chart_vram_longctx_history() -> Path:
    w, h = 1120, 496
    s = svg_header(
        w,
        h,
        "130K+ Long-Context Decode & Warm TTFT History (v2.1.0 -> v3.5.0, v3.6.0* Pending)",
        "Left: 130K–135K Decode (tok/s, higher ↑) | Right: 130K+ Warm TTFT (seconds, lower ↓) | Dual R9700 gfx1201",
    )

    # Left panel: 130K-135K Decode
    lx0, y0, pw, ph = 80, 134, 462, 248
    baseline_y = y0 + ph
    ymax_d = 30.0
    s.append(f'  <text x="{lx0 + pw / 2}" y="112" fill="{TEXT}" font-size="13.5" font-weight="700" text-anchor="middle">130K–135K Decode (tok/s ↑)</text>')
    for tick in [0, 5, 10, 15, 20, 25, 30]:
        ty = baseline_y - (tick / ymax_d) * ph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0 + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0 - 10}" y="{ty + 4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}</text>')
    s.append(f'  <line x1="{lx0}" y1="{baseline_y:.1f}" x2="{lx0 + pw}" y2="{baseline_y:.1f}" stroke="{GRID}" stroke-width="1.2"/>')

    dec_items = [
        ("v2.1", 0.75, BLUE, ""),
        ("v3.0", 8.29, BLUE, ""),
        ("v3.2", 11.75, BLUE, ""),
        ("v3.3", 20.09, TEAL, "MR=0"),
        ("v3.4", 23.68, TEAL, "135.1K"),
        ("v3.5", 26.21, GREEN, "34.9x"),
        ("v3.6*", None, AMBER, "T4"),
    ]
    gw_d = pw / len(dec_items)
    bw_d = 42.0
    for i, (lbl, val, col, sub) in enumerate(dec_items):
        cx = lx0 + i * gw_d + gw_d / 2
        if val is None:
            s.append(
                f'  <rect x="{cx - bw_d / 2:.1f}" y="{y0 + 26}" width="{bw_d:.1f}" height="{ph - 28}" '
                f'rx="4" fill="#211d12" stroke="{AMBER}" stroke-width="1.1" stroke-dasharray="4,3" opacity="0.9"/>'
            )
            s.append(f'  <text x="{cx:.1f}" y="{y0 + ph / 2 + 4:.1f}" fill="{AMBER}" font-size="9.5" font-weight="700" text-anchor="middle">TBD</text>')
            s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 21}" fill="{AMBER}" font-size="10.5" font-weight="700" text-anchor="middle">{lbl}</text>')
            s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 36}" fill="{MUTED}" font-size="8.8" text-anchor="middle">{sub}</text>')
            continue
        bx = cx - bw_d / 2
        by, _ = add_vbar(s, bx, baseline_y, bw_d, val, ymax_d, ph, col, rx=4.0)
        s.append(
            f'  <text x="{cx:.1f}" y="{by - 6:.1f}" fill="{GREEN if lbl == "v3.5" else TEXT}" '
            f'font-size="9.8" font-weight="700" text-anchor="middle">{val:.2f}</text>'
        )
        s.append(
            f'  <text x="{cx:.1f}" y="{baseline_y + 21}" fill="{GREEN if lbl == "v3.5" else TEXT}" '
            f'font-size="10.5" font-weight="{"700" if lbl == "v3.5" else "600"}" text-anchor="middle">{lbl}</text>'
        )
        if sub:
            s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 36}" fill="{GREEN if lbl == "v3.5" else MUTED}" font-size="8.8" text-anchor="middle">{sub}</text>')

    # Right panel: 130K+ Warm TTFT
    rx0 = 610
    ymax_t = 30.0
    s.append(f'  <text x="{rx0 + pw / 2}" y="112" fill="{TEXT}" font-size="13.5" font-weight="700" text-anchor="middle">130K+ Warm TTFT (s ↓)</text>')
    for tick in [0, 10, 20, 30]:
        ty = baseline_y - (tick / ymax_t) * ph
        s.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0 + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{rx0 - 10}" y="{ty + 4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}s</text>')
    s.append(f'  <line x1="{rx0}" y1="{baseline_y:.1f}" x2="{rx0 + pw}" y2="{baseline_y:.1f}" stroke="{GRID}" stroke-width="1.2"/>')

    ttft_items = [
        ("v3.0", 27.44, RED, "no nearest"),
        ("v3.2", 0.46, BLUE, "59.7x"),
        ("v3.3", 0.29, TEAL, "294.6x"),
        ("v3.4", 0.38, TEAL, "232x"),
        ("v3.5", 0.37, GREEN, "232.2x"),
        ("v3.6*", None, AMBER, "T4"),
    ]
    gw_t = pw / len(ttft_items)
    bw_t = 48.0
    for i, (lbl, val, col, sub) in enumerate(ttft_items):
        cx = rx0 + i * gw_t + gw_t / 2
        if val is None:
            s.append(
                f'  <rect x="{cx - bw_t / 2:.1f}" y="{y0 + 26}" width="{bw_t:.1f}" height="{ph - 28}" '
                f'rx="4" fill="#211d12" stroke="{AMBER}" stroke-width="1.1" stroke-dasharray="4,3" opacity="0.9"/>'
            )
            s.append(f'  <text x="{cx:.1f}" y="{y0 + ph / 2 + 4:.1f}" fill="{AMBER}" font-size="9.5" font-weight="700" text-anchor="middle">TBD</text>')
            s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 21}" fill="{AMBER}" font-size="10.5" font-weight="700" text-anchor="middle">{lbl}</text>')
            s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 36}" fill="{MUTED}" font-size="8.8" text-anchor="middle">{sub}</text>')
            continue
        bx = cx - bw_t / 2
        by, _ = add_vbar(s, bx, baseline_y, bw_t, val, ymax_t, ph, col, rx=3.0)
        s.append(
            f'  <text x="{cx:.1f}" y="{by - 6:.1f}" fill="{GREEN if lbl == "v3.5" else "#ffa198" if col == RED else TEXT}" '
            f'font-size="10.0" font-weight="700" text-anchor="middle">{val:.2f}s</text>'
        )
        s.append(
            f'  <text x="{cx:.1f}" y="{baseline_y + 21}" fill="{GREEN if lbl == "v3.5" else TEXT}" '
            f'font-size="10.5" font-weight="{"700" if lbl == "v3.5" else "600"}" text-anchor="middle">{lbl}</text>'
        )
        s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 36}" fill="{GREEN if lbl == "v3.5" else MUTED}" font-size="8.8" text-anchor="middle">{sub}</text>')

    s.append(
        f'  <text x="42" y="444" fill="{MUTED}" font-size="10.2">'
        f'v3.5.0: perm VRAM expert slab 2,223 -> 3,097–3,102 slots/card (11.72 GiB), 5,832 total decode slots/card; pcache 9.37 GiB retained across zero-request restart.'
        f'</text>'
    )
    s.append(
        f'  <text x="42" y="464" fill="{AMBER}" font-size="9.9">'
        f'*v3.6.0 (99973b8c): Dockerfile sets RADIANCE_MLA_PAGED_MR=1 &amp; RADIANCE_ARENA_MIN_LEVEL=32; Track-4 GPU verification pending (no unmeasured v3.6.0 tok/s or TTFT).'
        f'</text>'
    )
    return write_svg("vram_experts_longctx_history.svg", s)


def chart_verbosity_iq() -> Path:
    w, h = 1120, 486
    s = svg_header(
        w,
        h,
        "10-Task Verbosity & Intelligence Suite (v1.1.0 -> v3.5.0, v3.6.0* Pending)",
        "scripts/bench_verbosity_iq.py (--reasoning-effort low) | Throughput (tok/s ↑) & Total Output Tokens (↓)",
    )

    items = [
        ("v1.1.0", 8.98, "9/10", "7,735 tok", GRAY, False),
        ("v2.1.0", 10.86, "10/10", "4,491 tok", BLUE, False),
        ("v3.0.0", 31.34, "10/10", "4,683 tok", BLUE, False),
        ("v3.2.0", 29.09, "10/10", "3,558 tok", BLUE, False),
        ("v3.3.0", 35.63, "10/10", "4,689 tok", TEAL, False),
        ("v3.4.0", 41.42, "10/10", "4,369 tok", TEAL, False),
        ("v3.5.0", 37.39, "10/10", "3,018 (-31%)", GREEN, True),
        ("v3.6.0*", None, "Track-4", "pending", AMBER, False),
    ]

    x0, y0, pw, ph = 84, 134, 984, 240
    baseline_y = y0 + ph
    ymax = 50.0

    for tick in [0, 10, 20, 30, 40, 50]:
        ty = baseline_y - (tick / ymax) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0 + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0 - 12}" y="{ty + 4:.1f}" fill="{MUTED}" font-size="12" text-anchor="end">{tick}</text>')
    s.append(f'  <line x1="{x0}" y1="{baseline_y:.1f}" x2="{x0 + pw}" y2="{baseline_y:.1f}" stroke="{GRID}" stroke-width="1.2"/>')
    s.append(
        f'  <text x="34" y="{y0 + ph / 2:.1f}" fill="{MUTED}" font-size="12" text-anchor="middle" '
        f'transform="rotate(-90 34 {y0 + ph / 2:.1f})">tok/s</text>'
    )

    s.append(f'  <rect x="444" y="95" width="624" height="24" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1"/>')
    s.append(
        f'  <text x="756" y="111" fill="{GREEN}" font-size="10.8" font-weight="700" text-anchor="middle">'
        f'v3.5.0 (sc=0.65, hes=3@384, ps=1): -30.9% vs v3.4.0 (-61.0% vs v1.1.0), math_modular ok=True'
        f'</text>'
    )

    gw = pw / len(items)
    bw = 74.0
    for i, (lbl, val, score, toks, col, is_win) in enumerate(items):
        cx = x0 + i * gw + gw / 2
        if is_win:
            s.append(f'  <rect x="{cx - bw / 2 - 8:.1f}" y="{y0 - 6}" width="{bw + 16:.1f}" height="{ph + 10}" rx="6" fill="#172b20" opacity="0.45"/>')
        if val is None:
            s.append(
                f'  <rect x="{cx - bw / 2:.1f}" y="{y0 + 18}" width="{bw:.1f}" height="{ph - 20}" '
                f'rx="6" fill="#211d12" stroke="{AMBER}" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.9"/>'
            )
            s.append(f'  <text x="{cx:.1f}" y="{y0 + ph / 2 - 6:.1f}" fill="{AMBER}" font-size="10.8" font-weight="700" text-anchor="middle">Track-4</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0 + ph / 2 + 10:.1f}" fill="{TEXT}" font-size="9.8" text-anchor="middle">pending</text>')
            s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 22}" fill="{AMBER}" font-size="11.6" font-weight="700" text-anchor="middle">{lbl}</text>')
            s.append(f'  <text x="{cx:.1f}" y="{baseline_y + 38}" fill="{MUTED}" font-size="9.5" text-anchor="middle">{score} / {toks}</text>')
            continue
        bx = cx - bw / 2
        by, _ = add_vbar(s, bx, baseline_y, bw, val, ymax, ph, col, rx=5.0)
        s.append(
            f'  <text x="{cx:.1f}" y="{by - 6:.1f}" fill="{GREEN if is_win else TEXT}" '
            f'font-size="11.0" font-weight="700" text-anchor="middle">{val:.2f}</text>'
        )
        s.append(
            f'  <text x="{cx:.1f}" y="{baseline_y + 22}" fill="{GREEN if is_win else TEXT}" '
            f'font-size="11.6" font-weight="700" text-anchor="middle">{lbl}</text>'
        )
        sc_col = "#ffa198" if score == "9/10" else (GREEN if is_win else MUTED)
        s.append(
            f'  <text x="{cx:.1f}" y="{baseline_y + 38}" fill="{sc_col}" font-size="9.5" '
            f'font-weight="{"700" if is_win else "500"}" text-anchor="middle">{score} ({toks})</text>'
        )

    s.append(
        f'  <text x="42" y="452" fill="{AMBER}" font-size="9.9">'
        f'*v3.6.0 (99973b8c): adds RADIANCE_THINK_MAX_FRAC=0.75, think_freeze draft-window walk, allow_trigger + kMaxMasks=4096, O(1) SchemaCache — Track-4 pending.'
        f'</text>'
    )
    return write_svg("v2_decode_verbosity.svg", s)


def chart_tb13_comparison() -> Path:
    w, h = 1000, 408
    s = svg_header(
        w,
        h,
        "Terminal-Bench Core 0.1.1 (13 Tasks, terminus-2, 1800s Cap)",
        "v3.0.0 verified 8/13 (61.54%) | v3.5.0 agentic replay 91.67s wall (-18.4% vs v3.4.0) | v3.6.0* Track-4 pending",
    )

    rows = [
        ("DeepSeek-V4.1-1017", 5, "5 / 13 (38.46%)", GRAY, False),
        ("Ling-3.2 v1.0.0", 6, "6 / 13 (46.15%)", BLUE, False),
        ("Ling-3.2 v2.1.0 (i8 KV)", 7, "7 / 13 (53.85%) · 3h 22m", BLUE, False),
        ("Ling-3.2 v3.0.0 (verified)", 8, "8 / 13 (61.54%) · 2h 20m", AMBER, True),
        ("Qwen3.8-Next FP8 (ref)", 8, "8 / 13 (61.54%)", GREEN, False),
    ]

    x0, y0, pw = 258, 108, 520.0
    max_tasks = 13.0
    for tick in [0, 5, 7, 8, 10, 13]:
        tx = x0 + (tick / max_tasks) * pw
        s.append(f'  <line x1="{tx:.1f}" y1="{y0 - 10}" x2="{tx:.1f}" y2="{y0 + 228}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{tx:.1f}" y="{y0 + 245}" fill="{MUTED}" font-size="10.2" text-anchor="middle">{tick}</text>')

    for i, (label, score, val_txt, col, is_star) in enumerate(rows):
        y = y0 + i * 44
        bh = 28.0 if is_star else 25.0
        bw = (score / max_tasks) * pw
        assert abs(bw - (score / 13.0) * pw) < 1e-6
        s.append(
            f'  <text x="{x0 - 14}" y="{y + bh / 2 + 4.5:.1f}" text-anchor="end" '
            f'fill="{AMBER if is_star else TEXT}" font-size="12.5" font-weight="{"700" if is_star else "600"}">{html.escape(label)}</text>'
        )
        s.append(f'  <rect x="{x0:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="{col}" opacity="0.93"/>')
        s.append(
            f'  <text x="{x0 + bw + 12:.1f}" y="{y + bh / 2 + 4.5:.1f}" '
            f'fill="{AMBER if is_star else TEXT}" font-size="12.0" font-weight="700">{html.escape(val_txt)}</text>'
        )

    s.append(
        f'  <text x="42" y="368" fill="{MUTED}" font-size="10.3">'
        f'v3.5.0 not re-run on TB13; Hermes 8-turn replay improved 112.30s -&gt; 91.67s wall, warm TTFT 7.66s -&gt; 3.96s (1.94x), MTP 64.06%, 0 stalls.'
        f'</text>'
    )
    s.append(
        f'  <text x="42" y="387" fill="{AMBER}" font-size="9.9">'
        f'*v3.6.0 (99973b8c): backports thinking cap, lazy grammar trigger guard, O(1) SchemaCache, !staging_ ct_on(), SHA-256 VisionCache — Track-4 pending.'
        f'</text>'
    )
    return write_svg("tb13_comparison.svg", s)


def main() -> None:
    paths = [
        chart_decode_progression(),
        chart_prefill_context_scaling(),
        chart_vram_longctx_history(),
        chart_verbosity_iq(),
        chart_tb13_comparison(),
    ]
    for p in paths:
        print(f"Generated & validated: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
