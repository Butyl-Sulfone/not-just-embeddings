#!/usr/bin/env python3
"""
Generate Figure 1 as a 1:1 vector SVG (6.30 in x 3.55 in), optionally exporting PDF/PNG
when headless Chrome and pdftoppm are available.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DEFAULT_OUT_DIR = ROOT / "figures"

C_NAVY     = "#183A5A"   # Deep Nordic Navy (primary anchor / native / Canon / isotropic)
C_BLUE     = "#2F6690"   # Muted Academic Steel-Blue (active blue links / Rev badge)
C_SKY_LINE = "#5E97B8"   # Calm Glacier Blue (Shift+2 / secondary blue line)
C_SKY      = "#D4E5F2"   # Soft Powder Sky-Blue (native atomic chip / highlight fill)
C_ICE      = "#F2F7FB"   # Whisper Ice-Blue zone fill (Step t Output stage)
C_ICE_BAR  = "#E6F0F8"   # Soft sky highlight pill (MLP highlight pill)

C_TEAL     = "#2E6F6D"   # Deep Velvety Pine-Teal (strong text / borders / Shift+1 — blue-balanced!)
C_TEAL_M   = "#488B86"   # Calm Morandi Sea-Teal (Digit "6" bar / curves — S=48%, gentle on eyes!)
C_TEAL_S   = "#DCECE9"   # Soft Misty Celadon-Teal fill (B=0 Gate / cone wedge / drift area)
C_TEAL_B   = "#A5C7C4"   # Subtle desaturated teal border
C_TEAL_Z   = "#F3F8F7"   # Whisper Sea-Mist zone fill (Step t+1 Feedback stage — barely tinted!)

C_SLATE    = "#425466"   # Deep Editorial Slate (Blocked / Boundary / Early stop)
C_SLATE_M  = "#6D7F91"   # Mid Cool Slate (Qwen 1d / hatched boundary bar fill)
C_SLATE_L  = "#AEBCC9"   # Light Cool Slate (Other bar)
C_FOG      = "#DCE3EA"   # Whisper Fog (tertiary bars / 1d diamond fill)
C_STOP_BG  = "#EBF0F4"   # Clean cool-slate fill for halted/unsteered stop node
C_PAPER    = "#F7FAFC"   # Subtle cool alabaster tint

C_FRAME    = "#22313F"   # Crisp deep navy-charcoal plot frame
C_BORDER   = "#A4B6C6"   # Refined thin cool border for schematic blocks
C_GRID     = "#DFE7EE"   # Faint cool gridline
C_RULE     = "#C5D2DF"   # Subtle cool hairline rule
C_INK      = "#182430"   # Primary deep ink
C_SUB      = "#526577"   # Secondary cool slate ink



def build_fig1_svg(out_dir: Path = DEFAULT_OUT_DIR, svg_only: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    f1 = json.loads((RESULTS_DIR / "figure_summary_data.json").read_text(encoding="utf-8"))["fig1"]
    ex1 = f1["worked_example"]
    p_bd = float(ex1["p_boundary_pct"])
    p_oth = float(ex1["p_other_pct"])
    p6 = float(ex1["cond_top_digit_6_pct"])
    p0 = float(ex1["cond_second_digit_0_pct"])
    prest = max(0.0, 100.0 - p6 - p0)

    c12 = f1["curves_12d"]
    ks = c12["ks"]
    y_canon = c12["llama31_canonical"]
    y_sh1 = c12["llama31_shift1"]
    y_sh2 = c12["llama31_shift2"]
    y_1d = c12["qwen25_1d_control"]

    W_IN, H_IN = 6.30, 3.55
    VW, VH = W_IN * 144.0, H_IN * 144.0  # 907.2 x 511.2

    bx_l, bx_r = 79.0, 299.0
    bw = 96.0
    w_bd = max(2.2, bw * p_bd / 100.0)
    w_oth = max(2.2, bw * p_oth / 100.0)
    w_dig = 2.2
    w_p6 = max(2.2, bw * p6 / 100.0)
    w_p0 = max(2.2, bw * p0 / 100.0)
    w_pr = max(2.2, bw * prest / 100.0)

    # Panel (b) closed Matplotlib-style plot coordinates
    px0, px1 = 526.0, 894.0
    py0, py1 = 70.0, 214.0

    def sx(k: int) -> float:
        return px0 + (k - 1) * (px1 - px0) / 10.0

    def sy(pct: float) -> float:
        return py1 - (pct / 100.0) * (py1 - py0)

    def polyline_pts(vals: list[float]) -> str:
        return " ".join(f"{sx(k):.1f},{sy(v):.1f}" for k, v in zip(ks, vals))

    # Whisper cool vertical phase bands (Ice-Blue / Mint-Mist / Sky-Mist)
    band_svgs = []
    for k in [3, 6, 9]:
        band_svgs.append(f'<rect x="{sx(k)-9:.1f}" y="{py0-28:.1f}" width="18" height="{py1-py0+28:.1f}" fill="#EDF5FC"/>')
    for k in [4, 7, 10]:
        band_svgs.append(f'<rect x="{sx(k)-9:.1f}" y="{py0-28:.1f}" width="18" height="{py1-py0+28:.1f}" fill="{C_TEAL_Z}"/>')
    for k in [5, 8, 11]:
        x_left = sx(k) - 9.0
        w_band = min(18.0, px1 - x_left)
        band_svgs.append(f'<rect x="{x_left:.1f}" y="{py0-28:.1f}" width="{w_band:.1f}" height="{py1-py0+28:.1f}" fill="#ECF8FB"/>')

    grid_svgs = []
    for gv in [0, 25, 50, 75, 100]:
        gy = sy(gv)
        if gv > 0:
            grid_svgs.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="0.8" stroke-dasharray="2.5,2.5"/>')
        grid_svgs.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0+4.0:.1f}" y2="{gy:.1f}" stroke="{C_FRAME}" stroke-width="0.9"/>')
        grid_svgs.append(f'<text x="{px0-6.5:.1f}" y="{gy+4.0:.1f}" text-anchor="end" class="serif" font-size="12.2" fill="{C_INK}">{gv}</text>')

    xtick_svgs = []
    for k in ks:
        xx = sx(k)
        xtick_svgs.append(f'<line x1="{xx:.1f}" y1="{py1:.1f}" x2="{xx:.1f}" y2="{py1-4.0:.1f}" stroke="{C_FRAME}" stroke-width="0.9"/>')
        xtick_svgs.append(f'<text x="{xx:.1f}" y="{py1+16.5:.1f}" text-anchor="middle" class="serif" font-size="12.2" fill="{C_INK}">{k}</text>')

    marker_svgs = []
    for k, v in zip(ks, y_1d):
        xx, yy = sx(k), sy(v)
        marker_svgs.append(f'<polygon points="{xx:.1f},{yy-3.8:.1f} {xx+3.8:.1f},{yy:.1f} {xx:.1f},{yy+3.8:.1f} {xx-3.8:.1f},{yy:.1f}" fill="{C_FOG}" stroke="{C_SLATE_M}" stroke-width="0.9"/>')
    for k, v in zip(ks, y_canon):
        xx, yy = sx(k), sy(v)
        marker_svgs.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.8" fill="{C_NAVY}" stroke="{C_FRAME}" stroke-width="0.75"/>')
    for k, v in zip(ks, y_sh1):
        xx, yy = sx(k), sy(v)
        marker_svgs.append(f'<polygon points="{xx:.1f},{yy-4.6:.1f} {xx+4.2:.1f},{yy+3.4:.1f} {xx-4.2:.1f},{yy+3.4:.1f}" fill="{C_TEAL_M}" stroke="{C_FRAME}" stroke-width="0.75"/>')
    for k, v in zip(ks, y_sh2):
        xx, yy = sx(k), sy(v)
        marker_svgs.append(f'<rect x="{xx-3.4:.1f}" y="{yy-3.4:.1f}" width="6.8" height="6.8" fill="{C_SKY_LINE}" stroke="{C_FRAME}" stroke-width="0.75"/>')

    arrow_svgs = []
    for k_start in [3, 6, 9]:
        x_a = sx(k_start) + 4
        x_b = sx(k_start + 2) - 4
        y_a = py0 - 8.5
        arrow_svgs.append(f'<line x1="{x_a:.1f}" y1="{y_a:.1f}" x2="{x_b:.1f}" y2="{y_a:.1f}" stroke="{C_BLUE}" stroke-width="1.2" marker-end="url(#arr-blue)"/>')

    svg = f'''<svg viewBox="0 0 {VW:.1f} {VH:.1f}" width="{W_IN}in" height="{H_IN}in" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arr-navy" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M 1 1.8 L 8.6 5 L 1 8.2 z" fill="{C_NAVY}"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M 1 1.8 L 8.6 5 L 1 8.2 z" fill="{C_BLUE}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M 1 1.8 L 8.6 5 L 1 8.2 z" fill="{C_TEAL}"/>
    </marker>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M 1 1.8 L 8.6 5 L 1 8.2 z" fill="{C_SLATE}"/>
    </marker>
    <!-- Crisp diagonal slate hatch for blocked/suppressed boundary bar -->
    <pattern id="hatch-slate" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="6" height="6" fill="{C_SLATE_M}"/>
      <line x1="0" y1="0" x2="0" y2="6" stroke="#FFFFFF" stroke-width="1.2" stroke-opacity="0.34"/>
    </pattern>
  </defs>

  <style>
    .serif {{ font-family: "Times New Roman", Times, Georgia, serif; }}
    .mono  {{ font-family: "Menlo", "SF Mono", "DejaVu Sans Mono", monospace; }}
  </style>

  <rect x="0" y="0" width="{VW:.1f}" height="{VH:.1f}" fill="#FFFFFF"/>

  <!-- ====================================================================== -->
  <!-- ROW 1 LEFT — PANEL (a): BLUE-TEAL-SLATE EDITORIAL SPLIT DISSECTION     -->
  <!-- ====================================================================== -->

  <!-- Top Token Sequence Strip (booktabs top/bottom rules, airy cool tint) -->
  <rect x="6" y="6" width="438" height="86" fill="{C_PAPER}"/>
  <line x1="6" y1="6" x2="444" y2="6" stroke="{C_NAVY}" stroke-width="1.4"/>
  <line x1="6" y1="92" x2="444" y2="92" stroke="{C_BORDER}" stroke-width="0.9"/>
  <text x="14" y="23" class="serif" font-size="13.2" font-weight="700" fill="{C_INK}">Tokenization of <tspan class="mono" font-size="12.0">273+243=516</tspan></text>
  <text x="436" y="23" text-anchor="end" class="serif" font-size="12.2" font-style="italic" fill="{C_SUB}">Llama-3.1-8B, frozen weights</text>
  <line x1="14" y1="29.5" x2="436" y2="29.5" stroke="{C_GRID}" stroke-width="0.85"/>

  <!-- Row 1: Native (Deep Sapphire Blue) -->
  <text x="14" y="51.5" class="serif" font-size="13.0" font-weight="700" fill="{C_NAVY}">Native</text>
  <rect x="81" y="36.5" width="35" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.85"/>
  <text x="98.5" y="51" text-anchor="middle" class="mono" font-size="11.8" fill="{C_INK}">273</text>
  <rect x="120" y="36.5" width="18" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.85"/>
  <text x="129" y="51" text-anchor="middle" class="mono" font-size="11.8" fill="{C_INK}">+</text>
  <rect x="142" y="36.5" width="35" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.85"/>
  <text x="159.5" y="51" text-anchor="middle" class="mono" font-size="11.8" fill="{C_INK}">243</text>
  <rect x="181" y="36.5" width="18" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.85"/>
  <text x="190" y="51" text-anchor="middle" class="mono" font-size="11.8" fill="{C_INK}">=</text>
  <line x1="203" y1="47" x2="222" y2="47" stroke="{C_NAVY}" stroke-width="1.25" marker-end="url(#arr-navy)"/>
  <rect x="227" y="35.5" width="44" height="23" rx="2" fill="{C_SKY}" stroke="{C_NAVY}" stroke-width="1.1"/>
  <text x="249" y="51" text-anchor="middle" class="mono" font-size="12.6" font-weight="700" fill="{C_NAVY}">516</text>
  <rect x="275" y="36.5" width="22" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.85"/>
  <path d="M 290 42.8 V 47.8 H 281.5 M 284.5 45 L 281.5 47.8 L 284.5 50.6" fill="none" stroke="{C_SUB}" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="303" y="51" class="serif" font-size="11.4" font-weight="700" fill="{C_NAVY}">1 token (84.8%, n=250)</text>

  <!-- Row 2: Split (Editorial Deep Slate halted branch) -->
  <text x="14" y="80.5" class="serif" font-size="13.0" font-weight="700" fill="{C_SLATE}">Split</text>
  <rect x="81" y="65.5" width="14" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="88" y="80" text-anchor="middle" class="mono" font-size="11.0" fill="{C_SUB}">2</text>
  <rect x="96.5" y="65.5" width="14" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="103.5" y="80" text-anchor="middle" class="mono" font-size="11.0" fill="{C_SUB}">7</text>
  <rect x="112" y="65.5" width="14" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="119" y="80" text-anchor="middle" class="mono" font-size="11.0" fill="{C_SUB}">3</text>
  <text x="131.5" y="80" text-anchor="middle" class="mono" font-size="11.0" fill="{C_SUB}">+</text>
  <rect x="137" y="65.5" width="14" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="144" y="80" text-anchor="middle" class="mono" font-size="11.0" fill="{C_SUB}">2</text>
  <rect x="152.5" y="65.5" width="14" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="159.5" y="80" text-anchor="middle" class="mono" font-size="11.0" fill="{C_SUB}">4</text>
  <rect x="168" y="65.5" width="14" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="175" y="80" text-anchor="middle" class="mono" font-size="11.0" fill="{C_SUB}">3</text>
  <rect x="184.5" y="65.5" width="14.5" height="21" rx="2" fill="#FFFFFF" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="191.75" y="80" text-anchor="middle" class="mono" font-size="11.0" fill="{C_SUB}">=</text>
  <line x1="203" y1="76" x2="222" y2="76" stroke="{C_SLATE}" stroke-width="1.25" marker-end="url(#arr-slate)"/>
  <rect x="227" y="65.5" width="20" height="21" rx="2" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1.0"/>
  <text x="237" y="80" text-anchor="middle" class="mono" font-size="12.2" font-weight="700" fill="{C_INK}">5</text>
  <rect x="250" y="65.5" width="20" height="21" rx="2" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1.0"/>
  <text x="260" y="80" text-anchor="middle" class="mono" font-size="12.2" font-weight="700" fill="{C_INK}">1</text>
  <rect x="274" y="64.5" width="24" height="23" rx="2" fill="{C_STOP_BG}" stroke="{C_SLATE}" stroke-width="1.15" stroke-dasharray="3,1.6"/>
  <path d="M 290.5 71.5 V 77 H 281.5 M 284.5 74.2 L 281.5 77 L 284.5 79.8" fill="none" stroke="{C_SLATE}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="305" y="80" class="serif" font-size="12.8" font-weight="700" fill="{C_SLATE}">stops (misses 6)</text>

  <!-- Pointer from stop token down into the two framed bar charts -->
  <path d="M 286 89 V 101 H 147 V 111 M 286 101 H 371 V 111" fill="none" stroke="{C_SLATE_M}" stroke-width="0.95" stroke-dasharray="3,2"/>
  <circle cx="286" cy="89" r="1.9" fill="{C_SLATE}"/>

  <!-- Left Mini-Plot: Full Vocabulary P(.|h) — Pure White Plot Surface -->
  <text x="147" y="123" text-anchor="middle" class="serif" font-size="12.8" font-weight="700" fill="{C_INK}">All tokens <tspan font-style="italic">P(·|h)</tspan></text>
  <rect x="78" y="129" width="138" height="86" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="0.9"/>
  <line x1="{bx_l + 0.5*bw:.1f}" y1="129" x2="{bx_l + 0.5*bw:.1f}" y2="215" stroke="{C_GRID}" stroke-width="0.75" stroke-dasharray="2.5,2.5"/>
  <line x1="{bx_l + bw:.1f}" y1="129" x2="{bx_l + bw:.1f}" y2="215" stroke="{C_GRID}" stroke-width="0.75" stroke-dasharray="2.5,2.5"/>

  <text x="73" y="149" text-anchor="end" class="serif" font-size="12.2" font-weight="700" fill="{C_SLATE}">Boundary</text>
  <rect x="{bx_l:.1f}" y="138" width="{w_bd:.1f}" height="15" fill="url(#hatch-slate)" stroke="{C_SLATE}" stroke-width="0.85"/>
  <text x="{bx_l + w_bd + 4.5:.1f}" y="149.5" class="serif" font-size="12.2" font-weight="700" fill="{C_SLATE}">{p_bd:.1f}%</text>

  <text x="73" y="176" text-anchor="end" class="serif" font-size="12.2" fill="{C_SUB}">Other</text>
  <rect x="{bx_l:.1f}" y="165" width="{w_oth:.1f}" height="15" fill="{C_SLATE_L}" stroke="{C_FRAME}" stroke-width="0.75"/>
  <text x="{bx_l + w_oth + 4.5:.1f}" y="176.5" class="serif" font-size="12.2" fill="{C_SUB}">{p_oth:.1f}%</text>

  <text x="73" y="203" text-anchor="end" class="serif" font-size="12.2" font-weight="700" fill="{C_BLUE}">Any digit</text>
  <rect x="{bx_l:.1f}" y="192" width="{w_dig:.1f}" height="15" fill="{C_BLUE}" stroke="{C_FRAME}" stroke-width="0.75"/>
  <text x="{bx_l + w_dig + 4.5:.1f}" y="203.5" class="serif" font-size="12.0" font-weight="700" fill="{C_BLUE}">&lt;0.01%</text>

  <text x="147" y="230" text-anchor="middle" class="serif" font-size="11.8" font-style="italic" fill="{C_SLATE}">Stops early: P(D|h) ≈ 0</text>

  <!-- Right Mini-Plot: Conditional Digits P(d|D,h) — Vibrant Nature Emerald-Teal for Digit "6" -->
  <text x="371" y="123" text-anchor="middle" class="serif" font-size="12.8" font-weight="700" fill="{C_TEAL}">Digits only <tspan font-style="italic">P(d|D,h)</tspan></text>
  <rect x="298" y="129" width="146" height="86" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="0.9"/>
  <line x1="{bx_r + 0.5*bw:.1f}" y1="129" x2="{bx_r + 0.5*bw:.1f}" y2="215" stroke="{C_GRID}" stroke-width="0.75" stroke-dasharray="2.5,2.5"/>
  <line x1="{bx_r + bw:.1f}" y1="129" x2="{bx_r + bw:.1f}" y2="215" stroke="{C_GRID}" stroke-width="0.75" stroke-dasharray="2.5,2.5"/>

  <text x="293" y="149" text-anchor="end" class="serif" font-size="12.2" font-weight="700" fill="{C_TEAL}">Digit "6"</text>
  <rect x="{bx_r:.1f}" y="138" width="{w_p6:.1f}" height="15" fill="{C_TEAL_M}" stroke="{C_FRAME}" stroke-width="0.75"/>
  <text x="{bx_r + w_p6 + 4.5:.1f}" y="149.5" class="serif" font-size="12.2" font-weight="700" fill="{C_TEAL}">{p6:.1f}%</text>

  <text x="293" y="176" text-anchor="end" class="serif" font-size="12.2" fill="{C_SUB}">Digit "0"</text>
  <rect x="{bx_r:.1f}" y="165" width="{w_p0:.1f}" height="15" fill="{C_SKY}" stroke="{C_FRAME}" stroke-width="0.75"/>
  <text x="{bx_r + w_p0 + 4.5:.1f}" y="176.5" class="serif" font-size="12.2" fill="{C_SUB}">{p0:.1f}%</text>

  <text x="293" y="203" text-anchor="end" class="serif" font-size="12.2" fill="{C_SUB}">Other 8</text>
  <rect x="{bx_r:.1f}" y="192" width="{w_pr:.1f}" height="15" fill="{C_FOG}" stroke="{C_FRAME}" stroke-width="0.75"/>
  <text x="{bx_r + w_pr + 4.5:.1f}" y="203.5" class="serif" font-size="12.2" fill="{C_SUB}">{prest:.1f}%</text>

  <text x="371" y="230" text-anchor="middle" class="serif" font-size="11.8" font-style="italic" fill="{C_TEAL}">True digit still ranks #1</text>

  <!-- Eq. (1) Clean Open Editorial Rule Strip -->
  <rect x="14" y="241" width="424" height="23" fill="{C_ICE}"/>
  <line x1="14" y1="241" x2="438" y2="241" stroke="{C_RULE}" stroke-width="0.8"/>
  <line x1="14" y1="264" x2="438" y2="264" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="226" y="256.8" text-anchor="middle" class="serif" font-size="13.2" fill="{C_INK}">
    Eq. (1): <tspan font-style="italic">P(d</tspan><tspan dy="-3" font-size="9.0">*</tspan><tspan dy="3" font-style="italic">|h)</tspan> = <tspan font-weight="700" fill="{C_SLATE}" font-style="italic">P(D|h)</tspan> · <tspan font-weight="700" fill="{C_TEAL}" font-style="italic">P(d</tspan><tspan dy="-3" font-size="9.0" font-weight="700" fill="{C_TEAL}">*</tspan><tspan dy="3" font-weight="700" fill="{C_TEAL}" font-style="italic">|D,h)</tspan>
    <tspan font-size="11.8" font-style="italic" fill="{C_SUB}">  (stop vs. rank)</tspan>
  </text>

  <text x="225" y="285" text-anchor="middle" class="serif" font-size="14.2" font-weight="700" fill="{C_INK}">(a) Early Stopping With Frozen Weights (Llama-3.1-8B)</text>

  <!-- ====================================================================== -->
  <!-- ROW 1 RIGHT — PANEL (b): BLUE-EMERALD-SKY SHIFTED-BOUNDARY COPYING     -->
  <!-- ====================================================================== -->

  <!-- Clean 2x2 Legend -->
  <line x1="520" y1="13" x2="542" y2="13" stroke="{C_SLATE_M}" stroke-width="1.45" stroke-dasharray="2.5,2"/>
  <polygon points="531,9.2 534.8,13 531,16.8 527.2,13" fill="{C_FOG}" stroke="{C_SLATE_M}" stroke-width="0.9"/>
  <text x="548" y="17.2" class="serif" font-size="12.0" fill="{C_INK}">Qwen2.5 (1-digit)</text>

  <line x1="678" y1="13" x2="700" y2="13" stroke="{C_TEAL}" stroke-width="1.85" stroke-dasharray="5,2.5"/>
  <polygon points="689,8.8 693.0,16.2 685.0,16.2" fill="{C_TEAL_M}" stroke="{C_FRAME}" stroke-width="0.75"/>
  <text x="706" y="17.2" class="serif" font-size="12.0" fill="{C_INK}">1-digit start (4, 7, 10)</text>

  <line x1="520" y1="30" x2="542" y2="30" stroke="{C_NAVY}" stroke-width="2.0"/>
  <circle cx="531" cy="30" r="3.6" fill="{C_NAVY}" stroke="{C_FRAME}" stroke-width="0.75"/>
  <text x="548" y="34.2" class="serif" font-size="12.0" fill="{C_INK}">3-digit (3, 6, 9)</text>

  <line x1="678" y1="30" x2="700" y2="30" stroke="{C_SKY_LINE}" stroke-width="1.85" stroke-dasharray="6,2,1.5,2"/>
  <rect x="685.6" y="26.6" width="6.8" height="6.8" fill="{C_SKY_LINE}" stroke="{C_FRAME}" stroke-width="0.75"/>
  <text x="706" y="34.2" class="serif" font-size="12.0" fill="{C_INK}">2-digit start (5, 8, 11)</text>

  <!-- Closed Matplotlib Plot Frame -->
  <rect x="{px0:.1f}" y="{py0-28:.1f}" width="{px1-px0:.1f}" height="{py1-py0+28:.1f}" fill="#FFFFFF"/>
  {''.join(band_svgs)}
  {''.join(grid_svgs)}
  <rect x="{px0:.1f}" y="{py0-28:.1f}" width="{px1-px0:.1f}" height="{py1-py0+28:.1f}" fill="none" stroke="{C_FRAME}" stroke-width="0.95"/>

  <rect x="{(px0+px1)/2 - 104:.1f}" y="{py0-26.2:.1f}" width="208" height="14.5" rx="2.0" fill="#FFFFFF" fill-opacity="0.95"/>
  <text x="{(px0+px1)/2:.1f}" y="{py0-15.2:.1f}" text-anchor="middle" class="serif" font-size="11.8" font-style="italic" font-weight="700" fill="{C_NAVY}">Peaks follow 3-digit token ends</text>
  {''.join(arrow_svgs)}

  <!-- Data Curves -->
  <polyline points="{polyline_pts(y_1d)}" fill="none" stroke="{C_SLATE_M}" stroke-width="1.45" stroke-dasharray="2.5,2.5"/>
  <polyline points="{polyline_pts(y_canon)}" fill="none" stroke="{C_NAVY}" stroke-width="2.0"/>
  <polyline points="{polyline_pts(y_sh1)}" fill="none" stroke="{C_TEAL}" stroke-width="1.85" stroke-dasharray="5.5,2.8"/>
  <polyline points="{polyline_pts(y_sh2)}" fill="none" stroke="{C_SKY_LINE}" stroke-width="1.85" stroke-dasharray="6.5,2.2,1.6,2.2"/>
  {''.join(marker_svgs)}
  {''.join(xtick_svgs)}

  <text x="{(px0+px1)/2:.1f}" y="253" text-anchor="middle" class="serif" font-size="13.0" fill="{C_INK}">Prefix length <tspan font-style="italic">k</tspan> (12-digit copy, Llama-3.1)</text>
  <text x="480" y="{(py0+py1)/2:.1f}" text-anchor="middle" class="serif" font-size="13.0" fill="{C_INK}" transform="rotate(-90 480 {(py0+py1)/2:.1f})">Next-digit accuracy (%)</text>

  <text x="688" y="285" text-anchor="middle" class="serif" font-size="14.5" font-weight="700" fill="{C_INK}">(b) Continuation Follows Token Boundaries</text>

  <!-- ====================================================================== -->
  <!-- ROW 2 FULL — PANEL (c): BLUE (STAGE t) + EMERALD-TEAL (STAGE t+1)      -->
  <!-- Clean visual rhythm: Ice-Blue Output Stage -> Mint-Teal Feedback Stage -->
  <!-- ====================================================================== -->

  <!-- Left Stage: Step t (Prompt & Output, §5) — Whisper Ice-Blue + Navy Top Rule -->
  <rect x="6" y="303" width="428" height="173" rx="2.5" fill="{C_ICE}" stroke="{C_RULE}" stroke-width="0.95"/>
  <line x1="6" y1="303" x2="434" y2="303" stroke="{C_NAVY}" stroke-width="1.75"/>
  <text x="220" y="324" text-anchor="middle" class="serif" font-size="13.0" font-weight="700" font-style="italic" fill="{C_NAVY}">Step t: Prompt &amp; Output (§5)</text>

  <!-- 1. Read Prompt -->
  <rect x="15" y="336" width="112" height="129" rx="2.5" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="0.85"/>
  <text x="71" y="356" text-anchor="middle" class="serif" font-size="12.6" font-weight="700" fill="{C_INK}">1. Read Prompt</text>
  <line x1="25" y1="364" x2="117" y2="364" stroke="{C_GRID}" stroke-width="0.75"/>
  <rect x="22" y="388" width="19" height="21" rx="1.8" fill="{C_PAPER}" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="31.5" y="403" text-anchor="middle" class="mono" font-size="11.2" fill="{C_SUB}">2</text>
  <rect x="44" y="388" width="19" height="21" rx="1.8" fill="{C_PAPER}" stroke="{C_RULE}" stroke-width="0.8"/>
  <text x="53.5" y="403" text-anchor="middle" class="mono" font-size="11.2" fill="{C_SUB}">7</text>
  <text x="70.5" y="403" text-anchor="middle" class="serif" font-size="12.5" fill="{C_SUB}">…</text>
  <rect x="78" y="388" width="19" height="21" rx="1.8" fill="{C_ICE}" stroke="{C_NAVY}" stroke-width="1.0"/>
  <text x="87.5" y="403" text-anchor="middle" class="mono" font-size="11.6" font-weight="700" fill="{C_NAVY}">5</text>
  <rect x="100" y="388" width="19" height="21" rx="1.8" fill="{C_ICE}" stroke="{C_NAVY}" stroke-width="1.0"/>
  <text x="109.5" y="403" text-anchor="middle" class="mono" font-size="11.6" font-weight="700" fill="{C_NAVY}">1</text>
  <text x="71" y="438" text-anchor="middle" class="serif" font-size="12.0" fill="{C_SUB}">Split input</text>

  <line x1="127" y1="401" x2="142" y2="401" stroke="{C_SLATE}" stroke-width="1.2" marker-end="url(#arr-slate)"/>

  <!-- Frozen Model -->
  <rect x="145" y="336" width="90" height="129" rx="2.5" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="0.85"/>
  <text x="190" y="356" text-anchor="middle" class="serif" font-size="12.4" font-weight="700" fill="{C_INK}">Frozen Model</text>
  <line x1="155" y1="364" x2="225" y2="364" stroke="{C_GRID}" stroke-width="0.75"/>
  <rect x="153" y="395" width="74" height="26" rx="1.8" fill="{C_ICE_BAR}" stroke="{C_SKY_LINE}" stroke-width="0.85"/>
  <text x="190" y="412" text-anchor="middle" class="serif" font-size="11.2" font-weight="700" fill="{C_NAVY}">Base weights</text>

  <line x1="235" y1="401" x2="251" y2="401" stroke="{C_NAVY}" stroke-width="1.25" marker-end="url(#arr-navy)"/>

  <!-- 2. Predict Next -->
  <rect x="254" y="336" width="76" height="129" rx="2.5" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.15"/>
  <text x="292" y="356" text-anchor="middle" class="serif" font-size="12.0" font-weight="700" fill="{C_NAVY}">2. Predict</text>
  <line x1="264" y1="364" x2="320" y2="364" stroke="{C_GRID}" stroke-width="0.75"/>
  <text x="292" y="412" text-anchor="middle" class="serif" font-size="12.0" fill="{C_INK}">Next logits</text>

  <path d="M 330 366 H 344" fill="none" stroke="{C_SLATE}" stroke-width="1.25" stroke-dasharray="3,1.8" marker-end="url(#arr-slate)"/>
  <path d="M 330 434 H 344" fill="none" stroke="{C_TEAL}" stroke-width="1.35" marker-end="url(#arr-teal)"/>

  <!-- Stop Early (clean halted editorial slate block) -->
  <rect x="347" y="336" width="77" height="60" rx="2.5" fill="{C_STOP_BG}" stroke="{C_SLATE}" stroke-width="1.1" stroke-dasharray="3.2,1.8"/>
  <text x="376" y="362" text-anchor="middle" class="serif" font-size="12.6" font-weight="700" fill="{C_SLATE}">Stop:</text>
  <path d="M 409 354 V 360 H 400 M 403 357 L 400 360 L 403 363" fill="none" stroke="{C_SLATE}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="385.5" y="384" text-anchor="middle" class="serif" font-size="11.8" font-style="italic" fill="{C_SUB}">default</text>

  <!-- Continue -> Emit "6" -->
  <rect x="347" y="403" width="77" height="62" rx="2.5" fill="{C_TEAL_S}" stroke="{C_TEAL}" stroke-width="1.15"/>
  <text x="385.5" y="428" text-anchor="middle" class="serif" font-size="12.2" font-weight="700" fill="{C_TEAL}">Continue</text>
  <text x="385.5" y="450" text-anchor="middle" class="serif" font-size="12.4" font-weight="700" fill="{C_NAVY}">Emit "6"</text>

  <!-- Right Stage: Step t+1 (Feedback, §6) — Whisper Mint-Mist + Teal Top Rule -->
  <rect x="476" y="303" width="425" height="173" rx="2.5" fill="{C_TEAL_Z}" stroke="{C_TEAL_B}" stroke-width="0.95"/>
  <line x1="476" y1="303" x2="901" y2="303" stroke="{C_TEAL}" stroke-width="1.75"/>
  <text x="688.5" y="324" text-anchor="middle" class="serif" font-size="13.0" font-weight="700" font-style="italic" fill="{C_TEAL}">Step t+1: Feedback (§6)</text>

  <!-- 3. Feed Back -->
  <rect x="485" y="336" width="117" height="129" rx="2.5" fill="#FFFFFF" stroke="{C_TEAL}" stroke-width="1.15"/>
  <text x="543.5" y="356" text-anchor="middle" class="serif" font-size="12.6" font-weight="700" fill="{C_TEAL}">3. Feed Back</text>
  <line x1="495" y1="364" x2="592" y2="364" stroke="{C_GRID}" stroke-width="0.75"/>
  <text x="543.5" y="398" text-anchor="middle" class="serif" font-size="11.8" fill="{C_SUB}">1-digit: 0% items</text>
  <rect x="491" y="418" width="105" height="26" rx="1.8" fill="{C_SKY}" stroke="{C_BLUE}" stroke-width="0.85"/>
  <text x="543.5" y="435" text-anchor="middle" class="serif" font-size="11.4" font-weight="700" fill="{C_NAVY}">3-digit: 68% items</text>

  <line x1="602" y1="401" x2="616" y2="401" stroke="{C_TEAL}" stroke-width="1.25" marker-end="url(#arr-teal)"/>

  <!-- Middle Block: Error Direction (§6.2) -->
  <rect x="619" y="336" width="132" height="129" rx="2.5" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="0.85"/>
  <text x="685" y="356" text-anchor="middle" class="serif" font-size="11.8" font-weight="700" fill="{C_INK}">Error Direction (§6.2)</text>
  <g transform="translate(636, 368)">
    <polygon points="8,50 90,19 90,42" fill="{C_TEAL_S}" opacity="0.75"/>
    <line x1="4" y1="50" x2="92" y2="50" stroke="{C_FRAME}" stroke-width="0.8"/>
    <line x1="8" y1="53" x2="8" y2="6" stroke="{C_FRAME}" stroke-width="0.8"/>
    <line x1="8" y1="50" x2="66" y2="14" stroke="{C_NAVY}" stroke-width="1.95" stroke-linecap="round"/>
    <circle cx="66" cy="14" r="2.3" fill="{C_NAVY}" stroke="{C_FRAME}" stroke-width="0.6"/>
    <text x="71" y="17" class="serif" font-size="11.0" font-style="italic" font-weight="700" fill="{C_NAVY}">exact</text>
    <line x1="8" y1="50" x2="23" y2="11" stroke="{C_SLATE_M}" stroke-width="1.4" stroke-dasharray="2.5,2"/>
    <circle cx="23" cy="11" r="2.1" fill="{C_FOG}" stroke="{C_FRAME}" stroke-width="0.6"/>
    <text x="27" y="14" class="serif" font-size="10.2" font-style="italic" fill="{C_SUB}">random</text>
    <line x1="8" y1="50" x2="76" y2="35" stroke="{C_TEAL}" stroke-width="1.95" stroke-linecap="round"/>
    <circle cx="76" cy="35" r="2.3" fill="{C_TEAL_M}" stroke="{C_FRAME}" stroke-width="0.6"/>
    <text x="92" y="48" text-anchor="end" class="serif" font-size="10.4" font-weight="700" fill="{C_TEAL}">piece</text>
  </g>
  <text x="685" y="445" text-anchor="middle" class="serif" font-size="10.0" font-weight="700" fill="{C_NAVY}">Numbers / strong: harm</text>
  <text x="685" y="458" text-anchor="middle" class="serif" font-size="10.8" font-weight="700" fill="{C_TEAL}">Weak words: fallback</text>

  <line x1="751" y1="401" x2="765" y2="401" stroke="{C_TEAL}" stroke-width="1.25" marker-end="url(#arr-teal)"/>

  <!-- Rightmost Block: Drift Across Layers -->
  <rect x="768" y="336" width="124" height="129" rx="2.5" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="0.85"/>
  <text x="830" y="356" text-anchor="middle" class="serif" font-size="12.0" font-weight="700" fill="{C_NAVY}">Drift Across Layers</text>
  <rect x="780" y="368" width="101" height="60" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="0.8"/>
  <path d="M 780 382 C 810 385 844 389 880 393 L 880 424 C 824 422 798 411 780 382 Z" fill="{C_TEAL_S}" opacity="0.68"/>
  <path d="M 780 382 C 810 385 844 389 880 393" fill="none" stroke="{C_TEAL}" stroke-width="1.95" stroke-linecap="round"/>
  <path d="M 780 382 C 798 411 824 422 880 424" fill="none" stroke="{C_NAVY}" stroke-width="1.8" stroke-dasharray="3.2,2" stroke-linecap="round"/>
  <text x="877" y="381" text-anchor="end" class="serif" font-size="10.6" font-weight="700" fill="{C_TEAL}">Piece</text>
  <text x="877" y="415" text-anchor="end" class="serif" font-size="10.6" font-weight="700" fill="{C_NAVY}">Random</text>
  <text x="830" y="451" text-anchor="middle" class="serif" font-size="11.8" font-weight="700" fill="{C_TEAL}">&gt;10× larger drift</text>

  <!-- Autoregressive Feedback Wire from Step t Stage Boundary to Step t+1 Feedback Stage -->
  <line x1="434" y1="399" x2="473" y2="399" stroke="{C_TEAL}" stroke-width="1.75" marker-end="url(#arr-teal)"/>
  <text x="454.5" y="391" text-anchor="middle" class="serif" font-size="11.2" font-style="italic" font-weight="700" fill="{C_NAVY}">emit</text>

  <text x="453.6" y="499" text-anchor="middle" class="serif" font-size="14.8" font-weight="700" fill="{C_INK}">(c) Three Steps of the Autoregressive Loop</text>
</svg>'''

    html = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
@page {{ size: {W_IN}in {H_IN}in; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: {W_IN}in; height: {H_IN}in; overflow: hidden; background: #FFFFFF; }}
svg {{ display: block; width: {W_IN}in; height: {H_IN}in; }}
</style>
</head>
<body>
{svg}
</body>
</html>'''

    svg_path = out_dir / "fig1_overview.svg"
    html_path = out_dir / "fig1_overview.html"
    pdf_path = out_dir / "fig1_overview.pdf"
    png_path = out_dir / "fig1_overview.png"

    svg_path.write_text(svg, encoding="utf-8")
    if svg_only:
        print(f"[Fig 1] Saved SVG -> {svg_path}")
        return

    html_path.write_text(html, encoding="utf-8")
    chrome = os.environ.get("CHROME_BIN") or shutil.which("google-chrome") or shutil.which("chromium")
    if chrome:
        subprocess.run([
            chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}", str(html_path),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pdftoppm = shutil.which("pdftoppm")
        if pdftoppm:
            subprocess.run([pdftoppm, "-png", "-r", "300", "-singlefile", str(pdf_path), str(png_path.with_suffix(""))], check=True)
        print(f"[Fig 1] Saved -> {pdf_path}")
    else:
        print(f"[Fig 1] Saved SVG -> {svg_path} (set CHROME_BIN to export PDF)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 1 vector SVG (and optional PDF).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--svg-only", action="store_true", help="Write SVG only without invoking headless Chrome.")
    args = parser.parse_args()
    build_fig1_svg(out_dir=args.output_dir, svg_only=args.svg_only)


if __name__ == "__main__":
    main()
