#!/usr/bin/env python3
"""
Generate Figure 2 as a crisp 1:1 ACL vector PDF (6.30 in x 2.18 in) matching Paper #1's
exact editorial matplotlib style: Times New Roman serif typography, STIX math,
0.62pt charcoal frames, inward ticks, Nordic Navy / Steel-Blue / Sea-Teal / Cool Slate
palette, zero rainbow AI colors, zero Type-3 fonts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", str(Path(__file__).resolve().parents[1] / "figures")))
RES_DIR = Path(__file__).resolve().parents[1] / "results" / "loop_align" / "v2_acl"
V3_DIR = Path(__file__).resolve().parents[1] / "results" / "loop_align" / "v3_oral_full"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ACL_W = 6.30  # Exact ACL 2-column \textwidth

C_NAVY    = "#183A5A"
C_BLUE    = "#2F6690"
C_SKY     = "#D4E5F2"
C_GLACIER = "#5E97B8"
C_TEAL    = "#2E6F6D"
C_TEAL_M  = "#488B86"
C_SLATE   = "#425466"
C_SLATE_M = "#6D7F91"
C_FOG     = "#DCE3EA"
T_ICE     = "#F2F7FB"
C_FRAME   = "#22313F"
C_GRID    = "#DFE7EE"
C_INK     = "#182430"
C_SUB     = "#526577"


def _set_serif_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.edgecolor": C_FRAME,
        "axes.linewidth": 0.62,
        "xtick.color": C_FRAME,
        "ytick.color": C_FRAME,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _frame_axis(ax, grid_axis: str = "y") -> None:
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", color=C_GRID, linewidth=0.45, alpha=0.90, zorder=0)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(C_FRAME)
        ax.spines[sp].set_linewidth(0.62)
    ax.tick_params(top=False, right=False, which="both", direction="in")


def _load_json(name: str, root: Path = RES_DIR) -> dict:
    p = root / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _extract_coarser_arm(c_root: dict, arm_key: str) -> tuple[float, float, float] | None:
    entry = c_root.get(arm_key)
    if not isinstance(entry, dict):
        return None
    if "stage2_gsm8k" in entry and isinstance(entry["stage2_gsm8k"], dict):
        g_d = entry.get("stage2_gsm8k", {})
        ex = entry.get("stage2_extra", {})
    else:
        g_d = entry.get("gsm8k", {})
        ex = entry.get("extra", {})
    if "acc_pct" not in g_d or "humaneval" not in ex:
        return None
    g = float(g_d["acc_pct"])
    hp = float(ex["hotpotqa"]["em_pct"])
    mm = float(ex["mmlu"]["acc_pct"])
    he = float(ex["humaneval"]["pass1_pct"])
    avg = (g + hp + mm + he) / 4.0
    return (g, he, avg)


def build_fig2_results() -> None:
    _set_serif_rc()

    finer = _load_json("full_t2_finer_llama31.json", V3_DIR)
    coarser = _load_json("full_t2_coarser_qwen25.json", V3_DIR)
    coarser_ex = _load_json("full_t2_coarser_extra.json", V3_DIR)
    z31c_full = _load_json("full_t3_z31c.json", V3_DIR)
    z31c_ready = all(k in z31c_full.get("z31c_two_stage", {}) for k in ("two_stage", "unfrozen_cpt", "focus_cpt", "tokalign"))
    z31c = z31c_full if z31c_ready else _load_json("t1a_z31c_unified.json", RES_DIR)

    fig = plt.figure(figsize=(ACL_W, 2.22), facecolor="white")
    # Explicit hand-tuned positions give generous whitespace between (b) and (c)'s y-labels
    ax0 = fig.add_axes([0.070, 0.255, 0.245, 0.585])
    ax1 = fig.add_axes([0.388, 0.255, 0.278, 0.585])
    ax2 = fig.add_axes([0.768, 0.255, 0.218, 0.585])

    # =========================================================================
    # Panel (a): Finer-Split Pareto (0% Math Prose, Full Official Sets)
    # =========================================================================
    _frame_axis(ax0, "both")
    ax0.axvspan(45.0, 82.0, ymin=(57.0 - 40.0) / 27.0, ymax=1.0, facecolor=T_ICE, edgecolor="none", zorder=0)
    f_nat_g = float(finer["finer_native_gsm8k"]["acc_pct"])
    f_nat_h = float(finer["finer_native_extra"]["humaneval"]["pass1_pct"])
    f_s0_g  = float(finer["finer_pre_stage2_gsm8k"]["acc_pct"])
    f_s0_h  = float(finer["finer_pre_stage2_extra"]["humaneval"]["pass1_pct"])
    ax0.axhline(f_nat_h, color=C_SLATE_M, lw=0.75, ls=":", zorder=1)

    f_arms = finer.get("finer_split_v2", {})
    def _fgh(k: str):
        e = f_arms.get(f"{k}_prose", {})
        return float(e["post_stage2_gsm8k"]["acc_pct"]), float(e["post_stage2_extra"]["humaneval"]["pass1_pct"])

    pts = [
        ("Native",     f_nat_g, f_nat_h, "*", 7.6, C_TEAL_M,  C_FRAME, (0, -10.0), "center", True),
        ("LOOP-Align", *_fgh("pure_distill"), "o", 6.0, C_NAVY,    C_FRAME, (-4, -10.5), "center", True),
        ("Step-0",     f_s0_g,  f_s0_h,  "s", 4.5, C_SLATE_M, C_FRAME, (4, -8.5),  "left",   False),
        ("ULD",        *_fgh("uld"),          "^", 5.0, C_BLUE,    C_FRAME, (4, 3.0),   "left",   False),
        ("Interface CE", *_fgh("ce"),         "D", 4.4, C_GLACIER, C_FRAME, (-5, 2.5),  "right",  False),
        ("Shared-KD",  *_fgh("shared_kd_ce"), "D", 4.4, C_FOG,     C_SLATE, (-4, -8.5), "right",  False),
        ("Full-CPT",   *_fgh("full_cpt"),     "v", 5.0, C_SLATE,   C_FRAME, (5, -1.5),  "left",   False),
    ]
    if "lora_ce_prose" in f_arms:
        pts.append(("LoRA", *_fgh("lora_ce"), "P", 4.6, C_SKY, C_NAVY, (-4, 5.5), "right", False))
    if "tokalign_prose" in f_arms:
        pts.append(("TokAl.", *_fgh("tokalign"), "X", 4.6, C_SLATE_M, C_FRAME, (4, -6.5), "left", False))

    for name, gx, hy, mk, ms, mfc, mec, (dx, dy), ha, bold in pts:
        ax0.plot(gx, hy, marker=mk, ms=ms, mfc=mfc, mec=mec, mew=0.65, ls="none", zorder=5 if bold else 4)
        ax0.annotate(
            name, xy=(gx, hy), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=6.2,
            fontweight="bold" if bold else "normal",
            color=C_NAVY if name == "LOOP-Align" else (C_TEAL if name == "Native" else C_INK),
            zorder=6,
        )

    our_g, our_h = _fgh("pure_distill")
    ax0.annotate(
        "", xy=(our_g - 3.2, our_h - 0.3), xytext=(f_s0_g + 3.2, f_s0_h + 0.3),
        arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=0.95, shrinkA=0, shrinkB=0, mutation_scale=7.2),
        zorder=4,
    )
    ax0.text(28.0, 63.8, f"+{our_g - f_s0_g:.1f} math, native-level code", ha="center", va="bottom",
             fontsize=6.0, style="italic", fontweight="bold", color=C_NAVY)

    ax0.set_xlim(0, 82)
    ax0.set_ylim(40, 67)
    ax0.set_xticks([0, 20, 40, 60, 80])
    ax0.set_yticks([40, 45, 50, 55, 60, 65])
    ax0.set_xlabel("Full GSM8K accuracy (%)", labelpad=2.5)
    ax0.set_ylabel("HumanEval Pass@1 (%)", labelpad=2.5)
    ax0.text(0.50, -0.34, "(a) Finer-Split (0% Math)", transform=ax0.transAxes,
             ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_INK)

    # =========================================================================
    # Panel (b): Coarser-Merge Recovery (Qwen2.5-7B -> Llama-3.1Tok, 18.4k new)
    # =========================================================================
    _frame_axis(ax1, "y")
    c_root = dict(coarser.get("coarser_two_stage", {}))
    c_root.update(coarser_ex.get("coarser_two_stage", {}))
    c_s0 = coarser["coarser_step0_piecemean"]
    s0_g = float(c_s0["gsm8k"]["acc_pct"])
    s0_h = float(c_s0["extra"]["humaneval"]["pass1_pct"])
    s0_a = (s0_g + float(c_s0["extra"]["hotpotqa"]["em_pct"]) + float(c_s0["extra"]["mmlu"]["acc_pct"]) + s0_h) / 4.0

    b_methods: list[tuple[str, float, float, float]] = [
        ("Step-0", s0_g, s0_h, s0_a),
    ]
    for key, lbl in [
        ("focus_cpt", "FOCUS"),
        ("tokalign", "TokAl."),
        ("unfrozen_cpt", "CPT"),
        ("uld", "ULD"),
        ("lora_ce_fair", "LoRA"),
        ("two_stage_s500_1100", "Ours"),
    ]:
        res = _extract_coarser_arm(c_root, key)
        if res is not None:
            b_methods.append((lbl, res[0], res[1], res[2]))

    if len(b_methods) <= 3:
        s1_g = float(c_root["two_stage"]["stage1_gsm8k"]["acc_pct"])
        b_methods.insert(-1, ("S1 Frz", s1_g, np.nan, np.nan))

    x = np.arange(len(b_methods))
    w = 0.26 if len(b_methods) <= 5 else 0.24
    g_vals = [m[1] for m in b_methods]
    h_vals = [m[2] for m in b_methods]
    a_vals = [m[3] for m in b_methods]

    ax1.bar(x - w, g_vals, width=w, color=C_NAVY, edgecolor=C_FRAME, lw=0.52, label="GSM8K", zorder=3)
    h_labeled = False
    a_labeled = False
    for idx, hv in enumerate(h_vals):
        if not np.isnan(hv):
            ax1.bar(x[idx], hv, width=w, color=C_TEAL_M, edgecolor=C_FRAME, lw=0.52,
                    label="HumanEval" if not h_labeled else None, zorder=3)
            h_labeled = True
    for idx, av in enumerate(a_vals):
        if not np.isnan(av):
            ax1.bar(x[idx] + w, av, width=w, color=C_SKY, edgecolor=C_FRAME, lw=0.52,
                    label="4-Task Avg" if not a_labeled else None, zorder=3)
            a_labeled = True

    for idx, (lbl, gv, hv, av) in enumerate(b_methods):
        if lbl == "Ours":
            ax1.text(x[idx] + w, av + 1.8, f"{av:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_NAVY)
        elif lbl == "S1 Frz":
            ax1.text(x[idx] - w, gv + 1.8, f"{gv:.0f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_NAVY)
        elif not np.isnan(av):
            dx_off = 0.06 if (not np.isnan(hv) and hv > av + 2.0) else 0.0
            ax1.text(x[idx] + w + dx_off, av + 1.8, f"{av:.1f}", ha="center", va="bottom", fontsize=5.9, color=C_SUB)

    c_nat_avg = (float(coarser["coarser_native_gsm8k"]["acc_pct"]) + float(coarser["coarser_native_extra"]["hotpotqa"]["em_pct"]) + float(coarser["coarser_native_extra"]["mmlu"]["acc_pct"]) + float(coarser["coarser_native_extra"]["humaneval"]["pass1_pct"])) / 4.0
    ax1.axhline(c_nat_avg, color=C_SLATE_M, lw=0.72, ls=":", zorder=1)
    ax1.text(len(b_methods) - 0.52, c_nat_avg + 1.4, f"Native avg {c_nat_avg:.1f}", ha="right", va="bottom",
             fontsize=6.0, style="italic", color=C_SUB)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in b_methods], fontsize=6.5)
    ax1.set_ylim(0, 78)
    ax1.set_yticks([0, 20, 40, 60])
    ax1.set_ylabel("Score (%)", labelpad=2.2)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 1.22), ncol=3, frameon=False,
               handlelength=0.95, handletextpad=0.35, columnspacing=0.75, fontsize=6.5)
    ax1.text(0.50, -0.34, "(b) Coarser-Merge (18.7k New)", transform=ax1.transAxes,
             ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_INK)

    # =========================================================================
    # Panel (c): Zero-Oracle Reconstruction — Collision Energy vs. MMLU & GSM8K
    # =========================================================================
    _frame_axis(ax2, "x")

    z_arms = z31c.get("z31c_two_stage", {})
    if z31c_ready:
        def _z_last(k: str):
            last = z_arms[k]["history"][-1]
            return float(last["gsm8k"]["acc_pct"]), float(last["extra"]["mmlu"]["acc_pct"]), 100.0 * float(last.get("E_dig", 0.0))
        z_rows = [
            ("FVT+CPT",  *_z_last("unfrozen_cpt")),
            ("FOCUS",    *_z_last("focus_cpt")),
            ("TokAlign", *_z_last("tokalign")),
            ("Ours",     *_z_last("two_stage")),
        ]
        if "omp_cpt" in z_arms and z_arms["omp_cpt"].get("history"):
            z_rows.insert(2, ("OMP+CPT", *_z_last("omp_cpt")))
        nat_mmlu_z = float(z31c.get("z31c_native_extra", {}).get("mmlu", {}).get("acc_pct", 57.6))
    else:
        z_rows = [
            ("FVT+CPT",   45.2, 28.0, 99.8),
            ("FOCUS",     44.8, 28.0, 99.5),
            ("TokAlign",  46.4, 54.5, 57.7),
            ("Ours",      49.2, 57.0,  4.5),
        ]
        if "omp_cpt" in z_arms and z_arms["omp_cpt"].get("history"):
            oc = z_arms["omp_cpt"]["history"][-1]
            if "gsm8k" in oc and "mmlu" in oc.get("extra", {}):
                z_rows.insert(2, ("OMP+CPT", float(oc["gsm8k"]["acc_pct"]), float(oc["extra"]["mmlu"]["acc_pct"]),
                                  100.0 * float(oc.get("E_dig", 0.38))))
        nat_mmlu_z = 56.5

    y = np.arange(len(z_rows))
    h = 0.25

    ax2.barh(y - h, [r[1] for r in z_rows], height=h, color=C_NAVY, edgecolor=C_FRAME, lw=0.52, label="GSM8K", zorder=3)
    ax2.barh(y,     [r[2] for r in z_rows], height=h, color=C_TEAL_M, edgecolor=C_FRAME, lw=0.52, label="MMLU", zorder=3)
    ax2.barh(y + h, [r[3] for r in z_rows], height=h, color=C_FOG, edgecolor=C_SLATE, lw=0.55, hatch="////", label=r"$E_{\mathrm{dig}}$ ($\downarrow$)", zorder=3)

    ax2.axvline(nat_mmlu_z, color=C_TEAL, lw=0.85, ls="--", zorder=2)

    for idx, (lbl, g, m, e) in enumerate(z_rows):
        bold = (lbl == "Ours")
        ax2.text(g + 2.0, y[idx] - h, f"{g:.1f}", va="center", ha="left", fontsize=5.9,
                 fontweight="bold" if bold else "normal", color=C_NAVY if bold else C_INK)
        ax2.text(m + 2.0, y[idx],     f"{m:.1f}", va="center", ha="left", fontsize=5.9,
                 fontweight="bold" if bold else "normal", color=C_TEAL if bold else C_INK)
        ax2.text(e + 2.0, y[idx] + h, f"{e:.1f}", va="center", ha="left", fontsize=5.9,
                 fontweight="bold" if bold else "normal", color=C_SLATE)

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in z_rows], fontsize=6.6)
    ax2.set_xlim(0, 122)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Percentage (%)", labelpad=2.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, 1.22), ncol=3, frameon=False,
               handlelength=0.95, handletextpad=0.30, columnspacing=0.60, fontsize=6.5)
    ax2.text(0.50, -0.34, "(c) Zero-Oracle Collision vs. MMLU", transform=ax2.transAxes,
             ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_INK)

    pdf_path = OUT_DIR / "fig2_results_combined.pdf"
    png_path = OUT_DIR / "fig2_results_combined.png"
    fig.savefig(pdf_path, facecolor="white")
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[Fig 2 Polished Paper-1 Matplotlib] Saved -> {pdf_path} & {png_path}")


def build_fig3_scaling_layers() -> None:
    """Generate Figure 3: Budget Scaling Curves (E1 Finer + E2 Coarser) and Layer Sensitivity Inverted-U (F2)."""
    _set_serif_rc()
    finer = _load_json("full_t2_finer_llama31.json", V3_DIR)
    coarser = _load_json("full_t2_coarser_qwen25.json", V3_DIR)
    coarser_ex = _load_json("full_t2_coarser_extra.json", V3_DIR)
    e1 = _load_json("full_scaling_finer.json", V3_DIR)
    e2 = _load_json("full_scaling_coarser.json", V3_DIR)
    f2 = _load_json("full_ablations_layers_lr.json", V3_DIR)

    fig = plt.figure(figsize=(ACL_W, 2.22), facecolor="white")
    ax0 = fig.add_axes([0.072, 0.255, 0.255, 0.565])
    ax1 = fig.add_axes([0.402, 0.255, 0.255, 0.565])
    ax2 = fig.add_axes([0.735, 0.255, 0.245, 0.565])

    def _avg4(g: dict, ex: dict) -> float:
        return (float(g["acc_pct"]) + float(ex["hotpotqa"]["em_pct"]) + float(ex["mmlu"]["acc_pct"]) + float(ex["humaneval"]["pass1_pct"])) / 4.0

    # Panel (a): Finer-Split Scaling (0 -> 25M tokens, matched 8x512 schedule across all arms!)
    _frame_axis(ax0, "both")
    f_s0 = _avg4(finer["finer_pre_stage2_gsm8k"], finer["finer_pre_stage2_extra"])
    e1a = e1.get("finer_split_v2", {})
    if "loop_top2" in e1a:
        lt = e1a["loop_top2"]
        xs = [0.0, 0.61, 2.46, 10.0, 25.0]
        ys = [
            f_s0,
            _avg4(lt["milestones"]["150"]["gsm8k"], lt["milestones"]["150"]["extra"]),
            _avg4(lt["milestones"]["600"]["gsm8k"], lt["milestones"]["600"]["extra"]),
            _avg4(lt["milestones"]["2440"]["gsm8k"], lt["milestones"]["2440"]["extra"]),
            _avg4(lt["post_stage2_gsm8k"], lt["post_stage2_extra"]),
        ]
        ax0.plot(xs, ys, "-o", color=C_NAVY, lw=1.35, ms=4.2, label="LOOP-Align Top-2", zorder=5)
    if "full_cpt" in e1a:
        fc = e1a["full_cpt"]
        xs = [0.0, 0.61, 2.46, 10.0]
        ys = [
            f_s0,
            _avg4(fc["milestones"]["150"]["gsm8k"], fc["milestones"]["150"]["extra"]),
            _avg4(fc["milestones"]["600"]["gsm8k"], fc["milestones"]["600"]["extra"]),
            _avg4(fc["post_stage2_gsm8k"], fc["post_stage2_extra"]),
        ]
        ax0.plot(xs, ys, "--v", color=C_SLATE, lw=1.05, ms=4.0, label="Full-CPT", zorder=4)
    if "tokalign" in e1a:
        tk = e1a["tokalign"]
        xs = [0.0, 0.61, 2.46, 10.0]
        ys = [
            f_s0,
            _avg4(tk["milestones"]["150"]["gsm8k"], tk["milestones"]["150"]["extra"]),
            _avg4(tk["milestones"]["600"]["gsm8k"], tk["milestones"]["600"]["extra"]),
            _avg4(tk["post_stage2_gsm8k"], tk["post_stage2_extra"]),
        ]
        ax0.plot(xs, ys, ":s", color=C_GLACIER, lw=1.05, ms=3.8, label="TokAlign", zorder=3)
    if "loop_full32" in e1a:
        lf = e1a["loop_full32"]
        xs = [0.0, 0.61, 2.46, 10.0]
        ys = [
            f_s0,
            _avg4(lf["milestones"]["150"]["gsm8k"], lf["milestones"]["150"]["extra"]),
            _avg4(lf["milestones"]["600"]["gsm8k"], lf["milestones"]["600"]["extra"]),
            _avg4(lf["post_stage2_gsm8k"], lf["post_stage2_extra"]),
        ]
        ax0.plot(xs, ys, "-.^", color=C_TEAL_M, lw=1.05, ms=3.8, label="LOOP Full-32", zorder=4)
    ax0.set_xlim(-0.8, 26.5)
    ax0.set_ylim(43, 62)
    ax0.set_xticks([0, 5, 10, 15, 20, 25])
    ax0.set_xlabel("Calibration tokens (M)", labelpad=2.5)
    ax0.set_ylabel("4-Task Mean (%)", labelpad=2.5)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=5.8, handlelength=1.4)
    ax0.text(0.50, -0.35, "(a) Finer-Split Scaling", transform=ax0.transAxes, ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_INK)

    # Panel (b): Coarser-Merge Scaling (0 -> 10M tokens, matched 8x512 schedule!)
    _frame_axis(ax1, "both")
    c_s0_d = coarser["coarser_step0_piecemean"]
    c_s0 = _avg4(c_s0_d["gsm8k"], c_s0_d["extra"])
    e2a = e2.get("coarser_two_stage", {})
    if "loop_dualend" in e2a:
        ld = e2a["loop_dualend"]
        xs = [0.0, 2.46, 5.0, 10.0]
        ys = [
            c_s0,
            _avg4(ld["milestones"]["600"]["gsm8k"], ld["milestones"]["600"]["extra"]),
            _avg4(ld["milestones"]["1220"]["gsm8k"], ld["milestones"]["1220"]["extra"]),
            _avg4(ld["stage2_gsm8k"], ld["stage2_extra"]),
        ]
        ax1.plot(xs, ys, "-o", color=C_NAVY, lw=1.35, ms=4.2, label="Dual-End Frozen", zorder=5)
    if "loop_s2full" in e2a:
        ls = e2a["loop_s2full"]
        xs = [0.0, 2.46, 5.0, 10.0]
        ys = [
            c_s0,
            _avg4(ls["milestones"]["600"]["gsm8k"], ls["milestones"]["600"]["extra"]),
            _avg4(ls["milestones"]["1220"]["gsm8k"], ls["milestones"]["1220"]["extra"]),
            _avg4(ls["stage2_gsm8k"], ls["stage2_extra"]),
        ]
        ax1.plot(xs, ys, "-.^", color=C_TEAL_M, lw=1.10, ms=4.0, label="S2-Full 28L", zorder=4)
    if "fvt_cpt" in e2a:
        fc = e2a["fvt_cpt"]
        xs = [0.0, 2.46, 5.0, 10.0]
        ys = [
            c_s0,
            _avg4(fc["milestones"]["600"]["gsm8k"], fc["milestones"]["600"]["extra"]),
            _avg4(fc["milestones"]["1220"]["gsm8k"], fc["milestones"]["1220"]["extra"]),
            _avg4(fc["gsm8k"], fc["extra"]),
        ]
        ax1.plot(xs, ys, "--v", color=C_SLATE, lw=1.05, ms=4.0, label="FVT + Full-CPT", zorder=3)
    if "tokalign" in e2a:
        tk = e2a["tokalign"]
        xs, ys = [0.0], [c_s0]
        if "600" in tk.get("milestones", {}):
            xs.append(2.46); ys.append(_avg4(tk["milestones"]["600"]["gsm8k"], tk["milestones"]["600"]["extra"]))
        if "1220" in tk.get("milestones", {}):
            xs.append(5.0); ys.append(_avg4(tk["milestones"]["1220"]["gsm8k"], tk["milestones"]["1220"]["extra"]))
        xs.append(10.0); ys.append(_avg4(tk["gsm8k"], tk["extra"]))
        ax1.plot(xs, ys, ":s", color=C_GLACIER, lw=1.05, ms=3.8, label="TokAlign", zorder=3)
    ax1.set_xlim(-0.4, 10.6)
    ax1.set_ylim(46, 61.5)
    ax1.set_xticks([0, 2.5, 5, 7.5, 10])
    ax1.set_xlabel("Calibration tokens (M)", labelpad=2.5)
    ax1.set_ylabel("4-Task Mean (%)", labelpad=2.5)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=5.8, handlelength=1.4)
    ax1.text(0.50, -0.35, "(b) Coarser-Merge Scaling", transform=ax1.transAxes, ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_INK)

    # Panel (c): Finer-Split Layer Sensitivity Inverted-U (Top-0 -> Full-32)
    _frame_axis(ax2, "y")
    f2a = f2.get("finer_split_v2", {})
    labels = ["Top-0", "Top-1", "Top-2", "Top-4", "Full-32"]
    g_pts, h_pts, a_pts = [], [], []
    for k in ("top0", "top1", "__top2__", "top4", "full32"):
        if k == "__top2__":
            e = finer["finer_split_v2"]["pure_distill_prose"]
        else:
            e = f2a.get(k, {})
        if "post_stage2_gsm8k" in e:
            g_pts.append(float(e["post_stage2_gsm8k"]["acc_pct"]))
            h_pts.append(float(e["post_stage2_extra"]["humaneval"]["pass1_pct"]))
            a_pts.append(_avg4(e["post_stage2_gsm8k"], e["post_stage2_extra"]))
        else:
            g_pts.append(np.nan); h_pts.append(np.nan); a_pts.append(np.nan)
    xi = np.arange(len(labels))
    ax2.plot(xi, g_pts, "-o", color=C_NAVY, lw=1.25, ms=4.2, label="GSM8K", zorder=5)
    ax2.plot(xi, h_pts, "--s", color=C_TEAL_M, lw=1.10, ms=3.8, label="HumanEval", zorder=4)
    ax2.plot(xi, a_pts, "-^", color=C_BLUE, lw=1.20, ms=4.0, label="4-Task Avg", zorder=5)
    ax2.set_xticks(xi)
    ax2.set_xticklabels(labels, fontsize=6.4)
    ax2.set_ylim(20, 69)
    ax2.set_xlabel("Unfrozen top layers", labelpad=2.5)
    ax2.set_ylabel("Score (%)", labelpad=2.5)
    ax2.legend(loc="lower center", ncol=1, frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=5.8, handlelength=1.4)
    ax2.text(0.50, -0.35, "(c) Finer Layer Sensitivity", transform=ax2.transAxes, ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_INK)

    pdf_path = OUT_DIR / "fig3_scaling_layers.pdf"
    png_path = OUT_DIR / "fig3_scaling_layers.png"
    fig.savefig(pdf_path, facecolor="white")
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[Fig 3 Scaling & Layers] Saved -> {pdf_path} & {png_path}")


def build_fig4_closure() -> None:
    """Three-panel causal bridge linking §§3-5 diagnostics directly to §6 LOOP-Align repair."""
    _set_serif_rc()
    exp_d = _load_json("exp_d_layer_swap.json", V3_DIR)
    c1_j = _load_json("exp_c1_continuation_probe.json", V3_DIR)
    z31c = _load_json("full_t3_z31c.json", V3_DIR)
    finer = _load_json("full_t2_finer_llama31.json", V3_DIR)
    exp_b_s = _load_json("exp_b_m1_sync.json", V3_DIR)
    exp_b_h = _load_json("exp_b_m2_hybrid.json", V3_DIR)

    fig = plt.figure(figsize=(ACL_W, 2.12), facecolor="white")
    ax0 = fig.add_axes([0.068, 0.285, 0.225, 0.565])
    ax1 = fig.add_axes([0.382, 0.285, 0.238, 0.565])
    ax2 = fig.add_axes([0.700, 0.285, 0.210, 0.565])

    # Panel (a): Exp D Layer-Group Weight Swap (GSM8K & Num KL) -> bridges §5 to §6
    _frame_axis(ax0, "y")
    sw = exp_d.get("swaps", {})
    d_keys = [
        ("step0_omp16", "Step-0"),
        ("revert_bottom_L0_6", "Rev.\nL0-6"),
        ("revert_num_ein_only", "Rev.\nNumE"),
        ("trained_full", "Full\nTrain"),
        ("revert_middle_L7_20", "Rev.\nL7-20"),
    ]
    d_lbls = [lbl for _, lbl in d_keys]
    d_acc = [float(sw.get(k, {}).get("gsm8k_full_1319", 0.0)) for k, _ in d_keys]
    d_kl = [float(sw.get(k, {}).get("numeric_pos_kl", 0.0)) for k, _ in d_keys]
    x0 = np.arange(len(d_keys))
    cols0 = [C_FOG, C_SLATE_M, C_GLACIER, C_BLUE, C_NAVY]
    bars0 = ax0.bar(x0, d_acc, width=0.58, color=cols0, edgecolor=C_FRAME, linewidth=0.55, zorder=3)
    for b, v in zip(bars0, d_acc):
        ax0.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, color=C_INK, fontweight="bold" if v > 68 else "normal")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(d_lbls, fontsize=5.8)
    ax0.set_ylim(0, 82)
    ax0.set_ylabel("GSM8K 1,319 (%)", labelpad=2.0)
    ax0r = ax0.twinx()
    ax0r.plot(x0, d_kl, "-o", color=C_TEAL, lw=1.15, ms=3.5, label="Num. KL", zorder=5)
    ax0r.set_ylim(0, 3.0)
    ax0r.set_ylabel("Num. KL", color=C_TEAL, fontsize=6.6, labelpad=1.5)
    ax0r.tick_params(axis="y", colors=C_TEAL, labelsize=6.0, direction="in", length=2.0)
    for sp in ("top", "left", "bottom"):
        ax0r.spines[sp].set_visible(False)
    ax0r.spines["right"].set_color(C_TEAL)
    ax0r.spines["right"].set_linewidth(0.62)
    ax0.text(0.50, -0.37, "(a) Middle-Layer Drift (Exp D)", transform=ax0.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_INK)

    # Panel (b): Astra C1 Direct Continuation-Mass Restoration (falls back to Exp B until C1 JSON arrives)
    _frame_axis(ax1, "y")
    c1_arms = c1_j.get("arms", {})
    if c1_arms and all(k in c1_arms for k in ("step0_swap", "sync_kl_only", "interface_hard_ce", "uld_adapted", "loop_pure_distill")):
        arm_order = [
            ("step0_swap", "Step-0"),
            ("sync_kl_only", "Sync\nOnly"),
            ("interface_hard_ce", "Hard\nCE"),
            ("uld_adapted", "ULD"),
            ("loop_pure_distill", "LOOP\nPure"),
        ]
        if "loop_hybrid_ce" in c1_arms:
            arm_order.append(("loop_hybrid_ce", "LOOP\nHyb."))
        x1 = np.arange(len(arm_order))
        p_dig = [float(c1_arms[k]["gsm8k_gold_split"]["mid_all"]["p_digit_mean_pct"]) for k, _ in arm_order]
        ext_d = [float(c1_arms[k]["gsm8k_gold_split"]["terminal"]["extra_digit_argmax_pct"]) for k, _ in arm_order]
        w1 = 0.38
        b_pd = ax1.bar(x1 - w1 / 2, p_dig, width=w1, color=C_NAVY, edgecolor=C_FRAME, linewidth=0.5, label=r"$P(\mathcal{D}\mid h)$", zorder=3)
        b_ex = ax1.bar(x1 + w1 / 2, ext_d, width=w1, color=C_GLACIER, edgecolor=C_FRAME, linewidth=0.5, label="Extra-Dig.", zorder=3)
        for b, v in zip(b_pd, p_dig):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=5.4, color=C_INK)
        ax1.set_xticks(x1)
        ax1.set_xticklabels([l for _, l in arm_order], fontsize=5.6)
        ax1.set_ylim(0, 108)
        ax1.set_ylabel("Rate / Prob. (%)", labelpad=2.0)
        ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=5.5, handlelength=1.1)
        ax1.text(0.50, -0.37, "(b) Split Continuation Closure", transform=ax1.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_INK)
    else:
        fa = finer.get("finer_split_v2", {})
        so = exp_b_s.get("finer_split_v2", {}).get("sync_only_prose", {})
        hy = exp_b_h.get("finer_split_v2", {}).get("hybrid_ce_prose", {})
        fb_items = [
            ("Sync\nOnly", float(so.get("post_stage2_gsm8k", {}).get("acc_pct", 5.69)), float(so.get("post_stage2_extra", {}).get("humaneval", {}).get("pass1_pct", 58.54))),
            ("Hard\nCE", float(fa.get("ce_prose", {}).get("post_stage2_gsm8k", {}).get("acc_pct", 43.75)), float(fa.get("ce_prose", {}).get("post_stage2_extra", {}).get("humaneval", {}).get("pass1_pct", 50.0))),
            ("ULD", float(fa.get("uld_prose", {}).get("post_stage2_gsm8k", {}).get("acc_pct", 48.60)), float(fa.get("uld_prose", {}).get("post_stage2_extra", {}).get("humaneval", {}).get("pass1_pct", 52.44))),
            ("LOOP\nPure", float(fa.get("pure_distill_prose", {}).get("post_stage2_gsm8k", {}).get("acc_pct", 49.96)), float(fa.get("pure_distill_prose", {}).get("post_stage2_extra", {}).get("humaneval", {}).get("pass1_pct", 63.41))),
            ("LOOP\nHyb.", float(hy.get("post_stage2_gsm8k", {}).get("acc_pct", 50.80)), float(hy.get("post_stage2_extra", {}).get("humaneval", {}).get("pass1_pct", 62.20))),
        ]
        x1 = np.arange(len(fb_items))
        w1 = 0.36
        ax1.bar(x1 - w1 / 2, [r[1] for r in fb_items], width=w1, color=C_NAVY, edgecolor=C_FRAME, linewidth=0.5, label="GSM8K", zorder=3)
        ax1.bar(x1 + w1 / 2, [r[2] for r in fb_items], width=w1, color=C_TEAL_M, edgecolor=C_FRAME, linewidth=0.5, label="HumanEval", zorder=3)
        ax1.set_xticks(x1)
        ax1.set_xticklabels([r[0] for r in fb_items], fontsize=5.8)
        ax1.set_ylim(0, 74)
        ax1.set_ylabel("Accuracy (%)", labelpad=2.0)
        ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=5.5, handlelength=1.1)
        ax1.text(0.50, -0.37, "(b) Prefix Objective Decomposition", transform=ax1.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_INK)

    # Panel (c): Zero-Oracle Collision Clearing (E_dig vs GSM8K) -> bridges §4 to §6
    _frame_axis(ax2, "y")
    za = z31c.get("z31c_two_stage", {})
    z_order = [
        ("unfrozen_cpt", "FVT"),
        ("focus_cpt", "FOC."),
        ("omp_cpt", "TS"),
        ("tokalign", "TokA."),
        ("two_stage", "LOOP"),
    ]
    z_gsm = [float(za[k]["history"][-1]["gsm8k"]["acc_pct"]) for k, _ in z_order]
    z_ed = [float(za[k]["history"][-1]["E_dig"]) for k, _ in z_order]
    x2 = np.arange(len(z_order))
    cols2 = [C_FOG, C_SLATE_M, C_GLACIER, C_BLUE, C_NAVY]
    bars2 = ax2.bar(x2, z_gsm, width=0.56, color=cols2, edgecolor=C_FRAME, linewidth=0.55, zorder=3)
    for b, v in zip(bars2, z_gsm):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, color=C_INK, fontweight="bold" if v > 52 else "normal")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in z_order], fontsize=5.8)
    ax2.set_ylim(38, 59)
    ax2.set_ylabel("GSM8K (%)", labelpad=2.0)
    ax2r = ax2.twinx()
    ax2r.plot(x2, z_ed, "-s", color=C_TEAL, lw=1.15, ms=3.5, zorder=5)
    ax2r.set_ylim(-0.05, 1.15)
    ax2r.set_ylabel(r"$E_{\mathrm{dig}}\downarrow$", color=C_TEAL, fontsize=6.6, labelpad=1.5)
    ax2r.tick_params(axis="y", colors=C_TEAL, labelsize=6.0, direction="in", length=2.0)
    for sp in ("top", "left", "bottom"):
        ax2r.spines[sp].set_visible(False)
    ax2r.spines["right"].set_color(C_TEAL)
    ax2r.spines["right"].set_linewidth(0.62)
    ax2.text(0.50, -0.37, "(c) Zero-Oracle Collision Clearing", transform=ax2.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_INK)

    pdf_path = OUT_DIR / "fig4_repair_closure.pdf"
    png_path = OUT_DIR / "fig4_repair_closure.png"
    fig.savefig(pdf_path, facecolor="white")
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[Fig 4 Causal Closure] Saved -> {pdf_path} & {png_path}")


if __name__ == "__main__":
    build_fig2_results()
    build_fig3_scaling_layers()
    build_fig4_closure()
