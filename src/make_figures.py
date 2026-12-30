#!/usr/bin/env python3
"""
Generate all 5 matplotlib publication figures (Figures 2-6) from aggregated result
JSON ledgers in `results/`. Figure 1 is generated separately by `make_fig1_svg.py`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_W = 6.30  # Two-column text width in inches

C_NAVY = "#183A5A"
C_MID = "#2F6690"
C_SKY = "#D4E5F2"
C_TEAL = "#488B86"
C_TEAL_D = "#2E6F6D"
C_TEAL_L = "#85B5B1"
C_SKY_L = "#5E97B8"
C_SLATE = "#526577"
C_SLATE_D = "#425466"
C_SLATE_M = "#6D7F91"
C_FOG = "#DCE3EA"
T_MINT = "#EFF6FA"
T_MIST = "#F3F8F7"
C_FRAME = "#22313F"
C_GRID = "#DFE7EE"
C_INK = "#182430"
C_SUB = "#526577"


def _set_serif_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 8.2,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 7.3,
        "axes.edgecolor": C_FRAME,
        "axes.linewidth": 0.62,
        "xtick.color": C_FRAME,
        "ytick.color": C_FRAME,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _frame_axis(ax, grid_axis: str = "y") -> None:
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.45, color=C_GRID, alpha=0.9)
    for sp in ax.spines.values():
        sp.set_edgecolor(C_FRAME)
        sp.set_linewidth(0.62)


def _despine_axis(ax, grid_axis: str = "x") -> None:
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.45, color=C_GRID, alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_edgecolor(C_FRAME)
    ax.spines["bottom"].set_edgecolor(C_FRAME)


def make_fig2_causal_localization(out_dir: Path) -> None:
    _set_serif_rc()
    summary = json.loads((RESULTS_DIR / "figure_summary_data.json").read_text(encoding="utf-8"))
    f2 = summary["fig2"]

    fig = plt.figure(figsize=(FIG_W, 2.38), facecolor="white")
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.27, 1.03],
        left=0.180, right=0.988, top=0.845, bottom=0.225, wspace=0.36,
    )

    ax = fig.add_subplot(gs[0, 0])
    rows = f2["segmentation_matrix_rows"]
    col_labels = ["1-dig\n[3,1,1,1]", "2-dig\n[3,2]", "Short\n[2,3]", "Regular\n[3,3,3]", "Early\n[1,3,2,3]", "Late\n[3,1,2,3]"]
    n_rows, n_cols = len(rows), len(col_labels)
    navy_cmap = mcolors.LinearSegmentedColormap.from_list("navy_seq", ["#EBF3F9", "#BFD8EC", "#4980A8", C_NAVY])

    for r_idx, row in enumerate(rows):
        vals, hsig = row["vals"], row["holm_sig"]
        delta = vals[5] - vals[4]
        y_pos = n_rows - 1 - r_idx
        for c_idx, v in enumerate(vals):
            x_off = c_idx + (0.20 if c_idx >= 2 else 0.0)
            if v <= 0.1:
                fc, ec, lw, tc, fw = "#EBF0F4", "#CBD5E1", 0.60, C_SLATE_D, "bold"
            else:
                norm_v = np.clip((v - 45.0) / 55.0, 0.0, 1.0)
                fc, ec, lw = navy_cmap(norm_v), "#FFFFFF", 0.75
                tc = "white" if norm_v > 0.55 else C_INK
                fw = "bold" if (c_idx in (4, 5) and hsig) or r_idx == n_rows - 1 else "normal"
            ax.add_patch(FancyBboxPatch(
                (x_off + 0.04, y_pos - 0.41), 0.92, 0.82,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
            ))
            txt = "100" if v >= 99.95 else f"{v:.1f}"
            ax.text(x_off + 0.50, y_pos, txt, ha="center", va="center", fontsize=6.8, color=tc, fontweight=fw, zorder=3)

        dx = n_cols + 0.34
        if r_idx == n_rows - 1:
            dtxt, dcol, dfw, dfc, dec = "0.0", C_SLATE, "normal", "#F7FAFC", C_GRID
        else:
            dtxt = f"+{delta:.1f}{'*' if hsig else ''}"
            dcol = C_TEAL_D if hsig else C_SLATE
            dfw = "bold" if hsig else "normal"
            dfc = "#DCECE9" if hsig else "#F7FAFC"
            dec = "#A5C7C4" if hsig else C_GRID
        ax.add_patch(FancyBboxPatch(
            (dx, y_pos - 0.39), 1.16, 0.78,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor=dfc, edgecolor=dec, linewidth=0.65, zorder=2,
        ))
        ax.text(dx + 0.58, y_pos, dtxt, ha="center", va="center", fontsize=6.7, color=dcol, fontweight=dfw, zorder=3)

    ax.plot([2.10, 2.10], [-0.52, n_rows - 0.42], color="#A4B6C6", lw=0.80, ls="--", zorder=4)
    ax.plot([-0.02, n_cols + 1.50], [0.50, 0.50], color="#A4B6C6", lw=0.80, ls="-", zorder=4)
    ax.text(1.00, n_rows + 0.78, "Ends < 3-dig (Blocked)", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_SLATE_D, clip_on=False)
    ax.plot([0.05, 1.95], [n_rows + 0.66, n_rows + 0.66], color=C_SLATE_M, lw=1.10, clip_on=False)
    ax.text(4.20, n_rows + 0.78, "Ends = 3-dig (Continues)", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_NAVY, clip_on=False)
    ax.plot([2.24, 6.16], [n_rows + 0.66, n_rows + 0.66], color=C_NAVY, lw=1.10, clip_on=False)
    ax.text(n_cols + 0.92, n_rows + 0.78, r"Late$-$Early", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_TEAL_D, clip_on=False)

    for c_idx, clbl in enumerate(col_labels):
        nudge = -0.04 if c_idx == 4 else (0.04 if c_idx == 5 else 0.0)
        x_off = c_idx + (0.20 if c_idx >= 2 else 0.0) + 0.50 + nudge
        ax.text(x_off, n_rows - 0.36, clbl, ha="center", va="bottom", fontsize=6.05, color="#334155", linespacing=1.04)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([r["label"] for r in rows][::-1], fontsize=6.5, color=C_INK)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xticks([])
    ax.set_xlim(-0.04, n_cols + 1.54)
    ax.set_ylim(-0.56, n_rows + 0.95)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.50, -0.055, "Next-digit copy accuracy (%, $n{=}200$; * Holm $p{<}.05$)", transform=ax.transAxes, ha="center", va="top", fontsize=6.7, color="#475569")
    pos_a = ax.get_position()
    fig.text(pos_a.x0 + pos_a.width * 0.50, 0.058, "(a) Two-Level Segmentation Matrix", ha="center", va="top", fontsize=8.2, family="serif", fontweight="bold", color=C_INK)

    ax_b = fig.add_subplot(gs[0, 1])
    _despine_axis(ax_b, grid_axis="x")
    cats = f2["gate_outcomes_n500"]["categories"]
    yb = np.arange(len(cats))[::-1]
    bar_h = 0.34
    ax_b.axvline(f2["gate_outcomes_n500"]["native_ceiling_pct"], color=C_TEAL_D, lw=0.95, ls="--", alpha=0.72, zorder=2)
    ax_b.text(86.2, 4.58, f"Native {f2['gate_outcomes_n500']['native_ceiling_pct']:.1f}%", ha="right", va="bottom", fontsize=6.8, fontweight="bold", color=C_TEAL_D, clip_on=False)
    ax_b.barh(yb + bar_h / 2 + 0.02, [c["strict_pct"] for c in cats], height=bar_h, color=C_FOG, edgecolor=C_SLATE_M, lw=0.55, label="Strict Donor", zorder=3)
    ax_b.barh(yb - bar_h / 2 - 0.02, [c["gate_pct"] for c in cats], height=bar_h, color=C_NAVY, edgecolor=C_FRAME, lw=0.55, label="Logit+Prefix Gate", zorder=3)
    d_colors = [C_TEAL_D, C_NAVY, C_SLATE, C_SLATE_D, C_SLATE]
    for idx, c in enumerate(cats):
        yy = yb[idx]
        diff = c["gate_pct"] - c["strict_pct"]
        sign = "+" if diff >= 0 else "\u2212"
        ax_b.text(c["strict_pct"] + 1.3, yy + bar_h / 2 + 0.02, f"{c['strict_pct']:.1f}%", ha="left", va="center", fontsize=6.7, color="#64748B")
        ax_b.text(c["gate_pct"] + 1.3, yy - bar_h / 2 - 0.02, f"{c['gate_pct']:.1f}% ({sign}{abs(diff):.1f})", ha="left", va="center", fontsize=6.8, fontweight="bold" if c["emph"] else "normal", color=d_colors[idx])

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([c["label"] for c in cats], fontsize=6.9, color=C_INK, linespacing=1.05)
    ax_b.set_xlim(0, 87.0)
    ax_b.set_xticks([0, 20, 40, 60, 80])
    ax_b.set_ylim(-0.56, len(cats) - 0.42)
    ax_b.set_xlabel("Share of held-out GSM8K items (%, $n{=}500$)", fontsize=7.6, labelpad=3.0)
    ax_b.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.06, 1.24), ncol=2, fontsize=7.0, handlelength=1.1, columnspacing=0.8)
    pos_b = ax_b.get_position()
    fig.text(pos_b.x0 + pos_b.width * 0.50, 0.058, "(b) Strict-Donor vs. Gate Outcomes", ha="center", va="top", fontsize=8.2, family="serif", fontweight="bold", color=C_INK)

    out_pdf = out_dir / "fig2_causal_localization.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[Fig 2] Saved -> {out_pdf}")


def make_fig3_real_transplant(out_dir: Path) -> None:
    _set_serif_rc()
    summary = json.loads((RESULTS_DIR / "figure_summary_data.json").read_text(encoding="utf-8"))
    f3a = summary["fig3a_exposure"]
    med_num_zh = json.loads((RESULTS_DIR / "fairness_mediation_and_phi4_cpt_results.json").read_text(encoding="utf-8"))["subspace_mediation"]
    med_en = json.loads((RESULTS_DIR / "second_model_protective_mediation_results.json").read_text(encoding="utf-8"))["llama31_en_lex_fb"]
    med_ar = json.loads((RESULTS_DIR / "opendomain_micro_cpt_and_mediation_results.json").read_text(encoding="utf-8"))["arabic_tydiqa_mediation"]
    med_py = json.loads((RESULTS_DIR / "python_mediation_arabic_cpt_and_mistral_zett_results.json").read_text(encoding="utf-8"))["python_blend_mediation"]
    phase = json.loads((RESULTS_DIR / "cosine_phase_transition_results.json").read_text(encoding="utf-8"))["phase_transition"]

    fig = plt.figure(figsize=(FIG_W, 2.38), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.15, 1.05], left=0.062, right=0.988, top=0.815, bottom=0.295, wspace=0.24)

    ax_a = fig.add_subplot(gs[0, 0])
    _frame_axis(ax_a, "y")
    xg = np.arange(len(f3a["groups"]), dtype=float)
    bw = 0.185
    ax_a.axvline(1.5, color="#C5D2DF", lw=0.75, ls="--", zorder=1)
    ax_a.bar(xg - 1.5 * bw, f3a["ridge"], bw, color=C_SLATE_M, edgecolor=C_FRAME, lw=0.38, label="Ridge", zorder=3)
    ax_a.bar(xg - 0.5 * bw, f3a["random"], bw, color=C_FOG, edgecolor=C_FRAME, lw=0.38, label="Random", zorder=3)
    ax_a.bar(xg + 0.5 * bw, f3a["focus"], bw, color=C_TEAL, edgecolor=C_FRAME, lw=0.38, label="FOCUS", zorder=3)
    ax_a.bar(xg + 1.5 * bw, f3a["mean"], bw, color=C_NAVY, edgecolor=C_FRAME, lw=0.38, label="Mean", zorder=3)
    ax_a.text(0.48, 102.5, "<0.03% tok. emit", ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_SLATE_D)
    ax_a.text(2.52, 102.5, "45–68% seq. exp.", ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_NAVY)
    ax_a.text(0.0, 38.2, "35.6", ha="center", va="bottom", fontsize=5.8, color=C_SUB)
    ax_a.text(1.0, 84.5, "82.0", ha="center", va="bottom", fontsize=5.8, color=C_SUB)
    for idx in (2, 3):
        ax_a.text(idx - 1.5 * bw - 0.08, f3a["ridge"][idx] + 2.0, f"{f3a['ridge'][idx]:.0f}", ha="center", va="bottom", fontsize=5.8, color=C_SLATE_D, fontweight="bold")
        ax_a.text(idx + 1.5 * bw + 0.05, f3a["mean"][idx] + 2.0, f"{f3a['mean'][idx]:.0f}", ha="center", va="bottom", fontsize=5.8, color=C_NAVY, fontweight="bold")
    ax_a.set_xticks(xg)
    ax_a.set_xticklabels(f3a["groups"], fontsize=5.35, linespacing=1.00)
    ax_a.set_xlim(-0.55, 3.55)
    ax_a.set_ylim(0, 111)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Task score (%)", fontsize=7.3, labelpad=2.0)
    ax_a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.22), ncol=4, fontsize=5.55, handlelength=0.75, handletextpad=0.20, columnspacing=0.35)
    pos_a = ax_a.get_position()
    fig.text(pos_a.x0 + pos_a.width * 0.50, 0.050, "(a) Exposure Separates Methods", ha="center", va="top", fontsize=7.5, family="serif", fontweight="bold", color=C_INK)

    ax_b = fig.add_subplot(gs[0, 1])
    _frame_axis(ax_b, "y")
    m_l3n, m_oln, m_qhz = med_num_zh["llama31_num_b50"], med_num_zh["olmo2_num_b50"], med_num_zh["qwen25_hanzi_fvt"]
    cats = ["Llama\nMath", "OLMo\nMath", "Qwen\nCode", "Llama\nEnglish", "Qwen\nChinese", "Llama\nArabic"]
    nat_vals = [m_l3n["natural_acc_pct"], m_oln["natural_acc_pct"], med_py["natural_blend"]["pass1_pct"], med_en["natural_acc_pct"], m_qhz["natural_acc_pct"], med_ar["natural_fvt"]["char_f1_pct"]]
    keep_vals = [m_l3n["conditions"]["keep_U_const_only"]["mean_acc_pct"], m_oln["conditions"]["keep_U_const_only"]["mean_acc_pct"], med_py["keep_Uconst_3s_pass1_mean"], med_en["conditions"]["keep_U_const_only"]["mean_acc_pct"], m_qhz["conditions"]["keep_U_const_only"]["mean_acc_pct"], med_ar["keep_Uconst_3s_charf1_mean"]]
    keep_sd = [m_l3n["conditions"]["keep_U_const_only"]["std_acc_pct"], m_oln["conditions"]["keep_U_const_only"]["std_acc_pct"], float(np.std(med_py["keep_Uconst_3s_pass1_accs"])), med_en["conditions"]["keep_U_const_only"]["std_acc_pct"], m_qhz["conditions"]["keep_U_const_only"]["std_acc_pct"], float(np.std(med_ar["keep_Uconst_3s_charf1_accs"]))]
    rot_vals = [m_l3n["conditions"]["full_shared_rot"]["mean_acc_pct"], m_oln["conditions"]["full_shared_rot"]["mean_acc_pct"], med_py["rot_3s_pass1_mean"], med_en["conditions"]["full_shared_rot"]["mean_acc_pct"], m_qhz["conditions"]["full_shared_rot"]["mean_acc_pct"], med_ar["rot_3s_charf1_mean"]]
    rot_sd = [m_l3n["conditions"]["full_shared_rot"]["std_acc_pct"], m_oln["conditions"]["full_shared_rot"]["std_acc_pct"], float(np.std(med_py["rot_3s_pass1_accs"])), med_en["conditions"]["full_shared_rot"]["std_acc_pct"], m_qhz["conditions"]["full_shared_rot"]["std_acc_pct"], float(np.std(med_ar["rot_3s_charf1_accs"]))]
    rem_vals = [m_l3n["conditions"]["remove_U_const"]["mean_acc_pct"], m_oln["conditions"]["remove_U_const"]["mean_acc_pct"], med_py["rem_Uconst_3s_pass1_mean"], med_en["conditions"]["remove_U_const"]["mean_acc_pct"], m_qhz["conditions"]["remove_U_const"]["mean_acc_pct"], med_ar["rem_Uconst_3s_charf1_mean"]]
    rem_sd = [m_l3n["conditions"]["remove_U_const"]["std_acc_pct"], m_oln["conditions"]["remove_U_const"]["std_acc_pct"], float(np.std(med_py["rem_Uconst_3s_pass1_accs"])), med_en["conditions"]["remove_U_const"]["std_acc_pct"], m_qhz["conditions"]["remove_U_const"]["std_acc_pct"], float(np.std(med_ar["rem_Uconst_3s_charf1_accs"]))]

    xc = np.arange(len(cats), dtype=float)
    bw_b = 0.19
    ek = dict(ecolor=C_FRAME, elinewidth=0.50, capthick=0.40)
    ax_b.axvline(2.5, color="#C5D2DF", lw=0.75, ls="--", zorder=1)
    ax_b.bar(xc - 1.5 * bw_b, nat_vals, bw_b, color=C_SLATE_M, edgecolor=C_FRAME, lw=0.38, label="Raw", zorder=3)
    ax_b.bar(xc - 0.5 * bw_b, keep_vals, bw_b, yerr=keep_sd, capsize=0.9, error_kw=ek, color=C_FOG, edgecolor=C_FRAME, lw=0.38, label=r"Keep $U_{\mathrm{c}}$", zorder=3)
    ax_b.bar(xc + 0.5 * bw_b, rot_vals, bw_b, yerr=rot_sd, capsize=0.9, error_kw=ek, color=C_TEAL, edgecolor=C_FRAME, lw=0.38, label="Rotated", zorder=3)
    ax_b.bar(xc + 1.5 * bw_b, rem_vals, bw_b, yerr=rem_sd, capsize=0.9, error_kw=ek, color=C_NAVY, edgecolor=C_FRAME, lw=0.38, label=r"Remove $U_{\mathrm{c}}$", zorder=3)
    ax_b.text(1.0, 110.5, "Formal symbols", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_NAVY)
    ax_b.text(4.0, 110.5, "Natural language", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_TEAL_D)
    ax_b.text(
        1.0, 96.5, "Full rot. Phi-4-14B (.70): 5.2→90.1%", ha="center", va="center",
        fontsize=4.9, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=T_MINT, edgecolor=C_SKY_L, lw=0.50), zorder=5,
    )
    ax_b.text(
        4.0, 96.5, "Full rot. Qwen2.5 ZH (.23): 67.6→2.5%", ha="center", va="center",
        fontsize=4.9, fontweight="bold", color=C_TEAL_D,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=T_MIST, edgecolor=C_TEAL_L, lw=0.50), zorder=5,
    )
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(cats, fontsize=5.35, linespacing=1.06)
    ax_b.set_xlim(-0.58, 5.58)
    ax_b.set_ylim(0, 118)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.22), ncol=4, fontsize=5.35, handlelength=0.72, handletextpad=0.18, columnspacing=0.30)
    pos_b = ax_b.get_position()
    fig.text(pos_b.x0 + pos_b.width * 0.50, 0.050, "(b) Opposing Domain Effects (6 Tasks)", ha="center", va="top", fontsize=7.5, family="serif", fontweight="bold", color=C_INK)

    ax_c = fig.add_subplot(gs[0, 2])
    _frame_axis(ax_c, "y")
    cos_keys = ["0.071", "0.14", "0.25", "0.40", "0.70", "0.85", "0.95"]
    num_lv, wrd_lv = phase["llama31_numbers_fb"]["levels"], phase["llama31_words_fb"]["levels"]
    x_num = [num_lv[k]["blend_audit"]["mean_actual_cos"] for k in cos_keys]
    y_num = [num_lv[k]["conditions"]["remove_U_const"]["diff_vs_nat_pp"] for k in cos_keys]
    sd_num = [num_lv[k]["conditions"]["remove_U_const"]["std_acc_pct"] for k in cos_keys]
    r_num = [num_lv[k]["conditions"]["remove_U_rand_k"]["diff_vs_nat_pp"] for k in cos_keys]
    x_wrd = [wrd_lv[k]["blend_audit"]["mean_actual_cos"] for k in cos_keys]
    y_wrd = [wrd_lv[k]["conditions"]["remove_U_const"]["diff_vs_nat_pp"] for k in cos_keys]
    sd_wrd = [wrd_lv[k]["conditions"]["remove_U_const"]["std_acc_pct"] for k in cos_keys]
    r_wrd = [wrd_lv[k]["conditions"]["remove_U_rand_k"]["diff_vs_nat_pp"] for k in cos_keys]

    ax_c.axhspan(-34, 0, color="#EEF3F6", alpha=0.85, zorder=0)
    ax_c.axvspan(0.05, 0.27, color="#F3EAE4", alpha=0.38, zorder=0)
    ax_c.axhline(0, color="#5C6F82", lw=0.85, ls="--", zorder=1)
    ax_c.plot(x_num, r_num, color="#9AAAB8", lw=0.90, ls=":", marker=".", ms=2.4, label=r"Random($k$)", zorder=2)
    ax_c.plot(x_wrd, r_wrd, color="#9AAAB8", lw=0.90, ls=":", marker=".", ms=2.4, zorder=2)
    ax_c.errorbar(x_num, y_num, yerr=sd_num, color=C_NAVY, lw=1.60, marker="o", ms=3.5, mfc=C_NAVY, mec="white", mew=0.45, elinewidth=0.72, capsize=1.4, label="Numbers", zorder=4)
    ax_c.errorbar(x_wrd, y_wrd, yerr=sd_wrd, color=C_TEAL_D, lw=1.60, marker="s", ms=3.4, mfc=C_TEAL_D, mec="white", mew=0.45, elinewidth=0.72, capsize=1.4, label="Words", zorder=4)
    ax_c.annotate(f"+{y_num[2]:.1f}", (x_num[2], y_num[2]), xytext=(-5, 7.5), textcoords="offset points", ha="center", fontsize=5.7, fontweight="bold", color=C_NAVY)
    ax_c.annotate(f"{y_wrd[2]:.1f}", (x_wrd[2], y_wrd[2]), xytext=(4.5, -8.5), textcoords="offset points", ha="left", fontsize=5.7, fontweight="bold", color=C_TEAL_D)
    ax_c.annotate(f"{y_wrd[0]:.1f}", (x_wrd[0], y_wrd[0]), xytext=(1.5, -9.5), textcoords="offset points", ha="left", fontsize=5.5, fontweight="bold", color=C_TEAL_D)
    ax_c.annotate(f"+{y_wrd[3]:.1f}", (x_wrd[3], y_wrd[3]), xytext=(4, -12.0), textcoords="offset points", ha="left", fontsize=5.8, fontweight="bold", color=C_TEAL_D)
    ax_c.annotate(f"+{y_num[4]:.1f}", (x_num[4], y_num[4]), xytext=(0, 5.5), textcoords="offset points", ha="center", fontsize=6.0, fontweight="bold", color=C_NAVY)
    ax_c.text(0.16, 48.0, "Opposite\nsigns", ha="center", va="center", fontsize=5.2, style="italic", color="#8A5A44")
    ax_c.text(0.98, -18.5, "Piece alignment helps", ha="right", va="center", fontsize=5.2, style="italic", color=C_SLATE_D)
    ax_c.text(0.05, 84.5, "Piece alignment hurts", ha="left", va="center", fontsize=5.2, style="italic", color=C_NAVY)
    ax_c.set_xlim(0.02, 1.00)
    ax_c.set_ylim(-33, 95)
    ax_c.set_xticks([0.071, 0.25, 0.40, 0.70, 0.95])
    ax_c.set_xticklabels(["0.07", "0.25", "0.40", "0.70", "0.95"], fontsize=5.9)
    ax_c.set_yticks([-20, 0, 20, 40, 60, 80])
    ax_c.set_xlabel("Matched cosine to exact", fontsize=6.6, labelpad=1.0)
    ax_c.set_ylabel(r"$\Delta$ Accuracy (Remove $U_{\mathrm{c}}$ $-$ Raw, pp)", fontsize=6.2, labelpad=1.5)
    ax_c.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.22), ncol=3, fontsize=5.55, handlelength=1.0, handletextpad=0.22, columnspacing=0.38)
    pos_c = ax_c.get_position()
    fig.text(pos_c.x0 + pos_c.width * 0.50, 0.050, "(c) Cosine Sign Reversal (Llama-3.1)", ha="center", va="top", fontsize=7.5, family="serif", fontweight="bold", color=C_INK)

    out_pdf = out_dir / "fig3_real_transplant.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[Fig 3] Saved -> {out_pdf}")


def make_fig4_cpt_warmstart(out_dir: Path) -> None:
    _set_serif_rc()
    cpt_scale = json.loads((RESULTS_DIR / "industrial_cpt_scaling_results.json").read_text(encoding="utf-8"))
    hp = json.loads((RESULTS_DIR / "opendomain_micro_cpt_and_mediation_results.json").read_text(encoding="utf-8"))["hotpot500_micro_cpt"]
    ar = json.loads((RESULTS_DIR / "python_mediation_arabic_cpt_and_mistral_zett_results.json").read_text(encoding="utf-8"))["arabic_micro_cpt"]
    web25 = cpt_scale["web_vs_math_25m_scaling"]["industrial_web95_25m"]
    mth25 = cpt_scale["web_vs_math_25m_scaling"]["math_heavy_25m"]

    fig = plt.figure(figsize=(FIG_W, 2.30), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.88], left=0.072, right=0.988, top=0.790, bottom=0.250, wspace=0.21)
    gs_b = gs[0, 1].subgridspec(1, 2, wspace=0.08)

    ax_a = fig.add_subplot(gs[0, 0])
    _frame_axis(ax_a, "y")
    ck_a = ["0", "500000", "1000000", "2000000"]
    ix_a = np.arange(len(ck_a), dtype=float)
    hp_full = [hp["full_param_micro_cpt"]["checkpoints"][k]["both_split"]["em_pct"] for k in ck_a]
    hp_peft = [hp["peft_embed_wu_top2"]["checkpoints"][k]["both_split"]["em_pct"] for k in ck_a]
    ar_full = [ar["full_param_micro_cpt"]["checkpoints"][k]["both_split"]["char_f1_pct"] for k in ["0", "500000", "1000000"]]
    hp_nat, ar_nat = hp["native_baseline"]["em_pct"], ar["native_baseline"]["char_f1_pct"]

    ax_a.axhline(ar_nat, color=C_TEAL_D, ls=":", lw=0.85, alpha=0.75, zorder=2)
    ax_a.axhline(hp_nat, color=C_NAVY, ls=":", lw=0.85, alpha=0.65, zorder=2)
    ax_a.axhline(43.0, color=C_SLATE_M, ls="--", lw=0.80, alpha=0.80, zorder=2)
    ax_a.text(3.52, ar_nat + 0.9, f"Native {ar_nat:.1f}", ha="right", va="bottom", fontsize=6.3, color=C_TEAL_D)
    ax_a.text(3.52, hp_nat + 0.9, f"Native {hp_nat:.1f}", ha="right", va="bottom", fontsize=6.3, color=C_NAVY)
    ax_a.text(3.52, 41.6, "3k retained (43.0)", ha="right", va="top", fontsize=6.3, color=C_SUB)
    ax_a.plot(ix_a[:3], ar_full, marker="D", ms=4.2, mfc=C_TEAL, mec=C_FRAME, mew=0.45, lw=1.60, color=C_TEAL, label="Arabic (Char F1)", zorder=5)
    ax_a.plot(ix_a, hp_full, marker="o", ms=4.3, mfc=C_NAVY, mec=C_FRAME, mew=0.45, lw=1.60, color=C_NAVY, label="HotpotQA Full", zorder=5)
    ax_a.plot(ix_a, hp_peft, marker="s", ms=4.0, mfc="white", mec=C_SKY_L, mew=1.00, lw=1.35, ls="--", color=C_SKY_L, label="HotpotQA Partial", zorder=4)
    ax_a.text(2.12, ar_full[-1], f"{ar_full[-1]:.1f}", ha="left", va="center", fontsize=6.5, fontweight="bold", color=C_TEAL_D)
    ax_a.text(3.12, hp_full[-1] + 0.1, f"{hp_full[-1]:.1f}", ha="left", va="center", fontsize=6.5, fontweight="bold", color=C_NAVY)
    ax_a.text(3.12, hp_peft[-1] - 0.3, f"{hp_peft[-1]:.1f}", ha="left", va="center", fontsize=6.4, fontweight="bold", color=C_MID)
    ax_a.set_title("Brief Prose Training (Llama-3.1-8B)", fontsize=7.4, fontweight="bold", color=C_INK, pad=4.0)
    ax_a.set_xticks(ix_a)
    ax_a.set_xticklabels(["0M", "0.5M", "1M", "2M"], fontsize=7.0)
    ax_a.set_xlim(-0.22, 3.60)
    ax_a.set_ylim(36, 78.5)
    ax_a.set_yticks([40, 50, 60, 70])
    ax_a.set_xlabel("Brief prose tokens", fontsize=7.6, labelpad=3.0)
    ax_a.set_ylabel("Joint-split score (%)", fontsize=7.8, labelpad=2.5)
    pos_a = ax_a.get_position()
    a_mid = pos_a.x0 + pos_a.width * 0.50
    h_a, l_a = ax_a.get_legend_handles_labels()
    fig.legend(h_a, l_a, frameon=False, loc="upper center", bbox_to_anchor=(a_mid + 0.012, 0.985), ncol=3, fontsize=5.55, handlelength=0.95, handletextpad=0.24, columnspacing=0.68)
    fig.text(a_mid, 0.056, "(a) Brief Prose Training on QA", ha="center", va="top", fontsize=8.0, family="serif", fontweight="bold", color=C_INK)

    ck_b = ["0", "2000000", "5000000", "10000000", "25000000"]
    ix_b = np.arange(len(ck_b), dtype=float)
    w_proj = np.array([web25["proj_digit"]["checkpoints"][k]["acc_pct"] for k in ck_b])
    w_raw = np.array([web25["raw_omp16"]["checkpoints"][k]["acc_pct"] for k in ck_b])
    m_proj = np.array([mth25["proj_digit"]["checkpoints"][k]["acc_pct"] for k in ck_b])
    m_raw = np.array([mth25["raw_omp16"]["checkpoints"][k]["acc_pct"] for k in ck_b])

    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)
    _frame_axis(ax_b1, "y")
    _frame_axis(ax_b2, "y")

    def _plot_pair(ax, proj, raw, title):
        ax.fill_between(ix_b, raw, proj, where=(proj >= raw), interpolate=True, color=C_SKY, alpha=0.42, zorder=1)
        ax.plot(ix_b, proj, marker="o", ms=4.3, mfc=C_NAVY, mec=C_FRAME, mew=0.45, lw=1.65, color=C_NAVY, zorder=5)
        ax.plot(ix_b, raw, marker="s", ms=4.0, mfc="white", mec=C_TEAL, mew=1.05, lw=1.45, ls="--", color=C_TEAL, zorder=4)
        ax.set_title(title, fontsize=7.4, fontweight="bold", color=C_INK, pad=4.0)
        ax.set_xticks(ix_b)
        ax.set_xticklabels(["0M", "2M", "5M", "10M", "25M"], fontsize=6.9)
        ax.set_xlim(-0.34, 4.36)

    _plot_pair(ax_b1, w_proj, w_raw, "95%-Web Stream")
    _plot_pair(ax_b2, m_proj, m_raw, "Math-Heavy Stream")
    ax_b1.text(0.0, w_proj[0] + 2.2, f"{w_proj[0]:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_NAVY)
    ax_b1.text(0.20, w_raw[0] - 0.2, f"{w_raw[0]:.1f}", ha="left", va="center", fontsize=6.5, fontweight="bold", color=C_TEAL_D)
    ax_b1.text(2.85, w_proj[3] + 1.8, f"{w_proj[3]:.1f}", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=C_NAVY)
    ax_b1.text(4.0, w_raw[4] - 2.6, f"{w_raw[4]:.1f}", ha="center", va="top", fontsize=6.5, fontweight="bold", color=C_TEAL_D)
    ax_b1.plot([3.0, 4.0], [w_proj[3], w_proj[3]], color=C_NAVY, lw=0.70, ls=":", alpha=0.70, zorder=2)
    ax_b1.annotate("", xy=(3.0, 52.8), xytext=(4.0, 52.8), arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=0.85), zorder=6)
    ax_b1.text(3.48, 54.4, "10M ≈ 25M", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_NAVY)
    ax_b2.text(2.0, m_proj[2] + 2.2, f"{m_proj[2]:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_NAVY)
    ax_b2.text(4.0, m_proj[-1] + 2.2, f"{m_proj[-1]:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_NAVY)
    ax_b2.text(4.0, m_raw[-1] - 2.8, f"{m_raw[-1]:.1f}", ha="center", va="top", fontsize=6.5, fontweight="bold", color=C_TEAL_D)
    ax_b1.set_ylim(2, 62)
    ax_b1.set_yticks([10, 20, 30, 40, 50, 60])
    ax_b1.set_ylabel("GSM8K accuracy (%)", fontsize=7.8, labelpad=2.5)
    ax_b2.tick_params(axis="y", labelleft=False)

    pos_b1, pos_b2 = ax_b1.get_position(), ax_b2.get_position()
    b_mid = 0.5 * (pos_b1.x0 + pos_b2.x1)
    leg_b = [
        plt.Line2D([0], [0], marker="o", ms=4.3, mfc=C_NAVY, mec=C_FRAME, mew=0.45, lw=1.65, color=C_NAVY, label="ProjDigit"),
        plt.Line2D([0], [0], marker="s", ms=4.0, mfc="white", mec=C_TEAL, mew=1.05, lw=1.45, ls="--", color=C_TEAL, label="Raw OMP-16"),
    ]
    fig.legend(handles=leg_b, frameon=False, loc="upper center", bbox_to_anchor=(b_mid, 0.985), ncol=2, fontsize=6.8, handlelength=1.7, columnspacing=1.1)
    fig.text(b_mid, 0.125, r"Training tokens (Llama-3.2-3B, untied native $W_U$)", ha="center", va="top", fontsize=7.6, color=C_INK)
    fig.text(b_mid, 0.056, "(b) 25M Math Training: ProjDigit vs. Raw OMP-16", ha="center", va="top", fontsize=8.0, family="serif", fontweight="bold", color=C_INK)

    out_pdf = out_dir / "fig4_cpt_warmstart.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[Fig 4] Saved -> {out_pdf}")


def make_fig5_patching_and_kl(out_dir: Path) -> None:
    _set_serif_rc()
    f5 = json.loads((RESULTS_DIR / "figure_summary_data.json").read_text(encoding="utf-8"))["fig5_patching_and_kl"]

    fig = plt.figure(figsize=(FIG_W, 2.25), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.00], left=0.072, right=0.985, top=0.79, bottom=0.26, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    _frame_axis(ax, "y")
    xb = np.arange(len(f5["labels"]))
    ax.axvspan(3.5, 5.3, facecolor=T_MIST, alpha=0.65, edgecolor="none", zorder=0)
    ax.text(4.52, 66.0, "OLMo-2 copies\nsource digit", ha="center", va="center", fontsize=6.1, color=C_TEAL, style="italic", linespacing=1.10, bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.78), zorder=5)
    ax.plot(np.arange(4), f5["llama31_nec_pd_pct"], marker="o", ms=4.4, mfc=C_NAVY, mec=C_FRAME, mew=0.5, lw=1.25, color=C_NAVY, label=r"Llama-3.1 stalled$\rightarrow$intact", zorder=4)
    ax.plot(xb, f5["olmo_nec_pd_pct"], marker="s", ms=4.2, mfc=C_SKY, mec=C_FRAME, mew=0.5, lw=1.25, color=C_MID, label=r"OLMo-2 stalled$\rightarrow$intact", zorder=4)
    ax.plot(xb, f5["olmo_suff_donor_copy_pct"], marker="D", ms=4.1, mfc=C_TEAL, mec=C_FRAME, mew=0.5, lw=1.15, ls="--", color=C_TEAL, label="OLMo-2 source copy", zorder=3)
    ax.set_xticks(xb)
    ax.set_xticklabels(f5["labels"], fontsize=6.6)
    ax.set_xlim(-0.3, 5.3)
    ax.set_ylim(-5, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Digit mass / copy rate (%)", fontsize=7.5)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 1.30), ncol=2, fontsize=6.1, handlelength=1.1, columnspacing=0.45)
    ax.text(0.50, -0.35, "(a) Model-Specific Late MLP Patching", transform=ax.transAxes, ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_INK)

    ax = fig.add_subplot(gs[0, 1])
    _frame_axis(ax, "both")
    xs_o1 = np.array([max(2e-3, p["kl"]) for p in f5["qwen25_fit_llama31"]])
    ys_o1 = np.array([p["loss_pp"] for p in f5["qwen25_fit_llama31"]])
    sl_l3, ic_l3 = np.polyfit(np.log10(xs_o1), ys_o1, 1)
    xs_o2 = np.array([max(2e-3, p["kl"]) for p in f5["qwen25_fit_olmo2"]])
    ys_o2 = np.array([p["loss_pp"] for p in f5["qwen25_fit_olmo2"]])
    sl_ol, ic_ol = np.polyfit(np.log10(xs_o2), ys_o2, 1)

    xs_n3 = np.array([max(2e-3, p["kl"]) for p in f5["nemo_transfer_llama31"]])
    ys_n3 = np.array([p["loss_pp"] for p in f5["nemo_transfer_llama31"]])
    xs_no = np.array([max(2e-3, p["kl"]) for p in f5["nemo_transfer_olmo2"]])
    ys_no = np.array([p["loss_pp"] for p in f5["nemo_transfer_olmo2"]])

    x_grid = np.logspace(-2.6, 0.12, 120)
    ax.plot(x_grid, np.clip(sl_l3 * np.log10(x_grid) + ic_l3, 0.0, 100.0), ls="--", lw=1.10, color=C_NAVY, label="Llama-3.1 (Qwen2.5 fit)", zorder=3)
    ax.plot(x_grid, np.clip(sl_ol * np.log10(x_grid) + ic_ol, 0.0, 100.0), ls=":", lw=1.25, color=C_MID, label="OLMo-2 (Qwen2.5 fit)", zorder=3)
    ax.scatter(xs_n3, ys_n3, marker="o", s=26, facecolors=C_NAVY, edgecolors=C_FRAME, lw=0.55, zorder=5, label=r"Llama-3.1$\rightarrow$Nemo")
    ax.scatter(xs_no, ys_no, marker="^", s=30, facecolors=C_SKY, edgecolors=C_FRAME, lw=0.55, zorder=6, label=r"OLMo-2$\rightarrow$Nemo")
    ax.text(0.0038, 65.0, rf"Llama-3.1: $R^2_{{\mathrm{{pred}}}}{{=}}{f5['r2_pred_llama31']:.2f}$", fontsize=6.8, color=C_NAVY)
    ax.text(0.11, 11.0, rf"OLMo-2: $R^2_{{\mathrm{{pred}}}}{{=}}{f5['r2_pred_olmo2']:.2f}$", fontsize=6.8, color=C_MID)
    ax.set_xscale("log")
    ax.set_xlim(2.5e-3, 1.45)
    ax.set_ylim(-4, 80)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Next-token KL (40 reference traces)", fontsize=7.6)
    ax.set_ylabel("Held-out accuracy loss (pp)", fontsize=7.6)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 1.30), ncol=2, fontsize=6.1, handlelength=1.1, columnspacing=0.45)
    ax.text(0.50, -0.35, "(b) Zero-Refit KL Transfer Across Donors", transform=ax.transAxes, ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_INK)

    out_pdf = out_dir / "fig5_patching_and_kl.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[Fig 5] Saved -> {out_pdf}")


def make_fig6_depth_damping_and_kl(out_dir: Path) -> None:
    _set_serif_rc()
    summary = json.loads((RESULTS_DIR / "figure_summary_data.json").read_text(encoding="utf-8"))
    f6 = summary["fig6_depth_damping"]
    f5 = summary["fig5_patching_and_kl"]

    fig = plt.figure(figsize=(FIG_W, 2.25), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.00], left=0.072, right=0.985, top=0.755, bottom=0.26, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    _frame_axis(ax, "y")
    l3, ol = f6["llama31_cos070"], f6["olmo2_cos070"]
    xs = np.arange(len(l3["isotropic"]))
    ax.fill_between(xs, l3["isotropic"], l3["structured"], color=T_MIST, alpha=0.55, zorder=1)
    ax.plot(xs, l3["isotropic"], lw=1.30, color=C_NAVY, ls="-", label="Llama-3.1 Random", zorder=3)
    ax.plot(xs, l3["shared_rot"], lw=1.15, color=C_SKY_L, ls=":", label="Llama-3.1 Rotated", zorder=4)
    ax.plot(xs, l3["structured"], lw=1.35, color=C_TEAL, ls="-", label="Llama-3.1 Piece-Aligned", zorder=5)
    ax.plot(xs, ol["isotropic"], lw=1.10, color=C_MID, ls="--", label="OLMo-2 Random", zorder=3)
    ax.plot(xs, ol["structured"], lw=1.15, color=C_TEAL_L, ls="--", label="OLMo-2 Piece-Aligned", zorder=4)
    ax.annotate("Random / rotated damped\n55–65× (Llama-3.1)", xy=(25.5, l3["isotropic"][25]), xytext=(13.5, 0.044),
                fontsize=5.5, color=C_NAVY, style="italic", linespacing=1.05, va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.88),
                arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=0.65, mutation_scale=5.8, connectionstyle="arc3,rad=-0.08"))
    ax.annotate("Piece-aligned 14.6× (Llama-3.1)\n& 10.7× (OLMo-2) at Layer 32", xy=(31.5, l3["structured"][-1]), xytext=(10.2, 0.250),
                fontsize=5.7, color=C_TEAL, style="italic", linespacing=1.08,
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=0.65, mutation_scale=6.0, connectionstyle="arc3,rad=-0.12"))
    ax.set_xlim(0, len(xs))
    ax.set_xticks([0, 8, 16, 24, 32])
    ax.set_ylim(0, max(max(l3["structured"]), max(ol["structured"])) * 1.12)
    ax.set_xlabel("Transformer layer", fontsize=7.6)
    ax.set_ylabel("Hidden cosine distance", fontsize=7.8)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.05, 1.40), ncol=2, fontsize=5.65, handlelength=1.0, columnspacing=0.45)
    ax.text(0.50, -0.35, "(a) Matched Layerwise Persistence (cos = 0.70)", transform=ax.transAxes, ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_INK)

    ax = fig.add_subplot(gs[0, 1])
    _frame_axis(ax, "both")
    ax.axvspan(1.5e-3, 3.0e-2, facecolor=T_MINT, alpha=0.50, edgecolor="none", zorder=0)
    ax.text(2.1e-3, 16.5, "Low drift\n(random / orth.)", ha="left", va="bottom", fontsize=5.9, color=C_SKY_L, style="italic", linespacing=1.08)
    for pts, col, fc_alt in [(f5["qwen25_fit_llama31"], C_NAVY, C_NAVY), (f5["qwen25_fit_olmo2"], C_MID, C_SKY)]:
        for p in pts:
            kl = max(1.5e-3, p["kl"])
            if p["group"] == "iso":
                mk, fc, ec = "o", fc_alt, C_FRAME
            elif p["group"] == "in_subspace":
                mk, fc, ec = "D", C_TEAL, C_FRAME
            else:
                mk, fc, ec = "s", "none", col
            ax.scatter([kl], [p["loss_pp"]], marker=mk, s=26, facecolors=fc, edgecolors=ec, lw=0.65 if fc != "none" else 0.95, zorder=4)
    leg_b = [
        plt.Line2D([0], [0], marker="o", color="w", mfc=C_NAVY, mec=C_FRAME, mew=0.5, ms=4.3, label="Llama-3.1 Random/Orth."),
        plt.Line2D([0], [0], marker="o", color="w", mfc=C_SKY, mec=C_FRAME, mew=0.5, ms=4.3, label="OLMo-2 Random/Orth."),
        plt.Line2D([0], [0], marker="D", color="w", mfc=C_TEAL, mec=C_FRAME, mew=0.5, ms=4.1, label="In-Subspace"),
        plt.Line2D([0], [0], marker="s", color="w", mfc="none", mec=C_NAVY, mew=0.95, ms=4.3, label="Piece-Aligned"),
    ]
    ax.text(2.1e-3, 68.0, r"Llama-3.1: $\rho{=}0.91,\ R^2{=}0.92$", fontsize=6.5, color=C_NAVY)
    ax.text(2.1e-3, 57.5, r"OLMo-2: $\rho{=}0.96,\ R^2{=}0.86$", fontsize=6.5, color=C_MID)
    ax.text(2.1e-3, 47.0, r"Cosine: $R^2{\leq}0.04$ (not sig.)", fontsize=6.3, color=C_SUB, style="italic")
    ax.set_xscale("log")
    ax.set_xlim(1.5e-3, 1.35)
    ax.set_ylim(-5, 78)
    ax.set_xlabel("Next-token KL (items 1–40)", fontsize=7.6)
    ax.set_ylabel("Held-out accuracy loss (pp)", fontsize=7.6)
    ax.legend(handles=leg_b, frameon=False, loc="upper left", bbox_to_anchor=(-0.05, 1.30), ncol=2, fontsize=5.9, handlelength=0.9, columnspacing=0.45)
    ax.text(0.50, -0.35, "(b) Disjoint 40/210 KL Prediction", transform=ax.transAxes, ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_INK)

    out_pdf = out_dir / "fig6_depth_damping_and_kl.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[Fig 6] Saved -> {out_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate vector PDF figures (Figures 2-6) from aggregated result JSONs.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures", help="Directory for rendered PDF figures.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    make_fig2_causal_localization(args.output_dir)
    make_fig3_real_transplant(args.output_dir)
    make_fig4_cpt_warmstart(args.output_dir)
    make_fig5_patching_and_kl(args.output_dir)
    make_fig6_depth_damping_and_kl(args.output_dir)


if __name__ == "__main__":
    main()
