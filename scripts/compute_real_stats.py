#!/usr/bin/env python3
"""
Compute exact two-sided McNemar tests (discordant W-L counts + binomial p-value),
10,000-draw paired bootstrap 95% CIs, task-stratified paired bootstrap 95% CIs
for multi-task macro-averages, paired multi-seed deltas (Pure-Distill, Hybrid+CE,
and Coarser-Merge), and Astra C1 split-prefix continuation probe contrasts directly
from synced per-item `hits` arrays. Zero hardcoded counts or p-values.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT_RES = Path(__file__).resolve().parents[1] / "results" / "loop_align"
RES_DIR = ROOT_RES / "v2_acl"
V3_DIR = ROOT_RES / "v3_oral_full"


def raw_acc(d: dict, fallback_key: str = "acc_pct") -> float | None:
    """Compute exact unrounded percentage from `hits` when present for round-once consistency."""
    if not isinstance(d, dict):
        return None
    h = d.get("hits")
    if isinstance(h, list) and len(h) > 0:
        return 100.0 * float(sum(h)) / float(len(h))
    val = d.get(fallback_key)
    return float(val) if val is not None else None


def paired_stats(hits_a: list[int], hits_b: list[int], seed: int = 2027) -> dict:
    a = np.asarray(hits_a, dtype=np.int64)
    b = np.asarray(hits_b, dtype=np.int64)
    assert len(a) == len(b) and len(a) > 0, f"Length mismatch: {len(a)} vs {len(b)}"
    n = len(a)
    w = int(np.sum((a == 1) & (b == 0)))
    l = int(np.sum((a == 0) & (b == 1)))
    p = float(binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
    acc_a = 100.0 * float(a.mean())
    acc_b = 100.0 * float(b.mean())
    diff = acc_a - acc_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    diffs = 100.0 * (a[idx].mean(axis=1) - b[idx].mean(axis=1))
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "n": n, "acc_a": acc_a, "acc_b": acc_b, "diff": diff,
        "w": w, "l": l, "p": p, "ci_lo": ci_lo, "ci_hi": ci_hi,
    }


def macro_avg_bootstrap(task_pairs: list[tuple[list[int], list[int]]], seed: int = 2027) -> dict:
    """Task-stratified 10,000-draw paired bootstrap 95% CI on unweighted multi-task macro-average.
    Measures test-item sampling uncertainty conditional on fixed checkpoints.
    """
    rng = np.random.default_rng(seed)
    k = len(task_pairs)
    acc_a_list, acc_b_list = [], []
    tot_n = 0
    boot_diffs = np.zeros(10000, dtype=np.float64)
    for ha, hb in task_pairs:
        a = np.asarray(ha, dtype=np.float64)
        b = np.asarray(hb, dtype=np.float64)
        assert len(a) == len(b) and len(a) > 0
        n = len(a)
        tot_n += n
        acc_a_list.append(100.0 * float(a.mean()))
        acc_b_list.append(100.0 * float(b.mean()))
        idx = rng.integers(0, n, size=(10000, n))
        boot_diffs += (100.0 * (a[idx].mean(axis=1) - b[idx].mean(axis=1))) / k
    acc_a = sum(acc_a_list) / k
    acc_b = sum(acc_b_list) / k
    diff = acc_a - acc_b
    ci_lo, ci_hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
    p_lo = (1.0 + float(np.sum(boot_diffs <= 0.0))) / 10001.0
    p_hi = (1.0 + float(np.sum(boot_diffs >= 0.0))) / 10001.0
    p_boot = min(1.0, 2.0 * min(p_lo, p_hi))
    return {
        "n": tot_n, "n_tasks": k, "acc_a": acc_a, "acc_b": acc_b,
        "diff": diff, "ci_lo": ci_lo, "ci_hi": ci_hi, "p_boot": p_boot,
    }


def cluster_bootstrap(
    hits_a: list[int],
    hits_b: list[int],
    cluster_ids: list[int],
    seed: int = 2027,
    n_boot: int = 10000,
) -> dict:
    """Problem-level cluster bootstrap 95% CI & two-sided p_boot for multi-state probes."""
    a = np.asarray(hits_a, dtype=np.float64)
    b = np.asarray(hits_b, dtype=np.float64)
    assert len(a) == len(b) == len(cluster_ids) and len(a) > 0
    uniq = sorted(set(cluster_ids))
    idx_map = {c: [i for i, cid in enumerate(cluster_ids) if cid == c] for c in uniq}
    c_sa = np.array([a[idx_map[c]].sum() for c in uniq], dtype=np.float64)
    c_sb = np.array([b[idx_map[c]].sum() for c in uniq], dtype=np.float64)
    c_n = np.array([len(idx_map[c]) for c in uniq], dtype=np.float64)
    tot_n = float(c_n.sum())
    acc_a = 100.0 * float(c_sa.sum()) / tot_n
    acc_b = 100.0 * float(c_sb.sum()) / tot_n
    diff = acc_a - acc_b
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    b_diffs = 100.0 * (c_sa[draws].sum(axis=1) - c_sb[draws].sum(axis=1)) / c_n[draws].sum(axis=1)
    ci_lo, ci_hi = float(np.percentile(b_diffs, 2.5)), float(np.percentile(b_diffs, 97.5))
    p_lo = (1.0 + float(np.sum(b_diffs <= 0.0))) / float(n_boot + 1)
    p_hi = (1.0 + float(np.sum(b_diffs >= 0.0))) / float(n_boot + 1)
    p_boot = min(1.0, 2.0 * min(p_lo, p_hi))
    return {
        "n": int(tot_n), "n_clusters": len(uniq), "acc_a": acc_a, "acc_b": acc_b,
        "diff": diff, "ci_lo": ci_lo, "ci_hi": ci_hi, "p_boot": p_boot,
    }


def fmt_p(p: float) -> str:
    if p < 1e-12:
        return r"{<}10^{-12}"
    if p < 1e-3:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return rf"{mant:.1f}{{\times}}10^{{{exp}}}"
    return f"{p:.4f}"


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _load_all_sources() -> dict:
    finer = _load(V3_DIR / "full_t2_finer_llama31.json")
    coarser = _load(V3_DIR / "full_t2_coarser_qwen25.json")
    coarser_ex = _load(V3_DIR / "full_t2_coarser_extra.json")
    c_merged = dict(coarser.get("coarser_two_stage", {}))
    c_merged.update(coarser_ex.get("coarser_two_stage", {}))
    z31c_full = _load(V3_DIR / "full_t3_z31c.json")
    z31c_ready = all(
        k in z31c_full.get("z31c_two_stage", {})
        for k in ("two_stage", "unfrozen_cpt", "focus_cpt", "tokalign")
    )
    z31c = z31c_full if z31c_ready else _load(RES_DIR / "t1a_z31c_unified.json")

    exp_b_merged: dict = {}
    for fn in ("exp_b_m1_sync.json", "exp_b_m2_hybrid.json", "exp_b_finer_factorial.json"):
        d = _load(V3_DIR / fn)
        exp_b_merged.update(d.get("finer_split_v2", {}))

    return {
        "finer": finer,
        "c_merged": c_merged,
        "z31c": z31c,
        "z31c_ready": z31c_ready,
        "ablate": _load(V3_DIR / "full_ablations_layers_lr.json"),
        "scale_f": _load(V3_DIR / "full_scaling_finer.json"),
        "scale_c": _load(V3_DIR / "full_scaling_coarser.json"),
        "d1_multi": _load(V3_DIR / "full_multilingual_mixed_qwen25.json"),
        "exp_a": _load(V3_DIR / "exp_a_static_audit.json"),
        "exp_b": exp_b_merged,
        "exp_c1": _load(V3_DIR / "exp_c1_continuation_probe.json"),
        "exp_d": _load(V3_DIR / "exp_d_layer_swap.json"),
        "exp_p2a": _load(V3_DIR / "exp_p2a_prefix_ablation.json"),
        "exp_p2c1": _load(V3_DIR / "exp_p2c_tied_llama32.json"),
        "exp_p2c2": _load(V3_DIR / "exp_p2c_sp2bpe_mistral.json"),
        "oral_c1c2": _load(V3_DIR / "exp_oral_c1_c2_mechanisms.json"),
        "oral_c3": _load(V3_DIR / "exp_oral_c3_compute_matched_lora.json"),
        "p_v3": _load(ROOT_RES / "pilot01_z31c_v3_fast.json"),
        "p_v2": _load(ROOT_RES / "pilot01_z31c_v2.json"),
        "p_10m": _load(ROOT_RES / "pilot01_z31c_10m.json"),
        "t1b_sh": _load(RES_DIR / "t1b_coarser_final.json"),
        "t1b_proj": _load(RES_DIR / "t1b_coarser_qwen25_to_llama3.json"),
    }


def _extract_helpers(S: dict):
    def _get_finer_hits(arm: str, task: str):
        fa = S["finer"].get("finer_split_v2", {}).get(f"{arm}_prose", {})
        if not isinstance(fa, dict):
            return None
        return fa.get("post_stage2_gsm8k", {}).get("hits") if task == "gsm8k" else fa.get("post_stage2_extra", {}).get(task, {}).get("hits")

    def _get_coarser_hits(arm: str, task: str):
        ca = S["c_merged"].get(arm, {})
        if not isinstance(ca, dict):
            return None
        if "stage2_gsm8k" in ca and isinstance(ca["stage2_gsm8k"], dict):
            g, ex = ca.get("stage2_gsm8k", {}), ca.get("stage2_extra", {})
        else:
            g, ex = ca.get("gsm8k", {}), ca.get("extra", {})
        return g.get("hits") if task == "gsm8k" else ex.get(task, {}).get("hits")

    def _get_z31c_hits(arm: str, task: str):
        za = S["z31c"].get("z31c_two_stage", {}).get(arm, {})
        hist = za.get("history", []) if isinstance(za, dict) else []
        if not hist:
            return None
        last = hist[-1]
        return last.get("gsm8k", {}).get("hits") if task == "gsm8k" else last.get("extra", {}).get(task, {}).get("hits")

    def _get_ablate_hits(arm: str, task: str):
        fa = S["ablate"].get("finer_split_v2", {}).get(arm, {})
        if not isinstance(fa, dict):
            return None
        return fa.get("post_stage2_gsm8k", {}).get("hits") if task == "gsm8k" else fa.get("post_stage2_extra", {}).get(task, {}).get("hits")

    def _get_sf_hits(arm: str, task: str, milestone: str | None = None):
        fa = S["scale_f"].get("finer_split_v2", {}).get(arm, {})
        if not isinstance(fa, dict):
            return None
        if milestone is not None:
            ms = fa.get("milestones", {}).get(milestone, {})
            return ms.get("gsm8k", {}).get("hits") if task == "gsm8k" else ms.get("extra", {}).get(task, {}).get("hits")
        return fa.get("post_stage2_gsm8k", {}).get("hits") if task == "gsm8k" else fa.get("post_stage2_extra", {}).get(task, {}).get("hits")

    def _get_sc_hits(arm: str, task: str):
        ca = S["scale_c"].get("coarser_two_stage", {}).get(arm, {})
        if not isinstance(ca, dict):
            return None
        g = ca.get("stage2_gsm8k", ca.get("gsm8k", {}))
        ex = ca.get("stage2_extra", ca.get("extra", {}))
        return g.get("hits") if task == "gsm8k" else ex.get(task, {}).get("hits")

    def _get_d1_hits(arm: str, task: str):
        ca = S["d1_multi"].get("coarser_two_stage", {}).get(arm, {})
        if not isinstance(ca, dict):
            return None
        g = ca.get("stage2_gsm8k", ca.get("gsm8k", {}))
        ex = ca.get("stage2_extra", ca.get("extra", {}))
        return g.get("hits") if task == "gsm8k" else ex.get(task, {}).get("hits")

    def _get_expb_hits(arm: str, task: str):
        fa = S["exp_b"].get(arm, {})
        if not isinstance(fa, dict):
            return None
        return fa.get("post_stage2_gsm8k", {}).get("hits") if task == "gsm8k" else fa.get("post_stage2_extra", {}).get(task, {}).get("hits")

    return _get_finer_hits, _get_coarser_hits, _get_z31c_hits, _get_ablate_hits, _get_sf_hits, _get_sc_hits, _get_d1_hits, _get_expb_hits


def compute_all_contrasts() -> list[tuple[str, dict]]:
    S = _load_all_sources()
    _f, _c, _z, _a, _sf, _sc, _d1, _eb = _extract_helpers(S)
    out: list[tuple[str, dict]] = []

    s1_ord = S["p_v3"].get("z31c_break_wall", {}).get("full_tied", {}).get("history", [{}])[-1].get("gsm8k", {}).get("hits")
    s1_per = S["p_v2"].get("z31c_break_wall", {}).get("per_row_frozen", {}).get("history", [{}])[-1].get("gsm8k", {}).get("hits")
    s1_uno = S["p_v2"].get("z31c_break_wall", {}).get("unordered", {}).get("history", [{}])[-1].get("gsm8k", {}).get("hits")
    s1_unt = S["p_v2"].get("z31c_break_wall", {}).get("full", {}).get("history", [{}])[-1].get("gsm8k", {}).get("hits")
    s1_u3_ord = S["p_10m"].get("z31c_break_wall", {}).get("full_tied", {}).get("history", [{}])[-1].get("unseen_3dig", {}).get("hits")
    s1_u3_per = S["p_v2"].get("z31c_break_wall", {}).get("per_row_frozen", {}).get("history", [{}])[-1].get("unseen_3dig", {}).get("hits")
    s2_sh_kl = S["t1b_sh"].get("coarser_two_stage", {}).get("two_stage", {}).get("stage2_gsm8k", {}).get("hits")
    s2_pr_kl = S["t1b_proj"].get("coarser_two_stage", {}).get("two_stage", {}).get("stage2_gsm8k", {}).get("hits")

    pairs = [
        ("Finer-Split GSM8K: Pure-Distill vs.\\ Full-CPT", _f("pure_distill", "gsm8k"), _f("full_cpt", "gsm8k")),
        ("Finer-Split GSM8K: Pure-Distill vs.\\ Interface Hard-CE", _f("pure_distill", "gsm8k"), _f("ce", "gsm8k")),
        ("Finer-Split GSM8K: Pure-Distill vs.\\ TokAlign", _f("pure_distill", "gsm8k"), _f("tokalign", "gsm8k")),
        ("Finer-Split GSM8K: Pure-Distill vs.\\ ULD", _f("pure_distill", "gsm8k"), _f("uld", "gsm8k")),
        ("Finer-Split GSM8K: Hybrid+CE vs.\\ ULD", _eb("hybrid_ce_prose", "gsm8k"), _f("uld", "gsm8k")),
        ("Finer-Split HumanEval: Pure-Distill vs.\\ Full-CPT", _f("pure_distill", "humaneval"), _f("full_cpt", "humaneval")),
        ("Finer-Split HumanEval: Pure-Distill vs.\\ ULD", _f("pure_distill", "humaneval"), _f("uld", "humaneval")),
        ("Finer-Split HumanEval: Hybrid+CE vs.\\ ULD", _eb("hybrid_ce_prose", "humaneval"), _f("uld", "humaneval")),
        ("Finer-Split HumanEval: Pure-Distill vs.\\ Native", _f("pure_distill", "humaneval"), S["finer"].get("finer_native_extra", {}).get("humaneval", {}).get("hits")),
        ("Finer Factorial GSM8K: Pure-Distill vs.\\ Sync-Only", _f("pure_distill", "gsm8k"), _eb("sync_only_prose", "gsm8k")),
        ("Finer Factorial GSM8K: Pure-Distill vs.\\ Hybrid+CE", _f("pure_distill", "gsm8k"), _eb("hybrid_ce_prose", "gsm8k")),
        ("Finer Factorial HumanEval: Pure-Distill vs.\\ Hybrid+CE", _f("pure_distill", "humaneval"), _eb("hybrid_ce_prose", "humaneval")),
        ("Exp A Static GSM8K: OMP-16 Norm Cap vs.\\ Raw", S["exp_a"].get("omp16_static_normcap", {}).get("hits"), S["exp_a"].get("omp16_static_raw", {}).get("hits")),
        ("Exp A Static GSM8K: Ridge-64 Norm Cap vs.\\ Raw", S["exp_a"].get("ridge64_static_normcap", {}).get("hits"), S["exp_a"].get("ridge64_static_raw", {}).get("hits")),
        ("Exp D Swap GSM8K: Revert Middle L7--20 vs.\\ Full", S["exp_d"].get("swaps", {}).get("revert_middle_L7_20", {}).get("hits"), S["exp_d"].get("swaps", {}).get("trained_full", {}).get("hits")),
        ("Exp D Swap GSM8K: Revert Bottom L0--6 vs.\\ Full", S["exp_d"].get("swaps", {}).get("revert_bottom_L0_6", {}).get("hits"), S["exp_d"].get("swaps", {}).get("trained_full", {}).get("hits")),
        ("Exp D Swap GSM8K: Revert Num.\\ $E_{\\mathrm{in}}$ vs.\\ Full", S["exp_d"].get("swaps", {}).get("revert_num_ein_only", {}).get("hits"), S["exp_d"].get("swaps", {}).get("trained_full", {}).get("hits")),
        ("Finer Layers GSM8K: Top-2 vs.\\ Full-32", _f("pure_distill", "gsm8k"), _a("full32", "gsm8k")),
        ("Finer 10M HumanEval: Top-2 vs.\\ Full-32", _sf("loop_top2", "humaneval", "2440"), _sf("loop_full32", "humaneval")),
        ("Coarser-Merge GSM8K: \\method{} vs.\\ Full-Model CPT", _c("two_stage_s500_1100", "gsm8k"), _c("unfrozen_cpt", "gsm8k")),
        ("Coarser-Merge GSM8K: \\method{} vs.\\ TokAlign", _c("two_stage_s500_1100", "gsm8k"), _c("tokalign", "gsm8k")),
        ("Coarser-Merge GSM8K: \\method{} vs.\\ LoRA-CE", _c("two_stage_s500_1100", "gsm8k"), _c("lora_ce_fair", "gsm8k")),
        ("Coarser-Merge GSM8K: \\method{} vs.\\ ULD", _c("two_stage_s500_1100", "gsm8k"), _c("uld", "gsm8k")),
        ("Coarser 10M GSM8K: Dual-End vs.\\ FVT + Full-CPT", _sc("loop_dualend", "gsm8k"), _sc("fvt_cpt", "gsm8k")),
        ("Coarser 10M GSM8K: Dual-End vs.\\ TokAlign", _sc("loop_dualend", "gsm8k"), _sc("tokalign", "gsm8k")),
        ("Mixed TyDiQA-Ar: Joint vs.\\ Merge-Only", _d1("joint_mixed", "tydiqa_ar"), _d1("merge_only", "tydiqa_ar")),
        ("Zero-Oracle GSM8K: \\method{} vs.\\ TokenSurgeon + CPT", _z("two_stage", "gsm8k"), _z("omp_cpt", "gsm8k")),
        ("Zero-Oracle GSM8K: \\method{} vs.\\ FVT + CPT", _z("two_stage", "gsm8k"), _z("unfrozen_cpt", "gsm8k")),
        ("Zero-Oracle GSM8K: \\method{} vs.\\ TokAlign", _z("two_stage", "gsm8k"), _z("tokalign", "gsm8k")),
        ("Zero-Oracle MMLU: \\method{} vs.\\ TokenSurgeon + CPT", _z("two_stage", "mmlu"), _z("omp_cpt", "mmlu")),
        ("Zero-Oracle MMLU: \\method{} vs.\\ FVT + CPT", _z("two_stage", "mmlu"), _z("unfrozen_cpt", "mmlu")),
        ("Zero-Oracle S1 5M GSM8K: Order-Aware vs.\\ Per-Row", s1_ord, s1_per),
        ("Zero-Oracle S1 5M GSM8K: Order-Aware vs.\\ Unordered", s1_ord, s1_uno),
        ("Zero-Oracle S1 5M GSM8K: Order-Aware vs.\\ Untied", s1_ord, s1_unt),
        ("Zero-Oracle S1 10M Unseen: Order-Aware vs.\\ Per-Row", s1_u3_ord, s1_u3_per),
        ("Coarser S2 Support GSM8K: Shared-$V_{\\mathrm{sh}}$ vs.\\ Full Proj.", s2_sh_kl, s2_pr_kl),
    ]

    # P2-A controlled 0%-fallback soft posterior vs matched-position split hard-CE
    p2a_arms = S["exp_p2a"].get("arms", {})
    if "strict_soft_nofallback" in p2a_arms and "matched_split_hard_ce" in p2a_arms:
        def _p2a_h(arm: str, task: str):
            a = p2a_arms[arm]
            return a.get("post_stage2_gsm8k", {}).get("hits") if task == "gsm8k" else a.get("post_stage2_extra", {}).get(task, {}).get("hits")
        pairs.extend([
            ("P2-A Prefix Audit GSM8K: Soft 0\\% Fallback vs.\\ Matched Hard-CE", _p2a_h("strict_soft_nofallback", "gsm8k"), _p2a_h("matched_split_hard_ce", "gsm8k")),
            ("P2-A Prefix Audit HotpotQA: Soft 0\\% Fallback vs.\\ Matched Hard-CE", _p2a_h("strict_soft_nofallback", "hotpotqa"), _p2a_h("matched_split_hard_ce", "hotpotqa")),
            ("P2-A Prefix Audit MMLU: Soft 0\\% Fallback vs.\\ Matched Hard-CE", _p2a_h("strict_soft_nofallback", "mmlu"), _p2a_h("matched_split_hard_ce", "mmlu")),
            ("P2-A C1 3-Digit Greedy: Soft 0\\% Fallback vs.\\ Matched Hard-CE", p2a_arms["strict_soft_nofallback"].get("c1_probe", {}).get("arith_3digit", {}).get("greedy", {}).get("greedy_hits"), p2a_arms["matched_split_hard_ce"].get("c1_probe", {}).get("arith_3digit", {}).get("greedy", {}).get("greedy_hits")),
        ])

    # P2-C1 Tied-Embedding Llama-3.2-3B -> Qwen2.5 (automatically enabled once synced)
    p2c1_f = S["exp_p2c1"].get("finer_split_v2", {})
    def _p2c1_h(arm: str, task: str):
        e = p2c1_f.get(f"{arm}_prose", {})
        if not isinstance(e, dict):
            return None
        return e.get("post_stage2_gsm8k", {}).get("hits") if task == "gsm8k" else e.get("post_stage2_extra", {}).get(task, {}).get("hits")
    if "pure_distill_prose" in p2c1_f and "uld_prose" in p2c1_f:
        pairs.extend([
            ("Tied Llama-3.2 GSM8K: Pure-Distill vs.\\ ULD", _p2c1_h("pure_distill", "gsm8k"), _p2c1_h("uld", "gsm8k")),
            ("Tied Llama-3.2 MMLU: Pure-Distill vs.\\ ULD", _p2c1_h("pure_distill", "mmlu"), _p2c1_h("uld", "mmlu")),
            ("Tied Llama-3.2 GSM8K: Hybrid+CE vs.\\ ULD", _p2c1_h("hybrid_distill", "gsm8k") or _p2c1_h("hybrid_ce", "gsm8k"), _p2c1_h("uld", "gsm8k")),
            ("Tied Llama-3.2 GSM8K: Pure-Distill vs.\\ Full-CPT", _p2c1_h("pure_distill", "gsm8k"), _p2c1_h("full_cpt", "gsm8k")),
        ])

    # P2-C2 Cross-Algorithm Mistral-7B-v0.3 SP32k -> Llama-3.1 BPE128k (automatically enabled once synced)
    p2c2_c = S["exp_p2c2"].get("coarser_two_stage", {})
    def _p2c2_h(arm: str, task: str):
        e = p2c2_c.get(arm, {})
        if not isinstance(e, dict):
            return None
        g = e.get("stage2_gsm8k", e.get("gsm8k", {}))
        ex = e.get("stage2_extra", e.get("extra", {}))
        return g.get("hits") if task == "gsm8k" else ex.get(task, {}).get("hits")
    if "two_stage_s500_1100" in p2c2_c:
        pairs.extend([
            ("Cross-Alg Mistral GSM8K: \\method{} vs.\\ LoRA-CE", _p2c2_h("two_stage_s500_1100", "gsm8k"), _p2c2_h("lora_ce_fair", "gsm8k")),
            ("Cross-Alg Mistral GSM8K: \\method{} vs.\\ ULD", _p2c2_h("two_stage_s500_1100", "gsm8k"), _p2c2_h("uld", "gsm8k")),
            ("Cross-Alg Mistral GSM8K: \\method{} vs.\\ Full-CPT", _p2c2_h("two_stage_s500_1100", "gsm8k"), _p2c2_h("unfrozen_cpt", "gsm8k")),
        ])

    # Oral C1 & C2 causal decoupling and Layer-0 activation-intervention contrasts (n=250, Seed-0)
    oc = S["oral_c1c2"]
    for mk, mlbl in [("llama31", "Llama-3.1"), ("olmo2", "OLMo-2")]:
        if mk not in oc:
            continue
        c1a = oc[mk].get("c1_collision_decoupling", {}).get("numbers_2x2", {}).get("cos_0.70", {})
        if "out_Udig_collided_shared" in c1a and "in_Udig_collided_raw" in c1a:
            pairs.extend([
                (f"C1 {mlbl} 2$\\times$2 Seed-0: Out-$U_{{\\mathrm{{dig}}}}$ vs.\\ In-$U_{{\\mathrm{{dig}}}}$ Raw", c1a["out_Udig_collided_shared"].get("hits_seed0"), c1a["in_Udig_collided_raw"].get("hits_seed0")),
                (f"C1 {mlbl} 2$\\times$2 Seed-0: Out-$U_{{\\mathrm{{dig}}}}$ vs.\\ In-$U_{{\\mathrm{{dig}}}}$ Zero-Coll", c1a["out_Udig_collided_shared"].get("hits_seed0"), c1a["in_Udig_zero_coll_rand"].get("hits_seed0")),
            ])
        c2 = oc[mk].get("c2_layer0_mediation", {})
        if "L0_targetfree_proj" in c2 and "L0_random_proj_ctrl" in c2:
            if mk == "llama31":
                pairs.append((f"C2 {mlbl} L0 Hook Seed-0: Shield $U_{{\\mathrm{{dig}}}}$ vs.\\ Rand-10", c2["L0_targetfree_proj"].get("hits_seed0"), c2["L0_random_proj_ctrl"].get("hits_seed0")))
            pairs.append((f"C2 {mlbl} L0 Hook Seed-0: L0 Rotate vs.\\ L15 Rotate", c2["L0_rotate_delta_matched"].get("hits_seed0"), c2["Lmid_rotate_delta_matched"].get("hits_seed0")))

    # Oral C3 compute-extended Coarser-Merge LoRA-CE (3,000 steps, 18.4m train) vs LOOP-Align
    c3_arms = S["oral_c3"].get("coarser_two_stage", {})
    c3_key = next((k for k in ("lora_ce_compute_matched_3000", "lora_ce_fair", "lora_ce") if k in c3_arms), None)
    if c3_key is not None:
        c3_e = c3_arms[c3_key]
        c3_g = c3_e.get("stage2_gsm8k", c3_e.get("gsm8k", {})).get("hits")
        c3_he = c3_e.get("stage2_extra", c3_e.get("extra", {})).get("humaneval", {}).get("hits")
        pairs.extend([
            ("Coarser Compute-Extended GSM8K: \\method{} vs.\\ LoRA-CE 3k", _c("two_stage_s500_1100", "gsm8k"), c3_g),
            ("Coarser Compute-Extended HumanEval: \\method{} vs.\\ LoRA-CE 3k", _c("two_stage_s500_1100", "humaneval"), c3_he),
        ])

    for label, ha, hb in pairs:
        if ha is not None and hb is not None and len(ha) == len(hb):
            out.append((label, paired_stats(ha, hb)))
    return out


def compute_macro_avg_contrasts() -> list[tuple[str, dict]]:
    """Task-stratified 10,000-draw paired bootstrap 95% CIs on headline macro-averages."""
    S = _load_all_sources()
    _f, _c, _z, _a, _sf, _sc, _d1, _eb = _extract_helpers(S)
    out: list[tuple[str, dict]] = []

    specs = [
        (
            "Finer-Split 4-Task Macro-Avg: Pure-Distill vs.\\ ULD",
            [(_f("pure_distill", t), _f("uld", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")],
        ),
        (
            "Finer-Split 4-Task Macro-Avg: Hybrid+CE vs.\\ ULD",
            [(_eb("hybrid_ce_prose", t), _f("uld", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")],
        ),
        (
            "Finer Factorial 4-Task Macro-Avg: Pure-Distill vs.\\ Sync-Only",
            [(_f("pure_distill", t), _eb("sync_only_prose", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")],
        ),
        (
            "Finer Factorial 4-Task Macro-Avg: Pure-Distill vs.\\ Hybrid+CE",
            [(_f("pure_distill", t), _eb("hybrid_ce_prose", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")],
        ),
        (
            "Finer-Split 10M Macro-Avg: Top-2 vs.\\ Full-32",
            [(_sf("loop_top2", t, "2440"), _sf("loop_full32", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")],
        ),
        (
            "Coarser-Merge 4-Task Macro-Avg: \\method{} vs.\\ LoRA-CE",
            [(_c("two_stage_s500_1100", t), _c("lora_ce_fair", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")],
        ),
        (
            "Coarser-Merge 4-Task Macro-Avg: \\method{} vs.\\ ULD",
            [(_c("two_stage_s500_1100", t), _c("uld", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")],
        ),
        (
            "Mixed Multilingual 4-Task Macro-Avg: Joint vs.\\ ULD",
            [(_d1("joint_mixed", t), _d1("uld", t)) for t in ("gsm8k", "mgsm_zh", "tydiqa_ar", "humaneval")],
        ),
        (
            "Zero-Oracle 3-Task Macro-Avg: \\method{} vs.\\ TokenSurgeon + CPT",
            [(_z("two_stage", t), _z("omp_cpt", t)) for t in ("gsm8k", "mgsm_zh", "mmlu")],
        ),
        (
            "Zero-Oracle 3-Task Macro-Avg: \\method{} vs.\\ TokAlign",
            [(_z("two_stage", t), _z("tokalign", t)) for t in ("gsm8k", "mgsm_zh", "mmlu")],
        ),
    ]

    p2a_arms = S["exp_p2a"].get("arms", {})
    if "strict_soft_nofallback" in p2a_arms and "matched_split_hard_ce" in p2a_arms:
        def _p2a_h(arm: str, task: str):
            a = p2a_arms[arm]
            return a.get("post_stage2_gsm8k", {}).get("hits") if task == "gsm8k" else a.get("post_stage2_extra", {}).get(task, {}).get("hits")
        specs.append((
            "P2-A 4-Task Macro-Avg: Soft 0\\% Fallback vs.\\ Matched Hard-CE",
            [(_p2a_h("strict_soft_nofallback", t), _p2a_h("matched_split_hard_ce", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")],
        ))

    p2c1_f = S["exp_p2c1"].get("finer_split_v2", {})
    def _p2c1_h(arm: str, task: str):
        e = p2c1_f.get(f"{arm}_prose", {})
        if not isinstance(e, dict):
            return None
        return e.get("post_stage2_gsm8k", {}).get("hits") if task == "gsm8k" else e.get("post_stage2_extra", {}).get(task, {}).get("hits")
    if "pure_distill_prose" in p2c1_f and "uld_prose" in p2c1_f:
        specs.extend([
            ("Tied Llama-3.2 4-Task Macro-Avg: Pure-Distill vs.\\ ULD", [(_p2c1_h("pure_distill", t), _p2c1_h("uld", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")]),
            ("Tied Llama-3.2 4-Task Macro-Avg: Hybrid+CE vs.\\ ULD", [(_p2c1_h("hybrid_distill", t) or _p2c1_h("hybrid_ce", t), _p2c1_h("uld", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")]),
            ("Tied Llama-3.2 4-Task Macro-Avg: Pure-Distill vs.\\ Full-CPT", [(_p2c1_h("pure_distill", t), _p2c1_h("full_cpt", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")]),
        ])

    p2c2_c = S["exp_p2c2"].get("coarser_two_stage", {})
    def _p2c2_h(arm: str, task: str):
        e = p2c2_c.get(arm, {})
        if not isinstance(e, dict):
            return None
        g = e.get("stage2_gsm8k", e.get("gsm8k", {}))
        ex = e.get("stage2_extra", e.get("extra", {}))
        return g.get("hits") if task == "gsm8k" else ex.get(task, {}).get("hits")
    if "two_stage_s500_1100" in p2c2_c:
        specs.extend([
            ("Cross-Alg Mistral 4-Task Macro-Avg: \\method{} vs.\\ LoRA-CE", [(_p2c2_h("two_stage_s500_1100", t), _p2c2_h("lora_ce_fair", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")]),
            ("Cross-Alg Mistral 4-Task Macro-Avg: \\method{} vs.\\ ULD", [(_p2c2_h("two_stage_s500_1100", t), _p2c2_h("uld", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")]),
            ("Cross-Alg Mistral 4-Task Macro-Avg: \\method{} vs.\\ Full-CPT", [(_p2c2_h("two_stage_s500_1100", t), _p2c2_h("unfrozen_cpt", t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")]),
        ])

    c3_arms = S["oral_c3"].get("coarser_two_stage", {})
    c3_key = next((k for k in ("lora_ce_compute_matched_3000", "lora_ce_fair", "lora_ce") if k in c3_arms), None)
    if c3_key is not None:
        c3_e = c3_arms[c3_key]
        def _c3_h(task: str):
            g = c3_e.get("stage2_gsm8k", c3_e.get("gsm8k", {}))
            ex = c3_e.get("stage2_extra", c3_e.get("extra", {}))
            return g.get("hits") if task == "gsm8k" else ex.get(task, {}).get("hits")
        specs.append((
            "Coarser Compute-Extended 4-Task Macro-Avg: \\method{} vs.\\ LoRA-CE 3k",
            [(_c("two_stage_s500_1100", t), _c3_h(t)) for t in ("gsm8k", "hotpotqa", "mmlu", "humaneval")],
        ))

    for label, tp in specs:
        if all(a is not None and b is not None and len(a) == len(b) for a, b in tp):
            out.append((label, macro_avg_bootstrap(tp)))
    return out


def compute_c1_probe_contrasts() -> list[tuple[str, dict]]:
    """Independent-problem McNemar tests on Astra C1 3-digit greedy evaluation (n=200 problems)."""
    c1 = _load(V3_DIR / "exp_c1_continuation_probe.json").get("arms", {})
    if not c1:
        return []
    out: list[tuple[str, dict]] = []

    def _h(arm: str, suite: str, block: str, key: str):
        return c1.get(arm, {}).get(suite, {}).get(block, {}).get(key)

    specs = [
        ("C1 Arith Greedy Exact: Hybrid+CE vs.\\ Sync-Only", _h("loop_hybrid_ce", "arith_3digit", "greedy", "greedy_hits"), _h("sync_kl_only", "arith_3digit", "greedy", "greedy_hits")),
        ("C1 Arith Greedy Exact: Hybrid+CE vs.\\ ULD", _h("loop_hybrid_ce", "arith_3digit", "greedy", "greedy_hits"), _h("uld_adapted", "arith_3digit", "greedy", "greedy_hits")),
        ("C1 Arith Greedy Exact: Pure-Distill vs.\\ ULD", _h("loop_pure_distill", "arith_3digit", "greedy", "greedy_hits"), _h("uld_adapted", "arith_3digit", "greedy", "greedy_hits")),
        ("C1 Arith Greedy Exact: Hybrid+CE vs.\\ Hard-CE", _h("loop_hybrid_ce", "arith_3digit", "greedy", "greedy_hits"), _h("interface_hard_ce", "arith_3digit", "greedy", "greedy_hits")),
    ]
    for lbl, ha, hb in specs:
        if ha is not None and hb is not None and len(ha) == len(hb):
            out.append((lbl, paired_stats(ha, hb)))
    return out


def compute_c1_cluster_contrasts() -> list[tuple[str, dict]]:
    """Problem-level cluster bootstrap for multi-state C1 probes (200 arith, 194 GSM8K problems)."""
    import re as _re
    c1 = _load(V3_DIR / "exp_c1_continuation_probe.json").get("arms", {})
    if not c1:
        return []

    def _h(arm: str, suite: str, block: str, key: str):
        return c1.get(arm, {}).get(suite, {}).get(block, {}).get(key)

    out: list[tuple[str, dict]] = []
    # Arith 3-digit: 400 mid states = 200 independent problems x 2 prefix positions (k=1, k=2 contiguous)
    arith_cids = [i // 2 for i in range(400)]
    for lbl, ha, hb in [
        ("C1 Arith Cond-Top1, 200-prob cluster: Hybrid vs.\\ ULD", _h("loop_hybrid_ce", "arith_3digit", "mid_all", "cond_top1_hits"), _h("uld_adapted", "arith_3digit", "mid_all", "cond_top1_hits")),
        ("C1 Arith Cond-Top1, 200-prob cluster: Pure vs.\\ ULD", _h("loop_pure_distill", "arith_3digit", "mid_all", "cond_top1_hits"), _h("uld_adapted", "arith_3digit", "mid_all", "cond_top1_hits")),
        ("C1 Arith Unc-Top1, 200-prob cluster: Hybrid vs.\\ Sync", _h("loop_hybrid_ce", "arith_3digit", "mid_all", "unconstrained_top1_hits"), _h("sync_kl_only", "arith_3digit", "mid_all", "unconstrained_top1_hits")),
    ]:
        if ha is not None and hb is not None and len(ha) == 400:
            out.append((lbl, cluster_bootstrap(ha, hb, arith_cids)))

    # GSM8K-Gold split: 1,108 mid states across 194 independent GSM8K problems
    gsm_path = Path(os.environ.get("GSM8K_TEST_PATH", str(Path(__file__).resolve().parents[1] / "data" / "gsm8k_test_1319.json")))
    if gsm_path.exists():
        items = json.loads(gsm_path.read_text(encoding="utf-8"))[:200]
        gsm_cids: list[int] = []
        for pid, it in enumerate(items):
            a_clean = _re.sub(r"<<[^>]+>>", "", it["answer"].strip())
            for m in list(_re.finditer(r"(?<![\d.])(\d{2,3})(?![\d.])", a_clean))[:5]:
                for _ in range(1, len(m.group(1))):
                    gsm_cids.append(pid)
        if len(gsm_cids) == 1108:
            for lbl, ha, hb in [
                ("C1 GSM8K Unc-Top1, 194-prob cluster: Hybrid vs.\\ Sync", _h("loop_hybrid_ce", "gsm8k_gold_split", "mid_all", "unconstrained_top1_hits"), _h("sync_kl_only", "gsm8k_gold_split", "mid_all", "unconstrained_top1_hits")),
                ("C1 GSM8K Unc-Top1, 194-prob cluster: Hybrid vs.\\ ULD", _h("loop_hybrid_ce", "gsm8k_gold_split", "mid_all", "unconstrained_top1_hits"), _h("uld_adapted", "gsm8k_gold_split", "mid_all", "unconstrained_top1_hits")),
                ("C1 GSM8K Unc-Top1, 194-prob cluster: Pure vs.\\ ULD", _h("loop_pure_distill", "gsm8k_gold_split", "mid_all", "unconstrained_top1_hits"), _h("uld_adapted", "gsm8k_gold_split", "mid_all", "unconstrained_top1_hits")),
            ]:
                if ha is not None and hb is not None and len(ha) == 1108:
                    out.append((lbl, cluster_bootstrap(ha, hb, gsm_cids)))
    return out


def compute_paired_seed_deltas() -> dict:
    """Compute paired 3-seed differences Delta_s across seeds {42, 2029, 2030}."""
    fin = _load(V3_DIR / "full_t2_finer_llama31.json").get("finer_split_v2", {})
    ms_f = _load(V3_DIR / "full_multiseed.json").get("finer_split_v2", {})
    c1 = _load(V3_DIR / "exp_c_paired_seeds_finer.json").get("finer_split_v2", {})
    hyb_s42 = _load(V3_DIR / "exp_b_m2_hybrid.json").get("finer_split_v2", {})
    hyb_ms = _load(V3_DIR / "exp_c_paired_seeds_finer_hybrid.json").get("finer_split_v2", {})

    coa = dict(_load(V3_DIR / "full_t2_coarser_qwen25.json").get("coarser_two_stage", {}))
    coa.update(_load(V3_DIR / "full_t2_coarser_extra.json").get("coarser_two_stage", {}))
    c2a = _load(V3_DIR / "exp_c_paired_seeds_coarser_loop.json").get("coarser_two_stage", {})
    c2b = _load(V3_DIR / "exp_c_paired_seeds_coarser_lora.json").get("coarser_two_stage", {})

    def _pack_f(e: dict | None):
        if not isinstance(e, dict) or "post_stage2_gsm8k" not in e:
            return None
        gd = e["post_stage2_gsm8k"]
        g = raw_acc(gd)
        st = float(gd.get("strict_hash_pct", g)) if g is not None else None
        ex = e.get("post_stage2_extra", {})
        hp, mm, he = raw_acc(ex.get("hotpotqa", {}), "em_pct"), raw_acc(ex.get("mmlu", {})), raw_acc(ex.get("humaneval", {}), "pass1_pct")
        if None in (g, st, hp, mm, he):
            return None
        return (g, hp, mm, he, (g + hp + mm + he) / 4.0, st)

    def _pack_c(e: dict | None):
        if not isinstance(e, dict):
            return None
        gd = e.get("stage2_gsm8k", e.get("gsm8k", {}))
        ex = e.get("stage2_extra", e.get("extra", {}))
        g = raw_acc(gd)
        st = float(gd.get("strict_hash_pct", g)) if g is not None else None
        hp, mm, he = raw_acc(ex.get("hotpotqa", {}), "em_pct"), raw_acc(ex.get("mmlu", {})), raw_acc(ex.get("humaneval", {}), "pass1_pct")
        if None in (g, st, hp, mm, he):
            return None
        return (g, hp, mm, he, (g + hp + mm + he) / 4.0, st)

    out = {"finer": [], "finer_hybrid": [], "coarser": []}
    for sd, a_obj, b_obj in [
        (42, fin.get("pure_distill_prose"), fin.get("uld_prose")),
        (2029, ms_f.get("finer_s2029"), c1.get("uld_seed2029") or c1.get("uld_s2029")),
        (2030, ms_f.get("finer_s2030"), c1.get("uld_seed2030") or c1.get("uld_s2030")),
    ]:
        pa, pb = _pack_f(a_obj), _pack_f(b_obj)
        if pa is not None and pb is not None:
            out["finer"].append({"seed": sd, "a": pa, "b": pb, "delta": tuple(pa[i] - pb[i] for i in range(6))})

    for sd, a_obj, b_obj in [
        (42, hyb_ms.get("hybrid_ce_prose") or hyb_s42.get("hybrid_ce_prose"), fin.get("uld_prose")),
        (2029, hyb_ms.get("hybrid_seed2029"), c1.get("uld_seed2029") or c1.get("uld_s2029")),
        (2030, hyb_ms.get("hybrid_seed2030"), c1.get("uld_seed2030") or c1.get("uld_s2030")),
    ]:
        pa, pb = _pack_f(a_obj), _pack_f(b_obj)
        if pa is not None and pb is not None:
            out["finer_hybrid"].append({"seed": sd, "a": pa, "b": pb, "delta": tuple(pa[i] - pb[i] for i in range(6))})

    for sd, a_obj, b_obj in [
        (42, coa.get("two_stage_s500_1100"), coa.get("lora_ce_fair")),
        (2029, c2a.get("loop_seed2029") or c2a.get("loop_s2029"), c2b.get("lora_seed2029") or c2b.get("lora_s2029")),
        (2030, c2a.get("loop_seed2030") or c2a.get("loop_s2030"), c2b.get("lora_seed2030") or c2b.get("lora_s2030")),
    ]:
        pa, pb = _pack_c(a_obj), _pack_c(b_obj)
        if pa is not None and pb is not None:
            out["coarser"].append({"seed": sd, "a": pa, "b": pb, "delta": tuple(pa[i] - pb[i] for i in range(6))})
    return out


if __name__ == "__main__":
    rows = compute_all_contrasts()
    for lbl, st in rows:
        print(f"{lbl:62s} | n={st['n']:5d} | {st['acc_a']:5.1f} vs {st['acc_b']:5.1f} | W-L={st['w']:4d}-{st['l']:4d} | CI=[{st['ci_lo']:+5.1f},{st['ci_hi']:+5.1f}] | p={st['p']:.3e}")
    print("\n--- TASK-STRATIFIED PAIRED BOOTSTRAP MACRO-AVG CIs ---")
    for lbl, st in compute_macro_avg_contrasts():
        print(f"{lbl:62s} | n={st['n']:5d} | {st['acc_a']:5.2f} vs {st['acc_b']:5.2f} | diff={st['diff']:+5.2f} | 95%CI=[{st['ci_lo']:+5.2f},{st['ci_hi']:+5.2f}] | p_boot={st['p_boot']:.4f}")
