#!/usr/bin/env python3
"""
Cross-Architecture Matched-Cosine Sign Reversal, FP32 10x Causal Swaps,
Full Donor E_in + W_U CPT, and Code ProjASCII Controls
=======================================================================
Four targeted validation controls:

  Part A (Second-Model Matched-Cosine Sign Reversal, OLMo-2-1124-7B-Instruct):
    Replicates feedback-only matched-cosine sign reversal on GSM8K [0:250]
    (bs=125, fixed native W_U, 3 seeds 2027-2029) across 1,100 multi-digit
    numbers (k=10) vs. 1,100 disjoint English lexical words at cosines
    ["raw", "0.14", "0.25", "0.40", "0.70"].

  Part B (FP32 + 10x E_in LR & 5M Causal Component Swap, Llama-3.2-3B-Instruct):
    Completes the BF16/FP32 x 1x/10x 2x2 precision-by-LR grid (5M standard
    stream, held-out seed=2028, eff_bs=65,536, base_lr=2e-5), logs E_dig on
    both the fixed initial U_digit basis and each checkpoint's live updated
    single-digit basis, and runs 5M causal component swaps separating
    downstream backbone+W_U compensation from numeric E_in adaptation.

  Part C (Full Donor E_in + W_U Joint-Swap 5M BF16 CPT, Llama-3.2-3B-Instruct):
    Replaces both E_in and W_U for all 1,100 multi-digit tokens with cross-model
    OLMo-2 OMP-16 vectors and tracks GSM8K accuracy, E_dig, donor emission,
    item exposure, and W_U norm ratios across 0M -> 1M -> 2M -> 5M.

  Part D (Target-Free Code ProjASCII Diagnostic, HumanEval n=164):
    Cross-model OMP-16 (Llama-3.1-8B -> Qwen2.5-Coder-7B, fixed native W_U)
    on 1,100 matched Python identifiers evaluating Exact, Piece Mean, Raw OMP-16,
    ProjASCII, and BaseC-ASCII on HumanEval n=164.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from transformers import AutoModelForCausalLM, AutoTokenizer

from core.eval_harness import (
    GSM_PROMPT_FMT,
    _get_all_base_eos_ids,
    extract_gsm8k_gold,
    extract_python_code,
    load_full_gsm8k_1319,
    norm_num,
    run_python_unit_test,
)
from core.model_registry import resolve_model_id
from core.tokenizer_utils import (
    _get_single_digit_map,
    decode_piece_surface_fixed,
    is_pure_english_lexical_word,
)
from cosine_phase_transition import (
    build_exact_cosine_blend,
    build_kl_and_l0_cache,
    compute_collision_geometry_stats,
    eval_fb_mat_with_kl_and_l0,
)
from cpt_bridge import eval_gsm8k_detailed, residual_energy_in_subspace
from fairness_mediation_and_phi4_cpt import (
    build_targeted_subspace_mediation,
    make_random_orthonormal_basis,
)
from fp32_master_cpt_and_hygiene import (
    CKPTS_5M,
    _compute_precision_displacement,
    run_precision_cpt_loop,
)
from higher_embed_lr_ablation import (
    BASE_LR,
    EFF_BS_TOKENS,
    _untie_embeddings_if_needed,
)
from industrial_cpt_scaling import build_shuffled_cpt_stream
from normcap_dial_and_projdigit import (
    _build_orthonormal_basis_from_rows,
    energy_in_subspace_raw,
    norm_cap_rows,
    zero_oracle_proj_out_U,
)
from omp_and_hotpot_retention import (
    OUT_DIR,
    _paired_mcnemar_exact,
    clear_mem,
    compute_iterative_omp_matrix,
)
from opendomain_micro_cpt_and_mediation import (
    CORPUS_55M,
    HUMANEVAL_164,
    build_fvt_char_mean_rows,
    eval_locked_generic_text,
    strip_hits,
)

OUT_JSON = OUT_DIR / "cross_arch_swap_and_code_controls_results.json"
DEFAULT_SEEDS = [2027, 2028, 2029]
OLMO_COSINES = ["raw", "0.14", "0.25", "0.40", "0.70"]
LOCAL_FILES_ONLY = True


def _load() -> Dict:
    if OUT_JSON.exists():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))
    return {}


def _save(res: Dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_JSON)


def _paired_bootstrap_ci(
    hits_a: Sequence[int], hits_b: Sequence[int], n_boot: int = 10000, seed: int = 2027
) -> Dict[str, float]:
    a = np.asarray(hits_a, dtype=np.float64)
    b = np.asarray(hits_b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_lo_pp": round(float(lo), 2),
        "ci95_hi_pp": round(float(hi), 2),
    }


def _updated_basis_metrics(
    mod,
    num_tid_t: torch.Tensor,
    sd_tid_t: torch.Tensor,
    U_digit_init: torch.Tensor,
) -> Dict[str, float]:
    """Compute E_dig under the checkpoint's LIVE single-digit basis and basis drift angle."""
    with torch.no_grad():
        E_live = mod.get_input_embeddings().weight
        cur_num = E_live[num_tid_t].detach().float().cpu()
        cur_sd = E_live[sd_tid_t].detach().float().cpu()
        U_live = _build_orthonormal_basis_from_rows(cur_sd)
        e_dig_live = energy_in_subspace_raw(cur_num, U_live)
        # Principal angles between U_digit_init and U_live: singular values are cos(theta_i)
        svals = torch.linalg.svdvals(U_digit_init.T @ U_live).clamp(0.0, 1.0)
        sin_max = float(torch.sqrt((1.0 - svals.min() ** 2).clamp_min(0.0)).item())
        cos_mean = float(svals.mean().item())
    return {
        "E_dig_updated_basis": round(float(e_dig_live), 5),
        "digit_basis_cos_mean": round(cos_mean, 6),
        "digit_basis_sin_max": round(sin_max, 6),
    }


def _basec_proj_out_U(M: torch.Tensor, U: torch.Tensor, mu_base: torch.Tensor) -> torch.Tensor:
    """Mean-centered BaseC target-free projection preserving each row's original L2 norm."""
    X = M.detach().float().cpu()
    mu = mu_base.detach().float().cpu().unsqueeze(0)
    norms = X.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    Xc = X - mu
    Xc_perp = Xc - (Xc @ U) @ U.T
    out = Xc_perp + mu
    return F.normalize(out, dim=-1) * norms


def _build_olmo2_to_llama32_omp16_both(
    tok_l32,
    E_base_cpu: torch.Tensor,
    W_base_cpu: torch.Tensor,
    num_ids: List[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Build exact zero-oracle cross-model OLMo-2 -> Llama-3.2-3B OMP-16 for BOTH E_in and W_U:
      - M_ein_mednorm: E_in OMP-16 scaled to median base E_in norm (matching standard OMP-16 CPT baselines)
      - M_ein_raw:     unscaled raw OMP-16 E_in
      - M_wu_raw:      unscaled raw OMP-16 W_U (exhibits genuine regression norm inflation)
    """
    dp = resolve_model_id("allenai/OLMo-2-1124-7B-Instruct")
    tok_d = AutoTokenizer.from_pretrained(dp, local_files_only=LOCAL_FILES_ONLY)
    mod_d = AutoModelForCausalLM.from_pretrained(dp, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY)
    E_d = mod_d.get_input_embeddings().weight.detach().float().cpu()
    del mod_d
    clear_mem()

    num_set = set(num_ids)
    Vlim_b = min(E_base_cpu.shape[0], len(tok_l32))
    Vlim_d = min(E_d.shape[0], len(tok_d))

    b_surf: Dict[str, int] = {}
    for tid in range(Vlim_b):
        s = decode_piece_surface_fixed(tok_l32, tid)
        if s and s not in b_surf:
            b_surf[s] = tid
    d_surf: Dict[str, int] = {}
    for tid in range(Vlim_d):
        s = decode_piece_surface_fixed(tok_d, tid)
        if s and s not in d_surf:
            d_surf[s] = tid

    sh_b, sh_d = [], []
    for s, btid in b_surf.items():
        if btid in num_set:
            continue
        dtid = d_surf.get(s)
        if dtid is not None:
            sh_b.append(btid)
            sh_d.append(dtid)

    q_d = [d_surf[decode_piece_surface_fixed(tok_l32, btid)] for btid in num_ids]
    M_ein_raw, M_wu_raw, omp_audit = compute_iterative_omp_matrix(
        E_d[q_d], E_d[sh_d], E_base_cpu[sh_b], W_base_cpu[sh_b], device, k_omp=16
    )
    med_ein_norm = float(E_base_cpu.norm(dim=-1).median().item())
    med_wu_shared_norm = float(W_base_cpu[sh_b].norm(dim=-1).median().item())
    M_ein_mednorm = F.normalize(M_ein_raw, dim=-1) * med_ein_norm

    wu_ratios = M_wu_raw.norm(dim=-1) / max(1e-12, med_wu_shared_norm)
    omp_audit.update({
        "n_shared_anchors": len(sh_b),
        "med_base_ein_norm": round(med_ein_norm, 5),
        "med_base_wu_shared_norm": round(med_wu_shared_norm, 5),
        "raw_wu_med_ratio": round(float(wu_ratios.median().item()), 4),
        "raw_wu_p95_ratio": round(float(torch.quantile(wu_ratios, 0.95).item()), 4),
        "raw_wu_max_ratio": round(float(wu_ratios.max().item()), 4),
        "raw_wu_pct_gt_1x": round(float((wu_ratios > 1.0).float().mean().item() * 100.0), 2),
        "sh_b_count": len(sh_b),
    })
    return M_ein_mednorm, M_ein_raw, M_wu_raw, {"audit": omp_audit, "sh_b": sh_b}


# =============================================================================
# PART A: Second-Model Matched-Cosine Sign Reversal (OLMo-2-1124-7B-Instruct)
# =============================================================================
def run_part_a_olmo2_phase_transition(
    results: Dict,
    gsm_all: List[Dict],
    cos_levels: List[str],
    seeds: List[int],
    device: torch.device,
    dtype: torch.dtype,
    bs_e: int = 125,
) -> None:
    part_a = results.setdefault("part_a_olmo2_phase_transition", {})
    if part_a.get("_done"):
        print("[SKIP] Part A (OLMo-2 phase transition) already done.", flush=True)
        return

    t0 = time.time()
    mname = "allenai/OLMo-2-1124-7B-Instruct"
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    print("=" * 82, flush=True)
    print(f"CONTROLS SUITE PART A: Second-Model Matched-Cosine Sign Reversal ({mname})", flush=True)
    print(f"  Cosines={cos_levels} | Seeds={seeds} | GSM8K [0:250] | bs={bs_e} | Feedback-Only", flush=True)
    print("=" * 82, flush=True)

    mp = resolve_model_id(mname)
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_base_cpu = mod.get_input_embeddings().weight.detach().float().cpu().clone()
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
    d_dim = E_base_cpu.shape[1]
    enc_p = [tok.encode(p, add_special_tokens=True) for p in p_gsm]

    if "exact_baseline_acc_pct" not in part_a:
        ex_ev = eval_gsm8k_detailed(
            mod, enc_p, p_gsm, g_gsm, lambda ids: tok.decode(ids, skip_special_tokens=True),
            eos_l, pad_id, device, max_new_tokens=320, bs=bs_e,
        )
        part_a.update({
            "model": mname,
            "protocol": "matched_feedback_only_fixed_native_WU",
            "eval_slice": "GSM8K [0:250]",
            "bs": bs_e,
            "seeds": seeds,
            "exact_baseline_acc_pct": ex_ev["acc_pct"],
            "exact_baseline_hits": ex_ev["hits"],
        })
        _save(results)
        print(f"  [OLMo-2 Exact Baseline] GSM8K [0:250] = {ex_ev['acc_pct']:.1f}%", flush=True)

    # 1) 1,100 Formal Multi-Digit Numbers (U_digit, k=10)
    sd_b = _get_single_digit_map(tok, Vb)
    num_ids = [
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    ][:1100]
    num_set = set(num_ids)
    num_surfaces = [decode_piece_surface_fixed(tok, tid) for tid in num_ids]
    E_ex_num = E_base_cpu[num_ids].clone()
    M_fvt_num = torch.empty_like(E_ex_num)
    for ii, s in enumerate(num_surfaces):
        cids = [sd_b[int(ch)] for ch in s if ch.isdigit()]
        vm = E_base_cpu[cids].mean(dim=0) if cids else E_ex_num[ii]
        M_fvt_num[ii] = F.normalize(vm, dim=-1) * E_ex_num[ii].norm()
    U_digit = _build_orthonormal_basis_from_rows(E_base_cpu[[sd_b[i] for i in range(10)]])
    k_num = int(U_digit.shape[1])

    # 2) 1,100 Natural English Lexical Words from disjoint GSM8K [250:550]
    cnt = Counter()
    for it in gsm_all[250:550]:
        for tid in tok.encode(it["question"] + "\n" + it["answer"], add_special_tokens=False):
            if tid < Vlim and tid not in eos_set and tid not in num_set:
                if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                    cnt[tid] += 1
    lex_ids = [tid for tid, _ in cnt.most_common(1100)]
    lex_set = set(lex_ids)
    if len(lex_ids) < 1100:
        for tid in range(Vlim):
            if len(lex_ids) >= 1100:
                break
            if tid in eos_set or tid in num_set or tid in lex_set:
                continue
            if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                lex_ids.append(tid)
                lex_set.add(tid)
    assert len(lex_ids) == 1100 and len(lex_set & num_set) == 0
    lex_surfaces = [decode_piece_surface_fixed(tok, tid) for tid in lex_ids]

    char_to_id: Dict[str, int] = {}
    for code in range(32, 127):
        enc_c = tok.encode(chr(code), add_special_tokens=False)
        if enc_c:
            char_to_id[chr(code)] = enc_c[0]
    E_ex_lex = E_base_cpu[lex_ids].clone()
    M_fvt_lex = torch.empty_like(E_ex_lex)
    const_used: Set[int] = set()
    for ii, s in enumerate(lex_surfaces):
        cids = [char_to_id[ch] for ch in s if ch in char_to_id]
        const_used.update(cids)
        vm = E_base_cpu[cids].mean(dim=0) if cids else E_ex_lex[ii]
        M_fvt_lex[ii] = F.normalize(vm, dim=-1) * E_ex_lex[ii].norm()
    U_lex = _build_orthonormal_basis_from_rows(E_base_cpu[sorted(const_used)])
    k_lex = int(U_lex.shape[1])

    domain_specs = [
        ("olmo2_numbers_fb", num_ids, num_set, num_surfaces, E_ex_num, M_fvt_num, U_digit, k_num, True),
        ("olmo2_words_fb", lex_ids, lex_set, lex_surfaces, E_ex_lex, M_fvt_lex, U_lex, k_lex, False),
    ]

    for dtag, tgt_ids, tgt_set, surfaces, E_ex, M_fvt, U_const, k_const, is_num in domain_specs:
        print(f"\n--- [OLMo-2 Domain: {dtag}] n={len(tgt_ids)}, U_const rank k={k_const} ---", flush=True)
        dom_entry = part_a.setdefault(dtag, {
            "n_tokens": len(tgt_ids),
            "U_const_rank": k_const,
            "is_numeric": is_num,
            "levels": {},
        })
        tgt_t = torch.tensor(tgt_ids, dtype=torch.long, device=device)
        U_randk = make_random_orthonormal_basis(d_dim, k=k_const, seed=999)
        cache = build_kl_and_l0_cache(mod, E_orig_dev, enc_p, tgt_set, eos_l, pad_id, device, n_traces=40)
        dom_entry["kl_ref_positions"] = cache["total_kl_positions"]
        dom_entry["l0_ref_positions"] = cache["total_l0_positions"]
        print(f"  [Cache] KL pos={cache['total_kl_positions']}, L0 pos={cache['total_l0_positions']}", flush=True)

        for clabel in cos_levels:
            lvl_entry = dom_entry["levels"].setdefault(clabel, {"conditions": {}})
            if lvl_entry.get("_done"):
                print(f"  [{dtag} | cos={clabel}] Skipping (cached)", flush=True)
                continue

            if clabel == "raw":
                M_nat = M_fvt.clone()
                raw_cos = float(F.cosine_similarity(M_nat, E_ex, dim=-1).mean().item())
                blend_audit = {"target_cos": "raw", "mean_actual_cos": round(raw_cos, 6)}
            else:
                M_nat, blend_audit = build_exact_cosine_blend(E_ex, M_fvt, float(clabel))

            e_const_nat = residual_energy_in_subspace(E_ex, M_nat, U_const)
            coll_stats = compute_collision_geometry_stats(M_nat, surfaces, is_numeric=is_num)
            lvl_entry["blend_audit"] = blend_audit
            lvl_entry["natural_E_U_const"] = round(float(e_const_nat), 5)
            lvl_entry["collision_stats"] = coll_stats

            if "natural" not in lvl_entry["conditions"] or not lvl_entry["conditions"]["natural"].get("_done"):
                t_c = time.time()
                nat_acc, nat_hits, nat_kl, nat_l0 = eval_fb_mat_with_kl_and_l0(
                    mod, E_orig_dev, tgt_t, M_nat, enc_p, p_gsm, g_gsm, tok,
                    eos_l, pad_id, device, dtype, bs_e, cache, feedback_only=True,
                )
                lvl_entry["conditions"]["natural"] = {
                    "acc_pct": nat_acc,
                    "tgt_kl": nat_kl,
                    "l0_gain": nat_l0,
                    "hits": nat_hits,
                    "elapsed_sec": round(time.time() - t_c, 1),
                    "_done": True,
                }
                _save(results)
                print(
                    f"  [{dtag} | cos={clabel:4s} | natural       ] Acc={nat_acc:5.1f}% | "
                    f"TgtKL={nat_kl:.4f} | L0={nat_l0:.2f}x | E_Uc={e_const_nat:.3f} | "
                    f"NNcos={coll_stats['mean_nn_cos']:.3f}",
                    flush=True,
                )

            nat_acc = lvl_entry["conditions"]["natural"]["acc_pct"]
            nat_hits = lvl_entry["conditions"]["natural"]["hits"]
            nat_kl = lvl_entry["conditions"]["natural"]["tgt_kl"]

            for cname, U_cur, cmode in [
                ("remove_U_const", U_const, "remove_U"),
                ("keep_U_const_only", U_const, "keep_U_only"),
                ("remove_U_rand_k", U_randk, "remove_U"),
            ]:
                if cname in lvl_entry["conditions"] and lvl_entry["conditions"][cname].get("_done"):
                    continue
                t_c = time.time()
                accs, kls, l0s, audits, hits_list = [], [], [], [], []
                for sd in seeds:
                    M_c, aud = build_targeted_subspace_mediation(E_ex, M_nat, U_cur, mode=cmode, seed=sd)
                    a, h, klv, l0g = eval_fb_mat_with_kl_and_l0(
                        mod, E_orig_dev, tgt_t, M_c, enc_p, p_gsm, g_gsm, tok,
                        eos_l, pad_id, device, dtype, bs_e, cache, feedback_only=True,
                    )
                    accs.append(a)
                    kls.append(klv)
                    l0s.append(l0g)
                    audits.append(aud)
                    hits_list.append(h)

                mc0 = _paired_mcnemar_exact(hits_list[0], nat_hits)
                bci = _paired_bootstrap_ci(hits_list[0], nat_hits)
                mean_acc = round(float(np.mean(accs)), 2)
                mean_kl = round(float(np.mean(kls)), 5)
                mean_l0 = round(float(np.mean(l0s)), 3)
                lvl_entry["conditions"][cname] = {
                    "mean_acc_pct": mean_acc,
                    "std_acc_pct": round(float(np.std(accs)), 2),
                    "per_seed_acc_pct": accs,
                    "diff_vs_nat_pp": round(mean_acc - nat_acc, 2),
                    "mean_tgt_kl": mean_kl,
                    "per_seed_tgt_kl": kls,
                    "kl_ratio_nat_over_cond": round(nat_kl / max(1e-6, mean_kl), 2),
                    "mean_l0_gain": mean_l0,
                    "mcnemar_s2027_vs_nat": mc0,
                    "bootstrap_s2027_vs_nat": bci,
                    "audit_s2027": audits[0],
                    "s2027_hits": hits_list[0],
                    "elapsed_sec": round(time.time() - t_c, 1),
                    "_done": True,
                }
                print(
                    f"  [{dtag} | cos={clabel:4s} | {cname:17s}] Acc={mean_acc:5.1f}%+-{np.std(accs):.1f} "
                    f"({mean_acc - nat_acc:+5.1f}pp, p={mc0.get('mcnemar_p', -1):.2e}) | "
                    f"TgtKL={mean_kl:.4f} | L0={mean_l0:.2f}x",
                    flush=True,
                )
                _save(results)

            c_uc = lvl_entry["conditions"]["remove_U_const"]
            c_rk = lvl_entry["conditions"]["remove_U_rand_k"]
            lvl_entry["mcnemar_rem_Uconst_vs_randk_s2027"] = _paired_mcnemar_exact(
                c_uc["s2027_hits"], c_rk["s2027_hits"]
            )
            lvl_entry["bootstrap_rem_Uconst_vs_randk_s2027"] = _paired_bootstrap_ci(
                c_uc["s2027_hits"], c_rk["s2027_hits"]
            )
            lvl_entry["_done"] = True
            _save(results)

    with torch.no_grad():
        mod.get_input_embeddings().weight.copy_(E_orig_dev)
    part_a["elapsed_sec"] = round(time.time() - t0, 1)
    part_a["_done"] = True
    _save(results)
    del mod, tok, E_orig_dev
    clear_mem()


# =============================================================================
# PART B: FP32 + 10x E_in LR 2x2 Closure + Causal Component Swap (Llama-3.2-3B)
# =============================================================================
def run_part_b_fp32_10x_and_swap(
    results: Dict,
    gsm_all: List[Dict],
    device: torch.device,
) -> None:
    part_b = results.setdefault("part_b_fp32_10x_and_component_swap", {})
    if part_b.get("_done"):
        print("[SKIP] Part B (FP32 10x + component swap) already done.", flush=True)
        return

    t0 = time.time()
    arms_store = part_b.setdefault("arms", {})
    swaps_store = part_b.setdefault("component_swaps_5m", {})

    print("\n" + "=" * 82, flush=True)
    print("CONTROLS SUITE PART B: FP32 + 10x E_in LR 2x2 Closure & 5M Causal Component Swap", flush=True)
    print("=" * 82, flush=True)

    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    mp_l32 = resolve_model_id("meta-llama/Llama-3.2-3B-Instruct")
    tok_l32 = AutoTokenizer.from_pretrained(mp_l32, local_files_only=LOCAL_FILES_ONLY)
    mod0 = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY)
    E_base_l32 = mod0.get_input_embeddings().weight.detach().float().cpu().clone()
    W_base_l32 = mod0.get_output_embeddings().weight.detach().float().cpu().clone()
    Vb = E_base_l32.shape[0]
    Vlim = min(Vb, len(tok_l32))
    eos_l = _get_all_base_eos_ids(mod0, tok_l32, Vb)
    pad_id = tok_l32.pad_token_id if isinstance(tok_l32.pad_token_id, int) else eos_l[0]
    del mod0
    clear_mem()

    num_ids = sorted(
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok_l32, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    )
    sd_ids = [tok_l32.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    U_digit = _build_orthonormal_basis_from_rows(E_base_l32[sd_ids])
    E_ex_num = E_base_l32[num_ids].clone()

    excl = set(num_ids) | set(sd_ids) | set(tok_l32.all_special_ids)
    cand_shared = [
        tid for tid in range(Vlim)
        if tid not in excl and (s := decode_piece_surface_fixed(tok_l32, tid)) and "\ufffd" not in s
    ]
    shared_ids = sorted(random.Random(2028).sample(cand_shared, 4096))

    std_info = build_shuffled_cpt_stream(tok_l32, target_tokens=5_000_000, seed=2028, mix_mode="mixed")
    std_stream = std_info["tokens"]

    M_ein_mednorm, _, _, omp_pack = _build_olmo2_to_llama32_omp16_both(
        tok_l32, E_base_l32, W_base_l32, num_ids, device
    )
    M_proj = zero_oracle_proj_out_U(M_ein_mednorm, U_digit)
    M_raw_init = M_ein_mednorm.to(torch.bfloat16).float()
    M_proj_init = M_proj.to(torch.bfloat16).float()

    num_tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)
    sd_tid_t = torch.tensor(sd_ids, dtype=torch.long, device=device)
    shared_tid_t = torch.tensor(shared_ids, dtype=torch.long, device=device)
    enc_prompts = [tok_l32.encode(p, add_special_tokens=True) for p in p_gsm]

    def _eval_fp32_mod(cur_mod) -> Dict:
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return eval_gsm8k_detailed(
                    cur_mod, enc_prompts, p_gsm, g_gsm,
                    lambda ids: tok_l32.decode(ids, skip_special_tokens=True),
                    eos_l, pad_id, device, don_only_set=set(num_ids),
                    max_new_tokens=384, bs=125,
                )

    arm_specs = [
        ("fp32_std_10x_raw", 10.0, M_raw_init, True),
        ("fp32_std_10x_proj", 10.0, M_proj_init, False),
        ("fp32_std_1x_raw_swap", 1.0, M_raw_init, True),
    ]

    for arm_name, lr_mult, M_init, do_swap in arm_specs:
        if arm_name in arms_store and arms_store[arm_name].get("_done"):
            if (not do_swap) or (arm_name in swaps_store and swaps_store[arm_name].get("_done")):
                print(f"\n[Z31B {arm_name}] Skipping (already done)", flush=True)
                continue

        print(f"\n{'='*78}\n[Z31B] Starting arm: {arm_name} (FP32 master, E_in_mult={lr_mult}x, swap={do_swap})\n{'='*78}", flush=True)
        mod = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=torch.float32, local_files_only=LOCAL_FILES_ONLY).to(device)
        _untie_embeddings_if_needed(mod)
        with torch.no_grad():
            mod.get_input_embeddings().weight[num_tid_t] = M_init.to(device=device, dtype=torch.float32)

        E_in_all_0_cpu = mod.get_input_embeddings().weight.detach().float().cpu().clone()
        E_in_num_0 = E_in_all_0_cpu[num_ids].clone()
        W_U_num_0 = mod.get_output_embeddings().weight[num_tid_t].detach().float().cpu().clone()
        E_in_sh_0 = E_in_all_0_cpu[shared_ids].clone()

        ck_results: Dict[str, Dict] = {}

        def _eval_at(tok_k: int, mean_l: float, el_m: float) -> None:
            ev = _eval_fp32_mod(mod)
            geom = _compute_precision_displacement(
                mod, num_tid_t, shared_tid_t, E_in_num_0, W_U_num_0, E_ex_num, E_in_sh_0, U_digit
            )
            upd_b = _updated_basis_metrics(mod, num_tid_t, sd_tid_t, U_digit)
            entry = {
                "tokens": tok_k,
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev["strict_hash_pct"],
                "trunc_pct": ev.get("trunc_pct", 0.0),
                "over_ext_pct": ev.get("over_ext_pct", ev.get("ov5_pct", 0.0)),
                "emitted_don_only_pct": ev.get("emitted_don_only_pct", 0.0),
                "exposed_traj_pct": ev.get("exposed_traj_pct", 0.0),
                "mean_loss": mean_l,
                "elapsed_min": el_m,
                **geom,
                **upd_b,
                "hits": ev["hits"],
            }
            ck_results[str(tok_k)] = entry
            print(
                f"    [Z31B {arm_name} @ {tok_k/1e6:3.1f}M] acc={ev['acc_pct']:5.1f}% (strict {ev['strict_hash_pct']:4.1f}%) | "
                f"E_dig={geom['E_dig']:.5f} (updBasis={upd_b['E_dig_updated_basis']:.5f}, sin={upd_b['digit_basis_sin_max']:.4f}) | "
                f"dEin_num={geom['med_ein_num_rel_disp']*100:5.2f}% | dWU_num={geom['med_wu_num_rel_disp']*100:5.2f}% | {el_m:.1f}m",
                flush=True,
            )

        mod.eval()
        _eval_at(0, 0.0, 0.0)
        run_meta = run_precision_cpt_loop(
            mod=mod,
            stream=std_stream,
            token_checkpoints=[c for c in CKPTS_5M if c > 0],
            eval_cb=_eval_at,
            device=device,
            use_fp32_master=True,
            base_lr=BASE_LR,
            embed_lr_mult=lr_mult,
            total_stream_tokens_for_schedule=len(std_stream),
        )
        arms_store[arm_name] = {
            "use_fp32_master": True,
            "embed_lr_mult": lr_mult,
            "run_meta": run_meta,
            "checkpoints": ck_results,
            "_done": True,
        }
        _save(results)

        # Causal 5M Component Swap: separate Backbone+W_U compensation vs E_in adaptation!
        if do_swap:
            print(f"\n  [Z31B Component Swap @ 5M for {arm_name}]", flush=True)
            mod.eval()
            E_in_all_5m_cpu = mod.get_input_embeddings().weight.detach().float().cpu().clone()
            E_in_num_5m_cpu = E_in_all_5m_cpu[num_ids].clone()
            hits_0m = ck_results["0"]["hits"]
            hits_5m = ck_results["5000000"]["hits"]

            # 1) (Trained BB+W_U, Init E_in_num): revert ONLY the 1,100 numeric E_in rows to step 0
            with torch.no_grad():
                mod.get_input_embeddings().weight[num_tid_t] = E_in_num_0.to(device=device, dtype=torch.float32)
            ev_trbb_init_num = _eval_fp32_mod(mod)

            # 2) (Trained BB+W_U, All Init E_in): revert the ENTIRE E_in table to step 0
            with torch.no_grad():
                mod.get_input_embeddings().weight.copy_(E_in_all_0_cpu.to(device=device, dtype=torch.float32))
            ev_trbb_init_all = _eval_fp32_mod(mod)

            # 3) (Trained BB+W_U, ProjDigit Init E_in_num): inject step-0 ProjDigit into trained backbone
            with torch.no_grad():
                mod.get_input_embeddings().weight.copy_(E_in_all_5m_cpu.to(device=device, dtype=torch.float32))
                mod.get_input_embeddings().weight[num_tid_t] = M_proj_init.to(device=device, dtype=torch.float32)
            ev_trbb_proj_num = _eval_fp32_mod(mod)

            # Free trained model, load fresh step-0 model for (Init BB+W_U, Trained E_in_num) & (Init BB+W_U, All Trained E_in)
            del mod
            clear_mem()

            mod_init = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=torch.float32, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
            _untie_embeddings_if_needed(mod_init)
            with torch.no_grad():
                mod_init.get_input_embeddings().weight[num_tid_t] = E_in_num_5m_cpu.to(device=device, dtype=torch.float32)
            ev_initbb_tr_num = _eval_fp32_mod(mod_init)

            with torch.no_grad():
                mod_init.get_input_embeddings().weight.copy_(E_in_all_5m_cpu.to(device=device, dtype=torch.float32))
            ev_initbb_tr_all = _eval_fp32_mod(mod_init)

            del mod_init
            clear_mem()

            swaps_store[arm_name] = {
                "init_bb__init_num": {"acc_pct": ck_results["0"]["acc_pct"], "strict_hash_pct": ck_results["0"]["strict_hash_pct"]},
                "trained_bb__trained_num": {"acc_pct": ck_results["5000000"]["acc_pct"], "strict_hash_pct": ck_results["5000000"]["strict_hash_pct"]},
                "trained_bb__init_num": {
                    "acc_pct": ev_trbb_init_num["acc_pct"],
                    "strict_hash_pct": ev_trbb_init_num["strict_hash_pct"],
                    "mcnemar_vs_full5m": _paired_mcnemar_exact(ev_trbb_init_num["hits"], hits_5m),
                    "boot_vs_full5m": _paired_bootstrap_ci(ev_trbb_init_num["hits"], hits_5m),
                    "mcnemar_vs_0m": _paired_mcnemar_exact(ev_trbb_init_num["hits"], hits_0m),
                    "hits": ev_trbb_init_num["hits"],
                },
                "trained_bb__init_all_ein": {
                    "acc_pct": ev_trbb_init_all["acc_pct"],
                    "strict_hash_pct": ev_trbb_init_all["strict_hash_pct"],
                    "mcnemar_vs_full5m": _paired_mcnemar_exact(ev_trbb_init_all["hits"], hits_5m),
                    "hits": ev_trbb_init_all["hits"],
                },
                "trained_bb__proj_init_num": {
                    "acc_pct": ev_trbb_proj_num["acc_pct"],
                    "strict_hash_pct": ev_trbb_proj_num["strict_hash_pct"],
                    "mcnemar_vs_full5m": _paired_mcnemar_exact(ev_trbb_proj_num["hits"], hits_5m),
                    "hits": ev_trbb_proj_num["hits"],
                },
                "init_bb__trained_num": {
                    "acc_pct": ev_initbb_tr_num["acc_pct"],
                    "strict_hash_pct": ev_initbb_tr_num["strict_hash_pct"],
                    "mcnemar_vs_0m": _paired_mcnemar_exact(ev_initbb_tr_num["hits"], hits_0m),
                    "boot_vs_0m": _paired_bootstrap_ci(ev_initbb_tr_num["hits"], hits_0m),
                    "mcnemar_vs_full5m": _paired_mcnemar_exact(ev_initbb_tr_num["hits"], hits_5m),
                    "hits": ev_initbb_tr_num["hits"],
                },
                "init_bb__trained_all_ein": {
                    "acc_pct": ev_initbb_tr_all["acc_pct"],
                    "strict_hash_pct": ev_initbb_tr_all["strict_hash_pct"],
                    "mcnemar_vs_0m": _paired_mcnemar_exact(ev_initbb_tr_all["hits"], hits_0m),
                    "hits": ev_initbb_tr_all["hits"],
                },
                "_done": True,
            }
            print(
                f"    [Swap {arm_name}] 0M={ck_results['0']['acc_pct']:.1f}% | 5M={ck_results['5000000']['acc_pct']:.1f}% | "
                f"(TrBB+InitNum)={ev_trbb_init_num['acc_pct']:.1f}% | (TrBB+InitAllEin)={ev_trbb_init_all['acc_pct']:.1f}% | "
                f"(InitBB+TrNum)={ev_initbb_tr_num['acc_pct']:.1f}% | (InitBB+TrAllEin)={ev_initbb_tr_all['acc_pct']:.1f}% | "
                f"(TrBB+ProjInitNum)={ev_trbb_proj_num['acc_pct']:.1f}%",
                flush=True,
            )
            _save(results)
        else:
            del mod
            clear_mem()

    # Paired contrasts at 5M across FP32 10x and 1x arms
    c10_raw = arms_store["fp32_std_10x_raw"]["checkpoints"]["5000000"]["hits"]
    c10_proj = arms_store["fp32_std_10x_proj"]["checkpoints"]["5000000"]["hits"]
    c1_raw = arms_store["fp32_std_1x_raw_swap"]["checkpoints"]["5000000"]["hits"]
    part_b["contrasts_5m"] = {
        "fp32_10x_proj_vs_10x_raw": {
            "mcnemar": _paired_mcnemar_exact(c10_proj, c10_raw),
            "bootstrap": _paired_bootstrap_ci(c10_proj, c10_raw),
        },
        "fp32_10x_raw_vs_1x_raw": {
            "mcnemar": _paired_mcnemar_exact(c10_raw, c1_raw),
            "bootstrap": _paired_bootstrap_ci(c10_raw, c1_raw),
        },
        "fp32_10x_proj_vs_1x_raw": {
            "mcnemar": _paired_mcnemar_exact(c10_proj, c1_raw),
            "bootstrap": _paired_bootstrap_ci(c10_proj, c1_raw),
        },
    }
    part_b["elapsed_sec"] = round(time.time() - t0, 1)
    part_b["_done"] = True
    _save(results)


# =============================================================================
# PART C: Full Donor E_in + W_U Joint-Swap 5M CPT End-to-End Verification
# =============================================================================
def run_part_c_full_swap_ein_wu_cpt(
    results: Dict,
    gsm_all: List[Dict],
    device: torch.device,
) -> None:
    part_c = results.setdefault("part_c_full_swap_ein_wu_cpt", {})
    if part_c.get("_done"):
        print("[SKIP] Part C (Full donor E_in + W_U joint-swap CPT) already done.", flush=True)
        return

    t0 = time.time()
    arms_store = part_c.setdefault("arms", {})

    print("\n" + "=" * 82, flush=True)
    print("CONTROLS SUITE PART C: Full Donor E_in + W_U Joint-Swap 5M CPT (Llama-3.2-3B)", flush=True)
    print("=" * 82, flush=True)

    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    mp_l32 = resolve_model_id("meta-llama/Llama-3.2-3B-Instruct")
    tok_l32 = AutoTokenizer.from_pretrained(mp_l32, local_files_only=LOCAL_FILES_ONLY)
    mod0 = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY)
    E_base_l32 = mod0.get_input_embeddings().weight.detach().float().cpu().clone()
    W_base_l32 = mod0.get_output_embeddings().weight.detach().float().cpu().clone()
    Vb = E_base_l32.shape[0]
    Vlim = min(Vb, len(tok_l32))
    eos_l = _get_all_base_eos_ids(mod0, tok_l32, Vb)
    pad_id = tok_l32.pad_token_id if isinstance(tok_l32.pad_token_id, int) else eos_l[0]
    del mod0
    clear_mem()

    num_ids = sorted(
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok_l32, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    )
    num_set = set(num_ids)
    sd_ids = [tok_l32.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    U_digit = _build_orthonormal_basis_from_rows(E_base_l32[sd_ids])
    E_ex_num = E_base_l32[num_ids].clone()
    W_ex_num = W_base_l32[num_ids].clone()

    excl = set(num_ids) | set(sd_ids) | set(tok_l32.all_special_ids)
    cand_shared = [
        tid for tid in range(Vlim)
        if tid not in excl and (s := decode_piece_surface_fixed(tok_l32, tid)) and "\ufffd" not in s
    ]
    shared_ids = sorted(random.Random(2028).sample(cand_shared, 4096))

    std_info = build_shuffled_cpt_stream(tok_l32, target_tokens=5_000_000, seed=2028, mix_mode="mixed")
    std_stream = std_info["tokens"]

    M_ein_mednorm, M_ein_raw, M_wu_raw, omp_pack = _build_olmo2_to_llama32_omp16_both(
        tok_l32, E_base_l32, W_base_l32, num_ids, device
    )
    sh_b = omp_pack["sh_b"]
    M_ein_proj = zero_oracle_proj_out_U(M_ein_mednorm, U_digit)

    # Apply exact zero-oracle NormCap (cap_mult=1.0) to donor W_U rows
    W_tmp = W_base_l32.clone()
    W_tmp[num_ids] = M_wu_raw
    W_capped_full, cap_audit = norm_cap_rows(W_tmp, num_ids, sh_b, cap_mult=1.0)
    M_wu_capped = W_capped_full[num_ids].clone()
    med_wu_sh = float(W_base_l32[sh_b].norm(dim=-1).median().item())

    part_c["omp_both_audit"] = omp_pack["audit"]
    part_c["normcap_audit"] = cap_audit
    part_c["model"] = "meta-llama/Llama-3.2-3B-Instruct"
    part_c["donor"] = "allenai/OLMo-2-1124-7B-Instruct"
    part_c["seed"] = 2028
    part_c["n_replaced_tokens"] = len(num_ids)
    print(
        f"  [Full-Swap Init Audit] Raw W_U norm ratios vs base med: med={omp_pack['audit']['raw_wu_med_ratio']:.3f}x, "
        f"p95={omp_pack['audit']['raw_wu_p95_ratio']:.3f}x, max={omp_pack['audit']['raw_wu_max_ratio']:.3f}x "
        f"({cap_audit['n_clamped']}/{len(num_ids)} = {cap_audit['pct_clamped']:.1f}% clamped by NormCap)",
        flush=True,
    )

    num_tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)
    sd_tid_t = torch.tensor(sd_ids, dtype=torch.long, device=device)
    shared_tid_t = torch.tensor(shared_ids, dtype=torch.long, device=device)
    enc_prompts = [tok_l32.encode(p, add_special_tokens=True) for p in p_gsm]

    # 4-step end-to-end full-swap ablation ladder (all BF16 + untied E_in/W_U, replacing BOTH E_in & W_U)
    arm_specs = [
        ("fullswap_raw_bf16_1x", M_ein_mednorm, M_wu_raw, 1.0),
        ("fullswap_normcap_bf16_1x", M_ein_mednorm, M_wu_capped, 1.0),
        ("fullswap_normcap_raw_bf16_10x", M_ein_mednorm, M_wu_capped, 10.0),
        ("fullswap_normcap_proj_bf16_10x", M_ein_proj, M_wu_capped, 10.0),
    ]

    for arm_name, M_ein_init, M_wu_init, lr_mult in arm_specs:
        if arm_name in arms_store and arms_store[arm_name].get("_done"):
            print(f"\n[Z31C {arm_name}] Skipping (already done)", flush=True)
            continue

        print(f"\n{'='*78}\n[Z31C] Starting full-swap arm: {arm_name} (E_in_mult={lr_mult}x)\n{'='*78}", flush=True)
        mod = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY).to(device)
        _untie_embeddings_if_needed(mod)
        with torch.no_grad():
            mod.get_input_embeddings().weight[num_tid_t] = M_ein_init.to(device=device, dtype=torch.bfloat16)
            mod.get_output_embeddings().weight[num_tid_t] = M_wu_init.to(device=device, dtype=torch.bfloat16)

        E_in_num_0 = mod.get_input_embeddings().weight[num_tid_t].detach().float().cpu().clone()
        W_U_num_0 = mod.get_output_embeddings().weight[num_tid_t].detach().float().cpu().clone()
        E_in_sh_0 = mod.get_input_embeddings().weight[shared_tid_t].detach().float().cpu().clone()

        ck_results: Dict[str, Dict] = {}

        def _eval_at(tok_k: int, mean_l: float, el_m: float) -> None:
            with torch.no_grad():
                ev = eval_gsm8k_detailed(
                    mod, enc_prompts, p_gsm, g_gsm,
                    lambda ids: tok_l32.decode(ids, skip_special_tokens=True),
                    eos_l, pad_id, device, don_only_set=num_set,
                    max_new_tokens=384, bs=125,
                )
                cur_wu = mod.get_output_embeddings().weight[num_tid_t].detach().float().cpu()
                wu_ratios = cur_wu.norm(dim=-1) / max(1e-12, med_wu_sh)
                wu_cos_ex = float(F.cosine_similarity(cur_wu, W_ex_num, dim=-1).mean().item())

            geom = _compute_precision_displacement(
                mod, num_tid_t, shared_tid_t, E_in_num_0, W_U_num_0, E_ex_num, E_in_sh_0, U_digit
            )
            upd_b = _updated_basis_metrics(mod, num_tid_t, sd_tid_t, U_digit)
            entry = {
                "tokens": tok_k,
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev["strict_hash_pct"],
                "trunc_pct": ev.get("trunc_pct", 0.0),
                "over_ext_pct": ev.get("over_ext_pct", ev.get("ov5_pct", 0.0)),
                "emitted_don_only_pct": ev.get("emitted_don_only_pct", 0.0),
                "exposed_traj_pct": ev.get("exposed_traj_pct", 0.0),
                "mean_gen_toks": ev.get("mean_gen_toks", 0.0),
                "med_wu_norm_ratio": round(float(wu_ratios.median().item()), 4),
                "max_wu_norm_ratio": round(float(wu_ratios.max().item()), 4),
                "wu_cos_to_exact": round(wu_cos_ex, 5),
                "mean_loss": mean_l,
                "elapsed_min": el_m,
                **geom,
                **upd_b,
                "hits": ev["hits"],
            }
            ck_results[str(tok_k)] = entry
            print(
                f"    [Z31C {arm_name} @ {tok_k/1e6:3.1f}M] acc={ev['acc_pct']:5.1f}% (strict {ev['strict_hash_pct']:4.1f}%) | "
                f"emit={ev.get('emitted_don_only_pct', 0.0):.2f}% (exp={ev.get('exposed_traj_pct', 0.0):.1f}%) | "
                f"WUmax={wu_ratios.max().item():.2f}x | E_dig={geom['E_dig']:.5f} (upd={upd_b['E_dig_updated_basis']:.5f}) | "
                f"dEin={geom['med_ein_num_rel_disp']*100:5.2f}% | {el_m:.1f}m",
                flush=True,
            )

        mod.eval()
        _eval_at(0, 0.0, 0.0)
        run_meta = run_precision_cpt_loop(
            mod=mod,
            stream=std_stream,
            token_checkpoints=[c for c in CKPTS_5M if c > 0],
            eval_cb=_eval_at,
            device=device,
            use_fp32_master=False,
            base_lr=BASE_LR,
            embed_lr_mult=lr_mult,
            total_stream_tokens_for_schedule=len(std_stream),
        )
        arms_store[arm_name] = {
            "embed_lr_mult": lr_mult,
            "run_meta": run_meta,
            "checkpoints": ck_results,
            "_done": True,
        }
        _save(results)
        del mod
        clear_mem()

    # Paired 0M & 5M contrasts across the full-swap ladder
    contrasts = {}
    for ck in ["0", "1000000", "2000000", "5000000"]:
        h_raw1 = arms_store["fullswap_raw_bf16_1x"]["checkpoints"][ck]["hits"]
        h_nc1 = arms_store["fullswap_normcap_bf16_1x"]["checkpoints"][ck]["hits"]
        h_nc10_raw = arms_store["fullswap_normcap_raw_bf16_10x"]["checkpoints"][ck]["hits"]
        h_nc10_proj = arms_store["fullswap_normcap_proj_bf16_10x"]["checkpoints"][ck]["hits"]
        contrasts[ck] = {
            "normcap_1x_vs_raw_1x": {
                "mcnemar": _paired_mcnemar_exact(h_nc1, h_raw1),
                "bootstrap": _paired_bootstrap_ci(h_nc1, h_raw1),
            },
            "full_recipe_vs_raw_1x": {
                "mcnemar": _paired_mcnemar_exact(h_nc10_proj, h_raw1),
                "bootstrap": _paired_bootstrap_ci(h_nc10_proj, h_raw1),
            },
            "full_recipe_vs_normcap_1x": {
                "mcnemar": _paired_mcnemar_exact(h_nc10_proj, h_nc1),
                "bootstrap": _paired_bootstrap_ci(h_nc10_proj, h_nc1),
            },
            "full_recipe_vs_normcap_10x_raw": {
                "mcnemar": _paired_mcnemar_exact(h_nc10_proj, h_nc10_raw),
                "bootstrap": _paired_bootstrap_ci(h_nc10_proj, h_nc10_raw),
            },
        }
    part_c["contrasts"] = contrasts
    part_c["elapsed_sec"] = round(time.time() - t0, 1)
    part_c["_done"] = True
    _save(results)


# =============================================================================
# PART D: Target-Free Code ProjASCII Diagnostic (HumanEval n=164)
# =============================================================================
def run_part_d_code_proj_ascii(
    results: Dict,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    part_d = results.setdefault("part_d_code_proj_ascii", {})
    if part_d.get("_done"):
        print("[SKIP] Part D (Code ProjASCII) already done.", flush=True)
        return

    t0 = time.time()
    print("\n" + "=" * 82, flush=True)
    print("CONTROLS SUITE PART D: Target-Free Code ProjASCII Diagnostic (HumanEval n=164)", flush=True)
    print("=" * 82, flush=True)

    mp_base = resolve_model_id("Qwen/Qwen2.5-Coder-7B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp_base, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp_base, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
    E_base_cpu = E_orig_dev.float().cpu()
    mu_base = E_base_cpu.mean(dim=0)

    # Same 1,100 Python identifier pool used in the Python subspace mediation audit
    he_items = json.loads(HUMANEVAL_164.read_text(encoding="utf-8"))
    code_cnt = Counter()
    with CORPUS_55M.open("r", encoding="utf-8") as f:
        seen_c = 0
        for line in f:
            d = json.loads(line)
            if d.get("src") != "code":
                continue
            for tid in tok.encode(d.get("text", ""), add_special_tokens=False):
                if tid < Vlim:
                    s = decode_piece_surface_fixed(tok, tid) or ""
                    core = s.strip()
                    if s.isascii() and len(core) >= 3 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", core):
                        code_cnt[tid] += 1
            seen_c += 1
            if seen_c >= 1500:
                break
    pool_code_ids = [t for t, _ in code_cnt.most_common(1100)]

    # Cross-family donor: Llama-3.1-8B-Instruct -> Qwen2.5-Coder-7B-Instruct
    mp_don = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
    tok_d = AutoTokenizer.from_pretrained(mp_don, local_files_only=LOCAL_FILES_ONLY)
    mod_d = AutoModelForCausalLM.from_pretrained(mp_don, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY)
    E_d = mod_d.get_input_embeddings().weight.detach().float().cpu()
    del mod_d
    clear_mem()

    Vlim_d = min(E_d.shape[0], len(tok_d))
    b_surf: Dict[str, int] = {}
    for tid in range(Vlim):
        s = decode_piece_surface_fixed(tok, tid)
        if s and s not in b_surf:
            b_surf[s] = tid
    d_surf: Dict[str, int] = {}
    for tid in range(Vlim_d):
        s = decode_piece_surface_fixed(tok_d, tid)
        if s and s not in d_surf:
            d_surf[s] = tid

    # Filter to exact-surface-matched code identifiers in donor vocabulary
    code_ids = [tid for tid in pool_code_ids if decode_piece_surface_fixed(tok, tid) in d_surf]
    code_set = set(code_ids)
    code_surfs = [decode_piece_surface_fixed(tok, tid) for tid in code_ids]

    # Build shared anchors excluding target code_ids (zero test-text leakage!)
    sh_b, sh_d = [], []
    for s, btid in b_surf.items():
        if btid in code_set:
            continue
        dtid = d_surf.get(s)
        if dtid is not None:
            sh_b.append(btid)
            sh_d.append(dtid)

    q_d = [d_surf[s] for s in code_surfs]
    E_gt_c = E_base_cpu[code_ids].clone()
    M_fvt_c, U_const_c = build_fvt_char_mean_rows(tok, E_base_cpu, code_ids)

    M_omp_raw, _, omp_audit = compute_iterative_omp_matrix(
        E_d[q_d], E_d[sh_d], E_base_cpu[sh_b], None, device, k_omp=16
    )
    med_base_norm = float(E_base_cpu.norm(dim=-1).median().item())
    M_omp_med = F.normalize(M_omp_raw, dim=-1) * med_base_norm
    M_omp_proj = zero_oracle_proj_out_U(M_omp_med, U_const_c)
    M_omp_basec = _basec_proj_out_U(M_omp_med, U_const_c, mu_base)
    M_fvt_proj = zero_oracle_proj_out_U(M_fvt_c, U_const_c)

    print(
        f"  [Code Pool] matched={len(code_ids)}/{len(pool_code_ids)} | shared_anchors={len(sh_b)} | "
        f"U_const_ascii rank={U_const_c.shape[1]}",
        flush=True,
    )

    he_prompts = []
    for it in he_items:
        stub = it["prompt"]
        msg = [{
            "role": "user",
            "content": f"Complete the following Python function. Output ONLY valid Python code inside ```python ... ```.\n\n```python\n{stub}\n```",
        }]
        ptxt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        he_prompts.append(tok.encode(ptxt, add_special_tokens=False))

    def _eval_code_mat(tag: str, M_mat: torch.Tensor) -> Dict:
        outs = eval_locked_generic_text(
            mod, tok, he_prompts, code_ids, E_orig_dev, M_mat, eos_set, pad_id, device, max_new_tokens=256, bs=41
        )
        hits = []
        for out_txt, it in zip(outs, he_items):
            code = extract_python_code(out_txt, it["prompt"])
            test_code = it["test"] + f"\ncheck({it['entry_point']})\n"
            st = run_python_unit_test(code, test_code, timeout_sec=3.0)
            hits.append(1 if str(st).upper() == "PASS" else 0)
        cos_ex = round(float(F.cosine_similarity(M_mat, E_gt_c, dim=-1).mean().item()), 4)
        e_uc = round(float(energy_in_subspace_raw(M_mat, U_const_c)), 5)
        coll = compute_collision_geometry_stats(M_mat, code_surfs, is_numeric=False)
        pass1 = round(float(np.mean(hits) * 100.0), 2)
        print(
            f"  [Code {tag:18s}] Pass@1={pass1:5.1f}% | cos={cos_ex:.4f} | E_Uc={e_uc:.4f} | "
            f"NNcos={coll['mean_nn_cos']:.3f} (frac>.99={coll['frac_nn_gt_099']:.1f}%)",
            flush=True,
        )
        return {
            "n": len(hits),
            "pass1_pct": pass1,
            "cos_to_exact": cos_ex,
            "E_U_const": e_uc,
            "collision_stats": coll,
            "hits": hits,
        }

    ev_exact = _eval_code_mat("exact", E_gt_c)
    ev_fvt = _eval_code_mat("piece_mean_raw", M_fvt_c)
    ev_fvt_proj = _eval_code_mat("piece_mean_proj", M_fvt_proj)
    ev_omp = _eval_code_mat("omp16_raw", M_omp_med)
    ev_omp_proj = _eval_code_mat("omp16_proj_ascii", M_omp_proj)
    ev_omp_basec = _eval_code_mat("omp16_basec_ascii", M_omp_basec)

    part_d.update({
        "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "donor_model": "meta-llama/Llama-3.1-8B-Instruct",
        "n_pool": len(pool_code_ids),
        "n_matched_code_ids": len(code_ids),
        "n_shared_anchors": len(sh_b),
        "U_const_ascii_rank": int(U_const_c.shape[1]),
        "omp_audit": omp_audit,
        "conditions": {
            "exact": strip_hits(ev_exact),
            "piece_mean_raw": strip_hits(ev_fvt),
            "piece_mean_proj_ascii": strip_hits(ev_fvt_proj),
            "omp16_raw": strip_hits(ev_omp),
            "omp16_proj_ascii": strip_hits(ev_omp_proj),
            "omp16_basec_ascii": strip_hits(ev_omp_basec),
        },
        "contrasts": {
            "omp16_proj_vs_raw": {
                "mcnemar": _paired_mcnemar_exact(ev_omp_proj["hits"], ev_omp["hits"]),
                "bootstrap": _paired_bootstrap_ci(ev_omp_proj["hits"], ev_omp["hits"]),
            },
            "omp16_basec_vs_raw": {
                "mcnemar": _paired_mcnemar_exact(ev_omp_basec["hits"], ev_omp["hits"]),
                "bootstrap": _paired_bootstrap_ci(ev_omp_basec["hits"], ev_omp["hits"]),
            },
            "fvt_proj_vs_raw": {
                "mcnemar": _paired_mcnemar_exact(ev_fvt_proj["hits"], ev_fvt["hits"]),
                "bootstrap": _paired_bootstrap_ci(ev_fvt_proj["hits"], ev_fvt["hits"]),
            },
        },
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    })
    _save(results)
    del mod, tok, E_orig_dev
    clear_mem()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", type=str, default="31A,31B,31C,31D")
    parser.add_argument("--bs", type=int, default=125)
    args = parser.parse_args()

    wanted = {p.strip().upper() for p in args.parts.split(",") if p.strip()}
    device = torch.device("cuda")
    dtype = torch.bfloat16

    results = _load()
    gsm_all = load_full_gsm8k_1319()

    t_all = time.time()
    if "31A" in wanted:
        run_part_a_olmo2_phase_transition(results, gsm_all, OLMO_COSINES, DEFAULT_SEEDS, device, dtype, bs_e=args.bs)
    if "31B" in wanted:
        run_part_b_fp32_10x_and_swap(results, gsm_all, device)
    if "31C" in wanted:
        run_part_c_full_swap_ein_wu_cpt(results, gsm_all, device)
    if "31D" in wanted:
        run_part_d_code_proj_ascii(results, device, dtype)

    results["suite_total_elapsed_min"] = round((time.time() - t_all) / 60.0, 2)
    _save(results)
    print(f"\nALL REQUESTED CONTROLS SUITE PARTS DONE in {results['suite_total_elapsed_min']:.1f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
