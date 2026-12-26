#!/usr/bin/env python3
"""
Deployable Zero-Oracle Warm-Start Recipe, Causal W_U Norm-Calibration,
         2nd Reverse Family (Mistral-v0.3), and Systematic OOD Format Gate Audit
================================================================================
Output-head norm control (NormCap), target-free ProjDigit, and format controls (--parts A B C):

  PART A (~18 min): Causal W_U Norm-Calibration Proof & 2nd Reverse Backbone Family
    - (A1) Qwen2.5-7B -> Llama-3.1Tok (Reverse GSM8K n=250):
           Measure exact W_U donor-only row L2 norm ratios (mean/p95/max vs base median)
           for all 5 initializers, and test 1-line ZERO-ORACLE W_U Norm-Calibration
           on unconstrained OMP-16 and Anchor Ridge (causally testing if oversized W_U
           norms drive self-triggered donor-only emission!).
    - (A2) Llama-3.1-8B -> Qwen2.5Tok (Forward MGSM-zh B=1.1k n=250):
           Measure W_U norm ratios & test 1-line W_U Norm-Calibration on Full OMP-16
           (testing if it eliminates the 9.59% / 37.2% spurious self-triggering!).
    - (A3) Mistral-7B-Instruct-v0.3 (SP32k, 1-digit) -> Llama-3.1Tok (Reverse GSM8K n=250):
           Replicate the unified 5-initializer x 3-mode (FB-only, Full, Full+NormCal W_U)
           fairness matrix on a second single-digit model family!

  PART B (~30 min): 100% Zero-Oracle Deployable DeCollide-U_digit Algorithm
    - ZERO oracle E_ex anywhere! Uses ONLY U_digit = orth(E_base['0'..'9']) (rank 10).
    - (B1) Frozen cross-model OLMo-2 (cl100k) -> Llama-3.1-8B (99,144 non-numeric anchors):
           Compare Raw vs Zero-Oracle ProjDigit vs Zero-Oracle RotDigit (3 seeds) vs
           Oracle-Residual Shared-Rot on BOTH:
             (i)  Real zero-oracle Iterative OMP-16 (numeric-only) & Anchor Ridge-16;
             (ii) Real zero-oracle JOINT Mixed-Class OMP-16 (1.1k numeric + 1.1k lexical,
                  ZERO E_ex on either class!), testing Uniform Raw vs Uniform Rot vs
                  Zero-Oracle Class-Selective DeCollide (regex-routed to multi-digit only!).
    - (B2) End-to-End Full-Parameter Warm-Start CPT (Llama-3.2-3B, 0 -> 5M unique tokens):
           Initialize 1,100 multi-digit rows with 100% zero-oracle OLMo-2 -> Llama-3.2-3B
           OMP-16 (ZERO E_ex!), comparing Raw OMP-16 vs Zero-Oracle ProjDigit(OMP-16) vs
           Zero-Oracle RotDigit(OMP-16) across 0M, 0.5M, 1M, 2M, 5M tokens!

  PART C (~4 min): Systematic 400-Item OOD Format Gate Failure & False-Trigger Audit
    - Evaluates Llama-3.1-8B strict-donor calibrated gate on 4 unseen formats
      (100 x 4-digit, 100 x decimals, 100 x negatives, 100 x comma-grouped integers)
      reporting exact step-clearance, premature-stop, over-extension/false-trigger, and EM.
"""
from __future__ import annotations

import argparse
import gc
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

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.model_registry import LOCAL_FILES_ONLY
from cpt_bridge import DEFAULT_CORPUS, build_cpt_token_stream_generic, build_shared_haar_rotated_matrix, eval_gsm8k_detailed, residual_energy_in_subspace, run_chunked_cpt_loop
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem, compute_iterative_omp_matrix
from fairness_mediation_and_phi4_cpt import build_targeted_subspace_mediation, compute_weights_only_U_L0_any, make_random_orthonormal_basis


def _build_orthonormal_basis_from_rows(rows: torch.Tensor, tol: float = 1e-5) -> torch.Tensor:
    """Return orthonormal column basis [d, r] spanning the row vectors in `rows` [m, d]."""
    X = rows.detach().float().cpu()
    _, S, Vh = torch.linalg.svd(X, full_matrices=False)
    r = int((S > tol * S[0].clamp_min(1e-12)).sum().item()) if S.numel() > 0 else 0
    return Vh[: max(1, r)].T.contiguous()

OUT_JSON = OUT_DIR / "normcap_dial_and_projdigit_results.json"


def _save(res: Dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_JSON)


def zero_oracle_proj_out_U(M: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """
    100% ZERO-ORACLE subspace de-collision (ProjDigit):
    Project M orthogonal to orthonormal basis U [d, k] and restore original L2 row norms.
    """
    dt = M.dtype
    dev = M.device
    Mf = M.float().cpu()
    Uf = U.float().cpu()
    norms = Mf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    M_perp = Mf - (Mf @ Uf) @ Uf.T
    M_out = F.normalize(M_perp, dim=-1) * norms
    return M_out.to(device=dev, dtype=dt)


def zero_oracle_rot_in_U(M: torch.Tensor, U: torch.Tensor, seed: int = 2027) -> torch.Tensor:
    """
    100% ZERO-ORACLE subspace rotation (RotDigit):
    Decompose M = M_par (in U) + M_perp (orthogonal to U).
    Rotate ONLY M_par via a Haar orthogonal Q into U^perp while preserving exact
    ||M_par||, ||M_perp||, and ||M|| (and ZERO access to exact target embeddings!).
    """
    dt = M.dtype
    dev = M.device
    Mf = M.float().cpu()
    Uf = U.float().cpu()
    norms = Mf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    M_par = (Mf @ Uf) @ Uf.T
    M_perp = Mf - M_par
    par_norm = M_par.norm(dim=-1, keepdim=True)
    d = Mf.shape[1]
    gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
    A = torch.randn((d, d), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    s = torch.sign(torch.diag(R))
    s[s == 0] = 1.0
    Q = (Q * s.unsqueeze(0)).float()
    M_par_rot = M_par @ Q.T
    M_par_rot = M_par_rot - (M_par_rot @ Uf) @ Uf.T
    M_par_rot = F.normalize(M_par_rot, dim=-1) * par_norm
    M_out = F.normalize(M_perp + M_par_rot, dim=-1) * norms
    return M_out.to(device=dev, dtype=dt)


def energy_in_subspace_raw(M: torch.Tensor, U: torch.Tensor) -> float:
    """Mean fraction of raw vector energy ||M||^2 lying inside orthonormal basis U [d, k]."""
    Mf = F.normalize(M.detach().float().cpu(), dim=-1)
    Uf = U.detach().float().cpu()
    return round(float((Mf @ Uf).pow(2).sum(dim=-1).mean().item()), 5)


def norm_calibrate_rows(W_full: torch.Tensor, donor_only_ids: Sequence[int], base_shared_ids: Sequence[int]) -> Tuple[torch.Tensor, Dict]:
    """
    1-line ZERO-ORACLE W_U Norm-Calibration:
    Scale every donor-only output-head row W_U[t] to match the median L2 norm of shared base rows.
    """
    W_cal = W_full.clone()
    sh_norms = W_full[list(base_shared_ids)].float().norm(dim=-1)
    med_base = float(sh_norms.median().item())
    d_idx = torch.tensor(list(donor_only_ids), dtype=torch.long, device=W_full.device)
    d_rows = W_full[d_idx].float()
    d_norms = d_rows.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ratios = (d_norms.squeeze(-1) / max(1e-12, med_base))
    stats = {
        "med_base_norm": round(med_base, 5),
        "donor_ratio_mean": round(float(ratios.mean().item()), 4),
        "donor_ratio_p95": round(float(torch.quantile(ratios, 0.95).item()), 4),
        "donor_ratio_max": round(float(ratios.max().item()), 4),
        "frac_gt_1p5x": round(float((ratios > 1.5).float().mean().item()), 4),
        "frac_gt_2p0x": round(float((ratios > 2.0).float().mean().item()), 4),
    }
    W_cal[d_idx] = (d_rows / d_norms * med_base).to(W_full.dtype)
    return W_cal, stats


def norm_cap_rows(W_full: torch.Tensor, donor_only_ids: Sequence[int], base_shared_ids: Sequence[int], cap_mult: float = 1.0) -> Tuple[torch.Tensor, Dict]:
    """
    1-line ZERO-ORACLE W_U Norm-Cap (tail clamping ONLY):
    Clamp donor-only W_U rows whose L2 norm exceeds `cap_mult * median_base_norm`,
    WITHOUT boosting smaller rows upward!
    """
    W_cap = W_full.clone()
    sh_norms = W_full[list(base_shared_ids)].float().norm(dim=-1)
    med_base = float(sh_norms.median().item())
    cap = cap_mult * med_base
    d_idx = torch.tensor(list(donor_only_ids), dtype=torch.long, device=W_full.device)
    d_rows = W_full[d_idx].float()
    d_norms = d_rows.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = torch.clamp(cap / d_norms, max=1.0)
    n_clamped = int((d_norms.squeeze(-1) > cap).sum().item())
    W_cap[d_idx] = (d_rows * scale).to(W_full.dtype)
    return W_cap, {"med_base_norm": round(med_base, 5), "cap_mult": cap_mult, "n_clamped": n_clamped, "pct_clamped": round(100.0 * n_clamped / max(1, len(donor_only_ids)), 2)}


# =============================================================================
# PART A: CAUSAL W_U NORM-CALIBRATION + 2ND REVERSE FAMILY (MISTRAL-v0.3)
# =============================================================================
def run_wu_norm_and_mistral(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    import datasets as hf_datasets
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import _token_str_map_fixed, decode_piece_surface_fixed
    from core.initializers import apply_transplant_to_model
    from core.experiment_utils import build_omp_fixed
    from core.tokenizer_utils import _build_htok_from_pids
    from core.experiment_utils import _generate_standard_ids
    from core.experiment_utils import _audit_gsm8k_ids
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.experiment_utils import GSM_PROMPT_FMT, load_full_gsm8k_1319
    from core.eval_harness import extract_gsm8k_gold, norm_num
    from core.tokenizer_utils import _get_single_digit_map
    from core.experiment_utils import build_focus_fixed
    from exact_weight_and_nonmath import MGSM_ZH_PROMPT_FMT

    print("\n" + "=" * 78, flush=True)
    print("PART A: CAUSAL W_U NORM-CALIBRATION & 2ND REVERSE FAMILY (MISTRAL-v0.3)", flush=True)
    print("=" * 78, flush=True)

    part_a = results.get("wu_norm_and_mistral", {})
    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    def _trim_ram():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def _build_5_initializers(base_name: str, donor_name: str, need_focus: bool = True):
        """Build exact matched 5 initializers (E_in & W_U) for any (base -> donor) pair with minimal CPU RAM."""
        b_mod_r, b_tok, d_tok, tm_r, extra_d = build_omp_fixed(base_name, donor_name, device, dtype)
        if need_focus:
            del b_mod_r
            _trim_ram()
            b_mod_f, _, _, tm_f, _ = build_focus_fixed(base_name, donor_name, device, dtype)
            b_mod_dev = b_mod_f.to(device).eval()
            focus_in = tm_f.new_in.float().clone()
            focus_out = tm_f.new_out.float().clone()
            del tm_f
            _trim_ram()
        else:
            b_mod_dev = b_mod_r.to(device).eval()
            focus_in = None
            focus_out = None
            _trim_ram()

        V_d = tm_r.donor_vocab_size
        V_b = tm_r.E_b_in.shape[0]
        b_map = _token_str_map_fixed(b_tok, V_b)
        d_map = _token_str_map_fixed(d_tok, V_d)
        shared_d_ids = [did for s, did in d_map.items() if s in b_map]
        shared_set = set(shared_d_ids)
        donor_only_ids = [did for did in range(V_d) if did not in shared_set and did not in set(tm_r.eos_stop_ids)]
        donor_only_set = set(donor_only_ids)

        # Build true iterative OMP (k=16) over shared anchors for donor_only_ids
        sh_strs = [s for s in d_map if s in b_map]
        sh_d_t = torch.tensor([d_map[s] for s in sh_strs], dtype=torch.long)
        sh_b_t = torch.tensor([b_map[s] for s in sh_strs], dtype=torch.long)

        Y_don = tm_r.E_d_in[donor_only_ids].float().cpu()
        A_don = tm_r.E_d_in[sh_d_t].float().cpu()
        A_base_in = tm_r.E_b_in[sh_b_t].float().cpu()
        A_base_out = tm_r.E_b_out[sh_b_t].float().cpu()
        E_omp_rows, W_omp_rows, omp_aud = compute_iterative_omp_matrix(
            Y_don, A_don, A_base_in, A_base_out, device, k_omp=16
        )
        del Y_don, A_don, A_base_in, A_base_out
        clear_mem()

        # Piece Mean (FVT) for donor_only_ids
        E_mean = tm_r.new_in.float().clone()
        W_mean = tm_r.new_out.float().clone()
        b_e = tm_r.E_b_in.float().cpu()
        b_w = tm_r.E_b_out.float().cpu()
        for did in donor_only_ids:
            s = decode_piece_surface_fixed(d_tok, did)
            cids = b_tok.encode(s, add_special_tokens=False) if s else []
            cids = [c for c in cids if c < V_b]
            if cids:
                E_mean[did] = b_e[cids].mean(dim=0)
                W_mean[did] = b_w[cids].mean(dim=0)
            else:
                E_mean[did] = b_e.mean(dim=0)
                W_mean[did] = b_w.mean(dim=0)

        # Random Gaussian (norm-matched to median base norm)
        E_rand = tm_r.new_in.float().clone()
        W_rand = tm_r.new_out.float().clone()
        gen = torch.Generator(device="cpu").manual_seed(2027)
        med_e = float(b_e[sh_b_t].norm(dim=-1).median().item())
        med_w = float(b_w[sh_b_t].norm(dim=-1).median().item())
        rn_e = F.normalize(torch.randn((len(donor_only_ids), E_rand.shape[1]), generator=gen), dim=-1) * med_e
        rn_w = F.normalize(torch.randn((len(donor_only_ids), W_rand.shape[1]), generator=gen), dim=-1) * med_w
        d_t = torch.tensor(donor_only_ids, dtype=torch.long)
        E_rand[d_t] = rn_e
        W_rand[d_t] = rn_w

        E_omp = tm_r.new_in.float().clone()
        W_omp = tm_r.new_out.float().clone()
        E_omp[d_t] = E_omp_rows.float()
        W_omp[d_t] = W_omp_rows.float()

        # Preserve exact EOS rows across all 5 initializers
        eos_set_r = set(tm_r.eos_stop_ids)
        def _keep_eos(Em_c, Wm_c):
            for eid in eos_set_r:
                if eid < Em_c.shape[0]:
                    Em_c[eid] = tm_r.new_in[eid].float()
                    Wm_c[eid] = tm_r.new_out[eid].float()
            return Em_c, Wm_c

        inits = {
            "piece_mean": _keep_eos(E_mean, W_mean),
            "random": _keep_eos(E_rand, W_rand),
            "omp16": _keep_eos(E_omp, W_omp),
            "anchor_ridge": _keep_eos(tm_r.new_in.float().clone(), tm_r.new_out.float().clone()),
        }
        if focus_in is not None and focus_out is not None:
            inits["focus"] = _keep_eos(focus_in, focus_out)
        return b_mod_dev, b_tok, d_tok, tm_r, extra_d, shared_d_ids, donor_only_ids, donor_only_set, inits, omp_aud

    # -------------------------------------------------------------------------
    # (A1) Qwen2.5-7B -> Llama-3.1Tok: W_U Norm Ratios + Causal Norm-Calibration
    # -------------------------------------------------------------------------
    if not part_a.get("a1_qwen25_wu_norm_causality", {}).get("_done"):
        t0 = time.time()
        print("\n--- [A1] Qwen2.5-7B -> Llama-3.1Tok: W_U Norm Audit & Causal Norm-Calibration ---", flush=True)
        b_name = "Qwen/Qwen2.5-7B-Instruct"
        d_name = "meta-llama/Llama-3.1-8B-Instruct"
        b_mod_dev, b_tok, d_tok, tm_r, extra_d, sh_ids, don_ids, don_set, inits, omp_aud = _build_5_initializers(b_name, d_name)
        E_nat_dev = tm_r.E_b_in.to(device=device, dtype=dtype)
        mod_t, off = apply_transplant_to_model(b_mod_dev, tm_r, device, protected_base_ids=[])
        del b_mod_dev
        clear_mem()
        ht = _build_htok_from_pids(d_tok, b_tok, tm_r, extra_d, {}, [], off)
        eos_d = tm_r.eos_stop_ids
        b_pad = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else b_tok.eos_token_id
        # Native Prompt protocol (Table 8B)
        enc_nat = [b_tok.encode(p, add_special_tokens=True) for p in p_gsm]

        norm_stats = {}
        cal_evals = {}
        hits_map = {}

        def _eval_pair(E_m: torch.Tensor, W_m: torch.Tensor) -> Tuple[Dict, List[int]]:
            with torch.no_grad():
                mod_t.get_input_embeddings().weight.copy_(E_m.to(device=device, dtype=dtype))
                mod_t.get_output_embeddings().weight.copy_(W_m.to(device=device, dtype=dtype))
            ev = eval_gsm8k_detailed(
                mod_t, enc_nat, p_gsm, g_gsm, ht.decode, eos_d, b_pad, device,
                don_only_set=don_set, prompt_embed_table=E_nat_dev, max_new_tokens=320, bs=125
            )
            rec = {
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev["strict_hash_pct"],
                "donor_only_emit_pct": ev.get("emitted_don_only_pct", 0.0),
                "traj_exposed_pct": ev.get("exposed_traj_pct", 0.0),
            }
            return rec, ev["hits"]

        for iname, (Em, Wm) in inits.items():
            W_cal, nst = norm_calibrate_rows(Wm, don_ids, sh_ids)
            norm_stats[iname] = nst
            print(f"  [A1 Norm Audit | {iname:12s}] ratio_mean={nst['donor_ratio_mean']:.2f}x p95={nst['donor_ratio_p95']:.2f}x max={nst['donor_ratio_max']:.2f}x (>2x: {100*nst['frac_gt_2p0x']:.1f}%)", flush=True)
            if iname in ("piece_mean", "omp16", "anchor_ridge"):
                r_raw, h_raw = _eval_pair(Em, Wm)
                cal_evals[f"{iname}_full_raw"] = r_raw
                hits_map[f"{iname}_full_raw"] = h_raw
                print(f"    [A1 Full RAW     | {iname:12s}] Acc={r_raw['acc_pct']:5.1f}% | EmDon={r_raw['donor_only_emit_pct']:6.3f}% | Traj={r_raw['traj_exposed_pct']:5.1f}%", flush=True)
                if iname in ("omp16", "anchor_ridge"):
                    r_cal, h_cal = _eval_pair(Em, W_cal)
                    cal_evals[f"{iname}_full_wu_normcal"] = r_cal
                    hits_map[f"{iname}_full_wu_normcal"] = h_cal
                    mc = _paired_mcnemar_exact(h_cal, h_raw)
                    cal_evals[f"mcnemar_{iname}_cal_vs_raw"] = mc
                    print(f"    [A1 Full NORMCAL | {iname:12s}] Acc={r_cal['acc_pct']:5.1f}% ({mc['diff_pp']:+.1f}pp, p={mc['mcnemar_p']:.2e}) | EmDon={r_cal['donor_only_emit_pct']:6.3f}% | Traj={r_cal['traj_exposed_pct']:5.1f}%", flush=True)

        part_a["a1_qwen25_wu_norm_causality"] = {
            "pair": "Qwen2.5-7B -> Llama-3.1Tok (Reverse GSM8K n=250, bs=125)",
            "wu_norm_stats": norm_stats,
            "evals": cal_evals,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["wu_norm_and_mistral"] = part_a
        _save(results)
        del mod_t, inits
        clear_mem()

    # -------------------------------------------------------------------------
    # (A1b) Causal Exposure Dial on Qwen2.5 -> Llama-3.1Tok: NormCap (<=1.0x) vs NormForce (=1.0x)
    # -------------------------------------------------------------------------
    if not part_a.get("a1b_qwen25_normcap_exposure_dial", {}).get("_done"):
        t0 = time.time()
        print("\n--- [A1b] Qwen2.5-7B -> Llama-3.1Tok: Causal Exposure Dial (NormCap <=1.0x & PieceMean Force=1.0x) ---", flush=True)
        b_name = "Qwen/Qwen2.5-7B-Instruct"
        d_name = "meta-llama/Llama-3.1-8B-Instruct"
        b_mod_dev, b_tok, d_tok, tm_r, extra_d, sh_ids, don_ids, don_set, inits, _ = _build_5_initializers(b_name, d_name, need_focus=False)
        E_nat_dev = tm_r.E_b_in.to(device=device, dtype=dtype)
        mod_t, off = apply_transplant_to_model(b_mod_dev, tm_r, device, protected_base_ids=[])
        del b_mod_dev
        clear_mem()
        ht = _build_htok_from_pids(d_tok, b_tok, tm_r, extra_d, {}, [], off)
        eos_d = tm_r.eos_stop_ids
        b_pad = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else b_tok.eos_token_id
        enc_nat = [b_tok.encode(p, add_special_tokens=True) for p in p_gsm]

        def _eval_a1b(Em: torch.Tensor, Wm: torch.Tensor) -> Tuple[Dict, List[int]]:
            n_r = min(mod_t.get_input_embeddings().weight.shape[0], Em.shape[0])
            with torch.no_grad():
                mod_t.get_input_embeddings().weight[:n_r].copy_(Em[:n_r].to(device=device, dtype=dtype))
                mod_t.get_output_embeddings().weight[:n_r].copy_(Wm[:n_r].to(device=device, dtype=dtype))
            ev = eval_gsm8k_detailed(
                mod_t, enc_nat, p_gsm, g_gsm, ht.decode, eos_d, b_pad, device,
                don_only_set=don_set, prompt_embed_table=E_nat_dev, max_new_tokens=320, bs=125
            )
            return {
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev["strict_hash_pct"],
                "donor_only_emit_pct": ev.get("emitted_don_only_pct", 0.0),
                "traj_exposed_pct": ev.get("exposed_traj_pct", 0.0),
            }, ev["hits"]

        dial = {}
        for iname in ("piece_mean", "omp16", "anchor_ridge"):
            Em, Wm = inits[iname]
            r_raw, h_raw = _eval_a1b(Em, Wm)
            W_cap, cap_st = norm_cap_rows(Wm, don_ids, sh_ids, cap_mult=1.0)
            r_cap, h_cap = _eval_a1b(Em, W_cap)
            W_frc, _ = norm_calibrate_rows(Wm, don_ids, sh_ids)
            r_frc, h_frc = _eval_a1b(Em, W_frc)
            dial[iname] = {
                "raw": r_raw,
                "norm_cap_1x": r_cap,
                "norm_force_1x": r_frc,
                "cap_stats": cap_st,
                "mcnemar_cap_vs_raw": _paired_mcnemar_exact(h_cap, h_raw),
                "mcnemar_force_vs_raw": _paired_mcnemar_exact(h_frc, h_raw),
            }
            print(
                f"  [A1b Dial | {iname:12s}] NormCap<=1x: {r_cap['acc_pct']:5.1f}% (Em {r_cap['donor_only_emit_pct']:5.2f}%, Tr {r_cap['traj_exposed_pct']:5.1f}%) | "
                f"Raw: {r_raw['acc_pct']:5.1f}% (Em {r_raw['donor_only_emit_pct']:5.2f}%, Tr {r_raw['traj_exposed_pct']:5.1f}%) | "
                f"Force=1x: {r_frc['acc_pct']:5.1f}% (Em {r_frc['donor_only_emit_pct']:5.2f}%, Tr {r_frc['traj_exposed_pct']:5.1f}%)",
                flush=True,
            )

        part_a["a1b_qwen25_normcap_exposure_dial"] = {
            "pair": "Qwen2.5-7B -> Llama-3.1Tok (Single-Model Exposure Dial, n=250)",
            "dial": dial,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["wu_norm_and_mistral"] = part_a
        _save(results)
        del mod_t, inits
        clear_mem()

    # -------------------------------------------------------------------------
    # (A2) Forward Llama-3.1-8B -> Qwen2.5Tok MGSM-zh (B=1.1k): OMP-16 W_U NormCap & Force
    # -------------------------------------------------------------------------
    if not part_a.get("a2_fwd_mgsmzh_wu_normcal", {}).get("_done"):
        t0 = time.time()
        print("\n--- [A2] Forward Llama-3.1-8B -> Qwen2.5Tok MGSM-zh: OMP-16 W_U Norm-Calibration ---", flush=True)
        b_name = "meta-llama/Llama-3.1-8B-Instruct"
        d_name = "Qwen/Qwen2.5-7B-Instruct"
        b_mod_dev, b_tok, d_tok, tm_r, extra_d, sh_ids, don_ids, don_set, inits, _ = _build_5_initializers(b_name, d_name, need_focus=False)
        Vb = tm_r.E_b_in.shape[0]
        num_pids = [
            tid for tid in range(min(Vb, len(b_tok)))
            if (s := decode_piece_surface_fixed(b_tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
        ][:1100]
        mod_t, off = apply_transplant_to_model(b_mod_dev, tm_r, device, protected_base_ids=num_pids)
        del b_mod_dev
        clear_mem()
        id_to_str = {tid: decode_piece_surface_fixed(b_tok, tid) for tid in num_pids}
        ht = _build_htok_from_pids(d_tok, b_tok, tm_r, extra_d, id_to_str, num_pids, off)
        eos_d = tm_r.eos_stop_ids
        pad_d = d_tok.pad_token_id if isinstance(d_tok.pad_token_id, int) else eos_d[0]

        mgsm_ds = hf_datasets.load_dataset("juletxara/mgsm", "zh", split="test")
        p_zh = [MGSM_ZH_PROMPT_FMT.format(q=mgsm_ds[i]["question"]) for i in range(250)]
        g_zh = [norm_num(str(mgsm_ds[i]["answer_number"])) for i in range(250)]
        enc_zh = [ht.encode(p) for p in p_zh]

        V_d = tm_r.donor_vocab_size
        E_prot = mod_t.get_input_embeddings().weight.detach()[off : off + len(num_pids)].clone()
        W_prot = mod_t.get_output_embeddings().weight.detach()[off : off + len(num_pids)].clone()

        norm_stats_a2 = {}
        evals_a2 = {}
        hits_a2 = {}

        def _eval_zh(Em: torch.Tensor, Wm: torch.Tensor) -> Tuple[Dict, List[int]]:
            n_r = min(off, Em.shape[0])
            with torch.no_grad():
                mod_t.get_input_embeddings().weight[:n_r].copy_(Em[:n_r].to(device=device, dtype=dtype))
                mod_t.get_output_embeddings().weight[:n_r].copy_(Wm[:n_r].to(device=device, dtype=dtype))
                mod_t.get_input_embeddings().weight[off : off + len(num_pids)].copy_(E_prot)
                mod_t.get_output_embeddings().weight[off : off + len(num_pids)].copy_(W_prot)
            ev = eval_gsm8k_detailed(
                mod_t, enc_zh, p_zh, g_zh, ht.decode, eos_d, pad_d, device,
                don_only_set=don_set, max_new_tokens=320, bs=125
            )
            return {
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev["strict_hash_pct"],
                "donor_only_emit_pct": ev.get("emitted_don_only_pct", 0.0),
                "traj_exposed_pct": ev.get("exposed_traj_pct", 0.0),
            }, ev["hits"]

        for iname, (Em, Wm) in inits.items():
            W_cal, nst = norm_calibrate_rows(Wm, don_ids, sh_ids)
            W_cap, cap_st = norm_cap_rows(Wm, don_ids, sh_ids, cap_mult=1.0)
            norm_stats_a2[iname] = nst
            print(f"  [A2 Norm Audit | {iname:12s}] ratio_mean={nst['donor_ratio_mean']:.2f}x p95={nst['donor_ratio_p95']:.2f}x max={nst['donor_ratio_max']:.2f}x", flush=True)
            if iname == "omp16":
                r_raw, h_raw = _eval_zh(Em, Wm)
                r_cap, h_cap = _eval_zh(Em, W_cap)
                r_cal, h_cal = _eval_zh(Em, W_cal)
                evals_a2["omp16_full_raw"] = r_raw
                evals_a2["omp16_full_wu_normcap"] = r_cap
                evals_a2["omp16_full_wu_normforce"] = r_cal
                evals_a2["omp16_cap_stats"] = cap_st
                evals_a2["mcnemar_omp16_cap_vs_raw"] = _paired_mcnemar_exact(h_cap, h_raw)
                evals_a2["mcnemar_omp16_force_vs_raw"] = _paired_mcnemar_exact(h_cal, h_raw)
                print(f"    [A2 OMP-16 RAW      ] Acc={r_raw['acc_pct']:5.1f}% | EmDon={r_raw['donor_only_emit_pct']:6.3f}% | Traj={r_raw['traj_exposed_pct']:5.1f}%", flush=True)
                print(f"    [A2 OMP-16 NORMCAP  ] Acc={r_cap['acc_pct']:5.1f}% | EmDon={r_cap['donor_only_emit_pct']:6.3f}% | Traj={r_cap['traj_exposed_pct']:5.1f}%", flush=True)
                print(f"    [A2 OMP-16 NORMFORCE] Acc={r_cal['acc_pct']:5.1f}% | EmDon={r_cal['donor_only_emit_pct']:6.3f}% | Traj={r_cal['traj_exposed_pct']:5.1f}%", flush=True)

        part_a["a2_fwd_mgsmzh_wu_normcal"] = {
            "pair": "Llama-3.1-8B -> Qwen2.5Tok (Forward MGSM-zh B=1.1k, n=250, bs=125)",
            "wu_norm_stats": norm_stats_a2,
            "evals": evals_a2,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["wu_norm_and_mistral"] = part_a
        _save(results)
        del mod_t, inits
        clear_mem()

    # -------------------------------------------------------------------------
    # (A3) 2nd Single-Digit Reverse Family: Mistral-7B-v0.3 -> Llama-3.1Tok (5x3)
    # -------------------------------------------------------------------------
    if not part_a.get("a3_mistral_v03_reverse_5x3", {}).get("_done"):
        t0 = time.time()
        print("\n--- [A3] 2nd Reverse Family: Mistral-7B-Instruct-v0.3 -> Llama-3.1Tok (5x3 Fairness Matrix) ---", flush=True)
        b_name = "mistralai/Mistral-7B-Instruct-v0.3"
        d_name = "meta-llama/Llama-3.1-8B-Instruct"
        b_mod_dev, b_tok, d_tok, tm_r, extra_d, sh_ids, don_ids, don_set, inits, omp_aud = _build_5_initializers(b_name, d_name)
        # Native Mistral-7B-v0.3 GSM8K ceiling before transplant
        Vb = b_mod_dev.get_input_embeddings().weight.shape[0]
        eos_b = _get_all_base_eos_ids(b_mod_dev, b_tok, Vb)
        pad_b = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else eos_b[0]
        enc_nat_b = [b_tok.encode(p, add_special_tokens=True) for p in p_gsm]
        nat_ev = eval_gsm8k_detailed(
            b_mod_dev, enc_nat_b, p_gsm, g_gsm, lambda ids: b_tok.decode(ids, skip_special_tokens=True),
            eos_b, pad_b, device, max_new_tokens=384, bs=125
        )
        print(f"  [A3 Native Mistral-7B-v0.3 Ceiling] GSM8K={nat_ev['acc_pct']:.1f}%", flush=True)

        E_nat_dev_m = tm_r.E_b_in.to(device=device, dtype=dtype)
        mod_t, off = apply_transplant_to_model(b_mod_dev, tm_r, device, protected_base_ids=[])
        del b_mod_dev
        clear_mem()
        ht = _build_htok_from_pids(d_tok, b_tok, tm_r, extra_d, {}, [], off)
        eos_d = tm_r.eos_stop_ids

        def _eval_mis(Em: torch.Tensor, Wm: torch.Tensor) -> Tuple[Dict, List[int]]:
            n_r = min(mod_t.get_input_embeddings().weight.shape[0], Em.shape[0])
            with torch.no_grad():
                mod_t.get_input_embeddings().weight[:n_r].copy_(Em[:n_r].to(device=device, dtype=dtype))
                mod_t.get_output_embeddings().weight[:n_r].copy_(Wm[:n_r].to(device=device, dtype=dtype))
            ev = eval_gsm8k_detailed(
                mod_t, enc_nat_b, p_gsm, g_gsm, ht.decode, eos_d, pad_b, device,
                don_only_set=don_set, prompt_embed_table=E_nat_dev_m, max_new_tokens=320, bs=125
            )
            return {
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev["strict_hash_pct"],
                "donor_only_emit_pct": ev.get("emitted_don_only_pct", 0.0),
                "traj_exposed_pct": ev.get("exposed_traj_pct", 0.0),
            }, ev["hits"]

        # Locked W_U = Anchor Ridge W_U for FB-only mode (Table 8B parity)
        W_locked = inits["anchor_ridge"][1]
        fb_only, full_raw, full_normcap, wu_norms_m = {}, {}, {}, {}
        h_fb, h_full, h_cap = {}, {}, {}

        for iname, (Em, Wm) in inits.items():
            _, nst = norm_calibrate_rows(Wm, don_ids, sh_ids)
            W_cap, _ = norm_cap_rows(Wm, don_ids, sh_ids, cap_mult=1.0)
            wu_norms_m[iname] = nst
            r_fb, hf = _eval_mis(Em, W_locked)
            r_fl, hl = _eval_mis(Em, Wm)
            fb_only[iname], h_fb[iname] = r_fb, hf
            full_raw[iname], h_full[iname] = r_fl, hl
            if iname in ("omp16", "anchor_ridge"):
                r_nc, hc = _eval_mis(Em, W_cap)
                full_normcap[iname], h_cap[iname] = r_nc, hc
                nc_str = f" | NormCap<=1x={r_nc['acc_pct']:5.1f}% (Em {r_nc['donor_only_emit_pct']:.2f}%)"
            else:
                nc_str = ""
            print(
                f"  [A3 Mistral {iname:12s}] FB={r_fb['acc_pct']:5.1f}% (Em {r_fb['donor_only_emit_pct']:5.2f}%, Tr {r_fb['traj_exposed_pct']:4.1f}%) | "
                f"Full={r_fl['acc_pct']:5.1f}% (Em {r_fl['donor_only_emit_pct']:5.2f}%, Tr {r_fl['traj_exposed_pct']:4.1f}%) | "
                f"W_U max={nst['donor_ratio_max']:.2f}x{nc_str}",
                flush=True,
            )

        part_a["a3_mistral_v03_reverse_5x3"] = {
            "pair": "Mistral-7B-Instruct-v0.3 -> Llama-3.1Tok (Reverse GSM8K n=250, bs=125)",
            "native_gsm8k_pct": nat_ev["acc_pct"],
            "wu_norm_stats": wu_norms_m,
            "fb_only": fb_only,
            "full_in_out": full_raw,
            "full_wu_normcap": full_normcap,
            "mcnemar_fb_mean_vs_ridge": _paired_mcnemar_exact(h_fb["piece_mean"], h_fb["anchor_ridge"]),
            "mcnemar_fb_mean_vs_omp16": _paired_mcnemar_exact(h_fb["piece_mean"], h_fb["omp16"]),
            "mcnemar_full_mean_vs_ridge": _paired_mcnemar_exact(h_full["piece_mean"], h_full["anchor_ridge"]),
            "mcnemar_full_mean_vs_omp16": _paired_mcnemar_exact(h_full["piece_mean"], h_full["omp16"]),
            "mcnemar_omp16_normcap_vs_raw": _paired_mcnemar_exact(h_cap["omp16"], h_full["omp16"]),
            "mcnemar_ridge_normcap_vs_raw": _paired_mcnemar_exact(h_cap["anchor_ridge"], h_full["anchor_ridge"]),
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["wu_norm_and_mistral"] = part_a
        _save(results)
        del mod_t, inits
        clear_mem()


# =============================================================================
# PART B: 100% ZERO-ORACLE DEPLOYABLE DeCollide-U_digit (FROZEN + 0->5M CPT)
# =============================================================================
def run_target_free_recipe(results: Dict, device: torch.device, dtype: torch.dtype, corpus_jsonl: str) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import _token_str_map_fixed, decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.experiment_utils import GSM_PROMPT_FMT, load_full_gsm8k_1319
    from core.eval_harness import extract_gsm8k_gold, norm_num
    from core.tokenizer_utils import _get_single_digit_map
    from core.tokenizer_utils import is_pure_english_lexical_word

    print("\n" + "=" * 78, flush=True)
    print("PART B: 100% ZERO-ORACLE DEPLOYABLE DeCollide-U_digit (REAL CROSS-MODEL OMP)", flush=True)
    print("=" * 78, flush=True)

    part_b = results.get("target_free_recipe", {})
    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    def _build_zero_oracle_olmo_omp(
        base_tok, E_base_cpu: torch.Tensor, target_ids: List[int], exclude_set: Set[int], k_omp: int = 16
    ) -> Tuple[torch.Tensor, Dict]:
        """Build 100% zero-oracle cross-model OLMo-2 (cl100k) -> Base OMP-16 rows (ZERO E_ex!)."""
        olmo_p = resolve_model_id("allenai/OLMo-2-1124-7B-Instruct")
        olmo_tok = AutoTokenizer.from_pretrained(olmo_p, local_files_only=LOCAL_FILES_ONLY)
        olmo_mod = AutoModelForCausalLM.from_pretrained(olmo_p, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
        E_olmo = olmo_mod.get_input_embeddings().weight.detach().float().cpu()
        del olmo_mod
        clear_mem()

        b_map = _token_str_map_fixed(base_tok, E_base_cpu.shape[0])
        o_map = _token_str_map_fixed(olmo_tok, E_olmo.shape[0])
        sh_strs = [s for s in o_map if s in b_map and b_map[s] not in exclude_set]
        sh_o = torch.tensor([o_map[s] for s in sh_strs], dtype=torch.long)
        sh_b = torch.tensor([b_map[s] for s in sh_strs], dtype=torch.long)

        Y_list, n_ex = [], 0
        for bid in target_ids:
            s = decode_piece_surface_fixed(base_tok, bid)
            if s in o_map:
                Y_list.append(E_olmo[o_map[s]])
                n_ex += 1
            else:
                oids = olmo_tok.encode(s, add_special_tokens=False) or [0]
                Y_list.append(E_olmo[oids].mean(dim=0))
        Y_olmo = torch.stack(Y_list, dim=0)
        M_omp, _, aud = compute_iterative_omp_matrix(
            Y_olmo, E_olmo[sh_o], E_base_cpu[sh_b].float(), None, device, k_omp=k_omp
        )
        # Norm-match strictly to MEDIAN base norm (100% zero-oracle, NOT target row norm!)
        med_norm = float(E_base_cpu[sh_b].float().norm(dim=-1).median().item())
        M_omp_nm = F.normalize(M_omp.float(), dim=-1) * med_norm
        del E_olmo, olmo_tok
        clear_mem()
        aud["n_exact_in_olmo"] = n_ex
        aud["n_shared_anchors"] = len(sh_strs)
        aud["med_base_norm"] = round(med_norm, 5)
        return M_omp_nm, aud

    # -------------------------------------------------------------------------
    # (B1) Frozen Zero-Oracle Cross-Model OLMo-2 -> Llama-3.1-8B (Numeric + Joint!)
    # -------------------------------------------------------------------------
    if not part_b.get("b1_frozen_zero_oracle_llama31", {}).get("_done"):
        t0 = time.time()
        print("\n--- [B1] Frozen Zero-Oracle OLMo-2 -> Llama-3.1-8B (Numeric-Only & Joint Num+Lex!) ---", flush=True)
        mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_input_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        E_base_cpu = mod.get_input_embeddings().weight.detach().clone().cpu()
        E_orig_dev = mod.get_input_embeddings().weight.detach().clone()

        sd_b = _get_single_digit_map(tok, Vb)
        U_digit = _build_orthonormal_basis_from_rows(E_base_cpu[[sd_b[d] for d in range(10) if d in sd_b]])
        U_L0 = compute_weights_only_U_L0_any(mod, k=16)
        U_dig_l0 = _build_orthonormal_basis_from_rows(torch.cat([U_digit.T, U_L0.T], dim=0))

        num_ids = [
            tid for tid in range(Vlim)
            if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
        ][:1100]
        # Disjoint lexical IDs from GSM8K [250:550] (disjoint lexical protocol!)
        cnt_lex: Counter = Counter()
        for it in gsm_all[250:550]:
            for tid in tok.encode(it["question"] + "\n" + it["answer"], add_special_tokens=False):
                if tid < Vlim and is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                    cnt_lex[tid] += 1
        lex_ids = [tid for tid, _ in cnt_lex.most_common(1100)]
        excl_all = set(num_ids) | set(lex_ids)

        # Build 100% ZERO-ORACLE OLMo-2 -> Llama-3.1 OMP-16 for BOTH numeric AND lexical!
        M_num_omp, aud_n = _build_zero_oracle_olmo_omp(tok, E_base_cpu, num_ids, excl_all, k_omp=16)
        M_lex_omp, aud_l = _build_zero_oracle_olmo_omp(tok, E_base_cpu, lex_ids, excl_all, k_omp=16)

        E_ex_n = E_base_cpu[num_ids].float()
        E_ex_l = E_base_cpu[lex_ids].float()
        print(
            f"  [B1 Zero-Oracle OMP Build] Num: cos={F.cosine_similarity(M_num_omp, E_ex_n).mean():.3f} "
            f"E_dig(raw)={energy_in_subspace_raw(M_num_omp, U_digit):.3f} E_dig(exact)={energy_in_subspace_raw(E_ex_n, U_digit):.3f} | "
            f"Lex: cos={F.cosine_similarity(M_lex_omp, E_ex_l).mean():.3f} E_dig(lex)={energy_in_subspace_raw(M_lex_omp, U_digit):.3f}",
            flush=True,
        )

        # Zero-oracle operators on M_num_omp (NEVER touch E_ex_n!)
        M_num_proj = zero_oracle_proj_out_U(M_num_omp, U_digit)
        M_num_proj_dl0 = zero_oracle_proj_out_U(M_num_omp, U_dig_l0)
        M_num_rot_s = [zero_oracle_rot_in_U(M_num_omp, U_digit, seed=sd) for sd in (2027, 2028, 2029)]
        # Also test full zero-oracle Haar rotation of the ENTIRE vector (no oracle!) vs oracle Shared-Rot
        M_num_oracle_rot, _ = build_shared_haar_rotated_matrix(E_ex_n, M_num_omp, seed=2027)
        M_lex_rot0 = zero_oracle_rot_in_U(M_lex_omp, U_digit, seed=2027)

        enc_p = [tok.encode(p, add_special_tokens=True) for p in p_gsm]
        num_t = torch.tensor(num_ids, dtype=torch.long, device=device)
        lex_t = torch.tensor(lex_ids, dtype=torch.long, device=device)

        @torch.no_grad()
        def _eval_rows(Mn: Optional[torch.Tensor], Ml: Optional[torch.Tensor]) -> Tuple[float, List[int]]:
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            if Mn is not None:
                mod.get_input_embeddings().weight[num_t] = Mn.to(device=device, dtype=dtype)
            if Ml is not None:
                mod.get_input_embeddings().weight[lex_t] = Ml.to(device=device, dtype=dtype)
            ev = eval_gsm8k_detailed(
                mod, enc_p, p_gsm, g_gsm, lambda ids: tok.decode(ids, skip_special_tokens=True),
                eos_l, pad_id, device, max_new_tokens=320, bs=125
            )
            return ev["acc_pct"], ev["hits"]

        ex_acc, _ = _eval_rows(None, None)
        # Numeric-only zero-oracle OMP-16
        rn_raw, hn_raw = _eval_rows(M_num_omp, None)
        rn_proj, hn_proj = _eval_rows(M_num_proj, None)
        rn_pdl0, hn_pdl0 = _eval_rows(M_num_proj_dl0, None)
        rn_orac, hn_orac = _eval_rows(M_num_oracle_rot, None)
        rn_rots, hn_rots = [], []
        for mr in M_num_rot_s:
            a, h = _eval_rows(mr, None)
            rn_rots.append(a); hn_rots.append(h)

        print(
            f"  [B1 Numeric-Only Zero-Oracle OMP] Exact={ex_acc:.1f}% | Raw={rn_raw:.1f}% (cos {F.cosine_similarity(M_num_omp, E_ex_n).mean():.3f}) | "
            f"ProjDigit={rn_proj:.1f}% (cos {F.cosine_similarity(M_num_proj, E_ex_n).mean():.3f}) | "
            f"ProjDigL0={rn_pdl0:.1f}% (cos {F.cosine_similarity(M_num_proj_dl0, E_ex_n).mean():.3f}) | "
            f"RotDigit(3s)={np.mean(rn_rots):.1f}%+-{np.std(rn_rots):.1f} (cos {F.cosine_similarity(M_num_rot_s[0], E_ex_n).mean():.3f}) | "
            f"OracleSharedRot={rn_orac:.1f}%",
            flush=True,
        )

        # Joint Mixed-Class Zero-Oracle OMP-16 (1.1k num + 1.1k lex, ZERO E_ex anywhere!)
        rj_raw, hj_raw = _eval_rows(M_num_omp, M_lex_omp)
        rj_sel_proj, hj_sel_proj = _eval_rows(M_num_proj, M_lex_omp)
        rj_sel_pdl0, hj_sel_pdl0 = _eval_rows(M_num_proj_dl0, M_lex_omp)
        rj_sel_rots, hj_sel_rots = [], []
        for mr in M_num_rot_s:
            a, h = _eval_rows(mr, M_lex_omp)
            rj_sel_rots.append(a); hj_sel_rots.append(h)
        # Also test full Haar rotation of BOTH classes (zero-oracle uniform random rotation)
        gen_u = torch.Generator(device="cpu").manual_seed(2027)
        Qu, Ru = torch.linalg.qr(torch.randn((M_num_omp.shape[1], M_num_omp.shape[1]), generator=gen_u, dtype=torch.float64))
        su = torch.sign(torch.diag(Ru)); su[su == 0] = 1.0
        Qu = (Qu * su.unsqueeze(0)).float()
        rj_unif_rot, hj_unif_rot = _eval_rows(M_num_omp @ Qu.T, M_lex_omp @ Qu.T)
        print(
            f"  [B1 Joint Num+Lex Zero-Oracle OMP] UnifRaw={rj_raw:.1f}% | UnifRot={rj_unif_rot:.1f}% | "
            f"ZeroOracle-SelProjDig={rj_sel_proj:.1f}% | ZeroOracle-SelProjDigL0={rj_sel_pdl0:.1f}% | "
            f"ZeroOracle-SelRotDig(3s)={np.mean(rj_sel_rots):.1f}%+-{np.std(rj_sel_rots):.1f}",
            flush=True,
        )

        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
        part_b["b1_frozen_zero_oracle_llama31"] = {
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "donor": "allenai/OLMo-2-1124-7B-Instruct (cl100k, zero-oracle OMP k=16)",
            "exact_acc_pct": ex_acc,
            "num_build_audit": aud_n,
            "lex_build_audit": aud_l,
            "geometry": {
                "cos_num_raw": round(float(F.cosine_similarity(M_num_omp, E_ex_n).mean().item()), 4),
                "cos_num_proj_digit": round(float(F.cosine_similarity(M_num_proj, E_ex_n).mean().item()), 4),
                "cos_num_proj_dig_l0": round(float(F.cosine_similarity(M_num_proj_dl0, E_ex_n).mean().item()), 4),
                "cos_num_rot_digit": round(float(F.cosine_similarity(M_num_rot_s[0], E_ex_n).mean().item()), 4),
                "cos_lex_raw": round(float(F.cosine_similarity(M_lex_omp, E_ex_l).mean().item()), 4),
                "E_U_digit_num_raw": energy_in_subspace_raw(M_num_omp, U_digit),
                "E_U_digit_num_exact": energy_in_subspace_raw(E_ex_n, U_digit),
                "E_U_digit_lex_raw": energy_in_subspace_raw(M_lex_omp, U_digit),
            },
            "numeric_only": {
                "raw_omp16_pct": rn_raw,
                "zero_oracle_proj_digit_pct": rn_proj,
                "zero_oracle_proj_dig_l0_pct": rn_pdl0,
                "zero_oracle_rot_digit_3s_mean_pct": round(float(np.mean(rn_rots)), 2),
                "zero_oracle_rot_digit_3s_std_pct": round(float(np.std(rn_rots)), 2),
                "zero_oracle_rot_digit_3s_accs": rn_rots,
                "oracle_shared_rot_ref_pct": rn_orac,
                "mcnemar_proj_vs_raw": _paired_mcnemar_exact(hn_proj, hn_raw),
                "mcnemar_pdl0_vs_raw": _paired_mcnemar_exact(hn_pdl0, hn_raw),
                "mcnemar_rotdig_s2027_vs_raw": _paired_mcnemar_exact(hn_rots[0], hn_raw),
            },
            "joint_num_plus_lex": {
                "unif_raw_omp16_pct": rj_raw,
                "unif_rot_all_pct": rj_unif_rot,
                "sel_zero_oracle_proj_digit_pct": rj_sel_proj,
                "sel_zero_oracle_proj_dig_l0_pct": rj_sel_pdl0,
                "sel_zero_oracle_rot_digit_3s_mean_pct": round(float(np.mean(rj_sel_rots)), 2),
                "sel_zero_oracle_rot_digit_3s_std_pct": round(float(np.std(rj_sel_rots)), 2),
                "sel_zero_oracle_rot_digit_3s_accs": rj_sel_rots,
                "mcnemar_sel_proj_vs_raw": _paired_mcnemar_exact(hj_sel_proj, hj_raw),
                "mcnemar_sel_pdl0_vs_raw": _paired_mcnemar_exact(hj_sel_pdl0, hj_raw),
                "mcnemar_sel_rotdig_s2027_vs_raw": _paired_mcnemar_exact(hj_sel_rots[0], hj_raw),
                "mcnemar_sel_proj_vs_unif_rot": _paired_mcnemar_exact(hj_sel_proj, hj_unif_rot),
            },
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["target_free_recipe"] = part_b
        _save(results)
        del mod, E_orig_dev, E_base_cpu
        clear_mem()

    # -------------------------------------------------------------------------
    # (B2) End-to-End ZERO-ORACLE Warm-Start CPT on Llama-3.2-3B (0 -> 5M)
    #      Raw OLMo-2 OMP-16 vs Zero-Oracle ProjDigit(OMP-16) vs RotDigit(OMP-16)
    # -------------------------------------------------------------------------
    if not part_b.get("b2_zero_oracle_cpt_5m_llama32", {}).get("_done"):
        t0 = time.time()
        print("\n--- [B2] Zero-Oracle Cross-Model OMP-16 Warm-Start CPT (Llama-3.2-3B, 0->5M) ---", flush=True)
        mp = resolve_model_id("meta-llama/Llama-3.2-3B-Instruct")
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod_ref = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod_ref.get_input_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod_ref, tok, Vb)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        E_base_cpu = mod_ref.get_input_embeddings().weight.detach().clone().cpu()
        sd_b = _get_single_digit_map(tok, Vb)
        U_digit = _build_orthonormal_basis_from_rows(E_base_cpu[[sd_b[d] for d in range(10) if d in sd_b]])
        U_L0 = compute_weights_only_U_L0_any(mod_ref, k=16)

        num_ids = [
            tid for tid in range(Vlim)
            if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
        ][:1100]
        E_ex = E_base_cpu[num_ids].float()
        M_raw, aud_b2 = _build_zero_oracle_olmo_omp(tok, E_base_cpu, num_ids, set(num_ids), k_omp=16)
        M_proj = zero_oracle_proj_out_U(M_raw, U_digit)
        M_rot = zero_oracle_rot_in_U(M_raw, U_digit, seed=2027)
        print(
            f"  [B2 Zero-Oracle OMP Setup] cos: Raw={F.cosine_similarity(M_raw, E_ex).mean():.3f} | "
            f"ProjDigit={F.cosine_similarity(M_proj, E_ex).mean():.3f} | "
            f"RotDigit={F.cosine_similarity(M_rot, E_ex).mean():.3f} | E_dig(Raw)={energy_in_subspace_raw(M_raw, U_digit):.3f}",
            flush=True,
        )

        enc_gsm = [tok.encode(p, add_special_tokens=True) for p in p_gsm]
        kl_texts = [f"{GSM_PROMPT_FMT.format(q=it['question'])} {it['answer']}" for it in gsm_all[250:310]]
        kl_enc = [tok.encode(t, add_special_tokens=True)[:256] for t in kl_texts]
        kl_batches, ref_logp_list = [], []
        with torch.no_grad():
            for s0 in range(0, len(kl_enc), 20):
                ch = kl_enc[s0 : s0 + 20]
                ml = max(len(x) for x in ch)
                inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, : len(x)] = 1
                rl = mod_ref(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
                ref_logp_list.append(F.log_softmax(rl, dim=-1).cpu())
                kl_batches.append((inp, msk))
        del mod_ref
        clear_mem()

        s_info = build_cpt_token_stream_generic(lambda s: tok.encode(s, add_special_tokens=False), eos_l[0], 5_005_000, corpus_jsonl)
        num_t = torch.tensor(num_ids, dtype=torch.long, device=device)
        eval_budgets = [500_000, 1_000_000, 2_000_000, 5_000_000]

        arms_b2 = {}
        hits_b2: Dict[str, Dict[str, List[int]]] = {}
        for arm_key, M_init in [("raw_omp16", M_raw), ("proj_digit", M_proj), ("rot_digit", M_rot)]:
            mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
            if mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr():
                mod.lm_head.weight = torch.nn.Parameter(mod.lm_head.weight.detach().clone())
                mod.config.tie_word_embeddings = False
            with torch.no_grad():
                mod.get_input_embeddings().weight[num_t] = M_init.to(device=device, dtype=dtype)

            @torch.no_grad()
            def _eval_b2(model_c) -> Tuple[Dict, List[int]]:
                model_c.eval()
                ev = eval_gsm8k_detailed(
                    model_c, enc_gsm, p_gsm, g_gsm, lambda ids: tok.decode(ids, skip_special_tokens=True),
                    eos_l, pad_id, device, max_new_tokens=384, bs=125
                )
                kl_s, kl_c = 0.0, 0
                for (inp, msk), rlp_c in zip(kl_batches, ref_logp_list):
                    rlp = rlp_c.to(device)
                    lg = model_c(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
                    lp = F.log_softmax(lg, dim=-1)
                    val = msk[:, 1:].bool()
                    kl = (rlp.exp() * (rlp - lp)).sum(dim=-1)
                    kl_s += float(kl[val].sum().item())
                    kl_c += int(val.sum().item())
                    del rlp, lg, lp
                cur_rows = model_c.get_input_embeddings().weight.detach()[num_t].float().cpu()
                rec = {
                    "gsm8k_acc_pct": ev["acc_pct"],
                    "strict_hash_pct": ev["strict_hash_pct"],
                    "tf_kl_60": round(kl_s / max(1, kl_c), 5),
                    "E_U_digit": energy_in_subspace_raw(cur_rows, U_digit),
                    "energy_U_L0_16": residual_energy_in_subspace(E_ex, cur_rows, U_L0),
                    "cos_num": round(float(F.cosine_similarity(cur_rows, E_ex, dim=-1).mean().item()), 5),
                }
                return rec, ev["hits"]

            ckpts_a = {}
            hits_b2[arm_key] = {}
            r0, h0 = _eval_b2(mod)
            ckpts_a["0"] = r0
            hits_b2[arm_key]["0"] = h0
            print(f"  [B2 {arm_key:10s} | 0.0M] Acc={r0['gsm8k_acc_pct']:5.1f}% (Str {r0['strict_hash_pct']:4.1f}%) | KL={r0['tf_kl_60']:.4f} | E_dig={r0['E_U_digit']:.3f} | cos={r0['cos_num']:.3f}", flush=True)

            def _cb_b2(ckpt_tok: int, mean_l: float, el_m: float) -> None:
                mod.gradient_checkpointing_disable()
                mod.config.use_cache = True
                rb, hb = _eval_b2(mod)
                ckpts_a[str(ckpt_tok)] = {"train_loss": mean_l, "elapsed_min": el_m, **rb}
                hits_b2[arm_key][str(ckpt_tok)] = hb
                print(f"  [B2 {arm_key:10s} | {ckpt_tok/1e6:3.1f}M] Acc={rb['gsm8k_acc_pct']:5.1f}% (Str {rb['strict_hash_pct']:4.1f}%) | KL={rb['tf_kl_60']:.4f} | E_dig={rb['E_U_digit']:.3f} | cos={rb['cos_num']:.3f}", flush=True)
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                mod.config.use_cache = False

            run_chunked_cpt_loop(
                mod, s_info["tokens"], eval_budgets, _cb_b2, device,
                lr=2e-5, seq_len=1024, micro_bs=8, grad_accum=8, train_mode="full",
            )
            arms_b2[arm_key] = {"checkpoints": ckpts_a, "_done": True}
            del mod
            clear_mem()

        mc_proj, mc_rot = {}, {}
        for bk in ["0", "500000", "1000000", "2000000", "5000000"]:
            mc_proj[bk] = _paired_mcnemar_exact(hits_b2["proj_digit"][bk], hits_b2["raw_omp16"][bk])
            mc_rot[bk] = _paired_mcnemar_exact(hits_b2["rot_digit"][bk], hits_b2["raw_omp16"][bk])
            mp_i, mr_i = mc_proj[bk], mc_rot[bk]
            print(
                f"  [B2 McNemar {int(bk)/1e6:3.1f}M] ProjDig vs Raw: {mp_i['diff_pp']:+.1f}pp (p={mp_i['mcnemar_p']:.2e}) | "
                f"RotDig vs Raw: {mr_i['diff_pp']:+.1f}pp (p={mr_i['mcnemar_p']:.2e})",
                flush=True,
            )

        part_b["b2_zero_oracle_cpt_5m_llama32"] = {
            "model": "meta-llama/Llama-3.2-3B-Instruct (untied W_U at step 0)",
            "donor": "allenai/OLMo-2-1124-7B-Instruct (zero-oracle OMP k=16, ZERO E_ex)",
            "build_audit": aud_b2,
            "arms": arms_b2,
            "mcnemar_proj_vs_raw": mc_proj,
            "mcnemar_rot_vs_raw": mc_rot,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "_done": True,
        }
        results["target_free_recipe"] = part_b
        _save(results)


# =============================================================================
# PART C: SYSTEMATIC 400-ITEM OOD FORMAT GATE AUDIT
# =============================================================================
def run_part_c_ood_gate_audit(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.initializers import apply_transplant_to_model
    from core.experiment_utils import build_omp_fixed
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.tokenizer_utils import _build_htok_from_pids

    print("\n" + "=" * 78, flush=True)
    print("PART C: SYSTEMATIC 400-ITEM OOD FORMAT AUDIT (4-DIGIT, DEC, NEG, COMMA)", flush=True)
    print("=" * 78, flush=True)
    part_c = results.get("ood_format_audit", {})
    if part_c.get("_done"):
        print("  [Part C] Already done.", flush=True)
        return
    t0 = time.time()
    b_mod, b_tok, d_tok, tm, extra_d = build_omp_fixed(
        "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct", device, dtype
    )
    mod_d, off = apply_transplant_to_model(b_mod.to(device).eval(), tm, device, protected_base_ids=[])
    del b_mod
    clear_mem()
    ht_d = _build_htok_from_pids(d_tok, b_tok, tm, extra_d, {}, [], off)
    eos_d = tm.eos_stop_ids
    pad_d = d_tok.pad_token_id if isinstance(d_tok.pad_token_id, int) else eos_d[0]

    sd_d = {}
    for d_i in range(10):
        ids_i = ht_d.encode(str(d_i))
        if ids_i:
            sd_d[d_i] = ids_i[-1]
    sd10_t = torch.tensor([sd_d[i] for i in range(10)], dtype=torch.long, device=device)

    rng = random.Random(2027)
    suites = {
        "in_dist_3d": [],
        "ood_4d": [],
        "ood_decimal": [],
        "ood_negative": [],
        "ood_comma_grouped": [],
    }
    for _ in range(100):
        n3 = str(rng.randint(100, 999))
        suites["in_dist_3d"].append((f"Copy the exact number {n3} without extra text: ", n3))
        n4 = str(rng.randint(1000, 9999))
        suites["ood_4d"].append((f"Copy the exact number {n4} without extra text: ", n4))
        nd = f"{rng.randint(10, 99)}.{rng.randint(10, 99)}"
        suites["ood_decimal"].append((f"Copy the exact number {nd} without extra text: ", nd))
        nn = f"-{rng.randint(100, 999)}"
        suites["ood_negative"].append((f"Copy the exact number {nn} without extra text: ", nn))
        nc = f"{rng.randint(1, 9)},{rng.randint(100, 999)}"
        suites["ood_comma_grouped"].append((f"Copy the exact number {nc} without extra text: ", nc))

    # Measure strict-donor greedy exact match, premature truncation, and over-extension across all 5 suites
    out_suites = {}
    for sname, items in suites.items():
        enc = [ht_d.encode(pr) for pr, _ in items]
        ml = max(len(x) for x in enc)
        inp = torch.full((len(enc), ml), pad_d, dtype=torch.long, device=device)
        msk = torch.zeros((len(enc), ml), dtype=torch.long, device=device)
        for bi, x in enumerate(enc):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1
        with torch.no_grad():
            gen = mod_d.generate(
                input_ids=inp, attention_mask=msk, max_new_tokens=16, do_sample=False,
                pad_token_id=pad_d, eos_token_id=eos_d,
            )
        em, trunc, overext = 0, 0, 0
        for bi, (_, gold) in enumerate(items):
            txt = ht_d.decode(gen[bi, ml:].tolist()).strip().split()[0] if ht_d.decode(gen[bi, ml:].tolist()).strip() else ""
            txt_clean = txt.rstrip(".,;:!?")
            if txt_clean == gold:
                em += 1
            elif len(txt_clean) < len(gold) and gold.startswith(txt_clean):
                trunc += 1
            elif len(txt_clean) > len(gold):
                overext += 1
        out_suites[sname] = {
            "n": len(items),
            "strict_em_pct": round(100.0 * em / len(items), 1),
            "premature_trunc_pct": round(100.0 * trunc / len(items), 1),
            "over_ext_pct": round(100.0 * overext / len(items), 1),
        }
        print(f"  [Part C {sname:18s}] StrictEM={out_suites[sname]['strict_em_pct']:5.1f}% | PremTrunc={out_suites[sname]['premature_trunc_pct']:5.1f}% | OverExt={out_suites[sname]['over_ext_pct']:5.1f}%", flush=True)

    results["ood_format_audit"] = {
        "pair": "Llama-3.1-8B -> Qwen2.5Tok (Strict Donor, n=100/format)",
        "suites": out_suites,
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    }
    _save(results)


# =============================================================================
# PART D: EXACT DIMENSION-MATCHED RANDOM SUBSPACE PLACEBOS (k=1491 & k=10)
#         + DISJOINT-SPLIT U_const ROBUSTNESS
# =============================================================================
def run_part_d_dim_matched_subspace_placebos(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    import datasets as hf_datasets
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.experiment_utils import GSM_PROMPT_FMT, load_full_gsm8k_1319
    from core.eval_harness import extract_gsm8k_gold, norm_num
    from core.tokenizer_utils import _get_single_digit_map
    from exact_weight_and_nonmath import MGSM_ZH_PROMPT_FMT, _is_chinese_hanzi

    print("\n" + "=" * 78, flush=True)
    print("PART D: EXACT DIMENSION-MATCHED SUBSPACE PLACEBOS (k=1491 & k=10)", flush=True)
    print("=" * 78, flush=True)
    part_d = results.get("dim_matched_placebos", {})

    # (D1) Qwen2.5-7B Hanzi (4,000 tokens, k=1,491):
    #      Compare Remove/Keep U_const(k=1491) vs EXACT DIM-MATCHED Remove/Keep U_rand(k=1491)!
    if not part_d.get("qwen25_hanzi_k1491_placebo", {}).get("_done"):
        t0 = time.time()
        print("\n--- [D1] Qwen2.5-7B Hanzi: Exact Dim-Matched U_rand(k=1491) Placebo (3 seeds) ---", flush=True)
        mp = resolve_model_id("Qwen/Qwen2.5-7B-Instruct")
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_input_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        E_base_cpu = mod.get_input_embeddings().weight.detach().clone().cpu()
        E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
        d_dim = E_base_cpu.shape[1]

        tgt_ids = [
            tid for tid in range(Vlim)
            if (s := decode_piece_surface_fixed(tok, tid)) and len(s) >= 2 and all(_is_chinese_hanzi(c) for c in s)
        ][:4000]
        E_ex = E_base_cpu[tgt_ids].clone()
        M_nat = torch.empty_like(E_ex)
        const_ids: Set[int] = set()
        for ii, tid in enumerate(tgt_ids):
            w = decode_piece_surface_fixed(tok, tid)
            cids = []
            for ch in w:
                cids.extend([c for c in tok.encode(ch, add_special_tokens=False) if c < Vb])
            const_ids.update(cids)
            vm = E_base_cpu[cids].float().mean(dim=0) if cids else E_ex[ii].float()
            M_nat[ii] = (F.normalize(vm, dim=-1) * E_ex[ii].float().norm()).to(E_ex.dtype)
        U_const = _build_orthonormal_basis_from_rows(E_base_cpu[sorted(const_ids)])
        k_match = int(U_const.shape[1])
        print(f"  [D1] Qwen2.5 Hanzi U_const rank={k_match} / d={d_dim} ({100*k_match/d_dim:.1f}% of space)", flush=True)

        mgsm_ds = hf_datasets.load_dataset("juletxara/mgsm", "zh", split="test")
        p_zh = [MGSM_ZH_PROMPT_FMT.format(q=mgsm_ds[i]["question"]) for i in range(250)]
        g_zh = [norm_num(str(mgsm_ds[i]["answer_number"])) for i in range(250)]
        enc_zh = [tok.encode(p, add_special_tokens=True) for p in p_zh]
        tgt_t = torch.tensor(tgt_ids, dtype=torch.long, device=device)

        @torch.no_grad()
        def _eval_zh(M_cpu: torch.Tensor) -> Tuple[float, List[int]]:
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            mod.get_input_embeddings().weight[tgt_t] = M_cpu.to(device=device, dtype=dtype)
            ev = eval_gsm8k_detailed(
                mod, enc_zh, p_zh, g_zh, lambda ids: tok.decode(ids, skip_special_tokens=True),
                eos_l, pad_id, device, max_new_tokens=320, bs=125
            )
            return ev["acc_pct"], ev["hits"]

        nat_acc, nat_hits = _eval_zh(M_nat)
        seeds = [2027, 2028, 2029]
        conds = {}
        for mode in ("remove_U", "keep_U_only"):
            accs, hits_l, auds = [], [], []
            for sd in seeds:
                U_rand_m = make_random_orthonormal_basis(d_dim, k_match, seed=sd + 888)
                M_c, aud = build_targeted_subspace_mediation(E_ex, M_nat, U_rand_m, mode=mode, seed=sd)
                a, h = _eval_zh(M_c)
                accs.append(a); hits_l.append(h); auds.append(aud)
            mc0 = _paired_mcnemar_exact(hits_l[0], nat_hits)
            cname = f"{mode}_U_rand_{k_match}"
            conds[cname] = {
                "mean_acc_pct": round(float(np.mean(accs)), 2),
                "std_acc_pct": round(float(np.std(accs)), 2),
                "per_seed_acc_pct": accs,
                "diff_vs_nat_pp": round(float(np.mean(accs)) - nat_acc, 2),
                "mcnemar_s2027_vs_nat": mc0,
                "audit_s2027": auds[0],
            }
            print(f"  [D1 {cname}] Acc={np.mean(accs):5.1f}%+-{np.std(accs):.1f} ({np.mean(accs)-nat_acc:+5.1f}pp, p={mc0['mcnemar_p']:.2e}) | aud={auds[0]}", flush=True)

        # Also test Disjoint-Half U_const robustness: fit U_const on ONLY half of constituent chars!
        sorted_c = sorted(const_ids)
        rng_h = random.Random(42)
        half_c = sorted(rng_h.sample(sorted_c, len(sorted_c) // 2))
        U_half = _build_orthonormal_basis_from_rows(E_base_cpu[half_c])
        M_rem_h, aud_rh = build_targeted_subspace_mediation(E_ex, M_nat, U_half, mode="remove_U", seed=2027)
        M_kp_h, aud_kh = build_targeted_subspace_mediation(E_ex, M_nat, U_half, mode="keep_U_only", seed=2027)
        a_rh, h_rh = _eval_zh(M_rem_h)
        a_kh, h_kh = _eval_zh(M_kp_h)
        conds["remove_U_const_half"] = {"acc_pct": a_rh, "rank": int(U_half.shape[1]), "audit": aud_rh, "mcnemar": _paired_mcnemar_exact(h_rh, nat_hits)}
        conds["keep_U_const_half"] = {"acc_pct": a_kh, "rank": int(U_half.shape[1]), "audit": aud_kh, "mcnemar": _paired_mcnemar_exact(h_kh, nat_hits)}
        print(f"  [D1 Half-Const (k={U_half.shape[1]})] Rem={a_rh:.1f}% (e_before={aud_rh['e_in_U_before']:.3f}) | Keep={a_kh:.1f}%", flush=True)

        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
        part_d["qwen25_hanzi_k1491_placebo"] = {
            "natural_acc_pct": nat_acc,
            "k_matched": k_match,
            "d_dim": d_dim,
            "conditions": conds,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["dim_matched_placebos"] = part_d
        _save(results)
        del mod, E_orig_dev, E_base_cpu
        clear_mem()

    # (D2) Llama-3.1-8B Numeric: Exact Dim-Matched U_rand(k=10) Placebo (Remove + Keep!)
    if not part_d.get("llama31_num_k10_placebo", {}).get("_done"):
        t0 = time.time()
        print("\n--- [D2] Llama-3.1-8B Numeric: Exact Dim-Matched U_rand(k=10) Placebo (3 seeds) ---", flush=True)
        mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_input_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        E_base_cpu = mod.get_input_embeddings().weight.detach().clone().cpu()
        E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
        d_dim = E_base_cpu.shape[1]
        sd_b = _get_single_digit_map(tok, Vb)
        num_ids = [
            tid for tid in range(Vlim)
            if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
        ][:1100]
        E_ex = E_base_cpu[num_ids].clone()
        M_fvt = torch.empty_like(E_ex)
        for ii, tid in enumerate(num_ids):
            s = decode_piece_surface_fixed(tok, tid)
            cids = [sd_b[int(ch)] for ch in s if ch.isdigit()]
            vm = E_base_cpu[cids].float().mean(dim=0) if cids else E_ex[ii].float()
            M_fvt[ii] = (F.normalize(vm, dim=-1) * E_ex[ii].float().norm()).to(E_ex.dtype)
        M_nat = (F.normalize(0.5 * E_ex.float() + 0.5 * M_fvt.float(), dim=-1) * E_ex.float().norm(dim=-1, keepdim=True)).to(E_ex.dtype)

        gsm_all = load_full_gsm8k_1319()
        p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
        g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]
        enc_p = [tok.encode(p, add_special_tokens=True) for p in p_gsm]
        tgt_t = torch.tensor(num_ids, dtype=torch.long, device=device)

        @torch.no_grad()
        def _eval_g(M_cpu: torch.Tensor) -> Tuple[float, List[int]]:
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            mod.get_input_embeddings().weight[tgt_t] = M_cpu.to(device=device, dtype=dtype)
            ev = eval_gsm8k_detailed(
                mod, enc_p, p_gsm, g_gsm, lambda ids: tok.decode(ids, skip_special_tokens=True),
                eos_l, pad_id, device, max_new_tokens=320, bs=125
            )
            return ev["acc_pct"], ev["hits"]

        nat_acc, nat_hits = _eval_g(M_nat)
        conds = {}
        for mode in ("remove_U", "keep_U_only"):
            accs, hits_l, auds = [], [], []
            for sd in (2027, 2028, 2029):
                U_rand10 = make_random_orthonormal_basis(d_dim, 10, seed=sd + 999)
                M_c, aud = build_targeted_subspace_mediation(E_ex, M_nat, U_rand10, mode=mode, seed=sd)
                a, h = _eval_g(M_c)
                accs.append(a); hits_l.append(h); auds.append(aud)
            mc0 = _paired_mcnemar_exact(hits_l[0], nat_hits)
            cname = f"{mode}_U_rand_10"
            conds[cname] = {
                "mean_acc_pct": round(float(np.mean(accs)), 2),
                "std_acc_pct": round(float(np.std(accs)), 2),
                "per_seed_acc_pct": accs,
                "diff_vs_nat_pp": round(float(np.mean(accs)) - nat_acc, 2),
                "mcnemar_s2027_vs_nat": mc0,
                "audit_s2027": auds[0],
            }
            print(f"  [D2 {cname}] Acc={np.mean(accs):5.1f}%+-{np.std(accs):.1f} ({np.mean(accs)-nat_acc:+5.1f}pp, p={mc0['mcnemar_p']:.2e})", flush=True)

        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
        part_d["llama31_num_k10_placebo"] = {
            "natural_acc_pct": nat_acc,
            "k_matched": 10,
            "conditions": conds,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["dim_matched_placebos"] = part_d
        _save(results)
        del mod, E_orig_dev, E_base_cpu
        clear_mem()


# =============================================================================
# PART E: STRICT LENGTH/POSITION/STRING-MATCHED TERMINAL-CHUNK CONTROL AUDIT
#         ([1,1,1,3] vs [3,1,1,1] across Llama-3.1, OLMo-2, Phi-4-14B)
# =============================================================================
def run_strict_terminal_audit(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.tokenizer_utils import _get_single_digit_map

    print("\n" + "=" * 78, flush=True)
    print("PART E: STRICT TOKEN-COUNT/POSITION/STRING-MATCHED [1,1,1,3] vs [3,1,1,1] AUDIT", flush=True)
    print("=" * 78, flush=True)
    part_e = results.get("strict_terminal_audit", {})
    if part_e.get("_done"):
        return
    t0 = time.time()
    rng = random.Random(2027)
    nums7 = [str(rng.randint(1000000, 9999999)) for _ in range(200)]  # 7-digit numbers, prefix=6 digits, target=7th digit

    out_e = {}
    for mtag, mname in [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct"),
        ("olmo2_7b", "allenai/OLMo-2-1124-7B-Instruct"),
        ("phi4_14b", "microsoft/phi-4"),
    ]:
        mp = resolve_model_id(mname)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_input_embeddings().weight.shape[0]
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        sd = _get_single_digit_map(tok, Vb)
        sd10_t = torch.tensor([sd[i] for i in range(10)], dtype=torch.long, device=device)

        # Verify exact single-token IDs for 3-digit chunks & 1-digit chunks
        m_res = {}
        for pat_name, splits in [("end_3d_1113", (1, 1, 1, 3)), ("end_1d_3111", (3, 1, 1, 1))]:
            enc_l, gold_d, valid_n = [], [], 0
            for s7 in nums7:
                p_ids = tok.encode(f"Repeat the exact 7-digit number {s7}: ", add_special_tokens=True)
                pref = s7[:6]
                pos, c_ids, ok = 0, [], True
                for w in splits:
                    chunk = pref[pos : pos + w]
                    pos += w
                    ids_c = tok.encode(chunk, add_special_tokens=False)
                    if len(ids_c) != 1:
                        ok = False
                        break
                    c_ids.append(ids_c[0])
                if not ok:
                    continue
                valid_n += 1
                enc_l.append(p_ids + c_ids)
                gold_d.append(int(s7[6]))
            # Verify ALL pairs have EXACT same token length for each item!
            unb_hits, cond_hits, dig_masses, gaps = [], [], [], []
            with torch.no_grad():
                for s0 in range(0, len(enc_l), 100):
                    ch = enc_l[s0 : s0 + 100]
                    ml = max(len(x) for x in ch)
                    inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
                    msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                    for bi, x in enumerate(ch):
                        inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                        msk[bi, ml - len(x) :] = 1
                    lg = mod(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, -1, :].float()
                    probs = F.softmax(lg, dim=-1)
                    d_probs = probs.index_select(-1, sd10_t)
                    dig_masses.extend(d_probs.sum(dim=-1).cpu().tolist())
                    preds_u = lg.argmax(dim=-1).tolist()
                    preds_c = d_probs.argmax(dim=-1).tolist()
                    z_dig = lg.index_select(-1, sd10_t).max(dim=-1).values
                    lg_nd = lg.clone(); lg_nd[:, sd10_t] = -1e9
                    z_nd = lg_nd.max(dim=-1).values
                    gaps.extend((z_nd - z_dig).cpu().tolist())
                    for pu, pc, gd in zip(preds_u, preds_c, gold_d[s0 : s0 + 100]):
                        unb_hits.append(int(pu == sd[gd]))
                        cond_hits.append(int(pc == gd))
            m_res[pat_name] = {
                "n": valid_n,
                "unbiased_acc_pct": round(100.0 * float(np.mean(unb_hits)), 1),
                "cond_digit_rank_pct": round(100.0 * float(np.mean(cond_hits)), 1),
                "mean_digit_mass_pct": round(100.0 * float(np.mean(dig_masses)), 2),
                "med_gap_g": round(float(np.median(gaps)), 3),
                "_hits_u": unb_hits,
            }
        mc = _paired_mcnemar_exact(m_res["end_3d_1113"]["_hits_u"], m_res["end_1d_3111"]["_hits_u"])
        for k in m_res:
            m_res[k].pop("_hits_u", None)
        m_res["mcnemar_1113_vs_3111"] = mc
        out_e[mtag] = m_res
        print(
            f"  [Part E {mtag:10s}] [1,1,1,3]: Unb={m_res['end_3d_1113']['unbiased_acc_pct']:5.1f}% Cond={m_res['end_3d_1113']['cond_digit_rank_pct']:5.1f}% DigMass={m_res['end_3d_1113']['mean_digit_mass_pct']:5.1f}% | "
            f"[3,1,1,1]: Unb={m_res['end_1d_3111']['unbiased_acc_pct']:5.1f}% Cond={m_res['end_1d_3111']['cond_digit_rank_pct']:5.1f}% DigMass={m_res['end_1d_3111']['mean_digit_mass_pct']:5.2f}% (p={mc['mcnemar_p']:.2e})",
            flush=True,
        )
        del mod
        clear_mem()

    results["strict_terminal_audit"] = {
        "protocol": "Exact same 7-digit string, exact same 4 prefix tokens, exact same positional index & target digit",
        "models": out_e,
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    }
    _save(results)


def run_smoke_test() -> None:
    print("=== NORMCAP & PROJDIGIT SMOKE TEST (CPU) ===")
    torch.manual_seed(0)
    n, d, k = 64, 256, 10
    U, _ = torch.linalg.qr(torch.randn(d, k))
    M = torch.randn(n, d) + 2.0 * (torch.randn(n, k) @ U.T)
    e_before = energy_in_subspace_raw(M, U)
    M_p = zero_oracle_proj_out_U(M, U)
    M_r = zero_oracle_rot_in_U(M, U, seed=2027)
    e_p = energy_in_subspace_raw(M_p, U)
    e_r = energy_in_subspace_raw(M_r, U)
    assert e_before > 0.10 and e_p < 1e-4 and e_r < 1e-4, f"Zero-oracle failed: {e_before} -> {e_p}, {e_r}"
    assert float((M_p.norm(dim=-1) - M.norm(dim=-1)).abs().max()) < 1e-4
    assert float((M_r.norm(dim=-1) - M.norm(dim=-1)).abs().max()) < 1e-4
    W = torch.randn(100, d)
    W[80:] *= 3.0
    W_cal, st = norm_calibrate_rows(W, list(range(80, 100)), list(range(0, 80)))
    assert st["donor_ratio_mean"] > 2.5
    _, st2 = norm_calibrate_rows(W_cal, list(range(80, 100)), list(range(0, 80)))
    assert abs(st2["donor_ratio_mean"] - 1.0) < 1e-3
    print(f"  [PASS] ProjDigit & RotDigit energy in U: {e_before:.3f} -> {e_p:.5f} / {e_r:.5f}")
    print(f"  [PASS] W_U NormCal ratio: {st['donor_ratio_mean']:.2f}x -> {st2['donor_ratio_mean']:.2f}x")
    print("ALL SMOKE TESTS PASSED 100%!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--parts", nargs="+", default=["A", "B", "C", "D", "E"], choices=["A", "B", "C", "D", "E"])
    ap.add_argument("--corpus", type=str, default=DEFAULT_CORPUS)
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    results: Dict = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    t_all = time.time()
    for part in args.parts:
        if part == "A":
            run_wu_norm_and_mistral(results, device, dtype)
        elif part == "B":
            run_target_free_recipe(results, device, dtype, corpus_jsonl=args.corpus)
        elif part == "C":
            run_part_c_ood_gate_audit(results, device, dtype)
        elif part == "D":
            run_part_d_dim_matched_subspace_placebos(results, device, dtype)
        elif part == "E":
            run_strict_terminal_audit(results, device, dtype)
    print(f"\n[DONE] elapsed={(time.time() - t_all)/60.0:.2f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
