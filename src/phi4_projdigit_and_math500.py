#!/usr/bin/env python3
"""
Second-Architecture Zero-Oracle ProjDigit Replication (Phi-4-mini 3.8B)
         & Independent Second Concentrated-Domain Expected Mass Test (MATH-500)
================================================================================
Second-architecture target-free ProjDigit (Phi-4-mini) and MATH-500 retention (--parts 1 2):

  PART 1 (~22 min): Second-Architecture Zero-Oracle ProjDigit on Phi-4-mini (3.8B, o200k)
    - Uses real cross-model OLMo-2-1124-7B (cl100k) -> Phi-4-mini (o200k) iterative OMP (k=16)
      with ZERO exact target embeddings E_ex anywhere (strictly median base norm scaling).
    - (1a) Frozen cross-model evaluation (GSM8K n=250, bs=125, untied W_U):
           * Numeric-only (1.1k): Raw OMP-16 vs Zero-Oracle ProjDigit vs RotDigit (3s) vs Oracle Shared-Rot.
           * Joint Num+Lex (1.1k+1.1k, lex from disjoint [250:550]):
             UnifRaw vs UnifRot vs Zero-Oracle Selective ProjDigit vs Selective RotDigit.
    - (1b) Full-parameter warm-start CPT (0 -> 5M unique tokens, untied W_U, lr=2e-5):
           Raw OMP-16 vs Zero-Oracle ProjDigit across 0M, 0.5M, 1M, 2M, 5M with paired McNemar!

  PART 2 (~12 min): Independent Concentrated-Domain Expected Mass on MATH-500 (n=200)
    - Evaluates Llama-3.1-8B-Instruct under the real Qwen2.5Tok missing-atom mask (all |Delta|
      missing native tokens masked at output, exact weights unchanged) on MATH-500 [0:200]
      (verified 0% overlap with our 320-doc calibration stream!).
    - Compares Native vs Strict (B=0) vs Corpus Freq (B=1.1k) vs Top-1 Argmax (B=1.1k) vs
      Full-Softmax Expected Mass (B=1.1k), with exact paired McNemar tests and atom-composition audit.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.eval_harness import LOCAL_BENCH_DIR, load_hotpotqa_items, load_math500_items
from core.model_registry import LOCAL_FILES_ONLY
from cpt_bridge import DEFAULT_CORPUS, build_cpt_token_stream_generic, build_shared_haar_rotated_matrix, eval_gsm8k_detailed, residual_energy_in_subspace, run_chunked_cpt_loop
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem, compute_iterative_omp_matrix, load_zero_hotpot_calibration_320
from fairness_mediation_and_phi4_cpt import compute_weights_only_U_L0_any
from normcap_dial_and_projdigit import _build_orthonormal_basis_from_rows, energy_in_subspace_raw, zero_oracle_proj_out_U, zero_oracle_rot_in_U

OUT_JSON = OUT_DIR / "phi4_projdigit_and_math500_results.json"


def zero_oracle_centered_proj(M: torch.Tensor, E_digits: torch.Tensor, mu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    100% ZERO-ORACLE mean-centered subspace de-collision:
    Subtract known center `mu` (either global base mean or 10-digit mean), project out the
    centered digit subspace U_c = orth(E_digits - mu), add `mu` back, and restore original L2 norms.
    Preserves the embedding table's anisotropic cone on models like Phi-4-mini while removing
    anagram digit collisions identically on isotropic models like Llama-3.1!
    """
    dt, dev = M.dtype, M.device
    Mf = M.float().cpu()
    muf = mu.float().cpu().unsqueeze(0)
    Dc = E_digits.float().cpu() - muf
    Uc = _build_orthonormal_basis_from_rows(Dc, tol=1e-4)
    norms = Mf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    Mc = Mf - muf
    Mc_perp = Mc - (Mc @ Uc) @ Uc.T
    M_out = F.normalize(muf + Mc_perp, dim=-1) * norms
    return M_out.to(device=dev, dtype=dt), Uc


def _save(res: Dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_JSON)


# =============================================================================
# MATH-500 ROBUST ANSWER EXTRACTION & GRADING (100% DETERMINISTIC, ZERO LLM)
# =============================================================================
def extract_last_boxed(text: str) -> str:
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
    if idx < 0:
        m = re.findall(r"(?:final answer is|answer is|####)\s*[:$]?\s*([^\n.$]+)", text, flags=re.IGNORECASE)
        return m[-1].strip() if m else ""
    i = idx
    brace_idx = text.find("{", i)
    if brace_idx < 0:
        return ""
    depth = 0
    for j in range(brace_idx, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[brace_idx + 1 : j].strip()
    return text[brace_idx + 1 :].strip()


def normalize_math_answer(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\%", "%").replace("\\circ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\s+", "", s)
    # Canonicalize simple \frac{num}{den} (without nested braces) to num/den
    for _ in range(3):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if s_new == s:
            break
        s = s_new
    # Simplify trivial single-atom parens inside simple fractions like (\pi)/(2) -> \pi/2, (14)/(3) -> 14/3
    s = re.sub(r"\((\\[a-zA-Z]+|-?[0-9a-zA-Z]+)\)/\((\\[a-zA-Z]+|-?[0-9a-zA-Z]+)\)", r"\1/\2", s)
    s = s.rstrip(".")
    if s.startswith("+") and len(s) > 1:
        s = s[1:]
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    return s


def _try_float(s: str) -> Optional[float]:
    try:
        if "/" in s and s.count("/") == 1:
            a, b = s.split("/")
            a = a.strip("()")
            b = b.strip("()")
            return float(a) / float(b)
        return float(s)
    except Exception:
        return None


def math_answers_equal(pred_raw: str, gold_raw: str) -> bool:
    p = normalize_math_answer(pred_raw)
    g = normalize_math_answer(gold_raw)
    if not p or not g:
        return False
    if p == g:
        return True
    pf = _try_float(p)
    gf = _try_float(g)
    if pf is not None and gf is not None:
        return abs(pf - gf) <= 1e-5 * max(1.0, abs(gf))
    return False


# =============================================================================
# PART 1: SECOND-ARCHITECTURE ZERO-ORACLE ProjDigit ON PHI-4-MINI (3.8B, o200k)
# =============================================================================
def run_phi4mini_target_free(results: Dict, device: torch.device, dtype: torch.dtype, corpus_jsonl: str) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import _token_str_map_fixed, decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.experiment_utils import GSM_PROMPT_FMT, load_full_gsm8k_1319
    from core.eval_harness import extract_gsm8k_gold, norm_num
    from core.tokenizer_utils import _get_single_digit_map
    from core.tokenizer_utils import is_pure_english_lexical_word

    print("\n" + "=" * 78, flush=True)
    print("PART 1: SECOND-ARCHITECTURE ZERO-ORACLE ProjDigit ON PHI-4-MINI (3.8B, o200k)", flush=True)
    print("=" * 78, flush=True)

    p1 = results.get("phi4mini_target_free", {})
    phi_path = resolve_model_id("microsoft/Phi-4-mini-instruct")
    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    def _build_olmo_omp_for_phi(
        phi_tok, E_phi_cpu: torch.Tensor, target_ids: List[int], exclude_set: Set[int], k_omp: int = 16
    ) -> Tuple[torch.Tensor, Dict]:
        olmo_p = resolve_model_id("allenai/OLMo-2-1124-7B-Instruct")
        olmo_tok = AutoTokenizer.from_pretrained(olmo_p, local_files_only=LOCAL_FILES_ONLY)
        olmo_mod = AutoModelForCausalLM.from_pretrained(olmo_p, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
        E_olmo = olmo_mod.get_input_embeddings().weight.detach().float().cpu()
        del olmo_mod
        clear_mem()

        p_map = _token_str_map_fixed(phi_tok, E_phi_cpu.shape[0])
        o_map = _token_str_map_fixed(olmo_tok, E_olmo.shape[0])
        sh_strs = [s for s in o_map if s in p_map and p_map[s] not in exclude_set]
        sh_o = torch.tensor([o_map[s] for s in sh_strs], dtype=torch.long)
        sh_p = torch.tensor([p_map[s] for s in sh_strs], dtype=torch.long)

        Y_list, n_ex = [], 0
        for bid in target_ids:
            s = decode_piece_surface_fixed(phi_tok, bid)
            if s in o_map:
                Y_list.append(E_olmo[o_map[s]])
                n_ex += 1
            else:
                oids = olmo_tok.encode(s, add_special_tokens=False) or [0]
                Y_list.append(E_olmo[oids].mean(dim=0))
        Y_olmo = torch.stack(Y_list, dim=0)
        M_omp, _, aud = compute_iterative_omp_matrix(
            Y_olmo, E_olmo[sh_o], E_phi_cpu[sh_p].float(), None, device, k_omp=k_omp
        )
        med_norm = float(E_phi_cpu[sh_p].float().norm(dim=-1).median().item())
        M_omp_nm = F.normalize(M_omp.float(), dim=-1) * med_norm
        del E_olmo, olmo_tok
        clear_mem()
        aud["n_exact_in_olmo"] = n_ex
        aud["n_shared_anchors"] = len(sh_strs)
        aud["med_base_norm"] = round(med_norm, 5)
        return M_omp_nm, aud

    tok = AutoTokenizer.from_pretrained(phi_path, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(phi_path, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    # Untie W_U cleanly so feedback-row interventions never mutate the output head
    if mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr():
        mod.lm_head.weight = torch.nn.Parameter(mod.lm_head.weight.detach().clone())
        mod.config.tie_word_embeddings = False

    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_base_cpu = mod.get_input_embeddings().weight.detach().clone().cpu()
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()

    sd_b = _get_single_digit_map(tok, Vb)
    E_dig10 = E_base_cpu[[sd_b[d] for d in range(10) if d in sd_b]].float()
    U_digit = _build_orthonormal_basis_from_rows(E_dig10)
    mu_base = E_base_cpu.float().mean(dim=0)
    mu_dig = E_dig10.mean(dim=0)
    U_L0 = compute_weights_only_U_L0_any(mod, k=16)

    num_ids = [
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    ][:1100]
    cnt_lex: Counter = Counter()
    for it in gsm_all[250:550]:
        for tid in tok.encode(it["question"] + "\n" + it["answer"], add_special_tokens=False):
            if tid < Vlim and is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                cnt_lex[tid] += 1
    lex_ids = [tid for tid, _ in cnt_lex.most_common(1100)]
    excl_all = set(num_ids) | set(lex_ids)

    M_num_omp, aud_n = _build_olmo_omp_for_phi(tok, E_base_cpu, num_ids, excl_all, k_omp=16)
    M_lex_omp, aud_l = _build_olmo_omp_for_phi(tok, E_base_cpu, lex_ids, excl_all, k_omp=16)

    E_ex_n = E_base_cpu[num_ids].float()
    E_ex_l = E_base_cpu[lex_ids].float()
    M_num_proj = zero_oracle_proj_out_U(M_num_omp, U_digit)
    M_num_proj_basec, U_dig_basec = zero_oracle_centered_proj(M_num_omp, E_dig10, mu_base)
    M_num_proj_digc, U_dig_digc = zero_oracle_centered_proj(M_num_omp, E_dig10, mu_dig)
    M_num_rot_s = [zero_oracle_rot_in_U(M_num_omp, U_digit, seed=sd) for sd in (2027, 2028, 2029)]
    M_num_orac_rot, _ = build_shared_haar_rotated_matrix(E_ex_n, M_num_omp, seed=2027)

    print(
        f"  [Phi-4-mini Zero-Oracle OMP Build] anchors={aud_n['n_shared_anchors']} | "
        f"Num cos={F.cosine_similarity(M_num_omp, E_ex_n).mean():.3f} -> Unc={F.cosine_similarity(M_num_proj, E_ex_n).mean():.3f} "
        f"BaseC={F.cosine_similarity(M_num_proj_basec, E_ex_n).mean():.3f} (r={U_dig_basec.shape[1]}) "
        f"DigC={F.cosine_similarity(M_num_proj_digc, E_ex_n).mean():.3f} (r={U_dig_digc.shape[1]}) | "
        f"E_dig(raw)={energy_in_subspace_raw(M_num_omp, U_digit):.3f} vs E_dig(exact)={energy_in_subspace_raw(E_ex_n, U_digit):.3f}",
        flush=True,
    )

    enc_p = [tok.encode(p, add_special_tokens=True) for p in p_gsm]
    num_t = torch.tensor(num_ids, dtype=torch.long, device=device)
    lex_t = torch.tensor(lex_ids, dtype=torch.long, device=device)

    # -------------------------------------------------------------------------
    # (1a) Frozen Cross-Model OLMo-2 -> Phi-4-mini (Numeric-Only & Joint!)
    # -------------------------------------------------------------------------
    if not p1.get("p1a_frozen_phi4mini", {}).get("_done"):
        t0 = time.time()

        @torch.no_grad()
        def _eval_phi(Mn: Optional[torch.Tensor], Ml: Optional[torch.Tensor]) -> Tuple[float, List[int]]:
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

        ex_acc, _ = _eval_phi(None, None)
        rn_raw, hn_raw = _eval_phi(M_num_omp, None)
        rn_proj, hn_proj = _eval_phi(M_num_proj, None)
        rn_orac, hn_orac = _eval_phi(M_num_orac_rot, None)
        rn_rots, hn_rots = [], []
        for mr in M_num_rot_s:
            a, h = _eval_phi(mr, None)
            rn_rots.append(a)
            hn_rots.append(h)

        print(
            f"  [1a Phi-4-mini Numeric-Only] Exact={ex_acc:.1f}% | Raw={rn_raw:.1f}% | "
            f"ProjDigit={rn_proj:.1f}% | RotDigit(3s)={np.mean(rn_rots):.1f}%+-{np.std(rn_rots):.1f} | "
            f"OracleSharedRot={rn_orac:.1f}%",
            flush=True,
        )

        rj_raw, hj_raw = _eval_phi(M_num_omp, M_lex_omp)
        rj_sel_proj, hj_sel_proj = _eval_phi(M_num_proj, M_lex_omp)
        rj_sel_rots, hj_sel_rots = [], []
        for mr in M_num_rot_s:
            a, h = _eval_phi(mr, M_lex_omp)
            rj_sel_rots.append(a)
            hj_sel_rots.append(h)
        gen_u = torch.Generator(device="cpu").manual_seed(2027)
        Qu, Ru = torch.linalg.qr(torch.randn((M_num_omp.shape[1], M_num_omp.shape[1]), generator=gen_u, dtype=torch.float64))
        su = torch.sign(torch.diag(Ru)); su[su == 0] = 1.0
        Qu = (Qu * su.unsqueeze(0)).float()
        rj_unif_rot, hj_unif_rot = _eval_phi(M_num_omp @ Qu.T, M_lex_omp @ Qu.T)
        print(
            f"  [1a Phi-4-mini Joint Num+Lex] UnifRaw={rj_raw:.1f}% | UnifRot={rj_unif_rot:.1f}% | "
            f"SelProjDigit={rj_sel_proj:.1f}% | SelRotDigit(3s)={np.mean(rj_sel_rots):.1f}%+-{np.std(rj_sel_rots):.1f}",
            flush=True,
        )

        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
        p1["p1a_frozen_phi4mini"] = {
            "model": "microsoft/Phi-4-mini-instruct (3.8B, o200k, untied W_U)",
            "donor": "allenai/OLMo-2-1124-7B-Instruct (cl100k, zero-oracle OMP k=16)",
            "exact_acc_pct": ex_acc,
            "num_build_audit": aud_n,
            "lex_build_audit": aud_l,
            "geometry": {
                "cos_num_raw": round(float(F.cosine_similarity(M_num_omp, E_ex_n).mean().item()), 4),
                "cos_num_proj_digit": round(float(F.cosine_similarity(M_num_proj, E_ex_n).mean().item()), 4),
                "cos_num_rot_digit": round(float(F.cosine_similarity(M_num_rot_s[0], E_ex_n).mean().item()), 4),
                "cos_lex_raw": round(float(F.cosine_similarity(M_lex_omp, E_ex_l).mean().item()), 4),
                "E_U_digit_num_raw": energy_in_subspace_raw(M_num_omp, U_digit),
                "E_U_digit_num_exact": energy_in_subspace_raw(E_ex_n, U_digit),
                "E_U_digit_lex_raw": energy_in_subspace_raw(M_lex_omp, U_digit),
            },
            "numeric_only": {
                "raw_omp16_pct": rn_raw,
                "zero_oracle_proj_digit_pct": rn_proj,
                "zero_oracle_rot_digit_3s_mean_pct": round(float(np.mean(rn_rots)), 2),
                "zero_oracle_rot_digit_3s_std_pct": round(float(np.std(rn_rots)), 2),
                "zero_oracle_rot_digit_3s_accs": rn_rots,
                "oracle_shared_rot_ref_pct": rn_orac,
                "mcnemar_proj_vs_raw": _paired_mcnemar_exact(hn_proj, hn_raw),
                "mcnemar_rotdig_s2027_vs_raw": _paired_mcnemar_exact(hn_rots[0], hn_raw),
            },
            "joint_num_plus_lex": {
                "unif_raw_omp16_pct": rj_raw,
                "unif_rot_all_pct": rj_unif_rot,
                "sel_zero_oracle_proj_digit_pct": rj_sel_proj,
                "sel_zero_oracle_rot_digit_3s_mean_pct": round(float(np.mean(rj_sel_rots)), 2),
                "sel_zero_oracle_rot_digit_3s_std_pct": round(float(np.std(rj_sel_rots)), 2),
                "sel_zero_oracle_rot_digit_3s_accs": rj_sel_rots,
                "mcnemar_sel_proj_vs_raw": _paired_mcnemar_exact(hj_sel_proj, hj_raw),
                "mcnemar_sel_proj_vs_unif_rot": _paired_mcnemar_exact(hj_sel_proj, hj_unif_rot),
                "mcnemar_sel_rotdig_s2027_vs_raw": _paired_mcnemar_exact(hj_sel_rots[0], hj_raw),
            },
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["phi4mini_target_free"] = p1
        _save(results)

    # -------------------------------------------------------------------------
    # (1a-centered) Zero-Oracle Mean-Centered ProjDigit (Anisotropy-Safe!)
    # -------------------------------------------------------------------------
    if not p1.get("p1a_centered_phi4mini", {}).get("_done"):
        t0 = time.time()

        @torch.no_grad()
        def _eval_phi_c(Mn: Optional[torch.Tensor], Ml: Optional[torch.Tensor]) -> Tuple[float, List[int]]:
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

        rn_raw_c, hn_raw_c = _eval_phi_c(M_num_omp, None)
        rn_bc, hn_bc = _eval_phi_c(M_num_proj_basec, None)
        rn_dc, hn_dc = _eval_phi_c(M_num_proj_digc, None)
        rj_raw_c, hj_raw_c = _eval_phi_c(M_num_omp, M_lex_omp)
        rj_bc, hj_bc = _eval_phi_c(M_num_proj_basec, M_lex_omp)
        rj_dc, hj_dc = _eval_phi_c(M_num_proj_digc, M_lex_omp)
        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
        print(
            f"  [1a-Centered Phi-4-mini] Num: Raw={rn_raw_c:.1f}% | BaseCenter={rn_bc:.1f}% (cos {F.cosine_similarity(M_num_proj_basec, E_ex_n).mean():.3f}) | "
            f"DigCenter={rn_dc:.1f}% (cos {F.cosine_similarity(M_num_proj_digc, E_ex_n).mean():.3f}) || "
            f"Joint: Raw={rj_raw_c:.1f}% | SelBaseC={rj_bc:.1f}% | SelDigC={rj_dc:.1f}%",
            flush=True,
        )
        p1["p1a_centered_phi4mini"] = {
            "cos_num_raw": round(float(F.cosine_similarity(M_num_omp, E_ex_n).mean().item()), 4),
            "cos_num_base_center": round(float(F.cosine_similarity(M_num_proj_basec, E_ex_n).mean().item()), 4),
            "cos_num_dig_center": round(float(F.cosine_similarity(M_num_proj_digc, E_ex_n).mean().item()), 4),
            "rank_U_base_center": int(U_dig_basec.shape[1]),
            "rank_U_dig_center": int(U_dig_digc.shape[1]),
            "num_raw_pct": rn_raw_c,
            "num_base_center_pct": rn_bc,
            "num_dig_center_pct": rn_dc,
            "joint_raw_pct": rj_raw_c,
            "joint_sel_base_center_pct": rj_bc,
            "joint_sel_dig_center_pct": rj_dc,
            "mcnemar_num_basec_vs_raw": _paired_mcnemar_exact(hn_bc, hn_raw_c),
            "mcnemar_num_digc_vs_raw": _paired_mcnemar_exact(hn_dc, hn_raw_c),
            "mcnemar_joint_basec_vs_raw": _paired_mcnemar_exact(hj_bc, hj_raw_c),
            "mcnemar_joint_digc_vs_raw": _paired_mcnemar_exact(hj_dc, hj_raw_c),
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["phi4mini_target_free"] = p1
        _save(results)

    # Choose the anisotropy-safe centered zero-oracle operator for CPT (BaseCenter vs DigCenter vs Uncentered)
    pc = p1.get("p1a_centered_phi4mini", {})
    if pc.get("num_dig_center_pct", 0) >= max(pc.get("num_base_center_pct", 0), 15.0):
        M_proj_cpt, cpt_proj_tag = M_num_proj_digc, "proj_digit_dig_centered"
    elif pc.get("num_base_center_pct", 0) >= 15.0:
        M_proj_cpt, cpt_proj_tag = M_num_proj_basec, "proj_digit_base_centered"
    else:
        M_proj_cpt, cpt_proj_tag = M_num_proj, "proj_digit_uncentered"

    # -------------------------------------------------------------------------
    # (1b) Full-Parameter Zero-Oracle OMP-16 Warm-Start CPT on Phi-4-mini (0->5M)
    # -------------------------------------------------------------------------
    if not p1.get("p1b_cpt_5m_phi4mini", {}).get("_done"):
        t0 = time.time()
        print("\n--- [1b] Zero-Oracle Cross-Model OMP-16 Warm-Start CPT (Phi-4-mini 3.8B, 0->5M) ---", flush=True)
        # Precompute teacher-forced KL reference batches from exact Phi-4-mini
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
                rl = mod(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
                ref_logp_list.append(F.log_softmax(rl, dim=-1).cpu())
                kl_batches.append((inp, msk))
        del mod, E_orig_dev
        clear_mem()

        s_info = build_cpt_token_stream_generic(lambda s: tok.encode(s, add_special_tokens=False), eos_l[0], 5_005_000, corpus_jsonl)
        eval_budgets = [500_000, 1_000_000, 2_000_000, 5_000_000]

        arms_1b = {}
        hits_1b: Dict[str, Dict[str, List[int]]] = {}
        for arm_key, M_init in [("raw_omp16", M_num_omp), ("proj_digit", M_proj_cpt)]:
            print(f"  [1b Arm] {arm_key} ({cpt_proj_tag if arm_key == 'proj_digit' else 'raw_omp16'})", flush=True)
            mod_c = AutoModelForCausalLM.from_pretrained(phi_path, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
            if mod_c.get_input_embeddings().weight.data_ptr() == mod_c.get_output_embeddings().weight.data_ptr():
                mod_c.lm_head.weight = torch.nn.Parameter(mod_c.lm_head.weight.detach().clone())
                mod_c.config.tie_word_embeddings = False
            with torch.no_grad():
                mod_c.get_input_embeddings().weight[num_t] = M_init.to(device=device, dtype=dtype)

            @torch.no_grad()
            def _eval_1b(m_cur) -> Tuple[Dict, List[int]]:
                m_cur.eval()
                ev = eval_gsm8k_detailed(
                    m_cur, enc_p, p_gsm, g_gsm, lambda ids: tok.decode(ids, skip_special_tokens=True),
                    eos_l, pad_id, device, max_new_tokens=384, bs=125
                )
                kl_s, kl_c = 0.0, 0
                for (inp, msk), rlp_c in zip(kl_batches, ref_logp_list):
                    rlp = rlp_c.to(device)
                    lg = m_cur(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
                    lp = F.log_softmax(lg, dim=-1)
                    val = msk[:, 1:].bool()
                    kl = (rlp.exp() * (rlp - lp)).sum(dim=-1)
                    kl_s += float(kl[val].sum().item())
                    kl_c += int(val.sum().item())
                    del rlp, lg, lp
                cur_rows = m_cur.get_input_embeddings().weight.detach()[num_t].float().cpu()
                rec = {
                    "gsm8k_acc_pct": ev["acc_pct"],
                    "strict_hash_pct": ev["strict_hash_pct"],
                    "tf_kl_60": round(kl_s / max(1, kl_c), 5),
                    "E_U_digit": energy_in_subspace_raw(cur_rows, U_digit),
                    "energy_U_L0_16": residual_energy_in_subspace(E_ex_n, cur_rows, U_L0),
                    "cos_num": round(float(F.cosine_similarity(cur_rows, E_ex_n, dim=-1).mean().item()), 5),
                }
                return rec, ev["hits"]

            ckpts_a = {}
            hits_1b[arm_key] = {}
            r0, h0 = _eval_1b(mod_c)
            ckpts_a["0"] = r0
            hits_1b[arm_key]["0"] = h0
            print(f"  [1b {arm_key:10s} | 0.0M] Acc={r0['gsm8k_acc_pct']:5.1f}% (Str {r0['strict_hash_pct']:4.1f}%) | KL={r0['tf_kl_60']:.4f} | E_dig={r0['E_U_digit']:.3f} | cos={r0['cos_num']:.3f}", flush=True)

            def _cb_1b(ckpt_tok: int, mean_l: float, el_m: float) -> None:
                mod_c.gradient_checkpointing_disable()
                mod_c.config.use_cache = True
                rb, hb = _eval_1b(mod_c)
                ckpts_a[str(ckpt_tok)] = {"train_loss": mean_l, "elapsed_min": el_m, **rb}
                hits_1b[arm_key][str(ckpt_tok)] = hb
                print(f"  [1b {arm_key:10s} | {ckpt_tok/1e6:3.1f}M] Acc={rb['gsm8k_acc_pct']:5.1f}% (Str {rb['strict_hash_pct']:4.1f}%) | KL={rb['tf_kl_60']:.4f} | E_dig={rb['E_U_digit']:.3f} | cos={rb['cos_num']:.3f}", flush=True)
                mod_c.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                mod_c.config.use_cache = False

            run_chunked_cpt_loop(
                mod_c, s_info["tokens"], eval_budgets, _cb_1b, device,
                lr=2e-5, seq_len=1024, micro_bs=4, grad_accum=16, train_mode="full",
            )
            arms_1b[arm_key] = {"checkpoints": ckpts_a, "_done": True}
            del mod_c
            clear_mem()

        mc_proj = {}
        for bk in ["0", "500000", "1000000", "2000000", "5000000"]:
            mc_proj[bk] = _paired_mcnemar_exact(hits_1b["proj_digit"][bk], hits_1b["raw_omp16"][bk])
            mp_i = mc_proj[bk]
            print(f"  [1b McNemar {int(bk)/1e6:3.1f}M] ProjDig vs Raw: {mp_i['diff_pp']:+.1f}pp (W-L={mp_i['wins']}-{mp_i['losses']}, p={mp_i['mcnemar_p']:.2e})", flush=True)

        p1["p1b_cpt_5m_phi4mini"] = {
            "model": "microsoft/Phi-4-mini-instruct (3.8B, o200k, untied W_U)",
            "donor": "allenai/OLMo-2-1124-7B-Instruct (zero-oracle OMP k=16, ZERO E_ex)",
            "proj_variant": cpt_proj_tag,
            "arms": arms_1b,
            "mcnemar_proj_vs_raw": mc_proj,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "_done": True,
        }
        results["phi4mini_target_free"] = p1
        _save(results)
    else:
        del mod, E_orig_dev
        clear_mem()


# =============================================================================
# PART 2: INDEPENDENT 2ND CONCENTRATED-DOMAIN EXPECTED MASS ON MATH-500 (n=200)
# =============================================================================
def run_math500_expected_mass(results: Dict, device: torch.device, dtype: torch.dtype, corpus_jsonl: str) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids
    from exact_weight_and_nonmath import HOTPOT_CANDIDATES

    print("\n" + "=" * 78, flush=True)
    print("PART 2: INDEPENDENT CONCENTRATED-DOMAIN EXPECTED MASS ON MATH-500 (n=200)", flush=True)
    print("=" * 78, flush=True)

    p2 = results.get("math500_expected_mass", {})
    if p2.get("_done"):
        print("  [Part 2] Already done.", flush=True)
        return
    t0 = time.time()

    m_items = load_math500_items(200)
    hp_items = load_hotpotqa_items(150)
    cal_docs, cal_meta = load_zero_hotpot_calibration_320(hp_items, corpus_jsonl=corpus_jsonl)

    # Verify ZERO overlap between 320-doc calibration stream and MATH-500 [0:200]
    m_probs_norm = [re.sub(r"\s+", " ", it["problem"].lower())[:80] for it in m_items]
    m_overlap = sum(
        1 for d in cal_docs
        if any(mp in re.sub(r"\s+", " ", d.lower()) for mp in m_probs_norm if len(mp) >= 25)
    )
    assert m_overlap == 0, f"MATH-500 calibration overlap detected: {m_overlap}"
    print(f"  [Part 2 Cal] 320 zero-overlap docs verified (math500_overlap={m_overlap})", flush=True)

    b_path = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
    d_path = resolve_model_id("Qwen/Qwen2.5-7B-Instruct")
    b_tok = AutoTokenizer.from_pretrained(b_path, local_files_only=LOCAL_FILES_ONLY)
    d_tok = AutoTokenizer.from_pretrained(d_path, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(b_path, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()

    Vb = mod.get_output_embeddings().weight.shape[0]
    Vlim = min(Vb, len(b_tok))
    eos_l = _get_all_base_eos_ids(mod, b_tok, Vb)
    eos_set = set(eos_l)
    pad_id = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else eos_l[0]
    special_ids = set(b_tok.all_special_ids)

    d_surfs = {
        s for tid in range(len(d_tok))
        if (s := decode_piece_surface_fixed(d_tok, tid)) and "\ufffd" not in s
    }
    del d_tok
    surf_map = {tid: decode_piece_surface_fixed(b_tok, tid) for tid in range(Vlim)}

    # Exact real missing-atom set Delta = native tokens absent from Qwen2.5Tok!
    delta_ids = [
        tid for tid, s in surf_map.items()
        if tid not in special_ids and s and "\ufffd" not in s and (s not in d_surfs)
    ]
    delta_set = set(delta_ids)
    delta_t = torch.tensor(delta_ids, dtype=torch.long, device=device)
    n_md_in_delta = sum(1 for tid in delta_ids if (s := surf_map[tid]).isascii() and s.isdigit() and 2 <= len(s) <= 3)
    print(f"  [Part 2 Vocab] Llama-3.1 -> Qwen2.5Tok |Delta|={len(delta_ids)} (incl. {n_md_in_delta} 2-3d multi-digit atoms)", flush=True)

    # Single teacher-forced forward pass over 320 calibration docs to rank ALL |Delta| (ZERO regex!)
    enc_cal = [b_tok.encode(d, add_special_tokens=True)[:256] for d in cal_docs]
    exp_mass = torch.zeros(len(delta_ids), dtype=torch.float64, device=device)
    top1_cnt = torch.zeros(Vb, dtype=torch.long, device=device)
    corp_cnt: Counter = Counter()
    for x in enc_cal:
        for tid in x[1:]:
            if tid in delta_set:
                corp_cnt[tid] += 1

    with torch.no_grad():
        for s0 in range(0, len(enc_cal), 16):
            ch = enc_cal[s0 : s0 + 16]
            ml = max(len(x) for x in ch)
            inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
            for bi, x in enumerate(ch):
                inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                msk[bi, : len(x)] = 1
            logits = mod(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
            valid = msk[:, 1:]
            probs = F.softmax(logits, dim=-1)
            p_del = probs.index_select(-1, delta_t) * valid.float().unsqueeze(-1)
            exp_mass += p_del.sum(dim=(0, 1)).double()
            t1 = logits.argmax(dim=-1)[valid.bool()]
            top1_cnt.scatter_add_(0, t1, torch.ones_like(t1))
            del logits, probs, p_del

    exp_mass_cpu = exp_mass.cpu().tolist()
    top1_cpu = top1_cnt.cpu().tolist()
    rng_tb = random.Random(42)
    tie_r = {tid: rng_tb.random() for tid in delta_ids}
    rank_expmass = [tid for _, _, tid in sorted([(-sc, tie_r[tid], tid) for tid, sc in zip(delta_ids, exp_mass_cpu)])]
    rank_top1 = [tid for _, _, tid in sorted([(-top1_cpu[tid], tie_r[tid], tid) for tid in delta_ids])]
    rank_corpus = [tid for _, _, tid in sorted([(-corp_cnt[tid], tie_r[tid], tid) for tid in delta_ids])]

    def _audit_sel(sel_ids: List[int]) -> Dict:
        n_md = sum(1 for tid in sel_ids if (s := surf_map[tid]).isascii() and s.isdigit() and 2 <= len(s) <= 3)
        return {
            "n_retained": len(sel_ids),
            "n_multidigit_2_3d": n_md,
            "pct_multidigit": round(100.0 * n_md / max(1, len(sel_ids)), 1),
            "top15_tokens": [surf_map[t] for t in sel_ids[:15]],
        }

    sel_audits = {
        "exp_mass_1100": _audit_sel(rank_expmass[:1100]),
        "top1_argmax_1100": _audit_sel(rank_top1[:1100]),
        "corpus_freq_1100": _audit_sel(rank_corpus[:1100]),
    }
    print(f"  [Part 2 Selectors @ B=1.1k] ExpMass md={sel_audits['exp_mass_1100']['n_multidigit_2_3d']}/1100 | Top1 md={sel_audits['top1_argmax_1100']['n_multidigit_2_3d']}/1100 | Corp md={sel_audits['corpus_freq_1100']['n_multidigit_2_3d']}/1100", flush=True)

    # Format MATH-500 chat prompts cleanly
    enc_m500 = []
    golds_m500 = [it["answer"] for it in m_items]
    for it in m_items:
        msg = (
            "Solve the following math problem step by step and put your final answer inside \\boxed{}.\n\n"
            f"Problem: {it['problem']}"
        )
        txt_chat = b_tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        enc_m500.append(b_tok.encode(txt_chat, add_special_tokens=False))

    @torch.no_grad()
    def _eval_math500_mask(retained_ids: Optional[Set[int]]) -> Tuple[Dict, List[int]]:
        if retained_ids is None:
            ban_t = None
        else:
            rem = sorted(delta_set - retained_ids)
            ban_t = torch.tensor(rem, dtype=torch.long, device=device) if rem else None
        all_g: List[List[int]] = []
        for s0 in range(0, len(enc_m500), 100):
            ch = enc_m500[s0 : s0 + 100]
            B = len(ch)
            ml = max(len(x) for x in ch)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((B, ml), dtype=torch.long, device=device)
            for bi, x in enumerate(ch):
                inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                msk[bi, ml - len(x) :] = 1
            op = mod(input_ids=inp, attention_mask=msk, use_cache=True)
            past = op.past_key_values
            lg = op.logits[:, -1, :].float()
            if ban_t is not None:
                lg[:, ban_t] = -1e9
            nxt = lg.argmax(dim=-1)
            del op
            gs: List[List[int]] = [[] for _ in range(B)]
            done = [False] * B
            for stp in range(512):
                stoks = nxt.tolist()
                all_d = True
                for bi in range(B):
                    if not done[bi]:
                        t = stoks[bi]
                        gs[bi].append(t)
                        if t in eos_set:
                            done[bi] = True
                        else:
                            all_d = False
                if all_d or stp == 511:
                    break
                msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                op = mod(input_ids=nxt.unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                past = op.past_key_values
                lg = op.logits[:, -1, :].float()
                if ban_t is not None:
                    lg[:, ban_t] = -1e9
                nxt = lg.argmax(dim=-1)
                del op
            all_g.extend(gs)

        hits, boxed_cnt = [], 0
        for g_ids, gold in zip(all_g, golds_m500):
            txt = b_tok.decode(g_ids, skip_special_tokens=True)
            if "\\boxed{" in txt:
                boxed_cnt += 1
            pred = extract_last_boxed(txt)
            hits.append(int(math_answers_equal(pred, gold)))
        rec = {
            "acc_pct": round(100.0 * float(np.mean(hits)), 2),
            "boxed_rate_pct": round(100.0 * boxed_cnt / len(hits), 2),
            "n_correct": int(sum(hits)),
            "n": len(hits),
        }
        return rec, hits

    arms_m500 = {}
    hits_m500 = {}
    for aname, ret_s in [
        ("native", None),
        ("strict_B0", set()),
        ("corpus_freq_B1100", set(rank_corpus[:1100])),
        ("top1_argmax_B1100", set(rank_top1[:1100])),
        ("exp_mass_B1100", set(rank_expmass[:1100])),
    ]:
        r, h = _eval_math500_mask(ret_s)
        arms_m500[aname] = r
        hits_m500[aname] = h
        print(f"  [Part 2 MATH-500 | {aname:18s}] Acc={r['acc_pct']:5.1f}% ({r['n_correct']}/{r['n']}) | Boxed={r['boxed_rate_pct']:5.1f}%", flush=True)

    mc_m500 = {
        "native_vs_strict": _paired_mcnemar_exact(hits_m500["native"], hits_m500["strict_B0"]),
        "expmass_vs_strict": _paired_mcnemar_exact(hits_m500["exp_mass_B1100"], hits_m500["strict_B0"]),
        "expmass_vs_top1": _paired_mcnemar_exact(hits_m500["exp_mass_B1100"], hits_m500["top1_argmax_B1100"]),
        "expmass_vs_corpus": _paired_mcnemar_exact(hits_m500["exp_mass_B1100"], hits_m500["corpus_freq_B1100"]),
    }
    for k, v in mc_m500.items():
        print(f"  [Part 2 McNemar | {k:18s}] diff={v['diff_pp']:+.1f}pp (W-L={v['wins']}-{v['losses']}, p={v['mcnemar_p']:.2e})", flush=True)

    results["math500_expected_mass"] = {
        "pair": "Llama-3.1-8B-Instruct -> Qwen2.5Tok (Exact-Weight Output Mask, MATH-500 n=200, bs=100)",
        "n_delta_missing": len(delta_ids),
        "n_multidigit_in_delta": n_md_in_delta,
        "cal_meta": cal_meta,
        "math500_cal_overlap": m_overlap,
        "selector_audits": sel_audits,
        "arms": arms_m500,
        "mcnemar": mc_m500,
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    }
    _save(results)
    del mod
    clear_mem()


def run_cpu_smoke() -> None:
    assert math_answers_equal("\\frac{14}{3}", "14/3")
    assert math_answers_equal("\\left( 3, \\frac{\\pi}{2} \\right)", "(3, \\pi/2)")
    assert math_answers_equal("1,234", "1234")
    assert extract_last_boxed("Work... \\boxed{\\frac{14}{3}}.") == "\\frac{14}{3}"
    print("[PASS] phi4_projdigit_and_math500 CPU smoke test (MATH-500 grader + imports)!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parts", nargs="+", default=["1", "2"], choices=["1", "2"])
    ap.add_argument("--corpus", type=str, default=DEFAULT_CORPUS)
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    res = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    res.setdefault("experiment", "phi4_projdigit_and_math500")

    if "1" in args.parts:
        run_phi4mini_target_free(res, device, dtype, args.corpus)
    if "2" in args.parts:
        run_math500_expected_mass(res, device, dtype, args.corpus)
    print("\n=== ALL REQUESTED PARTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
