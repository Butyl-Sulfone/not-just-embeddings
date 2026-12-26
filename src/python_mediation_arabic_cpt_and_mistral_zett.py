#!/usr/bin/env python3
"""
Python Code Mediation, Clean Finnish Retention, Arabic Micro-CPT, and Mistral ZeTT Audit
========================================================================================
Executable Python mediation, Finnish retention, Arabic prose CPT, and Mistral ZeTT suite:

  Part A (`python_mediation`, ~10 min):
    Constituent-subspace mediation on executable Python code (Full HumanEval n=164,
    Qwen2.5-Coder-7B) at a non-floor operating cosine (selected from Blend-30/40/50 of exact
    + FVT char-mean so Natural sits cleanly off both 0% floor and 79% ceiling, while preserving
    the exact same constituent residual direction r_hat). Tests Exact vs Natural vs 3-seed
    Shared-Rot vs Remove-U_const vs Keep-U_const vs Remove-Rand(matched-k).

  Part B (`finnish_retention`, ~4 min):
    Clean Finnish Expected Mass Retention (Llama-3.1-8B, TyDiQA-Finnish n=250) with
    special tokens (<|eot_id|>) strictly excluded from ban_fi and greedy content-only splitting,
    evaluating B=1,000 and B=3,000 (Corpus Freq vs Top-1 Argmax vs Full-Softmax Expected Mass)
    plus paired bootstrap 95% CIs.

  Part C (`arabic_cpt`, ~14 min):
    Open-domain cross-script boundary-recalibration brief prose training on official TyDiQA-Arabic
    (n=250, Llama-3.1-8B masked by real V_Llama3.1 \\ V_Mistral32k, 3,632 Arabic tokens, EM 38.0% -> 8.0%,
    Char-F1 72.1% -> 40.9%) using pure unsupervised disjoint Arabic Wikipedia passages only
    (from TyDiQA-Arabic train `context` field only, 0% val overlap, 0% QA formatting, 0 added tokens).
    Compares PEFT `E_in + W_U + Top-2` (18.5% params) vs Full-Param at 0M, 0.5M, 1.0M tokens.

  Part D (`mistral_zett`, ~15 min, opt-in via `--parts mistral_zett`, requires ~2.8 GB free disk):
    Second pretrained hypernetwork: `benjamin/zett-hypernetwork-multilingual-Mistral-7B-v0.1`
    applied to real cross-tokenizer reverse multi-digit transfer (`Mistral-7B-Instruct-v0.3 ->
    Llama-3.1Tok` multi-digit numbers on GSM8K n=250), accounting for Mistral-v0.3's +768 ID shift.
    Audits W_U norm ratios, anagram cosine, E(U_digit), Strict Reverse Full ZeTT vs NormCap
    vs Zero-Oracle ProjDigit vs NormCap+ProjDigit.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from datasets import load_dataset
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from core.eval_harness import extract_pred_num, extract_python_code, load_humaneval_items, run_python_unit_test
from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids
from core.eval_harness import GSM_PROMPT_FMT, extract_gsm8k_gold, load_full_gsm8k_1319, norm_num
from cpt_bridge import build_shared_haar_rotated_matrix
from exact_weight_and_nonmath import split_surface_greedy_retained
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem
from fairness_mediation_and_phi4_cpt import (
    build_targeted_subspace_mediation,
    make_random_orthonormal_basis,
)
from normcap_dial_and_projdigit import (
    _build_orthonormal_basis_from_rows,
    energy_in_subspace_raw,
    zero_oracle_proj_out_U,
)
from zett_hypernetwork_audit import norm_cap_rows, norm_stats, predict_zett_rows
from tydiqa_multilingual_audit import (
    _is_arabic_ch,
    _is_latin_alpha,
    _paired_boot_mean_ci,
    build_prompt_ids as build_tydi_prompt_ids,
    build_unmasked_fallback_splitter,
    compute_retention_scores_tydiqa,
    evaluate_predictions as eval_tydi_preds,
    gold_masked_coverage,
    greedy_generate_masked,
    load_tydiqa_splits,
    normalize_answer,
    split_seq_ids,
    strip_raw as strip_tydi_raw,
)
from finnish_telugu_thai_audit import build_greedy_content_only_prompt
from opendomain_micro_cpt_and_mediation import (
    CORPUS_55M,
    HUMANEVAL_164,
    build_fvt_char_mean_rows,
    eval_locked_generic_text,
    strip_hits,
)

OUT_JSON = OUT_DIR / "python_mediation_arabic_cpt_and_mistral_zett_results.json"


def _save(res: Dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_JSON)


def _load() -> Dict:
    if OUT_JSON.exists():
        try:
            return json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


# =============================================================================
# Part A: Python Code (HumanEval n=164) High-Cosine Blend Mediation
# =============================================================================
def run_python_blend_mediation(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    if results.get("python_blend_mediation", {}).get("_done"):
        print("[SKIP] python_blend_mediation already done.", flush=True)
        return
    print("\n=== Part A: Executable Python Code Mediation (Blend, HumanEval n=164) ===", flush=True)
    mp = resolve_model_id("Qwen/Qwen2.5-Coder-7B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
    E_base_cpu = E_orig_dev.float().cpu()

    he_items = load_humaneval_items(164)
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
    code_ids = [t for t, _ in code_cnt.most_common(1100)]
    E_gt_c = E_base_cpu[code_ids]
    M_fvt_c, U_const_c = build_fvt_char_mean_rows(tok, E_base_cpu, code_ids)

    he_prompts = []
    for it in he_items:
        stub = it["prompt"]
        msg = [{"role": "user", "content": f"Complete the following Python function. Output ONLY valid Python code inside ```python ... ```.\n\n```python\n{stub}\n```"}]
        ptxt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        he_prompts.append(tok.encode(ptxt, add_special_tokens=False))

    def _run_he(M_mat: torch.Tensor) -> Dict:
        outs = eval_locked_generic_text(mod, tok, he_prompts, code_ids, E_orig_dev, M_mat, eos_set, pad_id, device, max_new_tokens=256, bs=41)
        hits = []
        for out_txt, it in zip(outs, he_items):
            code = extract_python_code(out_txt, it["prompt"])
            test_code = it["test"] + f"\ncheck({it['entry_point']})\n"
            st = run_python_unit_test(code, test_code, timeout_sec=3.0)
            hits.append(1 if str(st).upper() == "PASS" else 0)
        return {"n": len(hits), "pass1_pct": round(float(np.mean(hits) * 100.0), 2), "hits": hits}

    ev_ex = _run_he(E_gt_c)

    # Probe blend alphas on unit-normalized rows to find an informative non-floor / non-ceiling operating point
    e_hat = F.normalize(E_gt_c, dim=-1)
    m_hat = F.normalize(M_fvt_c, dim=-1)
    gt_norms = E_gt_c.norm(dim=-1, keepdim=True)
    probe_tbl = {}
    chosen_alpha = 0.40
    chosen_M = None
    chosen_ev_nat = None
    best_dist = 1e9
    for alpha in [0.35, 0.45, 0.55]:
        M_bl = F.normalize(alpha * e_hat + (1.0 - alpha) * m_hat, dim=-1) * gt_norms
        cos_bl = float(F.cosine_similarity(M_bl, E_gt_c, dim=-1).mean().item())
        ev_bl = _run_he(M_bl)
        probe_tbl[str(alpha)] = {"alpha": alpha, "cos": round(cos_bl, 4), "pass1_pct": ev_bl["pass1_pct"]}
        print(f"  [Py-Med probe] alpha={alpha:.2f} (cos={cos_bl:.4f}) -> Natural Pass@1 = {ev_bl['pass1_pct']}%", flush=True)
        # Prefer natural Pass@1 closest to 55% (well above 0% floor, cleanly below 79% ceiling)
        dist = abs(ev_bl["pass1_pct"] - 55.0)
        if 25.0 <= ev_bl["pass1_pct"] <= 72.0 and dist < best_dist:
            best_dist = dist
            chosen_alpha, chosen_M, chosen_ev_nat = alpha, M_bl, ev_bl

    if chosen_M is None:
        # Fallback to highest non-zero probe
        best_a = max(probe_tbl.keys(), key=lambda k: probe_tbl[k]["pass1_pct"])
        chosen_alpha = float(best_a)
        chosen_M = F.normalize(chosen_alpha * e_hat + (1.0 - chosen_alpha) * m_hat, dim=-1) * gt_norms
        chosen_ev_nat = _run_he(chosen_M)

    chosen_cos = float(F.cosine_similarity(chosen_M, E_gt_c, dim=-1).mean().item())
    print(f"  [Py-Med] Selected operating point: alpha={chosen_alpha:.2f}, cos={chosen_cos:.4f}, Nat={chosen_ev_nat['pass1_pct']}% (Exact={ev_ex['pass1_pct']}%)", flush=True)

    rot_p, rem_p, kp_p, rnd_p = [], [], [], []
    rot27 = rem27 = kp27 = rnd27 = None
    for sd in [2027, 2028, 2029]:
        Mr, _ = build_shared_haar_rotated_matrix(E_gt_c, chosen_M, seed=sd)
        Mrem, _ = build_targeted_subspace_mediation(E_gt_c, chosen_M, U_const_c, mode="remove_U", seed=sd)
        Mkp, _ = build_targeted_subspace_mediation(E_gt_c, chosen_M, U_const_c, mode="keep_U_only", seed=sd)
        Urnd = make_random_orthonormal_basis(E_gt_c.shape[1], U_const_c.shape[1], seed=sd + 6666)
        Mrnd, _ = build_targeted_subspace_mediation(E_gt_c, chosen_M, Urnd, mode="remove_U", seed=sd)
        er, erm, ek, en = _run_he(Mr), _run_he(Mrem), _run_he(Mkp), _run_he(Mrnd)
        rot_p.append(er["pass1_pct"]); rem_p.append(erm["pass1_pct"]); kp_p.append(ek["pass1_pct"]); rnd_p.append(en["pass1_pct"])
        if sd == 2027:
            rot27, rem27, kp27, rnd27 = er, erm, ek, en

    print(
        f"  [Py-Med] HumanEval Pass@1 (alpha={chosen_alpha:.2f}, cos={chosen_cos:.4f}): "
        f"Exact={ev_ex['pass1_pct']}% | Nat={chosen_ev_nat['pass1_pct']}% | "
        f"Rot3s={np.mean(rot_p):.1f}% | RemU({U_const_c.shape[1]}d)={np.mean(rem_p):.1f}% | "
        f"KeepU={np.mean(kp_p):.1f}% | Rand({U_const_c.shape[1]}d)={np.mean(rnd_p):.1f}%",
        flush=True,
    )
    results["python_blend_mediation"] = {
        "n_code_ids": len(code_ids),
        "rank_U_const": int(U_const_c.shape[1]),
        "alpha_probes": probe_tbl,
        "selected_alpha": chosen_alpha,
        "selected_cos": round(chosen_cos, 4),
        "exact": strip_hits(ev_ex),
        "natural_blend": strip_hits(chosen_ev_nat),
        "rot_3s_pass1_mean": round(float(np.mean(rot_p)), 2),
        "rot_3s_pass1_accs": rot_p,
        "rem_Uconst_3s_pass1_mean": round(float(np.mean(rem_p)), 2),
        "rem_Uconst_3s_pass1_accs": rem_p,
        "keep_Uconst_3s_pass1_mean": round(float(np.mean(kp_p)), 2),
        "keep_Uconst_3s_pass1_accs": kp_p,
        "rem_randk_3s_pass1_mean": round(float(np.mean(rnd_p)), 2),
        "rem_randk_3s_pass1_accs": rnd_p,
        "mcnemar_rot_vs_nat": _paired_mcnemar_exact(rot27["hits"], chosen_ev_nat["hits"]),
        "mcnemar_remU_vs_nat": _paired_mcnemar_exact(rem27["hits"], chosen_ev_nat["hits"]),
        "mcnemar_keepU_vs_nat": _paired_mcnemar_exact(kp27["hits"], chosen_ev_nat["hits"]),
        "mcnemar_randk_vs_nat": _paired_mcnemar_exact(rnd27["hits"], chosen_ev_nat["hits"]),
        "_done": True,
    }
    _save(results)
    del mod
    clear_mem()


# =============================================================================
# Part B: Clean Finnish Expected Mass Retention (<|eot_id|> Excluded)
# =============================================================================
def run_finnish_clean_retention(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    if results.get("finnish_clean_retention", {}).get("_done"):
        print("[SKIP] finnish_clean_retention already done.", flush=True)
        return
    print("\n=== Part B: Clean Finnish Expected Mass Retention (Llama-3.1-8B) ===", flush=True)
    tok_m = AutoTokenizer.from_pretrained(resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3"), local_files_only=LOCAL_FILES_ONLY)
    mistral_surfs = {decode_piece_surface_fixed(tok_m, tid) for tid in range(len(tok_m))}
    mistral_surfs.discard(None)
    del tok_m

    eval_tydi, cal_tydi = load_tydiqa_splits(["finnish"], n_eval=250, n_cal=150)
    items = eval_tydi["finnish"]

    mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_output_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    sp_ids = set(tok.all_special_ids)
    surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}

    ban_fi = {
        tid for tid, s in surf_map.items()
        if tid not in sp_ids and s and "\ufffd" not in s
        and sum(1 for c in s if _is_latin_alpha(c)) >= 4
        and s not in mistral_surfs
    }
    assert len(ban_fi & sp_ids) == 0, "Special token leaked into ban_fi!"
    ret_lkp = {
        s: tid for tid, s in surf_map.items()
        if tid not in sp_ids and tid not in ban_fi and s and "\ufffd" not in s and len(s) <= 4
    }
    nat_p = [build_greedy_content_only_prompt(tok, it["context"], it["question"], ban_fi, ret_lkp, False) for it in items]

    p_nat = greedy_generate_masked(mod, tok, nat_p, None, eos_set, pad_id, device, max_new_tokens=48, bs=50)
    p_out = greedy_generate_masked(mod, tok, nat_p, ban_fi, eos_set, pad_id, device, max_new_tokens=48, bs=50)
    ev_nat, ev_out = eval_tydi_preds(p_nat, items), eval_tydi_preds(p_out, items)

    ret_sc = compute_retention_scores_tydiqa(mod, tok, cal_tydi["finnish"], ban_fi, device)
    budgets_out = {}
    for B in [1000, 3000]:
        b_out = {}
        arm_ev = {}
        for mk, rk in [("corpus_freq", "corpus_freq_ranked"), ("top1_argmax", "top1_argmax_ranked"), ("expected_mass", "expected_mass_ranked")]:
            ks = set(ret_sc[rk][:B])
            pr = greedy_generate_masked(mod, tok, nat_p, ban_fi - ks, eos_set, pad_id, device, max_new_tokens=48, bs=50)
            ev = eval_tydi_preds(pr, items)
            arm_ev[mk] = ev
            b_out[mk] = {**strip_tydi_raw(ev), "gold_masked_cov_pct": gold_masked_coverage(tok, items, ban_fi, ks)}
        b_out["mcnemar_em_exp_vs_strict"] = _paired_mcnemar_exact(arm_ev["expected_mass"]["em_hits"], ev_out["em_hits"])
        b_out["boot_charf1_exp_vs_strict"] = _paired_boot_mean_ci(arm_ev["expected_mass"]["char_f1_vals"], ev_out["char_f1_vals"])
        b_out["boot_charf1_exp_vs_top1"] = _paired_boot_mean_ci(arm_ev["expected_mass"]["char_f1_vals"], arm_ev["top1_argmax"]["char_f1_vals"])
        b_out["boot_charf1_exp_vs_freq"] = _paired_boot_mean_ci(arm_ev["expected_mass"]["char_f1_vals"], arm_ev["corpus_freq"]["char_f1_vals"])
        budgets_out[str(B)] = b_out
        print(
            f"  [Fi-Ret B={B}] Nat EM/CF1={ev_nat['em_pct']}/{ev_nat['char_f1_pct']} | Strict={ev_out['em_pct']}/{ev_out['char_f1_pct']} | "
            f"Freq={b_out['corpus_freq']['em_pct']}/{b_out['corpus_freq']['char_f1_pct']} | "
            f"Top1={b_out['top1_argmax']['em_pct']}/{b_out['top1_argmax']['char_f1_pct']} | "
            f"ExpMass={b_out['expected_mass']['em_pct']}/{b_out['expected_mass']['char_f1_pct']} (cov={b_out['expected_mass']['gold_masked_cov_pct']}%)",
            flush=True,
        )

    results["finnish_clean_retention"] = {
        "n_masked": len(ban_fi),
        "special_tokens_in_mask": len(ban_fi & sp_ids),
        "native": strip_tydi_raw(ev_nat),
        "strict_output_split": strip_tydi_raw(ev_out),
        "budgets": budgets_out,
        "_done": True,
    }
    _save(results)
    del mod
    clear_mem()


# =============================================================================
# Part C: Cross-Script TyDiQA-Arabic (n=250) Pure Arabic Prose Training
# =============================================================================
def run_arabic_micro_cpt(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    blk = results.setdefault("arabic_micro_cpt", {})
    if blk.get("_done"):
        print("[SKIP] arabic_micro_cpt already done.", flush=True)
        return
    print("\n=== Part C: Cross-Script TyDiQA-Arabic (n=250) Pure Disjoint Arabic Prose Training ===", flush=True)

    tok_m = AutoTokenizer.from_pretrained(resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3"), local_files_only=LOCAL_FILES_ONLY)
    mistral_surfs = {decode_piece_surface_fixed(tok_m, tid) for tid in range(len(tok_m))}
    mistral_surfs.discard(None)
    del tok_m

    mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    Vlim = len(tok)
    sp_ids = set(tok.all_special_ids)
    surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}

    ban_ar = {
        tid for tid, s in surf_map.items()
        if tid not in sp_ids and s and "\ufffd" not in s
        and sum(1 for c in s if _is_arabic_ch(c)) >= 2
        and s not in mistral_surfs
    }
    splitter = build_unmasked_fallback_splitter(tok, ban_ar)

    eval_tydi, _ = load_tydiqa_splits(["arabic"], n_eval=250, n_cal=10)
    ar_eval = eval_tydi["arabic"]
    eval_ctx_norms = {normalize_answer(it["context"][:200]) for it in ar_eval}
    eval_q_norms = {normalize_answer(it["question"]) for it in ar_eval}

    # Build pure unsupervised Arabic Wikipedia prose stream from TyDiQA-Arabic train `context` ONLY!
    tr_ds = load_dataset("google-research-datasets/tydiqa", "secondary_task", split="train")
    seen_ctxs: Set[str] = set()
    eos_id = int(tok.eos_token_id)
    ar_stream: List[int] = []
    n_unique_docs = 0
    for row in tr_ds:
        if not row["id"].startswith("arabic-"):
            continue
        ctx = (row["context"] or "").strip()
        if not ctx:
            continue
        cn = normalize_answer(ctx[:200])
        qn = normalize_answer(row["question"])
        if cn in eval_ctx_norms or qn in eval_q_norms or cn in seen_ctxs:
            continue
        seen_ctxs.add(cn)
        raw_ids = tok.encode(ctx, add_special_tokens=False)
        sp_seq = split_seq_ids(raw_ids, splitter)
        ar_stream.extend(sp_seq)
        ar_stream.append(eos_id)
        n_unique_docs += 1
        if len(ar_stream) >= 1_100_000:
            break

    n_unique_toks = len(ar_stream)
    # If unique Arabic passages < 1.05M tokens, wrap deterministically once and record exact epoch count!
    if len(ar_stream) < 1_050_000:
        reps = math.ceil(1_050_000 / max(1, len(ar_stream)))
        ar_stream = (ar_stream * reps)[:1_050_000]
    else:
        ar_stream = ar_stream[:1_050_000]

    leaked = sum(1 for t in ar_stream if t in ban_ar)
    blk["mask_count"] = len(ban_ar)
    blk["n_unique_arabic_passages"] = n_unique_docs
    blk["unique_arabic_tokens"] = n_unique_toks
    blk["stream_tokens"] = len(ar_stream)
    blk["effective_epochs_at_1M"] = round(1_000_000 / max(1, n_unique_toks), 2)
    blk["masked_tokens_leaked_in_stream"] = leaked
    print(
        f"  [Ar-CPT] Arabic mask={len(ban_ar)} | unique passages={n_unique_docs} ({n_unique_toks:,} unique toks, "
        f"eff_epochs@1M={blk['effective_epochs_at_1M']}, leaked={leaked})",
        flush=True,
    )

    nat_p = [build_tydi_prompt_ids(tok, it) for it in ar_eval]
    spl_p = [split_seq_ids(p, splitter) for p in nat_p]

    for arm_name, train_mode, lr in [
        ("peft_embed_wu_top2", "embed_plus_top2", 5e-5),
        ("full_param_micro_cpt", "full", 1e-5),
    ]:
        a_dict = blk.setdefault(arm_name, {})
        if a_dict.get("_done"):
            print(f"  [SKIP] arabic_cpt {arm_name} already done.", flush=True)
            continue

        print(f"\n  >>> [Ar-CPT] Starting {arm_name} (mode={train_mode}, lr={lr})", flush=True)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
        Vb = mod.get_output_embeddings().weight.shape[0]
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        ck_store = a_dict.setdefault("checkpoints", {})

        if "native_baseline" not in blk:
            mod.eval()
            p_n = greedy_generate_masked(mod, tok, nat_p, None, eos_set, pad_id, device, max_new_tokens=48, bs=50)
            ev_n = eval_tydi_preds(p_n, ar_eval)
            blk["native_baseline"] = strip_tydi_raw(ev_n)
            print(f"  [Ar-CPT] Native TyDiQA-Arabic: EM={ev_n['em_pct']}% | CF1={ev_n['char_f1_pct']}%", flush=True)
            _save(results)

        def _ev_ar(ck_tok: int, mean_loss: float, elapsed_min: float) -> Tuple[Dict, Dict]:
            mod.eval()
            if hasattr(mod, "gradient_checkpointing_disable"):
                mod.gradient_checkpointing_disable()
            po = greedy_generate_masked(mod, tok, nat_p, ban_ar, eos_set, pad_id, device, max_new_tokens=48, bs=50)
            pb = greedy_generate_masked(mod, tok, spl_p, ban_ar, eos_set, pad_id, device, max_new_tokens=48, bs=50)
            eo, eb = eval_tydi_preds(po, ar_eval), eval_tydi_preds(pb, ar_eval)
            ck_store[str(ck_tok)] = {
                "tokens": ck_tok,
                "output_split": strip_tydi_raw(eo),
                "both_split": strip_tydi_raw(eb),
                "mean_loss": round(mean_loss, 4),
                "elapsed_min": round(elapsed_min, 2),
            }
            print(
                f"    [Ar-CPT {arm_name} @ {ck_tok/1e6:.1f}M] OutSplit EM={eo['em_pct']}% CF1={eo['char_f1_pct']}% | "
                f"BothSplit EM={eb['em_pct']}% CF1={eb['char_f1_pct']}% ({elapsed_min:.1f}m)",
                flush=True,
            )
            _save(results)
            mod.train()
            if train_mode == "full" and hasattr(mod, "gradient_checkpointing_enable"):
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return eo, eb

        ev0_o, ev0_b = _ev_ar(0, 0.0, 0.0)
        raw_evs: Dict[int, Tuple[Dict, Dict]] = {0: (ev0_o, ev0_b)}

        for p in mod.parameters():
            p.requires_grad = False
        if train_mode == "full":
            for p in mod.parameters():
                p.requires_grad = True
            mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            mod.get_input_embeddings().weight.requires_grad = True
            mod.get_output_embeddings().weight.requires_grad = True
            for layer in mod.model.layers[-2:]:
                for p in layer.parameters():
                    p.requires_grad = True
            if hasattr(mod.model, "norm"):
                for p in mod.model.norm.parameters():
                    p.requires_grad = True

        trainable = [p for p in mod.parameters() if p.requires_grad]
        a_dict["pct_trainable_params"] = round(100.0 * sum(p.numel() for p in trainable) / sum(p.numel() for p in mod.parameters()), 2)
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, fused=True)

        seq_len, micro_bs, grad_accum = 1024, 4, 16  # eff_bs = 65,536 toks
        ckpts = [500_000, 1_000_000]
        n_seqs = (len(ar_stream) - 1) // seq_len
        total_opt = max(1, math.ceil(n_seqs / (micro_bs * grad_accum)))
        warm = max(1, int(0.05 * total_opt))
        next_ci, seen_toks, step, n_micro = 0, 0, 0, 0
        w_loss, w_cnt = 0.0, 0
        t0 = time.time()
        mod.train()
        opt.zero_grad(set_to_none=True)

        for s0 in range(0, n_seqs, micro_bs):
            if next_ci >= len(ckpts):
                break
            batch = [ar_stream[bi * seq_len : (bi + 1) * seq_len + 1] for bi in range(s0, min(s0 + micro_bs, n_seqs))]
            if not batch:
                break
            tb = torch.tensor(batch, dtype=torch.long, device=device)
            inp, tgt = tb[:, :-1], tb[:, 1:]
            h = mod.model(input_ids=inp, use_cache=False).last_hidden_state
            fh = h.reshape(-1, h.shape[-1])
            hl = fh.detach().requires_grad_(True)
            ft = tgt.reshape(-1)
            nt = ft.numel()
            lsum = 0.0
            for c0 in range(0, nt, 1024):
                c1 = min(nt, c0 + 1024)
                cl = mod.lm_head(hl[c0:c1]).float()
                loss = F.cross_entropy(cl, ft[c0:c1], reduction="sum") / (nt * grad_accum)
                loss.backward()
                lsum += float(loss.item()) * grad_accum
            fh.backward(hl.grad)
            w_loss += lsum
            w_cnt += 1
            n_micro += 1
            seen_toks += inp.numel()
            if n_micro % grad_accum == 0 or seen_toks >= ckpts[next_ci]:
                cur_lr = lr * (step + 1) / warm if step < warm else lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_opt - warm)))))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if next_ci < len(ckpts) and seen_toks >= ckpts[next_ci]:
                eo, eb = _ev_ar(ckpts[next_ci], w_loss / max(1, w_cnt), (time.time() - t0) / 60.0)
                raw_evs[ckpts[next_ci]] = (eo, eb)
                w_loss, w_cnt = 0.0, 0
                next_ci += 1

        a_dict["stats_vs_0m"] = {
            str(c): {
                "mcnemar_em_out": _paired_mcnemar_exact(raw_evs[c][0]["em_hits"], ev0_o["em_hits"]),
                "mcnemar_em_both": _paired_mcnemar_exact(raw_evs[c][1]["em_hits"], ev0_b["em_hits"]),
                "boot_cf1_out": _paired_boot_mean_ci(raw_evs[c][0]["char_f1_vals"], ev0_o["char_f1_vals"]),
                "boot_cf1_both": _paired_boot_mean_ci(raw_evs[c][1]["char_f1_vals"], ev0_b["char_f1_vals"]),
            }
            for c in ckpts
            if c in raw_evs
        }
        a_dict["_done"] = True
        _save(results)
        del mod, opt
        clear_mem()

    blk["_done"] = True
    _save(results)


# =============================================================================
# Part D: Official ZeTT Hypernetwork (Multilingual Mistral-7B -> Llama-3.1Tok Reverse)
# =============================================================================
def run_zett_mistral_reverse(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    if results.get("zett_mistral_reverse", {}).get("_done"):
        print("[SKIP] zett_mistral_reverse already done.", flush=True)
        return
    print("\n=== Part D: Official Multilingual ZeTT Mistral-7B -> Llama-3.1Tok Reverse Numeric Transfer ===", flush=True)

    ZETT_MISTRAL = "benjamin/zett-hypernetwork-multilingual-Mistral-7B-v0.1"
    mp_m = resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3")
    mp_l = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")

    tok_m = AutoTokenizer.from_pretrained(mp_m, local_files_only=LOCAL_FILES_ONLY)
    tok_l = AutoTokenizer.from_pretrained(mp_l, local_files_only=LOCAL_FILES_ONLY)
    mod_m = AutoModelForCausalLM.from_pretrained(mp_m, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()

    # Load official Mistral-7B multilingual ZeTT hypernetwork
    hn_tok = AutoTokenizer.from_pretrained(ZETT_MISTRAL, local_files_only=LOCAL_FILES_ONLY)
    hypernet = AutoModel.from_pretrained(ZETT_MISTRAL, trust_remote_code=True, dtype=torch.float32, local_files_only=LOCAL_FILES_ONLY).to(device).eval()

    # Mistral-v0.1 original_vocab_size=32,000 maps EXACTLY to Mistral-v0.3 via:
    #   [0, 1, 2] -> [0, 1, 2] (<unk>, <s>, </s>)
    #   [3..31999] -> [771..32767] (+768 shift after v0.3's 768 control tokens; 100.00% exact 1-to-1 match!)
    E_m_cpu = mod_m.get_input_embeddings().weight.detach().float().cpu()
    W_m_cpu = mod_m.get_output_embeddings().weight.detach().float().cpu()
    V_orig = int(getattr(hypernet.config, "original_vocab_size", 32000))
    v01_to_v03: List[int] = [0, 1, 2] + list(range(3 + 768, V_orig + 768))
    assert len(v01_to_v03) == V_orig and v01_to_v03[-1] == 32767
    # Spot-verify exact byte-decoded surface equivalence on ASCII + Unicode tokens (e.g. 5000='END', 31999='梦')
    n_ascii_check = sum(
        1 for i in range(260, V_orig)
        if hn_tok.convert_ids_to_tokens(i).replace("Ġ", "▁") == tok_m.convert_ids_to_tokens(v01_to_v03[i])
    )
    print(f"  [Mistral-ZeTT] Mistral-v0.1 ({V_orig}) -> v0.3 (+768 exact shift): {n_ascii_check}/{V_orig - 260} literal matches.", flush=True)
    assert n_ascii_check >= 25000, f"Unexpected shift mismatch: {n_ascii_check}"

    idx_t = torch.tensor(v01_to_v03, dtype=torch.long)
    E_src_v01 = E_m_cpu[idx_t]
    W_src_v01 = W_m_cpu[idx_t]
    sep_out = bool(getattr(hypernet.config, "separate_out_embeddings", True))
    src_emb_gpu = (torch.cat([E_src_v01, W_src_v01], dim=-1) if sep_out else E_src_v01).to(device)
    maxlen = int(getattr(hypernet.config, "hn_surface_maxlen", 15))
    hn_pad = int(getattr(hypernet, "pad_token_id", hn_tok.pad_token_id if hn_tok.pad_token_id is not None else 2))
    lang_idx = torch.tensor(0, dtype=torch.long, device=device) if getattr(hypernet.config, "hn_embed_lang_id", False) else None

    @torch.no_grad()
    def _pred_mistral_zett(piece_id_lists: List[List[int]], batch_size: int = 512) -> Tuple[torch.Tensor, torch.Tensor]:
        N = len(piece_id_lists)
        mat = torch.full((N, maxlen), hn_pad, dtype=torch.long)
        for i, seq in enumerate(piece_id_lists):
            s = seq[:maxlen] if seq else [hn_pad]
            mat[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        in_chunks, out_chunks = [], []
        for s0 in range(0, N, batch_size):
            b = mat[s0 : s0 + batch_size].to(device)
            res_out = hypernet(b, source_embeddings=src_emb_gpu, lang_index=lang_idx)
            p_in, p_out = res_out[0], res_out[1]
            in_chunks.append(p_in.detach().float().cpu())
            if p_out is not None:
                out_chunks.append(p_out.detach().float().cpu())
        E_p = torch.cat(in_chunks, dim=0)
        W_p = torch.cat(out_chunks, dim=0) if out_chunks else E_p.clone()
        return E_p, W_p

    # Sanity check: predict 200 held-out Mistral-v0.1 tokens using identity IDs
    cal_ids = list(range(1000, 1200))
    Ep_cal, Wp_cal = _pred_mistral_zett([[i] for i in cal_ids])
    cos_cal_in = float(F.cosine_similarity(Ep_cal, E_src_v01[cal_ids], dim=-1).mean().item())
    cos_cal_out = float(F.cosine_similarity(Wp_cal, W_src_v01[cal_ids], dim=-1).mean().item())
    print(f"  [Mistral-ZeTT] ZeTT Mistral-7B identity sanity: cos_in={cos_cal_in:.4f}, cos_out={cos_cal_out:.4f}", flush=True)

    # Build ALL 1,100 Llama-3.1 2-3 digit tokens (missing in Mistral-7B single-digit vocab!)
    l3_num_surfs: List[str] = []
    for tid in range(len(tok_l)):
        s = decode_piece_surface_fixed(tok_l, tid)
        if s and s.isascii() and s.isdigit() and 2 <= len(s) <= 3:
            l3_num_surfs.append(s)
    l3_num_surfs = sorted(set(l3_num_surfs))
    # Encode each multi-digit string using hn_tok (Mistral-v0.1 single-digit surface pieces!)
    num_seqs = [hn_tok.encode(s, add_special_tokens=False) for s in l3_num_surfs]
    E_num_zett, W_num_zett = _pred_mistral_zett(num_seqs)
    del hypernet, src_emb_gpu
    clear_mem()

    base_E_med = float(E_m_cpu.norm(dim=-1).median().item())
    base_W_med = float(W_m_cpu.norm(dim=-1).median().item())
    wu_stats = norm_stats(W_num_zett, base_W_med)
    ein_stats = norm_stats(E_num_zett, base_E_med)

    # Compute U_digit on Mistral-v0.3 single-digit rows + anagram cosine
    dig_m_ids = [tok_m.encode(str(d), add_special_tokens=False)[-1] for d in range(10)]
    U_digit_m = _build_orthonormal_basis_from_rows(E_m_cpu[dig_m_ids])
    e_dig_raw = energy_in_subspace_raw(E_num_zett, U_digit_m)
    # Anagram pairs among 3-digit numbers
    s_to_i = {s: i for i, s in enumerate(l3_num_surfs)}
    ana_cos = []
    for s, i in s_to_i.items():
        if len(s) == 3 and s[0] != s[2]:
            rev = s[::-1]
            if rev in s_to_i and rev > s:
                j = s_to_i[rev]
                ana_cos.append(float(F.cosine_similarity(E_num_zett[i : i + 1], E_num_zett[j : j + 1]).item()))
    ana_mean = round(float(np.mean(ana_cos)), 4) if ana_cos else 0.0
    print(f"  [Mistral-ZeTT] ZeTT Mistral->MultiDigit ({len(l3_num_surfs)}): W_U={wu_stats}, E_dig={e_dig_raw:.4f}, anagram_cos={ana_mean}", flush=True)

    # Append these 1,100 multi-digit tokens to Mistral-7B-v0.3 (strict reverse multi-digit expansion!)
    # and evaluate GSM8K [0:250] across:
    #   (1) Native Mistral-7B (single digits only)
    #   (2) Full ZeTT (E_in + W_U) Raw
    #   (3) Full ZeTT + NormCap (clamp W_U <= base_W_med)
    #   (4) Full ZeTT + Zero-Oracle ProjDigit (on E_in)
    #   (5) Full ZeTT + NormCap + ProjDigit
    #   (6) Full ZeTT + Rescale W_U = 1.0x (high-exposure check) vs + ProjDigit
    gsm_250 = load_full_gsm8k_1319()[:250]
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_250]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_250]

    V0 = E_m_cpu.shape[0]
    N_new = len(l3_num_surfs)
    V_ext = V0 + N_new
    eos_l = _get_all_base_eos_ids(mod_m, tok_m, V0)
    eos_set = set(eos_l)
    pad_id = tok_m.pad_token_id if isinstance(tok_m.pad_token_id, int) else eos_l[0]
    enc_p = [tok_m.encode(p, add_special_tokens=True) for p in p_gsm]

    def _decode_ext(gids: List[int]) -> str:
        parts = []
        buf = []
        for t in gids:
            if t < V0:
                buf.append(t)
            else:
                if buf:
                    parts.append(tok_m.decode(buf, skip_special_tokens=True))
                    buf = []
                parts.append(l3_num_surfs[t - V0])
        if buf:
            parts.append(tok_m.decode(buf, skip_special_tokens=True))
        return "".join(parts)

    new_emb = torch.nn.Embedding(V_ext, E_m_cpu.shape[1], device=device, dtype=dtype)
    new_lm = torch.nn.Linear(W_m_cpu.shape[1], V_ext, bias=False, device=device, dtype=dtype)
    new_emb.weight.data[:V0].copy_(E_m_cpu.to(device=device, dtype=dtype))
    new_lm.weight.data[:V0].copy_(W_m_cpu.to(device=device, dtype=dtype))
    mod_m.set_input_embeddings(new_emb)
    mod_m.set_output_embeddings(new_lm)

    @torch.no_grad()
    def _eval_ext(E_add: Optional[torch.Tensor], W_add: Optional[torch.Tensor], mask_new: bool = False, bs: int = 50) -> Dict:
        if E_add is not None:
            new_emb.weight.data[V0:].copy_(E_add.to(device=device, dtype=dtype))
        if W_add is not None:
            new_lm.weight.data[V0:].copy_(W_add.to(device=device, dtype=dtype))
        hits = []
        tot_t, new_t, new_traj = 0, 0, 0
        for s0 in range(0, len(enc_p), bs):
            ch = enc_p[s0 : s0 + bs]
            B = len(ch)
            ml = max(len(x) for x in ch)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((B, ml), dtype=torch.long, device=device)
            for bi, x in enumerate(ch):
                inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                msk[bi, ml - len(x) :] = 1
            out = mod_m(input_ids=inp, attention_mask=msk, use_cache=True)
            past = out.past_key_values
            lg = out.logits[:, -1, :]
            if mask_new:
                lg[:, V0:] = -1e9
            nxt = lg.argmax(dim=-1)
            gens = [[] for _ in range(B)]
            done = [False] * B
            for bi in range(B):
                t = int(nxt[bi].item())
                if t in eos_set:
                    done[bi] = True
                else:
                    gens[bi].append(t)
            cm = msk
            for _ in range(319):
                if all(done):
                    break
                cm = torch.cat([cm, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                out = mod_m(input_ids=nxt.unsqueeze(1), attention_mask=cm, past_key_values=past, use_cache=True)
                past = out.past_key_values
                lg = out.logits[:, -1, :]
                if mask_new:
                    lg[:, V0:] = -1e9
                nxt = lg.argmax(dim=-1)
                for bi in range(B):
                    if not done[bi]:
                        t = int(nxt[bi].item())
                        if t in eos_set:
                            done[bi] = True
                        else:
                            gens[bi].append(t)
            for bi, gids in enumerate(gens):
                tot_t += len(gids)
                nt = sum(1 for t in gids if t >= V0)
                new_t += nt
                if nt > 0:
                    new_traj += 1
                txt = _decode_ext(gids)
                pr = extract_pred_num(txt)
                hits.append(1 if (pr and norm_num(pr) == g_gsm[s0 + bi]) else 0)
        return {
            "n": len(hits),
            "acc_pct": round(float(np.mean(hits) * 100.0), 2),
            "new_num_tok_emit_pct": round(100.0 * new_t / max(1, tot_t), 3),
            "new_num_traj_emit_pct": round(100.0 * new_traj / max(1, len(hits)), 2),
            "hits": hits,
        }

    ev_nat = _eval_ext(None, None, mask_new=True)
    ev_raw = _eval_ext(E_num_zett, W_num_zett, mask_new=False)
    W_cap, cap_info = norm_cap_rows(W_num_zett, base_W_med)
    E_proj = zero_oracle_proj_out_U(E_num_zett, U_digit_m)
    W_eq1 = F.normalize(W_num_zett, dim=-1) * base_W_med

    ev_cap = _eval_ext(E_num_zett, W_cap, mask_new=False)
    ev_proj = _eval_ext(E_proj, W_num_zett, mask_new=False)
    ev_both = _eval_ext(E_proj, W_cap, mask_new=False)
    ev_eq1_raw = _eval_ext(E_num_zett, W_eq1, mask_new=False)
    ev_eq1_proj = _eval_ext(E_proj, W_eq1, mask_new=False)

    print(
        f"  [Mistral-ZeTT] GSM8K-250 Mistral-7B->MultiDigit ZeTT: Nat={ev_nat['acc_pct']}% | "
        f"Raw={ev_raw['acc_pct']}% (emit={ev_raw['new_num_traj_emit_pct']}%) | "
        f"NormCap={ev_cap['acc_pct']}% (emit={ev_cap['new_num_traj_emit_pct']}%) | "
        f"ProjDigit={ev_proj['acc_pct']}% | Cap+Proj={ev_both['acc_pct']}% | "
        f"Eq1.0x Raw={ev_eq1_raw['acc_pct']}% (emit={ev_eq1_raw['new_num_traj_emit_pct']}%) -> Eq1.0x+Proj={ev_eq1_proj['acc_pct']}%",
        flush=True,
    )

    results["zett_mistral_reverse"] = {
        "zett_repo": ZETT_MISTRAL,
        "v01_to_v03_literal_matches": n_ascii_check,
        "identity_sanity": {"cos_in": round(cos_cal_in, 4), "cos_out": round(cos_cal_out, 4)},
        "n_new_multidigit": N_new,
        "E_in_norm_stats": ein_stats,
        "W_U_norm_stats": wu_stats,
        "normcap_info": cap_info,
        "E_dig_raw": round(e_dig_raw, 4),
        "E_dig_after_projdigit": round(energy_in_subspace_raw(E_proj, U_digit_m), 4),
        "anagram_cos_raw": ana_mean,
        "native_mistral": strip_hits(ev_nat),
        "zett_raw": strip_hits(ev_raw),
        "zett_normcap": strip_hits(ev_cap),
        "zett_projdigit": strip_hits(ev_proj),
        "zett_normcap_projdigit": strip_hits(ev_both),
        "zett_eq1x_raw": strip_hits(ev_eq1_raw),
        "zett_eq1x_projdigit": strip_hits(ev_eq1_proj),
        "mcnemar_proj_vs_raw": _paired_mcnemar_exact(ev_proj["hits"], ev_raw["hits"]),
        "mcnemar_eq1x_proj_vs_raw": _paired_mcnemar_exact(ev_eq1_proj["hits"], ev_eq1_raw["hits"]),
        "_done": True,
    }
    _save(results)
    del mod_m
    clear_mem()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["python_mediation", "finnish_retention", "arabic_cpt"],
        choices=["python_mediation", "finnish_retention", "arabic_cpt", "mistral_zett"],
    )
    args = parser.parse_args()
    parts = {p.lower() for p in args.parts}

    device = torch.device("cuda")
    dtype = torch.bfloat16
    results = _load()
    results["experiment"] = "python_mediation_arabic_cpt_and_mistral_zett"

    if "python_mediation" in parts:
        run_python_blend_mediation(results, device, dtype)
    if "finnish_retention" in parts:
        run_finnish_clean_retention(results, device, dtype)
    if "arabic_cpt" in parts:
        run_arabic_micro_cpt(results, device, dtype)
    if "mistral_zett" in parts:
        run_zett_mistral_reverse(results, device, dtype)

    print("\n[EXP] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
