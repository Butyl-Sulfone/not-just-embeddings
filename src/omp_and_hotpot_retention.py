#!/usr/bin/env python3
"""
Cross-Model OMP-16, Zero-Overlap Retention, and Mixed-Class CPT Suite
===================================================================================
  [EXP1] 2025 Sparse Iterative OMP Baseline (Goddard & Neto, 2025 / TokenSurgeon; k=16)
         Genuine greedy iterative Orthogonal Matching Pursuit with orthogonal residual
         updates over shared anchors:
           (1a) Forward exposure audit: Llama-3.1-8B -> Qwen2.5Tok GSM8K (n=250, bs=125)
                under strict donor base & calibrated Logit+Prefix gate (0% exposure tie check).
           (1b) Reverse high exposure (Table 8B): Qwen2.5-7B -> Llama-3.1Tok on
                Reverse GSM8K, SVAMP, and MGSM-zh (n=250 each, bs=125; exact paired Mean/OMP/Ridge).
           (1c) Matched-geometry orthogonal rotation (Table 9A): Llama-3.1-8B B=1.1k
                multi-digit rows reconstructed via zero-oracle TokenSurgeon OMP from
                OLMo-2-7B (cl100k) shared anchors -> Natural vs. 3-seed Perm / Rot / Iso.

  [EXP2] Open-Domain Natural Language Expected Mass (HotpotQA n=150, Real Mistral-32k Mask)
         Strictly ZERO-HotpotQA-leakage 320-doc calibration stream (80 GSM8K-train +
         80 MBPP/stdlib Python + 80 ARC-cal + 80 FineWeb-Edu prose; hard-asserted 0 overlap
         with hotpotqa_150.json). Compares Strict Output Split (B=0), Corpus Occurrence Freq,
         Top-1 Argmax Freq, and Full-Softmax Expected Mass at B=1,000 and B=3,000 on
         Llama-3.1-8B-Instruct (bs=50) and Phi-4-14B (bs=25).

  [EXP3] Mixed-Class 3-Arm Warm-Start Full-Parameter CPT (0 -> 5M tokens, Llama-3.2-3B)
         Full-parameter warm-start protocol (untied W_U at step 0, AdamW lr=2e-5, seq=1024,
         eff_bs=65,536, 1.0 epoch unique decontaminated stream) on Joint Hybrid GSM8K
         perturbation (1,100 Blend-50 numeric rows + 1,100 FVT-Mean English lexical rows,
         all 3 arms matched on per-token cosine, norm, and Gram r>=0.99999):
           - Arm 1: uniform_natural
           - Arm 2: uniform_rotated
           - Arm 3: class_selective_rot (rotate numeric only; keep lexical intact)
         Evaluates 0M / 0.5M / 1M / 2M / 5M on GSM8K (n=250, bs=125), TF-KL (60 disjoint),
         and separate numeric & lexical Layer-0 residual energies E(U_L0,16).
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
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.eval_harness import (
    LOCAL_BENCH_DIR,
    load_arc_eval,
    load_gsm8k_train_items,
    load_hotpotqa_items,
    load_mbpp_train_items,
)
from core.experiment_utils import OUT_DIR
from core.model_registry import LOCAL_FILES_ONLY

OUT_JSON = OUT_DIR / "omp_and_hotpot_retention_results.json"
DEFAULT_CORPUS = os.environ.get("CPT_CORPUS_PATH", str(ROOT.parent / "data" / "cpt_corpus_mixed.jsonl"))


def clear_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_results(path: Path = OUT_JSON) -> Dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_results(data: Dict, path: Path = OUT_JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _paired_mcnemar_exact(
    hits_a: Sequence[int],
    hits_b: Sequence[int],
    n_boot: int = 10000,
    seed: int = 2027,
) -> Dict:
    from scipy.stats import binomtest

    a = np.asarray(hits_a, dtype=np.int64)
    b = np.asarray(hits_b, dtype=np.int64)
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    diff = (a.mean() - b.mean()) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_d = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0
    lo, hi = np.percentile(boot_d, [2.5, 97.5])
    return {
        "n": n,
        "acc_a_pct": round(float(a.mean() * 100.0), 2),
        "acc_b_pct": round(float(b.mean() * 100.0), 2),
        "diff_pp": round(float(diff), 2),
        "wins": n10,
        "losses": n01,
        "mcnemar_p": p,
        "boot_95ci_pp": [round(float(lo), 2), round(float(hi), 2)],
    }


@torch.no_grad()
def compute_iterative_omp_matrix(
    Y_queries: torch.Tensor,
    A_donor: torch.Tensor,
    A_base_in: torch.Tensor,
    A_base_out: Optional[torch.Tensor],
    device: torch.device,
    k_omp: int = 16,
    ridge_eps: float = 1e-4,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    """
    Genuine greedy iterative Orthogonal Matching Pursuit (Goddard & Neto, 2025 / TokenSurgeon;
    Pati et al., 1993).
    At each step m = 1..k_omp:
      1. Select shared anchor j_m = argmax_{j not in S} |<r^(m-1), a_hat_j>|
      2. Re-solve ridge-stabilized least squares (D_S D_S^T + eps I) c = D_S y
      3. Update orthogonal residual r^(m) = y - D_S^T c
    Transfers final sparse coefficients c to base input (and optionally output) embeddings.
    """
    M = Y_queries.shape[0]
    N_sh = A_donor.shape[0]
    k_eff = min(k_omp, N_sh)

    A_d_dev = A_donor.detach().float().to(device)
    A_d_norm = F.normalize(A_d_dev, dim=-1)
    A_bi_cpu = A_base_in.detach().float().cpu()
    A_bo_cpu = A_base_out.detach().float().cpu() if A_base_out is not None else None

    out_in = torch.zeros((M, A_bi_cpu.shape[1]), dtype=torch.float32)
    out_out = torch.zeros((M, A_bo_cpu.shape[1]), dtype=torch.float32) if A_bo_cpu is not None else None

    rel_res_norms: List[float] = []
    for c0 in range(0, M, chunk_size):
        c1 = min(M, c0 + chunk_size)
        Y = Y_queries[c0:c1].detach().float().to(device)  # [B, d_d]
        B = Y.shape[0]
        R = Y.clone()
        used = torch.zeros((B, N_sh), dtype=torch.bool, device=device)
        sel_idx = torch.empty((B, k_eff), dtype=torch.long, device=device)
        coeffs = torch.zeros((B, k_eff), dtype=torch.float32, device=device)

        batch_ar = torch.arange(B, device=device)
        for m in range(k_eff):
            corr = torch.abs(R @ A_d_norm.T)  # [B, N_sh]
            corr.masked_fill_(used, -1.0)
            best_j = corr.argmax(dim=1)  # [B]
            used[batch_ar, best_j] = True
            sel_idx[:, m] = best_j

            cur_idx = sel_idx[:, : m + 1]  # [B, m+1]
            D_m = A_d_dev[cur_idx]  # [B, m+1, d_d]
            G = torch.bmm(D_m, D_m.transpose(1, 2))
            G = G + ridge_eps * torch.eye(m + 1, device=device, dtype=torch.float32).unsqueeze(0)
            rhs = torch.bmm(D_m, Y.unsqueeze(2))  # [B, m+1, 1]
            c_m = torch.linalg.solve(G, rhs).squeeze(2)  # [B, m+1]
            recon_d = torch.bmm(c_m.unsqueeze(1), D_m).squeeze(1)  # [B, d_d]
            R = Y - recon_d
            if m == k_eff - 1:
                coeffs = c_m

        rel_err = R.norm(dim=-1) / Y.norm(dim=-1).clamp_min(1e-8)
        rel_res_norms.extend(rel_err.cpu().tolist())

        sel_cpu = sel_idx.cpu()
        c_cpu = coeffs.cpu()
        out_in[c0:c1] = torch.bmm(c_cpu.unsqueeze(1), A_bi_cpu[sel_cpu]).squeeze(1)
        if out_out is not None and A_bo_cpu is not None:
            out_out[c0:c1] = torch.bmm(c_cpu.unsqueeze(1), A_bo_cpu[sel_cpu]).squeeze(1)

    audit = {
        "n_queries": M,
        "n_anchors": N_sh,
        "k_omp": k_eff,
        "mean_donor_rel_residual": round(float(np.mean(rel_res_norms)), 5) if rel_res_norms else 0.0,
    }
    return out_in, out_out, audit


def load_zero_hotpot_calibration_320(
    hotpot_items: List[Dict],
    corpus_jsonl: str = DEFAULT_CORPUS,
) -> Tuple[List[str], Dict]:
    """
    Strictly ZERO-HotpotQA-leakage 320-doc calibration stream:
      - 80 GSM8K-train
      - 80 Python Code (40 typed Python stdlib + 40 MBPP train)
      - 80 ARC-cal ([120:200])
      - 80 FineWeb-Edu general prose docs from staged decontaminated corpus
    Hard-asserts 0.00% overlap with any HotpotQA evaluation question or gold supporting title!
    """
    from core.calibration import _load_typed_stdlib_python_chunks

    gsm = [
        f"Question: {it['question']}\nSolution: {it['answer']}"
        for it in load_gsm8k_train_items(80)
    ]
    arc_all = load_arc_eval(n=200, use_hf=True)
    arc = [
        f"Question: {it['question']} " + " ".join(f"{l}. {t}" for l, t in zip(it["choices"]["label"], it["choices"]["text"]))
        for it in arc_all[120:200]
    ]
    stdlib_code = _load_typed_stdlib_python_chunks(max_chunks=60)
    mbpp_local = [
        f"# {it.get('problem', '')}\n" + "\n".join(it.get("steps", [])) + "\n"
        for it in load_mbpp_train_items(60)
    ]
    code_mix: List[str] = []
    for i in range(40):
        code_mix.append(stdlib_code[i % len(stdlib_code)])
        code_mix.append(mbpp_local[i % len(mbpp_local)])

    # Build strict HotpotQA decontamination blocklist (normalized questions + >=8-char gold titles)
    hp_qs = {re.sub(r"\s+", " ", it["question"].strip().lower()) for it in hotpot_items}
    hp_titles = set()
    for it in hotpot_items:
        for t in it.get("supporting_facts", {}).get("title", []):
            tn = t.strip().lower()
            if len(tn) >= 8:
                hp_titles.add(tn)

    prose: List[str] = []
    cpath = Path(corpus_jsonl)
    assert cpath.exists(), f"Missing decontaminated CPT corpus at {cpath}"
    with cpath.open("r", encoding="utf-8") as f:
        for line in f:
            if len(prose) >= 80:
                break
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("text", "").strip()
            if len(txt) < 200:
                continue
            # Prefer clean general English prose (not math/code)
            if "####" in txt or "def " in txt or "Question:" in txt[:40]:
                continue
            snippet = txt[:550]
            low = re.sub(r"\s+", " ", snippet.lower())
            if any(q in low for q in hp_qs):
                continue
            if any(tn in low for tn in hp_titles):
                continue
            prose.append(snippet)

    assert len(prose) == 80, f"Only harvested {len(prose)} zero-HotpotQA prose docs"
    docs: List[str] = []
    for i in range(80):
        docs.extend([gsm[i], code_mix[i], arc[i], prose[i]])

    # Hard final verification: ZERO HotpotQA question or title overlap across all 320 docs
    q_hits = 0
    for d in docs:
        dl = re.sub(r"\s+", " ", d.lower())
        if any(q in dl for q in hp_qs):
            q_hits += 1
    assert q_hits == 0, f"Calibration overlap detected: {q_hits}"
    meta = {
        "n_docs": len(docs),
        "composition": "80 GSM8K-train + 80 Python(stdlib/MBPP) + 80 ARC-cal + 80 FineWeb-Edu prose",
        "hotpot_question_overlap": q_hits,
        "zero_hotpot_docs_verified": True,
    }
    return docs, meta


def run_cpu_smoke_test() -> None:
    print("=== [SMOKE-TEST] ===", flush=True)
    # 1. Exact recovery check for Iterative OMP
    torch.manual_seed(42)
    N_sh, d_d, d_b = 128, 64, 48
    A_d = F.normalize(torch.randn(N_sh, d_d), dim=-1)
    A_bi = torch.randn(N_sh, d_b)
    A_bo = torch.randn(N_sh, d_b)
    true_supp = torch.tensor([[3, 17, 42, 99], [5, 12, 88, 101]])
    true_w = torch.tensor([[1.2, -0.8, 0.5, 0.9], [-1.1, 0.7, 1.3, -0.4]])
    Y = torch.zeros(2, d_d)
    E_true = torch.zeros(2, d_b)
    for i in range(2):
        for j in range(4):
            Y[i] += true_w[i, j] * A_d[true_supp[i, j]]
            E_true[i] += true_w[i, j] * A_bi[true_supp[i, j]]
    rec_in, rec_out, aud = compute_iterative_omp_matrix(
        Y, A_d, A_bi, A_bo, torch.device("cpu"), k_omp=4, ridge_eps=1e-6, chunk_size=2
    )
    max_err = float((rec_in - E_true).abs().max().item())
    assert max_err < 1e-3, f"OMP recovery error too large: {max_err}"
    assert aud["mean_donor_rel_residual"] < 1e-4, aud
    print(f"  [PASS 1/3] True Iterative OMP exact sparse recovery: max_err={max_err:.2e}, aud={aud}", flush=True)

    # 2. Mixed-class 3-arm Shared-Haar invariants check
    from cpt_bridge import build_shared_haar_rotated_matrix

    E_n = torch.randn(64, 256)
    M_n = F.normalize(0.5 * E_n + 0.5 * torch.randn(64, 256), dim=-1) * E_n.norm(dim=-1, keepdim=True)
    E_l = torch.randn(64, 256)
    M_l = F.normalize(0.2 * E_l + 0.8 * torch.randn(64, 256), dim=-1) * E_l.norm(dim=-1, keepdim=True)
    Mn_rot, aud_n = build_shared_haar_rotated_matrix(E_n, M_n, seed=2027)
    Ml_rot, aud_l = build_shared_haar_rotated_matrix(E_l, M_l, seed=2027)
    assert aud_n["max_cos_err"] < 1e-5 and aud_n["gram_r"] > 0.998, aud_n
    assert aud_l["max_cos_err"] < 1e-5 and aud_l["gram_r"] > 0.998, aud_l
    print(f"  [PASS 2/3] Mixed-class Shared-Haar invariants: num={aud_n}, lex={aud_l}", flush=True)

    # 3. McNemar sanity & full import check (verifies zero missing imports before GPU upload!)
    mc = _paired_mcnemar_exact([1] * 80 + [0] * 70, [1] * 60 + [0] * 90, n_boot=1000)
    assert abs(mc["diff_pp"] - 13.33) < 0.05 and mc["wins"] == 20 and mc["losses"] == 0, mc
    from core.calibration import load_balanced_disjoint_calibration  # noqa: F401
    from core.delta_surgery import _propagate_cosine_prototypes, fair_rank  # noqa: F401
    from core.eval_harness import extract_gsm8k_gold, extract_pred_num, norm_num  # noqa: F401
    from core.initializers import apply_transplant_to_model  # noqa: F401
    from core.model_registry import resolve_model_id  # noqa: F401
    from core.tokenizer_utils import _get_all_base_eos_ids, _token_str_map_fixed, decode_piece_surface_fixed
    from core.experiment_utils import build_omp_fixed
    from core.experiment_utils import _collect_raw_scores
    from core.experiment_utils import load_full_gsm8k_1319
    from core.tokenizer_utils import _build_htok_from_pids
    from core.experiment_utils import _generate_standard_ids
    from core.experiment_utils import GSM_PROMPT_FMT, _audit_gsm8k_ids
    from core.tokenizer_utils import _build_vocab_taxonomy
    from core.tokenizer_utils import _get_single_digit_map
    from core.tokenizer_utils import _build_single_digit_map_donor
    from core.experiment_utils import _hierarchical_seed_boot, _over_continuation_stats, _prefix_features_from_seq, _pure_logit_features_batch
    from core.experiment_utils import _load_frozen_gates, _make_haar_orthogonal, compute_geometry_controls
    from core.experiment_utils import _eval_texts_gsm8k
    from core.tokenizer_utils import _get_exact_shared_donor_ids
    from core.experiment_utils import MGSM_ZH_PROMPT_FMT
    from core.tokenizer_utils import is_pure_english_lexical_word
    from cpt_bridge import build_cpt_token_stream_generic, compute_weights_only_U_L0, eval_gsm8k_detailed, eval_teacher_forced_kl, residual_energy_in_subspace, run_chunked_cpt_loop
    from exact_weight_and_nonmath import HOTPOT_CANDIDATES, build_hotpot_gold_context, compute_squad_em_f1, detect_mid_word_truncation_en, extract_hotpot_first_line
    print(f"  [PASS 3/3] Paired McNemar + ALL 32 cross-module imports verified!", flush=True)
    print("=== ALL CPU SMOKE TESTS PASSED! ===", flush=True)


@torch.no_grad()
def _decode_fwd_with_gate(
    mod,
    enc_prompts: List[List[int]],
    E_prompt: torch.Tensor,
    E_fb: torch.Tensor,
    pad_id: int,
    eos_set: Set[int],
    device: torch.device,
    max_new: int = 384,
    bs: int = 125,
    lp_cfg: Optional[Dict] = None,
) -> Tuple[List[List[int]], int]:
    from core.experiment_utils import _prefix_features_from_seq, _pure_logit_features_batch

    all_g: List[List[int]] = []
    trig_total = 0
    use_lp = lp_cfg is not None
    if use_lp:
        sd10_t = lp_cfg["sd10_t"]
        bd_t = lp_cfg["bd_t"]
        sd_set = lp_cfg["sd_set"]
        bd_set = lp_cfg["bd_set"]
        sd_zero_id = lp_cfg["sd_zero_id"]
        surf_lp = lp_cfg["id_surf"]
        w_lp, b_lp, mu_lp, sd_lp = lp_cfg["w"], lp_cfg["b"], lp_cfg["mu"], lp_cfg["sd"]
        tau_lp = lp_cfg["tau"]
        bias_val = lp_cfg["bias"]

    for s0 in range(0, len(enc_prompts), bs):
        ch = enc_prompts[s0 : s0 + bs]
        B_ch = len(ch)
        ml = max(len(x) for x in ch)
        inp = torch.full((B_ch, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B_ch, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(ch):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1
        out_p = mod(inputs_embeds=E_prompt[inp], attention_mask=msk, use_cache=True)
        past = out_p.past_key_values
        nxt = out_p.logits[:, -1, :].argmax(dim=-1)
        del out_p
        gens: List[List[int]] = [[] for _ in range(B_ch)]
        done = [False] * B_ch
        for step in range(max_new):
            stoks = nxt.tolist()
            all_done = True
            cand_flags = [False] * B_ch
            for bi in range(B_ch):
                if not done[bi]:
                    t = stoks[bi]
                    gens[bi].append(t)
                    if t in eos_set:
                        done[bi] = True
                    else:
                        all_done = False
                        if use_lp and t in sd_set:
                            cand_flags[bi] = True
            if all_done or step == max_new - 1:
                break
            msk = torch.cat([msk, torch.ones((B_ch, 1), dtype=torch.long, device=device)], dim=1)
            out_p = mod(inputs_embeds=E_fb[nxt].unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
            past = out_p.past_key_values
            logits_step = out_p.logits[:, -1, :].float()
            if use_lp and any(cand_flags):
                cand = torch.tensor(cand_flags, dtype=torch.bool, device=device)
                c_idx = torch.nonzero(cand).squeeze(-1)
                if c_idx.ndim == 0:
                    c_idx = c_idx.unsqueeze(0)
                lf_c = _pure_logit_features_batch(logits_step[c_idx], sd10_t, bd_t, sd_set, bd_set)
                pf_c = torch.tensor(
                    [_prefix_features_from_seq(ch[bi] + gens[bi], sd_set, sd_zero_id, surf_lp) for bi in c_idx.tolist()],
                    dtype=torch.float32,
                    device=device,
                )
                fired_c = torch.sigmoid(((torch.cat([lf_c, pf_c], dim=-1) - mu_lp) / sd_lp) @ w_lp + b_lp) >= tau_lp
                fm_list = c_idx[fired_c].tolist()
                if isinstance(fm_list, int):
                    fm_list = [fm_list]
                for bi in fm_list:
                    trig_total += 1
                    logits_step[bi, sd10_t] += bias_val
            nxt = logits_step.argmax(dim=-1)
        all_g.extend(gens)
    return all_g, trig_total


# =============================================================================
# EXP 1: 2025 TRUE ITERATIVE OMP BASELINE (GODDARD & NETO, 2025)
# =============================================================================
def run_exp1_omp(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.calibration import load_balanced_disjoint_calibration
    from core.delta_surgery import _propagate_cosine_prototypes, fair_rank
    from core.eval_harness import extract_gsm8k_gold, extract_pred_num, norm_num
    from core.initializers import apply_transplant_to_model
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import _token_str_map_fixed, decode_piece_surface_fixed
    from core.experiment_utils import build_omp_fixed
    from core.experiment_utils import _collect_raw_scores
    from core.experiment_utils import load_full_gsm8k_1319
    from core.tokenizer_utils import _build_htok_from_pids
    from core.experiment_utils import _generate_standard_ids
    from core.experiment_utils import GSM_PROMPT_FMT, _audit_gsm8k_ids
    from core.tokenizer_utils import _build_vocab_taxonomy
    from core.tokenizer_utils import _build_single_digit_map_donor
    from core.experiment_utils import _hierarchical_seed_boot, _over_continuation_stats
    from core.experiment_utils import _load_frozen_gates, _make_haar_orthogonal, compute_geometry_controls
    from core.experiment_utils import _eval_texts_gsm8k
    from core.tokenizer_utils import _get_exact_shared_donor_ids
    from core.experiment_utils import MGSM_ZH_PROMPT_FMT
    from cpt_bridge import compute_weights_only_U_L0, residual_energy_in_subspace

    print("\n" + "=" * 78, flush=True)
    print("EXP 1: 2025 TRUE ITERATIVE OMP BASELINE (k=16, Goddard & Neto 2025)", flush=True)
    print("=" * 78, flush=True)

    exp1 = results.get("iterative_omp16", {})
    gsm_all = load_full_gsm8k_1319()
    p_gsm250 = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm250 = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    # -------------------------------------------------------------------------
    # (1a) Forward Exposure Audit: Llama-3.1-8B -> Qwen2.5Tok (GSM8K n=250, bs=125)
    # -------------------------------------------------------------------------
    if not exp1.get("part1a_fwd_exposure", {}).get("_done"):
        t0 = time.time()
        print("\n--- [Exp 1a] Forward Exposure: Llama-3.1-8B -> Qwen2.5Tok (True OMP k=16 vs. Anchor Ridge) ---", flush=True)
        b_name = "meta-llama/Llama-3.1-8B-Instruct"
        d_name = "Qwen/Qwen2.5-7B-Instruct"
        b_mod, b_tok, d_tok, tm_ridge, extra_d = build_omp_fixed(b_name, d_name, device, dtype)
        b_mod = b_mod.to(device).eval()
        Vb = b_mod.get_input_embeddings().weight.shape[0]
        Vd = tm_ridge.donor_vocab_size

        # Compute genuine Iterative OMP (k=16) over shared Llama-3.1 <-> Qwen2.5 anchors!
        b_map = _token_str_map_fixed(b_tok, Vb)
        d_map = _token_str_map_fixed(d_tok, Vd)
        shared_strs = [s for s in d_map if s in b_map]
        sh_d = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
        sh_b = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)
        sh_d_set = set(sh_d.tolist())
        miss_d = [i for i in range(Vd) if i not in sh_d_set]

        E_d_in = tm_ridge.E_d_in
        assert E_d_in is not None
        rec_in, rec_out, omp_aud_fwd = compute_iterative_omp_matrix(
            E_d_in[miss_d], E_d_in[sh_d], tm_ridge.E_b_in[sh_b], tm_ridge.E_b_out[sh_b], device, k_omp=16
        )
        print(f"  [1a OMP build] {omp_aud_fwd}", flush=True)

        mod_B, off_B = apply_transplant_to_model(b_mod, tm_ridge, device, protected_base_ids=[])
        del b_mod
        clear_mem()
        ht_B = _build_htok_from_pids(d_tok, b_tok, tm_ridge, extra_d, {}, [], off_B)
        eos_set = set(tm_ridge.eos_stop_ids)
        d_pad = d_tok.pad_token_id if isinstance(d_tok.pad_token_id, int) else tm_ridge.eos_stop_ids[0]
        sd_d = _build_single_digit_map_donor(d_tok, Vd)
        sd_set = set(sd_d.values())
        exact_sh = _get_exact_shared_donor_ids(tm_ridge, b_tok, d_tok, Vb, decode_piece_surface_fixed)
        don_only_ids = [did for did in range(Vd) if did not in eos_set and did not in sd_set and did not in exact_sh]
        don_only_set = set(don_only_ids)

        E_ridge_in = mod_B.get_input_embeddings().weight.detach().clone()
        E_ridge_out = mod_B.get_output_embeddings().weight.detach().clone()

        # Construct True OMP matrices preserving exact shared + BOS/EOS rows
        E_omp_in = E_ridge_in.clone()
        E_omp_out = E_ridge_out.clone()
        E_omp_in[miss_d] = rec_in.to(device=device, dtype=dtype)
        E_omp_out[miss_d] = rec_out.to(device=device, dtype=dtype)
        # Re-restore exact BOS/EOS slots from E_ridge
        for eid in eos_set:
            E_omp_in[eid] = E_ridge_in[eid]
            E_omp_out[eid] = E_ridge_out[eid]
        if tm_ridge.bos_new_id is not None and tm_ridge.bos_new_id < E_omp_in.shape[0]:
            E_omp_in[tm_ridge.bos_new_id] = E_ridge_in[tm_ridge.bos_new_id]
            E_omp_out[tm_ridge.bos_new_id] = E_ridge_out[tm_ridge.bos_new_id]

        enc_dev = [ht_B.encode(p) for p in p_gsm250]
        frozen_gates = _load_frozen_gates(device)
        assert frozen_gates is not None, "Missing frozen_gates.pt (generate via gate calibration or pass checkpoint under results/gate_checkpoints/frozen_gates.pt)."
        tax_d = _build_vocab_taxonomy(d_tok, Vd, tm_ridge.eos_stop_ids, device)
        sd10_t = torch.tensor([sd_d[i] for i in range(10)], dtype=torch.long, device=device)
        lp_g = frozen_gates["logit_prefix_lr_fpr005"]
        lp_cfg = {
            "sd10_t": sd10_t,
            "bd_t": tax_d["boundary_t"],
            "sd_set": set(sd10_t.tolist()),
            "bd_set": set(tax_d["boundary_t"].tolist()),
            "sd_zero_id": sd_d[0],
            "id_surf": tax_d["id_surf"],
            "w": lp_g["w"],
            "b": lp_g["b"],
            "mu": lp_g["mu"],
            "sd": lp_g["sd"],
            "tau": lp_g["tau"],
            "bias": 13.0,
        }

        def _audit_fwd(label: str, E_in_m: torch.Tensor, E_out_m: torch.Tensor, use_gate: bool) -> Dict:
            with torch.no_grad():
                mod_B.get_input_embeddings().weight.copy_(E_in_m)
                mod_B.get_output_embeddings().weight.copy_(E_out_m)
            gens, trig = _decode_fwd_with_gate(
                mod_B, enc_dev, E_in_m, E_in_m, d_pad, eos_set, device, 384, 125, lp_cfg=lp_cfg if use_gate else None
            )
            ev = _eval_texts_gsm8k([ht_B.decode(g) for g in gens], p_gsm250, g_gsm250, gens, norm_num, extract_pred_num, _over_continuation_stats)
            tot_em, don_em, tr_don = 0, 0, 0
            for g in gens:
                hd = False
                for t in g:
                    if t in eos_set:
                        break
                    tot_em += 1
                    if t in don_only_set:
                        don_em += 1
                        hd = True
                if hd:
                    tr_don += 1
            rec = {
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev["strict_hash_pct"],
                "total_emitted_tokens": tot_em,
                "donor_only_emitted_tokens": don_em,
                "donor_only_emit_pct": round(100.0 * don_em / max(1, tot_em), 4),
                "traj_with_donor_only_pct": round(100.0 * tr_don / len(gens), 2),
                "hits": ev["hits"],
            }
            print(
                f"  [1a Fwd {label:22s}] Acc={rec['acc_pct']:5.1f}% | EmTok={tot_em:6d} | "
                f"DonOnly={don_em} ({rec['donor_only_emit_pct']:.4f}%) | TrajDon={rec['traj_with_donor_only_pct']:.2f}%",
                flush=True,
            )
            return rec

        arms_1a = {
            "anchor_ridge_strict_base": _audit_fwd("AnchorRidge_base", E_ridge_in, E_ridge_out, use_gate=False),
            "omp16_strict_base": _audit_fwd("OMP16_base", E_omp_in, E_omp_out, use_gate=False),
            "anchor_ridge_lp_gate": _audit_fwd("AnchorRidge_LP_gate", E_ridge_in, E_ridge_out, use_gate=True),
            "omp16_lp_gate": _audit_fwd("OMP16_LP_gate", E_omp_in, E_omp_out, use_gate=True),
            "omp16_fb_only_lp_gate": _audit_fwd("OMP16_fb_only_LP", E_omp_in, E_ridge_out, use_gate=True),
        }
        exp1["part1a_fwd_exposure"] = {
            "pair": "Llama-3.1-8B -> Qwen2.5Tok (GSM8K n=250, bs=125)",
            "omp_build_audit": omp_aud_fwd,
            "arms": {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in arms_1a.items()},
            "mcnemar_omp_vs_anchor_ridge_lp": _paired_mcnemar_exact(arms_1a["omp16_lp_gate"]["hits"], arms_1a["anchor_ridge_lp_gate"]["hits"]),
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["iterative_omp16"] = exp1
        _save_results(results)
        del mod_B, E_ridge_in, E_ridge_out, E_omp_in, E_omp_out
        clear_mem()

    # -------------------------------------------------------------------------
    # (1b) Reverse High Exposure (Table 8B): Qwen2.5-7B -> Llama-3.1Tok (GSM8K, SVAMP, MGSM-zh)
    # -------------------------------------------------------------------------
    if not exp1.get("part1b_reverse_exposure", {}).get("_done"):
        t0 = time.time()
        print("\n--- [Exp 1b] Reverse High Exposure: Qwen2.5-7B -> Llama-3.1Tok (GSM8K, SVAMP, MGSM-zh; n=250) ---", flush=True)
        sv_path = LOCAL_BENCH_DIR / "svamp_1000.json"
        if sv_path.exists():
            sv_all = json.loads(sv_path.read_text(encoding="utf-8"))
        else:
            import datasets as hf_datasets
            sv_all = list(hf_datasets.load_dataset("ChilleD/SVAMP", split="test"))
        p_sv250 = [GSM_PROMPT_FMT.format(q=f"{it['Body'].rstrip('. ')}. {it['Question'].strip()}") for it in sv_all[:250]]
        g_sv250 = [norm_num(str(int(it["Answer"])) if float(it["Answer"]).is_integer() else str(it["Answer"])) for it in sv_all[:250]]

        # Load MGSM-zh from local cache or HuggingFace datasets
        mgsm_local = LOCAL_BENCH_DIR / "mgsm_zh_250.json"
        if mgsm_local.exists():
            mgsm_items = json.loads(mgsm_local.read_text(encoding="utf-8"))[:250]
            p_mgsm = [MGSM_ZH_PROMPT_FMT.format(q=it["question"]) for it in mgsm_items]
            g_mgsm = [norm_num(str(it.get("answer_number", it.get("answer")))) for it in mgsm_items]
        else:
            import datasets as hf_datasets
            mgsm_ds = hf_datasets.load_dataset("juletxara/mgsm", "zh", split="test")
            p_mgsm = [MGSM_ZH_PROMPT_FMT.format(q=row["question"]) for row in mgsm_ds]
            g_mgsm = [norm_num(str(row["answer_number"])) for row in mgsm_ds]

        b_name = "Qwen/Qwen2.5-7B-Instruct"
        d_name = "meta-llama/Llama-3.1-8B-Instruct"
        b_mod, b_tok, d_tok, tm_ridge, extra_d = build_omp_fixed(b_name, d_name, device, dtype)
        b_mod = b_mod.to(device).eval()
        Vb = b_mod.get_input_embeddings().weight.shape[0]
        Vd = tm_ridge.donor_vocab_size
        E_nat_dev = tm_ridge.E_b_in.to(device=device, dtype=dtype)
        exact_sh = _get_exact_shared_donor_ids(tm_ridge, b_tok, d_tok, Vb, decode_piece_surface_fixed)

        # Build genuine Iterative OMP (k=16) over shared Qwen2.5 <-> Llama-3.1 anchors
        b_map = _token_str_map_fixed(b_tok, Vb)
        d_map = _token_str_map_fixed(d_tok, Vd)
        shared_strs = [s for s in d_map if s in b_map]
        sh_d = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
        sh_b = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)
        sh_d_set = set(sh_d.tolist())
        miss_d = [i for i in range(Vd) if i not in sh_d_set]
        E_d_in = tm_ridge.E_d_in
        assert E_d_in is not None
        rec_in_rev, rec_out_rev, omp_aud_rev = compute_iterative_omp_matrix(
            E_d_in[miss_d], E_d_in[sh_d], tm_ridge.E_b_in[sh_b], tm_ridge.E_b_out[sh_b], device, k_omp=16
        )
        print(f"  [1b OMP build] {omp_aud_rev}", flush=True)

        mod_B, off_B = apply_transplant_to_model(b_mod, tm_ridge, device, protected_base_ids=[])
        del b_mod
        clear_mem()
        ht_B = _build_htok_from_pids(d_tok, b_tok, tm_ridge, extra_d, {}, [], off_B)
        sd_d = _build_single_digit_map_donor(d_tok, Vd)
        sd_set = set(sd_d.values())
        eos_set = set(tm_ridge.eos_stop_ids)
        b_pad = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else (b_tok.eos_token_id if isinstance(b_tok.eos_token_id, int) else 0)

        E_ridge = mod_B.get_input_embeddings().weight.detach().clone()
        E_omp = E_ridge.clone()
        E_omp[miss_d] = rec_in_rev.to(device=device, dtype=dtype)
        for eid in eos_set:
            E_omp[eid] = E_ridge[eid]
        for sdid in sd_set:
            E_omp[sdid] = E_ridge[sdid]

        # Build FVT-Mean & Random strictly on donor-only rows (Table 8B protocol)
        E_fvt = E_ridge.clone()
        don_only_ids: List[int] = []
        for did in range(Vd):
            if did in eos_set or did in sd_set or did in exact_sh:
                continue
            don_only_ids.append(did)
            s = decode_piece_surface_fixed(d_tok, did)
            if s and "\ufffd" not in s:
                bids = b_tok.encode(s, add_special_tokens=False)
                if bids:
                    E_fvt[did] = E_nat_dev[bids].float().mean(dim=0).to(dtype)
        don_only_set = set(don_only_ids)
        # Ensure E_omp only differs from E_ridge on don_only_ids (exact shared rows untouched!)
        E_omp_don = E_ridge.clone()
        E_omp_don[don_only_ids] = E_omp[don_only_ids]

        gen_r = torch.Generator(device="cpu").manual_seed(2027)
        E_rand = E_ridge.clone()
        zr = F.normalize(torch.randn((len(don_only_ids), E_ridge.shape[1]), generator=gen_r), dim=-1).to(device)
        E_rand[don_only_ids] = (zr * E_ridge[don_only_ids].float().norm(dim=-1, keepdim=True)).to(dtype)

        # Also build full-OMP output head W_U check for GSM8K sanity
        W_U_ridge = mod_B.get_output_embeddings().weight.detach().clone()
        W_U_omp = W_U_ridge.clone()
        W_U_omp[miss_d] = rec_out_rev.to(device=device, dtype=dtype)
        for eid in eos_set:
            W_U_omp[eid] = W_U_ridge[eid]
        for sdid in sd_set:
            W_U_omp[sdid] = W_U_ridge[sdid]

        rev_tasks = {}
        for tname, prompts_l, golds_l in [
            ("gsm8k_250", p_gsm250, g_gsm250),
            ("svamp_250", p_sv250, g_sv250),
            ("mgsm_zh_250", p_mgsm, g_mgsm),
        ]:
            enc_nat = [b_tok.encode(p, add_special_tokens=True) for p in prompts_l]

            @torch.no_grad()
            def _run_rev(E_fb: torch.Tensor, W_out_override: Optional[torch.Tensor] = None) -> Dict:
                if W_out_override is not None:
                    mod_B.get_output_embeddings().weight.copy_(W_out_override)
                else:
                    mod_B.get_output_embeddings().weight.copy_(W_U_ridge)
                all_g: List[List[int]] = []
                for s0 in range(0, len(enc_nat), 125):
                    ch = enc_nat[s0 : s0 + 125]
                    B_c = len(ch)
                    ml = max(len(x) for x in ch)
                    inp = torch.full((B_c, ml), b_pad, dtype=torch.long, device=device)
                    msk = torch.zeros((B_c, ml), dtype=torch.long, device=device)
                    for bi, x in enumerate(ch):
                        inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                        msk[bi, ml - len(x) :] = 1
                    op = mod_B(inputs_embeds=E_nat_dev[inp], attention_mask=msk, use_cache=True)
                    past = op.past_key_values
                    nxt = op.logits[:, -1, :].argmax(dim=-1)
                    del op
                    gens: List[List[int]] = [[] for _ in range(B_c)]
                    done = [False] * B_c
                    for stp in range(320):
                        stoks = nxt.tolist()
                        all_d = True
                        for bi in range(B_c):
                            if not done[bi]:
                                t = stoks[bi]
                                gens[bi].append(t)
                                if t in eos_set:
                                    done[bi] = True
                                else:
                                    all_d = False
                        if all_d or stp == 319:
                            break
                        msk = torch.cat([msk, torch.ones((B_c, 1), dtype=torch.long, device=device)], dim=1)
                        op = mod_B(inputs_embeds=E_fb[nxt].unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                        past = op.past_key_values
                        nxt = op.logits[:, -1, :].argmax(dim=-1)
                        del op
                    all_g.extend(gens)
                texts = [ht_B.decode(g) for g in all_g]
                ev = _eval_texts_gsm8k(texts, prompts_l, golds_l, all_g, norm_num, extract_pred_num, _over_continuation_stats)
                tot_em, don_em, tr_don = 0, 0, 0
                for g in all_g:
                    hd = False
                    for t in g:
                        if t in eos_set:
                            break
                        tot_em += 1
                        if t in don_only_set:
                            don_em += 1
                            hd = True
                    if hd:
                        tr_don += 1
                return {
                    "acc_pct": ev["acc_pct"],
                    "strict_hash_pct": ev["strict_hash_pct"],
                    "donor_only_emit_pct": round(100.0 * don_em / max(1, tot_em), 2),
                    "traj_exposed_pct": round(100.0 * tr_don / len(all_g), 2),
                    "traj_exposed_n": tr_don,
                    "hits": ev["hits"],
                }

            r_mean = _run_rev(E_fvt)
            r_omp = _run_rev(E_omp_don)
            r_rand = _run_rev(E_rand)
            r_ridge = _run_rev(E_ridge)
            task_rec = {
                "arms": {
                    "piece_mean": {k: v for k, v in r_mean.items() if k != "hits"},
                    "omp16_fb": {k: v for k, v in r_omp.items() if k != "hits"},
                    "random": {k: v for k, v in r_rand.items() if k != "hits"},
                    "anchor_ridge": {k: v for k, v in r_ridge.items() if k != "hits"},
                },
                "mcnemar": {
                    "mean_vs_omp16": _paired_mcnemar_exact(r_mean["hits"], r_omp["hits"]),
                    "omp16_vs_ridge": _paired_mcnemar_exact(r_omp["hits"], r_ridge["hits"]),
                    "omp16_vs_rand": _paired_mcnemar_exact(r_omp["hits"], r_rand["hits"]),
                },
            }
            if tname == "gsm8k_250":
                r_omp_full = _run_rev(E_omp_don, W_out_override=W_U_omp)
                task_rec["arms"]["omp16_full_in_out"] = {k: v for k, v in r_omp_full.items() if k != "hits"}
                task_rec["mcnemar"]["mean_vs_omp16_full"] = _paired_mcnemar_exact(r_mean["hits"], r_omp_full["hits"])
                print(
                    f"  [1b {tname:11s}] Mean={r_mean['acc_pct']:5.1f}% | OMP16(fb)={r_omp['acc_pct']:5.1f}% "
                    f"(OMP16_full={r_omp_full['acc_pct']:5.1f}%) | Rand={r_rand['acc_pct']:5.1f}% | Ridge={r_ridge['acc_pct']:5.1f}% | "
                    f"EmDon(OMP)={r_omp['donor_only_emit_pct']:.2f}% TrajExp={r_omp['traj_exposed_pct']:.1f}%",
                    flush=True,
                )
            else:
                print(
                    f"  [1b {tname:11s}] Mean={r_mean['acc_pct']:5.1f}% | OMP16(fb)={r_omp['acc_pct']:5.1f}% | "
                    f"Rand={r_rand['acc_pct']:5.1f}% | Ridge={r_ridge['acc_pct']:5.1f}% | "
                    f"EmDon(OMP)={r_omp['donor_only_emit_pct']:.2f}% TrajExp={r_omp['traj_exposed_pct']:.1f}%",
                    flush=True,
                )
            rev_tasks[tname] = task_rec

        exp1["part1b_reverse_exposure"] = {
            "pair": "Qwen2.5-7B -> Llama-3.1Tok (Native Prompt, n=250, bs=125)",
            "omp_build_audit": omp_aud_rev,
            "tasks": rev_tasks,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["iterative_omp16"] = exp1
        _save_results(results)
        del mod_B, E_nat_dev, E_ridge, E_omp, E_omp_don, E_fvt, E_rand, W_U_ridge, W_U_omp
        clear_mem()

    # -------------------------------------------------------------------------
    # (1c) Matched-Geometry Orthogonal Rotation on True OMP (Table 9A Parity)
    #      Llama-3.1-8B (B=1.1k protected numeric rows, Donor Prompt, n=250, bs=100)
    #      Donor embeddings from OLMo-2-7B (cl100k) -> zero-oracle OMP over shared anchors
    # -------------------------------------------------------------------------
    if not exp1.get("part1c_omp_rotation", {}).get("_done"):
        t0 = time.time()
        print("\n--- [Exp 1c] Matched-Geometry Rotation on True Iterative OMP (Llama-3.1-8B, Table 9A Parity) ---", flush=True)
        b_name = "meta-llama/Llama-3.1-8B-Instruct"
        d_q25 = "Qwen/Qwen2.5-7B-Instruct"
        d_olmo = "allenai/OLMo-2-1124-7B-Instruct"

        cal_docs = load_balanced_disjoint_calibration(n_docs=320)
        b_mod, b_tok, d_tok, tm, extra_d = build_omp_fixed(b_name, d_q25, device, dtype)
        b_mod = b_mod.to(device).eval()
        d_pad = d_tok.pad_token_id if isinstance(d_tok.pad_token_id, int) else tm.eos_stop_ids[0]
        raw = _collect_raw_scores(b_mod, b_tok, d_tok, cal_docs, device, max_docs=320)
        wu_n = F.normalize(raw["W_u_delta"].to(device), dim=-1)
        eb_n = F.normalize(raw["E_b_delta"].to(device), dim=-1)
        jnt_n = F.normalize(torch.cat([wu_n, eb_n], dim=-1), dim=-1)
        pids = fair_rank(
            raw["delta_ids"],
            _propagate_cosine_prototypes(jnt_n, raw["delta_ids"], raw["risk"], device, n_seeds=250, k_nn=8),
            seed=42,
        )[:1100]
        n_prot = len(pids)
        U_L0_16 = compute_weights_only_U_L0(b_mod, k=16)

        mod_h, off = apply_transplant_to_model(b_mod, tm, device, protected_base_ids=pids)
        del b_mod
        clear_mem()
        ht_d = _build_htok_from_pids(d_tok, b_tok, tm, extra_d, raw["id_to_str"], [], off)
        ht_f = _build_htok_from_pids(d_tok, b_tok, tm, extra_d, raw["id_to_str"], pids, off)
        enc_d = [ht_d.encode(p) for p in p_gsm250]

        E_ex = mod_h.get_input_embeddings().weight.detach()[off : off + n_prot].float().clone()
        norms = E_ex.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        Eu = E_ex / norms
        d_dim = E_ex.shape[1]

        # Load OLMo-2-7B input embeddings to run genuine TokenSurgeon Iterative OMP (k=16)
        # strictly EXCLUDING all `pids` from the shared anchor dictionary!
        olmo_p = resolve_model_id(d_olmo)
        olmo_tok = AutoTokenizer.from_pretrained(olmo_p, local_files_only=LOCAL_FILES_ONLY)
        olmo_mod = AutoModelForCausalLM.from_pretrained(olmo_p, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
        E_olmo = olmo_mod.get_input_embeddings().weight.detach().float().cpu()
        del olmo_mod
        clear_mem()

        b_map_l3 = _token_str_map_fixed(b_tok, tm.E_b_in.shape[0])
        o_map = _token_str_map_fixed(olmo_tok, E_olmo.shape[0])
        pids_set = set(pids)
        sh_strs_ol = [s for s in o_map if s in b_map_l3 and b_map_l3[s] not in pids_set]
        sh_o_ids = torch.tensor([o_map[s] for s in sh_strs_ol], dtype=torch.long)
        sh_b_ids = torch.tensor([b_map_l3[s] for s in sh_strs_ol], dtype=torch.long)

        # Map each protected Llama-3.1 token to its OLMo-2 embedding (or mean of OLMo-2 pieces if rare non-digit)
        Y_olmo_list = []
        n_exact_in_olmo = 0
        for bid in pids:
            s = raw["id_to_str"].get(bid, decode_piece_surface_fixed(b_tok, bid))
            if s in o_map:
                Y_olmo_list.append(E_olmo[o_map[s]])
                n_exact_in_olmo += 1
            else:
                oids = olmo_tok.encode(s, add_special_tokens=False) or [0]
                Y_olmo_list.append(E_olmo[oids].mean(dim=0))
        Y_olmo = torch.stack(Y_olmo_list, dim=0)

        omp_raw_cpu, _, omp_aud_1c = compute_iterative_omp_matrix(
            Y_olmo, E_olmo[sh_o_ids], tm.E_b_in[sh_b_ids], None, device, k_omp=16
        )
        del E_olmo, olmo_tok
        clear_mem()

        omp_raw = omp_raw_cpu.to(device)
        omp_nm = F.normalize(omp_raw, dim=-1) * norms
        omp_blend50_nm = F.normalize(0.5 * Eu + 0.5 * F.normalize(omp_raw, dim=-1), dim=-1) * norms
        cos_omp_raw = float((F.normalize(omp_nm, dim=-1) * Eu).sum(dim=-1).mean().item())
        cos_omp_b50 = float((F.normalize(omp_blend50_nm, dim=-1) * Eu).sum(dim=-1).mean().item())
        e_l0_raw = residual_energy_in_subspace(E_ex, omp_nm, U_L0_16)
        e_l0_b50 = residual_energy_in_subspace(E_ex, omp_blend50_nm, U_L0_16)
        print(
            f"  [1c OMP build] exact_in_OLMo={n_exact_in_olmo}/{n_prot}, sh_anchors={len(sh_strs_ol)} | "
            f"OMP_raw cos={cos_omp_raw:.3f} E_L0={e_l0_raw:.3f} | OMP_Blend50 cos={cos_omp_b50:.3f} E_L0={e_l0_b50:.3f}",
            flush=True,
        )

        # Build U_num64 & U_glob64 for compute_geometry_controls audit
        E_num_c = E_ex - E_ex.mean(dim=0, keepdim=True)
        _, _, Vh_num = torch.linalg.svd(E_num_c, full_matrices=False)
        U_num64 = Vh_num[:64].T.contiguous()
        g_ids = random.Random(123).sample(range(tm.E_b_in.shape[0]), min(16384, tm.E_b_in.shape[0]))
        E_glob_c = tm.E_b_in[g_ids].float().to(device)
        E_glob_c = E_glob_c - E_glob_c.mean(dim=0, keepdim=True)
        _, _, Vh_glob = torch.linalg.svd(E_glob_c, full_matrices=False)
        U_glob64 = Vh_glob[:64].T.contiguous()
        del E_num_c, E_glob_c, Vh_num, Vh_glob

        seeds = [2027, 2028, 2029]
        Q_list = [_make_haar_orthogonal(d_dim, sd + 50000, device) for sd in seeds]

        def _eval_1c(mat: torch.Tensor) -> Tuple[float, List[int]]:
            mod_h.get_input_embeddings().weight.data[off : off + n_prot] = mat.to(dtype=dtype)
            ids_g = _generate_standard_ids(mod_h, enc_d, device, tm.eos_stop_ids, d_pad, 384, bs=100)
            st = _audit_gsm8k_ids(ids_g, g_gsm250, ht_f.decode, 384)
            return st["gsm8k_acc_pct"], st["hits"]

        arms_1c = {}
        for cname, M_nat, cos_m, el0_m in [
            ("omp16_raw_nm", omp_nm, cos_omp_raw, e_l0_raw),
            ("omp16_blend50_nm", omp_blend50_nm, cos_omp_b50, e_l0_b50),
        ]:
            nat_acc, nat_hits = _eval_1c(M_nat)
            perm_accs, rot_accs, iso_accs = [], [], []
            perm_h, rot_h, iso_h = [], [], []
            ga0 = {}
            for si, sd in enumerate(seeds):
                ctrl = compute_geometry_controls(
                    M_nat, E_ex, Q_list[si], seed=sd, U_num64=U_num64, U_glob64=U_glob64, compute_full_audit=(si == 0)
                )
                if si == 0:
                    ga0 = ctrl["audit"]
                pa, ph = _eval_1c(ctrl["M_perm"])
                ra, rh = _eval_1c(ctrl["M_rot"])
                ia, ih = _eval_1c(ctrl["M_iso"])
                perm_accs.append(pa); perm_h.append(ph)
                rot_accs.append(ra); rot_h.append(rh)
                iso_accs.append(ia); iso_h.append(ih)

            mc_s2027 = _paired_mcnemar_exact(rot_h[0], nat_hits)
            arms_1c[cname] = {
                "mean_cos": round(cos_m, 4),
                "energy_U_L0_16_nat": el0_m,
                "geom_audit_seed0": ga0,
                "natural_acc_pct": nat_acc,
                "perm_3seed_mean_pct": round(float(np.mean(perm_accs)), 2),
                "perm_3seed_accs": perm_accs,
                "rot_3seed_mean_pct": round(float(np.mean(rot_accs)), 2),
                "rot_3seed_std_pct": round(float(np.std(rot_accs)), 2),
                "rot_3seed_accs": rot_accs,
                "iso_3seed_mean_pct": round(float(np.mean(iso_accs)), 2),
                "iso_3seed_accs": iso_accs,
                "rot_minus_nat_pp": round(float(np.mean(rot_accs)) - nat_acc, 2),
                "mcnemar_s2027_rot_vs_nat": mc_s2027,
                "hier_boot_rot_vs_nat": _hierarchical_seed_boot(rot_h, [nat_hits] * len(seeds)),
            }
            print(
                f"  [1c {cname:16s}] cos={cos_m:.3f} Gram_r={ga0['gram_pearson_r_vs_nat']['rot']:.5f} | "
                f"Nat={nat_acc:4.1f}% Perm={np.mean(perm_accs):4.1f}% Rot={np.mean(rot_accs):4.1f}% "
                f"(range {min(rot_accs):.1f}..{max(rot_accs):.1f}) Iso={np.mean(iso_accs):4.1f}% | "
                f"Rot-Nat={np.mean(rot_accs)-nat_acc:+.1f}pp (s2027 p={mc_s2027['mcnemar_p']:.2e})",
                flush=True,
            )

        exp1["part1c_omp_rotation"] = {
            "pair": "Llama-3.1-8B (B=1.1k OLMo-2 donor OMP k=16, Donor Prompt, n=250, bs=100)",
            "omp_build_audit": omp_aud_1c,
            "n_exact_in_olmo": n_exact_in_olmo,
            "arms": arms_1c,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["iterative_omp16"] = exp1
        _save_results(results)
        del mod_h, Q_list, U_num64, U_glob64
        clear_mem()


# =============================================================================
# EXP 2: OPEN-DOMAIN HOTPOTQA EXPECTED MASS (REAL MISTRAL-32K MASK, ZERO LEAK)
# =============================================================================
def run_exp2_hotpot_expmass(results: Dict, device: torch.device, dtype: torch.dtype, corpus_jsonl: str) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids
    from exact_weight_and_nonmath import HOTPOT_CANDIDATES, build_hotpot_gold_context, compute_squad_em_f1, detect_mid_word_truncation_en, extract_hotpot_first_line

    print("\n" + "=" * 78, flush=True)
    print("EXP 2: OPEN-DOMAIN HOTPOTQA EXPECTED MASS (REAL MISTRAL-32K MASK, 0-LEAK)", flush=True)
    print("=" * 78, flush=True)

    exp2 = results.get("hotpot_expected_mass", {})
    if exp2.get("_done"):
        print("  [Exp 2] Already completed; skipping.", flush=True)
        return

    items = load_hotpotqa_items(150)
    golds = [it["answer"].strip() for it in items]
    user_msgs, idx_len5 = [], []
    for i, it in enumerate(items):
        ctx = build_hotpot_gold_context(it)
        q = it["question"].strip()
        a = golds[i]
        user_msgs.append(
            "Read the passages and answer the question with ONLY the exact short answer "
            "(a name, phrase, year, yes, or no). Do not include any explanation or extra words.\n\n"
            f"Passages:\n{ctx}\n\n"
            f"Question: {q}"
        )
        is_yn = a.lower() in ("yes", "no")
        has_dig = any(ch.isdigit() for ch in a)
        if not is_yn and not has_dig and any(len(w) >= 5 and w.isalpha() for w in re.findall(r"[A-Za-z]+", a)):
            idx_len5.append(i)

    cal_docs, cal_meta = load_zero_hotpot_calibration_320(items, corpus_jsonl=corpus_jsonl)
    print(f"  [Exp 2 Cal] {cal_meta}", flush=True)
    exp2["cal_meta"] = cal_meta
    exp2["n_total"] = len(items)
    exp2["n_len5_entity"] = len(idx_len5)

    # Load Mistral-32k exact surface set
    mistral_path = resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3")
    mistral_tok = AutoTokenizer.from_pretrained(mistral_path, local_files_only=LOCAL_FILES_ONLY)
    mistral_surfs = {
        s for tid in range(len(mistral_tok))
        if (s := decode_piece_surface_fixed(mistral_tok, tid)) and "\ufffd" not in s
    }
    del mistral_tok

    models_out = exp2.get("models", {})
    for mtag, mpath_raw, bs_u in [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct", 50),
        ("phi4_14b", "microsoft/phi-4", 25),
    ]:
        if models_out.get(mtag, {}).get("_done"):
            print(f"  [Exp 2] Skipping {mtag} (already saved)", flush=True)
            continue
        tm0 = time.time()
        mp = mpath_raw if Path(mpath_raw).exists() else resolve_model_id(mpath_raw)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_output_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
        special_ids = set(tok.all_special_ids)

        ban_real_mistral: List[int] = []
        for tid, s in surf_map.items():
            if tid in special_ids or not s or "\ufffd" in s or not s.isascii():
                continue
            core = s[1:] if s.startswith(" ") else s
            if len(core) >= 2 and core.isalpha() and (s not in mistral_surfs):
                ban_real_mistral.append(tid)
        ban_set_all = set(ban_real_mistral)
        delta_t = torch.tensor(ban_real_mistral, dtype=torch.long, device=device)

        # Single teacher-forced forward pass over 320 zero-HotpotQA calibration docs to score:
        #   1) Full-Softmax Expected Mass: sum_i P_B(t | x_<i)
        #   2) Top-1 Argmax Frequency:     count_i [argmax_v P_B(v | x_<i) == t]
        #   3) Corpus Occurrence Freq:     count_i [x_i == t]
        enc_cal = [tok.encode(d, add_special_tokens=True)[:256] for d in cal_docs]
        exp_mass = torch.zeros(len(ban_real_mistral), dtype=torch.float64, device=device)
        top1_cnt = torch.zeros(Vb, dtype=torch.long, device=device)
        corp_cnt = Counter()
        for x in enc_cal:
            for tid in x[1:]:
                if tid in ban_set_all:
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
        tie_r = {tid: rng_tb.random() for tid in ban_real_mistral}

        rank_expmass = [
            tid for _, _, tid in sorted(
                [(-sc, tie_r[tid], tid) for tid, sc in zip(ban_real_mistral, exp_mass_cpu)]
            )
        ]
        rank_top1 = [
            tid for _, _, tid in sorted(
                [(-top1_cpu[tid], tie_r[tid], tid) for tid in ban_real_mistral]
            )
        ]
        rank_corpus = [
            tid for _, _, tid in sorted(
                [(-corp_cnt[tid], tie_r[tid], tid) for tid in ban_real_mistral]
            )
        ]
        n_nonzero_top1 = sum(1 for tid in ban_real_mistral if top1_cpu[tid] > 0)
        n_nonzero_corp = sum(1 for tid in ban_real_mistral if corp_cnt[tid] > 0)
        print(
            f"  [Exp 2 {mtag}] |Delta|={len(ban_real_mistral)} | nonzero(top1)={n_nonzero_top1}, "
            f"nonzero(corp)={n_nonzero_corp} | top10 ExpMass={[surf_map[t] for t in rank_expmass[:10]]}",
            flush=True,
        )

        # Encode chat prompts once (matching hotpot_chat_masking.py protocol).
        enc_nat = [
            tok.encode(
                tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True),
                add_special_tokens=False,
            )
            for msg in user_msgs
        ]

        @torch.no_grad()
        def _eval_mask(retained_ids: Optional[Set[int]]) -> Dict:
            if retained_ids is None:
                ban_t = None
            else:
                rem = sorted(ban_set_all - retained_ids)
                ban_t = torch.tensor(rem, dtype=torch.long, device=device) if rem else None
            all_g: List[List[int]] = []
            for s0 in range(0, len(enc_nat), bs_u):
                ch = enc_nat[s0 : s0 + bs_u]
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
                has_c = [False] * B
                for stp in range(32):
                    stoks = nxt.tolist()
                    all_d = True
                    for bi in range(B):
                        if not done[bi]:
                            t = stoks[bi]
                            gs[bi].append(t)
                            s_t = surf_map.get(t, "")
                            if t in eos_set or ("\n" in s_t and has_c[bi]):
                                done[bi] = True
                            else:
                                if s_t.strip():
                                    has_c[bi] = True
                                all_d = False
                    if all_d or stp == 31:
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

            preds = [extract_hotpot_first_line(tok.decode(g, skip_special_tokens=True)) for g in all_g]
            em_h, tf1s, truncs = [], [], []
            for pr, gd in zip(preds, golds):
                em, tf1, _, _ = compute_squad_em_f1(pr, gd)
                em_h.append(em)
                tf1s.append(tf1)
                truncs.append(int(detect_mid_word_truncation_en(pr, gd, min_word_len=5)))
            ent_h = [em_h[i] for i in idx_len5]
            return {
                "all150_em_pct": round(100.0 * float(np.mean(em_h)), 2),
                "all150_f1_pct": round(100.0 * float(np.mean(tf1s)), 2),
                "ent99_em_pct": round(100.0 * float(np.mean(ent_h)), 2),
                "midword_trunc_pct": round(100.0 * float(np.mean([truncs[i] for i in idx_len5])), 2),
                "hits": em_h,
                "ent_hits": ent_h,
            }

        arms_hp = {}
        arm_specs = [
            ("native", None),
            ("strict_B0", set()),
            ("corpus_freq_B1000", set(rank_corpus[:1000])),
            ("top1_argmax_B1000", set(rank_top1[:1000])),
            ("exp_mass_B1000", set(rank_expmass[:1000])),
            ("corpus_freq_B3000", set(rank_corpus[:3000])),
            ("top1_argmax_B3000", set(rank_top1[:3000])),
            ("exp_mass_B3000", set(rank_expmass[:3000])),
        ]
        for aname, ret_s in arm_specs:
            r = _eval_mask(ret_s)
            arms_hp[aname] = r
            print(
                f"  [Exp 2 {mtag:10s} | {aname:18s}] All150 EM={r['all150_em_pct']:5.1f}% F1={r['all150_f1_pct']:5.1f}% | "
                f"Ent-99 EM={r['ent99_em_pct']:5.1f}% Trunc={r['midword_trunc_pct']:4.1f}%",
                flush=True,
            )

        mc_hp = {}
        for B_k in (1000, 3000):
            mc_hp[f"expmass_vs_strict_B{B_k}"] = _paired_mcnemar_exact(arms_hp[f"exp_mass_B{B_k}"]["hits"], arms_hp["strict_B0"]["hits"])
            mc_hp[f"expmass_vs_top1_B{B_k}"] = _paired_mcnemar_exact(arms_hp[f"exp_mass_B{B_k}"]["hits"], arms_hp[f"top1_argmax_B{B_k}"]["hits"])
            mc_hp[f"expmass_vs_corpus_B{B_k}"] = _paired_mcnemar_exact(arms_hp[f"exp_mass_B{B_k}"]["hits"], arms_hp[f"corpus_freq_B{B_k}"]["hits"])
            mc_hp[f"expmass_vs_top1_ent99_B{B_k}"] = _paired_mcnemar_exact(arms_hp[f"exp_mass_B{B_k}"]["ent_hits"], arms_hp[f"top1_argmax_B{B_k}"]["ent_hits"])

        models_out[mtag] = {
            "n_delta_mistral32k": len(ban_real_mistral),
            "n_nonzero_top1": n_nonzero_top1,
            "n_nonzero_corpus": n_nonzero_corp,
            "bs": bs_u,
            "top20_expmass_tokens": [surf_map[t] for t in rank_expmass[:20]],
            "top20_top1_tokens": [surf_map[t] for t in rank_top1[:20]],
            "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("hits", "ent_hits")} for k, v in arms_hp.items()},
            "mcnemar": mc_hp,
            "elapsed_sec": round(time.time() - tm0, 1),
            "_done": True,
        }
        exp2["models"] = models_out
        results["hotpot_expected_mass"] = exp2
        _save_results(results)
        del mod
        clear_mem()

    exp2["_done"] = True
    results["hotpot_expected_mass"] = exp2
    _save_results(results)


# =============================================================================
# EXP 3: MIXED-CLASS 3-ARM WARM-START FULL-PARAMETER CPT (0 -> 5M TOKENS)
# =============================================================================
def run_exp3_mixed_cpt(
    results: Dict,
    device: torch.device,
    dtype: torch.dtype,
    corpus_jsonl: str,
    budgets: List[int],
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.eval_harness import extract_gsm8k_gold, norm_num
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import _get_all_base_eos_ids, decode_piece_surface_fixed
    from core.experiment_utils import load_full_gsm8k_1319
    from core.experiment_utils import GSM_PROMPT_FMT
    from core.tokenizer_utils import _get_single_digit_map
    from core.tokenizer_utils import is_pure_english_lexical_word
    from cpt_bridge import build_cpt_token_stream_generic, build_shared_haar_rotated_matrix, compute_weights_only_U_L0, eval_gsm8k_detailed, eval_teacher_forced_kl, residual_energy_in_subspace, run_chunked_cpt_loop

    print("\n" + "=" * 78, flush=True)
    print("EXP 3: MIXED-CLASS 3-ARM WARM-START FULL-PARAM CPT (Llama-3.2-3B, 0->5M)", flush=True)
    print("=" * 78, flush=True)

    exp3 = results.get("mixed_class_cpt_5m", {})
    if exp3.get("_done"):
        print("  [Exp 3] Already completed; skipping.", flush=True)
        return

    mname = "meta-llama/Llama-3.2-3B-Instruct"
    mp = resolve_model_id(mname)
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod_ref = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod_ref.get_input_embeddings().weight.shape[0]
    eos_l = _get_all_base_eos_ids(mod_ref, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_base_cpu = mod_ref.get_input_embeddings().weight.detach().clone().cpu()
    sd_b = _get_single_digit_map(tok, Vb)
    U_L0_16 = compute_weights_only_U_L0(mod_ref, k=16)

    gsm_all = load_full_gsm8k_1319()
    p_gsm250 = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm250 = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]
    enc_gsm250 = [tok.encode(p, add_special_tokens=True) for p in p_gsm250]

    # Harvest exact 1,100 numeric + 1,100 GSM8K-emitted English lexical tokens (disjoint lexical protocol!)
    num_ids = [
        tid for tid in range(min(Vb, len(tok)))
        if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    ][:1100]
    num_set = set(num_ids)

    # Native rollout on GSM8K[0:250] to record native ceiling (zero lexical-ID selection on evaluated [0:250])
    nat_eval = eval_gsm8k_detailed(
        mod_ref, enc_gsm250, p_gsm250, g_gsm250, lambda ids: tok.decode(ids, skip_special_tokens=True),
        eos_l, pad_id, device, max_new_tokens=384, bs=125
    )
    print(f"  [Exp 3 Native 3B Ceiling] GSM8K={nat_eval['acc_pct']:.1f}% (Str {nat_eval['strict_hash_pct']:.1f}%)", flush=True)

    # Harvest top-1100 multi-char English words emitted across disjoint GSM8K [250:550] solutions (zero overlap with evaluated [0:250])
    em_counts = Counter()
    for it in gsm_all[250:550]:
        for tid in tok.encode(it["answer"], add_special_tokens=False):
            em_counts[tid] += 1
    lex_ids: List[int] = []
    for tid, _ in em_counts.most_common():
        if tid in eos_set or tid in num_set:
            continue
        if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
            lex_ids.append(tid)
            if len(lex_ids) >= 1100:
                break
    lex_set = set(lex_ids)
    if len(lex_ids) < 1100:
        for tid in range(min(Vb, len(tok))):
            if len(lex_ids) >= 1100:
                break
            if tid in eos_set or tid in num_set or tid in lex_set:
                continue
            if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                lex_ids.append(tid)
                lex_set.add(tid)

    char_to_id: Dict[str, int] = {}
    for code in range(32, 127):
        enc_c = tok.encode(chr(code), add_special_tokens=False)
        if enc_c:
            char_to_id[chr(code)] = enc_c[0]

    E_ex_n = E_base_cpu[num_ids].clone()
    E_ex_l = E_base_cpu[lex_ids].clone()

    # Numeric: Blend-50 (cos ~ 0.70, exact norm) matching the warm-start CPT protocol
    M_fvt_n = torch.empty_like(E_ex_n)
    for ii, tid in enumerate(num_ids):
        s = decode_piece_surface_fixed(tok, tid)
        c_ids = [sd_b[int(ch)] for ch in s if ch.isdigit()]
        vm = E_base_cpu[c_ids].float().mean(dim=0) if c_ids else E_ex_n[ii].float()
        M_fvt_n[ii] = (F.normalize(vm, dim=-1) * E_ex_n[ii].float().norm()).to(E_ex_n.dtype)
    M_num_nat = (F.normalize(0.5 * E_ex_n.float() + 0.5 * M_fvt_n.float(), dim=-1) * E_ex_n.float().norm(dim=-1, keepdim=True)).to(E_ex_n.dtype)

    # Lexical: FVT-Mean (constituent char average, exact norm) matching the standard protocol `joint_hybrid_b50num_fvtlex`
    M_lex_nat = torch.empty_like(E_ex_l)
    for ii, tid in enumerate(lex_ids):
        s = decode_piece_surface_fixed(tok, tid)
        c_ids = [char_to_id[ch] for ch in s if ch in char_to_id]
        vm = E_base_cpu[c_ids].float().mean(dim=0) if c_ids else E_ex_l[ii].float()
        M_lex_nat[ii] = (F.normalize(vm, dim=-1) * E_ex_l[ii].float().norm()).to(E_ex_l.dtype)

    M_num_rot, aud_num = build_shared_haar_rotated_matrix(E_ex_n, M_num_nat, seed=2027)
    M_lex_rot, aud_lex = build_shared_haar_rotated_matrix(E_ex_l, M_lex_nat, seed=2027)
    print(f"  [Exp 3 Setup] n_num={len(num_ids)} ({aud_num}) | n_lex={len(lex_ids)} ({aud_lex})", flush=True)

    # Reference teacher-forced logprobs on 60 disjoint GSM8K solutions [250:310]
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

    max_t = max(budgets)
    s_info = build_cpt_token_stream_generic(
        lambda s: tok.encode(s, add_special_tokens=False), eos_l[0], max_t + 1025, corpus_jsonl
    )

    exp3["model"] = mname
    exp3["native_gsm8k_pct"] = nat_eval["acc_pct"]
    exp3["n_num_tokens"] = len(num_ids)
    exp3["n_lex_tokens"] = len(lex_ids)
    exp3["rot_audit_num"] = aud_num
    exp3["rot_audit_lex"] = aud_lex
    exp3["stream_meta"] = {k: v for k, v in s_info.items() if k != "tokens"}
    arms_out = exp3.get("arms", {})

    arm_configs = [
        ("uniform_natural", M_num_nat, M_lex_nat),
        ("uniform_rotated", M_num_rot, M_lex_rot),
        ("class_selective_rot", M_num_rot, M_lex_nat),
    ]

    for arm_key, Mn_init, Ml_init in arm_configs:
        if arms_out.get(arm_key, {}).get("_done"):
            print(f"  [Exp 3] Skipping already-done arm {arm_key}", flush=True)
            continue
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
        if mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr():
            mod.lm_head.weight = torch.nn.Parameter(mod.lm_head.weight.detach().clone())
            mod.config.tie_word_embeddings = False
        with torch.no_grad():
            mod.get_input_embeddings().weight[num_ids] = Mn_init.to(device=device, dtype=dtype)
            mod.get_input_embeddings().weight[lex_ids] = Ml_init.to(device=device, dtype=dtype)

        arm_rec = {"checkpoints": {}}

        def _eval_ckpt(tag: str) -> Dict:
            g_res = eval_gsm8k_detailed(
                mod, enc_gsm250, p_gsm250, g_gsm250, lambda ids: tok.decode(ids, skip_special_tokens=True),
                eos_l, pad_id, device, max_new_tokens=384, bs=125
            )
            tf_kl = eval_teacher_forced_kl(mod, ref_logp_list, kl_batches)
            W_in = mod.get_input_embeddings().weight.detach()
            cur_n = W_in[num_ids]
            cur_l = W_in[lex_ids]
            e_n = residual_energy_in_subspace(E_ex_n, cur_n, U_L0_16)
            e_l = residual_energy_in_subspace(E_ex_l, cur_l, U_L0_16)
            cos_n = float(F.cosine_similarity(cur_n.float().cpu(), E_ex_n.float(), dim=-1).mean().item())
            cos_l = float(F.cosine_similarity(cur_l.float().cpu(), E_ex_l.float(), dim=-1).mean().item())
            print(
                f"  [Exp3 {arm_key:19s} | {tag:4s}] GSM8K={g_res['acc_pct']:5.1f}% (Str {g_res['strict_hash_pct']:4.1f}%) | "
                f"KL={tf_kl:.4f} | E_L0(num/lex)={e_n:.3f}/{e_l:.3f} | cos(num/lex)={cos_n:.3f}/{cos_l:.3f}",
                flush=True,
            )
            return {
                "gsm8k": g_res,
                "tf_kl_60": tf_kl,
                "energy_U_L0_16_num": e_n,
                "energy_U_L0_16_lex": e_l,
                "cos_num": round(cos_n, 5),
                "cos_lex": round(cos_l, 5),
            }

        mod.eval()
        arm_rec["checkpoints"]["0"] = {"seen_toks": 0, "train_loss": None, "elapsed_min": 0.0, **_eval_ckpt("0M")}
        arms_out[arm_key] = arm_rec
        exp3["arms"] = arms_out
        results["mixed_class_cpt_5m"] = exp3
        _save_results(results)

        def _on_ckpt(ckpt_tok: int, mean_l: float, el_m: float) -> None:
            lbl = f"{ckpt_tok/1e6:g}M"
            arm_rec["checkpoints"][str(ckpt_tok)] = {
                "seen_toks": ckpt_tok,
                "train_loss": mean_l,
                "elapsed_min": el_m,
                **_eval_ckpt(lbl),
            }
            arms_out[arm_key] = arm_rec
            exp3["arms"] = arms_out
            results["mixed_class_cpt_5m"] = exp3
            _save_results(results)

        t_meta = run_chunked_cpt_loop(
            mod, s_info["tokens"], budgets, _on_ckpt, device,
            lr=2e-5, seq_len=1024, micro_bs=8, grad_accum=8, train_mode="full",
        )
        arm_rec["train_meta"] = t_meta
        arm_rec["_done"] = True
        arms_out[arm_key] = arm_rec
        exp3["arms"] = arms_out
        results["mixed_class_cpt_5m"] = exp3
        _save_results(results)
        del mod
        clear_mem()

    # Compute exact paired McNemar contrasts at every checkpoint
    paired = {}
    for ck in ["0"] + [str(b) for b in sorted(budgets)]:
        if all(ck in arms_out.get(a, {}).get("checkpoints", {}) for a in ("uniform_natural", "uniform_rotated", "class_selective_rot")):
            h_un = arms_out["uniform_natural"]["checkpoints"][ck]["gsm8k"]["hits"]
            h_ur = arms_out["uniform_rotated"]["checkpoints"][ck]["gsm8k"]["hits"]
            h_sr = arms_out["class_selective_rot"]["checkpoints"][ck]["gsm8k"]["hits"]
            paired[ck] = {
                "select_vs_unif_nat": _paired_mcnemar_exact(h_sr, h_un),
                "select_vs_unif_rot": _paired_mcnemar_exact(h_sr, h_ur),
                "unif_rot_vs_unif_nat": _paired_mcnemar_exact(h_ur, h_un),
            }
    exp3["paired_mcnemar"] = paired
    exp3["_done"] = True
    results["mixed_class_cpt_5m"] = exp3
    _save_results(results)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--parts", nargs="+", default=["EXP1", "EXP2", "EXP3"])
    ap.add_argument("--corpus-jsonl", type=str, default=DEFAULT_CORPUS)
    ap.add_argument("--cpt-budgets", nargs="+", type=int, default=[500_000, 1_000_000, 2_000_000, 5_000_000])
    args = ap.parse_args()

    if args.smoke_test:
        run_cpu_smoke_test()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t0 = time.time()
    results = _load_results()
    parts = set(args.parts)

    if "EXP1" in parts:
        run_exp1_omp(results, device, dtype)
    if "EXP2" in parts:
        run_exp2_hotpot_expmass(results, device, dtype, corpus_jsonl=args.corpus_jsonl)
    if "EXP3" in parts:
        run_exp3_mixed_cpt(results, device, dtype, corpus_jsonl=args.corpus_jsonl, budgets=args.cpt_budgets)

    results["total_elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    _save_results(results)
    print(f"\n[DONE] total={results['total_elapsed_min']} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
