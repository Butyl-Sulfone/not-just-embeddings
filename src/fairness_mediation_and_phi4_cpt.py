#!/usr/bin/env python3
"""
Fairness, Subspace Mediation, & Phi-4-mini CPT Suite
===================================================
Evaluates five-initializer fairness swaps, constituent-subspace causal mediation,
and second-architecture (Phi-4-mini) continual pretraining:

  PART A (~18 min): Unified Apples-to-Apples 5-Initializer Fairness Matrix &
                    High-Exposure FORWARD Multilingual Transfer
    - All 5 initializers (Piece Mean, FOCUS, Random, Iterative OMP-16, Anchor Ridge)
      evaluated under BOTH Feedback-only (E_in swap, locked W_U) AND Full (E_in + W_U)
      replacement, with exact donor-only emission %, trajectory exposure %, and McNemar p:
        (A1) Reverse English GSM8K: Qwen2.5-7B -> Llama-3.1Tok (n=250, bs=125)
        (A2) High-Exposure FORWARD Chinese MGSM-zh: Llama-3.1-8B -> Qwen2.5Tok (n=250, bs=125)
             (same forward pair that had 0% exposure on English GSM8K!)

  PART B (~15 min): Direct Necessity & Sufficiency Causal Mediation on U_L0,16 vs. U_emb,64
    - Targeted Subspace Removal (Remove-U: replace ONLY the 16d/64d component inside U
      while leaving 98.4-99.6% of the natural residual untouched, exact matched cos & norm)
      vs. Complement-Only Rotation (Keep-U-Only: freeze ONLY the 16d/64d natural component
      in U and rotate the orthogonal complement) + Dimension-Matched Random Placebo (Remove-U_rand16)
    - Tested on Llama-3.1-8B Numeric (Blend-50), OLMo-2-7B Numeric (Blend-50), and
      Qwen2.5-7B Hanzi (FVT-Mean 4k MGSM-zh) with end-to-end accuracy (3 seeds) AND TF-KL.

  PART C (~42 min): Second-Architecture, Second-Tokenizer Full-Parameter CPT Replication
                    on Phi-4-mini-Instruct (3.8B, o200k tokenizer) over 0 -> 5M unique tokens
    - (C1) Strict-Donor Two-Timescale CPT (Phi-4-mini -> Qwen2.5Tok, 0/1/2/5M):
           GSM8K (n=250), 3-digit copy (n=200), Med g, 4d/Dec/Neg probes.
    - (C2/C3) Same-Cosine Warm-Start CPT (Natural vs. Residual-Gram-Preserving Rotated
              on Phi-4-mini Blend-50 numeric rows at matched cos ~0.97, 0/0.5/1/2/5M):
              GSM8K (n=250), Strict #, TF-KL, E_L0(U_L0,16), and exact McNemar at every budget.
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

from core.eval_harness import LOCAL_BENCH_DIR
from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from cpt_bridge import DEFAULT_CORPUS, build_cpt_token_stream_generic, build_shared_haar_rotated_matrix, eval_gsm8k_detailed, residual_energy_in_subspace
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem, compute_iterative_omp_matrix

OUT_JSON = OUT_DIR / "fairness_mediation_and_phi4_cpt_results.json"


def _save(res: Dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_JSON)


def compute_weights_only_U_L0_any(mod, k: int = 16) -> torch.Tensor:
    """Architecture-agnostic top-k right singular vectors of stacked Layer-0 input projections."""
    layer0 = mod.model.layers[0]
    mats = []
    sa = layer0.self_attn
    if hasattr(sa, "qkv_proj"):
        mats.append(sa.qkv_proj.weight.detach().float().cpu())
    else:
        for attr in ("q_proj", "k_proj", "v_proj"):
            if hasattr(sa, attr):
                mats.append(getattr(sa, attr).weight.detach().float().cpu())
    mlp = layer0.mlp
    if hasattr(mlp, "gate_up_proj"):
        mats.append(mlp.gate_up_proj.weight.detach().float().cpu())
    else:
        for attr in ("gate_proj", "up_proj"):
            if hasattr(mlp, attr):
                mats.append(getattr(mlp, attr).weight.detach().float().cpu())
    assert mats, "No Layer-0 input projections found!"
    W_stack = torch.cat(mats, dim=0)
    _, _, Vh = torch.linalg.svd(W_stack, full_matrices=False)
    return Vh[:k].T.contiguous()  # [d, k]


def compute_weights_only_U_emb(E_all_cpu: torch.Tensor, exclude_ids: Set[int], k: int = 64, seed: int = 123) -> torch.Tensor:
    """Top-k principal directions of 16,384 disjoint non-protected embedding rows."""
    V = E_all_cpu.shape[0]
    pool = [i for i in range(V) if i not in exclude_ids]
    rng = random.Random(seed)
    samp = rng.sample(pool, min(16384, len(pool)))
    X = E_all_cpu[samp].float()
    X = X - X.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return Vh[:k].T.contiguous()  # [d, k]


def make_random_orthonormal_basis(d: int, k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    G = torch.randn((d, k), generator=gen, dtype=torch.float64)
    Q, _ = torch.linalg.qr(G, mode="reduced")
    return Q.float().contiguous()  # [d, k]


def build_targeted_subspace_mediation(
    E_exact: torch.Tensor,
    M_nat: torch.Tensor,
    U_sub: torch.Tensor,
    mode: str,
    seed: int = 2027,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Direct causal mediation operators preserving EXACT per-token cosine and L2 norm (<1e-4):
      - mode='remove_U' (Necessity):
          Decompose unit orthogonal residual r_hat = r_par + r_perp w.r.t. orthonormal basis U [d, k].
          Replace ONLY r_par (k dims) with an equal-norm random direction strictly inside U^perp,
          leaving the remaining (d - k) dims of the natural residual r_perp UNTOUCHED.
          Re-orthogonalize against e_hat and reconstruct exact cosine & norm.
      - mode='keep_U_only' (Sufficiency of natural U-component):
          Keep ONLY r_par (k dims) FIXED, and apply a shared Haar orthogonal rotation ONLY to r_perp
          inside U^perp. Re-orthogonalize against e_hat and reconstruct exact cosine & norm.
    """
    assert mode in ("remove_U", "keep_U_only")
    ex = E_exact.detach().float().cpu()
    ap = M_nat.detach().float().cpu()
    U = U_sub.detach().float().cpu()  # [d, k]
    n, d = ex.shape
    k = U.shape[1]

    norms = ex.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    e_hat = ex / norms
    ap_hat = ap / ap.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos_t = (ap_hat * e_hat).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    sin_t = torch.sqrt((1.0 - cos_t.pow(2)).clamp_min(0.0))

    r_raw = ap_hat - cos_t * e_hat
    r_hat = r_raw / r_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    # Orthogonal split r_hat = r_par + r_perp
    coeffs = r_hat @ U  # [n, k]
    r_par = coeffs @ U.T  # [n, d]
    r_perp = r_hat - r_par  # [n, d]
    e_in_U_before = float(coeffs.pow(2).sum(dim=-1).mean().item())

    gen = torch.Generator(device="cpu").manual_seed(seed)
    if mode == "remove_U":
        # Draw a shared random k-dim orthonormal target V_tgt strictly orthogonal to U
        G = torch.randn((d, k), generator=gen, dtype=torch.float64)
        U64 = U.double()
        G = G - U64 @ (U64.T @ G)
        V_tgt, _ = torch.linalg.qr(G, mode="reduced")
        V_tgt = V_tgt.float()
        # Map r_par -> coeffs @ V_tgt.T (exact same norm & Gram structure as r_par, now in U^perp!)
        r_new = r_perp + coeffs @ V_tgt.T
    else:
        # Rotate ONLY r_perp inside U^perp via a Haar orthogonal matrix Q on R^d projected onto U^perp
        G = torch.randn((d, d), generator=gen, dtype=torch.float64)
        Q, R = torch.linalg.qr(G)
        signs = torch.sign(torch.diag(R))
        signs[signs == 0] = 1.0
        Q = (Q * signs.unsqueeze(0)).float()
        # Rotate r_perp, project back into U^perp, and rescale to match ||r_perp||
        rp_rot = r_perp @ Q.T
        rp_rot = rp_rot - (rp_rot @ U) @ U.T
        rp_norm_orig = r_perp.norm(dim=-1, keepdim=True)
        rp_rot = rp_rot / rp_rot.norm(dim=-1, keepdim=True).clamp_min(1e-12) * rp_norm_orig
        r_new = r_par + rp_rot

    # Re-orthogonalize against e_hat to preserve exact per-token cosine & norm
    u_orth = r_new - (r_new * e_hat).sum(dim=-1, keepdim=True) * e_hat
    u_hat = u_orth / u_orth.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    M_out = norms * (cos_t * e_hat + sin_t * u_hat)

    # Strict geometric audit
    out_hat = M_out / M_out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    max_cos_err = float(((out_hat * e_hat).sum(dim=-1, keepdim=True) - cos_t).abs().max().item())
    max_norm_err = float(((M_out.norm(dim=-1, keepdim=True) - norms).abs() / norms).max().item())
    e_in_U_after = float((u_hat @ U).pow(2).sum(dim=-1).mean().item())
    assert max_cos_err < 1e-4 and max_norm_err < 1e-4, f"Invariance violated: {max_cos_err}, {max_norm_err}"

    audit = {
        "e_in_U_before": round(e_in_U_before, 5),
        "e_in_U_after": round(e_in_U_after, 5),
        "max_cos_err": round(max_cos_err, 7),
        "max_norm_err": round(max_norm_err, 7),
    }
    return M_out.to(dtype=E_exact.dtype, device=E_exact.device), audit


def _load_mgsm_zh_items() -> List[Dict]:
    mgsm_local = LOCAL_BENCH_DIR / "mgsm_zh_250.json"
    if mgsm_local.exists():
        return json.loads(mgsm_local.read_text(encoding="utf-8"))[:250]
    import datasets as hf_datasets
    ds = hf_datasets.load_dataset("juletxara/mgsm", "zh", split="test")
    return [{"question": row["question"], "answer": str(row["answer_number"])} for row in ds]


def _is_multi_hanzi(s: str) -> bool:
    return bool(s) and len(s) >= 2 and all("\u4e00" <= c <= "\u9fff" for c in s)


# =============================================================================
# PART A: UNIFIED 5-INITIALIZER FAIRNESS MATRIX (REVERSE + HIGH-EXP FORWARD)
# =============================================================================
def run_fairness_and_forward(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    from core.tokenizer_utils import _token_str_map_fixed, decode_piece_surface_fixed
    from core.initializers import apply_transplant_to_model
    from core.experiment_utils import build_omp_fixed
    from core.tokenizer_utils import _build_htok_from_pids
    from core.experiment_utils import GSM_PROMPT_FMT, load_full_gsm8k_1319
    from core.eval_harness import extract_gsm8k_gold, extract_pred_num, norm_num
    from core.experiment_utils import _over_continuation_stats
    from core.experiment_utils import build_focus_fixed
    from core.experiment_utils import _eval_texts_gsm8k
    from core.tokenizer_utils import _get_exact_shared_donor_ids
    from core.experiment_utils import MGSM_ZH_PROMPT_FMT

    print("\n" + "=" * 78, flush=True)
    print("PART A: UNIFIED 5-INITIALIZER FAIRNESS MATRIX (REVERSE GSM8K + FORWARD MGSM-ZH)", flush=True)
    print("=" * 78, flush=True)

    part_a = results.get("fairness_and_forward", {})

    def _build_fvt_pair(b_tok, d_tok, tm, Vb: int, Vd: int, exact_sh: Set[int], eos_set: Set[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        E_in = tm.new_in.float().clone()
        E_out = tm.new_out.float().clone()
        Eb_in = tm.E_b_in.float()
        Eb_out = tm.E_b_out.float()
        for did in range(Vd):
            if did in exact_sh or did in eos_set:
                continue
            s = decode_piece_surface_fixed(d_tok, did)
            if not s:
                continue
            bids = [b for b in b_tok.encode(s, add_special_tokens=False) if 0 <= b < Vb]
            if bids:
                E_in[did] = Eb_in[bids].mean(dim=0)
                E_out[did] = Eb_out[bids].mean(dim=0)
        return E_in, E_out

    def _build_rand_pair(tm, Vd: int, exact_sh: Set[int], eos_set: Set[int], seed: int = 2027) -> Tuple[torch.Tensor, torch.Tensor]:
        E_in = tm.new_in.float().clone()
        E_out = tm.new_out.float().clone()
        g = torch.Generator(device="cpu").manual_seed(seed)
        med_in = float(tm.E_b_in.float().norm(dim=-1).median().item())
        med_out = float(tm.E_b_out.float().norm(dim=-1).median().item())
        don_ids = [did for did in range(Vd) if did not in exact_sh and did not in eos_set]
        zi = F.normalize(torch.randn((len(don_ids), E_in.shape[1]), generator=g), dim=-1) * med_in
        zo = F.normalize(torch.randn((len(don_ids), E_out.shape[1]), generator=g), dim=-1) * med_out
        E_in[don_ids] = zi
        E_out[don_ids] = zo
        return E_in, E_out

    # -------------------------------------------------------------------------
    # (A1) Reverse High Exposure: Qwen2.5-7B -> Llama-3.1Tok (GSM8K n=250, bs=125)
    #      All 5 initializers x {fb_only, full_in_out}
    # -------------------------------------------------------------------------
    if not part_a.get("a1_reverse_gsm8k_5x2", {}).get("_done"):
        t0 = time.time()
        print("\n--- [A1] Reverse GSM8K 5x2 Matrix: Qwen2.5-7B -> Llama-3.1Tok (n=250, bs=125) ---", flush=True)
        b_name = "Qwen/Qwen2.5-7B-Instruct"
        d_name = "meta-llama/Llama-3.1-8B-Instruct"
        b_mod, b_tok, d_tok, tm_ridge, extra_d = build_omp_fixed(b_name, d_name, device, dtype)
        _, _, _, tm_foc, _ = build_focus_fixed(b_name, d_name, device, dtype)
        b_mod = b_mod.to(device).eval()
        Vb = b_mod.get_input_embeddings().weight.shape[0]
        Vd = tm_ridge.donor_vocab_size

        b_map = _token_str_map_fixed(b_tok, Vb)
        d_map = _token_str_map_fixed(d_tok, Vd)
        shared_strs = [s for s in d_map if s in b_map]
        sh_d = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
        sh_b = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)
        sh_d_set = set(sh_d.tolist())
        miss_d = [i for i in range(Vd) if i not in sh_d_set]
        rec_in, rec_out, _ = compute_iterative_omp_matrix(
            tm_ridge.E_d_in[miss_d], tm_ridge.E_d_in[sh_d], tm_ridge.E_b_in[sh_b], tm_ridge.E_b_out[sh_b], device, k_omp=16
        )

        mod_B, off_B = apply_transplant_to_model(b_mod, tm_ridge, device, protected_base_ids=[])
        del b_mod
        clear_mem()
        ht_B = _build_htok_from_pids(d_tok, b_tok, tm_ridge, extra_d, {}, [], off_B)
        eos_set = set(tm_ridge.eos_stop_ids)
        d_pad = d_tok.pad_token_id if isinstance(d_tok.pad_token_id, int) else tm_ridge.eos_stop_ids[0]
        exact_sh = _get_exact_shared_donor_ids(tm_ridge, b_tok, d_tok, Vb, decode_piece_surface_fixed)
        don_only_set = {did for did in range(Vd) if did not in eos_set and did not in exact_sh}

        E_nat_dev = tm_ridge.E_b_in.to(device=device, dtype=dtype)
        E_ridge_in = mod_B.get_input_embeddings().weight.detach().clone()
        E_ridge_out = mod_B.get_output_embeddings().weight.detach().clone()

        def _pack(M_in_cpu: torch.Tensor, M_out_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            Ei = E_ridge_in.clone()
            Eo = E_ridge_out.clone()
            n_r = min(Ei.shape[0], M_in_cpu.shape[0])
            Ei[:n_r] = M_in_cpu[:n_r].to(device=device, dtype=dtype)
            Eo[:n_r] = M_out_cpu[:n_r].to(device=device, dtype=dtype)
            for eid in eos_set:
                Ei[eid] = E_ridge_in[eid]
                Eo[eid] = E_ridge_out[eid]
            return Ei, Eo

        fvt_in_c, fvt_out_c = _build_fvt_pair(b_tok, d_tok, tm_ridge, Vb, Vd, exact_sh, eos_set)
        rnd_in_c, rnd_out_c = _build_rand_pair(tm_ridge, Vd, exact_sh, eos_set, seed=2027)
        omp_in_c = tm_ridge.new_in.float().clone()
        omp_out_c = tm_ridge.new_out.float().clone()
        omp_in_c[miss_d] = rec_in
        omp_out_c[miss_d] = rec_out

        init_mats = {
            "piece_mean": _pack(fvt_in_c, fvt_out_c),
            "focus": _pack(tm_foc.new_in.float(), tm_foc.new_out.float()),
            "random": _pack(rnd_in_c, rnd_out_c),
            "omp16": _pack(omp_in_c, omp_out_c),
            "anchor_ridge": (E_ridge_in, E_ridge_out),
        }

        gsm_all = load_full_gsm8k_1319()
        p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
        g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]
        enc_nat = [b_tok.encode(p, add_special_tokens=True) for p in p_gsm]
        b_pad = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else b_tok.eos_token_id

        @torch.no_grad()
        def _eval_rev(E_fb: torch.Tensor, W_out: torch.Tensor) -> Dict:
            mod_B.get_output_embeddings().weight.copy_(W_out)
            all_g: List[List[int]] = []
            for s0 in range(0, len(enc_nat), 125):
                ch = enc_nat[s0 : s0 + 125]
                Bc = len(ch)
                ml = max(len(x) for x in ch)
                inp = torch.full((Bc, ml), b_pad, dtype=torch.long, device=device)
                msk = torch.zeros((Bc, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                op = mod_B(inputs_embeds=E_nat_dev[inp], attention_mask=msk, use_cache=True)
                past = op.past_key_values
                nxt = op.logits[:, -1, :].argmax(dim=-1)
                del op
                gs: List[List[int]] = [[] for _ in range(Bc)]
                done = [False] * Bc
                for stp in range(320):
                    stoks = nxt.tolist()
                    all_d = True
                    for bi in range(Bc):
                        if not done[bi]:
                            t = stoks[bi]
                            gs[bi].append(t)
                            if t in eos_set:
                                done[bi] = True
                            else:
                                all_d = False
                    if all_d or stp == 319:
                        break
                    msk = torch.cat([msk, torch.ones((Bc, 1), dtype=torch.long, device=device)], dim=1)
                    op = mod_B(inputs_embeds=E_fb[nxt].unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                    past = op.past_key_values
                    nxt = op.logits[:, -1, :].argmax(dim=-1)
                    del op
                all_g.extend(gs)
            ev = _eval_texts_gsm8k([ht_B.decode(g) for g in all_g], p_gsm, g_gsm, all_g, norm_num, extract_pred_num, _over_continuation_stats)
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

        res_fb, res_full = {}, {}
        hits_fb, hits_full = {}, {}
        for name, (Ei, Eo) in init_mats.items():
            rf = _eval_rev(Ei, E_ridge_out)
            rfl = _eval_rev(Ei, Eo)
            res_fb[name] = {k: v for k, v in rf.items() if k != "hits"}
            res_full[name] = {k: v for k, v in rfl.items() if k != "hits"}
            hits_fb[name] = rf["hits"]
            hits_full[name] = rfl["hits"]
            print(
                f"  [A1 {name:12s}] FB-only: Acc={rf['acc_pct']:5.1f}% (Emit={rf['donor_only_emit_pct']:5.2f}%, Traj={rf['traj_exposed_pct']:4.1f}%) | "
                f"Full(E+W): Acc={rfl['acc_pct']:5.1f}% (Emit={rfl['donor_only_emit_pct']:5.2f}%, Traj={rfl['traj_exposed_pct']:4.1f}%)",
                flush=True,
            )

        part_a["a1_reverse_gsm8k_5x2"] = {
            "pair": "Qwen2.5-7B -> Llama-3.1Tok (GSM8K n=250, bs=125)",
            "fb_only": res_fb,
            "full_in_out": res_full,
            "mcnemar_full": {
                "mean_vs_focus": _paired_mcnemar_exact(hits_full["piece_mean"], hits_full["focus"]),
                "mean_vs_omp16": _paired_mcnemar_exact(hits_full["piece_mean"], hits_full["omp16"]),
                "mean_vs_ridge": _paired_mcnemar_exact(hits_full["piece_mean"], hits_full["anchor_ridge"]),
                "mean_vs_rand": _paired_mcnemar_exact(hits_full["piece_mean"], hits_full["random"]),
                "omp16_vs_ridge": _paired_mcnemar_exact(hits_full["omp16"], hits_full["anchor_ridge"]),
                "focus_vs_ridge": _paired_mcnemar_exact(hits_full["focus"], hits_full["anchor_ridge"]),
            },
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["fairness_and_forward"] = part_a
        _save(results)
        del mod_B, init_mats, E_nat_dev, E_ridge_in, E_ridge_out, tm_ridge, tm_foc
        clear_mem()

    # -------------------------------------------------------------------------
    # (A2) HIGH-EXPOSURE FORWARD TRANSFER: Llama-3.1-8B -> Qwen2.5Tok on Chinese MGSM-zh!
    #      Same forward pair that had 0.00% exposure on English GSM8K!
    #      Restores 1,100 multi-digit atoms so numeric early stopping doesn't mask
    #      forward Chinese donor-only feedback separation; evaluates all 5 initializers x {fb, full}.
    # -------------------------------------------------------------------------
    if not part_a.get("a2_forward_mgsmzh_5x2", {}).get("_done"):
        t0 = time.time()
        print("\n--- [A2] HIGH-EXPOSURE FORWARD Transfer: Llama-3.1-8B -> Qwen2.5Tok (MGSM-zh n=250, bs=125) ---", flush=True)
        b_name = "meta-llama/Llama-3.1-8B-Instruct"
        d_name = "Qwen/Qwen2.5-7B-Instruct"
        b_mod, b_tok, d_tok, tm_ridge, extra_d = build_omp_fixed(b_name, d_name, device, dtype)
        _, _, _, tm_foc, _ = build_focus_fixed(b_name, d_name, device, dtype)
        b_mod = b_mod.to(device).eval()
        Vb = b_mod.get_input_embeddings().weight.shape[0]
        Vd = tm_ridge.donor_vocab_size

        b_map = _token_str_map_fixed(b_tok, Vb)
        d_map = _token_str_map_fixed(d_tok, Vd)
        shared_strs = [s for s in d_map if s in b_map]
        sh_d = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
        sh_b = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)
        sh_d_set = set(sh_d.tolist())
        miss_d = [i for i in range(Vd) if i not in sh_d_set]
        rec_in, rec_out, _ = compute_iterative_omp_matrix(
            tm_ridge.E_d_in[miss_d], tm_ridge.E_d_in[sh_d], tm_ridge.E_b_in[sh_b], tm_ridge.E_b_out[sh_b], device, k_omp=16
        )

        # Protect the 1,100 native multi-digit atoms (2-3 digit integers) so forward Chinese
        # donor-only tokens are cleanly tested without numeric early-stop confounding!
        num_pids = [
            tid for tid in range(min(Vb, len(b_tok)))
            if (s := decode_piece_surface_fixed(b_tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
        ][:1100]
        id_to_str = {tid: decode_piece_surface_fixed(b_tok, tid) for tid in num_pids}

        mod_H, off_H = apply_transplant_to_model(b_mod, tm_ridge, device, protected_base_ids=num_pids)
        del b_mod
        clear_mem()
        ht_H = _build_htok_from_pids(d_tok, b_tok, tm_ridge, extra_d, id_to_str, num_pids, off_H)
        eos_set = set(tm_ridge.eos_stop_ids)
        exact_sh = _get_exact_shared_donor_ids(tm_ridge, b_tok, d_tok, Vb, decode_piece_surface_fixed)
        # Donor-only tokens are strictly unshared Qwen2.5Tok tokens (< Vd), NOT protected digits (>= off_H)
        don_only_set = {did for did in range(Vd) if did not in eos_set and did not in exact_sh}

        E_nat_dev = tm_ridge.E_b_in.to(device=device, dtype=dtype)
        E_ridge_in = mod_H.get_input_embeddings().weight.detach().clone()
        E_ridge_out = mod_H.get_output_embeddings().weight.detach().clone()

        def _pack_h(M_in_cpu: torch.Tensor, M_out_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            Ei = E_ridge_in.clone()
            Eo = E_ridge_out.clone()
            Ei[:Vd] = M_in_cpu[:Vd].to(device=device, dtype=dtype)
            Eo[:Vd] = M_out_cpu[:Vd].to(device=device, dtype=dtype)
            for eid in eos_set:
                Ei[eid] = E_ridge_in[eid]
                Eo[eid] = E_ridge_out[eid]
            if tm_ridge.bos_new_id is not None and tm_ridge.bos_new_id < Ei.shape[0]:
                Ei[tm_ridge.bos_new_id] = E_ridge_in[tm_ridge.bos_new_id]
                Eo[tm_ridge.bos_new_id] = E_ridge_out[tm_ridge.bos_new_id]
            # Protected multi-digit rows [off_H:] stay 100% exact native!
            return Ei, Eo

        fvt_in_c, fvt_out_c = _build_fvt_pair(b_tok, d_tok, tm_ridge, Vb, Vd, exact_sh, eos_set)
        rnd_in_c, rnd_out_c = _build_rand_pair(tm_ridge, Vd, exact_sh, eos_set, seed=2027)
        omp_in_c = tm_ridge.new_in.float().clone()
        omp_out_c = tm_ridge.new_out.float().clone()
        omp_in_c[miss_d] = rec_in
        omp_out_c[miss_d] = rec_out

        init_mats = {
            "piece_mean": _pack_h(fvt_in_c, fvt_out_c),
            "focus": _pack_h(tm_foc.new_in.float(), tm_foc.new_out.float()),
            "random": _pack_h(rnd_in_c, rnd_out_c),
            "omp16": _pack_h(omp_in_c, omp_out_c),
            "anchor_ridge": (E_ridge_in, E_ridge_out),
        }

        zh_items = _load_mgsm_zh_items()
        p_zh = [MGSM_ZH_PROMPT_FMT.format(q=it["question"]) for it in zh_items]
        g_zh = [norm_num(str(it.get("answer_number", it.get("answer")))) for it in zh_items]
        enc_nat_zh = [b_tok.encode(p, add_special_tokens=True) for p in p_zh]
        b_pad = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else b_tok.eos_token_id

        @torch.no_grad()
        def _eval_fwd_zh(E_fb: torch.Tensor, W_out: torch.Tensor, mask_digits: bool = False) -> Dict:
            mod_H.get_output_embeddings().weight.copy_(W_out)
            all_g: List[List[int]] = []
            for s0 in range(0, len(enc_nat_zh), 125):
                ch = enc_nat_zh[s0 : s0 + 125]
                Bc = len(ch)
                ml = max(len(x) for x in ch)
                inp = torch.full((Bc, ml), b_pad, dtype=torch.long, device=device)
                msk = torch.zeros((Bc, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                op = mod_H(inputs_embeds=E_nat_dev[inp], attention_mask=msk, use_cache=True)
                past = op.past_key_values
                lg = op.logits[:, -1, :].float()
                if mask_digits:
                    lg[:, off_H:] = -1e9
                nxt = lg.argmax(dim=-1)
                del op
                gs: List[List[int]] = [[] for _ in range(Bc)]
                done = [False] * Bc
                for stp in range(320):
                    stoks = nxt.tolist()
                    all_d = True
                    for bi in range(Bc):
                        if not done[bi]:
                            t = stoks[bi]
                            gs[bi].append(t)
                            if t in eos_set:
                                done[bi] = True
                            else:
                                all_d = False
                    if all_d or stp == 319:
                        break
                    msk = torch.cat([msk, torch.ones((Bc, 1), dtype=torch.long, device=device)], dim=1)
                    op = mod_H(inputs_embeds=E_fb[nxt].unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                    past = op.past_key_values
                    lg = op.logits[:, -1, :].float()
                    if mask_digits:
                        lg[:, off_H:] = -1e9
                    nxt = lg.argmax(dim=-1)
                    del op
                all_g.extend(gs)
            ev = _eval_texts_gsm8k([ht_H.decode(g) for g in all_g], p_zh, g_zh, all_g, norm_num, extract_pred_num, _over_continuation_stats)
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

        # Quick B=0 strict exposure reference on Forward MGSM-zh
        r_b0_mean = _eval_fwd_zh(init_mats["piece_mean"][0], init_mats["piece_mean"][1], mask_digits=True)
        r_b0_ridge = _eval_fwd_zh(init_mats["anchor_ridge"][0], init_mats["anchor_ridge"][1], mask_digits=True)
        print(
            f"  [A2 B=0 Strict Ref] Mean={r_b0_mean['acc_pct']:4.1f}% (Emit={r_b0_mean['donor_only_emit_pct']:5.2f}%, Traj={r_b0_mean['traj_exposed_pct']:5.1f}%) | "
            f"Ridge={r_b0_ridge['acc_pct']:4.1f}% (Emit={r_b0_ridge['donor_only_emit_pct']:5.2f}%, Traj={r_b0_ridge['traj_exposed_pct']:5.1f}%)",
            flush=True,
        )

        # Main 5x2 Forward High-Exposure Matrix (B=1.1k numeric restored, 42.6k Qwen2.5 donor-only exposed)
        res_fb, res_full = {}, {}
        hits_fb, hits_full = {}, {}
        # Use Piece Mean's W_U as the locked output head for fb_only so donor-only Chinese tokens are actually emitted cleanly!
        W_out_locked = init_mats["piece_mean"][1]
        for name, (Ei, Eo) in init_mats.items():
            rf = _eval_fwd_zh(Ei, W_out_locked, mask_digits=False)
            rfl = _eval_fwd_zh(Ei, Eo, mask_digits=False)
            res_fb[name] = {k: v for k, v in rf.items() if k != "hits"}
            res_full[name] = {k: v for k, v in rfl.items() if k != "hits"}
            hits_fb[name] = rf["hits"]
            hits_full[name] = rfl["hits"]
            print(
                f"  [A2 Fwd-ZH {name:12s}] FB-only: Acc={rf['acc_pct']:5.1f}% (Emit={rf['donor_only_emit_pct']:5.2f}%, Traj={rf['traj_exposed_pct']:5.1f}%) | "
                f"Full(E+W): Acc={rfl['acc_pct']:5.1f}% (Emit={rfl['donor_only_emit_pct']:5.2f}%, Traj={rfl['traj_exposed_pct']:5.1f}%)",
                flush=True,
            )

        part_a["a2_forward_mgsmzh_5x2"] = {
            "pair": "Llama-3.1-8B -> Qwen2.5Tok (FORWARD MGSM-zh n=250, bs=125; B=1.1k digits restored)",
            "b0_strict_ref": {
                "piece_mean": {k: v for k, v in r_b0_mean.items() if k != "hits"},
                "anchor_ridge": {k: v for k, v in r_b0_ridge.items() if k != "hits"},
            },
            "fb_only_locked_fvt_wu": res_fb,
            "full_in_out": res_full,
            "mcnemar_fb": {
                "mean_vs_focus": _paired_mcnemar_exact(hits_fb["piece_mean"], hits_fb["focus"]),
                "mean_vs_omp16": _paired_mcnemar_exact(hits_fb["piece_mean"], hits_fb["omp16"]),
                "mean_vs_ridge": _paired_mcnemar_exact(hits_fb["piece_mean"], hits_fb["anchor_ridge"]),
                "mean_vs_rand": _paired_mcnemar_exact(hits_fb["piece_mean"], hits_fb["random"]),
            },
            "mcnemar_full": {
                "mean_vs_focus": _paired_mcnemar_exact(hits_full["piece_mean"], hits_full["focus"]),
                "mean_vs_omp16": _paired_mcnemar_exact(hits_full["piece_mean"], hits_full["omp16"]),
                "mean_vs_ridge": _paired_mcnemar_exact(hits_full["piece_mean"], hits_full["anchor_ridge"]),
                "mean_vs_rand": _paired_mcnemar_exact(hits_full["piece_mean"], hits_full["random"]),
            },
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["fairness_and_forward"] = part_a
        _save(results)
        del mod_H, init_mats, E_nat_dev, E_ridge_in, E_ridge_out, tm_ridge, tm_foc
        clear_mem()


# =============================================================================
# PART B: DIRECT NECESSITY + SUFFICIENCY SUBSPACE CAUSAL MEDIATION (U_L0 vs U_emb)
# =============================================================================
def run_subspace_mediation(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.tokenizer_utils import _get_single_digit_map
    from core.experiment_utils import GSM_PROMPT_FMT, load_full_gsm8k_1319
    from core.eval_harness import extract_gsm8k_gold, norm_num
    from core.experiment_utils import MGSM_ZH_PROMPT_FMT

    print("\n" + "=" * 78, flush=True)
    print("PART B: DIRECT NECESSITY (Remove-U) & SUFFICIENCY (Keep-U) CAUSAL MEDIATION", flush=True)
    print("=" * 78, flush=True)

    part_b = results.get("subspace_mediation", {})
    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]
    zh_items = _load_mgsm_zh_items()
    p_zh = [MGSM_ZH_PROMPT_FMT.format(q=it["question"]) for it in zh_items]
    g_zh = [norm_num(str(it.get("answer_number", it.get("answer")))) for it in zh_items]
    seeds = [2027, 2028, 2029]

    specs = [
        ("llama31_num_b50", "meta-llama/Llama-3.1-8B-Instruct", "num_b50", p_gsm, g_gsm, 125),
        ("olmo2_num_b50", "allenai/OLMo-2-1124-7B-Instruct", "num_b50", p_gsm, g_gsm, 125),
        ("qwen25_hanzi_fvt", "Qwen/Qwen2.5-7B-Instruct", "hanzi_fvt", p_zh, g_zh, 125),
    ]

    for tag, mname, kind, prompts_l, golds_l, bs_e in specs:
        if part_b.get(tag, {}).get("_done"):
            print(f"  [Part B] Skipping {tag} (already saved)", flush=True)
            continue
        t0 = time.time()
        print(f"\n--- [Part B: {tag}] {mname} ({kind}) ---", flush=True)
        mp = resolve_model_id(mname)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_input_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        E_base_cpu = mod.get_input_embeddings().weight.detach().float().cpu().clone()
        d_dim = E_base_cpu.shape[1]

        if kind == "num_b50":
            sd_b = _get_single_digit_map(tok, Vb)
            tgt_ids = [
                tid for tid in range(Vlim)
                if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
            ][:1100]
            E_ex = E_base_cpu[tgt_ids].clone()
            M_fvt = torch.empty_like(E_ex)
            for ii, tid in enumerate(tgt_ids):
                s = decode_piece_surface_fixed(tok, tid)
                cids = [sd_b[int(ch)] for ch in s if ch.isdigit()]
                vm = E_base_cpu[cids].mean(dim=0) if cids else E_ex[ii]
                M_fvt[ii] = F.normalize(vm, dim=-1) * E_ex[ii].norm()
            M_nat = F.normalize(0.5 * E_ex + 0.5 * M_fvt, dim=-1) * E_ex.norm(dim=-1, keepdim=True)
            # Exact 10-dimensional single-digit constituent span U_digit (0.24% of d=4096)
            dig10 = E_base_cpu[[sd_b[i] for i in range(10)]].float()
            U_const, _ = torch.linalg.qr(dig10.T.double(), mode="reduced")
            U_const = U_const.float().contiguous()  # [d, 10]
        else:
            # Qwen2.5-7B 4k multi-character Hanzi FVT-Mean (Table 9A / 10C protocol)
            tgt_ids = [
                tid for tid in range(Vlim)
                if _is_multi_hanzi(decode_piece_surface_fixed(tok, tid))
            ][:4000]
            E_ex = E_base_cpu[tgt_ids].clone()
            M_nat = torch.empty_like(E_ex)
            const_used: Set[int] = set()
            for ii, tid in enumerate(tgt_ids):
                s = decode_piece_surface_fixed(tok, tid)
                cids = []
                for ch in s:
                    cids.extend(tok.encode(ch, add_special_tokens=False))
                cids = [c for c in cids if 0 <= c < Vb]
                const_used.update(cids)
                vm = E_base_cpu[cids].mean(dim=0) if cids else E_ex[ii]
                M_nat[ii] = F.normalize(vm, dim=-1) * E_ex[ii].norm()
            # Top-k constituent Hanzi subspace (capped at d//2 - 64 so U^perp has >= k dims for exact QR!)
            C_mat = E_base_cpu[sorted(const_used)].float()
            k_c = min(C_mat.shape[0], d_dim // 2 - 64)
            _, _, Vh_c = torch.linalg.svd(C_mat, full_matrices=False)
            U_const = Vh_c[:k_c].T.contiguous()  # [d, k_c]

        U_L0 = compute_weights_only_U_L0_any(mod, k=16)
        U_emb = compute_weights_only_U_emb(E_base_cpu, set(tgt_ids), k=64, seed=123)
        U_rand = make_random_orthonormal_basis(d_dim, k=16, seed=999)

        enc_p = [tok.encode(p, add_special_tokens=True) for p in prompts_l]
        # Build 40 teacher-forced reference sequences on prompts[0:40] using native model generations!
        nat_eval = eval_gsm8k_detailed(
            mod, enc_p, prompts_l, golds_l, lambda ids: tok.decode(ids, skip_special_tokens=True),
            eos_l, pad_id, device, max_new_tokens=320, bs=bs_e
        )
        # Generate 40 native trajectories for exact teacher-forced target-position KL audit (matching the standard protocol!)
        kl_enc: List[List[int]] = []
        with torch.no_grad():
            ch40 = enc_p[:40]
            ml = max(len(x) for x in ch40)
            inp40 = torch.full((len(ch40), ml), pad_id, dtype=torch.long, device=device)
            msk40 = torch.zeros((len(ch40), ml), dtype=torch.long, device=device)
            for bi, x in enumerate(ch40):
                inp40[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                msk40[bi, ml - len(x) :] = 1
            out40 = mod.generate(
                input_ids=inp40,
                attention_mask=msk40,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_l,
            )
            for bi, x in enumerate(ch40):
                gen_ids = out40[bi, ml:].tolist()
                trimmed = []
                for g_id in gen_ids:
                    trimmed.append(g_id)
                    if g_id in eos_l:
                        break
                kl_enc.append((x + trimmed)[:384])
            del inp40, msk40, out40
        tgt_set = set(tgt_ids)
        kl_batches, ref_logp_list, tgt_masks = [], [], []
        with torch.no_grad():
            for s0 in range(0, len(kl_enc), 20):
                ch = kl_enc[s0 : s0 + 20]
                ml = max(len(x) for x in ch)
                inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                tm_b = torch.zeros((len(ch), ml - 1), dtype=torch.bool, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, : len(x)] = 1
                    for pos in range(len(x) - 1):
                        if x[pos] in tgt_set:
                            tm_b[bi, pos] = True
                rl = mod(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
                ref_logp_list.append(F.log_softmax(rl, dim=-1).cpu())
                kl_batches.append((inp, msk))
                tgt_masks.append(tm_b)

        tgt_t = torch.tensor(tgt_ids, dtype=torch.long, device=device)
        E_orig_dev = mod.get_input_embeddings().weight.detach().clone()

        @torch.no_grad()
        def _eval_mat(M_cpu: torch.Tensor) -> Tuple[float, List[int], float]:
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            mod.get_input_embeddings().weight[tgt_t] = M_cpu.to(device=device, dtype=dtype)
            ev = eval_gsm8k_detailed(
                mod, enc_p, prompts_l, golds_l, lambda ids: tok.decode(ids, skip_special_tokens=True),
                eos_l, pad_id, device, max_new_tokens=320, bs=bs_e
            )
            # Compute target-position teacher-forced KL
            kl_sum, kl_cnt = 0.0, 0
            for (inp, msk), rlp_c, tm_b in zip(kl_batches, ref_logp_list, tgt_masks):
                if int(tm_b.sum().item()) == 0:
                    continue
                rlp = rlp_c.to(device)
                lg = mod(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
                lp = F.log_softmax(lg, dim=-1)
                kl = (rlp.exp() * (rlp - lp)).sum(dim=-1)
                kl_sum += float(kl[tm_b].sum().item())
                kl_cnt += int(tm_b.sum().item())
                del rlp, lg, lp
            return ev["acc_pct"], ev["hits"], round(kl_sum / max(1, kl_cnt), 5)

        cos_nat = float(F.cosine_similarity(M_nat, E_ex, dim=-1).mean().item())
        el0_nat = residual_energy_in_subspace(E_ex, M_nat, U_L0)
        eemb_nat = residual_energy_in_subspace(E_ex, M_nat, U_emb)
        econst_nat = residual_energy_in_subspace(E_ex, M_nat, U_const)
        nat_acc, nat_hits, nat_kl = _eval_mat(M_nat)
        print(
            f"  [{tag}] Exact={nat_eval['acc_pct']:.1f}% | Natural={nat_acc:.1f}% (KL={nat_kl:.4f}, cos={cos_nat:.3f}, "
            f"E_L0={el0_nat:.3f}, E_emb={eemb_nat:.3f}, E_const(k={U_const.shape[1]})={econst_nat:.3f})",
            flush=True,
        )

        conds = {}
        cond_specs = [
            ("full_shared_rot", None, "rot"),
            ("remove_U_const", U_const, "remove_U"),
            ("keep_U_const_only", U_const, "keep_U_only"),
            ("remove_U_L0_16", U_L0, "remove_U"),
            ("keep_U_L0_16_only", U_L0, "keep_U_only"),
            ("remove_U_emb_64", U_emb, "remove_U"),
            ("keep_U_emb_64_only", U_emb, "keep_U_only"),
            ("remove_U_rand_16", U_rand, "remove_U"),
        ]
        for cname, U_cur, cmode in cond_specs:
            accs, kls, audits, hits_list = [], [], [], []
            for sd in seeds:
                if cmode == "rot":
                    M_c, aud = build_shared_haar_rotated_matrix(E_ex, M_nat, seed=sd)
                else:
                    M_c, aud = build_targeted_subspace_mediation(E_ex, M_nat, U_cur, mode=cmode, seed=sd)
                a, h, klv = _eval_mat(M_c)
                accs.append(a); kls.append(klv); audits.append(aud); hits_list.append(h)
            mc0 = _paired_mcnemar_exact(hits_list[0], nat_hits)
            conds[cname] = {
                "mean_acc_pct": round(float(np.mean(accs)), 2),
                "std_acc_pct": round(float(np.std(accs)), 2),
                "per_seed_acc_pct": accs,
                "mean_tgt_kl": round(float(np.mean(kls)), 5),
                "diff_vs_nat_pp": round(float(np.mean(accs)) - nat_acc, 2),
                "mcnemar_s2027_vs_nat": mc0,
                "audit_s2027": audits[0],
            }
            print(
                f"  [{tag} | {cname:18s}] Acc={np.mean(accs):5.1f}%+-{np.std(accs):.1f} ({np.mean(accs)-nat_acc:+5.1f}pp, s2027 p={mc0['mcnemar_p']:.2e}) | "
                f"TgtKL={np.mean(kls):.4f} (Nat {nat_kl:.4f}) | aud={audits[0]}",
                flush=True,
            )

        # Restore exact weights before cleanup
        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
        part_b[tag] = {
            "model": mname,
            "kind": kind,
            "n_tokens": len(tgt_ids),
            "exact_acc_pct": nat_eval["acc_pct"],
            "natural_acc_pct": nat_acc,
            "natural_tgt_kl": nat_kl,
            "natural_cos": round(cos_nat, 4),
            "natural_E_U_L0_16": el0_nat,
            "natural_E_U_emb_64": eemb_nat,
            "natural_E_U_const": econst_nat,
            "U_const_rank": int(U_const.shape[1]),
            "conditions": conds,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        results["subspace_mediation"] = part_b
        _save(results)
        del mod, E_orig_dev, E_base_cpu, kl_batches, ref_logp_list
        clear_mem()


# =============================================================================
# PART C: SECOND-ARCHITECTURE CPT REPLICATION ON PHI-4-MINI (3.8B, o200k)
# =============================================================================
def run_phi4mini_cpt(results: Dict, device: torch.device, dtype: torch.dtype, corpus_jsonl: str) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.initializers import apply_transplant_to_model
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.tokenizer_utils import _build_htok_from_pids
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.tokenizer_utils import _get_single_digit_map
    from core.experiment_utils import GSM_PROMPT_FMT, load_full_gsm8k_1319
    from core.eval_harness import extract_gsm8k_gold, norm_num
    from core.experiment_utils import build_focus_fixed
    from cpt_bridge import make_digit_copy_and_ood_probes, run_chunked_cpt_loop

    print("\n" + "=" * 78, flush=True)
    print("PART C: SECOND-ARCHITECTURE FULL-PARAM CPT ON PHI-4-MINI (3.8B, o200k, 0->5M)", flush=True)
    print("=" * 78, flush=True)

    part_c = results.get("phi4mini_cpt", {})
    phi_path = resolve_model_id("microsoft/Phi-4-mini-instruct")
    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    # -------------------------------------------------------------------------
    # (C1) Strict-Donor Two-Timescale CPT: Phi-4-mini (o200k) -> Qwen2.5Tok (0 -> 5M)
    # -------------------------------------------------------------------------
    if not part_c.get("c1_strict_donor_5m", {}).get("_done"):
        t0 = time.time()
        print("\n--- [C1] Strict-Donor Two-Timescale CPT: Phi-4-mini -> Qwen2.5Tok (0->5M) ---", flush=True)
        b_mod, b_tok, d_tok, tm, extra_d = build_focus_fixed(phi_path, "Qwen/Qwen2.5-7B-Instruct", device, dtype)
        b_mod_dev = b_mod.to(device).eval()
        Vb = b_mod_dev.get_input_embeddings().weight.shape[0]
        eos_b = _get_all_base_eos_ids(b_mod_dev, b_tok, Vb)
        pad_b = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else eos_b[0]
        enc_nat = [b_tok.encode(p, add_special_tokens=True) for p in p_gsm]
        nat_ev = eval_gsm8k_detailed(
            b_mod_dev, enc_nat, p_gsm, g_gsm, lambda ids: b_tok.decode(ids, skip_special_tokens=True),
            eos_b, pad_b, device, max_new_tokens=384, bs=125
        )
        print(f"  [C1 Native Phi-4-mini Ceiling] GSM8K={nat_ev['acc_pct']:.1f}%", flush=True)

        mod_d, off_d = apply_transplant_to_model(b_mod_dev, tm, device, protected_base_ids=[])
        del b_mod_dev, b_mod
        clear_mem()
        ht_d = _build_htok_from_pids(d_tok, b_tok, tm, extra_d, {}, [], off_d)
        eos_d = tm.eos_stop_ids
        pad_d = d_tok.pad_token_id if isinstance(d_tok.pad_token_id, int) else eos_d[0]
        enc_d = [ht_d.encode(p) for p in p_gsm]

        sd_d = {}
        for d_i in range(10):
            ids_i = ht_d.encode(str(d_i))
            if ids_i:
                sd_d[d_i] = ids_i[-1]
        sd10_t = torch.tensor([sd_d[i] for i in range(10)], dtype=torch.long, device=device)
        probes_all = make_digit_copy_and_ood_probes(seed=2027)
        probe_enc = {
            k: ([ht_d.encode(pr) for pr, _ in probes_all[k]], [sd_d[int(gd)] for _, gd in probes_all[k]])
            for k in ("copy_3d", "ood_4d", "ood_dec", "ood_neg")
        }

        @torch.no_grad()
        def _eval_c1_probes(model_c) -> Dict:
            model_c.eval()
            ev = eval_gsm8k_detailed(
                model_c, enc_d, p_gsm, g_gsm, ht_d.decode, eos_d, pad_d, device, max_new_tokens=384, bs=125
            )
            res = {
                "gsm8k_acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev["strict_hash_pct"],
                "ov5_pct": ev["ov5_pct"],
            }
            for pk, (ep_l, eg_l) in probe_enc.items():
                hits_p, gaps_p = [], []
                for s0 in range(0, len(ep_l), 100):
                    ch = ep_l[s0 : s0 + 100]
                    Bc = len(ch)
                    ml = max(len(x) for x in ch)
                    inp = torch.full((Bc, ml), pad_d, dtype=torch.long, device=device)
                    msk = torch.zeros((Bc, ml), dtype=torch.long, device=device)
                    for bi, x in enumerate(ch):
                        inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                        msk[bi, ml - len(x) :] = 1
                    lg = model_c(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, -1, :].float()
                    preds = lg.argmax(dim=-1).tolist()
                    z_dig = lg.index_select(-1, sd10_t).max(dim=-1).values
                    lg_nd = lg.clone()
                    lg_nd[:, sd10_t] = -1e9
                    z_nd = lg_nd.max(dim=-1).values
                    gaps_p.extend((z_nd - z_dig).cpu().tolist())
                    for pr, gd in zip(preds, eg_l[s0 : s0 + 100]):
                        hits_p.append(int(pr == gd))
                res[f"{pk}_pct"] = round(100.0 * float(np.mean(hits_p)), 2)
                if pk == "copy_3d":
                    res["med_gap_g"] = round(float(np.median(gaps_p)), 3)
            return res

        s_info = build_cpt_token_stream_generic(ht_d.encode, eos_d[0], 5_005_000, corpus_jsonl)
        ckpts_c1 = {}
        ckpts_c1["0"] = _eval_c1_probes(mod_d)
        print(f"  [C1 Strict | 0M] {ckpts_c1['0']}", flush=True)

        def _cb_c1(ckpt_tok: int, mean_l: float, el_m: float) -> None:
            mod_d.gradient_checkpointing_disable()
            mod_d.config.use_cache = True
            ckpts_c1[str(ckpt_tok)] = {"train_loss": mean_l, "elapsed_min": el_m, **_eval_c1_probes(mod_d)}
            print(f"  [C1 Strict | {ckpt_tok/1e6:g}M] {ckpts_c1[str(ckpt_tok)]}", flush=True)
            mod_d.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            mod_d.config.use_cache = False

        run_chunked_cpt_loop(
            mod_d, s_info["tokens"], [1_000_000, 2_000_000, 5_000_000], _cb_c1, device,
            lr=2e-5, seq_len=1024, micro_bs=4, grad_accum=16, train_mode="full",
        )

        part_c["c1_strict_donor_5m"] = {
            "model": "microsoft/Phi-4-mini-instruct (3.8B, o200k)",
            "donor": "Qwen2.5Tok (FOCUS)",
            "native_gsm8k_pct": nat_ev["acc_pct"],
            "checkpoints": ckpts_c1,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "_done": True,
        }
        results["phi4mini_cpt"] = part_c
        _save(results)
        del mod_d
        clear_mem()

    # -------------------------------------------------------------------------
    # (C2/C3) Same-Cosine Warm-Start CPT on Phi-4-mini (3.8B, o200k, cos ~0.97!)
    #         Natural vs. Residual-Gram-Preserving Rotated (0 -> 5M, untied W_U)
    # -------------------------------------------------------------------------
    if not part_c.get("c23_warmstart_5m", {}).get("_done"):
        t0 = time.time()
        print("\n--- [C2/C3] Same-Cosine Warm-Start CPT on Phi-4-mini (3.8B, o200k, 0->5M) ---", flush=True)
        tok = AutoTokenizer.from_pretrained(phi_path, local_files_only=LOCAL_FILES_ONLY)
        mod_ref = AutoModelForCausalLM.from_pretrained(phi_path, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod_ref.get_input_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod_ref, tok, Vb)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        E_base_cpu = mod_ref.get_input_embeddings().weight.detach().clone().cpu()
        sd_b = _get_single_digit_map(tok, Vb)
        U_L0 = compute_weights_only_U_L0_any(mod_ref, k=16)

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
        M_rot, rot_aud = build_shared_haar_rotated_matrix(E_ex, M_nat, seed=2027)
        print(f"  [C2/C3 Phi-4-mini Setup] n_num={len(num_ids)} | {rot_aud}", flush=True)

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

        arms_c23 = part_c.get("c23_warmstart_5m", {}).get("arms", {})
        hits_store: Dict[str, Dict[str, List[int]]] = {}
        for arm_key, M_init in [("natural", M_nat), ("rotated", M_rot)]:
            mod = AutoModelForCausalLM.from_pretrained(phi_path, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
            if mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr():
                mod.lm_head.weight = torch.nn.Parameter(mod.lm_head.weight.detach().clone())
                mod.config.tie_word_embeddings = False
            with torch.no_grad():
                mod.get_input_embeddings().weight[num_t] = M_init.to(device=device, dtype=dtype)

            @torch.no_grad()
            def _eval_ws(model_c) -> Tuple[Dict, List[int]]:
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
                el0 = residual_energy_in_subspace(E_ex, cur_rows, U_L0)
                cos_c = float(F.cosine_similarity(cur_rows, E_ex.float(), dim=-1).mean().item())
                rec = {
                    "gsm8k_acc_pct": ev["acc_pct"],
                    "strict_hash_pct": ev["strict_hash_pct"],
                    "tf_kl_60": round(kl_s / max(1, kl_c), 5),
                    "energy_U_L0_16": el0,
                    "cos_num": round(cos_c, 5),
                }
                return rec, ev["hits"]

            ckpts_a = {}
            hits_store[arm_key] = {}
            r0, h0 = _eval_ws(mod)
            ckpts_a["0"] = r0
            hits_store[arm_key]["0"] = h0
            print(f"  [C2/C3 {arm_key:7s} | 0.0M] Acc={r0['gsm8k_acc_pct']:5.1f}% (Str {r0['strict_hash_pct']:4.1f}%) | KL={r0['tf_kl_60']:.4f} | E_L0={r0['energy_U_L0_16']:.3f} | cos={r0['cos_num']:.3f}", flush=True)

            def _cb_ws(ckpt_tok: int, mean_l: float, el_m: float) -> None:
                mod.gradient_checkpointing_disable()
                mod.config.use_cache = True
                rb, hb = _eval_ws(mod)
                ckpts_a[str(ckpt_tok)] = {"train_loss": mean_l, "elapsed_min": el_m, **rb}
                hits_store[arm_key][str(ckpt_tok)] = hb
                print(f"  [C2/C3 {arm_key:7s} | {ckpt_tok/1e6:3.1f}M] Acc={rb['gsm8k_acc_pct']:5.1f}% (Str {rb['strict_hash_pct']:4.1f}%) | KL={rb['tf_kl_60']:.4f} | E_L0={rb['energy_U_L0_16']:.3f} | cos={rb['cos_num']:.3f} | loss={mean_l:.4f}", flush=True)
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                mod.config.use_cache = False

            run_chunked_cpt_loop(
                mod, s_info["tokens"], eval_budgets, _cb_ws, device,
                lr=2e-5, seq_len=1024, micro_bs=4, grad_accum=16, train_mode="full",
            )

            arms_c23[arm_key] = {"checkpoints": ckpts_a, "_done": True}
            del mod
            clear_mem()

        mc_c23 = {}
        for bk in ["0", "500000", "1000000", "2000000", "5000000"]:
            mc_c23[bk] = _paired_mcnemar_exact(hits_store["rotated"][bk], hits_store["natural"][bk])
            m = mc_c23[bk]
            print(f"  [C2/C3 McNemar {int(bk)/1e6:3.1f}M] Rot vs Nat: {m['acc_a_pct']:.1f}% vs {m['acc_b_pct']:.1f}% ({m['diff_pp']:+.1f}pp, W-L={m['wins']}-{m['losses']}, p={m['mcnemar_p']:.2e})", flush=True)

        part_c["c23_warmstart_5m"] = {
            "model": "microsoft/Phi-4-mini-instruct (3.8B, o200k, untied W_U at step 0)",
            "n_num_tokens": len(num_ids),
            "rot_audit": rot_aud,
            "arms": arms_c23,
            "paired_mcnemar_rot_vs_nat": mc_c23,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "_done": True,
        }
        results["phi4mini_cpt"] = part_c
        _save(results)


def run_smoke_test() -> None:
    print("=== MEDIATION & PHI-4 CPT SMOKE TEST (CPU) ===")
    torch.manual_seed(0)
    n, d, k = 64, 256, 16
    E_ex = F.normalize(torch.randn(n, d), dim=-1) * 2.0
    U = make_random_orthonormal_basis(d, k, seed=7)
    # Build natural residual with ~50% energy inside U
    r_in = torch.randn(n, k) @ U.T
    r_out = torch.randn(n, d)
    r_out = r_out - (r_out @ U) @ U.T
    r_mix = F.normalize(r_in, dim=-1) * 0.7 + F.normalize(r_out, dim=-1) * 0.7
    r_mix = r_mix - (r_mix * F.normalize(E_ex, dim=-1)).sum(dim=-1, keepdim=True) * F.normalize(E_ex, dim=-1)
    r_mix = F.normalize(r_mix, dim=-1)
    M_nat = (0.7 * F.normalize(E_ex, dim=-1) + math.sqrt(1.0 - 0.49) * r_mix) * 2.0

    M_rem, aud_rem = build_targeted_subspace_mediation(E_ex, M_nat, U, mode="remove_U", seed=2027)
    M_keep, aud_keep = build_targeted_subspace_mediation(E_ex, M_nat, U, mode="keep_U_only", seed=2027)
    assert aud_rem["e_in_U_after"] < 0.05 and aud_rem["e_in_U_before"] > 0.35, f"Remove-U failed: {aud_rem}"
    assert abs(aud_keep["e_in_U_after"] - aud_keep["e_in_U_before"]) < 0.08, f"Keep-U failed: {aud_keep}"
    print(f"  [PASS] Remove-U: {aud_rem}")
    print(f"  [PASS] Keep-U:   {aud_keep}")
    print("ALL SMOKE TESTS PASSED 100%!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--parts", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--corpus", type=str, default=DEFAULT_CORPUS)
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    results: Dict = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    t_all = time.time()
    if "A" in args.parts:
        run_fairness_and_forward(results, device, dtype)
    if "B" in args.parts:
        run_subspace_mediation(results, device, dtype)
    if "C" in args.parts:
        run_phi4mini_cpt(results, device, dtype, corpus_jsonl=args.corpus)
    print(f"\n[DONE] elapsed={(time.time() - t_all)/60.0:.2f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
