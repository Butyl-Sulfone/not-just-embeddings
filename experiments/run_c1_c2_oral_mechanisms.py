#!/usr/bin/env python3
"""
Oral-Grade Causal Mechanism Suite: Astra R4 C1 & C2
====================================================
C1: Orthogonal Decoupling of Low-Rank Collision Severity vs. Constituent Subspace
    - Part C1-A (Multi-Digit Numbers, 2x2 Factorization at matched norm & cosine < 1e-6):
        In-U_dig x Collided          : raw piece-mean (100% anagram collision, rank ~9.3)
        In-U_dig x Order-Weighted    : positional-weighted digits in U_dig (breaks anagrams)
        In-U_dig x Zero-Collision    : independent random inside 10D U_dig (0% anagram coll.)
        Out-U_dig x Collided         : shared Haar projection onto V_tgt perp U_dig (100% residual coll.)
        Out-U_dig x Zero-Collision   : independent random inside U_dig^perp (0% collision)
    - Part C1-B (English Words Sign-Flip Decoupling at cos=0.25 & cos=0.40, matched < 1e-6):
        natural_in_Uc                : true constituent piece-mean inside U_c
        rank10_in_Uc                 : top-10 singular projection inside U_c
        collided10_in_Uc             : hard 10-cluster collision inside U_c (100% duplicate rate)
        shuffled_in_Uc               : wrong-word permuted piece-mean inside U_c (preserves rank/E_const)
        remove_Uc                    : shared projection out of U_c into U_c^perp

C2: Direct Layer-0 Activation-Level Causal Mediation (E_in stays 100% corrupted at cos=0.70)
    - Decomposes Layer-0 error into skip (dh0), Attn_0, MLP_0, and full Layer-0 output (dh1)
    - Tests 6 causal activation hooks (measuring BOTH L0..L_last drift + next-token KL AND live GSM8K):
        1. no_hook_raw               : corrupted cos=0.70 numeric E_in, zero intervention
        2. L0_targetfree_proj        : 100% target-free projection out of offline 10-digit L0 response basis
        3. L0_random_proj_ctrl       : matched-dimension random subspace projection control at Layer 0
        4. L0_zero_block_amp         : removes ONLY Layer-0 nonlinear amplification df_L0, keeps 100% raw skip dh0
        5. L0_damp_amp_to_1x         : damps dh1 back to unamplified ||dh0|| norm at Layer 0
        6. L0_rotate_delta_matched   : shared Haar rotation of dh1 keeping 100% amplified ||dh1|| norm
        7. L15_rotate_delta_matched  : mid-layer (Layer 15) matched-norm rotation control

Models: Llama-3.1-8B-Instruct & OLMo-2-1124-7B-Instruct (exact GSM8K [0:250] bs=125 protocol).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

os.environ["TOKENIZERS_PARALLELISM"] = "false"

GSM_PROMPT_FMT = "Question: {q}\nLet's solve this step by step and end with '#### <number>'.\nSolution:"
DEFAULT_SEEDS = [2027, 2028, 2029]


def clear_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_json_atomic(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def extract_gsm8k_gold(ans_text: str) -> str:
    m = re.search(r"####\s*(-?[\d,\.]+)", ans_text)
    return m.group(1).replace(",", "").strip() if m else ""


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    depth = 0
    start = idx + 7
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return ""


def extract_pred_num(text: str) -> str:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    target = clean if clean else text
    bx = extract_boxed(target)
    if bx:
        m = re.search(r"-?[\d,]+(?:\.\d+)?", bx.replace("$", ""))
        if m:
            return m.group(0).replace(",", "").strip()
    for pat in [
        r"####\s*\$?(-?[\d,]+(?:\.\d+)?)",
        r"(?:Final Answer|final answer|Answer|answer)\s*(?:is|:|=)\s*\$?(-?[\d,]+(?:\.\d+)?)",
    ]:
        ms = re.findall(pat, target)
        if ms:
            return ms[-1].replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", target.replace(",", ""))
    return nums[-1].strip() if nums else ""


def norm_num(s: str) -> str:
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return s.strip()


def score_gsm8k_texts(texts: List[str], golds: List[str]) -> Dict:
    hits, strict_hits = [], []
    for txt, g in zip(texts, golds):
        pc = norm_num(extract_pred_num(txt))
        m_sh = re.findall(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", txt)
        ps = norm_num(m_sh[-1]) if m_sh else ""
        hits.append(1 if (pc != "" and pc == g) else 0)
        strict_hits.append(1 if (ps != "" and ps == g) else 0)
    n = max(1, len(golds))
    return {
        "n": len(golds),
        "acc_pct": round(100.0 * sum(hits) / n, 2),
        "strict_hash_pct": round(100.0 * sum(strict_hits) / n, 2),
        "hits": hits,
        "strict_hits": strict_hits,
    }


def decode_piece_surface_fixed(tok, tid: int) -> str:
    try:
        raw_tok = tok.convert_ids_to_tokens(tid)
        s = tok.decode([tid], skip_special_tokens=False)
        if isinstance(raw_tok, str) and raw_tok.startswith("\u2581"):
            n_raw_sp = len(raw_tok) - len(raw_tok.lstrip("\u2581"))
            n_dec_sp = len(s) - len(s.lstrip(" "))
            if n_dec_sp < n_raw_sp:
                return (" " * (n_raw_sp - n_dec_sp)) + s
        return s
    except Exception:
        return ""


def get_all_base_eos_ids(base_mod, base_tok, V_b: int) -> List[int]:
    cands: List[int] = []
    te = base_tok.eos_token_id
    if isinstance(te, list):
        cands.extend(x for x in te if isinstance(x, int))
    elif isinstance(te, int):
        cands.append(te)
    gc_eos = getattr(getattr(base_mod, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, list):
        cands.extend(x for x in gc_eos if isinstance(x, int))
    elif isinstance(gc_eos, int):
        cands.append(gc_eos)
    return list(dict.fromkeys([x for x in cands if 0 <= x < V_b]))


def get_single_digit_map(tok, V: int) -> Dict[int, int]:
    mp = {}
    for tid in range(V):
        s = decode_piece_surface_fixed(tok, tid)
        if s.isascii() and s.isdigit() and len(s) == 1:
            mp[int(s)] = tid
    return mp


def is_pure_english_lexical_word(surf: str, min_letters: int = 3) -> bool:
    if not surf or not surf.isascii():
        return False
    core = surf[1:] if surf.startswith(" ") else surf
    return len(core) >= min_letters and core.isalpha()


def build_orthonormal_basis_from_rows(rows: torch.Tensor, tol: float = 1e-6, max_k: Optional[int] = None) -> torch.Tensor:
    X = rows.detach().double().cpu()
    if X.shape[0] == 0:
        return torch.empty((X.shape[1], 0), dtype=torch.float32)
    _, S, Vh = torch.linalg.svd(X, full_matrices=False)
    keep = S > (S[0] * tol if len(S) > 0 and S[0] > 0 else tol)
    V = Vh[keep].T
    if max_k is not None and V.shape[1] > max_k:
        V = V[:, :max_k]
    return V.float()


def make_random_orthonormal_basis(d: int, k: int, seed: int, avoid_U: Optional[torch.Tensor] = None) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    G = torch.randn((d, k), generator=gen, dtype=torch.float64)
    if avoid_U is not None and avoid_U.shape[1] > 0:
        U64 = avoid_U.detach().double().cpu()
        G = G - U64 @ (U64.T @ G)
    Q, _ = torch.linalg.qr(G, mode="reduced")
    return Q.float()


def make_haar_orthogonal(d: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    G = torch.randn((d, d), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(G)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    return (Q * signs.unsqueeze(0)).float()


def effective_rank_sv(X: torch.Tensor) -> float:
    S = torch.linalg.svdvals(X.detach().float().cpu())
    p = S.pow(2)
    s = p.sum().item()
    if s <= 1e-12:
        return 0.0
    p = p / s
    p = p[p > 1e-12]
    return round(float(torch.exp(-(p * p.log()).sum()).item()), 2)


def paired_stats(hits_a: List[int], hits_b: List[int], n_boot: int = 10000, seed: int = 2027) -> Dict:
    a = np.asarray(hits_a, dtype=np.int64)
    b = np.asarray(hits_b, dtype=np.int64)
    w = int(((a == 1) & (b == 0)).sum())
    l = int(((a == 0) & (b == 1)).sum())
    p = float(binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
    diff = (a - b).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(diff)),
        "w": w,
        "l": l,
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_lo_pp": round(float(lo), 2),
        "ci95_hi_pp": round(float(hi), 2),
        "exact_p": p,
    }


def assemble_matched_cosine(
    E_exact: torch.Tensor,
    dir_raw: torch.Tensor,
    target_cos: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Construct M matching exact per-token norm ||E_exact[i]|| and exact cosine=target_cos
    by orthogonalizing dir_raw[i] against e_hat[i] (max error < 1e-6).
    """
    ex = E_exact.detach().double().cpu()
    dr = dir_raw.detach().double().cpu()
    norms = ex.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    e_hat = ex / norms

    r = dr - (dr * e_hat).sum(dim=-1, keepdim=True) * e_hat
    rn = r.norm(dim=-1, keepdim=True)
    deg = rn.squeeze(-1) < 1e-8
    if deg.any():
        gen = torch.Generator(device="cpu").manual_seed(777)
        rv = torch.randn((int(deg.sum().item()), ex.shape[1]), generator=gen, dtype=torch.float64)
        eh_d = e_hat[deg]
        rv = rv - (rv * eh_d).sum(dim=-1, keepdim=True) * eh_d
        r[deg] = rv
        rn = r.norm(dim=-1, keepdim=True)
    r_hat = r / rn.clamp_min(1e-12)

    c = float(target_cos)
    s = math.sqrt(max(0.0, 1.0 - c * c))
    v_hat = c * e_hat + s * r_hat
    v_hat = v_hat / v_hat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    M = (v_hat * norms).float()

    cos_act = F.cosine_similarity(M.double(), ex, dim=-1)
    norm_err = (M.double().norm(dim=-1) - norms.squeeze(-1)).abs().max().item()
    return M, {
        "target_cos": round(c, 4),
        "mean_actual_cos": round(float(cos_act.mean().item()), 6),
        "max_cos_err": round(float((cos_act - c).abs().max().item()), 8),
        "max_norm_err": round(float(norm_err), 8),
    }


def residual_geometry_audit(
    E_exact: torch.Tensor,
    M_cpu: torch.Tensor,
    U_const: torch.Tensor,
    surfaces: List[str],
    is_numeric: bool,
) -> Dict:
    ex = F.normalize(E_exact.detach().float().cpu(), dim=-1)
    mm = F.normalize(M_cpu.detach().float().cpu(), dim=-1)
    cos_v = (mm * ex).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    r_hat = F.normalize(mm - cos_v * ex, dim=-1)
    U = U_const.detach().float().cpu()
    e_const = float(((r_hat @ U).pow(2).sum(dim=-1)).mean().item())

    sim_r = r_hat @ r_hat.T
    sim_r.fill_diagonal_(-2.0)
    nn_r = sim_r.max(dim=-1).values

    sim_m = mm @ mm.T
    sim_m.fill_diagonal_(-2.0)
    nn_m = sim_m.max(dim=-1).values

    out = {
        "E_U_const": round(e_const, 5),
        "res_eff_rank": effective_rank_sv(r_hat),
        "res_mean_nn_cos": round(float(nn_r.mean().item()), 4),
        "res_frac_dup_gt_099": round(float((nn_r > 0.99).float().mean().item() * 100.0), 2),
        "emb_mean_nn_cos": round(float(nn_m.mean().item()), 4),
    }
    if is_numeric:
        groups: Dict[str, List[int]] = {}
        for i, s in enumerate(surfaces):
            if len(s) == 3 and len(set(s)) >= 2:
                groups.setdefault("".join(sorted(s)), []).append(i)
        r_ana, m_ana = [], []
        for idxs in groups.values():
            if len(idxs) >= 2:
                for a in range(len(idxs)):
                    for b in range(a + 1, len(idxs)):
                        r_ana.append(float(sim_r[idxs[a], idxs[b]].item()))
                        m_ana.append(float(sim_m[idxs[a], idxs[b]].item()))
        if r_ana:
            out["res_3d_anagram_cos"] = round(float(np.mean(r_ana)), 4)
            out["emb_3d_anagram_cos"] = round(float(np.mean(m_ana)), 4)
    return out


def build_remove_U_matrix(
    E_exact: torch.Tensor,
    M_nat: torch.Tensor,
    U_sub: torch.Tensor,
    target_cos: float,
    seed: int,
) -> Tuple[torch.Tensor, Dict]:
    """
    Exact shared orthogonal map of r_par from U_sub into V_tgt perp U_sub,
    preserving pairwise Gram structure & anagram equality of r_par while
    matching exact per-token cosine and L2 norm (<1e-6).
    """
    ex = E_exact.detach().double().cpu()
    ap = M_nat.detach().double().cpu()
    U = U_sub.detach().double().cpu()
    d, k = U.shape
    e_hat = F.normalize(ex, dim=-1)
    ap_hat = F.normalize(ap, dim=-1)
    cos_t = (ap_hat * e_hat).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    r_hat = F.normalize(ap_hat - cos_t * e_hat, dim=-1)

    coeffs = r_hat @ U
    r_par = coeffs @ U.T
    r_perp = r_hat - r_par

    V_tgt = make_random_orthonormal_basis(d, k, seed=seed, avoid_U=U_sub).double()
    r_new = r_perp + coeffs @ V_tgt.T
    return assemble_matched_cosine(E_exact, r_new.float(), target_cos)


def build_indep_random_matrix(
    E_exact: torch.Tensor,
    U_sub: torch.Tensor,
    target_cos: float,
    inside_U: bool,
    seed: int,
) -> Tuple[torch.Tensor, Dict]:
    """
    Draw independent per-token random residuals strictly INSIDE U_sub (inside_U=True)
    or strictly OUTSIDE U_sub (inside_U=False), then match exact per-token norm & target_cos.
    """
    n, d = E_exact.shape
    U = U_sub.detach().double().cpu()
    k = U.shape[1]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if inside_U:
        g = torch.randn((n, k), generator=gen, dtype=torch.float64)
        dr = g @ U.T
    else:
        g = torch.randn((n, d), generator=gen, dtype=torch.float64)
        dr = g - (g @ U) @ U.T
    return assemble_matched_cosine(E_exact, dr.float(), target_cos)


def build_rank_k_in_U_matrix(
    E_exact: torch.Tensor,
    M_nat: torch.Tensor,
    U_sub: torch.Tensor,
    target_cos: float,
    proj_rank: int = 10,
) -> Tuple[torch.Tensor, Dict]:
    """Project natural U_sub residuals onto their top-proj_rank singular subspace strictly inside U_sub."""
    ex = F.normalize(E_exact.detach().double().cpu(), dim=-1)
    ap = F.normalize(M_nat.detach().double().cpu(), dim=-1)
    U = U_sub.detach().double().cpu()
    r_hat = F.normalize(ap - (ap * ex).sum(dim=-1, keepdim=True) * ex, dim=-1)
    coeffs = r_hat @ U  # [n, k]
    _, _, Vh = torch.linalg.svd(coeffs, full_matrices=False)
    V_top = Vh[: min(proj_rank, Vh.shape[0]), :]  # [r, k]
    c_low = (coeffs @ V_top.T) @ V_top
    dr = c_low @ U.T
    return assemble_matched_cosine(E_exact, dr.float(), target_cos)


def build_kmeans_collided_in_U_matrix(
    E_exact: torch.Tensor,
    M_nat: torch.Tensor,
    U_sub: torch.Tensor,
    target_cos: float,
    n_clusters: int = 10,
    seed: int = 2027,
) -> Tuple[torch.Tensor, Dict]:
    """
    Collapse word residuals inside U_sub onto n_clusters shared centroids (100% collision rate,
    effective rank <= n_clusters, E_const ~ 98%), matching numbers' exact collision geometry.
    """
    ex = F.normalize(E_exact.detach().double().cpu(), dim=-1)
    ap = F.normalize(M_nat.detach().double().cpu(), dim=-1)
    U = U_sub.detach().double().cpu()
    r_hat = F.normalize(ap - (ap * ex).sum(dim=-1, keepdim=True) * ex, dim=-1)
    coeffs = F.normalize(r_hat @ U, dim=-1).numpy()

    rng = np.random.default_rng(seed)
    cent_idx = rng.choice(len(coeffs), size=n_clusters, replace=False)
    centers = coeffs[cent_idx].copy()
    for _ in range(30):
        sims = coeffs @ centers.T
        labels = sims.argmax(axis=1)
        for ci in range(n_clusters):
            pts = coeffs[labels == ci]
            if len(pts) > 0:
                c_vec = pts.mean(axis=0)
                nrm = np.linalg.norm(c_vec)
                if nrm > 1e-8:
                    centers[ci] = c_vec / nrm
    c_coll = torch.tensor(centers[labels], dtype=torch.float64)
    dr = c_coll @ U.T
    return assemble_matched_cosine(E_exact, dr.float(), target_cos)


def build_shuffled_in_U_matrix(
    E_exact: torch.Tensor,
    M_nat: torch.Tensor,
    U_sub: torch.Tensor,
    target_cos: float,
    seed: int,
) -> Tuple[torch.Tensor, Dict]:
    """
    Permute each token's U_sub constituent residual to a different random token's residual.
    Preserves exact U_sub membership, effective rank, E_const, and Layer-0 gain while
    destroying semantic constituent identity.
    """
    ex = F.normalize(E_exact.detach().double().cpu(), dim=-1)
    ap = F.normalize(M_nat.detach().double().cpu(), dim=-1)
    U = U_sub.detach().double().cpu()
    r_hat = F.normalize(ap - (ap * ex).sum(dim=-1, keepdim=True) * ex, dim=-1)
    r_par = (r_hat @ U) @ U.T

    rng = np.random.default_rng(seed)
    n = E_exact.shape[0]
    perm = rng.permutation(n)
    # Guarantee strict derangement (no fixed points)
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    dr = r_par[torch.tensor(perm, dtype=torch.long)]
    return assemble_matched_cosine(E_exact, dr.float(), target_cos)


@torch.no_grad()
def eval_gsm8k_feedback(
    mod,
    enc_prompts: List[List[int]],
    golds: List[str],
    decode_fn: Callable[[List[int]], str],
    eos_ids: List[int],
    pad_id: int,
    device: torch.device,
    E_orig_dev: torch.Tensor,
    max_new_tokens: int = 320,
    bs: int = 125,
    step_hook_state: Optional[Dict] = None,
) -> Dict:
    """
    Feedback-only greedy GSM8K evaluator (exact parity with cosine_phase_transition.py).
    Prompts are prefilled using E_orig_dev; emitted feedback tokens use mod's live E_in.
    Optional step_hook_state enables exact C2 Layer-0 / Layer-15 causal hooks at emitted
    target token positions ONLY during decoding (prompts untouched).
    """
    eos_set = set(eos_ids)
    all_texts: List[str] = []
    E_live = mod.get_input_embeddings().weight

    for s0 in range(0, len(enc_prompts), bs):
        ch = enc_prompts[s0 : s0 + bs]
        B = len(ch)
        ml = max(len(x) for x in ch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(ch):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1

        if step_hook_state is not None:
            step_hook_state["active"] = False
        out = mod(inputs_embeds=E_orig_dev[inp], attention_mask=msk, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1)
        del out

        gens: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        cur_msk = msk

        for _ in range(max_new_tokens):
            stoks = nxt.tolist()
            all_d = True
            for bi in range(B):
                if not done[bi]:
                    t = stoks[bi]
                    gens[bi].append(t)
                    if t in eos_set:
                        done[bi] = True
                    else:
                        all_d = False
            if all_d:
                break
            cur_msk = torch.cat([cur_msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)

            if step_hook_state is not None:
                hit_mask = torch.tensor(
                    [(not done[bi]) and (stoks[bi] in step_hook_state["tgt_set"]) for bi in range(B)],
                    dtype=torch.bool,
                    device=device,
                )
                step_hook_state["active"] = bool(hit_mask.any().item())
                step_hook_state["hit_mask"] = hit_mask
                step_hook_state["nxt"] = nxt
                step_hook_state["cur_msk"] = cur_msk
                step_hook_state["past_pre_step"] = past
                # If exact clean hidden reference is needed at target layer, compute cleanly
                # BEFORE mutating past_key_values by running a lightweight no-cache forward on E_orig!
                if step_hook_state["active"] and step_hook_state.get("need_clean_ref", False):
                    ref_layer = step_hook_state["target_layer_idx"]
                    hit_idx = hit_mask.nonzero(as_tuple=True)[0]
                    sub_past = _slice_dynamic_cache(past, hit_idx, max_layers=ref_layer + 1)
                    sub_msk = cur_msk[hit_idx]
                    sub_emb_clean = E_orig_dev[nxt[hit_idx]].unsqueeze(1)
                    step_hook_state["active"] = False  # disable hook during clean reference pass
                    ref_h = _forward_up_to_layer(mod, sub_emb_clean, sub_msk, sub_past, ref_layer)
                    step_hook_state["clean_ref_h"] = ref_h  # [n_hit, 1, d]
                    step_hook_state["clean_ref_h0"] = sub_emb_clean  # [n_hit, 1, d]
                    step_hook_state["hit_idx"] = hit_idx
                    step_hook_state["active"] = True
                    del sub_past

            out = mod(inputs_embeds=E_live[nxt].unsqueeze(1), attention_mask=cur_msk, past_key_values=past, use_cache=True)
            if step_hook_state is not None:
                step_hook_state["active"] = False
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1)
            del out
        del past

        for bi in range(B):
            g_ids = gens[bi]
            while g_ids and g_ids[-1] in eos_set:
                g_ids = g_ids[:-1]
            all_texts.append(decode_fn(g_ids))

    return score_gsm8k_texts(all_texts, golds)


def _slice_dynamic_cache(past: DynamicCache, batch_idx: torch.Tensor, max_layers: int) -> DynamicCache:
    """Create a read-only sliced DynamicCache copy for batch_idx across layers [0..max_layers-1]."""
    new_cache = DynamicCache()
    if hasattr(past, "layers") and len(past.layers) > 0:
        for li in range(min(max_layers, len(past.layers))):
            k = past.layers[li].keys[batch_idx].clone()
            v = past.layers[li].values[batch_idx].clone()
            new_cache.update(k, v, li)
    else:
        for li in range(min(max_layers, len(past))):
            k, v = past[li]
            new_cache.update(k[batch_idx].clone(), v[batch_idx].clone(), li)
    return new_cache


@torch.no_grad()
def _forward_up_to_layer(
    mod,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    past: DynamicCache,
    target_layer_idx: int,
) -> torch.Tensor:
    """Run mod.model layers [0..target_layer_idx] on 1-token step and return hidden state after target_layer_idx."""
    captured: List[torch.Tensor] = []

    class _EarlyStop(Exception):
        pass

    def _cap(_m, _inp, out_t):
        h = out_t[0] if isinstance(out_t, tuple) else out_t
        captured.append(h.detach())
        raise _EarlyStop()

    hd = mod.model.layers[target_layer_idx].register_forward_hook(_cap)
    try:
        mod(inputs_embeds=inputs_embeds, attention_mask=attention_mask, past_key_values=past, use_cache=True)
    except _EarlyStop:
        pass
    finally:
        hd.remove()
    return captured[0]


@torch.no_grad()
def build_kl_and_depth_cache(
    mod,
    E_orig_dev: torch.Tensor,
    enc_p: List[List[int]],
    tgt_set: Set[int],
    eos_l: List[int],
    pad_id: int,
    device: torch.device,
    n_traces: int = 40,
) -> Dict:
    """
    Generate n_traces native trajectories and cache ref_logp plus multi-layer ref hidden states
    (L0, L1, L4, L_mid, L_last) and Layer-0 Attn/MLP outputs for exact C1 & C2 diagnostics.
    """
    n_layers = len(mod.model.layers)
    probe_layers = sorted(set([1, 2, 5, n_layers // 2, n_layers]))  # hidden_states[1] = after Layer 0
    layer_names = {1: "L0", 2: "L1", 5: "L4", n_layers // 2: f"L{n_layers//2 - 1}", n_layers: f"L{n_layers - 1}"}

    kl_seqs: List[Tuple[List[int], int]] = []
    ch_p = enc_p[:n_traces]
    ml = max(len(x) for x in ch_p)
    inp = torch.full((len(ch_p), ml), pad_id, dtype=torch.long, device=device)
    msk = torch.zeros((len(ch_p), ml), dtype=torch.long, device=device)
    for bi, x in enumerate(ch_p):
        inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
        msk[bi, ml - len(x) :] = 1
    out = mod.generate(
        input_ids=inp,
        attention_mask=msk,
        max_new_tokens=220,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=eos_l,
    )
    for bi, x in enumerate(ch_p):
        gen_ids = out[bi, ml:].tolist()
        trimmed = []
        for g_id in gen_ids:
            trimmed.append(g_id)
            if g_id in eos_l:
                break
        kl_seqs.append(((x + trimmed)[:384], len(x)))
    del inp, msk, out

    batches, ref_logp_list, ref_hs_list = [], [], []
    tgt_kl_masks, tgt_pos_masks, fb_pos_masks = [], [], []

    for s0 in range(0, len(kl_seqs), 10):
        ch = kl_seqs[s0 : s0 + 10]
        ml_b = max(len(x) for x, _ in ch)
        inp_b = torch.full((len(ch), ml_b), pad_id, dtype=torch.long, device=device)
        msk_b = torch.zeros((len(ch), ml_b), dtype=torch.long, device=device)
        tm_kl = torch.zeros((len(ch), ml_b - 1), dtype=torch.bool, device=device)
        tm_pos = torch.zeros((len(ch), ml_b), dtype=torch.bool, device=device)
        fb_b = torch.zeros((len(ch), ml_b), dtype=torch.bool, device=device)
        for bi, (x, plen) in enumerate(ch):
            inp_b[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            msk_b[bi, : len(x)] = 1
            fb_b[bi, plen : len(x)] = True
            for pos in range(plen, len(x)):
                if x[pos] in tgt_set:
                    tm_pos[bi, pos] = True
                    if pos < len(x) - 1:
                        tm_kl[bi, pos] = True

        op = mod(inputs_embeds=E_orig_dev[inp_b], attention_mask=msk_b, output_hidden_states=True, use_cache=False)
        rl = op.logits[:, :-1, :].float()
        ref_logp_list.append(F.log_softmax(rl, dim=-1).cpu())
        ref_hs_list.append({ly: op.hidden_states[ly].detach().float().cpu() for ly in probe_layers})
        del op, rl
        batches.append((inp_b, msk_b))
        tgt_kl_masks.append(tm_kl)
        tgt_pos_masks.append(tm_pos)
        fb_pos_masks.append(fb_b)

    return {
        "n_layers": n_layers,
        "probe_layers": probe_layers,
        "layer_names": layer_names,
        "batches": batches,
        "ref_logp_list": ref_logp_list,
        "ref_hs_list": ref_hs_list,
        "tgt_kl_masks": tgt_kl_masks,
        "tgt_pos_masks": tgt_pos_masks,
        "fb_pos_masks": fb_pos_masks,
        "total_kl_positions": int(sum(int(m.sum().item()) for m in tgt_kl_masks)),
        "total_l0_positions": int(sum(int(m.sum().item()) for m in tgt_pos_masks)),
    }


@torch.no_grad()
def eval_kl_and_depth(
    mod,
    E_orig_dev: torch.Tensor,
    cache: Dict,
    tf_hook_fn: Optional[Callable] = None,
    tf_hook_layer: Optional[int] = None,
    tf_pre_hook_fn: Optional[Callable] = None,
) -> Dict:
    """Measure target-position next-token KL, L0 Gain, and multi-layer relative L2 drift."""
    E_live = mod.get_input_embeddings().weight
    probe_layers = cache["probe_layers"]
    layer_names = cache["layer_names"]
    kl_sum, kl_cnt = 0.0, 0
    l0_ratios: List[float] = []
    l_rel: Dict[int, List[float]] = {ly: [] for ly in probe_layers}

    for (inp_b, msk_b), rlp_c, rhs_c, tm_kl, tm_pos, fb_b in zip(
        cache["batches"],
        cache["ref_logp_list"],
        cache["ref_hs_list"],
        cache["tgt_kl_masks"],
        cache["tgt_pos_masks"],
        cache["fb_pos_masks"],
    ):
        if int(tm_pos.sum().item()) == 0:
            continue
        emb = torch.where(fb_b.unsqueeze(-1), E_live[inp_b], E_orig_dev[inp_b])
        emb_orig = E_orig_dev[inp_b]

        hd = None
        hd_pre = None
        if tf_hook_layer is not None and (tf_hook_fn is not None or tf_pre_hook_fn is not None):
            ctx = {
                "tm_pos": tm_pos,
                "emb": emb,
                "emb_orig": emb_orig,
                "ref_h_layer": rhs_c[tf_hook_layer + 1].to(emb.device),
                "skip_delta": None,
            }
            if tf_pre_hook_fn is not None:
                hd_pre = mod.model.layers[tf_hook_layer].register_forward_pre_hook(
                    lambda m, args, kwargs: tf_pre_hook_fn(m, args, kwargs, ctx),
                    with_kwargs=True,
                )
            if tf_hook_fn is not None:
                hd = mod.model.layers[tf_hook_layer].register_forward_hook(
                    lambda m, inp, out_t: tf_hook_fn(m, inp, out_t, ctx)
                )
        try:
            op = mod(inputs_embeds=emb, attention_mask=msk_b, output_hidden_states=True, use_cache=False)
        finally:
            if hd_pre is not None:
                hd_pre.remove()
            if hd is not None:
                hd.remove()

        if int(tm_kl.sum().item()) > 0:
            rlp = rlp_c.to(emb.device)
            lp = F.log_softmax(op.logits[:, :-1, :].float(), dim=-1)
            kl = (rlp.exp() * (rlp - lp)).sum(dim=-1)
            kl_sum += float(kl[tm_kl].sum().item())
            kl_cnt += int(tm_kl.sum().item())
            del rlp, lp

        dh0 = (emb.float() - emb_orig.float())[tm_pos].norm(dim=-1)
        h1_cur = op.hidden_states[1].float()
        h1_ref = rhs_c[1].to(emb.device)
        dh1 = (h1_cur - h1_ref)[tm_pos].norm(dim=-1)
        valid = dh0 > 1e-6
        if valid.any():
            l0_ratios.extend((dh1[valid] / dh0[valid]).cpu().tolist())

        for ly in probe_layers:
            hc = op.hidden_states[ly].float()[tm_pos]
            hr = rhs_c[ly].to(emb.device)[tm_pos]
            l_rel[ly].extend(((hc - hr).norm(dim=-1) / hr.norm(dim=-1).clamp_min(1e-8)).cpu().tolist())
        del op, emb

    return {
        "tgt_kl": round(kl_sum / max(1, kl_cnt), 5),
        "l0_gain": round(float(np.mean(l0_ratios)), 3) if l0_ratios else 0.0,
        "layer_rel_l2": {layer_names[ly]: round(float(np.mean(l_rel[ly])), 5) for ly in probe_layers},
    }


@torch.no_grad()
def build_targetfree_l0_digit_basis(
    mod,
    tok,
    E_orig_dev: torch.Tensor,
    sd_ids: List[int],
    non_num_sample_ids: List[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    100% TARGET-FREE offline Layer-0 digit response basis:
      - Passes ONLY the 10 single-digit tokens appended to a generic in-context prefix
        through Layer 0 (zero multi-digit targets!), so BOS/context sinks cancel identically
        when centering h1(d) - mean_d h1(d).
      - Combines centered single-digit Layer-0 output responses with centered single-digit
        embeddings U_dig into orthonormal basis V_tf [d, <=18].
      - Computes in-context mu_ref across non-numeric tokens under the same prefix.
    """
    pfx_ids = tok.encode("The value is ", add_special_tokens=True)
    pfx_t = torch.tensor(pfx_ids, dtype=torch.long, device=device)

    # In-context pass through Layer 0 for the 10 single digits ONLY
    inp_d = torch.cat(
        [pfx_t.unsqueeze(0).expand(len(sd_ids), -1), torch.tensor(sd_ids, dtype=torch.long, device=device).unsqueeze(1)],
        dim=1,
    )
    op_d = mod(inputs_embeds=E_orig_dev[inp_d], output_hidden_states=True, use_cache=False)
    h1_dig = op_d.hidden_states[1][:, -1, :].detach().float().cpu()  # [10, d]
    h0_dig = E_orig_dev[sd_ids].detach().float().cpu()  # [10, d]
    del op_d

    # Mean in-context non-numeric Layer-0 output cone (100% target-free)
    h1_bg_list = []
    for s0 in range(0, len(non_num_sample_ids), 64):
        ch = non_num_sample_ids[s0 : s0 + 64]
        inp_b = torch.cat(
            [pfx_t.unsqueeze(0).expand(len(ch), -1), torch.tensor(ch, dtype=torch.long, device=device).unsqueeze(1)],
            dim=1,
        )
        op_b = mod(inputs_embeds=E_orig_dev[inp_b], output_hidden_states=True, use_cache=False)
        h1_bg_list.append(op_b.hidden_states[1][:, -1, :].detach().float().cpu())
        del op_b
    mu_ref = torch.cat(h1_bg_list, dim=0).mean(dim=0)  # [d]

    rows = torch.cat([h1_dig - h1_dig.mean(dim=0, keepdim=True), h0_dig - h0_dig.mean(dim=0, keepdim=True)], dim=0)
    V_tf = build_orthonormal_basis_from_rows(rows, tol=1e-5)  # [d, <=18]
    return V_tf, mu_ref


@torch.no_grad()
def decompose_layer0_attn_vs_mlp(
    mod,
    E_orig_dev: torch.Tensor,
    M_cpu: torch.Tensor,
    tgt_t: torch.Tensor,
    cache: Dict,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict:
    """Measure exact Layer-0 ||dh0||, ||dAttn_0||, ||dMLP_0||, and ||dh1|| on corrupted cos=0.70 numbers."""
    mod.get_input_embeddings().weight.copy_(E_orig_dev)
    mod.get_input_embeddings().weight[tgt_t] = M_cpu.to(device=device, dtype=dtype)
    E_live = mod.get_input_embeddings().weight

    layer0 = mod.model.layers[0]
    dh0_all, dattn_all, dmlp_all, dh1_all = [], [], [], []

    for (inp_b, msk_b), tm_pos, fb_b in zip(cache["batches"], cache["tgt_pos_masks"], cache["fb_pos_masks"]):
        if int(tm_pos.sum().item()) == 0:
            continue
        emb_ref = E_orig_dev[inp_b]
        emb_cur = torch.where(fb_b.unsqueeze(-1), E_live[inp_b], emb_ref)

        def _capture_l0(emb_in):
            box = {}
            h_a = layer0.self_attn.register_forward_hook(
                lambda _m, _i, o: box.__setitem__("attn", (o[0] if isinstance(o, tuple) else o).detach().float())
            )
            h_m = layer0.mlp.register_forward_hook(
                lambda _m, _i, o: box.__setitem__("mlp", (o[0] if isinstance(o, tuple) else o).detach().float())
            )
            h_o = layer0.register_forward_hook(
                lambda _m, _i, o: box.__setitem__("out", (o[0] if isinstance(o, tuple) else o).detach().float())
            )
            try:
                mod(inputs_embeds=emb_in, attention_mask=msk_b, use_cache=False)
            finally:
                h_a.remove()
                h_m.remove()
                h_o.remove()
            return box

        b_ref = _capture_l0(emb_ref)
        b_cur = _capture_l0(emb_cur)
        dh0 = (emb_cur.float() - emb_ref.float())[tm_pos].norm(dim=-1)
        da = (b_cur["attn"] - b_ref["attn"])[tm_pos].norm(dim=-1)
        dm = (b_cur["mlp"] - b_ref["mlp"])[tm_pos].norm(dim=-1)
        dh1 = (b_cur["out"] - b_ref["out"])[tm_pos].norm(dim=-1)
        valid = dh0 > 1e-6
        if valid.any():
            dh0_all.extend(dh0[valid].cpu().tolist())
            dattn_all.extend((da[valid] / dh0[valid]).cpu().tolist())
            dmlp_all.extend((dm[valid] / dh0[valid]).cpu().tolist())
            dh1_all.extend((dh1[valid] / dh0[valid]).cpu().tolist())

    return {
        "mean_dh0_norm": round(float(np.mean(dh0_all)), 4),
        "attn0_gain_ratio": round(float(np.mean(dattn_all)), 3),
        "mlp0_gain_ratio": round(float(np.mean(dmlp_all)), 3),
        "total_l0_gain_ratio": round(float(np.mean(dh1_all)), 3),
    }


@torch.no_grad()
def run_for_model(
    model_tag: str,
    model_path: str,
    gsm_all: List[Dict],
    results: Dict,
    out_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    n_eval: int = 250,
    bs_e: int = 125,
    seeds: List[int] = DEFAULT_SEEDS,
    run_c1: bool = True,
    run_c2: bool = True,
) -> None:
    t0 = time.time()
    print("=" * 84, flush=True)
    print(f"[Oral C1+C2] Model={model_tag} ({model_path}) | n={n_eval}, bs={bs_e}, seeds={seeds}", flush=True)
    print("=" * 84, flush=True)

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    mod = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device).eval()
    mod.requires_grad_(False)
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_base_cpu = mod.get_input_embeddings().weight.detach().float().cpu().clone()
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
    d_dim = E_base_cpu.shape[1]

    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:n_eval]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:n_eval]]
    enc_p = [tok.encode(p, add_special_tokens=True) for p in p_gsm]
    dec_fn = lambda ids: tok.decode(ids, skip_special_tokens=True)

    mres = results.setdefault(model_tag, {"model_path": model_path, "n_eval": n_eval, "seeds": seeds})

    # Exact baseline check
    if "exact_baseline" not in mres:
        mod.get_input_embeddings().weight.copy_(E_orig_dev)
        ev0 = eval_gsm8k_feedback(mod, enc_p, g_gsm, dec_fn, eos_l, pad_id, device, E_orig_dev, max_new_tokens=320, bs=bs_e)
        mres["exact_baseline"] = ev0
        save_json_atomic(out_path, results)
        print(f"  [Exact Baseline] GSM8K={ev0['acc_pct']:.2f}% (Strict {ev0['strict_hash_pct']:.2f}%)", flush=True)

    # Build 1,100 Multi-Digit Numbers + Positional-Weighted Matrix + U_dig
    sd_b = get_single_digit_map(tok, Vb)
    sd_ids = [sd_b[i] for i in range(10)]
    num_ids = [
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    ][:1100]
    num_set = set(num_ids)
    num_surfaces = [decode_piece_surface_fixed(tok, tid) for tid in num_ids]
    E_ex_num = E_base_cpu[num_ids].clone()

    M_fvt_num = torch.empty_like(E_ex_num)
    M_pos_num = torch.empty_like(E_ex_num)
    for ii, s in enumerate(num_surfaces):
        cids = [sd_b[int(ch)] for ch in s if ch.isdigit()]
        vm = E_base_cpu[cids].mean(dim=0)
        M_fvt_num[ii] = F.normalize(vm, dim=-1) * E_ex_num[ii].norm()
        if len(cids) == 3:
            w = torch.tensor([0.65, 0.25, 0.10], dtype=torch.float32).unsqueeze(1)
        elif len(cids) == 2:
            w = torch.tensor([0.72, 0.28], dtype=torch.float32).unsqueeze(1)
        else:
            w = torch.ones((len(cids), 1), dtype=torch.float32) / max(1, len(cids))
        vp = (E_base_cpu[cids] * w).sum(dim=0)
        M_pos_num[ii] = F.normalize(vp, dim=-1) * E_ex_num[ii].norm()

    U_dig = build_orthonormal_basis_from_rows(E_base_cpu[sd_ids])
    num_t = torch.tensor(num_ids, dtype=torch.long, device=device)

    # Build 1,100 English Lexical Words from disjoint GSM8K [250:550] + U_lex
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
    lex_surfaces = [decode_piece_surface_fixed(tok, tid) for tid in lex_ids]
    char_to_id: Dict[str, int] = {}
    for code in range(32, 127):
        ec = tok.encode(chr(code), add_special_tokens=False)
        if ec:
            char_to_id[chr(code)] = ec[0]
    E_ex_lex = E_base_cpu[lex_ids].clone()
    M_fvt_lex = torch.empty_like(E_ex_lex)
    const_used: Set[int] = set()
    for ii, s in enumerate(lex_surfaces):
        cids = [char_to_id[ch] for ch in s if ch in char_to_id]
        const_used.update(cids)
        vm = E_base_cpu[cids].mean(dim=0) if cids else E_ex_lex[ii]
        M_fvt_lex[ii] = F.normalize(vm, dim=-1) * E_ex_lex[ii].norm()
    U_lex = build_orthonormal_basis_from_rows(E_base_cpu[sorted(const_used)])
    lex_t = torch.tensor(lex_ids, dtype=torch.long, device=device)

    n_traces = min(40, n_eval)
    num_cache = build_kl_and_depth_cache(mod, E_orig_dev, enc_p, num_set, eos_l, pad_id, device, n_traces=n_traces)
    print(f"  [Cache Num] kl_pos={num_cache['total_kl_positions']}, l0_pos={num_cache['total_l0_positions']}", flush=True)

    def _eval_mat(tgt_t: torch.Tensor, M_cpu: torch.Tensor, cache: Dict) -> Dict:
        mod.get_input_embeddings().weight.copy_(E_orig_dev)
        mod.get_input_embeddings().weight[tgt_t] = M_cpu.to(device=device, dtype=dtype)
        ev = eval_gsm8k_feedback(mod, enc_p, g_gsm, dec_fn, eos_l, pad_id, device, E_orig_dev, max_new_tokens=320, bs=bs_e)
        kd = eval_kl_and_depth(mod, E_orig_dev, cache)
        return {**ev, **kd}

    def _agg_seeds(runs: List[Dict], base_hits: Optional[List[int]] = None) -> Dict:
        accs = [r["acc_pct"] for r in runs]
        kls = [r["tgt_kl"] for r in runs]
        l0s = [r["l0_gain"] for r in runs]
        out = {
            "acc_mean": round(float(np.mean(accs)), 2),
            "acc_sd": round(float(np.std(accs, ddof=1)), 2) if len(accs) > 1 else 0.0,
            "acc_per_seed": accs,
            "tgt_kl_mean": round(float(np.mean(kls)), 5),
            "l0_gain_mean": round(float(np.mean(l0s)), 3),
            "layer_rel_l2_mean": {
                k: round(float(np.mean([r["layer_rel_l2"][k] for r in runs])), 5)
                for k in runs[0]["layer_rel_l2"]
            },
            "hits_seed0": runs[0]["hits"],
        }
        if base_hits is not None:
            out["vs_base_seed0"] = paired_stats(runs[0]["hits"], base_hits)
        return out

    # =========================================================================
    # C1: ORTHOGONAL COLLISION vs. SUBSPACE DECOUPLING
    # =========================================================================
    if run_c1:
        c1 = mres.setdefault("c1_collision_decoupling", {})

        # C1-A: Numbers 2x2 at cos=0.70 (and cos=0.25 on Llama-3.1)
        num_cos_list = [0.70, 0.25] if "llama" in model_tag.lower() else [0.70]
        c1a = c1.setdefault("numbers_2x2", {})
        for tc in num_cos_list:
            ck = f"cos_{tc:.2f}"
            lvl = c1a.setdefault(ck, {})
            if lvl.get("_done"):
                continue
            print(f"\n--- [C1-A Numbers 2x2 | {model_tag} | {ck}] ---", flush=True)

            M_raw, a_raw = assemble_matched_cosine(E_ex_num, M_fvt_num, tc)
            M_pos, a_pos = assemble_matched_cosine(E_ex_num, M_pos_num, tc)

            r_raw = _eval_mat(num_t, M_raw, num_cache)
            g_raw = residual_geometry_audit(E_ex_num, M_raw, U_dig, num_surfaces, True)
            lvl["in_Udig_collided_raw"] = {"audit": a_raw, "geom": g_raw, **_agg_seeds([r_raw])}
            print(f"  [In-Udig | Collided Raw]   Acc={r_raw['acc_pct']:.2f}% | KL={r_raw['tgt_kl']:.4f} | L0={r_raw['l0_gain']:.2f}x | ana_r={g_raw.get('res_3d_anagram_cos')} | E_c={g_raw['E_U_const']:.3f}", flush=True)

            r_pos = _eval_mat(num_t, M_pos, num_cache)
            g_pos = residual_geometry_audit(E_ex_num, M_pos, U_dig, num_surfaces, True)
            lvl["in_Udig_pos_weighted"] = {"audit": a_pos, "geom": g_pos, **_agg_seeds([r_pos], r_raw["hits"])}
            print(f"  [In-Udig | Pos-Weighted]   Acc={r_pos['acc_pct']:.2f}% | KL={r_pos['tgt_kl']:.4f} | L0={r_pos['l0_gain']:.2f}x | ana_r={g_pos.get('res_3d_anagram_cos')} | E_c={g_pos['E_U_const']:.3f}", flush=True)

            runs_rin, runs_sout, runs_rout = [], [], []
            g_rin = g_sout = g_rout = None
            a_rin = a_sout = a_rout = None
            for sd in seeds:
                M_rin, a_rin = build_indep_random_matrix(E_ex_num, U_dig, tc, inside_U=True, seed=sd)
                if g_rin is None:
                    g_rin = residual_geometry_audit(E_ex_num, M_rin, U_dig, num_surfaces, True)
                runs_rin.append(_eval_mat(num_t, M_rin, num_cache))

                M_sout, a_sout = build_remove_U_matrix(E_ex_num, M_raw, U_dig, tc, seed=sd)
                if g_sout is None:
                    g_sout = residual_geometry_audit(E_ex_num, M_sout, U_dig, num_surfaces, True)
                runs_sout.append(_eval_mat(num_t, M_sout, num_cache))

                M_rout, a_rout = build_indep_random_matrix(E_ex_num, U_dig, tc, inside_U=False, seed=sd)
                if g_rout is None:
                    g_rout = residual_geometry_audit(E_ex_num, M_rout, U_dig, num_surfaces, True)
                runs_rout.append(_eval_mat(num_t, M_rout, num_cache))

            lvl["in_Udig_zero_coll_rand"] = {"audit": a_rin, "geom": g_rin, **_agg_seeds(runs_rin, r_raw["hits"])}
            lvl["out_Udig_collided_shared"] = {"audit": a_sout, "geom": g_sout, **_agg_seeds(runs_sout, r_raw["hits"])}
            lvl["out_Udig_zero_coll_rand"] = {"audit": a_rout, "geom": g_rout, **_agg_seeds(runs_rout, r_raw["hits"])}
            lvl["_done"] = True
            save_json_atomic(out_path, results)
            print(f"  [In-Udig | Zero-Coll Rand] Acc={lvl['in_Udig_zero_coll_rand']['acc_mean']:.2f}±{lvl['in_Udig_zero_coll_rand']['acc_sd']:.2f}% | KL={lvl['in_Udig_zero_coll_rand']['tgt_kl_mean']:.4f} | L0={lvl['in_Udig_zero_coll_rand']['l0_gain_mean']:.2f}x | ana_r={g_rin.get('res_3d_anagram_cos')} | E_c={g_rin['E_U_const']:.3f}", flush=True)
            print(f"  [Out-Udig| Collided Shared]Acc={lvl['out_Udig_collided_shared']['acc_mean']:.2f}±{lvl['out_Udig_collided_shared']['acc_sd']:.2f}% | KL={lvl['out_Udig_collided_shared']['tgt_kl_mean']:.4f} | L0={lvl['out_Udig_collided_shared']['l0_gain_mean']:.2f}x | ana_r={g_sout.get('res_3d_anagram_cos')} | E_c={g_sout['E_U_const']:.3f}", flush=True)
            print(f"  [Out-Udig| Zero-Coll Rand] Acc={lvl['out_Udig_zero_coll_rand']['acc_mean']:.2f}±{lvl['out_Udig_zero_coll_rand']['acc_sd']:.2f}% | KL={lvl['out_Udig_zero_coll_rand']['tgt_kl_mean']:.4f} | L0={lvl['out_Udig_zero_coll_rand']['l0_gain_mean']:.2f}x | ana_r={g_rout.get('res_3d_anagram_cos')} | E_c={g_rout['E_U_const']:.3f}", flush=True)

        # C1-B: English Words Sign-Flip Decoupling at cos=0.25 & cos=0.40
        lex_cache = build_kl_and_depth_cache(mod, E_orig_dev, enc_p, lex_set, eos_l, pad_id, device, n_traces=n_traces)
        print(f"  [Cache Lex] kl_pos={lex_cache['total_kl_positions']}, l0_pos={lex_cache['total_l0_positions']}", flush=True)
        word_cos_list = [0.25, 0.40] if "llama" in model_tag.lower() else [0.14, 0.40]
        c1b = c1.setdefault("words_sign_flip", {})
        for tc in word_cos_list:
            ck = f"cos_{tc:.2f}"
            lvl = c1b.setdefault(ck, {})
            if lvl.get("_done"):
                continue
            print(f"\n--- [C1-B Words Sign-Flip | {model_tag} | {ck}] ---", flush=True)

            M_nat, a_nat = assemble_matched_cosine(E_ex_lex, M_fvt_lex, tc)
            M_r10, a_r10 = build_rank_k_in_U_matrix(E_ex_lex, M_nat, U_lex, tc, proj_rank=10)
            M_c10, a_c10 = build_kmeans_collided_in_U_matrix(E_ex_lex, M_nat, U_lex, tc, n_clusters=10, seed=2027)

            r_nat = _eval_mat(lex_t, M_nat, lex_cache)
            g_nat = residual_geometry_audit(E_ex_lex, M_nat, U_lex, lex_surfaces, False)
            lvl["natural_in_Uc"] = {"audit": a_nat, "geom": g_nat, **_agg_seeds([r_nat])}
            print(f"  [Words | Natural in Uc]    Acc={r_nat['acc_pct']:.2f}% | KL={r_nat['tgt_kl']:.4f} | L0={r_nat['l0_gain']:.2f}x | rnk={g_nat['res_eff_rank']} | dup={g_nat['res_frac_dup_gt_099']}% | E_c={g_nat['E_U_const']:.3f}", flush=True)

            r_r10 = _eval_mat(lex_t, M_r10, lex_cache)
            g_r10 = residual_geometry_audit(E_ex_lex, M_r10, U_lex, lex_surfaces, False)
            lvl["rank10_in_Uc"] = {"audit": a_r10, "geom": g_r10, **_agg_seeds([r_r10], r_nat["hits"])}
            print(f"  [Words | Rank-10 in Uc]    Acc={r_r10['acc_pct']:.2f}% | KL={r_r10['tgt_kl']:.4f} | L0={r_r10['l0_gain']:.2f}x | rnk={g_r10['res_eff_rank']} | dup={g_r10['res_frac_dup_gt_099']}% | E_c={g_r10['E_U_const']:.3f}", flush=True)

            r_c10 = _eval_mat(lex_t, M_c10, lex_cache)
            g_c10 = residual_geometry_audit(E_ex_lex, M_c10, U_lex, lex_surfaces, False)
            lvl["collided10_in_Uc"] = {"audit": a_c10, "geom": g_c10, **_agg_seeds([r_c10], r_nat["hits"])}
            print(f"  [Words | Collide-10 in Uc] Acc={r_c10['acc_pct']:.2f}% | KL={r_c10['tgt_kl']:.4f} | L0={r_c10['l0_gain']:.2f}x | rnk={g_c10['res_eff_rank']} | dup={g_c10['res_frac_dup_gt_099']}% | E_c={g_c10['E_U_const']:.3f}", flush=True)

            runs_shuf, runs_rem = [], []
            g_shuf = g_rem = None
            a_shuf = a_rem = None
            for sd in seeds:
                M_sh, a_shuf = build_shuffled_in_U_matrix(E_ex_lex, M_nat, U_lex, tc, seed=sd)
                if g_shuf is None:
                    g_shuf = residual_geometry_audit(E_ex_lex, M_sh, U_lex, lex_surfaces, False)
                runs_shuf.append(_eval_mat(lex_t, M_sh, lex_cache))

                M_rm, a_rem = build_remove_U_matrix(E_ex_lex, M_nat, U_lex, tc, seed=sd)
                if g_rem is None:
                    g_rem = residual_geometry_audit(E_ex_lex, M_rm, U_lex, lex_surfaces, False)
                runs_rem.append(_eval_mat(lex_t, M_rm, lex_cache))

            lvl["shuffled_in_Uc"] = {"audit": a_shuf, "geom": g_shuf, **_agg_seeds(runs_shuf, r_nat["hits"])}
            lvl["remove_Uc"] = {"audit": a_rem, "geom": g_rem, **_agg_seeds(runs_rem, r_nat["hits"])}
            # Direct contrast: remove_Uc vs collided10_in_Uc and vs shuffled_in_Uc
            lvl["remove_vs_collided10_seed0"] = paired_stats(runs_rem[0]["hits"], r_c10["hits"])
            lvl["remove_vs_shuffled_seed0"] = paired_stats(runs_rem[0]["hits"], runs_shuf[0]["hits"])
            lvl["_done"] = True
            save_json_atomic(out_path, results)
            print(f"  [Words | Shuffled in Uc]   Acc={lvl['shuffled_in_Uc']['acc_mean']:.2f}±{lvl['shuffled_in_Uc']['acc_sd']:.2f}% | KL={lvl['shuffled_in_Uc']['tgt_kl_mean']:.4f} | L0={lvl['shuffled_in_Uc']['l0_gain_mean']:.2f}x | rnk={g_shuf['res_eff_rank']} | E_c={g_shuf['E_U_const']:.3f}", flush=True)
            print(f"  [Words | Remove Uc]        Acc={lvl['remove_Uc']['acc_mean']:.2f}±{lvl['remove_Uc']['acc_sd']:.2f}% | KL={lvl['remove_Uc']['tgt_kl_mean']:.4f} | L0={lvl['remove_Uc']['l0_gain_mean']:.2f}x | rnk={g_rem['res_eff_rank']} | E_c={g_rem['E_U_const']:.3f}", flush=True)

        del lex_cache
        clear_mem()

    # =========================================================================
    # C2: DIRECT LAYER-0 ACTIVATION-LEVEL CAUSAL MEDIATION
    # =========================================================================
    if run_c2:
        c2 = mres.setdefault("c2_layer0_mediation", {})
        if not c2.get("_done"):
            print(f"\n--- [C2 Direct Layer-0 Causal Mediation | {model_tag} | cos=0.70] ---", flush=True)
            M_c70, a_c70 = assemble_matched_cosine(E_ex_num, M_fvt_num, 0.70)
            c2["blend_audit"] = a_c70

            # 1) Component decomposition: Attn_0 vs MLP_0 gain
            decomp = decompose_layer0_attn_vs_mlp(mod, E_orig_dev, M_c70, num_t, num_cache, device, dtype)
            c2["l0_component_decomp"] = decomp
            print(f"  [L0 Decomp] dh0={decomp['mean_dh0_norm']:.4f} | Attn0={decomp['attn0_gain_ratio']:.2f}x | MLP0={decomp['mlp0_gain_ratio']:.2f}x | Total L0={decomp['total_l0_gain_ratio']:.2f}x", flush=True)

            # 2) Target-free 10D single-digit input basis U_dig (for Layer-0 block pre-hook)
            U_dig_dev = U_dig.to(device=device, dtype=torch.float32)
            k_tf = int(U_dig.shape[1])
            c2["targetfree_basis_rank"] = k_tf
            print(f"  [Target-Free L0 Pre-Hook Basis] U_dig rank k={k_tf} (10 single digits ONLY, zero targets)", flush=True)

            # Install corrupted cos=0.70 numeric embeddings (NEVER modified during C2!)
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            mod.get_input_embeddings().weight[num_t] = M_c70.to(device=device, dtype=dtype)

            # Arm 1: No hook baseline
            r_nohook = _eval_mat(num_t, M_c70, num_cache)
            c2["no_hook_raw"] = _agg_seeds([r_nohook])
            print(f"  [C2 No-Hook Raw]           Acc={r_nohook['acc_pct']:.2f}% | KL={r_nohook['tgt_kl']:.4f} | L_last={r_nohook['layer_rel_l2']}", flush=True)

            def _run_hooked_arm(
                arm_name: str,
                layer_idx: int,
                need_clean_ref: bool,
                make_tf_hook: Optional[Callable],
                make_live_hook: Optional[Callable],
                arm_seeds: List[int],
                make_tf_pre_hook: Optional[Callable] = None,
                make_live_pre_hook: Optional[Callable] = None,
            ) -> Dict:
                runs = []
                for sd in arm_seeds:
                    mod.get_input_embeddings().weight.copy_(E_orig_dev)
                    mod.get_input_embeddings().weight[num_t] = M_c70.to(device=device, dtype=dtype)

                    # Teacher-forced drift & KL under exact hook
                    kd = eval_kl_and_depth(
                        mod,
                        E_orig_dev,
                        num_cache,
                        tf_hook_fn=make_tf_hook(sd) if make_tf_hook is not None else None,
                        tf_hook_layer=layer_idx,
                        tf_pre_hook_fn=make_tf_pre_hook(sd) if make_tf_pre_hook is not None else None,
                    )

                    # Live autoregressive GSM8K under exact hook
                    state = {
                        "active": False,
                        "tgt_set": num_set,
                        "need_clean_ref": need_clean_ref,
                        "target_layer_idx": layer_idx,
                        "skip_delta": None,
                    }
                    hd_pre = (
                        mod.model.layers[layer_idx].register_forward_pre_hook(
                            make_live_pre_hook(sd, state), with_kwargs=True
                        )
                        if make_live_pre_hook is not None
                        else None
                    )
                    hd = (
                        mod.model.layers[layer_idx].register_forward_hook(make_live_hook(sd, state))
                        if make_live_hook is not None
                        else None
                    )
                    try:
                        ev = eval_gsm8k_feedback(
                            mod, enc_p, g_gsm, dec_fn, eos_l, pad_id, device, E_orig_dev,
                            max_new_tokens=320, bs=bs_e, step_hook_state=state,
                        )
                    finally:
                        if hd_pre is not None:
                            hd_pre.remove()
                        if hd is not None:
                            hd.remove()
                    runs.append({**ev, **kd})
                agg = _agg_seeds(runs, r_nohook["hits"])
                print(
                    f"  [C2 {arm_name:22s}] Acc={agg['acc_mean']:.2f}±{agg['acc_sd']:.2f}% | "
                    f"KL={agg['tgt_kl_mean']:.4f} | L_last={agg['layer_rel_l2_mean']} | "
                    f"p={agg['vs_base_seed0']['exact_p']:.2e}",
                    flush=True,
                )
                return agg

            def _proj_orth_norm_preserve(x_sel: torch.Tensor, U_dev: torch.Tensor) -> torch.Tensor:
                orig_n = x_sel.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                xp = x_sel - (x_sel @ U_dev) @ U_dev.T
                return xp * (orig_n / xp.norm(dim=-1, keepdim=True).clamp_min(1e-8))

            # Arm 2: 100% Target-Free Layer-0 Block Pre-Hook (shields f_L0 from U_dig, keeps 100% raw skip h0!)
            def _mk_tf_pre_block(U_fn):
                def _pre_factory(sd):
                    U_dev = U_fn(sd)
                    def _pre(_m, args, kwargs, ctx):
                        tm = ctx["tm_pos"]
                        if not tm.any():
                            ctx["skip_delta"] = None
                            return args, kwargs
                        if len(args) > 0:
                            h0 = args[0].clone()
                            orig = h0[tm].float()
                            proj = _proj_orth_norm_preserve(orig, U_dev)
                            ctx["skip_delta"] = orig - proj
                            h0[tm] = proj.to(h0.dtype)
                            return (h0,) + args[1:], kwargs
                        h0 = kwargs["hidden_states"].clone()
                        orig = h0[tm].float()
                        proj = _proj_orth_norm_preserve(orig, U_dev)
                        ctx["skip_delta"] = orig - proj
                        h0[tm] = proj.to(h0.dtype)
                        kw2 = dict(kwargs)
                        kw2["hidden_states"] = h0
                        return args, kw2
                    return _pre

                def _post_factory(_sd):
                    def _post(_m, _inp, out_t, ctx):
                        if ctx.get("skip_delta") is None:
                            return out_t
                        tm = ctx["tm_pos"]
                        h = out_t[0] if isinstance(out_t, tuple) else out_t
                        h2 = h.clone()
                        h2[tm] = (h[tm].float() + ctx["skip_delta"]).to(h.dtype)
                        return (h2,) + out_t[1:] if isinstance(out_t, tuple) else h2
                    return _post
                return _pre_factory, _post_factory

            def _mk_live_pre_block(U_fn):
                def _pre_factory(sd, state):
                    U_dev = U_fn(sd)
                    def _pre(_m, args, kwargs):
                        if not state.get("active", False):
                            state["skip_delta"] = None
                            return args, kwargs
                        hm = state["hit_mask"]
                        if len(args) > 0:
                            h0 = args[0].clone()
                            orig = h0[hm, 0, :].float()
                            proj = _proj_orth_norm_preserve(orig, U_dev)
                            state["skip_delta"] = orig - proj
                            h0[hm, 0, :] = proj.to(h0.dtype)
                            return (h0,) + args[1:], kwargs
                        h0 = kwargs["hidden_states"].clone()
                        orig = h0[hm, 0, :].float()
                        proj = _proj_orth_norm_preserve(orig, U_dev)
                        state["skip_delta"] = orig - proj
                        h0[hm, 0, :] = proj.to(h0.dtype)
                        kw2 = dict(kwargs)
                        kw2["hidden_states"] = h0
                        return args, kw2
                    return _pre

                def _post_factory(_sd, state):
                    def _post(_m, _inp, out_t):
                        if not state.get("active", False) or state.get("skip_delta") is None:
                            return out_t
                        hm = state["hit_mask"]
                        h = out_t[0] if isinstance(out_t, tuple) else out_t
                        h2 = h.clone()
                        h2[hm, 0, :] = (h[hm, 0, :].float() + state["skip_delta"]).to(h.dtype)
                        return (h2,) + out_t[1:] if isinstance(out_t, tuple) else h2
                    return _post
                return _pre_factory, _post_factory

            tf_pre_u, tf_post_u = _mk_tf_pre_block(lambda _sd: U_dig_dev)
            lv_pre_u, lv_post_u = _mk_live_pre_block(lambda _sd: U_dig_dev)
            c2["L0_targetfree_proj"] = _run_hooked_arm(
                "L0_targetfree_Udig_pre", 0, False, tf_post_u, lv_post_u, [2027],
                make_tf_pre_hook=tf_pre_u, make_live_pre_hook=lv_pre_u,
            )

            # Arm 3: Matched-dim Random-10 Subspace Pre-Hook Control at Layer 0 (3 seeds)
            tf_pre_r, tf_post_r = _mk_tf_pre_block(
                lambda sd: make_random_orthonormal_basis(d_dim, k_tf, seed=sd).to(device=device, dtype=torch.float32)
            )
            lv_pre_r, lv_post_r = _mk_live_pre_block(
                lambda sd: make_random_orthonormal_basis(d_dim, k_tf, seed=sd).to(device=device, dtype=torch.float32)
            )
            c2["L0_random_proj_ctrl"] = _run_hooked_arm(
                "L0_random10_pre_ctrl", 0, False, tf_post_r, lv_post_r, seeds,
                make_tf_pre_hook=tf_pre_r, make_live_pre_hook=lv_pre_r,
            )

            # Arm 4: L0 Zero-Block-Amp (remove ONLY df_L0, keep 100% raw U_dig skip error dh0!)
            def _mk_tf_zero_amp(_sd):
                def _hook(_m, _inp, out_t, ctx):
                    h = out_t[0] if isinstance(out_t, tuple) else out_t
                    tm = ctx["tm_pos"]
                    if tm.any():
                        h2 = h.clone()
                        dh0 = ctx["emb"][tm].float() - ctx["emb_orig"][tm].float()
                        h2[tm] = (ctx["ref_h_layer"][tm].float() + dh0).to(h.dtype)
                        return (h2,) + out_t[1:] if isinstance(out_t, tuple) else h2
                    return out_t
                return _hook

            def _mk_live_zero_amp(_sd, state):
                def _hook(_m, _inp, out_t):
                    if not state.get("active", False):
                        return out_t
                    h = out_t[0] if isinstance(out_t, tuple) else out_t
                    hi = state["hit_idx"]
                    dh0 = mod.get_input_embeddings().weight[state["nxt"][hi]].float() - state["clean_ref_h0"][:, 0, :].float()
                    h2 = h.clone()
                    h2[hi, 0, :] = (state["clean_ref_h"][:, 0, :].float() + dh0).to(h.dtype)
                    return (h2,) + out_t[1:] if isinstance(out_t, tuple) else h2
                return _hook

            c2["L0_zero_block_amp"] = _run_hooked_arm(
                "L0_zero_block_amp", 0, True, _mk_tf_zero_amp, _mk_live_zero_amp, [2027]
            )

            # Arm 5: L0 Damp Amplification to 1x (scale dh1 down to ||dh0|| keeping exact dh1 direction)
            def _mk_tf_damp(_sd):
                def _hook(_m, _inp, out_t, ctx):
                    h = out_t[0] if isinstance(out_t, tuple) else out_t
                    tm = ctx["tm_pos"]
                    if tm.any():
                        h2 = h.clone()
                        dh0_n = (ctx["emb"][tm].float() - ctx["emb_orig"][tm].float()).norm(dim=-1, keepdim=True)
                        hr = ctx["ref_h_layer"][tm].float()
                        dh1 = h[tm].float() - hr
                        scale = (dh0_n / dh1.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.0)
                        h2[tm] = (hr + scale * dh1).to(h.dtype)
                        return (h2,) + out_t[1:] if isinstance(out_t, tuple) else h2
                    return out_t
                return _hook

            def _mk_live_damp(_sd, state):
                def _hook(_m, _inp, out_t):
                    if not state.get("active", False):
                        return out_t
                    h = out_t[0] if isinstance(out_t, tuple) else out_t
                    hi = state["hit_idx"]
                    dh0_n = (mod.get_input_embeddings().weight[state["nxt"][hi]].float() - state["clean_ref_h0"][:, 0, :].float()).norm(dim=-1, keepdim=True)
                    hr = state["clean_ref_h"][:, 0, :].float()
                    dh1 = h[hi, 0, :].float() - hr
                    scale = (dh0_n / dh1.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.0)
                    h2 = h.clone()
                    h2[hi, 0, :] = (hr + scale * dh1).to(h.dtype)
                    return (h2,) + out_t[1:] if isinstance(out_t, tuple) else h2
                return _hook

            c2["L0_damp_amp_to_1x"] = _run_hooked_arm(
                "L0_damp_amp_to_1x", 0, True, _mk_tf_damp, _mk_live_damp, [2027]
            )

            # Arm 6: L0 Output Matched-Norm Shared Haar Rotation (keeps 100% amplified ||dh1|| norm!)
            def _mk_tf_rot(sd):
                Q_dev = make_haar_orthogonal(d_dim, seed=sd).to(device=device, dtype=torch.float32)
                def _hook(_m, _inp, out_t, ctx):
                    h = out_t[0] if isinstance(out_t, tuple) else out_t
                    tm = ctx["tm_pos"]
                    if tm.any():
                        h2 = h.clone()
                        hr = ctx["ref_h_layer"][tm].float()
                        dh = h[tm].float() - hr
                        h2[tm] = (hr + dh @ Q_dev.T).to(h.dtype)
                        return (h2,) + out_t[1:] if isinstance(out_t, tuple) else h2
                    return out_t
                return _hook

            def _mk_live_rot(sd, state):
                Q_dev = make_haar_orthogonal(d_dim, seed=sd).to(device=device, dtype=torch.float32)
                def _hook(_m, _inp, out_t):
                    if not state.get("active", False):
                        return out_t
                    h = out_t[0] if isinstance(out_t, tuple) else out_t
                    hi = state["hit_idx"]
                    hr = state["clean_ref_h"][:, 0, :].float()
                    dh = h[hi, 0, :].float() - hr
                    h2 = h.clone()
                    h2[hi, 0, :] = (hr + dh @ Q_dev.T).to(h.dtype)
                    return (h2,) + out_t[1:] if isinstance(out_t, tuple) else h2
                return _hook

            c2["L0_rotate_delta_matched"] = _run_hooked_arm(
                "L0_rotate_delta_matched", 0, True, _mk_tf_rot, _mk_live_rot, seeds
            )

            # Arm 7: Mid-layer (Layer 15) Matched-Norm Rotation Control
            mid_ly = num_cache["n_layers"] // 2 - 1  # Layer 15 on 32-layer models
            c2["mid_layer_idx"] = mid_ly
            c2["Lmid_rotate_delta_matched"] = _run_hooked_arm(
                f"L{mid_ly}_rotate_matched", mid_ly, True, _mk_tf_rot, _mk_live_rot, seeds
            )

            c2["tf_vs_rand_seed0"] = paired_stats(c2["L0_targetfree_proj"]["hits_seed0"], c2["L0_random_proj_ctrl"]["hits_seed0"])
            c2["L0rot_vs_Lmidrot_seed0"] = paired_stats(c2["L0_rotate_delta_matched"]["hits_seed0"], c2["Lmid_rotate_delta_matched"]["hits_seed0"])
            c2["_done"] = True
            save_json_atomic(out_path, results)

    mod.get_input_embeddings().weight.copy_(E_orig_dev)
    del mod, tok, num_cache
    clear_mem()
    print(f"[Oral C1+C2] Finished {model_tag} in {(time.time() - t0)/60.0:.1f} min.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm8k-path", type=str, default=os.environ.get("GSM8K_TEST_PATH", "data/benchmarks/gsm8k_test_1319.json"))
    ap.add_argument("--models", type=str, default="llama31,olmo2")
    ap.add_argument("--n-eval", type=int, default=250)
    ap.add_argument("--bs", type=int, default=125)
    ap.add_argument("--seeds", type=str, default="2027,2028,2029")
    ap.add_argument("--only", type=str, choices=["all", "c1", "c2"], default="all")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_eval = 10
        args.bs = 10
        seeds = [2027]
    else:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    out_path = Path(args.out)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    gsm_all = json.loads(Path(args.gsm8k_path).read_text(encoding="utf-8"))

    model_map = {
        "llama31": "meta-llama/Llama-3.1-8B-Instruct",
        "olmo2": "allenai/OLMo-2-1124-7B-Instruct",
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16

    for mk in [x.strip() for x in args.models.split(",") if x.strip()]:
        run_for_model(
            model_tag=mk,
            model_path=model_map[mk],
            gsm_all=gsm_all,
            results=results,
            out_path=out_path,
            device=device,
            dtype=dtype,
            n_eval=args.n_eval,
            bs_e=args.bs,
            seeds=seeds,
            run_c1=(args.only in ("all", "c1")),
            run_c2=(args.only in ("all", "c2")),
        )
    print(f"[DONE] Saved all C1/C2 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
