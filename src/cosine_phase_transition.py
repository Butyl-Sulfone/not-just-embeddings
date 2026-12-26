#!/usr/bin/env python3
"""
Matched-Regime Cosine Phase-Transition Ladder
         & OLMo-2 Exact k=10 Matched-Dimension Random Subspace Control
=================================================================================
Tests the unified Signal-to-Noise Phase-Transition hypothesis ("Amplified Piece
Proxy vs. Damped Orthogonal Silence") under a 100% symmetric single-model protocol:

  Part A (Llama-3.1-8B-Instruct, GSM8K [0:250], bs=125, locked native W_U,
          identical feedback-only swap protocol, 3 seeds: 2027/2028/2029):
    - Two token classes:
        1. Formal (1,100 2-3 digit numbers, U_digit rank k=10)
        2. Natural (1,100 pure English words from disjoint GSM8K [250:550],
                    U_const rank k=46)
    - Five aligned cosine levels holding each token's unit perpendicular piece-mean
      error direction r_hat 100% constant while sweeping exact target signal c:
        ["raw", "0.40", "0.70", "0.85", "0.95"]
    - Four matched conditions per (class, cosine) preserving exact per-token cosine
      and norm (<1e-5):
        natural | remove_U_const | keep_U_const_only | remove_U_rand_k (k=10 / 46)
    - Logs GSM8K accuracy (per-seed + McNemar + 10k bootstrap CI), feedback-aligned
      Target-Position next-token KL over shared V_B, Layer-0 norm amplification
      (L0 Gain), subspace error energy, and pairwise/anagram nearest-neighbor stats.

  Part B (OLMo-2-1124-7B-Instruct, GSM8K [0:250], bs=125, 3 seeds):
    - Exact k=10 matched-dimension random subspace control (remove_U_rand_10 and
      keep_U_only_rand_10) on the exact olmo2_num_b50 50/50 blend, closing
      Table 10C so all 6/6 rows report exact matched-dimension random controls.

Usage:
  python3 cosine_phase_transition.py
  python3 cosine_phase_transition.py --part A
  python3 cosine_phase_transition.py --part B
  python3 cosine_phase_transition.py --cosines raw,0.40,0.70,0.85,0.95
"""
from __future__ import annotations

import argparse
import json
import math
import os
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

from transformers import AutoModelForCausalLM, AutoTokenizer

from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.eval_harness import GSM_PROMPT_FMT, extract_gsm8k_gold, load_full_gsm8k_1319, norm_num
from core.tokenizer_utils import (
    _get_all_base_eos_ids,
    _get_single_digit_map,
    decode_piece_surface_fixed,
    is_pure_english_lexical_word,
)
from cpt_bridge import eval_gsm8k_detailed, residual_energy_in_subspace
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem
from fairness_mediation_and_phi4_cpt import build_targeted_subspace_mediation, make_random_orthonormal_basis
from normcap_dial_and_projdigit import _build_orthonormal_basis_from_rows

OUT_JSON = OUT_DIR / "cosine_phase_transition_results.json"
DEFAULT_SEEDS = [2027, 2028, 2029]
DEFAULT_COSINES = ["raw", "0.40", "0.70", "0.85", "0.95"]


def _save(res: Dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_JSON)


def _paired_bootstrap_ci(
    hits_a: List[int], hits_b: List[int], n_boot: int = 10000, seed: int = 2027
) -> Dict[str, float]:
    a = np.asarray(hits_a, dtype=np.float64)
    b = np.asarray(hits_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_lo_pp": round(float(lo), 2),
        "ci95_hi_pp": round(float(hi), 2),
    }


def build_exact_cosine_blend(
    E_exact: torch.Tensor, M_piece: torch.Tensor, target_cos: float
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Construct M_blend matching exact per-token cosine=target_cos and exact L2 norm
    ||E_exact[t]||_2 along each token's unit orthogonal piece-mean residual r_hat.
    Holding r_hat identical across cosine levels isolates target-signal strength c
    without changing perpendicular error direction.
    """
    ex = E_exact.detach().float().cpu()
    ap = M_piece.detach().float().cpu()
    norms = ex.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    e_hat = ex / norms
    ap_hat = ap / ap.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    raw_cos = (ap_hat * e_hat).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    r_raw = ap_hat - raw_cos * e_hat
    r_norm = r_raw.norm(dim=-1, keepdim=True)
    # Fallback only if M_piece is collinear with E_exact (virtually never happens)
    deg = (r_norm.squeeze(-1) < 1e-8)
    if deg.any():
        gen = torch.Generator(device="cpu").manual_seed(777)
        rand_v = torch.randn_like(r_raw[deg], generator=gen)
        rand_v = rand_v - (rand_v * e_hat[deg]).sum(dim=-1, keepdim=True) * e_hat[deg]
        r_raw[deg] = rand_v
        r_norm = r_raw.norm(dim=-1, keepdim=True)
    r_hat = r_raw / r_norm.clamp_min(1e-12)

    c = float(target_cos)
    s = math.sqrt(max(0.0, 1.0 - c * c))
    v_hat = c * e_hat + s * r_hat
    v_hat = v_hat / v_hat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    M_out = v_hat * norms

    cos_actual = F.cosine_similarity(M_out, ex, dim=-1)
    norm_err = (M_out.norm(dim=-1) - norms.squeeze(-1)).abs().max().item()
    audit = {
        "target_cos": round(c, 4),
        "mean_actual_cos": round(float(cos_actual.mean().item()), 6),
        "max_cos_err": round(float((cos_actual - c).abs().max().item()), 7),
        "max_norm_err": round(float(norm_err), 7),
    }
    return M_out, audit


def compute_collision_geometry_stats(
    M_cpu: torch.Tensor, surfaces: List[str], is_numeric: bool
) -> Dict[str, float]:
    """Measure pairwise nearest-neighbor similarity and (for numbers) anagram cosine."""
    X = F.normalize(M_cpu.detach().float().cpu(), dim=-1)
    sim = X @ X.T
    n = sim.shape[0]
    sim.fill_diagonal_(-2.0)
    nn_cos = sim.max(dim=-1).values
    out: Dict[str, float] = {
        "mean_nn_cos": round(float(nn_cos.mean().item()), 4),
        "p90_nn_cos": round(float(torch.quantile(nn_cos, 0.90).item()), 4),
        "frac_nn_gt_099": round(float((nn_cos > 0.99).float().mean().item() * 100.0), 2),
    }
    if is_numeric:
        groups: Dict[str, List[int]] = {}
        for i, s in enumerate(surfaces):
            if len(s) == 3 and len(set(s)) >= 2:
                key = "".join(sorted(s))
                groups.setdefault(key, []).append(i)
        ana_vals: List[float] = []
        for idxs in groups.values():
            if len(idxs) >= 2:
                for a in range(len(idxs)):
                    for b in range(a + 1, len(idxs)):
                        ana_vals.append(float(sim[idxs[a], idxs[b]].item()))
        if ana_vals:
            out["mean_3d_anagram_cos"] = round(float(np.mean(ana_vals)), 4)
            out["n_3d_anagram_pairs"] = len(ana_vals)
    return out


@torch.no_grad()
def build_kl_and_l0_cache(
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
    Generate n_traces native trajectories and cache:
      - ref_logp over shared base vocabulary V_B (under fixed native W_U)
      - ref_h1 (Layer-0 output hidden states on native inputs) for exact L0 Gain
      - feedback target-position masks (generated tokens only, excluding prompts)
    """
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

    batches = []
    ref_logp_list = []
    ref_h1_list = []
    tgt_kl_masks = []
    tgt_pos_masks = []
    fb_pos_masks = []

    layer0 = mod.model.layers[0]
    for s0 in range(0, len(kl_seqs), 20):
        ch = kl_seqs[s0 : s0 + 20]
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

        h1_box: List[torch.Tensor] = []

        def _hook(_m, _inp, out_t):
            h = out_t[0] if isinstance(out_t, tuple) else out_t
            h1_box.append(h.detach().float().cpu())

        hd = layer0.register_forward_hook(_hook)
        try:
            rl = mod(inputs_embeds=E_orig_dev[inp_b], attention_mask=msk_b, use_cache=False).logits[:, :-1, :].float()
        finally:
            hd.remove()

        ref_logp_list.append(F.log_softmax(rl, dim=-1).cpu())
        ref_h1_list.append(h1_box[0])
        batches.append((inp_b, msk_b))
        tgt_kl_masks.append(tm_kl)
        tgt_pos_masks.append(tm_pos)
        fb_pos_masks.append(fb_b)

    return {
        "batches": batches,
        "ref_logp_list": ref_logp_list,
        "ref_h1_list": ref_h1_list,
        "tgt_kl_masks": tgt_kl_masks,
        "tgt_pos_masks": tgt_pos_masks,
        "fb_pos_masks": fb_pos_masks,
        "total_kl_positions": int(sum(int(m.sum().item()) for m in tgt_kl_masks)),
        "total_l0_positions": int(sum(int(m.sum().item()) for m in tgt_pos_masks)),
    }


@torch.no_grad()
def eval_fb_mat_with_kl_and_l0(
    mod,
    E_orig_dev: torch.Tensor,
    tgt_t: torch.Tensor,
    M_cpu: torch.Tensor,
    enc_p: List[List[int]],
    p_gsm: List[str],
    g_gsm: List[str],
    tok,
    eos_l: List[int],
    pad_id: int,
    device: torch.device,
    dtype: torch.dtype,
    bs_e: int,
    cache: Dict,
    feedback_only: bool = True,
) -> Tuple[float, List[int], float, float]:
    """
    Evaluate GSM8K accuracy, target-position next-token KL (over shared V_B),
    and Layer-0 residual amplification ratio ||dh1|| / ||dh0||.
    """
    mod.get_input_embeddings().weight.copy_(E_orig_dev)
    mod.get_input_embeddings().weight[tgt_t] = M_cpu.to(device=device, dtype=dtype)
    E_live = mod.get_input_embeddings().weight

    ev = eval_gsm8k_detailed(
        mod,
        enc_p,
        p_gsm,
        g_gsm,
        lambda ids: tok.decode(ids, skip_special_tokens=True),
        eos_l,
        pad_id,
        device,
        prompt_embed_table=E_orig_dev if feedback_only else None,
        max_new_tokens=320,
        bs=bs_e,
    )

    kl_sum, kl_cnt = 0.0, 0
    l0_ratios: List[float] = []
    layer0 = mod.model.layers[0]

    for (inp_b, msk_b), rlp_c, rh1_c, tm_kl, tm_pos, fb_b in zip(
        cache["batches"],
        cache["ref_logp_list"],
        cache["ref_h1_list"],
        cache["tgt_kl_masks"],
        cache["tgt_pos_masks"],
        cache["fb_pos_masks"],
    ):
        if int(tm_pos.sum().item()) == 0:
            continue
        emb = torch.where(fb_b.unsqueeze(-1), E_live[inp_b], E_orig_dev[inp_b]) if feedback_only else E_live[inp_b]
        emb_orig = E_orig_dev[inp_b]

        h1_box: List[torch.Tensor] = []

        def _hook(_m, _inp, out_t):
            h = out_t[0] if isinstance(out_t, tuple) else out_t
            h1_box.append(h.detach().float())

        hd = layer0.register_forward_hook(_hook)
        try:
            lg = mod(inputs_embeds=emb, attention_mask=msk_b, use_cache=False).logits[:, :-1, :].float()
        finally:
            hd.remove()

        if int(tm_kl.sum().item()) > 0:
            rlp = rlp_c.to(device)
            lp = F.log_softmax(lg, dim=-1)
            kl = (rlp.exp() * (rlp - lp)).sum(dim=-1)
            kl_sum += float(kl[tm_kl].sum().item())
            kl_cnt += int(tm_kl.sum().item())
            del rlp, lp

        dh0 = (emb.float() - emb_orig.float())[tm_pos].norm(dim=-1)
        dh1 = (h1_box[0] - rh1_c.to(device))[tm_pos].norm(dim=-1)
        valid = dh0 > 1e-6
        if valid.any():
            l0_ratios.extend((dh1[valid] / dh0[valid]).cpu().tolist())
        del emb, lg, h1_box

    mean_kl = round(kl_sum / max(1, kl_cnt), 5)
    mean_l0_gain = round(float(np.mean(l0_ratios)), 3) if l0_ratios else 0.0
    return ev["acc_pct"], ev["hits"], mean_kl, mean_l0_gain


def run_phase_transition(
    results: Dict,
    gsm_all: List[Dict],
    cos_levels: List[str],
    seeds: List[int],
    device: torch.device,
    dtype: torch.dtype,
    bs_e: int = 125,
) -> None:
    t0 = time.time()
    mname = "meta-llama/Llama-3.1-8B-Instruct"
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    print("=" * 82, flush=True)
    print(f"PART A: Matched-Regime Cosine Phase Transition on {mname}", flush=True)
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

    part_a = results.setdefault("phase_transition", {})
    if "exact_baseline_acc_pct" not in part_a:
        ex_ev = eval_gsm8k_detailed(
            mod, enc_p, p_gsm, g_gsm, lambda ids: tok.decode(ids, skip_special_tokens=True),
            eos_l, pad_id, device, max_new_tokens=320, bs=bs_e,
        )
        part_a["model"] = mname
        part_a["protocol"] = "matched_feedback_only_fixed_native_WU"
        part_a["eval_slice"] = "GSM8K [0:250]"
        part_a["bs"] = bs_e
        part_a["seeds"] = seeds
        part_a["exact_baseline_acc_pct"] = ex_ev["acc_pct"]
        part_a["exact_baseline_hits"] = ex_ev["hits"]
        _save(results)
        print(f"  [Exact Baseline] GSM8K [0:250] = {ex_ev['acc_pct']:.1f}%", flush=True)

    # 1) Build 1,100 Formal Multi-Digit Numbers (U_digit, k=10)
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

    # 2) Build 1,100 Natural English Lexical Words from disjoint GSM8K [250:550] (U_const, k=46)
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
        ("llama31_numbers_fb", num_ids, num_set, num_surfaces, E_ex_num, M_fvt_num, U_digit, k_num, True),
        ("llama31_words_fb", lex_ids, lex_set, lex_surfaces, E_ex_lex, M_fvt_lex, U_lex, k_lex, False),
    ]

    for dtag, tgt_ids, tgt_set, surfaces, E_ex, M_fvt, U_const, k_const, is_num in domain_specs:
        print(f"\n--- [Domain: {dtag}] n={len(tgt_ids)}, U_const rank k={k_const} ---", flush=True)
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
                print(f"  [{dtag} | cos={clabel}] Skipping (already done)", flush=True)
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

            # Natural baseline for this cosine level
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
                    f"TgtKL={nat_kl:.4f} | L0Gain={nat_l0:.2f}x | E_Uc={e_const_nat:.3f} | "
                    f"NNcos={coll_stats['mean_nn_cos']:.3f}",
                    flush=True,
                )

            nat_acc = lvl_entry["conditions"]["natural"]["acc_pct"]
            nat_hits = lvl_entry["conditions"]["natural"]["hits"]
            nat_kl = lvl_entry["conditions"]["natural"]["tgt_kl"]

            cond_specs = [
                ("remove_U_const", U_const, "remove_U"),
                ("keep_U_const_only", U_const, "keep_U_only"),
                ("remove_U_rand_k", U_randk, "remove_U"),
            ]
            for cname, U_cur, cmode in cond_specs:
                if cname in lvl_entry["conditions"] and lvl_entry["conditions"][cname].get("_done"):
                    print(f"  [{dtag} | cos={clabel:4s} | {cname:17s}] Skipping (cached)", flush=True)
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
                    f"TgtKL={mean_kl:.4f} ({nat_kl / max(1e-6, mean_kl):.1f}x cut) | L0={mean_l0:.2f}x",
                    flush=True,
                )
                _save(results)

            # Head-to-head: remove_U_const vs remove_U_rand_k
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


def run_part_b_olmo_k10(
    results: Dict,
    gsm_all: List[Dict],
    seeds: List[int],
    device: torch.device,
    dtype: torch.dtype,
    bs_e: int = 125,
) -> None:
    """
    Exact k=10 matched-dimension random subspace control on OLMo-2-1124-7B-Instruct
    matching Table 10C (olmo2_num_b50 50/50 native-prompt blend, bfloat16).
    """
    part_b = results.setdefault("olmo2_num_k10", {})
    if part_b.get("_done"):
        print("\n[Part B: OLMo-2 k=10] Skipping (already done)", flush=True)
        return

    t0 = time.time()
    mname = "allenai/OLMo-2-1124-7B-Instruct"
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    print("\n" + "=" * 82, flush=True)
    print(f"PART B: OLMo-2 Exact k=10 Random Control ({mname}, bs={bs_e})", flush=True)
    print("=" * 82, flush=True)

    mp = resolve_model_id(mname)
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_base_cpu = mod.get_input_embeddings().weight.detach().float().cpu().clone()
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
    d_dim = E_base_cpu.shape[1]
    enc_p = [tok.encode(p, add_special_tokens=True) for p in p_gsm]

    sd_b = _get_single_digit_map(tok, Vb)
    tgt_ids = [
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    ][:1100]
    tgt_set = set(tgt_ids)
    tgt_t = torch.tensor(tgt_ids, dtype=torch.long, device=device)

    E_ex = E_base_cpu[tgt_ids].clone()
    M_fvt = torch.empty_like(E_ex)
    for ii, tid in enumerate(tgt_ids):
        s = decode_piece_surface_fixed(tok, tid)
        cids = [sd_b[int(ch)] for ch in s if ch.isdigit()]
        vm = E_base_cpu[cids].mean(dim=0) if cids else E_ex[ii]
        M_fvt[ii] = F.normalize(vm, dim=-1) * E_ex[ii].norm()
    # Exact olmo2_num_b50 50/50 blend
    M_nat = F.normalize(0.5 * E_ex + 0.5 * M_fvt, dim=-1) * E_ex.norm(dim=-1, keepdim=True)
    U_rand10 = make_random_orthonormal_basis(d_dim, k=10, seed=999)

    cache = build_kl_and_l0_cache(mod, E_orig_dev, enc_p, tgt_set, eos_l, pad_id, device, n_traces=40)

    # Full-input (native-prompt) evaluation matching Table 10C
    nat_acc, nat_hits, nat_kl, nat_l0 = eval_fb_mat_with_kl_and_l0(
        mod, E_orig_dev, tgt_t, M_nat, enc_p, p_gsm, g_gsm, tok,
        eos_l, pad_id, device, dtype, bs_e, cache, feedback_only=False,
    )
    print(f"  [OLMo-2 b50 | natural] Acc={nat_acc:.1f}% | TgtKL={nat_kl:.4f} | L0={nat_l0:.2f}x", flush=True)

    conds: Dict = {
        "natural": {"acc_pct": nat_acc, "tgt_kl": nat_kl, "l0_gain": nat_l0, "hits": nat_hits}
    }
    for cname, cmode in [("remove_U_rand_10", "remove_U"), ("keep_U_only_rand_10", "keep_U_only")]:
        accs, kls, l0s, audits, hits_list = [], [], [], [], []
        for sd in seeds:
            M_c, aud = build_targeted_subspace_mediation(E_ex, M_nat, U_rand10, mode=cmode, seed=sd)
            a, h, klv, l0g = eval_fb_mat_with_kl_and_l0(
                mod, E_orig_dev, tgt_t, M_c, enc_p, p_gsm, g_gsm, tok,
                eos_l, pad_id, device, dtype, bs_e, cache, feedback_only=False,
            )
            accs.append(a)
            kls.append(klv)
            l0s.append(l0g)
            audits.append(aud)
            hits_list.append(h)
        mc0 = _paired_mcnemar_exact(hits_list[0], nat_hits)
        bci = _paired_bootstrap_ci(hits_list[0], nat_hits)
        conds[cname] = {
            "mean_acc_pct": round(float(np.mean(accs)), 2),
            "std_acc_pct": round(float(np.std(accs)), 2),
            "per_seed_acc_pct": accs,
            "diff_vs_nat_pp": round(float(np.mean(accs)) - nat_acc, 2),
            "mean_tgt_kl": round(float(np.mean(kls)), 5),
            "mean_l0_gain": round(float(np.mean(l0s)), 3),
            "mcnemar_s2027_vs_nat": mc0,
            "bootstrap_s2027_vs_nat": bci,
            "audit_s2027": audits[0],
            "s2027_hits": hits_list[0],
        }
        print(
            f"  [OLMo-2 b50 | {cname:19s}] Acc={np.mean(accs):5.1f}%+-{np.std(accs):.1f} "
            f"| TgtKL={np.mean(kls):.4f} | L0={np.mean(l0s):.2f}x",
            flush=True,
        )

    with torch.no_grad():
        mod.get_input_embeddings().weight.copy_(E_orig_dev)
    part_b.update({
        "model": mname,
        "protocol": "olmo2_num_b50_exact_k10_match",
        "k_rand": 10,
        "bs": bs_e,
        "seeds": seeds,
        "conditions": conds,
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    })
    _save(results)
    del mod, tok, E_orig_dev
    clear_mem()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, default="ALL", choices=["ALL", "A", "B"])
    parser.add_argument("--cosines", type=str, default=",".join(DEFAULT_COSINES))
    parser.add_argument("--bs", type=int, default=125)
    args = parser.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    cos_levels = [c.strip() for c in args.cosines.split(",") if c.strip()]

    results: Dict = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    gsm_all = load_full_gsm8k_1319()

    if args.part in ("ALL", "A"):
        run_phase_transition(results, gsm_all, cos_levels, DEFAULT_SEEDS, device, dtype, bs_e=args.bs)
    if args.part in ("ALL", "B"):
        run_part_b_olmo_k10(results, gsm_all, DEFAULT_SEEDS, device, dtype, bs_e=args.bs)

    print(f"\nALL REQUESTED PARTS DONE! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
