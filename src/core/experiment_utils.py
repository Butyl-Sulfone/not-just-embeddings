"""Shared evaluation, geometric control, initialization, and gating utilities."""
from __future__ import annotations

import gc
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.delta_surgery import compute_delta_split_map
from core.eval_harness import (
    GSM_PROMPT_FMT,
    LOCAL_BENCH_DIR,
    extract_gsm8k_gold,
    extract_pred_num,
    get_device,
    load_full_gsm8k_1319,
    norm_num,
)
from core.initializers import TransplantMatrices, apply_transplant_to_model
from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import (
    _get_all_base_eos_ids,
    _resolve_bos_eos_fixed,
    _token_str_map_fixed,
    clear_mem,
    decode_piece_surface_fixed,
    is_pure_english_lexical_word,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results"


def _has_rep_loop(txt: str) -> bool:
    words = txt.split()
    if len(words) >= 24 and len(set(words[-24:])) <= 5:
        return True
    for k in (12, 24, 40):
        if len(txt) >= 4 * k and txt.count(txt[-k:]) >= 4:
            return True
    return False


def _audit_gsm8k_ids(
    all_out_ids: List[List[int]],
    golds: List[str],
    dec_fn,
    max_new_tokens: int,
    prot_dseq: Optional[Dict[int, List[int]]] = None,
    retok_mode: bool = False,
) -> Dict:
    hits, hit_cap, cap_before_hash, has_hash, has_valid_pred, loops = [], [], [], [], [], []
    outer_steps, kv_updates, hash_char_pos, hash_tok_pos = [], [], [], []
    for ids, gold in zip(all_out_ids, golds):
        txt = dec_fn(ids)
        pred = norm_num(extract_pred_num(txt))
        hits.append(1 if (pred == gold and gold != "") else 0)
        capped = 1 if len(ids) >= max_new_tokens else 0
        hit_cap.append(capped)
        hh = 1 if "####" in txt else 0
        has_hash.append(hh)
        cap_before_hash.append(1 if (capped and not hh) else 0)
        has_valid_pred.append(1 if pred != "" else 0)
        loops.append(1 if _has_rep_loop(txt) else 0)
        outer_steps.append(len(ids))
        if retok_mode and prot_dseq is not None:
            kv_updates.append(sum(len(prot_dseq[t]) if t in prot_dseq else 1 for t in ids))
        else:
            kv_updates.append(len(ids))
        if hh:
            hash_char_pos.append(txt.index("####"))
            # Binary search token position of first "####"
            lo, hi = 1, len(ids)
            while lo < hi:
                mid = (lo + hi) // 2
                if "####" in dec_fn(ids[:mid]):
                    hi = mid
                else:
                    lo = mid + 1
            hash_tok_pos.append(lo)
    n = max(1, len(hits))
    completed_idx = [i for i, hh in enumerate(has_hash) if hh == 1]
    cond_acc = round(100.0 * sum(hits[i] for i in completed_idx) / max(1, len(completed_idx)), 2) if completed_idx else 0.0
    return {
        "n": len(hits),
        "max_new_tokens": max_new_tokens,
        "gsm8k_acc_pct": round(100.0 * sum(hits) / n, 2),
        "n_correct": int(sum(hits)),
        "eos_completion_pct": round(100.0 * (n - sum(hit_cap)) / n, 2),
        "length_cap_hit_pct": round(100.0 * sum(hit_cap) / n, 2),
        "cap_before_hash_pct": round(100.0 * sum(cap_before_hash) / n, 2),
        "valid_hash_rate_pct": round(100.0 * sum(has_hash) / n, 2),
        "extract_fail_pct": round(100.0 * (n - sum(has_valid_pred)) / n, 2),
        "loop_rate_pct": round(100.0 * sum(loops) / n, 2),
        "cond_acc_given_hash_pct": cond_acc,
        "mean_outer_steps": round(float(np.mean(outer_steps)), 1),
        "mean_kv_updates": round(float(np.mean(kv_updates)), 1),
        "median_hash_tok_pos": round(float(np.median(hash_tok_pos)), 1) if hash_tok_pos else -1.0,
        "median_hash_char_pos": round(float(np.median(hash_char_pos)), 1) if hash_char_pos else -1.0,
        "hits": hits,
    }


MGSM_ZH_PROMPT_FMT = (
    "问题：{q}\n"
    "请逐步推理，并在最后一行严格按照格式 '#### <数字>' 给出最终答案。\n"
    "解答："
)


def _collect_raw_scores(mod, base_tok, donor_tok, cal_docs: List[str], device: torch.device, max_docs: int = 320, bs: int = 8) -> Dict:
    """Single forward pass returning raw cnt, df, sum_pnat, sum_risk + delta maps."""
    W_u = mod.get_output_embeddings().weight.detach().float()
    E_b = mod.get_input_embeddings().weight.detach().float()
    delta_ids, id_to_str, id_to_u1 = compute_delta_split_map(base_tok, donor_tok, max_base_vocab=W_u.shape[0])
    delta_set = set(delta_ids)
    delta_t = torch.tensor(delta_ids, dtype=torch.long, device=device)
    pad_id = (
        base_tok.pad_token_id
        if isinstance(base_tok.pad_token_id, int)
        else (base_tok.eos_token_id if isinstance(base_tok.eos_token_id, int) else base_tok.eos_token_id[0])
    )
    doc_ids = [base_tok.encode(d, add_special_tokens=False)[:256] for d in cal_docs[:max_docs]]
    doc_ids = [x for x in doc_ids if len(x) >= 8]

    cnt = defaultdict(int)
    df = defaultdict(int)
    sum_pnat = defaultdict(float)
    sum_risk = defaultdict(float)

    for s in range(0, len(doc_ids), bs):
        sub = doc_ids[s : s + bs]
        max_l = max(len(x) for x in sub)
        inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
        for bi, x in enumerate(sub):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            mask[bi, : len(x)] = 1
        logits = mod(input_ids=inp, attention_mask=mask, use_cache=False).logits[:, :-1, :].float()

        hit_b, hit_t, hit_y, hit_u1 = [], [], [], []
        for bi, x in enumerate(sub):
            seen = set()
            for ti in range(len(x) - 1):
                y = x[ti + 1]
                if y in delta_set:
                    hit_b.append(bi); hit_t.append(ti); hit_y.append(y); hit_u1.append(id_to_u1[y])
                    seen.add(y)
            for y in seen:
                df[y] += 1
        if not hit_b:
            continue
        b_idx = torch.tensor(hit_b, dtype=torch.long, device=device)
        t_idx = torch.tensor(hit_t, dtype=torch.long, device=device)
        y_idx = torch.tensor(hit_y, dtype=torch.long, device=device)
        u1_idx = torch.tensor(hit_u1, dtype=torch.long, device=device)

        sel_logits = logits[b_idx, t_idx, :]
        lse_nat = torch.logsumexp(sel_logits, dim=-1)
        z_y = sel_logits.gather(1, y_idx.unsqueeze(1)).squeeze(1)
        p_nat = torch.exp(z_y - lse_nat)

        sel_logits[:, delta_t] = -1e9
        lse_msk = torch.logsumexp(sel_logits, dim=-1)
        cfr = torch.exp(sel_logits.gather(1, u1_idx.unsqueeze(1)).squeeze(1) - lse_msk)

        for y, pn, cf in zip(hit_y, p_nat.cpu().tolist(), cfr.cpu().tolist()):
            cnt[y] += 1
            sum_pnat[y] += pn
            sum_risk[y] += pn * (1.0 - cf)

    md_ids = [t for t in delta_ids if id_to_str[t].isascii() and id_to_str[t].isdigit() and len(id_to_str[t]) >= 2]
    return {
        "delta_ids": delta_ids,
        "id_to_str": id_to_str,
        "md_ids": md_ids,
        "md_set": set(md_ids),
        "cnt": {t: float(cnt.get(t, 0)) for t in delta_ids},
        "df": {t: float(df.get(t, 0)) for t in delta_ids},
        "pnat": {t: float(sum_pnat.get(t, 0.0)) for t in delta_ids},
        "risk": {t: float(sum_risk.get(t, 0.0)) for t in delta_ids},
        "W_u_delta": W_u[delta_t].detach().cpu(),
        "E_b_delta": E_b[delta_t].detach().cpu(),
        "n_observed": sum(1 for t in delta_ids if cnt.get(t, 0) > 0),
        "n_obs_numeric": sum(1 for t in md_ids if cnt.get(t, 0) > 0),
    }


def _generate_standard_ids(mod, enc_prompts: List[List[int]], device: torch.device, eos_ids: List[int], pad_id: int, max_new_tokens: int, bs: int = 64) -> List[List[int]]:
    all_ids: List[List[int]] = []
    for s0 in range(0, len(enc_prompts), bs):
        sub = enc_prompts[s0 : s0 + bs]
        max_l = max(len(x) for x in sub)
        inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
        for bi, x in enumerate(sub):
            inp[bi, max_l - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            mask[bi, max_l - len(x) :] = 1
        gen = mod.generate(input_ids=inp, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
        for bi in range(len(sub)):
            nid = gen[bi, max_l:]
            em = torch.zeros_like(nid, dtype=torch.bool)
            for eid in eos_ids:
                em |= nid == eid
            ep = em.nonzero(as_tuple=True)[0]
            if len(ep) > 0:
                nid = nid[: ep[0].item()]
            all_ids.append(nid.tolist())
    return all_ids


def fine_grained_error_taxonomy(
    texts: List[str],
    prompts: List[str],
    golds: List[str],
    hits: List[int],
    strict_hits: List[int],
) -> Dict:
    """
    Fine-grained error & over-extension audit beyond Ov5+:
      - solved_comb, solved_strict_hash
      - extreme_ov5_any: any emitted >=5-digit integer absent from prompt
      - short_over_ext_any: no Ov5+, but emits a 3-4 digit number absent from prompt when gold is 1-2 digits,
                            OR emits a final answer strictly longer in digits than gold (and not solved)
      - reached_hash_wrong_math: emits '#### <num>' with wrong numeric value (non-Ov5+)
      - no_hash_stop_or_format: fails to emit '#### <num>' and not solved (non-Ov5+)
    """
    n = max(1, len(golds))
    c_ov5_all, c_ov5_wrong = 0, 0
    c_short_ext_all, c_short_ext_wrong = 0, 0
    c_hash_wrong, c_no_hash_wrong = 0, 0
    c_trunc_shorter_wrong = 0

    for txt, prm, gold, h, sh in zip(texts, prompts, golds, hits, strict_hits):
        p_nums = set(re.findall(r"\d+", prm))
        g_nums = re.findall(r"\d+", txt)
        new_nums = [x for x in g_nums if x not in p_nums]
        has_ov5 = any(len(x) >= 5 for x in new_nums)
        m_hash = re.findall(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", txt)
        has_hash = len(m_hash) > 0
        gold_digs = re.sub(r"\D", "", gold)
        pred_digs = re.sub(r"\D", "", m_hash[-1]) if has_hash else (re.sub(r"\D", "", g_nums[-1]) if g_nums else "")

        has_short_ext = False
        if not has_ov5:
            if (not h) and gold_digs and pred_digs and len(pred_digs) > len(gold_digs) and len(pred_digs) <= 4:
                has_short_ext = True
            elif len(gold_digs) <= 2 and any(3 <= len(x) <= 4 for x in new_nums) and (not h):
                has_short_ext = True

        if has_ov5:
            c_ov5_all += 1
        if has_short_ext:
            c_short_ext_all += 1

        if not h:
            if has_ov5:
                c_ov5_wrong += 1
            elif has_short_ext:
                c_short_ext_wrong += 1
            elif has_hash:
                c_hash_wrong += 1
                if gold_digs and pred_digs and len(pred_digs) < len(gold_digs):
                    c_trunc_shorter_wrong += 1
            else:
                c_no_hash_wrong += 1

    return {
        "n": len(golds),
        "acc_pct": round(100.0 * sum(hits) / n, 2),
        "strict_hash_pct": round(100.0 * sum(strict_hits) / n, 2),
        "ov5_all_pct": round(100.0 * c_ov5_all / n, 2),
        "short_over_ext_all_pct": round(100.0 * c_short_ext_all / n, 2),
        "wrong_breakdown_pct": {
            "wrong_with_ov5_runaway": round(100.0 * c_ov5_wrong / n, 2),
            "wrong_with_short_over_ext_3_4d": round(100.0 * c_short_ext_wrong / n, 2),
            "wrong_reached_hash_math_or_trunc": round(100.0 * c_hash_wrong / n, 2),
            "wrong_hash_shorter_digit_trunc": round(100.0 * c_trunc_shorter_wrong / n, 2),
            "wrong_no_hash_stop_or_format": round(100.0 * c_no_hash_wrong / n, 2),
        },
    }


def _eval_texts_gsm8k(
    texts: List[str],
    prompts: List[str],
    golds: List[str],
    all_g: List[List[int]],
    norm_fn,
    extract_pred_fn,
    over_cont_fn,
) -> Dict:
    ov = over_cont_fn(texts, prompts, all_g)
    ch, sh = [], []
    for t, g in zip(texts, golds):
        pc = norm_fn(extract_pred_fn(t))
        m_sh = re.findall(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", t)
        ps = norm_fn(m_sh[-1]) if m_sh else ""
        si = int(ps == g and g != "")
        sh.append(si)
        ch.append(int(si == 1 or (pc == g and g != "")))
    et = fine_grained_error_taxonomy(texts, prompts, golds, ch, sh)
    return {
        "acc_pct": round(100.0 * sum(ch) / max(1, len(golds)), 2),
        "strict_hash_pct": round(100.0 * sum(sh) / max(1, len(golds)), 2),
        "over_cont_5plus_pct": ov["over_cont_5plus_pct"],
        "short_over_ext_pct": et["short_over_ext_all_pct"],
        "wrong_breakdown_pct": et["wrong_breakdown_pct"],
        "hits": ch,
        "strict_hits": sh,
    }


def _hierarchical_seed_boot(
    hits_a_seeds: List[List[int]], hits_b_seeds: List[List[int]], n_boot: int = 10000
) -> Dict:
    """Problem-clustered paired bootstrap across S seeds with exact finite-sample p_MC."""
    A = np.array(hits_a_seeds, dtype=np.float64)
    B = np.array(hits_b_seeds, dtype=np.float64)
    assert A.shape == B.shape
    S, N = A.shape
    diff_per_prob = 100.0 * (A - B).mean(axis=0)
    obs = float(diff_per_prob.mean())
    rng = np.random.default_rng(42)
    idx = rng.integers(0, N, size=(n_boot, N))
    boots = diff_per_prob[idx].mean(axis=1)
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    c_le = int(np.sum(boots <= 0.0))
    c_ge = int(np.sum(boots >= 0.0))
    p_mc = min(1.0, 2.0 * (min(c_le, c_ge) + 1.0) / (n_boot + 1.0))
    per_seed_diffs = [round(100.0 * float((A[s] - B[s]).mean()), 2) for s in range(S)]
    return {
        "n_seeds": int(S),
        "n_problems": int(N),
        "mean_diff_pp": round(obs, 2),
        "boot_95ci_pp": [round(lo, 2), round(hi, 2)],
        "p_mc": float(f"{p_mc:.4g}"),
        "per_seed_diffs_pp": per_seed_diffs,
        "all_seeds_positive": bool(all(x > 0 for x in per_seed_diffs)),
    }


def _prefix_features_from_seq(
    seq_ids: List[int], sd_set: set, sd_zero_id: int, id_surf: Dict[int, str]
) -> List[float]:
    """9 purely observable local token-pattern features ending at a single-digit token."""
    run_len = 0
    for tid in reversed(seq_ids):
        if tid in sd_set:
            run_len += 1
        else:
            break
    prev_tid = seq_ids[-run_len - 1] if len(seq_ids) > run_len else -1
    ps = id_surf.get(prev_tid, "") if prev_tid >= 0 else ""
    prev_is_space = 1.0 if (ps != "" and ps.strip() == "" and "\n" not in ps) else 0.0
    prev_is_nl = 1.0 if ("\n" in ps or "\r" in ps) else 0.0
    prev_is_dot_comma = 1.0 if (ps.endswith(".") or ps.endswith(",")) else 0.0
    prev_is_op_or_curr = 1.0 if (ps.endswith("$") or any(ps.endswith(c) for c in "+-*/=(:")) else 0.0
    prev_is_hash = 1.0 if ("#" in ps) else 0.0
    last_is_zero = 1.0 if (len(seq_ids) > 0 and seq_ids[-1] == sd_zero_id) else 0.0
    return [
        1.0 if run_len == 1 else 0.0,
        1.0 if run_len == 2 else 0.0,
        1.0 if run_len >= 3 else 0.0,
        last_is_zero,
        prev_is_space,
        prev_is_nl,
        prev_is_dot_comma,
        prev_is_op_or_curr,
        prev_is_hash,
    ]


def _pure_logit_features_batch(
    logits_f: torch.Tensor, sd10_t: torch.Tensor, bd_t: torch.Tensor, sd_set: set, bd_set: set
) -> torch.Tensor:
    """Compute 14 exact observable output-logit features for a batch (B, V) -> (B, 14) on GPU."""
    probs = F.softmax(logits_f, dim=-1)
    p_dig_vec = probs[:, sd10_t]  # (B, 10)
    p_D = p_dig_vec.sum(dim=-1)  # (B,)
    p_bd = probs[:, bd_t].sum(dim=-1)  # (B,)
    log_p_D = torch.log(p_D.clamp(min=1e-12))
    log_p_bd = torch.log(p_bd.clamp(min=1e-12))

    z_dig = logits_f[:, sd10_t]  # (B, 10)
    top2_dig, _ = z_dig.topk(2, dim=-1)
    max_dig_z = top2_dig[:, 0]
    top2_dig_margin = top2_dig[:, 0] - top2_dig[:, 1]
    max_bd_z = logits_f[:, bd_t].max(dim=-1).values
    dig_bd_margin = max_dig_z - max_bd_z

    max_all_z, argmax_all = logits_f.max(dim=-1)
    max_dig_vs_global = max_dig_z - max_all_z

    ent_all = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)
    p_d_cond = p_dig_vec / p_D.clamp(min=1e-12).unsqueeze(-1)
    ent_dig = -(p_d_cond * torch.log(p_d_cond.clamp(min=1e-12))).sum(dim=-1)
    p_d_top1_cond = p_d_cond.max(dim=-1).values

    am_list = argmax_all.tolist()
    top1_is_dig = torch.tensor([1.0 if t in sd_set else 0.0 for t in am_list], device=logits_f.device, dtype=torch.float32)
    top1_is_bd = torch.tensor([1.0 if t in bd_set else 0.0 for t in am_list], device=logits_f.device, dtype=torch.float32)

    return torch.stack(
        [
            p_D,
            p_bd,
            log_p_D,
            log_p_bd,
            dig_bd_margin,
            top2_dig_margin,
            ent_all,
            ent_dig,
            p_d_top1_cond,
            top1_is_dig,
            top1_is_bd,
            max_dig_vs_global,
            max_dig_z,
            max_bd_z,
        ],
        dim=-1,
    )


def _over_continuation_stats(texts: List[str], prompts: List[str], gens: List[List[int]]) -> Dict:
    """Measure runaway digit strings (>=5 digits absent from prompt) and mean generated tokens."""
    runaway = 0
    for txt, pstr in zip(texts, prompts):
        p_long = set(re.findall(r"\d{5,}", pstr))
        g_long = set(re.findall(r"\d{5,}", txt))
        if len(g_long - p_long) > 0:
            runaway += 1
    mean_toks = float(np.mean([len(g) for g in gens]))
    return {
        "over_cont_5plus_pct": round(100.0 * runaway / max(1, len(texts)), 2),
        "mean_gen_tokens": round(mean_toks, 1),
    }


def build_omp_fixed(
    base_name: str,
    donor_name: str,
    device: torch.device,
    dtype: torch.dtype,
    k_omp: int = 16,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer, AutoTokenizer, TransplantMatrices, Dict[int, str]]:
    base_path = resolve_model_id(base_name)
    donor_path = resolve_model_id(donor_name)
    from core.initializers import _load_tok_safe
    base_tok = _load_tok_safe(base_path, local_files_only=LOCAL_FILES_ONLY)
    donor_tok = _load_tok_safe(donor_path, local_files_only=LOCAL_FILES_ONLY)
    base_mod = AutoModelForCausalLM.from_pretrained(base_path, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
    E_b_in = base_mod.get_input_embeddings().weight.detach().float().cpu()
    E_b_out = base_mod.get_output_embeddings().weight.detach().float().cpu()
    tied_b = base_mod.get_input_embeddings().weight.data_ptr() == base_mod.get_output_embeddings().weight.data_ptr()

    donor_mod = AutoModelForCausalLM.from_pretrained(donor_path, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
    E_d_in = donor_mod.get_input_embeddings().weight.detach().float().cpu()
    del donor_mod
    clear_mem()

    # Exact surface map preserving multi-space SentencePiece indentation
    b_map = _token_str_map_fixed(base_tok, E_b_in.shape[0])
    d_map = _token_str_map_fixed(donor_tok, E_d_in.shape[0])
    shared_strs = [s for s in d_map if s in b_map]
    shared_d_ids = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
    shared_b_ids = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)

    A_d = E_d_in[shared_d_ids]
    A_d_norm = F.normalize(A_d, dim=-1).to(device)
    A_b_in = E_b_in[shared_b_ids]
    A_b_out = E_b_out[shared_b_ids]

    V_d = E_d_in.shape[0]
    new_in = torch.zeros((V_d, E_b_in.shape[1]), dtype=torch.float32)
    new_out = torch.zeros((V_d, E_b_out.shape[1]), dtype=torch.float32)
    new_in[shared_d_ids] = E_b_in[shared_b_ids]
    new_out[shared_d_ids] = E_b_out[shared_b_ids]

    shared_d_set = set(shared_d_ids.tolist())
    missing_ids = [i for i in range(V_d) if i not in shared_d_set]
    k_eff = min(k_omp, len(shared_strs))

    for c0 in range(0, len(missing_ids), 512):
        chunk = missing_ids[c0 : c0 + 512]
        Y = E_d_in[chunk].to(device)
        Y_norm = F.normalize(Y, dim=-1)
        sims = Y_norm @ A_d_norm.T
        _, topk_idx = torch.topk(sims, k=k_eff, dim=1)

        # Exact ridge-stabilized OMP solver matching core/initializers.py (prevents collinear lstsq explosion!)
        sel_cpu = topk_idx.cpu()
        A_sel = A_d[sel_cpu].to(device)  # [B, k, d_d]
        G = torch.bmm(A_sel, A_sel.transpose(1, 2)) + 1e-4 * torch.eye(k_eff, device=device).unsqueeze(0)
        rhs = torch.bmm(A_sel, Y.unsqueeze(2))  # [B, k, 1]
        coeffs = torch.linalg.solve(G, rhs).squeeze(2).cpu()  # [B, k]
        new_in[chunk] = torch.bmm(coeffs.unsqueeze(1), A_b_in[sel_cpu]).squeeze(1)
        new_out[chunk] = torch.bmm(coeffs.unsqueeze(1), A_b_out[sel_cpu]).squeeze(1)

    new_in, new_out, bos_new_id, eos_stop_ids, extra_special_dec = _resolve_bos_eos_fixed(
        base_mod, base_tok, donor_tok, E_b_in, E_b_out, new_in, new_out
    )
    tm = TransplantMatrices(
        method="omp_fixed",
        new_in=new_in,
        new_out=new_out,
        E_b_in=E_b_in,
        E_b_out=E_b_out,
        E_d_in=E_d_in,
        tied_b=tied_b,
        n_shared=len(shared_strs),
        n_missing=len(missing_ids),
        bos_new_id=bos_new_id,
        eos_stop_ids=eos_stop_ids,
        base_vocab_size=E_b_in.shape[0],
        donor_vocab_size=V_d,
    )
    return base_mod, base_tok, donor_tok, tm, extra_special_dec


def build_focus_fixed(
    base_name: str,
    donor_name: str,
    device: torch.device,
    dtype: torch.dtype,
    k_focus: int = 16,
    temp: float = 10.0,
):
    """
    Canonical FOCUS (Dobler & de Melo, EMNLP 2023) using convex sparsemax weights
    over donor-space cosine neighbors + exact byte-safe _token_str_map_fixed and
    _resolve_bos_eos_fixed. Guaranteed convex combination prevents unconstrained
    OMP coefficient blow-up on large-norm / tied-head checkpoints (e.g., Phi-4-mini).
    """
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.initializers import TransplantMatrices, _sparsemax
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import _resolve_bos_eos_fixed, _token_str_map_fixed, clear_mem

    base_path = resolve_model_id(base_name)
    donor_path = resolve_model_id(donor_name)
    base_tok = AutoTokenizer.from_pretrained(base_path, local_files_only=LOCAL_FILES_ONLY)
    donor_tok = AutoTokenizer.from_pretrained(donor_path, local_files_only=LOCAL_FILES_ONLY)
    base_mod = AutoModelForCausalLM.from_pretrained(base_path, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
    E_b_in = base_mod.get_input_embeddings().weight.detach().float().cpu()
    E_b_out = base_mod.get_output_embeddings().weight.detach().float().cpu()
    tied_b = base_mod.get_input_embeddings().weight.data_ptr() == base_mod.get_output_embeddings().weight.data_ptr()

    donor_mod = AutoModelForCausalLM.from_pretrained(donor_path, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
    E_d_in = donor_mod.get_input_embeddings().weight.detach().float().cpu()
    del donor_mod
    clear_mem()

    b_map = _token_str_map_fixed(base_tok, E_b_in.shape[0])
    d_map = _token_str_map_fixed(donor_tok, E_d_in.shape[0])
    shared_strs = [s for s in d_map if s in b_map]
    shared_d_ids = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
    shared_b_ids = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)

    A_d_norm = F.normalize(E_d_in[shared_d_ids], dim=-1).to(device)
    A_b_in = E_b_in[shared_b_ids]
    A_b_out = E_b_out[shared_b_ids]

    V_d = E_d_in.shape[0]
    new_in = torch.zeros((V_d, E_b_in.shape[1]), dtype=torch.float32)
    new_out = torch.zeros((V_d, E_b_out.shape[1]), dtype=torch.float32)
    new_in[shared_d_ids] = E_b_in[shared_b_ids]
    new_out[shared_d_ids] = E_b_out[shared_b_ids]

    shared_d_set = set(shared_d_ids.tolist())
    missing_ids = [i for i in range(V_d) if i not in shared_d_set]
    k_eff = min(k_focus, len(shared_strs))

    for c0 in range(0, len(missing_ids), 512):
        chunk = missing_ids[c0 : c0 + 512]
        Y_norm = F.normalize(E_d_in[chunk].to(device), dim=-1)
        sims = Y_norm @ A_d_norm.T
        topv, topi = torch.topk(sims, k=k_eff, dim=1)
        w = _sparsemax(topv * temp, dim=-1).cpu()
        sel_cpu = topi.cpu()
        new_in[chunk] = torch.bmm(w.unsqueeze(1), A_b_in[sel_cpu]).squeeze(1)
        new_out[chunk] = torch.bmm(w.unsqueeze(1), A_b_out[sel_cpu]).squeeze(1)

    new_in, new_out, bos_new_id, eos_stop_ids, extra_special_dec = _resolve_bos_eos_fixed(
        base_mod, base_tok, donor_tok, E_b_in, E_b_out, new_in, new_out
    )
    tm = TransplantMatrices(
        method="focus_fixed",
        new_in=new_in,
        new_out=new_out,
        E_b_in=E_b_in,
        E_b_out=E_b_out,
        E_d_in=E_d_in,
        tied_b=tied_b,
        n_shared=len(shared_strs),
        n_missing=len(missing_ids),
        bos_new_id=bos_new_id,
        eos_stop_ids=eos_stop_ids,
        base_vocab_size=E_b_in.shape[0],
        donor_vocab_size=V_d,
    )
    return base_mod, base_tok, donor_tok, tm, extra_special_dec


def _find_frozen_gates_pt() -> Optional[Path]:
    cands = [
        ROOT / "results" / "gate_checkpoints" / "frozen_gates.pt",
        OUT_DIR / "frozen_gates.pt",
    ]
    for p in cands:
        if p.exists():
            return p
    return None


def _load_frozen_gates(device: torch.device) -> Optional[Dict]:
    pt = _find_frozen_gates_pt()
    if pt is None:
        return None
    raw = torch.load(pt, map_location=device, weights_only=False)
    return {
        k: {sk: (sv.to(device) if isinstance(sv, torch.Tensor) else sv) for sk, sv in sp.items()}
        for k, sp in raw.items()
    }


def effective_rank_from_svals(svals: np.ndarray) -> float:
    """Roy-Vetterli (2007) Shannon entropy effective rank: exp(-sum p_i log p_i), p_i = s_i^2 / sum(s_j^2)."""
    s2 = np.asarray(svals, dtype=np.float64) ** 2
    tot = float(s2.sum())
    if tot <= 1e-18:
        return 0.0
    p = s2 / tot
    p = p[p > 1e-18]
    return float(np.exp(-np.sum(p * np.log(p))))


def compute_geometry_controls(
    M_nat: torch.Tensor,
    E_ex: torch.Tensor,
    Q_orth: torch.Tensor,
    seed: int,
    U_num64: Optional[torch.Tensor] = None,
    U_glob64: Optional[torch.Tensor] = None,
    compute_full_audit: bool = False,
) -> Dict[str, object]:
    """
    Build all 4 exact-angle, exact-norm geometry conditions from natural reconstruction M_nat:
      1. natural       : M_nat
      2. res_permuted  : natural unit residuals permuted across tokens -> Gram-Schmidt vs Eu
                         (same subspace & Gram spectrum, broken token-residual pairing)
      3. shared_rot    : ONE shared Haar-random orthogonal Q applied to U_nat -> Gram-Schmidt vs Eu
                         (random subspace, preserved cross-token Gram correlation & effective rank)
      4. isotropic     : independent per-token random Gaussian -> Gram-Schmidt vs Eu
                         (random subspace, collapsed cross-token Gram correlation)
    Verifies exact cosine (<1e-4) and exact norm (<1e-4) preservation on all controls, and
    returns all five geometric audits when compute_full_audit=True.
    """
    device = M_nat.device
    n_prot, d_dim = M_nat.shape
    norms_ex = E_ex.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    Eu = E_ex / norms_ex

    m_norms = M_nat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    m_u = M_nat / m_norms
    cos_t = (m_u * Eu).sum(dim=-1, keepdim=True).clamp(-0.99999, 0.99999)
    sin_t = torch.sqrt((1.0 - cos_t * cos_t).clamp(min=0.0))

    u_nat = m_u - cos_t * Eu
    u_nat = u_nat / u_nat.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    def _orth_build(Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = Z - (Z * Eu).sum(dim=-1, keepdim=True) * Eu
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        M = (cos_t * Eu + sin_t * u) * m_norms
        return M, u

    # 2. Residual-Permuted (derangement-safe deterministic permutation)
    gen_p = torch.Generator(device="cpu").manual_seed(seed + 70000)
    perm = torch.randperm(n_prot, generator=gen_p)
    # Eliminate fixed points so no token keeps its exact own residual
    same = (perm == torch.arange(n_prot))
    if same.any():
        perm = torch.roll(perm, shifts=1)
    M_perm, u_perm = _orth_build(u_nat[perm.to(device)])

    # 3. Shared Haar-random orthogonal rotation Q
    M_rot, u_rot = _orth_build(u_nat @ Q_orth)

    # 4. Independent per-token Isotropic twin
    gen_i = torch.Generator(device=device).manual_seed(seed)
    z_iso = torch.randn(M_nat.shape, generator=gen_i, device=device, dtype=torch.float32)
    M_iso, u_iso = _orth_build(z_iso)

    # Strict geometric invariance assertions
    nat_cos = F.cosine_similarity(M_nat, E_ex, dim=-1)
    audit: Dict[str, object] = {}
    for tag, M_c in [("perm", M_perm), ("rot", M_rot), ("iso", M_iso)]:
        mc = float((F.cosine_similarity(M_c, E_ex, dim=-1) - nat_cos).abs().max().item())
        mn = float((M_c.norm(dim=-1) - M_nat.norm(dim=-1)).abs().max().item())
        if mc >= 1e-4 or mn >= 1e-4:
            raise AssertionError(f"Geometry invariance violated for {tag}: max_cos_err={mc}, max_norm_err={mn}")
        audit[f"max_cos_err_{tag}"] = round(mc, 6)
        audit[f"max_norm_err_{tag}"] = round(mn, 6)

    if compute_full_audit:
        G_nat = (u_nat @ u_nat.T).cpu().numpy()
        G_perm = (u_perm @ u_perm.T).cpu().numpy()
        G_rot = (u_rot @ u_rot.T).cpu().numpy()
        G_iso = (u_iso @ u_iso.T).cpu().numpy()
        iu = np.triu_indices(n_prot, k=1)

        # Permuted Gram aligned back by inverse permutation to verify structural preservation
        inv_perm = np.argsort(perm.numpy())
        G_perm_inv = G_perm[np.ix_(inv_perm, inv_perm)]

        s_nat = torch.linalg.svdvals(u_nat).cpu().numpy()
        s_perm = torch.linalg.svdvals(u_perm).cpu().numpy()
        s_rot = torch.linalg.svdvals(u_rot).cpu().numpy()
        s_iso = torch.linalg.svdvals(u_iso).cpu().numpy()
        s_nat_n = max(1e-8, float(np.linalg.norm(s_nat)))

        audit.update({
            "offdiag_abs_gram_mean": {
                "nat": round(float(np.abs(G_nat[iu]).mean()), 4),
                "perm": round(float(np.abs(G_perm[iu]).mean()), 4),
                "rot": round(float(np.abs(G_rot[iu]).mean()), 4),
                "iso": round(float(np.abs(G_iso[iu]).mean()), 4),
            },
            "gram_pearson_r_vs_nat": {
                "rot": round(float(np.corrcoef(G_nat[iu], G_rot[iu])[0, 1]), 5),
                "perm_aligned": round(float(np.corrcoef(G_nat[iu], G_perm_inv[iu])[0, 1]), 5),
                "iso": round(float(np.corrcoef(G_nat[iu], G_iso[iu])[0, 1]), 5),
            },
            "spectrum_rel_l2_err_vs_nat": {
                "perm": round(float(np.linalg.norm(s_nat - s_perm) / s_nat_n), 5),
                "rot": round(float(np.linalg.norm(s_nat - s_rot) / s_nat_n), 5),
                "iso": round(float(np.linalg.norm(s_nat - s_iso) / s_nat_n), 5),
            },
            "effective_rank": {
                "nat": round(effective_rank_from_svals(s_nat), 2),
                "perm": round(effective_rank_from_svals(s_perm), 2),
                "rot": round(effective_rank_from_svals(s_rot), 2),
                "iso": round(effective_rank_from_svals(s_iso), 2),
            },
        })

        def _subspace_energy(U_res: torch.Tensor, V_sub: torch.Tensor) -> float:
            # U_res: (n_prot, d), V_sub: (d, k) orthonormal columns
            proj = U_res @ V_sub
            return round(float((proj.pow(2).sum() / U_res.pow(2).sum().clamp(min=1e-8)).item()), 5)

        if U_num64 is not None:
            audit["energy_ratio_U_num64"] = {
                "nat": _subspace_energy(u_nat, U_num64),
                "perm": _subspace_energy(u_perm, U_num64),
                "rot": _subspace_energy(u_rot, U_num64),
                "iso": _subspace_energy(u_iso, U_num64),
            }
        if U_glob64 is not None:
            audit["energy_ratio_U_glob64"] = {
                "nat": _subspace_energy(u_nat, U_glob64),
                "perm": _subspace_energy(u_perm, U_glob64),
                "rot": _subspace_energy(u_rot, U_glob64),
                "iso": _subspace_energy(u_iso, U_glob64),
            }

    return {
        "M_perm": M_perm,
        "M_rot": M_rot,
        "M_iso": M_iso,
        "audit": audit,
    }


def _make_haar_orthogonal(d_dim: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    G = torch.randn((d_dim, d_dim), generator=gen, device=device, dtype=torch.float32)
    Q, R = torch.linalg.qr(G)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs.unsqueeze(0)
