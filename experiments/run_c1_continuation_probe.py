#!/usr/bin/env python3
"""Astra C1 Mechanistic Closure Probe: Direct Split-Prefix Continuation & Boundary Audit.

Measures whether end-to-end Finer-Split calibration (Llama-3.1-8B-Instruct -> Qwen2.5-7B-Instruct,
2.46M prose-only tokens, 4x384, 1600 steps, lr=2e-5, Top-2+Emb, seed=42) actually repairs the
exact continuation-suppression mechanism diagnosed in Section 3, rather than merely boosting
digits indiscriminately or relying on unrelated downstream heuristics.

Compares 6 matched arms under the exact Table 3 / Exp B protocol:
  1. step0_swap         (0 steps; frozen materialized swap)
  2. sync_kl_only       (pure_distill with split_kl_w=0.0, sync_kl_w=1.0, ce_w=0.0)
  3. interface_hard_ce  (hard donor CE on Top-2 + Emb)
  4. uld_adapted        (L_CE + top-512 sorted Wasserstein ULD on Top-2 + Emb)
  5. loop_pure_distill  (LOOP-ALIGN pure distill: split_kl=1.0, sync_kl=1.0, ce=0.0)
  6. loop_hybrid_ce     (LOOP-ALIGN hybrid distill: split_kl=1.0, sync_kl=1.0, ce=0.25)

Probes 3 orthogonal diagnostic suites per arm:
  - Suite 1 (arith_3digit, n=200): 3-digit sums ("Compute 273 + 243. Answer: ")
      * Mid-number split positions k=1,2 (400 states): P(D|h), P(d*|D,h), Cond Top-1,
        Cond Mean Rank, Unconstrained Top-1, Premature Stop %, Strict-Prefix Teacher KL
      * Terminal boundary positions k=3 (200 states): Extra-Digit Argmax %, Extra-Digit Mass %
      * Free greedy exact-match generation under strict Qwen2.5 donor decoding (n=200)
  - Suite 2 (gsm8k_gold_split, n=200): natural GSM8K gold CoT multi-digit split positions
      * Every mid-number split position (k>=1 inside 2-4 digit numbers) + terminal end-of-number
  - Suite 3 (copy_6digit_forced, n=200): 6-digit copy with forced single-digit prefix k=1..5 + terminal k=6
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if Path(os.environ.get("HF_HOME", "")).exists():
    os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", ""))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loop_align import (
    ByteAlignmentResult,
    LoopAlignConfig,
    LoopAlignTrainer,
    PrefixTrieTeacher,
    align_base_and_donor_tokens,
    build_base_to_first_donor_map,
)
from loop_align.baselines import uld_sorted_wasserstein_loss
from experiments.pilot_01_fullswap_and_split import (
    build_vocab_mapping,
    load_gsm8k_eval,
    load_multilingual_corpus,
    resolve_hf_model,
    save_json_atomic,
)
from experiments.run_v2_suite import (
    _batched_donor_ce_backward,
    _enable_fp32_student_if_headroom,
    _set_grad_ckpt,
    make_cosine_scheduler,
)


def _get_donor_digit_ids(tok_donor) -> List[int]:
    d_ids = []
    for d in range(10):
        enc = tok_donor.encode(str(d), add_special_tokens=False)
        assert len(enc) == 1, f"Donor tokenizer splits single digit {d}: {enc}"
        d_ids.append(int(enc[0]))
    return d_ids


def _encode_donor_seq(tok_donor, text: str, base_has_bos: bool, donor_bos_slot: Optional[int]) -> List[int]:
    raw = tok_donor.encode(text, add_special_tokens=False)
    if base_has_bos and donor_bos_slot is not None:
        return [donor_bos_slot] + raw
    return raw


@torch.no_grad()
def _batched_last_logits(
    model: nn.Module,
    seqs: List[List[int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    out_chunks: List[torch.Tensor] = []
    model.eval()
    for i0 in range(0, len(seqs), batch_size):
        chunk = seqs[i0 : i0 + batch_size]
        ml = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(chunk), ml), dtype=torch.long, device=device)
        for bi, x in enumerate(chunk):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            try:
                lg = model(input_ids=inp, attention_mask=msk, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                lg = model(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, -1, :]
        out_chunks.append(lg.float().cpu())
    return torch.cat(out_chunks, dim=0)


def _summarize_mid_states(
    logits_cpu: torch.Tensor,
    gold_digits: List[int],
    digit_ids_donor: List[int],
    teacher_targets: Optional[List[torch.Tensor]] = None,
) -> Dict:
    d_t = torch.tensor(digit_ids_donor, dtype=torch.long)
    d_set = set(digit_ids_donor)
    probs = F.softmax(logits_cpu, dim=-1)
    p_digits_mat = probs[:, d_t]  # [N, 10]
    p_digit_sum = p_digits_mat.sum(dim=-1)  # [N]

    argmax_ids = logits_cpu.argmax(dim=-1).tolist()
    cond_logits = logits_cpu[:, d_t]  # [N, 10]
    cond_probs = F.softmax(cond_logits, dim=-1)
    cond_argmax = cond_logits.argmax(dim=-1).tolist()

    cond_top1_hits: List[int] = []
    cond_ranks: List[int] = []
    cond_p_gold: List[float] = []
    unconstrained_top1_hits: List[int] = []
    premature_stop_hits: List[int] = []
    kl_vals: List[float] = []

    log_probs = F.log_softmax(logits_cpu, dim=-1)

    for i, gd in enumerate(gold_digits):
        gold_tok = digit_ids_donor[gd]
        pred_tok = int(argmax_ids[i])
        unconstrained_top1_hits.append(1 if pred_tok == gold_tok else 0)
        premature_stop_hits.append(0 if pred_tok in d_set else 1)

        cond_top1_hits.append(1 if int(cond_argmax[i]) == gd else 0)
        row_c = cond_logits[i]
        rk = int((row_c > row_c[gd]).sum().item()) + 1
        cond_ranks.append(rk)
        cond_p_gold.append(float(cond_probs[i, gd].item()))

        if teacher_targets is not None:
            q = teacher_targets[i]
            nz = q > 1e-12
            if nz.any():
                qv = q[nz]
                lpv = log_probs[i, nz]
                kl = float((qv * (qv.log() - lpv)).sum().item())
                kl_vals.append(max(0.0, kl))

    p_d_np = p_digit_sum.numpy() * 100.0
    out = {
        "n_states": len(gold_digits),
        "p_digit_mean_pct": round(float(np.mean(p_d_np)), 2),
        "p_digit_median_pct": round(float(np.median(p_d_np)), 2),
        "cond_top1_pct": round(100.0 * float(np.mean(cond_top1_hits)), 2),
        "cond_mean_rank": round(float(np.mean(cond_ranks)), 3),
        "cond_p_gold_pct": round(100.0 * float(np.mean(cond_p_gold)), 2),
        "unconstrained_top1_pct": round(100.0 * float(np.mean(unconstrained_top1_hits)), 2),
        "premature_stop_pct": round(100.0 * float(np.mean(premature_stop_hits)), 2),
        "cond_top1_hits": cond_top1_hits,
        "unconstrained_top1_hits": unconstrained_top1_hits,
        "premature_stop_hits": premature_stop_hits,
    }
    if kl_vals:
        out["prefix_kl_mean"] = round(float(np.mean(kl_vals)), 4)
        out["prefix_kl_median"] = round(float(np.median(kl_vals)), 4)
    return out


def _summarize_terminal_states(
    logits_cpu: torch.Tensor,
    digit_ids_donor: List[int],
) -> Dict:
    d_t = torch.tensor(digit_ids_donor, dtype=torch.long)
    d_set = set(digit_ids_donor)
    probs = F.softmax(logits_cpu, dim=-1)
    p_digit_sum = probs[:, d_t].sum(dim=-1).numpy() * 100.0
    argmax_ids = logits_cpu.argmax(dim=-1).tolist()
    extra_hits = [1 if int(tid) in d_set else 0 for tid in argmax_ids]
    return {
        "n_states": len(argmax_ids),
        "extra_digit_argmax_pct": round(100.0 * float(np.mean(extra_hits)), 2),
        "extra_digit_mass_pct": round(float(np.mean(p_digit_sum)), 2),
        "extra_digit_hits": extra_hits,
    }


@torch.no_grad()
def _eval_3digit_greedy(
    model: nn.Module,
    tok_donor,
    prompts: List[str],
    gold_strs: List[str],
    base_has_bos: bool,
    donor_bos_slot: Optional[int],
    donor_eos_only: Optional[List[int]],
    device: torch.device,
    batch_size: int = 64,
) -> Dict:
    model.eval()
    pad_id = tok_donor.pad_token_id if tok_donor.pad_token_id is not None else (donor_eos_only[0] if donor_eos_only else 0)
    seqs = [_encode_donor_seq(tok_donor, p, base_has_bos, donor_bos_slot) for p in prompts]
    hits: List[int] = []
    premature_short: List[int] = []
    overlong_extra: List[int] = []

    for i0 in range(0, len(seqs), batch_size):
        chunk = seqs[i0 : i0 + batch_size]
        ml = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(chunk), ml), dtype=torch.long, device=device)
        for bi, x in enumerate(chunk):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            gen = model.generate(
                input_ids=inp,
                attention_mask=msk,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=donor_eos_only,
            )
        for bi in range(len(chunk)):
            new_toks = gen[bi, ml:].tolist()
            txt = tok_donor.decode(new_toks, skip_special_tokens=True).strip()
            m = re.match(r"^(\d+)", txt)
            pred = m.group(1) if m else ""
            gold = gold_strs[i0 + bi]
            hits.append(1 if pred == gold else 0)
            premature_short.append(1 if (0 < len(pred) < len(gold)) else 0)
            overlong_extra.append(1 if (len(pred) > len(gold)) else 0)
    return {
        "n": len(hits),
        "greedy_exact_pct": round(100.0 * float(np.mean(hits)), 2),
        "premature_short_pct": round(100.0 * float(np.mean(premature_short)), 2),
        "overlong_extra_pct": round(100.0 * float(np.mean(overlong_extra)), 2),
        "greedy_hits": hits,
    }


def build_diagnostic_suites(
    teacher_model: nn.Module,
    tok_base,
    tok_donor,
    prefix_teacher: PrefixTrieTeacher,
    digit_ids_donor: List[int],
    base_has_bos: bool,
    donor_bos_slot: Optional[int],
    device: torch.device,
    n_items: int = 200,
) -> Dict:
    """Precompute exact prompt sequences and frozen-teacher strict-continuation posteriors ONCE."""
    pad_base = tok_base.pad_token_id if tok_base.pad_token_id is not None else int(tok_base.eos_token_id)

    # ---- Suite 1: 3-digit addition (matches §1/§3 "273 + 243 = 516") ----
    rng1 = random.Random(2027)
    s1_prompts: List[str] = []
    s1_golds: List[str] = []
    s1_mid_seqs: List[List[int]] = []
    s1_mid_gdigs: List[int] = []
    s1_mid_k: List[int] = []
    s1_mid_base_seqs: List[List[int]] = []
    s1_mid_pref_bytes: List[bytes] = []
    s1_term_seqs: List[List[int]] = []

    seen_pairs = set()
    while len(s1_prompts) < n_items:
        a = rng1.randint(100, 499)
        b = rng1.randint(100, 499)
        c = a + b
        if c < 100 or c > 999 or (a, b) in seen_pairs:
            continue
        seen_pairs.add((a, b))
        p_txt = f"Compute {a} + {b}. Reply with only the integer.\nAnswer: "
        g_str = str(c)
        s1_prompts.append(p_txt)
        s1_golds.append(g_str)

        b_pre = tok_base.encode(p_txt, add_special_tokens=base_has_bos)
        d_pre = _encode_donor_seq(tok_donor, p_txt, base_has_bos, donor_bos_slot)
        for k in (1, 2):
            pref_d = [digit_ids_donor[int(ch)] for ch in g_str[:k]]
            s1_mid_seqs.append(d_pre + pref_d)
            s1_mid_gdigs.append(int(g_str[k]))
            s1_mid_k.append(k)
            s1_mid_base_seqs.append(b_pre)
            s1_mid_pref_bytes.append(g_str[:k].encode("utf-8"))
        # Terminal k=3 (after complete 3-digit answer)
        s1_term_seqs.append(d_pre + [digit_ids_donor[int(ch)] for ch in g_str])

    # Precompute frozen teacher strict-prefix posteriors for Suite 1
    unique_b_seqs_s1 = s1_mid_base_seqs[::2]  # 200 unique prompts
    z_b_s1 = _batched_last_logits(teacher_model, unique_b_seqs_s1, pad_base, device, batch_size=64)
    s1_teacher_q: List[torch.Tensor] = []
    for idx in range(len(s1_mid_seqs)):
        p_i = idx // 2
        q_d = prefix_teacher.prefix_posterior_dense(
            z_b_s1[p_i].to(device),
            prefix_bytes=s1_mid_pref_bytes[idx],
            fallback_donor_id=digit_ids_donor[s1_mid_gdigs[idx]],
            topk=256,
        ).cpu()
        s1_teacher_q.append(q_d)

    # ---- Suite 2: Natural GSM8K gold CoT multi-digit split positions ----
    gsm_items = load_gsm8k_eval(n_items)
    s2_mid_seqs: List[List[int]] = []
    s2_mid_gdigs: List[int] = []
    s2_mid_base_seqs: List[List[int]] = []
    s2_mid_pref_bytes: List[bytes] = []
    s2_term_seqs: List[List[int]] = []

    for it in gsm_items:
        q_txt = it["question"].strip()
        a_txt = it["answer"].strip()
        # Strip calculator annotations <<...>> for clean natural CoT trace
        a_clean = re.sub(r"<<[^>]+>>", "", a_txt)
        full_prefix_base = f"Question: {q_txt}\nAnswer: "
        # Find 2-digit and 3-digit standalone integers in gold CoT (up to 6 numbers per problem)
        matches = list(re.finditer(r"(?<![\d.])(\d{2,3})(?![\d.])", a_clean))
        taken = 0
        for m in matches:
            num_s = m.group(1)
            # Only take numbers that base tokenizer encodes as a single atomic multi-digit token in-context!
            num_base_ids = tok_base.encode(num_s, add_special_tokens=False)
            if len(num_base_ids) != 1:
                continue
            ctx_before = full_prefix_base + a_clean[: m.start()]
            d_ctx = _encode_donor_seq(tok_donor, ctx_before, base_has_bos, donor_bos_slot)
            if len(d_ctx) > 340:
                continue
            b_ctx = tok_base.encode(ctx_before, add_special_tokens=base_has_bos)
            b_ctx_plus = tok_base.encode(ctx_before + num_s, add_special_tokens=base_has_bos)
            if len(b_ctx_plus) != len(b_ctx) + 1 or b_ctx_plus[-1] != num_base_ids[0]:
                continue
            for k in range(1, len(num_s)):
                pref_d = [digit_ids_donor[int(ch)] for ch in num_s[:k]]
                s2_mid_seqs.append(d_ctx + pref_d)
                s2_mid_gdigs.append(int(num_s[k]))
                s2_mid_base_seqs.append(b_ctx)
                s2_mid_pref_bytes.append(num_s[:k].encode("utf-8"))
            s2_term_seqs.append(d_ctx + [digit_ids_donor[int(ch)] for ch in num_s])
            taken += 1
            if taken >= 5:
                break

    # Deduplicate base teacher forwards for Suite 2
    b_key_to_idx: Dict[Tuple[int, ...], int] = {}
    unique_b_s2: List[List[int]] = []
    s2_b_ref: List[int] = []
    for bs in s2_mid_base_seqs:
        key = tuple(bs)
        if key not in b_key_to_idx:
            b_key_to_idx[key] = len(unique_b_s2)
            unique_b_s2.append(bs)
        s2_b_ref.append(b_key_to_idx[key])
    z_b_s2 = _batched_last_logits(teacher_model, unique_b_s2, pad_base, device, batch_size=32)
    s2_teacher_q: List[torch.Tensor] = []
    for idx in range(len(s2_mid_seqs)):
        q_d = prefix_teacher.prefix_posterior_dense(
            z_b_s2[s2_b_ref[idx]].to(device),
            prefix_bytes=s2_mid_pref_bytes[idx],
            fallback_donor_id=digit_ids_donor[s2_mid_gdigs[idx]],
            topk=256,
        ).cpu()
        s2_teacher_q.append(q_d)

    # ---- Suite 3: 6-digit copy with forced single-digit prefix (k=1..5 + terminal k=6) ----
    rng3 = random.Random(2028)
    nums_6 = [str(rng3.randint(100000, 999999)) for _ in range(n_items)]
    s3_mid_seqs_by_k: Dict[int, List[List[int]]] = {k: [] for k in range(1, 6)}
    s3_mid_gdigs_by_k: Dict[int, List[int]] = {k: [] for k in range(1, 6)}
    s3_term_seqs: List[List[int]] = []
    for s in nums_6:
        p_txt = f"Repeat the exact 6-digit number {s}: "
        d_pre = _encode_donor_seq(tok_donor, p_txt, base_has_bos, donor_bos_slot)
        for k in range(1, 6):
            s3_mid_seqs_by_k[k].append(d_pre + [digit_ids_donor[int(ch)] for ch in s[:k]])
            s3_mid_gdigs_by_k[k].append(int(s[k]))
        s3_term_seqs.append(d_pre + [digit_ids_donor[int(ch)] for ch in s])

    print(
        f"  [C1 Suites Built] Suite1 arith_3digit: {len(s1_mid_seqs)} mid + {len(s1_term_seqs)} term | "
        f"Suite2 gsm8k_gold_split: {len(s2_mid_seqs)} mid + {len(s2_term_seqs)} term | "
        f"Suite3 copy_6digit: {sum(len(v) for v in s3_mid_seqs_by_k.values())} mid + {len(s3_term_seqs)} term",
        flush=True,
    )
    return {
        "s1": {
            "prompts": s1_prompts,
            "golds": s1_golds,
            "mid_seqs": s1_mid_seqs,
            "mid_gdigs": s1_mid_gdigs,
            "mid_k": s1_mid_k,
            "teacher_q": s1_teacher_q,
            "term_seqs": s1_term_seqs,
        },
        "s2": {
            "mid_seqs": s2_mid_seqs,
            "mid_gdigs": s2_mid_gdigs,
            "teacher_q": s2_teacher_q,
            "term_seqs": s2_term_seqs,
        },
        "s3": {
            "mid_seqs_by_k": s3_mid_seqs_by_k,
            "mid_gdigs_by_k": s3_mid_gdigs_by_k,
            "term_seqs": s3_term_seqs,
        },
    }


def probe_model(
    model: nn.Module,
    tok_donor,
    suites: Dict,
    digit_ids_donor: List[int],
    base_has_bos: bool,
    donor_bos_slot: Optional[int],
    donor_eos_only: Optional[List[int]],
    device: torch.device,
    batch_size: int = 64,
) -> Dict:
    pad_d = tok_donor.pad_token_id if tok_donor.pad_token_id is not None else (donor_eos_only[0] if donor_eos_only else 0)

    # Suite 1
    lg_s1_mid = _batched_last_logits(model, suites["s1"]["mid_seqs"], pad_d, device, batch_size=batch_size)
    s1_mid = _summarize_mid_states(lg_s1_mid, suites["s1"]["mid_gdigs"], digit_ids_donor, suites["s1"]["teacher_q"])
    # Also separate k=1 and k=2 summaries (lightweight without duplicate hit arrays)
    s1_by_k = {}
    for kv in (1, 2):
        idxs = [i for i, k in enumerate(suites["s1"]["mid_k"]) if k == kv]
        sub = _summarize_mid_states(
            lg_s1_mid[idxs],
            [suites["s1"]["mid_gdigs"][i] for i in idxs],
            digit_ids_donor,
            [suites["s1"]["teacher_q"][i] for i in idxs],
        )
        s1_by_k[f"k={kv}"] = {kk: vv for kk, vv in sub.items() if not kk.endswith("_hits")}
    lg_s1_term = _batched_last_logits(model, suites["s1"]["term_seqs"], pad_d, device, batch_size=batch_size)
    s1_term = _summarize_terminal_states(lg_s1_term, digit_ids_donor)
    s1_greedy = _eval_3digit_greedy(
        model, tok_donor, suites["s1"]["prompts"], suites["s1"]["golds"],
        base_has_bos, donor_bos_slot, donor_eos_only, device, batch_size=batch_size,
    )

    # Suite 2 (Natural GSM8K gold CoT split positions)
    lg_s2_mid = _batched_last_logits(model, suites["s2"]["mid_seqs"], pad_d, device, batch_size=32)
    s2_mid = _summarize_mid_states(lg_s2_mid, suites["s2"]["mid_gdigs"], digit_ids_donor, suites["s2"]["teacher_q"])
    lg_s2_term = _batched_last_logits(model, suites["s2"]["term_seqs"], pad_d, device, batch_size=32)
    s2_term = _summarize_terminal_states(lg_s2_term, digit_ids_donor)

    # Suite 3 (6-digit forced copy)
    s3_by_k = {}
    all_s3_lg = []
    all_s3_gd = []
    for k in range(1, 6):
        lg_k = _batched_last_logits(model, suites["s3"]["mid_seqs_by_k"][k], pad_d, device, batch_size=batch_size)
        sub_k = _summarize_mid_states(lg_k, suites["s3"]["mid_gdigs_by_k"][k], digit_ids_donor, None)
        s3_by_k[f"k={k}"] = {kk: vv for kk, vv in sub_k.items() if not kk.endswith("_hits")}
        all_s3_lg.append(lg_k)
        all_s3_gd.extend(suites["s3"]["mid_gdigs_by_k"][k])
    s3_mid_all = _summarize_mid_states(torch.cat(all_s3_lg, dim=0), all_s3_gd, digit_ids_donor, None)
    lg_s3_term = _batched_last_logits(model, suites["s3"]["term_seqs"], pad_d, device, batch_size=batch_size)
    s3_term = _summarize_terminal_states(lg_s3_term, digit_ids_donor)

    return {
        "arith_3digit": {"mid_all": s1_mid, "mid_by_k": s1_by_k, "terminal": s1_term, "greedy": s1_greedy},
        "gsm8k_gold_split": {"mid_all": s2_mid, "terminal": s2_term},
        "copy_6digit_forced": {"mid_all": s3_mid_all, "mid_by_k": s3_by_k, "terminal": s3_term},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Astra C1 Continuation & Boundary Mechanistic Probe")
    p.add_argument("--base-model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--donor-tokenizer", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--s2-steps", type=int, default=1600)
    p.add_argument("--batch-seqs", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=384)
    p.add_argument("--cal-docs", type=int, default=10000)
    p.add_argument("--stage2-lr", type=float, default=2e-5)
    p.add_argument("--top-k-layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-probe", type=int, default=200)
    p.add_argument("--arms", type=str, default="step0_swap,sync_kl_only,interface_hard_ce,uld_adapted,loop_pure_distill,loop_hybrid_ce")
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"meta": vars(args), "arms": {}}

    base_id = resolve_hf_model(args.base_model)
    donor_id = resolve_hf_model(args.donor_tokenizer)
    tok_base = AutoTokenizer.from_pretrained(base_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    tok_donor = AutoTokenizer.from_pretrained(donor_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    base_bytes, donor_bytes, shared_d2b, new_ids, new_subs = build_vocab_mapping(tok_base, tok_donor, max_subtokens=12)
    new_set = set(new_ids)
    digit_ids_donor = _get_donor_digit_ids(tok_donor)

    _probe_t = tok_base.encode("Hello", add_special_tokens=True)
    _probe_f = tok_base.encode("Hello", add_special_tokens=False)
    base_has_bos = bool(
        tok_base.bos_token_id is not None
        and tok_base.bos_token_id != tok_base.eos_token_id
        and len(_probe_t) > len(_probe_f)
        and _probe_t[0] == tok_base.bos_token_id
    )
    donor_bos_slot = (
        int(tok_donor.bos_token_id)
        if (base_has_bos and tok_donor.bos_token_id is not None)
        else next((int(d) for d, b in shared_d2b.items() if base_has_bos and b == int(tok_base.bos_token_id)), None)
    )
    donor_eos_only = [int(tok_donor.eos_token_id)] if tok_donor.eos_token_id is not None else None

    donor_surf_to_id: Dict[bytes, int] = {}
    for d_tid, d_b in donor_bytes.items():
        if d_b and d_b not in donor_surf_to_id:
            donor_surf_to_id[d_b] = int(d_tid)

    def _first_donor_id(rem: bytes) -> Optional[int]:
        if rem in donor_surf_to_id:
            return donor_surf_to_id[rem]
        try:
            ids = tok_donor.encode(rem.decode("utf-8"), add_special_tokens=False)
            if ids:
                return int(ids[0])
        except UnicodeDecodeError:
            pass
        return donor_surf_to_id.get(rem[:1])

    prefix_teacher = PrefixTrieTeacher(base_bytes, _first_donor_id, len(tok_donor))
    cal_texts = load_multilingual_corpus("english", n_docs=args.cal_docs, seed=args.seed, math_ratio=0.0)
    aligned_pool: List[ByteAlignmentResult] = []
    for txt in cal_texts:
        b_ids = tok_base.encode(txt, add_special_tokens=base_has_bos)[: args.seq_len]
        d_raw = tok_donor.encode(txt, add_special_tokens=False)
        d_ids = ([donor_bos_slot] + d_raw)[: args.seq_len] if (base_has_bos and donor_bos_slot is not None) else d_raw[: args.seq_len]
        if len(d_ids) < 16:
            continue
        aln = align_base_and_donor_tokens(b_ids, d_ids, base_bytes, donor_bytes, new_donor_id_set=new_set)
        if aln.split_targets:
            aligned_pool.append(aln)
    print(f"[C1] Aligned {len(aligned_pool)} split docs (prose_only, seed={args.seed}).", flush=True)

    teacher_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device).eval()
    b2d_map = build_base_to_first_donor_map(
        base_vocab_size=teacher_model.get_output_embeddings().weight.shape[0],
        base_bytes=base_bytes,
        shared_donor_to_base=shared_d2b,
        donor_encode_first_id=_first_donor_id,
        donor_vocab_size=len(tok_donor),
        device=device,
    )
    suites = build_diagnostic_suites(
        teacher_model, tok_base, tok_donor, prefix_teacher,
        digit_ids_donor, base_has_bos, donor_bos_slot, device, n_items=args.n_probe,
    )

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm_name in arm_list:
        if arm_name in results.get("arms", {}):
            print(f"  [SKIP] {arm_name} already saved.", flush=True)
            continue
        t0 = time.time()
        print("=" * 78, flush=True)
        print(f"[C1 Probe] Running arm: {arm_name}", flush=True)
        print("=" * 78, flush=True)

        torch.manual_seed(args.seed)
        rng = random.Random(args.seed)
        student_model = copy.deepcopy(teacher_model)

        if arm_name == "sync_kl_only":
            split_w, ce_w = 0.0, 0.0
        elif arm_name == "loop_pure_distill":
            split_w, ce_w = 1.0, 0.0
        elif arm_name == "loop_hybrid_ce":
            split_w, ce_w = 1.0, 0.25
        else:
            split_w, ce_w = 1.0, 1.0

        cfg = LoopAlignConfig(
            stage2_lr=args.stage2_lr,
            stage2_unfreeze_top_k_layers=args.top_k_layers,
            stage2_full_backbone=False,
            stage2_unfreeze_embeddings=True,
            stage2_split_kl_weight=split_w,
            stage2_sync_kl_weight=1.0,
            stage2_use_shared_sync_kl=False,
            stage2_ce_weight=ce_w,
            topk_kl=256,
            use_bf16_backbone=(device.type == "cuda"),
        )
        trainer = LoopAlignTrainer(
            base_model=teacher_model,
            donor_vocab_size=len(tok_donor),
            shared_donor_to_base=shared_d2b,
            new_donor_ids=new_ids,
            new_donor_subtokens=new_subs,
            cfg=cfg,
            device=device,
        )
        student_model = trainer.install_materialized_tables(student_model)

        train_sec = 0.0
        if arm_name != "step0_swap":
            use_fp32 = _enable_fp32_student_if_headroom(student_model, device, full_backbone=False)
            opt2 = trainer.prepare_stage2_optimizer(student_model)
            _set_grad_ckpt(student_model, bool(use_fp32))
            sched2 = make_cosine_scheduler(opt2, args.s2_steps)
            t_tr = time.time()
            for step in range(1, args.s2_steps + 1):
                batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
                if arm_name == "interface_hard_ce":
                    student_model.train()
                    opt2.zero_grad(set_to_none=True)
                    valid = [a for a in batch if len(a.donor_ids) >= 2]
                    ce_sum = _batched_donor_ce_backward(student_model, valid, device)
                    if valid:
                        torch.nn.utils.clip_grad_norm_([p for p in student_model.parameters() if p.requires_grad], 1.0)
                        opt2.step()
                    m = {"tot": ce_sum}
                elif arm_name == "uld_adapted":
                    student_model.train()
                    opt2.zero_grad(set_to_none=True)
                    valid = [a for a in batch if len(a.donor_ids) >= 2]
                    tot_v = 0.0
                    for aln in valid:
                        b_t = torch.tensor(aln.base_ids, dtype=torch.long, device=device).unsqueeze(0)
                        d_t = torch.tensor(aln.donor_ids, dtype=torch.long, device=device).unsqueeze(0)
                        with torch.no_grad():
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                                z_b = teacher_model(input_ids=b_t, use_cache=False).logits.squeeze(0).float()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            z_s = student_model(input_ids=d_t, use_cache=False).logits.squeeze(0).float()
                        l_ce = F.cross_entropy(z_s[:-1], d_t[0, 1:])
                        pairs = [(bp, dp) for (bp, dp) in aln.all_sync_pairs if bp < z_b.shape[0] and dp < z_s.shape[0]]
                        for b_pre, d_pre_list, _, _ in aln.split_targets:
                            for dp in d_pre_list:
                                if b_pre < z_b.shape[0] and dp < z_s.shape[0]:
                                    pairs.append((b_pre, dp))
                        if pairs:
                            bp_t = torch.tensor([x[0] for x in pairs], dtype=torch.long, device=device)
                            dp_t = torch.tensor([x[1] for x in pairs], dtype=torch.long, device=device)
                            l_u = uld_sorted_wasserstein_loss(z_b[bp_t], z_s[dp_t], topk=512)
                        else:
                            l_u = torch.zeros((), dtype=torch.float32, device=device)
                        loss = (l_ce + l_u) / float(len(valid))
                        loss.backward()
                        tot_v += float(loss.detach().item())
                    if valid:
                        torch.nn.utils.clip_grad_norm_([p for p in student_model.parameters() if p.requires_grad], 1.0)
                        opt2.step()
                    m = {"tot": tot_v}
                else:
                    m_full = trainer.stage2_pure_distill_step(student_model, opt2, batch, prefix_teacher, b2d_map)
                    m = {"tot": m_full["stage2_total_loss"]}
                sched2.step()
                if step in (1, 400, 800, 1200, args.s2_steps):
                    print(f"  [C1 {arm_name:18s} {step:4d}/{args.s2_steps}] loss={m['tot']:.3f} ({time.time()-t_tr:.0f}s)", flush=True)
            train_sec = round(time.time() - t_tr, 1)
            _set_grad_ckpt(student_model, False)
            del opt2, sched2

        student_model.to(dtype=dtype).eval()
        probe_res = probe_model(
            student_model, tok_donor, suites, digit_ids_donor,
            base_has_bos, donor_bos_slot, donor_eos_only, device, batch_size=64,
        )
        probe_res["train_sec"] = train_sec
        probe_res["total_sec"] = round(time.time() - t0, 1)
        results.setdefault("arms", {})[arm_name] = probe_res
        save_json_atomic(out_path, results)

        a1 = probe_res["arith_3digit"]["mid_all"]
        t1 = probe_res["arith_3digit"]["terminal"]
        g1 = probe_res["arith_3digit"]["greedy"]
        a2 = probe_res["gsm8k_gold_split"]["mid_all"]
        t2 = probe_res["gsm8k_gold_split"]["terminal"]
        print(
            f"  ==> [{arm_name:18s}] ARITH: P(D)={a1['p_digit_mean_pct']:5.1f}% CondT1={a1['cond_top1_pct']:5.1f}% "
            f"UncT1={a1['unconstrained_top1_pct']:5.1f}% PreStop={a1['premature_stop_pct']:5.1f}% "
            f"KL={a1.get('prefix_kl_mean',0):.3f} ExtraDig={t1['extra_digit_argmax_pct']:4.1f}% "
            f"Greedy={g1['greedy_exact_pct']:5.1f}% | "
            f"GSM8K-GOLD: P(D)={a2['p_digit_mean_pct']:5.1f}% CondT1={a2['cond_top1_pct']:5.1f}% "
            f"PreStop={a2['premature_stop_pct']:5.1f}% KL={a2.get('prefix_kl_mean',0):.3f} ExtraDig={t2['extra_digit_argmax_pct']:4.1f}%",
            flush=True,
        )

        del student_model, trainer
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[C1 Probe] ALL ARMS COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
